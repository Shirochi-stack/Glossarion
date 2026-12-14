//! Chapter extraction (Settings > Engine & Filtering): what the model gets for a chapter and how its
//! answer is turned back into chapter HTML, the way Glossarion does it.
//!
//! - Text Extraction Method `standard` (BeautifulSoup) sends the chapter HTML; `enhanced` (html2text)
//!   sends Markdown and converts the translated Markdown back to HTML (`src/enhanced_text_extractor.py`,
//!   `convert_enhanced_text_to_html` in `src/TransateKRtoEN.py`).
//! - File Filtering Level `full` sends the whole document (head included); `smart` and `comprehensive`
//!   the body. `smart` skips near-empty documents when chapter merging is on (`src/Chapter_Extractor.py`).
//! - The output repairs (`fix_empty_attr_tags_extract`, `fix_stray_p_gt_bs`), `<br>` to `<p>`
//!   (`src/html_output_utils.py`) and the empty-tag collapse (`src/html_duplicate_cleanup.py`).

use crate::chunker::{count_tokens, split_html_chunks_with, SplitOptions};
use crate::tsettings::Settings;
use glossarion_core::config::ConfigStore;
use regex::{Captures, Regex};
use std::sync::OnceLock;

/// File Filtering Level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterLevel {
    Smart,
    Comprehensive,
    Full,
}

impl FilterLevel {
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "smart" => Some(Self::Smart),
            "comprehensive" => Some(Self::Comprehensive),
            "full" => Some(Self::Full),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Smart => "smart",
            Self::Comprehensive => "comprehensive",
            Self::Full => "full",
        }
    }
}

/// Everything the extraction settings decide for one translation run.
#[derive(Debug, Clone)]
pub struct ExtractionSettings {
    /// html2text (Markdown) extraction is in effect.
    pub enhanced: bool,
    /// Enhanced was chosen but `force_bs_for_traditional` switched this run (DeepL / Google Translate) to standard.
    pub forced_standard: bool,
    pub level: FilterLevel,
    /// `smart` skips near-empty documents only while chapter merging is on (`disable_chapter_merging` off).
    pub merging_enabled: bool,
    pub preserve_structure: bool,
    pub single_line_break: bool,
    pub escape_snob: bool,
    pub skip_markdown_to_html: bool,
    pub use_markdown2: bool,
    pub convert_br_to_paragraphs: bool,
    pub fix_empty_attr_tags: bool,
    pub fix_stray_p_gt: bool,
    /// Excessive empty `<p>` / `<br>` runs are collapsed in the text sent to the model.
    pub collapse_empty_tags: bool,
    /// `preserve_asterisk_separator_lines`: a translated `***` line stays text instead of becoming `<hr>`.
    pub preserve_asterisk_separator_lines: bool,
    /// `allow_ai_markdown_headers`: off, a `#` heading the model wrote where the source had no HTML
    /// heading is escaped and stays a paragraph.
    pub allow_ai_markdown_headers: bool,
}

impl Default for ExtractionSettings {
    fn default() -> Self {
        Self {
            enhanced: false,
            forced_standard: false,
            level: FilterLevel::Smart,
            merging_enabled: false,
            preserve_structure: true,
            single_line_break: false,
            escape_snob: false,
            skip_markdown_to_html: false,
            use_markdown2: false,
            convert_br_to_paragraphs: true,
            fix_empty_attr_tags: false,
            fix_stray_p_gt: false,
            collapse_empty_tags: false,
            preserve_asterisk_separator_lines: true,
            allow_ai_markdown_headers: false,
        }
    }
}

/// DeepL / Google Translate: `force_bs_for_traditional` keeps these on BeautifulSoup extraction.
pub fn is_traditional_api(model_spec: &str) -> bool {
    let m = model_spec.trim().to_ascii_lowercase();
    matches!(m.as_str(), "deepl" | "google-translate" | "google-translate-free")
        || m.starts_with("deepl/")
        || m.starts_with("google-translate/")
        || m.starts_with("google-translate-free/")
}

/// `is_on_device_model`: a `local/` model served by Glossarion Mobile's on-device engine, i.e. the
/// endpoint published in `GLOSSARION_LOCAL_LLM_URL` (never set on desktop).
pub fn is_on_device_model(model_spec: &str) -> bool {
    if !model_spec.trim().to_ascii_lowercase().starts_with("local/") {
        return false;
    }
    let published = std::env::var("GLOSSARION_LOCAL_LLM_URL").unwrap_or_default();
    let published = published.trim().trim_end_matches('/');
    !published.is_empty() && published.ends_with("/v1")
}

impl ExtractionSettings {
    /// Read the run's extraction settings. `text_extraction_method` / `file_filtering_level` win; a config
    /// that only has the older `extraction_mode` / `enhanced_filtering` keys is read the way Glossarion
    /// maps them (`owner_state.initialize_extraction_variables`).
    pub fn load(cfg: &ConfigStore, model_spec: &str) -> Self {
        let s = Settings::new(cfg);
        let stored = |key: &str| -> Option<String> {
            cfg.get(key)
                .ok()
                .flatten()
                .and_then(|v| v.as_str().map(|x| x.trim().to_ascii_lowercase()))
                .filter(|x| !x.is_empty())
        };
        let legacy_mode = stored("extraction_mode");
        let method_enhanced = match stored("text_extraction_method") {
            Some(m) => matches!(m.as_str(), "enhanced" | "html2text" | "markdown"),
            None => legacy_mode.as_deref() == Some("enhanced"),
        };
        let level = stored("file_filtering_level")
            .and_then(|v| FilterLevel::parse(&v))
            .or_else(|| match legacy_mode.as_deref() {
                Some("enhanced") => stored("enhanced_filtering").and_then(|v| FilterLevel::parse(&v)),
                Some(other) => FilterLevel::parse(other),
                None => None,
            })
            .unwrap_or(FilterLevel::Smart);
        let forced_standard = method_enhanced
            && s.boolean("force_bs_for_traditional", true)
            && is_traditional_api(model_spec);
        let enhanced = method_enhanced && !forced_standard;
        // html2text never gets `full` (it would print the XML declaration): it uses comprehensive.
        let level = if enhanced && level == FilterLevel::Full {
            FilterLevel::Comprehensive
        } else {
            level
        };
        Self {
            enhanced,
            forced_standard,
            level,
            merging_enabled: !s.boolean("disable_chapter_merging", true),
            preserve_structure: s.boolean("enhanced_preserve_structure", true),
            single_line_break: s.boolean("enhanced_single_line_break", false),
            escape_snob: s.boolean("html2text_escape_snob", false),
            skip_markdown_to_html: s.boolean("skip_markdown_to_html", false),
            use_markdown2: s.boolean("use_markdown2_converter", false),
            convert_br_to_paragraphs: s.boolean("convert_br_to_paragraphs", true),
            fix_empty_attr_tags: s.boolean("fix_empty_attr_tags_extract", false)
                || s.boolean("fix_empty_attr_tags_bs", false),
            fix_stray_p_gt: s.boolean("fix_stray_p_gt_bs", false),
            collapse_empty_tags: s.boolean("remove_excessive_empty_tags_all_models", false)
                || (s.boolean("remove_excessive_empty_tags_on_device", true)
                    && is_on_device_model(model_spec)),
            preserve_asterisk_separator_lines: s.boolean("preserve_asterisk_separator_lines", true),
            allow_ai_markdown_headers: s.boolean("allow_ai_markdown_headers", false),
        }
    }

    /// Marks the chunk cache of a run whose chunks differ from plain body HTML (None for the default).
    pub fn cache_tag(&self) -> Option<String> {
        let mut tags = Vec::new();
        if self.enhanced {
            tags.push("md");
        }
        if self.level == FilterLevel::Full {
            tags.push("full");
        }
        if self.collapse_empty_tags {
            tags.push("collapse");
        }
        if self.fix_stray_p_gt && !self.enhanced {
            tags.push("pgt");
        }
        (!tags.is_empty()).then(|| tags.join("+"))
    }

    /// One line for the run log.
    pub fn describe(&self) -> String {
        let method = if self.enhanced {
            "Enhanced (html2text)"
        } else if self.forced_standard {
            "Standard (BeautifulSoup, forced for DeepL / Google Translate)"
        } else {
            "Standard (BeautifulSoup)"
        };
        format!("{method} · {} filtering", self.level.as_str())
    }

    /// `smart` filtering drops a document with under 10 characters of text and no image (only while
    /// chapter merging is on, as in Glossarion).
    pub fn skips_as_empty(&self, raw_html: &str) -> bool {
        if self.level != FilterLevel::Smart || !self.merging_enabled {
            return false;
        }
        static IMG: OnceLock<Regex> = OnceLock::new();
        let img = IMG.get_or_init(|| Regex::new(r"(?i)<img\b").unwrap());
        if img.is_match(raw_html) {
            return false;
        }
        let body = crate::postprocess::extract_body_inner(raw_html);
        visible_text_strip(&body).chars().count() < 10
    }

    /// The text the model gets for a chapter, before chunking.
    pub fn source_for_model(&self, raw_html: &str) -> String {
        self.source_for_model_with_headings(raw_html).0
    }

    /// [`Self::source_for_model`], and for enhanced extraction the origin of each `#` heading line of the
    /// Markdown (`last_markdown_provenance`): true where the line came from an HTML heading.
    pub fn source_for_model_with_headings(&self, raw_html: &str) -> (String, Option<Vec<bool>>) {
        if self.enhanced {
            let (text, headings) = html_to_enhanced_markdown_with_headings(
                raw_html,
                &Html2TextOptions {
                    escape_snob: self.escape_snob,
                    single_line_break: self.single_line_break,
                    preserve_structure: self.preserve_structure,
                    fix_empty_attr_tags: self.fix_empty_attr_tags,
                },
            );
            return (text, Some(headings));
        }
        (self.source_html_for_model(raw_html), None)
    }

    fn source_html_for_model(&self, raw_html: &str) -> String {
        let mut html = raw_html.to_string();
        if self.fix_stray_p_gt {
            html = glossarion_core::text_fixes::fix_stray_p_gt_artifacts(&html);
        }
        if self.collapse_empty_tags {
            html = collapse_empty_paragraphs(&html);
        }
        html
    }

    /// Chunks of [`Self::source_for_model`]: Markdown splits by lines; `full` keeps the whole document
    /// when it fits in one request (a bigger one is split by its body like the other levels).
    pub fn split_chunks(&self, source: &str, budget: usize, max_elements: Option<usize>) -> Vec<String> {
        let max_elements = max_elements.filter(|n| *n > 0);
        let fits = budget == 0 || count_tokens(source) <= budget;
        if self.enhanced {
            let text = source.trim();
            if fits && max_elements.is_none() {
                return vec![text.to_string()];
            }
            let line_budget = if budget == 0 { usize::MAX / 4 } else { budget };
            return crate::chunker::split_by_lines(text, line_budget, max_elements);
        }
        if self.level == FilterLevel::Full && fits && max_elements.is_none() {
            return vec![source.to_string()];
        }
        split_html_chunks_with(source, budget, &SplitOptions { max_elements })
    }

    /// One translated chunk as chapter HTML: Markdown converted back (enhanced), then the output repairs.
    pub fn finish_chunk(&self, translated: &str) -> String {
        self.finish_chunk_with_headings(translated, None)
    }

    /// [`Self::finish_chunk`] with the heading origins of the chunk's source ([`chunk_heading_origins`]):
    /// unless "Allow AI Markdown Headers" is on, a heading the source did not have is escaped.
    pub fn finish_chunk_with_headings(&self, translated: &str, headings: Option<&[bool]>) -> String {
        let mut out = translated.to_string();
        if self.enhanced {
            if let Some(origins) = headings {
                if !self.allow_ai_markdown_headers {
                    out = escape_untracked_atx_headings(&out, origins);
                }
            }
            if self.skip_markdown_to_html {
                out = markdown_as_plain_paragraphs(&out);
            } else {
                if self.preserve_asterisk_separator_lines {
                    out = protect_asterisk_separator_lines(&out);
                }
                out = markdown_to_html(&out, self.use_markdown2);
                if self.convert_br_to_paragraphs {
                    out = convert_br_to_paragraphs(&out);
                }
            }
        }
        if self.fix_empty_attr_tags {
            out = glossarion_core::text_fixes::fix_empty_attr_tags(&out);
        }
        if self.fix_stray_p_gt && !self.enhanced {
            out = glossarion_core::text_fixes::fix_stray_p_gt_artifacts(&out);
        }
        out
    }

    /// `full` filtering sent the whole document: keep the `<head>` of the translated document (its
    /// translated `<title>`) in the saved chapter instead of the plain one.
    pub fn restore_full_document(&self, translated_raw: &str, sanitized: &str) -> String {
        if self.enhanced || self.level != FilterLevel::Full {
            return sanitized.to_string();
        }
        static HEAD: OnceLock<Regex> = OnceLock::new();
        let head_re = HEAD.get_or_init(|| Regex::new(r"(?is)<head\b[^>]*>(.*?)</head\s*>").unwrap());
        let Some(cap) = head_re.captures(translated_raw) else {
            return sanitized.to_string();
        };
        let inner = cap[1].trim();
        if inner.is_empty() {
            return sanitized.to_string();
        }
        let head = if inner.to_ascii_lowercase().contains("charset") {
            format!("<head>{inner}</head>")
        } else {
            format!("<head><meta charset=\"utf-8\"/>{inner}</head>")
        };
        sanitized.replacen("<head><meta charset=\"utf-8\"/></head>", &head, 1)
    }
}

// ---------------------------------------------------------------------------------------------
// Small text helpers
// ---------------------------------------------------------------------------------------------

fn decode_entities(s: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);").unwrap());
    re.replace_all(s, |c: &Captures| {
        let e = &c[1];
        let ch = if let Some(hex) = e.strip_prefix("#x").or_else(|| e.strip_prefix("#X")) {
            u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
        } else if let Some(dec) = e.strip_prefix('#') {
            dec.parse::<u32>().ok().and_then(char::from_u32)
        } else {
            match e {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{00A0}'),
                "hellip" => Some('\u{2026}'),
                "mdash" => Some('\u{2014}'),
                "ndash" => Some('\u{2013}'),
                "lsquo" => Some('\u{2018}'),
                "rsquo" => Some('\u{2019}'),
                "ldquo" => Some('\u{201C}'),
                "rdquo" => Some('\u{201D}'),
                _ => None,
            }
        };
        ch.map(|c| c.to_string()).unwrap_or_else(|| c[0].to_string())
    })
    .into_owned()
}

fn html_escape_text(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// BeautifulSoup `get_text(strip=True)`: every text node trimmed, joined without separators.
fn visible_text_strip(html: &str) -> String {
    static TAG: OnceLock<Regex> = OnceLock::new();
    let tag = TAG.get_or_init(|| Regex::new(r"(?s)<!--.*?-->|<[^>]*>").unwrap());
    tag.split(html)
        .map(|t| decode_entities(t).trim().to_string())
        .collect::<String>()
}

fn attr_value(attrs: &str, name: &str) -> Option<String> {
    let re = Regex::new(&format!(r#"(?is)(?:^|\s){name}\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))"#)).ok()?;
    re.captures(attrs).map(|c| {
        decode_entities(
            c.get(1)
                .or_else(|| c.get(2))
                .or_else(|| c.get(3))
                .map(|m| m.as_str())
                .unwrap_or(""),
        )
    })
}

// ---------------------------------------------------------------------------------------------
// Excessive empty <p> / <br> runs (`collapse_empty_paragraphs`)
// ---------------------------------------------------------------------------------------------

const BLANK: &str = r"(?:\s|&nbsp;|&#160;|&#x0*a0;)";
const BR: &str = r"(?:<br\b[^>]*>|</br\s*>)";

fn empty_p_pattern() -> String {
    format!(r"<p\b[^>]*?(?:/>|>(?:{BLANK}|{BR})*</p\s*>)")
}

/// A run of empty paragraphs and line breaks becomes at most two `<br/>` (an empty `<p></p>` counts as
/// one break); runs already at most two bare breaks keep their markup. Paragraphs with text are untouched.
pub fn collapse_empty_paragraphs(html: &str) -> String {
    if html.is_empty() || !html.contains('<') {
        return html.to_string();
    }
    static RUN: OnceLock<Regex> = OnceLock::new();
    static ITEM: OnceLock<Regex> = OnceLock::new();
    static EMPTY_P: OnceLock<Regex> = OnceLock::new();
    static BR_RE: OnceLock<Regex> = OnceLock::new();
    let item_pat = format!("(?:{}|{BR})", empty_p_pattern());
    let run = RUN.get_or_init(|| Regex::new(&format!("(?i){item_pat}(?:{BLANK}*{item_pat})*")).unwrap());
    let item = ITEM.get_or_init(|| Regex::new(&format!("(?i){item_pat}")).unwrap());
    let empty_p = EMPTY_P.get_or_init(|| Regex::new(&format!("(?i)^{}$", empty_p_pattern())).unwrap());
    let br_re = BR_RE.get_or_init(|| Regex::new(&format!("(?i){BR}")).unwrap());
    run.replace_all(html, |c: &Captures| {
        let whole = &c[0];
        let mut breaks = 0usize;
        let mut has_paragraph = false;
        for m in item.find_iter(whole) {
            let text = m.as_str();
            if empty_p.is_match(text) {
                has_paragraph = true;
                breaks += br_re.find_iter(text).count().max(1);
            } else {
                breaks += 1;
            }
        }
        if !has_paragraph && breaks <= 2 {
            whole.to_string()
        } else {
            "<br/>".repeat(breaks.min(2))
        }
    })
    .into_owned()
}

// ---------------------------------------------------------------------------------------------
// HTML to Markdown (html2text as EnhancedTextExtractor configures it)
// ---------------------------------------------------------------------------------------------

/// The html2text options the settings control.
#[derive(Debug, Clone, Default)]
pub struct Html2TextOptions {
    pub escape_snob: bool,
    pub single_line_break: bool,
    pub preserve_structure: bool,
    pub fix_empty_attr_tags: bool,
}

const MD_ESCAPABLE: &str = "\\`*_{}[]()#+-.!";
const MD_SNOB_CHARS: &str = "`*_{}[]()#!";

/// html2text's `escape_md_section` for one text run.
fn escape_md_section(text: &str, snob: bool, starts_line: bool) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 8);
    for (i, &c) in chars.iter().enumerate() {
        if c == '\\' && chars.get(i + 1).is_some_and(|n| MD_ESCAPABLE.contains(*n)) {
            out.push_str("\\\\");
        } else if snob && MD_SNOB_CHARS.contains(c) {
            out.push('\\');
            out.push(c);
        } else {
            out.push(c);
        }
    }
    // Line starts that Markdown would read as list markers: "1. ", "+ ", "- ".
    let mut fixed = String::with_capacity(out.len() + 4);
    for (i, line) in out.split('\n').enumerate() {
        if i > 0 {
            fixed.push('\n');
        } else if !starts_line {
            fixed.push_str(line);
            continue;
        }
        let indent_len = line.len() - line.trim_start().len();
        let (indent, rest) = line.split_at(indent_len);
        let digits = rest.chars().take_while(|c| c.is_ascii_digit()).count();
        let after_digits = &rest[digits..];
        if digits > 0
            && after_digits.starts_with('.')
            && after_digits[1..].chars().next().is_some_and(char::is_whitespace)
        {
            fixed.push_str(indent);
            fixed.push_str(&rest[..digits]);
            fixed.push_str("\\.");
            fixed.push_str(&after_digits[1..]);
        } else if rest.starts_with('+') && rest[1..].chars().next().is_some_and(char::is_whitespace) {
            fixed.push_str(indent);
            fixed.push_str("\\+");
            fixed.push_str(&rest[1..]);
        } else if rest.starts_with('-')
            && rest[1..].chars().next().is_some_and(|c| c.is_whitespace() || c == '-')
        {
            fixed.push_str(indent);
            fixed.push_str("\\-");
            fixed.push_str(&rest[1..]);
        } else {
            fixed.push_str(line);
        }
    }
    fixed
}

fn is_cjk_text(text: &str) -> bool {
    let sample: String = text.chars().take(5000).collect();
    let mut korean = 0usize;
    let mut kana = 0usize;
    let mut chinese = 0usize;
    for c in sample.chars() {
        let u = c as u32;
        if (0xAC00..=0xD7AF).contains(&u) {
            korean += 1;
        } else if (0x3040..=0x30FF).contains(&u) {
            kana += 1;
        } else if (0x4E00..=0x9FFF).contains(&u) {
            chinese += 1;
        }
    }
    korean > 50 || kana > 20 || (chinese > 50 && kana < 10)
}

struct MdWriter {
    out: String,
    opts: Html2TextOptions,
    lists: Vec<(bool, usize)>,
    quote_depth: usize,
    pre: bool,
    links: Vec<Option<String>>,
}

impl MdWriter {
    fn trim_trailing_spaces(&mut self) {
        while self.out.ends_with(' ') || self.out.ends_with('\t') {
            self.out.pop();
        }
    }

    fn at_line_start(&self) -> bool {
        self.out.is_empty() || self.out.ends_with('\n')
    }

    /// html2text `p()`: a paragraph break (one newline with Single Line Break, else a blank line).
    fn block(&mut self) {
        self.trim_trailing_spaces();
        if self.out.is_empty() {
            return;
        }
        let want = if self.opts.single_line_break { "\n" } else { "\n\n" };
        if self.out.ends_with(want) {
            return;
        }
        if want == "\n\n" && self.out.ends_with('\n') {
            self.out.push('\n');
        } else if !self.out.ends_with('\n') {
            self.out.push_str(want);
        }
    }

    fn newline(&mut self) {
        self.trim_trailing_spaces();
        if !self.out.is_empty() && !self.out.ends_with('\n') {
            self.out.push('\n');
        }
    }

    fn line_prefix(&mut self) {
        if self.quote_depth > 0 && self.at_line_start() {
            self.out.push_str(&"> ".repeat(self.quote_depth));
        }
    }

    fn text(&mut self, raw: &str) {
        let decoded = decode_entities(raw).replace('\u{00A0}', " ");
        if self.pre {
            self.out.push_str(&decoded);
            return;
        }
        let mut collapsed = String::with_capacity(decoded.len());
        let mut prev_space = self.at_line_start() || self.out.ends_with(' ');
        for c in decoded.chars() {
            if c.is_whitespace() && c != '\u{3000}' {
                if !prev_space {
                    collapsed.push(' ');
                }
                prev_space = true;
            } else {
                collapsed.push(c);
                prev_space = false;
            }
        }
        if collapsed.is_empty() {
            return;
        }
        let starts_line = self.at_line_start();
        self.line_prefix();
        let escaped = escape_md_section(&collapsed, self.opts.escape_snob, starts_line);
        self.out.push_str(&escaped);
    }

    fn raw(&mut self, s: &str) {
        self.line_prefix();
        self.out.push_str(s);
    }
}

/// Chapter HTML as the Markdown html2text gives Glossarion's enhanced extraction: body only, headings
/// as `#`, emphasis (kept with Preserve Structure), lists (`•` with Preserve Structure), `<br>` as a hard
/// break, pictures kept as `<img>` tags and `<ruby>` kept as HTML.
pub fn html_to_enhanced_markdown(html: &str, opts: &Html2TextOptions) -> String {
    html_to_enhanced_markdown_with_headings(html, opts).0
}

/// Marks the text of an HTML heading while the Markdown is written (`_mark_html_headings_for_provenance`).
const HTML_HEADING_MARK: char = '\u{E020}';

fn atx_heading_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(\s{0,3})(#{1,6})(?:\s+|$)").unwrap())
}

/// The ATX heading lines (`#` … `######`) of a Markdown text, in order: `Some(true)` for one that
/// carries the HTML heading mark.
fn record_heading_origins(text: &str) -> (String, Vec<bool>) {
    let mut origins = Vec::new();
    let mut lines = Vec::new();
    for line in text.split('\n') {
        let clean = line.replace(HTML_HEADING_MARK, "");
        if atx_heading_line_re().is_match(&clean) {
            origins.push(line.contains(HTML_HEADING_MARK));
        }
        lines.push(clean);
    }
    (lines.join("\n"), origins)
}

/// The heading origins of each chunk of a chapter's Markdown: the chapter's list cut at each chunk's
/// own heading lines (`async_batch_core` chunk provenance).
pub fn chunk_heading_origins(chunks: &[String], origins: &[bool]) -> Vec<Vec<bool>> {
    let mut offset = 0usize;
    chunks
        .iter()
        .map(|chunk| {
            let count = chunk.split('\n').filter(|l| atx_heading_line_re().is_match(l)).count();
            let start = offset.min(origins.len());
            let end = (offset + count).min(origins.len());
            offset += count;
            origins[start..end].to_vec()
        })
        .collect()
}

/// `_escape_untracked_atx_headings`: a heading line of the translation whose source line was not an
/// HTML heading (or that has no source line) gets a backslash, so it stays a paragraph.
pub fn escape_untracked_atx_headings(text: &str, origins: &[bool]) -> String {
    let mut index = 0usize;
    text.split('\n')
        .map(|line| match atx_heading_line_re().captures(line) {
            Some(c) => {
                let from_html = origins.get(index).copied().unwrap_or(false);
                index += 1;
                if from_html {
                    line.to_string()
                } else {
                    let indent = c.get(1).map(|m| m.as_str()).unwrap_or("");
                    format!("{indent}\\{}", &line[indent.len()..])
                }
            }
            None => line.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `_protect_asterisk_separator_lines`: a line of three or more asterisks is escaped so Markdown keeps it
/// as text instead of drawing a rule.
pub fn protect_asterisk_separator_lines(text: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?m)^([ \t]{0,3})(\*{3,})([ \t]*)(\r?)$").unwrap());
    re.replace_all(text, |c: &Captures| {
        format!("{}{}{}{}", &c[1], "\\*".repeat(c[2].len()), &c[3], &c[4])
    })
    .into_owned()
}

/// [`html_to_enhanced_markdown`] and the origin of each heading line ([`record_heading_origins`]).
pub fn html_to_enhanced_markdown_with_headings(html: &str, opts: &Html2TextOptions) -> (String, Vec<bool>) {
    static STRIP: OnceLock<Regex> = OnceLock::new();
    static RUBY: OnceLock<Regex> = OnceLock::new();
    static TOKEN: OnceLock<Regex> = OnceLock::new();
    let strip = STRIP.get_or_init(|| {
        Regex::new(r"(?is)<\?.*?\?>|<!DOCTYPE[^>]*>|<script\b.*?</script\s*>|<style\b.*?</style\s*>|<noscript\b.*?</noscript\s*>")
            .unwrap()
    });
    let ruby_re = RUBY.get_or_init(|| Regex::new(r"(?is)<ruby\b.*?</ruby\s*>").unwrap());
    let token = TOKEN.get_or_init(|| {
        Regex::new(r#"(?is)<!--.*?-->|<(/?)([a-zA-Z][a-zA-Z0-9:]*)((?:"[^"]*"|'[^']*'|[^>"'])*)>"#).unwrap()
    });

    let body = crate::postprocess::extract_body_inner(html);
    let mut body = strip.replace_all(&body, "").into_owned();
    if opts.fix_empty_attr_tags {
        body = glossarion_core::text_fixes::fix_empty_attr_tags(&body);
    }
    let mut ruby_stash: Vec<String> = Vec::new();
    let body = ruby_re
        .replace_all(&body, |c: &Captures| {
            ruby_stash.push(c[0].to_string());
            format!("\u{E010}{}\u{E011}", ruby_stash.len() - 1)
        })
        .into_owned();

    let mut w = MdWriter {
        out: String::new(),
        opts: opts.clone(),
        lists: Vec::new(),
        quote_depth: 0,
        pre: false,
        links: Vec::new(),
    };
    let mut last = 0usize;
    for m in token.captures_iter(&body) {
        let whole = m.get(0).unwrap();
        if whole.start() > last {
            w.text(&body[last..whole.start()]);
        }
        last = whole.end();
        let Some(name_m) = m.get(2) else { continue };
        let closing = &m[1] == "/";
        let name = name_m.as_str().to_ascii_lowercase();
        let attrs = m.get(3).map(|a| a.as_str()).unwrap_or("");
        match name.as_str() {
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                w.block();
                if !closing {
                    let n = (name.as_bytes()[1] - b'0') as usize;
                    w.raw(&format!("{}{HTML_HEADING_MARK} ", "#".repeat(n)));
                }
            }
            "p" | "div" => w.block(),
            "blockquote" => {
                w.block();
                if closing {
                    w.quote_depth = w.quote_depth.saturating_sub(1);
                } else {
                    w.quote_depth += 1;
                }
            }
            "pre" => {
                w.block();
                w.pre = !closing;
            }
            "ul" | "ol" => {
                if closing {
                    w.lists.pop();
                    if w.lists.is_empty() {
                        w.block();
                    }
                } else {
                    if w.lists.is_empty() {
                        w.block();
                    }
                    w.lists.push((name == "ol", 0));
                }
            }
            "li" => {
                if !closing {
                    w.newline();
                    let depth = w.lists.len().max(1);
                    let mark = match w.lists.last_mut() {
                        Some((true, n)) => {
                            *n += 1;
                            format!("{n}. ")
                        }
                        _ => format!("{} ", if opts.preserve_structure { "•" } else { "*" }),
                    };
                    w.raw(&format!("{}{mark}", "  ".repeat(depth)));
                }
            }
            "br" => {
                w.trim_trailing_spaces();
                w.out.push_str("  \n");
            }
            "hr" => {
                w.block();
                w.raw("* * *");
                w.block();
            }
            "b" | "strong" if opts.preserve_structure => w.raw("**"),
            "i" | "em" if opts.preserve_structure => w.raw("_"),
            "code" | "tt" if !w.pre => w.raw("`"),
            "tr" => w.newline(),
            "td" | "th" if !closing => {
                if !w.at_line_start() {
                    w.raw(" | ");
                }
            }
            "table" => w.block(),
            "img" => {
                let src = attr_value(attrs, "src").unwrap_or_default();
                if !src.is_empty() {
                    let mut tag = format!("<img src='{src}' ");
                    if let Some(width) = attr_value(attrs, "width") {
                        tag.push_str(&format!("width='{width}' "));
                    }
                    if let Some(height) = attr_value(attrs, "height") {
                        tag.push_str(&format!("height='{height}' "));
                    }
                    if let Some(alt) = attr_value(attrs, "alt").filter(|a| !a.is_empty()) {
                        tag.push_str(&format!("alt='{alt}' "));
                    }
                    tag.push_str("/>");
                    w.raw(&tag);
                }
            }
            "a" => {
                if !closing {
                    let href = attr_value(attrs, "href").filter(|h| !h.trim().is_empty());
                    if href.is_some() {
                        w.raw("[");
                    }
                    w.links.push(href);
                } else if let Some(Some(href)) = w.links.pop() {
                    w.out.push_str(&format!("](<{href}>)"));
                }
            }
            _ => {}
        }
    }
    if last < body.len() {
        w.text(&body[last..]);
    }

    let mut text = w.out;
    let cjk = is_cjk_text(&text);
    if !opts.preserve_structure && !cjk {
        text = aggressive_markdown_cleanup(&text);
    }
    static BLANKS: OnceLock<Regex> = OnceLock::new();
    static SPACES: OnceLock<Regex> = OnceLock::new();
    static CJK_SPACES: OnceLock<Regex> = OnceLock::new();
    let blanks = BLANKS.get_or_init(|| Regex::new(r"\n{3,}").unwrap());
    text = blanks.replace_all(&text, "\n\n").into_owned();
    if cjk {
        let re = CJK_SPACES.get_or_init(|| Regex::new(r" {3,}").unwrap());
        text = re.replace_all(&text, "  ").into_owned();
    } else {
        let re = SPACES.get_or_init(|| Regex::new(r" {2,}").unwrap());
        text = re.replace_all(&text, " ").into_owned();
    }
    for invisible in ['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}', '\u{2060}'] {
        text = text.replace(invisible, "");
    }
    let mut text = text.trim().to_string();
    for (i, ruby) in ruby_stash.iter().enumerate() {
        text = text.replace(&format!("\u{E010}{i}\u{E011}"), ruby);
    }
    record_heading_origins(&text)
}

/// `_clean_text_cjk_aware` without Preserve Structure: Markdown markup removed from non-CJK text.
fn aggressive_markdown_cleanup(text: &str) -> String {
    static RULES: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    let rules = RULES.get_or_init(|| {
        vec![
            (Regex::new(r"(?m)^#{4,}[\s\x{E020}]*").unwrap(), ""), // and the HTML heading mark
            (Regex::new(r"\*\*(.*?)\*\*").unwrap(), "$1"),
            (Regex::new(r"\*(.*?)\*").unwrap(), "$1"),
            (Regex::new(r"__(.*?)__").unwrap(), "$1"),
            (Regex::new(r"_(.*?)_").unwrap(), "$1"),
            (Regex::new(r"\[([^\]]+)\]\([^)]+\)").unwrap(), "$1"),
            (Regex::new(r"!\[([^\]]*)\]\([^)]+\)").unwrap(), ""),
            (Regex::new(r"`([^`]+)`").unwrap(), "$1"),
            (Regex::new(r"(?s)```[^`]*```").unwrap(), ""),
            (Regex::new(r"(?m)^[-*+]\s+").unwrap(), ""),
            (Regex::new(r"(?m)^\d+\.\s+").unwrap(), ""),
            (Regex::new(r"(?m)^>\s+").unwrap(), ""),
            (Regex::new(r"(?m)^[-_*]{3,}$").unwrap(), ""),
        ]
    });
    let mut out = text.to_string();
    for (re, rep) in rules {
        out = re.replace_all(&out, *rep).into_owned();
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Markdown to HTML (Python-Markdown with nl2br / sane_lists / fenced_code and no setext headers, or
// markdown2 with cuddled-lists / break-on-newline / smarty-pants)
// ---------------------------------------------------------------------------------------------

const BLOCK_TAGS: &[&str] = &[
    "address", "article", "aside", "blockquote", "details", "div", "dl", "fieldset", "figcaption",
    "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "main", "nav",
    "ol", "p", "pre", "section", "table", "ul",
];

fn starts_with_block_tag(line: &str) -> bool {
    let t = line.trim_start();
    let Some(rest) = t.strip_prefix('<') else { return false };
    let rest = rest.strip_prefix('/').unwrap_or(rest);
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase();
    BLOCK_TAGS.contains(&name.as_str())
}

fn atx_heading(line: &str) -> Option<(usize, String)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^\s{0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$").unwrap());
    let c = re.captures(line)?;
    let level = c[1].len();
    let mut content = c.get(2).map(|m| m.as_str().to_string()).unwrap_or_default();
    // closing hashes
    let trimmed = content.trim_end_matches('#');
    if trimmed.len() != content.len() && (trimmed.is_empty() || trimmed.ends_with(' ')) {
        content = trimmed.trim_end().to_string();
    }
    Some((level, content))
}

fn is_hr(line: &str) -> bool {
    let t = line.trim();
    let Some(first) = t.chars().next() else { return false };
    if !matches!(first, '-' | '*' | '_') {
        return false;
    }
    let marks = t.chars().filter(|c| *c == first).count();
    marks >= 3 && t.chars().all(|c| c == first || c == ' ' || c == '\t')
}

fn list_item(line: &str) -> Option<(bool, String)> {
    static UL: OnceLock<Regex> = OnceLock::new();
    static OL: OnceLock<Regex> = OnceLock::new();
    let ul = UL.get_or_init(|| Regex::new(r"^\s{0,3}[*+-][ \t]+(.*)$").unwrap());
    let ol = OL.get_or_init(|| Regex::new(r"^\s{0,3}\d+\.[ \t]+(.*)$").unwrap());
    if let Some(c) = ul.captures(line) {
        return Some((false, c[1].to_string()));
    }
    ol.captures(line).map(|c| (true, c[1].to_string()))
}

fn blockquote_line(line: &str) -> Option<String> {
    let t = line.trim_start();
    if line.len() - t.len() > 3 {
        return None;
    }
    let rest = t.strip_prefix('>')?;
    Some(rest.strip_prefix(' ').unwrap_or(rest).to_string())
}

struct MdBlocks<'a> {
    html: String,
    para: Vec<String>,
    list: Option<(bool, Vec<String>)>,
    quote: Vec<String>,
    markdown2: &'a bool,
}

impl MdBlocks<'_> {
    fn flush_para(&mut self) {
        if self.para.is_empty() {
            return;
        }
        let lines = std::mem::take(&mut self.para);
        if starts_with_block_tag(&lines[0]) {
            self.html.push_str(&lines.join("\n"));
            self.html.push('\n');
            return;
        }
        let body = lines
            .iter()
            .map(|l| inline_markdown(l.trim(), *self.markdown2))
            .collect::<Vec<_>>()
            .join("<br />\n");
        self.html.push_str(&format!("<p>{body}</p>\n"));
    }

    fn flush_list(&mut self) {
        let Some((ordered, items)) = self.list.take() else { return };
        let tag = if ordered { "ol" } else { "ul" };
        self.html.push_str(&format!("<{tag}>\n"));
        for item in items {
            let inner = item
                .split('\n')
                .map(|l| inline_markdown(l.trim(), *self.markdown2))
                .collect::<Vec<_>>()
                .join("<br />\n");
            self.html.push_str(&format!("<li>{inner}</li>\n"));
        }
        self.html.push_str(&format!("</{tag}>\n"));
    }

    fn flush_quote(&mut self) {
        if self.quote.is_empty() {
            return;
        }
        let inner = std::mem::take(&mut self.quote).join("\n");
        self.html.push_str("<blockquote>\n");
        self.html.push_str(&markdown_blocks(&inner, *self.markdown2));
        self.html.push_str("</blockquote>\n");
    }

    fn flush_all(&mut self) {
        self.flush_para();
        self.flush_list();
        self.flush_quote();
    }
}

fn markdown_blocks(text: &str, markdown2: bool) -> String {
    let mut b = MdBlocks {
        html: String::new(),
        para: Vec::new(),
        list: None,
        quote: Vec::new(),
        markdown2: &markdown2,
    };
    let mut code: Option<Vec<String>> = None;
    for raw in text.split('\n') {
        if let Some(lines) = code.as_mut() {
            if raw.trim_start().starts_with("```") {
                let body = html_escape_text(&lines.join("\n"));
                b.html.push_str(&format!("<pre><code>{body}\n</code></pre>\n"));
                code = None;
            } else {
                lines.push(raw.to_string());
            }
            continue;
        }
        let line = raw.trim_end();
        if line.trim().is_empty() {
            b.flush_all();
            continue;
        }
        if line.trim_start().starts_with("```") {
            b.flush_all();
            code = Some(Vec::new());
            continue;
        }
        if let Some(q) = blockquote_line(line) {
            b.flush_para();
            b.flush_list();
            b.quote.push(q);
            continue;
        }
        if !b.quote.is_empty() {
            // lazy continuation of the quoted paragraph
            b.quote.push(line.to_string());
            continue;
        }
        if let Some((level, content)) = atx_heading(line) {
            b.flush_all();
            b.html.push_str(&format!("<h{level}>{}</h{level}>\n", inline_markdown(&content, markdown2)));
            continue;
        }
        if is_hr(line) {
            b.flush_all();
            b.html.push_str("<hr />\n");
            continue;
        }
        if let Some((ordered, item)) = list_item(line) {
            if !b.para.is_empty() && !markdown2 {
                // Python-Markdown needs a blank line before a list (markdown2's cuddled-lists does not)
                b.para.push(line.to_string());
                continue;
            }
            b.flush_para();
            let same_kind = matches!(b.list, Some((o, _)) if o == ordered);
            if same_kind {
                if let Some((_, items)) = b.list.as_mut() {
                    items.push(item);
                }
            } else {
                b.flush_list();
                b.list = Some((ordered, vec![item]));
            }
            continue;
        }
        if let Some((_, items)) = b.list.as_mut() {
            // continuation (indented or lazy) of the last list item
            if let Some(last) = items.last_mut() {
                last.push('\n');
                last.push_str(line.trim());
            }
            continue;
        }
        b.para.push(line.to_string());
    }
    if let Some(lines) = code {
        let body = html_escape_text(&lines.join("\n"));
        b.html.push_str(&format!("<pre><code>{body}\n</code></pre>\n"));
    }
    b.flush_all();
    b.html
}

/// Translated Markdown as HTML (`convert_enhanced_text_to_html`): `markdown2` picks the markdown2
/// converter (cuddled lists, smart quotes and dashes) instead of Python-Markdown.
pub fn markdown_to_html(text: &str, markdown2: bool) -> String {
    let text = text.replace("\r\n", "\n");
    // angle-bracket prose (<Status Window>) is escaped before conversion; real tags stay
    let text = crate::postprocess::escape_invalid_html_tags(&text);
    let html = markdown_blocks(&text, markdown2);
    let html = html.trim().to_string();
    if html.contains("<p>") || html.is_empty() {
        return html;
    }
    // no paragraphs at all: wrap bare text lines
    html.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .map(|l| {
            if !l.starts_with('<') && !l.ends_with('>') {
                format!("<p>{l}</p>")
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Skip Markdown to HTML: the translated text is kept as written (no Markdown converted to tags), one
/// paragraph per line so the chapter file still reads.
pub fn markdown_as_plain_paragraphs(text: &str) -> String {
    let escaped = crate::postprocess::escape_invalid_html_tags(&text.replace("\r\n", "\n"));
    static AMP: OnceLock<Regex> = OnceLock::new();
    let amp = AMP.get_or_init(|| Regex::new(r"&(#[0-9]+;|#[xX][0-9a-fA-F]+;|[A-Za-z][A-Za-z0-9]*;)?").unwrap());
    escaped
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| {
            let l = amp.replace_all(l, |c: &Captures| {
                if c.get(1).is_some() {
                    c[0].to_string()
                } else {
                    "&amp;".to_string()
                }
            });
            format!("<p>{l}</p>")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn stash(store: &mut Vec<String>, value: String) -> String {
    store.push(value);
    format!("\u{E000}{}\u{E001}", store.len() - 1)
}

fn inline_markdown(text: &str, markdown2: bool) -> String {
    static CODE: OnceLock<Regex> = OnceLock::new();
    static ESC: OnceLock<Regex> = OnceLock::new();
    static TAG: OnceLock<Regex> = OnceLock::new();
    static IMG: OnceLock<Regex> = OnceLock::new();
    static LINK: OnceLock<Regex> = OnceLock::new();
    static AMP: OnceLock<Regex> = OnceLock::new();
    static BOLD: OnceLock<Regex> = OnceLock::new();
    static BOLD_U: OnceLock<Regex> = OnceLock::new();
    static EM: OnceLock<Regex> = OnceLock::new();
    static EM_U: OnceLock<Regex> = OnceLock::new();
    static SLOT: OnceLock<Regex> = OnceLock::new();
    let code = CODE.get_or_init(|| Regex::new(r"`([^`]+)`").unwrap());
    let esc = ESC.get_or_init(|| Regex::new(r"\\([\\`*_{}\[\]()#+\-.!>~|])").unwrap());
    let tag = TAG.get_or_init(|| Regex::new(r#"</?[A-Za-z][A-Za-z0-9:-]*(?:\s(?:"[^"]*"|'[^']*'|[^>"'])*)?/?>"#).unwrap());
    let img = IMG.get_or_init(|| {
        Regex::new(r#"!\[([^\]]*)\]\((?:<([^>]*)>|([^)\s]+))(?:\s+"[^"]*")?\)"#).unwrap()
    });
    let link = LINK.get_or_init(|| {
        Regex::new(r#"\[([^\]]+)\]\((?:<([^>]*)>|([^)\s]+))(?:\s+"[^"]*")?\)"#).unwrap()
    });
    let amp = AMP.get_or_init(|| Regex::new(r"&(#[0-9]+;|#[xX][0-9a-fA-F]+;|[A-Za-z][A-Za-z0-9]*;)?").unwrap());
    let bold = BOLD.get_or_init(|| Regex::new(r"\*\*(\S(?:[^*]*?\S)?)\*\*").unwrap());
    let bold_u = BOLD_U.get_or_init(|| Regex::new(r"(^|[^\w])__(\S(?:[^_]*?\S)?)__($|[^\w])").unwrap());
    let em = EM.get_or_init(|| Regex::new(r"\*(\S(?:[^*]*?\S)?)\*").unwrap());
    let em_u = EM_U.get_or_init(|| Regex::new(r"(^|[^\w])_(\S(?:[^_]*?\S)?)_($|[^\w])").unwrap());
    let slot = SLOT.get_or_init(|| Regex::new("\u{E000}([0-9]+)\u{E001}").unwrap());

    let mut store: Vec<String> = Vec::new();
    let s = code
        .replace_all(text, |c: &Captures| {
            let v = format!("<code>{}</code>", html_escape_text(&c[1]));
            stash(&mut store, v)
        })
        .into_owned();
    let s = esc
        .replace_all(&s, |c: &Captures| {
            let ch = &c[1];
            let v = match ch {
                "<" => "&lt;".to_string(),
                ">" => "&gt;".to_string(),
                "&" => "&amp;".to_string(),
                other => other.to_string(),
            };
            stash(&mut store, v)
        })
        .into_owned();
    let s = tag.replace_all(&s, |c: &Captures| stash(&mut store, c[0].to_string())).into_owned();
    let s = img
        .replace_all(&s, |c: &Captures| {
            let src = c.get(2).or_else(|| c.get(3)).map(|m| m.as_str()).unwrap_or("");
            let v = format!(
                "<img alt=\"{}\" src=\"{}\" />",
                c[1].replace('"', "&quot;"),
                src.replace('"', "&quot;")
            );
            stash(&mut store, v)
        })
        .into_owned();
    let s = link
        .replace_all(&s, |c: &Captures| {
            let href = c.get(2).or_else(|| c.get(3)).map(|m| m.as_str()).unwrap_or("");
            let open = stash(&mut store, format!("<a href=\"{}\">", href.replace('"', "&quot;")));
            let close = stash(&mut store, "</a>".to_string());
            format!("{open}{}{close}", &c[1])
        })
        .into_owned();
    let s = amp
        .replace_all(&s, |c: &Captures| {
            if c.get(1).is_some() {
                c[0].to_string()
            } else {
                "&amp;".to_string()
            }
        })
        .into_owned();
    let s = bold.replace_all(&s, "<strong>$1</strong>").into_owned();
    let s = bold_u.replace_all(&s, "$1<strong>$2</strong>$3").into_owned();
    let s = em.replace_all(&s, "<em>$1</em>").into_owned();
    let s = em_u.replace_all(&s, "$1<em>$2</em>$3").into_owned();
    let mut s = if markdown2 { smarty_pants(&s) } else { s };
    // restore (stashed values may hold other stashes)
    for _ in 0..4 {
        if !s.contains('\u{E000}') {
            break;
        }
        s = slot
            .replace_all(&s, |c: &Captures| {
                c[1].parse::<usize>()
                    .ok()
                    .and_then(|i| store.get(i).cloned())
                    .unwrap_or_default()
            })
            .into_owned();
    }
    s
}

/// markdown2's `smarty-pants`: curly quotes, en/em dashes and the ellipsis, as entities.
fn smarty_pants(text: &str) -> String {
    let s = text.replace("---", "&#8212;").replace("--", "&#8211;").replace("...", "&#8230;");
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len() + 16);
    let mut in_tag = false;
    for (i, &c) in chars.iter().enumerate() {
        if c == '<' {
            in_tag = true;
        } else if c == '>' {
            in_tag = false;
        }
        if in_tag || !(c == '"' || c == '\'') {
            out.push(c);
            continue;
        }
        let prev = if i == 0 { None } else { Some(chars[i - 1]) };
        let opening = match prev {
            None => true,
            Some(p) => p.is_whitespace() || "([{-\u{2014}\u{2013}/\u{E001}>".contains(p),
        };
        let entity = match (c, opening) {
            ('"', true) => "&#8220;",
            ('"', false) => "&#8221;",
            ('\'', true) => "&#8216;",
            _ => "&#8217;",
        };
        out.push_str(entity);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// <br> to paragraphs (`convert_br_to_paragraphs`)
// ---------------------------------------------------------------------------------------------

fn split_paragraph_inner(inner: &str) -> Vec<String> {
    static TOKEN: OnceLock<Regex> = OnceLock::new();
    static NAME: OnceLock<Regex> = OnceLock::new();
    let token = TOKEN.get_or_init(|| {
        Regex::new(r#"(?is)<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<![^>]*>|</?[A-Za-z][\w:.-]*\b(?:[^>"']|"[^"]*"|'[^']*')*/?\s*>"#).unwrap()
    });
    let name_re = NAME.get_or_init(|| Regex::new(r"(?i)^<\s*(/)?\s*([A-Za-z][\w:.-]*)\b").unwrap());
    const VOID: &[&str] = &[
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
        "track", "wbr",
    ];
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut open: Vec<(String, String)> = Vec::new();
    let mut cursor = 0usize;
    let mut strip_leading = false;
    for m in token.find_iter(inner) {
        let mut raw_text = &inner[cursor..m.start()];
        if strip_leading {
            raw_text = raw_text.trim_start_matches(['\r', '\n']);
            if !raw_text.is_empty() {
                strip_leading = false;
            }
        }
        current.push_str(raw_text);
        let tok = m.as_str();
        cursor = m.end();
        let Some(nc) = name_re.captures(tok) else {
            current.push_str(tok);
            continue;
        };
        let tag_name = nc[2].to_ascii_lowercase();
        let is_closing = nc.get(1).is_some();
        let self_closing = tok.trim_end().ends_with("/>");
        if tag_name == "br" && !is_closing {
            for (n, _) in open.iter().rev() {
                current.push_str(&format!("</{n}>"));
            }
            segments.push(std::mem::take(&mut current));
            for (_, t) in &open {
                current.push_str(t);
            }
            strip_leading = true;
            continue;
        }
        current.push_str(tok);
        if is_closing {
            if let Some(idx) = open.iter().rposition(|(n, _)| *n == tag_name) {
                open.truncate(idx);
            }
        } else if !VOID.contains(&tag_name.as_str()) && !self_closing {
            open.push((tag_name, tok.to_string()));
        }
    }
    let mut rest = &inner[cursor..];
    if strip_leading {
        rest = rest.trim_start_matches(['\r', '\n']);
    }
    current.push_str(rest);
    for (n, _) in open.iter().rev() {
        current.push_str(&format!("</{n}>"));
    }
    segments.push(current);
    segments
}

fn segment_has_content(segment: &str) -> bool {
    static CONTENT: OnceLock<Regex> = OnceLock::new();
    static TOKEN: OnceLock<Regex> = OnceLock::new();
    let content = CONTENT.get_or_init(|| {
        Regex::new(r"(?i)<(?:audio|canvas|embed|figure|iframe|img|math|object|picture|svg|video)\b").unwrap()
    });
    if content.is_match(segment) {
        return true;
    }
    let token = TOKEN.get_or_init(|| {
        Regex::new(r#"(?is)<!--.*?-->|<!\[CDATA\[.*?\]\]>|<\?.*?\?>|<![^>]*>|</?[A-Za-z][\w:.-]*\b(?:[^>"']|"[^"]*"|'[^']*')*/?\s*>"#).unwrap()
    });
    let visible = token.replace_all(segment, "");
    !decode_entities(&visible).replace('\u{00A0}', " ").trim().is_empty()
}

/// Split `<br>`-separated content inside `<p>` into sibling paragraphs (inline tags spanning a break are
/// closed and reopened); everything outside paragraphs stays byte-for-byte.
pub fn convert_br_to_paragraphs(content: &str) -> String {
    let lc = content.to_ascii_lowercase();
    if !lc.contains("<br") || !lc.contains("<p") {
        return content.to_string();
    }
    static OPEN: OnceLock<Regex> = OnceLock::new();
    static END: OnceLock<Regex> = OnceLock::new();
    let open_re = OPEN.get_or_init(|| Regex::new(r#"(?is)<p\b(?:[^>"']|"[^"]*"|'[^']*')*>"#).unwrap());
    let end_re = END.get_or_init(|| {
        Regex::new(
            r"(?is)(</p\s*>)|<(?:address|article|aside|blockquote|details|dialog|div|dl|fieldset|figcaption|figure|footer|form|h[1-6]|header|hgroup|hr|main|menu|nav|ol|p|pre|search|section|table|ul)\b|</(?:address|article|aside|blockquote|body|details|dialog|div|fieldset|figcaption|figure|footer|form|header|hgroup|html|li|main|nav|section|td|th)\s*>",
        )
        .unwrap()
    });
    let mut out = String::with_capacity(content.len() + 32);
    let mut pos = 0usize;
    while let Some(m) = open_re.find_at(content, pos) {
        out.push_str(&content[pos..m.start()]);
        let inner_start = m.end();
        let (inner_end, close) = match end_re.captures_at(content, inner_start) {
            Some(c) => {
                let whole = c.get(0).unwrap();
                match c.get(1) {
                    Some(cl) => (whole.start(), Some(cl.as_str().to_string())),
                    None => (whole.start(), None),
                }
            }
            None => (content.len(), None),
        };
        let inner = &content[inner_start..inner_end];
        let after = inner_end + close.as_ref().map(|c| c.len()).unwrap_or(0);
        if !inner.to_ascii_lowercase().contains("<br") {
            out.push_str(&content[m.start()..after]);
        } else {
            let opening = m.as_str();
            let closing = close.clone().unwrap_or_else(|| "</p>".to_string());
            for seg in split_paragraph_inner(inner) {
                if segment_has_content(&seg) {
                    out.push_str(opening);
                    out.push_str(&seg);
                    out.push_str(&closing);
                }
            }
        }
        pos = after;
    }
    out.push_str(&content[pos..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::config::ConfigStore;
    use glossarion_core::db::Db;
    use serde_json::json;

    fn store(values: serde_json::Value) -> (tempfile::TempDir, ConfigStore) {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(&dir.path().join("cfg.db")).unwrap();
        let cfg = ConfigStore::new(db);
        cfg.patch(values.as_object().unwrap()).unwrap();
        (dir, cfg)
    }

    #[test]
    fn settings_follow_new_keys_then_legacy_keys() {
        let (_d, cfg) = store(json!({}));
        let ex = ExtractionSettings::load(&cfg, "gpt-4o");
        assert!(!ex.enhanced);
        assert_eq!(ex.level, FilterLevel::Smart);
        assert!(ex.convert_br_to_paragraphs);

        let (_d, cfg) = store(json!({ "extraction_mode": "enhanced", "enhanced_filtering": "full" }));
        let ex = ExtractionSettings::load(&cfg, "gpt-4o");
        assert!(ex.enhanced);
        // html2text never runs on the full document
        assert_eq!(ex.level, FilterLevel::Comprehensive);

        let (_d, cfg) = store(json!({ "extraction_mode": "comprehensive" }));
        assert_eq!(ExtractionSettings::load(&cfg, "gpt-4o").level, FilterLevel::Comprehensive);

        let (_d, cfg) = store(json!({
            "extraction_mode": "enhanced",
            "text_extraction_method": "standard",
            "file_filtering_level": "full"
        }));
        let ex = ExtractionSettings::load(&cfg, "gpt-4o");
        assert!(!ex.enhanced);
        assert_eq!(ex.level, FilterLevel::Full);

        let (_d, cfg) = store(json!({ "text_extraction_method": "enhanced" }));
        let ex = ExtractionSettings::load(&cfg, "google-translate-free/auto");
        assert!(!ex.enhanced && ex.forced_standard);
        let (_d, cfg) = store(json!({ "text_extraction_method": "enhanced", "force_bs_for_traditional": false }));
        assert!(ExtractionSettings::load(&cfg, "deepl").enhanced);

        let (_d, cfg) = store(json!({ "fix_empty_attr_tags_bs": true, "remove_excessive_empty_tags_all_models": true }));
        let ex = ExtractionSettings::load(&cfg, "gpt-4o");
        assert!(ex.fix_empty_attr_tags && ex.collapse_empty_tags);
        // the on-device switch only applies to Glossarion Mobile's on-device engine
        let (_d, cfg) = store(json!({}));
        assert!(!ExtractionSettings::load(&cfg, "local/qwen").collapse_empty_tags);
    }

    #[test]
    fn full_level_sends_the_whole_document_and_keeps_its_head() {
        let doc = "<html><head><title>제1장</title></head><body><p>안녕</p></body></html>";
        let ex = ExtractionSettings { level: FilterLevel::Full, ..Default::default() };
        assert_eq!(ex.split_chunks(doc, 10_000, None), vec![doc.to_string()]);
        let smart = ExtractionSettings::default();
        let body_only = smart.split_chunks(doc, 10_000, None);
        assert!(body_only.concat().contains("안녕") && !body_only.concat().contains("<title>"));
        let translated = "<html><head><title>Chapter 1</title></head><body><p>Hi</p></body></html>";
        let sanitized = crate::postprocess::sanitize_translated_html(doc, translated);
        let kept = ex.restore_full_document(translated, &sanitized);
        assert!(kept.contains("<title>Chapter 1</title>"));
        assert!(kept.contains("charset"));
        assert_eq!(smart.restore_full_document(translated, &sanitized), sanitized);
    }

    #[test]
    fn smart_skips_near_empty_documents_only_with_merging() {
        let ex = ExtractionSettings { merging_enabled: true, ..Default::default() };
        assert!(ex.skips_as_empty("<html><body><p> * * </p></body></html>"));
        assert!(!ex.skips_as_empty("<html><body><p>x</p><img src='a.jpg'/></body></html>"));
        assert!(!ex.skips_as_empty("<html><body><p>A real sentence here.</p></body></html>"));
        let no_merge = ExtractionSettings::default();
        assert!(!no_merge.skips_as_empty("<html><body><p>*</p></body></html>"));
        let comp = ExtractionSettings { merging_enabled: true, level: FilterLevel::Comprehensive, ..Default::default() };
        assert!(!comp.skips_as_empty("<html><body><p>*</p></body></html>"));
    }

    #[test]
    fn enhanced_markdown_follows_the_html2text_options() {
        let html = "<html><head><title>t</title><style>p{}</style></head><body><h1>Chapter 1</h1><p>Hello <b>big</b> <i>world</i>.<br/>Next &amp; last</p><ul><li>one</li></ul><p>1. not a list (x)</p><img src=\"a.jpg\" alt=\"pic\"/></body></html>";
        let md = html_to_enhanced_markdown(html, &Html2TextOptions { preserve_structure: true, ..Default::default() });
        assert!(md.starts_with("# Chapter 1\n\nHello **big** _world_."));
        assert!(md.contains("Next & last"));
        assert!(md.contains("• one"));
        assert!(md.contains("1\\. not a list (x)"));
        assert!(md.contains("<img src='a.jpg' alt='pic' />"));
        assert!(!md.contains("p{}"));

        let snob = html_to_enhanced_markdown(html, &Html2TextOptions { escape_snob: true, preserve_structure: true, ..Default::default() });
        assert!(snob.contains("\\(x\\)"));

        let single = html_to_enhanced_markdown(
            "<body><p>One</p><p>Two</p></body>",
            &Html2TextOptions { single_line_break: true, preserve_structure: true, ..Default::default() },
        );
        assert_eq!(single, "One\nTwo");
        let double = html_to_enhanced_markdown("<body><p>One</p><p>Two</p></body>", &Html2TextOptions { preserve_structure: true, ..Default::default() });
        assert_eq!(double, "One\n\nTwo");

        let plain = html_to_enhanced_markdown("<body><p>Hello <b>big</b> world</p><ul><li>a</li></ul></body>", &Html2TextOptions::default());
        assert!(!plain.contains("**"));

        let fixed = html_to_enhanced_markdown(
            "<body><p>A <status effects=\"\" high=\"\"></status> B</p></body>",
            &Html2TextOptions { fix_empty_attr_tags: true, preserve_structure: true, ..Default::default() },
        );
        assert!(fixed.contains("<status effects high>"));
    }

    #[test]
    fn markdown_converts_back_with_either_converter() {
        let md = "# Chapter 1\n\nHe said \"hi\" -- and **left**.\nNext line\n\n* * *\n\n<img src='a.jpg' />\n\nText\n- item";
        let html = markdown_to_html(md, false);
        assert!(html.contains("<h1>Chapter 1</h1>"));
        assert!(html.contains("<p>He said \"hi\" -- and <strong>left</strong>.<br />\nNext line</p>"));
        assert!(html.contains("<hr />"));
        assert!(html.contains("<img src='a.jpg' />"));
        // Python-Markdown: no list without a blank line before it
        assert!(html.contains("Text<br />\n- item"));
        let html2 = markdown_to_html(md, true);
        assert!(html2.contains("&#8220;hi&#8221; &#8211; and"));
        assert!(html2.contains("<li>item</li>"));
        // escapes, links and prose angle brackets
        let html = markdown_to_html("1\\. Not a list [link](<a.xhtml#n>) <Status Window> R&D", false);
        assert!(html.contains("1. Not a list <a href=\"a.xhtml#n\">link</a> &lt;Status Window&gt; R&amp;D"));
    }

    #[test]
    fn ai_headings_and_asterisk_separators_follow_their_settings() {
        let (md, origins) = html_to_enhanced_markdown_with_headings(
            "<body><h1>Chapter 1</h1><p>Text</p></body>",
            &Html2TextOptions::default(),
        );
        assert!(md.contains("# Chapter 1") && !md.contains(HTML_HEADING_MARK));
        assert_eq!(origins, vec![true]);
        // the model turned a paragraph into a heading: escaped unless AI headings are allowed
        let ex = ExtractionSettings { enhanced: true, ..Default::default() };
        let out = ex.finish_chunk_with_headings("# Chapter 1\n\n## Sudden heading\n\nText", Some(&origins));
        assert!(out.contains("<h1>Chapter 1</h1>"));
        assert!(!out.contains("<h2>") && out.contains("## Sudden heading"));
        let allow = ExtractionSettings { enhanced: true, allow_ai_markdown_headers: true, ..Default::default() };
        assert!(allow.finish_chunk_with_headings("# Chapter 1\n\n## Sudden heading", Some(&origins)).contains("<h2>"));
        // chunk slices follow each chunk's own heading lines
        let chunks = vec!["# A\ntext".to_string(), "no heading".to_string(), "## B\n# C".to_string()];
        assert_eq!(
            chunk_heading_origins(&chunks, &[true, false, true]),
            vec![vec![true], vec![], vec![false, true]]
        );
        // a `***` line stays text by default; off, it is a rule
        assert_eq!(protect_asterisk_separator_lines("a\n***\n  ****  \nb"), "a\n\\*\\*\\*\n  \\*\\*\\*\\*  \nb");
        let sep = ex.finish_chunk("Before\n\n***\n\nAfter");
        assert!(sep.contains("***") && !sep.contains("<hr"));
        let rule = ExtractionSettings { enhanced: true, preserve_asterisk_separator_lines: false, ..Default::default() };
        assert!(rule.finish_chunk("Before\n\n***\n\nAfter").contains("<hr"));
    }

    #[test]
    fn br_runs_become_paragraphs() {
        assert_eq!(
            convert_br_to_paragraphs("<p class=\"x\">First<br/>Second<br /><br/></p><ul><li>a<br/>b</li></ul>"),
            "<p class=\"x\">First</p><p class=\"x\">Second</p><ul><li>a<br/>b</li></ul>"
        );
        assert_eq!(
            convert_br_to_paragraphs("<p>A <em>b<br/>c</em> d</p>"),
            "<p>A <em>b</em></p><p><em>c</em> d</p>"
        );
        let ex = ExtractionSettings { enhanced: true, ..Default::default() };
        assert_eq!(ex.finish_chunk("One\nTwo"), "<p>One</p><p>Two</p>");
        let keep_br = ExtractionSettings { enhanced: true, convert_br_to_paragraphs: false, ..Default::default() };
        assert_eq!(keep_br.finish_chunk("One\nTwo"), "<p>One<br />\nTwo</p>");
        let skip = ExtractionSettings { enhanced: true, skip_markdown_to_html: true, ..Default::default() };
        assert_eq!(skip.finish_chunk("# Title\n\n**bold** & co"), "<p># Title</p>\n<p>**bold** &amp; co</p>");
    }

    #[test]
    fn output_repairs_and_empty_tag_collapse() {
        let ex = ExtractionSettings { fix_empty_attr_tags: true, fix_stray_p_gt: true, ..Default::default() };
        assert!(ex.finish_chunk("<p>Hi <unique ability=\"\"></unique></p>").contains("Hi &lt;unique ability&gt;"));
        assert_eq!(ex.finish_chunk("Hello.p&gt;\nWorld"), "Hello.World");
        assert_eq!(ExtractionSettings::default().finish_chunk("Hello.p&gt;"), "Hello.p&gt;");

        assert_eq!(
            collapse_empty_paragraphs("<p>a</p><p><br/></p><p><br/></p><p>&nbsp;</p><p>b</p>"),
            "<p>a</p><br/><br/><p>b</p>"
        );
        assert_eq!(collapse_empty_paragraphs("x<br/><br/>y"), "x<br/><br/>y");
        assert_eq!(collapse_empty_paragraphs("x<br/><br/><br/>y"), "x<br/><br/>y");
        let ex = ExtractionSettings { collapse_empty_tags: true, ..Default::default() };
        assert_eq!(ex.source_for_model("<p>a</p><p></p><p></p><p></p>"), "<p>a</p><br/><br/>");
    }
}
