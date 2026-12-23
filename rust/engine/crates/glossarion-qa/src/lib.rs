use anyhow::Result;
use glossarion_core::glossary::GlossaryTerm;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

pub mod ai_checks;
pub mod cache;
pub mod checks;
pub mod file_checks;
pub mod glossary_name_check;
pub mod hunter;
pub mod image_repair;
pub mod kept_images;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QaScanMode {
    Quick,
    Full,
    AiHunter,
    GlossaryOnly,
    /// Custom scan mode: the user's thresholds from the Custom Mode dialog.
    Custom,
}

impl QaScanMode {
    /// Reads a mode id as the QA tab sends it ("quick-scan", "ai-hunter", "deep", "custom") or
    /// as the engine and Glossarion name it ("quick_scan", "ai_hunter", "aggressive", ...).
    /// Dashes and underscores are the same; anything unknown is a Quick Scan.
    pub fn from_str_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "full" | "deep" | "aggressive" => Self::Full,
            "ai_hunter" | "ai" | "artifacts" => Self::AiHunter,
            "custom" | "custom_mode" => Self::Custom,
            "glossary" | "glossary_only" => Self::GlossaryOnly,
            _ => Self::Quick,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaIssue {
    pub id: String,
    pub paragraph: usize,
    pub category: String,
    pub label: String,
    pub token: String,
    pub expected: String,
    #[serde(default = "default_severity")]
    pub severity: String,
    #[serde(default)]
    pub reason: String,
}

fn default_severity() -> String {
    "high".into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaParagraph {
    pub index: usize,
    #[serde(default)]
    pub source_label: String,
    #[serde(default)]
    pub tr_index: usize,
    #[serde(default)]
    pub tr_end: usize,
    pub source: String,
    pub translation: String,
    pub issues: Vec<QaIssue>,
    /// The per-entry HTML counter of PySide6's review (`p`, `p(2)`, `h2`, ...) of the source and
    /// translated side; `text(N)` for untagged text, `""` for a missing side or a plain-text file.
    #[serde(default)]
    pub source_tag_label: String,
    #[serde(default)]
    pub target_tag_label: String,
    /// The row is translated text outside any paragraph/heading tag (see `html_segments`).
    #[serde(default)]
    pub untagged: bool,
}

/// The issue label of an untagged text row (Rust, PySide6 and Flet show the same words).
pub const UNTAGGED_TEXT_LABEL: &str = "untagged text";
/// The issue label of an output block that repeats an earlier one (its token names that row).
pub const REPEATED_OUTPUT_LABEL: &str = "repeated output";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaDiffData {
    pub chapter_id: String,
    pub trans_path: String,
    pub paragraphs: Vec<QaParagraph>,
    pub issues: Vec<QaIssue>,
    /// The review's per-chapter `S -> T` counter (`review_source_unit_count` / `review_target_unit_count`).
    #[serde(default)]
    pub source_unit_count: usize,
    #[serde(default)]
    pub target_unit_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaChapterReport {
    pub id: String,
    pub title: String,
    pub output_file: String,
    pub qa_failed: bool,
    pub issue_count: usize,
    pub issues: Vec<String>,
    pub issue_classes: Vec<String>,
    pub issue_previews: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaScanReport {
    pub mode: QaScanMode,
    pub total_chapters: usize,
    pub flagged_count: usize,
    pub issue_counts: BTreeMap<String, usize>,
    pub chapters: Vec<QaChapterReport>,
}

#[derive(Debug, Clone)]
pub struct QaScanOptions {
    pub mode: QaScanMode,
    pub min_duplicate_words: usize,
    pub duplicate_overlap_threshold: f64,
    /// `foreign_char_threshold`: a paragraph is flagged when it has MORE foreign characters.
    pub max_foreign_chars: usize,
    /// When `false` (default), glossary QA checks strict proper nouns (characters, locations,
    /// sects/organizations, titles) to keep alert precision high. When `true`, soft concepts,
    /// cultivation terms, skills, and items are also audited.
    pub strict_terms: bool,
    /// Quick scan duplicate sample size in characters (-1 = all text, 0 = disable the check).
    pub quick_sample_size: i64,
    /// AI Hunter settings (ai_hunter_config.*).
    pub ai_hunter: hunter::AiHunterConfig,
    /// Custom mode settings (qa_scanner_settings.custom_mode_settings.*).
    pub custom: hunter::CustomModeSettings,
    /// The QA scanner's toggled checks (qa_scanner_settings.check_*). None (internal callers
    /// such as refinement) keeps the built-in paragraph AI-artifact check and runs none of them.
    pub checks: Option<checks::QaCheckSettings>,
    /// The scan's performance caches (`qa_scanner_settings.cache_*`).
    pub cache: cache::CacheConfig,
    /// Per-file checks of the QA Scanner (qa_scanner_settings.*).
    pub file_checks: file_checks::QaCheckSettings,
    /// The optional AI thinking preamble check; `None` when it is off.
    pub thinking_preamble: Option<ThinkingPreambleCheck>,
}

impl Default for QaScanOptions {
    fn default() -> Self {
        Self {
            mode: QaScanMode::Quick,
            min_duplicate_words: 500,
            duplicate_overlap_threshold: 0.78,
            // PySide6's foreign_char_threshold default: any CJK letter left in the output is flagged.
            max_foreign_chars: 0,
            strict_terms: false,
            quick_sample_size: 1000,
            ai_hunter: hunter::AiHunterConfig::default(),
            custom: hunter::CustomModeSettings::default(),
            checks: None,
            cache: cache::CacheConfig::default(),
            file_checks: file_checks::QaCheckSettings::default(),
            thinking_preamble: None,
        }
    }
}

/// Glossarion's "AI thinking preamble" check (`qa_scanner_settings.check_ai_thinking_preamble`):
/// phrases of leaked model reasoning searched in the first `sample_size` characters.
#[derive(Debug, Clone)]
pub struct ThinkingPreambleCheck {
    pub patterns: Vec<String>,
    pub are_regex: bool,
    pub sample_size: usize,
}

/// `DEFAULT_AI_THINKING_PREAMBLE_PATTERNS` of the QA Scanner.
pub const DEFAULT_THINKING_PREAMBLE_PATTERNS: &[&str] = &[
    "The user wants a ",
    "The user wants me to ",
    "I need to translate",
    "I need to analyze",
    "I need to verify",
    "Let me translate",
    "Let me analyze",
    "Let me verify",
];

impl ThinkingPreambleCheck {
    /// The phrases found at the start of `text` (case-insensitive; invalid regexes are skipped,
    /// as `detect_ai_artifacts` does).
    pub fn hits(&self, text: &str) -> Vec<String> {
        let zone: String = text.chars().take(self.sample_size.max(1)).collect();
        let mut hits = Vec::new();
        for pattern in &self.patterns {
            let pattern = pattern.trim();
            if pattern.is_empty() {
                continue;
            }
            let src = if self.are_regex {
                pattern.to_string()
            } else {
                regex::escape(pattern)
            };
            let Ok(re) = regex::RegexBuilder::new(&src).case_insensitive(true).build() else {
                continue;
            };
            if let Some(m) = re.find(&zone) {
                hits.push(m.as_str().trim().chars().take(80).collect());
            }
        }
        hits
    }
}

fn block_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?is)<(?:p|h[1-6]|div|li|blockquote)\b[^>]*>(.*?)</(?:p|h[1-6]|div|li|blockquote)>",
        )
        .unwrap()
    })
}

fn tag_strip_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<[^>]+>").unwrap())
}

fn ai_artifact_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:as an ai|i cannot translate|i'm sorry,? i cannot|here is the translation|here's the translation|translation note:|translator's note:|sure,? here is)\b").unwrap()
    })
}

pub fn html_unescape(input: &str) -> String {
    input
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
}

fn non_body_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)<head\b[^>]*>.*?</head>|<style\b[^>]*>.*?</style>|<script\b[^>]*>.*?</script>|<!--.*?-->")
            .unwrap()
    })
}

fn body_inner_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<body\b[^>]*>(.*?)</body>").unwrap())
}

fn image_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)<(?:img|image|svg)\b").unwrap())
}

fn strip_non_body_html(raw: &str) -> String {
    let body_slice = body_inner_re()
        .captures(raw)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str())
        .unwrap_or(raw);
    non_body_re().replace_all(body_slice, "").into_owned()
}

/// Classify non-translatable HTML pages (such as EPUB `cover.xhtml`, SVG/image-only illustration
/// inserts, or blank spacers) so translators copy them untouched as `COPIED` without calling an LLM.
/// Returns `Some("image_only")`, `Some("empty")`, or `None` when meaningful body text is present.
pub fn classify_non_text_html(raw: &str) -> Option<&'static str> {
    let body = strip_non_body_html(raw);
    let has_images = image_tag_re().is_match(&body);
    let stripped = tag_strip_re().replace_all(&body, " ");
    let unescaped = html_unescape(&stripped);
    let trimmed: String = unescaped
        .chars()
        .filter(|&c| !matches!(c, '\u{FEFF}' | '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{00AD}'))
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    let has_alnum = trimmed.chars().any(|c| c.is_alphanumeric());
    if !has_alnum {
        return Some(if has_images { "image_only" } else { "empty" });
    }
    if has_images {
        let lc = trimmed.to_ascii_lowercase();
        if matches!(
            lc.as_str(),
            "cover"
                | "cover page"
                | "front cover"
                | "back cover"
                | "title"
                | "title page"
                | "illustration"
                | "illustrations"
                | "封面"
                | "插图"
                | "插画"
        ) {
            return Some("image_only");
        }
    }
    None
}

/// Split an HTML or plain-text document into clean per-paragraph strings (ignoring `<head>`/`<style>`/`<script>`).
pub fn split_paragraphs(raw: &str) -> Vec<String> {
    let body = strip_non_body_html(raw);
    let text = html_unescape(&body);
    let mut out = Vec::new();
    for cap in block_re().captures_iter(&text) {
        let inner = tag_strip_re().replace_all(&cap[1], "");
        let cleaned = inner.split_whitespace().collect::<Vec<_>>().join(" ");
        if !cleaned.is_empty() {
            out.push(cleaned);
        }
    }
    if !out.is_empty() {
        return out;
    }
    let stripped = tag_strip_re().replace_all(&text, "\n");
    for line in stripped.lines() {
        let cleaned = line.trim();
        if !cleaned.is_empty() {
            out.push(cleaned.to_string());
        }
    }
    out
}

/// One review entry of an HTML chapter: a paragraph/heading block, or a run of text that sits
/// outside every block (a bare text node between blocks, or text in a wrapper such as `<span>`,
/// `<td>` or `<pre>` that the block split does not cover). Leaked model reasoning often lands
/// there, so the Output Review shows it as its own entry. Offsets are byte offsets in the raw file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HtmlSegment {
    /// Lower-case block tag (`p`, `h2`, ...); `""` for untagged text.
    pub tag: String,
    pub untagged: bool,
    /// The cleaned text (tags stripped, entities decoded, whitespace collapsed).
    pub text: String,
    /// The range a single-entry edit replaces: a block's inner HTML, or an untagged run's text
    /// from its first to its last non-blank character (edits stay in place, unwrapped).
    pub inner: (usize, usize),
    /// A block's outer HTML range (the same as `inner` for untagged text).
    pub outer: (usize, usize),
}

/// Inline tags that stay part of an untagged text run; any other tag ends the run.
fn is_inline_tag(name: &str) -> bool {
    matches!(
        name,
        "span" | "em" | "strong" | "i" | "b" | "u" | "a" | "font" | "small" | "big" | "sup" | "sub"
            | "s" | "strike" | "mark" | "code" | "ruby" | "rt" | "rp" | "abbr" | "cite" | "q"
            | "del" | "ins" | "kbd" | "var" | "br" | "wbr" | "bdi" | "bdo" | "tt"
    )
}

fn tag_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^</?\s*([A-Za-z][A-Za-z0-9:_-]*)").unwrap())
}

fn clean_segment_text(html: &str) -> String {
    let stripped = tag_strip_re().replace_all(html, " ");
    html_unescape(&stripped)
        .chars()
        .filter(|&c| !matches!(c, '\u{FEFF}' | '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{00AD}'))
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Untagged text runs of `gap` (a stretch of HTML between two blocks), `base` = its offset in raw.
fn push_untagged_runs(gap: &str, base: usize, out: &mut Vec<HtmlSegment>) {
    // (first non-blank text byte, end of last non-blank text byte) of the current run
    let mut run: Option<(usize, usize)> = None;
    let flush = |run: &mut Option<(usize, usize)>, out: &mut Vec<HtmlSegment>| {
        if let Some((s, e)) = run.take() {
            let text = clean_segment_text(&gap[s..e]);
            if !text.is_empty() {
                out.push(HtmlSegment {
                    tag: String::new(),
                    untagged: true,
                    text,
                    inner: (base + s, base + e),
                    outer: (base + s, base + e),
                });
            }
        }
    };
    let mut pos = 0usize;
    let add_text = |run: &mut Option<(usize, usize)>, start: usize, end: usize| {
        let piece = &gap[start..end];
        let trimmed_start = piece.len() - piece.trim_start().len();
        let trimmed = piece.trim();
        if trimmed.is_empty() {
            return;
        }
        let s = start + trimmed_start;
        let e = s + trimmed.len();
        *run = Some(match *run {
            Some((rs, _)) => (rs, e),
            None => (s, e),
        });
    };
    for m in tag_strip_re().find_iter(gap) {
        add_text(&mut run, pos, m.start());
        let name = tag_name_re()
            .captures(m.as_str())
            .map(|c| c[1].to_ascii_lowercase())
            .unwrap_or_default();
        if !is_inline_tag(&name) {
            flush(&mut run, out);
        }
        pos = m.end();
    }
    add_text(&mut run, pos, gap.len());
    flush(&mut run, out);
}

fn is_block_tag(name: &str) -> bool {
    matches!(name, "p" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "div" | "li" | "blockquote")
}

/// An opening `block` tag implicitly closes the open `top` (HTML: a new block ends an open `<p>` or
/// heading, a new `<li>` ends an open `<li>`); otherwise it nests inside it.
fn block_closes(top: &str, block: &str) -> bool {
    matches!(top, "p" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6") || (top == "li" && block == "li")
}

/// Split an HTML chapter into review entries in document order: every non-empty innermost
/// `<p>/<h1-6>/<div>/<li>/<blockquote>` block plus every run of text outside such a block — a bare
/// text node between blocks or after the last one, text in a wrapper such as `<span>`, `<td>` or
/// `<section>`, and text a container block (a `<div>` around `<p>`s) holds next to its child
/// blocks. Unclosed blocks end where the next block starts, so no text hides inside another
/// entry. `<head>`, `<style>`, `<script>` and comments are skipped. A document with no block at all
/// (plain text) yields only untagged runs; callers keep their plain-text handling for it.
pub fn html_segments(raw: &str) -> Vec<HtmlSegment> {
    html_segments_impl(raw, false)
}

/// [`html_segments`]; `keep_empty` also yields the blocks that hold no text (with an empty
/// `text`), which the review's positional pairing counts like PySide6's DOM units.
fn html_segments_impl(raw: &str, keep_empty: bool) -> Vec<HtmlSegment> {
    struct Open {
        name: String,
        outer_start: usize,
        inner_start: usize,
        has_children: bool,
    }
    let (body_start, body_end) = body_inner_re()
        .captures(raw)
        .and_then(|c| c.get(1))
        .map(|m| (m.start(), m.end()))
        .unwrap_or((0, raw.len()));
    // blank out non-body parts with spaces of the same byte length so offsets stay valid
    let mut masked = raw[body_start..body_end].to_string();
    let ranges: Vec<(usize, usize)> = non_body_re()
        .find_iter(&masked)
        .map(|m| (m.start(), m.end()))
        .collect();
    for (s, e) in ranges {
        masked.replace_range(s..e, &" ".repeat(e - s));
    }
    let mut out = Vec::new();
    let mut stack: Vec<Open> = Vec::new();
    // start of the text not yet given to an entry
    let mut ctx = 0usize;
    let loose = |a: usize, b: usize, out: &mut Vec<HtmlSegment>| {
        if b > a {
            push_untagged_runs(&masked[a..b], body_start + a, out);
        }
    };
    // close the top block at `end` (its inner end) / `outer_end`
    let close_top = |stack: &mut Vec<Open>, ctx: usize, end: usize, outer_end: usize, out: &mut Vec<HtmlSegment>| {
        let Some(top) = stack.pop() else { return };
        if top.has_children {
            // a container: what it holds after its last child block is loose text
            loose(ctx.max(top.inner_start), end, out);
            return;
        }
        let text = clean_segment_text(&masked[top.inner_start..end]);
        if keep_empty || !text.is_empty() {
            out.push(HtmlSegment {
                tag: top.name,
                untagged: false,
                text,
                inner: (body_start + top.inner_start, body_start + end),
                outer: (body_start + top.outer_start, body_start + outer_end),
            });
        }
    };
    for m in tag_strip_re().find_iter(&masked) {
        let tag = m.as_str();
        let Some(cap) = tag_name_re().captures(tag) else { continue };
        let name = cap[1].to_ascii_lowercase();
        if !is_block_tag(&name) {
            continue;
        }
        let closing = tag.starts_with("</");
        if closing {
            let Some(idx) = stack.iter().rposition(|o| o.name == name) else {
                // a stray end tag: a boundary only outside every block
                if stack.is_empty() {
                    loose(ctx, m.start(), &mut out);
                    ctx = m.end();
                }
                continue;
            };
            // blocks left open inside it end here
            while stack.len() > idx + 1 {
                close_top(&mut stack, ctx, m.start(), m.start(), &mut out);
                ctx = m.start();
            }
            close_top(&mut stack, ctx, m.start(), m.end(), &mut out);
            ctx = m.end();
            continue;
        }
        if tag.ends_with("/>") {
            // a self-closed block holds no text; it still ends a run
            if stack.last().map_or(true, |o| o.has_children) {
                loose(ctx, m.start(), &mut out);
                ctx = m.end();
            }
            continue;
        }
        // an opening block tag
        while stack.last().is_some_and(|top| block_closes(&top.name, &name)) {
            close_top(&mut stack, ctx, m.start(), m.start(), &mut out);
            ctx = m.start();
        }
        match stack.last_mut() {
            None => loose(ctx, m.start(), &mut out),
            Some(top) if top.has_children => loose(ctx, m.start(), &mut out),
            Some(top) => {
                // the first child block: what the container held before it is loose text
                loose(top.inner_start, m.start(), &mut out);
                top.has_children = true;
            }
        }
        stack.push(Open { name, outer_start: m.start(), inner_start: m.end(), has_children: false });
        ctx = m.end();
    }
    let end = masked.len();
    while !stack.is_empty() {
        close_top(&mut stack, ctx, end, end, &mut out);
        ctx = end;
    }
    loose(ctx, end, &mut out);
    out
}

/// PySide6's per-entry HTML counter (`_annotate_review_tag_labels`): the tag name, with its
/// 1-based ordinal from the second one on (`p`, `p(2)`, `h2(2)`); `<p>` and `<li>` share one
/// counter. Untagged text counts on its own as `text`, `text(2)`, ...
pub fn segment_tag_labels(segments: &[HtmlSegment]) -> Vec<String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    segments
        .iter()
        .map(|s| {
            let tag = if s.untagged { "text" } else { s.tag.as_str() };
            let key = if matches!(tag, "p" | "li") { "p/li" } else { tag };
            let n = counts.entry(key).or_insert(0);
            *n += 1;
            if *n == 1 {
                tag.to_string()
            } else {
                format!("{tag}({n})")
            }
        })
        .collect()
}

/// A chapter's review units: its block texts, the tag label of every segment and the segments
/// (blocks + untagged text runs, see `html_segments`); a document without any block keeps the
/// plain-text paragraph split (no labels, no segments).
fn review_units(raw: &str) -> (Vec<String>, Vec<String>, Vec<HtmlSegment>) {
    let segs = html_segments(raw);
    if segs.iter().any(|s| !s.untagged) {
        let labels = segment_tag_labels(&segs);
        let blocks = segs.iter().filter(|s| !s.untagged).map(|s| s.text.clone()).collect();
        (blocks, labels, segs)
    } else {
        (split_paragraphs(raw), Vec::new(), Vec::new())
    }
}

/// The source side of the Output Review's per-chapter counter (PySide6's sidebar `S -> T`): the
/// source's non-empty text units (untagged source text is no review entry).
pub fn review_source_unit_count(source_html: &str) -> usize {
    review_units(source_html).0.len()
}

/// The output side of the per-chapter counter: its blocks plus its untagged text runs, which are
/// review entries of their own (PySide6 counts them the same way).
pub fn review_target_unit_count(translated_html: &str) -> usize {
    let (paras, _, segs) = review_units(translated_html);
    if segs.is_empty() {
        paras.len()
    } else {
        segs.len()
    }
}

fn is_character_category(cat: &str) -> bool {
    let lc = cat.trim().to_ascii_lowercase();
    matches!(
        lc.as_str(),
        "character" | "characters" | "person" | "people" | "name" | "names" | "surname" | "surnames"
    )
}

fn is_strict_proper_noun_category(cat: &str) -> bool {
    let lc = cat.trim().to_ascii_lowercase();
    is_character_category(&lc)
        || matches!(
            lc.as_str(),
            "location"
                | "locations"
                | "place"
                | "places"
                | "organization"
                | "organizations"
                | "faction"
                | "factions"
                | "sect"
                | "sects"
                | "clan"
                | "clans"
                | "title"
                | "titles"
        )
}

fn is_soft_term_category(cat: &str) -> bool {
    let lc = cat.trim().to_ascii_lowercase();
    matches!(
        lc.as_str(),
        "skill"
            | "skills"
            | "item"
            | "items"
            | "cultivation"
            | "concept"
            | "concepts"
            | "term"
            | "terms"
            | "technique"
            | "techniques"
            | "other"
            | "misc"
    )
}

fn normalize_tr(s: &str) -> String {
    s.replace(['’', '‘', '`'], "'")
        .replace(['‐', '‑', '‒', '–', '—'], "-")
        .to_ascii_lowercase()
}

fn normalize_loose(s: &str) -> String {
    let norm = normalize_tr(s)
        .replace("'s", " ")
        .replace("s'", "s ");
    norm.chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_ascii_word_present(hay: &str, needle: &str) -> bool {
    let h_lc = hay.to_ascii_lowercase();
    let n_lc = needle.to_ascii_lowercase();
    if n_lc.is_empty() {
        return false;
    }
    let bytes = h_lc.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = h_lc[start..].find(&n_lc) {
        let abs = start + rel;
        let end = abs + n_lc.len();
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let right_ok = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Lightweight rule-based English stemmer for matching natural LLM inflections
/// (e.g. `enter`/`entering`/`entered`/`enters`, `cultivate`/`cultivating`/`cultivation`,
/// `refine`/`refining`/`refinement`, plurals, possessives).
fn english_stem(word: &str) -> String {
    let mut w = word.to_ascii_lowercase();
    if w.len() <= 3 || !w.is_ascii() {
        return w;
    }
    if w.ends_with("ies") && w.len() > 4 {
        w.truncate(w.len() - 3);
        w.push('y');
        return w;
    }
    for (suffix, min_stem) in [
        ("ation", 3usize),
        ("tion", 3),
        ("ment", 3),
        ("ing", 3),
        ("ed", 3),
        ("es", 3),
    ] {
        if w.ends_with(suffix) && w.len() > suffix.len() + min_stem - 1 {
            w.truncate(w.len() - suffix.len());
            // Collapse doubled trailing consonant from `stepping` -> `step`, `running` -> `run`
            let bytes = w.as_bytes();
            if bytes.len() >= 4
                && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
                && matches!(
                    bytes[bytes.len() - 1],
                    b'b' | b'd' | b'g' | b'm' | b'n' | b'p' | b'r' | b't'
                )
            {
                w.pop();
            }
            if w.ends_with('e') && w.len() > 3 {
                w.pop();
            }
            return w;
        }
    }
    if w.ends_with('s')
        && !w.ends_with("ss")
        && !w.ends_with("us")
        && !w.ends_with("is")
        && w.len() > 3
    {
        w.pop();
    }
    if w.ends_with('e') && w.len() > 3 {
        w.pop();
    }
    w
}

fn tokenize_stems(loose_text: &str) -> Vec<String> {
    loose_text
        .split_whitespace()
        .map(english_stem)
        .collect()
}

fn is_minor_article(tok: &str) -> bool {
    matches!(tok, "the" | "a" | "an" | "of")
}

/// Check if an expected phrase matches a haystack using morphological stems,
/// tolerating optional articles and up to 2 intervening tokens between phrase words.
fn phrase_matches_morphologically(hay_stems: &[String], expected_loose: &str) -> bool {
    if hay_stems.is_empty() || expected_loose.is_empty() {
        return false;
    }
    let raw_words: Vec<&str> = expected_loose.split_whitespace().collect();
    if raw_words.is_empty() {
        return false;
    }
    let content_words: Vec<String> = if raw_words.len() >= 2 {
        let filtered: Vec<String> = raw_words
            .iter()
            .copied()
            .filter(|w| !is_minor_article(w))
            .map(english_stem)
            .collect();
        if filtered.is_empty() {
            raw_words.iter().map(|w| english_stem(w)).collect()
        } else {
            filtered
        }
    } else {
        vec![english_stem(raw_words[0])]
    };

    if content_words.len() == 1 {
        let needle = &content_words[0];
        // Require >= 3 chars so single-word stems don't collide accidentally
        if needle.len() < 3 {
            return false;
        }
        return hay_stems.iter().any(|h| h == needle);
    }

    for start in 0..hay_stems.len() {
        if hay_stems[start] != content_words[0] {
            continue;
        }
        let mut cursor = start;
        let mut ok = true;
        for cw in content_words.iter().skip(1) {
            let max_end = (cursor + 4).min(hay_stems.len());
            if let Some(rel) = hay_stems[(cursor + 1)..max_end]
                .iter()
                .position(|h| h == cw)
            {
                cursor = cursor + 1 + rel;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return true;
        }
    }
    false
}

fn term_matches_text(
    term: &GlossaryTerm,
    tr_norm: &str,
    tr_loose: &str,
    tr_stems: &[String],
) -> bool {
    let check_candidate = |cand: &str| -> bool {
        let cn = normalize_tr(cand);
        let cl = normalize_loose(cand);
        if (!cn.is_empty() && tr_norm.contains(&cn)) || (!cl.is_empty() && tr_loose.contains(&cl)) {
            return true;
        }
        phrase_matches_morphologically(tr_stems, &cl)
    };
    if check_candidate(&term.translation) {
        return true;
    }
    term.aliases.iter().any(|a| check_candidate(a))
}

/// For character names already established in full elsewhere in the chapter (e.g. `Yu Xianxian`
/// or `Xuan Chimei`), allow a distinctive given-name / surname token (`Xianxian`, `Chimei`)
/// to satisfy subsequent mentions naturally.
fn partial_character_name_matches(term: &GlossaryTerm, tr_loose: &str) -> bool {
    if !is_character_category(&term.category) {
        return false;
    }
    let loose_exp = normalize_loose(&term.translation);
    let parts: Vec<&str> = loose_exp.split_whitespace().collect();
    if parts.len() < 2 {
        return false;
    }
    let tr_words: HashSet<&str> = tr_loose.split_whitespace().collect();
    for part in parts {
        if part.len() < 4 {
            continue;
        }
        if matches!(
            part,
            "lord"
                | "lady"
                | "elder"
                | "master"
                | "sect"
                | "clan"
                | "young"
                | "senior"
                | "junior"
                | "brother"
                | "sister"
                | "uncle"
                | "aunt"
                | "king"
                | "queen"
                | "prince"
                | "princess"
                | "emperor"
                | "saint"
                | "immortal"
                | "great"
                | "grand"
                | "little"
                | "first"
                | "second"
                | "third"
                | "chief"
                | "deacon"
                | "disciple"
        ) {
            continue;
        }
        if tr_words.contains(part) {
            return true;
        }
    }
    false
}

fn source_contains_term(src: &str, term: &GlossaryTerm) -> bool {
    if term.source.is_ascii() {
        is_ascii_word_present(src, &term.source)
    } else {
        src.contains(&term.source)
    }
}

#[derive(Debug, Clone)]
struct AlignedRow {
    src_start: usize, // 1-based inclusive, 0 if empty
    src_end: usize,   // 1-based inclusive, 0 if empty
    tr_start: usize,  // 1-based inclusive, 0 if empty
    tr_end: usize,    // 1-based inclusive, 0 if empty
    source: String,
    translation: String,
}

impl AlignedRow {
    fn source_label(&self) -> String {
        match (self.src_start, self.src_end) {
            (0, _) => "—".into(),
            (s, e) if e > s => format!("{s}–{e}"),
            (s, _) => s.to_string(),
        }
    }
}

fn repeat_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

/// For every output block, the earlier block (within the last 12) it repeats: the same kind
/// (heading or not) and the same words, or nearly (80% shared words and a similar length). Short
/// body lines ("Yes.") repeat legitimately in dialogue, so a body block needs 6+ words.
fn repeated_blocks(texts: &[String], heading: &[bool]) -> Vec<Option<usize>> {
    let words: Vec<Vec<String>> = texts.iter().map(|t| repeat_words(t)).collect();
    (0..texts.len())
        .map(|j| {
            let w = &words[j];
            let is_heading = heading.get(j).copied().unwrap_or(false);
            if w.is_empty() || (!is_heading && w.len() < 6) {
                return None;
            }
            (j.saturating_sub(12)..j).rev().find(|&k| {
                if heading.get(k).copied().unwrap_or(false) != is_heading || words[k].is_empty() {
                    return false;
                }
                if words[k] == *w {
                    return true;
                }
                let (a, b) = (w.len() as f64, words[k].len() as f64);
                if a.min(b) / a.max(b) < 0.8 {
                    return false;
                }
                let sa: HashSet<&String> = w.iter().collect();
                let sb: HashSet<&String> = words[k].iter().collect();
                let shared = sa.intersection(&sb).count() as f64;
                shared / (sa.union(&sb).count() as f64).max(1.0) >= 0.8
            })
        })
        .collect()
}

/// For every source block, the earlier source block (within the last 12) it repeats: the same
/// kind and the same letters, or nearly (80% shared letter pairs and a similar length). Source
/// text (CJK above all) has no word breaks, so it is compared by letters; a body block needs
/// `min_len` letters.
fn repeated_source_blocks(texts: &[String], heading: &[bool], min_len: usize) -> Vec<Option<usize>> {
    let letters: Vec<Vec<char>> = texts
        .iter()
        .map(|t| t.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect())
        .collect();
    let pairs = |l: &[char]| -> HashSet<(char, char)> { l.windows(2).map(|w| (w[0], w[1])).collect() };
    (0..texts.len())
        .map(|j| {
            let l = &letters[j];
            let is_heading = heading.get(j).copied().unwrap_or(false);
            if l.is_empty() || (!is_heading && l.len() < min_len) {
                return None;
            }
            (j.saturating_sub(12)..j).rev().find(|&k| {
                if heading.get(k).copied().unwrap_or(false) != is_heading || letters[k].is_empty() {
                    return false;
                }
                if letters[k] == *l {
                    return true;
                }
                let (a, b) = (l.len() as f64, letters[k].len() as f64);
                if a.min(b) / a.max(b) < 0.8 {
                    return false;
                }
                let (pa, pb) = (pairs(l), pairs(&letters[k]));
                let shared = pa.intersection(&pb).count() as f64;
                shared / (pa.union(&pb).count() as f64).max(1.0) >= 0.8
            })
        })
        .collect()
}

/// The size of every repeat group (a block and its repeats, 2 or more) of `repeat_of`, keyed by the
/// group's first block.
fn repeat_groups(repeat_of: &[Option<usize>]) -> Vec<(usize, Vec<usize>)> {
    let root = |mut j: usize| {
        while let Some(Some(k)) = repeat_of.get(j) {
            j = *k;
        }
        j
    };
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for j in 0..repeat_of.len() {
        if repeat_of[j].is_none() {
            continue;
        }
        let r = root(j);
        match groups.iter_mut().find(|(g, _)| *g == r) {
            Some((_, members)) => members.push(j),
            None => groups.push((r, vec![j])),
        }
    }
    groups
}

/// The QA Scanner's source check (`has_repeating_sentences`): each repeat group of the source
/// accounts for one output repeat group of an equal or lower count, which then is the author's
/// own repetition, not the model's — its blocks lose their repeat mark and pair with the source.
fn drop_source_repeats(tr_repeat_of: &mut [Option<usize>], src_repeat_of: &[Option<usize>]) {
    let mut source_counts: Vec<usize> = repeat_groups(src_repeat_of).iter().map(|(_, m)| m.len() + 1).collect();
    source_counts.sort_unstable_by(|a, b| b.cmp(a));
    let mut groups = repeat_groups(tr_repeat_of);
    groups.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    for (_, members) in groups {
        let count = members.len() + 1;
        if let Some(i) = source_counts.iter().position(|&s| s >= count) {
            source_counts.remove(i);
            for j in members {
                tr_repeat_of[j] = None;
            }
        }
    }
}

/// Banded DP paragraph aligner supporting 1:1, 2:1 (LLM merged split source lines),
/// 1:2 (LLM split a long block), 1:0, and 0:1 alignments using length-ratio + proper-noun
/// glossary anchor scoring.
fn align_paragraphs(
    src_paras: &[String],
    tr_paras: &[String],
    anchor_terms: &[&GlossaryTerm],
) -> Vec<AlignedRow> {
    let n = src_paras.len();
    let m = tr_paras.len();
    if n == 0 && m == 0 {
        return Vec::new();
    }
    if n == 0 {
        return tr_paras
            .iter()
            .enumerate()
            .map(|(j, t)| AlignedRow {
                src_start: 0,
                src_end: 0,
                tr_start: j + 1,
                tr_end: j + 1,
                source: String::new(),
                translation: t.clone(),
            })
            .collect();
    }
    if m == 0 {
        return src_paras
            .iter()
            .enumerate()
            .map(|(i, s)| AlignedRow {
                src_start: i + 1,
                src_end: i + 1,
                tr_start: 0,
                tr_end: 0,
                source: s.clone(),
                translation: String::new(),
            })
            .collect();
    }

    let src_lens: Vec<usize> = src_paras.iter().map(|s| s.chars().count()).collect();
    let tr_lens: Vec<usize> = tr_paras.iter().map(|t| t.chars().count()).collect();
    let total_src: usize = src_lens.iter().sum::<usize>().max(1);
    let total_tr: usize = tr_lens.iter().sum::<usize>().max(1);
    let ratio = (total_tr as f64 / total_src as f64).clamp(0.4, 8.0);

    // Precompute anchor term sets per source & translated paragraph for fast O(1) overlap checks.
    let src_anchors: Vec<Vec<usize>> = src_paras
        .iter()
        .map(|s| {
            anchor_terms
                .iter()
                .enumerate()
                .filter_map(|(ti, term)| source_contains_term(s, term).then_some(ti))
                .collect()
        })
        .collect();
    let tr_anchors: Vec<Vec<usize>> = tr_paras
        .iter()
        .map(|t| {
            let tn = normalize_tr(t);
            let tl = normalize_loose(t);
            let ts = tokenize_stems(&tl);
            anchor_terms
                .iter()
                .enumerate()
                .filter_map(|(ti, term)| {
                    (term_matches_text(term, &tn, &tl, &ts)
                        || partial_character_name_matches(term, &tl))
                    .then_some(ti)
                })
                .collect()
        })
        .collect();

    let pair_cost = |s_idx: &[usize], t_idx: &[usize]| -> f64 {
        let s_chars: usize = s_idx.iter().map(|&i| src_lens[i]).sum();
        let t_chars: usize = t_idx.iter().map(|&j| tr_lens[j]).sum();
        let expected_t = (s_chars as f64 * ratio).max(12.0);
        let denom = expected_t.max(t_chars as f64).max(18.0);
        let mut cost = ((t_chars as f64 - expected_t).abs() / denom) * 1.45;

        let mut shared = 0usize;
        let mut missed = 0usize;
        for &si in s_idx {
            for &aid in &src_anchors[si] {
                let hit = t_idx.iter().any(|&tj| tr_anchors[tj].contains(&aid));
                if hit {
                    shared += 1;
                } else {
                    missed += 1;
                }
            }
        }
        cost -= (shared as f64) * 0.75;
        cost += (missed as f64) * 0.18;
        cost
    };

    // Band width wide enough to handle real chapter drift without O(n*m) explosion.
    let band = (n.abs_diff(m) + 18).max(24);
    let cols = m + 1;
    let inf = 1e15_f64;
    let mut dp = vec![inf; (n + 1) * cols];
    // Transition codes: 1 = (1:1), 2 = (2:1), 3 = (1:2), 4 = (1:0), 5 = (0:1)
    let mut back = vec![0u8; (n + 1) * cols];
    dp[0] = 0.0;

    let in_band = |i: usize, j: usize| -> bool {
        let projected = (i as f64 * m as f64 / n as f64).round() as isize;
        (j as isize - projected).unsigned_abs() <= band
    };

    for i in 0..=n {
        let center = (i as f64 * m as f64 / n as f64).round() as isize;
        let j_lo = (center - band as isize).max(0) as usize;
        let j_hi = (center + band as isize).min(m as isize) as usize;
        for j in j_lo..=j_hi {
            if i == 0 && j == 0 {
                continue;
            }
            let mut best = inf;
            let mut best_op = 0u8;

            // 1:1
            if i >= 1 && j >= 1 && in_band(i - 1, j - 1) {
                let prev = dp[(i - 1) * cols + (j - 1)];
                if prev < inf * 0.5 {
                    let cand = prev + pair_cost(&[i - 1], &[j - 1]);
                    if cand < best {
                        best = cand;
                        best_op = 1;
                    }
                }
            }
            // 2:1 (two source paragraphs merged into one translated paragraph)
            if i >= 2 && j >= 1 && in_band(i - 2, j - 1) {
                let prev = dp[(i - 2) * cols + (j - 1)];
                if prev < inf * 0.5 {
                    let cand = prev + pair_cost(&[i - 2, i - 1], &[j - 1]) + 0.55;
                    if cand < best {
                        best = cand;
                        best_op = 2;
                    }
                }
            }
            // 1:2 (one source paragraph split into two translated paragraphs)
            if i >= 1 && j >= 2 && in_band(i - 1, j - 2) {
                let prev = dp[(i - 1) * cols + (j - 2)];
                if prev < inf * 0.5 {
                    let cand = prev + pair_cost(&[i - 1], &[j - 2, j - 1]) + 0.55;
                    if cand < best {
                        best = cand;
                        best_op = 3;
                    }
                }
            }
            // 1:0 (source omitted)
            if i >= 1 && in_band(i - 1, j) {
                let prev = dp[(i - 1) * cols + j];
                if prev < inf * 0.5 {
                    let cand = prev + 1.35;
                    if cand < best {
                        best = cand;
                        best_op = 4;
                    }
                }
            }
            // 0:1 (extra translated paragraph)
            if j >= 1 && in_band(i, j - 1) {
                let prev = dp[i * cols + (j - 1)];
                if prev < inf * 0.5 {
                    let cand = prev + 1.35;
                    if cand < best {
                        best = cand;
                        best_op = 5;
                    }
                }
            }

            dp[i * cols + j] = best;
            back[i * cols + j] = best_op;
        }
    }

    let mut rows = Vec::with_capacity(n.max(m));
    let mut i = n;
    let mut j = m;
    while i > 0 || j > 0 {
        let op = back[i * cols + j];
        match op {
            1 => {
                rows.push(AlignedRow {
                    src_start: i,
                    src_end: i,
                    tr_start: j,
                    tr_end: j,
                    source: src_paras[i - 1].clone(),
                    translation: tr_paras[j - 1].clone(),
                });
                i -= 1;
                j -= 1;
            }
            2 => {
                rows.push(AlignedRow {
                    src_start: i - 1,
                    src_end: i,
                    tr_start: j,
                    tr_end: j,
                    source: format!("{}\n{}", src_paras[i - 2], src_paras[i - 1]),
                    translation: tr_paras[j - 1].clone(),
                });
                i -= 2;
                j -= 1;
            }
            3 => {
                rows.push(AlignedRow {
                    src_start: i,
                    src_end: i,
                    tr_start: j - 1,
                    tr_end: j,
                    source: src_paras[i - 1].clone(),
                    translation: format!("{}\n{}", tr_paras[j - 2], tr_paras[j - 1]),
                });
                i -= 1;
                j -= 2;
            }
            4 => {
                rows.push(AlignedRow {
                    src_start: i,
                    src_end: i,
                    tr_start: 0,
                    tr_end: 0,
                    source: src_paras[i - 1].clone(),
                    translation: String::new(),
                });
                i -= 1;
            }
            5 => {
                rows.push(AlignedRow {
                    src_start: 0,
                    src_end: 0,
                    tr_start: j,
                    tr_end: j,
                    source: String::new(),
                    translation: tr_paras[j - 1].clone(),
                });
                j -= 1;
            }
            _ => {
                // Defensive fallback if unreachable outside band
                if i > 0 && j > 0 {
                    rows.push(AlignedRow {
                        src_start: i,
                        src_end: i,
                        tr_start: j,
                        tr_end: j,
                        source: src_paras[i - 1].clone(),
                        translation: tr_paras[j - 1].clone(),
                    });
                    i -= 1;
                    j -= 1;
                } else if i > 0 {
                    rows.push(AlignedRow {
                        src_start: i,
                        src_end: i,
                        tr_start: 0,
                        tr_end: 0,
                        source: src_paras[i - 1].clone(),
                        translation: String::new(),
                    });
                    i -= 1;
                } else {
                    rows.push(AlignedRow {
                        src_start: 0,
                        src_end: 0,
                        tr_start: j,
                        tr_end: j,
                        source: String::new(),
                        translation: tr_paras[j - 1].clone(),
                    });
                    j -= 1;
                }
            }
        }
    }
    rows.reverse();
    rows
}

/// One review unit for the positional pairing: its tag and its text ("" for an empty block).
struct ReviewUnit<'a> {
    tag: &'a str,
    text: &'a str,
}

fn review_tag_is_heading(tag: &str) -> bool {
    is_heading_tag(&tag.trim().to_ascii_lowercase())
}

fn review_tag_is_paragraph(tag: &str) -> bool {
    matches!(tag.trim().to_ascii_lowercase().as_str(), "p" | "li")
}

/// PySide6's `_review_units_are_compatible`: the same tag, `<p>`/`<li>`, two heading levels, or a
/// heading and a paragraph.
fn review_units_compatible(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim().to_ascii_lowercase(), b.trim().to_ascii_lowercase());
    if a == b {
        return true;
    }
    let (ah, bh) = (is_heading_tag(&a), is_heading_tag(&b));
    let (ap, bp) = (matches!(a.as_str(), "p" | "li"), matches!(b.as_str(), "p" | "li"));
    (ap && bp) || (ah && bh) || (ah && bp) || (ap && bh)
}

/// PySide6's `_normalize_review_text`.
fn normalize_review_text(text: &str) -> String {
    html_unescape(text)
        .chars()
        .filter(|&c| !matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{2060}'))
        .map(|c| if c == '\u{00A0}' { ' ' } else { c })
        .collect::<String>()
        .trim()
        .to_string()
}

/// PySide6's `_align_review_units` (the review's positional row pairing): (source unit, output
/// unit) index pairs in order. Units pair 1:1 in order; a surplus unit on one side becomes a
/// one-sided row only when the other side's next unit is its text (a look-ahead), when a heading
/// meets a paragraph and the next unit fits, or when it echoes the previous line.
fn align_review_units(src: &[ReviewUnit], tgt: &[ReviewUnit]) -> Vec<(Option<usize>, Option<usize>)> {
    let src_norm: Vec<String> = src.iter().map(|u| normalize_review_text(u.text)).collect();
    let tgt_norm: Vec<String> = tgt.iter().map(|u| normalize_review_text(u.text)).collect();
    // (side, index): 0 = source, 1 = output
    let norm = |side: u8, i: usize| -> &str { if side == 0 { &src_norm[i] } else { &tgt_norm[i] } };
    let same_text = |a: Option<(u8, usize)>, b: Option<(u8, usize)>| -> bool {
        match (a, b) {
            (Some((sa, ia)), Some((sb, ib))) => norm(sa, ia) == norm(sb, ib),
            _ => false,
        }
    };
    let mut rows = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    let mut last_src: Option<(u8, usize)> = None;
    let mut last_tgt: Option<(u8, usize)> = None;
    let mut last_src_heading: Option<(u8, usize)> = None;
    while i < src.len() || j < tgt.len() {
        if i >= src.len() {
            rows.push((None, Some(j)));
            last_tgt = Some((1, j));
            j += 1;
            continue;
        }
        if j >= tgt.len() {
            rows.push((Some(i), None));
            last_src = Some((0, i));
            if review_tag_is_heading(src[i].tag) {
                last_src_heading = Some((0, i));
            }
            i += 1;
            continue;
        }
        let source_remaining = src.len() - i;
        let target_remaining = tgt.len() - j;
        let cur_src = Some((0u8, i));
        let cur_tgt = Some((1u8, j));

        if target_remaining > source_remaining {
            let surplus = target_remaining - source_remaining;
            let reach = surplus.min(tgt.len() - j - 1);
            if (1..=reach).any(|k| {
                same_text(cur_src, Some((1, j + k))) && review_units_compatible(src[i].tag, tgt[j + k].tag)
            }) {
                rows.push((None, Some(j)));
                last_tgt = cur_tgt;
                j += 1;
                continue;
            }
        }
        if source_remaining > target_remaining {
            let surplus = source_remaining - target_remaining;
            let reach = surplus.min(src.len() - i - 1);
            if (1..=reach).any(|k| {
                same_text(Some((0, i + k)), cur_tgt) && review_units_compatible(src[i + k].tag, tgt[j].tag)
            }) {
                rows.push((Some(i), None));
                last_src = cur_src;
                if review_tag_is_heading(src[i].tag) {
                    last_src_heading = cur_src;
                }
                i += 1;
                continue;
            }
        }
        if review_tag_is_heading(src[i].tag)
            && review_tag_is_paragraph(tgt[j].tag)
            && source_remaining > target_remaining
            && i + 1 < src.len()
            && review_units_compatible(src[i + 1].tag, tgt[j].tag)
        {
            rows.push((Some(i), None));
            last_src = cur_src;
            last_src_heading = cur_src;
            i += 1;
            continue;
        }
        if review_tag_is_paragraph(src[i].tag)
            && review_tag_is_heading(tgt[j].tag)
            && target_remaining > source_remaining
            && j + 1 < tgt.len()
            && review_units_compatible(src[i].tag, tgt[j + 1].tag)
        {
            rows.push((None, Some(j)));
            last_tgt = cur_tgt;
            j += 1;
            continue;
        }
        // a surplus source line that echoes the previous one (or the last heading)
        if source_remaining > target_remaining {
            let src_is_echo = same_text(cur_src, last_src) || same_text(cur_src, last_src_heading);
            let tgt_is_echo = same_text(cur_tgt, last_tgt);
            if src_is_echo && !tgt_is_echo {
                rows.push((Some(i), None));
                last_src = cur_src;
                i += 1;
                continue;
            }
        }
        // ... and the same for the output
        if target_remaining > source_remaining {
            let tgt_is_echo = same_text(cur_tgt, last_tgt);
            let src_is_echo = same_text(cur_src, last_src);
            if tgt_is_echo && !src_is_echo {
                rows.push((None, Some(j)));
                last_tgt = cur_tgt;
                j += 1;
                continue;
            }
        }
        rows.push((Some(i), Some(j)));
        last_src = cur_src;
        last_tgt = cur_tgt;
        if review_tag_is_heading(src[i].tag) {
            last_src_heading = cur_src;
        }
        i += 1;
        j += 1;
    }
    rows
}

/// The review's row pairing, as PySide6's: when both chapters have the same blocks (empty ones
/// counted, tags compatible pairwise) the blocks pair by DOM position
/// (`_align_review_units_by_dom_position`); otherwise the non-empty blocks pair positionally
/// (`_align_review_units`). Returns (source block, output block) pairs of 0-based block numbers
/// (untagged text is not a block; the caller puts it in in document order). An empty output block
/// facing a source block shows as that source block's one-sided row.
fn review_pair_blocks(
    source_html: &str,
    translated_html: &str,
    src_paras: &[String],
    tr_paras: &[String],
    src_segs: &[HtmlSegment],
    tr_segs: &[HtmlSegment],
) -> Vec<(Option<usize>, Option<usize>)> {
    let blocks_of = |segs: &[HtmlSegment], paras: &[String]| -> Vec<(String, String)> {
        if segs.is_empty() {
            paras.iter().map(|p| ("p".to_string(), p.clone())).collect()
        } else {
            segs.iter().filter(|s| !s.untagged).map(|s| (s.tag.clone(), s.text.clone())).collect()
        }
    };
    let src_blocks = blocks_of(src_segs, src_paras);
    let tr_blocks = blocks_of(tr_segs, tr_paras);
    // the DOM path: every block, empty ones too
    let all_of = |html: &str, segs: &[HtmlSegment]| -> Option<Vec<(String, bool)>> {
        if segs.is_empty() {
            return None;
        }
        Some(
            html_segments_impl(html, true)
                .into_iter()
                .filter(|s| !s.untagged)
                .map(|s| {
                    let filled = !normalize_review_text(&s.text).is_empty();
                    (s.tag, filled)
                })
                .collect(),
        )
    };
    if let (Some(src_all), Some(tr_all)) = (all_of(source_html, src_segs), all_of(translated_html, tr_segs)) {
        let src_filled = src_all.iter().filter(|(_, f)| *f).count();
        let tr_filled = tr_all.iter().filter(|(_, f)| *f).count();
        if !src_all.is_empty()
            && src_all.len() == tr_all.len()
            && src_filled == src_blocks.len()
            && tr_filled == tr_blocks.len()
            && src_all.iter().zip(&tr_all).all(|((a, _), (b, _))| review_units_compatible(a, b))
        {
            let (mut si, mut ti) = (0usize, 0usize);
            let mut rows = Vec::new();
            for ((_, s_filled), (_, t_filled)) in src_all.iter().zip(&tr_all) {
                let s = s_filled.then(|| {
                    si += 1;
                    si - 1
                });
                let t = t_filled.then(|| {
                    ti += 1;
                    ti - 1
                });
                if s.is_some() || t.is_some() {
                    rows.push((s, t));
                }
            }
            return rows;
        }
    }
    let src_units: Vec<ReviewUnit> = src_blocks
        .iter()
        .filter(|(_, text)| !normalize_review_text(text).is_empty())
        .map(|(tag, text)| ReviewUnit { tag, text })
        .collect();
    let tr_units: Vec<ReviewUnit> = tr_blocks.iter().map(|(tag, text)| ReviewUnit { tag, text }).collect();
    // the non-empty source blocks' numbers among all source blocks
    let src_index: Vec<usize> = src_blocks
        .iter()
        .enumerate()
        .filter(|(_, (_, text))| !normalize_review_text(text).is_empty())
        .map(|(i, _)| i)
        .collect();
    align_review_units(&src_units, &tr_units)
        .into_iter()
        .map(|(s, t)| (s.map(|s| src_index[s]), t))
        .collect()
}

/// Build a paragraph-by-paragraph diff and inline issue list for QA Studio.
/// Uses banded DP alignment (`1:1`, `2:1`, `1:2`) + morphological/alias matching +
/// tiered strictness + `±1` neighbor window suppression so LLM merges and natural
/// English inflections do not cause cascades of false positives.
pub fn analyze_chapter_diff(
    chapter_id: &str,
    trans_path: &str,
    source_html: &str,
    translated_html: &str,
    glossary: &[GlossaryTerm],
    opts: &QaScanOptions,
) -> QaDiffData {
    analyze_chapter_diff_with(chapter_id, trans_path, source_html, translated_html, glossary, opts, false)
}

/// [`analyze_chapter_diff`] for the SDLXLIFF Source → Output Review: the same rows, but the
/// chapter's `multiple_headers_*` issue goes to the rows that hold the extra headers (beyond the
/// source's allowance) instead of the chapter's first row.
pub fn analyze_chapter_review(
    chapter_id: &str,
    trans_path: &str,
    source_html: &str,
    translated_html: &str,
    glossary: &[GlossaryTerm],
    opts: &QaScanOptions,
) -> QaDiffData {
    analyze_chapter_diff_with(chapter_id, trans_path, source_html, translated_html, glossary, opts, true)
}

fn is_heading_tag(tag: &str) -> bool {
    matches!(tag, "h1" | "h2" | "h3" | "h4" | "h5" | "h6")
}

fn analyze_chapter_diff_with(
    chapter_id: &str,
    trans_path: &str,
    source_html: &str,
    translated_html: &str,
    glossary: &[GlossaryTerm],
    opts: &QaScanOptions,
    review: bool,
) -> QaDiffData {
    let (src_paras, src_labels, src_segs) = review_units(source_html);
    let (tr_paras, tr_labels, tr_segs) = review_units(translated_html);
    let source_unit_count = src_paras.len();
    let target_unit_count = if tr_segs.is_empty() { tr_paras.len() } else { tr_segs.len() };
    // block number (1-based) -> its segment number (1-based)
    let block_positions = |segs: &[HtmlSegment]| -> Vec<usize> {
        segs.iter()
            .enumerate()
            .filter(|(_, s)| !s.untagged)
            .map(|(i, _)| i + 1)
            .collect()
    };
    let src_block_seg = block_positions(&src_segs);
    let tr_block_seg = block_positions(&tr_segs);
    let src_label_of = |block: usize| -> String {
        if block == 0 {
            return String::new();
        }
        src_block_seg
            .get(block - 1)
            .and_then(|&seg| src_labels.get(seg - 1))
            .cloned()
            .unwrap_or_default()
    };
    let src_joined = src_paras.join("\n");

    let include_soft = opts.strict_terms || opts.mode == QaScanMode::GlossaryOnly;

    // Pre-filter glossary to ONLY terms whose source text actually appears in this chapter!
    // In a 1,000-chapter novel with 2,000+ glossary entries, this shrinks work ~100x.
    let chapter_glossary: Vec<&GlossaryTerm> = if src_joined.is_empty() {
        Vec::new()
    } else {
        glossary
            .iter()
            .filter(|t| {
                t.auto_inject
                    && t.source.chars().count() >= 2
                    && !t.translation.trim().is_empty()
                    && source_contains_term(&src_joined, t)
            })
            .collect()
    };

    // Anchor terms used for DP alignment: proper nouns present in this chapter.
    let anchor_terms: Vec<&GlossaryTerm> = chapter_glossary
        .iter()
        .copied()
        .filter(|t| t.category.is_empty() || is_strict_proper_noun_category(&t.category))
        .collect();

    // Candidate terms checked for QA mismatches according to strictness setting.
    let candidate_terms: Vec<&GlossaryTerm> = chapter_glossary
        .iter()
        .copied()
        .filter(|t| {
            if t.category.is_empty() || is_strict_proper_noun_category(&t.category) {
                true
            } else if include_soft && is_soft_term_category(&t.category) {
                true
            } else {
                include_soft
            }
        })
        .collect();

    // The review flags an output block that repeats an earlier one (the model wrote it twice),
    // unless the source repeats it too.
    let tr_repeat_of: Option<Vec<Option<usize>>> = review.then(|| {
        let heading_of = |segs: &[HtmlSegment]| -> Vec<bool> {
            segs.iter().filter(|s| !s.untagged).map(|s| is_heading_tag(&s.tag)).collect()
        };
        let (src_heading, tr_heading) = (heading_of(&src_segs), heading_of(&tr_segs));
        let mut tr_repeat_of = repeated_blocks(&tr_paras, &tr_heading);
        if tr_repeat_of.iter().any(|r| r.is_some()) {
            // the author's own repeats are no model repeats: the scanner's length floor, scaled by
            // this chapter's source/output length ratio (10-21 letters)
            let letters = |paras: &[String]| -> usize {
                paras.iter().map(|p| p.chars().filter(|c| !c.is_whitespace()).count()).sum()
            };
            let min_len = (51 * letters(&src_paras) / letters(&tr_paras).max(1)).clamp(10, 21);
            let src_repeat_of = repeated_source_blocks(
                &src_paras,
                if src_heading.len() == src_paras.len() { &src_heading } else { &[] },
                min_len,
            );
            drop_source_repeats(&mut tr_repeat_of, &src_repeat_of);
        }
        tr_repeat_of
    });
    // The review pairs rows like PySide6 (by position); QA Studio's glossary diff keeps its DP.
    let block_rows: Vec<AlignedRow> = if review {
        review_pair_blocks(source_html, translated_html, &src_paras, &tr_paras, &src_segs, &tr_segs)
            .into_iter()
            .map(|(s, t)| AlignedRow {
                src_start: s.map_or(0, |s| s + 1),
                src_end: s.map_or(0, |s| s + 1),
                tr_start: t.map_or(0, |t| t + 1),
                tr_end: t.map_or(0, |t| t + 1),
                source: s.and_then(|s| src_paras.get(s).cloned()).unwrap_or_default(),
                translation: t.and_then(|t| tr_paras.get(t).cloned()).unwrap_or_default(),
            })
            .collect()
    } else {
        align_paragraphs(&src_paras, &tr_paras, &anchor_terms)
    };

    // Put each untagged translated text run in as its own row, in document order, and turn the
    // rows' translated block numbers into segment numbers (what `apply_paragraph_fix_range` and
    // the tag labels count).
    let mut aligned: Vec<AlignedRow> = Vec::with_capacity(block_rows.len() + tr_segs.len());
    let mut untagged_rows: Vec<bool> = Vec::with_capacity(block_rows.len() + tr_segs.len());
    {
        let to_seg = |block: usize| -> usize {
            if block == 0 || tr_block_seg.is_empty() {
                block
            } else {
                tr_block_seg.get(block - 1).copied().unwrap_or(block)
            }
        };
        // (segment number, translated blocks before it, text) of each untagged run
        let runs: Vec<(usize, usize, String)> = tr_segs
            .iter()
            .enumerate()
            .filter(|(_, s)| s.untagged)
            .map(|(i, s)| (i + 1, tr_segs[..i].iter().filter(|b| !b.untagged).count(), s.text.clone()))
            .collect();
        let mut next_run = 0usize;
        let mut emit_untagged = |upto: usize, aligned: &mut Vec<AlignedRow>, flags: &mut Vec<bool>| {
            while let Some((seg, blocks_before, text)) = runs.get(next_run) {
                if *blocks_before > upto {
                    break;
                }
                aligned.push(AlignedRow {
                    src_start: 0,
                    src_end: 0,
                    tr_start: *seg,
                    tr_end: *seg,
                    source: String::new(),
                    translation: text.clone(),
                });
                flags.push(true);
                next_run += 1;
            }
        };
        for mut row in block_rows {
            if row.tr_start > 0 {
                // the runs that come before this row's first translated block
                emit_untagged(row.tr_start - 1, &mut aligned, &mut untagged_rows);
            }
            row.tr_start = to_seg(row.tr_start);
            row.tr_end = to_seg(row.tr_end);
            aligned.push(row);
            untagged_rows.push(false);
        }
        emit_untagged(usize::MAX, &mut aligned, &mut untagged_rows);
    }

    // Precompute normalized text + stems per aligned row for fast window & chapter checks.
    let row_tr_meta: Vec<(String, String, Vec<String>)> = aligned
        .iter()
        .map(|row| {
            let tn = normalize_tr(&row.translation);
            let tl = normalize_loose(&row.translation);
            let ts = tokenize_stems(&tl);
            (tn, tl, ts)
        })
        .collect();

    // Chapter-wide presence: does each candidate term match ANY row in the translated chapter?
    let chapter_has_term: Vec<bool> = candidate_terms
        .iter()
        .map(|term| {
            row_tr_meta
                .iter()
                .any(|(tn, tl, ts)| term_matches_text(term, tn, tl, ts))
        })
        .collect();

    // the output blocks (0-based) each row holds, and the row (0-based) each block sits in
    let row_blocks: Vec<Vec<usize>> = aligned
        .iter()
        .map(|row| {
            if row.tr_start == 0 {
                return Vec::new();
            }
            (row.tr_start..=row.tr_end.max(row.tr_start))
                .filter_map(|seg| {
                    if tr_block_seg.is_empty() {
                        Some(seg - 1)
                    } else {
                        tr_block_seg.iter().position(|&s| s == seg)
                    }
                })
                .collect()
        })
        .collect();
    let block_row: HashMap<usize, usize> = row_blocks
        .iter()
        .enumerate()
        .flat_map(|(r, blocks)| blocks.iter().map(move |&b| (b, r)))
        .collect();

    let mut paragraphs = Vec::with_capacity(aligned.len());
    let mut all_issues = Vec::new();
    let mut issue_seq = 0usize;
    // Foreign-character filters (target language, excluded characters, emoticons, ruby text).
    let foreign_filter = file_checks::ForeignFilter::new(&opts.file_checks);
    let ruby_texts =
        if foreign_filter.exclude_ruby { file_checks::ruby_texts(translated_html) } else { Vec::new() };

    for (r_idx, row) in aligned.iter().enumerate() {
        let src = row.source.clone();
        let tr = row.translation.clone();
        let para_num = r_idx + 1;
        let mut p_issues = Vec::new();

        // 1. AI Artifacts / Refusals. With the scanner's settings the AI artifact check is the
        // Python one (`check_ai_artifacts`, step 6) instead.
        if matches!(
            opts.mode,
            QaScanMode::Quick | QaScanMode::Full | QaScanMode::AiHunter | QaScanMode::Custom
        ) && opts.checks.is_none()
        {
            if let Some(m) = ai_artifact_re().find(&tr) {
                issue_seq += 1;
                p_issues.push(QaIssue {
                    id: format!("ai-{issue_seq}"),
                    paragraph: para_num,
                    category: "ai_artifact".into(),
                    label: "AI artifact / refusal".into(),
                    token: m.as_str().to_string(),
                    expected: String::new(),
                    severity: "high".into(),
                    reason: "Detected AI refusal or meta-commentary in translation".into(),
                });
            }
        }

        // 2. Untranslated foreign / CJK characters
        if matches!(opts.mode, QaScanMode::Quick | QaScanMode::Full | QaScanMode::Custom) {
            let mut checked = tr.clone();
            for ruby in &ruby_texts {
                checked = checked.replace(ruby.as_str(), " ");
            }
            let (foreign_count, preview) = foreign_filter.foreign_chars(&checked);
            // Flag only above the threshold, as Glossarion's `total_non_target > threshold`.
            if foreign_count > opts.max_foreign_chars {
                issue_seq += 1;
                p_issues.push(QaIssue {
                    id: format!("foreign-{issue_seq}"),
                    paragraph: para_num,
                    category: "untranslated".into(),
                    label: "Untranslated text".into(),
                    token: preview,
                    expected: String::new(),
                    severity: "high".into(),
                    reason: "Untranslated CJK/foreign script remains in paragraph".into(),
                });
            }
        }

        // 3. Balanced Glossary Mismatch (aligned + morphological + ±1 window + chapter-established partial names)
        if !src.is_empty() && !tr.is_empty() {
            let (ref tr_norm, ref tr_loose, ref tr_stems) = row_tr_meta[r_idx];

            let mut present_terms: Vec<(usize, &GlossaryTerm, bool)> = candidate_terms
                .iter()
                .enumerate()
                .filter(|(_, term)| source_contains_term(&src, term))
                .map(|(ti, &term)| {
                    let direct_or_morph = term_matches_text(term, tr_norm, tr_loose, tr_stems);
                    let partial_char_hit = chapter_has_term[ti]
                        && partial_character_name_matches(term, tr_loose);

                    // ±1 aligned neighbor window suppresses residual sentence-boundary shuffling
                    // and natural pronoun elision right after a character was named.
                    let neighbor_hit = if direct_or_morph || partial_char_hit {
                        false
                    } else {
                        let prev_ok = r_idx > 0 && {
                            let (ref pn, ref pl, ref ps) = row_tr_meta[r_idx - 1];
                            term_matches_text(term, pn, pl, ps)
                                || (chapter_has_term[ti] && partial_character_name_matches(term, pl))
                        };
                        let next_ok = r_idx + 1 < row_tr_meta.len() && {
                            let (ref nn, ref nl, ref ns) = row_tr_meta[r_idx + 1];
                            term_matches_text(term, nn, nl, ns)
                                || (chapter_has_term[ti] && partial_character_name_matches(term, nl))
                        };
                        prev_ok || next_ok
                    };

                    (ti, term, direct_or_morph || partial_char_hit || neighbor_hit)
                })
                .collect();
            present_terms.sort_by(|a, b| {
                b.1.source
                    .chars()
                    .count()
                    .cmp(&a.1.source.chars().count())
            });

            let matched_sources: Vec<&str> = present_terms
                .iter()
                .filter(|(_, _, matched)| *matched)
                .map(|(_, t, _)| t.source.as_str())
                .collect();
            let mut seen_mismatch = HashSet::new();

            for &(ti, term, matched) in &present_terms {
                if matched {
                    continue;
                }
                // Suppress shorter term if a longer matched glossary term contains it
                // (e.g. matched "天青剑宗" shouldn't cause a false positive on "剑宗").
                let subsumed = matched_sources
                    .iter()
                    .any(|&longer| longer.len() > term.source.len() && longer.contains(&term.source));
                if subsumed {
                    continue;
                }
                let dedupe_key = (term.source.clone(), term.translation.to_ascii_lowercase());
                if !seen_mismatch.insert(dedupe_key) {
                    continue;
                }
                let is_soft = !term.category.is_empty() && is_soft_term_category(&term.category);
                let missing_chapter_wide = !chapter_has_term[ti];
                let (severity, reason) = if missing_chapter_wide && !is_soft {
                    (
                        "high".to_string(),
                        "Glossary name never appears anywhere in this chapter".to_string(),
                    )
                } else if is_soft {
                    (
                        "advisory".to_string(),
                        "Soft terminology audit (Strict Terms enabled)".to_string(),
                    )
                } else {
                    (
                        "high".to_string(),
                        "Proper noun not found in aligned paragraph or adjacent context".to_string(),
                    )
                };
                issue_seq += 1;
                p_issues.push(QaIssue {
                    id: format!("gloss-{issue_seq}"),
                    paragraph: para_num,
                    category: "glossary".into(),
                    label: "Glossary mismatch".into(),
                    token: term.source.clone(),
                    expected: term.translation.clone(),
                    severity,
                    reason,
                });
            }
        }

        // 4. Truncation (non-empty source paragraph with empty translation)
        if matches!(opts.mode, QaScanMode::Quick | QaScanMode::Full | QaScanMode::Custom)
            && src.chars().count() >= 25
            && tr.trim().is_empty()
        {
            issue_seq += 1;
            p_issues.push(QaIssue {
                id: format!("trunc-{issue_seq}"),
                paragraph: para_num,
                category: "truncation".into(),
                label: "Missing translation".into(),
                token: src.chars().take(24).collect(),
                expected: String::new(),
                severity: "high".into(),
                reason: "Source paragraph has no aligned translation".into(),
            });
        }

        // 4b. Text outside every paragraph/heading tag (often leaked model reasoning)
        let untagged = untagged_rows.get(r_idx).copied().unwrap_or(false);
        if untagged {
            issue_seq += 1;
            p_issues.push(QaIssue {
                id: format!("untagged-{issue_seq}"),
                paragraph: para_num,
                category: "untagged_text".into(),
                label: UNTAGGED_TEXT_LABEL.into(),
                token: String::new(),
                expected: String::new(),
                severity: "high".into(),
                reason: "Text outside any paragraph or heading tag".into(),
            });
        }

        // 4c. The review: an output block that repeats an earlier one (the model wrote it twice)
        if let Some(repeat_of) = tr_repeat_of.as_ref() {
            let earlier = row_blocks[r_idx]
                .iter()
                .find_map(|&b| repeat_of.get(b).copied().flatten());
            if let Some(k) = earlier {
                issue_seq += 1;
                let first_row = block_row.get(&k).map(|r| format!("¶{}", r + 1)).unwrap_or_default();
                p_issues.push(QaIssue {
                    id: format!("repeat-{issue_seq}"),
                    paragraph: para_num,
                    category: "repeated_output".into(),
                    label: REPEATED_OUTPUT_LABEL.into(),
                    token: first_row,
                    expected: String::new(),
                    severity: "high".into(),
                    reason: "The output repeats an earlier passage".into(),
                });
            }
        }

        all_issues.extend(p_issues.clone());
        paragraphs.push(QaParagraph {
            index: para_num,
            source_label: row.source_label(),
            tr_index: row.tr_start,
            tr_end: row.tr_end,
            source: src,
            translation: tr,
            issues: p_issues,
            source_tag_label: src_label_of(row.src_start),
            target_tag_label: if row.tr_start > 0 {
                tr_labels.get(row.tr_start - 1).cloned().unwrap_or_default()
            } else {
                String::new()
            },
            untagged,
        });
    }

    // 5. Per-file checks of the QA Scanner (qa_scanner_settings.*): LLM token issues, translation
    // artifacts, images, punctuation, quotation marks, HTML structure, headers, word-count ratio,
    // repetition and potential truncation.
    if opts.mode != QaScanMode::GlossaryOnly {
        for fi in file_checks::run_file_checks(
            &opts.file_checks,
            source_html,
            translated_html,
            trans_path,
            opts.min_duplicate_words,
        ) {
            issue_seq += 1;
            let file_issue = QaIssue {
                id: format!("file-{issue_seq}"),
                paragraph: 1,
                category: fi.class.into(),
                label: fi.code,
                token: String::new(),
                expected: String::new(),
                severity: "high".into(),
                reason: "QA Scanner file check".into(),
            };
            all_issues.push(file_issue.clone());
            // The review shows "N headers found" on the rows that hold the 2nd and later header
            // (the extra ones), not on the chapter's first row.
            let extra_header_rows: Vec<usize> = if review
                && file_issue.label.starts_with("multiple_headers")
            {
                // the allowance is the source's header count (at least one), as the check uses
                let allowance = src_segs
                    .iter()
                    .filter(|s| !s.untagged && is_heading_tag(&s.tag))
                    .count()
                    .max(1);
                let mut seen = 0usize;
                let extra: Vec<bool> = tr_segs
                    .iter()
                    .map(|s| {
                        if !s.untagged && is_heading_tag(&s.tag) {
                            seen += 1;
                            seen > allowance
                        } else {
                            false
                        }
                    })
                    .collect();
                paragraphs
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| {
                        p.tr_index > 0
                            && (p.tr_index..=p.tr_end.max(p.tr_index))
                                .any(|seg| extra.get(seg - 1).copied().unwrap_or(false))
                    })
                    .map(|(i, _)| i)
                    .collect()
            } else {
                Vec::new()
            };
            if extra_header_rows.is_empty() {
                if let Some(first) = paragraphs.first_mut() {
                    first.issues.push(file_issue);
                }
            } else {
                for i in extra_header_rows {
                    let mut issue = file_issue.clone();
                    issue.paragraph = paragraphs[i].index;
                    paragraphs[i].issues.push(issue);
                }
            }
        }
    }

    if matches!(opts.mode, QaScanMode::Quick | QaScanMode::Full | QaScanMode::Custom) {
        // 5d. Chapter-level severe length truncation
        let src_total_chars: usize = src_paras.iter().map(|s| s.chars().count()).sum();
        let tr_total_chars: usize = tr_paras.iter().map(|s| s.chars().count()).sum();
        if src_total_chars >= 400 && (tr_total_chars as f64 / src_total_chars as f64) < 0.15 {
            issue_seq += 1;
            let trunc_issue = QaIssue {
                id: format!("chtrunc-{issue_seq}"),
                paragraph: 1,
                category: "truncation".into(),
                label: "Severe chapter truncation".into(),
                token: format!("{tr_total_chars} / {src_total_chars} chars"),
                expected: String::new(),
                severity: "high".into(),
                reason: "Translated length is under 15% of source length".into(),
            };
            all_issues.push(trunc_issue.clone());
            if let Some(first) = paragraphs.first_mut() {
                first.issues.push(trunc_issue);
            }
        }
    }

    // 6. The scanner's toggled checks (AI artifacts, encoding, glossary leakage, HTML structure,
    // all text in one header, custom tags, link targets), reported on the chapter as a whole.
    if let Some(check_settings) = opts.checks.as_ref() {
        if opts.mode != QaScanMode::GlossaryOnly {
            let lower_path = trans_path.to_ascii_lowercase();
            let html_file = lower_path.is_empty()
                || [".html", ".xhtml", ".htm"].iter().any(|e| lower_path.ends_with(e));
            let source = (!source_html.trim().is_empty()).then_some(source_html);
            for found in checks::chapter_check_issues(
                translated_html,
                source,
                trans_path,
                check_settings,
                opts.mode == QaScanMode::Quick,
                html_file,
            ) {
                issue_seq += 1;
                let token = if found.example.is_empty() { found.text.clone() } else { found.example };
                let doc_issue = QaIssue {
                    id: format!("{}-{issue_seq}", found.class),
                    paragraph: 1,
                    category: found.class.to_string(),
                    label: found.text,
                    token,
                    expected: String::new(),
                    severity: found.severity.to_string(),
                    reason: String::new(),
                };
                all_issues.push(doc_issue.clone());
                if let Some(first) = paragraphs.first_mut() {
                    first.issues.push(doc_issue);
                }
            }
        }
    }

    QaDiffData {
        chapter_id: chapter_id.to_string(),
        trans_path: trans_path.to_string(),
        paragraphs,
        issues: all_issues,
        source_unit_count,
        target_unit_count,
    }
}

fn word_set(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 3)
        .map(|w| w.to_ascii_lowercase())
        .collect()
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = (a.len() + b.len()) as f64 - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Chapter input for batch QA scanning.
#[derive(Debug, Clone)]
pub struct ChapterScanInput {
    pub id: String,
    pub title: String,
    pub output_file: String,
    pub source_html: String,
    pub translated_html: String,
}

/// Run a multi-threaded native QA scan across all chapters of a book.
pub fn scan_chapters(
    inputs: &[ChapterScanInput],
    glossary: &[GlossaryTerm],
    opts: &QaScanOptions,
) -> QaScanReport {
    // `configure_qa_cache`: every scan starts with empty caches of the configured sizes.
    cache::configure(&opts.cache);
    let mut reports: Vec<QaChapterReport> = std::thread::scope(|s| {
        let chunk_size = (inputs.len()
            / std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .max(1))
        .max(1);
        let mut handles = Vec::new();
        for chunk in inputs.chunks(chunk_size) {
            handles.push(s.spawn(move || {
                chunk
                    .iter()
                    .map(|ch| {
                        // min_file_length: files with less text are not scanned
                        if opts.file_checks.min_file_length > 0
                            && file_checks::text_length(&ch.translated_html) < opts.file_checks.min_file_length
                        {
                            return QaChapterReport {
                                id: ch.id.clone(),
                                title: ch.title.clone(),
                                output_file: ch.output_file.clone(),
                                qa_failed: false,
                                issue_count: 0,
                                issues: Vec::new(),
                                issue_classes: Vec::new(),
                                issue_previews: Vec::new(),
                            };
                        }
                        let diff = analyze_chapter_diff(
                            &ch.id,
                            &ch.output_file,
                            &ch.source_html,
                            &ch.translated_html,
                            glossary,
                            opts,
                        );
                        let mut classes: Vec<String> =
                            diff.issues.iter().map(|i| i.category.clone()).collect();
                        classes.sort();
                        classes.dedup();
                        let summaries: Vec<String> = diff
                            .issues
                            .iter()
                            .take(12)
                            .map(|i| {
                                if i.token.is_empty() {
                                    format!("¶{}: {}", i.paragraph, i.label)
                                } else if i.expected.is_empty() {
                                    format!("¶{}: {} ({})", i.paragraph, i.label, i.token)
                                } else {
                                    format!(
                                        "¶{}: {} ({} → {})",
                                        i.paragraph, i.label, i.token, i.expected
                                    )
                                }
                            })
                            .collect();
                        let previews: Vec<String> = summaries.iter().take(3).cloned().collect();
                        QaChapterReport {
                            id: ch.id.clone(),
                            title: ch.title.clone(),
                            output_file: ch.output_file.clone(),
                            qa_failed: !diff.issues.is_empty(),
                            issue_count: diff.issues.len(),
                            issues: summaries,
                            issue_classes: classes,
                            issue_previews: previews,
                        }
                    })
                    .collect::<Vec<_>>()
            }));
        }
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });

    if let Some(check) = opts.thinking_preamble.as_ref() {
        for (rep, ch) in reports.iter_mut().zip(inputs) {
            let text = split_paragraphs(&ch.translated_html).join("\n");
            let hits = check.hits(&text);
            if let Some(first) = hits.first() {
                let first: String = first.chars().take(40).collect();
                let msg = if hits.len() > 1 {
                    format!("ai_thinking_preamble: '{first}' (+{} more)", hits.len() - 1)
                } else {
                    format!("ai_thinking_preamble: '{first}'")
                };
                push_chapter_issue(rep, "ai_thinking_preamble", msg);
            }
        }
    }

    // Duplicate detection across consecutive chapters (or all pairs in Full mode)
    if matches!(opts.mode, QaScanMode::Quick | QaScanMode::Full)
        && inputs.len() >= 2
        && !(opts.mode == QaScanMode::Quick && opts.quick_sample_size == 0)
    {
        let word_sets: Vec<(usize, std::sync::Arc<HashSet<String>>)> = inputs
            .iter()
            .map(|ch| {
                if opts.file_checks.min_file_length > 0
                    && file_checks::text_length(&ch.translated_html) < opts.file_checks.min_file_length
                {
                    return (0, std::sync::Arc::new(HashSet::new()));
                }
                let mut plain = split_paragraphs(&ch.translated_html).join(" ");
                if opts.mode == QaScanMode::Quick && opts.quick_sample_size > 0 {
                    plain = plain.chars().take(opts.quick_sample_size as usize).collect();
                }
                let wc = plain.split_whitespace().count();
                let key = cache::key_of::<str>(&[&plain]);
                let set = match cache::with(|c| c.content_hashes.get(key)) {
                    Some(s) => s,
                    None => {
                        let s = std::sync::Arc::new(word_set(&plain));
                        cache::with(|c| c.content_hashes.put(key, s.clone()));
                        s
                    }
                };
                (wc, set)
            })
            .collect();

        for i in 0..inputs.len() {
            if word_sets[i].0 < opts.min_duplicate_words {
                continue;
            }
            let max_j = if matches!(opts.mode, QaScanMode::Full | QaScanMode::Custom) {
                inputs.len()
            } else {
                (i + 2).min(inputs.len())
            };
            for j in (i + 1)..max_j {
                if word_sets[j].0 < opts.min_duplicate_words {
                    continue;
                }
                let sim = jaccard(&word_sets[i].1, &word_sets[j].1);
                if sim >= opts.duplicate_overlap_threshold {
                    let msg = format!(
                        "Duplicate of {} ({:.0}% word overlap)",
                        inputs[i].title,
                        sim * 100.0
                    );
                    let rep = &mut reports[j];
                    rep.qa_failed = true;
                    rep.issue_count += 1;
                    rep.issues.push(msg.clone());
                    if !rep.issue_classes.iter().any(|c| c == "duplicate") {
                        rep.issue_classes.push("duplicate".into());
                    }
                    if rep.issue_previews.len() < 3 {
                        rep.issue_previews.push(msg);
                    }
                }
            }
        }
    }

    if matches!(opts.mode, QaScanMode::AiHunter | QaScanMode::Custom) && inputs.len() >= 2 {
        let texts: Vec<String> = inputs.iter().map(|c| c.translated_html.clone()).collect();
        let hits = if opts.mode == QaScanMode::AiHunter {
            hunter::ai_hunter_pass(&texts, &opts.ai_hunter)
        } else {
            hunter::custom_pass(&texts, &opts.custom, &opts.ai_hunter)
        };
        let label = if opts.mode == QaScanMode::AiHunter { "AI Hunter" } else { "Custom scan" };
        for hit in hits {
            if let Some(n) = hit.non_target_chars {
                let msg = format!(
                    "{label}: non-target language detected ({n} characters not in {}, threshold {})",
                    opts.ai_hunter.resolved_target_language(),
                    opts.ai_hunter.lang_threshold
                );
                push_chapter_issue(&mut reports[hit.index], "duplicate", msg);
                continue;
            }
            let msg = format!(
                "Duplicate of {} ({label}: {:.0}% via {})",
                inputs[hit.earlier].title,
                hit.confidence * 100.0,
                hit.methods.join(", ")
            );
            push_chapter_issue(&mut reports[hit.index], "duplicate", msg);
        }
    }

    let mut issue_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut flagged_count = 0usize;
    for rep in &reports {
        if rep.qa_failed {
            flagged_count += 1;
        }
        for cls in &rep.issue_classes {
            *issue_counts.entry(cls.clone()).or_insert(0) += 1;
        }
    }

    QaScanReport {
        mode: opts.mode,
        total_chapters: reports.len(),
        flagged_count,
        issue_counts,
        chapters: reports,
    }
}

/// Add an issue to the report chapter `chapter_id` and refresh the report's totals. Used by the
/// async AI checks that run after `scan_chapters`.
pub fn add_chapter_issue(report: &mut QaScanReport, chapter_id: &str, class: &str, msg: String) {
    if let Some(rep) = report.chapters.iter_mut().find(|c| c.id == chapter_id) {
        push_chapter_issue(rep, class, msg);
    }
    report.flagged_count = report.chapters.iter().filter(|c| c.qa_failed).count();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for rep in &report.chapters {
        for cls in &rep.issue_classes {
            *counts.entry(cls.clone()).or_insert(0) += 1;
        }
    }
    report.issue_counts = counts;
}
fn push_chapter_issue(rep: &mut QaChapterReport, class: &str, msg: String) {
    rep.qa_failed = true;
    rep.issue_count += 1;
    rep.issues.push(msg.clone());
    if !rep.issue_classes.iter().any(|c| c == class) {
        rep.issue_classes.push(class.to_string());
    }
    if rep.issue_previews.len() < 3 {
        rep.issue_previews.push(msg);
    }
}

/// Replace 1-indexed paragraph `paragraph_index` in an HTML file on disk while preserving
/// surrounding DOM markup (`<h1>`, `<img>`, `<style>`, attributes, etc.).
pub fn apply_paragraph_fix(
    trans_path: &Path,
    paragraph_index: usize,
    new_text: &str,
) -> Result<String> {
    apply_paragraph_fix_range(trans_path, paragraph_index, paragraph_index, new_text)
}

/// Replace 1-indexed paragraph range `start_index..=end_index` in an HTML file on disk while
/// preserving surrounding DOM markup. Supports 1:1, 2:1, and 1:2 aligned rows cleanly.
pub fn apply_paragraph_fix_range(
    trans_path: &Path,
    start_index: usize,
    end_index: usize,
    new_text: &str,
) -> Result<String> {
    let end_index = end_index.max(start_index);
    let raw = std::fs::read_to_string(trans_path)?;

    // The review entries (`html_segments`, the numbering `analyze_chapter_diff` uses): non-empty
    // blocks plus untagged text runs. An untagged run is edited in place, without a wrapper; a
    // multi-entry range only touches its blocks.
    let segs = html_segments(&raw);
    let has_blocks = segs.iter().any(|s| !s.untagged);
    if has_blocks && start_index >= 1 && end_index <= segs.len() {
        let single = start_index == end_index;
        // (outer_start, outer_end, inner_start, inner_end)
        let blocks: Vec<(usize, usize, usize, usize)> = segs[start_index - 1..end_index]
            .iter()
            .filter(|s| single || !s.untagged)
            .map(|s| (s.outer.0, s.outer.1, s.inner.0, s.inner.1))
            .collect();
        let count = blocks.len().max(1);
        let lines: Vec<String> = new_text
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .map(|l| {
                l.replace('&', "&amp;")
                    .replace('<', "&lt;")
                    .replace('>', "&gt;")
            })
            .collect();

        let mut updated = raw.clone();
        if count == 1 {
            let (_, _, inner_s, inner_e) = blocks[0];
            let escaped = new_text
                .trim()
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            updated.replace_range(inner_s..inner_e, &escaped);
        } else if lines.len() >= count {
            // Replace each block in-place right-to-left so earlier byte offsets remain valid
            for offset in (0..count).rev() {
                let (_, _, inner_s, inner_e) = blocks[offset];
                let seg = if offset + 1 == count {
                    lines[offset..].join(" ")
                } else {
                    lines[offset].clone()
                };
                updated.replace_range(inner_s..inner_e, &seg);
            }
        } else {
            // User merged a 1:2 split into fewer lines: remove extra trailing blocks right-to-left
            for offset in (1..count).rev() {
                let (outer_s, outer_e, _, _) = blocks[offset];
                updated.replace_range(outer_s..outer_e, "");
            }
            let (_, _, inner_s, inner_e) = blocks[0];
            let merged = lines.join(" ");
            updated.replace_range(inner_s..inner_e, &merged);
        }
        std::fs::write(trans_path, &updated)?;
        return Ok(updated);
    }

    // Fallback for plain-text files without HTML block tags
    let mut paras = split_paragraphs(&raw);
    if start_index == 0 || end_index > paras.len() {
        anyhow::bail!(
            "Paragraph range {start_index}..={end_index} out of range (1..={})",
            paras.len()
        );
    }
    let replacement_lines: Vec<String> = new_text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let replacement = if replacement_lines.is_empty() {
        vec![new_text.trim().to_string()]
    } else {
        replacement_lines
    };
    paras.splice((start_index - 1)..end_index, replacement);

    let mut html =
        String::from("<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"/></head><body>\n");
    for p in &paras {
        let esc = p
            .replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;");
        html.push_str("<p>");
        html.push_str(&esc);
        html.push_str("</p>\n");
    }
    html.push_str("</body></html>\n");
    std::fs::write(trans_path, &html)?;
    Ok(html)
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Render a standalone, Glossarion Rust-styled HTML QA Scan Report with KPI summary,
/// issue-type breakdown, interactive search/filter, and expandable per-chapter details.
pub fn render_qa_report_html(book_title: &str, report: &QaScanReport) -> String {
    let clean_count = report.total_chapters.saturating_sub(report.flagged_count);
    let health_pct = if report.total_chapters > 0 {
        (clean_count as f64 / report.total_chapters as f64) * 100.0
    } else {
        100.0
    };

    let mut chips = String::new();
    let mut keys: Vec<_> = report.issue_counts.iter().collect();
    keys.sort_by(|a, b| b.1.cmp(a.1));
    for (kind, count) in keys {
        chips.push_str(&format!(
            r#"<span class="chip"><strong>{}</strong> {}</span>"#,
            count,
            html_escape(&kind.replace('_', " "))
        ));
    }

    let mut cards = String::new();
    for ch in &report.chapters {
        if !ch.qa_failed {
            continue;
        }
        let mut issue_items = String::new();
        for iss in &ch.issues {
            issue_items.push_str(&format!(r#"<li>{}</li>"#, html_escape(iss)));
        }
        let badges: String = ch
            .issue_classes
            .iter()
            .map(|t| {
                format!(
                    r#"<span class="badge">{}</span>"#,
                    html_escape(&t.replace('_', " "))
                )
            })
            .collect();
        cards.push_str(&format!(
            r#"<details class="card" data-search="{search}" open>
  <summary>
    <div class="ch-title"><strong>{title}</strong><span class="mono">{id}</span></div>
    <div class="badges">{badges}<span class="count">{cnt} issue(s)</span></div>
  </summary>
  <ul class="issues">{issues}</ul>
</details>
"#,
            search = html_escape(
                &format!("{} {} {}", ch.title, ch.id, ch.issues.join(" ")).to_lowercase()
            ),
            title = html_escape(&ch.title),
            id = html_escape(&ch.id),
            badges = badges,
            cnt = ch.issues.len(),
            issues = issue_items,
        ));
    }
    if cards.is_empty() {
        cards.push_str(
            r#"<div class="empty">All scanned chapters passed QA with zero issues.</div>"#,
        );
    }

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>QA Scan Report — {title}</title>
<style>
  :root {{ --bg:#faf8f8; --card:#ffffff; --fg:#18181b; --muted:#71717a; --line:#e4e4e7; --accent:#e11d48; --ok:#10b981; --warn:#f59e0b; }}
  @media (prefers-color-scheme:dark) {{ :root {{ --bg:#111114; --card:#18181d; --fg:#f4f4f5; --muted:#a1a1aa; --line:#27272f; }} }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--fg); line-height:1.5; }}
  .wrap {{ max-width:1100px; margin:0 auto; padding:28px 24px 56px; }}
  header {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:20px; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); font-weight:600; }}
  .kpi .val {{ font-size:24px; font-weight:700; margin-top:4px; font-variant-numeric:tabular-nums; }}
  .ok {{ color:var(--ok); }} .bad {{ color:var(--accent); }}
  .chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:18px; }}
  .chip {{ background:var(--card); border:1px solid var(--line); border-radius:999px; padding:4px 11px; font-size:12px; }}
  .search {{ width:100%; padding:10px 14px; border-radius:10px; border:1px solid var(--line); background:var(--card); color:var(--fg); font-size:13px; margin-bottom:16px; outline:none; }}
  .search:focus {{ border-color:var(--accent); }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; margin-bottom:10px; overflow:hidden; }}
  .card summary {{ list-style:none; cursor:pointer; padding:13px 16px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; }}
  .ch-title {{ display:flex; align-items:center; gap:10px; font-size:14px; }}
  .mono {{ font-family:"JetBrains Mono",ui-monospace,monospace; font-size:11.5px; color:var(--muted); }}
  .badges {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px; }}
  .badge {{ background:rgba(225,29,72,0.12); color:var(--accent); border-radius:999px; padding:2px 8px; font-size:11px; font-weight:600; }}
  .count {{ font-size:12px; color:var(--muted); margin-left:4px; }}
  .issues {{ margin:0; padding:10px 20px 14px 36px; border-top:1px solid var(--line); font-size:13px; }}
  .issues li {{ margin:4px 0; }}
  .empty {{ text-align:center; padding:48px 20px; color:var(--ok); font-weight:600; background:var(--card); border:1px solid var(--line); border-radius:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>QA Scan Report — {title}</h1>
      <div class="sub">Generated by Glossarion Rust (experimental) QA engine</div>
    </div>
  </header>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Scanned Chapters</div><div class="val">{total}</div></div>
    <div class="kpi"><div class="lbl">Clean Chapters</div><div class="val ok">{clean}</div></div>
    <div class="kpi"><div class="lbl">Flagged Chapters</div><div class="val bad">{flagged}</div></div>
    <div class="kpi"><div class="lbl">Health Score</div><div class="val">{health:.1}%</div></div>
  </div>
  <div class="chips">{chips}</div>
  <input class="search" id="q" type="search" placeholder="Filter flagged chapters or issue text…"/>
  <div id="list">{cards}</div>
</div>
<script>
document.getElementById('q').addEventListener('input', e => {{
  const q = e.target.value.trim().toLowerCase();
  for (const el of document.querySelectorAll('#list .card')) {{
    el.style.display = !q || el.dataset.search.includes(q) ? '' : 'none';
  }}
}});
</script>
</body>
</html>
"#,
        title = html_escape(book_title),
        total = report.total_chapters,
        clean = clean_count,
        flagged = report.flagged_count,
        health = health_pct,
        chips = chips,
        cards = cards,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_glossary_ai_foreign_and_duplicates() {
        let glossary = vec![
            GlossaryTerm {
                id: 1,
                book_id: "b1".into(),
                source: "余泽".into(),
                translation: "Yu Ze".into(),
                category: "character".into(),
                gender: "male".into(),
                note: String::new(),
                aliases: vec![],
                auto_inject: true,
                occurrences: 1,
                first_chapter: String::new(),
                extra: Default::default(),
            },
            // Single-char term should NOT trigger noisy mismatch
            GlossaryTerm {
                id: 2,
                book_id: "b1".into(),
                source: "主".into(),
                translation: "Zhu".into(),
                category: "character".into(),
                gender: String::new(),
                note: String::new(),
                aliases: vec![],
                auto_inject: true,
                occurrences: 1,
                first_chapter: String::new(),
                extra: Default::default(),
            },
        ];

        let src = "<p>余泽看着宗主，微微一笑。</p><p>第二段内容。</p>";
        let tr = "<p>Someone looked at the Sect Master and smiled.</p><p>As an AI, I cannot translate 这段未翻译的中文内容。</p>";
        let diff = analyze_chapter_diff(
            "ch1",
            "ch1.html",
            src,
            tr,
            &glossary,
            &QaScanOptions::default(),
        );

        assert!(diff
            .issues
            .iter()
            .any(|i| i.category == "glossary" && i.token == "余泽"));
        assert!(
            !diff.issues.iter().any(|i| i.token == "主"),
            "single-char term must not trigger noise"
        );
        assert!(diff.issues.iter().any(|i| i.category == "ai_artifact"));
        assert!(diff.issues.iter().any(|i| i.category == "untranslated"));
    }

    #[test]
    fn foreign_char_threshold_flags_only_above_it() {
        // Three CJK characters: flagged when the threshold is below 3, as `total_non_target >
        // threshold` in Glossarion.
        let tr = "<p>He said 你好吗 to her.</p>";
        let flagged = |max: usize| {
            let opts = QaScanOptions { max_foreign_chars: max, ..QaScanOptions::default() };
            analyze_chapter_diff("ch1", "ch1.html", "<p>x</p>", tr, &[], &opts)
                .issues
                .iter()
                .any(|i| i.category == "untranslated")
        };
        assert!(flagged(0));
        assert!(flagged(2));
        assert!(!flagged(3));
        // PySide6's defaults: foreign_char_threshold 0, min_duplicate_word_count 500
        let d = QaScanOptions::default();
        assert_eq!((d.max_foreign_chars, d.min_duplicate_words), (0, 500));
    }

    #[test]
    fn applies_paragraph_fix_preserving_dom_markup() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("ch1.html");
        std::fs::write(
            &path,
            "<html><body><h1>Chapter 1</h1><img src=\"art.jpg\"/><p>Wrong name.</p></body></html>",
        )
        .unwrap();
        let updated = apply_paragraph_fix(&path, 2, "Yu Ze smiled.").unwrap();
        assert!(updated.contains("<h1>Chapter 1</h1>"));
        assert!(updated.contains("<img src=\"art.jpg\"/>"));
        assert!(updated.contains("<p>Yu Ze smiled.</p>"));
    }

    #[test]
    fn detects_repetition_loop_and_missing_images() {
        let src = r#"<p>Hello</p><img src="a.jpg"/><img src="b.jpg"/>"#;
        let line = "This exact translated sentence is repeated over and over again.";
        // the QA Scanner flags a sentence repeated 10+ times (has_repeating_sentences)
        let tr = format!("{}<img src=\"a.jpg\"/>", format!("<p>{line}</p>").repeat(12));
        let diff =
            analyze_chapter_diff("ch1", "ch1.html", src, &tr, &[], &QaScanOptions::default());
        assert!(diff.issues.iter().any(|i| i.category == "repetition" && i.label == "excessive_repetition"));
        assert!(diff
            .issues
            .iter()
            .any(|i| i.category == "missing_image" && i.label == "missing_images_1_lost_(1/2)"));

        // both checks follow their qa_scanner_settings switches
        let mut opts = QaScanOptions::default();
        opts.file_checks = file_checks::QaCheckSettings::from_lookup(&|k| match k {
            "qa_scanner_settings.check_repetition" | "qa_scanner_settings.check_missing_images" => {
                Some(serde_json::Value::Bool(false))
            }
            _ => None,
        });
        let diff = analyze_chapter_diff("ch1", "ch1.html", src, &tr, &[], &opts);
        assert!(!diff.issues.iter().any(|i| i.category == "repetition" || i.category == "missing_image"));
    }

    #[test]
    fn scan_reports_file_checks_and_skips_short_files() {
        let src = "<p>Why? Really!</p>";
        let inputs = vec![
            ChapterScanInput {
                id: "1".into(),
                title: "One".into(),
                output_file: "c1.html".into(),
                source_html: src.into(),
                translated_html: "<p>Why. Really.</p>".into(),
            },
            ChapterScanInput {
                id: "2".into(),
                title: "Two".into(),
                output_file: "c2.html".into(),
                source_html: src.into(),
                translated_html: "<p>Hi</p>".into(),
            },
        ];
        let mut opts = QaScanOptions::default();
        opts.file_checks.check_punctuation_mismatch = true;
        let report = scan_chapters(&inputs, &[], &opts);
        assert!(report.chapters[0].issues.iter().any(|m| m == "¶1: ?_punctuation_100%_lost_(0/1)"), "{:?}", report.chapters[0].issues);
        assert!(report.chapters[0].issue_classes.iter().any(|c| c == "punctuation"));
        // min_file_length: files with less visible text are not scanned
        opts.file_checks.min_file_length = 5;
        let report = scan_chapters(&inputs, &[], &opts);
        assert!(report.chapters[0].qa_failed);
        assert!(!report.chapters[1].qa_failed && report.chapters[1].issues.is_empty());
    }

    #[test]
    fn glossary_mismatch_suppresses_subsumed_and_normalized_hits() {
        let glossary = vec![
            GlossaryTerm {
                id: 1,
                book_id: "b1".into(),
                source: "天青剑宗".into(),
                translation: "Azure-Sword Sect".into(),
                category: "organization".into(),
                gender: String::new(),
                note: String::new(),
                aliases: vec![],
                auto_inject: true,
                occurrences: 1,
                first_chapter: String::new(),
                extra: Default::default(),
            },
            GlossaryTerm {
                id: 2,
                book_id: "b1".into(),
                source: "剑宗".into(),
                translation: "Blade Order".into(),
                category: "organization".into(),
                gender: String::new(),
                note: String::new(),
                aliases: vec![],
                auto_inject: true,
                occurrences: 1,
                first_chapter: String::new(),
                extra: Default::default(),
            },
        ];
        // Hyphen vs space normalized ("Azure Sword Sect" matches "Azure-Sword Sect"),
        // and shorter subsumed "剑宗" should not trigger a false positive.
        let src = "<p>他加入了天青剑宗。</p>";
        let tr = "<p>He joined the Azure Sword Sect.</p>";
        let diff = analyze_chapter_diff("ch1", "ch1.html", src, tr, &glossary, &QaScanOptions::default());
        assert!(
            diff.issues.is_empty(),
            "expected no false positives, got: {:?}",
            diff.issues
        );
    }

    fn make_term(source: &str, translation: &str, category: &str) -> GlossaryTerm {
        GlossaryTerm {
            id: 1,
            book_id: "b1".into(),
            source: source.into(),
            translation: translation.into(),
            category: category.into(),
            gender: String::new(),
            note: String::new(),
            aliases: vec![],
            auto_inject: true,
            occurrences: 1,
            first_chapter: String::new(),
            extra: Default::default(),
        }
    }

    #[test]
    fn dp_aligner_handles_merged_source_paragraphs_without_cascade_drift() {
        let glossary = vec![
            make_term("虞弦纤", "Yu Xianxian", "character"),
            make_term("宣尺媚", "Xuan Chimei", "character"),
            make_term("陈淮生", "Chen Huaisheng", "character"),
        ];
        // Reproduces Chapter 6 ¶83–¶87 where source ¶2 + ¶3 were merged by the LLM into 1 paragraph
        let src = concat!(
            "<p>看着陈淮生有些艳羡的目光，虞弦纤倒是能理解对方的感触。</p>",
            "<p>但现实就是如此残酷，同样是先天道种，你奔波数年，年近</p>",
            "<p>二十，却一无所得，而人家才不过十三四岁就要入大宗门静待高飞了。</p>",
            "<p>“尺媚，你和世兄也多年未见，不如就先去说说话。”虞弦纤很识趣。</p>",
            "<p>宣尺媚也点点头。</p>",
        );
        let tr = concat!(
            "<p>Seeing Chen Huaisheng's envious gaze, Yu Xianxian could understand his feelings.</p>",
            "<p>But reality was simply this cruel. They were both born with an Innate Dao Seed. He had traveled and struggled for years, approaching twenty with nothing to show for it, while she was only thirteen or fourteen and was already about to enter a major sect, waiting to soar.</p>",
            "<p>“Chimei, you and your elder brother have not seen each other in many years. Why don't you go talk with him?” Yu Xianxian was being considerate.</p>",
            "<p>Xuan Chimei nodded as well.</p>",
        );

        let diff = analyze_chapter_diff("ch6", "ch6.html", src, tr, &glossary, &QaScanOptions::default());
        assert!(
            diff.issues.is_empty(),
            "merged source paragraphs must not trigger cascade glossary mismatches, got: {:?}",
            diff.issues
        );
        assert_eq!(diff.paragraphs.len(), 4);
        assert_eq!(diff.paragraphs[1].source_label, "2–3");
        assert_eq!(diff.paragraphs[2].source_label, "4");
        assert_eq!(diff.paragraphs[2].tr_index, 3);
    }

    #[test]
    fn morphological_inflections_and_soft_categories_suppress_false_positives() {
        let glossary = vec![
            make_term("入道", "Enter the Dao", "cultivation"),
            make_term("炼气", "Qi Refinement", "cultivation"),
            make_term("先天道种", "Innate Dao Seed", "concept"),
        ];
        // Reproduces Chapter 5 ¶64–¶65 natural English gerund/past tense inflections
        let src = concat!(
            "<p>或者这就是所谓的入道？</p>",
            "<p>每个人入道破境的感觉都完全不一样，而尤以入道炼气为最独特。</p>",
            "<p>甚至有人不知不觉间就入道破境了。</p>",
            "<p>先天道种极其罕见。</p>",
        );
        let tr = concat!(
            "<p>Could this be what it meant to Enter the Dao?</p>",
            "<p>Everyone's sensation upon entering the Dao and breaking through a realm was completely different, especially when entering the Dao and beginning Qi Refinement.</p>",
            "<p>Some people even entered the Dao and broke through without realizing it.</p>",
            "<p>A natural spiritual aptitude was extremely rare.</p>",
        );

        // Default mode: soft categories are quiet (0 issues)
        let default_diff =
            analyze_chapter_diff("ch5", "ch5.html", src, tr, &glossary, &QaScanOptions::default());
        assert!(
            default_diff.issues.is_empty(),
            "default mode should not nag on soft concepts, got: {:?}",
            default_diff.issues
        );

        // Strict Terms mode: "entering the Dao" and "entered the Dao" STILL pass via morphology,
        // while paraphrased "先天道种" surfaces as an advisory issue.
        let strict_opts = QaScanOptions {
            strict_terms: true,
            ..Default::default()
        };
        let strict_diff =
            analyze_chapter_diff("ch5", "ch5.html", src, tr, &glossary, &strict_opts);
        assert!(
            !strict_diff.issues.iter().any(|i| i.token == "入道"),
            "entering/entered the Dao must match Enter the Dao morphologically, got: {:?}",
            strict_diff.issues
        );
        let concept_issue = strict_diff
            .issues
            .iter()
            .find(|i| i.token == "先天道种")
            .expect("paraphrased concept should appear when strict_terms is enabled");
        assert_eq!(concept_issue.severity, "advisory");
    }

    #[test]
    fn detects_real_proper_noun_drift_and_allows_established_given_names() {
        let glossary = vec![
            make_term("虞弦纤", "Yu Xianxian", "character"),
            make_term("九莲宗", "Nine Lotus Sect", "organization"),
        ];
        let src = concat!(
            "<p>虞弦纤来到了大殿。</p>",
            "<p>大家聊了一会儿天气。</p>",
            "<p>大家又聊了一会儿修炼。</p>",
            "<p>虞弦纤微微一笑。</p>",
            "<p>众人准备前往九莲宗。</p>",
        );
        // Yu Xianxian is established in ¶1, later referred to as "Xianxian" in ¶4 (allowed!),
        // while Nine Lotus Sect drifted to "Nine-Petal Order" in ¶5 (must be flagged!).
        let tr = concat!(
            "<p>Yu Xianxian arrived at the main hall.</p>",
            "<p>Everyone chatted about the weather for a while.</p>",
            "<p>Everyone also chatted about cultivation for a while.</p>",
            "<p>Xianxian smiled faintly.</p>",
            "<p>The group prepared to depart for the Nine-Petal Order.</p>",
        );

        let diff = analyze_chapter_diff("ch7", "ch7.html", src, tr, &glossary, &QaScanOptions::default());
        assert!(
            !diff.issues.iter().any(|i| i.token == "虞弦纤"),
            "chapter-established given name 'Xianxian' should pass silently, got: {:?}",
            diff.issues
        );
        let sect_issue = diff
            .issues
            .iter()
            .find(|i| i.token == "九莲宗")
            .expect("drifted sect name must be flagged");
        assert_eq!(sect_issue.severity, "high");
        assert!(sect_issue.reason.contains("never appears"));
    }

    #[test]
    fn apply_paragraph_fix_range_updates_split_rows_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("ch1.html");
        std::fs::write(
            &path,
            "<html><body><h1>Title</h1><p>First half.</p><p>Second half.</p><p>Tail.</p></body></html>",
        )
        .unwrap();
        // Replace paragraphs 2..=3 (the two split paragraphs) with two edited lines
        let updated = apply_paragraph_fix_range(&path, 2, 3, "Edited first.\nEdited second.").unwrap();
        assert!(updated.contains("<h1>Title</h1>"));
        assert!(updated.contains("<p>Edited first.</p>"));
        assert!(updated.contains("<p>Edited second.</p>"));
        assert!(updated.contains("<p>Tail.</p>"));

        // Now merge paragraphs 2..=3 into a single paragraph
        let merged = apply_paragraph_fix_range(&path, 2, 3, "Combined paragraph.").unwrap();
        assert!(merged.contains("<p>Combined paragraph.</p>"));
        assert!(!merged.contains("Edited second."));
        assert!(merged.contains("<p>Tail.</p>"));
    }

    /// Chapter 386 "请假条" of the user report: the model's reasoning sits between `</p>` and `<h2>`.
    const LEAKED_SOURCE: &str =
        "<html><body><h2>请假条</h2><p>请假一天，明天恢复正常更新！！！！</p></body></html>";
    const LEAKED_REASONING: &str = "Wait, em dash rule: no em dash unless genuine interruption. Better use comma. Let me redo: \"Taking one day off, normal updates resume tomorrow!!!!\" Actually I must output only the translated text. Let me give the final version with comma.";

    fn leaked_translation(wrap: (&str, &str)) -> String {
        format!(
            "<html><head><title>t</title></head><body>\n<h2>Leave Note</h2>\n<p>Taking one day off \u{2014} normal updates resume tomorrow!!!!</p>\n{}{}{}\n<h2>Leave Note</h2>\n<p>Taking one day off, normal updates resume tomorrow!!!!</p>\n</body></html>",
            wrap.0, LEAKED_REASONING, wrap.1
        )
    }

    #[test]
    fn html_segments_keep_untagged_text_in_order() {
        let html = leaked_translation(("", ""));
        let segs = html_segments(&html);
        let texts: Vec<(&str, bool)> = segs.iter().map(|s| (s.text.as_str(), s.untagged)).collect();
        assert_eq!(
            texts,
            vec![
                ("Leave Note", false),
                ("Taking one day off \u{2014} normal updates resume tomorrow!!!!", false),
                (LEAKED_REASONING, true),
                ("Leave Note", false),
                ("Taking one day off, normal updates resume tomorrow!!!!", false),
            ]
        );
        assert_eq!(segment_tag_labels(&segs), vec!["h2", "p", "text", "h2(2)", "p(2)"]);
        // the head's <title> is never an entry; an untagged range is exactly the text
        let s = &segs[2];
        assert_eq!(&html[s.inner.0..s.inner.1], LEAKED_REASONING.replace('"', "\""));
        // a <span> directly under <body> is untagged text too; a <div> is a block
        let span = html_segments(&leaked_translation(("<span>", "</span>")));
        assert!(span[2].untagged && span[2].text == LEAKED_REASONING);
        let div = html_segments(&leaked_translation(("<div>", "</div>")));
        assert!(!div[2].untagged && div[2].tag == "div" && div[2].text == LEAKED_REASONING);
    }

    #[test]
    fn review_diff_shows_untagged_text_as_its_own_row() {
        for wrap in [("", ""), ("<span>", "</span>")] {
            let html = leaked_translation(wrap);
            let d = analyze_chapter_diff("386", "386.html", LEAKED_SOURCE, &html, &[], &QaScanOptions::default());
            let rows: Vec<(&str, bool)> =
                d.paragraphs.iter().map(|p| (p.translation.as_str(), p.untagged)).collect();
            let leaked = rows.iter().position(|r| r.0 == LEAKED_REASONING).expect("leaked text row");
            assert!(rows[leaked].1, "{rows:?}");
            // in document order: after the first note, before the second "Leave Note"
            assert!(rows[..leaked].iter().any(|r| r.0.contains('\u{2014}')), "{rows:?}");
            assert!(rows[leaked + 1..].iter().any(|r| r.0.contains("Taking one day off,")), "{rows:?}");
            let p = &d.paragraphs[leaked];
            assert_eq!(p.target_tag_label, "text");
            assert!(p.source.is_empty() && p.source_tag_label.is_empty());
            assert!(p.issues.iter().any(|i| i.category == "untagged_text" && i.label == UNTAGGED_TEXT_LABEL));
            assert_eq!(d.paragraphs[0].target_tag_label, "h2");
            assert_eq!(d.paragraphs[0].source_tag_label, "h2");
        }
    }

    #[test]
    fn review_flags_the_row_holding_the_extra_header() {
        let html = leaked_translation(("", ""));
        let opts = QaScanOptions { checks: Some(checks::QaCheckSettings::default()), ..Default::default() };
        let d = analyze_chapter_review("386", "386.html", LEAKED_SOURCE, &html, &[], &opts);
        // h2 and p pair with their source units; the repeated h2 + p are output-only rows
        let rows: Vec<(&str, &str)> =
            d.paragraphs.iter().map(|p| (p.source_tag_label.as_str(), p.target_tag_label.as_str())).collect();
        assert_eq!(rows, vec![("h2", "h2"), ("p", "p"), ("", "text"), ("", "h2(2)"), ("", "p(2)")]);
        // "2 headers found" sits on the row holding the 2nd header, not on the first row
        let headers = |i: usize| d.paragraphs[i].issues.iter().any(|x| x.label == "multiple_headers_2_found");
        assert!(d.issues.iter().any(|x| x.label == "multiple_headers_2_found"), "{:?}", d.issues);
        assert!(headers(3), "{:?}", d.paragraphs[3].issues);
        assert!(!headers(0) && !headers(1) && !headers(2) && !headers(4));
        // the repeats name the rows they repeat
        let repeat = |i: usize| d.paragraphs[i].issues.iter().find(|x| x.category == "repeated_output").map(|x| x.token.clone());
        assert_eq!((repeat(3), repeat(4)), (Some("\u{b6}1".to_string()), Some("\u{b6}2".to_string())));
        assert_eq!((repeat(0), repeat(1)), (None, None));
        // the review counter of the chapter list: 2 source units -> 5 output units
        assert_eq!((d.source_unit_count, d.target_unit_count), (2, 5));
        assert_eq!(review_source_unit_count(LEAKED_SOURCE), 2);
        assert_eq!(review_target_unit_count(&html), 5);
        // the QA Studio diff keeps its own pairing and the issue on its first row
        let qa = analyze_chapter_diff("386", "386.html", LEAKED_SOURCE, &html, &[], &opts);
        assert!(!qa.issues.iter().any(|x| x.category == "repeated_output"));
        assert!(qa.paragraphs[0].issues.iter().any(|x| x.label == "multiple_headers_2_found"));
    }

    /// The review pairing cases (source, output) used by the tests below and the case dump.
    fn review_cases() -> Vec<(&'static str, String, String)> {
        let body = |s: &str| format!("<html><body>{s}</body></html>");
        vec![
            ("386", LEAKED_SOURCE.to_string(), leaked_translation(("", ""))),
            (
                "repeated header mid-chapter",
                body("<h1>第一章 归来</h1><p>他推开门，屋里一片漆黑，只有窗外的月光洒在地板上。</p><p>她坐在角落里，一言不发，像是在等待什么人回来。</p><p>良久，他才开口问道：你在等谁？</p>"),
                body("<h1>Chapter 1: Return</h1><p>He pushed the door open. The room was pitch dark, only the moonlight from the window spilling across the floor.</p><h1>Chapter 1: Return</h1><p>She sat in the corner without a word, as if waiting for someone to come back.</p><p>After a long while, he finally asked, \u{201c}Who are you waiting for?\u{201d}</p>"),
            ),
            (
                "untagged text at start and end",
                body("<p>他推开门，屋里一片漆黑，只有窗外的月光洒在地板上。</p><p>她坐在角落里，一言不发。</p>"),
                body("Sure, here is the translation of the chapter:\n<p>He pushed the door open. The room was pitch dark, only the moonlight from the window spilling across the floor.</p><p>She sat in the corner without a word.</p>\nI hope this helps! Let me know if you need anything else."),
            ),
            (
                "hidden text in containers",
                body("<p>他推开门，屋里一片漆黑。</p><p>她坐在角落里，一言不发。</p><p>良久，他才开口。</p>"),
                body("<div class=\"chapter\"><p>He pushed the door open. The room was pitch dark.</p>Note: I kept the names unchanged.<p>She sat in the corner without a word.</p></div><p>After a long while, he spoke.<p>(Translator: this line was unclear.)</p><table><tr><td>Hidden cell text here</td></tr></table>"),
            ),
            (
                "extra paragraph",
                body("<p>他推开门，屋里一片漆黑，只有窗外的月光洒在地板上。</p><p>她坐在角落里，一言不发，像是在等待什么人回来。</p><p>良久，他才开口问道：你在等谁？</p>"),
                body("<p>He pushed the door open. The room was pitch dark, only the moonlight from the window spilling across the floor.</p><p>She sat in the corner without a word, as if waiting for someone to come back.</p><p>(Translator's note: the original uses a pun on the word for moon here.)</p><p>After a long while, he finally asked, \u{201c}Who are you waiting for?\u{201d}</p>"),
            ),
            (
                "missing paragraph",
                body("<p>他推开门，屋里一片漆黑，只有窗外的月光洒在地板上。</p><p>她坐在角落里，一言不发，像是在等待什么人回来。</p><p>窗外的风吹得树叶沙沙作响，远处传来几声犬吠，街灯一盏接一盏地熄灭，整座城市仿佛都沉入了梦乡，只剩下这间屋子里的两个人还醒着。</p><p>良久，他才开口问道：“你在等谁？”</p>"),
                body("<p>He pushed the door open. The room was pitch dark, only the moonlight from the window spilling across the floor.</p><p>She sat in the corner without a word, as if waiting for someone to come back.</p><p>After a long while, he finally asked, \u{201c}Who are you waiting for?\u{201d}</p>"),
            ),
            (
                "author refrain",
                body("<p>他推开门，屋里一片漆黑，只有窗外的月光洒在地板上。</p><p>月亮啊月亮，请照亮我回家的路，照亮我回家的路。</p><p>她坐在角落里，一言不发，像是在等待什么人回来。</p><p>月亮啊月亮，请照亮我回家的路，照亮我回家的路。</p><p>良久，他才开口问道：“你在等谁？”</p>"),
                body("<p>He pushed the door open. The room was pitch dark, only the moonlight from the window spilling across the floor.</p><p>Oh moon, dear moon, light my way home, light my way home.</p><p>She sat in the corner without a word, as if waiting for someone to come back.</p><p>Oh moon, dear moon, light my way home, light my way home.</p><p>After a long while, he finally asked, \u{201c}Who are you waiting for?\u{201d}</p>"),
            ),
            (
                "split paragraph",
                body("<p>他推开门，屋里一片漆黑，只有窗外的月光洒在地板上。她坐在角落里，一言不发，像是在等待什么人回来。良久，他才开口问道：你在等谁？</p><p>她没有回答。</p>"),
                body("<p>He pushed the door open. The room was pitch dark, only the moonlight from the window spilling across the floor.</p><p>She sat in the corner without a word, as if waiting for someone to come back. After a long while, he finally asked, \u{201c}Who are you waiting for?\u{201d}</p><p>She did not answer.</p>"),
            ),
        ]
    }

    fn review_rows(src: &str, tr: &str) -> Vec<String> {
        let opts = QaScanOptions { checks: Some(checks::QaCheckSettings::default()), ..Default::default() };
        analyze_chapter_review("c", "c.html", src, tr, &[], &opts)
            .paragraphs
            .iter()
            .map(|p| {
                let mut issues: Vec<String> = p
                    .issues
                    .iter()
                    .filter(|i| matches!(i.category.as_str(), "headers" | "untagged_text" | "repeated_output"))
                    .map(|i| if i.token.is_empty() { i.label.clone() } else { format!("{} {}", i.label, i.token) })
                    .collect();
                issues.dedup();
                let tr: String = p.translation.chars().take(28).collect();
                format!(
                    "{} -> {} [{}] {}{}",
                    if p.source_tag_label.is_empty() { "-" } else { &p.source_tag_label },
                    if p.target_tag_label.is_empty() { "-" } else { &p.target_tag_label },
                    if p.tr_index == 0 { "-".to_string() } else if p.tr_end > p.tr_index { format!("{}-{}", p.tr_index, p.tr_end) } else { p.tr_index.to_string() },
                    tr.replace('\n', " / "),
                    if issues.is_empty() { String::new() } else { format!("  <{}>", issues.join("; ")) },
                )
            })
            .collect()
    }

    /// `cargo test -p glossarion-qa dump_review_cases -- --ignored --nocapture` prints the rows.
    #[test]
    #[ignore]
    fn dump_review_cases() {
        for (name, src, tr) in review_cases() {
            println!("== {name}");
            for r in review_rows(&src, &tr) {
                println!("   {r}");
            }
        }
    }

    #[test]
    fn review_pairing_cases() {
        let expected: Vec<(&str, Vec<&str>)> = vec![
            ("386", vec![
                "h2 -> h2 [1] Leave Note",
                "p -> p [2] Taking one day off \u{2014} normal ",
                "- -> text [3] Wait, em dash rule: no em da  <untagged text>",
                "- -> h2(2) [4] Leave Note  <repeated output \u{b6}1; multiple_headers_2_found>",
                "- -> p(2) [5] Taking one day off, normal u  <repeated output \u{b6}2>",
            ]),
            ("repeated header mid-chapter", vec![
                "h1 -> h1 [1] Chapter 1: Return",
                "p -> p [2] He pushed the door open. The",
                "- -> h1(2) [3] Chapter 1: Return  <repeated output \u{b6}1; multiple_headers_2_found>",
                "p(2) -> p(2) [4] She sat in the corner withou",
                "p(3) -> p(3) [5] After a long while, he final",
            ]),
            ("untagged text at start and end", vec![
                "- -> text [1] Sure, here is the translatio  <untagged text>",
                "p -> p [2] He pushed the door open. The",
                "p(2) -> p(2) [3] She sat in the corner withou",
                "- -> text(2) [4] I hope this helps! Let me kn  <untagged text>",
            ]),
            ("hidden text in containers", vec![
                "p -> p [1] He pushed the door open. The",
                "- -> text [2] Note: I kept the names uncha  <untagged text>",
                "p(2) -> p(2) [3] She sat in the corner withou",
                "p(3) -> p(3) [4] After a long while, he spoke",
                "- -> p(4) [5] (Translator: this line was u",
                "- -> text(2) [6] Hidden cell text here  <untagged text>",
            ]),
            // the review pairs by position, as PySide6: a surplus unit is a one-sided row at the end
            ("extra paragraph", vec![
                "p -> p [1] He pushed the door open. The",
                "p(2) -> p(2) [2] She sat in the corner withou",
                "p(3) -> p(3) [3] (Translator's note: the orig",
                "- -> p(4) [4] After a long while, he final",
            ]),
            ("missing paragraph", vec![
                "p -> p [1] He pushed the door open. The",
                "p(2) -> p(2) [2] She sat in the corner withou",
                "p(3) -> p(3) [3] After a long while, he final",
                "p(4) -> - [-] ",
            ]),
            ("author refrain", vec![
                "p -> p [1] He pushed the door open. The",
                "p(2) -> p(2) [2] Oh moon, dear moon, light my",
                "p(3) -> p(3) [3] She sat in the corner withou",
                "p(4) -> p(4) [4] Oh moon, dear moon, light my",
                "p(5) -> p(5) [5] After a long while, he final",
            ]),
            ("split paragraph", vec![
                "p -> p [1] He pushed the door open. The",
                "p(2) -> p(2) [2] She sat in the corner withou",
                "- -> p(3) [3] She did not answer.",
            ]),
        ];
        let cases = review_cases();
        assert_eq!(cases.len(), expected.len());
        for ((name, src, tr), (want_name, want)) in cases.iter().zip(&expected) {
            assert_eq!(name, want_name);
            assert_eq!(review_rows(src, tr), *want, "case {name}");
        }
    }

    /// The shared pairing fixture (tests/fixtures/review_pairing_cases.json): the same chapters give
    /// the same (source, output) rows here as in PySide6's review (tests/test_sdlxliff_review_core.py
    /// checks the Python side against the same file).
    #[test]
    fn review_rows_pair_like_pyside6_on_the_shared_fixture() {
        let raw = include_str!("../../../../../tests/fixtures/review_pairing_cases.json");
        let cases: Vec<serde_json::Value> = serde_json::from_str(raw).unwrap();
        assert!(cases.len() >= 10);
        let clean = |v: &serde_json::Value| -> Option<String> {
            v.as_str().map(|s| s.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|s| !s.is_empty())
        };
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let want: Vec<(Option<String>, Option<String>)> = case["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| (clean(&r[0]), clean(&r[1])))
                .collect();
            let opts = QaScanOptions { checks: Some(checks::QaCheckSettings::default()), ..Default::default() };
            let d = analyze_chapter_review(
                "c",
                "c.html",
                case["source"].as_str().unwrap(),
                case["output"].as_str().unwrap(),
                &[],
                &opts,
            );
            let got: Vec<(Option<String>, Option<String>)> = d
                .paragraphs
                .iter()
                .map(|p| {
                    let c = |s: &str| Some(s.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|s| !s.is_empty());
                    (c(&p.source), c(&p.translation))
                })
                .collect();
            assert_eq!(got, want, "case {name}");
        }
    }

    #[test]
    fn a_refrain_only_the_output_repeats_is_flagged() {
        let (_, src, tr) = review_cases().into_iter().find(|c| c.0 == "author refrain").unwrap();
        // the source says the line once and something else the second time
        let src = src.replacen(
            "<p>月亮啊月亮，请照亮我回家的路，照亮我回家的路。</p><p>良久",
            "<p>远处传来几声犬吠，打破了夜的宁静，也打断了他的思绪。</p><p>良久",
            1,
        );
        let rows = review_rows(&src, &tr);
        assert!(rows.iter().any(|r| r.contains("repeated output \u{b6}2")), "{rows:#?}");
        // with the source repeating it too, the same output is the author's refrain
        let (_, src, tr) = review_cases().into_iter().find(|c| c.0 == "author refrain").unwrap();
        assert!(!review_rows(&src, &tr).iter().any(|r| r.contains("repeated output")));
    }

    #[test]
    fn html_segments_never_hide_text_inside_another_entry() {
        let texts = |html: &str| -> Vec<(String, String)> {
            html_segments(html).into_iter().map(|s| (if s.untagged { "text".into() } else { s.tag }, s.text)).collect()
        };
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        // a <div> around <p>s: the blocks are the <p>s, the div's own text is untagged
        assert_eq!(
            texts("<div><p>A</p>loose<p>B</p>tail</div>"),
            vec![pair("p", "A"), pair("text", "loose"), pair("p", "B"), pair("text", "tail")]
        );
        assert_eq!(texts("<div>lead<p>A</p></div>"), vec![pair("text", "lead"), pair("p", "A")]);
        // an unclosed <p> ends where the next block starts
        assert_eq!(texts("<p>A<p>B</p>"), vec![pair("p", "A"), pair("p", "B")]);
        assert_eq!(texts("<h2>T<p>B</p>"), vec![pair("h2", "T"), pair("p", "B")]);
        assert_eq!(texts("<ul><li>a<li>b</ul>"), vec![pair("li", "a"), pair("li", "b")]);
        // text after the last block, in table cells and in <section>
        assert_eq!(
            texts("<p>A</p><table><tr><td>c1</td><td>c2</td></tr></table><section>s</section>end"),
            vec![pair("p", "A"), pair("text", "c1"), pair("text", "c2"), pair("text", "s"), pair("text", "end")]
        );
        // a plain <div> is still one block; a stray end tag hides nothing
        assert_eq!(texts("<div>x</div></p>y"), vec![pair("div", "x"), pair("text", "y")]);
        // block ranges still cover exactly their inner HTML
        let html = "<div><p>A <b>b</b></p></div>";
        let s = &html_segments(html)[0];
        assert_eq!(&html[s.inner.0..s.inner.1], "A <b>b</b>");
        assert_eq!(&html[s.outer.0..s.outer.1], "<p>A <b>b</b></p>");
    }

    #[test]
    fn editing_an_untagged_row_writes_it_back_in_place() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("386.html");
        let html = leaked_translation(("", ""));
        std::fs::write(&path, &html).unwrap();
        let d = analyze_chapter_diff("386", "", LEAKED_SOURCE, &html, &[], &QaScanOptions::default());
        let row = d.paragraphs.iter().find(|p| p.untagged).unwrap();
        // the untagged run is segment 3; edit it: replaced where it is, no wrapper added
        assert_eq!((row.tr_index, row.tr_end), (3, 3));
        let updated = apply_paragraph_fix_range(&path, row.tr_index, row.tr_end, "Fixed & short").unwrap();
        assert!(updated.contains("resume tomorrow!!!!</p>\nFixed &amp; short\n<h2>Leave Note</h2>"), "{updated}");
        assert!(!updated.contains("Wait, em dash"));
        // the block rows after it still edit their own blocks
        let d = analyze_chapter_diff("386", "", LEAKED_SOURCE, &updated, &[], &QaScanOptions::default());
        let last = d.paragraphs.iter().rfind(|p| p.translation.contains("Taking one day off,")).unwrap();
        let updated = apply_paragraph_fix_range(&path, last.tr_index, last.tr_end, "Leave Note\nDone.").unwrap();
        assert!(updated.contains("<p>Done.</p>") && updated.contains("Fixed &amp; short"), "{updated}");
        // emptying the untagged row removes the leaked text
        let d = analyze_chapter_diff("386", "", LEAKED_SOURCE, &updated, &[], &QaScanOptions::default());
        let row = d.paragraphs.iter().find(|p| p.untagged).unwrap();
        let updated = apply_paragraph_fix_range(&path, row.tr_index, row.tr_end, "").unwrap();
        assert!(!updated.contains("Fixed"));
        let d = analyze_chapter_diff("386", "", LEAKED_SOURCE, &updated, &[], &QaScanOptions::default());
        assert!(!d.paragraphs.iter().any(|p| p.untagged));
    }

    #[test]
    fn dp_aligner_avoids_spurious_split_then_merge_jig_on_short_sentences() {
        // Reproduces Chapter 3 ¶93–¶98 where short 1-sentence paragraphs are actually 1:1
        let src = concat!(
            "<p>只留下一座摇摇欲坠的庙观，还有那倾倒在地的神像以及被弹飞撞倒在偏殿石墙上蜷缩在墙角一动不动的那道黑影。</p>",
            "<p>日起月落，朝阳暮雨。</p>",
            "<p>也不知道过了多久。</p>",
            "<p>雨又淅淅沥沥地开始下了起来。</p>",
            "<p>一行人出现在了山径上，几点火把影影绰绰，朝着小庙而来。</p>",
            "<p>那蜷缩在墙角的黑影似乎也被山径上踢踏作响的马蹄声惊醒过来，终于动了一动。</p>",
        );
        let tr = concat!(
            "<p>Only a tottering temple remained, along with the fallen statue and the black shadow that had been flung against the stone wall of the side hall and now lay curled motionlessly in the corner.</p>",
            "<p>The sun rose and the moon fell; mornings passed into evenings.</p>",
            "<p>No one knew how much time had passed.</p>",
            "<p>Rain began to fall again, soft and drizzling.</p>",
            "<p>A group of people appeared on the mountain path. Several torch flames flickered in the distance as they made their way toward the small temple.</p>",
            "<p>The black shadow curled at the foot of the wall seemed to be awakened by the clattering sound of horse hooves on the mountain path. At last, it moved.</p>",
        );
        let diff = analyze_chapter_diff("ch3", "ch3.html", src, tr, &[], &QaScanOptions::default());
        assert_eq!(diff.paragraphs.len(), 6, "1:1 chapter must stay 1:1 without a 1:2+2:1 jig");
        for (idx, p) in diff.paragraphs.iter().enumerate() {
            assert_eq!(p.source_label, (idx + 1).to_string());
            assert_eq!(p.tr_index, idx + 1);
            assert_eq!(p.tr_end, idx + 1);
        }
    }

    #[test]
    fn classifies_cover_image_only_and_empty_pages_ignoring_head_title_and_style() {
        let svg_cover = r#"<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <head><title>Cover</title><style>body { margin: 0; padding: 0; }</style></head>
  <body><div><svg xmlns="http://www.w3.org/2000/svg"><image xlink:href="../Images/cover.jpg"/></svg></div></body>
</html>"#;
        assert_eq!(classify_non_text_html(svg_cover), Some("image_only"));
        assert!(split_paragraphs(svg_cover).is_empty());

        let img_with_placeholder = r#"<html><head><title>cover</title></head><body><p>Cover</p><img src="../Images/cover.png"/></body></html>"#;
        assert_eq!(classify_non_text_html(img_with_placeholder), Some("image_only"));

        let blank_spacer = r#"<html><head><title>Spacer</title></head><body><p>&nbsp;  </p><!-- comment --></body></html>"#;
        assert_eq!(classify_non_text_html(blank_spacer), Some("empty"));

        let real_chapter = r#"<html><head><title>Chapter 1</title></head><body><img src="art.jpg"/><p>陈淮生踏入山门。</p></body></html>"#;
        assert_eq!(classify_non_text_html(real_chapter), None);
        assert_eq!(split_paragraphs(real_chapter), vec!["陈淮生踏入山门。"]);
    }
}

#[cfg(test)]
mod mode_tests {
    use super::*;

    fn chapter(id: &str, body: &str) -> ChapterScanInput {
        ChapterScanInput {
            id: id.into(),
            title: format!("Chapter {id}"),
            output_file: format!("{id}.html"),
            source_html: String::new(),
            translated_html: format!("<p>{body}</p>"),
        }
    }

    #[test]
    fn mode_ids_from_the_ui_map_to_modes() {
        assert_eq!(QaScanMode::from_str_loose("ai-hunter"), QaScanMode::AiHunter);
        assert_eq!(QaScanMode::from_str_loose("custom"), QaScanMode::Custom);
        assert_eq!(QaScanMode::from_str_loose("deep"), QaScanMode::Full);
        assert_eq!(QaScanMode::from_str_loose("quick-scan"), QaScanMode::Quick);
    }

    #[test]
    fn ai_hunter_and_custom_modes_flag_repeated_chapters() {
        let body: String = (0..400).map(|i| format!("alpha{i} ")).collect();
        let other: String = (0..400).map(|i| format!("zulu{} ", i * 7)).collect();
        let inputs = vec![chapter("1", &body), chapter("2", &body), chapter("3", &other)];
        for mode in [QaScanMode::AiHunter, QaScanMode::Custom] {
            let mut opts = QaScanOptions { mode, ..Default::default() };
            opts.custom.min_duplicate_word_count = 100;
            let report = scan_chapters(&inputs, &[], &opts);
            assert!(report.chapters[1].issue_classes.iter().any(|c| c == "duplicate"), "{mode:?}");
            assert!(!report.chapters[2].issue_classes.iter().any(|c| c == "duplicate"), "{mode:?}");
        }
    }

    #[test]
    fn thinking_preamble_check_flags_leaked_reasoning_at_the_start() {
        let leaked = "The user wants me to translate this. Let me translate it. Hello.";
        let clean = "Hello there. Let me translate this later, she said.";
        let inputs = vec![chapter("1", leaked), chapter("2", clean)];
        let off = scan_chapters(&inputs, &[], &QaScanOptions::default());
        assert!(!off.chapters[0].issue_classes.iter().any(|c| c == "ai_thinking_preamble"));
        let opts = QaScanOptions {
            thinking_preamble: Some(ThinkingPreambleCheck {
                patterns: DEFAULT_THINKING_PREAMBLE_PATTERNS.iter().map(|s| s.to_string()).collect(),
                are_regex: false,
                sample_size: 20,
            }),
            ..Default::default()
        };
        let report = scan_chapters(&inputs, &[], &opts);
        assert!(report.chapters[0]
            .issues
            .iter()
            .any(|i| i == "ai_thinking_preamble: 'The user wants me to'"));
        // Only the first sample_size characters are searched.
        assert!(!report.chapters[1].issue_classes.iter().any(|c| c == "ai_thinking_preamble"));
        let regex = ThinkingPreambleCheck {
            patterns: vec![r"^the user wants (me|a)\b".into(), "(".into()],
            are_regex: true,
            sample_size: 500,
        };
        assert_eq!(regex.hits("The user wants me to"), vec!["The user wants me".to_string()]);
    }

    #[test]
    fn quick_sample_size_zero_disables_the_duplicate_check() {
        let body: String = (0..400).map(|i| format!("alpha{i} ")).collect();
        let inputs = vec![chapter("1", &body), chapter("2", &body)];
        let on = QaScanOptions { min_duplicate_words: 100, quick_sample_size: -1, ..Default::default() };
        let off = QaScanOptions { quick_sample_size: 0, ..on.clone() };
        let r_on = scan_chapters(&inputs, &[], &on);
        let r_off = scan_chapters(&inputs, &[], &off);
        assert!(r_on.chapters[1].issue_classes.iter().any(|c| c == "duplicate"));
        assert!(!r_off.chapters[1].issue_classes.iter().any(|c| c == "duplicate"));
    }

    #[test]
    fn scanner_settings_switch_the_toggled_checks_in_a_scan() {
        let html = "<html><body><p>Sure, here is the translation:</p><h1>One</h1><p>He walked home.</p></body></html>";
        let input = ChapterScanInput {
            id: "1".into(),
            title: "Chapter 1".into(),
            output_file: "1.html".into(),
            source_html: "<html><body><h1>One</h1><p>x</p></body></html>".into(),
            translated_html: html.into(),
        };
        // Python default: AI artifact check off, so the paragraph check is off too.
        let defaults = QaScanOptions { checks: Some(checks::QaCheckSettings::default()), ..Default::default() };
        let r = scan_chapters(std::slice::from_ref(&input), &[], &defaults);
        assert!(!r.chapters[0].issue_classes.iter().any(|c| c == "ai_artifact"), "{:?}", r.chapters[0].issues);
        let mut on = checks::QaCheckSettings::default();
        on.check_ai_artifacts = true;
        let r = scan_chapters(
            std::slice::from_ref(&input),
            &[],
            &QaScanOptions { checks: Some(on), ..Default::default() },
        );
        assert!(r.chapters[0].issues.iter().any(|i| i.contains("ai_artifact_leading_line")), "{:?}", r.chapters[0].issues);
        // Internal callers without scanner settings keep the paragraph check.
        let legacy = analyze_chapter_diff("1", "1.html", &input.source_html, html, &[], &QaScanOptions::default());
        assert!(legacy.issues.iter().any(|i| i.category == "ai_artifact"));
        // Header lost in the translation while the source had one: missing_header_tags.
        let no_header = "<html><body><p>He walked home with a long sentence here.</p></body></html>";
        let d = analyze_chapter_diff("1", "1.html", &input.source_html, no_header, &[], &defaults);
        assert!(d.issues.iter().any(|i| i.label == "missing_header_tags"), "{:?}", d.issues);
        let mut off = checks::QaCheckSettings::default();
        off.check_missing_header_tags = false;
        let d = analyze_chapter_diff(
            "1",
            "1.html",
            &input.source_html,
            no_header,
            &[],
            &QaScanOptions { checks: Some(off), ..Default::default() },
        );
        assert!(!d.issues.iter().any(|i| i.label == "missing_header_tags"));
    }
}
