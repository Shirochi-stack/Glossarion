//! Per-chapter rules of Glossarion's translation run (`src/TransateKRtoEN.py`, `src/Chapter_Extractor.py`)
//! that Settings switch on or tune:
//!
//! - special files skipped unless "Translate Special Files" (`translate_special_files`,
//!   `special_file_keywords`, `special_file_exact`; `should_skip_configured_special_file_for_translation`);
//! - Section/Chapter file pairs merged unless "Disable Section Merging" (`disable_chapter_merging`;
//!   `Chapter_Extractor._extract_chapters_universal` merge candidates);
//! - Emergency Glossary Compliance (`emergency_glossary_compliance*`; `_prepare_emergency_glossary_compliance`);
//! - the silent-truncation char-ratio check (`char_ratio_truncation_*`, `char_ratio_min_output_chars`);
//! - Emergency Paragraph Restoration (`emergency_paragraph_restore`;
//!   `ContentProcessor.emergency_restore_paragraphs`);
//! - the QA failure-marker check of an answer (`disable_qa_marker_checks`, `qa_marker_length_limit`;
//!   `is_qa_failed_response` / `get_failure_reason`).
use crate::tsettings::Settings;
use glossarion_core::config::ConfigStore;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------------------------
// Special files
// ---------------------------------------------------------------------------------------------

/// Glossarion's lists when "Substring keywords" / "Exact-match keywords" are left blank.
const DEFAULT_SPECIAL_KEYWORDS: &[&str] = &[
    "cover", "title", "toc", "copyright", "preface", "nav", "message", "notice", "colophon", "dedication",
    "epigraph", "foreword", "acknowledgment", "author", "appendix", "bibliography",
];
const DEFAULT_SPECIAL_EXACT: &[&str] = &["cover", "index", "glossary", "glossary_extension", "glossary_unified"];

fn parse_tokens(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(|t| t.trim().to_lowercase())
        .filter(|t| !t.is_empty())
        .collect()
}

/// `_special_file_stem`: the lowercase file name without `response_` and HTML/XML/TXT extensions.
pub fn special_file_stem(filename: &str) -> String {
    let norm = filename.replace('\\', "/");
    let mut base = norm.rsplit('/').next().unwrap_or("").to_lowercase();
    if let Some(rest) = base.strip_prefix("response_") {
        base = rest.to_string();
    }
    loop {
        let Some(dot) = base.rfind('.') else { break };
        if dot == 0 {
            break;
        }
        let ext = &base[dot..];
        if matches!(ext, ".html" | ".xhtml" | ".htm" | ".xml" | ".txt") {
            base.truncate(dot);
        } else {
            break;
        }
    }
    base
}

fn stem_has_digit(filename: &str) -> bool {
    let norm = filename.replace('\\', "/");
    let base = norm.rsplit('/').next().unwrap_or("");
    let stem = match base.rfind('.') {
        Some(dot) if dot > 0 => &base[..dot],
        _ => base,
    };
    stem.chars().any(|c| c.is_ascii_digit())
}

/// Which chapter files a translation run leaves out as special files.
#[derive(Debug, Clone)]
pub struct SpecialFileRule {
    pub translate_special: bool,
    pub translate_all_numbered: bool,
    pub keywords: Vec<String>,
    pub exact: Vec<String>,
}

impl SpecialFileRule {
    pub fn load(cfg: &ConfigStore) -> Self {
        let s = Settings::new(cfg);
        let kw = s.string("special_file_keywords", "");
        let ex = s.string("special_file_exact", "");
        Self {
            translate_special: s.boolean("translate_special_files", false),
            // PySide6's default is on (pyside6_defaults.json)
            translate_all_numbered: s.boolean("translate_all_numbered_html", true),
            keywords: if kw.is_empty() {
                DEFAULT_SPECIAL_KEYWORDS.iter().map(|s| s.to_string()).collect()
            } else {
                parse_tokens(&kw)
            },
            exact: if ex.is_empty() {
                DEFAULT_SPECIAL_EXACT.iter().map(|s| s.to_string()).collect()
            } else {
                parse_tokens(&ex)
            },
        }
    }

    /// `is_configured_special_filename`.
    pub fn is_special(&self, filename: &str) -> bool {
        let stem = special_file_stem(filename);
        if stem.is_empty() {
            return false;
        }
        self.exact.iter().any(|e| *e == stem) || self.keywords.iter().any(|k| stem.contains(k.as_str()))
    }

    /// `should_skip_configured_special_file_for_translation`.
    pub fn skip_for_translation(&self, filename: &str) -> bool {
        if self.translate_special || !self.is_special(filename) {
            return false;
        }
        !(self.translate_all_numbered && stem_has_digit(filename))
    }
}

/// `epub_special_files.special_file_flags`: which documents (reading order) `is_special` marks, with
/// "Never Consider in Between Files as Special" (`protect_interior`): every document from the first to the
/// last non-special one is ordinary, and a numbered file after that last one is too. Leading files keep
/// their classification.
pub fn special_file_flags(filenames: &[String], is_special: impl Fn(&str) -> bool, protect_interior: bool) -> Vec<bool> {
    let mut flags: Vec<bool> = filenames.iter().map(|f| is_special(f)).collect();
    if protect_interior {
        if let Some(first) = flags.iter().position(|f| !f) {
            let last = (first..flags.len()).rev().find(|&i| !flags[i]).unwrap_or(first);
            for flag in flags.iter_mut().take(last + 1).skip(first) {
                *flag = false;
            }
            for index in last + 1..flags.len() {
                let base = filenames[index].replace('\\', "/");
                let base = base.rsplit('/').next().unwrap_or("");
                let stem = match base.rfind('.') {
                    Some(dot) if dot > 0 => &base[..dot],
                    _ => base,
                };
                if stem.chars().any(|c| c.is_ascii_digit()) {
                    flags[index] = false;
                }
            }
        }
    }
    flags
}

/// The glossary extractor's lists when "Substring keywords" / "Exact-match keywords" are blank
/// (`epub_special_files.GLOSSARY_DEFAULT_SPECIAL_FILE_*`).
const GLOSSARY_DEFAULT_SPECIAL_KEYWORDS: &[&str] = &[
    "title", "toc", "copyright", "preface", "nav", "message", "notice", "colophon", "dedication", "epigraph",
    "foreword", "acknowledgment", "author", "appendix", "bibliography",
];
const GLOSSARY_DEFAULT_SPECIAL_EXACT: &[&str] = &["index", "glossary", "glossary_extension", "glossary_unified"];

/// The documents of an EPUB that glossary extraction leaves out as special files
/// (`glossary_special_file_settings` + `glossary_special_file_flags`): none with "Translate Special
/// Files"; otherwise the configured exact names and keywords (a numbered variant only when the keyword
/// is still in the name without its trailing number), with "Never Consider in Between Files as Special"
/// (`never_consider_in_between_files_as_special`) protecting the documents between the first and last
/// ordinary ones.
pub fn glossary_special_file_flags(cfg: &ConfigStore, filenames: &[String]) -> Vec<bool> {
    let s = Settings::new(cfg);
    if s.boolean("translate_special_files", false) {
        return vec![false; filenames.len()];
    }
    let protect_interior = s.boolean("never_consider_in_between_files_as_special", true);
    let kw = s.string("special_file_keywords", "");
    let ex = s.string("special_file_exact", "");
    let keywords: Vec<String> = if kw.is_empty() {
        GLOSSARY_DEFAULT_SPECIAL_KEYWORDS.iter().map(|s| s.to_string()).collect()
    } else {
        parse_tokens(&kw)
    };
    let exact: Vec<String> = if ex.is_empty() {
        GLOSSARY_DEFAULT_SPECIAL_EXACT.iter().map(|s| s.to_string()).collect()
    } else {
        parse_tokens(&ex)
    };
    static TRAILING_DIGITS: OnceLock<Regex> = OnceLock::new();
    let trailing = TRAILING_DIGITS.get_or_init(|| Regex::new(r"\d+$").unwrap());
    let is_special = |filename: &str| -> bool {
        let base = filename.replace('\\', "/");
        let base = base.rsplit('/').next().unwrap_or("");
        let name = match base.rfind('.') {
            Some(dot) if dot > 0 => &base[..dot],
            _ => base,
        }
        .to_lowercase();
        if name.is_empty() {
            return false;
        }
        if exact.iter().any(|e| *e == name) {
            return true;
        }
        if !keywords.iter().any(|k| name.contains(k.as_str())) {
            return false;
        }
        let stripped = trailing.replace(&name, "");
        let stripped = stripped.trim_end_matches(['_', '-', ' ']);
        !name.chars().any(|c| c.is_ascii_digit()) || keywords.iter().any(|k| stripped.contains(k.as_str()))
    };
    special_file_flags(filenames, is_special, protect_interior)
}

// ---------------------------------------------------------------------------------------------
// Section / Chapter merging
// ---------------------------------------------------------------------------------------------

fn base_number(filename: &str) -> Option<String> {
    static NO_RE: OnceLock<Regex> = OnceLock::new();
    static NUM_RE: OnceLock<Regex> = OnceLock::new();
    let no_re = NO_RE.get_or_init(|| Regex::new(r"^(No\d+)").unwrap());
    let num_re = NUM_RE.get_or_init(|| Regex::new(r"^(\d+)").unwrap());
    no_re
        .captures(filename)
        .or_else(|| num_re.captures(filename))
        .map(|c| c[1].to_string())
}

/// Section/Chapter file pairs Glossarion merges (`Chapter_Extractor`, merging on): files whose names
/// start with the same number (`No00014…` or `0014…`), exactly two of them, one named `section` and
/// the other `chapter`. Returns chapter file -> section file, keyed by the names given.
pub fn section_merge_candidates(filenames: &[String]) -> HashMap<String, String> {
    let mut sorted: Vec<&String> = filenames.iter().collect();
    sorted.sort();
    let mut groups: std::collections::BTreeMap<String, Vec<&String>> = std::collections::BTreeMap::new();
    for f in sorted {
        let norm = f.replace('\\', "/");
        let base = norm.rsplit('/').next().unwrap_or("").to_string();
        if let Some(num) = base_number(&base) {
            groups.entry(num).or_default().push(f);
        }
    }
    let mut out = HashMap::new();
    for (_, files) in groups {
        if files.len() != 2 {
            continue;
        }
        let mut section = None;
        let mut chapter = None;
        for f in files {
            let lower = f.replace('\\', "/").rsplit('/').next().unwrap_or("").to_lowercase();
            if lower.contains("section") && !lower.contains("chapter") {
                section = Some(f.clone());
            } else if lower.contains("chapter") && !lower.contains("section") {
                chapter = Some(f.clone());
            }
        }
        if let (Some(s), Some(c)) = (section, chapter) {
            out.insert(c, s);
        }
    }
    out
}

fn body_inner(html: &str) -> String {
    static BODY_RE: OnceLock<Regex> = OnceLock::new();
    let re = BODY_RE.get_or_init(|| Regex::new(r"(?is)<body\b[^>]*>(.*)</body\s*>").unwrap());
    match re.captures(html) {
        Some(c) => c[1].to_string(),
        None => html.to_string(),
    }
}

fn tag_re() -> &'static Regex {
    static TAG_RE: OnceLock<Regex> = OnceLock::new();
    TAG_RE.get_or_init(|| Regex::new(r"(?s)<[^>]*>").unwrap())
}

fn decode_entities(text: &str) -> String {
    text.replace("&nbsp;", "\u{a0}")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// The text of an HTML fragment, tags removed (BeautifulSoup's `get_text()`).
fn strip_tags(html: &str) -> String {
    decode_entities(&tag_re().replace_all(html, ""))
}

/// The chapter HTML with a small section file merged in front: the section's body, `<hr/>`, the
/// chapter's body. A section with 200 or more characters of text is not merged (it is still left out
/// of the run, as in Glossarion).
pub fn merge_section_into_chapter(section_html: &str, chapter_html: &str) -> Option<String> {
    // BeautifulSoup's `get_text(strip=True)`: every text piece stripped, then joined
    let section_chars: usize = tag_re()
        .split(section_html)
        .map(|t| decode_entities(t).trim().chars().count())
        .sum();
    if section_chars >= 200 {
        return None;
    }
    Some(format!("{}\n<hr/>\n{}", body_inner(section_html), body_inner(chapter_html)))
}

// ---------------------------------------------------------------------------------------------
// Table of contents
// ---------------------------------------------------------------------------------------------

/// The label of a chapter in the compiled EPUB's table of contents (`epub_converter`):
/// - "Use & Translate TOC" off: the translated chapter's own heading (the generated TOC);
/// - TOC on, "Translate TOC" off: the book's own TOC label, untranslated;
/// - both on: the translated label.
pub fn toc_entry_title(use_toc: bool, translate_toc: bool, translated_label: &str, source_label: &str, chapter_html: &str) -> String {
    if !use_toc {
        return glossarion_core::epub::extract_html_heading(chapter_html)
            .filter(|h| !h.trim().is_empty())
            .unwrap_or_else(|| translated_label.to_string());
    }
    if !translate_toc && !source_label.trim().is_empty() {
        return source_label.to_string();
    }
    translated_label.to_string()
}

// ---------------------------------------------------------------------------------------------
// Emergency Glossary Compliance
// ---------------------------------------------------------------------------------------------

/// The literal source-name replacements Emergency Glossary Compliance applies to a chunk before it is
/// sent (longest raw name first).
#[derive(Debug, Clone, PartialEq)]
pub struct GlossaryCompliance {
    pub mode: String,
    pub replacements: Vec<(String, String)>,
}

impl GlossaryCompliance {
    /// `_prepare_emergency_glossary_compliance`. `entries` are (type, raw name, translated name) in
    /// glossary order. `None` when the setting is off, the run has no glossary, or nothing matches.
    pub fn prepare(cfg: &ConfigStore, no_glossary: bool, entries: &[(String, String, String)]) -> Option<Self> {
        let s = Settings::new(cfg);
        if !s.boolean("emergency_glossary_compliance", false) || no_glossary {
            return None;
        }
        let mode = s.string("emergency_glossary_compliance_mode", "characters").to_lowercase();
        let min_chars = s.int("emergency_glossary_compliance_min_chars", 3).clamp(0, 10) as usize;
        let custom_types: Vec<String> = if mode == "custom" {
            match s.value("emergency_glossary_compliance_custom_types") {
                Some(serde_json::Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
                Some(serde_json::Value::String(t)) => serde_json::from_str::<Vec<String>>(&t).unwrap_or_default(),
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        Self::from_entries(&mode, min_chars, &custom_types, entries)
    }

    pub fn from_entries(
        mode: &str,
        min_chars: usize,
        custom_types: &[String],
        entries: &[(String, String, String)],
    ) -> Option<Self> {
        let mut kept: Vec<(String, String, String)> = entries
            .iter()
            .filter(|(_, raw, tr)| !raw.is_empty() && !tr.is_empty())
            .map(|(t, r, tr)| (t.trim().to_lowercase(), r.clone(), tr.clone()))
            .collect();
        if mode == "characters" {
            kept.retain(|(t, _, _)| t == "character");
        } else if mode == "custom" && !custom_types.is_empty() {
            let mut allowed: HashSet<String> = HashSet::new();
            for t in custom_types {
                let t = t.trim().to_lowercase();
                if let Some(single) = t.strip_suffix('s') {
                    allowed.insert(single.to_string());
                } else {
                    allowed.insert(format!("{t}s"));
                }
                allowed.insert(t);
            }
            kept.retain(|(t, _, _)| allowed.contains(t));
        }
        if min_chars > 0 {
            kept.retain(|(_, r, _)| r.chars().count() >= min_chars);
        }
        let mut seen = HashSet::new();
        let mut replacements: Vec<(String, String)> = Vec::new();
        for (_, raw, tr) in kept {
            if seen.insert(raw.clone()) {
                replacements.push((raw, tr));
            }
        }
        if replacements.is_empty() {
            return None;
        }
        replacements.sort_by_key(|(r, _)| std::cmp::Reverse(r.chars().count()));
        Some(Self {
            mode: mode.to_string(),
            replacements,
        })
    }

    /// The content with every raw name replaced, and how many names were found.
    pub fn apply(&self, content: &str) -> (String, usize) {
        let mut out = content.to_string();
        let mut count = 0;
        for (raw, tr) in &self.replacements {
            if out.contains(raw.as_str()) {
                out = out.replace(raw.as_str(), tr);
                count += 1;
            }
        }
        (out, count)
    }
}

// ---------------------------------------------------------------------------------------------
// Char-ratio (silent truncation) check
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct CharRatioCheck {
    pub enabled: bool,
    /// 0.0 ..= 1.0
    pub threshold: f64,
    pub attempts: usize,
    pub min_output_chars: usize,
}

impl CharRatioCheck {
    pub fn load(cfg: &ConfigStore) -> Self {
        let s = Settings::new(cfg);
        Self {
            enabled: s.boolean("char_ratio_truncation_enabled", false),
            threshold: s.float("char_ratio_truncation_percent", 50.0).clamp(0.0, 100.0) / 100.0,
            attempts: s.int("char_ratio_truncation_attempts", 1).max(1) as usize,
            min_output_chars: s.int("char_ratio_min_output_chars", 100).max(0) as usize,
        }
    }

    /// The (input chars, output chars) when the answer looks silently truncated: output shorter than
    /// the threshold share of the input and longer than the minimum. Chunks with embedded base64
    /// images are never checked (they skew the count).
    pub fn truncated(&self, chunk_html: &str, output: &str) -> Option<(usize, usize)> {
        if !self.enabled || chunk_html.contains("data:image") || chunk_html.contains("base64,") {
            return None;
        }
        let input = chunk_html.chars().count();
        let out = output.chars().count();
        let ratio = if input > 0 { out as f64 / input as f64 } else { 0.0 };
        (ratio < self.threshold && out > self.min_output_chars).then_some((input, out))
    }
}

// ---------------------------------------------------------------------------------------------
// Emergency Paragraph Restoration
// ---------------------------------------------------------------------------------------------

fn wrap_p(part: &str) -> String {
    let mut p = part.to_string();
    if !p.starts_with("<p>") {
        p = format!("<p>{p}");
    }
    if !p.ends_with("</p>") {
        p.push_str("</p>");
    }
    p
}

/// Split after `.`/`!`/`?` + whitespace when the next character satisfies `next_ok`
/// (Python's `(?<=[.!?])\s+(?=…)` split).
fn split_sentences(text: &str, next_ok: impl Fn(char) -> bool) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        if matches!(chars[i], '.' | '!' | '?') {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j > i + 1 && j < chars.len() && next_ok(chars[j]) {
                parts.push(chars[start..=i].iter().collect());
                start = j;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    parts.push(chars[start..].iter().collect());
    parts
}

/// `ContentProcessor.emergency_restore_paragraphs`: when the model returned a wall of text without
/// paragraph tags, rebuild `<p>` paragraphs (blank lines, dialogue starts, sentence groups of three,
/// or word groups); a long text with very few paragraphs gets its longest paragraphs split.
pub fn emergency_restore_paragraphs(text: &str) -> String {
    if text.matches("</p>").count() >= 3 {
        return text.to_string();
    }
    let len = text.chars().count();
    if !text.contains("</p>") && len > 300 {
        if text.contains("\n\n") {
            return text
                .split("\n\n")
                .filter(|p| !p.trim().is_empty())
                .map(|p| format!("<p>{}</p>", p.trim()))
                .collect::<Vec<_>>()
                .join("\n");
        }
        let is_quote = |c: char| matches!(c, '"' | '\u{201c}' | '\u{201d}');
        let dialogue = split_sentences(text, is_quote);
        if dialogue.len() > 1 {
            return dialogue
                .iter()
                .map(|p| p.trim())
                .filter(|p| !p.is_empty())
                .map(wrap_p)
                .collect::<Vec<_>>()
                .join("\n");
        }
        let starts_sentence = |c: char| {
            c.is_ascii_uppercase()
                || ('\u{4e00}'..='\u{9fff}').contains(&c)
                || ('\u{3040}'..='\u{309f}').contains(&c)
                || ('\u{30a0}'..='\u{30ff}').contains(&c)
                || ('\u{ac00}'..='\u{d7af}').contains(&c)
        };
        let sentences = split_sentences(text, starts_sentence);
        if sentences.len() > 1 {
            let mut paragraphs = Vec::new();
            let mut current: Vec<String> = Vec::new();
            for s in sentences {
                let s = s.trim().to_string();
                if s.is_empty() {
                    continue;
                }
                let should_break = current.len() + 1 >= 3
                    || s.trim_end().ends_with('"')
                    || s.contains("* * *")
                    || s.contains("***")
                    || s.contains("---");
                current.push(s);
                if should_break {
                    paragraphs.push(wrap_p(&current.join(" ")));
                    current.clear();
                }
            }
            if !current.is_empty() {
                paragraphs.push(wrap_p(&current.join(" ")));
            }
            return paragraphs.join("\n");
        }
        let words: Vec<&str> = text.split_whitespace().collect();
        if words.len() > 100 {
            let per = (words.len() / 10).max(100);
            return words
                .chunks(per)
                .map(|c| c.join(" "))
                .filter(|c| !c.trim().is_empty())
                .map(|c| format!("<p>{}</p>", c.trim()))
                .collect::<Vec<_>>()
                .join("\n");
        }
    } else if text.contains("<p>") && text.matches("<p>").count() < 3 && len > 1000 {
        static P_RE: OnceLock<Regex> = OnceLock::new();
        let re = P_RE.get_or_init(|| Regex::new(r"(?is)<p\b[^>]*>(.*?)</p\s*>").unwrap());
        let mut out = Vec::new();
        for cap in re.captures_iter(text) {
            let whole = cap[0].to_string();
            let para_text = strip_tags(&cap[1]);
            if para_text.chars().count() > 500 {
                let sentences: Vec<String> = split_sentences(&para_text, |_| true);
                if sentences.len() > 5 {
                    for group in sentences.chunks(3) {
                        out.push(format!("<p>{}</p>", group.join(" ")));
                    }
                    continue;
                }
            }
            out.push(whole);
        }
        return out.join("\n");
    }
    text.to_string()
}

// ---------------------------------------------------------------------------------------------
// QA failure markers
// ---------------------------------------------------------------------------------------------

/// `key_pool_service.DEFAULT_REFUSAL_PATTERNS`, the list `is_qa_failed_response` checks.
const QA_REFUSAL_PATTERNS: &[&str] = &[
    "i cannot assist", "i can't assist", "i'm not able to assist",
    "i cannot help", "i can't help", "i'm unable to help",
    "i'm afraid i cannot help with that", "designed to ensure appropriate use",
    "as an ai", "as a language model", "as an ai language model",
    "i don't feel comfortable", "i apologize, but i cannot",
    "i'm sorry, but i can't assist", "i'm sorry, but i cannot assist",
    "against my programming", "against my guidelines",
    "violates content policy", "i'm not programmed to",
    "cannot provide that kind", "unable to provide that",
    "i cannot assist with this request",
    "that's not within my capabilities to appropriately assist with",
    "is there something different i can help you with",
    "careful ethical considerations",
    "i could help you with a different question or task",
    "what other topics or questions can i help you explore",
    "i cannot and will not translate",
    "i cannot translate this content",
    "i can't translate this content",
];

/// `is_qa_failed_response`: does the answer look like an API failure marker rather than a
/// translation? Every marker group is checked only below `marker_limit` characters.
pub fn is_qa_failed_response(content: &str, disabled: bool, marker_limit: i64) -> bool {
    if content.is_empty() {
        return true;
    }
    if disabled {
        return false;
    }
    let s = content.trim();
    let lower = s.to_lowercase();
    let len = s.chars().count();
    let limit = if marker_limit <= 0 { 500 } else { marker_limit as usize };
    let any = |list: &[&str]| list.iter().any(|m| lower.contains(m));
    if len < limit {
        let explicit = [
            "[TRANSLATION FAILED - ORIGINAL TEXT PRESERVED]",
            "[IMAGE TRANSLATION FAILED]",
            "[Content Blocked]",
            "API response unavailable",
            "[]",
            "[API_ERROR]",
            "[TIMEOUT]",
            "[RATE_LIMIT_EXCEEDED]",
            "All Google Translate endpoints failed",
        ];
        if explicit.iter().any(|m| s.contains(m)) {
            return true;
        }
        if any(&[
            "400 - invalid_request_error", "401 - authentication_error", "403 - permission_error",
            "404 - not_found_error", "413 - request_too_large", "429 - rate_limit_error", "500 - api_error",
            "529 - overloaded_error", "invalid x-api-key", "authentication_error", "permission_error",
            "rate_limit_error", "api_error", "overloaded_error",
        ]) || any(&[
            "content_filter", "content was blocked", "response was blocked", "safety filter", "content policy",
            "harmful content", "content filtering", "blocked by safety", "harm_category_harassment",
            "harm_category_hate_speech", "harm_category_sexually_explicit", "harm_category_dangerous_content",
            "block_low_and_above", "block_medium_and_above", "block_only_high",
        ]) || any(&[
            "timed out", "request timeout", "connection timeout", "read timeout", "apitimeouterror",
            "network error", "connection refused", "connection reset", "socket timeout",
        ]) {
            return true;
        }
    }
    if len <= 10 && any(&["error", "fail", "null", "none", "empty", "unavailable", "timeout", "blocked", "denied"]) {
        return true;
    }
    if len < 1000 && any(QA_REFUSAL_PATTERNS) {
        return true;
    }
    if len < limit {
        if any(&[
            "{\"error\"", "{\"type\":\"error\"", "\"error_type\"", "\"error_message\"", "\"error_code\"",
            "\"message\":\"error\"", "\"status\":\"error\"", "\"success\":false",
        ]) || any(&[
            "finish_reason: safety", "finish_reason: other", "finish_reason: recitation",
            "candidate.content field", "safety_ratings", "probability_score", "severity_score",
        ]) || any(&[
            "invalid_request_error", "authentication_error", "permission_error", "not_found_error",
            "request_too_large", "rate_limit_error", "api_error", "overloaded_error",
        ]) || any(&[
            "finish_reason: content_filter", "finish_reason: length", "insufficient_quota", "invalid_api_key",
            "model_not_found", "context_length_exceeded",
        ]) || any(&[
            "choices: [ { text: '', index: 0", "\"text\": \"\"", "\"content\": \"\"", "\"content\": null",
            "text: ''", "content: ''",
        ]) || any(&[
            "internal server error", "service error", "server error", "bad gateway",
            "service temporarily unavailable", "upstream error", "proxy error", "gateway timeout",
            "connection error", "network failure", "service degraded", "maintenance mode",
        ]) || (s.starts_with('[') && s.ends_with(']') && s.contains("FAILED"))
        {
            return true;
        }
    }
    if len < 100 {
        let words = [
            "error", "failed", "timeout", "blocked", "denied", "refused", "rejected", "unavailable", "invalid",
            "forbidden", "unauthorized", "limit", "quota",
        ];
        let count = words.iter().filter(|w| lower.contains(*w)).count();
        if count >= 2 || (len < 50 && count >= 1) {
            return true;
        }
    }
    false
}

/// `get_failure_reason`: the category and marker that made [`is_qa_failed_response`] fail an answer.
pub fn qa_failure_reason(content: &str, disabled: bool, marker_limit: i64) -> String {
    if content.is_empty() {
        return "Empty content".into();
    }
    if disabled {
        return "QA marker checks disabled".into();
    }
    let s = content.trim();
    let lower = s.to_lowercase();
    let len = s.chars().count();
    let limit = if marker_limit <= 0 { 500 } else { marker_limit as usize };
    let categories: &[(&str, &[&str])] = &[
        (
            "Explicit Failure Marker",
            &["[TRANSLATION FAILED - ORIGINAL TEXT PRESERVED]", "[IMAGE TRANSLATION FAILED]", "API response unavailable", "[]"],
        ),
        ("HTTP Error", &["authentication_error", "rate_limit_error", "api_error"]),
        ("Content Filter", &["content_filter", "safety filter", "blocked by safety"]),
        ("Timeout", &["timeout", "timed out", "apitimeouterror"]),
        ("Rate Limit", &["rate limit exceeded", "quota exceeded", "too many requests"]),
        ("Refusal Pattern", &["i cannot", "i can't", "unable to process"]),
        ("Empty Response", &["\"text\": \"\"", "choices: [ { text: ''"]),
    ];
    if len < limit {
        for (cat, markers) in categories {
            for m in *markers {
                if s.contains(m) || lower.contains(m) {
                    return format!("{cat}: {m}");
                }
            }
        }
    }
    if len < 50 {
        let head: String = s.chars().take(30).collect();
        return format!("Short response with error indicators: {head}...");
    }
    "Unknown failure pattern".into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::{json, Value};

    fn cfg_with(entries: &[(&str, Value)]) -> ConfigStore {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut map = serde_json::Map::new();
        for (k, v) in entries {
            map.insert((*k).to_string(), v.clone());
        }
        cfg.patch(&map).unwrap();
        cfg
    }

    #[test]
    fn special_files_follow_the_keyword_settings() {
        let rule = SpecialFileRule::load(&cfg_with(&[]));
        assert!(!rule.translate_special);
        assert!(rule.skip_for_translation("OEBPS/Text/copyright.xhtml"));
        assert!(rule.skip_for_translation("index.html"));
        assert!(!rule.skip_for_translation("chapter0001.xhtml"));
        // the taxonomy default has no "cover"; a blank list falls back to Glossarion's built-in one
        assert!(!rule.skip_for_translation("cover.xhtml"));
        let blank = SpecialFileRule::load(&cfg_with(&[("special_file_keywords", json!("")), ("special_file_exact", json!(""))]));
        assert!(blank.skip_for_translation("cover.xhtml"));
        let custom = SpecialFileRule::load(&cfg_with(&[("special_file_keywords", json!("afterword")), ("special_file_exact", json!("intro"))]));
        assert!(custom.skip_for_translation("Afterword.xhtml"));
        // a numbered special file is translated while "translate all numbered HTML" is on
        let custom_unnumbered = SpecialFileRule::load(&cfg_with(&[
            ("special_file_keywords", json!("afterword")),
            ("translate_all_numbered_html", json!(false)),
        ]));
        assert!(custom_unnumbered.skip_for_translation("Afterword_01.xhtml"));
        assert!(custom.skip_for_translation("intro.html"));
        assert!(!custom.skip_for_translation("copyright.xhtml"));
        let numbered = SpecialFileRule::load(&cfg_with(&[("translate_all_numbered_html", json!(true))]));
        assert!(!numbered.skip_for_translation("notice0001.xhtml"));
        assert!(numbered.skip_for_translation("notice.xhtml"));
        let all = SpecialFileRule::load(&cfg_with(&[("translate_special_files", json!(true))]));
        assert!(!all.skip_for_translation("copyright.xhtml"));
    }

    #[test]
    fn glossary_special_files_keep_in_between_files_when_protected() {
        let names: Vec<String> = ["title.xhtml", "ch1.xhtml", "notice.xhtml", "ch2.xhtml", "author_note.xhtml", "notice7.xhtml", "colophon.xhtml"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        // default: in-between files are never special; after the last ordinary file only unnumbered ones are
        let flags = glossary_special_file_flags(&cfg_with(&[]), &names);
        assert_eq!(flags, vec![true, false, false, false, true, false, true]);
        // off: every keyword match is special ("notice" in the middle too)
        let off = glossary_special_file_flags(&cfg_with(&[("never_consider_in_between_files_as_special", json!(false))]), &names);
        assert_eq!(off, vec![true, false, true, false, true, true, true]);
        // a numbered variant is special only when the keyword survives without its trailing number
        let numbered: Vec<String> = vec!["ch1.xhtml".into(), "toc2.xhtml".into(), "notice_3.xhtml".into()];
        let off_numbered = glossary_special_file_flags(&cfg_with(&[("never_consider_in_between_files_as_special", json!(false))]), &numbered);
        assert_eq!(off_numbered, vec![false, true, true]);
        let all = glossary_special_file_flags(&cfg_with(&[("translate_special_files", json!(true))]), &names);
        assert!(all.iter().all(|f| !f));
    }

    #[test]
    fn section_chapter_pairs_are_found_and_small_sections_merged() {
        let names: Vec<String> = ["No00014Section.xhtml", "No00014Chapter.xhtml", "0015_section.html", "0016_chapter.html"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let pairs = section_merge_candidates(&names);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs.get("No00014Chapter.xhtml").map(String::as_str), Some("No00014Section.xhtml"));
        let merged = merge_section_into_chapter(
            "<html><body><h1>Part One</h1></body></html>",
            "<html><body><p>Story.</p></body></html>",
        )
        .unwrap();
        assert_eq!(merged, "<h1>Part One</h1>\n<hr/>\n<p>Story.</p>");
        let long = format!("<body><p>{}</p></body>", "x".repeat(200));
        assert!(merge_section_into_chapter(&long, "<body></body>").is_none());
    }

    #[test]
    fn glossary_compliance_filters_by_mode_and_length() {
        let entries = vec![
            ("Character".to_string(), "김철수".to_string(), "Kim Cheolsu".to_string()),
            ("Character".to_string(), "철수".to_string(), "Cheolsu".to_string()),
            ("Term".to_string(), "마나석".to_string(), "mana stone".to_string()),
        ];
        let off = GlossaryCompliance::prepare(&cfg_with(&[]), false, &entries);
        assert!(off.is_none());
        let chars = GlossaryCompliance::prepare(&cfg_with(&[("emergency_glossary_compliance", json!(true))]), false, &entries).unwrap();
        // min 3 characters drops 철수; characters mode drops the term
        assert_eq!(chars.replacements, vec![("김철수".to_string(), "Kim Cheolsu".to_string())]);
        assert_eq!(chars.apply("김철수가 왔다").0, "Kim Cheolsu가 왔다");
        let custom = GlossaryCompliance::prepare(
            &cfg_with(&[
                ("emergency_glossary_compliance", json!(true)),
                ("emergency_glossary_compliance_mode", json!("custom")),
                ("emergency_glossary_compliance_custom_types", json!(["terms"])),
                ("emergency_glossary_compliance_min_chars", json!(0)),
            ]),
            false,
            &entries,
        )
        .unwrap();
        assert_eq!(custom.replacements, vec![("마나석".to_string(), "mana stone".to_string())]);
        assert!(GlossaryCompliance::prepare(&cfg_with(&[("emergency_glossary_compliance", json!(true))]), true, &entries).is_none());
    }

    #[test]
    fn char_ratio_flags_short_answers() {
        let off = CharRatioCheck::load(&cfg_with(&[]));
        assert!(off.truncated(&"a".repeat(1000), &"b".repeat(150)).is_none());
        let on = CharRatioCheck::load(&cfg_with(&[("char_ratio_truncation_enabled", json!(true))]));
        assert_eq!(on.truncated(&"a".repeat(1000), &"b".repeat(150)), Some((1000, 150)));
        assert!(on.truncated(&"a".repeat(1000), &"b".repeat(600)).is_none());
        // below the minimum output length the check is skipped
        assert!(on.truncated(&"a".repeat(1000), &"b".repeat(80)).is_none());
        assert!(on.truncated(&format!("<img src=\"data:image/png;base64,AAA\"/>{}", "a".repeat(1000)), "b").is_none());
    }

    #[test]
    fn paragraphs_are_rebuilt_from_a_wall_of_text() {
        let wall = "One sentence here. Two sentence here. Three sentence here. Four sentence here. ".repeat(5);
        let restored = emergency_restore_paragraphs(wall.trim());
        assert!(restored.starts_with("<p>One sentence here. Two sentence here. Three sentence here.</p>"));
        assert!(restored.matches("<p>").count() >= 5);
        let fine = "<p>a</p><p>b</p><p>c</p>";
        assert_eq!(emergency_restore_paragraphs(fine), fine);
        let blank_lines = format!("{}\n\n{}", "x".repeat(200), "y".repeat(200));
        assert_eq!(emergency_restore_paragraphs(&blank_lines), format!("<p>{}</p>\n<p>{}</p>", "x".repeat(200), "y".repeat(200)));
    }

    #[test]
    fn toc_titles_follow_the_toc_settings() {
        let html = "<h1>The Hero Returns</h1><p>x</p>";
        assert_eq!(toc_entry_title(true, true, "Chapter 1: Return", "제1화 귀환", html), "Chapter 1: Return");
        assert_eq!(toc_entry_title(true, false, "Chapter 1: Return", "제1화 귀환", html), "제1화 귀환");
        assert_eq!(toc_entry_title(false, true, "Chapter 1: Return", "제1화 귀환", html), "The Hero Returns");
        assert_eq!(toc_entry_title(false, true, "Chapter 1: Return", "제1화 귀환", "<p>x</p>"), "Chapter 1: Return");
    }

    #[test]
    fn qa_markers_fail_error_answers_unless_disabled() {
        assert!(is_qa_failed_response("[API_ERROR]", false, 500));
        assert!(!is_qa_failed_response("[API_ERROR]", true, 500));
        assert_eq!(qa_failure_reason("[TIMEOUT] timed out", false, 500), "Timeout: timeout");
        let long_ok = format!("<p>{}</p>", "The hero walked on. ".repeat(40));
        assert!(!is_qa_failed_response(&long_ok, false, 500));
        // a marker in an answer at or over the length limit is not checked
        let long_marker = format!("{} api_error", "word ".repeat(120));
        assert!(!is_qa_failed_response(&long_marker, false, 500));
        assert!(is_qa_failed_response(&long_marker, false, 1000));
    }
}
