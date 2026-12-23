//! Per-file checks of the QA Scanner, ported from `src/scan_html_folder.py` (the worker loop of
//! `process_html_file_batch` and the issue pass of `scan_html_folder`): missing tag brackets,
//! translation artifacts, missing images, ?! punctuation, quotation marks, HTML structure,
//! extra headers, SDLXLIFF tag counts, the word-count ratio, repetition, potential truncation,
//! and the filters of the foreign-character check. Every option is a `qa_scanner_settings.*`
//! setting with the Python default; issue codes are the Python ones.

use glossarion_core::text_fixes;
use regex::Regex;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;

use crate::hunter::{val_bool, val_f64};

/// `qa_scanner_settings.*` options of the per-file checks (defaults: the PySide6 QA Scanner).
#[derive(Debug, Clone)]
pub struct QaCheckSettings {
    pub check_missing_tag_bracket: bool,
    pub check_translation_artifacts: bool,
    pub check_missing_images: bool,
    pub check_punctuation_mismatch: bool,
    /// Percent of `?`/`!` that may be lost before a chapter is flagged.
    pub punctuation_loss_threshold: f64,
    pub flag_excess_punctuation: bool,
    pub excess_punctuation_threshold: f64,
    pub check_quotation_mismatch: bool,
    pub ignore_excess_quotation_marks: bool,
    pub only_check_incomplete_quotations: bool,
    pub ignore_consecutive_missing_quotations: bool,
    pub skip_stylistic_single_quotes: bool,
    pub include_square_brackets_as_quotations: bool,
    pub check_missing_html_tag: bool,
    pub check_multiple_headers: bool,
    pub sdlxliff_tag_retention_threshold: f64,
    pub sdlxliff_tag_surplus_tolerance: f64,
    pub sdlxliff_min_source_paragraph_tags: usize,
    pub check_word_count_ratio: bool,
    /// "exact", "sampled" or "word".
    pub counting_mode: String,
    /// `None` = Auto.
    pub word_count_min_ratio: Option<f64>,
    pub word_count_max_ratio: Option<f64>,
    pub word_count_multipliers: HashMap<String, f64>,
    pub use_auto_multipliers: bool,
    pub source_language: String,
    pub target_language: String,
    pub check_repetition: bool,
    pub check_potential_truncation: bool,
    pub check_silent_truncation: bool,
    pub truncation_cheap_threshold: f64,
    pub truncation_borderline_score: f64,
    pub truncation_length_threshold: f64,
    /// `truncation_embed_threshold`: the sentence-embedding similarity under which a borderline
    /// tail is flagged (all-MiniLM-L6-v2, [`silent_truncation_verdict`]). Without the embedding
    /// model PySide6 takes the `cheap_only_fallback` branch (flagged under 0.5), and so does Rust
    /// until the model is downloaded.
    pub truncation_embed_threshold: f64,
    pub min_file_length: usize,
    pub min_text_length_for_spacing: usize,
    pub excluded_characters: String,
    pub whitelist_emoticon_patterns: bool,
    pub emoticon_patterns: Vec<String>,
    pub emoticon_patterns_are_regex: bool,
    pub exclude_ruby_tags: bool,
    /// `qa_text_file_mode`, or a .txt/.pdf source (the Python auto-detection).
    pub text_file_mode: bool,
    /// "summary", "detailed" or "verbose".
    pub report_format: String,
    pub warn_name_mismatch: bool,
    pub custom_output_suffixes: String,
    /// Gate of the SDLXLIFF tag-count check (`check_missing_beautifulsoup_tags`, a setting of
    /// the other QA settings group): the three `sdlxliff_*` options only apply when it is on.
    pub check_missing_beautifulsoup_tags: bool,
    /// Gate of the no-spacing check (`check_encoding_issues`, a setting of the other QA settings
    /// group): `min_text_length_for_spacing` only applies when it is on; it also keeps
    /// `encoding_issues` artifacts.
    pub check_encoding_issues: bool,
}

impl Default for QaCheckSettings {
    fn default() -> Self {
        Self {
            check_missing_tag_bracket: true,
            check_translation_artifacts: true,
            check_missing_images: true,
            check_punctuation_mismatch: false,
            punctuation_loss_threshold: 49.0,
            flag_excess_punctuation: false,
            excess_punctuation_threshold: 49.0,
            check_quotation_mismatch: false,
            ignore_excess_quotation_marks: false,
            only_check_incomplete_quotations: false,
            ignore_consecutive_missing_quotations: false,
            skip_stylistic_single_quotes: false,
            include_square_brackets_as_quotations: false,
            check_missing_html_tag: true,
            check_multiple_headers: true,
            sdlxliff_tag_retention_threshold: 0.9,
            sdlxliff_tag_surplus_tolerance: 0.05,
            sdlxliff_min_source_paragraph_tags: 20,
            check_word_count_ratio: true,
            counting_mode: "exact".into(),
            word_count_min_ratio: None,
            word_count_max_ratio: None,
            word_count_multipliers: HashMap::new(),
            use_auto_multipliers: true,
            source_language: "auto".into(),
            target_language: "english".into(),
            check_repetition: true,
            check_potential_truncation: false,
            check_silent_truncation: false,
            truncation_cheap_threshold: 0.12,
            truncation_borderline_score: 0.40,
            truncation_length_threshold: 0.30,
            truncation_embed_threshold: 0.30,
            min_file_length: 0,
            min_text_length_for_spacing: 100,
            excluded_characters: String::new(),
            whitelist_emoticon_patterns: false,
            emoticon_patterns: default_emoticon_patterns(),
            emoticon_patterns_are_regex: false,
            exclude_ruby_tags: false,
            text_file_mode: false,
            report_format: "detailed".into(),
            warn_name_mismatch: true,
            custom_output_suffixes: String::new(),
            check_missing_beautifulsoup_tags: false,
            check_encoding_issues: false,
        }
    }
}

/// The default emoticon whitelist (`DEFAULT_EMOTICON_PATTERNS`, kept as the taxonomy default).
pub fn default_emoticon_patterns() -> Vec<String> {
    static DEFAULT: OnceLock<Vec<String>> = OnceLock::new();
    DEFAULT
        .get_or_init(|| {
            crate::ai_checks::taxonomy_default("qa_scanner_settings.emoticon_patterns")
                .and_then(|v| {
                    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                })
                .unwrap_or_default()
        })
        .clone()
}

fn val_str(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// A ratio setting: "Auto" (or empty / unparsable) is `None`.
fn ratio_setting(v: Option<Value>) -> Option<f64> {
    let v = v?;
    if let Some(f) = v.as_f64() {
        return Some(f);
    }
    let s = v.as_str()?.trim().to_string();
    if s.eq_ignore_ascii_case("auto") {
        return None;
    }
    s.parse().ok()
}

impl QaCheckSettings {
    /// Build from a flat dotted-key lookup; missing keys keep the Python defaults.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<Value>) -> Self {
        let mut s = Self::default();
        let b = |k: &str, d: bool| get(k).as_ref().and_then(val_bool).unwrap_or(d);
        let f = |k: &str, d: f64| get(k).as_ref().and_then(val_f64).unwrap_or(d);
        let st = |k: &str, d: &str| get(k).as_ref().and_then(val_str).unwrap_or_else(|| d.to_string());
        s.check_missing_tag_bracket = b("qa_scanner_settings.check_missing_tag_bracket", true);
        s.check_translation_artifacts = b("qa_scanner_settings.check_translation_artifacts", true);
        s.check_missing_images = b("qa_scanner_settings.check_missing_images", true);
        s.check_punctuation_mismatch = b("qa_scanner_settings.check_punctuation_mismatch", false);
        s.punctuation_loss_threshold = f("qa_scanner_settings.punctuation_loss_threshold", 49.0);
        s.flag_excess_punctuation = b("qa_scanner_settings.flag_excess_punctuation", false);
        s.excess_punctuation_threshold = f("qa_scanner_settings.excess_punctuation_threshold", 49.0);
        s.check_quotation_mismatch = b("qa_scanner_settings.check_quotation_mismatch", false);
        s.ignore_excess_quotation_marks = b("qa_scanner_settings.ignore_excess_quotation_marks", false);
        s.only_check_incomplete_quotations =
            b("qa_scanner_settings.only_check_incomplete_quotations", false);
        s.ignore_consecutive_missing_quotations =
            b("qa_scanner_settings.ignore_consecutive_missing_quotations", false);
        s.skip_stylistic_single_quotes = b("qa_scanner_settings.skip_stylistic_single_quotes", false);
        s.include_square_brackets_as_quotations =
            b("qa_scanner_settings.include_square_brackets_as_quotations", false);
        s.check_missing_html_tag = b("qa_scanner_settings.check_missing_html_tag", true);
        s.check_multiple_headers = b("qa_scanner_settings.check_multiple_headers", true);
        // check_encoding_issues keeps the replacement-character artifacts (checks.rs reports the
        // spacing part of the same setting).
        s.check_encoding_issues = b("qa_scanner_settings.check_encoding_issues", false);
        s.sdlxliff_tag_retention_threshold =
            f("qa_scanner_settings.sdlxliff_tag_retention_threshold", 0.9);
        s.sdlxliff_tag_surplus_tolerance = f("qa_scanner_settings.sdlxliff_tag_surplus_tolerance", 0.05);
        s.sdlxliff_min_source_paragraph_tags =
            f("qa_scanner_settings.sdlxliff_min_source_paragraph_tags", 20.0).max(0.0) as usize;
        s.check_word_count_ratio = b("qa_scanner_settings.check_word_count_ratio", true);
        s.counting_mode = st("qa_scanner_settings.counting_mode", "exact").trim().to_ascii_lowercase();
        s.word_count_min_ratio = ratio_setting(get("qa_scanner_settings.word_count_min_ratio"));
        s.word_count_max_ratio = ratio_setting(get("qa_scanner_settings.word_count_max_ratio"));
        if let Some(Value::Object(m)) = get("qa_scanner_settings.word_count_multipliers") {
            for (k, v) in m {
                if let Some(x) = val_f64(&v) {
                    s.word_count_multipliers.insert(k.to_lowercase(), x);
                }
            }
        }
        s.use_auto_multipliers = b("qa_scanner_settings.use_auto_multipliers", true);
        s.source_language = st("qa_scanner_settings.source_language", "auto");
        s.target_language = st("qa_scanner_settings.target_language", "english");
        s.check_repetition = b("qa_scanner_settings.check_repetition", true);
        s.check_potential_truncation = b("qa_scanner_settings.check_potential_truncation", false);
        s.check_silent_truncation = b("qa_scanner_settings.check_silent_truncation", false);
        s.truncation_cheap_threshold = f("qa_scanner_settings.truncation_cheap_threshold", 12.0) / 100.0;
        s.truncation_borderline_score = f("qa_scanner_settings.truncation_borderline_score", 40.0) / 100.0;
        s.truncation_length_threshold = f("qa_scanner_settings.truncation_length_threshold", 30.0) / 100.0;
        s.truncation_embed_threshold = f("qa_scanner_settings.truncation_embed_threshold", 30.0) / 100.0;
        s.min_file_length = f("qa_scanner_settings.min_file_length", 0.0).max(0.0) as usize;
        s.min_text_length_for_spacing =
            f("qa_scanner_settings.min_text_length_for_spacing", 100.0).max(0.0) as usize;
        s.excluded_characters = st("qa_scanner_settings.excluded_characters", "");
        s.whitelist_emoticon_patterns = b("qa_scanner_settings.whitelist_emoticon_patterns", false);
        if let Some(Value::Array(a)) = get("qa_scanner_settings.emoticon_patterns") {
            s.emoticon_patterns = a.iter().filter_map(|x| x.as_str().map(String::from)).collect();
        }
        s.emoticon_patterns_are_regex = b("qa_scanner_settings.emoticon_patterns_are_regex", false);
        s.exclude_ruby_tags = b("qa_scanner_settings.exclude_ruby_tags", false);
        s.text_file_mode = b("qa_text_file_mode", false);
        s.report_format = st("qa_scanner_settings.report_format", "detailed").trim().to_ascii_lowercase();
        s.warn_name_mismatch = b("qa_scanner_settings.warn_name_mismatch", true);
        s.custom_output_suffixes = st("qa_scanner_settings.custom_output_suffixes", "");
        s
    }
}

/// One issue of the per-file checks: the issue class (report grouping) and the Python issue code.
#[derive(Debug, Clone, PartialEq)]
pub struct FileIssue {
    pub class: &'static str,
    pub code: String,
}

fn issue(class: &'static str, code: impl Into<String>) -> FileIssue {
    FileIssue { class, code: code.into() }
}

// ---------------------------------------------------------------------------
// Text extraction (BeautifulSoup `get_text` equivalents)
// ---------------------------------------------------------------------------

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?is)<!--.*?-->|<script\b[^>]*>.*?</script\s*>|<style\b[^>]*>.*?</style\s*>|<!\[CDATA\[.*?\]\]>|<[!?][^>]*>|</?[A-Za-z][^>]*>",
        )
        .unwrap()
    })
}

fn non_visible_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?is)<head\b[^>]*>.*?</head\s*>|<title\b[^>]*>.*?</title\s*>|<script\b[^>]*>.*?</script\s*>|<style\b[^>]*>.*?</style\s*>|<(?:meta|link)\b[^>]*>",
        )
        .unwrap()
    })
}

/// `html.unescape` for the references that appear in book HTML.
pub fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"&(#[0-9]+|#[xX][0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]*);").unwrap());
    re.replace_all(s, |c: &regex::Captures| {
        let body = &c[1];
        let ch = if let Some(hex) = body.strip_prefix("#x").or_else(|| body.strip_prefix("#X")) {
            u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).map(String::from)
        } else if let Some(dec) = body.strip_prefix('#') {
            dec.parse::<u32>().ok().and_then(char::from_u32).map(String::from)
        } else {
            let named = match body {
                "amp" => "&",
                "lt" => "<",
                "gt" => ">",
                "quot" => "\"",
                "apos" => "'",
                "nbsp" => "\u{a0}",
                "hellip" => "\u{2026}",
                "mdash" => "\u{2014}",
                "ndash" => "\u{2013}",
                "lsquo" => "\u{2018}",
                "rsquo" => "\u{2019}",
                "ldquo" => "\u{201c}",
                "rdquo" => "\u{201d}",
                "laquo" => "\u{ab}",
                "raquo" => "\u{bb}",
                "middot" => "\u{b7}",
                "bull" => "\u{2022}",
                "shy" => "\u{ad}",
                "ensp" => "\u{2002}",
                "emsp" => "\u{2003}",
                "thinsp" => "\u{2009}",
                "zwj" => "\u{200d}",
                "zwnj" => "\u{200c}",
                "copy" => "\u{a9}",
                "reg" => "\u{ae}",
                "trade" => "\u{2122}",
                "deg" => "\u{b0}",
                "times" => "\u{d7}",
                _ => return c[0].to_string(),
            };
            Some(named.to_string())
        };
        ch.unwrap_or_else(|| c[0].to_string())
    })
    .into_owned()
}

/// The text nodes of an HTML document (comments, script and style left out), unescaped.
fn text_nodes(html: &str) -> Vec<String> {
    token_re().split(html).map(unescape).collect()
}

fn is_html(html: &str) -> bool {
    token_re().is_match(html)
}

/// `soup.get_text(separator='\n', strip=True)`: the chapter text the Python scanner checks
/// (`raw_text`). Plain-text files are returned as they are.
pub fn raw_text(content: &str) -> String {
    if !is_html(content) {
        return content.to_string();
    }
    text_nodes(content)
        .iter()
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// `soup.get_text(strip=True)` (stripped strings joined with nothing).
fn text_strip_concat(html: &str) -> String {
    text_nodes(html).iter().map(|t| t.trim()).collect()
}

/// Visible text after removing `title/head/script/style/meta/link` (`get_text(separator)`).
fn visible_text(html: &str, sep: &str) -> String {
    let body = non_visible_re().replace_all(html, "");
    text_nodes(&body).join(sep)
}

fn has_non_visible_tags(html: &str) -> bool {
    let lc = html.to_ascii_lowercase();
    ["<head", "<title", "<script", "<style", "<meta", "<link"].iter().any(|t| lc.contains(t))
}

fn is_html_like_file(output_file: &str) -> bool {
    let lc = output_file.to_ascii_lowercase();
    lc.ends_with(".html") || lc.ends_with(".xhtml") || lc.ends_with(".htm")
}

/// Python `str[:n]` in characters.
fn head_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Python's float repr for the word-count thresholds (`0.6`, `10.0`).
fn py_float(f: f64) -> String {
    if f.fract() == 0.0 && f.abs() < 1e16 {
        format!("{f:.1}")
    } else {
        format!("{f}")
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

// ---------------------------------------------------------------------------
// Word counting (`_count_words`, `_count_chars_*`, `count_cjk_words`, `_count_small_file_words`)
// ---------------------------------------------------------------------------

fn strip_entities(text: &str, with: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"&[A-Za-z0-9#]+;").unwrap());
    unescape(&re.replace_all(text, with))
}

fn is_token_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '\'' || ('\u{00C0}'..='\u{FFFF}').contains(&c)
}

/// `_count_words`: entity-free unicode word tokens.
pub fn count_words(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let cleaned = strip_entities(text, " ");
    let mut n = 0usize;
    let mut in_tok = false;
    for c in cleaned.chars() {
        if is_token_char(c) {
            if !in_tok {
                n += 1;
            }
            in_tok = true;
        } else {
            in_tok = false;
        }
    }
    n
}

fn non_ws_count(s: &str) -> usize {
    s.chars().filter(|c| !matches!(*c, ' ' | '\t' | '\n' | '\r' | '\x0c' | '\x0b' | '\u{a0}')).count()
}

/// `_count_chars_exact`: characters without whitespace and entities.
pub fn count_chars_exact(text: &str) -> usize {
    if text.contains('&') {
        non_ws_count(&strip_entities(text, ""))
    } else {
        non_ws_count(text)
    }
}

/// `_count_chars_sampled`: texts over 2000 characters are estimated from three 500-char samples.
pub fn count_chars_sampled(text: &str) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if n <= 2000 {
        return count_chars_exact(text);
    }
    let mid = n / 2;
    let mut sample: String = chars[..500].iter().collect();
    sample.extend(&chars[mid - 250..mid + 250]);
    sample.extend(&chars[n - 500..]);
    if sample.contains('&') {
        sample = strip_entities(&sample, "");
    }
    let len = sample.chars().count();
    if len == 0 {
        return 0;
    }
    let ratio = non_ws_count(&sample) as f64 / len as f64;
    (n as f64 * ratio) as usize
}

/// The QA counter of the chosen counting mode (`_count_words_cached`).
pub fn count_for_mode(text: &str, mode: &str) -> usize {
    match mode {
        "word" => count_words(text),
        "sampled" => count_chars_sampled(text),
        _ => count_chars_exact(text),
    }
}

fn cjk_runs(text: &str, lo: char, hi: char) -> Vec<usize> {
    let mut runs = Vec::new();
    let mut cur = 0usize;
    for c in text.chars() {
        if (lo..=hi).contains(&c) {
            cur += 1;
        } else if cur > 0 {
            runs.push(cur);
            cur = 0;
        }
    }
    if cur > 0 {
        runs.push(cur);
    }
    runs
}

fn is_cjk_word_char(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3040..=0x30FF | 0xAC00..=0xD7AF)
}

/// `count_cjk_words` of `extract_epub_word_counts` (word-count mode, CJK source).
pub fn count_cjk_words(text: &str) -> usize {
    let mut wc = 0f64;
    for seg in cjk_runs(text, '\u{4e00}', '\u{9fff}') {
        wc += (seg as f64 / 1.7).max(1.0);
    }
    wc += cjk_runs(text, '\u{3040}', '\u{309f}').len() as f64;
    wc += cjk_runs(text, '\u{30a0}', '\u{30ff}').len() as f64;
    wc += cjk_runs(text, '\u{ac00}', '\u{d7af}').len() as f64;
    let non_cjk: String = text.chars().map(|c| if is_cjk_word_char(c) { ' ' } else { c }).collect();
    wc += non_cjk.split_whitespace().count() as f64;
    wc as usize
}

/// `_count_small_file_words`: CJK runs estimated as words, independent of the counting mode.
pub fn count_small_file_words(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let t = if text.contains('&') { strip_entities(text, " ") } else { text.to_string() };
    let mut units = 0usize;
    for seg in cjk_runs(&t, '\u{4e00}', '\u{9fff}') {
        units += ((seg as f64 / 1.7) as usize).max(1);
    }
    units += cjk_runs(&t, '\u{3040}', '\u{309f}').len();
    units += cjk_runs(&t, '\u{30a0}', '\u{30ff}').len();
    units += cjk_runs(&t, '\u{ac00}', '\u{d7af}').len();
    let non_cjk: String = t.chars().map(|c| if is_cjk_word_char(c) { ' ' } else { c }).collect();
    units + count_words(&non_cjk)
}

/// `detect_dominant_script` over the first 20,000 characters.
pub fn detect_dominant_script(text: &str) -> &'static str {
    const RANGES: &[(&str, &[(u32, u32)])] = &[
        ("cjk", &[(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F)]),
        ("japanese", &[(0x3040, 0x309F), (0x30A0, 0x30FF), (0x31F0, 0x31FF), (0xFF65, 0xFF9F)]),
        ("korean", &[(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xD7B0, 0xD7FF)]),
        ("cyrillic", &[(0x0400, 0x04FF), (0x0500, 0x052F)]),
        ("arabic", &[(0x0600, 0x06FF), (0x0750, 0x077F)]),
        ("hebrew", &[(0x0590, 0x05FF)]),
        ("thai", &[(0x0E00, 0x0E7F)]),
        ("devanagari", &[(0x0900, 0x097F)]),
        ("latin", &[(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF)]),
    ];
    let mut counts = [0usize; 9];
    for c in text.chars().take(20000) {
        let cp = c as u32;
        if let Some(i) = RANGES.iter().position(|(_, spans)| spans.iter().any(|(a, b)| (*a..=*b).contains(&cp))) {
            counts[i] += 1;
        }
    }
    // max() keeps the first of equal counts, like Python's max over the dict
    let mut best = 0usize;
    for i in 1..counts.len() {
        if counts[i] > counts[best] {
            best = i;
        }
    }
    if counts[best] == 0 {
        "other"
    } else {
        RANGES[best].0
    }
}

const DEFAULT_WC_MULTIPLIERS: &[(&str, f64)] = &[
    ("english", 1.0),
    ("spanish", 1.10),
    ("french", 1.10),
    ("german", 1.05),
    ("italian", 1.05),
    ("portuguese", 1.10),
    ("russian", 1.15),
    ("arabic", 1.15),
    ("hindi", 1.10),
    ("turkish", 1.05),
    ("chinese", 2.50),
    ("chinese (simplified)", 2.50),
    ("chinese (traditional)", 2.50),
    ("japanese", 2.20),
    ("korean", 2.30),
    ("hebrew", 1.05),
    ("thai", 1.10),
    ("other", 1.0),
];

/// `_normalize_lang_for_multiplier`.
fn normalize_lang_for_multiplier(lang: &str) -> String {
    let s = lang.trim().to_lowercase();
    if s.is_empty() {
        return "english".into();
    }
    if s.contains("chinese") {
        if s.contains("traditional") || s.contains("zh-tw") || s.contains("tw") {
            return "chinese (traditional)".into();
        }
        if s.contains("simplified") || s.contains("zh-cn") || s.contains("cn") {
            return "chinese (simplified)".into();
        }
        return "chinese".into();
    }
    static PAREN: OnceLock<Regex> = OnceLock::new();
    let s = PAREN.get_or_init(|| Regex::new(r"\s*\(.*?\)\s*").unwrap()).replace_all(&s, "").into_owned();
    let s = s.split(['-', '_']).next().unwrap_or("").to_string();
    match s.as_str() {
        "en" => "english".into(),
        "es" => "spanish".into(),
        "fr" => "french".into(),
        "de" => "german".into(),
        "pt" => "portuguese".into(),
        "it" => "italian".into(),
        "ru" => "russian".into(),
        "ja" => "japanese".into(),
        "ko" => "korean".into(),
        "zh" => "chinese".into(),
        "zhcn" => "chinese (simplified)".into(),
        "zhtw" => "chinese (traditional)".into(),
        _ => s,
    }
}

impl QaCheckSettings {
    /// The multipliers in effect: the recommended defaults when "Auto" is on, otherwise the
    /// user's values over the defaults (the QA Scanner saves the defaults when Auto is on).
    pub fn multipliers(&self) -> HashMap<String, f64> {
        let mut m: HashMap<String, f64> =
            DEFAULT_WC_MULTIPLIERS.iter().map(|(k, v)| (k.to_string(), *v)).collect();
        if !self.use_auto_multipliers {
            for (k, v) in &self.word_count_multipliers {
                m.insert(k.clone(), *v);
            }
        }
        m
    }

    /// `_get_wc_multiplier`: source language > script hint > CJK heuristic > target language.
    pub fn wc_multiplier(&self, script_hint: &str, is_cjk: bool) -> f64 {
        let mults = self.multipliers();
        let pick = |lang: &str| -> Option<f64> {
            if lang.trim().is_empty() || lang.trim().eq_ignore_ascii_case("auto") {
                return None;
            }
            mults.get(&normalize_lang_for_multiplier(lang)).copied().filter(|m| *m != 0.0)
        };
        if let Some(m) = pick(&self.source_language) {
            return m;
        }
        if let Some(m) = pick(script_hint) {
            return m;
        }
        if is_cjk {
            for c in ["chinese", "japanese", "korean"] {
                if let Some(m) = mults.get(c) {
                    return *m;
                }
            }
            return mults.get("other").copied().unwrap_or(1.0);
        }
        if let Some(m) = pick(&self.target_language) {
            return m;
        }
        mults.get("other").copied().unwrap_or(1.0)
    }
}

/// The word-count ratio check (`cross_reference_word_counts`, or the text-file branch when
/// `text_file_mode` is on). `small_file_threshold` is the shared small-file word threshold
/// (`min_duplicate_word_count`). Returns the `word_count_mismatch` issue code when flagged.
pub fn word_count_issue(
    s: &QaCheckSettings,
    source_html: &str,
    translated_raw_text: &str,
    small_file_threshold: usize,
) -> Option<String> {
    if source_html.trim().is_empty() || count_small_file_words(translated_raw_text) < 2 {
        return None;
    }
    let source_text = if is_html(source_html) { text_strip_concat(source_html) } else { source_html.to_string() };
    // extract_epub_word_counts skips source files shorter than min_file_length
    if source_text.chars().count() < s.min_file_length {
        return None;
    }
    let script = detect_dominant_script(&source_text);
    let is_cjk = matches!(script, "cjk" | "japanese" | "korean");
    let original_wc = if s.counting_mode == "word" {
        if is_cjk {
            count_cjk_words(&source_text)
        } else {
            count_words(&source_text)
        }
    } else {
        count_for_mode(&source_text, &s.counting_mode)
    };
    let original_small_wc = count_small_file_words(&source_text);
    let translated_wc = count_for_mode(translated_raw_text, &s.counting_mode);
    if small_file_threshold > 0 && original_small_wc < small_file_threshold {
        return None;
    }
    if original_wc < 5 && translated_wc < 2 {
        return None;
    }
    let ratio = translated_wc as f64 / original_wc.max(1) as f64;
    let multiplier = s.wc_multiplier(script, is_cjk);
    let ratio_norm = ratio / multiplier.max(0.01);
    let (mut min_cjk, mut max_cjk, mut min_other, mut max_other) = (0.6, 2.0, 0.7, 1.5);
    if let Some(v) = s.word_count_min_ratio {
        min_cjk = v;
        min_other = v;
    }
    if let Some(v) = s.word_count_max_ratio {
        max_cjk = v;
        max_other = v;
    }
    let (mut min_ratio, mut max_ratio) = if is_cjk { (min_cjk, max_cjk) } else { (min_other, max_other) };
    // the EPUB branch relaxes the bounds for short source chapters
    if !s.text_file_mode && original_wc < 500 {
        if original_wc < 20 {
            min_ratio = 0.0;
            max_ratio = 10.0;
        } else if original_wc < 100 {
            min_ratio = 0.3;
            max_ratio = 4.0;
        } else {
            min_ratio = 0.5;
            max_ratio = 3.0;
        }
    }
    if (min_ratio..=max_ratio).contains(&ratio_norm) {
        return None;
    }
    Some(format!(
        "word_count_mismatch: translated={ratio:.2}x source (expected\u{2248}{multiplier:.2}x, normalized={ratio_norm:.2}, counts: src={original_wc}, dst={translated_wc}, thresholds: min={}, max={})",
        py_float(min_ratio),
        py_float(max_ratio)
    ))
}

// ---------------------------------------------------------------------------
// Translation artifacts and LLM token issues
// ---------------------------------------------------------------------------

fn artifact_res() -> &'static Vec<(&'static str, Regex)> {
    static RE: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    RE.get_or_init(|| {
        vec![
            ("translation_failed_marker", Regex::new(r"\[TRANSLATION FAILED\]").unwrap()),
            (
                "machine_translation",
                Regex::new(r"(?i)MTL note|TN:|Translator:|T/N:|TL note:|Translator's note:").unwrap(),
            ),
            ("encoding_issues", Regex::new("[\u{fffd}\u{25a1}\u{25c7}]{2,}").unwrap()),
            ("repeated_watermarks", Regex::new(r"(?i)\[[\w\s]+\.(?:com|net|org)\]").unwrap()),
            (
                "chapter_continuation",
                Regex::new(r"(?im)(?:^|\n|\[|\*{2,}|-{2,}|note:|TN:)\s*(?:continued from previous|continuation of chapter|continues? in next)").unwrap(),
            ),
            (
                "split_indicators",
                Regex::new(r#"(?is)split\s+\d+\s+of\s+\d+|chunk\s+\d+\s+of\s+\d+|section\s+\d+/\d+|id\s*=\s*["']split-\d+["']|id\s*=\s*split-\d+|&lt;h1[^&]*split-\d+[^&]*&gt;"#).unwrap(),
            ),
            (
                "api_response_unavailable",
                Regex::new(r"(?i)\[AI RESPONSE UNAVAILABLE\]|\[TRANSLATION FAILED - ORIGINAL TEXT PRESERVED\]|\[IMAGE TRANSLATION FAILED\]").unwrap(),
            ),
            (
                "glossary_leakage_csv",
                Regex::new(r"(?i)(?:type|raw_name|translated_name|gender|description)\s*,\s*(?:type|raw_name|translated_name|gender|description)").unwrap(),
            ),
            (
                "glossary_leakage_json",
                Regex::new(r#"(?i)"(?:type|raw_name|translated_name|gender|description)"\s*:\s*"[^"]+"\s*,?\s*"(?:type|raw_name|translated_name|gender|description)""#).unwrap(),
            ),
        ]
    })
}

/// `(\[site.com\])\s*\1{2,}`: a watermark followed by the same watermark at least twice more.
fn repeated_watermarks(text: &str) -> Vec<String> {
    let (_, re) = &artifact_res()[3];
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(m) = re.find_at(text, from) {
        let tok = m.as_str();
        let mut pos = m.end();
        pos += text[pos..].len() - text[pos..].trim_start().len();
        let mut reps = 0usize;
        while text[pos..].starts_with(tok) {
            reps += 1;
            pos += tok.len();
        }
        if reps >= 2 {
            out.push(tok.to_string());
            from = pos;
        } else {
            from = m.end();
        }
    }
    out
}

struct Artifact {
    kind: &'static str,
    count: usize,
    examples: Vec<String>,
}

fn dedup_examples(found: &[String], n: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    found.iter().filter(|x| seen.insert(x.as_str())).take(n).cloned().collect()
}

/// `detect_translation_artifacts` on the chapter text.
fn detect_translation_artifacts(text: &str) -> Vec<Artifact> {
    let mut out = Vec::new();
    for &(kind, ref re) in artifact_res() {
        let found: Vec<String> = if kind == "repeated_watermarks" {
            repeated_watermarks(text)
        } else {
            re.find_iter(text).map(|m| m.as_str().trim().to_string()).collect()
        };
        if !found.is_empty() {
            out.push(Artifact { kind, count: found.len(), examples: dedup_examples(&found, 3) });
        }
    }
    out
}

fn with_more(mut text: String, count: usize) -> String {
    if count > 1 {
        text.push_str(&format!(" (+{} more)", count - 1));
    }
    text
}

/// The artifact issue codes of the `scan_html_folder` issue pass.
fn artifact_issues(artifacts: &[Artifact], raw_text: &str, encoding: bool) -> Vec<FileIssue> {
    let mut out = Vec::new();
    for a in artifacts {
        let first = a.examples.first().cloned().unwrap_or_default();
        match a.kind {
            "translation_failed_marker" => {
                if raw_text.trim().chars().count() < 50 {
                    out.push(issue("translation_artifacts", "translation_failed_marker_found"));
                }
            }
            "machine_translation" => out.push(issue(
                "translation_artifacts",
                with_more(format!("machine_translation_marker: '{}'", head_chars(&first, 40)), a.count),
            )),
            "encoding_issues" => {
                if encoding {
                    out.push(issue(
                        "encoding",
                        with_more(format!("encoding_issues: '{}'", head_chars(&first, 20)), a.count),
                    ));
                }
            }
            "repeated_watermarks" => out.push(issue(
                "translation_artifacts",
                with_more(format!("repeated_watermark: '{}'", head_chars(&first, 40)), a.count),
            )),
            "api_response_unavailable" => out.push(issue(
                "translation_artifacts",
                with_more(format!("api_unavailable: '{}'", head_chars(&first, 40)), a.count),
            )),
            "chapter_continuation" => out.push(issue(
                "translation_artifacts",
                with_more(format!("chapter_continuation: '{}'", head_chars(&first, 40)), a.count),
            )),
            "split_indicators" => out.push(issue(
                "translation_artifacts",
                with_more(format!("split_indicator: '{}'", head_chars(&first, 40)), a.count),
            )),
            "empty_attribute_tags" => {
                for ex in &a.examples {
                    let display = if ex.chars().count() > 60 { format!("{}...", head_chars(ex, 60)) } else { ex.clone() };
                    out.push(issue("llm_token", format!("LLM_token_issue: '{display}'")));
                }
            }
            kind if kind.contains("glossary_") => out.push(issue(
                "translation_artifacts",
                with_more(format!("glossary_{kind}: '{}'", head_chars(&first, 40)), a.count),
            )),
            _ => {}
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Images, punctuation, quotation marks
// ---------------------------------------------------------------------------

fn img_srcs(html: &str) -> Vec<String> {
    static IMG: OnceLock<Regex> = OnceLock::new();
    static SRC: OnceLock<Regex> = OnceLock::new();
    let img = IMG.get_or_init(|| Regex::new(r"(?is)<img\b[^>]*>").unwrap());
    let src = SRC.get_or_init(|| Regex::new(r#"(?is)\bsrc\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))"#).unwrap());
    img.find_iter(html)
        .map(|m| {
            src.captures(m.as_str())
                .and_then(|c| c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3)))
                .map(|x| x.as_str().to_string())
                .unwrap_or_default()
        })
        .collect()
}

/// `is_interactive_image_src`: Interactive Images are added after translation and not counted.
fn is_interactive_image_src(src: &str) -> bool {
    let value = src.split('?').next().unwrap_or("").split('#').next().unwrap_or("").replace('\\', "/");
    if value.is_empty() || value.starts_with("data:") {
        return false;
    }
    let parts: Vec<&str> = value.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if parts.len() > 1 && parts[..parts.len() - 1].iter().any(|p| p.eq_ignore_ascii_case("Interactive_Images")) {
        return true;
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?i)^Glossarion_ch\d+_\d+\.(png|jpe?g|webp|gif)$").unwrap());
    parts.last().map(|p| re.is_match(p)).unwrap_or(false)
}

/// `_normalize_preserved_reference(image=True)`: the casefolded basename of an image path.
fn normalize_image_ref(src: &str) -> String {
    let r = unescape(src).trim().replace('\\', "/");
    if r.is_empty() {
        return String::new();
    }
    if r.to_ascii_lowercase().starts_with("data:") {
        return format!("data:{}", r.len());
    }
    static SCHEME: OnceLock<Regex> = OnceLock::new();
    if SCHEME.get_or_init(|| Regex::new(r"(?i)^[a-z][a-z0-9+.-]*://").unwrap()).is_match(&r) {
        return r;
    }
    let path = r.split('#').next().unwrap_or("").split('?').next().unwrap_or("");
    let base = path.rsplit('/').next().unwrap_or("").to_lowercase();
    if base.is_empty() {
        r.to_lowercase()
    } else {
        base
    }
}

/// `detect_missing_images`: fewer, more, or different `<img>` references than the source.
pub fn image_issues(source_html: &str, translated_html: &str) -> Vec<FileIssue> {
    let orig = img_srcs(source_html);
    if orig.is_empty() {
        return Vec::new();
    }
    let trans: Vec<String> = img_srcs(translated_html).into_iter().filter(|s| !is_interactive_image_src(s)).collect();
    let (o, t) = (orig.len(), trans.len());
    let mut out = Vec::new();
    if t < o {
        out.push(issue("missing_image", format!("missing_images_{}_lost_({t}/{o})", o - t)));
    } else if t > o {
        out.push(issue("missing_image", format!("extra_images_{}_added_({t}/{o})", t - o)));
    }
    if t == o {
        let mut src_refs: BTreeMap<String, i64> = BTreeMap::new();
        for r in orig.iter().map(|s| normalize_image_ref(s)).filter(|r| !r.is_empty()) {
            *src_refs.entry(r).or_default() += 1;
        }
        let mut out_refs: BTreeMap<String, i64> = BTreeMap::new();
        for r in trans.iter().map(|s| normalize_image_ref(s)).filter(|r| !r.is_empty()) {
            *out_refs.entry(r).or_default() += 1;
        }
        let missing: i64 = src_refs.iter().map(|(k, v)| (v - out_refs.get(k).copied().unwrap_or(0)).max(0)).sum();
        let unexpected: i64 = out_refs.iter().map(|(k, v)| (v - src_refs.get(k).copied().unwrap_or(0)).max(0)).sum();
        if missing > 0 || unexpected > 0 {
            out.push(issue("missing_image", format!("changed_image_references_{}_found", missing.max(unexpected))));
        }
    }
    out
}

/// `detect_punctuation_mismatch` for `?` and `!` (only for sources that have either).
pub fn punctuation_issues(s: &QaCheckSettings, source_html: &str, translated_content: &str, raw: &str) -> Vec<FileIssue> {
    let src = visible_text(source_html, "");
    let (oq, oe) = (src.matches('?').count(), src.matches('!').count());
    if oq == 0 && oe == 0 {
        return Vec::new();
    }
    let tr = if has_non_visible_tags(translated_content) { visible_text(translated_content, "") } else { raw.to_string() };
    let (tq, te) = (tr.matches('?').count(), tr.matches('!').count());
    let threshold = s.punctuation_loss_threshold / 100.0;
    let excess_threshold = s.excess_punctuation_threshold / 100.0;
    let mut out = Vec::new();
    for (sym, o, t) in [('?', oq, tq), ('!', oe, te)] {
        if o > 0 {
            let loss = 1.0 - t as f64 / o as f64;
            if loss > threshold {
                out.push(issue("punctuation", format!("{sym}_punctuation_{}%_lost_({t}/{o})", (loss * 100.0) as i64)));
            }
        }
        if s.flag_excess_punctuation && t > o {
            let excess = t - o;
            if excess as f64 / o.max(1) as f64 > excess_threshold {
                out.push(issue("punctuation", format!("{sym}_punctuation_+{excess}_excess_({t}/{o})")));
            }
        }
    }
    // Python reports question-mark loss, question excess, exclamation loss, exclamation excess
    out
}

const EXPLICIT_QUOTES: &str = "\"'\u{201c}\u{201d}\u{201e}\u{201f}\u{2018}\u{2019}\u{201a}\u{201b}\u{ab}\u{bb}\u{2039}\u{203a}\u{3008}\u{3009}\u{300a}\u{300b}\u{300c}\u{300d}\u{300e}\u{300f}\u{301d}\u{301e}\u{301f}\u{fe41}\u{fe42}\u{fe43}\u{fe44}\u{ff02}\u{ff07}";
/// Initial/final quote punctuation (Unicode Pi/Pf) outside the explicit list.
const PI_PF_EXTRA: &str = "\u{2e02}\u{2e03}\u{2e04}\u{2e05}\u{2e09}\u{2e0a}\u{2e0c}\u{2e0d}\u{2e1c}\u{2e1d}\u{2e20}\u{2e21}";
const APOSTROPHE_LIKE: &str = "'\u{2018}\u{2019}\u{ff07}";

fn normalize_quotation_entities(text: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?i)&(?:#x|x)39;").unwrap());
    unescape(&re.replace_all(text, "'"))
}

/// `(?<!\w)Q[^Q\r\n]+?Q(?!\w)` spans for a quote character `q`.
fn stylistic_spans(chars: &[char], q: char) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == q && (i == 0 || !is_word_char(chars[i - 1])) {
            let mut j = i + 1;
            while j < chars.len() && chars[j] != q && chars[j] != '\r' && chars[j] != '\n' {
                j += 1;
            }
            if j < chars.len() && chars[j] == q && j > i + 1 && (j + 1 >= chars.len() || !is_word_char(chars[j + 1])) {
                out.push((i, j));
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// `_count_quotation_marks`: quotation delimiters, ignoring apostrophes inside words.
pub fn count_quotation_marks(text: &str, skip_stylistic: bool, square_brackets: bool) -> usize {
    let decoded: Vec<char> = normalize_quotation_entities(text).chars().collect();
    let mut skipped: HashSet<usize> = HashSet::new();
    if skip_stylistic {
        for q in ['\'', '"'] {
            for (a, b) in stylistic_spans(&decoded, q) {
                skipped.insert(a);
                skipped.insert(b);
            }
        }
        // \b[A-Za-z]{2,}['’](?=\s|[.,;:!?)}\]]|$): trailing possessive apostrophes
        let mut i = 0usize;
        while i < decoded.len() {
            if decoded[i].is_ascii_alphabetic() && (i == 0 || !is_word_char(decoded[i - 1])) {
                let mut k = i;
                while k < decoded.len() && decoded[k].is_ascii_alphabetic() {
                    k += 1;
                }
                if k - i >= 2
                    && k < decoded.len()
                    && matches!(decoded[k], '\'' | '\u{2019}')
                    && (k + 1 >= decoded.len()
                        || decoded[k + 1].is_whitespace()
                        || ".,;:!?)}]".contains(decoded[k + 1]))
                {
                    let keep = decoded[k] == '\u{2019}' && {
                        let line_start = decoded[..k].iter().rposition(|c| *c == '\n').map(|p| p + 1).unwrap_or(0);
                        decoded[line_start..k].contains(&'\u{2018}')
                    };
                    if !keep {
                        skipped.insert(k);
                    }
                }
                i = k.max(i + 1);
                continue;
            }
            i += 1;
        }
    }
    let mut count = 0usize;
    for (i, &c) in decoded.iter().enumerate() {
        let square = square_brackets && (c == '[' || c == ']');
        if !square && !EXPLICIT_QUOTES.contains(c) && !PI_PF_EXTRA.contains(c) {
            continue;
        }
        if skipped.contains(&i) {
            continue;
        }
        if APOSTROPHE_LIKE.contains(c) {
            let prev = if i > 0 { decoded[i - 1] } else { ' ' };
            let next = decoded.get(i + 1).copied().unwrap_or(' ');
            if prev.is_alphanumeric() && next.is_alphanumeric() {
                continue;
            }
        }
        count += 1;
    }
    count
}

/// The `<p>`/`<li>` texts of a document, in order (`soup.find_all(['p', 'li'])`).
fn paragraph_unit_texts(html: &str, separator: &str) -> Vec<String> {
    static OPEN: OnceLock<Regex> = OnceLock::new();
    let open = OPEN.get_or_init(|| Regex::new(r"(?is)<(p|li)\b[^>]*>").unwrap());
    let lc = html.to_ascii_lowercase();
    let mut out = Vec::new();
    for c in open.captures_iter(html) {
        let m = c.get(0).unwrap();
        if html[..m.end()].ends_with("/>") {
            out.push(String::new());
            continue;
        }
        let close = format!("</{}", c[1].to_ascii_lowercase());
        let inner_end = lc[m.end()..].find(&close).map(|p| m.end() + p).unwrap_or(html.len());
        out.push(text_nodes(&html[m.end()..inner_end]).join(separator));
    }
    out
}

const DIRECTIONAL_PAIRS: &[(char, char)] = &[
    ('\u{201c}', '\u{201d}'),
    ('\u{2018}', '\u{2019}'),
    ('\u{300c}', '\u{300d}'),
    ('\u{300e}', '\u{300f}'),
    ('\u{ab}', '\u{bb}'),
    ('\u{2039}', '\u{203a}'),
    ('\u{3008}', '\u{3009}'),
    ('\u{300a}', '\u{300b}'),
];

/// `_missing_ending_quotation_paragraphs`: (1-based paragraph index, text) of `<p>`/`<li>`
/// units whose straight, directional or CJK quotation is never closed.
pub fn missing_ending_quotations(
    html: &str,
    allow_plain_text: bool,
    square_brackets: bool,
    ignore_consecutive: bool,
) -> Vec<(usize, String)> {
    static HEX: OnceLock<Regex> = OnceLock::new();
    let hex = HEX.get_or_init(|| Regex::new(r"(?i)&(?:#x|x)39;").unwrap());
    let normalized = hex.replace_all(html, "'");
    let body = non_visible_re().replace_all(&normalized, "");
    let mut units = paragraph_unit_texts(&body, "");
    if units.is_empty() && allow_plain_text && !is_html(&body) {
        units = vec![unescape(&body)];
    }
    let mut missing: Vec<(usize, String)> = Vec::new();
    for (n, text) in units.iter().enumerate() {
        let mut absent = text.matches('"').count() % 2 == 1;
        let decoded: Vec<char> = normalize_quotation_entities(text).chars().collect();
        let mut pairs: Vec<(char, char)> = DIRECTIONAL_PAIRS.to_vec();
        if square_brackets {
            pairs.push(('[', ']'));
        }
        for (open, close) in pairs {
            let (mut o, mut c) = (0usize, 0usize);
            for (i, &ch) in decoded.iter().enumerate() {
                if ch != open && ch != close {
                    continue;
                }
                if APOSTROPHE_LIKE.contains(ch) {
                    let prev = if i > 0 { decoded[i - 1] } else { ' ' };
                    let next = decoded.get(i + 1).copied().unwrap_or(' ');
                    if prev.is_alphanumeric() && next.is_alphanumeric() {
                        continue;
                    }
                }
                if ch == open {
                    o += 1;
                } else {
                    c += 1;
                }
            }
            if o > c {
                absent = true;
            }
        }
        if absent {
            missing.push((n + 1, text.trim().to_string()));
        }
    }
    if ignore_consecutive && missing.len() > 1 {
        let idx: HashSet<usize> = missing.iter().map(|(i, _)| *i).collect();
        missing.retain(|(i, _)| !idx.contains(&(i + 1)) && !(*i > 1 && idx.contains(&(i - 1))));
    }
    missing
}

/// The quotation checks: unclosed quotations per paragraph, then the source/translation count.
pub fn quotation_issues(s: &QaCheckSettings, source_html: &str, translated_content: &str, output_file: &str) -> Vec<FileIssue> {
    let has_source = !source_html.trim().is_empty();
    if !(s.only_check_incomplete_quotations || has_source) || !(s.text_file_mode || is_html_like_file(output_file)) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (index, text) in missing_ending_quotations(
        translated_content,
        s.text_file_mode,
        s.include_square_brackets_as_quotations,
        s.ignore_consecutive_missing_quotations,
    ) {
        let mut example = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if example.chars().count() > 160 {
            example = format!("{}...", head_chars(&example, 157).trim_end());
        }
        let code = format!("missing_ending_quotation_p{index}");
        out.push(issue("quotation", if example.is_empty() { code } else { format!("{code}: {example}") }));
    }
    if !s.only_check_incomplete_quotations && has_source {
        let quotation_text = |html: &str| {
            static HEX: OnceLock<Regex> = OnceLock::new();
            let hex = HEX.get_or_init(|| Regex::new(r"(?i)&(?:#x|x)39;").unwrap());
            visible_text(&hex.replace_all(html, "'"), "\n")
        };
        let o = count_quotation_marks(
            &quotation_text(source_html),
            s.skip_stylistic_single_quotes,
            s.include_square_brackets_as_quotations,
        );
        let t = count_quotation_marks(
            &quotation_text(translated_content),
            s.skip_stylistic_single_quotes,
            s.include_square_brackets_as_quotations,
        );
        if t != o && !(s.ignore_excess_quotation_marks && t > o) {
            let direction = if t < o { "missing" } else { "excess" };
            out.push(issue("quotation", format!("quotation_marks_{}_{direction}_({t}/{o})", o.abs_diff(t))));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// HTML structure, headers, SDLXLIFF tag counts
// ---------------------------------------------------------------------------

const VOID_TAGS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
];

/// `_count_unwrapped_text_chars`: visible text directly inside `<body>` (outside any element).
fn unwrapped_text_chars(html: &str) -> Option<usize> {
    static BODY: OnceLock<Regex> = OnceLock::new();
    static TAG: OnceLock<Regex> = OnceLock::new();
    let body_re = BODY.get_or_init(|| Regex::new(r"(?is)<body\b[^>]*>").unwrap());
    let tag_re = TAG.get_or_init(|| {
        Regex::new(r"(?is)<!--.*?-->|<!\[CDATA\[.*?\]\]>|<[!?][^>]*>|<(/?)([A-Za-z][A-Za-z0-9:_-]*)[^>]*?(/?)>").unwrap()
    });
    let start = body_re.find(html)?.end();
    let inner = &html[start..];
    let mut depth = 0i64;
    let mut total = 0usize;
    let mut last = 0usize;
    for c in tag_re.captures_iter(inner) {
        let m = c.get(0).unwrap();
        if depth == 0 {
            total += unescape(&inner[last..m.start()]).trim().chars().count();
        }
        last = m.end();
        let Some(name) = c.get(2) else { continue };
        let name = name.as_str().to_ascii_lowercase();
        if &c[1] == "/" {
            if name == "body" {
                return Some(total);
            }
            depth = (depth - 1).max(0);
        } else if &c[3] != "/" && !VOID_TAGS.contains(&name.as_str()) {
            depth += 1;
        }
    }
    if depth == 0 {
        total += unescape(&inner[last..]).trim().chars().count();
    }
    Some(total)
}

/// `check_html_structure_issues` (body-tag, header and nesting checks belong to other settings
/// and stay off): the issue codes the scanner reports for an HTML file.
pub fn html_structure_issues(content: &str, translated_small_wc: usize) -> Vec<FileIssue> {
    let mut issues: Vec<&'static str> = Vec::new();
    if content.trim().is_empty() || !content.contains('<') || !content.contains('>') {
        issues.push("missing_html_structure");
    } else {
        if unwrapped_text_chars(content).map(|n| n > 100).unwrap_or(false) {
            issues.push("unwrapped_text_content");
        }
        if is_malformed(content) {
            issues.push("malformed_html");
        }
        static OPEN_TAGS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
        let open_tags = OPEN_TAGS.get_or_init(|| {
            ["html", "p", "div", "span", "ul", "ol", "li"]
                .into_iter()
                .map(|tag| (tag, Regex::new(&format!(r"<{tag}(?:\s[^>]*)?>")).unwrap()))
                .collect()
        });
        let lc = content.to_ascii_lowercase();
        let mut unclosed = false;
        for (tag, open_re) in open_tags {
            let tag = *tag;
            let open = open_re.find_iter(&lc).count();
            let close = lc.matches(&format!("</{tag}>")).count();
            let allowed = if matches!(tag, "ul" | "ol" | "li") { 0 } else { 2 };
            if (open > 0 || close > 0) && open.abs_diff(close) > allowed {
                unclosed = true;
            }
        }
        if unclosed {
            issues.push("unclosed_html_tags");
        }
        let html_open = open_tags[0].1.is_match(&lc) || lc.contains("<html>");
        let html_close = lc.contains("</html>");
        if html_open != html_close {
            issues.push("incomplete_html_structure");
        }
        if html_open && !html_close && !issues.contains(&"unclosed_html_tags") {
            issues.push("unclosed_html_tags");
        }
    }
    // essentially empty wrapper files are not reported for missing structure alone
    if translated_small_wc < 10 && issues == ["missing_html_structure"] {
        return Vec::new();
    }
    issues
        .into_iter()
        .map(|i| issue("html_structure", if i == "missing_html_structure" { "missing_html_tag" } else { i }))
        .collect()
}

fn is_malformed(content: &str) -> bool {
    static TAG_START: OnceLock<Regex> = OnceLock::new();
    static QUOTE_AFTER: OnceLock<Regex> = OnceLock::new();
    static LINE_END: OnceLock<Regex> = OnceLock::new();
    static ORPHAN: OnceLock<Regex> = OnceLock::new();
    // <tag with no `>` anywhere after it, followed by a word character or quote
    let tag_start = TAG_START.get_or_init(|| Regex::new(r"<[A-Za-z]").unwrap());
    let last_gt = content.rfind('>');
    for m in tag_start.find_iter(content) {
        if last_gt.map(|g| g > m.start()).unwrap_or(false) {
            continue;
        }
        if content[m.end()..].chars().any(|c| c == '"' || is_word_char(c)) {
            return true;
        }
    }
    // <p" or <div' (a quote right after the tag name)
    if QUOTE_AFTER.get_or_init(|| Regex::new(r#"<[A-Za-z]+["']"#).unwrap()).is_match(content) {
        return true;
    }
    // <p|div|span|a|img|hN, then text that reaches a line end before any `>`
    let line_end = LINE_END.get_or_init(|| Regex::new(r"(?i)<(?:p|div|span|a|img|h[1-6])").unwrap());
    for m in line_end.find_iter(content) {
        let rest = &content[m.end()..];
        let after_ws = rest.trim_start();
        let Some(first) = after_ws.chars().next() else { continue };
        if first == '>' {
            continue;
        }
        let tail = &after_ws[first.len_utf8()..];
        match tail.find(['>', '\n']) {
            None => return true,
            Some(p) if tail.as_bytes()[p] == b'\n' => return true,
            _ => {}
        }
    }
    // orphaned closing brackets like ` p>` (not followed by a word character)
    let orphan = ORPHAN.get_or_init(|| {
        Regex::new(r"(?im)(?:^|\s)(?:p|div|span|a|img|h1|h2|h3|h4|h5|h6|ul|ol|li|table|tr|td|th|form|input|button|nav|header|footer|section|article|aside|main)>").unwrap()
    });
    orphan.find_iter(content).any(|m| !content[m.end()..].chars().next().map(is_word_char).unwrap_or(false))
}

fn header_count(html: &str) -> usize {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)<h[1-6](?:\s[^>]*)?/?>").unwrap()).find_iter(html).count()
}

/// `detect_multiple_headers` against the source allowance: more h1-h6 than `max(1, source)`.
pub fn multiple_headers_issue(source_html: &str, content: &str) -> Option<FileIssue> {
    let n = header_count(content);
    let flagged = if source_html.trim().is_empty() { n >= 2 } else { n > header_count(source_html).max(1) };
    flagged.then(|| issue("headers", format!("multiple_headers_{n}_found")))
}

/// `_count_beautifulsoup_review_tags`: non-empty h1-h6 / p / li units (and `<hr>` as p).
pub fn review_tag_counts(html: &str) -> BTreeMap<String, usize> {
    static OPEN: OnceLock<Regex> = OnceLock::new();
    let open = OPEN.get_or_init(|| Regex::new(r"(?is)<(h[1-6]|p|li|hr)\b[^>]*>").unwrap());
    let lc = html.to_ascii_lowercase();
    let mut counts = BTreeMap::new();
    for c in open.captures_iter(html) {
        let m = c.get(0).unwrap();
        let name = c[1].to_ascii_lowercase();
        if name == "hr" {
            *counts.entry("p".to_string()).or_insert(0) += 1;
            continue;
        }
        let close = format!("</{name}");
        let end = lc[m.end()..].find(&close).map(|p| m.end() + p).unwrap_or(m.end());
        let text: String = text_nodes(&html[m.end()..end]).join(" ");
        let text: String = text
            .chars()
            .filter(|c| !matches!(*c, '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}' | '\u{2060}'))
            .collect::<String>()
            .replace('\u{a0}', " ");
        if !text.trim().is_empty() {
            *counts.entry(name).or_insert(0) += 1;
        }
    }
    counts
}

/// `_missing_beautifulsoup_tags_issue`: the p + li + h1-h6 count lost or gained beyond the
/// retention threshold / surplus tolerance, for sources with enough paragraphs.
pub fn missing_review_tags_issue(
    source: &BTreeMap<String, usize>,
    output: &BTreeMap<String, usize>,
    retention_threshold: f64,
    surplus_tolerance: f64,
    min_source_paragraph_tags: usize,
) -> Option<String> {
    let get = |m: &BTreeMap<String, usize>, k: &str| m.get(k).copied().unwrap_or(0) as i64;
    if (get(source, "p") + get(source, "li")) < min_source_paragraph_tags as i64 {
        return None;
    }
    let tags = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li"];
    let total_source: i64 = tags.iter().map(|t| get(source, *t)).sum();
    let total_output: i64 = tags.iter().map(|t| get(output, *t)).sum();
    let delta = total_output - total_source;
    if delta == 0 {
        return None;
    }
    if delta < 0 && total_source > 0 && total_output as f64 / total_source as f64 >= retention_threshold.clamp(0.0, 1.0) {
        return None;
    }
    if delta > 0 && total_source > 0 && delta as f64 / total_source as f64 <= surplus_tolerance.clamp(0.0, 1.0) {
        return None;
    }
    Some(format!("missing_tags: {total_source}/{total_output} ({delta:+})"))
}

// ---------------------------------------------------------------------------
// Repetition, spacing, potential truncation
// ---------------------------------------------------------------------------

const DASH_CHARS: &str = "-\u{2013}\u{2014}\u{2015}\u{2e3a}\u{2e3b}\u{fe58}\u{fe63}\u{ff0d}\u{2043}\u{2010}\u{2011}\u{2012}_\u{2501}\u{2500}\u{2550}\u{254c}\u{254d}\u{2504}\u{2505}\u{2508}\u{2509}\u{23af}\u{23e4}\u{ff3f}\u{ff0a}*~\u{ff5e}\u{223c}\u{301c}\u{3161}";

/// `is_dash_separator_line` (Korean dash runs are kept as text).
fn is_dash_separator_line(line: &str) -> bool {
    let stripped = line.trim();
    if stripped.is_empty() {
        return false;
    }
    let korean_dash = |c: char| matches!(c, '\u{3161}' | '\u{2015}' | '\u{2014}' | '\u{2013}' | '-');
    let box_dash = |c: char| matches!(c, '\u{2014}' | '\u{2015}' | '\u{2500}'..='\u{257f}');
    let filler = |c: char| matches!(c, '\u{3161}' | '\u{3163}' | '\u{3164}');
    if stripped.chars().all(korean_dash) || stripped.chars().all(box_dash) || stripped.chars().all(filler) {
        return false;
    }
    stripped.chars().filter(|c| !c.is_whitespace()).all(|c| DASH_CHARS.contains(c))
}

fn filter_dash_lines(text: &str) -> String {
    text.split('\n').filter(|l| !is_dash_separator_line(l)).collect::<Vec<_>>().join("\n")
}

/// `_repeating_sentence_counts`: counts of sentences repeated at least `min_repeats` times.
fn repeating_sentence_counts(text: &str, min_repeats: usize, min_len: usize, ignore_reporting_verbs: bool) -> Vec<usize> {
    static SPLIT: OnceLock<Regex> = OnceLock::new();
    let split = SPLIT.get_or_init(|| Regex::new("[.!?\u{3002}\u{ff01}\u{ff1f}]+|\n+").unwrap());
    let filtered = filter_dash_lines(text);
    let mut sentences: Vec<String> = Vec::new();
    for s in split.split(&filtered) {
        let normalized = s.split_whitespace().collect::<Vec<_>>().join(" ");
        if normalized.chars().count() >= min_len {
            sentences.push(normalized.chars().filter(|c| !c.is_whitespace()).collect());
        }
    }
    if sentences.len() < min_repeats {
        return Vec::new();
    }
    let mut order: Vec<String> = Vec::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for s in sentences {
        let e = counts.entry(s.clone()).or_insert(0);
        if *e == 0 {
            order.push(s);
        }
        *e += 1;
    }
    let mut out: Vec<usize> = order
        .iter()
        .filter(|s| counts[*s] >= min_repeats)
        .filter(|s| {
            let lc = s.to_lowercase();
            !(ignore_reporting_verbs && ["said", "asked", "replied", "thought"].iter().any(|v| lc.contains(v)))
        })
        .map(|s| counts[s])
        .collect();
    out.sort_by(|a, b| b.cmp(a));
    out
}

/// `has_repeating_sentences`: translated repetition beyond what the source chapter repeats.
pub fn has_repeating_sentences(text: &str, source_text: &str) -> bool {
    let translated = repeating_sentence_counts(text, 10, 51, true);
    if translated.is_empty() {
        return false;
    }
    if source_text.is_empty() {
        return true;
    }
    let source_chars = source_text.chars().filter(|c| !c.is_whitespace()).count();
    let translated_chars = text.chars().filter(|c| !c.is_whitespace()).count().max(1);
    let source_min = ((51 * source_chars / translated_chars) as i64).clamp(10, 21) as usize;
    let mut unmatched = repeating_sentence_counts(source_text, 10, source_min, false);
    for t in translated {
        match unmatched.iter().position(|s| *s >= t) {
            Some(i) => {
                unmatched.remove(i);
            }
            None => return true,
        }
    }
    false
}

/// `has_no_spacing_or_linebreaks`: one long line with almost no spaces.
pub fn has_no_spacing_or_linebreaks(text: &str, min_text_length: usize) -> bool {
    let filtered = filter_dash_lines(text);
    let len = filtered.chars().count();
    if len < min_text_length {
        return false;
    }
    let ratio = filtered.matches(' ').count() as f64 / len.max(1) as f64;
    ratio < 0.01 && !filtered.contains('\n')
}

/// `check_potential_truncation`: the chapter's last sentence lacks ending punctuation. Returns
/// the last ~120 characters when flagged.
pub fn potential_truncation(raw: &str) -> Option<String> {
    let cleaned = raw.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">");
    let cleaned: String = cleaned
        .chars()
        .filter(|c| !matches!(*c, '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{2060}' | '\u{feff}'))
        .map(|c| if c == '\u{a0}' { ' ' } else { c })
        .collect();
    let text = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 10 {
        return None;
    }
    let last_fragment: String = chars[chars.len().saturating_sub(120)..].iter().collect();
    let ending = ".!?\u{2026}\u{3002}\u{ff01}\u{ff1f}\u{2025}\u{22ef}";
    let wrappers = "\"'\u{300c}\u{300d}\u{300e}\u{300f}\u{3010}\u{3011})]\u{3015}\u{3017}\u{3019}\u{301b}\u{bb}\u{203a}\u{201c}\u{201d}\u{2018}\u{2019}*_`";
    let decorative = "\u{2665}\u{2661}\u{2764}\u{fe0f}\u{1f495}\u{2606}\u{2605}\u{266a}\u{266b}\u{266c}~\u{301c}\u{2660}\u{2663}\u{2666}\u{25cb}\u{25cf}\u{25c7}\u{25c6}\u{25b3}\u{25bd}\u{25b2}\u{25bc}^><=";
    let last = *chars.last().unwrap();
    if wrappers.contains(last) || decorative.contains(last) {
        return None;
    }
    let mut idx = chars.len() as i64 - 1;
    while idx >= 0 && wrappers.contains(chars[idx as usize]) {
        idx -= 1;
    }
    if idx < 0 {
        return Some(last_fragment);
    }
    if ending.contains(chars[idx as usize]) {
        return None;
    }
    static SEP: OnceLock<Regex> = OnceLock::new();
    let sep = SEP.get_or_init(|| Regex::new(r"(?:[-\x{2014}\x{2013}]{3,}|\*{3,}|={3,}|\d)\s*$").unwrap());
    if sep.is_match(&text) {
        return None;
    }
    Some(last_fragment)
}

// ---------------------------------------------------------------------------
// Silent truncation (back-translation comparison)
// ---------------------------------------------------------------------------

/// `_extract_paragraphs`: the `<p>`/`<li>` texts (`get_text(strip=True)`), or blank-line blocks.
fn extract_paragraphs(html: &str) -> Vec<String> {
    let body = non_visible_re().replace_all(html, "");
    static OPEN: OnceLock<Regex> = OnceLock::new();
    let open = OPEN.get_or_init(|| Regex::new(r"(?is)<(p|li)\b[^>]*>").unwrap());
    let lc = body.to_ascii_lowercase();
    let mut paras = Vec::new();
    for c in open.captures_iter(&body) {
        let m = c.get(0).unwrap();
        let close = format!("</{}", c[1].to_ascii_lowercase());
        let end = lc[m.end()..].find(&close).map(|p| m.end() + p).unwrap_or(body.len());
        let t: String = text_nodes(&body[m.end()..end]).iter().map(|s| s.trim()).collect();
        if !t.is_empty() {
            paras.push(t);
        }
    }
    if paras.is_empty() {
        static BLANK: OnceLock<Regex> = OnceLock::new();
        let blank = BLANK.get_or_init(|| Regex::new(r"\n\s*\n").unwrap());
        let text: String = text_nodes(&body).concat();
        paras = blank.split(&text).map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect();
    }
    paras
}

fn build_tail(paras: &[String], min_chars: usize) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let mut total = 0usize;
    for p in paras.iter().rev() {
        parts.push(p);
        total += p.chars().count();
        if total >= min_chars {
            break;
        }
    }
    parts.reverse();
    parts.join("\n")
}

/// The source and translated chapter endings compared by the silent truncation check
/// (`run_silent_truncation_check`): `None` when either side has no paragraphs.
pub fn silent_truncation_tails(source_html: &str, translated_html: &str, min_tail_chars: usize) -> Option<(String, String)> {
    let raw = extract_paragraphs(source_html);
    let trans = extract_paragraphs(translated_html);
    if raw.is_empty() || trans.is_empty() {
        return None;
    }
    Some((build_tail(&raw, min_tail_chars), build_tail(&trans, min_tail_chars)))
}

/// The sentence-embedding comparison of a borderline silent truncation case.
#[derive(Debug, Clone, PartialEq)]
pub enum TailEmbedding {
    /// Cosine similarity of the two tails' sentence embeddings.
    Similarity(f64),
    /// No embedding model (PySide6's `ImportError` branch): the cheap score alone decides.
    Unavailable,
    /// The model is there but the comparison failed (PySide6's other exceptions): not flagged.
    Failed(String),
}

/// The verdict of the silent truncation check for a back-translated source tail: `(flagged,
/// score, details)`. A cheap score (text similarity, keyword overlap, length ratio) decides
/// clear cases; a borderline one asks `embed` for the cosine similarity of the two tails' sentence
/// embeddings (tags removed, as PySide6 encodes them) and is flagged under
/// `truncation_embed_threshold`. Without the model it is judged by the cheap score alone
/// (`cheap_only_fallback`: flagged under 0.5).
pub fn silent_truncation_verdict(
    raw_tail_translated: &str,
    trans_tail: &str,
    s: &QaCheckSettings,
    embed: &mut dyn FnMut(&str, &str) -> TailEmbedding,
) -> (bool, f64, String) {
    static TAG: OnceLock<Regex> = OnceLock::new();
    static KW: OnceLock<Regex> = OnceLock::new();
    let tag = TAG.get_or_init(|| Regex::new(r"<[^>]+>").unwrap());
    let kw = KW.get_or_init(|| Regex::new(r"[a-zA-Z]{3,}").unwrap());
    let raw = tag.replace_all(raw_tail_translated, "").trim().to_string();
    let tr = tag.replace_all(trans_tail, "").trim().to_string();
    let seq = crate::hunter::sequence_ratio(&raw.to_lowercase(), &tr.to_lowercase());
    let raw_lc = raw.to_lowercase();
    let tr_lc = tr.to_lowercase();
    let raw_kw: HashSet<&str> = kw.find_iter(&raw_lc).map(|m| m.as_str()).collect();
    let tr_kw: HashSet<&str> = kw.find_iter(&tr_lc).map(|m| m.as_str()).collect();
    let kw_overlap = if raw_kw.is_empty() { 0.0 } else { raw_kw.intersection(&tr_kw).count() as f64 / raw_kw.len() as f64 };
    let (lr, lt) = (raw.chars().count().max(1) as f64, tr.chars().count().max(1) as f64);
    let len_ratio = lr.min(lt) / lr.max(lt);
    let cheap = 0.4 * seq + 0.35 * kw_overlap + 0.25 * len_ratio;
    if cheap >= s.truncation_borderline_score {
        return (false, cheap, format!("cheap_pass (score={cheap:.2})"));
    }
    if cheap < s.truncation_cheap_threshold && len_ratio < s.truncation_length_threshold {
        return (true, cheap, format!("cheap_fail (score={cheap:.2}, len_ratio={len_ratio:.2})"));
    }
    match embed(&raw, &tr) {
        TailEmbedding::Similarity(sim) if sim < s.truncation_embed_threshold => {
            (true, sim, format!("embed_fail (embed={sim:.2}, cheap={cheap:.2})"))
        }
        TailEmbedding::Similarity(sim) => (false, sim, format!("embed_pass (embed={sim:.2}, cheap={cheap:.2})")),
        TailEmbedding::Unavailable => (cheap < 0.5, cheap, format!("cheap_only_fallback (score={cheap:.2})")),
        TailEmbedding::Failed(e) => (false, cheap, format!("embed_error: {e}")),
    }
}

/// `sklearn.metrics.pairwise.cosine_similarity` of two vectors (0 when either is all zeros).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

// ---------------------------------------------------------------------------
// Foreign characters (filters of `detect_non_english_content`)
// ---------------------------------------------------------------------------

const SCRIPT_RANGES: &[(u32, u32, &str)] = &[
    (0xAC00, 0xD7AF, "Korean"),
    (0x1100, 0x11FF, "Korean"),
    (0x3130, 0x318F, "Korean"),
    (0xA960, 0xA97F, "Korean"),
    (0xD7B0, 0xD7FF, "Korean"),
    (0x3040, 0x309F, "Japanese"),
    (0x30A0, 0x30FF, "Japanese"),
    (0x31F0, 0x31FF, "Japanese"),
    (0xFF65, 0xFF9F, "Japanese"),
    (0x4E00, 0x9FFF, "Chinese"),
    (0x3400, 0x4DBF, "Chinese"),
    (0x20000, 0x2A6DF, "Chinese"),
    (0x2A700, 0x2B73F, "Chinese"),
    (0x0590, 0x05FF, "Hebrew"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0700, 0x074F, "Syriac"),
    (0x0750, 0x077F, "Arabic"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x0400, 0x04FF, "Cyrillic"),
    (0x0500, 0x052F, "Cyrillic"),
];

const LANGUAGE_SCRIPTS: &[(&str, &[&str])] = &[
    ("english", &[]),
    ("spanish", &[]),
    ("french", &[]),
    ("german", &[]),
    ("portuguese", &[]),
    ("italian", &[]),
    ("russian", &["Cyrillic"]),
    ("japanese", &["Japanese", "Chinese"]),
    ("korean", &["Korean"]),
    ("chinese", &["Chinese"]),
    ("arabic", &["Arabic", "Syriac"]),
    ("hebrew", &["Hebrew"]),
    ("thai", &["Thai"]),
];

const LATIN_LANGUAGES: &[&str] = &["english", "spanish", "french", "german", "portuguese", "italian"];

/// `KOREAN_SEPARATOR_CHARS`: always excluded from the foreign-character count.
const SEPARATOR_CHARS: &str = "\u{3161}\u{30fc}\u{3134}\u{2015}\u{2014}\u{2013}\u{ff3b}\u{ff3d}\u{3010}\u{3011}\u{3014}\u{3015}\u{300a}\u{300b}\u{300c}\u{300d}\u{300e}\u{300f}";

/// Punctuation (Unicode P*) inside the script ranges: not evidence of untranslated text.
const SCRIPT_PUNCTUATION: &str = "\u{30a0}\u{30fb}\u{ff65}\u{05be}\u{05c0}\u{05c3}\u{05c6}\u{05f3}\u{05f4}\u{0609}\u{060a}\u{060c}\u{060d}\u{061b}\u{061d}\u{061e}\u{061f}\u{066a}\u{066b}\u{066c}\u{066d}\u{06d4}\u{0700}\u{0701}\u{0702}\u{0703}\u{0704}\u{0705}\u{0706}\u{0707}\u{0708}\u{0709}\u{070a}\u{070b}\u{070c}\u{070d}\u{0e4f}\u{0e5a}\u{0e5b}";

/// `language_script_key` of `src/script_ranges.py`.
fn language_script_key(language: &str) -> Option<&'static [&'static str]> {
    let name = language.trim().to_lowercase();
    LANGUAGE_SCRIPTS
        .iter()
        .find(|(k, _)| *k == name)
        .or_else(|| LANGUAGE_SCRIPTS.iter().find(|(k, _)| name.contains(k)))
        .map(|(_, v)| *v)
}

/// The settings of the foreign-character check, prepared once per scan.
#[derive(Debug, Clone)]
pub struct ForeignFilter {
    allowed: &'static [&'static str],
    latin_target: bool,
    excluded: HashSet<char>,
    emoticons: Vec<Regex>,
    pub exclude_ruby: bool,
}

impl ForeignFilter {
    pub fn new(s: &QaCheckSettings) -> Self {
        let target = s.target_language.trim().to_lowercase();
        let latin_target = LATIN_LANGUAGES.contains(&target.as_str());
        let mut excluded: HashSet<char> = SEPARATOR_CHARS.chars().collect();
        excluded.extend(s.excluded_characters.chars().filter(|c| !c.is_whitespace()));
        if latin_target {
            // Cyrillic lookalikes of Latin o, a, e, c, p, x, y
            excluded.extend("\u{043e}\u{0430}\u{0435}\u{0441}\u{0440}\u{0445}\u{0443}".chars());
        }
        let mut emoticons = Vec::new();
        if s.whitelist_emoticon_patterns {
            let mut seen = HashSet::new();
            let patterns: Vec<&String> = s.emoticon_patterns.iter().filter(|p| !p.is_empty() && seen.insert(p.as_str())).collect();
            if s.emoticon_patterns_are_regex {
                emoticons.extend(patterns.iter().filter_map(|p| Regex::new(p).ok()));
            } else if !patterns.is_empty() {
                let mut sorted = patterns.clone();
                sorted.sort_by_key(|p| std::cmp::Reverse(p.chars().count()));
                let alt = sorted.iter().map(|p| regex::escape(p)).collect::<Vec<_>>().join("|");
                if let Ok(re) = Regex::new(&alt) {
                    emoticons.push(re);
                }
            }
        }
        Self {
            allowed: language_script_key(&target).unwrap_or(&[]),
            latin_target,
            excluded,
            emoticons,
            exclude_ruby: s.exclude_ruby_tags,
        }
    }

    /// `detect_non_english_content`'s script issues for `text` (`check_language=False`): one
    /// `{Script}_text_found_{count}_chars_[{first 5}]` per foreign script, in the order the scripts
    /// first appear, when the total is above `threshold`; empty otherwise.
    pub fn foreign_script_issues(&self, text: &str, threshold: usize) -> Vec<String> {
        let mut scripts: Vec<(&'static str, usize, String)> = Vec::new();
        let mut total = 0usize;
        self.for_each_foreign(text, |c, script| {
            total += 1;
            match scripts.iter_mut().find(|(s, _, _)| *s == script) {
                Some((_, n, ex)) => {
                    *n += 1;
                    if ex.chars().count() < 5 {
                        ex.push(c);
                    }
                }
                None => scripts.push((script, 1, c.to_string())),
            }
        });
        if total <= threshold {
            return Vec::new();
        }
        scripts
            .into_iter()
            .map(|(script, n, ex)| format!("{script}_text_found_{n}_chars_[{ex}]"))
            .collect()
    }

    /// Foreign (non-target-script) letters in `text`: the count and up to 16 examples.
    pub fn foreign_chars(&self, text: &str) -> (usize, String) {
        let mut count = 0usize;
        let mut examples = String::new();
        self.for_each_foreign(text, |c, _| {
            count += 1;
            if examples.chars().count() < 16 {
                examples.push(c);
            }
        });
        (count, examples)
    }

    fn for_each_foreign(&self, text: &str, mut hit: impl FnMut(char, &'static str)) {
        let mut masked = text.to_string();
        for re in &self.emoticons {
            masked = re.replace_all(&masked, |c: &regex::Captures| " ".repeat(c[0].chars().count())).into_owned();
        }
        let chars: Vec<char> = masked.chars().collect();
        for (i, &c) in chars.iter().enumerate() {
            if self.excluded.contains(&c) || c.is_whitespace() || SCRIPT_PUNCTUATION.contains(c) {
                continue;
            }
            // a standalone Cyrillic К reads as a Latin K
            if self.latin_target
                && c == '\u{041a}'
                && !(i > 0 && is_word_char(chars[i - 1]))
                && !chars.get(i + 1).map(|n| is_word_char(*n)).unwrap_or(false)
            {
                continue;
            }
            let cp = c as u32;
            if let Some((_, _, script)) = SCRIPT_RANGES.iter().find(|(a, b, _)| (*a..=*b).contains(&cp)) {
                if !self.allowed.contains(script) {
                    hit(c, script);
                }
            }
        }
    }
}

/// The text of each `<ruby>` element (base and annotation), as `split_paragraphs` flattens it, so
/// the foreign-character check can leave ruby annotations out (`exclude_ruby_tags`).
pub fn ruby_texts(html: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?is)<ruby\b[^>]*>.*?</ruby\s*>|<(rt|rp|rtc|rb)\b[^>]*>.*?</(?:rt|rp|rtc|rb)\s*>").unwrap());
    let mut out: Vec<String> = re
        .find_iter(html)
        .map(|m| {
            let t = token_re().replace_all(m.as_str(), "");
            unescape(&t).split_whitespace().collect::<Vec<_>>().join(" ")
        })
        .filter(|t| !t.is_empty())
        .collect();
    out.sort_by_key(|t| std::cmp::Reverse(t.len()));
    out
}

// ---------------------------------------------------------------------------
// Running the checks
// ---------------------------------------------------------------------------

/// The visible text length that `min_file_length` compares (`len(raw_text.strip())`).
pub fn text_length(content: &str) -> usize {
    raw_text(content).trim().chars().count()
}

/// Every per-file check for one chapter. `small_file_threshold` is the shared small-file word
/// threshold of the duplicate check (`min_duplicate_word_count`).
pub fn run_file_checks(
    s: &QaCheckSettings,
    source_html: &str,
    content: &str,
    output_file: &str,
    small_file_threshold: usize,
) -> Vec<FileIssue> {
    let raw = raw_text(content);
    let html_file = is_html_like_file(output_file) || (output_file.is_empty() && is_html(content));
    let mut out = Vec::new();

    let mut artifacts: Vec<Artifact> = Vec::new();
    if s.check_missing_tag_bracket {
        let n = text_fixes::count_missing_tag_brackets(content);
        if n > 0 {
            artifacts.push(Artifact { kind: "empty_attribute_tags", count: n, examples: text_fixes::find_missing_tag_brackets(content, 10) });
        }
    }
    if s.check_translation_artifacts {
        artifacts.extend(detect_translation_artifacts(&raw));
        let n = text_fixes::count_empty_attr_tags(content);
        if n > 0 {
            artifacts.push(Artifact { kind: "empty_attribute_tags", count: n, examples: text_fixes::find_empty_attr_tags(content, 10) });
        }
        static SPLIT: OnceLock<Regex> = OnceLock::new();
        let split = SPLIT.get_or_init(|| {
            Regex::new(r#"(?i)id\s*=\s*["']split-\d+["']|id\s*=\s*split-\d+|&lt;h1[^&]*split-\d+[^&]*&gt;|SPLIT\s*MARKER[^<]*"#).unwrap()
        });
        let found: Vec<String> = split.find_iter(content).map(|m| m.as_str().to_string()).collect();
        if !found.is_empty() {
            if let Some(pos) = artifacts.iter().position(|a| a.kind == "split_indicators") {
                let a = &mut artifacts[pos];
                a.count += found.len();
                let mut all = a.examples.clone();
                all.extend(found);
                a.examples = dedup_examples(&all, 5);
            } else {
                artifacts.push(Artifact { kind: "split_indicators", count: found.len(), examples: dedup_examples(&found, 5) });
            }
        }
    }

    if s.check_missing_images && html_file {
        out.extend(image_issues(source_html, content));
    }
    if s.check_punctuation_mismatch && !source_html.trim().is_empty() {
        out.extend(punctuation_issues(s, source_html, content, &raw));
    }
    if s.check_quotation_mismatch {
        out.extend(quotation_issues(s, source_html, content, output_file));
    }
    // The HTML structure check (`check_missing_html_tag`, refined by the body-tag, header and
    // nesting settings) and the SDLXLIFF tag counts run in checks::chapter_check_issues.
    if s.check_multiple_headers && !content.is_empty() {
        out.extend(multiple_headers_issue(source_html, content));
    }
    if s.check_word_count_ratio {
        out.extend(word_count_issue(s, source_html, &raw, small_file_threshold).map(|c| issue("word_count", c)));
    }
    // no_spacing_or_linebreaks: checks::encoding_issues.
    if s.check_repetition {
        let source_text = if source_html.trim().is_empty() { String::new() } else { visible_text(source_html, "\n") };
        if has_repeating_sentences(&raw, &source_text) {
            out.push(issue("repetition", "excessive_repetition"));
        }
    }
    out.extend(artifact_issues(&artifacts, &raw, s.check_encoding_issues));
    if s.check_potential_truncation {
        if let Some(frag) = potential_truncation(&raw) {
            let chars: Vec<char> = frag.chars().collect();
            let display: String = chars[chars.len().saturating_sub(60)..].iter().collect();
            out.push(issue("truncation", format!("potential_truncation: '...{display}'")));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Source / output folder names (`check_epub_folder_match`)
// ---------------------------------------------------------------------------

/// `normalize_name_for_comparison`.
fn normalize_name(name: &str) -> String {
    static EXT: OnceLock<Regex> = OnceLock::new();
    static SEP: OnceLock<Regex> = OnceLock::new();
    static NON_WORD: OnceLock<Regex> = OnceLock::new();
    let mut n = name.to_lowercase();
    n = EXT.get_or_init(|| Regex::new(r"\.(epub|txt|html?)$").unwrap()).replace(&n, "").into_owned();
    n = SEP.get_or_init(|| Regex::new(r"[-_\s]+").unwrap()).replace_all(&n, " ").into_owned();
    // [..] and (..) groups without digits are dropped
    n = strip_groups(&n, '[', ']');
    n = strip_groups(&n, '(', ')');
    n = NON_WORD.get_or_init(|| Regex::new(r"[^\w\s\-]").unwrap()).replace_all(&n, " ").into_owned();
    n.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn strip_groups(s: &str, open: char, close: char) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(i) = rest.find(open) {
        out.push_str(&rest[..i]);
        let after = &rest[i + open.len_utf8()..];
        match after.find(close) {
            Some(j) if !after[..j].chars().any(|c| c.is_ascii_digit()) => {
                rest = &after[j + close.len_utf8()..];
            }
            _ => {
                out.push(open);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// `check_epub_folder_match`: whether a source file name and an output folder name look like
/// the same book (output suffixes and version tags ignored; all numbers must match).
pub fn source_folder_names_match(source_name: &str, folder_name: &str, custom_suffixes: &str) -> bool {
    let e = normalize_name(source_name);
    let f = normalize_name(folder_name);
    if e == f {
        return true;
    }
    let mut suffixes: Vec<String> =
        ["_output", "_translated", "_trans", "_en", "_english", "_done", "_complete", "_final"].iter().map(|s| s.to_string()).collect();
    suffixes.extend(custom_suffixes.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
    for suf in &suffixes {
        if let Some(base) = f.strip_suffix(suf.as_str()) {
            if base == e {
                return true;
            }
        }
        if let Some(base) = e.strip_suffix(suf.as_str()) {
            if base == f {
                return true;
            }
        }
    }
    static VERSION: OnceLock<Regex> = OnceLock::new();
    let version = VERSION.get_or_init(|| Regex::new(r"[\s_-]v\d+$").unwrap());
    let (ev, fv) = (version.replace(&e, "").into_owned(), version.replace(&f, "").into_owned());
    if ev == fv && (ev != e || fv != f) {
        return true;
    }
    static DIGITS: OnceLock<Regex> = OnceLock::new();
    let digits = DIGITS.get_or_init(|| Regex::new(r"\d+").unwrap());
    let en: Vec<&str> = digits.find_iter(source_name).map(|m| m.as_str()).collect();
    let fnums: Vec<&str> = digits.find_iter(folder_name).map(|m| m.as_str()).collect();
    if en != fnums {
        return false;
    }
    if !en.is_empty() {
        return digits.replace_all(&e, "").trim() == digits.replace_all(&f, "").trim();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> QaCheckSettings {
        QaCheckSettings::default()
    }

    #[test]
    fn settings_read_every_key_with_python_defaults() {
        let d = QaCheckSettings::from_lookup(&|_| None);
        assert!(d.check_repetition && d.check_missing_images && !d.check_quotation_mismatch);
        assert_eq!(d.counting_mode, "exact");
        assert_eq!(d.word_count_min_ratio, None);
        assert!((d.truncation_borderline_score - 0.40).abs() < 1e-9);
        assert!(d.emoticon_patterns.iter().any(|p| p == "ㅠㅠ"));
        let s = QaCheckSettings::from_lookup(&|k| match k {
            "qa_scanner_settings.word_count_min_ratio" => Some(Value::from("0.9")),
            "qa_scanner_settings.word_count_max_ratio" => Some(Value::from("Auto")),
            "qa_scanner_settings.counting_mode" => Some(Value::from("word")),
            "qa_scanner_settings.truncation_cheap_threshold" => Some(Value::from(20)),
            "qa_text_file_mode" => Some(Value::from(true)),
            _ => None,
        });
        assert_eq!(s.word_count_min_ratio, Some(0.9));
        assert_eq!(s.word_count_max_ratio, None);
        assert_eq!(s.counting_mode, "word");
        assert!((s.truncation_cheap_threshold - 0.2).abs() < 1e-9);
        assert!(s.text_file_mode);
    }

    #[test]
    fn counters_match_python() {
        assert_eq!(count_words("Hello, world! It's 3 o'clock &nbsp; now"), 6);
        assert_eq!(count_chars_exact("a b\tc&nbsp;d"), 4);
        assert_eq!(count_cjk_words("你好世界 hello"), 3);
        assert_eq!(count_small_file_words("你好世界你好世界"), 4);
        let long = "word ".repeat(1000);
        assert_eq!(count_chars_sampled(&long), 4000);
        assert_eq!(detect_dominant_script("这是中文 abc"), "cjk");
    }

    #[test]
    fn multipliers_follow_auto_and_source_language() {
        let mut s = settings();
        s.word_count_multipliers.insert("korean".into(), 3.0);
        assert_eq!(s.wc_multiplier("korean", true), 2.3);
        s.use_auto_multipliers = false;
        assert_eq!(s.wc_multiplier("korean", true), 3.0);
        s.source_language = "Japanese".into();
        assert_eq!(s.wc_multiplier("korean", true), 2.2);
        s.source_language = "auto".into();
        assert_eq!(s.wc_multiplier("cjk", true), 2.5);
        assert_eq!(s.wc_multiplier("latin", false), 1.0);
    }

    #[test]
    fn word_count_ratio_uses_counting_mode_and_bounds() {
        let src = format!("<p>{}</p>", "word ".repeat(600));
        let tr_short = format!("<p>{}</p>", "word ".repeat(100));
        let mut s = settings();
        s.counting_mode = "word".into();
        let issue = word_count_issue(&s, &src, &raw_text(&tr_short), 300).unwrap();
        assert!(issue.starts_with("word_count_mismatch: translated=0.17x"), "{issue}");
        assert!(issue.contains("thresholds: min=0.7, max=1.5"), "{issue}");
        s.word_count_min_ratio = Some(0.1);
        assert!(word_count_issue(&s, &src, &raw_text(&tr_short), 300).is_none());
        s.check_word_count_ratio = false;
        assert!(run_file_checks(&s, &src, &tr_short, "c.html", 300).iter().all(|i| i.class != "word_count"));
    }

    #[test]
    fn translation_artifacts_and_llm_token_issues() {
        let s = settings();
        let tr = "<html><body><p>Text TN: note here.</p><status effects=\"\" high=\"\"></status><p\"Hi\"</p></body></html>";
        let issues = run_file_checks(&s, "", tr, "c.html", 0);
        let codes: Vec<&str> = issues.iter().map(|i| i.code.as_str()).collect();
        assert!(codes.iter().any(|c| c.starts_with("machine_translation_marker: 'TN:'")), "{codes:?}");
        assert!(codes.iter().any(|c| c.starts_with("LLM_token_issue: '<status")), "{codes:?}");
        assert!(codes.iter().any(|c| c.starts_with("LLM_token_issue: '<p\"Hi\"")), "{codes:?}");
        let mut off = settings();
        off.check_translation_artifacts = false;
        off.check_missing_tag_bracket = false;
        assert!(run_file_checks(&off, "", tr, "c.html", 0).iter().all(|i| i.class != "llm_token" && i.class != "translation_artifacts"));
        assert_eq!(repeated_watermarks("[site.com][site.com][site.com] x"), vec!["[site.com]".to_string()]);
    }

    #[test]
    fn images_punctuation_and_quotations() {
        let src = r#"<p>Why? No!</p><img src="images/a.jpg"/><img src="b.jpg"/>"#;
        let tr = r#"<p>Why. No.</p><img src="a.jpg"/>"#;
        let mut s = settings();
        s.check_punctuation_mismatch = true;
        let codes: Vec<String> = run_file_checks(&s, src, tr, "c.html", 0).into_iter().map(|i| i.code).collect();
        assert!(codes.contains(&"missing_images_1_lost_(1/2)".to_string()), "{codes:?}");
        assert!(codes.contains(&"?_punctuation_100%_lost_(0/1)".to_string()), "{codes:?}");
        assert!(codes.contains(&"!_punctuation_100%_lost_(0/1)".to_string()), "{codes:?}");
        assert_eq!(image_issues(r#"<img src="x/a.png">"#, r#"<img src="b.png">"#)[0].code, "changed_image_references_1_found");
        assert!(image_issues(r#"<img src="a.png">"#, r#"<img src="../Images/A.png"><img src="Interactive_Images/x.png">"#).is_empty());

        s.flag_excess_punctuation = true;
        let p = punctuation_issues(&s, "<p>Yes?</p>", "<p>Yes??? Really?</p>", "Yes??? Really?");
        assert_eq!(p[0].code, "?_punctuation_+3_excess_(4/1)");

        let mut q = settings();
        q.check_quotation_mismatch = true;
        let codes: Vec<String> = quotation_issues(&q, "<p>\u{201c}Hi\u{201d}</p>", "<p>\u{201c}Hi</p>", "c.html").into_iter().map(|i| i.code).collect();
        assert!(codes.contains(&"missing_ending_quotation_p1: \u{201c}Hi".to_string()), "{codes:?}");
        assert!(codes.contains(&"quotation_marks_1_missing_(1/2)".to_string()), "{codes:?}");
        q.ignore_excess_quotation_marks = true;
        assert!(quotation_issues(&q, "<p>Hi</p>", "<p>\u{201c}Hi\u{201d}</p>", "c.html").is_empty());
        // consecutive unclosed paragraphs (a multi-paragraph quotation) can be ignored
        let multi = "<p>\u{201c}One</p><p>\u{201c}Two</p><p>Done.</p><p>\u{201c}Lone</p>";
        assert_eq!(missing_ending_quotations(multi, false, false, false).len(), 3);
        assert_eq!(missing_ending_quotations(multi, false, false, true), vec![(4, "\u{201c}Lone".to_string())]);
        // square brackets only count when enabled
        assert!(missing_ending_quotations("<p>[note</p>", false, false, false).is_empty());
        assert_eq!(missing_ending_quotations("<p>[note</p>", false, true, false).len(), 1);
        // plain-text outputs are only checked in text file mode
        q.only_check_incomplete_quotations = true;
        assert!(quotation_issues(&q, "", "\u{201c}Hi", "c.txt").is_empty());
        q.text_file_mode = true;
        assert_eq!(quotation_issues(&q, "", "\u{201c}Hi", "c.txt").len(), 1);
        // stylistic quotes and possessives
        assert_eq!(count_quotation_marks("the 'word' and James' hat", false, false), 3);
        assert_eq!(count_quotation_marks("the 'word' and James' hat", true, false), 0);
    }

    #[test]
    fn html_structure_headers_and_review_tags() {
        let codes: Vec<String> =
            html_structure_issues("<html><body><p>one<p>two<p>three<p>four</body>", 50).into_iter().map(|i| i.code).collect();
        assert!(codes.contains(&"unclosed_html_tags".to_string()), "{codes:?}");
        assert!(codes.contains(&"incomplete_html_structure".to_string()), "{codes:?}");
        let unwrapped = format!("<html><body>{}<p>x</p></body></html>", "loose text ".repeat(20));
        assert!(html_structure_issues(&unwrapped, 50).iter().any(|i| i.code == "unwrapped_text_content"));
        assert!(html_structure_issues("<html><body><p\"Hello\"</p></body></html>", 50).iter().any(|i| i.code == "malformed_html"));
        assert_eq!(html_structure_issues("plain text only", 50)[0].code, "missing_html_tag");
        assert!(html_structure_issues("hi", 1).is_empty());
        assert!(html_structure_issues("<html><body><p>ok</p></body></html>", 50).is_empty());

        assert!(multiple_headers_issue("<h1>A</h1>", "<h1>A</h1><h2>B</h2>").is_some());
        assert!(multiple_headers_issue("<h1>A</h1><h2>B</h2>", "<h1>A</h1><h2>B</h2>").is_none());

        let src = format!("<h1>T</h1>{}", "<p>x</p>".repeat(30));
        let out = format!("<h1>T</h1>{}", "<p>x</p>".repeat(20));
        let (sc, oc) = (review_tag_counts(&src), review_tag_counts(&out));
        assert_eq!(missing_review_tags_issue(&sc, &oc, 0.9, 0.05, 20), Some("missing_tags: 31/21 (-10)".into()));
        assert_eq!(missing_review_tags_issue(&sc, &oc, 0.6, 0.05, 20), None);
        assert_eq!(missing_review_tags_issue(&sc, &oc, 0.9, 0.05, 40), None);
        let more = format!("<h1>T</h1>{}", "<p>x</p>".repeat(31));
        assert_eq!(missing_review_tags_issue(&sc, &review_tag_counts(&more), 0.9, 0.05, 20), None);
        assert!(missing_review_tags_issue(&sc, &review_tag_counts(&more), 0.9, 0.0, 20).is_some());
    }

    #[test]
    fn repetition_truncation_and_spacing() {
        let sentence = "This exact translated sentence is repeated over and over again for a while";
        let tr = format!("<p>{}</p>", vec![sentence; 12].join(". "));
        assert!(has_repeating_sentences(&raw_text(&tr), ""));
        // the same repetition in the source is allowed
        let src_sentence = "这句话在原文里也重复了很多次很多次很多次很多次";
        let src = vec![src_sentence; 12].join("。");
        assert!(!has_repeating_sentences(&raw_text(&tr), &src));
        let mut s = settings();
        assert!(run_file_checks(&s, "", &tr, "c.html", 0).iter().any(|i| i.code == "excessive_repetition"));
        s.check_repetition = false;
        assert!(!run_file_checks(&s, "", &tr, "c.html", 0).iter().any(|i| i.code == "excessive_repetition"));

        assert!(potential_truncation("He walked into the room and then").is_some());
        assert!(potential_truncation("He walked into the room.").is_none());
        assert!(potential_truncation("\u{201c}He walked into the room\u{201d}").is_none());
        assert!(potential_truncation("I love you\u{2665}").is_none());
        assert!(potential_truncation("Scene ends here ---").is_none());

        let blob = "x".repeat(150);
        assert!(has_no_spacing_or_linebreaks(&blob, 100));
        assert!(!has_no_spacing_or_linebreaks(&blob, 200));
        // run_file_checks leaves no_spacing_or_linebreaks to checks::encoding_issues
        s.check_encoding_issues = true;
        assert!(!run_file_checks(&s, "", &blob, "c.txt", 0).iter().any(|i| i.code == "no_spacing_or_linebreaks"));
    }

    #[test]
    fn silent_truncation_scoring_uses_thresholds() {
        let s = settings();
        let (raw, tr) = silent_truncation_tails("<p>A</p><p>The end of the story.</p>", "<p>A</p><p>The end of the story.</p>", 10).unwrap();
        assert_eq!(raw, tr);
        let mut none = |_: &str, _: &str| TailEmbedding::Unavailable;
        assert!(!silent_truncation_verdict(&raw, &tr, &s, &mut none).0);
        let full = "The hero finally defeated the dragon and returned home to his family, where a feast awaited everyone.";
        let (flag, _, details) = silent_truncation_verdict(full, "Hi", &s, &mut none);
        assert!(flag && details.starts_with("cheap_fail"), "{details}");
        let mut lax = settings();
        lax.truncation_cheap_threshold = 0.0;
        lax.truncation_borderline_score = 0.0;
        assert!(!silent_truncation_verdict(full, "Hi", &lax, &mut none).0);
    }

    #[test]
    fn borderline_tails_are_judged_by_the_embedding_threshold() {
        let mut s = settings();
        // every case borderline: never a cheap pass, never a cheap fail
        s.truncation_borderline_score = 2.0;
        s.truncation_cheap_threshold = 0.0;
        s.truncation_embed_threshold = 0.30;
        let raw = "<p>The hero finally went home.</p>";
        let tr = "The hero went home at last, tired.";
        let mut seen = Vec::new();
        let mut sim = |a: &str, b: &str| {
            seen.push((a.to_string(), b.to_string()));
            TailEmbedding::Similarity(0.25)
        };
        let (flag, score, details) = silent_truncation_verdict(raw, tr, &s, &mut sim);
        assert!(flag && details.starts_with("embed_fail (embed=0.25"), "{details}");
        assert!((score - 0.25).abs() < 1e-9);
        // the tails are compared without their tags
        assert_eq!(seen, vec![("The hero finally went home.".to_string(), tr.to_string())]);
        s.truncation_embed_threshold = 0.20;
        let (flag, _, details) = silent_truncation_verdict(raw, tr, &s, &mut |_: &str, _: &str| TailEmbedding::Similarity(0.25));
        assert!(!flag && details.starts_with("embed_pass"), "{details}");
        // no model: the cheap score alone (flagged under 0.5)
        let (_, cheap, details) = silent_truncation_verdict(raw, tr, &s, &mut |_: &str, _: &str| TailEmbedding::Unavailable);
        assert!(details.starts_with("cheap_only_fallback"), "{details}");
        // a failing model: not flagged
        let (flag, score, details) =
            silent_truncation_verdict(raw, tr, &s, &mut |_: &str, _: &str| TailEmbedding::Failed("boom".into()));
        assert!(!flag && details == "embed_error: boom" && (score - cheap).abs() < 1e-9);
    }

    #[test]
    fn cosine_similarity_matches_sklearn() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-9);
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 2.0]).abs() < 1e-9);
        assert!((cosine_similarity(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.5]) - 0.999_282_6).abs() < 1e-6);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    }

    #[test]
    fn foreign_filter_honours_target_language_exclusions_and_emoticons() {
        let s = settings();
        let f = ForeignFilter::new(&s);
        assert_eq!(f.foreign_chars("Hello 你好 ・ ㅡㅡ").0, 2);
        let mut ko = settings();
        ko.target_language = "Korean".into();
        assert_eq!(ForeignFilter::new(&ko).foreign_chars("안녕 你").0, 1);
        let mut ex = settings();
        ex.excluded_characters = "你 好".into();
        assert_eq!(ForeignFilter::new(&ex).foreign_chars("你好吗").0, 1);
        let mut emo = settings();
        assert_eq!(ForeignFilter::new(&emo).foreign_chars("so sad ㅠㅠ").0, 2);
        emo.whitelist_emoticon_patterns = true;
        assert_eq!(ForeignFilter::new(&emo).foreign_chars("so sad ㅠㅠ").0, 0);
        emo.emoticon_patterns = vec!["ㅋ+".into()];
        emo.emoticon_patterns_are_regex = true;
        assert_eq!(ForeignFilter::new(&emo).foreign_chars("ㅋㅋㅋ ㅠ").0, 1);
        // Cyrillic lookalikes are accepted for Latin targets
        assert_eq!(f.foreign_chars("Сafe К тест").0, 3);
        assert_eq!(ruby_texts("<p><ruby>漢<rt>かん</rt></ruby>字</p>"), vec!["漢かん".to_string()]);
    }

    #[test]
    fn folder_name_match_and_min_length() {
        assert!(source_folder_names_match("My Book", "my-book", ""));
        assert!(!source_folder_names_match("My Book", "Other Book", ""));
        // suffixes are compared after the names are normalised (separators become spaces)
        assert!(!source_folder_names_match("My Book", "My Bookx", ""));
        assert!(source_folder_names_match("My Book", "My Bookx", "x"));
        assert!(source_folder_names_match("My Book", "My Book v2", ""));
        assert!(!source_folder_names_match("Vol 1", "Vol 2", ""));
        assert_eq!(text_length("<p> abc </p>"), 3);
    }
}
