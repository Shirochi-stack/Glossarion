//! The QA scanner's per-chapter checks that have their own settings toggle, ported from
//! `scan_html_folder.py`: AI artifacts (`check_ai_artifacts`, `ai_artifact_patterns`,
//! `ai_artifact_patterns_are_regex`), encoding issues (`check_encoding_issues`), glossary leakage
//! (`check_glossary_leakage`), the HTML structure check (`check_body_tag`,
//! `check_missing_header_tags`, `check_invalid_nesting`), all text in one header
//! (`check_all_text_in_header`), invalid / custom tags (`check_invalid_tag_mismatch`) and link
//! targets (`check_link_targets`). Each returns the issue texts the Python scanner writes.

use regex::Regex;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// `DEFAULT_AI_ARTIFACT_PATTERNS`: phrases checked at the start of the first non-empty line.
pub const DEFAULT_AI_ARTIFACT_PATTERNS: [&str; 22] = [
    "Sure",
    "Okay",
    "Understood",
    "Of course",
    "Got it",
    "Alright",
    "Certainly",
    "Here's",
    "Here is",
    "I'll translate",
    "I will translate",
    "Let me translate",
    "System:",
    "Assistant:",
    "AI:",
    "User:",
    "Human:",
    "Model:",
    "Translation note",
    "Note",
    "Here's the translation",
    "I've translated",
];

/// Settings of the toggled checks. Defaults are the PySide6 ones.
#[derive(Debug, Clone)]
pub struct QaCheckSettings {
    pub check_ai_artifacts: bool,
    pub ai_artifact_patterns: Vec<String>,
    pub ai_artifact_patterns_are_regex: bool,
    pub check_encoding_issues: bool,
    /// `check_translation_artifacts` (its own setting): the encoding-issue artifacts are only
    /// looked for while it is on, as in Python.
    pub check_translation_artifacts: bool,
    /// `min_text_length_for_spacing` (its own setting): shortest text the spacing check runs on.
    pub min_text_length_for_spacing: usize,
    pub check_glossary_leakage: bool,
    /// `check_missing_html_tag` (its own setting): the HTML structure check the body-tag,
    /// header-tag and nesting settings refine.
    pub check_missing_html_tag: bool,
    pub check_body_tag: bool,
    pub check_missing_header_tags: bool,
    pub check_invalid_nesting: bool,
    pub check_all_text_in_header: bool,
    pub check_invalid_tag_mismatch: bool,
    /// `check_missing_images` (its own setting): the source-resource check link targets belong to.
    pub check_missing_images: bool,
    pub check_link_targets: bool,
    /// `check_missing_beautifulsoup_tags`: compare the p / h1-h6 / li units of the source and the
    /// output (from the chapter's SDLXLIFF sidecar, else the source chapter).
    pub check_missing_beautifulsoup_tags: bool,
    /// `sdlxliff_tag_retention_threshold`, `sdlxliff_tag_surplus_tolerance`,
    /// `sdlxliff_min_source_paragraph_tags` (their own settings).
    pub sdlxliff_tag_retention_threshold: f64,
    pub sdlxliff_tag_surplus_tolerance: f64,
    pub sdlxliff_min_source_paragraph_tags: usize,
    /// `refusal_patterns` / `refusal_pattern_length_limit` (the AI artifact check's refusal part).
    pub refusal_patterns: Vec<String>,
    pub refusal_length_limit: usize,
}

impl Default for QaCheckSettings {
    fn default() -> Self {
        Self {
            check_ai_artifacts: false,
            ai_artifact_patterns: DEFAULT_AI_ARTIFACT_PATTERNS.iter().map(|s| s.to_string()).collect(),
            ai_artifact_patterns_are_regex: false,
            check_encoding_issues: false,
            check_translation_artifacts: true,
            min_text_length_for_spacing: 100,
            check_glossary_leakage: true,
            check_missing_html_tag: true,
            check_body_tag: false,
            check_missing_header_tags: true,
            check_invalid_nesting: false,
            check_all_text_in_header: true,
            check_invalid_tag_mismatch: false,
            check_missing_images: true,
            check_link_targets: false,
            check_missing_beautifulsoup_tags: false,
            sdlxliff_tag_retention_threshold: 0.9,
            sdlxliff_tag_surplus_tolerance: 0.05,
            sdlxliff_min_source_paragraph_tags: 20,
            refusal_patterns: Vec::new(),
            refusal_length_limit: 900,
        }
    }
}

fn val_bool(v: &Value) -> Option<bool> {
    v.as_bool().or_else(|| {
        v.as_str().map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
    })
}

fn val_list(v: &Value) -> Option<Vec<String>> {
    match v {
        Value::Array(a) => Some(a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()),
        Value::String(s) => Some(s.lines().map(str::to_string).collect()),
        _ => None,
    }
}

impl QaCheckSettings {
    /// Read this module's own settings (`qa_scanner_settings.*`) from a dotted-key lookup;
    /// missing keys keep the PySide6 defaults.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<Value>) -> Self {
        let mut c = Self::default();
        let b = |k: &str| get(k).as_ref().and_then(val_bool);
        if let Some(v) = b("qa_scanner_settings.check_ai_artifacts") {
            c.check_ai_artifacts = v;
        }
        if let Some(v) = get("qa_scanner_settings.ai_artifact_patterns").as_ref().and_then(val_list) {
            c.ai_artifact_patterns = v;
        }
        if let Some(v) = b("qa_scanner_settings.ai_artifact_patterns_are_regex") {
            c.ai_artifact_patterns_are_regex = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_encoding_issues") {
            c.check_encoding_issues = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_glossary_leakage") {
            c.check_glossary_leakage = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_body_tag") {
            c.check_body_tag = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_missing_header_tags") {
            c.check_missing_header_tags = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_invalid_nesting") {
            c.check_invalid_nesting = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_all_text_in_header") {
            c.check_all_text_in_header = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_invalid_tag_mismatch") {
            c.check_invalid_tag_mismatch = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_link_targets") {
            c.check_link_targets = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_missing_beautifulsoup_tags") {
            c.check_missing_beautifulsoup_tags = v;
        }
        // Settings shared with the per-file checks (file_checks.rs reads them too): the HTML
        // structure check, the link targets' resource check, the spacing check's minimum length
        // and the SDLXLIFF tag-count thresholds.
        if let Some(v) = b("qa_scanner_settings.check_missing_html_tag") {
            c.check_missing_html_tag = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_translation_artifacts") {
            c.check_translation_artifacts = v;
        }
        if let Some(v) = b("qa_scanner_settings.check_missing_images") {
            c.check_missing_images = v;
        }
        let num = |k: &str| {
            get(k).and_then(|v| {
                v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
            })
        };
        if let Some(v) = num("qa_scanner_settings.min_text_length_for_spacing") {
            c.min_text_length_for_spacing = v.max(0.0) as usize;
        }
        if let Some(v) = num("qa_scanner_settings.sdlxliff_tag_retention_threshold") {
            c.sdlxliff_tag_retention_threshold = v;
        }
        if let Some(v) = num("qa_scanner_settings.sdlxliff_tag_surplus_tolerance") {
            c.sdlxliff_tag_surplus_tolerance = v;
        }
        if let Some(v) = num("qa_scanner_settings.sdlxliff_min_source_paragraph_tags") {
            c.sdlxliff_min_source_paragraph_tags = v.max(0.0) as usize;
        }
        c
    }
}

/// One issue found by a check: the class the Rust report groups it under, the issue text the
/// Python scanner writes, an example and a severity.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckIssue {
    pub class: &'static str,
    pub text: String,
    pub example: String,
    pub severity: &'static str,
}

fn issue(class: &'static str, text: String, example: impl Into<String>, severity: &'static str) -> CheckIssue {
    CheckIssue { class, text, example: example.into(), severity }
}

fn head_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ---------------------------------------------------------------------------
// HTML tokens and text (BeautifulSoup html.parser + get_text equivalents)
// ---------------------------------------------------------------------------

/// Elements html.parser treats as empty (`HTMLParserTreeBuilder.empty_element_tags`).
const VOID_TAGS: [&str; 22] = [
    "br", "hr", "input", "img", "meta", "spacer", "link", "frame", "base", "col", "area", "param",
    "embed", "keygen", "menuitem", "source", "track", "wbr", "basefont", "bgsound", "command",
    "image",
];

#[derive(Debug, Clone)]
enum Tok<'a> {
    Open { name: String, self_closing: bool, class_u: bool },
    Close { name: String },
    Text(&'a str),
    /// Comments, doctypes, processing instructions and script/style/template bodies: no text.
    Hidden,
}

fn tag_name(s: &str) -> String {
    s.chars()
        .take_while(|c| !c.is_whitespace() && *c != '>' && *c != '/')
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Whether a start tag's `class` attribute lists the class `u` (SDLXLIFF review units).
fn has_class_u(raw_tag: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r#"(?is)\sclass\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))"#).unwrap());
    re.captures(raw_tag)
        .and_then(|c| c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3)))
        .map(|m| m.as_str().split_whitespace().any(|c| c.to_lowercase() == "u"))
        .unwrap_or(false)
}

fn tokenize(html: &str) -> Vec<Tok<'_>> {    let mut out = Vec::new();
    let bytes = html.as_bytes();
    let mut i = 0usize;
    let n = html.len();
    while i < n {
        if bytes[i] == b'<' {
            let rest = &html[i..];
            if rest.starts_with("<!--") {
                let end = rest.find("-->").map(|e| i + e + 3).unwrap_or(n);
                out.push(Tok::Hidden);
                i = end;
                continue;
            }
            if rest.starts_with("<!") || rest.starts_with("<?") {
                let end = rest.find('>').map(|e| i + e + 1).unwrap_or(n);
                out.push(Tok::Hidden);
                i = end;
                continue;
            }
            if rest.starts_with("</") && rest[2..].chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false) {
                let end = rest.find('>').map(|e| i + e + 1).unwrap_or(n);
                out.push(Tok::Close { name: tag_name(&html[i + 2..end]) });
                i = end;
                continue;
            }
            if rest[1..].chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false) {
                let end = rest.find('>').map(|e| i + e + 1).unwrap_or(n);
                let raw = &html[i..end];
                let name = tag_name(&html[i + 1..end]);
                let self_closing = raw.trim_end_matches('>').trim_end().ends_with('/');
                let rawtext = matches!(name.as_str(), "script" | "style" | "template") && !self_closing;
                out.push(Tok::Open { name: name.clone(), self_closing, class_u: has_class_u(raw) });
                i = end;
                if rawtext {
                    let lc = html[i..].to_ascii_lowercase();
                    let close = format!("</{name}");
                    let stop = lc.find(&close).map(|e| i + e).unwrap_or(n);
                    if stop > i {
                        out.push(Tok::Hidden);
                    }
                    i = stop;
                }
                continue;
            }
        }
        let from = if bytes[i] == b'<' { i + 1 } else { i };
        let next = html[from..].find('<').map(|e| from + e).unwrap_or(n);
        out.push(Tok::Text(&html[i..next]));
        i = next;
    }
    out
}

/// HTML entity decoding for text nodes (named entities seen in chapters, numeric entities).
pub fn unescape_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z]+);").unwrap());
    re.replace_all(s, |c: &regex::Captures| {
        let body = &c[1];
        let ch = if let Some(hex) = body.strip_prefix("#x").or_else(|| body.strip_prefix("#X")) {
            u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
        } else if let Some(dec) = body.strip_prefix('#') {
            dec.parse::<u32>().ok().and_then(char::from_u32)
        } else {
            match body {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                "hellip" => Some('\u{2026}'),
                "mdash" => Some('\u{2014}'),
                "ndash" => Some('\u{2013}'),
                "lsquo" => Some('\u{2018}'),
                "rsquo" => Some('\u{2019}'),
                "ldquo" => Some('\u{201c}'),
                "rdquo" => Some('\u{201d}'),
                _ => None,
            }
        };
        ch.map(|c| c.to_string()).unwrap_or_else(|| c[0].to_string())
    })
    .into_owned()
}

/// `soup.get_text(separator='\n', strip=True)`: every visible text node, stripped, one per line.
pub fn visible_text(html: &str) -> String {
    tokenize(html)
        .into_iter()
        .filter_map(|t| match t {
            Tok::Text(s) => {
                let u = unescape_entities(s);
                let t = u.trim();
                (!t.is_empty()).then(|| t.to_string())
            }
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// What one walk over the parsed tree finds (html.parser nesting: no implied end tags).
#[derive(Debug, Default)]
struct TreeFacts {
    has_body: bool,
    /// Characters of text that sit directly in `<body>` (outside any element).
    unwrapped_chars: usize,
    invalid_nesting: Vec<String>,
    /// `get_text(strip=True)` length of the whole document.
    total_stripped: usize,
    /// Per header element: (tag, `get_text(strip=True)` length), in document order per level.
    headers: Vec<(String, usize)>,
}

const NESTING_BLOCKS: [&str; 14] =
    ["div", "p", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li", "blockquote", "pre", "table"];

fn walk_tree(html: &str) -> TreeFacts {
    let mut f = TreeFacts::default();
    // (name, header slot)
    let mut stack: Vec<(String, Option<usize>)> = Vec::new();
    let mut body_depth: Option<usize> = None;
    let mut li_outside_reported = false;
    for tok in tokenize(html) {
        match tok {
            Tok::Open { name, self_closing, .. } => {
                let void = VOID_TAGS.contains(&name.as_str());
                if NESTING_BLOCKS.contains(&name.as_str()) && stack.iter().any(|(n, _)| n == "p") {
                    f.invalid_nesting.push(format!("<p> contains block elements: [{name}]"));
                }
                if name == "li" && !li_outside_reported {
                    let parent = stack.last().map(|(n, _)| n.as_str()).unwrap_or("[document]");
                    if parent != "ul" && parent != "ol" {
                        f.invalid_nesting.push("<li> not inside <ul> or <ol>".into());
                        li_outside_reported = true;
                    }
                }
                if name == "body" {
                    f.has_body = true;
                }
                if void || self_closing {
                    continue;
                }
                let slot = if matches!(name.as_str(), "h1" | "h2" | "h3" | "h4" | "h5" | "h6") {
                    f.headers.push((name.clone(), 0));
                    Some(f.headers.len() - 1)
                } else {
                    None
                };
                if name == "body" && body_depth.is_none() {
                    body_depth = Some(stack.len() + 1);
                }
                stack.push((name, slot));
            }
            Tok::Close { name } => {
                if let Some(pos) = stack.iter().rposition(|(n, _)| *n == name) {
                    stack.truncate(pos);
                    if let Some(d) = body_depth {
                        if stack.len() < d && name == "body" {
                            body_depth = None;
                        }
                    }
                }
            }
            Tok::Text(s) => {
                let u = unescape_entities(s);
                let t = u.trim();
                if t.is_empty() {
                    continue;
                }
                let len = t.chars().count();
                f.total_stripped += len;
                for (_, slot) in &stack {
                    if let Some(i) = slot {
                        f.headers[*i].1 += len;
                    }
                }
                if body_depth == Some(stack.len()) {
                    f.unwrapped_chars += len;
                }
            }
            Tok::Hidden => {}
        }
    }
    f
}

fn has_header_tag(html: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)<h[1-6][^>]*>").unwrap()).is_match(html)
}

// ---------------------------------------------------------------------------
// AI artifacts (`detect_ai_artifacts`)
// ---------------------------------------------------------------------------

fn firstline_patterns() -> &'static [Regex] {
    static RE: OnceLock<Vec<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        [
            r"(?i)^(?:I'll|I will|Let me)\s+(?:help|assist)\s+(?:you\s+)?(?:translate|with\s+(?:the\s+|this\s+|your\s+)?(?:translation|text|chapter|passage|novel|korean|chinese|japanese))\b",
            r"(?i)^\[PART\s+\d+/\d+\]",
            r"(?i)^Translated\\s*[:;]\\s*$",
            "(?i)^(?:I\\s+couldn't|I\\s+couldn\u{2019}t|I\\s+could\\s+not|I\\s+can't|I\\s+can\u{2019}t)\\s+translate\\b",
            r"(?i)^(?:Please\s+provide|Please\s+paste)\s+.*\btranslate\b",
            r"(?i)^(?:Please\s+provide|Please\s+paste)\s+.*\btext\b",
            r"(?i)^Please\s+provide\s+the\s+text\s+you\s+would\s+like\s+me\s+to\s+translate\b",
            r"(?i)^(?:I\s+couldn't|I\s+can't)\s+translate.*\bimage\b",
            r"(?i)^Please\s+paste\s+the\s+\w+\s+text\b",
            r"(?i)^```(?:html|xml|text)?\s*$",
        ]
        .iter()
        .map(|p| Regex::new(p).unwrap())
        .collect()
    })
}

const AI_SINGLE_WORD_HEADERS: [&str; 5] = ["html", "text", "content", "translation", "output"];

fn thinking_tag_patterns() -> &'static [(Regex, &'static str)] {
    static RE: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    RE.get_or_init(|| {
        [
            (r"(?is)<thinking>.*?</thinking>", "thinking"),
            (r"(?is)<think>.*?</think>", "think"),
            (r"(?is)<thoughts>.*?</thoughts>", "thoughts"),
            (r"(?is)<reasoning>.*?</reasoning>", "reasoning"),
            (r"(?is)<analysis>.*?</analysis>", "analysis"),
            (r"(?is)<reflection>.*?</reflection>", "reflection"),
            (r"(?is)<\|thinking\|>.*?</\|thinking\|>", "o1-thinking"),
            (r"(?is)\[thinking\].*?\[/thinking\]", "claude-thinking"),
            (r"(?is)\[THINKING\].*?\[/THINKING\]", "bracketed-thinking"),
            (r"(?is)\[ANALYSIS\].*?\[/ANALYSIS\]", "bracketed-analysis"),
        ]
        .iter()
        .map(|(p, l)| (Regex::new(p).unwrap(), *l))
        .collect()
    })
}

const AI_JSON_LINE_MARKERS: [&str; 7] = ["\"role\":", "\"content\":", "\"messages\":", "{\"role\"", "{\"content\"", "[{", "}]"];

const TRANSLATION_KEYWORDS: [&str; 19] = [
    "translat", "glossary", "korean", "chinese", "japanese", "romaniz", "honorific", "localize",
    "profanity", "onomatop", "quotation", "markdown", "source text", "target lang", "pronoun",
    "romanji", "romaji", "hangul", "kanji",
];

const PROMPT_SECTION_HEADERS: [&str; 7] = [
    "Glossary Check:",
    "Glossary:",
    "Text Analysis:",
    "Specific Character Conversions",
    "Character Conversions",
    "Translation Notes:",
    "Translation Rules:",
];

fn leading_pattern_matches(first_line: &str, pattern: &str, is_regex: bool) -> bool {
    if is_regex {
        return match Regex::new(&format!("(?i)^(?:{pattern})")) {
            Ok(re) => re.is_match(first_line),
            Err(_) => false,
        };
    }
    let line: Vec<char> = first_line.to_lowercase().chars().collect();
    let pat: Vec<char> = pattern.to_lowercase().chars().collect();
    if pat.is_empty() || line.len() < pat.len() || line[..pat.len()] != pat[..] {
        return false;
    }
    let last_alnum = pat.last().map(|c| c.is_alphanumeric()).unwrap_or(false);
    !(last_alnum && line.len() > pat.len() && line[pat.len()].is_alphanumeric())
}

fn plus_more(count: usize) -> String {
    if count > 1 {
        format!(" (+{} more)", count - 1)
    } else {
        String::new()
    }
}

/// `detect_ai_artifacts` (without the thinking-preamble part, which has its own settings) plus
/// the issue texts the scanner turns them into.
pub fn ai_artifact_issues(text: &str, s: &QaCheckSettings) -> Vec<CheckIssue> {
    let mut out = Vec::new();
    if text.trim().is_empty() {
        return out;
    }
    let lines: Vec<&str> = text.lines().collect();
    let mut first_line = lines.iter().map(|l| l.trim()).find(|l| !l.is_empty()).unwrap_or("").to_string();
    if !first_line.is_empty() {
        let lettered: String = first_line
            .to_lowercase()
            .chars()
            .filter(|c| c.is_ascii_lowercase() || c.is_whitespace())
            .collect();
        let normalized = lettered.split_whitespace().collect::<Vec<_>>().join(" ");
        if normalized == "okay ive got it" {
            first_line.clear();
        }
    }
    if !first_line.is_empty() {
        static GUARD: OnceLock<Regex> = OnceLock::new();
        static TRANSLATE_WORDS: OnceLock<Regex> = OnceLock::new();
        let guard = GUARD.get_or_init(|| {
            Regex::new(r"(?i)^(sure|okay|understood|of course|got it|alright|certainly|here's|here is)\b").unwrap()
        });
        let tw = TRANSLATE_WORDS.get_or_init(|| {
            Regex::new(r"(?i)\b(translation|translate|here's|here is|i'll|i will|let me)\b").unwrap()
        });
        if guard.is_match(&first_line) && first_line.split_whitespace().count() > 6 && !tw.is_match(&first_line) {
            first_line.clear();
        }
        let mut matched = s
            .ai_artifact_patterns
            .iter()
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .any(|p| leading_pattern_matches(&first_line, p, s.ai_artifact_patterns_are_regex));
        if !matched {
            matched = firstline_patterns().iter().any(|re| re.is_match(&first_line));
        }
        if matched {
            out.push(issue(
                "ai_artifact",
                format!("ai_artifact_leading_line: '{}'", head_chars(&head_chars(&first_line, 60), 40)),
                first_line.clone(),
                "medium",
            ));
        }
        if AI_SINGLE_WORD_HEADERS.contains(&first_line.to_lowercase().as_str()) {
            out.push(issue(
                "ai_artifact",
                format!("ai_artifact_single_word: '{}'", head_chars(&first_line, 30)),
                first_line.clone(),
                "low",
            ));
        }
    }

    let mut thinking_count = 0usize;
    let mut thinking_examples: Vec<&str> = Vec::new();
    for (re, label) in thinking_tag_patterns() {
        let n = re.find_iter(text).count();
        if n > 0 {
            thinking_count += n;
            if !thinking_examples.contains(label) {
                thinking_examples.push(*label);
            }
        }
    }
    if thinking_count > 0 {
        out.push(issue(
            "ai_artifact",
            format!("ai_thinking_tags: '{}'{}", head_chars(thinking_examples[0], 40), plus_more(thinking_count)),
            thinking_examples[0],
            "high",
        ));
    }

    static FENCE: OnceLock<Regex> = OnceLock::new();
    let fence = FENCE.get_or_init(|| Regex::new(r"(?im)^```(?:\w+)?\s*$").unwrap());
    let fences: Vec<&str> = fence.find_iter(text).map(|m| m.as_str()).collect();
    if !fences.is_empty() {
        out.push(issue(
            "ai_artifact",
            format!("ai_code_fence_marker: '{}'{}", head_chars(fences[0], 10), plus_more(fences.len())),
            fences[0],
            "low",
        ));
    }

    let mut json_lines = Vec::new();
    for line in lines.iter().take(5) {
        if !line.trim().is_empty() && AI_JSON_LINE_MARKERS.iter().any(|m| line.contains(m)) {
            json_lines.push(line.trim().to_string());
        } else {
            break;
        }
    }
    if !json_lines.is_empty() {
        out.push(issue(
            "ai_artifact",
            format!("ai_json_artifact: '{}'{}", head_chars(&json_lines[0], 40), plus_more(json_lines.len())),
            json_lines[0].clone(),
            "medium",
        ));
    }

    if text.chars().count() <= s.refusal_length_limit {
        let lower = text.to_lowercase();
        let hits: Vec<&String> = s.refusal_patterns.iter().filter(|p| !p.is_empty() && lower.contains(p.as_str())).collect();
        if !hits.is_empty() {
            out.push(issue(
                "ai_artifact",
                format!("ai_refusal_pattern: '{}'{}", head_chars(hits[0], 40), plus_more(hits.len())),
                hits[0].clone(),
                "high",
            ));
        }
    }

    static RULES: OnceLock<Regex> = OnceLock::new();
    let rules = RULES.get_or_init(|| Regex::new(r"(?i)Rules:\s*\n((?:\s*\d+\.\s*.+\n){3,})").unwrap());
    if let Some(c) = rules.captures(text) {
        let block = c[1].to_lowercase();
        let hits = TRANSLATION_KEYWORDS.iter().filter(|k| block.contains(*k)).count();
        if hits >= 2 {
            out.push(issue(
                "ai_artifact",
                format!("ai_leaked_translation_rules: {hits} translation keywords"),
                head_chars(&c[0], 200),
                "high",
            ));
        }
    }

    let lower = text.to_lowercase();
    let headers: Vec<&str> = PROMPT_SECTION_HEADERS.iter().copied().filter(|h| lower.contains(&h.to_lowercase())).collect();
    if headers.len() >= 2 {
        out.push(issue(
            "ai_artifact",
            format!("ai_prompt_headers: {}", headers.iter().take(3).copied().collect::<Vec<_>>().join(", ")),
            headers[0],
            "high",
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Encoding issues
// ---------------------------------------------------------------------------

fn is_dash_separator_line(line: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new("^[\\s\\-\u{2013}\u{2014}\u{2015}_*~\u{3161}]+$").unwrap());
    let t = line.trim();
    !t.is_empty() && re.is_match(t)
}

/// `has_no_spacing_or_linebreaks`: a long text with almost no spaces and no line breaks.
pub fn has_no_spacing_or_linebreaks(text: &str, min_text_length: usize) -> bool {
    let filtered = text.split('\n').filter(|l| !is_dash_separator_line(l)).collect::<Vec<_>>().join("\n");
    let len = filtered.chars().count();
    if len < min_text_length {
        return false;
    }
    let spaces = filtered.matches(' ').count();
    (spaces as f64 / len.max(1) as f64) < 0.01 && !filtered.contains('\n')
}

/// The encoding part of the QA scan: text with no spacing or line breaks. The replacement / box
/// characters (`encoding_issues: '...'`) are part of the translation-artifact pass in
/// file_checks.rs, which also follows `check_encoding_issues`.
pub fn encoding_issues(text: &str, s: &QaCheckSettings) -> Vec<CheckIssue> {
    let mut out = Vec::new();
    if !s.check_encoding_issues {
        return out;
    }
    if has_no_spacing_or_linebreaks(text, s.min_text_length_for_spacing) {
        out.push(issue("encoding", "no_spacing_or_linebreaks".into(), "", "medium"));
    }
    out
}

// ---------------------------------------------------------------------------
// Glossary leakage (`detect_glossary_leakage`)
// ---------------------------------------------------------------------------

struct Leak {
    kind: &'static str,
    severity: &'static str,
    count: usize,
    examples: Vec<String>,
}

fn glossary_leaks(text: &str) -> Vec<Leak> {
    static RES: OnceLock<Vec<Regex>> = OnceLock::new();
    let res = RES.get_or_init(|| {
        let cjk = "\u{AC00}-\u{D7A3}\u{4e00}-\u{9fff}";
        [
            r"(?i)type\s*,\s*raw_name\s*,\s*translated_name\s*,\s*gender\s*,\s*description".to_string(),
            r#"(?i)\{\s*"type"\s*:\s*"[^"]+"\s*,\s*"raw_name"\s*:\s*"[^"]+"\s*,"#.to_string(),
            format!(r"(?i)(?:character|term)\s*,\s*[{cjk}]+\s*,\s*[A-Za-z\s]+\s*,"),
            format!(r"(?i)(?:character|term)\t[{cjk}]+\t[A-Za-z\s]+\t"),
            r"(?im)(?:^|\n)\s*(?:character|term)\s*[,:\t]\s*[^\n]+(?:Male|Female|A\s+historical|Former\s+mayor|Character\s+from)".to_string(),
            "(?m)(?:^|\\n)\\s*[-*]\\s*[A-Za-z][\\w\\s]*\\([\u{AC00}-\u{D7A3}\u{4e00}-\u{9fff}\u{3040}-\u{309F}\u{30A0}-\u{30FF}\\s]+\\)".to_string(),
        ]
        .iter()
        .map(|p| Regex::new(p).unwrap())
        .collect()
    });
    let mut out = Vec::new();
    if res[0].is_match(text) {
        out.push(Leak { kind: "csv_header", severity: "critical", count: 1, examples: vec![] });
    }
    for (re, kind) in [(&res[1], "json_entry"), (&res[2], "csv_entry"), (&res[3], "tsv_entry")] {
        let m: Vec<String> = re.find_iter(text).map(|m| m.as_str().to_string()).collect();
        if m.len() >= 2 {
            out.push(Leak { kind, severity: "high", count: m.len(), examples: m.into_iter().take(3).collect() });
        }
    }
    let lower = text.to_lowercase();
    let fields = ["type", "raw_name", "translated_name", "gender", "description"];
    if fields.iter().filter(|f| lower.matches(*f).count() >= 3).count() >= 3 {
        out.push(Leak { kind: "repeated_field_names", severity: "medium", count: 1, examples: vec![] });
    }
    let m: Vec<String> = res[4].find_iter(text).map(|m| m.as_str().to_string()).collect();
    if m.len() >= 2 {
        out.push(Leak { kind: "character_definitions", severity: "high", count: m.len(), examples: m.into_iter().take(2).collect() });
    }
    let m: Vec<String> = res[5].find_iter(text).map(|m| m.as_str().trim().to_string()).collect();
    if m.len() >= 3 {
        out.push(Leak { kind: "bullet_glossary_entries", severity: "critical", count: m.len(), examples: m.into_iter().take(3).collect() });
    }
    out
}

/// The glossary leakage check (not run by Quick Scan) and its issue texts.
pub fn glossary_leakage_issues(text: &str, s: &QaCheckSettings, quick_scan: bool) -> Vec<CheckIssue> {
    let mut out = Vec::new();
    if !s.check_glossary_leakage || quick_scan {
        return out;
    }
    let leaks = glossary_leaks(text);
    if leaks.is_empty() {
        return out;
    }
    if leaks.iter().any(|l| l.severity == "critical") {
        out.push(issue("glossary_leakage", "CRITICAL_glossary_leakage_detected".into(), "", "high"));
    } else {
        let total: usize = leaks.iter().map(|l| l.count).sum();
        out.push(issue("glossary_leakage", format!("glossary_leakage_{total}_entries_found"), "", "high"));
    }
    for l in leaks {
        let kind = format!("glossary_{}", l.kind);
        let sev = if l.severity == "critical" { "high" } else { "medium" };
        let text = match l.examples.first() {
            Some(ex) => {
                let ex = head_chars(ex, 40);
                if l.severity == "critical" {
                    format!("CRITICAL_glossary_{kind}: '{ex}'{}", plus_more(l.count))
                } else {
                    format!("glossary_{kind}: '{ex}'{}", plus_more(l.count))
                }
            }
            None if l.severity == "critical" => format!("CRITICAL_{kind}_{}_found", l.count),
            None => format!("{kind}_{}_found", l.count),
        };
        out.push(issue("glossary_leakage", text, l.examples.first().cloned().unwrap_or_default(), sev));
    }
    out
}

// ---------------------------------------------------------------------------
// HTML structure (`check_html_structure_issues`)
// ---------------------------------------------------------------------------

fn count_re(re: &Regex, s: &str) -> usize {
    re.find_iter(s).count()
}

/// `check_html_structure_issues` on a chapter's raw HTML: the issue codes it returns.
pub fn html_structure_codes(content: &str, check_body_tag: bool) -> Vec<&'static str> {
    let mut issues: Vec<&'static str> = Vec::new();
    if content.trim().is_empty() || !content.contains('<') || !content.contains('>') {
        return vec!["missing_html_structure"];
    }
    let facts = walk_tree(content);
    if facts.has_body && facts.unwrapped_chars > 100 {
        issues.push("unwrapped_text_content");
    }

    // Malformed tags.
    static WITH_QUOTE: OnceLock<Regex> = OnceLock::new();
    static AT_LINE_END: OnceLock<Regex> = OnceLock::new();
    static ORPHANED: OnceLock<Regex> = OnceLock::new();
    static OPEN_START: OnceLock<Regex> = OnceLock::new();
    let with_quote = WITH_QUOTE.get_or_init(|| Regex::new(r#"(?im)<([a-zA-Z]+)["']"#).unwrap());
    let at_line_end =
        AT_LINE_END.get_or_init(|| Regex::new(r"(?im)<(p|div|span|a|img|h[1-6])\s*[^>\s]+[^>]*$").unwrap());
    let orphaned = ORPHANED.get_or_init(|| {
        Regex::new(r"(?im)(?:^|\s)(p|div|span|a|img|h1|h2|h3|h4|h5|h6|ul|ol|li|table|tr|td|th|form|input|button|nav|header|footer|section|article|aside|main)>(\w)?").unwrap()
    });
    let open_start = OPEN_START.get_or_init(|| Regex::new(r"<[a-zA-Z]").unwrap());
    // `<([a-zA-Z]+)(?![^>]*>)[^>]*["\w]`: a tag start with no `>` anywhere after it.
    let last_gt = content.rfind('>');
    let incomplete = open_start.find_iter(content).any(|m| {
        let after_name_start = m.start() + 2;
        last_gt.map(|g| g < m.start()).unwrap_or(true)
            && content[after_name_start..].chars().any(|c| c == '"' || c.is_alphanumeric() || c == '_')
    });
    let orphan = orphaned.captures_iter(content).any(|c| c.get(2).is_none());
    if incomplete || with_quote.is_match(content) || at_line_end.is_match(content) || orphan {
        issues.push("malformed_html");
    }

    // Unclosed tags.
    let lc = content.to_lowercase();
    let mut tags = vec!["html", "p", "div", "span", "ul", "ol", "li"];
    if check_body_tag {
        tags.insert(1, "body");
    }
    let mut problematic = false;
    for tag in tags {
        let open = count_re(&Regex::new(&format!(r"<{tag}(?:\s[^>]*)?>")).unwrap(), &lc);
        let close = lc.matches(&format!("</{tag}>")).count();
        if open > 0 || close > 0 {
            let allowed = if matches!(tag, "ul" | "ol" | "li") { 0 } else { 2 };
            if open.abs_diff(close) > allowed {
                problematic = true;
            }
        }
    }
    if problematic {
        issues.push("unclosed_html_tags");
    }

    static HTML_OPEN: OnceLock<Regex> = OnceLock::new();
    static BODY_OPEN: OnceLock<Regex> = OnceLock::new();
    let html_open = HTML_OPEN.get_or_init(|| Regex::new(r"<html[^>]*>").unwrap()).is_match(&lc);
    let html_close = lc.contains("</html>");
    let body_open = BODY_OPEN.get_or_init(|| Regex::new(r"<body[^>]*>").unwrap()).is_match(&lc);
    let body_close = lc.contains("</body>");

    if !has_header_tag(&lc) {
        issues.push("missing_header_tags");
    }
    let mut mismatched = html_open != html_close;
    if check_body_tag && body_open != body_close {
        mismatched = true;
    }
    if mismatched {
        issues.push("incomplete_html_structure");
    }
    if !facts.invalid_nesting.is_empty() {
        issues.push("invalid_nesting");
    }
    if html_open && !html_close {
        if !issues.contains(&"incomplete_html_structure") {
            issues.push("incomplete_html_structure");
        }
        if !issues.contains(&"unclosed_html_tags") {
            issues.push("unclosed_html_tags");
        }
    }
    if check_body_tag && body_open && !body_close && !issues.contains(&"unclosed_html_tags") {
        issues.push("unclosed_html_tags");
    }
    issues
}

/// The HTML structure check's issue texts for a translated chapter, with the source chapter's
/// HTML (when known) deciding whether a missing header counts.
pub fn html_structure_issues(translated_html: &str, source_html: Option<&str>, s: &QaCheckSettings) -> Vec<CheckIssue> {
    let mut out = Vec::new();
    if !s.check_missing_html_tag {
        return out;
    }
    let mut codes = html_structure_codes(translated_html, s.check_body_tag);
    let words = visible_text(translated_html).split_whitespace().count();
    if words < 10 && codes == ["missing_html_structure"] {
        codes.clear();
    }
    for code in codes {
        let text = match code {
            "missing_html_structure" => "missing_html_tag",
            "missing_header_tags" => {
                let source_had_headers = source_html.map(has_header_tag).unwrap_or(true);
                if !(s.check_missing_header_tags && source_had_headers) {
                    continue;
                }
                "missing_header_tags"
            }
            "invalid_nesting" => {
                if !s.check_invalid_nesting {
                    continue;
                }
                "invalid_nesting"
            }
            other => other,
        };
        out.push(issue("html_structure", text.to_string(), "", "medium"));
    }
    out
}

/// `check_all_text_in_header`: (nearly) all chapter text inside one `<h1>`-`<h6>`.
pub fn all_text_in_header_issue(html: &str, s: &QaCheckSettings) -> Option<CheckIssue> {
    if !s.check_all_text_in_header || html.trim().is_empty() {
        return None;
    }
    let facts = walk_tree(html);
    if facts.total_stripped < 200 {
        return None;
    }
    for level in ["h1", "h2", "h3", "h4", "h5", "h6"] {
        for (tag, len) in facts.headers.iter().filter(|(t, _)| t == level) {
            if *len == 0 {
                continue;
            }
            let ratio = *len as f64 / facts.total_stripped as f64;
            if ratio >= 0.7 {
                let pct = (ratio * 100.0).round() as i64;
                return Some(issue("html_structure", format!("all_text_in_{tag}_{pct}pct"), "", "medium"));
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Invalid / custom tags (`check_invalid_tag_mismatch`)
// ---------------------------------------------------------------------------

const STANDARD_HTML_TAGS: &[&str] = &[
    "a", "abbr", "address", "area", "article", "aside", "audio", "b", "base", "bdi", "bdo",
    "blockquote", "body", "br", "button", "canvas", "caption", "cite", "code", "col", "colgroup",
    "data", "datalist", "dd", "del", "details", "dfn", "dialog", "div", "dl", "dt", "em", "embed",
    "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6",
    "head", "header", "hgroup", "hr", "html", "i", "iframe", "img", "input", "ins", "kbd", "label",
    "legend", "li", "link", "main", "map", "mark", "menu", "menuitem", "meta", "meter", "nav",
    "noscript", "object", "ol", "optgroup", "option", "output", "p", "param", "picture", "pre",
    "progress", "q", "rb", "rp", "rt", "rtc", "ruby", "s", "samp", "script", "section", "select",
    "slot", "small", "source", "span", "strong", "style", "sub", "summary", "sup", "svg", "table",
    "tbody", "td", "template", "textarea", "tfoot", "th", "thead", "time", "title", "tr", "track",
    "u", "ul", "var", "video", "wbr", "acronym", "big", "center", "font", "strike", "tt",
    "basefont", "frame", "frameset", "noframes", "marquee", "blink", "math", "mrow", "mi", "mo",
    "mn", "msup", "msub", "mfrac", "msqrt", "image", "defs", "g", "path", "circle", "rect", "line",
    "polygon", "polyline", "text", "tspan", "use", "symbol", "lineargradient", "radialgradient",
    "stop", "filter", "clippath", "mask", "pattern", "feblend", "fecolormatrix", "fegaussianblur",
    "fecomposite", "feoffset", "doctype", "!doctype", "xml", "?xml", "epub", "ops", "ncx", "navmap",
    "navpoint", "navlabel", "content", "cover", "package", "manifest", "spine", "itemref", "item",
];

const PROSE_PUNCTUATION: &str = ".!?\u{2026}\u{3002}\u{FF01}\u{FF1F},\u{3001}";

fn has_cjk(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(c as u32,
            0x3040..=0x309F | 0x30A0..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF | 0xFF00..=0xFFEF)
    })
}

fn is_standard_tag(raw: &str) -> bool {
    if raw.is_empty() {
        return true;
    }
    let lower = raw.to_lowercase();
    let name = lower.split_once(':').map(|(_, b)| b).unwrap_or(&lower);
    STANDARD_HTML_TAGS.contains(&name)
}

fn looks_like_prose(trailing: &str) -> bool {
    let s = trailing.trim();
    if s.is_empty() || s == "/" || s.contains('=') {
        return false;
    }
    s.chars().any(|c| PROSE_PUNCTUATION.contains(c)) || s.contains(' ') || has_cjk(s)
}

/// `_is_standard_tag_match`: true when a tag-like match is not a custom / story tag.
fn is_standard_tag_match(raw: &str, trailing: Option<&str>) -> bool {
    if raw.starts_with('!') || raw.starts_with('?') {
        return true;
    }
    if trailing.map(looks_like_prose).unwrap_or(false) {
        return true;
    }
    if raw.chars().any(|c| PROSE_PUNCTUATION.contains(c)) {
        return true;
    }
    if !is_standard_tag(raw) {
        return false;
    }
    match trailing.map(str::trim) {
        None | Some("") | Some("/") => true,
        Some(t) => t.contains('='),
    }
}

fn custom_tag_res() -> &'static (Regex, Regex) {
    static RE: OnceLock<(Regex, Regex)> = OnceLock::new();
    RE.get_or_init(|| {
        (
            Regex::new(r#"<\s*/?\s*([^\s<>/="'&]+)(\s[^>]*)?/?\s*>"#).unwrap(),
            Regex::new(r#"(?i)&lt;\s*/?\s*([^\s<>/="'&;]+?)(\s[^&]*?)?/?\s*&gt;"#).unwrap(),
        )
    })
}

/// `_count_custom_tag_occurrences` / `_collect_custom_tag_names`.
fn custom_tags(text: &str, angle: bool, entities: bool) -> (usize, Vec<String>) {
    let (a, e) = custom_tag_res();
    let mut count = 0;
    let mut names: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut scan = |re: &Regex| {
        for c in re.captures_iter(text) {
            let raw = c.get(1).map(|m| m.as_str()).unwrap_or("");
            if !is_standard_tag_match(raw, c.get(2).map(|m| m.as_str())) {
                count += 1;
                if seen.insert(raw.to_lowercase()) {
                    names.push(raw.to_string());
                }
            }
        }
    };
    if angle {
        scan(a);
    }
    if entities {
        scan(e);
    }
    (count, names)
}

fn tag_preview(names: &[String], max: usize) -> String {
    let mut p = names.iter().take(max).map(|t| format!("<{t}>")).collect::<Vec<_>>().join(", ");
    if names.len() > max {
        p.push_str(&format!(" (+{} more)", names.len() - max));
    }
    p
}

/// The invalid / custom tag mismatch check (needs the source chapter).
pub fn invalid_tag_issues(translated_html: &str, source_html: Option<&str>, s: &QaCheckSettings) -> Vec<CheckIssue> {
    let mut out = Vec::new();
    let Some(src) = source_html.filter(|x| !x.is_empty()) else {
        return out;
    };
    if !s.check_invalid_tag_mismatch || translated_html.is_empty() {
        return out;
    }
    let (source_count, source_names) = custom_tags(src, true, true);
    let source_names: Vec<String> = source_names.into_iter().take(20).collect();
    let (angle, _) = custom_tags(translated_html, true, false);
    let (entity, _) = custom_tags(translated_html, false, true);
    let missing = source_count as i64 - (angle + entity) as i64;
    if missing > 0 {
        let text = if source_names.is_empty() {
            format!("source_custom_tags_missing_{missing}_of_{source_count}")
        } else {
            format!("source_custom_tags_missing_{missing}_of_{source_count}: {}", tag_preview(&source_names, 5))
        };
        out.push(issue("custom_tags", text, "", "medium"));
    }
    if angle > 0 {
        let (_, names) = custom_tags(translated_html, true, false);
        let names: Vec<String> = names.into_iter().take(5).collect();
        let text = if names.is_empty() {
            format!("invisible_html_tags_{angle}_found")
        } else {
            format!("invisible_html_tags_{angle}_found: {}", tag_preview(&names, 5))
        };
        out.push(issue("custom_tags", text, "", "medium"));
    }
    out
}

// ---------------------------------------------------------------------------
// Link targets (`_preservation_count_issues`, link part)
// ---------------------------------------------------------------------------

/// `<a href>` targets of a chapter, as `_normalize_preserved_reference` keeps them.
pub fn link_hrefs(html: &str) -> BTreeMap<String, usize> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r#"(?is)<a\b[^>]*?\shref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))"#).unwrap()
    });
    let mut out = BTreeMap::new();
    for c in re.captures_iter(html) {
        let v = c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3)).map(|m| m.as_str()).unwrap_or("");
        let r = unescape_entities(v).trim().replace('\\', "/");
        if !r.is_empty() {
            *out.entry(r).or_insert(0) += 1;
        }
    }
    out
}

fn counter_sub(a: &BTreeMap<String, usize>, b: &BTreeMap<String, usize>) -> Vec<String> {
    let mut out = Vec::new();
    for (k, n) in a {
        let left = n.saturating_sub(*b.get(k).unwrap_or(&0));
        for _ in 0..left {
            out.push(k.clone());
        }
    }
    out
}

fn short_ref(r: &str) -> String {
    if r.to_ascii_lowercase().starts_with("data:") {
        format!("{}...", head_chars(r, 32))
    } else {
        r.to_string()
    }
}

/// Lost or changed link targets against the source chapter (`check_link_targets`).
pub fn link_target_issues(translated_html: &str, source_html: Option<&str>, s: &QaCheckSettings) -> Vec<CheckIssue> {
    let mut out = Vec::new();
    let Some(src) = source_html.filter(|x| !x.is_empty()) else {
        return out;
    };
    if !s.check_missing_images || !s.check_link_targets || translated_html.is_empty() {
        return out;
    }
    let source = link_hrefs(src);
    let output = link_hrefs(translated_html);
    let missing = counter_sub(&source, &output);
    let unexpected = counter_sub(&output, &source);
    let src_total: usize = source.values().sum();
    let out_total: usize = output.values().sum();
    let list = |v: &[String], n: usize| v.iter().take(n).map(|r| short_ref(r)).collect::<Vec<_>>().join(", ");
    if !missing.is_empty() && !unexpected.is_empty() && src_total == out_total {
        out.push(issue(
            "links",
            format!("changed_link_targets_{}_found", missing.len().max(unexpected.len())),
            format!("missing: {}; unexpected: {}", list(&missing, 3), list(&unexpected, 3)),
            "medium",
        ));
    } else if !missing.is_empty() {
        out.push(issue(
            "links",
            format!("missing_link_targets_{}_lost_({out_total}/{src_total})", missing.len()),
            list(&missing, 5),
            "medium",
        ));
    } else if !unexpected.is_empty() {
        out.push(issue(
            "links",
            format!("changed_link_targets_{}_found", unexpected.len()),
            list(&unexpected, 5),
            "medium",
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Source -> output p / h tags (`check_missing_beautifulsoup_tags`)
// ---------------------------------------------------------------------------

const REVIEW_TAGS: [&str; 8] = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li"];

/// `_count_beautifulsoup_review_tags`: non-empty p / h1-h6 / li units (an `<hr>` and a
/// `<div class="u">` without such units inside count as p), as the SDLXLIFF viewer shows them.
pub fn review_tag_counts(html: &str) -> BTreeMap<String, usize> {
    struct Unit {
        name: String,
        has_text: bool,
        div_u: bool,
        disqualified: bool,
    }
    let mut units: Vec<Unit> = Vec::new();
    let mut stack: Vec<(String, Option<usize>)> = Vec::new();
    for tok in tokenize(html) {
        match tok {
            Tok::Open { name, self_closing, class_u } => {
                let review = REVIEW_TAGS.contains(&name.as_str()) || name == "hr";
                if review {
                    for (_, slot) in &stack {
                        if let Some(i) = slot {
                            if units[*i].div_u {
                                units[*i].disqualified = true;
                            }
                        }
                    }
                }
                let div_u = name == "div" && class_u;
                let slot = if review || div_u {
                    units.push(Unit { name: name.clone(), has_text: name == "hr", div_u, disqualified: false });
                    Some(units.len() - 1)
                } else {
                    None
                };
                if VOID_TAGS.contains(&name.as_str()) || self_closing || name == "hr" {
                    continue;
                }
                stack.push((name, slot));
            }
            Tok::Close { name } => {
                if let Some(pos) = stack.iter().rposition(|(n, _)| *n == name) {
                    stack.truncate(pos);
                }
            }
            Tok::Text(s) => {
                let u = unescape_entities(s);
                let visible: String = u
                    .chars()
                    .filter(|c| !matches!(c, '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}' | '\u{2060}'))
                    .map(|c| if c == '\u{a0}' { ' ' } else { c })
                    .collect();
                if visible.trim().is_empty() {
                    continue;
                }
                for (_, slot) in &stack {
                    if let Some(i) = slot {
                        units[*i].has_text = true;
                    }
                }
            }
            Tok::Hidden => {}
        }
    }
    let mut counts = BTreeMap::new();
    for u in units {
        if !u.has_text || (u.div_u && u.disqualified) {
            continue;
        }
        let name = if u.name == "div" || u.name == "hr" { "p".to_string() } else { u.name };
        *counts.entry(name).or_insert(0) += 1;
    }
    counts
}

/// `_missing_beautifulsoup_tags_issue`.
pub fn missing_review_tags_issue(
    source: &BTreeMap<String, usize>,
    output: &BTreeMap<String, usize>,
    s: &QaCheckSettings,
) -> Option<String> {
    let get = |m: &BTreeMap<String, usize>, k: &str| *m.get(k).unwrap_or(&0) as i64;
    if get(source, "p") + get(source, "li") < s.sdlxliff_min_source_paragraph_tags as i64 {
        return None;
    }
    let total_source: i64 = REVIEW_TAGS.iter().map(|t| get(source, t)).sum();
    let total_output: i64 = REVIEW_TAGS.iter().map(|t| get(output, t)).sum();
    let delta = total_output - total_source;
    if delta == 0 {
        return None;
    }
    if delta < 0 && total_source > 0 {
        let threshold = s.sdlxliff_tag_retention_threshold.clamp(0.0, 1.0);
        if total_output as f64 / total_source as f64 >= threshold {
            return None;
        }
    }
    if delta > 0 && total_source > 0 {
        let tolerance = s.sdlxliff_tag_surplus_tolerance.clamp(0.0, 1.0);
        if delta as f64 / total_source as f64 <= tolerance {
            return None;
        }
    }
    Some(format!("missing_tags: {total_source}/{total_output} ({delta:+})"))
}

/// The `<source>` segments of an SDLXLIFF sidecar, joined (their markup decoded).
fn sidecar_source_html(xml: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?s)<(?:[\w.-]+:)?source\b[^>]*>(.*?)</(?:[\w.-]+:)?source>").unwrap());
    re.captures_iter(xml)
        .map(|c| unescape_entities(c.get(1).map(|m| m.as_str()).unwrap_or("")))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The source -> output tag check: the chapter's `SDLXLIFF/<output name>.sdlxliff` sidecar next to
/// the output file gives the source units; without one, the source chapter does.
pub fn review_tag_issues(
    translated_html: &str,
    source_html: Option<&str>,
    output_path: &str,
    s: &QaCheckSettings,
) -> Vec<CheckIssue> {
    if !s.check_missing_beautifulsoup_tags || translated_html.is_empty() {
        return Vec::new();
    }
    let path = std::path::Path::new(output_path);
    let sidecar = match (path.parent(), path.file_name()) {
        (Some(dir), Some(name)) if !output_path.is_empty() => {
            let mut file = name.to_os_string();
            file.push(".sdlxliff");
            std::fs::read_to_string(dir.join("SDLXLIFF").join(file)).ok()
        }
        _ => None,
    };
    let source_counts = match (sidecar, source_html) {
        (Some(xml), _) => review_tag_counts(&sidecar_source_html(&xml)),
        (None, Some(src)) if !src.is_empty() => review_tag_counts(src),
        _ => return Vec::new(),
    };
    let output_counts = review_tag_counts(translated_html);
    missing_review_tags_issue(&source_counts, &output_counts, s)
        .map(|text| vec![issue("html_structure", text, "", "medium")])
        .unwrap_or_default()
}

/// Every toggled check on one chapter, in the order the Python scanner reports them.
pub fn chapter_check_issues(
    translated_html: &str,
    source_html: Option<&str>,
    output_path: &str,
    s: &QaCheckSettings,
    quick_scan: bool,
    html_file: bool,
) -> Vec<CheckIssue> {
    let text = visible_text(translated_html);
    let mut out = Vec::new();
    out.extend(glossary_leakage_issues(&text, s, quick_scan));
    if s.check_ai_artifacts {
        out.extend(ai_artifact_issues(&text, s));
    }
    out.extend(link_target_issues(translated_html, source_html, s));
    if html_file {
        out.extend(html_structure_issues(translated_html, source_html, s));
        out.extend(all_text_in_header_issue(translated_html, s));
        out.extend(review_tag_issues(translated_html, source_html, output_path, s));
        out.extend(invalid_tag_issues(translated_html, source_html, s));
    }
    out.extend(encoding_issues(&text, s));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on(f: impl Fn(&mut QaCheckSettings)) -> QaCheckSettings {
        let mut s = QaCheckSettings::default();
        f(&mut s);
        s
    }

    #[test]
    fn config_thresholds_drive_the_tag_and_spacing_checks() {
        let cfg = serde_json::json!({
            "qa_scanner_settings.check_missing_beautifulsoup_tags": true,
            "qa_scanner_settings.check_encoding_issues": true,
            "qa_scanner_settings.min_text_length_for_spacing": 20,
            "qa_scanner_settings.sdlxliff_tag_retention_threshold": 0.5,
            "qa_scanner_settings.sdlxliff_tag_surplus_tolerance": 0.5,
            "qa_scanner_settings.sdlxliff_min_source_paragraph_tags": 4,
        });
        let s = QaCheckSettings::from_lookup(&|k| cfg.get(k).cloned());
        // 4 source paragraphs, 3 kept: 75% retention passes a 0.5 threshold, not the 0.9 default
        let source = "<p>a</p><p>b</p><p>c</p><p>d</p>";
        let output = "<p>a</p><p>b</p><p>c d</p>";
        assert!(review_tag_issues(output, Some(source), "", &s).is_empty());
        let mut strict = s.clone();
        strict.sdlxliff_tag_retention_threshold = 0.9;
        assert_eq!(review_tag_issues(output, Some(source), "", &strict).len(), 1);
        // below the minimum source paragraph count the check does not run
        let mut few = strict.clone();
        few.sdlxliff_min_source_paragraph_tags = 5;
        assert!(review_tag_issues(output, Some(source), "", &few).is_empty());
        // one surplus tag of four: 25% passes a 0.5 tolerance
        assert!(review_tag_issues("<p>a</p><p>b</p><p>c</p><p>d</p><p>e</p>", Some(source), "", &s).is_empty());
        // spacing: 30 letters without spaces is flagged at a 20-character minimum, not at 100
        let text = "a".repeat(30);
        assert_eq!(encoding_issues(&text, &s).len(), 1);
        assert!(encoding_issues(&text, &QaCheckSettings::default()).is_empty());
        let off = serde_json::json!({"qa_scanner_settings.check_encoding_issues": false, "qa_scanner_settings.min_text_length_for_spacing": 20});
        assert!(encoding_issues(&text, &QaCheckSettings::from_lookup(&|k| off.get(k).cloned())).is_empty());
    }
    #[test]
    fn settings_read_from_config_with_python_defaults() {
        let s = QaCheckSettings::from_lookup(&|_| None);
        assert!(!s.check_ai_artifacts && s.check_glossary_leakage && s.check_all_text_in_header);
        assert_eq!(s.ai_artifact_patterns.len(), DEFAULT_AI_ARTIFACT_PATTERNS.len());
        let s = QaCheckSettings::from_lookup(&|k| match k {
            "qa_scanner_settings.check_ai_artifacts" => Some(Value::Bool(true)),
            "qa_scanner_settings.ai_artifact_patterns" => Some(serde_json::json!(["Hello"])),
            "qa_scanner_settings.check_link_targets" => Some(Value::from("true")),
            _ => None,
        });
        assert!(s.check_ai_artifacts && s.check_link_targets);
        assert_eq!(s.ai_artifact_patterns, vec!["Hello".to_string()]);
    }

    #[test]
    fn ai_artifacts_use_the_pattern_list_and_regex_setting() {
        let s = on(|s| s.check_ai_artifacts = true);
        let hit = ai_artifact_issues("Sure, here is the translation:\nChapter 1", &s);
        assert!(hit.iter().any(|i| i.text.starts_with("ai_artifact_leading_line")));
        // A word continuing the pattern is not a match ("Surely" is not "Sure").
        assert!(ai_artifact_issues("Surely he knew.\nMore text", &s).is_empty());
        // Narrative "Sure enough ..." with more than six words is not flagged.
        assert!(ai_artifact_issues("Sure enough, the rain came down hard that night.", &s).is_empty());
        // Custom list: "Sure" no longer listed.
        let custom = on(|s| s.ai_artifact_patterns = vec!["Greetings".into()]);
        assert!(ai_artifact_issues("Sure, here.\nx", &custom).is_empty());
        assert!(!ai_artifact_issues("Greetings, reader\nx", &custom).is_empty());
        // Regex mode.
        let re = on(|s| {
            s.ai_artifact_patterns = vec![r"Chapter\s+\d+:\s*Translated".into()];
            s.ai_artifact_patterns_are_regex = true;
        });
        assert!(!ai_artifact_issues("chapter 12: translated\nbody", &re).is_empty());
        let thinking = ai_artifact_issues("<think>plan</think>\nThe story", &s);
        assert!(thinking.iter().any(|i| i.text.starts_with("ai_thinking_tags")));
    }

    #[test]
    fn ai_artifact_check_is_off_by_default() {
        let html = "<html><body><p>Sure, here is the translation:</p><h1>Ch</h1><p>Body.</p></body></html>";
        let issues = chapter_check_issues(html, None, "", &QaCheckSettings::default(), true, true);
        assert!(!issues.iter().any(|i| i.class == "ai_artifact"));
        let s = on(|s| s.check_ai_artifacts = true);
        let issues = chapter_check_issues(html, None, "", &s, true, true);
        assert!(issues.iter().any(|i| i.class == "ai_artifact"));
    }

    #[test]
    fn encoding_check_flags_unspaced_text_only_when_on() {
        let text = "a".repeat(300);
        assert!(encoding_issues(&text, &QaCheckSettings::default()).is_empty());
        // PySide6 default of the translation-artifact switch (QA_Scanner_GUI.py) is on.
        assert!(QaCheckSettings::default().check_translation_artifacts);
        let s = on(|s| s.check_encoding_issues = true);
        assert_eq!(encoding_issues(&text, &s)[0].text, "no_spacing_or_linebreaks");
    }

    #[test]
    fn glossary_leakage_skips_quick_scan_and_honours_toggle() {
        let text = "type,raw_name,translated_name,gender,description\ncharacter,\u{AC15}\u{C2DC},Kang,male,x";
        let s = QaCheckSettings::default();
        assert!(glossary_leakage_issues(text, &s, true).is_empty());
        let found = glossary_leakage_issues(text, &s, false);
        assert_eq!(found[0].text, "CRITICAL_glossary_leakage_detected");
        let off = on(|s| s.check_glossary_leakage = false);
        assert!(glossary_leakage_issues(text, &off, false).is_empty());
    }

    #[test]
    fn html_structure_body_header_and_nesting_settings() {
        let body_unclosed = "<html><body><h1>T</h1><p>x</p></html>";
        assert!(!html_structure_codes(body_unclosed, false).contains(&"incomplete_html_structure"));
        assert!(html_structure_codes(body_unclosed, true).contains(&"incomplete_html_structure"));

        let no_header = "<html><body><p>Some words in a paragraph here today.</p></body></html>";
        let s = QaCheckSettings::default();
        let found = html_structure_issues(no_header, Some("<h1>Source</h1><p>x</p>"), &s);
        assert!(found.iter().any(|i| i.text == "missing_header_tags"));
        // Not flagged when the source had no header either, or with the setting off.
        assert!(!html_structure_issues(no_header, Some("<p>x</p>"), &s).iter().any(|i| i.text == "missing_header_tags"));
        let off = on(|s| s.check_missing_header_tags = false);
        assert!(!html_structure_issues(no_header, None, &off).iter().any(|i| i.text == "missing_header_tags"));

        let nested = "<html><body><h1>T</h1><p>a<div>b</div></p></body></html>";
        assert!(!html_structure_issues(nested, None, &s).iter().any(|i| i.text == "invalid_nesting"));
        let nest_on = on(|s| s.check_invalid_nesting = true);
        assert!(html_structure_issues(nested, None, &nest_on).iter().any(|i| i.text == "invalid_nesting"));
        let li = "<html><body><h1>T</h1><li>loose</li></body></html>";
        assert!(html_structure_codes(li, false).contains(&"invalid_nesting"));
    }

    #[test]
    fn all_text_in_one_header_is_flagged() {
        let long = "word ".repeat(80);
        let html = format!("<html><body><h1>{long}</h1><p>tail</p></body></html>");
        let found = all_text_in_header_issue(&html, &QaCheckSettings::default()).unwrap();
        assert!(found.text.starts_with("all_text_in_h1_"));
        let off = on(|s| s.check_all_text_in_header = false);
        assert!(all_text_in_header_issue(&html, &off).is_none());
        let fine = format!("<html><body><h1>Title</h1><p>{long}</p></body></html>");
        assert!(all_text_in_header_issue(&fine, &QaCheckSettings::default()).is_none());
    }

    #[test]
    fn custom_tags_missing_and_invisible() {
        let src = "<p>He used &lt;concept&gt; and &lt;mana&gt;.</p>";
        let tr_lost = "<p>He used it.</p>";
        let tr_angle = "<p>He used <concept> and <mana>.</p>";
        let s = on(|s| s.check_invalid_tag_mismatch = true);
        assert!(invalid_tag_issues(tr_lost, Some(src), &QaCheckSettings::default()).is_empty());
        let lost = invalid_tag_issues(tr_lost, Some(src), &s);
        assert!(lost[0].text.starts_with("source_custom_tags_missing_2_of_2: <concept>, <mana>"));
        let inv = invalid_tag_issues(tr_angle, Some(src), &s);
        assert!(inv.iter().any(|i| i.text.starts_with("invisible_html_tags_2_found")));
        // Angle-bracket prose is not a tag.
        assert_eq!(custom_tags("<\u{B0B4}\u{D1B5}\u{C790} \u{C815}\u{CCB4}>", true, true).0, 0);
    }

    #[test]
    fn link_targets_only_with_the_setting() {
        let src = r#"<p><a href="ch2.xhtml#n1">1</a> <a href="https://x.org">x</a></p>"#;
        let tr = r#"<p><a href="ch2.xhtml#n1">1</a> x</p>"#;
        assert!(link_target_issues(tr, Some(src), &QaCheckSettings::default()).is_empty());
        let s = on(|s| s.check_link_targets = true);
        let found = link_target_issues(tr, Some(src), &s);
        assert_eq!(found[0].text, "missing_link_targets_1_lost_(1/2)");
        let changed = r#"<p><a href="ch2.xhtml#n1">1</a> <a href="https://y.org">x</a></p>"#;
        assert_eq!(link_target_issues(changed, Some(src), &s)[0].text, "changed_link_targets_1_found");
    }

    #[test]
    fn missing_beautifulsoup_tags_compares_source_and_output_units() {
        let counts = review_tag_counts(
            r#"<h1>T</h1><p>a</p><p> </p><hr/><div class="u">x</div><div class="u"><p>y</p></div><li>z</li>"#,
        );
        assert_eq!(counts.get("h1"), Some(&1));
        // a, hr, the plain class="u" div and the inner p of the second div.
        assert_eq!(counts.get("p"), Some(&4));
        assert_eq!(counts.get("li"), Some(&1));

        let src: String = (0..30).map(|i| format!("<p>line {i}</p>")).collect();
        let short: String = (0..20).map(|i| format!("<p>line {i}</p>")).collect();
        let off = QaCheckSettings::default();
        assert!(review_tag_issues(&short, Some(&src), "", &off).is_empty());
        let s = on(|s| s.check_missing_beautifulsoup_tags = true);
        let found = review_tag_issues(&short, Some(&src), "", &s);
        assert_eq!(found[0].text, "missing_tags: 30/20 (-10)");
        // Within the retention threshold (0.9): no issue.
        let close: String = (0..28).map(|i| format!("<p>line {i}</p>")).collect();
        assert!(review_tag_issues(&close, Some(&src), "", &s).is_empty());
        // Fewer than 20 source paragraphs: not checked.
        let small: String = (0..10).map(|i| format!("<p>{i}</p>")).collect();
        assert!(review_tag_issues("<p>x</p>", Some(&small), "", &s).is_empty());
        // The SDLXLIFF sidecar gives the source units when there is one.
        let dir = std::env::temp_dir().join(format!("qa_review_tags_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("SDLXLIFF")).unwrap();
        let units: String = (0..25)
            .map(|i| format!("<trans-unit id=\"{i}\"><source>&lt;p&gt;s{i}&lt;/p&gt;</source></trans-unit>"))
            .collect();
        std::fs::write(dir.join("SDLXLIFF").join("ch1.html.sdlxliff"), format!("<xliff><body>{units}</body></xliff>")).unwrap();
        let out = dir.join("ch1.html");
        let found = review_tag_issues(&short, None, out.to_str().unwrap(), &s);
        assert_eq!(found[0].text, "missing_tags: 25/20 (-5)");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
