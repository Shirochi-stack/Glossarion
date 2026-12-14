//! Response clean-up from PySide6's translation path: Remove AI Artifacts
//! (`ContentProcessor.clean_ai_artifacts`, levels off/low/medium/high), the missing tag bracket
//! repair (`_empty_attr_fix.fix_missing_tag_bracket`) and the Number Spacing Tokenization Fix
//! (`NUMBER_SPACING_TOKEN_FIX` 1 = standard, 2 = standard + caps).

use glossarion_core::config::ConfigStore;
use regex::Regex;
use serde_json::Value;
use std::sync::OnceLock;

/// The response fixes a run applies, read once from Settings.
#[derive(Debug, Clone)]
pub struct ResponseFixes {
    /// `off`, `low`, `medium` or `high`.
    pub artifacts_level: String,
    pub fix_missing_bracket: bool,
    /// 0 off, 1 standard, 2 standard + caps.
    pub number_spacing: u8,
}

impl ResponseFixes {
    pub fn load(cfg: &ConfigStore) -> Self {
        let number_spacing = match cfg.get("number_spacing_token_fix").ok().flatten() {
            Some(Value::Number(n)) => n.as_u64().unwrap_or(0),
            Some(Value::String(s)) => s.trim().parse::<u64>().unwrap_or(0),
            // An older saved switch: on is "1" (standard), as owner_state.py maps it.
            Some(Value::Bool(b)) => u64::from(b),
            _ => 0,
        };
        Self {
            artifacts_level: ai_artifacts_level(cfg),
            fix_missing_bracket: cfg.get_bool_any(&["fix_missing_tag_bracket"], true),
            number_spacing: if number_spacing <= 2 { number_spacing as u8 } else { 0 },
        }
    }

    /// The bracket repair, then Remove AI Artifacts, in PySide6's order.
    pub fn clean(&self, text: &str) -> String {
        let text = if self.fix_missing_bracket {
            fix_missing_tag_bracket(text)
        } else {
            text.to_string()
        };
        clean_ai_artifacts(&text, &self.artifacts_level)
    }

    /// The Number Spacing Tokenization Fix on the finished chapter.
    pub fn space_numbers(&self, text: &str) -> String {
        number_spacing_fix(text, self.number_spacing)
    }
}

/// Remove AI Artifacts level: `REMOVE_AI_ARTIFACTS` (off/low/medium/high; `true` is medium as in
/// Glossarion's backward compatibility), else the older `remove_ai_artifacts` value, else off.
pub fn ai_artifacts_level(cfg: &ConfigStore) -> String {
    let normalize = |s: &str| -> Option<String> {
        let lc = s.trim().to_ascii_lowercase();
        match lc.as_str() {
            "" => None,
            "off" | "none" | "false" | "0" => Some("off".into()),
            "light" | "low" => Some("low".into()),
            "medium" | "true" | "1" => Some("medium".into()),
            "strong" | "high" => Some("high".into()),
            _ => None,
        }
    };
    match cfg.get("REMOVE_AI_ARTIFACTS").ok().flatten() {
        Some(Value::String(s)) => {
            if let Some(level) = normalize(&s) {
                return level;
            }
        }
        Some(Value::Bool(b)) => return if b { "medium".into() } else { "off".into() },
        _ => {}
    }
    cfg.get_str("remove_ai_artifacts")
        .and_then(|s| normalize(&s))
        .unwrap_or_else(|| "off".into())
}

fn re(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("valid regex"))
}

/// `_remove_thinking_tags`: every thinking / reasoning block and stray code fences.
fn remove_thinking_tags(text: &str) -> String {
    static TAGS: OnceLock<Vec<Regex>> = OnceLock::new();
    let tags = TAGS.get_or_init(|| {
        [
            r"(?is)<thinking>.*?</thinking>",
            r"(?is)<think>.*?</think>",
            r"(?is)<thoughts>.*?</thoughts>",
            r"(?is)<reasoning>.*?</reasoning>",
            r"(?is)<analysis>.*?</analysis>",
            r"(?is)<reflection>.*?</reflection>",
            r"(?is)<\|thinking\|>.*?</\|thinking\|>",
            r"(?is)\[thinking\].*?\[/thinking\]",
            r"(?is)\[THINKING\].*?\[/THINKING\]",
            r"(?is)\[ANALYSIS\].*?\[/ANALYSIS\]",
        ]
        .iter()
        .map(|p| Regex::new(p).expect("valid regex"))
        .collect()
    });
    static FENCE_OPEN: OnceLock<Regex> = OnceLock::new();
    static FENCE_CLOSE: OnceLock<Regex> = OnceLock::new();
    static FENCE_ALONE: OnceLock<Regex> = OnceLock::new();
    static BLANKS: OnceLock<Regex> = OnceLock::new();
    let mut out = text.to_string();
    let mut removed = 0usize;
    for tag in tags {
        let n = tag.find_iter(&out).count();
        if n > 0 {
            out = tag.replace_all(&out, "").into_owned();
            removed += n;
        }
    }
    let fences: [(&Regex, &str); 3] = [
        (re(&FENCE_OPEN, r"(?m)^```\w*[^\S\n]*\n"), "\n"),
        (re(&FENCE_CLOSE, r"(?m)\n```\s*$"), ""),
        (re(&FENCE_ALONE, r"(?m)^```\w*\s*$"), ""),
    ];
    for (pattern, replacement) in fences {
        let n = pattern.find_iter(&out).count();
        if n > 0 {
            out = pattern.replace_all(&out, replacement).into_owned();
            removed += n;
        }
    }
    if removed > 0 {
        out = re(&BLANKS, r"\n\s*\n\s*\n").replace_all(&out, "\n\n").into_owned();
        out = out.trim().to_string();
    }
    out
}

/// `ContentProcessor.clean_ai_artifacts`: off strips `<think>`/`<thinking>` only; low strips every
/// thinking block and code fence; medium also drops a first line that is a role prefix,
/// `[PART n/m]`, a code fence or `<!DOCTYPE` (when real content follows) and a lone
/// html/text/content/translation/output word; high also drops conversational filler
/// ("Sure", "Here is", "I'll translate", "Translation note" ...). Split markers survive.
pub fn clean_ai_artifacts(text: &str, level: &str) -> String {
    static THINK: OnceLock<Regex> = OnceLock::new();
    static THINKING: OnceLock<Regex> = OnceLock::new();
    static SPLIT: OnceLock<Regex> = OnceLock::new();
    let level = level.trim().to_ascii_lowercase();
    let mut out = re(&THINK, r"(?is)<think>.*?</think>").replace_all(text, "").trim().to_string();
    out = re(&THINKING, r"(?is)<thinking>.*?</thinking>")
        .replace_all(&out, "")
        .trim()
        .to_string();
    if !matches!(level.as_str(), "low" | "medium" | "high") {
        return out;
    }
    // Protect request-merging split markers.
    let split_re = re(&SPLIT, r#"(?is)<h1[^>]*id="split-\d+"[^>]*>.*?SPLIT MARKER.*?</h1>"#);
    let mut markers: Vec<String> = Vec::new();
    if split_re.is_match(&out) {
        out = split_re
            .replace_all(&out, |caps: &regex::Captures| {
                let id = format!("__SPLIT_MARKER_{}__", markers.len());
                markers.push(caps[0].to_string());
                id
            })
            .into_owned();
    }
    let restore = |t: String| -> String {
        let mut t = t;
        for (i, m) in markers.iter().enumerate() {
            t = t.replace(&format!("__SPLIT_MARKER_{i}__"), m);
        }
        t
    };
    out = remove_thinking_tags(&out);
    if level == "low" {
        return restore(out);
    }
    let mut lines: Vec<&str> = out.split('\n').collect();
    while lines.first().map(|l| l.trim().is_empty()).unwrap_or(false) {
        lines.remove(0);
    }
    if lines.is_empty() {
        return restore(out);
    }
    let first_line = lines[0].trim();
    static MEDIUM: OnceLock<Vec<Regex>> = OnceLock::new();
    static HIGH: OnceLock<Vec<Regex>> = OnceLock::new();
    let medium = MEDIUM.get_or_init(|| {
        [
            r"(?i)^(?:System|Assistant|AI|User|Human|Model)\s*:",
            r"(?i)^\[PART\s+\d+/\d+\]",
            r"(?i)^```(?:html|xml|text)?\s*$",
            r"(?i)^<!DOCTYPE",
        ]
        .iter()
        .map(|p| Regex::new(p).expect("valid regex"))
        .collect()
    });
    let high = HIGH.get_or_init(|| {
        [
            r"(?i)^(?:Sure|Okay|Understood|Of course|Got it|Alright|Certainly|Here's|Here is)",
            r"(?i)^(?:I'll|I will|Let me) (?:translate|help|assist)",
            r"(?i)^(?:Translation note|Note|Here's the translation|I've translated)",
        ]
        .iter()
        .map(|p| Regex::new(p).expect("valid regex"))
        .collect()
    });
    static CONTENT: OnceLock<Vec<Regex>> = OnceLock::new();
    let content = CONTENT.get_or_init(|| {
        [
            r"(?i)<h[1-6]",
            r"(?i)Chapter\s+\d+",
            r"第\s*\d+\s*[章節話话回]",
            r"제\s*\d+\s*[장화]",
            r"(?i)<p>",
        ]
        .iter()
        .map(|p| Regex::new(p).expect("valid regex"))
        .collect()
    });
    let patterns: Vec<&Regex> = if level == "high" {
        medium.iter().chain(high.iter()).collect()
    } else {
        medium.iter().collect()
    };
    let remaining = lines[1..].join("\n");
    if patterns.iter().any(|p| p.is_match(first_line)) && !remaining.trim().is_empty() {
        let meaningful = content.iter().any(|c| c.is_match(&remaining))
            || remaining.trim().chars().count() > 50;
        if meaningful {
            return restore(remaining.trim_start().to_string());
        }
    }
    if matches!(
        first_line.to_lowercase().as_str(),
        "html" | "text" | "content" | "translation" | "output"
    ) && !remaining.trim().is_empty()
    {
        return restore(remaining.trim_start().to_string());
    }
    restore(lines.join("\n"))
}

const BRACKET_TAGS: &str = r"(?:p|h[1-6]|li|div|blockquote)";
const BRACKET_QUOTES: &str = "\"'\u{201c}\u{2018}\u{300c}\u{300e}";

fn replace_fancy(
    re: &fancy_regex::Regex,
    text: &str,
    mut f: impl FnMut(&fancy_regex::Captures) -> String,
) -> (String, usize) {
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    let mut n = 0usize;
    for caps in re.captures_iter(text) {
        let Ok(caps) = caps else { break };
        let Some(m) = caps.get(0) else { continue };
        out.push_str(&text[last..m.start()]);
        out.push_str(&f(&caps));
        last = m.end();
        n += 1;
    }
    out.push_str(&text[last..]);
    (out, n)
}

/// `_rebuild_parsed_bracket`: a parsed `<p"word a="" b="">` back into a visible paragraph.
fn rebuild_parsed_bracket(tag: &str, inner: &str) -> String {
    let mut words: Vec<String> = Vec::new();
    let mut last_word = String::new();
    for token in inner.split_whitespace() {
        let word = token
            .strip_suffix("=\"\"")
            .or_else(|| token.strip_suffix("=''"))
            .unwrap_or(token);
        let cut = match (word.find('<'), word.find("&lt;")) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let Some(pos) = cut {
            let w = &word[..pos];
            if !w.is_empty() {
                last_word = w.to_string();
            }
        } else if !word.is_empty() && !word.eq_ignore_ascii_case(tag) {
            words.push(word.to_string());
        }
    }
    if !last_word.is_empty() {
        words.push(last_word);
    }
    let body = words.join(" ");
    let mut fixed = String::with_capacity(body.len());
    let mut done = false;
    for c in body.chars() {
        if !done && c.is_alphabetic() {
            fixed.extend(c.to_uppercase());
            done = true;
        } else {
            fixed.push(c);
        }
    }
    format!("<{tag}>{fixed}</{tag}>")
}

/// `fix_missing_tag_bracket`: restore the `>` an LLM dropped between a tag name and a quote
/// (`<p"Well."</p>` -> `<p>"Well."</p>`), and rebuild the form an HTML parser already mangled.
pub fn fix_missing_tag_bracket(text: &str) -> String {
    static RAW: OnceLock<Regex> = OnceLock::new();
    static PARSED: OnceLock<fancy_regex::Regex> = OnceLock::new();
    static PARSED_CLOSE: OnceLock<Regex> = OnceLock::new();
    static BREAK: OnceLock<Regex> = OnceLock::new();
    let raw = RAW.get_or_init(|| {
        Regex::new(&format!("(?i)<({BRACKET_TAGS})([{BRACKET_QUOTES}])")).expect("valid regex")
    });
    if text.is_empty() || !raw.is_match(text) {
        return text.to_string();
    }
    let parsed = PARSED.get_or_init(|| {
        fancy_regex::Regex::new(&format!(
            r#"(?i)<({BRACKET_TAGS})([{BRACKET_QUOTES}](?:(?!&gt;)[^>])*?=(?:""|'')(?:(?!&gt;)[^>])*)(?:>|&gt;)"#
        ))
        .expect("valid regex")
    });
    let (text_now, _) = replace_fancy(parsed, text, |caps| {
        rebuild_parsed_bracket(
            caps.get(1).map(|m| m.as_str()).unwrap_or("p"),
            caps.get(2).map(|m| m.as_str()).unwrap_or(""),
        )
    });
    let close = re(
        &PARSED_CLOSE,
        &format!("(?i)</{BRACKET_TAGS}[{BRACKET_QUOTES}][^>]*>"),
    );
    let text_now = close.replace_all(&text_now, "").into_owned();
    let text_now = re(&BREAK, r#"(?i)<br=(?:""|'')\s*/?>"#)
        .replace_all(&text_now, "<br/>")
        .into_owned();
    raw.replace_all(&text_now, "<${1}>${2}").into_owned()
}

/// Number Spacing Tokenization Fix: `Chapter7` -> `Chapter 7` (mode 1, words with a lower-case
/// letter) and also `MP3` -> `MP 3` (mode 2), never inside a tag.
pub fn number_spacing_fix(text: &str, mode: u8) -> String {
    static STANDARD: OnceLock<fancy_regex::Regex> = OnceLock::new();
    static CAPS: OnceLock<fancy_regex::Regex> = OnceLock::new();
    const PUNCT: &str = "[^\\w\\s\"'\u{300c}\u{300d}\u{300e}\u{300f}\u{201c}\u{201d}\u{2018}\u{2019}\u{ab}\u{bb}<>\\[\\]{}(),\\-\u{2014}]*";
    const TAIL: &str = r"(\d+)(?=$|[^a-zA-Z]|(?:st|nd|rd|th)(?![a-zA-Z]))(?![^<]*>)";
    let re = match mode {
        1 => STANDARD.get_or_init(|| {
            fancy_regex::Regex::new(&format!(
                r"(?<![a-zA-Z0-9])([a-zA-Z]*[a-z][a-zA-Z]*{PUNCT}){TAIL}"
            ))
            .expect("valid regex")
        }),
        2 => CAPS.get_or_init(|| {
            fancy_regex::Regex::new(&format!(
                r"(?<![a-zA-Z0-9])((?:[a-zA-Z]*[a-z][a-zA-Z]*|[A-Z]+){PUNCT}){TAIL}"
            ))
            .expect("valid regex")
        }),
        _ => return text.to_string(),
    };
    replace_fancy(re, text, |caps| {
        format!(
            "{} {}",
            caps.get(1).map(|m| m.as_str()).unwrap_or(""),
            caps.get(2).map(|m| m.as_str()).unwrap_or("")
        )
    })
    .0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_spacing_reads_a_saved_bool() {
        let cfg = ConfigStore::new(glossarion_core::db::Db::open_in_memory().unwrap());
        let set = |v: Value| {
            let mut up = serde_json::Map::new();
            up.insert("number_spacing_token_fix".into(), v);
            cfg.patch(&up).unwrap();
            ResponseFixes::load(&cfg).number_spacing
        };
        assert_eq!(set(Value::Bool(true)), 1);
        assert_eq!(set(Value::Bool(false)), 0);
        assert_eq!(set(Value::String("2".into())), 2);
    }

    #[test]
    fn artifact_levels_follow_glossarion() {
        let text = "<think>plan</think>Sure, here you go.\n<p>Body text of the chapter.</p>";
        assert_eq!(
            clean_ai_artifacts(text, "off"),
            "Sure, here you go.\n<p>Body text of the chapter.</p>"
        );
        assert_eq!(
            clean_ai_artifacts(text, "medium"),
            "Sure, here you go.\n<p>Body text of the chapter.</p>"
        );
        assert_eq!(clean_ai_artifacts(text, "high"), "<p>Body text of the chapter.</p>");
        assert_eq!(
            clean_ai_artifacts("Assistant: ok\n<h1>Chapter 1</h1>", "medium"),
            "<h1>Chapter 1</h1>"
        );
        assert_eq!(
            clean_ai_artifacts("<reasoning>x</reasoning>```html\n<p>a</p>\n```", "low"),
            "<p>a</p>"
        );
        assert_eq!(clean_ai_artifacts("html\n<p>a</p>", "medium"), "<p>a</p>");
        let split = "Assistant: x\n<h1 id=\"split-1\">SPLIT MARKER</h1>\n<p>Body text that is long enough here.</p>";
        assert!(clean_ai_artifacts(split, "medium").starts_with("<h1 id=\"split-1\">SPLIT MARKER</h1>"));
    }

    #[test]
    fn missing_tag_bracket_is_restored() {
        assert_eq!(
            fix_missing_tag_bracket("<p\"Well, it's just a part.\"</p>"),
            "<p>\"Well, it's just a part.\"</p>"
        );
        assert_eq!(
            fix_missing_tag_bracket("<p\"well, a=\"\" it's=\"\" just=\"\" p=\"\" part.\"<=\"\">"),
            "<p>\"Well, a it's just part.\"</p>"
        );
        assert_eq!(fix_missing_tag_bracket("<p>fine</p>"), "<p>fine</p>");
    }

    #[test]
    fn number_spacing_modes() {
        assert_eq!(number_spacing_fix("Chapter7 begins", 1), "Chapter 7 begins");
        assert_eq!(number_spacing_fix("MP3 player", 1), "MP3 player");
        assert_eq!(number_spacing_fix("MP3 player", 2), "MP 3 player");
        assert_eq!(number_spacing_fix("<img src=\"a7.png\">", 1), "<img src=\"a7.png\">");
        assert_eq!(number_spacing_fix("Chapter7", 0), "Chapter7");
        assert_eq!(number_spacing_fix("the 21st", 1), "the 21st");
    }
}
