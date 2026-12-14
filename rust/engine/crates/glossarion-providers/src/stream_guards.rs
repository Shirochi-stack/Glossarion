use reqwest::header::HeaderMap;
use serde_json::Value;
use std::collections::HashMap;
use std::time::Instant;

/// Legacy-parity AI refusal patterns (case-insensitive substring checks on short/medium responses).
pub const DEFAULT_REFUSAL_PATTERNS: &[&str] = &[
    "i cannot fulfill this request",
    "i can't fulfill this request",
    "i cannot assist with that",
    "i can't assist with that",
    "i cannot translate this",
    "i can't translate this",
    "i am unable to translate",
    "i'm unable to translate",
    "i cannot comply with this request",
    "i cannot generate this content",
    "i cannot produce this content",
    "i cannot provide a translation",
    "as an ai language model",
    "as an ai, i cannot",
    "violates my safety guidelines",
    "against my usage policies",
    "against my ethical guidelines",
    "explicit sexual content",
    "sexually explicit content",
    "cannot process this content",
    "i must decline to translate",
    "i have to decline",
    "sorry, but i cannot",
    "i apologize, but i cannot",
    "i'm sorry, i cannot",
    "i'm sorry, but i can't",
    "content policy",
    "safety policy",
    "prohibited content",
];

/// Detect if a model response is an AI safety refusal rather than an actual translation.
/// Only responses shorter than `max_len` chars are checked (Glossarion's `_check_for_refusal_patterns`:
/// "Refusal Pattern Length Limit", `refusal_pattern_length_limit`, 0 or less means 1000), so a long
/// chapter that quotes such a phrase is never taken for a refusal.
pub fn detect_refusal(text: &str, custom_patterns: &[String], max_len: usize) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let limit = if max_len == 0 { 1000 } else { max_len };
    if text.chars().count() >= limit {
        return None;
    }
    let lc = trimmed.to_ascii_lowercase();
    for pat in DEFAULT_REFUSAL_PATTERNS {
        if lc.contains(pat) {
            return Some((*pat).to_string());
        }
    }
    for pat in custom_patterns {
        let p = pat.trim().to_ascii_lowercase();
        if !p.is_empty() && lc.contains(&p) {
            return Some(p);
        }
    }
    None
}

/// Comprehensive `Retry-After` extraction matching Legacy `server_retry_after_seconds`:
/// checks `retry-after-ms`, `Retry-After` (delta seconds or RFC2822 HTTP-date),
/// Gemini `RetryInfo.retryDelay` (`"12s"` / `"12.5s"`), and `"try again in XmYs"` body text.
pub fn parse_retry_after(headers: &HeaderMap, body: &str) -> Option<u64> {
    // 1. retry-after-ms header
    if let Some(val) = headers.get("retry-after-ms").and_then(|v| v.to_str().ok()) {
        if let Ok(ms) = val.trim().parse::<f64>() {
            if ms > 0.0 {
                return Some(((ms / 1000.0).ceil() as u64).clamp(1, 300));
            }
        }
    }
    // 2. retry-after header (integer seconds, float seconds, or RFC2822 HTTP-date)
    if let Some(val) = headers.get("retry-after").and_then(|v| v.to_str().ok()) {
        let s = val.trim();
        if let Ok(secs) = s.parse::<f64>() {
            if secs > 0.0 {
                return Some((secs.ceil() as u64).clamp(1, 300));
            }
        }
        if let Ok(dt) = chrono::DateTime::parse_from_rfc2822(s) {
            let diff = dt.timestamp() - chrono::Utc::now().timestamp();
            if diff > 0 {
                return Some((diff as u64).clamp(1, 300));
            }
        }
    }
    // 3. Gemini JSON `RetryInfo` -> `retryDelay`: "15s" or "15.2s"
    if let Ok(val) = serde_json::from_str::<Value>(body) {
        if let Some(details) = val.pointer("/error/details").and_then(|v| v.as_array()) {
            for d in details {
                if let Some(delay) = d.get("retryDelay").and_then(|v| v.as_str()) {
                    let num = delay.trim().trim_end_matches('s');
                    if let Ok(secs) = num.parse::<f64>() {
                        if secs > 0.0 {
                            return Some((secs.ceil() as u64).clamp(1, 300));
                        }
                    }
                }
            }
        }
    }
    // 4. OpenAI / Groq / Anthropic body text: "try again in 1m15s" or "retry in 12.5s" or "retry_after=12s"
    static RE_MIN_SEC: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE_MIN_SEC.get_or_init(|| {
        regex::Regex::new(r"(?i)(?:try again in|retry(?:\s+after|\s+in)?|retry_after=)\s*(?:(\d+)\s*m\s*)?(\d+(?:\.\d+)?)\s*s").unwrap()
    });
    if let Some(cap) = re.captures(body) {
        let mins = cap
            .get(1)
            .and_then(|m| m.as_str().parse::<u64>().ok())
            .unwrap_or(0);
        let secs = cap
            .get(2)
            .and_then(|m| m.as_str().parse::<f64>().ok())
            .unwrap_or(0.0);
        let total = mins * 60 + secs.ceil() as u64;
        if total > 0 {
            return Some(total.clamp(1, 300));
        }
    }
    None
}

/// Safe case-insensitive extraction of thinking blocks (`<think>`, `<thinking>`, `<thought>`, `<reasoning>`)
/// and outer markdown code fences.
/// Unlike naive truncation, an unclosed opening tag NEVER wipes out the remaining response.
pub fn extract_thinking_and_content(raw: &str) -> (String, String) {
    static CLOSED_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static OPEN_DANGLING_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let closed_re = CLOSED_RE.get_or_init(|| {
        regex::Regex::new(
            r"(?is)<(think|thinking|thought|reasoning)\b[^>]*>(.*?)</(?:think|thinking|thought|reasoning)>",
        )
        .unwrap()
    });
    let open_dangling_re = OPEN_DANGLING_RE.get_or_init(|| {
        regex::Regex::new(r"(?is)</?(?:think|thinking|thought|reasoning)\b[^>]*>").unwrap()
    });

    let mut thinking_parts = Vec::new();
    for cap in closed_re.captures_iter(raw) {
        let inner = cap[2].trim();
        if !inner.is_empty() {
            thinking_parts.push(inner.to_string());
        }
    }
    let without_closed = closed_re.replace_all(raw, "");
    // If an unclosed opening tag remains, strip ONLY the tag marker (never truncate the rest of the text!)
    let without_tags = open_dangling_re.replace_all(&without_closed, "");
    let trimmed = without_tags.trim();
    let content = strip_outer_markdown_fence(trimmed);
    (content, thinking_parts.join("\n\n"))
}

pub fn strip_outer_markdown_fence(trimmed: &str) -> String {
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(nl) = rest.find('\n') {
            let body = &rest[nl + 1..];
            if let Some(stripped) = body.trim_end().strip_suffix("```") {
                return stripped.trim().to_string();
            }
        }
    }
    trimmed.to_string()
}

/// Stateful streaming parser that splits inline `<think>...</think>` blocks emitted inside
/// `delta.content` into separate `(content_chunk, thinking_chunk)` streams.
#[derive(Default)]
pub struct InlineThinkParser {
    in_think: bool,
    pending: String,
}

impl InlineThinkParser {
    pub fn push(&mut self, chunk: &str) -> (String, String) {
        self.pending.push_str(chunk);
        let mut out_content = String::new();
        let mut out_thinking = String::new();

        loop {
            let lc = self.pending.to_ascii_lowercase();
            if !self.in_think {
                // Find earliest opening tag
                let open_pos = ["<think>", "<thinking>", "<thought>"]
                    .iter()
                    .filter_map(|tag| lc.find(tag).map(|pos| (pos, tag.len())))
                    .min_by_key(|&(pos, _)| pos);
                if let Some((pos, len)) = open_pos {
                    out_content.push_str(&self.pending[..pos]);
                    self.pending.drain(..pos + len);
                    self.in_think = true;
                    continue;
                }
                // Keep up to 11 trailing chars if they might be a partial opening tag
                let safe = self
                    .pending
                    .rfind('<')
                    .filter(|&p| self.pending.len() - p <= 12);
                if let Some(cut) = safe {
                    out_content.push_str(&self.pending[..cut]);
                    self.pending.drain(..cut);
                } else {
                    out_content.push_str(&self.pending);
                    self.pending.clear();
                }
                break;
            } else {
                let close_pos = ["</think>", "</thinking>", "</thought>"]
                    .iter()
                    .filter_map(|tag| lc.find(tag).map(|pos| (pos, tag.len())))
                    .min_by_key(|&(pos, _)| pos);
                if let Some((pos, len)) = close_pos {
                    out_thinking.push_str(&self.pending[..pos]);
                    self.pending.drain(..pos + len);
                    self.in_think = false;
                    continue;
                }
                let safe = self
                    .pending
                    .rfind('<')
                    .filter(|&p| self.pending.len() - p <= 13);
                if let Some(cut) = safe {
                    out_thinking.push_str(&self.pending[..cut]);
                    self.pending.drain(..cut);
                } else {
                    out_thinking.push_str(&self.pending);
                    self.pending.clear();
                }
                break;
            }
        }
        (out_content, out_thinking)
    }

    pub fn flush(&mut self) -> (String, String) {
        let rest = std::mem::take(&mut self.pending);
        if self.in_think {
            // Unclosed think tag at stream end: emit as content so text is not lost
            (rest, String::new())
        } else {
            (rest, String::new())
        }
    }
}

/// Live streaming loop detector (Legacy `forced_truncation.py` parity).
/// Monitors emitted text and triggers forced truncation when the exact same substantial phrase
/// repeats >= `min_repeats` times across at least `min_elapsed_secs`.
pub struct RepetitionWatch {
    buf: String,
    seen_lines: HashMap<String, (usize, Instant)>,
    min_repeats: usize,
    min_elapsed_secs: f64,
    min_line_chars: usize,
}

impl RepetitionWatch {
    pub fn new(min_repeats: usize, min_elapsed_secs: f64) -> Self {
        Self {
            buf: String::new(),
            seen_lines: HashMap::new(),
            min_repeats: min_repeats.max(3),
            min_elapsed_secs: min_elapsed_secs.max(0.0),
            min_line_chars: 24,
        }
    }

    /// Feed a newly streamed content delta. Returns `Some(repeated_phrase)` when a degenerate loop is detected.
    pub fn observe(&mut self, delta: &str) -> Option<String> {
        self.buf.push_str(delta);
        while let Some(nl) = self.buf.find('\n') {
            let line = self.buf[..nl].trim().to_string();
            self.buf.drain(..=nl);
            if line.chars().count() < self.min_line_chars {
                continue;
            }
            let entry = self
                .seen_lines
                .entry(line.clone())
                .or_insert_with(|| (0, Instant::now()));
            entry.0 += 1;
            if entry.0 >= self.min_repeats
                && entry.1.elapsed().as_secs_f64() >= self.min_elapsed_secs
            {
                return Some(line);
            }
        }
        // Also detect single-line infinite token repetition without newlines
        if self.buf.len() > 600 {
            let tail: String = self
                .buf
                .chars()
                .rev()
                .take(300)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            let chars: Vec<char> = tail.chars().collect();
            if chars.len() >= 180 {
                for pat_len in [20usize, 30, 45, 60] {
                    if chars.len() >= pat_len * 4 {
                        let p1 = &chars[chars.len() - pat_len..];
                        let p2 = &chars[chars.len() - pat_len * 2..chars.len() - pat_len];
                        let p3 = &chars[chars.len() - pat_len * 3..chars.len() - pat_len * 2];
                        let p4 = &chars[chars.len() - pat_len * 4..chars.len() - pat_len * 3];
                        if p1 == p2 && p2 == p3 && p3 == p4 {
                            let s: String = p1.iter().collect();
                            if !s.trim().is_empty() {
                                return Some(s);
                            }
                        }
                    }
                }
            }
            // Keep buffer bounded
            let keep: String = self
                .buf
                .chars()
                .rev()
                .take(400)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            self.buf = keep;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_output_on_unclosed_think_tag() {
        let (content, think) =
            extract_thinking_and_content("<think>Here is the actual chapter <p>Hello</p>");
        assert!(content.contains("<p>Hello</p>"));
        assert!(think.is_empty());

        let (c2, t2) =
            extract_thinking_and_content("<THINK>step 1</THINK>\n```html\n<p>Done</p>\n```");
        assert_eq!(c2, "<p>Done</p>");
        assert_eq!(t2, "step 1");
    }

    #[test]
    fn detects_refusal_and_repetition_loops() {
        assert!(detect_refusal(
            "I'm sorry, I cannot translate this content due to safety policy.",
            &[],
            1000
        )
        .is_some());
        assert!(detect_refusal("<p>Normal translated novel paragraph.</p>", &[], 1000).is_none());

        let mut rw = RepetitionWatch::new(3, 0.0);
        let phrase = "This exact sentence keeps repeating forever and ever.\n";
        assert!(rw.observe(phrase).is_none());
        assert!(rw.observe(phrase).is_none());
        assert!(rw.observe(phrase).is_some());
    }

    #[test]
    fn refusal_check_skips_answers_at_or_over_the_length_limit() {
        let text = "I cannot translate this content.";
        let n = text.chars().count();
        assert!(detect_refusal(text, &[], n + 1).is_some());
        assert!(detect_refusal(text, &[], n).is_none());
        // 0 means the default 1000, like Glossarion's `limit <= 0`
        assert!(detect_refusal(text, &[], 0).is_some());
    }

    #[test]
    fn parses_retry_after_variants() {
        let mut h = HeaderMap::new();
        h.insert("retry-after-ms", "4500".parse().unwrap());
        assert_eq!(parse_retry_after(&h, ""), Some(5));

        let empty = HeaderMap::new();
        assert_eq!(
            parse_retry_after(&empty, r#"{"error":{"details":[{"retryDelay":"18.2s"}]}}"#),
            Some(19)
        );
        assert_eq!(
            parse_retry_after(&empty, "Rate limit exceeded, please try again in 1m10s."),
            Some(70)
        );
    }
}
