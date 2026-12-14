//! The numbered request / reply format of the RPG Maker translator, ported from
//! `src/rpgmaker_handler.py` (`format_chunk_for_translation`, `parse_translated_chunk`):
//! each string is sent as `[N] text`, leading and trailing escape codes are held back and put on again,
//! escape-only strings are copied without asking the model.

use std::collections::HashMap;

/// Length in bytes of the RPG Maker escape code that starts at `pos`, if one does.
/// Matches `\\+[a-zA-Z]\[\d+\]`, `\\+[a-zA-Z](?![a-zA-Z])` and `\\+[{}GS$.|!><^]`.
fn escape_len_at(s: &str, pos: usize) -> Option<usize> {
    let b = s.as_bytes();
    if pos >= b.len() || b[pos] != b'\\' {
        return None;
    }
    let mut i = pos;
    while i < b.len() && b[i] == b'\\' {
        i += 1;
    }
    let c = *b.get(i)?;
    if c.is_ascii_alphabetic() {
        let mut j = i + 1;
        if b.get(j) == Some(&b'[') {
            let mut k = j + 1;
            while k < b.len() && b[k].is_ascii_digit() {
                k += 1;
            }
            if k > j + 1 && b.get(k) == Some(&b']') {
                return Some(k + 1 - pos);
            }
        }
        j = i + 1;
        if !b.get(j).map(|n| n.is_ascii_alphabetic()).unwrap_or(false) {
            return Some(j - pos);
        }
        return None;
    }
    if b"{}$.|!><^".contains(&c) {
        return Some(i + 1 - pos);
    }
    None
}

/// Non-overlapping escape code spans, left to right.
fn escape_spans(s: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if !s.is_char_boundary(i) {
            i += 1;
            continue;
        }
        if let Some(n) = escape_len_at(s, i) {
            out.push((i, i + n));
            i += n;
        } else {
            i += 1;
        }
    }
    out
}

/// `(leading codes, text, trailing codes)`; codes in the middle stay in the text.
pub fn strip_escape_wrapping(text: &str) -> (String, String, String) {
    let spans = escape_spans(text);
    let mut start = 0usize;
    let mut idx = 0usize;
    while idx < spans.len() && spans[idx].0 == start {
        start = spans[idx].1;
        idx += 1;
    }
    let mut end = text.len();
    let mut j = spans.len();
    while j > idx && spans[j - 1].1 == end {
        end = spans[j - 1].0;
        j -= 1;
    }
    if end < start {
        end = start;
    }
    (text[..start].to_string(), text[start..end].to_string(), text[end..].to_string())
}

/// True when the text is only escape codes (or blank).
pub fn is_escape_only(text: &str) -> bool {
    if text.trim().is_empty() {
        return true;
    }
    let mut rest = String::new();
    let mut last = 0;
    for (a, b) in escape_spans(text) {
        rest.push_str(&text[last..a]);
        last = b;
    }
    rest.push_str(&text[last..]);
    rest.trim().is_empty()
}

/// One request: the numbered text and what has to be put back afterwards.
#[derive(Debug, Clone, Default)]
pub struct Chunk {
    pub keys: Vec<String>,
    pub prompt: String,
    pub escape_map: HashMap<usize, (String, String)>,
    pub auto_copy: HashMap<usize, String>,
}

pub fn format_chunk(keys: Vec<String>, texts: &[String]) -> Chunk {
    let mut chunk = Chunk {
        keys,
        ..Default::default()
    };
    let mut lines = Vec::new();
    for (i, text) in texts.iter().enumerate() {
        if is_escape_only(text) {
            chunk.auto_copy.insert(i, text.clone());
            continue;
        }
        let (prefix, clean, suffix) = strip_escape_wrapping(text);
        if !prefix.is_empty() || !suffix.is_empty() {
            chunk.escape_map.insert(i, (prefix, suffix));
        }
        lines.push(format!("[{}] {}", i + 1, clean));
    }
    chunk.prompt = lines.join("\n");
    chunk
}

/// Per line: `original -> translation` keeps the right side, surrounding quotes go.
pub fn clean_translation(text: &str) -> String {
    if text.trim().is_empty() {
        return text.trim().to_string();
    }
    text.split('\n')
        .map(|line| {
            let mut t = line.trim().to_string();
            if let Some(pos) = t.find("->") {
                let right = t[pos + 2..].trim().to_string();
                if !right.is_empty() {
                    t = right;
                }
            }
            if t.chars().count() >= 2 && t.starts_with('"') && t.ends_with('"') {
                t = t[1..t.len() - 1].trim().to_string();
            }
            t
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `[N]` markers of the reply: `(number, marker start, marker end)`. A bracket group right after a
/// letter is an escape code (`\c[27]`, `s[140]`), not a marker.
fn markers(s: &str) -> Vec<(usize, usize, usize)> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'[' && !(i > 0 && b[i - 1].is_ascii_alphabetic()) {
            let mut k = i + 1;
            while k < b.len() && b[k].is_ascii_digit() {
                k += 1;
            }
            if k > i + 1 && b.get(k) == Some(&b']') {
                // markers count upwards; "same as [1]" inside entry 3 is text, not a marker
                if let Ok(n) = s[i + 1..k].parse::<usize>() {
                    let last = out.last().map(|m: &(usize, usize, usize)| m.0).unwrap_or(0);
                    if n > last {
                        out.push((n, i, k + 1));
                    }
                }
                i = k + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// `same` / `same as 3` / `same as [3]` -> 3.
fn same_reference(text: &str) -> Option<usize> {
    let t = text.trim_start();
    let lower = t.to_ascii_lowercase();
    let rest = lower.strip_prefix("same")?;
    let rest = rest.trim_start();
    let rest = rest.strip_prefix("as").map(|r| r.trim_start()).unwrap_or(rest);
    let rest = rest.strip_prefix('[').unwrap_or(rest);
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Reply -> translation per key. Entries the model did not return are absent.
pub fn parse_chunk(response: &str, chunk: &Chunk) -> HashMap<String, String> {
    let mut out: HashMap<String, String> = HashMap::new();
    let work = response.trim();
    let marks = markers(work);
    if !marks.is_empty() {
        let mut raw: HashMap<usize, (usize, String)> = HashMap::new();
        for (i, (num, _, end)) in marks.iter().enumerate() {
            let next = marks.get(i + 1).map(|m| m.1).unwrap_or(work.len());
            let text = work[*end..next].trim().to_string();
            if *num >= 1 && num - 1 < chunk.keys.len() {
                raw.insert(*num, (num - 1, text));
            }
        }
        for (key_idx, text) in raw.values() {
            let resolved = match same_reference(text).and_then(|r| raw.get(&r)) {
                Some((_, ref_text)) => clean_translation(ref_text),
                None => clean_translation(text),
            };
            out.insert(chunk.keys[*key_idx].clone(), resolved);
        }
    } else {
        let lines: Vec<&str> = work.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
        for (j, line) in lines.iter().enumerate() {
            if j < chunk.keys.len() {
                let stripped = line
                    .trim_start_matches(|c: char| c.is_ascii_digit())
                    .trim_start_matches(['.', ')', ']'])
                    .trim_start();
                let clean = if stripped.len() < line.len() && line.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                    stripped
                } else {
                    line
                };
                out.insert(chunk.keys[j].clone(), clean_translation(clean));
            }
        }
    }
    out.retain(|_, v| !v.trim().is_empty() && !is_escape_only(v));
    for (idx, (prefix, suffix)) in &chunk.escape_map {
        if let Some(key) = chunk.keys.get(*idx) {
            if let Some(v) = out.get_mut(key) {
                *v = format!("{prefix}{v}{suffix}");
            }
        }
    }
    for (idx, original) in &chunk.auto_copy {
        if let Some(key) = chunk.keys.get(*idx) {
            out.insert(key.clone(), original.clone());
        }
    }
    out
}

/// Group string indexes into requests that each stay under `budget` tokens (at least one string each).
pub fn build_chunks<F: Fn(&str) -> usize>(texts: &[String], budget: usize, tokens: F) -> Vec<Vec<usize>> {
    let mut chunks: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut cost = 0usize;
    for (i, t) in texts.iter().enumerate() {
        let c = tokens(t) + 6;
        if cost + c > budget && !current.is_empty() {
            chunks.push(std::mem::take(&mut current));
            cost = 0;
        }
        current.push(i);
        cost += c;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_leading_and_trailing_codes_only() {
        let (p, t, s) = strip_escape_wrapping("\\C[2]Hello \\V[1] there\\!");
        assert_eq!(p, "\\C[2]");
        assert_eq!(t, "Hello \\V[1] there");
        assert_eq!(s, "\\!");
    }

    #[test]
    fn escape_only_strings_are_detected() {
        assert!(is_escape_only("\\C[2]\\!"));
        assert!(is_escape_only("  "));
        assert!(!is_escape_only("\\C[2]hi"));
    }

    #[test]
    fn formats_numbered_prompt_and_copies_codes() {
        let keys: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let texts: Vec<String> = vec!["\\C[2]こんにちは\\!".into(), "\\!".into(), "さようなら".into()];
        let c = format_chunk(keys, &texts);
        assert_eq!(c.prompt, "[1] こんにちは\n[3] さようなら");
        assert_eq!(c.auto_copy.get(&1).map(String::as_str), Some("\\!"));
        assert!(c.escape_map.contains_key(&0));
    }

    #[test]
    fn parses_numbered_replies_and_reattaches_codes() {
        let keys: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let texts: Vec<String> = vec!["\\C[2]こんにちは\\!".into(), "\\!".into(), "さようなら \\N[1]".into()];
        let c = format_chunk(keys, &texts);
        let out = parse_chunk("[1] Hello\n[3] Goodbye", &c);
        assert_eq!(out["a"], "\\C[2]Hello\\!");
        assert_eq!(out["b"], "\\!");
        assert_eq!(out["c"], "Goodbye\\N[1]");
    }

    #[test]
    fn handles_arrows_quotes_and_same_as() {
        let keys: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let c = format_chunk(keys, &["x".into(), "y".into(), "z".into()]);
        let out = parse_chunk("[1] \"Hi\"\n[2] y -> Bye\n[3] same as [1]", &c);
        assert_eq!(out["a"], "Hi");
        assert_eq!(out["b"], "Bye");
        assert_eq!(out["c"], "Hi");
    }

    #[test]
    fn falls_back_to_one_line_per_entry() {
        let keys: Vec<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
        let c = format_chunk(keys, &["x".into(), "y".into()]);
        let out = parse_chunk("1. Hi\n2) Bye", &c);
        assert_eq!(out["a"], "Hi");
        assert_eq!(out["b"], "Bye");
    }

    #[test]
    fn chunks_respect_the_token_budget() {
        let texts: Vec<String> = (0..10).map(|_| "word".to_string()).collect();
        let chunks = build_chunks(&texts, 25, |_| 4);
        assert!(chunks.len() > 1);
        assert_eq!(chunks.iter().map(|c| c.len()).sum::<usize>(), 10);
    }
}
