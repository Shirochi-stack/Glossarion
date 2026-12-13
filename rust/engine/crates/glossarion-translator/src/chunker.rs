use regex::Regex;
use std::sync::OnceLock;
use tiktoken_rs::{o200k_base, CoreBPE};

fn bpe() -> &'static CoreBPE {
    static BPE: OnceLock<CoreBPE> = OnceLock::new();
    BPE.get_or_init(|| o200k_base().expect("o200k_base BPE vocabulary must initialize"))
}

fn data_uri_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+").unwrap())
}

fn block_split_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)(</(?:p|div|h[1-6]|li|blockquote)>|<br\s*/?>)").unwrap())
}

fn sentence_end_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"([.!?。！？…]+)\s*").unwrap())
}

/// Count exact BPE tokens (o200k_base), stripping base64 data URIs so embedded images don't explode budgets.
pub fn count_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    if text.contains("data:image/") {
        let stripped = data_uri_re().replace_all(text, "data:image/stripped");
        return bpe().encode_with_special_tokens(&stripped).len();
    }
    bpe().encode_with_special_tokens(text).len()
}

/// Split an oversized single paragraph/block on Western + CJK sentence boundaries.
fn split_oversized_unit(unit: &str, max_tokens: usize) -> Vec<String> {
    if count_tokens(unit) <= max_tokens || max_tokens < 16 {
        return vec![unit.to_string()];
    }
    let mut sentences = Vec::new();
    let mut last = 0usize;
    for m in sentence_end_re().find_iter(unit) {
        sentences.push(&unit[last..m.end()]);
        last = m.end();
    }
    if last < unit.len() {
        sentences.push(&unit[last..]);
    }
    if sentences.len() <= 1 {
        // Pathological single sentence without punctuation: split by character midpoint
        let chars: Vec<char> = unit.chars().collect();
        let mid = chars.len() / 2;
        if mid == 0 {
            return vec![unit.to_string()];
        }
        let left: String = chars[..mid].iter().collect();
        let right: String = chars[mid..].iter().collect();
        let mut out = split_oversized_unit(&left, max_tokens);
        out.extend(split_oversized_unit(&right, max_tokens));
        return out;
    }

    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_tok = 0usize;
    let target = (max_tokens * 8) / 10;
    for s in sentences {
        let st = count_tokens(s);
        if !cur.is_empty() && cur_tok + st > target.max(1) {
            out.push(std::mem::take(&mut cur));
            cur_tok = 0;
        }
        cur.push_str(s);
        cur_tok += st;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Split chapter HTML/text into balanced chunks respecting an exact BPE token budget.
/// Handles `<p>`, `<div>`, `<h1>`-`<h6>`, `<br>`-only chapters, plain text, and oversized paragraphs.
pub fn split_html_chunks(content: &str, max_tokens: usize) -> Vec<String> {
    let inner = crate::postprocess::extract_body_inner(content);
    let total_tokens = count_tokens(&inner);
    if max_tokens == 0 || total_tokens <= max_tokens {
        return vec![inner];
    }

    // Balanced target so we produce e.g. 6000+6000 instead of 11800+200
    let num_chunks = total_tokens.div_ceil(max_tokens).max(1);
    let balanced_target = (total_tokens / num_chunks).max(1);

    // 1. Collect block units using </p>, </div>, </h1-6>, <br/> boundaries
    let mut raw_units: Vec<String> = Vec::new();
    let mut last = 0usize;
    for m in block_split_re().find_iter(&inner) {
        let slice = &inner[last..m.end()];
        if !slice.trim().is_empty() {
            raw_units.push(slice.to_string());
        }
        last = m.end();
    }
    if last < inner.len() {
        let tail = &inner[last..];
        if !tail.trim().is_empty() {
            raw_units.push(tail.to_string());
        }
    }

    // Fallback for plain text / newline-delimited chapters
    if raw_units.len() <= 1 {
        raw_units = inner
            .split_inclusive('\n')
            .filter(|s| !s.trim().is_empty())
            .map(String::from)
            .collect();
    }
    if raw_units.is_empty() {
        raw_units.push(inner);
    }

    // 2. Sub-split any individual unit that exceeds max_tokens
    let mut units = Vec::with_capacity(raw_units.len());
    for u in raw_units {
        if count_tokens(&u) > max_tokens {
            units.extend(split_oversized_unit(&u, max_tokens));
        } else {
            units.push(u);
        }
    }

    // 3. Pack units cleanly up to balanced_target (hard cap max_tokens)
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_tokens = 0usize;
    for u in units {
        let ut = count_tokens(&u);
        if !current.is_empty()
            && (current_tokens + ut > max_tokens
                || (current_tokens >= balanced_target && chunks.len() + 1 < num_chunks))
        {
            chunks.push(std::mem::take(&mut current));
            current_tokens = 0;
        }
        current.push_str(&u);
        current_tokens += ut;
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
    fn counts_cjk_and_english_tokens_and_strips_base64() {
        let en = count_tokens("Hello world, this is a test.");
        let zh = count_tokens("你好，世界。这是一个测试章节。");
        assert!(en > 4 && en < 20);
        assert!(zh > 4 && zh < 30);

        let huge_b64 = format!(
            "<img src=\"data:image/png;base64,{}\"/>",
            "A".repeat(20_000)
        );
        assert!(
            count_tokens(&huge_b64) < 50,
            "base64 data URI must not explode token count"
        );
    }

    #[test]
    fn splits_br_only_and_oversized_paragraphs_cleanly() {
        let br_html = "First line with plenty of text.<br/>Second line with plenty of text.<br/>Third line with plenty of text.";
        let chunks = split_html_chunks(br_html, 16);
        assert!(chunks.len() >= 2);

        let giant = "这是一句非常长的话。".repeat(25);
        let giant_chunks = split_html_chunks(&giant, 40);
        assert!(giant_chunks.len() >= 3);
    }
}
