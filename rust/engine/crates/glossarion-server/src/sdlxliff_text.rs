//! Pure text helpers of the SDLXLIFF review (ported from `src/sdlxliff_review_core.py`):
//! Machine Translation preview batching, the accuracy score behind "Flag Inaccurate" and the
//! difflib-style similarity ratio it uses.

use regex::Regex;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::OnceLock;

/// `MACHINE_TRANSLATION_INACCURACY_THRESHOLD`.
pub(crate) const DEFAULT_THRESHOLD: f64 = 150.0;
const SHORT_TEXT_MAX_TOKENS: usize = 1;
const SHORT_TEXT_MAX_CHARS: usize = 24;

const CONTENT_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "for", "from", "had",
    "has", "have", "he", "her", "hers", "him", "his", "i", "if", "in", "into", "is", "it", "its",
    "me", "my", "of", "on", "or", "our", "ours", "she", "so", "some", "that", "the", "their",
    "theirs", "them", "then", "there", "they", "this", "to", "was", "were", "while", "who", "whom",
    "whose", "will", "with", "would", "you", "your", "yours",
];

pub(crate) fn source_hash(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Replace the HTML entities the review text can carry.
pub(crate) fn unescape_html(text: &str) -> String {
    glossarion_qa::html_unescape(text)
}

/// `_normalized_machine_translation_text`: unescape, trim, lowercase, collapse whitespace.
pub(crate) fn normalized_text(text: &str) -> String {
    let lowered = unescape_html(text).trim().to_lowercase();
    lowered.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn compact_text(text: &str) -> String {
    normalized_text(text)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9']+|[\x{ac00}-\x{d7a3}]+").expect("token regex"))
}

/// `_comparison_tokens`.
pub(crate) fn comparison_tokens(text: &str) -> Vec<String> {
    let lowered = text.to_lowercase();
    token_re()
        .find_iter(&lowered)
        .map(|m| m.as_str().to_string())
        .filter(|t| {
            t.chars()
                .any(|c| c.is_ascii_digit() || c.is_ascii_lowercase() || ('\u{ac00}'..='\u{d7a3}').contains(&c))
        })
        .collect()
}

fn counts(tokens: &[String]) -> HashMap<&str, usize> {
    let mut map: HashMap<&str, usize> = HashMap::new();
    for t in tokens {
        *map.entry(t.as_str()).or_insert(0) += 1;
    }
    map
}

/// Size of the multiset intersection (`sum((Counter(a) & Counter(b)).values())`).
fn common_count(a: &[String], b: &[String]) -> usize {
    let ca = counts(a);
    let cb = counts(b);
    ca.iter()
        .map(|(k, n)| (*n).min(cb.get(k).copied().unwrap_or(0)))
        .sum()
}

// ---------------------------------------------------------------------------------------------
// difflib.SequenceMatcher(None, a, b).ratio()
// ---------------------------------------------------------------------------------------------

struct Matcher<'a> {
    a: &'a [char],
    b: &'a [char],
    b2j: HashMap<char, Vec<usize>>,
}

impl<'a> Matcher<'a> {
    fn new(a: &'a [char], b: &'a [char]) -> Self {
        let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
        for (j, ch) in b.iter().enumerate() {
            b2j.entry(*ch).or_default().push(j);
        }
        // autojunk: with 200 or more items, elements seen more than 1% of the time are popular
        if b.len() >= 200 {
            let ntest = b.len() / 100 + 1;
            b2j.retain(|_, idxs| idxs.len() <= ntest);
        }
        Matcher { a, b, b2j }
    }

    fn longest(&self, alo: usize, ahi: usize, blo: usize, bhi: usize) -> (usize, usize, usize) {
        let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0usize);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for i in alo..ahi {
            let mut newj2len: HashMap<usize, usize> = HashMap::new();
            if let Some(idxs) = self.b2j.get(&self.a[i]) {
                for &j in idxs {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = if j > 0 {
                        j2len.get(&(j - 1)).copied().unwrap_or(0) + 1
                    } else {
                        1
                    };
                    newj2len.insert(j, k);
                    if k > bestsize {
                        besti = i + 1 - k;
                        bestj = j + 1 - k;
                        bestsize = k;
                    }
                }
            }
            j2len = newj2len;
        }
        while besti > alo && bestj > blo && self.a[besti - 1] == self.b[bestj - 1] {
            besti -= 1;
            bestj -= 1;
            bestsize += 1;
        }
        while besti + bestsize < ahi
            && bestj + bestsize < bhi
            && self.a[besti + bestsize] == self.b[bestj + bestsize]
        {
            bestsize += 1;
        }
        (besti, bestj, bestsize)
    }

    fn matches(&self) -> usize {
        let mut total = 0usize;
        let mut queue = vec![(0usize, self.a.len(), 0usize, self.b.len())];
        while let Some((alo, ahi, blo, bhi)) = queue.pop() {
            let (i, j, k) = self.longest(alo, ahi, blo, bhi);
            if k > 0 {
                total += k;
                if alo < i && blo < j {
                    queue.push((alo, i, blo, j));
                }
                if i + k < ahi && j + k < bhi {
                    queue.push((i + k, ahi, j + k, bhi));
                }
            }
        }
        total
    }
}

/// `SequenceMatcher(None, a, b).ratio()` over characters.
pub(crate) fn sequence_ratio(a: &str, b: &str) -> f64 {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let total = ac.len() + bc.len();
    if total == 0 {
        return 1.0;
    }
    let m = Matcher::new(&ac, &bc).matches();
    2.0 * m as f64 / total as f64
}

fn too_short_for_accuracy(expected: &str, target: &str, et: &[String], tt: &[String]) -> bool {
    if et.is_empty() || tt.is_empty() {
        return false;
    }
    if et.len() != SHORT_TEXT_MAX_TOKENS || tt.len() != SHORT_TEXT_MAX_TOKENS {
        return false;
    }
    let el = compact_text(expected).chars().count();
    let tl = compact_text(target).chars().count();
    el.max(tl) <= SHORT_TEXT_MAX_CHARS
}

/// `_machine_translation_accuracy_score`: how far the output is from the Machine Translation
/// preview (higher = more different). `None` when either text is empty.
pub(crate) fn accuracy_score(preview: &str, target: &str) -> Option<f64> {
    let expected = preview.trim();
    let target = target.trim();
    if expected.is_empty() || target.is_empty() {
        return None;
    }
    let en = normalized_text(expected);
    let tn = normalized_text(target);
    if en == tn || compact_text(&en) == compact_text(&tn) {
        return Some(0.0);
    }
    let et = comparison_tokens(&en);
    let tt = comparison_tokens(&tn);
    if too_short_for_accuracy(&en, &tn, &et, &tt) {
        return Some(0.0);
    }
    let token_f1 = if !et.is_empty() && !tt.is_empty() {
        (2.0 * common_count(&et, &tt) as f64) / (et.len() + tt.len()).max(1) as f64
    } else {
        0.0
    };
    let ec: Vec<String> = et
        .iter()
        .filter(|t| !CONTENT_STOPWORDS.contains(&t.as_str()))
        .cloned()
        .collect();
    let tc: Vec<String> = tt
        .iter()
        .filter(|t| !CONTENT_STOPWORDS.contains(&t.as_str()))
        .cloned()
        .collect();
    let mut content_penalty = 0.0;
    if ec.len() >= 4 && tc.len() >= 4 {
        let content_f1 = (2.0 * common_count(&ec, &tc) as f64) / (ec.len() + tc.len()).max(1) as f64;
        if content_f1 < 0.45 {
            content_penalty = (0.45 - content_f1) * 165.0;
        }
    }
    let similarity = sequence_ratio(&en.to_lowercase(), &tn.to_lowercase());
    let el = en.chars().count().max(1) as f64;
    let tl = tn.chars().count().max(1) as f64;
    let length_ratio = el.max(tl) / el.min(tl);
    let etc = et.len().max(1) as f64;
    let ttc = tt.len().max(1) as f64;
    let token_ratio = etc.max(ttc) / etc.min(ttc);
    Some(
        (1.0 - token_f1) * 120.0
            + (1.0 - similarity) * 70.0
            + (length_ratio - 1.0).min(6.0) * 55.0
            + (token_ratio - 1.0).min(6.0) * 45.0
            + content_penalty,
    )
}

/// The `reason` text of a promoted row.
pub(crate) fn inaccurate_reason(score: f64, threshold: f64) -> String {
    format!(
        "machine translation inaccurate ({:.0} >= {:.0})",
        score, threshold
    )
}

// ---------------------------------------------------------------------------------------------
// Preview batching
// ---------------------------------------------------------------------------------------------

fn escape_text(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// `_tooltip_batch_html`: one `<p data-sdl-tip="N">` per row. `work` holds `(position, text)`.
pub(crate) fn batch_html(work: &[(usize, String)]) -> String {
    work.iter()
        .map(|(pos, text)| format!("<p data-sdl-tip=\"{}\">{}</p>", pos, escape_text(text)))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Split the work into requests of at most `max_chars` of source text (a free Google endpoint
/// refuses very long bodies); the positions stay the work's own.
pub(crate) fn split_batches(work: &[(usize, String)], max_chars: usize) -> Vec<Vec<(usize, String)>> {
    let mut batches: Vec<Vec<(usize, String)>> = Vec::new();
    let mut cur: Vec<(usize, String)> = Vec::new();
    let mut size = 0usize;
    for item in work {
        let len = item.1.chars().count() + 40;
        if !cur.is_empty() && size + len > max_chars {
            batches.push(std::mem::take(&mut cur));
            size = 0;
        }
        size += len;
        cur.push(item.clone());
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

fn tip_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?is)<\s*(?:p|h[1-6]|li)\b[^>]*?data-sdl-tip\s*=\s*["']?\s*(\d+)\s*["']?[^>]*>(.*?)<\s*/\s*(?:p|h[1-6]|li)\s*>"#,
        )
        .expect("tip regex")
    })
}

fn tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<[^>]*>").expect("tag regex"))
}

/// `_extract_tooltip_batch_translations`: `position -> translated text` from the provider's HTML.
pub(crate) fn extract_batch(translated_html: &str) -> HashMap<usize, String> {
    let mut out = HashMap::new();
    for cap in tip_re().captures_iter(translated_html) {
        let Some(pos) = cap.get(1).and_then(|m| m.as_str().parse::<usize>().ok()) else {
            continue;
        };
        let inner = cap.get(2).map(|m| m.as_str()).unwrap_or("");
        let stripped = tag_re().replace_all(inner, "");
        let text = unescape_html(&stripped)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !text.is_empty() {
            out.insert(pos, text);
        }
    }
    out
}

/// `_validate_tooltip_batch_translations` for one row: a translation equal to its source is
/// not a usable preview.
pub(crate) fn is_unchanged(source: &str, translated: &str) -> bool {
    normalized_text(source) == normalized_text(translated)
}

// ---------------------------------------------------------------------------------------------
// Language codes, file names
// ---------------------------------------------------------------------------------------------

/// `_GT_LANG_CODES` plus a code pass-through.
pub(crate) fn language_code(language: &str) -> String {
    let lower = language.trim().to_lowercase().replace('_', "-");
    let by_name = match lower.as_str() {
        "english" => "en",
        "spanish" => "es",
        "french" => "fr",
        "german" => "de",
        "italian" => "it",
        "portuguese" => "pt",
        "russian" => "ru",
        "arabic" => "ar",
        "hindi" => "hi",
        "chinese" | "chinese (simplified)" | "simplified chinese" => "zh-CN",
        "chinese (traditional)" | "traditional chinese" => "zh-TW",
        "japanese" => "ja",
        "korean" => "ko",
        "turkish" => "tr",
        "vietnamese" => "vi",
        _ => "",
    };
    if !by_name.is_empty() {
        return by_name.to_string();
    }
    let bytes = lower.as_bytes();
    if (2..=3).contains(&lower.len()) && bytes.iter().all(|b| b.is_ascii_alphabetic()) {
        return lower;
    }
    if lower.len() == 5 && bytes[2] == b'-' && lower.is_ascii() {
        return format!("{}-{}", &lower[..2], lower[3..].to_uppercase());
    }
    "en".to_string()
}

/// The file name stem Python's Machine Translation file uses for an output file.
pub(crate) fn safe_file_stem(output_name: &str) -> String {
    let base = output_name
        .rsplit(|c| c == '/' || c == '\\')
        .next()
        .unwrap_or("");
    let base = base.strip_suffix(".sdlxliff").unwrap_or(base);
    let mut out = String::new();
    let mut last_bad = false;
    for c in base.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ' ' | '-') {
            out.push(c);
            last_bad = false;
        } else if !last_bad {
            out.push('_');
            last_bad = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == ' ' || c == '.').to_string();
    if trimmed.is_empty() {
        source_hash(base)
    } else {
        trimmed
    }
}

/// A file-name-safe version of an id (book ids and chapter keys).
pub(crate) fn sanitize_id(id: &str) -> String {
    let s: String = id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .take(120)
        .collect();
    if s.is_empty() {
        "_".to_string()
    } else {
        s
    }
}

/// Normalize the provider name like `_normalize_machine_translation_provider`.
pub(crate) fn normalize_provider(provider: &str) -> String {
    let v = provider.trim().to_lowercase().replace('_', "-").replace(' ', "-");
    let v = match v.as_str() {
        "" | "machine" | "machine-translation" => "auto",
        "google-free" | "google-translate" | "google-translate-free" => "google",
        "argos-translate" | "argostranslate" => "argos",
        "microsoft" | "microsoft-translator" | "azure" | "azure-translator" => "bing",
        "yandex-translate" => "yandex",
        other => other,
    }
    .to_string();
    match v.as_str() {
        "auto" | "google" | "deepl" | "bing" | "argos" | "yandex" => v,
        _ => "auto".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratio_matches_difflib_examples() {
        // difflib.SequenceMatcher(None, "abcd", "bcde").ratio() == 0.75
        assert!((sequence_ratio("abcd", "bcde") - 0.75).abs() < 1e-9);
        assert!((sequence_ratio("", "") - 1.0).abs() < 1e-9);
        assert!((sequence_ratio("abc", "xyz") - 0.0).abs() < 1e-9);
        assert!((sequence_ratio("same", "same") - 1.0).abs() < 1e-9);
    }

    #[test]
    fn identical_text_scores_zero_and_different_text_scores_high() {
        assert_eq!(accuracy_score("Hello world.", "hello   WORLD."), Some(0.0));
        let far = accuracy_score(
            "The knight drew his sword and charged at the dragon with all his might.",
            "She went to the market to buy some apples.",
        )
        .unwrap();
        assert!(far > DEFAULT_THRESHOLD, "score was {far}");
        let near = accuracy_score(
            "The knight drew his sword and charged at the dragon.",
            "The knight drew his sword and charged the dragon.",
        )
        .unwrap();
        assert!(near < DEFAULT_THRESHOLD, "score was {near}");
        assert_eq!(accuracy_score("", "x"), None);
        assert_eq!(accuracy_score("x", "  "), None);
    }

    #[test]
    fn one_short_word_is_never_inaccurate() {
        assert_eq!(accuracy_score("Yes", "Okay"), Some(0.0));
    }

    #[test]
    fn batch_round_trips_through_the_extractor() {
        let work = vec![
            (0usize, "Tom & Jerry <fight>".to_string()),
            (1usize, "Second line".to_string()),
        ];
        let html = batch_html(&work);
        assert!(html.contains("data-sdl-tip=\"0\""));
        assert!(html.contains("Tom &amp; Jerry &lt;fight&gt;"));
        let got = extract_batch(&html);
        assert_eq!(got.get(&0).map(String::as_str), Some("Tom & Jerry <fight>"));
        assert_eq!(got.get(&1).map(String::as_str), Some("Second line"));
        let mangled = "< p data-sdl-tip = \"1\" >Zweite <b>Zeile</b></ P >";
        assert_eq!(extract_batch(mangled).get(&1).map(String::as_str), Some("Zweite Zeile"));
    }

    #[test]
    fn batches_split_by_size() {
        let work: Vec<(usize, String)> = (0..10).map(|i| (i, "x".repeat(100))).collect();
        let b = split_batches(&work, 450);
        assert!(b.len() >= 2);
        assert_eq!(b.iter().map(|v| v.len()).sum::<usize>(), 10);
    }

    #[test]
    fn language_codes_and_file_stems() {
        assert_eq!(language_code("English"), "en");
        assert_eq!(language_code("Chinese (Traditional)"), "zh-TW");
        assert_eq!(language_code("pt_br"), "pt-BR");
        assert_eq!(language_code("Klingon language"), "en");
        assert_eq!(safe_file_stem("response_001_Ch 1?.html.sdlxliff"), "response_001_Ch 1_.html");
        assert_eq!(normalize_provider("Google Translate"), "google");
        assert_eq!(normalize_provider("nonsense"), "auto");
    }

    #[test]
    fn unchanged_text_is_not_a_preview() {
        assert!(is_unchanged("Hello  World", "hello world"));
        assert!(!is_unchanged("Hello", "Hola"));
    }
}
