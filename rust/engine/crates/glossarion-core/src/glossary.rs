use crate::db::Db;
use anyhow::Result;
use chrono::Utc;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlossaryTerm {
    pub id: i64,
    pub book_id: String,
    pub source: String,
    pub translation: String,
    pub category: String,
    pub gender: String,
    pub aliases: Vec<String>,
    pub note: String,
    pub auto_inject: bool,
    #[serde(default = "default_one")]
    pub occurrences: i64,
    #[serde(default)]
    pub first_chapter: String,
}

fn default_one() -> i64 {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NewGlossaryTerm {
    pub source: String,
    pub translation: String,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default)]
    pub gender: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub note: String,
    #[serde(default = "default_true")]
    pub auto_inject: bool,
}

fn default_category() -> String {
    "Character".to_string()
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpsertOutcome {
    Added(i64),
    Merged(i64),
    Skipped,
}

#[derive(Debug, Clone)]
pub struct GlossaryMatchResult {
    pub term: GlossaryTerm,
    pub tier: u8,
}

#[derive(Debug, Clone, Default)]
pub struct GlossaryInjection {
    pub prompt_block: String,
    pub total_in_glossary: usize,
    pub matched_count: usize,
    pub excluded_applied_count: usize,
    pub injected_count: usize,
    pub relaxed: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ParsedGlossaryResponse {
    pub terms: Vec<NewGlossaryTerm>,
    pub format: String,
    pub skipped: usize,
    pub warnings: Vec<String>,
}

const HONORIFIC_SUFFIXES: &[&str] = &[
    // Korean
    "님",
    "씨",
    "군",
    "양",
    "선배",
    "후배",
    "형님",
    "형",
    "누나",
    "오빠",
    "언니",
    "공자",
    "소저",
    "도령",
    "대인",
    // Japanese
    "さん",
    "くん",
    "ちゃん",
    "様",
    "さま",
    "殿",
    "どの",
    "先輩",
    "せんぱい",
    "先生",
    "せんせい",
    "氏",
    "ちん",
    "たん",
    // Chinese
    "大人",
    "阁下",
    "前辈",
    "师兄",
    "师姐",
    "师弟",
    "师妹",
    "长老",
    "宗主",
    "公子",
    "小姐",
    "少爷",
    "姑娘",
    "先生",
    "哥",
    "姐",
];

/// Strip HTML tags and decode common entities to plain text for accurate glossary matching.
pub fn strip_html_to_text(html: &str) -> String {
    static SCRIPT_STYLE_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let ss_re = SCRIPT_STYLE_RE.get_or_init(|| {
        regex::Regex::new(r"(?is)<(?:head|script|style)[^>]*>.*?</(?:head|script|style)>").unwrap()
    });
    let cleaned = ss_re.replace_all(html, " ");
    let mut out = String::with_capacity(cleaned.len());
    let mut in_tag = false;
    for ch in cleaned.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
}

pub fn strip_honorifics(s: &str) -> String {
    let mut cur = s.trim().to_string();
    for suf in HONORIFIC_SUFFIXES {
        if let Some(stripped) = cur.strip_suffix(suf) {
            let trimmed = stripped.trim();
            if trimmed.chars().count() >= 2 {
                cur = trimmed.to_string();
                break;
            }
        }
    }
    cur
}

fn despaced(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '・' | '·' | '•' | '‧' | '\u{3000}'))
        .collect::<String>()
        .to_lowercase()
}

fn is_cjk_char(c: char) -> bool {
    matches!(c as u32,
        0x3040..=0x30FF | // Hiragana / Katakana
        0x3400..=0x4DBF | // CJK Ext A
        0x4E00..=0x9FFF | // CJK Unified
        0xAC00..=0xD7AF | // Hangul Syllables
        0x1100..=0x11FF | // Hangul Jamo
        0x3130..=0x318F   // Hangul Compat
    )
}

fn is_ascii_word_term(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii())
}

fn contains_ascii_word(haystack_lc: &str, needle_lc: &str) -> bool {
    if needle_lc.is_empty() {
        return false;
    }
    let bytes = haystack_lc.as_bytes();
    let nlen = needle_lc.len();
    let mut start = 0;
    while let Some(pos) = haystack_lc[start..].find(needle_lc) {
        let abs = start + pos;
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let right_idx = abs + nlen;
        let right_ok = right_idx >= bytes.len() || !bytes[right_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Normalized similarity in `[0.0, 1.0]` using Levenshtein edit distance on chars.
pub fn normalized_similarity(a: &str, b: &str) -> f64 {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();
    if m == 0 && n == 0 {
        return 1.0;
    }
    if m == 0 || n == 0 {
        return 0.0;
    }
    if a_chars == b_chars {
        return 1.0;
    }
    // Fast length-bound prune
    let max_len = m.max(n);
    if max_len > 64 {
        return if a == b { 1.0 } else { 0.0 };
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = if a_chars[i - 1] == b_chars[j - 1] {
                0
            } else {
                1
            };
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    1.0 - (prev[n] as f64 / max_len as f64)
}

fn strip_fences_and_thinking(raw: &str) -> String {
    static THINK_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = THINK_RE.get_or_init(|| {
        regex::Regex::new(r"(?is)<(?:think|thinking|thought|reasoning)\b[^>]*>.*?</(?:think|thinking|thought|reasoning)>").unwrap()
    });
    let mut s = re.replace_all(raw, "").into_owned();
    let trimmed = s.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(nl) = rest.find('\n') {
            let body = &rest[nl + 1..];
            if let Some(stripped) = body.trim_end().strip_suffix("```") {
                s = stripped.trim().to_string();
                return s;
            }
        }
    }
    trimmed.to_string()
}

fn validate_and_push(
    out: &mut Vec<NewGlossaryTerm>,
    skipped: &mut usize,
    source: &str,
    translation: &str,
    category: &str,
    gender: &str,
    note: &str,
    aliases: Vec<String>,
) {
    let src = source.trim().trim_matches('"').trim();
    let tr = translation.trim().trim_matches('"').trim();
    if src.is_empty() || tr.is_empty() {
        *skipped += 1;
        return;
    }
    // Reject 1-char Latin noise (keep single-char CJK if non-ASCII)
    if src.chars().count() < 2 && src.is_ascii() {
        *skipped += 1;
        return;
    }
    // Skip header rows echoed by the LLM
    let src_lc = src.to_ascii_lowercase();
    if matches!(
        src_lc.as_str(),
        "source" | "raw_name" | "original" | "term" | "type" | "raw"
    ) {
        *skipped += 1;
        return;
    }
    // Skip identical non-Latin entries (untranslated echo)
    if src == tr && src.chars().any(is_cjk_char) {
        *skipped += 1;
        return;
    }
    let cat = {
        let c = category.trim();
        if c.is_empty() {
            "Character".to_string()
        } else {
            c.to_string()
        }
    };
    out.push(NewGlossaryTerm {
        source: src.to_string(),
        translation: tr.to_string(),
        category: cat,
        gender: gender.trim().to_string(),
        aliases,
        note: note.trim().to_string(),
        auto_inject: true,
    });
}

fn extract_json_term(
    item: &serde_json::Value,
    out: &mut Vec<NewGlossaryTerm>,
    skipped: &mut usize,
) {
    let Some(obj) = item.as_object() else {
        *skipped += 1;
        return;
    };
    let source = obj
        .get("source")
        .or_else(|| obj.get("raw_name"))
        .or_else(|| obj.get("raw"))
        .or_else(|| obj.get("original"))
        .or_else(|| obj.get("term"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let translation = obj
        .get("translation")
        .or_else(|| obj.get("translated_name"))
        .or_else(|| obj.get("translated"))
        .or_else(|| obj.get("english"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let category = obj
        .get("category")
        .or_else(|| obj.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("Character");
    let gender = obj.get("gender").and_then(|v| v.as_str()).unwrap_or("");
    let note = obj
        .get("note")
        .or_else(|| obj.get("description"))
        .or_else(|| obj.get("context_note"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let aliases = obj
        .get("aliases")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    validate_and_push(
        out,
        skipped,
        source,
        translation,
        category,
        gender,
        note,
        aliases,
    );
}

fn strip_trailing_json_commas(s: &str) -> String {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| regex::Regex::new(r",(\s*[}\]])").unwrap());
    re.replace_all(s, "$1").into_owned()
}

/// Extract every top-level balanced `{ ... }` JSON object substring from text,
/// respecting JSON string literals and backslash escapes. Handles JSONL, truncated
/// JSON arrays, and prose-interleaved JSON objects cleanly.
fn extract_balanced_json_objects(s: &str) -> Vec<&str> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut in_str = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut start: Option<usize> = None;

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        if let Some(st) = start.take() {
                            out.push(&s[st..=i]);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Multi-format glossary extraction parser matching Legacy's resilience:
/// JSON array, wrapped JSON (`entries`/`glossary`/`terms`/`characters`/`data`),
/// JSONL / truncated JSON object recovery,
/// `\x1F` Unit Separator rows, TSV, CSV, and `source => translation` / `* raw = trans` bullets.
pub fn parse_extraction_response(raw: &str) -> ParsedGlossaryResponse {
    let cleaned = strip_fences_and_thinking(raw);
    let mut result = ParsedGlossaryResponse::default();
    if cleaned.is_empty() {
        result.format = "empty".into();
        result
            .warnings
            .push("LLM returned an empty glossary response".into());
        return result;
    }

    // 1a. Try JSON array (with trailing-comma repair fallback)
    if let Some(arr_slice) = cleaned.find('[').and_then(|s| {
        cleaned
            .rfind(']')
            .filter(|&e| e >= s)
            .map(|e| &cleaned[s..=e])
    }) {
        let parsed_arr = serde_json::from_str::<serde_json::Value>(arr_slice).or_else(|_| {
            serde_json::from_str::<serde_json::Value>(&strip_trailing_json_commas(arr_slice))
        });
        if let Ok(serde_json::Value::Array(arr)) = parsed_arr {
            result.format = "json_array".into();
            for item in &arr {
                extract_json_term(item, &mut result.terms, &mut result.skipped);
            }
            if !result.terms.is_empty() || arr.is_empty() {
                return result;
            }
        }
    }

    // 1b. Try single/wrapped JSON object (with trailing-comma repair fallback)
    if let Some(obj_slice) = cleaned.find('{').and_then(|s| {
        cleaned
            .rfind('}')
            .filter(|&e| e >= s)
            .map(|e| &cleaned[s..=e])
    }) {
        let parsed_obj = serde_json::from_str::<serde_json::Value>(obj_slice).or_else(|_| {
            serde_json::from_str::<serde_json::Value>(&strip_trailing_json_commas(obj_slice))
        });
        if let Ok(val) = parsed_obj {
            for wrapper in [
                "entries",
                "glossary",
                "terms",
                "characters",
                "data",
                "items",
            ] {
                if let Some(arr) = val.get(wrapper).and_then(|v| v.as_array()) {
                    result.format = format!("json_wrapped:{wrapper}");
                    for item in arr {
                        extract_json_term(item, &mut result.terms, &mut result.skipped);
                    }
                    return result;
                }
            }
            if val.get("source").is_some()
                || val.get("raw_name").is_some()
                || val.get("term").is_some()
                || val.get("original").is_some()
            {
                result.format = "json_object".into();
                extract_json_term(&val, &mut result.terms, &mut result.skipped);
                return result;
            }
        }
    }

    // 1c. JSONL / truncated JSON array / multi-object recovery:
    // Scan every balanced `{ ... }` object individually so JSONL or a truncated trailing
    // entry NEVER falls through to the CSV parser!
    if cleaned.contains('{') && cleaned.contains('}') {
        let mut recovered = Vec::new();
        let mut rec_skipped = 0usize;
        for obj_str in extract_balanced_json_objects(&cleaned) {
            let parsed = serde_json::from_str::<serde_json::Value>(obj_str).or_else(|_| {
                serde_json::from_str::<serde_json::Value>(&strip_trailing_json_commas(obj_str))
            });
            if let Ok(val) = parsed {
                let mut found_wrapped = false;
                for wrapper in [
                    "entries",
                    "glossary",
                    "terms",
                    "characters",
                    "data",
                    "items",
                ] {
                    if let Some(arr) = val.get(wrapper).and_then(|v| v.as_array()) {
                        for item in arr {
                            extract_json_term(item, &mut recovered, &mut rec_skipped);
                        }
                        found_wrapped = true;
                        break;
                    }
                }
                if !found_wrapped {
                    extract_json_term(&val, &mut recovered, &mut rec_skipped);
                }
            }
        }
        if !recovered.is_empty() {
            result.format = "jsonl_objects".into();
            result.terms = recovered;
            result.skipped = rec_skipped;
            return result;
        }
    }

    // 2. Unit Separator (\x1F) or TSV lines
    if cleaned.contains('\u{001F}') || cleaned.contains("\\x1F") {
        result.format = "unit_separator".into();
        let normalized = cleaned.replace("\\x1F", "\u{001F}");
        for line in normalized.lines() {
            let parts: Vec<&str> = line.split('\u{001F}').map(str::trim).collect();
            if parts.len() >= 3 {
                validate_and_push(
                    &mut result.terms,
                    &mut result.skipped,
                    parts[1],
                    parts[2],
                    parts[0],
                    parts.get(3).copied().unwrap_or(""),
                    parts.get(4).copied().unwrap_or(""),
                    vec![],
                );
            } else if parts.len() == 2 {
                validate_and_push(
                    &mut result.terms,
                    &mut result.skipped,
                    parts[0],
                    parts[1],
                    "Character",
                    "",
                    "",
                    vec![],
                );
            }
        }
        if !result.terms.is_empty() {
            return result;
        }
    }

    // 3. Token-efficient bullet syntax (`=== CATEGORY ===` + `* raw = trans [Gender]: note` or `raw => trans`)
    let mut current_category = "Character".to_string();
    let mut bullet_hits = 0usize;
    for line in cleaned.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("===") && t.ends_with("===") && t.len() > 6 {
            current_category = t.trim_matches('=').trim().to_string();
            continue;
        }
        let body = t
            .strip_prefix("- ")
            .or_else(|| t.strip_prefix("* "))
            .or_else(|| t.strip_prefix("• "))
            .unwrap_or(t);
        if let Some((lhs, rhs)) = body.split_once("=>").or_else(|| body.split_once(" = ")) {
            let mut tr = rhs.trim().to_string();
            let mut gender = String::new();
            let mut note = String::new();
            if let Some((before_colon, after_colon)) = tr.split_once(':') {
                let b = before_colon.trim().to_string();
                let a = after_colon.trim().to_string();
                tr = b;
                note = a;
            }
            if let Some(bs) = tr.find('[') {
                if let Some(be) = tr[bs..].find(']') {
                    gender = tr[bs + 1..bs + be].trim().to_string();
                    tr = format!("{}{}", tr[..bs].trim(), tr[bs + be + 1..].trim());
                }
            }
            validate_and_push(
                &mut result.terms,
                &mut result.skipped,
                lhs,
                &tr,
                &current_category,
                &gender,
                &note,
                vec![],
            );
            bullet_hits += 1;
        }
    }
    if bullet_hits > 0 && !result.terms.is_empty() {
        result.format = "bullet_list".into();
        return result;
    }

    // 4. CSV / TSV fallback
    let delimiter = if cleaned.contains('\t') { b'\t' } else { b',' };
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .delimiter(delimiter)
        .from_reader(cleaned.as_bytes());
    let mut csv_terms = Vec::new();
    let mut csv_skipped = 0usize;
    for rec in rdr.records().flatten() {
        // Guard: never let broken JSON lines get split by comma into corrupt glossary entries!
        let first_col = rec.get(0).unwrap_or("").trim();
        if first_col.starts_with('{')
            || first_col.starts_with('[')
            || first_col.contains("\"source\"")
            || first_col.contains("\"raw_name\"")
        {
            csv_skipped += 1;
            continue;
        }
        if rec.len() >= 3 {
            // Detect whether col0 is a category (`type,raw_name,translated_name[,gender,note]`) or `raw,trans,cat`
            let c0 = rec.get(0).unwrap_or("").trim();
            let c1 = rec.get(1).unwrap_or("").trim();
            let c2 = rec.get(2).unwrap_or("").trim();
            let c0_lc = c0.to_ascii_lowercase();
            let c0_is_cat = matches!(
                c0_lc.as_str(),
                "character"
                    | "characters"
                    | "surname"
                    | "surnames"
                    | "location"
                    | "locations"
                    | "place"
                    | "places"
                    | "organization"
                    | "organizations"
                    | "faction"
                    | "factions"
                    | "item"
                    | "items"
                    | "artifact"
                    | "artifacts"
                    | "skill"
                    | "skills"
                    | "technique"
                    | "techniques"
                    | "ability"
                    | "abilities"
                    | "spell"
                    | "spells"
                    | "title"
                    | "titles"
                    | "epithet"
                    | "epithets"
                    | "nickname"
                    | "nicknames"
                    | "concept"
                    | "concepts"
                    | "realm"
                    | "realms"
                    | "species"
                    | "race"
                    | "races"
                    | "creature"
                    | "creatures"
                    | "monster"
                    | "monsters"
                    | "beast"
                    | "beasts"
                    | "term"
                    | "terms"
                    | "other"
            ) || (c0.is_ascii()
                && !c0.is_empty()
                && c0.len() <= 24
                && c1.chars().any(is_cjk_char));
            if c0_is_cat {
                validate_and_push(
                    &mut csv_terms,
                    &mut csv_skipped,
                    c1,
                    c2,
                    c0,
                    rec.get(3).unwrap_or(""),
                    rec.get(4).unwrap_or(""),
                    vec![],
                );
            } else {
                validate_and_push(
                    &mut csv_terms,
                    &mut csv_skipped,
                    c0,
                    c1,
                    c2,
                    rec.get(3).unwrap_or(""),
                    rec.get(4).unwrap_or(""),
                    vec![],
                );
            }
        } else if rec.len() == 2 {
            validate_and_push(
                &mut csv_terms,
                &mut csv_skipped,
                rec.get(0).unwrap_or(""),
                rec.get(1).unwrap_or(""),
                "Character",
                "",
                "",
                vec![],
            );
        }
    }
    if !csv_terms.is_empty() {
        result.format = if delimiter == b'\t' { "tsv" } else { "csv" }.into();
        result.terms = csv_terms;
        result.skipped = csv_skipped;
        return result;
    }

    result.format = "unparseable".into();
    result.warnings.push(format!(
        "Could not parse glossary entries from response ({} chars)",
        cleaned.chars().count()
    ));
    result
}

#[derive(Clone)]
pub struct GlossaryStore {
    db: Db,
}

/// Compute Legacy-compatible `raw-name-v2` SHA-256 identity hash for a glossary entry type.
/// Uses sorted, trimmed, casefolded source names so manual translation/description edits
/// never invalidate completed refinement, while adding/removing a source term does.
pub fn compute_refinement_identity_hash(type_key: &str, sources: &[&str]) -> String {
    use sha2::{Digest, Sha256};
    let mut ids: Vec<String> = sources
        .iter()
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    ids.sort();
    ids.dedup();
    let payload = serde_json::json!({
        "version": "raw-name-v2",
        "entry_type": type_key.trim().to_lowercase(),
        "raw_names": ids,
    });
    let mut hasher = Sha256::new();
    hasher.update(payload.to_string().as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Compute a deterministic SHA-256 hash for a single glossary refinement chunk so completed
/// chunks survive job stops or partial failures and are reused instead of re-run from chunk 1.
pub fn compute_refinement_chunk_hash(
    columns: &[&str],
    delimiter: char,
    payload: &str,
) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(b"refine-chunk-v1\0");
    hasher.update(columns.join("|").as_bytes());
    hasher.update(b"\0");
    let mut d = [0u8; 4];
    hasher.update(delimiter.encode_utf8(&mut d).as_bytes());
    hasher.update(b"\0");
    hasher.update(payload.as_bytes());
    format!("{:x}", hasher.finalize())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlossaryRefinementProgress {
    pub book_id: String,
    pub type_key: String,
    pub entry_type: String,
    pub status: String,
    pub input_identity_hash: String,
    pub output_identity_hash: String,
    pub model_name: String,
    pub entry_count_before: usize,
    pub entry_count_after: usize,
    pub completed_chunks: usize,
    pub total_chunks: usize,
    pub error: String,
    pub updated_at: i64,
}

impl GlossaryStore {
    pub fn new(db: Db) -> Self {
        Self { db }
    }

    /// The app settings (they live in the same database as the glossary).
    pub fn settings(&self) -> crate::config::ConfigStore {
        crate::config::ConfigStore::new(self.db.clone())
    }

    pub fn list(&self, book_id: &str) -> Result<Vec<GlossaryTerm>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                r#"
                SELECT id, book_id, source, translation, category, gender, aliases_json,
                       note, auto_inject, occurrences, first_chapter
                FROM glossary_terms
                WHERE book_id = ?1
                ORDER BY id ASC
                "#,
            )?;
            let rows = stmt.query_map(params![book_id], |r| {
                let aliases_raw: String = r.get(6)?;
                let aliases: Vec<String> = serde_json::from_str(&aliases_raw).unwrap_or_default();
                let auto_inject: i64 = r.get(8)?;
                Ok(GlossaryTerm {
                    id: r.get(0)?,
                    book_id: r.get(1)?,
                    source: r.get(2)?,
                    translation: r.get(3)?,
                    category: r.get(4)?,
                    gender: r.get(5)?,
                    aliases,
                    note: r.get(7)?,
                    auto_inject: auto_inject != 0,
                    occurrences: r.get(9).unwrap_or(1),
                    first_chapter: r.get(10).unwrap_or_default(),
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
    }

    pub fn add(&self, book_id: &str, term: &NewGlossaryTerm) -> Result<i64> {
        self.add_with_chapter(book_id, term, "")
    }

    pub fn add_with_chapter(
        &self,
        book_id: &str,
        term: &NewGlossaryTerm,
        chapter_ref: &str,
    ) -> Result<i64> {
        let now = Utc::now().timestamp();
        let aliases_json = serde_json::to_string(&term.aliases)?;
        self.db.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO glossary_terms (
                    book_id, source, translation, category, gender, aliases_json,
                    note, auto_inject, occurrences, first_chapter, updated_at
                )
                VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1, ?9, ?10)
                "#,
                params![
                    book_id,
                    term.source.trim(),
                    term.translation.trim(),
                    term.category.trim(),
                    term.gender.trim(),
                    aliases_json,
                    term.note.trim(),
                    if term.auto_inject { 1 } else { 0 },
                    chapter_ref,
                    now,
                ],
            )?;
            Ok(c.last_insert_rowid())
        })
    }

    /// Fuzzy-aware upsert/merge matching Legacy's `skip_duplicate_entries`:
    /// strips honorifics, checks exact + fuzzy similarity (`threshold`, default 0.90),
    /// increments `occurrences`, and enriches missing `gender`/`note`/`aliases` on merge.
    pub fn upsert_or_merge(
        &self,
        book_id: &str,
        term: &NewGlossaryTerm,
        chapter_ref: &str,
        fuzzy_threshold: f64,
    ) -> Result<UpsertOutcome> {
        let src = term.source.trim();
        let tr = term.translation.trim();
        if src.is_empty() || tr.is_empty() {
            return Ok(UpsertOutcome::Skipped);
        }
        let existing = self.list(book_id)?;
        let norm_new = despaced(&strip_honorifics(src));
        let dedup = if fuzzy_threshold < 1.0 {
            crate::glossary_output::DedupOptions::from_config(&self.settings())
        } else {
            crate::glossary_output::DedupOptions::default()
        };

        let mut matched: Option<&GlossaryTerm> = None;
        for ex in &existing {
            if ex.source.trim().eq_ignore_ascii_case(src) {
                matched = Some(ex);
                break;
            }
            let norm_ex = despaced(&strip_honorifics(&ex.source));
            if !norm_new.is_empty() && norm_new == norm_ex {
                matched = Some(ex);
                break;
            }
            if fuzzy_threshold < 1.0
                && norm_new.chars().count() >= 2
                && norm_ex.chars().count() >= 2
                && (normalized_similarity(&norm_new, &norm_ex) >= fuzzy_threshold
                    // the substring matcher (`glossary_partial_ratio_weight` / `_gender_only`)
                    || dedup.partial_score(&norm_new, &norm_ex, &term.category, &ex.category)
                        >= fuzzy_threshold)
            {
                matched = Some(ex);
                break;
            }
        }

        if let Some(ex) = matched {
            let now = Utc::now().timestamp();
            let mut merged_aliases = ex.aliases.clone();
            if !ex.source.trim().eq_ignore_ascii_case(src)
                && !merged_aliases.iter().any(|a| a.eq_ignore_ascii_case(src))
            {
                merged_aliases.push(src.to_string());
            }
            for a in &term.aliases {
                if !a.trim().is_empty() && !merged_aliases.iter().any(|x| x.eq_ignore_ascii_case(a))
                {
                    merged_aliases.push(a.trim().to_string());
                }
            }
            let new_gender = if ex.gender.trim().is_empty() && !term.gender.trim().is_empty() {
                term.gender.trim().to_string()
            } else {
                ex.gender.clone()
            };
            let new_note = if ex.note.trim().is_empty() && !term.note.trim().is_empty() {
                term.note.trim().to_string()
            } else {
                ex.note.clone()
            };
            let aliases_json = serde_json::to_string(&merged_aliases)?;
            self.db.with_conn(|c| {
                c.execute(
                    r#"
                    UPDATE glossary_terms
                    SET occurrences = occurrences + 1,
                        gender = ?1,
                        note = ?2,
                        aliases_json = ?3,
                        updated_at = ?4
                    WHERE id = ?5
                    "#,
                    params![new_gender, new_note, aliases_json, now, ex.id],
                )?;
                Ok(())
            })?;
            return Ok(UpsertOutcome::Merged(ex.id));
        }

        let id = self.add_with_chapter(book_id, term, chapter_ref)?;
        Ok(UpsertOutcome::Added(id))
    }

    pub fn replace_all(&self, book_id: &str, terms: &[NewGlossaryTerm]) -> Result<usize> {
        let now = Utc::now().timestamp();
        let mut prev_meta: HashMap<String, (i64, String)> = HashMap::new();
        if let Ok(existing) = self.list(book_id) {
            for ex in existing {
                let key = ex.source.trim().to_lowercase();
                if !key.is_empty() {
                    prev_meta.insert(key, (ex.occurrences.max(1), ex.first_chapter));
                }
            }
        }
        self.db.with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            tx.execute(
                "DELETE FROM glossary_terms WHERE book_id = ?1",
                params![book_id],
            )?;
            {
                let mut stmt = tx.prepare(
                    r#"
                    INSERT INTO glossary_terms (
                        book_id, source, translation, category, gender, aliases_json,
                        note, auto_inject, occurrences, first_chapter, updated_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
                    "#,
                )?;
                for t in terms {
                    let src_trim = t.source.trim();
                    let (occ, first_ch) = prev_meta
                        .get(&src_trim.to_lowercase())
                        .cloned()
                        .unwrap_or_else(|| (1, String::new()));
                    let aliases_json = serde_json::to_string(&t.aliases)?;
                    stmt.execute(params![
                        book_id,
                        src_trim,
                        t.translation.trim(),
                        t.category.trim(),
                        t.gender.trim(),
                        aliases_json,
                        t.note.trim(),
                        if t.auto_inject { 1 } else { 0 },
                        occ,
                        first_ch,
                        now,
                    ])?;
                }
            }
            tx.commit()?;
            Ok(terms.len())
        })
    }

    pub fn update(
        &self,
        id: i64,
        patch: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            if let Some(v) = patch.get("source").and_then(|v| v.as_str()) {
                c.execute(
                    "UPDATE glossary_terms SET source = ?1, updated_at = ?2 WHERE id = ?3",
                    params![v.trim(), now, id],
                )?;
            }
            if let Some(v) = patch.get("translation").and_then(|v| v.as_str()) {
                c.execute(
                    "UPDATE glossary_terms SET translation = ?1, updated_at = ?2 WHERE id = ?3",
                    params![v.trim(), now, id],
                )?;
            }
            if let Some(v) = patch.get("category").and_then(|v| v.as_str()) {
                c.execute(
                    "UPDATE glossary_terms SET category = ?1, updated_at = ?2 WHERE id = ?3",
                    params![v.trim(), now, id],
                )?;
            }
            if let Some(v) = patch.get("note").and_then(|v| v.as_str()) {
                c.execute(
                    "UPDATE glossary_terms SET note = ?1, updated_at = ?2 WHERE id = ?3",
                    params![v.trim(), now, id],
                )?;
            }
            if let Some(v) = patch.get("gender").and_then(|v| v.as_str()) {
                c.execute(
                    "UPDATE glossary_terms SET gender = ?1, updated_at = ?2 WHERE id = ?3",
                    params![v.trim(), now, id],
                )?;
            }
            if let Some(v) = patch.get("auto_inject").and_then(|v| v.as_bool()) {
                c.execute(
                    "UPDATE glossary_terms SET auto_inject = ?1, updated_at = ?2 WHERE id = ?3",
                    params![if v { 1 } else { 0 }, now, id],
                )?;
            }
            if let Some(arr) = patch.get("aliases").and_then(|v| v.as_array()) {
                let aliases: Vec<String> = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect();
                let json = serde_json::to_string(&aliases)?;
                c.execute(
                    "UPDATE glossary_terms SET aliases_json = ?1, updated_at = ?2 WHERE id = ?3",
                    params![json, now, id],
                )?;
            }
            Ok(())
        })
    }

    pub fn delete_many(&self, ids: &[i64]) -> Result<usize> {
        self.db.with_conn(|c| {
            let mut removed = 0;
            for id in ids {
                removed += c.execute("DELETE FROM glossary_terms WHERE id = ?1", params![id])?;
            }
            Ok(removed)
        })
    }

    pub fn count_duplicates(&self, book_id: &str) -> Result<usize> {
        let all = self.list(book_id)?;
        let mut seen = HashSet::new();
        let mut dupes = 0usize;
        for t in all {
            let k = despaced(&strip_honorifics(&t.source));
            if k.is_empty() || !seen.insert(k) {
                dupes += 1;
            }
        }
        Ok(dupes)
    }

    pub fn deduplicate(&self, book_id: &str) -> Result<usize> {
        self.deduplicate_fuzzy(book_id, 0.90)
    }

    pub fn deduplicate_fuzzy(&self, book_id: &str, threshold: f64) -> Result<usize> {
        let all = self.list(book_id)?;
        let dedup = crate::glossary_output::DedupOptions::from_config(&self.settings());
        let mut kept: Vec<(String, GlossaryTerm)> = Vec::new();
        let mut to_delete = Vec::new();
        for t in all {
            let norm = despaced(&strip_honorifics(&t.source));
            if norm.is_empty() {
                to_delete.push(t.id);
                continue;
            }
            let dup = kept.iter().any(|(kn, kt)| {
                kn == &norm
                    || (threshold < 1.0
                        && norm.chars().count() >= 2
                        && kn.chars().count() >= 2
                        && (normalized_similarity(kn, &norm) >= threshold
                            || dedup.partial_score(kn, &norm, &kt.category, &t.category)
                                >= threshold))
            });
            if dup {
                to_delete.push(t.id);
            } else {
                kept.push((norm, t));
            }
        }
        self.delete_many(&to_delete)
    }

    /// 6-tier script-aware glossary matcher over plain text extracted from chapter HTML.
    /// Layers book glossary over `"global"` glossary (book terms win on source collision)
    /// and applies zero-match relaxation if strict tiers match nothing.
    pub fn match_terms_for_text(
        &self,
        book_id: &str,
        source_html_or_text: &str,
        include_global: bool,
    ) -> Result<(Vec<GlossaryMatchResult>, usize, bool)> {
        let mut combined = self.list(book_id)?;
        if include_global && book_id != "global" {
            let existing: HashSet<String> = combined.iter().map(|t| despaced(&t.source)).collect();
            for gt in self.list("global").unwrap_or_default() {
                if !existing.contains(&despaced(&gt.source)) {
                    combined.push(gt);
                }
            }
        }
        let total = combined.len();
        if total == 0 {
            return Ok((Vec::new(), 0, false));
        }

        let plain = strip_html_to_text(source_html_or_text);
        let plain_lc = plain.to_lowercase();
        let plain_despaced = despaced(&plain);

        let mut matches = Vec::new();
        for t in &combined {
            if !t.auto_inject || t.source.trim().is_empty() {
                continue;
            }
            let src = t.source.trim();
            let src_lc = src.to_lowercase();

            // Tier 5: Exact match (ASCII word-boundary guarded)
            let tier = if is_ascii_word_term(src) {
                if contains_ascii_word(&plain_lc, &src_lc) {
                    Some(5)
                } else {
                    None
                }
            } else if plain.contains(src) {
                Some(5)
            } else if plain_lc.contains(&src_lc) {
                // Tier 4: Casefolded match
                Some(4)
            } else {
                // Tier 3: Despaced match (handles spaces & CJK middle dots)
                let src_desp = despaced(src);
                if src_desp.chars().count() >= 2 && plain_despaced.contains(&src_desp) {
                    Some(3)
                } else {
                    // Tier 2: Honorific-stripped match
                    let stripped = strip_honorifics(src);
                    let stripped_desp = despaced(&stripped);
                    if stripped != src
                        && stripped_desp.chars().count() >= 2
                        && plain_despaced.contains(&stripped_desp)
                    {
                        Some(2)
                    } else {
                        // Tier 1: Alias match or multi-word character name-part match
                        let alias_hit = t.aliases.iter().any(|a| {
                            let a_t = a.trim();
                            if a_t.is_empty() {
                                return false;
                            }
                            if is_ascii_word_term(a_t) {
                                contains_ascii_word(&plain_lc, &a_t.to_lowercase())
                            } else {
                                plain.contains(a_t) || plain_despaced.contains(&despaced(a_t))
                            }
                        });
                        if alias_hit {
                            Some(1)
                        } else if t.category.eq_ignore_ascii_case("character") {
                            let part_hit = src
                                .split(|c: char| c.is_whitespace() || matches!(c, '・' | '·'))
                                .any(|part| {
                                    let p = part.trim();
                                    p.chars().count() >= 2
                                        && if is_ascii_word_term(p) {
                                            p.len() >= 3
                                                && contains_ascii_word(&plain_lc, &p.to_lowercase())
                                        } else {
                                            plain.contains(p)
                                        }
                                });
                            if part_hit {
                                Some(1)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                }
            };

            if let Some(tier) = tier {
                matches.push(GlossaryMatchResult {
                    term: t.clone(),
                    tier,
                });
            }
        }

        // Zero-match relaxation fallback
        let mut relaxed = false;
        if matches.is_empty() {
            for t in &combined {
                if !t.auto_inject || t.source.trim().is_empty() {
                    continue;
                }
                let src_lc = t.source.trim().to_lowercase();
                if plain_lc.contains(&src_lc) {
                    matches.push(GlossaryMatchResult {
                        term: t.clone(),
                        tier: 0,
                    });
                }
            }
            if !matches.is_empty() {
                relaxed = true;
            }
        }

        // Sort highest tier first, then longest source first
        matches.sort_by(|a, b| {
            b.tier.cmp(&a.tier).then_with(|| {
                b.term
                    .source
                    .chars()
                    .count()
                    .cmp(&a.term.source.chars().count())
            })
        });

        Ok((matches, total, relaxed))
    }

    /// Legacy-compatible convenience wrapper returning matched terms.
    pub fn terms_for_text(&self, book_id: &str, source_text: &str) -> Result<Vec<GlossaryTerm>> {
        let (matched, _, _) = self.match_terms_for_text(book_id, source_text, true)?;
        Ok(matched.into_iter().map(|m| m.term).collect())
    }

    /// Format matched glossary entries into a compact, category-grouped, token-budgeted prompt block.
    /// When `exclude_applied_in_translated` is provided (Multipass Refinement), omits entries whose
    /// `translation` already appears in the translated draft.
    pub fn format_glossary_prompt(
        &self,
        book_id: &str,
        source_html: &str,
        exclude_applied_in_translated: Option<&str>,
        max_chars_budget: usize,
        include_global: bool,
    ) -> Result<GlossaryInjection> {
        let (matched, total_in_glossary, relaxed) =
            self.match_terms_for_text(book_id, source_html, include_global)?;
        let matched_count = matched.len();
        if matched.is_empty() {
            return Ok(GlossaryInjection {
                total_in_glossary,
                relaxed,
                ..Default::default()
            });
        }

        let translated_lc =
            exclude_applied_in_translated.map(|s| strip_html_to_text(s).to_lowercase());
        let mut excluded_applied_count = 0usize;
        let mut grouped: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut injected_count = 0usize;
        let mut used_chars = 0usize;
        let budget = max_chars_budget.max(1000);

        for m in matched {
            let t = m.term;
            if let Some(ref tr_text) = translated_lc {
                let tr_needle = t.translation.trim().to_lowercase();
                if !tr_needle.is_empty() && tr_text.contains(&tr_needle) {
                    excluded_applied_count += 1;
                    continue;
                }
            }
            let cat = if t.category.trim().is_empty() {
                "General".to_string()
            } else {
                t.category.trim().to_string()
            };
            let gender_tag = if t.gender.trim().is_empty() {
                String::new()
            } else {
                format!(" [{}]", t.gender.trim())
            };
            let note_tag = if t.note.trim().is_empty() {
                String::new()
            } else {
                format!(": {}", t.note.trim())
            };
            let line = format!(
                "* {} = {}{}{}",
                t.source, t.translation, gender_tag, note_tag
            );
            if used_chars + line.len() + 2 > budget && injected_count > 0 {
                break;
            }
            used_chars += line.len() + 2;
            grouped.entry(cat).or_default().push(line);
            injected_count += 1;
        }

        if injected_count == 0 {
            return Ok(GlossaryInjection {
                total_in_glossary,
                matched_count,
                excluded_applied_count,
                injected_count: 0,
                relaxed,
                prompt_block: String::new(),
            });
        }

        let mut prompt_block =
            String::from("\n\nGlossary (use these exact translations strictly):\n");
        for (cat, lines) in grouped {
            prompt_block.push_str(&format!("=== {} ===\n", cat.to_uppercase()));
            for l in lines {
                prompt_block.push_str(&l);
                prompt_block.push('\n');
            }
        }

        Ok(GlossaryInjection {
            prompt_block,
            total_in_glossary,
            matched_count,
            excluded_applied_count,
            injected_count,
            relaxed,
        })
    }

    /// Atomically mirror a book's SQLite glossary to `<output_folder>/glossary.csv` (and `glossary.json`
    /// with "Output legacy JSON format"), in the format the glossary settings choose.
    pub fn export_book_files(
        &self,
        book_id: &str,
        output_folder: &Path,
    ) -> Result<(usize, std::path::PathBuf, std::path::PathBuf)> {
        let terms = self.list(book_id)?;
        std::fs::create_dir_all(output_folder)?;
        let json_path = output_folder.join("glossary.json");
        let csv_path = output_folder.join("glossary.csv");
        // PySide6's formats: the token-efficient text unless "Use legacy CSV format", and the JSON
        // file only with "Output legacy JSON format".
        let opts = crate::glossary_output::ExportOptions::from_config(&self.settings());

        if opts.legacy_json {
            self.write_glossary_json(&terms, output_folder, &json_path)?;
        }

        // Write CSV atomically
        let csv_buf = opts.render(&terms)?.into_bytes();
        let tmp_csv = output_folder.join(format!(".glossary.csv.tmp.{}", std::process::id()));
        std::fs::write(&tmp_csv, &csv_buf)?;
        if std::fs::rename(&tmp_csv, &csv_path).is_err() {
            let _ = std::fs::remove_file(&tmp_csv);
            std::fs::write(&csv_path, &csv_buf)?;
        }

        Ok((terms.len(), csv_path, json_path))
    }

    fn write_glossary_json(
        &self,
        terms: &[GlossaryTerm],
        output_folder: &Path,
        json_path: &Path,
    ) -> Result<()> {
        // Write JSON atomically
        let json_entries: Vec<serde_json::Value> = terms
            .iter()
            .map(|t| {
                serde_json::json!({
                    "type": t.category,
                    "raw_name": t.source,
                    "translated_name": t.translation,
                    "gender": t.gender,
                    "description": t.note,
                    "aliases": t.aliases,
                    "occurrences": t.occurrences,
                })
            })
            .collect();
        let json_str = serde_json::to_string_pretty(&json_entries)?;
        let tmp_json = output_folder.join(format!(".glossary.json.tmp.{}", std::process::id()));
        std::fs::write(&tmp_json, &json_str)?;
        if std::fs::rename(&tmp_json, json_path).is_err() {
            let _ = std::fs::remove_file(&tmp_json);
            std::fs::write(json_path, &json_str)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Resumable Glossary Extraction Progress
    // -----------------------------------------------------------------------
    pub fn mark_chapter_extracted(
        &self,
        book_id: &str,
        chapter_key: &str,
        status: &str,
        model_name: &str,
        key_identifier: &str,
        extracted_count: usize,
        qa_issues: &[String],
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        let issues_json = serde_json::to_string(qa_issues).unwrap_or_else(|_| "[]".into());
        self.db.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO glossary_progress (
                    book_id, chapter_key, status, model_name, key_identifier,
                    extracted_count, qa_issues_json, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                ON CONFLICT(book_id, chapter_key) DO UPDATE SET
                    status = excluded.status,
                    model_name = excluded.model_name,
                    key_identifier = excluded.key_identifier,
                    extracted_count = excluded.extracted_count,
                    qa_issues_json = excluded.qa_issues_json,
                    updated_at = excluded.updated_at
                "#,
                params![
                    book_id,
                    chapter_key,
                    status,
                    model_name,
                    key_identifier,
                    extracted_count as i64,
                    issues_json,
                    now,
                ],
            )?;
            Ok(())
        })
    }

    pub fn completed_extraction_keys(&self, book_id: &str) -> Result<HashSet<String>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT chapter_key FROM glossary_progress WHERE book_id = ?1 AND status = 'completed'",
            )?;
            let rows = stmt.query_map(params![book_id], |r| r.get::<_, String>(0))?;
            let mut set = HashSet::new();
            for r in rows {
                set.insert(r?);
            }
            Ok(set)
        })
    }

    pub fn list_extraction_progress(
        &self,
        book_id: &str,
    ) -> Result<std::collections::HashMap<String, (String, usize, String)>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT chapter_key, status, extracted_count, model_name FROM glossary_progress WHERE book_id = ?1",
            )?;
            let rows = stmt.query_map(params![book_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2).unwrap_or(0).max(0) as usize,
                    r.get::<_, String>(3).unwrap_or_default(),
                ))
            })?;
            let mut map = std::collections::HashMap::new();
            for r in rows {
                let (k, st, cnt, model) = r?;
                map.insert(k, (st, cnt, model));
            }
            Ok(map)
        })
    }

    /// Bulk find-and-replace across glossary entries for `book_id` in a single SQLite transaction.
    /// `field` can be `"translation"`, `"source"`, `"category"`, `"note"`, or `"all"`.
    pub fn bulk_replace(
        &self,
        book_id: &str,
        find: &str,
        replace_with: &str,
        field: &str,
        is_regex: bool,
        case_sensitive: bool,
    ) -> Result<usize> {
        if find.is_empty() {
            return Ok(0);
        }
        let re = if is_regex {
            let pat = if case_sensitive {
                find.to_string()
            } else {
                format!("(?i){find}")
            };
            Some(regex::Regex::new(&pat)?)
        } else if !case_sensitive {
            Some(regex::Regex::new(&format!("(?i){}", regex::escape(find)))?)
        } else {
            None
        };

        let apply = |s: &str| -> String {
            if let Some(ref r) = re {
                if is_regex {
                    r.replace_all(s, replace_with).into_owned()
                } else {
                    r.replace_all(s, regex::NoExpand(replace_with)).into_owned()
                }
            } else {
                s.replace(find, replace_with)
            }
        };

        let terms = self.list(book_id)?;
        let f = field.trim().to_ascii_lowercase();
        let now = Utc::now().timestamp();
        let mut updated = 0usize;

        self.db.with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            for t in &terms {
                let new_src = if f == "source" || f == "all" {
                    apply(&t.source)
                } else {
                    t.source.clone()
                };
                let new_tr = if f == "translation" || f == "all" || f.is_empty() {
                    apply(&t.translation)
                } else {
                    t.translation.clone()
                };
                let new_cat = if f == "category" || f == "all" {
                    apply(&t.category)
                } else {
                    t.category.clone()
                };
                let new_note = if f == "note" || f == "all" {
                    apply(&t.note)
                } else {
                    t.note.clone()
                };
                if new_src != t.source
                    || new_tr != t.translation
                    || new_cat != t.category
                    || new_note != t.note
                {
                    tx.execute(
                        "UPDATE glossary_terms SET source=?1, translation=?2, category=?3, note=?4, updated_at=?5 WHERE id=?6",
                        params![new_src, new_tr, new_cat, new_note, now, t.id],
                    )?;
                    updated += 1;
                }
            }
            tx.commit()?;
            Ok(updated)
        })
    }

    pub fn upsert_refinement_progress(&self, rec: &GlossaryRefinementProgress) -> Result<()> {
        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO glossary_refinement_progress (
                    book_id, type_key, entry_type, status,
                    input_identity_hash, output_identity_hash, model_name,
                    entry_count_before, entry_count_after,
                    completed_chunks, total_chunks, error, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                ON CONFLICT(book_id, type_key) DO UPDATE SET
                    entry_type = excluded.entry_type,
                    status = excluded.status,
                    input_identity_hash = CASE WHEN excluded.input_identity_hash != '' THEN excluded.input_identity_hash ELSE glossary_refinement_progress.input_identity_hash END,
                    output_identity_hash = CASE WHEN excluded.output_identity_hash != '' THEN excluded.output_identity_hash ELSE glossary_refinement_progress.output_identity_hash END,
                    model_name = CASE WHEN excluded.model_name != '' THEN excluded.model_name ELSE glossary_refinement_progress.model_name END,
                    entry_count_before = excluded.entry_count_before,
                    entry_count_after = excluded.entry_count_after,
                    completed_chunks = excluded.completed_chunks,
                    total_chunks = excluded.total_chunks,
                    error = excluded.error,
                    updated_at = excluded.updated_at
                "#,
                params![
                    rec.book_id,
                    rec.type_key,
                    rec.entry_type,
                    rec.status,
                    rec.input_identity_hash,
                    rec.output_identity_hash,
                    rec.model_name,
                    rec.entry_count_before as i64,
                    rec.entry_count_after as i64,
                    rec.completed_chunks as i64,
                    rec.total_chunks as i64,
                    rec.error,
                    now,
                ],
            )?;
            Ok(())
        })
    }

    pub fn list_refinement_progress(&self, book_id: &str) -> Result<Vec<GlossaryRefinementProgress>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                r#"
                SELECT book_id, type_key, entry_type, status,
                       input_identity_hash, output_identity_hash, model_name,
                       entry_count_before, entry_count_after,
                       completed_chunks, total_chunks, error, updated_at
                FROM glossary_refinement_progress
                WHERE book_id = ?1
                ORDER BY entry_type ASC
                "#,
            )?;
            let rows = stmt.query_map(params![book_id], |r| {
                Ok(GlossaryRefinementProgress {
                    book_id: r.get(0)?,
                    type_key: r.get(1)?,
                    entry_type: r.get(2)?,
                    status: r.get(3)?,
                    input_identity_hash: r.get(4)?,
                    output_identity_hash: r.get(5)?,
                    model_name: r.get(6)?,
                    entry_count_before: r.get::<_, i64>(7).unwrap_or(0).max(0) as usize,
                    entry_count_after: r.get::<_, i64>(8).unwrap_or(0).max(0) as usize,
                    completed_chunks: r.get::<_, i64>(9).unwrap_or(0).max(0) as usize,
                    total_chunks: r.get::<_, i64>(10).unwrap_or(0).max(0) as usize,
                    error: r.get(11)?,
                    updated_at: r.get(12)?,
                })
            })?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r?);
            }
            Ok(out)
        })
    }

    pub fn save_refinement_chunk(
        &self,
        book_id: &str,
        chunk_hash: &str,
        type_keys: &[String],
        label: &str,
        model_name: &str,
        refined_terms: &[NewGlossaryTerm],
    ) -> Result<()> {
        let now = Utc::now().timestamp();
        let types_json = serde_json::to_string(type_keys)?;
        let terms_json = serde_json::to_string(refined_terms)?;
        self.db.with_conn(|c| {
            c.execute(
                r#"
                INSERT INTO glossary_refinement_chunks (
                    book_id, chunk_hash, type_keys_json, label, model_name, refined_terms_json, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                ON CONFLICT(book_id, chunk_hash) DO UPDATE SET
                    type_keys_json = excluded.type_keys_json,
                    label = excluded.label,
                    model_name = excluded.model_name,
                    refined_terms_json = excluded.refined_terms_json,
                    updated_at = excluded.updated_at
                "#,
                params![book_id, chunk_hash, types_json, label, model_name, terms_json, now],
            )?;
            Ok(())
        })
    }

    pub fn get_refinement_chunk(
        &self,
        book_id: &str,
        chunk_hash: &str,
    ) -> Result<Option<(Vec<NewGlossaryTerm>, String)>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT refined_terms_json, model_name FROM glossary_refinement_chunks WHERE book_id = ?1 AND chunk_hash = ?2",
            )?;
            let mut rows = stmt.query_map(params![book_id, chunk_hash], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            match rows.next().transpose()? {
                Some((terms_json, model_name)) => {
                    let terms: Vec<NewGlossaryTerm> =
                        serde_json::from_str(&terms_json).unwrap_or_default();
                    if terms.is_empty() {
                        Ok(None)
                    } else {
                        Ok(Some((terms, model_name)))
                    }
                }
                None => Ok(None),
            }
        })
    }

    pub fn clear_refinement_chunks(&self, book_id: &str) -> Result<()> {
        self.db.with_conn(|c| {
            c.execute(
                "DELETE FROM glossary_refinement_chunks WHERE book_id = ?1",
                params![book_id],
            )?;
            Ok(())
        })
    }

    pub fn clear_refinement_progress(&self, book_id: &str) -> Result<()> {
        self.db.with_conn(|c| {
            c.execute(
                "DELETE FROM glossary_refinement_progress WHERE book_id = ?1",
                params![book_id],
            )?;
            let _ = c.execute(
                "DELETE FROM glossary_refinement_chunks WHERE book_id = ?1",
                params![book_id],
            );
            Ok(())
        })
    }

    pub fn clear_extraction_progress(&self, book_id: &str) -> Result<()> {
        self.db.with_conn(|c| {
            c.execute(
                "DELETE FROM glossary_progress WHERE book_id = ?1",
                params![book_id],
            )?;
            Ok(())
        })
    }

    /// Reset a book's glossary extraction progress and (unless `progress_only` is true)
    /// wipe all glossary terms from SQLite plus `<output_folder>/glossary.{csv,json}` on disk
    /// so extraction can restart cleanly from Chapter 1.
    pub fn clear_book_glossary(
        &self,
        book_id: &str,
        output_folder: Option<&Path>,
        progress_only: bool,
    ) -> Result<(usize, usize)> {
        let (removed_terms, removed_progress) = self.db.with_conn(|c| {
            let prog = c.execute(
                "DELETE FROM glossary_progress WHERE book_id = ?1",
                params![book_id],
            )?;
            let _ = c.execute(
                "DELETE FROM glossary_refinement_progress WHERE book_id = ?1",
                params![book_id],
            );
            let _ = c.execute(
                "DELETE FROM glossary_refinement_chunks WHERE book_id = ?1",
                params![book_id],
            );
            let terms = if progress_only {
                0
            } else {
                c.execute(
                    "DELETE FROM glossary_terms WHERE book_id = ?1",
                    params![book_id],
                )?
            };
            Ok((terms, prog))
        })?;
        if !progress_only {
            if let Some(dir) = output_folder {
                let _ = std::fs::remove_file(dir.join("glossary.csv"));
                let _ = std::fs::remove_file(dir.join("glossary.json"));
            }
        }
        Ok((removed_terms, removed_progress))
    }

    /// Fast single-transaction bulk upsert with O(1) exact + honorific-stripped deduplication.
    /// Replaces O(N²) per-row table scans + per-row commits during CSV/JSON imports and copies.
    /// Returns `(added_count, merged_count)`.
    pub fn bulk_upsert_terms_detailed(
        &self,
        book_id: &str,
        items: &[(NewGlossaryTerm, String)],
    ) -> Result<(usize, usize)> {
        if items.is_empty() {
            return Ok((0, 0));
        }

        struct IndexedEntry {
            id: i64,
            source: String,
            gender: String,
            note: String,
            aliases: Vec<String>,
        }

        let existing = self.list(book_id)?;
        let mut entries: Vec<IndexedEntry> = Vec::with_capacity(existing.len() + items.len());
        let mut exact_map: HashMap<String, usize> =
            HashMap::with_capacity(existing.len() + items.len());
        let mut norm_map: HashMap<String, usize> =
            HashMap::with_capacity(existing.len() + items.len());

        for ex in existing {
            let idx = entries.len();
            let exact_key = ex.source.trim().to_ascii_lowercase();
            let norm_key = despaced(&strip_honorifics(ex.source.trim()));
            if !exact_key.is_empty() {
                exact_map.entry(exact_key).or_insert(idx);
            }
            if !norm_key.is_empty() {
                norm_map.entry(norm_key).or_insert(idx);
            }
            entries.push(IndexedEntry {
                id: ex.id,
                source: ex.source,
                gender: ex.gender,
                note: ex.note,
                aliases: ex.aliases,
            });
        }

        let now = Utc::now().timestamp();
        let mut added = 0usize;
        let mut merged = 0usize;

        self.db.with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            {
                let mut insert_stmt = tx.prepare(
                    r#"
                    INSERT INTO glossary_terms (
                        book_id, source, translation, category, gender, aliases_json,
                        note, auto_inject, occurrences, first_chapter, updated_at
                    )
                    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1, ?9, ?10)
                    "#,
                )?;
                let mut update_stmt = tx.prepare(
                    r#"
                    UPDATE glossary_terms
                    SET occurrences = occurrences + 1,
                        gender = ?1,
                        note = ?2,
                        aliases_json = ?3,
                        updated_at = ?4
                    WHERE id = ?5
                    "#,
                )?;

                for (term, chapter_ref) in items {
                    let src = term.source.trim();
                    let tr = term.translation.trim();
                    if src.is_empty() || tr.is_empty() {
                        continue;
                    }
                    let exact_key = src.to_ascii_lowercase();
                    let norm_key = despaced(&strip_honorifics(src));

                    let match_idx = exact_map
                        .get(&exact_key)
                        .copied()
                        .or_else(|| {
                            if norm_key.is_empty() {
                                None
                            } else {
                                norm_map.get(&norm_key).copied()
                            }
                        });

                    if let Some(idx) = match_idx {
                        let ex = &mut entries[idx];
                        if !ex.source.trim().eq_ignore_ascii_case(src)
                            && !ex.aliases.iter().any(|a| a.eq_ignore_ascii_case(src))
                        {
                            ex.aliases.push(src.to_string());
                        }
                        for a in &term.aliases {
                            let at = a.trim();
                            if !at.is_empty()
                                && !ex.aliases.iter().any(|x| x.eq_ignore_ascii_case(at))
                            {
                                ex.aliases.push(at.to_string());
                            }
                        }
                        if ex.gender.trim().is_empty() && !term.gender.trim().is_empty() {
                            ex.gender = term.gender.trim().to_string();
                        }
                        if ex.note.trim().is_empty() && !term.note.trim().is_empty() {
                            ex.note = term.note.trim().to_string();
                        }
                        let aliases_json = serde_json::to_string(&ex.aliases)?;
                        update_stmt.execute(params![
                            ex.gender,
                            ex.note,
                            aliases_json,
                            now,
                            ex.id,
                        ])?;
                        merged += 1;
                    } else {
                        let cat = {
                            let c_trim = term.category.trim();
                            if c_trim.is_empty() {
                                "Other"
                            } else {
                                c_trim
                            }
                        };
                        let aliases_clean: Vec<String> = term
                            .aliases
                            .iter()
                            .map(|a| a.trim())
                            .filter(|a| !a.is_empty())
                            .map(String::from)
                            .collect();
                        let aliases_json = serde_json::to_string(&aliases_clean)?;
                        insert_stmt.execute(params![
                            book_id,
                            src,
                            tr,
                            cat,
                            term.gender.trim(),
                            aliases_json,
                            term.note.trim(),
                            if term.auto_inject { 1 } else { 0 },
                            chapter_ref,
                            now,
                        ])?;
                        let id = tx.last_insert_rowid();
                        let new_idx = entries.len();
                        exact_map.entry(exact_key).or_insert(new_idx);
                        if !norm_key.is_empty() {
                            norm_map.entry(norm_key).or_insert(new_idx);
                        }
                        entries.push(IndexedEntry {
                            id,
                            source: src.to_string(),
                            gender: term.gender.trim().to_string(),
                            note: term.note.trim().to_string(),
                            aliases: aliases_clean,
                        });
                        added += 1;
                    }
                }
            }
            tx.commit()?;
            Ok(())
        })?;

        Ok((added, merged))
    }

    /// Copy all terms from `from_book_id` into `to_book_id` (used when attaching global glossary to a book).
    pub fn copy_to_book(&self, from_book_id: &str, to_book_id: &str) -> Result<usize> {
        if from_book_id == to_book_id {
            return Ok(0);
        }
        let terms = self.list(from_book_id)?;
        let items: Vec<(NewGlossaryTerm, String)> = terms
            .into_iter()
            .map(|t| {
                (
                    NewGlossaryTerm {
                        source: t.source,
                        translation: t.translation,
                        category: t.category,
                        gender: t.gender,
                        aliases: t.aliases,
                        note: t.note,
                        auto_inject: t.auto_inject,
                    },
                    t.first_chapter,
                )
            })
            .collect();
        let (added, _) = self.bulk_upsert_terms_detailed(to_book_id, &items)?;
        Ok(added)
    }

    /// Import a legacy CSV or JSON glossary file into a book's glossary table.
    /// Reads CSV headers dynamically (supporting custom categories like `Epithet`, `Species`,
    /// `Rank`, `Surname`, `Term`, etc.) and commits all entries in a single fast SQLite transaction.
    pub fn import_file(&self, book_id: &str, path: &Path) -> Result<usize> {
        let ext = path
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let mut items: Vec<(NewGlossaryTerm, String)> = Vec::new();
        if ext == "json" {
            let text = std::fs::read_to_string(path)?;
            let text = text.trim_start_matches('\u{FEFF}');
            let val: serde_json::Value = serde_json::from_str(text)?;
            let arr_opt = val.as_array().or_else(|| {
                val.get("terms")
                    .or_else(|| val.get("entries"))
                    .or_else(|| val.get("glossary"))
                    .and_then(|v| v.as_array())
            });
            if let Some(arr) = arr_opt {
                items.reserve(arr.len());
                for item in arr {
                    let src = item
                        .get("raw_name")
                        .or_else(|| item.get("source"))
                        .or_else(|| item.get("original"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let tr = item
                        .get("translated_name")
                        .or_else(|| item.get("translation"))
                        .or_else(|| item.get("target"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    if src.is_empty() || tr.is_empty() {
                        continue;
                    }
                    let cat = item
                        .get("type")
                        .or_else(|| item.get("category"))
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("Other");
                    let note = item
                        .get("context_note")
                        .or_else(|| item.get("description"))
                        .or_else(|| item.get("note"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim();
                    let aliases = item
                        .get("aliases")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();
                    items.push((
                        NewGlossaryTerm {
                            source: src.to_string(),
                            translation: tr.to_string(),
                            category: cat.to_string(),
                            gender: item
                                .get("gender")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .trim()
                                .to_string(),
                            aliases,
                            note: note.to_string(),
                            auto_inject: item
                                .get("auto_inject")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(true),
                        },
                        String::new(),
                    ));
                }
            }
        } else if let Some(terms) = std::fs::read_to_string(path)
            .ok()
            .and_then(|text| self.parse_token_efficient_file(&text))
        {
            // The token-efficient glossary file (the default format, "Use legacy CSV format" off)
            items.extend(terms.into_iter().map(|t| (t, String::new())));
        } else {
            let mut rdr = csv::ReaderBuilder::new()
                .flexible(true)
                .has_headers(false)
                .from_path(path)?;
            let mut records_iter = rdr.records().flatten();
            let Some(first_rec) = records_iter.next() else {
                return Ok(0);
            };
            let header_map = detect_csv_header_map(&first_rec);
            let mut push_record = |rec: &csv::StringRecord| {
                if let Some(ref map) = header_map {
                    let src = map
                        .source_col
                        .and_then(|i| rec.get(i))
                        .unwrap_or("")
                        .trim()
                        .trim_start_matches('\u{FEFF}');
                    let tr = map
                        .translation_col
                        .and_then(|i| rec.get(i))
                        .unwrap_or("")
                        .trim();
                    if src.is_empty() || tr.is_empty() {
                        return;
                    }
                    let cat = map
                        .category_col
                        .and_then(|i| rec.get(i))
                        .map(|s| s.trim().trim_start_matches('\u{FEFF}'))
                        .filter(|s| !s.is_empty())
                        .unwrap_or("Other");
                    let gender = map
                        .gender_col
                        .and_then(|i| rec.get(i))
                        .unwrap_or("")
                        .trim();
                    let note = map
                        .note_col
                        .and_then(|i| rec.get(i))
                        .unwrap_or("")
                        .trim();
                    let aliases: Vec<String> = map
                        .aliases_col
                        .and_then(|i| rec.get(i))
                        .map(|s| {
                            s.split(['|', ';'])
                                .map(str::trim)
                                .filter(|a| !a.is_empty())
                                .map(String::from)
                                .collect()
                        })
                        .unwrap_or_default();
                    items.push((
                        NewGlossaryTerm {
                            source: src.to_string(),
                            translation: tr.to_string(),
                            category: cat.to_string(),
                            gender: gender.to_string(),
                            aliases,
                            note: note.to_string(),
                            auto_inject: true,
                        },
                        String::new(),
                    ));
                } else {
                    let c0 = rec.get(0).unwrap_or("").trim().trim_start_matches('\u{FEFF}');
                    let c1 = rec.get(1).unwrap_or("").trim();
                    let c2 = rec.get(2).unwrap_or("").trim();
                    if c0.is_empty() {
                        return;
                    }
                    let c0_is_cat = is_likely_headerless_category(c0, c1, c2, rec.len());
                    let (src, tr, cat, gender, note) = if c0_is_cat && !c1.is_empty() {
                        (
                            c1,
                            c2,
                            c0,
                            rec.get(3).unwrap_or("").trim(),
                            rec.get(4).unwrap_or("").trim(),
                        )
                    } else {
                        (
                            c0,
                            c1,
                            if c2.is_empty() { "Character" } else { c2 },
                            "",
                            rec.get(3).unwrap_or("").trim(),
                        )
                    };
                    if src.is_empty() || tr.is_empty() {
                        return;
                    }
                    items.push((
                        NewGlossaryTerm {
                            source: src.to_string(),
                            translation: tr.to_string(),
                            category: cat.to_string(),
                            gender: gender.to_string(),
                            aliases: Vec::new(),
                            note: note.to_string(),
                            auto_inject: true,
                        },
                        String::new(),
                    ));
                }
            };

            if header_map.is_none() {
                push_record(&first_rec);
            }
            for rec in records_iter {
                push_record(&rec);
            }
        }
        let (added, merged) = self.bulk_upsert_terms_detailed(book_id, &items)?;
        Ok(added + merged)
    }

    /// The entries of a token-efficient glossary file (`=== SECTION ===` headers with `* raw = translated`
    /// lines), each section read back as its entry type; None when the text is not one.
    fn parse_token_efficient_file(&self, text: &str) -> Option<Vec<NewGlossaryTerm>> {
        let text = text.trim_start_matches('\u{FEFF}');
        let has_section = text.lines().any(|l| {
            let t = l.trim();
            t.starts_with("===") && t.ends_with("===") && t.len() > 6
        });
        let has_bullet = text.lines().any(|l| l.trim_start().starts_with("* "));
        if !has_section || !has_bullet {
            return None;
        }
        let types = crate::glossary_output::custom_entry_types(&self.settings());
        let parsed = parse_extraction_response(text);
        if parsed.terms.is_empty() {
            return None;
        }
        Some(
            parsed
                .terms
                .into_iter()
                .map(|mut t| {
                    t.category = crate::glossary_output::type_for_section(&t.category, &types);
                    t
                })
                .collect(),
        )
    }
}

struct CsvHeaderMap {
    category_col: Option<usize>,
    source_col: Option<usize>,
    translation_col: Option<usize>,
    gender_col: Option<usize>,
    note_col: Option<usize>,
    aliases_col: Option<usize>,
}

fn detect_csv_header_map(rec: &csv::StringRecord) -> Option<CsvHeaderMap> {
    let mut map = CsvHeaderMap {
        category_col: None,
        source_col: None,
        translation_col: None,
        gender_col: None,
        note_col: None,
        aliases_col: None,
    };
    for (idx, raw) in rec.iter().enumerate() {
        let cell = raw
            .trim()
            .trim_start_matches('\u{FEFF}')
            .to_ascii_lowercase()
            .replace([' ', '-'], "_");
        match cell.as_str() {
            "type" | "category" | "entry_type" | "kind" | "class" => {
                map.category_col.get_or_insert(idx);
            }
            "raw_name" | "source" | "original" | "raw" | "src" | "source_term" | "term"
            | "japanese" | "chinese" | "korean" | "jp" | "cn" | "kr" => {
                map.source_col.get_or_insert(idx);
            }
            "translated_name" | "translation" | "target" | "translated" | "dst" | "english"
            | "target_term" | "en" => {
                map.translation_col.get_or_insert(idx);
            }
            "gender" | "sex" => {
                map.gender_col.get_or_insert(idx);
            }
            "description" | "note" | "context_note" | "notes" | "desc" | "context"
            | "comment" => {
                map.note_col.get_or_insert(idx);
            }
            "aliases" | "alias" | "variants" => {
                map.aliases_col.get_or_insert(idx);
            }
            _ => {}
        }
    }
    if map.source_col.is_some() && (map.translation_col.is_some() || map.category_col.is_some()) {
        Some(map)
    } else {
        None
    }
}

fn is_likely_headerless_category(c0: &str, c1: &str, c2: &str, len: usize) -> bool {
    let lc = c0.to_ascii_lowercase();
    if matches!(
        lc.as_str(),
        "character"
            | "characters"
            | "location"
            | "locations"
            | "organization"
            | "organizations"
            | "faction"
            | "factions"
            | "item"
            | "items"
            | "skill"
            | "skills"
            | "technique"
            | "techniques"
            | "title"
            | "titles"
            | "concept"
            | "concepts"
            | "realm"
            | "realms"
            | "other"
            | "epithet"
            | "epithets"
            | "rank"
            | "ranks"
            | "term"
            | "terms"
            | "species"
            | "surname"
            | "surnames"
            | "creature"
            | "creatures"
            | "monster"
            | "monsters"
            | "clan"
            | "sect"
            | "place"
            | "ability"
            | "magic"
            | "spell"
            | "weapon"
            | "artifact"
            | "currency"
            | "event"
            | "era"
            | "nickname"
            | "occupation"
            | "object"
            | "guild"
            | "group"
            | "family"
    ) {
        return true;
    }
    // Fallback for custom categories in headerless Legacy 5-column CSVs (`Category,NonAsciiSource,Translation,...`)
    len >= 4
        && !c1.is_empty()
        && !c2.is_empty()
        && c0.len() <= 24
        && c0.is_ascii()
        && c0
            .chars()
            .all(|ch| ch.is_ascii_alphabetic() || ch == ' ' || ch == '_' || ch == '-')
        && !c1.is_ascii()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_csv_unit_sep_and_bullet_glossary() {
        let json_res = parse_extraction_response(
            "<think>thinking</think>\n```json\n[{\"source\":\"김독자\",\"translation\":\"Kim Dokja\",\"category\":\"character\",\"gender\":\"Male\"}]\n```",
        );
        assert_eq!(json_res.terms.len(), 1);
        assert_eq!(json_res.terms[0].translation, "Kim Dokja");

        let us_res = parse_extraction_response(
            "Character\u{001F}유중혁\u{001F}Yoo Joonghyuk\u{001F}Male\u{001F}Regressor",
        );
        assert_eq!(us_res.terms.len(), 1);
        assert_eq!(us_res.terms[0].source, "유중혁");

        let bullet_res =
            parse_extraction_response("=== CHARACTER ===\n* リン = Lin [Female]: Protagonist");
        assert_eq!(bullet_res.terms.len(), 1);
        assert_eq!(bullet_res.terms[0].gender, "Female");
    }

    #[test]
    fn parses_jsonl_trailing_commas_and_truncated_json_without_csv_corruption() {
        // Exact JSONL / ndjson output that previously fell through into CSV splitting
        let jsonl = r#"
{"source": "顾旭", "translation": "Gu Xu", "category": "character", "gender": "male", "note": "Protagonist"}
{"source": "潜龙勿用", "translation": "Hidden Dragon, Do Not Act", "category": "concept", "note": "Motto"}
{"source": "大齐王朝", "translation": "Great Qi Dynasty", "category": "organization"}
"#;
        let parsed = parse_extraction_response(jsonl);
        assert_eq!(parsed.format, "jsonl_objects");
        assert_eq!(parsed.terms.len(), 3);
        assert_eq!(parsed.terms[0].source, "顾旭");
        assert_eq!(parsed.terms[0].translation, "Gu Xu");
        assert_eq!(parsed.terms[0].category, "character");
        assert_eq!(parsed.terms[0].gender, "male");
        assert_eq!(parsed.terms[1].translation, "Hidden Dragon, Do Not Act");

        // Truncated JSON array (missing closing `]` and cut-off trailing object)
        let truncated = r#"[
{"source": "沂水县", "translation": "Yishui County", "category": "location"},
{"source": "驱魔司", "translation": "Exorcism Bureau", "category": "organization"},
{"source": "截断"#;
        let trunc_res = parse_extraction_response(truncated);
        assert_eq!(trunc_res.terms.len(), 2);
        assert_eq!(trunc_res.terms[0].source, "沂水县");
        assert_eq!(trunc_res.terms[1].translation, "Exorcism Bureau");

        // Trailing comma inside JSON array
        let trailing =
            r#"[{"source": "天行", "translation": "Tianxing Era", "category": "concept",},]"#;
        let trail_res = parse_extraction_response(trailing);
        assert_eq!(trail_res.terms.len(), 1);
        assert_eq!(trail_res.terms[0].source, "天行");
    }

    #[test]
    fn script_aware_matching_and_applied_exclusion() {
        let db = Db::open_in_memory().unwrap();
        let store = GlossaryStore::new(db);
        store
            .add(
                "b1",
                &NewGlossaryTerm {
                    source: "김독자님".into(),
                    translation: "Kim Dokja".into(),
                    category: "Character".into(),
                    gender: "Male".into(),
                    aliases: vec!["독자".into()],
                    note: "Protagonist".into(),
                    auto_inject: true,
                },
            )
            .unwrap();
        store
            .add(
                "b1",
                &NewGlossaryTerm {
                    source: "성좌".into(),
                    translation: "Constellation".into(),
                    category: "Concept".into(),
                    gender: "".into(),
                    aliases: vec![],
                    note: "".into(),
                    auto_inject: true,
                },
            )
            .unwrap();

        // Source text uses honorific-stripped name + 성좌
        let src = "<p>김독자는 성좌를 바라보았다.</p>";
        let inj = store
            .format_glossary_prompt(
                "b1",
                src,
                Some("<p>Kim Dokja looked at the star.</p>"),
                8000,
                false,
            )
            .unwrap();
        assert_eq!(inj.matched_count, 2);
        assert_eq!(inj.excluded_applied_count, 1); // Kim Dokja already present in translated draft
        assert_eq!(inj.injected_count, 1);
        assert!(inj.prompt_block.contains("Constellation"));
        assert!(!inj.prompt_block.contains("Kim Dokja"));
    }

    #[test]
    fn csv_import_honors_headers_custom_categories_and_is_fast() {
        let db = Db::open_in_memory().unwrap();
        let store = GlossaryStore::new(db);
        let tmp = tempfile::tempdir().unwrap();
        let csv_path = tmp.path().join("custom_categories.csv");
        // Include UTF-8 BOM, custom categories (`Epithet`, `Species`, `Rank`, `Surname`, `Term`),
        // quoted commas, and multiple rows per custom category so none collapse or shift left.
        let mut csv_body = String::from("\u{FEFF}type,raw_name,translated_name,gender,description\n");
        csv_body.push_str("Epithet,断肢阿姨,Amputee Auntie,Female,\n");
        csv_body.push_str("Epithet,黑裙公主,Black-dressed Princess,Female,\"Girl in black, ward 3\"\n");
        csv_body.push_str("Species,怪兽,Monster,,Supernatural entity\n");
        csv_body.push_str("Species,骑士,Knight,,A specific type of Monster\n");
        csv_body.push_str("Rank,心理治疗师,Psychotherapist,,\n");
        csv_body.push_str("Surname,顾,Gu,,Surname of Gu Ran.\n");
        csv_body.push_str("Term,窥阴症,Voyeurism,,Psychological disorder.\n");
        for i in 0..1500 {
            csv_body.push_str(&format!("Item,道具{i},Artifact {i},,Desc {i}\n"));
        }
        std::fs::write(&csv_path, &csv_body).unwrap();

        let t0 = std::time::Instant::now();
        let imported = store.import_file("b1", &csv_path).unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(imported, 1507);
        assert!(
            elapsed.as_secs() < 5,
            "bulk import of 1,507 rows should finish well under 5s, took {:?}",
            elapsed
        );

        let all = store.list("b1").unwrap();
        assert_eq!(all.len(), 1507);

        let auntie = all.iter().find(|t| t.source == "断肢阿姨").expect("断肢阿姨 present");
        assert_eq!(auntie.translation, "Amputee Auntie");
        assert_eq!(auntie.category, "Epithet");
        assert_eq!(auntie.gender, "Female");

        let princess = all.iter().find(|t| t.source == "黑裙公主").expect("黑裙公主 present");
        assert_eq!(princess.translation, "Black-dressed Princess");
        assert_eq!(princess.category, "Epithet");
        assert_eq!(princess.note, "Girl in black, ward 3");

        let monster = all.iter().find(|t| t.source == "怪兽").expect("怪兽 present");
        assert_eq!(monster.category, "Species");
        assert_eq!(monster.translation, "Monster");

        let therapist = all.iter().find(|t| t.source == "心理治疗师").expect("心理治疗师 present");
        assert_eq!(therapist.category, "Rank");
        assert_eq!(therapist.translation, "Psychotherapist");

        let gu = all.iter().find(|t| t.source == "顾").expect("顾 present");
        assert_eq!(gu.category, "Surname");
        assert_eq!(gu.translation, "Gu");

        let term = all.iter().find(|t| t.source == "窥阴症").expect("窥阴症 present");
        assert_eq!(term.category, "Term");
        assert_eq!(term.translation, "Voyeurism");

        // Ensure NO shifted bogus categories exist
        assert!(!all.iter().any(|t| t.source == "Epithet" || t.category == "Amputee Auntie"));
        assert!(!all.iter().any(|t| t.source == "Rank" || t.category == "Psychotherapist"));
        assert!(!all.iter().any(|t| t.source == "Term" || t.category == "Voyeurism"));
    }

    #[test]
    fn replace_all_preserves_term_occurrences_and_first_chapter() {
        let db = Db::open_in_memory().unwrap();
        let store = GlossaryStore::new(db);
        store
            .add_with_chapter(
                "b1",
                &NewGlossaryTerm {
                    source: "顾燃".into(),
                    translation: "Gu Ran".into(),
                    category: "Character".into(),
                    gender: "Male".into(),
                    aliases: vec![],
                    note: "".into(),
                    auto_inject: true,
                },
                "Chapter 1",
            )
            .unwrap();
        store
            .upsert_or_merge(
                "b1",
                &NewGlossaryTerm {
                    source: "顾燃".into(),
                    translation: "Gu Ran".into(),
                    category: "Character".into(),
                    gender: "Male".into(),
                    aliases: vec![],
                    note: "Protagonist".into(),
                    auto_inject: true,
                },
                "Chapter 2",
                0.95,
            )
            .unwrap();

        store
            .replace_all(
                "b1",
                &[NewGlossaryTerm {
                    source: "顾燃".into(),
                    translation: "Gu Ran".into(),
                    category: "Character".into(),
                    gender: "Male".into(),
                    aliases: vec!["Ran".into()],
                    note: "Refined protagonist".into(),
                    auto_inject: true,
                }],
            )
            .unwrap();

        let after = store.list("b1").unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].occurrences, 2);
        assert_eq!(after[0].first_chapter, "Chapter 1");
        assert_eq!(after[0].note, "Refined protagonist");
    }

    fn g2_term(cat: &str, src: &str, tr: &str, gender: &str) -> NewGlossaryTerm {
        NewGlossaryTerm {
            source: src.into(),
            translation: tr.into(),
            category: cat.into(),
            gender: gender.into(),
            aliases: vec![],
            note: String::new(),
            auto_inject: true,
        }
    }

    fn g2_set(store: &GlossaryStore, key: &str, value: serde_json::Value) {
        let mut m = serde_json::Map::new();
        m.insert(key.into(), value);
        store.settings().patch(&m).unwrap();
    }

    #[test]
    fn export_follows_glossary_format_settings_and_reads_back() {
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        store.add("b1", &g2_term("character", "린", "Lin", "Female")).unwrap();
        store.add("b1", &g2_term("term", "검", "Sword", "")).unwrap();
        let dir = tempfile::tempdir().unwrap();

        // PySide6's defaults: the token-efficient file, no JSON
        store.export_book_files("b1", dir.path()).unwrap();
        let text = std::fs::read_to_string(dir.path().join("glossary.csv")).unwrap();
        assert!(text.contains("=== CHARACTERS ===\n* 린 = Lin [Female]\n"), "{text}");
        assert!(!dir.path().join("glossary.json").exists());

        // ... which the import reads back with its entry types
        let other = GlossaryStore::new(Db::open_in_memory().unwrap());
        assert_eq!(other.import_file("b2", &dir.path().join("glossary.csv")).unwrap(), 2);
        let back = other.list("b2").unwrap();
        assert!(back.iter().any(|t| t.source == "린" && t.category == "character" && t.gender == "Female"));
        assert!(back.iter().any(|t| t.source == "검" && t.category == "term"));

        g2_set(&store, "glossary_use_legacy_csv", serde_json::json!(true));
        g2_set(&store, "glossary_output_legacy_json", serde_json::json!(true));
        store.export_book_files("b1", dir.path()).unwrap();
        let text = std::fs::read_to_string(dir.path().join("glossary.csv")).unwrap();
        assert!(text.starts_with("type,raw_name,translated_name,gender\n"), "{text}");
        assert!(dir.path().join("glossary.json").is_file());
    }

    #[test]
    fn partial_ratio_settings_drive_the_merge() {
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        store.add("b1", &g2_term("character", "Lin", "Lin", "")).unwrap();
        // default weight 0.45: the substring score never reaches the 0.90 threshold
        let out = store
            .upsert_or_merge("b1", &g2_term("character", "Linfeng", "Linfeng", ""), "c1", 0.90)
            .unwrap();
        assert!(matches!(out, UpsertOutcome::Added(_)));

        g2_set(&store, "glossary_partial_ratio_weight", serde_json::json!(1.0));
        let out = store
            .upsert_or_merge("b1", &g2_term("character", "Linmei", "Linmei", ""), "c1", 0.90)
            .unwrap();
        assert!(matches!(out, UpsertOutcome::Merged(_)));

        // gender-only: a term is not a gendered type, so the substring matcher stays off
        g2_set(&store, "glossary_partial_ratio_gender_only", serde_json::json!(true));
        let out = store
            .upsert_or_merge("b1", &g2_term("term", "Linhua", "Linhua", ""), "c1", 0.90)
            .unwrap();
        assert!(matches!(out, UpsertOutcome::Added(_)));
    }
}
