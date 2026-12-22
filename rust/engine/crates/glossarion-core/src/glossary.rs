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
    /// The values of the custom columns (`custom_glossary_fields`) other than description (`note`),
    /// by column name.
    #[serde(default)]
    pub extra: BTreeMap<String, String>,
}

fn default_one() -> i64 {
    1
}

/// A custom column map as stored (`extra_json`): blank values left out.
fn extra_to_json(extra: &BTreeMap<String, String>) -> String {
    let kept: BTreeMap<&str, &str> = extra
        .iter()
        .map(|(k, v)| (k.trim(), v.trim()))
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .collect();
    serde_json::to_string(&kept).unwrap_or_else(|_| "{}".into())
}

fn extra_from_json(raw: &str) -> BTreeMap<String, String> {
    serde_json::from_str(raw).unwrap_or_default()
}

/// The custom column values of an existing entry with the new entry's values filled in where the
/// existing one has none (a merge keeps what is there, as for gender and description).
fn merged_extra(existing: &BTreeMap<String, String>, new: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut out = existing.clone();
    for (k, v) in new {
        if v.trim().is_empty() {
            continue;
        }
        let slot = out.entry(k.clone()).or_default();
        if slot.trim().is_empty() {
            *slot = v.trim().to_string();
        }
    }
    out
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
    /// The values of the custom columns other than description, by column name.
    #[serde(default)]
    pub extra: BTreeMap<String, String>,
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

/// Push one parsed entry; false when it is not a usable entry (counted in `skipped`).
fn validate_and_push(
    out: &mut Vec<NewGlossaryTerm>,
    skipped: &mut usize,
    source: &str,
    translation: &str,
    category: &str,
    gender: &str,
    note: &str,
    aliases: Vec<String>,
) -> bool {
    let src = source.trim().trim_matches('"').trim();
    let tr = translation.trim().trim_matches('"').trim();
    if src.is_empty() || tr.is_empty() {
        *skipped += 1;
        return false;
    }
    // Reject 1-char Latin noise (keep single-char CJK if non-ASCII)
    if src.chars().count() < 2 && src.is_ascii() {
        *skipped += 1;
        return false;
    }
    // Skip header rows echoed by the LLM
    let src_lc = src.to_ascii_lowercase();
    if matches!(
        src_lc.as_str(),
        "source" | "raw_name" | "original" | "term" | "type" | "raw"
    ) {
        *skipped += 1;
        return false;
    }
    // Skip identical non-Latin entries (untranslated echo)
    if src == tr && src.chars().any(is_cjk_char) {
        *skipped += 1;
        return false;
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
        extra: Default::default(),
    });
    true
}

fn is_description_field(field: &str) -> bool {
    field.trim().eq_ignore_ascii_case("description")
}

/// One row of cells: `rest` holds the cells after the gender column, one per custom column
/// (`fields`); the description column is the entry's note, the others its custom column values.
#[allow(clippy::too_many_arguments)]
fn push_row(
    out: &mut Vec<NewGlossaryTerm>,
    skipped: &mut usize,
    source: &str,
    translation: &str,
    category: &str,
    gender: &str,
    rest: &[&str],
    fields: &[String],
) {
    let mut note = "";
    let mut extra = BTreeMap::new();
    for (i, field) in fields.iter().enumerate() {
        let value = rest.get(i).copied().unwrap_or("").trim().trim_matches('"').trim();
        if is_description_field(field) {
            note = value;
        } else if !value.is_empty() {
            extra.insert(field.clone(), value.to_string());
        }
    }
    if validate_and_push(out, skipped, source, translation, category, gender, note, vec![]) {
        if let Some(last) = out.last_mut() {
            last.extra = extra;
        }
    }
}

/// A token-efficient line's trailing `(power: x, rank: y)` of custom column values: the text before it
/// and the values, when every part names one of `fields`.
fn split_custom_parenthetical(text: &str, fields: &[String]) -> (String, BTreeMap<String, String>) {
    let trimmed = text.trim_end();
    let none = (text.to_string(), BTreeMap::new());
    if !trimmed.ends_with(')') || fields.iter().all(|f| is_description_field(f)) {
        return none;
    }
    let Some(open) = trimmed.rfind(" (") else {
        return none;
    };
    let inner = &trimmed[open + 2..trimmed.len() - 1];
    let mut extra = BTreeMap::new();
    for part in inner.split(", ") {
        let Some((key, value)) = part.split_once(": ") else {
            return none;
        };
        let Some(field) = fields
            .iter()
            .find(|f| !is_description_field(f) && f.trim().eq_ignore_ascii_case(key.trim()))
        else {
            return none;
        };
        extra.insert(field.clone(), value.trim().to_string());
    }
    (trimmed[..open].to_string(), extra)
}

fn json_field_value(obj: &serde_json::Map<String, serde_json::Value>, field: &str) -> String {
    let value = obj.get(field).or_else(|| {
        obj.iter()
            .find(|(k, _)| k.trim().eq_ignore_ascii_case(field.trim()))
            .map(|(_, v)| v)
    });
    match value {
        Some(serde_json::Value::String(s)) => s.trim().to_string(),
        Some(serde_json::Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn extract_json_term(
    item: &serde_json::Value,
    out: &mut Vec<NewGlossaryTerm>,
    skipped: &mut usize,
    fields: &[String],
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
    let note = match (note, fields.iter().find(|f| is_description_field(f))) {
        ("", Some(desc)) => json_field_value(obj, desc),
        (n, _) => n.to_string(),
    };
    if validate_and_push(
        out,
        skipped,
        source,
        translation,
        category,
        gender,
        &note,
        aliases,
    ) {
        let extra: BTreeMap<String, String> = fields
            .iter()
            .filter(|f| !is_description_field(f))
            .map(|f| (f.clone(), json_field_value(obj, f)))
            .filter(|(_, v)| !v.is_empty())
            .collect();
        if let Some(last) = out.last_mut() {
            last.extra = extra;
        }
    }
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
/// The cells after gender are read as PySide6's default custom columns (description).
pub fn parse_extraction_response(raw: &str) -> ParsedGlossaryResponse {
    parse_extraction_response_for(raw, &["description".to_string()])
}

/// [`parse_extraction_response`] for a request that asked for the custom columns `fields`
/// (`custom_glossary_fields`, in the prompt's order): the cells after gender are those columns in
/// order, description the entry's note and the others its custom column values.
pub fn parse_extraction_response_for(raw: &str, fields: &[String]) -> ParsedGlossaryResponse {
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
                extract_json_term(item, &mut result.terms, &mut result.skipped, fields);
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
                        extract_json_term(item, &mut result.terms, &mut result.skipped, fields);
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
                extract_json_term(&val, &mut result.terms, &mut result.skipped, fields);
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
                            extract_json_term(item, &mut recovered, &mut rec_skipped, fields);
                        }
                        found_wrapped = true;
                        break;
                    }
                }
                if !found_wrapped {
                    extract_json_term(&val, &mut recovered, &mut rec_skipped, fields);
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
                push_row(
                    &mut result.terms,
                    &mut result.skipped,
                    parts[1],
                    parts[2],
                    parts[0],
                    parts.get(3).copied().unwrap_or(""),
                    parts.get(4..).unwrap_or(&[]),
                    fields,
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
            let (rhs, extra) = split_custom_parenthetical(rhs, fields);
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
            if validate_and_push(
                &mut result.terms,
                &mut result.skipped,
                lhs,
                &tr,
                &current_category,
                &gender,
                &note,
                vec![],
            ) {
                if let Some(last) = result.terms.last_mut() {
                    last.extra = extra;
                }
            }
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
            let rest: Vec<&str> = rec.iter().skip(4).collect();
            if c0_is_cat {
                push_row(
                    &mut csv_terms,
                    &mut csv_skipped,
                    c1,
                    c2,
                    c0,
                    rec.get(3).unwrap_or(""),
                    &rest,
                    fields,
                );
            } else {
                push_row(
                    &mut csv_terms,
                    &mut csv_skipped,
                    c0,
                    c1,
                    c2,
                    rec.get(3).unwrap_or(""),
                    &rest,
                    fields,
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
    /// The app's logs folder ("Log Match Differences" writes under it).
    logs_dir: Option<std::path::PathBuf>,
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

const NO_ALIASES: &[String] = &[];

/// "Enable Automatic Backups Before Modifications" (`glossary_auto_backup`, default on): before an
/// editor operation changes the book's glossary, write its entries to
/// `Backups/glossary_<operation>_<YYYYMMDD_HHMMSS>.json` next to the book's `glossary.csv`, keeping
/// the newest `glossary_max_backups` automatic ones (`glossary_files::create_glossary_backup`).
/// Returns the backup written, if any.
pub fn auto_backup_glossary_file(
    store: &GlossaryStore,
    book_id: &str,
    output_folder: &Path,
    operation: &str,
) -> Option<std::path::PathBuf> {
    let terms = store.list(book_id).ok()?;
    let data = crate::glossary_files::entries_data(&terms);
    match crate::glossary_files::create_glossary_backup(
        &store.settings(),
        &output_folder.join("glossary.csv"),
        &data,
        operation,
    ) {
        Ok(crate::glossary_files::BackupOutcome::Written(path, _)) => Some(path),
        _ => None,
    }
}

/// The glossary extension file's entries (CSV / JSON, or a TXT / MD list), cached by path and
/// modification time so each request does not re-read it.
pub fn load_extension_terms(path: &Path) -> Vec<GlossaryTerm> {
    type Cache = std::sync::Mutex<HashMap<std::path::PathBuf, (std::time::SystemTime, Vec<GlossaryTerm>)>>;
    static CACHE: std::sync::OnceLock<Cache> = std::sync::OnceLock::new();
    let Ok(meta) = std::fs::metadata(path) else {
        return Vec::new();
    };
    let stamp = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
    let cache = CACHE.get_or_init(Default::default);
    if let Some((s, terms)) = cache.lock().unwrap().get(path) {
        if *s == stamp {
            return terms.clone();
        }
    }
    let terms = read_extension_terms(path);
    cache
        .lock()
        .unwrap()
        .insert(path.to_path_buf(), (stamp, terms.clone()));
    terms
}

/// [`load_extension_terms`] without the cache: for a file rewritten within one timestamp tick
/// (the unified glossary), where a cached copy could be stale.
pub fn read_extension_terms(path: &Path) -> Vec<GlossaryTerm> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let parsed: Vec<NewGlossaryTerm> = match ext.as_str() {
        "csv" | "json" => parse_glossary_file_items(path)
            .map(|v| v.into_iter().map(|(t, _)| t).collect())
            .unwrap_or_default(),
        _ => std::fs::read_to_string(path)
            .map(|s| parse_extraction_response(&s).terms)
            .unwrap_or_default(),
    };
    let terms: Vec<GlossaryTerm> = parsed
        .into_iter()
        .filter(|t| !t.source.trim().is_empty() && !t.translation.trim().is_empty())
        .map(|t| GlossaryTerm {
            id: -1,
            book_id: "glossary_extension".into(),
            source: t.source.trim().to_string(),
            translation: t.translation.trim().to_string(),
            category: t.category,
            gender: t.gender,
            aliases: t.aliases,
            note: t.note,
            auto_inject: t.auto_inject,
            occurrences: 1,
            first_chapter: String::new(),
            extra: t.extra,
        })
        .collect();
    terms
}

/// One chapter's text, prepared once for matching many glossary entries.
struct Haystack {
    text: String,
    lower: String,
    despaced: String,
    cjk_counts: HashMap<char, usize>,
}

impl Haystack {
    fn new(plain: &str) -> Self {
        let mut cjk_counts = HashMap::new();
        for c in plain.chars() {
            if is_cjk_char(c) {
                *cjk_counts.entry(c).or_insert(0) += 1;
            }
        }
        Self {
            text: plain.to_string(),
            lower: plain.to_lowercase(),
            despaced: despaced(plain),
            cjk_counts,
        }
    }
}

/// The whole-term tiers: 5 exact, 4 casefolded, 3 without spaces (CJK), 2 without a name
/// honorific.
fn whole_term_tier(h: &Haystack, src: &str) -> Option<u8> {
    let src = src.trim();
    if src.is_empty() {
        return None;
    }
    let src_lc = src.to_lowercase();
    if is_ascii_word_term(src) {
        if contains_ascii_word(&h.text, src) {
            return Some(5);
        }
        return contains_ascii_word(&h.lower, &src_lc).then_some(4);
    }
    if h.text.contains(src) {
        return Some(5);
    }
    if h.lower.contains(&src_lc) {
        return Some(4);
    }
    let src_desp = despaced(src);
    if src_desp.chars().count() >= 2 && h.despaced.contains(&src_desp) {
        return Some(3);
    }
    let stripped = strip_honorifics(src);
    let stripped_desp = despaced(&stripped);
    if stripped != src && stripped_desp.chars().count() >= 2 && h.despaced.contains(&stripped_desp)
    {
        return Some(2);
    }
    None
}

fn part_present(h: &Haystack, part: &str) -> bool {
    let lc = part.to_lowercase();
    if is_ascii_word_term(part) {
        contains_ascii_word(&h.lower, &lc)
    } else {
        h.text.contains(part) || h.lower.contains(&lc)
    }
}

/// Precise Term Matching for one term: the tier it is present at, or None. `translated` is the
/// entry's translation (None when `term` is itself the translation: then only the whole term
/// counts). Entries in the whole-term scope must appear whole, except that one part of a
/// gender-enabled entry's name may stand for it when it is a name (`NameIndex`). Out of scope, any
/// part of two or more characters counts, and a single CJK character of a gender-enabled entry
/// when it occurs at most three times in the chapter.
#[allow(clippy::too_many_arguments)]
fn tiered_match(
    h: &Haystack,
    term: &str,
    aliases: &[String],
    is_gender: bool,
    entry_type: &str,
    translated: Option<&str>,
    scope: &crate::glossary_rules::StrictScope,
    index: &crate::glossary_rules::NameIndex,
    address_terms: &[&str],
) -> Option<u8> {
    let term = term.trim();
    if term.is_empty() {
        return None;
    }
    if let Some(t) = whole_term_tier(h, term) {
        return Some(t);
    }
    // An alias is a whole alternative name of the entry.
    if aliases
        .iter()
        .any(|a| !a.trim().is_empty() && whole_term_tier(h, a).is_some())
    {
        return Some(1);
    }
    let folded = term.to_lowercase();
    let parts = crate::glossary_rules::name_parts(&folded);
    if parts.len() < 2 {
        return None;
    }
    if !scope.covers(entry_type, is_gender) {
        for part in parts {
            let n = part.chars().count();
            if n >= 2 {
                if part_present(h, part) {
                    return Some(1);
                }
            } else if is_gender {
                if let Some(c) = part.chars().next() {
                    let hits = h.cjk_counts.get(&c).copied().unwrap_or(0);
                    if is_cjk_char(c) && (1..=3).contains(&hits) {
                        return Some(0);
                    }
                }
            }
        }
        return None;
    }
    if is_gender && translated.is_some() {
        for part in parts {
            if part.chars().count() >= 2
                && part_present(h, part)
                && index.is_name_part(part, address_terms)
            {
                return Some(1);
            }
        }
    }
    None
}

/// Up to 40 characters either side of the term's first occurrence ("Log Match Differences").
fn shadow_context(plain: &str, term: &str) -> String {
    let Some(pos) = plain.find(term) else {
        return String::new();
    };
    let before: String = plain[..pos]
        .chars()
        .rev()
        .take(40)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let after: String = plain[pos..].chars().take(term.chars().count() + 40).collect();
    format!("{before}{after}").split_whitespace().collect::<Vec<_>>().join(" ")
}

impl GlossaryStore {
    pub fn new(db: Db) -> Self {
        Self { db, logs_dir: None }
    }

    pub fn with_logs_dir(mut self, logs_dir: std::path::PathBuf) -> Self {
        self.logs_dir = Some(logs_dir);
        self
    }

    /// The Settings store of the same database: the glossary settings (compression, duplicate
    /// detection, the glossary extension) apply wherever the glossary is used.
    pub fn settings(&self) -> crate::config::ConfigStore {
        crate::config::ConfigStore::new(self.db.clone())
    }

    /// A book's title for messages and the diff history (its id when the book is not in the library).
    pub fn book_title(&self, book_id: &str) -> String {
        self.db
            .get_book(book_id)
            .ok()
            .flatten()
            .map(|b| b.title)
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(|| book_id.to_string())
    }

    /// Every book that has glossary entries (the unified glossary's inputs).
    pub fn book_ids(&self) -> Result<Vec<String>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                "SELECT DISTINCT book_id FROM glossary_terms WHERE instr(book_id, '::') = 0 ORDER BY book_id",
            )?;
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<String>>>()?;
            Ok(rows)
        })
    }

    pub fn list(&self, book_id: &str) -> Result<Vec<GlossaryTerm>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare(
                r#"
                SELECT id, book_id, source, translation, category, gender, aliases_json,
                       note, auto_inject, occurrences, first_chapter, extra_json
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
                    extra: extra_from_json(&r.get::<_, String>(11).unwrap_or_default()),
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
                    note, auto_inject, occurrences, first_chapter, updated_at, extra_json
                )
                VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1, ?9, ?10, ?11)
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
                    extra_to_json(&term.extra),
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
        let cfg = self.settings();
        let dedup = crate::glossary_rules::DedupSettings::from_config(&cfg);
        let dup_cfg = crate::glossary_rules::DuplicateConfig::from_config(&cfg, fuzzy_threshold);
        // "Disable honorifics filtering": names are compared with their honorifics.
        let clean = |s: &str| -> String {
            if dedup.disable_honorifics_filter {
                s.trim().to_string()
            } else {
                strip_honorifics(s)
            }
        };
        let clean_new = clean(src);
        let norm_new = despaced(&clean_new);

        let mut matched: Option<&GlossaryTerm> = None;
        for ex in &existing {
            if ex.source.trim().eq_ignore_ascii_case(src) {
                matched = Some(ex);
                break;
            }
            let norm_ex = despaced(&clean(&ex.source));
            if !norm_new.is_empty() && norm_new == norm_ex {
                matched = Some(ex);
                break;
            }
        }

        // Alias-aware name matching: a given name and the full name it is part of are kept as two
        // entries (not merged as near-duplicates); the shorter one takes the matching part of the
        // full name's translation.
        let mut term = term.clone();
        let mut alias_kept = false;
        if matched.is_none() && dedup.alias_aware && dedup.alias_allowed(&term.category) {
            let new_key = crate::glossary_rules::alias_raw_key(&clean_new);
            for ex in &existing {
                if !dedup.alias_allowed(&ex.category) {
                    continue;
                }
                let ex_key = crate::glossary_rules::alias_raw_key(&clean(&ex.source));
                let Some((new_is_short, pos)) =
                    crate::glossary_rules::alias_relation(&new_key, &ex_key)
                else {
                    continue;
                };
                alias_kept = true;
                if new_is_short {
                    if let Some(t) = crate::glossary_rules::aligned_alias_translation(
                        &term.translation,
                        &ex.translation,
                        pos,
                    ) {
                        term.translation = t;
                    }
                } else if let Some(t) = crate::glossary_rules::aligned_alias_translation(
                    &ex.translation,
                    &term.translation,
                    pos,
                ) {
                    let mut patch = serde_json::Map::new();
                    patch.insert("translation".into(), serde_json::Value::String(t));
                    self.update(ex.id, &patch)?;
                }
                break;
            }
        }

        // Near-duplicates by "Duplicate Detection Algorithm" (`glossary_duplicate_algorithm`).
        if matched.is_none() && !alias_kept {
            let cmp_new = clean_new.trim();
            for ex in &existing {
                let cmp_ex = clean(&ex.source);
                if cmp_new.chars().count() >= 2
                    && cmp_ex.trim().chars().count() >= 2
                    && dup_cfg.similarity_for_types(cmp_new, cmp_ex.trim(), &term.category, &ex.category)
                        >= dup_cfg.threshold
                {
                    matched = Some(ex);
                    break;
                }
            }
        }
        let term = &term;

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
            let extra_json = extra_to_json(&merged_extra(&ex.extra, &term.extra));
            self.db.with_conn(|c| {
                c.execute(
                    r#"
                    UPDATE glossary_terms
                    SET occurrences = occurrences + 1,
                        gender = ?1,
                        note = ?2,
                        aliases_json = ?3,
                        updated_at = ?4,
                        extra_json = ?6
                    WHERE id = ?5
                    "#,
                    params![new_gender, new_note, aliases_json, now, ex.id, extra_json],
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
                        note, auto_inject, occurrences, first_chapter, updated_at, extra_json
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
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
                        extra_to_json(&t.extra),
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
            if let Some(obj) = patch.get("extra").and_then(|v| v.as_object()) {
                // The custom column values: the given map replaces the stored one.
                let extra: BTreeMap<String, String> = obj
                    .iter()
                    .filter_map(|(k, v)| match v {
                        serde_json::Value::Null => None,
                        serde_json::Value::String(s) => Some((k.clone(), s.clone())),
                        other => Some((k.clone(), other.to_string())),
                    })
                    .collect();
                c.execute(
                    "UPDATE glossary_terms SET extra_json = ?1, updated_at = ?2 WHERE id = ?3",
                    params![extra_to_json(&extra), now, id],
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
        self.deduplicate_fuzzy_logged(book_id, threshold).map(|(removed, _)| removed)
    }

    /// [`Self::deduplicate`] that also returns the `(kept, dropped)` raw names of each row it folded into an earlier
    /// one (the Description tracker gives the dropped row's description to the kept row; PySide6 `dedup_log`).
    pub fn deduplicate_logged(&self, book_id: &str) -> Result<(usize, Vec<(String, String)>)> {
        self.deduplicate_fuzzy_logged(book_id, 0.90)
    }

    /// [`Self::deduplicate_fuzzy`] with the `(kept, dropped)` raw names ([`Self::deduplicate_logged`]).
    pub fn deduplicate_fuzzy_logged(&self, book_id: &str, threshold: f64) -> Result<(usize, Vec<(String, String)>)> {
        let all = self.list(book_id)?;
        let mut folded: Vec<(String, String)> = Vec::new();
        let cfg = self.settings();
        let dedup = crate::glossary_rules::DedupSettings::from_config(&cfg);
        let dup_cfg = crate::glossary_rules::DuplicateConfig::from_config(&cfg, threshold);
        let mut kept: Vec<(String, String, GlossaryTerm)> = Vec::new();
        let mut to_delete = Vec::new();
        for t in all {
            let cleaned = if dedup.disable_honorifics_filter {
                t.source.trim().to_string()
            } else {
                strip_honorifics(&t.source)
            };
            let norm = despaced(&cleaned);
            if norm.is_empty() {
                to_delete.push(t.id);
                continue;
            }
            let alias_key = crate::glossary_rules::alias_raw_key(&cleaned);
            let dup = kept.iter().find(|(kn, kc, kt)| {
                if kn == &norm {
                    return true;
                }
                if dedup.alias_aware
                    && dedup.alias_allowed(&t.category)
                    && dedup.alias_allowed(&kt.category)
                    && crate::glossary_rules::alias_relation(
                        &alias_key,
                        &crate::glossary_rules::alias_raw_key(kc),
                    )
                    .is_some()
                {
                    return false;
                }
                cleaned.trim().chars().count() >= 2
                    && kc.trim().chars().count() >= 2
                    && dup_cfg.similarity_for_types(kc.trim(), cleaned.trim(), &kt.category, &t.category)
                        >= dup_cfg.threshold
            });
            if let Some((_, _, kt)) = dup {
                folded.push((kt.source.clone(), t.source.clone()));
                to_delete.push(t.id);
            } else {
                kept.push((norm, cleaned, t));
            }
        }
        Ok((self.delete_many(&to_delete)?, folded))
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
        let settings = crate::glossary_rules::CompressionSettings::from_config(&self.settings());
        let (matches, relaxed) = self.select_terms(&combined, source_html_or_text, &settings);
        Ok((matches, total, relaxed))
    }

    /// Which of `terms` are sent with this source text, by the compression settings
    /// ("Compress Glossary Prompt", "Precise Term Matching" and its whole-term scope, "Consider
    /// Translated Column", "Log Match Differences"), highest tier first.
    pub fn select_terms(
        &self,
        terms: &[GlossaryTerm],
        source_html_or_text: &str,
        settings: &crate::glossary_rules::CompressionSettings,
    ) -> (Vec<GlossaryMatchResult>, bool) {
        use crate::glossary_rules::{MatchEngine, NameIndex, StrictScope};
        let active: Vec<&GlossaryTerm> = terms
            .iter()
            .filter(|t| t.auto_inject && !t.source.trim().is_empty())
            .collect();
        if !settings.compress {
            // Compression off: the whole glossary is sent.
            let matches = active
                .into_iter()
                .map(|t| GlossaryMatchResult {
                    term: t.clone(),
                    tier: 5,
                })
                .collect();
            return (matches, false);
        }

        let plain = strip_html_to_text(source_html_or_text);
        let hay = Haystack::new(&plain);
        let mut index = NameIndex::default();
        if settings.scope != StrictScope::None {
            for t in &active {
                index.add(t.source.trim());
            }
        }
        let address: Vec<&str> = HONORIFIC_SUFFIXES.to_vec();

        let run = |scope: &StrictScope, shadow: bool| -> Vec<GlossaryMatchResult> {
            let mut out = Vec::new();
            let mut shadow_rows: Vec<serde_json::Value> = Vec::new();
            for t in &active {
                let is_gender = settings.types.is_gender_entry(&t.category, &t.gender);
                let decide = |term: &str, translated: Option<&str>| -> Option<u8> {
                    match settings.engine {
                        MatchEngine::New => tiered_match(
                            &hay,
                            term,
                            if translated.is_some() { t.aliases.as_slice() } else { NO_ALIASES },
                            is_gender,
                            &t.category,
                            translated,
                            scope,
                            &index,
                            &address,
                        ),
                        MatchEngine::Legacy | MatchEngine::Shadow => {
                            crate::glossary_rules::legacy_text_contains_term(&plain, term, is_gender)
                                .then_some(5)
                        }
                    }
                };
                let src = t.source.trim();
                let tr = t.translation.trim();
                let mut tier = decide(src, Some(tr));
                let hit = tier.is_some();
                if shadow && settings.engine == MatchEngine::Shadow {
                    let new_tier = tiered_match(
                        &hay, src, &t.aliases, is_gender, &t.category, Some(tr), scope, &index,
                        &address,
                    );
                    if new_tier.is_some() != hit {
                        shadow_rows.push(serde_json::json!({
                            "ts": Utc::now().timestamp(),
                            "entry_type": t.category,
                            "raw_name": src,
                            "translated_name": tr,
                            "is_character": is_gender,
                            "legacy": hit,
                            "new": new_tier.is_some(),
                            "new_tier": new_tier.map(|x| x as i64).unwrap_or(-1),
                            "context": shadow_context(&plain, src),
                        }));
                    }
                }
                if tier.is_none() && settings.consider_translated && !tr.is_empty() && tr != src {
                    tier = decide(tr, None);
                }
                if let Some(tier) = tier {
                    out.push(GlossaryMatchResult {
                        term: (*t).clone(),
                        tier,
                    });
                }
            }
            if !shadow_rows.is_empty() {
                let path = crate::glossary_rules::shadow_log_file(self.logs_dir.as_deref());
                if let Some(dir) = path.parent() {
                    let _ = std::fs::create_dir_all(dir);
                }
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                {
                    use std::io::Write;
                    for row in shadow_rows {
                        let _ = writeln!(f, "{row}");
                    }
                }
            }
            out
        };

        let mut matches = run(&settings.scope, true);

        // Zero-match relaxation (Precise Term Matching only): first a part of a multi-word entry
        // counts again, then any casefolded substring.
        let mut relaxed = false;
        if matches.is_empty() && settings.engine == MatchEngine::New {
            if settings.scope != StrictScope::None {
                matches = run(&StrictScope::None, false);
            }
            if matches.is_empty() {
                for t in &active {
                    if hay.lower.contains(&t.source.trim().to_lowercase()) {
                        matches.push(GlossaryMatchResult {
                            term: (*t).clone(),
                            tier: 0,
                        });
                    }
                }
            }
            relaxed = !matches.is_empty();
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

        (matches, relaxed)
    }

    /// The glossary extension's entries for this source text ("Add Additional Glossary" with
    /// "Additional Glossary Path"), empty when it is off or the file cannot be read.
    pub fn extension_matches(&self, book_id: &str, source_html: &str) -> Vec<GlossaryMatchResult> {
        let cfg = self.settings();
        if !cfg.get_bool_any(&["add_additional_glossary"], false) {
            return Vec::new();
        }
        let Some(path) = cfg
            .get_str("additional_glossary_path")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        else {
            return Vec::new();
        };
        let terms = load_extension_terms(Path::new(&path));
        if terms.is_empty() {
            return Vec::new();
        }
        let own: HashSet<String> = self
            .list(book_id)
            .unwrap_or_default()
            .iter()
            .map(|t| t.source.trim().to_lowercase())
            .collect();
        let terms: Vec<GlossaryTerm> = terms
            .into_iter()
            .filter(|t| !own.contains(&t.source.trim().to_lowercase()))
            .collect();
        let settings = crate::glossary_rules::CompressionSettings::from_config(&cfg);
        self.select_terms(&terms, source_html, &settings).0
    }

    /// The unified glossary's entries that match this text (`unified_glossary.prompt_terms`).
    pub fn unified_matches(&self, book_id: &str, source_html: &str) -> Vec<GlossaryMatchResult> {
        let cfg = self.settings();
        if !crate::unified_glossary::enabled(&cfg) {
            return Vec::new();
        }
        let mut sent: HashSet<String> = self
            .list(book_id)
            .unwrap_or_default()
            .iter()
            .map(|t| t.source.trim().to_lowercase())
            .collect();
        if cfg.get_bool_any(&["add_additional_glossary"], false) {
            if let Some(path) = cfg
                .get_str("additional_glossary_path")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
            {
                sent.extend(
                    load_extension_terms(Path::new(&path))
                        .iter()
                        .map(|t| t.source.trim().to_lowercase()),
                );
            }
        }
        let terms = crate::unified_glossary::prompt_terms(&cfg, self, book_id, &sent);
        if terms.is_empty() {
            return Vec::new();
        }
        let settings = crate::glossary_rules::CompressionSettings::from_config(&cfg);
        self.select_terms(&terms, source_html, &settings).0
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
        self.format_glossary_prompt_with_genders(
            book_id,
            source_html,
            exclude_applied_in_translated,
            max_chars_budget,
            include_global,
            None,
        )
    }

    /// [`Self::format_glossary_prompt`] with the Relations & Gender Tracker applied
    /// (glossary_compressor `_gender_variant_allowed` / `_emitted_gender`): a gendered entry is
    /// sent with the gender the tracker gives this chapter ("Ignore Rare Gender Flips" and "Bias"),
    /// and of an Auto name's male / female rows only the chapter's own one is sent.
    pub fn format_glossary_prompt_with_genders(
        &self,
        book_id: &str,
        source_html: &str,
        exclude_applied_in_translated: Option<&str>,
        max_chars_budget: usize,
        include_global: bool,
        genders: Option<&crate::gender_tracking::GenderContext>,
    ) -> Result<GlossaryInjection> {
        let (mut matched, total_in_glossary, relaxed) =
            self.match_terms_for_text(book_id, source_html, include_global)?;
        // "Add Additional Glossary": the glossary extension is sent alongside, filtered by the
        // same compression settings, without the raw names the book's glossary already has.
        let ext = self.extension_matches(book_id, source_html);
        matched.extend(ext);
        // "Enable Unified Glossary": the cross-novel glossary is sent after the book's glossary and
        // the extension, without the raw names those already carry.
        matched.extend(self.unified_matches(book_id, source_html));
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

        // The gender variants each raw name has among the matched rows (`_remember_available_gender`).
        let mut available: HashMap<String, Vec<String>> = HashMap::new();
        let gender_types = genders.map(|_| crate::glossary_output::custom_entry_types(&self.settings()));
        if genders.is_some() {
            for m in &matched {
                let g = crate::gender_tracking::normalize_gender(&m.term.gender);
                if crate::gender_tracking::is_unknown_gender(&g) {
                    continue;
                }
                let list = available
                    .entry(crate::gender_tracking::tracker_key(&m.term.source))
                    .or_default();
                if !list.contains(&g) {
                    list.push(g);
                }
            }
        }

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
            let mut gender_text = t.gender.trim().to_string();
            if let (Some(ctx), Some(types)) = (genders, gender_types.as_ref()) {
                let avail = available
                    .get(&crate::gender_tracking::tracker_key(&t.source))
                    .cloned()
                    .unwrap_or_default();
                if !ctx.variant_allowed(&t.source, &t.gender, &avail) {
                    continue;
                }
                let is_gender_entry =
                    crate::gender_tracking::type_has_gender(types, &t.category) || !gender_text.is_empty();
                let emitted = ctx.emitted_gender(&t.source, &t.gender, &avail);
                if is_gender_entry && ctx.excluded(&t.source) {
                    // "Exclude Gender Column": the row is sent without a gender
                    gender_text.clear();
                } else if is_gender_entry && crate::gender_tracking::BINARY_GENDERS.contains(&emitted.as_str()) {
                    gender_text = crate::gender_tracking::display_gender(&emitted);
                }
            }
            let gender_tag = if gender_text.is_empty() {
                String::new()
            } else {
                format!(" [{gender_text}]")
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
            extra: BTreeMap<String, String>,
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
                extra: ex.extra,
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
                        note, auto_inject, occurrences, first_chapter, updated_at, extra_json
                    )
                    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 1, ?9, ?10, ?11)
                    "#,
                )?;
                let mut update_stmt = tx.prepare(
                    r#"
                    UPDATE glossary_terms
                    SET occurrences = occurrences + 1,
                        gender = ?1,
                        note = ?2,
                        aliases_json = ?3,
                        updated_at = ?4,
                        extra_json = ?6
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
                        ex.extra = merged_extra(&ex.extra, &term.extra);
                        let aliases_json = serde_json::to_string(&ex.aliases)?;
                        update_stmt.execute(params![
                            ex.gender,
                            ex.note,
                            aliases_json,
                            now,
                            ex.id,
                            extra_to_json(&ex.extra),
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
                            extra_to_json(&term.extra),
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
                            extra: term.extra.clone(),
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
                        extra: t.extra,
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
        let types = crate::glossary_output::custom_entry_types(&self.settings());
        let items = parse_glossary_file_items_typed(path, &types)?;
        let (added, merged) = self.bulk_upsert_terms_detailed(book_id, &items)?;
        Ok(added + merged)
    }
}

/// Read a CSV or JSON glossary file (headers, custom categories, headerless rows) into entries,
/// with PySide6's default entry types for a token-efficient file.
pub fn parse_glossary_file_items(path: &Path) -> Result<Vec<(NewGlossaryTerm, String)>> {
    parse_glossary_file_items_typed(path, &crate::glossary_output::entry_types_from_value(None))
}

/// [`parse_glossary_file_items`] with the entry types a token-efficient file's sections map to.
pub fn parse_glossary_file_items_typed(
    path: &Path,
    types: &[crate::glossary_output::EntryTypeConfig],
) -> Result<Vec<(NewGlossaryTerm, String)>> {
    {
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
                            extra: json_entry_extra(item),
                        },
                        String::new(),
                    ));
                }
            }
        } else if let Some(terms) = std::fs::read_to_string(path)
            .ok()
            .and_then(|text| parse_token_efficient_file(&text, types))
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
                return Ok(items);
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
                    let extra: BTreeMap<String, String> = map
                        .extra_cols
                        .iter()
                        .filter_map(|(i, name)| {
                            let v = rec.get(*i).unwrap_or("").trim();
                            (!v.is_empty()).then(|| (name.clone(), v.to_string()))
                        })
                        .collect();
                    items.push((
                        NewGlossaryTerm {
                            source: src.to_string(),
                            translation: tr.to_string(),
                            category: cat.to_string(),
                            gender: gender.to_string(),
                            aliases,
                            note: note.to_string(),
                            auto_inject: true,
                            extra,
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
                            extra: Default::default(),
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
        Ok(items)
    }
}

/// The entries of a token-efficient glossary file (`=== SECTION ===` headers with `* raw = translated`
/// lines), each section read back as its entry type; None when the text is not one.
fn parse_token_efficient_file(
    text: &str,
    types: &[crate::glossary_output::EntryTypeConfig],
) -> Option<Vec<NewGlossaryTerm>> {
    let text = text.trim_start_matches('\u{FEFF}');
    let has_section = text.lines().any(|l| {
        let t = l.trim();
        t.starts_with("===") && t.ends_with("===") && t.len() > 6
    });
    let has_bullet = text.lines().any(|l| l.trim_start().starts_with("* "));
    if !has_section || !has_bullet {
        return None;
    }
    // "Glossary Columns: raw_name, translated_name, gender, description, power": the custom columns
    // after gender, the ones in brackets on each line.
    let mut fields: Vec<String> = vec!["description".into()];
    if let Some(line) = text
        .lines()
        .map(str::trim)
        .find(|l| l.to_ascii_lowercase().starts_with("glossary columns:"))
    {
        fields = line["glossary columns:".len()..]
            .split(',')
            .map(|c| c.trim().to_string())
            .filter(|c| {
                !c.is_empty()
                    && !matches!(c.to_ascii_lowercase().as_str(), "raw_name" | "translated_name" | "gender")
            })
            .collect();
    }
    let parsed = parse_extraction_response_for(text, &fields);
    if parsed.terms.is_empty() {
        return None;
    }
    Some(
        parsed
            .terms
            .into_iter()
            .map(|mut t| {
                t.category = crate::glossary_output::type_for_section(&t.category, types);
                t
            })
            .collect(),
    )
}

/// The custom column values of a JSON glossary entry: its other text fields (and a Glossarion Rust
/// `extra` object).
fn json_entry_extra(item: &serde_json::Value) -> BTreeMap<String, String> {
    const KNOWN: [&str; 20] = [
        "raw_name", "source", "original", "translated_name", "translation", "target", "type",
        "category", "gender", "context_note", "description", "note", "aliases", "auto_inject", "id",
        "book_id", "occurrences", "first_chapter", "count", "extra",
    ];
    let mut out = BTreeMap::new();
    let Some(obj) = item.as_object() else {
        return out;
    };
    if let Some(extra) = obj.get("extra").and_then(|v| v.as_object()) {
        for (k, v) in extra {
            if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    for (k, v) in obj {
        if KNOWN.iter().any(|n| k.trim().eq_ignore_ascii_case(n)) {
            continue;
        }
        if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            out.insert(k.clone(), s.to_string());
        }
    }
    out
}

struct CsvHeaderMap {
    category_col: Option<usize>,
    source_col: Option<usize>,
    translation_col: Option<usize>,
    gender_col: Option<usize>,
    note_col: Option<usize>,
    aliases_col: Option<usize>,
    /// The other named columns: custom columns (`custom_glossary_fields`).
    extra_cols: Vec<(usize, String)>,
}

fn detect_csv_header_map(rec: &csv::StringRecord) -> Option<CsvHeaderMap> {
    let mut map = CsvHeaderMap {
        category_col: None,
        source_col: None,
        translation_col: None,
        gender_col: None,
        note_col: None,
        aliases_col: None,
        extra_cols: Vec::new(),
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
            "" => {}
            _ => map
                .extra_cols
                .push((idx, raw.trim().trim_start_matches('\u{FEFF}').to_string())),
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
                    extra: Default::default(),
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
                    extra: Default::default(),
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
    fn custom_columns_are_read_from_every_response_format() {
        let fields = vec!["power".to_string(), "description".to_string(), "rank".to_string()];
        let csv = "character,林风,Lin Feng,Male,Fire,Hero of the sect,S\n";
        let parsed = parse_extraction_response_for(csv, &fields);
        assert_eq!(parsed.terms.len(), 1);
        let t = &parsed.terms[0];
        assert_eq!(t.note, "Hero of the sect");
        assert_eq!(t.extra.get("power").map(String::as_str), Some("Fire"));
        assert_eq!(t.extra.get("rank").map(String::as_str), Some("S"));

        let us = "character\u{1F}林风\u{1F}Lin Feng\u{1F}Male\u{1F}Fire\u{1F}\u{1F}S";
        let t = &parse_extraction_response_for(us, &fields).terms[0];
        assert_eq!(t.note, "");
        assert_eq!(t.extra.len(), 2);

        let json = r#"[{"type":"character","raw_name":"林风","translated_name":"Lin Feng","Power":"Fire","description":"Hero"}]"#;
        let t = &parse_extraction_response_for(json, &fields).terms[0];
        assert_eq!(t.note, "Hero");
        assert_eq!(t.extra.get("power").map(String::as_str), Some("Fire"));

        let bullets = "=== CHARACTERS ===\n* 林风 = Lin Feng [Male]: Hero (power: Fire, rank: S)\n* 叶尘 = Ye Chen (power: Ice)";
        let terms = parse_extraction_response_for(bullets, &fields).terms;
        assert_eq!(terms[0].translation, "Lin Feng");
        assert_eq!(terms[0].gender, "Male");
        assert_eq!(terms[0].note, "Hero");
        assert_eq!(terms[0].extra.get("rank").map(String::as_str), Some("S"));
        assert_eq!(terms[1].translation, "Ye Chen");
        assert_eq!(terms[1].extra.get("power").map(String::as_str), Some("Ice"));

        // The default reading is PySide6's default columns: the fifth cell is the description.
        let t = &parse_extraction_response("character,林风,Lin Feng,Male,Hero").terms[0];
        assert_eq!(t.note, "Hero");
        assert!(t.extra.is_empty());
    }

    #[test]
    fn custom_column_values_are_stored_merged_and_edited() {
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        let mut term = NewGlossaryTerm {
            source: "林风".into(),
            translation: "Lin Feng".into(),
            category: "character".into(),
            gender: String::new(),
            aliases: vec![],
            note: String::new(),
            auto_inject: true,
            extra: BTreeMap::from([("power".to_string(), "Fire".to_string())]),
        };
        let id = store.add("b", &term).unwrap();
        assert_eq!(store.list("b").unwrap()[0].extra.get("power").map(String::as_str), Some("Fire"));

        // A merge keeps the stored value and fills the missing ones.
        term.extra = BTreeMap::from([
            ("power".to_string(), "Ice".to_string()),
            ("rank".to_string(), "S".to_string()),
        ]);
        store.upsert_or_merge("b", &term, "", 0.9).unwrap();
        let extra = store.list("b").unwrap()[0].extra.clone();
        assert_eq!(extra.get("power").map(String::as_str), Some("Fire"));
        assert_eq!(extra.get("rank").map(String::as_str), Some("S"));

        // The editor saves the whole map; blank values are dropped.
        let patch = serde_json::json!({"extra": {"power": "Wind", "rank": ""}});
        store.update(id, patch.as_object().unwrap()).unwrap();
        let extra = store.list("b").unwrap()[0].extra.clone();
        assert_eq!(extra, BTreeMap::from([("power".to_string(), "Wind".to_string())]));

        // replace_all and the CSV import keep them too.
        let csv_path = std::env::temp_dir().join(format!("glossarion_custom_cols_{}.csv", std::process::id()));
        std::fs::write(&csv_path, "type,raw_name,translated_name,gender,description,power\ncharacter,叶尘,Ye Chen,Male,Lead,Ice\n").unwrap();
        let items = parse_glossary_file_items(&csv_path).unwrap();
        let _ = std::fs::remove_file(&csv_path);
        assert_eq!(items[0].0.note, "Lead");
        assert_eq!(items[0].0.extra.get("power").map(String::as_str), Some("Ice"));
        store.replace_all("b", &[items[0].0.clone()]).unwrap();
        assert_eq!(store.list("b").unwrap()[0].extra.get("power").map(String::as_str), Some("Ice"));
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
                    extra: Default::default(),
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
                    extra: Default::default(),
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
                    extra: Default::default(),
                }],
            )
            .unwrap();

        let after = store.list("b1").unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].occurrences, 2);
        assert_eq!(after[0].first_chapter, "Chapter 1");
        assert_eq!(after[0].note, "Refined protagonist");
    }

    fn set(store: &GlossaryStore, pairs: &[(&str, serde_json::Value)]) {
        let mut m = serde_json::Map::new();
        for (k, v) in pairs {
            m.insert((*k).to_string(), v.clone());
        }
        store.settings().patch(&m).unwrap();
    }

    fn term(source: &str, translation: &str, category: &str) -> NewGlossaryTerm {
        NewGlossaryTerm {
            source: source.into(),
            translation: translation.into(),
            category: category.into(),
            gender: String::new(),
            aliases: vec![],
            note: String::new(),
            auto_inject: true,
            extra: Default::default(),
        }
    }

    fn matched_sources(store: &GlossaryStore, text: &str) -> Vec<String> {
        let (m, _, _) = store.match_terms_for_text("b1", text, false).unwrap();
        let mut v: Vec<String> = m.into_iter().map(|r| r.term.source).collect();
        v.sort();
        v
    }

    #[test]
    fn compress_glossary_prompt_off_sends_every_entry() {
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        store.add("b1", &term("성좌", "Constellation", "term")).unwrap();
        store.add("b1", &term("마왕", "Demon King", "term")).unwrap();
        assert_eq!(matched_sources(&store, "성좌가 빛났다"), vec!["성좌"]);
        set(&store, &[("compress_glossary_prompt", serde_json::json!(false))]);
        assert_eq!(matched_sources(&store, "성좌가 빛났다").len(), 2);
    }

    #[test]
    fn precise_matching_off_uses_the_legacy_substring_matcher() {
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        // A multi-word term: Precise Term Matching (scope "all") wants it whole; the legacy
        // matcher keeps it on one word.
        store.add("b1", &term("모노크롬 넥서스", "Monochrome Nexus", "term")).unwrap();
        store.add("b1", &term("넥서스 파일럿", "Nexus Pilot", "term")).unwrap();
        store.add("b1", &term("성좌", "Constellation", "term")).unwrap();
        let text = "넥서스가 움직였다. 성좌가 빛났다.";
        assert_eq!(matched_sources(&store, text), vec!["성좌"]);
        set(&store, &[("compress_glossary_precise_matching", serde_json::json!(false))]);
        assert_eq!(matched_sources(&store, text).len(), 3);
    }

    #[test]
    fn strict_matching_scope_decides_which_entries_must_be_whole() {
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        store.add("b1", &term("모노크롬 넥서스", "Monochrome Nexus", "term")).unwrap();
        store.add("b1", &term("성좌", "Constellation", "term")).unwrap();
        let text = "넥서스가 움직였다. 성좌가 빛났다.";
        set(&store, &[("compress_glossary_strict_matching_mode", serde_json::json!("none"))]);
        assert_eq!(matched_sources(&store, text).len(), 2);
        set(&store, &[("compress_glossary_strict_matching_mode", serde_json::json!("gender"))]);
        assert_eq!(matched_sources(&store, text).len(), 2);
        set(
            &store,
            &[
                ("compress_glossary_strict_matching_mode", serde_json::json!("custom")),
                ("compress_glossary_strict_matching_custom_types", serde_json::json!(["terms"])),
            ],
        );
        assert_eq!(matched_sources(&store, text), vec!["성좌"]);
    }

    #[test]
    fn consider_translated_column_matches_the_translation_too() {
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        store.add("b1", &term("성좌", "Constellation", "term")).unwrap();
        store.add("b1", &term("마왕", "Demon King", "term")).unwrap();
        let text = "The Constellation shone. 마왕이 웃었다.";
        assert_eq!(matched_sources(&store, text), vec!["마왕"]);
        set(&store, &[("compress_glossary_consider_translated_column", serde_json::json!(true))]);
        assert_eq!(matched_sources(&store, text), vec!["마왕", "성좌"]);
    }

    #[test]
    fn shadow_log_records_disagreements_and_legacy_decides() {
        let tmp = tempfile::tempdir().unwrap();
        let store = GlossaryStore::new(Db::open_in_memory().unwrap())
            .with_logs_dir(tmp.path().to_path_buf());
        store.add("b1", &term("모노크롬 넥서스", "Monochrome Nexus", "term")).unwrap();
        set(
            &store,
            &[
                ("compress_glossary_precise_matching", serde_json::json!(false)),
                ("compress_glossary_shadow_log", serde_json::json!(true)),
            ],
        );
        assert_eq!(matched_sources(&store, "넥서스가 움직였다").len(), 1);
        let dir = tmp.path().join("glossary_match_shadow");
        let files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().collect();
        assert_eq!(files.len(), 1);
        let log = std::fs::read_to_string(files[0].path()).unwrap();
        assert!(log.contains("\"legacy\":true"));
        assert!(log.contains("\"new\":false"));
    }

    #[test]
    fn glossary_extension_is_sent_alongside_without_book_duplicates() {
        let tmp = tempfile::tempdir().unwrap();
        let ext = tmp.path().join("extension.csv");
        std::fs::write(
            &ext,
            "type,raw_name,translated_name\nterm,성좌,Star Lord\nterm,마왕,Demon King\n",
        )
        .unwrap();
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        store.add("b1", &term("성좌", "Constellation", "term")).unwrap();
        let text = "<p>성좌와 마왕</p>";
        let inj = store.format_glossary_prompt("b1", text, None, 8000, false).unwrap();
        assert!(!inj.prompt_block.contains("Demon King"));
        set(
            &store,
            &[
                ("add_additional_glossary", serde_json::json!(true)),
                ("additional_glossary_path", serde_json::json!(ext.to_string_lossy())),
            ],
        );
        let inj = store.format_glossary_prompt("b1", text, None, 8000, false).unwrap();
        assert!(inj.prompt_block.contains("Demon King"));
        assert!(inj.prompt_block.contains("Constellation"));
        assert!(!inj.prompt_block.contains("Star Lord"));
    }

    #[test]
    fn duplicate_algorithm_honorifics_and_alias_aware_merging() {
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        // Word order differs: only token-sort (auto / balanced) sees one name.
        set(&store, &[("glossary_duplicate_algorithm", serde_json::json!("basic"))]);
        store.upsert_or_merge("b1", &term("Park Jisung", "Park Jisung", "character"), "c1", 0.9).unwrap();
        let out = store
            .upsert_or_merge("b1", &term("Jisung Park", "Jisung Park", "character"), "c1", 0.9)
            .unwrap();
        assert!(matches!(out, UpsertOutcome::Added(_)));
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        set(&store, &[("glossary_duplicate_algorithm", serde_json::json!("balanced"))]);
        store.upsert_or_merge("b1", &term("Park Jisung", "Park Jisung", "character"), "c1", 0.9).unwrap();
        let out = store
            .upsert_or_merge("b1", &term("Jisung Park", "Jisung Park", "character"), "c1", 0.9)
            .unwrap();
        assert!(matches!(out, UpsertOutcome::Merged(_)));
        // Honorifics: 유카리님 is 유카리 unless the filter is disabled.
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        set(&store, &[("glossary_duplicate_algorithm", serde_json::json!("strict"))]);
        store.upsert_or_merge("b1", &term("유카리", "Yukari", "character"), "c1", 0.9).unwrap();
        let out = store
            .upsert_or_merge("b1", &term("유카리님", "Lady Yukari", "character"), "c1", 0.9)
            .unwrap();
        assert!(matches!(out, UpsertOutcome::Merged(_)));
        set(&store, &[("glossary_disable_honorifics_filter", serde_json::json!(true))]);
        let out = store
            .upsert_or_merge("b1", &term("유카리씨", "Yukari-ssi", "character"), "c1", 0.9)
            .unwrap();
        assert!(matches!(out, UpsertOutcome::Added(_)));

        // Alias-aware: the given name is kept and takes the full name's romanization.
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        set(
            &store,
            &[
                ("glossary_duplicate_algorithm", serde_json::json!("aggressive")),
                ("glossary_alias_aware_name_matching", serde_json::json!(true)),
            ],
        );
        store.upsert_or_merge("b1", &term("김상현", "Kim Sang-hyun", "character"), "c1", 0.9).unwrap();
        let out = store
            .upsert_or_merge("b1", &term("상현", "Sanghyeon", "character"), "c1", 0.9)
            .unwrap();
        assert!(matches!(out, UpsertOutcome::Added(_)));
        let all = store.list("b1").unwrap();
        assert!(all.iter().any(|t| t.source == "상현" && t.translation == "Sang-hyun"));
        // Gender-only (default): a non-gendered type gets no alias treatment.
        let out = store
            .upsert_or_merge("b1", &term("김상", "Kim Sang", "term"), "c1", 0.9)
            .unwrap();
        assert!(matches!(out, UpsertOutcome::Merged(_)));
    }

    #[test]
    fn auto_backup_writes_the_book_entries_unless_disabled() {
        let tmp = tempfile::tempdir().unwrap();
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        assert!(auto_backup_glossary_file(&store, "b1", tmp.path(), "before_clean").is_none());
        store
            .upsert_or_merge("b1", &term("린", "Lin", "character"), "c1", 0.9)
            .unwrap();
        let made = auto_backup_glossary_file(&store, "b1", tmp.path(), "before_clean").unwrap();
        let saved: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&made).unwrap()).unwrap();
        assert_eq!(saved[0]["raw_name"], "린");
        let name = made.file_name().unwrap().to_string_lossy().to_string();
        assert!(name.starts_with("glossary_before_clean_") && name.ends_with(".json"));
        // Pruned to the limit, manual backups left alone.
        let dir = tmp.path().join("Backups");
        std::fs::write(dir.join("glossary_manual_20200101_000000.json"), "[]").unwrap();
        std::fs::write(dir.join("glossary_before_save_20200101_000000.json"), "[]").unwrap();
        set(&store, &[("glossary_max_backups", serde_json::json!(1))]);
        auto_backup_glossary_file(&store, "b1", tmp.path(), "before_delete_2").unwrap();
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        names.sort();
        assert_eq!(names.len(), 2, "{names:?}");
        assert!(names.iter().any(|n| n.starts_with("glossary_manual_")));
        assert!(names.iter().any(|n| n.starts_with("glossary_before_delete_2_")));
        set(&store, &[("glossary_auto_backup", serde_json::json!(false))]);
        assert!(auto_backup_glossary_file(&store, "b1", tmp.path(), "before_save").is_none());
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
            extra: Default::default(),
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
        // PySide6 seeds the description column on a fresh config (custom_glossary_fields)
        assert!(text.starts_with("type,raw_name,translated_name,gender,description\n"), "{text}");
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
