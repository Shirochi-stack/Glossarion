//! "Block other scripts in translations": a sampler-level ban (`logit_bias`), the Rust port of
//! `src/script_ban_core.py` and of the `_script_ban_*` / `_logit_bias_params` methods of
//! `src/unified_api_client.py`.
//!
//! * Official OpenAI chat models (gpt-4*, gpt-3.5*) get the most frequent banned tokens of their
//!   tokenizer as `logit_bias` -100 entries (300 at most, ids up to 100256).
//! * An OpenAI-compatible server that has `/tokenize` (llama.cpp server, vLLM) is asked for its own
//!   token ids of the banned scripts' characters; the bias holds up to 8000 of them.
//! * Every other route gets nothing: a retry or a note in the prompt is not a ban.
//!
//! The ban is active only while Anti-Duplicate is on, never for subtitle inputs, and only for
//! requests whose answer is target-language text (translation, refinement, titles, metadata,
//! headers) and for glossary requests (with the source's own characters let through).

use glossarion_core::config::ConfigStore;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

pub const CJK: &str = "cjk";

const BANNED_RANGES: &[(u32, u32)] = &[
    (0x1100, 0x11FF),
    (0x2E80, 0x2FFF),
    (0x3000, 0x9FFF),
    (0xA960, 0xA97F),
    (0xAC00, 0xD7FF),
    (0xF900, 0xFAFF),
    (0xFE10, 0xFE1F),
    (0xFE30, 0xFE4F),
    (0xFF00, 0xFFEF),
    (0x1AFF0, 0x1B16F),
    (0x20000, 0x3FFFF),
];

/// script -> its (first, last) Unicode blocks; no two ranges overlap.
pub const SCRIPTS: &[(&str, &[(u32, u32)])] = &[
    (CJK, BANNED_RANGES),
    ("cyrillic", &[(0x0400, 0x052F), (0x1C80, 0x1C8F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)]),
    ("armenian", &[(0x0530, 0x058F)]),
    ("hebrew", &[(0x0590, 0x05FF), (0xFB1D, 0xFB4F)]),
    ("arabic", &[(0x0600, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]),
    ("devanagari", &[(0x0900, 0x097F), (0x1CD0, 0x1CFF), (0xA8E0, 0xA8FF)]),
    ("bengali", &[(0x0980, 0x09FF)]),
    ("gurmukhi", &[(0x0A00, 0x0A7F)]),
    ("gujarati", &[(0x0A80, 0x0AFF)]),
    ("oriya", &[(0x0B00, 0x0B7F)]),
    ("tamil", &[(0x0B80, 0x0BFF)]),
    ("telugu", &[(0x0C00, 0x0C7F)]),
    ("kannada", &[(0x0C80, 0x0CFF)]),
    ("malayalam", &[(0x0D00, 0x0D7F)]),
    ("sinhala", &[(0x0D80, 0x0DFF)]),
    ("thai", &[(0x0E00, 0x0E7F)]),
    ("lao", &[(0x0E80, 0x0EFF)]),
    ("tibetan", &[(0x0F00, 0x0FFF)]),
    ("myanmar", &[(0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)]),
    ("georgian", &[(0x10A0, 0x10FF), (0x1C90, 0x1CBF), (0x2D00, 0x2D2F)]),
    ("ethiopic", &[(0x1200, 0x139F), (0x2D80, 0x2DDF), (0xAB00, 0xAB2F)]),
    ("khmer", &[(0x1780, 0x17FF), (0x19E0, 0x19FF)]),
    (
        "other",
        &[
            (0x13A0, 0x177F),
            (0x1800, 0x19DF),
            (0x1A00, 0x1C7F),
            (0x1CC0, 0x1CCF),
            (0x2D30, 0x2D7F),
            (0xA000, 0xA63F),
            (0xA6A0, 0xA6FF),
            (0xA800, 0xA8DF),
            (0xA900, 0xA95F),
            (0xA980, 0xA9DF),
            (0xAA00, 0xAA5F),
            (0xAA80, 0xAAFF),
            (0xAB70, 0xABFF),
        ],
    ),
];

/// Punctuation and symbols of the CJK blocks that carry no language (never banned while emoticons
/// are allowed).
const KAOMOJI_RANGES: &[(u32, u32)] = &[
    (0x3000, 0x3004),
    (0x3008, 0x3020),
    (0x3030, 0x3030),
    (0x3036, 0x3037),
    (0x303D, 0x303F),
    (0x30FB, 0x30FC),
    (0xFE10, 0xFE1F),
    (0xFE30, 0xFE4F),
    (0xFF01, 0xFF0F),
    (0xFF1A, 0xFF20),
    (0xFF3B, 0xFF40),
    (0xFF5B, 0xFF65),
    (0xFF70, 0xFF70),
    (0xFF9E, 0xFF9F),
    (0xFFE0, 0xFFEE),
];
const KAOMOJI_TAIL_SPAN: u32 = 64;

/// Request kinds whose answer is target-language text.
const BAN_TASKS: &[&str] = &[
    "translation",
    "refinement",
    "book_title",
    "metadata",
    "batch_toc_translation",
    "batch_header_translation",
    "image_translation",
    "summary",
];
/// Requests whose answer copies names from the source.
const SOURCE_WHITELIST_TASKS: &[&str] = &["glossary", "glossary_refinement", "refinement"];

const CJK_WORDS: &[&str] = &[
    "chinese", "mandarin", "cantonese", "japanese", "korean", "hanzi", "putonghua", "zhongwen",
];

/// (script, language names, language codes); "" is Latin or Greek.
const LANGUAGES: &[(&str, &str, &str)] = &[
    (
        "",
        "english spanish castilian french german italian portuguese dutch flemish polish czech slovak slovenian slovene croatian bosnian romanian moldovan hungarian swedish danish norwegian bokmal nynorsk finnish estonian latvian lithuanian icelandic faroese irish gaelic welsh breton catalan valencian galician basque occitan turkish azerbaijani azeri turkmen vietnamese indonesian indonesia malay melayu filipino tagalog cebuano ilocano javanese sundanese swahili kiswahili afrikaans hausa yoruba igbo zulu xhosa somali shona kinyarwanda malagasy maltese albanian esperanto latin maori hawaiian samoan tongan fijian haitian luxembourgish frisian quechua guarani aymara greek",
        "en es fr de it pt nl pl cs sk sl hr bs ro hu sv da no nb nn fi et lv lt is fo ga gd cy br ca gl eu oc tr az tk vi id in ms fil tl ceb jv su sw af ha yo ig zu xh so sn rw mg mt sq eo la mi haw sm to fj ht lb fy qu gn el",
    ),
    (
        "cyrillic",
        "russian ukrainian belarusian byelorussian bulgarian macedonian serbian montenegrin kazakh kyrgyz kirghiz tajik mongolian uzbek tatar bashkir chechen chuvash yakut buryat",
        "ru uk be bg mk sr cnr kk ky tg mn uz tt ba ce cv",
    ),
    ("armenian", "armenian", "hy"),
    ("georgian", "georgian", "ka"),
    ("hebrew", "hebrew yiddish", "he iw yi"),
    (
        "arabic",
        "arabic persian farsi dari pashto pushto urdu sindhi uyghur uighur kurdish sorani kashmiri balochi dhivehi maldivian punjabi panjabi shahmukhi saraiki hindustani",
        "ar fa prs ps ur sd ug ku ckb ks dv pa",
    ),
    (
        "devanagari",
        "hindi marathi nepali sanskrit maithili bhojpuri konkani dogri bodo awadhi magahi rajasthani hindustani",
        "hi mr ne sa mai bho kok doi",
    ),
    ("bengali", "bengali bangla assamese manipuri meitei sylheti", "bn as mni"),
    ("gurmukhi", "punjabi panjabi gurmukhi", "pa"),
    ("gujarati", "gujarati", "gu"),
    ("oriya", "odia oriya", "or"),
    ("tamil", "tamil", "ta"),
    ("telugu", "telugu", "te"),
    ("kannada", "kannada", "kn"),
    ("malayalam", "malayalam", "ml"),
    ("sinhala", "sinhala sinhalese", "si"),
    ("thai", "thai", "th"),
    ("lao", "lao laotian", "lo"),
    ("tibetan", "tibetan dzongkha", "bo dz"),
    ("myanmar", "burmese myanmar", "my"),
    ("khmer", "khmer cambodian", "km"),
    ("ethiopic", "amharic tigrinya tigre geez", "am ti"),
    (
        CJK,
        "chinese mandarin cantonese japanese korean hanzi putonghua zhongwen",
        "zh ja ko jp kr cn yue cmn jpn kor zho chi",
    ),
];

// ---------------------------------------------------------------------------------------------
// Code point tables
// ---------------------------------------------------------------------------------------------

fn bit_of(name: &str) -> u32 {
    SCRIPTS
        .iter()
        .position(|(n, _)| *n == name)
        .map(|i| 1u32 << i)
        .unwrap_or(0)
}

fn table() -> &'static Vec<(u32, u32, u32)> {
    static T: OnceLock<Vec<(u32, u32, u32)>> = OnceLock::new();
    T.get_or_init(|| {
        let mut v: Vec<(u32, u32, u32)> = Vec::new();
        for (i, (_, ranges)) in SCRIPTS.iter().enumerate() {
            for (lo, hi) in ranges.iter() {
                v.push((*lo, *hi, 1u32 << i));
            }
        }
        v.sort();
        v
    })
}

fn lookup(cp: u32) -> u32 {
    let t = table();
    let idx = t.partition_point(|e| e.0 <= cp);
    if idx > 0 && cp <= t[idx - 1].1 {
        t[idx - 1].2
    } else {
        0
    }
}

pub fn script_mask<S: AsRef<str>>(scripts: &[S]) -> u32 {
    scripts.iter().fold(0, |m, s| m | bit_of(s.as_ref()))
}

/// The `SCRIPTS` name of a code point, None for one never banned.
pub fn script_of(cp: u32) -> Option<&'static str> {
    let bit = lookup(cp);
    if bit == 0 {
        return None;
    }
    SCRIPTS
        .iter()
        .enumerate()
        .find(|(i, _)| (1u32 << i) == bit)
        .map(|(_, (n, _))| *n)
}

pub fn is_kaomoji_char(cp: u32) -> bool {
    let idx = KAOMOJI_RANGES.partition_point(|r| r.0 <= cp);
    idx > 0 && cp <= KAOMOJI_RANGES[idx - 1].1
}

fn char_bits(cp: u32, allow_kaomoji: bool) -> u32 {
    if allow_kaomoji && is_kaomoji_char(cp) {
        0
    } else {
        lookup(cp)
    }
}

pub fn is_banned_char(cp: u32, scripts: &[&str], allow_kaomoji: bool) -> bool {
    char_bits(cp, allow_kaomoji) & script_mask(scripts) != 0
}

fn cjk_code_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| {
        Regex::new(r"^(zh|ja|ko|jp|kr|cn|yue|cmn|jpn|kor|zho|chi)([-_].*)?$").unwrap()
    })
}

fn code_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"^([a-z]{2,3})(?:[-_][a-z0-9]+)*$").unwrap())
}

fn word_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"[a-z]+").unwrap())
}

pub fn is_cjk_target(name: &str) -> bool {
    let text = name.trim().to_lowercase();
    if text.is_empty() {
        return false;
    }
    if CJK_WORDS.iter().any(|w| text.contains(w)) {
        return true;
    }
    if cjk_code_re().is_match(&text) {
        return true;
    }
    text.chars().any(|c| is_banned_char(c as u32, &[CJK], false))
}

type WordTable = HashMap<&'static str, HashSet<&'static str>>;

fn language_tables() -> &'static (WordTable, WordTable) {
    static T: OnceLock<(WordTable, WordTable)> = OnceLock::new();
    T.get_or_init(|| {
        let mut names: WordTable = HashMap::new();
        let mut codes: WordTable = HashMap::new();
        for (script, n, c) in LANGUAGES {
            for w in n.split_whitespace() {
                let e = names.entry(w).or_default();
                if !script.is_empty() {
                    e.insert(*script);
                }
            }
            for w in c.split_whitespace() {
                let e = codes.entry(w).or_default();
                if !script.is_empty() {
                    e.insert(*script);
                }
            }
        }
        (names, codes)
    })
}

/// The scripts the target language writes in (empty for a Latin or Greek one), None when unknown.
pub fn target_scripts(name: &str) -> Option<HashSet<&'static str>> {
    let text = name.trim().to_lowercase();
    if text.is_empty() {
        return None;
    }
    let (names, codes) = language_tables();
    let mut found: HashSet<&'static str> = HashSet::new();
    let mut known = false;
    if let Some(c) = code_re().captures(&text) {
        if let Some(set) = codes.get(c.get(1).map(|m| m.as_str()).unwrap_or("")) {
            known = true;
            found.extend(set.iter().copied());
        }
    }
    for m in word_re().find_iter(&text) {
        if let Some(set) = names.get(m.as_str()) {
            known = true;
            found.extend(set.iter().copied());
        }
    }
    for ch in text.chars() {
        if let Some(own) = script_of(ch as u32) {
            known = true;
            found.insert(own);
        }
    }
    if is_cjk_target(&text) {
        known = true;
        found.insert(CJK);
    }
    if known {
        Some(found)
    } else {
        None
    }
}

/// The scripts to ban for a request, empty for none.
pub fn banned_scripts(task: &str, target: &str, enabled: bool) -> Vec<&'static str> {
    if !enabled {
        return Vec::new();
    }
    let target = target.trim();
    if target.is_empty() {
        return Vec::new();
    }
    let kind = task.trim().to_lowercase();
    if !SOURCE_WHITELIST_TASKS.contains(&kind.as_str())
        && (kind.contains("glossary") || !BAN_TASKS.contains(&kind.as_str()))
    {
        return Vec::new();
    }
    match target_scripts(target) {
        None => vec![CJK],
        Some(own) => SCRIPTS
            .iter()
            .map(|(n, _)| *n)
            .filter(|n| !own.contains(n))
            .collect(),
    }
}

/// This request's answer copies names from its source (Extract Glossary, refinement).
pub fn source_whitelisted(task: &str) -> bool {
    SOURCE_WHITELIST_TASKS.contains(&task.trim().to_lowercase().as_str())
}

// ---------------------------------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------------------------------

fn prefix_interval(prefix: &[u8]) -> Option<(u32, u32)> {
    let lead = *prefix.first()?;
    let (length, lo, hi): (usize, u32, u32) = if (0xC2..=0xDF).contains(&lead) {
        (2, 0x80, 0x7FF)
    } else if (0xE0..=0xEF).contains(&lead) {
        (3, 0x800, 0xFFFF)
    } else if (0xF0..=0xF4).contains(&lead) {
        (4, 0x10000, 0x10FFFF)
    } else {
        return None;
    };
    let mut low = prefix.to_vec();
    let mut high = prefix.to_vec();
    while low.len() < length {
        low.push(0x80);
        high.push(0xBF);
    }
    let value = |raw: &[u8]| -> u32 {
        let mut cp = (raw[0] & (0x7Fu8 >> length)) as u32;
        for b in &raw[1..] {
            cp = (cp << 6) | (*b & 0x3F) as u32;
        }
        cp
    };
    let first = value(&low).max(lo);
    let last = value(&high).min(hi);
    if first <= last {
        Some((first, last))
    } else {
        None
    }
}

fn interval_bits(first: u32, last: u32, allow_kaomoji: bool) -> u32 {
    if allow_kaomoji && last - first < KAOMOJI_TAIL_SPAN {
        let idx = KAOMOJI_RANGES
            .partition_point(|r| r.0 <= last)
            .saturating_sub(1);
        let r = KAOMOJI_RANGES[idx];
        if r.0 <= last && r.1 >= first {
            return 0;
        }
    }
    let t = table();
    let mut bits = 0u32;
    let mut cp = first;
    while cp <= last {
        if (0xD800..=0xDFFF).contains(&cp) {
            cp = 0xE000;
            continue;
        }
        let idx = t.partition_point(|e| e.0 <= cp);
        if idx == 0 || cp > t[idx - 1].1 {
            return 0;
        }
        bits |= t[idx - 1].2;
        cp = t[idx - 1].1 + 1;
    }
    bits
}

fn sequence_length(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if (0xC2..=0xDF).contains(&lead) {
        2
    } else if (0xE0..=0xEF).contains(&lead) {
        3
    } else if (0xF0..=0xF4).contains(&lead) {
        4
    } else {
        0
    }
}

/// Each complete non-ASCII character of a token's bytes, then (when it ends inside a character) the
/// incomplete tail.
enum Part {
    Char(char),
    Tail(Vec<u8>),
}

fn walk(data: &[u8]) -> Vec<Part> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = data.len();
    while i < n {
        let len = sequence_length(data[i]);
        if len <= 1 {
            i += 1;
            continue;
        }
        let end = (i + len).min(n);
        let tail = &data[i + 1..end];
        if tail.iter().any(|b| !(0x80..=0xBF).contains(b)) {
            i += 1;
            continue;
        }
        if tail.len() < len - 1 {
            out.push(Part::Tail(data[i..].to_vec()));
            return out;
        }
        match std::str::from_utf8(&data[i..i + len])
            .ok()
            .and_then(|s| s.chars().next())
        {
            Some(c) => {
                out.push(Part::Char(c));
                i += len;
            }
            None => i += 1,
        }
    }
    out
}

/// (the script bits of the token's complete characters, the script bits every completion of its
/// incomplete UTF-8 tail can have).
pub fn token_masks(piece: &[u8], allow_kaomoji: bool) -> (u32, u32) {
    if piece.is_ascii() {
        return (0, 0);
    }
    let mut chars = 0u32;
    for part in walk(piece) {
        match part {
            Part::Char(c) => chars |= char_bits(c as u32, allow_kaomoji),
            Part::Tail(t) => {
                let bits = prefix_interval(&t)
                    .map(|(a, b)| interval_bits(a, b, allow_kaomoji))
                    .unwrap_or(0);
                return (chars, bits);
            }
        }
    }
    (chars, 0)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Key {
    Char(char),
    Bytes(Vec<u8>),
}

fn token_requirements(piece: &[u8], allow_kaomoji: bool) -> Vec<(Key, u32, bool)> {
    let mut out = Vec::new();
    if piece.is_ascii() {
        return out;
    }
    for part in walk(piece) {
        match part {
            Part::Tail(t) => {
                let bits = prefix_interval(&t)
                    .map(|(a, b)| interval_bits(a, b, allow_kaomoji))
                    .unwrap_or(0);
                if bits != 0 {
                    out.push((Key::Bytes(t), bits, true));
                }
                break;
            }
            Part::Char(c) => {
                let bits = char_bits(c as u32, allow_kaomoji);
                if bits != 0 {
                    out.push((Key::Char(c), bits, false));
                }
            }
        }
    }
    out
}

fn banned(chars: u32, tail: u32, mask: u32) -> bool {
    chars & mask != 0 || (tail != 0 && tail & !mask == 0)
}

/// The characters of banned `scripts` in a request's source text.
pub fn source_chars(text: &str, scripts: &[&str], allow_kaomoji: bool) -> HashSet<char> {
    let mask = script_mask(scripts);
    if text.is_empty() || mask == 0 || text.is_ascii() {
        return HashSet::new();
    }
    text.chars()
        .filter(|c| char_bits(*c as u32, allow_kaomoji) & mask != 0)
        .collect()
}

/// The keys the characters cover: each character and its encoding without the last byte.
fn source_keys(chars: &HashSet<char>) -> HashSet<Key> {
    let mut keys = HashSet::new();
    for c in chars {
        keys.insert(Key::Char(*c));
        let mut buf = [0u8; 4];
        let raw = c.encode_utf8(&mut buf).as_bytes().to_vec();
        if raw.len() > 1 {
            keys.insert(Key::Bytes(raw[..raw.len() - 1].to_vec()));
        }
    }
    keys
}

fn needs_met(needs: &[(Key, u32, bool)], keys: &HashSet<Key>, mask: u32) -> bool {
    needs.iter().all(|(key, bits, tail)| {
        keys.contains(key)
            || !(if *tail {
                banned(0, *bits, mask)
            } else {
                bits & mask != 0
            })
    })
}

/// `{ "<id>": -100 }` for the first `limit` banned `(id, bytes)` pairs, lowest id first.
fn bias_from_pieces<I: IntoIterator<Item = (u64, Vec<u8>)>>(
    pieces: I,
    mask: u32,
    limit: usize,
    allow_kaomoji: bool,
    exempt: &HashSet<char>,
) -> Vec<u64> {
    let mut found: Vec<u64> = Vec::new();
    if mask == 0 || limit == 0 {
        return found;
    }
    let keys = source_keys(exempt);
    let mut seen: HashSet<u64> = HashSet::new();
    for (id, piece) in pieces {
        if piece.is_empty() || seen.contains(&id) {
            continue;
        }
        let (chars, tail) = token_masks(&piece, allow_kaomoji);
        if !banned(chars, tail, mask) {
            continue;
        }
        if !keys.is_empty() && needs_met(&token_requirements(&piece, allow_kaomoji), &keys, mask) {
            continue;
        }
        seen.insert(id);
        found.push(id);
        if found.len() >= limit {
            break;
        }
    }
    found
}

fn to_bias(ids: Vec<u64>) -> Map<String, Value> {
    ids.into_iter()
        .map(|id| (id.to_string(), json!(-100)))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// OpenAI (tiktoken) bias
// ---------------------------------------------------------------------------------------------

pub const OPENAI_LOGIT_BIAS_LIMIT: usize = 300;
const OPENAI_MAX_BIAS_ID: u64 = 100256;

/// The tiktoken encoding of an official OpenAI chat model that takes `logit_bias`.
pub fn openai_encoding_name(model: &str) -> Option<&'static str> {
    let m = model.trim().to_lowercase();
    let leaf = m.rsplit('/').next().unwrap_or("");
    if ["gpt-4o", "chatgpt-4o", "gpt-4.1", "gpt-4.5"]
        .iter()
        .any(|p| leaf.starts_with(p))
    {
        Some("o200k_base")
    } else if leaf.starts_with("gpt-4") || leaf.starts_with("gpt-3.5") {
        Some("cl100k_base")
    } else {
        None
    }
}

/// The table downloads on first use (runtime_data.rs); while it is missing the ban is skipped.
fn bpe_for(name: &str) -> Option<&'static tiktoken_rs::CoreBPE> {
    crate::runtime_data::bpe(crate::runtime_data::asset(name)?)
}

fn token_bytes(bpe: &tiktoken_rs::CoreBPE, id: usize) -> Option<Vec<u8>> {
    bpe.decode_bytes(&[id as _]).ok()
}

fn openai_cache() -> &'static Mutex<HashMap<(String, Vec<String>, usize, bool, Vec<char>), Vec<u64>>> {
    static C: OnceLock<Mutex<HashMap<(String, Vec<String>, usize, bool, Vec<char>), Vec<u64>>>> =
        OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn openai_bias_ids(
    encoding: &str,
    scripts: &[&str],
    limit: usize,
    allow_kaomoji: bool,
    exempt: &HashSet<char>,
) -> Vec<u64> {
    let mut sorted_exempt: Vec<char> = exempt.iter().copied().collect();
    sorted_exempt.sort();
    let key = (
        encoding.to_string(),
        scripts.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        limit,
        allow_kaomoji,
        sorted_exempt,
    );
    if let Some(hit) = openai_cache().lock().unwrap().get(&key) {
        return hit.clone();
    }
    let Some(bpe) = bpe_for(encoding) else {
        return Vec::new();
    };
    let mask = script_mask(scripts);
    let pieces = (0..=OPENAI_MAX_BIAS_ID as usize)
        .filter_map(|id| token_bytes(bpe, id).map(|b| (id as u64, b)));
    let ids = bias_from_pieces(pieces, mask, limit, allow_kaomoji, exempt);
    openai_cache().lock().unwrap().insert(key, ids.clone());
    ids
}

// ---------------------------------------------------------------------------------------------
// Server (llama.cpp / vLLM) bias
// ---------------------------------------------------------------------------------------------

const SERVER_BIAS_PROBES_PER_SCRIPT: usize = 1500;
const SERVER_LOGIT_BIAS_LIMIT: usize = 8000;

fn probe_strings(mask: u32, allow_kaomoji: bool) -> Vec<String> {
    let Some(bpe) = bpe_for("o200k_base") else {
        return Vec::new();
    };
    let mut found: Vec<String> = Vec::new();
    let mut per_script: HashMap<&'static str, usize> = HashMap::new();
    for id in 0..=200_100usize {
        let Some(piece) = token_bytes(&bpe, id) else {
            continue;
        };
        let Ok(text) = String::from_utf8(piece.clone()) else {
            continue;
        };
        let text = text.trim().to_string();
        if text.is_empty() {
            continue;
        }
        let (chars, tail) = token_masks(&piece, allow_kaomoji);
        if !banned(chars, tail, mask) {
            continue;
        }
        let script = text
            .chars()
            .find_map(|c| script_of(c as u32))
            .unwrap_or("other");
        let count = per_script.entry(script).or_insert(0);
        if *count < SERVER_BIAS_PROBES_PER_SCRIPT {
            *count += 1;
            found.push(text);
        }
    }
    let mut seen = HashSet::new();
    found.retain(|s| seen.insert(s.clone()));
    found
}

/// The text to send to a server's `/tokenize`: each banned character alone, the probe strings one
/// per line, then run together.
fn server_probe_text(scripts: &[&str], allow_kaomoji: bool) -> String {
    let mask = script_mask(scripts);
    if mask == 0 {
        return String::new();
    }
    let probes = probe_strings(mask, allow_kaomoji);
    if probes.is_empty() {
        return String::new();
    }
    let mut seen = HashSet::new();
    let chars: Vec<String> = probes
        .iter()
        .flat_map(|p| p.chars())
        .filter(|c| char_bits(*c as u32, allow_kaomoji) & mask != 0)
        .filter(|c| seen.insert(*c))
        .map(|c| c.to_string())
        .collect();
    format!("{}\n{}\n{}", chars.join("\n"), probes.join("\n"), probes.concat())
}

fn byte_level_alphabet() -> &'static HashMap<char, u8> {
    static A: OnceLock<HashMap<char, u8>> = OnceLock::new();
    A.get_or_init(|| {
        let mut keep: Vec<u32> = Vec::new();
        keep.extend(b'!' as u32..=b'~' as u32);
        keep.extend(0xA1u32..=0xAC);
        keep.extend(0xAEu32..=0xFF);
        let mut chars: Vec<u32> = keep.clone();
        let mut extra = 0u32;
        let mut map: HashMap<char, u8> = HashMap::new();
        for byte in 0u32..256 {
            if !keep.contains(&byte) {
                keep.push(byte);
                chars.push(256 + extra);
                extra += 1;
            }
        }
        for (b, c) in keep.iter().zip(chars.iter()) {
            if let Some(ch) = char::from_u32(*c) {
                map.insert(ch, *b as u8);
            }
        }
        map
    })
}

fn is_byte_level(pieces: &[Value]) -> bool {
    pieces.iter().any(|p| {
        p.as_str()
            .map(|s| s.chars().any(|c| (0x100..=0x143).contains(&(c as u32))))
            .unwrap_or(false)
    })
}

fn piece_bytes(piece: &Value, byte_level: bool) -> Vec<u8> {
    if let Some(arr) = piece.as_array() {
        return arr
            .iter()
            .filter_map(|b| b.as_i64())
            .map(|b| (b & 0xFF) as u8)
            .collect();
    }
    let text = piece.as_str().unwrap_or("");
    if text.len() == 6 && text.starts_with("<0x") && text.ends_with('>') {
        if let Ok(b) = u8::from_str_radix(&text[3..5], 16) {
            return vec![b];
        }
    }
    if byte_level && !text.is_empty() {
        let alphabet = byte_level_alphabet();
        if text.chars().all(|c| alphabet.contains_key(&c)) {
            return text.chars().map(|c| alphabet[&c]).collect();
        }
    }
    text.replace('\u{2581}', " ").into_bytes()
}

type Pairs = Vec<(u64, Value)>;

async fn server_tokenize(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    api_key: &str,
    text: &str,
) -> Option<Pairs> {
    let mut root = base_url.trim_end_matches('/').to_string();
    if root.ends_with("/v1") {
        root.truncate(root.len() - 3);
    }
    let bodies = [
        json!({"content": text, "with_pieces": true, "add_special": false}),
        json!({"model": model, "prompt": text, "return_token_strs": true, "add_special_tokens": false}),
    ];
    for body in bodies {
        let mut req = client.post(format!("{root}/tokenize")).json(&body);
        if !api_key.is_empty() {
            req = req.bearer_auth(api_key);
        }
        let Ok(resp) = req.send().await else { continue };
        if !resp.status().is_success() {
            continue;
        }
        let Ok(data) = resp.json::<Value>().await else {
            continue;
        };
        let Some(tokens) = data.get("tokens").and_then(|t| t.as_array()) else {
            continue;
        };
        if tokens.is_empty() {
            continue;
        }
        let pairs: Pairs = if tokens[0].is_object() {
            tokens
                .iter()
                .filter_map(|t| {
                    Some((
                        t.get("id")?.as_u64()?,
                        t.get("piece").cloned().unwrap_or(Value::Null),
                    ))
                })
                .collect()
        } else {
            let Some(strs) = data.get("token_strs").and_then(|s| s.as_array()) else {
                continue;
            };
            if strs.len() != tokens.len() {
                continue;
            }
            tokens
                .iter()
                .zip(strs.iter())
                .filter_map(|(t, s)| Some((t.as_u64()?, s.clone())))
                .collect()
        };
        if !pairs.is_empty() {
            return Some(pairs);
        }
    }
    None
}

fn server_cache() -> &'static Mutex<HashMap<(String, String, Vec<String>, bool), Pairs>> {
    static C: OnceLock<Mutex<HashMap<(String, String, Vec<String>, bool), Pairs>>> =
        OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn server_bias_from_pairs(
    pairs: &Pairs,
    scripts: &[&str],
    allow_kaomoji: bool,
    exempt: &HashSet<char>,
) -> Map<String, Value> {
    let pieces: Vec<Value> = pairs.iter().map(|(_, p)| p.clone()).collect();
    let byte_level = is_byte_level(&pieces);
    let converted = pairs
        .iter()
        .map(|(id, p)| (*id, piece_bytes(p, byte_level)));
    to_bias(bias_from_pieces(
        converted,
        script_mask(scripts),
        SERVER_LOGIT_BIAS_LIMIT,
        allow_kaomoji,
        exempt,
    ))
}

fn host_of(base_url: &str) -> String {
    let rest = base_url.split("://").nth(1).unwrap_or(base_url);
    let authority = rest.split('/').next().unwrap_or("");
    let authority = authority.rsplit('@').next().unwrap_or("");
    if let Some(stripped) = authority.strip_prefix('[') {
        return stripped.split(']').next().unwrap_or("").to_lowercase();
    }
    authority.split(':').next().unwrap_or("").to_lowercase()
}

fn is_private_host(host: &str) -> bool {
    if host == "localhost" || host.ends_with(".local") || host.ends_with(".localhost") || host.ends_with(".lan") {
        return true;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(a)) => a.is_private() || a.is_loopback(),
        Ok(std::net::IpAddr::V6(a)) => a.is_loopback() || (a.segments()[0] & 0xfe00) == 0xfc00,
        Err(_) => false,
    }
}

// ---------------------------------------------------------------------------------------------
// Runs and settings
// ---------------------------------------------------------------------------------------------

fn subtitle_books() -> &'static Mutex<HashSet<String>> {
    static S: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Remember which books of a run are subtitle files (the ban leaves those alone).
pub fn note_inputs<'a, I: IntoIterator<Item = (&'a str, &'a str)>>(books: I) {
    let mut set = subtitle_books().lock().unwrap();
    for (id, path) in books {
        let p = path.trim().to_lowercase();
        let is_sub = [".srt", ".ass", ".ssa", ".vtt", ".sbv", ".lrc"]
            .iter()
            .any(|e| p.ends_with(e));
        if is_sub {
            set.insert(id.to_string());
        } else {
            set.remove(id);
        }
    }
}

/// True the first time a message is seen (a log line that should appear once per run).
pub fn log_once(message: &str) -> bool {
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let mut seen = SEEN.get_or_init(|| Mutex::new(HashSet::new())).lock().unwrap();
    if seen.len() > 512 {
        seen.clear();
    }
    seen.insert(message.to_string())
}

/// The request kind the script ban knows for an engine stage.
fn task_for_stage(stage: &str, tag: &str) -> &'static str {
    match stage {
        "translate" if tag.ends_with(" summary") => "summary",
        "translate" => "translation",
        "glossary" => "glossary",
        "refine" => "refinement",
        "headers" => "batch_header_translation",
        "metadata" => "metadata",
        _ => "",
    }
}

pub struct BanInput<'a> {
    pub config: &'a ConfigStore,
    pub stage: &'a str,
    pub tag: &'a str,
    pub book_id: &'a str,
    pub provider_id: &'a str,
    pub model: &'a str,
    /// the endpoint the request goes to (the provider default or the key's own)
    pub base_url: &'a str,
    pub api_key: &'a str,
    pub anti_duplicate: bool,
    /// the text of the user messages
    pub source_text: &'a str,
}

/// The scripts to ban and the source characters still allowed for this request.
pub fn request_ban(input: &BanInput<'_>) -> (Vec<&'static str>, HashSet<char>) {
    let cfg = input.config;
    // ollamapull/ has the switch in its own Ollama Settings and sends no anti-duplicate parameter.
    let needs_anti_duplicate = !is_ollamapull(input.provider_id);
    if (needs_anti_duplicate && !input.anti_duplicate) || !cfg.get_bool_any(&["block_other_scripts"], false) {
        return (Vec::new(), HashSet::new());
    }
    if subtitle_books().lock().unwrap().contains(input.book_id) {
        return (Vec::new(), HashSet::new());
    }
    let task = task_for_stage(input.stage, input.tag);
    if task.is_empty() {
        return (Vec::new(), HashSet::new());
    }
    let target = cfg
        .get_str("output_language")
        .unwrap_or_else(|| "English".to_string());
    let scripts = banned_scripts(task, &target, true);
    if scripts.is_empty() {
        return (scripts, HashSet::new());
    }
    let allow = cfg.get_bool_any(&["script_ban_allow_kaomoji"], false);
    let always = source_whitelisted(task);
    if !always && !cfg.get_bool_any(&["script_ban_whitelist_source"], false) {
        return (scripts, HashSet::new());
    }
    if input.source_text.trim().is_empty() {
        // no text to tell the source's characters by: a request that copies names bans nothing
        return if always { (Vec::new(), HashSet::new()) } else { (scripts, HashSet::new()) };
    }
    let exempt = source_chars(input.source_text, &scripts, allow);
    (scripts, exempt)
}

pub fn is_ollamapull(provider: &str) -> bool {
    provider.trim().eq_ignore_ascii_case("ollamapull")
}

/// The ids of a GGUF vocabulary (`tokenizer.ggml.tokens`) the ban forbids: the token ban of
/// `ollamapull/`, sent to the llama-server that ships with Ollama (`ollamapull._token_ban_ids`).
/// `exempt`: the source characters still allowed.
pub fn gguf_ban_ids(tokens: &[String], scripts: &[String], allow_kaomoji: bool, exempt: &str) -> Vec<u64> {
    let mask = script_mask(scripts);
    let values: Vec<Value> = tokens.iter().map(|t| Value::String(t.clone())).collect();
    let byte_level = is_byte_level(&values);
    let exempt: HashSet<char> = exempt.chars().collect();
    bias_from_pieces(
        values.iter().enumerate().map(|(i, v)| (i as u64, piece_bytes(v, byte_level))),
        mask,
        usize::MAX,
        allow_kaomoji,
        &exempt,
    )
}

fn official_openai(provider: &str, host: &str) -> bool {
    provider.trim().eq_ignore_ascii_case("openai") && host == "api.openai.com"
}

/// "Enable Logit Bias (OpenAI only)" with its preset targets: `-|strength|` on the single-token
/// spellings of the ticked word lists.
fn preset_bias(input: &BanInput<'_>) -> Map<String, Value> {
    let mut out = Map::new();
    let host = host_of(input.base_url);
    if !official_openai(input.provider_id, &host) || !input.anti_duplicate {
        return out;
    }
    let cfg = input.config;
    let glossary = input.stage == "glossary";
    // The glossary stage reads only its own switches (Glossary settings' anti-duplicate tab), as
    // `_get_anti_duplicate_env` reads GLOSSARY_<KEY> with no fallback to the translation value.
    let flag = |glossary_key: &str, plain: &str| -> bool {
        if glossary {
            cfg.get_bool_any(&[glossary_key], false)
        } else {
            cfg.get_bool_any(&[plain], false)
        }
    };
    if !flag("glossary_logit_bias_enabled", "logit_bias_enabled") {
        return out;
    }
    let mut words: Vec<&str> = Vec::new();
    if flag("glossary_bias_common_words", "bias_common_words") {
        words.extend(["the", "and", "said"]);
    }
    if flag("glossary_bias_repetitive_phrases", "bias_repetitive_phrases") {
        words.extend([
            "suddenly", "instantly", "immediately", "slightly", "faintly", "indeed", "however",
            "actually", "really", "very",
        ]);
    }
    if words.is_empty() {
        return out;
    }
    let Some(name) = openai_encoding_name(input.model) else {
        return out;
    };
    let Some(bpe) = bpe_for(name) else {
        return out;
    };
    // Bias Strength: the Glossary Manager's own (-0.5 by default) for glossary requests
    let strength = if glossary {
        cfg.get_f64_any(&["glossary_logit_bias_strength"], -0.5)
    } else {
        cfg.get_f64_any(&["logit_bias_strength"], 1.0)
    };
    let value = -(strength.abs().min(100.0));
    if value == 0.0 {
        return out;
    }
    let value = (value * 100.0).round() / 100.0;
    for w in words {
        let cap = {
            let mut c = w.chars();
            match c.next() {
                Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                None => String::new(),
            }
        };
        for variant in [w.to_string(), format!(" {w}"), cap.clone(), format!(" {cap}")] {
            let ids = bpe.encode_ordinary(&variant);
            if ids.len() == 1 && (ids[0] as u64) <= OPENAI_MAX_BIAS_ID {
                out.insert(ids[0].to_string(), json!(value));
            }
        }
    }
    out
}

/// The request's `logit_bias` additions: the preset targets and the script ban in one map (the
/// ban's -100 wins a shared token), within OpenAI's 300 for an official model.
pub async fn logit_bias_for(input: &BanInput<'_>) -> Option<Map<String, Value>> {
    let presets = preset_bias(input);
    let (scripts, exempt) = request_ban(input);
    let mut ban: Map<String, Value> = Map::new();
    if !scripts.is_empty() {
        let allow = input.config.get_bool_any(&["script_ban_allow_kaomoji"], false);
        let host = host_of(input.base_url);
        if official_openai(input.provider_id, &host) {
            if let Some(name) = openai_encoding_name(input.model) {
                let room = OPENAI_LOGIT_BIAS_LIMIT.saturating_sub(presets.len());
                let scripts_c = scripts.clone();
                let exempt_c = exempt.clone();
                let ids = tokio::task::spawn_blocking(move || {
                    openai_bias_ids(name, &scripts_c, room, allow, &exempt_c)
                })
                .await
                .unwrap_or_default();
                ban = to_bias(ids);
            }
        } else if is_ollamapull(input.provider_id) {
            // ollamapull/ bans on llama-server with the model's own vocabulary (local_models).
        } else if !input.base_url.trim().is_empty() {
            let provider = input.provider_id.trim().to_lowercase();
            if provider == "openai" || provider == "local" || is_private_host(&host) {
                ban = server_bias(input, &scripts, allow, &exempt).await;
            }
        }
    }
    if presets.is_empty() && ban.is_empty() {
        return None;
    }
    let mut merged = presets;
    for (k, v) in ban {
        merged.insert(k, v);
    }
    Some(merged)
}

async fn server_bias(
    input: &BanInput<'_>,
    scripts: &[&'static str],
    allow: bool,
    exempt: &HashSet<char>,
) -> Map<String, Value> {
    let key = (
        input.base_url.trim_end_matches('/').to_string(),
        input.model.to_string(),
        scripts.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        allow,
    );
    let cached = server_cache().lock().unwrap().get(&key).cloned();
    let pairs = match cached {
        Some(p) => p,
        None => {
            let scripts_c: Vec<&'static str> = scripts.to_vec();
            let text = tokio::task::spawn_blocking(move || server_probe_text(&scripts_c, allow))
                .await
                .unwrap_or_default();
            let pairs = if text.is_empty() {
                Vec::new()
            } else {
                match reqwest::Client::builder()
                    .connect_timeout(Duration::from_secs(3))
                    .timeout(Duration::from_secs(20))
                    .build()
                {
                    Ok(client) => {
                        server_tokenize(&client, input.base_url, input.model, input.api_key, &text)
                            .await
                            .unwrap_or_default()
                    }
                    Err(_) => Vec::new(),
                }
            };
            server_cache().lock().unwrap().insert(key, pairs.clone());
            pairs
        }
    };
    if pairs.is_empty() {
        return Map::new();
    }
    server_bias_from_pairs(&pairs, scripts, allow, exempt)
}

// ---------------------------------------------------------------------------------------------
// Output guard
// ---------------------------------------------------------------------------------------------

const LEAK_MIN_CHARS: usize = 3;
const LEAK_MIN_SHARE: f64 = 0.001;
const KEPT_RUN_MAX_CHARS: usize = 12;
const KEPT_MAX_SHARE: f64 = 0.2;

#[derive(Debug, Clone)]
pub struct Leak {
    pub chars: usize,
    pub scripts: Vec<(String, usize)>,
    pub sample: String,
}

/// The banned-script characters of a response, None while below the threshold. A short run that
/// also occurs in the request's text (a kept name) is not counted while such runs stay under 20 %
/// of the response.
pub fn foreign_script_leak(
    text: &str,
    scripts: &[&str],
    source: &str,
    allow_kaomoji: bool,
) -> Option<Leak> {
    let mask = script_mask(scripts);
    if text.is_empty() || mask == 0 {
        return None;
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut samples: Vec<String> = Vec::new();
    let mut total = 0usize;
    let mut kept: Vec<String> = Vec::new();
    let mut run: Vec<char> = Vec::new();

    let mut count = |piece: &str, total: &mut usize, samples: &mut Vec<String>| {
        *total += piece.chars().count();
        for ch in piece.chars() {
            let name = script_of(ch as u32).unwrap_or("other").to_string();
            *counts.entry(name).or_insert(0) += 1;
        }
        if samples.len() < 5 {
            samples.push(piece.chars().take(20).collect());
        }
    };
    let mut close = |run: &mut Vec<char>,
                     kept: &mut Vec<String>,
                     total: &mut usize,
                     samples: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        let piece: String = run.drain(..).collect();
        if piece.chars().count() <= KEPT_RUN_MAX_CHARS && source.contains(&piece) {
            kept.push(piece);
        } else {
            count(&piece, total, samples);
        }
    };
    for ch in text.chars() {
        if char_bits(ch as u32, allow_kaomoji) & mask != 0 {
            run.push(ch);
        } else {
            close(&mut run, &mut kept, &mut total, &mut samples);
        }
    }
    close(&mut run, &mut kept, &mut total, &mut samples);
    let visible = text.chars().filter(|c| !c.is_whitespace()).count();
    let kept_chars: usize = kept.iter().map(|k| k.chars().count()).sum();
    if kept_chars as f64 > KEPT_MAX_SHARE * visible as f64 {
        for piece in kept.clone() {
            count(&piece, &mut total, &mut samples);
        }
    }
    if total == 0 {
        return None;
    }
    if total < LEAK_MIN_CHARS || (total as f64) < LEAK_MIN_SHARE * visible as f64 {
        return None;
    }
    let mut scripts_out: Vec<(String, usize)> = counts.into_iter().collect();
    scripts_out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    Some(Leak {
        chars: total,
        scripts: scripts_out,
        sample: samples.join(" "),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_target_bans_every_other_script() {
        let s = banned_scripts("translation", "English", true);
        assert!(s.contains(&CJK) && s.contains(&"cyrillic") && s.contains(&"arabic"));
        assert!(banned_scripts("translation", "English", false).is_empty());
    }

    #[test]
    fn russian_target_keeps_cyrillic() {
        let s = banned_scripts("translation", "Russian", true);
        assert!(!s.contains(&"cyrillic") && s.contains(&CJK));
    }

    #[test]
    fn chinese_target_keeps_cjk() {
        assert!(!banned_scripts("translation", "Chinese (Traditional)", true).contains(&CJK));
        assert!(!banned_scripts("translation", "zh-TW", true).contains(&CJK));
        assert!(is_cjk_target("日本語"));
    }

    #[test]
    fn unknown_target_falls_back_to_cjk_only() {
        assert_eq!(banned_scripts("translation", "Klingon", true), vec![CJK]);
    }

    #[test]
    fn other_requests_are_never_banned() {
        assert!(banned_scripts("qa_scan", "English", true).is_empty());
        assert!(banned_scripts("glossary_other", "English", true).is_empty());
        assert!(!banned_scripts("glossary", "English", true).is_empty());
        assert!(source_whitelisted("glossary") && !source_whitelisted("translation"));
    }

    #[test]
    fn token_masks_see_characters_and_tails() {
        let cjk = script_mask(&[CJK]);
        let (chars, tail) = token_masks("我".as_bytes(), false);
        assert!(banned(chars, tail, cjk));
        // the first two bytes of a three-byte CJK character can only become CJK
        let (chars, tail) = token_masks(&"我".as_bytes()[..2], false);
        assert!(banned(chars, tail, cjk));
        // plain ASCII and Latin text is never banned
        assert_eq!(token_masks(b"hello", false), (0, 0));
        let (chars, tail) = token_masks("é".as_bytes(), false);
        assert!(!banned(chars, tail, cjk));
    }

    #[test]
    fn kaomoji_punctuation_is_let_through_when_allowed() {
        let cjk = script_mask(&[CJK]);
        let (chars, tail) = token_masks("「".as_bytes(), true);
        assert!(!banned(chars, tail, cjk));
        let (chars, tail) = token_masks("「".as_bytes(), false);
        assert!(banned(chars, tail, cjk));
    }

    #[test]
    fn source_characters_are_exempt() {
        let mask = script_mask(&[CJK]);
        let exempt: HashSet<char> = "我".chars().collect();
        let pieces = vec![
            (1u64, "我".as_bytes().to_vec()),
            (2u64, "你".as_bytes().to_vec()),
        ];
        let ids = bias_from_pieces(pieces, mask, 10, false, &exempt);
        assert_eq!(ids, vec![2]);
    }

    #[test]
    fn bias_is_limited_and_lowest_id_first() {
        let mask = script_mask(&[CJK]);
        let pieces = vec![
            (5u64, "我".as_bytes().to_vec()),
            (6u64, "你".as_bytes().to_vec()),
            (7u64, "他".as_bytes().to_vec()),
        ];
        let ids = bias_from_pieces(pieces, mask, 2, false, &HashSet::new());
        assert_eq!(ids, vec![5, 6]);
    }

    #[test]
    fn openai_models_with_logit_bias() {
        assert_eq!(openai_encoding_name("gpt-4o-mini"), Some("o200k_base"));
        assert_eq!(openai_encoding_name("gpt-4-turbo"), Some("cl100k_base"));
        assert_eq!(openai_encoding_name("o3"), None);
        assert_eq!(openai_encoding_name("gpt-5"), None);
    }

    #[test]
    fn server_pieces_decode_as_bytes() {
        assert_eq!(piece_bytes(&json!("<0xE6>"), false), vec![0xE6]);
        assert_eq!(piece_bytes(&json!([230, 136]), false), vec![230, 136]);
        assert_eq!(piece_bytes(&json!("\u{2581}hi"), false), b" hi".to_vec());
        // GPT-2 byte-level spelling of the three bytes of 我
        assert_eq!(piece_bytes(&json!("æĪĳ"), true), "我".as_bytes().to_vec());
    }

    #[test]
    fn hosts() {
        assert_eq!(host_of("https://api.openai.com/v1"), "api.openai.com");
        assert_eq!(host_of("http://127.0.0.1:8080/v1"), "127.0.0.1");
        assert!(is_private_host("192.168.1.5") && is_private_host("localhost"));
        assert!(!is_private_host("api.example.com"));
    }

    #[test]
    fn leak_threshold_and_kept_names() {
        let scripts = [CJK];
        assert!(foreign_script_leak("hello 我你他 world", &scripts, "", false).is_some());
        assert!(foreign_script_leak("hello 我 world", &scripts, "", false).is_none());
        // a short run copied from the source is a kept name
        let text = format!("{} 我你他", "word ".repeat(100));
        assert!(foreign_script_leak(&text, &scripts, "我你他 appears here", false).is_none());
    }

    #[test]
    fn subtitle_inputs_are_not_banned() {
        note_inputs([("b1", "C:/x/film.SRT"), ("b2", "C:/x/book.epub")]);
        assert!(subtitle_books().lock().unwrap().contains("b1"));
        assert!(!subtitle_books().lock().unwrap().contains("b2"));
    }

    #[test]
    fn gguf_vocabularies_ban_their_foreign_tokens() {
        let tokens: Vec<String> = ["the", "\u{2581}cat", "\u{6211}", "\u{4f60}\u{597d}", "<0xE6>", "ok"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let scripts = vec![CJK.to_string()];
        let ids = gguf_ban_ids(&tokens, &scripts, false, "");
        assert!(ids.contains(&2) && ids.contains(&3), "{ids:?}");
        assert!(!ids.contains(&0) && !ids.contains(&1) && !ids.contains(&5));
        // a source character stays allowed
        let ids = gguf_ban_ids(&tokens, &scripts, false, "\u{6211}");
        assert!(!ids.contains(&2), "{ids:?}");
        assert!(gguf_ban_ids(&tokens, &[], false, "").is_empty());
        assert!(is_ollamapull("ollamapull") && !is_ollamapull("ollama"));
    }
}
