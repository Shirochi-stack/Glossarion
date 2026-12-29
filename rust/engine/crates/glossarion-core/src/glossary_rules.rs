//! Glossary settings that decide which entries are sent and which entries are duplicates, read the
//! way Glossarion (PySide6) reads them:
//!
//! - Compression (`compress_glossary_*`): `glossary_compressor.py` / `glossary_matching.py`.
//! - Duplicate detection (`glossary_duplicate_algorithm`, honorifics filter, alias-aware matching):
//!   `duplicate_detection_config.py` and `extract_glossary_from_epub.py` (`skip_duplicate_entries`).
//! - Entry types (`custom_entry_types`, `glossary_entry_type_filter_mode`) and the CJK script filter:
//!   `extract_glossary_from_epub.py`.

use crate::config::ConfigStore;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use unicode_normalization::UnicodeNormalization;

// ─── Entry types ────────────────────────────────────────────────────────────────────────────────

/// `custom_entry_types` (name -> enabled / has_gender). Empty or missing means Glossarion's
/// `DEFAULT_CUSTOM_ENTRY_TYPES`, as `get_custom_entry_types()` returns.
#[derive(Debug, Clone)]
pub struct EntryTypes {
    pub types: BTreeMap<String, (bool, bool)>,
}

impl Default for EntryTypes {
    fn default() -> Self {
        let mut types = BTreeMap::new();
        for (name, gender) in [
            ("character", true),
            ("term", false),
            ("surnames", false),
            ("titles", true),
            ("locations", false),
            ("nicknames", true),
        ] {
            types.insert(name.to_string(), (true, gender));
        }
        Self { types }
    }
}

impl EntryTypes {
    pub fn from_value(v: Option<&Value>) -> Self {
        let Some(obj) = v.and_then(|v| v.as_object()) else {
            return Self::default();
        };
        if obj.is_empty() {
            return Self::default();
        }
        let mut types = BTreeMap::new();
        for (name, cfg) in obj {
            let enabled = cfg.get("enabled").and_then(|b| b.as_bool()).unwrap_or(true);
            let gender = cfg.get("has_gender").and_then(|b| b.as_bool()).unwrap_or(false);
            types.insert(name.clone(), (enabled, gender));
        }
        Self { types }
    }

    pub fn from_config(cfg: &ConfigStore) -> Self {
        Self::from_value(cfg.get("custom_entry_types").ok().flatten().as_ref())
    }

    fn lookup(&self, entry_type: &str) -> Option<(bool, bool)> {
        let t = entry_type.trim();
        self.types.get(t).copied().or_else(|| {
            let lc = t.to_lowercase();
            self.types
                .iter()
                .find(|(k, _)| k.to_lowercase() == lc)
                .map(|(_, v)| *v)
        })
    }

    /// Lower-cased names of the enabled types.
    pub fn enabled(&self) -> Vec<String> {
        self.types
            .iter()
            .filter(|(_, (en, _))| *en)
            .map(|(k, _)| k.trim().to_lowercase())
            .collect()
    }

    /// `_entry_type_has_gender`: the type's `has_gender` flag.
    pub fn has_gender(&self, entry_type: &str) -> bool {
        match self.lookup(entry_type) {
            Some((_, g)) => g,
            None => false,
        }
    }

    /// `entry_type_has_gender`: whether the gender tracker speaks for rows of this type. It knows raw
    /// names only, and a name moved from character to ability keeps its record there. A row without a
    /// type is a character; singular and plural spellings are one type.
    pub fn tracks_gender(&self, entry_type: &str) -> bool {
        let t = match entry_type.trim().to_lowercase() {
            t if t.is_empty() => "character".to_string(),
            t => t,
        };
        let other = t.strip_suffix('s').map_or_else(|| format!("{t}s"), String::from);
        match self.lookup(&t).or_else(|| self.lookup(&other)) {
            Some((_, gender)) => gender,
            None => matches!(t.as_str(), "character" | "characters"),
        }
    }

    /// `_entry_type_has_active_gender`: an enabled type with gender.
    pub fn has_active_gender(&self, entry_type: &str) -> bool {
        matches!(self.lookup(entry_type), Some((true, true)))
    }

    /// `_entry_type_is_active`: enabled; an unknown type counts when it is character / term(s).
    pub fn is_active(&self, entry_type: &str) -> bool {
        match self.lookup(entry_type) {
            Some((en, _)) => en,
            None => matches!(
                entry_type.trim().to_lowercase().as_str(),
                "character" | "term" | "terms"
            ),
        }
    }

    /// The matcher's "gender-enabled entry": its type has gender on, or the row carries a gender
    /// (`is_gender_entry_type`). Section names are plural (CHARACTERS) and rows singular, so both
    /// spellings are tried.
    pub fn is_gender_entry(&self, entry_type: &str, gender: &str) -> bool {
        if !gender.trim().is_empty() {
            return true;
        }
        let t = entry_type.trim().to_lowercase();
        if self.has_gender(&t) {
            return true;
        }
        let alt = if let Some(s) = t.strip_suffix('s') {
            s.to_string()
        } else {
            format!("{t}s")
        };
        self.has_gender(&alt)
    }
}

/// `_normalize_entry_type`: map a plural / possessive / -ies spelling onto an enabled type.
pub fn normalize_entry_type(entry_type: &str, enabled: &[String]) -> String {
    let has = |s: &str| enabled.iter().any(|e| e == s);
    if entry_type.is_empty() || has(entry_type) {
        return entry_type.to_string();
    }
    let cleaned = entry_type.replace("'s", "").replace("\u{2019}s", "");
    if has(&cleaned) {
        return cleaned;
    }
    if let Some(singular) = cleaned.strip_suffix('s') {
        if !singular.is_empty() && has(singular) {
            return singular.to_string();
        }
    }
    if let Some(stem) = cleaned.strip_suffix("ies") {
        let y = format!("{stem}y");
        if has(&y) {
            return y;
        }
    }
    let plural = format!("{cleaned}s");
    if has(&plural) {
        return plural;
    }
    if let Some(stem) = cleaned.strip_suffix('y') {
        let ies = format!("{stem}ies");
        if has(&ies) {
            return ies;
        }
    }
    let ies = format!("{cleaned}ies");
    if has(&ies) {
        return ies;
    }
    entry_type.to_string()
}

/// `_is_entry_type_accepted` with `glossary_entry_type_filter_mode` (strict / loose / none).
pub fn entry_type_accepted(mode: &str, entry_type: &str, enabled: &[String]) -> bool {
    let mode = mode.trim().to_lowercase();
    if mode == "none" || mode.is_empty() {
        return true;
    }
    let t = entry_type.trim().to_lowercase();
    if mode == "strict" {
        return enabled.iter().any(|e| *e == t);
    }
    let n = normalize_entry_type(&t, enabled);
    enabled.iter().any(|e| *e == n)
}

// ─── CJK script filter ──────────────────────────────────────────────────────────────────────────

/// `_contains_cjk`.
pub fn contains_cjk(s: &str) -> bool {
    s.chars().any(is_cjk_char)
}

fn is_cjk_char(ch: char) -> bool {
    matches!(ch as u32,
        0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F | 0x4E00..=0x9FFF
        | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0xF900..=0xFAFF | 0x3040..=0x309F
        | 0x30A0..=0x30FF)
}

/// `_is_known_non_cjk_output_language`: the CJK filter only fires for these output languages.
pub fn is_known_non_cjk_language(lang: &str) -> bool {
    const KNOWN: &[&str] = &[
        "english", "spanish", "french", "german", "italian", "portuguese", "dutch", "russian",
        "polish", "swedish", "norwegian", "danish", "finnish", "czech", "hungarian", "romanian",
        "turkish", "greek", "arabic", "hebrew", "hindi", "thai", "vietnamese", "bahasa indonesia",
        "indonesian", "malay", "tagalog", "filipino", "ukrainian", "bulgarian", "croatian",
        "serbian", "slovak", "slovenian", "latvian", "lithuanian", "estonian", "persian", "farsi",
        "urdu", "bengali", "marathi", "punjabi", "gujarati", "tamil", "telugu", "kannada",
        "malayalam", "swahili", "amharic", "hausa", "yoruba", "zulu", "catalan", "galician",
        "basque", "icelandic", "albanian", "macedonian", "georgian", "armenian", "azerbaijani",
        "kazakh", "uzbek", "mongolian", "nepali", "sinhala", "burmese", "khmer", "lao",
        "afrikaans", "brazilian portuguese", "latin american spanish",
    ];
    let l = lang.trim().to_lowercase();
    KNOWN.contains(&l.as_str())
}

/// `_detect_dominant_script_glossary` + `_glossary_script_is_cjk`: hanzi, kana or hangul is the most
/// used script of the first `max_chars` characters.
pub fn sample_is_cjk(sample: &str, max_chars: usize) -> bool {
    let (mut han, mut kana, mut hangul, mut cyrillic, mut arabic, mut latin) = (0usize, 0, 0, 0, 0, 0);
    for ch in sample.chars().take(max_chars) {
        match ch as u32 {
            0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF => han += 1,
            0x3040..=0x30FF => kana += 1,
            0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F => hangul += 1,
            0x0400..=0x052F => cyrillic += 1,
            0x0600..=0x06FF | 0x0750..=0x077F => arabic += 1,
            0x41..=0x5A | 0x61..=0x7A | 0xC0..=0x24F => latin += 1,
            _ => {}
        }
    }
    let cjk = han.max(kana).max(hangul);
    cjk > 0 && cjk >= cyrillic.max(arabic).max(latin)
}

/// `_is_cjk_source_detected` by the first 50 raw names.
pub fn names_are_cjk<'a>(names: impl Iterator<Item = &'a str>) -> bool {
    sample_is_cjk(&names.take(50).collect::<Vec<_>>().join(" "), 10_000)
}

/// `_glossary_cjk_filter_active`: "Filter CJK script entries" is on and the output language is a
/// known non-CJK one.
pub fn cjk_filter_active(cfg: &ConfigStore) -> bool {
    cfg.get_bool_any(&["glossary_cjk_script_filter"], false)
        && is_known_non_cjk_language(&cfg.get_str("output_language").unwrap_or_else(|| "English".into()))
}

/// "Filter CJK script entries": the reason an entry is rejected, or None to keep it.
/// `cjk_source` = the source was detected as CJK. A `book` entry (the book title) always stays.
pub fn cjk_filter_reject(
    entry_type: &str,
    raw: &str,
    translated: &str,
    cjk_source: bool,
) -> Option<&'static str> {
    if entry_type.trim().eq_ignore_ascii_case("book") {
        return None;
    }
    let raw = raw.trim();
    let tr = translated.trim();
    if !tr.is_empty() && contains_cjk(tr) {
        return Some("CJK in translated name");
    }
    if !raw.is_empty() && cjk_source && !contains_cjk(raw) {
        return Some("no CJK in raw name");
    }
    None
}

// ─── Duplicate detection ────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DupAlgo {
    Basic,
    TokenSort,
    Partial,
    JaroWinkler,
}

/// `get_duplicate_detection_config()` for `glossary_duplicate_algorithm`.
#[derive(Debug, Clone)]
pub struct DuplicateConfig {
    pub mode: String,
    pub algorithms: Vec<DupAlgo>,
    pub threshold: f64,
    pub partial_weight: f64,
    /// `glossary_partial_ratio_gender_only`: the partial matcher only compares two entries whose
    /// types are both active types with a gender column (these entry types).
    pub partial_gender_only_types: Option<Vec<crate::glossary_output::EntryTypeConfig>>,
}

/// Glossarion's default "Partial ratio weight" (`GLOSSARY_PARTIAL_RATIO_WEIGHT`).
pub const DEFAULT_PARTIAL_RATIO_WEIGHT: f64 = 0.45;

impl DuplicateConfig {
    pub fn new(mode: &str, base_threshold: f64, partial_weight: f64) -> Self {
        use DupAlgo::*;
        let mode = mode.trim().to_lowercase();
        let (algorithms, threshold, mode) = match mode.as_str() {
            "strict" => (vec![Basic], base_threshold.max(0.95), "strict"),
            "balanced" => (vec![TokenSort, Partial], base_threshold, "balanced"),
            "aggressive" => (
                vec![Basic, TokenSort, Partial, JaroWinkler],
                base_threshold.min(0.80),
                "aggressive",
            ),
            "basic" => (vec![Basic], base_threshold, "basic"),
            _ => (vec![Basic, TokenSort, Partial, JaroWinkler], base_threshold, "auto"),
        };
        let partial_weight = partial_weight.clamp(0.0, 1.0);
        let mut algorithms: Vec<DupAlgo> = algorithms;
        if partial_weight <= 0.0 {
            algorithms.retain(|a| *a != Partial);
        }
        if algorithms.is_empty() {
            algorithms.push(Basic);
        }
        Self {
            mode: mode.to_string(),
            algorithms,
            threshold,
            partial_weight,
            partial_gender_only_types: None,
        }
    }

    pub fn from_config(cfg: &ConfigStore, base_threshold: f64) -> Self {
        let mode = cfg
            .get_str("glossary_duplicate_algorithm")
            .unwrap_or_else(|| "auto".into());
        // "Partial ratio weight" (`glossary_partial_ratio_weight`, 0 turns the matcher off) and
        // "Partial ratio for gendered types only" (`glossary_partial_ratio_gender_only`).
        let opts = crate::glossary_output::DedupOptions::from_config(cfg);
        let mut out = Self::new(&mode, base_threshold, opts.partial_ratio_weight);
        if opts.partial_ratio_gender_only {
            out.partial_gender_only_types = Some(opts.entry_types);
        }
        out
    }

    /// [`Self::similarity`] for two entries of these types: with the gender-only setting on, the
    /// partial matcher is left out unless both types have a gender column.
    pub fn similarity_for_types(&self, a: &str, b: &str, type_a: &str, type_b: &str) -> f64 {
        if let Some(types) = &self.partial_gender_only_types {
            use crate::glossary_output::entry_type_has_active_gender;
            if self.algorithms.contains(&DupAlgo::Partial)
                && !(entry_type_has_active_gender(types, type_a) && entry_type_has_active_gender(types, type_b))
            {
                let mut without = self.clone();
                without.partial_gender_only_types = None;
                without.algorithms.retain(|x| *x != DupAlgo::Partial);
                if without.algorithms.is_empty() {
                    without.algorithms.push(DupAlgo::Basic);
                }
                return without.similarity(a, b);
            }
        }
        self.similarity(a, b)
    }

    /// `calculate_similarity_with_config`: the best score of the configured algorithms.
    pub fn similarity(&self, a: &str, b: &str) -> f64 {
        if a.is_empty() || b.is_empty() {
            return 0.0;
        }
        let (a, b) = (&a.nfc().collect::<String>(), &b.nfc().collect::<String>());
        let al = a.to_lowercase();
        let bl = b.to_lowercase();
        if al == bl {
            return 1.0;
        }
        let mut best: f64 = 0.0;
        for algo in &self.algorithms {
            let s = match algo {
                DupAlgo::Basic => fuzz_ratio(&al, &bl),
                DupAlgo::TokenSort => token_sort_ratio(&al, &bl),
                DupAlgo::Partial => partial_ratio(&al, &bl) * self.partial_weight,
                DupAlgo::JaroWinkler => jaro_winkler(a, b),
            };
            best = best.max(s);
        }
        best
    }
}

/// A string to compare with many others: bit-parallel LCS (Hyyrö) while it has at most 64 characters.
pub(crate) struct CharPattern {
    chars: Vec<char>,
    /// Open addressing, at most half full: a character and the positions it is at.
    bits: Option<Box<[(u32, u64); 128]>>,
}

impl CharPattern {
    pub(crate) fn new(chars: &[char]) -> Self {
        let bits = (chars.len() <= 64).then(|| {
            let mut table = Box::new([(u32::MAX, 0u64); 128]);
            for (i, c) in chars.iter().enumerate() {
                let at = Self::slot(&table, *c as u32);
                table[at].0 = *c as u32;
                table[at].1 |= 1 << i;
            }
            table
        });
        Self { chars: chars.to_vec(), bits }
    }

    fn slot(table: &[(u32, u64); 128], c: u32) -> usize {
        let mut at = (c.wrapping_mul(0x9E37_79B1) >> 25) as usize;
        while table[at].0 != c && table[at].0 != u32::MAX {
            at = (at + 1) & 127;
        }
        at
    }

    pub(crate) fn len(&self) -> usize {
        self.chars.len()
    }

    /// The length of the longest common subsequence.
    pub(crate) fn lcs(&self, other: &[char]) -> usize {
        let Some(table) = &self.bits else {
            return if other.len() <= 64 { CharPattern::new(other).lcs(&self.chars) } else { lcs_len(&self.chars, other) };
        };
        let mut s = u64::MAX;
        for c in other {
            let u = s & table[Self::slot(table, *c as u32)].1;
            s = s.wrapping_add(u) | (s - u);
        }
        (!s).count_ones() as usize
    }
}

fn lcs_len(a: &[char], b: &[char]) -> usize {
    let mut prev = vec![0usize; b.len() + 1];
    let mut cur = vec![0usize; b.len() + 1];
    for &ca in a {
        for (j, &cb) in b.iter().enumerate() {
            cur[j + 1] = if ca == cb { prev[j] + 1 } else { prev[j + 1].max(cur[j]) };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// RapidFuzz's Indel similarity for two strings of together `total` characters, as a fraction and as
/// the percentage `fuzz.ratio` returns (computed in its order, so that equal scores stay equal).
pub(crate) fn percent(lcs: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (1.0, 100.0);
    }
    let fraction = 1.0 - (total - 2 * lcs) as f64 / total as f64;
    (fraction, fraction * 100.0)
}

/// `fuzz.ratio` / 100.
pub(crate) fn ratio_chars(a: &[char], b: &[char]) -> f64 {
    percent(CharPattern::new(a).lcs(b), a.len() + b.len()).1 / 100.0
}

/// RapidFuzz `fuzz.ratio` / 100 (normalized Indel similarity).
pub fn fuzz_ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    ratio_chars(&a, &b)
}

/// The words of a string in order, joined with one space.
pub(crate) fn sorted_words(s: &str) -> String {
    let mut words: Vec<&str> = s.split(crate::py_text::is_space).filter(|w| !w.is_empty()).collect();
    words.sort_unstable();
    words.join(" ")
}

/// RapidFuzz `fuzz.token_sort_ratio` / 100.
pub fn token_sort_ratio(a: &str, b: &str) -> f64 {
    fuzz_ratio(&sorted_words(a), &sorted_words(b))
}

/// RapidFuzz `fuzz.partial_ratio` / 100: the best ratio of the shorter string against every
/// window (and edge window) of the longer one; two strings of one length are tried both ways.
pub fn partial_ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    partial_ratio_chars(&a, &b)
}

pub(crate) fn partial_ratio_chars(a: &[char], b: &[char]) -> f64 {
    fn windows(short: &[char], long: &[char]) -> f64 {
        let (m, n) = (short.len(), long.len());
        let pattern = CharPattern::new(short);
        let ratio = |w: &[char]| percent(pattern.lcs(w), m + w.len()).1;
        let whole = long.windows(m).map(ratio);
        let edges = (1..m).flat_map(|k| [ratio(&long[..k]), ratio(&long[n - k..])]);
        whole.chain(edges).fold(0.0, f64::max) / 100.0
    }
    if a.is_empty() || b.is_empty() {
        return if a.len() == b.len() { 1.0 } else { 0.0 };
    }
    match a.len().cmp(&b.len()) {
        std::cmp::Ordering::Less => windows(a, b),
        std::cmp::Ordering::Greater => windows(b, a),
        std::cmp::Ordering::Equal => windows(a, b).max(windows(b, a)),
    }
}

/// A string as jellyfish compares it: a combining mark or joiner belongs to the character before it.
fn graphemes(s: &str) -> Vec<&str> {
    let joins = |c: char| unicode_normalization::char::is_combining_mark(c) || matches!(c, '\u{200C}' | '\u{200D}');
    let mut starts: Vec<usize> =
        s.char_indices().filter(|(i, c)| *i == 0 || !joins(*c)).map(|(i, _)| i).collect();
    starts.push(s.len());
    starts.windows(2).map(|w| &s[w[0]..w[1]]).collect()
}

/// Jaro-Winkler similarity (jellyfish: prefix scale 0.1, at most 4 prefix characters, the boost
/// only above 0.7).
pub fn jaro_winkler(a: &str, b: &str) -> f64 {
    let (a, b) = (graphemes(a), graphemes(b));
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let range = (a.len().max(b.len()) / 2).saturating_sub(1);
    let mut a_flags = vec![false; a.len()];
    let mut b_flags = vec![false; b.len()];
    let mut common = 0usize;
    for (i, ca) in a.iter().enumerate() {
        let lo = i.saturating_sub(range);
        let hi = (i + range + 1).min(b.len());
        for j in lo..hi {
            if !b_flags[j] && b[j] == *ca {
                a_flags[i] = true;
                b_flags[j] = true;
                common += 1;
                break;
            }
        }
    }
    if common == 0 {
        return 0.0;
    }
    let mut trans = 0usize;
    let mut k = 0usize;
    for (i, ca) in a.iter().enumerate() {
        if a_flags[i] {
            while !b_flags[k] {
                k += 1;
            }
            if *ca != b[k] {
                trans += 1;
            }
            k += 1;
        }
    }
    let c = common as f64;
    let jaro = (c / a.len() as f64 + c / b.len() as f64 + (c - (trans / 2) as f64) / c) / 3.0;
    if jaro <= 0.7 {
        return jaro;
    }
    let prefix = a.iter().zip(b.iter()).take(4).take_while(|(x, y)| x == y).count();
    jaro + prefix as f64 * 0.1 * (1.0 - jaro)
}

/// `_alias_raw_key`: honorific-free, casefolded, without spaces / dashes / dots / middle dots.
pub fn alias_raw_key(value_without_honorific: &str) -> String {
    crate::py_text::nfc_casefold(value_without_honorific)
        .chars()
        .filter(|c| {
            !crate::py_text::is_space(*c)
                && !matches!(c, '-' | '_' | '.' | '\'' | '\u{2019}' | '\u{00B7}' | '\u{30FB}')
        })
        .collect()
}

/// `_raw_alias_relation` on two alias keys: which one is the shorter alias and whether it is the
/// longer name's start (`prefix`) or end (`suffix`). `None` when they are not given-name /
/// full-name aliases.
pub fn alias_relation(a_key: &str, b_key: &str) -> Option<(bool, &'static str)> {
    if a_key.is_empty() || b_key.is_empty() || a_key == b_key {
        return None;
    }
    let a_short = a_key.chars().count() < b_key.chars().count();
    let (short, long) = if a_short { (a_key, b_key) } else { (b_key, a_key) };
    let min_len = if short.is_ascii() { 4 } else { 2 };
    if short.chars().count() < min_len {
        return None;
    }
    let pos = if long.ends_with(short) {
        "suffix"
    } else if long.starts_with(short) {
        "prefix"
    } else {
        return None;
    };
    Some((a_short, pos))
}

/// `_translation_similarity`: ratio of the ASCII-alphanumeric, casefolded translations.
pub fn translation_similarity(a: &str, b: &str) -> f64 {
    let norm = |s: &str| {
        crate::py_text::casefold(s)
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect::<String>()
    };
    let (a, b) = (norm(a), norm(b));
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    if a == b {
        return 1.0;
    }
    fuzz_ratio(&a, &b)
}

/// `_align_alias_variant_translation` for the shorter entry: the translation it should get from
/// the longer entry's translation, or None to leave it.
pub fn aligned_alias_translation(
    short_translation: &str,
    long_translation: &str,
    position: &str,
) -> Option<String> {
    let parts: Vec<&str> = long_translation.split_whitespace().collect();
    if parts.len() < 2 {
        return None;
    }
    let alias = match position {
        "suffix" => parts[1..].join(" "),
        "prefix" => parts[..parts.len() - 1].join(" "),
        _ => return None,
    };
    let alias = alias.trim().to_string();
    if alias.is_empty() {
        return None;
    }
    let short = short_translation.trim();
    if !short.is_empty() && translation_similarity(short, &alias) < 0.60 {
        return None;
    }
    if short == alias {
        return None;
    }
    Some(alias)
}

// ─── Compression (which entries are sent) ───────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchEngine {
    /// Precise Term Matching (Glossarion's tiered matcher).
    New,
    /// Legacy decides; both run and their disagreements are logged.
    Shadow,
    /// Plain substring matching.
    Legacy,
}

/// Which entries Precise Term Matching requires whole (`parse_strict_scope`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StrictScope {
    All,
    Gender,
    Custom(HashSet<String>),
    None,
}

pub fn parse_strict_scope(mode: &str, custom: &[String]) -> StrictScope {
    let m = mode.trim().to_lowercase().replace(' ', "_");
    let m = match m.as_str() {
        "characters" | "character" | "gendered" | "gender_entries" => "gender",
        "all_fields" | "everything" | "" => "all",
        "off" => "none",
        other => other,
    };
    let mut allowed = HashSet::new();
    for item in custom {
        let name = item.trim().to_lowercase();
        if name.is_empty() {
            continue;
        }
        let alt = match name.strip_suffix('s') {
            Some(s) => s.to_string(),
            None => format!("{name}s"),
        };
        allowed.insert(name);
        allowed.insert(alt);
    }
    match m {
        "gender" => StrictScope::Gender,
        "none" => StrictScope::None,
        "custom" if !allowed.is_empty() => StrictScope::Custom(allowed),
        _ => StrictScope::All,
    }
}

impl StrictScope {
    /// `in_strict_scope`: must this entry appear as a whole term?
    pub fn covers(&self, entry_type: &str, is_gender_entry: bool) -> bool {
        match self {
            StrictScope::All => true,
            StrictScope::None => false,
            StrictScope::Custom(set) => set.contains(&entry_type.trim().to_lowercase()),
            StrictScope::Gender => is_gender_entry,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            StrictScope::All => "all",
            StrictScope::Gender => "gender",
            StrictScope::Custom(_) => "custom",
            StrictScope::None => "none",
        }
    }
}

/// The compression settings of one request.
#[derive(Debug, Clone)]
pub struct CompressionSettings {
    /// `compress_glossary_prompt`: only entries that appear in the source are sent.
    pub compress: bool,
    pub engine: MatchEngine,
    pub scope: StrictScope,
    /// `compress_glossary_consider_translated_column`.
    pub consider_translated: bool,
    /// `unified_glossary_exclude_gender_entries`: another novel's 루나 may be another gender.
    pub unified_exclude_gender: bool,
    /// A glossary in no known format is searched line by line for names (Off and Manual Glossary Only);
    /// in the automatic modes it is sent as it is (`_should_use_raw_name_fallback`).
    pub free_text_scan: bool,
    pub types: EntryTypes,
}

impl Default for CompressionSettings {
    fn default() -> Self {
        Self {
            compress: true,
            engine: MatchEngine::New,
            scope: StrictScope::All,
            consider_translated: false,
            unified_exclude_gender: true,
            free_text_scan: true,
            types: EntryTypes::default(),
        }
    }
}

impl CompressionSettings {
    pub fn from_config(cfg: &ConfigStore) -> Self {
        let precise = cfg.get_bool_any(&["compress_glossary_precise_matching"], true);
        let shadow = cfg.get_bool_any(&["compress_glossary_shadow_log"], false);
        let engine = if precise {
            MatchEngine::New
        } else if shadow {
            MatchEngine::Shadow
        } else {
            MatchEngine::Legacy
        };
        let mode = cfg
            .get_str("compress_glossary_strict_matching_mode")
            .unwrap_or_else(|| "all".into());
        let custom: Vec<String> = match cfg
            .get("compress_glossary_strict_matching_custom_types")
            .ok()
            .flatten()
        {
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect(),
            Some(Value::String(s)) => {
                let s = s.trim();
                if s.starts_with('[') {
                    serde_json::from_str::<Vec<String>>(s).unwrap_or_default()
                } else {
                    s.split(',').map(String::from).collect()
                }
            }
            _ => Vec::new(),
        };
        Self {
            compress: cfg.get_bool_any(&["compress_glossary_prompt"], true),
            engine,
            scope: parse_strict_scope(&mode, &custom),
            consider_translated: cfg
                .get_bool_any(&["compress_glossary_consider_translated_column"], false),
            unified_exclude_gender: cfg
                .get_bool_any(&["unified_glossary_exclude_gender_entries"], true),
            free_text_scan: matches!(
                auto_glossary_mode(cfg).unwrap_or_default().trim().to_lowercase().as_str(),
                "" | "off" | "off_no_automap" | "off_fuzzy"
            ),
            types: EntryTypes::from_config(cfg),
        }
    }
}

/// `legacy_text_contains_term`: substring in every script, plus a whitespace-token fallback whose
/// minimum token length drops to 1 for gender-enabled entries.
pub fn legacy_text_contains_term(text: &str, term: &str, is_character: bool) -> bool {
    if term.is_empty() || text.is_empty() {
        return false;
    }
    if text.contains(term) {
        return true;
    }
    let min_len = if is_character { 1 } else { 2 };
    if term.contains(' ') {
        for token in term.split_whitespace() {
            if token.chars().count() >= min_len && text.contains(token) {
                return true;
            }
        }
    }
    false
}

/// Where "Log Match Differences" writes: `<logs>/glossary_match_shadow/<run>.jsonl`.
pub fn shadow_log_file(logs_dir: Option<&std::path::Path>) -> PathBuf {
    static RUN_ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let run = RUN_ID.get_or_init(|| chrono::Utc::now().format("%Y%m%d-%H%M%S").to_string());
    let base = logs_dir
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("logs"));
    base.join("glossary_match_shadow").join(format!("{run}.jsonl"))
}

/// `auto_glossary_mode`, falling back on the older `enable_auto_glossary` switch when the mode
/// was never saved (Glossarion's migration: on -> "minimal", off -> "off").
pub fn auto_glossary_mode(cfg: &ConfigStore) -> Option<String> {
    if let Some(mode) = cfg
        .get_str("auto_glossary_mode")
        .filter(|m| !m.trim().is_empty())
    {
        return Some(mode);
    }
    let legacy = cfg.get("enable_auto_glossary").ok().flatten()?;
    let on = legacy
        .as_bool()
        .or_else(|| legacy.as_str().map(|s| matches!(s.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on")))
        .unwrap_or(false);
    Some(if on { "minimal" } else { "off" }.to_string())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_algorithms_follow_the_presets() {
        let strict = DuplicateConfig::new("strict", 0.9, DEFAULT_PARTIAL_RATIO_WEIGHT);
        assert_eq!(strict.algorithms, vec![DupAlgo::Basic]);
        assert!((strict.threshold - 0.95).abs() < 1e-9);
        let aggressive = DuplicateConfig::new("aggressive", 0.9, DEFAULT_PARTIAL_RATIO_WEIGHT);
        assert!((aggressive.threshold - 0.80).abs() < 1e-9);
        assert_eq!(aggressive.algorithms.len(), 4);
        let balanced = DuplicateConfig::new("balanced", 0.9, DEFAULT_PARTIAL_RATIO_WEIGHT);
        assert_eq!(balanced.algorithms, vec![DupAlgo::TokenSort, DupAlgo::Partial]);
        assert_eq!(DuplicateConfig::new("bogus", 0.9, 0.45).mode, "auto");

        // Word order: token sort sees "Park Ji-sung" and "Ji-sung Park" as one name, basic does not.
        let basic = DuplicateConfig::new("basic", 0.9, DEFAULT_PARTIAL_RATIO_WEIGHT);
        assert!(basic.similarity("Park Ji-sung", "Ji-sung Park") < 0.9);
        assert!(balanced.similarity("Park Ji-sung", "Ji-sung Park") >= 0.99);
    }

    #[test]
    fn similarity_primitives_match_rapidfuzz_and_jellyfish() {
        assert!((fuzz_ratio("kitten", "sitting") - 0.6153846).abs() < 1e-6);
        assert!((partial_ratio("abc", "xxabcxx") - 1.0).abs() < 1e-9);
        assert!((jaro_winkler("MARTHA", "MARHTA") - 0.9611111).abs() < 1e-6);
        assert!((jaro_winkler("DIXON", "DICKSONX") - 0.8133333).abs() < 1e-6);
    }

    #[test]
    fn entry_type_filter_modes() {
        let enabled = EntryTypes::default().enabled();
        assert!(entry_type_accepted("none", "whatever", &enabled));
        assert!(entry_type_accepted("loose", "characters", &enabled));
        assert!(!entry_type_accepted("strict", "terms", &enabled));
        assert!(entry_type_accepted("strict", "term", &enabled));
        assert!(!entry_type_accepted("loose", "wait but", &enabled));
        assert_eq!(normalize_entry_type("abilities", &["ability".into()]), "ability");
    }

    #[test]
    fn cjk_filter_rules() {
        assert_eq!(
            cjk_filter_reject("character", "김상현", "김상현", true),
            Some("CJK in translated name")
        );
        assert_eq!(
            cjk_filter_reject("term", "Mana", "Mana", true),
            Some("no CJK in raw name")
        );
        assert_eq!(cjk_filter_reject("character", "김상현", "Kim Sang-hyun", true), None);
        assert_eq!(cjk_filter_reject("book", "책", "책", true), None);
        assert!(is_known_non_cjk_language("English"));
        assert!(!is_known_non_cjk_language("Japanese"));
    }

    #[test]
    fn strict_scope_parsing() {
        assert_eq!(parse_strict_scope("characters", &[]), StrictScope::Gender);
        assert_eq!(parse_strict_scope("custom", &[]), StrictScope::All);
        let s = parse_strict_scope("custom", &["Locations".into()]);
        assert!(s.covers("location", false));
        assert!(!s.covers("term", false));
        assert!(!parse_strict_scope("off", &[]).covers("term", true));
    }

    #[test]
    fn auto_glossary_mode_falls_back_on_enable_auto_glossary() {
        let cfg = ConfigStore::new(crate::db::Db::open_in_memory().unwrap());
        assert_eq!(auto_glossary_mode(&cfg), None);
        let mut m = serde_json::Map::new();
        m.insert("enable_auto_glossary".into(), serde_json::json!(true));
        cfg.patch(&m).unwrap();
        assert_eq!(auto_glossary_mode(&cfg).as_deref(), Some("minimal"));
        m.insert("auto_glossary_mode".into(), serde_json::json!("full"));
        cfg.patch(&m).unwrap();
        assert_eq!(auto_glossary_mode(&cfg).as_deref(), Some("full"));
    }

    #[test]
    fn legacy_matcher_is_substring_with_token_fallback() {
        // The token fallback is what rescues a spaced name written run together.
        assert!(legacy_text_contains_term("미샤랄토스가 왔다", "미샤 랄토스", false));
        assert!(!legacy_text_contains_term("랄가 왔다", "미샤 랄토스", false));
        assert!(legacy_text_contains_term("미샤가 왔다", "미샤 랄토스", false));
        assert!(legacy_text_contains_term("미 왔다", "미 랄토스", true));
        assert!(!legacy_text_contains_term("미 왔다", "미 랄토스", false));
    }

    #[test]
    fn alias_relations() {
        assert_eq!(alias_relation("상현", "김상현"), Some((true, "suffix")));
        assert_eq!(alias_relation("kimsanghyun", "kim"), None);
        assert_eq!(
            aligned_alias_translation("Sanghyeon", "Kim Sang-hyun", "suffix"),
            Some("Sang-hyun".into())
        );
        assert_eq!(aligned_alias_translation("Dragon", "Kim Sang-hyun", "suffix"), None);
    }
}
