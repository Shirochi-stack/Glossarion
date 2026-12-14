//! AI Hunter duplicate detection and the Custom-mode duplicate pass.
//!
//! Ports `src/ai_hunter_enhanced.py` (`_preprocess_text`, `_extract_text_features`, the six
//! similarity methods, `_evaluate_duplicate`) and a faithful `difflib.SequenceMatcher.ratio()`.
//! Every threshold, weight and mode comes from the `ai_hunter_config.*` /
//! `qa_scanner_settings.custom_mode_settings.*` settings; the defaults below are the Python ones.

use regex::Regex;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// difflib.SequenceMatcher(None, a, b).ratio()
// ---------------------------------------------------------------------------

/// Port of `SequenceMatcher(None, a, b).ratio()` including the autojunk heuristic (`len(b) >= 200`).
pub fn sequence_ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    let matches = matching_size(&a, &b);
    2.0 * matches as f64 / total as f64
}

fn matching_size(a: &[char], b: &[char]) -> usize {
    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (j, c) in b.iter().enumerate() {
        b2j.entry(*c).or_default().push(j);
    }
    let n = b.len();
    if n >= 200 {
        let ntest = n / 100 + 1;
        b2j.retain(|_, v| v.len() <= ntest);
    }

    let mut total = 0usize;
    let mut queue: Vec<(usize, usize, usize, usize)> = vec![(0, a.len(), 0, b.len())];
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = longest_match(a, b, &b2j, alo, ahi, blo, bhi);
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

fn longest_match(
    a: &[char],
    b: &[char],
    b2j: &HashMap<char, Vec<usize>>,
    alo: usize,
    ahi: usize,
    blo: usize,
    bhi: usize,
) -> (usize, usize, usize) {
    let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0usize);
    let mut j2len: HashMap<usize, usize> = HashMap::new();
    for i in alo..ahi {
        let mut newj2len: HashMap<usize, usize> = HashMap::new();
        if let Some(js) = b2j.get(&a[i]) {
            for &j in js {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let prev = if j > 0 {
                    j2len.get(&(j - 1)).copied().unwrap_or(0)
                } else {
                    0
                };
                let k = prev + 1;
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
    // Extend the match over elements that autojunk dropped (no explicit junk is used).
    while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
        besti -= 1;
        bestj -= 1;
        bestsize += 1;
    }
    while besti + bestsize < ahi
        && bestj + bestsize < bhi
        && a[besti + bestsize] == b[bestj + bestsize]
    {
        bestsize += 1;
    }
    (besti, bestj, bestsize)
}

fn slice_chars(s: &str, start: usize, end: usize) -> String {
    s.chars().skip(start).take(end.saturating_sub(start)).collect()
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

pub const METHODS: [&str; 6] = ["exact", "text", "semantic", "structural", "character", "pattern"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectionMode {
    SingleMethod,
    MultiMethod,
    WeightedAverage,
}

#[derive(Debug, Clone)]
pub struct AiHunterConfig {
    pub enabled: bool,
    pub sample_size: usize,
    /// Percent values, as stored by Python (`exact` 90 ...).
    pub thresholds: HashMap<String, f64>,
    pub weights: HashMap<String, f64>,
    pub detection_mode: DetectionMode,
    pub methods_required: usize,
    pub min_methods: Vec<String>,
    pub remove_html_spacing: bool,
    pub normalize_unicode: bool,
    pub ignore_case: bool,
    pub remove_extra_whitespace: bool,
    pub min_text_length: usize,
    pub max_length_ratio: f64,
    pub min_length_ratio: f64,
    pub lookback: usize,
    pub max_workers: usize,
    /// `language_detection.*`: flag a chapter whose non-target-language letters reach
    /// `lang_threshold` (`_check_non_target_language`).
    pub lang_detection_enabled: bool,
    pub target_language: String,
    pub lang_threshold: usize,
    /// `language_detection.languages.<name>`: the language codes of each language name. A target
    /// language given as one of these codes counts as that language.
    pub languages: Vec<(String, Vec<String>)>,
    /// `retry_attempts`: how many times a chapter found to be a duplicate is translated again.
    pub retry_attempts: usize,
    /// `disable_temperature_change`: keep the temperature on duplicate retries.
    pub disable_temperature_change: bool,
}

/// `language_detection.languages` defaults (`default_ai_hunter_config`).
pub const DEFAULT_LANGUAGES: [(&str, &[&str]); 21] = [
    ("english", &["en"]),
    ("japanese", &["ja", "jp"]),
    ("korean", &["ko", "kr"]),
    ("chinese", &["zh", "zh-cn", "zh-tw"]),
    ("spanish", &["es"]),
    ("french", &["fr"]),
    ("german", &["de"]),
    ("russian", &["ru"]),
    ("arabic", &["ar"]),
    ("hindi", &["hi"]),
    ("portuguese", &["pt"]),
    ("italian", &["it"]),
    ("dutch", &["nl"]),
    ("thai", &["th"]),
    ("vietnamese", &["vi"]),
    ("turkish", &["tr"]),
    ("polish", &["pl"]),
    ("swedish", &["sv"]),
    ("danish", &["da"]),
    ("norwegian", &["no"]),
    ("finnish", &["fi"]),
];

impl Default for AiHunterConfig {
    fn default() -> Self {
        let th = [
            ("exact", 90.0),
            ("text", 35.0),
            ("semantic", 85.0),
            ("structural", 85.0),
            ("character", 90.0),
            ("pattern", 80.0),
        ];
        let w = [
            ("exact", 1.5),
            ("text", 1.2),
            ("semantic", 1.0),
            ("structural", 1.0),
            ("character", 0.8),
            ("pattern", 0.8),
        ];
        Self {
            enabled: true,
            sample_size: 3000,
            thresholds: th.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            weights: w.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
            detection_mode: DetectionMode::WeightedAverage,
            methods_required: 3,
            min_methods: vec!["semantic".into(), "structural".into()],
            remove_html_spacing: true,
            normalize_unicode: true,
            ignore_case: true,
            remove_extra_whitespace: true,
            min_text_length: 500,
            max_length_ratio: 1.3,
            min_length_ratio: 0.7,
            lookback: 5,
            max_workers: 0,
            lang_detection_enabled: false,
            target_language: "english".into(),
            lang_threshold: 500,
            languages: DEFAULT_LANGUAGES
                .iter()
                .map(|(n, codes)| (n.to_string(), codes.iter().map(|c| c.to_string()).collect()))
                .collect(),
            retry_attempts: 6,
            disable_temperature_change: false,
        }
    }
}

pub(crate) fn val_f64(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

pub(crate) fn val_bool(v: &Value) -> Option<bool> {
    v.as_bool().or_else(|| {
        v.as_str().map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
    })
}

impl AiHunterConfig {
    /// Build from a flat dotted-key lookup (`ai_hunter_config.thresholds.exact`, ...). Missing
    /// keys keep the Python defaults.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<Value>) -> Self {
        let mut c = Self::default();
        let f = |k: &str| get(&format!("ai_hunter_config.{k}")).as_ref().and_then(val_f64);
        let b = |k: &str| get(&format!("ai_hunter_config.{k}")).as_ref().and_then(val_bool);
        if let Some(v) = b("enabled") {
            c.enabled = v;
        }
        if let Some(v) = f("sample_size") {
            c.sample_size = (v.max(1.0)) as usize;
        }
        if let Some(v) = f("ai_hunter_max_workers") {
            c.max_workers = v.max(0.0) as usize;
        }
        for m in METHODS {
            if let Some(v) = f(&format!("thresholds.{m}")) {
                c.thresholds.insert(m.into(), v);
            }
            if let Some(v) = f(&format!("weights.{m}")) {
                c.weights.insert(m.into(), v);
            }
        }
        if let Some(Value::String(s)) = get("ai_hunter_config.detection_mode") {
            c.detection_mode = match s.trim().to_ascii_lowercase().as_str() {
                "single_method" => DetectionMode::SingleMethod,
                "multi_method" => DetectionMode::MultiMethod,
                _ => DetectionMode::WeightedAverage,
            };
        }
        if let Some(v) = f("multi_method_requirements.methods_required") {
            c.methods_required = v.max(0.0) as usize;
        }
        match get("ai_hunter_config.multi_method_requirements.min_methods") {
            Some(Value::Array(a)) => {
                c.min_methods = a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
            }
            Some(Value::String(s)) => {
                c.min_methods = s
                    .split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect();
            }
            _ => {}
        }
        if let Some(v) = b("preprocessing.remove_html_spacing") {
            c.remove_html_spacing = v;
        }
        if let Some(v) = b("preprocessing.normalize_unicode") {
            c.normalize_unicode = v;
        }
        if let Some(v) = b("preprocessing.ignore_case") {
            c.ignore_case = v;
        }
        if let Some(v) = b("preprocessing.remove_extra_whitespace") {
            c.remove_extra_whitespace = v;
        }
        if let Some(v) = f("edge_filters.min_text_length") {
            c.min_text_length = v.max(0.0) as usize;
        }
        if let Some(v) = f("edge_filters.max_length_ratio") {
            c.max_length_ratio = v;
        }
        if let Some(v) = f("edge_filters.min_length_ratio") {
            c.min_length_ratio = v;
        }
        if let Some(v) = get("duplicate_lookback_chapters").as_ref().and_then(val_f64) {
            c.lookback = v.max(1.0) as usize;
        }
        if let Some(v) = b("language_detection.enabled") {
            c.lang_detection_enabled = v;
        }
        if let Some(Value::String(s)) = get("ai_hunter_config.language_detection.target_language") {
            if !s.trim().is_empty() {
                c.target_language = s.trim().to_string();
            }
        }
        if let Some(v) = f("language_detection.threshold_characters") {
            c.lang_threshold = v.max(0.0) as usize;
        }
        for (name, codes) in c.languages.iter_mut() {
            match get(&format!("ai_hunter_config.language_detection.languages.{name}")) {
                Some(Value::Array(a)) => {
                    *codes = a.iter().filter_map(|x| x.as_str().map(|s| s.trim().to_string())).collect();
                }
                Some(Value::String(s)) => {
                    *codes = s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
                }
                _ => {}
            }
        }
        if let Some(v) = f("retry_attempts") {
            c.retry_attempts = v.max(0.0) as usize;
        }
        if let Some(v) = b("disable_temperature_change") {
            c.disable_temperature_change = v;
        }
        c
    }

    /// The language whose character ranges the language check uses: the target language by
    /// name, or the language whose `languages` codes list it. Unknown names fall back to English,
    /// like `language_ranges.get(target_language, language_ranges['english'])`.
    pub fn resolved_target_language(&self) -> String {
        let t = self.target_language.trim().to_lowercase();
        if language_ranges(&t).is_some() {
            return t;
        }
        for (name, codes) in &self.languages {
            if codes.iter().any(|c| c.trim().eq_ignore_ascii_case(&t)) {
                return name.clone();
            }
        }
        "english".into()
    }

    fn threshold(&self, method: &str) -> f64 {
        self.thresholds.get(method).copied().unwrap_or(85.0) / 100.0
    }

    fn weight(&self, method: &str) -> f64 {
        self.weights.get(method).copied().unwrap_or(1.0)
    }
}

/// Custom scan mode settings (`qa_scanner_settings.custom_mode_settings.*`). Thresholds are
/// fractions (0..1), as Python stores them after `/ 100`.
#[derive(Debug, Clone)]
pub struct CustomModeSettings {
    pub similarity: f64,
    pub semantic: f64,
    pub structural: f64,
    pub word_overlap: f64,
    pub minhash_threshold: f64,
    pub consecutive_chapters: usize,
    pub check_all_pairs: bool,
    pub sample_size: usize,
    pub min_text_length: usize,
    pub min_duplicate_word_count: usize,
}

impl Default for CustomModeSettings {
    fn default() -> Self {
        Self {
            similarity: 0.85,
            semantic: 0.80,
            structural: 0.90,
            word_overlap: 0.75,
            minhash_threshold: 0.80,
            consecutive_chapters: 2,
            check_all_pairs: false,
            sample_size: 3000,
            min_text_length: 500,
            min_duplicate_word_count: 500,
        }
    }
}

impl CustomModeSettings {
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<Value>) -> Self {
        let mut c = Self::default();
        let p = "qa_scanner_settings.custom_mode_settings";
        let f = |k: &str| get(&format!("{p}.{k}")).as_ref().and_then(val_f64);
        // Thresholds are stored as fractions; tolerate percent values (> 1).
        let frac = |v: f64| if v > 1.0 { v / 100.0 } else { v };
        if let Some(v) = get("qa_scanner_settings.custom_mode_settings.thresholds.similarity")
            .as_ref()
            .and_then(val_f64)
        {
            c.similarity = frac(v);
        }
        if let Some(v) = f("thresholds.semantic") {
            c.semantic = frac(v);
        }
        if let Some(v) = f("thresholds.structural") {
            c.structural = frac(v);
        }
        if let Some(v) = f("thresholds.word_overlap") {
            c.word_overlap = frac(v);
        }
        if let Some(v) = get("qa_scanner_settings.custom_mode_settings.thresholds.minhash_threshold")
            .as_ref()
            .and_then(val_f64)
        {
            c.minhash_threshold = frac(v);
        }
        if let Some(v) = f("consecutive_chapters") {
            c.consecutive_chapters = v.max(1.0) as usize;
        }
        if let Some(v) = get("qa_scanner_settings.custom_mode_settings.check_all_pairs")
            .as_ref()
            .and_then(val_bool)
        {
            c.check_all_pairs = v;
        }
        if let Some(v) = f("sample_size") {
            c.sample_size = v.max(1.0) as usize;
        }
        if let Some(v) = f("min_text_length") {
            c.min_text_length = v.max(0.0) as usize;
        }
        if let Some(v) = f("min_duplicate_word_count") {
            c.min_duplicate_word_count = v.max(0.0) as usize;
        }
        c
    }
}

// ---------------------------------------------------------------------------
// Preprocessing and features
// ---------------------------------------------------------------------------

fn tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<[^>]+>").unwrap())
}

fn ws_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s+").unwrap())
}

/// `_preprocess_text`: tags removed (with or without a space), Unicode NFC normalisation,
/// whitespace collapsed, lower case.
pub fn preprocess_text(text: &str, cfg: &AiHunterConfig) -> String {
    let mut t = if cfg.remove_html_spacing {
        tag_re().replace_all(text, " ").into_owned()
    } else {
        tag_re().replace_all(text, "").into_owned()
    };
    if cfg.normalize_unicode {
        use unicode_normalization::UnicodeNormalization;
        t = t.nfc().collect();
    }
    if cfg.remove_extra_whitespace {
        t = ws_re().replace_all(&t, " ").into_owned();
    }
    let t = t.trim().to_string();
    if cfg.ignore_case {
        t.to_lowercase()
    } else {
        t
    }
}

const LATIN: &[(u32, u32)] = &[(0x0000, 0x007F), (0x0080, 0x00FF), (0x0100, 0x017F), (0x0180, 0x024F)];

/// Character ranges of each language (`_check_non_target_language`).
pub fn language_ranges(language: &str) -> Option<&'static [(u32, u32)]> {
    Some(match language {
        "english" => &[
            (0x0000, 0x007F),
            (0x0080, 0x00FF),
            (0x0100, 0x017F),
            (0x0180, 0x024F),
            (0x2000, 0x206F),
            (0x20A0, 0x20CF),
            (0xFF00, 0xFFEF),
        ],
        "japanese" => &[(0x3040, 0x309F), (0x30A0, 0x30FF), (0x4E00, 0x9FAF), (0x3400, 0x4DBF), (0xFF66, 0xFF9F)],
        "korean" => &[(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xD7B0, 0xD7FF)],
        "chinese" => &[
            (0x4E00, 0x9FAF),
            (0x3400, 0x4DBF),
            (0x20000, 0x2A6DF),
            (0x2A700, 0x2B73F),
            (0x2B740, 0x2B81F),
            (0x3000, 0x303F),
        ],
        "arabic" => &[(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
        "russian" => &[(0x0400, 0x04FF), (0x0500, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)],
        "thai" => &[(0x0E00, 0x0E7F)],
        "hindi" => &[(0x0900, 0x097F), (0xA8E0, 0xA8FF)],
        "vietnamese" => &[(0x0000, 0x007F), (0x0080, 0x00FF), (0x0100, 0x017F), (0x0180, 0x024F), (0x1EA0, 0x1EFF)],
        "spanish" | "french" | "german" | "portuguese" | "italian" | "dutch" | "turkish" | "polish"
        | "swedish" | "danish" | "norwegian" | "finnish" => LATIN,
        _ => return None,
    })
}

/// `_check_non_target_language`: `(detected, non-target letter count)`. Whitespace and digits are
/// not counted; a letter outside every range of the target language is.
pub fn check_non_target_language(text: &str, cfg: &AiHunterConfig) -> (bool, usize) {
    let target = cfg.resolved_target_language();
    let ranges = language_ranges(&target).unwrap_or(LATIN);
    let count = text
        .chars()
        .filter(|c| !c.is_whitespace() && !c.is_numeric())
        .filter(|c| {
            let code = *c as u32;
            !ranges.iter().any(|(s, e)| *s <= code && code <= *e)
        })
        .count();
    (count >= cfg.lang_threshold, count)
}

/// What the translator does on the `n`-th duplicate retry of a chapter (1-based), from
/// `retry_attempts` and `disable_temperature_change` (TransateKRtoEN's duplicate retry):
/// `None` once the retries are used up, else the temperature to send and whether the
/// translation history is cleared first.
pub fn duplicate_retry_step(
    cfg: &AiHunterConfig,
    n: usize,
    original_temp: f64,
    current_temp: f64,
    history_purged: bool,
) -> Option<(f64, bool)> {
    if n == 0 || n > cfg.retry_attempts {
        return None;
    }
    let keep = cfg.disable_temperature_change;
    if n >= 3 && !history_purged {
        return Some((if keep { current_temp } else { original_temp }, true));
    }
    if n == 1 {
        return Some((current_temp, false));
    }
    if keep {
        return Some((current_temp, false));
    }
    let step = if history_purged { n as f64 - 3.0 } else { n as f64 - 1.0 };
    Some(((original_temp + 0.1 * step).min(1.0), false))
}

#[derive(Debug, Clone, Default)]
pub struct HunterFeatures {
    characters: HashSet<String>,
    dialogue_count: usize,
    dialogue_lengths: Vec<usize>,
    speakers: HashSet<String>,
    numbers: HashSet<String>,
    para_count: usize,
    avg_para_length: f64,
    dialogue_ratio: f64,
    pattern: String,
    action_density: f64,
}

const NAME_STOPWORDS: [&str; 31] = [
    "The", "A", "An", "In", "On", "At", "To", "From", "With", "By", "For", "Of", "As", "But", "And",
    "Or", "He", "She", "It", "They", "We", "You", "What", "When", "Where", "Who", "Why", "How",
    "That", "This", "These",
];

/// The semantic half of the features (`extract_semantic_fingerprint`): names, dialogue,
/// speakers, numbers and action density.
#[derive(Debug, Clone, Default)]
pub struct SemanticFeatures {
    characters: HashSet<String>,
    dialogue_count: usize,
    dialogue_lengths: Vec<usize>,
    speakers: HashSet<String>,
    numbers: HashSet<String>,
    action_density: f64,
}

/// The structural half (`extract_structural_signature`): paragraph shape and pattern.
#[derive(Debug, Clone, Default)]
pub struct StructuralFeatures {
    para_count: usize,
    avg_para_length: f64,
    dialogue_ratio: f64,
    pattern: String,
}

pub fn extract_semantic(text: &str) -> SemanticFeatures {
    static CAP: OnceLock<Regex> = OnceLock::new();
    static QUOTE: OnceLock<Regex> = OnceLock::new();
    static SPEAKER: OnceLock<Regex> = OnceLock::new();
    static NUM: OnceLock<Regex> = OnceLock::new();
    static ED: OnceLock<Regex> = OnceLock::new();
    let cap = CAP.get_or_init(|| Regex::new(r"\b[A-Z][a-z]+\b").unwrap());
    let quote = QUOTE.get_or_init(|| Regex::new(r#""([^"]+)""#).unwrap());
    let speaker = SPEAKER
        .get_or_init(|| Regex::new(r"(\w+)\s+(?:said|asked|replied|shouted|whispered)").unwrap());
    let num = NUM.get_or_init(|| Regex::new(r"\b\d+\b").unwrap());
    let ed = ED.get_or_init(|| Regex::new(r"\b\w+ed\b").unwrap());

    let mut f = SemanticFeatures::default();

    let mut freq: HashMap<&str, usize> = HashMap::new();
    for m in cap.find_iter(text) {
        *freq.entry(m.as_str()).or_insert(0) += 1;
    }
    f.characters = freq
        .into_iter()
        .filter(|(n, c)| *c >= 3 && !NAME_STOPWORDS.contains(n))
        .map(|(n, _)| n.to_string())
        .collect();

    let dialogues: Vec<&str> = quote
        .captures_iter(text)
        .filter_map(|c| c.get(1).map(|m| m.as_str()))
        .collect();
    f.dialogue_count = dialogues.len();
    f.dialogue_lengths = dialogues.iter().take(10).map(|d| d.chars().count()).collect();

    let lower = text.to_lowercase();
    f.speakers = speaker
        .captures_iter(&lower)
        .take(20)
        .filter_map(|c| c.get(1).map(|m| m.as_str().to_string()))
        .collect();

    f.numbers = num.find_iter(text).take(20).map(|m| m.as_str().to_string()).collect();

    let words = text.split_whitespace().count().max(1) as f64;
    f.action_density = ed.find_iter(text).count() as f64 / words;
    f
}

pub fn extract_structural(text: &str) -> StructuralFeatures {
    let mut f = StructuralFeatures::default();
    let mut para_lengths = Vec::new();
    let mut dialogue_paras = 0usize;
    for p in text.split("\n\n") {
        if !p.trim().is_empty() {
            para_lengths.push(p.chars().count());
            if p.contains('"') {
                dialogue_paras += 1;
            }
        }
    }
    f.para_count = para_lengths.len();
    let denom = para_lengths.len().max(1) as f64;
    f.avg_para_length = para_lengths.iter().sum::<usize>() as f64 / denom;
    f.dialogue_ratio = dialogue_paras as f64 / denom;

    let mut pattern = String::new();
    for p in text.split("\n\n").take(20) {
        if !p.trim().is_empty() {
            let len = p.chars().count();
            pattern.push(if p.contains('"') {
                'D'
            } else if len > 300 {
                'L'
            } else if len < 100 {
                'S'
            } else {
                'M'
            });
        }
    }
    f.pattern = pattern;
    f
}

fn combine(s: SemanticFeatures, st: StructuralFeatures) -> HunterFeatures {
    HunterFeatures {
        characters: s.characters,
        dialogue_count: s.dialogue_count,
        dialogue_lengths: s.dialogue_lengths,
        speakers: s.speakers,
        numbers: s.numbers,
        para_count: st.para_count,
        avg_para_length: st.avg_para_length,
        dialogue_ratio: st.dialogue_ratio,
        pattern: st.pattern,
        action_density: s.action_density,
    }
}

pub fn extract_features(text: &str) -> HunterFeatures {
    combine(extract_semantic(text), extract_structural(text))
}

/// `extract_features` through the scan's semantic-fingerprint and structural-signature caches.
pub fn cached_features(text: &str) -> HunterFeatures {
    let key = crate::cache::key_of::<str>(&[text]);
    let sem = match crate::cache::with(|c| c.semantic_fingerprint.get(key)) {
        Some(v) => v,
        None => {
            let v = extract_semantic(text);
            crate::cache::with(|c| c.semantic_fingerprint.put(key, v.clone()));
            v
        }
    };
    let st = match crate::cache::with(|c| c.structural_signature.get(key)) {
        Some(v) => v,
        None => {
            let v = extract_structural(text);
            crate::cache::with(|c| c.structural_signature.put(key, v.clone()));
            v
        }
    };
    combine(sem, st)
}

/// `preprocess_text` through the scan's normalize-text cache.
pub fn cached_preprocess(text: &str, cfg: &AiHunterConfig) -> String {
    let flags = [cfg.remove_html_spacing, cfg.normalize_unicode, cfg.remove_extra_whitespace, cfg.ignore_case]
        .iter()
        .map(|b| if *b { '1' } else { '0' })
        .collect::<String>();
    let key = crate::cache::key_of::<str>(&[text, &flags]);
    if let Some(v) = crate::cache::with(|c| c.normalize_text.get(key)) {
        return v;
    }
    let v = preprocess_text(text, cfg);
    crate::cache::with(|c| c.normalize_text.put(key, v.clone()));
    v
}

/// `sequence_ratio` through the scan's similarity-ratio cache.
pub fn cached_ratio(a: &str, b: &str) -> f64 {
    let key = crate::cache::key_of::<str>(&[a, "\u{0}", b]);
    if let Some(v) = crate::cache::with(|c| c.similarity_ratio.get(key)) {
        return v;
    }
    let v = sequence_ratio(a, b);
    crate::cache::with(|c| c.similarity_ratio.put(key, v));
    v
}
// ---------------------------------------------------------------------------
// Similarity methods
// ---------------------------------------------------------------------------

fn set_jaccard(a: &HashSet<String>, b: &HashSet<String>) -> (usize, usize) {
    let inter = a.intersection(b).count();
    let union = a.union(b).count();
    (inter, union)
}

pub fn semantic_similarity(a: &HunterFeatures, b: &HunterFeatures) -> f64 {
    let mut score: f64 = 0.0;
    let mut weights: f64 = 0.0;

    weights += 0.3;
    if a.dialogue_count > 0 || b.dialogue_count > 0 {
        let ratio = a.dialogue_count.min(b.dialogue_count) as f64
            / a.dialogue_count.max(b.dialogue_count).max(1) as f64;
        score += ratio * 0.3;
    }

    weights += 0.4;
    if !a.speakers.is_empty() && !b.speakers.is_empty() {
        let (inter, union) = set_jaccard(&a.speakers, &b.speakers);
        score += (inter as f64 / union.max(1) as f64) * 0.4;
    } else if a.speakers.is_empty() && b.speakers.is_empty() {
        score += 0.4;
    }

    weights += 0.2;
    if !a.dialogue_lengths.is_empty() && !b.dialogue_lengths.is_empty() {
        let avg = |v: &[usize]| v.iter().sum::<usize>() as f64 / v.len() as f64;
        let (x, y) = (avg(&a.dialogue_lengths), avg(&b.dialogue_lengths));
        let ratio = x.min(y) / x.max(y).max(1.0);
        score += ratio * 0.2;
    } else if a.dialogue_lengths.is_empty() && b.dialogue_lengths.is_empty() {
        score += 0.2;
    }

    weights += 0.1;
    score += (1.0 - (a.action_density - b.action_density).abs()) * 0.1;

    score / weights.max(0.1)
}

pub fn structural_similarity(a: &HunterFeatures, b: &HunterFeatures) -> f64 {
    let mut score = sequence_ratio(&a.pattern, &b.pattern) * 0.5;
    let para_ratio =
        a.para_count.min(b.para_count) as f64 / a.para_count.max(b.para_count).max(1) as f64;
    score += para_ratio * 0.2;
    let avg_ratio = a.avg_para_length.min(b.avg_para_length) / a.avg_para_length.max(b.avg_para_length).max(1.0);
    score += avg_ratio * 0.15;
    let diff = (a.dialogue_ratio - b.dialogue_ratio).abs();
    score += (1.0 - diff.min(1.0)) * 0.15;
    score
}

pub fn character_similarity(a: &HunterFeatures, b: &HunterFeatures) -> f64 {
    if a.characters.is_empty() || b.characters.is_empty() {
        return 0.0;
    }
    let inter = a.characters.intersection(&b.characters).count();
    if inter == 0 {
        return 0.0;
    }
    let union = a.characters.union(&b.characters).count();
    let jac = inter as f64 / union as f64;
    let min_overlap = (inter as f64 / a.characters.len() as f64).min(inter as f64 / b.characters.len() as f64);
    (jac + min_overlap) / 2.0
}

pub fn pattern_similarity(a: &HunterFeatures, b: &HunterFeatures) -> f64 {
    if a.numbers.is_empty() && b.numbers.is_empty() {
        return 1.0;
    }
    let (inter, union) = set_jaccard(&a.numbers, &b.numbers);
    inter as f64 / union.max(1) as f64
}

/// `_calculate_smart_similarity`: multi-sample ratio for long texts.
pub fn smart_similarity(t1: &str, t2: &str, sample: usize) -> f64 {
    let l1 = t1.chars().count();
    let l2 = t2.chars().count();
    if l1 > sample * 3 && l2 > sample * 3 {
        let parts = |t: &str, l: usize| {
            let mid = l / 2;
            [
                slice_chars(t, 0, sample),
                slice_chars(t, mid.saturating_sub(sample / 2), mid + sample / 2),
                slice_chars(t, l - sample, l),
            ]
        };
        let (s1, s2) = (parts(t1, l1), parts(t2, l2));
        let sum: f64 = s1.iter().zip(s2.iter()).map(|(x, y)| cached_ratio(x, y)).sum();
        sum / 3.0
    } else {
        cached_ratio(&slice_chars(t1, 0, sample), &slice_chars(t2, 0, sample))
    }
}

/// All six similarities between a chapter and an earlier one (`_calculate_all_similarities`).
pub fn all_similarities(
    clean_a: &str,
    feat_a: &HunterFeatures,
    clean_b: &str,
    feat_b: &HunterFeatures,
    cfg: &AiHunterConfig,
) -> Vec<(&'static str, f64)> {
    let n = cfg
        .sample_size
        .min(clean_a.chars().count())
        .min(clean_b.chars().count());
    vec![
        ("exact", cached_ratio(&slice_chars(clean_a, 0, n), &slice_chars(clean_b, 0, n))),
        ("text", smart_similarity(clean_a, clean_b, cfg.sample_size)),
        ("semantic", semantic_similarity(feat_a, feat_b)),
        ("structural", structural_similarity(feat_a, feat_b)),
        ("character", character_similarity(feat_a, feat_b)),
        ("pattern", pattern_similarity(feat_a, feat_b)),
    ]
}

/// `_evaluate_duplicate`: `(is_duplicate, confidence 0..1, triggered methods)`.
pub fn evaluate_duplicate(
    sims: &[(&'static str, f64)],
    cfg: &AiHunterConfig,
) -> (bool, f64, Vec<&'static str>) {
    match cfg.detection_mode {
        DetectionMode::SingleMethod => {
            for (m, s) in sims {
                if *s >= cfg.threshold(m) {
                    return (true, *s, vec![*m]);
                }
            }
            (false, 0.0, vec![])
        }
        DetectionMode::MultiMethod => {
            let triggered: Vec<&'static str> = sims
                .iter()
                .filter(|(m, s)| *s >= cfg.threshold(m))
                .map(|(m, _)| *m)
                .collect();
            if triggered.len() >= cfg.methods_required
                && (cfg.min_methods.is_empty()
                    || triggered.iter().any(|m| cfg.min_methods.iter().any(|x| x == m)))
                && !triggered.is_empty()
            {
                let conf: f64 = sims
                    .iter()
                    .filter(|(m, _)| triggered.contains(m))
                    .map(|(_, s)| *s)
                    .sum::<f64>()
                    / triggered.len() as f64;
                return (true, conf, triggered);
            }
            (false, 0.0, vec![])
        }
        DetectionMode::WeightedAverage => {
            let total_w: f64 = sims.iter().map(|(m, _)| cfg.weight(m)).sum();
            let sum: f64 = sims.iter().map(|(m, s)| s * cfg.weight(m)).sum();
            let avg = if total_w > 0.0 { sum / total_w } else { 0.0 };
            let avg_threshold = if cfg.thresholds.is_empty() {
                0.85
            } else {
                cfg.thresholds.values().sum::<f64>() / cfg.thresholds.len() as f64 / 100.0
            };
            if avg >= avg_threshold {
                let triggered = sims
                    .iter()
                    .filter(|(m, s)| *s >= cfg.threshold(m))
                    .map(|(m, _)| *m)
                    .collect();
                return (true, avg, triggered);
            }
            (false, 0.0, vec![])
        }
    }
}

// ---------------------------------------------------------------------------
// Passes over a whole book
// ---------------------------------------------------------------------------

/// One duplicate finding: chapter `index` duplicates the earlier chapter `earlier`.
#[derive(Debug, Clone)]
pub struct DuplicateHit {
    pub index: usize,
    pub earlier: usize,
    pub confidence: f64,
    pub methods: Vec<String>,
    /// Set when the language check flagged the chapter (non-target letters found); `earlier`
    /// is then the chapter itself.
    pub non_target_chars: Option<usize>,
}

fn run_parallel<T: Send, F>(n: usize, workers: usize, f: F) -> Vec<T>
where
    F: Fn(usize) -> Option<T> + Sync,
{
    let threads = if workers == 0 {
        std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4)
    } else {
        workers
    }
    .max(1);
    let chunk = n.div_ceil(threads).max(1);
    let f = &f;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut start = 0;
        while start < n {
            let end = (start + chunk).min(n);
            handles.push(s.spawn(move || (start..end).filter_map(f).collect::<Vec<T>>()));
            start = end;
        }
        handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    })
}

/// AI Hunter over chapters given in reading order (`texts` are raw translated HTML/text).
pub fn ai_hunter_pass(texts: &[String], cfg: &AiHunterConfig) -> Vec<DuplicateHit> {
    if !cfg.enabled || texts.len() < 2 {
        return Vec::new();
    }
    let cleans: Vec<String> = texts.iter().map(|t| cached_preprocess(t, cfg)).collect();
    let feats: Vec<HunterFeatures> = cleans.iter().map(|c| cached_features(c)).collect();
    run_parallel(texts.len(), cfg.max_workers, |i| {
        if cfg.lang_detection_enabled {
            let (detected, count) = check_non_target_language(&cleans[i], cfg);
            if detected {
                return Some(DuplicateHit {
                    index: i,
                    earlier: i,
                    confidence: 1.0,
                    methods: vec!["language".into()],
                    non_target_chars: Some(count),
                });
            }
        }
        if cleans[i].chars().count() < cfg.min_text_length {
            return None;
        }
        let mut checked = 0usize;
        for p in (0..i).rev() {
            if checked >= cfg.lookback {
                break;
            }
            checked += 1;
            let ratio = cleans[i].chars().count() as f64 / cleans[p].chars().count().max(1) as f64;
            if ratio < cfg.min_length_ratio || ratio > cfg.max_length_ratio {
                continue;
            }
            let sims = all_similarities(&cleans[i], &feats[i], &cleans[p], &feats[p], cfg);
            let (dup, conf, methods) = evaluate_duplicate(&sims, cfg);
            if dup {
                return Some(DuplicateHit {
                    index: i,
                    earlier: p,
                    confidence: conf,
                    methods: methods.into_iter().map(String::from).collect(),
                    non_target_chars: None,
                });
            }
        }
        None
    })
}

fn word_set(text: &str) -> HashSet<String> {
    text.split_whitespace().map(|w| w.to_string()).collect()
}

/// Custom scan mode duplicate pass: user thresholds from the Custom Mode dialog.
/// A pair is a candidate when its text similarity, word overlap or MinHash threshold passes (MinHash
/// is approximated by exact word-set Jaccard) and is confirmed by a strong text match or by semantic and
/// structural similarity both passing.
pub fn custom_pass(texts: &[String], custom: &CustomModeSettings, base: &AiHunterConfig) -> Vec<DuplicateHit> {
    if texts.len() < 2 {
        return Vec::new();
    }
    let mut cfg = base.clone();
    cfg.sample_size = custom.sample_size;
    let cleans: Vec<String> = texts.iter().map(|t| cached_preprocess(t, &cfg)).collect();
    let feats: Vec<HunterFeatures> = cleans.iter().map(|c| cached_features(c)).collect();
    let words: Vec<HashSet<String>> = cleans.iter().map(|c| word_set(c)).collect();
    let wcount: Vec<usize> = cleans.iter().map(|c| c.split_whitespace().count()).collect();
    run_parallel(texts.len(), base.max_workers, |j| {
        if cleans[j].chars().count() < custom.min_text_length || wcount[j] < custom.min_duplicate_word_count {
            return None;
        }
        let lo = if custom.check_all_pairs { 0 } else { j.saturating_sub(custom.consecutive_chapters.saturating_sub(1).max(1)) };
        for i in (lo..j).rev() {
            if cleans[i].chars().count() < custom.min_text_length || wcount[i] < custom.min_duplicate_word_count {
                continue;
            }
            let (inter, union) = set_jaccard(&words[i], &words[j]);
            let overlap = if union == 0 { 0.0 } else { inter as f64 / union as f64 };
            let mut methods: Vec<String> = Vec::new();
            if overlap >= custom.word_overlap {
                methods.push("word_overlap".into());
            }
            if overlap >= custom.minhash_threshold {
                methods.push("minhash".into());
            }
            let text = smart_similarity(&cleans[j], &cleans[i], custom.sample_size);
            if text >= custom.similarity {
                methods.push("text".into());
            }
            let sem = semantic_similarity(&feats[j], &feats[i]);
            let st = structural_similarity(&feats[j], &feats[i]);
            // A strong text match, or semantic and structural similarity together, confirm a candidate pair.
            if !methods.is_empty() && (text >= custom.similarity || (sem >= custom.semantic && st >= custom.structural)) {
                let conf = text.max(overlap);
                return Some(DuplicateHit { index: j, earlier: i, confidence: conf, methods, non_target_chars: None });
            }
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_ratio_matches_difflib_reference_values() {
        // difflib: SequenceMatcher(None, "abcd", "bcde").ratio() == 0.75
        assert!((sequence_ratio("abcd", "bcde") - 0.75).abs() < 1e-9);
        assert_eq!(sequence_ratio("", ""), 1.0);
        assert_eq!(sequence_ratio("abc", ""), 0.0);
        assert_eq!(sequence_ratio("same text", "same text"), 1.0);
        // difflib: SequenceMatcher(None, "private Thread currentThread;", "private volatile Thread currentThread;").ratio() ~ 0.8529...
        let r = sequence_ratio("private Thread currentThread;", "private volatile Thread currentThread;");
        assert!((r - 2.0 * 29.0 / 67.0).abs() < 1e-9);
    }

    #[test]
    fn identical_chapters_are_hunted_in_every_detection_mode() {
        let body = "\"Where is Marcus?\" Anna asked. Marcus walked in and Marcus bowed. Anna smiled and Anna waved. ".repeat(12);
        let other: String = (0..200).map(|i| format!("totally different sentence {i} about unrelated things. ")).collect();
        let texts = vec![body.clone(), body.clone(), other];
        for mode in [DetectionMode::SingleMethod, DetectionMode::WeightedAverage, DetectionMode::MultiMethod] {
            let mut cfg = AiHunterConfig::default();
            cfg.detection_mode = mode;
            cfg.ignore_case = false;
            cfg.methods_required = 2;
            let hits = ai_hunter_pass(&texts, &cfg);
            assert!(hits.iter().any(|h| h.index == 1 && h.earlier == 0), "mode {mode:?}");
            assert!(!hits.iter().any(|h| h.index == 2), "mode {mode:?}");
        }
    }

    #[test]
    fn disabled_config_and_short_text_find_nothing() {
        let mut cfg = AiHunterConfig::default();
        cfg.enabled = false;
        let t = "x".repeat(2000);
        assert!(ai_hunter_pass(&[t.clone(), t.clone()], &cfg).is_empty());
        let cfg = AiHunterConfig::default();
        assert!(ai_hunter_pass(&["short".into(), "short".into()], &cfg).is_empty());
    }

    #[test]
    fn config_reads_thresholds_weights_and_modes() {
        let get = |k: &str| -> Option<Value> {
            match k {
                "ai_hunter_config.thresholds.exact" => Some(Value::from(70)),
                "ai_hunter_config.weights.text" => Some(Value::from(2.5)),
                "ai_hunter_config.detection_mode" => Some(Value::from("multi_method")),
                "ai_hunter_config.multi_method_requirements.min_methods" => {
                    Some(serde_json::json!(["exact"]))
                }
                "duplicate_lookback_chapters" => Some(Value::from(9)),
                _ => None,
            }
        };
        let c = AiHunterConfig::from_lookup(&get);
        assert_eq!(c.thresholds["exact"], 70.0);
        assert_eq!(c.thresholds["text"], 35.0);
        assert_eq!(c.weights["text"], 2.5);
        assert_eq!(c.detection_mode, DetectionMode::MultiMethod);
        assert_eq!(c.min_methods, vec!["exact".to_string()]);
        assert_eq!(c.lookback, 9);
    }

    #[test]
    fn custom_settings_default_to_python_values_and_accept_percent() {
        let c = CustomModeSettings::from_lookup(&|_| None);
        assert_eq!(c.similarity, 0.85);
        assert_eq!(c.min_duplicate_word_count, 500);
        let get = |k: &str| -> Option<Value> {
            (k == "qa_scanner_settings.custom_mode_settings.thresholds.similarity").then(|| Value::from(60))
        };
        assert_eq!(CustomModeSettings::from_lookup(&get).similarity, 0.6);
    }

    #[test]
    fn custom_pass_flags_repeated_chapter() {
        let body: String = (0..300).map(|i| format!("word{i} ")).collect();
        let texts = vec![body.clone(), body.clone()];
        let c = CustomModeSettings { min_duplicate_word_count: 100, ..Default::default() };
        let hits = custom_pass(&texts, &c, &AiHunterConfig::default());
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].index, 1);
    }

    fn lookup(pairs: Vec<(&'static str, Value)>) -> impl Fn(&str) -> Option<Value> {
        move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone())
    }

    #[test]
    fn preprocessing_settings_change_the_cleaned_text() {
        let raw = "<p>Caf\u{0065}\u{0301}</p><p>ONE   two</p>";
        let mut cfg = AiHunterConfig::default();
        assert_eq!(preprocess_text(raw, &cfg), "caf\u{e9} one two");
        cfg.normalize_unicode = false;
        assert_eq!(preprocess_text(raw, &cfg), "cafe\u{0301} one two");
        cfg.ignore_case = false;
        cfg.remove_html_spacing = false;
        assert_eq!(preprocess_text(raw, &cfg), "Cafe\u{0301}ONE two");
        cfg.remove_extra_whitespace = false;
        assert_eq!(preprocess_text(raw, &cfg), "Cafe\u{0301}ONE   two");
        let read = AiHunterConfig::from_lookup(&lookup(vec![
            ("ai_hunter_config.preprocessing.normalize_unicode", Value::Bool(false)),
            ("ai_hunter_config.preprocessing.ignore_case", Value::Bool(false)),
            ("ai_hunter_config.preprocessing.remove_html_spacing", Value::Bool(false)),
            ("ai_hunter_config.preprocessing.remove_extra_whitespace", Value::Bool(false)),
        ]));
        assert_eq!(preprocess_text(raw, &read), "Cafe\u{0301}ONE   two");
    }

    #[test]
    fn edge_ratio_and_methods_required_are_read_and_used() {
        let c = AiHunterConfig::from_lookup(&lookup(vec![
            ("ai_hunter_config.edge_filters.max_length_ratio", Value::from(1.1)),
            ("ai_hunter_config.edge_filters.min_length_ratio", Value::from(0.9)),
            ("ai_hunter_config.multi_method_requirements.methods_required", Value::from(6)),
        ]));
        assert_eq!((c.max_length_ratio, c.min_length_ratio, c.methods_required), (1.1, 0.9, 6));
        // A chapter twice as long as the earlier one is outside the ratio window: not compared.
        let body = "\"Where is Marcus?\" Anna asked. Marcus walked in and Marcus bowed. ".repeat(12);
        let texts = vec![body.clone(), format!("{body}{body}")];
        let mut cfg = AiHunterConfig { detection_mode: DetectionMode::SingleMethod, ..Default::default() };
        cfg.max_length_ratio = 2.5;
        assert!(!ai_hunter_pass(&texts, &cfg).is_empty());
        cfg.max_length_ratio = 1.3;
        assert!(ai_hunter_pass(&texts, &cfg).is_empty());
        // Multi-method: requiring all six methods (pattern/character can't all pass) finds nothing.
        let same = vec![body.clone(), body.clone()];
        let mut multi = AiHunterConfig { detection_mode: DetectionMode::MultiMethod, ..Default::default() };
        multi.methods_required = 2;
        assert!(!ai_hunter_pass(&same, &multi).is_empty());
        multi.methods_required = 7;
        assert!(ai_hunter_pass(&same, &multi).is_empty());
    }

    #[test]
    fn language_detection_threshold_and_language_codes() {
        let korean = "\u{C548}\u{B155}\u{D558}\u{C138}\u{C694} ".repeat(20); // 100 Hangul letters
        let english = "plain english text ".repeat(40);
        let mut cfg = AiHunterConfig { lang_detection_enabled: true, lang_threshold: 50, ..Default::default() };
        assert_eq!(check_non_target_language(&korean, &cfg), (true, 100));
        let hits = ai_hunter_pass(&[english.clone(), korean.clone()], &cfg);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].non_target_chars, Some(100));
        cfg.lang_threshold = 500;
        assert!(!check_non_target_language(&korean, &cfg).0);
        // Target given as a language code from the `languages` lists.
        let c = AiHunterConfig::from_lookup(&lookup(vec![
            ("ai_hunter_config.language_detection.target_language", Value::from("kr")),
            ("ai_hunter_config.language_detection.threshold_characters", Value::from(10)),
        ]));
        assert_eq!(c.resolved_target_language(), "korean");
        assert!(!check_non_target_language(&korean, &c).0);
        assert!(check_non_target_language(&english, &c).0);
        // Danish's codes list edited: "da" no longer names Danish, so "dk" does.
        let d = AiHunterConfig::from_lookup(&lookup(vec![
            ("ai_hunter_config.language_detection.target_language", Value::from("dk")),
            ("ai_hunter_config.language_detection.languages.danish", serde_json::json!(["dk"])),
        ]));
        assert_eq!(d.resolved_target_language(), "danish");
        for name in ["dutch", "finnish", "norwegian", "polish", "swedish"] {
            let code = DEFAULT_LANGUAGES.iter().find(|(n, _)| *n == name).unwrap().1[0];
            let c = AiHunterConfig { target_language: code.into(), ..Default::default() };
            assert_eq!(c.resolved_target_language(), name);
            let key = format!("ai_hunter_config.language_detection.languages.{name}");
            let custom = AiHunterConfig::from_lookup(&|k: &str| (k == key).then(|| serde_json::json!(["zz"])));
            let custom = AiHunterConfig { target_language: "zz".into(), ..custom };
            assert_eq!(custom.resolved_target_language(), name);
        }
    }

    #[test]
    fn duplicate_retry_follows_retry_attempts_and_temperature_setting() {
        let c = AiHunterConfig::from_lookup(&lookup(vec![
            ("ai_hunter_config.retry_attempts", Value::from(4)),
        ]));
        assert_eq!(c.retry_attempts, 4);
        assert_eq!(duplicate_retry_step(&c, 1, 0.3, 0.3, false), Some((0.3, false)));
        let (t2, _) = duplicate_retry_step(&c, 2, 0.3, 0.3, false).unwrap();
        assert!((t2 - 0.4).abs() < 1e-9);
        assert_eq!(duplicate_retry_step(&c, 3, 0.3, 0.4, false), Some((0.3, true)));
        assert_eq!(duplicate_retry_step(&c, 5, 0.3, 0.3, true), None);
        let keep = AiHunterConfig::from_lookup(&lookup(vec![
            ("ai_hunter_config.disable_temperature_change", Value::Bool(true)),
        ]));
        assert_eq!(keep.retry_attempts, 6);
        assert_eq!(duplicate_retry_step(&keep, 2, 0.3, 0.3, false), Some((0.3, false)));
    }
}
