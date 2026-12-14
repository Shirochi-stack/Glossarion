//! Minimal mode's smart filter: a port of PySide6's `GlossaryManager._filter_text_for_glossary`.
//! Instead of the whole book, the glossary request gets the sentences that carry candidate names
//! and terms (each closed by `=== CONTEXT n END ===`), limited to "Max sentences"
//! (`glossary_max_sentences`, 0 = all) with "Dynamic Limit Expansion"
//! (`glossary_include_all_characters`) adding one sentence per honorific-attached character, and
//! with "Include Gender Context" on each kept sentence widened to a window of
//! `glossary_context_window` sentences either side.
//!
//! The pattern tables (honorifics, title patterns, number words, gender pronouns, common words)
//! are PySide6's PatternManager.py, written to `glossary_filter_patterns.json` by
//! `rust/scripts/sync_glossary_filter_patterns.py`.
//!
//! Where PySide6 has several code paths for the same step (thread / process pools for large
//! books), the port follows the sequential one and the process-pool worker, which agree: a
//! candidate sentence is deduplicated by its sorted term list. PySide6's honorific-first name
//! regex (`combined_pat`) is built with doubled backslashes and needs a literal backslash in the
//! text, so it never matches book text; the port keeps only the token-before-honorific capture
//! that does the work there.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use glossarion_core::config::ConfigStore;
use glossarion_core::glossary_rules::DuplicateConfig;
use serde::Deserialize;

#[derive(Deserialize)]
struct Pronouns {
    male: Vec<String>,
    female: Vec<String>,
}

#[derive(Deserialize)]
struct PatternData {
    cjk_honorifics: HashMap<String, Vec<String>>,
    title_patterns: HashMap<String, Vec<String>>,
    chinese_nums: Vec<String>,
    gender_pronouns: HashMap<String, Pronouns>,
    common_words: Vec<String>,
}

struct Patterns {
    data: PatternData,
    common: HashSet<String>,
    nums: HashSet<String>,
    titles: HashMap<String, Vec<fancy_regex::Regex>>,
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| {
        let data: PatternData = serde_json::from_str(include_str!("glossary_filter_patterns.json"))
            .expect("glossary_filter_patterns.json parses");
        let titles = data
            .title_patterns
            .iter()
            .map(|(lang, pats)| {
                (
                    lang.clone(),
                    pats.iter().filter_map(|p| fancy_regex::Regex::new(p).ok()).collect(),
                )
            })
            .collect();
        Patterns {
            common: data.common_words.iter().cloned().collect(),
            nums: data.chinese_nums.iter().cloned().collect(),
            titles,
            data,
        }
    })
}

impl Patterns {
    fn honorifics(&self, lang: &str) -> &[String] {
        self.data.cjk_honorifics.get(lang).map(Vec::as_slice).unwrap_or(&[])
    }

    fn pronouns(&self, lang: &str) -> Vec<String> {
        self.data
            .gender_pronouns
            .get(lang)
            .map(|p| p.male.iter().chain(&p.female).cloned().collect())
            .unwrap_or_default()
    }

    fn title_match(&self, lang: &str, text: &str) -> bool {
        self.titles
            .get(lang)
            .is_some_and(|pats| pats.iter().any(|p| p.is_match(text).unwrap_or(false)))
    }
}

/// The filter's settings.
#[derive(Debug, Clone)]
pub struct FilterOptions {
    /// "Min frequency" (`glossary_min_frequency`, default 2).
    pub min_frequency: usize,
    /// "Max sentences" (`glossary_max_sentences`, default 200; 0 = every sentence).
    pub max_sentences: i64,
    /// "Dynamic Limit Expansion" (`glossary_include_all_characters`, default off).
    pub include_all_characters: bool,
    /// "Include Gender Context" (`include_gender_context`, default on).
    pub include_gender_context: bool,
    /// "Enable Gender Nuance Analysis" (`enable_gender_nuance`, default on), with gender context.
    pub gender_nuance: bool,
    /// Sentences either side of a kept sentence with gender context on (`glossary_context_window`,
    /// default 2).
    pub context_window: usize,
    /// The duplicate matcher of the honorific-name and sentence dedup (`glossary_duplicate_algorithm`
    /// with `glossary_fuzzy_threshold`).
    pub dedup: DuplicateConfig,
}

impl FilterOptions {
    pub fn from_config(cfg: &ConfigStore) -> Self {
        let s = crate::tsettings::Settings::new(cfg);
        let include_gender_context = s.boolean("include_gender_context", true);
        let fuzzy = s.float("glossary_fuzzy_threshold", 0.90);
        Self {
            min_frequency: s.int("glossary_min_frequency", 2).max(0) as usize,
            max_sentences: s.int("glossary_max_sentences", 200),
            include_all_characters: s.boolean("glossary_include_all_characters", false),
            include_gender_context,
            gender_nuance: include_gender_context && s.boolean("enable_gender_nuance", true),
            context_window: s.int("glossary_context_window", 2).max(0) as usize,
            dedup: DuplicateConfig::from_config(cfg, fuzzy),
        }
    }
}

/// "Smart Filtering" (`glossary_use_smart_filter`, on by default; off sends the full text).
pub fn smart_filter_enabled(cfg: &ConfigStore) -> bool {
    crate::tsettings::Settings::new(cfg).boolean("glossary_use_smart_filter", true)
}

/// The filtered text and the terms seen at least `min_frequency` times.
#[derive(Debug, Clone, Default)]
pub struct FilterResult {
    pub text: String,
    pub frequent_terms: Vec<(String, usize)>,
    pub sentences: usize,
}

fn in_range(c: char, lo: u32, hi: u32) -> bool {
    (lo..=hi).contains(&(c as u32))
}

/// `detect_primary_language` on the first 1000 characters.
pub fn detect_primary_language(text: &str) -> &'static str {
    let sample: String = text.chars().take(1000).collect();
    let korean = sample.chars().filter(|&c| in_range(c, 0xAC00, 0xD7AF)).count();
    let kana = sample
        .chars()
        .filter(|&c| in_range(c, 0x3040, 0x309F) || in_range(c, 0x30A0, 0x30FF))
        .count();
    let chinese = sample.chars().filter(|&c| in_range(c, 0x4E00, 0x9FFF)).count();
    if korean == 0 && kana == 0 && chinese > 0 {
        let p = patterns();
        if p.pronouns("chinese").iter().any(|w| sample.contains(w.as_str())) {
            return "chinese";
        }
        if p.pronouns("japanese").iter().any(|w| sample.contains(w.as_str())) {
            return "japanese";
        }
    }
    if korean > 50 {
        "korean"
    } else if kana > 20 {
        "japanese"
    } else if chinese > 50 && kana < 10 {
        "chinese"
    } else {
        "english"
    }
}

/// `_has_honorific`: any language's honorific (a `-`/space-led romanized one at the end).
fn has_honorific(term: &str) -> bool {
    let lower = term.to_lowercase();
    patterns().data.cjk_honorifics.values().flatten().any(|h| {
        if h.starts_with(' ') || h.starts_with('-') {
            lower.ends_with(&h.to_lowercase())
        } else {
            term.contains(h.as_str())
        }
    })
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// An insertion-ordered counter (Python's Counter / dict order).
#[derive(Default)]
struct Ordered {
    keys: Vec<String>,
    counts: HashMap<String, usize>,
}

impl Ordered {
    fn add(&mut self, k: &str, n: usize) {
        match self.counts.get_mut(k) {
            Some(c) => *c += n,
            None => {
                self.keys.push(k.to_string());
                self.counts.insert(k.to_string(), n);
            }
        }
    }
    fn remove(&mut self, k: &str) {
        if self.counts.remove(k).is_some() {
            self.keys.retain(|x| x != k);
        }
    }
    fn items(&self) -> Vec<(String, usize)> {
        self.keys.iter().map(|k| (k.clone(), self.counts[k])).collect()
    }
}

fn escape_alternation(mut items: Vec<String>) -> Option<String> {
    items.retain(|h| !h.is_empty());
    // longest first (a stable sort, as list.sort(key=len, reverse=True))
    items.sort_by_key(|h| std::cmp::Reverse(h.chars().count()));
    if items.is_empty() {
        return None;
    }
    Some(items.iter().map(|h| regex::escape(h)).collect::<Vec<_>>().join("|"))
}

const VERB_ENDINGS: [&str; 15] = [
    "겠네", "리라", "니까", "는데", "러나", "다가", "면서", "지만", "도록", "으로", "에서", "에게", "한테", "라고", "이란",
];
const NOISY_STARTS: [&str; 12] = ["[", "(", "{", "<", "-", "ㄴ", "ㅇ", "ㄹ", "ㅁ", "ㅂ", "ㅋ", "ㅎ"];

/// The honorific-first names of "Dynamic Limit Expansion": the token just before a person
/// honorific, at least `min_frequency` times, near-duplicates removed. Returns each kept name with
/// the index of the first sentence it was seen in.
fn honorific_first_names(
    sentences: &[String],
    lang: &str,
    min_frequency: usize,
    dedup: &DuplicateConfig,
) -> Vec<(String, usize)> {
    let p = patterns();
    let mut honorifics: Vec<String> = p
        .honorifics(lang)
        .iter()
        .chain(p.honorifics("english"))
        .filter(|h| !h.is_empty())
        .cloned()
        .collect();
    let allow: &[&str] = match lang {
        "korean" => &[
            "님", "씨", "군", "양", "공", "옹", "낭", "랑", "생", "자", "부", "모", "시", "제", "족하", "마마", "대감",
            "영감", "나리", "도령", "낭자", "아씨", "규수", "각하", "전하", "폐하", "저하", "합하", "대비", "대왕",
            "왕자", "공주", "도련님", "아가씨",
        ],
        "japanese" => &["さん", "ちゃん", "君", "くん", "様", "さま", "殿", "先輩", "先生", "氏", "殿下", "閣下", "卿"],
        "chinese" => &[
            "先生", "小姐", "夫人", "公子", "姑娘", "大人", "阁下", "将军", "公主", "少爷", "老爷", "相公", "郎君", "少侠",
            "侠士",
        ],
        _ => &[],
    };
    if lang == "korean" || lang == "japanese" {
        honorifics.retain(|h| allow.contains(&h.as_str()));
    } else if lang == "chinese" {
        honorifics.retain(|h| char_len(h) <= 3 && allow.contains(&h.as_str()));
    } else {
        honorifics.retain(|h| h.starts_with('-') && char_len(h) <= 8);
    }
    if honorifics.is_empty() {
        return Vec::new();
    }
    // re.escape joined in list order (no length sort here)
    let hon_regex = honorifics.iter().map(|h| regex::escape(h)).collect::<Vec<_>>().join("|");
    let Ok(honor_pat) = regex::Regex::new(&hon_regex) else {
        return Vec::new();
    };
    static CJK_SHAPE: OnceLock<regex::Regex> = OnceLock::new();
    static LATIN_SHAPE: OnceLock<regex::Regex> = OnceLock::new();
    let cjk_shape = CJK_SHAPE.get_or_init(|| {
        regex::Regex::new(r"^[\u{4e00}-\u{9fff}\u{3040}-\u{30ff}\u{ac00}-\u{d7af}·]{2,4}$").expect("cjk shape")
    });
    let latin_shape = LATIN_SHAPE
        .get_or_init(|| regex::Regex::new(r"^[A-Z][a-z]{1,15}(\s+[A-Z][a-z]{1,15})?$").expect("latin shape"));
    let strip_chars: &[char] = &[
        '.', ',', ';', ':', '!', '?', '"', '\'', '(', ')', '[', ']', '{', '}', '<', '>', '~', '`', '@', '#', '$', '%',
        '^', '&', '*', '-', '=', '_', '+', '|', '\\', '/',
    ];

    let mut first_index: HashMap<String, usize> = HashMap::new();
    let mut ordered_names: Vec<String> = Vec::new();
    for (idx, sent) in sentences.iter().enumerate() {
        for m in honor_pat.find_iter(sent) {
            let before = &sent[..m.start()];
            let token: String = match lang {
                "chinese" | "japanese" => {
                    let (max, ok): (usize, fn(char) -> bool) = if lang == "chinese" {
                        (4, |c| in_range(c, 0x4E00, 0x9FFF))
                    } else {
                        (6, |c| {
                            in_range(c, 0x4E00, 0x9FFF)
                                || in_range(c, 0x3040, 0x309F)
                                || in_range(c, 0x30A0, 0x30FF)
                                || c == '\u{30fc}'
                        })
                    };
                    let back: Vec<char> = before.chars().rev().take(max).take_while(|&c| ok(c)).collect();
                    if back.len() >= 2 {
                        back.into_iter().rev().collect()
                    } else {
                        String::new()
                    }
                }
                _ => before
                    .trim()
                    .split_whitespace()
                    .last()
                    .map(|t| t.trim_matches(strip_chars).to_string())
                    .unwrap_or_default(),
            };
            if token.is_empty()
                || token.chars().any(char::is_numeric)
                || NOISY_STARTS.iter().any(|c| token.starts_with(*c))
                || token.contains(['.', '/', '\\'])
                || p.common.contains(&token)
                || (char_len(&token) > 2 && VERB_ENDINGS.iter().any(|e| token.ends_with(*e)))
            {
                continue;
            }
            if !(cjk_shape.is_match(&token) || latin_shape.is_match(&token)) {
                continue;
            }
            if p.title_match(lang, &token) {
                continue;
            }
            first_index.entry(token.clone()).or_insert(idx);
            ordered_names.push(token);
        }
    }
    if ordered_names.is_empty() {
        return Vec::new();
    }
    // names seen with an honorific at least `min_frequency` times, first-seen order
    let mut freq: HashMap<&str, usize> = HashMap::new();
    for n in &ordered_names {
        *freq.entry(n.as_str()).or_default() += 1;
    }
    let mut seen = HashSet::new();
    let unique: Vec<String> = ordered_names
        .iter()
        .filter(|n| freq[n.as_str()] >= min_frequency && seen.insert(n.as_str()))
        .cloned()
        .collect();
    // fuzzy dedup, compared only with kept names of the same first character
    let mut kept: Vec<(String, usize)> = Vec::new();
    let mut seen_norm: HashSet<String> = HashSet::new();
    let mut buckets: HashMap<char, Vec<String>> = HashMap::new();
    for name in unique {
        let norm = name.to_lowercase().trim().to_string();
        let Some(first) = norm.chars().next() else { continue };
        if seen_norm.contains(&norm) {
            continue;
        }
        let bucket = buckets.entry(first).or_default();
        let start = bucket.len().saturating_sub(1000);
        if bucket[start..].iter().any(|e| dedup.similarity(&name, e) >= dedup.threshold) {
            continue;
        }
        bucket.push(name.clone());
        seen_norm.insert(norm);
        let idx = first_index[&name];
        kept.push((name, idx));
    }
    kept
}

/// `_normalize_filtered_text`: closing / opening quote lines joined to their text, runs of blank
/// lines collapsed.
pub fn normalize_filtered_text(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let quote_open = ["\u{201c}", "「", "『", "\""];
    let quote_close = ["\u{201d}", "」", "』", "\""];
    let mut lines: Vec<String> = text.replace("\r\n", "\n").split('\n').map(str::to_string).collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i].clone();
        let stripped = line.trim();
        if quote_close.contains(&stripped) {
            while out.last().is_some_and(|l| l.trim().is_empty()) {
                out.pop();
            }
            if let Some(last) = out.last_mut() {
                *last = format!("{}{}", last.trim_end(), stripped);
            } else {
                out.push(stripped.to_string());
            }
        } else if quote_open.contains(&stripped) {
            let mut j = i + 1;
            while j < lines.len() && lines[j].trim().is_empty() {
                j += 1;
            }
            if j < lines.len() {
                let next = lines[j].clone();
                let rest = next.trim_start();
                let leading = &next[..next.len() - rest.len()];
                lines[j] = format!("{leading}{stripped}{rest}");
            } else {
                out.push(stripped.to_string());
            }
        } else {
            out.push(line);
        }
        i += 1;
    }
    static RUNS: OnceLock<[regex::Regex; 4]> = OnceLock::new();
    let r = RUNS.get_or_init(|| {
        [
            regex::Regex::new(r"\n{3,}").unwrap(),
            regex::Regex::new(r"\n{2,}([\u{201d}」』])").unwrap(),
            regex::Regex::new(r"([\u{201c}「『])\n{2,}").unwrap(),
            regex::Regex::new(r"\n{2,}").unwrap(),
        ]
    });
    let t = out.join("\n");
    let t = r[0].replace_all(&t, "\n\n");
    let t = r[1].replace_all(&t, "\n$1");
    let t = r[2].replace_all(&t, "$1\n");
    r[3].replace_all(&t, "\n").into_owned()
}

/// `_filter_text_for_glossary` on plain text (the chapters' text, joined with spaces).
pub fn filter_text_for_glossary(clean_text: &str, opts: &FilterOptions) -> FilterResult {
    let p = patterns();
    let lang = detect_primary_language(clean_text);

    static SPLIT: OnceLock<regex::Regex> = OnceLock::new();
    static SPLIT_ZH: OnceLock<regex::Regex> = OnceLock::new();
    static TERMS: OnceLock<regex::Regex> = OnceLock::new();
    let split = SPLIT.get_or_init(|| regex::Regex::new(r"[.!?。！？]+").unwrap());
    let split_zh = SPLIT_ZH.get_or_init(|| regex::Regex::new(r"[。！？；：]+").unwrap());
    let terms_re = TERMS.get_or_init(|| {
        regex::Regex::new(concat!(
            r"(?:[가-힣]{2,4}",
            r"|[\u{4e00}-\u{9fff}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]{2,6}",
            r"|[\u{4e00}-\u{9fff}]{2,8}",
            r"|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b)"
        ))
        .unwrap()
    });
    let sentences: Vec<&str> = if lang == "chinese" {
        split_zh.split(clean_text).collect()
    } else {
        split.split(clean_text).collect()
    };

    let mut exclude_honorifics: Vec<&str> = p.honorifics(lang).iter().map(String::as_str).collect();
    exclude_honorifics.extend(p.honorifics("english").iter().map(String::as_str));
    let should_exclude = |term: &str| -> bool {
        let lower = term.to_lowercase();
        if p.common.contains(term) || p.common.contains(&lower) {
            return true;
        }
        if exclude_honorifics
            .iter()
            .any(|h| term.contains(h) || (h.starts_with('-') && term.ends_with(&h[1..])))
        {
            return true;
        }
        if p.title_match(lang, term) {
            return true;
        }
        p.nums.contains(term) || (!term.is_empty() && term.chars().all(char::is_numeric))
    };

    // Step 5: candidate sentences (deduplicated by their sorted term list) and term counts
    let mut word_freq = Ordered::default();
    let mut important: Vec<String> = Vec::new();
    let mut seen_contexts: HashSet<String> = HashSet::new();
    for raw in &sentences {
        let sentence = raw.trim();
        let n = char_len(sentence);
        if !(10..=500).contains(&n) {
            continue;
        }
        let mut kept: Vec<&str> = Vec::new();
        for m in terms_re.find_iter(sentence) {
            if !should_exclude(m.as_str()) {
                word_freq.add(m.as_str(), 1);
                kept.push(m.as_str());
            }
        }
        if !kept.is_empty() {
            kept.sort();
            let key = kept.join(" ");
            if seen_contexts.insert(key) {
                important.push(sentence.to_string());
            }
        }
    }

    // Step 6: one entry per lower-case form, the higher count kept
    let mut combined = Ordered::default();
    for (term, count) in word_freq.items() {
        let normalized = term.to_lowercase().trim().to_string();
        if let Some(&have) = combined.counts.get(&normalized) {
            if count > have {
                combined.remove(&normalized);
                combined.add(&term, count);
            }
        } else {
            combined.add(&term, count);
        }
    }
    let frequent_terms: Vec<(String, usize)> = combined
        .items()
        .into_iter()
        .filter(|(_, c)| *c >= opts.min_frequency)
        .collect();

    let mut filtered: Vec<String> = important;

    // Dynamic Limit Expansion: one sentence per honorific-attached name, before scoring
    let honorific_first: Vec<(String, usize)> = if opts.include_all_characters {
        honorific_first_names(&filtered, lang, opts.min_frequency, &opts.dedup)
    } else {
        Vec::new()
    };

    // Large books: only sentences with one of the 1000 most frequent terms
    if !opts.include_all_characters && filtered.len() > 10_000 && frequent_terms.len() > 1000 {
        let mut sorted = frequent_terms.clone();
        sorted.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
        let top: Vec<&str> = sorted.iter().take(1000).map(|(t, _)| t.as_str()).collect();
        filtered.retain(|s| top.iter().any(|t| s.contains(t)));
    }

    let max_sentences = opts.max_sentences;
    let run_smart = opts.include_all_characters || (max_sentences > 0 && filtered.len() as i64 > max_sentences);
    let mut sentence_terms: Option<HashMap<usize, HashSet<String>>> = None;
    let mut character_term_set: Option<HashSet<String>> = None;

    if run_smart && max_sentences > 0 {
        let honorific_pattern = {
            let mut h: Vec<String> = p.honorifics(lang).to_vec();
            h.extend(p.honorifics("english").iter().cloned());
            escape_alternation(h).and_then(|s| regex::Regex::new(&s).ok())
        };
        let pronouns = if opts.gender_nuance { p.pronouns(lang) } else { Vec::new() };

        // 1. scores and which sentences carry which term
        let mut scores: Vec<f64> = Vec::with_capacity(filtered.len());
        let mut term_order: Vec<String> = Vec::new();
        let mut term_to_sentences: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, sent) in filtered.iter().enumerate() {
            let mut score = 1.0;
            if opts.gender_nuance {
                if pronouns.iter().any(|w| sent.contains(w.as_str())) {
                    score += 5.0;
                }
                if honorific_pattern.as_ref().is_some_and(|r| r.is_match(sent)) {
                    score += 2.0;
                }
            }
            scores.push(score);
            for (term, _) in &frequent_terms {
                if sent.contains(term.as_str()) {
                    term_to_sentences
                        .entry(term.clone())
                        .or_insert_with(|| {
                            term_order.push(term.clone());
                            Vec::new()
                        })
                        .push(idx);
                }
            }
        }
        let by_score = |v: &mut Vec<usize>| {
            v.sort_by(|a, b| scores[*b].partial_cmp(&scores[*a]).unwrap_or(std::cmp::Ordering::Equal))
        };
        for v in term_to_sentences.values_mut() {
            by_score(v);
        }

        // With Dynamic Limit Expansion: the names before an honorific are the terms
        let mut honorific_char_terms: Vec<String> = Vec::new();
        if opts.include_all_characters {
            if let Some(hp) = honorific_pattern.as_ref() {
                static NAME_END: OnceLock<regex::Regex> = OnceLock::new();
                let name_end = NAME_END.get_or_init(|| {
                    regex::Regex::new(r"([\w\-\u{4e00}-\u{9fff}\u{3040}-\u{30ff}\u{ac00}-\u{d7af}]+)$").unwrap()
                });
                let mut order: Vec<String> = Vec::new();
                let mut map: HashMap<String, Vec<usize>> = HashMap::new();
                for (idx, sent) in filtered.iter().enumerate() {
                    for m in hp.find_iter(sent) {
                        let prefix = sent[..m.start()].trim();
                        if let Some(c) = name_end.captures(prefix) {
                            let name = c[1].to_string();
                            map.entry(name.clone())
                                .or_insert_with(|| {
                                    order.push(name.clone());
                                    Vec::new()
                                })
                                .push(idx);
                        }
                    }
                }
                if !map.is_empty() {
                    for v in map.values_mut() {
                        by_score(v);
                    }
                    term_to_sentences = map;
                    term_order = order.clone();
                    honorific_char_terms = order;
                }
            }
        }

        let is_character_like = |term: &str| -> bool {
            if has_honorific(term) {
                return true;
            }
            if matches!(lang, "korean" | "japanese" | "chinese") {
                let cjk = term
                    .chars()
                    .filter(|&c| in_range(c, 0x4E00, 0x9FFF) || in_range(c, 0x3040, 0x30FF) || in_range(c, 0xAC00, 0xD7AF))
                    .count();
                if (2..=4).contains(&cjk) {
                    return true;
                }
            }
            let parts: Vec<&str> = term.split_whitespace().collect();
            (1..=3).contains(&parts.len()) && parts.iter().all(|w| w.chars().next().is_some_and(char::is_uppercase))
        };

        let source_terms: Vec<String> = if opts.include_all_characters && !honorific_char_terms.is_empty() {
            honorific_char_terms.clone()
        } else {
            let mut k = term_order.clone();
            k.sort();
            k
        };
        let (mut character_terms, non_character_terms): (Vec<String>, Vec<String>) =
            source_terms.into_iter().partition(|t| is_character_like(t.as_str()));
        if opts.include_all_characters && !character_terms.is_empty() {
            if let Some(hp) = honorific_pattern.as_ref() {
                let with_hon: Vec<String> = character_terms.iter().filter(|t| hp.is_match(t.as_str())).cloned().collect();
                if !with_hon.is_empty() {
                    character_terms = with_hon;
                }
            }
            let freq: HashMap<&str, usize> = frequent_terms.iter().map(|(t, c)| (t.as_str(), *c)).collect();
            character_terms.sort_by_key(|t| std::cmp::Reverse(freq.get(t.as_str()).copied().unwrap_or(0)));
        }

        let round_robin = |terms: &[String], selected: &mut HashSet<usize>, limit: usize| {
            let lists: Vec<&Vec<usize>> = terms.iter().filter_map(|t| term_to_sentences.get(t)).collect();
            let mut cursors: Vec<(usize, usize)> = (0..lists.len()).map(|i| (i, 0)).collect();
            while selected.len() < limit && !cursors.is_empty() {
                let mut active = Vec::new();
                for (li, mut pos) in cursors {
                    if selected.len() >= limit {
                        break;
                    }
                    while pos < lists[li].len() {
                        let idx = lists[li][pos];
                        pos += 1;
                        if selected.insert(idx) {
                            active.push((li, pos));
                            break;
                        }
                    }
                }
                cursors = active;
            }
        };

        let base_limit = max_sentences as usize;
        let mut selected: HashSet<usize> = HashSet::new();
        if opts.include_all_characters {
            for (_, idx) in &honorific_first {
                if *idx < filtered.len() {
                    selected.insert(*idx);
                }
            }
        }
        let bonus = if opts.include_all_characters { selected.len() } else { 0 };
        let effective_limit = base_limit + bonus;
        if !character_terms.is_empty() {
            round_robin(&character_terms, &mut selected, effective_limit);
        }
        if selected.len() < effective_limit && !non_character_terms.is_empty() {
            round_robin(&non_character_terms, &mut selected, effective_limit);
        }
        if effective_limit > 0 && selected.len() < effective_limit {
            let mut remaining: Vec<usize> = (0..filtered.len()).filter(|i| !selected.contains(i)).collect();
            remaining.sort_by(|a, b| scores[*b].partial_cmp(&scores[*a]).unwrap_or(std::cmp::Ordering::Equal));
            let need = effective_limit - selected.len();
            selected.extend(remaining.into_iter().take(need));
        }

        let mut final_indices: Vec<usize> = selected.into_iter().collect();
        final_indices.sort_unstable();

        if opts.include_all_characters {
            // sentence-level dedup: drop a sentence that adds no new term or nearly repeats a kept
            // one, unless it is the only sentence of a character not covered yet
            let index_set: HashSet<usize> = final_indices.iter().copied().collect();
            let mut st: HashMap<usize, HashSet<String>> = HashMap::new();
            for (term, list) in &term_to_sentences {
                for idx in list {
                    if index_set.contains(idx) {
                        st.entry(*idx).or_default().insert(term.clone());
                    }
                }
            }
            let char_set: HashSet<String> = character_terms.iter().cloned().collect();
            let mut covered_chars: HashSet<String> = HashSet::new();
            let mut covered: HashSet<String> = HashSet::new();
            let mut seen_exact: HashSet<String> = HashSet::new();
            let mut kept_keys: Vec<String> = Vec::new();
            let mut kept_indices: HashSet<usize> = HashSet::new();
            for &idx in &final_indices {
                let key = filtered[idx].trim().to_string();
                if key.is_empty() || seen_exact.contains(&key) {
                    continue;
                }
                let empty = HashSet::new();
                let terms_here = st.get(&idx).unwrap_or(&empty);
                let mut is_dup = false;
                if !terms_here.is_empty() && terms_here.is_subset(&covered) {
                    is_dup = true;
                } else if !kept_keys.is_empty() {
                    let klen = char_len(&key);
                    let (min_len, max_len) = ((klen as f64 * 0.7) as usize, (klen as f64 * 1.3) as usize);
                    let key_chars: HashSet<char> = key.chars().collect();
                    for other in &kept_keys {
                        let olen = char_len(other);
                        if olen < min_len || olen > max_len {
                            continue;
                        }
                        let shared = other.chars().collect::<HashSet<char>>().intersection(&key_chars).count();
                        if (shared as f64) < klen as f64 * 0.5 {
                            continue;
                        }
                        if opts.dedup.similarity(&key, other) >= opts.dedup.threshold {
                            is_dup = true;
                            break;
                        }
                    }
                }
                if is_dup && !terms_here.iter().any(|t| char_set.contains(t) && !covered_chars.contains(t)) {
                    continue;
                }
                seen_exact.insert(key.clone());
                kept_keys.push(key);
                kept_indices.insert(idx);
                for t in terms_here {
                    if char_set.contains(t) {
                        covered_chars.insert(t.clone());
                    }
                    covered.insert(t.clone());
                }
            }
            final_indices.retain(|i| kept_indices.contains(i));
            sentence_terms = Some(st);
            character_term_set = Some(char_set);
        }
        filtered = final_indices.iter().map(|&i| filtered[i].clone()).collect();
    }

    let filtered_text = if opts.include_gender_context {
        let window = opts.context_window;
        let all: Vec<&str> = split.split(clean_text).map(str::trim).filter(|s| !s.is_empty()).collect();
        // sentence -> its last position (a dict comprehension keeps the last duplicate)
        let mut position: HashMap<&str, usize> = HashMap::new();
        let mut first_order: Vec<&str> = Vec::new();
        for (i, s) in all.iter().enumerate() {
            if position.insert(*s, i).is_none() {
                first_order.push(*s);
            }
        }
        let locate = |sent: &str| -> Option<usize> {
            let s = sent.trim();
            if let Some(&i) = position.get(s) {
                return Some(i);
            }
            if let Some(found) = first_order.iter().find(|o| o.contains(s) || s.contains(**o)) {
                return position.get(found).copied();
            }
            all.iter().position(|o| o.contains(s) || s.contains(o))
        };
        let mut groups: Vec<String> = Vec::new();
        let mut seeds: Vec<Option<usize>> = Vec::new();
        let mut included: HashSet<usize> = HashSet::new();
        for sent in &filtered {
            let Some(idx) = locate(sent) else {
                groups.push(format!("{sent}\n=== CONTEXT {} END ===", groups.len() + 1));
                seeds.push(None);
                continue;
            };
            if included.contains(&idx) {
                continue;
            }
            let start = idx.saturating_sub(window);
            let end = (idx + window + 1).min(all.len());
            included.extend(start..end);
            groups.push(format!("{}\n=== CONTEXT {} END ===", all[start..end].join(" "), groups.len() + 1));
            seeds.push(Some(idx));
        }
        // window-level dedup (one window per character), with the sentence terms PySide6 keys by
        // the selected sentence's position
        let mut kept_groups: Vec<String> = Vec::new();
        let mut covered: HashSet<String> = HashSet::new();
        let mut covered_chars: HashSet<String> = HashSet::new();
        let empty = HashSet::new();
        for (group, seed) in groups.into_iter().zip(seeds) {
            let terms = match (&sentence_terms, seed) {
                (Some(st), Some(i)) => st.get(&i).unwrap_or(&empty),
                _ => &empty,
            };
            if terms.is_empty() {
                kept_groups.push(group);
                continue;
            }
            let is_char = |t: &String| character_term_set.as_ref().is_some_and(|c| c.contains(t));
            let chars_here: HashSet<&String> = terms.iter().filter(|t| is_char(*t)).collect();
            let char_overlap = chars_here.iter().any(|t| covered_chars.contains(*t));
            let mut drop = if !chars_here.is_empty() {
                char_overlap
            } else {
                terms.is_subset(&covered)
            };
            if drop && terms.iter().any(|t| is_char(t) && !covered_chars.contains(t)) && !char_overlap {
                drop = false;
            }
            if drop {
                continue;
            }
            for t in terms {
                covered.insert(t.clone());
                if is_char(t) {
                    covered_chars.insert(t.clone());
                }
            }
            kept_groups.push(group);
        }
        kept_groups.join("\n\n")
    } else {
        filtered
            .iter()
            .enumerate()
            .map(|(i, s)| format!("{s}\n=== CONTEXT {} END ===", i + 1))
            .collect::<Vec<_>>()
            .join("\n\n")
    };

    FilterResult {
        text: normalize_filtered_text(&filtered_text),
        sentences: filtered.len(),
        frequent_terms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts() -> FilterOptions {
        FilterOptions {
            min_frequency: 2,
            max_sentences: 200,
            include_all_characters: false,
            include_gender_context: false,
            gender_nuance: false,
            context_window: 2,
            dedup: DuplicateConfig::new("auto", 0.9, 0.45),
        }
    }

    #[test]
    fn pattern_tables_load() {
        let p = patterns();
        assert!(p.common.len() > 1000);
        assert!(p.honorifics("korean").iter().any(|h| h == "님"));
        assert!(!p.pronouns("english").is_empty());
        assert!(p.title_match("english", "King Arthur"));
    }

    #[test]
    fn language_detection_follows_the_character_counts() {
        assert_eq!(detect_primary_language("Hello there, Arthur."), "english");
        assert_eq!(detect_primary_language(&"김독자는 말했다. ".repeat(20)), "korean");
        assert_eq!(detect_primary_language(&"彼女は言った。".repeat(10)), "japanese");
        assert_eq!(detect_primary_language("她说"), "chinese");
    }

    #[test]
    fn keeps_sentences_with_candidate_terms_and_marks_them() {
        let text = "Arthur Pendragon walked into the hall. it was raining all day long. \
                    Merlin watched Arthur Pendragon closely. Merlin smiled at the crowd.";
        let r = filter_text_for_glossary(text, &opts());
        assert!(r.text.contains("Arthur Pendragon walked into the hall\n=== CONTEXT 1 END ==="));
        assert!(!r.text.contains("raining"));
        assert_eq!(r.sentences, 3);
        assert!(r.frequent_terms.iter().any(|(t, c)| t == "Arthur Pendragon" && *c == 2));
        assert!(r.frequent_terms.iter().any(|(t, c)| t == "Merlin" && *c == 2));
    }

    #[test]
    fn max_sentences_limits_the_selection() {
        let names = ["Zorvak", "Quilla", "Bremmo", "Tavik", "Oskelin", "Varnu"];
        let mut text = String::new();
        for (i, a) in names.iter().enumerate() {
            for b in &names[i + 1..] {
                text.push_str(&format!("{a} met {b} near the river bank today. "));
            }
        }
        let mut o = opts();
        o.max_sentences = 2;
        let r = filter_text_for_glossary(&text, &o);
        assert_eq!(r.sentences, 2);
        o.max_sentences = 0;
        let all = filter_text_for_glossary(&text, &o);
        assert_eq!(all.sentences, 15);
    }

    #[test]
    fn gender_context_widens_each_sentence_to_a_window() {
        let text = "one two three four five six. Merlin raised the old staff high. \
                    seven eight nine ten eleven. twelve thirteen fourteen fifteen. Merlin left the tower again.";
        let mut o = opts();
        o.include_gender_context = true;
        o.context_window = 1;
        let r = filter_text_for_glossary(text, &o);
        assert!(r.text.starts_with(
            "one two three four five six Merlin raised the old staff high seven eight nine ten eleven\n=== CONTEXT 1 END ==="
        ));
        o.context_window = 0;
        let r = filter_text_for_glossary(text, &o);
        assert!(r.text.starts_with("Merlin raised the old staff high\n=== CONTEXT 1 END ==="));
    }

    #[test]
    fn dynamic_expansion_adds_honorific_names() {
        let mut text = String::new();
        for place in ["도서관", "병원", "식당"] {
            text.push_str(&format!("오늘 아침에 민수님이 {place}에 갔습니다. 저녁에는 지현씨가 {place}에서 돌아왔어요. "));
        }
        for i in 0..20 {
            text.push_str(&format!("철수와 영희가 공원에서 {i}번째로 놀았습니다. "));
        }
        let names = honorific_first_names(
            &text.split(". ").map(|s| s.trim().to_string()).collect::<Vec<_>>(),
            "korean",
            2,
            &DuplicateConfig::new("auto", 0.9, 0.45),
        );
        let found: Vec<&str> = names.iter().map(|(n, _)| n.as_str()).collect();
        assert!(found.contains(&"민수"), "{found:?}");
        assert!(found.contains(&"지현"), "{found:?}");
        let mut o = opts();
        o.max_sentences = 1;
        let plain = filter_text_for_glossary(&text, &o);
        o.include_all_characters = true;
        let expanded = filter_text_for_glossary(&text, &o);
        assert!(expanded.sentences > plain.sentences);
    }

    #[test]
    fn normalization_joins_orphan_quotes() {
        assert_eq!(normalize_filtered_text("a\n\n\n\nb"), "a\nb");
        assert_eq!(normalize_filtered_text("He said\n\n\u{201d}\nnext"), "He said\u{201d}\nnext");
        assert_eq!(normalize_filtered_text("「\n\nHello"), "\n「Hello");
    }
}
