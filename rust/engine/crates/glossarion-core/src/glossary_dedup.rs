//! PySide6's glossary deduplication (`extract_glossary_from_epub.skip_duplicate_entries`): the one
//! function behind extraction, import, Remove Duplicates, glossary refinement and the unified glossary.
//!
//! 1. "Skip identical entries" and "Filter CJK script entries" remove the rows their rules reject.
//! 2. Raw names: a row with the raw name of an earlier row, or one similar to it ("Fuzzy Threshold",
//!    "Duplicate Detection Algorithm"), is folded into it. Rows that say Male and Female for one raw
//!    name both stay while gender tracking is on.
//! 3. Translated names: a row whose translation an earlier row has is folded into that row.
//! 4. "Alias-aware name matching" and the gender tracker's decisions are applied to what is left.
//!
//! A folded row's data replaces the earlier row's data only when it is the richer one
//! ([`DedupSettings::score`]); the earlier raw and translated names always stay.
//!
//! The result depends on the order of the rows, and with more than ten names on the order in which
//! Python walks a set of integers ([`int_set_order`]), so both are kept as they are there.
//! `tests/fixtures/glossary_dedup.json` holds the results PySide6 gives; both sides check it.

use crate::config::ConfigStore;
use crate::gender_tracking as gt;
use crate::glossary::{GlossaryTerm, NewGlossaryTerm};
use crate::glossary_matching::{has_japanese_prose, script_of, Script};
use crate::glossary_rules::{self as rules, percent, CharPattern, DupAlgo, DuplicateConfig, EntryTypes};
use crate::py_text;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

// ─── Names ──────────────────────────────────────────────────────────────────────────────────────

/// `remove_honorifics`' lists, in its order: modern and archaic Korean, Japanese and Chinese.
const HONORIFICS: &str = "\
님 씨 씨는 군 양 선생님 선생 사장님 사장 과장님 과장 대리님 대리 주임님 주임 이사님 이사 부장님 부장 차장님 차장 팀장님 팀장 \
실장님 실장 교수님 교수 박사님 박사 원장님 원장 회장님 회장 소장님 소장 전무님 전무 상무님 상무 이사장님 이사장 \
공 옹 어른 나리 나으리 대감 영감 마님 마마 대군 군 옹주 공주 왕자 세자 영애 영식 도령 낭자 낭군 서방 영감님 대감님 마님 아씨 \
도련님 아가씨 나으리 진사 첨지 영의정 좌의정 우의정 판서 참판 정승 대원군 \
さん さま 様 くん 君 ちゃん せんせい 先生 どの 殿 たん ぴょん ぽん ちん りん せんぱい 先輩 こうはい 後輩 し 氏 ふじん 夫人 かちょう \
課長 ぶちょう 部長 しゃちょう 社長 \
どの 殿 たいゆう 大夫 きみ 公 あそん 朝臣 おみ 臣 むらじ 連 みこと 命 尊 ひめ 姫 みや 宮 おう 王 こう 侯 はく 伯 し 子 だん 男 \
じょ 女 ひこ 彦 ひめみこ 姫御子 すめらみこと 天皇 きさき 后 みかど 帝 \
先生 女士 小姐 老师 师傅 大人 公 君 总 老总 老板 经理 主任 处长 科长 股长 教授 博士 院长 校长 同志 师兄 师姐 师弟 师妹 学长 学姐 \
前辈 阁下 \
公 侯 伯 子 男 王 君 卿 大夫 士 陛下 殿下 阁下 爷 老爷 大人 夫人 娘娘 公子 公主 郡主 世子 太子 皇上 皇后 贵妃 娘子 相公 官人 郎君 \
小姐 姑娘 公公 嬷嬷 大侠 少侠 前辈 晚辈 在下 足下 兄台 仁兄 贤弟 老夫 老朽 本座 本尊 真人 上人 尊者";

/// `remove_honorifics`: the name without one honorific at its end (the longest that fits). A
/// one-character honorific goes only when two characters of the name are left (花子, 公子).
pub fn remove_honorifics(name: &str) -> String {
    static SORTED: OnceLock<Vec<(&'static str, usize)>> = OnceLock::new();
    let sorted = SORTED.get_or_init(|| {
        let mut all: Vec<(&str, usize)> =
            HONORIFICS.split_whitespace().map(|h| (h, h.chars().count())).collect();
        all.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        all
    });
    let name = py_text::strip(name);
    for (honorific, len) in sorted {
        if let Some(rest) = name.strip_suffix(honorific) {
            let rest = py_text::strip(rest);
            if *len == 1 && rest.chars().count() < 2 {
                continue;
            }
            return rest.to_string();
        }
    }
    name.to_string()
}

/// `_raw_names_are_chinese`: true unless kana make up a real share of the names.
pub fn raw_names_are_chinese<'a>(names: impl IntoIterator<Item = &'a str>) -> bool {
    !has_japanese_prose(&names.into_iter().collect::<String>())
}

/// `_extends_short_chinese_name`: one of two names in Chinese characters is the other plus more
/// characters, and the shorter one has at most two (乔治 and 乔治娜 are two people).
fn extends_short_chinese_name(a: &[char], b: &[char]) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    !short.is_empty()
        && short.len() <= 2
        && short.len() < long.len()
        && long.iter().all(|c| script_of(*c) == Script::Han)
        && long.windows(short.len()).any(|w| w == short)
}

/// A name prepared for the comparisons: without honorific and NFC, its lower case, and that with its
/// words sorted when it has several.
struct Name {
    text: String,
    chars: Vec<char>,
    lower: Vec<char>,
    lower_mask: u64,
    sorted: Option<Vec<char>>,
}

/// Which of 64 groups of characters a name has: two names cannot share a character of a group only
/// one of them has.
fn char_mask(chars: &[char]) -> u64 {
    chars.iter().fold(0, |m, c| m | 1 << ((*c as u32).wrapping_mul(0x9E37_79B1) >> 26))
}

impl Name {
    fn new(cleaned: &str) -> Self {
        let text: String = cleaned.nfc().collect();
        let lower = text.to_lowercase();
        let sorted = lower.chars().any(py_text::is_space).then(|| rules::sorted_words(&lower)).filter(|s| *s != lower);
        let lower: Vec<char> = lower.chars().collect();
        Self {
            chars: text.chars().collect(),
            lower_mask: char_mask(&lower),
            lower,
            sorted: sorted.map(|s| s.chars().collect()),
            text,
        }
    }

    fn sorted(&self) -> &[char] {
        self.sorted.as_deref().unwrap_or(&self.lower)
    }
}

// ─── The best match ─────────────────────────────────────────────────────────────────────────────

/// The order in which Python 3 walks a `set` that got these (distinct) integers one by one: exact
/// ties between two candidates go to the one met first.
pub fn int_set_order(items: &[usize]) -> Vec<usize> {
    const PROBES: usize = 9;
    fn slot(table: &[Option<usize>], key: usize) -> usize {
        let mask = table.len() - 1;
        let (mut perturb, mut i) = (key, key & mask);
        loop {
            let probes = if i + PROBES <= mask { PROBES } else { 0 };
            if let Some(free) = (i..=i + probes).find(|j| table[*j].is_none()) {
                return free;
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb)) & mask;
        }
    }
    let mut table: Vec<Option<usize>> = vec![None; 8];
    let mut used = 0usize;
    for &key in items {
        let at = slot(&table, key);
        table[at] = Some(key);
        used += 1;
        if used * 5 >= (table.len() - 1) * 3 {
            let min = if used > 50_000 { used * 2 } else { used * 4 };
            let mut size = 8;
            while size <= min {
                size <<= 1;
            }
            let old = std::mem::replace(&mut table, vec![None; size]);
            for key in old.into_iter().flatten() {
                let at = slot(&table, key);
                table[at] = Some(key);
            }
        }
    }
    table.into_iter().flatten().collect()
}

/// The names seen so far and the types of their rows, for [`DedupSettings::best_match`].
#[derive(Default)]
struct SeenNames {
    names: Vec<Name>,
    /// The row's type is active and has a gender column.
    gendered: Vec<bool>,
}

impl SeenNames {
    fn push(&mut self, name: Name, gendered: bool) {
        self.names.push(name);
        self.gendered.push(gendered);
    }
}

// ─── Settings ───────────────────────────────────────────────────────────────────────────────────

/// The settings a deduplication reads. `glossary_fuzzy_threshold` is used as the user set it: the
/// Strict and Aggressive presets change which algorithms run, not the threshold.
#[derive(Debug, Clone)]
pub struct DedupSettings {
    pub threshold: f64,
    pub algorithms: Vec<DupAlgo>,
    pub partial_weight: f64,
    pub partial_gender_only: bool,
    pub disable_honorifics_filter: bool,
    pub alias_aware: bool,
    pub alias_gender_only: bool,
    pub types: EntryTypes,
    /// "description" is one of the custom columns.
    pub description_active: bool,
    pub skip_identical: bool,
    /// "Filter CJK script entries" for a known non-CJK output language.
    pub cjk_filter: bool,
    /// The book's source is Chinese, Japanese or Korean (None: decided from its raw names).
    pub cjk_source: Option<bool>,
    pub gender_tracking: bool,
}

impl DedupSettings {
    pub fn from_config(cfg: &ConfigStore) -> Self {
        let threshold = cfg.get_f64_any(&["glossary_fuzzy_threshold"], 0.90);
        let dup = DuplicateConfig::from_config(cfg, threshold);
        Self {
            threshold,
            partial_gender_only: dup.partial_gender_only_types.is_some(),
            algorithms: dup.algorithms,
            partial_weight: dup.partial_weight,
            disable_honorifics_filter: cfg.get_bool_any(&["glossary_disable_honorifics_filter"], false),
            alias_aware: cfg.get_bool_any(&["glossary_alias_aware_name_matching"], false),
            alias_gender_only: cfg.get_bool_any(&["glossary_alias_aware_gender_only"], true),
            types: EntryTypes::from_config(cfg),
            description_active: crate::glossary_output::configured_custom_fields(cfg)
                .iter()
                .any(|f| f.trim().eq_ignore_ascii_case("description")),
            skip_identical: crate::glossary_output::skip_identical_entries(cfg),
            cjk_filter: rules::cjk_filter_active(cfg),
            cjk_source: None,
            gender_tracking: !gt::tracking_disabled(cfg),
        }
    }

    fn name(&self, raw: &str) -> Name {
        if self.disable_honorifics_filter {
            Name::new(py_text::strip(raw))
        } else {
            Name::new(&remove_honorifics(raw))
        }
    }

    /// `_dedup_preference_score`: the filled columns with the description column on (an unknown
    /// gender is not one), else only whether the row says a gender.
    pub fn score(&self, row: &Row) -> usize {
        let gender = usize::from(is_trackable(&gt::normalize_gender(&row.gender)));
        if !self.description_active {
            return gender;
        }
        let filled = |s: &str| usize::from(!py_text::strip(s).is_empty());
        gender
            + filled(&row.kind)
            + filled(&row.raw)
            + filled(&row.translated)
            + filled(&row.note)
            + row
                .extra
                .iter()
                .filter(|(k, v)| !k.starts_with('_') && filled(v) == 1)
                .count()
    }

    /// `calculate_similarity_with_config`, or 0 for a score below the threshold.
    fn similarity(&self, a: &Name, a_lower: &CharPattern, b: &Name, partial: bool) -> f64 {
        if a.lower.is_empty() || b.lower.is_empty() {
            return 0.0;
        }
        if a.lower == b.lower {
            return 1.0;
        }
        let mut best: f64 = 0.0;
        for algo in &self.algorithms {
            best = best.max(match algo {
                DupAlgo::Basic => percent(a_lower.lcs(&b.lower), a.lower.len() + b.lower.len()).1 / 100.0,
                DupAlgo::TokenSort => rules::ratio_chars(a.sorted(), b.sorted()),
                // it cannot reach the threshold with a smaller weight
                DupAlgo::Partial if !partial || self.partial_weight < self.threshold => 0.0,
                DupAlgo::Partial => rules::partial_ratio_chars(&a.lower, &b.lower) * self.partial_weight,
                DupAlgo::JaroWinkler => rules::jaro_winkler(&a.text, &b.text),
            });
        }
        best
    }

    /// The names worth a full comparison: the 20 best by whole-name similarity and the 20 best with
    /// sorted words, in Python's set order (`rapidfuzz.process.extract`).
    fn candidates(&self, lower: &CharPattern, name: &Name, seen: &[Name]) -> Vec<usize> {
        let cutoff = ((self.threshold - 0.15) * 100.0).max(50.0);
        let cutoff_fraction = cutoff / 100.0;
        let sorted = name.sorted.as_ref().map(|s| CharPattern::new(s));
        let sorted_mask = name.sorted.as_ref().map(|s| char_mask(s)).unwrap_or(name.lower_mask);
        let score = |pattern: &CharPattern, mask: u64, other: &[char], other_mask: u64| -> Option<f64> {
            let total = pattern.len() + other.len();
            let shared = pattern
                .len()
                .saturating_sub((mask & !other_mask).count_ones() as usize)
                .min(other.len().saturating_sub((other_mask & !mask).count_ones() as usize));
            if ((2 * shared) as f64) < (cutoff_fraction - 1e-9) * total as f64 {
                return None;
            }
            let (fraction, score) = percent(pattern.lcs(other), total);
            (fraction >= cutoff_fraction && score >= cutoff).then_some(score)
        };
        let mut plain: Vec<(f64, usize)> = Vec::new();
        let mut words: Vec<(f64, usize)> = Vec::new();
        for (i, other) in seen.iter().enumerate() {
            let whole = score(lower, name.lower_mask, &other.lower, other.lower_mask);
            plain.extend(whole.map(|s| (s, i)));
            let by_words = match (&sorted, &other.sorted) {
                (None, None) => whole,
                (pattern, _) => {
                    let other_mask = other.sorted.as_ref().map(|s| char_mask(s)).unwrap_or(other.lower_mask);
                    score(pattern.as_ref().unwrap_or(lower), sorted_mask, other.sorted(), other_mask)
                }
            };
            words.extend(by_words.map(|s| (s, i)));
        }
        let mut found: Vec<usize> = Vec::new();
        for mut hits in [plain, words] {
            hits.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (_, i) in hits.into_iter().take(20) {
                if !found.contains(&i) {
                    found.push(i);
                }
            }
        }
        int_set_order(&found)
    }

    /// `_find_best_duplicate_match`: the index of the most similar name in `seen`, when the
    /// similarity reaches the threshold.
    fn best_match(&self, name: &Name, gendered: bool, seen: &SeenNames, chinese: bool) -> Option<usize> {
        if name.lower.is_empty() {
            return None;
        }
        let lower = CharPattern::new(&name.lower);
        let order = if seen.names.len() > 10 {
            self.candidates(&lower, name, &seen.names)
        } else {
            (0..seen.names.len()).collect()
        };
        let mut best: Option<(f64, usize)> = None;
        for i in order {
            let other = &seen.names[i];
            if chinese && extends_short_chinese_name(&name.chars, &other.chars) {
                continue;
            }
            let partial = !self.partial_gender_only || (gendered && seen.gendered[i]);
            let score = self.similarity(name, &lower, other, partial);
            if score >= self.threshold && score > best.map_or(0.0, |(b, _)| b) {
                best = Some((score, i));
            }
        }
        best.map(|(_, i)| i)
    }

    /// `_alias_entry_allowed`.
    fn alias_allowed(&self, kind: &str) -> bool {
        if self.alias_gender_only {
            self.types.has_active_gender(kind)
        } else {
            self.types.is_active(kind)
        }
    }

    fn alias_key(&self, raw: &str) -> String {
        if self.disable_honorifics_filter {
            rules::alias_raw_key(raw)
        } else {
            rules::alias_raw_key(&remove_honorifics(raw))
        }
    }

    /// `_is_exact_raw_gender_variant`: one raw name, once male and once female.
    fn is_gender_variant(&self, a: &Row, b: &Row) -> bool {
        self.gender_tracking
            && py_text::strip(&a.raw) == py_text::strip(&b.raw)
            && (self.types.has_gender(&a.kind) || self.types.has_gender(&b.kind))
            && {
                let (ga, gb) = (gt::normalize_gender(&a.gender), gt::normalize_gender(&b.gender));
                is_binary(&ga) && is_binary(&gb) && ga != gb
            }
    }
}

/// `_gender_is_trackable`.
fn is_trackable(gender: &str) -> bool {
    !matches!(gender, "" | "unknown" | "n/a" | "na" | "none" | "-")
}

fn is_binary(gender: &str) -> bool {
    matches!(gender, "male" | "female")
}

// ─── Rows ───────────────────────────────────────────────────────────────────────────────────────

/// One glossary row while it is deduplicated.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Row {
    /// The input row whose names this row has.
    pub origin: usize,
    pub raw: String,
    pub translated: String,
    pub kind: String,
    pub gender: String,
    /// The description column.
    pub note: String,
    pub extra: BTreeMap<String, String>,
    /// The other input rows folded into this one.
    pub merged: Vec<usize>,
}

impl From<&GlossaryTerm> for Row {
    fn from(t: &GlossaryTerm) -> Self {
        Self {
            raw: t.source.clone(),
            translated: t.translation.clone(),
            kind: t.category.clone(),
            gender: t.gender.clone(),
            note: t.note.clone(),
            extra: t.extra.clone(),
            ..Default::default()
        }
    }
}

impl From<&NewGlossaryTerm> for Row {
    fn from(t: &NewGlossaryTerm) -> Self {
        Self {
            raw: t.source.clone(),
            translated: t.translation.clone(),
            kind: t.category.clone(),
            gender: t.gender.clone(),
            note: t.note.clone(),
            extra: t.extra.clone(),
            ..Default::default()
        }
    }
}

impl Row {
    /// Fold `other` in. With `replace` its data takes over; the names stay (`_dedup_replacement_entry`).
    fn fold(&mut self, other: Row, replace: bool) {
        self.merged.push(other.origin);
        self.merged.extend(other.merged);
        if replace {
            self.kind = other.kind;
            self.gender = other.gender;
            self.note = other.note;
            self.extra = other.extra;
        }
    }

    /// `_align_gender_variant_translation`.
    fn share_translation(&mut self, other: &mut Row) {
        if self.translated.is_empty() {
            self.translated = other.translated.clone();
        } else {
            other.translated = self.translated.clone();
        }
    }
}

/// What a deduplication did: the rows that are left and, for the Description tracker, the
/// `(kept, dropped)` raw names of the rows that were folded into another one.
#[derive(Debug, Clone, Default)]
pub struct Deduped {
    pub rows: Vec<Row>,
    pub folded: Vec<(String, String)>,
}

/// `skip_duplicate_entries`. `tracker`: the glossary's gender tracker.
pub fn deduplicate(settings: &DedupSettings, input: impl IntoIterator<Item = Row>, tracker: Option<&Value>) -> Deduped {
    let mut rows: Vec<Row> = input
        .into_iter()
        .enumerate()
        .map(|(origin, row)| Row { origin, merged: Vec::new(), ..row })
        .collect();
    remove_rejected(settings, &mut rows);
    let mut folded = Vec::new();
    let rows = fold_raw_names(settings, rows, &mut folded);
    let mut rows = fold_translations(settings, rows, &mut folded);
    align_alias_translations(settings, &mut rows);
    if settings.gender_tracking {
        align_variant_translations(settings, &mut rows);
        if let Some(tracker) = tracker {
            rows = collapse_gender_variants(settings, rows, tracker);
        }
    }
    Deduped { rows, folded }
}

/// `_skip_identical_entries` and `_filter_cjk_script_entries`; a book title may stay as it is.
fn remove_rejected(settings: &DedupSettings, rows: &mut Vec<Row>) {
    let is_book = |r: &Row| py_text::strip(&r.kind).eq_ignore_ascii_case("book");
    if settings.skip_identical {
        rows.retain(|r| {
            let raw = py_text::strip(&r.raw);
            raw.is_empty() || raw != py_text::strip(&r.translated) || is_book(r)
        });
    }
    if settings.cjk_filter {
        let cjk_source = settings.cjk_source.unwrap_or_else(|| rules::names_are_cjk(rows.iter().map(|r| r.raw.as_str())));
        rows.retain(|r| rules::cjk_filter_reject(&r.kind, &r.raw, &r.translated, cjk_source).is_none());
    }
}

/// `_skip_raw_name_duplicates_serial`.
fn fold_raw_names(settings: &DedupSettings, rows: Vec<Row>, folded: &mut Vec<(String, String)>) -> Vec<Row> {
    let chinese = raw_names_are_chinese(rows.iter().map(|r| r.raw.as_str()));
    let mut out: Vec<Row> = Vec::with_capacity(rows.len());
    let mut seen = SeenNames::default();
    // the row in `out` and the raw name of each seen name
    let mut seen_rows: Vec<usize> = Vec::new();
    let mut by_raw: HashMap<String, Vec<usize>> = HashMap::new();
    // alias keys of the rows in `out`
    let mut alias_keys: Vec<String> = Vec::new();
    for mut row in rows {
        if row.raw.is_empty() {
            continue;
        }
        if let Some(same_name) = by_raw.get(&row.raw) {
            let gender = gt::normalize_gender(&row.gender);
            let mut same_gender = None;
            let mut variant = None;
            for &i in same_name {
                if gt::normalize_gender(&out[i].gender) == gender {
                    same_gender = Some(i);
                    break;
                }
                if settings.is_gender_variant(&out[i], &row) {
                    variant = Some(i);
                }
            }
            if let (None, Some(i)) = (same_gender, variant) {
                out[i].share_translation(&mut row);
                by_raw.entry(row.raw.clone()).or_default().push(out.len());
                if settings.alias_aware {
                    alias_keys.push(settings.alias_key(&row.raw));
                }
                out.push(row);
                continue;
            }
            let at = same_gender.unwrap_or(same_name[0]);
            let replace = settings.score(&row) > settings.score(&out[at]);
            folded.push((out[at].raw.clone(), row.raw.clone()));
            out[at].fold(row, replace);
            continue;
        }

        let name = settings.name(&row.raw);
        let gendered = settings.types.has_active_gender(&row.kind);
        let mut key = String::new();
        let mut is_alias = false;
        if settings.alias_aware {
            key = settings.alias_key(&row.raw);
            is_alias = settings.alias_allowed(&row.kind)
                && (0..out.len()).any(|i| {
                    settings.alias_allowed(&out[i].kind) && align_alias(&mut out[i], &alias_keys[i], &mut row, &key)
                });
        }
        let found = if is_alias { None } else { settings.best_match(&name, gendered, &seen, chinese) };
        if let Some(i) = found {
            // the first row of that raw name (a gender variant of it is never the target)
            let at = by_raw.get(&out[seen_rows[i]].raw).map_or(seen_rows[i], |v| v[0]);
            let replace = settings.score(&row) > settings.score(&out[at]);
            folded.push((out[at].raw.clone(), row.raw.clone()));
            if replace {
                seen.gendered[i] = gendered;
            }
            out[at].fold(row, replace);
            continue;
        }
        seen.push(name, gendered);
        seen_rows.push(out.len());
        by_raw.entry(row.raw.clone()).or_default().push(out.len());
        if settings.alias_aware {
            alias_keys.push(key);
        }
        out.push(row);
    }
    out
}

/// `_skip_translated_name_duplicates`.
fn fold_translations(settings: &DedupSettings, rows: Vec<Row>, folded: &mut Vec<(String, String)>) -> Vec<Row> {
    let mut out: Vec<Row> = Vec::with_capacity(rows.len());
    let mut seen: HashMap<String, usize> = HashMap::new();
    for mut row in rows {
        let key = py_text::strip(&row.translated.to_lowercase()).to_string();
        if key.is_empty() {
            out.push(row);
            continue;
        }
        let Some(&at) = seen.get(&key) else {
            seen.insert(key, out.len());
            out.push(row);
            continue;
        };
        if settings.is_gender_variant(&out[at], &row) {
            out[at].share_translation(&mut row);
            out.push(row);
            continue;
        }
        let replace = settings.score(&row) > settings.score(&out[at]);
        folded.push((out[at].raw.clone(), row.raw.clone()));
        out[at].fold(row, replace);
    }
    out
}

/// `_align_alias_variant_translation`: when one raw name is the start or the end of the other, the
/// shorter one takes the matching part of the longer one's translation. False when they are no aliases.
fn align_alias(existing: &mut Row, existing_key: &str, new: &mut Row, new_key: &str) -> bool {
    let Some((existing_is_short, position)) = rules::alias_relation(existing_key, new_key) else {
        return false;
    };
    let (short, long) = if existing_is_short { (existing, &*new) } else { (new, &*existing) };
    if let Some(t) = rules::aligned_alias_translation(&short.translated, &long.translated, position) {
        short.translated = t;
    }
    true
}

/// `_harmonize_alias_name_translations`.
fn align_alias_translations(settings: &DedupSettings, rows: &mut [Row]) {
    if !settings.alias_aware {
        return;
    }
    let allowed: Vec<(usize, String)> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| settings.alias_allowed(&r.kind))
        .map(|(i, r)| (i, settings.alias_key(&r.raw)))
        .collect();
    for (n, (i, key)) in allowed.iter().enumerate() {
        for (j, other_key) in &allowed[n + 1..] {
            let (head, tail) = rows.split_at_mut(*j);
            align_alias(&mut head[*i], key, &mut tail[0], other_key);
        }
    }
}

/// `_harmonize_gender_variant_translations`: the male and the female row of one raw name have one
/// translation.
fn align_variant_translations(settings: &DedupSettings, rows: &mut [Row]) {
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, r) in rows.iter().enumerate() {
        let raw = py_text::strip(&r.raw);
        if !raw.is_empty() && settings.types.has_gender(&r.kind) && is_binary(&gt::normalize_gender(&r.gender)) {
            groups.entry(raw.to_string()).or_default().push(i);
        }
    }
    for group in groups.values() {
        let genders: HashSet<String> = group.iter().map(|i| gt::normalize_gender(&rows[*i].gender)).collect();
        if genders.len() < 2 {
            continue;
        }
        if let Some(t) = group.iter().map(|i| rows[*i].translated.clone()).find(|t| !t.is_empty()) {
            for i in group {
                rows[*i].translated = t.clone();
            }
        }
    }
}

/// `collapse_tracked_gender_variants`: one row for each name the tracker saw as male and as female,
/// or whose decision is "Exclude Gender Column", with the gender the tracker resolves to.
pub fn collapse_gender_variants(settings: &DedupSettings, rows: Vec<Row>, tracker: &Value) -> Vec<Row> {
    let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for (i, r) in rows.iter().enumerate() {
        let key = gt::tracker_key(&r.raw);
        if key.is_empty() || !settings.types.has_gender(&r.kind) {
            continue;
        }
        let entry = gt::tracker_entry(tracker, &r.raw);
        if gt::gender_excluded(entry)
            || (is_binary(&gt::normalize_gender(&r.gender)) && gt::has_binary_conflict(entry))
        {
            let at = *index.entry(key.clone()).or_insert(groups.len());
            if at == groups.len() {
                groups.push((key, Vec::new()));
            }
            groups[at].1.push(i);
        }
    }
    let mut rows: Vec<Option<Row>> = rows.into_iter().map(Some).collect();
    for (_, group) in groups {
        let members: Vec<Row> = group.iter().filter_map(|i| rows[*i].take()).collect();
        let first = &members[0];
        let winner = gt::resolved_storage_gender(gt::tracker_entry(tracker, &first.raw), &first.gender);
        // the richest row (the first of equals), with what only another row has filled in
        let mut chosen = first;
        for m in &members[1..] {
            if settings.score(m) > settings.score(chosen) {
                chosen = m;
            }
        }
        let mut row = Row {
            origin: first.origin,
            raw: first.raw.clone(),
            translated: first.translated.clone(),
            merged: first.merged.clone(),
            ..chosen.clone()
        };
        for m in &members {
            for (to, from) in [(&mut row.translated, &m.translated), (&mut row.kind, &m.kind), (&mut row.note, &m.note)] {
                if to.is_empty() {
                    to.clone_from(from);
                }
            }
            for (k, v) in m.extra.iter().filter(|(_, v)| !v.is_empty()) {
                let to = row.extra.entry(k.clone()).or_default();
                if to.is_empty() {
                    to.clone_from(v);
                }
            }
        }
        row.gender = gt::display_gender(&winner);
        for m in &members[1..] {
            row.merged.push(m.origin);
            row.merged.extend(&m.merged);
        }
        rows[group[0]] = Some(row);
    }
    rows.into_iter().flatten().collect()
}

// ─── Merging into a deduplicated glossary ───────────────────────────────────────────────────────

/// `unified_glossary._incremental_merge` after the book's own deduplication: for each row of `book`
/// the row of `existing` it duplicates (the same raw name, else the most similar one). `existing` is
/// not compared with itself.
pub fn match_existing(settings: &DedupSettings, book: &[Row], existing: &[Row]) -> Vec<Option<usize>> {
    let raw_key = |raw: &str| py_text::strip(&py_text::nfc_casefold(raw)).to_string();
    let chinese = raw_names_are_chinese(existing.iter().chain(book).map(|r| r.raw.as_str()));
    let mut seen = SeenNames::default();
    let mut by_raw: HashMap<&str, usize> = HashMap::new();
    let mut by_key: HashMap<String, usize> = HashMap::new();
    for (i, r) in existing.iter().enumerate() {
        seen.push(settings.name(&r.raw), settings.types.has_active_gender(&r.kind));
        by_raw.entry(&r.raw).or_insert(i);
        by_key.entry(raw_key(&r.raw)).or_insert(i);
    }
    book.iter()
        .map(|r| {
            by_key.get(&raw_key(&r.raw)).copied().or_else(|| {
                settings
                    .best_match(&settings.name(&r.raw), settings.types.has_active_gender(&r.kind), &seen, chinese)
                    .map(|i| by_raw[existing[i].raw.as_str()])
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(kind: &str, raw: &str, translated: &str, gender: &str) -> Row {
        Row { kind: kind.into(), raw: raw.into(), translated: translated.into(), gender: gender.into(), ..Default::default() }
    }

    fn settings() -> DedupSettings {
        DedupSettings::from_config(&ConfigStore::new(crate::db::Db::open_in_memory().unwrap()))
    }

    #[test]
    fn honorifics_go_once_and_leave_a_name() {
        for (name, left) in [("유카리님", "유카리"), ("김선생님", "김"), ("花子", "花子"), ("公子", ""), ("李世民王", "李世民"), (" 아서 씨 ", "아서")] {
            assert_eq!(remove_honorifics(name), left, "{name}");
        }
    }

    #[test]
    fn folded_rows_are_accounted_for() {
        let s = settings();
        let out = deduplicate(
            &s,
            [
                row("character", "아서", "Arthur", ""),
                row("character", "아서", "Arthur", "Male"),
                row("term", "검", "Sword", ""),
                row("term", "칼", "sword", ""),
                row("term", "같음", "같음", ""),
            ],
            None,
        );
        assert_eq!(out.rows.len(), 2);
        assert_eq!((out.rows[0].origin, out.rows[0].gender.as_str(), &out.rows[0].merged), (0, "Male", &vec![1]));
        assert_eq!((out.rows[1].raw.as_str(), &out.rows[1].merged), ("검", &vec![3]));
        assert_eq!(out.folded, vec![("아서".to_string(), "아서".to_string()), ("검".to_string(), "칼".to_string())]);
    }

    #[test]
    fn a_name_that_only_extends_a_short_chinese_one_is_its_own() {
        let s = settings();
        let names = |rows: Vec<Row>| deduplicate(&s, rows, None).rows.iter().map(|r| r.raw.clone()).collect::<Vec<_>>();
        assert_eq!(
            names(vec![row("character", "乔治", "George", ""), row("character", "乔治娜", "Georgina", "")]),
            ["乔治", "乔治娜"]
        );
    }
}
