//! Which glossary terms appear in a text: PySide6's `glossary_matching.py`.
//!
//! A term is looked for in the forms of [`term_variants`] (as written, width / case folded, without
//! spaces, without a name honorific, its parts) and must not be glued inside a longer word: Latin
//! by word boundaries, Hangul by the particle, copula and ending tables, kana by the switch between
//! hiragana and katakana, and hanzi only for one-character names, since Chinese is written without
//! spaces. A Chinese name that is there only as a piece of a longer glossary name is left out later
//! (`glossary_compressor::drop_covered_names`).
//!
//! `tests/fixtures/glossary_request.json` holds the results PySide6 gives; both sides check it.

use crate::glossary_rules::StrictScope;
use crate::glossary_translit::is_transliterated;
use crate::py_text;
use std::collections::{HashMap, HashSet};

// ─── Script classification ──────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Script {
    Latin,
    Hangul,
    Han,
    Kana,
    Digit,
    Other,
}

impl Script {
    pub fn is_cjk(self) -> bool {
        matches!(self, Script::Hangul | Script::Han | Script::Kana)
    }
}

pub fn script_of(c: char) -> Script {
    match c as u32 {
        n if n < 128 => {
            if c.is_ascii_digit() {
                Script::Digit
            } else if c.is_ascii_alphabetic() {
                Script::Latin
            } else {
                Script::Other
            }
        }
        0xAC00..=0xD7A3 | 0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F => Script::Hangul,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF => Script::Han,
        0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9D => Script::Kana,
        _ if py_text::is_digit(c) => Script::Digit,
        _ if py_text::is_alpha(c) => Script::Latin,
        _ => Script::Other,
    }
}

pub fn is_cjk_char(c: char) -> bool {
    script_of(c).is_cjk()
}

/// The dominant script of a term, which picks its word-edge rule. Kana beats Han: 太郎さん is Japanese.
pub fn term_script(term: &str) -> Script {
    let mut counts: Vec<(Script, usize)> = Vec::new();
    for c in term.chars() {
        let s = script_of(c);
        if matches!(s, Script::Other | Script::Digit) {
            continue;
        }
        match counts.iter_mut().find(|(k, _)| *k == s) {
            Some((_, n)) => *n += 1,
            None => counts.push((s, 1)),
        }
    }
    let has = |s: Script| counts.iter().any(|(k, _)| *k == s);
    if has(Script::Kana) && has(Script::Han) {
        return Script::Kana;
    }
    let mut best = (Script::Other, 0);
    for (s, n) in counts {
        if n > best.1 {
            best = (s, n);
        }
    }
    best.0
}

// ─── Tables ─────────────────────────────────────────────────────────────────────────────────────

/// Korean particles: 루나는, 루나에게. A name is normally followed by one with no space.
const KOREAN_PARTICLES: &[&str] = &[
    "으로부터", "에게서", "한테서", "이라고", "께서", "부터", "까지", "에게", "한테", "에서", "보다", "처럼", "마저", "조차",
    "밖에", "으로", "이랑", "이나", "라고", "라며", "이며", "든지", "이든", "커녕", "은", "는", "이", "가", "을", "를",
    "와", "과", "의", "에", "도", "만", "로", "랑", "나", "야", "아", "님", "씨", "들", "군", "양", "여", "고",
];

/// Nouns and endings that attach straight to a noun (로켓같은, 펄스때문에); whole terms of two or
/// more syllables only, as are the copula and everything below it.
const KOREAN_BOUND_NOUNS: &[&str] = &[
    "하고", "마다", "만큼", "대로", "때문", "끼리", "따위", "따윈", "다운", "같", "답", "뿐", "쯤", "째", "측", "쪽",
    "네", "께",
];

/// The copula 이다 fused onto a noun: 아논입니다, 수장인 페데리코, 소녀였다.
const KOREAN_COPULAS: &[&str] = &[
    "입니", "이에요", "예요", "이었", "였", "이다", "이라", "이란", "이고", "이면", "이니", "이지", "이죠", "이네", "이냐",
    "이잖", "이겠", "이던", "이군", "이구", "구나", "군요", "니까", "지만", "지요", "라", "란", "인", "일", "임", "죠",
    "냐", "잖", "겠",
];
/// 다 counts only as a word-final ending: 라베다 / 친구다고, not 구름다리.
const KOREAN_DA_FOLLOWERS: &str = "고는면니만며가";

/// 하다 / 되다 and friends make a noun a verb (오염된, 록온하고); never attached to a person's name.
const KOREAN_VERBALIZERS: &[&str] = &[
    "시키", "시킨", "시켜", "시켰", "당하", "당한", "당해", "당했", "스러", "스럽", "스런", "하", "한", "할", "함", "합",
    "해", "했", "된", "되", "될", "됐", "돼", "됨", "됩", "받", "적",
];
/// Sino-Korean prefixes that build a compound on a term (중장갑, 반기업).
const KOREAN_NOUN_PREFIXES: &str = "반핵초중";
/// One-syllable noun suffixes (장갑판, 완충재).
const KOREAN_NOUN_SUFFIXES: &str = "판재줄류형용권성식";

const JAPANESE_PARTICLES: &[&str] = &[
    "から", "まで", "より", "です", "でし", "だっ", "だけ", "など", "って", "たち", "さえ", "しか", "こそ", "にも", "には",
    "とは", "では", "は", "が", "を", "に", "へ", "と", "で", "も", "の", "や", "か", "ね", "よ", "な", "だ", "ら",
];
const JAPANESE_LEFT_PARTICLES: &str = "はがをにへとでものやか";

/// A function word cannot be half of a compound noun, so it marks a word edge: 宋家的人.
const CHINESE_FUNCTION_WORDS: &[&str] = &[
    "的", "地", "得", "了", "着", "过", "之", "是", "有", "没", "不", "在", "和", "与", "及", "或", "而", "但",
    "则", "也", "就", "还", "又", "却", "都", "把", "被", "给", "对", "向", "从", "到", "为", "由", "跟", "比",
    "用", "里", "中", "上", "下", "内", "外", "前", "后", "间", "们", "者", "呢", "吗", "吧", "啊", "嘛", "呀",
    "么",
];
/// What follows a subject: 小明说, 小明忽然, 小明脸色一变.
const CHINESE_SUBJECT_FOLLOWERS: &str = "说道笑看走想问答叫喊听见来去站坐点摇皱叹忽突连忙立已正这那便将会能要可很最更太竟才刚曾只倒仍依似如像等带拿抬伸转回望盯瞪低沉怒微轻冷淡心脸眼身手";
/// What may stand directly left of a one-character Han name: 是白, 姓白, 老白.
const HAN_SINGLE_LEFT_OPENERS: &str = "的地得了着过是有在和与及或而但则也就还又却都把被给对向从到为由跟比用呢吗吧啊嘛呀这那说道问叫喊请让姓老小阿";
/// Plural markers and the kinship / rank words used as forms of address: 萧炎哥哥, 太郎先輩.
const HAN_NAME_SUFFIXES: &[&str] = &[
    "お嬢様", "哥哥", "姐姐", "弟弟", "妹妹", "大哥", "大姐", "师兄", "师姐", "师弟", "师妹", "师叔", "师伯", "師兄", "師姐",
    "師弟", "師妹", "前辈", "前輩", "少爷", "少爺", "殿下", "陛下", "閣下", "阁下", "先輩", "師匠", "隊長", "団長", "将軍",
    "王子", "王女", "達", "等", "们", "們", "哥", "姐", "兄", "弟", "妹", "叔", "伯", "爷", "爺", "嬢", "卿", "姫",
];

/// Honorifics that attach to a name, in the order they are tried.
pub const HONORIFIC_SUFFIXES: &[&str] = &[
    "선생님", "사부님", "스님", "선배", "후배", "공주", "왕자", "아씨", "도령", "대감", "나리", "누나", "언니", "오빠", "형",
    "님", "씨", "ちゃん", "さん", "くん", "さま", "先生", "どの", "たん", "様", "殿", "君", "氏", "先生", "小姐", "大人",
    "公子", "姑娘", "师父", "老师", "夫人", "-sensei", "-chan", "-sama", "-san", "-kun", "-nim", "-ssi",
];

const CHINESE_SINGLE_SURNAMES: &str = "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危";
const CHINESE_COMPOUND_SURNAMES: &[&str] = &[
    "司马", "欧阳", "上官", "诸葛", "慕容", "皇甫", "尉迟", "公孙", "轩辕", "令狐", "南宫", "东方", "西门", "独孤", "完颜",
    "赫连", "澹台", "公羊", "钟离", "长孙", "宇文", "百里", "呼延", "东郭", "南门", "羊舌", "微生", "梁丘", "左丘", "段干",
    "端木", "夏侯",
];

fn starts_with_any(s: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| s.starts_with(p))
}

// ─── Settings and evidence ──────────────────────────────────────────────────────────────────────

/// A single character of a name.
pub const TIER_WEAK: i32 = 0;
/// A part of two or more characters of a multi-part term.
pub const TIER_TOKEN: i32 = 1;
/// The term without a name honorific.
pub const TIER_HONORIFIC: i32 = 2;
/// The term without its spaces and middle dots.
pub const TIER_DESPACED: i32 = 3;
/// Width and case folded.
pub const TIER_NORM: i32 = 4;
/// The term as written.
pub const TIER_EXACT: i32 = 5;

const SHORT_CJK_LEN: usize = 2;
const WEAK_TOKEN_MAX_HITS: usize = 3;
const HONORIFIC_MIN_RESIDUAL: usize = 2;

fn tier_name(tier: i32) -> &'static str {
    match tier {
        TIER_WEAK => "weak_token",
        TIER_TOKEN => "token",
        TIER_HONORIFIC => "honorific",
        TIER_DESPACED => "despaced",
        TIER_NORM => "normalized",
        _ => "exact",
    }
}

/// `MatchConfig`: the parts of it that differ between requests. The rest are PySide6's defaults,
/// which no setting changes.
#[derive(Debug, Clone)]
pub struct MatchConfig {
    pub min_tier: i32,
    pub allow_weak_token: bool,
    /// Verb endings and noun affixes built on a term count (오염된); off for the unified glossary.
    pub derived_forms: bool,
    /// Whether the text spaces its Korean words. OCR text does not (부록의마왕), so there a term of
    /// two or more syllables counts wherever it is.
    pub hangul_spaced: bool,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self { min_tier: TIER_TOKEN, allow_weak_token: true, derived_forms: true, hangul_spaced: true }
    }
}

// ─── The text ───────────────────────────────────────────────────────────────────────────────────

/// One form of the text (as written, folded, or without spaces).
#[derive(Debug, Default)]
pub struct Hay {
    pub text: String,
    /// The maximal `[A-Za-z0-9_]+` runs: rules out most Latin terms without a search.
    words: HashSet<String>,
    japanese: bool,
}

impl Hay {
    fn new(text: String) -> Self {
        let words = text.split(|c| !is_word(c)).filter(|w| !w.is_empty()).map(str::to_string).collect();
        let japanese = has_japanese_prose(&text);
        Self { text, words, japanese }
    }
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// What "despacing" removes: white space and the dots between the parts of a transliterated name.
pub fn is_despaced_char(c: char) -> bool {
    py_text::is_space(c) || matches!(c, '\u{30FB}' | '\u{B7}' | '\u{2022}' | '\u{2027}')
}

fn despace(s: &str) -> String {
    s.chars().filter(|c| !is_despaced_char(*c)).collect()
}

/// `prepare_source_text`: the forms and the reject sets of one chapter.
#[derive(Debug, Default)]
pub struct Prepared {
    pub text: Hay,
    pub norm: Hay,
    pub despaced: Hay,
    cjk_chars: HashMap<char, usize>,
    cjk_bigrams: HashSet<(char, char)>,
}

impl Prepared {
    pub fn new(text: &str) -> Self {
        let norm = py_text::casefold(&py_text::nfkc(text));
        let mut cjk_chars = HashMap::new();
        let mut cjk_bigrams = HashSet::new();
        let mut prev = None;
        for c in norm.chars() {
            if is_cjk_char(c) {
                *cjk_chars.entry(c).or_insert(0) += 1;
                if let Some(p) = prev {
                    cjk_bigrams.insert((p, c));
                }
                prev = Some(c);
            } else {
                prev = None;
            }
        }
        Self {
            text: Hay::new(text.to_string()),
            despaced: Hay::new(despace(&norm)),
            norm: Hay::new(norm),
            cjk_chars,
            cjk_bigrams,
        }
    }

    fn haystacks(&self, tier: i32) -> [Option<&Hay>; 2] {
        match tier {
            TIER_EXACT => [Some(&self.text), None],
            TIER_DESPACED => [Some(&self.despaced), Some(&self.norm)],
            _ => [Some(&self.norm), Some(&self.text)],
        }
    }

    /// A check of the first characters that rules most terms out.
    fn cannot_match(&self, variant: &str) -> bool {
        let mut chars = variant.chars();
        match (chars.next(), chars.next()) {
            (Some(a), None) => is_cjk_char(a) && !self.cjk_chars.contains_key(&a),
            (Some(a), Some(b)) => is_cjk_char(a) && is_cjk_char(b) && !self.cjk_bigrams.contains(&(a, b)),
            _ => true,
        }
    }
}

// ─── Word edges ─────────────────────────────────────────────────────────────────────────────────

#[derive(PartialEq, Eq, Clone, Copy)]
enum Kana {
    Hira,
    Kata,
    No,
}

fn kana_kind(c: char) -> Kana {
    match c as u32 {
        0x3040..=0x309F => Kana::Hira,
        0x30A0..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9D => Kana::Kata,
        _ => Kana::No,
    }
}

/// `_has_japanese_prose`: kana make up a real share (5%) of the kana and kanji. The middle dot is
/// skipped: Chinese text uses it inside transliterated names.
pub(crate) fn has_japanese_prose(text: &str) -> bool {
    let (mut kana, mut han) = (0usize, 0usize);
    for c in text.chars().filter(|c| *c as u32 >= 0x3040) {
        if c != '\u{30FB}' && kana_kind(c) != Kana::No {
            kana += 1;
        } else if script_of(c) == Script::Han {
            han += 1;
        }
    }
    kana > 0 && kana as f64 >= (kana + han) as f64 * 0.05
}

fn is_hangul(c: Option<char>) -> bool {
    c.is_some_and(|c| script_of(c) == Script::Hangul)
}

/// Does this text, right after a Korean noun, mark the end of that noun?
fn korean_tail_is_boundary(tail: &str, derived: bool, relaxed: bool) -> bool {
    let first = tail.chars().next();
    if !is_hangul(first) {
        return true;
    }
    if starts_with_any(tail, KOREAN_PARTICLES) || starts_with_any(tail, HONORIFIC_SUFFIXES) {
        return true;
    }
    if !relaxed {
        return false;
    }
    if starts_with_any(tail, KOREAN_BOUND_NOUNS) || starts_with_any(tail, KOREAN_COPULAS) {
        return true;
    }
    if first == Some('다') {
        let after = tail.chars().nth(1);
        if !is_hangul(after) || after.is_some_and(|c| KOREAN_DA_FOLLOWERS.contains(c)) {
            return true;
        }
    }
    derived && starts_with_any(tail, KOREAN_VERBALIZERS)
}

/// How a term is matched: what its entry is and how much of it `term` is.
#[derive(Clone, Copy)]
struct Form {
    /// The entry has a gender or a gender-enabled type.
    is_name: bool,
    /// The whole term or the term minus an honorific, not one part of it.
    whole: bool,
    /// The whole term, honorific included.
    full: bool,
}

struct Edge {
    script: Script,
    len: usize,
    is_name: bool,
    relaxed: bool,
    derived: bool,
}

fn left_is_clean(before: &str, at: &str, e: &Edge) -> bool {
    let mut back = before.chars().rev();
    let Some(prev) = back.next() else {
        return true;
    };
    let prev_script = script_of(prev);
    if !prev_script.is_cjk() {
        return true;
    }
    match e.script {
        Script::Hangul => {
            prev_script != Script::Hangul
                // A Sino-Korean prefix that itself begins the word is a compound built on the term.
                || (e.derived && e.len >= 2 && KOREAN_NOUN_PREFIXES.contains(prev) && !is_hangul(back.next()))
        }
        // 明白 and 空白 are not the surname 白; 擦剑 "wipe the sword" is the item 剑.
        Script::Han => e.len != 1 || !e.is_name || HAN_SINGLE_LEFT_OPENERS.contains(prev),
        Script::Kana => {
            if prev_script != Script::Kana {
                return true;
            }
            let first = at.chars().next().map(kana_kind).unwrap_or(Kana::No);
            kana_kind(prev) != first || (first == Kana::Hira && JAPANESE_LEFT_PARTICLES.contains(prev))
        }
        _ => true,
    }
}

fn right_is_clean(term: &str, tail: &str, e: &Edge) -> bool {
    let Some(next) = tail.chars().next() else {
        return true;
    };
    let next_script = script_of(next);
    if !next_script.is_cjk() {
        return true;
    }
    match e.script {
        Script::Hangul => {
            next_script != Script::Hangul
                || korean_tail_is_boundary(tail, e.derived, e.relaxed)
                // 장갑판을, 완충재다: the term and one noun suffix that itself ends the word.
                || (e.derived
                    && e.len >= 2
                    && KOREAN_NOUN_SUFFIXES.contains(next)
                    && korean_tail_is_boundary(&tail[next.len_utf8()..], e.derived, e.relaxed))
        }
        Script::Han => {
            starts_with_any(tail, HONORIFIC_SUFFIXES)
                || starts_with_any(tail, HAN_NAME_SUFFIXES)
                || starts_with_any(tail, CHINESE_FUNCTION_WORDS)
                || CHINESE_SUBJECT_FOLLOWERS.contains(next)
                || next_script != Script::Han
        }
        Script::Kana => {
            if starts_with_any(tail, HONORIFIC_SUFFIXES) || next_script != Script::Kana {
                return true;
            }
            let last = term.chars().next_back().map(kana_kind).unwrap_or(Kana::No);
            kana_kind(next) != last || (last == Kana::Hira && starts_with_any(tail, JAPANESE_PARTICLES))
        }
        _ => true,
    }
}

/// `_cjk_occurrence_is_clean`: `term` occurs in the text (the caller checked) at least once without
/// being glued inside a longer word.
fn cjk_occurrence_is_clean(hay: &Hay, term: &str, script: Script, cfg: &MatchConfig, form: Form) -> bool {
    let len = term.chars().count();
    if len > SHORT_CJK_LEN {
        return true;
    }
    if script == Script::Hangul && form.full && len >= 2 && !cfg.hangul_spaced {
        return true;
    }
    if script == Script::Han && len >= 2 && !hay.japanese {
        // Chinese is written without spaces and what may follow a name is open ended, so a table of
        // verbs and particles drops real names (利奥 in 利奥拔出长剑).
        return true;
    }
    let relaxed = form.whole && len >= 2;
    let edge = Edge {
        script,
        len,
        is_name: form.is_name,
        relaxed,
        // Verb endings never attach to a person's name: 유리한 "favourable" is not 유리.
        derived: relaxed && cfg.derived_forms && !form.is_name,
    };
    let text = &hay.text;
    let step = term.chars().next().map(char::len_utf8).unwrap_or(1);
    let mut start = 0;
    while let Some(found) = text[start..].find(term) {
        let at = start + found;
        let (before, rest) = text.split_at(at);
        if left_is_clean(before, rest, &edge) && right_is_clean(term, &rest[term.len()..], &edge) {
            return true;
        }
        if script == Script::Han && !(len == 1 && form.is_name) {
            // A surname directly to the left is evidence of its own that this is a name.
            let mut back = before.chars().rev();
            if let Some(prev) = back.next() {
                if CHINESE_SINGLE_SURNAMES.contains(prev) {
                    return true;
                }
                if let Some(first) = back.next() {
                    if CHINESE_COMPOUND_SURNAMES.contains(&String::from_iter([first, prev]).as_str()) {
                        return true;
                    }
                }
            }
        }
        start = at + step;
    }
    false
}

/// `build_term_pattern(term).search(text, from)`: the term with a word boundary at each end that is
/// an ASCII letter or digit.
pub fn find_with_boundaries(text: &str, term: &str, from: usize) -> Option<usize> {
    let first = term.chars().next()?;
    let left = first.is_ascii_alphanumeric();
    let right = term.chars().next_back().is_some_and(|c| c.is_ascii_alphanumeric());
    let mut start = from;
    while let Some(found) = text.get(start..)?.find(term) {
        let at = start + found;
        let left_ok = !left || !text[..at].chars().next_back().is_some_and(is_word);
        let right_ok = !right || !text[at + term.len()..].chars().next().is_some_and(is_word);
        if left_ok && right_ok {
            return Some(at);
        }
        start = at + first.len_utf8();
    }
    None
}

/// False when a term that starts with an ASCII letter or digit needs a word the text does not have.
fn first_word_present(hay: &Hay, term: &str) -> bool {
    if !term.starts_with(|c: char| c.is_ascii_alphanumeric()) {
        return true;
    }
    let end = term.find(|c| !is_word(c)).unwrap_or(term.len());
    if end == term.len() && term.ends_with('_') {
        return true;
    }
    hay.words.contains(&term[..end])
}

fn text_contains_variant(hay: &Hay, variant: &str, cfg: &MatchConfig, form: Form) -> bool {
    let script = term_script(variant);
    if script.is_cjk() {
        return hay.text.contains(variant) && cjk_occurrence_is_clean(hay, variant, script, cfg, form);
    }
    first_word_present(hay, variant) && find_with_boundaries(&hay.text, variant, 0).is_some()
}

// ─── The forms of a term ────────────────────────────────────────────────────────────────────────

/// `strip_name_honorific`: the term without one trailing name honorific, or None.
fn strip_name_honorific(term: &str) -> Option<String> {
    let suffix = HONORIFIC_SUFFIXES.iter().find(|s| s.len() < term.len() && term.ends_with(**s))?;
    let residual = term[..term.len() - suffix.len()].trim_matches([' ', '-']);
    let min = if residual.is_ascii() { HONORIFIC_MIN_RESIDUAL.max(3) } else { HONORIFIC_MIN_RESIDUAL };
    (residual.chars().count() >= min).then(|| residual.to_string())
}

/// `name_parts`: the separately usable parts of a normalized multi-part name (アリス・リデル,
/// ジャン＝ジャック); a hyphen does not part a name.
pub fn name_parts(term: &str) -> Vec<&str> {
    term.split(|c| is_despaced_char(c) || c == '=').filter(|p| !p.is_empty()).collect()
}

/// `term_variants`: the forms to look for with the tier each is evidence of, strongest first.
pub fn term_variants(term: &str) -> Vec<(String, i32)> {
    let term = py_text::strip(term);
    let mut out: Vec<(String, i32)> = Vec::new();
    if term.is_empty() {
        return out;
    }
    let mut add = |value: &str, tier: i32| {
        let value = py_text::strip(value);
        if !value.is_empty() && !out.iter().any(|(v, t)| *t == tier && v == value) {
            out.push((value.to_string(), tier));
        }
    };
    let base = py_text::casefold(&py_text::nfkc(term));
    add(term, TIER_EXACT);
    add(&base, TIER_NORM);
    if base.contains(is_despaced_char) && term_script(&base).is_cjk() {
        add(&despace(&base), TIER_DESPACED);
    }
    if let Some(stripped) = strip_name_honorific(&base) {
        add(&stripped, TIER_HONORIFIC);
    }
    let parts = name_parts(&base);
    if parts.len() > 1 {
        for part in parts {
            add(part, if part.chars().nth(1).is_some() { TIER_TOKEN } else { TIER_WEAK });
        }
    }
    out
}

/// The strongest evidence found for a term, and why it was (not) accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchResult {
    pub matched: bool,
    pub tier: i32,
    pub rule: &'static str,
    pub reject_reason: &'static str,
}

impl MatchResult {
    fn no(reject_reason: &'static str) -> Self {
        Self { matched: false, tier: -1, rule: "", reject_reason }
    }
}

/// `match_term`: the strongest tier at which the term is present. `part_allowed` can veto a match
/// on one part of a multi-part term.
fn match_variants(
    prepared: &Prepared,
    variants: &[(String, i32)],
    is_name: bool,
    cfg: &MatchConfig,
    part_allowed: Option<&dyn Fn(&str) -> bool>,
) -> MatchResult {
    if variants.is_empty() {
        return MatchResult::no("");
    }
    let mut reject = "no_occurrence";
    for (variant, tier) in variants {
        let tier = *tier;
        if tier < cfg.min_tier {
            reject = "below_min_tier";
            continue;
        }
        if prepared.cannot_match(variant) {
            continue;
        }
        let form = Form { is_name, whole: tier > TIER_TOKEN, full: tier >= TIER_DESPACED };
        let found = prepared
            .haystacks(tier)
            .into_iter()
            .flatten()
            .any(|hay| text_contains_variant(hay, variant, cfg, form));
        if !found {
            if variant.chars().count() <= SHORT_CJK_LEN && term_script(variant).is_cjk() {
                reject = "cjk_boundary";
            } else if variant.is_ascii() {
                reject = "word_boundary";
            }
            continue;
        }
        if tier <= TIER_TOKEN && part_allowed.is_some_and(|allowed| !allowed(variant)) {
            reject = "generic_name_part";
            continue;
        }
        if tier == TIER_WEAK {
            // A lone 미 or 李 counts for a name when it is rare in the chapter.
            let hits = variant.chars().next().and_then(|c| prepared.cjk_chars.get(&c)).copied().unwrap_or(0);
            let refused = if !cfg.allow_weak_token || !is_name {
                "weak_token_disabled"
            } else if variant.is_ascii() {
                "weak_token_ascii"
            } else if hits > WEAK_TOKEN_MAX_HITS {
                "weak_token_too_common"
            } else {
                ""
            };
            if !refused.is_empty() {
                reject = refused;
                continue;
            }
        }
        return MatchResult { matched: true, tier, rule: tier_name(tier), reject_reason: "" };
    }
    MatchResult::no(reject)
}

/// `match_term` for one term.
pub fn match_term(prepared: &Prepared, term: &str, is_name: bool, cfg: &MatchConfig) -> MatchResult {
    match_variants(prepared, &term_variants(term), is_name, cfg, None)
}

// ─── Whole-term scope ───────────────────────────────────────────────────────────────────────────

/// `GlossaryNameIndex`: may one part of a gender-enabled entry's name stand for the entry?
#[derive(Debug, Default)]
pub struct NameIndex {
    own: HashSet<String>,
    share: HashMap<String, usize>,
}

fn fold_name(value: &str) -> String {
    py_text::strip(&py_text::casefold(&py_text::nfkc(value))).to_string()
}

impl NameIndex {
    const SHARED_LIMIT: usize = 3;

    pub fn add(&mut self, raw_name: &str) {
        let folded = fold_name(raw_name);
        if folded.is_empty() {
            return;
        }
        let parts: HashSet<&str> = name_parts(&folded).into_iter().collect();
        if parts.len() > 1 {
            for part in parts {
                *self.share.entry(part.to_string()).or_insert(0) += 1;
            }
        }
        self.own.insert(folded);
    }

    /// Not an entry of its own, a number or a form of address; then transliterated in the entry's
    /// translation (카인 / Kain, not 마법사 / Mage), or, when that cannot be judged, not shared by
    /// three or more entries.
    pub fn is_name_part(&self, part: &str, translated_name: &str, raw_name: &str) -> bool {
        let part = fold_name(part);
        if part.is_empty() || self.own.contains(&part) || part.chars().any(py_text::is_digit) {
            return false;
        }
        if HONORIFIC_SUFFIXES
            .iter()
            .any(|s| py_text::casefold(&py_text::nfkc(s)).trim_start_matches('-') == part)
        {
            return false;
        }
        let raw = fold_name(raw_name);
        match is_transliterated(&part, translated_name, &name_parts(&raw)) {
            Some(verdict) => verdict,
            None => self.share.get(&part).copied().unwrap_or(0) < Self::SHARED_LIMIT,
        }
    }
}

/// `ScopedMatcher`: precise matching with the whole-term scope applied.
#[derive(Debug)]
pub struct ScopedMatcher<'a> {
    pub prepared: &'a Prepared,
    pub cfg: MatchConfig,
    pub scope: StrictScope,
    pub index: Option<NameIndex>,
}

impl ScopedMatcher<'_> {
    /// `translated_name` is what lets a name part be recognised; None requires the whole term (when
    /// `term` is itself the translation).
    pub fn matches(&self, term: &str, is_name: bool, entry_type: &str, translated_name: Option<&str>) -> MatchResult {
        let variants = term_variants(term);
        if !self.scope.covers(entry_type, is_name) {
            return match_variants(self.prepared, &variants, is_name, &self.cfg, None);
        }
        let floor = |tier: i32| MatchConfig {
            min_tier: self.cfg.min_tier.max(tier),
            allow_weak_token: false,
            ..self.cfg.clone()
        };
        let whole = match_variants(self.prepared, &variants, is_name, &floor(TIER_HONORIFIC), None);
        let (Some(index), Some(translated), true, false) = (&self.index, translated_name, is_name, whole.matched) else {
            return whole;
        };
        // A person is usually referred to by one part of their name.
        let allowed = |part: &str| index.is_name_part(part, translated, term);
        let part = match_variants(self.prepared, &variants, true, &floor(TIER_TOKEN), Some(&allowed));
        if part.matched || part.reject_reason == "generic_name_part" {
            part
        } else {
            whole
        }
    }
}

// ─── "Exclude Already-Applied" ──────────────────────────────────────────────────────────────────

/// `glossary_usage.prepare_translated_output_text`: the translated text an entry's translation is
/// looked for in.
#[derive(Debug, Default)]
pub struct TranslatedText {
    text: String,
    folded: String,
}

fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut space = false;
    for c in s.chars() {
        if py_text::is_space(c) {
            if !space {
                out.push(' ');
            }
            space = true;
        } else {
            out.push(c);
            space = false;
        }
    }
    out
}

/// `fold_match_text`.
fn fold_match_text(s: &str) -> String {
    let folded = py_text::casefold(&py_text::nfkc(s));
    let spaced: String = folded.chars().map(|c| if py_text::is_alnum(c) { c } else { ' ' }).collect();
    py_text::strip(&collapse_spaces(&spaced)).to_string()
}

/// The term with no ASCII letter, digit or underscore on either side.
fn contains_whole_word(text: &str, term: &str) -> bool {
    let step = term.chars().next().map(char::len_utf8).unwrap_or(1);
    let mut start = 0;
    while let Some(found) = text[start..].find(term) {
        let at = start + found;
        if !text[..at].chars().next_back().is_some_and(is_word)
            && !text[at + term.len()..].chars().next().is_some_and(is_word)
        {
            return true;
        }
        start = at + step;
    }
    false
}
impl TranslatedText {
    pub fn new(text: &str) -> Self {
        let text = py_text::casefold(&collapse_spaces(text));
        let folded = fold_match_text(&text);
        Self { text, folded }
    }

    /// `_output_contains_term_prepared`: a Latin term as whole words, anything else anywhere.
    pub fn contains(&self, term: &str) -> bool {
        let term = py_text::casefold(&collapse_spaces(py_text::strip(term)));
        let (Some(first), Some(last)) = (term.chars().next(), term.chars().next_back()) else {
            return false;
        };
        if term.is_ascii() && (first.is_ascii_alphanumeric() || last.is_ascii_alphanumeric()) {
            if contains_whole_word(&self.text, &term) {
                return true;
            }
        } else if self.text.contains(&term) {
            return true;
        }
        let folded = fold_match_text(&term);
        if folded.is_empty() || self.folded.is_empty() {
            return false;
        }
        if folded.is_ascii() {
            contains_whole_word(&self.folded, &folded)
        } else {
            self.folded.contains(&folded)
        }
    }
}