//! Is one part of a source-language name transliterated in its translation? (PySide6
//! `glossary_translit.py`.)
//!
//! Names are carried across languages by sound and ordinary words by meaning, so the glossary's own
//! translation says which part of a multi-word entry is a name (카인 in 카인 에렌하이츠 = Kain
//! Erenheitz) and which a common word (마법사 in 3서클 마법사 = Third-Circle Mage). Hangul and kana
//! are romanized by rule; Han characters cannot be, and `None` means "cannot tell".

use crate::py_text;
use crate::relations_tracking::sequence_ratio;
use std::collections::BTreeSet;
use unicode_normalization::UnicodeNormalization;

const INITIALS: [&str; 19] = [
    "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t",
    "p", "h",
];
const MEDIALS: [&str; 21] = [
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo",
    "we", "wi", "yu", "eu", "ui", "i",
];
const FINALS: [&str; 28] = [
    "", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l", "m", "p",
    "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t",
];

/// Hiragana spellings; the two-character ones are tried first.
const KANA: &[(&str, &str)] = &[
    ("きゃ", "kya"), ("きゅ", "kyu"), ("きょ", "kyo"), ("しゃ", "sha"), ("しゅ", "shu"), ("しょ", "sho"),
    ("ちゃ", "cha"), ("ちゅ", "chu"), ("ちょ", "cho"), ("にゃ", "nya"), ("にゅ", "nyu"), ("にょ", "nyo"),
    ("ひゃ", "hya"), ("ひゅ", "hyu"), ("ひょ", "hyo"), ("みゃ", "mya"), ("みゅ", "myu"), ("みょ", "myo"),
    ("りゃ", "rya"), ("りゅ", "ryu"), ("りょ", "ryo"), ("ぎゃ", "gya"), ("ぎゅ", "gyu"), ("ぎょ", "gyo"),
    ("じゃ", "ja"), ("じゅ", "ju"), ("じょ", "jo"), ("びゃ", "bya"), ("びゅ", "byu"), ("びょ", "byo"),
    ("ぴゃ", "pya"), ("ぴゅ", "pyu"), ("ぴょ", "pyo"), ("ふぁ", "fa"), ("ふぃ", "fi"), ("ふぇ", "fe"),
    ("ふぉ", "fo"), ("てぃ", "ti"), ("でぃ", "di"), ("うぃ", "wi"), ("うぇ", "we"), ("うぉ", "wo"),
    ("ゔぁ", "va"), ("ゔぃ", "vi"), ("ゔぇ", "ve"), ("ゔぉ", "vo"), ("しぇ", "she"), ("じぇ", "je"),
    ("ちぇ", "che"), ("あ", "a"), ("い", "i"), ("う", "u"), ("え", "e"), ("お", "o"), ("か", "ka"),
    ("き", "ki"), ("く", "ku"), ("け", "ke"), ("こ", "ko"), ("さ", "sa"), ("し", "shi"), ("す", "su"),
    ("せ", "se"), ("そ", "so"), ("た", "ta"), ("ち", "chi"), ("つ", "tsu"), ("て", "te"),
    ("と", "to"), ("な", "na"), ("に", "ni"), ("ぬ", "nu"), ("ね", "ne"), ("の", "no"), ("は", "ha"),
    ("ひ", "hi"), ("ふ", "fu"), ("へ", "he"), ("ほ", "ho"), ("ま", "ma"), ("み", "mi"), ("む", "mu"),
    ("め", "me"), ("も", "mo"), ("や", "ya"), ("ゆ", "yu"), ("よ", "yo"), ("ら", "ra"), ("り", "ri"),
    ("る", "ru"), ("れ", "re"), ("ろ", "ro"), ("わ", "wa"), ("を", "o"), ("ん", "n"), ("が", "ga"),
    ("ぎ", "gi"), ("ぐ", "gu"), ("げ", "ge"), ("ご", "go"), ("ざ", "za"), ("じ", "ji"), ("ず", "zu"),
    ("ぜ", "ze"), ("ぞ", "zo"), ("だ", "da"), ("ぢ", "ji"), ("づ", "zu"), ("で", "de"), ("ど", "do"),
    ("ば", "ba"), ("び", "bi"), ("ぶ", "bu"), ("べ", "be"), ("ぼ", "bo"), ("ぱ", "pa"), ("ぴ", "pi"),
    ("ぷ", "pu"), ("ぺ", "pe"), ("ぽ", "po"), ("ゔ", "vu"), ("ぁ", "a"), ("ぃ", "i"), ("ぅ", "u"),
    ("ぇ", "e"), ("ぉ", "o"),
];

fn kana(s: &str) -> Option<&'static str> {
    KANA.iter().find(|(k, _)| *k == s).map(|(_, v)| *v)
}

fn nfkd_first(c: char) -> char {
    std::iter::once(c).nfkd().next().unwrap_or(c)
}

/// `romanize`: Hangul, kana or Latin as lower-case Latin letters; empty when a character has no
/// reading by rule (Han, digits, symbols).
pub fn romanize(part: &str) -> String {
    let part: Vec<char> = py_text::nfkc(part).chars().collect();
    let hira: Vec<char> = part
        .iter()
        .map(|&c| match c as u32 {
            n @ 0x30A1..=0x30F6 => char::from_u32(n - 0x60).unwrap_or(c),
            _ => c,
        })
        .collect();
    let mut out = String::new();
    let mut i = 0;
    while i < part.len() {
        let c = part[i];
        let code = c as u32;
        if (0xAC00..=0xD7A3).contains(&code) {
            let offset = (code - 0xAC00) as usize;
            out.push_str(INITIALS[offset / 588]);
            out.push_str(MEDIALS[(offset % 588) / 28]);
            out.push_str(FINALS[offset % 28]);
            i += 1;
            continue;
        }
        if i + 1 < hira.len() {
            if let Some(r) = kana(&hira[i..i + 2].iter().collect::<String>()) {
                out.push_str(r);
                i += 2;
                continue;
            }
        }
        if let Some(r) = kana(&hira[i].to_string()) {
            out.push_str(r);
        } else if hira[i] == 'っ' || c == 'ー' {
            // gemination and long-vowel marks carry no letter of their own
        } else if py_text::is_alpha(c) && nfkd_first(c).is_ascii() {
            out.push(nfkd_first(c).to_ascii_lowercase());
        } else {
            return String::new();
        }
        i += 1;
    }
    out
}

/// Consonants that loanword spelling treats as interchangeable (리즈 / Liz: r-l, j-z).
fn consonant_class(c: char) -> Option<char> {
    Some(match c {
        'b' | 'p' | 'f' | 'v' => 'B',
        'd' | 't' => 'D',
        'g' | 'k' | 'q' | 'x' => 'K',
        'j' | 'z' | 's' => 'S',
        'l' | 'r' => 'L',
        'm' => 'M',
        'n' => 'N',
        _ => return None,
    })
}

fn vowelish(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'w')
}

/// `consonant_skeleton`: consonant classes in order, vowels and doubled consonants dropped.
pub fn consonant_skeleton(latin: &str, hard_ch: bool, hard_g: bool) -> String {
    let latin = latin
        .to_lowercase()
        .replace("ch", if hard_ch { "k" } else { "s" })
        .replace("sh", "s")
        .replace("th", "t")
        .replace("ph", "f")
        .replace("ng", "n");
    let chars: Vec<char> = latin.chars().collect();
    let mut out: Vec<char> = Vec::new();
    for (i, &c) in chars.iter().enumerate() {
        let before_front_vowel = matches!(chars.get(i + 1), Some('e' | 'i' | 'y'));
        let class = match c {
            'c' => Some(if before_front_vowel { 'S' } else { 'K' }),
            'g' => Some(if hard_g || !before_front_vowel { 'K' } else { 'S' }),
            _ => consonant_class(c),
        };
        if let Some(class) = class {
            if out.last() != Some(&class) {
                out.push(class);
            }
        }
    }
    out.into_iter().collect()
}

/// The word, and the word without the r a non-rhotic speaker drops (George / 조지).
fn word_readings(word: &str) -> BTreeSet<String> {
    let chars: Vec<char> = word.chars().collect();
    let dropped: String = chars
        .iter()
        .enumerate()
        .filter(|(i, c)| **c != 'r' || matches!(chars.get(i + 1), Some('a' | 'e' | 'i' | 'o' | 'u' | 'y')))
        .map(|(_, c)| *c)
        .collect();
    BTreeSet::from([word.to_string(), dropped])
}

fn word_skeletons(word: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for reading in word_readings(word) {
        for hard_ch in [false, true] {
            for hard_g in [false, true] {
                out.insert(consonant_skeleton(&reading, hard_ch, hard_g));
            }
        }
    }
    out
}

/// Without the filler vowel 으 (알렉스 al-rek-seu) and with ㄹㄹ as "ll".
fn spelling_form(roman: &str) -> String {
    let plain = roman.replace("eu", "").replace("lr", "ll");
    if plain.is_empty() {
        roman.to_string()
    } else {
        plain
    }
}

fn head(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn same_onset(roman: &str, word: &str) -> bool {
    let (Some(r), Some(w)) = (roman.chars().next(), word.chars().next()) else {
        return false;
    };
    if r == w || (vowelish(r) && vowelish(w)) || matches!((r, w), ('j', 'y') | ('y', 'j')) {
        return true;
    }
    let first = consonant_skeleton(&head(roman, 2), false, true).chars().next();
    first.is_some() && word_skeletons(&head(word, 2)).iter().any(|sk| sk.chars().next() == first)
}

fn ratio(a: &str, b: &str) -> f64 {
    sequence_ratio(&a.chars().collect::<Vec<_>>(), &b.chars().collect::<Vec<_>>())
}

/// `transliteration_score`: 0..1, how much `word` reads like the romanized part `roman`.
pub fn transliteration_score(roman: &str, word: &str) -> f64 {
    if roman.is_empty() || word.is_empty() || !same_onset(roman, word) {
        return 0.0;
    }
    let plain = spelling_form(roman);
    let spelling = word_readings(word).iter().map(|r| ratio(&plain, r)).fold(0.0, f64::max);
    let skeleton = consonant_skeleton(roman, false, true);
    let skeletons: Vec<String> = word_skeletons(word).into_iter().filter(|s| !s.is_empty()).collect();
    let mut score = if skeleton.is_empty() || skeletons.is_empty() {
        spelling
    } else {
        let sound = skeletons.iter().map(|sk| ratio(&skeleton, sk)).fold(0.0, f64::max);
        0.6 * sound + 0.4 * spelling
    };
    // A transliteration is about as long as what it transliterates.
    let (a, b) = (plain.chars().count() as f64, word.chars().count() as f64);
    let (shorter, longer) = (a.min(b), a.max(b));
    if shorter < 0.6 * longer {
        score *= shorter / (0.6 * longer);
    }
    score
}

const THRESHOLD: f64 = 0.66;

/// `is_transliterated`: whether some word of `translated_name` reads like `part` and no other part
/// of the raw name (`siblings`) reads more like it. `None` when it cannot be judged.
pub fn is_transliterated(part: &str, translated_name: &str, siblings: &[&str]) -> Option<bool> {
    let roman = romanize(part);
    if roman.is_empty() {
        return None;
    }
    let words: Vec<String> = translated_name
        .split(|c: char| !(c.is_ascii_alphabetic() || ('\u{C0}'..='\u{24F}').contains(&c)))
        .filter(|w| !w.is_empty())
        .map(|w| w.nfkd().filter(char::is_ascii).collect::<String>().to_ascii_lowercase())
        .filter(|w| w.len() >= 2)
        .collect();
    if words.is_empty() {
        return None;
    }
    let rivals: Vec<String> = siblings.iter().filter(|s| **s != part).map(|s| romanize(s)).collect();
    Some(words.iter().any(|word| {
        let score = transliteration_score(&roman, word);
        score >= THRESHOLD && !rivals.iter().any(|r| !r.is_empty() && transliteration_score(r, word) > score)
    }))
}