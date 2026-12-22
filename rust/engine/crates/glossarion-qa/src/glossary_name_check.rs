//! Glossary Name Check (Experimental), ported from `src/glossary_name_check.py`.
//!
//! For every glossary entry whose raw name occurs in a source chapter, the translated chapter
//! should contain the entry's translated name. When it does not, the output is searched for a
//! close spelling the model used instead (`Walter Argent` for glossary `Valter Argent`, `Gang
//! Si-hyeon` for `Kang Si-hyeon`). The names in the output come from a named-entity model (NER,
//! [`NameTagger`], run by the translator crate on ONNX Runtime) only: where NER cannot run, no
//! names are checked (the caller logs why).
//!
//! Plurals, honorific suffixes, possessives and sentence words glued to a name ("But Yoo So-jeong")
//! are never reported as drift. Only character entries with exactly one close variant are fixed
//! automatically (Auto-fix strength 1); everything else is reported.
//!
//! Used by the translation run (`glossary_name_check`: after each saved chapter, and on the chapter
//! titles, TOC labels and book metadata before the book is built) and by the QA scanner
//! (`qa_scanner_settings.check_glossary_names`). Every check of a file replaces that file's record
//! in `glossary_name_check/findings.json`; `glossary_name_check/report.html` is rewritten from it.

use fancy_regex::Regex as FancyRegex;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use crate::checks::unescape_entities;
use crate::hunter::sequence_ratio;

// ---------------------------------------------------------------------------------------------
// Word lists and patterns
// ---------------------------------------------------------------------------------------------

/// Sentence words a capitalized run can start with ("But Yoo So-jeong").
const LEADING_WORDS: &[&str] = &[
    "a", "after", "ah", "although", "an", "and", "as", "at", "because", "before", "but", "by", "even",
    "for", "from", "he", "her", "his", "how", "i", "if", "in", "is", "it", "just", "my", "no", "now", "of",
    "oh", "on", "or", "our", "put", "she", "since", "so", "still", "that", "the", "their", "then", "they",
    "this", "though", "to", "until", "was", "we", "well", "what", "when", "where", "while", "who", "why",
    "with", "yes", "yet", "you", "your", "i'm", "it's", "that's", "there", "here", "i'd", "i'll", "i've",
];

pub const KIND_VARIANT: &str = "variant";
pub const KIND_AMBIGUOUS: &str = "ambiguous";
pub const KIND_MISSING: &str = "missing";
/// Raw names shorter than this are only fixed automatically when the variant differs in spacing /
/// hyphens.
pub const SHORT_RAW: usize = 3;
/// "Auto-fix strength" (`glossary_name_check_autofix_level`).
pub const AUTOFIX_CONSERVATIVE: u8 = 1;
pub const AUTOFIX_BALANCED: u8 = 2;
pub const AUTOFIX_AGGRESSIVE: u8 = 3;
/// "Skip plural / tense exclusion for" default: the built-in gender types but titles.
pub const DEFAULT_INFLECTION_SKIP_TYPES: &[&str] = &["character", "nicknames"];
/// The most "Chapters checked at once" (`glossary_name_check_workers`; 0 = Auto) takes.
pub const MAX_CHAPTER_WORKERS: usize = 32;

pub const LAYER_EXTENSION: &str = "Glossary Extension";
pub const LAYER_GLOBAL: &str = "Global Glossary";
/// Enable Unified Glossary's shared file (`glossary_name_check.LAYER_UNIFIED`).
pub const LAYER_UNIFIED: &str = "Unified Glossary";

const APOSTROPHE_FORMS: &str = "(?:'|’|&#39;|&#x27;|&apos;|&rsquo;|&#8217;)";

fn re(pattern: &'static str, cell: &'static OnceLock<Regex>) -> &'static Regex {
    cell.get_or_init(|| Regex::new(&py_pattern(pattern)).expect("valid name check pattern"))
}

fn fancy(pattern: &'static str, cell: &'static OnceLock<FancyRegex>) -> &'static FancyRegex {
    cell.get_or_init(|| FancyRegex::new(&py_pattern(pattern)).expect("valid name check pattern"))
}

fn roman_or_number() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"^(?:[IVXLCDM]+|\d+)$", &C)
}

/// Honorific suffixes joined with a hyphen ("So-jeong-ssi", "Minho-gong").
fn honorific_suffix() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(
        r"(?i)-(?:ssi|nim|gong|eonni|unnie|onni|oppa|hyung|hyeong|noona|nuna|sunbae|seonbae|sama|san|kun|chan|sensei|senpai|dono|jie|jiejie|ge|gege|xiong|shixiong|shijie|shifu|shizun|ah|ya)$",
        &C,
    )
}

fn possessive() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"(?:'s|’s|'|’)$", &C)
}

fn tag_re() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"<[^>]+>", &C)
}

fn drop_blocks() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"(?is)<script\b[^>]*>.*?</script\s*>|<style\b[^>]*>.*?</style\s*>", &C)
}

/// A tag, or a whole script / style block (`apply_fixes` never touches either).
fn markup_piece() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"(?is)<(?:script|style)\b[^>]*>.*?</(?:script|style)\s*>|<[^>]+>", &C)
}

fn capitalized_run() -> &'static FancyRegex {
    static C: OnceLock<FancyRegex> = OnceLock::new();
    fancy(
        r"(?<![\w'’\-])([A-Z][\w'’\-]*(?:\s+(?:(?:von|van|de|del|di|la|le|of|du)\s+)?[A-Z][\w'’\-]*)*)",
        &C,
    )
}

fn separator_re() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"[\s\-]+", &C)
}

fn note_re() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"\s*[\(\[][^\)\]]*[\)\]]", &C)
}

fn ascii_letter() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"[A-Za-z]", &C)
}

fn whitespace_run() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"\s+", &C)
}

// ---------------------------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------------------------

/// Python's `\w`.
fn is_word(c: char) -> bool {
    py_is_word(c)
}

/// `str.casefold()` (the cases that differ from lowercasing in names: ß, final sigma).
pub fn casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            _ => out.extend(c.to_lowercase()),
        }
    }
    out
}

/// Case and apostrophe style do not make a different name (Yuka’s / Yuka's).
fn fold(text: &str) -> String {
    casefold(text).replace(['’', '‘'], "'")
}

/// `_norm`: casefolded letters only (no punctuation, spaces, underscores or digits).
pub fn norm(text: &str) -> String {
    casefold(text).chars().filter(|&c| py_is_word(c) && c != '_' && !py_is_decimal(c)).collect()
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// Translated chapter markup as text: script / style blocks dropped, tags as spaces, entities
/// decoded.
pub fn html_to_text(markup: &str) -> String {
    let text = drop_blocks().replace_all(markup, " ");
    unescape_entities(&tag_re().replace_all(&text, " "))
}

/// `html.escape(quote=False)`.
fn escape_text(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// `html.escape` (quotes included).
fn escape_attr(s: &str) -> String {
    escape_text(s).replace('"', "&quot;").replace('\'', "&#x27;")
}

/// Glossary translations may carry notes: "Yeomra Turyong (Minho Namgung)".
fn clean_translation(name: &str) -> String {
    note_re().replace_all(name, "").trim().to_string()
}

fn is_leading_word(w: &str) -> bool {
    let f = casefold(w).replace('’', "'");
    LEADING_WORDS.contains(&f.as_str())
}

/// "S-Sophia" (a stutter) is "Sophia".
fn strip_stutter(word: &str) -> String {
    let ch: Vec<char> = word.chars().collect();
    if ch.len() >= 3
        && ch[0].is_ascii_alphabetic()
        && ch[1] == '-'
        && ch[2].is_ascii_alphabetic()
        && ch[2].eq_ignore_ascii_case(&ch[0])
    {
        return ch[2..].iter().collect();
    }
    word.to_string()
}

/// A capitalized run without the sentence words around it, a possessive, an honorific suffix or a
/// stutter.
fn clean_candidate(run: &str) -> String {
    let mut words: Vec<String> = run.split_whitespace().map(String::from).collect();
    while words.len() > 1 && is_leading_word(&words[0]) {
        words.remove(0);
    }
    // ...and end with one ("Sister-in-law In", "Al'Shel I'd")
    while words.len() > 1 && words.last().map(|w| is_leading_word(w)).unwrap_or(false) {
        words.pop();
    }
    if words.is_empty() {
        return String::new();
    }
    let last = words.len() - 1;
    words[last] = possessive().replace(&words[last], "").into_owned();
    words[last] = honorific_suffix().replace(&words[last], "").into_owned();
    words[0] = strip_stutter(&words[0]);
    words.into_iter().filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// True when two normalized names differ only by an English plural ending.
fn is_inflection(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let (short, long) = if char_len(a) <= char_len(b) { (a, b) } else { (b, a) };
    long == format!("{short}s")
        || long == format!("{short}es")
        || (short.ends_with('y') && long == format!("{}ies", &short[..short.len() - 1]))
}

/// `re.split(pattern, text)` with the separators kept: `[word, sep, word, sep, word]`.
fn split_keep(text: &str, pattern: &Regex) -> Vec<String> {
    let mut out = Vec::new();
    let mut last = 0;
    for m in pattern.find_iter(text) {
        out.push(text[last..m.start()].to_string());
        out.push(m.as_str().to_string());
        last = m.end();
    }
    out.push(text[last..].to_string());
    out
}

/// Every place `needle` starts in `hay` (overlapping) where the characters around it pass.
fn find_bounded(
    hay: &str,
    needle: &str,
    before_ok: impl Fn(Option<char>) -> bool,
    after_ok: impl Fn(&str) -> bool,
) -> bool {
    if needle.is_empty() {
        return after_ok(hay);
    }
    let mut from = 0;
    while from <= hay.len() {
        let Some(i) = hay[from..].find(needle) else {
            return false;
        };
        let start = from + i;
        let prev = hay[..start].chars().next_back();
        if before_ok(prev) && after_ok(&hay[start + needle.len()..]) {
            return true;
        }
        let step = hay[start..].chars().next().map(char::len_utf8).unwrap_or(1);
        from = start + step;
    }
    false
}

fn next_is_word(rest: &str) -> bool {
    rest.chars().next().map(is_word).unwrap_or(false)
}

// ---------------------------------------------------------------------------------------------
// English plurals and verb forms ("NER plural exclusion" / "NER tense exclusion")
// ---------------------------------------------------------------------------------------------
// Compared word by word: "Heroes of the Sword" is "Hero of the Sword", "Beastmen" is "Beastman".
// Regular endings by rule; irregular and classical forms only from these lists (a suffix rule
// would read "Morales" as the plural of "Moralis" and hide a real misspelling).

const IRREGULAR_PLURALS: &[(&str, &[&str])] = &[
    ("man", &["men"]), ("woman", &["women"]), ("child", &["children"]), ("person", &["people", "persons"]),
    ("foot", &["feet"]), ("tooth", &["teeth"]), ("goose", &["geese"]), ("mouse", &["mice"]), ("louse", &["lice"]),
    ("ox", &["oxen"]), ("die", &["dice"]), ("brother", &["brethren"]), ("staff", &["staves"]), ("dwarf", &["dwarves"]),
    ("succubus", &["succubi"]), ("incubus", &["incubi"]), ("magus", &["magi"]), ("fungus", &["fungi"]),
    ("cactus", &["cacti"]), ("cyclops", &["cyclopes"]), ("nucleus", &["nuclei"]), ("radius", &["radii"]),
    ("alumnus", &["alumni"]), ("stimulus", &["stimuli"]), ("focus", &["foci"]), ("genius", &["genii"]),
    ("golem", &["golems"]), ("seraph", &["seraphim"]), ("cherub", &["cherubim"]), ("phenomenon", &["phenomena"]),
    ("criterion", &["criteria"]), ("automaton", &["automata"]), ("larva", &["larvae"]), ("nebula", &["nebulae"]),
    ("formula", &["formulae"]), ("antenna", &["antennae"]), ("vertebra", &["vertebrae"]), ("crisis", &["crises"]),
    ("axis", &["axes"]), ("thesis", &["theses"]), ("oasis", &["oases"]), ("analysis", &["analyses"]),
    ("basis", &["bases"]), ("matrix", &["matrices"]), ("vertex", &["vertices"]), ("index", &["indices"]),
    ("appendix", &["appendices"]), ("datum", &["data"]), ("medium", &["media"]), ("stratum", &["strata"]),
    ("curriculum", &["curricula"]),
];

/// Heads that keep their irregular plural inside a compound ("Beastman" -> "Beastmen").
const COMPOUND_PLURAL_HEADS: &[&str] = &["man", "woman", "child", "foot", "tooth", "mouse", "goose"];

/// Irregular verbs common in titles and skills: base -> past / participle forms. Forms that are
/// also an ordinary noun or a common name (rose, saw, left, ground, ...) are left out.
const IRREGULAR_VERBS: &[(&str, &[&str])] = &[
    ("fall", &["fell", "fallen"]), ("rise", &["risen"]), ("arise", &["arose", "arisen"]), ("slay", &["slew", "slain"]),
    ("awake", &["awoke", "awoken"]), ("wake", &["woke", "woken"]), ("forsake", &["forsook", "forsaken"]),
    ("break", &["broke", "broken"]), ("choose", &["chose", "chosen"]), ("begin", &["began", "begun"]),
    ("bite", &["bitten"]), ("blow", &["blew", "blown"]), ("bring", &["brought"]), ("burn", &["burnt"]),
    ("buy", &["bought"]), ("catch", &["caught"]), ("come", &["came"]), ("do", &["did", "done"]), ("draw", &["drew", "drawn"]),
    ("drink", &["drank", "drunk"]), ("drive", &["drove", "driven"]), ("eat", &["ate", "eaten"]), ("fight", &["fought"]),
    ("flee", &["fled"]), ("fly", &["flew", "flown"]), ("forbid", &["forbade", "forbidden"]), ("forget", &["forgot", "forgotten"]),
    ("forgive", &["forgave", "forgiven"]), ("freeze", &["froze", "frozen"]), ("give", &["gave", "given"]),
    ("go", &["went", "gone"]), ("grow", &["grew", "grown"]), ("hang", &["hung"]), ("hide", &["hid", "hidden"]),
    ("hold", &["held"]), ("keep", &["kept"]), ("know", &["knew", "known"]), ("lose", &["lost"]), ("make", &["made"]),
    ("ride", &["rode", "ridden"]), ("run", &["ran"]), ("see", &["seen"]), ("seek", &["sought"]), ("shake", &["shook", "shaken"]),
    ("shine", &["shone"]), ("shoot", &["shot"]), ("sing", &["sang", "sung"]), ("sink", &["sank", "sunk"]),
    ("sleep", &["slept"]), ("speak", &["spoke", "spoken"]), ("spin", &["spun"]), ("stand", &["stood"]),
    ("steal", &["stole", "stolen"]), ("strike", &["struck", "stricken"]), ("swear", &["swore", "sworn"]),
    ("take", &["took", "taken"]), ("teach", &["taught"]), ("tear", &["tore", "torn"]), ("think", &["thought"]),
    ("throw", &["threw", "thrown"]), ("wear", &["wore", "worn"]), ("weave", &["wove", "woven"]), ("weep", &["wept"]),
    ("win", &["won"]), ("write", &["wrote", "written"]), ("become", &["became"]), ("overcome", &["overcame"]),
    ("undo", &["undid", "undone"]), ("fear", &["feared"]), ("bless", &["blessed", "blest"]), ("curse", &["cursed", "curst"]),
];

const VOWELS: &str = "aeiou";

fn is_vowel(c: char) -> bool {
    VOWELS.contains(c)
}

fn ends_any(w: &str, ends: &[&str]) -> bool {
    ends.iter().any(|e| w.ends_with(e))
}

fn irregular_plurals(word: &str) -> &'static [&'static str] {
    IRREGULAR_PLURALS.iter().find(|(s, _)| *s == word).map(|(_, p)| *p).unwrap_or(&[])
}

fn irregular_verbs(word: &str) -> &'static [&'static str] {
    IRREGULAR_VERBS.iter().find(|(s, _)| *s == word).map(|(_, p)| *p).unwrap_or(&[])
}

/// The plurals of a lower-case word: regular endings, -ves, -oes, the lists above.
fn plural_forms(word: &str) -> HashSet<String> {
    let mut forms = HashSet::new();
    // -s / -x / -z / -sh take -es only ("Foxes"), -ch either ("Monarchs", "Witches")
    if !ends_any(word, &["s", "x", "z", "sh"]) {
        forms.insert(format!("{word}s"));
    }
    if ends_any(word, &["s", "x", "z", "ch", "sh"]) {
        forms.insert(format!("{word}es"));
    }
    let ch: Vec<char> = word.chars().collect();
    if ch.len() > 2 && word.ends_with('y') && !is_vowel(ch[ch.len() - 2]) {
        forms.insert(format!("{}ies", &word[..word.len() - 1]));
    }
    if word.ends_with('o') {
        forms.insert(format!("{word}es"));
    }
    if word.ends_with("fe") {
        forms.insert(format!("{}ves", &word[..word.len() - 2]));
    } else if word.ends_with('f') && !word.ends_with("ff") {
        forms.insert(format!("{}ves", &word[..word.len() - 1]));
    }
    forms.extend(irregular_plurals(word).iter().map(|s| s.to_string()));
    for head in COMPOUND_PLURAL_HEADS {
        if word.ends_with(head) && ch.len() > head.len() + 1 {
            let stem = &word[..word.len() - head.len()];
            forms.extend(irregular_plurals(head).iter().map(|p| format!("{stem}{p}")));
        }
    }
    forms
}

/// A word that takes a plural: three letters or more with a vowel, or one of the lists; never a
/// letter grade ("S Rank" / "SS Rank" are two ranks).
fn pluralizable(word: &str) -> bool {
    IRREGULAR_PLURALS.iter().any(|(s, _)| *s == word)
        || (char_len(word) >= 3 && word.chars().any(|c| "aeiouy".contains(c)))
}

fn is_plural_pair(a: &str, b: &str) -> bool {
    a != b
        && ((plural_forms(a).contains(b) && pluralizable(a)) || (plural_forms(b).contains(a) && pluralizable(b)))
}

/// Past and present forms of a lower-case verb (at least 3 letters by rule; the irregular list).
fn verb_forms(word: &str) -> HashSet<String> {
    let mut forms: HashSet<String> = irregular_verbs(word).iter().map(|s| s.to_string()).collect();
    let ch: Vec<char> = word.chars().collect();
    let n = ch.len();
    if n < 3 || !ch.iter().all(|&c| py_is_alpha(c)) {
        return forms;
    }
    forms.insert(if ends_any(word, &["s", "x", "z", "ch", "sh"]) { format!("{word}es") } else { format!("{word}s") });
    let double = !"aeiouwxy".contains(ch[n - 1]) && is_vowel(ch[n - 2]) && !is_vowel(ch[n - 3]);
    if word.ends_with('e') {
        forms.insert(format!("{word}d"));
        forms.insert(if !ends_any(word, &["ee", "ye", "oe"]) {
            format!("{}ing", &word[..word.len() - 1])
        } else {
            format!("{word}ing")
        });
        if word.ends_with("ie") {
            forms.insert(format!("{}ying", &word[..word.len() - 2]));
        }
    } else if word.ends_with('y') && !is_vowel(ch[n - 2]) {
        let stem = &word[..word.len() - 1];
        forms.insert(format!("{stem}ied"));
        forms.insert(format!("{stem}ies"));
        forms.insert(format!("{word}ing"));
    } else {
        forms.insert(format!("{word}ed"));
        forms.insert(format!("{word}ing"));
        if double {
            let last = ch[n - 1];
            forms.insert(format!("{word}{last}ed"));
            forms.insert(format!("{word}{last}ing"));
        }
    }
    forms
}

/// The base forms a lower-case word could be a form of ("awakened" -> "awaken").
fn verb_bases(word: &str) -> HashSet<String> {
    let mut bases = HashSet::from([word.to_string()]);
    let n = char_len(word);
    for ending in ["ing", "ed", "es", "s", "d"] {
        if word.ends_with(ending) && n >= ending.len() + 3 {
            let stem = &word[..word.len() - ending.len()];
            bases.insert(stem.to_string());
            bases.insert(format!("{stem}e"));
            let sc: Vec<char> = stem.chars().collect();
            if sc.len() > 3 && sc[sc.len() - 1] == sc[sc.len() - 2] {
                bases.insert(sc[..sc.len() - 1].iter().collect()); // stopped -> stop
            }
            if (ending == "ed" || ending == "es") && stem.ends_with('i') {
                bases.insert(format!("{}y", &stem[..stem.len() - 1])); // buried -> bury
            }
            if ending == "ing" && stem.ends_with('y') {
                bases.insert(format!("{}ie", &stem[..stem.len() - 1])); // dying -> die
            }
        }
    }
    bases
}

/// Every form of each irregular verb, its base included (computed once).
fn irregular_verb_families() -> &'static Vec<HashSet<String>> {
    static C: OnceLock<Vec<HashSet<String>>> = OnceLock::new();
    C.get_or_init(|| {
        IRREGULAR_VERBS
            .iter()
            .map(|(base, forms)| {
                let mut all: HashSet<String> = forms.iter().map(|s| s.to_string()).collect();
                all.insert(base.to_string());
                all.extend(verb_forms(base));
                all
            })
            .collect()
    })
}

/// Two forms of one verb (one may be the base form): "Fallen" / "Fell", "Awakened" / "Awakening".
fn is_tense_pair(a: &str, b: &str) -> bool {
    if a == b {
        return false;
    }
    if verb_forms(a).contains(b) || verb_forms(b).contains(a) {
        return true;
    }
    let (ba, bb) = (verb_bases(a), verb_bases(b));
    for base in ba.intersection(&bb) {
        let mut forms = verb_forms(base);
        forms.insert(base.clone());
        if forms.contains(a) && forms.contains(b) {
            return true;
        }
    }
    irregular_verb_families().iter().any(|both| both.contains(a) && both.contains(b))
}

/// The plurals and the singulars of a lower-case word ("beastmen" -> "beastman").
fn plural_alternatives(word: &str) -> HashSet<String> {
    let mut out = plural_forms(word);
    let endings: [(&str, &[&str]); 4] = [("ies", &["y"]), ("ves", &["f", "fe"]), ("es", &[""]), ("s", &[""])];
    for (ending, singulars) in endings {
        if let Some(stem) = word.strip_suffix(ending) {
            out.extend(singulars.iter().map(|s| format!("{stem}{s}")));
        }
    }
    for (single, plurals) in IRREGULAR_PLURALS {
        if plurals.contains(&word) {
            out.insert(single.to_string());
        }
    }
    let n = char_len(word);
    for head in COMPOUND_PLURAL_HEADS {
        for plural in irregular_plurals(head) {
            if word.ends_with(plural) && n > plural.len() + 1 {
                out.insert(format!("{}{head}", &word[..word.len() - plural.len()]));
            }
        }
    }
    out.into_iter().filter(|f| !f.is_empty() && is_plural_pair(word, f)).collect()
}

/// The other forms of the verb a lower-case word may be a form of ("fallen" -> "fell", "falling").
fn verb_alternatives(word: &str) -> HashSet<String> {
    let mut bases = verb_bases(word);
    for (base, forms) in IRREGULAR_VERBS {
        if forms.contains(&word) {
            bases.insert(base.to_string());
        }
    }
    let mut out = HashSet::new();
    for base in &bases {
        out.extend(verb_forms(base));
        out.insert(base.clone());
    }
    out.into_iter().filter(|f| f != word && is_tense_pair(word, f)).collect()
}

/// Spellings of `expected` (folded) with one word in another plural / verb form, and with "will
/// <verb>" in another tense (or back); [`inflected_same`] decides which of them count.
fn inflected_forms(expected: &str, plurals: bool, tenses: bool) -> BTreeSet<String> {
    let folded = fold(expected);
    let parts = split_keep(folded.trim(), separator_re());
    let words: Vec<String> = parts.iter().step_by(2).cloned().collect();
    let mut out = BTreeSet::new();
    for (i, word) in words.iter().enumerate() {
        let mut forms = HashSet::new();
        if plurals {
            forms.extend(plural_alternatives(word));
        }
        if tenses {
            forms.extend(verb_alternatives(word));
        }
        for form in forms {
            let s: String = parts
                .iter()
                .enumerate()
                .map(|(j, p)| if j == 2 * i { form.as_str() } else { p.as_str() })
                .collect();
            out.insert(s);
        }
    }
    if tenses {
        for i in 1..words.len() {
            if words[i] == "will" && i + 1 < words.len() {
                for form in verb_alternatives(&words[i + 1]) {
                    let mut v: Vec<&str> = words[..i].iter().map(String::as_str).collect();
                    v.push(&form);
                    v.extend(words[i + 2..].iter().map(String::as_str));
                    out.insert(v.join(" "));
                }
            } else if words[i] != "will" {
                for form in verb_alternatives(&words[i]) {
                    let mut v: Vec<&str> = words[..i].iter().map(String::as_str).collect();
                    v.push("will");
                    v.push(&form);
                    v.extend(words[i + 1..].iter().map(String::as_str));
                    out.insert(v.join(" "));
                }
            }
        }
    }
    out
}

/// A generated form, as it is: no further ending ("Crown Princes" is not in "Crown Princess") and
/// not right after an apostrophe ("S Ranking" is not in "Hari's ranking").
fn form_present(form: &str, folded_text: &str, match_numbers: bool) -> bool {
    let digit_start = form.chars().next().map(py_is_digit).unwrap_or(false);
    find_bounded(
        folded_text,
        form,
        |prev| match prev {
            None => true,
            Some(p) if match_numbers && digit_start => !py_is_decimal(p),
            Some(p) => !(is_word(p) || p == '\''),
        },
        |rest| !next_is_word(rest),
    )
}

/// `expected` occurs in `text` in another plural / verb form ("The Beastmen ran" for "Beastman").
fn inflected_present(
    expected: &str,
    text: &str,
    plurals: bool,
    tenses: bool,
    names: &HashSet<String>,
    match_numbers: bool,
) -> bool {
    let folded = fold(text);
    inflected_forms(expected, plurals, tenses).iter().any(|form| {
        folded.contains(form.as_str())
            && inflected_same(expected, form, plurals, tenses, names)
            && form_present(form, &folded, match_numbers)
    })
}

fn name_words(name: &str) -> Vec<String> {
    separator_re().split(name.trim()).filter(|w| !w.is_empty()).map(fold).collect()
}

/// The word breaks of a name, a hyphen apart from a space ("Half-Elf" is not spaced like "Half Elf").
fn separators(name: &str) -> Vec<char> {
    separator_re()
        .find_iter(name.trim())
        .map(|m| if m.as_str().contains('-') { '-' } else { ' ' })
        .collect()
}

/// `candidate` is the glossary name `expected` in another plural (`plurals`) or verb form
/// (`tenses`), word by word. A spacing / hyphen respelling is not (that stays a finding). The tense
/// rule changes one word only, never into a word that is itself a glossary name (`names`), and
/// reads "will <verb>" as a past / present form only inside a title of three words or more.
fn inflected_same(expected: &str, candidate: &str, plurals: bool, tenses: bool, names: &HashSet<String>) -> bool {
    let (ew, cw) = (name_words(expected), name_words(candidate));
    if ew.is_empty() || cw.is_empty() {
        return false;
    }
    if ew.len() == cw.len() {
        let pairs: Vec<(&String, &String)> = ew.iter().zip(cw.iter()).filter(|(x, y)| x != y).collect();
        if pairs.is_empty() || separators(expected) != separators(candidate) {
            return false; // the same words, or a spacing / hyphen respelling as well: a finding
        }
        if plurals && pairs.iter().all(|(x, y)| is_plural_pair(x, y)) {
            return true;
        }
        if tenses && pairs.len() == 1 {
            let (x, y) = pairs[0];
            return !names.contains(&norm(y)) && !names.contains(&norm(x)) && is_tense_pair(x, y);
        }
        return false;
    }
    if !tenses || ew.len().abs_diff(cw.len()) != 1 {
        return false;
    }
    let (longer, shorter) = if ew.len() > cw.len() { (&ew, &cw) } else { (&cw, &ew) };
    for i in 1..longer.len().saturating_sub(1) {
        // future: "Who Will Return" / "Who Returned"
        if longer[i] == "will"
            && longer.len() >= 3
            && longer[..i] == shorter[..i]
            && longer[i + 2..] == shorter[i + 1..]
            && is_tense_pair(&longer[i + 1], &shorter[i])
        {
            return !names.contains(&norm(&shorter[i]));
        }
    }
    false
}

/// `expected` in `text`, with an English plural ending allowed; a name that starts with a number
/// glued to the word before it ("the72 Demon Kings") is there (`match_numbers`).
fn expected_present(expected: &str, text: &str, match_numbers: bool) -> bool {
    let folded = fold(expected);
    let hay = fold(text);
    let digit_start = folded.chars().next().map(py_is_digit).unwrap_or(false);
    find_bounded(
        &hay,
        &folded,
        |prev| match prev {
            None => true,
            Some(p) if match_numbers && digit_start => !py_is_decimal(p),
            Some(p) => !is_word(p),
        },
        |rest| {
            !next_is_word(rest)
                || rest.strip_prefix('s').map(|r| !next_is_word(r)).unwrap_or(false)
                || rest.strip_prefix("es").map(|r| !next_is_word(r)).unwrap_or(false)
        },
    )
}

/// Every run of up to four capitalized words inside a name the NER model found (a glossary entry is
/// often a given name alone; Title Case puts a name in one run with its neighbours).
fn title_candidates(text: &str) -> Vec<(String, String)> {
    let mut found: Vec<(String, String)> = Vec::new();
    let mut seen = HashSet::new();
    for caps in capitalized_run().captures_iter(text).filter_map(Result::ok) {
        let Some(g) = caps.get(1) else { continue };
        let words: Vec<&str> = g.as_str().split_whitespace().collect();
        for i in 0..words.len() {
            for j in (i + 1)..=(words.len().min(i + 4)) {
                let core = clean_candidate(&words[i..j].join(" "));
                let key = norm(&core);
                if !core.is_empty() && char_len(&key) >= 2 && seen.insert(key.clone()) {
                    found.push((key, core));
                }
            }
        }
    }
    found
}

fn digits(s: &str) -> String {
    s.chars().filter(|&c| py_is_decimal(c)).collect()
}

fn last_word(s: &str) -> &str {
    separator_re().split(s).last().unwrap_or("")
}

fn is_variant(expected: &str, expected_key: &str, candidate: &str, candidate_key: &str, match_numbers: bool) -> bool {
    if match_numbers && digits(expected) != digits(candidate) {
        return false; // "Demon Kings" is not a respelling of "72 Demon Kings"
    }
    if expected_key == candidate_key {
        // spacing / hyphenation drift ("Yoo So-jeong" vs "Yoo Sojeong"), not a case change
        return fold(expected) != fold(candidate);
    }
    if is_inflection(expected_key, candidate_key) {
        return false; // "Black Iron Knights" is the same name
    }
    let (el, cl) = (char_len(expected_key), char_len(candidate_key));
    if el.min(cl) < 4 || expected.split_whitespace().count() != candidate.split_whitespace().count() {
        return false; // "Son" is not "Sion"
    }
    if expected_key.starts_with(candidate_key) {
        return false; // a cut-off name ("Shen Yin" for "Shen Yinxue") may be someone else
    }
    if cl >= el + 3 && candidate_key.starts_with(expected_key) {
        return false; // letters glued on ("Mihailtal" for "Mihail") are another word
    }
    if el >= cl + 3 && expected_key.ends_with(candidate_key) {
        return false; // cut off in front ("Lian Sect" for "Singlian Sect")
    }
    if cl > el && candidate_key.ends_with(expected_key) {
        return false; // letters in front make another name ("Asakura" is not "Sakura")
    }
    let (exp_last, cand_last) = (last_word(expected), last_word(candidate));
    if exp_last != cand_last && (roman_or_number().is_match(exp_last) || roman_or_number().is_match(cand_last)) {
        return false; // "Milano-VI" is another unit than "Milano-V"
    }
    sequence_ratio(expected_key, candidate_key) >= 0.8
}

// ---------------------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------------------

/// Which entries are checked and how (the Emergency Glossary Compliance entry types, the name
/// check's own minimum length and its rules).
#[derive(Debug, Clone, PartialEq)]
pub struct NameCheckScope {
    pub mode: String,
    pub custom_types: Vec<String>,
    pub min_chars: usize,
    pub autofix_level: u8,
    pub match_numbers: bool,
    pub plural_exclusion: bool,
    pub tense_exclusion: bool,
    pub inflection_skip_types: Vec<String>,
}

impl Default for NameCheckScope {
    fn default() -> Self {
        Self {
            mode: "characters".into(),
            custom_types: Vec::new(),
            min_chars: 2,
            autofix_level: AUTOFIX_CONSERVATIVE,
            match_numbers: true,
            plural_exclusion: true,
            tense_exclusion: false,
            inflection_skip_types: DEFAULT_INFLECTION_SKIP_TYPES.iter().map(|s| s.to_string()).collect(),
        }
    }
}

/// The name check's settings (`glossary_name_check*`, shared by the translation run and the QA
/// scanner).
#[derive(Debug, Clone, PartialEq)]
pub struct NameCheckSettings {
    /// "Glossary Name Check After Translation" (`glossary_name_check`).
    pub enabled: bool,
    /// `glossary_name_check_mode`: "auto" (Auto-fix) or "review" (Review first: only reports).
    pub auto_fix: bool,
    /// "Chapters checked at once" (`glossary_name_check_workers`; 0 = Auto).
    pub workers: usize,
    pub scope: NameCheckScope,
}

impl Default for NameCheckSettings {
    fn default() -> Self {
        Self { enabled: false, auto_fix: true, workers: 0, scope: NameCheckScope::default() }
    }
}

/// `_truthy`: a bool, or "1" / "true" / "yes" / "on".
fn truthy(v: Option<&Value>, default: bool) -> bool {
    match v {
        None | Some(Value::Null) => default,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => matches!(n.to_string().as_str(), "1"),
        Some(Value::String(s)) => matches!(s.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Some(_) => false,
    }
}

fn int_value(v: Option<&Value>) -> Option<i64> {
    match v? {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        Value::Bool(b) => Some(*b as i64),
        _ => None,
    }
}

/// A list setting: a JSON list, or a JSON list in a string (the run environment's form).
fn list_value(v: Option<&Value>) -> Option<Vec<String>> {
    match v? {
        Value::Array(a) => Some(a.iter().map(|x| x.as_str().map(String::from).unwrap_or_else(|| x.to_string())).collect()),
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Array(a)) => Some(a.iter().filter_map(|x| x.as_str().map(String::from)).collect()),
            _ => None,
        },
        _ => None,
    }
}

/// The translation is in English (Glossarion's default target): the plural / tense exclusion know
/// English forms only.
pub fn english_output(language: &str) -> bool {
    let l = language.trim();
    l.is_empty() || casefold(l).starts_with("english")
}

impl NameCheckSettings {
    /// Read the settings from a flat key lookup; missing keys keep the PySide6 defaults.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<Value>) -> Self {
        let mode = get("emergency_glossary_compliance_mode")
            .and_then(|v| v.as_str().map(|s| s.trim().to_lowercase()))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "characters".into());
        let custom_types = if mode == "custom" {
            list_value(get("emergency_glossary_compliance_custom_types").as_ref()).unwrap_or_default()
        } else {
            Vec::new()
        };
        let min_chars = int_value(get("glossary_name_check_min_chars").as_ref()).unwrap_or(2).clamp(0, 10) as usize;
        let autofix_level = int_value(get("glossary_name_check_autofix_level").as_ref())
            .unwrap_or(AUTOFIX_CONSERVATIVE as i64)
            .clamp(AUTOFIX_CONSERVATIVE as i64, AUTOFIX_AGGRESSIVE as i64) as u8;
        let english = english_output(
            get("output_language").as_ref().and_then(|v| v.as_str()).unwrap_or("English"),
        );
        let inflection_skip_types = match list_value(get("glossary_name_check_inflection_skip_types").as_ref()) {
            Some(list) => list.into_iter().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect(),
            None => DEFAULT_INFLECTION_SKIP_TYPES.iter().map(|s| s.to_string()).collect(),
        };
        let mode_value = get("glossary_name_check_mode")
            .and_then(|v| v.as_str().map(|s| s.trim().to_lowercase()))
            .unwrap_or_else(|| "auto".into());
        Self {
            enabled: truthy(get("glossary_name_check").as_ref(), false),
            auto_fix: mode_value != "review",
            workers: int_value(get("glossary_name_check_workers").as_ref())
                .unwrap_or(0)
                .clamp(0, MAX_CHAPTER_WORKERS as i64) as usize,
            scope: NameCheckScope {
                mode,
                custom_types,
                min_chars,
                autofix_level,
                match_numbers: truthy(get("glossary_name_check_match_numbers").as_ref(), true),
                // English plurals / verb forms: only for an English translation
                plural_exclusion: english && truthy(get("glossary_name_check_plural_exclusion").as_ref(), true),
                tense_exclusion: english && truthy(get("glossary_name_check_tense_exclusion").as_ref(), false),
                inflection_skip_types,
            },
        }
    }
}

/// Entry type names as glossaries spell them: "terms" also matches type "term" and the other way.
fn type_names(types: &[String]) -> HashSet<String> {
    let mut names = HashSet::new();
    for t in types {
        let t = t.trim().to_lowercase();
        if t.is_empty() {
            continue;
        }
        names.insert(match t.strip_suffix('s') {
            Some(single) => single.to_string(),
            None => format!("{t}s"),
        });
        names.insert(t);
    }
    names
}

/// The Emergency Glossary Compliance entry-type filter (Characters / All / Custom).
pub fn entry_type_allowed(entry_type: &str, mode: &str, custom_types: &[String]) -> bool {
    let entry_type = entry_type.trim().to_lowercase();
    let mode = mode.trim().to_lowercase();
    if mode == "all" {
        return true;
    }
    if mode == "custom" && !custom_types.is_empty() {
        return type_names(custom_types).contains(&entry_type);
    }
    entry_type == "character"
}

/// The QA scanner's "Chapters checked at once": NER calls run in parallel (without NER nothing is
/// checked, one at a time). `chosen` sets the count (up to `cores`); 0 = Auto: the
/// "Maximum parallel workers" budget (`budget`, 0 = every core) shared out at
/// [`ner_threads`] cores per call.
pub fn chapter_workers(ner: bool, chosen: usize, budget: usize, cores: usize) -> usize {
    if !ner {
        return 1;
    }
    let cores = cores.max(1);
    if chosen > 0 {
        return chosen.min(cores.min(MAX_CHAPTER_WORKERS)).max(1);
    }
    let budget = if budget == 0 { cores } else { budget.min(cores) };
    (budget / ner_threads(1, cores)).max(1)
}

/// Cores one NER call uses: at most 4, never more than the CPU has; with `workers` calls at once,
/// the cores shared out between them (at least 1 each).
pub fn ner_threads(workers: usize, cores: usize) -> usize {
    (cores / workers.max(1)).clamp(1, 4)
}

// ---------------------------------------------------------------------------------------------
// Entries
// ---------------------------------------------------------------------------------------------

/// One glossary row: raw name, translated name, entry type and the glossary it came from ("" =
/// the book's glossary).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GlossaryRow {
    pub raw: String,
    pub translated: String,
    pub entry_type: String,
    pub origin: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NameEntry {
    pub raw: String,
    pub translated: String,
    pub entry_type: String,
    pub origin: String,
}

/// Entries to check plus every translated name in the glossary (never a variant).
#[derive(Debug, Clone)]
pub struct NameEntries {
    pub entries: Vec<NameEntry>,
    pub known: HashSet<String>,
    pub autofix_level: u8,
    pub match_numbers: bool,
    pub plural_exclusion: bool,
    pub tense_exclusion: bool,
    /// Every translated name ([`norm`]), not its parts.
    pub names: HashSet<String>,
    /// Types the plural / tense rules skip.
    pub inflection_skip: HashSet<String>,
}

impl NameEntries {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Layers rows: a raw name is taken from the first layer that has it (book glossary > extension >
/// global glossary), whatever its type there.
pub fn layer_rows(layers: Vec<Vec<GlossaryRow>>) -> Vec<GlossaryRow> {
    let mut rows = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for layer in layers {
        let mut layer_raws = HashSet::new();
        for row in layer {
            let raw = row.raw.trim().to_string();
            if raw.is_empty() || seen.contains(&raw) {
                continue;
            }
            layer_raws.insert(raw);
            rows.push(row);
        }
        seen.extend(layer_raws);
    }
    rows
}

/// Pick the entries to check.
pub fn build_entries(rows: &[GlossaryRow], scope: &NameCheckScope) -> NameEntries {
    let mut known = HashSet::new();
    let mut names = HashSet::new();
    let mut picked: Vec<NameEntry> = Vec::new();
    let mut picked_raws = HashSet::new();
    for row in rows {
        let raw = row.raw.trim().to_string();
        let translated = clean_translation(&row.translated);
        if raw.is_empty() || translated.is_empty() {
            continue;
        }
        known.insert(norm(&translated));
        names.insert(norm(&translated));
        for part in separator_re().split(&translated) {
            if !part.is_empty() {
                known.insert(norm(part));
            }
        }
        let entry_type = {
            let t = row.entry_type.trim().to_lowercase();
            if t.is_empty() { "term".to_string() } else { t }
        };
        if !entry_type_allowed(&entry_type, &scope.mode, &scope.custom_types) {
            continue;
        }
        if scope.min_chars > 0 && char_len(&raw) < scope.min_chars {
            continue;
        }
        if raw == translated || !ascii_letter().is_match(&translated) {
            continue; // untranslated names and non-Latin targets have nothing to check
        }
        if picked_raws.insert(raw.clone()) {
            picked.push(NameEntry { raw, translated, entry_type, origin: row.origin.clone() });
        }
    }
    picked.sort_by_key(|e| std::cmp::Reverse(char_len(&e.raw)));
    NameEntries {
        entries: picked,
        known,
        autofix_level: scope.autofix_level,
        match_numbers: scope.match_numbers,
        plural_exclusion: scope.plural_exclusion,
        tense_exclusion: scope.tense_exclusion,
        names,
        inflection_skip: type_names(&scope.inflection_skip_types),
    }
}

// ---------------------------------------------------------------------------------------------
// Findings
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    pub raw: String,
    pub expected: String,
    pub entry_type: String,
    pub kind: &'static str,
    pub variants: Vec<String>,
    pub occurrences: usize,
    pub origin: String,
    pub autofix_level: u8,
}

impl Finding {
    /// The automatic-fix case, by "Auto-fix strength" (`autofix_level`):
    /// 1 Conservative: one close spelling of a character name (a raw name shorter than
    /// [`SHORT_RAW`] only for a spacing / hyphen respelling); 2 Balanced: also the other entry
    /// types in scope; 3 Aggressive: every close spelling found.
    pub fn fixable(&self) -> bool {
        if self.kind == KIND_MISSING || self.variants.is_empty() {
            return false;
        }
        if self.autofix_level >= AUTOFIX_AGGRESSIVE {
            return true;
        }
        if self.kind != KIND_VARIANT {
            return false;
        }
        if self.autofix_level < AUTOFIX_BALANCED && self.entry_type != "character" {
            return false;
        }
        char_len(&self.raw) >= SHORT_RAW || self.variants.iter().all(|v| norm(v) == norm(&self.expected))
    }

    pub fn describe(&self) -> String {
        if self.kind == KIND_MISSING {
            return format!("{} missing", self.expected);
        }
        format!("{} → {}", self.variants.join(" / "), self.expected)
    }

    /// The QA scanner's issue code for a reportable finding.
    pub fn qa_issue(&self) -> String {
        let label = if self.fixable() { "glossary_name_variant" } else { "glossary_name_mismatch" };
        format!("{label} ({})", self.describe())
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChapterResult {
    pub output_file: String,
    pub findings: Vec<Finding>,
}

impl ChapterResult {
    pub fn fixable(&self) -> Vec<Finding> {
        self.findings.iter().filter(|f| f.fixable()).cloned().collect()
    }

    /// Findings worth showing: drift, never plain absences (pronouns, rewording).
    pub fn reportable(&self) -> Vec<Finding> {
        self.findings.iter().filter(|f| f.kind != KIND_MISSING).cloned().collect()
    }
}

/// The named-entity model: the names (person / place / organization / misc) it finds in a text.
pub trait NameTagger: Send + Sync {
    fn entity_texts(&self, text: &str) -> Vec<String>;
    /// The names, or why the model could not run on `text`: the check then reports nothing for that
    /// text (never every glossary name as missing).
    fn try_entity_texts(&self, text: &str) -> Result<Vec<String>, String> {
        Ok(self.entity_texts(text))
    }
    /// The first model error since the last call (the caller logs it, like Python's "⚠️ Glossary name
    /// check failed for ..." line, and keeps the file's record as it was).
    fn take_error(&self) -> Option<String> {
        None
    }
}

/// The model failed during a check: an error for the caller to log (nothing is recorded or fixed).
fn tagger_error(ner: Option<&dyn NameTagger>) -> std::io::Result<()> {
    match ner.and_then(|t| t.take_error()) {
        Some(e) => Err(std::io::Error::other(format!("the NER model failed: {e}"))),
        None => Ok(()),
    }
}

/// Names the NER model finds in the output, keyed by [`norm`], and the `parts` (runs inside a name
/// that only count as a spacing / hyphen respelling of a glossary name in prose).
fn ner_candidates(
    text: &str,
    tagger: &dyn NameTagger,
    title: bool,
) -> Result<(HashMap<String, String>, HashSet<String>), String> {
    let mut found: HashMap<String, String> = HashMap::new();
    let mut parts: HashSet<String> = HashSet::new();
    for entity in tagger.try_entity_texts(text)? {
        let core = clean_candidate(&entity);
        let key = norm(&core);
        if !core.is_empty() && char_len(&key) >= 2 {
            found.entry(key.clone()).or_insert(core);
            parts.remove(&key); // a whole name elsewhere in the text
        }
        for (part_key, part) in title_candidates(&entity) {
            if !found.contains_key(&part_key) {
                found.insert(part_key.clone(), part);
                if !title {
                    parts.insert(part_key);
                }
            }
        }
    }
    Ok((found, parts))
}

/// Compare one translated chapter with its source chapter text. `ner`: the model that finds the
/// candidate spellings; without it no names are checked (an empty result). `title`: the text is a
/// title in Title Case.
pub fn check_chapter(
    source_text: &str,
    output_markup: &str,
    entries: &NameEntries,
    output_file: &str,
    ner: Option<&dyn NameTagger>,
    title: bool,
) -> ChapterResult {
    let mut result = ChapterResult { output_file: output_file.to_string(), findings: Vec::new() };
    let Some(tagger) = ner else { return result };
    if entries.is_empty() || source_text.is_empty() || output_markup.is_empty() {
        return result;
    }
    let output_text = html_to_text(output_markup);
    let numbers = entries.match_numbers;
    let mut candidates: Option<HashMap<String, String>> = None;
    let mut parts: HashSet<String> = HashSet::new();
    let mut matched_raws: Vec<&str> = Vec::new();
    // a large glossary: skip entries whose first two characters never occur in the chapter
    let src_chars: Vec<char> = source_text.chars().collect();
    let bigrams: HashSet<(char, char)> = src_chars.windows(2).map(|w| (w[0], w[1])).collect();
    for entry in &entries.entries {
        let mut rc = entry.raw.chars();
        if let (Some(a), Some(b)) = (rc.next(), rc.next()) {
            if !bigrams.contains(&(a, b)) {
                continue;
            }
        }
        let count = source_text.matches(entry.raw.as_str()).count();
        if count == 0 {
            continue;
        }
        // A raw name inside a longer matched one is only expected when it also occurs on its own.
        let covered: usize = matched_raws
            .iter()
            .filter(|longer| longer.contains(entry.raw.as_str()))
            .map(|longer| source_text.matches(*longer).count())
            .sum();
        matched_raws.push(&entry.raw);
        if count <= covered {
            continue;
        }
        if expected_present(&entry.translated, &output_text, numbers) {
            // A close spelling next to the right one is more often a second character (Adele /
            // Adela) than drift, so only absences are searched.
            continue;
        }
        // the name in its plural or (tense exclusion) another verb form is the name; never for
        // the types "Skip plural / tense exclusion for" lists
        let inflected = !entries.inflection_skip.contains(&entry.entry_type);
        let entry_plurals = entries.plural_exclusion && inflected;
        let entry_tenses = entries.tense_exclusion && inflected;
        if (entry_plurals || entry_tenses)
            && inflected_present(&entry.translated, &output_text, entry_plurals, entry_tenses, &entries.names, numbers)
        {
            continue;
        }
        if candidates.is_none() {
            // the NER model's names are the only candidates; a model that failed checks nothing
            let Ok((found, p)) = ner_candidates(&output_text, tagger, title) else {
                result.findings.clear();
                return result;
            };
            parts = p;
            candidates = Some(found);
        }
        let cands = candidates.as_ref().expect("candidates set above");
        let expected_key = norm(&entry.translated);
        if (entry_plurals || entry_tenses)
            && cands
                .values()
                .any(|core| inflected_same(&entry.translated, core, entry_plurals, entry_tenses, &entries.names))
        {
            continue;
        }
        // Another glossary name is never drift; a respelling of this one normalizes to the same key.
        let mut variants: Vec<String> = cands
            .iter()
            .filter(|(key, core)| {
                (**key == expected_key || (!entries.known.contains(*key) && !parts.contains(*key)))
                    && is_variant(&entry.translated, &expected_key, core, key, numbers)
            })
            .map(|(_, core)| core.clone())
            .collect();
        variants.sort();
        if variants.is_empty() {
            result.findings.push(Finding {
                raw: entry.raw.clone(),
                expected: entry.translated.clone(),
                entry_type: entry.entry_type.clone(),
                kind: KIND_MISSING,
                variants: Vec::new(),
                occurrences: 0,
                origin: entry.origin.clone(),
                autofix_level: entries.autofix_level,
            });
        } else {
            let kind = if variants.len() == 1 { KIND_VARIANT } else { KIND_AMBIGUOUS };
            let occurrences = variants.iter().map(|v| occurrences(v, output_markup)).sum();
            result.findings.push(Finding {
                raw: entry.raw.clone(),
                expected: entry.translated.clone(),
                entry_type: entry.entry_type.clone(),
                kind,
                variants,
                occurrences,
                origin: entry.origin.clone(),
                autofix_level: entries.autofix_level,
            });
        }
    }
    result
}

fn variant_pattern(variant: &str) -> Option<FancyRegex> {
    let body = variant
        .split(['\'', '’'])
        .map(|p| fancy_regex::escape(p).into_owned())
        .collect::<Vec<_>>()
        .join(APOSTROPHE_FORMS);
    FancyRegex::new(&py_pattern(&format!(r"(?<![\w'’\-]){body}(?![\w])"))).ok()
}

/// The text pieces of markup (between tags; script / style blocks dropped), the way
/// `_occurrences` reads them.
fn text_pieces(markup: &str) -> Vec<String> {
    let dropped = drop_blocks().replace_all(markup, "");
    let mut out = Vec::new();
    let mut last = 0;
    for m in tag_re().find_iter(&dropped) {
        out.push(dropped[last..m.start()].to_string());
        last = m.end();
    }
    out.push(dropped[last..].to_string());
    out.retain(|p| !p.starts_with('<'));
    out
}

fn occurrences(variant: &str, markup: &str) -> usize {
    let Some(pattern) = variant_pattern(variant) else { return 0 };
    text_pieces(markup).iter().map(|p| pattern.find_iter(p).filter(|m| m.is_ok()).count()).sum()
}

fn replace_all_count(pattern: &FancyRegex, text: &str, replacement: &str) -> (String, usize) {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut n = 0;
    for m in pattern.find_iter(text) {
        let Ok(m) = m else { break };
        out.push_str(&text[last..m.start()]);
        out.push_str(replacement);
        last = m.end();
        n += 1;
    }
    out.push_str(&text[last..]);
    (out, n)
}

/// Replace variants with the glossary name in text (never inside tags). Without `reviewed` only
/// the automatic-fix cases are replaced; a reviewed selection replaces every variant passed in.
pub fn apply_fixes(output_markup: &str, findings: &[Finding], reviewed: bool) -> (String, usize) {
    let replacements: Vec<(FancyRegex, &str)> = findings
        .iter()
        .filter(|f| f.fixable() || (reviewed && !f.variants.is_empty()))
        .flat_map(|f| f.variants.iter().filter_map(move |v| variant_pattern(v).map(|p| (p, f.expected.as_str()))))
        .collect();
    if replacements.is_empty() {
        return (output_markup.to_string(), 0);
    }
    let mut total = 0;
    let mut out = String::with_capacity(output_markup.len());
    let mut fix = |piece: &str, out: &mut String| {
        if piece.is_empty() || piece.starts_with('<') {
            out.push_str(piece);
            return;
        }
        let mut text = piece.to_string();
        for (pattern, expected) in &replacements {
            let (next, n) = replace_all_count(pattern, &text, expected);
            text = next;
            total += n;
        }
        out.push_str(&text);
    };
    let mut last = 0;
    for m in markup_piece().find_iter(output_markup) {
        fix(&output_markup[last..m.start()], &mut out);
        out.push_str(m.as_str());
        last = m.end();
    }
    fix(&output_markup[last..], &mut out);
    (out, total)
}

/// `[(before, found, after)]`: where the patterns occur in `text`, in order.
fn snippets(text: &str, patterns: &[FancyRegex], width: usize, limit: usize) -> Vec<[String; 3]> {
    let mut found: BTreeSet<(usize, usize)> = BTreeSet::new();
    for p in patterns {
        for m in p.find_iter(text).filter_map(Result::ok) {
            found.insert((m.start(), m.end()));
        }
    }
    let total_chars = char_len(text);
    let mut out = Vec::new();
    for (start, end) in found.into_iter().take(limit) {
        let start_c = char_len(&text[..start]);
        let end_c = char_len(&text[..end]);
        let before_raw: String = text[..start].chars().skip(start_c.saturating_sub(width)).collect();
        let after_raw: String = text[end..].chars().take(width).collect();
        let before = whitespace_run().replace_all(&before_raw, " ").trim_start().to_string();
        let after = whitespace_run().replace_all(&after_raw, " ").trim_end().to_string();
        out.push([
            format!("{}{before}", if start_c > width { "…" } else { "" }),
            text[start..end].to_string(),
            format!("{after}{}", if end_c + width < total_chars { "…" } else { "" }),
        ]);
    }
    out
}

/// Where the finding's variants occur in the translation (text only), for the report.
pub fn finding_snippets(output_markup: &str, finding: &Finding, width: usize, limit: usize) -> Vec<[String; 3]> {
    let text = html_to_text(output_markup);
    let patterns: Vec<FancyRegex> = finding.variants.iter().filter_map(|v| variant_pattern(v)).collect();
    snippets(&text, &patterns, width, limit)
}

/// The review's Preview widths and limits (PySide6 / Flet `finding_snippets` / `source_snippets`).
pub const PREVIEW_WIDTH: usize = 90;
pub const PREVIEW_LIMIT: usize = 50;
pub const SOURCE_PREVIEW_WIDTH: usize = 60;
pub const SOURCE_PREVIEW_LIMIT: usize = 20;

/// `[(before, raw name, after)]`: where the finding's raw name occurs in the source chapter text.
pub fn source_snippets(source_text: &str, finding: &Finding, width: usize, limit: usize) -> Vec<[String; 3]> {
    if finding.raw.is_empty() {
        return Vec::new();
    }
    let Ok(pattern) = FancyRegex::new(&fancy_regex::escape(&finding.raw)) else { return Vec::new() };
    snippets(source_text, &[pattern], width, limit)
}

/// The Preview of one finding: where its variants are in the translation and, for a chapter (not
/// a title file), where its raw name is in the source chapter (`None` for title files), as Flet's
/// `_preview_snippets` gives them.
pub fn preview_snippets(
    output_file: &str,
    output_markup: &str,
    source_text: &str,
    finding: &Finding,
) -> (Vec<[String; 3]>, Option<Vec<[String; 3]>>) {
    if TITLE_FILES.contains(&output_file) {
        return (finding_snippets(&escape_attr(output_markup), finding, PREVIEW_WIDTH, PREVIEW_LIMIT), None);
    }
    (
        finding_snippets(output_markup, finding, PREVIEW_WIDTH, PREVIEW_LIMIT),
        Some(source_snippets(source_text, finding, SOURCE_PREVIEW_WIDTH, SOURCE_PREVIEW_LIMIT)),
    )
}

fn write_text(path: &Path, text: &str) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".namecheck.tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

/// Check one output file; with `auto_fix` rewrite it with the fixable variants replaced.
/// `record`: keep the findings in the book's report.
pub fn check_and_fix_file(
    output_path: &Path,
    source_text: &str,
    entries: &NameEntries,
    auto_fix: bool,
    ner: Option<&dyn NameTagger>,
    record: bool,
) -> std::io::Result<(ChapterResult, usize)> {
    let bytes = std::fs::read(output_path)?;
    let markup = String::from_utf8_lossy(&bytes).into_owned();
    let name = output_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let result = check_chapter(source_text, &markup, entries, &name, ner, false);
    tagger_error(ner)?;
    let mut replaced = 0;
    let fixable = result.fixable();
    if auto_fix && !fixable.is_empty() {
        let (new_markup, n) = apply_fixes(&markup, &fixable, false);
        replaced = n;
        if replaced > 0 {
            write_text(output_path, &new_markup)?;
        }
    }
    if record {
        if let Some(dir) = output_path.parent() {
            record_findings(dir, &result.output_file, &result.reportable(), &markup, auto_fix && replaced > 0);
        }
    }
    Ok((result, replaced))
}

/// The log lines of a chapter check, as the translation run prints them.
pub fn chapter_log_lines(result: &ChapterResult, auto_fix: bool, replaced: usize) -> Vec<String> {
    result
        .reportable()
        .iter()
        .map(|f| {
            let fixed = auto_fix && f.fixable() && replaced > 0;
            format!(
                "📖 Glossary name check: {}: {}{}",
                result.output_file,
                f.describe(),
                if fixed { " (fixed)" } else { "" }
            )
        })
        .collect()
}

/// Check scan pairs `(source text, translated markup, output file name)`; `workers` chapters at
/// once (the NER tagger is shared). Returns the results with reportable findings, by index.
pub fn check_pairs(
    pairs: &[(String, String, String)],
    entries: &NameEntries,
    ner: Option<&dyn NameTagger>,
    workers: usize,
    stop: &(dyn Fn() -> bool + Sync),
) -> Vec<(usize, ChapterResult)> {
    let run = |i: usize| -> Option<(usize, ChapterResult)> {
        if stop() {
            return None;
        }
        let (src, markup, name) = &pairs[i];
        let r = check_chapter(src, markup, entries, name, ner, false);
        (!r.reportable().is_empty()).then_some((i, r))
    };
    let workers = workers.max(1).min(pairs.len().max(1));
    if workers <= 1 {
        return (0..pairs.len()).filter_map(run).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, ChapterResult)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if i >= pairs.len() {
                            break;
                        }
                        if let Some(r) = run(i) {
                            mine.push(r);
                        }
                    }
                    mine
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
    });
    out.sort_by_key(|(i, _)| *i);
    out
}

// ---------------------------------------------------------------------------------------------
// Chapter titles, TOC and book metadata
// ---------------------------------------------------------------------------------------------

pub const HEADERS_FILE: &str = "translated_headers.txt";
pub const TOC_FILE: &str = "TOC.txt";
pub const METADATA_FILE: &str = "metadata.json";
pub const TITLE_FILES: [&str; 3] = [HEADERS_FILE, TOC_FILE, METADATA_FILE];

fn row_number() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"^\s*Chapter\s+(\d+)\s*:\s*\r?$", &C)
}

fn row_field() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    re(r"^(\s*)(Original|Translated|Output File|Target URI):(\s*)(.*?)(\r?)$", &C)
}

#[derive(Debug, Clone, PartialEq)]
pub struct TitleRow {
    pub key: String,
    pub original: String,
    pub translated: String,
    /// The line of `Translated:` (text files).
    pub line: Option<usize>,
    pub output_ref: String,
}

/// The rows of a translated_headers.txt / TOC.txt (`Chapter N:` blocks).
pub fn title_rows(text: &str) -> Vec<TitleRow> {
    let mut rows: Vec<TitleRow> = Vec::new();
    for (i, line) in text.split('\n').enumerate() {
        if let Some(c) = row_number().captures(line) {
            rows.push(TitleRow { key: c[1].to_string(), original: String::new(), translated: String::new(), line: None, output_ref: String::new() });
            continue;
        }
        let (Some(current), Some(c)) = (rows.last_mut(), row_field().captures(line)) else { continue };
        let value = c.get(4).map(|m| m.as_str()).unwrap_or("").to_string();
        match &c[2] {
            "Original" => current.original = value,
            "Translated" => {
                current.translated = value;
                current.line = Some(i);
            }
            _ => current.output_ref = value,
        }
    }
    rows.retain(|r| !r.original.is_empty() && !r.translated.is_empty() && r.line.is_some());
    rows
}

/// The translated metadata fields (`title` with `original_title`...).
pub fn metadata_rows(metadata: &Map<String, Value>) -> Vec<TitleRow> {
    let mut rows = Vec::new();
    for (key, value) in metadata {
        if key.starts_with("original_") {
            continue;
        }
        let (Some(value), Some(original)) = (value.as_str(), metadata.get(&format!("original_{key}")).and_then(|v| v.as_str()))
        else {
            continue;
        };
        if !value.trim().is_empty() && !original.trim().is_empty() && value != original {
            rows.push(TitleRow { key: key.clone(), original: original.into(), translated: value.into(), line: None, output_ref: String::new() });
        }
    }
    rows
}

fn row_markup(row: &TitleRow) -> String {
    escape_text(&row.translated)
}

/// One result (`output_file` = `label`) for rows of one file, equal findings merged.
pub fn check_title_rows(rows: &[TitleRow], entries: &NameEntries, label: &str, ner: Option<&dyn NameTagger>) -> ChapterResult {
    let mut result = ChapterResult { output_file: label.to_string(), findings: Vec::new() };
    for row in rows {
        for found in check_chapter(&row.original, &row_markup(row), entries, label, ner, true).findings {
            let same = result.findings.iter_mut().find(|f| {
                f.raw == found.raw && f.expected == found.expected && f.kind == found.kind && f.variants == found.variants
            });
            match same {
                Some(f) => f.occurrences += found.occurrences,
                None => result.findings.push(found),
            }
        }
    }
    result
}

enum TitleContent {
    Text(String),
    Json(Map<String, Value>),
}

fn read_title_rows(folder: &Path, name: &str) -> Option<(TitleContent, Vec<TitleRow>)> {
    let path = folder.join(name);
    let bytes = std::fs::read(&path).ok()?;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    if name != METADATA_FILE {
        let rows = title_rows(&text);
        return Some((TitleContent::Text(text), rows));
    }
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(map)) => {
            let rows = rows_in_file_order(metadata_rows(&map), &text);
            Some((TitleContent::Json(map), rows))
        }
        _ => None,
    }
}

/// translated_headers.txt, TOC.txt and metadata.json results with reportable findings.
pub fn check_titles(folder: &Path, entries: &NameEntries, ner: Option<&dyn NameTagger>) -> Vec<ChapterResult> {
    let mut results = Vec::new();
    if entries.is_empty() {
        return results;
    }
    for name in TITLE_FILES {
        if let Some((_, rows)) = read_title_rows(folder, name) {
            if !rows.is_empty() {
                let r = check_title_rows(&rows, entries, name, ner);
                if !r.reportable().is_empty() {
                    results.push(r);
                }
            }
        }
    }
    results
}

/// A changed title row: the row, its new translation, its findings and how many names changed.
#[derive(Debug, Clone)]
pub struct ChangedRow {
    pub row: TitleRow,
    pub new: String,
    pub findings: Vec<Finding>,
    pub replaced: usize,
}

/// Fix row by row; `findings_for(row)` gives that row's findings.
pub fn fix_title_rows(rows: &[TitleRow], findings_for: &dyn Fn(&TitleRow) -> Vec<Finding>, reviewed: bool) -> Vec<ChangedRow> {
    let mut changed = Vec::new();
    for row in rows {
        let findings = findings_for(row);
        if findings.is_empty() {
            continue;
        }
        let (markup, replaced) = apply_fixes(&row_markup(row), &findings, reviewed);
        if replaced > 0 {
            changed.push(ChangedRow { row: row.clone(), new: unescape_entities(&markup), findings, replaced });
        }
    }
    changed
}

/// The output HTML file a translated_headers.txt row was written into.
fn chapter_html(folder: &Path, output_ref: &str) -> Option<PathBuf> {
    let base = output_ref.split('#').next().unwrap_or("");
    let file = Path::new(base).file_name()?.to_string_lossy().into_owned();
    let stem = Path::new(&file).file_stem()?.to_string_lossy().into_owned();
    if stem.is_empty() {
        return None;
    }
    [format!("{stem}.html"), format!("response_{stem}.html"), format!("{stem}.xhtml"), format!("response_{stem}.xhtml")]
        .into_iter()
        .map(|n| folder.join(n))
        .find(|p| p.is_file())
}

/// Fix one of [`TITLE_FILES`] in place; the translated_headers.txt titles are also fixed in the
/// chapter HTML files they were written into. Each file is copied into `backup_dir` (when given)
/// before its first change, as Python's `fix_title_file(..., backup_dir=)`. Returns the changed rows.
pub fn fix_title_file(
    folder: &Path,
    name: &str,
    findings_for: &dyn Fn(&TitleRow) -> Vec<Finding>,
    reviewed: bool,
    backup_dir: Option<&Path>,
) -> std::io::Result<Vec<ChangedRow>> {
    let Some((content, rows)) = read_title_rows(folder, name) else { return Ok(Vec::new()) };
    let changed = fix_title_rows(&rows, findings_for, reviewed);
    if changed.is_empty() {
        return Ok(changed);
    }
    let path = folder.join(name);
    backup_once(&path, backup_dir)?;
    match content {
        TitleContent::Json(map) => {
            let original = std::fs::read(&path).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
            let text = metadata_text_with(&original, map, &changed);
            write_text(&path, &text)?;
            return Ok(changed);
        }
        TitleContent::Text(text) => {
            let mut lines: Vec<String> = text.split('\n').map(String::from).collect();
            for c in &changed {
                let Some(i) = c.row.line else { continue };
                if let Some(caps) = row_field().captures(&lines[i].clone()) {
                    lines[i] = format!("{}Translated:{}{}{}", &caps[1], &caps[3], c.new, &caps[5]);
                }
            }
            write_text(&path, &lines.join("\n"))?;
        }
    }
    if name == HEADERS_FILE {
        for c in &changed {
            let Some(html_path) = chapter_html(folder, &c.row.output_ref) else { continue };
            let Ok(bytes) = std::fs::read(&html_path) else { continue };
            let markup = String::from_utf8_lossy(&bytes).into_owned();
            let (new_markup, replaced) = apply_fixes(&markup, &c.findings, reviewed);
            if replaced > 0 {
                backup_once(&html_path, backup_dir)?;
                write_text(&html_path, &new_markup)?;
            }
        }
    }
    Ok(changed)
}

/// Where [`fix_files`] keeps the first, unfixed copy of each file it changes.
pub const BACKUP_DIR: &str = "glossary_name_check_backup";

/// Copy `path` into `backup_dir` once (the first, unfixed version is kept).
fn backup_once(path: &Path, backup_dir: Option<&Path>) -> std::io::Result<()> {
    let (Some(dir), Some(name)) = (backup_dir, path.file_name()) else { return Ok(()) };
    std::fs::create_dir_all(dir)?;
    let backup = dir.join(name);
    if !backup.exists() {
        std::fs::copy(path, backup)?;
    }
    Ok(())
}

/// Apply reviewed fixes ("Apply checked"): `plan` is output file -> the findings checked in it;
/// every variant passed in is replaced. Each file is backed up first (`backup_dir`, default
/// [BACKUP_DIR] in the folder) and its rows count as fixed in the report ([mark_fixed]).
/// Returns the files changed and how many names were replaced in each.
pub fn fix_files(
    folder: &Path,
    plan: &[(String, Vec<Finding>)],
    backup_dir: Option<&Path>,
) -> std::io::Result<Vec<(String, usize)>> {
    let default_backup = folder.join(BACKUP_DIR);
    let backup_dir = Some(backup_dir.unwrap_or(&default_backup));
    let mut changed = Vec::new();
    for (output_file, findings) in plan {
        let path = folder.join(output_file);
        if findings.is_empty() || !path.is_file() {
            continue;
        }
        if TITLE_FILES.contains(&output_file.as_str()) {
            let all = |_: &TitleRow| findings.clone();
            let rows = fix_title_file(folder, output_file, &all, true, backup_dir)?;
            if !rows.is_empty() {
                changed.push((output_file.clone(), rows.iter().map(|r| r.replaced).sum()));
            }
            continue;
        }
        let markup = String::from_utf8_lossy(&std::fs::read(&path)?).into_owned();
        let (new_markup, replaced) = apply_fixes(&markup, findings, true);
        if replaced == 0 {
            continue;
        }
        backup_once(&path, backup_dir)?;
        write_text(&path, &new_markup)?;
        changed.push((output_file.clone(), replaced));
    }
    let done: Vec<(String, Vec<Finding>)> = plan
        .iter()
        .filter(|(f, _)| changed.iter().any(|(c, _)| c == f))
        .cloned()
        .collect();
    mark_fixed(folder, &done);
    Ok(changed)
}

/// The run's title check on `names` (translated_headers.txt, TOC.txt, metadata.json): the results
/// with reportable findings and the rows fixed. With `auto_fix` the automatic-fix cases are
/// rewritten; `record` keeps the findings in the book's report.
pub fn check_and_fix_titles(
    folder: &Path,
    entries: &NameEntries,
    auto_fix: bool,
    ner: Option<&dyn NameTagger>,
    names: &[&str],
    record: bool,
) -> std::io::Result<Vec<(ChapterResult, Vec<ChangedRow>)>> {
    let mut out = Vec::new();
    for name in names {
        let Some((_, rows)) = read_title_rows(folder, name) else { continue };
        if rows.is_empty() {
            continue;
        }
        let result = check_title_rows(&rows, entries, name, ner);
        tagger_error(ner)?;
        let fixable = !result.fixable().is_empty();
        if record {
            let markup = rows.iter().map(row_markup).collect::<Vec<_>>().join("\n");
            record_findings(folder, name, &result.reportable(), &markup, auto_fix && fixable);
        }
        if result.reportable().is_empty() {
            continue;
        }
        let mut fixed = Vec::new();
        if auto_fix && fixable {
            let auto = |row: &TitleRow| check_chapter(&row.original, &row_markup(row), entries, "", ner, true).fixable();
            fixed = fix_title_file(folder, name, &auto, false, None)?;
        }
        out.push((result, fixed));
    }
    Ok(out)
}

/// Log lines of [`check_and_fix_titles`] results, like the chapter check's.
pub fn title_log_lines(results: &[(ChapterResult, Vec<ChangedRow>)], auto_fix: bool) -> Vec<String> {
    let mut lines = Vec::new();
    for (result, fixed) in results {
        for f in result.reportable() {
            let done = auto_fix && f.fixable() && !fixed.is_empty();
            lines.push(format!(
                "📖 Glossary name check: {}: {}{}",
                result.output_file,
                f.describe(),
                if done { " (fixed)" } else { "" }
            ));
        }
    }
    lines
}

// ---------------------------------------------------------------------------------------------
// The book's report: glossary_name_check/report.html
// ---------------------------------------------------------------------------------------------

pub const REPORT_DIR: &str = "glossary_name_check";
pub const RECORDS_FILE: &str = "findings.json";
pub const REPORT_FILE: &str = "report.html";
pub const STATUS_FIXED: &str = "fixed";
pub const STATUS_FIXED_REVIEWED: &str = "fixed (reviewed)";
pub const STATUS_REVIEW: &str = "to review";

static RECORDS_LOCK: Mutex<()> = Mutex::new(());

fn records_path(output_dir: &Path) -> PathBuf {
    output_dir.join(REPORT_DIR).join(RECORDS_FILE)
}

fn load_records(output_dir: &Path) -> Map<String, Value> {
    let empty = || {
        let mut m = Map::new();
        m.insert("files".into(), Value::Object(Map::new()));
        m
    };
    match std::fs::read_to_string(records_path(output_dir)).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) {
        Some(Value::Object(m)) if m.get("files").map(Value::is_object).unwrap_or(false) => m,
        _ => empty(),
    }
}

fn files_of(data: &Map<String, Value>) -> Map<String, Value> {
    data.get("files").and_then(|v| v.as_object()).cloned().unwrap_or_default()
}

fn save_records(output_dir: &Path, data: &Map<String, Value>) {
    let dir = output_dir.join(REPORT_DIR);
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let text = serde_json::to_string_pretty(&Value::Object(data.clone())).unwrap_or_default();
    let _ = write_text(&records_path(output_dir), &text);
    let _ = write_report(output_dir, Some(data));
}

/// Replace `output_file`'s record with `findings` (context from `markup`, the file as checked,
/// before any fix); `fixed`: the automatic-fix cases were applied.
pub fn record_findings(output_dir: &Path, output_file: &str, findings: &[Finding], markup: &str, fixed: bool) {
    let rows: Vec<Value> = findings
        .iter()
        .map(|f| {
            json!({
                "raw": f.raw,
                "expected": f.expected,
                "variants": f.variants,
                "occurrences": f.occurrences,
                "entry_type": f.entry_type,
                "origin": f.origin,
                "kind": f.kind,
                "status": if fixed && f.fixable() { STATUS_FIXED } else { STATUS_REVIEW },
                "snippets": finding_snippets(markup, f, 70, 3),
            })
        })
        .collect();
    let _guard = RECORDS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut data = load_records(output_dir);
    let mut files = files_of(&data);
    if rows.is_empty() && !files.contains_key(output_file) {
        return;
    }
    if rows.is_empty() {
        files.remove(output_file);
    } else {
        files.insert(output_file.to_string(), Value::Array(rows));
    }
    data.insert("files".into(), Value::Object(files));
    save_records(output_dir, &data);
}

/// Fixes applied from the review (``plan``: file -> findings) count as fixed in the report.
pub fn mark_fixed(output_dir: &Path, plan: &[(String, Vec<Finding>)]) {
    let _guard = RECORDS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut data = load_records(output_dir);
    let mut files = files_of(&data);
    let mut touched = false;
    for (output_file, findings) in plan {
        let Some(rows) = files.get_mut(output_file).and_then(|v| v.as_array_mut()) else { continue };
        for row in rows.iter_mut() {
            let variants: Vec<String> = row
                .get("variants")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let raw = s_of(row, "raw").to_string();
            let hit = findings.iter().any(|f| f.raw == raw && f.variants == variants);
            if hit && s_of(row, "status") == STATUS_REVIEW {
                row["status"] = Value::String(STATUS_FIXED_REVIEWED.into());
                touched = true;
            }
        }
    }
    if touched {
        data.insert("files".into(), Value::Object(files));
        save_records(output_dir, &data);
    }
}

/// The book's findings record (`glossary_name_check/findings.json`): output file -> rows.
pub fn load_findings(output_dir: &Path) -> Map<String, Value> {
    files_of(&load_records(output_dir))
}

/// Where the book's report is written.
pub fn report_path(output_dir: &Path) -> PathBuf {
    output_dir.join(REPORT_DIR).join(REPORT_FILE)
}

/// A finding as JSON for the review dialog (the record's fields plus `fixable`).
pub fn finding_json(f: &Finding, markup: &str, status: &str) -> Value {
    json!({
        "raw": f.raw,
        "expected": f.expected,
        "variants": f.variants,
        "occurrences": f.occurrences,
        "entry_type": f.entry_type,
        "origin": f.origin,
        "kind": f.kind,
        "fixable": f.fixable(),
        "status": status,
        "snippets": finding_snippets(markup, f, 70, 3),
    })
}

/// A finding the review dialog sent back (`raw`, `expected`, `variants`, `entry_type`, `kind`).
pub fn finding_from_json(v: &Value) -> Option<Finding> {
    let s = |k: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
    let variants: Vec<String> = v
        .get("variants")?
        .as_array()?
        .iter()
        .filter_map(|x| x.as_str().map(String::from))
        .collect();
    let kind = match s("kind").as_str() {
        KIND_MISSING => KIND_MISSING,
        KIND_AMBIGUOUS => KIND_AMBIGUOUS,
        _ => KIND_VARIANT,
    };
    let expected = s("expected");
    (!expected.is_empty() && !variants.is_empty()).then(|| Finding {
        raw: s("raw"),
        expected,
        entry_type: s("entry_type"),
        kind,
        variants,
        occurrences: v.get("occurrences").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
        origin: s("origin"),
        autofix_level: AUTOFIX_CONSERVATIVE,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReportCounts {
    pub files: usize,
    pub names: usize,
    pub fixed: usize,
    pub review: usize,
}

pub fn report_counts(data: &Map<String, Value>) -> ReportCounts {
    let files = files_of(data);
    let rows: Vec<&Value> = files.values().filter_map(|v| v.as_array()).flatten().collect();
    let review = rows.iter().filter(|r| r.get("status").and_then(|s| s.as_str()) == Some(STATUS_REVIEW)).count();
    ReportCounts { files: files.len(), names: rows.len(), fixed: rows.len() - review, review }
}

fn s_of<'a>(row: &'a Value, key: &str) -> &'a str {
    row.get(key).and_then(|v| v.as_str()).unwrap_or("")
}

const REPORT_STYLE: &str = r#"<style>
body { font-family: Segoe UI, Arial, sans-serif; background: #1e1e1e; color: #ddd; margin: 24px; }
h1 { font-size: 20px; margin: 0 0 6px; } .summary { margin: 0 0 18px; color: #aaa; }
table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid #333; padding: 8px 10px; text-align: left; vertical-align: top; }
th { background: #2a2a2a; position: sticky; top: 0; }
.num { text-align: right; } .dim { color: #888; font-size: 12px; margin-top: 2px; }
.ctx { font-size: 13px; margin-bottom: 4px; } mark { background: #6b4e16; color: #fff; padding: 0 2px; }
.tag { padding: 2px 8px; border-radius: 10px; font-size: 12px; white-space: nowrap; }
.tag.fixed { background: #1f4d2b; color: #9be3ae; } .tag.review { background: #5a3d12; color: #ffd28a; }
.label { display: none; }
/* phones (the mobile Reader): one card per name instead of a five-column table */
@media (max-width: 700px) {
  body { margin: 12px; }
  table, tbody, tr, td { display: block; width: auto; }
  th, tr.head { display: none; }
  tr { border: 1px solid #333; border-radius: 8px; padding: 8px 10px; margin-bottom: 10px; }
  td { border: none; padding: 3px 0; text-align: left; }
  td.file { color: #aaa; font-size: 12px; word-break: break-all; }
  td.num, td.status { display: inline-block; margin-right: 12px; }
  .label { display: inline; color: #888; }
}
</style>"#;

/// Write glossary_name_check/report.html from the record; returns its path.
pub fn write_report(output_dir: &Path, data: Option<&Map<String, Value>>) -> std::io::Result<PathBuf> {
    let loaded;
    let data = match data {
        Some(d) => d,
        None => {
            loaded = load_records(output_dir);
            &loaded
        }
    };
    let counts = report_counts(data);
    let files = files_of(data);
    let mut names: Vec<&String> = files.keys().collect();
    names.sort_by_key(|n| (TITLE_FILES.contains(&n.as_str()), n.to_string()));
    let mut body = String::new();
    for output_file in names {
        for row in files[output_file].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let status = Some(s_of(row, "status")).filter(|s| !s.is_empty()).unwrap_or(STATUS_REVIEW);
            let css = if status == STATUS_REVIEW { "review" } else { "fixed" };
            let origin = Some(s_of(row, "origin")).filter(|s| !s.is_empty()).unwrap_or("Book glossary");
            let variants: Vec<&str> = row
                .get("variants")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                .unwrap_or_default();
            let mut context = String::new();
            for snip in row.get("snippets").and_then(|v| v.as_array()).map(Vec::as_slice).unwrap_or(&[]) {
                let part = |i: usize| snip.get(i).and_then(|v| v.as_str()).unwrap_or("");
                context.push_str(&format!(
                    "<div class='ctx'>{}<mark>{}</mark>{}</div>",
                    escape_attr(part(0)),
                    escape_attr(part(1)),
                    escape_attr(part(2))
                ));
            }
            if context.is_empty() {
                context = "<div class='ctx dim'>—</div>".into();
            }
            let occurrences = row.get("occurrences").and_then(|v| v.as_u64()).unwrap_or(0);
            body.push_str(&format!(
                "<tr class='{css}'><td class='file'>{}</td><td><b>{}</b> → <b>{}</b><div class='dim'>{} · {} · {}</div></td><td class='num'><span class='label'>Times </span>{occurrences}</td><td class='status'><span class='tag {css}'>{}</span></td><td>{context}</td></tr>",
                escape_attr(output_file),
                escape_attr(&variants.join(" / ")),
                escape_attr(s_of(row, "expected")),
                escape_attr(s_of(row, "raw")),
                escape_attr(s_of(row, "entry_type")),
                escape_attr(origin),
                escape_attr(status),
            ));
        }
    }
    let title = output_dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let page = format!(
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>Glossary name check — {t}</title>\n{REPORT_STYLE}</head><body>\n<h1>Glossary name check — {t}</h1>\n<p class=\"summary\">{} name(s) in {} file(s) differ from the glossary:\n{} fixed, {} to review. Fix the rest with QA Scanner settings →\n<i>Check glossary names in existing output…</i></p>\n<table><tr class='head'><th>File</th><th>Found → glossary name</th><th>Times</th><th>Status</th><th>Context (as translated)</th></tr>\n{body}\n</table></body></html>\n",
        counts.names,
        counts.files,
        counts.fixed,
        counts.review,
        t = escape_attr(&title),
    );
    let dir = output_dir.join(REPORT_DIR);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(REPORT_FILE);
    write_text(&path, &page)?;
    Ok(path)
}

/// The end-of-run log line, or `None` when the book has no record.
pub fn summary_line(output_dir: &Path) -> Option<String> {
    if !records_path(output_dir).is_file() {
        return None;
    }
    let data = load_records(output_dir);
    let counts = report_counts(&data);
    let report = output_dir.join(REPORT_DIR).join(REPORT_FILE);
    let path = if report.is_file() { report } else { write_report(output_dir, Some(&data)).ok()? };
    if counts.names == 0 {
        return Some(format!("📖 Glossary name check: every glossary name matches — report: {}", path.display()));
    }
    Some(format!(
        "📖 Glossary name check: {} name(s) in {} file(s) differ from the glossary: {} fixed, {} to review — report: {}",
        counts.names,
        counts.files,
        counts.fixed,
        counts.review,
        path.display()
    ))
}

// ---------------------------------------------------------------------------------------------
// Python `re` / `str` character classes
// ---------------------------------------------------------------------------------------------

fn char_in(c: char, cell: &'static OnceLock<Regex>, pattern: &'static str) -> bool {
    let mut buf = [0u8; 4];
    cell.get_or_init(|| Regex::new(pattern).expect("valid class")).is_match(c.encode_utf8(&mut buf))
}

/// Python's `\w` on a `str` (`str.isalnum()` or `_`): Unicode letters and numbers, never a
/// combining mark (Rust's `\w` / `is_alphanumeric` take marks and leave out `²`-like numbers).
pub fn py_is_word(c: char) -> bool {
    static C: OnceLock<Regex> = OnceLock::new();
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    char_in(c, &C, r"^[\p{L}\p{N}]$")
}

/// `str.isalpha()`: the Unicode letter categories.
pub fn py_is_alpha(c: char) -> bool {
    static C: OnceLock<Regex> = OnceLock::new();
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    char_in(c, &C, r"^\p{L}$")
}

/// Python's `\d` (`str.isdecimal()`): Unicode decimal digits.
pub fn py_is_decimal(c: char) -> bool {
    static C: OnceLock<Regex> = OnceLock::new();
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    char_in(c, &C, r"^\p{Nd}$")
}

/// The digits `str.isdigit()` takes beyond the decimal ones (superscripts, circled digits...),
/// from Python 3.12 (Unicode 15).
const PY_DIGIT_RANGES: [(u32, u32); 20] = [
    (0xB2, 0xB3), (0xB9, 0xB9), (0x1369, 0x1371), (0x19DA, 0x19DA), (0x2070, 0x2070), (0x2074, 0x2079),
    (0x2080, 0x2089), (0x2460, 0x2468), (0x2474, 0x247C), (0x2488, 0x2490), (0x24EA, 0x24EA), (0x24F5, 0x24FD),
    (0x24FF, 0x24FF), (0x2776, 0x277E), (0x2780, 0x2788), (0x278A, 0x2792), (0x10A40, 0x10A43),
    (0x10E60, 0x10E68), (0x11052, 0x1105A), (0x1F100, 0x1F10A),
];

/// `str.isdigit()`.
pub fn py_is_digit(c: char) -> bool {
    py_is_decimal(c) || PY_DIGIT_RANGES.iter().any(|&(a, b)| (a..=b).contains(&(c as u32)))
}

/// A pattern written with Python's `re` classes, for the `regex` / `fancy_regex` crates: `\w` /
/// `\W` as Python's ([`py_is_word`]) and `\s` / `\S` with the separators `str.isspace()` adds
/// (U+001C..U+001F). `\d` is Unicode decimal digits in both.
pub fn py_pattern(pattern: &str) -> String {
    const WORD: &str = r"\p{L}\p{N}_";
    const SPACE: &str = r"\s\x{1C}-\x{1F}";
    let mut out = String::with_capacity(pattern.len() + 16);
    let mut depth = 0usize;
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                let Some(n) = chars.next() else {
                    out.push('\\');
                    break;
                };
                let class = match n {
                    'w' => Some((WORD, false)),
                    'W' => Some((WORD, true)),
                    's' => Some((SPACE, false)),
                    'S' => Some((SPACE, true)),
                    _ => None,
                };
                match class {
                    Some((body, false)) if depth > 0 => out.push_str(body),
                    Some((body, negated)) => {
                        out.push('[');
                        if negated {
                            out.push('^');
                        }
                        out.push_str(body);
                        out.push(']');
                    }
                    None => {
                        out.push('\\');
                        out.push(n);
                    }
                }
            }
            '[' => {
                depth += 1;
                out.push('[');
                if chars.peek() == Some(&'^') {
                    out.push('^');
                    chars.next();
                }
                if chars.peek() == Some(&']') {
                    out.push(']');
                    chars.next();
                }
            }
            ']' if depth > 0 => {
                depth -= 1;
                out.push(']');
            }
            _ => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// QA scan: worker budget, progress, Stop
// ---------------------------------------------------------------------------------------------

/// Python `int(value)` on a JSON value (`None` where it raises).
fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(*b as i64),
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f.trunc() as i64)),
        Value::String(s) => s.trim().replace('_', "").parse::<i64>().ok(),
        _ => None,
    }
}

/// The QA scanner's "Maximum parallel workers" (`scan_html_folder._resolve_scan_max_workers_config`,
/// 0 = every core): `AI_HUNTER_MAX_WORKERS` (`env`), else `qa_scanner_config.max_workers`, else
/// `ai_hunter_config.ai_hunter_max_workers`, by default half the cores. `get` reads dotted keys.
pub fn scan_max_workers(env: Option<&str>, get: &dyn Fn(&str) -> Option<Value>, cores: usize) -> usize {
    if let Some(raw) = env.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(n) = raw.parse::<i64>() {
            return n.max(0) as usize;
        }
    }
    let value = match get("qa_scanner_config.max_workers") {
        Some(v) => v,
        None => match get("ai_hunter_config.ai_hunter_max_workers") {
            Some(v) => v,
            None => return (cores.max(1) / 2).max(1),
        },
    };
    py_int(&value).map(|n| n.max(0) as usize).unwrap_or(0)
}

/// The QA scan's progress lines (`run_glossary_name_check.on_progress`): one every tenth of the
/// chapters, at most 15 s apart, and the last one.
pub struct ScanProgress {
    shown: Mutex<(usize, std::time::Instant)>,
}

impl Default for ScanProgress {
    fn default() -> Self {
        Self::new()
    }
}

impl ScanProgress {
    pub fn new() -> Self {
        Self { shown: Mutex::new((0, std::time::Instant::now())) }
    }

    /// The line for chapter `index` (0-based, in finishing order) of `total`, when one is due.
    pub fn line(&self, index: usize, total: usize) -> Option<String> {
        self.line_at(index, total, std::time::Instant::now())
    }

    pub fn line_at(&self, index: usize, total: usize, now: std::time::Instant) -> Option<String> {
        let done = index + 1;
        let mut shown = self.shown.lock().unwrap_or_else(|e| e.into_inner());
        let due = done == total
            || done % (total / 10).max(1) == 0
            || now.saturating_duration_since(shown.1) >= std::time::Duration::from_secs(15);
        if done <= shown.0 || !due {
            return None;
        }
        *shown = (done, now);
        Some(format!("   📖 Glossary name check: {done}/{total} chapters ({}%)", done * 100 / total.max(1)))
    }
}

/// [`check_pairs`] for the QA scan (`glossary_name_check.scan_folder`): `progress(index, total)`
/// after each chapter checked, and no chapter started once `stop()` says so.
pub fn check_pairs_progress(
    pairs: &[(String, String, String)],
    entries: &NameEntries,
    ner: Option<&dyn NameTagger>,
    workers: usize,
    stop: &(dyn Fn() -> bool + Sync),
    progress: &(dyn Fn(usize, usize) + Sync),
) -> Vec<(usize, ChapterResult)> {
    let total = pairs.len();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::atomic::AtomicUsize::new(0);
    let work = || {
        let mut mine = Vec::new();
        loop {
            if stop() {
                break;
            }
            let i = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if i >= total {
                break;
            }
            let (src, markup, name) = &pairs[i];
            let r = check_chapter(src, markup, entries, name, ner, false);
            let count = done.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            progress(count - 1, total);
            if !r.reportable().is_empty() {
                mine.push((i, r));
            }
        }
        mine
    };
    let workers = workers.max(1).min(total.max(1));
    let mut out: Vec<(usize, ChapterResult)> = if workers <= 1 {
        work()
    } else {
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers).map(|_| s.spawn(&work)).collect();
            handles.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
        })
    };
    out.sort_by_key(|(i, _)| *i);
    out
}

// ---------------------------------------------------------------------------------------------
// metadata.json in its own key order (Python's dict)
// ---------------------------------------------------------------------------------------------

/// A JSON value whose objects keep their key order, for rewriting metadata.json the way
/// `json.dumps(..., indent=2)` does (serde_json's `Map` sorts its keys; its `preserve_order`
/// feature would change every map the engine writes).
#[derive(Debug, Clone, PartialEq)]
pub enum OrderedJson {
    Object(Vec<(String, OrderedJson)>),
    Array(Vec<OrderedJson>),
    Scalar(Value),
}

impl<'de> serde::Deserialize<'de> for OrderedJson {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = OrderedJson;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_bool<E>(self, v: bool) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Scalar(Value::Bool(v)))
            }
            fn visit_i64<E>(self, v: i64) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Scalar(Value::from(v)))
            }
            fn visit_u64<E>(self, v: u64) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Scalar(Value::from(v)))
            }
            fn visit_f64<E>(self, v: f64) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Scalar(serde_json::Number::from_f64(v).map(Value::Number).unwrap_or(Value::Null)))
            }
            fn visit_str<E>(self, v: &str) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Scalar(Value::String(v.to_string())))
            }
            fn visit_string<E>(self, v: String) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Scalar(Value::String(v)))
            }
            fn visit_unit<E>(self) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Scalar(Value::Null))
            }
            fn visit_none<E>(self) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Scalar(Value::Null))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> Result<OrderedJson, A::Error> {
                let mut items = Vec::new();
                while let Some(x) = a.next_element()? {
                    items.push(x);
                }
                Ok(OrderedJson::Array(items))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut a: A) -> Result<OrderedJson, A::Error> {
                let mut entries: Vec<(String, OrderedJson)> = Vec::new();
                while let Some((k, x)) = a.next_entry::<String, OrderedJson>()? {
                    // a repeated key keeps its first place and its last value, as in a dict
                    match entries.iter_mut().find(|(key, _)| *key == k) {
                        Some(slot) => slot.1 = x,
                        None => entries.push((k, x)),
                    }
                }
                Ok(OrderedJson::Object(entries))
            }
        }
        d.deserialize_any(V)
    }
}

impl serde::Serialize for OrderedJson {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeSeq};
        match self {
            OrderedJson::Scalar(v) => v.serialize(s),
            OrderedJson::Array(items) => {
                let mut seq = s.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(item)?;
                }
                seq.end()
            }
            OrderedJson::Object(entries) => {
                let mut map = s.serialize_map(Some(entries.len()))?;
                for (k, v) in entries {
                    map.serialize_entry(k, v)?;
                }
                map.end()
            }
        }
    }
}

/// metadata.json rows in the order their keys have in the file (`metadata_rows` on a dict).
fn rows_in_file_order(mut rows: Vec<TitleRow>, text: &str) -> Vec<TitleRow> {
    if let Ok(OrderedJson::Object(entries)) = serde_json::from_str::<OrderedJson>(text) {
        rows.sort_by_key(|r| entries.iter().position(|(k, _)| *k == r.key).unwrap_or(usize::MAX));
    }
    rows
}

/// metadata.json (`text`, parsed as `map`) with the changed rows written in, every key where it
/// was.
fn metadata_text_with(text: &str, mut map: Map<String, Value>, changed: &[ChangedRow]) -> String {
    if let Ok(OrderedJson::Object(mut entries)) = serde_json::from_str::<OrderedJson>(text) {
        for c in changed {
            let value = OrderedJson::Scalar(Value::String(c.new.clone()));
            match entries.iter_mut().find(|(k, _)| *k == c.row.key) {
                Some(slot) => slot.1 = value,
                None => entries.push((c.row.key.clone(), value)),
            }
        }
        return serde_json::to_string_pretty(&OrderedJson::Object(entries)).unwrap_or_default();
    }
    for c in changed {
        map.insert(c.row.key.clone(), Value::String(c.new.clone()));
    }
    serde_json::to_string_pretty(&Value::Object(map)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(raw: &str, translated: &str, t: &str) -> GlossaryRow {
        GlossaryRow { raw: raw.into(), translated: translated.into(), entry_type: t.into(), origin: String::new() }
    }

    fn entries(rows: &[GlossaryRow]) -> NameEntries {
        build_entries(rows, &NameCheckScope::default())
    }

    struct FixedTagger(Vec<&'static str>);

    impl NameTagger for FixedTagger {
        fn entity_texts(&self, _text: &str) -> Vec<String> {
            self.0.iter().map(|s| s.to_string()).collect()
        }
    }

    fn walter() -> FixedTagger {
        FixedTagger(vec!["Walter Argent"])
    }

    /// A model that fails on every text (a broken ONNX Runtime / model file).
    struct FailingTagger(std::sync::Mutex<Option<String>>);

    impl NameTagger for FailingTagger {
        fn entity_texts(&self, _text: &str) -> Vec<String> {
            Vec::new()
        }
        fn try_entity_texts(&self, _text: &str) -> Result<Vec<String>, String> {
            self.0.lock().unwrap().get_or_insert_with(|| "bad model".into());
            Err("bad model".into())
        }
        fn take_error(&self) -> Option<String> {
            self.0.lock().unwrap().take()
        }
    }

    #[test]
    fn a_failed_model_checks_nothing_and_the_caller_gets_the_error() {
        // owner 2026-12-21 (NER only): a model that fails must not turn every glossary name into "missing"
        let e = entries(&[row("발터 아르겐트", "Valter Argent", "character")]);
        let failing = FailingTagger(std::sync::Mutex::new(None));
        let r = check_chapter("발터 아르겐트가 웃었다.", "<p>Walter Argent smiled.</p>", &e, "c1.html", Some(&failing), false);
        assert!(r.findings.is_empty(), "{:?}", r.findings);
        assert_eq!(failing.take_error().as_deref(), Some("bad model"));
        // the per-file check reports the error and neither fixes nor records anything
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c1.html");
        std::fs::write(&path, "<p>Walter Argent smiled.</p>").unwrap();
        let err = check_and_fix_file(&path, "발터 아르겐트가 웃었다.", &e, true, Some(&failing), true).unwrap_err();
        assert_eq!(err.to_string(), "the NER model failed: bad model");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "<p>Walter Argent smiled.</p>");
        assert!(!dir.path().join(REPORT_DIR).exists());
    }

    #[test]
    fn finds_a_respelled_character_name_and_fixes_it() {
        let e = entries(&[row("발터 아르겐트", "Valter Argent", "character")]);
        let src = "발터 아르겐트가 웃었다. 발터 아르겐트는 떠났다.";
        let out = "<p>Walter Argent smiled at her.</p><p>Then Walter Argent left the room.</p>";
        let r = check_chapter(src, out, &e, "c1.html", Some(&walter()), false);
        assert_eq!(r.findings.len(), 1, "{:?}", r.findings);
        let f = &r.findings[0];
        assert_eq!(f.kind, KIND_VARIANT);
        assert_eq!(f.variants, vec!["Walter Argent".to_string()]);
        assert_eq!(f.occurrences, 2);
        assert!(f.fixable());
        assert_eq!(f.describe(), "Walter Argent → Valter Argent");
        assert_eq!(f.qa_issue(), "glossary_name_variant (Walter Argent → Valter Argent)");
        let (fixed, n) = apply_fixes(out, &r.fixable(), false);
        assert_eq!(n, 2);
        assert!(fixed.contains("<p>Valter Argent smiled at her.</p>"));
    }

    #[test]
    fn present_names_plurals_and_possessives_are_not_reported() {
        let e = entries(&[row("발터", "Valter", "character")]);
        let src = "발터가 웃었다.";
        assert!(check_chapter(src, "<p>Valter's sword shone.</p>", &e, "", Some(&FixedTagger(vec!["Valter's"])), false).findings.is_empty());
        // a possessive spelling variant is reported without its 's
        let r = check_chapter(src, "<p>He saw that Walter's sword shone.</p>", &e, "", Some(&FixedTagger(vec!["Walter's"])), false);
        assert_eq!(r.reportable()[0].variants, vec!["Walter".to_string()]);
    }

    #[test]
    fn plural_exclusion_and_skip_types() {
        let rows = [row("수인", "Beastman", "race")];
        let mut scope = NameCheckScope { mode: "all".into(), ..Default::default() };
        let e = build_entries(&rows, &scope);
        let src = "수인들이 달렸다.";
        let out = "<p>The Beastmen ran across the plain.</p>";
        let beastmen = FixedTagger(vec!["Beastmen"]);
        assert!(check_chapter(src, out, &e, "", Some(&beastmen), false).findings.is_empty());
        // off: the plural is no longer the name (only -s / -es at the end of the whole name counts)
        scope.plural_exclusion = false;
        let e = build_entries(&rows, &scope);
        assert_eq!(check_chapter(src, out, &e, "", Some(&beastmen), false).findings.len(), 1);
        // the type is skipped: the same
        scope.plural_exclusion = true;
        scope.inflection_skip_types = vec!["race".into()];
        let e = build_entries(&rows, &scope);
        assert_eq!(check_chapter(src, out, &e, "", Some(&beastmen), false).findings.len(), 1);
    }

    #[test]
    fn plural_and_tense_rules() {
        assert!(is_plural_pair("hero", "heroes"));
        assert!(is_plural_pair("wolf", "wolves"));
        assert!(plural_alternatives("beastmen").contains("beastman"));
        assert!(!is_plural_pair("s", "ss"));
        assert!(is_tense_pair("fallen", "fell"));
        assert!(is_tense_pair("awakened", "awakening"));
        assert!(!is_tense_pair("rose", "rise"));
        let names = HashSet::new();
        assert!(inflected_same("Fallen Angel", "Falling Angel", false, true, &names));
        assert!(!inflected_same("Fallen Angel", "Falling Angel", true, false, &names));
        assert!(inflected_same("Hero of the Sword", "Heroes of the Sword", true, false, &names));
        assert!(!inflected_same("Half-Elf", "Half Elves", true, false, &names));
    }

    #[test]
    fn variant_rules() {
        assert!(is_variant("Valter Argent", &norm("Valter Argent"), "Walter Argent", &norm("Walter Argent"), true));
        assert!(!is_variant("Sakura", &norm("Sakura"), "Asakura", &norm("Asakura"), true));
        assert!(!is_variant("72 Demon Kings", &norm("72 Demon Kings"), "Demon Kings", &norm("Demon Kings"), true));
        assert!(is_variant("Yoo So-jeong", &norm("Yoo So-jeong"), "Yoo Sojeong", &norm("Yoo Sojeong"), true));
        assert!(!is_variant("Milano-V", &norm("Milano-V"), "Milano-VI", &norm("Milano-VI"), true));
        // match_numbers: a number glued to the word before counts as found
        assert!(expected_present("72 Demon Kings", "the72 Demon Kings", true));
        assert!(!expected_present("72 Demon Kings", "the72 Demon Kings", false));
    }

    #[test]
    fn min_chars_mode_and_autofix_level() {
        let rows = [row("강", "Kang", "character"), row("대검성", "Sword Saint", "title")];
        let e = entries(&rows);
        assert!(e.entries.is_empty(), "1-char raw names and titles are not in scope by default");
        let scope = NameCheckScope { mode: "all".into(), min_chars: 0, ..Default::default() };
        let e = build_entries(&rows, &scope);
        assert_eq!(e.entries.len(), 2);
        let src = "대검성이 왔다.";
        let sant = FixedTagger(vec!["Sword Sant"]);
        let r = check_chapter(src, "<p>The Sword Sant arrived.</p>", &e, "", Some(&sant), false);
        assert_eq!(r.findings[0].variants, vec!["Sword Sant".to_string()]);
        assert!(!r.findings[0].fixable(), "Conservative fixes character names only");
        let e = build_entries(&rows, &NameCheckScope { autofix_level: AUTOFIX_BALANCED, ..scope });
        assert!(check_chapter(src, "<p>The Sword Sant arrived.</p>", &e, "", Some(&sant), false).findings[0].fixable());
    }

    #[test]
    fn ner_names_are_the_only_candidates() {
        let e = entries(&[row("발터 아르겐트", "Valter Argent", "character")]);
        let src = "발터 아르겐트";
        let out = "<p>Nothing here. Walter Argent? No.</p>";
        let r = check_chapter(src, out, &e, "", Some(&FixedTagger(vec!["Walter Argent"])), false);
        assert_eq!(r.reportable()[0].variants, vec!["Walter Argent".to_string()]);
        // a capitalized run the model did not tag is never a candidate (no heuristic)
        let r = check_chapter(src, out, &e, "", Some(&FixedTagger(vec![])), false);
        assert_eq!(r.findings[0].kind, KIND_MISSING);
        assert!(r.reportable().is_empty());
    }

    #[test]
    fn without_ner_no_names_are_checked() {
        let e = entries(&[row("발터 아르겐트", "Valter Argent", "character")]);
        let out = "<p>Walter Argent smiled. Then Walter Argent left.</p>";
        let r = check_chapter("발터 아르겐트가 웃었다.", out, &e, "c1.html", None, false);
        assert!(r.findings.is_empty(), "{:?}", r.findings);
        assert!(check_chapter("발터 아르겐트", "Walter Argent's Sword", &e, "", None, true).findings.is_empty());
        let pairs = vec![("발터 아르겐트".to_string(), out.to_string(), "c1.html".to_string())];
        assert!(check_pairs(&pairs, &e, None, 2, &|| false).is_empty());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c1.html");
        std::fs::write(&path, out).unwrap();
        let (r, n) = check_and_fix_file(&path, "발터 아르겐트", &e, true, None, true).unwrap();
        assert!(r.findings.is_empty() && n == 0);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), out);
    }

    #[test]
    fn settings_follow_the_config_and_output_language() {
        let cfg = json!({
            "glossary_name_check": true,
            "glossary_name_check_mode": "review",
            "glossary_name_check_min_chars": 15,
            "glossary_name_check_autofix_level": 3,
           "glossary_name_check_workers": 4,
            "glossary_name_check_tense_exclusion": true,
            "glossary_name_check_inflection_skip_types": ["character"],
            "emergency_glossary_compliance_mode": "custom",
            "emergency_glossary_compliance_custom_types": ["terms"],
        });
        let get = |k: &str| cfg.get(k).cloned();
        let s = NameCheckSettings::from_lookup(&get);
        assert!(s.enabled && !s.auto_fix);
        assert_eq!(s.workers, 4);
        assert_eq!(s.scope.min_chars, 10);
        assert_eq!(s.scope.autofix_level, 3);
        assert!(s.scope.plural_exclusion && s.scope.tense_exclusion);
        assert_eq!(s.scope.custom_types, vec!["terms".to_string()]);
        assert!(entry_type_allowed("term", "custom", &s.scope.custom_types));
        let defaults = NameCheckSettings::from_lookup(&|_| None);
        assert_eq!(defaults, NameCheckSettings::default());
        let french = json!({"output_language": "French", "glossary_name_check_tense_exclusion": true});
        let s = NameCheckSettings::from_lookup(&|k| french.get(k).cloned());
        assert!(!s.scope.plural_exclusion && !s.scope.tense_exclusion);
    }

    #[test]
    fn workers_follow_ner_and_the_budget() {
        assert_eq!(chapter_workers(false, 8, 0, 16), 1);
        assert_eq!(chapter_workers(true, 0, 0, 16), 4);
        assert_eq!(chapter_workers(true, 0, 2, 16), 1);
        assert_eq!(chapter_workers(true, 6, 0, 16), 6);
        assert_eq!(chapter_workers(true, 40, 0, 16), 16);
        assert_eq!(ner_threads(4, 16), 4);
        assert_eq!(ner_threads(8, 16), 2);
    }

    #[test]
    fn titles_report_and_summary() {
        let dir = tempfile::tempdir().unwrap();
        let headers = "Chapter Header Translations\n==================================================\n\nChapter 1:\n  Original:   발터 아르겐트의 검\n  Translated: Walter Argent's Sword\n  Output File: response_001.html\n----------------------------------------\n";
        std::fs::write(dir.path().join(HEADERS_FILE), headers).unwrap();
        std::fs::write(dir.path().join("response_001.html"), "<h1>Walter Argent's Sword</h1><p>Text.</p>").unwrap();
        let meta = json!({"title": "The Walter Argent Saga", "original_title": "발터 아르겐트 이야기"});
        std::fs::write(dir.path().join(METADATA_FILE), meta.to_string()).unwrap();
        let e = entries(&[row("발터 아르겐트", "Valter Argent", "character")]);
        let results = check_and_fix_titles(dir.path(), &e, true, Some(&walter()), &TITLE_FILES, true).unwrap();
        assert_eq!(results.len(), 2, "{results:?}");
        let text = std::fs::read_to_string(dir.path().join(HEADERS_FILE)).unwrap();
        assert!(text.contains("  Translated: Valter Argent's Sword\n"), "{text}");
        let html = std::fs::read_to_string(dir.path().join("response_001.html")).unwrap();
        assert!(html.contains("Valter Argent's Sword"));
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join(METADATA_FILE)).unwrap()).unwrap();
        assert_eq!(meta["title"], "The Valter Argent Saga");
        let lines = title_log_lines(&results, true);
        assert!(lines.iter().all(|l| l.ends_with("(fixed)")), "{lines:?}");
        let summary = summary_line(dir.path()).unwrap();
        assert!(summary.contains("2 name(s) in 2 file(s) differ from the glossary: 2 fixed, 0 to review"), "{summary}");
        let report = std::fs::read_to_string(dir.path().join(REPORT_DIR).join(REPORT_FILE)).unwrap();
        assert!(report.contains("<mark>Walter Argent</mark>"));
    }

    #[test]
    fn chapter_file_check_records_and_fixes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c1.html");
        std::fs::write(&path, "<p>Walter Argent drew the <b>Walter Argent</b> blade.</p>").unwrap();
        let e = entries(&[row("발터 아르겐트", "Valter Argent", "character")]);
        // Review first: only reported
        let (r, n) = check_and_fix_file(&path, "발터 아르겐트", &e, false, Some(&walter()), true).unwrap();
        assert_eq!((r.reportable().len(), n), (1, 0));
        assert!(std::fs::read_to_string(&path).unwrap().contains("Walter"));
        assert!(summary_line(dir.path()).unwrap().contains("0 fixed, 1 to review"));
        let (_, n) = check_and_fix_file(&path, "발터 아르겐트", &e, true, Some(&walter()), true).unwrap();
        assert_eq!(n, 2);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "<p>Valter Argent drew the <b>Valter Argent</b> blade.</p>");
        assert_eq!(chapter_log_lines(&r, true, 2), vec!["📖 Glossary name check: c1.html: Walter Argent → Valter Argent (fixed)".to_string()]);
        // after the fix the record is replaced: nothing left for this file
        let (r, _) = check_and_fix_file(&path, "발터 아르겐트", &e, true, Some(&walter()), true).unwrap();
        assert!(r.findings.is_empty());
        assert!(summary_line(dir.path()).unwrap().contains("every glossary name matches"));
    }

    #[test]
    fn apply_checked_backs_up_fixes_and_marks_the_report() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("c1.html");
        let original = "<p>Walter Argent drew the blade.</p>";
        std::fs::write(&path, original).unwrap();
        let e = entries(&[row("발터 아르겐트", "Valter Argent", "character")]);
        let (r, _) = check_and_fix_file(&path, "발터 아르겐트", &e, false, Some(&walter()), true).unwrap();
        let finding = r.reportable()[0].clone();
        // the dialog's JSON round trip
        let sent = finding_from_json(&finding_json(&finding, original, STATUS_REVIEW)).unwrap();
        assert_eq!((sent.raw.as_str(), sent.variants.clone()), (finding.raw.as_str(), finding.variants.clone()));
        let changed = fix_files(dir.path(), &[("c1.html".into(), vec![sent])], None).unwrap();
        assert_eq!(changed, vec![("c1.html".to_string(), 1)]);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "<p>Valter Argent drew the blade.</p>");
        assert_eq!(std::fs::read_to_string(dir.path().join(BACKUP_DIR).join("c1.html")).unwrap(), original);
        let rows = load_findings(dir.path());
        assert_eq!(rows["c1.html"][0]["status"], STATUS_FIXED_REVIEWED);
        assert!(summary_line(dir.path()).unwrap().contains("1 fixed, 0 to review"));
        // a second apply keeps the first (unfixed) backup
        std::fs::write(&path, "<p>Walter Argent again.</p>").unwrap();
        fix_files(dir.path(), &[("c1.html".into(), vec![finding])], None).unwrap();
        assert_eq!(std::fs::read_to_string(dir.path().join(BACKUP_DIR).join("c1.html")).unwrap(), original);
    }

    #[test]
    fn apply_checked_backs_up_title_files_and_their_chapters() {
        // as Python's fix_title_file(..., backup_dir): translated_headers.txt and the chapter file the
        // title was written into are both kept in the backup folder before the Apply checked fix
        let dir = tempfile::tempdir().unwrap();
        let headers = "Chapter 1:\n  Original:   발터 아르겐트의 검\n  Translated: Walter Argent's Sword\n  Output File: response_001.html\n";
        std::fs::write(dir.path().join(HEADERS_FILE), headers).unwrap();
        let chapter = "<h1>Walter Argent's Sword</h1><p>Text.</p>";
        std::fs::write(dir.path().join("response_001.html"), chapter).unwrap();
        let e = entries(&[row("발터 아르겐트", "Valter Argent", "character")]);
        let results = check_and_fix_titles(dir.path(), &e, false, Some(&walter()), &[HEADERS_FILE], true).unwrap();
        let finding = results[0].0.reportable()[0].clone();
        fix_files(dir.path(), &[(HEADERS_FILE.into(), vec![finding])], None).unwrap();
        assert!(std::fs::read_to_string(dir.path().join(HEADERS_FILE)).unwrap().contains("Translated: Valter Argent's Sword"));
        assert_eq!(std::fs::read_to_string(dir.path().join(BACKUP_DIR).join(HEADERS_FILE)).unwrap(), headers);
        assert_eq!(std::fs::read_to_string(dir.path().join(BACKUP_DIR).join("response_001.html")).unwrap(), chapter);
    }

    #[test]
    fn layers_take_a_raw_name_from_the_first_glossary() {
        let book = vec![row("발터", "Valter", "character")];
        let ext = vec![GlossaryRow { origin: LAYER_EXTENSION.into(), ..row("발터", "Walter", "character") }, GlossaryRow { origin: LAYER_EXTENSION.into(), ..row("린", "Rin", "character") }];
        let rows = layer_rows(vec![book, ext]);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].translated, "Valter");
        assert_eq!(rows[1].origin, LAYER_EXTENSION);
    }

    #[test]
    fn check_pairs_runs_in_parallel_and_keeps_order() {
        let e = entries(&[row("발터 아르겐트", "Valter Argent", "character")]);
        let pairs: Vec<(String, String, String)> = (0..6)
            .map(|i| ("발터 아르겐트".to_string(), format!("<p>So Walter Argent left {i}.</p>"), format!("c{i}.html")))
            .collect();
        let out = check_pairs(&pairs, &e, Some(&walter()), 3, &|| false);
        assert_eq!(out.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4, 5]);
        assert!(check_pairs(&pairs, &e, Some(&walter()), 3, &|| true).is_empty());
    }
}

#[cfg(test)]
mod parity_tests {
    use super::*;

    fn row(raw: &str, translated: &str, t: &str) -> GlossaryRow {
        GlossaryRow { raw: raw.into(), translated: translated.into(), entry_type: t.into(), origin: String::new() }
    }

    /// The NER stand-in of `tests/test_glossary_name_check.py` (`CapsTagger`): the capitalized runs.
    struct CapsTagger;

    impl NameTagger for CapsTagger {
        fn entity_texts(&self, text: &str) -> Vec<String> {
            capitalized_run().captures_iter(text).filter_map(Result::ok).map(|c| c[1].to_string()).collect()
        }
    }

    #[test]
    fn word_and_digit_classes_are_pythons() {
        // `_norm`: Python keeps "²" (a number, not a decimal digit) and drops a combining mark
        assert_eq!(norm("Demon King²"), "demonking²");
        assert_eq!(norm("Demon King2"), "demonking");
        assert_eq!(norm("Jose\u{301} Marquez"), "josemarquez");
        assert_eq!(digits("Demon King²"), "");
        assert_eq!(digits("Demon King٣"), "٣");
        assert!(py_is_digit('²') && !py_is_decimal('²') && py_is_word('²'));
        assert!(!py_is_word('\u{301}') && !py_is_alpha('\u{301}'));
        assert_eq!(py_pattern(r"(?<![\w'\-])x\W[^\w]\\w\s"), r"(?<![\p{L}\p{N}_'\-])x[^\p{L}\p{N}_][^\p{L}\p{N}_]\\w[\s\x{1C}-\x{1F}]");
        assert!(Regex::new(&py_pattern(r"^[^\W\d_]+$")).unwrap().is_match("Jose\u{301}") == false);
        assert!(Regex::new(&py_pattern(r"^[^\W\d_]+$")).unwrap().is_match("Jos²"));
    }

    #[test]
    fn superscript_and_combining_mark_names_match_pyside() {
        // the differential harness's `superscript_digit`: "Demon Kinq²" is a respelling of "Demon King²"
        let scope = NameCheckScope { mode: "all".into(), ..NameCheckScope::default() };
        let e = build_entries(&[row("마왕²", "Demon King²", "term")], &scope);
        let r = check_chapter("마왕²", "<p>They met Demon King2 there and Demon Kinq².</p>", &e, "f", Some(&CapsTagger), false);
        assert_eq!(r.findings.len(), 1);
        assert_eq!(r.findings[0].kind, KIND_VARIANT);
        assert_eq!(r.findings[0].variants, vec!["Demon Kinq²".to_string()]);
        // `combining_mark`: Python's `\w` stops a capitalized run at the mark, so nothing is close
        let e = build_entries(&[row("호세", "José Marquez", "character")], &NameCheckScope::default());
        let r = check_chapter("호세", "<p>They met Jose\u{301} Marqez there.</p>", &e, "f", Some(&CapsTagger), false);
        assert_eq!(r.findings.len(), 1);
        assert_eq!(r.findings[0].kind, KIND_MISSING);
    }

    #[test]
    fn auto_workers_use_the_qa_scanner_budget() {
        let none = |_: &str| -> Option<Value> { None };
        // nothing set: half the cores (16 cores -> 8, 2 chapters at 4 cores each), not every core
        assert_eq!(scan_max_workers(None, &none, 16), 8);
        assert_eq!(chapter_workers(true, 0, scan_max_workers(None, &none, 16), 16), 2);
        let qa = |k: &str| (k == "qa_scanner_config.max_workers").then(|| json!(12));
        assert_eq!(scan_max_workers(None, &qa, 16), 12);
        let hunter = |k: &str| (k == "ai_hunter_config.ai_hunter_max_workers").then(|| json!("0"));
        assert_eq!(scan_max_workers(None, &hunter, 16), 0);
        assert_eq!(chapter_workers(true, 0, 0, 16), 4);
        assert_eq!(scan_max_workers(Some(" 4 "), &qa, 16), 4);
        assert_eq!(scan_max_workers(Some("x"), &qa, 16), 12);
        let bad = |k: &str| (k == "qa_scanner_config.max_workers").then(|| json!("4.5"));
        assert_eq!(scan_max_workers(None, &bad, 16), 0);
    }

    #[test]
    fn qa_scan_logs_progress_and_honours_stop() {
        let start = std::time::Instant::now();
        let p = ScanProgress { shown: Mutex::new((0, start)) };
        let lines: Vec<String> = (0..25).filter_map(|i| p.line_at(i, 25, start)).collect();
        assert_eq!(lines.len(), 13, "{lines:?}"); // every 2nd chapter and the last
        assert_eq!(lines[0], "   📖 Glossary name check: 2/25 chapters (8%)");
        assert_eq!(lines.last().unwrap(), "   📖 Glossary name check: 25/25 chapters (100%)");
        let p = ScanProgress { shown: Mutex::new((0, start)) };
        assert!(p.line_at(0, 100, start).is_none());
        assert_eq!(p.line_at(2, 100, start + std::time::Duration::from_secs(16)).unwrap(), "   📖 Glossary name check: 3/100 chapters (3%)");
        assert!(p.line_at(1, 100, start + std::time::Duration::from_secs(40)).is_none()); // already past it

        let e = build_entries(&[row("발터 아르겐트", "Valter Argent", "character")], &NameCheckScope::default());
        let pairs: Vec<(String, String, String)> = (0..6)
            .map(|i| ("발터 아르겐트".to_string(), format!("<p>So Walter Argent left {i}.</p>"), format!("c{i}.html")))
            .collect();
        let seen = Mutex::new(Vec::new());
        let out = check_pairs_progress(&pairs, &e, Some(&CapsTagger), 1, &|| seen.lock().unwrap().len() >= 2, &|i, total| {
            seen.lock().unwrap().push((i, total));
        });
        assert_eq!(out.len(), 2);
        assert_eq!(*seen.lock().unwrap(), vec![(0, 6), (1, 6)]);
        let count = std::sync::atomic::AtomicUsize::new(0);
        let out = check_pairs_progress(&pairs, &e, Some(&CapsTagger), 3, &|| false, &|_, _| {
            count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        assert_eq!(out.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(count.load(std::sync::atomic::Ordering::SeqCst), 6);
    }

    #[test]
    fn metadata_fix_keeps_the_key_order() {
        let dir = tempfile::tempdir().unwrap();
        let text = "{\n  \"title\": \"Walter Argent's Sword\",\n  \"original_title\": \"발터 아르겐트의 검\",\n  \"zeta\": {\"b\": 1, \"a\": [2, 1]},\n  \"author\": \"A\"\n}";
        std::fs::write(dir.path().join(METADATA_FILE), text).unwrap();
        let e = build_entries(&[row("발터 아르겐트", "Valter Argent", "character")], &NameCheckScope::default());
        let results = check_and_fix_titles(dir.path(), &e, true, Some(&CapsTagger), &[METADATA_FILE], false).unwrap();
        assert_eq!(results.len(), 1);
        let after = std::fs::read_to_string(dir.path().join(METADATA_FILE)).unwrap();
        assert_eq!(
            after,
            "{\n  \"title\": \"Valter Argent's Sword\",\n  \"original_title\": \"발터 아르겐트의 검\",\n  \"zeta\": {\n    \"b\": 1,\n    \"a\": [\n      2,\n      1\n    ]\n  },\n  \"author\": \"A\"\n}"
        );
        // rows follow the file's order too
        let meta = "{\"title\": \"T\", \"original_title\": \"o\", \"author\": \"Au\", \"original_author\": \"oa\"}";
        let map: Map<String, Value> = serde_json::from_str(meta).unwrap();
        let rows = rows_in_file_order(metadata_rows(&map), meta);
        assert_eq!(rows.iter().map(|r| r.key.as_str()).collect::<Vec<_>>(), vec!["title", "author"]);
    }
}
