//! Auto Redaction: the user's own words leave the computer as `<Context_0001>` and come back as themselves.
//!
//! The rules of PySide6's `src/auto_redaction.py`. Off by default (`auto_redaction_enabled`); only the words
//! the user listed (`auto_redaction_words`) are redacted, and nothing is added to a prompt. The glossary has no
//! part in this: its own requests and the glossary block of a prompt ([`register_glossary_text`]) go out as
//! they are.

use crate::config::ConfigStore;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

pub const ENABLED_KEY: &str = "auto_redaction_enabled";
pub const WORDS_KEY: &str = "auto_redaction_words";

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A word or phrase as it is stored: one line, single spaces.
pub fn clean_word(text: &str) -> String {
    text.replace('\u{feff}', "").split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The configured words, without repeats (upper and lower case count as the same word).
pub fn load_words(cfg: &ConfigStore) -> Vec<String> {
    let Ok(Some(Value::Array(items))) = cfg.get(WORDS_KEY) else { return Vec::new() };
    let mut seen = HashSet::new();
    items
        .iter()
        .filter_map(|v| v.as_str())
        .map(clean_word)
        .filter(|w| !w.is_empty() && seen.insert(w.to_lowercase()))
        .collect()
}

/// Letters and digits of scripts that put spaces between words: a listed word that starts or ends with one is
/// matched whole. Korean, Chinese and Japanese attach to the next letter.
fn spaced(c: char) -> bool {
    matches!(c, '0'..='9' | 'A'..='Z' | 'a'..='z' | '\u{c0}'..='\u{24f}' | '\u{370}'..='\u{52f}' | '\u{1e00}'..='\u{1eff}')
}

/// A listed word that is also an HTML tag name ("title") is left alone inside a tag.
const HTML_TAGS: &str = " a abbr address article aside audio b base blockquote body br button caption center cite code col \
colgroup dd del details div dl dt em figcaption figure font footer form h1 h2 h3 h4 h5 h6 head header hr html i iframe \
image img input ins kbd label li link main map mark meta nav ol option p path picture pre q rp rt ruby s samp section \
select small source span strike strong style sub summary sup svg table tbody td template textarea tfoot th thead time \
title tr tt u ul var video wbr ";

struct Word {
    pattern: Regex,
    whole_start: bool,
    whole_end: bool,
}

/// The listed words, longest first (a phrase wins over a word in it).
pub struct Words(Vec<Word>);

impl Words {
    pub fn new<S: AsRef<str>>(words: &[S]) -> Option<Self> {
        let mut list: Vec<String> = words.iter().map(|w| clean_word(w.as_ref())).filter(|w| !w.is_empty()).collect();
        list.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
        let words: Vec<Word> = list
            .iter()
            .filter_map(|w| {
                let body = w.split(' ').map(regex::escape).collect::<Vec<_>>().join(r"\s+");
                Some(Word {
                    pattern: RegexBuilder::new(&body).case_insensitive(true).build().ok()?,
                    whole_start: w.chars().next().is_some_and(spaced),
                    whole_end: w.chars().next_back().is_some_and(spaced),
                })
            })
            .collect();
        (!words.is_empty()).then_some(Self(words))
    }

    /// The matches in `text`, in order and without overlaps: the first one, and of those the longest word.
    fn matches(&self, text: &str) -> Vec<(usize, usize)> {
        let mut found = Vec::new();
        for (rank, word) in self.0.iter().enumerate() {
            let mut at = 0;
            while let Some(m) = word.pattern.find_at(text, at) {
                let (start, end) = (m.start(), m.end());
                let inside = (word.whole_start && text[..start].chars().next_back().is_some_and(spaced))
                    || (word.whole_end && text[end..].chars().next().is_some_and(spaced));
                if !inside {
                    found.push((start, rank, end));
                }
                at = start + text[start..].chars().next().map_or(1, char::len_utf8);
            }
        }
        found.sort_unstable();
        let mut last = 0;
        found.retain(|&(start, _, end)| {
            let free = start >= last;
            if free {
                last = end;
            }
            free
        });
        found.into_iter().map(|(start, _, end)| (start, end)).collect()
    }
}

// A listed line of a book can have markup in it ("...<b>...</b>...", furigana, "&amp;"). It is looked for a second
// time in the text without that markup, and what it covers is replaced as a whole when the tags in it are complete.
static MARKUP: LazyLock<Regex> = LazyLock::new(|| {
    let inline = "a|abbr|acronym|b|bdi|bdo|big|cite|code|del|dfn|em|font|i|ins|kbd|label|mark|q|rb|ruby|s|samp|small|span|\
strike|strong|sub|sup|time|tt|u|var|wbr";
    Regex::new(&format!(
        r"(?i)(<r[tp]\b[^<>]*>[^<]*</r[tp]\s*>)|(</?(?:{inline})\b[^<>]*>)|(</?[A-Za-z!][^<>]*>)|(&(?:amp|lt|gt|quot|apos|nbsp|\#39|\#160);)"
    ))
    .expect("markup pattern")
});
static TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<(/?)([A-Za-z][\w:-]*)[^<>]*?(/?)>").expect("tag pattern"));
static TAG_BEFORE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"<[A-Za-z][^<>]*>\z").expect("tag pattern"));
static TAG_AFTER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\A(?:<r[tp]\b[^<>]*>[^<]*</r[tp]\s*>)*</[^<>]*>").expect("tag pattern"));

/// `text` without its inline markup, and its parts: (start in the result, start in `text`, end in `text`, copied as
/// it is). Other tags stay a break no word reaches over.
fn unmarked(text: &str) -> (String, Vec<(usize, usize, usize, bool)>) {
    let mut out = String::with_capacity(text.len());
    let mut parts = Vec::new();
    let mut last = 0;
    for c in MARKUP.captures_iter(text) {
        let whole = c.get(0).expect("a match");
        if whole.start() > last {
            parts.push((out.len(), last, whole.start(), true));
            out.push_str(&text[last..whole.start()]);
        }
        last = whole.end();
        let put = if c.get(3).is_some() {
            '\0'
        } else if let Some(entity) = c.get(4) {
            match entity.as_str().to_ascii_lowercase().as_str() {
                "&amp;" => '&',
                "&lt;" => '<',
                "&gt;" => '>',
                "&quot;" => '"',
                "&apos;" | "&#39;" => '\'',
                _ => ' ',
            }
        } else {
            continue;
        };
        parts.push((out.len(), whole.start(), whole.end(), false));
        out.push(put);
    }
    if last < text.len() {
        parts.push((out.len(), last, text.len(), true));
        out.push_str(&text[last..]);
    }
    (out, parts)
}

/// (closing tags without their start, opening tags without their end) in `piece`; None when they cross.
fn open_tags(piece: &str) -> Option<(usize, usize)> {
    let mut closing = 0;
    let mut opened: Vec<String> = Vec::new();
    for c in TAG.captures_iter(piece) {
        let name = c[2].to_lowercase();
        if !c[3].is_empty() || name == "wbr" {
            continue;
        }
        if c[1].is_empty() {
            opened.push(name);
        } else if opened.last() == Some(&name) {
            opened.pop();
        } else if opened.is_empty() {
            closing += 1;
        } else {
            return None;
        }
    }
    Some((closing, opened.len()))
}

/// The matches that have markup in them, as spans of `text`.
fn marked_spans(words: &Words, text: &str) -> Vec<(usize, usize)> {
    if !text.contains(['<', '&']) {
        return Vec::new();
    }
    let (plain, parts) = unmarked(text);
    if plain == text {
        return Vec::new();
    }
    let part = |at: usize| parts[parts.partition_point(|p| p.0 <= at) - 1];
    let mut spans = Vec::new();
    for (from, to) in words.matches(&plain) {
        let (start_out, start_in, _, copied) = part(from);
        let mut start = if copied { start_in + from - start_out } else { start_in };
        let (end_out, end_in, part_end, copied) = part(to - 1);
        let mut end = if copied { end_in + to - end_out } else { part_end };
        if text[start..end] == plain[from..to] {
            continue; // no markup in it: found in the text itself
        }
        let mut tags = open_tags(&text[start..end]);
        while tags.is_some_and(|t| t.0 > 0) {
            // "<b>Ann</b> Lee": the <b> belongs to it
            let from = text[..start].rfind('<').unwrap_or(start);
            let Some(before) = TAG_BEFORE.find(&text[from..start]) else { break };
            start = from + before.start();
            tags = open_tags(&text[start..end]);
        }
        while tags.is_some_and(|t| t.1 > 0) {
            let Some(after) = TAG_AFTER.find(&text[end..]) else { break };
            end += after.end();
            tags = open_tags(&text[start..end]);
        }
        if tags == Some((0, 0)) {
            spans.push((start, end));
        }
    }
    spans
}

/// The words a request uses: None while the setting is off or the list is empty.
pub fn active_words(cfg: &ConfigStore) -> Option<Arc<Words>> {
    if !cfg.get_bool_any(&[ENABLED_KEY], false) {
        return None;
    }
    type Cache = Option<(Vec<String>, Option<Arc<Words>>)>;
    static CACHE: Mutex<Cache> = Mutex::new(None);
    let list = load_words(cfg);
    let mut cache = lock(&CACHE);
    match &*cache {
        Some((known, words)) if *known == list => words.clone(),
        _ => {
            let words = Words::new(&list).map(Arc::new);
            *cache = Some((list, words.clone()));
            words
        }
    }
}

// A word keeps its number while the app runs: the same word reads the same in every request.
#[derive(Default)]
struct Numbers {
    by_word: HashMap<String, u32>,
    by_number: HashMap<u32, String>,
}

static NUMBERS: LazyLock<Mutex<Numbers>> = LazyLock::new(Default::default);

fn number_of(word: &str, literal: &BTreeSet<u32>) -> u32 {
    let mut known = lock(&NUMBERS);
    if let Some(&n) = known.by_word.get(word).filter(|n| !literal.contains(n)) {
        return n;
    }
    let mut n = known.by_number.len() as u32 + 1;
    while known.by_number.contains_key(&n) || literal.contains(&n) {
        n += 1;
    }
    known.by_word.insert(word.to_string(), n);
    known.by_number.insert(n, word.to_string());
    n
}

/// Characters of glossary blocks kept; past it the oldest blocks go.
const GLOSSARY_LIMIT: usize = 64 * 1024 * 1024;
static GLOSSARY: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());

/// Remember a glossary block that was just put into a prompt: it is sent as it is.
pub fn register_glossary_text(text: &str) {
    if text.trim().is_empty() {
        return;
    }
    let mut blocks = lock(&GLOSSARY);
    if let Some(i) = blocks.iter().position(|b| b == text) {
        blocks.remove(i);
    }
    blocks.push_back(text.to_string());
    let mut size: usize = blocks.iter().map(String::len).sum();
    while size > GLOSSARY_LIMIT && blocks.len() > 1 {
        size -= blocks.pop_front().map_or(0, |b| b.len());
    }
}

fn glossary_spans(text: &str) -> Vec<(usize, usize)> {
    lock(&GLOSSARY).iter().filter_map(|b| text.find(b.as_str()).map(|at| (at, at + b.len()))).collect()
}

/// A placeholder as models send it back: escaped, other case, closed like a tag (group 3 and 4), or without its
/// brackets (group 5).
static PLACEHOLDER: LazyLock<Regex> = LazyLock::new(|| {
    let (open, close) = (r"(?:<|&lt;|\\u003c|＜)", r"(?:>|&gt;|\\u003e|＞)");
    let name = r"context[ _-]?([0-9]{1,9})";
    Regex::new(&format!(
        r"(?i)({open}\s*{name}\s*/?\s*{close})(\s*{open}\s*/\s*{name}\s*{close})?|(?-u:\b)context_([0-9]{{4,9}})(?-u:\b)"
    ))
    .expect("placeholder pattern")
});

fn placeholder_numbers(text: &str) -> BTreeSet<u32> {
    PLACEHOLDER
        .captures_iter(text)
        .filter_map(|c| c.get(2).or_else(|| c.get(5)).and_then(|m| m.as_str().parse().ok()))
        .collect()
}

/// The placeholders of one request. Saved with an async batch, whose reply can arrive in a later session.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Redaction {
    pub words: BTreeMap<u32, String>,
    /// `<Context_0007>` the text itself had: never touched.
    #[serde(default)]
    pub literal: BTreeSet<u32>,
    #[serde(skip)]
    pub count: usize,
}

impl Redaction {
    /// For a request made of these texts.
    pub fn for_texts<'a>(texts: impl IntoIterator<Item = &'a str>) -> Self {
        Self { literal: texts.into_iter().flat_map(placeholder_numbers).collect(), ..Default::default() }
    }

    pub fn redact(&mut self, words: &Words, text: &str) -> String {
        let glossary = glossary_spans(text);
        let free = |start: usize, end: usize, taken: &[(usize, usize)]| !taken.iter().any(|&(a, b)| start < b && end > a);
        let mut marked: Vec<(usize, usize)> = Vec::new();
        for (start, end) in marked_spans(words, text) {
            if free(start, end, &glossary) && free(start, end, &marked) {
                marked.push((start, end));
            }
        }
        let mut found: Vec<(usize, usize, bool)> = words
            .matches(text)
            .into_iter()
            .filter(|&(start, end)| free(start, end, &glossary) && free(start, end, &marked))
            .map(|(start, end)| (start, end, false))
            .collect();
        found.extend(marked.iter().map(|&(start, end)| (start, end, true)));
        found.sort_unstable();
        let mut out = String::with_capacity(text.len());
        let mut done = 0;
        for (start, end, has_markup) in found {
            let word = &text[start..end];
            let before = &text[..start];
            let tag = (before.ends_with('<') || before.ends_with("</"))
                && !word.contains(' ')
                && HTML_TAGS.contains(&format!(" {} ", word.to_lowercase()));
            if tag && !has_markup {
                continue;
            }
            let number = number_of(word, &self.literal);
            self.words.insert(number, word.to_string());
            self.count += 1;
            out.push_str(&text[done..start]);
            out.push_str(&format!("<Context_{number:04}>"));
            done = end;
        }
        out.push_str(&text[done..]);
        out
    }

    /// `text` with every placeholder turned back into its word. A number of an earlier request is known too; one
    /// that stands for nothing stays as it is.
    pub fn restore(&self, text: &str) -> String {
        PLACEHOLDER
            .replace_all(text, |c: &regex::Captures| {
                let whole = c[0].to_string();
                let Some(number) = c.get(2).or_else(|| c.get(5)).and_then(|m| m.as_str().parse::<u32>().ok()) else {
                    return whole;
                };
                if self.literal.contains(&number) {
                    return whole;
                }
                let word = self.words.get(&number).cloned().or_else(|| lock(&NUMBERS).by_number.get(&number).cloned());
                let Some(word) = word else { return whole };
                // `<Context_0001></Context_0001>` is one placeholder; another tag behind it is not part of it
                let closing = c.get(3).map_or("", |m| m.as_str());
                let same = c.get(4).is_some_and(|m| m.as_str().parse() == Ok(number));
                if same { word } else { format!("{word}{closing}") }
            })
            .into_owned()
    }

    /// How many different redacted words of `sent` the reply does not mention, and how many there were.
    pub fn missing_from(&self, sent: &str, reply: &str) -> (usize, usize) {
        let back = placeholder_numbers(reply);
        let wanted: Vec<u32> = placeholder_numbers(sent).into_iter().filter(|n| self.words.contains_key(n)).collect();
        (wanted.iter().filter(|n| !back.contains(n)).count(), wanted.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(words: &[&str], text: &str) -> (String, Redaction) {
        let words = Words::new(words).unwrap();
        let mut r = Redaction::for_texts([text]);
        let out = r.redact(&words, text);
        (out, r)
    }

    #[test]
    fn words_become_placeholders_and_come_back_exactly() {
        let text = "<p>김철수는 Annual Ann, john\n smith, JOHN &lt;John&gt;</p>";
        let (out, r) = run(&["김철수", "Ann", "John Smith", "John"], text);
        for gone in ["김철수", "Ann,", "john", "JOHN", "John"] {
            assert!(!out.contains(gone), "{gone} in {out}");
        }
        assert!(out.contains("Annual") && out.contains(">는"), "{out}");
        assert_eq!((r.count, r.words.len()), (5, 5));
        assert_eq!(r.restore(&out), text);
    }

    #[test]
    fn replies_with_changed_placeholders_are_restored() {
        let (out, r) = run(&["비밀단어"], "비밀단어");
        let n: u32 = *r.words.keys().next().unwrap();
        assert_eq!(out, format!("<Context_{n:04}>"));
        for form in [
            format!("&lt;Context_{n:04}&gt;"),
            format!("<context_{n}>"),
            format!("<Context_{n:04}></Context_{n:04}>"),
            format!("Context_{n:04}"),
            format!("\\u003cContext_{n:04}\\u003e"),
        ] {
            assert_eq!(r.restore(&form), "비밀단어", "{form}");
        }
        assert_eq!(r.restore("<Context_99999999>"), "<Context_99999999>");
        assert_eq!(r.missing_from(&out, "nothing"), (1, 1));
        assert_eq!(r.missing_from(&out, &out), (0, 1));
    }

    #[test]
    fn a_placeholder_already_in_the_text_is_left_alone() {
        let text = "<Context_0001> <Context_0002> 원래단어";
        let (out, r) = run(&["원래단어"], text);
        assert!(out.starts_with("<Context_0001> <Context_0002> <Context_"));
        assert_eq!(r.restore(&out), text);
    }

    #[test]
    fn tags_and_the_glossary_block_are_left_alone() {
        register_glossary_text("* 글로서리이름 = Name");
        let text = "<title>Title</title> 글로서리이름\n\n* 글로서리이름 = Name";
        let (out, r) = run(&["title", "글로서리이름"], text);
        assert!(out.starts_with("<title><Context_") && out.contains("</title>"), "{out}");
        assert!(out.ends_with("\n\n* 글로서리이름 = Name"), "{out}");
        assert_eq!(r.count, 2);
        assert_eq!(r.restore(&out), text);
    }

    #[test]
    fn a_whole_line_is_found_with_markup_in_it() {
        for (word, text, sent) in [
            ("나는 문을 열었다.", "<p>나는 <b>문을</b> 열었다.</p>", "<p>#</p>"),
            ("漢字を読む", "<p><ruby>漢字<rt>かんじ</rt></ruby>を読む</p>", "<p>#</p>"),
            ("を読む漢字", "<p>を読む<ruby>漢字<rt>かんじ</rt></ruby></p>", "<p>#</p>"),
            ("A & B 회사", "<p>A &amp; B 회사</p>", "<p>#</p>"),
            ("하나 둘", "<p>하나&nbsp;<b>둘</b></p>", "<p>#</p>"),
            // not across paragraphs, and never half of a tag pair
            ("김철수", "<p>김</p><p>철수</p>", "<p>김</p><p>철수</p>"),
            ("나다", "<i>가나</i>다", "<i>가나</i>다"),
        ] {
            let (out, r) = run(&[word], text);
            let expected = match r.words.keys().next() {
                Some(n) => sent.replace('#', &format!("<Context_{n:04}>")),
                None => sent.to_string(),
            };
            assert_eq!(out, expected, "{text}");
            assert_eq!(r.restore(&out), text);
        }
    }

    #[test]
    fn a_saved_redaction_restores_in_a_later_session() {
        let (out, r) = run(&["나중에"], "나중에 온다");
        let saved: Redaction = serde_json::from_str(&serde_json::to_string(&r).unwrap()).unwrap();
        assert_eq!(saved.restore(&out), "나중에 온다");
    }
}
