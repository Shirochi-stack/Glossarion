//! File-name chapter numbering of a translation run, as Glossarion numbers chapters
//! (`src/TransateKRtoEN.py`):
//!
//! - `extract_chapter_number_from_filename`: the last number in the chapter's file name; configured
//!   special files (`is_configured_special_filename`) are chapter 0;
//! - `detect_novel_numbering`: whether the book counts its chapters from 0 (file-name patterns,
//!   `Chapter N` near the start of the text);
//! - the chapter number of the run (`actual_chapter_num`): the file-name number plus "Chapter Number
//!   Offset" (`chapter_number_offset`), plus one for a 0-based book unless "Disable 0-based Chapter
//!   Detection" (`disable_zero_detection`) is on; special files stay 0;
//! - the number a chapter range is matched against (`_range_allows_chapter`): the spine position with
//!   `use_spine_order`; for EPUBs the last number in the file name (special files 0, no offset, the
//!   chapter preview's number); for other books the chapter number.
//!
//! Glossarion's other sources number their chapters in reading order (the text splitter's `num`), so a
//! non-EPUB chapter's file-name number is its position.
use crate::chapter_rules::SpecialFileRule;
use crate::tsettings::Settings;
use glossarion_core::config::ConfigStore;
use glossarion_core::progress::ChapterProgress;
use regex::Regex;
use std::collections::HashMap;
use std::sync::OnceLock;

/// The file name of a chapter path (`os.path.basename`).
pub fn base_name(path: &str) -> String {
    path.replace('\\', "/").rsplit('/').next().unwrap_or("").to_string()
}

/// `os.path.splitext(name)[0]`: the name without its last extension (a leading dot is not one).
pub fn strip_last_extension(name: &str) -> &str {
    match name.rfind('.') {
        Some(dot) if dot > 0 && !name[..dot].chars().all(|c| c == '.') => &name[..dot],
        _ => name,
    }
}

fn digit_runs(text: &str) -> Vec<&str> {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[0-9]+").unwrap())
        .find_iter(text)
        .map(|m| m.as_str())
        .collect()
}

/// The last number in `text`.
pub fn last_number(text: &str) -> Option<i64> {
    digit_runs(text).last().map(|d| parse_number(d))
}

fn parse_number(digits: &str) -> i64 {
    digits.parse::<i64>().unwrap_or(0)
}

/// `extract_chapter_number_from_filename`: the last number of the file name (extension and a
/// `response_` prefix removed); 0 for a configured special file or a name without digits.
pub fn filename_chapter_number(filename: &str, rule: &SpecialFileRule) -> i64 {
    let base = base_name(filename);
    let mut stem = strip_last_extension(&base).to_string();
    if stem.to_lowercase().starts_with("response_") {
        stem = stem["response_".len()..].to_string();
    }
    if rule.is_special(&stem) {
        return 0;
    }
    digit_runs(&stem).last().map(|d| parse_number(d)).unwrap_or(0)
}

/// `_preview_chapter_number_for_range`: the number an EPUB chapter range is matched against without
/// `use_spine_order`: the last number in the file name, 0 for a configured special file.
pub fn preview_chapter_number(filename: &str, rule: &SpecialFileRule) -> i64 {
    let name = base_name(filename);
    if rule.is_special(&name) {
        return 0;
    }
    digit_runs(&name).last().map(|d| parse_number(d)).unwrap_or(0)
}

/// `PatternManager.FILENAME_EXTRACT_PATTERNS` (Python's `(?=…)` lookahead written as a group).
fn filename_extract_patterns() -> &'static [Regex] {
    static PATTERNS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        [
            r"^\d{3}(\d)_(\d{2})_\.x?html?$",
            r"^\d{4}_(\d+)\.x?html?$",
            r"^\d+_(\d+)[_\.]",
            r"^(\d+)[_\.]",
            r"response_(\d+)_",
            r"response_(\d+)\.",
            r"(\d{3,5})[_\.]",
            r"[Cc]hapter[_\s]*(\d+)",
            r"[Cc]h[_\s]*(\d+)",
            r"No(\d+)Chapter",
            r"No(\d+)Section",
            r"No(\d+)(?:\.|_|$)",
            r"第(\d+)[章话回]",
            r"_(\d+)(?:_|\.|$)",
            r"^(\d+)(?:_|\.|$)",
            r"(\d+)",
        ]
        .iter()
        .map(|p| Regex::new(p).unwrap())
        .collect()
    })
}

/// One chapter as `detect_novel_numbering` sees it: its file name and the start of its body.
pub struct NumberingSample {
    pub filename: String,
    pub body: String,
}

/// `detect_novel_numbering`: true when the book numbers its chapters from 0.
pub fn detect_novel_numbering(chapters: &[NumberingSample], rule: &SpecialFileRule) -> bool {
    if chapters.is_empty() {
        return false;
    }
    static PREFIX_SUFFIX: OnceLock<Regex> = OnceLock::new();
    static CONTENT: OnceLock<Regex> = OnceLock::new();
    let prefix_suffix = PREFIX_SUFFIX.get_or_init(|| Regex::new(r"(?i)^(\d+)_(\d+)[_\.]").unwrap());
    let content_re = CONTENT.get_or_init(|| Regex::new(r"(?i)Chapter\s+(\d+)").unwrap());

    let mut filename_numbers: Vec<i64> = Vec::new();
    let mut content_numbers: Vec<i64> = Vec::new();
    let mut prefix_suffix_numbers: Vec<i64> = Vec::new();
    for chapter in chapters {
        let filename = base_name(&chapter.filename);
        if filename.is_empty() {
            continue;
        }
        if rule.is_special(&filename) {
            continue;
        }
        let mut extracted: Option<i64> = None;
        if let Some(c) = prefix_suffix.captures(&filename) {
            let n = parse_number(&c[2]);
            prefix_suffix_numbers.push(n);
            extracted = Some(n);
        } else {
            for re in filename_extract_patterns() {
                if let Some(c) = re.captures(&filename) {
                    extracted = Some(parse_number(&c[1]));
                    break;
                }
            }
        }
        if let Some(n) = extracted {
            filename_numbers.push(n);
        }
        let preview: String = chapter.body.chars().take(1000).collect();
        if let Some(c) = content_re.captures(&preview) {
            content_numbers.push(parse_number(&c[1]));
        }
    }

    // 1. a prefix_suffix pattern ("0000_1.xhtml") is trusted alone
    if let Some(min) = prefix_suffix_numbers.iter().min() {
        return *min < 1;
    }
    // 2. "Chapter N" in the text
    if let Some(min) = content_numbers.iter().min() {
        if content_numbers.contains(&0) && content_numbers.contains(&1) {
            return true;
        }
        if *min == 1 {
            return false;
        }
    }
    // 3. the file-name numbers: the longer sequence from 0 or from 1
    if let Some(min) = filename_numbers.iter().min() {
        let count_from = |start: i64| {
            let mut n = 0usize;
            let mut i = start;
            while i < chapters.len() as i64 + start && filename_numbers.contains(&i) {
                n += 1;
                i += 1;
            }
            n
        };
        let zero_sequence = count_from(0);
        let one_sequence = count_from(1);
        if one_sequence > zero_sequence && *min >= 1 {
            return false;
        }
        if filename_numbers.contains(&0) && zero_sequence >= 3 {
            return true;
        }
    }
    false
}

/// The numbering settings of a run.
#[derive(Debug, Clone)]
pub struct ChapterNumbering {
    /// `chapter_number_offset`.
    pub offset: i64,
    /// `disable_zero_detection`.
    pub disable_zero_detection: bool,
    /// `use_spine_order`: chapter ranges count spine positions.
    pub use_spine_order: bool,
    /// The book was detected as 0-based (only looked at while zero detection is on).
    pub zero_based: bool,
}

impl ChapterNumbering {
    pub fn load(cfg: &ConfigStore) -> Self {
        let s = Settings::new(cfg);
        Self {
            offset: s.int("chapter_number_offset", 0),
            // PySide6's default is on (pyside6_defaults.json)
            disable_zero_detection: s.boolean("disable_zero_detection", true),
            use_spine_order: s.boolean("use_spine_order", false),
            zero_based: false,
        }
    }

    /// `actual_chapter_num` from a raw (file-name) number: special files are 0; otherwise the offset is
    /// added, and one more for a 0-based book unless zero detection is disabled.
    pub fn actual_number(&self, raw: i64, is_special: bool) -> i64 {
        if is_special {
            return 0;
        }
        let n = raw + self.offset;
        if !self.disable_zero_detection && self.zero_based {
            n + 1
        } else {
            n
        }
    }
}

/// The chapter numbers of one book's run, by chapter key.
#[derive(Debug, Clone, Default)]
pub struct BookChapterNumbers {
    actual: HashMap<String, i64>,
    range: HashMap<String, i64>,
}

impl BookChapterNumbers {
    /// The chapter number (`actual_chapter_num`); the spine position when the chapter is unknown.
    pub fn actual(&self, ch: &ChapterProgress) -> i64 {
        self.actual.get(&ch.key).copied().unwrap_or(ch.spine_index.max(0) + 1)
    }

    /// The number a chapter range is matched against.
    pub fn range(&self, ch: &ChapterProgress) -> i64 {
        self.range.get(&ch.key).copied().unwrap_or(ch.spine_index.max(0) + 1)
    }

    /// Is the chapter inside one of the ranges (`parse_chapter_range`)?
    pub fn in_ranges(&self, ch: &ChapterProgress, ranges: &[(usize, usize)]) -> bool {
        let n = self.range(ch);
        n >= 0 && crate::runner::chapter_in_ranges(n as usize, ranges)
    }
}

/// Number the chapters of a book. `body_of` gives a chapter's source HTML; it is only read for an EPUB
/// while zero detection is on (`detect_novel_numbering` looks at the start of the text).
pub fn number_book_chapters(
    cfg: &ConfigStore,
    chapters: &[ChapterProgress],
    is_epub: bool,
    body_of: impl Fn(&ChapterProgress) -> String,
) -> BookChapterNumbers {
    let rule = SpecialFileRule::load(cfg);
    let mut numbering = ChapterNumbering::load(cfg);
    let mut ordered: Vec<&ChapterProgress> = chapters.iter().collect();
    ordered.sort_by_key(|c| c.spine_index);
    if is_epub && !numbering.disable_zero_detection {
        let samples: Vec<NumberingSample> = ordered
            .iter()
            .map(|c| NumberingSample {
                filename: c.source_href.clone(),
                body: crate::postprocess::extract_body_inner(&body_of(c)),
            })
            .collect();
        numbering.zero_based = detect_novel_numbering(&samples, &rule);
    }
    let mut out = BookChapterNumbers::default();
    for c in ordered {
        let spine_pos = c.spine_index.max(0) + 1;
        let (actual, preview) = if is_epub {
            let name = base_name(&c.source_href);
            let special = rule.is_special(&name);
            (
                numbering.actual_number(filename_chapter_number(&name, &rule), special),
                preview_chapter_number(&name, &rule),
            )
        } else {
            let actual = numbering.actual_number(spine_pos, false);
            (actual, actual)
        };
        let range = if numbering.use_spine_order { spine_pos } else { preview };
        out.actual.insert(c.key.clone(), actual);
        out.range.insert(c.key.clone(), range);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::{json, Value};

    fn cfg_with(entries: &[(&str, Value)]) -> ConfigStore {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut map = serde_json::Map::new();
        for (k, v) in entries {
            map.insert((*k).to_string(), v.clone());
        }
        cfg.patch(&map).unwrap();
        cfg
    }

    fn chapter(idx: i64, href: &str) -> ChapterProgress {
        ChapterProgress {
            book_id: "b".into(),
            key: format!("{}", idx + 1),
            spine_index: idx,
            title: String::new(),
            subtitle: String::new(),
            source_href: href.into(),
            output_file: String::new(),
            status: "pending".into(),
            previous_status: String::new(),
            model: String::new(),
            key_identifier: String::new(),
            chunks: 0,
            qa_failed: false,
            qa_issues: Vec::new(),
            qa_issue_previews: Vec::new(),
            content_hash: String::new(),
            refinement_status: String::new(),
            refinement_model: String::new(),
            refined_at: None,
            refinement_error: String::new(),
            unrefined_backup_file: String::new(),
            qa_ignored: false,
        }
    }

    #[test]
    fn file_names_give_the_last_number_and_special_files_zero() {
        let rule = SpecialFileRule::load(&cfg_with(&[]));
        assert_eq!(filename_chapter_number("OEBPS/Text/ch0012.xhtml", &rule), 12);
        assert_eq!(filename_chapter_number("part2_chapter_07.html", &rule), 7);
        assert_eq!(filename_chapter_number("response_0003_slug.html", &rule), 3);
        assert_eq!(filename_chapter_number("nonumber.xhtml", &rule), 0);
        assert_eq!(filename_chapter_number("copyright.xhtml", &rule), 0);
        // a numbered special file is still chapter 0
        assert_eq!(filename_chapter_number("notice0001.xhtml", &rule), 0);
        assert_eq!(preview_chapter_number("OEBPS/Text/ch0012.xhtml", &rule), 12);
        assert_eq!(preview_chapter_number("toc.xhtml", &rule), 0);
    }

    #[test]
    fn zero_based_books_are_detected_from_names_and_text() {
        let rule = SpecialFileRule::load(&cfg_with(&[]));
        let sample = |name: &str, body: &str| NumberingSample { filename: name.into(), body: body.into() };
        let zero: Vec<NumberingSample> =
            (0..5).map(|i| sample(&format!("chapter{i}.xhtml"), "")).collect();
        assert!(detect_novel_numbering(&zero, &rule));
        let one: Vec<NumberingSample> =
            (1..6).map(|i| sample(&format!("chapter{i}.xhtml"), "")).collect();
        assert!(!detect_novel_numbering(&one, &rule));
        // "0000_1.xhtml" style: the second number is trusted alone
        let prefixed = vec![sample("0000_0.xhtml", ""), sample("0001_1.xhtml", "")];
        assert!(detect_novel_numbering(&prefixed, &rule));
        // "Chapter 0" and "Chapter 1" in the text
        let text = vec![sample("a.xhtml", "<p>Chapter 0</p>"), sample("b.xhtml", "<p>Chapter 1</p>")];
        assert!(detect_novel_numbering(&text, &rule));
        assert!(!detect_novel_numbering(&[], &rule));
    }

    #[test]
    fn offset_and_zero_detection_change_the_chapter_number() {
        let hrefs = ["Text/toc.xhtml", "Text/ch0000.xhtml", "Text/ch0001.xhtml", "Text/ch0002.xhtml"];
        let chapters: Vec<ChapterProgress> = hrefs.iter().enumerate().map(|(i, h)| chapter(i as i64, h)).collect();
        let body = |_: &ChapterProgress| String::new();

        // PySide6 defaults: zero detection disabled, no offset
        let plain = number_book_chapters(&cfg_with(&[]), &chapters, true, body);
        assert_eq!(plain.actual(&chapters[0]), 0);
        assert_eq!(plain.actual(&chapters[2]), 1);

        let detected = number_book_chapters(&cfg_with(&[("disable_zero_detection", json!(false))]), &chapters, true, body);
        assert_eq!(detected.actual(&chapters[1]), 1);
        assert_eq!(detected.actual(&chapters[3]), 3);
        assert_eq!(detected.actual(&chapters[0]), 0);

        let offset = number_book_chapters(&cfg_with(&[("chapter_number_offset", json!(10))]), &chapters, true, body);
        assert_eq!(offset.actual(&chapters[2]), 11);
        assert_eq!(offset.actual(&chapters[0]), 0);
        // an EPUB range is matched against the file-name number, without the offset
        assert_eq!(offset.range(&chapters[2]), 1);
        assert!(offset.in_ranges(&chapters[2], &[(1, 1)]));

        // spine order: positions
        let spine = number_book_chapters(&cfg_with(&[("use_spine_order", json!(true))]), &chapters, true, body);
        assert_eq!(spine.range(&chapters[2]), 3);

        // other books: reading order plus the offset, for the number and the range
        let txt = number_book_chapters(&cfg_with(&[("chapter_number_offset", json!("5"))]), &chapters, false, body);
        assert_eq!(txt.actual(&chapters[0]), 6);
        assert!(txt.in_ranges(&chapters[0], &[(6, 6)]));
        assert!(!txt.in_ranges(&chapters[0], &[(1, 1)]));
    }

    #[test]
    fn configured_special_lists_decide_chapter_zero() {
        let rule = SpecialFileRule::load(&cfg_with(&[("special_file_keywords", json!("afterword"))]));
        assert_eq!(filename_chapter_number("afterword_3.xhtml", &rule), 0);
        assert_eq!(filename_chapter_number("copyright_3.xhtml", &rule), 3);
    }
}
