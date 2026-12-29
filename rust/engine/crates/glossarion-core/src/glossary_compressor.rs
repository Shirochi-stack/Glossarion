//! Which entries of a glossary text a request carries: PySide6's `glossary_compressor.py`.
//!
//! [`compress`] keeps the lines of one glossary (the token-efficient `=== SECTION ===` / `* raw =
//! translated` text, the older `* translated (raw) [gender]` lines, the legacy CSV, or any other text
//! line by line) whose names are in the source text; [`drop_covered_names`] then leaves out a short
//! name that the text only has inside longer names being sent; [`merge_glossary_texts`] makes one
//! block of the book's glossary, the extension and the unified glossary.

use crate::gender_tracking::{self, GenderContext, BINARY_GENDERS};
use crate::glossary_matching::{
    find_with_boundaries, is_despaced_char, match_term, term_script, term_variants, MatchConfig, MatchResult,
    NameIndex, Prepared, ScopedMatcher, TranslatedText, TIER_DESPACED, TIER_HONORIFIC, TIER_NORM, TIER_WEAK,
};
use crate::glossary_rules::{legacy_text_contains_term, CompressionSettings, EntryTypes, MatchEngine, StrictScope};
use crate::py_text;
use regex::Regex;
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

const SEP: char = '\u{1F}';
/// `UNIFIED_GLOSSARY_MIN_TERM_LENGTH`.
const UNIFIED_MIN_TERM_LENGTH: usize = 2;
const FALLBACK_MAX_CANDIDATES: usize = 6;

/// What one glossary of a request is compressed with (`compress_glossary`'s keyword arguments).
#[derive(Clone, Copy)]
pub struct CompressOptions<'a> {
    pub settings: &'a CompressionSettings,
    /// The glossary's file: its reviewed overrides (`<stem>_match_allowlist.json`) lie beside it, and
    /// the `glossary_unified` one has rules of its own.
    pub glossary_path: Option<&'a Path>,
    /// Raw names (NFC, casefolded) another glossary of this request already carries.
    pub exclude_raw_names: Option<&'a HashSet<String>>,
    /// Keep every entry but the excluded ones: a glossary sent whole.
    pub keep_all: bool,
    /// The chapter's translation so far: an entry whose translation is in it is already applied.
    pub translated_text: Option<&'a TranslatedText>,
    pub genders: Option<&'a GenderContext>,
    /// The source text was read by OCR, which drops most Korean word spaces.
    pub ocr_source: bool,
    /// Other names the user gave an entry, by raw name (Glossarion Rust's aliases).
    pub aliases: Option<&'a HashMap<String, Vec<String>>>,
    /// The app's logs folder ("Log Match Differences").
    pub logs_dir: Option<&'a Path>,
}

impl<'a> CompressOptions<'a> {
    pub fn new(settings: &'a CompressionSettings) -> Self {
        Self {
            settings,
            glossary_path: None,
            exclude_raw_names: None,
            keep_all: false,
            translated_text: None,
            genders: None,
            ocr_source: false,
            aliases: None,
            logs_dir: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Compressed {
    pub text: String,
    /// Entries left out because their translation is already in the translated text.
    pub excluded_applied: usize,
    /// Nothing matched at first and a looser rule was used.
    pub relaxed: bool,
}

// ─── Reviewed overrides ─────────────────────────────────────────────────────────────────────────

/// `allowlist_path_for`: `<stem>_match_allowlist.json` beside the glossary.
pub fn allowlist_path(glossary_path: &Path) -> PathBuf {
    let stem = glossary_path.file_stem().unwrap_or_default().to_string_lossy();
    glossary_path.with_file_name(format!("{stem}_match_allowlist.json"))
}

#[derive(Default)]
struct Allowlist {
    keep: HashSet<String>,
    drop: HashSet<String>,
}

fn override_key(term: &str) -> String {
    py_text::casefold(py_text::strip(term))
}

/// `_load_match_allowlist`: the names this glossary always / never sends.
fn load_allowlist(glossary_path: Option<&Path>) -> Allowlist {
    let data = glossary_path
        .map(allowlist_path)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
    let names = |key: &str| -> HashSet<String> {
        data.as_ref()
            .and_then(|d| d.get(key))
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str())
            .map(override_key)
            .filter(|k| !k.is_empty())
            .collect()
    };
    Allowlist { keep: names("always_keep"), drop: names("always_drop") }
}

// ─── The decision for one entry ─────────────────────────────────────────────────────────────────

fn is_unified(path: Option<&Path>) -> bool {
    path.and_then(Path::file_stem)
        .is_some_and(|s| s.to_string_lossy().eq_ignore_ascii_case(crate::unified_glossary::UNIFIED_BASENAME))
}

/// `_MatchContext`: one compression's matcher and counters.
struct Context<'a> {
    source: &'a str,
    opts: CompressOptions<'a>,
    matcher: ScopedMatcher<'a>,
    allowlist: Allowlist,
    /// The unified glossary: the whole term, never a part of it.
    whole_term_only: bool,
    drop_gender_entries: bool,
    excluded_applied: Cell<usize>,
    shadow: RefCell<Vec<serde_json::Value>>,
}

impl<'a> Context<'a> {
    fn new(source: &'a str, prepared: &'a Prepared, opts: CompressOptions<'a>) -> Self {
        let unified = is_unified(opts.glossary_path);
        let mut cfg = MatchConfig { hangul_spaced: !opts.ocr_source, ..MatchConfig::default() };
        let mut scope = opts.settings.scope.clone();
        if unified {
            // Homonym traps once the terms come from other novels: no name parts, no single
            // characters, no verb endings (고려하면 is not Goryeo).
            scope = StrictScope::None;
            cfg.min_tier = cfg.min_tier.max(TIER_HONORIFIC);
            cfg.allow_weak_token = false;
            cfg.derived_forms = false;
        }
        let index = (scope != StrictScope::None).then(NameIndex::default);
        let legacy = opts.settings.engine == MatchEngine::Legacy;
        Self {
            source,
            matcher: ScopedMatcher { prepared, cfg, scope, index },
            allowlist: if legacy { Allowlist::default() } else { load_allowlist(opts.glossary_path) },
            whole_term_only: unified,
            drop_gender_entries: unified && opts.settings.unified_exclude_gender,
            excluded_applied: Cell::new(0),
            shadow: RefCell::default(),
            opts,
        }
    }

    fn note_name(&mut self, raw_name: &str) {
        if let Some(index) = self.matcher.index.as_mut() {
            index.add(raw_name);
        }
    }

    /// `decide`: does this term count as present in the text?
    fn decide(&self, term: &str, is_name: bool, translated: &str, entry_type: &str) -> bool {
        if self.opts.keep_all {
            return true;
        }
        // A one-character entry from another novel (그, 신) is a common word here.
        if self.whole_term_only && py_text::strip(term).chars().count() < UNIFIED_MIN_TERM_LENGTH {
            return false;
        }
        let plain_match = || {
            if self.whole_term_only {
                self.source.contains(py_text::strip(term))
            } else {
                legacy_text_contains_term(self.source, term, is_name)
            }
        };
        let engine = self.opts.settings.engine;
        if engine == MatchEngine::Legacy {
            return plain_match();
        }
        // A part of a name counts for the raw name only: the translated column has no translation
        // to test the part against.
        let result = self.matcher.matches(term, is_name, entry_type, (term != translated).then_some(translated));
        let mut verdict = result.matched || self.alias_matches(term, is_name);
        let mut overridden = "";
        let key = override_key(term);
        if self.allowlist.keep.contains(&key) {
            (verdict, overridden) = (true, "override_keep");
        } else if self.allowlist.drop.contains(&key) {
            (verdict, overridden) = (false, "override_drop");
        }
        if engine == MatchEngine::New {
            return verdict;
        }
        let legacy = plain_match();
        if legacy != verdict {
            self.record_difference(term, is_name, translated, entry_type, legacy, verdict, &result, overridden);
        }
        legacy
    }

    /// A user-typed alias is a whole alternative name of its entry.
    fn alias_matches(&self, raw_name: &str, is_name: bool) -> bool {
        let Some(aliases) = self.opts.aliases.and_then(|a| a.get(raw_name)) else {
            return false;
        };
        let cfg = MatchConfig { min_tier: TIER_HONORIFIC, allow_weak_token: false, ..self.matcher.cfg.clone() };
        aliases.iter().any(|a| match_term(self.matcher.prepared, a, is_name, &cfg).matched)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_difference(
        &self,
        term: &str,
        is_name: bool,
        translated: &str,
        entry_type: &str,
        legacy: bool,
        new: bool,
        result: &MatchResult,
        overridden: &str,
    ) {
        let or = |v: &str| if overridden.is_empty() { v.to_string() } else { overridden.to_string() };
        self.shadow.borrow_mut().push(serde_json::json!({
            "ts": chrono::Utc::now().timestamp(),
            "chapter": {
                "num": self.opts.genders.and_then(|g| g.chapter_num),
                "file": self.opts.genders.map(|g| g.chapter_file.clone()).unwrap_or_default(),
            },
            "glossary_path": self.opts.glossary_path.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            "entry_type": entry_type,
            "raw_name": term,
            "translated_name": translated,
            "is_character": is_name,
            "legacy": legacy,
            "new": new,
            "new_tier": result.tier,
            "new_rule": or(result.rule),
            "new_reject_reason": or(result.reject_reason),
            "context": context_around(self.source, term),
        }));
    }

    fn write_shadow_log(&self) {
        let rows = self.shadow.take();
        if rows.is_empty() {
            return;
        }
        let path = crate::glossary_rules::shadow_log_file(self.opts.logs_dir);
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            use std::io::Write;
            for row in rows {
                let _ = writeln!(f, "{row}");
            }
        }
    }

    /// `_entry_matches_source`.
    fn entry_matches(&self, raw_name: &str, translated: &str, is_name: bool, entry_type: &str) -> bool {
        let raw_name = py_text::strip(raw_name);
        let translated = py_text::strip(translated);
        if self.drop_gender_entries && is_name {
            return false;
        }
        if self.opts.exclude_raw_names.is_some_and(|x| !x.is_empty() && x.contains(&py_text::nfc_casefold(raw_name))) {
            return false;
        }
        let other = !translated.is_empty() && translated != raw_name;
        let matched = (!raw_name.is_empty() && self.decide(raw_name, is_name, translated, entry_type))
            || (other
                && self.opts.settings.consider_translated
                && self.decide(translated, is_name, translated, entry_type));
        if matched && other && self.opts.translated_text.is_some_and(|t| t.contains(translated)) {
            self.excluded_applied.set(self.excluded_applied.get() + 1);
            return false;
        }
        matched
    }
}

/// Up to 40 characters either side of the term's first occurrence.
fn context_around(text: &str, term: &str) -> String {
    let Some(pos) = text.find(term) else {
        return String::new();
    };
    let before = text[..pos].char_indices().rev().take(40).last().map(|(i, _)| i).unwrap_or(pos);
    let after: String = text[pos..].chars().take(term.chars().count() + 40).collect();
    format!("{}{after}", &text[before..pos]).split_whitespace().collect::<Vec<_>>().join(" ")
}

// ─── Genders ────────────────────────────────────────────────────────────────────────────────────

/// `_NO_GENDER_HINT`.
fn no_gender_hint(gender: &str) -> bool {
    matches!(gender, "" | "unknown" | "n/a" | "na" | "none" | "-")
}

/// The genders each raw name has among the glossary's rows (`_remember_available_gender`).
#[derive(Default)]
struct AvailableGenders(HashMap<String, Vec<String>>);

impl AvailableGenders {
    fn remember(&mut self, raw_name: &str, gender: &str) {
        let key = override_key(raw_name);
        let gender = gender_tracking::normalize_gender(gender);
        if key.is_empty() || no_gender_hint(&gender) {
            return;
        }
        let list = self.0.entry(key).or_default();
        if !list.contains(&gender) {
            list.push(gender);
        }
    }

    fn of(&self, raw_name: &str) -> &[String] {
        self.0.get(&override_key(raw_name)).map(Vec::as_slice).unwrap_or(&[])
    }
}

struct Emitted {
    /// The plain gender the row is sent with.
    gender: String,
    /// "Exclude Gender Column": the row is sent without one.
    excluded: bool,
}

/// `_gender_variant_allowed` + `_emitted_gender`: None when this gender's row is not this chapter's.
fn emitted_gender(genders: Option<&GenderContext>, available: &AvailableGenders, raw: &str, stored: &str) -> Option<Emitted> {
    let Some(ctx) = genders else {
        return Some(Emitted { gender: gender_tracking::normalize_gender(stored), excluded: false });
    };
    let available = available.of(raw);
    ctx.variant_allowed(raw, stored, available)
        .then(|| Emitted { gender: ctx.emitted_gender(raw, stored, available), excluded: ctx.excluded(raw) })
}

/// `_tracker_by_type`: the tracker for a row of this type, None for a type without a gender, whose
/// rows are sent as they are.
fn tracker_for<'a>(ctx: &Context<'a>, entry_type: &str) -> Option<&'a GenderContext> {
    ctx.opts.genders.filter(|_| ctx.opts.settings.types.tracks_gender(entry_type))
}

fn is_binary(gender: &str) -> bool {
    BINARY_GENDERS.contains(&gender)
}

/// The first `[...]` that ends the entry or stands before its description's colon, with the white
/// space in front of it.
fn gender_bracket(line: &str) -> Option<(usize, usize)> {
    line.match_indices('[').find_map(|(at, _)| {
        let end = at + line[at..].find(']')? + 1;
        let after = line[end..].trim_start_matches(py_text::is_space);
        (after.is_empty() || after.starts_with(':'))
            .then(|| (line[..at].trim_end_matches(py_text::is_space).len(), end))
    })
}

/// Every `:` outside brackets and parentheses.
fn top_level_colons(line: &str) -> Vec<usize> {
    let (mut paren, mut bracket) = (0usize, 0usize);
    let mut colons = Vec::new();
    for (i, c) in line.char_indices() {
        match c {
            '(' if bracket == 0 => paren += 1,
            ')' if bracket == 0 && paren > 0 => paren -= 1,
            '[' if paren == 0 => bracket += 1,
            ']' if paren == 0 && bracket > 0 => bracket -= 1,
            ':' if paren == 0 && bracket == 0 => colons.push(i),
            _ => {}
        }
    }
    colons
}

/// `description_colon`: the `:` that starts the description of `raw = translated [gender]: description`
/// (or of the older `translated (raw): description`). A colon before ` = ` belongs to the raw name
/// (`랭크:D = Rank:D`); the translated name of such an entry may have one too, so its description starts
/// at a colon followed by a space.
fn description_colon(text: &str) -> Option<usize> {
    static LEGACY_HEAD: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\S\s+\(.*\)\s*(?:\[[^\]]*\])?\s*$").expect("valid pattern"));
    let colons = top_level_colons(text);
    let first = *colons.first()?;
    match text.find(" = ") {
        Some(equals) if equals > first && !LEGACY_HEAD.is_match(&text[..first]) => colons
            .into_iter()
            .find(|&at| at > equals && text[at + 1..].chars().next().map_or(true, py_text::is_space)),
        _ => Some(first),
    }
}

/// `_replace_token_gender`: replace, insert or remove a `* ` line's bracketed gender.
fn replace_token_gender(line: &str, emitted: &Emitted) -> String {
    let bracket = gender_bracket(line);
    if emitted.excluded {
        return match bracket {
            Some((start, end)) => format!("{}{}", &line[..start], &line[end..]),
            None => line.to_string(),
        };
    }
    if !is_binary(&emitted.gender) {
        return line.to_string();
    }
    let tag = gender_tracking::display_gender(&emitted.gender);
    if let Some((start, end)) = bracket {
        return format!("{} [{tag}]{}", &line[..start], &line[end..]);
    }
    let rstrip = |s: &str| s.trim_end_matches(py_text::is_space).to_string();
    match description_colon(line) {
        Some(at) => format!("{} [{tag}]{}", rstrip(&line[..at]), &line[at..]),
        None => format!("{} [{tag}]", rstrip(line)),
    }
}

// ─── Reading entry lines ────────────────────────────────────────────────────────────────────────

/// One `* ` line of a token-efficient glossary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenEntry {
    pub raw: String,
    pub translated: String,
    pub gender: String,
    pub description: String,
}

/// Drop trailing `(field: value)` groups (the custom columns).
fn strip_custom_tails(text: &str) -> &str {
    let mut text = text.trim_end_matches(py_text::is_space);
    loop {
        let Some(inner) = text.strip_suffix(')') else {
            return text;
        };
        let Some(open) = inner.rfind(['(', ')']) else {
            return text;
        };
        let before = inner[..open].trim_end_matches(py_text::is_space);
        if !inner[open..].starts_with('(') || before.len() == open || !inner[open..].contains(':') {
            return text;
        }
        text = before;
    }
}

/// A `* ` line's names, and its description (see `description_colon`).
pub(crate) fn split_token_entry(line: &str) -> (&str, &str) {
    let body = py_text::strip(py_text::strip(line).get(2..).unwrap_or(""));
    match description_colon(body) {
        Some(at) => (body[..at].trim_end_matches(py_text::is_space), py_text::strip(&body[at + 1..])),
        None => (body, ""),
    }
}

/// Take the `[gender]` off the end of an entry's head.
pub(crate) fn split_gender(head: &str) -> (&str, &str) {
    let head = head.trim_end_matches(py_text::is_space);
    if let Some(inner) = head.strip_suffix(']') {
        // the first `[` with no `]` before the end
        let from = inner.rfind(']').map(|i| i + 1).unwrap_or(0);
        if let Some(open) = inner[from..].find('[').map(|i| from + i) {
            return (inner[..open].trim_end_matches(py_text::is_space), py_text::strip(&inner[open + 1..]));
        }
    }
    (head, "")
}

/// The raw and translated names of `raw = translated`, or of the older `translated (raw)`; empty
/// when it is neither.
pub(crate) fn split_names(head: &str) -> (&str, &str) {
    let first = head.chars().next().map(char::len_utf8).unwrap_or(0);
    if let Some(eq) = head[first..].find('=').map(|i| i + first).filter(|eq| head.len() > eq + 1) {
        return (py_text::strip(&head[..eq]), py_text::strip(&head[eq + 1..]));
    }
    if let Some(inner) = head.trim_end_matches(py_text::is_space).strip_suffix(')') {
        let open = inner.match_indices('(').filter(|(at, _)| inner[..*at].ends_with(py_text::is_space)).last();
        if let Some((at, _)) = open {
            return (py_text::strip(&inner[at + 1..]), py_text::strip(&inner[..at]));
        }
    }
    ("", "")
}

/// `_token_entry_identity`: the fields of `* raw = translated [gender]: description`, or of the
/// older `* translated (raw) [gender]: description`. Both names are empty when it is neither.
pub fn parse_token_entry(line: &str) -> TokenEntry {
    let (head, description) = split_token_entry(line);
    let (head, gender) = split_gender(strip_custom_tails(head));
    let (raw, translated) = split_names(strip_custom_tails(head));
    TokenEntry {
        raw: raw.to_string(),
        translated: translated.to_string(),
        gender: gender.to_string(),
        description: description.to_string(),
    }
}
fn is_columns_line(stripped: &str) -> bool {
    stripped.to_lowercase().starts_with("glossary columns:")
}

fn is_header_line(stripped: &str) -> bool {
    is_columns_line(stripped) || stripped.to_lowercase().starts_with("glossary:")
}

fn is_csv_header(line: &str) -> bool {
    let low = py_text::strip(line).to_lowercase();
    low.starts_with("type,raw_name") || low.starts_with("type\u{1F}raw_name")
}

fn separator(text: &str) -> char {
    if text.contains(SEP) {
        SEP
    } else {
        ','
    }
}

fn section_has_gender(header: &str, types: &[String]) -> bool {
    let upper = header.to_uppercase();
    types.iter().any(|t| upper.contains(&t.to_uppercase()))
}

/// The names of the enabled entry types with gender (`_get_gender_types`).
fn gender_types(types: &EntryTypes) -> Vec<String> {
    types.types.iter().filter(|(_, (enabled, gender))| *enabled && *gender).map(|(name, _)| name.clone()).collect()
}

/// `is_gender_entry_type`: a CSV row that is matched as a personal name.
fn is_gender_row(entry_type: &str, gender: &str, types: &[String]) -> bool {
    if !py_text::strip(gender).is_empty() {
        return true;
    }
    let t = py_text::strip(entry_type).to_lowercase();
    matches!(t.as_str(), "character" | "characters" | "title" | "titles" | "nickname" | "nicknames")
        || (!t.is_empty() && types.iter().any(|x| x.to_lowercase() == t))
}

// ─── The formats ────────────────────────────────────────────────────────────────────────────────

fn compress_token_efficient(ctx: &Context, lines: &[&str], available: &AvailableGenders, types: &[String]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut pending_section: Option<&str> = None;
    let mut section_name = String::new();
    let mut section_gender = false;
    for line in lines {
        let stripped = py_text::strip(line);
        if is_header_line(stripped) || stripped.is_empty() {
            out.push(line.to_string());
        } else if stripped.starts_with("===") {
            pending_section = Some(line);
            section_name = py_text::strip(stripped.trim_matches(['=', ' '])).to_lowercase();
            section_gender = section_has_gender(stripped, types);
        } else if stripped.starts_with("* ") {
            let e = parse_token_entry(stripped);
            let is_name = section_gender || !e.gender.is_empty();
            if !ctx.entry_matches(&e.raw, &e.translated, is_name, &section_name) {
                continue;
            }
            let Some(emitted) = emitted_gender(tracker_for(ctx, &section_name), available, &e.raw, &e.gender) else {
                continue;
            };
            if let Some(section) = pending_section.take() {
                out.push(section.to_string());
            }
            out.push(if is_name { replace_token_gender(line, &emitted) } else { line.to_string() });
        }
    }
    out.join("\n")
}

/// Where a legacy CSV keeps the fields the matcher reads. The cells are split at every separator, as
/// PySide6 does.
struct CsvLayout {
    header: Option<String>,
    sep: char,
    raw: usize,
    translated: usize,
    gender: usize,
    /// The first cell is the entry's type (false: a header without a type column).
    typed: bool,
}

impl CsvLayout {
    fn of(lines: &[&str]) -> Self {
        let first = lines.first().copied().unwrap_or("");
        let low = py_text::strip(first).to_lowercase();
        let has_header = is_csv_header(first) || low.starts_with("type,") || low.contains("raw_name");
        let columns: Vec<String> = if has_header {
            first.split(separator(first)).map(|c| py_text::strip(c).to_lowercase()).collect()
        } else {
            Vec::new()
        };
        let index = |name: &str, default: usize| columns.iter().position(|c| c == name).unwrap_or(default);
        Self {
            sep: separator(&lines.iter().take(5).copied().collect::<Vec<_>>().join("\n")),
            raw: index("raw_name", 1),
            translated: index("translated_name", 2),
            gender: index("gender", 3),
            typed: columns.is_empty() || columns.iter().any(|c| c == "type"),
            header: has_header.then(|| first.to_string()),
        }
    }

    fn cells<'l>(&self, line: &'l str) -> Option<Vec<&'l str>> {
        let cells: Vec<&str> = line.split(self.sep).map(py_text::strip).collect();
        (cells.len() >= 3).then_some(cells)
    }

    /// The row's entry type, "" when the file has no type column.
    fn kind<'l>(&self, cells: &[&'l str]) -> &'l str {
        if self.typed { cells[0] } else { "" }
    }
}

fn compress_legacy_csv(ctx: &Context, layout: &CsvLayout, rows: &[&str], available: &AvailableGenders, types: &[String]) -> String {
    let mut out: Vec<String> = layout.header.iter().cloned().collect();
    for line in rows {
        let Some(cells) = layout.cells(line) else {
            continue;
        };
        let raw = cells.get(layout.raw).copied().unwrap_or(cells[1]);
        let translated = cells.get(layout.translated).copied().unwrap_or(cells[2]);
        let gender = cells.get(layout.gender).copied().unwrap_or("");
        let entry_type = cells[0].to_lowercase();
        let is_name = is_gender_row(&entry_type, gender, types);
        if !ctx.entry_matches(raw, translated, is_name, &entry_type) {
            continue;
        }
        let Some(emitted) = emitted_gender(tracker_for(ctx, layout.kind(&cells)), available, raw, gender) else {
            continue;
        };
        if is_name
            && layout.gender < cells.len()
            && ((is_binary(&emitted.gender) && !emitted.excluded) || (!gender.is_empty() && emitted.excluded))
        {
            let shown = if emitted.excluded { String::new() } else { gender_tracking::display_gender(&emitted.gender) };
            let mut cells = cells;
            cells[layout.gender] = &shown;
            out.push(cells.join(&layout.sep.to_string()));
        } else {
            out.push(line.to_string());
        }
    }
    out.join("\n")
}

/// `_data_lines`: the entry lines of a compressed glossary.
fn data_lines(text: &str) -> usize {
    text.split('\n')
        .filter(|l| {
            let s = py_text::strip(l);
            !s.is_empty() && !is_csv_header(l) && !s.starts_with("===") && !is_columns_line(s)
        })
        .count()
}

/// `_run_with_zero_match_relaxation`: when nothing matches, count a part of a multi-word entry again,
/// then step the evidence down. Not for the unified glossary, where nothing is a normal result.
fn run_with_relaxation(ctx: &mut Context, run: impl Fn(&Context) -> String) -> Compressed {
    let attempt = |ctx: &Context| {
        ctx.excluded_applied.set(0);
        let text = run(ctx);
        // An applied entry did match, so it counts against "nothing matched".
        let matched = data_lines(&text) + ctx.excluded_applied.get();
        (Compressed { text, excluded_applied: ctx.excluded_applied.get(), relaxed: false }, matched)
    };
    let (result, matched) = attempt(ctx);
    if matched > 0 || ctx.opts.settings.engine != MatchEngine::New || ctx.whole_term_only {
        return result;
    }
    if ctx.matcher.scope != StrictScope::None {
        ctx.matcher.scope = StrictScope::None;
        let (relaxed, matched) = attempt(ctx);
        if matched > 0 {
            return Compressed { relaxed: true, ..relaxed };
        }
    }
    while ctx.matcher.cfg.min_tier > TIER_WEAK {
        ctx.matcher.cfg.min_tier -= 1;
        let (relaxed, matched) = attempt(ctx);
        if matched > 0 {
            return Compressed { relaxed: true, ..relaxed };
        }
    }
    result
}

fn compress_csv(ctx: &mut Context, text: &str) -> Compressed {
    let lines: Vec<&str> = py_text::strip(text).split('\n').collect();
    let types = gender_types(&ctx.opts.settings.types);
    let mut available = AvailableGenders::default();
    let mut result = if lines.iter().any(|l| py_text::strip(l).starts_with("===")) {
        let mut section_gender = false;
        let mut section_tracked = true;
        for line in &lines {
            let stripped = py_text::strip(line);
            if stripped.starts_with("===") {
                section_gender = section_has_gender(stripped, &types);
                section_tracked = ctx.opts.settings.types.tracks_gender(stripped.trim_matches(['=', ' ']));
            } else if stripped.starts_with("* ") {
                let e = parse_token_entry(stripped);
                ctx.note_name(&e.raw);
                if section_tracked && (section_gender || !e.gender.is_empty()) {
                    available.remember(&e.raw, &e.gender);
                }
            }
        }
        run_with_relaxation(ctx, |ctx| compress_token_efficient(ctx, &lines, &available, &types))
    } else {
        let layout = CsvLayout::of(&lines);
        let rows = &lines[usize::from(layout.header.is_some())..];
        for cells in rows.iter().filter_map(|l| layout.cells(l)) {
            let raw = cells.get(layout.raw).copied().unwrap_or("");
            let gender = cells.get(layout.gender).copied().unwrap_or("");
            ctx.note_name(raw);
            if ctx.opts.settings.types.tracks_gender(layout.kind(&cells)) && is_gender_row(cells[0], gender, &types) {
                available.remember(raw, gender);
            }
        }
        run_with_relaxation(ctx, |ctx| compress_legacy_csv(ctx, &layout, rows, &available, &types))
    };
    let had_entries = lines.iter().any(|l| {
        let s = py_text::strip(l);
        !s.is_empty() && !is_csv_header(l) && !s.starts_with("===") && !s.to_lowercase().starts_with("glossary")
    });
    if had_entries && data_lines(&result.text) == 0 {
        // Nothing matches: no glossary at all rather than a bare header.
        result.text.clear();
    }
    result
}

// ─── Any other text ─────────────────────────────────────────────────────────────────────────────

fn regex(cell: &'static std::sync::OnceLock<regex::Regex>, pattern: &str) -> &'static regex::Regex {
    cell.get_or_init(|| regex::Regex::new(pattern).expect("valid pattern"))
}

fn is_section_header(stripped: &str) -> bool {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    regex(&RE, r"^\s*(?:#{1,6}\s|===\s.*===\s*$|---\s.*---\s*$)").is_match(stripped)
}

fn is_entry_line(stripped: &str) -> bool {
    static BULLET: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static PAREN: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    regex(&BULLET, r"^\s*(?:[*\-•]|\d+[.)])\s").is_match(stripped)
        || stripped.starts_with('|')
        || ["\u{1F}", "\t", " = ", " - ", " – ", " — ", " → ", " ⇒ ", " : "].iter().any(|d| stripped.contains(d))
        || stripped.split(',').filter(|p| !py_text::strip(p).is_empty()).count() >= 3 && stripped.contains(',')
        || regex(&PAREN, r"\S\s*\([^)]+\)").is_match(stripped)
}

/// `_entry_head_segment`: the first line up to its description, which is where the term is.
fn entry_head(text: &str) -> &str {
    let line = text.split('\n').next().unwrap_or("");
    let (mut paren, mut bracket) = (0usize, 0usize);
    for (i, c) in line.char_indices() {
        match c {
            '(' if bracket == 0 => paren += 1,
            ')' if bracket == 0 && paren > 0 => paren -= 1,
            '[' if paren == 0 => bracket += 1,
            ']' if paren == 0 && bracket > 0 => bracket -= 1,
            ':' | '\t' | SEP if paren == 0 && bracket == 0 => return &line[..i],
            _ => {}
        }
    }
    line
}

/// `_extract_candidates`: the pieces of an entry that may be its raw name.
fn candidates(text: &str) -> Vec<String> {
    static SPLIT: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static DASH: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static NUMBER: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    const SKIP: &[&str] = &[
        "type", "raw_name", "translated_name", "gender", "description", "raw", "translation", "notes", "name",
        "comment", "context",
    ];
    regex(&SPLIT, r"[,|()\[\]{}:\t;\x1F/]|(?:\s[-–—→⇒=]\s)")
        .split(text)
        .filter_map(|t| {
            let t = py_text::strip(t).trim_matches(['"', '\'', '´', '`', '*', '•']);
            let t = regex(&DASH, r"^[-–—]\s*").replace(t, "");
            let t = regex(&NUMBER, r"^\d+[.)\]]\s*").replace(py_text::strip(&t), "").into_owned();
            let t = py_text::strip(&t);
            (t.chars().nth(1).is_some() && !t.chars().all(py_text::is_digit) && !SKIP.contains(&t.to_lowercase().as_str()))
                .then(|| t.to_string())
        })
        .collect()
}

#[derive(PartialEq, Clone, Copy)]
enum LineKind {
    Meta,
    Blank,
    Header,
    Entry,
    Continuation,
}

/// `_compress_fallback_text`: a hand-written glossary in no known format, kept entry by entry (an
/// entry line with the lines that continue it) when one of its possible names is in the text.
fn compress_free_text(ctx: &Context, text: &str) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    let kinds: Vec<LineKind> = lines
        .iter()
        .map(|line| {
            let s = py_text::strip(line);
            if s.is_empty() {
                LineKind::Blank
            } else if is_header_line(s) {
                LineKind::Meta
            } else if is_section_header(s) {
                LineKind::Header
            } else if is_entry_line(s) {
                LineKind::Entry
            } else {
                LineKind::Continuation
            }
        })
        .collect();
    let types = gender_types(&ctx.opts.settings.types);
    let mut keep = vec![false; lines.len()];
    let mut header: Option<usize> = None;
    let mut section_gender = false;
    let mut i = 0;
    while i < lines.len() {
        match kinds[i] {
            LineKind::Meta | LineKind::Blank => keep[i] = true,
            LineKind::Header => {
                header = Some(i);
                section_gender = section_has_gender(py_text::strip(lines[i]), &types);
            }
            LineKind::Entry | LineKind::Continuation => {
                let start = i;
                while i + 1 < lines.len() && kinds[i + 1] == LineKind::Continuation {
                    i += 1;
                }
                let entry = lines[start..=i].join("\n");
                let mut names = candidates(entry_head(&entry));
                if names.is_empty() {
                    names = candidates(&entry);
                }
                if names.iter().take(FALLBACK_MAX_CANDIDATES).any(|c| ctx.decide(c, section_gender, "", "fallback")) {
                    keep[start..=i].fill(true);
                    if let Some(h) = header {
                        keep[h] = true;
                    }
                }
            }
        }
        i += 1;
    }
    let mut out: Vec<&str> = lines.iter().zip(&keep).filter(|(_, k)| **k).map(|(l, _)| *l).collect();
    while out.last().is_some_and(|l| py_text::strip(l).is_empty()) {
        out.pop();
    }
    out.join("\n")
}

// ─── One glossary ───────────────────────────────────────────────────────────────────────────────

/// `compress_glossary`: the glossary text with the entries this source text needs.
pub fn compress(glossary: &str, source_text: &str, opts: CompressOptions) -> Compressed {
    compress_prepared(glossary, source_text, &Prepared::new(source_text), opts)
}

/// [`compress`] with the source text prepared once for the glossaries of a request.
pub fn compress_prepared(glossary: &str, source_text: &str, prepared: &Prepared, opts: CompressOptions) -> Compressed {
    if glossary.is_empty() || source_text.is_empty() {
        return Compressed { text: glossary.to_string(), ..Default::default() };
    }
    let stripped = py_text::strip(glossary);
    let first: Vec<&str> = stripped.splitn(6, '\n').collect();
    let structured = first.iter().take(2).any(|l| is_csv_header(l) || is_columns_line(py_text::strip(l)))
        || stripped.chars().take(500).any(|c| c == SEP)
        || first.iter().any(|l| py_text::strip(l).starts_with("==="));
    let mut ctx = Context::new(source_text, prepared, opts);
    let mut result = if structured {
        compress_csv(&mut ctx, glossary)
    } else if opts.settings.free_text_scan {
        Compressed { text: compress_free_text(&ctx, glossary), ..Default::default() }
    } else {
        return Compressed { text: glossary.to_string(), ..Default::default() };
    };
    ctx.write_shadow_log();
    if !opts.keep_all {
        let piece = Piece { text: std::mem::take(&mut result.text), glossary_path: opts.glossary_path, aliases: opts.aliases };
        let mut texts = drop_covered_names(vec![piece], prepared, opts.settings);
        result.text = texts.pop().unwrap_or_default();
    }
    result
}

// ─── Names that only appear inside longer names ─────────────────────────────────────────────────

/// One compressed glossary of a request.
pub struct Piece<'a> {
    pub text: String,
    pub glossary_path: Option<&'a Path>,
    pub aliases: Option<&'a HashMap<String, Vec<String>>>,
}

/// The entries of one compressed glossary with their line numbers; none for free text, which has no
/// known raw-name column.
fn compressed_rows(text: &str) -> Vec<(usize, TokenEntry)> {
    if py_text::strip(text).is_empty() {
        return Vec::new();
    }
    let lines: Vec<&str> = text.split('\n').collect();
    let token = lines.iter().any(|l| {
        let s = py_text::strip(l);
        s.starts_with("===") || is_columns_line(s)
    });
    if token {
        return lines
            .iter()
            .enumerate()
            .filter(|(_, l)| py_text::strip(l).starts_with("* "))
            .map(|(i, l)| (i, parse_token_entry(l)))
            .collect();
    }
    let header: Vec<String> =
        lines[0].split(separator(lines[0])).map(|c| py_text::strip(c).to_lowercase()).collect();
    let has_header = header.iter().any(|c| c == "raw_name");
    if !has_header && !text.contains(SEP) {
        return Vec::new();
    }
    let index = |name: &str, default: usize| header.iter().position(|c| c == name).unwrap_or(default);
    let (raw, translated, gender) = (index("raw_name", 1), index("translated_name", 2), index("gender", 3));
    let sep = separator(&lines.iter().take(5).copied().collect::<Vec<_>>().join("\n"));
    let mut rows = Vec::new();
    for (i, line) in lines.iter().enumerate().skip(usize::from(has_header)) {
        let cells: Vec<&str> = line.split(sep).map(py_text::strip).collect();
        if cells.len() < 3 {
            continue;
        }
        let cell = |at: usize| cells.get(at).copied().unwrap_or("").to_string();
        rows.push((
            i,
            TokenEntry { raw: cell(raw), translated: cell(translated), gender: cell(gender), ..Default::default() },
        ));
    }
    rows
}

/// The text without these lines, and without a section header that lost its last entry.
fn without_rows(text: &str, dropped: &HashSet<usize>) -> String {
    let kept: Vec<&str> =
        text.split('\n').enumerate().filter(|(i, _)| !dropped.contains(i)).map(|(_, l)| l).collect();
    let mut out = Vec::with_capacity(kept.len());
    for (i, line) in kept.iter().enumerate() {
        if py_text::strip(line).starts_with("===") {
            let next = kept[i + 1..].iter().map(|l| py_text::strip(l)).find(|l| !l.is_empty());
            if !next.is_some_and(|l| l.starts_with("* ")) {
                continue;
            }
        }
        out.push(*line);
    }
    out.join("\n")
}

/// Every place in the normalized text where the whole name stands, in the matcher's own whole-term
/// forms; a part of a name is not an appearance of it.
fn name_spans(name: &str, prepared: &Prepared, offsets: &OnceCell<Vec<usize>>, spans: &mut HashSet<(usize, usize)>) {
    let norm = &prepared.norm.text;
    let despaced = &prepared.despaced.text;
    for (variant, tier) in term_variants(name) {
        if !(TIER_HONORIFIC..=TIER_NORM).contains(&tier) {
            continue;
        }
        let plain = term_script(&variant).is_cjk();
        let step = variant.chars().next().map(char::len_utf8).unwrap_or(1);
        let find = |text: &str, from: usize| {
            if plain {
                text[from..].find(&variant).map(|i| i + from)
            } else {
                find_with_boundaries(text, &variant, from)
            }
        };
        let mut from = 0;
        while let Some(at) = find(norm, from) {
            spans.insert((at, at + variant.len()));
            from = at + step;
        }
        if tier == TIER_DESPACED {
            // where each byte of the text without spaces is in the normalized text
            let offsets = offsets.get_or_init(|| {
                norm.char_indices()
                    .filter(|(_, c)| !is_despaced_char(*c))
                    .flat_map(|(i, c)| i..i + c.len_utf8())
                    .collect()
            });
            let mut from = 0;
            while let Some(at) = find(despaced, from) {
                spans.insert((offsets[at], offsets[at + variant.len() - 1] + 1));
                from = at + step;
            }
        }
    }
}

/// Which spans lie inside a strictly longer span of a set of rows.
struct Cover {
    longest: BTreeMap<usize, usize>,
    starts: Vec<usize>,
    reach: Vec<usize>,
}

impl Cover {
    fn new<'s>(rows: impl Iterator<Item = &'s HashSet<(usize, usize)>>) -> Self {
        let mut longest: BTreeMap<usize, usize> = BTreeMap::new();
        for &(start, end) in rows.flatten() {
            let e = longest.entry(start).or_insert(0);
            *e = (*e).max(end);
        }
        let starts: Vec<usize> = longest.keys().copied().collect();
        let mut best = 0;
        let reach = longest
            .values()
            .map(|end| {
                best = best.max(*end);
                best
            })
            .collect();
        Self { longest, starts, reach }
    }

    fn covers(&self, (start, end): (usize, usize)) -> bool {
        let before = self.starts.partition_point(|s| *s < start);
        (before > 0 && self.reach[before - 1] >= end) || self.longest.get(&start).is_some_and(|e| *e > end)
    }
}

/// `drop_covered_names`: leave out a short name that this text only has as a piece of longer names
/// being sent, whichever glossary of the request they come from: 利奥 = Leo when every 利奥 lies
/// inside 埃利奥特 = Elliot. A row whose gender would be lost stays, and so does one on the
/// glossary's always-keep list. Part of Precise Term Matching.
pub fn drop_covered_names(pieces: Vec<Piece>, prepared: &Prepared, settings: &CompressionSettings) -> Vec<String> {
    let mut texts: Vec<String> = Vec::with_capacity(pieces.len());
    if settings.engine != MatchEngine::New {
        return pieces.into_iter().map(|p| p.text).collect();
    }
    struct Row {
        piece: usize,
        line: usize,
        gendered: bool,
        pinned: bool,
        spans: HashSet<(usize, usize)>,
    }
    let offsets = OnceCell::new();
    let mut rows: Vec<Row> = Vec::new();
    for (n, piece) in pieces.into_iter().enumerate() {
        let always_keep = load_allowlist(piece.glossary_path).keep;
        for (line, e) in compressed_rows(&piece.text) {
            let mut spans = HashSet::new();
            name_spans(&e.raw, prepared, &offsets, &mut spans);
            if settings.consider_translated && !e.translated.is_empty() && e.translated != e.raw {
                name_spans(&e.translated, prepared, &offsets, &mut spans);
            }
            for alias in piece.aliases.and_then(|a| a.get(&e.raw)).into_iter().flatten() {
                name_spans(alias, prepared, &offsets, &mut spans);
            }
            rows.push(Row {
                piece: n,
                line,
                gendered: !no_gender_hint(&gender_tracking::normalize_gender(&e.gender)),
                pinned: always_keep.contains(&override_key(&e.raw)),
                spans,
            });
        }
        texts.push(piece.text);
    }
    if rows.len() < 2 {
        return texts;
    }
    let any = Cover::new(rows.iter().map(|r| &r.spans));
    let with_gender = Cover::new(rows.iter().filter(|r| r.gendered).map(|r| &r.spans));
    let mut dropped: HashMap<usize, HashSet<usize>> = HashMap::new();
    for row in &rows {
        if row.pinned || row.spans.is_empty() || !row.spans.iter().all(|s| any.covers(*s)) {
            continue;
        }
        if row.gendered && !row.spans.iter().any(|s| with_gender.covers(*s)) {
            continue;
        }
        dropped.entry(row.piece).or_default().insert(row.line);
    }
    for (piece, lines) in dropped {
        texts[piece] = without_rows(&texts[piece], &lines);
    }
    texts
}

// ─── One block per request ──────────────────────────────────────────────────────────────────────

/// `_glossary_header_base`: a `Glossary Columns:` header without the extra columns, for comparing.
fn header_base(header: &str, extra: &[String]) -> (String, Vec<String>) {
    let (label, columns) = header.split_once(':').unwrap_or((header, ""));
    let kept = columns
        .split(',')
        .map(|c| py_text::strip(c).to_string())
        .filter(|c| !c.is_empty() && !extra.contains(&py_text::casefold(c)))
        .collect();
    (py_text::casefold(py_text::strip(label)), kept)
}

/// `merge_glossary_texts`: the glossaries of one request as one block: one header, each section once
/// in first-seen order. Texts that are not the token-efficient format are joined as they are.
/// `extra_header_columns` names columns only some glossaries have (the Relations Tracker's).
pub fn merge_glossary_texts(texts: &[String], extra_header_columns: &[&str]) -> String {
    let extra: Vec<String> = extra_header_columns
        .iter()
        .map(|c| py_text::casefold(py_text::strip(c)))
        .filter(|c| !c.is_empty())
        .collect();
    let texts: Vec<&str> = texts.iter().map(String::as_str).filter(|t| !py_text::strip(t).is_empty()).collect();
    let mut header: Option<&str> = None;
    // key, header line, entries
    let mut sections: Vec<(String, Option<&str>, Vec<&str>)> = Vec::new();
    for text in &texts {
        let mut current: Option<String> = None;
        for line in py_text::splitlines(text) {
            let stripped = py_text::strip(line);
            if stripped.is_empty() {
                continue;
            }
            if is_header_line(stripped) {
                match header {
                    None => header = Some(stripped),
                    Some(h) if h != stripped => {
                        if extra.is_empty() || header_base(stripped, &extra) != header_base(h, &extra) {
                            return join_glossary_texts(&texts); // different columns: keep them apart
                        }
                        if stripped.split(',').count() > h.split(',').count() {
                            header = Some(stripped);
                        }
                    }
                    Some(_) => {}
                }
            } else if stripped.starts_with("===") {
                let key = py_text::strip(stripped.trim_matches(['=', ' '])).to_uppercase();
                if !sections.iter().any(|(k, _, _)| *k == key) {
                    sections.push((key.clone(), Some(stripped), Vec::new()));
                }
                current = Some(key);
            } else if stripped.starts_with("* ") {
                let key = current.get_or_insert_with(String::new);
                if !sections.iter().any(|(k, _, _)| k == key) {
                    sections.insert(0, (key.clone(), None, Vec::new()));
                }
                if let Some((_, _, entries)) = sections.iter_mut().find(|(k, _, _)| k == key) {
                    entries.push(line.trim_end_matches(py_text::is_space));
                }
            } else {
                return join_glossary_texts(&texts);
            }
        }
    }
    let blocks: Vec<String> = sections
        .into_iter()
        .filter(|(_, _, entries)| !entries.is_empty())
        .map(|(_, title, entries)| title.into_iter().chain(entries).collect::<Vec<_>>().join("\n"))
        .collect();
    if blocks.is_empty() {
        return String::new();
    }
    header.map(str::to_string).into_iter().chain(blocks).collect::<Vec<_>>().join("\n\n")
}

fn join_glossary_texts(texts: &[&str]) -> String {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let joined = texts.iter().map(|t| t.trim_matches('\n')).collect::<Vec<_>>().join("\n\n");
    regex(&RE, r"\n[ \t]*\n(?:[ \t]*\n)+").replace_all(&joined, "\n\n").into_owned()
}

/// How many entries a glossary text has, for the log.
pub fn count_entries(text: &str) -> usize {
    let rows = compressed_rows(text).len();
    if rows > 0 {
        rows
    } else {
        text.split('\n').filter(|l| !py_text::strip(l).is_empty() && !is_header_line(py_text::strip(l))).count()
    }
}