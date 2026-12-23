//! Reading the Relations & Gender Tracker at a chapter: PySide6's `relations_tracking.py`, the part
//! that shows. The relations column of a translation request, the diagram, a character's history and
//! descriptions, the genders of the book's gender tracker, and what the diagram hides.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde_json::{json, Map, Value};

use crate::gender_tracking as gender;
use crate::py_text;
use crate::relations_tracking::{
    at_same_chapter, chapter_signature, chapter_slot, display_num, entries_of, estimate_index, is_noise, is_same_character,
    list, load_tracker, records, relation, relations_of, same_character_pairs, target_translated, tracker_key,
    tracker_path_for_glossary, EditChapter, FileEdit, GlossaryName, VIEW_KEY,
};
use crate::tracker_files::{basename, file_number, first_chapter_of, num, one_line, ordered, text, truthy, ChapterKey};

/// "Relations shown to the AI": previous, full or current.
pub const HISTORY_MODES: [&str; 3] = ["previous", "full", "current"];
pub const DEFAULT_HISTORY_MODE: &str = "previous";

/// An unknown mode is the default one.
pub fn history_mode(value: &str) -> &'static str {
    let value = value.trim().to_lowercase();
    HISTORY_MODES.iter().find(|m| **m == value).copied().unwrap_or(DEFAULT_HISTORY_MODE)
}

// ─── The chapter a request sees ─────────────────────────────────────────────────────────────────

/// The chapter of a request. The numbers are the translation's; the tracker's own record of the file
/// decides first, as the two may count differently.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestChapter {
    pub num: Option<f64>,
    /// The last chapter of a merged request.
    pub num_end: Option<f64>,
    pub file: String,
    /// The book title and metadata belong to no chapter: no relations, and each name's usual gender.
    pub whole_book: bool,
}

/// `chapter_cutoff`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cutoff {
    /// The last chapter that is seen, in the tracker's numbers, and the request's first one.
    chapter_num: Option<f64>,
    start: Option<f64>,
    chapter_file: String,
    /// Instead of a number: up to and including this place in the tracker's list of chapters.
    position: Option<usize>,
    /// The chapter the log names.
    label: Option<Value>,
}

/// Which records a reader sees.
#[derive(Debug, Clone, PartialEq)]
pub enum Visible {
    Everything,
    Nothing,
    UpTo(f64),
    Chapters(HashSet<(String, String)>),
}

impl Visible {
    pub fn sees(&self, record: &Value) -> bool {
        match self {
            Self::Everything => true,
            Self::Nothing => false,
            Self::UpTo(last) => num(record.get("chapter_num")).is_some_and(|n| n <= *last),
            Self::Chapters(chapters) => chapters.contains(&chapter_signature(record)),
        }
    }

    /// Up to a chapter number; None shows everything.
    pub fn up_to(chapter: Option<f64>) -> Self {
        chapter.map_or(Self::Everything, Self::UpTo)
    }

    fn of(tracker: &Value, cutoff: &Cutoff) -> Self {
        if let Some(last) = cutoff.chapter_num {
            return Self::UpTo(last);
        }
        match cutoff.position {
            Some(at) => Self::Chapters(chapter_list(tracker).into_iter().take(at + 1).map(|(_, s)| s).collect()),
            None => Self::Nothing,
        }
    }
}

fn occurrences(tracker: &Value) -> impl Iterator<Item = &Value> {
    entries_of(tracker)
        .into_iter()
        .flatten()
        .flat_map(|(_, item)| relations_of(item))
        .flat_map(|(_, rel)| list(rel.get("occurrences")))
        .filter(|o| o.is_object())
}

/// `_chapter_list`: every chapter a relation was seen in, in order.
fn chapter_list(tracker: &Value) -> Vec<(ChapterKey, (String, String))> {
    let mut chapters: HashMap<(String, String), ChapterKey> = HashMap::new();
    for (_, item) in ordered(tracker.get("entries")) {
        for o in ordered(item.get("relations")).into_iter().flat_map(|(_, r)| list(r.get("occurrences"))) {
            chapters.entry(chapter_signature(o)).or_insert_with(|| ChapterKey::of(o));
        }
    }
    let mut out: Vec<_> = chapters.into_iter().map(|(signature, key)| (key, signature)).collect();
    out.sort();
    out
}

/// None when the request belongs to no chapter.
pub fn chapter_cutoff(tracker: &Value, chapter: &RequestChapter) -> Option<Cutoff> {
    let file = basename(&chapter.file);
    let bound = chapter.num_end.or(chapter.num);
    if chapter.whole_book || (bound.is_none() && file.is_empty()) {
        return None;
    }
    let mut cutoff = Cutoff {
        chapter_num: bound,
        start: chapter.num,
        chapter_file: file.clone(),
        position: None,
        label: bound.map(display_num),
    };
    if file.is_empty() {
        return Some(cutoff);
    }
    let chapters = chapter_list(tracker);
    if let Some(at) = chapters.iter().rposition(|(key, _)| basename(&key.3) == file) {
        let number = num(Some(&json!(chapters[at].1 .0)));
        match (chapter.num_end, chapter.num, number) {
            (None, _, _) => {
                cutoff.label = cutoff.label.or(Some(number.map_or(json!(file), display_num)));
                (cutoff.chapter_num, cutoff.start, cutoff.position) = (None, None, Some(at));
            }
            (Some(end), Some(start), Some(number)) => {
                cutoff.chapter_num = Some(end + number - start);
                cutoff.start = Some(number);
            }
            _ => {}
        }
        return Some(cutoff);
    }
    if bound.is_none() {
        // placed by the number in its name
        let wanted = file_number(&file)?;
        let before = |(key, _): &(ChapterKey, (String, String))| file_number(&key.3).is_some_and(|n| n <= wanted);
        match chapters.iter().rposition(before) {
            Some(at) => cutoff.position = Some(at),
            None => return Some(cutoff),
        }
    }
    Some(cutoff)
}

// ─── What a relation says ───────────────────────────────────────────────────────────────────────

/// A relation as known at some chapter.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RelationState {
    pub label: String,
    /// Earlier labels, newest first.
    pub former: Vec<String>,
    /// The chapter the label dates from.
    pub since: Value,
    pub changed: bool,
    since_file: String,
    pub target_key: String,
    pub target_raw: String,
    pub target_translated: String,
}

/// `_relation_state`; None when nothing of it is visible.
pub fn relation_state(rel: &Value, visible: &Visible, mode: &str) -> Option<RelationState> {
    let mut runs: Vec<(String, &Value)> = Vec::new();
    for o in list(rel.get("occurrences")).iter().filter(|o| o.is_object() && !is_noise(o) && visible.sees(o)) {
        let label = text(o.get("label"));
        if !label.is_empty() && runs.last().is_none_or(|(l, _)| *l != label) {
            runs.push((label, o));
        }
    }
    let (label, last) = runs.pop()?;
    let mut former: Vec<String> = Vec::new();
    match mode {
        "current" => {}
        "full" => {
            for (l, _) in runs.iter().rev() {
                if *l != label && !former.contains(l) {
                    former.push(l.clone());
                }
            }
        }
        _ => former.extend(runs.last().map(|(l, _)| l.clone())),
    }
    Some(RelationState {
        label,
        former,
        since: last.get("chapter_num").cloned().unwrap_or(Value::Null),
        changed: !runs.is_empty(),
        since_file: text(last.get("chapter_file")),
        ..Default::default()
    })
}

/// The label a relation shows at a chapter; with `fallback`, the latest one when none is shown yet.
pub fn label_at(rel: &Value, chapter: Option<f64>, fallback: bool) -> Option<String> {
    let at = |visible| relation_state(rel, &visible, "current").map(|s| s.label);
    match chapter {
        Some(chapter) => at(Visible::UpTo(chapter)).or_else(|| fallback.then(|| at(Visible::Everything)).flatten()),
        None => at(Visible::Everything),
    }
}

/// `relation_labels`: what b is to a, and a to b, at a chapter ("" when unknown).
pub fn relation_labels(tracker: &Value, a: &str, b: &str, chapter: Option<f64>) -> (String, String) {
    let (a, b) = (tracker_key(a), tracker_key(b));
    let side = |own: &str, other: &str| {
        relation(tracker, own, other).and_then(|r| label_at(r, chapter, false)).unwrap_or_default()
    };
    (side(&a, &b), side(&b, &a))
}

/// `_relations_visible`: the relations of a character.
pub fn visible_relations(tracker: &Value, raw_name: &str, visible: &Visible, mode: &str) -> Vec<RelationState> {
    let Some(entries) = entries_of(tracker) else { return Vec::new() };
    let item = entries.get(&tracker_key(raw_name));
    ordered(item.and_then(|i| i.get("relations")))
        .into_iter()
        .filter(|(_, rel)| rel.is_object())
        .filter_map(|(target, rel)| {
            let state = relation_state(rel, visible, mode)?;
            let raw = text(rel.get("target_raw"));
            Some(RelationState {
                target_key: target.clone(),
                target_raw: if raw.is_empty() { target.clone() } else { raw },
                target_translated: target_translated(Some(rel), entries.get(target)),
                ..state
            })
        })
        .collect()
}

/// `;` separates the items of a cell, so none may be in one.
pub(crate) fn clean_for_render(text: &str) -> String {
    py_text::strip(&text.replace(';', ",")).to_string()
}

fn render(states: &[RelationState], name_of: impl Fn(&RelationState) -> Option<String>) -> String {
    let parts: Vec<String> = states
        .iter()
        .filter_map(|s| {
            let name = name_of(s).filter(|n| !n.is_empty())?;
            let former = match s.former.join(", ") {
                f if f.is_empty() => String::new(),
                f => format!(" [formerly {f}]"),
            };
            Some(format!("{}: {}{former}", clean_for_render(&name), clean_for_render(&s.label)))
        })
        .collect();
    parts.join("; ")
}

// ─── The relations column of a request ──────────────────────────────────────────────────────────

/// What [`inject_relations_column`] added.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InjectStats {
    /// Characters with a relations cell, and the relations in them.
    pub entries: usize,
    pub relations: usize,
    /// The chapter up to which relations are known.
    pub cutoff: Value,
    /// "Name → other: label [formerly ...]" for what changed in this request's chapter.
    pub changed_here: Vec<String>,
}

impl InjectStats {
    /// `relations_log_line`.
    pub fn log_line(&self) -> String {
        let cutoff = match &self.cutoff {
            Value::String(s) => s.clone(),
            other => crate::tracker_files::py_str(Some(other)),
        };
        if self.relations == 0 {
            return format!("🔗 Relations: none recorded up to Ch. {cutoff}");
        }
        let noun = if self.entries == 1 { "character" } else { "characters" };
        let mut line = format!("🔗 Relations: {} shown for {} {noun} (up to Ch. {cutoff})", self.relations, self.entries);
        if !self.changed_here.is_empty() {
            line.push_str(&format!(" | changed here: {}", self.changed_here.join("; ")));
        }
        line
    }
}

struct Injector<'a> {
    tracker: &'a Value,
    cutoff: Cutoff,
    visible: Visible,
    mode: &'a str,
    /// The names the glossary text shows, by tracker key. A relation to any other name is left out.
    names: HashMap<String, String>,
    done: HashMap<String, String>,
    stats: InjectStats,
}

impl Injector<'_> {
    fn note(&mut self, raw: &str, translated: &str) {
        if !raw.is_empty() {
            let shown = if translated.is_empty() { raw } else { translated };
            self.names.entry(tracker_key(raw)).or_insert_with(|| shown.to_string());
        }
    }

    fn changed_here(&self, state: &RelationState) -> bool {
        if !state.changed || state.since.is_null() {
            return false;
        }
        if let (Some(start), Some(end)) = (self.cutoff.start, self.cutoff.chapter_num) {
            return num(Some(&state.since)).is_some_and(|n| start <= n && n <= end);
        }
        !self.cutoff.chapter_file.is_empty() && basename(&state.since_file) == self.cutoff.chapter_file
    }

    /// The cell of a row. In the token format round brackets would end it early, so they become
    /// square ones.
    fn cell(&mut self, raw: &str, translated: &str, parenthesised: bool) -> String {
        let key = tracker_key(raw);
        if let Some(cell) = self.done.get(&key) {
            return cell.clone();
        }
        let states: Vec<RelationState> = visible_relations(self.tracker, raw, &self.visible, self.mode)
            .into_iter()
            .filter(|s| self.names.contains_key(&tracker_key(&s.target_raw)))
            .collect();
        let name_of = |s: &RelationState| self.names.get(&tracker_key(&s.target_raw)).cloned();
        let cell = if parenthesised {
            let safe = |t: &str| t.replace('(', "[").replace(')', "]");
            let states: Vec<RelationState> = states
                .iter()
                .map(|s| RelationState {
                    label: safe(&s.label),
                    former: s.former.iter().map(|f| safe(f)).collect(),
                    ..s.clone()
                })
                .collect();
            render(&states, |s| name_of(s).map(|n| safe(&n)))
        } else {
            render(&states, name_of)
        };
        if !cell.is_empty() {
            let own = if translated.is_empty() { raw } else { translated };
            let changed: Vec<String> = states
                .iter()
                .filter(|s| self.changed_here(s))
                .map(|s| format!("{own} → {}", render(std::slice::from_ref(s), name_of)))
                .collect();
            self.stats.entries += 1;
            self.stats.relations += states.len();
            self.stats.changed_here.extend(changed);
        }
        self.done.insert(key, cell.clone());
        cell
    }
}

/// A line and its line ending.
fn split_ending(line: &str) -> (&str, &str) {
    line.split_at(line.trim_end_matches(['\r', '\n']).len())
}

fn split_cells(line: &str, sep: char) -> Vec<String> {
    if sep == ',' {
        let mut reader = csv::ReaderBuilder::new().has_headers(false).flexible(true).from_reader(line.as_bytes());
        if let Some(Ok(record)) = reader.records().next() {
            return record.iter().map(str::to_string).collect();
        }
    }
    line.split(sep).map(str::to_string).collect()
}

fn join_cells(cells: &[String], sep: char) -> String {
    if sep == ',' {
        let mut writer = csv::WriterBuilder::new().has_headers(false).flexible(true).from_writer(Vec::new());
        if writer.write_record(cells).is_ok() {
            if let Some(line) = writer.into_inner().ok().and_then(|b| String::from_utf8(b).ok()) {
                return line.trim_end_matches('\n').to_string();
            }
        }
    }
    cells.join(&sep.to_string())
}

/// `inject_relations_column`: the glossary text with the column `field` on every character that has a
/// relation, by this chapter, to another name of the text. None when there is nothing to say (no
/// tracker data, or the request belongs to no chapter).
pub fn inject_relations_column(
    glossary: &str,
    tracker: &Value,
    chapter: &RequestChapter,
    field: &str,
    mode: &str,
) -> Option<(String, InjectStats)> {
    if py_text::strip(glossary).is_empty() || !truthy(tracker.get("entries")) {
        return None;
    }
    let cutoff = chapter_cutoff(tracker, chapter)?;
    let label = cutoff.label.clone().or_else(|| cutoff.chapter_num.map(display_num)).unwrap_or_else(|| {
        let seen = chapter_list(tracker).into_iter().take(cutoff.position.map_or(0, |p| p + 1));
        seen.filter_map(|(_, s)| num(Some(&json!(s.0))))
            .reduce(f64::max)
            .map_or(json!(cutoff.chapter_file), display_num)
    });
    let mut own = Injector {
        tracker,
        visible: Visible::of(tracker, &cutoff),
        cutoff,
        mode,
        names: HashMap::new(),
        done: HashMap::new(),
        stats: InjectStats { cutoff: label, ..Default::default() },
    };
    let lines: Vec<&str> = glossary.split_inclusive('\n').collect();
    let is_columns = |l: &str| l.to_lowercase().starts_with("glossary columns:");
    let token = lines.iter().map(|l| py_text::strip(l)).any(|l| l.starts_with("===") || is_columns(l));
    let filled = lines.iter().position(|l| !py_text::strip(l).is_empty())?;
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut changed = false;

    if token {
        let names_of = |line: &str| {
            let stripped = py_text::strip(line);
            let entry = stripped.starts_with("* ").then(|| crate::glossary_compressor::parse_token_entry(stripped))?;
            (!entry.raw.is_empty()).then_some((entry.raw, entry.translated))
        };
        for line in &lines {
            if let Some((raw, translated)) = names_of(line) {
                own.note(&raw, &translated);
            }
        }
        let mut header = None;
        for line in &lines {
            let (body, ending) = split_ending(line);
            if header.is_none() && is_columns(py_text::strip(body)) {
                header = Some(out.len());
            }
            let cell = names_of(body).map(|(raw, translated)| own.cell(&raw, &translated, true)).unwrap_or_default();
            if cell.is_empty() {
                out.push(line.to_string());
            } else {
                out.push(format!("{} ({field}: {cell}){ending}", body.trim_end_matches(py_text::is_space)));
                changed = true;
            }
        }
        if let (Some(at), true) = (header, changed) {
            let (body, ending) = split_ending(lines[at]);
            let columns = body.split_once(':').map(|(_, c)| c).unwrap_or("");
            if !columns.split(',').any(|c| py_text::casefold(py_text::strip(c)) == py_text::casefold(field)) {
                out[at] = format!("{}, {field}{ending}", body.trim_end_matches(py_text::is_space));
            }
        }
    } else if py_text::strip(lines[filled]).to_lowercase().contains("raw_name") {
        let sep = if glossary.contains('\u{1F}') { '\u{1F}' } else { ',' };
        let (header, ending) = split_ending(lines[filled]);
        let columns: Vec<String> = split_cells(header, sep).iter().map(|c| py_text::strip(c).to_string()).collect();
        let at = |name: &str| columns.iter().position(|c| c.to_lowercase() == name);
        let (raw_at, name_at) = (at("raw_name").unwrap_or(1), at("translated_name").unwrap_or(2));
        let own_at = columns.iter().position(|c| py_text::casefold(c) == py_text::casefold(field));
        let target = own_at.unwrap_or(columns.len());
        let read = |line: &str| {
            let body = split_ending(line).0;
            let cells = if py_text::strip(body).is_empty() { Vec::new() } else { split_cells(body, sep) };
            let of = |at: usize| cells.get(at).map(|c| py_text::strip(c).to_string()).unwrap_or_default();
            let (raw, translated) = (of(raw_at), of(name_at));
            (raw, translated, cells)
        };
        for line in &lines[filled + 1..] {
            let (raw, translated, _) = read(line);
            own.note(&raw, &translated);
        }
        out.extend(lines[..=filled].iter().map(|l| l.to_string()));
        for line in &lines[filled + 1..] {
            let (raw, translated, mut cells) = read(line);
            let cell = if raw.is_empty() { String::new() } else { own.cell(&raw, &translated, false) };
            if cell.is_empty() {
                out.push(line.to_string());
                continue;
            }
            cells.resize(cells.len().max(target + 1).max(columns.len()), String::new());
            cells[target] = cell;
            out.push(join_cells(&cells, sep) + split_ending(line).1);
            changed = true;
        }
        if changed && own_at.is_none() {
            out[filled] = format!("{header}{sep}{field}{ending}");
        }
    }
    let text = if changed { out.concat() } else { glossary.to_string() };
    Some((text, own.stats))
}

// ─── A character ────────────────────────────────────────────────────────────────────────────────

/// `character_history`: for each other character the runs of labels with their chapters, the label
/// changes, and the records the reader skips ("blips": one stray chapter, or the wrong direction).
/// With a chapter: nothing later than it.
pub fn character_history(tracker: &Value, raw_name: &str, chapter: Option<f64>) -> Vec<Value> {
    let Some(entries) = entries_of(tracker) else { return Vec::new() };
    let visible = Visible::up_to(chapter);
    let file = |o: &Value| o.get("chapter_file").cloned().unwrap_or(json!(""));
    let number = |o: &Value| o.get("chapter_num").cloned().unwrap_or(Value::Null);
    let mut out = Vec::new();
    for (target, rel) in ordered(entries.get(&tracker_key(raw_name)).and_then(|i| i.get("relations"))) {
        if !rel.is_object() {
            continue;
        }
        let mut timeline: Vec<Value> = Vec::new();
        let mut blips = Vec::new();
        let recorded = list(rel.get("occurrences"));
        for o in recorded.iter().filter(|o| truthy(o.get("label")) && visible.sees(o)) {
            if is_noise(o) {
                let mut blip = json!({"label": o["label"], "chapter_num": number(o), "chapter_file": file(o)});
                if truthy(o.get("flip")) {
                    blip["flip"] = json!(true);
                }
                blips.push(blip);
                continue;
            }
            match timeline.last_mut().filter(|run| run["label"] == o["label"]) {
                Some(run) => {
                    run["to_chapter"] = number(o);
                    run["to_file"] = file(o);
                    run["count"] = json!(run["count"].as_u64().unwrap_or(0) + 1);
                }
                None => timeline.push(json!({
                    "label": o["label"],
                    "from_chapter": number(o),
                    "from_file": file(o),
                    "to_chapter": number(o),
                    "to_file": file(o),
                    "count": 1,
                })),
            }
        }
        if timeline.is_empty() && blips.is_empty() && (chapter.is_some() || recorded.is_empty()) {
            continue;
        }
        let raw = text(rel.get("target_raw"));
        out.push(json!({
            "target_key": target,
            "target_raw": if raw.is_empty() { target.clone() } else { raw },
            "target_translated": target_translated(Some(rel), entries.get(target)),
            "current": timeline.last().map(|r| r["label"].clone()).unwrap_or(json!("")),
            "timeline": timeline,
            "changes": list(rel.get("changes")).iter().filter(|c| c.is_object() && visible.sees(c)).collect::<Vec<_>>(),
            "blips": blips,
        }));
    }
    out
}

/// `description_history`: every description of a name, in chapter order.
pub fn description_history(tracker: &Value, raw_name: &str) -> Vec<Value> {
    let item = entries_of(tracker).and_then(|e| e.get(&tracker_key(raw_name)));
    let mut found: Vec<&Value> = list(item.and_then(|i| i.get("descriptions")))
        .iter()
        .filter(|d| !py_text::strip(&text(d.get("text"))).is_empty())
        .collect();
    found.sort_by_cached_key(|d| ChapterKey::of(d));
    found
        .into_iter()
        .map(|d| {
            json!({
                "text": text(d.get("text")),
                "chapter_num": d.get("chapter_num"),
                "chapter_file": d.get("chapter_file").cloned().unwrap_or(json!("")),
            })
        })
        .collect()
}

/// `descriptions_shown`: `(written, earlier, source)`. The description of a chapter (or the last one
/// before it) and those before that, newest first. A name with none recorded shows the glossary's.
pub fn descriptions_shown(
    tracker: &Value,
    raw_name: &str,
    chapter: Option<f64>,
    glossary: &[GlossaryName],
) -> (Value, Vec<Value>, &'static str) {
    let recorded = description_history(tracker, raw_name);
    if recorded.is_empty() {
        let key = tracker_key(raw_name);
        return glossary
            .iter()
            .filter(|g| tracker_key(&g.raw_name) == key)
            .map(|g| one_line(&g.description))
            .find(|d| !d.is_empty())
            .map(|d| (json!({"text": d, "chapter_num": null, "chapter_file": ""}), Vec::new(), "glossary"))
            .unwrap_or((Value::Null, Vec::new(), ""));
    }
    let written = match chapter {
        None => recorded.last(),
        Some(last) => recorded.iter().rfind(|d| num(d.get("chapter_num")).is_some_and(|n| n <= last)),
    };
    let Some(written) = written.cloned() else { return (Value::Null, Vec::new(), "chapter") };
    let at = recorded.iter().position(|d| *d == written).unwrap_or(0);
    (written, recorded[..at].iter().rev().cloned().collect(), "chapter")
}

/// `chapter_bounds`: the first and last chapter number a relation was seen at.
pub fn chapter_bounds(tracker: &Value) -> Option<(f64, f64)> {
    bounds(occurrences(tracker).filter_map(|o| num(o.get("chapter_num"))))
}

fn bounds(numbers: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    numbers.fold(None, |b, n| Some(b.map_or((n, n), |(low, high): (f64, f64)| (low.min(n), high.max(n)))))
}

/// `diagram_chapter_bounds`: the whole-chapter range of the slider, over both trackers.
pub fn diagram_chapter_bounds(tracker: &Value, gender_tracker: &Value) -> Option<(i64, i64)> {
    let genders = entries_of(gender_tracker).into_iter().flatten().flat_map(|(_, item)| list(item.get("occurrences")));
    let all = occurrences(tracker).chain(genders).filter_map(|o| num(o.get("chapter_num")));
    bounds(all).map(|(low, high)| (low.floor() as i64, high.ceil() as i64))
}

// ─── Genders ────────────────────────────────────────────────────────────────────────────────────

/// One gender per chapter, in chapter order; one set by hand wins at its chapter.
fn gender_points(entry: Option<&Value>) -> Vec<Value> {
    let mut found: Vec<(&Value, String)> = list(entry.and_then(|e| e.get("occurrences")))
        .iter()
        .map(|o| (o, gender::normalize_gender(&text(o.get("gender")))))
        .filter(|(_, g)| !gender::is_unknown_gender(g))
        .collect();
    found.sort_by_cached_key(|(o, _)| gender::occurrence_sort_key(o));
    let mut points: Vec<Value> = Vec::new();
    for (o, g) in found {
        let point = json!({
            "gender": g,
            "chapter_num": o.get("chapter_num"),
            "chapter_file": basename(&text(o.get("chapter_file"))),
            "manual": truthy(o.get("manual")),
        });
        match points.last_mut().filter(|last| at_same_chapter(last, &point)) {
            Some(last) if last["manual"] == true && point["manual"] == false => {}
            Some(last) => *last = point,
            None => points.push(point),
        }
    }
    points
}

/// `gender_history`: `{raw_name, decision, current, source, timeline}`. The decision for the whole book
/// wins, then the tracker's last gender by this chapter, then the glossary's.
pub fn gender_history(gender_tracker: &Value, raw_name: &str, chapter: Option<f64>, glossary_gender: &str) -> Value {
    let entry = gender::tracker_entry(gender_tracker, raw_name);
    let decision = gender::normalized_decision(entry);
    let mut timeline: Vec<Value> = Vec::new();
    for point in gender_points(entry) {
        if chapter.is_some_and(|last| num(point.get("chapter_num")).is_none_or(|n| n > last)) {
            continue;
        }
        let manual = point["manual"] == true;
        match timeline.last_mut().filter(|run| run["gender"] == point["gender"]) {
            Some(run) => {
                run["to_chapter"] = point["chapter_num"].clone();
                run["to_file"] = point["chapter_file"].clone();
                run["count"] = json!(run["count"].as_u64().unwrap_or(0) + 1);
                run["manual"] = json!(run["manual"] == true || manual);
            }
            None => timeline.push(json!({
                "gender": point["gender"],
                "from_chapter": point["chapter_num"],
                "from_file": point["chapter_file"],
                "to_chapter": point["chapter_num"],
                "to_file": point["chapter_file"],
                "count": 1,
                "manual": manual,
            })),
        }
    }
    let (current, source) = if gender::BINARY_GENDERS.contains(&decision.as_str()) {
        (decision.clone(), "decision")
    } else if decision == gender::EXCLUDE_DECISION {
        (String::new(), "decision")
    } else if let Some(run) = timeline.last() {
        (text(run.get("gender")), "tracker")
    } else {
        match gender::normalize_gender(glossary_gender) {
            g if gender::is_unknown_gender(&g) => (String::new(), ""),
            g => (g, "glossary"),
        }
    };
    let raw = text(entry.and_then(|e| e.get("raw_name")));
    json!({
        "raw_name": if raw.is_empty() { raw_name.to_string() } else { raw },
        "decision": decision,
        "current": current,
        "source": source,
        "timeline": timeline,
    })
}

/// `gender_history_text`: "Male (Ch. 1), Female (Ch. 2-4)", "Female (all chapters)" or
/// "Female (glossary)"; "" when unknown.
pub fn gender_history_text(history: &Value) -> String {
    let current = gender::display_gender(&text(history.get("current")));
    let source = text(history.get("source"));
    if source == "decision" {
        if history["decision"] == gender::EXCLUDE_DECISION {
            return "Gender column excluded (all chapters)".into();
        }
        return format!("{current} (all chapters)");
    }
    let shown = |v: &Value| crate::tracker_files::py_str(Some(&num(Some(v)).map_or(v.clone(), display_num)));
    let runs: Vec<String> = list(history.get("timeline"))
        .iter()
        .map(|run| {
            let (from, to) = (shown(&run["from_chapter"]), shown(&run["to_chapter"]));
            let span = if from == to { from } else { format!("{from}-{to}") };
            format!("{} (Ch. {span})", gender::display_gender(&text(run.get("gender"))))
        })
        .collect();
    if runs.is_empty() && source == "glossary" && !current.is_empty() {
        return format!("{current} (glossary)");
    }
    runs.join(", ")
}

/// `set_gender`: a gender in the book's gender tracker file. Without a chapter: for every chapter (the
/// decision of the Glossary Editor; "auto" clears it). With one: for that chapter only.
pub fn set_gender(
    glossary_path: &Path,
    raw_name: &str,
    translated: &str,
    value: &str,
    chapter: Option<&EditChapter>,
) -> Result<FileEdit, String> {
    let relations = chapter.map(|_| load_tracker(&tracker_path_for_glossary(glossary_path)));
    gender::edit_tracker(&gender::tracker_path_for_glossary(glossary_path), |tracker| {
        let (Some(chapter), Some(relations)) = (chapter, &relations) else {
            return json!(gender::set_tracker_gender(tracker, raw_name, translated, value, None));
        };
        let mut file = basename(&chapter.file);
        let number = chapter.num.map(display_num).unwrap_or(Value::Null);
        let known: Vec<&Value> =
            entries_of(tracker).into_iter().flatten().flat_map(|(_, item)| list(item.get("occurrences"))).collect();
        let here = json!({"chapter_num": number, "chapter_file": file});
        let same = known.iter().find(|o| at_same_chapter(o, &here) && num(o.get("chapter_index")).is_some());
        let index = match same {
            Some(o) => {
                if file.is_empty() {
                    file = basename(&text(o.get("chapter_file")));
                }
                o["chapter_index"].clone()
            }
            None => {
                let slot = chapter_slot(relations, chapter);
                if file.is_empty() {
                    file = slot.file;
                }
                match num(Some(&slot.index)) {
                    // the gender tracker sorts by whole indexes, then numbers
                    Some(index) => json!(index as i64),
                    None => {
                        let known: Vec<_> =
                            known.iter().map(|o| (num(o.get("chapter_index")), num(o.get("chapter_num")))).collect();
                        chapter.num.and_then(|n| estimate_index(&known, n, 0.0)).unwrap_or(Value::Null)
                    }
                }
            }
        };
        let at = gender::GenderChapter { index, num: number, file };
        json!(gender::set_tracker_gender(tracker, raw_name, translated, value, Some(&at)))
    })
}

// ─── The diagram ────────────────────────────────────────────────────────────────────────────────

/// What the diagram shows and hides, kept in the tracker.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewSettings {
    /// Tracker keys, in the order they were hidden.
    pub hidden: Vec<String>,
    pub show_relations: bool,
    pub show_gender: bool,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self { hidden: Vec::new(), show_relations: true, show_gender: true }
    }
}

impl ViewSettings {
    pub fn to_value(&self) -> Value {
        json!({"hidden": self.hidden, "show_relations": self.show_relations, "show_gender": self.show_gender})
    }
}

fn unique_keys<'a>(names: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut keys: Vec<String> = Vec::new();
    for key in names.map(tracker_key).filter(|k| !k.is_empty()) {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys
}

pub fn view_settings(tracker: &Value) -> ViewSettings {
    let view = tracker.get(VIEW_KEY);
    let on = |name: &str| view.and_then(|v| v.get(name)) != Some(&Value::Bool(false));
    ViewSettings {
        hidden: unique_keys(list(view.and_then(|v| v.get("hidden"))).iter().filter_map(Value::as_str)),
        show_relations: on("show_relations"),
        show_gender: on("show_gender"),
    }
}

/// `set_view`; None keeps a choice.
pub fn set_view(
    tracker: &mut Value,
    hidden: Option<&[String]>,
    show_relations: Option<bool>,
    show_gender: Option<bool>,
) -> Value {
    let current = view_settings(tracker);
    let wanted = ViewSettings {
        hidden: hidden.map(|h| unique_keys(h.iter().map(String::as_str))).unwrap_or_else(|| current.hidden.clone()),
        show_relations: show_relations.unwrap_or(current.show_relations),
        show_gender: show_gender.unwrap_or(current.show_gender),
    };
    let changed = wanted != current;
    if let Some(map) = tracker.as_object_mut().filter(|_| changed) {
        if wanted == ViewSettings::default() {
            map.remove(VIEW_KEY);
        } else {
            map.insert(VIEW_KEY.into(), wanted.to_value());
        }
    }
    json!({"changed": changed, "view": wanted.to_value()})
}

/// `hide_names`: hides names, or shows them again.
pub fn hide_names(tracker: &mut Value, names: &[String], hide: bool) -> Value {
    let mut hidden = view_settings(tracker).hidden;
    let keys = unique_keys(names.iter().map(String::as_str));
    if hide {
        hidden.extend(keys);
    } else {
        hidden.retain(|k| !keys.contains(k));
    }
    set_view(tracker, Some(&hidden), None, None)
}

/// What a diagram is drawn from.
#[derive(Debug, Clone, Default)]
pub struct GraphRequest<'a> {
    /// The book's glossary, for names and genders; None when there is none to compare with.
    pub glossary: Option<&'a [GlossaryName]>,
    pub gender_tracker: Option<&'a Value>,
    pub chapter: Option<f64>,
    /// Also names the glossary does not have.
    pub show_unlisted: bool,
    /// Also characters that only have a gender.
    pub gender_only: bool,
    pub mode: &'a str,
}

/// `build_graph`: a node per character and one edge per pair, as known at a chapter. On an edge
/// `label_ab` is what b is to a.
pub fn build_graph(tracker: &Value, req: &GraphRequest) -> Value {
    let (low, high) = chapter_bounds(tracker).map_or((Value::Null, Value::Null), |(l, h)| (display_num(l), display_num(h)));
    let nothing = Map::new();
    let entries = entries_of(tracker).unwrap_or(&nothing);
    let glossary: Option<HashMap<String, &GlossaryName>> = req.glossary.map(|rows| {
        let mut out = HashMap::new();
        for row in rows.iter().filter(|r| !py_text::strip(&r.raw_name).is_empty()) {
            out.entry(tracker_key(&row.raw_name)).or_insert(row);
        }
        out
    });
    let row_of = |key: &str| glossary.as_ref().and_then(|g| g.get(key)).copied();
    let listed = |key: &str| glossary.as_ref().is_none_or(|g| g.contains_key(key));
    let shown = |a: &str, b: &str| req.show_unlisted || (listed(a) && listed(b));
    let visible = Visible::up_to(req.chapter);

    let mut raw_names: HashMap<String, String> = HashMap::new();
    let mut translated: HashMap<String, String> = HashMap::new();
    for (key, item) in entries {
        let raw = text(item.get("raw_name"));
        raw_names.insert(key.clone(), if raw.is_empty() { key.clone() } else { raw });
        let name = text(item.get("translated_name"));
        if !name.is_empty() {
            translated.insert(key.clone(), name);
        }
    }
    let new_edge = |a: &str, b: &str| {
        json!({
            "a": a, "b": b, "label_ab": "", "label_ba": "", "former_ab": [], "former_ba": [],
            "changed": false, "since": null, "same_character": false,
        })
    };
    let mut pairs: std::collections::BTreeMap<(String, String), Value> = Default::default();
    for (key, _) in ordered(tracker.get("entries")) {
        for state in visible_relations(tracker, &raw_names[key], &visible, req.mode) {
            let target = state.target_key.clone();
            if target == *key {
                continue;
            }
            raw_names.entry(target.clone()).or_insert(state.target_raw);
            if !state.target_translated.is_empty() {
                translated.entry(target.clone()).or_insert(state.target_translated);
            }
            if !shown(key, &target) {
                continue;
            }
            let (a, b, side) = if *key < target { (key.clone(), target, "ab") } else { (target, key.clone(), "ba") };
            let edge = pairs.entry((a.clone(), b.clone())).or_insert_with(|| new_edge(&a, &b));
            edge[format!("label_{side}")] = json!(state.label);
            edge[format!("former_{side}")] = json!(state.former);
            if state.changed && !state.since.is_null() {
                edge["changed"] = json!(true);
            }
            if !state.since.is_null() && (edge["since"].is_null() || num(edge.get("since")) < num(Some(&state.since))) {
                edge["since"] = state.since;
            }
        }
    }
    // drawn at every chapter: another name of a character is not a relation that starts somewhere
    for (main, alias) in same_character_pairs(tracker).into_iter().filter(|(m, a)| shown(m, a)) {
        let rel = relation(tracker, &main, &alias);
        let raw = text(rel.and_then(|r| r.get("target_raw")));
        raw_names.entry(alias.clone()).or_insert_with(|| if raw.is_empty() { alias.clone() } else { raw });
        let name = text(rel.and_then(|r| r.get("target_translated")));
        if !name.is_empty() {
            translated.entry(alias.clone()).or_insert(name);
        }
        let (a, b) = if main < alias { (main.clone(), alias) } else { (alias, main.clone()) };
        let edge = pairs.entry((a.clone(), b.clone())).or_insert_with(|| new_edge(&a, &b));
        edge["same_character"] = json!(true);
        edge["main"] = json!(main);
    }

    let mut degree: HashMap<String, usize> = HashMap::new();
    for (a, b) in pairs.keys() {
        *degree.entry(a.clone()).or_default() += 1;
        *degree.entry(b.clone()).or_default() += 1;
    }
    let mut keys: Vec<&String> = degree.keys().collect();
    keys.sort_by_cached_key(|k| (entries.get(*k).map_or_else(ChapterKey::last, first_chapter_of), k.to_string()));
    let first_filled = |names: &[&str], key: &str| names.iter().find(|n| !n.is_empty()).unwrap_or(&key).to_string();
    let known = |names: &HashMap<String, String>, key: &str| names.get(key).cloned().unwrap_or_default();
    let mut nodes = Vec::new();
    for key in keys {
        let row = row_of(key);
        let raw = first_filled(&[row.map_or("", |r| &r.raw_name), &known(&raw_names, key)], key);
        let label = [row.map_or("", |r| &r.translated_name), &known(&translated, key), &known(&raw_names, key)];
        let glossary_gender = row.map_or("", |r| &r.gender);
        let gender = match req.gender_tracker {
            Some(t) => gender_history(t, &raw, req.chapter, glossary_gender)["current"].clone(),
            None => json!(glossary_gender),
        };
        nodes.push(json!({
            "id": key,
            "raw_name": raw,
            "label": first_filled(&label, key),
            "gender": gender,
            "degree": degree[key],
            "listed": listed(key),
            "gender_only": false,
        }));
    }
    if let Some(genders) = req.gender_tracker.filter(|_| req.gender_only) {
        for (gkey, item) in ordered(genders.get("entries")) {
            let raw = text(item.get("raw_name"));
            let raw = py_text::strip(if raw.is_empty() { gkey } else { &raw }).to_string();
            let key = tracker_key(&raw);
            let removed = records(tracker, "removed").iter().any(|r| r.as_str() == Some(&key));
            if key.is_empty() || degree.contains_key(&key) || removed || !(req.show_unlisted || listed(&key)) {
                continue;
            }
            let row = row_of(&key);
            let history = gender_history(genders, &raw, req.chapter, row.map_or("", |r| &r.gender));
            let current = text(history.get("current"));
            if current.is_empty() || !matches!(history["source"].as_str(), Some("tracker" | "decision")) {
                continue;
            }
            degree.insert(key.clone(), 0);
            let own = text(item.get("translated_name"));
            let label = [row.map_or("", |r| &r.translated_name), &own, &known(&translated, &key), &raw];
            nodes.push(json!({
                "id": key,
                "raw_name": first_filled(&[row.map_or("", |r| &r.raw_name), &raw], &key),
                "label": first_filled(&label, &key),
                "gender": current,
                "degree": 0,
                "listed": listed(&key),
                "gender_only": true,
            }));
        }
    }
    json!({"nodes": nodes, "edges": pairs.into_values().collect::<Vec<_>>(), "chapters": [low, high]})
}

/// `filter_graph`: a graph as drawn with the view choices. Lay out the whole graph and draw this one,
/// so the names that stay keep their places.
pub fn filter_graph(graph: &mut Value, choices: &ViewSettings) {
    let nodes = graph["nodes"].as_array_mut().map(std::mem::take).unwrap_or_default();
    let nodes: Vec<Value> = nodes
        .into_iter()
        .filter(|n| !choices.hidden.contains(&text(n.get("id"))) && (choices.show_gender || n["gender_only"] != true))
        .map(|mut n| {
            if !choices.show_gender {
                n["gender"] = json!("");
            }
            n
        })
        .collect();
    let ids: std::collections::HashSet<&str> = nodes.iter().filter_map(|n| n["id"].as_str()).collect();
    let drawn = |edge: &Value, end: &str| edge[end].as_str().is_some_and(|id| ids.contains(id));
    if let Some(edges) = graph["edges"].as_array_mut() {
        edges.retain(|e| choices.show_relations && drawn(e, "a") && drawn(e, "b"));
    }
    drop(ids);
    graph["nodes"] = Value::Array(nodes);
}

/// `edge_label_text`: "Father / Daughter": what b is to a, then what a is to b; once when both sides
/// say the same or only one says anything. `former`: the earlier labels follow in brackets.
pub fn edge_label_text(edge: &Value, former: bool) -> String {
    if is_same_character(Some(edge)) {
        return "same character".into();
    }
    let side = |name: &str| {
        let label = py_text::strip(&text(edge.get(format!("label_{name}")))).to_string();
        let earlier: Vec<String> = list(edge.get(format!("former_{name}"))).iter().map(|f| text(Some(f))).collect();
        if label.is_empty() || !former || earlier.is_empty() {
            label
        } else {
            format!("{label} [{}]", earlier.join(", "))
        }
    };
    let (first, second) = (side("ab"), side("ba"));
    if first.is_empty() {
        second
    } else if second.is_empty() || py_text::casefold(&first) == py_text::casefold(&second) {
        first
    } else {
        format!("{first} / {second}")
    }
}

/// `edge_description_lines`: "B is Father to A", "A is Daughter to B"; unknown sides left out.
pub fn edge_description_lines(edge: &Value, name_for: impl Fn(&str) -> String) -> Vec<String> {
    let (a, b) = (text(edge.get("a")), text(edge.get("b")));
    let mut lines = Vec::new();
    if is_same_character(Some(edge)) {
        let main = Some(text(edge.get("main"))).filter(|m| !m.is_empty()).unwrap_or_else(|| a.clone());
        let alias = if main == a { &b } else { &a };
        lines.push(format!("{} is another name of {}", name_for(alias), name_for(&main)));
    }
    for (side, subject, other) in [("label_ab", &b, &a), ("label_ba", &a, &b)] {
        let label = text(edge.get(side));
        let label = py_text::strip(&label);
        if !label.is_empty() {
            lines.push(format!("{} is {label} to {}", name_for(subject), name_for(other)));
        }
    }
    lines
}

/// `known_names`: every character name the pickers offer, `{id, raw_name, label}` by label.
pub fn known_names(tracker: &Value, glossary: &[GlossaryName], gender_tracker: &Value) -> Vec<Value> {
    let removed: Vec<&str> = records(tracker, "removed").iter().filter_map(Value::as_str).collect();
    let mut found: Vec<(String, String, String)> = Vec::new();
    let mut places: HashMap<String, usize> = HashMap::new();
    let mut add = |raw: &str, name: &str| {
        let (raw, name) = (py_text::strip(raw), py_text::strip(name));
        let key = tracker_key(raw);
        if key.is_empty() || removed.contains(&key.as_str()) {
            return;
        }
        let at = *places.entry(key.clone()).or_insert_with(|| {
            found.push((key, raw.to_string(), String::new()));
            found.len() - 1
        });
        if found[at].2.is_empty() {
            found[at].2 = name.to_string();
        }
    };
    let or_key = |v: Option<&Value>, key: &str| match text(v) {
        name if name.is_empty() => key.to_string(),
        name => name,
    };
    for row in glossary {
        let kind = if row.kind.is_empty() { "character" } else { &row.kind };
        if py_text::casefold(py_text::strip(kind)) == "character" {
            add(&row.raw_name, &row.translated_name);
        }
    }
    for (key, item) in ordered(tracker.get("entries")) {
        add(&or_key(item.get("raw_name"), key), &text(item.get("translated_name")));
        for (target, rel) in ordered(item.get("relations")) {
            add(&or_key(rel.get("target_raw"), target), &text(rel.get("target_translated")));
        }
    }
    for (key, item) in ordered(gender_tracker.get("entries")) {
        add(&or_key(item.get("raw_name"), key), &text(item.get("translated_name")));
    }
    for (_, raw, label) in &mut found {
        if label.is_empty() {
            label.clone_from(raw);
        }
    }
    found.sort_by_cached_key(|(id, _, label)| (py_text::casefold(label), id.clone()));
    found.into_iter().map(|(id, raw, label)| json!({"id": id, "raw_name": raw, "label": label})).collect()
}

/// The links of a name: the flag is on `entries[main].relations[alias]`.
pub fn same_character_main(tracker: &Value, a: &str, b: &str) -> Option<String> {
    let (a, b) = (tracker_key(a), tracker_key(b));
    let linked = |main: &str, alias: &str| main != alias && is_same_character(relation(tracker, main, alias));
    if linked(&a, &b) {
        Some(a)
    } else {
        linked(&b, &a).then_some(b)
    }
}
