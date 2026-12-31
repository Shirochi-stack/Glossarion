//! The Relations Tracker (`relations_tracker.json` beside the glossary): PySide6's
//! `relations_tracking.py`, the part that stores.
//!
//! The glossary AI returns a relations column on character rows (`other raw name: what that
//! character is to this one; ...`). The column is never written to the glossary; every observation is
//! kept here with its chapter. "What B is to A" is `entries[A].relations[B]`, so an item `Y: label` on
//! X's row is filed as `entries[Y].relations[X]`.
//!
//! The tracker is a `serde_json::Value`, so keys this module does not know are kept when the file is
//! written again. The functions that edit one change it in place and answer like the Python ones
//! (`{"changed": ...}`); [`edit_tracker`] does that to a file. [`crate::relations_view`] reads one at a
//! chapter.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Map, Value};

use crate::py_text;
use crate::relations_view::{chapter_bounds, clean_for_render, label_at, relation_state, view_settings, Visible};
use crate::tracker_files::{
    self as files, basename, guard, num, one_line, ordered, py_str, text, truthy, ChapterKey,
};

pub use crate::gender_tracking::tracker_key;

pub const TRACKER_BASENAME: &str = "relations_tracker.json";
pub const TRACKER_SUFFIX: &str = "_relations_tracker.json";
pub const TRACKER_VERSION: i64 = 1;
/// "Enable Relations Tracker".
pub const CONFIG_ENABLE: &str = "glossary_enable_relations_tracker";
pub const CONFIG_HISTORY_MODE: &str = "glossary_relations_history_mode";
pub const CONFIG_FIELD: &str = "glossary_relations_field_name";
/// Minimal's "Include Relations Column".
pub const CONFIG_MINIMAL: &str = "glossary_minimal_include_relations";
/// The flag on `entries[MAIN].relations[ALIAS]`: ALIAS is another name of MAIN.
pub const SAME_CHARACTER_KEY: &str = "same_character";
/// What the user corrected, ignored or removed, and the diagram's choices: only there once used.
pub const EDITS_KEY: &str = "edits";
pub const VIEW_KEY: &str = "view";
/// A description kept per chapter is cut here; the glossary keeps the full text.
pub const MAX_DESCRIPTION_CHARS: usize = 600;

/// Labels that say the target is another name of the same character.
const SAME_CHARACTER_LABELS: [&str; 8] =
    ["nickname", "title", "alias", "designation", "other name", "same character", "codename", "clone"];
/// Labels that name no real relationship: never recorded.
const FILLER_LABELS: [&str; 8] = ["acquaintance", "stranger", "unknown", "none", "n/a", "surname", "same person", "self"];
/// A label that only adds one of these to another names a different relationship (Husband, Ex-husband).
const QUALIFIERS: [&str; 13] = [
    "ex", "former", "late", "step", "half", "future", "fake", "adoptive", "adopted", "foster", "sworn", "co", "vice",
];
const QUOTES: &str = "\"'`“”‘’「」『』«»";
const LABEL_SIMILARITY: f64 = 0.85;
const MAX_LABEL_CHARS: usize = 60;
const MAX_LABEL_WORDS: usize = 8;
const MAX_NAME_CHARS: usize = 80;

pub(crate) static TRACKER_LOCK: Mutex<()> = Mutex::new(());

type Object = Map<String, Value>;

pub(crate) fn list(v: Option<&Value>) -> &[Value] {
    v.and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

pub(crate) fn entries_of(tracker: &Value) -> Option<&Object> {
    tracker.get("entries").and_then(Value::as_object)
}

/// The relation objects of a character.
pub(crate) fn relations_of(item: &Value) -> impl Iterator<Item = (&String, &Value)> {
    item.get("relations").and_then(Value::as_object).into_iter().flatten().filter(|(_, r)| r.is_object())
}

pub(crate) fn relation<'a>(tracker: &'a Value, key: &str, target: &str) -> Option<&'a Value> {
    tracker.get("entries")?.get(key)?.get("relations")?.get(target).filter(|r| r.is_object())
}

fn relation_mut<'a>(tracker: &'a mut Value, key: &str, target: &str) -> Option<&'a mut Object> {
    tracker.get_mut("entries")?.get_mut(key)?.get_mut("relations")?.get_mut(target)?.as_object_mut()
}

fn relations_mut<'a>(tracker: &'a mut Value, key: &str) -> Option<&'a mut Object> {
    tracker.get_mut("entries")?.get_mut(key)?.get_mut("relations")?.as_object_mut()
}

/// The object under `key`, made when there is none.
fn object_in<'a>(map: &'a mut Object, key: &str) -> &'a mut Object {
    let value = map.entry(key).or_insert_with(|| json!({}));
    if !value.is_object() {
        *value = json!({});
    }
    value.as_object_mut().expect("object")
}

fn list_in<'a>(map: &'a mut Object, key: &str) -> &'a mut Vec<Value> {
    let value = map.entry(key).or_insert_with(|| json!([]));
    if !value.is_array() {
        *value = json!([]);
    }
    value.as_array_mut().expect("array")
}

fn root(tracker: &mut Value) -> &mut Object {
    if !tracker.is_object() {
        *tracker = empty_tracker();
    }
    tracker.as_object_mut().expect("object")
}

fn entries_mut(tracker: &mut Value) -> &mut Object {
    object_in(root(tracker), "entries")
}

// ─── Files ──────────────────────────────────────────────────────────────────────────────────────

/// `X_glossary.csv` -> `X_relations_tracker.json`; `glossary.*` -> `relations_tracker.json`.
pub fn tracker_path_for_glossary(glossary_path: &Path) -> PathBuf {
    let stem = glossary_path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    if stem.eq_ignore_ascii_case("glossary") {
        return glossary_path.with_file_name(TRACKER_BASENAME);
    }
    let stem = stem.strip_suffix("_glossary").unwrap_or(&stem);
    glossary_path.with_file_name(format!("{stem}{TRACKER_SUFFIX}"))
}

/// The glossary whose relations or gender tracker belongs to `glossary_path`: itself when one lies beside it,
/// else, for the `glossary.csv` in a book's output folder, the book's own glossary in the Glossary folder that has
/// one (PySide6 `tracked_glossary_path`).
pub fn tracked_glossary_path(glossary_path: &Path) -> PathBuf {
    glossary_with_sidecar(glossary_path, &[tracker_path_for_glossary, crate::gender_tracking::tracker_path_for_glossary])
}

/// `glossary_path` when one of its `sidecars` exists, else the first of the book's own glossaries
/// (`Glossary/<book>/<book>_glossary.csv` beside the output folder, then under the app folder) with one, else
/// `glossary_path` (PySide6 `glossary_paths.glossary_with_sidecar`).
pub fn glossary_with_sidecar(glossary_path: &Path, sidecars: &[fn(&Path) -> PathBuf]) -> PathBuf {
    let tracked = |path: &Path| sidecars.iter().any(|sidecar| sidecar(path).is_file());
    let copy = glossary_path.file_stem().is_some_and(|s| s.to_string_lossy().eq_ignore_ascii_case("glossary"));
    if tracked(glossary_path) || !copy {
        return glossary_path.to_path_buf();
    }
    let folder = glossary_path.parent();
    let Some(book) = folder.and_then(Path::file_name).map(|s| s.to_string_lossy().to_string()) else {
        return glossary_path.to_path_buf();
    };
    let roots = [folder.and_then(Path::parent).map(Path::to_path_buf), crate::glossary_files::app_dir()];
    roots
        .into_iter()
        .flatten()
        .map(|root| crate::glossary_files::book_glossary_file(&root.join("Glossary"), &book))
        .find(|own| tracked(own))
        .unwrap_or_else(|| glossary_path.to_path_buf())
}

pub fn is_tracker_file(name: &str) -> bool {
    let base = basename(name).to_lowercase();
    base == TRACKER_BASENAME || base.ends_with(TRACKER_SUFFIX)
}

pub fn empty_tracker() -> Value {
    json!({"version": TRACKER_VERSION, "entries": {}})
}

/// `read_tracker`: an empty tracker when the file is missing, None when it is there and cannot be
/// read now (it is never overwritten then).
pub fn read_tracker(path: &Path) -> Option<Value> {
    let mut data = files::read_json(path)?;
    let map = data.as_object_mut()?;
    map.entry("version").or_insert(json!(TRACKER_VERSION));
    if !map.entry("entries").or_insert_with(|| json!({})).is_object() {
        return None;
    }
    crate::gender_tracking::fold_keys(&mut data);
    Some(data)
}

/// `load_tracker`: also empty when the file cannot be read.
pub fn load_tracker(path: &Path) -> Value {
    read_tracker(path).unwrap_or_else(empty_tracker)
}

/// The tracker of a glossary that has one.
pub fn load_for_glossary(glossary_path: &Path) -> Option<Value> {
    let path = tracker_path_for_glossary(glossary_path);
    path.is_file().then(|| read_tracker(&path)).flatten()
}

/// `write_tracker`: stamp, put in order and write.
pub fn write_tracker(path: &Path, tracker: &mut Value) -> Result<(), String> {
    let map = root(tracker);
    map.insert("version".into(), json!(TRACKER_VERSION));
    map.insert("updated_at".into(), json!(files::now()));
    finish(tracker);
    files::write(path, tracker).map_err(|e| e.to_string())
}

/// What an edit of a tracker file did. Keep it for [`undo_edit`].
#[derive(Debug, Clone)]
pub struct FileEdit {
    pub changed: bool,
    pub result: Value,
    pub before: Value,
    pub tracker: Value,
}

/// `edit_tracker`: load, `change`, write when that changed anything. A file that cannot be parsed is
/// an error.
pub fn edit_tracker(path: &Path, change: impl FnOnce(&mut Value) -> Value) -> Result<FileEdit, String> {
    let _guard = guard(path, &TRACKER_LOCK);
    let mut tracker =
        read_tracker(path).ok_or_else(|| format!("The relations tracker cannot be read: {}", path.display()))?;
    let before = tracker.clone();
    let result = change(&mut tracker);
    finish(&mut tracker);
    let mut reference = before.clone();
    finish(&mut reference);
    let changed = reference != tracker;
    if changed {
        write_tracker(path, &mut tracker)?;
    }
    Ok(FileEdit { changed, result, before, tracker })
}

/// Why an undo did nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UndoProblem {
    /// Something else changed one of the characters since.
    Changed,
    Unreadable,
    Nothing,
}

/// The parts an undo compares and restores: each character, the edits and the view.
fn undo_parts(tracker: &Value) -> HashMap<(&str, &str), &Value> {
    let mut parts: HashMap<(&str, &str), &Value> =
        entries_of(tracker).into_iter().flatten().map(|(k, v)| (("entry", k.as_str()), v)).collect();
    for name in [EDITS_KEY, VIEW_KEY] {
        if let Some(v) = tracker.get(name) {
            parts.insert((name, ""), v);
        }
    }
    parts
}

/// A character as edited, without what is worked out from the other characters.
fn undo_value(v: Option<&&Value>) -> Value {
    let mut v = v.map(|v| (*v).clone()).unwrap_or(Value::Null);
    if let Some(relations) = v.get_mut("relations").and_then(Value::as_object_mut) {
        for rel in relations.values_mut().filter_map(Value::as_object_mut) {
            rel.remove("changes");
            for o in rel.get_mut("occurrences").and_then(Value::as_array_mut).into_iter().flatten() {
                if let Some(o) = o.as_object_mut() {
                    o.remove("flip");
                }
            }
        }
    }
    v
}

/// `_restore_parts`: `current` with what an edit changed put back.
pub(crate) fn restore_parts(current: &Value, before: &Value, after: &Value) -> Result<Value, UndoProblem> {
    let (old, new, now) = (undo_parts(before), undo_parts(after), undo_parts(current));
    let touched: BTreeSet<(&str, &str)> = old
        .keys()
        .chain(new.keys())
        .filter(|p| undo_value(old.get(*p)) != undo_value(new.get(*p)))
        .copied()
        .collect();
    if touched.is_empty() {
        return Err(UndoProblem::Nothing);
    }
    if touched.iter().any(|p| undo_value(now.get(p)) != undo_value(new.get(p))) {
        return Err(UndoProblem::Changed);
    }
    let mut restored = current.clone();
    for part in &touched {
        let value = old.get(part).map(|v| (*v).clone());
        let (map, key) = match part {
            ("entry", key) => (entries_mut(&mut restored), *key),
            (name, _) => (root(&mut restored), *name),
        };
        match value {
            Some(v) => map.insert(key.to_string(), v),
            None => map.remove(key),
        };
    }
    Ok(restored)
}

/// `undo_edit`: the characters an edit changed get their earlier state back; the others keep what was
/// recorded since.
pub fn undo_edit(path: &Path, before: &Value, after: &Value) -> Result<Value, UndoProblem> {
    let _guard = guard(path, &TRACKER_LOCK);
    let current = read_tracker(path).ok_or(UndoProblem::Unreadable)?;
    let mut restored = restore_parts(&current, before, after)?;
    write_tracker(path, &mut restored).map_err(|_| UndoProblem::Unreadable)?;
    Ok(restored)
}

// ─── Cells and labels ───────────────────────────────────────────────────────────────────────────

fn strip_quotes(text: &str) -> &str {
    let quote = |c: char| QUOTES.contains(c);
    let mut text = py_text::strip(text);
    while let Some(inner) = text.strip_prefix(quote).and_then(|t| t.strip_suffix(quote)) {
        text = py_text::strip(inner);
    }
    py_text::strip(text.trim_matches(quote))
}

/// `"도현: Older Brother; 하린: Best Friend"` -> `[("도현", "Older Brother"), ("하린", "Best Friend")]`.
pub fn parse_relations_cell(text: &str) -> Vec<(String, String)> {
    let text = text.replace('；', ";").replace('：', ":");
    let mut pieces: Vec<&str> = Vec::new();
    for chunk in strip_quotes(&text).split([';', '\n', '\r']).filter(|c| !c.is_empty()) {
        if chunk.matches(':').count() > 1 {
            // "A: Father, B: Mother": commas between the items
            pieces.extend(chunk.split([',', '，', '、']));
        } else {
            pieces.push(chunk);
        }
    }
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    for piece in pieces {
        let Some((target, label)) = strip_quotes(piece).split_once(':') else { continue };
        let target = strip_quotes(target);
        let label = py_text::strip(strip_quotes(label).trim_end_matches(['.', '。']));
        if target.is_empty()
            || label.is_empty()
            || label.contains(':')
            || target.chars().count() > MAX_NAME_CHARS
            || label.chars().count() > MAX_LABEL_CHARS
            || label.split(py_text::is_space).filter(|w| !w.is_empty()).count() > MAX_LABEL_WORDS
        {
            continue;
        }
        if seen.insert(tracker_key(target)) {
            found.push((target.to_string(), label.to_string()));
        }
    }
    found
}

fn folded(label: &str) -> String {
    py_text::casefold(&py_text::nfkc(label))
}

/// `_label_key`: letters and digits only, or the label itself when it has none.
pub(crate) fn label_key(label: &str) -> String {
    let folded = folded(label);
    let key: String = folded.chars().filter(|c| py_text::is_alnum(*c)).collect();
    if key.is_empty() {
        py_text::strip(&folded).to_string()
    } else {
        key
    }
}

fn field_key(record: &Value, field: &str) -> String {
    label_key(&text(record.get(field)))
}

pub fn is_filler_label(label: &str) -> bool {
    let key = label_key(label);
    FILLER_LABELS.iter().any(|f| label_key(f) == key)
}

/// A label that makes a row another name of the character it names.
pub fn is_alias_label(label: &str) -> bool {
    SAME_CHARACTER_LABELS.contains(&one_line(&folded(label)).as_str())
}

fn label_words(label: &str) -> Vec<String> {
    folded(label)
        .split(|c: char| !(py_text::is_alnum(c) || c == '_'))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn differs_by_qualifier(a: &str, b: &str, ka: &str, kb: &str) -> bool {
    let (wa, wb) = (label_words(a), label_words(b));
    let (short, long) = if wb.len() < wa.len() { (wb, wa) } else { (wa, wb) };
    if short.len() < long.len() {
        let mut extra = long.clone();
        for word in &short {
            if let Some(at) = extra.iter().position(|w| w == word) {
                extra.remove(at);
            }
        }
        if extra.len() == long.len() - short.len() && extra.iter().all(|w| QUALIFIERS.contains(&w.as_str())) {
            return true;
        }
    }
    let (short, long) = if kb.chars().count() < ka.chars().count() { (kb, ka) } else { (ka, kb) };
    long.strip_suffix(short).is_some_and(|front| QUALIFIERS.contains(&front))
}

/// The same relationship written another way (Older sister / Older Sister).
pub fn labels_equivalent(a: &str, b: &str) -> bool {
    let (ka, kb) = (label_key(a), label_key(b));
    if ka == kb {
        return true;
    }
    if ka.is_empty() || kb.is_empty() || differs_by_qualifier(a, b, &ka, &kb) {
        return false;
    }
    let (ca, cb): (Vec<char>, Vec<char>) = (ka.chars().collect(), kb.chars().collect());
    sequence_ratio(&ca, &cb) >= LABEL_SIMILARITY
}

/// `difflib.SequenceMatcher(None, a, b).ratio()`.
pub(crate) fn sequence_ratio(a: &[char], b: &[char]) -> f64 {
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (j, c) in b.iter().enumerate() {
        b2j.entry(*c).or_default().push(j);
    }
    if b.len() >= 200 {
        let popular = b.len() / 100 + 1;
        b2j.retain(|_, at| at.len() <= popular);
    }
    let longest = |alo: usize, ahi: usize, blo: usize, bhi: usize| {
        let (mut i0, mut j0, mut size) = (alo, blo, 0usize);
        let mut lengths: HashMap<usize, usize> = HashMap::new();
        for i in alo..ahi {
            let mut next: HashMap<usize, usize> = HashMap::new();
            for &j in b2j.get(&a[i]).into_iter().flatten().filter(|j| (blo..bhi).contains(*j)) {
                let k = 1 + j.checked_sub(1).and_then(|p| lengths.get(&p)).copied().unwrap_or(0);
                next.insert(j, k);
                if k > size {
                    (i0, j0, size) = (i + 1 - k, j + 1 - k, k);
                }
            }
            lengths = next;
        }
        while i0 > alo && j0 > blo && a[i0 - 1] == b[j0 - 1] {
            (i0, j0, size) = (i0 - 1, j0 - 1, size + 1);
        }
        while i0 + size < ahi && j0 + size < bhi && a[i0 + size] == b[j0 + size] {
            size += 1;
        }
        (i0, j0, size)
    };
    let mut matched = 0usize;
    let mut queue = vec![(0usize, a.len(), 0usize, b.len())];
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = longest(alo, ahi, blo, bhi);
        if k > 0 {
            matched += k;
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    2.0 * matched as f64 / total as f64
}

// ─── Putting a tracker in order ─────────────────────────────────────────────────────────────────

/// `_chapter_signature`.
pub(crate) fn chapter_signature(record: &Value) -> (String, String) {
    (py_str(record.get("chapter_num")), text(record.get("chapter_file")))
}

fn wording_of(occurrence: &Value) -> String {
    let wording = text(occurrence.get("wording"));
    if wording.is_empty() { text(occurrence.get("label")) } else { wording }
}

/// A record the reader skips: one stray chapter, or a label written in the wrong direction.
pub(crate) fn is_noise(occurrence: &Value) -> bool {
    truthy(occurrence.get("blip")) || truthy(occurrence.get("flip"))
}

/// The occurrences in chapter order, one wording per label (the first), one record per label and
/// chapter; one chapter of a label between two runs of another is marked as a blip.
fn normalize_relation(rel: &mut Object) {
    let mut occurrences: Vec<Value> = list(rel.get("occurrences"))
        .iter()
        .filter(|o| {
            let label = text(o.get("label"));
            let label = if label.is_empty() { text(o.get("wording")) } else { label };
            o.is_object() && !py_text::strip(&label).is_empty()
        })
        .cloned()
        .collect();
    occurrences.sort_by_cached_key(|o| (ChapterKey::of(o), wording_of(o)));

    let mut labels: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    occurrences.retain_mut(|o| {
        let wording = py_text::strip(&wording_of(o)).to_string();
        let label = match labels.iter().find(|l| labels_equivalent(&wording, l)) {
            Some(label) => label.clone(),
            None => {
                labels.push(wording.clone());
                wording.clone()
            }
        };
        let signature = (label_key(&label), chapter_signature(o));
        let map = o.as_object_mut().expect("object");
        if wording == label {
            map.remove("wording");
        } else {
            map.insert("wording".into(), json!(wording));
        }
        map.insert("label".into(), json!(label));
        map.remove("blip");
        map.remove("flip");
        seen.insert(signature)
    });

    let mut chapters: Vec<((String, String), String)> = Vec::new();
    for o in &occurrences {
        let (signature, label) = (chapter_signature(o), text(o.get("label")));
        match chapters.last_mut() {
            Some(last) if last.0 == signature => last.1 = label,
            _ => chapters.push((signature, label)),
        }
    }
    let mut runs: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for (signature, label) in chapters {
        match runs.last_mut() {
            Some(run) if run.0 == label => run.1.push(signature),
            _ => runs.push((label, vec![signature])),
        }
    }
    let blips: HashSet<(&(String, String), &String)> = runs
        .windows(3)
        .filter(|w| w[1].1.len() == 1 && w[0].0 == w[2].0 && w[0].0 != w[1].0)
        .map(|w| (&w[1].1[0], &w[1].0))
        .collect();
    for o in &mut occurrences {
        if blips.contains(&(&chapter_signature(o), &text(o.get("label")))) {
            o["blip"] = json!(true);
        }
    }
    rel.insert("occurrences".into(), Value::Array(occurrences));
}

/// The label an edge had in the most chapters, and its first one.
fn main_labels(rel: &Value) -> Option<(String, String)> {
    let mut chapters: Vec<(String, HashSet<(String, String)>)> = Vec::new();
    for o in list(rel.get("occurrences")) {
        let label = text(o.get("label"));
        if label.is_empty() || truthy(o.get("blip")) {
            continue;
        }
        match chapters.iter_mut().find(|(l, _)| *l == label) {
            Some((_, found)) => {
                found.insert(chapter_signature(o));
            }
            None => chapters.push((label, HashSet::from([chapter_signature(o)]))),
        }
    }
    // of several, max_by_key keeps the last: the reversed list gives the earliest
    let usual = chapters.iter().rev().max_by_key(|(_, found)| found.len())?.0.clone();
    Some((usual, chapters[0].0.clone()))
}

/// Marks a label that is the other direction's usual one: the AI wrote it the wrong way round.
fn mark_flips(entries: &mut Object) {
    let mut mains: HashMap<(String, String), (String, String)> = HashMap::new();
    for (key, item) in entries.iter() {
        for (target, rel) in relations_of(item) {
            if let Some(labels) = main_labels(rel) {
                mains.insert((key.clone(), target.clone()), labels);
            }
        }
    }
    for ((key, target), own) in &mains {
        let Some(reverse) = mains.get(&(target.clone(), key.clone())) else { continue };
        let shared = [&own.0, &own.1].iter().any(|a| [&reverse.0, &reverse.1].iter().any(|b| labels_equivalent(a, b)));
        if shared {
            continue;
        }
        let occurrences = entries[key]["relations"][target].get_mut("occurrences").and_then(Value::as_array_mut);
        for o in occurrences.into_iter().flatten() {
            let label = text(o.get("label"));
            if !label.is_empty()
                && !truthy(o.get("blip"))
                && !labels_equivalent(&label, &own.0)
                && labels_equivalent(&label, &reverse.0)
            {
                o["flip"] = json!(true);
            }
        }
    }
}

fn compute_changes(rel: &mut Object) {
    let mut changes = Vec::new();
    let mut previous: Option<&Value> = None;
    for o in list(rel.get("occurrences")).iter().filter(|o| !is_noise(o)) {
        let label = &o["label"];
        if previous.is_some_and(|p| p != label) {
            changes.push(json!({
                "from": previous,
                "to": label,
                "chapter_index": o.get("chapter_index"),
                "chapter_num": o.get("chapter_num"),
                "chapter_file": o.get("chapter_file").cloned().unwrap_or(json!("")),
            }));
        }
        previous = Some(label);
    }
    rel.insert("changes".into(), Value::Array(changes));
}

/// One description per chapter, in chapter order; the key goes when there are none.
fn normalize_descriptions(item: &mut Object) {
    let mut kept: Vec<Value> = Vec::new();
    for d in list(item.get("descriptions")).iter().filter(|d| !py_text::strip(&text(d.get("text"))).is_empty()) {
        // a later record of a chapter wins
        match kept.iter_mut().find(|k| chapter_signature(k) == chapter_signature(d)) {
            Some(k) => *k = d.clone(),
            None => kept.push(d.clone()),
        }
    }
    kept.sort_by_cached_key(ChapterKey::of);
    if kept.is_empty() {
        item.remove("descriptions");
    } else {
        item.insert("descriptions".into(), Value::Array(kept));
    }
}

/// `normalize_tracker`.
pub fn normalize_tracker(tracker: &mut Value) {
    root(tracker).entry("version").or_insert(json!(TRACKER_VERSION));
    let entries = entries_mut(tracker);
    for item in entries.values_mut().filter_map(Value::as_object_mut) {
        item.entry("aliases").or_insert_with(|| json!([]));
        normalize_descriptions(item);
        for rel in object_in(item, "relations").values_mut().filter_map(Value::as_object_mut) {
            normalize_relation(rel);
        }
    }
    mark_flips(entries);
    for item in entries.values_mut().filter_map(Value::as_object_mut) {
        for rel in object_in(item, "relations").values_mut().filter_map(Value::as_object_mut) {
            compute_changes(rel);
        }
    }
}

/// `_finish`: in order, without empty edit lists and a view that is the default one.
fn finish(tracker: &mut Value) {
    normalize_tracker(tracker);
    if let Some(edits) = tracker.get_mut(EDITS_KEY) {
        if let Some(edits) = edits.as_object_mut() {
            edits.retain(|_, v| truthy(Some(v)));
        }
        if !edits.is_object() || !truthy(Some(edits)) {
            root(tracker).remove(EDITS_KEY);
        }
    }
    if tracker.get(VIEW_KEY).is_some() && view_settings(tracker) == Default::default() {
        root(tracker).remove(VIEW_KEY);
    }
}

// ─── Recording a chapter ────────────────────────────────────────────────────────────────────────

/// One row of an AI answer: its names and its relations and description columns.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RelationRow {
    pub raw_name: String,
    pub translated_name: String,
    /// The entry type; a description is kept for a character, or for a name that has a relation.
    pub kind: String,
    pub relations: String,
    pub description: String,
}

/// The chapter a row was found in: its place in the book, its number and its file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RecordChapter {
    pub index: Value,
    pub num: Value,
    pub file: String,
}

/// What recording a chapter did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RecordStats {
    /// Relations seen for the first time.
    pub new: usize,
    /// `{raw_name, target_raw, from, to, chapter_num, chapter_file}` of each label that changed.
    pub changes: Vec<Value>,
    /// Relation records added.
    pub pairs: usize,
    pub descriptions: usize,
    /// Rows linked as another name of a character (glossary refinement).
    pub same_character: usize,
}

fn entry_description(row: &RelationRow) -> String {
    let line = one_line(&row.description);
    if line.chars().count() <= MAX_DESCRIPTION_CHARS {
        return line;
    }
    let cut: String = line.chars().take(MAX_DESCRIPTION_CHARS - 1).collect();
    format!("{}…", cut.trim_end_matches(py_text::is_space))
}

fn new_entry(raw: &str, translated: &str) -> Value {
    json!({"raw_name": raw, "translated_name": translated, "aliases": [], "relations": {}})
}

fn new_relation(raw: &str, translated: &str) -> Value {
    json!({"target_raw": raw, "target_translated": translated, "occurrences": [], "changes": []})
}

/// Every label change of a tracker, in its order: `(entry, target, change)`.
fn all_changes(tracker: &Value) -> Vec<(&String, &Value, &String, &Value, &Value)> {
    let mut out = Vec::new();
    for (key, item) in ordered(tracker.get("entries")) {
        for (target, rel) in ordered(item.get("relations")) {
            out.extend(list(rel.get("changes")).iter().map(|c| (key, item, target, rel, c)));
        }
    }
    out
}

fn change_signature(key: &str, target: &str, change: &Value) -> [String; 6] {
    let of = |f: &str| py_str(change.get(f));
    [key.into(), target.into(), of("from"), of("to"), of("chapter_num"), text(change.get("chapter_file"))]
}

/// The translated name a relation shows for its target: its own, else the target's entry's.
pub(crate) fn target_translated(rel: Option<&Value>, target_item: Option<&Value>) -> String {
    let own = text(rel.and_then(|r| r.get("target_translated")));
    if own.is_empty() {
        text(target_item.and_then(|i| i.get("translated_name")))
    } else {
        own
    }
}

fn fill(map: &mut Object, field: &str, value: Option<&String>) {
    if let Some(value) = value.filter(|v| !v.is_empty()) {
        if !truthy(map.get(field)) {
            map.insert(field.into(), json!(value));
        }
    }
}

/// `record_relations`: one chapter's rows. The user's corrections and ignores are applied.
pub fn record_relations(
    tracker: &mut Value,
    rows: &[RelationRow],
    chapter: &RecordChapter,
    source_path: Option<&str>,
    glossary_path: Option<&str>,
) -> RecordStats {
    let mut stats = RecordStats::default();
    let map = root(tracker);
    for (key, value) in [("source_path", source_path), ("glossary_path", glossary_path)] {
        if let Some(value) = value.filter(|v| !v.is_empty()) {
            map.insert(key.into(), json!(value));
        }
    }
    entries_mut(tracker);
    let before: HashSet<[String; 6]> =
        all_changes(tracker).into_iter().map(|(k, _, t, _, c)| change_signature(k, t, c)).collect();
    let edits = tracker.get(EDITS_KEY).cloned().unwrap_or(Value::Null);
    let file = basename(&chapter.file);
    let file_json = json!(file);

    let mut translated: HashMap<String, String> = HashMap::new();
    for row in rows {
        let (raw, name) = (py_text::strip(&row.raw_name), py_text::strip(&row.translated_name));
        if !raw.is_empty() && !name.is_empty() {
            translated.entry(tracker_key(raw)).or_insert_with(|| name.to_string());
        }
    }

    for row in rows {
        let raw = py_text::strip(&row.raw_name);
        if raw.is_empty() || py_text::strip(&row.relations).is_empty() {
            continue;
        }
        let target = tracker_key(raw);
        for (other_raw, label) in parse_relations_cell(&row.relations) {
            // On X's row, "Y: what X is to Y": filed on Y's entry with X as the target.
            let key = tracker_key(&other_raw);
            if key.is_empty() || key == target || is_filler_label(&label) {
                continue;
            }
            let Some(label) = edit_verdict(&edits, &key, &target, &label, Some(&chapter.num), Some(&file_json)) else {
                continue;
            };
            let known = target_translated(None, tracker["entries"].get(&target));
            let entries = entries_mut(tracker);
            let own = translated.get(&key);
            if !entries.get(&key).is_some_and(Value::is_object) {
                entries.insert(key.clone(), new_entry(&other_raw, own.map(String::as_str).unwrap_or("")));
            }
            let item = entries[&key].as_object_mut().expect("object");
            fill(item, "translated_name", own);
            let relations = object_in(item, "relations");
            if !relations.get(&target).is_some_and(Value::is_object) {
                relations.insert(target.clone(), new_relation(raw, translated.get(&target).unwrap_or(&known)));
                stats.new += 1;
            }
            let rel = relations[&target].as_object_mut().expect("object");
            fill(rel, "target_translated", translated.get(&target));
            list_in(rel, "occurrences").push(json!({
                "label": label,
                "chapter_index": chapter.index,
                "chapter_num": chapter.num,
                "chapter_file": file,
            }));
            stats.pairs += 1;
        }
    }

    // The description each character was given in this chapter: the diagram shows the one of the
    // chapter it looks at. The glossary still holds its own single description.
    let involved: HashSet<String> = entries_of(tracker)
        .into_iter()
        .flatten()
        .flat_map(|(key, item)| std::iter::once(key.clone()).chain(relations_of(item).map(|(t, _)| t.clone())))
        .collect();
    for row in rows {
        let (raw, description) = (py_text::strip(&row.raw_name), entry_description(row));
        let key = tracker_key(raw);
        if raw.is_empty()
            || description.is_empty()
            || (!involved.contains(&key) && py_text::casefold(py_text::strip(&row.kind)) != "character")
            || description_blocked(&edits, tracker["entries"].get(&key), &key, &chapter.num, &file_json)
        {
            continue;
        }
        let entries = entries_mut(tracker);
        if !entries.get(&key).is_some_and(Value::is_object) {
            entries.insert(key.clone(), new_entry(raw, ""));
        }
        let item = entries[&key].as_object_mut().expect("object");
        fill(item, "translated_name", translated.get(&key));
        let descriptions = list_in(item, "descriptions");
        let signature = (py_str(Some(&chapter.num)), file.clone());
        if descriptions.iter().any(|d| chapter_signature(d) == signature && text(d.get("text")) == description) {
            continue;
        }
        descriptions.push(json!({
            "text": description,
            "chapter_index": chapter.index,
            "chapter_num": chapter.num,
            "chapter_file": file,
        }));
        stats.descriptions += 1;
    }

    normalize_tracker(tracker);
    for (key, item, target, rel, change) in all_changes(tracker) {
        if before.contains(&change_signature(key, target, change)) {
            continue;
        }
        stats.changes.push(json!({
            "raw_name": item.get("raw_name").cloned().unwrap_or(json!(key)),
            "target_raw": rel.get("target_raw").cloned().unwrap_or(json!(target)),
            "from": change["from"],
            "to": change["to"],
            "chapter_num": change["chapter_num"],
            "chapter_file": change["chapter_file"],
        }));
    }
    stats
}

/// The rows of one chapter of a request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RecordBatch {
    pub chapter: RecordChapter,
    pub rows: Vec<RelationRow>,
}

/// One chapter of a request: where it is, and its text as the AI got it.
#[derive(Debug, Clone, Default)]
pub struct ChapterUnit<'a> {
    pub chapter: RecordChapter,
    pub text: &'a str,
}

/// `record_relations_for_chapters`, the filing: each relation goes to the first chapter that shows
/// both names, else the first with the row's own name, else to `fallback`; a description to the first
/// chapter with the name. `fallback` is an index into `units`.
pub fn bucket_by_chapter(rows: &[RelationRow], units: &[ChapterUnit], fallback: usize) -> Vec<RecordBatch> {
    let mut buckets: Vec<Vec<RelationRow>> = vec![Vec::new(); units.len()];
    if units.is_empty() {
        return Vec::new();
    }
    let first = |test: &dyn Fn(&str) -> bool| units.iter().position(|u| test(u.text));
    for row in rows.iter().filter(|r| !py_text::strip(&r.relations).is_empty()) {
        let raw = py_text::strip(&row.raw_name);
        if raw.is_empty() {
            continue;
        }
        let own = first(&|t| t.contains(raw)).unwrap_or(fallback);
        let mut parts: Vec<(usize, Vec<String>)> = Vec::new();
        for (target, label) in parse_relations_cell(&row.relations) {
            let at = first(&|t| t.contains(raw) && t.contains(&target)).unwrap_or(own);
            let item = format!("{target}: {label}");
            match parts.iter_mut().find(|(i, _)| *i == at) {
                Some((_, items)) => items.push(item),
                None => parts.push((at, vec![item])),
            }
        }
        for (at, items) in parts {
            buckets[at].push(RelationRow {
                raw_name: raw.into(),
                translated_name: row.translated_name.clone(),
                relations: items.join("; "),
                ..Default::default()
            });
        }
    }
    for row in rows.iter().filter(|r| !py_text::strip(&r.description).is_empty()) {
        let raw = py_text::strip(&row.raw_name);
        if !raw.is_empty() {
            let at = first(&|t| t.contains(raw)).unwrap_or(fallback);
            buckets[at].push(RelationRow { relations: String::new(), ..row.clone() });
        }
    }
    let names: Vec<RelationRow> = rows
        .iter()
        .filter(|r| !r.raw_name.is_empty())
        .map(|r| RelationRow {
            raw_name: r.raw_name.clone(),
            translated_name: r.translated_name.clone(),
            ..Default::default()
        })
        .collect();
    units
        .iter()
        .zip(buckets)
        .filter(|(_, rows)| !rows.is_empty())
        .map(|(unit, mut rows)| {
            rows.extend(names.iter().cloned());
            RecordBatch { chapter: unit.chapter.clone(), rows }
        })
        .collect()
}

/// `_relations_tracker_log_line`: "🔗 Relations tracker: Ch. 40 +3 new, 1 changed (...)".
pub fn record_log_line(stats: &RecordStats, chapter: &Value) -> Option<String> {
    let mut parts = Vec::new();
    if stats.new > 0 {
        parts.push(format!("+{} new", stats.new));
    }
    if !stats.changes.is_empty() {
        parts.push(format!("{} changed", stats.changes.len()));
    }
    if parts.is_empty() {
        return None;
    }
    let chapter = num(Some(chapter)).map(|n| n.to_string()).unwrap_or_else(|| py_str(Some(chapter)));
    let mut line = format!("🔗 Relations tracker: Ch. {chapter} {}", parts.join(", "));
    if !stats.changes.is_empty() {
        let of = |c: &Value, f: &str| py_str(c.get(f));
        let shown: Vec<String> = stats
            .changes
            .iter()
            .take(3)
            .map(|c| format!("{} → {}: {} → {}", of(c, "raw_name"), of(c, "target_raw"), of(c, "from"), of(c, "to")))
            .collect();
        let more = stats.changes.len().saturating_sub(3);
        let more = if more > 0 { format!("; +{more} more") } else { String::new() };
        line.push_str(&format!(" ({}{more})", shown.join("; ")));
    }
    Some(line)
}

/// `_record_relations_batches`: the chapters of one answer in the glossary's tracker file, with the
/// log lines to show. Descriptions alone are only kept once there is a tracker.
pub fn record_batches(glossary_path: &Path, source_path: &str, batches: &[RecordBatch]) -> Result<Vec<String>, String> {
    let path = tracker_path_for_glossary(glossary_path);
    let rows = || batches.iter().flat_map(|b| &b.rows);
    let filled = |s: &str| !py_text::strip(s).is_empty();
    if !rows().any(|r| filled(&r.relations)) && !(path.exists() && rows().any(|r| filled(&r.description))) {
        return Ok(Vec::new());
    }
    let _guard = guard(&path, &TRACKER_LOCK);
    let mut tracker = load_tracker(&path);
    let glossary = glossary_path.to_string_lossy();
    let mut recorded = 0;
    let mut lines = Vec::new();
    for batch in batches {
        let stats = record_relations(&mut tracker, &batch.rows, &batch.chapter, Some(source_path), Some(&glossary));
        recorded += stats.pairs + stats.descriptions;
        lines.extend(record_log_line(&stats, &batch.chapter.num));
    }
    if recorded > 0 {
        write_tracker(&path, &mut tracker)?;
    }
    Ok(lines)
}

/// One answer row's cells; a comma inside "double quotes" does not split.
fn split_row_cells(line: &str, sep: char) -> Vec<String> {
    if sep != ',' || !line.contains('"') || line.matches('"').count() % 2 == 1 {
        return line.split(sep).map(str::to_string).collect();
    }
    let mut cells = vec![String::new()];
    let mut quoted = false;
    for c in line.chars() {
        quoted ^= c == '"';
        if c == sep && !quoted {
            cells.push(String::new());
        } else if let Some(last) = cells.last_mut() {
            last.push(c);
        }
    }
    cells
}

/// `_detach_relations_cells`: take the relations cell off each row of a Minimal answer. Returns the
/// answer without it and the rows that had one.
///
/// A header in the answer decides which column it is; otherwise the prompt's `columns` do, with the
/// relations as one extra last column unless they list it. A cell counts when it reads as relations
/// (or is empty) and the row has one cell more than the other columns, or when it is the last cell
/// and every name in it is a raw name of the answer or of the glossary (`known`, tracker keys).
pub fn detach_relations_cells(
    lines: &[&str],
    sep: char,
    columns: &[String],
    field: &str,
    known: impl IntoIterator<Item = String>,
) -> (Vec<String>, Vec<RelationRow>) {
    let fold = |s: &str| py_text::casefold(py_text::strip(s));
    let unquote = |s: &str| py_text::strip(py_text::strip(s).trim_matches('"')).to_string();
    let field = fold(field);
    let position = |cells: &[String]| cells.iter().position(|c| *c == field);
    let columns: Vec<String> = columns.iter().map(|c| fold(c)).collect();
    let mut expected = columns.len() - usize::from(position(&columns).is_some());
    let mut at = position(&columns).unwrap_or(expected);
    let mut header_has_field = false;
    let header = lines.iter().position(|l| {
        let low = l.to_lowercase();
        low.contains("type") && low.contains("raw_name")
    });
    if let Some(line) = header {
        let named: Vec<String> = lines[line].split(sep).map(fold).filter(|c| !c.is_empty()).collect();
        header_has_field = position(&named).is_some();
        expected = named.len() - usize::from(header_has_field);
        at = position(&named).unwrap_or(expected);
    }
    let mut known: HashSet<String> = known.into_iter().collect();
    let rows: Vec<Vec<String>> = lines.iter().map(|l| split_row_cells(l, sep)).collect();
    for (i, cells) in rows.iter().enumerate() {
        if let Some(raw) = cells.get(1).filter(|_| Some(i) != header) {
            known.insert(tracker_key(py_text::strip(raw).trim_matches('"')));
        }
    }
    let reads = |cell: &str| unquote(cell).is_empty() || !parse_relations_cell(cell).is_empty();
    let (mut out, mut found) = (Vec::new(), Vec::new());
    for (i, mut cells) in rows.into_iter().enumerate() {
        if Some(i) == header {
            let kept = lines[i].split(sep).filter(|c| !header_has_field || fold(c) != field);
            out.push(kept.collect::<Vec<_>>().join(&sep.to_string()));
            continue;
        }
        let n = cells.len();
        let take = if n < 3 {
            None
        } else if header_has_field {
            if at == expected && n > expected {
                Some(n - 1).filter(|last| reads(&cells[*last]))
            } else {
                Some(at).filter(|at| *at < n)
            }
        } else if n == expected + 1 && at < n {
            Some(at).filter(|at| reads(&cells[*at]))
        } else if n > 3 {
            let pairs = parse_relations_cell(&cells[n - 1]);
            Some(n - 1).filter(|_| !pairs.is_empty() && pairs.iter().all(|(t, _)| known.contains(&tracker_key(t))))
        } else {
            None
        };
        let Some(take) = take else {
            out.push(lines[i].to_string());
            continue;
        };
        let cell = unquote(&cells.remove(take));
        if !cell.is_empty() {
            found.push(RelationRow {
                raw_name: cells.get(1).map(|c| py_text::strip(c).trim_matches('"').to_string()).unwrap_or_default(),
                translated_name: cells.get(2).map(|c| py_text::strip(c).trim_matches('"').to_string()).unwrap_or_default(),
                relations: cell,
                ..Default::default()
            });
        }
        out.push(cells.join(&sep.to_string()));
    }
    (out, found)
}

// ─── Following the glossary ─────────────────────────────────────────────────────────────────────

/// One glossary row, for [`sync_with_glossary`] and the reading side.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GlossaryName {
    pub raw_name: String,
    pub translated_name: String,
    pub kind: String,
    pub gender: String,
    pub description: String,
}

impl From<&crate::glossary::GlossaryTerm> for GlossaryName {
    fn from(t: &crate::glossary::GlossaryTerm) -> Self {
        Self {
            raw_name: t.source.clone(),
            translated_name: t.translation.clone(),
            kind: t.category.clone(),
            gender: t.gender.clone(),
            description: t.note.clone(),
        }
    }
}

/// Glossary keys by a form of the name, and by a word of a longer name.
#[derive(Default)]
struct Canonical {
    names: HashMap<String, (String, String)>,
    stripped: HashMap<String, String>,
    translated: HashMap<String, String>,
    word_raw: HashMap<String, HashSet<String>>,
    word_translated: HashMap<String, HashSet<String>>,
}

fn nfc_fold(name: &str) -> String {
    py_text::nfc_casefold(py_text::strip(name))
}

fn name_words(name: &str) -> Vec<&str> {
    name.split(|c: char| py_text::is_space(c) || c == '·' || c == '・').filter(|w| !w.is_empty()).collect()
}

/// `_relations_name_key`: the name as the deduplication compares it.
fn dedup_name(raw: &str) -> String {
    nfc_fold(&crate::glossary_dedup::remove_honorifics(raw))
}

impl Canonical {
    fn new(glossary: &[GlossaryName]) -> Self {
        let mut out = Self::default();
        for row in glossary {
            let (raw, translated) = (py_text::strip(&row.raw_name), py_text::strip(&row.translated_name));
            let key = tracker_key(raw);
            if raw.is_empty() || out.names.contains_key(&key) {
                continue;
            }
            out.names.insert(key.clone(), (raw.into(), translated.into()));
            let stripped = dedup_name(raw);
            if !stripped.is_empty() {
                out.stripped.entry(stripped).or_insert_with(|| key.clone());
            }
            if !translated.is_empty() {
                out.translated.entry(nfc_fold(translated)).or_insert_with(|| key.clone());
            }
            let kind = if row.kind.is_empty() { "character" } else { &row.kind };
            if py_text::casefold(py_text::strip(kind)) == "character" {
                for (name, index) in [(raw, &mut out.word_raw), (translated, &mut out.word_translated)] {
                    let words = name_words(name);
                    if words.len() > 1 {
                        for word in words {
                            index.entry(nfc_fold(word)).or_default().insert(key.clone());
                        }
                    }
                }
            }
        }
        out
    }

    /// The glossary's key for a tracker name: its own, the one it was merged into, or the one longer
    /// character name it is a word of.
    fn resolve(&self, key: &str, raw: &str, translated: &str) -> Option<String> {
        if self.names.contains_key(key) {
            return Some(key.to_string());
        }
        let stripped = dedup_name(raw);
        if let Some(k) = self.stripped.get(&stripped).or_else(|| {
            Some(nfc_fold(translated)).filter(|_| !translated.is_empty()).and_then(|t| self.translated.get(&t))
        }) {
            return Some(k.clone());
        }
        let by_word = |name: &str, index: &HashMap<String, HashSet<String>>| {
            let keys = (name_words(name).len() == 1).then(|| index.get(&nfc_fold(name))).flatten()?;
            (keys.len() == 1).then(|| keys.iter().next().cloned()).flatten()
        };
        by_word(raw, &self.word_raw)
            .or_else(|| by_word(&stripped, &self.word_raw))
            .or_else(|| by_word(translated, &self.word_translated))
    }
}

fn merge_relation(target: &mut Object, source: &Value) {
    if source.get(SAME_CHARACTER_KEY) == Some(&Value::Bool(true)) {
        target.insert(SAME_CHARACTER_KEY.into(), json!(true));
    }
    let signature = |o: &Value| (field_key(o, "label"), chapter_signature(o));
    let occurrences = list_in(target, "occurrences");
    let mut known: HashSet<_> = occurrences.iter().map(signature).collect();
    for o in list(source.get("occurrences")).iter().filter(|o| o.is_object()) {
        if known.insert(signature(o)) {
            occurrences.push(o.clone());
        }
    }
}

fn add_aliases(target: &mut Object, names: &[String], own: &str) {
    let aliases = list_in(target, "aliases");
    for name in names.iter().map(|n| py_text::strip(n)).filter(|n| !n.is_empty() && tracker_key(n) != tracker_key(own)) {
        if !aliases.iter().any(|a| a.as_str() == Some(name)) {
            aliases.push(json!(name));
        }
    }
}

fn own_or(v: Option<&Value>, key: &str) -> String {
    let own = text(v);
    if own.is_empty() { key.to_string() } else { own }
}

/// `sync_tracker_with_glossary`: the tracker's names follow the glossary, and names the glossary
/// merged become one. Returns `{"rekeyed", "merged", "unlisted"}`.
pub fn sync_with_glossary(tracker: &mut Value, glossary: &[GlossaryName]) -> Value {
    let (mut moved_count, mut merged) = (0, 0);
    let mut unlisted: HashSet<String> = HashSet::new();
    let canonical = Canonical::new(glossary);
    if canonical.names.is_empty() || entries_of(tracker).is_none() {
        return json!({"rekeyed": 0, "merged": 0, "unlisted": 0});
    }
    let keys: Vec<String> = ordered(tracker.get("entries")).into_iter().map(|(k, _)| k.clone()).collect();
    let entries = entries_mut(tracker);
    let mut rekeyed: HashMap<String, String> = HashMap::new();

    for key in &keys {
        let Some(item) = entries.get(key).filter(|i| i.is_object() && !canonical.names.contains_key(key)) else {
            continue;
        };
        let raw = own_or(item.get("raw_name"), key);
        let Some(new_key) = canonical.resolve(key, &raw, &text(item.get("translated_name"))) else {
            if truthy(item.get("relations")) {
                unlisted.insert(key.clone());
            }
            continue;
        };
        let item = entries.remove(key).expect("entry");
        rekeyed.insert(key.clone(), new_key.clone());
        let (own_raw, own_translated) = &canonical.names[&new_key];
        if entries.get(&new_key).is_some_and(Value::is_object) {
            merged += 1;
        } else {
            entries.insert(new_key.clone(), new_entry(own_raw, own_translated));
            moved_count += 1;
        }
        let survivor = entries[&new_key].as_object_mut().expect("object");
        let names: Vec<String> =
            std::iter::once(raw).chain(list(item.get("aliases")).iter().map(|a| text(Some(a)))).collect();
        add_aliases(survivor, &names, own_raw);
        if truthy(item.get("descriptions")) {
            // the survivor's own description of a chapter wins: the later one does
            let all: Vec<Value> = [item.get("descriptions"), survivor.get("descriptions")]
                .into_iter()
                .flat_map(list)
                .filter(|d| d.is_object())
                .cloned()
                .collect();
            survivor.insert("descriptions".into(), Value::Array(all));
        }
        let relations = object_in(survivor, "relations");
        for (target, rel) in relations_of(&item).filter(|(t, _)| **t != new_key) {
            match relations.get_mut(target).and_then(Value::as_object_mut) {
                Some(known) => merge_relation(known, rel),
                None => {
                    relations.insert(target.clone(), rel.clone());
                }
            }
        }
    }

    let translated: HashMap<String, String> =
        entries.iter().map(|(k, i)| (k.clone(), text(i.get("translated_name")))).collect();
    for (key, item) in entries.iter_mut() {
        let targets: Vec<String> = ordered(item.get("relations")).into_iter().map(|(k, _)| k.clone()).collect();
        let Some(item) = item.as_object_mut() else { continue };
        if let Some((raw, name)) = canonical.names.get(key) {
            item.insert("raw_name".into(), json!(raw));
            if !name.is_empty() {
                item.insert("translated_name".into(), json!(name));
            }
        }
        let Some(relations) = item.get_mut("relations").and_then(Value::as_object_mut) else { continue };
        for target in targets {
            let Some(rel) = relations.get(&target).filter(|r| r.is_object()) else { continue };
            if canonical.names.contains_key(&target) {
                continue;
            }
            let raw = own_or(rel.get("target_raw"), &target);
            let mut name = text(rel.get("target_translated"));
            if name.is_empty() {
                name = translated.get(&target).cloned().unwrap_or_default();
            }
            let Some(new_target) = canonical.resolve(&target, &raw, &name) else {
                unlisted.insert(target);
                continue;
            };
            let mut rel = relations.remove(&target).expect("relation");
            rekeyed.insert(target, new_target.clone());
            if new_target == *key {
                continue;
            }
            let own = &canonical.names[&new_target].0;
            match relations.get_mut(&new_target).and_then(Value::as_object_mut) {
                Some(known) => {
                    merge_relation(known, &rel);
                    add_aliases(known, &[raw], own);
                    merged += 1;
                }
                None => {
                    add_aliases(rel.as_object_mut().expect("object"), &[raw], own);
                    relations.insert(new_target, rel);
                    moved_count += 1;
                }
            }
        }
        for (target, rel) in relations.iter_mut() {
            if let (Some((raw, name)), Some(rel)) = (canonical.names.get(target), rel.as_object_mut()) {
                rel.insert("target_raw".into(), json!(raw));
                if !name.is_empty() {
                    rel.insert("target_translated".into(), json!(name));
                }
            }
        }
    }
    if truthy(tracker.get(EDITS_KEY)) || tracker.get(VIEW_KEY).is_some() {
        rekey_edits(tracker, &rekeyed);
        apply_edits(tracker);
    }
    normalize_tracker(tracker);
    json!({"rekeyed": moved_count, "merged": merged, "unlisted": unlisted.len()})
}

/// `sync_relations_tracker_with_glossary`: the tracker file of a saved glossary, when there is one.
pub fn sync_file(glossary_path: &Path, glossary: &[GlossaryName]) -> Result<bool, String> {
    let path = tracker_path_for_glossary(glossary_path);
    if glossary.is_empty() || !path.exists() {
        return Ok(false);
    }
    let _guard = guard(&path, &TRACKER_LOCK);
    let Some(mut tracker) = read_tracker(&path) else { return Ok(false) };
    let before = tracker.clone();
    sync_with_glossary(&mut tracker, glossary);
    let changed = tracker != before;
    if changed {
        write_tracker(&path, &mut tracker)?;
    }
    Ok(changed)
}

// ─── Glossary refinement ────────────────────────────────────────────────────────────────────────

/// `refinement_cells`: the relations cell glossary refinement sends on each row, by tracker key: what
/// the tracker knows after its last chapter, as the extraction writes it.
pub fn refinement_cells(tracker: &Value) -> HashMap<String, String> {
    let mut cells: HashMap<String, Vec<String>> = HashMap::new();
    for (other_key, item) in ordered(tracker.get("entries")) {
        let other = clean_for_render(&own_or(item.get("raw_name"), other_key));
        for (key, rel) in relations_of(item) {
            let label = relation_state(rel, &Visible::Everything, "current").map(|s| clean_for_render(&s.label));
            if let Some(label) = label.filter(|l| !l.is_empty() && !other.is_empty() && key != other_key) {
                cells.entry(key.clone()).or_default().push(format!("{other}: {label}"));
            }
        }
    }
    cells.into_iter().map(|(k, parts)| (k, parts.join("; "))).collect()
}

/// `_first_chapter`: the earliest record of the names `keys` (None: of any name).
pub(crate) fn first_chapter<'a>(tracker: &'a Value, keys: Option<&str>) -> Option<&'a Value> {
    let wanted = |k: &str| keys.is_none_or(|key| key == k);
    entries_of(tracker)
        .into_iter()
        .flatten()
        .flat_map(|(key, item)| {
            let descriptions = list(item.get("descriptions")).iter().filter(move |_| wanted(key));
            let relations = relations_of(item)
                .filter(move |(target, _)| wanted(key) || wanted(target))
                .flat_map(|(_, rel)| list(rel.get("occurrences")));
            descriptions.chain(relations)
        })
        .filter(|r| r.is_object())
        .min_by_key(|r| ChapterKey::of(r))
}

/// `record_refinement_links`: the pairs a glossary refinement added. A pair the tracker has already
/// stays as the chapters recorded it. Each is filed at the first chapter the row's name was seen in
/// (else the other name's, else the tracker's first), and an alias label (Nickname, Title, ...) makes
/// the row another name of the character it names. An alias label on a pair the chapters recorded under
/// another label ("Alternate Self") links the two names too, unless the user unlinked them by hand.
pub fn record_refinement_links(tracker: &mut Value, rows: &[RelationRow], glossary_path: Option<&str>) -> RecordStats {
    let mut stats = RecordStats::default();
    entries_mut(tracker);
    let mut batches: Vec<(ChapterKey, RecordBatch)> = Vec::new();
    let mut aliases: Vec<(String, String)> = Vec::new();
    for row in rows {
        let raw = py_text::strip(&row.raw_name);
        let key = tracker_key(raw);
        if raw.is_empty() {
            continue;
        }
        for (other_raw, label) in parse_relations_cell(&row.relations) {
            let other = tracker_key(&other_raw);
            let known = tracker["entries"].get(&other).and_then(|i| i.get("relations")).and_then(|r| r.get(&key));
            if other.is_empty() || other == key || is_filler_label(&label) {
                continue;
            }
            if known.is_some() {
                if is_alias_label(&label) && may_link(tracker, &other, &key) {
                    aliases.push((other, key.clone()));
                }
                continue;
            }
            let chapter = first_chapter(tracker, Some(&key))
                .or_else(|| first_chapter(tracker, Some(&other)))
                .or_else(|| first_chapter(tracker, None))
                .cloned()
                .unwrap_or_else(|| json!({}));
            let at = ChapterKey::of(&chapter);
            let item = RelationRow {
                raw_name: raw.into(),
                translated_name: row.translated_name.clone(),
                relations: format!("{other_raw}: {label}"),
                ..Default::default()
            };
            match batches.iter_mut().find(|(k, _)| *k == at) {
                Some((_, batch)) => batch.rows.push(item),
                None => batches.push((
                    at,
                    RecordBatch {
                        chapter: RecordChapter {
                            index: chapter.get("chapter_index").cloned().unwrap_or(Value::Null),
                            num: chapter.get("chapter_num").cloned().unwrap_or(Value::Null),
                            file: text(chapter.get("chapter_file")),
                        },
                        rows: vec![item],
                    },
                )),
            }
            let unlinked = relation(tracker, &key, &other)
                .is_some_and(|r| r.get(SAME_CHARACTER_KEY) == Some(&Value::Bool(false)));
            if is_alias_label(&label) && !unlinked {
                aliases.push((other, key.clone()));
            }
        }
    }
    let names: Vec<RelationRow> = rows
        .iter()
        .map(|r| RelationRow {
            raw_name: r.raw_name.clone(),
            translated_name: r.translated_name.clone(),
            ..Default::default()
        })
        .collect();
    for (_, mut batch) in batches {
        batch.rows.extend(names.iter().cloned());
        let result = record_relations(tracker, &batch.rows, &batch.chapter, None, glossary_path);
        stats.new += result.new;
        stats.pairs += result.pairs;
        stats.changes.extend(result.changes);
    }
    for (main, alias) in aliases {
        if let Some(rel) = relation_mut(tracker, &main, &alias) {
            if !truthy(rel.get(SAME_CHARACTER_KEY)) {
                rel.insert(SAME_CHARACTER_KEY.into(), json!(true));
                stats.same_character += 1;
            }
        }
    }
    stats
}

/// The refinement cells of a glossary's tracker (empty when it has none).
pub fn refinement_cells_for_glossary(glossary_path: &Path) -> HashMap<String, String> {
    load_for_glossary(glossary_path).map(|t| refinement_cells(&t)).unwrap_or_default()
}

/// [`record_refinement_links`] in the glossary's tracker file; nothing when no row has a cell.
pub fn record_refinement_links_for_glossary(glossary_path: &Path, rows: &[RelationRow]) -> Result<RecordStats, String> {
    if !rows.iter().any(|r| !py_text::strip(&r.relations).is_empty()) {
        return Ok(RecordStats::default());
    }
    let path = tracker_path_for_glossary(glossary_path);
    let _guard = guard(&path, &TRACKER_LOCK);
    let mut tracker = read_tracker(&path).ok_or("The relations tracker could not be read")?;
    let stats = record_refinement_links(&mut tracker, rows, Some(&glossary_path.to_string_lossy()));
    if stats.pairs > 0 || stats.same_character > 0 {
        write_tracker(&path, &mut tracker)?;
    }
    Ok(stats)
}

// ─── One character under several names ──────────────────────────────────────────────────────────

pub(crate) fn is_same_character(rel: Option<&Value>) -> bool {
    rel.and_then(|r| r.get(SAME_CHARACTER_KEY)) == Some(&Value::Bool(true))
}

/// `(main key, alias key)` of every link, in the order of the tracker.
pub fn same_character_pairs(tracker: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (key, item) in ordered(tracker.get("entries")) {
        for (target, rel) in ordered(item.get("relations")) {
            if is_same_character(Some(rel)) && !key.is_empty() && !target.is_empty() && key != target {
                out.push((key.clone(), target.clone()));
            }
        }
    }
    out
}

/// One character under several names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterGroup {
    /// The main name's tracker key: the one that is never an alias; of several, the one with the most
    /// aliases, then the earliest.
    pub main: String,
    /// The other names' keys, by first chapter.
    pub aliases: Vec<String>,
}

/// `same_character_groups`: the names joined by links.
pub fn character_groups(tracker: &Value) -> Vec<CharacterGroup> {
    let pairs = same_character_pairs(tracker);
    let mut groups: Vec<BTreeSet<&str>> = Vec::new();
    for (main, alias) in &pairs {
        let (joined, mut rest): (Vec<_>, Vec<_>) =
            groups.into_iter().partition(|g| g.contains(main.as_str()) || g.contains(alias.as_str()));
        let mut group: BTreeSet<&str> = joined.into_iter().flatten().collect();
        group.extend([main.as_str(), alias.as_str()]);
        rest.push(group);
        groups = rest;
    }
    let is_alias: HashSet<&str> = pairs.iter().map(|(_, a)| a.as_str()).collect();
    let aliases_of = |key: &str| pairs.iter().filter(|(m, _)| m == key).count();
    let first = |key: &str| first_chapter(tracker, Some(key)).map(ChapterKey::of).unwrap_or_else(ChapterKey::last);
    let mut out: Vec<CharacterGroup> = groups
        .into_iter()
        .map(|group| {
            let mut mains: Vec<&str> = group.iter().copied().filter(|k| !is_alias.contains(k)).collect();
            if mains.is_empty() {
                mains = group.iter().copied().collect();
            }
            let main = mains
                .into_iter()
                .min_by_key(|k| (std::cmp::Reverse(aliases_of(k)), first(k), k.to_string()))
                .unwrap_or_default();
            let mut aliases: Vec<String> = group.iter().filter(|k| **k != main).map(|k| k.to_string()).collect();
            aliases.sort_by_cached_key(|k| (first(k), k.clone()));
            CharacterGroup { main: main.to_string(), aliases }
        })
        .collect();
    out.sort_by(|a, b| a.main.cmp(&b.main));
    out
}

/// `{alias key: main key}` for every linked name that is not its group's main.
pub fn alias_to_main(tracker: &Value) -> HashMap<String, String> {
    character_groups(tracker)
        .into_iter()
        .flat_map(|g| g.aliases.into_iter().map(move |a| (a, g.main.clone())).collect::<Vec<_>>())
        .collect()
}

/// Whether one of a relation's own labels already says "another name of" (Alias, Title, ...).
fn names_another_name(rel: &Value) -> bool {
    list(rel.get("occurrences")).iter().any(|o| is_alias_label(&text(o.get("label"))))
}

/// Whether refinement may link a pair the tracker already has: not when it is linked the other way round, nor
/// when it was unlinked by hand (a flag that is false, or an alias label without its flag).
fn may_link(tracker: &Value, main: &str, alias: &str) -> bool {
    let unlinked = [(main, alias), (alias, main)].iter().filter_map(|(a, b)| relation(tracker, a, b)).any(|rel| {
        rel.get(SAME_CHARACTER_KEY) == Some(&Value::Bool(false)) || names_another_name(rel)
    });
    !unlinked && !is_same_character(relation(tracker, alias, main))
}

/// Removes the link of `key` to `target`, and the relation when it was only that. A relation that stays under
/// another label keeps the flag as false, so the next refinement does not link the two again.
fn unflag(tracker: &mut Value, key: &str, target: &str) {
    let Some(relations) = relations_mut(tracker, key) else { return };
    let Some(rel) = relations.get_mut(target).and_then(Value::as_object_mut) else { return };
    rel.remove(SAME_CHARACTER_KEY);
    if !list(rel.get("occurrences")).iter().any(Value::is_object) {
        relations.remove(target);
    } else if !relations.get(target).is_some_and(names_another_name) {
        if let Some(rel) = relations.get_mut(target).and_then(Value::as_object_mut) {
            rel.insert(SAME_CHARACTER_KEY.into(), json!(false));
        }
    }
}

/// Two names of a hand edit. The translated names fill in what an entry it makes lacks.
#[derive(Debug, Clone, Default)]
pub struct Pair {
    pub a: String,
    pub b: String,
    pub a_translated: String,
    pub b_translated: String,
}

impl Pair {
    pub fn new(a: &str, b: &str) -> Self {
        Self { a: a.into(), b: b.into(), ..Default::default() }
    }

    /// The two tracker keys, None unless they are two names.
    fn keys(&self) -> Option<(String, String)> {
        let (a, b) = (tracker_key(&self.a), tracker_key(&self.b));
        (!a.is_empty() && !b.is_empty() && a != b).then_some((a, b))
    }

    fn reversed(&self) -> Self {
        Self {
            a: self.b.clone(),
            b: self.a.clone(),
            a_translated: self.b_translated.clone(),
            b_translated: self.a_translated.clone(),
        }
    }
}

/// `set_same_character`: `b` is another name of `a` (or no longer is). Linking makes the entries that
/// are missing and lifts what the user ignored about the two.
pub fn set_same_character(tracker: &mut Value, pair: &Pair, linked: bool) -> Value {
    let Some((main, alias)) = pair.keys() else { return json!({"changed": false}) };
    let mut changed = false;
    if linked {
        lift_names(tracker, &[&main, &alias]);
        lift_pair(tracker, &main, &alias);
        ensure_entry(tracker, &pair.b, &pair.b_translated);
        ensure_entry(tracker, &pair.a, &pair.a_translated);
        ensure_relation(tracker, &main, &pair.b, &pair.b_translated);
        if !is_same_character(relation(tracker, &main, &alias)) {
            relation_mut(tracker, &main, &alias).expect("relation").insert(SAME_CHARACTER_KEY.into(), json!(true));
            changed = true;
        }
        if is_same_character(relation(tracker, &alias, &main)) {
            unflag(tracker, &alias, &main);
            changed = true;
        }
    } else {
        for (own, other) in [(&main, &alias), (&alias, &main)] {
            if is_same_character(relation(tracker, own, other)) {
                changed = true;
                unflag(tracker, own, other);
            }
        }
    }
    if changed {
        finish(tracker);
    }
    json!({"changed": changed})
}

// ─── What the user corrected ────────────────────────────────────────────────────────────────────
//
// Kept under "edits", so a later extraction that repeats the AI's mistake does not bring it back:
//   corrections           [{entry, target, from, to}]
//   ignored               [{entry, target, label[, chapter_num, chapter_file]}]
//   ignored_pairs         [[a, b]]
//   removed               [key]
//   ignored_descriptions  [{entry, chapter_num, chapter_file}]
// Adding or editing by hand lifts the ignore it contradicts.

pub(crate) fn records<'a>(tracker: &'a Value, name: &str) -> &'a [Value] {
    list(tracker.get(EDITS_KEY).and_then(|e| e.get(name)))
}

fn same_chapter(num_a: Option<&Value>, file_a: Option<&Value>, num_b: Option<&Value>, file_b: Option<&Value>) -> bool {
    let same = match (num(num_a), num(num_b)) {
        (Some(a), Some(b)) => a == b,
        _ => py_str(num_a) == py_str(num_b),
    };
    let (a, b) = (basename(&text(file_a)), basename(&text(file_b)));
    same && (a.is_empty() || b.is_empty() || a == b)
}

/// The two records are of one chapter (a missing file name fits any).
pub(crate) fn at_same_chapter(a: &Value, b: &Value) -> bool {
    same_chapter(a.get("chapter_num"), a.get("chapter_file"), b.get("chapter_num"), b.get("chapter_file"))
}

fn at_chapter(record: &Value, chapter: Option<&Value>, file: Option<&Value>) -> bool {
    same_chapter(record.get("chapter_num"), record.get("chapter_file"), chapter, file)
}

fn on_edge(record: &Value, key: &str, target: &str) -> bool {
    record.get("entry").and_then(Value::as_str) == Some(key) && record.get("target").and_then(Value::as_str) == Some(target)
}

fn is_pair(record: &Value, a: &str, b: &str) -> bool {
    let mut got: Vec<String> = list(Some(record)).iter().map(|x| py_str(Some(x))).collect();
    let mut wanted = [a, b];
    got.sort();
    wanted.sort();
    record.is_array() && got == wanted
}

/// `_edit_verdict`: the label to record, None when the user's edits drop it. `edits` is the tracker's
/// "edits" value.
fn edit_verdict(
    edits: &Value,
    key: &str,
    target: &str,
    label: &str,
    chapter: Option<&Value>,
    file: Option<&Value>,
) -> Option<String> {
    let of = |name: &str| list(edits.get(name));
    let removed = |k: &str| of("removed").iter().any(|r| r.as_str() == Some(k));
    if removed(key) || removed(target) || of("ignored_pairs").iter().any(|p| is_pair(p, key, target)) {
        return None;
    }
    let mut corrected = label.to_string();
    let mut seen = HashSet::new();
    for _ in 0..8 {
        if !seen.insert(label_key(&corrected)) {
            break;
        }
        let hit = of("corrections").iter().find(|c| {
            on_edge(c, key, target) && truthy(c.get("to")) && labels_equivalent(&text(c.get("from")), &corrected)
        });
        match hit {
            Some(c) => corrected = text(c.get("to")),
            None => break,
        }
    }
    let ignored = |candidate: &str| {
        of("ignored").iter().any(|r| {
            let every_chapter = r.get("chapter_num").is_none() && r.get("chapter_file").is_none();
            on_edge(r, key, target)
                && labels_equivalent(&text(r.get("label")), candidate)
                && (every_chapter || at_chapter(r, chapter, file))
        })
    };
    (!ignored(label) && !ignored(&corrected)).then_some(corrected)
}

/// `recorded_label`: what would be kept of "`target` is `label` to `raw_name`".
pub fn recorded_label(tracker: &Value, raw_name: &str, target: &str, label: &str) -> Option<String> {
    let edits = tracker.get(EDITS_KEY).unwrap_or(&Value::Null);
    edit_verdict(edits, &tracker_key(raw_name), &tracker_key(target), label, None, None)
}

fn description_blocked(edits: &Value, item: Option<&Value>, key: &str, chapter: &Value, file: &Value) -> bool {
    list(edits.get("removed")).iter().any(|r| r.as_str() == Some(key))
        || list(edits.get("ignored_descriptions"))
            .iter()
            .any(|r| r.get("entry").and_then(Value::as_str) == Some(key) && at_chapter(r, Some(chapter), Some(file)))
        // one written by hand for this chapter stays
        || list(item.and_then(|i| i.get("descriptions")))
            .iter()
            .any(|d| truthy(d.get("edited")) && at_chapter(d, Some(chapter), Some(file)))
}

/// The edits and hidden names about a merged name now name the one it went into.
fn rekey_edits(tracker: &mut Value, rekeyed: &HashMap<String, String>) {
    let now = |k: &str| rekeyed.get(k).cloned().unwrap_or_else(|| k.to_string());
    if let Some(edits) = tracker.get_mut(EDITS_KEY).and_then(Value::as_object_mut) {
        for (name, fields) in
            [("corrections", &["entry", "target"][..]), ("ignored", &["entry", "target"]), ("ignored_descriptions", &["entry"])]
        {
            for record in edits.get_mut(name).and_then(Value::as_array_mut).into_iter().flatten() {
                for field in fields {
                    if let Some(new) = record.get(*field).and_then(Value::as_str).and_then(|k| rekeyed.get(k)) {
                        record[*field] = json!(new);
                    }
                }
            }
        }
        if let Some(pairs) = edits.get_mut("ignored_pairs") {
            let mut kept: Vec<Value> = Vec::new();
            for pair in list(Some(pairs)).iter().filter(|p| list(Some(p)).len() == 2) {
                let mut names = [now(&py_str(pair.get(0))), now(&py_str(pair.get(1)))];
                names.sort();
                let pair = json!(names);
                if names[0] != names[1] && !kept.contains(&pair) {
                    kept.push(pair);
                }
            }
            *pairs = Value::Array(kept);
        }
    }
    if let Some(hidden) = tracker.get_mut(VIEW_KEY).and_then(|v| v.get_mut("hidden")).and_then(Value::as_array_mut) {
        let mut kept: Vec<Value> = Vec::new();
        for key in hidden.iter() {
            let key = json!(now(&py_str(Some(key))));
            if !kept.contains(&key) {
                kept.push(key);
            }
        }
        *hidden = kept;
    }
}

/// Drops what the edits ignore and corrects what they correct, everywhere.
fn apply_edits(tracker: &mut Value) {
    let Some(edits) = tracker.get(EDITS_KEY).filter(|e| truthy(Some(e))).cloned() else { return };
    let removed: Vec<&str> = list(edits.get("removed")).iter().filter_map(Value::as_str).collect();
    let entries = entries_mut(tracker);
    entries.retain(|key, _| !removed.contains(&key.as_str()));
    for (key, item) in entries.iter_mut() {
        let Some(item) = item.as_object_mut() else { continue };
        if let Some(relations) = item.get_mut("relations").and_then(Value::as_object_mut) {
            relations.retain(|target, rel| {
                let Some(rel) = rel.as_object_mut() else { return true };
                if removed.contains(&target.as_str())
                    || list(edits.get("ignored_pairs")).iter().any(|p| is_pair(p, key, target))
                {
                    return false;
                }
                let occurrences = list(rel.get("occurrences"));
                let mut kept: Vec<Value> = Vec::with_capacity(occurrences.len());
                for o in occurrences {
                    let original = wording_of(o);
                    let verdict = |label: &str| {
                        edit_verdict(&edits, key, target, label, o.get("chapter_num"), o.get("chapter_file"))
                    };
                    let mut label = verdict(&original);
                    if label.as_ref().is_some_and(|l| label_key(l) == label_key(&original)) {
                        label = verdict(&text(o.get("label")));
                    }
                    let Some(label) = label else { continue };
                    let mut o = o.clone();
                    if label_key(&label) != label_key(&original) {
                        o["label"] = json!(label);
                        o.as_object_mut().expect("object").remove("wording");
                    }
                    kept.push(o);
                }
                if kept == occurrences {
                    return true;
                }
                let empty = kept.is_empty();
                rel.insert("occurrences".into(), Value::Array(kept));
                !empty || rel.get(SAME_CHARACTER_KEY) == Some(&Value::Bool(true))
            });
        }
        if let Some(descriptions) = item.get_mut("descriptions").and_then(Value::as_array_mut) {
            descriptions.retain(|d| {
                truthy(d.get("edited"))
                    || !list(edits.get("ignored_descriptions"))
                        .iter()
                        .any(|r| r.get("entry").and_then(Value::as_str) == Some(key) && at_same_chapter(r, d))
            });
        }
    }
}

// ─── Edits by hand ──────────────────────────────────────────────────────────────────────────────

fn retain_records(tracker: &mut Value, name: &str, keep: impl Fn(&Value) -> bool) {
    if let Some(records) = tracker.get_mut(EDITS_KEY).and_then(|e| e.get_mut(name)).and_then(Value::as_array_mut) {
        records.retain(|r| keep(r));
    }
}

fn records_mut<'a>(tracker: &'a mut Value, name: &str) -> &'a mut Vec<Value> {
    list_in(object_in(root(tracker), EDITS_KEY), name)
}

fn lift_names(tracker: &mut Value, keys: &[&str]) {
    retain_records(tracker, "removed", |r| !r.as_str().is_some_and(|r| keys.contains(&r)));
}

fn lift_pair(tracker: &mut Value, a: &str, b: &str) {
    retain_records(tracker, "ignored_pairs", |p| !is_pair(p, a, b));
}

fn lift_label(tracker: &mut Value, key: &str, target: &str, label: &str) {
    retain_records(tracker, "ignored", |r| {
        !(on_edge(r, key, target) && labels_equivalent(&text(r.get("label")), label))
    });
}

/// A label the user wrote is never corrected into something else.
fn drop_correction_from(tracker: &mut Value, key: &str, target: &str, label: &str) {
    let wanted = label_key(label);
    retain_records(tracker, "corrections", |c| !(on_edge(c, key, target) && field_key(c, "from") == wanted));
}

/// Ignores a label on an edge, at one chapter (its number and file) or everywhere.
fn add_ignore(tracker: &mut Value, key: &str, target: &str, label: &str, chapter: Option<&Value>) {
    let label = one_line(label);
    if label.is_empty() {
        return;
    }
    let mut record = json!({"entry": key, "target": target, "label": label});
    if let Some(chapter) = chapter {
        record["chapter_num"] = chapter.get("chapter_num").cloned().unwrap_or(Value::Null);
        record["chapter_file"] = json!(basename(&text(chapter.get("chapter_file"))));
    }
    let ignored = records_mut(tracker, "ignored");
    let known = ignored.iter().any(|r| {
        on_edge(r, key, target)
            && field_key(r, "label") == label_key(&label)
            && r.get("chapter_num").is_some() == chapter.is_some()
            && chapter.is_none_or(|c| at_same_chapter(r, c))
    });
    if !known {
        ignored.push(record);
    }
}

fn ensure_entry<'a>(tracker: &'a mut Value, raw_name: &str, translated: &str) -> &'a mut Object {
    let key = tracker_key(raw_name);
    let translated = py_text::strip(translated).to_string();
    let entries = entries_mut(tracker);
    if !entries.get(&key).is_some_and(Value::is_object) {
        entries.insert(key.clone(), new_entry(py_text::strip(raw_name), &translated));
    }
    let item = entries[&key].as_object_mut().expect("object");
    fill(item, "translated_name", Some(&translated));
    object_in(item, "relations");
    item
}

/// The relation of `key` to `raw`, made when there is none (`key` has an entry).
fn ensure_relation<'a>(tracker: &'a mut Value, key: &str, raw: &str, translated: &str) -> &'a mut Object {
    let target = tracker_key(raw);
    if relation(tracker, key, &target).is_none() {
        let translated = match py_text::strip(translated) {
            "" => target_translated(None, tracker["entries"].get(&target)),
            name => name.to_string(),
        };
        let rel = new_relation(py_text::strip(raw), &translated);
        relations_mut(tracker, key).expect("entry").insert(target.clone(), rel);
    }
    relation_mut(tracker, key, &target).expect("relation")
}

/// `_display_num`: a whole number without decimals.
pub(crate) fn display_num(number: f64) -> Value {
    if number.fract() == 0.0 && number.abs() < 1e15 {
        json!(number as i64)
    } else {
        json!(number)
    }
}

/// Where a hand edit is filed: the chapter number, and a file name when it is known. Without a
/// number: the last chapter recorded.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EditChapter {
    pub num: Option<f64>,
    pub file: String,
}

impl EditChapter {
    pub fn at(num: f64) -> Self {
        Self { num: Some(num), file: String::new() }
    }
}

/// `_estimate_index`: an index for a chapter nothing was recorded at: `step` after the chapters
/// before it, else before the first one. `known` is `(index, number)`.
pub(crate) fn estimate_index(known: &[(Option<f64>, Option<f64>)], number: f64, step: f64) -> Option<Value> {
    let of = |test: &dyn Fn(f64) -> bool| -> Vec<f64> {
        known.iter().filter_map(|(i, n)| n.filter(|n| test(*n)).and(*i)).collect()
    };
    let max = of(&|n| n < number).into_iter().reduce(f64::max).map(|i| i + step);
    max.or_else(|| of(&|n| n > number).into_iter().reduce(f64::min).map(|i| i - step)).map(display_num)
}

/// `chapter_slot`: a hand edit takes its index and file from what was recorded at that chapter, so it
/// sorts with the AI's records.
pub(crate) fn chapter_slot(tracker: &Value, chapter: &EditChapter) -> RecordChapter {
    let file = basename(&chapter.file);
    let Some(number) = chapter.num.or_else(|| chapter_bounds(tracker).map(|b| b.1)) else {
        return RecordChapter { file, ..Default::default() };
    };
    let known: Vec<&Value> = entries_of(tracker)
        .into_iter()
        .flatten()
        .flat_map(|(_, item)| {
            relations_of(item).flat_map(|(_, r)| list(r.get("occurrences"))).chain(list(item.get("descriptions")))
        })
        .collect();
    let file_of = |r: &Value| basename(&text(r.get("chapter_file")));
    let recorded = known
        .iter()
        .filter(|r| num(r.get("chapter_num")) == Some(number))
        .filter(|r| file.is_empty() || file_of(r).is_empty() || file_of(r) == file)
        .min_by_key(|r| ChapterKey(num(r.get("chapter_index")).unwrap_or(1e18), 0.0, 0.0, file_of(r)));
    match recorded {
        Some(r) => RecordChapter {
            index: r.get("chapter_index").cloned().unwrap_or(Value::Null),
            num: display_num(number),
            file: if file.is_empty() { file_of(r) } else { file },
        },
        None => {
            let known: Vec<_> = known.iter().map(|r| (num(r.get("chapter_index")), num(r.get("chapter_num")))).collect();
            RecordChapter {
                index: estimate_index(&known, number, 0.5).unwrap_or(Value::Null),
                num: display_num(number),
                file,
            }
        }
    }
}

/// `add_relation`: "b is `label` to a" and / or "a is `reverse_label` to b", by hand. Either name may
/// be new. Lifts the ignores this contradicts.
pub fn add_relation(tracker: &mut Value, pair: &Pair, label: &str, reverse_label: &str, chapter: &EditChapter) -> Value {
    let (label, reverse_label) = (one_line(label), one_line(reverse_label));
    let Some((a, b)) = pair.keys().filter(|_| !label.is_empty() || !reverse_label.is_empty()) else {
        return json!({"changed": false, "added": 0});
    };
    let at = chapter_slot(tracker, chapter);
    let file = json!(at.file);
    lift_names(tracker, &[&a, &b]);
    lift_pair(tracker, &a, &b);
    let mut added = 0;
    for (own, other, text_, pair) in [(&a, &b, &label, pair.clone()), (&b, &a, &reverse_label, pair.reversed())] {
        if text_.is_empty() {
            continue;
        }
        ensure_entry(tracker, &pair.a, &pair.a_translated);
        ensure_relation(tracker, own, &pair.b, &pair.b_translated);
        lift_label(tracker, own, other, text_);
        drop_correction_from(tracker, own, other, text_);
        let occurrences = list_in(relation_mut(tracker, own, other).expect("relation"), "occurrences");
        let known = |o: &Value| field_key(o, "label") == label_key(text_) && at_chapter(o, Some(&at.num), Some(&file));
        if !occurrences.iter().any(known) {
            occurrences.push(json!({
                "label": text_,
                "chapter_index": at.index,
                "chapter_num": at.num,
                "chapter_file": at.file,
                "manual": true,
            }));
            added += 1;
        }
    }
    finish(tracker);
    json!({"changed": true, "added": added})
}

/// `set_relation_label`: what b is to a. Every record of `old_label` (None: the label shown at the
/// chapter) becomes `label`, and the AI's wordings of it are corrected from now on; "" deletes and
/// ignores them. A direction with nothing recorded gets the label at the chapter.
pub fn set_relation_label(
    tracker: &mut Value,
    pair: &Pair,
    label: &str,
    old_label: Option<&str>,
    chapter: &EditChapter,
) -> Value {
    let nothing = json!({"changed": false, "old": null, "count": 0});
    let Some((key, target)) = pair.keys() else { return nothing };
    let new = one_line(label);
    let rel = relation(tracker, &key, &target);
    let old = match old_label {
        Some(old) => one_line(old),
        None => rel.and_then(|r| label_at(r, chapter.num, true)).unwrap_or_default(),
    };
    let old_key = if old.is_empty() { String::new() } else { label_key(&old) };
    let hit = |o: &Value| !old_key.is_empty() && (field_key(o, "label") == old_key || field_key(o, "wording") == old_key);
    let matching: Vec<Value> =
        list(rel.and_then(|r| r.get("occurrences"))).iter().filter(|o| hit(o)).cloned().collect();
    if matching.is_empty() {
        if new.is_empty() {
            return nothing;
        }
        let added = add_relation(tracker, pair, &new, "", chapter);
        return json!({"changed": added["changed"], "old": null, "count": added["added"]});
    }
    let count = matching.len();
    let mut originals: Vec<String> = Vec::new();
    for wording in matching.iter().flat_map(|o| [o.get("wording"), o.get("label")]).map(|v| one_line(&text(v))) {
        if !wording.is_empty() && !originals.contains(&wording) {
            originals.push(wording);
        }
    }
    if !originals.contains(&old) {
        originals.push(old.clone());
    }
    let occurrences = list_in(relation_mut(tracker, &key, &target).expect("relation"), "occurrences");
    if new.is_empty() {
        occurrences.retain(|o| o.is_object() && !hit(o));
        for wording in &originals {
            add_ignore(tracker, &key, &target, wording, None);
        }
        drop_if_empty(tracker, &key, &target);
        finish(tracker);
        return json!({"changed": true, "old": old, "count": count});
    }
    if old == new && matching.iter().all(|o| text(o.get("label")) == new && o.get("wording").is_none()) {
        return json!({"changed": false, "old": old, "count": count});
    }
    for o in occurrences.iter_mut().filter(|o| hit(o)) {
        o["label"] = json!(new);
        o.as_object_mut().expect("object").remove("wording");
    }
    let new_key = label_key(&new);
    let corrections = records_mut(tracker, "corrections");
    for c in corrections.iter_mut().filter(|c| on_edge(c, &key, &target) && field_key(c, "to") == old_key) {
        c["to"] = json!(new); // an earlier correction to the old label now leads to the new one
    }
    for wording in originals.iter().filter(|w| label_key(w) != new_key) {
        match corrections.iter_mut().find(|c| on_edge(c, &key, &target) && field_key(c, "from") == label_key(wording)) {
            Some(c) => c["to"] = json!(new),
            None => corrections.push(json!({"entry": key, "target": target, "from": wording, "to": new})),
        }
    }
    corrections.retain(|c| !(on_edge(c, &key, &target) && field_key(c, "from") == field_key(c, "to")));
    drop_correction_from(tracker, &key, &target, &new);
    lift_label(tracker, &key, &target, &new);
    lift_pair(tracker, &key, &target);
    finish(tracker);
    json!({"changed": true, "old": old, "count": count})
}

/// Removes a relation whose records are all gone, unless it still links two names.
fn drop_if_empty(tracker: &mut Value, key: &str, target: &str) {
    let gone = relation(tracker, key, target)
        .is_some_and(|r| list(r.get("occurrences")).is_empty() && !is_same_character(Some(r)));
    if gone {
        relations_mut(tracker, key).expect("relations").remove(target);
    }
}

/// One side of [`edit_relation`]: the new label ("" clears it) and the one it replaces.
#[derive(Debug, Clone, Default)]
pub struct SideEdit {
    pub label: String,
    pub old_label: Option<String>,
}

/// `edit_relation`: what b is to a (`ab`) and what a is to b (`ba`); None leaves a side.
pub fn edit_relation(
    tracker: &mut Value,
    pair: &Pair,
    ab: Option<&SideEdit>,
    ba: Option<&SideEdit>,
    chapter: &EditChapter,
) -> Value {
    let mut set = |side: Option<&SideEdit>, pair: &Pair| match side {
        Some(s) => set_relation_label(tracker, pair, &s.label, s.old_label.as_deref(), chapter),
        None => Value::Null,
    };
    let (ab, ba) = (set(ab, pair), set(ba, &pair.reversed()));
    let changed = [&ab, &ba].iter().any(|r| truthy(r.get("changed")));
    json!({"changed": changed, "ab": ab, "ba": ba})
}

/// `delete_relation`: both directions; nothing is recorded between the two any more.
pub fn delete_relation(tracker: &mut Value, a: &str, b: &str) -> Value {
    let Some((a, b)) = Pair::new(a, b).keys() else { return json!({"changed": false, "removed": 0}) };
    let mut removed = 0;
    let mut changed = false;
    for (own, other) in [(&a, &b), (&b, &a)] {
        if let Some(rel) = relation(tracker, own, other) {
            removed += list(rel.get("occurrences")).iter().filter(|o| o.is_object()).count();
            relations_mut(tracker, own).expect("relations").remove(other);
            changed = true;
        }
    }
    if changed {
        let pairs = records_mut(tracker, "ignored_pairs");
        if !pairs.iter().any(|p| is_pair(p, &a, &b)) {
            let mut pair = [&a, &b];
            pair.sort();
            pairs.push(json!(pair));
        }
        for name in ["corrections", "ignored"] {
            retain_records(tracker, name, |r| !on_edge(r, &a, &b) && !on_edge(r, &b, &a));
        }
        finish(tracker);
    }
    json!({"changed": changed, "removed": removed})
}

/// `delete_history_entry`: the records of `label` on "`target` is ... to `raw_name`" from one chapter
/// to another (None: no bound). Each is ignored at its own chapter; later ones may still record it.
pub fn delete_history_entry(
    tracker: &mut Value,
    raw_name: &str,
    target: &str,
    label: &str,
    chapters: (Option<f64>, Option<f64>),
    file: &str,
) -> Value {
    let (key, target) = (tracker_key(raw_name), tracker_key(target));
    let (wanted, file) = (label_key(label), basename(file));
    let hit = |o: &Value| {
        let number = num(o.get("chapter_num"));
        let own = basename(&text(o.get("chapter_file")));
        (field_key(o, "label") == wanted || field_key(o, "wording") == wanted)
            && chapters.0.is_none_or(|low| number.is_some_and(|n| n >= low))
            && chapters.1.is_none_or(|high| number.is_some_and(|n| n <= high))
            && (file.is_empty() || own.is_empty() || own == file)
    };
    let occurrences = list(relation(tracker, &key, &target).and_then(|r| r.get("occurrences")));
    let victims: Vec<Value> = occurrences.iter().filter(|o| !wanted.is_empty() && o.is_object() && hit(o)).cloned().collect();
    if victims.is_empty() {
        return json!({"changed": false, "removed": 0});
    }
    for victim in &victims {
        let words: BTreeSet<String> = ["label", "wording"].map(|f| one_line(&text(victim.get(f)))).into();
        for wording in words {
            add_ignore(tracker, &key, &target, &wording, Some(victim));
        }
    }
    let rel = relation_mut(tracker, &key, &target).expect("relation");
    list_in(rel, "occurrences").retain(|o| o.is_object() && !hit(o));
    drop_if_empty(tracker, &key, &target);
    finish(tracker);
    json!({"changed": true, "removed": victims.len()})
}

/// `remove_character`: its entry and every relation to it; it is not recorded again.
pub fn remove_character(tracker: &mut Value, raw_name: &str) -> Value {
    let key = tracker_key(raw_name);
    if key.is_empty() {
        return json!({"changed": false, "relations": 0});
    }
    let entries = entries_mut(tracker);
    let item = entries.remove(&key).filter(Value::is_object);
    let mut relations = item.iter().flat_map(relations_of).count();
    let mut found = item.is_some();
    for other in entries.values_mut() {
        if other.get_mut("relations").and_then(Value::as_object_mut).is_some_and(|r| r.remove(&key).is_some()) {
            relations += 1;
            found = true;
        }
    }
    let known = records(tracker, "removed").iter().any(|r| r.as_str() == Some(&key));
    if !found && known {
        return json!({"changed": false, "relations": 0});
    }
    if !known {
        records_mut(tracker, "removed").push(json!(key));
    }
    let names = |r: &Value, field: &str| r.get(field).and_then(Value::as_str) == Some(&key);
    for name in ["corrections", "ignored", "ignored_descriptions"] {
        retain_records(tracker, name, |r| !names(r, "entry") && !names(r, "target"));
    }
    retain_records(tracker, "ignored_pairs", |p| !list(Some(p)).iter().any(|x| x.as_str() == Some(&key)));
    if let Some(hidden) = tracker.get_mut(VIEW_KEY).and_then(|v| v.get_mut("hidden")).and_then(Value::as_array_mut) {
        hidden.retain(|h| h.as_str() != Some(&key));
    }
    finish(tracker);
    json!({"changed": true, "relations": relations})
}

/// `set_description`: written by hand, so a later extraction of that chapter keeps it; "" deletes it.
pub fn set_description(
    tracker: &mut Value,
    raw_name: &str,
    translated: &str,
    description: &str,
    chapter: &EditChapter,
) -> Value {
    let key = tracker_key(raw_name);
    let description = one_line(description);
    if key.is_empty() {
        return json!({"changed": false});
    }
    let number = chapter.num.or_else(|| chapter_bounds(tracker).map(|b| b.1));
    if description.is_empty() {
        return delete_description(tracker, raw_name, number, &chapter.file);
    }
    let (at, file) = (number.map(display_num), json!(basename(&chapter.file)));
    let slot = chapter_slot(tracker, chapter);
    lift_names(tracker, &[&key]);
    let descriptions = list_in(ensure_entry(tracker, raw_name, translated), "descriptions");
    match descriptions.iter_mut().find(|d| at_chapter(d, at.as_ref(), Some(&file))) {
        Some(d) if text(d.get("text")) == description && truthy(d.get("edited")) => return json!({"changed": false}),
        Some(d) => {
            d["text"] = json!(description);
            d["edited"] = json!(true);
        }
        None => descriptions.push(json!({
            "text": description,
            "chapter_index": slot.index,
            "chapter_num": slot.num,
            "chapter_file": slot.file,
            "edited": true,
        })),
    }
    retain_records(tracker, "ignored_descriptions", |r| {
        !(r.get("entry").and_then(Value::as_str) == Some(&key) && at_chapter(r, at.as_ref(), Some(&file)))
    });
    finish(tracker);
    json!({"changed": true})
}

/// `delete_description`: that chapter's description is not recorded again.
pub fn delete_description(tracker: &mut Value, raw_name: &str, chapter: Option<f64>, file: &str) -> Value {
    let key = tracker_key(raw_name);
    let (at, file) = (chapter.map(display_num), json!(basename(file)));
    let hit = |d: &Value| d.is_object() && at_chapter(d, at.as_ref(), Some(&file));
    let descriptions = tracker.get("entries").and_then(|e| e.get(&key)).and_then(|i| i.get("descriptions"));
    let victims: Vec<Value> = list(descriptions).iter().filter(|d| hit(d)).cloned().collect();
    if victims.is_empty() {
        return json!({"changed": false, "removed": 0});
    }
    list_in(entries_mut(tracker)[&key].as_object_mut().expect("object"), "descriptions").retain(|d| !hit(d));
    let ignored = records_mut(tracker, "ignored_descriptions");
    for victim in &victims {
        let record = json!({
            "entry": key,
            "chapter_num": victim.get("chapter_num"),
            "chapter_file": basename(&text(victim.get("chapter_file"))),
        });
        if !ignored.contains(&record) {
            ignored.push(record);
        }
    }
    finish(tracker);
    json!({"changed": true, "removed": victims.len()})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn older_files_of_this_app_are_read() {
        let folder = tempfile::tempdir().unwrap();
        let path = tracker_path_for_glossary(&folder.path().join("glossary.csv"));
        let record = json!([{"label": "Friend", "chapter_num": 1}]);
        // lower-cased keys, in no order, without the lists PySide6 adds
        let old = json!({"entries": {
            "straße": {"raw_name": "Straße", "relations": {"b": {"target_raw": "B", "occurrences": record}}},
            "a": {"raw_name": "A", "relations": {"straße": {"target_raw": "Straße", "same_character": true}}},
        }});
        std::fs::write(&path, old.to_string()).unwrap();
        let tracker = load_tracker(&path);
        assert_eq!(same_character_pairs(&tracker), [("a".to_string(), "strasse".to_string())]);
        assert!(relation(&tracker, &tracker_key("Straße"), "b").is_some());
        let edit = edit_tracker(&path, |t| set_same_character(t, &Pair::new("a", "b"), true)).unwrap();
        assert!(edit.changed);
        assert_eq!(character_groups(&load_tracker(&path))[0].aliases, ["b", "strasse"]);
    }

    #[test]
    fn refinement_links_a_pair_recorded_under_another_label_and_keeps_an_unlink_by_hand() {
        let tracker = json!({"entries": {
            "a": {"raw_name": "A", "relations": {"b": {"target_raw": "B", "occurrences": [
                {"label": "Alternate Self", "chapter_index": 1, "chapter_num": 1, "chapter_file": "1.xhtml"}]}}},
            "b": {"raw_name": "B", "relations": {}},
        }});
        let row = |raw: &str, cell: &str| RelationRow { raw_name: raw.into(), relations: cell.into(), ..Default::default() };
        let mut t = tracker.clone();
        assert_eq!(record_refinement_links(&mut t, &[row("B", "A: Rival")], None).same_character, 0);
        assert_eq!(record_refinement_links(&mut t, &[row("B", "A: Codename")], None).same_character, 1);
        assert_eq!(same_character_pairs(&t), [("a".to_string(), "b".to_string())]);
        set_same_character(&mut t, &Pair::new("a", "b"), false);
        for again in [row("B", "A: Clone"), row("A", "B: Alias")] {
            record_refinement_links(&mut t, &[again], None);
            assert!(same_character_pairs(&t).is_empty());
        }
        assert_eq!(set_same_character(&mut t, &Pair::new("a", "b"), true)["changed"], true);
        assert_eq!(set_same_character(&mut t, &Pair::new("a", "b"), true)["changed"], false);
    }

    #[test]
    fn a_file_that_cannot_be_read_is_left_alone() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join(TRACKER_BASENAME);
        std::fs::write(&path, "{\"entries\": ").unwrap();
        assert!(edit_tracker(&path, |t| set_same_character(t, &Pair::new("a", "b"), true)).is_err());
        assert_eq!(undo_edit(&path, &json!({}), &json!({})).unwrap_err(), UndoProblem::Unreadable);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"entries\": ");
    }
}
