//! The Relations & Gender Tracker's gender sidecar (`*_gender_tracker.json`), written and read the
//! way PySide6's `gender_tracking.py` and the extractor (`update_gender_tracker`,
//! `sync_gender_tracker_with_glossary`, `set_gender_tracker_decisions`,
//! `resolve_glossary_gender_variants`) do.
//!
//! The file: `{version, updated_at, source_path, glossary_path, entries: {casefolded raw name:
//! {raw_name, translated_name, decision, genders: {g: {first_seen_chapter, first_seen_file}},
//! occurrences: [{raw_name, gender, chapter_index, chapter_num, chapter_file, source_path,
//! translated_name, manual?}], changes: [{from, to, chapter_index, chapter_num, chapter_file}]}}}`.
//!
//! "Ignore Rare Gender Flips" (`glossary_gender_noise_threshold`, a percentage, default 10) and
//! "Bias" (`glossary_gender_tracking_bias`: none / male / female) decide which gender a chapter
//! gets (`effective_gender`).

use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub use crate::relations_tracking::{FileEdit, UndoProblem};

use serde_json::{json, Value};

use crate::config::ConfigStore;
use crate::glossary_output::EntryTypeConfig;
use crate::py_text;
use crate::relations_view::RequestChapter;
use crate::tracker_files::{self as files, basename, guard, num, py_str, text};

pub const BINARY_GENDERS: [&str; 2] = ["male", "female"];

/// The "Exclude Gender Column" decision (`EXCLUDE_DECISION`): the name is not one character with
/// one gender (a title used for several people). Its gender column stays blank and the tracker
/// never gives it a gender; the occurrences are kept so the decision can be changed back.
pub const EXCLUDE_DECISION: &str = "exclude";

/// `VALID_DECISIONS`: auto, male, female, exclude.
fn valid_decision(d: &str) -> bool {
    d == "auto" || d == EXCLUDE_DECISION || is_binary(d)
}

static TRACKER_LOCK: Mutex<()> = Mutex::new(());

/// `normalize_gender`: lower case, with the common aliases (m, woman, girl, ...).
pub fn normalize_gender(value: &str) -> String {
    let g = value.trim().to_lowercase();
    match g.as_str() {
        "m" | "man" | "boy" | "masc" | "masculine" => "male".into(),
        "f" | "woman" | "girl" | "fem" | "feminine" => "female".into(),
        _ => g,
    }
}

/// `UNKNOWN_GENDERS`.
pub fn is_unknown_gender(g: &str) -> bool {
    matches!(g, "" | "unknown" | "n/a" | "na" | "none" | "-" | "empty")
}

fn is_binary(g: &str) -> bool {
    BINARY_GENDERS.contains(&g)
}

/// `display_gender`: Male / Female for the binary genders and their aliases, otherwise the text
/// with its first letter raised.
pub fn display_gender(value: &str) -> String {
    let text = value.trim();
    if text.is_empty() {
        return String::new();
    }
    let n = normalize_gender(text);
    if is_binary(&n) {
        let mut c = n.chars();
        return c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default();
    }
    let mut c = text.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

/// `looks_like_gender_value`: what a gender column can hold.
fn looks_like_gender(value: &str) -> bool {
    matches!(
        normalize_gender(value).as_str(),
        "male" | "female" | "unknown" | "nonbinary" | "non-binary" | "ambiguous" | "mixed" | "various" | "n/a" | "na"
            | "none" | "-" | "other" | "neutral" | "both" | "genderless" | "androgynous" | "?"
    )
}

/// `normalize_entries_gender` for one row: the gender and the description as a glossary file has them.
/// Prose in the gender column goes to the description, `male,A guard` in the description back to the
/// gender column, and the gender starts with a capital.
pub fn file_cells(gender: &str, description: &str) -> (String, String) {
    let (mut gender, mut note) = (gender.trim().to_string(), description.trim().to_string());
    let prose = gender.chars().count() > 30 || gender.split_whitespace().count() >= 5;
    if prose && !looks_like_gender(&gender) {
        note = format!("{gender} {note}").trim_end().to_string();
        gender.clear();
    }
    if gender.is_empty() {
        let glued = note.split_once(',').filter(|(word, rest)| {
            word.len() <= 12
                && looks_like_gender(word)
                && word.chars().all(|c| c.is_ascii_alphabetic() || "/-?".contains(c))
                && rest.chars().next().is_some_and(|c| !c.is_whitespace())
        });
        if let Some((word, rest)) = glued {
            (gender, note) = (word.to_string(), rest.to_string());
        }
    }
    (display_gender(&gender), note)
}

/// `tracker_key`: the raw name, trimmed and case-folded.
pub fn tracker_key(raw_name: &str) -> String {
    py_text::casefold(py_text::strip(raw_name))
}

/// Earlier versions of this app lower-cased the keys: they are case-folded when a tracker is read.
pub(crate) fn fold_keys(tracker: &mut Value) {
    fn fold(map: &mut Value, inner: Option<&str>) {
        let Some(map) = map.as_object_mut() else { return };
        let old: Vec<String> = map.keys().filter(|k| py_text::casefold(k) != **k).cloned().collect();
        for key in old {
            let folded = py_text::casefold(&key);
            if !map.contains_key(&folded) {
                let value = map.remove(&key).unwrap_or_default();
                map.insert(folded, value);
            }
        }
        for item in map.values_mut() {
            if let Some(child) = inner.and_then(|name| item.get_mut(name)) {
                fold(child, None);
            }
        }
    }
    if let Some(entries) = tracker.get_mut("entries") {
        fold(entries, Some("relations"));
    }
}

/// `tracker_path_for_glossary`: `x_glossary.csv` → `x_gender_tracker.json`, `glossary.csv` →
/// `gender_gender_tracker.json`, otherwise `<stem>_gender_tracker.json`.
pub fn tracker_path_for_glossary(glossary_path: &Path) -> PathBuf {
    let dir = glossary_path.parent().map(Path::to_path_buf).unwrap_or_default();
    let stem = glossary_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let stem = if let Some(s) = stem.strip_suffix("_glossary") {
        s.to_string()
    } else if stem.eq_ignore_ascii_case("glossary") {
        "gender".to_string()
    } else {
        stem
    };
    dir.join(format!("{stem}_gender_tracker.json"))
}

/// "Skip Gender Tracking" (`glossary_skip_gender_tracking`, off by default).
pub fn tracking_disabled(config: &ConfigStore) -> bool {
    config.get_bool_any(&["glossary_skip_gender_tracking"], false)
}

/// "Ignore Rare Gender Flips" as a fraction (`normalize_threshold`: the percentage / 100, 0..1).
pub fn noise_threshold(config: &ConfigStore) -> f64 {
    normalize_threshold(config.get_f64_any(&["glossary_gender_noise_threshold"], 10.0))
}

/// The "Bias" setting (`normalize_bias`): male, female or none.
pub fn tracking_bias(config: &ConfigStore) -> String {
    normalize_bias(&config.get_str("glossary_gender_tracking_bias").unwrap_or_else(|| "none".into()))
}

/// A percentage (`glossary_gender_noise_threshold`) as a 0..1 fraction.
pub fn normalize_threshold(percent: f64) -> f64 {
    if !percent.is_finite() {
        return 0.1;
    }
    (percent / 100.0).clamp(0.0, 1.0)
}

pub fn normalize_bias(value: &str) -> String {
    let b = normalize_gender(value);
    if is_binary(&b) {
        b
    } else {
        "none".into()
    }
}

/// The tracker for a glossary file, or None when it is missing, unreadable or tracking is off.
pub fn load_for_glossary(config: &ConfigStore, glossary_path: &Path) -> Option<Value> {
    if tracking_disabled(config) {
        return None;
    }
    let path = tracker_path_for_glossary(glossary_path);
    path.is_file().then(|| read_tracker(&path)).flatten()
}

/// `read_gender_tracker`: an empty tracker when the file is missing, None when it is there and cannot
/// be read now.
pub fn read_tracker(path: &Path) -> Option<Value> {
    if !path.exists() {
        return Some(json!({"version": 2, "entries": {}}));
    }
    let mut data = files::read_json(path)?;
    let map = data.as_object_mut()?;
    map.entry("version").or_insert(json!(1));
    if !map.entry("entries").or_insert_with(|| json!({})).is_object() {
        return None;
    }
    fold_keys(&mut data);
    Some(data)
}

/// `load_tracker`: the file, or an empty version-2 tracker.
pub fn load_tracker(path: &Path) -> Value {
    read_tracker(path).unwrap_or_else(|| json!({"version": 2, "entries": {}}))
}

fn int_or(v: Option<&Value>, fallback: i64) -> i64 {
    match v {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).unwrap_or(fallback),
        Some(Value::String(s)) if !s.is_empty() => s.trim().parse().unwrap_or(fallback),
        _ => fallback,
    }
}


/// `tracker_occurrence_sort_key`.
pub fn occurrence_sort_key(o: &Value) -> (i64, i64, i64, String, String) {
    const BIG: i64 = 1_000_000_000;
    let file = text(o.get("chapter_file"));
    let file_num = file
        .split(|c: char| !c.is_ascii_digit())
        .find(|s| !s.is_empty())
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(BIG);
    (
        int_or(o.get("chapter_index"), BIG),
        int_or(o.get("chapter_num"), BIG),
        file_num,
        file,
        text(o.get("gender")),
    )
}

/// `normalize_tracker_order`: occurrences in chapter order, the changes and first-seen chapters
/// recomputed from them.
pub fn normalize_tracker_order(tracker: &mut Value) {
    let Some(entries) = tracker.get_mut("entries").and_then(Value::as_object_mut) else {
        return;
    };
    for item in entries.values_mut() {
        let Some(obj) = item.as_object_mut() else { continue };
        let mut occ: Vec<Value> = obj
            .get("occurrences")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter(|o| o.is_object()).cloned().collect())
            .unwrap_or_default();
        occ.sort_by_key(occurrence_sort_key);
        let mut changes = Vec::new();
        for pair in occ.windows(2) {
            if pair[0].get("gender") != pair[1].get("gender") {
                changes.push(json!({
                    "from": pair[0].get("gender").cloned().unwrap_or(Value::Null),
                    "to": pair[1].get("gender").cloned().unwrap_or(Value::Null),
                    "chapter_index": pair[1].get("chapter_index").cloned().unwrap_or(Value::Null),
                    "chapter_num": pair[1].get("chapter_num").cloned().unwrap_or(Value::Null),
                    "chapter_file": pair[1].get("chapter_file").cloned().unwrap_or(json!("")),
                }));
            }
        }
        if let Some(genders) = obj.get_mut("genders").and_then(Value::as_object_mut) {
            for (g, meta) in genders.iter_mut() {
                let Some(meta) = meta.as_object_mut() else { continue };
                if let Some(first) = occ.iter().find(|o| o.get("gender").and_then(Value::as_str) == Some(g.as_str())) {
                    meta.insert("first_seen_chapter".into(), first.get("chapter_num").cloned().unwrap_or(Value::Null));
                    meta.insert("first_seen_file".into(), first.get("chapter_file").cloned().unwrap_or(json!("")));
                }
            }
        } else {
            obj.insert("genders".into(), json!({}));
        }
        obj.insert("occurrences".into(), Value::Array(occ));
        obj.insert("changes".into(), Value::Array(changes));
    }
}

/// `write_tracker`: stamp, order and write atomically (temp file in the same folder, rename).
pub fn write_tracker(path: &Path, tracker: &mut Value) -> std::io::Result<()> {
    if let Some(obj) = tracker.as_object_mut() {
        let v = int_or(obj.get("version"), 2).max(2);
        obj.insert("version".into(), json!(v));
        obj.insert(
            "updated_at".into(),
            json!(chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()),
        );
    }
    normalize_tracker_order(tracker);
    files::write(path, tracker)
}

/// `update_tracker_file`: load, `change`, write when that changed anything. A file that cannot be
/// parsed is an error.
pub fn edit_tracker(path: &Path, change: impl FnOnce(&mut Value) -> Value) -> Result<FileEdit, String> {
    let _guard = guard(path, &TRACKER_LOCK);
    let mut tracker =
        read_tracker(path).ok_or_else(|| format!("The gender tracker cannot be read: {}", path.display()))?;
    let before = tracker.clone();
    let result = change(&mut tracker);
    normalize_tracker_order(&mut tracker);
    let mut reference = before.clone();
    normalize_tracker_order(&mut reference);
    let changed = reference != tracker;
    if changed {
        write_tracker(path, &mut tracker).map_err(|e| e.to_string())?;
    }
    Ok(FileEdit { changed, result, before, tracker })
}

/// `undo_gender_edit`: the names an edit changed get their earlier state back.
pub fn undo_edit(path: &Path, before: &Value, after: &Value) -> Result<Value, UndoProblem> {
    let _guard = guard(path, &TRACKER_LOCK);
    let current = read_tracker(path).ok_or(UndoProblem::Unreadable)?;
    let mut restored = crate::relations_tracking::restore_parts(&current, before, after)?;
    write_tracker(path, &mut restored).map_err(|_| UndoProblem::Unreadable)?;
    Ok(restored)
}

/// The chapter of a gender set by hand.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenderChapter {
    pub index: Value,
    pub num: Value,
    pub file: String,
}

/// `set_tracker_gender`. Without a chapter: the gender for every chapter (the name's decision,
/// "exclude" included; "auto" clears it). With one: that chapter's observations become one set by
/// hand, which a later extraction of it keeps, and the name's decision goes back to auto; "auto"
/// removes the chapter's observations. True when something changed.
pub fn set_tracker_gender(
    tracker: &mut Value,
    raw_name: &str,
    translated: &str,
    value: &str,
    chapter: Option<&GenderChapter>,
) -> bool {
    let raw = py_text::strip(raw_name);
    let mut wanted = normalize_gender(value);
    if is_unknown_gender(&wanted) {
        wanted = "auto".into();
    }
    if raw.is_empty() || !valid_decision(&wanted) || (wanted == EXCLUDE_DECISION && chapter.is_some()) {
        return false;
    }
    let source_path = text(tracker.get("source_path"));
    if !tracker.get("entries").is_some_and(Value::is_object) {
        tracker["entries"] = json!({});
    }
    let entries = tracker["entries"].as_object_mut().expect("object");
    let key = tracker_key(raw);
    if !entries.get(&key).is_some_and(Value::is_object) {
        if wanted == "auto" {
            return false;
        }
        entries.insert(key.clone(), new_entry(raw, translated));
    }
    let item = &mut entries[&key];
    let before = item.clone();
    if !translated.is_empty() && text(item.get("translated_name")).is_empty() {
        item["translated_name"] = json!(translated);
    }
    let Some(at) = chapter else {
        item["decision"] = json!(wanted);
        return *item != before;
    };
    let (mut index, mut file) = (at.index.clone(), basename(&at.file));
    let mut kept: Vec<Value> = Vec::new();
    for o in item.get("occurrences").and_then(Value::as_array).into_iter().flatten() {
        let own = basename(&text(o.get("chapter_file")));
        if same_chapter_num(o.get("chapter_num"), Some(&at.num)) && (file.is_empty() || own.is_empty() || own == file) {
            if index.is_null() {
                index = o.get("chapter_index").cloned().unwrap_or(Value::Null);
            }
            if file.is_empty() {
                file = own;
            }
            continue;
        }
        kept.push(o.clone());
    }
    if wanted != "auto" {
        kept.push(json!({
            "raw_name": item.get("raw_name").filter(|r| !text(Some(r)).is_empty()).cloned().unwrap_or(json!(raw)),
            "gender": wanted,
            "chapter_index": index,
            "chapter_num": at.num,
            "chapter_file": file,
            "source_path": source_path,
            "translated_name": item.get("translated_name").cloned().unwrap_or(json!("")),
            "manual": true,
        }));
        if !item.get("genders").is_some_and(Value::is_object) {
            item["genders"] = json!({});
        }
        let seen = json!({"first_seen_chapter": at.num, "first_seen_file": file});
        item["genders"].as_object_mut().expect("object").entry(wanted).or_insert(seen);
        if normalized_decision(Some(item)) != "auto" {
            item["decision"] = json!("auto");
        }
    }
    let seen: Vec<String> = kept.iter().map(|o| normalize_gender(&text(o.get("gender")))).collect();
    if let Some(genders) = item.get_mut("genders").and_then(Value::as_object_mut) {
        genders.retain(|g, _| seen.contains(&normalize_gender(g)));
    }
    item["occurrences"] = Value::Array(kept);
    *item != before
}

fn new_entry(raw: &str, translated: &str) -> Value {
    json!({
        "raw_name": raw,
        "translated_name": translated,
        "decision": "auto",
        "genders": {},
        "occurrences": [],
        "changes": [],
    })
}

pub fn tracker_entry<'a>(tracker: &'a Value, raw_name: &str) -> Option<&'a Value> {
    tracker
        .get("entries")?
        .get(tracker_key(raw_name))
        .filter(|e| e.is_object())
}

fn same_chapter_num(a: Option<&Value>, b: Option<&Value>) -> bool {
    match (num(a), num(b)) {
        (Some(a), Some(b)) => a == b,
        _ => py_str(a) == py_str(b),
    }
}

/// `chapter_has_manual_gender`: a gender set by hand for this chapter (extraction leaves it alone).
pub fn chapter_has_manual_gender(item: Option<&Value>, chapter_num: Option<i64>, chapter_file: &str) -> bool {
    let file = basename(chapter_file);
    let chapter_num = json!(chapter_num);
    item.and_then(|i| i.get("occurrences"))
        .and_then(Value::as_array)
        .is_some_and(|occ| {
            occ.iter().any(|o| {
                o.get("manual").and_then(Value::as_bool).unwrap_or(false)
                    && same_chapter_num(o.get("chapter_num"), Some(&chapter_num))
                    && (file.is_empty()
                        || text(o.get("chapter_file")).is_empty()
                        || basename(&text(o.get("chapter_file"))) == file)
            })
        })
}

/// Where one extraction result was observed.
#[derive(Debug, Clone, Default)]
pub struct ChapterRef {
    pub index: Option<i64>,
    pub num: Option<i64>,
    pub file: String,
}

/// One extracted entry, as the tracker sees it.
#[derive(Debug, Clone)]
pub struct Observed<'a> {
    pub raw_name: &'a str,
    pub translated_name: &'a str,
    pub gender: &'a str,
    pub entry_type: &'a str,
}

/// `_entry_type_has_gender`: the entry type's "has gender" column (enabled or not). A row without a type
/// is a character. This app also writes "Character", so another case is the same type.
pub fn type_has_gender(types: &[EntryTypeConfig], entry_type: &str) -> bool {
    let key = if entry_type.is_empty() { "character" } else { py_text::strip(entry_type) };
    types
        .iter()
        .find(|t| t.name == key)
        .or_else(|| types.iter().find(|t| t.name.eq_ignore_ascii_case(key)))
        .is_some_and(|t| t.has_gender)
}

/// `_gender_is_trackable`.
fn trackable(g: &str) -> bool {
    !matches!(g, "" | "unknown" | "n/a" | "na" | "none" | "-")
}

/// `update_gender_tracker` on a tracker value: records which chapter observed each gendered
/// raw-name variant; True when something was added.
pub fn record_observations(
    tracker: &mut Value,
    entries: &[Observed<'_>],
    types: &[EntryTypeConfig],
    chapter: &ChapterRef,
    source_path: &str,
    glossary_path: &str,
) -> bool {
    let Some(root) = tracker.as_object_mut() else { return false };
    root.insert("source_path".into(), json!(source_path));
    root.insert("glossary_path".into(), json!(glossary_path));
    if !root.get("entries").is_some_and(Value::is_object) {
        root.insert("entries".into(), json!({}));
    }
    let tracker_entries = root.get_mut("entries").and_then(Value::as_object_mut).expect("entries");
    let chapter_file = basename(&chapter.file);
    let num_json = chapter.num.map(|n| json!(n)).unwrap_or(Value::Null);
    let idx_json = chapter.index.map(|n| json!(n)).unwrap_or(Value::Null);
    let mut changed = false;
    for e in entries {
        if !type_has_gender(types, e.entry_type) {
            continue;
        }
        let raw = e.raw_name.trim();
        let gender = normalize_gender(e.gender);
        if raw.is_empty() || !trackable(&gender) {
            continue;
        }
        let key = tracker_key(raw);
        if chapter_has_manual_gender(tracker_entries.get(&key), chapter.num, &chapter.file) {
            continue;
        }
        let item = tracker_entries.entry(key).or_insert_with(|| new_entry(raw, e.translated_name));
        let Some(obj) = item.as_object_mut() else { continue };
        obj.entry("decision").or_insert(json!("auto"));
        if !e.translated_name.is_empty() && text(obj.get("translated_name")).is_empty() {
            obj.insert("translated_name".into(), json!(e.translated_name));
        }
        if !obj.get("genders").is_some_and(Value::is_object) {
            obj.insert("genders".into(), json!({}));
        }
        if let Some(g) = obj.get_mut("genders").and_then(Value::as_object_mut) {
            g.entry(gender.clone()).or_insert_with(|| {
                json!({"first_seen_chapter": num_json.clone(), "first_seen_file": chapter.file.clone()})
            });
        }
        let sig = (gender.clone(), py_str(Some(&num_json)), chapter_file.clone());
        let occ = obj.entry("occurrences").or_insert_with(|| json!([]));
        if !occ.is_array() {
            *occ = json!([]);
        }
        let occ = occ.as_array_mut().expect("occurrences");
        let exists = occ.iter().any(|o| {
            (text(o.get("gender")), py_str(o.get("chapter_num")), text(o.get("chapter_file"))) == sig
        });
        if exists {
            continue;
        }
        occ.push(json!({
            "raw_name": raw,
            "gender": gender,
            "chapter_index": idx_json.clone(),
            "chapter_num": num_json.clone(),
            "chapter_file": chapter_file,
            "source_path": source_path,
            "translated_name": e.translated_name,
        }));
        changed = true;
    }
    changed
}

/// `update_gender_tracker`: records the observations in the glossary's tracker file (nothing with
/// "Skip Gender Tracking" on). True when the file changed.
pub fn update_tracker_file(
    config: &ConfigStore,
    glossary_path: &Path,
    source_path: &str,
    entries: &[Observed<'_>],
    chapter: &ChapterRef,
) -> std::io::Result<bool> {
    if tracking_disabled(config) || entries.is_empty() {
        return Ok(false);
    }
    let types = crate::glossary_output::custom_entry_types(config);
    let path = tracker_path_for_glossary(glossary_path);
    let _guard = guard(&path, &TRACKER_LOCK);
    let mut tracker = load_tracker(&path);
    let changed = record_observations(
        &mut tracker,
        entries,
        &types,
        chapter,
        source_path,
        &glossary_path.to_string_lossy(),
    );
    if changed {
        write_tracker(&path, &mut tracker)?;
    }
    Ok(changed)
}

/// `sync_gender_tracker_with_glossary`: tracker raw / translated names follow the saved glossary.
/// `glossary` is `(entry type, raw name, translated name)`.
pub fn sync_names(tracker: &mut Value, glossary: &[(String, String, String)], types: &[EntryTypeConfig]) -> bool {
    let mut canonical: std::collections::HashMap<String, (String, String)> = Default::default();
    for (ty, raw, tr) in glossary {
        if !type_has_gender(types, ty) {
            continue;
        }
        let (raw, tr) = (raw.trim(), tr.trim());
        if !raw.is_empty() && !tr.is_empty() {
            canonical.entry(tracker_key(raw)).or_insert((raw.to_string(), tr.to_string()));
        }
    }
    let Some(entries) = tracker.get_mut("entries").and_then(Value::as_object_mut) else {
        return false;
    };
    let mut changed = false;
    for (key, (raw, tr)) in &canonical {
        let Some(item) = entries.get_mut(key).and_then(Value::as_object_mut) else { continue };
        for (field, want) in [("raw_name", raw), ("translated_name", tr)] {
            if item.get(field).and_then(Value::as_str) != Some(want.as_str()) {
                item.insert(field.into(), json!(want));
                changed = true;
            }
        }
        if let Some(occ) = item.get_mut("occurrences").and_then(Value::as_array_mut) {
            for o in occ.iter_mut().filter_map(Value::as_object_mut) {
                for (field, want) in [("raw_name", raw), ("translated_name", tr)] {
                    if o.get(field).and_then(Value::as_str) != Some(want.as_str()) {
                        o.insert(field.into(), json!(want));
                        changed = true;
                    }
                }
            }
        }
    }
    changed
}

/// `sync_gender_tracker_with_glossary` on the glossary's tracker file (only when it exists).
pub fn sync_tracker_file(
    config: &ConfigStore,
    glossary_path: &Path,
    glossary: &[(String, String, String)],
) -> std::io::Result<bool> {
    let path = tracker_path_for_glossary(glossary_path);
    if tracking_disabled(config) || glossary.is_empty() || !path.exists() {
        return Ok(false);
    }
    let types = crate::glossary_output::custom_entry_types(config);
    let _guard = guard(&path, &TRACKER_LOCK);
    let mut tracker = load_tracker(&path);
    let changed = sync_names(&mut tracker, glossary, &types);
    if changed {
        write_tracker(&path, &mut tracker)?;
    }
    Ok(changed)
}

/// `set_gender_tracker_decisions`: the Glossary Editor's per-name decision (auto / male / female / exclude)
/// for every chapter, for names the tracker already has. True when the file changed.
pub fn set_decisions(config: &ConfigStore, glossary_path: &Path, decisions: &[(String, String)]) -> std::io::Result<bool> {
    let path = tracker_path_for_glossary(glossary_path);
    if tracking_disabled(config) || decisions.is_empty() || !path.exists() {
        return Ok(false);
    }
    let _guard = guard(&path, &TRACKER_LOCK);
    let mut tracker = load_tracker(&path);
    let mut changed = false;
    if let Some(entries) = tracker.get_mut("entries").and_then(Value::as_object_mut) {
        for (raw, requested) in decisions {
            let Some(item) = entries.get_mut(&tracker_key(raw)).and_then(Value::as_object_mut) else {
                continue;
            };
            let mut d = normalize_gender(requested);
            if is_unknown_gender(&d) || !valid_decision(&d) {
                d = "auto".into();
            }
            if item.get("decision").and_then(Value::as_str) != Some(d.as_str()) {
                item.insert("decision".into(), json!(d));
                changed = true;
            }
        }
    }
    if changed {
        write_tracker(&path, &mut tracker)?;
    }
    Ok(changed)
}

// ---------------------------------------------------------------------------------------------
// Reading a tracker entry
// ---------------------------------------------------------------------------------------------

/// `normalized_decision`.
pub fn normalized_decision(entry: Option<&Value>) -> String {
    let d = entry
        .and_then(|e| e.get("decision"))
        .and_then(Value::as_str)
        .map(normalize_gender)
        .unwrap_or_else(|| "auto".into());
    if valid_decision(&d) {
        d
    } else {
        "auto".into()
    }
}

/// `gender_excluded`: the entry's decision is "Exclude Gender Column": no gender, ever.
pub fn gender_excluded(entry: Option<&Value>) -> bool {
    normalized_decision(entry) == EXCLUDE_DECISION
}

/// `normalized_occurrences`: known genders only, one per (gender, chapter, file).
pub fn normalized_occurrences(entry: Option<&Value>) -> Vec<(&Value, String)> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let Some(occ) = entry.and_then(|e| e.get("occurrences")).and_then(Value::as_array) else {
        return out;
    };
    for o in occ.iter().filter(|o| o.is_object()) {
        let g = normalize_gender(&text(o.get("gender")));
        if is_unknown_gender(&g) {
            continue;
        }
        let sig = (g.clone(), py_str(o.get("chapter_num")), basename(&text(o.get("chapter_file"))));
        if seen.insert(sig) {
            out.push((o, g));
        }
    }
    out
}

/// `gender_counts`, in first-seen order.
pub fn gender_counts(entry: Option<&Value>) -> Vec<(String, usize)> {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for (_, g) in normalized_occurrences(entry) {
        match counts.iter_mut().find(|(k, _)| *k == g) {
            Some((_, n)) => *n += 1,
            None => counts.push((g, 1)),
        }
    }
    counts
}

fn count_of(counts: &[(String, usize)], g: &str) -> usize {
    counts.iter().find(|(k, _)| k == g).map(|(_, n)| *n).unwrap_or(0)
}

/// `has_binary_conflict`: both male and female were observed.
pub fn has_binary_conflict(entry: Option<&Value>) -> bool {
    let c = gender_counts(entry);
    count_of(&c, "male") > 0 && count_of(&c, "female") > 0
}

/// `rare_genders`: genders seen in at most `threshold` of the observations, except the bias.
pub fn rare_genders(entry: Option<&Value>, threshold: f64, bias: &str) -> Vec<String> {
    if threshold <= 0.0 {
        return Vec::new();
    }
    let counts = gender_counts(entry);
    let total: usize = counts.iter().map(|(_, n)| n).sum();
    if total == 0 {
        return Vec::new();
    }
    counts
        .into_iter()
        .filter(|(g, n)| g != bias && (*n as f64 / total as f64) <= threshold)
        .map(|(g, _)| g)
        .collect()
}

/// `automatic_storage_gender`: the more often observed binary gender; a tie keeps the existing
/// value, else the earliest observation.
pub fn automatic_storage_gender(entry: Option<&Value>, existing: &str) -> String {
    let counts = gender_counts(entry);
    let (m, f) = (count_of(&counts, "male"), count_of(&counts, "female"));
    let highest = m.max(f);
    if highest == 0 {
        return normalize_gender(existing);
    }
    if m != f {
        return if m > f { "male".into() } else { "female".into() };
    }
    let existing = normalize_gender(existing);
    if is_binary(&existing) {
        return existing;
    }
    normalized_occurrences(entry)
        .into_iter()
        .map(|(_, g)| g)
        .find(|g| is_binary(g))
        .unwrap_or_else(|| "male".into())
}

/// `resolved_storage_gender`: the decision, else the automatic storage gender.
pub fn resolved_storage_gender(entry: Option<&Value>, existing: &str) -> String {
    let d = normalized_decision(entry);
    if is_binary(&d) {
        return d;
    }
    if d == EXCLUDE_DECISION {
        return String::new();
    }
    automatic_storage_gender(entry, existing)
}

/// `automatic_chapter_gender`: without the rare genders (when anything is left), the gender seen in
/// this chapter file, else the latest one at or before this chapter number, else the last one.
pub fn automatic_chapter_gender(
    entry: Option<&Value>,
    chapter_num: Option<f64>,
    chapter_file: &str,
    threshold: f64,
    bias: &str,
) -> Option<String> {
    let mut occ = normalized_occurrences(entry);
    let rare = rare_genders(entry, threshold, bias);
    if !rare.is_empty() {
        let kept: Vec<_> = occ.iter().filter(|(_, g)| !rare.contains(g)).cloned().collect();
        if !kept.is_empty() {
            occ = kept;
        }
    }
    if occ.is_empty() {
        return None;
    }
    let file = basename(chapter_file);
    if !file.is_empty() {
        if let Some((_, g)) = occ.iter().rev().find(|(o, _)| basename(&text(o.get("chapter_file"))) == file) {
            return Some(g.clone());
        }
    }
    if let Some(num) = chapter_num {
        let mut best: Option<(f64, &String)> = None;
        for (o, g) in &occ {
            let Some(n) = o.get("chapter_num").and_then(|v| match v {
                Value::Number(n) => n.as_f64(),
                Value::String(s) => s.trim().parse().ok(),
                _ => None,
            }) else {
                continue;
            };
            let later = match best {
                Some((b, _)) => n >= b,
                None => true,
            };
            if n <= num && later {
                best = Some((n, g));
            }
        }
        if let Some((_, g)) = best {
            return Some(g.clone());
        }
    }
    occ.last().map(|(_, g)| g.clone())
}

/// `effective_gender`: the decision, else the chapter's automatic gender, else the storage gender,
/// else the stored gender (all lower case).
pub fn effective_gender(
    entry: Option<&Value>,
    stored: &str,
    chapter_num: Option<f64>,
    chapter_file: &str,
    threshold: f64,
    bias: &str,
) -> String {
    let d = normalized_decision(entry);
    if is_binary(&d) {
        return d;
    }
    if d == EXCLUDE_DECISION {
        // not the stored gender either: that is what the decision excludes
        return String::new();
    }
    if let Some(g) = automatic_chapter_gender(entry, chapter_num, chapter_file, threshold, bias) {
        if !g.is_empty() {
            return g;
        }
    }
    let r = resolved_storage_gender(entry, stored);
    if !r.is_empty() {
        return r;
    }
    normalize_gender(stored)
}

/// The tracker settings a translation request applies to its glossary genders.
#[derive(Debug, Clone)]
pub struct GenderContext {
    pub tracker: Value,
    pub threshold: f64,
    pub bias: String,
    pub chapter_num: Option<f64>,
    pub chapter_file: String,
    /// The book title and metadata belong to no chapter: the gender seen most often counts
    /// (`use_storage_gender`).
    pub use_storage: bool,
}

impl GenderContext {
    /// The glossary's tracker with this chapter's place, or None when there is no tracker (or
    /// tracking is off).
    pub fn for_chapter(config: &ConfigStore, glossary_path: &Path, chapter_num: Option<f64>, chapter_file: &str) -> Option<Self> {
        Some(Self {
            tracker: load_for_glossary(config, glossary_path)?,
            threshold: noise_threshold(config),
            bias: tracking_bias(config),
            chapter_num,
            chapter_file: basename(chapter_file),
            use_storage: false,
        })
    }

    /// The tracker for a request ([`RequestChapter`]).
    pub fn for_request(config: &ConfigStore, glossary_path: &Path, chapter: Option<&RequestChapter>) -> Option<Self> {
        let (num, file, use_storage) = chapter.map_or((None, "", false), |c| (c.num, c.file.as_str(), c.whole_book));
        Some(Self { use_storage, ..Self::for_chapter(config, glossary_path, num, file)? })
    }

    fn chapter_gender(&self, entry: Option<&Value>) -> Option<String> {
        if self.use_storage {
            return Some(resolved_storage_gender(entry, "")).filter(|g| !g.is_empty());
        }
        automatic_chapter_gender(entry, self.chapter_num, &self.chapter_file, self.threshold, &self.bias)
    }

    /// glossary_compressor `_gender_variant_allowed`: whether a row with this gender is sent, when
    /// the glossary has `available` gender variants of the name.
    pub fn variant_allowed(&self, raw_name: &str, gender: &str, available: &[String]) -> bool {
        let actual = normalize_gender(gender);
        if !trackable(&actual) {
            return true;
        }
        let entry = tracker_entry(&self.tracker, raw_name);
        let decision = normalized_decision(entry);
        if entry.is_some() && available.len() <= 1 {
            return true;
        }
        if is_binary(&decision) {
            return actual == decision;
        }
        if decision == EXCLUDE_DECISION {
            // one row survives (the most observed gender's), sent without a gender
            let carrier = automatic_storage_gender(entry, "");
            return !available.contains(&carrier) || actual == carrier;
        }
        if self.threshold >= 1.0 && self.bias == "none" {
            return true;
        }
        if rare_genders(entry, self.threshold, &self.bias).contains(&actual) {
            return self.bias != "none" && !available.contains(&self.bias);
        }
        let Some(wanted) = self.chapter_gender(entry) else {
            return true;
        };
        if !available.contains(&wanted) {
            return true;
        }
        actual == wanted
    }

    /// glossary_compressor `_gender_excluded_for`: the name's decision is "Exclude Gender Column",
    /// so its row is sent without a gender.
    pub fn excluded(&self, raw_name: &str) -> bool {
        gender_excluded(tracker_entry(&self.tracker, raw_name))
    }

    /// glossary_compressor `_emitted_gender`: the gender a surviving row is sent with (lower case).
    pub fn emitted_gender(&self, raw_name: &str, stored: &str, available: &[String]) -> String {
        let Some(entry) = tracker_entry(&self.tracker, raw_name) else {
            return normalize_gender(stored);
        };
        if available.len() > 1 && normalized_decision(Some(entry)) == "auto" {
            return normalize_gender(stored);
        }
        if self.use_storage {
            let gender = resolved_storage_gender(Some(entry), stored);
            return if gender.is_empty() && !gender_excluded(Some(entry)) { normalize_gender(stored) } else { gender };
        }
        effective_gender(Some(entry), stored, self.chapter_num, &self.chapter_file, self.threshold, &self.bias)
    }
}

// ---------------------------------------------------------------------------------------------
// The "Resolve Tracked Gender" editor (PySide6 `editor_gender_status`, `glossary_document`)
// ---------------------------------------------------------------------------------------------

/// The resolution dialog's decisions: `(stored value, label)`.
pub const DECISION_CHOICES: [(&str, &str); 4] =
    [("auto", "Auto"), ("male", "Male"), ("female", "Female"), (EXCLUDE_DECISION, "Exclude Gender Column")];

/// Python's `str.title()`.
fn title(text: &str) -> String {
    let mut out = String::new();
    let mut prev_letter = false;
    for c in text.chars() {
        if c.is_alphabetic() {
            if prev_letter {
                out.extend(c.to_lowercase());
            } else {
                out.extend(c.to_uppercase());
            }
            prev_letter = true;
        } else {
            out.push(c);
            prev_letter = false;
        }
    }
    out
}

/// `rarity_stats`: `[(gender, count, total, ratio)]` in first-seen order.
pub fn rarity_stats(entry: Option<&Value>) -> Vec<(String, usize, usize, f64)> {
    let counts = gender_counts(entry);
    let total: usize = counts.iter().map(|(_, n)| n).sum();
    if total == 0 {
        return Vec::new();
    }
    counts.into_iter().map(|(g, n)| (g, n, total, n as f64 / total as f64)).collect()
}

/// `viable_binary_genders` (`threshold` as a 0..1 fraction), in BINARY_GENDERS order.
pub fn viable_binary_genders(entry: Option<&Value>, threshold: f64, bias: &str) -> Vec<String> {
    let counts = gender_counts(entry);
    let observed: Vec<String> =
        BINARY_GENDERS.iter().filter(|g| count_of(&counts, g) > 0).map(|g| g.to_string()).collect();
    if observed.is_empty() {
        return observed;
    }
    let bias = normalize_bias(bias);
    if threshold >= 1.0 && bias == "none" {
        return observed;
    }
    let rare = rare_genders(entry, threshold, &bias);
    let viable: Vec<String> = observed.iter().filter(|g| !rare.contains(g)).cloned().collect();
    if viable.is_empty() {
        observed
    } else {
        viable
    }
}

/// `editor_gender_status`: the decision, conflict and the label the glossary editor shows.
pub fn editor_gender_status(entry: Option<&Value>, stored: &str, threshold: f64, bias: &str) -> Value {
    let decision = normalized_decision(entry);
    let conflict = has_binary_conflict(entry);
    let storage = resolved_storage_gender(entry, stored);
    let viable = viable_binary_genders(entry, threshold, bias);
    let unresolved = conflict && decision == "auto";
    let label = if is_binary(&decision) {
        title(&decision)
    } else if decision == EXCLUDE_DECISION {
        String::new()
    } else if unresolved && viable.len() > 1 {
        "Male / Female".into()
    } else if unresolved && viable.len() == 1 {
        format!("{}*", title(&viable[0]))
    } else {
        if storage.is_empty() { title(&normalize_gender(stored)) } else { title(&storage) }
    };
    let mut stats = serde_json::Map::new();
    for (g, count, total, ratio) in rarity_stats(entry) {
        stats.insert(g, json!({"count": count, "total": total, "ratio": ratio}));
    }
    json!({
        "decision": decision,
        "conflict": conflict,
        "unresolved": unresolved,
        "excluded": decision == EXCLUDE_DECISION,
        "storage_gender": storage,
        "viable_genders": viable,
        "label": label,
        "stats": stats,
    })
}

/// `can_resolve_gender`: a tracked conflict, or an excluded name (so the decision can change back).
pub fn can_resolve_gender(status: &Value) -> bool {
    status.get("conflict").and_then(Value::as_bool).unwrap_or(false)
        || status.get("excluded").and_then(Value::as_bool).unwrap_or(false)
}

/// `occurrence_bounds`: the first and last observation of `gender`.
pub fn occurrence_bounds<'a>(entry: Option<&'a Value>, gender: &str) -> (Option<&'a Value>, Option<&'a Value>) {
    let wanted = normalize_gender(gender);
    let matches: Vec<&Value> =
        normalized_occurrences(entry).into_iter().filter(|(_, g)| *g == wanted).map(|(o, _)| o).collect();
    (matches.first().copied(), matches.last().copied())
}

/// `format_tracker_location`: "chapter N · file", or "—".
pub fn format_tracker_location(occurrence: Option<&Value>) -> String {
    let Some(o) = occurrence.filter(|o| o.is_object()) else { return "—".into() };
    let mut parts = Vec::new();
    match o.get("chapter_num") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s.is_empty() => {}
        Some(v) => parts.push(format!("chapter {}", text(Some(v)))),
    }
    let file = text(o.get("chapter_file")).trim().to_string();
    if !file.is_empty() {
        parts.push(file);
    }
    if parts.is_empty() {
        "—".into()
    } else {
        parts.join(" · ")
    }
}

/// `current_gender_decision`: auto / male / female / exclude.
pub fn current_gender_decision(entry: Option<&Value>) -> String {
    let d = normalize_gender(&entry.and_then(|e| e.get("decision")).map(|v| text(Some(v))).unwrap_or_else(|| "auto".into()));
    if valid_decision(&d) {
        d
    } else {
        "auto".into()
    }
}

/// `gender_resolution_summary` plus the dialog's text lines (`gender_settings_labels`,
/// `gender_history_line`, `gender_flip_line`): everything the "Resolve Tracked Gender" dialog shows.
/// `threshold_percent` is `glossary_gender_noise_threshold`.
pub fn gender_resolution_summary(entry: Option<&Value>, stored: &str, threshold_percent: f64, bias: &str) -> Value {
    let threshold = normalize_threshold(threshold_percent);
    let bias = normalize_bias(bias);
    let mut automatic = entry.cloned().filter(Value::is_object).unwrap_or_else(|| json!({}));
    automatic["decision"] = json!("auto");
    let status = editor_gender_status(Some(&automatic), stored, threshold, &bias);
    let stats = rarity_stats(Some(&automatic));
    let total: usize = stats.iter().map(|(_, n, _, _)| n).sum();
    let mut history = Vec::new();
    for g in BINARY_GENDERS {
        let (count, ratio) = stats.iter().find(|(k, ..)| k == g).map(|(_, n, _, r)| (*n, *r)).unwrap_or((0, 0.0));
        let (first, last) = occurrence_bounds(Some(&automatic), g);
        history.push(format!(
            "{}: {count}/{total} ({:.1}%)  ·  first {}  ·  last {}",
            title(g),
            ratio * 100.0,
            format_tracker_location(first),
            format_tracker_location(last)
        ));
    }
    let changes: Vec<&Value> = automatic
        .get("changes")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter(|c| c.is_object()).collect())
        .unwrap_or_default();
    let latest: Vec<&Value> = changes.iter().rev().take(5).copied().collect();
    let flip_lines: Vec<String> = latest
        .iter()
        .map(|c| {
            let side = |k: &str| {
                let t = title(&normalize_gender(&text(c.get(k))));
                if t.is_empty() {
                    "?".to_string()
                } else {
                    t
                }
            };
            format!("• {} → {} · {}", side("from"), side("to"), format_tracker_location(Some(c)))
        })
        .collect();
    let bias_label = match title(&bias.replace('_', " ")).as_str() {
        "None" => "No Bias".to_string(),
        other => other.to_string(),
    };
    let calculated = resolved_storage_gender(Some(&automatic), stored);
    json!({
        "status": status,
        "current_decision": current_gender_decision(entry),
        "can_resolve": can_resolve_gender(&editor_gender_status(entry, stored, threshold, &bias)),
        "calculated_auto_gender": calculated,
        "calculated_auto_label": title(&calculated),
        "editor_label": status["label"],
        "threshold_percent": format!("{:.0}", threshold * 100.0),
        "bias_label": bias_label,
        "total": total,
        "history_lines": history,
        "flip_count": changes.len(),
        "flip_lines": flip_lines,
        "decisions": DECISION_CHOICES.iter().map(|(v, l)| json!({"value": v, "label": l})).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn types() -> Vec<EntryTypeConfig> {
        crate::glossary_output::entry_types_from_value(None)
    }

    fn obs<'a>(raw: &'a str, gender: &'a str) -> Observed<'a> {
        Observed { raw_name: raw, translated_name: "Lin", gender, entry_type: "character" }
    }

    fn ch(n: i64) -> ChapterRef {
        ChapterRef { index: Some(n - 1), num: Some(n), file: format!("OEBPS/ch{n:03}.xhtml") }
    }

    fn tracker_with(genders: &[&str]) -> Value {
        let mut t = json!({"version": 2, "entries": {}});
        for (i, g) in genders.iter().enumerate() {
            record_observations(&mut t, &[obs("린", g)], &types(), &ch(i as i64 + 1), "book.epub", "glossary.csv");
        }
        t
    }

    #[test]
    fn tracker_path_matches_pyside6() {
        assert_eq!(
            tracker_path_for_glossary(Path::new("out/glossary.csv")),
            Path::new("out").join("gender_gender_tracker.json")
        );
        assert_eq!(
            tracker_path_for_glossary(Path::new("out/Book_glossary.csv")),
            Path::new("out").join("Book_gender_tracker.json")
        );
    }

    #[test]
    fn observations_are_recorded_once_per_chapter_with_changes() {
        let mut t = tracker_with(&["Male", "male", "Female"]);
        let e = tracker_entry(&t, "린").unwrap();
        assert_eq!(e["occurrences"].as_array().unwrap().len(), 3);
        assert_eq!(e["occurrences"][0]["chapter_file"], "ch001.xhtml");
        // the same gender in the same chapter is not recorded twice
        assert!(!record_observations(&mut t, &[obs("린", "male")], &types(), &ch(1), "b", "g"));
        // a type without a gender column and an unknown gender are not tracked
        let other = Observed { entry_type: "term", ..obs("검", "male") };
        assert!(!record_observations(&mut t, &[other, obs("수", "unknown")], &types(), &ch(4), "b", "g"));
        normalize_tracker_order(&mut t);
        let e = tracker_entry(&t, "린").unwrap();
        assert_eq!(e["changes"].as_array().unwrap().len(), 1);
        assert_eq!(e["changes"][0]["to"], "female");
        assert!(has_binary_conflict(Some(e)));
    }

    #[test]
    fn manual_chapter_genders_are_kept() {
        let mut t = tracker_with(&["male"]);
        t["entries"]["린"]["occurrences"][0]["manual"] = json!(true);
        assert!(!record_observations(&mut t, &[obs("린", "female")], &types(), &ch(1), "b", "g"));
    }

    #[test]
    fn rare_flips_follow_the_threshold_and_bias() {
        // 9 male chapters, 1 female: female is 10% and rare at the default 10%
        let mut g = vec!["male"; 9];
        g.push("female");
        let t = tracker_with(&g);
        let e = tracker_entry(&t, "린");
        assert_eq!(rare_genders(e, 0.10, "none"), vec!["female".to_string()]);
        // chapter 10 observed female, but the flip is noise
        assert_eq!(effective_gender(e, "", Some(10.0), "ch010.xhtml", 0.10, "none"), "male");
        // Prefer Female never suppresses female
        assert_eq!(effective_gender(e, "", Some(10.0), "ch010.xhtml", 0.10, "female"), "female");
        // 0% keeps every flip
        assert_eq!(effective_gender(e, "", Some(10.0), "ch010.xhtml", 0.0, "none"), "female");
        assert_eq!(effective_gender(e, "", Some(5.0), "", 0.0, "none"), "male");
        assert_eq!(normalize_threshold(10.0), 0.1);
        assert_eq!(normalize_bias("Woman"), "female");
        assert_eq!(normalize_bias("x"), "none");
    }

    #[test]
    fn decisions_win_and_storage_gender_takes_the_majority() {
        let mut t = tracker_with(&["male", "female", "female"]);
        let e = tracker_entry(&t, "린");
        assert_eq!(resolved_storage_gender(e, "male"), "female");
        t["entries"]["린"]["decision"] = json!("male");
        let e = tracker_entry(&t, "린");
        assert_eq!(effective_gender(e, "female", Some(3.0), "", 0.1, "none"), "male");
        // a tie keeps the existing gender
        let t = tracker_with(&["male", "female"]);
        assert_eq!(automatic_storage_gender(tracker_entry(&t, "린"), "female"), "female");
        assert_eq!(automatic_storage_gender(tracker_entry(&t, "린"), ""), "male");
    }

    #[test]
    fn single_rows_are_sent_with_the_chapter_gender() {
        let t = tracker_with(&["male", "male", "female", "female"]);
        let ctx = GenderContext {
            tracker: t,
            threshold: 0.0,
            bias: "none".into(),
            chapter_num: Some(2.0),
            chapter_file: String::new(),
            use_storage: false,
        };
        let one = vec!["female".to_string()];
        assert!(ctx.variant_allowed("린", "female", &one));
        assert_eq!(ctx.emitted_gender("린", "female", &one), "male");
        let ctx = GenderContext { chapter_num: Some(4.0), ..ctx };
        assert_eq!(ctx.emitted_gender("린", "male", &one), "female");
        let book = GenderContext { use_storage: true, ..ctx.clone() };
        assert_eq!(book.emitted_gender("린", "female", &one), "female"); // a tie keeps the stored gender
        // two rows (male and female) of an Auto name: the chapter's own row is kept
        let both = vec!["male".to_string(), "female".to_string()];
        assert!(ctx.variant_allowed("린", "female", &both));
        assert!(!ctx.variant_allowed("린", "male", &both));
        assert_eq!(ctx.emitted_gender("unknown name", "Male", &one), "male");
    }

    #[test]
    fn the_exclude_decision_keeps_one_row_without_a_gender() {
        let mut t = tracker_with(&["male", "male", "male", "female"]);
        t["entries"]["린"]["decision"] = json!("Exclude");
        let entry = tracker_entry(&t, "린");
        assert!(gender_excluded(entry));
        assert_eq!(resolved_storage_gender(entry, "male"), "");
        assert_eq!(effective_gender(entry, "male", Some(1.0), "", 0.1, "none"), "");
        let ctx = GenderContext {
            tracker: t.clone(),
            threshold: 0.0,
            bias: "none".into(),
            chapter_num: Some(4.0),
            chapter_file: String::new(),
            use_storage: false,
        };
        assert!(ctx.excluded("린"));
        // the most observed gender's row carries the name
        let both = vec!["male".to_string(), "female".to_string()];
        assert!(ctx.variant_allowed("린", "male", &both));
        assert!(!ctx.variant_allowed("린", "female", &both));
    }

    #[test]
    fn resolution_summary_matches_the_pyside6_dialog() {
        let mut t = tracker_with(&["male", "male", "female"]);
        let entry = t["entries"]["린"].clone();
        let s = gender_resolution_summary(Some(&entry), "", 10.0, "none");
        assert_eq!(s["calculated_auto_gender"], "male");
        assert_eq!(s["editor_label"], "Male / Female");
        assert_eq!(s["threshold_percent"], "10");
        assert_eq!(s["bias_label"], "No Bias");
        assert_eq!(s["total"], 3);
        assert_eq!(s["current_decision"], "auto");
        assert_eq!(s["can_resolve"], true);
        assert_eq!(
            s["history_lines"][0],
            "Male: 2/3 (66.7%)  ·  first chapter 1 · ch001.xhtml  ·  last chapter 2 · ch002.xhtml"
        );
        assert_eq!(s["history_lines"][1], "Female: 1/3 (33.3%)  ·  first chapter 3 · ch003.xhtml  ·  last chapter 3 · ch003.xhtml");
        assert_eq!(s["flip_count"], entry["changes"].as_array().map(|a| a.len()).unwrap_or(0));
        // a high noise threshold leaves one viable gender: "Male*"
        assert_eq!(gender_resolution_summary(Some(&entry), "", 40.0, "none")["editor_label"], "Male*");
        assert_eq!(gender_resolution_summary(Some(&entry), "", 10.0, "female")["bias_label"], "Female");
        // a decision is shown as the current choice; the summary itself is the Auto view
        t["entries"]["린"]["decision"] = json!("exclude");
        let excluded = gender_resolution_summary(Some(&t["entries"]["린"]), "", 10.0, "none");
        assert_eq!(excluded["current_decision"], "exclude");
        assert_eq!(excluded["can_resolve"], true);
        assert_eq!(excluded["editor_label"], "Male / Female");
        let single = tracker_with(&["female"]);
        assert_eq!(gender_resolution_summary(Some(&single["entries"]["린"]), "", 10.0, "none")["can_resolve"], false);
        assert_eq!(format_tracker_location(None), "—");
        assert_eq!(format_tracker_location(Some(&json!({"chapter_num": 2.5}))), "chapter 2.5");
        assert_eq!(
            gender_resolution_summary(None, "female", 10.0, "none")["history_lines"][0],
            "Male: 0/0 (0.0%)  ·  first —  ·  last —"
        );
    }

    #[test]
    fn sync_and_decisions_rewrite_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let gpath = dir.path().join("glossary.csv");
        let config = ConfigStore::new(crate::db::Db::open_in_memory().unwrap());
        assert!(update_tracker_file(&config, &gpath, "book.epub", &[obs("린", "male")], &ch(1)).unwrap());
        let path = tracker_path_for_glossary(&gpath);
        assert!(path.exists());
        let rows = vec![("character".to_string(), "린".to_string(), "Rin".to_string())];
        assert!(sync_tracker_file(&config, &gpath, &rows).unwrap());
        assert!(set_decisions(&config, &gpath, &[("린".into(), "Female".into())]).unwrap());
        let t = load_tracker(&path);
        assert_eq!(t["entries"]["린"]["translated_name"], "Rin");
        assert_eq!(t["entries"]["린"]["occurrences"][0]["translated_name"], "Rin");
        assert_eq!(t["entries"]["린"]["decision"], "female");
        assert_eq!(t["version"], 2);
        let mut m = serde_json::Map::new();
        m.insert("glossary_skip_gender_tracking".into(), json!(true));
        config.patch(&m).unwrap();
        assert!(!update_tracker_file(&config, &gpath, "b", &[obs("수", "male")], &ch(2)).unwrap());
        assert!(load_for_glossary(&config, &gpath).is_none());
    }
}
