//! Description tracker: the earlier descriptions of glossary entries (`<book>_description_tracker.json` next to the
//! glossary, the relations tracker's folder and stem rule; PySide6 `description_tracking`).
//!
//! Deduplication, the merge of a new extraction and glossary refinement keep one description per entry. With the
//! Description tracker on (Glossary Refinement settings, off by default) every description they drop for an entry
//! of a selected type (Characters / All / Custom) is kept here, oldest first, each text once, never the entry's
//! current description, at most [`MAX_PREVIOUS`]. Refinement sends them as an extra `previous_descriptions`
//! column and Interactive Images "Generate profile" adds them to the entry's glossary text (data only).
//!
//! ```json
//! {"version": 1, "updated_at": "...",
//!  "entries": {"<tracker key>": {"raw_name": "...", "translated_name": "...", "type": "character",
//!              "previous": [{"text": "...", "source": "dedup", "chapter": 12, "recorded_at": "..."}]}}}
//! ```
//! The file is kept as a `serde_json::Value`, so keys this module does not know round-trip.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Map, Value};

pub use crate::gender_tracking::tracker_key;

pub const CONFIG_ENABLE: &str = "glossary_description_tracker";
pub const CONFIG_MODE: &str = "glossary_description_tracker_mode";
pub const CONFIG_CUSTOM_TYPES: &str = "glossary_description_tracker_custom_types";
/// "Max previous descriptions": how many earlier descriptions refinement and Generate profile get (the newest; -1 =
/// all, 0 = none). It never limits what the tracker file keeps.
pub const CONFIG_MAX: &str = "glossary_description_tracker_max";
pub const DEFAULT_MAX: i64 = 3;
pub const MODES: [&str; 3] = ["characters", "all", "custom"];
pub const DEFAULT_MODE: &str = "characters";
pub const TRACKER_SUFFIX: &str = "_description_tracker.json";
pub const TRACKER_BASENAME: &str = "description_tracker.json";
pub const TRACKER_VERSION: i64 = 1;
/// The extra column glossary refinement sends (and strips from the reply).
pub const FIELD: &str = "previous_descriptions";
/// The most earlier descriptions kept per entry (the oldest go first).
pub const MAX_PREVIOUS: usize = 8;
/// How the earlier descriptions are joined in one cell.
pub const SEPARATOR: &str = " | ";
pub const SOURCES: [&str; 4] = ["dedup", "merge", "refinement", "update"];

static TRACKER_LOCK: Mutex<()> = Mutex::new(());

/// The tracker settings of a config: on/off, Characters / All / Custom and the Custom types.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TrackerSettings {
    pub enabled: bool,
    pub mode: String,
    pub custom_types: Vec<String>,
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => matches!(s.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        _ => false,
    }
}

fn type_list(v: Option<&Value>) -> Vec<String> {
    let items: Vec<String> = match v {
        Some(Value::Array(a)) => a.iter().map(|x| x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string())).collect(),
        Some(Value::String(s)) => {
            let t = s.trim();
            match serde_json::from_str::<Value>(t) {
                Ok(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
                _ => t.trim_matches(|c| c == '[' || c == ']').split(',').map(str::to_string).collect(),
            }
        }
        _ => Vec::new(),
    };
    let mut out: Vec<String> = Vec::new();
    for item in items {
        let name = item.trim().trim_matches(|c| c == '\'' || c == '"').trim().to_lowercase();
        if !name.is_empty() && !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

impl TrackerSettings {
    /// From a config map (`glossary_description_tracker*` keys); a missing or unknown mode is Characters.
    pub fn from_map(cfg: &Map<String, Value>) -> Self {
        let mode = cfg.get(CONFIG_MODE).and_then(Value::as_str).unwrap_or("").trim().to_lowercase();
        let mode = if MODES.contains(&mode.as_str()) { mode } else { DEFAULT_MODE.to_string() };
        Self { enabled: truthy(cfg.get(CONFIG_ENABLE)), mode, custom_types: type_list(cfg.get(CONFIG_CUSTOM_TYPES)) }
    }
}

/// "Max previous descriptions" of a config map: how many earlier descriptions of an entry refinement and
/// Interactive Images Generate profile get (-1 = all, 0 = none; unset or unreadable = [`DEFAULT_MAX`]; PySide6
/// `max_previous`).
pub fn max_previous(cfg: &Map<String, Value>) -> i64 {
    let number = match cfg.get(CONFIG_MAX) {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)),
        Some(Value::String(s)) => s.trim().parse::<i64>().ok(),
        _ => None,
    };
    match number {
        Some(n) if n < 0 => -1,
        Some(n) => n,
        None => DEFAULT_MAX,
    }
}

/// The newest `limit` of `items` (oldest first, so the last ones), still oldest first; a negative `limit` keeps
/// them all, 0 none (PySide6 `newest`).
pub fn newest(mut items: Vec<String>, limit: i64) -> Vec<String> {
    if limit < 0 {
        return items;
    }
    let keep = (limit as usize).min(items.len());
    items.split_off(items.len() - keep)
}

/// `X_glossary.csv` -> `X_description_tracker.json`; `glossary.*` -> `description_tracker.json`.
pub fn tracker_path_for_glossary(glossary_path: &Path) -> PathBuf {
    let relations = crate::relations_tracking::tracker_path_for_glossary(glossary_path);
    let dir = relations.parent().map(Path::to_path_buf).unwrap_or_default();
    let name = relations.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    if name.eq_ignore_ascii_case(crate::relations_tracking::TRACKER_BASENAME) {
        return dir.join(TRACKER_BASENAME);
    }
    let stem = name.strip_suffix(crate::relations_tracking::TRACKER_SUFFIX).unwrap_or(&name).to_string();
    dir.join(format!("{stem}{TRACKER_SUFFIX}"))
}

/// True for a description tracker file name (glossary listings skip it).
pub fn is_tracker_file(name: &str) -> bool {
    let base = Path::new(name).file_name().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default();
    base == TRACKER_BASENAME || base.ends_with(TRACKER_SUFFIX)
}

pub fn empty_tracker() -> Value {
    json!({"version": TRACKER_VERSION, "entries": {}})
}

/// The tracker at `path`; a missing or unreadable file is an empty tracker.
pub fn load_tracker(path: &Path) -> Value {
    let Ok(text) = std::fs::read_to_string(path) else { return empty_tracker() };
    match serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')) {
        Ok(mut v) if v.get("entries").is_some_and(Value::is_object) => {
            v["version"] = json!(TRACKER_VERSION);
            v
        }
        _ => empty_tracker(),
    }
}

/// Stamp and atomically write the tracker.
pub fn write_tracker(path: &Path, tracker: &mut Value) -> Result<(), String> {
    tracker["version"] = json!(TRACKER_VERSION);
    tracker["updated_at"] = json!(chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string());
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let text = serde_json::to_string_pretty(tracker).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, path).map_err(|e| e.to_string())
}

fn norm(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn same(a: &str, b: &str) -> bool {
    norm(a).to_lowercase() == norm(b).to_lowercase()
}

/// One glossary row as the tracker sees it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrackedRow {
    pub raw_name: String,
    pub translated_name: String,
    pub kind: String,
    pub description: String,
}

impl TrackedRow {
    fn key(&self) -> String {
        let name = if self.raw_name.trim().is_empty() { &self.translated_name } else { &self.raw_name };
        tracker_key(name)
    }
}

impl From<&crate::glossary::GlossaryTerm> for TrackedRow {
    fn from(t: &crate::glossary::GlossaryTerm) -> Self {
        Self { raw_name: t.source.clone(), translated_name: t.translation.clone(), kind: t.category.clone(), description: t.note.clone() }
    }
}

impl From<&crate::glossary::NewGlossaryTerm> for TrackedRow {
    fn from(t: &crate::glossary::NewGlossaryTerm) -> Self {
        Self { raw_name: t.source.clone(), translated_name: t.translation.clone(), kind: t.category.clone(), description: t.note.clone() }
    }
}

/// Keep `old_text` as an earlier description of `row`. Nothing happens when it is empty, is the row's current
/// description or is kept already. True when the tracker changed (PySide6 `record_previous`).
pub fn record_previous(tracker: &mut Value, row: &TrackedRow, old_text: &str, source: &str, chapter: Option<i64>) -> bool {
    let text = norm(old_text);
    let key = row.key();
    if text.is_empty() || same(&text, &row.description) || key.is_empty() {
        return false;
    }
    if !tracker.get("entries").is_some_and(Value::is_object) {
        tracker["entries"] = json!({});
    }
    let entries = tracker["entries"].as_object_mut().expect("object");
    let slot = entries.entry(key).or_insert_with(|| json!({"previous": []}));
    if !slot.is_object() {
        *slot = json!({"previous": []});
    }
    for (field, value) in [("raw_name", &row.raw_name), ("translated_name", &row.translated_name), ("type", &row.kind)] {
        let value = norm(value);
        if !value.is_empty() {
            slot[field] = json!(value);
        }
    }
    if !slot.get("previous").is_some_and(Value::is_array) {
        slot["previous"] = json!([]);
    }
    let previous = slot["previous"].as_array_mut().expect("array");
    if previous.iter().any(|i| i.get("text").and_then(Value::as_str).is_some_and(|t| same(t, &text))) {
        return false;
    }
    let source = if SOURCES.contains(&source) { source } else { "update" };
    let mut item = json!({"text": text, "source": source,
                          "recorded_at": chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()});
    if let Some(chapter) = chapter {
        item["chapter"] = json!(chapter);
    }
    previous.push(item);
    if previous.len() > MAX_PREVIOUS {
        let cut = previous.len() - MAX_PREVIOUS;
        previous.drain(..cut);
    }
    true
}

/// Remove `row`'s current description from its earlier ones. True when the tracker changed.
pub fn forget_current(tracker: &mut Value, row: &TrackedRow) -> bool {
    let key = row.key();
    let Some(previous) = tracker.get_mut("entries").and_then(|e| e.get_mut(&key)).and_then(|s| s.get_mut("previous")).and_then(Value::as_array_mut) else {
        return false;
    };
    let before = previous.len();
    previous.retain(|i| !i.get("text").and_then(Value::as_str).is_some_and(|t| same(t, &row.description)));
    previous.len() != before
}

/// The earlier descriptions kept for `raw_name`, oldest first, without `current`.
pub fn previous_descriptions(tracker: &Value, raw_name: &str, current: &str) -> Vec<String> {
    let key = tracker_key(raw_name);
    let mut out: Vec<String> = Vec::new();
    if key.is_empty() {
        return out;
    }
    let items = tracker.get("entries").and_then(|e| e.get(&key)).and_then(|s| s.get("previous")).and_then(Value::as_array);
    for item in items.into_iter().flatten() {
        let text = norm(item.get("text").and_then(Value::as_str).or_else(|| item.as_str()).unwrap_or(""));
        if !text.is_empty() && !same(&text, current) && out.iter().all(|seen| !same(&text, seen)) {
            out.push(text);
        }
    }
    out
}

/// The `previous_descriptions` cell of a row: its newest `limit` earlier descriptions ([`max_previous`], oldest
/// first) joined with `" | "`.
pub fn refinement_cell(tracker: &Value, raw_name: &str, current: &str, limit: i64) -> String {
    newest(previous_descriptions(tracker, raw_name, current), limit).join(SEPARATOR)
}

/// True when the tracker keeps any earlier description (PySide6 `has_entries`).
pub fn has_entries(tracker: &Value) -> bool {
    tracker
        .get("entries")
        .and_then(Value::as_object)
        .is_some_and(|e| e.values().any(|s| s.get("previous").and_then(Value::as_array).is_some_and(|p| !p.is_empty())))
}

/// Keep the descriptions `after` lost from `before` (a deduplication, a merge or a refinement of the glossary at
/// `glossary_path`): each row whose description changed keeps its old one, and each row that was dropped gives its
/// description to the row it was merged into (`merged_into`'s `(kept, dropped)` raw names, followed hop by hop,
/// else the same raw name). Only rows for which `selected(type)` holds. The tracker is locked and written once.
/// Returns how many descriptions were kept (PySide6 `record_replaced` with its `dedup_log`).
pub fn record_replaced(
    glossary_path: &Path,
    before: &[TrackedRow],
    after: &[TrackedRow],
    source: &str,
    chapter: Option<i64>,
    selected: &dyn Fn(&str) -> bool,
    merged_into: &[(String, String)],
) -> Result<usize, String> {
    let mut kept_for: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for (kept, dropped) in merged_into {
        let (kept, dropped) = (tracker_key(kept), tracker_key(dropped));
        if !kept.is_empty() && !dropped.is_empty() && kept != dropped {
            kept_for.entry(dropped).or_insert(kept);
        }
    }
    let mut pending: Vec<(&TrackedRow, String)> = Vec::new();
    for row in before {
        let old_text = norm(&row.description);
        let key = row.key();
        if old_text.is_empty() || key.is_empty() {
            continue;
        }
        let same_name: Vec<&TrackedRow> = after.iter().filter(|a| a.key() == key).collect();
        if same_name.iter().any(|a| same(&a.description, &old_text)) {
            continue; // still the description of a row of that name
        }
        let mut target = same_name.first().copied();
        // a dropped row: the row it was merged into
        let (mut hop, mut seen) = (key.clone(), std::collections::HashSet::new());
        while target.is_none() && seen.insert(hop.clone()) {
            let Some(next) = kept_for.get(&hop) else { break };
            hop = next.clone();
            target = after.iter().find(|a| a.key() == hop);
        }
        let Some(target) = target else { continue };
        if same(&target.description, &old_text) {
            continue;
        }
        let kind = if target.kind.trim().is_empty() { &row.kind } else { &target.kind };
        if !selected(kind) {
            continue;
        }
        pending.push((target, old_text));
    }
    if pending.is_empty() {
        return Ok(0);
    }
    let path = tracker_path_for_glossary(glossary_path);
    let _guard = TRACKER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut tracker = load_tracker(&path);
    let mut count = 0;
    for (target, old_text) in &pending {
        if record_previous(&mut tracker, target, old_text, source, chapter) {
            count += 1;
        }
    }
    let mut changed = count > 0;
    for (target, _) in &pending {
        changed |= forget_current(&mut tracker, target);
    }
    if changed {
        write_tracker(&path, &mut tracker)?;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(raw: &str, kind: &str, desc: &str) -> TrackedRow {
        TrackedRow { raw_name: raw.into(), translated_name: format!("T-{raw}"), kind: kind.into(), description: desc.into() }
    }

    #[test]
    fn paths_follow_the_relations_tracker_rule() {
        assert_eq!(tracker_path_for_glossary(Path::new("/b/Book_glossary.csv")), Path::new("/b/Book_description_tracker.json"));
        assert_eq!(tracker_path_for_glossary(Path::new("/b/glossary.csv")), Path::new("/b/description_tracker.json"));
        assert!(is_tracker_file("x/Book_description_tracker.json") && is_tracker_file("description_tracker.json"));
        assert!(!is_tracker_file("Book_relations_tracker.json"));
    }

    #[test]
    fn settings_default_off_and_characters() {
        let s = TrackerSettings::from_map(&Map::new());
        assert!(!s.enabled && s.mode == "characters" && s.custom_types.is_empty());
        let cfg = json!({CONFIG_ENABLE: true, CONFIG_MODE: "Custom", CONFIG_CUSTOM_TYPES: ["Terms", "terms", " item "]});
        let s = TrackerSettings::from_map(cfg.as_object().unwrap());
        assert!(s.enabled && s.mode == "custom" && s.custom_types == vec!["terms", "item"]);
    }

    #[test]
    fn record_keeps_oldest_first_once_and_never_the_current() {
        let mut t = empty_tracker();
        let mira = row("Mira", "character", "a young mage");
        assert!(record_previous(&mut t, &mira, "a child", "dedup", Some(3)));
        assert!(!record_previous(&mut t, &mira, " A  child ", "merge", None));
        assert!(!record_previous(&mut t, &mira, "a young mage", "merge", None));
        for i in 0..10 {
            record_previous(&mut t, &mira, &format!("text {i}"), "refinement", None);
        }
        let prev = previous_descriptions(&t, "mira", "a young mage");
        assert_eq!(prev.len(), MAX_PREVIOUS);
        assert_eq!(prev[0], "text 2");
        assert_eq!(refinement_cell(&t, "Mira", "text 9", -1).split(SEPARATOR).count(), MAX_PREVIOUS - 1);
    }

    #[test]
    fn max_previous_and_the_newest_n() {
        assert_eq!(CONFIG_MAX, "glossary_description_tracker_max");
        assert_eq!(max_previous(&Map::new()), DEFAULT_MAX);
        assert_eq!(DEFAULT_MAX, 3);
        let cfg = |v: Value| json!({ CONFIG_MAX: v }).as_object().unwrap().clone();
        assert_eq!(max_previous(&cfg(json!(-1))), -1);
        assert_eq!(max_previous(&cfg(json!(-7))), -1);
        assert_eq!(max_previous(&cfg(json!(0))), 0);
        assert_eq!(max_previous(&cfg(json!("5"))), 5);
        assert_eq!(max_previous(&cfg(json!("x"))), DEFAULT_MAX);
        let five: Vec<String> = ["one", "two", "three", "four", "five"].iter().map(|s| s.to_string()).collect();
        assert_eq!(newest(five.clone(), 3), vec!["three", "four", "five"]);
        assert_eq!(newest(five.clone(), -1), five);
        assert!(newest(five.clone(), 0).is_empty());
        assert_eq!(newest(five.clone(), 9), five);
        // the cell takes the newest N of the five kept, oldest first; the tracker keeps all five
        let mut t = empty_tracker();
        let mira = row("Mira", "character", "a young mage");
        for text in &five {
            record_previous(&mut t, &mira, text, "dedup", None);
        }
        assert_eq!(refinement_cell(&t, "Mira", "a young mage", 3), "three | four | five");
        assert_eq!(refinement_cell(&t, "Mira", "a young mage", -1), "one | two | three | four | five");
        assert_eq!(refinement_cell(&t, "Mira", "a young mage", 0), "");
        assert_eq!(previous_descriptions(&t, "Mira", "a young mage").len(), 5);
    }

    #[test]
    fn record_replaced_writes_changed_selected_rows_only() {
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join("glossary.csv");
        let before = vec![row("Mira", "character", "a child"), row("Lamp", "item", "old lamp"), row("Kael", "character", "same")];
        let after = vec![row("Mira", "character", "a young mage"), row("Lamp", "item", "new lamp"), row("Kael", "character", "same")];
        let n = record_replaced(&g, &before, &after, "refinement", None, &|k: &str| k == "character", &[]).unwrap();
        assert_eq!(n, 1);
        let t = load_tracker(&tracker_path_for_glossary(&g));
        assert_eq!(previous_descriptions(&t, "Mira", ""), vec!["a child"]);
        assert!(previous_descriptions(&t, "Lamp", "").is_empty());
        // a description that came back leaves the earlier ones
        let back = vec![row("Mira", "character", "a child")];
        record_replaced(&g, &after[..1], &back, "update", None, &|_k: &str| true, &[]).unwrap();
        let t = load_tracker(&tracker_path_for_glossary(&g));
        assert_eq!(previous_descriptions(&t, "Mira", ""), vec!["a young mage"]);
    }

    #[test]
    fn a_dropped_row_gives_its_description_to_the_row_it_was_merged_into() {
        // PySide6 test_dedup_log_hop: a fuzzy dedup folded Mirra into Mira (and Mirah into Mirra)
        let dir = tempfile::tempdir().unwrap();
        let g = dir.path().join("glossary.csv");
        let before = vec![row("Mira", "character", "a young mage"), row("Mirra", "character", "a child"),
                          row("Mirah", "character", "an orphan")];
        let after = vec![row("Mira", "character", "a young mage")];
        // without the pairs nothing is kept (no row of those names is left)
        assert_eq!(record_replaced(&g, &before, &after, "dedup", None, &|_k: &str| true, &[]).unwrap(), 0);
        let pairs = vec![("Mira".to_string(), "Mirra".to_string()), ("Mirra".to_string(), "Mirah".to_string())];
        assert_eq!(record_replaced(&g, &before, &after, "dedup", Some(4), &|_k: &str| true, &pairs).unwrap(), 2);
        let t = load_tracker(&tracker_path_for_glossary(&g));
        assert_eq!(previous_descriptions(&t, "Mira", "a young mage"), vec!["a child", "an orphan"]);
        assert_eq!(t["entries"]["mira"]["previous"][0]["chapter"], json!(4));
    }
}
