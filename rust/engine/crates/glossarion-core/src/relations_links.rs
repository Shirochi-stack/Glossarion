//! Same-character links in the Relations Tracker (`relations_tracker.json` next to the glossary).
//!
//! A glossary often has several entries for ONE character (a full name, a nickname, a title). The
//! link is the boolean `"same_character": true` on `entries[MAIN]["relations"][ALIAS]` (the format
//! the Python app writes too): ALIAS is another name of MAIN. A relation object may exist only to
//! carry the flag (no occurrences). The tracker is kept as a `serde_json::Value`, so every key this
//! module does not know round-trips when it rewrites the file.
//!
//! Groups are the union of the flagged pairs; a group's main is the name that is never an alias
//! (ties and cycles: most aliases, then the earliest first chapter, then key order).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Map, Value};

pub use crate::gender_tracking::tracker_key;

pub const TRACKER_BASENAME: &str = "relations_tracker.json";
pub const TRACKER_SUFFIX: &str = "_relations_tracker.json";
/// The flag on `entries[MAIN].relations[ALIAS]`.
pub const SAME_CHARACTER_KEY: &str = "same_character";
/// "Glossarion: enable relations tracker".
pub const CONFIG_ENABLE: &str = "glossary_enable_relations_tracker";

/// Relation labels that say the target is another name of the same character (case-insensitive).
pub const ALIAS_LABELS: [&str; 6] = ["nickname", "title", "alias", "designation", "other name", "same character"];

static TRACKER_LOCK: Mutex<()> = Mutex::new(());

/// A relation label that marks an alias (Nickname / Title / Alias / Designation / Other name /
/// Same character, any case).
pub fn is_alias_label(label: &str) -> bool {
    let l = label.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    ALIAS_LABELS.contains(&l.as_str())
}

/// `tracker_path_for_glossary`: `X_glossary.csv` -> `X_relations_tracker.json`; `glossary.*` ->
/// `relations_tracker.json` (next to the gender tracker).
pub fn tracker_path_for_glossary(glossary_path: &Path) -> PathBuf {
    let dir = glossary_path.parent().map(Path::to_path_buf).unwrap_or_default();
    let stem = glossary_path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    if stem.eq_ignore_ascii_case("glossary") {
        return dir.join(TRACKER_BASENAME);
    }
    let stem = stem.strip_suffix("_glossary").map(str::to_string).unwrap_or(stem);
    dir.join(format!("{stem}{TRACKER_SUFFIX}"))
}

/// The tracker for a glossary, or None when it is missing or unreadable.
pub fn load_for_glossary(glossary_path: &Path) -> Option<Value> {
    read_tracker(&tracker_path_for_glossary(glossary_path))
}

/// A tracker file (BOM tolerated) when it is a JSON object.
pub fn read_tracker(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    v.is_object().then_some(v)
}

fn is_flagged(rel: &Value) -> bool {
    match rel.get(SAME_CHARACTER_KEY) {
        Some(Value::Bool(b)) => *b,
        _ => false,
    }
}

/// `(main key, alias key)` of every same-character link, in key order.
pub fn same_character_pairs(tracker: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(entries) = tracker.get("entries").and_then(Value::as_object) else {
        return out;
    };
    for (key, item) in entries {
        let Some(rels) = item.get("relations").and_then(Value::as_object) else { continue };
        for (tkey, rel) in rels {
            if tkey != key && !tkey.is_empty() && is_flagged(rel) {
                out.push((key.clone(), tkey.clone()));
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// One character under several names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterGroup {
    /// The main name's tracker key.
    pub main: String,
    /// The other names' tracker keys (key order), without the main.
    pub aliases: Vec<String>,
}

fn chapter_num(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64().filter(|f| !f.is_nan()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|f| !f.is_nan()),
        _ => None,
    }
}

/// The first chapter a name's relations were seen in (infinity when never).
fn first_chapter(tracker: &Value, key: &str) -> f64 {
    let mut best = f64::INFINITY;
    let rels = tracker
        .get("entries")
        .and_then(|e| e.get(key))
        .and_then(|i| i.get("relations"))
        .and_then(Value::as_object);
    for rel in rels.into_iter().flat_map(|r| r.values()) {
        for o in rel.get("occurrences").and_then(Value::as_array).into_iter().flatten() {
            if let Some(n) = chapter_num(o.get("chapter_num")) {
                best = best.min(n);
            }
        }
    }
    best
}

/// The linked groups (by main key).
pub fn character_groups(tracker: &Value) -> Vec<CharacterGroup> {
    let pairs = same_character_pairs(tracker);
    if pairs.is_empty() {
        return Vec::new();
    }
    // union-find over the keys
    let mut parent: BTreeMap<String, String> = BTreeMap::new();
    fn find(parent: &mut BTreeMap<String, String>, k: &str) -> String {
        let mut root = k.to_string();
        while let Some(p) = parent.get(&root) {
            if *p == root {
                break;
            }
            root = p.clone();
        }
        // path compression
        let mut cur = k.to_string();
        while cur != root {
            let next = parent.get(&cur).cloned().unwrap_or_else(|| root.clone());
            parent.insert(cur, root.clone());
            cur = next;
        }
        root
    }
    for (a, b) in &pairs {
        parent.entry(a.clone()).or_insert_with(|| a.clone());
        parent.entry(b.clone()).or_insert_with(|| b.clone());
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent.insert(hi, lo);
        }
    }
    let keys: Vec<String> = parent.keys().cloned().collect();
    let mut components: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for k in keys {
        let root = find(&mut parent, &k);
        components.entry(root).or_default().insert(k);
    }
    let mut alias_count: HashMap<&str, usize> = HashMap::new();
    let mut is_alias: BTreeSet<&str> = BTreeSet::new();
    for (main, alias) in &pairs {
        *alias_count.entry(main.as_str()).or_insert(0) += 1;
        is_alias.insert(alias.as_str());
    }
    let mut groups: Vec<CharacterGroup> = Vec::new();
    for members in components.values() {
        let mut candidates: Vec<&String> = members.iter().filter(|m| !is_alias.contains(m.as_str())).collect();
        if candidates.is_empty() {
            candidates = members.iter().collect();
        }
        if candidates.len() > 1 {
            let max_aliases = candidates.iter().map(|c| alias_count.get(c.as_str()).copied().unwrap_or(0)).max().unwrap_or(0);
            candidates.retain(|c| alias_count.get(c.as_str()).copied().unwrap_or(0) == max_aliases);
        }
        if candidates.len() > 1 {
            let firsts: Vec<f64> = candidates.iter().map(|c| first_chapter(tracker, c)).collect();
            let earliest = firsts.iter().cloned().fold(f64::INFINITY, f64::min);
            candidates = candidates.into_iter().zip(firsts).filter(|(_, f)| *f == earliest).map(|(c, _)| c).collect();
        }
        // members is a BTreeSet: the candidates are in key order
        let main = candidates[0].clone();
        let aliases = members.iter().filter(|m| **m != main).cloned().collect();
        groups.push(CharacterGroup { main, aliases });
    }
    groups.sort_by(|a, b| a.main.cmp(&b.main));
    groups
}

/// `{alias key: main key}` for every linked name that is not its group's main.
pub fn alias_to_main(tracker: &Value) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for g in character_groups(tracker) {
        for a in g.aliases {
            out.insert(a, g.main.clone());
        }
    }
    out
}

/// A relation object that only carried the flag (no occurrences, nothing else of its own).
fn flag_only(rel: &Value) -> bool {
    let Some(obj) = rel.as_object() else { return true };
    let empty_occurrences = obj.get("occurrences").and_then(Value::as_array).map(|a| a.is_empty()).unwrap_or(true);
    empty_occurrences
        && obj.keys().all(|k| matches!(k.as_str(), "target_raw" | "target_translated" | "occurrences"))
}

/// Remove the flag on `entries[from].relations[to]` (and the relation object when it held only the
/// flag). True when something changed.
fn clear_flag(tracker: &mut Value, from: &str, to: &str) -> bool {
    let Some(rels) = tracker
        .get_mut("entries")
        .and_then(|e| e.get_mut(from))
        .and_then(|i| i.get_mut("relations"))
        .and_then(Value::as_object_mut)
    else {
        return false;
    };
    let Some(rel) = rels.get_mut(to).and_then(Value::as_object_mut) else {
        return false;
    };
    if rel.remove(SAME_CHARACTER_KEY).is_none() {
        return false;
    }
    if flag_only(&Value::Object(rel.clone())) {
        rels.remove(to);
    }
    true
}

/// Link (`linked`) ALIAS as another name of MAIN, or unlink the two (both directions). Names are
/// raw names or tracker keys. Err when a name is empty or both are the same.
pub fn set_same_character(tracker: &mut Value, main_raw: &str, alias_raw: &str, linked: bool) -> Result<bool, String> {
    let (main, alias) = (tracker_key(main_raw), tracker_key(alias_raw));
    if main.is_empty() || alias.is_empty() {
        return Err("Both names are needed".into());
    }
    if main == alias {
        return Err("A name cannot be linked to itself".into());
    }
    if !linked {
        let a = clear_flag(tracker, &main, &alias);
        let b = clear_flag(tracker, &alias, &main);
        return Ok(a || b);
    }
    // the reverse link would make a cycle: this one replaces it
    clear_flag(tracker, &alias, &main);
    if !tracker.is_object() {
        *tracker = json!({});
    }
    let root = tracker.as_object_mut().expect("object");
    if !root.get("entries").is_some_and(Value::is_object) {
        root.insert("entries".into(), json!({}));
    }
    let entries = root.get_mut("entries").and_then(Value::as_object_mut).expect("entries");
    let item = entries.entry(main.clone()).or_insert_with(|| json!({"raw_name": main_raw.trim()}));
    if !item.is_object() {
        *item = json!({"raw_name": main_raw.trim()});
    }
    let item = item.as_object_mut().expect("object");
    if !item.get("relations").is_some_and(Value::is_object) {
        item.insert("relations".into(), json!({}));
    }
    let rels = item.get_mut("relations").and_then(Value::as_object_mut).expect("relations");
    let rel = rels.entry(alias.clone()).or_insert_with(|| json!({"target_raw": alias_raw.trim(), "occurrences": []}));
    if !rel.is_object() {
        *rel = json!({"target_raw": alias_raw.trim(), "occurrences": []});
    }
    let rel: &mut Map<String, Value> = rel.as_object_mut().expect("object");
    let changed = rel.get(SAME_CHARACTER_KEY) != Some(&Value::Bool(true));
    rel.insert(SAME_CHARACTER_KEY.into(), Value::Bool(true));
    Ok(changed)
}

/// Load, link / unlink, write (atomically; the keys this module does not know are kept).
pub fn update_tracker_file(path: &Path, main_raw: &str, alias_raw: &str, linked: bool) -> Result<bool, String> {
    let _guard = TRACKER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut tracker = read_tracker(path).ok_or_else(|| "The relations tracker could not be read".to_string())?;
    let changed = set_same_character(&mut tracker, main_raw, alias_raw, linked)?;
    if changed {
        if let Some(obj) = tracker.as_object_mut() {
            obj.insert(
                "updated_at".into(),
                json!(chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()),
            );
        }
        let text = serde_json::to_string_pretty(&tracker).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn occ(label: &str, chapter: i64) -> Value {
        json!({"label": label, "chapter_num": chapter, "chapter_file": format!("response_{chapter:03}.html")})
    }

    fn tracker() -> Value {
        json!({
            "version": 2,
            "custom_top": {"kept": true},
            "entries": {
                "금 박사": {
                    "raw_name": "금 박사",
                    "relations": {
                        "금바리": {"target_raw": "금바리", "occurrences": [], "same_character": true},
                        "하린": {"target_raw": "하린", "occurrences": [occ("Colleague", 3)]}
                    }
                },
                "초상현상 h-1124": {
                    "raw_name": "초상현상 H-1124",
                    "extra_field": 7,
                    "relations": {
                        "금 박사": {"target_raw": "금 박사", "occurrences": [occ("Designation", 5)], "same_character": false}
                    }
                },
                "금바리": {"raw_name": "금바리", "relations": {}}
            }
        })
    }

    #[test]
    fn alias_labels_are_matched_case_insensitively() {
        for l in ["Nickname", "TITLE", "alias", "Designation", "other  name", "Same Character"] {
            assert!(is_alias_label(l), "{l}");
        }
        assert!(!is_alias_label("Friend"));
        assert!(!is_alias_label(""));
    }

    #[test]
    fn tracker_path_follows_the_glossary_name() {
        assert!(tracker_path_for_glossary(Path::new("/b/glossary.csv")).ends_with("relations_tracker.json"));
        assert!(tracker_path_for_glossary(Path::new("/b/Book_glossary.csv")).ends_with("Book_relations_tracker.json"));
        assert!(tracker_path_for_glossary(Path::new("/b/Other.csv")).ends_with("Other_relations_tracker.json"));
    }

    #[test]
    fn groups_pick_the_name_that_is_never_an_alias() {
        let mut t = tracker();
        assert_eq!(same_character_pairs(&t), vec![("금 박사".to_string(), "금바리".to_string())]);
        set_same_character(&mut t, "초상현상 H-1124", "금바리", true).unwrap();
        set_same_character(&mut t, "금 박사", "초상현상 H-1124", true).unwrap();
        let groups = character_groups(&t);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].main, "금 박사");
        assert_eq!(groups[0].aliases, vec!["금바리".to_string(), "초상현상 h-1124".to_string()]);
        let map = alias_to_main(&t);
        assert_eq!(map["금바리"], "금 박사");
        assert!(!map.contains_key("금 박사"));
    }

    #[test]
    fn cycles_fall_back_to_most_aliases_then_first_chapter_then_key() {
        // a <-> b cycle through c: every name is an alias somewhere
        let t = json!({"entries": {
            "a": {"relations": {"b": {"same_character": true, "occurrences": [occ("x", 9)]}}},
            "b": {"relations": {"c": {"same_character": true}, "a": {"same_character": true}}},
            "c": {"relations": {"a": {"same_character": true, "occurrences": [occ("y", 1)]}}}
        }});
        assert_eq!(character_groups(&t)[0].main, "b"); // two aliases
        let t2 = json!({"entries": {
            "a": {"relations": {"b": {"same_character": true, "occurrences": [occ("x", 9)]}}},
            "b": {"relations": {"a": {"same_character": true, "occurrences": [occ("y", 2)]}}}
        }});
        assert_eq!(character_groups(&t2)[0].main, "b"); // earlier first chapter
        let t3 = json!({"entries": {
            "b": {"relations": {"a": {"same_character": true}}},
            "a": {"relations": {"b": {"same_character": true}}}
        }});
        assert_eq!(character_groups(&t3)[0].main, "a"); // key order
    }

    #[test]
    fn unlink_removes_flag_only_relations_and_keeps_real_ones() {
        let mut t = tracker();
        // the reverse relation has occurrences: linking keeps them and adds the flag
        set_same_character(&mut t, "초상현상 H-1124", "금 박사", true).unwrap();
        assert_eq!(t["entries"]["초상현상 h-1124"]["relations"]["금 박사"]["same_character"], true);
        assert_eq!(t["entries"]["초상현상 h-1124"]["relations"]["금 박사"]["occurrences"].as_array().unwrap().len(), 1);
        assert!(set_same_character(&mut t, "금 박사", "금바리", false).unwrap());
        assert!(t["entries"]["금 박사"]["relations"].get("금바리").is_none());
        assert!(set_same_character(&mut t, "금 박사", "초상현상 H-1124", false).unwrap());
        let rel = &t["entries"]["초상현상 h-1124"]["relations"]["금 박사"];
        assert!(rel.get("same_character").is_none());
        assert_eq!(rel["occurrences"].as_array().unwrap().len(), 1);
        assert!(!set_same_character(&mut t, "금 박사", "초상현상 H-1124", false).unwrap());
        assert!(set_same_character(&mut t, "x", "X", true).is_err());
        assert!(character_groups(&t).is_empty());
    }

    #[test]
    fn linking_a_reverse_pair_replaces_it() {
        let mut t = tracker();
        set_same_character(&mut t, "금바리", "금 박사", true).unwrap();
        assert_eq!(same_character_pairs(&t), vec![("금바리".to_string(), "금 박사".to_string())]);
        assert_eq!(character_groups(&t)[0].main, "금바리");
    }

    #[test]
    fn the_file_round_trips_unknown_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join(TRACKER_BASENAME);
        std::fs::write(&path, serde_json::to_string(&tracker()).unwrap()).unwrap();
        assert!(update_tracker_file(&path, "하린", "금바리", true).unwrap());
        let back = read_tracker(&path).unwrap();
        assert_eq!(back["custom_top"]["kept"], true);
        assert_eq!(back["entries"]["초상현상 h-1124"]["extra_field"], 7);
        assert_eq!(back["entries"]["하린"]["relations"]["금바리"]["same_character"], true);
        assert_eq!(back["entries"]["금 박사"]["relations"]["하린"]["occurrences"][0]["label"], "Colleague");
        assert_eq!(load_for_glossary(&tmp.path().join("glossary.csv")).unwrap()["custom_top"]["kept"], true);
    }
}
