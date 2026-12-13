//! Native RPG Maker MV/MZ JSON extractor & in-place translator.
//! Preserves all event codes, indentation, and non-text fields while translating
//! dialogue (`401`, `102`, `405`) and database metadata (`name`, `description`, `nickname`, `message1..4`).

use anyhow::Result;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct RpgStringSlot {
    pub id: String,
    pub original: String,
}

const DB_TEXT_FIELDS: &[&str] = &[
    "name",
    "description",
    "nickname",
    "profile",
    "message1",
    "message2",
    "message3",
    "message4",
    "displayName",
    "gameTitle",
    "currencyUnit",
];

fn needs_translation(s: &str) -> bool {
    let t = s.trim();
    !t.is_empty() && !t.is_ascii()
}

/// Extract RPG Maker escape/control codes (`\N[1]`, `\V[2]`, `\C[3]`, `\I[4]`, `\P[1]`, `%1`)
/// that exist in `original` and return any that were dropped in `translated`.
pub fn missing_rpg_control_codes(original: &str, translated: &str) -> Vec<String> {
    static CODE_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = CODE_RE.get_or_init(|| {
        regex::Regex::new(r"(?i)\\(?:N|V|P|C|I)\[\d+\]|%\d+").unwrap()
    });
    let mut missing = Vec::new();
    for m in re.find_iter(original) {
        let code = m.as_str();
        if !translated.contains(code) && !missing.iter().any(|x| x == code) {
            missing.push(code.to_string());
        }
    }
    missing
}

/// Walk a parsed RPG Maker JSON document and collect all translatable strings.
pub fn extract_rpg_strings(doc: &Value) -> Vec<RpgStringSlot> {
    let mut out = Vec::new();
    walk_collect(doc, "", &mut out);
    out
}

fn walk_collect(val: &Value, path: &str, out: &mut Vec<RpgStringSlot>) {
    match val {
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                walk_collect(item, &format!("{path}/{i}"), out);
            }
        }
        Value::Object(map) => {
            // RPG Maker event command: { "code": 401|405|102|320|324|325, "parameters": [...] }
            if let Some(code) = map.get("code").and_then(|v| v.as_i64()) {
                if let Some(params) = map.get("parameters").and_then(|v| v.as_array()) {
                    match code {
                        401 | 405 => {
                            if let Some(s) = params.first().and_then(|v| v.as_str()) {
                                if needs_translation(s) {
                                    out.push(RpgStringSlot {
                                        id: format!("{path}/parameters/0"),
                                        original: s.to_string(),
                                    });
                                }
                            }
                        }
                        320 | 324 | 325 => {
                            // Change Name / Nickname / Profile: parameters = [actorId, newText]
                            if let Some(s) = params.get(1).and_then(|v| v.as_str()) {
                                if needs_translation(s) {
                                    out.push(RpgStringSlot {
                                        id: format!("{path}/parameters/1"),
                                        original: s.to_string(),
                                    });
                                }
                            }
                        }
                        102 => {
                            if let Some(choices) = params.first().and_then(|v| v.as_array()) {
                                for (ci, c) in choices.iter().enumerate() {
                                    if let Some(s) = c.as_str() {
                                        if needs_translation(s) {
                                            out.push(RpgStringSlot {
                                                id: format!("{path}/parameters/0/{ci}"),
                                                original: s.to_string(),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                return;
            }
            // System.json `terms` block: `basic`, `commands`, `params` (arrays) and `messages` (map)
            if path == "/terms" {
                for (k, v) in map {
                    let child_path = format!("{path}/{k}");
                    match v {
                        Value::Array(arr) => {
                            for (i, item) in arr.iter().enumerate() {
                                if let Some(s) = item.as_str() {
                                    if needs_translation(s) {
                                        out.push(RpgStringSlot {
                                            id: format!("{child_path}/{i}"),
                                            original: s.to_string(),
                                        });
                                    }
                                }
                            }
                        }
                        Value::Object(msgs) => {
                            for (mk, mv) in msgs {
                                if let Some(s) = mv.as_str() {
                                    if needs_translation(s) {
                                        out.push(RpgStringSlot {
                                            id: format!("{child_path}/{mk}"),
                                            original: s.to_string(),
                                        });
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                return;
            }
            for (k, v) in map {
                let child_path = format!("{path}/{k}");
                if DB_TEXT_FIELDS.contains(&k.as_str()) {
                    if let Some(s) = v.as_str() {
                        if needs_translation(s) {
                            out.push(RpgStringSlot {
                                id: child_path,
                                original: s.to_string(),
                            });
                            continue;
                        }
                    }
                }
                walk_collect(v, &child_path, out);
            }
        }
        _ => {}
    }
}

/// Apply `pointer_path -> translated_string` back into the RPG Maker JSON document in-place.
pub fn apply_rpg_translations(doc: &mut Value, translations: &HashMap<String, String>) -> usize {
    let mut applied = 0usize;
    for (ptr, tr) in translations {
        if let Some(slot) = doc.pointer_mut(ptr) {
            if slot.is_string() && !tr.trim().is_empty() {
                *slot = Value::String(tr.clone());
                applied += 1;
            }
        }
    }
    applied
}

/// Discover translatable RPG Maker `data/*.json` files in a project or data folder.
pub fn discover_rpg_json_files(root: &Path) -> Result<Vec<PathBuf>> {
    let data_dir = if root.join("data").is_dir() {
        root.join("data")
    } else if root.join("www").join("data").is_dir() {
        root.join("www").join("data")
    } else {
        root.to_path_buf()
    };
    let mut files = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&data_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("json") {
                let name = e.file_name().to_string_lossy().to_string();
                if name != "MapInfos.json" && name != "Animations.json" && name != "Tilesets.json" {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extracts_and_applies_rpgmaker_event_dialogue_and_names() {
        let mut doc = json!({
            "displayName": "王都",
            "events": [
                null,
                {
                    "id": 1,
                    "pages": [{
                        "list": [
                            { "code": 401, "indent": 0, "parameters": ["こんにちは、勇者様！"] },
                            { "code": 102, "indent": 0, "parameters": [["はい", "いいえ"], 1] },
                            { "code": 101, "indent": 0, "parameters": ["Actor1", 0, 0, 2] }
                        ]
                    }]
                }
            ]
        });
        let slots = extract_rpg_strings(&doc);
        assert_eq!(slots.len(), 4);
        let mut map = HashMap::new();
        map.insert("/displayName".into(), "Royal Capital".into());
        map.insert(
            "/events/1/pages/0/list/0/parameters/0".into(),
            "Hello, Hero!".into(),
        );
        map.insert(
            "/events/1/pages/0/list/1/parameters/0/0".into(),
            "Yes".into(),
        );
        map.insert(
            "/events/1/pages/0/list/1/parameters/0/1".into(),
            "No".into(),
        );
        let n = apply_rpg_translations(&mut doc, &map);
        assert_eq!(n, 4);
        assert_eq!(doc["displayName"], "Royal Capital");
        assert_eq!(
            doc["events"][1]["pages"][0]["list"][0]["parameters"][0],
            "Hello, Hero!"
        );
        assert_eq!(
            doc["events"][1]["pages"][0]["list"][1]["parameters"][0][0],
            "Yes"
        );
    }

    #[test]
    fn extracts_system_terms_and_actor_change_commands_and_validates_control_codes() {
        let mut system = json!({
            "gameTitle": "異世界の冒険",
            "currencyUnit": "ゴールド",
            "terms": {
                "basic": ["レベル", "Lv", "HP", "攻撃力"],
                "commands": ["戦う", null, "逃げる"],
                "messages": {
                    "actionFailure": "%1には効かなかった！",
                    "victory": "\\N[1]たちの勝利！"
                }
            }
        });
        let slots = extract_rpg_strings(&system);
        assert_eq!(slots.len(), 8);
        assert!(slots.iter().any(|s| s.id == "/gameTitle" && s.original == "異世界の冒険"));
        assert!(slots.iter().any(|s| s.id == "/terms/basic/0" && s.original == "レベル"));
        assert!(slots.iter().any(|s| s.id == "/terms/messages/victory"));

        let mut map = HashMap::new();
        map.insert("/gameTitle".into(), "Isekai Adventure".into());
        map.insert("/terms/messages/victory".into(), "\\N[1]'s party is victorious!".into());
        assert_eq!(apply_rpg_translations(&mut system, &map), 2);
        assert_eq!(system["gameTitle"], "Isekai Adventure");

        // Control code validation catches dropped \N[1] or %1
        assert!(missing_rpg_control_codes("\\N[1]と\\C[2]%1\\C[0]", "\\N[1] and \\C[2]%1\\C[0]").is_empty());
        assert_eq!(
            missing_rpg_control_codes("\\N[1]が%1を倒した！", "Hero defeated the slime!"),
            vec!["\\N[1]", "%1"]
        );

        // Event codes 320/324/325 (Change Name / Nickname / Profile)
        let event_doc = json!({
            "list": [
                { "code": 320, "indent": 0, "parameters": [1, "アルス"] },
                { "code": 324, "indent": 0, "parameters": [1, "光の剣士"] },
                { "code": 325, "indent": 0, "parameters": [1, "王都出身の少年"] }
            ]
        });
        let ev_slots = extract_rpg_strings(&event_doc);
        assert_eq!(ev_slots.len(), 3);
        assert_eq!(ev_slots[0].id, "/list/0/parameters/1");
        assert_eq!(ev_slots[1].id, "/list/1/parameters/1");
        assert_eq!(ev_slots[2].id, "/list/2/parameters/1");
    }

    #[test]
    fn discovers_rpgmaker_mv_and_mz_data_layouts_excluding_non_text_files() {
        let tmp = tempfile::tempdir().unwrap();
        let mv_data = tmp.path().join("www").join("data");
        std::fs::create_dir_all(&mv_data).unwrap();
        for f in ["Actors.json", "Map001.json", "MapInfos.json", "Animations.json", "Tilesets.json"] {
            std::fs::write(mv_data.join(f), "{}").unwrap();
        }
        let discovered = discover_rpg_json_files(tmp.path()).unwrap();
        let names: Vec<String> = discovered
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["Actors.json", "Map001.json"]);
    }
}
