//! The one-time upgrades PySide6 Glossarion applies to an older `config.json`, applied when Glossarion
//! Rust imports one (`ConfigStore::import_legacy_json_detailed`), so an old setting keeps its meaning:
//!
//! * `legacy_structure` (the old EPUB layout on/off) becomes `epub_layout_mode` (`other_settings.py`);
//! * `compress_glossary_strict_gender_matching` (the old strict-matching toggle) becomes
//!   `compress_glossary_strict_matching_mode` (`owner_state._upgrade_strict_gender_matching`);
//! * `pdf_render_mode` "xhtml"/"html", the historical default, moves to "fast_semantic" once,
//!   recorded in `pdf_fast_engine_migrated` (`owner_state.py`).

use serde_json::{Map, Value};

/// Python truthiness of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// Apply the upgrades to an imported config; returns the old keys that were upgraded.
pub fn upgrade_legacy_settings(map: &mut Map<String, Value>) -> Vec<&'static str> {
    let mut done = Vec::new();

    // other_settings.py: only while the new key was never saved; the old key is removed so it never
    // overrides a later choice.
    if !map.contains_key("epub_layout_mode") && map.contains_key("legacy_structure") {
        let old = map.remove("legacy_structure");
        let mode = if old == Some(Value::Bool(true)) { "epub2" } else { "auto" };
        map.insert("epub_layout_mode".into(), Value::String(mode.into()));
        done.push("legacy_structure");
    }

    // owner_state._upgrade_strict_gender_matching: ON keeps the saved scope ('characters' is spelled
    // 'gender' now), OFF (or no scope) means the default, All.
    if let Some(old) = map.remove("compress_glossary_strict_gender_matching") {
        let mut mode = text(map.get("compress_glossary_strict_matching_mode"))
            .trim()
            .to_lowercase();
        if !truthy(&old) || mode.is_empty() {
            mode = "all".into();
        } else if mode == "characters" || mode == "character" {
            mode = "gender".into();
        }
        map.insert(
            "compress_glossary_strict_matching_mode".into(),
            Value::String(mode),
        );
        done.push("compress_glossary_strict_gender_matching");
    }

    // owner_state.py: XHTML was the historical default render mode; migrate it once so the new default
    // applies while an explicit Legacy Layout choice made afterwards is kept.
    let render_mode = map
        .get("pdf_render_mode")
        .map(|v| text(Some(v)))
        .unwrap_or_else(|| "fast_semantic".into())
        .to_lowercase();
    let migrated = map
        .get("pdf_fast_engine_migrated")
        .map(truthy)
        .unwrap_or(false);
    if (render_mode == "xhtml" || render_mode == "html") && !migrated {
        map.insert(
            "pdf_render_mode".into(),
            Value::String("fast_semantic".into()),
        );
        map.insert("pdf_fast_engine_migrated".into(), Value::Bool(true));
        done.push("pdf_fast_engine_migrated");
    }

    done
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn legacy_structure_becomes_the_epub_layout_mode() {
        let mut m = obj(json!({ "legacy_structure": true }));
        upgrade_legacy_settings(&mut m);
        assert_eq!(m["epub_layout_mode"], "epub2");
        assert!(!m.contains_key("legacy_structure"));

        let mut m = obj(json!({ "legacy_structure": false }));
        upgrade_legacy_settings(&mut m);
        assert_eq!(m["epub_layout_mode"], "auto");

        // a saved layout mode wins and the old flag is left alone
        let mut m = obj(json!({ "legacy_structure": true, "epub_layout_mode": "epub3" }));
        upgrade_legacy_settings(&mut m);
        assert_eq!(m["epub_layout_mode"], "epub3");
    }

    #[test]
    fn strict_gender_matching_becomes_the_matching_scope() {
        let mut m = obj(json!({
            "compress_glossary_strict_gender_matching": true,
            "compress_glossary_strict_matching_mode": "characters"
        }));
        upgrade_legacy_settings(&mut m);
        assert_eq!(m["compress_glossary_strict_matching_mode"], "gender");
        assert!(!m.contains_key("compress_glossary_strict_gender_matching"));

        let mut m = obj(json!({
            "compress_glossary_strict_gender_matching": false,
            "compress_glossary_strict_matching_mode": "gender"
        }));
        upgrade_legacy_settings(&mut m);
        assert_eq!(m["compress_glossary_strict_matching_mode"], "all");

        let mut m = obj(json!({ "compress_glossary_strict_gender_matching": true }));
        upgrade_legacy_settings(&mut m);
        assert_eq!(m["compress_glossary_strict_matching_mode"], "all");
    }

    #[test]
    fn xhtml_pdf_render_mode_moves_to_fast_once() {
        let mut m = obj(json!({ "pdf_render_mode": "xhtml" }));
        upgrade_legacy_settings(&mut m);
        assert_eq!(m["pdf_render_mode"], "fast_semantic");
        assert_eq!(m["pdf_fast_engine_migrated"], true);

        // chosen again after the migration: kept
        let mut m = obj(json!({ "pdf_render_mode": "xhtml", "pdf_fast_engine_migrated": true }));
        upgrade_legacy_settings(&mut m);
        assert_eq!(m["pdf_render_mode"], "xhtml");

        let mut m = obj(json!({}));
        assert!(upgrade_legacy_settings(&mut m).is_empty());
        assert!(m.is_empty());
    }
}
