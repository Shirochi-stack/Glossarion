//! What the Relations Tracker's settings do to each other (PySide6's `relations_tracking.py` rules, run
//! by `GlossaryManager_GUI`): turning the tracker on adds its column to Custom Glossary Fields, off takes
//! it out; the prompts need the `{relations_instruction}` line; a fresh config starts with both toggles on.

use serde_json::{json, Map, Value};

use crate::config::ConfigStore;
use crate::glossary_prompt::{relations_field_name, spec, truthy};
use crate::profiles;
use crate::py_text::casefold;
use crate::relations_tracking::{CONFIG_ENABLE, CONFIG_FIELD, CONFIG_MINIMAL};

const CONFIG_CUSTOM_FIELDS: &str = "custom_glossary_fields";
const DESCRIPTION_REMOVED: &str = "custom_field_description_removed";
/// The toggles of a PySide6 config that still take their fresh default (`FRESH_DEFAULTS_KEY`).
const FRESH_DEFAULTS_KEY: &str = "glossary_relations_fresh_defaults";
const FRESH_DEFAULT_KEYS: [&str; 2] = [CONFIG_ENABLE, CONFIG_MINIMAL];
const PLACEHOLDER: &str = "{relations_instruction}";
/// The line a glossary prompt needs.
pub const PLACEHOLDER_LINE: &str = "- {relations_instruction}";

fn on(value: Option<&Value>) -> bool {
    value.is_some_and(truthy)
}

fn fold(name: &str) -> String {
    casefold(name.trim())
}

fn field_of(config: &Map<String, Value>) -> String {
    relations_field_name(config.get(CONFIG_FIELD).and_then(Value::as_str).unwrap_or(""))
}

/// Custom Glossary Fields of a config; an empty list is `["description"]` unless the user removed it.
fn fields_of(config: &Map<String, Value>) -> Vec<String> {
    let mut fields = crate::glossary_prompt::string_list(config.get(CONFIG_CUSTOM_FIELDS).cloned());
    if fields.is_empty() && !on(config.get(DESCRIPTION_REMOVED)) {
        fields.push("description".into());
    }
    fields
}

/// Why `name` cannot be the relations column's name, or "" (`field_name_problem`).
pub fn field_name_problem(name: &str, others: &[String]) -> String {
    let name = name.trim();
    let folded = casefold(name);
    if name.is_empty() {
        "The relations field needs a name.".into()
    } else if spec().relations.reserved_fields.iter().any(|r| *r == folded) {
        format!("'{name}' is a built-in glossary column.")
    } else if others.iter().any(|f| fold(f) == folded) {
        format!("'{name}' is already a custom field.")
    } else {
        String::new()
    }
}

/// Adds the relations column (once, at the end), renames it in place, or takes it out.
pub fn apply_relations_field(fields: &[String], enabled: bool, name: &str, previous: Option<&str>) -> Vec<String> {
    let name = match name.trim() {
        "" => spec().relations.default_field.as_str(),
        name => name,
    };
    let is_it = |f: &str| {
        let f = fold(f);
        f == fold(name) || previous.is_some_and(|p| !p.trim().is_empty() && f == fold(p))
    };
    let mut out: Vec<String> = Vec::new();
    let mut placed = !enabled;
    for field in fields {
        if !is_it(field) {
            out.push(field.clone());
        } else if !placed {
            out.push(name.to_string());
            placed = true;
        }
    }
    if !placed {
        out.push(name.to_string());
    }
    out
}

/// The column's name when the tracker is turned on: a field that already has the name is the user's own,
/// so the column becomes `<name>_tracker`, `<name>_tracker_2`, ...
pub fn enable_field_name(fields: &[String], name: &str) -> String {
    let taken = |candidate: &str| fields.iter().any(|f| fold(f) == fold(candidate));
    if !taken(name) {
        return name.to_string();
    }
    let base = format!("{name}_tracker");
    let mut candidate = base.clone();
    let mut number = 2;
    while taken(&candidate) {
        candidate = format!("{base}_{number}");
        number += 1;
    }
    candidate
}

/// What saving `updates` over `existing` changes besides: the relations column in Custom Glossary Fields
/// and its name. While the tracker is on the column stays, whatever the edited list says.
pub(crate) fn dependent_updates(existing: &Map<String, Value>, updates: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    if ![CONFIG_ENABLE, CONFIG_FIELD, CONFIG_CUSTOM_FIELDS].iter().any(|k| updates.contains_key(*k)) {
        return out;
    }
    let before = on(existing.get(CONFIG_ENABLE));
    let now = updates.get(CONFIG_ENABLE).map_or(before, |v| on(Some(v)));
    if !before && !now {
        return out;
    }
    let mut merged = existing.clone();
    merged.extend(updates.clone());
    let fields = fields_of(&merged);
    let old_name = field_of(existing);
    let mut name = if updates.contains_key(CONFIG_FIELD) { field_of(&merged) } else { old_name.clone() };
    if !before && !updates.contains_key(CONFIG_CUSTOM_FIELDS) {
        name = enable_field_name(&fields, &name);
    } else if before && now && fold(&name) != fold(&old_name) {
        let others: Vec<String> = fields.iter().filter(|f| fold(f) != fold(&old_name)).cloned().collect();
        let listed = updates.contains_key(CONFIG_CUSTOM_FIELDS);
        if !listed && !field_name_problem(&name, &others).is_empty() {
            name = old_name.clone();
        }
    }
    if updates.contains_key(CONFIG_FIELD) || name != old_name {
        out.insert(CONFIG_FIELD.into(), json!(name));
    }
    let previous = before.then_some(old_name.as_str());
    out.insert(CONFIG_CUSTOM_FIELDS.into(), json!(apply_relations_field(&fields, now, &name, previous)));
    out
}

/// A PySide6 config that still carries its fresh-defaults key gets the listed toggles on, each one it does
/// not hold yet; the key goes (`apply_fresh_defaults`).
pub fn apply_fresh_defaults(config: &mut Map<String, Value>) {
    let Some(keys) = config.remove(FRESH_DEFAULTS_KEY) else { return };
    let keys = keys.as_array().cloned().unwrap_or_default();
    for key in FRESH_DEFAULT_KEYS {
        if !keys.iter().any(|k| k == key) || config.contains_key(key) {
            continue;
        }
        if key == CONFIG_ENABLE {
            let fields = fields_of(config);
            let name = enable_field_name(&fields, &field_of(config));
            config.insert(CONFIG_CUSTOM_FIELDS.into(), json!(apply_relations_field(&fields, true, &name, None)));
        }
        config.insert(key.into(), json!(true));
    }
}

/// The settings a new, empty settings store starts with: the Relations Tracker toggles on.
pub fn fresh_settings() -> Map<String, Value> {
    let mut config = Map::new();
    config.insert(FRESH_DEFAULTS_KEY.into(), json!(FRESH_DEFAULT_KEYS));
    apply_fresh_defaults(&mut config);
    config
}

fn listed(names: &[&str]) -> String {
    match names {
        [] => "glossary".into(),
        [one] => one.to_string(),
        [first @ .., last] => format!("{} and {last}", first.join(", ")),
    }
}

/// The question asked when the tracker is turned on and these prompts lack the line.
pub fn reset_question(names: &[&str]) -> String {
    let which = listed(names);
    let (verb, reset) = match names.len() {
        0 | 1 => ("prompt has", format!("the {which} prompt")),
        2 => ("prompts have", "both prompts".into()),
        _ => ("prompts have", "these prompts".into()),
    };
    format!(
        "The {which} {verb} no {PLACEHOLDER} line, so the AI will not return relations.\n\nReset {reset} to default?"
    )
}

/// The glossary prompts that must hold the line and do not: (bucket, its name, the active profile).
fn prompts_without_line(config: &ConfigStore) -> anyhow::Result<Vec<(&'static str, &'static str, String)>> {
    let all = config.get_all()?;
    if !on(all.get(CONFIG_ENABLE)) {
        return Ok(Vec::new());
    }
    let view = profiles::list_glossary_profiles(config)?;
    let mut out = Vec::new();
    for (bucket, name) in [("balanced_full", "Balanced/Full"), ("minimal", "Minimal")] {
        if bucket == "minimal" && !on(all.get(CONFIG_MINIMAL)) {
            continue;
        }
        let Some(b) = view.buckets.get(bucket) else { continue };
        let saved = b.items.iter().find(|i| i.name == b.active).map(|i| i.content.as_str()).unwrap_or("");
        let text = if saved.trim().is_empty() { profiles::default_glossary_prompt(bucket) } else { saved };
        if !text.contains(PLACEHOLDER) {
            out.push((bucket, name, b.active.clone()));
        }
    }
    Ok(out)
}

/// The built-in On-device profile's prompt is never reset: only warned about.
fn stays(profile: &str) -> bool {
    profiles::is_builtin_glossary_profile(profile) && profile != profiles::glossary_default_profile_name()
}

/// `{warning, line, question}`: the amber row's text while a prompt lacks the line (else ""), the line to
/// add, and the question that offers to reset those prompts ("" when only On-device
/// lacks it).
pub fn prompt_check(config: &ConfigStore) -> anyhow::Result<Value> {
    let missing = prompts_without_line(config)?;
    let names: Vec<&str> = missing.iter().map(|m| m.1).collect();
    let warning = match names.len() {
        0 => String::new(),
        1 => format!("The {} prompt is missing the relations line. Add this line to it:", names[0]),
        _ => format!("The {} prompts are missing the relations line. Add this line to them:", names.join(" and ")),
    };
    let resettable: Vec<&str> =
        missing.iter().filter(|m| !stays(&m.2)).map(|m| m.1).collect();
    let question = if resettable.is_empty() { String::new() } else { reset_question(&resettable) };
    Ok(json!({"warning": warning, "line": PLACEHOLDER_LINE, "question": question}))
}

/// Puts PySide6's default text in the prompts [`prompt_check`] asks about, and checks again.
pub fn reset_prompts(config: &ConfigStore) -> anyhow::Result<Value> {
    let before = profiles::list_glossary_profiles(config)?.active_bucket;
    let mut changed = false;
    for (bucket, _, active) in prompts_without_line(config)? {
        if stays(&active) {
            continue;
        }
        changed = true;
        if active == profiles::glossary_default_profile_name() {
            profiles::delete_glossary_profile(config, &active, Some(bucket))?;
        } else {
            let text = profiles::default_glossary_prompt(bucket);
            profiles::save_glossary_profile(config, &active, text, Some(bucket), Some(&active))?;
        }
    }
    if changed {
        // the prompt editor stays on the tab it showed
        config.patch(&[("glossary_profile_bucket".to_string(), json!(before))].into_iter().collect())?;
    }
    prompt_check(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;

    fn store() -> ConfigStore {
        ConfigStore::new(Db::open_in_memory().unwrap())
    }

    fn save(config: &ConfigStore, values: Value) {
        config.patch(values.as_object().unwrap()).unwrap();
    }

    fn fields(config: &ConfigStore) -> Value {
        config.get(CONFIG_CUSTOM_FIELDS).unwrap().unwrap_or(Value::Null)
    }

    #[test]
    fn the_toggle_adds_and_removes_the_column() {
        let config = store();
        save(&config, json!({"custom_glossary_fields": ["description", "power"]}));
        save(&config, json!({CONFIG_ENABLE: true}));
        assert_eq!(fields(&config), json!(["description", "power", "relations"]));
        // the column stays while the tracker is on, and may be moved or renamed
        save(&config, json!({"custom_glossary_fields": ["power"]}));
        assert_eq!(fields(&config), json!(["power", "relations"]));
        save(&config, json!({"custom_glossary_fields": ["relations", "power"]}));
        save(&config, json!({CONFIG_FIELD: "ties"}));
        assert_eq!(fields(&config), json!(["ties", "power"]));
        save(&config, json!({CONFIG_FIELD: "power"}));
        assert_eq!((fields(&config), config.get_str(CONFIG_FIELD)), (json!(["ties", "power"]), Some("ties".into())));
        save(&config, json!({CONFIG_ENABLE: false}));
        assert_eq!(fields(&config), json!(["power"]));
    }

    #[test]
    fn a_column_of_the_users_own_keeps_its_name() {
        let config = store();
        save(&config, json!({"custom_glossary_fields": ["Relations"]}));
        save(&config, json!({CONFIG_ENABLE: true}));
        assert_eq!(fields(&config), json!(["Relations", "relations_tracker"]));
        assert_eq!(config.get_str(CONFIG_FIELD).as_deref(), Some("relations_tracker"));
        save(&config, json!({CONFIG_ENABLE: false}));
        assert_eq!(fields(&config), json!(["Relations"]));
        // an imported PySide6 config brings its list and its toggle together
        let config = store();
        save(&config, json!({CONFIG_ENABLE: true, "custom_glossary_fields": ["description", "relations"]}));
        assert_eq!(fields(&config), json!(["description", "relations"]));
        assert_eq!(config.get_str(CONFIG_FIELD), None);
    }

    #[test]
    fn prompts_without_the_line_are_asked_about_and_reset() {
        let config = store();
        assert_eq!(prompt_check(&config).unwrap()["warning"], "");
        save(&config, json!(fresh_settings()));
        assert_eq!(prompt_check(&config).unwrap()["warning"], "", "the built-in prompts have it");
        profiles::save_glossary_profile(&config, "Mine", "no line", Some("minimal"), None).unwrap();
        profiles::save_glossary_profile(&config, "Default", "no line", Some("balanced_full"), None).unwrap();
        let check = prompt_check(&config).unwrap();
        assert!(check["question"].as_str().unwrap().contains("The Balanced/Full and Minimal prompts have no"));
        assert_eq!(reset_prompts(&config).unwrap()["warning"], "");
        let view = profiles::list_glossary_profiles(&config).unwrap();
        assert_eq!(view.active_bucket, "balanced_full");
        assert_eq!(view.buckets["minimal"].active, "Mine");
        // the On-device profile is only warned about
        profiles::switch_glossary_profile(&config, "On-device", Some("balanced_full")).unwrap();
        let check = prompt_check(&config).unwrap();
        if check["warning"] != "" {
            assert_eq!(check["question"], "");
        }
    }
}