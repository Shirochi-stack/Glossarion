//! The glossary extraction prompt builders, ported from PySide6 so a prompt is built from the user's
//! settings and not from texts computed once for the defaults:
//!
//! - Balanced/Full: `extract_glossary_from_epub.build_prompt`;
//! - Minimal: `GlossaryManager.build_minimal_system_prompt`;
//! - the Glossary Refinement's `{surname_tracking_instruction}`
//!   (`glossary_refinement.surname_tracking_instruction_text` / `_apply_surname_tracking_placeholder`).
//!
//! They read the entry types (`custom_entry_types`, with `has_gender` per type), the custom columns
//! (`custom_glossary_fields`), Minimal's "Include Description Column" (`include_description`), "Include
//! Gender Context", the Relations Tracker (its toggles and `glossary_relations_field_name`) and the
//! user's placeholder texts and conditions (`glossary_placeholder_texts`, Glossary Manager > "Edit
//! placeholder text"). The built-in placeholder texts, their conditions and the Relations Tracker
//! instruction parts are PySide6's own, copied by `rust/scripts/sync_prompt_profiles.py` into
//! `builtin_prompt_profiles.json` (`glossary.placeholder_spec`); the short fixed texts of the builders
//! (`Columns:`, the JSON field list) are PySide6's, word for word.

use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// The Relations Tracker's `{relations_instruction}` parts (`relations_tracking`).
#[derive(Debug, Deserialize)]
pub struct RelationsSpec {
    pub default_field: String,
    pub reserved_fields: Vec<String>,
    pub declare: String,
    pub column_rule: String,
    pub column_rule_position: String,
    pub base_columns: Vec<String>,
    pub example_rows: Vec<BTreeMap<String, String>>,
}

/// What the builders take from PySide6 besides their code (`glossary.placeholder_spec`).
#[derive(Debug, Deserialize)]
pub struct PlaceholderSpec {
    /// The built-in text of each editable placeholder (`_EDITABLE_PLACEHOLDERS`).
    pub texts: BTreeMap<String, String>,
    /// `DEFAULT_PLACEHOLDER_CONDITIONS`.
    pub conditions: BTreeMap<String, Vec<String>>,
    /// `LOCKED_PLACEHOLDER_CONDITIONS`.
    pub locked_conditions: BTreeMap<String, Vec<String>>,
    pub description_line: Vec<String>,
    pub description_inline: Vec<String>,
    pub no_description_line: Vec<String>,
    /// `DEFAULT_CUSTOM_ENTRY_TYPES`: `(type, enabled, has_gender)` in PySide6's order.
    pub default_entry_types: Vec<(String, bool, bool)>,
    /// What the Minimal prompt's `{entries}` lists (`_MINIMAL_ENTRY_TYPES`).
    pub minimal_entry_types: Vec<String>,
    /// `_MINIMAL_DEFAULT_COLUMNS`.
    pub minimal_default_columns: Vec<String>,
    pub relations: RelationsSpec,
}

/// PySide6's placeholder data (`builtin_prompt_profiles.json`, `glossary.placeholder_spec`).
pub fn spec() -> &'static PlaceholderSpec {
    static SPEC: OnceLock<PlaceholderSpec> = OnceLock::new();
    SPEC.get_or_init(|| {
        let root: Value = serde_json::from_str(crate::profiles::BUILTIN_PROMPTS_JSON)
            .expect("builtin_prompt_profiles.json is valid");
        serde_json::from_value(root["glossary"]["placeholder_spec"].clone())
            .expect("builtin_prompt_profiles.json has glossary.placeholder_spec")
    })
}

/// One entry type of the Entry Type Configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptEntryType {
    pub name: String,
    pub enabled: bool,
    pub has_gender: bool,
}

/// The settings the builders read (PySide6 passes them as the `GLOSSARY_*` environment of a run).
#[derive(Debug, Clone, Default)]
pub struct GlossaryPromptSettings {
    /// `glossary_target_language` (`GLOSSARY_TARGET_LANGUAGE`).
    pub language: String,
    /// `custom_entry_types`; empty means PySide6's `DEFAULT_CUSTOM_ENTRY_TYPES` (`get_custom_entry_types`).
    pub entry_types: Vec<PromptEntryType>,
    /// `custom_glossary_fields` (`GLOSSARY_CUSTOM_FIELDS`).
    pub custom_fields: Vec<String>,
    /// Minimal's "Include Description Column" (`include_description`).
    pub include_description: bool,
    /// "Include Gender Context" (`include_gender_context`).
    pub include_gender_context: bool,
    /// "Enable Relations Tracker" (`glossary_enable_relations_tracker`).
    pub relations_tracker: bool,
    /// Minimal's "Include Relations Column" (`glossary_minimal_include_relations`).
    pub minimal_relations: bool,
    /// `glossary_relations_field_name` as saved (see [`GlossaryPromptSettings::relations_field`]).
    pub relations_field_setting: String,
    /// `glossary_placeholder_texts`: `{name: text}` and `"@conditions": {name: [condition, ...]}`.
    pub placeholder_texts: Map<String, Value>,
}

pub(crate) fn truthy(value: &Value) -> bool {
    match value {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => matches!(s.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        _ => false,
    }
}

/// A JSON value that may also be kept as its JSON text (PySide6 passes these as JSON strings).
fn json_value(value: Option<Value>) -> Option<Value> {
    match value {
        Some(Value::String(s)) => serde_json::from_str::<Value>(&s).ok(),
        other => other,
    }
}

/// The configured entry types in PySide6's order. Glossarion Rust's settings store keeps a JSON
/// object's keys sorted, so the order PySide6 keeps (its defaults first, then the user's own types) is
/// rebuilt: PySide6's default types in their order, then the other types.
pub fn entry_types_from_value(value: Option<Value>) -> Vec<PromptEntryType> {
    let Some(Value::Object(map)) = json_value(value) else {
        return Vec::new();
    };
    let read = |name: &str, cfg: &Value| PromptEntryType {
        name: name.to_string(),
        enabled: cfg.get("enabled").map(truthy).unwrap_or(true),
        has_gender: cfg.get("has_gender").map(truthy).unwrap_or(false),
    };
    let mut out: Vec<PromptEntryType> = Vec::new();
    for (name, _, _) in &spec().default_entry_types {
        if let Some(cfg) = map.get(name) {
            out.push(read(name, cfg));
        }
    }
    for (name, cfg) in &map {
        if !out.iter().any(|t| &t.name == name) {
            out.push(read(name, cfg));
        }
    }
    out
}

/// A list setting given as a JSON array (or its text); anything else is empty.
pub fn string_list(value: Option<Value>) -> Vec<String> {
    match json_value(value) {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| match v {
                Value::String(s) => Some(s.clone()),
                Value::Null => None,
                other => Some(other.to_string()),
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// `relations_tracking.field_name` for the setting's value.
pub fn relations_field_name(setting: &str) -> String {
    let value = setting.trim();
    let rel = &spec().relations;
    if value.is_empty() || rel.reserved_fields.iter().any(|r| *r == value.to_lowercase()) {
        return rel.default_field.clone();
    }
    value.to_string()
}

impl GlossaryPromptSettings {
    /// The settings from `get(config key)`; a missing value reads as PySide6 reads a missing
    /// environment value (no custom fields, toggles off, English, the default entry types).
    pub fn from_lookup(get: impl Fn(&str) -> Option<Value>) -> Self {
        let flag = |key: &str| get(key).map(|v| truthy(&v)).unwrap_or(false);
        let text = |key: &str| match get(key) {
            Some(Value::String(s)) => s,
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let language = text("glossary_target_language");
        Self {
            language: if language.trim().is_empty() {
                "English".into()
            } else {
                language
            },
            entry_types: entry_types_from_value(get("custom_entry_types")),
            custom_fields: string_list(get("custom_glossary_fields")),
            include_description: flag("include_description"),
            include_gender_context: flag("include_gender_context"),
            relations_tracker: flag("glossary_enable_relations_tracker"),
            minimal_relations: flag("glossary_minimal_include_relations"),
            relations_field_setting: text("glossary_relations_field_name"),
            placeholder_texts: match json_value(get("glossary_placeholder_texts")) {
                Some(Value::Object(m)) => m,
                _ => Map::new(),
            },
        }
    }

    /// The entry types in effect: the configured ones, or PySide6's defaults when none are configured.
    pub fn effective_entry_types(&self) -> Vec<PromptEntryType> {
        if !self.entry_types.is_empty() {
            return self.entry_types.clone();
        }
        spec()
            .default_entry_types
            .iter()
            .map(|(name, enabled, has_gender)| PromptEntryType {
                name: name.clone(),
                enabled: *enabled,
                has_gender: *has_gender,
            })
            .collect()
    }

    /// `relations_tracking.field_name`: the relations column's name ("relations" when empty or when it
    /// names a built-in glossary column).
    pub fn relations_field(&self) -> String {
        relations_field_name(&self.relations_field_setting)
    }

    /// `is_relations_field`.
    pub fn is_relations_field(&self, name: &str) -> bool {
        let folded = name.trim().to_lowercase();
        !folded.is_empty() && folded == self.relations_field().trim().to_lowercase()
    }

    /// `minimal_tracking_enabled`: the tracker and Minimal's "Include Relations Column".
    pub fn minimal_tracking(&self) -> bool {
        self.relations_tracker && self.minimal_relations
    }

    /// `_glossary_description_active`: "description" (any casing) is a custom field.
    pub fn description_field_active(&self) -> bool {
        self.custom_fields
            .iter()
            .any(|f| f.trim().eq_ignore_ascii_case("description"))
    }

    /// `placeholder_text_overrides`: the stored texts (string values only).
    fn text_override(&self, name: &str) -> Option<&str> {
        self.placeholder_texts.get(name).and_then(Value::as_str)
    }

    /// `placeholder_text`: the stored text, else the built-in one.
    pub fn placeholder_text(&self, name: &str) -> String {
        match self.text_override(name) {
            Some(text) => text.to_string(),
            None => spec().texts.get(name).cloned().unwrap_or_default(),
        }
    }

    /// `placeholder_conditions`: the stored conditions, else the built-in ones; locked ones always first.
    pub fn placeholder_conditions(&self, name: &str) -> Vec<String> {
        let stored = self
            .placeholder_texts
            .get("@conditions")
            .and_then(Value::as_object)
            .filter(|_| spec().conditions.contains_key(name))
            .and_then(|c| c.get(name))
            .and_then(Value::as_array);
        let mut conditions: Vec<String> = match stored {
            Some(list) => {
                let mut out: Vec<String> = Vec::new();
                for c in list.iter().filter_map(normalize_condition) {
                    if !out.contains(&c) {
                        out.push(c);
                    }
                }
                out
            }
            None => spec().conditions.get(name).cloned().unwrap_or_default(),
        };
        if let Some(locked) = spec().locked_conditions.get(name) {
            for c in locked.iter().rev() {
                if !conditions.contains(c) {
                    conditions.insert(0, c.clone());
                }
            }
        }
        conditions
    }
}

/// `normalize_placeholder_condition`: a stored condition in its canonical form, or None.
pub fn normalize_condition(value: &Value) -> Option<String> {
    let text = value.as_str().unwrap_or("").trim();
    let negated = text.starts_with('!');
    let body = if negated { text[1..].trim() } else { text };
    let body = if let Some(name) = body.strip_prefix("entry_type:") {
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        format!("entry_type:{name}")
    } else if ["description", "gender_types", "gender_context", "relations"].contains(&body) {
        body.to_string()
    } else {
        return None;
    };
    Some(if negated { format!("!{body}") } else { body })
}

/// `glossary_refinement._refinement_type_key`: singular/plural and case folded.
pub fn type_key(value: &str) -> String {
    let key = value.trim().to_lowercase();
    if key == "term" || key == "terms" {
        return "terms".into();
    }
    if key.chars().count() > 3 && key.ends_with("ies") {
        return format!("{}y", &key[..key.len() - 3]);
    }
    if ["sses", "xes", "ches", "shes", "zes"].iter().any(|s| key.ends_with(s)) {
        return key[..key.len() - 2].to_string();
    }
    if key.chars().count() > 1
        && key.ends_with('s')
        && !key.ends_with("ss")
        && !key.ends_with("us")
        && !key.ends_with("is")
    {
        return key[..key.len() - 1].to_string();
    }
    key
}

/// Which prompt a placeholder is filled for (`PlaceholderConditionFacts.mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptMode {
    /// Balanced/Full extraction and the Glossary Refinement.
    Balanced,
    Minimal,
}

/// `PlaceholderConditionFacts`: what the placeholder conditions are checked against. A value given
/// here is used instead of the settings' own.
struct Facts<'a> {
    s: &'a GlossaryPromptSettings,
    mode: PromptMode,
    description: Option<bool>,
    gender_context: Option<bool>,
    relations: Option<bool>,
}

impl<'a> Facts<'a> {
    fn new(s: &'a GlossaryPromptSettings, mode: PromptMode) -> Self {
        Self {
            s,
            mode,
            description: None,
            gender_context: None,
            relations: None,
        }
    }

    fn value(&self, flag: &str) -> bool {
        match flag {
            "description" => self.description.unwrap_or_else(|| match self.mode {
                PromptMode::Minimal => self.s.include_description,
                PromptMode::Balanced => self.s.description_field_active(),
            }),
            "gender_types" => !gender_type_names(&self.s.effective_entry_types()).is_empty(),
            "gender_context" => self.gender_context.unwrap_or(self.s.include_gender_context),
            _ => self.relations.unwrap_or_else(|| match self.mode {
                PromptMode::Minimal => self.s.minimal_tracking(),
                PromptMode::Balanced => self.s.relations_tracker,
            }),
        }
    }

    fn holds(&self, condition: &str) -> bool {
        let negated = condition.starts_with('!');
        let body = if negated { &condition[1..] } else { condition };
        let value = if let Some(type_name) = body.strip_prefix("entry_type:") {
            let key = type_key(type_name);
            self.s
                .effective_entry_types()
                .iter()
                .any(|t| type_key(&t.name) == key && t.enabled)
        } else {
            self.value(body)
        };
        value != negated
    }

    /// `placeholder_conditions_met`.
    fn met(&self, name: &str) -> bool {
        self.s
            .placeholder_conditions(name)
            .iter()
            .all(|c| self.holds(c))
    }
}

/// `gender_entry_type_names`: the enabled entry types with gender, in their order.
pub fn gender_type_names(types: &[PromptEntryType]) -> Vec<String> {
    types
        .iter()
        .filter(|t| t.enabled && t.has_gender)
        .map(|t| t.name.clone())
        .collect()
}

/// `_strip_placeholder_line`: remove every line holding only `placeholder` (with an optional "- ").
pub fn strip_placeholder_line(text: &str, placeholder: &str) -> String {
    let re = regex::Regex::new(&format!(
        r"(?m)^[ \t]*-?[ \t]*{}[ \t]*\r?\n?",
        regex::escape(placeholder)
    ))
    .expect("placeholder line pattern");
    re.replace_all(text, "").into_owned()
}

/// `_expand_line_placeholder`: an empty text removes the placeholder's line instead.
pub fn expand_line_placeholder(text: &str, placeholder: &str, value: &str) -> String {
    let text = if value.is_empty() {
        strip_placeholder_line(text, placeholder)
    } else {
        text.to_string()
    };
    text.replace(placeholder, value)
}

/// `gender_instruction_text`.
fn gender_instruction_text(s: &GlossaryPromptSettings, mode: PromptMode) -> String {
    let names = gender_type_names(&s.effective_entry_types());
    if !Facts::new(s, mode).met("gender_instruction") {
        return String::new();
    }
    s.placeholder_text("gender_instruction")
        .replace("{gender_types}", &names.join(", "))
}

/// `_apply_subject_tracking_placeholder`.
fn apply_subject_tracking(prompt: &str, s: &GlossaryPromptSettings, mode: PromptMode) -> String {
    const PH: &str = "{subject_tracking_instruction}";
    if !prompt.contains(PH) {
        return prompt.to_string();
    }
    if Facts::new(s, mode).met("subject_tracking_instruction") {
        expand_line_placeholder(prompt, PH, &s.placeholder_text("subject_tracking_instruction"))
    } else {
        strip_placeholder_line(prompt, PH)
    }
}

/// `_apply_description_rule_placeholders`.
fn apply_description_rules(prompt: &str, s: &GlossaryPromptSettings, active: bool, mode: PromptMode) -> String {
    let sp = spec();
    let inline = &sp.description_inline;
    let all: Vec<&String> = sp
        .description_line
        .iter()
        .chain(sp.description_inline.iter())
        .chain(sp.no_description_line.iter())
        .collect();
    if !all.iter().any(|name| prompt.contains(&format!("{{{name}}}"))) {
        return prompt.to_string();
    }
    let mut facts = Facts::new(s, mode);
    facts.description = Some(active);
    let mut out = prompt.to_string();
    for name in all {
        let ph = format!("{{{name}}}");
        if !out.contains(&ph) {
            continue;
        }
        let is_inline = inline.contains(name);
        if facts.met(name) {
            let text = s.placeholder_text(name);
            out = if is_inline {
                out.replace(&ph, &text)
            } else {
                expand_line_placeholder(&out, &ph, &text)
            };
        } else {
            out = if is_inline {
                out.replace(&ph, "")
            } else {
                strip_placeholder_line(&out, &ph)
            };
        }
    }
    static BLANKS: OnceLock<regex::Regex> = OnceLock::new();
    let re = BLANKS.get_or_init(|| regex::Regex::new(r"\n{3,}").expect("blank lines pattern"));
    re.replace_all(&out, "\n\n").into_owned()
}

/// `relations_tracking.instruction_columns`.
fn instruction_columns(columns: &[String], field: &str) -> Vec<String> {
    let mut names: Vec<String> = columns
        .iter()
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .collect();
    if !names.iter().any(|n| n.to_lowercase() == field.to_lowercase()) {
        names.push(field.to_string());
    }
    names
}

/// `relations_tracking._example_row`.
fn example_row(example: &BTreeMap<String, String>, columns: &[String], field: &str) -> String {
    columns
        .iter()
        .map(|name| {
            if name.to_lowercase() == field.to_lowercase() {
                example.get("relations").cloned().unwrap_or_default()
            } else {
                example.get(&name.to_lowercase()).cloned().unwrap_or_default()
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// `relations_tracking.instruction_text`.
fn relations_instruction_text(
    s: &GlossaryPromptSettings,
    declare_column: bool,
    columns: Option<&[String]>,
) -> String {
    let rel = &spec().relations;
    let field = s.relations_field();
    let language = if s.language.trim().is_empty() {
        "English".to_string()
    } else {
        s.language.trim().to_string()
    };
    let (layout, rule) = match columns.filter(|c| !c.is_empty()) {
        Some(cols) => {
            let layout = instruction_columns(cols, &field);
            let index = layout
                .iter()
                .position(|n| n.to_lowercase() == field.to_lowercase())
                .unwrap_or(0)
                + 1;
            let rule = rel
                .column_rule_position
                .replace("{index}", &index.to_string())
                .replace("{total}", &layout.len().to_string())
                .replace("{columns}", &layout.join(", "));
            (layout, rule)
        }
        None => (instruction_columns(&rel.base_columns, &field), rel.column_rule.clone()),
    };
    let empty = BTreeMap::new();
    let row = |i: usize| example_row(rel.example_rows.get(i).unwrap_or(&empty), &layout, &field);
    let gender_types = gender_type_names(&s.effective_entry_types()).join(", ");
    let mut text = s
        .placeholder_text("relations_instruction")
        .replace("{column_rule}", &rule)
        .replace("{example_row_1}", &row(0))
        .replace("{example_row_2}", &row(1))
        .replace("{field}", &field)
        .replace("{language}", &language)
        .replace(
            "{gender_types}",
            if gender_types.trim().is_empty() {
                "character"
            } else {
                gender_types.trim()
            },
        );
    if declare_column {
        text = format!("{}{}", rel.declare.replace("{field}", &field), text);
    }
    text
}

/// `_apply_relations_placeholder` / `relations_tracking.apply_relations_placeholder`: expand
/// `{relations_instruction}` while the tracker asks for relations (and the placeholder's conditions
/// hold), else remove its line.
fn apply_relations(
    prompt: &str,
    s: &GlossaryPromptSettings,
    enabled: bool,
    declare_column: bool,
    columns: Option<&[String]>,
    mode: PromptMode,
) -> String {
    const PH: &str = "{relations_instruction}";
    if !prompt.contains(PH) {
        return prompt.to_string();
    }
    let enabled = enabled && {
        let mut facts = Facts::new(s, mode);
        facts.relations = Some(true);
        facts.met("relations_instruction")
    };
    if !enabled {
        return strip_placeholder_line(prompt, PH);
    }
    let text = relations_instruction_text(s, declare_column, columns);
    if text.is_empty() {
        return strip_placeholder_line(prompt, PH).replace(PH, "");
    }
    prompt.replace(PH, &text)
}

/// `_entries_phrase` (Balanced/Full `{entries}`): "Character, Term, & Locations entries".
fn entries_phrase(types: &[PromptEntryType]) -> String {
    let items: Vec<String> = types
        .iter()
        .filter(|t| t.enabled)
        .filter_map(|t| {
            let label = t.name.replace('_', " ").trim().to_string();
            let mut chars = label.chars();
            let first = chars.next()?;
            Some(first.to_uppercase().collect::<String>() + chars.as_str())
        })
        .collect();
    match items.len() {
        0 => "entries".into(),
        1 => format!("{} entries", items[0]),
        2 => format!("{} & {} entries", items[0], items[1]),
        n => format!("{}, & {} entries", items[..n - 1].join(", "), items[n - 1]),
    }
}

/// `_extraction_custom_fields`: with the Relations Tracker on, the relations column is always asked for
/// (added last when the list lacks it).
pub fn extraction_custom_fields(s: &GlossaryPromptSettings) -> Vec<String> {
    let current = s.custom_fields.clone();
    if !s.relations_tracker || current.iter().any(|f| s.is_relations_field(f)) {
        return current;
    }
    let mut out = current;
    out.push(s.relations_field());
    out
}

/// `_persisted_custom_fields`: the columns written to the glossary; never the relations column while
/// the tracker records it.
pub fn persisted_custom_fields(s: &GlossaryPromptSettings) -> Vec<String> {
    if !s.relations_tracker {
        return s.custom_fields.clone();
    }
    s.custom_fields
        .iter()
        .filter(|f| !s.is_relations_field(f))
        .cloned()
        .collect()
}

const BASE_COLUMNS: [&str; 4] = ["type", "raw_name", "translated_name", "gender"];

/// The Balanced/Full extraction system prompt (`build_prompt`): `template` is the active prompt (blank
/// means PySide6's default).
pub fn build_balanced_prompt(template: &str, s: &GlossaryPromptSettings) -> String {
    let template = template.trim();
    let mut prompt = if template.is_empty() {
        crate::profiles::default_glossary_prompt("balanced_full").to_string()
    } else {
        template.to_string()
    };
    let types = s.effective_entry_types();
    let entries = entries_phrase(&types);
    let gender_instruction = gender_instruction_text(s, PromptMode::Balanced);

    prompt = prompt.replace("{language}", &s.language);
    prompt = prompt.replace("{entries}", &entries);
    prompt = prompt.replace("{{entries}}", &entries);
    prompt = prompt.replace("{gender_instruction}", &gender_instruction);
    prompt = apply_subject_tracking(&prompt, s, PromptMode::Balanced);
    prompt = apply_description_rules(&prompt, s, s.description_field_active(), PromptMode::Balanced);

    let has_fields = prompt.contains("{fields}");
    let has_fields1 = prompt.contains("{fields1}");
    let mut relations_columns: Option<Vec<String>> = None;
    if has_fields || has_fields1 {
        let enabled: Vec<&PromptEntryType> = types.iter().filter(|t| t.enabled).collect();
        let custom_fields = extraction_custom_fields(s);
        let mut header: Vec<String> = BASE_COLUMNS.iter().map(|c| c.to_string()).collect();
        header.extend(custom_fields.iter().cloned());
        relations_columns = Some(header.clone());
        let type_names: Vec<&str> = enabled.iter().map(|t| t.name.as_str()).collect();

        if has_fields1 {
            let mut spec_lines = vec![format!(
                "Columns (separated by Unit Separator character \\x1F):\n{}",
                header.join("\\x1F")
            )];
            if !type_names.is_empty() {
                spec_lines.push(format!("Entry Types:\n{}", type_names.join(", ")));
            }
            prompt = prompt.replace("{fields1}", &spec_lines.join("\n"));
        }

        if has_fields {
            let upper = prompt.to_uppercase();
            let fields_str = if upper.contains("CSV") || upper.contains("COMMA") || upper.contains("SEPARATOR") {
                let mut spec_lines = vec![format!("Columns:\n{}", header.join(", "))];
                if !type_names.is_empty() {
                    spec_lines.push(format!("Entry Types:\n{}", type_names.join(", ")));
                }
                spec_lines.join("\n")
            } else {
                json_fields_spec(&enabled, &custom_fields)
            };
            prompt = prompt.replace("{fields}", &fields_str);
        }
    }

    prompt = apply_relations(
        &prompt,
        s,
        s.relations_tracker,
        false,
        relations_columns.as_deref(),
        PromptMode::Balanced,
    );

    prompt = prompt
        .replace("{chapter_text}", "")
        .replace("{{chapter_text}}", "")
        .replace("{text}", "")
        .replace("{{text}}", "");
    let mut out = prompt.trim_end().to_string();
    if let Some(stripped) = out.strip_suffix("Text:") {
        out = stripped.trim_end().to_string();
    }
    out
}

/// `build_prompt`'s `{fields}` for a prompt that does not ask for CSV: the JSON field list.
fn json_fields_spec(enabled: &[&PromptEntryType], custom_fields: &[String]) -> String {
    let mut lines: Vec<String> = vec![
        "Extract entities and return as a JSON array.".into(),
        "Each entry must be a JSON object with these exact fields:".into(),
        String::new(),
    ];
    for t in enabled {
        lines.push(format!("For {}s:", t.name));
        lines.push(format!("  \"type\": \"{}\" (required)", t.name));
        lines.push("  \"raw_name\": the name in original language/script (required)".into());
        lines.push("  \"translated_name\": English translation or romanization (required)".into());
        if t.has_gender {
            lines.push(format!(
                "  \"gender\": \"Male\", \"Female\", or \"Unknown\" (required for {} entries)",
                t.name
            ));
        }
        lines.push(String::new());
    }
    if !custom_fields.is_empty() {
        lines.push("Additional custom fields to include:".into());
        for field in custom_fields {
            lines.push(format!("  \"{field}\": appropriate value"));
        }
        lines.push(String::new());
    }
    if !enabled.is_empty() {
        lines.push("Example output format:".into());
        lines.push("[".into());
        let extra: String = custom_fields
            .iter()
            .map(|f| format!(", \"{f}\": \"example value\""))
            .collect();
        let mut examples: Vec<String> = Vec::new();
        if let Some(t) = enabled.iter().find(|t| t.has_gender) {
            examples.push(format!(
                "  {{\"type\": \"{}\", \"raw_name\": \"田中太郎\", \"translated_name\": \"Tanaka Taro\", \"gender\": \"Male\"{extra}}}",
                t.name
            ));
        }
        if enabled.iter().any(|t| t.name == "term") {
            examples.push(format!(
                "  {{\"type\": \"term\", \"raw_name\": \"東京駅\", \"translated_name\": \"Tokyo Station\"{extra}}}"
            ));
        }
        lines.push(examples.join(",\n"));
        lines.push("]".into());
    }
    lines.join("\n")
}

/// The Minimal extraction system prompt (`build_minimal_system_prompt`) with everything but the
/// per-request `{marker}` filled; `template` already has `{min_frequency}`, `{max_names}` and
/// `{max_titles}` filled (blank means PySide6's default).
pub fn build_minimal_prompt(template: &str, s: &GlossaryPromptSettings) -> String {
    let mut prompt = if template.trim().is_empty() {
        crate::profiles::default_glossary_prompt("minimal").to_string()
    } else {
        template.to_string()
    };
    prompt = prompt.replace("{language}", &s.language);
    prompt = apply_subject_tracking(&prompt, s, PromptMode::Minimal);
    prompt = prompt.replace("{gender_instruction}", &gender_instruction_text(s, PromptMode::Minimal));

    let minimal_on = s.minimal_tracking() && {
        let mut facts = Facts::new(s, PromptMode::Minimal);
        facts.relations = Some(true);
        facts.met("relations_instruction")
    };
    let uses_fields = prompt.contains("{fields}") || prompt.contains("{fields1}");
    let declare = !(uses_fields && s.custom_fields.iter().any(|f| s.is_relations_field(f)));
    let sink_columns: Option<Vec<String>> = if minimal_on && prompt.contains("{relations_instruction}") {
        Some(minimal_columns(&prompt, s, uses_fields))
    } else {
        None
    };
    prompt = apply_relations(
        &prompt,
        s,
        minimal_on,
        declare,
        sink_columns.as_deref(),
        PromptMode::Minimal,
    );

    let has_fields1 = prompt.contains("{fields1}");
    let has_fields = prompt.contains("{fields}");
    let has_entries = prompt.contains("{entries}");
    if has_fields1 || has_fields || has_entries {
        let mut custom_fields = s.custom_fields.clone();
        if s.relations_tracker && !minimal_on {
            custom_fields.retain(|f| !s.is_relations_field(f));
        }
        let mut header: Vec<String> = BASE_COLUMNS.iter().map(|c| c.to_string()).collect();
        header.extend(custom_fields);
        if has_fields1 {
            prompt = prompt.replace(
                "{fields1}",
                &format!(
                    "Columns (separated by Unit Separator character \\x1F):\n{}",
                    header.join("\\x1F")
                ),
            );
        }
        if has_fields {
            prompt = prompt.replace("{fields}", &format!("Columns:\n{}", header.join(", ")));
        }
        if has_entries {
            let list = &spec().minimal_entry_types;
            let entries = match list.split_last() {
                Some((last, rest)) => format!("{}, & {}", rest.join(", "), last),
                None => String::new(),
            };
            prompt = prompt.replace("{entries}", &entries);
        }
    }
    apply_description_rules(&prompt, s, s.include_description, PromptMode::Minimal)
}

/// `_minimal_relations_sink`'s columns: the `{fields}` header, else the prompt's own "Columns in this
/// exact order:" line, else `_MINIMAL_DEFAULT_COLUMNS`.
fn minimal_columns(prompt: &str, s: &GlossaryPromptSettings, uses_fields: bool) -> Vec<String> {
    if uses_fields {
        let mut cols: Vec<String> = BASE_COLUMNS.iter().map(|c| c.to_string()).collect();
        cols.extend(s.custom_fields.iter().cloned());
        return cols;
    }
    static LINE: OnceLock<regex::Regex> = OnceLock::new();
    let re = LINE.get_or_init(|| {
        regex::Regex::new(r"(?i)Columns in this exact order:\s*([^\n]+)").expect("columns line pattern")
    });
    let cols: Vec<String> = re
        .captures(prompt)
        .map(|c| {
            c[1].split(',')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect()
        })
        .unwrap_or_default();
    if cols.is_empty() {
        spec().minimal_default_columns.clone()
    } else {
        cols
    }
}

/// The columns after `gender` that a response to the bucket's prompt `template` has, in order: what its
/// rows are read with. Balanced/Full: the custom columns the model is asked for (with the relations
/// column while the tracker is on). Minimal: the `{fields}` header's custom columns, else the prompt's
/// own "Columns in this exact order:" list, and the relations column when the prompt declares it as
/// the extra last column.
pub fn response_custom_fields(template: &str, bucket: &str, s: &GlossaryPromptSettings) -> Vec<String> {
    if bucket != "minimal" {
        return extraction_custom_fields(s);
    }
    let uses_fields = template.contains("{fields}") || template.contains("{fields1}");
    let minimal_on = s.minimal_tracking() && template.contains("{relations_instruction}") && {
        let mut facts = Facts::new(s, PromptMode::Minimal);
        facts.relations = Some(true);
        facts.met("relations_instruction")
    };
    let mut fields: Vec<String> = if uses_fields {
        let mut f = s.custom_fields.clone();
        if s.relations_tracker && !minimal_on {
            f.retain(|x| !s.is_relations_field(x));
        }
        f
    } else {
        minimal_columns(template, s, false)
            .into_iter()
            .filter(|c| !BASE_COLUMNS.contains(&c.to_lowercase().as_str()))
            .collect()
    };
    if minimal_on && !fields.iter().any(|f| s.is_relations_field(f)) {
        fields.push(s.relations_field());
    }
    fields
}

/// The extraction system prompt of a bucket ("minimal" or Balanced/Full) built from the settings.
pub fn build_extraction_prompt(template: &str, bucket: &str, s: &GlossaryPromptSettings) -> String {
    if bucket == "minimal" {
        build_minimal_prompt(template, s)
    } else {
        build_balanced_prompt(template, s)
    }
}

/// `glossary_refinement.surname_tracking_instruction_text`: the stored or built-in text while its
/// conditions hold (built in: an enabled Surnames entry type exists), else "".
pub fn surname_tracking_instruction_text(s: &GlossaryPromptSettings) -> String {
    if !Facts::new(s, PromptMode::Balanced).met("surname_tracking_instruction") {
        return String::new();
    }
    s.placeholder_text("surname_tracking_instruction")
}

/// `glossary_refinement._apply_surname_tracking_placeholder`: expand `{surname_tracking_instruction}`
/// (and `{{...}}`); an empty expansion removes its line.
pub fn apply_surname_tracking_placeholder(prompt: &str, s: &GlossaryPromptSettings) -> String {
    const PH: &str = "{surname_tracking_instruction}";
    if !prompt.contains(PH) {
        return prompt.to_string();
    }
    let text = surname_tracking_instruction_text(s);
    let prompt = expand_line_placeholder(prompt, &format!("{{{PH}}}"), &text);
    expand_line_placeholder(&prompt, PH, &text)
}

/// `glossary_refinement.relations_linking_instruction_text`: the stored or built-in text with
/// `{field}` = the relations column's name while its conditions hold (always: the Relations Tracker
/// is on), else "" (its line is removed).
pub fn relations_linking_instruction_text(s: &GlossaryPromptSettings) -> String {
    if !Facts::new(s, PromptMode::Balanced).met("relations_linking_instruction") {
        return String::new();
    }
    s.placeholder_text("relations_linking_instruction")
        .replace("{field}", &s.relations_field())
}

/// `glossary_refinement._apply_relations_linking_placeholder`: expand
/// `{relations_linking_instruction}` (and `{{...}}`); an empty expansion removes its line.
pub fn apply_relations_linking_placeholder(prompt: &str, s: &GlossaryPromptSettings) -> String {
    const PH: &str = "{relations_linking_instruction}";
    if !prompt.contains(PH) {
        return prompt.to_string();
    }
    let text = relations_linking_instruction_text(s);
    let prompt = expand_line_placeholder(prompt, &format!("{{{PH}}}"), &text);
    expand_line_placeholder(&prompt, PH, &text)
}

// ── The Placeholder Text editor (GlossaryManager_GUI._open_placeholder_text_dialog) ─────────────────
// The editor's own UI texts, word for word from `extract_glossary_from_epub.py` (`_LINE_NOTE`,
// `_INLINE_NOTE`, `_EDITABLE_PLACEHOLDERS`, `_CONDITION_PHRASES`, `CONDITION_LABELS`). They are shown
// in the dialog and never sent to a model.

const LINE_NOTE: (&str, &str) = ("; its line is removed otherwise.", " An empty text removes the line. No tokens.");
const INLINE_NOTE: (&str, &str) = (
    "; empty otherwise (the sentence stays).",
    " No tokens. Inline: keep the leading space.",
);

/// `_EDITABLE_PLACEHOLDERS`: (name, note parts) in the order of the placeholder line.
pub const EDITABLE_PLACEHOLDERS: [(&str, (&str, &str)); 13] = [
    ("description_mandatory", LINE_NOTE),
    ("description_detailed", LINE_NOTE),
    ("description_in_language", INLINE_NOTE),
    ("description_excluded_note", INLINE_NOTE),
    ("description_example", LINE_NOTE),
    ("example", LINE_NOTE),
    ("description_name_split_example", LINE_NOTE),
    ("name_split_example", LINE_NOTE),
    (
        "gender_instruction",
        (
            "; empty otherwise.",
            " Token: {gender_types} (the entry types with gender, comma-separated).",
        ),
    ),
    ("subject_tracking_instruction", LINE_NOTE),
    (
        "relations_instruction",
        (
            "; its line is removed otherwise.",
            " Tokens (all optional): {field} (the relations column name), {language} (target language), {gender_types} (the entry types with gender, comma-separated; \"character\" when none has gender), {column_rule} (the sentence that says which column the relations go in), {example_row_1} and {example_row_2} (two example rows in the prompt's column layout). Minimal: when the prompt's own column list does not include the relations column, \"Add a `{field}` column as one extra LAST column of every row. \" is put in front.",
        ),
    ),
    ("surname_tracking_instruction", LINE_NOTE),
    (
        "relations_linking_instruction",
        (
            "; its line is removed otherwise.",
            " An empty text removes the line. Token: {field} (the relations column name).",
        ),
    ),
];

/// `REFINEMENT_ONLY_PLACEHOLDERS`: placeholders of the Glossary Refinement prompts only.
pub const REFINEMENT_ONLY_PLACEHOLDERS: [&str; 2] = ["surname_tracking_instruction", "relations_linking_instruction"];

/// The flag conditions in the order of `CONDITION_LABELS`: (condition, sentence part, picker label).
const CONDITION_TEXTS: [(&str, &str, &str); 8] = [
    ("description", "the description column is on (Balanced/Full: 'description' in Custom Fields; Minimal: Include Description Column)", "Description column is on"),
    ("!description", "the description column is off (Balanced/Full: no 'description' in Custom Fields; Minimal: Include Description Column off)", "Description column is off"),
    ("gender_types", "at least one enabled entry type has gender", "An enabled entry type has gender"),
    ("!gender_types", "no enabled entry type has gender", "No enabled entry type has gender"),
    ("gender_context", "Include Gender Context is on", "Include Gender Context is on"),
    ("!gender_context", "Include Gender Context is off", "Include Gender Context is off"),
    ("relations", "the Relations Tracker is on (Minimal: and its Include Relations Column)", "Relations Tracker is on"),
    ("!relations", "the Relations Tracker is off (Minimal: or its Include Relations Column)", "Relations Tracker is off"),
];

/// `_entry_type_label`.
fn entry_type_label(type_name: &str) -> String {
    let label = type_name.replace('_', " ");
    let label = label.trim();
    let mut chars = label.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

/// `describe_placeholder_condition`: a condition in words, or (`label`) the picker's short label.
pub fn describe_condition(condition: &str, label: bool) -> String {
    if let Some((_, phrase, short)) = CONDITION_TEXTS.iter().find(|(c, _, _)| *c == condition) {
        let text: &str = if label { *short } else { *phrase };
        return text.to_string();
    }
    let negated = condition.starts_with('!');
    let body = condition.trim_start_matches('!');
    let type_name = entry_type_label(body.strip_prefix("entry_type:").unwrap_or(body));
    if label {
        format!("{type_name} entry type is {}enabled", if negated { "not " } else { "" })
    } else {
        format!("{} enabled {type_name} entry type exists", if negated { "no" } else { "an" })
    }
}

/// `describe_placeholder_conditions`.
pub fn describe_conditions(conditions: &[String]) -> String {
    if conditions.is_empty() {
        return "Always active".into();
    }
    let parts: Vec<String> = conditions.iter().map(|c| describe_condition(c, false)).collect();
    format!("Active when {}", parts.join(" and "))
}

/// `placeholder_note`: when the placeholder is active (`conditions`) and what it takes.
pub fn placeholder_note(name: &str, conditions: &[String]) -> String {
    let parts = EDITABLE_PLACEHOLDERS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, p)| *p)
        .unwrap_or(LINE_NOTE);
    let when = describe_conditions(conditions);
    let note = if conditions.is_empty() {
        format!("{when}.{}", parts.1)
    } else {
        format!("{when}{}{}", parts.0, parts.1)
    };
    if REFINEMENT_ONLY_PLACEHOLDERS.contains(&name) {
        let mut chars = note.chars();
        let first = chars.next().map(|c| c.to_lowercase().collect::<String>()).unwrap_or_default();
        return format!("Glossary Refinement prompts: {first}{}", chars.as_str());
    }
    note
}

/// The dialog's condition pickers (`condition_options`): (label, condition) for the flags, then each
/// entry type (and any type a condition names) as "enabled" / "not enabled", then any other stored
/// condition.
pub fn condition_options(conditions: &[String], entry_types: &[PromptEntryType]) -> Vec<(String, String)> {
    let mut options: Vec<String> = CONDITION_TEXTS.iter().map(|(c, _, _)| c.to_string()).collect();
    let mut type_names: Vec<String> = Vec::new();
    let mut keys: Vec<String> = Vec::new();
    let named = conditions
        .iter()
        .filter_map(|c| c.trim_start_matches('!').strip_prefix("entry_type:").map(str::to_string));
    for type_name in entry_types.iter().map(|t| t.name.clone()).chain(named) {
        let key = type_key(&type_name);
        if !keys.contains(&key) {
            keys.push(key);
            type_names.push(type_name);
        }
    }
    for type_name in type_names {
        options.push(format!("entry_type:{type_name}"));
        options.push(format!("!entry_type:{type_name}"));
    }
    for c in conditions {
        if !options.contains(c) {
            options.push(c.clone());
        }
    }
    options
        .into_iter()
        .map(|c| (describe_condition(&c, true), c))
        .collect()
}

/// `placeholder_condition_status`: whether `conditions` hold in `mode` with these settings, and the ones
/// that do not.
pub fn condition_status(s: &GlossaryPromptSettings, mode: PromptMode, conditions: &[String]) -> (bool, Vec<String>) {
    let facts = Facts::new(s, mode);
    let unmet: Vec<String> = conditions.iter().filter(|c| !facts.holds(c)).cloned().collect();
    (unmet.is_empty(), unmet)
}

/// What the Placeholder Text editor shows for each editable placeholder, in the placeholder line's
/// order (`editable_placeholders` plus the dialog's "Right now" line). `draft_conditions` are the
/// dialog's unsaved conditions ({name: [...]}); they replace the saved ones for the note, the
/// pickers and the status (a locked condition stays, as in PySide6).
pub fn placeholder_editor_items(s: &GlossaryPromptSettings, draft_conditions: &Map<String, Value>) -> Vec<Value> {
    let defaults = GlossaryPromptSettings::default();
    let entry_types = s.effective_entry_types();
    EDITABLE_PLACEHOLDERS
        .iter()
        .map(|(name, _)| {
            let name = *name;
            let saved = s.placeholder_conditions(name);
            let conditions: Vec<String> = match draft_conditions.get(name).and_then(Value::as_array) {
                Some(list) => {
                    let mut out: Vec<String> = Vec::new();
                    for c in list.iter().filter_map(normalize_condition) {
                        if !out.contains(&c) {
                            out.push(c);
                        }
                    }
                    if let Some(locked) = spec().locked_conditions.get(name) {
                        for c in locked.iter().rev() {
                            if !out.contains(c) {
                                out.insert(0, c.clone());
                            }
                        }
                    }
                    out
                }
                None => saved.clone(),
            };
            let modes: Vec<(&str, PromptMode)> = if REFINEMENT_ONLY_PLACEHOLDERS.contains(&name) {
                vec![("Glossary Refinement", PromptMode::Balanced)]
            } else {
                vec![("Balanced/Full", PromptMode::Balanced), ("Minimal", PromptMode::Minimal)]
            };
            let status: Vec<Value> = modes
                .iter()
                .map(|(label, mode)| {
                    let (active, unmet) = condition_status(s, *mode, &conditions);
                    let unmet: Vec<String> = unmet.iter().map(|c| describe_condition(c, true)).collect();
                    serde_json::json!({ "label": label, "active": active, "unmet": unmet })
                })
                .collect();
            let options: Vec<Value> = condition_options(&conditions, &entry_types)
                .into_iter()
                .map(|(label, value)| serde_json::json!({ "label": label, "value": value }))
                .collect();
            serde_json::json!({
                "name": name,
                "default": spec().texts.get(name).cloned().unwrap_or_default(),
                "text": s.placeholder_text(name),
                "stored": s.text_override(name).is_some(),
                "note": placeholder_note(name, &conditions),
                "conditions": conditions,
                "saved_conditions": saved,
                "default_conditions": defaults.placeholder_conditions(name),
                "locked": spec().locked_conditions.get(name).cloned().unwrap_or_default(),
                "options": options,
                "status": status,
                "refinement_only": REFINEMENT_ONLY_PLACEHOLDERS.contains(&name),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_editor_matches_pyside6_notes_and_conditions() {
        let s = GlossaryPromptSettings::default();
        let items = placeholder_editor_items(&s, &Map::new());
        let names: Vec<&str> = items.iter().map(|i| i["name"].as_str().unwrap()).collect();
        assert_eq!(names.len(), 13);
        assert_eq!(names[0], "description_mandatory");
        assert_eq!(names[11], "surname_tracking_instruction");
        assert_eq!(names[12], "relations_linking_instruction");
        // test_refinement_relations_linking.py::test_placeholder_is_refinement_only_and_locked_to_the_tracker
        assert_eq!(items[12]["locked"], serde_json::json!(["relations"]));
        assert_eq!(items[12]["refinement_only"], true);
        assert_eq!(
            items[12]["default"],
            "Entries that the descriptions show are the same character (nicknames, titles, aliases, codenames, identical clones) get a note in the `{field}` column naming the main entry, written as `main raw_name: Nickname` (or Title, Alias, Codename, Clone), so they are linked."
        );
        assert_eq!(
            items[12]["note"],
            "Glossary Refinement prompts: active when the Relations Tracker is on (Minimal: and its Include Relations Column); its line is removed otherwise. An empty text removes the line. Token: {field} (the relations column name)."
        );
        // placeholder_note('description_mandatory') in PySide6
        assert_eq!(
            items[0]["note"],
            "Active when the description column is on (Balanced/Full: 'description' in Custom Fields; Minimal: Include Description Column); its line is removed otherwise. An empty text removes the line. No tokens."
        );
        assert_eq!(
            items[11]["note"],
            "Glossary Refinement prompts: active when an enabled Surnames entry type exists; its line is removed otherwise. An empty text removes the line. No tokens."
        );
        assert_eq!(placeholder_note("example", &[]), "Always active. An empty text removes the line. No tokens.");
        // The relations condition is locked: a draft without it keeps it.
        let mut drafts = Map::new();
        drafts.insert("relations_instruction".into(), serde_json::json!(["gender_context"]));
        let items = placeholder_editor_items(&s, &drafts);
        let rel = items.iter().find(|i| i["name"] == "relations_instruction").unwrap();
        assert_eq!(rel["conditions"], serde_json::json!(["relations", "gender_context"]));
        assert_eq!(rel["status"][0]["active"], false);
        assert_eq!(rel["status"][0]["unmet"][0], "Relations Tracker is on");
        assert_eq!(describe_condition("!entry_type:surnames", true), "Surnames entry type is not enabled");
    }

    #[test]
    fn condition_options_list_flags_then_entry_types() {
        let types = vec![PromptEntryType { name: "character".into(), enabled: true, has_gender: true }];
        let opts = condition_options(&["entry_type:surname".into()], &types);
        let values: Vec<&str> = opts.iter().map(|(_, v)| v.as_str()).collect();
        assert_eq!(&values[..8], &["description", "!description", "gender_types", "!gender_types", "gender_context", "!gender_context", "relations", "!relations"]);
        assert_eq!(&values[8..], &["entry_type:character", "!entry_type:character", "entry_type:surname", "!entry_type:surname"]);
    }

    /// The vectors list their entry types in PySide6's order, which the default-first rebuild of
    /// `entry_types_from_value` gives back from the sorted JSON object.
    fn settings_for(config: &Map<String, Value>) -> GlossaryPromptSettings {
        GlossaryPromptSettings::from_lookup(|k| config.get(k).cloned())
    }

    fn fill_limits(template: &str, config: &Map<String, Value>) -> String {
        let n = |k: &str, d: u64| config.get(k).and_then(Value::as_u64).unwrap_or(d).to_string();
        template
            .replace("{min_frequency}", &n("glossary_min_frequency", 2))
            .replace("{max_names}", &n("glossary_max_names", 50))
            .replace("{max_titles}", &n("glossary_max_titles", 30))
    }

    /// Every prompt PySide6's builders made in `glossary_prompt_vectors.json` (sync_prompt_profiles.py)
    /// is built the same by the Rust builders.
    #[test]
    fn builders_match_pyside6_for_every_settings_vector() {
        let data: Value = serde_json::from_str(include_str!("glossary_prompt_vectors.json")).unwrap();
        let settings = data["settings"].as_object().unwrap();
        let vectors = data["vectors"].as_array().unwrap();
        assert!(vectors.len() >= 30);
        for v in vectors {
            let label = v["settings"].as_str().unwrap();
            let bucket = v["bucket"].as_str().unwrap();
            let config = settings[label].as_object().unwrap();
            let s = settings_for(config);
            let template = v["template"].as_str().unwrap();
            let built = if bucket == "minimal" {
                crate::profiles::fill_glossary_request_placeholders(
                    &build_minimal_prompt(&fill_limits(template, config), &s),
                    "",
                )
            } else {
                build_balanced_prompt(template, &s)
            };
            assert_eq!(
                built,
                v["built"].as_str().unwrap(),
                "settings {label}, bucket {bucket}, prompt {}",
                v["prompt"]
            );
        }
    }

    #[test]
    fn entry_types_keep_pyside6_order_and_defaults() {
        let s = GlossaryPromptSettings::from_lookup(|_| None);
        let names: Vec<String> = s.effective_entry_types().into_iter().map(|t| t.name).collect();
        assert_eq!(names, ["character", "term", "surnames", "titles", "locations", "nicknames"]);
        let types = entry_types_from_value(Some(serde_json::json!({
            "skills": {"enabled": true, "has_gender": false},
            "term": {"enabled": true, "has_gender": false},
            "character": {"enabled": false, "has_gender": true}
        })));
        let names: Vec<&str> = types.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["character", "term", "skills"]);
        assert!(!types[0].enabled && types[0].has_gender);
        assert_eq!(entries_phrase(&types), "Term & Skills entries");
    }

    #[test]
    fn relations_field_name_is_the_column_and_never_a_built_in_one() {
        let mut s = GlossaryPromptSettings::from_lookup(|_| None);
        assert_eq!(s.relations_field(), "relations");
        s.relations_field_setting = " Bonds ".into();
        assert_eq!(s.relations_field(), "Bonds");
        assert!(s.is_relations_field("bonds"));
        s.relations_field_setting = "Description".into();
        assert_eq!(s.relations_field(), "relations");
        s.relations_field_setting = "bonds".into();
        s.custom_fields = vec!["description".into(), "power".into()];
        assert_eq!(extraction_custom_fields(&s), ["description", "power"]);
        s.relations_tracker = true;
        assert_eq!(extraction_custom_fields(&s), ["description", "power", "bonds"]);
        s.custom_fields.push("Bonds".into());
        assert_eq!(persisted_custom_fields(&s), ["description", "power"]);
    }

    #[test]
    fn surname_rule_follows_the_surnames_type_and_the_stored_text() {
        let rule = "- Remove generic entries.\n- {surname_tracking_instruction}\n- Reject useless entries.";
        let mut s = GlossaryPromptSettings::from_lookup(|_| None);
        let text = spec().texts["surname_tracking_instruction"].clone();
        assert_eq!(
            apply_surname_tracking_placeholder(rule, &s),
            format!("- Remove generic entries.\n- {text}\n- Reject useless entries.")
        );
        s.entry_types = entry_types_from_value(Some(serde_json::json!({
            "character": {"enabled": true, "has_gender": true},
            "surnames": {"enabled": false, "has_gender": false}
        })));
        assert_eq!(
            apply_surname_tracking_placeholder(rule, &s),
            "- Remove generic entries.\n- Reject useless entries."
        );
        s.placeholder_texts = serde_json::json!({
            "surname_tracking_instruction": "Mine.",
            "@conditions": {"surname_tracking_instruction": []}
        })
        .as_object()
        .unwrap()
        .clone();
        assert_eq!(
            apply_surname_tracking_placeholder(rule, &s),
            "- Remove generic entries.\n- Mine.\n- Reject useless entries."
        );
    }

    /// test_refinement_relations_linking.py: the line is removed with the tracker off, names the
    /// relations column with it on, and a stored text (or an empty one) is used.
    #[test]
    fn relations_linking_rule_follows_the_tracker_and_the_stored_text() {
        let rule = "- A.\n- {relations_linking_instruction}\n- B.";
        let mut s = GlossaryPromptSettings::from_lookup(|_| None);
        assert_eq!(apply_relations_linking_placeholder(rule, &s), "- A.\n- B.");
        s.relations_tracker = true;
        s.relations_field_setting = "links".into();
        let text = spec().texts["relations_linking_instruction"].replace("{field}", "links");
        assert!(text.contains("`links` column"));
        assert_eq!(apply_relations_linking_placeholder(rule, &s), format!("- A.\n- {text}\n- B."));
        assert_eq!(
            apply_relations_linking_placeholder("- A.\n- {{relations_linking_instruction}}\n- B.", &s),
            format!("- A.\n- {text}\n- B.")
        );
        s.relations_field_setting = String::new();
        s.placeholder_texts = serde_json::json!({"relations_linking_instruction": "Link in {field}."})
            .as_object()
            .unwrap()
            .clone();
        assert_eq!(relations_linking_instruction_text(&s), "Link in relations.");
        assert_eq!(apply_relations_linking_placeholder(rule, &s), "- A.\n- Link in relations.\n- B.");
        // the tracker condition is locked: stored conditions without it keep it
        s.placeholder_texts = serde_json::json!({
            "relations_linking_instruction": "",
            "@conditions": {"relations_linking_instruction": []}
        })
        .as_object()
        .unwrap()
        .clone();
        assert_eq!(s.placeholder_conditions("relations_linking_instruction"), ["relations"]);
        assert_eq!(apply_relations_linking_placeholder(rule, &s), "- A.\n- B.");
    }

    #[test]
    fn include_description_switches_the_minimal_description_placeholders() {
        let template = "Rules\n{description_example}\n{example}\nThe translated name{description_in_language} column.";
        let mut s = GlossaryPromptSettings::from_lookup(|_| None);
        let off = build_minimal_prompt(template, &s);
        assert!(off.contains(&spec().texts["example"]));
        assert!(!off.contains(&spec().texts["description_example"]));
        assert!(off.ends_with("The translated name column."));
        s.include_description = true;
        let on = build_minimal_prompt(template, &s);
        assert!(on.contains(&spec().texts["description_example"]));
        assert!(on.ends_with("The translated name and description column."));
    }
}
