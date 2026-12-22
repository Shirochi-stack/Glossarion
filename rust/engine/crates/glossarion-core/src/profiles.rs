use crate::config::{mask_secret, ConfigStore};
use crate::vision_models::{vision_refusal, VISION_POOL};
use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// PySide6's built-in prompt texts, word for word: the 20 translation prompt profiles (order, protected
/// names, default active profile), the glossary prompt defaults and how PySide6's builders fill their
/// placeholders, the multipass refinement defaults, the split marker instruction and the metadata batch
/// prompt. Generated from the Python sources by `rust/scripts/sync_prompt_profiles.py`; never edit by hand.
pub const BUILTIN_PROMPTS_JSON: &str = include_str!("builtin_prompt_profiles.json");

#[derive(Debug, Deserialize)]
struct BuiltinTranslationProfiles {
    order: Vec<String>,
    active: String,
    protected: Vec<String>,
    profiles: BTreeMap<String, String>,
}

/// How PySide6's glossary prompt builder fills one placeholder with default settings.
#[derive(Debug, Clone, Deserialize)]
pub struct GlossaryPlaceholder {
    pub name: String,
    /// False: the builder removes it (its line, or just itself when `inline`).
    pub active: bool,
    /// Filled from each request's own text (`{marker}`).
    pub per_request: bool,
    pub inline: bool,
    pub text: String,
}

#[derive(Debug, Deserialize)]
struct BuiltinGlossaryBucket {
    profiles: BTreeMap<String, String>,
    placeholders: Vec<GlossaryPlaceholder>,
    default_built: String,
}

#[derive(Debug, Deserialize)]
struct BuiltinGlossary {
    default_profile: String,
    builtin_profiles: Vec<String>,
    buckets: BTreeMap<String, BuiltinGlossaryBucket>,
}

#[derive(Debug, Deserialize)]
struct BuiltinPrompts {
    translation: BuiltinTranslationProfiles,
    glossary: BuiltinGlossary,
    refinement: BTreeMap<String, String>,
    split_marker_instruction: String,
    metadata_batch_prompt: String,
    metadata_batch_request: MetadataBatchRequest,
}

#[derive(Debug, Deserialize)]
struct MetadataBatchRequest {
    array_note: String,
    user_header: String,
}

fn builtins() -> &'static BuiltinPrompts {
    static BUILTINS: OnceLock<BuiltinPrompts> = OnceLock::new();
    BUILTINS.get_or_init(|| {
        serde_json::from_str(BUILTIN_PROMPTS_JSON).expect("builtin_prompt_profiles.json is valid")
    })
}

/// The built-in translation prompt profile names, in PySide6's order (Universal first).
pub fn builtin_profile_names() -> &'static [String] {
    &builtins().translation.order
}

/// PySide6's protected profile names (reset instead of delete there).
pub fn pyside_protected_profile_names() -> &'static [String] {
    &builtins().translation.protected
}

pub fn builtin_profile_text(name: &str) -> Option<&'static str> {
    builtins().translation.profiles.get(name).map(String::as_str)
}

pub fn is_builtin_profile(name: &str) -> bool {
    builtins().translation.profiles.contains_key(name)
}

/// The profile a fresh config starts on: Universal.
pub fn default_profile_name() -> &'static str {
    &builtins().translation.active
}

/// The Universal profile's text: the translation system prompt when nothing else is set.
pub fn universal_prompt() -> &'static str {
    builtin_profile_text(default_profile_name()).unwrap_or_default()
}

/// `prompt_defaults.SPLIT_MARKER_INSTRUCTION`.
pub fn split_marker_instruction() -> &'static str {
    &builtins().split_marker_instruction
}

/// PySide6's default `metadata_batch_prompt`.
pub fn default_metadata_batch_prompt() -> &'static str {
    &builtins().metadata_batch_prompt
}

/// The metadata batch request as MetadataTranslator._translate_fields_together builds it:
/// `(system_prompt, user_message)`. The system prompt is the saved `metadata_batch_prompt` (else PySide6's
/// default) with `{target_lang}` filled, plus PySide6's array note when a field is a list; the user message
/// is "Fields to translate:" and the fields as indented JSON.
pub fn metadata_batch_request(
    cfg: &ConfigStore,
    target_lang: &str,
    fields: &Map<String, Value>,
) -> (String, String) {
    let request = &builtins().metadata_batch_request;
    let mut template = cfg
        .get_str("metadata_batch_prompt")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default_metadata_batch_prompt().to_string());
    if fields.values().any(Value::is_array) {
        template.push_str(&request.array_note);
    }
    let system = template.replace("{target_lang}", target_lang);
    let body = serde_json::to_string_pretty(&Value::Object(fields.clone())).unwrap_or_default();
    (system, format!("{}{body}", request.user_header))
}

const SPLIT_MARKER_PLACEHOLDER: &str = "{split_marker_instruction}";

/// Port of `prompt_defaults.apply_split_marker_instruction`: a non-empty `instruction` replaces each
/// placeholder; an empty one removes it (a line holding only the placeholder is dropped with its line
/// break, an inline one is removed and the words around it keep one space).
pub fn apply_split_marker_instruction(prompt: &str, instruction: &str) -> String {
    if prompt.is_empty() || !prompt.contains(SPLIT_MARKER_PLACEHOLDER) {
        return prompt.to_string();
    }
    if !instruction.is_empty() {
        return prompt.replace(SPLIT_MARKER_PLACEHOLDER, instruction);
    }
    let lines: Vec<&str> = prompt.split_inclusive('\n').collect();
    let mut kept = String::with_capacity(prompt.len());
    for line in &lines {
        if line.trim() == SPLIT_MARKER_PLACEHOLDER {
            continue;
        }
        kept.push_str(&remove_inline_split_marker(line));
    }
    if let Some(last) = lines.last() {
        if last.trim() == SPLIT_MARKER_PLACEHOLDER && !prompt.ends_with('\n') && !prompt.ends_with('\r') {
            // the placeholder was the last line: drop the break that led to it
            kept = kept.trim_end_matches(['\r', '\n']).to_string();
        }
    }
    kept
}

fn remove_inline_split_marker(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut pos = 0usize;
    while let Some(rel) = line[pos..].find(SPLIT_MARKER_PLACEHOLDER) {
        let found = pos + rel;
        let mut start = found;
        while start > pos && matches!(bytes[start - 1], b' ' | b'\t') {
            start -= 1;
        }
        let mut end = found + SPLIT_MARKER_PLACEHOLDER.len();
        while end < bytes.len() && matches!(bytes[end], b' ' | b'\t') {
            end += 1;
        }
        out.push_str(&line[pos..start]);
        if !line[..start].trim().is_empty() && !line[end..].trim().is_empty() {
            out.push(' ');
        }
        pos = end;
    }
    out.push_str(&line[pos..]);
    out
}

/// The translation system prompt as PySide6 sends it for one (unmerged) request: the prompt text trimmed,
/// `{split_marker_instruction}` removed (TransateKRtoEN adds the instruction only to requests that merge
/// more than one chapter; this engine sends one chapter per request) and `{target_lang}` filled with the
/// target language (build_system_prompt).
pub fn fill_translation_system_prompt(template: &str, target_lang: &str) -> String {
    let lang = if target_lang.trim().is_empty() {
        "English"
    } else {
        target_lang.trim()
    };
    apply_split_marker_instruction(template.trim(), "").replace("{target_lang}", lang)
}

/// The active translation system prompt text, unfilled: the saved prompt of the active profile, else the
/// active profile's text, else Universal.
pub fn active_system_prompt(cfg: &ConfigStore) -> String {
    list_profiles(cfg)
        .map(|v| v.prompt)
        .unwrap_or_else(|_| universal_prompt().to_string())
}

/// PySide6's multipass refinement system prompt default for a mode (refinement_prompts.py).
pub fn default_refinement_prompt(mode: &str) -> &'static str {
    builtins()
        .refinement
        .get(refinement_prompt_key_for_mode(mode))
        .map(String::as_str)
        .unwrap_or_default()
}

pub fn refinement_prompt_key_for_mode(mode: &str) -> &'static str {
    match mode {
        "full" => "refinement_system_prompt",
        "full_with_raw" => "refinement_full_with_raw_system_prompt",
        "failed" => "refinement_failed_system_prompt",
        "partial" => "refinement_partial_system_prompt",
        "partial.b" => "refinement_partial_b_system_prompt",
        "partial.b2" => "refinement_partial_b2_system_prompt",
        _ => "refinement_system_prompt",
    }
}

/// `_replace_qa_issues_placeholder`.
pub fn replace_qa_issues_placeholder(prompt: &str, qa_issues: &str) -> String {
    const PLACEHOLDERS: [&str; 3] = ["{QA_Issues}", "{QA_ISSUES}", "{qa_issues}"];
    if !PLACEHOLDERS.iter().any(|p| prompt.contains(p)) {
        return prompt.to_string();
    }
    if !qa_issues.is_empty() {
        let text = format!("QA issue(s) to address: {qa_issues}");
        let mut out = prompt.to_string();
        for p in PLACEHOLDERS {
            out = out.replace(p, &text);
        }
        return out;
    }
    let mut lines: Vec<&str> = Vec::new();
    for line in prompt.lines() {
        if PLACEHOLDERS.iter().any(|p| line.contains(p)) {
            if let Some(prev) = lines.last() {
                let prev = prev.trim().to_ascii_lowercase();
                if prev.contains("qa issue") && prev.ends_with(':') {
                    lines.pop();
                }
            }
            continue;
        }
        lines.push(line);
    }
    lines.join("\n").trim().to_string()
}

/// The refinement system prompt of a mode as `_format_refinement_prompt` sends it: the saved prompt (else
/// PySide6's default) with `{target_lang}` and the QA issue placeholders filled.
pub fn resolve_refinement_prompt(
    cfg: &ConfigStore,
    mode: &str,
    target_lang: &str,
    qa_issues: &str,
) -> String {
    let primary_key = refinement_prompt_key_for_mode(mode);
    let raw = cfg
        .get_str(primary_key)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default_refinement_prompt(mode).to_string());
    let lang = if target_lang.trim().is_empty() {
        "English"
    } else {
        target_lang.trim()
    };
    replace_qa_issues_placeholder(&raw.replace("{target_lang}", lang), qa_issues)
}

/// The saved translation profiles (`prompt_profiles`, then the engine's `system_prompt_profiles`).
fn saved_translation_profiles(all: &Map<String, Value>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for key in ["prompt_profiles", "system_prompt_profiles"] {
        if let Some(Value::Object(obj)) = all.get(key) {
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    map.insert(k.clone(), s.to_string());
                }
            }
        }
    }
    map
}

fn saved_translation_profiles_object(all: &Map<String, Value>) -> Map<String, Value> {
    saved_translation_profiles(all)
        .into_iter()
        .map(|(k, v)| (k, Value::String(v)))
        .collect()
}

/// PySide6's reconciliation: the built-ins in their order (a saved profile of the same name overrides the
/// built-in text; a missing one comes back with its built-in text), then the user's profiles.
fn reconciled_translation_profiles(all: &Map<String, Value>) -> Vec<ProfileItem> {
    let mut saved = saved_translation_profiles(all);
    let b = &builtins().translation;
    let mut items = Vec::with_capacity(b.order.len() + saved.len());
    for name in &b.order {
        let builtin = b.profiles.get(name).cloned().unwrap_or_default();
        let content = saved.remove(name).unwrap_or_else(|| builtin.clone());
        items.push(ProfileItem {
            name: name.clone(),
            modified: content != builtin,
            content,
            protected: true,
            builtin: true,
        });
    }
    for (name, content) in saved {
        items.push(ProfileItem {
            name,
            content,
            protected: false,
            builtin: false,
            modified: false,
        });
    }
    items
}

pub fn list_profiles(cfg: &ConfigStore) -> Result<ProfilesView> {
    let all = cfg.get_all()?;
    let items = reconciled_translation_profiles(&all);
    let stored_active = all
        .get("active_profile")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let active_valid = stored_active.filter(|s| items.iter().any(|i| i.name == *s));
    let active = active_valid
        .unwrap_or(default_profile_name())
        .to_string();
    let active_content = items
        .iter()
        .find(|i| i.name == active)
        .map(|i| i.content.clone())
        .unwrap_or_default();
    let stored_prompt = all
        .get("system_prompt")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty());
    let prompt = match (stored_active, active_valid, stored_prompt) {
        // The saved profile name no longer exists: its saved prompt went with it.
        (Some(_), None, _) => active_content,
        (_, _, Some(p)) => p.to_string(),
        _ => active_content,
    };

    Ok(ProfilesView {
        profiles: items.iter().map(|i| i.name.clone()).collect(),
        items,
        active,
        prompt,
    })
}

pub fn save_profile(
    cfg: &ConfigStore,
    name: &str,
    content: &str,
    source_name: Option<&str>,
) -> Result<ProfilesView> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Profile name cannot be empty");
    }
    let all = cfg.get_all()?;
    let mut obj = saved_translation_profiles_object(&all);
    if let Some(old) = source_name {
        // Built-in profiles keep their names: saving one under a new name creates a custom copy.
        if old != trimmed && !is_builtin_profile(old) {
            obj.remove(old);
        }
    }
    obj.insert(trimmed.to_string(), Value::String(content.to_string()));
    let mut updates = Map::new();
    updates.insert("system_prompt_profiles".into(), Value::Object(obj.clone()));
    updates.insert("prompt_profiles".into(), Value::Object(obj));
    updates.insert("active_profile".into(), Value::String(trimmed.to_string()));
    updates.insert("system_prompt".into(), Value::String(content.to_string()));
    cfg.patch(&updates)?;
    list_profiles(cfg)
}

/// Delete a user profile, or reset a built-in one to its built-in text (PySide6's protected profiles).
pub fn delete_profile(cfg: &ConfigStore, name: &str) -> Result<ProfilesView> {
    let all = cfg.get_all()?;
    let mut obj = saved_translation_profiles_object(&all);
    let builtin = builtin_profile_text(name);
    if obj.remove(name).is_none() && builtin.is_none() {
        anyhow::bail!("Profile '{name}' not found");
    }
    let mut updates = Map::new();
    updates.insert("system_prompt_profiles".into(), Value::Object(obj.clone()));
    updates.insert("prompt_profiles".into(), Value::Object(obj.clone()));
    if all.get("active_profile").and_then(|v| v.as_str()) == Some(name) {
        let (active, text) = match builtin {
            Some(text) => (name.to_string(), text.to_string()),
            None => {
                // The deleted profile was active: the first profile (Universal) becomes active.
                let first = default_profile_name().to_string();
                let text = obj
                    .get(&first)
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| universal_prompt().to_string());
                (first, text)
            }
        };
        updates.insert("active_profile".into(), Value::String(active));
        updates.insert("system_prompt".into(), Value::String(text));
    }
    cfg.patch(&updates)?;
    list_profiles(cfg)
}

pub fn switch_profile(cfg: &ConfigStore, name: &str) -> Result<(String, String)> {
    let view = list_profiles(cfg)?;
    let item = view
        .items
        .iter()
        .find(|p| p.name == name)
        .ok_or_else(|| anyhow::anyhow!("Profile '{name}' not found"))?;
    let mut updates = Map::new();
    updates.insert("active_profile".into(), Value::String(item.name.clone()));
    updates.insert("system_prompt".into(), Value::String(item.content.clone()));
    cfg.patch(&updates)?;
    Ok((item.name.clone(), item.content.clone()))
}

// ---------------------------------------------------------------------------------------------
// Glossary prompt profiles
// ---------------------------------------------------------------------------------------------

fn glossary_bucket(bucket: &str) -> &'static BuiltinGlossaryBucket {
    let g = &builtins().glossary;
    let key = if bucket == "minimal" { "minimal" } else { "balanced_full" };
    g.buckets
        .get(key)
        .expect("builtin_prompt_profiles.json has both glossary buckets")
}

/// The name of the glossary bucket's own default profile ("Default").
pub fn glossary_default_profile_name() -> &'static str {
    &builtins().glossary.default_profile
}

/// Default, and the other built-in glossary profiles (On-device): reset instead of delete.
pub fn is_builtin_glossary_profile(name: &str) -> bool {
    let g = &builtins().glossary;
    name == g.default_profile || g.builtin_profiles.iter().any(|n| n == name)
}

/// PySide6's default glossary prompt of a bucket: Balanced/Full `DEFAULT_GLOSSARY_PROMPT`, Minimal
/// `DEFAULT_AUTO_GLOSSARY_PROMPT`.
pub fn default_glossary_prompt(bucket: &str) -> &'static str {
    glossary_bucket(bucket)
        .profiles
        .get(glossary_default_profile_name())
        .map(String::as_str)
        .unwrap_or_default()
}

/// How PySide6's builder fills each placeholder of the bucket's prompts with default settings.
pub fn glossary_placeholders(bucket: &str) -> &'static [GlossaryPlaceholder] {
    &glossary_bucket(bucket).placeholders
}

/// PySide6's default prompt of the bucket as its builder sends it with default settings (`{language}` kept).
pub fn default_glossary_prompt_built(bucket: &str) -> &'static str {
    &glossary_bucket(bucket).default_built
}

/// A glossary extraction system prompt built as PySide6's builders build it (build_prompt /
/// build_minimal_system_prompt) with PySide6's default settings (no custom fields, the default entry
/// types, every toggle off) and `language`. The engine builds its prompts from the user's settings
/// with [`crate::glossary_prompt`]. Per-request placeholders (`{marker}`) are left for
/// `fill_glossary_request_placeholders`.
pub fn fill_glossary_prompt(template: &str, bucket: &str, language: &str) -> String {
    let mut settings = crate::glossary_prompt::GlossaryPromptSettings::from_lookup(|_| None);
    if !language.trim().is_empty() {
        settings.language = language.trim().to_string();
    }
    let mut template = template.to_string();
    if bucket == "minimal" {
        // {min_frequency}, {max_names}, {max_titles}: PySide6's default limits
        for e in glossary_placeholders(bucket) {
            if matches!(e.name.as_str(), "min_frequency" | "max_names" | "max_titles") {
                template = template.replace(&format!("{{{}}}", e.name), &e.text);
            }
        }
    }
    crate::glossary_prompt::build_extraction_prompt(&template, bucket, &settings)
}

/// The per-request glossary placeholders: `{marker}` is the number of "=== CONTEXT N END ===" windows in
/// the request text (build_minimal_system_prompt).
pub fn fill_glossary_request_placeholders(prompt: &str, request_text: &str) -> String {
    if !prompt.contains("{marker}") {
        return prompt.to_string();
    }
    static MARKER: OnceLock<regex::Regex> = OnceLock::new();
    let re = MARKER.get_or_init(|| {
        regex::Regex::new(r"===\s*CONTEXT\s+\d+\s+END\s*===").expect("context marker pattern")
    });
    prompt.replace("{marker}", &re.find_iter(request_text).count().to_string())
}

/// The bucket's profiles in order: the built-ins (Default, On-device; a saved text overrides the built-in
/// one), then the user's profiles.
fn glossary_bucket_items(all: &Map<String, Value>, bucket: &str) -> Vec<ProfileItem> {
    let mut saved: BTreeMap<String, String> = BTreeMap::new();
    if let Some(Value::Object(root)) = all.get("glossary_prompt_profiles") {
        if let Some(Value::Object(b_obj)) = root.get(bucket) {
            for (k, v) in b_obj {
                if let Some(s) = v.as_str() {
                    saved.insert(k.clone(), s.to_string());
                }
            }
        }
    }
    let g = &builtins().glossary;
    // PySide6 keeps the Default profile's edited text in `glossary_prompt_profile_defaults[bucket]`.
    if !saved.contains_key(&g.default_profile) {
        if let Some(text) = all
            .get("glossary_prompt_profile_defaults")
            .and_then(|v| v.get(bucket))
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            saved.insert(g.default_profile.clone(), text.to_string());
        }
    }
    let builtin_names = std::iter::once(&g.default_profile).chain(g.builtin_profiles.iter());
    let bucket_profiles = &glossary_bucket(bucket).profiles;
    let mut items = Vec::new();
    for name in builtin_names {
        let builtin = bucket_profiles.get(name).cloned().unwrap_or_default();
        let content = saved.remove(name).unwrap_or_else(|| builtin.clone());
        items.push(ProfileItem {
            name: name.clone(),
            modified: content != builtin,
            content,
            protected: true,
            builtin: true,
        });
    }
    for (name, content) in saved {
        items.push(ProfileItem {
            name,
            content,
            protected: false,
            builtin: false,
            modified: false,
        });
    }
    items
}

pub fn list_glossary_profiles(cfg: &ConfigStore) -> Result<GlossaryProfilesView> {
    let all = cfg.get_all()?;
    let active_bucket = all
        .get("glossary_profile_bucket")
        .and_then(|v| v.as_str())
        .filter(|s| *s == "minimal" || *s == "balanced_full")
        .unwrap_or("balanced_full")
        .to_string();

    let to_bucket = |bucket: &str, active_key: &str| {
        let items = glossary_bucket_items(&all, bucket);
        // PySide6 keeps the active profile of each bucket in `active_glossary_prompt_profiles`.
        let pyside_active = all
            .get("active_glossary_prompt_profiles")
            .and_then(|v| v.get(bucket))
            .and_then(|v| v.as_str());
        let active = all
            .get(active_key)
            .and_then(|v| v.as_str())
            .or(pyside_active)
            .filter(|s| items.iter().any(|i| i.name == *s))
            .unwrap_or(glossary_default_profile_name())
            .to_string();
        GlossaryBucket {
            active,
            profiles: items.iter().map(|i| i.name.clone()).collect(),
            items,
        }
    };

    let bal_bucket = to_bucket("balanced_full", "glossary_profile_balanced");
    let min_bucket = to_bucket("minimal", "glossary_profile_minimal");

    let mut buckets = BTreeMap::new();
    buckets.insert("balanced_full".into(), bal_bucket.clone());
    buckets.insert("minimal".into(), min_bucket.clone());

    let cur = if active_bucket == "minimal" {
        &min_bucket
    } else {
        &bal_bucket
    };
    let prompt = cur
        .items
        .iter()
        .find(|i| i.name == cur.active)
        .map(|i| i.content.clone())
        .unwrap_or_default();

    Ok(GlossaryProfilesView {
        active_bucket,
        active: cur.active.clone(),
        profiles: cur.profiles.clone(),
        items: cur.items.clone(),
        prompt,
        buckets,
    })
}

/// `active_glossary_prompt_profiles` with `bucket`'s active profile set to `name` (PySide6 does not
/// keep the Default profile there).
fn pyside_active_profiles(all: &Map<String, Value>, bucket: &str, name: &str) -> Value {
    let mut map = match all.get("active_glossary_prompt_profiles") {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    };
    if name == glossary_default_profile_name() {
        map.remove(bucket);
    } else {
        map.insert(bucket.to_string(), Value::String(name.to_string()));
    }
    Value::Object(map)
}

fn glossary_bucket_keys(bucket: &str) -> (&'static str, &'static str) {
    if bucket == "minimal" {
        ("glossary_profile_minimal", "unified_auto_glosary_prompt3")
    } else {
        ("glossary_profile_balanced", "manual_glossary_prompt3")
    }
}

pub fn save_glossary_profile(
    cfg: &ConfigStore,
    name: &str,
    content: &str,
    bucket: Option<&str>,
    source_name: Option<&str>,
) -> Result<GlossaryProfilesView> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        anyhow::bail!("Glossary profile name cannot be empty");
    }
    let all = cfg.get_all()?;
    let cur = list_glossary_profiles(cfg)?;
    let target_bucket = bucket
        .filter(|b| *b == "minimal" || *b == "balanced_full")
        .unwrap_or(&cur.active_bucket);

    let mut root = match all.get("glossary_prompt_profiles") {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    };
    let mut b_obj = match root.get(target_bucket) {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    };
    if let Some(old) = source_name {
        if old != trimmed && !is_builtin_glossary_profile(old) {
            b_obj.remove(old);
        }
    }
    b_obj.insert(trimmed.to_string(), Value::String(content.to_string()));
    root.insert(target_bucket.to_string(), Value::Object(b_obj));

    let mut updates = Map::new();
    updates.insert("glossary_prompt_profiles".into(), Value::Object(root));
    updates.insert(
        "glossary_profile_bucket".into(),
        Value::String(target_bucket.to_string()),
    );
    if trimmed == glossary_default_profile_name() {
        // where PySide6 reads the Default profile's text
        let mut defaults = match all.get("glossary_prompt_profile_defaults") {
            Some(Value::Object(m)) => m.clone(),
            _ => Map::new(),
        };
        defaults.insert(target_bucket.to_string(), Value::String(content.to_string()));
        updates.insert("glossary_prompt_profile_defaults".into(), Value::Object(defaults));
    }
    let (active_key, prompt_key) = glossary_bucket_keys(target_bucket);
    updates.insert(active_key.into(), Value::String(trimmed.to_string()));
    updates.insert(
        "active_glossary_prompt_profiles".into(),
        pyside_active_profiles(&all, target_bucket, trimmed),
    );
    updates.insert(prompt_key.into(), Value::String(content.to_string()));
    cfg.patch(&updates)?;
    list_glossary_profiles(cfg)
}

/// Delete a user glossary profile, or reset a built-in one (Default, On-device) to PySide6's text.
pub fn delete_glossary_profile(
    cfg: &ConfigStore,
    name: &str,
    bucket: Option<&str>,
) -> Result<GlossaryProfilesView> {
    let all = cfg.get_all()?;
    let cur = list_glossary_profiles(cfg)?;
    let target_bucket = bucket
        .filter(|b| *b == "minimal" || *b == "balanced_full")
        .unwrap_or(&cur.active_bucket);

    let mut root = match all.get("glossary_prompt_profiles") {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    };
    let mut b_obj = match root.get(target_bucket) {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    };
    b_obj.remove(name);
    root.insert(target_bucket.to_string(), Value::Object(b_obj));

    let mut updates = Map::new();
    updates.insert("glossary_prompt_profiles".into(), Value::Object(root));
    if name == glossary_default_profile_name() {
        if let Some(Value::Object(m)) = all.get("glossary_prompt_profile_defaults") {
            let mut defaults = m.clone();
            defaults.remove(target_bucket);
            updates.insert("glossary_prompt_profile_defaults".into(), Value::Object(defaults));
        }
    }
    let (active_key, prompt_key) = glossary_bucket_keys(target_bucket);
    let active = all
        .get(active_key)
        .and_then(|v| v.as_str())
        .unwrap_or(glossary_default_profile_name());
    if active == name {
        let new_active = if is_builtin_glossary_profile(name) {
            name
        } else {
            glossary_default_profile_name()
        };
        let text = glossary_bucket(target_bucket)
            .profiles
            .get(new_active)
            .cloned()
            .unwrap_or_default();
        updates.insert(active_key.into(), Value::String(new_active.to_string()));
        updates.insert(
            "active_glossary_prompt_profiles".into(),
            pyside_active_profiles(&all, target_bucket, new_active),
        );
        updates.insert(prompt_key.into(), Value::String(text));
    }
    cfg.patch(&updates)?;
    list_glossary_profiles(cfg)
}

pub fn switch_glossary_profile(
    cfg: &ConfigStore,
    name: &str,
    bucket: Option<&str>,
) -> Result<GlossaryProfilesView> {
    let cur = list_glossary_profiles(cfg)?;
    let target_bucket = bucket
        .filter(|b| *b == "minimal" || *b == "balanced_full")
        .unwrap_or(&cur.active_bucket);
    let mut updates = Map::new();
    updates.insert(
        "glossary_profile_bucket".into(),
        Value::String(target_bucket.to_string()),
    );
    let (active_key, prompt_key) = glossary_bucket_keys(target_bucket);
    updates.insert(active_key.into(), Value::String(name.to_string()));
    updates.insert(
        "active_glossary_prompt_profiles".into(),
        pyside_active_profiles(&cfg.get_all()?, target_bucket, name),
    );
    if let Some(b) = cur.buckets.get(target_bucket) {
        if let Some(item) = b.items.iter().find(|i| i.name == name) {
            updates.insert(prompt_key.into(), Value::String(item.content.clone()));
        }
    }
    cfg.patch(&updates)?;
    list_glossary_profiles(cfg)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileItem {
    pub name: String,
    pub content: String,
    /// Cannot be deleted: "Delete" resets it to its built-in text.
    pub protected: bool,
    /// One of PySide6's built-in profiles.
    #[serde(default)]
    pub builtin: bool,
    /// A built-in profile whose saved text differs from the built-in text.
    #[serde(default)]
    pub modified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfilesView {
    pub profiles: Vec<String>,
    pub items: Vec<ProfileItem>,
    pub active: String,
    pub prompt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlossaryBucket {
    pub active: String,
    pub profiles: Vec<String>,
    #[serde(default)]
    pub items: Vec<ProfileItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlossaryProfilesView {
    pub active_bucket: String,
    pub active: String,
    pub profiles: Vec<String>,
    #[serde(default)]
    pub items: Vec<ProfileItem>,
    #[serde(default)]
    pub prompt: String,
    pub buckets: BTreeMap<String, GlossaryBucket>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolKeyEntry {
    pub index: usize,
    #[serde(default)]
    pub uid: String,
    pub name: String,
    pub provider: String,
    pub model: String,
    pub api_key_masked: String,
    pub has_key: bool,
    pub enabled: bool,
    pub custom_endpoint: String,
    pub use_individual_endpoint: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub reasoning_effort: String,
    #[serde(default)]
    pub thinking_budget: Option<u32>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default = "default_cooldown_secs")]
    pub cooldown_secs: u64,
    #[serde(default)]
    pub api_call_delay_ms: u64,
    #[serde(default)]
    pub api_call_delay_max_ms: u64,
    #[serde(default)]
    pub disabled_contexts: Vec<String>,
    #[serde(default)]
    pub request_parameters: Option<Map<String, Value>>,
    /// disable_schedule / queue_schedule (see glossarion-providers schedule)
    #[serde(default)]
    pub disable_schedule: Option<Value>,
    #[serde(default)]
    pub queue_schedule: Option<Value>,
    #[serde(default)]
    pub times_used: u64,
    #[serde(default)]
    pub last_test_ok: Option<bool>,
    #[serde(default)]
    pub last_test_message: String,
    #[serde(default)]
    pub last_test_at: Option<i64>,
}

fn default_cooldown_secs() -> u64 {
    60
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyPoolInfo {
    pub id: String,
    pub title: String,
    pub description: String,
    pub config_key: String,
    pub toggle_key: String,
    pub enabled: bool,
    pub entries: Vec<PoolKeyEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyPoolsView {
    pub main_api_key_masked: String,
    pub has_main_api_key: bool,
    pub force_key_rotation: bool,
    pub rotation_frequency: i64,
    pub pools: Vec<KeyPoolInfo>,
}

/// The key pools: the primary one and 12 dedicated ones, matching Legacy Glossarion's context-routed architecture.
pub const POOL_DEFS: &[(&str, &str, &str, &str, &str)] = &[
    (
        "multi",
        "Primary Translation Pool",
        "Round-robin or sticky API keys (with optional per-key provider, model, endpoint, temperature & reasoning overrides) for translation.",
        "multi_api_keys",
        "use_multi_api_keys",
    ),
    (
        "fallback",
        "Fallback Key Pool",
        "Backup keys used automatically when primary keys hit rate limits, safety filters, or AI refusals (supports cross-provider failover).",
        "fallback_keys",
        "use_fallback_keys",
    ),
    (
        "glossary",
        "Glossary Extraction Pool",
        "Dedicated keys for glossary term extraction jobs (balanced, full, minimal).",
        "glossary_keys",
        "use_glossary_keys",
    ),
    (
        "glossary_refinement",
        "Glossary Refinement Pool",
        "Dedicated keys for LLM glossary cleanup, deduplication, and surname resolution passes.",
        "glossary_refinement_keys",
        "use_glossary_refinement_keys",
    ),
    (
        "refinement",
        "Multipass Refinement Pool",
        "Dedicated keys for multipass chapter refinement phases (full, full_with_raw, failed, partial, partial.b, partial.b2).",
        "refinement_keys",
        "use_refinement_keys",
    ),
    (
        "qa_scan",
        "QA Scan Pool",
        "Dedicated keys for AI-assisted QA scans, truncation detection, and quick-fix checks.",
        "qa_scan_keys",
        "use_qa_scan_keys",
    ),
    (
        "ai_truncation_detection",
        "AI Truncation Detection Pool",
        "Dedicated keys for the QA Scanner's AI truncation detection and AI image review (falls back to the QA Scan pool, then the primary pool).",
        "ai_truncation_detection_keys",
        "use_ai_truncation_detection_keys",
    ),
    (
        "metadata",
        "Metadata & Title Pool",
        "Dedicated keys for book title, synopsis, and tag translation.",
        "metadata_keys",
        "use_metadata_keys",
    ),
    (
        "rolling_summary",
        "Rolling Summary Pool",
        "Dedicated keys for rolling story continuity summary updates.",
        "rolling_summary_keys",
        "use_rolling_summary_keys",
    ),
    (
        "truncation_retry",
        "Truncation Retry Pool",
        "Dedicated high-output-limit keys used automatically when a response is truncated (finish_reason=length).",
        "truncation_retry_keys",
        "use_truncation_retry_keys",
    ),
    (
        "inpainter",
        "Image Gen / Edit Pool",
        "Dedicated keys for image generation / image edit requests (manga cleaning through an image-edit model, image output mode).",
        "inpainter_keys",
        "use_inpainter_keys",
    ),
    (
        "tts",
        "Audio / TTS Pool",
        "Keys for read-aloud and the Audio output mode: Inworld, an OpenAI-compatible or local /audio/speech server, Gemini, Google Cloud (a google-tts model with the Google Cloud credentials file), a koboldpull/ KoboldCpp voice model, or the local Halgakos voice.",
        "tts_keys",
        "use_tts_keys",
    ),
    (
        "transcription",
        "Transcription Pool",
        "Speech to subtitles: a koboldpull/ Whisper model on this computer (no API key), Groq or OpenAI Whisper, Mistral Voxtral, a Gemini model, or your own /audio/transcriptions server.",
        "transcription_keys",
        "use_transcription_keys",
    ),
    (
        "vision_ocr",
        "Vision OCR Pool",
        "Read picture subtitles (PGS, VobSub, DVB) of a video with a vision model, when Read with under Settings > Subtitles says so. Vision models only, for example gemini-2.5-flash, gpt-4o or ollamapull/qwen2.5vl (free, on this computer, no key).",
        "vision_ocr_keys",
        "use_vision_ocr_keys",
    ),
];

/// The Vision OCR pool takes no entry whose model can't read pictures.
fn model_allowed(pool_id: &str, entry: &Map<String, Value>) -> Result<()> {
    let model = entry.get("model").and_then(Value::as_str).unwrap_or("");
    match vision_refusal(model) {
        refusal if pool_id == VISION_POOL && !refusal.is_empty() => anyhow::bail!(refusal),
        _ => Ok(()),
    }
}

fn read_pool_array(all: &Map<String, Value>, cfg_key: &str) -> Vec<Value> {
    if let Some(arr) = all.get(cfg_key).and_then(|v| v.as_array()) {
        if !arr.is_empty() {
            return arr.clone();
        }
    }
    // Legacy compatibility: fallback_keys <-> fallback_api_keys
    if cfg_key == "fallback_keys" {
        if let Some(arr) = all.get("fallback_api_keys").and_then(|v| v.as_array()) {
            return arr.clone();
        }
    }
    Vec::new()
}

pub fn list_key_pools(cfg: &ConfigStore) -> Result<KeyPoolsView> {
    let all = cfg.get_all()?;
    let main_key = all.get("api_key").and_then(|v| v.as_str()).unwrap_or("");
    let force_key_rotation = all
        .get("force_key_rotation")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let rotation_frequency = all
        .get("rotation_frequency")
        .and_then(|v| v.as_i64())
        .unwrap_or(1)
        .max(1);

    let mut pools = Vec::new();
    for &(id, title, desc, cfg_key, toggle_key) in POOL_DEFS {
        let enabled = all
            .get(toggle_key)
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let raw_entries = read_pool_array(&all, cfg_key);
        let entries = raw_entries
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let api_key = item.get("api_key").and_then(|v| v.as_str()).unwrap_or("");
                let disabled_contexts: Vec<String> = item
                    .get("disabled_contexts")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let uid = item
                    .get("uid")
                    .or_else(|| item.get("id"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(String::from)
                    .unwrap_or_else(|| {
                        let name_s = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let prov_s = item.get("provider").and_then(|v| v.as_str()).unwrap_or("");
                        let tail = if api_key.len() >= 4 {
                            &api_key[api_key.len() - 4..]
                        } else {
                            api_key
                        };
                        format!("{id}:{prov_s}:{name_s}:{tail}:{idx}")
                    });
                PoolKeyEntry {
                    index: idx,
                    uid,
                    name: item
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    provider: item
                        .get("provider")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    model: item
                        .get("model")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    api_key_masked: if api_key.is_empty() {
                        String::new()
                    } else {
                        mask_secret(api_key)
                    },
                    has_key: !api_key.is_empty(),
                    enabled: item
                        .get("enabled")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                    custom_endpoint: item
                        .get("custom_endpoint")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    use_individual_endpoint: item
                        .get("use_individual_endpoint")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    temperature: item
                        .get("temperature")
                        .or_else(|| item.get("individual_key_temperature"))
                        .and_then(|v| v.as_f64())
                        .map(|f| f as f32),
                    reasoning_effort: item
                        .get("reasoning_effort")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    thinking_budget: item
                        .get("thinking_budget")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as u32),
                    max_output_tokens: item
                        .get("max_output_tokens")
                        .or_else(|| item.get("individual_output_token_limit"))
                        .and_then(|v| v.as_u64())
                        .map(|n| n as u32),
                    cooldown_secs: item
                        .get("cooldown_secs")
                        .or_else(|| item.get("cooldown"))
                        .and_then(|v| v.as_u64())
                        .unwrap_or(60),
                    api_call_delay_ms: item
                        .get("api_call_delay_ms")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0),
                    api_call_delay_max_ms: item
                        .get("api_call_delay_max_ms")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0),
                    disabled_contexts,
                    request_parameters: item
                        .get("request_parameters")
                        .and_then(|v| v.as_object())
                        .cloned(),
                    disable_schedule: item.get("disable_schedule").filter(|v| v.is_object()).cloned(),
                    queue_schedule: item.get("queue_schedule").filter(|v| v.is_object()).cloned(),
                    times_used: item.get("times_used").and_then(|v| v.as_u64()).unwrap_or(0),
                    last_test_ok: item.get("last_test_ok").and_then(|v| v.as_bool()),
                    last_test_message: item
                        .get("last_test_message")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    last_test_at: item.get("last_test_at").and_then(|v| v.as_i64()),
                }
            })
            .collect();

        pools.push(KeyPoolInfo {
            id: id.into(),
            title: title.into(),
            description: desc.into(),
            config_key: cfg_key.into(),
            toggle_key: toggle_key.into(),
            enabled,
            entries,
        });
    }

    Ok(KeyPoolsView {
        main_api_key_masked: if main_key.is_empty() {
            String::new()
        } else {
            mask_secret(main_key)
        },
        has_main_api_key: !main_key.is_empty(),
        force_key_rotation,
        rotation_frequency,
        pools,
    })
}

pub fn find_pool_def(pool_id: &str) -> Result<(&'static str, &'static str)> {
    let norm = if pool_id == "main" { "multi" } else { pool_id };
    POOL_DEFS
        .iter()
        .find(|d| d.0 == norm)
        .map(|d| (d.3, d.4))
        .ok_or_else(|| anyhow::anyhow!("Unknown key pool '{pool_id}'"))
}

pub fn toggle_key_pool(cfg: &ConfigStore, pool_id: &str, enabled: bool) -> Result<KeyPoolsView> {
    let (_, toggle_key) = find_pool_def(pool_id)?;
    let mut updates = Map::new();
    updates.insert(toggle_key.into(), Value::Bool(enabled));
    cfg.patch(&updates)?;
    list_key_pools(cfg)
}

pub fn add_pool_key(
    cfg: &ConfigStore,
    pool_id: &str,
    payload: &Map<String, Value>,
) -> Result<KeyPoolsView> {
    let (cfg_key, _) = find_pool_def(pool_id)?;
    model_allowed(pool_id, payload)?;
    let all = cfg.get_all()?;
    let mut arr = read_pool_array(&all, cfg_key);
    let provider = payload
        .get("provider")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let api_key = payload
        .get("api_key")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let custom_endpoint = payload
        .get("custom_endpoint")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let use_ind = payload
        .get("use_individual_endpoint")
        .and_then(|v| v.as_bool())
        .unwrap_or(!custom_endpoint.is_empty());
    let mut entry = serde_json::Map::new();
    entry.insert("uid".into(), json!(uuid::Uuid::new_v4().to_string()));
    entry.insert(
        "name".into(),
        json!(payload
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("Key")),
    );
    entry.insert("provider".into(), json!(provider));
    entry.insert(
        "model".into(),
        json!(payload
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()),
    );
    entry.insert("api_key".into(), json!(api_key));
    entry.insert(
        "enabled".into(),
        json!(payload
            .get("enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(true)),
    );
    entry.insert("custom_endpoint".into(), json!(custom_endpoint));
    entry.insert("use_individual_endpoint".into(), json!(use_ind));
    if let Some(t) = payload.get("temperature").and_then(|v| v.as_f64()) {
        entry.insert("temperature".into(), json!(t));
    }
    if let Some(re) = payload
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
    {
        entry.insert("reasoning_effort".into(), json!(re.trim()));
    }
    if let Some(tb) = payload.get("thinking_budget").and_then(|v| v.as_u64()) {
        entry.insert("thinking_budget".into(), json!(tb));
    }
    if let Some(mt) = payload.get("max_output_tokens").and_then(|v| v.as_u64()) {
        entry.insert("max_output_tokens".into(), json!(mt));
    }
    if let Some(cd) = payload.get("cooldown_secs").and_then(|v| v.as_u64()) {
        entry.insert("cooldown_secs".into(), json!(cd));
    }
    if let Some(d) = payload.get("api_call_delay_ms").and_then(|v| v.as_u64()) {
        entry.insert("api_call_delay_ms".into(), json!(d));
    }
    if let Some(dmax) = payload
        .get("api_call_delay_max_ms")
        .and_then(|v| v.as_u64())
    {
        entry.insert("api_call_delay_max_ms".into(), json!(dmax));
    }
    if let Some(dc) = payload.get("disabled_contexts").and_then(|v| v.as_array()) {
        entry.insert("disabled_contexts".into(), Value::Array(dc.clone()));
    }
    if let Some(rp) = payload
        .get("request_parameters")
        .and_then(|v| v.as_object())
    {
        entry.insert("request_parameters".into(), Value::Object(rp.clone()));
    }
    for field in ["disable_schedule", "queue_schedule"] {
        if let Some(s) = payload.get(field).filter(|v| v.as_object().map(|o| !o.is_empty()).unwrap_or(false)) {
            entry.insert(field.into(), s.clone());
        }
    }
    arr.push(Value::Object(entry));
    let mut updates = Map::new();
    updates.insert(cfg_key.into(), Value::Array(arr));
    // Also register under provider_keys[provider] if not already set so Model Polling works immediately.
    if !provider.is_empty() && provider != "custom" && !api_key.is_empty() {
        let mut pkeys = all
            .get("provider_keys")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        if pkeys
            .get(&provider)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .is_empty()
        {
            pkeys.insert(provider, Value::String(api_key));
            updates.insert("provider_keys".into(), Value::Object(pkeys));
        }
    }
    cfg.patch(&updates)?;
    list_key_pools(cfg)
}

#[derive(Debug, Clone)]
pub struct RawPoolEntry {
    pub name: String,
    pub provider: String,
    pub model: String,
    pub api_key: String,
    pub custom_endpoint: String,
    pub enabled: bool,
    pub temperature: Option<f32>,
    pub reasoning_effort: Option<String>,
    pub thinking_budget: Option<u32>,
    pub max_output_tokens: Option<u32>,
    pub cooldown_secs: u64,
    pub api_call_delay_ms: u64,
    pub api_call_delay_max_ms: u64,
    pub disabled_contexts: Vec<String>,
    pub request_parameters: Option<Map<String, Value>>,
    pub disable_schedule: Option<Value>,
    pub queue_schedule: Option<Value>,
}

fn parse_raw_entry(item: &Value, default_name: &str) -> RawPoolEntry {
    RawPoolEntry {
        name: item
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(default_name)
            .trim()
            .to_string(),
        provider: item
            .get("provider")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string(),
        model: item
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string(),
        api_key: item
            .get("api_key")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string(),
        custom_endpoint: item
            .get("custom_endpoint")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string(),
        enabled: item
            .get("enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        temperature: item
            .get("temperature")
            .or_else(|| item.get("individual_key_temperature"))
            .and_then(|v| v.as_f64())
            .map(|f| f as f32),
        reasoning_effort: item
            .get("reasoning_effort")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from),
        thinking_budget: item
            .get("thinking_budget")
            .and_then(|v| v.as_u64())
            .map(|n| n as u32),
        max_output_tokens: item
            .get("max_output_tokens")
            .or_else(|| item.get("individual_output_token_limit"))
            .and_then(|v| v.as_u64())
            .map(|n| n as u32),
        cooldown_secs: item
            .get("cooldown_secs")
            .or_else(|| item.get("cooldown"))
            .and_then(|v| v.as_u64())
            .unwrap_or(60)
            .max(1),
        api_call_delay_ms: item
            .get("api_call_delay_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        api_call_delay_max_ms: item
            .get("api_call_delay_max_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        disabled_contexts: item
            .get("disabled_contexts")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default(),
        request_parameters: item
            .get("request_parameters")
            .and_then(|v| v.as_object())
            .cloned(),
        disable_schedule: item.get("disable_schedule").filter(|v| v.is_object()).cloned(),
        queue_schedule: item.get("queue_schedule").filter(|v| v.is_object()).cloned(),
    }
}

pub fn list_raw_pool_entries(
    cfg: &ConfigStore,
    pool_id: &str,
) -> Result<(bool, Vec<RawPoolEntry>)> {
    let (cfg_key, toggle_key) = find_pool_def(pool_id)?;
    let all = cfg.get_all()?;
    let enabled = all
        .get(toggle_key)
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let arr = read_pool_array(&all, cfg_key);
    let entries = arr
        .iter()
        .enumerate()
        .map(|(i, item)| parse_raw_entry(item, &format!("{pool_id}#{}", i + 1)))
        .collect();
    Ok((enabled, entries))
}

pub fn get_raw_pool_entry(
    cfg: &ConfigStore,
    pool_id: &str,
    index: usize,
) -> Result<Option<RawPoolEntry>> {
    let (_, entries) = list_raw_pool_entries(cfg, pool_id)?;
    Ok(entries.into_iter().nth(index))
}

pub fn update_pool_key(
    cfg: &ConfigStore,
    pool_id: &str,
    index: usize,
    payload: &Map<String, Value>,
) -> Result<KeyPoolsView> {
    let (cfg_key, _) = find_pool_def(pool_id)?;
    model_allowed(pool_id, payload)?;
    let all = cfg.get_all()?;
    let mut arr = read_pool_array(&all, cfg_key);
    let item = arr
        .get_mut(index)
        .and_then(|v| v.as_object_mut())
        .ok_or_else(|| anyhow::anyhow!("Pool entry {index} not found"))?;
    for (k, v) in payload {
        if k == "api_key" {
            if let Some(s) = v.as_str() {
                if s.starts_with(crate::config::SECRET_MASK) {
                    continue;
                }
            }
        }
        item.insert(k.clone(), v.clone());
    }
    let mut updates = Map::new();
    updates.insert(cfg_key.into(), Value::Array(arr));
    cfg.patch(&updates)?;
    list_key_pools(cfg)
}

pub fn delete_pool_key(cfg: &ConfigStore, pool_id: &str, index: usize) -> Result<KeyPoolsView> {
    let (cfg_key, _) = find_pool_def(pool_id)?;
    let all = cfg.get_all()?;
    let mut arr = read_pool_array(&all, cfg_key);
    if index < arr.len() {
        arr.remove(index);
    }
    let mut updates = Map::new();
    updates.insert(cfg_key.into(), Value::Array(arr));
    cfg.patch(&updates)?;
    list_key_pools(cfg)
}

pub fn reorder_pool_key(
    cfg: &ConfigStore,
    pool_id: &str,
    from_index: usize,
    to_index: usize,
) -> Result<KeyPoolsView> {
    let (cfg_key, _) = find_pool_def(pool_id)?;
    let all = cfg.get_all()?;
    let mut arr = read_pool_array(&all, cfg_key);
    if from_index >= arr.len() || to_index >= arr.len() {
        anyhow::bail!("Pool entry index out of bounds");
    }
    if from_index != to_index {
        let entry = arr.remove(from_index);
        arr.insert(to_index, entry);
        let mut updates = Map::new();
        updates.insert(cfg_key.into(), Value::Array(arr));
        cfg.patch(&updates)?;
    }
    list_key_pools(cfg)
}

pub fn record_key_test_result(
    cfg: &ConfigStore,
    pool_id: &str,
    index: usize,
    ok: bool,
    message: &str,
) -> Result<()> {
    if pool_id == "main" {
        return Ok(());
    }
    let mut patch = Map::new();
    patch.insert("last_test_ok".into(), Value::Bool(ok));
    patch.insert(
        "last_test_message".into(),
        Value::String(message.to_string()),
    );
    patch.insert(
        "last_test_at".into(),
        Value::Number(Utc::now().timestamp().into()),
    );
    let _ = update_pool_key(cfg, pool_id, index, &patch)?;
    Ok(())
}

pub fn export_key_pools(cfg: &ConfigStore, redact: bool) -> Result<Value> {
    let all = if redact {
        cfg.get_all_masked()?
    } else {
        cfg.get_all()?
    };
    // The PySide6 / Flet file (`key_pool_service.build_export_payload`): the translation pool is
    // "main" and each pool's list is "keys", so a file moves between the apps either way.
    let mut pools_obj = Map::new();
    for &(id, title, _, cfg_key, toggle_key) in POOL_DEFS {
        pools_obj.insert(
            (if id == "multi" { "main" } else { id }).into(),
            json!({
                "title": title,
                "enabled": all.get(toggle_key).and_then(|v| v.as_bool()).unwrap_or(false),
                "keys": read_pool_array(&all, cfg_key),
            }),
        );
    }
    Ok(json!({
        "format": "glossarion-key-pools",
        "schema": "glossarion-key-pools",
        "version": 1,
        "exported_at": Utc::now().to_rfc3339(),
        "redacted": redact,
        "force_key_rotation": all.get("force_key_rotation").and_then(|v| v.as_bool()).unwrap_or(true),
        "rotation_frequency": all.get("rotation_frequency").and_then(|v| v.as_i64()).unwrap_or(1),
        "pools": pools_obj,
    }))
}

pub fn import_key_pools(cfg: &ConfigStore, payload: &Value) -> Result<KeyPoolsView> {
    let mut updates = Map::new();
    if let Some(b) = payload.get("force_key_rotation").and_then(|v| v.as_bool()) {
        updates.insert("force_key_rotation".into(), Value::Bool(b));
    }
    if let Some(n) = payload.get("rotation_frequency").and_then(|v| v.as_i64()) {
        updates.insert("rotation_frequency".into(), Value::Number(n.max(1).into()));
    }
    if let Some(pools_obj) = payload.get("pools").and_then(|v| v.as_object()) {
        for (pid, pval) in pools_obj {
            if let Ok((cfg_key, toggle_key)) = find_pool_def(pid) {
                if let Some(en) = pval.get("enabled").and_then(|v| v.as_bool()) {
                    updates.insert(toggle_key.into(), Value::Bool(en));
                }
                // "keys" (PySide6 / Flet and this app now), "entries" (older Rust files) or a bare
                // list; a pool with none of them is left as it is
                let listed = match pval {
                    Value::Array(list) => Some(list),
                    _ => pval
                        .get("keys")
                        .or_else(|| pval.get("entries"))
                        .and_then(|v| v.as_array()),
                };
                if let Some(entries) = listed {
                    let keys: Vec<Value> = entries
                        .iter()
                        .filter(|e| e.as_object().is_some_and(|entry| model_allowed(pid, entry).is_ok()))
                        .cloned()
                        .collect();
                    updates.insert(cfg_key.into(), Value::Array(keys));
                }
            }
        }
    }
    cfg.patch(&updates)?;
    list_key_pools(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;

    #[test]
    fn reorders_disabled_keys_cleanly_preserving_uid() {
        let db = Db::open_in_memory().unwrap();
        let cfg = ConfigStore::new(db);

        let mut p1 = Map::new();
        p1.insert("name".into(), json!("Disabled Key"));
        p1.insert("provider".into(), json!("openai"));
        p1.insert("api_key".into(), json!("sk-disabled-1111"));
        p1.insert("enabled".into(), json!(false));
        add_pool_key(&cfg, "multi", &p1).unwrap();

        let mut p2 = Map::new();
        p2.insert("name".into(), json!("Enabled Key"));
        p2.insert("provider".into(), json!("openai"));
        p2.insert("api_key".into(), json!("sk-enabled-2222"));
        p2.insert("enabled".into(), json!(true));
        let before = add_pool_key(&cfg, "multi", &p2).unwrap();
        let pool_before = before.pools.iter().find(|p| p.id == "multi").unwrap();
        assert_eq!(pool_before.entries.len(), 2);
        let disabled_uid = pool_before.entries[0].uid.clone();
        assert!(!pool_before.entries[0].enabled);

        // Move disabled key down from 0 -> 1
        let after = reorder_pool_key(&cfg, "multi", 0, 1).unwrap();
        let pool_after = after.pools.iter().find(|p| p.id == "multi").unwrap();
        assert_eq!(pool_after.entries[0].name, "Enabled Key");
        assert_eq!(pool_after.entries[1].name, "Disabled Key");
        assert!(!pool_after.entries[1].enabled);
        assert_eq!(pool_after.entries[1].uid, disabled_uid);
    }

    #[test]
    fn the_vision_pool_takes_vision_models_only() {
        let cfg = fresh_cfg();
        let entry = |model: &str| json!({"name": "a", "model": model}).as_object().unwrap().clone();
        let refused = add_pool_key(&cfg, "vision_ocr", &entry("deepseek-chat")).unwrap_err().to_string();
        assert!(refused.starts_with("deepseek-chat can't read pictures."), "{refused}");
        add_pool_key(&cfg, "vision_ocr", &entry("ollamapull/qwen2.5vl")).unwrap();
        assert!(update_pool_key(&cfg, "vision_ocr", 0, &entry("ollamapull/qwen3:8b")).is_err());
        update_pool_key(&cfg, "vision_ocr", 0, json!({"enabled": false}).as_object().unwrap()).unwrap();
        let file = json!({"pools": {"vision_ocr": {"keys": [{"model": "gpt-4o"}, {"model": "whisper-1"}]}}});
        let view = import_key_pools(&cfg, &file).unwrap();
        let pool = view.pools.iter().find(|p| p.id == "vision_ocr").unwrap();
        assert_eq!(pool.entries.iter().map(|e| e.model.as_str()).collect::<Vec<_>>(), ["gpt-4o"]);
        add_pool_key(&cfg, "multi", &entry("deepseek-chat")).unwrap();
    }

    fn fresh_cfg() -> ConfigStore {
        ConfigStore::new(Db::open_in_memory().unwrap())
    }

    fn raw_builtins() -> Value {
        serde_json::from_str(BUILTIN_PROMPTS_JSON).unwrap()
    }

    const PYSIDE_ORDER: [&str; 21] = [
        "Universal",
        "Refinement",
        "Korean_BeautifulSoup",
        "Japanese_BeautifulSoup",
        "Chinese_BeautifulSoup",
        "Korean_html2text",
        "Japanese_html2text",
        "Chinese_html2text",
        "Manga_JP",
        "Manga_KR",
        "Manga_CN",
        "Glossary_Editor",
        "RPGMaker_GTool",
        "RPGMaker_GTool_Image",
        "NanoBanana_Image",
        "Original",
        "SDLXLIFF Editing v2",
        "Subtitle Translation",
        "Transcription",
        "On-device_BeautifulSoup",
        "On-device_html2text",
    ];

    #[test]
    fn fresh_config_uses_universal() {
        let cfg = fresh_cfg();
        let view = list_profiles(&cfg).unwrap();
        assert_eq!(view.active, "Universal");
        assert_eq!(view.prompt, universal_prompt());
        let raw = raw_builtins();
        assert_eq!(
            view.prompt,
            raw["translation"]["profiles"]["Universal"].as_str().unwrap()
        );
        assert!(view.prompt.contains("{target_lang}"));
        assert_eq!(active_system_prompt(&cfg), universal_prompt());
    }

    #[test]
    fn builtins_come_first_in_pyside_order() {
        let cfg = fresh_cfg();
        let view = list_profiles(&cfg).unwrap();
        assert_eq!(view.profiles, PYSIDE_ORDER);
        assert_eq!(builtin_profile_names(), PYSIDE_ORDER);
        assert_eq!(pyside_protected_profile_names().len(), 16);
        assert!(view.items.iter().all(|i| i.builtin && i.protected && !i.modified));

        save_profile(&cfg, "Aaa custom", "my text", None).unwrap();
        let view = list_profiles(&cfg).unwrap();
        assert_eq!(view.profiles.len(), 22);
        assert_eq!(view.profiles[0], "Universal");
        assert_eq!(view.profiles[21], "Aaa custom");
        let custom = view.items.last().unwrap();
        assert!(!custom.builtin && !custom.protected);
        assert_eq!(view.active, "Aaa custom");
        assert_eq!(view.prompt, "my text");
    }

    #[test]
    fn saved_builtin_overrides_and_delete_resets_it() {
        let cfg = fresh_cfg();
        save_profile(&cfg, "Universal", "edited universal", Some("Universal")).unwrap();
        let view = list_profiles(&cfg).unwrap();
        let item = view.items.iter().find(|i| i.name == "Universal").unwrap();
        assert_eq!(item.content, "edited universal");
        assert!(item.modified);
        assert_eq!(view.prompt, "edited universal");

        // "Delete" on a built-in resets it; it stays in the list.
        let view = delete_profile(&cfg, "Universal").unwrap();
        assert_eq!(view.profiles, PYSIDE_ORDER);
        let item = view.items.iter().find(|i| i.name == "Universal").unwrap();
        assert_eq!(item.content, universal_prompt());
        assert!(!item.modified);
        assert_eq!(view.active, "Universal");
        assert_eq!(view.prompt, universal_prompt());

        // Every built-in survives a delete.
        for name in PYSIDE_ORDER {
            let view = delete_profile(&cfg, name).unwrap();
            assert!(view.profiles.iter().any(|p| p == name));
        }
    }

    #[test]
    fn saving_a_builtin_under_a_new_name_keeps_the_builtin() {
        let cfg = fresh_cfg();
        let view = save_profile(&cfg, "My Universal", "copy", Some("Universal")).unwrap();
        assert!(view.profiles.iter().any(|p| p == "Universal"));
        assert!(view.profiles.iter().any(|p| p == "My Universal"));
    }

    #[test]
    fn deleting_the_active_user_profile_falls_back_to_universal() {
        let cfg = fresh_cfg();
        save_profile(&cfg, "Mine", "mine", None).unwrap();
        let view = delete_profile(&cfg, "Mine").unwrap();
        assert_eq!(view.profiles, PYSIDE_ORDER);
        assert_eq!(view.active, "Universal");
        assert_eq!(view.prompt, universal_prompt());
        assert!(delete_profile(&cfg, "Mine").is_err());
    }

    #[test]
    fn a_vanished_saved_profile_name_falls_back_to_universal() {
        let cfg = fresh_cfg();
        let mut updates = Map::new();
        updates.insert("active_profile".into(), json!("Default"));
        updates.insert("system_prompt".into(), json!("old prompt of a removed profile"));
        cfg.patch(&updates).unwrap();
        let view = list_profiles(&cfg).unwrap();
        assert_eq!(view.active, "Universal");
        assert_eq!(view.prompt, universal_prompt());
    }

    #[test]
    fn translation_prompt_fills_target_lang_and_split_marker() {
        let filled = fill_translation_system_prompt(universal_prompt(), "French");
        assert!(!filled.contains("{target_lang}"));
        assert!(!filled.contains("{split_marker_instruction}"));
        assert!(filled.contains("translate the following text to French."));
        assert_eq!(
            fill_translation_system_prompt("To {target_lang}.", " "),
            "To English."
        );
        // prompt_defaults.apply_split_marker_instruction(prompt, "") results, computed in Python
        let cases = [
            ("A\n{split_marker_instruction}\nB", "A\nB"),
            ("A\n{split_marker_instruction}", "A"),
            ("Keep {split_marker_instruction} here", "Keep here"),
            ("{split_marker_instruction} end", "end"),
            ("x\n  {split_marker_instruction}  \ny\n", "x\ny\n"),
        ];
        for (input, expected) in cases {
            assert_eq!(apply_split_marker_instruction(input, ""), expected, "{input:?}");
        }
        assert_eq!(
            apply_split_marker_instruction("A\n{split_marker_instruction}", "X"),
            "A\nX"
        );
        assert!(!split_marker_instruction().is_empty());
    }

    fn taxonomy_default(key: &str) -> Option<Value> {
        fn walk(v: &Value, key: &str) -> Option<Value> {
            match v {
                Value::Object(o) => {
                    if o.get("key").and_then(|k| k.as_str()) == Some(key) {
                        if let Some(d) = o.get("default") {
                            return Some(d.clone());
                        }
                    }
                    o.values().find_map(|c| walk(c, key))
                }
                Value::Array(a) => a.iter().find_map(|c| walk(c, key)),
                _ => None,
            }
        }
        let tax: Value = serde_json::from_str(crate::taxonomy::TAXONOMY_JSON).unwrap();
        walk(&tax, key)
    }

    #[test]
    fn refinement_defaults_are_the_pyside_texts() {
        let raw = raw_builtins();
        for mode in ["full", "full_with_raw", "failed", "partial", "partial.b", "partial.b2"] {
            let key = refinement_prompt_key_for_mode(mode);
            let text = default_refinement_prompt(mode);
            assert!(!text.is_empty(), "{mode}");
            assert_eq!(text, raw["refinement"][key].as_str().unwrap(), "{mode}");
            assert_eq!(
                taxonomy_default(key).and_then(|v| v.as_str().map(String::from)).as_deref(),
                Some(text),
                "{key}"
            );
        }
        let cfg = fresh_cfg();
        let p = resolve_refinement_prompt(&cfg, "failed", "German", "");
        assert!(!p.contains("{target_lang}") && !p.contains("{QA_Issues}"));
    }

    #[test]
    fn glossary_defaults_are_the_pyside_texts() {
        let raw = raw_builtins();
        let cfg = fresh_cfg();
        let view = list_glossary_profiles(&cfg).unwrap();
        for bucket in ["balanced_full", "minimal"] {
            let expected = raw["glossary"]["buckets"][bucket]["profiles"]["Default"]
                .as_str()
                .unwrap();
            assert_eq!(default_glossary_prompt(bucket), expected);
            let b = &view.buckets[bucket];
            assert_eq!(b.active, "Default");
            assert_eq!(b.profiles, ["Default", "On-device"]);
            assert_eq!(b.items[0].content, expected);
            // The filled default equals what PySide6's builder sends with default settings
            // (its preview had no chapter text, so {marker} counted 0 context markers).
            assert_eq!(
                fill_glossary_request_placeholders(&fill_glossary_prompt(expected, bucket, "{language}"), ""),
                default_glossary_prompt_built(bucket),
                "{bucket}"
            );
            let filled = fill_glossary_prompt(expected, bucket, "English");
            assert!(!filled.contains("{language}") && !filled.contains("{fields}"));
        }
        assert!(default_glossary_prompt("balanced_full").contains("{fields}"));
        assert_eq!(view.prompt, default_glossary_prompt("balanced_full"));
        assert_eq!(
            fill_glossary_request_placeholders(
                "make {marker}",
                "a === CONTEXT 1 END === b === CONTEXT 2 END ==="
            ),
            "make 2"
        );
    }

    #[test]
    fn active_glossary_profiles_follow_pyside6_key() {
        let cfg = fresh_cfg();
        // A PySide6 config's active profile is used.
        let mut m = Map::new();
        m.insert("active_glossary_prompt_profiles".into(), json!({"minimal": "On-device"}));
        cfg.patch(&m).unwrap();
        let view = list_glossary_profiles(&cfg).unwrap();
        assert_eq!(view.buckets["minimal"].active, "On-device");
        assert_eq!(view.buckets["balanced_full"].active, "Default");
        // Switching keeps it up to date; PySide6 does not store Default there.
        switch_glossary_profile(&cfg, "On-device", Some("balanced_full")).unwrap();
        switch_glossary_profile(&cfg, "Default", Some("minimal")).unwrap();
        assert_eq!(
            cfg.get("active_glossary_prompt_profiles").unwrap(),
            Some(json!({"balanced_full": "On-device"}))
        );
        save_glossary_profile(&cfg, "Mine", "x", Some("minimal"), None).unwrap();
        assert_eq!(
            cfg.get("active_glossary_prompt_profiles").unwrap(),
            Some(json!({"balanced_full": "On-device", "minimal": "Mine"}))
        );
    }

    #[test]
    fn builtin_glossary_profiles_reset_instead_of_delete() {
        let cfg = fresh_cfg();
        save_glossary_profile(&cfg, "Default", "edited", Some("minimal"), Some("Default")).unwrap();
        let view = list_glossary_profiles(&cfg).unwrap();
        assert_eq!(view.buckets["minimal"].items[0].content, "edited");
        assert!(view.buckets["minimal"].items[0].modified);
        let view = delete_glossary_profile(&cfg, "Default", Some("minimal")).unwrap();
        let item = &view.buckets["minimal"].items[0];
        assert_eq!(item.name, "Default");
        assert_eq!(item.content, default_glossary_prompt("minimal"));
        assert_eq!(cfg.get_str("unified_auto_glosary_prompt3").as_deref(), Some(default_glossary_prompt("minimal")));

        save_glossary_profile(&cfg, "Mine", "x", Some("balanced_full"), None).unwrap();
        let view = delete_glossary_profile(&cfg, "Mine", Some("balanced_full")).unwrap();
        assert_eq!(view.buckets["balanced_full"].profiles, ["Default", "On-device"]);
        assert_eq!(view.buckets["balanced_full"].active, "Default");
    }

    #[test]
    fn default_glossary_profile_text_lives_in_pyside_defaults() {
        let cfg = fresh_cfg();
        // a PySide6 config: the Default profile's edit is in glossary_prompt_profile_defaults
        let mut m = Map::new();
        m.insert(
            "glossary_prompt_profile_defaults".into(),
            serde_json::json!({ "balanced_full": "from pyside" }),
        );
        cfg.patch(&m).unwrap();
        let view = list_glossary_profiles(&cfg).unwrap();
        assert_eq!(view.buckets["balanced_full"].items[0].content, "from pyside");
        assert_eq!(view.buckets["minimal"].items[0].content, default_glossary_prompt("minimal"));

        save_glossary_profile(&cfg, "Default", "edited", Some("minimal"), Some("Default")).unwrap();
        let defaults = cfg.get("glossary_prompt_profile_defaults").unwrap().unwrap();
        assert_eq!(defaults["minimal"], "edited");
        assert_eq!(defaults["balanced_full"], "from pyside");

        delete_glossary_profile(&cfg, "Default", Some("balanced_full")).unwrap();
        let view = list_glossary_profiles(&cfg).unwrap();
        assert_eq!(view.buckets["balanced_full"].items[0].content, default_glossary_prompt("balanced_full"));
    }

    #[test]
    fn imports_a_pyside6_key_file_and_exports_the_same_format() {
        // A PySide6 / Flet export (key_pool_service.build_export_payload): "format", the
        // translation pool as "main", each pool's list as "keys"
        let cfg = fresh_cfg();
        let pyside = serde_json::json!({
            "format": "glossarion-key-pools", "version": 1, "exported_at": "2026-12-19T18:00:00",
            "pools": {
                "main": {"title": "Translation Keys", "enabled": true,
                         "keys": [{"api_key": "sk-main-1111", "model": "gpt-5", "enabled": true}]},
                "fallback": {"title": "Fallback Keys", "enabled": false, "keys": []},
                "glossary": {"title": "Glossary Keys", "enabled": true,
                             "keys": [{"api_key": "sk-glos-2222", "model": "gemini-3-flash"}]},
                "tts": {"title": "Audio / TTS Keys", "enabled": true,
                        "keys": [{"api_key": "sk-tts-3333", "model": "tts-1"}]}
            }
        });
        import_key_pools(&cfg, &pyside).unwrap();
        let all = cfg.get_all().unwrap();
        assert_eq!(all["multi_api_keys"][0]["api_key"], "sk-main-1111");
        assert_eq!(all["use_multi_api_keys"], true);
        assert_eq!(all["glossary_keys"][0]["api_key"], "sk-glos-2222");
        assert_eq!(all["use_glossary_keys"], true);
        assert_eq!(all["tts_keys"][0]["model"], "tts-1");
        assert_eq!(all["fallback_keys"].as_array().unwrap().len(), 0);

        // the export is the same format, with the real keys, and comes back unchanged
        let out = export_key_pools(&cfg, false).unwrap();
        assert_eq!(out["format"], "glossarion-key-pools");
        assert_eq!(out["pools"]["main"]["keys"][0]["api_key"], "sk-main-1111");
        assert_eq!(out["pools"]["glossary"]["keys"][0]["api_key"], "sk-glos-2222");
        assert!(out["pools"].get("multi").is_none());
        let other = fresh_cfg();
        import_key_pools(&other, &out).unwrap();
        let back = other.get_all().unwrap();
        assert_eq!(back["glossary_keys"][0]["api_key"], "sk-glos-2222");
        assert_eq!(back["multi_api_keys"][0]["api_key"], "sk-main-1111");

        // an older Rust file ("multi", "entries") still imports; a pool without a list is kept
        let old = serde_json::json!({"schema": "glossarion-key-pools", "pools": {
            "multi": {"enabled": true, "entries": [{"api_key": "sk-old-4444", "model": "m"}]},
            "glossary": {"enabled": false}}});
        import_key_pools(&other, &old).unwrap();
        let back = other.get_all().unwrap();
        assert_eq!(back["multi_api_keys"][0]["api_key"], "sk-old-4444");
        assert_eq!(back["glossary_keys"][0]["api_key"], "sk-glos-2222");
        assert_eq!(back["use_glossary_keys"], false);
    }
}
