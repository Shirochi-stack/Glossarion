use crate::config::{mask_secret, ConfigStore};
use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a literary translator. Translate the following HTML chapter accurately into natural, fluent English. Preserve all HTML tags (<p>, <h1>, <em>, etc.), formatting, and character voice. Follow the provided glossary strictly. Output ONLY the translated HTML with no extra commentary.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileItem {
    pub name: String,
    pub content: String,
    pub protected: bool,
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

/// 10 dedicated key pools matching Legacy Glossarion's context-routed architecture.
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
];

/// Default multipass refinement system prompts matching all 6 Legacy modes.
pub fn default_refinement_prompt(mode: &str) -> &'static str {
    match mode {
        "full" => "You are an expert literary editor performing a Full Literary Refinement pass. Polish the translated HTML chapter below to publishable novel quality: fix awkward phrasing, untranslated foreign words, grammar, dialogue naturalness, and strict glossary compliance while staying 100% faithful to every plot detail. Preserve all HTML tags and structure exactly. Output ONLY the refined HTML.",
        "full_with_raw" => "You are an expert bilingual literary editor comparing the Original Source text against the Draft Translation. Correct every mistranslation, omission, leftover foreign word, hallucination, and glossary discrepancy while elevating prose and dialogue to publishable novel standards. Preserve all HTML tags and structure exactly. Output ONLY the refined HTML.",
        "failed" => "You are an expert bilingual literary editor repairing a chapter that failed QA checks ({QA_Issues}). Translate all remaining untranslated foreign-language characters, fix any dropped or garbled passages, and enforce glossary consistency strictly. Preserve all HTML tags and structure exactly. Output ONLY the repaired HTML.",
        "partial" => "You are an expert bilingual literary editor repairing a specific translated excerpt that still contains untranslated foreign characters or phrasing issues. Translate any remaining foreign text naturally into {target_lang}, enforce the provided glossary strictly, and preserve all HTML tags exactly. Output ONLY the repaired excerpt.",
        "partial.b" => "You are an expert bilingual literary editor repairing specific fragments wrapped in `<glossarion id=\"...\">...</glossarion>` tags. Translate any remaining foreign text naturally into {target_lang}, enforce glossary terms strictly, and preserve every `<glossarion id=\"...\">...</glossarion>` wrapper and inner HTML tags EXACTLY. Return ONLY the repaired `<glossarion id=\"...\">...</glossarion>` blocks.",
        "partial.b2" => "You are an expert bilingual literary editor repairing batched QA-flagged fragments provided as a JSON object `{\"requests\": [{\"id\": \"...\", \"qa_issue_prompt\": \"...\", \"html\": \"<glossarion id=\\\"...\\\">...</glossarion>\"}]}`. Fix each fragment's stated QA issue (untranslated foreign text, glossary mismatch, or AI artifact) in natural {target_lang}, preserve every `<glossarion id=\"...\">...</glossarion>` wrapper and inner HTML tags exactly, and return ONLY valid JSON `{\"requests\": [{\"id\": \"...\", \"html\": \"...\"}]}` with the exact same IDs.",
        _ => "You are an expert literary editor. Polish the translated HTML below for accuracy, natural prose flow, and strict glossary consistency. Preserve all HTML tags exactly. Output ONLY the refined HTML.",
    }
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
    raw.replace("{target_lang}", lang)
        .replace("{QA_Issues}", qa_issues)
        .replace("{qa_issues}", qa_issues)
}

pub fn list_profiles(cfg: &ConfigStore) -> Result<ProfilesView> {
    let all = cfg.get_all()?;
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    map.insert("Default".into(), DEFAULT_SYSTEM_PROMPT.into());
    for key in ["prompt_profiles", "system_prompt_profiles"] {
        if let Some(Value::Object(obj)) = all.get(key) {
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    map.insert(k.clone(), s.to_string());
                }
            }
        }
    }
    let active = all
        .get("active_profile")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && map.contains_key(*s))
        .unwrap_or("Default")
        .to_string();
    let prompt = all
        .get("system_prompt")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            map.get(&active)
                .cloned()
                .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.into())
        });

    let profiles: Vec<String> = map.keys().cloned().collect();
    let items: Vec<ProfileItem> = map
        .into_iter()
        .map(|(name, content)| ProfileItem {
            protected: name == "Default",
            name,
            content,
        })
        .collect();

    Ok(ProfilesView {
        profiles,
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
    let mut obj = match all
        .get("system_prompt_profiles")
        .or_else(|| all.get("prompt_profiles"))
    {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    };
    if let Some(old) = source_name {
        if old != trimmed && old != "Default" {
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

pub fn delete_profile(cfg: &ConfigStore, name: &str) -> Result<ProfilesView> {
    if name == "Default" {
        anyhow::bail!("Cannot delete Default profile");
    }
    let all = cfg.get_all()?;
    let mut obj = match all
        .get("system_prompt_profiles")
        .or_else(|| all.get("prompt_profiles"))
    {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    };
    obj.remove(name);
    let mut updates = Map::new();
    updates.insert("system_prompt_profiles".into(), Value::Object(obj.clone()));
    updates.insert("prompt_profiles".into(), Value::Object(obj));
    if all.get("active_profile").and_then(|v| v.as_str()) == Some(name) {
        updates.insert("active_profile".into(), Value::String("Default".into()));
        updates.insert(
            "system_prompt".into(),
            Value::String(DEFAULT_SYSTEM_PROMPT.into()),
        );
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

fn default_glossary_prompts(bucket: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if bucket == "minimal" {
        map.insert(
            "Default".into(),
            "Extract ONLY essential proper nouns (character names, major locations, organizations, and unique titles) as a strict JSON array: [{\"source\": \"...\", \"translation\": \"...\", \"category\": \"character|location|organization|title\", \"gender\": \"\", \"note\": \"\"}]. Skip common nouns and generic phrases. Output ONLY valid JSON.".into(),
        );
        map.insert(
            "Strict Proper Nouns".into(),
            "Extract strictly named characters and unique place names only. Do not extract skills, items, or common nouns. Return a strict JSON array: [{\"source\": \"...\", \"translation\": \"...\", \"category\": \"character|location\", \"gender\": \"\"}]. Output ONLY valid JSON.".into(),
        );
    } else {
        map.insert(
            "Default".into(),
            "Extract key proper nouns and recurring terms (characters, locations, organizations, titles, unique items, skills/techniques) as a strict JSON array of objects: [{\"source\": \"...\", \"translation\": \"...\", \"category\": \"character|location|organization|title|item|technique|concept\", \"gender\": \"\", \"note\": \"\"}]. Output ONLY valid JSON.".into(),
        );
        map.insert(
            "Xianxia / Cultivation".into(),
            "Extract Xianxia/Wuxia cultivation terminology: character names (preserve pinyin surnames/given names), sects/clans, cultivation realms & stages, martial techniques, spiritual treasures/pills, and locations. Return a strict JSON array: [{\"source\": \"...\", \"translation\": \"...\", \"category\": \"character|faction|realm|technique|item|location|title\", \"gender\": \"\", \"note\": \"\"}]. Output ONLY valid JSON.".into(),
        );
        map.insert(
            "Japanese Light Novel".into(),
            "Extract Japanese Light Novel terms: character names (standard romaji), honorifics/nicknames, guilds/factions, magic skills, items, and world locations. Return a strict JSON array: [{\"source\": \"...\", \"translation\": \"...\", \"category\": \"character|location|organization|skill|item|title\", \"gender\": \"\", \"note\": \"\"}]. Output ONLY valid JSON.".into(),
        );
        map.insert(
            "Korean Webnovel".into(),
            "Extract Korean Webnovel terms: character names (consistent Revised Romanization), hunter guilds/clans, dungeon/tower locations, system skills/classes, items, and titles. Return a strict JSON array: [{\"source\": \"...\", \"translation\": \"...\", \"category\": \"character|faction|location|skill|item|title\", \"gender\": \"\", \"note\": \"\"}]. Output ONLY valid JSON.".into(),
        );
    }
    map
}

fn load_glossary_bucket_map(all: &Map<String, Value>, bucket: &str) -> BTreeMap<String, String> {
    let mut map = default_glossary_prompts(bucket);
    if let Some(Value::Object(root)) = all.get("glossary_prompt_profiles") {
        if let Some(Value::Object(b_obj)) = root.get(bucket) {
            for (k, v) in b_obj {
                if let Some(s) = v.as_str() {
                    map.insert(k.clone(), s.to_string());
                }
            }
        }
    }
    map
}

pub fn list_glossary_profiles(cfg: &ConfigStore) -> Result<GlossaryProfilesView> {
    let all = cfg.get_all()?;
    let active_bucket = all
        .get("glossary_profile_bucket")
        .and_then(|v| v.as_str())
        .filter(|s| *s == "minimal" || *s == "balanced_full")
        .unwrap_or("balanced_full")
        .to_string();

    let bal_map = load_glossary_bucket_map(&all, "balanced_full");
    let min_map = load_glossary_bucket_map(&all, "minimal");

    let active_b = all
        .get("glossary_profile_balanced")
        .and_then(|v| v.as_str())
        .filter(|s| bal_map.contains_key(*s))
        .unwrap_or("Default")
        .to_string();
    let active_m = all
        .get("glossary_profile_minimal")
        .and_then(|v| v.as_str())
        .filter(|s| min_map.contains_key(*s))
        .unwrap_or("Default")
        .to_string();

    let to_bucket = |active_name: String, m: BTreeMap<String, String>| {
        let profiles: Vec<String> = m.keys().cloned().collect();
        let items: Vec<ProfileItem> = m
            .into_iter()
            .map(|(name, content)| ProfileItem {
                protected: name == "Default",
                name,
                content,
            })
            .collect();
        GlossaryBucket {
            active: active_name,
            profiles,
            items,
        }
    };

    let bal_bucket = to_bucket(active_b, bal_map);
    let min_bucket = to_bucket(active_m, min_map);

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
        if old != trimmed && old != "Default" {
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
    let (active_key, prompt_key) = if target_bucket == "minimal" {
        ("glossary_profile_minimal", "unified_auto_glosary_prompt3")
    } else {
        ("glossary_profile_balanced", "manual_glossary_prompt3")
    };
    updates.insert(active_key.into(), Value::String(trimmed.to_string()));
    updates.insert(prompt_key.into(), Value::String(content.to_string()));
    cfg.patch(&updates)?;
    list_glossary_profiles(cfg)
}

pub fn delete_glossary_profile(
    cfg: &ConfigStore,
    name: &str,
    bucket: Option<&str>,
) -> Result<GlossaryProfilesView> {
    if name == "Default" {
        anyhow::bail!("Cannot delete Default glossary profile");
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
    b_obj.remove(name);
    root.insert(target_bucket.to_string(), Value::Object(b_obj));

    let mut updates = Map::new();
    updates.insert("glossary_prompt_profiles".into(), Value::Object(root));
    let active_key = if target_bucket == "minimal" {
        "glossary_profile_minimal"
    } else {
        "glossary_profile_balanced"
    };
    if all.get(active_key).and_then(|v| v.as_str()) == Some(name) {
        updates.insert(active_key.into(), Value::String("Default".into()));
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
    let (active_key, prompt_key) = if target_bucket == "minimal" {
        ("glossary_profile_minimal", "unified_auto_glosary_prompt3")
    } else {
        ("glossary_profile_balanced", "manual_glossary_prompt3")
    };
    updates.insert(active_key.into(), Value::String(name.to_string()));
    if let Some(b) = cur.buckets.get(target_bucket) {
        if let Some(item) = b.items.iter().find(|i| i.name == name) {
            updates.insert(prompt_key.into(), Value::String(item.content.clone()));
        }
    }
    cfg.patch(&updates)?;
    list_glossary_profiles(cfg)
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
        .unwrap_or(false);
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
    let mut pools_obj = Map::new();
    for &(id, _, _, cfg_key, toggle_key) in POOL_DEFS {
        pools_obj.insert(
            id.into(),
            json!({
                "enabled": all.get(toggle_key).and_then(|v| v.as_bool()).unwrap_or(false),
                "entries": read_pool_array(&all, cfg_key),
            }),
        );
    }
    Ok(json!({
        "schema": "glossarion-key-pools",
        "version": 1,
        "exported_at": Utc::now().to_rfc3339(),
        "redacted": redact,
        "force_key_rotation": all.get("force_key_rotation").and_then(|v| v.as_bool()).unwrap_or(false),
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
                if let Some(entries) = pval.get("entries").and_then(|v| v.as_array()) {
                    updates.insert(cfg_key.into(), Value::Array(entries.clone()));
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
}
