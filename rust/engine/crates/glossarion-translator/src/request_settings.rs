//! Settings that shape one API request the way PySide6's `unified_api_client` does: disabled
//! temperature, Min-P, the service tier, "system prompt to user", lightweight thinking for book
//! titles / metadata / the table of contents, the routes of Gemini, Anthropic and custom prefixes,
//! the thread submission delay, the fallback-key shuffle and the streaming-log gates of batch mode.
//!
//! `dispatch.rs` calls these once per attempt; everything here is pure (config in, request out)
//! except the two pacing slots, so the tests below pin the PySide6 behaviour.

use crate::dispatch::resolve_thinking_params;
use glossarion_core::config::ConfigStore;
use glossarion_providers::{AdapterKind, ChatMessage, CompletionRequest, ProviderManifest};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------------
// Temperature / Min-P / service tier
// ---------------------------------------------------------------------------------------------

/// `disable_temperature` (`_temperature_parameter_disabled`): no request carries a temperature.
pub fn temperature_disabled(cfg: &ConfigStore) -> bool {
    cfg.get_bool_any(&["disable_temperature"], false)
}

/// Providers whose OpenAI-compatible API takes `min_p` (`_supports_anti_duplicate_min_p`).
const MIN_P_PROVIDERS: &[&str] = &[
    "custom_openai",
    "openrouter",
    "opencode",
    "chutes",
    "nanogpt",
    "nvidia",
    "sambanova",
    "fireworks",
];

/// Local servers (`_LOCAL_OPENAI_PROVIDERS`): they take every sampling setting.
const LOCAL_PROVIDERS: &[&str] = &["ollama", "lmstudio", "local", "ollamapull", "koboldpull"];

/// True for a URL on this machine (`is_local_endpoint`).
pub fn is_local_url(url: &str) -> bool {
    let lc = url.trim().to_ascii_lowercase();
    ["://localhost", "://127.", "://0.0.0.0", "://[::1]"]
        .iter()
        .any(|p| lc.contains(p))
}

/// The request goes to the user's own server (`_anti_duplicate_own_server`): a local route or URL,
/// OpenRouter, or an OpenAI-compatible custom endpoint.
pub fn is_own_server(provider_id: &str, custom_endpoint: bool, base_url: &str) -> bool {
    provider_id == "openrouter"
        || LOCAL_PROVIDERS.contains(&provider_id)
        || custom_endpoint
        || is_local_url(base_url)
}

fn anti_duplicate_on(cfg: &ConfigStore, stage: &str) -> bool {
    if stage == "glossary" {
        // Only the Glossary tab's own copy, as `_get_anti_duplicate_env` reads GLOSSARY_<KEY>
        // with no fallback to the translation value.
        cfg.get_bool_any(&["glossary_enable_anti_duplicate"], false)
    } else {
        cfg.get_bool_any(&["enable_anti_duplicate"], false)
    }
}

/// `min_p` for this request (`_get_anti_duplicate_min_p_params`): only with Anti-Duplicate on,
/// clamped to 0..1, sent when above 0 and the provider takes it (or `bypass_min_p_allowlist`).
/// The glossary stage reads the Glossary tab's own values.
pub fn min_p_for(cfg: &ConfigStore, stage: &str, provider_id: &str, own_server: bool) -> Option<f64> {
    if !anti_duplicate_on(cfg, stage) {
        return None;
    }
    let (value_keys, bypass_keys): (&[&str], &[&str]) = if stage == "glossary" {
        (&["glossary_min_p"], &["glossary_bypass_min_p_allowlist"])
    } else {
        (&["min_p"], &["bypass_min_p_allowlist"])
    };
    let min_p = cfg.get_f64_any(value_keys, 0.0);
    if !min_p.is_finite() {
        return None;
    }
    let min_p = min_p.clamp(0.0, 1.0);
    if min_p <= 0.0 {
        return None;
    }
    let allowed = cfg.get_bool_any(bypass_keys, false)
        || own_server
        || MIN_P_PROVIDERS.contains(&provider_id);
    allowed.then_some(min_p)
}

/// The anti-duplicate block PySide6 saves in each payload (`_anti_duplicate_snapshot`): the
/// section, whether it is on, the settings changed from their defaults (Candidate Count and the
/// custom stop sequences included: Glossarion records them but never sends them) and what of them
/// this request sends.
pub fn anti_duplicate_snapshot(cfg: &ConfigStore, stage: &str, req: &CompletionRequest) -> Value {
    let defaults: [(&str, Value); 12] = [
        ("top_p", json!(1.0)),
        ("min_p", json!(0.0)),
        ("top_k", json!(0)),
        ("frequency_penalty", json!(0.0)),
        ("presence_penalty", json!(0.0)),
        ("repetition_penalty", json!(1.0)),
        ("candidate_count", json!(1)),
        ("custom_stop_sequences", json!("")),
        ("logit_bias_enabled", json!(false)),
        ("block_other_scripts", json!(false)),
        ("script_ban_allow_kaomoji", json!(false)),
        ("script_ban_whitelist_source", json!(false)),
    ];
    let glossary = stage == "glossary";
    let section = if glossary { "glossary" } else { "translation" };
    let enabled = anti_duplicate_on(cfg, stage);
    let mut snap = json!({ "section": section, "enabled": enabled });
    if !enabled {
        return snap;
    }
    let mut settings = Map::new();
    for (key, default) in defaults.iter() {
        let value = if glossary {
            cfg.get(&format!("glossary_{key}")).ok().flatten()
        } else {
            cfg.get(key).ok().flatten()
        };
        let Some(value) = value else { continue };
        if value.is_null() || value.as_str().map(|s| s.trim().is_empty()).unwrap_or(false) {
            continue;
        }
        if setting_changed(&value, default) {
            settings.insert((*key).to_string(), value);
        }
    }
    snap["settings"] = Value::Object(settings);
    let mut sent = Map::new();
    if let Some(v) = req.top_p {
        sent.insert("top_p".into(), json!(v));
    }
    if let Some(v) = req.top_k {
        sent.insert("top_k".into(), json!(v));
    }
    if let Some(v) = req.frequency_penalty {
        sent.insert("frequency_penalty".into(), json!(v));
    }
    if let Some(v) = req.presence_penalty {
        sent.insert("presence_penalty".into(), json!(v));
    }
    if let Some(extra) = req.extra_params.as_ref() {
        for key in ["repetition_penalty", "min_p"] {
            if let Some(v) = extra.get(key) {
                sent.insert(key.into(), v.clone());
            }
        }
    }
    snap["sent"] = Value::Object(sent);
    snap
}

fn as_number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

fn setting_changed(value: &Value, default: &Value) -> bool {
    match (as_number(value), as_number(default)) {
        (Some(a), Some(b)) => (a - b).abs() > f64::EPSILON,
        _ => value.as_str().unwrap_or_default() != default.as_str().unwrap_or_default(),
    }
}

fn tier_model_known(model: &str) -> bool {
    let lc = model.trim().to_ascii_lowercase();
    let lc = lc.strip_prefix("nan/").unwrap_or(&lc);
    let lc = lc.strip_prefix("or/").unwrap_or(lc);
    let lc = lc.strip_prefix('~').unwrap_or(lc);
    lc.starts_with("openai/") || lc.starts_with("google/gemini") || lc.starts_with("gemini-")
}

/// The service tier (`gemini_service_tier`, `_selected_service_tier`) as `(body field, value)`.
/// Gemini's own API takes `serviceTier` (Fast is `priority`); OpenAI and OpenRouter take
/// `service_tier` (Standard is `default`, Fast is `priority`), NanoGPT too (Standard is
/// `default`). The aggregators only get it for OpenAI and Gemini models. Other routes get it only
/// with `force_service_tier_unknown_routes` (in OpenAI's spelling).
pub fn service_tier_for(
    cfg: &ConfigStore,
    provider_id: &str,
    adapter: AdapterKind,
    model: &str,
) -> Option<(&'static str, String)> {
    let choice = cfg
        .get_str("gemini_service_tier")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if !matches!(choice.as_str(), "standard" | "flex" | "fast" | "priority") {
        return None;
    }
    let force = cfg.get_bool_any(&["force_service_tier_unknown_routes"], false);
    let openai_spelling = |c: &str| -> String {
        match c {
            "standard" => "default".into(),
            "fast" => "priority".into(),
            other => other.into(),
        }
    };
    match adapter {
        AdapterKind::Gemini if provider_id == "gemini" => Some((
            "serviceTier",
            if choice == "fast" { "priority".into() } else { choice },
        )),
        AdapterKind::OpenaiCompatible if provider_id != "gemini" => {
            let tier = match provider_id {
                "openai" | "openrouter" => Some(openai_spelling(&choice)),
                "nanogpt" => Some(if choice == "standard" {
                    "default".to_string()
                } else {
                    choice.clone()
                }),
                _ => None,
            };
            let tier = match tier {
                Some(t) => t,
                None if force => openai_spelling(&choice),
                None => return None,
            };
            if matches!(provider_id, "nanogpt" | "openrouter") && !force && !tier_model_known(model) {
                return None;
            }
            Some(("service_tier", tier))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// System prompt to user
// ---------------------------------------------------------------------------------------------

/// `system_prompt_to_user` (`_merge_system_into_user`): the system prompt (and any system
/// message) goes in front of the first user message, followed by a line break; with no user
/// message a user message holding it is added.
pub fn merge_system_into_user(req: &mut CompletionRequest) {
    let mut texts: Vec<String> = Vec::new();
    let sp = req.system_prompt.trim();
    if !sp.is_empty() {
        texts.push(sp.to_string());
    }
    req.messages.retain(|m| {
        if m.role == "system" {
            let t = m.content.trim();
            if !t.is_empty() {
                texts.push(t.to_string());
            }
            false
        } else {
            true
        }
    });
    req.system_prompt.clear();
    if texts.is_empty() {
        if req.messages.is_empty() {
            req.messages.push(ChatMessage {
                role: "user".into(),
                content: String::new(),
            });
        }
        return;
    }
    let header = format!("{}\n", texts.join("\n\n").trim());
    if let Some(m) = req.messages.iter_mut().find(|m| m.role == "user") {
        m.content = format!("{header}{}", m.content);
    } else {
        req.messages.insert(
            0,
            ChatMessage {
                role: "user".into(),
                content: header,
            },
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Lightweight thinking (book title / metadata / table of contents)
// ---------------------------------------------------------------------------------------------

/// The lightweight task a request belongs to (`_skip_thinking_env`), when its "skip thinking"
/// switch is on: the book title alone (`skip_book_title_thinking`), the metadata batch
/// (`skip_metadata_thinking`) or the batch header / TOC translation (`skip_toc_thinking`).
pub fn lightweight_context(cfg: &ConfigStore, stage: &str, tag: &str) -> Option<&'static str> {
    match stage {
        "metadata" if tag == "book_title" => cfg
            .get_bool_any(&["skip_book_title_thinking"], true)
            .then_some("BOOK_TITLE"),
        "metadata" => cfg
            .get_bool_any(&["skip_metadata_thinking"], true)
            .then_some("METADATA"),
        "headers" => cfg
            .get_bool_any(&["skip_toc_thinking"], false)
            .then_some("TOC"),
        _ => None,
    }
}

const GPT_EFFORT_MAP: [&str; 5] = ["none", "low", "medium", "high", "xhigh"];

/// `lightweight_thinking_level` (1-5), clamped like `_get_thinking_skip_values`.
pub fn lightweight_level(cfg: &ConfigStore) -> usize {
    let raw = cfg
        .get("lightweight_thinking_level")
        .ok()
        .flatten()
        .and_then(|v| as_number(&v))
        .unwrap_or(1.0);
    (raw.round() as i64).clamp(1, 5) as usize
}

fn gemini_generation(model_lc: &str) -> Option<u32> {
    let idx = model_lc.find("gemini-")?;
    model_lc[idx + 7..]
        .chars()
        .next()
        .and_then(|c| c.to_digit(10))
}

/// `(reasoning_effort, thinking_budget)` of a lightweight request: Gemini thinking off (Gemini 3+
/// cannot switch it off, so Flash thinks `minimal` and the others `low`; 2.5 Pro keeps the
/// smallest budget, 128), DeepSeek and Anthropic thinking off, GPT-style reasoning only above
/// level 1 with the slider's effort (2 low, 3 medium, 4 high, 5 xhigh).
pub fn lightweight_thinking(
    cfg: &ConfigStore,
    provider_id: &str,
    model: &str,
) -> (Option<String>, Option<u32>) {
    let level = lightweight_level(cfg);
    let gpt = || -> (Option<String>, Option<u32>) {
        if level > 1 {
            (Some(GPT_EFFORT_MAP[level - 1].to_string()), None)
        } else {
            (None, None)
        }
    };
    let model_lc = model.to_ascii_lowercase();
    match provider_id {
        "anthropic" | "authcd" | "deepseek" => (None, None),
        "gemini" | "authgem" => {
            if gemini_generation(&model_lc).map(|g| g >= 3).unwrap_or(false) {
                let level = if model_lc.contains("flash") { "minimal" } else { "low" };
                (Some(level.to_string()), None)
            } else if model_lc.contains("gemini-2.5-pro") {
                (None, Some(128))
            } else {
                (None, Some(0))
            }
        }
        "openai" | "openrouter" | "nvidia" | "authnd" | "literouter" | "authgpt" | "authgrok" => gpt(),
        _ => {
            if cfg.get_bool_any(&["pass_thinking_all_openai"], false) {
                gpt()
            } else {
                resolve_thinking_params(cfg, provider_id)
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Routing: custom prefixes, Force Native Anthropic, Anthropic base URL, Gemini endpoints
// ---------------------------------------------------------------------------------------------

/// What `route_request` changed. `base_url_override`: `Some(Some(url))` sets the request's base,
/// `Some(None)` drops the key's / global custom endpoint, `None` leaves it to the dispatcher.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Route {
    pub base_url_override: Option<Option<String>>,
    pub note: Option<String>,
}

/// One row of `custom_prefix_routes` (`_load_custom_prefix_routes`).
#[derive(Debug, Clone, PartialEq)]
pub struct PrefixRoute {
    pub prefix: String,
    pub routing: String,
    pub endpoint_type: String,
}

/// The Model Manager's custom prefixes, cleaned like `_load_custom_prefix_routes`: a prefix ends
/// with `/`, the base URL is http(s), duplicates are dropped, longest prefix first.
pub fn custom_prefix_routes(cfg: &ConfigStore) -> Vec<PrefixRoute> {
    let raw = cfg.get("custom_prefix_routes").ok().flatten();
    let raw = match raw {
        Some(Value::String(s)) => serde_json::from_str::<Value>(&s).unwrap_or(Value::Null),
        Some(v) => v,
        None => Value::Null,
    };
    let entries: Vec<(String, String, String)> = match raw {
        Value::Object(map) => map
            .into_iter()
            .map(|(k, v)| (k, v.as_str().unwrap_or_default().to_string(), String::new()))
            .collect(),
        Value::Array(items) => items
            .into_iter()
            .filter_map(|item| {
                let obj = item.as_object()?;
                let text = |keys: &[&str]| -> String {
                    keys.iter()
                        .find_map(|k| obj.get(*k).and_then(Value::as_str))
                        .unwrap_or_default()
                        .to_string()
                };
                Some((
                    text(&["prefix"]),
                    text(&["routing", "base_url"]),
                    text(&["endpoint_type", "type"]),
                ))
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut seen = std::collections::HashSet::new();
    let mut routes = Vec::new();
    for (prefix, routing, endpoint_type) in entries {
        let mut prefix = prefix.trim().replace('\\', "/");
        prefix = prefix.trim_start_matches('/').to_string();
        let routing = routing.trim().trim_end_matches('/').to_string();
        if prefix.is_empty() || routing.is_empty() {
            continue;
        }
        if !prefix.ends_with('/') {
            prefix.push('/');
        }
        let lc = routing.to_ascii_lowercase();
        if !(lc.starts_with("http://") || lc.starts_with("https://")) {
            continue;
        }
        if !seen.insert(prefix.to_ascii_lowercase()) {
            continue;
        }
        let mut endpoint_type = endpoint_type.trim().to_string();
        if let Some(rest) = endpoint_type.strip_prefix("{base_url}") {
            endpoint_type = rest.to_string();
        }
        if !endpoint_type.starts_with('/') || endpoint_type.chars().any(char::is_whitespace) {
            endpoint_type = "/chat/completions".into();
        }
        routes.push(PrefixRoute {
            prefix,
            routing,
            endpoint_type,
        });
    }
    routes.sort_by_key(|r| std::cmp::Reverse(r.prefix.len()));
    routes
}

/// The custom prefix a model spec starts with (`_get_custom_prefix_route_for_model`).
pub fn prefix_route_for(routes: &[PrefixRoute], spec: &str) -> Option<PrefixRoute> {
    let lc = spec.trim().to_ascii_lowercase();
    if lc.is_empty() {
        return None;
    }
    if let Some(rest) = lc.strip_prefix("authnan") {
        let digits = rest.chars().take_while(|c| c.is_ascii_digit()).count();
        if digits <= 4 && rest[digits..].starts_with('/') {
            return None;
        }
    }
    routes
        .iter()
        .find(|r| lc.starts_with(&r.prefix.to_ascii_lowercase()))
        .cloned()
}

/// The Anthropic base for a user URL (`_send_anthropic`): a trailing `/v1/messages`,
/// `/v1/chat/completions`, `/v1` or `/chat/completions` is removed and the adapter's `/v1` added.
pub fn anthropic_base(url: &str) -> Option<String> {
    let mut base = url.trim().trim_end_matches('/').to_string();
    if base.is_empty() {
        return None;
    }
    for suffix in ["/v1/messages", "/v1/chat/completions", "/v1", "/chat/completions"] {
        if base.ends_with(suffix) {
            base.truncate(base.len() - suffix.len());
            break;
        }
    }
    Some(format!("{base}/v1"))
}

fn global_custom_endpoint(cfg: &ConfigStore) -> Option<String> {
    if !cfg.get_bool_any(&["use_custom_openai_endpoint"], false) {
        return None;
    }
    cfg.get_str_any(&["openai_base_url", "custom_endpoint"])
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

fn make_openai_compatible(manifest: &mut ProviderManifest, base: &str) {
    manifest.adapter = AdapterKind::OpenaiCompatible;
    manifest.base_url = base.to_string();
    manifest.base_url_env.clear();
    manifest.base_url_setting.clear();
    manifest.model_wrap_prefix.clear();
    manifest.model_wrap_skip_prefix.clear();
    manifest.api_key_header = "Authorization".into();
    manifest.api_key_prefix = "Bearer ".into();
}

/// Routes PySide6 takes before it picks a handler: a Model Manager custom prefix
/// (`custom_prefix_routes`) sends the model to its own OpenAI-compatible base; Force Native
/// Anthropic (`force_native_anthropic`) sends a Claude model of another OpenAI-compatible
/// provider through the Anthropic Messages API; Anthropic honours `anthropic_base_url`; Gemini
/// ignores the custom OpenAI endpoint except for Gemma (`override_gemma_for_custom_endpoint`) and
/// may go through its OpenAI-compatible endpoint (`use_gemini_openai_endpoint`,
/// `gemini_openai_endpoint`; a bare host keeps the native API on that host).
pub fn route_request(
    cfg: &ConfigStore,
    spec: &str,
    manifest: &mut ProviderManifest,
    model: &mut String,
    key_endpoint: &str,
) -> Route {
    let key_endpoint = key_endpoint.trim();
    // 1. Custom prefixes (provider `custom_openai`).
    if let Some(route) = prefix_route_for(&custom_prefix_routes(cfg), spec) {
        if route.endpoint_type == "/chat/completions" {
            let rest = spec.trim()[route.prefix.len().min(spec.trim().len())..].trim().to_string();
            make_openai_compatible(manifest, &route.routing);
            manifest.id = "custom_openai".into();
            manifest.force_stream = false;
            manifest.supports_streaming = true;
            *model = rest;
            return Route {
                base_url_override: Some(Some(route.routing.clone())),
                note: Some(format!("Custom prefix '{}' -> {}", route.prefix, route.routing)),
            };
        }
    }
    // 2. Force Native Anthropic.
    if cfg.get_bool_any(&["force_native_anthropic"], false)
        && manifest.id != "anthropic"
        && manifest.adapter == AdapterKind::OpenaiCompatible
        && model.to_ascii_lowercase().contains("claude")
    {
        let base_src = if !key_endpoint.is_empty() {
            key_endpoint.to_string()
        } else if let Some(u) = cfg.get_str("anthropic_base_url").filter(|u| !u.trim().is_empty()) {
            u
        } else {
            manifest.effective_base_url()
        };
        let orig = model.clone();
        if model.contains('/') && !model.to_ascii_lowercase().starts_with("claude") {
            *model = model.split_once('/').map(|(_, r)| r.to_string()).unwrap_or_default();
        }
        manifest.adapter = AdapterKind::Anthropic;
        let base = anthropic_base(&base_src);
        return Route {
            base_url_override: Some(base),
            note: Some(format!("Force Native Anthropic: routing {orig} -> {model} to the Anthropic Messages API")),
        };
    }
    // 3. Anthropic base URL.
    if manifest.adapter == AdapterKind::Anthropic {
        let src = if !key_endpoint.is_empty() {
            Some(key_endpoint.to_string())
        } else {
            cfg.get_str("anthropic_base_url").filter(|u| !u.trim().is_empty())
        };
        if let Some(base) = src.as_deref().and_then(anthropic_base) {
            return Route {
                base_url_override: Some(Some(base)),
                note: None,
            };
        }
        return Route::default();
    }
    // 4. Gemini.
    if manifest.id == "gemini" && manifest.adapter == AdapterKind::Gemini {
        let model_lc = model.to_ascii_lowercase();
        let global_custom = global_custom_endpoint(cfg);
        if model_lc.starts_with("gemma")
            && cfg.get_bool_any(&["override_gemma_for_custom_endpoint"], true)
        {
            if let Some(url) = global_custom {
                make_openai_compatible(manifest, &url);
                return Route {
                    base_url_override: Some(Some(url.clone())),
                    note: Some(format!("Gemma via the custom OpenAI endpoint {url}")),
                };
            }
        }
        if cfg.get_bool_any(&["use_gemini_openai_endpoint"], false) {
            let endpoint = cfg
                .get_str("gemini_openai_endpoint")
                .unwrap_or_default()
                .trim()
                .trim_end_matches('/')
                .to_string();
            if !endpoint.is_empty() {
                let lc = endpoint.to_ascii_lowercase();
                if !lc.contains("://") && !lc.contains("/openai") {
                    // A bare host: Glossarion's transport to that host; the native API here.
                    let base = format!("https://{endpoint}/v1beta");
                    return Route {
                        base_url_override: Some(Some(base.clone())),
                        note: Some(format!("Gemini endpoint {base}")),
                    };
                }
                let mut url = if lc.contains("://") {
                    endpoint.clone()
                } else {
                    format!("https://{endpoint}")
                };
                if url.to_ascii_lowercase().ends_with("/chat/completions") {
                    url.truncate(url.len() - "/chat/completions".len());
                }
                make_openai_compatible(manifest, &url);
                return Route {
                    base_url_override: Some(Some(url.clone())),
                    note: Some(format!("Gemini via its OpenAI-compatible endpoint {url}")),
                };
            }
        }
        // Gemini models ignore the global and per-key custom OpenAI endpoints.
        return Route {
            base_url_override: Some(None),
            note: None,
        };
    }
    Route::default()
}

// ---------------------------------------------------------------------------------------------
// Pacing: thread submission delay, fallback key shuffle
// ---------------------------------------------------------------------------------------------

static SUBMISSION_SLOT: OnceLock<Mutex<Option<Instant>>> = OnceLock::new();

/// `thread_submission_delay` in seconds (Threading Delay; default 0.0001).
pub fn thread_submission_delay(cfg: &ConfigStore) -> Duration {
    let secs = cfg
        .get("thread_submission_delay")
        .ok()
        .flatten()
        .and_then(|v| as_number(&v))
        .unwrap_or(0.0001);
    if secs.is_finite() && secs > 0.0 {
        Duration::from_secs_f64(secs.min(3600.0))
    } else {
        Duration::ZERO
    }
}

/// Next submission slot for parallel calls: each one starts at least `delay` after the previous
/// one started (`_thread_submission_lock` / `_last_thread_submission_time`). Returns the wait.
pub fn reserve_submission_slot(delay: Duration) -> Duration {
    if delay.is_zero() {
        return Duration::ZERO;
    }
    let lock = SUBMISSION_SLOT.get_or_init(|| Mutex::new(None));
    let Ok(mut last) = lock.lock() else {
        return Duration::ZERO;
    };
    let now = Instant::now();
    let (wait, slot) = plan_submission(*last, now, delay);
    *last = Some(slot);
    wait
}

/// `(wait, reserved start)` for a call made at `now` after a call that started at `last`.
pub fn plan_submission(last: Option<Instant>, now: Instant, delay: Duration) -> (Duration, Instant) {
    match last {
        Some(prev) if prev + delay > now => {
            let slot = prev + delay;
            (slot - now, slot)
        }
        _ => (Duration::ZERO, now),
    }
}

static FALLBACK_SLOTS: OnceLock<Mutex<HashMap<(String, String), Instant>>> = OnceLock::new();

/// `fallback_key_shuffle`: a fallback key whose own API call delay has not passed is skipped for
/// the next key instead of being waited for. `Some(remaining)` when the key is still cooling,
/// otherwise the key's slot is claimed now and `None` comes back.
pub fn fallback_key_busy(api_key: &str, model: &str, delay: Duration) -> Option<Duration> {
    let lock = FALLBACK_SLOTS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = lock.lock().ok()?;
    let now = Instant::now();
    let id = (api_key.to_string(), model.to_string());
    if let Some(last) = map.get(&id) {
        let next = *last + delay;
        if next > now {
            return Some(next - now);
        }
    }
    map.insert(id, now);
    None
}

// ---------------------------------------------------------------------------------------------
// Streaming logs in batch mode
// ---------------------------------------------------------------------------------------------

/// Routes that always stream (AuthGPT, AuthGrok, AuthGem, AuthCD, AuthZA, Arena, Antigravity,
/// OcAgy): their batch logs follow `allow_authgpt_batch_stream_logs`.
const FORCED_STREAM_ROUTES: &[&str] = &[
    "authgpt", "authgrok", "authgem", "authcd", "authza", "autharena", "antigravity", "ocagy",
];

/// Whether streamed tokens are logged (`_stream_logging_enabled`): in batch translation only
/// with Allow Streaming Logs During Batch Mode, or for the forced-stream sign-in routes with
/// their own switch.
pub fn stream_logs_allowed(cfg: &ConfigStore, provider_id: &str) -> bool {
    let batch = cfg.get_bool_any(&["batch_translation"], true)
        && cfg.get_bool_any(&["enable_batch_translation"], true);
    if !batch {
        return true;
    }
    let base = provider_id.trim_end_matches(|c: char| c.is_ascii_digit());
    if FORCED_STREAM_ROUTES.contains(&base) {
        cfg.get_bool_any(&["allow_authgpt_batch_stream_logs"], true)
    } else {
        cfg.get_bool_any(&["allow_batch_stream_logs"], true)
    }
}

/// `missing_finish_as_prohibited`: an answer without a finish reason counts as blocked.
pub fn missing_finish_is_prohibited(cfg: &ConfigStore, finish_reason: Option<&str>) -> bool {
    finish_reason.map(str::trim).filter(|s| !s.is_empty()).is_none()
        && cfg.get_bool_any(
            &["missing_finish_as_prohibited", "unknown_finish_as_prohibited"],
            false,
        )
}

/// API Preflight (`api_queue`): how many chapters may prepare (source, glossary, prompt) ahead
/// of the busy API slots in aggressive batching; -1 = one per active call, 0 = none.
pub fn api_preflight(cfg: &ConfigStore, concurrency: usize) -> usize {
    let configured = cfg
        .get("api_queue")
        .ok()
        .flatten()
        .and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
        .unwrap_or(4);
    if configured < 0 {
        concurrency
    } else {
        configured as usize
    }
}

/// Glossarion's ordered batch dispatch (`_wait_for_ordered_request_dispatch`): each chapter's
/// first API call is released in reading order; one that waits longer than Dispatch Order
/// Timeout (`dispatch_order_timeout`, seconds) goes ahead anyway.
pub struct OrderedDispatch {
    timeout: Duration,
    state: Mutex<(usize, std::collections::HashSet<usize>)>,
    notify: tokio::sync::Notify,
}

impl OrderedDispatch {
    pub fn new(timeout: Duration) -> Self {
        Self {
            timeout,
            state: Mutex::new((0, Default::default())),
            notify: tokio::sync::Notify::new(),
        }
    }

    pub fn load(cfg: &ConfigStore) -> Self {
        let secs = cfg.get_f64_any(&["dispatch_order_timeout"], 3.0).clamp(0.0, 120.0);
        Self::new(Duration::from_secs_f64(secs))
    }

    /// Mark `order` as released (also for a chapter that ends without an API call).
    pub fn release(&self, order: usize) {
        if let Ok(mut st) = self.state.lock() {
            st.1.insert(order);
            st.0 = st.0.max(order + 1);
        }
        self.notify.notify_waiters();
    }

    /// Wait until it is `order`'s turn (or the timeout passes, or `stopped()`).
    pub async fn wait_turn(&self, order: usize, stopped: impl Fn() -> bool) {
        let deadline = Instant::now() + self.timeout;
        loop {
            let notified = self.notify.notified();
            {
                let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if st.1.contains(&order) || order < st.0 {
                    return;
                }
                if order == st.0 || Instant::now() >= deadline {
                    drop(st);
                    self.release(order);
                    return;
                }
            }
            if stopped() {
                return;
            }
            let wait = deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(100));
            tokio::select! {
                _ = notified => {}
                _ = tokio::time::sleep(wait) => {}
            }
        }
    }
}

/// The assistant prefill of a run. Glossarion's prefill dialog keeps `assistant_prompt` equal to
/// the text of the active profile (`active_assistant_prompt_profile` in
/// `assistant_prompt_profiles`) or of Default (`assistant_prompt_profile_default`); the run uses
/// the active profile's text, else `assistant_prompt`, else the Default text.
pub fn assistant_prefill(cfg: &ConfigStore) -> Option<String> {
    let active = cfg.get_str("active_assistant_prompt_profile").unwrap_or_default();
    let active = active.trim();
    let text = if !active.is_empty() && !active.eq_ignore_ascii_case("default") {
        cfg.get("assistant_prompt_profiles")
            .ok()
            .flatten()
            .and_then(|v| v.get(active).and_then(|t| t.as_str().map(str::to_string)))
    } else {
        None
    };
    let text = match text {
        Some(t) => t,
        None => match cfg.get_str_any(&["assistant_prompt", "assistant_prefill"]) {
            Some(t) => t,
            // An explicitly empty assistant_prompt means no prefill.
            None if cfg.get("assistant_prompt").ok().flatten().is_some() => String::new(),
            None => cfg.get_str("assistant_prompt_profile_default").unwrap_or_default(),
        },
    };
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use glossarion_providers::manifest::builtin_manifests;

    #[test]
    fn api_preflight_reads_api_queue() {
        let (_t, cfg) = cfg_with(&[]);
        assert_eq!(api_preflight(&cfg, 3), 4);
        let (_t, cfg) = cfg_with(&[("api_queue", json!(-1))]);
        assert_eq!(api_preflight(&cfg, 3), 3);
        let (_t, cfg) = cfg_with(&[("api_queue", json!("0"))]);
        assert_eq!(api_preflight(&cfg, 3), 0);
    }

    #[tokio::test]
    async fn ordered_dispatch_releases_in_reading_order_or_after_the_timeout() {
        let gate = std::sync::Arc::new(OrderedDispatch::new(Duration::from_millis(300)));
        let start = Instant::now();
        let g = gate.clone();
        let second = tokio::spawn(async move {
            g.wait_turn(1, || false).await;
            Instant::now()
        });
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(!second.is_finished(), "chapter 2 waits for chapter 1");
        gate.wait_turn(0, || false).await;
        let released = second.await.unwrap();
        assert!(released.duration_since(start) < Duration::from_millis(290));
        // Nobody holds turn 2..4: chapter 5 goes ahead after the timeout ...
        let t = Instant::now();
        gate.wait_turn(5, || false).await;
        assert!(t.elapsed() >= Duration::from_millis(250));
        // ... and the skipped turns no longer wait.
        let t = Instant::now();
        gate.wait_turn(3, || false).await;
        assert!(t.elapsed() < Duration::from_millis(100));
    }

    #[test]
    fn assistant_prefill_follows_the_active_profile() {
        let (_t, cfg) = cfg_with(&[]);
        assert_eq!(assistant_prefill(&cfg), None);
        let (_t, cfg) = cfg_with(&[("assistant_prompt_profile_default", json!("Default text"))]);
        assert_eq!(assistant_prefill(&cfg).as_deref(), Some("Default text"));
        let (_t, cfg) = cfg_with(&[
            ("assistant_prompt", json!("")),
            ("assistant_prompt_profile_default", json!("Default text")),
        ]);
        assert_eq!(assistant_prefill(&cfg), None);
        let (_t, cfg) = cfg_with(&[
            ("assistant_prompt", json!("Stale")),
            ("assistant_prompt_profiles", json!({"Novel": "Novel prefill"})),
            ("active_assistant_prompt_profile", json!("Novel")),
        ]);
        assert_eq!(assistant_prefill(&cfg).as_deref(), Some("Novel prefill"));
        let (_t, cfg) = cfg_with(&[
            ("assistant_prompt", json!("Live")),
            ("assistant_prompt_profiles", json!({"Novel": "Novel prefill"})),
            ("active_assistant_prompt_profile", json!("Gone")),
        ]);
        assert_eq!(assistant_prefill(&cfg).as_deref(), Some("Live"));
    }

    fn cfg_with(pairs: &[(&str, Value)]) -> (tempfile::TempDir, ConfigStore) {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open(&tmp.path().join("cfg.db")).unwrap();
        let cfg = ConfigStore::new(db);
        let mut up = Map::new();
        for (k, v) in pairs {
            up.insert((*k).to_string(), v.clone());
        }
        if !up.is_empty() {
            cfg.patch(&up).unwrap();
        }
        (tmp, cfg)
    }

    fn manifest(id: &str) -> ProviderManifest {
        builtin_manifests().into_iter().find(|m| m.id == id).unwrap()
    }

    #[test]
    fn min_p_needs_anti_duplicate_and_a_provider_that_takes_it() {
        let (_t, cfg) = cfg_with(&[("min_p", json!(0.05))]);
        assert_eq!(min_p_for(&cfg, "translate", "openrouter", false), None);
        let (_t, cfg) = cfg_with(&[("enable_anti_duplicate", json!(true)), ("min_p", json!(0.05))]);
        assert_eq!(min_p_for(&cfg, "translate", "openrouter", false), Some(0.05));
        assert_eq!(min_p_for(&cfg, "translate", "openai", false), None);
        assert_eq!(min_p_for(&cfg, "translate", "openai", true), Some(0.05));
        let (_t, cfg) = cfg_with(&[
            ("enable_anti_duplicate", json!(true)),
            ("min_p", json!(3.0)),
            ("bypass_min_p_allowlist", json!(true)),
        ]);
        assert_eq!(min_p_for(&cfg, "translate", "openai", false), Some(1.0));
        // The translation values never reach glossary requests (GLOSSARY_<KEY> only).
        assert_eq!(min_p_for(&cfg, "glossary", "openai", false), None);
        let req = CompletionRequest::default();
        assert_eq!(anti_duplicate_snapshot(&cfg, "glossary", &req)["enabled"], json!(false));
        let (_t, cfg) = cfg_with(&[
            ("glossary_enable_anti_duplicate", json!(true)),
            ("min_p", json!(0.2)),
            ("top_k", json!(40)),
        ]);
        assert_eq!(min_p_for(&cfg, "glossary", "openrouter", false), None);
        let snap = anti_duplicate_snapshot(&cfg, "glossary", &req);
        assert!(snap["settings"].get("top_k").is_none());
        let (_t, cfg) = cfg_with(&[
            ("glossary_enable_anti_duplicate", json!(true)),
            ("glossary_min_p", json!(0.1)),
            ("glossary_bypass_min_p_allowlist", json!(true)),
        ]);
        assert_eq!(min_p_for(&cfg, "glossary", "gemini", false), Some(0.1));
        assert_eq!(min_p_for(&cfg, "translate", "gemini", false), None);
    }

    #[test]
    fn snapshot_records_candidate_count_and_stop_sequences() {
        let (_t, cfg) = cfg_with(&[
            ("enable_anti_duplicate", json!(true)),
            ("candidate_count", json!(3)),
            ("custom_stop_sequences", json!("END")),
            ("top_p", json!(1.0)),
        ]);
        let req = CompletionRequest {
            top_p: Some(0.9),
            ..Default::default()
        };
        let snap = anti_duplicate_snapshot(&cfg, "translate", &req);
        assert_eq!(snap["section"], "translation");
        assert_eq!(snap["settings"]["candidate_count"], 3);
        assert_eq!(snap["settings"]["custom_stop_sequences"], "END");
        assert!(snap["settings"].get("top_p").is_none());
        assert!(snap["sent"].get("top_p").is_some());
        let (_t, cfg) = cfg_with(&[]);
        assert_eq!(
            anti_duplicate_snapshot(&cfg, "glossary", &req),
            json!({"section": "glossary", "enabled": false})
        );
    }

    #[test]
    fn service_tier_follows_selected_service_tier() {
        let (_t, cfg) = cfg_with(&[("gemini_service_tier", json!("fast"))]);
        assert_eq!(
            service_tier_for(&cfg, "gemini", AdapterKind::Gemini, "gemini-3-pro"),
            Some(("serviceTier", "priority".into()))
        );
        assert_eq!(
            service_tier_for(&cfg, "openai", AdapterKind::OpenaiCompatible, "gpt-5"),
            Some(("service_tier", "priority".into()))
        );
        assert_eq!(
            service_tier_for(&cfg, "openrouter", AdapterKind::OpenaiCompatible, "anthropic/claude"),
            None
        );
        assert_eq!(
            service_tier_for(&cfg, "openrouter", AdapterKind::OpenaiCompatible, "openai/gpt-5"),
            Some(("service_tier", "priority".into()))
        );
        assert_eq!(service_tier_for(&cfg, "deepseek", AdapterKind::OpenaiCompatible, "x"), None);
        let (_t, cfg) = cfg_with(&[("gemini_service_tier", json!("standard"))]);
        assert_eq!(
            service_tier_for(&cfg, "nanogpt", AdapterKind::OpenaiCompatible, "gemini-2.5-pro"),
            Some(("service_tier", "default".into()))
        );
        let (_t, cfg) = cfg_with(&[
            ("gemini_service_tier", json!("flex")),
            ("force_service_tier_unknown_routes", json!(true)),
        ]);
        assert_eq!(
            service_tier_for(&cfg, "deepseek", AdapterKind::OpenaiCompatible, "x"),
            Some(("service_tier", "flex".into()))
        );
        let (_t, cfg) = cfg_with(&[]);
        assert_eq!(service_tier_for(&cfg, "openai", AdapterKind::OpenaiCompatible, "gpt-5"), None);
    }

    #[test]
    fn system_prompt_moves_in_front_of_the_first_user_message() {
        let mut req = CompletionRequest {
            system_prompt: "Rules".into(),
            messages: vec![
                ChatMessage { role: "assistant".into(), content: "prev".into() },
                ChatMessage { role: "user".into(), content: "Text".into() },
            ],
            ..Default::default()
        };
        merge_system_into_user(&mut req);
        assert!(req.system_prompt.is_empty());
        assert_eq!(req.messages[1].content, "Rules\nText");
        let mut req = CompletionRequest {
            system_prompt: "Only".into(),
            ..Default::default()
        };
        merge_system_into_user(&mut req);
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].role, "user");
        assert_eq!(req.messages[0].content, "Only\n");
    }

    #[test]
    fn lightweight_thinking_follows_the_slider() {
        let (_t, cfg) = cfg_with(&[]);
        assert_eq!(lightweight_context(&cfg, "metadata", "book_title"), Some("BOOK_TITLE"));
        assert_eq!(lightweight_context(&cfg, "metadata", "metadata"), Some("METADATA"));
        assert_eq!(lightweight_context(&cfg, "headers", "Headers 1/1"), None);
        assert_eq!(lightweight_context(&cfg, "translate", "x"), None);
        assert_eq!(lightweight_thinking(&cfg, "openai", "gpt-5"), (None, None));
        assert_eq!(lightweight_thinking(&cfg, "anthropic", "claude"), (None, None));
        assert_eq!(
            lightweight_thinking(&cfg, "gemini", "gemini-3-flash-preview"),
            (Some("minimal".into()), None)
        );
        assert_eq!(
            lightweight_thinking(&cfg, "gemini", "gemini-3-pro-preview"),
            (Some("low".into()), None)
        );
        assert_eq!(lightweight_thinking(&cfg, "gemini", "gemini-2.5-pro"), (None, Some(128)));
        assert_eq!(lightweight_thinking(&cfg, "gemini", "gemini-2.5-flash"), (None, Some(0)));
        let (_t, cfg) = cfg_with(&[
            ("skip_toc_thinking", json!(true)),
            ("skip_book_title_thinking", json!(false)),
            ("lightweight_thinking_level", json!(5)),
        ]);
        assert_eq!(lightweight_context(&cfg, "headers", "Headers 1/1"), Some("TOC"));
        assert_eq!(lightweight_context(&cfg, "metadata", "book_title"), None);
        assert_eq!(lightweight_thinking(&cfg, "openai", "gpt-5"), (Some("xhigh".into()), None));
        assert_eq!(lightweight_thinking(&cfg, "deepseek", "deepseek-chat"), (None, None));
    }

    #[test]
    fn prefix_routes_are_cleaned_and_matched_longest_first() {
        let (_t, cfg) = cfg_with(&[(
            "custom_prefix_routes",
            json!([
                {"prefix": "my", "routing": "https://a.example/v1/", "endpoint_type": "/chat/completions"},
                {"prefix": "my/deep", "routing": "https://b.example/v1"},
                {"prefix": "bad", "routing": "ftp://x"},
                {"prefix": "MY/", "routing": "https://dup.example"}
            ]),
        )]);
        let routes = custom_prefix_routes(&cfg);
        assert_eq!(routes.len(), 2);
        assert_eq!(routes[0].prefix, "my/deep/");
        assert_eq!(prefix_route_for(&routes, "my/deep/model").unwrap().routing, "https://b.example/v1");
        assert_eq!(prefix_route_for(&routes, "my/model").unwrap().routing, "https://a.example/v1");
        assert!(prefix_route_for(&routes, "other/model").is_none());

        let mut m = manifest("openai");
        let mut model = "x".to_string();
        let route = route_request(&cfg, "my/llama-3", &mut m, &mut model, "");
        assert_eq!(m.id, "custom_openai");
        assert_eq!(model, "llama-3");
        assert_eq!(route.base_url_override, Some(Some("https://a.example/v1".into())));
    }

    #[test]
    fn anthropic_routes_follow_base_url_and_force_native() {
        assert_eq!(anthropic_base("https://p.example/v1/messages"), Some("https://p.example/v1".into()));
        assert_eq!(anthropic_base("https://p.example/"), Some("https://p.example/v1".into()));
        let (_t, cfg) = cfg_with(&[("anthropic_base_url", json!("https://proxy.example/v1"))]);
        let mut m = manifest("anthropic");
        let mut model = "claude-sonnet-4".to_string();
        let r = route_request(&cfg, "claude-sonnet-4", &mut m, &mut model, "");
        assert_eq!(r.base_url_override, Some(Some("https://proxy.example/v1".into())));

        let (_t, cfg) = cfg_with(&[("force_native_anthropic", json!(true))]);
        let mut m = manifest("openrouter");
        let mut model = "anthropic/claude-sonnet-4".to_string();
        let r = route_request(&cfg, "or/anthropic/claude-sonnet-4", &mut m, &mut model, "");
        assert_eq!(m.adapter, AdapterKind::Anthropic);
        assert_eq!(model, "claude-sonnet-4");
        assert!(r.base_url_override.unwrap().unwrap().ends_with("/v1"));
    }

    #[test]
    fn gemini_routes_follow_the_endpoint_settings() {
        let (_t, cfg) = cfg_with(&[
            ("use_custom_openai_endpoint", json!(true)),
            ("openai_base_url", json!("http://localhost:8000/v1")),
        ]);
        let mut m = manifest("gemini");
        let mut model = "gemini-2.5-flash".to_string();
        let r = route_request(&cfg, "gemini-2.5-flash", &mut m, &mut model, "http://localhost:8000/v1");
        assert_eq!(r.base_url_override, Some(None));
        assert_eq!(m.adapter, AdapterKind::Gemini);
        let mut model = "gemma-3-27b".to_string();
        let r = route_request(&cfg, "gemma-3-27b", &mut m, &mut model, "");
        assert_eq!(m.adapter, AdapterKind::OpenaiCompatible);
        assert_eq!(r.base_url_override, Some(Some("http://localhost:8000/v1".into())));

        let (_t, cfg) = cfg_with(&[
            ("use_gemini_openai_endpoint", json!(true)),
            ("gemini_openai_endpoint", json!("generativelanguage.googleapis.com")),
        ]);
        let mut m = manifest("gemini");
        let mut model = "gemini-2.5-flash".to_string();
        let r = route_request(&cfg, "gemini-2.5-flash", &mut m, &mut model, "");
        assert_eq!(m.adapter, AdapterKind::Gemini);
        assert_eq!(
            r.base_url_override,
            Some(Some("https://generativelanguage.googleapis.com/v1beta".into()))
        );
        let (_t, cfg) = cfg_with(&[
            ("use_gemini_openai_endpoint", json!(true)),
            ("gemini_openai_endpoint", json!("https://generativelanguage.googleapis.com/v1beta/openai/")),
        ]);
        let mut m = manifest("gemini");
        let r = route_request(&cfg, "gemini-2.5-flash", &mut m, &mut model, "");
        assert_eq!(m.adapter, AdapterKind::OpenaiCompatible);
        assert_eq!(
            r.base_url_override,
            Some(Some("https://generativelanguage.googleapis.com/v1beta/openai".into()))
        );
    }

    #[test]
    fn submission_slots_space_out_calls() {
        let t0 = Instant::now();
        let d = Duration::from_millis(500);
        assert_eq!(plan_submission(None, t0, d), (Duration::ZERO, t0));
        let (wait, slot) = plan_submission(Some(t0), t0 + Duration::from_millis(100), d);
        assert_eq!(wait, Duration::from_millis(400));
        assert_eq!(slot, t0 + d);
        let later = t0 + Duration::from_secs(2);
        assert_eq!(plan_submission(Some(t0), later, d), (Duration::ZERO, later));
        let (_t, cfg) = cfg_with(&[("thread_submission_delay", json!("0.25"))]);
        assert_eq!(thread_submission_delay(&cfg), Duration::from_millis(250));
    }

    #[test]
    fn fallback_shuffle_skips_a_key_on_its_delay() {
        let d = Duration::from_secs(30);
        assert_eq!(fallback_key_busy("k-shuffle-test", "m", d), None);
        assert!(fallback_key_busy("k-shuffle-test", "m", d).is_some());
        assert_eq!(fallback_key_busy("k-shuffle-test", "other", d), None);
    }

    #[test]
    fn batch_stream_logs_and_missing_finish() {
        // both switches are on when nothing is saved (PySide6 default)
        let (_t, cfg) = cfg_with(&[]);
        assert!(stream_logs_allowed(&cfg, "openai"));
        assert!(stream_logs_allowed(&cfg, "authgpt2"));
        let (_t, cfg) = cfg_with(&[("allow_batch_stream_logs", json!(false)), ("allow_authgpt_batch_stream_logs", json!(false))]);
        assert!(!stream_logs_allowed(&cfg, "openai"));
        assert!(!stream_logs_allowed(&cfg, "authgpt2"));
        let (_t, cfg) = cfg_with(&[("allow_batch_stream_logs", json!(true)), ("allow_authgpt_batch_stream_logs", json!(false))]);
        assert!(stream_logs_allowed(&cfg, "openai"));
        assert!(!stream_logs_allowed(&cfg, "authgem"));
        let (_t, cfg) = cfg_with(&[("allow_authgpt_batch_stream_logs", json!(true))]);
        assert!(stream_logs_allowed(&cfg, "authgem"));
        let (_t, cfg) = cfg_with(&[("batch_translation", json!(false))]);
        assert!(stream_logs_allowed(&cfg, "openai"));
        assert!(!missing_finish_is_prohibited(&cfg, None));
        let (_t, cfg) = cfg_with(&[("missing_finish_as_prohibited", json!(true))]);
        assert!(missing_finish_is_prohibited(&cfg, None));
        assert!(missing_finish_is_prohibited(&cfg, Some(" ")));
        assert!(!missing_finish_is_prohibited(&cfg, Some("stop")));
    }
}
