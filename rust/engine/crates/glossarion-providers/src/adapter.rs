use crate::manifest::{AdapterKind, ProviderManifest};
use crate::stream_guards::{
    extract_thinking_and_content, parse_retry_after, InlineThinkParser, RepetitionWatch,
};
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub enum StreamDelta {
    Content(String),
    Thinking(String),
    Status(String),
}

pub type StreamCallback = Arc<dyn Fn(StreamDelta) + Send + Sync>;

/// An inline image attached to the last user message of a request (vision / OCR calls).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageAttachment {
    /// MIME type, e.g. `image/png`.
    pub mime: String,
    /// Standard base64 of the encoded image bytes (no `data:` prefix).
    pub data_b64: String,
}

impl ImageAttachment {
    pub fn data_uri(&self) -> String {
        format!("data:{};base64,{}", self.mime, self.data_b64)
    }
}

/// Index of the last `user` message in the request, if any.
fn last_user_index(msgs: &[Value]) -> Option<usize> {
    msgs.iter()
        .rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
}

/// OpenAI-style: turn the last user message into `[text, image_url...]` parts.
pub(crate) fn attach_images_openai(msgs: &mut [Value], images: &[ImageAttachment]) {
    if images.is_empty() {
        return;
    }
    let Some(idx) = last_user_index(msgs) else {
        return;
    };
    let text = msgs[idx]
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    // an image-only message (Python's single-request image chunks) has no text part
    let mut parts = if text.is_empty() { Vec::new() } else { vec![json!({ "type": "text", "text": text })] };
    for img in images {
        parts.push(json!({ "type": "image_url", "image_url": { "url": img.data_uri() } }));
    }
    msgs[idx]["content"] = Value::Array(parts);
}

/// Anthropic-style: image blocks go before the text of the last user message.
pub(crate) fn attach_images_anthropic(msgs: &mut [Value], images: &[ImageAttachment]) {
    if images.is_empty() {
        return;
    }
    let Some(idx) = last_user_index(msgs) else {
        return;
    };
    let text = msgs[idx]
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let mut parts: Vec<Value> = images
        .iter()
        .map(|img| {
            json!({
                "type": "image",
                "source": { "type": "base64", "media_type": img.mime, "data": img.data_b64 }
            })
        })
        .collect();
    if !text.is_empty() {
        parts.push(json!({ "type": "text", "text": text }));
    }
    msgs[idx]["content"] = Value::Array(parts);
}

/// Gemini-style: `inline_data` parts appended to the last user content.
pub(crate) fn attach_images_gemini(contents: &mut [Value], images: &[ImageAttachment]) {
    if images.is_empty() {
        return;
    }
    let Some(idx) = last_user_index(contents) else {
        return;
    };
    if let Some(parts) = contents[idx].get_mut("parts").and_then(|p| p.as_array_mut()) {
        for img in images {
            parts.push(json!({ "inline_data": { "mime_type": img.mime, "data": img.data_b64 } }));
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CompletionRequest {
    /// Images attached to the last user message (vision / OCR). Empty for text requests.
    pub images: Vec<ImageAttachment>,
    pub model: String,
    pub api_key: String,
    pub base_url_override: Option<String>,
    pub system_prompt: String,
    pub messages: Vec<ChatMessage>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub max_tokens: Option<u32>,
    pub reasoning_effort: Option<String>,
    pub thinking_budget: Option<u32>,
    pub logit_bias: Option<Map<String, Value>>,
    pub assistant_prefill: Option<String>,
    pub stream: bool,
    pub stop_sequences: Option<Vec<String>>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub extra_params: Option<Map<String, Value>>,
    pub read_timeout_secs: Option<u64>,
    pub enable_repetition_watch: bool,
    /// Provider-specific settings from the app settings (`azure_api_version`,
    /// `vertex_ai_location`, `google_cloud_credentials`, `replicate_api_key` ...), by taxonomy key.
    pub provider_settings: std::collections::BTreeMap<String, String>,
}

impl CompletionRequest {
    /// A provider setting, then the environment variable Glossarion reads for it, else `default`.
    pub fn setting(&self, key: &str, env: &str, default: &str) -> String {
        if let Some(v) = self.provider_settings.get(key).map(|v| v.trim()).filter(|v| !v.is_empty()) {
            return v.to_string();
        }
        if !env.is_empty() {
            if let Ok(v) = std::env::var(env) {
                if !v.trim().is_empty() {
                    return v.trim().to_string();
                }
            }
        }
        default.to_string()
    }

    /// Seconds an answer may repeat the same text before Forced Truncation stops it
    /// (`forced_truncation_seconds`, Glossarion's `FORCED_TRUNCATION_SECONDS`, default 3).
    pub fn forced_truncation_secs(&self) -> f64 {
        self.setting("forced_truncation_seconds", "FORCED_TRUNCATION_SECONDS", "3")
            .parse::<f64>()
            .ok()
            .filter(|s| s.is_finite() && *s >= 0.0)
            .unwrap_or(3.0)
    }
}

/// Reserved top-level keys that per-key `request_parameters` must never overwrite.
const RESERVED_REQUEST_PARAMS: &[&str] = &[
    "model",
    "messages",
    "contents",
    "system",
    "systemInstruction",
    "stream",
    "stream_options",
    "api_key",
    "authorization",
];

/// The names a key's custom request parameters may give the Gemini thinking config.
const GEMINI_THINKING_PARAMS: [&str; 2] = ["thinking_config", "thinkingConfig"];

/// `generationConfig.thinkingConfig` of a Gemini request: the key's own `thinking_config` custom
/// parameter when it has one, else the request's thinking level (Gemini 3 and later, as the model
/// accepts it) or thinking budget (older models). The effort `off` sends what turns thinking off, or
/// the least the model takes ([`crate::long_decode::thinking_off`]). None sends no thinking settings.
pub fn gemini_thinking_config(req: &CompletionRequest) -> Option<Value> {
    let mut cfg = Map::new();
    let own = GEMINI_THINKING_PARAMS
        .iter()
        .find_map(|name| req.extra_params.as_ref()?.get(*name)?.as_object())
        .filter(|own| !own.is_empty());
    let effort = req.reasoning_effort.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let off = effort.is_some_and(|s| matches!(s.to_ascii_lowercase().as_str(), "off" | "none"));
    let (level, budget) = match req.thinking_budget {
        None if off => crate::long_decode::thinking_off(&req.model),
        budget => (effort.filter(|_| !off).map(String::from), budget),
    };
    if let Some(own) = own {
        for (name, value) in own {
            let name = match name.as_str() {
                "thinking_level" => "thinkingLevel",
                "thinking_budget" => "thinkingBudget",
                "include_thoughts" => "includeThoughts",
                other => other,
            };
            cfg.insert(name.into(), value.clone());
        }
    } else if let (true, Some(level)) = (crate::long_decode::uses_thinking_level(&req.model), level.as_deref()) {
        // Sending both `thinkingLevel` and `thinkingBudget` is rejected.
        let level = crate::long_decode::thinking_level(&req.model, level);
        cfg.insert("thinkingLevel".into(), json!(level.to_ascii_uppercase()));
    } else if let Some(budget) = budget {
        cfg.insert("thinkingBudget".into(), json!(budget));
    } else if level.is_some() && crate::long_decode::thinks_by_budget(&req.model) {
        // Gemini 2.5 rejects a thinking level: -1 lets the model choose (`thinking_budget` -1).
        cfg.insert("thinkingBudget".into(), json!(-1));
    }
    if cfg.is_empty() {
        return None;
    }
    if !cfg.contains_key("includeThoughts") {
        // Include Model Reasoning Metadata (`enable_thoughts`) or streamed thinking logs; the
        // dispatcher passes the result as `gemini_include_thoughts`.
        // A budget of 0 leaves no thoughts to include.
        let thinks = cfg.get("thinkingBudget").and_then(Value::as_i64) != Some(0);
        let include = thinks && req.setting("gemini_include_thoughts", "", "1") != "0";
        cfg.insert("includeThoughts".into(), json!(include));
    }
    Some(Value::Object(cfg))
}

/// `effort_change_note`: what a request's log line adds after the thinking level or effort it sends,
/// when that is not the one that is set: `, lowered from xhigh` / `, raised from minimal`; empty when
/// they are the same.
pub fn effort_change_note(configured: &str, sent: &str) -> String {
    const ORDER: [&str; 8] = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"];
    let rank = |effort: &str| match effort {
        "off" => Some(0),
        "heavy" => rank_of(&ORDER, "max"),
        other => rank_of(&ORDER, other),
    };
    let (configured, sent) = (configured.trim().to_ascii_lowercase(), sent.trim().to_ascii_lowercase());
    if configured.is_empty() || configured == sent {
        return String::new();
    }
    match (rank(&configured), rank(&sent)) {
        (Some(before), Some(after)) if before == after => String::new(),
        (Some(before), Some(after)) if after < before => format!(", lowered from {configured}"),
        (Some(_), Some(_)) => format!(", raised from {configured}"),
        _ => format!(", instead of {configured}"),
    }
}

fn rank_of(order: &[&str], effort: &str) -> Option<usize> {
    order.iter().position(|known| *known == effort)
}

/// DeepSeek "Use Responses API" (`deepseek_use_responses_api`).
fn deepseek_uses_responses(manifest: &ProviderManifest, req: &CompletionRequest) -> bool {
    manifest.id == "deepseek"
        && req.setting("deepseek_use_responses_api", "DEEPSEEK_USE_RESPONSES_API", "0") == "1"
}

/// DeepSeek's Responses `reasoning.effort` (none / low / high / max) for the effort that is set.
fn deepseek_responses_effort(requested: Option<&str>) -> &'static str {
    match requested.map(|e| e.trim().to_ascii_lowercase()).as_deref() {
        Some("none") => "none",
        Some("low" | "medium") => "low",
        Some("max" | "heavy") => "max",
        _ => "high",
    }
}

/// The thinking a request really sends, for its log line.
#[derive(Debug, Default, PartialEq)]
pub struct SentThinking {
    pub effort: Option<String>,
    pub budget: Option<i64>,
    /// [`effort_change_note`] of the level that is set, when the model or route does not take that one.
    pub note: String,
}

/// What `manifest`'s adapter sends for the thinking settings of `req`.
pub fn sent_thinking(manifest: &ProviderManifest, req: &CompletionRequest) -> SentThinking {
    let requested = req.reasoning_effort.as_deref().map(str::trim).filter(|e| !e.is_empty());
    let configured = requested.unwrap_or("off");
    let level = |configured: &str, sent: &str| SentThinking {
        effort: Some(sent.to_string()),
        budget: None,
        note: effort_change_note(configured, sent),
    };
    match manifest.adapter {
        AdapterKind::Gemini | AdapterKind::AuthGemVertex | AdapterKind::Vertex
            if req.model.to_ascii_lowercase().contains("gemini") =>
        {
            let cfg = gemini_thinking_config(req).unwrap_or_default();
            let effort = cfg["thinkingLevel"].as_str().map(str::to_ascii_lowercase);
            // a key's own thinking config is what was set for it
            let own = req
                .extra_params
                .as_ref()
                .is_some_and(|extra| GEMINI_THINKING_PARAMS.iter().any(|name| extra.contains_key(*name)));
            let note = match &effort {
                Some(sent) if !own => effort_change_note(configured, sent),
                _ => String::new(),
            };
            SentThinking { effort, budget: cfg["thinkingBudget"].as_i64(), note }
        }
        AdapterKind::AuthGem => {
            let configured = if req.thinking_budget == Some(0) { "off" } else { configured };
            level(configured, crate::adapter_authgem::web_thinking_level(req))
        }
        AdapterKind::AuthGrok => level(configured, crate::adapter_authgrok::grok_effort(requested, &req.model)),
        _ if deepseek_uses_responses(manifest, req) => level(configured, deepseek_responses_effort(requested)),
        _ => SentThinking {
            effort: req.reasoning_effort.clone(),
            budget: req.thinking_budget.map(i64::from),
            note: String::new(),
        },
    }
}

fn merge_extra_params(body: &mut Value, extra: Option<&Map<String, Value>>) {
    let Some(extra_map) = extra else {
        return;
    };
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    for (k, v) in extra_map {
        if RESERVED_REQUEST_PARAMS
            .iter()
            .any(|r| r.eq_ignore_ascii_case(k))
        {
            continue;
        }
        obj.insert(k.clone(), v.clone());
    }
}

/// Adjustable Gemini harm categories in Glossarion's send order (`GEMINI_SAFETY_CATEGORIES`,
/// `src/gemini_policy.py`). The bool marks the ones google-genai documents as Vertex AI only.
const GEMINI_SAFETY_CATEGORIES: &[(&str, bool)] = &[
    ("HARM_CATEGORY_HATE_SPEECH", false),
    ("HARM_CATEGORY_DANGEROUS_CONTENT", false),
    ("HARM_CATEGORY_SEXUALLY_EXPLICIT", false),
    ("HARM_CATEGORY_HARASSMENT", false),
    ("HARM_CATEGORY_CIVIC_INTEGRITY", false),
    ("HARM_CATEGORY_JAILBREAK", true),
];
const GEMINI_SAFETY_THRESHOLDS: &[&str] = &[
    "OFF",
    "BLOCK_NONE",
    "BLOCK_ONLY_HIGH",
    "BLOCK_MEDIUM_AND_ABOVE",
    "BLOCK_LOW_AND_ABOVE",
];

fn setting_flag(req: &CompletionRequest, key: &str, default: bool) -> bool {
    match req.provider_settings.get(key).map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "1" | "true" | "yes" | "on") => true,
        Some(v) if matches!(v.as_str(), "0" | "false" | "no" | "off") => false,
        _ => default,
    }
}

/// `[(category, threshold)]` the way `gemini_safety_thresholds` builds it: each category's own
/// threshold from `gemini_safety_category_thresholds` (JSON object), else `gemini_safety_threshold`
/// (taxonomy default `BLOCK_NONE`), else `OFF`. `vertex` keeps the Vertex-only categories.
pub fn gemini_safety_pairs(req: &CompletionRequest, vertex: bool) -> Vec<(&'static str, String)> {
    let mut base = req
        .provider_settings
        .get("gemini_safety_threshold")
        .map(|v| v.trim().to_ascii_uppercase())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "BLOCK_NONE".into());
    if !GEMINI_SAFETY_THRESHOLDS.contains(&base.as_str()) {
        base = "OFF".into();
    }
    let overrides: Map<String, Value> = req
        .provider_settings
        .get("gemini_safety_category_thresholds")
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    GEMINI_SAFETY_CATEGORIES
        .iter()
        .filter(|(_, vertex_only)| vertex || !vertex_only)
        .map(|(cat, _)| {
            let own = overrides
                .get(*cat)
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_ascii_uppercase())
                .filter(|s| GEMINI_SAFETY_THRESHOLDS.contains(&s.as_str()));
            (*cat, own.unwrap_or_else(|| base.clone()))
        })
        .collect()
}

/// The `safetySettings` of a Gemini request: `None` (Gemini's own defaults) unless
/// `disable_gemini_safety` is on (taxonomy default on, as before this setting was read).
pub fn gemini_safety_settings(req: &CompletionRequest, vertex: bool) -> Option<Value> {
    if !setting_flag(req, "disable_gemini_safety", true) {
        return None;
    }
    Some(Value::Array(
        gemini_safety_pairs(req, vertex)
            .into_iter()
            .map(|(cat, thr)| json!({ "category": cat, "threshold": thr }))
            .collect(),
    ))
}

/// OpenRouter's `provider` body for `openrouter_preferred_provider` (`_openrouter_provider_routing`):
/// none for `Auto`, a tier slug (`…/flex`, `…/priority`) pinned without fallbacks, else an order.
pub fn openrouter_provider_routing(preferred: &str) -> Option<Value> {
    let preferred = preferred.trim();
    if preferred.is_empty() || preferred == "Auto" {
        return None;
    }
    let lc = preferred.to_ascii_lowercase();
    if lc.ends_with("/flex") || lc.ends_with("/priority") {
        Some(json!({ "only": [preferred], "allow_fallbacks": false }))
    } else {
        Some(json!({ "order": [preferred] }))
    }
}

/// Safe, case-insensitive thinking tag + markdown fence stripper (never truncates unclosed tags).
pub fn strip_thinking_tags(raw: &str) -> String {
    extract_thinking_and_content(raw).0
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub text: String,
    #[serde(default)]
    pub thinking_text: String,
    #[serde(default)]
    pub raw_text: String,
    pub model: String,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    #[serde(default)]
    pub reasoning_tokens: Option<u64>,
    #[serde(default)]
    pub cached_tokens: Option<u64>,
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub ttft_ms: Option<u64>,
    #[serde(default)]
    pub was_streamed: bool,
    #[serde(default)]
    pub forced_truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub provider: String,
    pub polled: bool,
}

#[async_trait]
pub trait ModelProvider: Send + Sync {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse>;

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        _on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        self.complete(req).await
    }

    /// Make sure the account of a sign-in route is signed in, before anything is queued or sent. With
    /// `interactive` a missing login opens the browser and waits for it (`auth::sign_in`); without
    /// it, or on a failed sign-in, the error is a `SignInError`. Any Stop, graceful too, ends it.
    async fn sign_in(&self, _req: &CompletionRequest, _interactive: bool, _on_delta: Option<StreamCallback>) -> Result<()> {
        Ok(())
    }

    /// Setup before anything is sent (a local proxy start). The dispatcher runs it
    /// ahead of `complete_stream`, and any Stop, graceful too, ends it: the request is not in
    /// flight yet. `complete_stream` must still work without it (it is quick once done).
    async fn prepare(&self, _req: &CompletionRequest, _on_delta: Option<StreamCallback>) -> Result<()> {
        Ok(())
    }

    async fn list_models(
        &self,
        api_key: &str,
        base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>>;
}

static SHARED_HTTP_CLIENT: OnceLock<Mutex<Option<(HttpClientKey, Client)>>> = OnceLock::new();
static SHARED_AUTH_CLIENT: OnceLock<Client> = OnceLock::new();
static TEMP_REJECTED_MODELS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

fn temp_rejected_cache() -> &'static Mutex<HashSet<String>> {
    TEMP_REJECTED_MODELS.get_or_init(|| Mutex::new(HashSet::new()))
}

fn is_temp_rejected(model: &str) -> bool {
    let lc = model.to_ascii_lowercase();
    // Known models that reject temperature/top_p (Legacy temperature_compatibility.py)
    if lc.starts_with("o1")
        || lc.starts_with("o3")
        || lc.starts_with("o4")
        || lc.starts_with("gpt-5")
        || lc.contains("claude-opus-4-7")
        || lc.contains("claude-opus-4.7")
        || lc.contains("claude-opus-4-8")
        || lc.contains("claude-sonnet-5")
        || lc.contains("claude-haiku-5")
        || lc.contains("claude-fable-5")
        || lc.contains("claude-mythos")
    {
        return true;
    }
    temp_rejected_cache()
        .lock()
        .map(|s| s.contains(&lc))
        .unwrap_or(false)
}

fn mark_temp_rejected(model: &str) {
    if let Ok(mut s) = temp_rejected_cache().lock() {
        s.insert(model.to_ascii_lowercase());
    }
}

type FlexRefusals = HashMap<(String, String), Option<&'static str>>;

/// Models that refused `service_tier: flex` this session: (provider, model) and the tier they get
/// instead (`default`, or none once the server refused that too). Python `_flex_refused_models`.
static FLEX_REFUSED_MODELS: OnceLock<Mutex<FlexRefusals>> = OnceLock::new();

fn flex_refusals() -> std::sync::MutexGuard<'static, FlexRefusals> {
    FLEX_REFUSED_MODELS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn sent_tier(req: &CompletionRequest) -> Option<&str> {
    req.extra_params.as_ref()?.get("service_tier")?.as_str()
}

fn set_tier(req: &mut CompletionRequest, tier: Option<&str>) {
    if let Some(extra) = req.extra_params.as_mut() {
        match tier {
            Some(t) => extra.insert("service_tier".into(), json!(t)),
            None => extra.remove("service_tier"),
        };
    }
}

/// Send a model that refused flex before without it (Python `_skip_refused_flex`).
fn skip_refused_flex(provider: &str, req: &mut CompletionRequest) {
    if sent_tier(req) != Some("flex") {
        return;
    }
    let known = flex_refusals().get(&(provider.to_string(), req.model.to_ascii_lowercase())).copied();
    if let Some(tier) = known {
        set_tier(req, tier);
    }
}

/// The server refused the tier. "No flex capacity right now" (HTTP 429) is not a refusal.
fn is_flex_refusal(error: &str) -> bool {
    static EXACT: OnceLock<regex::Regex> = OnceLock::new();
    static NAMES_TIER: OnceLock<regex::Regex> = OnceLock::new();
    EXACT
        .get_or_init(|| regex::Regex::new(r"(?i)does not support service_tier\s*=\s*flex").expect("valid regex"))
        .is_match(error)
        || error.starts_with("HTTP 400")
            && NAMES_TIER
                .get_or_init(|| regex::Regex::new(r"(?i)service_?tier|\bflex\b").expect("valid regex"))
                .is_match(error)
}

/// Changes a refused tier for another try and returns the note for the log (empty when it was
/// already given), or `None` when the error is not about flex. flex becomes the normal tier; if
/// the error comes back, the tier is left out (Python `_repair_refused_flex`).
fn repair_refused_flex(provider: &str, req: &mut CompletionRequest, error: &str) -> Option<String> {
    let sent = sent_tier(req)?.to_string();
    if !is_flex_refusal(error) {
        return None;
    }
    let key = (provider.to_string(), req.model.to_ascii_lowercase());
    let mut refusals = flex_refusals();
    let known = refusals.get(&key).copied();
    let mut note = String::new();
    match (sent.as_str(), known) {
        ("flex", Some(tier)) => set_tier(req, tier),
        ("flex", None) => {
            // Leaving the tier out would use the project's own one, so name the normal tier
            // wherever `default` is a value the provider takes.
            let tier = matches!(provider, "openai" | "nanogpt" | "openrouter").then_some("default");
            refusals.insert(key, tier);
            set_tier(req, tier);
            note = format!(
                "💲 [{provider}] {} does not support the flex tier. Sending it at the normal tier (normal price) for this session.",
                req.model
            );
        }
        ("default", Some(tier)) => {
            if tier.is_some() {
                refusals.insert(key, None);
                note = format!(
                    "💲 [{provider}] {} refused the tier again. Sending it with no service tier for this session.",
                    req.model
                );
            }
            set_tier(req, None);
        }
        _ => return None,
    }
    Some(note)
}

fn claude_uses_adaptive_thinking(model: &str) -> bool {
    let lc = model.to_ascii_lowercase();
    lc.contains("opus-4-7")
        || lc.contains("opus-4.7")
        || lc.contains("opus-4-8")
        || lc.contains("sonnet-5")
        || lc.contains("fable-5")
        || lc.contains("mythos")
}

/// What the shared completion client is built from (Settings > HTTP & Proxy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HttpClientKey {
    pub connect: Duration,
    pub read: Option<Duration>,
    pub pool_max_idle_per_host: usize,
}

impl HttpClientKey {
    pub(crate) fn from_settings(s: &crate::http_settings::HttpSettings) -> Self {
        let (connect, read) = s.timeouts();
        Self { connect, read, pool_max_idle_per_host: s.pool_max_idle_per_host() }
    }
}

/// Glossarion's pooled `requests.Session`: connect timeout, socket read timeout (also between the
/// chunks of a stream) and `pool_maxsize` connections per host; no limit on the whole request.
pub(crate) fn build_http_client(key: &HttpClientKey) -> reqwest::ClientBuilder {
    let mut builder = Client::builder()
        .connect_timeout(key.connect)
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(key.pool_max_idle_per_host);
    if let Some(read) = key.read {
        builder = builder.read_timeout(read);
    }
    builder
}

/// Shared connection-pooled HTTP client for LLM completions, rebuilt when the HTTP settings change.
pub fn shared_http_client() -> Client {
    let key = HttpClientKey::from_settings(&crate::http_settings::current());
    let cell = SHARED_HTTP_CLIENT.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((built_for, client)) = guard.as_ref() {
        if *built_for == key {
            return client.clone();
        }
    }
    let client = build_http_client(&key)
        .build()
        .expect("Failed to build shared reqwest client");
    *guard = Some((key, client.clone()));
    client
}

/// Shared connection-pooled HTTP client for OAuth / CDP / control requests (60s timeout).
pub fn shared_auth_client() -> Client {
    SHARED_AUTH_CLIENT
        .get_or_init(|| {
            Client::builder()
                .connect_timeout(Duration::from_secs(15))
                .timeout(Duration::from_secs(60))
                .pool_idle_timeout(Duration::from_secs(60))
                .build()
                .expect("Failed to build shared auth reqwest client")
        })
        .clone()
}

/// The adapter of a provider, with the "output limit too large -> retry with the provider's limit"
/// step around it (`output_limits::OutputLimitRetry`).
pub fn build_adapter(manifest: ProviderManifest) -> Box<dyn ModelProvider> {
    let kind = manifest.adapter;
    Box::new(crate::output_limits::OutputLimitRetry { inner: build_raw_adapter(manifest), kind })
}

fn build_raw_adapter(manifest: ProviderManifest) -> Box<dyn ModelProvider> {
    let client = shared_http_client();
    match manifest.adapter {
        AdapterKind::OpenaiCompatible => Box::new(OpenAiCompatibleAdapter { manifest, client }),
        AdapterKind::Anthropic => Box::new(AnthropicNativeAdapter { manifest, client }),
        AdapterKind::Gemini => Box::new(GeminiNativeAdapter { manifest, client }),
        AdapterKind::AuthClaude => {
            Box::new(crate::adapter_authcd::AuthClaudeAdapter { manifest, client })
        }
        AdapterKind::AuthGem => {
            Box::new(crate::adapter_authgem::AuthGemAdapter { manifest })
        }
        AdapterKind::AuthGpt => {
            Box::new(crate::adapter_authgpt::AuthGptAdapter { manifest, client })
        }
        AdapterKind::AuthNd => Box::new(crate::adapter_authnd::AuthNdAdapter { manifest, client }),
        AdapterKind::Opera => {
            Box::new(crate::adapter_search_opera::OperaAdapter { manifest, client })
        }
        AdapterKind::GoogleTranslateFree => Box::new(
            crate::adapter_google_translate_free::GoogleTranslateFreeAdapter { manifest, client },
        ),
        AdapterKind::OllamaPull | AdapterKind::KoboldPull => {
            Box::new(crate::local_models::ManagedLocalAdapter { manifest, client })
        }
        AdapterKind::Xai
        | AdapterKind::Azure
        | AdapterKind::Vertex
        | AdapterKind::Cohere
        | AdapterKind::Ai21
        | AdapterKind::Replicate
        | AdapterKind::AlephAlpha
        | AdapterKind::HuggingFace
        | AdapterKind::DeepL
        | AdapterKind::GoogleTranslate => {
            Box::new(crate::adapter_apis::ApiAdapter { manifest, client })
        }
        AdapterKind::AuthDs => Box::new(crate::adapter_authds::AuthDsAdapter { manifest }),
        AdapterKind::AuthChatGpt => {
            Box::new(crate::adapter_authchatgpt::AuthChatGptAdapter { manifest })
        }
        AdapterKind::AuthGrok => Box::new(crate::adapter_authgrok::AuthGrokAdapter { manifest }),
        AdapterKind::AuthNan => Box::new(crate::adapter_authnan::AuthNanAdapter { manifest }),
        AdapterKind::AuthGemVertex => {
            Box::new(crate::adapter_authgem_vertex::AuthGemVertexAdapter { manifest })
        }
        AdapterKind::Antigravity => {
            Box::new(crate::adapter_antigravity::AntigravityAdapter { manifest })
        }
        AdapterKind::AuthZa => Box::new(crate::adapter_authza::AuthZaAdapter { manifest }),
        AdapterKind::Ocagy => Box::new(crate::adapter_ocagy::OcagyAdapter { manifest }),
        AdapterKind::AuthArena => {
            Box::new(crate::adapter_autharena::AuthArenaAdapter { manifest })
        }
        AdapterKind::SearchGemini => {
            Box::new(crate::adapter_search_gemini::SearchGeminiAdapter { manifest })
        }
    }
}

pub(crate) fn format_http_error(
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
    raw_body: &str,
) -> anyhow::Error {
    let val: Value = serde_json::from_str(raw_body).unwrap_or(Value::Null);
    let msg = val
        .pointer("/error/message")
        .or_else(|| val.pointer("/message"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| raw_body.chars().take(600).collect());
    let ra = parse_retry_after(headers, raw_body)
        .map(|s| format!(" (retry_after={s}s)"))
        .unwrap_or_default();
    anyhow!("HTTP {status}: {msg}{ra}")
}

// ---------------------------------------------------------------------------
// 1. OpenAI-Compatible Adapter (OpenAI, OpenRouter, LiteRouter, DeepSeek, NVIDIA, Ollama, Custom)
// ---------------------------------------------------------------------------
pub struct OpenAiCompatibleAdapter {
    pub(crate) manifest: ProviderManifest,
    pub(crate) client: Client,
}

impl OpenAiCompatibleAdapter {
    fn build_request_body(&self, req: &CompletionRequest, stream: bool, allow_temp: bool) -> Value {
        let mut msgs = Vec::new();
        if !req.system_prompt.trim().is_empty() {
            msgs.push(json!({ "role": "system", "content": req.system_prompt }));
        }
        for m in &req.messages {
            msgs.push(json!({ "role": m.role, "content": m.content }));
        }
        attach_images_openai(&mut msgs, &req.images);
        if let Some(prefill) = req
            .assistant_prefill
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            msgs.push(json!({ "role": "assistant", "content": prefill }));
        }

        let mut body = json!({
            "model": self.manifest.wire_model(&req.model),
            "messages": msgs,
        });
        if stream {
            body["stream"] = json!(true);
            body["stream_options"] = json!({ "include_usage": true });
        }

        let model_lc = req.model.to_ascii_lowercase();
        let is_reasoning_family = model_lc.starts_with("o1")
            || model_lc.starts_with("o3")
            || model_lc.starts_with("o4")
            || model_lc.starts_with("gpt-5");

        if allow_temp && !is_temp_rejected(&req.model) {
            if let Some(t) = req.temperature {
                body["temperature"] = json!(t);
            }
            if let Some(tp) = req.top_p {
                body["top_p"] = json!(tp);
            }
            if let Some(ref lb) = req.logit_bias {
                if !lb.is_empty() {
                    body["logit_bias"] = Value::Object(lb.clone());
                }
            }
        }
        if let Some(fp) = req.frequency_penalty {
            body["frequency_penalty"] = json!(fp);
        }
        if let Some(pp) = req.presence_penalty {
            body["presence_penalty"] = json!(pp);
        }
        if let Some(ref stops) = req.stop_sequences {
            if !stops.is_empty() {
                body["stop"] = json!(stops);
            }
        }
        if let Some(max) = req.max_tokens {
            if is_reasoning_family && self.manifest.id == "openai" {
                body["max_completion_tokens"] = json!(max);
            } else {
                body["max_tokens"] = json!(max);
            }
        }
        if let Some(budget) = req.thinking_budget.filter(|&b| b > 0) {
            if self.manifest.id == "openrouter" {
                body["reasoning"] = json!({ "max_tokens": budget });
            }
        }
        if let Some(effort) = req.reasoning_effort.as_deref().map(str::trim) {
            if !effort.is_empty() && !effort.eq_ignore_ascii_case("off") {
                if self.manifest.id == "openrouter" && body.get("reasoning").is_none() {
                    body["reasoning"] = json!({ "effort": effort });
                } else if !effort.eq_ignore_ascii_case("none") || is_reasoning_family {
                    body["reasoning_effort"] = json!(effort);
                }
            }
        }
        if self.manifest.id == "openrouter" {
            // `openrouter_preferred_provider` (Python `_openrouter_provider_routing`)
            let preferred = req
                .provider_settings
                .get("openrouter_preferred_provider")
                .cloned()
                .unwrap_or_default();
            if let Some(routing) = openrouter_provider_routing(&preferred) {
                body["provider"] = routing;
            }
        }
        // `disable_gemini_safety` also turns off the safety flags the OpenAI-compatible providers
        // accept (`_apply_openai_safety`); OpenRouter's is a header (see `send_once`).
        if setting_flag(req, "disable_gemini_safety", true) {
            match self.manifest.id.as_str() {
                "fireworks" => body["moderation"] = json!(false),
                "poe" => body["safe_mode"] = json!(false),
                _ => {}
            }
        }
        merge_extra_params(&mut body, req.extra_params.as_ref());
        body
    }

    /// Request headers the settings add: OpenRouter's `X-Safe-Mode: false` with
    /// `disable_gemini_safety`, and `Accept-Encoding: identity` with `openrouter_accept_identity`.
    fn setting_headers(&self, req: &CompletionRequest) -> Vec<(&'static str, &'static str)> {
        let mut out = Vec::new();
        if self.manifest.id == "openrouter" {
            if setting_flag(req, "disable_gemini_safety", true) {
                out.push(("X-Safe-Mode", "false"));
            }
            if setting_flag(req, "openrouter_accept_identity", false) {
                out.push(("Accept-Encoding", "identity"));
            }
        }
        out
    }

    /// A Responses API body (`/responses`) as Glossarion builds it for DeepSeek: system text in
    /// `instructions`, messages as `input` blocks (`output_text` for the assistant), the output
    /// limit as `max_output_tokens` and the DeepSeek effort (none/low/high/max) as `reasoning`.
    pub(crate) fn build_responses_body(&self, req: &CompletionRequest) -> Value {
        let mut input = Vec::new();
        let mut instructions: Vec<String> = Vec::new();
        if !req.system_prompt.trim().is_empty() {
            instructions.push(req.system_prompt.clone());
        }
        for m in &req.messages {
            if m.role == "system" || m.role == "developer" {
                instructions.push(m.content.clone());
                continue;
            }
            let kind = if m.role == "assistant" { "output_text" } else { "input_text" };
            input.push(json!({ "role": m.role, "content": [{ "type": kind, "text": m.content }] }));
        }
        if let Some(prefill) = req
            .assistant_prefill
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            input.push(json!({ "role": "assistant", "content": [{ "type": "output_text", "text": prefill }] }));
        }
        let mut body = json!({ "model": self.manifest.wire_model(&req.model), "input": input });
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        if !instructions.is_empty() {
            body["instructions"] = json!(instructions.join("\n\n"));
        }
        if let Some(max) = req.max_tokens {
            body["max_output_tokens"] = json!(max);
        }
        body["reasoning"] = json!({ "effort": deepseek_responses_effort(req.reasoning_effort.as_deref()) });
        merge_extra_params(&mut body, req.extra_params.as_ref());
        body
    }

    /// One request on the route its settings pick, with the sampling-control repair.
    async fn complete_request(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let mut req = req;
        // DeepSeek "Use Responses API": /responses, not chat.
        if deepseek_uses_responses(&self.manifest, &req) {
            return self.send_responses(&req, on_delta.as_ref()).await;
        }
        // NanoGPT in the Image / Video output mode, or with an image / video model: its image and
        // video APIs instead of chat (PySide6 `_send_nanogpt`).
        if self.manifest.id == "nanogpt" || self.manifest.id == "authnan" {
            let model = self.manifest.wire_model(&req.model);
            let model = match model.get(..4) {
                Some(p) if p.eq_ignore_ascii_case("nan/") => model[4..].to_string(),
                _ => model,
            };
            if let Some(kind) = crate::media_output::requested_media(&req, &model) {
                let authnan = self.manifest.id == "authnan";
                let host = if authnan {
                    "https://nano-gpt.com".to_string()
                } else {
                    crate::media_output::nanogpt_host(&self.manifest.effective_base_url())
                };
                return match kind {
                    crate::media_output::MediaKind::Video => {
                        crate::media_output::send_video(&self.client, &host, &req, &model, on_delta.as_ref()).await
                    }
                    crate::media_output::MediaKind::Image => {
                        crate::media_output::send_image(&self.client, &host, &req, &model, authnan, on_delta.as_ref())
                            .await
                    }
                };
            }
        }
        // NanoGPT-style providers drop a long non-streaming request: always stream those.
        if self.manifest.force_stream {
            req.stream = true;
        }
        let want_stream = req.stream;
        match self
            .send_once(&req, want_stream, true, on_delta.as_ref())
            .await
        {
            Ok(resp) => Ok(resp),
            Err(e) => {
                let msg = e.to_string().to_ascii_lowercase();
                if msg.contains("http 400")
                    && (msg.contains("temperature") || msg.contains("top_p"))
                {
                    mark_temp_rejected(&req.model);
                    if let Some(cb) = on_delta.as_ref() {
                        cb(StreamDelta::Status(format!(
                            "⚠️ Provider rejected temperature/top_p for {}; caching and retrying without sampling controls",
                            req.model
                        )));
                    }
                    return self
                        .send_once(&req, want_stream, false, on_delta.as_ref())
                        .await;
                }
                Err(e)
            }
        }
    }

    async fn send_responses(
        &self,
        req: &CompletionRequest,
        on_delta: Option<&StreamCallback>,
    ) -> Result<CompletionResponse> {
        let default_base = self.manifest.effective_base_url();
        let base = req
            .base_url_override
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&default_base)
            .trim_end_matches('/');
        let url = format!("{base}/responses");
        let body = self.build_responses_body(req);
        let mut builder = self.client.post(&url).json(&body);
        if let Some(timeout_s) = req.read_timeout_secs.filter(|&s| s > 0) {
            builder = builder.timeout(Duration::from_secs(timeout_s));
        }
        if !req.api_key.is_empty() {
            builder = builder.header(
                &self.manifest.api_key_header,
                format!("{}{}", self.manifest.api_key_prefix, req.api_key),
            );
        }
        for (k, v) in &self.manifest.extra_headers {
            builder = builder.header(k, v);
        }
        if let Some(cb) = on_delta {
            cb(StreamDelta::Status(format!(
                "📝 [{}] Using /v1/responses for model '{}'.",
                self.manifest.id, req.model
            )));
        }
        let t0 = Instant::now();
        let resp = builder.send().await?;
        let status = resp.status();
        let headers = resp.headers().clone();
        let raw_body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(format_http_error(status, &headers, &raw_body));
        }
        let val: Value = serde_json::from_str(&raw_body).unwrap_or(Value::Null);
        let mut text = String::new();
        let mut thinking = String::new();
        for item in val.get("output").and_then(Value::as_array).into_iter().flatten() {
            match item.get("type").and_then(Value::as_str) {
                Some("message") => {
                    for block in item.get("content").and_then(Value::as_array).into_iter().flatten() {
                        if let Some(t) = block.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                        }
                    }
                }
                Some("reasoning") => {
                    for block in item.get("summary").and_then(Value::as_array).into_iter().flatten() {
                        if let Some(t) = block.get("text").and_then(Value::as_str) {
                            thinking.push_str(t);
                        }
                    }
                }
                _ => {}
            }
        }
        if text.is_empty() {
            text = val.get("output_text").and_then(Value::as_str).unwrap_or("").to_string();
        }
        let (text, inline_think) = extract_thinking_and_content(&text);
        if thinking.is_empty() {
            thinking = inline_think;
        }
        if let Some(cb) = on_delta {
            if !thinking.is_empty() {
                cb(StreamDelta::Thinking(thinking.clone()));
            }
            if !text.is_empty() {
                cb(StreamDelta::Content(text.clone()));
            }
        }
        let finish_reason = match val.get("status").and_then(Value::as_str) {
            Some("incomplete") => Some("length".to_string()),
            Some("completed") => Some("stop".to_string()),
            _ => None,
        };
        Ok(CompletionResponse {
            text,
            thinking_text: thinking,
            raw_text: raw_body.clone(),
            model: val
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(&req.model)
                .to_string(),
            input_tokens: val.pointer("/usage/input_tokens").and_then(Value::as_u64),
            output_tokens: val.pointer("/usage/output_tokens").and_then(Value::as_u64),
            reasoning_tokens: val
                .pointer("/usage/output_tokens_details/reasoning_tokens")
                .and_then(Value::as_u64),
            cached_tokens: val
                .pointer("/usage/input_tokens_details/cached_tokens")
                .and_then(Value::as_u64),
            finish_reason,
            ttft_ms: Some(t0.elapsed().as_millis() as u64),
            was_streamed: false,
            forced_truncated: false,
        })
    }

    async fn send_once(
        &self,
        req: &CompletionRequest,
        stream: bool,
        allow_temp: bool,
        on_delta: Option<&StreamCallback>,
    ) -> Result<CompletionResponse> {
        let default_base = self.manifest.effective_base_url();
        let base = req
            .base_url_override
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&default_base)
            .trim_end_matches('/');
        let url = format!("{base}/chat/completions");
        let body = self.build_request_body(req, stream, allow_temp);
        let setting_headers = self.setting_headers(req);

        // "Enable TOR Proxy Rotation" applies to ocz/ (OpenCode Zen free models): each request
        // through its own Tor circuit, never a direct fallback.
        let tor_route = if self.manifest.id == "ocz" && crate::tor::enabled() {
            let route = crate::tor::request_route(on_delta)
                .await
                .map_err(|e| anyhow!("OpenCode Zen Tor proxy: {e}"))?;
            if let Some(cb) = on_delta {
                cb(StreamDelta::Status(format!(
                    "🧄 OpenCode Zen: routing request through Tor (127.0.0.1:{}, fresh circuit identity {})",
                    route.port,
                    route.circuit_label()
                )));
            }
            Some(route)
        } else {
            None
        };
        let client = tor_route
            .as_ref()
            .map(|r| r.client.clone())
            .unwrap_or_else(|| self.client.clone());

        let mut builder = client.post(&url).json(&body);
        if let Some(timeout_s) = req.read_timeout_secs.filter(|&s| s > 0) {
            builder = builder.timeout(Duration::from_secs(timeout_s));
        }
        let key = if req.api_key.is_empty() {
            self.manifest.default_api_key.as_str()
        } else {
            req.api_key.as_str()
        };
        if !key.is_empty() {
            builder = builder.header(
                &self.manifest.api_key_header,
                format!("{}{}", self.manifest.api_key_prefix, key),
            );
        }
        for (k, v) in &self.manifest.extra_headers {
            builder = builder.header(k, v);
        }
        for (k, v) in setting_headers {
            builder = builder.header(k, v);
        }

        let t0 = Instant::now();
        let resp = builder.send().await?;
        let header_wait = t0.elapsed().as_secs_f64();
        let status = resp.status();
        let headers = resp.headers().clone();
        if let Some(ref cb) = on_delta {
            cb(StreamDelta::Status(format!(
                "🌐 HTTP Request: POST {url} \"HTTP/1.1 {} {}\"",
                status.as_u16(),
                status.canonical_reason().unwrap_or("")
            )));
            if status.is_success() && req.stream {
                cb(StreamDelta::Status(format!(
                    "⏳ Response headers received in {header_wait:.1}s; waiting for first token"
                )));
            }
        }

        if !status.is_success() {
            let raw_body = resp.text().await.unwrap_or_default();
            let err = format_http_error(status, &headers, &raw_body);
            if let Some(route) = tor_route.as_ref() {
                if crate::tor::looks_blocked(&err.to_string()) {
                    route.notify_block(on_delta).await;
                }
            }
            return Err(err);
        }

        // Check if server actually returned SSE (some proxies return JSON even when stream=true)
        let content_type = headers
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if !stream || content_type.contains("application/json") {
            let raw_body = resp.text().await?;
            let val: Value = serde_json::from_str(&raw_body).unwrap_or(Value::Null);
            let raw_text = val
                .pointer("/choices/0/message/content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let reasoning_field = val
                .pointer("/choices/0/message/reasoning_content")
                .or_else(|| val.pointer("/choices/0/message/reasoning"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let (text, inline_think) = extract_thinking_and_content(raw_text);
            let thinking_text = if !reasoning_field.is_empty() {
                reasoning_field.to_string()
            } else {
                inline_think
            };
            if let Some(cb) = on_delta {
                if !thinking_text.is_empty() {
                    cb(StreamDelta::Thinking(thinking_text.clone()));
                }
                if !text.is_empty() {
                    cb(StreamDelta::Content(text.clone()));
                }
            }
            return Ok(CompletionResponse {
                text,
                thinking_text,
                raw_text: raw_text.to_string(),
                model: val
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&req.model)
                    .to_string(),
                input_tokens: val.pointer("/usage/prompt_tokens").and_then(|v| v.as_u64()),
                output_tokens: val
                    .pointer("/usage/completion_tokens")
                    .and_then(|v| v.as_u64()),
                reasoning_tokens: val
                    .pointer("/usage/completion_tokens_details/reasoning_tokens")
                    .or_else(|| val.pointer("/usage/reasoning_tokens"))
                    .and_then(|v| v.as_u64()),
                cached_tokens: val
                    .pointer("/usage/prompt_tokens_details/cached_tokens")
                    .or_else(|| val.pointer("/usage/prompt_cache_hit_tokens"))
                    .and_then(|v| v.as_u64()),
                finish_reason: val
                    .pointer("/choices/0/finish_reason")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                ttft_ms: Some(t0.elapsed().as_millis() as u64),
                was_streamed: false,
                forced_truncated: false,
            });
        }

        // True incremental SSE streaming
        let mut byte_stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut content_acc = String::new();
        let mut thinking_acc = String::new();
        let mut raw_acc = String::new();
        let mut model_out = req.model.clone();
        let mut finish_reason: Option<String> = None;
        let mut input_tokens = None;
        let mut output_tokens = None;
        let mut reasoning_tokens = None;
        let mut cached_tokens = None;
        let mut ttft_ms: Option<u64> = None;
        let mut forced_truncated = false;
        let mut think_parser = InlineThinkParser::default();
        let mut rep_watch = req
            .enable_repetition_watch
            .then(|| RepetitionWatch::new(3, req.forced_truncation_secs()));
        let chunk_timeout =
            crate::http_settings::stall_timeout(req.read_timeout_secs);

        'outer: loop {
            let next_chunk = tokio::time::timeout(chunk_timeout, byte_stream.next()).await;
            let chunk_opt = match next_chunk {
                Ok(opt) => opt,
                Err(_) => {
                    return Err(anyhow!(
                        "Stream stalled (no data received for {}s)",
                        chunk_timeout.as_secs()
                    ));
                }
            };
            let Some(chunk_res) = chunk_opt else {
                break;
            };
            // A reset or body error part way through the stream: the request failed, and the
            // message names the dropped connection so dispatch retries it.
            let bytes = chunk_res.map_err(|e| anyhow!("Stream connection dropped part way: {e:#}"))?;
            line_buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = line_buf.find('\n') {
                let raw_line = line_buf[..nl].trim_end_matches('\r').to_string();
                line_buf.drain(..=nl);
                let trimmed = raw_line.trim();
                if trimmed.is_empty() || trimmed.starts_with(':') {
                    continue;
                }
                let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                if data == "[DONE]" {
                    break 'outer;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(m) = val.get("model").and_then(|v| v.as_str()) {
                    if !m.is_empty() {
                        model_out = m.to_string();
                    }
                }
                if let Some(u) = val.get("usage").filter(|v| v.is_object()) {
                    input_tokens = u
                        .get("prompt_tokens")
                        .and_then(|v| v.as_u64())
                        .or(input_tokens);
                    output_tokens = u
                        .get("completion_tokens")
                        .and_then(|v| v.as_u64())
                        .or(output_tokens);
                    reasoning_tokens = u
                        .pointer("/completion_tokens_details/reasoning_tokens")
                        .or_else(|| u.get("reasoning_tokens"))
                        .and_then(|v| v.as_u64())
                        .or(reasoning_tokens);
                    cached_tokens = u
                        .pointer("/prompt_tokens_details/cached_tokens")
                        .or_else(|| u.get("prompt_cache_hit_tokens"))
                        .and_then(|v| v.as_u64())
                        .or(cached_tokens);
                }
                if let Some(choice) = val.pointer("/choices/0") {
                    if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        if !fr.is_empty() {
                            finish_reason = Some(fr.to_string());
                        }
                    }
                    if let Some(delta) = choice.get("delta") {
                        // Explicit reasoning field (DeepSeek / OpenRouter / vLLM)
                        if let Some(r) = delta
                            .get("reasoning_content")
                            .or_else(|| delta.get("reasoning"))
                            .and_then(|v| v.as_str())
                        {
                            if !r.is_empty() {
                                if ttft_ms.is_none() {
                                    let ms = t0.elapsed().as_millis() as u64;
                                    ttft_ms = Some(ms);
                                    if let Some(cb) = on_delta {
                                        cb(StreamDelta::Status(format!(
                                            "📡 First token received in {:.1}s, streaming…",
                                            ms as f64 / 1000.0
                                        )));
                                    }
                                }
                                thinking_acc.push_str(r);
                                if let Some(cb) = on_delta {
                                    cb(StreamDelta::Thinking(r.to_string()));
                                }
                            }
                        }
                        if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
                            if !c.is_empty() {
                                if ttft_ms.is_none() {
                                    let ms = t0.elapsed().as_millis() as u64;
                                    ttft_ms = Some(ms);
                                    if let Some(cb) = on_delta {
                                        cb(StreamDelta::Status(format!(
                                            "📡 First token received in {:.1}s, streaming…",
                                            ms as f64 / 1000.0
                                        )));
                                    }
                                }
                                raw_acc.push_str(c);
                                let (c_part, t_part) = think_parser.push(c);
                                if !t_part.is_empty() {
                                    thinking_acc.push_str(&t_part);
                                    if let Some(cb) = on_delta {
                                        cb(StreamDelta::Thinking(t_part));
                                    }
                                }
                                if !c_part.is_empty() {
                                    content_acc.push_str(&c_part);
                                    if let Some(cb) = on_delta {
                                        cb(StreamDelta::Content(c_part.clone()));
                                    }
                                    if let Some(ref mut rw) = rep_watch {
                                        if rw.observe(&c_part).is_some() {
                                            forced_truncated = true;
                                            finish_reason = Some("length".into());
                                            break 'outer;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let (rem_c, rem_t) = think_parser.flush();
        if !rem_t.is_empty() {
            thinking_acc.push_str(&rem_t);
            if let Some(cb) = on_delta {
                cb(StreamDelta::Thinking(rem_t));
            }
        }
        if !rem_c.is_empty() {
            content_acc.push_str(&rem_c);
            if let Some(cb) = on_delta {
                cb(StreamDelta::Content(rem_c));
            }
        }

        let text = extract_thinking_and_content(&content_acc).0;
        // PySide6 parity (unified_api_client.py, OpenAI-compatible stream): a stream that ends with
        // no finish_reason is "incomplete", i.e. truncated. An empty answer keeps no finish_reason,
        // so the empty-response and "Unknown Finish as Prohibited" checks still see it.
        let finish_reason = match finish_reason {
            None if !text.trim().is_empty() => Some("incomplete".to_string()),
            other => other,
        };
        Ok(CompletionResponse {
            text,
            thinking_text: thinking_acc,
            raw_text: raw_acc,
            model: model_out,
            input_tokens,
            output_tokens,
            reasoning_tokens,
            cached_tokens,
            finish_reason,
            ttft_ms,
            was_streamed: true,
            forced_truncated,
        })
    }
}

#[async_trait]
impl ModelProvider for OpenAiCompatibleAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let mut req = req;
        let provider = self.manifest.id.as_str();
        skip_refused_flex(provider, &mut req);
        // Ends: each repair changes the tier, flex -> normal -> none.
        loop {
            if sent_tier(&req).is_none() {
                return self.complete_request(req, on_delta).await;
            }
            let error = match self.complete_request(req.clone(), on_delta.clone()).await {
                Ok(out) => return Ok(out),
                Err(e) => e,
            };
            let Some(note) = repair_refused_flex(provider, &mut req, &error.to_string()) else {
                return Err(error);
            };
            if let Some(cb) = on_delta.as_ref().filter(|_| !note.is_empty()) {
                cb(StreamDelta::Status(note));
            }
        }
    }

    async fn list_models(
        &self,
        api_key: &str,
        base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        let default_base = self.manifest.effective_base_url();
        let base = base_url_override
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&default_base)
            .trim_end_matches('/');
        let url = format!("{base}{}", self.manifest.models_endpoint);
        let api_key = if api_key.is_empty() {
            self.manifest.default_api_key.as_str()
        } else {
            api_key
        };

        let mut builder = self.client.get(&url);
        if !api_key.is_empty() {
            builder = builder.header(
                &self.manifest.api_key_header,
                format!("{}{}", self.manifest.api_key_prefix, api_key),
            );
        }
        for (k, v) in &self.manifest.extra_headers {
            builder = builder.header(k, v);
        }

        let resp = builder.send().await?;
        if !resp.status().is_success() {
            return Err(anyhow!(
                "HTTP {} polling {}",
                resp.status(),
                self.manifest.id
            ));
        }
        let val: Value = resp.json().await?;
        let arr = val
            .get("data")
            .or_else(|| val.get("models"))
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::new();
        for item in arr {
            if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                out.push(ModelEntry {
                    id: format!("{}/{}", self.manifest.id, id),
                    provider: self.manifest.id.clone(),
                    polled: true,
                });
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// 2. Anthropic Native Adapter (/v1/messages) — True SSE + Claude 4.7+/5+ Compat
// ---------------------------------------------------------------------------
pub struct AnthropicNativeAdapter {
    manifest: ProviderManifest,
    client: Client,
}

impl AnthropicNativeAdapter {
    fn build_request_body(&self, req: &CompletionRequest, stream: bool, allow_temp: bool) -> Value {
        // Merge consecutive same-role messages so Anthropic never rejects role alternation
        let mut msgs: Vec<Value> = Vec::new();
        for m in &req.messages {
            let role = if m.role == "assistant" {
                "assistant"
            } else {
                "user"
            };
            if let Some(last) = msgs.last_mut() {
                if last.get("role").and_then(|r| r.as_str()) == Some(role) {
                    if let Some(prev) = last.get("content").and_then(|c| c.as_str()) {
                        let merged = format!("{prev}\n\n{}", m.content);
                        last["content"] = json!(merged);
                        continue;
                    }
                }
            }
            msgs.push(json!({ "role": role, "content": m.content }));
        }
        attach_images_anthropic(&mut msgs, &req.images);
        if let Some(prefill) = req
            .assistant_prefill
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            msgs.push(json!({ "role": "assistant", "content": prefill }));
        }

        let mut max_tok = req.max_tokens.unwrap_or(8192);
        // Force Adaptive Thinking (`anthropic_force_adaptive`): adaptive thinking for every Claude
        // model, effort low/medium/high/xhigh/max (anything else is high).
        let force_adaptive = req.setting("anthropic_force_adaptive", "", "0") == "1";
        let adaptive = claude_uses_adaptive_thinking(&req.model) || force_adaptive;
        let has_thinking = req.thinking_budget.filter(|&b| b >= 1024).is_some()
            || (adaptive
                && req
                    .reasoning_effort
                    .as_deref()
                    .map(|e| !matches!(e.trim().to_ascii_lowercase().as_str(), "" | "off" | "none"))
                    .unwrap_or(false));

        if let Some(budget) = req.thinking_budget.filter(|&b| b >= 1024) {
            if max_tok <= budget {
                max_tok = budget + 4096;
            }
        }

        let mut body = json!({
            "model": req.model,
            "max_tokens": max_tok,
            "messages": msgs,
        });
        if stream {
            body["stream"] = json!(true);
        }
        if !req.system_prompt.trim().is_empty() {
            body["system"] = json!(req.system_prompt);
        }
        if let Some(ref stops) = req.stop_sequences {
            if !stops.is_empty() {
                body["stop_sequences"] = json!(stops);
            }
        }
        if has_thinking {
            if adaptive {
                body["thinking"] = json!({ "type": "adaptive" });
                if let Some(effort) = req.reasoning_effort.as_deref().map(str::trim).filter(|s| {
                    !s.is_empty() && !matches!(s.to_ascii_lowercase().as_str(), "off" | "none")
                }) {
                    let effort = if force_adaptive && !claude_uses_adaptive_thinking(&req.model) {
                        let lc = effort.to_ascii_lowercase();
                        if matches!(lc.as_str(), "low" | "medium" | "high" | "xhigh" | "max") {
                            lc
                        } else {
                            "high".to_string()
                        }
                    } else {
                        effort.to_string()
                    };
                    body["output_config"] = json!({ "effort": effort });
                }
            } else if let Some(budget) = req.thinking_budget.filter(|&b| b >= 1024) {
                body["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
            }
        } else if allow_temp && !is_temp_rejected(&req.model) {
            if let Some(t) = req.temperature {
                body["temperature"] = json!(t);
            }
            if let Some(tp) = req.top_p {
                body["top_p"] = json!(tp);
            }
            if let Some(tk) = req.top_k {
                body["top_k"] = json!(tk);
            }
        }
        merge_extra_params(&mut body, req.extra_params.as_ref());
        body
    }

    async fn send_once(
        &self,
        req: &CompletionRequest,
        stream: bool,
        allow_temp: bool,
        on_delta: Option<&StreamCallback>,
    ) -> Result<CompletionResponse> {
        let base = req
            .base_url_override
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.manifest.base_url)
            .trim_end_matches('/');
        let url = format!("{base}/messages");
        let body = self.build_request_body(req, stream, allow_temp);

        let mut builder = self
            .client
            .post(&url)
            .header("x-api-key", &req.api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&body);
        if let Some(timeout_s) = req.read_timeout_secs.filter(|&s| s > 0) {
            builder = builder.timeout(Duration::from_secs(timeout_s));
        }
        for (k, v) in &self.manifest.extra_headers {
            builder = builder.header(k, v);
        }

        let t0 = Instant::now();
        let resp = builder.send().await?;
        let header_wait = t0.elapsed().as_secs_f64();
        let status = resp.status();
        let headers = resp.headers().clone();
        if let Some(ref cb) = on_delta {
            cb(StreamDelta::Status(format!(
                "🌐 HTTP Request: POST {url} \"HTTP/1.1 {} {}\"",
                status.as_u16(),
                status.canonical_reason().unwrap_or("")
            )));
            if status.is_success() && req.stream {
                cb(StreamDelta::Status(format!(
                    "⏳ Response headers received in {header_wait:.1}s; waiting for first token"
                )));
            }
        }

        if !status.is_success() {
            let raw_body = resp.text().await.unwrap_or_default();
            return Err(format_http_error(status, &headers, &raw_body));
        }

        let content_type = headers
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if !stream || content_type.contains("application/json") {
            let raw_body = resp.text().await?;
            let val: Value = serde_json::from_str(&raw_body).unwrap_or(Value::Null);
            let raw_text = val
                .get("content")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter(|blk| blk.get("type").and_then(|t| t.as_str()) != Some("thinking"))
                        .filter_map(|blk| blk.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join("")
                })
                .unwrap_or_default();
            let thinking_text = val
                .get("content")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter(|blk| blk.get("type").and_then(|t| t.as_str()) == Some("thinking"))
                        .filter_map(|blk| blk.get("thinking").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default();
            let (text, inline_think) = extract_thinking_and_content(&raw_text);
            let final_think = if !thinking_text.is_empty() {
                thinking_text
            } else {
                inline_think
            };
            if let Some(cb) = on_delta {
                if !final_think.is_empty() {
                    cb(StreamDelta::Thinking(final_think.clone()));
                }
                if !text.is_empty() {
                    cb(StreamDelta::Content(text.clone()));
                }
            }
            let reasoning_tokens = val
                .pointer("/usage/thinking_tokens")
                .and_then(|v| v.as_u64())
                .or_else(|| {
                    (!final_think.is_empty())
                        .then_some((final_think.chars().count() / 4).max(1) as u64)
                });
            return Ok(CompletionResponse {
                text,
                thinking_text: final_think,
                raw_text,
                model: val
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&req.model)
                    .to_string(),
                input_tokens: val.pointer("/usage/input_tokens").and_then(|v| v.as_u64()),
                output_tokens: val.pointer("/usage/output_tokens").and_then(|v| v.as_u64()),
                reasoning_tokens,
                cached_tokens: val
                    .pointer("/usage/cache_read_input_tokens")
                    .and_then(|v| v.as_u64()),
                finish_reason: val
                    .get("stop_reason")
                    .and_then(|v| v.as_str())
                    .map(String::from),
                ttft_ms: Some(t0.elapsed().as_millis() as u64),
                was_streamed: false,
                forced_truncated: false,
            });
        }

        // True Anthropic SSE streaming
        let mut byte_stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut content_acc = String::new();
        let mut thinking_acc = String::new();
        let mut model_out = req.model.clone();
        let mut finish_reason: Option<String> = None;
        let mut input_tokens = None;
        let mut output_tokens = None;
        let mut cached_tokens = None;
        let mut ttft_ms: Option<u64> = None;
        let mut forced_truncated = false;
        let mut rep_watch = req
            .enable_repetition_watch
            .then(|| RepetitionWatch::new(3, req.forced_truncation_secs()));
        let chunk_timeout =
            crate::http_settings::stall_timeout(req.read_timeout_secs);

        'outer: loop {
            let next_chunk = tokio::time::timeout(chunk_timeout, byte_stream.next()).await;
            let chunk_opt = match next_chunk {
                Ok(opt) => opt,
                Err(_) => {
                    return Err(anyhow!(
                        "Anthropic stream stalled for {}s",
                        chunk_timeout.as_secs()
                    ));
                }
            };
            let Some(chunk_res) = chunk_opt else {
                break;
            };
            // A reset or body error part way through the stream: the request failed, and the
            // message names the dropped connection so dispatch retries it.
            let bytes = chunk_res.map_err(|e| anyhow!("Stream connection dropped part way: {e:#}"))?;
            line_buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = line_buf.find('\n') {
                let raw_line = line_buf[..nl].trim_end_matches('\r').to_string();
                line_buf.drain(..=nl);
                let trimmed = raw_line.trim();
                let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                if data == "[DONE]" {
                    break 'outer;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                match val.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                    "message_start" => {
                        if let Some(m) = val.pointer("/message/model").and_then(|v| v.as_str()) {
                            model_out = m.to_string();
                        }
                        input_tokens = val
                            .pointer("/message/usage/input_tokens")
                            .and_then(|v| v.as_u64())
                            .or(input_tokens);
                        cached_tokens = val
                            .pointer("/message/usage/cache_read_input_tokens")
                            .and_then(|v| v.as_u64())
                            .or(cached_tokens);
                    }
                    "content_block_delta" => {
                        if let Some(delta) = val.get("delta") {
                            let dtype = delta.get("type").and_then(|v| v.as_str()).unwrap_or("");
                            if dtype == "thinking_delta" {
                                if let Some(t) = delta.get("thinking").and_then(|v| v.as_str()) {
                                    if !t.is_empty() {
                                        if ttft_ms.is_none() {
                                            let ms = t0.elapsed().as_millis() as u64;
                                            ttft_ms = Some(ms);
                                            if let Some(cb) = on_delta {
                                                cb(StreamDelta::Status(format!(
                                                    "📡 First token received in {:.1}s, streaming…",
                                                    ms as f64 / 1000.0
                                                )));
                                            }
                                        }
                                        thinking_acc.push_str(t);
                                        if let Some(cb) = on_delta {
                                            cb(StreamDelta::Thinking(t.to_string()));
                                        }
                                    }
                                }
                            } else if let Some(t) = delta.get("text").and_then(|v| v.as_str()) {
                                if !t.is_empty() {
                                    if ttft_ms.is_none() {
                                        let ms = t0.elapsed().as_millis() as u64;
                                        ttft_ms = Some(ms);
                                        if let Some(cb) = on_delta {
                                            cb(StreamDelta::Status(format!(
                                                "📡 First token received in {:.1}s, streaming…",
                                                ms as f64 / 1000.0
                                            )));
                                        }
                                    }
                                    content_acc.push_str(t);
                                    if let Some(cb) = on_delta {
                                        cb(StreamDelta::Content(t.to_string()));
                                    }
                                    if let Some(ref mut rw) = rep_watch {
                                        if rw.observe(t).is_some() {
                                            forced_truncated = true;
                                            finish_reason = Some("max_tokens".into());
                                            break 'outer;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "message_delta" => {
                        if let Some(sr) = val.pointer("/delta/stop_reason").and_then(|v| v.as_str())
                        {
                            finish_reason = Some(sr.to_string());
                        }
                        output_tokens = val
                            .pointer("/usage/output_tokens")
                            .and_then(|v| v.as_u64())
                            .or(output_tokens);
                    }
                    "message_stop" => break 'outer,
                    "error" => {
                        let emsg = val
                            .pointer("/error/message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("Anthropic SSE error");
                        return Err(anyhow!("Anthropic stream error: {emsg}"));
                    }
                    _ => {}
                }
            }
        }

        let reasoning_tokens =
            (!thinking_acc.is_empty()).then_some((thinking_acc.chars().count() / 4).max(1) as u64);
        let text = extract_thinking_and_content(&content_acc).0;
        Ok(CompletionResponse {
            text,
            thinking_text: thinking_acc,
            raw_text: content_acc,
            model: model_out,
            input_tokens,
            output_tokens,
            reasoning_tokens,
            cached_tokens,
            finish_reason,
            ttft_ms,
            was_streamed: true,
            forced_truncated,
        })
    }
}

#[async_trait]
impl ModelProvider for AnthropicNativeAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let want_stream = req.stream;
        match self
            .send_once(&req, want_stream, true, on_delta.as_ref())
            .await
        {
            Ok(resp) => Ok(resp),
            Err(e) => {
                let msg = e.to_string().to_ascii_lowercase();
                if msg.contains("http 400")
                    && (msg.contains("temperature") || msg.contains("top_p"))
                {
                    mark_temp_rejected(&req.model);
                    if let Some(cb) = on_delta.as_ref() {
                        cb(StreamDelta::Status(format!(
                            "⚠️ Provider rejected temperature/top_p for {}; caching and retrying without sampling controls",
                            req.model
                        )));
                    }
                    return self
                        .send_once(&req, want_stream, false, on_delta.as_ref())
                        .await;
                }
                Err(e)
            }
        }
    }

    async fn list_models(
        &self,
        api_key: &str,
        base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        let base = base_url_override
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.manifest.base_url)
            .trim_end_matches('/');
        let url = format!("{base}/models");
        let resp = self
            .client
            .get(&url)
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .send()
            .await?;
        if !resp.status().is_success() {
            return Err(anyhow!("HTTP {} polling anthropic", resp.status()));
        }
        let val: Value = resp.json().await?;
        let arr = val
            .get("data")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(arr
            .into_iter()
            .filter_map(|item| {
                item.get("id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            })
            .map(|id| ModelEntry {
                id: format!("anthropic/{id}"),
                provider: "anthropic".into(),
                polled: true,
            })
            .collect())
    }
}

// ---------------------------------------------------------------------------
// 3. Gemini Native Adapter (:generateContent / :streamGenerateContent?alt=sse)
// ---------------------------------------------------------------------------
pub struct GeminiNativeAdapter {
    manifest: ProviderManifest,
    client: Client,
}

impl GeminiNativeAdapter {
    fn build_request_body(&self, req: &CompletionRequest) -> Value {
        let mut contents: Vec<Value> = Vec::new();
        for m in &req.messages {
            let role = if m.role == "assistant" {
                "model"
            } else {
                "user"
            };
            contents.push(json!({ "role": role, "parts": [{ "text": m.content }] }));
        }
        attach_images_gemini(&mut contents, &req.images);
        if let Some(prefill) = req
            .assistant_prefill
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            contents.push(json!({ "role": "model", "parts": [{ "text": prefill }] }));
        }

        let mut body = json!({ "contents": contents });
        if !req.system_prompt.trim().is_empty() {
            body["systemInstruction"] = json!({ "parts": [{ "text": req.system_prompt }] });
        }
        let mut gen_cfg = json!({});
        // Gemini 3.5+ and unnumbered ids (gemini-helium) ignore sampling (gemini_ignores_sampling)
        if !crate::long_decode::ignores_sampling(&req.model) {
            if let Some(t) = req.temperature {
                gen_cfg["temperature"] = json!(t);
            }
            if let Some(tp) = req.top_p {
                gen_cfg["topP"] = json!(tp);
            }
            if let Some(tk) = req.top_k {
                gen_cfg["topK"] = json!(tk);
            }
        }
        if let Some(max) = req.max_tokens {
            gen_cfg["maxOutputTokens"] = json!(max);
        }
        if let Some(ref stops) = req.stop_sequences {
            if !stops.is_empty() {
                gen_cfg["stopSequences"] = json!(stops);
            }
        }
        if let Some(thinking) = gemini_thinking_config(req) {
            gen_cfg["thinkingConfig"] = thinking;
        }

        body["generationConfig"] = gen_cfg;
        let base = req
            .base_url_override
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.manifest.base_url);
        if let Some(safety) = gemini_safety_settings(req, base.contains("aiplatform.googleapis.com")) {
            body["safetySettings"] = safety;
        }
        merge_extra_params(&mut body, req.extra_params.as_ref());
        if let Some(obj) = body.as_object_mut() {
            // a key's own thinking config is in generationConfig (gemini_thinking_config)
            obj.retain(|k, _| !GEMINI_THINKING_PARAMS.contains(&k.as_str()));
        }
        body
    }
}

#[async_trait]
impl ModelProvider for GeminiNativeAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let mut body = self.build_request_body(&req);
        // `automatic_continuation` is an SDK option, not a request field.
        if let Some(obj) = body.as_object_mut() {
            obj.remove("automatic_continuation");
        }
        // Long Decode (Gemini 4): follow the continuation token across decode hops.
        let (long_decode, reason) = crate::long_decode::for_request(&req);
        if let (true, Some(reason), Some(cb)) = (long_decode, reason.as_ref(), on_delta.as_ref()) {
            cb(StreamDelta::Status(format!(
                "🧵 Gemini Long Decode on for {}: {reason}; continuing past {} output tokens (max_output_tokens={})",
                req.model,
                crate::long_decode::HOP_TOKENS,
                req.max_tokens.map(|m| m.to_string()).unwrap_or_else(|| "None".into())
            )));
        }
        let (mut resp, mut token) = self.send_hop(&req, &body, on_delta.as_ref(), None).await?;
        while long_decode {
            let Some(next) = token.take() else {
                break;
            };
            if let Some(cb) = on_delta.as_ref() {
                cb(StreamDelta::Status(
                    "🧵 Gemini Long Decode: decode hop ended at its output limit; continuing".into(),
                ));
            }
            body["continuationToken"] = json!(next);
            let (hop, hop_token) = self
                .send_hop(&req, &body, on_delta.as_ref(), Some(next.as_str()))
                .await?;
            crate::long_decode::merge_hop(&mut resp, hop, true);
            token = hop_token;
        }
        Ok(resp)
    }

    async fn list_models(
        &self,
        api_key: &str,
        base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        let base = base_url_override
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.manifest.base_url)
            .trim_end_matches('/');
        let url = format!("{base}/models");
        let resp = self
            .client
            .get(&url)
            .header("x-goog-api-key", api_key)
            .send()
            .await?;
        if !resp.status().is_success() {
            return Err(anyhow!("HTTP {} polling gemini", resp.status()));
        }
        let val: Value = resp.json().await?;
        let arr = val
            .get("models")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(arr
            .into_iter()
            .filter_map(|item| {
                item.get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim_start_matches("models/").to_string())
            })
            .map(|id| ModelEntry {
                id: format!("gemini/{id}"),
                provider: "gemini".into(),
                polled: true,
            })
            .collect())
    }
}

impl GeminiNativeAdapter {
    /// One request (one decode hop): the answer and the hop's resumable continuation token.
    async fn send_hop(
        &self,
        req: &CompletionRequest,
        body: &Value,
        on_delta: Option<&StreamCallback>,
        start_token: Option<&str>,
    ) -> Result<(CompletionResponse, Option<String>)> {
        let want_stream = req.stream;
        let base = req
            .base_url_override
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.manifest.base_url)
            .trim_end_matches('/');
        let model_clean = req.model.trim_start_matches("models/");
        let url = if want_stream {
            format!("{base}/models/{model_clean}:streamGenerateContent?alt=sse")
        } else {
            format!("{base}/models/{model_clean}:generateContent")
        };

        let mut builder = self.client.post(&url).json(body);
        // OAuth routes (authgem-vertex/) send no API key and bring an Authorization header
        // through the manifest's extra headers instead.
        if !req.api_key.trim().is_empty() {
            builder = builder.header("x-goog-api-key", &req.api_key);
        }
        for (name, value) in &self.manifest.extra_headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        if let Some(timeout_s) = req.read_timeout_secs.filter(|&s| s > 0) {
            builder = builder.timeout(Duration::from_secs(timeout_s));
        }

        let t0 = Instant::now();
        let resp = builder.send().await?;
        let header_wait = t0.elapsed().as_secs_f64();
        let status = resp.status();
        let headers = resp.headers().clone();
        if let Some(ref cb) = on_delta {
            cb(StreamDelta::Status(format!(
                "🌐 HTTP Request: POST {url} \"HTTP/1.1 {} {}\"",
                status.as_u16(),
                status.canonical_reason().unwrap_or("")
            )));
            if status.is_success() && req.stream {
                cb(StreamDelta::Status(format!(
                    "⏳ Response headers received in {header_wait:.1}s; waiting for first token"
                )));
            }
        }

        if !status.is_success() {
            let raw_body = resp.text().await.unwrap_or_default();
            return Err(format_http_error(status, &headers, &raw_body));
        }

        let content_type = headers
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if !want_stream || content_type.contains("application/json") {
            let raw_body = resp.text().await?;
            let val: Value = serde_json::from_str(&raw_body).unwrap_or(Value::Null);
            let mut raw_text = String::new();
            let mut thinking_text = String::new();
            if let Some(parts) = val
                .pointer("/candidates/0/content/parts")
                .and_then(|v| v.as_array())
            {
                for p in parts {
                    let t = p.get("text").and_then(|x| x.as_str()).unwrap_or("");
                    if p.get("thought").and_then(|b| b.as_bool()) == Some(true) {
                        thinking_text.push_str(t);
                    } else {
                        raw_text.push_str(t);
                    }
                }
            }
            let (text, inline_think) = extract_thinking_and_content(&raw_text);
            let final_think = if !thinking_text.is_empty() {
                thinking_text
            } else {
                inline_think
            };
            if let Some(cb) = on_delta {
                if !final_think.is_empty() {
                    cb(StreamDelta::Thinking(final_think.clone()));
                }
                if !text.is_empty() {
                    cb(StreamDelta::Content(text.clone()));
                }
            }
            let finish_reason = val
                .pointer("/candidates/0/finishReason")
                .or_else(|| val.pointer("/promptFeedback/blockReason"))
                .and_then(|v| v.as_str())
                .map(String::from);
            let token = crate::long_decode::next_token(
                finish_reason.as_deref(),
                val.pointer("/candidates/0/continuationToken").and_then(|v| v.as_str()),
                start_token,
            );
            let resp = CompletionResponse {
                text,
                thinking_text: final_think,
                raw_text,
                model: req.model.clone(),
                input_tokens: val
                    .pointer("/usageMetadata/promptTokenCount")
                    .and_then(|v| v.as_u64()),
                output_tokens: val
                    .pointer("/usageMetadata/candidatesTokenCount")
                    .and_then(|v| v.as_u64()),
                reasoning_tokens: val
                    .pointer("/usageMetadata/thoughtsTokenCount")
                    .and_then(|v| v.as_u64()),
                cached_tokens: val
                    .pointer("/usageMetadata/cachedContentTokenCount")
                    .and_then(|v| v.as_u64()),
                finish_reason,
                ttft_ms: Some(t0.elapsed().as_millis() as u64),
                was_streamed: false,
                forced_truncated: false,
            };
            return Ok((resp, token));
        }

        // True Gemini SSE streaming
        let mut byte_stream = resp.bytes_stream();
        let mut line_buf = String::new();
        let mut content_acc = String::new();
        let mut thinking_acc = String::new();
        let mut finish_reason: Option<String> = None;
        let mut input_tokens = None;
        let mut output_tokens = None;
        let mut reasoning_tokens = None;
        let mut cached_tokens = None;
        let mut ttft_ms: Option<u64> = None;
        let mut forced_truncated = false;
        // the latest continuation token of this hop (`StreamContinuation.observe`)
        let mut hop_token: Option<String> = None;
        let mut rep_watch = req
            .enable_repetition_watch
            .then(|| RepetitionWatch::new(3, req.forced_truncation_secs()));
        let chunk_timeout =
            crate::http_settings::stall_timeout(req.read_timeout_secs);

        'outer: loop {
            let next_chunk = tokio::time::timeout(chunk_timeout, byte_stream.next()).await;
            let chunk_opt = match next_chunk {
                Ok(opt) => opt,
                Err(_) => {
                    return Err(anyhow!(
                        "Gemini stream stalled for {}s",
                        chunk_timeout.as_secs()
                    ));
                }
            };
            let Some(chunk_res) = chunk_opt else {
                break;
            };
            // A reset or body error part way through the stream: the request failed, and the
            // message names the dropped connection so dispatch retries it.
            let bytes = chunk_res.map_err(|e| anyhow!("Stream connection dropped part way: {e:#}"))?;
            line_buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(nl) = line_buf.find('\n') {
                let raw_line = line_buf[..nl].trim_end_matches('\r').to_string();
                line_buf.drain(..=nl);
                let trimmed = raw_line.trim();
                let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                if data == "[DONE]" {
                    break 'outer;
                }
                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(parts) = val
                    .pointer("/candidates/0/content/parts")
                    .and_then(|v| v.as_array())
                {
                    for p in parts {
                        let t = p.get("text").and_then(|x| x.as_str()).unwrap_or("");
                        if t.is_empty() {
                            continue;
                        }
                        if ttft_ms.is_none() {
                            let ms = t0.elapsed().as_millis() as u64;
                            ttft_ms = Some(ms);
                            if let Some(ref cb) = on_delta {
                                cb(StreamDelta::Status(format!(
                                    "📡 First token received in {:.1}s, streaming…",
                                    ms as f64 / 1000.0
                                )));
                            }
                        }
                        if p.get("thought").and_then(|b| b.as_bool()) == Some(true) {
                            thinking_acc.push_str(t);
                            if let Some(ref cb) = on_delta {
                                cb(StreamDelta::Thinking(t.to_string()));
                            }
                        } else {
                            content_acc.push_str(t);
                            if let Some(ref cb) = on_delta {
                                cb(StreamDelta::Content(t.to_string()));
                            }
                            if let Some(ref mut rw) = rep_watch {
                                if rw.observe(t).is_some() {
                                    forced_truncated = true;
                                    finish_reason = Some("MAX_TOKENS".into());
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
                if let Some(fr) = val
                    .pointer("/candidates/0/finishReason")
                    .or_else(|| val.pointer("/promptFeedback/blockReason"))
                    .and_then(|v| v.as_str())
                {
                    finish_reason = Some(fr.to_string());
                }
                if let Some(t) = val
                    .pointer("/candidates/0/continuationToken")
                    .and_then(|v| v.as_str())
                    .filter(|t| !t.is_empty())
                {
                    hop_token = Some(t.to_string());
                } else if finish_reason
                    .as_deref()
                    .is_some_and(|fr| !fr.eq_ignore_ascii_case("CONTINUATION"))
                {
                    hop_token = None;
                }
                input_tokens = val
                    .pointer("/usageMetadata/promptTokenCount")
                    .and_then(|v| v.as_u64())
                    .or(input_tokens);
                output_tokens = val
                    .pointer("/usageMetadata/candidatesTokenCount")
                    .and_then(|v| v.as_u64())
                    .or(output_tokens);
                reasoning_tokens = val
                    .pointer("/usageMetadata/thoughtsTokenCount")
                    .and_then(|v| v.as_u64())
                    .or(reasoning_tokens);
                cached_tokens = val
                    .pointer("/usageMetadata/cachedContentTokenCount")
                    .and_then(|v| v.as_u64())
                    .or(cached_tokens);
            }
        }

        let text = extract_thinking_and_content(&content_acc).0;
        let token = if forced_truncated {
            None
        } else {
            crate::long_decode::next_token(finish_reason.as_deref(), hop_token.as_deref(), start_token)
        };
        let resp = CompletionResponse {
            text,
            thinking_text: thinking_acc,
            raw_text: content_acc,
            model: req.model.clone(),
            input_tokens,
            output_tokens,
            reasoning_tokens,
            cached_tokens,
            finish_reason,
            ttft_ms,
            was_streamed: true,
            forced_truncated,
        };
        Ok((resp, token))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_think_tags_and_code_fences() {
        let raw =
            "<think>Let me translate this carefully...</think>\n```html\n<p>Hello world.</p>\n```";
        assert_eq!(strip_thinking_tags(raw), "<p>Hello world.</p>");
    }

    fn builtin(id: &str) -> ProviderManifest {
        crate::manifest::builtin_manifests()
            .into_iter()
            .find(|m| m.id == id)
            .unwrap()
    }

    fn req_with(settings: &[(&str, &str)]) -> CompletionRequest {
        let mut req = CompletionRequest {
            model: "gemini-2.5-flash".into(),
            messages: vec![ChatMessage { role: "user".into(), content: "hi".into() }],
            ..Default::default()
        };
        for (k, v) in settings {
            req.provider_settings.insert(k.to_string(), v.to_string());
        }
        req
    }

    #[test]
    fn gemini_safety_follows_the_settings() {
        let adapter = GeminiNativeAdapter { manifest: builtin("gemini"), client: Client::new() };
        // Untouched settings: safety off at BLOCK_NONE, the Gemini API categories only.
        let body = adapter.build_request_body(&req_with(&[]));
        let cats = body["safetySettings"].as_array().unwrap();
        assert_eq!(cats.len(), 5);
        assert!(cats.iter().all(|c| c["threshold"] == "BLOCK_NONE"));
        assert_eq!(cats[0]["category"], "HARM_CATEGORY_HATE_SPEECH");
        // The toggle off sends no safetySettings (Gemini's defaults).
        let body = adapter.build_request_body(&req_with(&[("disable_gemini_safety", "0")]));
        assert!(body.get("safetySettings").is_none());
        // Main threshold plus a per-category override; an unknown override falls back.
        let body = adapter.build_request_body(&req_with(&[
            ("disable_gemini_safety", "1"),
            ("gemini_safety_threshold", "BLOCK_ONLY_HIGH"),
            (
                "gemini_safety_category_thresholds",
                r#"{"HARM_CATEGORY_HARASSMENT":"OFF","HARM_CATEGORY_HATE_SPEECH":"nonsense"}"#,
            ),
        ]));
        let cats = body["safetySettings"].as_array().unwrap();
        let get = |c: &str| cats.iter().find(|x| x["category"] == c).unwrap()["threshold"].clone();
        assert_eq!(get("HARM_CATEGORY_HARASSMENT"), "OFF");
        assert_eq!(get("HARM_CATEGORY_HATE_SPEECH"), "BLOCK_ONLY_HIGH");
        assert_eq!(get("HARM_CATEGORY_CIVIC_INTEGRITY"), "BLOCK_ONLY_HIGH");
        // Vertex endpoints also get the Vertex-only jailbreak category.
        let mut vreq = req_with(&[]);
        vreq.base_url_override = Some("https://us-central1-aiplatform.googleapis.com/v1/x".into());
        assert_eq!(adapter.build_request_body(&vreq)["safetySettings"].as_array().unwrap().len(), 6);
    }

    #[test]
    fn openrouter_routing_safety_and_encoding() {
        assert_eq!(openrouter_provider_routing("Auto"), None);
        assert_eq!(openrouter_provider_routing(""), None);
        assert_eq!(openrouter_provider_routing("DeepInfra"), Some(json!({ "order": ["DeepInfra"] })));
        assert_eq!(
            openrouter_provider_routing("google-vertex/flex"),
            Some(json!({ "only": ["google-vertex/flex"], "allow_fallbacks": false }))
        );
        let or = OpenAiCompatibleAdapter { manifest: builtin("openrouter"), client: Client::new() };
        let req = req_with(&[
            ("openrouter_preferred_provider", "Together"),
            ("openrouter_accept_identity", "1"),
        ]);
        let body = or.build_request_body(&req, false, true);
        assert_eq!(body["provider"], json!({ "order": ["Together"] }));
        let headers = or.setting_headers(&req);
        assert!(headers.contains(&("Accept-Encoding", "identity")));
        assert!(headers.contains(&("X-Safe-Mode", "false")));
        let plain = req_with(&[("disable_gemini_safety", "0")]);
        assert!(or.setting_headers(&plain).is_empty());
        assert!(or.build_request_body(&plain, false, true).get("provider").is_none());

        let mut fw_manifest = builtin("openrouter");
        fw_manifest.id = "fireworks".into();
        let fw = OpenAiCompatibleAdapter { manifest: fw_manifest, client: Client::new() };
        assert_eq!(fw.build_request_body(&req_with(&[]), false, true)["moderation"], json!(false));
        assert!(fw
            .build_request_body(&req_with(&[("disable_gemini_safety", "false")]), false, true)
            .get("moderation")
            .is_none());
    }

    fn request(model: &str) -> CompletionRequest {
        CompletionRequest {
            model: model.into(),
            system_prompt: "Rules".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "Text".into(),
            }],
            ..Default::default()
        }
    }

    #[test]
    fn gemini_include_thoughts_follows_the_setting() {
        let a = GeminiNativeAdapter {
            manifest: builtin("gemini"),
            client: shared_http_client(),
        };
        let mut req = request("gemini-2.5-flash");
        req.thinking_budget = Some(1024);
        let body = a.build_request_body(&req);
        assert_eq!(body["generationConfig"]["thinkingConfig"]["includeThoughts"], true);
        req.provider_settings
            .insert("gemini_include_thoughts".into(), "0".into());
        let body = a.build_request_body(&req);
        assert_eq!(body["generationConfig"]["thinkingConfig"]["includeThoughts"], false);
    }

    #[test]
    fn a_gemini_2_5_model_gets_a_budget_not_a_level() {
        let a = GeminiNativeAdapter { manifest: builtin("gemini"), client: shared_http_client() };
        let mut req = request("gemini-2.5-flash");
        req.reasoning_effort = Some("xhigh".into());
        let thinking = a.build_request_body(&req)["generationConfig"]["thinkingConfig"].clone();
        assert_eq!(thinking, json!({"thinkingBudget": -1, "includeThoughts": true}));
        req.thinking_budget = Some(2048);
        let thinking = a.build_request_body(&req)["generationConfig"]["thinkingConfig"].clone();
        assert_eq!(thinking, json!({"thinkingBudget": 2048, "includeThoughts": true}));
        (req.reasoning_effort, req.thinking_budget) = (Some("off".into()), None);
        let thinking = a.build_request_body(&req)["generationConfig"]["thinkingConfig"].clone();
        assert_eq!(thinking, json!({"thinkingBudget": 0, "includeThoughts": false}));
    }

    #[test]
    fn anthropic_force_adaptive_uses_adaptive_thinking_for_every_claude() {
        let a = AnthropicNativeAdapter {
            manifest: builtin("anthropic"),
            client: shared_http_client(),
        };
        let mut req = request("claude-sonnet-4-5");
        req.thinking_budget = Some(10_000);
        req.reasoning_effort = Some("ultra".into());
        let body = a.build_request_body(&req, false, true);
        assert_eq!(body["thinking"]["type"], "enabled");
        req.provider_settings
            .insert("anthropic_force_adaptive".into(), "1".into());
        let body = a.build_request_body(&req, false, true);
        assert_eq!(body["thinking"]["type"], "adaptive");
        assert_eq!(body["output_config"]["effort"], "high");
    }

    #[test]
    fn deepseek_responses_body_matches_glossarion() {
        let a = OpenAiCompatibleAdapter {
            manifest: builtin("deepseek"),
            client: shared_http_client(),
        };
        let mut req = request("deepseek-v4-pro");
        req.max_tokens = Some(4000);
        req.reasoning_effort = Some("medium".into());
        let body = a.build_responses_body(&req);
        assert_eq!(body["instructions"], "Rules");
        assert_eq!(body["input"][0]["content"][0]["type"], "input_text");
        assert_eq!(body["max_output_tokens"], 4000);
        assert_eq!(body["reasoning"]["effort"], "low");
    }
}

#[cfg(test)]
mod sent_thinking_tests {
    use super::*;

    fn sent(provider: &str, model: &str, effort: Option<&str>, settings: &[(&str, &str)]) -> (String, String) {
        let manifest = crate::manifest::builtin_manifests().into_iter().find(|m| m.id == provider).unwrap();
        let req = CompletionRequest {
            model: model.into(),
            reasoning_effort: effort.map(str::to_string),
            provider_settings: settings.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            ..Default::default()
        };
        let sent = sent_thinking(&manifest, &req);
        (sent.effort.unwrap_or_default(), sent.note)
    }

    #[test]
    fn names_the_level_that_is_set_when_another_is_sent() {
        let responses: &[(&str, &str)] = &[("deepseek_use_responses_api", "1")];
        for (provider, model, effort, settings, level, note) in [
            ("gemini", "gemini-4-argon", Some("xhigh"), &[][..], "high", ", lowered from xhigh"),
            ("gemini", "gemini-4-neon", Some("minimal"), &[][..], "low", ", raised from minimal"),
            ("gemini", "gemini-4-neon", Some("xhigh"), &[][..], "xhigh", ""),
            ("gemini", "gemini-4-neon", None, &[][..], "", ""),
            ("gemini", "gemini-4-neon", Some("off"), &[][..], "low", ", raised from off"),
            ("vertex", "gemini-3-flash-preview", Some("off"), &[][..], "minimal", ", raised from off"),
            ("vertex", "gemini-3-pro-image-preview", Some("off"), &[][..], "", ""),
            ("authgem", "gemini-4-hydrogen", Some("xhigh"), &[][..], "high", ", lowered from xhigh"),
            ("authgem", "gemini-4-hydrogen", Some("medium"), &[][..], "medium", ""),
            ("authgrok", "grok-4.5", Some("xhigh"), &[][..], "high", ", lowered from xhigh"),
            ("authgrok", "grok-4.5", None, &[][..], "low", ", raised from off"),
            ("authgrok", "grok-4.20-multi-agent-0309", Some("xhigh"), &[][..], "xhigh", ""),
            ("deepseek", "deepseek-v4-pro", Some("medium"), responses, "low", ", lowered from medium"),
            ("deepseek", "deepseek-v4-pro", Some("max"), responses, "max", ""),
            ("openai", "gpt-5.2", Some("xhigh"), &[][..], "xhigh", ""),
        ] {
            let got = sent(provider, model, effort, settings);
            assert_eq!(got, (level.to_string(), note.to_string()), "{provider} {model} {effort:?}");
        }
        assert_eq!(effort_change_note("deep", "high"), ", instead of deep");
        assert_eq!(effort_change_note("off", "none"), "");
    }
}

#[cfg(test)]
mod flex_refusal_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// An OpenAI-style server whose model refuses flex, as api.openai.com does for GPT-6.3 Astra.
    /// Returns its address and the tiers it was sent.
    async fn server(status: &'static str, message: &'static str, refuses: &'static [&'static str]) -> (String, Arc<Mutex<Vec<Value>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let tiers = Arc::new(Mutex::new(Vec::new()));
        let seen = tiers.clone();
        tokio::spawn(async move {
            loop {
                let (mut sock, _) = listener.accept().await.unwrap();
                let (mut raw, mut buf) = (Vec::new(), [0u8; 8192]);
                let body: Value = loop {
                    let n = sock.read(&mut buf).await.unwrap();
                    raw.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&raw).to_string();
                    if let Some(v) = text.split_once("\r\n\r\n").and_then(|(_, b)| serde_json::from_str(b).ok()) {
                        break v;
                    }
                    assert!(n > 0, "the request ended early");
                };
                let tier = body.get("service_tier").cloned().unwrap_or(Value::Null);
                let (head, reply) = if refuses.iter().any(|t| tier == *t) {
                    (status, json!({ "error": { "message": message, "param": "service_tier" } }))
                } else {
                    ("200 OK", json!({ "choices": [{ "message": { "content": "OK" }, "finish_reason": "stop" }] }))
                };
                seen.lock().unwrap().push(tier);
                let reply = reply.to_string();
                let _ = sock
                    .write_all(
                        format!(
                            "HTTP/1.1 {head}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                            reply.len()
                        )
                        .as_bytes(),
                    )
                    .await;
                let _ = sock.shutdown().await;
            }
        });
        (base, tiers)
    }

    fn openai() -> Box<dyn ModelProvider> {
        build_adapter(crate::manifest::builtin_manifests().into_iter().find(|m| m.id == "openai").unwrap())
    }

    fn request(base: &str, model: &str, stream: bool) -> CompletionRequest {
        CompletionRequest {
            model: model.into(),
            messages: vec![ChatMessage { role: "user".into(), content: "Text".into() }],
            api_key: "test-key".into(),
            base_url_override: Some(base.into()),
            stream,
            extra_params: Some(Map::from_iter([("service_tier".to_string(), json!("flex"))])),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn a_model_that_refuses_flex_is_sent_at_the_normal_tier() {
        let (base, tiers) = server(
            "400 Bad Request",
            "This model does not support service_tier=flex. Use background=true with background_options.completion_window instead.",
            &["flex"],
        )
        .await;
        let notes = Arc::new(Mutex::new(Vec::new()));
        for stream in [false, true] {
            let log = notes.clone();
            let cb: StreamCallback = Arc::new(move |d| {
                if let StreamDelta::Status(s) = d {
                    log.lock().unwrap().push(s);
                }
            });
            let out = openai().complete_stream(request(&base, "gpt-6.3-astra", stream), Some(cb)).await.unwrap();
            assert_eq!(out.text, "OK");
        }
        // refused once, repeated at the normal tier, and the next request does not ask for flex again
        assert_eq!(*tiers.lock().unwrap(), vec![json!("flex"), json!("default"), json!("default")]);
        let notes = notes.lock().unwrap();
        assert_eq!(notes.iter().filter(|n| n.contains("does not support the flex tier")).count(), 1);
    }

    #[tokio::test]
    async fn flex_without_capacity_is_not_a_refusal() {
        let (base, tiers) = server("429 Too Many Requests", "Flex is unavailable.", &["flex"]).await;
        assert!(openai().complete(request(&base, "gpt-busy-flex", false)).await.is_err());
        assert_eq!(*tiers.lock().unwrap(), vec![json!("flex")]);
        assert!(!is_flex_refusal("HTTP 400 Bad Request: Invalid image"));
        assert!(is_flex_refusal("HTTP 400 Bad Request: Flex is not available for this model."));
    }
    #[tokio::test]
    async fn a_refusal_that_comes_back_sends_no_tier() {
        let (base, tiers) =
            server("400 Bad Request", "This model does not support service_tier=flex.", &["flex", "default"]).await;
        for _ in 0..2 {
            assert_eq!(openai().complete(request(&base, "gpt-strict", false)).await.unwrap().text, "OK");
        }
        assert_eq!(*tiers.lock().unwrap(), vec![json!("flex"), json!("default"), Value::Null, Value::Null]);
    }

    #[tokio::test]
    async fn parallel_batch_requests_all_recover_with_one_note() {
        let (base, tiers) =
            server("400 Bad Request", "This model does not support service_tier=flex.", &["flex"]).await;
        let notes = Arc::new(Mutex::new(0));
        let runs = (0..8).map(|_| {
            let (count, req) = (notes.clone(), request(&base, "gpt-batch", true));
            async move {
                let cb: StreamCallback = Arc::new(move |d| {
                    if matches!(d, StreamDelta::Status(ref s) if s.contains("does not support the flex tier")) {
                        *count.lock().unwrap() += 1;
                    }
                });
                openai().complete_stream(req, Some(cb)).await.unwrap().text
            }
        });
        assert!(futures::future::join_all(runs).await.iter().all(|t| t == "OK"));
        let sent = tiers.lock().unwrap();
        assert_eq!(sent.iter().filter(|t| **t == json!("default")).count(), 8);
        assert!(sent.iter().all(|t| !t.is_null()));
        assert_eq!(*notes.lock().unwrap(), 1);
    }
}
