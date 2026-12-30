use crate::events::EventBus;
use anyhow::{anyhow, Result};
use glossarion_core::auto_redaction::Redaction;
use glossarion_core::config::ConfigStore;
use glossarion_core::profiles;
use glossarion_providers::{
    build_adapter, detect_refusal, sign_in_error, AdapterKind, CompletionRequest, CompletionResponse, KeyContext,
    KeyPoolEntry, KeyRotator, ModelProvider, PoolPick, ProviderRegistry, SignInError, StreamCallback, StreamDelta,
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

// ---------------------------------------------------------------------------------------------
// API call delay (the `delay` / `delay_max` settings; SEND_INTERVAL_SECONDS in Glossarion).
//
// Like `unified_api_client._apply_api_call_stagger`: every API call waits the delay counted from
// when the previous call FINISHED, in one shared queue per scope (glossary calls have their own
// queue, everything else shares "default"). A range ("5-7", or `delay` + `delay_max`) draws a new
// wait for every call. A key's own delay (`api_call_delay_ms`) replaces the global one. A gap of
// more than twice the delay since the last call means a new run, so the call goes out at once.
// ---------------------------------------------------------------------------------------------

/// Default delay of a config without `delay` (settings_rules.DEFAULT_DELAY, the `delay`
/// default in the Settings screen).
const DEFAULT_DELAY_SECS: f64 = 3.0;
/// Range max of a config without `delay` (settings_rules.DEFAULT_DELAY_MAX): a new user waits
/// 3-7 s, as in PySide6. A saved `delay` without `delay_max` is fixed.
const DEFAULT_DELAY_MAX_SECS: f64 = 7.0;

static STAGGER_STATE: OnceLock<Mutex<HashMap<String, Instant>>> = OnceLock::new();

fn stagger_state() -> &'static Mutex<HashMap<String, Instant>> {
    STAGGER_STATE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `(min, max)` seconds of a delay field's text: "5" -> (5, 5), "5-7" / "5 – 7" -> (5, 7),
/// "5-" -> (5, 5), "7-5" -> (7, 7). None for blank text, negative numbers or anything else
/// (settings_rules.parse_delay_range).
pub fn parse_delay_range_text(text: &str) -> Option<(f64, f64)> {
    let norm = text.trim().replace(['\u{2013}', '\u{2014}'], "-");
    if norm.is_empty() {
        return None;
    }
    let (lo_s, hi_s) = match norm.split_once('-') {
        Some((a, b)) => (a.trim().to_string(), Some(b.trim().to_string())),
        None => (norm.clone(), None),
    };
    let plain = |s: &str| -> Option<f64> {
        let ok = !s.is_empty()
            && s.chars().all(|c| c.is_ascii_digit() || c == '.')
            && s.chars().filter(|c| *c == '.').count() <= 1
            && s != ".";
        if ok {
            s.parse::<f64>().ok().filter(|n| n.is_finite())
        } else {
            None
        }
    };
    let lo = plain(&lo_s)?;
    let hi = match hi_s.as_deref() {
        Some("") | None => lo,
        Some(h) => plain(h)?,
    };
    Some((lo, hi.max(lo)))
}

fn delay_number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
    .filter(|n| n.is_finite() && *n >= 0.0)
}

/// The global API call delay `(min, max)` in seconds from the `delay` / `delay_max` settings
/// (settings_rules.delay_range_for). Without `delay` (a new user) it is the default range; a
/// saved `delay` without a max is fixed. A text range in `delay` ("5-7") sets both ends.
pub fn global_delay_range(cfg: &ConfigStore) -> (f64, f64) {
    let raw = cfg.get("delay").ok().flatten().filter(|v| !v.is_null());
    let max_raw = cfg.get("delay_max").ok().flatten();
    let max_num = max_raw.as_ref().and_then(delay_number);
    match raw {
        None => {
            let hi = max_num.unwrap_or(DEFAULT_DELAY_MAX_SECS);
            (DEFAULT_DELAY_SECS, hi.max(DEFAULT_DELAY_SECS))
        }
        Some(v) => {
            let (lo, text_hi) = match &v {
                Value::String(s) => parse_delay_range_text(s)
                    .unwrap_or((DEFAULT_DELAY_SECS, DEFAULT_DELAY_SECS)),
                other => {
                    let n = delay_number(other).unwrap_or(DEFAULT_DELAY_SECS);
                    (n, n)
                }
            };
            let hi = match max_num {
                Some(h) if h > lo => h,
                _ => text_hi.max(lo),
            };
            (lo, hi)
        }
    }
}

/// One call's wait in seconds: a uniform draw from `[lo, hi]`.
fn draw_delay_secs(lo: f64, hi: f64) -> f64 {
    if hi > lo {
        lo + rand::random::<f64>() * (hi - lo)
    } else {
        lo
    }
}

/// How long a call must wait, and the new queue timestamp, for a queue whose last slot is
/// `last` (the end of the previous call, or a slot reserved for a queued one).
fn plan_stagger(last: Option<Instant>, now: Instant, delay: Duration) -> (Duration, Instant) {
    let Some(last) = last else {
        return (Duration::ZERO, now);
    };
    if now.saturating_duration_since(last) > delay * 2 {
        return (Duration::ZERO, now);
    }
    let next = last + delay;
    if now < next {
        (next - now, next)
    } else {
        (Duration::ZERO, now)
    }
}

/// Pushes the queue timestamp to the end of the call when dropped, so the next call waits the
/// delay from when this one FINISHED (`_update_stagger_timestamp`).
pub(crate) struct StaggerGuard {
    scope: String,
}

impl Drop for StaggerGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = stagger_state().lock() {
            let now = Instant::now();
            let slot = map.entry(self.scope.clone()).or_insert(now);
            if *slot < now {
                *slot = now;
            }
        }
    }
}

fn stagger_scope_for(stage: &str) -> String {
    if stage == "glossary" {
        "context:glossary".to_string()
    } else {
        "default".to_string()
    }
}

/// Waits this call's turn in its queue; Err when cancelled while waiting. Hold the returned
/// guard until the call is finished.
async fn wait_api_call_turn(
    ctx: &DispatchContext<'_>,
    delay_range: (f64, f64),
) -> Result<StaggerGuard> {
    let (guard, wait) = reserve_api_call_turn(ctx.stage, delay_range)?;
    if !wait.is_zero() {
        if let Some(eb) = ctx.bus {
            eb.log_stage(
                ctx.job_id,
                ctx.book_id,
                ctx.stage,
                "info",
                "pacing",
                format!(
                    "⏱️ Queued {} — sending API call in {:.1}s (API call delay)…",
                    ctx.tag,
                    wait.as_secs_f64()
                ),
                None,
            );
        }
        tokio::select! {
            _ = ctx.cancel.cancelled() => return Err(anyhow!("Cancelled")),
            _ = tokio::time::sleep(wait) => {}
        }
    }
    Ok(guard)
}

/// Reserves a call's turn in its stage's queue (the same queue and API call delay as every other
/// call): how long it must wait before it goes out, and the guard to hold until the call is
/// finished. Callers outside the completion dispatcher (Interactive Images' picture requests) use it
/// so their requests keep the API call delay range too.
pub(crate) fn reserve_api_call_turn(stage: &str, delay_range: (f64, f64)) -> Result<(StaggerGuard, Duration)> {
    let scope = stagger_scope_for(stage);
    let delay_secs = draw_delay_secs(delay_range.0, delay_range.1.max(delay_range.0));
    let wait = if delay_secs > 0.0 && delay_secs.is_finite() {
        let delay = Duration::from_secs_f64(delay_secs);
        let mut map = stagger_state()
            .lock()
            .map_err(|_| anyhow!("API pacing state poisoned"))?;
        let now = Instant::now();
        let (wait, slot) = plan_stagger(map.get(&scope).copied(), now, delay);
        map.insert(scope.clone(), slot);
        wait
    } else {
        Duration::ZERO
    };
    Ok((StaggerGuard { scope }, wait))
}

/// Resolve a fallback single API key for a provider from `provider_keys`, env vars, or global `api_key`.
pub fn resolve_api_key_for_provider(cfg: &ConfigStore, provider_id: &str) -> String {
    if let Ok(all) = cfg.get_all() {
        if let Some(pk) = all
            .get("provider_keys")
            .and_then(|v| v.as_object())
            .and_then(|m| m.get(provider_id))
            .and_then(|v| v.as_str())
        {
            if !pk.trim().is_empty() {
                return pk.trim().to_string();
            }
        }
    }
    let env_keys: &[&str] = match provider_id {
        "openai" => &["OPENAI_API_KEY"],
        "anthropic" => &["ANTHROPIC_API_KEY"],
        "gemini" => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "openrouter" => &["OPENROUTER_API_KEY"],
        "literouter" => &["LITEROUTER_API_KEY"],
        "deepseek" => &["DEEPSEEK_API_KEY"],
        "nvidia" => &["NVIDIA_API_KEY"],
        _ => &[],
    };
    for ek in env_keys {
        if let Ok(v) = std::env::var(ek) {
            if !v.trim().is_empty() {
                return v.trim().to_string();
            }
        }
    }
    // Providers from the built-in catalog name their own key variables (MISTRAL_API_KEY ...).
    if let Some(m) = glossarion_providers::manifest::builtin_manifests()
        .into_iter()
        .find(|m| m.id == provider_id)
    {
        for ek in &m.api_key_env {
            if let Ok(v) = std::env::var(ek) {
                if !v.trim().is_empty() {
                    return v.trim().to_string();
                }
            }
        }
    }
    // Replicate keeps its token in its own setting (`replicate_api_key`).
    if provider_id == "replicate" {
        if let Some(v) = cfg.get_str("replicate_api_key").filter(|v| !v.trim().is_empty()) {
            return v.trim().to_string();
        }
    }
    // The global key belongs to the provider it was entered for: never send it to a local server,
    // a sign-in route or a free tier that works without one.
    if glossarion_providers::keys::is_keyless_provider(provider_id) {
        return String::new();
    }
    cfg.get_str("api_key").unwrap_or_default()
}

/// Settings the provider adapters read (`azure_api_version`, `vertex_ai_location` ...), by key.
pub fn provider_settings_from_config(
    cfg: &ConfigStore,
) -> std::collections::BTreeMap<String, String> {
    let mut out = std::collections::BTreeMap::new();
    for key in [
        "azure_api_version",
        "google_cloud_credentials",
        "google_vision_credentials",
        "vertex_ai_location",
        "replicate_api_key",
        // Google Translate (Free and Cloud) translate into PySide6's OUTPUT_LANGUAGE, then
        // GLOSSARY_TARGET_LANGUAGE.
        "output_language",
        "glossary_target_language",
    ] {
        if let Some(v) = cfg.get_str(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty()) {
            out.insert(key.to_string(), v);
        }
    }
    // Glossarion falls back to the Vision credentials file for Vertex and Google Translate.
    if !out.contains_key("google_cloud_credentials") {
        if let Some(v) = out.get("google_vision_credentials").cloned() {
            out.insert("google_cloud_credentials".into(), v);
        }
    }
    // Request-shaping settings the adapters read (Gemini safety, OpenRouter routing and encoding),
    // with the Settings screen defaults.
    let s = crate::tsettings::Settings::new(cfg);
    for (key, default) in [("disable_gemini_safety", true), ("openrouter_accept_identity", false)] {
        out.insert(key.to_string(), if s.boolean(key, default) { "1" } else { "0" }.to_string());
    }
    out.insert(
        "gemini_safety_threshold".into(),
        s.string("gemini_safety_threshold", "BLOCK_NONE"),
    );
    out.insert(
        "openrouter_preferred_provider".into(),
        s.string("openrouter_preferred_provider", "Auto"),
    );
    // Long Decode (Gemini 4): auto / off / on (`gemini_long_decode`, GEMINI_LONG_DECODE).
    out.insert("gemini_long_decode".into(), s.string("gemini_long_decode", "auto"));
    if let Some(Value::Object(map)) = s.value("gemini_safety_category_thresholds") {
        if !map.is_empty() {
            out.insert(
                "gemini_safety_category_thresholds".into(),
                Value::Object(map).to_string(),
            );
        }
    }
    // Image / Video output mode (PySide6 `ENABLE_IMAGE_OUTPUT_MODE`, `ENABLE_VIDEO_OUTPUT_MODE`,
    // `NANOGPT_VIDEO_DURATION`, `NANOGPT_VIDEO_RESOLUTION`): NanoGPT's image and video APIs.
    use glossarion_core::output_mode;
    let flag = |on: bool| if on { "1" } else { "0" }.to_string();
    out.insert("image_output_mode".into(), flag(output_mode::image_output_enabled(cfg)));
    out.insert("video_output_mode".into(), flag(output_mode::video_output_enabled(cfg)));
    out.insert("nanogpt_video_duration".into(), output_mode::video_duration(cfg));
    out.insert("nanogpt_video_resolution".into(), output_mode::video_resolution(cfg));
    out
}

/// Request contexts whose reply is read as text even inside an image-output run.
fn text_only_context(context: KeyContext) -> bool {
    matches!(
        context,
        KeyContext::GlossaryExtraction
            | KeyContext::GlossaryRefinement
            | KeyContext::MultipassRefinement
            | KeyContext::RollingSummary
            | KeyContext::Metadata
            | KeyContext::AiTruncation
            | KeyContext::TruncationRetry
    )
}

/// The thinking settings of a picture request on a sign-in chat route.
pub(crate) fn chat_route_thinking(cfg: &ConfigStore, adapter: &AdapterKind) -> (Option<String>, Option<u32>) {
    resolve_thinking_params(cfg, if *adapter == AdapterKind::AuthGpt { "authgpt" } else { "authgem" }, "")
}

/// PySide6's media interception: in the Image / Video output mode (or with an image / video
/// model), an answer that is a media URL or a data URL is saved into the output folder and
/// becomes `[GENERATED_IMAGE:path]` / `[GENERATED_VIDEO:path]`.
async fn intercept_generated_media(
    settings: &std::collections::BTreeMap<String, String>,
    model: &str,
    text: &str,
) -> Option<Result<String>> {
    let on = |k: &str| settings.get(k).map(|v| v == "1").unwrap_or(false);
    let force_vision = on("force_vision");
    let mut video = on("video_output_mode");
    let mut image = on("image_output_mode") && !force_vision;
    if !force_vision && !video && glossarion_providers::media_output::is_video_gen_model(model) {
        video = true;
    }
    if !image && !video && !force_vision && glossarion_providers::media_output::is_image_gen_model(model) {
        image = true;
    }
    if !image && !video {
        return None;
    }
    glossarion_providers::media_output::media_reference(text)?;
    let dir = glossarion_providers::media_output::media_dir(settings);
    let client = reqwest::Client::new();
    match glossarion_providers::media_output::save_generated_media(&client, text, video, &dir).await {
        Ok(Some(marker)) => Some(Ok(marker)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

/// A saved key-pool entry as the rotator takes it.
pub(crate) fn pool_entry(item: profiles::RawPoolEntry, id: i64) -> KeyPoolEntry {
    KeyPoolEntry {
        id,
        keyless: glossarion_providers::keys::is_keyless_provider(&item.provider),
        name: item.name,
        provider: item.provider,
        api_key: item.api_key,
        model: item.model,
        custom_endpoint: item.custom_endpoint,
        enabled: item.enabled,
        cooldown_until: 0,
        temperature: item.temperature,
        reasoning_effort: item.reasoning_effort,
        thinking_budget: item.thinking_budget,
        max_output_tokens: item.max_output_tokens,
        cooldown_secs: item.cooldown_secs,
        api_call_delay_ms: item.api_call_delay_ms,
        api_call_delay_max_ms: item.api_call_delay_max_ms,
        disabled_contexts: item.disabled_contexts,
        request_parameters: item.request_parameters,
        disable_schedule: item.disable_schedule,
        queue_schedule: item.queue_schedule,
        ..Default::default()
    }
}

fn raw_entries_to_pool(
    raw: Vec<profiles::RawPoolEntry>,
    start_id: &mut i64,
    context: Option<KeyContext>,
) -> Vec<KeyPoolEntry> {
    let mut out = Vec::new();
    for item in raw {
        let entry = pool_entry(item, *start_id);
        if entry.is_eligible_for(context) {
            out.push(entry);
            *start_id += 1;
        }
    }
    out
}

/// The main key's Request Queue schedule (request_queue_schedule).
fn main_queue_schedule(cfg: &ConfigStore) -> Option<serde_json::Value> {
    cfg.get(glossarion_providers::schedule::MAIN_QUEUE_CONFIG_KEY)
        .ok()
        .flatten()
        .filter(|v| v.is_object() || v.is_string())
}

#[derive(Default)]
struct QueueEpisode {
    waiting: usize,
    started: Option<std::time::Instant>,
    announced: HashSet<i64>,
    last_log: Option<std::time::Instant>,
}

fn queue_episode() -> &'static Mutex<QueueEpisode> {
    static E: OnceLock<Mutex<QueueEpisode>> = OnceLock::new();
    E.get_or_init(|| Mutex::new(QueueEpisode::default()))
}

/// One start line per target and one progress line per 3 minutes for all waiting requests together.
struct QueueGuard;

impl Drop for QueueGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = queue_episode().lock() {
            g.waiting = g.waiting.saturating_sub(1);
            if g.waiting == 0 {
                g.started = None;
                g.announced.clear();
                g.last_log = None;
            }
        }
    }
}

/// Request Queue: block until until (the earliest end of the queue windows), cancel-aware.
async fn wait_for_queue_window(
    ctx: &DispatchContext<'_>,
    until: chrono::DateTime<chrono::Utc>,
) -> Result<()> {
    use glossarion_providers::schedule as sched;
    let log = |msg: String| {
        if let Some(eb) = ctx.bus {
            eb.log_stage(ctx.job_id, ctx.book_id, "api", "info", "request_queue", msg, None);
        }
    };
    let now = chrono::Utc::now();
    if until <= now {
        return Ok(());
    }
    let announce = {
        let mut g = queue_episode().lock().unwrap();
        if g.waiting == 0 {
            g.started = Some(std::time::Instant::now());
            g.announced.clear();
            g.last_log = Some(std::time::Instant::now());
        }
        g.waiting += 1;
        g.announced.insert(until.timestamp())
    };
    let _guard = QueueGuard;
    if announce {
        let secs = (until - now).num_seconds() as f64;
        log(format!(
            "⏳ Request Queue ({}): waiting {} — requests start at {} (local) / {} UTC",
            ctx.tag,
            sched::format_wait(secs, true),
            sched::format_clock(until, "local", now),
            sched::format_clock(until, "UTC", now),
        ));
    }
    loop {
        let now = chrono::Utc::now();
        if now >= until {
            return Ok(());
        }
        let line = {
            let mut g = queue_episode().lock().unwrap();
            let due = g
                .last_log
                .map(|t| t.elapsed().as_secs() >= sched::LOG_INTERVAL_SECONDS)
                .unwrap_or(true);
            if due {
                g.last_log = Some(std::time::Instant::now());
                let waited = g.started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                Some(format!(
                    "⏳ Request Queue ({}): waited {}, {} left (starts {} local)",
                    ctx.tag,
                    sched::format_wait(waited, false),
                    sched::format_wait((until - now).num_seconds() as f64, true),
                    sched::format_clock(until, "local", now),
                ))
            } else {
                None
            }
        };
        if let Some(l) = line {
            log(l);
        }
        let remaining = (until - now).to_std().unwrap_or(Duration::from_millis(500));
        tokio::select! {
            _ = ctx.cancel.cancelled() => return Err(anyhow!("Cancelled")),
            _ = tokio::time::sleep(remaining.min(Duration::from_millis(500))) => {}
        }
    }
}

#[derive(Clone)]
pub struct ContextRotators {
    pub primary_pool_name: String,
    pub primary: KeyRotator,
    pub fallback: KeyRotator,
    pub truncation: KeyRotator,
    pub context: KeyContext,
}

/// Build context-aware primary, fallback, and truncation key rotators honoring every pool's
/// `use_*` enable toggle, `force_key_rotation`, `rotation_frequency`, and `disabled_contexts`.
pub fn build_context_rotators(
    cfg: &ConfigStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    context: KeyContext,
    default_model_spec: &str,
) -> ContextRotators {
    let force_rot = cfg.get_bool_any(&["force_key_rotation"], true);
    let rot_freq = cfg.get_u64_any(&["rotation_frequency"], 1).max(1) as usize;
    let mut next_id = 1i64;

    // 1. Check dedicated pool for this context (with glossary_refinement -> glossary fallback)
    let mut primary_entries = Vec::new();
    let mut primary_pool_name = "default".to_string();

    let candidate_pools: Vec<&str> = match context {
        KeyContext::GlossaryRefinement => vec!["glossary_refinement", "glossary", "multi"],
        KeyContext::GlossaryExtraction => vec!["glossary", "multi"],
        KeyContext::MultipassRefinement => vec!["refinement", "multi"],
        KeyContext::QaScan => vec!["qa_scan", "multi"],
        KeyContext::AiTruncation => vec!["ai_truncation_detection", "qa_scan", "multi"],
        KeyContext::Metadata => vec!["metadata", "multi"],
        KeyContext::RollingSummary => vec!["rolling_summary", "multi"],
        KeyContext::TruncationRetry => vec!["truncation_retry", "multi"],
        KeyContext::Translation => vec!["multi"],
        KeyContext::Inpainter => vec!["inpainter", "multi"],
        KeyContext::Transcription => vec!["transcription", "multi"],
        KeyContext::SubtitleOcr => vec!["qa_scan", "multi"],
        KeyContext::Fallback => vec!["fallback"],
    };

    for pid in candidate_pools {
        if let Ok((enabled, raw)) = profiles::list_raw_pool_entries(cfg, pid) {
            if enabled && !raw.is_empty() {
                let eligible = raw_entries_to_pool(raw, &mut next_id, Some(context));
                if !eligible.is_empty() {
                    primary_entries = eligible;
                    primary_pool_name = pid.to_string();
                    break;
                }
            }
        }
    }

    // If no pool is enabled/populated, synthesize a single entry from provider_keys / env / api_key
    if primary_entries.is_empty() {
        let (manifest_id, requires_key) = {
            let reg = providers.lock().unwrap();
            let (m, _) = reg.resolve_model(default_model_spec);
            (m.id.clone(), m.requires_api_key)
        };
        let single_key = resolve_api_key_for_provider(cfg, &manifest_id);
        let custom_ep = if cfg.get_bool_any(&["use_custom_openai_endpoint"], false) {
            cfg.get_str_any(&["openai_base_url", "custom_endpoint"])
                .unwrap_or_default()
        } else {
            String::new()
        };
        primary_entries.push(KeyPoolEntry {
            id: next_id,
            name: format!("Main({manifest_id})"),
            provider: manifest_id,
            api_key: single_key,
            model: String::new(),
            custom_endpoint: custom_ep,
            enabled: true,
            cooldown_secs: 30,
            keyless: !requires_key,
            queue_schedule: main_queue_schedule(cfg),
            ..Default::default()
        });
        next_id += 1;
        primary_pool_name = "main".into();
    }

    // 2. Fallback pool (only when `use_fallback_keys` is enabled!)
    let mut fallback_entries = Vec::new();
    if let Ok((fb_enabled, raw)) = profiles::list_raw_pool_entries(cfg, "fallback") {
        if fb_enabled && !raw.is_empty() {
            fallback_entries = raw_entries_to_pool(raw, &mut next_id, Some(context));
        }
    }
    // Optional main-key fallback if `use_main_key_fallback` is true and primary is a multi-key pool
    if cfg.get_bool_any(&["use_main_key_fallback"], true) && primary_pool_name != "main" {
        let (manifest_id, requires_key) = {
            let reg = providers.lock().unwrap();
            let (m, _) = reg.resolve_model(default_model_spec);
            (m.id.clone(), m.requires_api_key)
        };
        let main_k = resolve_api_key_for_provider(cfg, &manifest_id);
        if !main_k.is_empty() || !requires_key {
            fallback_entries.push(KeyPoolEntry {
                id: next_id,
                name: format!("MainFallback({manifest_id})"),
                provider: manifest_id,
                api_key: main_k,
                enabled: true,
                cooldown_secs: 30,
                keyless: !requires_key,
                queue_schedule: main_queue_schedule(cfg),
                ..Default::default()
            });
            next_id += 1;
        }
    }

    // 3. Dedicated truncation retry pool (only when `use_truncation_retry_keys` is enabled)
    let mut trunc_entries = Vec::new();
    if let Ok((tr_enabled, raw)) = profiles::list_raw_pool_entries(cfg, "truncation_retry") {
        if tr_enabled && !raw.is_empty() {
            trunc_entries =
                raw_entries_to_pool(raw, &mut next_id, Some(KeyContext::TruncationRetry));
        }
    }

    ContextRotators {
        primary_pool_name,
        primary: KeyRotator::with_rotation(primary_entries, force_rot, rot_freq),
        fallback: KeyRotator::with_rotation(fallback_entries, true, 1),
        truncation: KeyRotator::with_rotation(trunc_entries, true, 1),
        context,
    }
}

pub fn is_fatal_auth_error(msg: &str) -> bool {
    let lc = msg.to_ascii_lowercase();
    lc.contains("401")
        || lc.contains("unauthorized")
        || lc.contains("invalid api key")
        || lc.contains("sign in required")
        || lc.contains("not signed in")
        || lc.contains("did not return an access token")
        || lc.contains("authentication failed")
        || lc.contains("session ended")
        || lc.contains("needs a google sign-in")
}

pub fn is_rate_limit_error(msg: &str) -> bool {
    let lc = msg.to_ascii_lowercase();
    lc.contains("429")
        || lc.contains("too many requests")
        || lc.contains("rate limit")
        || lc.contains("rate_limit")
        || lc.contains("quota")
        || lc.contains("resource_exhausted")
}

pub fn is_retryable_error(msg: &str) -> bool {
    let lc = msg.to_ascii_lowercase();
    is_rate_limit_error(&lc)
        || lc.contains("500")
        || lc.contains("502")
        || lc.contains("503")
        || lc.contains("504")
        || lc.contains("timeout")
        || lc.contains("timed out")
        || lc.contains("stalled")
        || lc.contains("connection")
        || lc.contains("overloaded")
        || lc.contains("empty response")
        || lc.contains("error reply instead of a translation")
        || lc.contains("part way with an error")
        || lc.contains("sent no answer")
}

/// The primary pool's next key, skipping the keys in `failed_ids` (keys that already failed this
/// request in the current round). When none of the others can be picked the round is over: the
/// set empties and the pick is made from the whole pool.
///
/// `signed_out_ids`: keys whose account is not signed in, skipped for the whole request.
fn pick_untried_primary(
    rot: &KeyRotator,
    context: KeyContext,
    failed_ids: &mut HashSet<i64>,
    signed_out_ids: &HashSet<i64>,
) -> PoolPick {
    if !failed_ids.is_empty() {
        let skip: HashSet<i64> = failed_ids.union(signed_out_ids).copied().collect();
        if let PoolPick::Ready(entry) = rot.pick_for(Some(context), &skip) {
            return PoolPick::Ready(entry);
        }
        failed_ids.clear();
    }
    rot.pick_for(Some(context), signed_out_ids)
}

/// After a retryable failure on primary key `failed_id`: whether another key this request has not
/// tried yet is ready, so the request moves to it at once. A server error (`count_failure`: no
/// rate limit, which rests the key instead) adds the key to `failed_ids`; when no untried key is
/// ready the set empties, the caller backs off once and the next round starts.
fn another_untried_primary_ready(
    rot: &KeyRotator,
    context: KeyContext,
    failed_ids: &mut HashSet<i64>,
    failed_id: i64,
    count_failure: bool,
) -> bool {
    if count_failure {
        failed_ids.insert(failed_id);
    }
    let mut skip = failed_ids.clone();
    skip.insert(failed_id);
    let ready = rot.has_ready(Some(context), &skip);
    if !ready {
        failed_ids.clear();
    }
    ready
}

/// Legacy-parity exponential backoff with jitter: `min(base * 2^attempt + uniform(0..1), cap)`.
fn compute_exponential_backoff_ms(attempt: usize, base_secs: f64, cap_secs: f64) -> u64 {
    let exp = base_secs * (1u64 << attempt.min(6)) as f64;
    let jitter: f64 = rand::random::<f64>(); // [0.0, 1.0)
    let secs = (exp + jitter).min(cap_secs).max(0.5);
    (secs * 1000.0) as u64
}

pub fn is_safety_finish_reason(fr: Option<&str>) -> bool {
    let Some(raw) = fr else {
        return false;
    };
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "content_filter" | "safety" | "prohibited_content" | "recitation" | "refusal" | "blocklist"
    )
}

/// The answer checks Glossarion's `UnifiedClient` applies to every response, read from Settings with
/// the Settings screen defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponseChecks {
    /// "Refusal Pattern Length Limit": only answers shorter than this are checked for refusal phrases.
    pub refusal_length_limit: usize,
    /// Off "Disable Empty Response = Safety Filter Check": an empty answer counts as a safety block.
    pub empty_is_safety_block: bool,
    /// "Unknown Finish as Prohibited": an answer without a finish reason counts as prohibited content.
    pub missing_finish_is_prohibited: bool,
    /// "Forced Truncation Seconds".
    pub forced_truncation_seconds: i64,
    /// "Mark Glossary Forced Truncation as Complete".
    pub glossary_forced_truncation_complete: bool,
}

impl ResponseChecks {
    pub fn load(cfg: &ConfigStore) -> Self {
        let s = crate::tsettings::Settings::new(cfg);
        let limit = s.int("refusal_pattern_length_limit", 1000);
        Self {
            refusal_length_limit: if limit <= 0 { 1000 } else { limit as usize },
            empty_is_safety_block: !s.boolean("disable_empty_safety_heuristic", true),
            missing_finish_is_prohibited: s.boolean("unknown_finish_as_prohibited", false),
            forced_truncation_seconds: s.int("forced_truncation_seconds", 3).max(0),
            glossary_forced_truncation_complete: s.boolean("mark_glossary_forced_truncation_complete", false),
        }
    }

    /// The finish reason a response is blocked with, or `None` (Glossarion's `_detect_safety_filter`
    /// order: a missing finish reason forced to `prohibited_content`, an explicit block, then the
    /// empty-response heuristic, which skips truncation and error finish reasons).
    pub fn blocked_finish_reason(&self, text: &str, finish_reason: Option<&str>) -> Option<String> {
        let normalized = finish_reason.map(|f| f.trim().to_ascii_lowercase()).unwrap_or_default();
        if self.missing_finish_is_prohibited && normalized.is_empty() {
            return Some("prohibited_content".into());
        }
        if is_safety_finish_reason(finish_reason) {
            return Some(finish_reason.unwrap_or("safety").to_string());
        }
        const NON_SAFETY: &[&str] = &[
            "error",
            "length",
            "max_tokens",
            "max_length",
            "truncated",
            "incomplete",
            "stop_sequence_limit",
            "malformed_function_call",
            "other_error",
            "unexpected_tool_call",
        ];
        if self.empty_is_safety_block && text.trim().is_empty() && !NON_SAFETY.contains(&normalized.as_str()) {
            return Some(if normalized.is_empty() { "empty".into() } else { normalized });
        }
        None
    }

    /// Forced Truncation on a glossary request: with "Mark Glossary Forced Truncation as Complete" the
    /// stopped answer ends with `stop` instead of counting as truncated.
    pub fn complete_glossary_forced_truncation(&self, stage: &str, resp: &mut CompletionResponse) -> bool {
        if self.glossary_forced_truncation_complete
            && resp.forced_truncated
            && stage.to_ascii_lowercase().contains("glossary")
        {
            resp.forced_truncated = false;
            resp.finish_reason = Some("stop".into());
            return true;
        }
        false
    }
}

pub fn is_truncated_finish_reason(fr: Option<&str>) -> bool {
    let Some(raw) = fr else {
        return false;
    };
    // "continuation": a Gemini 4 decode hop that ended at 65,536 tokens with Long Decode off
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "length"
            | "max_tokens"
            | "max_output_tokens"
            | "max_length"
            | "incomplete"
            | "truncated"
            | "stop_sequence_limit"
            | "continuation"
    )
}

pub fn parse_retry_after_secs(msg: &str) -> Option<u64> {
    let idx = msg.find("retry_after=")?;
    let rest = &msg[idx + "retry_after=".len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let secs = digits.parse::<u64>().ok()?;
    Some(secs.clamp(1, 300))
}

/// The wait a rate-limited server asked for (`retry_after=Ns` in the error), honoured up to
/// `RETRY_AFTER_MAX_SECONDS` like Glossarion's `_server_retry_after`.
pub fn server_retry_after_secs(msg: &str) -> Option<u64> {
    let idx = msg.find("retry_after=")?;
    let rest = &msg[idx + "retry_after=".len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let secs = digits.parse::<u64>().ok()?;
    Some(secs.clamp(1, glossarion_providers::http_settings::RETRY_AFTER_MAX_SECONDS))
}

/// "Use HTTP-only for OpenRouter/NVIDIA (Bypass SDK)": the provider requests that Glossarion then
/// sends over its direct HTTP path instead of the OpenAI SDK.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpOnlyRoute {
    OpenRouter,
    Nvidia,
}

pub fn http_only_route(enabled: bool, provider_id: &str) -> Option<HttpOnlyRoute> {
    if !enabled {
        return None;
    }
    match provider_id {
        "openrouter" => Some(HttpOnlyRoute::OpenRouter),
        "nvidia" => Some(HttpOnlyRoute::Nvidia),
        _ => None,
    }
}

/// The direct HTTP paths answer in one JSON response (no stream); NVIDIA's
/// (`_send_nvidia_http`) sends only the model, messages, temperature and max_tokens.
pub fn apply_http_only(req: &mut CompletionRequest, route: HttpOnlyRoute) {
    req.stream = false;
    if route == HttpOnlyRoute::Nvidia {
        req.top_p = None;
        req.top_k = None;
        req.frequency_penalty = None;
        req.presence_penalty = None;
        req.stop_sequences = None;
        req.logit_bias = None;
        req.reasoning_effort = None;
        req.thinking_budget = None;
        req.extra_params = None;
    }
}

/// Resolve provider-appropriate `(reasoning_effort, thinking_budget)` from `ConfigStore`,
/// honoring `taxonomy.json` UI defaults when a key has not yet been written to SQLite,
/// while treating explicit `"off"` / `"none"` values as intentionally disabled. `model` is the one
/// the request goes to: only Gemini 2 and 2.5 read the Gemini thinking budget.
pub fn resolve_thinking_params(
    cfg: &ConfigStore,
    provider_id: &str,
    model: &str,
) -> (Option<String>, Option<u32>) {
    let cfg_effort_or = |k: &str, default_val: &str| -> Option<String> {
        let raw = cfg.get_str(k).unwrap_or_else(|| default_val.to_string());
        let trimmed = raw.trim();
        if trimmed.is_empty() || matches!(trimmed.to_ascii_lowercase().as_str(), "off" | "none") {
            None
        } else {
            Some(trimmed.to_string())
        }
    };
    let cfg_effort_opt = |k: &str| -> Option<String> {
        cfg.get_str(k).and_then(|s| {
            let t = s.trim();
            if t.is_empty() || matches!(t.to_ascii_lowercase().as_str(), "off" | "none") {
                None
            } else {
                Some(t.to_string())
            }
        })
    };
    let cfg_u32_or = |k: &str, default_val: u64| -> Option<u32> {
        let v = cfg.get_u64_any(&[k], default_val);
        (v > 0).then_some(v as u32)
    };
    let cfg_i64_budget = |k: &str| -> Option<u32> {
        match cfg.get(k).ok().flatten() {
            Some(serde_json::Value::Number(n)) => n
                .as_i64()
                .filter(|&v| v > 0)
                .map(|v| v as u32),
            Some(serde_json::Value::String(s)) => s
                .trim()
                .parse::<i64>()
                .ok()
                .filter(|&v| v > 0)
                .map(|v| v as u32),
            _ => None,
        }
    };

    match provider_id {
        "anthropic" | "authcd" => {
            if cfg.get_bool_any(&["enable_anthropic_thinking"], false) {
                (
                    cfg_effort_or("anthropic_effort", "medium"),
                    cfg_u32_or("anthropic_thinking_budget", 10_000),
                )
            } else {
                (None, None)
            }
        }
        "gemini" | "authgem" => {
            // a thinking budget of 0 turns thinking off too, for a model that uses a budget
            // (the Gemini app's models all use levels)
            let by_level = provider_id == "authgem" || glossarion_providers::long_decode::uses_thinking_level(model);
            let budget = cfg.get("thinking_budget").ok().flatten();
            let budget_off = !by_level && budget.is_some_and(|v| v.as_i64() == Some(0) || v.as_str().map(str::trim) == Some("0"));
            if cfg.get_bool_any(&["enable_gemini_thinking"], true) && !budget_off {
                (
                    cfg_effort_or("thinking_level", "high"),
                    cfg_i64_budget("thinking_budget"),
                )
            } else {
                (None, None)
            }
        }
        "deepseek" => {
            if cfg.get_bool_any(&["enable_deepseek_thinking"], true) {
                (cfg_effort_or("deepseek_effort", "high"), None)
            } else {
                (None, None)
            }
        }
        // Grok reasoning cannot be switched off: thinking off is its lowest effort (the adapter
        // sends `low` when no effort is given), thinking on defaults to `high`.
        "authgrok" => {
            if cfg.get_bool_any(&["enable_gpt_thinking"], true) {
                (cfg_effort_or("gpt_effort", "high"), None)
            } else {
                (None, None)
            }
        }
        "openai" | "openrouter" | "nvidia" | "authnd" | "literouter" | "authgpt" => {
            if cfg.get_bool_any(&["enable_gpt_thinking"], true) {
                let eff = if cfg.get_str("gpt_effort").is_some() {
                    cfg_effort_opt("gpt_effort")
                } else {
                    cfg_effort_opt("reasoning_effort").or_else(|| Some("medium".to_string()))
                };
                let bud = if provider_id == "openrouter"
                    && cfg.get_bool_any(&["openrouter_use_reasoning_tokens"], false)
                {
                    cfg_u32_or("gpt_reasoning_tokens", 2_000)
                } else {
                    None
                };
                (eff, bud)
            } else {
                (None, None)
            }
        }
        _ => {
            if cfg.get_bool_any(&["pass_thinking_all_openai"], false)
                && cfg.get_bool_any(&["enable_gpt_thinking"], true)
            {
                let eff = if cfg.get_str("gpt_effort").is_some() {
                    cfg_effort_opt("gpt_effort")
                } else {
                    cfg_effort_opt("reasoning_effort").or_else(|| Some("medium".to_string()))
                };
                (eff, None)
            } else {
                (cfg_effort_opt("reasoning_effort"), cfg_i64_budget("thinking_budget"))
            }
        }
    }
}

/// The provider whose thinking settings a request follows: Gemini on Vertex AI uses the Gemini ones.
fn thinking_provider<'a>(manifest: &'a glossarion_providers::ProviderManifest, model: &str) -> &'a str {
    let model = model.to_ascii_lowercase();
    match manifest.adapter {
        AdapterKind::Vertex | AdapterKind::AuthGemVertex if model.contains("gemini") && !model.contains("image") => {
            "gemini"
        }
        _ => &manifest.id,
    }
}

/// The thinking settings of one request (`req.reasoning_effort`, `req.thinking_budget`), for the
/// provider and model of the key it goes out with. Gemini thinking that is off goes out as the effort
/// `off` (the Gemini adapters send what the model takes for it): a request without any thinking
/// settings thinks at the model's default level.
fn apply_thinking(
    cfg: &ConfigStore,
    stage: &str,
    tag: &str,
    manifest: &glossarion_providers::ProviderManifest,
    key: &KeyPoolEntry,
    req: &mut CompletionRequest,
) {
    // Resolve thinking/reasoning params for the ACTUAL chosen key's provider (handles
    // cross-provider key pools, fallback keys, metadata, glossary, refinement, etc.)
    // unless this stage explicitly disabled thinking in Settings.
    let stage_thinking_disabled = (stage == "manga_ocr"
        && cfg.get_bool_any(
            &["manga_settings.ocr.manga_ocr_disable_thinking"],
            true,
        ))
        || (stage == "manga_manual_translate"
            && cfg.get_bool_any(
                &["manga_settings.manual_edit.translate_this_text_disable_thinking"],
                true,
            ))
        || (stage == "glossary"
            && cfg.get_bool_any(
                &["disable_glossary_thinking", "glossary_disable_thinking"],
                false,
            ));
    if !stage_thinking_disabled {
        // Book title, metadata and TOC requests think a little (Lightweight thinking level)
        // when their "skip thinking" switch is on.
        let thinking_provider = thinking_provider(manifest, &req.model);
        let (resolved_eff, resolved_bud) =
            if crate::request_settings::lightweight_context(cfg, stage, tag).is_some() {
                crate::request_settings::lightweight_thinking(cfg, thinking_provider, &req.model)
            } else {
                resolve_thinking_params(cfg, thinking_provider, &req.model)
            };
        req.reasoning_effort = resolved_eff;
        req.thinking_budget = resolved_bud;
    }
    let gemini = matches!(manifest.adapter, AdapterKind::Gemini | AdapterKind::Vertex | AdapterKind::AuthGemVertex)
        && req.model.to_ascii_lowercase().contains("gemini");
    if let Some(ref re) = key.reasoning_effort {
        if matches!(re.to_ascii_lowercase().as_str(), "off" | "none") {
            req.reasoning_effort = None;
            if gemini {
                req.thinking_budget = None;
            }
        } else {
            req.reasoning_effort = Some(re.clone());
        }
    }
    if let Some(tb) = key.thinking_budget {
        req.thinking_budget = if tb == 0 { None } else { Some(tb) };
    }
    if gemini && req.reasoning_effort.is_none() && req.thinking_budget.is_none() {
        req.reasoning_effort = Some("off".into());
    }
}

pub struct DispatchContext<'a> {
    pub config: &'a ConfigStore,
    pub providers: &'a Arc<Mutex<ProviderRegistry>>,
    pub rotators: &'a ContextRotators,
    pub default_model_spec: &'a str,
    pub base_req: &'a CompletionRequest,
    pub max_retries: usize,
    pub cancel: &'a CancellationToken,
    /// The run's graceful stop. It ends a request still in its provider's setup (a local proxy
    /// start, a login): nothing has been sent, so it is not in flight. A sent request finishes.
    pub soft_stop: Option<&'a AtomicBool>,
    pub bus: Option<&'a EventBus>,
    pub job_id: &'a str,
    pub book_id: &'a str,
    pub stage: &'a str,
    pub tag: &'a str,
    pub chapter_key: &'a str,
    pub allow_streaming: bool,
    pub check_refusals: bool,
    pub retry_truncated: bool,
}

/// A graceful stop arrived while the provider was still in its setup: nothing was sent.
#[derive(Debug)]
pub struct SetupStopped;

impl std::fmt::Display for SetupStopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Stopped before the request was sent")
    }
}

impl std::error::Error for SetupStopped {}

/// Run `work`, which sends nothing yet (a sign-in, a local proxy start), unless a graceful stop
/// (`soft_stop`) ends it with [`SetupStopped`]. The stop is checked before every step of the work:
/// a request that waited for another one's sign-in never starts its own after a stop.
pub async fn until_soft_stop(
    work: impl std::future::Future<Output = Result<()>>,
    soft_stop: Option<&AtomicBool>,
) -> Result<()> {
    let stopped = || soft_stop.is_some_and(|s| s.load(Ordering::SeqCst));
    tokio::pin!(work);
    let mut poll = tokio::time::interval(Duration::from_millis(100));
    poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        let step = std::future::poll_fn(|cx| {
            if stopped() {
                return std::task::Poll::Ready(Err(anyhow::Error::new(SetupStopped)));
            }
            work.as_mut().poll(cx)
        });
        tokio::select! {
            result = step => return result,
            _ = poll.tick(), if soft_stop.is_some() => {}
        }
    }
}

/// The provider's setup (`prepare`: a local proxy start), then the request. A graceful
/// stop (`soft_stop`) ends the setup with [`SetupStopped`]: the request is not in flight yet.
/// Once it is sent only a hard stop (the caller's cancel token) ends it.
pub async fn send_after_setup(
    adapter: &dyn ModelProvider,
    req: &CompletionRequest,
    on_delta: Option<StreamCallback>,
    soft_stop: Option<&AtomicBool>,
) -> Result<CompletionResponse> {
    until_soft_stop(adapter.prepare(req, on_delta.clone()), soft_stop).await?;
    adapter.complete_stream(req.clone(), on_delta).await
}

/// Auto Redaction: `<Context_0001>` in place of every listed word of this request. None while it is off, for the
/// glossary's own requests, and when nothing in the request is listed.
fn redact_request(cfg: &ConfigStore, context: &str, req: &mut CompletionRequest) -> Option<Redaction> {
    if context.contains("glossary") {
        return None;
    }
    let words = glossarion_core::auto_redaction::active_words(cfg)?;
    let mut redaction = Redaction::for_texts(
        std::iter::once(req.system_prompt.as_str())
            .chain(req.messages.iter().map(|m| m.content.as_str()))
            .chain(req.assistant_prefill.as_deref()),
    );
    req.system_prompt = redaction.redact(&words, &req.system_prompt);
    for message in &mut req.messages {
        message.content = redaction.redact(&words, &message.content);
    }
    if let Some(prefill) = req.assistant_prefill.take() {
        req.assistant_prefill = Some(redaction.redact(&words, &prefill));
    }
    // kept without a match too: a word of an earlier request can come back out of the history
    Some(redaction)
}

/// A request took longer than "Timeout After".
#[derive(Debug)]
pub struct RequestTimedOut(Duration);

impl std::fmt::Display for RequestTimedOut {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "API call timed out after {} seconds", self.0.as_secs())
    }
}

impl std::error::Error for RequestTimedOut {}

/// [`send_after_setup`] for an account that is signed in, ended by `time_limit` with
/// [`RequestTimedOut`]. When the server refuses the login and it cannot be renewed, nothing is in
/// flight any more: sign in again (stoppable) and send once more. The time the user needs for that
/// does not count.
pub async fn send_signed_in(
    adapter: &dyn ModelProvider,
    req: &CompletionRequest,
    on_delta: Option<StreamCallback>,
    soft_stop: Option<&AtomicBool>,
    may_open_browser: bool,
    time_limit: Option<Duration>,
) -> Result<CompletionResponse> {
    let send = || async {
        let request = send_after_setup(adapter, req, on_delta.clone(), soft_stop);
        match time_limit {
            Some(limit) => tokio::time::timeout(limit, request).await.unwrap_or_else(|_| Err(RequestTimedOut(limit).into())),
            None => request.await,
        }
    };
    match send().await {
        Err(e) if may_open_browser && matches!(sign_in_error(&e), Some(SignInError::Needed(_))) => {
            until_soft_stop(adapter.sign_in(req, true, on_delta.clone()), soft_stop).await?;
            send().await
        }
        result => result,
    }
}

/// A safety block or refusal: the error message plus the text the provider did return, which
/// Save Prohibited Results writes to the chapter (`_failure_output_for_save`).
#[derive(Debug, Clone)]
pub struct BlockedResponse {
    pub reason: String,
    pub text: String,
}

impl std::fmt::Display for BlockedResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for BlockedResponse {}

#[derive(Debug, Clone)]
pub struct DispatchResult {
    pub response: CompletionResponse,
    pub key_label: String,
    pub provider_id: String,
    pub model_id: String,
    pub elapsed_secs: f64,
    pub used_fallback: bool,
}

/// `requested` (the model spec a request used), or the model that really answered when the
/// provider reports another one in `response_model`: authgem/ (the Gemini app) swaps a model the
/// account cannot use and reports the one that answered as `authgem/<name>`.
pub fn served_model_spec(response_model: &str, requested: String) -> String {
    let Some(name) = response_model.strip_prefix("authgem/") else {
        return requested;
    };
    if name.is_empty() {
        return requested;
    }
    match requested.split_once('/') {
        Some((prefix, _)) if prefix.to_ascii_lowercase().starts_with("authgem") => {
            format!("{prefix}/{name}")
        }
        _ => requested,
    }
}

/// Unified, zero-leakage, cross-provider-aware completion dispatcher with:
/// - Fresh `CompletionRequest` clone per attempt (never leaks Key #1 overrides onto Key #2)
/// - Dynamic provider adapter resolution per key (supports cross-provider fallback & multi-provider pools)
/// - True SSE streaming with live `content`/`thinking` WebSocket deltas & `RepetitionWatch`
/// - Zero-sleep rotation when healthy keys are available; shortest-cooldown wait when all keys are cooling
/// - Immediate escalation to `fallback` pool on safety blocks & AI refusal patterns
/// - Automatic `truncation_retry` recovery on `finish_reason = length/max_tokens`
/// - Full verbose stage logging + optional debug payload dumps
pub async fn dispatch_completion(ctx: DispatchContext<'_>) -> Result<DispatchResult> {
    // Settings the browser/proxy providers read at request time (Vertex location, AuthGem
    // project, AuthZA access mode).
    if let Ok(all) = ctx.config.get_all() {
        glossarion_providers::provider_settings::apply(&all);
        // Settings > HTTP & Proxy: timeouts, pool, Retry-After policy, AuthND helpers, Tor.
        glossarion_providers::http_settings::apply(&all);
    }
    let http = glossarion_providers::http_settings::current();
    let chunk_timeout = http.chunk_timeout();
    let max_timeout_retries = http.timeout_retries();
    let mut timeout_retries_used = 0usize;
    // "Show Debug Buttons" is Glossarion's debug mode: extra retry and payload notices in the log.
    let debug_mode = ctx.config.get_bool_any(&["show_debug_buttons"], false);
    let attempts = ctx.max_retries.max(1);
    let mut last_err = anyhow!("No attempts executed");
    let mut escalate_to_fallback = false;
    let mut escalate_to_truncation = false;
    let mut tried_fallback_ids: HashSet<i64> = HashSet::new();
    let mut tried_trunc_ids: HashSet<i64> = HashSet::new();
    // Primary keys that failed this request in the current round with a retryable error that is no
    // rate limit (5xx, empty answer, dropped stream): skipped until every usable key had its turn.
    let mut failed_primary_ids: HashSet<i64> = HashSet::new();
    // Primary keys whose account is not signed in: another key of the pool answers instead.
    let mut signed_out_ids: HashSet<i64> = HashSet::new();
    let mut trunc_retries_used = 0usize;
    let max_trunc_retries = ctx
        .config
        .get_u64_any(&["truncation_retry_attempts"], 3)
        .clamp(0, 3) as usize;
    let enable_streaming =
        ctx.allow_streaming && ctx.config.get_bool_any(&["enable_streaming"], true);
    let stream_thinking_logs = ctx.config.get_bool_any(&["stream_thinking_logs"], true);
    let save_payloads = ctx
        .config
        .get_bool_any(&["debug_payload_logging", "save_payloads"], false);
    let disable_refusal_checks = ctx.config.get_bool_any(&["disable_refusal_checks"], true);
    let mut response_checks = ResponseChecks::load(ctx.config);
    // "Treat Missing Finish Reason as Prohibited" (`missing_finish_as_prohibited`) is the same
    // switch as `unknown_finish_as_prohibited`.
    response_checks.missing_finish_is_prohibited |=
        crate::request_settings::missing_finish_is_prohibited(ctx.config, None);
    let custom_refusal_patterns: Vec<String> = ctx
        .config
        .get("refusal_patterns")
        .ok()
        .flatten()
        .and_then(|v| v.as_array().cloned())
        .map(|arr| {
            arr.into_iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    // Fallback Key Shuffle: a fallback key still inside its own API call delay is skipped for the
    // next one; when every key was skipped the dispatcher waits as usual.
    let fallback_shuffle = ctx.config.get_bool_any(&["fallback_key_shuffle"], false);
    let mut shuffled_ids: HashSet<i64> = HashSet::new();
    let mut shuffle_exhausted = false;

    let total_budget_attempts =
        attempts + ctx.rotators.fallback.len() * 2 + max_trunc_retries + max_timeout_retries + 2;

    for attempt in 0..total_budget_attempts {
        if ctx.cancel.is_cancelled() {
            return Err(anyhow!("Cancelled"));
        }
        let fallback_skip: HashSet<i64> = tried_fallback_ids.union(&shuffled_ids).copied().collect();

        // Select pool & entry
        let (pool_tag, is_fallback, is_trunc, chosen_entry): (&str, bool, bool, KeyPoolEntry) =
            if escalate_to_truncation && !ctx.rotators.truncation.is_empty() {
                match ctx
                    .rotators
                    .truncation
                    .pick_for(Some(KeyContext::TruncationRetry), &tried_trunc_ids)
                {
                    PoolPick::Ready(e) => ("truncation_retry", false, true, e),
                    _ => {
                        escalate_to_truncation = false;
                        match ctx
                            .rotators
                            .primary
                            .pick_for(Some(ctx.rotators.context), &HashSet::new())
                        {
                            PoolPick::Ready(e) => (&ctx.rotators.primary_pool_name, false, true, e),
                            _ => return Err(last_err),
                        }
                    }
                }
            } else if escalate_to_fallback {
                match ctx
                    .rotators
                    .fallback
                    .pick_for(Some(ctx.rotators.context), &fallback_skip)
                {
                    PoolPick::Ready(e) => ("fallback", true, false, e),
                    PoolPick::Empty if !shuffled_ids.is_empty() => {
                        // every fallback key was on its delay: wait for one as usual
                        shuffled_ids.clear();
                        shuffle_exhausted = true;
                        continue;
                    }
                    PoolPick::AllCoolingDown { wait_secs, soonest } => {
                        let w = wait_secs.min(60);
                        if let Some(eb) = ctx.bus {
                            eb.log_stage(
                                ctx.job_id,
                                ctx.book_id,
                                "api",
                                "warn",
                                "cooldown",
                                format!(
                                    "⏳ [{}] All fallback keys cooling down — waiting {w}s for {}…",
                                    ctx.tag, soonest.name
                                ),
                                None,
                            );
                        }
                        tokio::select! {
                            _ = ctx.cancel.cancelled() => return Err(anyhow!("Cancelled")),
                            _ = tokio::time::sleep(Duration::from_secs(w)) => {}
                        }
                        continue;
                    }
                    PoolPick::Empty => return Err(last_err),
                }
            } else {
                // Normal primary pool pick, with immediate fallback if primary is cooling/empty
                match pick_untried_primary(
                    &ctx.rotators.primary,
                    ctx.rotators.context,
                    &mut failed_primary_ids,
                    &signed_out_ids,
                ) {
                    PoolPick::Ready(e) => (&ctx.rotators.primary_pool_name, false, false, e),
                    PoolPick::AllCoolingDown { wait_secs, soonest } => {
                        // Try fallback pool immediately if ready!
                        if let PoolPick::Ready(fb) = ctx
                            .rotators
                            .fallback
                            .pick_for(Some(ctx.rotators.context), &fallback_skip)
                        {
                            ("fallback", true, false, fb)
                        } else {
                            let w = wait_secs.min(120);
                            if let Some(eb) = ctx.bus {
                                eb.log_stage(
                                    ctx.job_id,
                                    ctx.book_id,
                                    "api",
                                    "warn",
                                    "cooldown",
                                    format!(
                                        "⏳ [{}] All {} pool keys cooling down — waiting {w}s for '{}'…",
                                        ctx.tag, ctx.rotators.primary_pool_name, soonest.name
                                    ),
                                    None,
                                );
                            }
                            tokio::select! {
                                _ = ctx.cancel.cancelled() => return Err(anyhow!("Cancelled")),
                                _ = tokio::time::sleep(Duration::from_secs(w)) => {}
                            }
                            continue;
                        }
                    }
                    PoolPick::Empty => {
                        if let PoolPick::Ready(fb) = ctx
                            .rotators
                            .fallback
                            .pick_for(Some(ctx.rotators.context), &fallback_skip)
                        {
                            ("fallback", true, false, fb)
                        } else {
                            return Err(last_err);
                        }
                    }
                }
            };

        // Request Queue: when every usable key of the chosen pool is inside its queue window the
        // request waits until the earliest window end
        if !is_fallback {
            let (queue_rot, queue_ctx) = if pool_tag == "truncation_retry" {
                (&ctx.rotators.truncation, KeyContext::TruncationRetry)
            } else {
                (&ctx.rotators.primary, ctx.rotators.context)
            };
            if let Some(until) = queue_rot.queue_wait_until(Some(queue_ctx)) {
                wait_for_queue_window(&ctx, until).await?;
            }
        }

        // Fallback Key Shuffle: skip a fallback key whose own delay has not passed yet.
        let shuffle_this_key =
            is_fallback && fallback_shuffle && !shuffle_exhausted && chosen_entry.api_call_delay_ms > 0;
        if shuffle_this_key {
            let own_delay = Duration::from_millis(chosen_entry.api_call_delay_ms);
            if let Some(left) = crate::request_settings::fallback_key_busy(
                &chosen_entry.api_key,
                &chosen_entry.model,
                own_delay,
            ) {
                shuffled_ids.insert(chosen_entry.id);
                if let Some(eb) = ctx.bus {
                    eb.log_stage(
                        ctx.job_id,
                        ctx.book_id,
                        "api",
                        "info",
                        "fallback_shuffle",
                        format!(
                            "⏩ [{}] {} on cooldown ({:.1}s left) — shuffling to next key",
                            ctx.tag,
                            chosen_entry.name,
                            left.as_secs_f64()
                        ),
                        None,
                    );
                }
                continue;
            }
        }
        shuffle_exhausted = false;

        // Threading Delay (`thread_submission_delay`): parallel calls start at least this far
        // apart.
        let submit_wait = crate::request_settings::reserve_submission_slot(
            crate::request_settings::thread_submission_delay(ctx.config),
        );
        if !submit_wait.is_zero() {
            tokio::select! {
                _ = ctx.cancel.cancelled() => return Err(anyhow!("Cancelled")),
                _ = tokio::time::sleep(submit_wait) => {}
            }
        }

        // API call delay: a key's own delay wins over the global `delay` setting. The guard
        // marks the end of this call for the next one's wait when it goes out of scope. A
        // shuffled fallback key already claimed its own slot above.
        let delay_range = if shuffle_this_key {
            (0.0, 0.0)
        } else if chosen_entry.api_call_delay_ms > 0 {
            let lo = chosen_entry.api_call_delay_ms as f64 / 1000.0;
            let hi = (chosen_entry.api_call_delay_max_ms as f64 / 1000.0).max(lo);
            (lo, hi)
        } else {
            global_delay_range(ctx.config)
        };
        let _pacing = wait_api_call_turn(&ctx, delay_range).await?;

        // Resolve manifest + model cleanly for THIS key (cross-provider safe!)
        let (mut manifest, mut model_id) = {
            let reg = ctx.providers.lock().unwrap();
            reg.resolve_for_key(
                &chosen_entry.provider,
                &chosen_entry.model,
                ctx.default_model_spec,
            )
        };
        // Custom prefixes, Force Native Anthropic, the Anthropic base URL and the Gemini
        // endpoints (request_settings::route_request).
        let route = {
            let spec = if chosen_entry.model.trim().is_empty() {
                ctx.default_model_spec
            } else {
                chosen_entry.model.as_str()
            };
            crate::request_settings::route_request(
                ctx.config,
                spec,
                &mut manifest,
                &mut model_id,
                &chosen_entry.custom_endpoint,
            )
        };
        if let (Some(note), Some(eb)) = (route.note.as_ref(), ctx.bus) {
            if crate::script_ban::log_once(note) {
                eb.log_stage(ctx.job_id, ctx.book_id, ctx.stage, "info", "route", format!("🔀 {note}"), None);
            }
        }
        if !ctx.base_req.images.is_empty()
            && matches!(
                manifest.adapter,
                AdapterKind::GoogleTranslateFree | AdapterKind::AuthNd | AdapterKind::Opera
            )
        {
            return Err(anyhow!(
                "Provider '{}' does not accept image input; pick a vision model (OpenAI, Anthropic, Gemini, OpenRouter, AuthGPT, AuthGem, AuthCD ...) for manga and image translation",
                manifest.id
            ));
        }
        let adapter = build_adapter(manifest.clone());

        // Clone a clean request from base_req (ZERO override leakage across attempts!)
        let mut req = ctx.base_req.clone();
        // `_normalize_token_params`: a request without its own limit gets the Output Token Limit
        // (MAX_OUTPUT_TOKENS, default 128000).
        if req.max_tokens.is_none() {
            req.max_tokens = Some(crate::tsettings::max_output_tokens(ctx.config));
        }
        req.model = model_id.clone();
        req.api_key = chosen_entry.api_key.clone();
        // NanoGPT-style providers drop long non-streaming requests: they always stream.
        req.stream = (enable_streaming && manifest.supports_streaming) || manifest.force_stream;
        let http_only = http_only_route(http.openrouter_use_http_only, &manifest.id);
        req.enable_repetition_watch = ctx.config.get_bool_any(
            &["forced_truncation_enabled", "enable_repetition_watch"],
            false,
        );
        req.provider_settings = provider_settings_from_config(ctx.config);
        // Values the caller set for this request (the media output folder, a vision scan) win.
        for (k, v) in &ctx.base_req.provider_settings {
            req.provider_settings.insert(k.clone(), v.clone());
        }
        // The text steps of an image-output run (glossary, summary, metadata...) read text: the sign-in
        // routes get no picture request for them (PySide6 `_AUTHGPT_TEXT_ONLY_CONTEXTS`).
        if matches!(manifest.adapter, AdapterKind::AuthGem | AdapterKind::AuthGpt) && text_only_context(ctx.rotators.context) {
            req.provider_settings.insert("force_vision".into(), "1".into());
        }
        // Forced Truncation: how long the same text may repeat before the stream is stopped.
        req.provider_settings.insert(
            "forced_truncation_seconds".into(),
            response_checks.forced_truncation_seconds.to_string(),
        );

        if !chosen_entry.custom_endpoint.trim().is_empty() {
            req.base_url_override = Some(chosen_entry.custom_endpoint.trim().to_string());
        } else if !manifest.base_url_setting.is_empty() {
            // `groq_base_url`, `fireworks_base_url`: the Settings override of the provider's URL.
            if let Some(url) = ctx
                .config
                .get_str(&manifest.base_url_setting)
                .map(|u| u.trim().to_string())
                .filter(|u| !u.is_empty())
            {
                req.base_url_override = Some(url);
            }
        }
        if let Some(over) = route.base_url_override.clone() {
            req.base_url_override = over;
        }
        if let Some(t) = chosen_entry.temperature {
            req.temperature = Some(t);
        }
        apply_thinking(ctx.config, ctx.stage, ctx.tag, &manifest, &chosen_entry, &mut req);
        if let Some(mt) = chosen_entry.max_output_tokens {
            req.max_tokens = Some(mt);
        }
        if let Some(ref extra) = chosen_entry.request_parameters {
            req.extra_params = Some(extra.clone());
        }
        if is_trunc {
            // Bump max_tokens on truncation retry if configured
            let bump = ctx.config.get_u64_any(&["max_retry_tokens"], 0) as u32;
            if bump > 0 {
                req.max_tokens = Some(bump);
            } else if let Some(cur) = req.max_tokens {
                req.max_tokens = Some((cur.saturating_mul(3) / 2).min(65_536));
            }
        }

        // Apply Anti-Duplicate sampling parameters (`frequency_penalty`, `presence_penalty`,
        // `repetition_penalty`) from Settings. The glossary stage reads only the Glossary tab's own
        // values (`_get_anti_duplicate_env` reads GLOSSARY_<KEY> with no translation fallback).
        let anti_dup_enabled = if ctx.stage == "glossary" {
            ctx.config.get_bool_any(&["glossary_enable_anti_duplicate"], false)
        } else {
            ctx.config.get_bool_any(&["enable_anti_duplicate"], false)
        };
        if anti_dup_enabled && ctx.stage == "glossary" {
            // The Glossary Manager's own Top-P / Top-K / Min-P
            let glossary_base_url = req
                .base_url_override
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(&manifest.base_url)
                .to_string();
            crate::glossary_settings::apply_glossary_sampling(
                ctx.config,
                &manifest.id,
                &glossary_base_url,
                &mut req,
            );
        }
        if anti_dup_enabled {
            let fp_keys: &[&str] = if ctx.stage == "glossary" {
                &["glossary_frequency_penalty"]
            } else {
                &["frequency_penalty"]
            };
            let pp_keys: &[&str] = if ctx.stage == "glossary" {
                &["glossary_presence_penalty"]
            } else {
                &["presence_penalty"]
            };
            let rp_keys: &[&str] = if ctx.stage == "glossary" {
                &["glossary_repetition_penalty"]
            } else {
                &["repetition_penalty"]
            };
            if req.frequency_penalty.is_none() {
                let fp = ctx.config.get_f64_any(fp_keys, 0.0);
                if fp.abs() > f64::EPSILON {
                    req.frequency_penalty = Some(fp as f32);
                }
            }
            if req.presence_penalty.is_none() {
                let pp = ctx.config.get_f64_any(pp_keys, 0.0);
                if pp.abs() > f64::EPSILON {
                    req.presence_penalty = Some(pp as f32);
                }
            }
            let has_rp = req
                .extra_params
                .as_ref()
                .map(|m| m.contains_key("repetition_penalty"))
                .unwrap_or(false);
            if !has_rp {
                let rp = ctx.config.get_f64_any(rp_keys, 1.0);
                if (rp - 1.0).abs() > f64::EPSILON && rp > 0.0 {
                    req.extra_params
                        .get_or_insert_with(serde_json::Map::new)
                        .insert("repetition_penalty".into(), json!(rp));
                }
            }
        }
        if req.top_k.is_none() {
            let tk = ctx.config.get_u64_any(&["top_k"], 0);
            if tk > 0 {
                req.top_k = Some(tk as u32);
            }
        }

        // Request settings PySide6 applies to every call (request_settings.rs).
        {
            use crate::request_settings as rs;
            if rs::temperature_disabled(ctx.config) {
                req.temperature = None;
            }
            let effective_base = req
                .base_url_override
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| manifest.effective_base_url());
            let custom_endpoint = manifest.adapter == AdapterKind::OpenaiCompatible
                && req
                    .base_url_override
                    .as_deref()
                    .map(|u| !u.trim().is_empty() && u.trim_end_matches('/') != manifest.base_url.trim_end_matches('/'))
                    .unwrap_or(false);
            let own_server = rs::is_own_server(&manifest.id, custom_endpoint, &effective_base);
            if manifest.adapter == AdapterKind::OpenaiCompatible {
                if let Some(min_p) = rs::min_p_for(ctx.config, ctx.stage, &manifest.id, own_server) {
                    let extra = req.extra_params.get_or_insert_with(serde_json::Map::new);
                    if !extra.contains_key("min_p") {
                        extra.insert("min_p".into(), json!(min_p));
                    }
                }
            }
            let key_sets_tier = req
                .extra_params
                .as_ref()
                .map(|m| m.contains_key("service_tier") || m.contains_key("serviceTier"))
                .unwrap_or(false);
            if !key_sets_tier {
                if let Some((field, tier)) =
                    rs::service_tier_for(ctx.config, &manifest.id, manifest.adapter, &model_id)
                {
                    req.extra_params
                        .get_or_insert_with(serde_json::Map::new)
                        .insert(field.into(), json!(tier));
                }
            }
            // Read by the adapters (CompletionRequest::setting).
            let include_thoughts =
                stream_thinking_logs || ctx.config.get_bool_any(&["enable_thoughts"], true);
            req.provider_settings.insert(
                "gemini_include_thoughts".into(),
                if include_thoughts { "1" } else { "0" }.into(),
            );
            if ctx.config.get_bool_any(&["anthropic_force_adaptive"], false) {
                req.provider_settings
                    .insert("anthropic_force_adaptive".into(), "1".into());
            }
            if ctx.config.get_bool_any(&["deepseek_use_responses_api"], false) {
                req.provider_settings
                    .insert("deepseek_use_responses_api".into(), "1".into());
            }
        }

        // Block other scripts (sampler-level ban) and the preset logit-bias word lists
        let mut guard_scripts: Vec<&'static str> = Vec::new();
        let mut guard_source = String::new();
        {
            let ban_base_url = req
                .base_url_override
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(&manifest.base_url)
                .to_string();
            let ban_api_key = req.api_key.clone();
            let source_text = req
                .messages
                .iter()
                .filter(|m| m.role == "user")
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            let input = crate::script_ban::BanInput {
                config: ctx.config,
                stage: ctx.stage,
                tag: ctx.tag,
                book_id: ctx.book_id,
                provider_id: &manifest.id,
                model: &model_id,
                base_url: &ban_base_url,
                api_key: &ban_api_key,
                anti_duplicate: anti_dup_enabled,
                source_text: &source_text,
            };
            let (scripts, exempt) = crate::script_ban::request_ban(&input);
            guard_scripts = scripts;
            if crate::script_ban::is_ollamapull(&manifest.id) {
                // ollamapull/ bans with the model's own vocabulary on the llama-server of Ollama.
                glossarion_providers::local_models::set_token_ban_builder(crate::script_ban::gguf_ban_ids);
                if !guard_scripts.is_empty() {
                    req.provider_settings.insert("ollama_ban_scripts".into(), guard_scripts.join(","));
                    req.provider_settings.insert("ollama_ban_exempt".into(), exempt.iter().collect::<String>());
                    let kaomoji = ctx.config.get_bool_any(&["script_ban_allow_kaomoji"], false);
                    req.provider_settings.insert("ollama_ban_allow_kaomoji".into(), if kaomoji { "1" } else { "0" }.into());
                }
                if let Ok(Some(v)) = ctx.config.get("ollama_settings") {
                    if v.is_object() {
                        req.provider_settings.insert("ollama_settings".into(), v.to_string());
                    }
                }
            }
            if let Some(extra) = crate::script_ban::logit_bias_for(&input).await {
                let n = extra.len();
                let merged = req.logit_bias.get_or_insert_with(serde_json::Map::new);
                for (k, v) in extra {
                    merged.insert(k, v);
                }
                if let Some(eb) = ctx.bus {
                    let msg = format!("🔤 Block other scripts / logit bias: {n} tokens for {model_id}");
                    if crate::script_ban::log_once(&msg) {
                        eb.log_stage(ctx.job_id, ctx.book_id, ctx.stage, "info", "logit_bias", msg, None);
                    }
                }
            }
            guard_source = source_text;
        }

        // System Prompt to User (`_merge_system_into_user`), after the script ban read the source.
        if ctx.config.get_bool_any(&["system_prompt_to_user"], false) {
            crate::request_settings::merge_system_into_user(&mut req);
        }

        if let Some(route) = http_only {
            apply_http_only(&mut req, route);
        }

        // The last step before sending: everything above read the real text.
        let redaction = if ctx.stage == "glossary" {
            None
        } else {
            redact_request(ctx.config, ctx.rotators.context.as_str(), &mut req)
        };
        if let (Some(r), Some(eb)) = (redaction.as_ref().filter(|r| r.count > 0), ctx.bus) {
            let msg = format!("🖍️ [{}] Auto Redaction: {} match(es) sent as placeholders", ctx.tag, r.count);
            eb.log_stage(ctx.job_id, ctx.book_id, ctx.stage, "info", "auto_redaction", msg, None);
        }

        let key_label = if is_fallback {
            format!("fallback:{}", chosen_entry.name)
        } else if is_trunc {
            format!("trunc:{}", chosen_entry.name)
        } else {
            format!("{pool_tag}:{}", chosen_entry.name)
        };

        // Streamed tokens in batch mode follow Allow Streaming Logs During Batch Mode (and the
        // forced-stream sign-in routes their own switch).
        let stream_logs_on = crate::request_settings::stream_logs_allowed(ctx.config, &manifest.id);

        // Verbose dispatch log
        let ep_hint = req
            .base_url_override
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!(", endpoint={s}"))
            .unwrap_or_default();
        let temp_hint = req
            .temperature
            .map(|t| format!(", temp={t:.2}"))
            .unwrap_or_default();
        let max_hint = req
            .max_tokens
            .map(|m| format!(", max_tok={m}"))
            .unwrap_or_default();
        // The level or budget the request carries for this key's model, and the level that is set when
        // the model does not take that one.
        let glossarion_providers::adapter::SentThinking {
            effort: sent_effort,
            budget: sent_budget,
            note: level_note,
        } = glossarion_providers::adapter::sent_thinking(&manifest, &req);
        let effort_hint = sent_effort
            .as_deref()
            .map(|e| format!(", effort={e}"))
            .unwrap_or_default();
        let budget_hint = sent_budget
            .map(|b| format!(", think_budget={b}"))
            .unwrap_or_default();
        let stream_hint = if req.stream {
            ", stream=on"
        } else {
            ", stream=off"
        };

        let thinking_label = if let Some(b) = sent_budget {
            match b {
                0 => "thinking disabled".into(),
                b if b < 0 => "thinking budget=dynamic".into(),
                b => format!("thinking budget={b}"),
            }
        } else if let Some(ref e) = sent_effort {
            if matches!(e.trim().to_ascii_lowercase().as_str(), "off" | "none" | "") {
                "thinking disabled".into()
            } else {
                format!("reasoning={e}{level_note}")
            }
        } else {
            "thinking disabled".into()
        };

        // Always build callback when EventBus is present so adapter status telemetry
        // (route resolution, captcha flow, HTTP status, queue/prefill wait, first token)
        // streams live into the UI log even when token streaming is disabled!
        let stream_cb: Option<StreamCallback> = ctx.bus.map(|eb| {
            let bus_c = eb.clone();
            let jid = ctx.job_id.to_string();
            let bid = ctx.book_id.to_string();
            let stg = ctx.stage.to_string();
            let ckey = ctx.chapter_key.to_string();
            let emit_tokens = req.stream && stream_logs_on;
            let send_think = stream_thinking_logs;
            Arc::new(move |delta: StreamDelta| match delta {
                StreamDelta::Content(s) => {
                    if emit_tokens {
                        bus_c.emit_stream_delta(&jid, &ckey, "content", &s, false);
                    }
                }
                StreamDelta::Thinking(s) => {
                    if emit_tokens && send_think {
                        bus_c.emit_stream_delta(&jid, &ckey, "thinking", &s, false);
                    }
                }
                StreamDelta::Status(msg) => {
                    bus_c.log_stage(&jid, &bid, &stg, "info", "adapter_status", msg, None);
                }
            }) as StreamCallback
        });

        // The account's sign-in comes first: while the browser is waited for no API call is in
        // progress. A pool never waits for an expired account while another key can answer.
        let mut others: HashSet<i64> = HashSet::from([chosen_entry.id]);
        let may_open_browser = if is_fallback {
            others.extend(&tried_fallback_ids);
            !ctx.rotators.fallback.has_usable(Some(ctx.rotators.context), &others)
        } else if is_trunc {
            pool_tag != "truncation_retry" && ctx.rotators.primary.len() <= 1
        } else {
            others.extend(&signed_out_ids);
            !ctx.rotators.primary.has_usable(Some(ctx.rotators.context), &others)
                && (ctx.rotators.primary.len() <= 1 || ctx.rotators.fallback.is_empty())
        };
        let signed_in = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => Err(anyhow!("Cancelled")),
            r = until_soft_stop(adapter.sign_in(&req, may_open_browser, stream_cb.clone()), ctx.soft_stop) => r,
        };

        if let Some(eb) = ctx.bus.filter(|_| signed_in.is_ok()) {
            eb.log_stage(
                ctx.job_id,
                ctx.book_id,
                ctx.stage,
                "info",
                "api_dispatch",
                format!(
                    "📤 [{}] API call in progress ({thinking_label} · attempt {}, pool={pool_tag}, key={key_label}, provider={}, model={model_id}{temp_hint}{max_hint}{effort_hint}{budget_hint}{stream_hint}{ep_hint})",
                    ctx.tag,
                    attempt + 1,
                    manifest.id,
                ),
                Some(json!({
                    "attempt": attempt + 1,
                    "pool": pool_tag,
                    "key": key_label,
                    "provider": manifest.id,
                    "model": model_id,
                    "stream": req.stream,
                    "system_chars": req.system_prompt.chars().count(),
                    "message_count": req.messages.len(),
                    "user_chars": req.messages.last().map(|m| m.content.chars().count()).unwrap_or(0),
                    "temperature": req.temperature,
                    "max_tokens": req.max_tokens,
                    "reasoning_effort": sent_effort,
                    "thinking_budget": sent_budget,
                    "endpoint": req.base_url_override.as_deref().unwrap_or(&manifest.base_url),
                })),
            );
            if req.stream && stream_logs_on {
                eb.emit_stream_delta(ctx.job_id, ctx.chapter_key, "content", "", true);
            }
        }

        let call_t0 = std::time::Instant::now();
        // The provider's setup (a local proxy start) sends nothing, so a graceful stop ends it too;
        // only the request it then sends is in flight.
        // "Timeout After" with "Auto-retry Slow Processing" on: the whole request may take that
        // long, then it is abandoned and sent again (Timeout Attempts).
        let fut = send_signed_in(adapter.as_ref(), &req, stream_cb, ctx.soft_stop, may_open_browser, chunk_timeout);
        tokio::pin!(fut);
        let mut heartbeat = tokio::time::interval_at(
            tokio::time::Instant::now() + Duration::from_secs(90),
            Duration::from_secs(90),
        );
        heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        let mut sign_in_failure = signed_in.err();
        let mut res = loop {
            if let Some(e) = sign_in_failure.take() {
                break Err(e);
            }
            tokio::select! {
                biased;
                _ = ctx.cancel.cancelled() => break Err(anyhow!("Cancelled")),
                r = &mut fut => break r,
                _ = heartbeat.tick() => {
                    if let Some(eb) = ctx.bus {
                        let secs = call_t0.elapsed().as_secs();
                        eb.log_stage(
                            ctx.job_id,
                            ctx.book_id,
                            ctx.stage,
                            "info",
                            "heartbeat",
                            format!(
                                "⏳ [{}] Still waiting on {}/{}… {secs}s elapsed (key={key_label})",
                                ctx.tag, manifest.id, model_id
                            ),
                            None,
                        );
                    }
                }
            }
        };
        if let (Some(r), Ok(resp)) = (&redaction, &mut res) {
            if matches!(ctx.stage, "translate" | "refine") && r.count > 0 && !resp.text.is_empty() {
                let sent = req.messages.iter().rev().find(|m| m.role == "user").map_or("", |m| m.content.as_str());
                let (missing, total) = r.missing_from(sent, &resp.text);
                if let Some(eb) = ctx.bus.filter(|_| missing > 0) {
                    let msg = format!(
                        "⚠️ [{}] Auto Redaction: {missing} of {total} redacted word(s) did not come back in the reply",
                        ctx.tag
                    );
                    eb.log_stage(ctx.job_id, ctx.book_id, ctx.stage, "warn", "auto_redaction", msg, None);
                }
            }
            resp.text = r.restore(&resp.text);
            resp.raw_text = r.restore(&resp.raw_text);
            resp.thinking_text = r.restore(&resp.thinking_text);
        }
        let request_timed_out = res.as_ref().is_err_and(|e| e.is::<RequestTimedOut>());
        if res.as_ref().is_err_and(|e| e.is::<SetupStopped>()) {
            if let Some(eb) = ctx.bus {
                eb.log_stage(
                    ctx.job_id,
                    ctx.book_id,
                    ctx.stage,
                    "info",
                    "setup_stopped",
                    format!("⏹️ [{}] Stopped while {} was still starting; nothing was sent", ctx.tag, manifest.id),
                    None,
                );
            }
            return Err(anyhow!("Cancelled"));
        }
        let elapsed = call_t0.elapsed().as_secs_f64();

        if save_payloads {
            if let Some(eb) = ctx.bus {
                let resp_val = match &res {
                    Ok(r) => json!({
                        "ok": true,
                        "model": r.model,
                        "finish_reason": r.finish_reason,
                        "input_tokens": r.input_tokens,
                        "output_tokens": r.output_tokens,
                        "reasoning_tokens": r.reasoning_tokens,
                        "cached_tokens": r.cached_tokens,
                        "ttft_ms": r.ttft_ms,
                        "was_streamed": r.was_streamed,
                        "forced_truncated": r.forced_truncated,
                        "thinking_text": r.thinking_text,
                        "text": r.text,
                    }),
                    Err(e) => json!({ "ok": false, "error": e.to_string() }),
                };
                let mut record = json!({
                    "stage": ctx.stage,
                    "tag": ctx.tag,
                    "provider": manifest.id,
                    "model": model_id,
                    "key": key_label,
                    "elapsed_secs": elapsed,
                    "system_prompt": req.system_prompt,
                    "messages": req.messages,
                    "response": resp_val,
                    "anti_duplicate": crate::request_settings::anti_duplicate_snapshot(ctx.config, ctx.stage, &req),
                });
                if !req.images.is_empty() {
                    // The request's inline images, as sent (the payload summary can decode them).
                    record["images"] = json!(req
                        .images
                        .iter()
                        .map(|img| json!({ "mime": img.mime, "data_b64": img.data_b64 }))
                        .collect::<Vec<_>>());
                }
                let saved = eb.record_payload(ctx.stage, ctx.tag, &record);
                if debug_mode {
                    if let Some(path) = saved {
                        eb.log_stage(
                            ctx.job_id,
                            ctx.book_id,
                            ctx.stage,
                            "info",
                            "payload_saved",
                            format!("📁 Saved payload: {}", path.display()),
                            None,
                        );
                    }
                }
            }
        }

        match res {
            Ok(mut resp) => {
                // Forced Truncation of a glossary request may count as complete (Settings).
                if response_checks.complete_glossary_forced_truncation(ctx.stage, &mut resp) {
                    if let Some(eb) = ctx.bus {
                        eb.log_stage(
                            ctx.job_id,
                            ctx.book_id,
                            ctx.stage,
                            "info",
                            "forced_truncation_complete",
                            format!("✂️ [{}] Forced Truncation: this glossary request counts as complete", ctx.tag),
                            None,
                        );
                    }
                }
                // 1. Check safety block or AI refusal -> escalate to fallback pool!
                let blocked_finish =
                    response_checks.blocked_finish_reason(&resp.text, resp.finish_reason.as_deref());
                let safety_block = blocked_finish.is_some();
                let refusal_hit = if ctx.check_refusals && !disable_refusal_checks {
                    detect_refusal(&resp.text, &custom_refusal_patterns, response_checks.refusal_length_limit)
                } else {
                    None
                };

                if safety_block || refusal_hit.is_some() {
                    let reason = if let Some(fr) = blocked_finish.as_deref() {
                        format!("Provider blocked output (finish_reason={fr})")
                    } else {
                        format!(
                            "AI safety refusal detected (matched '{}')",
                            refusal_hit.unwrap_or_default()
                        )
                    };
                    // Keeps the blocked text for Save Prohibited Results (runner.rs).
                    last_err = anyhow::Error::new(BlockedResponse {
                        reason: reason.clone(),
                        text: resp.text.clone(),
                    });
                    if is_fallback {
                        tried_fallback_ids.insert(chosen_entry.id);
                    }
                    if !ctx.rotators.fallback.is_empty() {
                        escalate_to_fallback = true;
                        if let Some(eb) = ctx.bus {
                            eb.log_stage(
                                ctx.job_id,
                                ctx.book_id,
                                "api",
                                "warn",
                                "fallback_escalation",
                                format!("🛡️ [{}] {reason} on {key_label} — escalating to Fallback Key Pool…", ctx.tag),
                                Some(json!({ "response_preview": resp.text.chars().take(400).collect::<String>() })),
                            );
                        }
                        continue;
                    }
                    return Err(last_err);
                }

                // 2. Empty response -> treat as retryable. A subtitle picture can have no text: subtitle_ocr.rs decides.
                let reason = resp.finish_reason.as_deref();
                let ended = crate::subtitle_ocr::finished(reason) || is_truncated_finish_reason(reason);
                if resp.text.trim().is_empty() && !(ctx.stage == "subtitle_ocr" && ended) {
                    let msg = format!(
                        "Provider returned an empty response (finish_reason={})",
                        resp.finish_reason.as_deref().unwrap_or("unknown")
                    );
                    last_err = anyhow!("{msg}");
                    if is_fallback {
                        tried_fallback_ids.insert(chosen_entry.id);
                    }
                    if let Some(eb) = ctx.bus {
                        eb.log_stage(
                            ctx.job_id,
                            ctx.book_id,
                            "api",
                            "warn",
                            "empty_response",
                            format!(
                                "⚠️ [{}] {msg} in {elapsed:.2}s (key={key_label}) — retrying…",
                                ctx.tag
                            ),
                            None,
                        );
                    }
                    if attempt + 1 >= attempts && ctx.rotators.fallback.is_empty() {
                        return Err(last_err);
                    }
                    continue;
                }

                // 3. Truncation auto-retry (`length`/`max_tokens`/`forced_truncated`)
                let truncated = resp.forced_truncated
                    || is_truncated_finish_reason(resp.finish_reason.as_deref());
                if truncated && ctx.retry_truncated && trunc_retries_used < max_trunc_retries {
                    trunc_retries_used += 1;
                    if is_trunc {
                        tried_trunc_ids.insert(chosen_entry.id);
                    }
                    escalate_to_truncation = true;
                    if let Some(eb) = ctx.bus {
                        let why = if resp.forced_truncated {
                            "repetition loop (forced truncation)"
                        } else {
                            resp.finish_reason.as_deref().unwrap_or("length")
                        };
                        eb.log_stage(
                            ctx.job_id,
                            ctx.book_id,
                            ctx.stage,
                            "warn",
                            "truncation_retry",
                            format!(
                                "⚠️ [{}] Output truncated ({why}) in {elapsed:.2}s — triggering truncation retry {trunc_retries_used}/{max_trunc_retries}…",
                                ctx.tag
                            ),
                            None,
                        );
                    }
                    continue;
                }

                // Output guard: foreign-script characters in an answer that should not have them
                if !guard_scripts.is_empty() {
                    let allow = ctx.config.get_bool_any(&["script_ban_allow_kaomoji"], false);
                    if let Some(leak) = crate::script_ban::foreign_script_leak(
                        &resp.text,
                        &guard_scripts,
                        &guard_source,
                        allow,
                    ) {
                        if let Some(eb) = ctx.bus {
                            eb.log_stage(
                                ctx.job_id,
                                ctx.book_id,
                                ctx.stage,
                                "warn",
                                "foreign_script_leak",
                                format!(
                                    "⚠️ [{}] The answer holds {} character(s) of a blocked script: {}",
                                    ctx.tag, leak.chars, leak.sample
                                ),
                                None,
                            );
                        }
                    }
                }

                // Image / Video output: a media answer is saved and becomes a marker.
                if let Some(saved) = intercept_generated_media(&req.provider_settings, &model_id, &resp.text).await {
                    let (level, msg) = match saved {
                        Ok(marker) => {
                            resp.text = marker;
                            ("info", format!("📥 [{}] Media saved: {}", ctx.tag, resp.text))
                        }
                        Err(e) => ("warn", format!("⚠️ [{}] Failed to intercept/download media: {e}", ctx.tag)),
                    };
                    if let Some(eb) = ctx.bus {
                        eb.log_stage(ctx.job_id, ctx.book_id, ctx.stage, level, "generated_media", msg, None);
                    }
                }

                // Success!
                if is_fallback {
                    ctx.rotators.fallback.record_success(chosen_entry.id);
                } else if is_trunc {
                    ctx.rotators.truncation.record_success(chosen_entry.id);
                } else {
                    ctx.rotators.primary.record_success(chosen_entry.id);
                }

                if let Some(eb) = ctx.bus {
                    if !resp.thinking_text.is_empty() && stream_thinking_logs {
                        let think_preview: String = resp.thinking_text.chars().take(500).collect();
                        eb.log_stage(
                            ctx.job_id,
                            ctx.book_id,
                            ctx.stage,
                            "info",
                            "thinking",
                            format!(
                                "🧠 [{}] Thinking complete ({} chars{})",
                                ctx.tag,
                                resp.thinking_text.chars().count(),
                                resp.reasoning_tokens
                                    .map(|r| format!(", {r} tok"))
                                    .unwrap_or_default()
                            ),
                            Some(json!({
                                "thinking_chars": resp.thinking_text.chars().count(),
                                "thinking_preview": think_preview,
                                "thinking_full": resp.thinking_text,
                            })),
                        );
                    }
                    let chars_count = resp.text.chars().count();
                    let ttft_hint = resp
                        .ttft_ms
                        .map(|ms| format!(", TTFT {ms}ms"))
                        .unwrap_or_default();
                    let fr_raw = resp.finish_reason.as_deref().unwrap_or("stop");
                    eb.log_stage(
                        ctx.job_id,
                        ctx.book_id,
                        ctx.stage,
                        "info",
                        "api_response",
                        format!(
                            "✅ Received {} response ({chars_count} chars, finish_reason: {fr_raw}, {elapsed:.1}s{ttft_hint}, key={key_label}, model={model_id})",
                            ctx.tag,
                        ),
                        Some(json!({
                            "provider": manifest.id,
                            "model": resp.model,
                            "key": key_label,
                            "elapsed_secs": elapsed,
                            "ttft_ms": resp.ttft_ms,
                            "input_tokens": resp.input_tokens,
                            "output_tokens": resp.output_tokens,
                            "reasoning_tokens": resp.reasoning_tokens,
                            "cached_tokens": resp.cached_tokens,
                            "finish_reason": fr_raw,
                            "chars": resp.text.chars().count(),
                            "response_preview": resp.text.chars().take(600).collect::<String>(),
                        })),
                    );
                }

                return Ok(DispatchResult {
                    response: resp,
                    key_label,
                    provider_id: manifest.id,
                    model_id,
                    elapsed_secs: elapsed,
                    used_fallback: is_fallback,
                });
            }
            Err(e) => {
                let msg = e.to_string();
                // authgem/ errors say themselves whether a retry can help (Glossarion's
                // GeminiWebError kinds: only api_error is retried, a 400 included).
                let route_retryable = glossarion_providers::authgem_error_retryable(&e);
                last_err = e;
                if ctx.cancel.is_cancelled() {
                    return Err(anyhow!("Cancelled"));
                }
                if request_timed_out {
                    // Glossarion's timeout retries: their own budget (Timeout Attempts), the same
                    // key again after the usual API call delay.
                    if timeout_retries_used < max_timeout_retries {
                        timeout_retries_used += 1;
                        if let Some(eb) = ctx.bus {
                            eb.log_stage(
                                ctx.job_id,
                                ctx.book_id,
                                ctx.stage,
                                "warn",
                                "timeout_retry",
                                format!(
                                    "⚠️ [{}] {msg}, retrying ({timeout_retries_used}/{max_timeout_retries})...",
                                    ctx.tag
                                ),
                                None,
                            );
                        }
                        continue;
                    }
                    if let Some(eb) = ctx.bus {
                        eb.log_stage(
                            ctx.job_id,
                            ctx.book_id,
                            ctx.stage,
                            "error",
                            "timeout_retry",
                            format!(
                                "❌ [{}] Max timeout retries ({max_timeout_retries}) reached - marking chunk as failed",
                                ctx.tag
                            ),
                            None,
                        );
                    }
                    return Err(last_err);
                }
                if is_fallback {
                    ctx.rotators.fallback.record_error(chosen_entry.id, &msg);
                    tried_fallback_ids.insert(chosen_entry.id);
                } else if is_trunc {
                    ctx.rotators.truncation.record_error(chosen_entry.id, &msg);
                    tried_trunc_ids.insert(chosen_entry.id);
                } else {
                    ctx.rotators.primary.record_error(chosen_entry.id, &msg);
                }

                let signed_out = sign_in_error(&last_err).is_some();
                if signed_out && is_trunc {
                    escalate_to_truncation = false;
                    continue;
                }
                if signed_out && !is_fallback {
                    signed_out_ids.insert(chosen_entry.id);
                    if ctx.rotators.primary.has_usable(Some(ctx.rotators.context), &signed_out_ids) {
                        if let Some(eb) = ctx.bus {
                            eb.log_stage(
                                ctx.job_id,
                                ctx.book_id,
                                "api",
                                "warn",
                                "auth_failover",
                                format!("🔑 [{}] {key_label}: its account is not signed in; using the next key of the pool", ctx.tag),
                                None,
                            );
                        }
                        continue;
                    }
                }

                if signed_out || is_fatal_auth_error(&msg) {
                    // Try fallback pool if primary key is unauthorized and fallback pool exists
                    if !is_fallback && !ctx.rotators.fallback.is_empty() {
                        escalate_to_fallback = true;
                        if let Some(eb) = ctx.bus {
                            eb.log_stage(
                                ctx.job_id,
                                ctx.book_id,
                                "api",
                                "warn",
                                "auth_failover",
                                format!("🔑 [{}] Auth failure on {key_label} ({msg}) — trying Fallback Pool…", ctx.tag),
                                None,
                            );
                        }
                        continue;
                    }
                    return Err(last_err);
                }

                if !route_retryable.unwrap_or_else(|| is_retryable_error(&msg)) {
                    if !is_fallback && !ctx.rotators.fallback.is_empty() {
                        escalate_to_fallback = true;
                        if let Some(eb) = ctx.bus {
                            eb.log_stage(
                                ctx.job_id,
                                ctx.book_id,
                                "api",
                                "warn",
                                "error_failover",
                                format!("⚠️ [{}] Non-retryable error on {key_label} ({msg}) — trying Fallback Pool…", ctx.tag),
                                None,
                            );
                        }
                        continue;
                    }
                    return Err(last_err);
                }

                let rate_limited = is_rate_limit_error(&msg);
                // "Respect Provider Wait Time (Retry-After)" / "Ignore provider wait time": without
                // it a 429 uses the key cooldown and the local backoff.
                let retry_after = if http.respect_retry_after_enabled() {
                    server_retry_after_secs(&msg)
                } else {
                    None
                };
                let pool_has_multiple_keys = !is_fallback && ctx.rotators.primary.len() > 1;

                // ONLY rate-limit (429/quota) errors cool down a key — NEVER cool down on a
                // single transient empty response or 5xx! And in single-key mode, only cool down
                // when the server sent an explicit Retry-After (otherwise use progressive backoff).
                if rate_limited && (pool_has_multiple_keys || retry_after.is_some()) {
                    let cooldown_secs =
                        retry_after.unwrap_or(chosen_entry.cooldown_secs.max(15)) as i64;
                    if is_fallback {
                        ctx.rotators
                            .fallback
                            .mark_cooldown(chosen_entry.id, cooldown_secs);
                    } else if is_trunc {
                        ctx.rotators
                            .truncation
                            .mark_cooldown(chosen_entry.id, cooldown_secs);
                    } else {
                        ctx.rotators
                            .primary
                            .mark_cooldown(chosen_entry.id, cooldown_secs);
                    }
                }

                // Check if another healthy key this request has not tried yet is immediately
                // ready -> ZERO SLEEP! Once every key failed, back off once and start a new round.
                let another_key_ready = !is_fallback
                    && another_untried_primary_ready(
                        &ctx.rotators.primary,
                        ctx.rotators.context,
                        &mut failed_primary_ids,
                        chosen_entry.id,
                        !is_trunc && !rate_limited,
                    );

                if another_key_ready {
                    if let Some(eb) = ctx.bus {
                        let cd_note = if rate_limited {
                            format!(
                                "cooled {}s, ",
                                retry_after.unwrap_or(chosen_entry.cooldown_secs.max(15))
                            )
                        } else {
                            String::new()
                        };
                        eb.log_stage(
                            ctx.job_id,
                            ctx.book_id,
                            "api",
                            "warn",
                            "key_rotate",
                            format!(
                                "🔄 [{}] Key {key_label} failed in {elapsed:.2}s ({msg}) — {cd_note}rotating immediately to next healthy key…",
                                ctx.tag
                            ),
                            None,
                        );
                    }
                    continue;
                }

                let indefinite_rl = rate_limited
                    && ctx
                        .config
                        .get_bool_any(&["indefinite_rate_limit_retry"], false);
                if attempt + 1 >= attempts && !indefinite_rl {
                    if !is_fallback && !ctx.rotators.fallback.is_empty() {
                        escalate_to_fallback = true;
                        if let Some(eb) = ctx.bus {
                            eb.log_stage(
                                ctx.job_id,
                                ctx.book_id,
                                "api",
                                "warn",
                                "fallback_escalation",
                                format!("🔄 [{}] Primary pool retries exhausted ({msg}) — escalating to Fallback Pool…", ctx.tag),
                                None,
                            );
                        }
                        continue;
                    }
                    return Err(last_err);
                }

                // Progressive exponential backoff + jitter (Legacy `_compute_backoff`):
                // - 429 with Retry-After -> exact server wait
                // - 429 without Retry-After -> base 2s * 2^attempt + jitter, capped at 60s
                // - Transient (empty response / 5xx / timeout) -> base 1s * 2^attempt + jitter, capped at 16s
                let backoff_ms = if let Some(ra) = retry_after {
                    ra * 1000
                } else if rate_limited {
                    compute_exponential_backoff_ms(attempt, 2.0, 60.0)
                } else {
                    compute_exponential_backoff_ms(attempt, 1.0, 16.0)
                };
                if let Some(eb) = ctx.bus {
                    let hint = if retry_after.is_some() {
                        " (Retry-After)"
                    } else if rate_limited {
                        " (rate-limit backoff)"
                    } else {
                        " (transient backoff)"
                    };
                    eb.log_stage(
                        ctx.job_id,
                        ctx.book_id,
                        "api",
                        "warn",
                        "retry_backoff",
                        format!(
                            "⚠️ [{}] Attempt {} failed in {elapsed:.2}s ({msg}) — retrying in {:.1}s{hint}…",
                            ctx.tag,
                            attempt + 1,
                            backoff_ms as f64 / 1000.0,
                        ),
                        None,
                    );
                    if debug_mode {
                        eb.log_stage(
                            ctx.job_id,
                            ctx.book_id,
                            "api",
                            "info",
                            "debug",
                            format!(
                                "    [DEBUG] HTTP retry attempt {}/{}, max_tokens in payload: {}",
                                attempt + 2,
                                attempts,
                                req.max_tokens.map(|m| m.to_string()).unwrap_or_else(|| "None".into())
                            ),
                            None,
                        );
                    }
                }
                tokio::select! {
                    _ = ctx.cancel.cancelled() => return Err(anyhow!("Cancelled")),
                    _ = tokio::time::sleep(Duration::from_millis(backoff_ms)) => {}
                }
            }
        }
    }
    Err(last_err)
}

#[cfg(test)]
mod setup_stop_tests {
    use super::*;
    use glossarion_providers::ModelEntry;
    use std::sync::atomic::AtomicUsize;

    /// A provider whose setup (a proxy start) waits until `setup_done` is set.
    struct SlowSetup {
        setup_done: Arc<AtomicBool>,
        sent: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl ModelProvider for SlowSetup {
        async fn complete(&self, _req: CompletionRequest) -> Result<CompletionResponse> {
            self.sent.fetch_add(1, Ordering::SeqCst);
            Ok(CompletionResponse { text: "ok".into(), ..Default::default() })
        }

        async fn prepare(&self, _req: &CompletionRequest, _on_delta: Option<StreamCallback>) -> Result<()> {
            while !self.setup_done.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Ok(())
        }

        async fn list_models(&self, _api_key: &str, _base: Option<&str>) -> Result<Vec<ModelEntry>> {
            Ok(Vec::new())
        }
    }

    fn slow_setup() -> (SlowSetup, Arc<AtomicBool>) {
        let done = Arc::new(AtomicBool::new(false));
        (SlowSetup { setup_done: done.clone(), sent: AtomicUsize::new(0) }, done)
    }

    #[tokio::test]
    async fn graceful_stop_ends_a_request_still_in_setup() {
        let (adapter, _done) = slow_setup();
        let soft = Arc::new(AtomicBool::new(false));
        let flag = soft.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            flag.store(true, Ordering::SeqCst);
        });
        let started = Instant::now();
        let res = send_after_setup(&adapter, &CompletionRequest::default(), None, Some(&soft)).await;
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(res.unwrap_err().is::<SetupStopped>());
        assert_eq!(adapter.sent.load(Ordering::SeqCst), 0, "nothing may be sent after the stop");
    }

    #[tokio::test]
    async fn graceful_stop_before_setup_sends_nothing() {
        let (adapter, done) = slow_setup();
        done.store(true, Ordering::SeqCst);
        let soft = AtomicBool::new(true);
        let res = send_after_setup(&adapter, &CompletionRequest::default(), None, Some(&soft)).await;
        assert!(res.unwrap_err().is::<SetupStopped>());
        assert_eq!(adapter.sent.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_sent_request_is_not_ended_by_graceful_stop() {
        let (adapter, done) = slow_setup();
        done.store(true, Ordering::SeqCst);
        let soft = AtomicBool::new(false);
        let res = send_after_setup(&adapter, &CompletionRequest::default(), None, Some(&soft)).await;
        assert_eq!(res.unwrap().text, "ok");
        assert_eq!(adapter.sent.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn force_stop_drops_a_request_still_in_setup() {
        // The dispatcher's hard stop: its cancel token wins the select over the setup.
        let (adapter, _done) = slow_setup();
        let cancel = CancellationToken::new();
        let token = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            token.cancel();
        });
        let started = Instant::now();
        let req = CompletionRequest::default();
        let fut = send_after_setup(&adapter, &req, None, None);
        let res: Result<CompletionResponse> = tokio::select! {
            _ = cancel.cancelled() => Err(anyhow!("Cancelled")),
            r = fut => r,
        };
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(res.unwrap_err().to_string(), "Cancelled");
        assert_eq!(adapter.sent.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn without_a_soft_stop_setup_then_send_run_as_before() {
        let (adapter, done) = slow_setup();
        done.store(true, Ordering::SeqCst);
        let res = send_after_setup(&adapter, &CompletionRequest::default(), None, None).await;
        assert_eq!(res.unwrap().text, "ok");
    }

    /// A sign-in route whose workers wait for one login (`auth::sign_in::sign_in_once`).
    struct SignInRoute {
        turn: tokio::sync::Mutex<()>,
        signed_in: AtomicBool,
        opened: AtomicUsize,
        sent: AtomicUsize,
        refuse_first: AtomicBool,
    }

    fn sign_in_route() -> SignInRoute {
        SignInRoute {
            turn: tokio::sync::Mutex::new(()),
            signed_in: AtomicBool::new(false),
            opened: AtomicUsize::new(0),
            sent: AtomicUsize::new(0),
            refuse_first: AtomicBool::new(false),
        }
    }

    #[async_trait::async_trait]
    impl ModelProvider for SignInRoute {
        async fn complete(&self, _req: CompletionRequest) -> Result<CompletionResponse> {
            self.sent.fetch_add(1, Ordering::SeqCst);
            if self.refuse_first.swap(false, Ordering::SeqCst) {
                self.signed_in.store(false, Ordering::SeqCst);
                return Err(SignInError::Needed("Sign in required".into()).into());
            }
            Ok(CompletionResponse { text: "ok".into(), ..Default::default() })
        }

        async fn sign_in(&self, _req: &CompletionRequest, interactive: bool, _cb: Option<StreamCallback>) -> Result<()> {
            let _turn = self.turn.lock().await;
            if self.signed_in.load(Ordering::SeqCst) {
                return Ok(());
            }
            if !interactive {
                return Err(SignInError::Needed("Sign in required".into()).into());
            }
            self.opened.fetch_add(1, Ordering::SeqCst);
            while !self.signed_in.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            Ok(())
        }

        async fn list_models(&self, _api_key: &str, _base: Option<&str>) -> Result<Vec<ModelEntry>> {
            Ok(Vec::new())
        }
    }

    #[tokio::test]
    async fn graceful_stop_ends_every_wait_for_a_sign_in_and_none_starts_another() {
        let route = sign_in_route();
        let soft = AtomicBool::new(false);
        let req = CompletionRequest::default();
        let waits = (0..5).map(|_| until_soft_stop(route.sign_in(&req, true, None), Some(&soft)));
        let all = futures::future::join_all(waits);
        let stop = async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            soft.store(true, Ordering::SeqCst);
            Instant::now()
        };
        let (results, stopped) = tokio::join!(all, stop);
        assert!(stopped.elapsed() < Duration::from_secs(1));
        assert!(results.into_iter().all(|r| r.unwrap_err().is::<SetupStopped>()));
        assert_eq!(route.opened.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_login_refused_by_the_server_is_renewed_once_and_the_request_sent_again() {
        let route = sign_in_route();
        route.refuse_first.store(true, Ordering::SeqCst);
        let req = CompletionRequest::default();
        // The user takes longer than "Timeout After" allows a request.
        let send = send_signed_in(&route, &req, None, None, true, Some(Duration::from_millis(100)));
        let user = async {
            while route.opened.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
            route.signed_in.store(true, Ordering::SeqCst);
        };
        let (answer, ()) = tokio::join!(send, user);
        assert_eq!(answer.unwrap().text, "ok");
        assert_eq!((route.sent.load(Ordering::SeqCst), route.opened.load(Ordering::SeqCst)), (2, 1));

        // An entry of a pool with other keys fails instead.
        route.refuse_first.store(true, Ordering::SeqCst);
        let error = send_signed_in(&route, &req, None, None, false, None).await.unwrap_err();
        assert!(sign_in_error(&error).is_some());
        assert_eq!(route.opened.load(Ordering::SeqCst), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotator(ids: &[i64], force_rotation: bool, frequency: usize) -> KeyRotator {
        let entries = ids
            .iter()
            .map(|&id| KeyPoolEntry {
                id,
                name: format!("K{id}"),
                api_key: format!("sk-{id}"),
                enabled: true,
                ..Default::default()
            })
            .collect();
        KeyRotator::with_rotation(entries, force_rotation, frequency)
    }

    fn picked(pick: PoolPick) -> i64 {
        match pick {
            PoolPick::Ready(e) => e.id,
            other => panic!("expected a key, got {other:?}"),
        }
    }

    /// Simulates the dispatcher on a request whose every send fails with a 503: which key each
    /// send went to, and after which sends it backed off.
    fn overloaded_run(rot: &KeyRotator, sends: usize) -> (Vec<i64>, Vec<usize>) {
        let ctx = KeyContext::Translation;
        let mut failed = HashSet::new();
        let (mut order, mut backoffs) = (Vec::new(), Vec::new());
        for n in 0..sends {
            let id = picked(pick_untried_primary(rot, ctx, &mut failed, &HashSet::new()));
            order.push(id);
            if !another_untried_primary_ready(rot, ctx, &mut failed, id, true) {
                backoffs.push(n);
            }
        }
        (order, backoffs)
    }

    #[test]
    fn server_errors_try_every_key_once_then_back_off_once_per_round() {
        // forced rotation, frequency 1 (the reported setup)
        let (order, backoffs) = overloaded_run(&rotator(&[1, 2, 3], true, 1), 6);
        assert_eq!(order, vec![1, 2, 3, 1, 2, 3]);
        assert_eq!(backoffs, vec![2, 5]);
    }

    #[test]
    fn server_errors_leave_a_sticky_or_slow_rotating_key_at_once() {
        // sticky mode used to stay on the failed key (no cooldown for a 5xx)
        let (order, backoffs) = overloaded_run(&rotator(&[1, 2, 3], false, 1), 3);
        assert_eq!(order, vec![1, 2, 3]);
        assert_eq!(backoffs, vec![2]);
        let (order, _) = overloaded_run(&rotator(&[1, 2, 3], true, 5), 3);
        assert_eq!(order, vec![1, 2, 3]);
    }

    #[test]
    fn a_single_key_backs_off_after_every_server_error() {
        let (order, backoffs) = overloaded_run(&rotator(&[7], true, 1), 3);
        assert_eq!(order, vec![7, 7, 7]);
        assert_eq!(backoffs, vec![0, 1, 2]);
    }

    #[test]
    fn a_rate_limit_rests_the_key_and_is_not_counted_as_a_server_error() {
        let rot = rotator(&[1, 2], true, 1);
        let ctx = KeyContext::Translation;
        let mut failed = HashSet::new();
        let first = picked(pick_untried_primary(&rot, ctx, &mut failed, &HashSet::new()));
        rot.mark_cooldown(first, 60);
        assert!(another_untried_primary_ready(&rot, ctx, &mut failed, first, false));
        assert!(failed.is_empty());
        let second = picked(pick_untried_primary(&rot, ctx, &mut failed, &HashSet::new()));
        assert_ne!(first, second);
        // the rested key stays out; the other one failing too means waiting
        assert!(!another_untried_primary_ready(&rot, ctx, &mut failed, second, false));
    }

    #[test]
    fn probing_for_a_ready_key_does_not_use_it() {
        let rot = rotator(&[1, 2, 3], true, 1);
        let ctx = KeyContext::Translation;
        let mut failed = HashSet::new();
        assert_eq!(picked(pick_untried_primary(&rot, ctx, &mut failed, &HashSet::new())), 1);
        assert!(another_untried_primary_ready(&rot, ctx, &mut failed, 1, true));
        // the probe did not move the cursor past key 2
        assert_eq!(picked(pick_untried_primary(&rot, ctx, &mut failed, &HashSet::new())), 2);
    }

    fn checks_cfg(entries: &[(&str, Value)]) -> ConfigStore {
        let cfg = ConfigStore::new(glossarion_core::db::Db::open_in_memory().unwrap());
        let mut map = serde_json::Map::new();
        for (k, v) in entries {
            map.insert((*k).to_string(), v.clone());
        }
        cfg.patch(&map).unwrap();
        cfg
    }

    /// A mock Gemini API: `(model, API key, thinkingConfig)` of every request, in arrival order.
    type GeminiSeen = Arc<Mutex<Vec<(String, String, Value)>>>;

    async fn gemini_server() -> (String, GeminiSeen) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = GeminiSeen::default();
        let recorded = seen.clone();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let seen = recorded.clone();
                tokio::spawn(async move {
                    let (mut buf, mut chunk) = (Vec::new(), [0u8; 65536]);
                    let (head, body) = loop {
                        let n = sock.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                        let head = String::from_utf8_lossy(&buf[..end]).to_string();
                        let header = |name: &str| {
                            head.lines()
                                .filter_map(|l| l.split_once(':'))
                                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                                .map(|(_, v)| v.trim().to_string())
                                .unwrap_or_default()
                        };
                        let len: usize = header("content-length").parse().unwrap_or(0);
                        if buf.len() >= end + 4 + len {
                            let model = head.split("/models/").nth(1).and_then(|r| r.split(':').next()).unwrap_or("");
                            break (
                                (model.to_string(), header("x-goog-api-key")),
                                serde_json::from_slice::<Value>(&buf[end + 4..end + 4 + len]).unwrap_or_default(),
                            );
                        }
                    };
                    let thinking = body.pointer("/generationConfig/thinkingConfig").cloned().unwrap_or_default();
                    seen.lock().unwrap().push((head.0, head.1, thinking));
                    let text = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]},
                        "finishReason": "STOP"}]})
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                        text.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        (base, seen)
    }

    /// Sends one parallel request per entry of `keys` through the real key rotation with the thinking
    /// level set to `xhigh`: what the server got, sorted, and the "API call in progress" lines.
    async fn rotate(keys: Vec<Value>) -> (Vec<(String, String, Value)>, Vec<String>) {
        rotate_with(keys, &[]).await
    }

    /// [`rotate`] with other settings on top.
    async fn rotate_with(keys: Vec<Value>, settings: &[(&str, Value)]) -> (Vec<(String, String, Value)>, Vec<String>) {
        let (base, seen) = gemini_server().await;
        let sends = keys.len();
        let keys: Vec<Value> = keys
            .into_iter()
            .enumerate()
            .map(|(i, mut key)| {
                key["name"] = json!(format!("K{}", i + 1));
                key["api_key"] = json!(format!("fake-{}", i + 1));
                key["provider"] = json!("gemini");
                key
            })
            .collect();
        let mut all = vec![
            ("model", json!("gemini-helium")),
            ("thinking_level", json!("xhigh")),
            ("enable_gemini_thinking", json!(true)),
            ("use_multi_api_keys", json!(true)),
            ("multi_api_keys", json!(keys)),
            ("force_key_rotation", json!(true)),
            ("rotation_frequency", json!(1)),
            ("use_main_key_fallback", json!(false)),
            ("use_fallback_keys", json!(false)),
            ("enable_streaming", json!(false)),
            ("delay", json!(0)),
        ];
        all.extend_from_slice(settings);
        let cfg = checks_cfg(&all);
        let dir = tempfile::tempdir().unwrap();
        // Gemini keys ignore custom endpoints: the provider itself points at the mock server.
        let mut registry = ProviderRegistry::load(dir.path()).unwrap();
        let mut gemini = registry.get("gemini").unwrap().clone();
        gemini.base_url = base.clone();
        registry.save_manifest(gemini).unwrap();
        for key in &keys {
            let (manifest, _) = registry.resolve_for_key("gemini", key["model"].as_str().unwrap(), "gemini-helium");
            assert_eq!(manifest.effective_base_url(), base);
        }
        let providers = Arc::new(Mutex::new(registry));
        let rotators = build_context_rotators(&cfg, &providers, KeyContext::Translation, "gemini-helium");
        let bus = EventBus::new(64);
        let mut events = bus.subscribe();
        let base_req = CompletionRequest {
            messages: vec![glossarion_providers::ChatMessage { role: "user".into(), content: "text".into() }],
            ..Default::default()
        };
        let cancel = CancellationToken::new();
        let calls = (0..sends).map(|_| {
            dispatch_completion(DispatchContext {
                config: &cfg,
                providers: &providers,
                rotators: &rotators,
                default_model_spec: "gemini-helium",
                base_req: &base_req,
                max_retries: 1,
                cancel: &cancel,
                soft_stop: None,
                bus: Some(&bus),
                job_id: "job",
                book_id: "book",
                stage: "translate",
                tag: "ch",
                chapter_key: "ch",
                allow_streaming: false,
                check_refusals: false,
                retry_truncated: false,
            })
        });
        for result in futures::future::join_all(calls).await {
            result.unwrap();
        }
        let mut lines = Vec::new();
        while let Ok(frame) = events.try_recv() {
            let text = frame.data.to_string();
            if text.contains("API call in progress") {
                lines.push(text);
            }
        }
        let mut got = seen.lock().unwrap().clone();
        got.sort_by(|a, b| a.1.cmp(&b.1));
        (got, lines)
    }

    /// Pages the sign-ins of these tests opened (no real browser), by the client id in their URL.
    fn opened_pages(client: &str) -> usize {
        static URLS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
        let urls = URLS.get_or_init(|| {
            glossarion_providers::auth::set_url_opener(Some(Arc::new(|url: &str| {
                URLS.get().unwrap().lock().unwrap().push(url.to_string());
            })));
            Mutex::default()
        });
        let query = format!("client_id={client}&");
        urls.lock().unwrap().iter().filter(|url| url.contains(&query)).count()
    }

    /// Point `authgpt` at `dir` without a saved login, on a free callback port.
    fn signed_out_authgpt(registry: &mut ProviderRegistry, client: &str, dir: &std::path::Path) {
        let mut manifest = registry.get("authgpt").unwrap().clone();
        manifest.auth_dir = Some(dir.to_path_buf());
        let auth = manifest.auth.as_mut().unwrap();
        auth.client_id = client.into();
        auth.callback_port = None;
        auth.token_url = "http://127.0.0.1:9/token".into();
        auth.token_file = dir.join("tokens.json").to_string_lossy().into_owned();
        registry.save_manifest(manifest).unwrap();
        let saved = registry.get("authgpt").unwrap().auth.clone().unwrap();
        assert!(saved.callback_port.is_none() && saved.auto_login && saved.client_id == client);
    }

    /// Owner's report: five workers on an expired AuthGPT login, then Stop.
    #[tokio::test]
    async fn stop_ends_a_run_that_waits_for_the_browser_sign_in() {
        assert_eq!(opened_pages("dispatch-stop"), 0);
        for graceful in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut registry = ProviderRegistry::load(dir.path()).unwrap();
            signed_out_authgpt(&mut registry, "dispatch-stop", dir.path());
            let cfg = checks_cfg(&[("model", json!("authgpt/gpt-6")), ("delay", json!(0)), ("api_key", json!(""))]);
            let providers = Arc::new(Mutex::new(registry));
            let rotators = build_context_rotators(&cfg, &providers, KeyContext::Translation, "authgpt/gpt-6");
            let bus = EventBus::new(64);
            let mut events = bus.subscribe();
            let base_req = CompletionRequest {
                messages: vec![glossarion_providers::ChatMessage { role: "user".into(), content: "text".into() }],
                ..Default::default()
            };
            let (cancel, soft_stop) = (CancellationToken::new(), AtomicBool::new(false));
            let before = opened_pages("dispatch-stop");
            let calls = futures::future::join_all((0..5).map(|_| {
                dispatch_completion(DispatchContext {
                    config: &cfg,
                    providers: &providers,
                    rotators: &rotators,
                    default_model_spec: "authgpt/gpt-6",
                    base_req: &base_req,
                    max_retries: 3,
                    cancel: &cancel,
                    soft_stop: Some(&soft_stop),
                    bus: Some(&bus),
                    job_id: "job",
                    book_id: "book",
                    stage: "translate",
                    tag: "ch",
                    chapter_key: "ch",
                    allow_streaming: false,
                    check_refusals: false,
                    retry_truncated: false,
                })
            }));
            let stop = async {
                for _ in 0..200 {
                    if opened_pages("dispatch-stop") > before {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                if graceful {
                    soft_stop.store(true, Ordering::SeqCst);
                } else {
                    cancel.cancel();
                }
                Instant::now()
            };
            let (results, stopped) = tokio::join!(calls, stop);
            println!("graceful={graceful}: workers ended after {:.3} s", stopped.elapsed().as_secs_f64());
            assert!(stopped.elapsed() < Duration::from_secs(1));
            for result in results {
                assert_eq!(result.unwrap_err().to_string(), "Cancelled");
            }
            assert_eq!(opened_pages("dispatch-stop") - before, 1, "one browser, and none after the stop");
            let mut log = String::new();
            while let Ok(frame) = events.try_recv() {
                log += &frame.data.to_string();
            }
            assert_eq!(log.matches("AuthGPT: sign-in needed: no ChatGPT account is signed in").count(), 1, "{log}");
            assert_eq!(log.matches("AuthGPT: sign-in cancelled").count(), 1);
            assert!(!log.contains("API call in progress"), "{log}");
        }
    }

    /// A pool entry whose account is signed out does not hold up the run.
    #[tokio::test]
    async fn a_signed_out_pool_key_leaves_the_request_to_the_next_key() {
        assert_eq!(opened_pages("dispatch-pool"), 0);
        let (base, seen) = gemini_server().await;
        let dir = tempfile::tempdir().unwrap();
        let mut registry = ProviderRegistry::load(dir.path()).unwrap();
        signed_out_authgpt(&mut registry, "dispatch-pool", dir.path());
        let mut gemini = registry.get("gemini").unwrap().clone();
        gemini.base_url = base;
        registry.save_manifest(gemini).unwrap();
        let cfg = checks_cfg(&[
            ("model", json!("gemini-helium")),
            ("use_multi_api_keys", json!(true)),
            ("multi_api_keys", json!([
                {"name": "K1", "api_key": "", "provider": "authgpt", "model": "authgpt/gpt-6"},
                {"name": "K2", "api_key": "fake-2", "provider": "gemini", "model": "gemini-helium"},
            ])),
            ("use_main_key_fallback", json!(false)),
            ("use_fallback_keys", json!(false)),
            ("enable_streaming", json!(false)),
            ("delay", json!(0)),
        ]);
        let providers = Arc::new(Mutex::new(registry));
        let rotators = build_context_rotators(&cfg, &providers, KeyContext::Translation, "gemini-helium");
        let bus = EventBus::new(64);
        let mut events = bus.subscribe();
        let base_req = CompletionRequest {
            messages: vec![glossarion_providers::ChatMessage { role: "user".into(), content: "text".into() }],
            ..Default::default()
        };
        for _ in 0..2 {
            let answer = dispatch_completion(DispatchContext {
                config: &cfg,
                providers: &providers,
                rotators: &rotators,
                default_model_spec: "gemini-helium",
                base_req: &base_req,
                max_retries: 1,
                cancel: &CancellationToken::new(),
                soft_stop: None,
                bus: Some(&bus),
                job_id: "job",
                book_id: "book",
                stage: "translate",
                tag: "ch",
                chapter_key: "ch",
                allow_streaming: false,
                check_refusals: false,
                retry_truncated: false,
            })
            .await
            .unwrap();
            assert!(answer.key_label.ends_with(":K2"), "{}", answer.key_label);
        }
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert_eq!(opened_pages("dispatch-pool"), 0);
        let mut log = String::new();
        while let Ok(frame) = events.try_recv() {
            log += &frame.data.to_string();
        }
        assert!(log.contains("K1: its account is not signed in; using the next key of the pool"), "{log}");
    }

    /// Auto Redaction: the server gets placeholders for the listed words, the glossary block as it is and nothing
    /// extra; the reply comes back with the words. The glossary's own requests are not redacted.
    #[tokio::test]
    async fn auto_redaction_hides_the_listed_words_from_the_server_only() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen: Arc<Mutex<Vec<Value>>> = Arc::default();
        let recorded = seen.clone();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let (mut buf, mut chunk) = (Vec::new(), [0u8; 65536]);
                let body: Value = loop {
                    let n = sock.read(&mut chunk).await.unwrap();
                    assert!(n > 0, "the request ended early");
                    buf.extend_from_slice(&chunk[..n]);
                    let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                    if let Ok(body) = serde_json::from_slice(&buf[end + 4..]) {
                        break body;
                    }
                };
                let said = body.pointer("/contents/0/parts/0/text").cloned().unwrap_or_default();
                recorded.lock().unwrap().push(body);
                let text = json!({"candidates": [{"content": {"role": "model", "parts": [{"text": said}]},
                    "finishReason": "STOP"}]})
                .to_string();
                let head = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close";
                let _ = sock.write_all(format!("{head}\r\nContent-Length: {}\r\n\r\n{text}", text.len()).as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let mut registry = ProviderRegistry::load(dir.path()).unwrap();
        let mut gemini = registry.get("gemini").unwrap().clone();
        gemini.base_url = base;
        registry.save_manifest(gemini).unwrap();
        let providers = Arc::new(Mutex::new(registry));
        let system = crate::tsettings::with_glossary("이서연을 번역", "* 이서연 = Seoyeon Lee", "Glossary:");
        let source = "이서연이 왔다. Annual Ann";
        let base_req = CompletionRequest {
            system_prompt: system.clone(),
            messages: vec![glossarion_providers::ChatMessage { role: "user".into(), content: source.into() }],
            ..Default::default()
        };
        for (enabled, stage) in [(true, "translate"), (false, "translate"), (true, "glossary")] {
            let cfg = checks_cfg(&[
                ("model", json!("gemini-helium")),
                ("use_multi_api_keys", json!(true)),
                ("multi_api_keys", json!([{"name": "K1", "api_key": "fake", "provider": "gemini", "model": "gemini-helium"}])),
                ("enable_streaming", json!(false)),
                ("delay", json!(0)),
                ("auto_redaction_words", json!(["이서연", "Ann"])),
                ("auto_redaction_enabled", json!(enabled)),
            ]);
            let rotators = build_context_rotators(&cfg, &providers, KeyContext::Translation, "gemini-helium");
            let answer = dispatch_completion(DispatchContext {
                config: &cfg,
                providers: &providers,
                rotators: &rotators,
                default_model_spec: "gemini-helium",
                base_req: &base_req,
                max_retries: 1,
                cancel: &CancellationToken::new(),
                soft_stop: None,
                bus: None,
                job_id: "job",
                book_id: "book",
                stage,
                tag: "ch",
                chapter_key: "ch",
                allow_streaming: false,
                check_refusals: false,
                retry_truncated: false,
            })
            .await
            .unwrap();
            assert_eq!(answer.response.text, source);
        }
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 3);
        let user = |i: usize| seen[i].pointer("/contents/0/parts/0/text").and_then(|t| t.as_str()).unwrap().to_string();
        let sys = |i: usize| seen[i].pointer("/systemInstruction/parts/0/text").and_then(|t| t.as_str()).unwrap().to_string();
        assert!(user(0).starts_with("<Context_") && user(0).contains(">이 왔다. Annual <Context_"), "{}", user(0));
        assert!(sys(0).starts_with("<Context_"), "{}", sys(0));
        assert!(sys(0).ends_with(">을 번역\n\nGlossary:\n* 이서연 = Seoyeon Lee"), "{}", sys(0));
        for i in [1, 2] {
            assert_eq!((user(i).as_str(), sys(i).as_str()), (source, system.as_str()));
        }
    }

    fn levels(got: &[(String, String, Value)]) -> Vec<(String, String, String)> {
        got.iter()
            .map(|(m, k, t)| (m.clone(), k.clone(), t["thinkingLevel"].as_str().unwrap_or("").to_string()))
            .collect()
    }

    /// Reported: rotating keys, gemini-helium, thinking level xhigh, and requests went out with high.
    #[tokio::test]
    async fn every_rotating_gemini_key_sends_the_thinking_level_set_in_settings() {
        let models = ["gemini-helium", "gemini-4-hydrogen", "gemini-helium", "gemini-4-neon"];
        let (got, lines) = rotate(models.iter().map(|m| json!({"model": m})).collect()).await;
        let expected: Vec<(String, String, String)> = models
            .iter()
            .enumerate()
            .map(|(i, m)| (m.to_string(), format!("fake-{}", i + 1), "XHIGH".to_string()))
            .collect();
        assert_eq!(levels(&got), expected);
        assert_eq!(lines.len(), 4);
        for (i, model) in models.iter().enumerate() {
            let line = lines.iter().find(|l| l.contains(&format!("multi:K{}", i + 1))).unwrap();
            assert!(line.contains("reasoning=xhigh") && line.contains(&format!("model={model}")), "{line}");
        }
    }

    /// A model that has no xhigh gets the nearest level it has, and the log shows that level.
    #[tokio::test]
    async fn the_log_shows_the_level_a_model_without_xhigh_really_gets() {
        let (got, lines) = rotate(vec![json!({"model": "gemini-helium"}), json!({"model": "gemini-4-argon"})]).await;
        assert_eq!(levels(&got).iter().map(|l| l.2.as_str()).collect::<Vec<_>>(), ["XHIGH", "HIGH"]);
        let argon = lines.iter().find(|l| l.contains("model=gemini-4-argon")).unwrap();
        assert!(argon.contains("(reasoning=high, lowered from xhigh ·"), "{argon}");
        // the model that takes the level names it alone
        let helium = lines.iter().find(|l| l.contains("model=gemini-helium")).unwrap();
        assert!(helium.contains("(reasoning=xhigh ·"), "{helium}");
    }

    /// Every request of a model that lowers the level says so, not only the first one.
    #[tokio::test]
    async fn every_request_line_names_the_level_it_was_lowered_from() {
        let (_, lines) = rotate((0..3).map(|_| json!({"model": "gemini-4-argon"})).collect()).await;
        assert_eq!(lines.iter().filter(|l| l.contains("reasoning=high, lowered from xhigh")).count(), 3);
    }

    /// The next gemini-helium: a new id is not in the table yet, and its levels are not guessed.
    #[tokio::test]
    async fn a_model_the_levels_table_does_not_have_is_sent_the_level_set_in_settings() {
        let models = ["gemini-7-krypton", "gemini-lithium", "gemini-4-carbon"];
        let (got, _) = rotate(models.iter().map(|m| json!({"model": m})).collect()).await;
        assert_eq!(levels(&got).iter().map(|l| l.2.as_str()).collect::<Vec<_>>(), ["XHIGH", "XHIGH", "HIGH"]);
    }

    /// A key's own level (its effort, or a `thinking_config` custom parameter as PySide6 saves it)
    /// is sent for that key only.
    #[tokio::test]
    async fn a_level_set_on_one_key_wins_for_that_key_only() {
        let (got, lines) = rotate(vec![
            json!({"model": "gemini-helium"}),
            json!({"model": "gemini-helium", "reasoning_effort": "low"}),
            json!({"model": "gemini-helium", "request_parameters": {"thinking_config": {"thinking_level": "medium"}}}),
        ])
        .await;
        let sent = levels(&got);
        assert_eq!((sent[0].2.as_str(), sent[1].2.as_str()), ("XHIGH", "LOW"));
        assert_eq!(sent[2].2.to_ascii_lowercase(), "medium");
        assert!(lines.iter().all(|l| !l.contains(" from ")), "{lines:?}");
    }

    /// What thinking off sends (`gemini_request_thinking`): the model, its level and its budget.
    const THINKING_OFF: [(&str, Option<&str>, Option<i64>); 9] = [
        ("gemini-4-neon", Some("LOW"), None),
        ("gemini-4-carbon", Some("LOW"), None),
        ("gemini-helium", Some("LOW"), None),
        ("gemini-3-pro-preview", Some("LOW"), None),
        ("gemini-3-flash-preview", Some("MINIMAL"), None),
        // a Flash model without minimal
        ("gemini-3.8-flash", Some("LOW"), None),
        // not in the levels table yet
        ("gemini-5-krypton-flash", Some("MINIMAL"), None),
        ("gemini-2.5-flash", None, Some(0)),
        // cannot turn thinking off
        ("gemini-2.5-pro", None, Some(128)),
    ];

    /// Thinking off was sent as no thinking settings at all: the model then thought at its default
    /// level, and the log said "thinking disabled".
    #[tokio::test]
    async fn thinking_off_is_sent_to_the_gemini_api() {
        let keys = THINKING_OFF.iter().map(|(model, ..)| json!({"model": model})).collect();
        let (got, lines) = rotate_with(keys, &[("enable_gemini_thinking", json!(false))]).await;
        for (i, (model, level, budget)) in THINKING_OFF.iter().enumerate() {
            let (sent_model, _, thinking) = &got[i];
            assert_eq!(sent_model, model);
            assert_eq!(thinking["thinkingLevel"].as_str(), *level, "{model}");
            assert_eq!(thinking["thinkingBudget"].as_i64(), *budget, "{model}");
            let label = match (level, budget) {
                (Some(level), _) => format!("(reasoning={}, raised from off ·", level.to_lowercase()),
                (None, Some(0)) => "(thinking disabled ·".into(),
                (None, budget) => format!("(thinking budget={} ·", budget.unwrap()),
            };
            let line = lines.iter().find(|l| l.contains(&format!("multi:K{}", i + 1))).unwrap();
            assert!(line.contains(&label), "{line}");
        }
    }

    /// A thinking budget of 0 (thinking on, level high) was read as thinking off for Gemini 3 and
    /// later too: Gemini 3.1 Flash-Lite got `minimal`. Only the models that use a budget read it.
    #[tokio::test]
    async fn a_budget_of_0_only_turns_thinking_off_for_the_models_that_use_a_budget() {
        let expected = [
            ("gemini-3.1-flash-lite", Some("HIGH"), None),
            ("gemini-3-flash-preview", Some("HIGH"), None),
            ("gemini-4-neon", Some("HIGH"), None),
            ("gemini-helium", Some("HIGH"), None),
            // no version number: a level
            ("gemini-flash-latest", Some("HIGH"), None),
            ("gemini-2.5-flash", None, Some(0)),
            ("gemini-2.5-pro", None, Some(128)),
        ];
        let keys = expected.iter().map(|(model, ..)| json!({"model": model})).collect();
        let settings = [("thinking_level", json!("high")), ("thinking_budget", json!(0))];
        let (got, lines) = rotate_with(keys, &settings).await;
        for (i, (model, level, budget)) in expected.iter().enumerate() {
            let (sent_model, _, thinking) = &got[i];
            assert_eq!(sent_model, model);
            assert_eq!(thinking["thinkingLevel"].as_str(), *level, "{model}");
            assert_eq!(thinking["thinkingBudget"].as_i64(), *budget, "{model}");
        }
        assert!(lines.iter().all(|l| !l.contains("raised from off")), "{lines:?}");
    }

    /// The same settings on vertex/ and authgem-vertex/ (nothing is sent: Vertex has no test address).
    #[test]
    fn thinking_off_is_the_same_on_vertex() {
        let dir = tempfile::tempdir().unwrap();
        let registry = ProviderRegistry::load(dir.path()).unwrap();
        let thinking = |settings: &[(&str, Value)], stage: &str, key: Option<&str>, spec: &str| {
            let (manifest, model) = registry.resolve_model(spec);
            let mut req = CompletionRequest { model, ..Default::default() };
            let key = KeyPoolEntry { reasoning_effort: key.map(String::from), ..Default::default() };
            apply_thinking(&checks_cfg(settings), stage, "ch", manifest, &key, &mut req);
            let body = glossarion_providers::adapter_apis::vertex_gemini_body(&req);
            let sent = body["generationConfig"]["thinkingConfig"].clone();
            assert_eq!(sent, glossarion_providers::adapter::gemini_thinking_config(&req).unwrap_or_default());
            (sent["thinkingLevel"].as_str().map(String::from), sent["thinkingBudget"].as_i64())
        };
        let stored = ("thinking_level", json!("xhigh"));
        let off = [stored.clone(), ("enable_gemini_thinking", json!(false))];
        for route in ["vertex", "authgem-vertex"] {
            for (model, level, budget) in THINKING_OFF {
                let spec = format!("{route}/{model}");
                let expected = (level.map(String::from), budget);
                assert_eq!(thinking(&off, "translate", None, &spec), expected, "{spec}");
                // thinking switched off for one stage or one key only
                let ocr = thinking(&[stored.clone()], "manga_ocr", None, &spec);
                assert_eq!(ocr, expected, "{spec}");
                let key = thinking(&[stored.clone()], "translate", Some("off"), &spec);
                assert_eq!(key, expected, "{spec}");
            }
            let on = thinking(&[stored.clone()], "translate", None, &format!("{route}/gemini-4-neon"));
            assert_eq!(on, (Some("XHIGH".into()), None));
        }
    }

    #[test]
    fn response_checks_follow_the_settings_like_unified_api_client() {
        // defaults: empty-response heuristic off, missing finish reason allowed, 1000-char refusal limit
        let d = ResponseChecks::load(&checks_cfg(&[]));
        assert_eq!(d.refusal_length_limit, 1000);
        assert_eq!(d.forced_truncation_seconds, 3);
        assert_eq!(d.blocked_finish_reason("", None), None);
        assert_eq!(d.blocked_finish_reason("text", Some("content_filter")).as_deref(), Some("content_filter"));

        let on = ResponseChecks::load(&checks_cfg(&[
            ("disable_empty_safety_heuristic", json!(false)),
            ("unknown_finish_as_prohibited", json!(true)),
            ("refusal_pattern_length_limit", json!(0)),
            ("forced_truncation_seconds", json!(8)),
        ]));
        assert_eq!(on.refusal_length_limit, 1000);
        assert_eq!(on.forced_truncation_seconds, 8);
        assert_eq!(on.blocked_finish_reason("translated", None).as_deref(), Some("prohibited_content"));
        assert_eq!(on.blocked_finish_reason("translated", Some("stop")), None);
        assert_eq!(on.blocked_finish_reason("  ", Some("stop")).as_deref(), Some("stop"));
        // an empty answer cut by the token limit is a truncation, not a safety block
        assert_eq!(on.blocked_finish_reason("", Some("length")), None);
    }

    #[test]
    fn glossary_forced_truncation_can_count_as_complete() {
        let mut resp = CompletionResponse {
            text: "a".into(),
            forced_truncated: true,
            finish_reason: Some("length".into()),
            ..Default::default()
        };
        let off = ResponseChecks::load(&checks_cfg(&[]));
        assert!(!off.complete_glossary_forced_truncation("glossary", &mut resp));
        let on = ResponseChecks::load(&checks_cfg(&[("mark_glossary_forced_truncation_complete", json!(true))]));
        assert!(!on.complete_glossary_forced_truncation("translate", &mut resp));
        assert!(on.complete_glossary_forced_truncation("glossary", &mut resp));
        assert!(!resp.forced_truncated);
        assert_eq!(resp.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn respected_retry_after_waits_up_to_an_hour() {
        assert_eq!(server_retry_after_secs("HTTP 429 (retry_after=12s): slow down"), Some(12));
        assert_eq!(server_retry_after_secs("HTTP 429 (retry_after=86400s)"), Some(3600));
        assert_eq!(server_retry_after_secs("HTTP 429 rate limit"), None);
    }

    #[test]
    fn http_only_sends_openrouter_and_nvidia_without_a_stream() {
        assert_eq!(http_only_route(false, "openrouter"), None);
        assert_eq!(http_only_route(true, "openai"), None);
        let mut req = CompletionRequest {
            stream: true,
            temperature: Some(0.3),
            max_tokens: Some(1000),
            top_p: Some(0.9),
            reasoning_effort: Some("high".into()),
            ..Default::default()
        };
        let mut openrouter = req.clone();
        apply_http_only(&mut openrouter, http_only_route(true, "openrouter").unwrap());
        assert!(!openrouter.stream);
        assert_eq!(openrouter.top_p, Some(0.9));
        assert_eq!(openrouter.reasoning_effort.as_deref(), Some("high"));
        apply_http_only(&mut req, http_only_route(true, "nvidia").unwrap());
        assert!(!req.stream);
        assert_eq!((req.temperature, req.max_tokens), (Some(0.3), Some(1000)));
        assert_eq!((req.top_p, req.reasoning_effort), (None, None));
    }

    #[test]
    fn served_model_spec_follows_an_authgem_swap_only() {
        assert_eq!(
            served_model_spec("authgem/gemini-3.5-flash-lite", "authgem/gemini-4-neon".into()),
            "authgem/gemini-3.5-flash-lite"
        );
        assert_eq!(
            served_model_spec("authgem/gemini-3.5-flash", "authgem2/auto".into()),
            "authgem2/gemini-3.5-flash"
        );
        // a label (no swap reported) and other providers keep the requested spec
        assert_eq!(
            served_model_spec("4 Neon", "authgem/gemini-4-neon".into()),
            "authgem/gemini-4-neon"
        );
        assert_eq!(
            served_model_spec("authgem/gemini-x", "openai/gpt-5".into()),
            "openai/gpt-5"
        );
    }
    use glossarion_core::db::Db;
    use serde_json::Map;

    #[test]
    fn delay_range_text_parses_like_python() {
        assert_eq!(parse_delay_range_text("5"), Some((5.0, 5.0)));
        assert_eq!(parse_delay_range_text("5-7"), Some((5.0, 7.0)));
        assert_eq!(parse_delay_range_text("5 \u{2013} 7"), Some((5.0, 7.0)));
        assert_eq!(parse_delay_range_text("5-"), Some((5.0, 5.0)));
        assert_eq!(parse_delay_range_text("7-5"), Some((7.0, 7.0)));
        assert_eq!(parse_delay_range_text("0.5"), Some((0.5, 0.5)));
        assert_eq!(parse_delay_range_text(""), None);
        assert_eq!(parse_delay_range_text("-3"), None);
        assert_eq!(parse_delay_range_text("abc"), None);
    }

    #[test]
    fn global_delay_follows_delay_and_delay_max_settings() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open(&tmp.path().join("cfg.db")).unwrap();
        let cfg = ConfigStore::new(db);
        // a new user: PySide6's default range (settings_rules.delay_range_for: 3-7)
        assert_eq!(global_delay_range(&cfg), (3.0, 7.0));
        let mut up = Map::new();
        up.insert("delay".into(), json!(0.5));
        cfg.patch(&up).unwrap();
        assert_eq!(global_delay_range(&cfg), (0.5, 0.5));
        let mut up = Map::new();
        up.insert("delay".into(), json!(2.0));
        up.insert("delay_max".into(), json!(4.0));
        cfg.patch(&up).unwrap();
        assert_eq!(global_delay_range(&cfg), (2.0, 4.0));
        let mut up = Map::new();
        up.insert("delay".into(), json!("5-7"));
        up.insert("delay_max".into(), json!(""));
        cfg.patch(&up).unwrap();
        assert_eq!(global_delay_range(&cfg), (5.0, 7.0));
        let mut up = Map::new();
        up.insert("delay".into(), json!(0));
        up.insert("delay_max".into(), json!(null));
        cfg.patch(&up).unwrap();
        assert_eq!(global_delay_range(&cfg), (0.0, 0.0));
    }

    #[test]
    fn stagger_counts_the_delay_from_the_previous_call() {
        let t0 = Instant::now();
        let d = Duration::from_secs(3);
        // first call of a run goes out at once
        assert_eq!(plan_stagger(None, t0, d), (Duration::ZERO, t0));
        // a call 1s after the previous one finished waits the remaining 2s
        let (wait, slot) = plan_stagger(Some(t0), t0 + Duration::from_secs(1), d);
        assert_eq!(wait, Duration::from_secs(2));
        assert_eq!(slot, t0 + d);
        // a second queued call gets the next slot, not the same one
        let (wait2, slot2) = plan_stagger(Some(slot), t0 + Duration::from_secs(1), d);
        assert_eq!(wait2, Duration::from_secs(5));
        assert_eq!(slot2, t0 + d * 2);
        // after the delay has passed: no wait
        let now = t0 + Duration::from_secs(4);
        assert_eq!(plan_stagger(Some(t0), now, d), (Duration::ZERO, now));
        // a gap of more than twice the delay is a new run
        let now = t0 + Duration::from_secs(7);
        assert_eq!(plan_stagger(Some(t0), now, d), (Duration::ZERO, now));
    }

    #[test]
    fn resolve_thinking_params_honors_taxonomy_defaults_and_explicit_disable() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open(&tmp.path().join("cfg.db")).unwrap();
        let cfg = ConfigStore::new(db);

        // Fresh DB (no user edits yet) MUST match taxonomy.json defaults!
        assert_eq!(
            resolve_thinking_params(&cfg, "gemini", ""),
            (Some("high".into()), None)
        );
        assert_eq!(
            resolve_thinking_params(&cfg, "authnd", ""),
            (Some("medium".into()), None)
        );
        assert_eq!(
            resolve_thinking_params(&cfg, "openai", ""),
            (Some("medium".into()), None)
        );
        assert_eq!(
            resolve_thinking_params(&cfg, "deepseek", ""),
            (Some("high".into()), None)
        );
        // Anthropic thinking defaults to off
        assert_eq!(resolve_thinking_params(&cfg, "anthropic", ""), (None, None));

        // Explicit "none" / "off" MUST disable instead of falling back to default
        let mut updates = Map::new();
        updates.insert("gpt_effort".into(), json!("none"));
        updates.insert("thinking_level".into(), json!("off"));
        updates.insert("enable_anthropic_thinking".into(), json!(true));
        cfg.patch(&updates).unwrap();

        assert_eq!(resolve_thinking_params(&cfg, "authnd", ""), (None, None));
        assert_eq!(resolve_thinking_params(&cfg, "gemini", ""), (None, None));
        assert_eq!(resolve_thinking_params(&cfg, "authgem", ""), (None, None));
        assert_eq!(
            resolve_thinking_params(&cfg, "anthropic", ""),
            (Some("medium".into()), Some(10_000))
        );
    }

    #[test]
    fn gemini_on_vertex_follows_the_gemini_thinking_settings() {
        let dir = tempfile::tempdir().unwrap();
        let registry = ProviderRegistry::load(dir.path()).unwrap();
        for (spec, provider) in [
            ("vertex/gemini-helium", "gemini"),
            ("authgem-vertex/gemini-helium", "gemini"),
            ("vertex_ai/claude-sonnet-4@20250514", "vertex"),
            ("vertex/gemini-3-pro-image-preview", "vertex"),
            ("gemini-helium", "gemini"),
        ] {
            let (manifest, model) = registry.resolve_model(spec);
            assert_eq!(thinking_provider(manifest, &model), provider, "{spec}");
        }
    }

    #[test]
    fn authgem_error_classification_and_thinking_level() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open(&tmp.path().join("cfg2.db")).unwrap();
        let cfg = ConfigStore::new(db);

        assert_eq!(
            resolve_thinking_params(&cfg, "authgem", ""),
            (Some("high".into()), None)
        );
        assert!(is_retryable_error(
            "The Gemini app answered 4 Neon with its error reply instead of a translation: \"I seem to be encountering an error.\""
        ));
        assert!(is_retryable_error(
            "The Gemini app stopped 4 Neon's answer part way with an error; the partial translation was not kept."
        ));
        assert!(is_retryable_error("The Gemini app sent no answer."));
        assert!(is_fatal_auth_error(
            "The saved Google session ended. Sign in again under Settings → Providers → AuthGem (Gemini Web)."
        ));
        assert!(is_fatal_auth_error(
            "AuthGem needs a Google sign-in. Sign in under Settings → Providers → AuthGem (Gemini Web)."
        ));
    }
}
