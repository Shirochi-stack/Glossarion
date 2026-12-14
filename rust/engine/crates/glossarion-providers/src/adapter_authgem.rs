//! AuthGem (`authgem/`) provider adapter — runs inside a signed-in `gemini.google.com`
//! Chrome CDP session (never copying cookies out of the browser), adapted directly from
//! Legacy Glossarion v9.15.29 (`authgem_auth.py` + `gemini_free.py` PRs #321, #323, #324):
//!
//! - Issue #319 fix: only a `gemini.google.com` WIZ token counts (never `accounts.google.com`);
//!   Google Login finishes by opening `gemini.google.com/app?hl=en` in the same visible window.
//! - PR #323 fix: model picker poll (`otAQ7b`) keeps every available picker row including
//!   modes such as `4 Neon` (`authgem/gemini-4-neon`), while locked rows (`4 Carbon`) stay absent.
//! - PR #324 fix: `4 Neon` runs via the same `StreamGenerate` RPC as `4 Hydrogen` with
//!   thinking level (slot 80: Low=1 / Medium=4 / High=2), live streaming, and chat cleanup (`GzXR5e`).
//! - Slot 31 failed-answer guard: canned Gemini error replies ("I seem to be encountering an error...")
//!   and cut-off partial answers flagged in slot 31 return retryable errors instead of being saved.

use crate::adapter::{
    ChatMessage, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, StreamCallback,
    StreamDelta,
};
use crate::auth::browser::{
    create_page_target, find_chromium, free_port, wait_for_cdp, BrowserProcess, CdpClient,
};
use crate::auth::token_store::{self, TokenFile};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use chrono::Utc;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const GEMINI_WEB_HOST: &str = "gemini.google.com";
pub const GEMINI_WEB_ORIGIN: &str = "https://gemini.google.com";
pub const GEMINI_WEB_APP_URL: &str = "https://gemini.google.com/app?hl=en";
const GEMINI_WEB_STREAM_PATH: &str =
    "/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate";
const GEMINI_WEB_BATCH_PATH: &str = "/_/BardChatUi/data/batchexecute";
const GEMINI_WEB_MODEL_HEADER: &str = "x-goog-ext-525001261-jspb";
const RPC_LIST_MODELS: &str = "otAQ7b";
const RPC_DELETE_CHAT: &str = "GzXR5e";
const DEFAULT_WEB_MODEL: &str = "auto";
const GEMINI_WEB_MODELS_TTL: Duration = Duration::from_secs(600);
const GEMINI_WEB_POLL_MS: u64 = 250;
const GEMINI_WEB_LOAD_TIMEOUT: Duration = Duration::from_secs(45);
const GEMINI_APP_SETTLE_SECS: u64 = 20;

/// Protobuf field 81 (0-based slot 80) in the Gemini app StreamGenerate request.
const GEMINI_WEB_THINKING_SLOT: usize = 80;
/// Slot 31 of the answer frame is `true` when the Gemini app failed the answer
/// (canned error reply or cut-off partial translation).
const ANSWER_FAILED_SLOT: usize = 31;
/// Failed answers up to this length are quoted as Gemini's canned error reply.
const CANNED_REPLY_MAX: usize = 300;
/// Error code inside an answer frame meaning this model's usage limit is exhausted.
const GEMINI_WEB_LIMIT_CODE: i64 = 1037;

const GOOGLE_SIGN_IN_URL: &str =
    "https://accounts.google.com/ServiceLogin?hl=en&continue=https%3A%2F%2Fgemini.google.com%2Fapp%3Fhl%3Den";

const GOOGLE_SESSION_COOKIES: &[&str] = &[
    "SID",
    "__Secure-1PSID",
    "__Secure-3PSID",
    "HSID",
    "SSID",
    "APISID",
    "SAPISID",
];

pub const SIGN_IN_NEEDED: &str =
    "AuthGem needs a Google sign-in. Sign in under Settings → Providers → AuthGem (Gemini Web).";
pub const SESSION_ENDED: &str =
    "The saved Google session ended. Sign in again under Settings → Providers → AuthGem (Gemini Web).";

/// Known Gemini picker models (replaced live by `otAQ7b` whenever the Gemini app answers).
pub fn known_web_models() -> BTreeMap<String, (String, String)> {
    let mut m = BTreeMap::new();
    m.insert(
        "auto".into(),
        ("8c46e95b1a07cecc".into(), "Auto".into()),
    );
    m.insert(
        "gemini-4-hydrogen".into(),
        ("56fdd199312815e2".into(), "4 Hydrogen".into()),
    );
    m.insert(
        "gemini-4-neon".into(),
        ("e6fa609c3fa255c0".into(), "4 Neon".into()),
    );
    m.insert(
        "gemini-4-carbon".into(),
        ("95a4c0abcba24364".into(), "4 Carbon".into()),
    );
    m
}

struct WebModelsCache {
    models: BTreeMap<String, (String, String)>,
    fetched_at: Option<Instant>,
}

fn web_models_cache() -> &'static Mutex<WebModelsCache> {
    static CACHE: OnceLock<Mutex<WebModelsCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(WebModelsCache {
            models: BTreeMap::new(),
            fetched_at: None,
        })
    })
}

/// Serialize Chromium access to the persistent AuthGem profile (Chrome allows one process per profile).
fn authgem_browser_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

pub fn reset_web_session_cache() {
    if let Ok(mut guard) = web_models_cache().lock() {
        guard.models.clear();
        guard.fetched_at = None;
    }
}

fn authgem_profile_dir(manifest: &ProviderManifest) -> PathBuf {
    let base = manifest
        .auth_dir
        .clone()
        .unwrap_or_else(crate::paths::data_dir_or_temp);
    base.join("authgem_chrome_profile")
}

fn authgem_session_token_path(manifest: &ProviderManifest) -> Result<PathBuf> {
    let auth = manifest
        .auth
        .as_ref()
        .ok_or_else(|| anyhow!("AuthGem manifest missing [auth] config"))?;
    token_store::token_path(manifest, auth)
}

pub fn authgem_has_session(manifest: &ProviderManifest) -> bool {
    let Some(auth) = manifest.auth.as_ref() else {
        return false;
    };
    token_store::load_any_tokens(manifest, auth)
        .ok()
        .flatten()
        .map(|t| !t.access_token.trim().is_empty())
        .unwrap_or(false)
}

fn mark_authgem_session(manifest: &ProviderManifest, active: bool, account: Option<String>) {
    let Ok(path) = authgem_session_token_path(manifest) else {
        return;
    };
    if active {
        let mut extra = serde_json::Map::new();
        if let Some(acct) = account {
            extra.insert("account".into(), Value::String(acct));
        }
        let tf = TokenFile {
            access_token: "gemini_web_session".into(),
            extra,
            ..Default::default()
        };
        let _ = token_store::write_tokens(&path, &tf);
    } else {
        let _ = token_store::remove_tokens(&path);
    }
}

fn hex16_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[0-9a-f]{16}$").unwrap())
}

fn non_slug_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^a-z0-9.]+").unwrap())
}

fn cite_marker_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[cite(?:_start|_end)?(?::\s*[\d,\s]*)?\]").unwrap())
}

fn placeholder_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?m)\n*^[ \t]*https?://googleusercontent\.com/[\w\-/]+[ \t]*$").unwrap()
    })
}

fn placeholder_link_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"https?://googleusercontent\.com/[\w\-/]+").unwrap())
}

fn card_content_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*https?://googleusercontent\.com/card_content/\d+\s*$").unwrap()
    })
}

fn served_model_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#""([0-9a-f]{16})",null,null,"([^"]{1,40})",(?:true|false)"#).unwrap()
    })
}

/// Convert a Gemini picker label (`"4 Neon"`, `"Auto"`, `"4 Hydrogen"`) to its canonical
/// `authgem/` model slug (`"gemini-4-neon"`, `"auto"`, `"gemini-4-hydrogen"`).
pub fn web_model_name(label: &str) -> String {
    let trimmed = label.trim();
    let stripped = trimmed
        .strip_prefix("authgem/")
        .or_else(|| trimmed.strip_prefix("AUTHGEM/"))
        .unwrap_or(trimmed);
    let slug = non_slug_re()
        .replace_all(&stripped.to_ascii_lowercase(), "-")
        .trim_matches('-')
        .to_string();
    if slug.is_empty() || slug == "auto" {
        return slug;
    }
    if slug.starts_with("gemini-") {
        slug
    } else {
        format!("gemini-{slug}")
    }
}

pub fn strip_placeholder_links(text: &str) -> String {
    if !text.contains("googleusercontent.com/") {
        return text.to_string();
    }
    let step1 = placeholder_line_re().replace_all(text, "");
    let step2 = placeholder_link_re().replace_all(&step1, "");
    if text.starts_with('\n') {
        step2.into_owned()
    } else {
        step2.trim_start_matches('\n').to_string()
    }
}

pub fn clean_answer_text(raw: &str) -> String {
    let no_cite = cite_marker_re().replace_all(raw, "");
    strip_placeholder_links(&no_cite)
}

/// Parse every available model row from the Gemini picker RPC (`otAQ7b`) payload.
/// Keeps modes like `4 Neon` (PR #323 fix); locked models like `4 Carbon` are absent from the payload.
pub fn parse_web_models(payload: &Value) -> BTreeMap<String, (String, String)> {
    let mut found = BTreeMap::new();
    fn walk(value: &Value, found: &mut BTreeMap<String, (String, String)>) {
        let Some(arr) = value.as_array() else {
            return;
        };
        let entries: Vec<&Vec<Value>> = arr
            .iter()
            .filter_map(|item| item.as_array())
            .filter(|entry| {
                entry.len() > 3
                    && entry[0]
                        .as_str()
                        .map(|s| hex16_re().is_match(s))
                        .unwrap_or(false)
            })
            .collect();
        if entries.len() >= 2 {
            for entry in entries {
                let id = entry[0].as_str().unwrap_or("");
                let label = entry
                    .last()
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| entry.get(2).and_then(|v| v.as_str()).map(str::trim))
                    .unwrap_or("");
                let name = web_model_name(label);
                if !name.is_empty() && !found.contains_key(&name) {
                    found.insert(name, (id.to_string(), label.to_string()));
                }
            }
            return;
        }
        for item in arr {
            walk(item, found);
        }
    }
    walk(payload, &mut found);
    found
}

fn cache_web_models(payload: &Value) -> BTreeMap<String, (String, String)> {
    let models = parse_web_models(payload);
    if !models.is_empty() {
        if let Ok(mut guard) = web_models_cache().lock() {
            guard.models = models.clone();
            guard.fetched_at = Some(Instant::now());
        }
    }
    models
}

fn resolve_web_model(
    models: &BTreeMap<String, (String, String)>,
    requested: &str,
) -> Result<(String, String, String)> {
    let name = {
        let n = web_model_name(requested);
        if n.is_empty() {
            DEFAULT_WEB_MODEL.to_string()
        } else {
            n
        }
    };
    if let Some((id, label)) = models.get(&name) {
        return Ok((name, id.clone(), label.clone()));
    }
    let known = known_web_models();
    if let Some((id, label)) = known.get(&name) {
        return Ok((name, id.clone(), label.clone()));
    }
    let available: Vec<String> = models.keys().map(|k| format!("authgem/{k}")).collect();
    bail!(
        "The Gemini app has no model '{requested}'. Available: {}.",
        available.join(", ")
    )
}

/// The `authgem/<name>` model that answered (its id and label from the answer frame): the picker's
/// (or the known list's) name for that id, else the label as a name (`3.5 Flash-Lite` ->
/// `authgem/gemini-3.5-flash-lite`); empty when neither is known.
pub fn served_web_model(
    models: &BTreeMap<String, (String, String)>,
    served_id: &str,
    served_label: &str,
) -> String {
    let id = served_id.trim();
    if !id.is_empty() {
        if let Some(name) = models
            .iter()
            .find(|(_, (mid, _))| mid.as_str() == id)
            .map(|(name, _)| name.clone())
        {
            return format!("authgem/{name}");
        }
        if let Some(name) = known_web_models()
            .into_iter()
            .find(|(_, (mid, _))| mid.as_str() == id)
            .map(|(name, _)| name)
        {
            return format!("authgem/{name}");
        }
    }
    let name = web_model_name(served_label);
    if name.is_empty() {
        String::new()
    } else {
        format!("authgem/{name}")
    }
}

/// Map Glossarion's thinking level / budget into Gemini app's thinking level code (slot 80):
/// `low` = 1, `medium` = 4, `high` = 2.
pub fn resolve_web_thinking_level(req: &CompletionRequest) -> (&'static str, u8) {
    if req.thinking_budget == Some(0) {
        return ("low", 1);
    }
    match req
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("off" | "none" | "minimal" | "low") => ("low", 1),
        Some("medium") => ("medium", 4),
        Some("high" | "xhigh" | "max") => ("high", 2),
        _ => ("high", 2),
    }
}

fn web_frames(text: &str) -> Vec<Vec<Value>> {
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if !t.starts_with('[') {
            continue;
        }
        if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(t) {
            out.push(arr);
        }
    }
    out
}

fn collect_web_error_codes(value: &Value, out: &mut Vec<i64>) {
    if let Some(arr) = value.as_array() {
        for item in arr {
            if let Some(n) = item.as_i64() {
                if (1000..10000).contains(&n) {
                    out.push(n);
                }
            } else {
                collect_web_error_codes(item, out);
            }
        }
    }
}

fn extract_web_thoughts(inner: &Value) -> String {
    let Some(steps) = inner
        .get(4)
        .and_then(|v| v.get(0))
        .and_then(|v| v.get(37))
        .and_then(|v| v.get(0))
        .and_then(|v| v.as_array())
    else {
        return String::new();
    };
    steps
        .iter()
        .filter_map(|s| s.as_str().map(str::trim))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Incremental parser for Gemini app `StreamGenerate` frames.
pub struct WebAnswer {
    pub text: String,
    pub thinking: String,
    pub chat_id: String,
    pub served: String,
    pub served_id: String,
    pub codes: Vec<i64>,
    pub failed: bool,
    expect: String,
    swap_logged: bool,
    summarized: bool,
    seen_text_len: usize,
    pending: String,
    started: Instant,
    on_delta: Option<StreamCallback>,
}

impl WebAnswer {
    pub fn new(expect: String, on_delta: Option<StreamCallback>) -> Self {
        Self {
            text: String::new(),
            thinking: String::new(),
            chat_id: String::new(),
            served: String::new(),
            served_id: String::new(),
            codes: Vec::new(),
            failed: false,
            expect,
            swap_logged: false,
            summarized: false,
            seen_text_len: 0,
            pending: String::new(),
            started: Instant::now(),
            on_delta,
        }
    }

    pub fn feed(&mut self, chunk: &str) {
        self.pending.push_str(chunk);
        while let Some(pos) = self.pending.find('\n') {
            let line = self.pending[..pos].to_string();
            self.pending.drain(..=pos);
            self.parse_line(&line);
        }
    }

    pub fn finish(&mut self) {
        if !self.pending.is_empty() {
            let rem = std::mem::take(&mut self.pending);
            self.parse_line(&rem);
        }
    }

    fn emit_status(&self, msg: String) {
        if let Some(cb) = self.on_delta.as_ref() {
            cb(StreamDelta::Status(msg));
        }
    }

    fn handle_status_obj(&self, obj: &serde_json::Map<String, Value>) {
        if obj.contains_key("37") {
            let secs = self.started.elapsed().as_secs();
            self.emit_status(format!("🧠 [authgem] still thinking ({secs}s)…"));
        }
        if let Some(headline) = obj
            .get("7")
            .and_then(|v| v.as_array())
            .and_then(|a| a.last())
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            self.emit_status(format!("🧠 [authgem] {headline}"));
        }
    }

    fn parse_line(&mut self, line: &str) {
        for frame in web_frames(line) {
            for item in frame {
                let Some(arr) = item.as_array() else {
                    continue;
                };
                if arr.len() <= 2 || arr[0].as_str() != Some("wrb.fr") {
                    continue;
                }
                let Some(payload_str) = arr[2].as_str().filter(|s| !s.is_empty()) else {
                    if arr.len() > 5 {
                        for extra in &arr[5..] {
                            collect_web_error_codes(extra, &mut self.codes);
                        }
                    }
                    continue;
                };

                for cap in served_model_re().captures_iter(payload_str) {
                    if let Some(m) = cap.get(2) {
                        self.served = m.as_str().to_string();
                        self.served_id = cap
                            .get(1)
                            .map(|id| id.as_str().to_string())
                            .unwrap_or_default();
                    }
                }
                if !self.expect.is_empty()
                    && !self.served.is_empty()
                    && !self.swap_logged
                    && !self.served.eq_ignore_ascii_case(&self.expect)
                {
                    self.swap_logged = true;
                    self.emit_status(format!(
                        "⚠️ AuthGem: the Gemini app swapped {} for {} (this Google account cannot use {} right now); the answer comes from {}",
                        self.expect, self.served, self.expect, self.served
                    ));
                }

                let Ok(inner) = serde_json::from_str::<Value>(payload_str) else {
                    continue;
                };
                if let Some(inner_arr) = inner.as_array() {
                    if let Some(obj) = inner_arr.first().and_then(|v| v.as_object()) {
                        self.handle_status_obj(obj);
                        continue;
                    }
                    if let Some(cid) = inner_arr
                        .get(1)
                        .and_then(|v| v.get(0))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        self.chat_id = cid.to_string();
                    }
                    // PR #324: Slot 31 == true means the Gemini app marked this answer as failed
                    // (canned error reply or cut-off partial answer).
                    if inner_arr.get(ANSWER_FAILED_SLOT) == Some(&Value::Bool(true)) {
                        self.failed = true;
                    }
                    if let Some(obj) = inner_arr.get(2).and_then(|v| v.as_object()) {
                        self.handle_status_obj(obj);
                    }
                }

                if !self.summarized {
                    let thoughts = extract_web_thoughts(&inner);
                    if !thoughts.is_empty() {
                        self.summarized = true;
                        self.thinking = thoughts.clone();
                        if let Some(cb) = self.on_delta.as_ref() {
                            cb(StreamDelta::Thinking(thoughts));
                        }
                    }
                }

                let mut text_opt = inner
                    .get(4)
                    .and_then(|v| v.get(0))
                    .and_then(|v| v.get(1))
                    .and_then(|v| v.get(0))
                    .and_then(|v| v.as_str())
                    .map(String::from);

                if let Some(ref t) = text_opt {
                    if card_content_re().is_match(t) {
                        if let Some(card) = inner
                            .get(4)
                            .and_then(|v| v.get(0))
                            .and_then(|v| v.get(22))
                            .and_then(|v| v.get(0))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                        {
                            text_opt = Some(card.to_string());
                        }
                    }
                }

                if let Some(full) = text_opt {
                    if full.len() >= self.text.len() {
                        if full.starts_with(&self.text) && full.len() > self.seen_text_len {
                            let delta = full[self.seen_text_len..].to_string();
                            self.seen_text_len = full.len();
                            if !delta.is_empty() {
                                if let Some(cb) = self.on_delta.as_ref() {
                                    cb(StreamDelta::Content(delta));
                                }
                            }
                        } else {
                            self.seen_text_len = full.len();
                        }
                        self.text = full;
                    }
                }
            }
        }
    }

    pub fn finalize(self, label: &str) -> Result<CompletionResponse> {
        if self.text.trim().is_empty() {
            if self.codes.contains(&GEMINI_WEB_LIMIT_CODE) {
                bail!("429 The Gemini app's usage limit for {label} is used up for now.");
            }
            let detail = self
                .codes
                .first()
                .map(|c| format!(" (error code {c})"))
                .unwrap_or_default();
            bail!("The Gemini app sent no answer{detail}.");
        }
        if self.failed {
            // Never save a failed/canned/truncated Gemini app answer as a chapter translation!
            let reply = self.text.split_whitespace().collect::<Vec<_>>().join(" ");
            if reply.chars().count() <= CANNED_REPLY_MAX {
                bail!(
                    "The Gemini app answered {label} with its error reply instead of a translation: \"{reply}\""
                );
            }
            bail!(
                "The Gemini app stopped {label}'s answer part way with an error; the partial translation was not kept."
            );
        }
        let cleaned = clean_answer_text(&self.text);
        if cleaned.trim().is_empty() {
            bail!("The Gemini app sent an empty answer for {label}.");
        }
        let served_model = if !self.served.is_empty() {
            self.served
        } else {
            label.to_string()
        };
        Ok(CompletionResponse {
            text: cleaned,
            thinking_text: self.thinking,
            model: served_model,
            finish_reason: Some("stop".into()),
            was_streamed: true,
            ..Default::default()
        })
    }
}

// ---------------------------------------------------------------------------
// In-page fetch() driver over Chrome CDP (matches Legacy `_JS_START` / `_JS_TAKE`)
// ---------------------------------------------------------------------------
const JS_TOKENS: &str = r#"(() => {
  const w = window.WIZ_global_data || {};
  return JSON.stringify({
    at: w.SNlM0e || "",
    bl: w.cfb2h || "",
    sid: w.FdrFJe || "",
    push: w.qKIAYe || "",
    host: location.hostname || "",
    ready: document.readyState || ""
  });
})()"#;

const JS_START_TMPL: &str = r#"(() => {
  const A = window.__agw || (window.__agw = {seq: 0, jobs: {}});
  const id = String(++A.seq);
  const job = A.jobs[id] = {chunks: [], done: false, status: 0, error: ""};
  const ctl = new AbortController();
  job.ctl = ctl;
  const spec = __SPEC__;
  fetch(spec.url, {method: "POST", credentials: "include", headers: spec.headers, body: spec.body, signal: ctl.signal})
    .then(async (r) => {
      job.status = r.status;
      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      for (;;) {
        const step = await reader.read();
        if (step.done) break;
        job.chunks.push(decoder.decode(step.value, {stream: true}));
      }
      job.done = true;
    })
    .catch((e) => { job.error = String((e && e.message) || e); job.done = true; });
  return id;
})()"#;

const JS_TAKE_TMPL: &str = r#"(() => {
  const A = window.__agw, job = A && A.jobs[__ID__];
  if (!job) return JSON.stringify({gone: true});
  const out = {c: job.chunks.splice(0).join(""), done: job.done, status: job.status, error: job.error};
  if (job.done) delete A.jobs[__ID__];
  return JSON.stringify(out);
})()"#;

const JS_ABORT_TMPL: &str = r#"(() => {
  const A = window.__agw, job = A && A.jobs[__ID__];
  if (job && job.ctl) job.ctl.abort();
  return true;
})()"#;

struct GeminiWebPage {
    _process: BrowserProcess,
    client: CdpClient,
    at: String,
    bl: String,
    sid: String,
    reqid: u64,
}

impl GeminiWebPage {
    async fn open(manifest: &ProviderManifest) -> Result<Self> {
        let binary = find_chromium().ok_or_else(|| {
            anyhow!(
                "AuthGem needs Chrome/Chromium/Edge installed. Install one or set GLOSSARION_BROWSER / CHROME_PATH."
            )
        })?;
        let profile = authgem_profile_dir(manifest);
        std::fs::create_dir_all(&profile)?;
        let port = free_port()?;

        let mut args = vec![
            format!("--remote-debugging-port={port}"),
            format!("--user-data-dir={}", profile.display()),
            "--remote-allow-origins=*".into(),
            "--no-first-run".into(),
            "--no-default-browser-check".into(),
            "--disable-extensions".into(),
            "--disable-dev-shm-usage".into(),
            "--disable-blink-features=AutomationControlled".into(),
            "--lang=en-US".into(),
            "--window-size=1280,900".into(),
            "--headless=new".into(),
            "about:blank".into(),
        ];
        if cfg!(target_os = "linux") {
            args.insert(0, "--no-sandbox".into());
        }

        let process = BrowserProcess::spawn(&binary, &args, &[])?;
        wait_for_cdp(port, Duration::from_secs(25)).await?;
        let ws_url = create_page_target(port, "about:blank").await?;
        let mut client = CdpClient::connect(&ws_url).await?;
        let _ = client.call("Page.enable", json!({})).await;
        let _ = client.call("Runtime.enable", json!({})).await;

        // Strip HeadlessChrome from UA before navigating to gemini.google.com
        if let Ok(ver) = client.call("Browser.getVersion", json!({})).await {
            if let Some(ua) = ver.get("userAgent").and_then(|v| v.as_str()) {
                if ua.contains("HeadlessChrome") {
                    let clean_ua = ua.replace("HeadlessChrome", "Chrome");
                    let _ = client
                        .call(
                            "Emulation.setUserAgentOverride",
                            json!({ "userAgent": clean_ua }),
                        )
                        .await;
                }
            }
        }

        let _ = client
            .call("Page.navigate", json!({ "url": GEMINI_WEB_APP_URL }))
            .await?;

        let deadline = Instant::now() + GEMINI_WEB_LOAD_TIMEOUT;
        let mut info = Value::Null;
        while Instant::now() < deadline {
            if let Ok(val) = client.evaluate(JS_TOKENS, 5_000).await {
                if let Some(s) = val.as_str() {
                    if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                        // Issue #319 fix: ONLY a token on gemini.google.com counts (accounts.google.com carries its own WIZ token!)
                        let done = {
                            let host = parsed.get("host").and_then(|v| v.as_str()).unwrap_or("");
                            let at = parsed.get("at").and_then(|v| v.as_str()).unwrap_or("");
                            let ready = parsed.get("ready").and_then(|v| v.as_str()).unwrap_or("");
                            let bl = parsed.get("bl").and_then(|v| v.as_str()).unwrap_or("");
                            let on_app = host == GEMINI_WEB_HOST;
                            (on_app && !at.is_empty())
                                || (ready == "complete" && !host.is_empty() && !on_app)
                                || (ready == "complete" && !bl.is_empty())
                        };
                        info = parsed;
                        if done {
                            break;
                        }
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        let host = info.get("host").and_then(|v| v.as_str()).unwrap_or("");
        let at = info.get("at").and_then(|v| v.as_str()).unwrap_or("");
        if host != GEMINI_WEB_HOST || at.is_empty() {
            mark_authgem_session(manifest, false, None);
            bail!("{SESSION_ENDED}");
        }
        let bl = info
            .get("bl")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let sid = info
            .get("sid")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let seed = (Utc::now().timestamp_subsec_nanos() as u64 % 90_000) + 10_000;

        Ok(Self {
            _process: process,
            client,
            at: at.to_string(),
            bl,
            sid,
            reqid: seed,
        })
    }

    fn next_query(&mut self, extra: &[(&str, &str)]) -> String {
        self.reqid += 100_000;
        let reqid_s = self.reqid.to_string();
        let mut ser = url::form_urlencoded::Serializer::new(String::new());
        ser.append_pair("bl", &self.bl)
            .append_pair("f.sid", &self.sid)
            .append_pair("hl", "en")
            .append_pair("_reqid", &reqid_s)
            .append_pair("rt", "c");
        for (k, v) in extra {
            ser.append_pair(k, v);
        }
        ser.finish()
    }

    async fn post_stream(
        &mut self,
        url: &str,
        body: &str,
        headers: Value,
        timeout: Duration,
        mut on_chunk: impl FnMut(&str),
    ) -> Result<String> {
        let spec = json!({
            "url": url,
            "body": body,
            "headers": headers,
        });
        let start_js = JS_START_TMPL.replace("__SPEC__", &spec.to_string());
        let job_id_val = self.client.evaluate(&start_js, 15_000).await?;
        let job_id = job_id_val
            .as_str()
            .ok_or_else(|| anyhow!("AuthGem: failed to start in-page fetch job"))?
            .to_string();
        let job_id_json = serde_json::to_string(&job_id)?;
        let take_js = JS_TAKE_TMPL.replace("__ID__", &job_id_json);
        let abort_js = JS_ABORT_TMPL.replace("__ID__", &job_id_json);

        let deadline = Instant::now() + timeout.max(Duration::from_secs(30));
        let mut full = String::new();
        let status: i64;

        loop {
            let state_raw = match self.client.evaluate(&take_js, 15_000).await {
                Ok(v) => v,
                Err(e) => {
                    let _ = self.client.evaluate(&abort_js, 3_000).await;
                    return Err(e);
                }
            };
            let state: Value = state_raw
                .as_str()
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or(Value::Null);
            if state.get("gone").and_then(|v| v.as_bool()) == Some(true) || !state.is_object() {
                bail!("The Gemini app page lost the request");
            }
            if let Some(chunk) = state.get("c").and_then(|v| v.as_str()) {
                if !chunk.is_empty() {
                    full.push_str(chunk);
                    on_chunk(chunk);
                }
            }
            let cur_status = state.get("status").and_then(|v| v.as_i64()).unwrap_or(0);
            if state.get("done").and_then(|v| v.as_bool()) == Some(true) {
                let err = state.get("error").and_then(|v| v.as_str()).unwrap_or("");
                if !err.is_empty() && cur_status == 0 {
                    bail!("The Gemini app request failed: {err}");
                }
                status = cur_status;
                break;
            }
            if Instant::now() > deadline {
                let _ = self.client.evaluate(&abort_js, 3_000).await;
                bail!(
                    "Gemini app timeout: no complete answer after {}s",
                    timeout.as_secs()
                );
            }
            tokio::time::sleep(Duration::from_millis(GEMINI_WEB_POLL_MS)).await;
        }

        if status == 401 || status == 403 {
            bail!("{SESSION_ENDED}");
        }
        if status == 429 {
            bail!("429 Gemini app rate limit: too many requests");
        }
        if status >= 400 {
            let preview: String = full.trim().chars().take(200).collect();
            bail!("{status} Gemini app error: {preview}");
        }
        Ok(full)
    }

    async fn rpc(&mut self, rpcid: &str, payload: &Value, timeout: Duration) -> Result<Option<Value>> {
        let freq = json!([[[rpcid, payload.to_string(), Value::Null, "generic"]]]).to_string();
        let body = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("at", &self.at)
            .append_pair("f.req", &freq)
            .finish();
        let q = self.next_query(&[("rpcids", rpcid), ("source-path", "/app")]);
        let url = format!("{GEMINI_WEB_ORIGIN}{GEMINI_WEB_BATCH_PATH}?{q}");
        let headers = json!({
            "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
            "X-Same-Domain": "1",
        });
        let text = self
            .post_stream(&url, &body, headers, timeout, |_| {})
            .await?;
        for frame in web_frames(&text) {
            for item in frame {
                if let Some(arr) = item.as_array() {
                    if arr.len() > 2
                        && arr[0].as_str() == Some("wrb.fr")
                        && arr[1].as_str() == Some(rpcid)
                    {
                        if let Some(inner_s) = arr[2].as_str().filter(|s| !s.is_empty()) {
                            return Ok(serde_json::from_str::<Value>(inner_s).ok());
                        }
                        return Ok(None);
                    }
                }
            }
        }
        Ok(None)
    }

    async fn load_models(&mut self) -> BTreeMap<String, (String, String)> {
        if let Ok(guard) = web_models_cache().lock() {
            if !guard.models.is_empty()
                && guard
                    .fetched_at
                    .map(|t| t.elapsed() < GEMINI_WEB_MODELS_TTL)
                    .unwrap_or(false)
            {
                return guard.models.clone();
            }
        }
        if let Ok(Some(payload)) = self
            .rpc(RPC_LIST_MODELS, &json!([]), Duration::from_secs(30))
            .await
        {
            let models = cache_web_models(&payload);
            if !models.is_empty() {
                return models;
            }
        }
        known_web_models()
    }

    async fn delete_chat(&mut self, chat_id: &str) {
        if chat_id.is_empty() {
            return;
        }
        let _ = self
            .rpc(RPC_DELETE_CHAT, &json!([chat_id]), Duration::from_secs(20))
            .await;
    }
}

/// Interactive Google Login for AuthGem (`authgem/`), including Issue #319's `_finish_gemini_app_sign_in`:
/// opens a visible Chrome window on the dedicated profile, waits for Google sign-in cookies, then
/// opens `gemini.google.com/app?hl=en` in the same window so the user can pick an account and
/// Gemini's own WIZ session token (`SNlM0e`) is confirmed before saving the session.
pub async fn authgem_login(manifest: &ProviderManifest) -> Result<String> {
    let binary = find_chromium().ok_or_else(|| {
        anyhow!(
            "AuthGem login needs Chrome/Chromium/Edge installed. Install one or set GLOSSARION_BROWSER / CHROME_PATH."
        )
    })?;
    let _guard = authgem_browser_lock().lock().await;
    let profile = authgem_profile_dir(manifest);
    std::fs::create_dir_all(&profile)?;
    let port = free_port()?;

    let mut args = vec![
        format!("--remote-debugging-port={port}"),
        format!("--user-data-dir={}", profile.display()),
        "--remote-allow-origins=*".into(),
        "--no-first-run".into(),
        "--no-default-browser-check".into(),
        "--disable-blink-features=AutomationControlled".into(),
        "--lang=en-US".into(),
        "--window-size=1100,820".into(),
        "about:blank".into(),
    ];
    if cfg!(target_os = "linux") {
        args.insert(0, "--no-sandbox".into());
    }

    let _process = BrowserProcess::spawn(&binary, &args, &[])?;
    wait_for_cdp(port, Duration::from_secs(25)).await?;
    let ws_url = create_page_target(port, "about:blank").await?;
    let mut client = CdpClient::connect(&ws_url).await?;
    let _ = client.call("Network.enable", json!({})).await;
    let _ = client.call("Page.enable", json!({})).await;
    let _ = client.call("Runtime.enable", json!({})).await;

    // Clear stale cookies so an expired Google session doesn't trick the cookie check
    let _ = client.call("Network.clearBrowserCookies", json!({})).await;
    let _ = client
        .call("Page.navigate", json!({ "url": GOOGLE_SIGN_IN_URL }))
        .await?;

    let deadline = Instant::now() + Duration::from_secs(300);
    // 1. Wait until Google session cookies appear
    loop {
        if Instant::now() >= deadline {
            bail!("Google sign-in timed out. Click Sign in again.");
        }
        let cookies = client
            .call(
                "Network.getCookies",
                json!({ "urls": ["https://www.google.com/", "https://gemini.google.com/"] }),
            )
            .await
            .map_err(|_| anyhow!("The Google sign-in window was closed before sign-in finished."))?;
        let signed_in = cookies
            .get("cookies")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter().any(|c| {
                    let name = c.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let val = c.get("value").and_then(|v| v.as_str()).unwrap_or("");
                    GOOGLE_SESSION_COOKIES.contains(&name) && !val.is_empty()
                })
            })
            .unwrap_or(false);
        if signed_in {
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    // 2. Issue #319 fix: wait for accounts.google.com redirects to settle, then navigate the same
    // visible window to gemini.google.com/app?hl=en until Gemini's own WIZ SNlM0e token appears.
    let settle_deadline = deadline.min(Instant::now() + Duration::from_secs(30));
    while Instant::now() < settle_deadline {
        if let Ok(val) = client.evaluate(JS_TOKENS, 3_000).await {
            if let Some(parsed) = val.as_str().and_then(|s| serde_json::from_str::<Value>(s).ok()) {
                let host = parsed.get("host").and_then(|v| v.as_str()).unwrap_or("");
                let ready = parsed.get("ready").and_then(|v| v.as_str()).unwrap_or("");
                if ready == "complete" && !host.is_empty() && host != "accounts.google.com" {
                    break;
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    let _ = client
        .call("Page.navigate", json!({ "url": GEMINI_WEB_APP_URL }))
        .await;

    let mut loaded_without_token: Option<Instant> = None;
    let mut last_answer = Instant::now();
    let mut confirmed_app_token = false;
    while Instant::now() < deadline {
        match client.evaluate(JS_TOKENS, 3_000).await {
            Ok(val) => {
                if let Some(parsed) =
                    val.as_str().and_then(|s| serde_json::from_str::<Value>(s).ok())
                {
                    last_answer = Instant::now();
                    let host = parsed.get("host").and_then(|v| v.as_str()).unwrap_or("");
                    let ready = parsed.get("ready").and_then(|v| v.as_str()).unwrap_or("");
                    let at = parsed.get("at").and_then(|v| v.as_str()).unwrap_or("");
                    let bl = parsed.get("bl").and_then(|v| v.as_str()).unwrap_or("");
                    if host == GEMINI_WEB_HOST && ready == "complete" {
                        if !at.is_empty() {
                            confirmed_app_token = true;
                            break;
                        }
                        if !bl.is_empty() {
                            let since = loaded_without_token.get_or_insert_with(Instant::now);
                            if since.elapsed() >= Duration::from_secs(GEMINI_APP_SETTLE_SECS) {
                                break;
                            }
                        }
                    } else {
                        loaded_without_token = None;
                    }
                }
            }
            Err(_) => {
                if last_answer.elapsed() >= Duration::from_secs(GEMINI_APP_SETTLE_SECS) {
                    break;
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    if !confirmed_app_token {
        bail!(
            "Gemini app did not finish signing in (missing gemini.google.com session token). Please sign in again and complete any Google account chooser."
        );
    }

    mark_authgem_session(manifest, true, Some("Google Gemini Web".into()));
    reset_web_session_cache();
    // Let Chrome flush session cookies to disk before closing
    tokio::time::sleep(Duration::from_millis(1500)).await;
    Ok("Signed in to Google Gemini Web".into())
}

pub async fn authgem_logout(manifest: &ProviderManifest) -> Result<()> {
    mark_authgem_session(manifest, false, None);
    reset_web_session_cache();
    let profile = authgem_profile_dir(manifest);
    if profile.exists() {
        let _guard = authgem_browser_lock().lock().await;
        let _ = std::fs::remove_dir_all(&profile);
    }
    Ok(())
}

fn messages_to_prompt(req: &CompletionRequest) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !req.system_prompt.trim().is_empty() {
        parts.push(req.system_prompt.trim().to_string());
    }
    let non_sys: Vec<&ChatMessage> = req
        .messages
        .iter()
        .filter(|m| !m.content.trim().is_empty())
        .collect();
    if non_sys.len() == 1 && parts.is_empty() {
        return non_sys[0].content.trim().to_string();
    }
    for m in non_sys {
        let role = m.role.trim();
        let body = m.content.trim();
        if role.eq_ignore_ascii_case("system") {
            parts.push(body.to_string());
        } else if parts.is_empty() && req.messages.len() == 1 {
            parts.push(body.to_string());
        } else {
            parts.push(format!("[{role}]\n{body}"));
        }
    }
    parts.join("\n\n")
}

pub struct AuthGemAdapter {
    pub manifest: ProviderManifest,
}

impl AuthGemAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        if !authgem_has_session(&self.manifest) {
            bail!("{SIGN_IN_NEEDED}");
        }
        let prompt = messages_to_prompt(&req);
        if prompt.trim().is_empty() {
            bail!("AuthGem: empty prompt");
        }
        let (thinking_name, thinking_code) = resolve_web_thinking_level(&req);
        let timeout = Duration::from_secs(req.read_timeout_secs.unwrap_or(300).clamp(30, 900));

        let _guard = authgem_browser_lock().lock().await;
        if let Some(cb) = on_delta.as_ref() {
            cb(StreamDelta::Status(
                "🌐 AuthGem: opening signed-in gemini.google.com session…".into(),
            ));
        }
        let mut page = GeminiWebPage::open(&self.manifest).await?;
        let models = page.load_models().await;
        let (slug, model_id, label) = resolve_web_model(&models, &req.model)?;

        if let Some(cb) = on_delta.as_ref() {
            let cap_level = format!(
                "{}{}",
                thinking_name[..1].to_ascii_uppercase(),
                &thinking_name[1..]
            );
            cb(StreamDelta::Status(format!(
                "🧠 AuthGem: {label} · thinking level {cap_level}"
            )));
        }

        // Build StreamGenerate payload (slot 80 = thinking level code, matching Legacy v9.15.29)
        let mut inner: Vec<Value> = vec![
            json!([prompt, 0, Value::Null, Value::Null, Value::Null, Value::Null, 0]),
            json!(["en"]),
            json!(["", "", "", Value::Null, Value::Null, Value::Null, Value::Null, Value::Null, Value::Null, ""]),
        ];
        while inner.len() <= GEMINI_WEB_THINKING_SLOT {
            inner.push(Value::Null);
        }
        inner[GEMINI_WEB_THINKING_SLOT] = json!(thinking_code);

        let model_hdr =
            json!([1, Value::Null, Value::Null, Value::Null, model_id, Value::Null, Value::Null, 0, [4]])
                .to_string();
        let headers = json!({
            "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
            "X-Same-Domain": "1",
            GEMINI_WEB_MODEL_HEADER: model_hdr,
        });
        let freq = json!([Value::Null, Value::Array(inner).to_string()]).to_string();
        let body = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("at", &page.at)
            .append_pair("f.req", &freq)
            .finish();
        let q = page.next_query(&[]);
        let url = format!("{GEMINI_WEB_ORIGIN}{GEMINI_WEB_STREAM_PATH}?{q}");

        let expect = if slug == DEFAULT_WEB_MODEL {
            String::new()
        } else {
            label.clone()
        };
        let mut answer = WebAnswer::new(expect, on_delta.clone());
        let post_res = page
            .post_stream(&url, &body, headers, timeout, |chunk| {
                answer.feed(chunk);
            })
            .await;
        answer.finish();
        let chat_id = answer.chat_id.clone();
        page.delete_chat(&chat_id).await;
        post_res?;

        // The Gemini app may answer with another model than the one asked for: report the one that
        // answered as `authgem/<name>`, so the chapter / glossary rows record it.
        let served = served_web_model(&models, &answer.served_id, &answer.served);
        let mut resp = answer.finalize(&label)?;
        if !served.is_empty() && served != format!("authgem/{slug}") {
            resp.model = served;
        }
        Ok(resp)
    }
}

#[async_trait]
impl ModelProvider for AuthGemAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_inner(req, None).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        self.complete_inner(req, on_delta).await
    }

    async fn list_models(
        &self,
        _api_key: &str,
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        if !authgem_has_session(&self.manifest) {
            bail!("{SIGN_IN_NEEDED}");
        }
        let _guard = authgem_browser_lock().lock().await;
        let mut page = GeminiWebPage::open(&self.manifest).await?;
        let payload = page
            .rpc(RPC_LIST_MODELS, &json!([]), Duration::from_secs(30))
            .await?
            .ok_or_else(|| anyhow!("The Gemini app sent no model list."))?;
        let models = cache_web_models(&payload);
        if models.is_empty() {
            bail!("The Gemini app sent no model list.");
        }
        Ok(models
            .into_keys()
            .map(|slug| ModelEntry {
                id: format!("authgem/{slug}"),
                provider: self.manifest.id.clone(),
                polled: true,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picker_poll_includes_4_neon_and_leaves_locked_4_carbon_out() {
        // Real picker shape: Auto, 4 Hydrogen, and 4 Neon (with mode string "Neon4p0" in slot 8).
        // Locked 4 Carbon is absent from the picker payload.
        let payload = json!([
            [
                ["8c46e95b1a07cecc", "auto", "Auto", null, null, null, null, null, "", "Auto"],
                ["56fdd199312815e2", "h4", "4 Hydrogen", null, null, null, null, null, "", "4 Hydrogen"],
                ["e6fa609c3fa255c0", "n4", "4 Neon", null, null, null, null, null, "Neon4p0", "4 Neon"]
            ]
        ]);
        let parsed = parse_web_models(&payload);
        assert!(parsed.contains_key("auto"));
        assert!(parsed.contains_key("gemini-4-hydrogen"));
        assert!(
            parsed.contains_key("gemini-4-neon"),
            "4 Neon mode must be included by model poll"
        );
        assert_eq!(parsed["gemini-4-neon"].0, "e6fa609c3fa255c0");
        assert!(
            !parsed.contains_key("gemini-4-carbon"),
            "locked 4 Carbon not in picker must stay absent"
        );
    }

    #[test]
    fn slot_31_canned_error_and_partial_answers_become_errors() {
        // 1. Canned error reply flagged at slot 31
        let mut inner = vec![Value::Null; 32];
        inner[1] = json!(["c_12345"]);
        inner[4] = json!([[
            "rc_1",
            ["I seem to be encountering an error. Can I try something else for you?"]
        ]]);
        inner[31] = Value::Bool(true);
        let frame = json!([["wrb.fr", null, Value::Array(inner).to_string()]]).to_string();

        let mut ans = WebAnswer::new("4 Neon".into(), None);
        ans.feed(&format!(")]}}'\n{frame}\n"));
        ans.finish();
        assert!(ans.failed);
        let err = ans.finalize("4 Neon").unwrap_err().to_string();
        assert!(err.contains("error reply instead of a translation"));
        assert!(err.contains("I seem to be encountering an error"));

        // 2. Partial translation (> 300 chars) cut off with slot 31 = true
        let mut inner2 = vec![Value::Null; 32];
        let partial = "Translated paragraph text. ".repeat(20);
        inner2[4] = json!([["rc_1", [partial]]]);
        inner2[31] = Value::Bool(true);
        let frame2 = json!([["wrb.fr", null, Value::Array(inner2).to_string()]]).to_string();

        let mut ans2 = WebAnswer::new("4 Neon".into(), None);
        ans2.feed(&format!("{frame2}\n"));
        ans2.finish();
        let err2 = ans2.finalize("4 Neon").unwrap_err().to_string();
        assert!(err2.contains("part way with an error"));
        assert!(err2.contains("not kept"));
    }

    #[test]
    fn streams_successful_4_neon_answer_and_cleans_citations_and_placeholders() {
        let mut inner = vec![Value::Null; 32];
        inner[1] = json!(["c_999"]);
        inner[4] = json!([[
            "rc_1",
            ["<p>Hello world [cite: 1]</p>\n\nhttp://googleusercontent.com/lmdx_content/abc123\n"],
            null, null, null, null, null, null, null, null,
            null, null, null, null, null, null, null, null, null, null,
            null, null, null, null, null, null, null, null, null, null,
            null, null, null, null, null, null, null,
            [["Thinking step one"]]
        ]]);
        let inner_str = format!(
            "{} \"e6fa609c3fa255c0\",null,null,\"4 Neon\",true",
            Value::Array(inner.clone())
        );
        // Valid JSON frame carrying served model tag inside a nested slot
        inner[20] = json!(["e6fa609c3fa255c0", null, null, "4 Neon", true]);
        let _ = inner_str;
        let frame = json!([["wrb.fr", null, Value::Array(inner).to_string()]]).to_string();

        let mut ans = WebAnswer::new("4 Neon".into(), None);
        ans.feed(&format!("{frame}\n"));
        ans.finish();
        assert!(!ans.failed);
        assert_eq!(ans.chat_id, "c_999");
        assert_eq!(ans.served, "4 Neon");
        let resp = ans.finalize("4 Neon").unwrap();
        assert_eq!(resp.model, "4 Neon");
        assert_eq!(resp.text.trim(), "<p>Hello world </p>");
        assert_eq!(resp.thinking_text, "Thinking step one");
    }

    #[test]
    fn served_model_becomes_an_authgem_model_name() {
        let models = known_web_models();
        // a known id: the picker's name, whatever the label says
        assert_eq!(
            served_web_model(&models, "e6fa609c3fa255c0", "4 Neon"),
            "authgem/gemini-4-neon"
        );
        assert_eq!(
            served_web_model(&BTreeMap::new(), "56fdd199312815e2", "Hydrogen"),
            "authgem/gemini-4-hydrogen"
        );
        // an id outside the picker (the model the app swaps in): its label as a name
        assert_eq!(
            served_web_model(&models, "0123456789abcdef", "3.5 Flash-Lite"),
            "authgem/gemini-3.5-flash-lite"
        );
        assert_eq!(served_web_model(&models, "", ""), "");

        let mut inner = vec![Value::Null; 32];
        inner[4] = json!([["rc_1", ["<p>Hi</p>"]]]);
        inner[20] = json!(["0123456789abcdef", null, null, "3.5 Flash-Lite", true]);
        let frame = json!([["wrb.fr", null, Value::Array(inner).to_string()]]).to_string();
        let mut ans = WebAnswer::new("4 Neon".into(), None);
        ans.feed(&format!("{frame}\n"));
        ans.finish();
        assert_eq!(ans.served_id, "0123456789abcdef");
        assert_eq!(ans.served, "3.5 Flash-Lite");
    }

    #[test]
    fn maps_thinking_levels_to_gemini_app_codes() {
        let mut req = CompletionRequest::default();
        assert_eq!(resolve_web_thinking_level(&req), ("high", 2));
        req.reasoning_effort = Some("medium".into());
        assert_eq!(resolve_web_thinking_level(&req), ("medium", 4));
        req.reasoning_effort = Some("minimal".into());
        assert_eq!(resolve_web_thinking_level(&req), ("low", 1));
        req.reasoning_effort = Some("high".into());
        req.thinking_budget = Some(0);
        assert_eq!(resolve_web_thinking_level(&req), ("low", 1));
    }
}
