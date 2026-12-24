//! AuthGem (`authgem/`): the Gemini app (gemini.google.com) of the Google account signed in with
//! Google Login. A port of Glossarion's `authgem_auth.py` (`send_chat_completion_web` and everything
//! it calls) and the authgem/ parts of `unified_api_client.py` (`_send_authgem`,
//! `_authgem_retry_loop`).
//!
//! The requests run inside a signed-in gemini.google.com page of the Google Login's own Chrome/Edge
//! profile (`fetch()` in the page over CDP), never with cookies copied out of it: Google binds the
//! session to the browser. Each request's chat is deleted afterwards, so translations do not fill
//! the account's Gemini history.
//!
//! - Models: the app's model picker (`otAQ7b`), cached for 10 minutes, the known list when it cannot
//!   be read. A locked row (4 Carbon on a plan without it) is not in the picker at all. Numbered
//!   prefixes (`authgem2/...`) use the same sign-in.
//! - Thinking level: slot 80 of the request (Low = 1, Medium = 4, High = 2).
//! - Answers: slot 31 marks a failed answer (the canned error reply, or one stopped part way); error
//!   code 1037 means the model's usage limit is used up (a 429). Card answers, cite markers and the
//!   app's placeholder links are handled as the app shows them.
//! - When the app answers with another model than the one asked for, the log says so on the first
//!   frame and the response reports the model that answered as `authgem/<name>`.
//! - Pictures: prompt images are uploaded the way the app uploads them. A request that asks for a picture
//!   (the image output mode, an image model name) returns the one the app drew as a data URL; the app
//!   decides from the prompt whether it draws, and picks its image model, size and shape.
//! - Errors carry the Python route's kinds ([`WebErrorKind`]): only `api_error` is retried.

use crate::adapter::{
    CompletionRequest, CompletionResponse, ImageAttachment, ModelEntry, ModelProvider, StreamCallback,
    StreamDelta,
};
use crate::auth::browser::{
    create_page_target, find_chromium, free_port, wait_for_cdp, BrowserProcess, CdpClient,
};
use crate::auth::token_store::{self, TokenFile};
use crate::manifest::ProviderManifest;
use crate::media_output;
use anyhow::Result;
use async_trait::async_trait;
use chrono::Utc;
use regex::Regex;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const GEMINI_WEB_HOST: &str = "gemini.google.com";
pub const GEMINI_WEB_ORIGIN: &str = "https://gemini.google.com";
pub const GEMINI_WEB_APP_URL: &str = "https://gemini.google.com/app?hl=en";
const GEMINI_WEB_STREAM_PATH: &str =
    "/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate";
const GEMINI_WEB_BATCH_PATH: &str = "/_/BardChatUi/data/batchexecute";
const GEMINI_WEB_UPLOAD_URL: &str = "https://content-push.googleapis.com/upload";
/// How long a drawn picture may take to load, tries, and characters read from the page at a time.
const PICTURE_TIMEOUT: Duration = Duration::from_secs(60);
const PICTURE_TRIES: usize = 3;
const PICTURE_CHUNK: usize = 1_000_000;
const GEMINI_WEB_MODEL_HEADER: &str = "x-goog-ext-525001261-jspb";
/// batchexecute RPC ids the Gemini app uses: its model picker, and "delete this chat".
const RPC_LIST_MODELS: &str = "otAQ7b";
const RPC_DELETE_CHAT: &str = "GzXR5e";
pub const DEFAULT_WEB_MODEL: &str = "auto";
/// The model picker list is read again after this long.
const GEMINI_WEB_MODELS_TTL: Duration = Duration::from_secs(600);
/// Milliseconds between two reads of a request running in the page.
const GEMINI_WEB_POLL_MS: u64 = 250;
/// How long the page may take to load the Gemini app and its tokens.
const GEMINI_WEB_LOAD_TIMEOUT: Duration = Duration::from_secs(45);
/// How long a loaded Gemini app page may stay without a session token before the login gives up on it.
const GEMINI_APP_SETTLE: Duration = Duration::from_secs(20);
/// How long a request waits for the Google Login profile held by another process
/// (Chrome allows one browser per profile).
const GOOGLE_PROFILE_HANDOFF_WAIT: Duration = Duration::from_secs(120);
/// The same for the sign-in window, which can be cancelled.
const GOOGLE_LOGIN_HANDOFF_WAIT: Duration = Duration::from_secs(300);
/// The sign-in window's time limit.
const GOOGLE_LOGIN_TIMEOUT: Duration = Duration::from_secs(300);

/// The Gemini app's thinking levels sit at this position of the request (protobuf field 81).
const GEMINI_WEB_THINKING_SLOT: usize = 80;
/// The answer frame slot the app sets (true) on an answer that failed; never set on a finished answer.
const ANSWER_FAILED_SLOT: usize = 31;
/// Failed answers up to this long are the canned error reply, quoted in the error.
const CANNED_REPLY_MAX: usize = 300;
/// Gemini app error codes inside an answer frame that mean "this model's usage limit is used up".
const GEMINI_WEB_LIMIT_CODES: &[i64] = &[1037];
/// The answer is logged line by line, with a break after these tags.
const BREAK_AFTER: [&str; 7] = ["</h1>", "</h2>", "</h3>", "</h4>", "</h5>", "</h6>", "</p>"];

const GOOGLE_SIGN_IN_URL: &str =
    "https://accounts.google.com/ServiceLogin?hl=en&continue=https%3A%2F%2Fgemini.google.com%2Fapp%3Fhl%3Den";
/// Cookies a signed-in google.com session has.
const GOOGLE_SESSION_COOKIES: &[&str] = &["SID", "__Secure-1PSID", "__Secure-3PSID"];

pub const SIGN_IN_NEEDED: &str =
    "AuthGem needs a Google sign-in. Sign in under Settings → Providers → AuthGem (Gemini Web).";
pub const SESSION_ENDED: &str =
    "The saved Google session ended. Sign in again under Settings → Providers → AuthGem (Gemini Web).";
pub const BROWSER_IN_USE: &str =
    "authgem/ could not open its Google Login browser: another Glossarion window or process kept using \
     it for minutes. Chrome lets one browser use the profile at a time; let the other Glossarion finish \
     (or close its Google Login window) and try again.";
const NEEDS_BROWSER: &str =
    "AuthGem needs Chrome/Chromium/Edge installed. Install one or set GLOSSARION_BROWSER / CHROME_PATH.";
pub const LOGIN_SAVED: &str = "Google session saved. authgem/ uses this account's Gemini app.";
pub const LOGIN_APP_NOT_SIGNED_IN: &str =
    "Google session saved, but the Gemini app did not open signed in. If authgem/ says the session \
     ended, select Google Login again and open gemini.google.com in that window.";

// ---------------------------------------------------------------------------
// Errors (Python's GeminiWebError kinds)
// ---------------------------------------------------------------------------

/// What kind of failure an authgem/ error is. Only [`WebErrorKind::Api`] is worth a retry: no Google
/// sign-in, a model the plan lacks, a prompt the route cannot send, or the browser held by another
/// process stay the same on the next attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebErrorKind {
    Auth,
    Config,
    ModelUnavailable,
    Browser,
    Api,
}

impl WebErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            WebErrorKind::Auth => "auth_error",
            WebErrorKind::Config => "config_error",
            WebErrorKind::ModelUnavailable => "model_unavailable",
            WebErrorKind::Browser => "browser_error",
            WebErrorKind::Api => "api_error",
        }
    }

    pub fn retryable(self) -> bool {
        self == WebErrorKind::Api
    }
}

/// An authgem/ request failed.
#[derive(Debug, Clone)]
pub struct GeminiWebError {
    pub kind: WebErrorKind,
    pub message: String,
}

impl std::fmt::Display for GeminiWebError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GeminiWebError {}

fn web_error(kind: WebErrorKind, message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(GeminiWebError {
        kind,
        message: message.into(),
    })
}

fn api_error(message: impl Into<String>) -> anyhow::Error {
    web_error(WebErrorKind::Api, message)
}

/// The kind of an authgem/ error, `None` for any other error.
pub fn web_error_kind(err: &anyhow::Error) -> Option<WebErrorKind> {
    err.downcast_ref::<GeminiWebError>().map(|e| e.kind)
}

/// Whether a retry can help an authgem/ error (`None`: not an authgem/ error).
pub fn authgem_error_retryable(err: &anyhow::Error) -> Option<bool> {
    web_error_kind(err).map(WebErrorKind::retryable)
}

/// Every other failure during a request (a dropped DevTools connection, a script error, a slow app
/// load) is an `api_error`: the next attempt opens a new page.
fn as_web_error(err: anyhow::Error) -> anyhow::Error {
    if err.downcast_ref::<GeminiWebError>().is_some() {
        err
    } else {
        api_error(format!("{err:#}"))
    }
}

// ---------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------

/// One model of the Gemini app's picker: its authgem/ name, model id and label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebModel {
    pub name: String,
    pub id: String,
    pub label: String,
}

impl WebModel {
    fn new(name: &str, id: &str, label: &str) -> Self {
        Self {
            name: name.into(),
            id: id.into(),
            label: label.into(),
        }
    }
}

/// The picker's models as seen on 2026-11-23. The live picker list replaces it whenever the
/// Gemini app answers.
pub fn known_web_models() -> Vec<WebModel> {
    vec![
        WebModel::new("auto", "8c46e95b1a07cecc", "Auto"),
        WebModel::new("gemini-4-hydrogen", "56fdd199312815e2", "4 Hydrogen"),
        WebModel::new("gemini-4-neon", "e6fa609c3fa255c0", "4 Neon"),
        WebModel::new("gemini-4-carbon", "95a4c0abcba24364", "4 Carbon"),
    ]
}

struct WebModelsCache {
    models: Vec<WebModel>,
    fetched_at: Option<Instant>,
}

fn web_models_cache() -> &'static Mutex<WebModelsCache> {
    static CACHE: OnceLock<Mutex<WebModelsCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(WebModelsCache {
            models: Vec::new(),
            fetched_at: None,
        })
    })
}

/// Serialize Chromium access to the AuthGem profile (Chrome allows one process per profile).
fn authgem_browser_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

/// Forget what was learned from the old session (after a Google login or logout).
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
        .ok_or_else(|| web_error(WebErrorKind::Config, "AuthGem manifest missing [auth] config"))?;
    token_store::token_path(manifest, auth)
}

/// Whether a Google sign-in for authgem/ was saved (a hint: every request checks the page itself).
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

/// Source markers the Gemini app writes into answers about attached files (`[cite: 1]`).
fn cite_marker_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[cite(?:_start|_end)?(?::\s*[\d,\s]*)?\]").unwrap())
}

/// Placeholder links the Gemini app writes where it renders an attachment
/// (`http://googleusercontent.com/lmdx_content/<id>`, `image_collection/...`, `card_content/0`).
/// Only the bare host: real image links use subdomains (lh3.googleusercontent.com).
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

/// The authgem/ name of a picker label: `4 Neon` -> `gemini-4-neon`, `Auto` -> `auto`.
pub fn web_model_name(label: &str) -> String {
    let lowered = label.trim().to_lowercase();
    let slug = non_slug_re()
        .replace_all(&lowered, "-")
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

/// The model of a request without its route prefix: `authgem/`, `authgem2/`... (numbered prefixes
/// are further names for the same Google sign-in). Empty means `auto`.
pub fn request_model_name(model: &str) -> String {
    let trimmed = model.trim();
    if let Some((head, rest)) = trimmed.split_once('/') {
        let head = head.to_ascii_lowercase();
        if let Some(digits) = head.strip_prefix("authgem") {
            if digits.len() <= 4 && digits.bytes().all(|b| b.is_ascii_digit()) {
                return rest.trim().to_string();
            }
        }
    }
    trimmed.to_string()
}

/// The answer without the app's attachment placeholders: a placeholder line goes with the blank
/// lines before it, an inline one on its own.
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

/// The answer text without cite markers and placeholder links.
pub fn clean_answer_text(raw: &str) -> String {
    let no_cite = cite_marker_re().replace_all(raw, "");
    strip_placeholder_links(&no_cite)
}

/// A JSON value as Python's `str(value or "")` would write it.
fn value_text(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

/// Every model row of the model picker RPC (`otAQ7b`), in the picker's order: entries
/// `[id, ..., label]`. Modes such as `4 Neon` are rows of their own; a locked model is absent.
pub fn parse_web_models(payload: &Value) -> Vec<WebModel> {
    fn label_of(entry: &[Value]) -> String {
        match entry.last() {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            _ => value_text(entry.get(2)),
        }
    }
    fn walk(value: &Value, found: &mut Vec<WebModel>) {
        let Some(arr) = value.as_array() else {
            return;
        };
        let entries: Vec<&Vec<Value>> = arr
            .iter()
            .filter_map(Value::as_array)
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
                let label = label_of(entry);
                let name = web_model_name(&label);
                if !name.is_empty() && !found.iter().any(|m| m.name == name) {
                    found.push(WebModel {
                        name,
                        id: entry[0].as_str().unwrap_or("").to_string(),
                        label: label.trim().to_string(),
                    });
                }
            }
            return;
        }
        for item in arr {
            walk(item, found);
        }
    }
    let mut found = Vec::new();
    walk(payload, &mut found);
    found
}

fn cache_web_models(payload: &Value) -> Vec<WebModel> {
    let models = parse_web_models(payload);
    if !models.is_empty() {
        if let Ok(mut guard) = web_models_cache().lock() {
            guard.models = models.clone();
            guard.fetched_at = Some(Instant::now());
        }
    }
    models
}

/// The model for an authgem/ model name (empty = `auto`): the picker's, else the known list's.
pub fn resolve_web_model(models: &[WebModel], requested: &str) -> Result<WebModel> {
    let mut name = web_model_name(requested);
    if name.is_empty() {
        name = DEFAULT_WEB_MODEL.to_string();
    }
    if let Some(found) = models.iter().find(|m| m.name == name) {
        return Ok(found.clone());
    }
    if let Some(found) = known_web_models().into_iter().find(|m| m.name == name) {
        return Ok(found);
    }
    let available: Vec<String> = models.iter().map(|m| format!("authgem/{}", m.name)).collect();
    Err(web_error(
        WebErrorKind::Config,
        format!(
            "The Gemini app has no model '{requested}'. Available: {}.",
            available.join(", ")
        ),
    ))
}

/// The `authgem/<name>` model that answered (its id and label from the answer frame): the picker's
/// (or the known list's) name for that id, else the label as a name (`3.5 Flash-Lite` ->
/// `authgem/gemini-3.5-flash-lite`); empty when neither is known.
pub fn served_web_model(models: &[WebModel], served_id: &str, served_label: &str) -> String {
    let id = served_id.trim();
    if !id.is_empty() {
        if let Some(found) = models.iter().find(|m| m.id == id) {
            return format!("authgem/{}", found.name);
        }
        if let Some(found) = known_web_models().into_iter().find(|m| m.id == id) {
            return format!("authgem/{}", found.name);
        }
    }
    let name = web_model_name(served_label);
    if name.is_empty() {
        String::new()
    } else {
        format!("authgem/{name}")
    }
}

/// The Gemini app thinking level for the Gemini thinking settings: minimal / low -> low,
/// medium -> medium, high (and above) -> high; thinking off (no level, `off`/`none`, or a thinking
/// budget of 0) -> low, the app's lightest level (it has no "off").
pub fn web_thinking_level(req: &CompletionRequest) -> &'static str {
    if req.thinking_budget == Some(0) {
        return "low";
    }
    let level = req
        .reasoning_effort
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    match level.as_str() {
        "" | "off" | "none" | "minimal" | "low" => "low",
        "medium" => "medium",
        _ => "high",
    }
}

/// The request code of a thinking level (the app's picker: Low = 1, Medium = 4, High = 2).
pub fn web_thinking_code(level: &str) -> u8 {
    match level {
        "low" => 1,
        "medium" => 4,
        _ => 2,
    }
}

/// One web-chat prompt from the chat messages, keeping each role as a `[role]` header: exactly
/// `authds_auth.build_prompt` (one message needs no header; the same text twice is sent once).
pub fn build_prompt(req: &CompletionRequest) -> Result<String> {
    let candidates = std::iter::once(("system", req.system_prompt.as_str())).chain(
        req.messages
            .iter()
            .map(|m| (m.role.as_str(), m.content.as_str())),
    );
    let mut parts: Vec<(&str, &str)> = Vec::new();
    for (role, content) in candidates {
        if content.is_empty() || parts.iter().any(|(_, text)| text.trim() == content.trim()) {
            continue;
        }
        parts.push((role, content));
    }
    match parts.len() {
        0 if !req.images.is_empty() => Ok(String::new()),
        0 => Err(web_error(
            WebErrorKind::Config,
            "AuthGem cannot send an empty prompt.",
        )),
        1 => Ok(parts[0].1.to_string()),
        _ => Ok(parts
            .iter()
            .map(|(role, text)| format!("[{role}]\n{text}"))
            .collect::<Vec<_>>()
            .join("\n\n")),
    }
}

// ---------------------------------------------------------------------------
// Answer frames
// ---------------------------------------------------------------------------

/// The JSON arrays of a Gemini app response (`)]}'` prefix, length lines, frames).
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

/// Integer codes nested in a frame's error part (`[..., [[..., [1037]]]]`).
fn collect_web_error_codes(value: &Value, out: &mut Vec<i64>) {
    if let Some(arr) = value.as_array() {
        for item in arr {
            match item.as_i64() {
                Some(n) if (1000..10000).contains(&n) => out.push(n),
                _ => collect_web_error_codes(item, out),
            }
        }
    }
}

/// A picture the Gemini app drew: the answer text holds this placeholder, slot 12 of the candidate the
/// placeholder with the picture's own address.
fn drawn_placeholder_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^https?://googleusercontent\.com/image_generation_content/[\w\-]+$").unwrap())
}

fn picture_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^https://[\w\-]+\.googleusercontent\.com/\S+$").unwrap())
}

/// The picture's address in full size: `=s0` in place of the size it asks for (`=s1024-rj`).
fn full_size_url(address: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let size = RE.get_or_init(|| Regex::new(r"=[swh]\d+[\w\-]*$").unwrap());
    format!("{}=s0", size.replace(address, ""))
}

/// `(placeholder, address)` of each picture the app drew in an answer frame. The entry sits somewhere in the
/// candidate's slot 12 (its place moves when the answer also has a card):
/// `[[_, _, _, [_, _, name, address, ...]], [placeholder, ...], ...]`. Web pictures and the prompt's own
/// pictures have no image_generation_content placeholder and are left out.
fn drawn_pictures(inner: &Value) -> Vec<(String, String)> {
    fn walk(value: &Value, out: &mut Vec<(String, String)>) {
        let items: Vec<&Value> = match value {
            Value::Object(map) => map.values().collect(),
            Value::Array(items) => items.iter().collect(),
            _ => return,
        };
        let link = value.pointer("/1/0").and_then(Value::as_str).map(str::trim);
        let address = value.pointer("/0/3/3").and_then(Value::as_str);
        if let (true, Some(link), Some(address)) = (value.is_array(), link, address) {
            if drawn_placeholder_re().is_match(link) && picture_url_re().is_match(address) {
                out.retain(|(known, _)| known != link);
                out.push((link.to_string(), address.to_string()));
            }
        }
        for item in items {
            walk(item, out);
        }
    }
    let mut out = Vec::new();
    if let Some(slot) = inner.pointer("/4/0/12") {
        walk(slot, &mut out);
    }
    out
}

/// The thought summary of an answer frame (slot 37 of the candidate: `[[step, ...], ...]`), or "".
fn web_thoughts(inner: &Value) -> String {
    let Some(steps) = inner.pointer("/4/0/37/0").and_then(Value::as_array) else {
        return String::new();
    };
    steps
        .iter()
        .filter_map(|s| s.as_str().map(str::trim))
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Live log of an authgem/ answer: the thinking phase, then the answer line by line as it arrives.
///
/// The Gemini app streams no thinking text: while a model thinks it sends a keep-alive frame about once a
/// minute (`{"37": [n]}`) and a short topic line (`{"7": [..., ["Translating Korean to English"]]}`).
/// Its thought summary (the web app's "Show thinking") comes whole in the first answer frame, before any
/// answer text. Those become the `🧠 [authgem] Thinking...` lines. `log_stream`: the streaming toggle.
pub struct WebStreamLog {
    on_delta: Option<StreamCallback>,
    log_stream: bool,
    started: Instant,
    thinking: bool,
    thinking_done: bool,
    seen: String,
    pending: String,
    headlines: Vec<String>,
    summarized: bool,
}

impl WebStreamLog {
    pub fn new(on_delta: Option<StreamCallback>, log_stream: bool) -> Self {
        Self {
            on_delta,
            log_stream,
            started: Instant::now(),
            thinking: false,
            thinking_done: false,
            seen: String::new(),
            pending: String::new(),
            headlines: Vec::new(),
            summarized: false,
        }
    }

    fn log(&self, line: String) {
        if let Some(cb) = self.on_delta.as_ref() {
            cb(StreamDelta::Status(line));
        }
    }

    fn answer_line(&self, line: String) {
        if let Some(cb) = self.on_delta.as_ref() {
            cb(StreamDelta::Content(line));
        }
    }

    fn show_thinking(&self) -> bool {
        self.log_stream
    }

    fn begin_thinking(&mut self) {
        if !self.thinking {
            self.thinking = true;
            if self.show_thinking() {
                self.log("🧠 [authgem] Thinking...".into());
            }
        }
    }

    /// The request is sent: the app sends nothing while it thinks but a keep-alive about once a
    /// minute, so the thinking phase is shown from here.
    pub fn waiting(&mut self) {
        self.begin_thinking();
    }

    pub fn heartbeat(&mut self) {
        if self.thinking_done {
            return;
        }
        self.begin_thinking();
        if self.show_thinking() {
            self.log(format!(
                "    … still thinking ({:.0}s)",
                self.started.elapsed().as_secs_f64()
            ));
        }
    }

    pub fn headline(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() || self.thinking_done || self.headlines.iter().any(|h| h == text) {
            return;
        }
        self.headlines.push(text.to_string());
        self.begin_thinking();
        if self.show_thinking() {
            self.log(format!("    **{text}**"));
        }
    }

    /// The thought summary, logged once, line by line, before the answer.
    pub fn summary(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() || self.summarized || self.thinking_done {
            return;
        }
        self.summarized = true;
        self.begin_thinking();
        if self.show_thinking() {
            for line in text.split('\n') {
                if !line.trim().is_empty() {
                    self.log(format!("    {}", line.trim_end()));
                }
            }
        }
    }

    pub fn text(&mut self, full: &str) {
        if !full.starts_with(self.seen.as_str()) {
            // the app rewrote earlier text: log only what follows from here
            self.seen = full.to_string();
            return;
        }
        let delta = full[self.seen.len()..].to_string();
        self.seen = full.to_string();
        if delta.is_empty() {
            return;
        }
        if self.thinking && !self.thinking_done && self.show_thinking() {
            self.log(format!(
                "🧠 [authgem] Thinking complete ({:.1}s)",
                self.started.elapsed().as_secs_f64()
            ));
            self.log("─".repeat(50));
            self.log("📡 Text streaming...".into());
        }
        self.thinking_done = true;
        if !self.log_stream {
            return;
        }
        let mut combined = std::mem::take(&mut self.pending) + &delta;
        for tag in BREAK_AFTER {
            combined = combined.replace(tag, &format!("{tag}\n"));
        }
        let mut lines: Vec<&str> = combined.split('\n').collect();
        self.pending = lines.pop().unwrap_or("").to_string();
        for line in lines {
            let line = placeholder_link_re().replace_all(line, "");
            if !line.trim().is_empty() {
                self.answer_line(format!("{line}\n"));
            }
        }
    }

    pub fn finish(&mut self) {
        if self.log_stream && !self.pending.trim().is_empty() {
            self.answer_line(self.pending.trim().to_string());
        }
        self.pending.clear();
    }
}

/// Reads the answer frames of a StreamGenerate response as they arrive (`stream_log`: the live log).
/// `feed` takes any piece of the response; whole lines are parsed.
pub struct WebAnswer {
    pub text: String,
    /// The thought summary (first answer frame), kept as the response's thinking text.
    pub thinking: String,
    pub chat_id: String,
    pub served: String,
    pub served_id: String,
    pub codes: Vec<i64>,
    /// The app marked the answer as failed (slot 31): its canned error reply ("I seem to be
    /// encountering an error...", in the prompt's language) or an answer it stopped part way.
    pub failed: bool,
    /// Pictures the app drew: placeholder link and address ([`drawn_pictures`]).
    pictures: Vec<(String, String)>,
    /// The model label asked for ("" = any, for Auto): another one answering is logged on its first frame.
    expect: String,
    swap_logged: bool,
    pending: String,
    stream_log: Option<WebStreamLog>,
    on_delta: Option<StreamCallback>,
}

impl WebAnswer {
    pub fn new(
        expect: String,
        stream_log: Option<WebStreamLog>,
        on_delta: Option<StreamCallback>,
    ) -> Self {
        Self {
            text: String::new(),
            thinking: String::new(),
            chat_id: String::new(),
            served: String::new(),
            served_id: String::new(),
            codes: Vec::new(),
            failed: false,
            pictures: Vec::new(),
            expect,
            swap_logged: false,
            pending: String::new(),
            stream_log,
            on_delta,
        }
    }

    /// The request is sent (see [`WebStreamLog::waiting`]).
    pub fn waiting(&mut self) {
        if let Some(log) = self.stream_log.as_mut() {
            log.waiting();
        }
    }

    pub fn feed(&mut self, chunk: &str) {
        self.pending.push_str(chunk);
        while let Some(pos) = self.pending.find('\n') {
            let line: String = self.pending.drain(..=pos).collect();
            self.parse_line(line.trim_end_matches('\n'));
        }
    }

    pub fn close(&mut self) {
        if !self.pending.is_empty() {
            let rem = std::mem::take(&mut self.pending);
            self.parse_line(&rem);
        }
        if let Some(log) = self.stream_log.as_mut() {
            log.finish();
        }
    }

    fn log(&self, msg: String) {
        if let Some(cb) = self.on_delta.as_ref() {
            cb(StreamDelta::Status(msg));
        }
    }

    /// Frames without an answer: the thinking keep-alive (key 37) and the thinking headline (key 7).
    fn status(&mut self, part: &Value) {
        let Some(log) = self.stream_log.as_mut() else {
            return;
        };
        let Some(obj) = part.as_object() else {
            return;
        };
        if obj.contains_key("37") {
            log.heartbeat();
        }
        if let Some(last) = obj
            .get("7")
            .and_then(Value::as_array)
            .and_then(|h| h.last())
            .and_then(Value::as_array)
        {
            if let Some(first) = last.first() {
                log.headline(&value_text(Some(first)));
            }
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
                let payload = match &arr[2] {
                    Value::String(s) if !s.is_empty() => s.clone(),
                    _ => {
                        if arr.len() > 5 {
                            collect_web_error_codes(
                                &Value::Array(arr[5..].to_vec()),
                                &mut self.codes,
                            );
                        }
                        continue;
                    }
                };

                for cap in served_model_re().captures_iter(&payload) {
                    self.served_id = cap.get(1).map(|m| m.as_str().to_string()).unwrap_or_default();
                    self.served = cap.get(2).map(|m| m.as_str().to_string()).unwrap_or_default();
                }
                if !self.expect.is_empty()
                    && !self.served.is_empty()
                    && !self.swap_logged
                    && self.served.to_lowercase() != self.expect.to_lowercase()
                {
                    self.swap_logged = true;
                    self.log(format!(
                        "⚠️ AuthGem: the Gemini app swapped {} for {} (this Google account cannot use {} right now); the answer comes from {}",
                        self.expect, self.served, self.expect, self.served
                    ));
                }

                let Ok(inner) = serde_json::from_str::<Value>(&payload) else {
                    continue;
                };
                let Some(inner_arr) = inner.as_array() else {
                    continue;
                };
                if let Some(first) = inner_arr.first().filter(|v| v.is_object()) {
                    self.status(first);
                    continue;
                }
                match inner_arr.get(1).and_then(|v| v.get(0)) {
                    Some(Value::String(s)) if !s.is_empty() => self.chat_id = s.clone(),
                    Some(Value::Number(n)) if n.as_f64() != Some(0.0) => {
                        self.chat_id = n.to_string()
                    }
                    _ => {}
                }
                if inner_arr.get(ANSWER_FAILED_SLOT) == Some(&Value::Bool(true)) {
                    self.failed = true;
                }
                if let Some(part) = inner_arr.get(2) {
                    self.status(part);
                }
                let thoughts = web_thoughts(&inner);
                if let Some(log) = self.stream_log.as_mut() {
                    log.summary(&thoughts);
                }
                if self.thinking.is_empty() && !thoughts.is_empty() {
                    self.thinking = thoughts.clone();
                    if let Some(cb) = self.on_delta.as_ref() {
                        cb(StreamDelta::Thinking(thoughts));
                    }
                }

                for (link, address) in drawn_pictures(&inner) {
                    match self.pictures.iter_mut().find(|(known, _)| *known == link) {
                        Some(known) => known.1 = address,
                        None => self.pictures.push((link, address)),
                    }
                }

                let Some(mut text) = inner
                    .pointer("/4/0/1/0")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                else {
                    continue;
                };
                if card_content_re().is_match(&text) {
                    // A card answer: the text slot holds only the card's link, the text is in slot 22.
                    if let Some(card) = inner
                        .pointer("/4/0/22/0")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        text = card.to_string();
                    }
                }
                if text.chars().count() >= self.text.chars().count() {
                    self.text = text;
                    if let Some(log) = self.stream_log.as_mut() {
                        log.text(&self.text);
                    }
                }
            }
        }
    }

    /// The response, or the error the answer is: no answer (429 for a used-up usage limit), or a
    /// failed answer, which is never kept as a translation (the chapter is retried or fails).
    pub fn finalize(self, label: &str) -> Result<CompletionResponse> {
        if self.text.is_empty() {
            if self
                .codes
                .iter()
                .any(|c| GEMINI_WEB_LIMIT_CODES.contains(c))
            {
                return Err(api_error(format!(
                    "429 The Gemini app's usage limit for {label} is used up for now."
                )));
            }
            let detail = self
                .codes
                .first()
                .map(|c| format!(" (error code {c})"))
                .unwrap_or_default();
            return Err(api_error(format!("The Gemini app sent no answer{detail}.")));
        }
        if self.failed {
            // no counts in the text: the retry logic reads 400 / 429 in a message as HTTP codes
            let reply = self.text.split_whitespace().collect::<Vec<_>>().join(" ");
            if reply.chars().count() <= CANNED_REPLY_MAX {
                return Err(api_error(format!(
                    "The Gemini app answered {label} with its error reply instead of a translation: \"{reply}\""
                )));
            }
            return Err(api_error(format!(
                "The Gemini app stopped {label}'s answer part way with an error; the partial translation was not kept."
            )));
        }
        let model = if self.served.is_empty() {
            label.to_string()
        } else {
            self.served.clone()
        };
        Ok(CompletionResponse {
            text: clean_answer_text(&self.text),
            thinking_text: self.thinking,
            model,
            finish_reason: Some("stop".into()),
            was_streamed: true,
            ..Default::default()
        })
    }
}

// ---------------------------------------------------------------------------
// The page: in-page fetch() jobs over Chrome CDP (Python `_JS_START` / `_JS_TAKE` / `_JS_ABORT`)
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
  let body = spec.body;
  if (spec.file) {
    const bin = atob(spec.file.b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    body = new FormData();
    body.append("file", new Blob([bytes], {type: spec.file.mime}), spec.file.name);
  }
  fetch(spec.url, {method: "POST", credentials: "include", headers: spec.headers, body, signal: ctl.signal})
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

// A picture is read from its own address (the Gemini page may not read another host's): the page opens it,
// fetches it again there with its cookies, and the engine takes it as base64 in pieces.
const JS_PICTURE_START: &str = r#"(() => { window.__agwPicture = {data: "", error: "", done: false};
  const P = window.__agwPicture;
  fetch(location.href, {credentials: "include"})
    .then((r) => { if (!r.ok) throw new Error("HTTP " + r.status); return r.blob(); })
    .then((b) => { const f = new FileReader();
      f.onload = () => { P.data = String(f.result); P.done = true; };
      f.onerror = () => { P.error = "unreadable"; P.done = true; };
      f.readAsDataURL(b); })
    .catch((e) => { P.error = String((e && e.message) || e); P.done = true; });
  return true; })()"#;

const JS_PICTURE_STATE: &str = r#"(() => { const P = window.__agwPicture;
  return JSON.stringify({host: location.hostname, ready: document.readyState, started: !!P,
                         done: !!(P && P.done), error: P ? P.error : "", size: P ? P.data.length : 0}); })()"#;

const JS_PICTURE_TAKE_TMPL: &str = r#"(() => window.__agwPicture.data.slice(__FROM__, __TO__))()"#;

/// Whether another browser holds the profile (Chrome's lock: `SingletonLock` on Linux/macOS,
/// `lockfile` on Windows).
fn profile_in_use(profile: &Path) -> bool {
    ["SingletonLock", "lockfile"]
        .iter()
        .any(|name| std::fs::symlink_metadata(profile.join(name)).is_ok())
}

fn browser_args(port: u16, profile: &Path, visible: bool) -> Vec<String> {
    let mut args = vec![
        format!("--remote-debugging-port={port}"),
        format!("--user-data-dir={}", profile.display()),
        "--remote-allow-origins=*".into(),
        "--no-first-run".into(),
        "--no-default-browser-check".into(),
        // Remote debugging sets navigator.webdriver; Google treats such a browser as automated.
        "--disable-blink-features=AutomationControlled".into(),
        "--lang=en-US".into(),
    ];
    if visible {
        args.push("--window-size=1100,820".into());
    } else {
        args.push("--disable-extensions".into());
        args.push("--disable-dev-shm-usage".into());
        args.push("--window-size=1280,900".into());
        args.push("--headless=new".into());
    }
    args.push("about:blank".into());
    if cfg!(target_os = "linux") {
        args.insert(0, "--no-sandbox".into());
    }
    args
}

/// The browser of the Google Login profile and a page target of it. Both a request and the visible login wait
/// for a profile another process holds (`BROWSER_IN_USE` after that); a request stops waiting at a sign-out.
async fn launch_browser(
    manifest: &ProviderManifest,
    visible: bool,
) -> Result<(BrowserProcess, CdpClient)> {
    let binary = find_chromium().ok_or_else(|| web_error(WebErrorKind::Config, NEEDS_BROWSER))?;
    let profile = authgem_profile_dir(manifest);
    std::fs::create_dir_all(&profile)?;
    let handoff_deadline = Instant::now()
        + if visible {
            GOOGLE_LOGIN_HANDOFF_WAIT
        } else {
            GOOGLE_PROFILE_HANDOFF_WAIT
        };
    loop {
        let port = free_port()?;
        let process = BrowserProcess::spawn(&binary, &browser_args(port, &profile, visible), &[])?;
        match wait_for_cdp(port, Duration::from_secs(25)).await {
            Ok(()) => {
                let ws_url = create_page_target(port, "about:blank").await?;
                let client = CdpClient::connect(&ws_url).await?;
                return Ok((process, client));
            }
            Err(err) => {
                drop(process);
                if !profile_in_use(&profile) {
                    return Err(err);
                }
                if Instant::now() >= handoff_deadline {
                    return Err(web_error(WebErrorKind::Browser, BROWSER_IN_USE));
                }
                // start again once the other browser has closed
                while profile_in_use(&profile) && Instant::now() < handoff_deadline {
                    if !visible && !authgem_has_session(manifest) {
                        return Err(web_error(WebErrorKind::Auth, SESSION_ENDED));
                    }
                    tokio::time::sleep(Duration::from_millis(250)).await;
                }
            }
        }
    }
}

/// Whether the profile's google.com cookies hold a signed-in session.
async fn google_signed_in(client: &mut CdpClient) -> Result<bool> {
    let cookies = client
        .call(
            "Network.getCookies",
            json!({ "urls": ["https://www.google.com/"] }),
        )
        .await?;
    Ok(cookies
        .get("cookies")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter().any(|c| {
                let name = c.get("name").and_then(Value::as_str).unwrap_or("");
                let val = c.get("value").and_then(Value::as_str).unwrap_or("");
                GOOGLE_SESSION_COOKIES.contains(&name) && !val.is_empty()
            })
        })
        .unwrap_or(false))
}

async fn page_tokens(client: &mut CdpClient, timeout_ms: u64) -> Option<Value> {
    let val = client.evaluate(JS_TOKENS, timeout_ms).await.ok()?;
    val.as_str()
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .filter(Value::is_object)
}

fn field<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

/// A signed-in gemini.google.com page with its tokens loaded.
struct GeminiWebPage {
    _process: BrowserProcess,
    client: CdpClient,
    at: String,
    bl: String,
    sid: String,
    push: String,
    reqid: u64,
}

impl GeminiWebPage {
    async fn open(manifest: &ProviderManifest) -> Result<Self> {
        if !authgem_has_session(manifest) {
            return Err(web_error(WebErrorKind::Auth, SIGN_IN_NEEDED));
        }
        let (process, mut client) = launch_browser(manifest, false).await?;
        let _ = client.call("Page.enable", json!({})).await;
        let _ = client.call("Runtime.enable", json!({})).await;
        let _ = client.call("Network.enable", json!({})).await;

        // Before the tab's first navigation: a headless browser names itself HeadlessChrome.
        if let Ok(ver) = client.call("Browser.getVersion", json!({})).await {
            if let Some(ua) = ver.get("userAgent").and_then(Value::as_str) {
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
        if !google_signed_in(&mut client).await? {
            mark_authgem_session(manifest, false, None);
            return Err(web_error(WebErrorKind::Auth, SESSION_ENDED));
        }

        client
            .call("Page.navigate", json!({ "url": GEMINI_WEB_APP_URL }))
            .await?;

        let deadline = Instant::now() + GEMINI_WEB_LOAD_TIMEOUT;
        let mut info = Value::Null;
        while Instant::now() < deadline {
            // None: a navigation replaced the page's script context
            info = page_tokens(&mut client, 5_000).await.unwrap_or(Value::Null);
            let host = field(&info, "host");
            let ready = field(&info, "ready");
            // Google's sign-in pages (accounts.google.com) carry a token of their own: only the app's counts
            let on_app = host == GEMINI_WEB_HOST;
            if on_app && !field(&info, "at").is_empty() {
                break;
            }
            if ready == "complete" && !host.is_empty() && !on_app {
                break; // sent to accounts.google.com: signed out
            }
            if ready == "complete" && !field(&info, "bl").is_empty() {
                break; // the app loaded without a session token: signed out
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        if field(&info, "host") != GEMINI_WEB_HOST || field(&info, "at").is_empty() {
            mark_authgem_session(manifest, false, None);
            return Err(web_error(WebErrorKind::Auth, SESSION_ENDED));
        }
        let seed = (Utc::now().timestamp_subsec_nanos() as u64 % 90_000) + 10_000;
        Ok(Self {
            _process: process,
            at: field(&info, "at").to_string(),
            bl: field(&info, "bl").to_string(),
            sid: field(&info, "sid").to_string(),
            push: field(&info, "push").to_string(),
            client,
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

    /// POST from the page; the whole response text (`on_chunk` sees it as it arrives).
    async fn post_stream(
        &mut self,
        url: &str,
        body: &str,
        headers: Value,
        timeout: Duration,
        on_chunk: impl FnMut(&str),
    ) -> Result<String> {
        self.post_spec(json!({ "url": url, "body": body, "headers": headers }), timeout, on_chunk).await
    }

    /// Uploads one prompt image from the page; the file part of the app's request (Python `_upload_web_image`).
    async fn upload_image(&mut self, image: &ImageAttachment, index: usize) -> Result<Value> {
        let mime = image.mime.trim().to_ascii_lowercase();
        let ext = match mime.as_str() {
            "image/png" => "png",
            "image/jpeg" | "image/jpg" => "jpg",
            "image/webp" => "webp",
            "image/gif" => "gif",
            _ => {
                return Err(web_error(
                    WebErrorKind::Config,
                    "AuthGem can only send PNG, JPEG, WebP or GIF images.",
                ))
            }
        };
        let name = format!("image{index}.{ext}");
        let push = if self.push.is_empty() { "feeds/mcudyrk2a4khkz" } else { self.push.as_str() };
        let spec = json!({
            "url": GEMINI_WEB_UPLOAD_URL,
            "headers": { "Push-ID": push, "X-Tenant-Id": "bard-storage" },
            "file": { "b64": image.data_b64, "mime": mime, "name": name },
        });
        let id = self.post_spec(spec, Duration::from_secs(120), |_| {}).await?;
        let id = id.trim();
        if id.is_empty() {
            return Err(api_error("Gemini app image upload returned no file id"));
        }
        Ok(json!([[id, 1], name]))
    }

    /// A drawn picture in full size as a data URL. The page leaves the Gemini app for it
    /// ([`Self::return_to_app`] brings it back).
    async fn read_picture(&mut self, address: &str) -> Result<String> {
        self.client
            .call("Page.navigate", json!({ "url": full_size_url(address) }))
            .await?;
        let deadline = Instant::now() + PICTURE_TIMEOUT;
        let size = loop {
            // an error: the navigation replaced the page's script context
            let state = match self.client.evaluate(JS_PICTURE_STATE, 5_000).await {
                Ok(v) => v.as_str().and_then(|s| serde_json::from_str::<Value>(s).ok()).unwrap_or(Value::Null),
                Err(_) => Value::Null,
            };
            let is = |key: &str| state.get(key).and_then(Value::as_bool) == Some(true);
            if is("done") {
                let error = field(&state, "error");
                if !error.is_empty() {
                    return Err(api_error(format!("the picture could not be read ({error})")));
                }
                break state.get("size").and_then(Value::as_u64).unwrap_or(0) as usize;
            }
            let host = field(&state, "host");
            let on_picture = host == "googleusercontent.com" || host.ends_with(".googleusercontent.com");
            if !is("started") && field(&state, "ready") == "complete" && on_picture {
                self.client.evaluate(JS_PICTURE_START, 15_000).await?;
            }
            if Instant::now() > deadline {
                return Err(api_error(format!(
                    "the picture did not load within {}s",
                    PICTURE_TIMEOUT.as_secs()
                )));
            }
            tokio::time::sleep(Duration::from_millis(GEMINI_WEB_POLL_MS)).await;
        };
        let mut data = String::with_capacity(size);
        for start in (0..size).step_by(PICTURE_CHUNK) {
            let take = JS_PICTURE_TAKE_TMPL
                .replace("__FROM__", &start.to_string())
                .replace("__TO__", &(start + PICTURE_CHUNK).to_string());
            match self.client.evaluate(&take, 15_000).await? {
                Value::String(piece) => data.push_str(&piece),
                _ => return Err(api_error("the page lost the picture")),
            }
        }
        if !data.starts_with("data:image/") || !data.contains(";base64,") {
            return Err(api_error("the page sent no picture"));
        }
        Ok(data)
    }

    /// The drawn picture, tried [`PICTURE_TRIES`] times, so a slow download does not draw it again.
    async fn fetch_picture(&mut self, address: &str, on_delta: &Option<StreamCallback>) -> Result<String> {
        let mut attempt = 1;
        loop {
            match self.read_picture(address).await {
                Ok(data) => return Ok(data),
                Err(e) if attempt >= PICTURE_TRIES => {
                    return Err(api_error(format!("The Gemini app drew a picture, but {e}.")))
                }
                Err(e) => emit_status(
                    on_delta,
                    format!("⚠️ AuthGem: {e}; trying the download again ({attempt}/{PICTURE_TRIES})"),
                ),
            }
            attempt += 1;
        }
    }

    /// Opens the Gemini app in the page again after a picture; false when it did not load.
    async fn return_to_app(&mut self) -> bool {
        if self
            .client
            .call("Page.navigate", json!({ "url": GEMINI_WEB_APP_URL }))
            .await
            .is_err()
        {
            return false;
        }
        let deadline = Instant::now() + GEMINI_WEB_LOAD_TIMEOUT;
        while Instant::now() < deadline {
            let info = page_tokens(&mut self.client, 5_000).await.unwrap_or(Value::Null);
            if field(&info, "host") == GEMINI_WEB_HOST && !field(&info, "at").is_empty() {
                self.at = field(&info, "at").to_string();
                self.bl = field(&info, "bl").to_string();
                self.sid = field(&info, "sid").to_string();
                return true;
            }
            tokio::time::sleep(Duration::from_millis(GEMINI_WEB_POLL_MS)).await;
        }
        false
    }

    async fn post_spec(
        &mut self,
        spec: Value,
        timeout: Duration,
        mut on_chunk: impl FnMut(&str),
    ) -> Result<String> {
        let start_js = JS_START_TMPL.replace("__SPEC__", &spec.to_string());
        let job_id_val = self.client.evaluate(&start_js, 15_000).await?;
        let job_id = match job_id_val {
            Value::String(s) => s,
            other => other.to_string(),
        };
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
            if !state.is_object() || state.get("gone").and_then(Value::as_bool) == Some(true) {
                let _ = self.client.evaluate(&abort_js, 3_000).await;
                return Err(api_error("The Gemini app page lost the request"));
            }
            if let Some(chunk) = state.get("c").and_then(Value::as_str) {
                if !chunk.is_empty() {
                    full.push_str(chunk);
                    on_chunk(chunk);
                }
            }
            let cur_status = state.get("status").and_then(Value::as_i64).unwrap_or(0);
            if state.get("done").and_then(Value::as_bool) == Some(true) {
                let err = field(&state, "error");
                if !err.is_empty() && cur_status == 0 {
                    return Err(api_error(format!("The Gemini app request failed: {err}")));
                }
                status = cur_status;
                break;
            }
            if Instant::now() > deadline {
                let _ = self.client.evaluate(&abort_js, 3_000).await;
                return Err(api_error(format!(
                    "Gemini app timeout: no complete answer after {}s",
                    timeout.as_secs()
                )));
            }
            tokio::time::sleep(Duration::from_millis(GEMINI_WEB_POLL_MS)).await;
        }

        raise_for_web_status(status, &full)?;
        Ok(full)
    }

    /// One batchexecute call from the page; its decoded payload (None when the app sent none).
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
        Ok(rpc_payload(&text, rpcid)?)
    }

    /// The picker list, cached for 10 minutes; the known list when it cannot be read (a signed-out
    /// page still fails the request).
    async fn load_models(&mut self) -> Result<Vec<WebModel>> {
        if let Ok(guard) = web_models_cache().lock() {
            if !guard.models.is_empty()
                && guard
                    .fetched_at
                    .map(|t| t.elapsed() < GEMINI_WEB_MODELS_TTL)
                    .unwrap_or(false)
            {
                return Ok(guard.models.clone());
            }
        }
        match self
            .rpc(RPC_LIST_MODELS, &json!([]), Duration::from_secs(30))
            .await
        {
            Ok(Some(payload)) => {
                let models = cache_web_models(&payload);
                if !models.is_empty() {
                    return Ok(models);
                }
            }
            Ok(None) => {}
            Err(err) => {
                if web_error_kind(&err).map(|k| k != WebErrorKind::Api).unwrap_or(false) {
                    return Err(err);
                }
            }
        }
        Ok(known_web_models())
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

fn raise_for_web_status(status: i64, body: &str) -> Result<()> {
    if status == 401 || status == 403 {
        return Err(web_error(WebErrorKind::Auth, SESSION_ENDED));
    }
    if status == 429 {
        return Err(api_error("429 Gemini app rate limit: too many requests"));
    }
    if status >= 400 {
        let preview: String = body.chars().take(300).collect::<String>();
        let preview: String = preview.trim().chars().take(200).collect();
        return Err(api_error(format!("{status} Gemini app error: {preview}")));
    }
    Ok(())
}

/// The decoded payload of a batchexecute response for `rpcid` (None when the app sent none).
fn rpc_payload(text: &str, rpcid: &str) -> Result<Option<Value>> {
    for frame in web_frames(text) {
        for item in frame {
            let Some(arr) = item.as_array() else {
                continue;
            };
            if arr.len() > 2 && arr[0].as_str() == Some("wrb.fr") && arr[1].as_str() == Some(rpcid)
            {
                return match arr[2].as_str().filter(|s| !s.is_empty()) {
                    Some(inner) => serde_json::from_str::<Value>(inner).map(Some).map_err(|e| {
                        api_error(format!("The Gemini app sent an unreadable {rpcid} reply: {e}"))
                    }),
                    None => Ok(None),
                };
            }
        }
    }
    Ok(None)
}

// ---------------------------------------------------------------------------
// Google Login
// ---------------------------------------------------------------------------

/// After the google.com cookies appear: let Google's redirects finish, then open the Gemini app in
/// the same window so gemini.google.com gets its own sign-in cookie while the user can still answer
/// an account chooser (issue 319). True when the app did not open signed in (the login warns).
async fn finish_gemini_app_sign_in(client: &mut CdpClient, deadline: Instant) -> bool {
    let settle = deadline.min(Instant::now() + Duration::from_secs(30));
    while Instant::now() < settle {
        // CheckCookie -> SetSID -> the continue page
        if let Some(state) = page_tokens(client, 3_000).await {
            let host = field(&state, "host");
            if field(&state, "ready") == "complete" && !host.is_empty() && host != "accounts.google.com"
            {
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    if client
        .call("Page.navigate", json!({ "url": GEMINI_WEB_APP_URL }))
        .await
        .is_err()
    {
        return false;
    }
    let mut loaded_without_token: Option<Instant> = None;
    let mut last_answer = Instant::now();
    while Instant::now() < deadline {
        let state = page_tokens(client, 3_000).await;
        if state.is_some() {
            last_answer = Instant::now();
        } else if last_answer.elapsed() >= GEMINI_APP_SETTLE {
            break; // the window was closed
        }
        let state = state.unwrap_or(Value::Null);
        if field(&state, "host") == GEMINI_WEB_HOST && field(&state, "ready") == "complete" {
            if !field(&state, "at").is_empty() {
                return false;
            }
            if !field(&state, "bl").is_empty() {
                let since = loaded_without_token.get_or_insert_with(Instant::now);
                if since.elapsed() >= GEMINI_APP_SETTLE {
                    break;
                }
            }
        } else {
            loaded_without_token = None;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    true
}

/// Google Login for authgem/: opens a visible window of the profile on Google's sign-in page, waits
/// until the user signed in there (5 minutes), saves the session, then opens the Gemini app in the
/// same window to finish its sign-in. Returns the message to show: saved, or saved with a warning
/// when the Gemini app did not open signed in.
pub async fn authgem_login(manifest: &ProviderManifest) -> Result<String> {
    let _guard = authgem_browser_lock().lock().await;
    let (_process, mut client) = launch_browser(manifest, true).await?;
    let _ = client.call("Network.enable", json!({})).await;
    let _ = client.call("Page.enable", json!({})).await;
    let _ = client.call("Runtime.enable", json!({})).await;

    // A session Google ended keeps its cookies: without this the cookie check below would pass at
    // once and "save" the dead session. The profile holds nothing but this Google sign-in.
    let _ = client.call("Network.clearBrowserCookies", json!({})).await;
    client
        .call("Page.navigate", json!({ "url": GOOGLE_SIGN_IN_URL }))
        .await?;

    let deadline = Instant::now() + GOOGLE_LOGIN_TIMEOUT;
    loop {
        match google_signed_in(&mut client).await {
            Ok(true) => break,
            Ok(false) => {}
            Err(_) => {
                return Err(web_error(
                    WebErrorKind::Auth,
                    "The Google sign-in window was closed before the sign-in finished.",
                ))
            }
        }
        if Instant::now() >= deadline {
            return Err(web_error(
                WebErrorKind::Auth,
                "Google sign-in timed out. Select Google Login and try again.",
            ));
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    mark_authgem_session(manifest, true, Some("Google Gemini Web".into()));
    reset_web_session_cache();
    let warn = finish_gemini_app_sign_in(&mut client, deadline).await;
    // let the browser write the session cookies before it closes
    tokio::time::sleep(Duration::from_millis(1500)).await;
    Ok((if warn { LOGIN_APP_NOT_SIGNED_IN } else { LOGIN_SAVED }).to_string())
}

/// What to tell the user before a sign-out while another program uses the sign-in browser (Python
/// `gemini_free.logout_warning`); blocks while it looks up the program.
pub fn authgem_logout_warning(manifest: &ProviderManifest) -> Option<String> {
    let profile = authgem_profile_dir(manifest);
    if authgem_browser_lock().try_lock().is_err() || !profile_in_use(&profile) {
        return None;
    }
    let program = profile_user(&running_processes(), &profile.to_string_lossy());
    // Chrome's lock can outlive a crash there
    if program.is_none() && !cfg!(windows) {
        return None;
    }
    Some(logout_warning(&program.unwrap_or_default()))
}

fn logout_warning(program: &str) -> String {
    let program = if program.is_empty() { "Another program" } else { program };
    format!(
        "{program} is using Glossarion's Google sign-in browser right now.\n\nIf you log out now, Glossarion stops using the \
         account at once, but the Google cookies stay in that browser until your next sign-in. To remove them now, close \
         that program first."
    )
}

struct Process {
    id: u64,
    parent: u64,
    name: String,
    command: String,
}

fn running_processes() -> Vec<Process> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let script = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-CimInstance Win32_Process | \
                      Select-Object ProcessId, ParentProcessId, Name, CommandLine | ConvertTo-Json -Compress";
        let output = std::process::Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
            .output();
        let rows: Vec<Value> = output.ok().and_then(|o| serde_json::from_slice(&o.stdout).ok()).unwrap_or_default();
        let text = |row: &Value, key: &str| row[key].as_str().unwrap_or_default().to_string();
        rows.iter()
            .map(|row| Process {
                id: row["ProcessId"].as_u64().unwrap_or(0),
                parent: row["ParentProcessId"].as_u64().unwrap_or(0),
                name: text(row, "Name"),
                command: text(row, "CommandLine"),
            })
            .collect()
    }
    #[cfg(not(windows))]
    {
        let output = std::process::Command::new("ps").args(["-axww", "-o", "pid=,ppid=,args="]).output();
        let text = output.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        text.lines()
            .filter_map(|line| {
                let (id, rest) = line.trim().split_once(char::is_whitespace)?;
                let (parent, command) = rest.trim().split_once(char::is_whitespace)?;
                let program = command.split_whitespace().next()?;
                Some(Process {
                    id: id.parse().ok()?,
                    parent: parent.parse().ok()?,
                    name: program.rsplit('/').next()?.to_string(),
                    command: command.to_string(),
                })
            })
            .collect()
    }
}

/// The program whose browser holds `profile`, as `python.exe (draw.py)`; empty when only its browser is found.
fn profile_user(processes: &[Process], profile: &str) -> Option<String> {
    let fold = |text: &str| if cfg!(windows) { text.to_lowercase().replace('/', "\\") } else { text.to_string() };
    let wanted = fold(&format!("--user-data-dir={profile}"));
    let browser = processes.iter().find(|p| {
        let command = fold(&p.command);
        !command.contains("--type=")
            && command.split_once(&wanted).is_some_and(|(_, rest)| rest.is_empty() || rest.starts_with(['"', ' ']))
    })?;
    let Some(owner) = processes.iter().find(|p| p.id == browser.parent) else {
        return Some(String::new());
    };
    let script = Regex::new(r#"([^\\/"\s]+\.py)(?:["\s]|$)"#).expect("a valid pattern");
    Some(match script.captures(&owner.command) {
        Some(found) => format!("{} ({})", owner.name, &found[1]),
        None => owner.name.clone(),
    })
}

/// Forget the saved Google session: the marker, and the profile with its cookies. Never waits long: without the
/// marker no request uses the cookies. A running request's browser is waited for in the background; a profile that
/// another program uses is left alone (the next sign-in clears its cookies).
pub async fn authgem_logout(manifest: &ProviderManifest) -> Result<()> {
    mark_authgem_session(manifest, false, None);
    reset_web_session_cache();
    let manifest = manifest.clone();
    let clear = tokio::spawn(async move {
        let profile = authgem_profile_dir(&manifest);
        let _guard = authgem_browser_lock().lock().await;
        if !authgem_has_session(&manifest) && !profile_in_use(&profile) {
            let _ = std::fs::remove_dir_all(&profile);
        }
    });
    let _ = tokio::time::timeout(Duration::from_secs(3), clear).await;
    Ok(())
}

// ---------------------------------------------------------------------------
// The provider
// ---------------------------------------------------------------------------

fn emit_status(on_delta: &Option<StreamCallback>, msg: String) {
    if let Some(cb) = on_delta.as_ref() {
        cb(StreamDelta::Status(msg));
    }
}

pub struct AuthGemAdapter {
    pub manifest: ProviderManifest,
}

/// The app's model for the request. An image model name the app does not list is Auto for a picture: the app
/// picks its image model itself.
fn resolve_request_model(models: &[WebModel], requested: &str, picture: bool) -> Result<WebModel> {
    match resolve_web_model(models, requested) {
        Err(_) if picture && media_output::is_image_gen_model(requested) => resolve_web_model(models, DEFAULT_WEB_MODEL),
        other => other,
    }
}

impl AuthGemAdapter {
    /// One authgem/ request on gemini.google.com (Python `send_chat_completion_web`).
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let actual_model = {
            let name = request_model_name(&req.model);
            if name.is_empty() {
                DEFAULT_WEB_MODEL.to_string()
            } else {
                name
            }
        };
        emit_status(
            &on_delta,
            format!("🔐 AuthGem: Sending request via the Gemini app (model={actual_model})"),
        );
        let prompt = build_prompt(&req)?;
        let picture = media_output::wants_image_reply(&req, &actual_model);
        let timeout = Duration::from_secs(req.read_timeout_secs.unwrap_or(300));
        let started = Instant::now();

        let _guard = authgem_browser_lock().lock().await;
        let mut page = GeminiWebPage::open(&self.manifest).await?;
        let models = page.load_models().await?;
        let model = resolve_request_model(&models, &actual_model, picture)?;
        if picture {
            emit_status(
                &on_delta,
                "🎨 AuthGem: picture requested; the Gemini app picks its image model, size and shape".into(),
            );
            if model.name == DEFAULT_WEB_MODEL && web_model_name(&actual_model) != DEFAULT_WEB_MODEL {
                emit_status(
                    &on_delta,
                    format!("🎨 AuthGem: '{actual_model}' is not in the Gemini app's model list; sent as Auto"),
                );
            }
        }
        let thinking = web_thinking_level(&req);
        let note = crate::adapter::sent_thinking(&self.manifest, &req).note;
        let level = format!("{}{}{note}", thinking[..1].to_ascii_uppercase(), &thinking[1..]);
        if model.name == DEFAULT_WEB_MODEL {
            emit_status(
                &on_delta,
                format!(
                    "🧠 AuthGem: {} · thinking level {level} (when Auto picks a thinking model)",
                    model.label
                ),
            );
        } else {
            emit_status(
                &on_delta,
                format!("🧠 AuthGem: {} · thinking level {level}", model.label),
            );
        }

        let mut files = Vec::with_capacity(req.images.len());
        for (i, image) in req.images.iter().enumerate() {
            files.push(page.upload_image(image, i + 1).await?);
        }
        let files = if files.is_empty() { Value::Null } else { Value::Array(files) };
        let mut inner: Vec<Value> = vec![
            json!([prompt, 0, Value::Null, files, Value::Null, Value::Null, 0]),
            json!(["en"]),
            json!(["", "", "", Value::Null, Value::Null, Value::Null, Value::Null, Value::Null, Value::Null, ""]),
        ];
        inner.resize(GEMINI_WEB_THINKING_SLOT + 1, Value::Null);
        inner[GEMINI_WEB_THINKING_SLOT] = json!(web_thinking_code(thinking));
        let model_hdr = json!([
            1,
            Value::Null,
            Value::Null,
            Value::Null,
            model.id,
            Value::Null,
            Value::Null,
            0,
            [4]
        ])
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
        let url = format!(
            "{GEMINI_WEB_ORIGIN}{GEMINI_WEB_STREAM_PATH}?{}",
            page.next_query(&[])
        );

        let expect = if model.name == DEFAULT_WEB_MODEL {
            String::new()
        } else {
            model.label.clone()
        };
        let stream_log = WebStreamLog::new(on_delta.clone(), req.stream);
        let mut answer = WebAnswer::new(expect, Some(stream_log), on_delta.clone());
        answer.waiting();
        let post_res = page
            .post_stream(&url, &body, headers, timeout, |chunk| answer.feed(chunk))
            .await;
        answer.close();
        // the chat goes from the account's history, also when the request failed part way
        let chat_id = answer.chat_id.clone();
        let mut drawn = None;
        let mut on_app = true;
        if picture && post_res.is_ok() && !answer.failed {
            // one request, one picture
            if let Some((_, address)) = answer.pictures.first().cloned() {
                on_app = false;
                drawn = Some(page.fetch_picture(&address, &on_delta).await);
            }
        }
        if on_app || page.return_to_app().await {
            page.delete_chat(&chat_id).await;
        }
        post_res?;
        drop(page);
        let drawn = drawn.transpose()?;

        let elapsed = started.elapsed().as_secs_f64();
        // The Gemini app may answer with another model than the one asked for: report the one that
        // answered as `authgem/<name>`, so the chapter / glossary rows record it.
        let served = served_web_model(&models, &answer.served_id, &answer.served);
        let served_label = if answer.served.is_empty() {
            model.label.clone()
        } else {
            answer.served.clone()
        };
        let mut resp = answer.finalize(&model.label)?;
        if let Some(data) = drawn {
            let (head, body) = data.split_once(";base64,").unwrap_or(("", ""));
            emit_status(
                &on_delta,
                format!(
                    "🖼️ AuthGem: picture received ({}, {} KB) in {elapsed:.1}s",
                    head.trim_start_matches("data:"),
                    body.len() / 4 * 3 / 1024
                ),
            );
            resp.text = data;
        } else {
            if picture {
                emit_status(
                    &on_delta,
                    "⚠️ AuthGem: this request asked for a picture, but the Gemini app answered in text".into(),
                );
            }
            emit_status(
                &on_delta,
                format!(
                    "📡 AuthGem: {served_label} answered in {elapsed:.1}s ({} chars)",
                    resp.text.chars().count()
                ),
            );
        }
        if !served.is_empty() && served != format!("authgem/{}", model.name) {
            resp.model = served;
        }
        Ok(resp)
    }

    /// authgem/ model names the signed-in account's Gemini picker offers (Python `fetch_web_models`).
    async fn list_models_inner(&self) -> Result<Vec<ModelEntry>> {
        let _guard = authgem_browser_lock().lock().await;
        let mut page = GeminiWebPage::open(&self.manifest).await?;
        let payload = page
            .rpc(RPC_LIST_MODELS, &json!([]), Duration::from_secs(30))
            .await?;
        drop(page);
        let models = payload.as_ref().map(cache_web_models).unwrap_or_default();
        if models.is_empty() {
            return Err(api_error("The Gemini app sent no model list."));
        }
        Ok(models
            .into_iter()
            .map(|m| ModelEntry {
                id: format!("authgem/{}", m.name),
                provider: self.manifest.id.clone(),
                polled: true,
            })
            .collect())
    }
}

#[async_trait]
impl ModelProvider for AuthGemAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_inner(req, None).await.map_err(as_web_error)
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        self.complete_inner(req, on_delta)
            .await
            .map_err(as_web_error)
    }

    async fn list_models(
        &self,
        _api_key: &str,
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        self.list_models_inner().await.map_err(as_web_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::ChatMessage;
    use std::sync::Arc;

    #[test]
    fn a_sign_out_names_the_program_that_uses_the_browser() {
        let process = |id, parent, name: &str, command: &str| Process { id, parent, name: name.into(), command: command.into() };
        let browser = r#""C:/chrome.exe" --port=1 "--user-data-dir=C:/Users/me/google" about:blank"#;
        let mut all = vec![
            process(1, 0, "chrome.exe", r#"chrome.exe --user-data-dir=C:/Users/me/google2 x"#),
            process(2, 9, "chrome.exe", r#"chrome.exe --type=renderer --user-data-dir=C:/Users/me/google x"#),
            process(3, 4, "chrome.exe", browser),
        ];
        let user = |all: &[Process]| profile_user(all, "C:/Users/me/google");
        assert_eq!(user(&all[..2]), None);
        assert_eq!(user(&all).as_deref(), Some("")); // its program has ended
        all.push(process(4, 0, "python.exe", r#"python.exe "C:/tools/draw.py" --now"#));
        assert_eq!(user(&all).as_deref(), Some("python.exe (draw.py)"));
        all[3].command = "python.exe".into();
        assert_eq!(user(&all).as_deref(), Some("python.exe"));
        assert!(logout_warning("python.exe").starts_with("python.exe is using"));
        assert!(logout_warning("").starts_with("Another program is using"));
        assert!(running_processes().iter().any(|p| p.id == u64::from(std::process::id()) && !p.name.is_empty()));
    }

    /// A StreamGenerate frame line carrying `inner` (a JSON array) as the answer payload.
    fn answer_frame(inner: &Value) -> String {
        json!([["wrb.fr", null, inner.to_string()]]).to_string()
    }

    /// A recorded-style StreamGenerate response: the `)]}'` guard, length lines and frames.
    fn recorded_response(frames: &[String]) -> String {
        let mut out = String::from(")]}'\n\n");
        for frame in frames {
            out.push_str(&format!("{}\n{frame}\n", frame.len()));
        }
        out.push_str("27\n[[\"di\",312],[\"af.httprm\",311,\"-1\",9]]\n");
        out
    }

    fn collector() -> (StreamCallback, Arc<Mutex<Vec<StreamDelta>>>) {
        let seen: Arc<Mutex<Vec<StreamDelta>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        let cb: StreamCallback = Arc::new(move |d: StreamDelta| sink.lock().unwrap().push(d));
        (cb, seen)
    }

    fn statuses(seen: &Arc<Mutex<Vec<StreamDelta>>>) -> Vec<String> {
        seen.lock()
            .unwrap()
            .iter()
            .filter_map(|d| match d {
                StreamDelta::Status(s) => Some(s.clone()),
                _ => None,
            })
            .collect()
    }

    fn contents(seen: &Arc<Mutex<Vec<StreamDelta>>>) -> String {
        seen.lock()
            .unwrap()
            .iter()
            .filter_map(|d| match d {
                StreamDelta::Content(s) => Some(s.clone()),
                _ => None,
            })
            .collect()
    }

    fn candidate(text: &str) -> Value {
        json!([["rc_1", [text]]])
    }

    #[test]
    fn picker_poll_keeps_every_row_in_order_and_leaves_locked_4_carbon_out() {
        // Real picker shape: Auto, 4 Hydrogen, and 4 Neon (with mode string "Neon4p0" in slot 8).
        // Locked 4 Carbon is absent from the picker payload.
        let payload = json!([
            [
                ["8c46e95b1a07cecc", "auto", "Auto", null, null, null, null, null, "", "Auto"],
                ["e6fa609c3fa255c0", "n4", "4 Neon", null, null, null, null, null, "Neon4p0", "4 Neon"],
                ["56fdd199312815e2", "h4", "4 Hydrogen", null, null, null, null, null, "", ""]
            ]
        ]);
        let parsed = parse_web_models(&payload);
        let names: Vec<&str> = parsed.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["auto", "gemini-4-neon", "gemini-4-hydrogen"]);
        assert_eq!(parsed[1].id, "e6fa609c3fa255c0");
        assert_eq!(parsed[1].label, "4 Neon");
        // an empty last slot: the label in slot 2
        assert_eq!(parsed[2].label, "4 Hydrogen");
        assert!(!names.contains(&"gemini-4-carbon"));
        // one hex row alone is not a picker list
        assert!(parse_web_models(&json!([["8c46e95b1a07cecc", "a", "Auto", "Auto"]])).is_empty());
    }

    #[test]
    fn rpc_payload_decodes_the_named_rpc_only() {
        let inner = json!([[["8c46e95b1a07cecc", "a", "Auto", "Auto"]]]).to_string();
        let text = format!(
            ")]}}'\n\n99\n{}\n{}\n",
            json!([["wrb.fr", "other", "[1]"]]),
            json!([["wrb.fr", "otAQ7b", inner, null, null, null, "generic"]])
        );
        assert_eq!(
            rpc_payload(&text, "otAQ7b").unwrap(),
            Some(json!([[["8c46e95b1a07cecc", "a", "Auto", "Auto"]]]))
        );
        assert_eq!(rpc_payload(")]}'\n[[\"wrb.fr\",\"GzXR5e\",null]]", "GzXR5e").unwrap(), None);
        assert_eq!(rpc_payload("", "otAQ7b").unwrap(), None);
    }

    #[test]
    fn model_names_and_resolution() {
        assert_eq!(web_model_name("4 Neon"), "gemini-4-neon");
        assert_eq!(web_model_name(" Auto "), "auto");
        assert_eq!(web_model_name("3.5 Flash-Lite"), "gemini-3.5-flash-lite");
        assert_eq!(web_model_name("gemini-4-neon"), "gemini-4-neon");
        assert_eq!(web_model_name(""), "");

        assert_eq!(request_model_name("authgem/gemini-4-neon"), "gemini-4-neon");
        assert_eq!(request_model_name("AuthGem2/gemini-4-neon"), "gemini-4-neon");
        assert_eq!(request_model_name("authgem/"), "");
        assert_eq!(request_model_name("gemini-4-hydrogen"), "gemini-4-hydrogen");
        assert_eq!(request_model_name("authgem-vertex/x"), "authgem-vertex/x");

        let live = vec![
            WebModel::new("auto", "8c46e95b1a07cecc", "Auto"),
            WebModel::new("gemini-4-neon", "e6fa609c3fa255c0", "4 Neon"),
        ];
        assert_eq!(resolve_web_model(&live, "").unwrap().name, "auto");
        assert_eq!(resolve_web_model(&live, "gemini-4-neon").unwrap().label, "4 Neon");
        // not in the picker but known: the known id
        assert_eq!(
            resolve_web_model(&live, "gemini-4-hydrogen").unwrap().id,
            "56fdd199312815e2"
        );
        let err = resolve_web_model(&live, "gemini-9").unwrap_err();
        assert_eq!(web_error_kind(&err), Some(WebErrorKind::Config));
        assert_eq!(
            err.to_string(),
            "The Gemini app has no model 'gemini-9'. Available: authgem/auto, authgem/gemini-4-neon."
        );
        assert_eq!(authgem_error_retryable(&err), Some(false));
    }

    #[test]
    fn served_model_becomes_an_authgem_model_name() {
        let models = known_web_models();
        // a known id: the picker's name, whatever the label says
        assert_eq!(
            served_web_model(&models, "e6fa609c3fa255c0", "Neon"),
            "authgem/gemini-4-neon"
        );
        assert_eq!(
            served_web_model(&[], "56fdd199312815e2", "Hydrogen"),
            "authgem/gemini-4-hydrogen"
        );
        // an id outside the picker (the model the app swaps in): its label as a name
        assert_eq!(
            served_web_model(&models, "0123456789abcdef", "3.5 Flash-Lite"),
            "authgem/gemini-3.5-flash-lite"
        );
        assert_eq!(served_web_model(&models, "", ""), "");
    }

    #[test]
    fn swapped_model_is_logged_once_and_reported() {
        let (cb, seen) = collector();
        let mut inner = vec![Value::Null; 32];
        inner[1] = json!(["c_1", "r_1"]);
        inner[4] = candidate("<p>Hi</p>");
        inner[20] = json!(["0123456789abcdef", null, null, "3.5 Flash-Lite", true]);
        let frame = answer_frame(&Value::Array(inner));
        let mut ans = WebAnswer::new("4 Neon".into(), None, Some(cb));
        ans.feed(&recorded_response(&[frame.clone(), frame]));
        ans.close();
        assert_eq!(ans.served_id, "0123456789abcdef");
        assert_eq!(ans.served, "3.5 Flash-Lite");
        let swaps: Vec<String> = statuses(&seen)
            .into_iter()
            .filter(|s| s.contains("swapped"))
            .collect();
        assert_eq!(
            swaps,
            ["⚠️ AuthGem: the Gemini app swapped 4 Neon for 3.5 Flash-Lite (this Google account cannot use 4 Neon right now); the answer comes from 3.5 Flash-Lite"]
        );
        let resp = ans.finalize("4 Neon").unwrap();
        assert_eq!(resp.model, "3.5 Flash-Lite");
        // Auto asks for no model in particular: nothing is logged
        let mut inner = vec![Value::Null; 32];
        inner[4] = candidate("<p>Hi</p>");
        inner[20] = json!(["56fdd199312815e2", null, null, "4 Hydrogen", false]);
        let (cb, seen) = collector();
        let mut ans = WebAnswer::new(String::new(), None, Some(cb));
        ans.feed(&format!("{}\n", answer_frame(&Value::Array(inner))));
        ans.close();
        assert_eq!(ans.served, "4 Hydrogen");
        assert!(statuses(&seen).is_empty());
    }

    #[test]
    fn slot_31_canned_error_and_partial_answers_become_errors() {
        // 1. Canned error reply flagged at slot 31
        let mut inner = vec![Value::Null; 32];
        inner[1] = json!(["c_12345"]);
        inner[4] = candidate("I seem to be encountering an error. Can I try something else for you?");
        inner[31] = Value::Bool(true);
        let mut ans = WebAnswer::new("4 Neon".into(), None, None);
        ans.feed(&recorded_response(&[answer_frame(&Value::Array(inner))]));
        ans.close();
        assert!(ans.failed);
        assert_eq!(ans.chat_id, "c_12345");
        let err = ans.finalize("4 Neon").unwrap_err();
        assert_eq!(
            err.to_string(),
            "The Gemini app answered 4 Neon with its error reply instead of a translation: \"I seem to be encountering an error. Can I try something else for you?\""
        );
        assert_eq!(authgem_error_retryable(&err), Some(true));

        // 2. Partial translation (> 300 chars) cut off with slot 31 = true
        let mut inner2 = vec![Value::Null; 32];
        inner2[4] = candidate(&"Translated paragraph text. ".repeat(20));
        inner2[31] = Value::Bool(true);
        let mut ans2 = WebAnswer::new("4 Neon".into(), None, None);
        ans2.feed(&format!("{}\n", answer_frame(&Value::Array(inner2))));
        ans2.close();
        let err2 = ans2.finalize("4 Neon").unwrap_err().to_string();
        assert_eq!(
            err2,
            "The Gemini app stopped 4 Neon's answer part way with an error; the partial translation was not kept."
        );

        // 3. slot 31 false (or absent) is a finished answer
        let mut inner3 = vec![Value::Null; 32];
        inner3[4] = candidate("<p>Done</p>");
        inner3[31] = Value::Bool(false);
        let mut ans3 = WebAnswer::new(String::new(), None, None);
        ans3.feed(&format!("{}\n", answer_frame(&Value::Array(inner3))));
        ans3.close();
        assert!(!ans3.failed);
        assert_eq!(ans3.finalize("Auto").unwrap().text, "<p>Done</p>");
    }

    #[test]
    fn limit_codes_become_429_and_other_codes_are_quoted() {
        // an error frame: no payload, the codes after slot 5
        let limit = json!([["wrb.fr", null, null, null, null, [4, null, null, [[1037]]]]]).to_string();
        let mut ans = WebAnswer::new("4 Neon".into(), None, None);
        ans.feed(&recorded_response(&[limit]));
        ans.close();
        assert_eq!(ans.codes, [1037]);
        let err = ans.finalize("4 Neon").unwrap_err();
        assert_eq!(
            err.to_string(),
            "429 The Gemini app's usage limit for 4 Neon is used up for now."
        );
        assert_eq!(authgem_error_retryable(&err), Some(true));

        let other = json!([["wrb.fr", null, "", null, null, 1013]]).to_string();
        let mut ans = WebAnswer::new(String::new(), None, None);
        ans.feed(&format!("{other}\n"));
        ans.close();
        assert_eq!(
            ans.finalize("Auto").unwrap_err().to_string(),
            "The Gemini app sent no answer (error code 1013)."
        );
        let mut ans = WebAnswer::new(String::new(), None, None);
        ans.close();
        assert_eq!(
            ans.finalize("Auto").unwrap_err().to_string(),
            "The Gemini app sent no answer."
        );
    }

    #[test]
    fn streams_a_thinking_answer_like_the_python_log() {
        let (cb, seen) = collector();
        let log = WebStreamLog::new(Some(cb.clone()), true);
        let mut ans = WebAnswer::new("4 Neon".into(), Some(log), Some(cb));
        ans.waiting();

        let keepalive = answer_frame(&json!([{"37": [1]}]));
        let headline = answer_frame(&json!([null, null, {"7": [null, ["Translating Korean to English"]]}]));
        let mut first = vec![Value::Null; 32];
        first[1] = json!(["c_999", "r_1"]);
        first[4] = json!([[
            "rc_1",
            ["<p>Hello world [cite: 1]</p><p>Sec"],
            null, null, null, null, null, null, null, null,
            null, null, null, null, null, null, null, null, null, null,
            null, null, null, null, null, null, null, null, null, null,
            null, null, null, null, null, null, null,
            [["Thinking step one", "Step two"]]
        ]]);
        first[20] = json!(["e6fa609c3fa255c0", null, null, "4 Neon", true]);
        let mut second = first.clone();
        second[4] = candidate(
            "<p>Hello world [cite: 1]</p><p>Second</p>\n\nhttp://googleusercontent.com/lmdx_content/abc123\n",
        );
        // the stream arrives in pieces that split frame lines
        let body = recorded_response(&[
            keepalive.clone(),
            headline.clone(),
            headline,
            answer_frame(&Value::Array(first)),
            answer_frame(&Value::Array(second)),
        ]);
        let (a, b) = body.split_at(body.len() / 2);
        ans.feed(a);
        ans.feed(b);
        ans.close();

        assert!(!ans.failed);
        assert_eq!(ans.chat_id, "c_999");
        assert_eq!(ans.thinking, "Thinking step one\n\nStep two");
        let log_lines = statuses(&seen);
        assert_eq!(log_lines[0], "🧠 [authgem] Thinking...");
        assert!(log_lines[1].starts_with("    … still thinking ("));
        // the headline is logged once
        assert_eq!(
            log_lines.iter().filter(|l| *l == "    **Translating Korean to English**").count(),
            1
        );
        let summary_at = log_lines.iter().position(|l| l == "    Thinking step one").unwrap();
        assert_eq!(log_lines[summary_at + 1], "    Step two");
        assert!(log_lines.iter().any(|l| l.starts_with("🧠 [authgem] Thinking complete (")));
        assert!(log_lines.contains(&"─".repeat(50)));
        assert!(log_lines.contains(&"📡 Text streaming...".to_string()));
        // the answer streams line by line, placeholder links left out
        assert_eq!(
            contents(&seen),
            "<p>Hello world [cite: 1]</p>\n<p>Second</p>\n"
        );

        let resp = ans.finalize("4 Neon").unwrap();
        assert_eq!(resp.model, "4 Neon");
        assert_eq!(resp.text, "<p>Hello world </p><p>Second</p>\n");
        assert_eq!(resp.thinking_text, "Thinking step one\n\nStep two");
    }

    #[test]
    fn stream_log_stays_quiet_with_streaming_off_and_after_the_answer_starts() {
        let (cb, seen) = collector();
        let mut log = WebStreamLog::new(Some(cb), false);
        log.waiting();
        log.heartbeat();
        log.text("<p>a</p>");
        log.finish();
        assert!(seen.lock().unwrap().is_empty());

        let (cb, seen) = collector();
        let mut log = WebStreamLog::new(Some(cb), true);
        log.text("<p>a</p>");
        let before = seen.lock().unwrap().len();
        log.heartbeat();
        log.headline("late");
        log.summary("late");
        assert_eq!(seen.lock().unwrap().len(), before);
        // a rewritten answer logs only what follows
        log.text("<p>b</p>");
        log.text("<p>b</p><p>c</p>");
        log.finish();
        assert_eq!(contents(&seen), "<p>a</p>\n<p>c</p>\n");
    }

    #[test]
    fn card_answers_take_the_card_text() {
        let mut inner = vec![Value::Null; 32];
        let mut cand = vec![Value::Null; 23];
        cand[0] = json!("rc_1");
        cand[1] = json!([" http://googleusercontent.com/card_content/0 "]);
        cand[22] = json!(["<p>Card text</p>"]);
        inner[4] = json!([Value::Array(cand)]);
        let mut ans = WebAnswer::new(String::new(), None, None);
        ans.feed(&format!("{}\n", answer_frame(&Value::Array(inner))));
        ans.close();
        assert_eq!(ans.finalize("Auto").unwrap().text, "<p>Card text</p>");
    }

    #[test]
    fn placeholder_links_and_cite_markers_are_stripped() {
        assert_eq!(
            strip_placeholder_links("a\n\nhttp://googleusercontent.com/lmdx_content/1\nb"),
            "a\nb"
        );
        assert_eq!(
            strip_placeholder_links("see https://googleusercontent.com/image_collection/x-1 here"),
            "see  here"
        );
        assert_eq!(
            strip_placeholder_links("http://googleusercontent.com/card_content/0\nText"),
            "Text"
        );
        assert_eq!(
            strip_placeholder_links("\nhttp://googleusercontent.com/a/1\nText"),
            "\nText"
        );
        // real image hosts stay
        assert_eq!(
            strip_placeholder_links("https://lh3.googleusercontent.com/abc"),
            "https://lh3.googleusercontent.com/abc"
        );
        assert_eq!(
            clean_answer_text("A[cite_start] B [cite: 1, 2][cite_end]"),
            "A B "
        );
    }

    /// Answer frame of a drawn picture as the Gemini app sent it on 2026-12-24 (made-up address);
    /// `carded`: the later frames, where the entry sits under a map key.
    fn picture_frame(address: &str, carded: bool) -> String {
        let link = "http://googleusercontent.com/image_generation_content/0_1177";
        let entry = json!([[null, null, null, [null, 1, "watermarked_img_1.png", address]], [link, 0]]);
        let mut slot = vec![Value::Null; 8];
        if carded {
            slot[0] = json!({ "8": [[entry]] });
        } else {
            slot[7] = json!([[entry]]);
        }
        let mut cand = vec![Value::Null; 13];
        cand[0] = json!("rc_1");
        cand[1] = json!([format!("\n\n{link}")]);
        cand[12] = Value::Array(slot);
        answer_frame(&json!([null, ["c_1", "r_1"], null, null, [cand]]))
    }

    #[test]
    fn a_drawn_picture_is_read_from_the_answer() {
        let mut answer = WebAnswer::new(String::new(), None, None);
        let first = "https://lh3.googleusercontent.com/gg-dl/AAA";
        let last = "https://lh3.googleusercontent.com/gg-dl/BBB=s1024-rj";
        answer.feed(&recorded_response(&[picture_frame(first, false), picture_frame(last, true)]));
        answer.close();
        assert_eq!(answer.pictures.len(), 1);
        assert_eq!(answer.pictures[0].1, last);
        assert_eq!(full_size_url(last), "https://lh3.googleusercontent.com/gg-dl/BBB=s0");
        assert_eq!(full_size_url(first), "https://lh3.googleusercontent.com/gg-dl/AAA=s0");
        assert_eq!(answer.finalize("Auto").unwrap().text, ""); // the placeholder is no text
        // a picture somewhere else than Google's picture host is not opened
        let mut other = WebAnswer::new(String::new(), None, None);
        other.feed(&recorded_response(&[picture_frame("https://example.com/a.png", false)]));
        other.close();
        assert!(other.pictures.is_empty());
    }

    #[test]
    fn picture_requests_follow_the_output_mode_and_the_model_name() {
        let ask = |model: &str, settings: &[(&str, &str)]| {
            let req = CompletionRequest {
                provider_settings: settings.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
                ..Default::default()
            };
            media_output::wants_image_reply(&req, model)
        };
        assert!(!ask("auto", &[]));
        assert!(ask("auto", &[("image_output_mode", "1")]));
        assert!(ask("gemini-nano-banana-3", &[]));
        assert!(!ask("auto", &[("image_output_mode", "1"), ("force_vision", "1")]));
        assert!(!ask("gemini-nano-banana-3", &[("force_vision", "1")]));
        let models = known_web_models();
        assert_eq!(resolve_request_model(&models, "gemini-nano-banana-3", true).unwrap().name, "auto");
        assert!(resolve_request_model(&models, "gemini-nano-banana-3", false).is_err());
        assert!(resolve_request_model(&models, "gemini-9-xenon", true).is_err());
        assert_eq!(resolve_request_model(&models, "gemini-4-neon", true).unwrap().name, "gemini-4-neon");
    }

    #[test]
    fn a_prompt_may_be_only_a_picture() {
        let image = ImageAttachment { mime: "image/png".into(), data_b64: "AAAA".into() };
        let req = CompletionRequest { images: vec![image], ..Default::default() };
        assert_eq!(build_prompt(&req).unwrap(), "");
        assert!(build_prompt(&CompletionRequest::default()).is_err());
    }

    #[test]
    fn prompt_matches_authds_build_prompt() {
        let msg = |role: &str, content: &str| ChatMessage {
            role: role.into(),
            content: content.into(),
        };
        let mut req = CompletionRequest::default();
        req.messages = vec![msg("user", "  only text  ")];
        // one message: as it is, no header
        assert_eq!(build_prompt(&req).unwrap(), "  only text  ");

        req.system_prompt = "Translate.".into();
        req.messages = vec![
            msg("user", "prev"),
            msg("assistant", "done"),
            msg("user", "next"),
        ];
        assert_eq!(
            build_prompt(&req).unwrap(),
            "[system]\nTranslate.\n\n[user]\nprev\n\n[assistant]\ndone\n\n[user]\nnext"
        );

        // the same text twice is sent once; empty messages are left out
        req.messages = vec![msg("user", " Translate. "), msg("user", "")];
        assert_eq!(build_prompt(&req).unwrap(), "Translate.");

        req.system_prompt.clear();
        req.messages.clear();
        let err = build_prompt(&req).unwrap_err();
        assert_eq!(err.to_string(), "AuthGem cannot send an empty prompt.");
        assert_eq!(web_error_kind(&err), Some(WebErrorKind::Config));
    }

    #[test]
    fn maps_thinking_levels_to_gemini_app_codes() {
        let mut req = CompletionRequest::default();
        // thinking off (no level): Low, the app's lightest level
        assert_eq!(web_thinking_level(&req), "low");
        for (effort, level, code) in [
            ("minimal", "low", 1),
            ("low", "low", 1),
            ("medium", "medium", 4),
            ("high", "high", 2),
            ("xhigh", "high", 2),
            ("off", "low", 1),
        ] {
            req.reasoning_effort = Some(effort.into());
            assert_eq!(web_thinking_level(&req), level, "{effort}");
            assert_eq!(web_thinking_code(level), code);
        }
        req.reasoning_effort = Some("high".into());
        req.thinking_budget = Some(0);
        assert_eq!(web_thinking_level(&req), "low");
    }

    #[test]
    fn web_status_codes_and_error_kinds() {
        let auth = raise_for_web_status(403, "").unwrap_err();
        assert_eq!(web_error_kind(&auth), Some(WebErrorKind::Auth));
        assert_eq!(auth.to_string(), SESSION_ENDED);
        let limited = raise_for_web_status(429, "").unwrap_err();
        assert!(limited.to_string().starts_with("429 "));
        assert_eq!(authgem_error_retryable(&limited), Some(true));
        let bad = raise_for_web_status(400, "  oops  ").unwrap_err();
        assert_eq!(bad.to_string(), "400 Gemini app error: oops");
        // Python retries a 400 on this route
        assert_eq!(authgem_error_retryable(&bad), Some(true));
        assert!(raise_for_web_status(200, "").is_ok());

        // any other failure during a request is an api_error; route errors keep their kind
        let other = as_web_error(anyhow::anyhow!("Browser connection closed"));
        assert_eq!(web_error_kind(&other), Some(WebErrorKind::Api));
        let browser = as_web_error(web_error(WebErrorKind::Browser, BROWSER_IN_USE));
        assert_eq!(authgem_error_retryable(&browser), Some(false));
        assert_eq!(authgem_error_retryable(&anyhow::anyhow!("x")), None);
    }
}
