//! AuthDS (`authds/`): DeepSeek web chat through a dedicated, persistent Chrome/Edge profile.
//!
//! Ported from Python Glossarion's `authds_auth.py`. The login takes place on DeepSeek's own
//! site (including its Google login option); credentials never leave the browser profile. This
//! is a desktop web-session route, not the paid DeepSeek API. Every completion uses a new chat
//! and a fresh proof of work, made by DeepSeek's own proof worker inside the signed-in page.

use crate::adapter::{
    ChatMessage, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, StreamCallback,
    StreamDelta,
};
use crate::auth::browser::CdpClient;
use crate::auth::sign_in::{sign_in_once, SignInError, SignInText, SIGN_IN_WAIT};
use crate::auth::web_session::{
    self, error_kind, list_targets, truthy, Tab, WebBrowser, WebError, WebRoute,
};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const BASE_URL: &str = "https://chat.deepseek.com";
const POW_WORKER_URL: &str = "https://fe-static.deepseek.com/chat/static/76608.8f2a9fa413.js";
const NOT_LOADED: &str = "DeepSeek page did not finish loading. Check your connection and try again.";
const LOGIN_NOTICE: &str = "AuthDS: Sign in on the DeepSeek browser window. You can choose Continue with Google; Glossarion does not receive your Google password.";

const ROUTE: WebRoute = WebRoute {
    label: "AuthDS",
    binary_env: "AUTHDS_BROWSER_BINARY",
    profile_env: "AUTHDS_PROFILE_DIR",
    profile_name: "authds_browser",
    // Remote debugging sets navigator.webdriver, which makes DeepSeek's captcha always fail.
    extra_args: &["--disable-blink-features=AutomationControlled"],
};

static BROWSER: WebBrowser = WebBrowser::new(ROUTE);

/// A muted account fails every chat until DeepSeek lifts the mute: remembered for the session,
/// so later requests fail at once instead of opening DeepSeek again.
static MUTED: Mutex<Option<(Instant, String)>> = Mutex::new(None);

/// DeepSeek refused the saved session. Its token stays in the page's storage, so the next login
/// removes it first: otherwise the login would look done at once.
static SESSION_REFUSED: AtomicBool = AtomicBool::new(false);

fn login_needed() -> anyhow::Error {
    SignInError::Needed("Sign in required for provider 'authds' (select DeepSeek Login)".into()).into()
}

const READY: &str =
    "document.readyState !== 'loading' && location.origin === 'https://chat.deepseek.com'";

const TOKEN_PRESENT: &str = r##"(() => {
 if (location.origin !== 'https://chat.deepseek.com') return false;
 const raw = localStorage.getItem('userToken'); if (!raw) return false;
 try { const t = JSON.parse(raw); return !!(typeof t === 'string' ? t : t && t.value); }
 catch (_) { return !!raw; }
})()"##;

// Async work stays in the authenticated origin; polling drains a bounded chunk queue.
// The site-provided proof worker supplies its current hash implementation.
const START_SCRIPT: &str = r##"(() => {
 const cfg = __CONFIG__;
 const state = window.__glossarionDS = {chunks:[], done:false, error:null, status:0};
 const controller = new AbortController(); state.abort = () => controller.abort();
 (async () => {
  const raw = localStorage.getItem('userToken'); let token = raw;
  try {const t=JSON.parse(raw); token=typeof t==='string'?t:t.value;} catch (_) {}
  if (!token) { state.status=401; throw Error('Sign in again'); }
  const headers = {'authorization':'Bearer '+token,'content-type':'application/json',
   'x-client-platform':'web','x-client-version':'2.2.0','x-client-locale':'en_US',
   'x-client-bundle-id':'com.deepseek.chat'};
  async function post(path, body) {
   const r=await fetch(path,{method:'POST',headers,body:JSON.stringify(body),signal:controller.signal});
   state.status=r.status;
   if (!r.ok) throw Error('HTTP '+r.status);
   const j=await r.json();
   if(j.code!==0 || j.data?.biz_code!==0) {
    const detail=String(j.msg || '')+' '+String(j.data?.biz_msg || '');
    if(/login|token|unauthorized|expired|登录|令牌/i.test(detail)) state.status=401;
    throw Error('Request rejected by DeepSeek');
   }
   return j.data.biz_data;
  }
  // A muted account (DeepSeek's limit after too many requests) fails every chat: say so up front.
  try {
   const me=await fetch('/api/v0/users/current',{headers,signal:controller.signal});
   const chat=me.ok ? (await me.json()).data?.biz_data?.chat : null;
   if(chat && chat.is_muted){
    state.status=429;
    if(chat.mute_until) state.retryAfter=Math.max(60, Math.ceil(chat.mute_until - Date.now()/1000));
    const until=chat.mute_until ? new Date(chat.mute_until*1000).toLocaleString() : 'later';
    throw Error('DeepSeek has muted this account until '+until+' (too many requests). Try again then.');
   }
  } catch(e) { if(state.status===429 || e.name==='AbortError') throw e; }
  const target='/api/v0/chat/completion', uploadTarget='/api/v0/file/upload_file';
  let workerSource=null;
  // Each completion and each upload needs its own proof of work for its path.
  async function proofFor(path) {
   const {challenge}=await post('/api/v0/chat/create_pow_challenge',{target_path:path});
   if(workerSource===null){
    const workerResponse=await fetch(cfg.worker || cfg.fallbackWorker, {signal:controller.signal});
    if(!workerResponse.ok) throw Error('Proof worker unavailable; update AUTHDS_POW_WORKER_URL');
    workerSource=await workerResponse.text();
   }
   const workerURL=URL.createObjectURL(new Blob([workerSource],{type:'application/javascript'}));
   const worker=new Worker(workerURL);
   let answer;
   try { answer=await new Promise((resolve,reject)=>{
    const timer=setTimeout(()=>reject(Error('Proof timed out')),120000);
    controller.signal.addEventListener('abort',()=>{clearTimeout(timer);reject(Error('Cancelled'));},{once:true});
    worker.onerror=()=>{clearTimeout(timer);reject(Error('Proof worker failed'));};
    worker.onmessage=e=>{clearTimeout(timer);
     if(e.data?.type==='pow-answer' && e.data.answer) resolve(e.data.answer);
     else reject(Error('Invalid proof response'));};
    worker.postMessage({type:'pow-challenge',challenge:{...challenge,expireAt:challenge.expire_at}});
   }); } finally {worker.terminate();URL.revokeObjectURL(workerURL);}
   const proof={algorithm:answer.algorithm,challenge:answer.challenge,salt:answer.salt,
    answer:answer.answer,signature:answer.signature,target_path:path};
   let binary=''; for(const byte of new TextEncoder().encode(JSON.stringify(proof))) binary+=String.fromCharCode(byte);
   return btoa(binary);
  }
  const fileIds=[];
  const session=await post('/api/v0/chat_session/create',{});
  headers['x-ds-pow-response']=await proofFor(target);
  const response=await fetch(target,{method:'POST',headers,signal:controller.signal,body:JSON.stringify({
   chat_session_id:session.chat_session.id,parent_message_id:null,model_type:cfg.model,
   prompt:cfg.prompt,ref_file_ids:fileIds,thinking_enabled:cfg.thinking,search_enabled:false,action:null,preempt:false})});
  state.status=response.status;
  if(!response.ok) throw Error('HTTP '+response.status);
  const reader=response.body.getReader(), decoder=new TextDecoder();
  while(true){const {done,value}=await reader.read();if(done)break;
   state.chunks.push(decoder.decode(value,{stream:true}));
   while(state.chunks.length>32){await new Promise(r=>setTimeout(r,50));if(controller.signal.aborted)throw Error('Cancelled');}}
  state.chunks.push(decoder.decode());
 })().catch(e=>{state.error=e.message;}).finally(()=>{state.done=true;});
 return true;
})()"##;

const POLL: &str = "(() => {const s=window.__glossarionDS; if(!s) return null;\
 return {chunks:s.chunks.splice(0),done:s.done,error:s.error,status:s.status,retryAfter:s.retryAfter||null};})()";

const CLEAR_TOKEN: &str = "(() => {if (location.origin === 'https://chat.deepseek.com') {localStorage.removeItem('userToken'); location.reload();} return true;})()";
const LOGOUT_SCRIPT: &str = "(() => {if (location.origin === 'https://chat.deepseek.com') localStorage.removeItem('userToken'); return true;})()";

pub struct AuthDsAdapter {
    pub manifest: ProviderManifest,
}

/// Whether a DeepSeek session was seen in the browser profile. A hint only: the server is always
/// checked before a chapter is sent.
pub fn authds_has_session(manifest: &ProviderManifest) -> bool {
    web_session::has_marker(&ROUTE, manifest.auth_dir.as_deref())
}

/// `(model_type, thinking)` of an `authds/` model name.
pub fn resolve_model(model: &str) -> Result<(&'static str, bool)> {
    let lower = model.trim().to_ascii_lowercase();
    let name = lower.strip_prefix("authds/").unwrap_or(&lower).trim();
    match name {
        "flash" | "auto" | "deepseek-chat" => Ok(("default", false)),
        "pro" => Ok(("expert", false)),
        "flash-thinking" | "deepseek-reasoner" => Ok(("default", true)),
        "pro-thinking" => Ok(("expert", true)),
        _ => Err(WebError::new(
            "config_error",
            format!(
                "Unknown AuthDS model '{name}'. Choose flash, pro, flash-thinking, or pro-thinking."
            ),
        )
        .into()),
    }
}

/// One web-chat prompt from the chat messages, keeping each role as a `[role]` header. The same
/// text twice is sent once, and one message needs no header.
pub fn build_prompt(system_prompt: &str, messages: &[ChatMessage]) -> Result<String> {
    build_prompt_for("AuthDS", system_prompt, messages)
}

/// `build_prompt` for another web route (`label` names it in the empty-prompt error).
pub fn build_prompt_for(
    label: &str,
    system_prompt: &str,
    messages: &[ChatMessage],
) -> Result<String> {
    let mut parts: Vec<(String, String)> = Vec::new();
    let mut push = |role: &str, content: &str| {
        let trimmed = content.trim();
        if !content.is_empty()
            && !trimmed.is_empty()
            && !parts.iter().any(|(_, text)| text.trim() == trimmed)
        {
            parts.push((role.to_string(), content.to_string()));
        }
    };
    push("system", system_prompt);
    for message in messages {
        push(
            if message.role.trim().is_empty() {
                "user"
            } else {
                message.role.as_str()
            },
            &message.content,
        );
    }
    match parts.len() {
        0 => Err(WebError::new("config_error", format!("{label} cannot send an empty prompt.")).into()),
        1 => Ok(parts.remove(0).1),
        _ => Ok(parts
            .iter()
            .map(|(role, text)| format!("[{role}]\n{text}"))
            .collect::<Vec<_>>()
            .join("\n\n")),
    }
}

fn is_finished(value: &Value) -> bool {
    matches!(value.as_str(), Some("FINISHED") | Some("finished"))
}

/// Incremental SSE parser of DeepSeek's chat stream; thinking is never mistaken for translated
/// output.
#[derive(Default)]
pub struct StreamParser {
    buffer: String,
    fragments: BTreeMap<i64, Map<String, Value>>,
    path: String,
    operation: String,
    pub content: String,
    pub reasoning: String,
    pub tokens: Option<Value>,
    pub finished: bool,
}

/// What a `feed` added to the answer and to the thinking.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Fed {
    pub content: String,
    pub thinking: String,
}

fn parse_fragment_path(path: &str) -> Option<(i64, Option<&str>)> {
    let rest = path.strip_prefix("response/fragments/")?;
    let mut it = rest.splitn(2, '/');
    let index: i64 = it.next()?.parse().ok()?;
    match it.next() {
        None => Some((index, None)),
        Some("type") => Some((index, Some("type"))),
        Some("content") => Some((index, Some("content"))),
        Some(_) => None,
    }
}

impl StreamParser {
    pub fn new() -> Self {
        Self {
            operation: "SET".into(),
            ..Default::default()
        }
    }

    pub fn feed(&mut self, text: &str) -> Result<Fed> {
        self.buffer.push_str(text);
        self.buffer = self.buffer.replace("\r\n", "\n");
        while let Some(position) = self.buffer.find("\n\n") {
            let frame: String = self.buffer[..position].to_string();
            self.buffer.drain(..position + 2);
            let mut event = String::new();
            let mut values: Vec<&str> = Vec::new();
            for line in frame.lines() {
                if let Some(rest) = line.strip_prefix("event:") {
                    event = rest.trim().to_string();
                } else if let Some(rest) = line.strip_prefix("data:") {
                    values.push(rest.trim_start());
                }
            }
            let data = values.join("\n");
            if event == "close" || event == "finish" || data == "[DONE]" {
                self.finished = true;
                continue;
            }
            if data.is_empty() {
                continue;
            }
            let payload: Value = serde_json::from_str(&data)
                .map_err(|_| anyhow!("AuthDS returned an invalid stream frame."))?;
            let Some(object) = payload.as_object() else {
                return Err(anyhow!("AuthDS returned an invalid stream payload."));
            };
            let has_error = object.get("error").map(truthy).unwrap_or(false);
            let bad_code = object
                .get("code")
                .map(|code| code.as_f64().map(|n| n != 0.0).unwrap_or(truthy(code)))
                .unwrap_or(false);
            if event == "error" || has_error || bad_code {
                return Err(anyhow!(
                    "AuthDS rejected the chat request. Check your session or account limits."
                ));
            }
            if event == "ready" || event == "title" {
                continue;
            }
            if let Some(p) = object.get("p") {
                self.path = p
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| p.to_string())
                    .trim_matches('/')
                    .to_string();
                self.operation = "SET".into();
            }
            if let Some(o) = object.get("o") {
                self.operation = o.as_str().unwrap_or("SET").to_string();
            }
            let value = object.get("v").cloned().unwrap_or(Value::Null);
            if value.is_string()
                && !object.contains_key("p")
                && (self.path.is_empty() || self.path == "response/fragments")
            {
                // Older streams send an implicit append to the latest fragment.
                self.patch("response/fragments/-1/content", "APPEND", &value);
            } else {
                let (path, operation) = (self.path.clone(), self.operation.clone());
                self.patch(&path, &operation, &value);
            }
        }

        let previous_content = std::mem::take(&mut self.content);
        let previous_reasoning = std::mem::take(&mut self.reasoning);
        self.content = self.channel_text("RESPONSE");
        self.reasoning = self.channel_text("THINK");
        let mut fed = Fed::default();
        if self.reasoning.starts_with(&previous_reasoning) {
            fed.thinking = self.reasoning[previous_reasoning.len()..].to_string();
        }
        if self.content.starts_with(&previous_content) {
            fed.content = self.content[previous_content.len()..].to_string();
        }
        Ok(fed)
    }

    fn channel_text(&self, channel: &str) -> String {
        self.fragments
            .values()
            .filter(|fragment| fragment.get("type").and_then(|v| v.as_str()) == Some(channel))
            .filter_map(|fragment| fragment.get("content").and_then(|v| v.as_str()))
            .collect()
    }

    fn next_index(&self) -> i64 {
        self.fragments.keys().next_back().map(|k| k + 1).unwrap_or(0)
    }

    fn patch(&mut self, path: &str, operation: &str, value: &Value) {
        if operation == "BATCH" {
            if let Some(list) = value.as_array() {
                for patch in list {
                    let Some(object) = patch.as_object() else {
                        continue;
                    };
                    let Some(child) = object.get("p").and_then(|p| p.as_str()) else {
                        continue;
                    };
                    let joined = [path, child.trim_matches('/')]
                        .iter()
                        .filter(|part| !part.is_empty())
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("/");
                    let child_operation = object.get("o").and_then(|o| o.as_str()).unwrap_or("SET");
                    let child_value = object.get("v").cloned().unwrap_or(Value::Null);
                    self.patch(&joined, child_operation, &child_value);
                }
                return;
            }
        }

        let response: Option<&Value> = if value.is_object() {
            if path == "response" && value.get("response").is_none() {
                Some(value)
            } else {
                value.get("response")
            }
        } else {
            None
        };
        if let Some(response) = response.filter(|r| r.is_object()) {
            let fragments = response.get("fragments").cloned().unwrap_or(Value::Null);
            self.patch("response/fragments", "SET", &fragments);
            if let Some(usage) = response.get("accumulated_token_usage") {
                self.tokens = Some(usage.clone());
            }
            if response.get("status").map(is_finished).unwrap_or(false) {
                self.finished = true;
            }
        } else if path == "response/fragments" && value.is_array() {
            if operation == "SET" {
                self.fragments.clear();
            }
            let start = self.next_index();
            for (offset, fragment) in value.as_array().into_iter().flatten().enumerate() {
                if let Some(object) = fragment.as_object() {
                    self.fragments.insert(start + offset as i64, object.clone());
                }
            }
        } else if let Some((raw_index, field)) = parse_fragment_path(path) {
            let mut index = raw_index;
            if index < 0 {
                index += self.next_index();
            }
            if index < 0 {
                return;
            }
            match (field, value) {
                (None, Value::Object(object)) => {
                    self.fragments.insert(index, object.clone());
                }
                (Some(field), Value::String(text)) => {
                    let fragment = self.fragments.entry(index).or_default();
                    let mut next = text.clone();
                    if field == "content" && operation == "APPEND" {
                        let current = fragment.get(field).and_then(|v| v.as_str()).unwrap_or("");
                        next = format!("{current}{text}");
                    }
                    fragment.insert(field.to_string(), Value::String(next));
                }
                _ => {}
            }
        } else if path == "response/accumulated_token_usage" {
            self.tokens = Some(value.clone());
        } else if path == "response/status" && is_finished(value) {
            self.finished = true;
        }
    }
}

fn muted_message() -> Option<String> {
    let guard = MUTED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    guard
        .as_ref()
        .filter(|(until, _)| Instant::now() < *until)
        .map(|(_, message)| message.clone())
}

fn closed(error: &anyhow::Error) -> bool {
    let text = error.to_string().to_ascii_lowercase();
    text.contains("connection closed") || text.contains("connection reset")
}

async fn token_in(tab: &mut Tab) -> Result<bool> {
    Ok(truthy(&tab.eval(TOKEN_PRESENT).await?))
}

/// Whether the login is done: the page's token, or one in another DeepSeek tab or popup (the
/// login may return there).
async fn login_token_present(tab: &mut Tab) -> Result<bool> {
    match token_in(tab).await {
        Ok(true) => return Ok(true),
        Ok(false) => {}
        Err(error) => {
            if closed(&error) {
                return Err(error);
            }
        }
    }
    let targets = list_targets(tab.port).await.unwrap_or_default();
    for target in targets {
        if target.get("type").and_then(|v| v.as_str()) != Some("page") {
            continue;
        }
        if target.get("id").and_then(|v| v.as_str()) == Some(tab.target_id.as_str()) {
            continue;
        }
        let on_deepseek = target
            .get("url")
            .and_then(|v| v.as_str())
            .and_then(|url| url::Url::parse(url).ok())
            .map(|url| url.scheme() == "https" && url.host_str() == Some("chat.deepseek.com"))
            .unwrap_or(false);
        let Some(ws) = target.get("webSocketDebuggerUrl").and_then(|v| v.as_str()) else {
            continue;
        };
        if !on_deepseek {
            continue;
        }
        if let Ok(mut other) = CdpClient::connect(ws).await {
            let found = tokio::time::timeout(
                Duration::from_secs(8),
                other.evaluate(TOKEN_PRESENT, 5_000),
            )
            .await;
            if let Ok(Ok(value)) = found {
                if truthy(&value) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

async fn wait_login(tab: &mut Tab, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if login_token_present(tab).await? {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    Err(WebError::new(
        "auth_error",
        "AuthDS login timed out. Select DeepSeek Login and try again.",
    )
    .into())
}

/// The proof worker script DeepSeek's page runs, read from the browser's targets.
async fn discover_worker(port: u16) -> Option<String> {
    for target in list_targets(port).await.ok()? {
        let kind = target.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if kind != "worker" && kind != "shared_worker" {
            continue;
        }
        let Some(url) = target.get("url").and_then(|v| v.as_str()) else {
            continue;
        };
        let Ok(parsed) = url::Url::parse(url) else {
            continue;
        };
        if parsed.scheme() == "https"
            && matches!(
                parsed.host_str(),
                Some("chat.deepseek.com") | Some("fe-static.deepseek.com")
            )
            && parsed.path().starts_with("/chat/static/")
            && parsed.path().ends_with(".js")
        {
            return Some(url.to_string());
        }
    }
    None
}

struct Job<'a> {
    model_type: &'static str,
    thinking: bool,
    prompt: &'a str,
    timeout: Duration,
    on_delta: &'a Option<StreamCallback>,
}

fn status(on_delta: &Option<StreamCallback>, text: impl Into<String>) {
    if let Some(callback) = on_delta.as_ref() {
        callback(StreamDelta::Status(text.into()));
    }
}

impl AuthDsAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let (model_type, thinking) = resolve_model(&req.model)?;
        let prompt = build_prompt(&req.system_prompt, &req.messages)?;
        if let Some(message) = muted_message() {
            return Err(WebError::new("rate_limit", message).into());
        }
        let job = Job {
            model_type,
            thinking,
            prompt: &prompt,
            timeout: Duration::from_secs(req.read_timeout_secs.unwrap_or(600).max(300)),
            on_delta: &on_delta,
        };
        let auth_dir = self.manifest.auth_dir.as_deref();
        if !web_session::has_marker(&ROUTE, auth_dir) {
            return Err(login_needed());
        }
        let mut tab = BROWSER.open(false, BASE_URL, auth_dir).await?;
        let result = self.attempt(&mut tab, &job).await;
        tab.close().await;
        if result.as_ref().is_err_and(|error| error_kind(error) == Some("auth_error")) {
            web_session::set_marker(&ROUTE, auth_dir, false);
            SESSION_REFUSED.store(true, Ordering::SeqCst);
            status(&on_delta, "AuthDS: Session expired.");
            return Err(login_needed());
        }
        result
    }

    async fn attempt(&self, tab: &mut Tab, job: &Job<'_>) -> Result<CompletionResponse> {
        tab.wait_until(READY, Duration::from_secs(30), NOT_LOADED)
            .await?;
        // Wait for the saved session to load.
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline {
            if matches!(token_in(tab).await, Ok(true)) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        let result = self.run(tab, job).await;
        let _ = tab.eval("window.__glossarionDS?.abort()").await;
        result
    }

    async fn run(&self, tab: &mut Tab, job: &Job<'_>) -> Result<CompletionResponse> {
        let worker = match std::env::var("AUTHDS_POW_WORKER_URL")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
        {
            Some(url) => Some(url),
            None => discover_worker(tab.port).await,
        };
        let config = json!({
            "model": job.model_type,
            "thinking": job.thinking,
            "prompt": job.prompt,
            "images": [],
            "worker": worker,
            "fallbackWorker": POW_WORKER_URL,
        });
        status(
            job.on_delta,
            "🌐 AuthDS: sending the request through the DeepSeek web page…",
        );
        tab.eval(&START_SCRIPT.replace("__CONFIG__", &config.to_string()))
            .await?;
        let mut parser = StreamParser::new();
        let started = Instant::now();
        let deadline = started + job.timeout;
        let mut first = false;
        while Instant::now() < deadline {
            let state = tab.eval(POLL).await?;
            if state.is_null() {
                return Err(WebError::new(
                    "browser_error",
                    "AuthDS page was reloaded during translation.",
                )
                .into());
            }
            if let Some(message) = state
                .get("error")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                let http = state.get("status").and_then(|v| v.as_i64()).unwrap_or(0);
                let kind = WebError::kind_of_status(http);
                // No server bodies, tokens, or browser state are included in logs.
                let suffix = if matches!(http, 401 | 403 | 429) {
                    format!(" (HTTP {http})")
                } else {
                    String::new()
                };
                let text = format!("AuthDS: {message}{suffix}");
                if let Some(wait) = state.get("retryAfter").and_then(|v| v.as_f64()) {
                    let mut guard = MUTED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    *guard = Some((
                        Instant::now() + Duration::from_secs_f64(wait.max(60.0)),
                        text.clone(),
                    ));
                }
                return Err(WebError::new(kind, text).into());
            }
            for chunk in state
                .get("chunks")
                .and_then(|v| v.as_array())
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_str())
            {
                let fed = parser.feed(chunk)?;
                if !fed.thinking.is_empty() {
                    if let Some(callback) = job.on_delta.as_ref() {
                        callback(StreamDelta::Thinking(fed.thinking));
                    }
                }
                if !fed.content.is_empty() {
                    first = true;
                    if let Some(callback) = job.on_delta.as_ref() {
                        callback(StreamDelta::Content(fed.content));
                    }
                }
            }
            if state.get("done").map(truthy).unwrap_or(false) {
                let fed = parser.feed("\n\n")?;
                if !fed.content.is_empty() {
                    if let Some(callback) = job.on_delta.as_ref() {
                        callback(StreamDelta::Content(fed.content));
                    }
                }
                if !parser.finished {
                    return Err(WebError::new(
                        "api_error",
                        "AuthDS stream ended before its completion marker. Partial translation discarded.",
                    )
                    .into());
                }
                if parser.content.trim().is_empty() {
                    return Err(WebError::new(
                        "api_error",
                        "AuthDS returned an empty response: no answer text. Thinking text was excluded.",
                    )
                    .into());
                }
                return Ok(CompletionResponse {
                    text: parser.content.clone(),
                    thinking_text: parser.reasoning.clone(),
                    raw_text: parser.content.clone(),
                    model: format!("authds/{}", job.model_type),
                    output_tokens: parser.tokens.as_ref().and_then(|v| v.as_u64()),
                    finish_reason: Some("stop".into()),
                    ttft_ms: first.then(|| started.elapsed().as_millis() as u64),
                    was_streamed: true,
                    ..Default::default()
                });
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Err(WebError::new(
            "timeout",
            "AuthDS translation timed out; partial translation discarded.",
        )
        .into())
    }
}

#[async_trait]
impl ModelProvider for AuthDsAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_inner(req, None).await
    }

    async fn sign_in(&self, _req: &CompletionRequest, interactive: bool, on_delta: Option<StreamCallback>) -> Result<()> {
        let auth_dir = self.manifest.auth_dir.as_deref();
        let signed_in = || web_session::has_marker(&ROUTE, auth_dir);
        if signed_in() {
            return Ok(());
        }
        if !interactive {
            return Err(login_needed());
        }
        let text = SignInText {
            label: "AuthDS",
            account: 0,
            reason: if SESSION_REFUSED.load(Ordering::SeqCst) {
                "your saved DeepSeek session has expired"
            } else {
                "no DeepSeek account is signed in"
            },
            wait: SIGN_IN_WAIT,
        };
        let login = async {
            status(&on_delta, LOGIN_NOTICE);
            authds_login(&self.manifest).await.map(drop)
        };
        sign_in_once("authds", text, &on_delta, signed_in, login).await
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
        Ok(["flash", "pro", "flash-thinking", "pro-thinking"]
            .iter()
            .map(|name| ModelEntry {
                id: format!("authds/{name}"),
                provider: "authds".into(),
                polled: false,
            })
            .collect())
    }
}

/// Interactive DeepSeek login: a visible Chrome/Edge window on the route's profile, closed once
/// the site holds a session. Returns the account label.
pub async fn authds_login(manifest: &ProviderManifest) -> Result<String> {
    let auth_dir = manifest.auth_dir.as_deref();
    let mut tab = BROWSER.open(true, BASE_URL, auth_dir).await?;
    let result = async {
        tab.wait_until(READY, Duration::from_secs(30), NOT_LOADED)
            .await?;
        if SESSION_REFUSED.load(Ordering::SeqCst) {
            let _ = tab.eval(CLEAR_TOKEN).await;
            tokio::time::sleep(Duration::from_millis(800)).await;
            tab.wait_until(READY, Duration::from_secs(30), NOT_LOADED)
                .await?;
        }
        wait_login(&mut tab, SIGN_IN_WAIT).await
    }
    .await;
    tab.close().await;
    result?;
    SESSION_REFUSED.store(false, Ordering::SeqCst);
    web_session::set_marker(&ROUTE, auth_dir, true);
    Ok("DeepSeek".to_string())
}

/// Forget the saved DeepSeek session: drop the page token in the profile and the marker.
pub async fn authds_logout(manifest: &ProviderManifest) -> Result<()> {
    let auth_dir = manifest.auth_dir.as_deref();
    web_session::set_marker(&ROUTE, auth_dir, false);
    let mut tab = BROWSER.open(false, BASE_URL, auth_dir).await?;
    let result = async {
        tab.wait_until(READY, Duration::from_secs(30), NOT_LOADED)
            .await?;
        tab.eval(LOGOUT_SCRIPT).await?;
        Ok::<(), anyhow::Error>(())
    }
    .await;
    tab.close().await;
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sse(data: Value) -> String {
        format!("data: {data}\n\n")
    }

    #[test]
    fn resolves_the_documented_model_names() {
        assert_eq!(resolve_model("authds/flash").unwrap(), ("default", false));
        assert_eq!(resolve_model("auto").unwrap(), ("default", false));
        assert_eq!(resolve_model("authds/PRO").unwrap(), ("expert", false));
        assert_eq!(
            resolve_model("authds/flash-thinking").unwrap(),
            ("default", true)
        );
        assert_eq!(
            resolve_model("authds/pro-thinking").unwrap(),
            ("expert", true)
        );
        assert_eq!(
            resolve_model("deepseek-reasoner").unwrap(),
            ("default", true)
        );
        let error = resolve_model("authds/nope").unwrap_err();
        assert_eq!(error_kind(&error), Some("config_error"));
    }

    #[test]
    fn prompt_keeps_roles_and_drops_repeats() {
        let msg = |role: &str, content: &str| ChatMessage {
            role: role.into(),
            content: content.into(),
        };
        assert_eq!(build_prompt("", &[msg("user", "Hello")]).unwrap(), "Hello");
        assert_eq!(
            build_prompt("Be brief.", &[msg("user", "Hello")]).unwrap(),
            "[system]\nBe brief.\n\n[user]\nHello"
        );
        // The same text sent as system and as user goes out once.
        assert_eq!(
            build_prompt("Translate", &[msg("user", "Translate")]).unwrap(),
            "Translate"
        );
        assert!(build_prompt("", &[]).is_err());
    }

    #[test]
    fn parser_separates_thinking_from_the_answer() {
        let mut parser = StreamParser::new();
        let first = sse(json!({"v": {"response": {"fragments": [
            {"type": "THINK", "content": "hmm"}], "status": "WIP"}}}));
        let fed = parser.feed(&first).unwrap();
        assert_eq!(fed.thinking, "hmm");
        assert_eq!(fed.content, "");

        let second = sse(json!({"p": "response/fragments", "o": "APPEND", "v": [
            {"type": "RESPONSE", "content": "Hel"}]}));
        let fed = parser.feed(&second).unwrap();
        assert_eq!(fed.content, "Hel");

        // An implicit append goes to the latest fragment.
        let third = sse(json!({"v": "lo"}));
        let fed = parser.feed(&third).unwrap();
        assert_eq!(fed.content, "lo");

        let last = format!(
            "{}event: finish\ndata: {{}}\n\n",
            sse(json!({"p": "response/status", "o": "SET", "v": "FINISHED"}))
        );
        parser.feed(&last).unwrap();
        assert!(parser.finished);
        assert_eq!(parser.content, "Hello");
        assert_eq!(parser.reasoning, "hmm");
    }

    #[test]
    fn parser_applies_batches_and_rejects_error_frames() {
        let mut parser = StreamParser::new();
        let batch = sse(json!({"p": "response", "o": "BATCH", "v": [
            {"p": "fragments", "o": "SET", "v": [{"type": "RESPONSE", "content": "Hi"}]},
            {"p": "accumulated_token_usage", "v": 7}
        ]}));
        let fed = parser.feed(&batch).unwrap();
        assert_eq!(fed.content, "Hi");
        assert_eq!(parser.tokens, Some(json!(7)));

        let mut failing = StreamParser::new();
        let error = failing.feed(&sse(json!({"code": 40003}))).unwrap_err();
        assert!(error.to_string().contains("rejected the chat request"));
        assert!(StreamParser::new().feed("data: {oops\n\n").is_err());
    }

    #[test]
    fn fragment_paths_parse() {
        assert_eq!(parse_fragment_path("response/fragments/-1/content"), Some((-1, Some("content"))));
        assert_eq!(parse_fragment_path("response/fragments/2"), Some((2, None)));
        assert_eq!(parse_fragment_path("response/fragments/2/other"), None);
        assert_eq!(parse_fragment_path("response/status"), None);
    }
}
