//! AuthChatGPT (`authchatgpt/`): the ChatGPT web chat (chatgpt.com) in a headless browser tab.
//!
//! Ported from Python Glossarion's `authchatgpt_auth.py`. It works without an account:
//! chatgpt.com answers logged-out visitors. The ChatGPT login is optional and is the same one
//! `authgpt/` uses (`authgpt_tokens.json`): when it is present the page's backend calls carry
//! that OAuth access token, so the chat runs on the user's account and plan. The page itself
//! produces the anti-abuse proofs for every request; Glossarion only replaces the prompt, the
//! model and the thinking effort of the request the page sends, and reads the streamed answer.
//!
//! Models are named like chatgpt.com's own picker: `authchatgpt/<version>-<effort>`, for example
//! `gpt-6-instant`, `gpt-6-medium` or `gpt-6-pro`. `auto` and plain chatgpt.com slugs work too.
//! Every completion opens a new tab and a new chat; logged-in chats are temporary chats.

use crate::adapter::{
    CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, StreamCallback, StreamDelta,
};
use crate::adapter_authds::build_prompt_for;
use crate::auth::token_store::{self, decode_jwt_payload};
use crate::auth::web_session::{error_kind, truthy, Tab, WebBrowser, WebError, WebRoute};
use crate::auth::ensure_access_token;
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const BASE_URL: &str = "https://chatgpt.com";
const CHAT_URL: &str = "https://chatgpt.com/?oauth_return_surface=classic";
const DEFAULT_MODEL: &str = "auto";
const NOT_LOADED: &str = "ChatGPT page did not finish loading. Check your connection and try again.";
const HANDOFF_POLL_SECONDS: u64 = 10;

const ROUTE: WebRoute = WebRoute {
    label: "AuthChatGPT",
    binary_env: "AUTHCHATGPT_BROWSER_BINARY",
    profile_env: "AUTHCHATGPT_PROFILE_DIR",
    profile_name: "authchatgpt_browser",
    extra_args: &[
        "--disable-blink-features=AutomationControlled",
        "--window-size=1400,1000",
    ],
};

static BROWSER: WebBrowser = WebBrowser::new(ROUTE);

const READY: &str = "location.origin === 'https://chatgpt.com' && !!window.__glossarionGPT && !!document.querySelector('#prompt-textarea')";
const CHALLENGE: &str = "document.title === 'Just a moment...'";

// chatgpt.com serves logged-out visitors a different web app whose requests cannot carry the
// OAuth token; any session cookie makes it serve the regular app (still logged out until the
// token is added to its backend calls).
fn app_cookie() -> Value {
    json!({"name": "__Secure-next-auth.session-token", "value": "glossarion",
           "url": format!("{BASE_URL}/"), "httpOnly": true, "secure": true})
}

// ---------------------------------------------------------------------------
// Page scripts
// ---------------------------------------------------------------------------

// Logged in, every backend call goes to the account API with the token; the conversation
// request gets Glossarion's prompt, model and thinking effort, and its streams (the reply may
// continue on /resume) are copied into a queue that is drained. The picker catalog
// (window.__glossarionGPT.loadCatalog) maps picker names to a model slug and an effort.
const HOOK_SCRIPT: &str = r##"((window) => {
 if (window.__glossarionGPT) return;
 const cfg = __CONFIG__;
 const state = window.__glossarionGPT = {chunks:[], requested:false, streams:0, open:0, closedAt:0, status:0,
  error:null, kind:null, sentinel:0, resolved:null, catalog:null, catalogError:null};
 const nativeFetch = window.fetch;
 const backend = /^\/backend-(anon|api)\//, conversation = /^\/backend-(anon|api)\/f\/conversation(\/resume)?$/;
 const norm = s => String(s || '').toLowerCase().trim().replace(/[^a-z0-9.]+/g, '-').replace(/^-+|-+$/g, '');
 let catalogPromise = null;
 // A handed-off answer (Pro runs as a background task) is read from the conversation itself,
 // as chatgpt.com's own poller does, when no stream delivers it.
 state.poll = () => {
  if (state.polling) return false;
  const failed = how => { state.pollFailures = (state.pollFailures || 0) + 1; state.pollFailure = how; };
  if (!state.conversationId) { failed('no conversation'); return false; }
  state.polling = true;
  (async () => {
   try {
    const base = cfg.token ? '/backend-api' : '/backend-anon';
    const init = {credentials:'include', headers: cfg.token ? {authorization:'Bearer ' + cfg.token} : {}};
    const response = await nativeFetch.call(window, base + '/conversation/' + state.conversationId, init);
    state.pollStatus = response.status;
    if (!response.ok) { failed('HTTP ' + response.status); return; }
    const data = await response.json();
    state.pollFailures = 0;
    state.pollFailure = null;
    // the answer is the visible message; hidden ones are its segments (see StreamParser)
    let best = null, bestHidden = null;
    for (const node of Object.values(data.mapping || {})) {
     const m = node && node.message, c = (m && m.content) || {};
     if (!m || !m.author || m.author.role !== 'assistant' || c.content_type !== 'text') continue;
     if ((m.recipient || 'all') !== 'all' || !(m.channel == null || m.channel === 'final')) continue;
     if (m.status !== 'finished_successfully' || m.end_turn === false) continue;
     const hidden = !!(m.metadata && m.metadata.is_visually_hidden_from_conversation);
     if (hidden ? (!bestHidden || (m.create_time || 0) >= (bestHidden.create_time || 0))
                : (!best || (m.create_time || 0) >= (best.create_time || 0))) {
      if (hidden) bestHidden = m; else best = m;
     }
    }
    best = best || bestHidden;
    if (best) state.final = {text:(best.content.parts || []).filter(p => typeof p === 'string').join(''),
     model:(best.metadata || {}).resolved_model_slug || (best.metadata || {}).model_slug || null};
   } catch (e) {
    state.pollError = String(e && e.message || e);
    failed(e && e.name === 'SyntaxError' ? 'unreadable answer' : 'network error');
   }
   finally { state.polling = false; }
  })();
  return true;
 };
 state.loadCatalog = () => catalogPromise || (catalogPromise = (async () => {
  const path = (cfg.token ? '/backend-api' : '/backend-anon') + '/models?iim=false&is_gizmo=false&supports_model_picker_upgrade_presets=true';
  const response = await nativeFetch.call(window, path, {credentials:'include',
   headers: cfg.token ? {authorization:'Bearer ' + cfg.token} : {}});
  if (!response.ok) throw Error('HTTP ' + response.status);
  const data = await response.json(), names = {}, locked = {};
  for (const version of data.versions || []) {
   if (version.enabled === false) continue;
   let label = norm(version.display_text_for_intelligence || version.id);
   if (!label || label === 'auto') continue;
   if (!label.startsWith('gpt')) label = 'gpt-' + label;
   for (const preset of version.intelligence_presets || []) {
    const name = label + '-' + norm(preset.title || preset.selected_display_title);
    const into = preset.preset_type === 'available' ? names : locked;
    if (!(name in into)) into[name] = {model:preset.model_slug, effort:preset.thinking_effort || null,
     title:((version.display_text_for_intelligence || version.id) + ' ' + (preset.title || '')).trim()};
   }
  }
  return state.catalog = {names, locked, slugs:(data.models || []).map(m => m.slug)};
 })().catch(e => { state.catalogError = String(e && e.message || e); catalogPromise = null; return null; }));
 async function resolve(name) {
  const catalog = await state.loadCatalog();
  if (!catalog) return {model:name, effort:null, title:name};  // picker unavailable: a plain slug
  if (catalog.names[name]) return catalog.names[name];
  if (name === 'auto' || catalog.slugs.includes(name)) return {model:name, effort:null, title:name};
  if (catalog.locked[name]) return {error:name + ' is not included in ' + (cfg.token ? 'this ChatGPT plan' : 'logged-out ChatGPT') + '.'};
  return {error:'Unknown model ' + name + (cfg.token ? '' : ' for logged-out ChatGPT (log in with ChatGPT Login for more models)')
   + '. Available: ' + Object.keys(catalog.names).concat('auto').join(', ')};
 }
 function install(win) {
  if (win.__glossarionHooked) return;
  win.__glossarionHooked = true;
  const nativeFetch = win.fetch, Request = win.Request, Headers = win.Headers, Response = win.Response,
   URL = win.URL, location = win.location;
  win.fetch = async function(input, init) {
  // Building a Request from a Request consumes its body: inspect first, rebuild only to rewrite.
  const url = new URL(input instanceof Request ? input.url : String(input), location.href);
  if (url.origin !== location.origin || !backend.test(url.pathname)) return nativeFetch.call(this, input, init);
  const method = ((init && init.method) || (input instanceof Request ? input.method : 'GET')).toUpperCase();
  const isConversation = method === 'POST' && conversation.test(url.pathname);
  if (!cfg.token && !isConversation) return nativeFetch.call(this, input, init);
  const request = new Request(input, init), headers = new Headers(request.headers);
  if (cfg.token) {
   url.pathname = url.pathname.replace(/^\/backend-anon\//, '/backend-api/');
   headers.set('authorization', 'Bearer ' + cfg.token);
  }
  let body = ['GET', 'HEAD'].includes(request.method) ? undefined : await request.clone().arrayBuffer();
  if (isConversation && !url.pathname.endsWith('/resume')) {
   // One chat turn per page: a repeated Send never becomes a second request.
   if (state.requested) return new Response(null, {status:409});
   state.requested = true;
   const pick = await resolve(cfg.model);
   if (pick.error) { state.error = pick.error; state.kind = 'config_error'; return new Response(null, {status:400}); }
   state.resolved = pick;
   const payload = JSON.parse(new TextDecoder().decode(body));
   const last = payload.messages[payload.messages.length - 1];
   last.content = {content_type:'text', parts:[cfg.prompt]};
   payload.model = pick.model;
   if (pick.effort) payload.thinking_effort = pick.effort; else delete payload.thinking_effort;
   if (cfg.temporary) payload.history_and_training_disabled = true;
   body = JSON.stringify(payload);
  }
  const response = await nativeFetch.call(this, url.toString(), {method:request.method, headers, body,
   signal:request.signal, credentials:'include', cache:request.cache, redirect:request.redirect,
   referrer:request.referrer, referrerPolicy:request.referrerPolicy});
  if (/\/sentinel\/chat-requirements/.test(url.pathname) && !response.ok) state.sentinel = response.status;
  if (!isConversation) return response;
  state.status = response.status;
  if (!response.ok || !response.body) {
   let detail = '';
   try { const j = await response.clone().json(); detail = typeof j.detail === 'string' ? j.detail : (j.detail && j.detail.message) || ''; } catch (_) {}
   state.error = ('HTTP ' + response.status + (detail ? ': ' + detail : '')).slice(0, 300);
   return response;
  }
  const [page, copy] = response.body.tee();
  state.streams += 1; state.open += 1;
  (async () => {
   const reader = copy.getReader(), decoder = new TextDecoder();
   try { while (true) { const {done, value} = await reader.read(); if (done) break;
          const text = decoder.decode(value, {stream:true}), id = /"conversation_id":"([0-9a-f-]{36})"/.exec(text);
          if (id) state.conversationId = id[1];
          state.chunks.push(text); }
         state.chunks.push(decoder.decode() + '\n\n'); }
   catch (_) { state.chunks.push('\n\n'); }
   finally { state.open -= 1; state.closedAt = Date.now(); }
  })();
  return new Response(page, {status:response.status, statusText:response.statusText, headers:response.headers});
  };
 }
 install(window);
 // The page's sentinel iframe (anti-abuse proofs) sends its own requests, which must carry the
 // same login. A same-origin iframe keeps its first (about:blank) window when its page loads,
 // so hooking it on insertion runs the hook before the iframe's own scripts.
 state.watch = () => {
  if (!window.MutationObserver || !window.document) return false;
  if (state.watched === window.document) return true;
  state.watched = window.document;
  new window.MutationObserver(records => {
   for (const record of records) for (const node of record.addedNodes) {
    const frames = node.tagName === 'IFRAME' ? [node] : (node.querySelectorAll ? [...node.querySelectorAll('iframe')] : []);
    for (const frame of frames) { try { if (frame.contentWindow) install(frame.contentWindow); } catch (_) {} }
   }
  }).observe(window.document, {childList:true, subtree:true});
  return true;
 };
 state.watch();
})(window)"##;

const POLL: &str = "(() => {const s = window.__glossarionGPT; if (!s) return null; const now = Date.now();\
 return {chunks:s.chunks.splice(0), streams:s.streams, open:s.open, idle:s.closedAt ? now - s.closedAt : 0,\
 status:s.status, error:s.error, kind:s.kind, sentinel:s.sentinel, resolved:s.resolved, final:s.final || null};})()";
const POLL_ANSWER: &str = "(() => window.__glossarionGPT.poll())()";
const COMPOSER: &str = "(() => {const c = document.querySelector('#prompt-textarea'), b = document.querySelector('[data-testid=\"send-button\"]');\
 return {text: c ? c.innerText.trim() : null, send: !!b && !b.disabled,\
 requested: !!(window.__glossarionGPT && (window.__glossarionGPT.requested || window.__glossarionGPT.sentinel))};})()";
// Plain DOM typing (no DevTools input).
const TYPE: &str = "(() => {const c = document.querySelector('#prompt-textarea'); if (!c) return false; c.focus();\
 return document.execCommand('insertText', false, '.');})()";
const SEND: &str = "(() => {const b = document.querySelector('[data-testid=\"send-button\"]'); if (b) b.click(); return true;})()";
const LOAD_CATALOG: &str = "(() => {window.__glossarionGPT.loadCatalog(); return true;})()";
const CATALOG: &str = "(() => {const s = window.__glossarionGPT; return s ? {catalog: s.catalog && {names: s.catalog.names},\
 error: s.catalogError} : null;})()";

// ---------------------------------------------------------------------------
// Model names, reply markup
// ---------------------------------------------------------------------------

/// The picker name of `authchatgpt/<name>` (`auto` when empty); the page resolves it.
pub fn resolve_model(model: &str) -> Result<String> {
    let trimmed = model.trim();
    let name = match trimmed.get(..12) {
        Some(head) if head.eq_ignore_ascii_case("authchatgpt/") => &trimmed[12..],
        _ => trimmed,
    }
    .trim()
    .to_ascii_lowercase();
    if name.is_empty() {
        return Ok(DEFAULT_MODEL.to_string());
    }
    let valid = {
        let mut chars = name.chars();
        chars
            .next()
            .map(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            .unwrap_or(false)
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'))
    };
    if !valid {
        return Err(WebError::new(
            "config_error",
            format!(
                "Unknown AuthChatGPT model '{name}'. Use a name from chatgpt.com's picker such as gpt-6-instant, gpt-6-medium or gpt-6-pro, or auto."
            ),
        )
        .into());
    }
    Ok(name)
}

fn code_open() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"<CodeBlock(?:\s+language="([^"]*)")?[^>]*>\n?"#).unwrap())
}

fn code_close() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\n?</CodeBlock>").unwrap())
}

/// chatgpt.com's reply markup back to the model's markdown: `<escape>` wraps raw HTML and
/// `<CodeBlock language="x">` is a fenced code block.
pub fn clean_markup(text: &str) -> String {
    let opened = code_open().replace_all(text, |caps: &regex::Captures| {
        format!("```{}\n", caps.get(1).map(|m| m.as_str()).unwrap_or(""))
    });
    let closed = code_close().replace_all(&opened, "\n```");
    closed.replace("<escape>", "").replace("</escape>", "")
}

fn thought_text(thought: &Value) -> String {
    match thought {
        Value::String(s) => s.clone(),
        Value::Object(map) => {
            let get = |key: &str| {
                map.get(key)
                    .map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))
                    .filter(|v| v != "null")
                    .unwrap_or_default()
                    .trim()
                    .to_string()
            };
            let (summary, content) = (get("summary"), get("content"));
            let parts: Vec<String> = [
                if summary.is_empty() {
                    String::new()
                } else {
                    format!("**{summary}**")
                },
                content,
            ]
            .into_iter()
            .filter(|p| !p.is_empty())
            .collect();
            format!("{}\n\n", parts.join("\n"))
        }
        _ => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Stream parser
// ---------------------------------------------------------------------------

/// What one `feed` added: the answer text and the thinking text.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Fed {
    pub content: String,
    pub thinking: String,
}

/// Incremental parser of chatgpt.com's conversation stream (SSE, delta encoding v1).
///
/// Only the assistant's visible text message is the answer; reasoning summaries, tool calls and
/// system messages are kept out of it. A frame's `c` is the index of the message it changes
/// (frames without one keep the last). Thinking models write one answer as several messages at
/// once: hidden segments, each with one stretch of the text, and the visible message that gets
/// the whole text.
#[derive(Default)]
pub struct StreamParser {
    buffer: String,
    arena: Vec<Value>,
    message: Option<usize>,
    messages: HashMap<i64, usize>,
    index: Option<i64>,
    answer: Option<usize>,
    segments: Vec<usize>,
    streamed: String,
    path: Option<String>,
    operation: Option<String>,
    pub reasoning: String,
    reasoning_streamed: usize,
    pub finished: bool,
    pub error: Option<String>,
    pub model: Option<String>,
    /// A long (Pro) answer runs as a background task: the first stream hands off and ends.
    pub handoff: bool,
}

fn text_of(message: &Value) -> String {
    message
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
        .map(|parts| parts.iter().filter_map(|p| p.as_str()).collect())
        .unwrap_or_default()
}

fn is_hidden(message: &Value) -> bool {
    message
        .get("metadata")
        .and_then(|m| m.get("is_visually_hidden_from_conversation"))
        .map(truthy)
        .unwrap_or(false)
}

fn is_visible(message: &Value, hidden_ok: bool) -> bool {
    let Some(content) = message.get("content").filter(|c| c.is_object()) else {
        return false;
    };
    let role = message
        .get("author")
        .and_then(|a| a.get("role"))
        .and_then(|r| r.as_str());
    let recipient_ok = match message.get("recipient") {
        None => true,
        Some(v) => v.as_str() == Some("all"),
    };
    let channel_ok = match message.get("channel") {
        None | Some(Value::Null) => true,
        Some(v) => v.as_str() == Some("final"),
    };
    role == Some("assistant")
        && content.get("content_type").and_then(|c| c.as_str()) == Some("text")
        && recipient_ok
        && channel_ok
        && (hidden_ok || !is_hidden(message))
}

impl StreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn raw_content(&self) -> String {
        if let Some(i) = self.answer {
            return text_of(&self.arena[i]);
        }
        self.segments
            .iter()
            .map(|&i| &self.arena[i])
            .filter(|m| is_visible(m, true))
            .map(text_of)
            .collect()
    }

    pub fn content(&self) -> String {
        clean_markup(&self.raw_content())
    }

    /// Parse `text`; returns what the answer and the thinking gained.
    pub fn feed(&mut self, text: &str) -> Result<Fed> {
        self.buffer.push_str(text);
        self.buffer = self.buffer.replace("\r\n", "\n");
        while let Some(position) = self.buffer.find("\n\n") {
            let frame: String = self.buffer[..position].to_string();
            self.buffer.drain(..position + 2);
            if frame.starts_with("event: delta_encoding") {
                self.handoff = false; // a new stream of the turn
            }
            let data: String = frame
                .lines()
                .filter_map(|line| line.strip_prefix("data:"))
                .map(|rest| rest.trim_start())
                .collect::<Vec<_>>()
                .join("\n");
            if data.is_empty() {
                continue;
            }
            if data == "[DONE]" {
                self.finished = !self.handoff;
                continue;
            }
            let payload: Value = serde_json::from_str(&data)
                .map_err(|_| anyhow!("AuthChatGPT returned an invalid stream frame."))?;
            if payload.is_object() {
                self.event(&payload);
            }
        }
        // What the answer gained. An answer that is not a continuation of what was returned
        // (another message took over) is returned from its current length on.
        let text = self.raw_content();
        let added = if text.starts_with(&self.streamed) {
            text[self.streamed.len()..].to_string()
        } else {
            String::new()
        };
        self.streamed = text;
        let thinking = self.reasoning[self.reasoning_streamed..].to_string();
        self.reasoning_streamed = self.reasoning.len();
        Ok(Fed {
            content: clean_markup(&added),
            thinking,
        })
    }

    fn event(&mut self, payload: &Value) {
        let kind = payload.get("type").and_then(|v| v.as_str());
        if kind == Some("stream_handoff") {
            self.handoff = true;
            return;
        }
        if kind == Some("message_stream_complete") {
            self.finished = !self.handoff;
            return;
        }
        if let Some(error) = payload.get("error").filter(|e| truthy(e)) {
            self.error = Some(match error {
                Value::String(s) => s.clone(),
                Value::Object(map) => map
                    .get("message")
                    .and_then(|m| m.as_str())
                    .filter(|m| !m.is_empty())
                    .unwrap_or("error")
                    .to_string(),
                _ => "error".to_string(),
            });
            return;
        }
        if payload.get("type").is_some() && payload.get("v").is_none() {
            return; // markers, metadata, resume tokens
        }
        if let Some(c) = payload.get("c") {
            self.index = c.as_i64();
            if let Some(i) = self.index.and_then(|i| self.messages.get(&i).copied()) {
                self.message = Some(i);
            }
        }
        let value = payload.get("v").cloned().unwrap_or(Value::Null);
        if let Some(message) = value.get("message").filter(|m| m.is_object()) {
            self.start(message.clone());
            return;
        }
        if let Some(p) = payload.get("p") {
            self.path = p.as_str().map(str::to_string);
            if let Some(o) = payload.get("o") {
                self.operation = o.as_str().map(str::to_string);
            }
        } else if let Some(o) = payload.get("o") {
            self.operation = o.as_str().map(str::to_string);
        }
        let is_patch = value
            .as_array()
            .map(|list| {
                !list.is_empty()
                    && list
                        .iter()
                        .all(|v| v.is_object() && v.get("p").is_some())
            })
            .unwrap_or(false);
        let patch_op = payload.get("o").and_then(|o| o.as_str()) == Some("patch");
        if value.is_array() && (patch_op || (payload.get("p").is_none() && is_patch)) {
            for patch in value.as_array().into_iter().flatten() {
                if patch.is_object() && patch.get("p").is_some() {
                    let path = patch.get("p").and_then(|p| p.as_str()).unwrap_or("").to_string();
                    let operation = patch
                        .get("o")
                        .and_then(|o| o.as_str())
                        .unwrap_or("replace")
                        .to_string();
                    self.path = Some(path.clone());
                    self.operation = Some(operation.clone());
                    self.apply(&path, &operation, patch.get("v").unwrap_or(&Value::Null));
                }
            }
        } else if let Some(path) = self.path.clone() {
            let operation = self.operation.clone().unwrap_or_else(|| "append".into());
            self.apply(&path, &operation, &value);
        }
    }

    fn start(&mut self, mut message: Value) {
        let visible = is_visible(&message, true);
        if visible {
            if let Some(object) = message.as_object_mut() {
                let content = object.entry("content").or_insert_with(|| json!({}));
                if let Some(content) = content.as_object_mut() {
                    content.entry("parts").or_insert_with(|| json!([""]));
                }
            }
        }
        let metadata = message.get("metadata").cloned().unwrap_or(Value::Null);
        for key in ["resolved_model_slug", "model_slug"] {
            if let Some(slug) = metadata.get(key).and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
                self.model = Some(slug.to_string());
                break;
            }
        }
        let content_type = message
            .get("content")
            .and_then(|c| c.get("content_type"))
            .and_then(|c| c.as_str())
            .map(str::to_string);
        let thoughts = message.get("content").and_then(|c| c.get("thoughts")).cloned();
        let recap = message
            .get("content")
            .and_then(|c| c.get("content"))
            .and_then(|c| c.as_str())
            .filter(|c| !c.is_empty())
            .unwrap_or("Finished reasoning")
            .to_string();
        let hidden = is_hidden(&message);

        let position = self.arena.len();
        self.arena.push(message);
        self.message = Some(position);
        if let Some(index) = self.index {
            self.messages.insert(index, position);
        }
        self.path = None;
        self.operation = None;
        if visible {
            if hidden {
                self.segments.push(position);
            } else {
                self.answer = Some(position);
            }
            return;
        }
        match content_type.as_deref() {
            Some("thoughts") => {
                if let Some(list) = thoughts.as_ref().and_then(|t| t.as_array()) {
                    self.add_thoughts(list);
                }
            }
            Some("reasoning_recap") => {
                self.reasoning.push_str(&format!("({recap})\n"));
            }
            _ => {}
        }
    }

    fn add_thoughts(&mut self, thoughts: &[Value]) {
        for thought in thoughts {
            let text = thought_text(thought);
            if !text.is_empty() {
                self.reasoning.push_str(&text);
            }
        }
    }

    fn apply(&mut self, path: &str, operation: &str, value: &Value) {
        let Some(mi) = self.message else {
            return;
        };
        if !path.starts_with("/message") {
            return;
        }
        let keys: Vec<&str> = path.split('/').skip(2).filter(|k| !k.is_empty()).collect();
        let Some((last, parents)) = keys.split_last() else {
            return;
        };
        let mut thoughts_to_add: Option<Vec<Value>> = None;
        {
            let mut node: &mut Value = &mut self.arena[mi];
            for key in parents {
                node = match node {
                    Value::Array(list) => {
                        let Ok(i) = key.parse::<usize>() else {
                            return;
                        };
                        if i >= list.len() {
                            return;
                        }
                        &mut list[i]
                    }
                    Value::Object(map) => map
                        .entry((*key).to_string())
                        .or_insert_with(|| Value::Object(Map::new())),
                    _ => return,
                };
            }
            match node {
                Value::Array(list) => {
                    let Ok(index) = last.parse::<usize>() else {
                        return;
                    };
                    while list.len() <= index {
                        list.push(Value::String(String::new()));
                    }
                    if !matches!(operation, "append" | "replace" | "add") {
                        return;
                    }
                    let current = list[index].clone();
                    list[index] = merged(&current, operation, value);
                }
                Value::Object(map) => {
                    if operation == "remove" {
                        // e.g. the hidden flag of an answer that becomes the visible one
                        map.remove(*last);
                    } else if matches!(operation, "append" | "replace" | "add") {
                        let current = map.get(*last).cloned().unwrap_or(Value::Null);
                        map.insert((*last).to_string(), merged(&current, operation, value));
                    } else {
                        return;
                    }
                }
                _ => return,
            }
            if keys.as_slice() == ["content", "thoughts"] && operation == "append" {
                thoughts_to_add = Some(match value {
                    Value::Array(list) => list.clone(),
                    other => vec![other.clone()],
                });
            }
        }
        if let Some(list) = thoughts_to_add {
            self.add_thoughts(&list);
            return;
        }
        if is_visible(&self.arena[mi], false) {
            self.answer = Some(mi);
        } else if operation == "append"
            && keys.contains(&"thoughts")
            && value.as_str().map(|s| !s.is_empty()).unwrap_or(false)
        {
            self.reasoning.push_str(value.as_str().unwrap_or(""));
        }
    }
}

/// The new value of a patched node.
fn merged(current: &Value, operation: &str, value: &Value) -> Value {
    if operation != "append" {
        return value.clone();
    }
    match (current, value) {
        (Value::String(a), Value::String(b)) => Value::String(format!("{a}{b}")),
        (Value::Array(a), Value::Array(b)) => Value::Array(a.iter().chain(b.iter()).cloned().collect()),
        (Value::Array(a), other) => Value::Array(a.iter().cloned().chain([other.clone()]).collect()),
        (Value::Object(a), Value::Object(b)) => {
            let mut next = a.clone();
            for (k, v) in b {
                next.insert(k.clone(), v.clone());
            }
            Value::Object(next)
        }
        _ => value.clone(),
    }
}

// ---------------------------------------------------------------------------
// Optional login: the authgpt/ ChatGPT token
// ---------------------------------------------------------------------------

/// A manifest clone that reads and refreshes the `authgpt/` login, never opening a sign-in.
fn token_manifest(manifest: &ProviderManifest) -> Option<ProviderManifest> {
    let mut clone = manifest.clone();
    clone.id = "authgpt".into();
    let auth = clone.auth.as_mut()?;
    auth.auto_login = false;
    if auth.token_file.trim().is_empty() {
        auth.token_file = "authgpt_tokens.json".into();
    }
    Some(clone)
}

/// Whether the `authgpt/` ChatGPT login is saved (it may still need a refresh).
pub fn authchatgpt_has_login(manifest: &ProviderManifest) -> bool {
    let Some(tm) = token_manifest(manifest) else {
        return false;
    };
    let Some(auth) = tm.auth.as_ref() else {
        return false;
    };
    token_store::read_tokens(&token_store::token_path_readonly(&tm, auth))
        .map(|t| !t.access_token.trim().is_empty())
        .unwrap_or(false)
}

/// `(email, plan name)` carried by a ChatGPT access token; blanks when unknown.
pub fn login_identity(token: &str) -> (String, String) {
    let claims = decode_jwt_payload(token).unwrap_or(Value::Null);
    let email = claims
        .get("https://api.openai.com/profile")
        .and_then(|p| p.get("email"))
        .and_then(|e| e.as_str())
        .or_else(|| claims.get("email").and_then(|e| e.as_str()))
        .unwrap_or("")
        .to_string();
    let plan = claims
        .get("https://api.openai.com/auth")
        .and_then(|a| a.get("chatgpt_plan_type"))
        .and_then(|p| p.as_str())
        .unwrap_or("")
        .to_string();
    let label = match plan.to_ascii_lowercase().as_str() {
        "free" => "Free".to_string(),
        "go" => "Go".to_string(),
        "plus" => "Plus".to_string(),
        "pro" | "prolite" => "Pro".to_string(),
        "team" => "Team".to_string(),
        "business" => "Business".to_string(),
        "enterprise" => "Enterprise".to_string(),
        "edu" => "Edu".to_string(),
        "guest" => "Guest".to_string(),
        _ => plan
            .replace('_', " ")
            .split_whitespace()
            .map(|w| {
                let mut chars = w.chars();
                chars
                    .next()
                    .map(|f| f.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase())
                    .unwrap_or_default()
            })
            .collect::<Vec<_>>()
            .join(" "),
    };
    (email, label)
}

fn announced() -> &'static Mutex<HashSet<String>> {
    static SET: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    SET.get_or_init(|| Mutex::new(HashSet::new()))
}

fn rejected() -> &'static Mutex<HashSet<String>> {
    static SET: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    SET.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Say `message` once per Glossarion run (`GLOSSARION_RUN_ID`) and login state.
fn announce(key: &str, message: String, on_delta: &Option<StreamCallback>) {
    let run = std::env::var("GLOSSARION_RUN_ID").unwrap_or_default();
    {
        let mut seen = announced().lock().unwrap_or_else(|p| p.into_inner());
        if !seen.insert(format!("{run}|{key}")) {
            return;
        }
    }
    if let Some(callback) = on_delta.as_ref() {
        callback(StreamDelta::Status(message));
    }
}

fn announce_logged_in(token: &str, on_delta: &Option<StreamCallback>) {
    let (email, plan) = login_identity(token);
    let who = if email.is_empty() {
        "your ChatGPT account".to_string()
    } else {
        email.clone()
    };
    let plan = if plan.is_empty() {
        String::new()
    } else {
        format!(" · {plan} plan")
    };
    announce(
        &format!("in:{email}"),
        format!("🔐 AuthChatGPT: Logged in to ChatGPT as {who}{plan}."),
        on_delta,
    );
}

fn announce_logged_out(on_delta: &Option<StreamCallback>) {
    announce(
        "out",
        "🔓 AuthChatGPT: No ChatGPT login found. Using ChatGPT logged out (guest models and limits); click ChatGPT Login to use your account.".into(),
        on_delta,
    );
}

fn reject(token: &str, reason: &str, on_delta: &Option<StreamCallback>) {
    rejected()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(token.to_string());
    announce(
        "rejected",
        format!(
            "🔓 AuthChatGPT: ChatGPT did not accept the saved login ({}). Using ChatGPT logged out; click ChatGPT Login to sign in again.",
            reason.trim_end_matches('.')
        ),
        on_delta,
    );
}

/// The saved ChatGPT access token, refreshed when due; `None` means logged out. Never opens a
/// login: without a usable token the chat runs logged out.
async fn access_token(
    manifest: &ProviderManifest,
    on_delta: &Option<StreamCallback>,
) -> Option<String> {
    if !authchatgpt_has_login(manifest) {
        announce_logged_out(on_delta);
        return None;
    }
    let tm = token_manifest(manifest)?;
    let token = match ensure_access_token(&tm, false).await {
        Ok(token) => token,
        Err(_) => {
            announce(
                "unusable",
                "🔓 AuthChatGPT: The saved ChatGPT login could not be refreshed. Using ChatGPT logged out; click ChatGPT Login to sign in again.".into(),
                on_delta,
            );
            return None;
        }
    };
    let refused = rejected()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .contains(&token);
    if refused {
        announce(
            "rejected",
            "🔓 AuthChatGPT: ChatGPT did not accept the saved login. Using ChatGPT logged out; click ChatGPT Login to sign in again.".into(),
            on_delta,
        );
        return None;
    }
    Some(token)
}

/// A new access token after chatgpt.com rejected `rejected_token`, or `None`. Concurrent
/// requests (batch translation) that all got the rejection refresh once and the others take
/// the new token: two refreshes with one refresh token would rotate it twice and lose the login.
async fn refreshed_token(manifest: &ProviderManifest, rejected_token: &str) -> Option<String> {
    static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _guard = LOCK.lock().await;
    let tm = token_manifest(manifest)?;
    let auth = tm.auth.as_ref()?;
    if let Some(tokens) = token_store::read_tokens(&token_store::token_path_readonly(&tm, auth)) {
        if !tokens.access_token.is_empty() && tokens.access_token != rejected_token {
            return Some(tokens.access_token); // another request already refreshed it
        }
    }
    ensure_access_token(&tm, true).await.ok()
}

// ---------------------------------------------------------------------------
// Cookies shared by every tab
// ---------------------------------------------------------------------------

/// Every tab of the route's browser shares chatgpt.com's cookies. A tab stuck on Cloudflare's
/// check starts them over (clear + reload). Concurrent tabs must not each clear them again,
/// wiping the clearance another tab just earned, nor clear them while a tab is sending its
/// message. So resets run one at a time, wait for sending tabs, and a tab whose wait began
/// before another tab's reset only reloads.
#[derive(Default)]
struct CookieState {
    generation: u64,
    resetting: bool,
    sending: usize,
}

fn cookies() -> std::sync::MutexGuard<'static, CookieState> {
    static STATE: Mutex<CookieState> = Mutex::new(CookieState {
        generation: 0,
        resetting: false,
        sending: 0,
    });
    STATE.lock().unwrap_or_else(|p| p.into_inner())
}

struct Sending;

impl Sending {
    async fn begin() -> Sending {
        loop {
            {
                let mut state = cookies();
                if !state.resetting {
                    state.sending += 1;
                    return Sending;
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

impl Drop for Sending {
    fn drop(&mut self) {
        let mut state = cookies();
        state.sending = state.sending.saturating_sub(1);
    }
}

async fn reset_cookies(tab: &mut Tab, seen: u64) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(45);
    let fresh = loop {
        {
            let mut state = cookies();
            if !state.resetting && state.generation != seen {
                break false;
            }
            if !state.resetting && (state.sending == 0 || Instant::now() >= deadline) {
                state.resetting = true;
                break true;
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    let result = async {
        if fresh {
            tab.call("Network.clearBrowserCookies", json!({})).await?;
            tab.call("Network.setCookie", app_cookie()).await?;
        }
        tab.call("Page.reload", json!({})).await?;
        Ok::<(), anyhow::Error>(())
    }
    .await;
    if fresh {
        let mut state = cookies();
        state.resetting = false;
        state.generation += 1;
    }
    result
}

// ---------------------------------------------------------------------------
// One tab, one chat
// ---------------------------------------------------------------------------

struct Config {
    token: Option<String>,
    prompt: String,
    model: String,
}

impl Config {
    fn json(&self) -> Value {
        json!({
            "token": self.token,
            "prompt": self.prompt,
            "model": self.model,
            "images": 0,
            "temporary": self.token.is_some(),
            "imageOutput": false,
        })
    }
}

async fn prepare_tab(tab: &mut Tab, config: &Config) -> Result<()> {
    tab.call("Page.enable", json!({})).await?;
    // Cloudflare stops the headless user agent; the browser is otherwise unchanged.
    let version = tab.call("Browser.getVersion", json!({})).await.unwrap_or(Value::Null);
    let agent = version
        .get("userAgent")
        .and_then(|a| a.as_str())
        .unwrap_or("")
        .replace("HeadlessChrome", "Chrome");
    if !agent.is_empty() {
        tab.call("Emulation.setUserAgentOverride", json!({ "userAgent": agent }))
            .await?;
    }
    tab.call("Network.setCookie", app_cookie()).await?;
    let hook = HOOK_SCRIPT.replace("__CONFIG__", &config.json().to_string());
    tab.call(
        "Page.addScriptToEvaluateOnNewDocument",
        json!({ "source": hook }),
    )
    .await?;
    let seen = cookies().generation;
    tab.call("Page.navigate", json!({ "url": CHAT_URL })).await?;
    match tab
        .wait_until(READY, Duration::from_secs(40), NOT_LOADED)
        .await
    {
        Ok(()) => Ok(()),
        Err(error) => {
            let challenged = tab.eval(CHALLENGE).await.map(|v| truthy(&v)).unwrap_or(false);
            if !challenged {
                return Err(error);
            }
            // A Cloudflare check that never clears is tied to the profile's cookies: start them over.
            reset_cookies(tab, seen).await?;
            tab.wait_until(READY, Duration::from_secs(45), NOT_LOADED).await
        }
    }
}

/// A new tab with the hook installed and chatgpt.com loaded.
async fn open_chat_tab(manifest: &ProviderManifest, config: &Config) -> Result<Tab> {
    let mut tab = BROWSER
        .open(false, "about:blank", manifest.auth_dir.as_deref())
        .await?;
    match prepare_tab(&mut tab, config).await {
        Ok(()) => Ok(tab),
        Err(error) => {
            tab.close().await;
            Err(error)
        }
    }
}

/// Send one message from the composer; the hook swaps in the real prompt and model. The
/// composer needs some text before the page enables Send. While the app is still starting, a
/// re-render can wipe that text or ignore a click, so this types and clicks again until the
/// page has made its conversation request.
async fn submit(tab: &mut Tab, on_delta: &Option<StreamCallback>) -> Result<()> {
    let _sending = Sending::begin().await;
    let deadline = Instant::now() + Duration::from_secs(45);
    let mut clicked: Option<Instant> = None;
    while Instant::now() < deadline {
        let state = tab.eval(COMPOSER).await.unwrap_or(Value::Null);
        if state.get("requested").map(truthy).unwrap_or(false) {
            return Ok(());
        }
        let waiting = clicked
            .map(|at| at.elapsed() < Duration::from_secs(8))
            .unwrap_or(false);
        let text = state.get("text");
        if text.and_then(|t| t.as_str()) == Some("") && !waiting {
            let _ = tab.eval(TYPE).await;
        } else if text.and_then(|t| t.as_str()).map(|t| !t.is_empty()).unwrap_or(false)
            && state.get("send").map(truthy).unwrap_or(false)
            && !waiting
        {
            if clicked.is_none() {
                if let Some(callback) = on_delta.as_ref() {
                    callback(StreamDelta::Status(
                        "🌐 AuthChatGPT: sending the request through the ChatGPT web page…".into(),
                    ));
                }
            }
            let _ = tab.eval(SEND).await;
            clicked = Some(Instant::now());
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    Err(WebError::new("browser_error", "ChatGPT did not accept the message. Try again.").into())
}

fn status_text(state: &Value) -> i64 {
    state.get("status").and_then(|v| v.as_i64()).unwrap_or(0)
}

fn kind_name(value: &str) -> &'static str {
    match value {
        "config_error" => "config_error",
        "browser_error" => "browser_error",
        "auth_error" => "auth_error",
        "access_denied" => "access_denied",
        "rate_limit" => "rate_limit",
        "timeout" => "timeout",
        _ => "api_error",
    }
}

async fn complete_tab(
    tab: &mut Tab,
    timeout: Duration,
    on_delta: &Option<StreamCallback>,
) -> Result<CompletionResponse> {
    submit(tab, on_delta).await?;
    let mut parser = StreamParser::new();
    let started = Instant::now();
    let deadline = started + timeout;
    let mut polled: Option<Instant> = None;
    let mut first_token: Option<u64> = None;
    while Instant::now() < deadline {
        let state = tab.eval(POLL).await?;
        if state.is_null() {
            // No hook state means a new document.
            return Err(WebError::new(
                "browser_error",
                "AuthChatGPT page was reloaded during translation.",
            )
            .into());
        }
        if let Some(message) = state
            .get("error")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            // Server detail text only: tokens and browser state never reach the log.
            let kind = state
                .get("kind")
                .and_then(|k| k.as_str())
                .map(kind_name)
                .unwrap_or_else(|| WebError::kind_of_status(status_text(&state)));
            return Err(WebError::new(kind, format!("AuthChatGPT: {message}")).into());
        }
        for chunk in state
            .get("chunks")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str())
        {
            let fed = parser.feed(chunk)?;
            if let Some(callback) = on_delta.as_ref() {
                if !fed.thinking.is_empty() {
                    callback(StreamDelta::Thinking(fed.thinking));
                }
                if !fed.content.is_empty() {
                    callback(StreamDelta::Content(fed.content));
                }
            }
            if first_token.is_none() && !parser.raw_content().is_empty() {
                first_token = Some(started.elapsed().as_millis() as u64);
            }
        }
        if let Some(error) = parser.error.clone() {
            return Err(WebError::new("api_error", format!("AuthChatGPT: {error}")).into());
        }
        let open = state.get("open").and_then(|v| v.as_i64()).unwrap_or(0);
        let resolved_effort = state
            .get("resolved")
            .and_then(|r| r.get("effort"))
            .and_then(|e| e.as_str())
            .map(str::to_string);
        if parser.finished && open == 0 {
            if parser.content().trim().is_empty() {
                return Err(WebError::new("api_error", "AuthChatGPT returned no answer text.").into());
            }
            return Ok(finish(&parser, parser.content(), None, first_token, resolved_effort));
        }
        if let Some(final_answer) = state.get("final").filter(|f| f.is_object()) {
            let text = final_answer.get("text").and_then(|t| t.as_str()).unwrap_or("");
            if parser.handoff && !text.trim().is_empty() {
                let content = clean_markup(text);
                if let Some(callback) = on_delta.as_ref() {
                    callback(StreamDelta::Content(content.clone()));
                }
                let model = final_answer
                    .get("model")
                    .and_then(|m| m.as_str())
                    .map(str::to_string);
                return Ok(finish(&parser, content, model, first_token, resolved_effort));
            }
        }
        if parser.handoff
            && open == 0
            && polled
                .map(|at| at.elapsed() >= Duration::from_secs(HANDOFF_POLL_SECONDS))
                .unwrap_or(true)
        {
            if polled.is_none() {
                if let Some(callback) = on_delta.as_ref() {
                    callback(StreamDelta::Thinking(
                        "ChatGPT is working on this in the background (Pro); waiting for its answer…\n".into(),
                    ));
                }
            }
            polled = Some(Instant::now());
            let _ = tab.eval(POLL_ANSWER).await;
        }
        let sentinel = state.get("sentinel").and_then(|v| v.as_i64()).unwrap_or(0);
        let streams = state.get("streams").and_then(|v| v.as_i64()).unwrap_or(0);
        if sentinel != 0 && streams == 0 {
            return Err(WebError::new(
                WebError::kind_of_status(sentinel),
                format!("AuthChatGPT: ChatGPT refused the request check (HTTP {sentinel})."),
            )
            .into());
        }
        if streams == 0 && started.elapsed() > Duration::from_secs(60) {
            return Err(WebError::new(
                "rate_limit",
                "AuthChatGPT: ChatGPT did not start a reply (rate limit). It may be showing a usage limit; try again later or click ChatGPT Login.",
            )
            .into());
        }
        // A reply that moved to another stream (/resume) is picked up there.
        let idle = state.get("idle").and_then(|v| v.as_i64()).unwrap_or(0);
        if streams > 0 && open == 0 && idle > 30_000 && !parser.finished && !parser.handoff {
            return Err(WebError::new(
                "api_error",
                "AuthChatGPT stream ended before its completion marker. Partial translation discarded.",
            )
            .into());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Err(WebError::new(
        "timeout",
        "AuthChatGPT translation timed out; partial translation discarded.",
    )
    .into())
}

fn finish(
    parser: &StreamParser,
    content: String,
    model: Option<String>,
    first_token: Option<u64>,
    _effort: Option<String>,
) -> CompletionResponse {
    CompletionResponse {
        text: content.clone(),
        thinking_text: parser.reasoning.clone(),
        raw_text: content,
        model: model.or_else(|| parser.model.clone()).unwrap_or_default(),
        finish_reason: Some("stop".into()),
        ttft_ms: first_token,
        was_streamed: true,
        ..Default::default()
    }
}

/// A request that failed because of the login (not the prompt or a limit).
fn login_rejected(error: &anyhow::Error) -> bool {
    match error_kind(error) {
        Some("auth_error") => true,
        Some("access_denied") => error.to_string().to_ascii_lowercase().contains("unusual activity"),
        _ => false,
    }
}

pub struct AuthChatGptAdapter {
    pub manifest: ProviderManifest,
}

impl AuthChatGptAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let name = resolve_model(&req.model)?;
        let prompt = build_prompt_for("AuthChatGPT", &req.system_prompt, &req.messages)?;
        let timeout = Duration::from_secs(req.read_timeout_secs.unwrap_or(600).max(300));
        let mut token = access_token(&self.manifest, &on_delta).await;
        let mut refreshed = false;
        loop {
            let config = Config {
                token: token.clone(),
                prompt: prompt.clone(),
                model: name.clone(),
            };
            let mut tab = open_chat_tab(&self.manifest, &config).await?;
            let result = complete_tab(&mut tab, timeout, &on_delta).await;
            tab.close().await;
            let error = match result {
                Ok(mut response) => {
                    if let Some(used) = token.as_deref() {
                        announce_logged_in(used, &on_delta);
                    }
                    if response.model.is_empty() {
                        response.model = format!("authchatgpt/{name}");
                    }
                    return Ok(response);
                }
                Err(error) => error,
            };
            let Some(used) = token.clone() else {
                return Err(error);
            };
            if !login_rejected(&error) {
                return Err(error);
            }
            // The login failed this request: one refresh, then the chat runs logged out.
            let kind = error_kind(&error);
            let reason = error.to_string().replace("AuthChatGPT: ", "");
            let replacement = if refreshed || kind != Some("auth_error") {
                None
            } else {
                refreshed_token(&self.manifest, &used).await
            };
            refreshed = true;
            if let Some(next) = replacement {
                rejected()
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .insert(used);
                token = Some(next);
                continue;
            }
            reject(&used, &reason, &on_delta);
            token = None;
        }
    }
}

#[async_trait]
impl ModelProvider for AuthChatGptAdapter {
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

    /// `authchatgpt/` picker names of the account's (or logged-out) chatgpt.com picker.
    async fn list_models(
        &self,
        _api_key: &str,
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        let none: Option<StreamCallback> = None;
        let mut token = access_token(&self.manifest, &none).await;
        loop {
            let config = Config {
                token: token.clone(),
                prompt: String::new(),
                model: DEFAULT_MODEL.into(),
            };
            let mut tab = open_chat_tab(&self.manifest, &config).await?;
            let outcome = async {
                tab.eval(LOAD_CATALOG).await?;
                let deadline = Instant::now() + Duration::from_secs(90);
                while Instant::now() < deadline {
                    let state = tab.eval(CATALOG).await.unwrap_or(Value::Null);
                    if let Some(names) = state
                        .get("catalog")
                        .and_then(|c| c.get("names"))
                        .and_then(|n| n.as_object())
                    {
                        return Ok::<Result<Vec<String>, String>, anyhow::Error>(Ok(names
                            .keys()
                            .cloned()
                            .collect()));
                    }
                    if let Some(error) = state.get("error").and_then(|e| e.as_str()).filter(|e| !e.is_empty()) {
                        return Ok(Err(error.to_string()));
                    }
                    tokio::time::sleep(Duration::from_millis(300)).await;
                }
                Err(WebError::new("timeout", "AuthChatGPT timed out reading ChatGPT's models.").into())
            }
            .await;
            tab.close().await;
            match outcome? {
                Ok(names) => {
                    let mut ids = vec![format!("authchatgpt/{DEFAULT_MODEL}")];
                    ids.extend(names.into_iter().map(|n| format!("authchatgpt/{n}")));
                    return Ok(ids
                        .into_iter()
                        .map(|id| ModelEntry {
                            id,
                            provider: "authchatgpt".into(),
                            polled: true,
                        })
                        .collect());
                }
                Err(error) => {
                    if let Some(used) = token.clone() {
                        if error == "HTTP 401" {
                            reject(&used, &error, &none);
                            token = None;
                            continue;
                        }
                    }
                    return Err(anyhow!("AuthChatGPT could not read ChatGPT's models ({error})."));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(value: Value) -> String {
        format!("data: {value}\n\n")
    }

    #[test]
    fn model_names_follow_the_picker() {
        assert_eq!(resolve_model("").unwrap(), "auto");
        assert_eq!(resolve_model("authchatgpt/").unwrap(), "auto");
        assert_eq!(resolve_model("AuthChatGPT/GPT-6-Medium").unwrap(), "gpt-6-medium");
        assert_eq!(resolve_model("gpt-5.6-sol-pro").unwrap(), "gpt-5.6-sol-pro");
        let error = resolve_model("authchatgpt/bad name!").unwrap_err();
        assert_eq!(error_kind(&error), Some("config_error"));
    }

    #[test]
    fn markup_becomes_markdown() {
        let raw = "Intro\n<CodeBlock language=\"python\">\nprint(1)\n</CodeBlock>\n<escape><b>x</b></escape>";
        assert_eq!(clean_markup(raw), "Intro\n```python\nprint(1)\n```\n<b>x</b>");
        assert_eq!(clean_markup("<CodeBlock>\ncode</CodeBlock>"), "```\ncode\n```");
    }

    #[test]
    fn parser_streams_a_visible_answer_and_separates_thoughts() {
        let mut parser = StreamParser::new();
        let thought = frame(json!({"c": 0, "v": {"message": {
            "author": {"role": "assistant"}, "recipient": "all",
            "content": {"content_type": "thoughts", "thoughts": [{"summary": "Plan", "content": "think"}]},
            "metadata": {}}}}));
        let fed = parser.feed(&thought).unwrap();
        assert_eq!(fed.thinking, "**Plan**\nthink\n\n");
        assert_eq!(fed.content, "");

        let start = frame(json!({"c": 1, "v": {"message": {
            "author": {"role": "assistant"}, "recipient": "all", "channel": "final",
            "content": {"content_type": "text", "parts": [""]},
            "metadata": {"resolved_model_slug": "gpt-test"}}}}));
        parser.feed(&start).unwrap();
        let first = frame(json!({"p": "/message/content/parts/0", "o": "append", "v": "Hel"}));
        assert_eq!(parser.feed(&first).unwrap().content, "Hel");
        // later frames repeat the path implicitly
        let second = frame(json!({"v": "lo"}));
        assert_eq!(parser.feed(&second).unwrap().content, "lo");
        let patches = frame(json!({"o": "patch", "v": [
            {"p": "/message/content/parts/0", "o": "append", "v": "!"}]}));
        assert_eq!(parser.feed(&patches).unwrap().content, "!");
        assert!(!parser.finished);
        parser.feed(&frame(json!({"type": "message_stream_complete"}))).unwrap();
        assert!(parser.finished);
        assert_eq!(parser.content(), "Hello!");
        assert_eq!(parser.model.as_deref(), Some("gpt-test"));
    }

    #[test]
    fn hidden_segments_are_the_answer_only_without_a_visible_message() {
        let mut parser = StreamParser::new();
        for (i, part) in ["Part one. ", "Part two."].iter().enumerate() {
            parser
                .feed(&frame(json!({"c": i, "v": {"message": {
                    "author": {"role": "assistant"}, "recipient": "all",
                    "content": {"content_type": "text", "parts": [part]},
                    "metadata": {"is_visually_hidden_from_conversation": true}}}})))
                .unwrap();
        }
        assert_eq!(parser.content(), "Part one. Part two.");
        parser
            .feed(&frame(json!({"c": 2, "v": {"message": {
                "author": {"role": "assistant"}, "recipient": "all",
                "content": {"content_type": "text", "parts": ["Part one. Part two."]},
                "metadata": {}}}})))
            .unwrap();
        assert_eq!(parser.content(), "Part one. Part two.");
    }

    #[test]
    fn handoff_defers_completion_and_errors_are_recorded() {
        let mut parser = StreamParser::new();
        parser.feed(&frame(json!({"type": "stream_handoff"}))).unwrap();
        parser.feed("data: [DONE]\n\n").unwrap();
        assert!(parser.handoff);
        assert!(!parser.finished);
        // a new stream of the turn clears the handoff
        parser.feed("event: delta_encoding\ndata: \"v1\"\n\n").unwrap();
        assert!(!parser.handoff);
        parser.feed("data: [DONE]\n\n").unwrap();
        assert!(parser.finished);

        let mut failing = StreamParser::new();
        failing
            .feed(&frame(json!({"error": {"message": "limit reached"}})))
            .unwrap();
        assert_eq!(failing.error.as_deref(), Some("limit reached"));
        assert!(StreamParser::new().feed("data: {broken\n\n").is_err());
    }

    #[test]
    fn identity_reads_email_and_plan_from_the_token() {
        use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
        let claims = json!({
            "https://api.openai.com/profile": {"email": "a@b.co"},
            "https://api.openai.com/auth": {"chatgpt_plan_type": "prolite"},
        });
        let token = format!("h.{}.s", URL_SAFE_NO_PAD.encode(claims.to_string()));
        assert_eq!(login_identity(&token), ("a@b.co".into(), "Pro".into()));
        assert_eq!(login_identity("nonsense"), (String::new(), String::new()));
    }

    #[test]
    fn only_login_failures_are_retried_logged_out() {
        let auth: anyhow::Error = WebError::new("auth_error", "AuthChatGPT: HTTP 401").into();
        let unusual: anyhow::Error =
            WebError::new("access_denied", "AuthChatGPT: Unusual activity detected").into();
        let limit: anyhow::Error = WebError::new("rate_limit", "AuthChatGPT: HTTP 429").into();
        let denied: anyhow::Error = WebError::new("access_denied", "AuthChatGPT: HTTP 403").into();
        assert!(login_rejected(&auth));
        assert!(login_rejected(&unusual));
        assert!(!login_rejected(&limit));
        assert!(!login_rejected(&denied));
    }
}
