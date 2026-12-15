//! `search/gemini`: Gemini through google.com AI Mode (`udm=50`), driven in a headless Chrome.
//!
//! Ported from `gemini_free.py`. The request opens AI Mode, optionally picks a model from the
//! page's attach / model menu, attaches long or HTML texts as files, types the system prompt,
//! presses Send and reads the finished answer from the page. Google's own states (verification,
//! cookie consent, sign-in, AI Mode unavailable) become named errors. It uses the same Chrome
//! profile as AuthGem (`authgem_chrome_profile`), so signing in with Google there unlocks the
//! account's models here; signed out, AI Mode still answers with its one model.

use crate::adapter::{
    CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, StreamCallback, StreamDelta,
};
use crate::auth::browser::{
    create_page_target, find_chromium, free_port, wait_for_cdp, BrowserProcess, CdpClient,
};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD, Engine};
use regex::Regex;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const SEARCH_BASE_URL: &str = "https://www.google.com/search";
pub const DEFAULT_MODEL: &str = "gemini";
const AUTO_MODEL: &str = "auto";
/// A request this short, plain text and no HTML, is typed into AI Mode's prompt box as it is.
pub const INLINE_PROMPT_CHARS: usize = 2000;
/// AI Mode answers with web results only once the result URL passes about 48,000 characters.
pub const MAX_PROMPT_URL_CHARS: usize = 40000;
const HTML_FILE_NAME: &str = "chapter.html";
const TEXT_FILE_NAME: &str = "text.txt";
const CONTEXT_FILE_NAME: &str = "context.txt";
const INSTRUCTIONS_FILE_NAME: &str = "instructions.txt";
const MAX_HTML_LINE_CHARS: usize = 1500;
const MAX_TEXT_OUTSIDE_CODE_BLOCK: usize = 300;
const FILE_CHUNK_CHARS: usize = 240000;
const DEFAULT_TIMEOUT_SECS: u64 = 90;

/// Named failure kinds (Python `KIND_*`), kept as a prefix tag in the error text.
pub const KIND_VERIFICATION: &str = "verification";
pub const KIND_CONSENT: &str = "consent";
pub const KIND_SIGN_IN: &str = "sign_in";
pub const KIND_UNAVAILABLE: &str = "unavailable";
pub const KIND_NO_ANSWER: &str = "no_answer";
pub const KIND_GENERATION_FAILURE: &str = "generation_failure";
pub const KIND_TOO_LONG: &str = "too_long";
pub const KIND_UPLOAD: &str = "upload";

fn ai_error(kind: &str, message: &str) -> anyhow::Error {
    anyhow!("[{kind}] {message}")
}

fn browser_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

fn profile_dir(manifest: &ProviderManifest) -> PathBuf {
    manifest
        .auth_dir
        .clone()
        .unwrap_or_else(crate::paths::data_dir_or_temp)
        .join("authgem_chrome_profile")
}

pub fn base_url() -> String {
    let base = std::env::var("GEMINI_FREE_SEARCH_BASE_URL")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| SEARCH_BASE_URL.to_string());
    format!("{base}?udm=50&hl=en")
}

/// The AI Mode address of `prompt` (what the page navigates to when the prompt is sent).
pub fn build_search_url(prompt: &str) -> String {
    let base = std::env::var("GEMINI_FREE_SEARCH_BASE_URL")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| SEARCH_BASE_URL.to_string());
    let query = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("udm", "50")
        .append_pair("hl", "en")
        .append_pair("q", prompt)
        .finish();
    format!("{base}?{query}")
}

/// The AI Mode model a `search/gemini-<name>` route asks for, lower case; "" for the page's own.
pub fn model_choice(model: &str) -> Result<String> {
    let mut actual = model.trim().to_ascii_lowercase();
    if let Some(rest) = actual.strip_prefix("search/") {
        actual = rest.to_string();
    }
    if actual.is_empty() || actual == DEFAULT_MODEL {
        return Ok(String::new());
    }
    if let Some(rest) = actual.strip_prefix(&format!("{DEFAULT_MODEL}-")) {
        if !rest.is_empty() {
            return Ok(rest.replace(['_', '-'], " ").trim().to_string());
        }
    }
    bail!("Gemini Free supports search/{DEFAULT_MODEL} and search/{DEFAULT_MODEL}-<AI Mode model>; got search/{actual}")
}

/// `search/gemini` model names for AI Mode's model menu labels ("4 Carbon - ..." -> `-4-carbon`).
pub fn model_ids(labels: &[String]) -> Vec<String> {
    let mut names = vec![format!("search/{DEFAULT_MODEL}")];
    for label in labels {
        let head = label.split('\u{2022}').next().unwrap_or("").trim().to_ascii_lowercase();
        let slug: String = head
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' })
            .collect::<String>()
            .split('-')
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join("-");
        let slug = slug.trim_matches(|c| c == '-' || c == '.').to_string();
        if slug.is_empty() || slug == AUTO_MODEL {
            continue;
        }
        let name = format!("search/{DEFAULT_MODEL}-{slug}");
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

fn html_payload_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)<(?:!doctype|html|head|body|article|section|main|div|p|h[1-6]|ul|ol|li|table|tr|td|blockquote)\b|</(?:div|p|h[1-6]|ul|ol|li|table|tr|td|blockquote)>").unwrap()
    })
}

pub fn looks_like_html(text: &str) -> bool {
    !text.is_empty() && html_payload_re().is_match(text)
}

fn block_end_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(</(?:p|div|h[1-6]|li|ul|ol|table|tr|blockquote|section|article|head|body|html)>)(<)").unwrap()
    })
}

/// A line break after each closing block tag that another tag follows, for one-line chapters.
pub fn one_block_per_line(markup: &str) -> String {
    let longest = markup.split('\n').map(|l| l.chars().count()).max().unwrap_or(0);
    if longest <= MAX_HTML_LINE_CHARS {
        return markup.to_string();
    }
    block_end_re().replace_all(markup, "$1\n$2").to_string()
}

fn split_paragraphs(text: &str) -> Vec<String> {
    let re = Regex::new(r"\n\s*\n").unwrap();
    re.split(text.trim())
        .map(|p| p.to_string())
        .filter(|p| !p.trim().is_empty())
        .collect()
}

/// The leading paragraphs of `text` that fit the prompt box next to `inline`.
pub fn leading_paragraphs(text: &str, inline: &str) -> String {
    let mut kept: Vec<String> = Vec::new();
    for paragraph in split_paragraphs(text) {
        let mut parts: Vec<&str> = kept.iter().map(|s| s.as_str()).collect();
        parts.push(&paragraph);
        if !inline.is_empty() {
            parts.push(inline);
        }
        if build_search_url(&parts.join("\n\n")).chars().count() > MAX_PROMPT_URL_CHARS {
            break;
        }
        kept.push(paragraph);
    }
    if !kept.is_empty() {
        return kept.join("\n\n");
    }
    let mut head: Vec<char> = text.trim().chars().collect();
    while !head.is_empty() {
        let joined: String = head.iter().collect();
        let candidate = if inline.is_empty() {
            joined.clone()
        } else {
            format!("{joined}\n\n{inline}")
        };
        if build_search_url(&candidate).chars().count() <= MAX_PROMPT_URL_CHARS {
            break;
        }
        let keep = if head.len() > 1 { (head.len() * 3 / 4).max(1) } else { 0 };
        head.truncate(keep);
    }
    head.iter().collect::<String>().trim_end().to_string()
}

pub struct AttachedFile {
    pub name: String,
    pub mime: String,
    pub kind: String,
    pub data: Vec<u8>,
}

fn text_file(name: &str, text: &str) -> AttachedFile {
    AttachedFile {
        name: name.to_string(),
        mime: "text/plain".to_string(),
        kind: "file".to_string(),
        data: text.as_bytes().to_vec(),
    }
}

pub struct AiModeRequest {
    pub prompt: String,
    pub files: Vec<AttachedFile>,
    pub model: String,
    pub expects_html: bool,
    pub expects_markdown: bool,
    pub prompt_url_chars: usize,
    /// The second message of an HTML request whose first answer came without a file.
    pub file_follow_up: String,
}

/// What one chat request puts on the AI Mode page: the prompt box text and the attachments.
pub fn build_request(req: &CompletionRequest) -> Result<AiModeRequest> {
    let mut system_parts: Vec<String> = Vec::new();
    if !req.system_prompt.trim().is_empty() {
        system_parts.push(req.system_prompt.clone());
    }
    let mut turns: Vec<(String, String)> = Vec::new();
    for message in &req.messages {
        let role = message.role.trim().to_ascii_lowercase();
        let text = message.content.clone();
        if role == "system" {
            if !text.is_empty() {
                system_parts.push(text);
            }
            continue;
        }
        let role = if role == "assistant" { "assistant" } else { "user" };
        if !text.is_empty() {
            turns.push((role.to_string(), text));
        }
    }
    let mut payload = String::new();
    if let Some(index) = turns.iter().rposition(|(role, _)| role == "user") {
        payload = turns.remove(index).1;
    }
    let history = turns;
    let system_text = system_parts.join("\n\n").trim().to_string();
    let expects_html = looks_like_html(&payload);
    let expects_markdown = !expects_html && {
        let lower = payload.to_ascii_lowercase();
        lower.contains("html2text") || lower.contains("markdown")
    };
    let attach_payload = !payload.is_empty()
        && !system_text.is_empty()
        && (expects_html || system_text.chars().count() + payload.chars().count() > INLINE_PROMPT_CHARS);

    let mut files: Vec<AttachedFile> = Vec::new();
    if !history.is_empty() {
        let context = history
            .iter()
            .map(|(role, text)| {
                format!(
                    "{}{text}",
                    if role == "user" { "Earlier request:\n" } else { "Earlier reply:\n" }
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        files.push(text_file(CONTEXT_FILE_NAME, &context));
    }
    if attach_payload {
        let name = if expects_html { HTML_FILE_NAME } else { TEXT_FILE_NAME };
        let body = if expects_html { one_block_per_line(&payload) } else { payload.clone() };
        files.push(text_file(name, &body));
    }
    // The route writes no sentence of its own: the prompt box holds the system prompt as it is
    // (and the request itself when it is not attached).
    let inline = if !payload.is_empty() && !attach_payload { payload.clone() } else { String::new() };
    let mut prompt = [system_text.clone(), inline.clone()]
        .into_iter()
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
        .trim()
        .to_string();
    if !system_text.is_empty() && build_search_url(&prompt).chars().count() > MAX_PROMPT_URL_CHARS {
        files.insert(0, text_file(INSTRUCTIONS_FILE_NAME, &system_text));
        let lead = leading_paragraphs(&system_text, &inline);
        prompt = [lead, inline]
            .into_iter()
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n")
            .trim()
            .to_string();
    }
    Ok(AiModeRequest {
        prompt_url_chars: build_search_url(&prompt).chars().count(),
        prompt,
        files,
        model: model_choice(&req.model)?,
        expects_html,
        expects_markdown,
        file_follow_up: if expects_html { file_follow_up_prompt() } else { String::new() },
    })
}

// ---------------------------------------------------------------------------
// Page scripts (verbatim from gemini_free.py; JSON string results)
// ---------------------------------------------------------------------------

const SNAPSHOT_SCRIPT: &str = r##"
(() => {
  const doc = document;
  const styleOf = (element) => window.getComputedStyle(element);
  const hidden = (element) => {
    if (element.getAttribute("aria-hidden") === "true") return true;
    const style = styleOf(element);
    return style.display === "none" || style.visibility === "hidden";
  };
  const SKIP = new Set(["BUTTON", "SVG", "TEXTAREA", "INPUT", "SELECT", "SCRIPT", "STYLE", "NOSCRIPT",
    "IMG", "VIDEO", "AUDIO", "IFRAME", "CANVAS"]);
  const BLOCK = /^(block|flex|grid|list-item|table|flow-root)$/;
  const headingLevel = (element) => {
    const tag = String(element.tagName || "").toUpperCase();
    if (/^H[1-6]$/.test(tag)) return parseInt(tag.slice(1), 10);
    if ((element.getAttribute("role") || "") === "heading") {
      return Math.min(6, Math.max(1, parseInt(element.getAttribute("aria-level") || "2", 10) || 2));
    }
    return 0;
  };
  const answers = Array.from(doc.querySelectorAll('[data-container-id="main-col"]'));
  const turns = Array.from(doc.querySelectorAll('[data-subtree="aimc"]'));
  const root = answers.length ? answers[answers.length - 1] : (turns.length ? turns[turns.length - 1] : null);
  let topLevel = 7;
  if (root) {
    for (const element of root.querySelectorAll('h1,h2,h3,h4,h5,h6,[role="heading"]')) {
      const level = headingLevel(element);
      if (level && level < topLevel) topLevel = level;
    }
  }
  const tidy = (value) => String(value || "").replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
  const render = (node, markdown) => {
    if (node.nodeType === 3) return String(node.nodeValue || "").replace(/ /g, " ").replace(/\s+/g, " ");
    if (node.nodeType !== 1) return "";
    const tag = String(node.tagName || "").toUpperCase();
    if (SKIP.has(tag) || hidden(node)) return "";
    if (tag === "BR") return "\n";
    if (tag === "HR") return "\n\n---\n\n";
    if (tag === "PRE") return "\n\n```\n" + String(node.textContent || "").replace(/\s+$/, "") + "\n```\n\n";
    const inner = (element) => Array.from(element.childNodes).map((child) => render(child, markdown)).join("");
    const level = headingLevel(node);
    if (level) {
      const title = tidy(inner(node));
      if (!title) return "";
      return "\n\n" + (markdown ? "#".repeat(Math.max(1, level - topLevel + 1)) + " " : "") + title + "\n\n";
    }
    if (tag === "UL" || tag === "OL") {
      const rows = [];
      for (const item of Array.from(node.children)) {
        if (String(item.tagName || "").toUpperCase() !== "LI" || hidden(item)) continue;
        const body = tidy(inner(item));
        if (!body) continue;
        rows.push((tag === "OL" ? (rows.length + 1) + ". " : "- ") + body.replace(/\n/g, "\n  "));
      }
      return rows.length ? "\n\n" + rows.join("\n") + "\n\n" : "";
    }
    if (tag === "TABLE") {
      const rows = Array.from(node.querySelectorAll("tr")).map((row) =>
        Array.from(row.querySelectorAll("th,td")).map((cell) => tidy(inner(cell)).replace(/\n+/g, " ")).join(" | "));
      return rows.length ? "\n\n" + rows.filter(Boolean).join("\n") + "\n\n" : "";
    }
    const text = inner(node);
    if (markdown && (tag === "STRONG" || tag === "B")) return text.trim() ? "**" + text.trim() + "**" : "";
    if (markdown && (tag === "EM" || tag === "I")) return text.trim() ? "*" + text.trim() + "*" : "";
    if (tag === "P" || tag === "LI" || tag === "BLOCKQUOTE" || BLOCK.test(styleOf(node).display)) {
      const body = tidy(text);
      return body ? "\n\n" + body + "\n\n" : "";
    }
    return text;
  };
  const bodyText = doc.body ? doc.body.innerText || "" : "";
  const announcements = Array.from(doc.querySelectorAll("[aria-live]")).map((element) => element.textContent || "");
  return JSON.stringify({
    url: location.href,
    title: doc.title || "",
    ready: doc.readyState || "",
    text: bodyText.slice(0, 6000),
    aiMode: turns.length > 0 || answers.length > 0 || !!doc.querySelector('[data-xid="aim-mars-turn-root"]'),
    promptBox: doc.querySelectorAll("textarea").length > 0,
    answerFound: !!root,
    answerCount: Math.max(answers.length, turns.length),
    answerText: root ? tidy(render(root, false)) : "",
    answerMarkdown: root ? tidy(render(root, true)) : "",
    codeBlocks: root ? Array.from(root.querySelectorAll("pre")).filter((block) => !hidden(block))
      .map((block) => String(block.textContent || "")) : [],
    files: root ? Array.from(root.querySelectorAll("a[href]")).map((link) => {
      let host = "";
      try { host = new URL(link.href).hostname; } catch (error) { host = ""; }
      return {url: String(link.href || ""), host: host,
              label: String(link.innerText || link.textContent || "").replace(/\s+/g, " ").trim()};
    }).filter((file) => /(^|\.)usercontent\.google\.com$/i.test(file.host)).slice(0, 8) : [],
    complete: announcements.some((text) => /AI Mode response is ready/i.test(text)),
    pending: root ? root.querySelectorAll('[data-complete="false"]').length : 0,
    htmlLength: doc.documentElement ? doc.documentElement.outerHTML.length : 0
  });
})()
"##;

const MODEL_ITEMS_JS: &str = r##"
  const textOf = (item) => (item.innerText || item.textContent || "").replace(/\s+/g, " ").trim();
  const attachMenu = () => Array.from(document.querySelectorAll('[role="menu"]')).find((entry) =>
    entry.querySelector('input[type="file"]') ||
    Array.from(entry.querySelectorAll('[role="menuitem"]')).some((item) =>
      /^(add (files|images)|files$|gallery$)/i.test(item.getAttribute("aria-label") || textOf(item))));
  const modelItems = () => {
    const menu = attachMenu();
    return menu ? Array.from(menu.querySelectorAll('[role="menuitemradio"]')) : [];
  };
  const menuOpener = () => {
    const labelOf = (element) => element.getAttribute("aria-label") || "";
    const buttons = Array.from(document.querySelectorAll('button,[role="button"]'));
    return buttons.find((button) => /^add files/i.test(labelOf(button))) ||
      buttons.find((button) => button.getAttribute("aria-haspopup") === "menu" &&
        /\b(add|attach|upload)\b/i.test(labelOf(button)));
  };
"##;

fn menu_script() -> String {
    format!(
        r##"
(() => {{
{MODEL_ITEMS_JS}
  const opener = menuOpener();
  const inputs = Array.from(document.querySelectorAll('input[type="file"]'));
  const pickers = inputs.filter((input) => !input.hasAttribute("capture"));
  const models = modelItems().map((item) => ({{
    label: textOf(item),
    checked: item.getAttribute("aria-checked") === "true",
    disabled: item.getAttribute("aria-disabled") === "true"
  }}));
  const ready = pickers.length > 0 || models.length > 0;
  let clicked = false;
  if (opener && !ready && opener.getAttribute("aria-expanded") !== "true") {{
    opener.click();
    clicked = true;
  }}
  return JSON.stringify({{ok: ready, opener: !!opener, clicked, inputs: inputs.map((input) => input.accept || ""), models}});
}})()
"##
    )
}

fn close_menu_script() -> String {
    format!(
        r##"
(() => {{
{MODEL_ITEMS_JS}
  const opener = menuOpener();
  const open = !!opener && opener.getAttribute("aria-expanded") === "true";
  if (open) opener.click();
  return JSON.stringify({{open, clicked: open}});
}})()
"##
    )
}

fn select_model_script(choice: &str) -> String {
    let want = serde_json::to_string(&choice.to_ascii_lowercase()).unwrap_or_else(|_| "\"\"".into());
    format!(
        r##"
(() => {{
  const want = {want};
{MODEL_ITEMS_JS}
  const items = modelItems();
  const models = items.map(textOf);
  const item = items.find((entry) => textOf(entry).toLowerCase().split("•")[0].includes(want)) ||
    items.find((entry) => textOf(entry).toLowerCase().includes(want));
  if (!item) return JSON.stringify({{ok: false, error: "not listed", models}});
  if (item.getAttribute("aria-disabled") === "true" && item.getAttribute("aria-checked") !== "true") {{
    return JSON.stringify({{ok: false, error: "disabled", models}});
  }}
  const already = item.getAttribute("aria-checked") === "true";
  if (!already) item.click();
  return JSON.stringify({{ok: true, label: textOf(item), already, models}});
}})()
"##
    )
}

fn stage_file_script(index: usize, file: &AttachedFile, chunk: &str) -> String {
    let name = serde_json::to_string(&file.name).unwrap_or_default();
    let mime = serde_json::to_string(&file.mime).unwrap_or_default();
    let kind = serde_json::to_string(&file.kind).unwrap_or_default();
    let chunk = serde_json::to_string(chunk).unwrap_or_default();
    format!(
        "(() => {{ const staged = (window.__glossarionAiFiles = window.__glossarionAiFiles || []); const index = {index}; staged[index] = staged[index] || {{name: {name}, mime: {mime}, kind: {kind}, b64: \"\"}}; staged[index].b64 += {chunk}; return staged[index].b64.length; }})()"
    )
}

fn attach_script(kind: &str) -> String {
    let kind = serde_json::to_string(kind).unwrap_or_default();
    format!(
        r##"
(() => {{
  const kind = {kind};
  const staged = (window.__glossarionAiFiles || []).filter((file) => file && file.kind === kind);
  const inputs = Array.from(document.querySelectorAll('input[type="file"]'));
  const takesImages = (input) => /image\//i.test(input.accept || "");
  const gallery = (entry) => takesImages(entry) && !entry.hasAttribute("capture");
  const picker = (entry) => gallery(entry) && entry.multiple;
  const input = kind === "image"
    ? (inputs.find(picker) || inputs.find(gallery) || inputs.find((entry) => !entry.accept))
    : (inputs.find((entry) => !takesImages(entry)) || null);
  if (!input) {{
    return JSON.stringify({{ok: false, error: "AI Mode file input not found", inputs: inputs.map((entry) => entry.accept || "")}});
  }}
  const transfer = new DataTransfer();
  for (const file of staged) {{
    const binary = atob(file.b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    transfer.items.add(new File([bytes], file.name, {{type: file.mime}}));
  }}
  input.files = transfer.files;
  input.dispatchEvent(new Event("change", {{bubbles: true}}));
  return JSON.stringify({{ok: true, names: staged.map((file) => file.name)}});
}})()
"##
    )
}

fn upload_state_script(names: &[String]) -> String {
    let names = serde_json::to_string(names).unwrap_or_else(|_| "[]".into());
    format!(
        r##"
(() => {{
  const names = {names};
  const labels = new Set(Array.from(document.querySelectorAll("[aria-label]")).map((element) => element.getAttribute("aria-label")));
  const shown = (name) => labels.has(name) || labels.has("Remove " + name);
  let uploads = -1;
  try {{
    uploads = performance.getEntriesByType("resource")
      .filter((entry) => /\/crupload(\?|$)/.test(entry.name) && entry.responseEnd > 0).length;
  }} catch (error) {{}}
  return JSON.stringify({{chips: names.filter(shown), uploads}});
}})()
"##
    )
}

fn set_prompt_script(prompt: &str) -> String {
    let prompt = serde_json::to_string(prompt).unwrap_or_else(|_| "\"\"".into());
    format!(
        r##"
(() => {{
  const promptText = {prompt};
  const visibleScore = (element) => {{
    if (!element) return 0;
    const style = window.getComputedStyle(element);
    const rect = element.getBoundingClientRect();
    if (style.visibility === "hidden" || style.display === "none") return 0;
    if (rect.width <= 0 || rect.height <= 0) return 0;
    return rect.width * rect.height;
  }};
  const textareas = Array.from(document.querySelectorAll("textarea"));
  const ranked = textareas.map((element) => ({{element, score: visibleScore(element)}})).sort((a, b) => b.score - a.score);
  const textarea =
    (ranked.find((item) => item.score > 0) || {{}}).element ||
    textareas.find((element) => /ask/i.test(element.placeholder || "")) ||
    textareas[0];
  if (!textarea) {{
    return JSON.stringify({{ok: false, error: "AI Mode textarea not found", textareaCount: textareas.length}});
  }}
  textarea.scrollIntoView({{block: "center", inline: "center"}});
  textarea.focus();
  const valueSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value")?.set;
  if (valueSetter) {{ valueSetter.call(textarea, promptText); }} else {{ textarea.value = promptText; }}
  textarea.dispatchEvent(new Event("focus", {{bubbles: true}}));
  try {{
    textarea.dispatchEvent(new InputEvent("input", {{bubbles: true, inputType: "insertText", data: promptText}}));
  }} catch (error) {{
    textarea.dispatchEvent(new Event("input", {{bubbles: true}}));
  }}
  textarea.dispatchEvent(new Event("change", {{bubbles: true}}));
  return JSON.stringify({{ok: true, textareaCount: textareas.length, valueLength: textarea.value.length}});
}})()
"##
    )
}

const CLICK_SEND_SCRIPT: &str = r##"
(() => {
  const visibleScore = (element) => {
    if (!element) return 0;
    const style = window.getComputedStyle(element);
    const rect = element.getBoundingClientRect();
    if (style.visibility === "hidden" || style.display === "none") return 0;
    if (rect.width <= 0 || rect.height <= 0) return 0;
    return rect.width * rect.height;
  };
  const labelOf = (element) => [
    element.getAttribute("aria-label") || "",
    element.getAttribute("title") || "",
    element.innerText || "",
    element.value || ""
  ].join(" ").replace(/\s+/g, " ").trim();
  const buttons = Array.from(document.querySelectorAll('button,[role="button"],input[type="submit"]'));
  const ranked = buttons
    .map((element) => ({element, label: labelOf(element), score: visibleScore(element)}))
    .sort((a, b) => b.score - a.score);
  const exactSend = (item) => /^send$/i.test(item.element.getAttribute("aria-label") || "");
  const enabled = (item) => !item.element.disabled && item.element.getAttribute("aria-disabled") !== "true";
  const candidate =
    ranked.find((item) => exactSend(item) && enabled(item)) ||
    ranked.find((item) => /\bsend\b/i.test(item.label) && enabled(item)) ||
    ranked.find((item) => exactSend(item));
  if (!candidate) {
    return JSON.stringify({ok: false, error: "AI Mode send button not ready", buttonCount: buttons.length});
  }
  candidate.element.click();
  return JSON.stringify({ok: true, label: candidate.label});
})()
"##;

// ---------------------------------------------------------------------------
// Answer reading
// ---------------------------------------------------------------------------

const GENERATION_FAILURE_MARKERS: &[&str] = &[
    "something went wrong and the content wasn't generated",
    "something went wrong and the content was not generated",
    "content wasn't generated",
    "content was not generated",
];
const NO_RESPONSE_MARKER: &str = "no response available for this search";

fn contains_generation_failure(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    GENERATION_FAILURE_MARKERS.iter().any(|m| lower.contains(m))
}

fn web_results_only(answer: &str) -> bool {
    let head: String = answer.trim().chars().take(300).collect::<String>().to_ascii_lowercase();
    let sites = Regex::new(r"^\d+\s+sites?\b").unwrap();
    sites.is_match(&head) || head.contains("here are top web results")
}

fn str_of<'a>(page: &'a Value, key: &str) -> &'a str {
    page.get(key).and_then(|v| v.as_str()).unwrap_or("")
}

fn host_of(url: &str) -> String {
    url::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
        .unwrap_or_default()
}

/// `(kind, message)` when the page is a Google page that needs the user instead of AI Mode.
pub fn page_problem(page: &Value) -> Option<(&'static str, &'static str)> {
    let url = str_of(page, "url").to_ascii_lowercase();
    let text = str_of(page, "text").to_ascii_lowercase();
    let host = host_of(&url);
    let blocked = url.contains("google.com/sorry/")
        || text.contains("our systems have detected unusual traffic")
        || (text.contains("about this page") && text.contains("unusual traffic"))
        || text.contains("to continue, please type the characters");
    if blocked {
        return Some((KIND_VERIFICATION, "Google Search returned a verification page instead of AI Mode. Open Google in a regular browser on this network and clear the verification, or retry later."));
    }
    if host.starts_with("consent.") || text.contains("before you continue to google") {
        return Some((KIND_CONSENT, "Google showed its cookie consent page instead of AI Mode, and Glossarion does not answer it. Sign in with the Google Login button next to the model (the consent is saved with the account's browser profile), or use another route."));
    }
    if host.starts_with("accounts.google.") {
        return Some((KIND_SIGN_IN, "Google asked to sign in before showing AI Mode. Use the Google Login button next to the model."));
    }
    let unavailable = Regex::new(r"ai mode (is not|isn't|isn\u{2019}t) (currently )?available").unwrap();
    if unavailable.is_match(&text) || (text.contains("ai mode") && text.contains("not available in your")) {
        return Some((KIND_UNAVAILABLE, "Google says AI Mode is not available here (region, account or language). search/gemini needs google.com AI Mode."));
    }
    None
}

fn code_block_payload(block: &str) -> String {
    let text = block.replace("\r\n", "\n");
    let fence = Regex::new(r"(?m)^[ \t]*```[ \t]*$").unwrap();
    let cut = match fence.find(&text) {
        Some(m) => &text[..m.start()],
        None => &text,
    };
    cut.trim_matches('\n').trim_end().to_string()
}

pub fn clean_answer_text(value: &str) -> String {
    let mut text = value.replace("\r\n", "\n");
    text = Regex::new(r"(?is)<FollowUp>.*?(</FollowUp>|\z)").unwrap().replace_all(&text, "").to_string();
    text = Regex::new(r"(?m)^([a-z][a-z0-9+#.-]{0,19})\n+```\n")
        .unwrap()
        .replace_all(&text, "```$1\n")
        .to_string();
    let lines: Vec<String> = text
        .split('\n')
        .filter(|line| {
            let probe = line.trim().to_ascii_lowercase();
            probe != "use code with caution."
                && !probe.starts_with("ai can make mistakes")
                && !probe.starts_with("ai responses may include mistakes")
                && !probe.starts_with("ai mode reply for")
        })
        .map(|l| l.trim_end().to_string())
        .collect();
    Regex::new(r"\n{3,}").unwrap().replace_all(&lines.join("\n"), "\n\n").trim().to_string()
}

/// The model reply in an AI Mode page snapshot.
pub fn extract_content(
    page: &Value,
    prefer_html: bool,
    prefer_markdown: bool,
    prompt_url_chars: usize,
) -> Result<String> {
    extract_content_with_file(page, prefer_html, prefer_markdown, prompt_url_chars, "")
}

/// `_extract_rendered_content` with the text of the answer's generated file (`file_text`, ""
/// when there is none): after the checks for a page that is not an answer, the file wins.
pub fn extract_content_with_file(
    page: &Value,
    prefer_html: bool,
    prefer_markdown: bool,
    prompt_url_chars: usize,
    file_text: &str,
) -> Result<String> {
    if let Some((kind, message)) = page_problem(page) {
        return Err(ai_error(kind, message));
    }
    let title = str_of(page, "title");
    if page.get("notAiMode").and_then(|v| v.as_bool()).unwrap_or(false) {
        return Err(ai_error(
            KIND_UNAVAILABLE,
            &format!("AI Mode did not open: Google served another page (title={title:?}). AI Mode may not be available for this region, account or browser."),
        ));
    }
    let answer_text = str_of(page, "answerText").trim().to_string();
    let markdown = str_of(page, "answerMarkdown").trim().to_string();
    let failure_source: &str = if answer_text.is_empty() {
        str_of(page, "text")
    } else {
        answer_text.as_str()
    };
    if contains_generation_failure(failure_source) {
        return Err(ai_error(
            KIND_GENERATION_FAILURE,
            "Google Search AI Mode returned a generation failure: Something went wrong and the content wasn't generated.",
        ));
    }
    if answer_text.to_ascii_lowercase().contains(NO_RESPONSE_MARKER) {
        return Err(ai_error(KIND_NO_ANSWER, "Google AI Mode had no response for this request (\"no response available for this search\")."));
    }
    if web_results_only(&answer_text) {
        if prompt_url_chars > MAX_PROMPT_URL_CHARS {
            return Err(ai_error(
                KIND_TOO_LONG,
                &format!("Google AI Mode answered with web results only: the prompt box text is too long for it (its address is {prompt_url_chars} characters, AI Mode answers up to about 48,000). Shorten the system prompt or the glossary appended to it."),
            ));
        }
        return Err(ai_error(KIND_NO_ANSWER, "Google AI Mode answered with web results only instead of an AI answer."));
    }
    if !file_text.is_empty() {
        return Ok(file_text.to_string());
    }
    if prefer_html {
        let blocks: Vec<String> = page
            .get("codeBlocks")
            .and_then(|b| b.as_array())
            .map(|a| a.iter().filter_map(|b| b.as_str()).map(code_block_payload).collect())
            .unwrap_or_default();
        let code = blocks.into_iter().filter(|b| !b.trim().is_empty()).collect::<Vec<_>>().join("\n").trim().to_string();
        let fenced = Regex::new(r"(?s)```.*?(```|\z)").unwrap();
        let outside = clean_answer_text(&fenced.replace_all(&clean_answer_text(&answer_text), "").to_string());
        if !code.is_empty() {
            if outside.chars().count() > MAX_TEXT_OUTSIDE_CODE_BLOCK {
                // AI Mode closed the code block early; the rest is kept as plain paragraphs.
                let paragraphs = outside
                    .split('\n')
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .map(|l| format!("<p>{}</p>", l.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")))
                    .collect::<Vec<_>>()
                    .join("\n");
                return Ok(format!("{code}\n{paragraphs}"));
            }
            return Ok(code);
        }
    }
    let chosen = if prefer_markdown {
        if markdown.is_empty() { answer_text.clone() } else { markdown }
    } else if answer_text.is_empty() {
        markdown
    } else {
        answer_text
    };
    let content = clean_answer_text(&chosen);
    if content.is_empty() {
        bail!("Google AI Mode returned an empty answer. title={title:?}");
    }
    Ok(content)
}

// ---------------------------------------------------------------------------
// Files AI Mode generates for an answer ("Here is your file:")
// ---------------------------------------------------------------------------

/// `gemini_free.FILE_FOLLOW_UP_PROMPT` (owner, 2026-11-13): the second message of an HTML
/// request whose first answer came without a file.
pub const FILE_FOLLOW_UP_PROMPT: &str = "Output the same response as an HTML file.";

/// `_file_follow_up_prompt`: `GEMINI_FREE_FILE_FOLLOW_UP` replaces the text; "0" / "off" / ""
/// sends none.
pub fn file_follow_up_prompt() -> String {
    file_follow_up_from(std::env::var("GEMINI_FREE_FILE_FOLLOW_UP").ok())
}

fn file_follow_up_from(value: Option<String>) -> String {
    match value {
        None => FILE_FOLLOW_UP_PROMPT.to_string(),
        Some(value) => {
            let value = value.trim();
            if matches!(value.to_ascii_lowercase().as_str(), "" | "0" | "off" | "false" | "no") {
                String::new()
            } else {
                value.to_string()
            }
        }
    }
}

/// A file AI Mode generated for its answer is a link to this host.
pub const ANSWER_FILE_HOST_SUFFIX: &str = "usercontent.google.com";
/// Largest generated file that is read (bytes).
pub const MAX_ANSWER_FILE_BYTES: usize = 20 * 1024 * 1024;
const ANSWER_FILE_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36";

/// `_is_answer_file_url`: an https link to Google's generated-file host. The page is not
/// trusted: nothing else it links to is ever fetched.
pub fn is_answer_file_url(url: &str) -> bool {
    let Ok(parsed) = url::Url::parse(url) else {
        return false;
    };
    let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
    parsed.scheme() == "https"
        && (host == ANSWER_FILE_HOST_SUFFIX || host.ends_with(&format!(".{ANSWER_FILE_HOST_SUFFIX}")))
}

/// `_answer_file_meta`: `(mime type, file name)` of a generated-file link, read from its `agsi`
/// parameter (a base64 record that ends with both); empty strings when it holds neither.
pub fn answer_file_meta(url: &str) -> (String, String) {
    use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
    let Ok(parsed) = url::Url::parse(url) else {
        return (String::new(), String::new());
    };
    let token = parsed
        .query_pairs()
        .find(|(k, _)| k == "agsi")
        .map(|(_, v)| v.into_owned())
        .unwrap_or_default();
    // Python's urlsafe_b64decode drops characters outside the alphabet and pads the rest.
    let cleaned: String = token
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    let engine = GeneralPurpose::new(
        &base64::alphabet::URL_SAFE,
        GeneralPurposeConfig::new()
            .with_decode_allow_trailing_bits(true)
            .with_decode_padding_mode(DecodePaddingMode::Indifferent),
    );
    let Ok(bytes) = engine.decode(cleaned.as_bytes()) else {
        return (String::new(), String::new());
    };
    let raw = String::from_utf8_lossy(&bytes).to_string();
    static MIME: OnceLock<Regex> = OnceLock::new();
    static NAME: OnceLock<Regex> = OnceLock::new();
    let mime_re = MIME.get_or_init(|| {
        Regex::new(r"(?i)\b((?:text|application|image|audio|video)/[a-z0-9.+-]+)").unwrap()
    });
    let name_re = NAME.get_or_init(|| Regex::new(r"(?i)([\w .()\[\]-]+\.[a-z0-9]{1,8})\s*$").unwrap());
    let mime = mime_re
        .captures_iter(&raw)
        .last()
        .map(|c| c[1].to_lowercase())
        .unwrap_or_default();
    let name = name_re
        .captures(&raw)
        .map(|c| c[1].trim().to_string())
        .unwrap_or_default();
    (mime, name)
}

/// The generated-file links of a snapshot, in the order `_answer_file_text` reads them: the HTML
/// file first for an HTML request (otherwise the others first); images, audio and video are
/// skipped. `(url, name)`.
pub fn answer_file_candidates(page: &Value, prefer_html: bool) -> Vec<(String, String)> {
    let mut candidates: Vec<(u8, usize, String, String)> = Vec::new();
    for item in page.get("files").and_then(Value::as_array).into_iter().flatten() {
        let url = item.get("url").and_then(Value::as_str).unwrap_or("");
        if !is_answer_file_url(url) {
            continue;
        }
        let (mime, name) = answer_file_meta(url);
        if mime.starts_with("image/") || mime.starts_with("audio/") || mime.starts_with("video/") {
            continue;
        }
        let lower = name.to_lowercase();
        let is_html = mime == "text/html"
            || lower.ends_with(".html")
            || lower.ends_with(".htm")
            || lower.ends_with(".xhtml");
        let rank = if is_html == prefer_html { 0 } else { 1 };
        let order = candidates.len();
        candidates.push((rank, order, url.to_string(), name));
    }
    candidates.sort();
    candidates.into_iter().map(|(_, _, url, name)| (url, name)).collect()
}

/// `_download_answer_file`: the bytes of a file AI Mode generated (the link needs no sign-in).
pub async fn download_answer_file(url: &str) -> Result<Vec<u8>> {
    if !is_answer_file_url(url) {
        bail!("not a generated-file link");
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()?;
    let mut response = client
        .get(url)
        .header("User-Agent", ANSWER_FILE_USER_AGENT)
        .send()
        .await?
        .error_for_status()?;
    let mut data: Vec<u8> = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        data.extend_from_slice(&chunk);
        if data.len() > MAX_ANSWER_FILE_BYTES {
            bail!("the generated file is larger than 20 MB");
        }
    }
    Ok(data)
}

/// The text of one downloaded file: UTF-8 (a leading BOM dropped, bad bytes replaced), trimmed.
pub fn answer_file_bytes_to_text(bytes: &[u8]) -> String {
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    String::from_utf8_lossy(bytes).trim().to_string()
}

/// `_answer_file_text`: the text of the file AI Mode generated for this answer, "" when there is
/// none. A file that cannot be read is reported in `notes` and the page text is used.
pub async fn answer_file_text(page: &Value, prefer_html: bool, notes: &mut Vec<String>) -> String {
    for (url, name) in answer_file_candidates(page, prefer_html) {
        let label = if name.is_empty() { "answer".to_string() } else { name.clone() };
        match download_answer_file(&url).await {
            Ok(bytes) => {
                let text = answer_file_bytes_to_text(&bytes);
                if !text.is_empty() {
                    notes.push(format!(
                        "Gemini Free: read AI Mode's file {label} ({} characters)",
                        text.chars().count()
                    ));
                    return text;
                }
            }
            Err(error) => notes.push(format!("Gemini Free: could not read AI Mode's file {label}: {error}")),
        }
    }
    String::new()
}

fn has_answer_file(page: &Value) -> bool {
    page.get("files")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|item| is_answer_file_url(item.get("url").and_then(Value::as_str).unwrap_or("")))
}

/// `_html_code_and_outside`: the text of the answer's code block(s) and the answer text that is
/// not inside one.
fn html_code_and_outside(page: &Value) -> (String, String) {
    let code = page
        .get("codeBlocks")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(code_block_payload)
                .filter(|b| !b.trim().is_empty())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
        .trim()
        .to_string();
    let fenced = Regex::new(r"(?s)```.*?(```|\z)").unwrap();
    let outside = clean_answer_text(
        &fenced
            .replace_all(&clean_answer_text(str_of(page, "answerText")), "")
            .to_string(),
    );
    (code, outside)
}

/// `_needs_file_follow_up`: an HTML request got a real answer without its structure (no
/// generated file, and no HTML at all or a code block that ended early).
pub fn needs_file_follow_up(page: &Value) -> bool {
    if !page.is_object()
        || page_problem(page).is_some()
        || page.get("notAiMode").and_then(Value::as_bool).unwrap_or(false)
    {
        return false;
    }
    let answer = str_of(page, "answerText").trim();
    if answer.is_empty()
        || answer.to_ascii_lowercase().contains(NO_RESPONSE_MARKER)
        || web_results_only(answer)
        || answer.lines().any(contains_generation_failure)
    {
        return false;
    }
    if has_answer_file(page) {
        return false;
    }
    let (code, outside) = html_code_and_outside(page);
    if !code.is_empty() {
        return outside.chars().count() > MAX_TEXT_OUTSIDE_CODE_BLOCK;
    }
    static CLOSING: OnceLock<Regex> = OnceLock::new();
    let closing = CLOSING.get_or_init(|| Regex::new(r"(?i)</(?:p|div|h[1-6]|li|tr|blockquote)>").unwrap());
    closing.find_iter(answer).count() < 2
}

fn stable_ms() -> u128 {
    std::env::var("GEMINI_FREE_STABLE_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u128>().ok())
        .unwrap_or(8000)
}

// ---------------------------------------------------------------------------
// The page
// ---------------------------------------------------------------------------

struct AiModePage {
    _process: BrowserProcess,
    client: CdpClient,
}

fn parse_json_result(value: Value) -> Value {
    match value {
        Value::String(s) => serde_json::from_str::<Value>(&s).unwrap_or(Value::Null),
        other => other,
    }
}

impl AiModePage {
    async fn open(manifest: &ProviderManifest) -> Result<Self> {
        let binary = find_chromium().ok_or_else(|| {
            anyhow!("search/gemini needs Chrome/Chromium/Edge installed. Install one or set GLOSSARION_BROWSER / CHROME_PATH.")
        })?;
        let profile = profile_dir(manifest);
        std::fs::create_dir_all(&profile)?;
        let port = free_port()?;
        let mut args = vec![
            format!("--remote-debugging-port={port}"),
            format!("--user-data-dir={}", profile.display()),
            "--remote-allow-origins=*".to_string(),
            "--no-first-run".to_string(),
            "--no-default-browser-check".to_string(),
            "--disable-extensions".to_string(),
            "--disable-dev-shm-usage".to_string(),
            "--disable-blink-features=AutomationControlled".to_string(),
            "--lang=en-US".to_string(),
            "--window-size=1280,900".to_string(),
            "--headless=new".to_string(),
            "about:blank".to_string(),
        ];
        if cfg!(target_os = "linux") {
            args.insert(0, "--no-sandbox".to_string());
        }
        let process = BrowserProcess::spawn(&binary, &args, &[])?;
        wait_for_cdp(port, Duration::from_secs(25)).await?;
        let ws_url = create_page_target(port, "about:blank").await?;
        let mut client = CdpClient::connect(&ws_url).await?;
        let _ = client.call("Page.enable", json!({})).await;
        let _ = client.call("Runtime.enable", json!({})).await;
        if let Ok(version) = client.call("Browser.getVersion", json!({})).await {
            if let Some(ua) = version.get("userAgent").and_then(|v| v.as_str()) {
                if ua.contains("HeadlessChrome") {
                    let _ = client
                        .call(
                            "Emulation.setUserAgentOverride",
                            json!({"userAgent": ua.replace("HeadlessChrome", "Chrome")}),
                        )
                        .await;
                }
            }
        }
        Ok(Self { _process: process, client })
    }

    async fn run_json(&mut self, script: &str, timeout_ms: u64) -> Value {
        match self.client.evaluate(script, timeout_ms).await {
            Ok(value) => parse_json_result(value),
            Err(_) => Value::Null,
        }
    }

    async fn snapshot(&mut self) -> Value {
        self.run_json(SNAPSHOT_SCRIPT, 5000).await
    }

    /// Load the AI Mode page and wait until its prompt box (or a Google page that needs the user) shows.
    async fn load(&mut self, deadline: Instant) -> Result<Value> {
        self.client
            .call("Page.navigate", json!({"url": base_url()}))
            .await?;
        let started = Instant::now();
        loop {
            let snap = self.snapshot().await;
            if page_problem(&snap).is_some() {
                return Ok(snap);
            }
            let ready = str_of(&snap, "ready") == "complete";
            if snap.get("promptBox").and_then(|v| v.as_bool()).unwrap_or(false) {
                return Ok(snap);
            }
            if ready && started.elapsed() > Duration::from_secs(25) {
                let mut snap = snap;
                snap["notAiMode"] = json!(true);
                return Ok(snap);
            }
            if Instant::now() >= deadline {
                bail!("Google AI Mode did not load in time.");
            }
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
    }

    async fn open_menu(&mut self, seconds: u64) -> Result<Value> {
        let deadline = Instant::now() + Duration::from_secs(seconds);
        let script = menu_script();
        loop {
            let state = self.run_json(&script, 10000).await;
            if state.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
                return Ok(state);
            }
            if Instant::now() >= deadline {
                let note = if state.get("opener").and_then(|v| v.as_bool()).unwrap_or(false) {
                    ""
                } else {
                    " (its button was not found)"
                };
                bail!("AI Mode's attach / model menu did not open{note}");
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
    }

    async fn read_models(&mut self) -> Result<Vec<String>> {
        let deadline = Instant::now() + Duration::from_secs(6);
        loop {
            let state = self.open_menu(12).await?;
            let labels: Vec<String> = state
                .get("models")
                .and_then(|m| m.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|i| i.get("label").and_then(|l| l.as_str()))
                        .filter(|l| !l.is_empty())
                        .map(|l| l.to_string())
                        .collect()
                })
                .unwrap_or_default();
            if !labels.is_empty() || Instant::now() >= deadline {
                return Ok(labels);
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
    }

    async fn select_model(&mut self, choice: &str, required: bool) -> Result<String> {
        if self.open_menu(if required { 12 } else { 4 }).await.is_err() {
            if required {
                bail!("AI Mode's attach / model menu did not open");
            }
            return Ok(String::new());
        }
        let state = self.run_json(&select_model_script(choice), 10000).await;
        let ok = state.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        if !ok {
            if !required {
                return Ok(String::new());
            }
            let offered = state
                .get("models")
                .and_then(|m| m.as_array())
                .map(|a| a.iter().filter_map(|l| l.as_str()).collect::<Vec<_>>().join(", "))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "none".to_string());
            return Err(ai_error(
                KIND_SIGN_IN,
                &format!("AI Mode does not offer the model {choice:?} here (offered: {offered}). Signed out, AI Mode has one model: use the Google Login button next to the model, or pick search/{DEFAULT_MODEL}."),
            ));
        }
        if !state.get("already").and_then(|v| v.as_bool()).unwrap_or(false) {
            tokio::time::sleep(Duration::from_millis(800)).await;
        }
        Ok(state.get("label").and_then(|l| l.as_str()).unwrap_or(choice).to_string())
    }

    async fn attach_files(&mut self, files: &[AttachedFile], deadline: Instant) -> Result<()> {
        for (index, file) in files.iter().enumerate() {
            let encoded = STANDARD.encode(&file.data);
            let chars: Vec<char> = encoded.chars().collect();
            let mut sent = 0usize;
            let mut start = 0usize;
            loop {
                let end = (start + FILE_CHUNK_CHARS).min(chars.len());
                let piece: String = chars[start..end].iter().collect();
                sent += piece.len();
                let held = self.client.evaluate(&stage_file_script(index, file, &piece), 20000).await;
                let held = held.ok().and_then(|v| v.as_f64()).map(|f| f as i64).unwrap_or(-1);
                if held != sent as i64 {
                    let detail = if held < 0 {
                        "the page did not answer".to_string()
                    } else {
                        format!("the page holds {held} of {sent} characters")
                    };
                    return Err(ai_error(
                        KIND_UPLOAD,
                        &format!("The attachment {} did not reach the AI Mode page whole ({detail}).", file.name),
                    ));
                }
                start = end;
                if start >= chars.len() {
                    break;
                }
            }
        }
        let names: Vec<String> = files.iter().map(|f| f.name.clone()).collect();
        for kind in ["file", "image"] {
            if !files.iter().any(|f| f.kind == kind) {
                continue;
            }
            self.open_menu(12).await?;
            let state = self.run_json(&attach_script(kind), 20000).await;
            if !state.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
                let detail = state.get("error").and_then(|e| e.as_str()).unwrap_or("AI Mode file input not found");
                return Err(ai_error(KIND_UPLOAD, detail));
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        let upload_deadline = (Instant::now() + Duration::from_secs(90)).min(deadline);
        let mut chips_since: Option<Instant> = None;
        loop {
            let state = self.run_json(&upload_state_script(&names), 10000).await;
            let chips: Vec<String> = state
                .get("chips")
                .and_then(|c| c.as_array())
                .map(|a| a.iter().filter_map(|c| c.as_str()).map(|c| c.to_string()).collect())
                .unwrap_or_default();
            let uploads = state.get("uploads").and_then(|u| u.as_i64()).unwrap_or(-1);
            if chips.len() >= names.len() {
                let since = *chips_since.get_or_insert_with(Instant::now);
                if uploads >= names.len() as i64 || since.elapsed() >= Duration::from_secs(15) {
                    return Ok(());
                }
            }
            if Instant::now() >= upload_deadline {
                let missing: Vec<&String> = names.iter().filter(|n| !chips.contains(n)).collect();
                let list = if missing.is_empty() {
                    "s".to_string()
                } else {
                    format!(" {}", missing.iter().map(|m| m.as_str()).collect::<Vec<_>>().join(", "))
                };
                return Err(ai_error(KIND_UPLOAD, &format!("Google AI Mode did not take the attachment{list} within 90s.")));
            }
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
    }

    async fn wait_for_answer(&mut self, deadline: Instant) -> Result<Value> {
        let stable_ms: u128 = 8000;
        let started = Instant::now();
        let mut last_answer = String::new();
        let mut last_change = Instant::now();
        let mut last = Value::Null;
        while Instant::now() < deadline {
            let result = self.snapshot().await;
            if !result.is_null() {
                last = result.clone();
            }
            if page_problem(&result).is_some() {
                return Ok(result);
            }
            let answer = str_of(&result, "answerText").to_string();
            if contains_generation_failure(&answer) {
                return Ok(result);
            }
            if answer != last_answer {
                last_answer = answer.clone();
                last_change = Instant::now();
            }
            let found = result.get("answerFound").and_then(|v| v.as_bool()).unwrap_or(false);
            if found && !answer.is_empty() {
                let pending = result.get("pending").and_then(|v| v.as_i64()).unwrap_or(0);
                let stable = last_change.elapsed().as_millis() >= stable_ms && pending == 0;
                if result.get("complete").and_then(|v| v.as_bool()).unwrap_or(false) || stable {
                    tokio::time::sleep(Duration::from_millis(400)).await;
                    let fin = self.snapshot().await;
                    if fin.get("answerFound").and_then(|v| v.as_bool()).unwrap_or(false)
                        && !str_of(&fin, "answerText").is_empty()
                    {
                        return Ok(fin);
                    }
                    return Ok(result);
                }
            }
            let not_ai = !result.get("aiMode").and_then(|v| v.as_bool()).unwrap_or(false)
                && !result.get("promptBox").and_then(|v| v.as_bool()).unwrap_or(false)
                && str_of(&result, "ready") == "complete";
            if !result.is_null() && not_ai && started.elapsed() >= Duration::from_secs(25) {
                let mut result = result;
                result["notAiMode"] = json!(true);
                return Ok(result);
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        let title = str_of(&last, "title").to_string();
        bail!(
            "Google AI Mode did not finish an answer in {}s. title={title:?}",
            deadline.saturating_duration_since(started).as_secs().max(1)
        )
    }

    /// `_ask_for_answer_file`: type `follow_up` into the same conversation and wait for the file
    /// of the new answer. Returns `(state, files)`; never fails for the page's sake (without a
    /// file the first answer is used as it is).
    async fn ask_for_answer_file(
        &mut self,
        follow_up: &str,
        first: &Value,
        deadline: Instant,
    ) -> (String, Vec<Value>) {
        let before = first.get("answerCount").and_then(Value::as_i64).unwrap_or(0);
        let set = self.run_json(&set_prompt_script(follow_up), 15000).await;
        if !set.get("ok").and_then(Value::as_bool).unwrap_or(false) {
            return ("no prompt box for the follow-up".into(), Vec::new());
        }
        let click_deadline = Instant::now() + Duration::from_secs(10);
        let mut clicked = false;
        while Instant::now() < click_deadline && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(250)).await;
            if self
                .run_json(CLICK_SEND_SCRIPT, 10000)
                .await
                .get("ok")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                clicked = true;
                break;
            }
        }
        if !clicked {
            return ("the follow-up could not be sent".into(), Vec::new());
        }
        let stable = stable_ms();
        let first_text = str_of(first, "answerText").to_string();
        let mut last_answer = String::new();
        let mut last_change = Instant::now();
        while Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let snapshot = self.snapshot().await;
            if snapshot.is_null() {
                continue;
            }
            if page_problem(&snapshot).is_some() {
                return ("the page needed the user during the follow-up".into(), Vec::new());
            }
            let answer = str_of(&snapshot, "answerText").to_string();
            let count = snapshot.get("answerCount").and_then(Value::as_i64).unwrap_or(0);
            let new_answer = count > before || (!answer.is_empty() && answer != first_text);
            if !new_answer || answer.is_empty() {
                continue;
            }
            let files: Vec<Value> = snapshot
                .get("files")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|item| is_answer_file_url(item.get("url").and_then(Value::as_str).unwrap_or("")))
                .cloned()
                .collect();
            if !files.is_empty() {
                return ("file".into(), files);
            }
            if answer != last_answer {
                last_answer = answer;
                last_change = Instant::now();
            } else if last_change.elapsed().as_millis() >= stable
                && snapshot.get("pending").and_then(Value::as_i64).unwrap_or(0) == 0
            {
                return ("the follow-up answer had no file".into(), Vec::new());
            }
        }
        ("the follow-up did not finish in time".into(), Vec::new())
    }
}

pub struct SearchGeminiAdapter {
    pub manifest: ProviderManifest,
}

async fn submit(
    page: &mut AiModePage,
    request: &AiModeRequest,
    on_delta: &Option<StreamCallback>,
    deadline: Instant,
) -> Result<Value> {
    let status = |text: &str| {
        if let Some(cb) = on_delta {
            cb(StreamDelta::Status(text.to_string()));
        }
    };
    status("search/gemini: opening google.com AI Mode...");
    let first = page.load(deadline).await?;
    if page_problem(&first).is_some() || first.get("notAiMode").and_then(|v| v.as_bool()).unwrap_or(false) {
        return Ok(first);
    }
    let required = !request.model.is_empty();
    let choice = if required { request.model.as_str() } else { AUTO_MODEL };
    let label = page.select_model(choice, required).await?;
    if !label.is_empty() {
        status(&format!("search/gemini: model {label}"));
    }
    if !request.files.is_empty() {
        status("search/gemini: attaching files...");
        page.attach_files(&request.files, deadline).await?;
    } else {
        let closed = page.run_json(&close_menu_script(), 10000).await;
        if closed.get("clicked").and_then(|v| v.as_bool()).unwrap_or(false) {
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
    }
    let set = page.run_json(&set_prompt_script(&request.prompt), 15000).await;
    if !set.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
        let detail = set.get("error").and_then(|e| e.as_str()).unwrap_or("AI Mode textarea not found");
        bail!("{detail}");
    }
    let click_deadline = Instant::now() + Duration::from_secs(10);
    let mut clicked = false;
    while Instant::now() < click_deadline {
        tokio::time::sleep(Duration::from_millis(250)).await;
        let state = page.run_json(CLICK_SEND_SCRIPT, 10000).await;
        if state.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            clicked = true;
            break;
        }
    }
    if !clicked {
        bail!("AI Mode send button not ready");
    }
    status("search/gemini: waiting for the answer...");
    let mut result = page.wait_for_answer(deadline).await?;
    if !request.file_follow_up.is_empty() && needs_file_follow_up(&result) {
        status("search/gemini: asking AI Mode for the answer as an HTML file...");
        let (state, files) = page
            .ask_for_answer_file(&request.file_follow_up, &result, deadline)
            .await;
        status(&format!("search/gemini: file follow-up: {state}"));
        result["file_follow_up"] = json!(state);
        if !files.is_empty() {
            // The first answer stays the page text; the file of the second one is the result.
            result["files"] = Value::Array(files);
        }
    }
    Ok(result)
}

#[async_trait]
impl ModelProvider for SearchGeminiAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let request = build_request(&req)?;
        if request.prompt.trim().is_empty() && request.files.is_empty() {
            bail!("search/gemini: empty prompt");
        }
        let timeout = Duration::from_secs(req.read_timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS).clamp(30, 900));
        let deadline = Instant::now() + timeout;
        let _guard = browser_lock().lock().await;
        let mut page = AiModePage::open(&self.manifest).await?;
        let snapshot = submit(&mut page, &request, &on_delta, deadline).await?;
        // A file AI Mode generated is the answer itself.
        let mut notes = Vec::new();
        let file_text = answer_file_text(&snapshot, request.expects_html, &mut notes).await;
        if let Some(cb) = &on_delta {
            for note in &notes {
                cb(StreamDelta::Status(note.clone()));
            }
        }
        let content = extract_content_with_file(
            &snapshot,
            request.expects_html,
            request.expects_markdown,
            request.prompt_url_chars,
            &file_text,
        )?;
        if let Some(cb) = &on_delta {
            cb(StreamDelta::Content(content.clone()));
        }
        Ok(CompletionResponse {
            text: content.clone(),
            thinking_text: String::new(),
            raw_text: content,
            model: req.model.clone(),
            input_tokens: None,
            output_tokens: None,
            reasoning_tokens: None,
            cached_tokens: None,
            finish_reason: Some("stop".to_string()),
            ttft_ms: None,
            was_streamed: false,
            forced_truncated: false,
        })
    }

    async fn list_models(
        &self,
        _api_key: &str,
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        let _guard = browser_lock().lock().await;
        let mut page = AiModePage::open(&self.manifest).await?;
        let deadline = Instant::now() + Duration::from_secs(60);
        let first = page.load(deadline).await?;
        if page_problem(&first).is_some() {
            bail!("{}", page_problem(&first).map(|p| p.1).unwrap_or("AI Mode is not available"));
        }
        let labels = page.read_models().await?;
        Ok(model_ids(&labels)
            .into_iter()
            .map(|id| ModelEntry {
                id,
                provider: self.manifest.id.clone(),
                polled: true,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::ChatMessage;

    fn req(system: &str, user: &str) -> CompletionRequest {
        CompletionRequest {
            model: "search/gemini".into(),
            system_prompt: system.into(),
            messages: vec![ChatMessage { role: "user".into(), content: user.into() }],
            ..Default::default()
        }
    }

    #[test]
    fn model_names_map_to_menu_choices() {
        assert_eq!(model_choice("search/gemini").unwrap(), "");
        assert_eq!(model_choice("gemini-4-carbon").unwrap(), "4 carbon");
        assert_eq!(model_choice("search/gemini-3.8-flash").unwrap(), "3.8 flash");
        assert!(model_choice("search/other").is_err());
    }

    #[test]
    fn menu_labels_become_model_ids() {
        let labels = vec!["Auto".to_string(), "4 Carbon \u{2022} Most complex work".to_string()];
        assert_eq!(model_ids(&labels), vec!["search/gemini", "search/gemini-4-carbon"]);
    }

    #[test]
    fn short_text_is_typed_and_long_or_html_text_is_attached() {
        let short = build_request(&req("Translate.", "Hello")).unwrap();
        assert_eq!(short.prompt, "Translate.\n\nHello");
        assert!(short.files.is_empty());
        let html = build_request(&req("Translate.", "<p>Hello</p>")).unwrap();
        assert_eq!(html.prompt, "Translate.");
        assert_eq!(html.files[0].name, HTML_FILE_NAME);
        assert!(html.expects_html);
        let long = build_request(&req("Translate.", &"a".repeat(3000))).unwrap();
        assert_eq!(long.files[0].name, TEXT_FILE_NAME);
    }

    #[test]
    fn a_huge_system_prompt_moves_into_a_file() {
        let system = (0..400).map(|i| format!("Rule {i}: {}", "x".repeat(300))).collect::<Vec<_>>().join("\n\n");
        let built = build_request(&req(&system, "Hello")).unwrap();
        assert_eq!(built.files[0].name, INSTRUCTIONS_FILE_NAME);
        assert!(build_search_url(&built.prompt).chars().count() <= MAX_PROMPT_URL_CHARS);
    }

    #[test]
    fn google_pages_become_named_problems() {
        let blocked = json!({"url": "https://www.google.com/sorry/index", "text": ""});
        assert_eq!(page_problem(&blocked).unwrap().0, KIND_VERIFICATION);
        let consent = json!({"url": "https://consent.google.com/x", "text": ""});
        assert_eq!(page_problem(&consent).unwrap().0, KIND_CONSENT);
        let ok = json!({"url": "https://www.google.com/search?udm=50", "text": "hello"});
        assert!(page_problem(&ok).is_none());
    }

    #[test]
    fn answers_are_extracted_and_failures_named() {
        let page = json!({"url": "https://www.google.com/search", "answerText": "Hello\nAI can make mistakes", "answerMarkdown": ""});
        assert_eq!(extract_content(&page, false, false, 0).unwrap(), "Hello");
        let web = json!({"url": "https://www.google.com/search", "answerText": "12 sites"});
        assert!(extract_content(&web, false, false, 50000).unwrap_err().to_string().contains(KIND_TOO_LONG));
        let html = json!({"url": "https://www.google.com/search", "answerText": "x", "codeBlocks": ["<p>a</p>\n```\ntrailing"]});
        assert_eq!(extract_content(&html, true, false, 0).unwrap(), "<p>a</p>");
    }

    const HTML_FILE: &str = "https://contribution.usercontent.google.com/download?c=x&agsi=CAESCXRleHQvSHRtbBoMY2hhcHRlci5odG1s";
    const IMAGE_FILE: &str = "https://contribution.usercontent.google.com/download?c=y&agsi=EgppbWFnZS9wbmcaB3BpYy5wbmc";
    const TEXT_FILE: &str = "https://contribution.usercontent.google.com/download?c=z&agsi=AQJ0ZXh0L3BsYWluA25vdGVzLnR4dA";

    #[test]
    fn generated_file_links_are_recognised_and_read_from_agsi() {
        assert!(is_answer_file_url(HTML_FILE));
        assert!(is_answer_file_url("https://usercontent.google.com/x"));
        assert!(!is_answer_file_url("http://contribution.usercontent.google.com/x"));
        assert!(!is_answer_file_url("https://evilusercontent.google.com.example/x"));
        assert!(!is_answer_file_url("https://www.google.com/search"));
        assert_eq!(answer_file_meta(HTML_FILE), ("text/html".into(), "chapter.html".into()));
        assert_eq!(answer_file_meta(IMAGE_FILE), ("image/png".into(), "pic.png".into()));
        assert_eq!(answer_file_meta(TEXT_FILE), ("text/plain".into(), "notes.txt".into()));
        assert_eq!(answer_file_meta("https://x.usercontent.google.com/d"), (String::new(), String::new()));
    }

    #[test]
    fn html_requests_read_the_html_file_first_and_skip_images() {
        let page = json!({"files": [
            {"url": TEXT_FILE}, {"url": IMAGE_FILE}, {"url": HTML_FILE},
            {"url": "https://example.com/chapter.html"}
        ]});
        let html_first: Vec<String> = answer_file_candidates(&page, true).into_iter().map(|c| c.0).collect();
        assert_eq!(html_first, vec![HTML_FILE.to_string(), TEXT_FILE.to_string()]);
        let text_first: Vec<String> = answer_file_candidates(&page, false).into_iter().map(|c| c.0).collect();
        assert_eq!(text_first, vec![TEXT_FILE.to_string(), HTML_FILE.to_string()]);
        assert_eq!(answer_file_bytes_to_text(b"\xEF\xBB\xBF <p>Hi</p>\n"), "<p>Hi</p>");
    }

    #[test]
    fn a_generated_file_is_the_answer() {
        let page = json!({"url": "https://www.google.com/search", "answerText": "Here is your file:", "codeBlocks": []});
        assert_eq!(
            extract_content_with_file(&page, true, false, 0, "<p>Whole chapter</p>").unwrap(),
            "<p>Whole chapter</p>"
        );
        // A page that is not an answer still fails first.
        let blocked = json!({"url": "https://www.google.com/sorry/index", "text": ""});
        assert!(extract_content_with_file(&blocked, true, false, 0, "<p>x</p>").is_err());
    }

    #[test]
    fn html_answers_without_structure_get_the_file_follow_up() {
        assert_eq!(file_follow_up_from(None), FILE_FOLLOW_UP_PROMPT);
        assert_eq!(file_follow_up_from(Some(" off ".into())), "");
        assert_eq!(file_follow_up_from(Some("Give me that as an .html file".into())), "Give me that as an .html file");
        if std::env::var("GEMINI_FREE_FILE_FOLLOW_UP").is_err() {
            assert_eq!(
                build_request(&req("Translate.", "<p>Hello</p>")).unwrap().file_follow_up,
                FILE_FOLLOW_UP_PROMPT
            );
        }
        assert!(build_request(&req("Translate.", "Hello")).unwrap().file_follow_up.is_empty());

        let base = |answer: &str| json!({"url": "https://www.google.com/search", "answerText": answer});
        // Plain text: no tags at all.
        assert!(needs_file_follow_up(&base("Chapter one\nHe walked.")));
        // The answer shows its tags: structure enough.
        assert!(!needs_file_follow_up(&base("<p>a</p>\n<p>b</p>")));
        // A whole code block is structure enough; one that ended early is not.
        let mut whole = base("```html\n<p>a</p>\n```");
        whole["codeBlocks"] = json!(["<p>a</p>"]);
        assert!(!needs_file_follow_up(&whole));
        let mut early = base(&format!("```html\n<p>a</p>\n```\n{}", "rest of the chapter. ".repeat(30)));
        early["codeBlocks"] = json!(["<p>a</p>"]);
        assert!(needs_file_follow_up(&early));
        // Already a file, or no real answer: no follow-up.
        let mut with_file = base("Here is your file:");
        with_file["files"] = json!([{"url": HTML_FILE}]);
        assert!(!needs_file_follow_up(&with_file));
        assert!(!needs_file_follow_up(&base("12 sites")));
        assert!(!needs_file_follow_up(&base("")));
    }

    #[test]
    fn long_one_line_html_gets_block_breaks() {
        let line = format!("<p>{}</p><p>b</p>", "a".repeat(2000));
        assert!(one_block_per_line(&line).contains("</p>\n<p>"));
        assert_eq!(one_block_per_line("<p>a</p><p>b</p>"), "<p>a</p><p>b</p>");
    }
}
