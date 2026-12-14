use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{connect_async, MaybeTlsStream, WebSocketStream};

use crate::manifest::{AuthConfig, ProviderManifest};

use super::token_store::{self, TokenFile};

#[async_trait]
pub trait BrowserTokenProvider: Send + Sync {
    async fn mint_hcaptcha_token(&self, page_url: &str, sitekey: &str) -> Result<String>;
}

static PROVIDER: OnceLock<Arc<dyn BrowserTokenProvider>> = OnceLock::new();

const BROWSER_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) \
    AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";
const CAPTCHA_MAX_ATTEMPTS: usize = 3;
const CAPTCHA_DOCUMENT_STABLE: Duration = Duration::from_millis(1500);
const OPERA_ARIA_DEFAULT_EXTENSION_ID: &str = "jifbgnmbgbdiedhdecealmlgmekpagde";

static OPERA_MINT_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

fn opera_mint_lock() -> &'static tokio::sync::Mutex<()> {
    OPERA_MINT_LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

fn env_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "debug"
            )
        })
        .unwrap_or(false)
}

fn debug_log(env_name: &str, message: impl AsRef<str>) {
    if env_truthy(env_name) {
        eprintln!("[{env_name}] {}", message.as_ref());
    }
}

pub fn set_browser_token_provider(provider: Arc<dyn BrowserTokenProvider>) {
    let _ = PROVIDER.set(provider);
}

pub fn browser_token_provider() -> Option<Arc<dyn BrowserTokenProvider>> {
    PROVIDER.get().cloned()
}

/// Default Chromium-based provider. Launches a headless browser, navigates to
/// the NVIDIA Build page and executes the invisible hCaptcha challenge.
pub struct ChromiumTokenProvider;

#[async_trait]
impl BrowserTokenProvider for ChromiumTokenProvider {
    async fn mint_hcaptcha_token(&self, page_url: &str, sitekey: &str) -> Result<String> {
        let binary = find_chromium().ok_or_else(|| {
            anyhow!(
                "AuthND needs Chrome/Chromium/Edge for the captcha. Install one, or set \
                 AUTHND_BROWSER to its executable."
            )
        })?;
        // Token Subprocess Limit / Auto Token Helper Limits: at most that many helper browsers at
        // once (`_get_configured_gate(AUTHND_TOKEN_SUBPROCESS_CONCURRENCY)`); each one gets its own
        // profile folder so parallel token flows never share one.
        let (_, subprocess_limit) = crate::http_settings::current().authnd_token_limits();
        let _helper = crate::http_settings::configured_gate("authnd_token_subprocess", subprocess_limit)
            .acquire_owned()
            .await
            .map_err(|_| anyhow!("AuthND helper gate closed"))?;
        let port = free_port()?;
        let profile = std::env::temp_dir()
            .join(format!("glossarion_authnd_{}_{port}", std::process::id()));
        let _ = std::fs::create_dir_all(&profile);
        let headless = std::env::var("AUTHND_BROWSER_HEADLESS")
            .map(|value| value.trim() != "0" && !value.trim().eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let mut args = vec![
            format!("--remote-debugging-port={port}"),
            format!("--user-data-dir={}", profile.display()),
            format!("--user-agent={BROWSER_USER_AGENT}"),
            "--remote-allow-origins=*".into(),
            "--no-first-run".into(),
            "--no-default-browser-check".into(),
            "--disable-extensions".into(),
            "--disable-dev-shm-usage".into(),
            "--disable-gpu".into(),
            "--disable-blink-features=AutomationControlled".into(),
            "--lang=en-US".into(),
            "--window-size=1280,900".into(),
            "about:blank".into(),
        ];
        if headless {
            args.insert(args.len() - 2, "--headless=new".into());
        } else {
            args.insert(args.len() - 2, "--window-position=-32000,-32000".into());
        }
        if cfg!(target_os = "linux") {
            args.insert(0, "--no-sandbox".into());
        }
        debug_log(
            "AUTHND_DEBUG",
            format!(
                "launching authnd browser {} (headless={headless}, port={port})",
                binary.display()
            ),
        );
        let mut process = BrowserProcess::spawn(&binary, &args, &[])?;
        let result = async {
            wait_for_cdp(port, Duration::from_secs(25)).await?;
            let ws_url = create_page_target(port, page_url).await?;
            debug_log("AUTHND_DEBUG", format!("authnd page target: {ws_url}"));
            let mut client = CdpClient::connect(&ws_url).await?;
            let _ = client.call("Page.enable", json!({})).await;
            let _ = client.call("Runtime.enable", json!({})).await;
            wait_for_stable_document(&mut client, Duration::from_secs(25)).await?;

            let expression = captcha_script(page_url, sitekey);
            let mut last_error: Option<anyhow::Error> = None;
            for attempt in 1..=CAPTCHA_MAX_ATTEMPTS {
                if attempt > 1 {
                    debug_log(
                        "AUTHND_DEBUG",
                        format!("authnd captcha retry {attempt}/{CAPTCHA_MAX_ATTEMPTS}"),
                    );
                    let _ = client
                        .call("Page.navigate", json!({ "url": page_url }))
                        .await;
                    let _ = wait_for_stable_document(&mut client, Duration::from_secs(25)).await;
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
                match client.evaluate(&expression, 180_000).await {
                    Ok(value) => match extract_token(value) {
                        Ok(token) => {
                            debug_log(
                                "AUTHND_DEBUG",
                                format!("authnd captcha token acquired (len={})", token.len()),
                            );
                            return Ok(token);
                        }
                        Err(error) => {
                            debug_log("AUTHND_DEBUG", format!("authnd captcha: {error}"));
                            last_error = Some(error);
                        }
                    },
                    Err(error) => {
                        debug_log("AUTHND_DEBUG", format!("authnd captcha evaluate: {error}"));
                        last_error = Some(error);
                    }
                }
            }
            Err(last_error.unwrap_or_else(|| anyhow!("AuthND hCaptcha returned no token")))
        }
        .await;
        process.kill();
        let _ = std::fs::remove_dir_all(&profile);
        result
    }
}

/// Mint an Opera Ask AI token by briefly launching Opera and evaluating its
/// identity API over CDP. Returns a cached token when it is still fresh.
pub async fn opera_token(manifest: &ProviderManifest) -> Result<String> {
    opera_token_inner(manifest, false).await
}

pub async fn opera_token_force(manifest: &ProviderManifest) -> Result<String> {
    opera_token_inner(manifest, true).await
}

async fn opera_token_inner(manifest: &ProviderManifest, force: bool) -> Result<String> {
    let auth = manifest
        .auth
        .as_ref()
        .ok_or_else(|| anyhow!("Opera provider has no auth configuration"))?;

    if let Ok(direct) = std::env::var("OPERA_ARIA_ACCESS_TOKEN") {
        let direct = direct.trim().to_string();
        if !direct.is_empty() {
            save_opera_token(manifest, auth, &direct)?;
            return Ok(direct);
        }
    }

    if !force {
        let path = token_store::token_path(manifest, auth)?;
        if let Some(tokens) = token_store::read_tokens(&path) {
            if !tokens.access_token.is_empty()
                && tokens
                    .expires_at
                    .map(|exp| exp > chrono::Utc::now().timestamp() as f64 + 120.0)
                    .unwrap_or(false)
            {
                return Ok(tokens.access_token);
            }
        }
    }

    let binary = find_opera(manifest, auth).ok_or_else(|| {
        anyhow!(
            "Opera is not installed (or not found). Install Opera/Opera GX or set OPERA_ARIA_BINARY."
        )
    })?;

    let _guard = opera_mint_lock().lock().await;
    if !force {
        let path = token_store::token_path(manifest, auth)?;
        if let Some(tokens) = token_store::read_tokens(&path) {
            if !tokens.access_token.is_empty()
                && tokens
                    .expires_at
                    .map(|exp| exp > chrono::Utc::now().timestamp() as f64 + 120.0)
                    .unwrap_or(false)
            {
                return Ok(tokens.access_token);
            }
        }
    }

    let headless_pref = std::env::var("OPERA_ARIA_HEADLESS")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let modes: Vec<bool> = if headless_pref {
        vec![true, false]
    } else {
        vec![false]
    };
    let mut last_err: Option<anyhow::Error> = None;
    for headless in modes {
        debug_log(
            "OPERA_ARIA_DEBUG",
            format!("launching Opera (headless={headless})"),
        );
        match mint_opera_once(manifest, auth, &binary, headless).await {
            Ok(token) => {
                save_opera_token(manifest, auth, &token)?;
                return Ok(token);
            }
            Err(err) => {
                debug_log("OPERA_ARIA_DEBUG", format!("Opera attempt failed: {err}"));
                last_err = Some(err);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("Opera token minting failed")))
}

async fn mint_opera_once(
    manifest: &ProviderManifest,
    auth: &AuthConfig,
    binary: &Path,
    headless: bool,
) -> Result<String> {
    let port = free_port()?;
    let profile = manifest
        .auth_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir())
        .join("opera_aria_profile");
    let _ = std::fs::create_dir_all(&profile);
    let mut args = vec![
        format!("--remote-debugging-port={port}"),
        format!("--user-data-dir={}", profile.display()),
        "--remote-allow-origins=*".into(),
        "--no-first-run".into(),
        "--no-default-browser-check".into(),
        "--disable-dev-shm-usage".into(),
        "--disable-gpu".into(),
    ];
    if headless {
        args.push("--headless=new".into());
    } else {
        args.push("--window-position=-32000,-32000".into());
        args.push("--window-size=1,1".into());
    }
    if cfg!(target_os = "linux") {
        args.insert(0, "--no-sandbox".into());
    }
    let mut envs = Vec::new();
    if cfg!(target_os = "linux") && std::env::var("DISPLAY").is_err() {
        envs.push(("DISPLAY".to_string(), ":1".to_string()));
    }
    let mut process = BrowserProcess::spawn(binary, &args, &envs)?;
    let result = async {
        wait_for_cdp(port, Duration::from_secs(25)).await?;
        let ext_id = std::env::var("OPERA_ARIA_EXTENSION_ID")
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| {
                let configured = auth.opera_extension_id.trim();
                if configured.is_empty() {
                    OPERA_ARIA_DEFAULT_EXTENSION_ID.to_string()
                } else {
                    configured.to_string()
                }
            });
        debug_log(
            "OPERA_ARIA_DEBUG",
            format!("waiting for Opera extension worker {ext_id}"),
        );
        let ws_url = wait_for_worker(port, &ext_id, Duration::from_secs(25)).await?;
        debug_log("OPERA_ARIA_DEBUG", format!("Opera worker target: {ws_url}"));
        let mut client = CdpClient::connect(&ws_url).await?;
        let _ = client.call("Runtime.enable", json!({})).await;
        let value = client
            .evaluate(
                "opr.operaIdentityPrivate.getAccessToken(false, 'user:read shodan:aria', true)",
                30_000,
            )
            .await?;
        debug_log(
            "OPERA_ARIA_DEBUG",
            format!(
                "getAccessToken returned {} (token field present: {})",
                match &value {
                    Value::String(_) => "string",
                    Value::Object(_) => "object",
                    Value::Null => "null",
                    Value::Bool(_) => "bool",
                    Value::Number(_) => "number",
                    Value::Array(_) => "array",
                },
                value.get("token").is_some()
            ),
        );
        extract_opera_token(value)
    }
    .await;
    process.kill();
    result
}

fn save_opera_token(manifest: &ProviderManifest, auth: &AuthConfig, token: &str) -> Result<()> {
    let path = token_store::token_path(manifest, auth)?;
    let expires_at = token_store::decode_jwt_payload(token)
        .and_then(|payload| payload.get("exp").and_then(|v| v.as_f64()))
        .unwrap_or_else(|| chrono::Utc::now().timestamp() as f64 + 3600.0);
    token_store::write_tokens(
        &path,
        &TokenFile {
            access_token: token.to_string(),
            expires_at: Some(expires_at),
            ..Default::default()
        },
    )
}

fn extract_opera_token(value: Value) -> Result<String> {
    if let Some(token) = value.as_str() {
        if !token.is_empty() {
            return Ok(token.to_string());
        }
    }
    for pointer in [
        "/token",
        "/value/token",
        "/result/token",
        "/result/value/token",
    ] {
        if let Some(token) = value
            .pointer(pointer)
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            return Ok(token.to_string());
        }
    }
    if let Some(token) = value
        .pointer("/value")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        return Ok(token.to_string());
    }
    Err(anyhow!("Opera did not return an access token"))
}

fn extract_token(value: Value) -> Result<String> {
    if let Some(token) = value.as_str() {
        if !token.is_empty() {
            return Ok(token.to_string());
        }
    }
    for pointer in ["/token", "/value", "/result"] {
        if let Some(token) = value
            .pointer(pointer)
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            return Ok(token.to_string());
        }
    }
    Err(anyhow!("hCaptcha returned an empty token"))
}

fn captcha_script(_page_url: &str, sitekey: &str) -> String {
    let sitekey = serde_json::to_string(sitekey).unwrap_or_else(|_| "\"\"".into());
    format!(
        r#"(async () => {{
  const sitekey = {sitekey};
  const timeoutMs = 120000;
  const start = Date.now();
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  function loadScript() {{
    return new Promise((resolve, reject) => {{
      if (window.hcaptcha) return resolve();
      const existing = document.querySelector("script[src*='hcaptcha.com/1/api.js']");
      if (existing) {{
        existing.addEventListener('load', () => resolve(), {{once: true}});
        existing.addEventListener('error', () => reject(new Error('hcaptcha script failed')), {{once: true}});
        return;
      }}
      const s = document.createElement('script');
      const onload = '__authndHcaptchaOnload_' + Math.random().toString(36).slice(2);
      window[onload] = () => resolve();
      s.src = 'https://js.hcaptcha.com/1/api.js?render=explicit&onload=' + encodeURIComponent(onload);
      s.async = true;
      s.defer = true;
      s.onerror = () => reject(new Error('hcaptcha script failed'));
      document.head.appendChild(s);
    }});
  }}
  await loadScript();
  while (!(window.hcaptcha && window.hcaptcha.render && window.hcaptcha.execute)) {{
    if (Date.now() - start > timeoutMs) throw new Error('timeout waiting for hcaptcha');
    await sleep(100);
  }}
  let container = document.getElementById('__authnd_hcaptcha');
  if (!container) {{
    container = document.createElement('div');
    container.id = '__authnd_hcaptcha';
    container.style.position = 'fixed';
    container.style.left = '-10000px';
    container.style.top = '0';
    (document.body || document.documentElement).appendChild(container);
  }}
  let widgetId = window.__authndWidgetId;
  if (widgetId === undefined || widgetId === null) {{
    widgetId = window.hcaptcha.render(container, {{sitekey, size: 'invisible'}});
    window.__authndWidgetId = widgetId;
  }}
  let token = '';
  try {{
    const exec = await window.hcaptcha.execute(widgetId, {{async: true}});
    token = (exec && exec.response) || window.hcaptcha.getResponse(widgetId) || '';
  }} catch (error) {{
    token = window.hcaptcha.getResponse(widgetId) || '';
  }}
  const waitStart = Date.now();
  while (!token && Date.now() - waitStart < 30000) {{
    await sleep(250);
    token = window.hcaptcha.getResponse(widgetId) || '';
  }}
  if (!token) throw new Error('empty hcaptcha token');
  return token;
}})()"#
    )
}

pub(crate) fn wait_for_cdp(port: u16, timeout: Duration) -> impl std::future::Future<Output = Result<()>> {
    async move {
        let client = crate::adapter::shared_auth_client();
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Ok(resp) = client
                .get(format!("http://127.0.0.1:{port}/json/version"))
                .timeout(Duration::from_secs(2))
                .send()
                .await
            {
                if resp.status().is_success() {
                    return Ok(());
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        bail!("Browser did not open the debugging port in time")
    }
}

pub(crate) async fn create_page_target(port: u16, page_url: &str) -> Result<String> {
    let client = crate::adapter::shared_auth_client();
    let resp = client
        .put(format!("http://127.0.0.1:{port}/json/new?{page_url}"))
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .context("Opening browser tab")?;
    if resp.status().is_success() {
        let target: Value = resp.json().await.context("Reading browser target")?;
        if let Some(ws) = target.get("webSocketDebuggerUrl").and_then(|v| v.as_str()) {
            return Ok(ws.to_string());
        }
    }
    // Fallback: use the first page target.
    let list: Value = client
        .get(format!("http://127.0.0.1:{port}/json"))
        .timeout(Duration::from_secs(10))
        .send()
        .await?
        .json()
        .await?;
    if let Some(arr) = list.as_array() {
        for item in arr {
            if item.get("type").and_then(|v| v.as_str()) == Some("page") {
                if let Some(ws) = item.get("webSocketDebuggerUrl").and_then(|v| v.as_str()) {
                    return Ok(ws.to_string());
                }
            }
        }
    }
    bail!("Could not find a browser page target")
}

async fn wait_for_worker(port: u16, ext_id: &str, timeout: Duration) -> Result<String> {
    let client = crate::adapter::shared_auth_client();
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(resp) = client
            .get(format!("http://127.0.0.1:{port}/json"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            if let Ok(list) = resp.json::<Value>().await {
                if let Some(arr) = list.as_array() {
                    for item in arr {
                        let url = item.get("url").and_then(|v| v.as_str()).unwrap_or("");
                        let kind = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        if url.contains(ext_id)
                            && matches!(kind, "service_worker" | "background_page" | "worker")
                        {
                            if let Some(ws) =
                                item.get("webSocketDebuggerUrl").and_then(|v| v.as_str())
                            {
                                return Ok(ws.to_string());
                            }
                        }
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    bail!("Opera's Aria worker did not appear")
}

async fn wait_for_stable_document(client: &mut CdpClient, timeout: Duration) -> Result<()> {
    let deadline = Instant::now() + timeout;
    let mut stable_since: Option<Instant> = None;
    while Instant::now() < deadline {
        let state = client
            .evaluate(
                "JSON.stringify({readyState: document.readyState || '', \
                 url: location.href || '', title: document.title || ''})",
                3_000,
            )
            .await
            .ok()
            .and_then(|value| value.as_str().map(str::to_string))
            .and_then(|text| serde_json::from_str::<Value>(&text).ok());
        let ready = state
            .as_ref()
            .and_then(|value| value.get("readyState"))
            .and_then(|value| value.as_str())
            == Some("complete");
        let url_ready = state
            .as_ref()
            .and_then(|value| value.get("url"))
            .and_then(|value| value.as_str())
            .map(|url| url.starts_with("http://") || url.starts_with("https://"))
            .unwrap_or(false);
        let has_title = state
            .as_ref()
            .and_then(|value| value.get("title"))
            .and_then(|value| value.as_str())
            .map(|title| !title.trim().is_empty())
            .unwrap_or(false);
        if ready && url_ready && has_title {
            let since = stable_since.get_or_insert_with(Instant::now);
            if since.elapsed() >= CAPTCHA_DOCUMENT_STABLE {
                debug_log("AUTHND_DEBUG", "authnd document stabilized");
                return Ok(());
            }
        } else {
            stable_since = None;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    debug_log(
        "AUTHND_DEBUG",
        "authnd document did not fully stabilize before timeout; continuing",
    );
    Ok(())
}

pub(crate) fn free_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

pub(crate) fn find_chromium() -> Option<PathBuf> {
    for var in ["AUTHND_BROWSER", "GLOSSARION_BROWSER", "CHROME_PATH"] {
        if let Ok(value) = std::env::var(var) {
            let value = value.trim();
            if !value.is_empty() {
                let path = PathBuf::from(value);
                if path.is_file() {
                    return Some(path);
                }
                if command_exists(value) {
                    return Some(path);
                }
            }
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if cfg!(target_os = "windows") {
        for root in [
            std::env::var("PROGRAMFILES").unwrap_or_default(),
            std::env::var("PROGRAMFILES(X86)").unwrap_or_default(),
            std::env::var("LOCALAPPDATA").unwrap_or_default(),
        ] {
            if root.is_empty() {
                continue;
            }
            candidates.push(PathBuf::from(&root).join("Google/Chrome/Application/chrome.exe"));
            candidates.push(PathBuf::from(&root).join("Microsoft/Edge/Application/msedge.exe"));
            candidates.push(PathBuf::from(&root).join("Chromium/Application/chrome.exe"));
        }
    } else if cfg!(target_os = "macos") {
        for path in [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        ] {
            candidates.push(PathBuf::from(path));
        }
    }
    for path in candidates {
        if path.is_file() {
            return Some(path);
        }
    }
    for name in [
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "brave-browser",
        "chrome",
    ] {
        if command_exists(name) {
            return Some(PathBuf::from(name));
        }
    }
    None
}

fn find_opera(manifest: &ProviderManifest, auth: &AuthConfig) -> Option<PathBuf> {
    let env_name = if auth.opera_binary_env.trim().is_empty() {
        "OPERA_ARIA_BINARY"
    } else {
        auth.opera_binary_env.trim()
    };
    if let Ok(value) = std::env::var(env_name) {
        let value = value.trim();
        if !value.is_empty() {
            let path = PathBuf::from(value);
            if path.is_file() {
                return Some(path);
            }
            if command_exists(value) {
                return Some(path);
            }
        }
    }
    if let Ok(value) = std::env::var("OPERA_ARIA_BINARY") {
        let value = value.trim();
        if !value.is_empty() {
            let path = PathBuf::from(value);
            if path.is_file() {
                return Some(path);
            }
            if command_exists(value) {
                return Some(path);
            }
        }
    }
    for configured in &auth.opera_binary_paths {
        let path = PathBuf::from(configured);
        if path.is_file() {
            return Some(path);
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if cfg!(target_os = "windows") {
        let roots = [
            std::env::var("LOCALAPPDATA").unwrap_or_default(),
            std::env::var("PROGRAMFILES").unwrap_or_default(),
            std::env::var("PROGRAMFILES(X86)").unwrap_or_default(),
        ];
        for root in roots {
            if root.is_empty() {
                continue;
            }
            for name in ["Opera", "Opera GX", "Opera Developer", "Opera Beta"] {
                candidates.push(
                    PathBuf::from(&root)
                        .join("Programs")
                        .join(name)
                        .join("opera.exe"),
                );
                candidates.push(PathBuf::from(&root).join(name).join("opera.exe"));
            }
        }
    } else if cfg!(target_os = "macos") {
        for app in ["Opera", "Opera GX", "Opera Developer", "Opera Beta"] {
            candidates.push(PathBuf::from(format!(
                "/Applications/{app}.app/Contents/MacOS/Opera"
            )));
            if let Ok(home) = std::env::var("HOME") {
                candidates.push(PathBuf::from(format!(
                    "{home}/Applications/{app}.app/Contents/MacOS/Opera"
                )));
            }
        }
    }
    for path in candidates {
        if path.is_file() {
            return Some(path);
        }
    }
    for name in [
        "opera",
        "opera-stable",
        "opera-gx",
        "opera-beta",
        "opera-developer",
    ] {
        if command_exists(name) {
            return Some(PathBuf::from(name));
        }
    }
    for path in [
        "/usr/bin/opera",
        "/snap/bin/opera",
        "/usr/lib/x86_64-linux-gnu/opera/opera",
        "/opt/opera/opera",
    ] {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    let _ = manifest;
    None
}

fn command_exists(name: &str) -> bool {
    Command::new(name)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

pub(crate) struct BrowserProcess {
    child: Child,
}

impl BrowserProcess {
    pub(crate) fn spawn(binary: &Path, args: &[String], envs: &[(String, String)]) -> Result<Self> {
        let mut command = Command::new(binary);
        command
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (key, value) in envs {
            command.env(key, value);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let child = command
            .spawn()
            .with_context(|| format!("Launching browser {}", binary.display()))?;
        Ok(Self { child })
    }

    /// True once the browser process has exited (used after a graceful `Browser.close`).
    pub(crate) fn has_exited(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(Some(_)))
    }

    fn kill(&mut self) {
        #[cfg(unix)]
        unsafe {
            libc::kill(-(self.child.id() as i32), libc::SIGKILL);
        }
        #[cfg(windows)]
        {
            let pid = self.child.id().to_string();
            let _ = Command::new("taskkill")
                .args(["/PID", &pid, "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for BrowserProcess {
    fn drop(&mut self) {
        self.kill();
    }
}

pub(crate) struct CdpClient {
    ws: WebSocketStream<MaybeTlsStream<TcpStream>>,
    next_id: u64,
}

impl CdpClient {
    pub(crate) async fn connect(ws_url: &str) -> Result<Self> {
        let (ws, _) = connect_async(ws_url)
            .await
            .with_context(|| format!("Connecting to browser target {ws_url}"))?;
        Ok(Self { ws, next_id: 1 })
    }

    pub(crate) async fn call(&mut self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id;
        self.next_id += 1;
        let message = json!({ "id": id, "method": method, "params": params });
        self.ws
            .send(Message::Text(message.to_string().into()))
            .await
            .context("Sending browser command")?;
        loop {
            let next =
                self.ws.next().await.ok_or_else(|| {
                    anyhow!("Browser connection closed while waiting for {method}")
                })?;
            let message = next.context("Reading browser message")?;
            let text = match message {
                Message::Text(text) => text.to_string(),
                Message::Binary(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                Message::Close(_) => bail!("Browser connection closed"),
                _ => continue,
            };
            let value: Value = match serde_json::from_str(&text) {
                Ok(value) => value,
                Err(_) => continue,
            };
            if value.get("id").and_then(|v| v.as_u64()) != Some(id) {
                continue;
            }
            if let Some(error) = value.get("error") {
                bail!("Browser command failed: {error}");
            }
            return Ok(value.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    pub(crate) async fn evaluate(&mut self, expression: &str, timeout_ms: u64) -> Result<Value> {
        let result = self
            .call(
                "Runtime.evaluate",
                json!({
                    "expression": expression,
                    "awaitPromise": true,
                    "returnByValue": true,
                    "timeout": timeout_ms,
                }),
            )
            .await?;
        if let Some(details) = result.get("exceptionDetails") {
            let text = details
                .pointer("/exception/description")
                .or_else(|| details.get("text"))
                .and_then(|v| v.as_str())
                .unwrap_or("JavaScript exception");
            bail!("{text}");
        }
        Ok(remote_object_value(&result))
    }
}

/// Chrome DevTools returns a `RemoteObject` such as
/// `{"type":"string","value":"token"}`. Callers want the inner `value`.
fn remote_object_value(result: &Value) -> Value {
    result
        .get("result")
        .and_then(|value| value.get("value"))
        .cloned()
        .unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwraps_cdp_remote_object_values() {
        let string = json!({
            "result": { "type": "string", "value": "token-value" }
        });
        assert_eq!(remote_object_value(&string), json!("token-value"));

        let object = json!({
            "result": { "type": "object", "value": { "token": "token-value" } }
        });
        assert_eq!(
            remote_object_value(&object),
            json!({ "token": "token-value" })
        );

        let undefined = json!({ "result": { "type": "undefined" } });
        assert_eq!(remote_object_value(&undefined), Value::Null);
    }
}
