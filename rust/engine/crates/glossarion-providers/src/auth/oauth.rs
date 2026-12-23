use anyhow::{anyhow, bail, Context, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use rand::RngCore;
use reqwest::Client;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use crate::adapter::StreamCallback;
use crate::manifest::{AdapterKind, AuthConfig, ProviderManifest};

use super::sign_in::{
    refresh_refused, refuse_refresh, refuse_token, sign_in_once, token_refused, SignInError, SignInText, SIGN_IN_WAIT,
};
use super::token_store::{self, load_any_tokens, load_valid_tokens, TokenFile};

#[derive(Debug)]
struct PendingOAuth {
    verifier: String,
    state: String,
    redirect_uri: String,
    manual_redirect_uri: String,
    created: Instant,
    /// The task that waits for the browser's callback. Ending it frees the callback port.
    listener: JoinHandle<()>,
}

static PENDING: OnceLock<Mutex<HashMap<String, PendingOAuth>>> = OnceLock::new();
static REFRESH_LOCKS: OnceLock<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
    OnceLock::new();

fn pending() -> &'static Mutex<HashMap<String, PendingOAuth>> {
    PENDING.get_or_init(|| Mutex::new(HashMap::new()))
}

/// End the pending sign-in of a provider (only the one with `state`, when given).
fn take_pending(provider_id: &str, state: Option<&str>) -> Option<PendingOAuth> {
    let mut pending = pending().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.is_some_and(|state| pending.get(provider_id).map(|p| p.state.as_str()) != Some(state)) {
        return None;
    }
    pending.remove(provider_id)
}

/// The sign-in a run waits for: its listener closes with the wait (Stop, timeout or success).
struct WaitedLogin<'a> {
    provider_id: &'a str,
    state: String,
}

impl Drop for WaitedLogin<'_> {
    fn drop(&mut self) {
        if let Some(login) = take_pending(self.provider_id, Some(&self.state)) {
            login.listener.abort();
        }
    }
}

fn refresh_lock(provider_id: &str) -> Arc<tokio::sync::Mutex<()>> {
    let mut locks = REFRESH_LOCKS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    locks
        .entry(provider_id.to_string())
        .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
        .clone()
}

#[derive(Debug, Clone)]
pub struct AuthUrl {
    pub auth_url: String,
    pub manual_url: Option<String>,
    pub state: String,
    pub redirect_uri: String,
}

pub fn generate_pkce() -> (String, String) {
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    let verifier = URL_SAFE_NO_PAD.encode(bytes);
    let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
    (verifier, challenge)
}

pub fn random_state() -> String {
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

fn auth_config(manifest: &ProviderManifest) -> Result<&AuthConfig> {
    manifest
        .auth
        .as_ref()
        .ok_or_else(|| anyhow!("Provider '{}' has no auth configuration", manifest.id))
}

fn callback_path(auth: &AuthConfig) -> &str {
    if auth.callback_path.trim().is_empty() {
        "/callback"
    } else {
        auth.callback_path.trim()
    }
}

fn build_auth_url(
    base: &str,
    auth: &AuthConfig,
    redirect_uri: &str,
    challenge: &str,
    state: &str,
) -> Result<String> {
    let mut url = url::Url::parse(base).context("Parsing OAuth authorize URL")?;
    {
        let mut qp = url.query_pairs_mut();
        qp.append_pair("client_id", &auth.client_id);
        qp.append_pair("response_type", "code");
        qp.append_pair("redirect_uri", redirect_uri);
        qp.append_pair("scope", &auth.scopes);
        qp.append_pair("state", state);
        qp.append_pair("code_challenge", challenge);
        qp.append_pair("code_challenge_method", "S256");
        if !auth.audience.trim().is_empty() {
            qp.append_pair("audience", auth.audience.trim());
        }
        for (key, value) in &auth.extra_auth_params {
            qp.append_pair(key, value);
        }
    }
    Ok(url.to_string())
}

/// Start an OAuth login. Returns the URL to open immediately; the callback
/// listener runs in a background task and saves tokens when it completes.
pub async fn start_login(manifest: &ProviderManifest) -> Result<AuthUrl> {
    Ok(begin_login(manifest).await?.0)
}

/// [`start_login`], with the outcome of its callback.
async fn begin_login(manifest: &ProviderManifest) -> Result<(AuthUrl, oneshot::Receiver<Result<()>>)> {
    let auth = auth_config(manifest)?;
    // A sign-in still open for this provider holds the callback port.
    if let Some(old) = take_pending(&manifest.id, None) {
        old.listener.abort();
        let _ = old.listener.await;
    }
    let (verifier, challenge) = generate_pkce();
    let state = random_state();

    let path = callback_path(auth);
    let listener = if let Some(port) = auth.callback_port {
        TcpListener::bind(("127.0.0.1", port))
            .await
            .with_context(|| format!("Binding OAuth callback port {port}"))?
    } else {
        TcpListener::bind(("127.0.0.1", 0))
            .await
            .context("Binding OAuth callback port")?
    };
    let port = listener.local_addr()?.port();
    let redirect_uri = if auth.redirect_uri.trim().is_empty() {
        format!("http://localhost:{port}{path}")
    } else {
        auth.redirect_uri.trim().to_string()
    };
    let auth_url = build_auth_url(&auth.auth_url, auth, &redirect_uri, &challenge, &state)?;

    let manual_redirect = if !auth.manual_redirect_uri.trim().is_empty() {
        auth.manual_redirect_uri.trim().to_string()
    } else {
        auth.redirect_uri.trim().to_string()
    };
    let manual_url = if !auth.manual_auth_url.trim().is_empty() && !manual_redirect.is_empty() {
        // The paste fallback reuses the same PKCE verifier but a different redirect.
        Some(build_auth_url(
            &auth.manual_auth_url,
            auth,
            &manual_redirect,
            &challenge,
            &state,
        )?)
    } else {
        None
    };

    let provider_id = manifest.id.clone();
    let manifest = manifest.clone();
    let auth = auth.clone();
    let listener_verifier = verifier.clone();
    let (outcome_tx, outcome) = oneshot::channel();
    let expected_state = state.clone();
    let expected_redirect = redirect_uri.clone();
    let listener = tokio::spawn(async move {
        let result = async {
            let (code, returned_state) =
                accept_callback(listener, Duration::from_secs(300)).await?;
            if !returned_state.is_empty() && returned_state != expected_state {
                bail!("OAuth state mismatch");
            }
            let client = crate::adapter::shared_auth_client();
            exchange_code(
                &client,
                &auth,
                &code,
                &listener_verifier,
                &expected_redirect,
                &expected_state,
            )
            .await
        }
        .await;
        let result = match result {
            Ok(tokens) => {
                let saved = async {
                    let path = token_store::token_path(&manifest, &auth)?;
                    let lock = refresh_lock(&manifest.id);
                    let _guard = lock.lock().await;
                    token_store::write_tokens(&path, &tokens)
                }
                .await;
                take_pending(&manifest.id, Some(&expected_state));
                saved
            }
            Err(error) => Err(error),
        };
        let _ = outcome_tx.send(result);
    });

    {
        let mut store = pending().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        store.retain(|_, p| p.created.elapsed() < Duration::from_secs(3600));
        store.insert(
            provider_id,
            PendingOAuth {
                verifier,
                state: state.clone(),
                redirect_uri: redirect_uri.clone(),
                manual_redirect_uri: manual_redirect,
                created: Instant::now(),
                listener,
            },
        );
    }

    let start = AuthUrl {
        auth_url,
        manual_url,
        state,
        redirect_uri,
    };
    Ok((start, outcome))
}

pub(crate) async fn accept_callback(
    listener: TcpListener,
    timeout: Duration,
) -> Result<(String, String)> {
    let (mut socket, _) = tokio::time::timeout(timeout, listener.accept())
        .await
        .context("Timed out waiting for OAuth callback")??;
    let mut buf = vec![0u8; 16384];
    let n = tokio::time::timeout(Duration::from_secs(15), socket.read(&mut buf))
        .await
        .context("Timed out reading OAuth callback")??;
    let request = String::from_utf8_lossy(&buf[..n]);
    let first = request.lines().next().unwrap_or_default();
    let target = first.split_whitespace().nth(1).unwrap_or("/");
    let full = format!("http://localhost{target}");
    let parsed = url::Url::parse(&full).context("Parsing OAuth callback URL")?;
    let mut code = String::new();
    let mut state = String::new();
    let mut error = String::new();
    for (key, value) in parsed.query_pairs() {
        match key.as_ref() {
            "code" => code = value.into_owned(),
            "state" => state = value.into_owned(),
            "error" => error = value.into_owned(),
            "error_description" if error.is_empty() => error = value.into_owned(),
            _ => {}
        }
    }
    let body = if error.is_empty() && !code.is_empty() {
        "<html><body style=\"font-family:sans-serif;padding:2rem\"><h2>Signed in</h2><p>You can close this window and return to Glossarion.</p></body></html>"
    } else {
        "<html><body style=\"font-family:sans-serif;padding:2rem\"><h2>Sign-in failed</h2><p>Return to Glossarion and try again.</p></body></html>"
    };
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let _ = socket.write_all(response.as_bytes()).await;
    let _ = socket.shutdown().await;
    if !error.is_empty() {
        bail!("OAuth failed: {error}");
    }
    if code.is_empty() {
        bail!("OAuth callback did not include a code");
    }
    Ok((code, state))
}

fn token_payload_code(
    auth: &AuthConfig,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
    state: &str,
) -> serde_json::Map<String, Value> {
    let mut payload = serde_json::Map::new();
    payload.insert("grant_type".into(), json!("authorization_code"));
    payload.insert("code".into(), json!(code));
    payload.insert("redirect_uri".into(), json!(redirect_uri));
    payload.insert("client_id".into(), json!(auth.client_id));
    payload.insert("code_verifier".into(), json!(verifier));
    if !auth.client_secret.trim().is_empty() {
        payload.insert("client_secret".into(), json!(auth.client_secret.trim()));
    }
    if auth.token_format.eq_ignore_ascii_case("json") && !state.is_empty() {
        payload.insert("state".into(), json!(state));
    }
    payload
}

/// Save the signed-in account's email next to the tokens when the provider has a userinfo
/// endpoint (Google), so the status line can say who is signed in. Never fails the sign-in.
async fn attach_account_label(client: &Client, auth: &AuthConfig, tokens: &mut TokenFile) {
    let url = auth.userinfo_url.trim();
    if url.is_empty() || tokens.extra.contains_key("account") {
        return;
    }
    let resp = match client.get(url).bearer_auth(&tokens.access_token).send().await {
        Ok(resp) if resp.status().is_success() => resp,
        _ => return,
    };
    let Ok(info) = resp.json::<Value>().await else {
        return;
    };
    for key in ["email", "name", "id"] {
        if let Some(label) = info
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            tokens
                .extra
                .insert("account".to_string(), Value::String(label.to_string()));
            return;
        }
    }
}

pub async fn exchange_code(
    client: &Client,
    auth: &AuthConfig,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
    state: &str,
) -> Result<TokenFile> {
    let payload = token_payload_code(auth, code, verifier, redirect_uri, state);
    let mut tokens = post_token_request(client, auth, payload).await?;
    attach_account_label(client, auth, &mut tokens).await;
    Ok(tokens)
}

pub async fn refresh_tokens(manifest: &ProviderManifest, auth: &AuthConfig) -> Result<TokenFile> {
    let lock = refresh_lock(&manifest.id);
    let _guard = lock.lock().await;
    refresh_tokens_inner(manifest, auth).await
}

async fn refresh_tokens_inner(manifest: &ProviderManifest, auth: &AuthConfig) -> Result<TokenFile> {
    let path = token_store::token_path(manifest, auth)?;
    let current =
        token_store::read_tokens(&path).ok_or_else(|| anyhow!("No saved tokens to refresh"))?;
    let refresh = current
        .refresh_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("Saved tokens have no refresh token"))?
        .to_string();

    let client = crate::adapter::shared_auth_client();
    let mut payload = serde_json::Map::new();
    payload.insert("grant_type".into(), json!("refresh_token"));
    payload.insert("refresh_token".into(), json!(refresh));
    payload.insert("client_id".into(), json!(auth.client_id));
    if !auth.client_secret.trim().is_empty() {
        payload.insert("client_secret".into(), json!(auth.client_secret.trim()));
    }
    if !auth.refresh_scope.trim().is_empty() && auth.token_format.eq_ignore_ascii_case("json") {
        payload.insert("scope".into(), json!(auth.refresh_scope.trim()));
    }

    if refresh_refused(&refresh) {
        bail!("The saved session was refused");
    }
    let result = post_token_request(&client, auth, payload.clone()).await;
    let tokens = match result {
        Ok(tokens) => tokens,
        Err(err) => {
            let text = err.to_string();
            if text.contains("invalid_scope") && payload.contains_key("scope") {
                payload.remove("scope");
                post_token_request(&client, auth, payload).await?
            } else {
                if ["HTTP 400", "HTTP 401", "HTTP 403"].iter().any(|code| text.contains(code)) {
                    refuse_refresh(&refresh); // the other requests need not ask again
                }
                return Err(err);
            }
        }
    };

    let mut merged = tokens;
    if merged.refresh_token.is_none() {
        merged.refresh_token = current.refresh_token.clone();
    }
    if merged.id_token.is_none() {
        merged.id_token = current.id_token.clone();
    }
    if !merged.extra.contains_key("account") {
        if let Some(account) = current.extra.get("account") {
            merged.extra.insert("account".to_string(), account.clone());
        }
    }
    token_store::write_tokens(&path, &merged)?;
    Ok(merged)
}

async fn post_token_request(
    client: &Client,
    auth: &AuthConfig,
    payload: serde_json::Map<String, Value>,
) -> Result<TokenFile> {
    let waits = [0u64, 5, 15, 30, 60];
    let mut last_body = String::new();
    let mut last_status = reqwest::StatusCode::BAD_REQUEST;

    for (attempt, wait) in waits.iter().enumerate() {
        if *wait > 0 {
            tokio::time::sleep(Duration::from_secs(*wait)).await;
        }
        let mut request = client.post(auth.token_url.trim());
        if auth.token_format.eq_ignore_ascii_case("json") {
            request = request
                .header(reqwest::header::ACCEPT, "application/json, text/plain, */*")
                .json(&payload);
            if !auth.token_user_agent.trim().is_empty() {
                request = request.header(reqwest::header::USER_AGENT, auth.token_user_agent.trim());
            }
        } else {
            request = request.form(&payload);
        }

        let resp = request
            .send()
            .await
            .context("Calling OAuth token endpoint")?;
        last_status = resp.status();
        last_body = resp.text().await.unwrap_or_default();
        if last_status.is_success() {
            return parse_token_response(&last_body);
        }
        if last_status.as_u16() != 429 {
            break;
        }
        if attempt + 1 == waits.len() {
            break;
        }
    }

    let detail: String = last_body.chars().take(400).collect();
    Err(anyhow!("Token endpoint HTTP {last_status}: {detail}"))
}

fn parse_token_response(body: &str) -> Result<TokenFile> {
    let value: Value = serde_json::from_str(body).context("Parsing token response")?;
    let mut tokens: TokenFile =
        serde_json::from_value(value.clone()).context("Reading token response fields")?;
    if tokens.access_token.trim().is_empty() {
        return Err(anyhow!("Token response did not include an access token"));
    }
    if tokens.expires_at.is_none() {
        let expires_in = tokens.expires_in.unwrap_or(3600);
        tokens.expires_at = Some(chrono::Utc::now().timestamp() as f64 + expires_in as f64);
    }
    Ok(tokens)
}

/// The saved access token when it is still good for a request.
fn usable_tokens(manifest: &ProviderManifest, auth: &AuthConfig) -> Result<Option<TokenFile>> {
    Ok(load_valid_tokens(manifest, auth)?.filter(|tokens| !token_refused(&tokens.access_token)))
}

/// Return a usable access token, refreshing it as needed. Never opens a browser: without a usable
/// login it is [`SignInError::Needed`], which [`sign_in`] can fix.
pub async fn ensure_access_token(
    manifest: &ProviderManifest,
    force_refresh: bool,
) -> Result<String> {
    let auth = auth_config(manifest)?;
    if !force_refresh {
        if let Some(tokens) = usable_tokens(manifest, auth)? {
            return Ok(tokens.access_token);
        }
    }
    // On a task of its own: a stopped request leaves the refresh, which still saves its answer.
    // A refresh token that was already exchanged for a new one would otherwise be lost.
    let manifest = manifest.clone();
    tokio::spawn(async move { renew_access_token(&manifest, force_refresh).await }).await?
}

async fn renew_access_token(manifest: &ProviderManifest, force_refresh: bool) -> Result<String> {
    let auth = auth_config(manifest)?;
    let lock = refresh_lock(&manifest.id);
    let _guard = lock.lock().await;
    if !force_refresh {
        if let Some(tokens) = usable_tokens(manifest, auth)? {
            return Ok(tokens.access_token);
        }
    }
    if let Some(tokens) = load_any_tokens(manifest, auth)? {
        if tokens
            .refresh_token
            .as_deref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false)
        {
            if let Ok(refreshed) = refresh_tokens_inner(manifest, auth).await {
                return Ok(refreshed.access_token);
            }
        }
    }
    Err(SignInError::Needed(format!("Sign in required for provider '{}'", manifest.id)).into())
}

/// A usable access token after the server refused `refused`: the one another request got in the
/// meantime, or a refreshed one.
pub async fn renew_refused_token(manifest: &ProviderManifest, refused: &str) -> Result<String> {
    refuse_token(refused);
    ensure_access_token(manifest, false).await
}

/// The name a provider's log lines start with, and whose account it signs in to.
fn login_names(manifest: &ProviderManifest) -> (String, String) {
    let (label, account) = match manifest.adapter {
        AdapterKind::AuthGpt => ("AuthGPT", "ChatGPT"),
        AdapterKind::AuthClaude => ("AuthCD", "Claude"),
        AdapterKind::AuthGemVertex => ("AuthGem", "Google"),
        _ => (manifest.name.as_str(), manifest.name.as_str()),
    };
    (label.to_string(), account.to_string())
}

/// Make sure a usable login is saved before anything is sent. Without one, and with
/// `interactive`, the browser opens once for every request that needs this account and they all
/// wait for it ([`sign_in_once`]); dropping the future ends the wait.
pub async fn sign_in(
    manifest: &ProviderManifest,
    interactive: bool,
    on_delta: &Option<StreamCallback>,
) -> Result<()> {
    let Err(needed) = ensure_access_token(manifest, false).await else {
        return Ok(());
    };
    let auth = auth_config(manifest)?;
    if !interactive || !auth.auto_login {
        return Err(needed);
    }
    let (label, account) = login_names(manifest);
    let reason = if load_any_tokens(manifest, auth)?.is_some() {
        format!("your saved {account} session has expired and could not be renewed")
    } else {
        format!("no {account} account is signed in")
    };
    let digits = manifest.id.chars().rev().take_while(char::is_ascii_digit).count();
    let text = SignInText {
        label: &label,
        account: manifest.id[manifest.id.len() - digits..].parse().unwrap_or(0),
        reason: &reason,
        wait: SIGN_IN_WAIT,
    };
    let path = token_store::token_path(manifest, auth)?;
    sign_in_once(
        &path.to_string_lossy(),
        text,
        on_delta,
        || matches!(usable_tokens(manifest, auth), Ok(Some(_))),
        async { login_and_wait(manifest, true).await.map(drop) },
    )
    .await
}

/// Run the whole login flow and wait for the callback to save tokens. Dropping the future closes
/// the callback listener.
pub async fn login_and_wait(manifest: &ProviderManifest, open_browser: bool) -> Result<TokenFile> {
    let auth = auth_config(manifest)?;
    let (start, mut outcome) = begin_login(manifest).await?;
    let _listener = WaitedLogin {
        provider_id: &manifest.id,
        state: start.state.clone(),
    };
    if open_browser {
        open_url(&start.auth_url);
    }
    let path = token_store::token_path(manifest, auth)?;
    let deadline = Instant::now() + SIGN_IN_WAIT;
    let mut listening = true;
    while Instant::now() < deadline {
        // A pasted redirect URL and a sign-in from the Providers panel save the tokens too.
        if let Some(tokens) = token_store::read_tokens(&path) {
            if tokens.is_valid(0) && !token_refused(&tokens.access_token) {
                return Ok(tokens);
            }
        }
        tokio::select! {
            result = &mut outcome, if listening => {
                listening = false;
                if let Ok(result) = result {
                    result?;
                }
            }
            _ = tokio::time::sleep(Duration::from_millis(200)) => {}
        }
    }
    Err(anyhow!(
        "Sign-in timed out. Open the login URL manually and try again."
    ))
}

/// Complete a login using a pasted redirect URL or raw authorization code.
pub async fn complete_login(manifest: &ProviderManifest, input: &str) -> Result<TokenFile> {
    let auth = auth_config(manifest)?;
    let pending = pending()
        .lock()
        .unwrap()
        .remove(&manifest.id)
        .ok_or_else(|| anyhow!("No pending sign-in for this provider"))?;
    if pending.created.elapsed() > Duration::from_secs(3600) {
        bail!("The pending sign-in expired; start again");
    }

    let trimmed = input.trim();
    let mut code = String::new();
    let mut state = String::new();
    let mut manual = false;

    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let url = url::Url::parse(trimmed).context("Parsing redirect URL")?;
        if !pending.manual_redirect_uri.is_empty() {
            if let Ok(manual_url) = url::Url::parse(&pending.manual_redirect_uri) {
                manual = url.host_str() == manual_url.host_str() && url.path() == manual_url.path();
            }
        }
        for (key, value) in url.query_pairs() {
            match key.as_ref() {
                "code" => code = value.into_owned(),
                "state" => state = value.into_owned(),
                _ => {}
            }
        }
        if code.is_empty() {
            // Some providers append the code to the path.
            let path = url.path();
            if let Some(last) = path.rsplit('/').next() {
                if !last.is_empty() {
                    code = last.to_string();
                }
            }
        }
    } else if let Some((c, s)) = trimmed.split_once('#') {
        code = c.trim().to_string();
        state = s.trim().to_string();
        manual = true;
    } else {
        code = trimmed.to_string();
        manual = true;
    }

    if code.is_empty() {
        bail!("No authorization code found");
    }
    if !state.is_empty() && state != pending.state {
        bail!("OAuth state mismatch");
    }

    let redirect_uri = if manual && !pending.manual_redirect_uri.is_empty() {
        pending.manual_redirect_uri.clone()
    } else {
        pending.redirect_uri.clone()
    };
    let client = crate::adapter::shared_auth_client();
    let tokens = exchange_code(
        &client,
        auth,
        &code,
        &pending.verifier,
        &redirect_uri,
        &pending.state,
    )
    .await?;
    let path = token_store::token_path(manifest, auth)?;
    let lock = refresh_lock(&manifest.id);
    let _guard = lock.lock().await;
    token_store::write_tokens(&path, &tokens)?;
    Ok(tokens)
}

/// Open an http(s) URL in the default browser without a shell: ShellExecute on Windows,
/// `open` on macOS and `xdg-open` (or similar) on Linux, with the URL as one argument.
/// URLs carry `&` and other characters that `cmd /C start` would split or run.
pub fn open_url(url: &str) {
    if !is_browser_url(url) {
        tracing::warn!("Refusing to open a non-http(s) URL");
        return;
    }
    if super::sign_in::opened_by_override(url) {
        return;
    }
    if let Err(e) = open::that_detached(url) {
        tracing::warn!("Could not open the browser: {e}");
    }
}

/// Only absolute http:// or https:// URLs are handed to the OS opener.
pub fn is_browser_url(url: &str) -> bool {
    match url::Url::parse(url.trim()) {
        Ok(u) => matches!(u.scheme(), "http" | "https") && u.host_str().is_some(),
        Err(_) => false,
    }
}
#[cfg(test)]
mod open_url_tests {
    use super::is_browser_url;

    #[test]
    fn only_http_urls_reach_the_os_opener() {
        assert!(is_browser_url("https://accounts.example.com/o/oauth2/auth?a=1&b=2&state=x"));
        assert!(is_browser_url("http://127.0.0.1:8085/callback"));
        assert!(!is_browser_url("file:///C:/Windows/System32/calc.exe"));
        assert!(!is_browser_url("C:\\Windows\\System32\\calc.exe"));
        assert!(!is_browser_url("calc & whoami"));
        assert!(!is_browser_url("javascript:alert(1)"));
    }
}

#[cfg(test)]
mod sign_in_tests {
    use super::*;
    use crate::auth::sign_in::{log_lines, recorded_urls, sign_in_error};
    use std::path::Path;

    /// A provider on a mock token endpoint that refuses every refresh and code, with an expired login.
    async fn expired_login(id: &str, dir: &Path) -> ProviderManifest {
        let server = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let token_url = format!("http://{}/token", server.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = server.accept().await {
                let mut buf = vec![0u8; 8192];
                let _ = socket.read(&mut buf).await;
                let body = r#"{"error":"invalid_grant"}"#;
                let answer = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(answer.as_bytes()).await;
            }
        });
        let manifest = ProviderManifest {
            id: id.into(),
            name: "Test".into(),
            adapter: AdapterKind::AuthGpt,
            auth_dir: Some(dir.to_path_buf()),
            auth: Some(AuthConfig {
                auth_url: "https://login.test/authorize".into(),
                token_url,
                auto_login: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let expired = TokenFile {
            access_token: format!("{id}-old"),
            refresh_token: Some(format!("{id}-refresh")),
            expires_at: Some(1.0),
            ..Default::default()
        };
        let path = token_store::token_path(&manifest, manifest.auth.as_ref().unwrap()).unwrap();
        token_store::write_tokens(&path, &expired).unwrap();
        manifest
    }

    /// The callback URLs of the sign-in pages opened for `id` (each manifest has its own client id).
    fn callbacks(client: &str) -> Vec<String> {
        let urls = recorded_urls();
        let urls = urls.lock().unwrap();
        urls.iter()
            .filter_map(|url| {
                let query: HashMap<_, _> = url::Url::parse(url).ok()?.query_pairs().into_owned().collect();
                (query.get("client_id")? == client).then(|| query["redirect_uri"].clone())
            })
            .collect()
    }

    async fn until(what: impl Fn() -> bool) {
        for _ in 0..200 {
            if what() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("timed out");
    }

    async fn port_is_free(callback: &str) -> bool {
        let port = url::Url::parse(callback).unwrap().port().unwrap();
        for _ in 0..50 {
            if TcpListener::bind(("127.0.0.1", port)).await.is_ok() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        false
    }

    #[tokio::test]
    async fn stop_ends_the_wait_and_frees_the_callback_port() {
        recorded_urls();
        let dir = tempfile::tempdir().unwrap();
        let mut manifest = expired_login("authgpt7001", dir.path()).await;
        manifest.auth.as_mut().unwrap().client_id = "stop".into();
        let (callback, lines) = log_lines();
        let mut workers = tokio::task::JoinSet::new();
        for _ in 0..5 {
            let (manifest, callback) = (manifest.clone(), callback.clone());
            workers.spawn(async move { sign_in(&manifest, true, &callback).await });
        }
        until(|| !callbacks("stop").is_empty()).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(callbacks("stop").len(), 1, "one browser for five workers");

        let started = Instant::now();
        workers.shutdown().await; // what a cancelled dispatcher does: the futures are dropped
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(port_is_free(&callbacks("stop")[0]).await);
        assert!(pending().lock().unwrap().get("authgpt7001").is_none());
        let lines = lines.lock().unwrap();
        assert!(lines[0].starts_with("🔐 AuthGPT: sign-in needed for account #7001: your saved ChatGPT session has expired and could not be renewed."), "{lines:?}");
        assert_eq!(lines[1..], ["⏹️ AuthGPT: sign-in cancelled."]);
    }

    /// A token endpoint that answers after `delay`; the number of requests it got.
    async fn token_server(status: &'static str, body: &'static str, delay: Duration) -> (String, Arc<Mutex<usize>>) {
        let server = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let url = format!("http://{}/token", server.local_addr().unwrap());
        let asked: Arc<Mutex<usize>> = Arc::default();
        let count = asked.clone();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = server.accept().await {
                let mut buf = vec![0u8; 8192];
                let _ = socket.read(&mut buf).await;
                *count.lock().unwrap() += 1;
                tokio::time::sleep(delay).await;
                let answer = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(answer.as_bytes()).await;
            }
        });
        (url, asked)
    }

    #[tokio::test]
    async fn a_refresh_under_way_is_saved_although_its_request_was_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let mut manifest = expired_login("authgpt7005", dir.path()).await;
        let answer = r#"{"access_token":"renewed","refresh_token":"rotated","expires_in":3600}"#;
        let (url, asked) = token_server("200 OK", answer, Duration::from_millis(400)).await;
        manifest.auth.as_mut().unwrap().token_url = url;
        let stopped = tokio::time::timeout(Duration::from_millis(200), sign_in(&manifest, true, &None)).await;
        assert!(stopped.is_err() && *asked.lock().unwrap() == 1);
        let path = token_store::token_path(&manifest, manifest.auth.as_ref().unwrap()).unwrap();
        until(|| token_store::read_tokens(&path).is_some_and(|t| t.refresh_token.as_deref() == Some("rotated"))).await;
        assert_eq!(ensure_access_token(&manifest, false).await.unwrap(), "renewed");
        assert_eq!(*asked.lock().unwrap(), 1);
    }

    #[tokio::test]
    async fn a_refused_refresh_is_asked_again_by_the_next_job() {
        let dir = tempfile::tempdir().unwrap();
        let mut manifest = expired_login("authgpt7006", dir.path()).await;
        let (url, asked) = token_server("403 Forbidden", "{}", Duration::ZERO).await;
        manifest.auth.as_mut().unwrap().token_url = url;
        for _ in 0..3 {
            assert!(ensure_access_token(&manifest, false).await.is_err());
        }
        super::super::sign_in::forget_refused_refreshes(); // the part of forget_sign_in_failures() other tests do not notice
        assert!(ensure_access_token(&manifest, false).await.is_err());
        assert_eq!(*asked.lock().unwrap(), 2);
    }

    #[tokio::test]
    async fn a_denied_sign_in_fails_at_once_for_every_worker() {
        recorded_urls();
        let dir = tempfile::tempdir().unwrap();
        let mut manifest = expired_login("authgpt7002", dir.path()).await;
        manifest.auth.as_mut().unwrap().client_id = "denied".into();
        let mut workers = tokio::task::JoinSet::new();
        for _ in 0..3 {
            let manifest = manifest.clone();
            workers.spawn(async move { sign_in(&manifest, true, &None).await });
        }
        until(|| !callbacks("denied").is_empty()).await;
        let denied = format!("{}?error=access_denied", callbacks("denied")[0].replace("localhost", "127.0.0.1"));
        reqwest::Client::builder().no_proxy().build().unwrap().get(denied).send().await.unwrap();
        while let Some(result) = tokio::time::timeout(Duration::from_secs(5), workers.join_next()).await.unwrap() {
            let error = result.unwrap().unwrap_err();
            assert!(matches!(sign_in_error(&error), Some(SignInError::Failed(_))), "{error}");
            assert!(error.to_string().contains("access_denied"), "{error}");
        }
        // A later request of the same run gets the same answer, without a browser.
        assert!(sign_in(&manifest, true, &None).await.is_err());
        assert_eq!(callbacks("denied").len(), 1);
    }

    #[tokio::test]
    async fn requests_pools_and_catalogs_never_open_the_browser() {
        recorded_urls();
        let dir = tempfile::tempdir().unwrap();
        let mut manifest = expired_login("authgpt7003", dir.path()).await;
        manifest.auth.as_mut().unwrap().client_id = "silent".into();
        for error in [
            ensure_access_token(&manifest, false).await.unwrap_err(),
            ensure_access_token(&manifest, true).await.unwrap_err(),
            sign_in(&manifest, false, &None).await.unwrap_err(),
        ] {
            assert!(matches!(sign_in_error(&error), Some(SignInError::Needed(_))), "{error}");
        }
        assert!(callbacks("silent").is_empty());
    }

    #[tokio::test]
    async fn a_refused_token_is_not_used_again_and_a_new_login_ends_the_wait() {
        recorded_urls();
        let dir = tempfile::tempdir().unwrap();
        let mut manifest = expired_login("authgpt7004", dir.path()).await;
        manifest.auth.as_mut().unwrap().client_id = "refused".into();
        let path = token_store::token_path(&manifest, manifest.auth.as_ref().unwrap()).unwrap();
        let login = |token: &str| TokenFile { access_token: token.into(), ..Default::default() };
        token_store::write_tokens(&path, &login("revoked")).unwrap();
        assert_eq!(ensure_access_token(&manifest, false).await.unwrap(), "revoked");
        assert!(renew_refused_token(&manifest, "revoked").await.is_err());

        let waiting = manifest.clone();
        let wait = tokio::spawn(async move { sign_in(&waiting, true, &None).await });
        until(|| !callbacks("refused").is_empty()).await;
        token_store::write_tokens(&path, &login("new")).unwrap(); // signed in from the Providers panel
        tokio::time::timeout(Duration::from_secs(2), wait).await.unwrap().unwrap().unwrap();
        assert_eq!(ensure_access_token(&manifest, false).await.unwrap(), "new");
        assert!(port_is_free(&callbacks("refused")[0]).await);
    }
}
