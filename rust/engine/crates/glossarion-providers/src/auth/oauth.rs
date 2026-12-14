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

use crate::manifest::{AuthConfig, ProviderManifest};

use super::token_store::{self, load_any_tokens, load_valid_tokens, TokenFile};

#[derive(Debug, Clone)]
struct PendingOAuth {
    verifier: String,
    state: String,
    redirect_uri: String,
    manual_redirect_uri: String,
    created: Instant,
}

static PENDING: OnceLock<Mutex<HashMap<String, PendingOAuth>>> = OnceLock::new();
static REFRESH_LOCKS: OnceLock<Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>> =
    OnceLock::new();

fn pending() -> &'static Mutex<HashMap<String, PendingOAuth>> {
    PENDING.get_or_init(|| Mutex::new(HashMap::new()))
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
    let auth = auth_config(manifest)?;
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

    {
        let mut store = pending().lock().unwrap();
        store.retain(|_, p| p.created.elapsed() < Duration::from_secs(3600));
        store.insert(
            manifest.id.clone(),
            PendingOAuth {
                verifier: verifier.clone(),
                state: state.clone(),
                redirect_uri: redirect_uri.clone(),
                manual_redirect_uri: manual_redirect,
                created: Instant::now(),
            },
        );
    }

    let manifest = manifest.clone();
    let auth = auth.clone();
    let expected_state = state.clone();
    let expected_redirect = redirect_uri.clone();
    tokio::spawn(async move {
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
                &verifier,
                &expected_redirect,
                &expected_state,
            )
            .await
        }
        .await;
        if let Ok(tokens) = result {
            if let Ok(path) = token_store::token_path(&manifest, &auth) {
                let lock = refresh_lock(&manifest.id);
                let _guard = lock.lock().await;
                let _ = token_store::write_tokens(&path, &tokens);
            }
            pending().lock().unwrap().remove(&manifest.id);
        }
    });

    Ok(AuthUrl {
        auth_url,
        manual_url,
        state,
        redirect_uri,
    })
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

    let result = post_token_request(&client, auth, payload.clone()).await;
    let tokens = match result {
        Ok(tokens) => tokens,
        Err(err) => {
            let text = err.to_string();
            if text.contains("invalid_scope") && payload.contains_key("scope") {
                payload.remove("scope");
                post_token_request(&client, auth, payload).await?
            } else {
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

/// Return a usable access token, refreshing or signing in as needed.
pub async fn ensure_access_token(
    manifest: &ProviderManifest,
    force_refresh: bool,
) -> Result<String> {
    let auth = auth_config(manifest)?;
    if !force_refresh {
        if let Some(tokens) = load_valid_tokens(manifest, auth)? {
            return Ok(tokens.access_token);
        }
    }
    {
        let lock = refresh_lock(&manifest.id);
        let _guard = lock.lock().await;
        if !force_refresh {
            if let Some(tokens) = load_valid_tokens(manifest, auth)? {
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
    }
    if auth.auto_login {
        Ok(login_and_wait(manifest, true).await?.access_token)
    } else {
        bail!("Sign in required for provider '{}'", manifest.id)
    }
}

/// Run the whole login flow and wait for the callback to save tokens.
pub async fn login_and_wait(manifest: &ProviderManifest, open_browser: bool) -> Result<TokenFile> {
    let auth = auth_config(manifest)?;
    let start = start_login(manifest).await?;
    if open_browser {
        open_url(&start.auth_url);
    }
    let path = token_store::token_path(manifest, auth)?;
    let deadline = Instant::now() + Duration::from_secs(300);
    while Instant::now() < deadline {
        if let Some(tokens) = token_store::read_tokens(&path) {
            if tokens.is_valid(0) {
                return Ok(tokens);
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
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