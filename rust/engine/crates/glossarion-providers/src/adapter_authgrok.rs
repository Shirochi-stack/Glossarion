//! AuthGrok (`authgrok/`): Grok through xAI's OAuth login and the Grok CLI Responses proxy.
//!
//! Ported from Python Glossarion's `authgrok_auth.py`. The interactive login is xAI's device
//! authorization (RFC 8628): the app shows a code, the user approves it on accounts.x.ai, and
//! Glossarion polls the token endpoint. The ID token is verified (ES256, pinned issuer and
//! client) before the login is saved. Chat goes to `<base>/responses` as a Responses stream.

use crate::adapter::{
    CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, StreamCallback, StreamDelta,
};
use crate::auth::sse::read_sse_body_streaming_with_timeout;
use crate::auth::token_store::{self, TokenFile};
use crate::manifest::{AuthConfig, ProviderManifest};
use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use p256::ecdsa::{signature::Verifier, Signature, VerifyingKey};
use p256::{EncodedPoint, FieldBytes};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const ISSUER: &str = "https://auth.x.ai";
const DISCOVERY_URL: &str = "https://auth.x.ai/.well-known/openid-configuration";
const AUTHORIZATION_URL: &str = "https://auth.x.ai/oauth2/authorize";
const TOKEN_URL: &str = "https://auth.x.ai/oauth2/token";
const DEVICE_CODE_URL: &str = "https://auth.x.ai/oauth2/device/code";
const JWKS_URL: &str = "https://auth.x.ai/.well-known/jwks.json";
const ACCOUNTS_ORIGIN: &str = "https://accounts.x.ai";
const SIGN_OUT_URL: &str = "https://accounts.x.ai/sign-out";
pub const CLIENT_ID: &str = "b1a00492-073a-47ea-816f-4c329264a828";
const SCOPE: &str = "openid profile email offline_access grok-cli:access api:access conversations:read conversations:write";
const REFRESH_MARGIN_SECONDS: f64 = 120.0;
const DEVICE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
const DEFAULT_POLL_SECONDS: f64 = 5.0;
const SLOW_DOWN_SECONDS: f64 = 5.0;
const CACHE_SECONDS: u64 = 300;
pub const DEFAULT_BASE_URL: &str = "https://cli-chat-proxy.grok.com/v1";
pub const DEFAULT_MODEL: &str = "grok-4.5";

fn client_version() -> String {
    std::env::var("GLOSSARION_APP_VERSION")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string())
}

fn user_agent() -> String {
    format!("Glossarion/{}", client_version())
}

fn now() -> f64 {
    chrono::Utc::now().timestamp() as f64
}

/// A client that never follows redirects: a redirect from an auth endpoint is an error.
fn http() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(20))
            .timeout(Duration::from_secs(1800))
            .pool_idle_timeout(Duration::from_secs(60))
            .build()
            .expect("Failed to build the AuthGrok HTTP client")
    })
}

fn oauth_request(request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    request
        .header("Accept", "application/json")
        .header("User-Agent", user_agent())
        .header("X-Grok-Client-Version", client_version())
        .header("X-Grok-Client-Surface", "ui")
}

fn uuid_v4() -> String {
    let mut n: u128 = rand::random();
    n = (n & !(0xfu128 << 76)) | (4u128 << 76);
    n = (n & !(3u128 << 62)) | (2u128 << 62);
    let hex = format!("{n:032x}");
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

// ---------------------------------------------------------------------------
// OIDC discovery, signing keys and ID-token validation
// ---------------------------------------------------------------------------

type Cached = Mutex<Option<(Value, Instant)>>;

fn discovery_cache() -> &'static Cached {
    static CACHE: OnceLock<Cached> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn jwks_cache() -> &'static Cached {
    static CACHE: OnceLock<Cached> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

fn cached(cache: &Cached) -> Option<Value> {
    let guard = cache.lock().unwrap_or_else(|p| p.into_inner());
    guard
        .as_ref()
        .filter(|(_, until)| Instant::now() < *until)
        .map(|(value, _)| value.clone())
}

fn store_cache(cache: &Cached, value: &Value) {
    *cache.lock().unwrap_or_else(|p| p.into_inner()) =
        Some((value.clone(), Instant::now() + Duration::from_secs(CACHE_SECONDS)));
}

/// The pinned xAI OIDC discovery document: issuer and endpoints must be the known ones.
pub fn check_discovery(data: &Value) -> Result<()> {
    for (key, expected) in [
        ("issuer", ISSUER),
        ("authorization_endpoint", AUTHORIZATION_URL),
        ("token_endpoint", TOKEN_URL),
        ("jwks_uri", JWKS_URL),
    ] {
        if data.get(key).and_then(|v| v.as_str()) != Some(expected) {
            bail!("xAI OIDC discovery advertised an untrusted {key}");
        }
    }
    let es256 = data
        .get("id_token_signing_alg_values_supported")
        .and_then(|v| v.as_array())
        .map(|list| list.iter().any(|v| v.as_str() == Some("ES256")))
        .unwrap_or(false);
    if !es256 {
        bail!("xAI OIDC discovery did not advertise ES256 ID tokens");
    }
    Ok(())
}

async fn get_json(url: &str, what: &str) -> Result<Value> {
    let response = http()
        .get(url)
        .header("Accept", "application/json")
        .header("User-Agent", user_agent())
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .with_context(|| format!("Calling {what}"))?;
    if response.status().is_redirection() {
        bail!("{what} unexpectedly redirected");
    }
    if !response.status().is_success() {
        bail!("{what} failed with HTTP {}", response.status().as_u16());
    }
    response
        .json::<Value>()
        .await
        .with_context(|| format!("Reading {what}"))
}

async fn load_discovery() -> Result<Value> {
    if let Some(value) = cached(discovery_cache()) {
        return Ok(value);
    }
    let data = get_json(DISCOVERY_URL, "xAI OIDC discovery").await?;
    check_discovery(&data)?;
    store_cache(discovery_cache(), &data);
    Ok(data)
}

async fn load_jwks(force: bool) -> Result<Value> {
    if !force {
        if let Some(value) = cached(jwks_cache()) {
            return Ok(value);
        }
    }
    let jwks = get_json(JWKS_URL, "xAI JWKS request").await?;
    if !jwks.get("keys").map(|k| k.is_array()).unwrap_or(false) {
        bail!("xAI JWKS response was invalid");
    }
    store_cache(jwks_cache(), &jwks);
    Ok(jwks)
}

fn b64url(value: &str) -> Result<Vec<u8>> {
    URL_SAFE_NO_PAD
        .decode(value.trim_end_matches('='))
        .map_err(|_| anyhow!("invalid base64"))
}

pub(crate) fn jwt_part(token: &str, index: usize) -> Value {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 3 {
        return Value::Null;
    }
    b64url(parts[index])
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .filter(|v| v.is_object())
        .unwrap_or(Value::Null)
}

fn signing_key<'a>(jwks: &'a Value, kid: &str) -> Option<&'a Value> {
    let matches: Vec<&Value> = jwks
        .get("keys")?
        .as_array()?
        .iter()
        .filter(|key| key.get("kid").and_then(|k| k.as_str()) == Some(kid))
        .collect();
    if matches.len() == 1 {
        Some(matches[0])
    } else {
        None
    }
}

/// Verify an xAI ID token against `jwks` and return its claims: ES256 signature by a P-256 key
/// of the set, then issuer, audience/authorized party, subject, expiry and issue time.
pub fn verify_id_token(id_token: &str, jwks: &Value, at: f64) -> Result<Value> {
    let header = jwt_part(id_token, 0);
    let claims = jwt_part(id_token, 1);
    let parts: Vec<&str> = id_token.split('.').collect();
    if parts.len() != 3 || header.is_null() || claims.is_null() {
        bail!("xAI token response did not include a valid signed ID token");
    }
    let kid = header.get("kid").and_then(|k| k.as_str());
    if header.get("alg").and_then(|a| a.as_str()) != Some("ES256") || kid.is_none() {
        bail!("xAI ID token used an unsupported signing policy");
    }
    let key = signing_key(jwks, kid.unwrap_or(""))
        .ok_or_else(|| anyhow!("xAI ID token signing key was missing or ambiguous"))?;
    let text = |name: &str| key.get(name).and_then(|v| v.as_str()).unwrap_or("");
    if text("kty") != "EC"
        || text("crv") != "P-256"
        || key.get("alg").and_then(|a| a.as_str()).unwrap_or("ES256") != "ES256"
        || text("x").is_empty()
        || text("y").is_empty()
    {
        bail!("xAI ID token signing key did not match the ES256 policy");
    }
    let verified = (|| -> Result<()> {
        let x = b64url(text("x"))?;
        let y = b64url(text("y"))?;
        if x.len() != 32 || y.len() != 32 {
            bail!("invalid P-256 coordinates");
        }
        let point = EncodedPoint::from_affine_coordinates(
            FieldBytes::from_slice(&x),
            FieldBytes::from_slice(&y),
            false,
        );
        let verifying = VerifyingKey::from_encoded_point(&point)
            .map_err(|_| anyhow!("invalid P-256 key"))?;
        let raw = b64url(parts[2])?;
        if raw.len() != 64 {
            bail!("invalid ES256 signature length");
        }
        let signature = Signature::from_slice(&raw).map_err(|_| anyhow!("invalid signature"))?;
        verifying
            .verify(format!("{}.{}", parts[0], parts[1]).as_bytes(), &signature)
            .map_err(|_| anyhow!("signature mismatch"))
    })();
    if verified.is_err() {
        bail!("xAI ID token signature validation failed");
    }

    let audience = claims.get("aud");
    let audience_ok = match audience {
        Some(Value::String(s)) => s == CLIENT_ID,
        Some(Value::Array(list)) => list.iter().any(|v| v.as_str() == Some(CLIENT_ID)),
        _ => false,
    };
    if claims.get("iss").and_then(|v| v.as_str()) != Some(ISSUER) {
        bail!("xAI ID token issuer mismatch");
    }
    let azp_ok = match claims.get("azp") {
        None | Some(Value::Null) => true,
        Some(v) => v.as_str() == Some(CLIENT_ID),
    };
    if !audience_ok || !azp_ok {
        bail!("xAI ID token audience mismatch");
    }
    if claims
        .get("sub")
        .and_then(|v| v.as_str())
        .map(str::is_empty)
        .unwrap_or(true)
    {
        bail!("xAI ID token subject was invalid");
    }
    match claims.get("exp").and_then(|v| v.as_f64()) {
        Some(exp) if exp > at => {}
        _ => bail!("xAI ID token has expired"),
    }
    match claims.get("iat").and_then(|v| v.as_f64()) {
        Some(iat) if iat <= at + 60.0 => {}
        _ => bail!("xAI ID token issued-at time was invalid"),
    }
    Ok(claims)
}

async fn validate_id_token(id_token: &str) -> Result<Value> {
    load_discovery().await?;
    let header = jwt_part(id_token, 0);
    let kid = header.get("kid").and_then(|k| k.as_str()).unwrap_or("").to_string();
    let mut jwks = load_jwks(false).await?;
    if signing_key(&jwks, &kid).is_none() {
        // A cached key set may be stale after xAI rotates keys.
        jwks = load_jwks(true).await?;
    }
    verify_id_token(id_token, &jwks, now())
}

// ---------------------------------------------------------------------------
// Tokens: normalise, refresh, import
// ---------------------------------------------------------------------------

/// A token endpoint answer as a saved token file: expiry from `expires_in` (3600 when missing),
/// the token endpoint recorded.
pub fn normalize_token_data(data: &Value) -> Result<TokenFile> {
    let Some(object) = data.as_object() else {
        bail!("xAI token response did not include an access token");
    };
    if object.get("access_token").and_then(|v| v.as_str()).is_none() {
        bail!("xAI token response did not include an access token");
    }
    let expires_in = object
        .get("expires_in")
        .and_then(|v| v.as_f64())
        .filter(|v| *v > 0.0)
        .unwrap_or(3600.0);
    let mut map = object.clone();
    map.insert("expires_in".into(), json!(expires_in as u64));
    map.insert("expires_at".into(), json!(now() + expires_in));
    map.insert("token_endpoint".into(), json!(TOKEN_URL));
    serde_json::from_value(Value::Object(map)).context("Reading the xAI token response")
}

/// A refreshed login over the saved one: the new refresh token is kept only when one came.
pub fn merge_tokens(current: &TokenFile, mut fresh: TokenFile) -> TokenFile {
    let keep = |new: &Option<String>, old: &Option<String>| -> Option<String> {
        new.clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| old.clone().filter(|s| !s.trim().is_empty()))
    };
    fresh.refresh_token = keep(&fresh.refresh_token, &current.refresh_token);
    fresh.id_token = keep(&fresh.id_token, &current.id_token);
    let mut extra = current.extra.clone();
    for (key, value) in std::mem::take(&mut fresh.extra) {
        extra.insert(key, value);
    }
    fresh.extra = extra;
    fresh
}

async fn post_token(form: &[(&str, &str)]) -> Result<Value> {
    let response = oauth_request(http().post(TOKEN_URL))
        .form(form)
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .context("Calling the xAI token endpoint")?;
    if response.status().is_redirection() {
        bail!("xAI token endpoint unexpectedly redirected");
    }
    let status = response.status();
    if status.as_u16() >= 400 {
        // Provider bodies are not reflected.
        bail!("xAI token request failed with HTTP {}", status.as_u16());
    }
    response
        .json::<Value>()
        .await
        .map_err(|_| anyhow!("xAI token endpoint returned invalid JSON"))
}

fn token_file(manifest: &ProviderManifest) -> Result<(PathBuf, AuthConfig)> {
    let mut auth = manifest.auth.clone().unwrap_or_default();
    if auth.token_file.trim().is_empty() {
        auth.token_file = "authgrok_tokens.json".into();
    }
    let path = token_store::token_path(manifest, &auth)?;
    Ok((path, auth))
}

fn refresh_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    &LOCK
}

fn expired(tokens: &TokenFile) -> bool {
    match tokens.expires_at {
        Some(at) => now() >= at - REFRESH_MARGIN_SECONDS,
        None => true,
    }
}

async fn try_refresh(tokens: &TokenFile, path: &std::path::Path) -> Option<TokenFile> {
    let refresh = tokens
        .refresh_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    let data = post_token(&[
        ("grant_type", "refresh_token"),
        ("refresh_token", &refresh),
        ("client_id", CLIENT_ID),
    ])
    .await
    .ok()?;
    let fresh = normalize_token_data(&data).ok()?;
    let merged = merge_tokens(tokens, fresh);
    token_store::write_tokens(path, &merged).ok()?;
    Some(merged)
}

fn parse_expiry(value: &Value) -> Option<f64> {
    let number = match value {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => {
            let s = s.trim();
            if s.is_empty() {
                None
            } else if let Ok(n) = s.parse::<f64>() {
                Some(n)
            } else {
                chrono::DateTime::parse_from_rfc3339(&s.replace('Z', "+00:00"))
                    .ok()
                    .map(|d| d.timestamp() as f64)
            }
        }
        _ => None,
    }?;
    if number <= 0.0 {
        return None;
    }
    Some(if number > 10_000_000_000.0 { number / 1000.0 } else { number })
}

/// Read, never modify, a login created by the official Grok CLI (`~/.grok/auth.json`).
pub fn parse_grok_cli_credentials(data: &Value) -> Option<TokenFile> {
    let text = |value: &Value, keys: &[&str]| -> String {
        keys.iter()
            .filter_map(|k| value.get(*k).and_then(|v| v.as_str()))
            .find(|s| !s.is_empty())
            .unwrap_or("")
            .to_string()
    };
    let source = |tokens: &mut TokenFile, name: &str| {
        tokens.extra.insert("_source".into(), json!(name));
    };
    let scope_key = format!("{ISSUER}::{CLIENT_ID}");
    if let Some(oidc) = data.get(&scope_key).filter(|v| v.is_object()) {
        let access = text(oidc, &["key", "access_token", "token"]);
        if !access.is_empty() {
            let mut tokens = TokenFile {
                access_token: access,
                refresh_token: Some(text(oidc, &["refresh_token", "refresh"])).filter(|s| !s.is_empty()),
                expires_at: Some(
                    oidc.get("expires_at")
                        .and_then(parse_expiry)
                        .unwrap_or(now() + 6.0 * 3600.0),
                ),
                token_type: Some("Bearer".into()),
                ..Default::default()
            };
            tokens.extra.insert("token_endpoint".into(), json!(TOKEN_URL));
            source(&mut tokens, "grok-cli");
            return Some(tokens);
        }
    }
    if let Some(legacy) = data
        .get("https://accounts.x.ai/sign-in")
        .filter(|v| v.is_object())
    {
        let access = text(legacy, &["key", "access_token", "token"]);
        if !access.is_empty() {
            let mut tokens = TokenFile {
                access_token: access,
                expires_at: Some(now() + 30.0 * 24.0 * 3600.0),
                token_type: Some("Bearer".into()),
                ..Default::default()
            };
            source(&mut tokens, "grok-cli-legacy");
            return Some(tokens);
        }
    }
    if data.is_object() {
        let access = text(data, &["access_token", "token"]);
        if !access.is_empty() {
            let expiry = data
                .get("expires_at")
                .filter(|v| !v.is_null())
                .or_else(|| data.get("expires"))
                .and_then(parse_expiry);
            let mut tokens = TokenFile {
                access_token: access,
                refresh_token: Some(text(data, &["refresh_token", "refresh"])).filter(|s| !s.is_empty()),
                expires_at: Some(expiry.unwrap_or(now() + 30.0 * 24.0 * 3600.0)),
                token_type: Some(
                    Some(text(data, &["token_type"]))
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "Bearer".into()),
                ),
                ..Default::default()
            };
            tokens.extra.insert("token_endpoint".into(), json!(TOKEN_URL));
            source(&mut tokens, "grok-cli");
            return Some(tokens);
        }
    }
    None
}

fn load_grok_cli_credentials() -> Option<TokenFile> {
    let path = dirs::home_dir()?.join(".grok").join("auth.json");
    let raw = std::fs::read_to_string(path).ok()?;
    parse_grok_cli_credentials(&serde_json::from_str::<Value>(&raw).ok()?)
}

/// Whether a login is saved (it may still need a refresh).
pub fn authgrok_has_login(manifest: &ProviderManifest) -> bool {
    token_file(manifest)
        .ok()
        .and_then(|(path, _)| token_store::read_tokens(&path))
        .map(|t| !t.access_token.trim().is_empty())
        .unwrap_or(false)
}

/// A usable access token: the saved one, a refreshed one, the Grok CLI's login or one from the
/// environment. Never opens a browser.
async fn access_token(manifest: &ProviderManifest, force: bool) -> Result<String> {
    let (path, _) = token_file(manifest)?;
    let _guard = refresh_lock().lock().await;
    let tokens = token_store::read_tokens(&path);
    if let Some(tokens) = tokens.as_ref() {
        if !tokens.access_token.is_empty() && !force && !expired(tokens) {
            return Ok(tokens.access_token.clone());
        }
        if tokens.refresh_token.is_some() {
            if let Some(refreshed) = try_refresh(tokens, &path).await {
                return Ok(refreshed.access_token);
            }
        }
    }
    if let Some(mut cli) = load_grok_cli_credentials() {
        if expired(&cli) && cli.refresh_token.is_some() {
            if let Some(refreshed) = try_refresh(&cli, &path).await {
                cli = refreshed;
            }
        }
        if !cli.access_token.is_empty() && !expired(&cli) {
            token_store::write_tokens(&path, &cli)?;
            return Ok(cli.access_token);
        }
    }
    let env = |name: &str| std::env::var(name).unwrap_or_default().trim().to_string();
    let (env_access, env_refresh) = (env("AUTHGROK_ACCESS_TOKEN"), env("AUTHGROK_REFRESH_TOKEN"));
    if !env_access.is_empty() {
        let mut tokens = TokenFile {
            access_token: env_access.clone(),
            refresh_token: Some(env_refresh).filter(|s| !s.is_empty()),
            expires_at: Some(now() + 3600.0),
            ..Default::default()
        };
        tokens.extra.insert("_source".into(), json!("environment"));
        token_store::write_tokens(&path, &tokens)?;
        return Ok(env_access);
    }
    if !env_refresh.is_empty() {
        let seed = TokenFile {
            refresh_token: Some(env_refresh),
            ..Default::default()
        };
        if let Some(refreshed) = try_refresh(&seed, &path).await {
            return Ok(refreshed.access_token);
        }
    }
    bail!("Sign in required for provider 'authgrok' (AuthGrok has no valid token; run the Grok login first)")
}

/// Refresh the saved login now. Returns the account label.
pub async fn authgrok_refresh(manifest: &ProviderManifest) -> Result<Option<String>> {
    access_token(manifest, true).await?;
    let (path, _) = token_file(manifest)?;
    Ok(token_store::read_tokens(&path).and_then(|t| t.account_label()))
}

/// Forget the saved login and end a pending device login.
pub fn authgrok_logout(manifest: &ProviderManifest) -> Result<bool> {
    if let Some(pending) = pending_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&manifest.id)
    {
        pending.cancel.store(true, Ordering::SeqCst);
    }
    let (path, _) = token_file(manifest)?;
    token_store::remove_tokens(&path)
}

// ---------------------------------------------------------------------------
// Device login (RFC 8628)
// ---------------------------------------------------------------------------

/// The device authorization answer, checked: a safe user code and https verification URLs.
pub fn validate_device_code(data: &Value) -> Result<Value> {
    let Some(object) = data.as_object() else {
        bail!("xAI device authorization returned an invalid response");
    };
    for key in ["device_code", "user_code", "verification_uri"] {
        if object.get(key).and_then(|v| v.as_str()).map(str::is_empty).unwrap_or(true) {
            bail!("xAI device authorization response was incomplete");
        }
    }
    let user_code = object["user_code"].as_str().unwrap_or("");
    if !user_code.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        bail!("xAI device authorization returned an invalid user code");
    }
    let mut urls = vec![object["verification_uri"].as_str().unwrap_or("").to_string()];
    if let Some(complete) = object.get("verification_uri_complete").filter(|v| !v.is_null()) {
        match complete.as_str().filter(|s| !s.is_empty()) {
            Some(s) => urls.push(s.to_string()),
            None => bail!("xAI device authorization returned an invalid verification URL"),
        }
    }
    for url in urls {
        if url.chars().any(|c| (c as u32) < 32) {
            bail!("xAI device authorization returned an invalid verification URL");
        }
        let parsed = url::Url::parse(&url)
            .map_err(|_| anyhow!("xAI device authorization returned an unsafe verification URL"))?;
        if parsed.scheme() != "https" || parsed.host_str().is_none() {
            bail!("xAI device authorization returned an unsafe verification URL");
        }
    }
    let number = |key: &str, default: f64| {
        object
            .get(key)
            .and_then(|v| v.as_f64())
            .filter(|v| *v > 0.0)
            .unwrap_or(default)
    };
    let mut result = object.clone();
    result.insert("expires_in".into(), json!(number("expires_in", 600.0)));
    result.insert("interval".into(), json!(number("interval", DEFAULT_POLL_SECONDS)));
    Ok(Value::Object(result))
}

/// The page to open: it signs the xAI website out first (so the account can be chosen), then
/// continues to the device verification page.
pub fn build_signed_out_device_url(verification_url: &str) -> Result<String> {
    let unsafe_url = || anyhow!("xAI device authorization returned an unsafe verification URL");
    let parsed = url::Url::parse(verification_url).map_err(|_| unsafe_url())?;
    if parsed.scheme() != "https"
        || parsed.host_str() != Some("accounts.x.ai")
        || parsed.port().is_some()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.path() != "/oauth2/device"
        || parsed.fragment().is_some()
    {
        return Err(unsafe_url());
    }
    let mut return_to = parsed.path().to_string();
    if let Some(query) = parsed.query() {
        return_to.push('?');
        return_to.push_str(query);
    }
    let query = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("redirect", "oauth2-provider")
        .append_pair("return_to", &return_to)
        .finish();
    debug_assert!(SIGN_OUT_URL.starts_with(ACCOUNTS_ORIGIN));
    Ok(format!("{SIGN_OUT_URL}?{query}"))
}

/// A device login in progress (one per manifest id).
#[derive(Clone)]
struct Pending {
    open_url: String,
    user_code: String,
    verification_uri: String,
    expires_at: f64,
    cancel: Arc<AtomicBool>,
    /// `Some(Ok(label))` once approved and saved, `Some(Err(message))` when it failed.
    outcome: Option<std::result::Result<String, String>>,
}

fn pending_map() -> &'static Mutex<HashMap<String, Pending>> {
    static MAP: OnceLock<Mutex<HashMap<String, Pending>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

/// What the Providers panel shows while a device login is open.
#[derive(Debug, Clone)]
pub struct GrokLogin {
    pub open_url: String,
    pub user_code: String,
    pub verification_uri: String,
    pub expires_in: u64,
}

/// The state of the device login of this provider, when there is one.
#[derive(Debug, Clone)]
pub struct GrokLoginState {
    pub pending: bool,
    pub error: Option<String>,
    pub login: GrokLogin,
}

pub fn authgrok_login_state(manifest: &ProviderManifest) -> Option<GrokLoginState> {
    let map = pending_map().lock().unwrap_or_else(|p| p.into_inner());
    let pending = map.get(&manifest.id)?;
    let remaining = (pending.expires_at - now()).max(0.0) as u64;
    Some(GrokLoginState {
        pending: pending.outcome.is_none() && remaining > 0,
        error: match &pending.outcome {
            Some(Err(message)) => Some(message.clone()),
            None if remaining == 0 => {
                Some("xAI device authorization expired; try the Grok login again".into())
            }
            _ => None,
        },
        login: GrokLogin {
            open_url: pending.open_url.clone(),
            user_code: pending.user_code.clone(),
            verification_uri: pending.verification_uri.clone(),
            expires_in: remaining,
        },
    })
}

/// Start xAI's device authorization. The caller opens `open_url` and shows `user_code`; the
/// approval is polled in the background and the tokens are saved when it comes.
pub async fn authgrok_begin_login(manifest: &ProviderManifest) -> Result<GrokLogin> {
    load_discovery().await?;
    let response = oauth_request(http().post(DEVICE_CODE_URL))
        .form(&[
            ("client_id", CLIENT_ID),
            ("scope", SCOPE),
            ("referrer", "grok-build"),
        ])
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .context("Calling the xAI device authorization endpoint")?;
    if response.status().is_redirection() {
        bail!("xAI device authorization endpoint unexpectedly redirected");
    }
    if response.status().as_u16() >= 400 {
        bail!(
            "xAI device authorization failed with HTTP {}",
            response.status().as_u16()
        );
    }
    let data: Value = response
        .json()
        .await
        .map_err(|_| anyhow!("xAI device authorization returned invalid JSON"))?;
    let device = validate_device_code(&data)?;
    let verification = device
        .get("verification_uri_complete")
        .and_then(|v| v.as_str())
        .or_else(|| device.get("verification_uri").and_then(|v| v.as_str()))
        .unwrap_or("")
        .to_string();
    let open_url = build_signed_out_device_url(&verification)?;
    let expires_in = device.get("expires_in").and_then(|v| v.as_f64()).unwrap_or(600.0);
    let login = GrokLogin {
        open_url: open_url.clone(),
        user_code: device["user_code"].as_str().unwrap_or("").to_string(),
        verification_uri: device["verification_uri"].as_str().unwrap_or("").to_string(),
        expires_in: expires_in as u64,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    if let Some(old) = pending_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(
            manifest.id.clone(),
            Pending {
                open_url,
                user_code: login.user_code.clone(),
                verification_uri: login.verification_uri.clone(),
                expires_at: now() + expires_in,
                cancel: cancel.clone(),
                outcome: None,
            },
        )
    {
        old.cancel.store(true, Ordering::SeqCst);
    }
    // Overlap the signing-key retrieval with the user's browser interaction.
    tokio::spawn(async {
        let _ = load_jwks(false).await;
    });
    let manifest = manifest.clone();
    tokio::spawn(async move {
        let result = poll_device(&manifest, &device, &cancel).await;
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        let mut map = pending_map().lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = map.get_mut(&manifest.id) {
            if Arc::ptr_eq(&entry.cancel, &cancel) {
                entry.outcome = Some(result.map_err(|e| e.to_string()));
            }
        }
    });
    Ok(login)
}

async fn poll_device(
    manifest: &ProviderManifest,
    device: &Value,
    cancel: &AtomicBool,
) -> Result<String> {
    let mut interval = device
        .get("interval")
        .and_then(|v| v.as_f64())
        .unwrap_or(DEFAULT_POLL_SECONDS)
        .max(1.0);
    let expires_in = device.get("expires_in").and_then(|v| v.as_f64()).unwrap_or(300.0).max(1.0);
    let deadline = Instant::now() + Duration::from_secs_f64(expires_in.min(300.0));
    let device_code = device["device_code"].as_str().unwrap_or("").to_string();
    let tokens = loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            bail!("xAI device authorization timed out; try the Grok login again");
        }
        let wait = Duration::from_secs_f64(interval).min(remaining);
        let wake = Instant::now() + wait;
        while Instant::now() < wake {
            if cancel.load(Ordering::SeqCst) {
                bail!("xAI device authorization was cancelled");
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        if cancel.load(Ordering::SeqCst) {
            bail!("xAI device authorization was cancelled");
        }
        let response = oauth_request(http().post(TOKEN_URL))
            .form(&[
                ("grant_type", DEVICE_GRANT),
                ("device_code", device_code.as_str()),
                ("client_id", CLIENT_ID),
            ])
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .context("Calling the xAI device token endpoint")?;
        if response.status().is_redirection() {
            bail!("xAI device token endpoint unexpectedly redirected");
        }
        let status = response.status();
        let data: Value = response
            .json()
            .await
            .map_err(|_| anyhow!("xAI device token endpoint returned invalid JSON"))?;
        if status.as_u16() < 400 {
            let tokens = normalize_token_data(&data)?;
            if tokens.refresh_token.as_deref().map(str::is_empty).unwrap_or(true) {
                bail!("xAI device token response did not include a refresh token");
            }
            if tokens.id_token.as_deref().map(str::is_empty).unwrap_or(true) {
                bail!("xAI device token response did not include an ID token");
            }
            break tokens;
        }
        let error = data.get("error").and_then(|v| v.as_str()).unwrap_or("");
        let detail = data
            .get("error_description")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(error);
        match error {
            "authorization_pending" => continue,
            "slow_down" => {
                interval += SLOW_DOWN_SECONDS;
                continue;
            }
            "access_denied" => bail!("xAI device authorization was denied"),
            "expired_token" => bail!("xAI device authorization expired; try the Grok login again"),
            _ => bail!(
                "xAI device authorization failed: {}",
                if detail.is_empty() { "unknown error" } else { detail }
            ),
        }
    };
    let claims = validate_id_token(tokens.id_token.as_deref().unwrap_or("")).await?;
    let field = |name: &str| claims.get(name).and_then(|v| v.as_str()).unwrap_or("").to_string();
    let (email, name, subject) = (field("email"), field("name"), field("sub"));
    let label = [&email, &name, &subject]
        .into_iter()
        .find(|s| !s.is_empty())
        .cloned()
        .unwrap_or_default();
    let mut saved = tokens;
    saved
        .extra
        .insert("account".into(), json!(label.clone()));
    saved.extra.insert(
        "account_info".into(),
        json!({"email": email, "name": name, "subject": subject}),
    );
    let (path, _) = token_file(manifest)?;
    token_store::write_tokens(&path, &saved)?;
    Ok(label)
}

// ---------------------------------------------------------------------------
// Responses request
// ---------------------------------------------------------------------------

fn text_of(content: &str) -> String {
    content.trim().to_string()
}

/// The Responses `reasoning.effort` for a request. Grok reasoning cannot be turned off: thinking
/// off (no effort, or "none") is the lowest effort; `xhigh` exists only for multi-agent models.
pub fn grok_effort(requested: Option<&str>, model: &str) -> &'static str {
    let multi_agent = model.to_ascii_lowercase().contains("multi-agent");
    let effort = requested.map(|e| e.trim().to_ascii_lowercase()).unwrap_or_default();
    match effort.as_str() {
        "" | "none" | "minimal" | "low" => "low",
        "medium" => "medium",
        "xhigh" if multi_agent => "xhigh",
        _ => "high",
    }
}

pub fn build_body(req: &CompletionRequest, model: &str) -> Value {
    let mut instructions: Vec<String> = Vec::new();
    if !req.system_prompt.trim().is_empty() {
        instructions.push(text_of(&req.system_prompt));
    }
    let mut input: Vec<Value> = Vec::new();
    for message in &req.messages {
        let role = message.role.trim().to_ascii_lowercase();
        if role == "system" || role == "developer" {
            let text = text_of(&message.content);
            if !text.is_empty() {
                instructions.push(text);
            }
            continue;
        }
        let role = if role == "assistant" { "assistant" } else { "user" };
        let kind = if role == "assistant" { "output_text" } else { "input_text" };
        input.push(json!({
            "type": "message",
            "role": role,
            "content": [{ "type": kind, "text": message.content }],
        }));
    }
    let mut body = json!({
        "model": model,
        "input": input,
        "store": false,
        "stream": true,
        "include": ["reasoning.encrypted_content"],
    });
    if !instructions.is_empty() {
        body["instructions"] = json!(instructions.join("\n\n"));
    }
    if let Some(max) = req.max_tokens {
        body["max_output_tokens"] = json!(max);
    }
    if let Some(temperature) = req.temperature {
        body["temperature"] = json!(temperature);
    }
    body["reasoning"] = json!({ "effort": grok_effort(req.reasoning_effort.as_deref(), model) });
    body
}

fn proxy_headers(
    request: reqwest::RequestBuilder,
    token: &str,
    model: &str,
    session_id: &str,
    streaming: bool,
) -> reqwest::RequestBuilder {
    let headless = std::env::var("SPACE_ID").is_ok()
        || std::env::var("DOCKER_CONTAINER").map(|v| v == "true").unwrap_or(false)
        || std::env::var("KUBERNETES_SERVICE_HOST").is_ok();
    let model_header = model.to_ascii_lowercase();
    let model_header = model_header.rsplit('/').next().unwrap_or(DEFAULT_MODEL).to_string();
    let mut request = request
        .header(
            "Accept",
            if streaming { "text/event-stream" } else { "application/json" },
        )
        .header("Accept-Encoding", "identity")
        .header("Authorization", format!("Bearer {token}"))
        .header("User-Agent", user_agent())
        .header("X-XAI-Token-Auth", "xai-grok-cli")
        .header("x-authenticateresponse", "authenticate-response")
        .header("x-grok-client-identifier", "glossarion")
        .header("x-grok-client-version", client_version())
        .header("x-grok-client-mode", if headless { "headless" } else { "interactive" });
    if streaming {
        request = request
            .header("Content-Type", "application/json")
            .header("x-grok-conv-id", session_id)
            .header("x-grok-req-id", uuid_v4())
            .header("x-grok-model-override", model_header)
            .header("x-grok-session-id", session_id);
    }
    request
}

fn base_url(manifest: &ProviderManifest, over: Option<&str>) -> String {
    over.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("AUTHGROK_BASE_URL")
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        })
        .or_else(|| Some(manifest.base_url.trim().to_string()).filter(|v| !v.is_empty()))
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_string())
        .trim_end_matches('/')
        .to_string()
}

/// What a Responses stream said.
#[derive(Debug, Default, PartialEq)]
pub struct StreamResult {
    pub content: String,
    pub thinking: String,
    pub finish_reason: String,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub error: Option<Value>,
}

fn response_result(data: &Value) -> StreamResult {
    let mut content = String::new();
    for item in data.get("output").and_then(|v| v.as_array()).into_iter().flatten() {
        if item.get("type").and_then(|v| v.as_str()) != Some("message") {
            continue;
        }
        for part in item.get("content").and_then(|v| v.as_array()).into_iter().flatten() {
            if part.get("type").and_then(|v| v.as_str()) == Some("output_text") {
                content.push_str(part.get("text").and_then(|v| v.as_str()).unwrap_or(""));
            }
        }
    }
    let status = data.get("status").and_then(|v| v.as_str()).unwrap_or("");
    let finish_reason = match status {
        "incomplete" => {
            let reason = data
                .pointer("/incomplete_details/reason")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if reason.contains("token") {
                "length".to_string()
            } else if reason.is_empty() {
                "incomplete".to_string()
            } else {
                reason.to_string()
            }
        }
        "failed" => "error".to_string(),
        _ => "stop".to_string(),
    };
    let usage = data.get("usage").filter(|u| u.is_object());
    StreamResult {
        content,
        finish_reason,
        input_tokens: usage.and_then(|u| u.get("input_tokens")).and_then(|v| v.as_u64()),
        output_tokens: usage.and_then(|u| u.get("output_tokens")).and_then(|v| v.as_u64()),
        error: data.get("error").filter(|e| !e.is_null()).cloned(),
        ..Default::default()
    }
}

/// Parse a Responses SSE body (or a single JSON response).
pub fn parse_responses_stream(raw: &str) -> StreamResult {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
            if value.get("type").is_none() {
                return response_result(&value);
            }
        }
    }
    let mut deltas = String::new();
    let mut thinking = String::new();
    let mut last: Option<Value> = None;
    for line in raw.lines() {
        let line = line.trim();
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        let payload = payload.trim();
        if payload == "[DONE]" {
            break;
        }
        let Ok(data) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        if !data.is_object() {
            continue;
        }
        let kind = data.get("type").and_then(|v| v.as_str()).unwrap_or("").to_string();
        match kind.as_str() {
            "response.output_text.delta" => {
                deltas.push_str(data.get("delta").and_then(|v| v.as_str()).unwrap_or(""));
            }
            "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
                thinking.push_str(
                    &data
                        .get("delta")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .replace("\\n", "\n"),
                );
            }
            "response.completed" | "response.incomplete" => {
                let response = data.get("response").filter(|r| r.is_object()).unwrap_or(&data);
                let mut result = response_result(response);
                if result.content.is_empty() {
                    result.content = deltas;
                }
                if kind == "response.incomplete" && result.finish_reason == "stop" {
                    result.finish_reason = "length".into();
                }
                result.thinking = thinking;
                return result;
            }
            "response.failed" | "error" => {
                let response = data.get("response").filter(|r| r.is_object()).unwrap_or(&data);
                let mut result = response_result(response);
                result.content = deltas;
                result.finish_reason = "error".into();
                result.error = Some(
                    response
                        .get("error")
                        .or_else(|| data.get("error"))
                        .filter(|e| !e.is_null())
                        .cloned()
                        .unwrap_or_else(|| json!({ "type": kind })),
                );
                result.thinking = thinking;
                return result;
            }
            _ => {}
        }
        last = Some(data);
    }
    if !deltas.is_empty() {
        return StreamResult {
            content: deltas,
            thinking,
            finish_reason: "stop".into(),
            ..Default::default()
        };
    }
    if let Some(last) = last {
        let mut result = response_result(&last);
        result.thinking = thinking;
        return result;
    }
    StreamResult {
        thinking,
        finish_reason: "error".into(),
        ..Default::default()
    }
}

/// A failed HTTP answer with xAI's own error metadata (request and prompt fields are ignored:
/// story text echoed in a diagnostic must not look like a safety signal).
#[derive(Debug, PartialEq)]
pub struct HttpFailure {
    pub status: u16,
    pub detail: String,
    pub safety: bool,
}

fn safety_check_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bSAFETY_CHECK_TYPE_[A-Z0-9_]+\b").unwrap())
}

pub fn classify_http_error(status: u16, body: &str) -> HttpFailure {
    const MARKERS: [&str; 7] = [
        "censorship_blocked",
        "content_filter",
        "content_filtered",
        "content_policy_violation",
        "prohibited_content",
        "safety_check_failed",
        "safety_violation",
    ];
    const FIELDS: [&str; 8] = [
        "message",
        "code",
        "type",
        "reason",
        "failed_check",
        "failedCheck",
        "safety_check",
        "safetyCheck",
    ];
    let value: String = body.chars().take(16_384).collect();
    let scalar = |v: &Value| -> Option<String> {
        match v {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        }
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&value) else {
        let text: String = value.trim().chars().take(1000).collect();
        let metadata: String = value.trim().chars().take(4000).collect();
        return HttpFailure {
            status,
            detail: if text.is_empty() { "request failed".into() } else { text },
            safety: safety_check_pattern().is_match(&metadata),
        };
    };
    let Some(root) = parsed.as_object() else {
        let text: String = value.trim().chars().take(1000).collect();
        return HttpFailure {
            status,
            detail: if text.is_empty() { "request failed".into() } else { text },
            safety: false,
        };
    };
    let error_value = root.get("error");
    let detail_value = root.get("detail");
    let mut containers: Vec<&Map<String, Value>> = Vec::new();
    if let Some(m) = error_value.and_then(|v| v.as_object()) {
        containers.push(m);
    }
    if let Some(m) = detail_value.and_then(|v| v.as_object()) {
        containers.push(m);
    }
    containers.push(root);
    let mut metadata: Vec<String> = Vec::new();
    for container in &containers {
        for field in FIELDS {
            if let Some(text) = container.get(field).and_then(scalar) {
                metadata.push(text);
            }
        }
    }
    if let Some(text) = error_value.and_then(scalar) {
        metadata.push(text);
    }
    if let Some(text) = detail_value.and_then(scalar) {
        metadata.push(text);
    }
    let first = |field: &str| containers.iter().find_map(|c| c.get(field).and_then(scalar));
    let mut message = first("message");
    if message.is_none() {
        message = error_value.and_then(scalar).or_else(|| detail_value.and_then(scalar));
    }
    let detail: String = message
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| {
            let inner = error_value.or(detail_value);
            match inner {
                Some(Value::Object(m)) => m
                    .get("message")
                    .or_else(|| m.get("type"))
                    .and_then(scalar)
                    .unwrap_or_else(|| "request failed".into()),
                Some(other) => other.to_string(),
                None => value.trim().to_string(),
            }
        })
        .chars()
        .take(1000)
        .collect();
    let metadata_text: String = metadata.join(" ").chars().take(4000).collect();
    let code_markers: Vec<String> = ["code", "type"]
        .iter()
        .filter_map(|f| first(f))
        .map(|v| v.trim().to_ascii_lowercase().replace('-', "_"))
        .collect();
    let structured_block = status == 403
        && metadata_text
            .to_ascii_lowercase()
            .contains("content violates usage guidelines");
    let safety = safety_check_pattern().is_match(&metadata_text)
        || code_markers.iter().any(|m| MARKERS.contains(&m.as_str()))
        || structured_block;
    HttpFailure {
        status,
        detail: if detail.is_empty() { "request failed".into() } else { detail },
        safety,
    }
}

pub struct AuthGrokAdapter {
    pub manifest: ProviderManifest,
}

fn model_id(req: &CompletionRequest) -> String {
    let trimmed = req.model.trim();
    let name = trimmed
        .strip_prefix("authgrok/")
        .or_else(|| trimmed.strip_prefix("AuthGrok/"))
        .unwrap_or(trimmed)
        .trim();
    if name.is_empty() {
        DEFAULT_MODEL.to_string()
    } else {
        name.to_string()
    }
}

impl AuthGrokAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let model = model_id(&req);
        let base = base_url(&self.manifest, req.base_url_override.as_deref());
        let url = if base.ends_with("/responses") {
            base
        } else {
            format!("{base}/responses")
        };
        let body = build_body(&req, &model);
        let status_line = |text: &str| {
            if let Some(callback) = on_delta.as_ref() {
                callback(StreamDelta::Status(text.to_string()));
            }
        };
        status_line("🔑 AuthGrok: checking the xAI login…");
        let mut token = access_token(&self.manifest, false).await?;
        let session_id = uuid_v4();
        let mut forced = false;
        loop {
            let started = Instant::now();
            let response = proxy_headers(http().post(&url), &token, &model, &session_id, true)
                .json(&body)
                .send()
                .await
                .context("Calling the Grok Responses endpoint")?;
            let status = response.status();
            if status.is_redirection() {
                bail!("AuthGrok Responses endpoint unexpectedly redirected");
            }
            if status.is_success() {
                status_line(&format!(
                    "⏳ AuthGrok: response headers received in {:.1}s; waiting for first token",
                    started.elapsed().as_secs_f64()
                ));
                let (raw, ttft_ms, was_streamed) = read_sse_body_streaming_with_timeout(
                    response,
                    on_delta.clone(),
                    req.read_timeout_secs,
                )
                .await?;
                let result = parse_responses_stream(&raw);
                if result.finish_reason == "error" {
                    let detail = result
                        .error
                        .as_ref()
                        .map(|e| {
                            e.get("message")
                                .and_then(|m| m.as_str())
                                .map(str::to_string)
                                .unwrap_or_else(|| e.to_string())
                        })
                        .unwrap_or_else(|| "the response ended without a result".into());
                    bail!("AuthGrok request failed: {detail}");
                }
                if result.content.trim().is_empty() {
                    bail!("AuthGrok returned an empty response");
                }
                return Ok(CompletionResponse {
                    text: result.content.clone(),
                    thinking_text: result.thinking,
                    raw_text: result.content,
                    model: format!("authgrok/{model}"),
                    input_tokens: result.input_tokens,
                    output_tokens: result.output_tokens,
                    finish_reason: Some(result.finish_reason),
                    ttft_ms,
                    was_streamed,
                    ..Default::default()
                });
            }
            let headers = response.headers().clone();
            let raw = response.text().await.unwrap_or_default();
            let code = status.as_u16();
            if code == 401 && !forced {
                // The token was refused: refresh once without using up a retry.
                status_line("🔄 AuthGrok: HTTP 401; refreshing the xAI token and retrying…");
                token = access_token(&self.manifest, true).await?;
                forced = true;
                continue;
            }
            let failure = classify_http_error(code, &raw);
            if failure.safety {
                // A safety block is a result, not a failure: the dispatcher escalates it.
                return Ok(CompletionResponse {
                    text: String::new(),
                    raw_text: failure.detail,
                    model: format!("authgrok/{model}"),
                    finish_reason: Some("prohibited_content".into()),
                    ..Default::default()
                });
            }
            let retry = crate::stream_guards::parse_retry_after(&headers, &raw)
                .map(|s| format!(" (retry_after={s}s)"))
                .unwrap_or_default();
            bail!("AuthGrok HTTP {}: {}{retry}", failure.status, failure.detail);
        }
    }
}

#[async_trait]
impl ModelProvider for AuthGrokAdapter {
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
        base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        let token = access_token(&self.manifest, false).await?;
        let url = format!("{}/models-v2", base_url(&self.manifest, base_url_override));
        let response = proxy_headers(http().get(&url), &token, DEFAULT_MODEL, &uuid_v4(), false)
            .timeout(Duration::from_secs(15))
            .send()
            .await
            .context("Calling the Grok model catalog")?;
        if response.status().is_redirection() {
            bail!("xAI model catalog unexpectedly redirected");
        }
        if !response.status().is_success() {
            bail!(
                "AuthGrok model catalog failed with HTTP {}",
                response.status().as_u16()
            );
        }
        let data: Value = response.json().await?;
        Ok(parse_model_ids(&data)
            .into_iter()
            .map(|id| ModelEntry {
                id: format!("authgrok/{id}"),
                provider: "authgrok".into(),
                polled: true,
            })
            .collect())
    }
}

/// Model ids of `/models-v2`: `models` or `data`, entries as strings or objects.
pub fn parse_model_ids(data: &Value) -> Vec<String> {
    let entries = if data.is_array() {
        Some(data)
    } else {
        data.get("models").or_else(|| data.get("data"))
    };
    let mut out: Vec<String> = Vec::new();
    for entry in entries.and_then(|e| e.as_array()).into_iter().flatten() {
        let id = match entry {
            Value::String(s) => Some(s.as_str()),
            Value::Object(map) => ["id", "model", "name"]
                .iter()
                .filter_map(|k| map.get(*k).and_then(|v| v.as_str()))
                .find(|s| !s.is_empty()),
            _ => None,
        };
        if let Some(id) = id.filter(|s| !s.is_empty()) {
            if !out.iter().any(|existing| existing == id) {
                out.push(id.to_string());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::ChatMessage;
    use p256::ecdsa::{signature::Signer, SigningKey};

    fn jwks_and_token(claims: Value, kid: &str) -> (Value, String) {
        let key = SigningKey::from_bytes(&[7u8; 32].into()).unwrap();
        let point = key.verifying_key().to_encoded_point(false);
        let jwks = json!({"keys": [{
            "kty": "EC", "crv": "P-256", "alg": "ES256", "kid": "k1", "use": "sig",
            "x": URL_SAFE_NO_PAD.encode(point.x().unwrap()),
            "y": URL_SAFE_NO_PAD.encode(point.y().unwrap()),
        }]});
        let header = URL_SAFE_NO_PAD.encode(json!({"alg": "ES256", "kid": kid}).to_string());
        let payload = URL_SAFE_NO_PAD.encode(claims.to_string());
        let signed = format!("{header}.{payload}");
        let signature: Signature = key.sign(signed.as_bytes());
        (
            jwks,
            format!("{signed}.{}", URL_SAFE_NO_PAD.encode(signature.to_bytes())),
        )
    }

    fn good_claims() -> Value {
        json!({"iss": ISSUER, "aud": CLIENT_ID, "sub": "user-1", "email": "a@b.co",
               "exp": now() + 600.0, "iat": now() - 5.0})
    }

    #[test]
    fn id_token_signature_and_claims_are_checked() {
        let (jwks, token) = jwks_and_token(good_claims(), "k1");
        let claims = verify_id_token(&token, &jwks, now()).unwrap();
        assert_eq!(claims["email"], "a@b.co");

        // a wrong key id, a tampered payload, and bad claims are all refused
        let (jwks2, other_kid) = jwks_and_token(good_claims(), "other");
        assert!(verify_id_token(&other_kid, &jwks2, now()).is_err());
        let mut parts: Vec<String> = token.split('.').map(str::to_string).collect();
        parts[1] = URL_SAFE_NO_PAD.encode(json!({"iss": ISSUER, "sub": "evil"}).to_string());
        assert!(verify_id_token(&parts.join("."), &jwks, now())
            .unwrap_err()
            .to_string()
            .contains("signature"));

        for (name, patch) in [
            ("issuer", json!({"iss": "https://evil.example"})),
            ("audience", json!({"aud": "someone-else"})),
            ("expired", json!({"exp": now() - 10.0})),
            ("issued-at", json!({"iat": now() + 3600.0})),
            ("subject", json!({"sub": ""})),
        ] {
            let mut claims = good_claims();
            for (k, v) in patch.as_object().unwrap() {
                claims[k] = v.clone();
            }
            let (jwks, token) = jwks_and_token(claims, "k1");
            assert!(verify_id_token(&token, &jwks, now()).is_err(), "{name}");
        }
        // an audience list that includes the client is fine
        let mut claims = good_claims();
        claims["aud"] = json!(["other", CLIENT_ID]);
        let (jwks, token) = jwks_and_token(claims, "k1");
        assert!(verify_id_token(&token, &jwks, now()).is_ok());
    }

    #[test]
    fn discovery_must_match_the_pinned_endpoints() {
        let good = json!({
            "issuer": ISSUER, "authorization_endpoint": AUTHORIZATION_URL,
            "token_endpoint": TOKEN_URL, "jwks_uri": JWKS_URL,
            "id_token_signing_alg_values_supported": ["ES256"],
        });
        assert!(check_discovery(&good).is_ok());
        let mut moved = good.clone();
        moved["token_endpoint"] = json!("https://evil.example/token");
        assert!(check_discovery(&moved).unwrap_err().to_string().contains("token_endpoint"));
        let mut weak = good.clone();
        weak["id_token_signing_alg_values_supported"] = json!(["RS256"]);
        assert!(check_discovery(&weak).is_err());
    }

    #[test]
    fn device_code_is_validated() {
        let good = json!({"device_code": "dc", "user_code": "ABCD-1234",
            "verification_uri": "https://accounts.x.ai/oauth2/device",
            "verification_uri_complete": "https://accounts.x.ai/oauth2/device?user_code=ABCD-1234"});
        let checked = validate_device_code(&good).unwrap();
        assert_eq!(checked["interval"], json!(5.0));
        assert_eq!(checked["expires_in"], json!(600.0));
        for bad in [
            json!({"device_code": "dc", "user_code": "AB CD", "verification_uri": "https://accounts.x.ai/oauth2/device"}),
            json!({"device_code": "dc", "user_code": "ABCD", "verification_uri": "http://accounts.x.ai/oauth2/device"}),
            json!({"device_code": "", "user_code": "ABCD", "verification_uri": "https://accounts.x.ai/oauth2/device"}),
            json!({"device_code": "dc", "user_code": "ABCD", "verification_uri": "https://accounts.x.ai/oauth2/device", "verification_uri_complete": ""}),
            json!("nope"),
        ] {
            assert!(validate_device_code(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn signed_out_url_only_wraps_the_xai_device_page() {
        let url = build_signed_out_device_url(
            "https://accounts.x.ai/oauth2/device?user_code=ABCD-1234",
        )
        .unwrap();
        assert_eq!(
            url,
            "https://accounts.x.ai/sign-out?redirect=oauth2-provider&return_to=%2Foauth2%2Fdevice%3Fuser_code%3DABCD-1234"
        );
        for bad in [
            "https://evil.example/oauth2/device",
            "http://accounts.x.ai/oauth2/device",
            "https://accounts.x.ai/other",
            "https://accounts.x.ai/oauth2/device#frag",
            "https://accounts.x.ai:8443/oauth2/device",
            "https://user@accounts.x.ai/oauth2/device",
        ] {
            assert!(build_signed_out_device_url(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn effort_follows_the_python_rules() {
        assert_eq!(grok_effort(None, "grok-4.5"), "low");
        assert_eq!(grok_effort(Some("none"), "grok-4.5"), "low");
        assert_eq!(grok_effort(Some("minimal"), "grok-4.5"), "low");
        assert_eq!(grok_effort(Some("medium"), "grok-4.5"), "medium");
        assert_eq!(grok_effort(Some("high"), "grok-4.5"), "high");
        assert_eq!(grok_effort(Some("xhigh"), "grok-4.5"), "high");
        assert_eq!(grok_effort(Some("xhigh"), "grok-4.20-multi-agent-0309"), "xhigh");
        assert_eq!(grok_effort(Some("weird"), "grok-4.5"), "high");
    }

    #[test]
    fn body_uses_the_responses_format() {
        let req = CompletionRequest {
            model: "authgrok/grok-4.5".into(),
            system_prompt: "Be brief.".into(),
            messages: vec![
                ChatMessage { role: "system".into(), content: "Extra rule.".into() },
                ChatMessage { role: "user".into(), content: "Hi".into() },
                ChatMessage { role: "assistant".into(), content: "Hello".into() },
            ],
            temperature: Some(0.5),
            max_tokens: Some(2000),
            reasoning_effort: Some("high".into()),
            ..Default::default()
        };
        assert_eq!(model_id(&req), "grok-4.5");
        let body = build_body(&req, "grok-4.5");
        assert_eq!(body["instructions"], "Be brief.\n\nExtra rule.");
        assert_eq!(body["input"][0]["content"][0]["type"], "input_text");
        assert_eq!(body["input"][1]["content"][0]["type"], "output_text");
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert_eq!(body["include"][0], "reasoning.encrypted_content");
        assert_eq!(body["max_output_tokens"], 2000);
        assert_eq!(body["reasoning"]["effort"], "high");
        assert_eq!(body["input"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn stream_separates_reasoning_and_maps_finish_reasons() {
        let raw = concat!(
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"think\\nmore\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hel\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"lo\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[],\"usage\":{\"input_tokens\":3,\"output_tokens\":4}}}\n\n"
        );
        let result = parse_responses_stream(raw);
        assert_eq!(result.content, "Hello");
        assert_eq!(result.thinking, "think\nmore");
        assert_eq!(result.finish_reason, "stop");
        assert_eq!((result.input_tokens, result.output_tokens), (Some(3), Some(4)));

        let cut = "data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"part\"}]}]}}\n\n";
        let result = parse_responses_stream(cut);
        assert_eq!((result.content.as_str(), result.finish_reason.as_str()), ("part", "length"));

        let failed = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"message\":\"boom\"}}}\n\n";
        let result = parse_responses_stream(failed);
        assert_eq!(result.finish_reason, "error");
        assert_eq!(result.error.unwrap()["message"], "boom");

        assert_eq!(parse_responses_stream("").finish_reason, "error");
    }

    #[test]
    fn safety_errors_are_recognised_from_provider_metadata_only() {
        let by_check = classify_http_error(
            400,
            r#"{"error":{"message":"blocked","code":"x","failed_check":"SAFETY_CHECK_TYPE_CSAM"}}"#,
        );
        assert!(by_check.safety);
        let by_code = classify_http_error(400, r#"{"error":{"message":"no","code":"content-filtered"}}"#);
        assert!(by_code.safety);
        let by_guideline = classify_http_error(
            403,
            r#"{"error":{"message":"Content violates usage guidelines"}}"#,
        );
        assert!(by_guideline.safety);
        // the same words in a non-403 answer, or echoed from the prompt, are not a safety signal
        assert!(!classify_http_error(400, r#"{"error":{"message":"Content violates usage guidelines"}}"#).safety);
        assert!(!classify_http_error(500, r#"{"error":{"message":"oops"},"input":"SAFETY_CHECK_TYPE_X prohibited_content"}"#).safety);
        let plain = classify_http_error(429, r#"{"code":"rate-limit","error":"Slow down"}"#);
        assert!(!plain.safety);
        assert_eq!(plain.detail, "Slow down");
        assert_eq!(classify_http_error(502, "Bad gateway").detail, "Bad gateway");
    }

    #[test]
    fn tokens_are_normalised_and_merged() {
        let fresh = normalize_token_data(&json!({"access_token": "a2", "expires_in": 7200.0})).unwrap();
        assert!(fresh.expires_at.unwrap() > now() + 7000.0);
        assert_eq!(fresh.extra["token_endpoint"], TOKEN_URL);
        assert!(normalize_token_data(&json!({"token": "x"})).is_err());
        assert_eq!(
            normalize_token_data(&json!({"access_token": "a", "expires_in": -5}))
                .unwrap()
                .expires_in,
            Some(3600)
        );

        let mut current = TokenFile {
            access_token: "a1".into(),
            refresh_token: Some("r1".into()),
            id_token: Some("id1".into()),
            ..Default::default()
        };
        current.extra.insert("account".into(), json!("a@b.co"));
        let merged = merge_tokens(&current, fresh);
        assert_eq!(merged.access_token, "a2");
        assert_eq!(merged.refresh_token.as_deref(), Some("r1"));
        assert_eq!(merged.id_token.as_deref(), Some("id1"));
        assert_eq!(merged.account_label().as_deref(), Some("a@b.co"));
        let rotated = normalize_token_data(&json!({"access_token": "a3", "refresh_token": "r2"})).unwrap();
        assert_eq!(merge_tokens(&current, rotated).refresh_token.as_deref(), Some("r2"));
    }

    #[test]
    fn grok_cli_credentials_are_read_in_each_known_shape() {
        let scoped = json!({format!("{ISSUER}::{CLIENT_ID}"): {
            "key": "ak", "refresh_token": "rk", "expires_at": 1_900_000_000_000u64}});
        let tokens = parse_grok_cli_credentials(&scoped).unwrap();
        assert_eq!(tokens.access_token, "ak");
        assert_eq!(tokens.refresh_token.as_deref(), Some("rk"));
        assert_eq!(tokens.expires_at, Some(1_900_000_000.0));
        let legacy = json!({"https://accounts.x.ai/sign-in": {"token": "lk"}});
        let tokens = parse_grok_cli_credentials(&legacy).unwrap();
        assert_eq!((tokens.access_token.as_str(), tokens.refresh_token), ("lk", None));
        let flat = json!({"access_token": "fk", "refresh": "fr", "expires": "2030-01-01T00:00:00Z"});
        let tokens = parse_grok_cli_credentials(&flat).unwrap();
        assert_eq!(tokens.refresh_token.as_deref(), Some("fr"));
        assert!(tokens.expires_at.unwrap() > 1_800_000_000.0);
        assert!(parse_grok_cli_credentials(&json!({"other": 1})).is_none());
    }

    #[test]
    fn model_catalog_accepts_strings_and_objects() {
        let data = json!({"models": ["grok-4.5", {"id": "grok-build"}, {"model": "grok-4.5"}, {"name": "x"}, 7]});
        assert_eq!(parse_model_ids(&data), vec!["grok-4.5", "grok-build", "x"]);
        assert_eq!(parse_model_ids(&json!({"data": [{"id": "a"}]})), vec!["a"]);
        assert!(parse_model_ids(&json!({})).is_empty());
    }

    #[test]
    fn uuid_has_the_v4_shape() {
        let id = uuid_v4();
        assert_eq!(id.len(), 36);
        assert_eq!(&id[14..15], "4");
        assert!(matches!(&id[19..20], "8" | "9" | "a" | "b"));
        assert_ne!(id, uuid_v4());
    }
}
