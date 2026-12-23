//! AuthNan (`authnan/`): NanoGPT through a browser-approved API key.
//!
//! Ported from Python Glossarion's `authnan_auth.py`. The sign-in is NanoGPT's PKCE approval
//! page with a loopback callback; the key it returns has no refresh token. Chat is the
//! OpenAI-compatible subscription API (`/api/subscription/v1/chat/completions`) with that key,
//! so the request itself is built by the OpenAI-compatible adapter.

use crate::adapter::{
    build_adapter, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider,
    StreamCallback, StreamDelta,
};
use crate::auth::oauth::{accept_callback, generate_pkce, open_url, random_state, AuthUrl};
use crate::auth::sign_in::{sign_in_once, SignInError, SignInText};
use crate::auth::token_store::{self, TokenFile};
use crate::manifest::{AdapterKind, AuthConfig, ProviderManifest};
use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;

const AUTH_URL: &str = "https://nano-gpt.com/auth";
const KEY_URL: &str = "https://nano-gpt.com/api/v1/auth/keys";
pub const SUBSCRIPTION_BASE_URL: &str = "https://nano-gpt.com/api/subscription/v1";
const SCOPES: &str = "api.use models.read";
const PENDING_SECONDS: u64 = 300;

fn now() -> f64 {
    chrono::Utc::now().timestamp() as f64
}

/// The NanoGPT approval page, returning to `redirect_uri` with a code.
pub fn build_auth_url(challenge: &str, state: &str, redirect_uri: &str) -> String {
    let query = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("callback_url", redirect_uri)
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("scope", SCOPES)
        .append_pair("state", state)
        .finish();
    format!("{AUTH_URL}?{query}")
}

/// The key response as a saved login: `key` becomes the access token (no whitespace allowed),
/// `Bearer` is the default token type, and an `expires_in` becomes an `expires_at`.
pub fn normalize_tokens(data: &Value) -> Result<TokenFile> {
    let Some(object) = data.as_object() else {
        bail!("NanoGPT returned an invalid key response");
    };
    let key = object
        .get("key")
        .or_else(|| object.get("access_token"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if key.trim().is_empty() || key.chars().any(char::is_whitespace) {
        bail!("NanoGPT did not return a usable API key");
    }
    let mut map = object.clone();
    map.remove("key");
    map.insert("access_token".into(), json!(key));
    map.entry("token_type").or_insert_with(|| json!("Bearer"));
    map.entry("created_at").or_insert_with(|| json!(now()));
    if let Some(scope) = map.get("scope").cloned() {
        if !scope.is_string() {
            map.remove("scope");
        }
    }
    map.remove("refresh_token");
    let expires_in = map.get("expires_in").and_then(|v| v.as_f64());
    match expires_in {
        Some(seconds) if seconds > 0.0 => {
            map.insert("expires_in".into(), json!(seconds as u64));
            if map.get("expires_at").map(|v| v.is_null()).unwrap_or(true) {
                map.insert("expires_at".into(), json!(now() + seconds));
            }
        }
        _ => {
            map.remove("expires_in");
        }
    }
    let mut tokens: TokenFile =
        serde_json::from_value(Value::Object(map)).context("Reading the NanoGPT key response")?;
    let label = ["email", "user_id"]
        .iter()
        .filter_map(|k| tokens.extra.get(*k).and_then(|v| v.as_str()))
        .find(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(label) = label {
        tokens.extra.insert("account".into(), json!(label));
    }
    Ok(tokens)
}

async fn exchange_code(code: &str, verifier: &str) -> Result<TokenFile> {
    let response = crate::adapter::shared_auth_client()
        .post(KEY_URL)
        .json(&json!({
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": verifier,
        }))
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .context("Calling the NanoGPT key endpoint")?;
    let status = response.status();
    if status.as_u16() != 200 {
        // Provider bodies can echo codes or credentials: only the status is reported.
        bail!("NanoGPT key exchange failed (HTTP {})", status.as_u16());
    }
    let data: Value = response
        .json()
        .await
        .map_err(|_| anyhow!("NanoGPT returned an invalid key response"))?;
    normalize_tokens(&data)
}

fn token_file(manifest: &ProviderManifest) -> Result<PathBuf> {
    let mut auth: AuthConfig = manifest.auth.clone().unwrap_or_default();
    if auth.token_file.trim().is_empty() {
        auth.token_file = "authnan_tokens.json".into();
    }
    token_store::token_path(manifest, &auth)
}

/// A saved key that has not expired.
fn usable(tokens: &TokenFile) -> bool {
    !tokens.access_token.trim().is_empty()
        && tokens.expires_at.map(|at| at > now()).unwrap_or(true)
}

/// Whether a usable key is saved.
pub fn authnan_has_login(manifest: &ProviderManifest) -> bool {
    token_file(manifest)
        .ok()
        .and_then(|path| token_store::read_tokens(&path))
        .map(|t| usable(&t))
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------
// Pending approval
// ---------------------------------------------------------------------------

struct Pending {
    verifier: String,
    state: String,
    created: Instant,
    cancel: Arc<AtomicBool>,
    /// The task that waits for the browser's callback.
    listener: tokio::task::AbortHandle,
}

impl Pending {
    /// Close the callback listener; a key exchange already under way is discarded.
    fn end(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        self.listener.abort();
    }
}

fn pending_map() -> &'static Mutex<HashMap<String, Pending>> {
    static MAP: OnceLock<Mutex<HashMap<String, Pending>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn write_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    &LOCK
}

/// Start a NanoGPT approval: the page to open now, and a loopback listener that saves the key
/// when the browser returns. A pasted redirect URL or code finishes it too (`authnan_complete`).
pub async fn authnan_begin_login(manifest: &ProviderManifest) -> Result<AuthUrl> {
    let (verifier, challenge) = generate_pkce();
    let state = random_state();
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .await
        .context("Binding the NanoGPT callback port")?;
    let port = listener.local_addr()?.port();
    let redirect_uri = format!("http://127.0.0.1:{port}/callback");
    let auth_url = build_auth_url(&challenge, &state, &redirect_uri);
    let cancel = Arc::new(AtomicBool::new(false));
    let id = manifest.id.clone();
    let manifest = manifest.clone();
    let code_verifier = verifier.clone();
    let finished = cancel.clone();
    let expected = state.clone();
    let listener = tokio::spawn(async move {
        let result: Result<()> = async {
            let (code, returned) =
                accept_callback(listener, Duration::from_secs(PENDING_SECONDS)).await?;
            if returned != expected {
                bail!("NanoGPT OAuth state mismatch; start sign-in again");
            }
            let tokens = exchange_code(&code, &code_verifier).await?;
            if finished.load(Ordering::SeqCst) {
                bail!("NanoGPT sign-in cancelled");
            }
            let _guard = write_lock().lock().await;
            token_store::write_tokens(&token_file(&manifest)?, &tokens)?;
            Ok(())
        }
        .await;
        if result.is_ok() {
            let mut map = pending_map().lock().unwrap_or_else(|p| p.into_inner());
            if map
                .get(&manifest.id)
                .map(|p| Arc::ptr_eq(&p.cancel, &finished))
                .unwrap_or(false)
            {
                map.remove(&manifest.id);
            }
        }
    })
    .abort_handle();
    {
        let mut map = pending_map().lock().unwrap_or_else(|p| p.into_inner());
        map.retain(|_, p| p.created.elapsed() < Duration::from_secs(3600));
        if let Some(old) = map.insert(
            id,
            Pending {
                verifier,
                state: state.clone(),
                created: Instant::now(),
                cancel,
                listener,
            },
        ) {
            old.end();
        }
    }
    Ok(AuthUrl {
        auth_url,
        manual_url: None,
        state,
        redirect_uri,
    })
}

/// `(code, state)` of a pasted redirect URL, `code#state`, or a bare code.
pub fn parse_completion_input(input: &str) -> Result<(String, String)> {
    let trimmed = input.trim();
    let (mut code, mut state) = (String::new(), String::new());
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let url = url::Url::parse(trimmed).context("Parsing the redirect URL")?;
        for (key, value) in url.query_pairs() {
            match key.as_ref() {
                "code" => code = value.into_owned(),
                "state" => state = value.into_owned(),
                "error" => bail!("NanoGPT sign-in failed or approval was denied"),
                _ => {}
            }
        }
    } else if let Some((c, s)) = trimmed.split_once('#') {
        code = c.trim().to_string();
        state = s.trim().to_string();
    } else {
        code = trimmed.to_string();
    }
    if code.is_empty() {
        bail!("NanoGPT login timed out or no authorization code was received");
    }
    Ok((code, state))
}

/// Finish an approval from a pasted redirect URL or code.
pub async fn authnan_complete(manifest: &ProviderManifest, input: &str) -> Result<TokenFile> {
    let pending = pending_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&manifest.id)
        .ok_or_else(|| anyhow!("No pending sign-in for this provider"))?;
    if pending.created.elapsed() > Duration::from_secs(PENDING_SECONDS) {
        bail!("NanoGPT sign-in expired; start sign-in again");
    }
    pending.end(); // the loopback listener is no longer needed
    let (code, state) = parse_completion_input(input)?;
    if !state.is_empty() && state != pending.state {
        bail!("NanoGPT OAuth state mismatch; start sign-in again");
    }
    let tokens = exchange_code(&code, &pending.verifier).await?;
    let _guard = write_lock().lock().await;
    token_store::write_tokens(&token_file(manifest)?, &tokens)?;
    Ok(tokens)
}

/// Forget the saved key and end a pending approval.
pub fn authnan_logout(manifest: &ProviderManifest) -> Result<bool> {
    if let Some(pending) = pending_map()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&manifest.id)
    {
        pending.end();
    }
    token_store::remove_tokens(&token_file(manifest)?)
}

// ---------------------------------------------------------------------------
// The key
// ---------------------------------------------------------------------------

/// NanoGPT refused the saved key (it is removed then): the reason of the next sign-in.
static KEY_REFUSED: AtomicBool = AtomicBool::new(false);

/// The saved key. Never opens a browser: without one it is [`SignInError::Needed`].
fn saved_key(manifest: &ProviderManifest) -> Result<String> {
    token_store::read_tokens(&token_file(manifest)?)
        .filter(usable)
        .map(|tokens| tokens.access_token)
        .ok_or_else(|| {
            SignInError::Needed("Sign in required for provider 'authnan' (sign in with NanoGPT first)".into()).into()
        })
}

/// The approval a run waits for: its listener closes with the wait (Stop, timeout or success).
struct WaitedApproval<'a> {
    id: &'a str,
    state: String,
}

impl Drop for WaitedApproval<'_> {
    fn drop(&mut self) {
        let mut map = pending_map().lock().unwrap_or_else(|p| p.into_inner());
        if map.get(self.id).is_some_and(|pending| pending.state == self.state) {
            if let Some(pending) = map.remove(self.id) {
                pending.end();
            }
        }
    }
}

/// Open the approval page and wait until its key is saved.
async fn approve_in_browser(manifest: &ProviderManifest) -> Result<()> {
    let start = authnan_begin_login(manifest).await?;
    let _listener = WaitedApproval { id: &manifest.id, state: start.state };
    open_url(&start.auth_url);
    let deadline = Instant::now() + Duration::from_secs(PENDING_SECONDS);
    while Instant::now() < deadline {
        if saved_key(manifest).is_ok() {
            KEY_REFUSED.store(false, Ordering::SeqCst);
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    bail!("NanoGPT login timed out or no authorization code was received")
}

/// NanoGPT refused `rejected`: the saved key is dropped when it is still that one. The key another
/// request got in the meantime, else [`SignInError::Needed`].
async fn key_after_refusal(manifest: &ProviderManifest, rejected: &str) -> Result<String> {
    let _guard = write_lock().lock().await;
    let path = token_file(manifest)?;
    if let Some(tokens) = token_store::read_tokens(&path) {
        if tokens.access_token == rejected {
            token_store::remove_tokens(&path)?;
            KEY_REFUSED.store(true, Ordering::SeqCst);
        }
    }
    saved_key(manifest)
}

fn chat_manifest(manifest: &ProviderManifest) -> ProviderManifest {
    let mut chat = manifest.clone();
    chat.adapter = AdapterKind::OpenaiCompatible;
    chat.models_endpoint = "/models".into();
    chat.requires_api_key = true;
    chat.auth = None;
    if chat.base_url.trim().is_empty() {
        chat.base_url = SUBSCRIPTION_BASE_URL.into();
    }
    chat
}

/// The model name after the `authnan/` (or `authnanN/`) prefix.
pub fn strip_route(model: &str) -> String {
    let trimmed = model.trim();
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("authnan") {
        let digits = rest.chars().take_while(|c| c.is_ascii_digit()).count();
        if digits <= 4 && rest[digits..].starts_with('/') {
            return trimmed["authnan".len() + digits + 1..].to_string();
        }
    }
    trimmed.to_string()
}

pub struct AuthNanAdapter {
    pub manifest: ProviderManifest,
}

impl AuthNanAdapter {
    async fn complete_inner(
        &self,
        mut req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        req.model = strip_route(&req.model);
        if req.model.is_empty() {
            bail!("Enter a model name after authnan/");
        }
        let chat = build_adapter(chat_manifest(&self.manifest));
        let mut key = saved_key(&self.manifest)?;
        let mut recovered = false;
        loop {
            let mut attempt = req.clone();
            attempt.api_key = key.clone();
            match chat.complete_stream(attempt, on_delta.clone()).await {
                Ok(response) => return Ok(response),
                Err(error) => {
                    let text = error.to_string().to_ascii_lowercase();
                    if !text.contains("http 401") || recovered {
                        return Err(error);
                    }
                    if let Some(callback) = on_delta.as_ref() {
                        callback(StreamDelta::Status(
                            "🔄 AuthNan: NanoGPT rejected the key (HTTP 401)".into(),
                        ));
                    }
                    key = key_after_refusal(&self.manifest, &key).await?;
                    recovered = true;
                }
            }
        }
    }
}

#[async_trait]
impl ModelProvider for AuthNanAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_inner(req, None).await
    }

    async fn sign_in(&self, _req: &CompletionRequest, interactive: bool, on_delta: Option<StreamCallback>) -> Result<()> {
        let Err(needed) = saved_key(&self.manifest) else {
            return Ok(());
        };
        if !interactive {
            return Err(needed);
        }
        let path = token_file(&self.manifest)?;
        let text = SignInText {
            label: "NanoGPT",
            account: 0,
            reason: if path.is_file() || KEY_REFUSED.load(Ordering::SeqCst) {
                "your saved NanoGPT key has expired or was refused"
            } else {
                "no NanoGPT account is signed in"
            },
            wait: Duration::from_secs(PENDING_SECONDS),
        };
        let signed_in = || saved_key(&self.manifest).is_ok();
        sign_in_once(&path.to_string_lossy(), text, &on_delta, signed_in, approve_in_browser(&self.manifest)).await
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
        let key = saved_key(&self.manifest)?;
        let chat = chat_manifest(&self.manifest);
        let base = base_url_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&chat.base_url)
            .trim_end_matches('/')
            .to_string();
        let response = crate::adapter::shared_auth_client()
            .get(format!("{base}/models?detailed=true"))
            .header("Authorization", format!("Bearer {key}"))
            .header("Accept", "application/json")
            .timeout(Duration::from_secs(15))
            .send()
            .await
            .context("Calling the NanoGPT model list")?;
        if !response.status().is_success() {
            bail!("HTTP {} polling authnan", response.status().as_u16());
        }
        let data: Value = response.json().await?;
        Ok(parse_model_ids(&data)
            .into_iter()
            .map(|id| ModelEntry {
                id: format!("authnan/{id}"),
                provider: "authnan".into(),
                polled: true,
            })
            .collect())
    }
}

/// Chat model ids of the subscription catalog: active, not archived, no whitespace.
pub fn parse_model_ids(data: &Value) -> Vec<String> {
    let entries = if data.is_array() {
        Some(data)
    } else {
        data.get("data").or_else(|| data.get("models"))
    };
    let mut out: Vec<String> = Vec::new();
    for entry in entries.and_then(|e| e.as_array()).into_iter().flatten() {
        let id = match entry {
            Value::String(s) => Some(s.as_str()),
            Value::Object(map) => {
                if map.get("active") == Some(&Value::Bool(false))
                    || map.get("archived") == Some(&Value::Bool(true))
                {
                    None
                } else {
                    ["id", "model"]
                        .iter()
                        .filter_map(|k| map.get(*k).and_then(|v| v.as_str()))
                        .next()
                }
            }
            _ => None,
        };
        if let Some(id) = id {
            if !id.is_empty() && !id.chars().any(char::is_whitespace) && !out.iter().any(|m| m == id) {
                out.push(id.to_string());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approval_url_carries_the_pkce_challenge_and_scopes() {
        let url = build_auth_url("CHAL", "ST", "http://127.0.0.1:5000/callback");
        let parsed = url::Url::parse(&url).unwrap();
        assert_eq!(parsed.host_str(), Some("nano-gpt.com"));
        assert_eq!(parsed.path(), "/auth");
        let query: HashMap<_, _> = parsed.query_pairs().into_owned().collect();
        assert_eq!(query["callback_url"], "http://127.0.0.1:5000/callback");
        assert_eq!(query["code_challenge"], "CHAL");
        assert_eq!(query["code_challenge_method"], "S256");
        assert_eq!(query["scope"], "api.use models.read");
        assert_eq!(query["state"], "ST");
    }

    #[test]
    fn key_response_becomes_a_saved_login() {
        let tokens = normalize_tokens(&json!({
            "key": "sk-nano-123", "user_id": "u1", "email": "a@b.co",
            "scope": "api.use models.read", "expires_in": 3600, "refresh_token": "ignored",
        }))
        .unwrap();
        assert_eq!(tokens.access_token, "sk-nano-123");
        assert_eq!(tokens.token_type.as_deref(), Some("Bearer"));
        assert!(tokens.refresh_token.is_none());
        assert!(tokens.expires_at.unwrap() > now() + 3500.0);
        assert_eq!(tokens.account_label().as_deref(), Some("a@b.co"));
        assert!(usable(&tokens));

        // no expiry: the key stays valid
        let forever = normalize_tokens(&json!({"access_token": "k", "scope": ["a", "b"]})).unwrap();
        assert!(forever.expires_at.is_none() && forever.scope.is_none());
        assert!(usable(&forever));

        for bad in [json!({"key": " "}), json!({"key": "has space"}), json!({}), json!("x")] {
            assert!(normalize_tokens(&bad).is_err(), "{bad}");
        }
        let expired = TokenFile {
            access_token: "k".into(),
            expires_at: Some(now() - 1.0),
            ..Default::default()
        };
        assert!(!usable(&expired));
    }

    #[test]
    fn pasted_input_may_be_a_url_a_pair_or_a_code() {
        assert_eq!(
            parse_completion_input("http://127.0.0.1:5000/callback?code=abc&state=xyz").unwrap(),
            ("abc".into(), "xyz".into())
        );
        assert_eq!(parse_completion_input("abc#xyz").unwrap(), ("abc".into(), "xyz".into()));
        assert_eq!(parse_completion_input("  abc ").unwrap(), ("abc".into(), String::new()));
        assert!(parse_completion_input("").is_err());
        assert!(parse_completion_input("http://127.0.0.1/callback?error=access_denied").is_err());
        assert!(parse_completion_input("http://127.0.0.1/callback?state=only").is_err());
    }

    #[test]
    fn route_prefix_is_removed_with_or_without_a_slot() {
        assert_eq!(strip_route("authnan/openai/gpt-4o"), "openai/gpt-4o");
        assert_eq!(strip_route("AuthNan2/claude-3"), "claude-3");
        assert_eq!(strip_route("authnan0/x"), "x");
        assert_eq!(strip_route("gpt-4o"), "gpt-4o");
        assert_eq!(strip_route("authnanx/y"), "authnanx/y");
    }

    #[test]
    fn catalog_skips_inactive_archived_and_odd_ids() {
        let data = json!({"data": [
            {"id": "a/model-1"}, {"id": "b", "active": false}, {"id": "c", "archived": true},
            {"id": "has space"}, "plain", {"model": "d"}, {"id": "a/model-1"}, 5,
        ]});
        assert_eq!(parse_model_ids(&data), vec!["a/model-1", "plain", "d"]);
        assert!(parse_model_ids(&json!({})).is_empty());
    }

    #[test]
    fn chat_runs_through_the_openai_compatible_adapter() {
        let manifest = ProviderManifest {
            id: "authnan".into(),
            adapter: AdapterKind::AuthNan,
            base_url: SUBSCRIPTION_BASE_URL.into(),
            requires_api_key: false,
            auth: Some(AuthConfig::default()),
            ..Default::default()
        };
        let chat = chat_manifest(&manifest);
        assert_eq!(chat.adapter, AdapterKind::OpenaiCompatible);
        assert!(chat.requires_api_key && chat.auth.is_none());
        assert_eq!(chat.base_url, SUBSCRIPTION_BASE_URL);
    }

    #[tokio::test]
    async fn stop_ends_the_approval_wait_and_frees_its_port() {
        use crate::auth::sign_in::{log_lines, recorded_urls};
        let urls = recorded_urls();
        let dir = tempfile::tempdir().unwrap();
        let manifest = ProviderManifest {
            id: "authnan-stop-test".into(),
            adapter: AdapterKind::AuthNan,
            auth: Some(AuthConfig::default()),
            auth_dir: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let adapter = AuthNanAdapter { manifest };
        let req = CompletionRequest { model: "authnan/x".into(), ..Default::default() };
        // The request itself never opens a browser.
        assert!(adapter.complete(req.clone()).await.unwrap_err().to_string().contains("Sign in required"));

        let (callback, lines) = log_lines();
        let wait = adapter.sign_in(&req, true, callback);
        assert!(tokio::time::timeout(Duration::from_millis(500), wait).await.is_err());
        let page = urls.lock().unwrap().iter().find(|url| url.starts_with(AUTH_URL)).cloned().unwrap();
        let query: HashMap<_, _> = url::Url::parse(&page).unwrap().query_pairs().into_owned().collect();
        let port = url::Url::parse(&query["callback_url"]).unwrap().port().unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(TcpListener::bind(("127.0.0.1", port)).await.is_ok(), "the callback port is still held");
        let lines = lines.lock().unwrap();
        assert!(lines[0].starts_with("🔐 NanoGPT: sign-in needed: no NanoGPT account is signed in."), "{lines:?}");
        assert_eq!(lines[1..], ["⏹️ NanoGPT: sign-in cancelled."]);
    }
}
