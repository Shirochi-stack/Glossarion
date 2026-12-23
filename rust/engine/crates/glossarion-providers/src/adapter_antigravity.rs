//! `antigravity/`: the Antigravity proxy (Shirochi-stack/antigravity-proxy), an OpenAI-compatible
//! server Glossarion downloads, launches with Bun and talks to on localhost.
//!
//! Ported from `antigravity_proxy.py`: the proxy address and data folder, model-name
//! normalisation (the `antigravity-` namespace), numbered account routing (`antigravity/` is the
//! first linked account, `antigravityN/` account N+1, `antigravity0/` rotates), output-token
//! clamps, the Google sign-in through the proxy's `/oauth/start`, the stored-account summary and
//! sign-out. Chat itself is the OpenAI adapter pointed at the proxy.
//!
//! The downloaded proxy gets the same source patches as in Glossarion
//! ([`crate::antigravity_patches`]: finish-reason mapping, prompt blocks, account reset, forced
//! accounts, the selected-account header, automatic rotation, verbose access-denied errors, no
//! proxy-side timeout, expired sign-ins), and a cached runtime from an older patch set is patched
//! in place. Not applied: the encrypted account file (see that module).

use crate::adapter::{
    build_adapter, shared_auth_client, CompletionRequest, CompletionResponse, ModelEntry,
    ModelProvider, StreamCallback,
};
use crate::auth::oauth::open_url;
use crate::managed_runtime::{
    download_zip, ensure_bun, extract_zip, find_archive_root, install_runtime_dir,
    kill_port, log_to, openai_proxy_manifest, plain_proxy_request, provider_dir, proxy_model_ids,
    safe_segment, spawn_managed, split_slot, stop_managed, wait_until_healthy, LogFn,
};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

const DEFAULT_PROXY_URL: &str = "http://localhost:3000";
const PROXY_REPO: &str = "Shirochi-stack/antigravity-proxy";
/// The proxy revision Glossarion ships with (`PROXY_DEFAULT_REVISION` in `antigravity_proxy.py`).
const PROXY_DEFAULT_REVISION: &str = "abc82ce6b756ee1c4d794b9f1599eda9b55730d8";
const CLIENT_VERSION_FALLBACK: &str = "2.23.1";
const CLAUDE_MAX_OUTPUT_TOKENS: u32 = 64_000;
const GEMINI_MAX_OUTPUT_TOKENS: u32 = 64_000;
const CHILD_KEY: &str = "antigravity-proxy";
const API_KEY: &str = "sk-antigravity";

pub fn proxy_url() -> String {
    std::env::var("ANTIGRAVITY_PROXY_URL")
        .ok()
        .map(|v| v.trim().trim_end_matches('/').to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_PROXY_URL.to_string())
}

pub fn proxy_port() -> u16 {
    url::Url::parse(&proxy_url())
        .ok()
        .and_then(|u| u.port())
        .unwrap_or(3000)
}

fn data_dir(manifest: &ProviderManifest) -> PathBuf {
    provider_dir(&manifest.auth_dir, "antigravity-proxy")
}

fn accounts_file(manifest: &ProviderManifest) -> PathBuf {
    for var in ["ANTIGRAVITY_ACCOUNTS_FILE", "ACCOUNTS_FILE"] {
        if let Ok(value) = std::env::var(var) {
            if !value.trim().is_empty() {
                return PathBuf::from(value.trim());
            }
        }
    }
    data_dir(manifest).join("antigravity-accounts.json")
}

/// The proxy's model id for a Glossarion model: always inside its `antigravity-` namespace.
pub fn normalize_model_name(model: &str) -> String {
    let clean = model.trim();
    let lower = clean.to_ascii_lowercase();
    if lower.starts_with("antigravity-") {
        return clean.to_string();
    }
    if lower.starts_with("claude-")
        || lower.starts_with("gpt-")
        || lower.starts_with("gemini-")
        || lower.contains("image")
        || lower.starts_with("anthropic/")
    {
        return format!("antigravity-{clean}");
    }
    clean.to_string()
}

pub fn clamp_output_tokens(model: &str, requested: u32) -> u32 {
    let lower = normalize_model_name(model).to_ascii_lowercase();
    if lower.contains("claude") {
        return requested.min(CLAUDE_MAX_OUTPUT_TOKENS);
    }
    if lower.contains("gemini") {
        return requested.min(GEMINI_MAX_OUTPUT_TOKENS);
    }
    requested
}

/// Saved-account routing for a route slot: plain `antigravity/` forces the first linked account,
/// `antigravityN/` the account after N, `antigravity0/` lets the proxy rotate (`Some(0)`).
pub fn account_id_for_slot(slot: Option<u32>) -> u32 {
    match slot {
        None => 1,
        Some(0) => 0,
        Some(n) => n + 1,
    }
}

// ---------------------------------------------------------------------------
// Accounts
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct AccountSummary {
    pub email: String,
    pub auth_expired: bool,
}

fn parse_accounts(data: &Value) -> Vec<AccountSummary> {
    let list: Vec<Value> = match data {
        Value::Array(items) => items.clone(),
        Value::Object(map) => map
            .get("accounts")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default(),
        _ => Vec::new(),
    };
    list.iter()
        .filter(|a| a.is_object())
        .map(|a| AccountSummary {
            email: a
                .get("email")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string(),
            auth_expired: a
                .get("authExpired")
                .or_else(|| a.get("auth_expired"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        })
        .collect()
}

/// Linked accounts read from the proxy's accounts file (no network; empty if unreadable).
pub fn stored_accounts(manifest: &ProviderManifest) -> Vec<AccountSummary> {
    let Ok(raw) = std::fs::read_to_string(accounts_file(manifest)) else {
        return Vec::new();
    };
    let Ok(data) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };
    let mut accounts = parse_accounts(&data);
    // Only accounts with a refresh token count as linked.
    if let Some(list) = data
        .as_array()
        .cloned()
        .or_else(|| data.get("accounts").and_then(|v| v.as_array()).cloned())
    {
        let linked: Vec<bool> = list
            .iter()
            .filter(|a| a.is_object())
            .map(|a| {
                a.get("refreshToken")
                    .and_then(|v| v.as_str())
                    .map(|t| !t.is_empty())
                    .unwrap_or(false)
            })
            .collect();
        let mut index = 0;
        accounts.retain(|_| {
            let keep = linked.get(index).copied().unwrap_or(false);
            index += 1;
            keep
        });
    }
    accounts
}

/// The sign-in state the Settings screen shows: `(signed in, "email (+N more)")`.
pub fn status(manifest: &ProviderManifest) -> (bool, Option<String>) {
    let accounts = stored_accounts(manifest);
    if accounts.is_empty() {
        return (false, None);
    }
    let first = accounts[0].email.clone();
    let label = if accounts.len() > 1 {
        format!("{first} (+{} more)", accounts.len() - 1)
    } else {
        first
    };
    (true, Some(label))
}

// ---------------------------------------------------------------------------
// Runtime
// ---------------------------------------------------------------------------

use crate::antigravity_patches::{
    apply_behaviour_patches, cached_runtime_needs_patch, patch_cached_runtime, patch_client_version,
    patch_package_json, runtime_has_fork_features, runtime_metadata, write_metadata,
    PROXY_DEFAULT_VERSION,
};

/// The release version of a revision: the pinned one's is known, another's is its package.json.
fn release_version(revision: &str, root: &Path) -> String {
    if revision == PROXY_DEFAULT_REVISION {
        return PROXY_DEFAULT_VERSION.to_string();
    }
    std::fs::read_to_string(root.join("package.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.get("version").and_then(Value::as_str).map(str::to_string))
        .filter(|v| crate::antigravity_patches::parse_semver(v) != (0, 0, 0))
        .unwrap_or_else(|| PROXY_DEFAULT_VERSION.to_string())
}

fn client_version() -> String {
    std::env::var("ANTIGRAVITY_CLIENT_VERSION")
        .ok()
        .map(|v| v.trim().trim_start_matches('v').to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| CLIENT_VERSION_FALLBACK.to_string())
}

fn runtime_ready(dir: &Path) -> bool {
    dir.join("src").join("server.ts").is_file() && dir.join(".glossarion-runtime.json").is_file()
}

fn latest_existing_runtime(root: &Path) -> Option<PathBuf> {
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in std::fs::read_dir(root).ok()?.flatten() {
        let path = entry.path();
        if !runtime_ready(&path) {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        if best.as_ref().map(|(t, _)| modified > *t).unwrap_or(true) {
            best = Some((modified, path));
        }
    }
    best.map(|(_, p)| p)
}

async fn download_runtime(revision: &str, runtime_dir: &Path, log: &LogFn) -> Result<()> {
    log(&format!("Antigravity: downloading antigravity-proxy {}...", &revision[..12]));
    let url = format!("https://codeload.github.com/{PROXY_REPO}/zip/{revision}");
    let bytes = download_zip(&url, Duration::from_secs(90)).await?;
    let parent = runtime_dir
        .parent()
        .ok_or_else(|| anyhow!("Runtime folder has no parent"))?
        .to_path_buf();
    std::fs::create_dir_all(&parent)?;
    let staging = parent.join(format!(".download-{}", std::process::id()));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    extract_zip(&bytes, &staging)?;
    let result = (|| -> Result<()> {
        let root = find_archive_root(&staging, "src/server.ts")
            .ok_or_else(|| anyhow!("The downloaded proxy archive has no src/server.ts"))?;
        // `_download_proxy_runtime`: package.json, the client version, then every source patch.
        let version = release_version(revision, &root);
        patch_package_json(&root, &version)?;
        if !patch_client_version(&root, &client_version())? {
            bail!("Downloaded proxy archive did not contain ANTIGRAVITY_VERSION");
        }
        if !runtime_has_fork_features(&root) {
            bail!("Downloaded proxy archive lacks the fork's native model routing");
        }
        if !apply_behaviour_patches(&root)? {
            log("Antigravity: could not patch the proxy to report expired Google sign-ins; reading its errors instead.");
        }
        write_metadata(
            &root,
            &runtime_metadata(
                &format!("main-{}", &revision[..12]),
                &version,
                &client_version(),
                &url,
            ),
        )?;
        install_runtime_dir(&root, runtime_dir)
    })();
    let _ = std::fs::remove_dir_all(&staging);
    result
}

async fn ensure_runtime(manifest: &ProviderManifest, log: &LogFn) -> Result<PathBuf> {
    let root = data_dir(manifest).join("runtime");
    let revision = std::env::var("ANTIGRAVITY_PROXY_REVISION")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| v.len() == 40 && v.bytes().all(|b| b.is_ascii_hexdigit()))
        .unwrap_or_else(|| PROXY_DEFAULT_REVISION.to_string());
    let dir = root.join(safe_segment(&format!("main-{}", &revision[..12])));
    if runtime_ready(&dir) {
        // A runtime patched by an older build gets this build's patches (`_patch_cached_runtime`).
        if cached_runtime_needs_patch(&dir, &client_version()) {
            repatch(&dir, log);
        }
        return Ok(dir);
    }
    match download_runtime(&revision, &dir, log).await {
        Ok(()) => Ok(dir),
        Err(err) => match latest_existing_runtime(&root) {
            Some(cached) => {
                if cached_runtime_needs_patch(&cached, &client_version()) {
                    repatch(&cached, log);
                }
                log(&format!("Antigravity: update failed, using the cached proxy ({err})"));
                Ok(cached)
            }
            None => Err(err.context("Could not install the Antigravity proxy")),
        },
    }
}

fn repatch(dir: &Path, log: &LogFn) {
    match patch_cached_runtime(dir, PROXY_DEFAULT_VERSION, &client_version()) {
        Ok(true) => log("Antigravity: patched cached proxy runtime in place."),
        Ok(false) => tracing::debug!("Antigravity: cached proxy runtime left unpatched"),
        Err(error) => tracing::debug!("Could not patch cached Antigravity proxy runtime: {error}"),
    }
}

fn base_headers() -> Vec<(String, String)> {
    vec![("Authorization".to_string(), format!("Bearer {API_KEY}"))]
}

/// `/api/status` of the running proxy (None when nothing answers).
async fn proxy_status() -> Option<Value> {
    let resp = shared_auth_client()
        .get(format!("{}/api/status", proxy_url()))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    Some(resp.json::<Value>().await.unwrap_or(Value::Null))
}

/// Make sure the proxy answers on its port, downloading and launching it when it does not.
pub async fn ensure_proxy_running(manifest: &ProviderManifest, log: &LogFn) -> Result<()> {
    if proxy_status().await.is_some() {
        return Ok(());
    }
    let runtime = ensure_runtime(manifest, log).await?;
    let bun = ensure_bun("ANTIGRAVITY_BUN_CMD", log).await?;
    let data = data_dir(manifest);
    std::fs::create_dir_all(&data)?;
    let program = PathBuf::from(&bun[0]);
    let mut args: Vec<String> = bun[1..].to_vec();
    args.push("run".to_string());
    args.push(
        runtime
            .join("src")
            .join("server.ts")
            .to_string_lossy()
            .to_string(),
    );
    let envs = vec![
        ("BASE_URL".to_string(), proxy_url()),
        (
            "ACCOUNTS_FILE".to_string(),
            accounts_file(manifest).to_string_lossy().to_string(),
        ),
    ];
    log("Antigravity: starting the local proxy...");
    spawn_managed(CHILD_KEY, &program, &args, &data, &envs)?;
    wait_until_healthy(
        &format!("{}/api/status", proxy_url()),
        &[],
        Duration::from_secs(60),
        Some(CHILD_KEY),
    )
    .await
    .context("The Antigravity proxy did not start; check that Bun or Node.js with npx is installed")?;
    log("Antigravity: the proxy is running.");
    Ok(())
}

pub async fn restart_proxy(manifest: &ProviderManifest, log: &LogFn) -> Result<()> {
    stop_managed(CHILD_KEY);
    kill_port(proxy_port());
    tokio::time::sleep(Duration::from_secs(2)).await;
    ensure_proxy_running(manifest, log).await
}

/// Open the proxy's Google sign-in page (starting the proxy first). The sign-in finishes in the
/// browser; press Refresh in Settings afterwards to see the linked account.
pub async fn login(manifest: &ProviderManifest) -> Result<String> {
    ensure_proxy_running(manifest, &quiet()).await?;
    let url = format!("{}/oauth/start", proxy_url());
    open_url(&url);
    Ok(url)
}

fn quiet() -> LogFn {
    crate::managed_runtime::quiet_log()
}

/// Remove every linked Google account from the proxy. Returns how many were removed.
pub async fn logout(manifest: &ProviderManifest) -> Result<usize> {
    let accounts = stored_accounts(manifest);
    let mut emails: Vec<String> = accounts.into_iter().map(|a| a.email).collect();
    emails.dedup();
    emails.retain(|e| !e.is_empty() && e != "unknown");
    if emails.is_empty() {
        return Ok(0);
    }
    ensure_proxy_running(manifest, &quiet()).await?;
    let client = shared_auth_client();
    for email in &emails {
        let encoded: String = url::form_urlencoded::byte_serialize(email.as_bytes()).collect();
        let resp = client
            .delete(format!("{}/api/accounts/{encoded}", proxy_url()))
            .timeout(Duration::from_secs(15))
            .send()
            .await?;
        if resp.status().as_u16() >= 400 {
            let body = resp.text().await.unwrap_or_default();
            let short: String = body.chars().take(300).collect();
            bail!("Antigravity logout failed: {short}");
        }
    }
    Ok(emails.len())
}

// ---------------------------------------------------------------------------
// Adapter
// ---------------------------------------------------------------------------

pub struct AntigravityAdapter {
    pub manifest: ProviderManifest,
}

fn routing_headers(
    manifest: &ProviderManifest,
    account_id: u32,
) -> Result<BTreeMap<String, String>> {
    let mut headers: BTreeMap<String, String> = BTreeMap::new();
    if account_id > 0 {
        let accounts = stored_accounts(manifest);
        let email = accounts
            .get((account_id - 1) as usize)
            .map(|a| a.email.clone())
            .filter(|e| !e.is_empty() && e != "unknown")
            .ok_or_else(|| {
                anyhow!(
                    "Antigravity account slot #{account_id} is not linked. Open {}/oauth/start and add that Google account.",
                    proxy_url()
                )
            })?;
        headers.insert("X-Antigravity-Account".to_string(), email);
        headers.insert(
            "X-Client-Id".to_string(),
            format!("glossarion-antigravity{account_id}"),
        );
    } else {
        headers.insert("X-Antigravity-Rotation".to_string(), "round-robin".to_string());
    }
    Ok(headers)
}

#[async_trait]
impl ModelProvider for AntigravityAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    /// The proxy start (download, Bun, launch, health wait) sends nothing: a graceful stop ends it.
    async fn prepare(&self, _req: &CompletionRequest, on_delta: Option<StreamCallback>) -> Result<()> {
        ensure_proxy_running(&self.manifest, &log_to(&on_delta)).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let log = log_to(&on_delta);
        ensure_proxy_running(&self.manifest, &log).await?;
        let (slot, bare_model) = split_slot(&req.model);
        let proxy_model = normalize_model_name(&bare_model);
        let headers = routing_headers(&self.manifest, account_id_for_slot(slot))?;
        let mut request = plain_proxy_request(&req, API_KEY);
        request.model = proxy_model.clone();
        request.max_tokens = req
            .max_tokens
            .map(|n| clamp_output_tokens(&proxy_model, n));
        let inner = openai_proxy_manifest(
            &self.manifest,
            &format!("{}/v1", proxy_url()),
            headers,
        );
        let mut response = build_adapter(inner).complete_stream(request, on_delta).await?;
        response.model = req.model.clone();
        Ok(response)
    }

    async fn list_models(
        &self,
        _api_key: &str,
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        ensure_proxy_running(&self.manifest, &quiet()).await?;
        let ids = proxy_model_ids(&format!("{}/v1", proxy_url()), &base_headers()).await?;
        let mut seen: Vec<String> = Vec::new();
        for id in ids {
            let name = id
                .strip_prefix("antigravity-")
                .unwrap_or(id.as_str())
                .to_string();
            if !name.is_empty() && !seen.contains(&name) {
                seen.push(name);
            }
        }
        Ok(seen
            .into_iter()
            .map(|name| ModelEntry {
                id: format!("antigravity/{name}"),
                provider: self.manifest.id.clone(),
                polled: true,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn model_names_enter_the_proxy_namespace() {
        assert_eq!(
            normalize_model_name("gemini-3.1-pro-high"),
            "antigravity-gemini-3.1-pro-high"
        );
        assert_eq!(
            normalize_model_name("claude-sonnet-5-5-low"),
            "antigravity-claude-sonnet-5-5-low"
        );
        assert_eq!(
            normalize_model_name("antigravity-gemini-3-flash"),
            "antigravity-gemini-3-flash"
        );
        assert_eq!(normalize_model_name("gpt-oss-120b-medium"), "antigravity-gpt-oss-120b-medium");
        assert_eq!(normalize_model_name("something-else"), "something-else");
    }

    #[test]
    fn output_tokens_are_clamped_per_family() {
        assert_eq!(clamp_output_tokens("claude-opus-5-5-high", 128_000), 64_000);
        assert_eq!(clamp_output_tokens("gemini-3-flash", 200_000), 64_000);
        assert_eq!(clamp_output_tokens("gemini-3-flash", 8_192), 8_192);
        assert_eq!(clamp_output_tokens("gpt-oss-120b-medium", 100_000), 100_000);
    }

    #[test]
    fn route_slots_pick_accounts() {
        assert_eq!(account_id_for_slot(None), 1);
        assert_eq!(account_id_for_slot(Some(0)), 0);
        assert_eq!(account_id_for_slot(Some(1)), 2);
        assert_eq!(account_id_for_slot(Some(2)), 3);
    }

    #[test]
    fn account_files_list_or_object_both_parse() {
        let object = json!({"accounts": [{"email": "a@x.com", "refreshToken": "r"}]});
        assert_eq!(parse_accounts(&object)[0].email, "a@x.com");
        let list = json!([{"email": "b@x.com", "authExpired": true}]);
        let parsed = parse_accounts(&list);
        assert_eq!(parsed[0].email, "b@x.com");
        assert!(parsed[0].auth_expired);
    }

    #[test]
    fn client_version_is_never_downgraded() {
        let dir = tempfile::tempdir().unwrap();
        let utils = dir.path().join("src").join("utils");
        std::fs::create_dir_all(&utils).unwrap();
        let file = utils.join("headers.ts");
        std::fs::write(&file, "const ANTIGRAVITY_VERSION = \"2.30.0\";\n").unwrap();
        assert!(patch_client_version(dir.path(), "2.23.1").unwrap());
        assert!(std::fs::read_to_string(&file).unwrap().contains("2.30.0"));
        std::fs::write(&file, "const ANTIGRAVITY_VERSION = \"2.1.0\";\n").unwrap();
        assert!(patch_client_version(dir.path(), "2.23.1").unwrap());
        assert!(std::fs::read_to_string(&file).unwrap().contains("\"2.23.1\""));
    }
}
