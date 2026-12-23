//! `authgem-vertex/`: Gemini on Vertex AI, signed in with Google OAuth (the Gemini CLI client).
//!
//! Ported from `authgem_auth.py` (`send_chat_completion_vertex`, `fetch_vertex_models`,
//! `detect_gcp_project`, `list_gcp_projects`, `_handle_403_verification`). The sign-in itself is
//! the generic OAuth flow (`auth::oauth`) with the Google client in the built-in manifest; this
//! module resolves the billing project, builds the Vertex publisher URL and hands the request to
//! the native Gemini adapter, which already speaks `:streamGenerateContent`.

use crate::adapter::{
    build_adapter, shared_auth_client, CompletionRequest, CompletionResponse, ModelEntry,
    ModelProvider, StreamCallback,
};
use crate::auth::oauth::{ensure_access_token, open_url, renew_refused_token, sign_in};
use crate::manifest::{AdapterKind, ProviderManifest};
use crate::provider_settings;
use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use regex::Regex;
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// Vertex and the Code Assist proxy hard-limit output at this many tokens.
pub const MAX_OUTPUT_TOKENS: u32 = 65_536;

static VERIFICATION_PENDING: AtomicBool = AtomicBool::new(false);

fn project_cache() -> &'static Mutex<Option<String>> {
    static CACHE: OnceLock<Mutex<Option<String>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

/// Forget an auto-detected project (a project picked in Settings stays).
pub fn reset_cached_project() {
    if let Ok(mut guard) = project_cache().lock() {
        *guard = None;
    }
}

/// Global and multi-region endpoints use dedicated hostnames; normal regions keep the usual
/// `{region}-aiplatform.googleapis.com` shape.
pub fn vertex_hostname(location: &str) -> String {
    let location = location.trim().to_ascii_lowercase();
    let location: &str = if location.is_empty() {
        "global"
    } else {
        location.as_str()
    };
    match location {
        "global" => "aiplatform.googleapis.com".to_string(),
        "us" | "eu" => format!("aiplatform.{location}.rep.googleapis.com"),
        other => format!("{other}-aiplatform.googleapis.com"),
    }
}

/// The Vertex location for a model: `GOOGLE_CLOUD_LOCATION`, else the Vertex AI Location
/// setting, else `global`. Preview models need `global` unless the location was chosen
/// explicitly.
pub fn vertex_location_for(model: &str) -> String {
    let env_location = std::env::var("GOOGLE_CLOUD_LOCATION")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty());
    let setting = provider_settings::get("vertex_ai_location").map(|v| v.to_ascii_lowercase());
    let explicit = env_location
        .clone()
        .or_else(|| setting.clone().filter(|v| v != "global"));
    if model.to_ascii_lowercase().contains("preview") && explicit.is_none() {
        return "global".to_string();
    }
    env_location
        .or(setting)
        .unwrap_or_else(|| "global".to_string())
}

fn publisher_base(project: &str, location: &str) -> String {
    format!(
        "https://{}/v1beta1/projects/{project}/locations/{location}/publishers/google",
        vertex_hostname(location)
    )
}

/// Gemini publisher models Vertex lists, minus embedding and Live (bidi-only) models.
pub fn keep_vertex_model(name: &str) -> Option<String> {
    let model = name.rsplit('/').next().unwrap_or("").trim().to_string();
    let key = model.to_ascii_lowercase();
    if !key.starts_with("gemini-")
        || key.contains("embedding")
        || key.contains("-live")
        || key.starts_with("gemini-live")
    {
        return None;
    }
    Some(model)
}

fn verification_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"https://(?:accounts\.google\.com|myaccount\.google\.com|g\.co)/[^\s"'}\]]+"#)
            .expect("verification url regex")
    })
}

/// Billing state of a GCP project: `Some(true)` billed, `Some(false)` not billed, `None` unknown.
async fn project_billing(token: &str, project: &str) -> Option<bool> {
    let client = shared_auth_client();
    let billing = client
        .get(format!(
            "https://cloudbilling.googleapis.com/v1/projects/{project}/billingInfo"
        ))
        .bearer_auth(token)
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .ok()?;
    if billing.status().is_success() {
        let info: Value = billing.json().await.ok()?;
        return Some(
            info.get("billingEnabled")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        );
    }
    // The billing API refused (403): probing Vertex succeeds only on a billed project.
    let probe = client
        .get(format!(
            "https://us-central1-aiplatform.googleapis.com/v1/projects/{project}/locations/us-central1"
        ))
        .bearer_auth(token)
        .timeout(Duration::from_secs(8))
        .send()
        .await
        .ok()?;
    Some(probe.status().is_success())
}

async fn active_projects(token: &str) -> Result<Vec<String>> {
    let resp = shared_auth_client()
        .get("https://cloudresourcemanager.googleapis.com/v1/projects")
        .bearer_auth(token)
        .query(&[("filter", "lifecycleState:ACTIVE"), ("pageSize", "50")])
        .timeout(Duration::from_secs(15))
        .send()
        .await?;
    if !resp.status().is_success() {
        bail!("Listing GCP projects failed with HTTP {}", resp.status());
    }
    let data: Value = resp.json().await?;
    Ok(data
        .get("projects")
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|p| p.get("projectId").and_then(|v| v.as_str()))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default())
}

/// The user's active GCP projects split by billing: `(billed, unbilled, unknown)` (the
/// project picker of the PySide6 app).
pub async fn list_gcp_projects(token: &str) -> Result<(Vec<String>, Vec<String>, Vec<String>)> {
    let projects = active_projects(token).await?;
    let checks = projects.into_iter().map(|pid| {
        let token = token.to_string();
        async move {
            let state = project_billing(&token, &pid).await;
            (pid, state)
        }
    });
    let results = futures::future::join_all(checks).await;
    let (mut billed, mut unbilled, mut unknown) = (Vec::new(), Vec::new(), Vec::new());
    for (pid, state) in results {
        match state {
            Some(true) => billed.push(pid),
            Some(false) => unbilled.push(pid),
            None => unknown.push(pid),
        }
    }
    Ok((billed, unbilled, unknown))
}

/// The GCP project Vertex bills: the AuthGem Project setting, else the environment, else the
/// first project with billing enabled (cached for the session).
async fn resolve_project(token: &str) -> Result<String> {
    if let Some(project) = provider_settings::get("authgem_project") {
        return Ok(project);
    }
    for var in ["GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT", "GCP_PROJECT"] {
        if let Ok(value) = std::env::var(var) {
            if !value.trim().is_empty() {
                return Ok(value.trim().to_string());
            }
        }
    }
    if let Some(cached) = project_cache().lock().ok().and_then(|g| g.clone()) {
        return Ok(cached);
    }
    let projects = active_projects(token).await.unwrap_or_default();
    for pid in &projects {
        if project_billing(token, pid).await == Some(true) {
            if let Ok(mut guard) = project_cache().lock() {
                *guard = Some(pid.clone());
            }
            return Ok(pid.clone());
        }
    }
    bail!(
        "AuthGem-Vertex: Could not detect a GCP project with billing enabled. Set the AuthGem \
         Project setting (Settings, Network, Keys and Endpoints) or the GOOGLE_CLOUD_PROJECT \
         environment variable. Find your project ID at https://console.cloud.google.com"
    )
}

/// A 403 can carry an account-verification link; open it once and stop retrying until done.
fn handle_forbidden(error_text: &str) -> Option<anyhow::Error> {
    if provider_settings::get("authgem_project").is_none() {
        reset_cached_project();
    }
    if VERIFICATION_PENDING.load(Ordering::SeqCst) {
        return Some(anyhow!(
            "AuthGem: Account verification required. Complete it in your browser, then retry."
        ));
    }
    let url = verification_url_re()
        .find(error_text)
        .map(|m| m.as_str().to_string())?;
    VERIFICATION_PENDING.store(true, Ordering::SeqCst);
    open_url(&url);
    Some(anyhow!(
        "AuthGem: Account verification required. Opened {url} in your browser; complete it, then retry."
    ))
}

pub struct AuthGemVertexAdapter {
    pub manifest: ProviderManifest,
}

impl AuthGemVertexAdapter {
    async fn run(
        &self,
        req: &CompletionRequest,
        on_delta: Option<StreamCallback>,
        token: &str,
    ) -> Result<CompletionResponse> {
        let project = resolve_project(token).await?;
        let location = vertex_location_for(&req.model);

        let mut inner = self.manifest.clone();
        inner.adapter = AdapterKind::Gemini;
        inner.base_url = publisher_base(&project, &location);
        inner
            .extra_headers
            .insert("Authorization".to_string(), format!("Bearer {token}"));

        let mut request = req.clone();
        request.api_key = String::new();
        request.base_url_override = None;
        request.max_tokens = request.max_tokens.map(|n| n.min(MAX_OUTPUT_TOKENS));
        // AuthGem always sends the safety thresholds, whatever `disable_gemini_safety` says
        // (`src/authgem_auth.py`).
        request
            .provider_settings
            .insert("disable_gemini_safety".to_string(), "1".to_string());
        build_adapter(inner).complete_stream(request, on_delta).await
    }
}

#[async_trait]
impl ModelProvider for AuthGemVertexAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn sign_in(&self, _req: &CompletionRequest, interactive: bool, on_delta: Option<StreamCallback>) -> Result<()> {
        sign_in(&self.manifest, interactive, &on_delta).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let token = ensure_access_token(&self.manifest, false).await?;
        match self.run(&req, on_delta.clone(), &token).await {
            Ok(resp) => {
                VERIFICATION_PENDING.store(false, Ordering::SeqCst);
                Ok(resp)
            }
            Err(err) => {
                let text = err.to_string();
                if text.contains("HTTP 401") {
                    // The access token was revoked or expired early: refresh once and retry.
                    let renewed = renew_refused_token(&self.manifest, &token).await?;
                    return self.run(&req, on_delta, &renewed).await;
                }
                if text.contains("HTTP 403") {
                    if let Some(verification) = handle_forbidden(&text) {
                        return Err(verification);
                    }
                }
                Err(err)
            }
        }
    }

    async fn list_models(
        &self,
        _api_key: &str,
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        let token = ensure_access_token(&self.manifest, false).await?;
        let location = vertex_location_for("");
        let url = format!(
            "https://{}/v1beta1/publishers/google/models",
            vertex_hostname(&location)
        );
        let client = shared_auth_client();
        let mut models: Vec<String> = Vec::new();
        let mut page_token = String::new();
        for _ in 0..20 {
            let mut query: Vec<(&str, String)> = vec![("pageSize", "200".to_string())];
            if !page_token.is_empty() {
                query.push(("pageToken", page_token.clone()));
            }
            let resp = client
                .get(&url)
                .bearer_auth(&token)
                .query(&query)
                .timeout(Duration::from_secs(15))
                .send()
                .await?;
            let status = resp.status();
            if !status.is_success() {
                let body = resp.text().await.unwrap_or_default();
                let short: String = body.chars().take(240).collect();
                bail!("Vertex model list HTTP {status}: {short}");
            }
            let data: Value = resp.json().await?;
            if let Some(items) = data.get("publisherModels").and_then(|v| v.as_array()) {
                for item in items {
                    let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(model) = keep_vertex_model(name) {
                        if !models.iter().any(|m| m.eq_ignore_ascii_case(&model)) {
                            models.push(model);
                        }
                    }
                }
            }
            page_token = data
                .get("nextPageToken")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if page_token.is_empty() {
                break;
            }
        }
        Ok(models
            .into_iter()
            .map(|id| ModelEntry {
                id: format!("authgem-vertex/{id}"),
                provider: self.manifest.id.clone(),
                polled: true,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hostnames_follow_the_location() {
        assert_eq!(vertex_hostname("global"), "aiplatform.googleapis.com");
        assert_eq!(vertex_hostname(""), "aiplatform.googleapis.com");
        assert_eq!(vertex_hostname("US"), "aiplatform.us.rep.googleapis.com");
        assert_eq!(vertex_hostname("eu"), "aiplatform.eu.rep.googleapis.com");
        assert_eq!(
            vertex_hostname("us-central1"),
            "us-central1-aiplatform.googleapis.com"
        );
    }

    #[test]
    fn publisher_url_matches_the_python_route() {
        assert_eq!(
            publisher_base("my-proj", "global"),
            "https://aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/global/publishers/google"
        );
    }

    #[test]
    fn model_list_keeps_only_text_gemini_models() {
        let keep = |n: &str| keep_vertex_model(n);
        assert_eq!(
            keep("publishers/google/models/gemini-2.5-pro").as_deref(),
            Some("gemini-2.5-pro")
        );
        assert_eq!(keep("publishers/google/models/gemini-embedding-001"), None);
        assert_eq!(keep("publishers/google/models/gemini-live-2.5-flash"), None);
        assert_eq!(keep("publishers/google/models/gemini-2.5-flash-live"), None);
        assert_eq!(keep("publishers/google/models/imagen-4"), None);
    }

    #[test]
    fn verification_links_are_found_in_error_text() {
        let text = r#"HTTP 403: verify at https://accounts.google.com/signin/continue?sarp=1&scc=1 now"#;
        let found = verification_url_re().find(text).map(|m| m.as_str());
        assert_eq!(
            found,
            Some("https://accounts.google.com/signin/continue?sarp=1&scc=1")
        );
    }
}
