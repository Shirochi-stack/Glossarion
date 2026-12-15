use crate::adapter::{
    strip_thinking_tags, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider,
    StreamCallback, StreamDelta,
};
use crate::auth::{
    browser_token_provider, parse_sse, read_sse_body_streaming_with_timeout, BrowserTokenProvider,
    ChromiumTokenProvider,
};
use crate::manifest::{AuthConfig, ProviderManifest};
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use regex::Regex;
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const DEFAULT_ORG_ID: &str = "qc69jvmznzxy";
const DEFAULT_HCAPTCHA_SITEKEY: &str = "0c6a1e45-75d7-43cc-b836-a0c9d886b8ee";
const DEFAULT_PUBLISHER: &str = "z-ai";
const DEFAULT_BUILD_BASE: &str = "https://build.nvidia.com";
const DEFAULT_API_BASE: &str = "https://api.ngc.nvidia.com";
const DEFAULT_CATALOG_URL: &str = "https://api.ngc.nvidia.com/v2/search/catalog/resources/ENDPOINT";
const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
    (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";
const CATALOG_PAGE_SIZE: usize = 200;
const CATALOG_MAX_PAGES: usize = 50;
const MAX_REQUEST_ATTEMPTS: usize = 4;

pub struct AuthNdAdapter {
    pub manifest: ProviderManifest,
    pub client: Client,
}

#[derive(Debug, Clone, Default)]
struct Metadata {
    endpoint_id: String,
    namespace: String,
    payload_model: String,
}

static METADATA_CACHE: OnceLock<Mutex<HashMap<String, (Instant, Metadata)>>> = OnceLock::new();
static ENDPOINT_OUTPUT_LIMITS: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();
static CHAT_TEMPLATE_UNSUPPORTED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

fn metadata_cache() -> &'static Mutex<HashMap<String, (Instant, Metadata)>> {
    METADATA_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn endpoint_output_limits() -> &'static Mutex<HashMap<String, u64>> {
    ENDPOINT_OUTPUT_LIMITS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn chat_template_unsupported() -> &'static Mutex<HashSet<String>> {
    CHAT_TEMPLATE_UNSUPPORTED.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Model ID (lower case) -> the catalog's endpoint name, which is the Build page slug and the
/// prediction endpoint (glm-5-3-flash, kimi-k3_1-pro, minimax-m3.1-flash): no fixed spelling
/// rule derives it from the model ID. Filled by `fetch_catalog_models`.
type CatalogEndpoints = (Option<Instant>, HashMap<String, String>);
static CATALOG_ENDPOINTS: OnceLock<Mutex<CatalogEndpoints>> = OnceLock::new();
const CATALOG_ENDPOINT_REFRESH: Duration = Duration::from_secs(600);

fn catalog_endpoints() -> &'static Mutex<CatalogEndpoints> {
    CATALOG_ENDPOINTS.get_or_init(|| Mutex::new((None, HashMap::new())))
}

/// The catalog's endpoint name for `publisher/model` (None when the catalog does not list it).
/// Polls the catalog once when this process has no recent copy; a failed poll leaves the
/// page-slug guess (`build_page_model_slug`) in charge.
async fn catalog_endpoint_name(client: &Client, auth: &AuthConfig, model_path: &str) -> Option<String> {
    let key = model_path.trim_matches('/').to_ascii_lowercase();
    {
        let guard = catalog_endpoints().lock().unwrap();
        let fresh = guard
            .0
            .map(|at| at.elapsed() < CATALOG_ENDPOINT_REFRESH)
            .unwrap_or(false);
        if let Some(name) = guard.1.get(&key) {
            return Some(name.clone());
        }
        if fresh {
            return None;
        }
    }
    if let Err(error) = fetch_catalog_models(client, auth).await {
        authnd_debug(format!(
            "catalog lookup for {model_path} failed ({error}); using the page name built from the model ID"
        ));
        return None;
    }
    catalog_endpoints().lock().unwrap().1.get(&key).cloned()
}

fn catalog_endpoint_slug(entry: &Value) -> Option<String> {
    let name = entry.get("name")?.as_str()?.trim_matches('/');
    if name.is_empty() || name.contains('/') || name.chars().any(char::is_whitespace) {
        return None;
    }
    Some(name.to_string())
}

fn emit_status(on_delta: &Option<StreamCallback>, msg: impl Into<String>) {
    let text = msg.into();
    authnd_debug(&text);
    if let Some(cb) = on_delta.as_ref() {
        cb(StreamDelta::Status(text));
    }
}

fn env_truthy(name: &str) -> bool {
    std::env::var(name)
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn authnd_debug(message: impl AsRef<str>) {
    if env_truthy("AUTHND_DEBUG") {
        eprintln!("[AUTHND_DEBUG] {}", message.as_ref());
    }
}

fn build_page_model_slug(model_id: &str) -> String {
    let chars: Vec<char> = model_id.chars().collect();
    let mut out = String::with_capacity(model_id.len());
    for (index, ch) in chars.iter().enumerate() {
        if *ch == '.'
            && index > 0
            && index + 1 < chars.len()
            && chars[index - 1].is_ascii_digit()
            && chars[index + 1].is_ascii_digit()
        {
            out.push('_');
        } else {
            out.push(*ch);
        }
    }
    out
}

fn normalize_model(auth: &AuthConfig, model: &str) -> (String, String, String) {
    let mut raw = model.trim().to_string();
    if let Some(rest) = raw.strip_prefix("authnd/") {
        raw = rest.to_string();
    } else if raw.to_ascii_lowercase().starts_with("authnd") {
        raw = raw["authnd".len()..].trim_start_matches('/').to_string();
    }
    if raw.is_empty() {
        raw = format!("{DEFAULT_PUBLISHER}/glm-5.1");
    }
    let (publisher, model_id) = if let Some((publisher, model_id)) = raw.split_once('/') {
        (
            publisher.trim_matches('/').to_string(),
            model_id.trim_matches('/').to_string(),
        )
    } else {
        let publisher = std::env::var("AUTHND_DEFAULT_PUBLISHER")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| auth.publisher.clone())
            .trim_matches('/')
            .to_string();
        let publisher = if publisher.is_empty() {
            DEFAULT_PUBLISHER.to_string()
        } else {
            publisher
        };
        (publisher, raw)
    };
    let base = std::env::var("AUTHND_BUILD_BASE_URL")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| auth.page_base_url.clone());
    let base = if base.trim().is_empty() {
        DEFAULT_BUILD_BASE.to_string()
    } else {
        base.trim_end_matches('/').to_string()
    };
    let page_url = format!("{base}/{publisher}/{}", build_page_model_slug(&model_id));
    (publisher, model_id, page_url)
}

fn match_first(patterns: &[&str], html: &str) -> String {
    for pattern in patterns {
        if let Ok(regex) = Regex::new(pattern) {
            if let Some(captures) = regex.captures(html) {
                if let Some(value) = captures.get(1) {
                    return value.as_str().to_string();
                }
            }
        }
    }
    String::new()
}

fn encode_path_segment(value: &str) -> String {
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (byte as char).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

fn resolve_schema_ref<'a>(
    spec: &'a Value,
    node: &'a Value,
    seen: &mut HashSet<String>,
) -> Option<&'a Value> {
    let Some(reference) = node.get("$ref").and_then(Value::as_str) else {
        return Some(node);
    };
    if !reference.starts_with("#/") || !seen.insert(reference.to_string()) {
        return None;
    }
    let mut target = spec;
    for part in reference[2..].split('/') {
        let key = part.replace("~1", "/").replace("~0", "~");
        target = target.get(key)?;
    }
    resolve_schema_ref(spec, target, seen)
}

fn finite_floor(value: f64) -> Option<u64> {
    if !value.is_finite() || value < 0.0 {
        return None;
    }
    Some(value.floor().min(u64::MAX as f64) as u64)
}

fn finite_ceil_minus_one(value: f64) -> Option<u64> {
    if !value.is_finite() || value <= 0.0 {
        return None;
    }
    let ceiling = value.ceil().min(u64::MAX as f64) as u64;
    ceiling.checked_sub(1)
}

fn schema_ceiling(spec: &Value, node: &Value) -> Option<u64> {
    fn walk(spec: &Value, node: &Value, seen: &mut HashSet<String>) -> Option<u64> {
        let node = resolve_schema_ref(spec, node, seen)?;
        let mut bounds: Vec<u64> = Vec::new();
        let exclusive_is_true = node.get("exclusiveMaximum").and_then(Value::as_bool) == Some(true);

        if let Some(maximum) = node.get("maximum").and_then(Value::as_f64) {
            let bound = if exclusive_is_true {
                finite_ceil_minus_one(maximum)
            } else {
                finite_floor(maximum)
            };
            if let Some(bound) = bound {
                bounds.push(bound);
            }
        }
        if let Some(exclusive) = node.get("exclusiveMaximum").and_then(Value::as_f64) {
            if let Some(bound) = finite_ceil_minus_one(exclusive) {
                bounds.push(bound);
            }
        }
        for key in ["anyOf", "oneOf"] {
            let Some(branches) = node.get(key).and_then(Value::as_array) else {
                continue;
            };
            let mut limits = Vec::new();
            let mut all_limited = true;
            for branch in branches {
                let mut branch_seen = seen.clone();
                let is_null = resolve_schema_ref(spec, branch, &mut branch_seen)
                    .and_then(|resolved| resolved.get("type"))
                    .and_then(Value::as_str)
                    == Some("null");
                if is_null {
                    continue;
                }
                match walk(spec, branch, &mut seen.clone()) {
                    Some(limit) => limits.push(limit),
                    None => all_limited = false,
                }
            }
            if all_limited {
                if let Some(limit) = limits.into_iter().max() {
                    bounds.push(limit);
                }
            }
        }
        if let Some(branches) = node.get("allOf").and_then(Value::as_array) {
            for branch in branches {
                if let Some(limit) = walk(spec, branch, &mut seen.clone()) {
                    bounds.push(limit);
                }
            }
        }
        bounds.into_iter().min()
    }

    walk(spec, node, &mut HashSet::new())
}

fn schema_input_limit(spec: &Value, node: &Value, seen: &mut HashSet<String>) -> Option<u64> {
    let node = resolve_schema_ref(spec, node, seen)?;
    let mut limits = Vec::new();
    if let Some(field) = node
        .get("properties")
        .and_then(|properties| properties.get("max_tokens"))
    {
        if let Some(limit) = schema_ceiling(spec, field) {
            limits.push(limit);
        }
    }
    if let Some(branches) = node.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            let mut branch_seen = seen.clone();
            if let Some(limit) = schema_input_limit(spec, branch, &mut branch_seen) {
                limits.push(limit);
            }
        }
    }
    limits.into_iter().min()
}

fn schema_output_token_limit(spec: &Value) -> Option<u64> {
    let paths = spec.get("paths")?.as_object()?;
    for (path, operation) in paths {
        if !path.trim_end_matches('/').ends_with("/chat/completions") {
            continue;
        }
        let Some(post) = operation.get("post") else {
            continue;
        };
        let Some(request_body) = post.get("requestBody") else {
            continue;
        };
        let mut body_seen = HashSet::new();
        let Some(request_body) = resolve_schema_ref(spec, request_body, &mut body_seen) else {
            continue;
        };
        let Some(schema) = request_body
            .get("content")
            .and_then(|content| content.get("application/json"))
            .and_then(|json| json.get("schema"))
        else {
            continue;
        };
        let mut schema_seen = HashSet::new();
        if let Some(limit) = schema_input_limit(spec, schema, &mut schema_seen) {
            if limit > 0 {
                return Some(limit);
            }
        }
    }
    None
}

async fn endpoint_output_token_limit(
    client: &Client,
    metadata: &Metadata,
    fetch: bool,
) -> Option<u64> {
    let namespace = if metadata.namespace.trim().is_empty() {
        DEFAULT_ORG_ID.to_string()
    } else {
        metadata.namespace.trim().to_string()
    };
    let endpoint = metadata.endpoint_id.trim();
    if endpoint.is_empty() {
        return None;
    }
    let url = format!(
        "{DEFAULT_API_BASE}/v2/endpoints/{}/{}",
        encode_path_segment(&namespace),
        encode_path_segment(endpoint)
    );
    if let Some(limit) = endpoint_output_limits().lock().unwrap().get(&url).copied() {
        return Some(limit);
    }
    if !fetch {
        return None;
    }

    let response = match client
        .get(&url)
        .header("accept", "application/json")
        .header("user-agent", USER_AGENT)
        .timeout(Duration::from_secs(30))
        .send()
        .await
    {
        Ok(response) => response,
        Err(error) => {
            authnd_debug(format!(
                "could not read endpoint output limit for {namespace}/{endpoint}: {error}"
            ));
            return None;
        }
    };
    if !response.status().is_success() {
        authnd_debug(format!(
            "endpoint spec {namespace}/{endpoint} returned HTTP {}",
            response.status()
        ));
        return None;
    }
    let data: Value = match response.json().await {
        Ok(data) => data,
        Err(error) => {
            authnd_debug(format!(
                "invalid endpoint spec JSON for {namespace}/{endpoint}: {error}"
            ));
            return None;
        }
    };
    if data.get("namespace").and_then(Value::as_str) != Some(namespace.as_str())
        || data.get("artifactName").and_then(Value::as_str) != Some(endpoint)
    {
        authnd_debug(format!(
            "endpoint spec identity does not match prediction route {namespace}/{endpoint}"
        ));
        return None;
    }
    let spec = match data.get("openAPISpec") {
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(spec) => spec,
            Err(error) => {
                authnd_debug(format!(
                    "invalid openAPISpec for {namespace}/{endpoint}: {error}"
                ));
                return None;
            }
        },
        Some(spec @ Value::Object(_)) => spec.clone(),
        _ => {
            authnd_debug(format!(
                "endpoint {namespace}/{endpoint} has no usable openAPISpec"
            ));
            return None;
        }
    };
    let limit = schema_output_token_limit(&spec).filter(|limit| *limit > 0);
    if let Some(limit) = limit {
        endpoint_output_limits().lock().unwrap().insert(url, limit);
        authnd_debug(format!(
            "endpoint {namespace}/{endpoint} declares max_tokens maximum={limit}"
        ));
    } else {
        authnd_debug(format!(
            "endpoint {namespace}/{endpoint} schema does not declare a max_tokens maximum"
        ));
    }
    limit
}

async fn resolve_metadata(client: &Client, auth: &AuthConfig, page_url: &str) -> Result<Metadata> {
    {
        let cache = metadata_cache().lock().unwrap();
        if let Some((created, metadata)) = cache.get(page_url) {
            if created.elapsed() < Duration::from_secs(3600) {
                authnd_debug(format!(
                    "metadata cache hit for {page_url}: endpoint={:?} namespace={:?}",
                    metadata.endpoint_id, metadata.namespace
                ));
                return Ok(metadata.clone());
            }
        }
    }

    let response = client
        .get(page_url)
        .header("user-agent", USER_AGENT)
        .header("accept", "text/html,application/xhtml+xml")
        .timeout(Duration::from_secs(30))
        .send()
        .await?;
    let status = response.status();
    if !status.is_success() {
        authnd_debug(format!("metadata page {page_url} returned HTTP {status}"));
        response.error_for_status_ref()?;
    }
    let html = response.text().await.unwrap_or_default();
    authnd_debug(format!(
        "metadata page {page_url} returned {} bytes",
        html.len()
    ));

    let function_id = std::env::var("AUTHND_NVCF_FUNCTION_ID")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| {
            match_first(
                &[
                    r#"\\"nvcfFunctionId\\":\\"([^"\\]+)\\""#,
                    r#""nvcfFunctionId"\s*:\s*"([^"]+)""#,
                ],
                &html,
            )
        });
    let artifact_name = match_first(
        &[
            r#"\\"artifactName\\":\\"([^"\\]+)\\""#,
            r#""artifactName"\s*:\s*"([^"]+)""#,
        ],
        &html,
    );
    let mut payload_models: Vec<String> = Vec::new();
    for pattern in [
        r#"\\+"model\\+"\s*:\s*\\+"([^"\\]+)\\""#,
        r#""model"\s*:\s*"([^"]+)""#,
    ] {
        if let Ok(regex) = Regex::new(pattern) {
            for captures in regex.captures_iter(&html) {
                if let Some(value) = captures.get(1) {
                    payload_models.push(value.as_str().to_string());
                }
            }
        }
    }
    let payload_model = payload_models
        .iter()
        .find(|value| value.contains('/'))
        .cloned()
        .or_else(|| payload_models.first().cloned())
        .unwrap_or_default();
    let namespace = std::env::var("AUTHND_NGC_ORG")
        .ok()
        .map(|value| value.trim_matches('/').to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| {
            let found = match_first(
                &[
                    r#"\\"namespace\\":\\"([^"\\]+)\\""#,
                    r#""namespace"\s*:\s*"([^"]+)""#,
                ],
                &html,
            );
            if found.is_empty() {
                auth.org_id.clone()
            } else {
                found
            }
        });
    let namespace = if namespace.trim().is_empty() {
        DEFAULT_ORG_ID.to_string()
    } else {
        namespace
    };
    let endpoint_id = std::env::var("AUTHND_PREDICT_ID")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| {
            if !artifact_name.is_empty() {
                artifact_name.clone()
            } else if !function_id.is_empty() {
                function_id.clone()
            } else {
                String::new()
            }
        });
    authnd_debug(format!(
        "resolved metadata for {page_url}: endpoint={endpoint_id:?} namespace={namespace:?}          payload_model={payload_model:?}"
    ));
    let metadata = Metadata {
        endpoint_id,
        namespace,
        payload_model,
    };
    metadata_cache()
        .lock()
        .unwrap()
        .insert(page_url.to_string(), (Instant::now(), metadata.clone()));
    Ok(metadata)
}

fn normalize_messages(req: &CompletionRequest) -> Vec<Value> {
    let mut system_parts: Vec<String> = Vec::new();
    if !req.system_prompt.trim().is_empty() {
        system_parts.push(req.system_prompt.trim().to_string());
    }
    let mut messages: Vec<Value> = Vec::new();
    for message in &req.messages {
        let role = message.role.to_ascii_lowercase();
        if role == "system" {
            if !message.content.trim().is_empty() {
                system_parts.push(message.content.trim().to_string());
            }
            continue;
        }
        if message.content.trim().is_empty() {
            continue;
        }
        messages.push(json!({
            "role": if role == "assistant" { "assistant" } else { "user" },
            "content": message.content,
        }));
    }
    if !system_parts.is_empty() {
        let prefix = format!("System instructions:\n{}", system_parts.join("\n\n"));
        if let Some(first_user) = messages
            .iter_mut()
            .find(|message| message.get("role").and_then(|v| v.as_str()) == Some("user"))
        {
            let existing = first_user
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            first_user["content"] = json!(if existing.is_empty() {
                prefix
            } else {
                format!("{prefix}\n\n{existing}")
            });
        } else {
            messages.insert(0, json!({ "role": "user", "content": prefix }));
        }
    }
    if messages.is_empty() {
        messages.push(json!({ "role": "user", "content": "" }));
    }
    messages
}

fn payload_model_name(model_path: &str) -> String {
    let model = model_path.trim_matches('/');
    if model.starts_with("stg/") {
        return model.to_string();
    }
    if env_truthy("AUTHND_ENABLE_STG_PREFIX") {
        format!("stg/{model}")
    } else {
        model.to_string()
    }
}

fn select_payload_model(scraped: &str, model_path: &str) -> String {
    let requested = payload_model_name(model_path);
    let scraped = scraped.trim();
    if scraped.is_empty() {
        return requested;
    }
    if env_truthy("AUTHND_TRUST_PAGE_PAYLOAD_MODEL") {
        return scraped.to_string();
    }
    if scraped.eq_ignore_ascii_case(&requested) {
        return scraped.to_string();
    }
    let requested_key = requested.to_ascii_lowercase();
    let scraped_key = scraped.to_ascii_lowercase();
    if scraped_key.starts_with(&format!("{requested_key}-"))
        || scraped_key.starts_with(&format!("{requested_key}_"))
    {
        return requested;
    }
    scraped.to_string()
}

fn extract_content(value: &Value) -> String {
    if let Some(choices) = value.get("choices").and_then(|v| v.as_array()) {
        if let Some(choice) = choices.first() {
            let delta = choice.get("delta").unwrap_or(&Value::Null);
            let message = choice.get("message").unwrap_or(&Value::Null);
            for candidate in [
                delta.get("content"),
                message.get("content"),
                choice.get("text"),
                choice.get("content"),
            ]
            .into_iter()
            .flatten()
            {
                if let Some(text) = candidate.as_str() {
                    if !text.is_empty() {
                        return text.to_string();
                    }
                }
            }
        }
    }
    for key in ["output_text", "text", "content", "response"] {
        if let Some(text) = value.get(key).and_then(|v| v.as_str()) {
            if !text.is_empty() {
                return text.to_string();
            }
        }
    }
    String::new()
}

fn extract_reasoning(value: &Value) -> String {
    if let Some(choices) = value.get("choices").and_then(|v| v.as_array()) {
        if let Some(choice) = choices.first() {
            let delta = choice.get("delta").unwrap_or(&Value::Null);
            let message = choice.get("message").unwrap_or(&Value::Null);
            for candidate in [
                delta.get("reasoning_content"),
                delta.get("reasoning"),
                delta.get("thinking"),
                message.get("reasoning_content"),
                message.get("reasoning"),
                message.get("thinking"),
                choice.get("reasoning_content"),
                choice.get("reasoning"),
                choice.get("thinking"),
            ]
            .into_iter()
            .flatten()
            {
                if let Some(text) = candidate.as_str() {
                    if !text.is_empty() {
                        return text.to_string();
                    }
                }
            }
        }
    }
    for key in ["reasoning_content", "reasoning", "thinking"] {
        if let Some(text) = value.get(key).and_then(|v| v.as_str()) {
            if !text.is_empty() {
                return text.to_string();
            }
        }
    }
    String::new()
}

fn extract_finish_reason(value: &Value) -> Option<String> {
    if let Some(choices) = value.get("choices").and_then(|v| v.as_array()) {
        if let Some(reason) = choices
            .first()
            .and_then(|choice| choice.get("finish_reason"))
            .and_then(|v| v.as_str())
        {
            if !reason.is_empty() {
                return Some(reason.to_string());
            }
        }
    }
    for key in ["finish_reason", "stop_reason"] {
        if let Some(reason) = value.get(key).and_then(|v| v.as_str()) {
            if !reason.is_empty() {
                return Some(reason.to_string());
            }
        }
    }
    None
}

fn accumulate(acc: &mut String, piece: &str) {
    if piece.is_empty() {
        return;
    }
    if acc.is_empty() {
        acc.push_str(piece);
    } else if piece.starts_with(acc.as_str()) {
        acc.clear();
        acc.push_str(piece);
    } else if acc.ends_with(piece) {
        // Already present.
    } else {
        acc.push_str(piece);
    }
}

impl AuthNdAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let auth = self
            .manifest
            .auth
            .as_ref()
            .ok_or_else(|| anyhow!("AuthND provider has no auth configuration"))?;
        let (publisher, model_id, mut page_url) = normalize_model(auth, &req.model);
        let model_path = format!("{publisher}/{model_id}");
        if let Some(slug) = catalog_endpoint_name(&self.client, auth, &model_path).await {
            if let Some((prefix, _)) = page_url.rsplit_once('/') {
                page_url = format!("{prefix}/{slug}");
            }
        }
        emit_status(
            &on_delta,
            format!("🌐 AuthND: resolving NVIDIA Build route for {page_url}"),
        );
        let metadata = match resolve_metadata(&self.client, auth, &page_url).await {
            Ok(metadata) => metadata,
            Err(error) => {
                authnd_debug(format!(
                    "could not resolve metadata for {page_url}: {error}; falling back to endpoint id {model_id}"
                ));
                Metadata {
                    endpoint_id: String::new(),
                    namespace: if auth.org_id.trim().is_empty() {
                        DEFAULT_ORG_ID.to_string()
                    } else {
                        auth.org_id.clone()
                    },
                    payload_model: String::new(),
                }
            }
        };
        let org_id = if metadata.namespace.trim().is_empty() {
            DEFAULT_ORG_ID.to_string()
        } else {
            metadata.namespace.clone()
        };
        let endpoint_id = if metadata.endpoint_id.trim().is_empty() {
            model_id.clone()
        } else {
            metadata.endpoint_id.clone()
        };
        let payload_model = select_payload_model(&metadata.payload_model, &model_path);
        let url = format!(
            "{}/v2/predict/models/{org_id}/{endpoint_id}",
            self.manifest.base_url.trim_end_matches('/')
        );
        let requested_max_tokens = req.max_tokens.map(u64::from).filter(|value| *value > 0);
        let mut effective_max_tokens = requested_max_tokens;
        if let Some(limit) = endpoint_output_token_limit(&self.client, &metadata, false).await {
            if let Some(requested) = requested_max_tokens {
                if requested > limit {
                    emit_status(
                        &on_delta,
                        format!(
                            "📝 AuthND: using endpoint max_tokens maximum={limit} instead of {requested}"
                        ),
                    );
                    effective_max_tokens = Some(limit);
                }
            }
        }

        let messages = normalize_messages(&req);
        let mut payload = json!({
            "messages": messages,
            "model": payload_model,
            "stream": true,
        });
        if let Some(temperature) = req.temperature {
            payload["temperature"] = json!(temperature);
        }
        if let Some(top_p) = req.top_p {
            payload["top_p"] = json!(top_p);
        }
        if let Some(fp) = req.frequency_penalty {
            payload["frequency_penalty"] = json!(fp);
        }
        if let Some(pp) = req.presence_penalty {
            payload["presence_penalty"] = json!(pp);
        }
        if let Some(max_tokens) = effective_max_tokens {
            payload["max_tokens"] = json!(max_tokens);
        }
        let mut thinking_enabled = false;
        if let Some(effort) = req.reasoning_effort.as_deref().map(str::trim) {
            if !effort.is_empty() && !matches!(effort.to_ascii_lowercase().as_str(), "off" | "none")
            {
                payload["reasoning_effort"] = json!(effort);
                thinking_enabled = true;
            }
        }
        if let Some(budget) = req.thinking_budget {
            if budget > 0 {
                thinking_enabled = true;
            }
        }
        let mut suppress_chat_template = chat_template_unsupported()
            .lock()
            .map(|s| s.contains(&model_path))
            .unwrap_or(false);
        if !suppress_chat_template {
            if thinking_enabled {
                payload["chat_template_kwargs"] = json!({ "enable_thinking": true });
            } else if req.thinking_budget == Some(0)
                || req
                    .reasoning_effort
                    .as_deref()
                    .map(|e| matches!(e.trim().to_ascii_lowercase().as_str(), "off" | "none"))
                    .unwrap_or(false)
            {
                payload["chat_template_kwargs"] = json!({ "enable_thinking": false });
            }
        }
        if let Some(ref extra) = req.extra_params {
            if let Some(obj) = payload.as_object_mut() {
                for (k, v) in extra {
                    if !matches!(
                        k.to_ascii_lowercase().as_str(),
                        "model" | "messages" | "stream" | "api_key" | "authorization"
                    ) {
                        obj.insert(k.clone(), v.clone());
                    }
                }
            }
        }

        let sitekey = std::env::var("AUTHND_HCAPTCHA_SITEKEY")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| {
                if auth.hcaptcha_sitekey.trim().is_empty() {
                    DEFAULT_HCAPTCHA_SITEKEY.to_string()
                } else {
                    auth.hcaptcha_sitekey.clone()
                }
            });

        let mut captcha_retried = false;
        let mut limit_retried = false;
        let mut last_error = None;
        for attempt in 0..MAX_REQUEST_ATTEMPTS {
            emit_status(
                &on_delta,
                format!("🌐 AuthND: opening browser token flow for {page_url}"),
            );
            let captcha = captcha_token(&page_url, &sitekey, &on_delta).await?;
            emit_status(
                &on_delta,
                "📨 AuthND: captcha token acquired; sending NVIDIA request",
            );
            emit_status(
                &on_delta,
                "⏳ AuthND: NVIDIA queue / prefill — request submitted; waiting for response headers",
            );
            let req_started = Instant::now();
            let resp = self
                .client
                .post(&url)
                .header("accept", "text/event-stream")
                .header("content-type", "application/json")
                .header("accept-encoding", "identity")
                .header("origin", DEFAULT_BUILD_BASE)
                .header("referer", &page_url)
                .header("host", "buildapi.ngc.nvidia.com")
                .header("nv-captcha-token", &captcha)
                .header("user-agent", USER_AGENT)
                .json(&payload)
                .send()
                .await?;
            let header_wait = req_started.elapsed().as_secs_f64();
            let status = resp.status();
            let retry_after = retry_after_seconds(resp.headers());
            emit_status(
                &on_delta,
                format!(
                    "🌐 HTTP Request: POST {url} \"HTTP/1.1 {} {}\"",
                    status.as_u16(),
                    status.canonical_reason().unwrap_or("")
                ),
            );
            if status.is_success() {
                let mut nvcf_details = String::new();
                if let Some(st) = resp
                    .headers()
                    .get("nvcf-status")
                    .and_then(|v| v.to_str().ok())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    nvcf_details.push_str(&format!("; NVCF status={st}"));
                }
                if let Some(rid) = resp
                    .headers()
                    .get("nvcf-reqid")
                    .and_then(|v| v.to_str().ok())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let short: String = rid.chars().take(12).collect();
                    nvcf_details.push_str(&format!("; request={short}"));
                }
                emit_status(
                    &on_delta,
                    format!(
                        "⏳ AuthND: NVIDIA queue / prefill — response headers received in {header_wait:.1}s; waiting for first token{nvcf_details}"
                    ),
                );
                let (raw, ttft_ms, was_streamed) = read_sse_body_streaming_with_timeout(
                    resp,
                    on_delta.clone(),
                    req.read_timeout_secs,
                )
                .await?;
                match parse_response(&raw, &model_id) {
                    Ok(mut response) => {
                        response.ttft_ms = ttft_ms;
                        response.was_streamed = was_streamed;
                        return Ok(response);
                    }
                    Err(error) => {
                        if !limit_retried && is_empty_response_error(&error) {
                            if let Some(limit) =
                                endpoint_output_token_limit(&self.client, &metadata, true).await
                            {
                                if let Some(current) =
                                    payload.get("max_tokens").and_then(Value::as_u64)
                                {
                                    if current > limit {
                                        limit_retried = true;
                                        payload["max_tokens"] = json!(limit);
                                        emit_status(
                                            &on_delta,
                                            format!(
                                                "📝 AuthND: empty response with max_tokens={current}; retrying with endpoint maximum={limit}"
                                            ),
                                        );
                                        continue;
                                    }
                                }
                            }
                        }
                        return Err(error);
                    }
                }
            }
            let raw = resp.text().await?;
            let lower = raw.to_ascii_lowercase();
            // NVIDIA rejects `chat_template_kwargs` on some endpoints: cache & retry without it
            if !suppress_chat_template
                && payload.get("chat_template_kwargs").is_some()
                && (lower.contains("chat_template") || lower.contains("enable_thinking"))
            {
                suppress_chat_template = true;
                if let Ok(mut set) = chat_template_unsupported().lock() {
                    set.insert(model_path.clone());
                }
                if let Some(obj) = payload.as_object_mut() {
                    obj.remove("chat_template_kwargs");
                }
                emit_status(
                    &on_delta,
                    "⚠️ AuthND: NVIDIA rejected chat_template_kwargs; caching this model without chat template controls and retrying",
                );
                continue;
            }
            if status == reqwest::StatusCode::BAD_REQUEST && !limit_retried {
                let unrelated = ["captcha", "token is invalid", "reasoning", "chat_template"]
                    .iter()
                    .any(|marker| lower.contains(marker));
                if !unrelated {
                    if let Some(limit) =
                        endpoint_output_token_limit(&self.client, &metadata, true).await
                    {
                        if let Some(current) = payload.get("max_tokens").and_then(Value::as_u64) {
                            if current > limit {
                                limit_retried = true;
                                payload["max_tokens"] = json!(limit);
                                emit_status(
                                    &on_delta,
                                    format!(
                                        "📝 AuthND: HTTP 400 with max_tokens={current}; retrying with endpoint maximum={limit}"
                                    ),
                                );
                                continue;
                            }
                        }
                    }
                }
            }
            if is_transient_status(status) {
                last_error = Some(anyhow!(
                    "HTTP {status}: {}",
                    raw.chars().take(300).collect::<String>()
                ));
                if attempt + 1 < MAX_REQUEST_ATTEMPTS {
                    let wait = retry_after
                        .unwrap_or_else(|| (1u64 << attempt.min(4)).min(16))
                        .clamp(1, 30);
                    emit_status(
                        &on_delta,
                        format!(
                            "🔁 AuthND: HTTP {status}; retrying in {wait}s (attempt {}/{}), fresh captcha",
                            attempt + 1,
                            MAX_REQUEST_ATTEMPTS
                        ),
                    );
                    tokio::time::sleep(Duration::from_secs(wait)).await;
                    continue;
                }
                return Err(last_error.unwrap());
            }
            let captcha_error = lower.contains("captcha") || lower.contains("nv-captcha");
            if !captcha_retried
                && (captcha_error
                    || status == reqwest::StatusCode::UNAUTHORIZED
                    || status == reqwest::StatusCode::FORBIDDEN)
            {
                captcha_retried = true;
                emit_status(
                    &on_delta,
                    format!(
                        "⚠️ AuthND: captcha token was rejected (HTTP {status}); retrying with a fresh browser token"
                    ),
                );
                last_error = Some(anyhow!(
                    "HTTP {status}: {}",
                    raw.chars().take(300).collect::<String>()
                ));
                continue;
            }
            let detail: String = raw.chars().take(400).collect();
            return Err(anyhow!("HTTP {status}: {detail}"));
        }
        Err(last_error.unwrap_or_else(|| anyhow!("AuthND request failed")))
    }
}

#[async_trait]
impl ModelProvider for AuthNdAdapter {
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
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        let auth = self.manifest.auth.clone().unwrap_or_default();
        match fetch_catalog_models(&self.client, &auth).await {
            Ok(models) if !models.is_empty() => Ok(models
                .into_iter()
                .map(|model| ModelEntry {
                    id: format!("authnd/{model}"),
                    provider: self.manifest.id.clone(),
                    polled: true,
                })
                .collect()),
            _ => Ok(self
                .manifest
                .default_models
                .iter()
                .map(|model| ModelEntry {
                    id: format!("authnd/{model}"),
                    provider: self.manifest.id.clone(),
                    polled: true,
                })
                .collect()),
        }
    }
}

async fn captcha_token(
    page_url: &str,
    sitekey: &str,
    on_delta: &Option<StreamCallback>,
) -> Result<String> {
    for name in ["AUTHND_CAPTCHA_TOKEN", "NV_CAPTCHA_TOKEN"] {
        if let Ok(value) = std::env::var(name) {
            let value = value.trim();
            if !value.is_empty() {
                return Ok(value.to_string());
            }
        }
    }
    // Token Concurrency / Auto Token Helper Limits: at most that many browser token flows at once
    // (`_get_captcha_token_for_request`); AuthND Token Timeout is one deadline for the whole flow.
    let settings = crate::http_settings::current();
    let (token_limit, _) = settings.authnd_token_limits();
    let gate = crate::http_settings::configured_gate("authnd_token", token_limit);
    let _permit = match gate.clone().try_acquire_owned() {
        Ok(permit) => permit,
        Err(_) => {
            emit_status(on_delta, "⏳ AuthND: waiting for browser token slot");
            gate.acquire_owned()
                .await
                .map_err(|_| anyhow!("AuthND token gate closed"))?
        }
    };
    let deadline = settings.authnd_token_timeout();
    let provider: Arc<dyn BrowserTokenProvider> =
        browser_token_provider().unwrap_or_else(|| Arc::new(ChromiumTokenProvider));
    tokio::time::timeout(deadline, provider.mint_hcaptcha_token(page_url, sitekey))
        .await
        .unwrap_or_else(|_| {
            Err(anyhow!(
                "timeout waiting for hCaptcha after {}s (AuthND Token Timeout)",
                deadline.as_secs()
            ))
        })
        .map_err(|err| {
            anyhow!(
                "AuthND captcha failed: {err}. Install Chrome/Chromium/Edge or set \
                 AUTHND_BROWSER; alternatively set AUTHND_CAPTCHA_TOKEN."
            )
        })
}

fn is_transient_status(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
}

fn retry_after_seconds(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|seconds| *seconds > 0)
}

fn is_empty_response_error(error: &anyhow::Error) -> bool {
    error
        .to_string()
        .contains("AuthND returned an empty response")
}

fn parse_response(raw: &str, requested_model: &str) -> Result<CompletionResponse> {
    let trimmed = raw.trim_start();
    if trimmed.starts_with('{') && !trimmed.contains("\ndata:") && !trimmed.starts_with("data:") {
        if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
            return response_from_value(&value, requested_model);
        }
    }

    let mut text = String::new();
    let mut finish_reason = None;
    let mut input_tokens = None;
    let mut output_tokens = None;
    for event in parse_sse(raw) {
        if event.data.trim().is_empty() || event.data.trim() == "[DONE]" {
            continue;
        }
        let value: Value = match serde_json::from_str(&event.data) {
            Ok(value) => value,
            Err(_) => continue,
        };
        if let Some(error) = value.get("error") {
            return Err(anyhow!("AuthND error: {error}"));
        }
        let _reasoning = extract_reasoning(&value);
        let piece = extract_content(&value);
        if !piece.is_empty() {
            accumulate(&mut text, &piece);
        }
        if let Some(reason) = extract_finish_reason(&value) {
            finish_reason = Some(reason);
        }
        if let Some(usage) = value.get("usage") {
            input_tokens = input_tokens.or_else(|| {
                usage
                    .get("prompt_tokens")
                    .or_else(|| usage.get("input_tokens"))
                    .and_then(|v| v.as_u64())
            });
            output_tokens = output_tokens.or_else(|| {
                usage
                    .get("completion_tokens")
                    .or_else(|| usage.get("output_tokens"))
                    .or_else(|| usage.get("generated_tokens"))
                    .and_then(|v| v.as_u64())
            });
        }
    }
    if text.trim().is_empty() {
        return Err(anyhow!("AuthND returned an empty response"));
    }
    Ok(CompletionResponse {
        text: strip_thinking_tags(&text),
        model: requested_model.to_string(),
        input_tokens,
        output_tokens,
        finish_reason,
        ..Default::default()
    })
}

fn response_from_value(value: &Value, requested_model: &str) -> Result<CompletionResponse> {
    if let Some(error) = value.get("error") {
        return Err(anyhow!("AuthND error: {error}"));
    }
    let text = extract_content(value);
    if text.trim().is_empty() {
        return Err(anyhow!("AuthND returned an empty response"));
    }
    let usage = value.get("usage");
    Ok(CompletionResponse {
        text: strip_thinking_tags(&text),
        model: requested_model.to_string(),
        input_tokens: usage.and_then(|v| {
            v.get("prompt_tokens")
                .or_else(|| v.get("input_tokens"))
                .and_then(|v| v.as_u64())
        }),
        output_tokens: usage.and_then(|v| {
            v.get("completion_tokens")
                .or_else(|| v.get("output_tokens"))
                .or_else(|| v.get("generated_tokens"))
                .and_then(|v| v.as_u64())
        }),
        finish_reason: extract_finish_reason(value),
        ..Default::default()
    })
}

async fn fetch_catalog_models(client: &Client, auth: &AuthConfig) -> Result<Vec<String>> {
    let org_id = if auth.org_id.trim().is_empty() {
        DEFAULT_ORG_ID.to_string()
    } else {
        auth.org_id.clone()
    };
    let catalog_url = if auth.catalog_url.trim().is_empty() {
        DEFAULT_CATALOG_URL.to_string()
    } else {
        auth.catalog_url.clone()
    };

    let mut resources: HashMap<String, Value> = HashMap::new();
    let mut expected_total: Option<usize> = None;
    for page in 0..CATALOG_MAX_PAGES {
        let query = json!({
            "query": "*",
            "filters": [{ "field": "orgName", "value": org_id }],
            "page": page,
            "pageSize": CATALOG_PAGE_SIZE,
        });
        let q = serde_json::to_string(&query)?;
        let response = client
            .get(&catalog_url)
            .query(&[("q", q)])
            .header("accept", "application/json")
            .header("user-agent", USER_AGENT)
            .timeout(Duration::from_secs(20))
            .send()
            .await?;
        if !response.status().is_success() {
            return Err(anyhow!("HTTP {} polling authnd catalog", response.status()));
        }
        let payload: Value = response.json().await?;
        let total = payload
            .get("resultTotal")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        if expected_total.is_none() {
            expected_total = Some(total);
        }
        let results = payload
            .get("results")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        if results.is_empty() {
            break;
        }
        for group in results {
            let Some(group_resources) = group.get("resources").and_then(|v| v.as_array()) else {
                continue;
            };
            for entry in group_resources {
                let id = entry
                    .get("resourceId")
                    .or_else(|| entry.get("resource_id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                if !id.is_empty() {
                    resources.entry(id).or_insert_with(|| entry.clone());
                }
            }
        }
        if let Some(total) = expected_total {
            if resources.len() >= total || total == 0 {
                break;
            }
        }
    }

    let mut models = Vec::new();
    let mut seen = HashSet::new();
    let mut endpoints = HashMap::new();
    for entry in resources.values() {
        if let Some(model) = catalog_model_id(entry) {
            let key = model.to_ascii_lowercase();
            if seen.insert(key.clone()) {
                if let Some(slug) = catalog_endpoint_slug(entry) {
                    endpoints.insert(key, slug);
                }
                models.push(model);
            }
        }
    }
    if !models.is_empty() {
        *catalog_endpoints().lock().unwrap() = (Some(Instant::now()), endpoints);
    }
    Ok(models)
}

fn catalog_label_values(entry: &Value) -> HashSet<String> {
    let mut values = HashSet::new();
    let Some(labels) = entry.get("labels").and_then(|v| v.as_array()) else {
        return values;
    };
    for label in labels {
        if let Some(text) = label.as_str() {
            let value = text.trim().to_ascii_lowercase();
            if !value.is_empty() {
                values.insert(value.clone());
                if let Some(last) = value.rsplit(':').next() {
                    values.insert(last.to_string());
                }
            }
            continue;
        }
        if !label.is_object() {
            continue;
        }
        for field in ["values", "unresolvedValues", "unresolved_values"] {
            let Some(field_value) = label.get(field) else {
                continue;
            };
            let candidates: Vec<String> = if let Some(array) = field_value.as_array() {
                array
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            } else if let Some(text) = field_value.as_str() {
                vec![text.to_string()]
            } else {
                Vec::new()
            };
            for candidate in candidates {
                let value = candidate.trim().to_ascii_lowercase();
                if !value.is_empty() {
                    values.insert(value.clone());
                    if let Some(last) = value.rsplit(':').next() {
                        values.insert(last.to_string());
                    }
                }
            }
        }
    }
    values
}

fn catalog_publisher(entry: &Value) -> String {
    if let Some(publisher) = entry.get("publisher").and_then(|v| v.as_str()) {
        let publisher = publisher.trim();
        if !publisher.is_empty() {
            return publisher.to_string();
        }
    }
    if let Some(labels) = entry.get("labels").and_then(|v| v.as_array()) {
        for label in labels {
            let Some(key) = label.get("key").and_then(|v| v.as_str()) else {
                continue;
            };
            if !key.trim().eq_ignore_ascii_case("publisher") {
                continue;
            }
            if let Some(values) = label.get("values") {
                if let Some(value) = values
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|v| v.as_str())
                {
                    return value.trim().to_string();
                }
                if let Some(value) = values.as_str() {
                    return value.trim().to_string();
                }
            }
        }
    }
    String::new()
}

fn catalog_model_id(entry: &Value) -> Option<String> {
    let labels = catalog_label_values(entry);
    let is_chat = labels.contains("chat") || labels.contains("playgroundtype_chat");
    let is_free = labels.contains("free endpoint") || labels.contains("nim_type_preview");
    if !is_chat || !is_free {
        return None;
    }

    let publisher = catalog_publisher(entry).trim_matches('/').to_string();
    let mut display_name = entry
        .get("displayName")
        .or_else(|| entry.get("display_name"))
        .or_else(|| entry.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim_matches('/')
        .to_string();
    let slug_name = entry
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim_matches('/')
        .to_string();
    if display_name.chars().any(char::is_whitespace) && !slug_name.is_empty() {
        display_name = slug_name;
    }
    if publisher.eq_ignore_ascii_case("z-ai") {
        if let Ok(regex) = Regex::new(r"(?i)^(glm-\d+)-(\d+)(-|$)") {
            display_name = regex.replace(&display_name, "${1}.${2}${3}").to_string();
        }
    }
    let model = if publisher.is_empty() || display_name.is_empty() {
        String::new()
    } else {
        format!("{publisher}/{display_name}")
    };
    if model.is_empty()
        || model.len() > 300
        || model.chars().any(char::is_whitespace)
        || model.contains("//")
    {
        return None;
    }
    Some(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chat_spec(field: Value) -> Value {
        json!({
            "paths": {
                "/chat/completions": {
                    "post": {
                        "requestBody": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/ChatInput"
                                    }
                                }
                            }
                        }
                    }
                }
            },
            "components": {
                "schemas": {
                    "ChatInput": {
                        "properties": {
                            "max_tokens": field
                        }
                    }
                }
            }
        })
    }

    #[test]
    fn catalog_endpoint_slug_is_the_entry_name() {
        // NVIDIA's real records (2026-12-15): the page and endpoint name has no fixed spelling
        let glm = json!({"name": "glm-5-3-flash", "displayName": "glm-5-3-flash"});
        let kimi = json!({"name": "kimi-k3_1-pro", "displayName": "kimi-k3.1-pro"});
        let minimax = json!({"name": "minimax-m3.1-flash"});
        assert_eq!(catalog_endpoint_slug(&glm).as_deref(), Some("glm-5-3-flash"));
        assert_eq!(catalog_endpoint_slug(&kimi).as_deref(), Some("kimi-k3_1-pro"));
        assert_eq!(catalog_endpoint_slug(&minimax).as_deref(), Some("minimax-m3.1-flash"));
        assert_eq!(build_page_model_slug("glm-5.3-flash"), "glm-5_3-flash");
        assert!(catalog_endpoint_slug(&json!({"name": "a/b"})).is_none());
        assert!(catalog_endpoint_slug(&json!({"name": "Step 5"})).is_none());
        assert!(catalog_endpoint_slug(&json!({})).is_none());
    }

    #[test]
    fn endpoint_schema_reads_constraints_only() {
        let cases = vec![
            (
                json!({"type": "integer", "maximum": 8192, "default": 512}),
                Some(8192),
            ),
            (
                json!({"anyOf": [{"type": "integer", "maximum": 32768}, {"type": "null"}]}),
                Some(32768),
            ),
            (
                json!({"type": "integer", "exclusiveMaximum": 32768}),
                Some(32767),
            ),
            (
                json!({
                    "type": "integer",
                    "maximum": 32768,
                    "exclusiveMaximum": true
                }),
                Some(32767),
            ),
            (
                json!({"allOf": [{"maximum": 32768}, {"maximum": 8192}]}),
                Some(8192),
            ),
            (
                json!({"anyOf": [
                    {"type": "integer", "maximum": 8192},
                    {"type": "integer"}
                ]}),
                None,
            ),
            (
                json!({"type": "integer", "default": 32768, "examples": [32768]}),
                None,
            ),
            (json!({"type": "integer", "maximum": null}), None),
        ];
        for (field, expected) in cases {
            assert_eq!(
                schema_output_token_limit(&chat_spec(field)),
                expected,
                "unexpected limit"
            );
        }
    }

    #[test]
    fn endpoint_schema_resolves_field_reference() {
        let mut spec = chat_spec(json!({"$ref": "#/components/schemas/TokenCount"}));
        spec["components"]["schemas"]["TokenCount"] = json!({"type": "integer", "maximum": 4096});
        assert_eq!(schema_output_token_limit(&spec), Some(4096));
    }

    #[test]
    fn endpoint_schema_ignores_unrelated_response_limits() {
        let mut spec = chat_spec(json!({"type": "integer", "maximum": 8192}));
        spec["components"]["schemas"]["UnrelatedResponse"] =
            json!({"properties": {"max_tokens": {"maximum": 99}}});
        assert_eq!(schema_output_token_limit(&spec), Some(8192));
    }
}

#[cfg(test)]
mod transient_tests {
    use super::*;

    #[test]
    fn classifies_transient_statuses() {
        assert!(is_transient_status(reqwest::StatusCode::TOO_MANY_REQUESTS));
        assert!(is_transient_status(reqwest::StatusCode::BAD_GATEWAY));
        assert!(is_transient_status(
            reqwest::StatusCode::SERVICE_UNAVAILABLE
        ));
        assert!(!is_transient_status(reqwest::StatusCode::BAD_REQUEST));
        assert!(!is_transient_status(reqwest::StatusCode::UNAUTHORIZED));
    }

    #[test]
    fn parses_retry_after_seconds() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(reqwest::header::RETRY_AFTER, "7".parse().unwrap());
        assert_eq!(retry_after_seconds(&headers), Some(7));
        headers.insert(reqwest::header::RETRY_AFTER, "later".parse().unwrap());
        assert_eq!(retry_after_seconds(&headers), None);
    }

    #[test]
    fn parses_direct_json_and_sse_fixtures() {
        let direct = r#"{"choices":[{"message":{"content":"Hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":3}}"#;
        let parsed = parse_response(direct, "glm").unwrap();
        assert_eq!(parsed.text, "Hello");
        assert_eq!(parsed.input_tokens, Some(2));
        assert_eq!(parsed.output_tokens, Some(3));
        assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));

        let raw = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":5}}\n\n"
        );
        let parsed = parse_response(raw, "glm").unwrap();
        assert_eq!(parsed.text, "Hello");
        assert_eq!(parsed.input_tokens, Some(4));
        assert_eq!(parsed.output_tokens, Some(5));
    }

    #[test]
    fn rejects_empty_fixture_output() {
        let err = parse_response(r#"{"choices":[{"delta":{}}]}"#, "glm").unwrap_err();
        assert!(err.to_string().contains("empty response"));
    }
}
