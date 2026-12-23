use crate::adapter::{
    strip_thinking_tags, ChatMessage, CompletionRequest, CompletionResponse, ModelEntry,
    ModelProvider, StreamCallback, StreamDelta,
};
use crate::auth::{
    ensure_access_token, load_any_tokens, parse_sse, read_sse_body_streaming_with_timeout,
    renew_refused_token, sign_in, token_store,
};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use rand::RngCore;
use regex::Regex;
use reqwest::Client;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

const DEFAULT_CLAUDE_VERSION: &str = "2.1.280";
const CLAUDE_BETA: &str = "claude-code-20250219,oauth-2025-04-20,fine-grained-tool-streaming-2025-05-14,interleaved-thinking-2025-05-14";

static CLIENT_VERSION: OnceLock<Mutex<String>> = OnceLock::new();
static TEMPERATURE_REJECTED: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
static SESSION_ID: OnceLock<String> = OnceLock::new();
static REQUIRED_VERSION_RE: OnceLock<Regex> = OnceLock::new();
static CLAUDE_FAMILY_RE: OnceLock<Regex> = OnceLock::new();

fn client_version_state() -> &'static Mutex<String> {
    CLIENT_VERSION.get_or_init(|| Mutex::new(String::new()))
}

fn rejected_temperatures() -> &'static Mutex<HashSet<String>> {
    TEMPERATURE_REJECTED.get_or_init(|| Mutex::new(HashSet::new()))
}

fn version_tuple(version: &str) -> Option<Vec<u64>> {
    let parts: Option<Vec<u64>> = version
        .trim()
        .split('.')
        .map(|part| part.parse::<u64>().ok())
        .collect();
    parts.filter(|parts| !parts.is_empty())
}

fn version_is_newer(candidate: &str, current: &str) -> bool {
    match (version_tuple(candidate), version_tuple(current)) {
        (Some(candidate), Some(current)) => candidate > current,
        _ => false,
    }
}

fn choose_newest(versions: impl IntoIterator<Item = String>) -> String {
    let mut best = DEFAULT_CLAUDE_VERSION.to_string();
    for version in versions {
        if version_is_newer(&version, &best) {
            best = version;
        }
    }
    best
}

fn installed_claude_code_version() -> Option<String> {
    let path = std::env::var_os("PATH")?;
    for directory in std::env::split_paths(&path) {
        for name in ["claude", "claude.cmd", "claude.exe"] {
            let shim = directory.join(name);
            if !shim.is_file() {
                continue;
            }
            let real = std::fs::canonicalize(&shim).unwrap_or(shim);
            let Some(base) = real.parent() else {
                continue;
            };
            let candidates = [
                base.join("node_modules/@anthropic-ai/claude-code/package.json"),
                base.join("../lib/node_modules/@anthropic-ai/claude-code/package.json"),
                base.join("../package.json"),
            ];
            for candidate in candidates {
                let Ok(raw) = std::fs::read_to_string(candidate) else {
                    continue;
                };
                let Ok(value) = serde_json::from_str::<Value>(&raw) else {
                    continue;
                };
                if value.get("name").and_then(Value::as_str) == Some("@anthropic-ai/claude-code") {
                    if let Some(version) = value.get("version").and_then(Value::as_str) {
                        if version_tuple(version).is_some() {
                            return Some(version.to_string());
                        }
                    }
                }
            }
        }
    }
    None
}

fn client_version_path(manifest: &ProviderManifest) -> Option<PathBuf> {
    let auth = manifest.auth.as_ref()?;
    token_store::token_path_readonly(manifest, auth)
        .parent()
        .map(|parent| parent.join("authcd_client_version.json"))
}

fn saved_client_version(manifest: &ProviderManifest) -> Option<String> {
    let path = client_version_path(manifest)?;
    let raw = std::fs::read_to_string(path).ok()?;
    let value: Value = serde_json::from_str(&raw).ok()?;
    value
        .get("version")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|version| version_tuple(version).is_some())
        .map(str::to_string)
}

fn claude_client_version(manifest: &ProviderManifest) -> String {
    let mut state = client_version_state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.is_empty() {
        *state = choose_newest(
            [
                Some(DEFAULT_CLAUDE_VERSION.to_string()),
                installed_claude_code_version(),
                saved_client_version(manifest),
            ]
            .into_iter()
            .flatten(),
        );
    }
    state.clone()
}

fn adopt_client_version(manifest: &ProviderManifest, required: &str) -> bool {
    if version_tuple(required).is_none()
        || !version_is_newer(required, &claude_client_version(manifest))
    {
        return false;
    }
    {
        let mut state = client_version_state()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *state = required.to_string();
    }
    if let Some(path) = client_version_path(manifest) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(
            path,
            serde_json::to_string(&json!({ "version": required })).unwrap_or_default(),
        );
    }
    true
}

fn required_client_version(status: reqwest::StatusCode, detail: &str) -> Option<String> {
    if status != reqwest::StatusCode::BAD_REQUEST {
        return None;
    }
    let regex = REQUIRED_VERSION_RE.get_or_init(|| {
        Regex::new(r"(?i)version\s+v?(\d+(?:\.\d+)+)\s+or\s+newer\s+is\s+required").unwrap()
    });
    regex
        .captures(detail)
        .and_then(|captures| captures.get(1))
        .map(|version| version.as_str().to_string())
}

fn claude_omits_sampling(model: &str) -> bool {
    let name = model.trim().to_ascii_lowercase();
    if name.contains("claude-mythos-preview") {
        return true;
    }
    let regex = CLAUDE_FAMILY_RE.get_or_init(|| {
        Regex::new(
            r"(?:^|[/.])claude-(?:(sonnet|opus|haiku|fable|mythos)-(\d+)(?:[.-](\d{1,2}))?|(\d+)(?:[.-](\d{1,2}))?-(sonnet|opus|haiku|fable|mythos))",
        )
        .unwrap()
    });
    let Some(captures) = regex.captures(&name) else {
        return false;
    };
    let family = captures
        .get(1)
        .or_else(|| captures.get(6))
        .map(|m| m.as_str())
        .unwrap_or("");
    let major = captures
        .get(2)
        .or_else(|| captures.get(4))
        .and_then(|m| m.as_str().parse::<u32>().ok())
        .unwrap_or(0);
    let minor = captures
        .get(3)
        .or_else(|| captures.get(5))
        .and_then(|m| m.as_str().parse::<u32>().ok())
        .unwrap_or(0);
    let minimum = match family {
        "sonnet" => (5, 0),
        "opus" => (4, 7),
        "haiku" => (5, 5),
        "fable" => (5, 0),
        "mythos" => (5, 0),
        _ => return false,
    };
    (major, minor) >= minimum
}

fn model_rejects_temperature(model: &str) -> bool {
    let name = model.trim().to_ascii_lowercase();
    claude_omits_sampling(&name)
        || rejected_temperatures()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains(&name)
}

fn remember_temperature_rejection(model: &str) {
    let name = model.trim().to_ascii_lowercase();
    if !name.is_empty() {
        rejected_temperatures()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(name);
    }
}

fn sha256_hex(value: &str) -> String {
    Sha256::digest(value.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn process_session_id() -> &'static str {
    SESSION_ID.get_or_init(|| {
        let mut bytes = [0u8; 16];
        rand::rng().fill_bytes(&mut bytes);
        let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        format!(
            "{}-{}-{}-{}-{}",
            &hex[0..8],
            &hex[8..12],
            &hex[12..16],
            &hex[16..20],
            &hex[20..32]
        )
    })
}

fn metadata_user_id(manifest: &ProviderManifest, token: &str) -> String {
    let account_uuid = manifest
        .auth
        .as_ref()
        .and_then(|auth| load_any_tokens(manifest, auth).ok().flatten())
        .and_then(|tokens| {
            tokens
                .extra
                .get("_account_uuid")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
        })
        .unwrap_or_else(|| sha256_hex(token).chars().take(32).collect());
    let user_hash = sha256_hex(&account_uuid);
    format!(
        "user_{user_hash}_account_{account_uuid}_session_{}",
        process_session_id()
    )
}

fn attribution_block(version: &str) -> Value {
    let entrypoint = std::env::var("CLAUDE_CODE_ENTRYPOINT").unwrap_or_else(|_| "cli".into());
    json!({
        "type": "text",
        "text": format!(
            "x-anthropic-billing-header: cc_version={version}; cc_entrypoint={entrypoint}; cch=00000;"
        )
    })
}

fn system_text(req: &CompletionRequest) -> String {
    let mut parts = Vec::new();
    if !req.system_prompt.trim().is_empty() {
        parts.push(req.system_prompt.trim().to_string());
    }
    for message in &req.messages {
        if message.role.eq_ignore_ascii_case("system") && !message.content.trim().is_empty() {
            parts.push(message.content.trim().to_string());
        }
    }
    parts.join("\n\n")
}

fn system_blocks(req: &CompletionRequest, version: &str) -> Value {
    let mut blocks = vec![attribution_block(version)];
    let text = system_text(req);
    if !text.is_empty() {
        blocks.push(json!({ "type": "text", "text": text }));
    }
    json!(blocks)
}

pub struct AuthClaudeAdapter {
    pub manifest: ProviderManifest,
    pub client: Client,
}

fn convert_messages(messages: &[ChatMessage]) -> Vec<Value> {
    let mut merged: Vec<(String, String)> = Vec::new();
    for message in messages {
        if message.role.eq_ignore_ascii_case("system") {
            continue;
        }
        let role = if message.role.eq_ignore_ascii_case("assistant") {
            "assistant"
        } else {
            "user"
        };
        let content = message.content.trim();
        if content.is_empty() {
            continue;
        }
        if let Some((last_role, last_content)) = merged.last_mut() {
            if last_role == role {
                last_content.push_str("\n\n");
                last_content.push_str(content);
                continue;
            }
        }
        merged.push((role.to_string(), content.to_string()));
    }
    if merged.first().map(|(role, _)| role.as_str()) == Some("assistant") {
        merged.insert(0, ("user".to_string(), "Please continue.".to_string()));
    }
    if merged.is_empty() {
        merged.push(("user".to_string(), "Please continue.".to_string()));
    }
    merged
        .into_iter()
        .map(|(role, content)| json!({ "role": role, "content": content }))
        .collect()
}

fn apply_claude_headers(
    builder: reqwest::RequestBuilder,
    token: &str,
    version: &str,
) -> reqwest::RequestBuilder {
    builder
        .header("Authorization", format!("Bearer {token}"))
        .header("anthropic-version", "2023-06-01")
        .header("anthropic-beta", CLAUDE_BETA)
        .header(
            "User-Agent",
            format!("claude-cli/{version} (external, cli)"),
        )
        .header("x-app", "cli")
        .header("Accept-Encoding", "identity")
}

impl AuthClaudeAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let base = req
            .base_url_override
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.manifest.base_url)
            .trim_end_matches('/');
        let url = format!("{base}/messages");
        if let Some(cb) = on_delta.as_ref() {
            cb(StreamDelta::Status(
                "🔑 AuthCD: verifying Claude OAuth token…".into(),
            ));
        }
        let mut token = ensure_access_token(&self.manifest, false).await?;
        let mut messages = convert_messages(&req.messages);
        crate::adapter::attach_images_anthropic(&mut messages, &req.images);
        let mut use_temperature = req.temperature.is_some()
            && req.thinking_budget.is_none()
            && !model_rejects_temperature(&req.model);
        let mut force_refresh = false;
        let mut version_retried = false;
        let mut version = claude_client_version(&self.manifest);

        for _ in 0..4 {
            let mut body = json!({
                "model": req.model,
                "max_tokens": req.max_tokens.unwrap_or(8192),
                "messages": messages,
                "stream": true,
                "system": system_blocks(&req, &version),
                "metadata": { "user_id": metadata_user_id(&self.manifest, &token) },
            });
            if let Some(budget) = req.thinking_budget.filter(|&b| b >= 1024) {
                body["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
                let max = body["max_tokens"].as_u64().unwrap_or(8192);
                if max <= budget as u64 {
                    body["max_tokens"] = json!(budget as u64 + 4096);
                }
            } else if use_temperature {
                if let Some(temperature) = req.temperature {
                    body["temperature"] = json!(temperature);
                }
            }

            let mut builder = apply_claude_headers(self.client.post(&url), &token, &version)
                .header("accept", "text/event-stream")
                .json(&body);
            for (key, value) in &self.manifest.extra_headers {
                builder = builder.header(key, value);
            }

            let req_t0 = std::time::Instant::now();
            let resp = builder.send().await?;
            let header_wait = req_t0.elapsed().as_secs_f64();
            let status = resp.status();
            let headers = resp.headers().clone();
            if let Some(cb) = on_delta.as_ref() {
                cb(StreamDelta::Status(format!(
                    "🌐 HTTP Request: POST {url} \"HTTP/1.1 {} {}\"",
                    status.as_u16(),
                    status.canonical_reason().unwrap_or("")
                )));
            }
            if status.is_success() {
                if let Some(cb) = on_delta.as_ref() {
                    cb(StreamDelta::Status(format!(
                        "⏳ AuthCD: response headers received in {header_wait:.1}s; waiting for first token"
                    )));
                }
                let (raw, ttft_ms, was_streamed) = read_sse_body_streaming_with_timeout(
                    resp,
                    on_delta.clone(),
                    req.read_timeout_secs,
                )
                .await?;
                let mut parsed = parse_response(&raw, &req.model)?;
                parsed.ttft_ms = ttft_ms;
                parsed.was_streamed = was_streamed;
                return Ok(parsed);
            }
            let raw = resp.text().await?;

            let lower = raw.to_ascii_lowercase();
            if (status == reqwest::StatusCode::UNAUTHORIZED
                || status == reqwest::StatusCode::FORBIDDEN)
                && !force_refresh
            {
                if let Some(cb) = on_delta.as_ref() {
                    cb(StreamDelta::Status(format!(
                        "🔄 AuthCD: HTTP {status}; refreshing Claude OAuth token and retrying…"
                    )));
                }
                token = renew_refused_token(&self.manifest, &token).await?;
                force_refresh = true;
                continue;
            }
            if status == reqwest::StatusCode::BAD_REQUEST
                && use_temperature
                && lower.contains("temperature")
            {
                if let Some(cb) = on_delta.as_ref() {
                    cb(StreamDelta::Status(format!(
                        "⚠️ AuthCD: Claude rejected temperature for {}; caching and retrying without it",
                        req.model
                    )));
                }
                remember_temperature_rejection(&req.model);
                use_temperature = false;
                continue;
            }
            if status == reqwest::StatusCode::BAD_REQUEST && !version_retried {
                if let Some(required) = required_client_version(status, &raw) {
                    if adopt_client_version(&self.manifest, &required) {
                        version = required;
                        version_retried = true;
                        continue;
                    }
                }
            }
            let detail: String = raw.chars().take(600).collect();
            let ra = crate::stream_guards::parse_retry_after(&headers, &raw)
                .map(|s| format!(" (retry_after={s}s)"))
                .unwrap_or_default();
            return Err(anyhow!("HTTP {status}: {detail}{ra}"));
        }
        Err(anyhow!("Claude request failed"))
    }
}

#[async_trait]
impl ModelProvider for AuthClaudeAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_inner(req, None).await
    }

    async fn sign_in(&self, _req: &CompletionRequest, interactive: bool, on_delta: Option<StreamCallback>) -> Result<()> {
        sign_in(&self.manifest, interactive, &on_delta).await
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
        let base = base_url_override
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.manifest.base_url)
            .trim_end_matches('/');
        let token = ensure_access_token(&self.manifest, false).await?;
        let version = claude_client_version(&self.manifest);
        let url = format!("{base}/models?limit=1000");
        let resp = apply_claude_headers(self.client.get(&url), &token, &version)
            .header("accept", "application/json")
            .timeout(Duration::from_secs(30))
            .send()
            .await?;
        if !resp.status().is_success() {
            return Err(anyhow!("HTTP {} polling authcd", resp.status()));
        }
        let value: Value = resp.json().await?;
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        if let Some(items) = value.get("data").and_then(|v| v.as_array()) {
            for item in items {
                if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                    if seen.insert(id.to_ascii_lowercase()) {
                        out.push(ModelEntry {
                            id: format!("authcd/{id}"),
                            provider: "authcd".into(),
                            polled: true,
                        });
                    }
                }
            }
        }
        Ok(out)
    }
}

fn parse_response(raw: &str, requested_model: &str) -> Result<CompletionResponse> {
    let trimmed = raw.trim_start();
    if trimmed.starts_with('{') {
        let value: Value = serde_json::from_str(trimmed)?;
        return parse_json_response(&value, requested_model);
    }

    let mut text = String::new();
    let mut input_tokens = None;
    let mut output_tokens = None;
    let mut finish_reason = None;
    for event in parse_sse(raw) {
        if event.data.trim().is_empty() || event.data.trim() == "[DONE]" {
            continue;
        }
        let value: Value = match serde_json::from_str(&event.data) {
            Ok(value) => value,
            Err(_) => continue,
        };
        let kind = value.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match kind {
            "content_block_delta" => {
                let delta = value.get("delta").cloned().unwrap_or(Value::Null);
                if delta.get("type").and_then(|v| v.as_str()) == Some("text_delta") {
                    if let Some(piece) = delta.get("text").and_then(|v| v.as_str()) {
                        text.push_str(piece);
                    }
                }
            }
            "message_start" => {
                input_tokens = value
                    .pointer("/message/usage/input_tokens")
                    .and_then(|v| v.as_u64());
            }
            "message_delta" => {
                output_tokens = value
                    .pointer("/usage/output_tokens")
                    .and_then(|v| v.as_u64())
                    .or(output_tokens);
                if let Some(reason) = value.pointer("/delta/stop_reason").and_then(|v| v.as_str()) {
                    finish_reason = Some(reason.to_string());
                }
            }
            "error" => {
                let message = value
                    .pointer("/error/message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Claude streaming error");
                return Err(anyhow!("{message}"));
            }
            _ => {}
        }
    }
    let text = strip_thinking_tags(&text);
    if text.trim().is_empty() {
        return Err(anyhow!("Claude returned an empty response"));
    }
    Ok(CompletionResponse {
        text,
        model: requested_model.to_string(),
        input_tokens,
        output_tokens,
        finish_reason,
        ..Default::default()
    })
}

fn parse_json_response(value: &Value, requested_model: &str) -> Result<CompletionResponse> {
    if let Some(error) = value.get("error") {
        let message = error
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("Claude error");
        return Err(anyhow!("{message}"));
    }
    let text = value
        .get("content")
        .and_then(|v| v.as_array())
        .map(|blocks| {
            blocks
                .iter()
                .filter(|block| block.get("type").and_then(|t| t.as_str()) != Some("thinking"))
                .filter_map(|block| block.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();
    let text = strip_thinking_tags(&text);
    if text.trim().is_empty() {
        return Err(anyhow!("Claude returned an empty response"));
    }
    Ok(CompletionResponse {
        text,
        model: value
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(requested_model)
            .to_string(),
        input_tokens: value
            .pointer("/usage/input_tokens")
            .and_then(|v| v.as_u64()),
        output_tokens: value
            .pointer("/usage/output_tokens")
            .and_then(|v| v.as_u64()),
        finish_reason: value
            .get("stop_reason")
            .and_then(|v| v.as_str())
            .map(String::from),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_json_response() {
        let err =
            parse_response(r#"{"content":[],"stop_reason":"end_turn"}"#, "claude").unwrap_err();
        assert!(err.to_string().contains("empty response"));
    }

    #[test]
    fn rejects_empty_stream_response() {
        let raw = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":1}}}\n\n";
        let err = parse_response(raw, "claude").unwrap_err();
        assert!(err.to_string().contains("empty response"));
    }

    #[test]
    fn parses_text_json_response() {
        let parsed = parse_response(
            r#"{"content":[{"type":"text","text":"Hello"}],"model":"claude","usage":{"input_tokens":2,"output_tokens":3}}"#,
            "claude",
        )
        .unwrap();
        assert_eq!(parsed.text, "Hello");
        assert_eq!(parsed.input_tokens, Some(2));
        assert_eq!(parsed.output_tokens, Some(3));
    }
}

#[cfg(test)]
mod parity_tests {
    use super::*;

    fn request() -> CompletionRequest {
        CompletionRequest {
            model: "claude-sonnet-4-5".into(),
            api_key: String::new(),
            base_url_override: None,
            system_prompt: "Translate faithfully.".into(),
            messages: vec![
                ChatMessage {
                    role: "system".into(),
                    content: "Extra system rule.".into(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: "Hello".into(),
                },
            ],
            temperature: Some(0.3),
            max_tokens: Some(1024),
            reasoning_effort: None,
            thinking_budget: None,
            ..Default::default()
        }
    }

    #[test]
    fn selects_newest_version_and_parses_required_version() {
        assert_eq!(
            choose_newest(["2.1.119".into(), "2.1.280".into()]),
            "2.1.280"
        );
        assert_eq!(choose_newest(["2.2.0".into(), "2.1.280".into()]), "2.2.0");
        assert_eq!(
            required_client_version(
                reqwest::StatusCode::BAD_REQUEST,
                "Claude Code 2.1.119 does not support this model; version 2.1.280 or newer is required"
            )
            .as_deref(),
            Some("2.1.280")
        );
        assert_eq!(
            required_client_version(
                reqwest::StatusCode::UNAUTHORIZED,
                "version 9.9.9 or newer is required"
            ),
            None
        );
    }

    #[test]
    fn detects_models_that_omit_sampling() {
        assert!(claude_omits_sampling("claude-sonnet-5"));
        assert!(claude_omits_sampling("claude-opus-4-7"));
        assert!(claude_omits_sampling("claude-mythos-preview"));
        assert!(!claude_omits_sampling("claude-sonnet-4-5"));
        assert!(!claude_omits_sampling("claude-opus-4-6"));
    }

    #[test]
    fn builds_attribution_system_array_and_metadata_user_id() {
        let blocks = system_blocks(&request(), "2.1.280");
        let blocks = blocks.as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        let attribution = blocks[0]["text"].as_str().unwrap();
        assert!(attribution.starts_with("x-anthropic-billing-header:"));
        assert!(attribution.contains("cc_version=2.1.280"));
        assert_eq!(
            blocks[1]["text"],
            "Translate faithfully.\n\nExtra system rule."
        );

        let user_id = metadata_user_id(&ProviderManifest::default(), "token");
        assert!(user_id.starts_with("user_"));
        assert!(user_id.contains("_account_"));
        assert!(user_id.contains("_session_"));
    }

    #[test]
    fn parses_full_stream_fixture() {
        let raw = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":3},\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n"
        );
        let parsed = parse_response(raw, "claude").unwrap();
        assert_eq!(parsed.text, "Hello");
        assert_eq!(parsed.input_tokens, Some(7));
        assert_eq!(parsed.output_tokens, Some(3));
        assert_eq!(parsed.finish_reason.as_deref(), Some("end_turn"));
    }
}
