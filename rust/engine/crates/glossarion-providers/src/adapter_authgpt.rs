use crate::adapter::{
    strip_thinking_tags, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider,
    StreamCallback, StreamDelta,
};
use crate::auth::{
    ensure_access_token, parse_sse, read_sse_body_streaming_with_timeout, renew_refused_token, sign_in,
};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde_json::{json, Value};
use std::time::Duration;

const CHATGPT_BASE_URL: &str = "https://chatgpt.com/backend-api";
const ACCOUNT_MODELS_URL: &str = "https://api.openai.com/v1/models";

pub struct AuthGptAdapter {
    pub manifest: ProviderManifest,
    pub client: Client,
}

fn build_instructions(req: &CompletionRequest) -> String {
    let mut instructions = req.system_prompt.trim().to_string();
    for message in &req.messages {
        if message.role.eq_ignore_ascii_case("system") && !message.content.trim().is_empty() {
            if !instructions.is_empty() {
                instructions.push_str("\n\n");
            }
            instructions.push_str(message.content.trim());
        }
    }
    instructions
}

fn build_input(req: &CompletionRequest) -> Vec<Value> {
    let mut input = Vec::new();
    for message in &req.messages {
        let role = message.role.to_ascii_lowercase();
        if role == "system" || message.content.trim().is_empty() {
            continue;
        }
        let text_type = if role == "assistant" {
            "output_text"
        } else {
            "input_text"
        };
        input.push(json!({
            "type": "message",
            "role": if role == "assistant" { "assistant" } else { "user" },
            "content": [{ "type": text_type, "text": message.content }],
        }));
    }
    // Vision / OCR: attach images to the last user message as Responses-API `input_image` parts.
    if !req.images.is_empty() {
        if let Some(last) = input
            .iter_mut()
            .rev()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
        {
            if let Some(parts) = last.get_mut("content").and_then(|c| c.as_array_mut()) {
                for img in &req.images {
                    parts.push(json!({ "type": "input_image", "image_url": img.data_uri() }));
                }
            }
        }
    }
    input
}

fn build_body(req: &CompletionRequest) -> Value {
    let mut body = json!({
        "model": req.model,
        "instructions": build_instructions(req),
        "input": build_input(req),
        "store": false,
        "stream": true,
    });
    if let Some(max) = req.max_tokens {
        if !req.model.eq_ignore_ascii_case("gpt-6-astra") {
            body["max_output_tokens"] = json!(max);
        }
    }
    if let Some(effort) = req.reasoning_effort.as_deref().map(str::trim) {
        if !effort.is_empty() && !matches!(effort.to_ascii_lowercase().as_str(), "off" | "none") {
            body["reasoning"] = json!({ "effort": effort });
        }
    }
    body
}

impl AuthGptAdapter {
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
        let url = format!("{base}/codex/responses");
        if let Some(cb) = on_delta.as_ref() {
            cb(StreamDelta::Status(
                "🔑 AuthGPT: verifying Codex OAuth token…".into(),
            ));
        }
        let mut token = ensure_access_token(&self.manifest, false).await?;
        let mut force_refresh = false;
        let mut limit_retried = false;
        let mut body = build_body(&req);

        for _ in 0..3 {
            let req_t0 = std::time::Instant::now();
            let resp = self
                .client
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .header("Content-Type", "application/json")
                .header("Accept-Encoding", "identity")
                .header("Accept", "text/event-stream")
                .json(&body)
                .send()
                .await?;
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
                        "⏳ AuthGPT: response headers received in {header_wait:.1}s; waiting for first token"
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
            if !limit_retried
                && body.get("max_output_tokens").is_some()
                && rejects_max_output_tokens(status, &raw)
            {
                if let Some(cb) = on_delta.as_ref() {
                    cb(StreamDelta::Status(
                        "📝 AuthGPT: endpoint rejected max_output_tokens; retrying without it".into(),
                    ));
                }
                if let Some(object) = body.as_object_mut() {
                    object.remove("max_output_tokens");
                }
                limit_retried = true;
                continue;
            }
            if (status == reqwest::StatusCode::UNAUTHORIZED
                || status == reqwest::StatusCode::FORBIDDEN)
                && !force_refresh
            {
                if let Some(cb) = on_delta.as_ref() {
                    cb(StreamDelta::Status(format!(
                        "🔄 AuthGPT: HTTP {status}; refreshing Codex OAuth token and retrying…"
                    )));
                }
                token = renew_refused_token(&self.manifest, &token).await?;
                force_refresh = true;
                continue;
            }
            let detail: String = raw.chars().take(600).collect();
            let ra = crate::stream_guards::parse_retry_after(&headers, &raw)
                .map(|s| format!(" (retry_after={s}s)"))
                .unwrap_or_default();
            return Err(anyhow!("HTTP {status}: {detail}{ra}"));
        }
        Err(anyhow!("ChatGPT request failed"))
    }
}

#[async_trait]
impl ModelProvider for AuthGptAdapter {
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
        let client_version =
            std::env::var("GLOSSARION_APP_VERSION").unwrap_or_else(|_| "9.15.26".to_string());

        let mut models = Vec::new();
        if base == CHATGPT_BASE_URL {
            if let Ok(resp) = self
                .client
                .get(ACCOUNT_MODELS_URL)
                .header("Authorization", format!("Bearer {token}"))
                .header("Accept", "application/json")
                .timeout(Duration::from_secs(20))
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(value) = resp.json::<Value>().await {
                        models = parse_models(&value, true);
                    }
                }
            }
        }
        if models.is_empty() {
            let codex_base = if base.to_ascii_lowercase().ends_with("/codex") {
                base.to_string()
            } else {
                format!("{base}/codex")
            };
            let resp = self
                .client
                .get(format!("{codex_base}/models"))
                .query(&[("client_version", client_version.as_str())])
                .header("Authorization", format!("Bearer {token}"))
                .header("Accept", "application/json")
                .timeout(Duration::from_secs(20))
                .send()
                .await?;
            if !resp.status().is_success() {
                return Err(anyhow!("HTTP {} polling authgpt", resp.status()));
            }
            let value: Value = resp.json().await?;
            models = parse_models(&value, false);
        }

        let mut seen = std::collections::HashSet::new();
        Ok(models
            .into_iter()
            .filter(|model| seen.insert(model.to_ascii_lowercase()))
            .map(|model| ModelEntry {
                id: format!("authgpt/{model}"),
                provider: "authgpt".into(),
                polled: true,
            })
            .collect())
    }
}

fn parse_models(value: &Value, require_list_visibility: bool) -> Vec<String> {
    let entries = value
        .get("models")
        .and_then(|v| v.as_array())
        .or_else(|| value.get("data").and_then(|v| v.as_array()));
    let Some(entries) = entries else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries {
        let visibility = entry
            .get("visibility")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if visibility == "hide" || (require_list_visibility && visibility != "list") {
            continue;
        }
        let model = entry
            .get("slug")
            .or_else(|| entry.get("id"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if !model.is_empty() {
            out.push(model.to_string());
        }
    }
    out
}

fn rejects_max_output_tokens(status: reqwest::StatusCode, body: &str) -> bool {
    if status != reqwest::StatusCode::BAD_REQUEST {
        return false;
    }
    let lower = body.to_ascii_lowercase();
    lower.contains("max_output_tokens")
        && (lower.contains("unsupported")
            || lower.contains("unknown")
            || lower.contains("unrecognized")
            || lower.contains("not supported")
            || lower.contains("not recognized"))
}

fn text_response(text: &str, requested_model: &str) -> Result<CompletionResponse> {
    let text = strip_thinking_tags(text);
    if text.trim().is_empty() {
        return Err(anyhow!("ChatGPT returned an empty response"));
    }
    Ok(CompletionResponse {
        text,
        model: requested_model.to_string(),
        input_tokens: None,
        output_tokens: None,
        finish_reason: Some("stop".into()),
        ..Default::default()
    })
}

fn parse_response(raw: &str, requested_model: &str) -> Result<CompletionResponse> {
    let trimmed = raw.trim_start();
    if trimmed.starts_with('{') {
        if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
            let kind = value.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match kind {
                "response.output_text.delta" => {
                    let delta = value.get("delta").and_then(|v| v.as_str()).unwrap_or("");
                    return text_response(delta, requested_model);
                }
                "response.completed" | "response.incomplete" => {
                    let response = value.get("response").unwrap_or(&value);
                    return response_from_value(response, requested_model, "");
                }
                "response.failed" => {
                    let response = value.get("response").unwrap_or(&value);
                    let message = response
                        .get("error")
                        .or_else(|| value.get("error"))
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "ChatGPT response failed".into());
                    return Err(anyhow!("{message}"));
                }
                _ if kind.is_empty() || !kind.starts_with("response.") => {
                    return response_from_value(&value, requested_model, "");
                }
                _ => {}
            }
        }
    }

    let mut deltas = String::new();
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
            "response.output_text.delta" => {
                if let Some(delta) = value.get("delta").and_then(|v| v.as_str()) {
                    deltas.push_str(delta);
                }
            }
            "response.completed" | "response.incomplete" => {
                let response = value.get("response").unwrap_or(&value);
                return response_from_value(response, requested_model, &deltas);
            }
            "response.failed" => {
                let response = value.get("response").unwrap_or(&value);
                let message = response
                    .get("error")
                    .or_else(|| value.get("error"))
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "ChatGPT response failed".into());
                return Err(anyhow!("{message}"));
            }
            _ => {}
        }
    }
    if !deltas.is_empty() {
        return text_response(&deltas, requested_model);
    }
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return response_from_value(&value, requested_model, "");
    }
    Err(anyhow!("ChatGPT returned an empty response"))
}

fn response_from_value(
    value: &Value,
    requested_model: &str,
    fallback_text: &str,
) -> Result<CompletionResponse> {
    let mut text = String::new();
    if let Some(output) = value.get("output").and_then(|v| v.as_array()) {
        for item in output {
            match item.get("type").and_then(|v| v.as_str()) {
                Some("message") => {
                    if let Some(parts) = item.get("content").and_then(|v| v.as_array()) {
                        for part in parts {
                            if part.get("type").and_then(|v| v.as_str()) == Some("output_text") {
                                if let Some(piece) = part.get("text").and_then(|v| v.as_str()) {
                                    text.push_str(piece);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if text.is_empty() && !fallback_text.is_empty() {
        text = fallback_text.to_string();
    }
    if value.get("error").is_some() && text.is_empty() {
        return Err(anyhow!("ChatGPT response error: {}", value["error"]));
    }
    let text = strip_thinking_tags(&text);
    if text.trim().is_empty() {
        return Err(anyhow!("ChatGPT returned an empty response"));
    }
    let status = value.get("status").and_then(|v| v.as_str()).unwrap_or("");
    let finish_reason = match status {
        "incomplete" => {
            let reason = value
                .pointer("/incomplete_details/reason")
                .and_then(|v| v.as_str())
                .unwrap_or("incomplete");
            Some(if reason.contains("token") {
                "length".to_string()
            } else {
                reason.to_string()
            })
        }
        "failed" => Some("error".to_string()),
        _ => Some("stop".to_string()),
    };
    let usage = value.get("usage");
    Ok(CompletionResponse {
        text,
        model: value
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(requested_model)
            .to_string(),
        input_tokens: usage
            .and_then(|v| v.get("input_tokens"))
            .and_then(|v| v.as_u64()),
        output_tokens: usage
            .and_then(|v| v.get("output_tokens"))
            .and_then(|v| v.as_u64()),
        finish_reason,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_completed_sse_event_json() {
        let raw = r#"{
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [{
                    "type": "message",
                    "content": [{ "type": "output_text", "text": "Hello" }]
                }]
            }
        }"#;
        let parsed = parse_response(raw, "gpt-test").unwrap();
        assert_eq!(parsed.text, "Hello");
    }

    #[test]
    fn rejects_empty_completed_response() {
        let raw = r#"{
            "type": "response.completed",
            "response": { "status": "completed", "output": [] }
        }"#;
        let err = parse_response(raw, "gpt-test").unwrap_err();
        assert!(err.to_string().contains("empty response"));
    }

    #[test]
    fn rejects_response_failed_event() {
        let raw = r#"{
            "type": "response.failed",
            "response": { "error": { "message": "boom" } }
        }"#;
        let err = parse_response(raw, "gpt-test").unwrap_err();
        assert!(err.to_string().contains("boom"));
    }

    #[test]
    fn recognizes_unsupported_output_limit_errors() {
        assert!(rejects_max_output_tokens(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"Unsupported parameter: max_output_tokens"}}"#
        ));
        assert!(!rejects_max_output_tokens(
            reqwest::StatusCode::UNAUTHORIZED,
            r#"{"error":{"message":"Unsupported parameter: max_output_tokens"}}"#
        ));
        assert!(!rejects_max_output_tokens(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"max_output_tokens is too large"}}"#
        ));
    }
}

#[cfg(test)]
mod stream_fixture_tests {
    use super::*;

    #[test]
    fn completed_event_without_output_uses_accumulated_deltas() {
        let raw = concat!(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hel\"}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"lo\"}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n"
        );
        let parsed = parse_response(raw, "gpt-test").unwrap();
        assert_eq!(parsed.text, "Hello");
        assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));
    }
}
