use crate::adapter::{
    strip_thinking_tags, ChatMessage, CompletionRequest, CompletionResponse, ModelEntry,
    ModelProvider, StreamCallback, StreamDelta,
};
use crate::auth::{
    opera_token, opera_token_force, parse_sse, read_sse_body_streaming_with_timeout,
};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde_json::{json, Value};

const COMPOSER_BASE: &str = "https://composer.opera-api.com";
const FAILURE_MARKERS: &[&str] = &[
    "something went wrong and the content wasn't generated",
    "content wasn't generated",
    "content was not generated",
    "tos_violation",
    "token_limit_exceeded",
];

const THINK_TEXT_KEYS: &[&str] = &[
    "message",
    "text",
    "content",
    "thinking",
    "reasoning",
    "thought",
    "thoughts",
    "summary",
    "detail",
    "status_text",
    "body",
];
const THINK_STATUS_WORDS: &[&str] = &[
    "start",
    "started",
    "begin",
    "done",
    "end",
    "finished",
    "in_progress",
    "in-progress",
    "thinking",
    "generating",
    "running",
];

pub struct OperaAdapter {
    pub manifest: ProviderManifest,
    pub client: Client,
}

fn content_text(message: &ChatMessage) -> String {
    message.content.trim().to_string()
}

fn messages_to_query(req: &CompletionRequest) -> String {
    let mut system_parts: Vec<String> = Vec::new();
    if !req.system_prompt.trim().is_empty() {
        system_parts.push(req.system_prompt.trim().to_string());
    }
    for message in &req.messages {
        if message.role.eq_ignore_ascii_case("system") && !message.content.trim().is_empty() {
            system_parts.push(message.content.trim().to_string());
        }
    }
    let system_text = system_parts.join("\n\n");
    let non_system: Vec<&ChatMessage> = req
        .messages
        .iter()
        .filter(|m| !m.role.eq_ignore_ascii_case("system") && !m.content.trim().is_empty())
        .collect();
    let turns: Vec<String> = non_system
        .iter()
        .map(|message| {
            let text = content_text(message);
            if message.role.eq_ignore_ascii_case("assistant") {
                format!("Assistant: {text}")
            } else if non_system.len() == 1 {
                text
            } else {
                format!("User: {text}")
            }
        })
        .collect();
    let body = turns.join("\n\n");
    if system_text.is_empty() {
        body.trim().to_string()
    } else if body.trim().is_empty() {
        system_text
    } else {
        format!("{system_text}\n\n{}", body.trim())
    }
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

fn dig_text(value: Option<&Value>, depth: u8) -> Option<String> {
    let value = value?;
    if let Some(text) = value.as_str() {
        let text = text.trim();
        if text.is_empty()
            || THINK_STATUS_WORDS
                .iter()
                .any(|word| text.eq_ignore_ascii_case(word))
        {
            return None;
        }
        return Some(text.to_string());
    }
    if depth == 0 {
        return None;
    }
    if let Some(object) = value.as_object() {
        for key in THINK_TEXT_KEYS {
            if let Some(text) = dig_text(object.get(*key), depth - 1) {
                return Some(text);
            }
        }
    }
    if let Some(items) = value.as_array() {
        for item in items {
            if let Some(text) = dig_text(Some(item), depth - 1) {
                return Some(text);
            }
        }
    }
    None
}

fn classify(value: &Value, event: Option<&str>) -> Option<(bool, String)> {
    let event_lower = event.unwrap_or("").to_ascii_lowercase();
    let thinking_event = event_lower.contains("thinking")
        || event_lower.contains("reason")
        || event_lower.contains("thought");
    if let Some(response) = value.get("response").filter(|v| v.is_object()) {
        let content_type = response
            .get("content_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if content_type == "image" {
            return None;
        }
        let message = response
            .get("message")
            .and_then(|v| v.as_str())
            .filter(|text| !text.trim().is_empty());
        if matches!(content_type.as_str(), "thinking" | "reasoning" | "thought") || thinking_event {
            let text = message
                .map(str::to_string)
                .or_else(|| dig_text(Some(response), 3))
                .or_else(|| dig_text(value.get("thinking_status"), 3))
                .unwrap_or_default();
            return Some((true, text));
        }
        let think = dig_text(response.get("thinking"), 3)
            .or_else(|| dig_text(response.get("reasoning"), 3));
        if let Some(text) = think {
            return Some((true, text));
        }
        if let Some(message) = message {
            return Some((false, message.to_string()));
        }
    }
    let top_think = dig_text(value.get("thinking"), 3)
        .or_else(|| dig_text(value.get("reasoning"), 3))
        .or_else(|| dig_text(value.get("thinking_status"), 3));
    if let Some(text) = top_think {
        return Some((true, text));
    }
    if thinking_event || value.get("thinking_status").is_some() {
        return Some((true, String::new()));
    }
    None
}

impl OperaAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let query = messages_to_query(&req);
        if query.trim().is_empty() {
            return Err(anyhow!("Opera Aria: empty query"));
        }
        let endpoint = if self.manifest.base_url.ends_with("/a-chat") {
            self.manifest.base_url.clone()
        } else {
            format!(
                "{}/api/v2/a-chat",
                self.manifest.base_url.trim_end_matches('/')
            )
        };
        let think = req.model.to_ascii_lowercase().contains("think")
            || req.model.to_ascii_lowercase().contains("reason")
            || std::env::var("OPERA_ARIA_THINK_HARDER")
                .map(|v| {
                    matches!(
                        v.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "yes" | "on"
                    )
                })
                .unwrap_or(false);

        if let Some(cb) = on_delta.as_ref() {
            cb(StreamDelta::Status(
                "🌐 Opera: acquiring Aria browser access token…".into(),
            ));
        }
        let mut token = opera_token(&self.manifest).await?;
        for attempt in 0..2 {
            let mut payload = json!({
                "query": query,
                "stream": true,
                "request_source": "side_panel",
            });
            if think {
                payload["think_harder"] = json!(true);
            }
            // "Enable TOR Proxy Rotation": the chat POST goes through its own Tor circuit.
            let tor_route = if crate::tor::enabled() {
                let route = crate::tor::request_route(on_delta.as_ref())
                    .await
                    .map_err(|e| anyhow!("Opera Aria Tor proxy: {e}"))?;
                if let Some(cb) = on_delta.as_ref() {
                    cb(StreamDelta::Status(format!(
                        "🧄 Opera Aria: routing chat POST through Tor (127.0.0.1:{}, fresh circuit identity {})",
                        route.port,
                        route.circuit_label()
                    )));
                }
                Some(route)
            } else {
                None
            };
            let client = tor_route
                .as_ref()
                .map(|r| r.client.clone())
                .unwrap_or_else(|| self.client.clone());
            let req_t0 = std::time::Instant::now();
            let resp = client
                .post(&endpoint)
                .header("Authorization", format!("Bearer {token}"))
                .header("Content-Type", "application/json")
                .header("Accept", "text/event-stream")
                .header("Origin", COMPOSER_BASE)
                .header("Referer", format!("{COMPOSER_BASE}/assets/aria/index.html"))
                .header("X-Opera-Timezone", "UTC")
                .header("X-Opera-UI-Language", "en_US")
                .json(&payload)
                .send()
                .await?;
            let header_wait = req_t0.elapsed().as_secs_f64();
            let status = resp.status();
            if let Some(cb) = on_delta.as_ref() {
                cb(StreamDelta::Status(format!(
                    "🌐 HTTP Request: POST {endpoint} \"HTTP/1.1 {} {}\"",
                    status.as_u16(),
                    status.canonical_reason().unwrap_or("")
                )));
            }
            if let Some(route) = tor_route.as_ref() {
                if status == reqwest::StatusCode::FORBIDDEN
                    || status == reqwest::StatusCode::TOO_MANY_REQUESTS
                {
                    route.notify_block(on_delta.as_ref()).await;
                }
            }
            if status == reqwest::StatusCode::UNAUTHORIZED
                || status == reqwest::StatusCode::FORBIDDEN
            {
                if attempt == 0 {
                    if let Some(cb) = on_delta.as_ref() {
                        cb(StreamDelta::Status(format!(
                            "🔄 Opera: HTTP {status}; force-refreshing Aria browser token and retrying…"
                        )));
                    }
                    token = opera_token_force(&self.manifest).await?;
                    continue;
                }
            }
            if status.is_success() {
                if let Some(cb) = on_delta.as_ref() {
                    cb(StreamDelta::Status(format!(
                        "⏳ Opera: response headers received in {header_wait:.1}s; waiting for first token"
                    )));
                }
                let (raw, ttft_ms, was_streamed) = read_sse_body_streaming_with_timeout(
                    resp,
                    on_delta.clone(),
                    req.read_timeout_secs,
                )
                .await?;
                let mut parsed = parse_opera_stream(&raw, &req.model)?;
                parsed.ttft_ms = ttft_ms;
                parsed.was_streamed = was_streamed;
                return Ok(parsed);
            }
            let raw = resp.text().await?;
            let detail: String = raw.chars().take(300).collect();
            return Err(anyhow!("HTTP {status}: {detail}"));
        }
        Err(anyhow!("Opera request failed"))
    }
}

#[async_trait]
impl ModelProvider for OperaAdapter {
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
        Ok(self
            .manifest
            .default_models
            .iter()
            .map(|model| ModelEntry {
                id: format!("search/{model}"),
                provider: self.manifest.id.clone(),
                polled: true,
            })
            .collect())
    }
}

fn finalize_opera_response(text: &str, requested_model: &str) -> Result<CompletionResponse> {
    let text = strip_thinking_tags(text);
    if text.trim().is_empty() {
        return Err(anyhow!("Opera Aria returned an empty response"));
    }
    let lower = text.to_ascii_lowercase();
    if FAILURE_MARKERS.iter().any(|marker| lower.contains(marker)) {
        return Err(anyhow!(
            "Opera Aria generation failed: {}",
            text.chars().take(160).collect::<String>()
        ));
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

fn parse_opera_stream(raw: &str, requested_model: &str) -> Result<CompletionResponse> {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
            if let Some(error) = value.get("error") {
                return Err(anyhow!("Opera Aria error: {error}"));
            }
            if let Some((thinking, piece)) = classify(&value, None) {
                if !thinking && !piece.trim().is_empty() {
                    return finalize_opera_response(&piece, requested_model);
                }
            } else if let Some(message) = value
                .pointer("/response/message")
                .or_else(|| value.get("message"))
                .and_then(|v| v.as_str())
            {
                if !message.trim().is_empty() {
                    return finalize_opera_response(message, requested_model);
                }
            }
        }
    }

    let mut text = String::new();
    for event in parse_sse(raw) {
        if event.data.trim().is_empty() || event.data.trim() == "[DONE]" {
            continue;
        }
        let value: Value = match serde_json::from_str(&event.data) {
            Ok(value) => value,
            Err(_) => continue,
        };
        if let Some(error) = value.get("error") {
            return Err(anyhow!("Opera Aria error: {error}"));
        }
        if let Some((thinking, piece)) = classify(&value, event.event.as_deref()) {
            if !thinking {
                accumulate(&mut text, &piece);
            }
        }
    }

    finalize_opera_response(&text, requested_model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_only_thinking_does_not_discard_answer_text() {
        let value = serde_json::json!({
            "response": {
                "content_type": "text",
                "message": "Final answer",
                "thinking": { "status": "done" }
            }
        });
        assert_eq!(
            classify(&value, None),
            Some((false, "Final answer".to_string()))
        );
    }

    #[test]
    fn digs_nested_reasoning_text_past_status_words() {
        let value = serde_json::json!({
            "response": {
                "thinking": {
                    "summary": [
                        { "text": "start" },
                        { "text": "Weighing the options" }
                    ]
                }
            }
        });
        assert_eq!(
            classify(&value, None),
            Some((true, "Weighing the options".to_string()))
        );
    }

    #[test]
    fn backs_up_thinking_frames_with_nested_content() {
        let value = serde_json::json!({
            "response": {
                "content_type": "thinking",
                "content": { "text": "Considering the request" }
            }
        });
        assert_eq!(
            classify(&value, None),
            Some((true, "Considering the request".to_string()))
        );
    }

    #[test]
    fn parses_direct_json_response_and_rejects_empty_message() {
        let parsed = parse_opera_stream(r#"{"response":{"message":"Hello"}}"#, "aria").unwrap();
        assert_eq!(parsed.text, "Hello");

        let err = parse_opera_stream(r#"{"response":{"message":""}}"#, "aria").unwrap_err();
        assert!(err.to_string().contains("empty response"));
    }

    #[test]
    fn parses_sse_thinking_and_text_frames() {
        let raw = concat!(
            "data: {\"response\":{\"thinking\":{\"status\":\"start\"}}}\n\n",
            "data: {\"response\":{\"content_type\":\"text\",\"message\":\"Hello\"}}\n\n"
        );
        let parsed = parse_opera_stream(raw, "aria").unwrap();
        assert_eq!(parsed.text, "Hello");
    }
}

#[cfg(test)]
mod failure_fixture_tests {
    use super::*;

    #[test]
    fn rejects_known_generation_failure_marker() {
        let raw = concat!(
            "data: {\"response\":{\"content_type\":\"text\",\"message\":\"Something went wrong and the content wasn't generated\"}}\n\n"
        );
        let err = parse_opera_stream(raw, "aria").unwrap_err();
        assert!(err.to_string().contains("generation failed"));
    }
}
