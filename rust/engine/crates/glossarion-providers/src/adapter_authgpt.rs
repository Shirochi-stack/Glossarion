use crate::adapter::{
    strip_thinking_tags, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider,
    StreamCallback, StreamDelta,
};
use crate::auth::{
    ensure_access_token, parse_sse, read_sse_body_streaming_with_timeout, renew_refused_token, sign_in,
};
use crate::manifest::ProviderManifest;
use crate::media_output::wants_image_reply;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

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

/// The image tool's `size`: OPENAI_IMAGE_SIZE, else the shape nearest the image output aspect ratio, else `auto`.
fn image_tool_size(req: &CompletionRequest) -> String {
    let size = req.setting("openai_image_size", "OPENAI_IMAGE_SIZE", "").to_ascii_lowercase();
    if !size.is_empty() {
        return size;
    }
    let ratio = req.setting("image_output_aspect_ratio", "IMAGE_OUTPUT_ASPECT_RATIO", "auto").to_ascii_lowercase();
    let sides: Vec<f64> = ratio.split([':', 'x', '/']).filter_map(|n| n.trim().parse().ok()).collect();
    match sides[..] {
        [w, h] if w == h => "1024x1024",
        [w, h] if w > h => "1536x1024",
        [_, _] => "1024x1536",
        _ => "auto",
    }
    .into()
}

/// Asks for a picture (`_build_responses_body`'s `image_output`): the Responses image_generation tool, required.
/// With pictures attached its `action` is `edit`: the image model draws from them instead of from a text
/// description of them. No "reasoning": the Codex backend passes the effort on to the image model, which
/// fails every value.
fn ask_for_picture(body: &mut Value, req: &CompletionRequest) {
    let quality = req.setting("openai_image_quality", "OPENAI_IMAGE_QUALITY", "auto").to_ascii_lowercase();
    let mut tool = json!({
        "type": "image_generation",
        "size": image_tool_size(req),
        "quality": quality,
        "output_format": "png",
    });
    if !req.images.is_empty() {
        tool["action"] = json!("edit");
    }
    body["tools"] = json!([tool]);
    body["tool_choice"] = json!({ "type": "image_generation" });
    if let Some(map) = body.as_object_mut() {
        map.remove("reasoning");
    }
}

/// The picture of a reply: its first image_generation_call output item, as a data URL and a line about it.
fn picture_reply(raw: &str) -> Option<(String, String)> {
    fn picture(item: &Value) -> Option<(String, String)> {
        let text = |key: &str| item.get(key).and_then(Value::as_str).filter(|s| !s.is_empty());
        if text("type") != Some("image_generation_call") {
            return None;
        }
        let data = text("result")?;
        let mime = match text("output_format").unwrap_or("png").to_ascii_lowercase().as_str() {
            "jpeg" | "jpg" => "image/jpeg",
            "webp" => "image/webp",
            _ => "image/png",
        };
        let about = format!(
            "{}, {}, quality={}, {mime}, {} KB",
            text("action").unwrap_or("generate"),
            text("size").unwrap_or("?"),
            text("quality").unwrap_or("?"),
            data.len() / 4 * 3 / 1024
        );
        Some((format!("data:{mime};base64,{data}"), about))
    }
    let find = |value: &Value| {
        value.get("item").and_then(picture).or_else(|| {
            let response = value.get("response").unwrap_or(value);
            response.get("output").and_then(Value::as_array)?.iter().find_map(picture)
        })
    };
    if let Ok(value) = serde_json::from_str::<Value>(raw.trim_start()) {
        return find(&value);
    }
    parse_sse(raw).iter().filter_map(|event| serde_json::from_str::<Value>(&event.data).ok()).find_map(|v| find(&v))
}

/// How long a model whose image tool was refused goes straight to the image address (`IMAGE_TOOL_RETRY_AFTER`).
const IMAGE_TOOL_RETRY_AFTER: Duration = Duration::from_secs(900);

fn image_tool_refusals() -> &'static Mutex<HashMap<String, Instant>> {
    static REFUSED: OnceLock<Mutex<HashMap<String, Instant>>> = OnceLock::new();
    REFUSED.get_or_init(Default::default)
}

/// "No" is an answer: the picture has nothing to translate and keeps its original (`_is_no_reply`).
fn is_no_reply(text: &str) -> bool {
    text.trim_matches(|c: char| c.is_whitespace() || "\"`'*_~.。!！".contains(c)).eq_ignore_ascii_case("no")
}

/// The backend dropped the image_generation tool from the request (`_is_image_tool_refused`). The same
/// request passes at other times, so it is not a wrong request.
fn image_tool_refused(status: reqwest::StatusCode, raw: &str) -> bool {
    status == reqwest::StatusCode::BAD_REQUEST && raw.contains("image_generation") && raw.contains("not found in 'tools'")
}

/// A Responses image request for the Codex backend's own image addresses, which OpenAI's Codex app uses
/// (`_build_image_endpoint_request`): the same instructions, texts and pictures. Attached pictures make it an edit.
fn image_endpoint_request(body: &Value) -> (&'static str, Value) {
    let mut texts = vec![body["instructions"].as_str().unwrap_or("").trim()];
    let mut pictures = Vec::new();
    for part in body["input"].as_array().into_iter().flatten().filter_map(|i| i["content"].as_array()).flatten() {
        if part["type"] == "input_image" {
            pictures.push(json!({ "image_url": part["image_url"] }));
        } else {
            texts.push(part["text"].as_str().unwrap_or("").trim());
        }
    }
    texts.retain(|text| !text.is_empty());
    let mut request = json!({
        "model": "gpt-image-2",
        "prompt": texts.join("\n\n"),
        "quality": body["tools"][0]["quality"],
        "size": body["tools"][0]["size"],
    });
    if pictures.is_empty() {
        return ("images/generations", request);
    }
    request["images"] = Value::Array(pictures);
    ("images/edits", request)
}

/// Draws the picture of a Responses image *body* through the image addresses (`_send_image_endpoint`).
async fn draw_directly(
    client: &Client,
    base: &str,
    token: &str,
    body: &Value,
    timeout_secs: Option<u64>,
    on_delta: &Option<StreamCallback>,
) -> Result<CompletionResponse> {
    let note = |text: String| {
        if let Some(cb) = on_delta.as_ref() {
            cb(StreamDelta::Status(text));
        }
    };
    let (path, request) = image_endpoint_request(body);
    let action = if path == "images/edits" { "edit" } else { "generate" };
    note(format!("🎨 AuthGPT: Sending the picture request to ChatGPT's image address (action={action})"));
    let mut http = client.post(format!("{base}/codex/{path}")).bearer_auth(token).json(&request);
    let claims = crate::adapter_authgrok::jwt_part(token, 1);
    if let Some(account) = claims["https://api.openai.com/auth"]["chatgpt_account_id"].as_str() {
        http = http.header("ChatGPT-Account-ID", account);
    }
    if let Some(secs) = timeout_secs.filter(|&s| s > 0) {
        http = http.timeout(Duration::from_secs(secs));
    }
    let resp = http.send().await?;
    let status = resp.status();
    let raw = resp.text().await?;
    if !status.is_success() {
        return Err(anyhow!("HTTP {status}: {}", raw.chars().take(600).collect::<String>()));
    }
    let reply: Value = serde_json::from_str(&raw).unwrap_or_default();
    let data = reply["data"][0]["b64_json"].as_str().filter(|d| !d.is_empty());
    let data = data.ok_or_else(|| anyhow!("the image address answered without a picture"))?;
    let mime = match reply["output_format"].as_str().unwrap_or("png") {
        "jpeg" | "jpg" => "image/jpeg",
        "webp" => "image/webp",
        _ => "image/png",
    };
    note(format!("🖼️ AuthGPT: Image returned ({action}, {}, {mime}, {} KB)",
        reply["size"].as_str().unwrap_or("?"), data.len() / 4 * 3 / 1024));
    Ok(CompletionResponse {
        text: format!("data:{mime};base64,{data}"),
        model: body["model"].as_str().unwrap_or("").to_string(),
        input_tokens: reply["usage"]["input_tokens"].as_u64(),
        output_tokens: reply["usage"]["output_tokens"].as_u64(),
        finish_reason: Some("stop".into()),
        ..Default::default()
    })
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
    if wants_image_reply(req, &req.model) {
        ask_for_picture(&mut body, req);
    }
    body
}

impl AuthGptAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        if let Some(cb) = on_delta.as_ref() {
            cb(StreamDelta::Status(
                "🔑 AuthGPT: verifying Codex OAuth token…".into(),
            ));
        }
        let token = ensure_access_token(&self.manifest, false).await?;
        self.complete_with_token(req, on_delta, token).await
    }

    async fn complete_with_token(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
        mut token: String,
    ) -> Result<CompletionResponse> {
        let base = req
            .base_url_override
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&self.manifest.base_url)
            .trim_end_matches('/');
        let url = format!("{base}/codex/responses");
        let mut force_refresh = false;
        let mut limit_retried = false;
        let mut body = build_body(&req);
        let picture = body.get("tools").is_some();
        if let (true, Some(cb)) = (picture, on_delta.as_ref()) {
            let tool = &body["tools"][0];
            let word = |key: &str| tool[key].as_str().unwrap_or("auto").to_string();
            cb(StreamDelta::Status(format!(
                "🎨 AuthGPT: Image output requested; sending the image_generation tool (size={}, quality={}, format={}{}; the Codex backend may choose size and quality itself)",
                word("size"),
                word("quality"),
                word("output_format"),
                if tool["action"] == "edit" { "; action=edit: it draws from the attached pictures" } else { "" }
            )));
        }

        let refused_lately = image_tool_refusals()
            .lock()
            .unwrap()
            .get(&req.model)
            .is_some_and(|at| at.elapsed() < IMAGE_TOOL_RETRY_AFTER);
        if picture && refused_lately {
            return draw_directly(&self.client, base, &token, &body, req.read_timeout_secs, &on_delta).await;
        }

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
                let drawn = if picture { picture_reply(&raw) } else { None };
                let mut parsed = match drawn {
                    Some((data, about)) => {
                        if let Some(cb) = on_delta.as_ref() {
                            cb(StreamDelta::Status(format!("🖼️ AuthGPT: Image returned ({about})")));
                        }
                        let mut reply = parse_response(&raw, &req.model).unwrap_or_else(|_| CompletionResponse {
                            model: req.model.clone(),
                            finish_reason: Some("stop".into()),
                            ..Default::default()
                        });
                        reply.text = data;
                        reply
                    }
                    None => {
                        if let (true, Some(cb)) = (picture, on_delta.as_ref()) {
                            cb(StreamDelta::Status(
                                "⚠️ AuthGPT: Image output was requested but the reply has no image".into(),
                            ));
                        }
                        let said_no = parse_response(&raw, &req.model).is_ok_and(|reply| is_no_reply(&reply.text));
                        if picture && !said_no {
                            match draw_directly(&self.client, base, &token, &body, req.read_timeout_secs, &on_delta).await {
                                Ok(reply) => return Ok(reply),
                                Err(e) => {
                                    if let Some(cb) = on_delta.as_ref() {
                                        cb(StreamDelta::Status(format!(
                                            "⚠️ AuthGPT: The image address gave no picture either: {e}"
                                        )));
                                    }
                                }
                            }
                        }
                        parse_response(&raw, &req.model)?
                    }
                };
                parsed.ttft_ms = ttft_ms;
                parsed.was_streamed = was_streamed;
                return Ok(parsed);
            }
            let raw = resp.text().await?;
            if picture && image_tool_refused(status, &raw) {
                image_tool_refusals().lock().unwrap().insert(req.model.clone(), Instant::now());
                if let Some(cb) = on_delta.as_ref() {
                    cb(StreamDelta::Status(format!(
                        "🔄 AuthGPT: ChatGPT did not offer its image tool to {}; using its image address instead",
                        req.model
                    )));
                }
                return draw_directly(&self.client, base, &token, &body, req.read_timeout_secs, &on_delta).await;
            }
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

    fn picture_request(settings: &[(&str, &str)], with_image: bool) -> CompletionRequest {
        let mut req = CompletionRequest {
            model: "gpt-6.1-sol".into(),
            messages: vec![crate::adapter::ChatMessage { role: "user".into(), content: "draw".into() }],
            reasoning_effort: Some("low".into()),
            provider_settings: settings.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            ..Default::default()
        };
        if with_image {
            req.images.push(crate::adapter::ImageAttachment { mime: "image/png".into(), data_b64: "AAAA".into() });
        }
        req
    }

    #[test]
    fn a_picture_request_carries_the_image_tool() {
        let on = ("image_output_mode", "1");
        let body = build_body(&picture_request(&[on], false));
        assert_eq!(
            body["tools"],
            json!([{ "type": "image_generation", "size": "auto", "quality": "auto", "output_format": "png" }])
        );
        assert_eq!(body["tool_choice"], json!({ "type": "image_generation" }));
        assert!(body.get("reasoning").is_none());
        // attached pictures: an edit
        let body = build_body(&picture_request(&[on, ("image_output_aspect_ratio", "2:3")], true));
        assert_eq!(body["tools"][0]["action"], "edit");
        assert_eq!(body["tools"][0]["size"], "1024x1536");
        assert_eq!(body["input"][0]["content"][1]["type"], "input_image");
        // text requests, vision scans and text steps stay as they were
        for settings in [&[][..], &[on, ("force_vision", "1")][..]] {
            let body = build_body(&picture_request(settings, true));
            assert!(body.get("tools").is_none() && body["reasoning"]["effort"] == "low");
        }
    }

    #[test]
    fn a_returned_picture_is_read_from_the_stream() {
        let raw = concat!(
            "data: {\"type\":\"response.output_item.done\",\"item\":{\"id\":\"ig_1\",\"type\":\"image_generation_call\",",
            "\"output_format\":\"webp\",\"action\":\"edit\",\"size\":\"1024x1024\",\"result\":\"AAAA\"}}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[]}}\n\n"
        );
        let (data, about) = picture_reply(raw).unwrap();
        assert_eq!(data, "data:image/webp;base64,AAAA");
        assert!(about.starts_with("edit, 1024x1024"));
        let whole = r#"{"output":[{"type":"image_generation_call","result":"BBBB"}]}"#;
        assert_eq!(picture_reply(whole).unwrap().0, "data:image/png;base64,BBBB");
        assert!(picture_reply(r#"{"output":[{"type":"image_generation_call","status":"failed"}]}"#).is_none());
    }

    /// ChatGPT without its image tool: 400 (or a text answer) at /codex/responses, pictures at /codex/images/*.
    #[tokio::test]
    async fn a_refused_image_tool_falls_back_to_the_image_address() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = std::sync::Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
        let log = seen.clone();
        tokio::spawn(async move {
            loop {
                let (mut sock, _) = listener.accept().await.unwrap();
                let (mut raw, mut buf) = (Vec::new(), [0u8; 8192]);
                let (path, body) = loop {
                    let n = sock.read(&mut buf).await.unwrap();
                    raw.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&raw).to_string();
                    let parsed = text.split_once("\r\n\r\n").and_then(|(_, b)| serde_json::from_str::<Value>(b).ok());
                    if let Some(v) = parsed {
                        break (text.split(' ').nth(1).unwrap().to_string(), v);
                    }
                    assert!(n > 0, "the request ended early");
                };
                let (status, kind, reply) = if path.contains("/images/") {
                    ("200 OK", "application/json", json!({ "created": 1, "data": [{ "b64_json": "AAAA" }], "size": "1024x1536" }).to_string())
                } else if body["model"] == "answers-in-text" || body["model"] == "says-no" {
                    let text = if body["model"] == "says-no" { "No." } else { "Xin chao" };
                    ("200 OK", "text/event-stream", format!("data: {}\n\n", json!({ "type": "response.completed", "response": {
                        "status": "completed", "output": [{ "type": "message", "content": [{ "type": "output_text", "text": text }] }] } })))
                } else {
                    ("400 Bad Request", "application/json", json!({ "error": { "param": "tool_choice",
                        "message": "Tool choice 'image_generation' not found in 'tools' parameter." } }).to_string())
                };
                log.lock().unwrap().push((path, body));
                let _ = sock.write_all(format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}", reply.len()
                ).as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        let manifest = crate::manifest::builtin_manifests().into_iter().find(|m| m.id == "authgpt").unwrap();
        let adapter = AuthGptAdapter { manifest, client: Client::new() };
        let on = ("image_output_mode", "1");
        // "No": nothing to translate in this picture, so it is not redrawn
        let mut req = picture_request(&[on], true);
        req.model = "says-no".into();
        req.base_url_override = Some(base.clone());
        let reply = adapter.complete_with_token(req, None, "token".into()).await.unwrap();
        assert_eq!(reply.text, "No.");
        assert_eq!(std::mem::take(&mut *seen.lock().unwrap()).len(), 1);
        for (model, with_image, paths) in [
            ("no-image-tool", true, &["/codex/responses", "/codex/images/edits"][..]),
            ("no-image-tool", false, &["/codex/images/generations"][..]), // not asked again so soon
            ("answers-in-text", true, &["/codex/responses", "/codex/images/edits"][..]),
        ] {
            let mut req = picture_request(&[on], with_image);
            req.model = model.into();
            req.base_url_override = Some(base.clone());
            let reply = adapter.complete_with_token(req, None, "token".into()).await.unwrap();
            assert_eq!(reply.text, "data:image/png;base64,AAAA");
            let calls = std::mem::take(&mut *seen.lock().unwrap());
            assert_eq!(calls.iter().map(|(p, _)| p.as_str()).collect::<Vec<_>>(), paths);
            let sent = &calls.last().unwrap().1;
            assert!(!sent["prompt"].as_str().unwrap().is_empty());
            assert_eq!(sent.get("images").is_some(), with_image);
            if with_image {
                assert_eq!(sent["images"], json!([{ "image_url": "data:image/png;base64,AAAA" }]));
            }
        }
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
