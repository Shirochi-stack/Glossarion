//! Providers whose request shape is not OpenAI chat completions, ported from the
//! `_send_*` handlers of Glossarion's `unified_api_client.py`: xAI (Responses API for the
//! multi-agent models), Azure OpenAI, Vertex AI Model Garden, Cohere, AI21, Replicate, Aleph
//! Alpha, Hugging Face, DeepL and the paid Google Cloud Translate API.

use crate::adapter::{
    format_http_error, ChatMessage, CompletionRequest, CompletionResponse, ModelEntry,
    ModelProvider, OpenAiCompatibleAdapter, StreamCallback, StreamDelta,
};
use crate::adapter_google_translate_free::{
    cloud_translate_target, first_user_message, fix_google_translate_html,
    fix_google_translate_markdown, target_language,
};
use crate::manifest::{AdapterKind, ProviderManifest};
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use reqwest::{Client, RequestBuilder};
use serde_json::{json, Map, Value};
use std::time::{Duration, Instant};

pub struct ApiAdapter {
    pub(crate) manifest: ProviderManifest,
    pub(crate) client: Client,
}

/// System prompt, then the conversation, as one list.
fn all_messages(req: &CompletionRequest) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if !req.system_prompt.trim().is_empty() {
        out.push(ChatMessage {
            role: "system".into(),
            content: req.system_prompt.clone(),
        });
    }
    out.extend(req.messages.iter().cloned());
    out
}

/// Glossarion's `_format_prompt` for the prompt-style APIs (`ai21` adds a trailing `Assistant: `).
pub fn format_prompt(messages: &[ChatMessage], ai21: bool) -> String {
    let mut parts = Vec::new();
    for m in messages {
        let role = m.role.to_ascii_lowercase();
        let line = match role.as_str() {
            "system" => format!("{}: {}", if ai21 { "Instructions" } else { "System" }, m.content),
            "user" => format!("User: {}", m.content),
            "assistant" => format!("Assistant: {}", m.content),
            other => {
                let mut c = other.chars();
                let title = c
                    .next()
                    .map(|f| f.to_uppercase().collect::<String>() + c.as_str())
                    .unwrap_or_default();
                format!("{title}: {}", m.content)
            }
        };
        parts.push(line);
    }
    let mut prompt = parts.join("\n\n");
    if ai21 {
        prompt.push_str("\nAssistant: ");
    }
    prompt
}

fn is_o_series(model: &str) -> bool {
    let lc = model.to_ascii_lowercase();
    lc.starts_with("o1") || lc.starts_with("o3") || lc.starts_with("o4") || lc.starts_with("gpt-5")
}

/// DeepL target codes by language name (Glossarion's `deepl_lang_map`).
pub fn deepl_target_code(language: &str) -> &'static str {
    let lc = language.trim().to_ascii_lowercase();
    if lc.contains("traditional") {
        return "ZH";
    }
    match lc.as_str() {
        "spanish" => "ES",
        "french" => "FR",
        "german" => "DE",
        "italian" => "IT",
        "portuguese" => "PT-BR",
        "russian" => "RU",
        "arabic" => "AR",
        "hindi" => "HI",
        "chinese" | "chinese (simplified)" | "simplified chinese" => "ZH",
        "japanese" => "JA",
        "korean" => "KO",
        "turkish" => "TR",
        "vietnamese" => "VI",
        _ => "EN-US",
    }
}

/// The source language by script, from the first 100 characters (Glossarion's quick detection).
pub fn detect_source_script(text: &str) -> Option<&'static str> {
    let head: Vec<char> = text.chars().take(100).collect();
    if head.iter().any(|c| ('\u{AC00}'..='\u{D7AF}').contains(c)) {
        Some("ko")
    } else if head
        .iter()
        .any(|c| ('\u{3040}'..='\u{309F}').contains(c) || ('\u{30A0}'..='\u{30FF}').contains(c))
    {
        Some("ja")
    } else if head.iter().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(c)) {
        Some("zh")
    } else {
        None
    }
}

fn unescape_html_entities(s: &str) -> String {
    s.replace("&#39;", "'")
        .replace("&quot;", "\"")
        .replace("&#34;", "\"")
}

pub fn vertex_host_and_location(location: &str) -> (String, String) {
    let loc = if location.trim().is_empty() {
        "global".to_string()
    } else {
        location.trim().to_string()
    };
    let host = if loc == "global" {
        "aiplatform.googleapis.com".to_string()
    } else {
        format!("{loc}-aiplatform.googleapis.com")
    };
    (host, loc)
}

/// Gemini-on-Vertex request body from Glossarion messages.
pub fn vertex_gemini_body(req: &CompletionRequest) -> Value {
    let mut contents = Vec::new();
    for m in &req.messages {
        let role = if m.role.eq_ignore_ascii_case("assistant") {
            "model"
        } else {
            "user"
        };
        contents.push(json!({"role": role, "parts": [{"text": m.content}]}));
    }
    let mut gen = Map::new();
    if let Some(t) = req.temperature {
        gen.insert("temperature".into(), json!(t));
    }
    if let Some(p) = req.top_p {
        gen.insert("topP".into(), json!(p));
    }
    if let Some(m) = req.max_tokens {
        gen.insert("maxOutputTokens".into(), json!(m));
    }
    if let Some(s) = req.stop_sequences.as_ref().filter(|s| !s.is_empty()) {
        gen.insert("stopSequences".into(), json!(s));
    }
    if !req.model.to_ascii_lowercase().contains("image") {
        if let Some(thinking) = crate::adapter::gemini_thinking_config(req) {
            gen.insert("thinkingConfig".into(), thinking);
        }
    }
    let mut body = json!({ "contents": contents, "generationConfig": Value::Object(gen) });
    if !req.system_prompt.trim().is_empty() {
        body["systemInstruction"] = json!({"parts": [{"text": req.system_prompt}]});
    }
    body
}

/// Claude-on-Vertex request body (`rawPredict`).
pub fn vertex_claude_body(req: &CompletionRequest) -> Value {
    let mut msgs: Vec<Value> = Vec::new();
    for m in &req.messages {
        let role = if m.role.eq_ignore_ascii_case("assistant") {
            "assistant"
        } else {
            "user"
        };
        if let Some(last) = msgs.last_mut() {
            if last["role"] == role {
                let joined = format!("{}\n\n{}", last["content"].as_str().unwrap_or(""), m.content);
                last["content"] = json!(joined);
                continue;
            }
        }
        msgs.push(json!({"role": role, "content": m.content}));
    }
    let mut body = json!({
        "anthropic_version": "vertex-2023-10-16",
        "messages": msgs,
        "max_tokens": req.max_tokens.unwrap_or(8192),
    });
    if !req.system_prompt.trim().is_empty() {
        body["system"] = json!(req.system_prompt);
    }
    if let Some(t) = req.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(s) = req.stop_sequences.as_ref().filter(|s| !s.is_empty()) {
        body["stop_sequences"] = json!(s);
    }
    body
}

fn status_cb(on_delta: &Option<StreamCallback>, text: String) {
    if let Some(cb) = on_delta {
        cb(StreamDelta::Status(text));
    }
}

impl ApiAdapter {
    fn timeout(&self, req: &CompletionRequest, builder: RequestBuilder) -> RequestBuilder {
        match req.read_timeout_secs.filter(|&s| s > 0) {
            Some(s) => builder.timeout(Duration::from_secs(s)),
            None => builder,
        }
    }

    fn base_url(&self, req: &CompletionRequest) -> String {
        req.base_url_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| self.manifest.effective_base_url())
            .trim_end_matches('/')
            .to_string()
    }

    async fn send(&self, builder: RequestBuilder) -> Result<(Value, String)> {
        let resp = builder.send().await?;
        let status = resp.status();
        let headers = resp.headers().clone();
        let raw = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(format_http_error(status, &headers, &raw));
        }
        let val = serde_json::from_str(&raw).unwrap_or(Value::Null);
        Ok((val, raw))
    }

    fn response(&self, req: &CompletionRequest, text: String, raw: String, t0: Instant) -> CompletionResponse {
        CompletionResponse {
            text,
            raw_text: raw,
            model: req.model.clone(),
            finish_reason: Some("stop".into()),
            ttft_ms: Some(t0.elapsed().as_millis() as u64),
            ..Default::default()
        }
    }

    // ---- xAI ---------------------------------------------------------------------------------
    async fn xai(&self, req: CompletionRequest, on_delta: Option<StreamCallback>) -> Result<CompletionResponse> {
        if !req.model.to_ascii_lowercase().contains("multi-agent") {
            let inner = OpenAiCompatibleAdapter {
                manifest: self.manifest.clone(),
                client: self.client.clone(),
            };
            return inner.complete_stream(req, on_delta).await;
        }
        // Multi-agent models only exist on /v1/responses.
        let model = req.model.strip_prefix("grok/").unwrap_or(&req.model).to_string();
        let mut input = Vec::new();
        for m in req.messages.iter().filter(|m| m.role != "system") {
            input.push(json!({"role": m.role, "content": m.content}));
        }
        let mut body = json!({"model": model, "input": input});
        if !req.system_prompt.trim().is_empty() {
            body["instructions"] = json!(req.system_prompt);
        }
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(m) = req.max_tokens {
            body["max_output_tokens"] = json!(m);
        }
        let url = format!("{}/responses", self.base_url(&req));
        let t0 = Instant::now();
        status_cb(&on_delta, format!("Sending to the xAI Responses API (model={model})"));
        let b = self
            .timeout(&req, self.client.post(&url).json(&body))
            .bearer_auth(&req.api_key);
        let (val, raw) = self.send(b).await.map_err(|e| anyhow!("xAI Responses API error: {e}"))?;
        let mut text = String::new();
        for item in val.get("output").and_then(Value::as_array).into_iter().flatten() {
            if item.get("type").and_then(Value::as_str) == Some("message") {
                for block in item.get("content").and_then(Value::as_array).into_iter().flatten() {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        text.push_str(t);
                    }
                }
            } else if let Some(t) = item.get("text").and_then(Value::as_str) {
                text.push_str(t);
            }
        }
        if text.is_empty() {
            text = val.get("output_text").and_then(Value::as_str).unwrap_or("").to_string();
        }
        let mut out = self.response(&req, text.trim().to_string(), raw, t0);
        out.input_tokens = val.pointer("/usage/input_tokens").and_then(Value::as_u64);
        out.output_tokens = val.pointer("/usage/output_tokens").and_then(Value::as_u64);
        if val.get("status").and_then(Value::as_str) == Some("incomplete") {
            out.finish_reason = Some("length".into());
        }
        Ok(out)
    }

    // ---- Azure OpenAI ------------------------------------------------------------------------
    async fn azure(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let mut endpoint = req
            .base_url_override
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                std::env::var("AZURE_OPENAI_ENDPOINT")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| "https://YOUR-RESOURCE.openai.azure.com".into())
            });
        if !endpoint.starts_with("http://") && !endpoint.starts_with("https://") {
            endpoint = format!("https://{endpoint}");
        }
        let api_version = req.setting("azure_api_version", "AZURE_API_VERSION", "2024-02-01");
        let url = format!(
            "{}/openai/deployments/{}/chat/completions?api-version={}",
            endpoint.trim_end_matches('/'),
            req.model,
            api_version
        );
        let msgs: Vec<Value> = all_messages(&req)
            .iter()
            .map(|m| json!({"role": m.role, "content": m.content}))
            .collect();
        let mut body = json!({"messages": msgs});
        if let Some(t) = req.temperature.filter(|_| !is_o_series(&req.model)) {
            body["temperature"] = json!(t);
        }
        if let Some(m) = req.max_tokens {
            let key = if is_o_series(&req.model) { "max_completion_tokens" } else { "max_tokens" };
            body[key] = json!(m);
        }
        if let Some(extra) = req.extra_params.as_ref() {
            for (k, v) in extra {
                if !["model", "messages", "stream", "api_key"].contains(&k.as_str()) {
                    body[k] = v.clone();
                }
            }
        }
        let t0 = Instant::now();
        let b = self
            .timeout(&req, self.client.post(&url).json(&body))
            .header("api-key", &req.api_key);
        let (val, raw) = self.send(b).await.map_err(|e| anyhow!("Azure OpenAI error: {e}"))?;
        let text = val
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut out = self.response(&req, text, raw, t0);
        out.finish_reason = val
            .pointer("/choices/0/finish_reason")
            .and_then(Value::as_str)
            .map(String::from)
            .or(out.finish_reason);
        out.input_tokens = val.pointer("/usage/prompt_tokens").and_then(Value::as_u64);
        out.output_tokens = val.pointer("/usage/completion_tokens").and_then(Value::as_u64);
        Ok(out)
    }

    // ---- Vertex AI Model Garden ----------------------------------------------------------------
    async fn vertex(&self, req: CompletionRequest, on_delta: Option<StreamCallback>) -> Result<CompletionResponse> {
        use crate::google_auth::{access_token, credentials_path, CLOUD_PLATFORM_SCOPE};
        let setting = req.setting("google_cloud_credentials", "", "");
        let path = credentials_path(&setting).ok_or_else(|| {
            anyhow!("Google Cloud credentials not found. Set the Google Cloud credentials file in Settings.")
        })?;
        let (token, sa) = access_token(&path, CLOUD_PLATFORM_SCOPE).await?;
        if sa.project_id.trim().is_empty() {
            return Err(anyhow!("Project ID not found in the credentials file"));
        }
        let location = req.setting("vertex_ai_location", "VERTEX_AI_LOCATION", "global");
        let (host, loc) = vertex_host_and_location(&location);
        let model = req
            .model
            .strip_prefix("vertex_ai/")
            .or_else(|| req.model.strip_prefix("vertex/"))
            .unwrap_or(&req.model)
            .to_string();
        let claude = model.to_ascii_lowercase().contains("claude");
        let (publisher, method, body) = if claude {
            ("anthropic", "rawPredict", vertex_claude_body(&req))
        } else {
            ("google", "generateContent", vertex_gemini_body(&req))
        };
        let url = format!(
            "https://{host}/v1/projects/{}/locations/{loc}/publishers/{publisher}/models/{model}:{method}",
            sa.project_id
        );
        status_cb(&on_delta, format!("Vertex AI request to {loc} ({model})"));
        let t0 = Instant::now();
        let vertex_error = |e: anyhow::Error| {
            let s = e.to_string();
            if s.contains("HTTP 404") {
                anyhow!("Model {model} not found in region {loc} (Claude models are typically in us-east5): {s}")
            } else if s.contains("HTTP 429") {
                anyhow!("Quota exceeded for Vertex AI model {model}; request a quota increase in Google Cloud Console: {s}")
            } else if s.contains("HTTP 403") {
                anyhow!("Permission denied for {model}: enable it in Model Garden and check the service account roles: {s}")
            } else {
                anyhow!("Vertex AI error: {s}")
            }
        };
        let b = self
            .timeout(&req, self.client.post(&url).json(&body))
            .bearer_auth(&token);
        let (val, raw) = self.send(b).await.map_err(vertex_error)?;
        if !claude {
            // Long Decode (Gemini 4) on Vertex AI: follow the continuation token across hops.
            let (long_decode, reason) = crate::long_decode::for_request(&req);
            if let (true, Some(reason)) = (long_decode, reason.as_ref()) {
                status_cb(
                    &on_delta,
                    format!("🧵 Vertex AI Long Decode on for {model}: {reason}; continuing past {} output tokens", crate::long_decode::HOP_TOKENS),
                );
            }
            let mut out = self.vertex_gemini_response(&req, &val, raw, t0);
            let mut next = crate::long_decode::next_token(
                out.finish_reason.as_deref(),
                val.pointer("/candidates/0/continuationToken").and_then(Value::as_str),
                None,
            );
            let mut body = body;
            while long_decode {
                let Some(hop_token) = next.take() else {
                    break;
                };
                body["continuationToken"] = json!(hop_token);
                let b = self
                    .timeout(&req, self.client.post(&url).json(&body))
                    .bearer_auth(&token);
                let (val, raw) = self.send(b).await.map_err(vertex_error)?;
                let hop = self.vertex_gemini_response(&req, &val, raw, t0);
                next = crate::long_decode::next_token(
                    val.pointer("/candidates/0/finishReason").and_then(Value::as_str),
                    val.pointer("/candidates/0/continuationToken").and_then(Value::as_str),
                    Some(hop_token.as_str()),
                );
                crate::long_decode::merge_hop(&mut out, hop, false);
            }
            return Ok(out);
        }
        let text: String = val
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect();
        let mut out = self.response(&req, text, raw, t0);
        out.finish_reason = val.get("stop_reason").and_then(Value::as_str).map(String::from).or(out.finish_reason);
        out.input_tokens = val.pointer("/usage/input_tokens").and_then(Value::as_u64);
        out.output_tokens = val.pointer("/usage/output_tokens").and_then(Value::as_u64);
        Ok(out)
    }

    /// The answer of one Gemini-on-Vertex `generateContent` call.
    fn vertex_gemini_response(&self, req: &CompletionRequest, val: &Value, raw: String, t0: Instant) -> CompletionResponse {
        let mut text = String::new();
        let mut thinking = String::new();
        for part in val
            .pointer("/candidates/0/content/parts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(t) = part.get("text").and_then(Value::as_str) {
                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    thinking.push_str(t);
                } else {
                    text.push_str(t);
                }
            }
        }
        let mut out = self.response(req, text, raw, t0);
        out.thinking_text = thinking;
        out.finish_reason = val
            .pointer("/candidates/0/finishReason")
            .and_then(Value::as_str)
            .map(|f| if f == "MAX_TOKENS" { "length".to_string() } else { f.to_ascii_lowercase() })
            .or(out.finish_reason);
        out.input_tokens = val.pointer("/usageMetadata/promptTokenCount").and_then(Value::as_u64);
        out.output_tokens = val.pointer("/usageMetadata/candidatesTokenCount").and_then(Value::as_u64);
        out
    }

    // ---- Cohere --------------------------------------------------------------------------------
    async fn cohere(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let model = req.model.strip_prefix("cohere/").unwrap_or(&req.model).to_string();
        let mut history = Vec::new();
        let mut message = String::new();
        let convo: Vec<&ChatMessage> = req.messages.iter().filter(|m| m.role != "system").collect();
        for (i, m) in convo.iter().enumerate() {
            if i + 1 == convo.len() && m.role != "assistant" {
                message = m.content.clone();
            } else {
                let role = if m.role == "assistant" { "CHATBOT" } else { "USER" };
                history.push(json!({"role": role, "message": m.content}));
            }
        }
        let mut body = json!({"model": model, "message": message, "chat_history": history});
        if !req.system_prompt.trim().is_empty() {
            body["preamble"] = json!(req.system_prompt);
        }
        if let Some(m) = req.max_tokens {
            body["max_tokens"] = json!(m);
        }
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        let url = format!("{}/chat", self.base_url(&req));
        let t0 = Instant::now();
        let b = self.timeout(&req, self.client.post(&url).json(&body)).bearer_auth(&req.api_key);
        let (val, raw) = self.send(b).await.map_err(|e| anyhow!("Cohere error: {e}"))?;
        let text = val.get("text").and_then(Value::as_str).unwrap_or("").to_string();
        let mut out = self.response(&req, text, raw, t0);
        out.input_tokens = val.pointer("/meta/tokens/input_tokens").and_then(Value::as_u64);
        out.output_tokens = val.pointer("/meta/tokens/output_tokens").and_then(Value::as_u64);
        Ok(out)
    }

    // ---- AI21 ----------------------------------------------------------------------------------
    async fn ai21(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let t0 = Instant::now();
        if req.model.to_ascii_lowercase().starts_with("jamba") {
            // Jamba is a chat model with an OpenAI-style endpoint.
            let msgs: Vec<Value> = all_messages(&req)
                .iter()
                .map(|m| json!({"role": m.role, "content": m.content}))
                .collect();
            let mut body = json!({"model": req.model, "messages": msgs});
            if let Some(m) = req.max_tokens {
                body["max_tokens"] = json!(m);
            }
            if let Some(t) = req.temperature {
                body["temperature"] = json!(t);
            }
            let url = format!("{}/chat/completions", self.base_url(&req));
            let b = self.timeout(&req, self.client.post(&url).json(&body)).bearer_auth(&req.api_key);
            let (val, raw) = self.send(b).await.map_err(|e| anyhow!("AI21 error: {e}"))?;
            let text = val
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            return Ok(self.response(&req, text, raw, t0));
        }
        let prompt = format_prompt(&all_messages(&req), true);
        let mut body = json!({"prompt": prompt, "maxTokens": req.max_tokens.unwrap_or(2048)});
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        let url = format!("{}/{}/complete", self.base_url(&req), req.model);
        let b = self.timeout(&req, self.client.post(&url).json(&body)).bearer_auth(&req.api_key);
        let (val, raw) = self.send(b).await.map_err(|e| anyhow!("AI21 error: {e}"))?;
        let text = val
            .pointer("/completions/0/data/text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        Ok(self.response(&req, text, raw, t0))
    }

    // ---- Replicate -----------------------------------------------------------------------------
    async fn replicate(&self, req: CompletionRequest, on_delta: Option<StreamCallback>) -> Result<CompletionResponse> {
        let key = if req.api_key.trim().is_empty() {
            req.setting("replicate_api_key", "REPLICATE_API_TOKEN", "")
        } else {
            req.api_key.clone()
        };
        if key.is_empty() {
            return Err(anyhow!("Replicate needs an API token (Settings, Replicate API key)."));
        }
        let prompt = format_prompt(&all_messages(&req), false);
        let mut input = Map::new();
        input.insert("prompt".into(), json!(prompt));
        if let Some(m) = req.max_tokens {
            input.insert("max_tokens".into(), json!(m));
        }
        if let Some(t) = req.temperature {
            input.insert("temperature".into(), json!(t));
        }
        let base = self.base_url(&req);
        // `owner/name` models have their own endpoint; a bare 64-character id is a version.
        let (url, body) = if req.model.contains('/') {
            (
                format!("{base}/models/{}/predictions", req.model),
                json!({"input": Value::Object(input)}),
            )
        } else {
            (
                format!("{base}/predictions"),
                json!({"version": req.model, "input": Value::Object(input)}),
            )
        };
        let t0 = Instant::now();
        let b = self
            .client
            .post(&url)
            .json(&body)
            .header("Authorization", format!("Token {key}"));
        let (prediction, _) = self.send(b).await.map_err(|e| anyhow!("Replicate error: {e}"))?;
        let id = prediction
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("Replicate returned no prediction id"))?
            .to_string();
        let poll_url = prediction
            .pointer("/urls/get")
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or_else(|| format!("{base}/predictions/{id}"));
        status_cb(&on_delta, format!("Replicate prediction {id} started"));
        let deadline = Instant::now() + Duration::from_secs(req.read_timeout_secs.unwrap_or(600).max(60));
        loop {
            let b = self
                .client
                .get(&poll_url)
                .header("Authorization", format!("Token {key}"));
            let (result, raw) = self.send(b).await.map_err(|e| anyhow!("Replicate polling error: {e}"))?;
            match result.get("status").and_then(Value::as_str).unwrap_or("") {
                "succeeded" => {
                    let text = match result.get("output") {
                        Some(Value::Array(parts)) => parts.iter().filter_map(Value::as_str).collect::<String>(),
                        Some(Value::String(s)) => s.clone(),
                        _ => String::new(),
                    };
                    return Ok(self.response(&req, text, raw, t0));
                }
                "failed" | "canceled" => {
                    let why = result.get("error").and_then(Value::as_str).unwrap_or("no reason given");
                    return Err(anyhow!("Replicate prediction failed: {why}"));
                }
                _ => {}
            }
            if Instant::now() > deadline {
                return Err(anyhow!("Replicate prediction timed out"));
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }

    // ---- Aleph Alpha ---------------------------------------------------------------------------
    async fn alephalpha(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let prompt = format_prompt(&all_messages(&req), false);
        let mut body = json!({
            "model": req.model,
            "prompt": prompt,
            "maximum_tokens": req.max_tokens.unwrap_or(2048),
        });
        if let Some(t) = req.temperature {
            body["temperature"] = json!(t);
        }
        let url = format!("{}/complete", self.base_url(&req));
        let t0 = Instant::now();
        let b = self.timeout(&req, self.client.post(&url).json(&body)).bearer_auth(&req.api_key);
        let (val, raw) = self.send(b).await.map_err(|e| anyhow!("Aleph Alpha error: {e}"))?;
        let text = val
            .pointer("/completions/0/completion")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        Ok(self.response(&req, text, raw, t0))
    }

    // ---- Hugging Face Inference ----------------------------------------------------------------
    async fn huggingface(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let prompt = format_prompt(&all_messages(&req), false);
        let mut params = json!({"max_new_tokens": req.max_tokens.unwrap_or(2048), "return_full_text": false});
        if let Some(t) = req.temperature {
            params["temperature"] = json!(t);
        }
        let body = json!({"inputs": prompt, "parameters": params});
        let url = format!("{}/{}", self.base_url(&req), req.model);
        let t0 = Instant::now();
        let b = self.timeout(&req, self.client.post(&url).json(&body)).bearer_auth(&req.api_key);
        let (val, raw) = self.send(b).await.map_err(|e| anyhow!("HuggingFace error: {e}"))?;
        let text = val
            .get(0)
            .and_then(|v| v.get("generated_text"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        Ok(self.response(&req, text, raw, t0))
    }

    // ---- DeepL ---------------------------------------------------------------------------------
    async fn deepl(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        let key = if req.api_key.trim().is_empty() || req.api_key == "dummy" {
            std::env::var("DEEPL_API_KEY").unwrap_or_default()
        } else {
            req.api_key.clone()
        };
        if key.trim().is_empty() {
            return Err(anyhow!("DeepL API key not found. Add a DeepL key in the key pool."));
        }
        let text = first_user_message(&req.messages)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| anyhow!("No text to translate found in messages"))?
            .to_string();
        let base = match req.base_url_override.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(b) => b.trim_end_matches('/').to_string(),
            None if key.ends_with(":fx") => "https://api-free.deepl.com/v2".to_string(),
            None => self.manifest.effective_base_url(),
        };
        let mut body = json!({
            "text": [text],
            "target_lang": deepl_target_code(target_language(&req.system_prompt)),
            "preserve_formatting": true,
        });
        if let Some(src) = detect_source_script(&text) {
            body["source_lang"] = json!(src.to_ascii_uppercase());
        }
        if text.contains('<') {
            body["tag_handling"] = json!("html");
        }
        let t0 = Instant::now();
        let b = self
            .timeout(&req, self.client.post(format!("{base}/translate")).json(&body))
            .header("Authorization", format!("DeepL-Auth-Key {key}"));
        let (val, raw) = self.send(b).await.map_err(|e| anyhow!("DeepL API error: {e}"))?;
        let translated = val
            .pointer("/translations/0/text")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("DeepL returned no translation"))?
            .to_string();
        let mut out = self.response(&req, translated, raw, t0);
        out.finish_reason = Some("complete".into());
        out.input_tokens = Some(text.chars().count() as u64);
        Ok(out)
    }

    // ---- Google Cloud Translate (paid, v2) -----------------------------------------------------
    async fn google_translate(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        use crate::google_auth::{access_token, credentials_path, CLOUD_PLATFORM_SCOPE};
        let text = first_user_message(&req.messages)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| anyhow!("No text to translate found in messages"))?
            .to_string();
        // `_send_google_translate`: the target comes from the output language setting; Markdown
        // (text starting with '#') goes as plain text, other text with tags as HTML.
        let target = cloud_translate_target(&req);
        let is_markdown = text.trim().starts_with('#');
        let html = !is_markdown && text.contains('<');
        let mut body = json!({
            "q": text,
            "target": target,
            "format": if html { "html" } else { "text" },
        });
        if let Some(src) = detect_source_script(&text) {
            body["source"] = json!(src);
        }
        let url = self.base_url(&req);
        let mut builder = self.timeout(&req, self.client.post(&url).json(&body));
        if !req.api_key.trim().is_empty() {
            builder = builder.query(&[("key", req.api_key.trim())]);
        } else {
            let setting = req.setting("google_cloud_credentials", "", "");
            let path = credentials_path(&setting).ok_or_else(|| {
                anyhow!(
                    "Google Cloud credentials not found. Set the Google Cloud credentials file in Settings \
                     (the same service account works for Vision and Translate), or add an API key."
                )
            })?;
            let (token, _) = access_token(&path, CLOUD_PLATFORM_SCOPE).await?;
            builder = builder.bearer_auth(token);
        }
        let t0 = Instant::now();
        let (val, raw) = self.send(builder).await.map_err(|e| anyhow!("Google Translate error: {e}"))?;
        let mut translated = val
            .pointer("/data/translations/0/translatedText")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("Google Translate returned no translation"))?
            .to_string();
        if html {
            translated = unescape_html_entities(&translated);
        }
        // Literal escapes become real line breaks and tabs, then the structure repairs.
        if translated.contains("\\n") {
            translated = translated.replace("\\n", "\n");
        }
        if translated.contains("\\r") {
            translated = translated.replace("\\r", "\r");
        }
        if translated.contains("\\t") {
            translated = translated.replace("\\t", "\t");
        }
        if is_markdown {
            translated = fix_google_translate_markdown(&translated);
        }
        if html {
            translated = fix_google_translate_html(&translated);
        }
        let mut out = self.response(&req, translated, raw, t0);
        out.finish_reason = Some("complete".into());
        Ok(out)
    }
}

#[async_trait]
impl ModelProvider for ApiAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let out = match self.manifest.adapter {
            AdapterKind::Xai => self.xai(req, on_delta.clone()).await,
            AdapterKind::Azure => self.azure(req).await,
            AdapterKind::Vertex => self.vertex(req, on_delta.clone()).await,
            AdapterKind::Cohere => self.cohere(req).await,
            AdapterKind::Ai21 => self.ai21(req).await,
            AdapterKind::Replicate => self.replicate(req, on_delta.clone()).await,
            AdapterKind::AlephAlpha => self.alephalpha(req).await,
            AdapterKind::HuggingFace => self.huggingface(req).await,
            AdapterKind::DeepL => self.deepl(req).await,
            AdapterKind::GoogleTranslate => self.google_translate(req).await,
            _ => Err(anyhow!("{} is not an API adapter", self.manifest.id)),
        }?;
        // These APIs answer in one piece: hand the text to the live view when asked.
        if !out.was_streamed {
            if let Some(cb) = on_delta.as_ref() {
                if !out.thinking_text.is_empty() {
                    cb(StreamDelta::Thinking(out.thinking_text.clone()));
                }
                if !out.text.is_empty() {
                    cb(StreamDelta::Content(out.text.clone()));
                }
            }
        }
        Ok(out)
    }

    async fn list_models(
        &self,
        api_key: &str,
        base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        // xAI lists its models over the OpenAI-style endpoint.
        if self.manifest.adapter == AdapterKind::Xai {
            let inner = OpenAiCompatibleAdapter {
                manifest: self.manifest.clone(),
                client: self.client.clone(),
            };
            return inner.list_models(api_key, base_url_override).await;
        }
        Ok(self
            .manifest
            .default_models
            .iter()
            .map(|id| ModelEntry {
                id: format!("{}/{}", self.manifest.id, id),
                provider: self.manifest.id.clone(),
                polled: false,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
        }
    }

    #[test]
    fn prompt_style_matches_glossarion() {
        let m = vec![msg("system", "be brief"), msg("user", "hi"), msg("assistant", "yo")];
        assert_eq!(
            format_prompt(&m, false),
            "System: be brief\n\nUser: hi\n\nAssistant: yo"
        );
        assert_eq!(
            format_prompt(&m, true),
            "Instructions: be brief\n\nUser: hi\n\nAssistant: yo\nAssistant: "
        );
    }

    #[test]
    fn deepl_codes_and_script_detection() {
        assert_eq!(deepl_target_code("English"), "EN-US");
        assert_eq!(deepl_target_code("Portuguese"), "PT-BR");
        assert_eq!(deepl_target_code("Traditional Chinese"), "ZH");
        assert_eq!(detect_source_script("안녕하세요"), Some("ko"));
        assert_eq!(detect_source_script("こんにちは"), Some("ja"));
        assert_eq!(detect_source_script("你好"), Some("zh"));
        assert_eq!(detect_source_script("hello"), None);
    }

    #[test]
    fn vertex_hosts_follow_the_location() {
        assert_eq!(
            vertex_host_and_location("global"),
            ("aiplatform.googleapis.com".to_string(), "global".to_string())
        );
        assert_eq!(
            vertex_host_and_location("us-east5"),
            ("us-east5-aiplatform.googleapis.com".to_string(), "us-east5".to_string())
        );
        assert_eq!(vertex_host_and_location("").1, "global");
    }

    #[test]
    fn vertex_claude_body_merges_same_role_turns() {
        let req = CompletionRequest {
            system_prompt: "sys".into(),
            messages: vec![msg("user", "a"), msg("user", "b"), msg("assistant", "c")],
            max_tokens: Some(100),
            ..Default::default()
        };
        let body = vertex_claude_body(&req);
        assert_eq!(body["anthropic_version"], "vertex-2023-10-16");
        assert_eq!(body["system"], "sys");
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        assert_eq!(body["messages"][0]["content"], "a\n\nb");
    }

    #[test]
    fn vertex_gemini_body_uses_system_instruction() {
        let req = CompletionRequest {
            system_prompt: "sys".into(),
            messages: vec![msg("user", "a"), msg("assistant", "b")],
            temperature: Some(0.3),
            max_tokens: Some(50),
            ..Default::default()
        };
        let body = vertex_gemini_body(&req);
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "sys");
        assert_eq!(body["contents"][1]["role"], "model");
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 50);
        assert!(body["generationConfig"].get("thinkingConfig").is_none());
    }

    #[test]
    fn vertex_gemini_body_sends_the_thinking_level() {
        let mut req = CompletionRequest {
            model: "gemini-helium".into(),
            messages: vec![msg("user", "a")],
            reasoning_effort: Some("xhigh".into()),
            ..Default::default()
        };
        assert_eq!(vertex_gemini_body(&req)["generationConfig"]["thinkingConfig"]["thinkingLevel"], "XHIGH");
        req.model = "gemini-3-pro-image-preview".into();
        assert!(vertex_gemini_body(&req)["generationConfig"].get("thinkingConfig").is_none());
    }

    #[test]
    fn settings_override_the_environment() {
        let mut req = CompletionRequest::default();
        req.provider_settings
            .insert("azure_api_version".into(), "2025-01-01".into());
        assert_eq!(req.setting("azure_api_version", "", "2024-02-01"), "2025-01-01");
        assert_eq!(req.setting("missing", "", "fallback"), "fallback");
    }
}
