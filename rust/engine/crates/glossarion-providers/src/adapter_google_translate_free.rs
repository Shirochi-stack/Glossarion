use crate::adapter::{
    ChatMessage, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, StreamCallback,
    StreamDelta,
};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde_json::Value;
use std::time::{Duration, Instant};

pub struct GoogleTranslateFreeAdapter {
    pub(crate) manifest: ProviderManifest,
    pub(crate) client: Client,
}

pub(crate) fn target_language(system_prompt: &str) -> &str {
    let lower = system_prompt.to_ascii_lowercase();
    let Some(start) = lower.find(" into ") else {
        return "en";
    };
    let target = system_prompt[start + 6..].trim_start();
    let target = target
        .strip_prefix("natural ")
        .or_else(|| target.strip_prefix("Natural "))
        .unwrap_or(target);
    let end = target
        .find(|c: char| c == '.' || c == ',' || c == '\n')
        .unwrap_or(target.len());
    let target = target[..end]
        .split(" while ")
        .next()
        .unwrap_or_default()
        .trim();
    if target.is_empty() {
        "en"
    } else {
        target
    }
}

pub fn google_language_code(language: &str) -> String {
    let normalized = language.trim().to_ascii_lowercase().replace('_', "-");
    match normalized.as_str() {
        "english" => "en".into(),
        "spanish" => "es".into(),
        "french" => "fr".into(),
        "german" => "de".into(),
        "italian" => "it".into(),
        "portuguese" => "pt".into(),
        "russian" => "ru".into(),
        "arabic" => "ar".into(),
        "hindi" => "hi".into(),
        "japanese" => "ja".into(),
        "korean" => "ko".into(),
        "chinese" | "chinese simplified" | "simplified chinese" => "zh-CN".into(),
        "chinese traditional" | "traditional chinese" => "zh-TW".into(),
        code if (2..=3).contains(&code.len()) && code.bytes().all(|b| b.is_ascii_alphabetic()) => {
            code.to_string()
        }
        code if code.len() == 5 && code.as_bytes()[2] == b'-' => {
            format!("{}-{}", &code[..2], code[3..].to_ascii_uppercase())
        }
        _ => "en".into(),
    }
}

pub(crate) fn first_user_message(messages: &[ChatMessage]) -> Option<&str> {
    messages
        .iter()
        .find(|message| message.role.eq_ignore_ascii_case("user"))
        .map(|message| message.content.as_str())
}

fn extract_translation(data: &Value) -> String {
    data.get(0)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|part| part.get(0).and_then(Value::as_str))
        .collect()
}

/// The free Google Translate endpoint (`translate_a/single`, `client=gtx`).
pub const GOOGLE_TRANSLATE_FREE_URL: &str = "https://translate.googleapis.com/translate_a/single";

/// Translate `text` with the free Google Translate endpoint (what deep_translator's
/// `GoogleTranslator` calls). `source` and `target` are language names or codes; "auto" detects
/// the source language. Used by the QA Scanner's silent truncation check.
pub async fn translate_text(client: &Client, text: &str, source: &str, target: &str) -> Result<String> {
    let sl = if source.trim().is_empty() || source.trim().eq_ignore_ascii_case("auto") {
        "auto".to_string()
    } else {
        google_language_code(source)
    };
    let tl = google_language_code(target);
    let response = client
        .get(GOOGLE_TRANSLATE_FREE_URL)
        .timeout(Duration::from_secs(30))
        .query(&[("client", "gtx"), ("sl", sl.as_str()), ("tl", tl.as_str()), ("dt", "t"), ("q", text)])
        .send()
        .await?;
    let status = response.status();
    let body = response.text().await?;
    if !status.is_success() {
        return Err(anyhow!("Google Translate request failed ({status}): {body}"));
    }
    let data: Value = serde_json::from_str(&body)
        .map_err(|error| anyhow!("Google Translate returned invalid JSON: {error}"))?;
    Ok(extract_translation(&data))
}

impl GoogleTranslateFreeAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let Some(text) = first_user_message(&req.messages) else {
            return Ok(CompletionResponse {
                model: req.model,
                finish_reason: Some("complete".into()),
                ..Default::default()
            });
        };
        if text.is_empty() {
            return Ok(CompletionResponse {
                model: req.model,
                finish_reason: Some("complete".into()),
                ..Default::default()
            });
        }

        let target = google_language_code(target_language(&req.system_prompt));
        let endpoint = req
            .base_url_override
            .as_deref()
            .filter(|url| !url.trim().is_empty())
            .unwrap_or(&self.manifest.base_url);
        let t0 = Instant::now();
        let response = self
            .client
            .get(endpoint)
            .timeout(Duration::from_secs(
                req.read_timeout_secs.unwrap_or(30).clamp(10, 120),
            ))
            .query(&[
                ("client", "gtx"),
                ("sl", "auto"),
                ("tl", target.as_str()),
                ("dt", "t"),
                ("q", text),
            ])
            .send()
            .await?;
        let header_wait = t0.elapsed().as_secs_f64();
        let status = response.status();
        if let Some(cb) = on_delta.as_ref() {
            cb(StreamDelta::Status(format!(
                "🌐 HTTP Request: GET {endpoint} \"HTTP/1.1 {} {}\" ({header_wait:.1}s, tl={target})",
                status.as_u16(),
                status.canonical_reason().unwrap_or("")
            )));
        }
        let body = response.text().await?;
        if !status.is_success() {
            return Err(anyhow!(
                "Google Translate Free request failed ({status}): {body}"
            ));
        }
        let data: Value = serde_json::from_str(&body)
            .map_err(|error| anyhow!("Google Translate Free returned invalid JSON: {error}"))?;
        let translated = extract_translation(&data);
        if translated.is_empty() {
            return Err(anyhow!("Google Translate Free returned no translated text"));
        }
        Ok(CompletionResponse {
            text: translated,
            raw_text: body,
            model: req.model,
            finish_reason: Some("complete".into()),
            ttft_ms: Some(t0.elapsed().as_millis() as u64),
            was_streamed: false,
            ..Default::default()
        })
    }
}

#[async_trait]
impl ModelProvider for GoogleTranslateFreeAdapter {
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
            .map(|id| ModelEntry {
                id: id.clone(),
                provider: self.manifest.id.clone(),
                polled: false,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_language_is_taken_from_translation_prompt() {
        assert_eq!(
            target_language("Translate faithfully into natural Spanish while preserving HTML."),
            "Spanish"
        );
        assert_eq!(
            google_language_code(target_language("Translate into Japanese.")),
            "ja"
        );
        assert_eq!(google_language_code("zh-tw"), "zh-TW");
        assert_eq!(google_language_code("unknown language"), "en");
    }

    #[test]
    fn only_first_user_message_is_translated() {
        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: "ignore".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "first".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "second".into(),
            },
        ];
        assert_eq!(first_user_message(&messages), Some("first"));
    }

    #[test]
    fn joins_google_translation_segments() {
        let data = serde_json::json!([[["Hello", "Hola", null, null], [" world", " mundo"]]]);
        assert_eq!(extract_translation(&data), "Hello world");
    }
}
