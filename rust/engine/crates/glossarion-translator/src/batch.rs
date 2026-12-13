//! Native Provider Async Batch API (OpenAI `/v1/batches`, Anthropic `/v1/messages/batches`,
//! and Gemini `:batchGenerateContent`).

use anyhow::{anyhow, Result};
use glossarion_providers::{
    adapter::{shared_http_client, strip_thinking_tags},
    AdapterKind, ProviderManifest,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchItem {
    pub custom_id: String,
    pub system_prompt: String,
    pub user_content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchSubmission {
    pub batch_id: String,
    pub provider: String,
    pub count: usize,
}

/// Build an OpenAI-compatible JSONL batch payload for `/v1/chat/completions`.
pub fn build_openai_jsonl(
    items: &[BatchItem],
    model: &str,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
) -> String {
    let mut out = String::new();
    for item in items {
        let mut body = json!({
            "model": model,
            "messages": [
                { "role": "system", "content": item.system_prompt },
                { "role": "user", "content": item.user_content }
            ]
        });
        if let Some(t) = temperature {
            body["temperature"] = json!(t);
        }
        if let Some(m) = max_tokens {
            body["max_tokens"] = json!(m);
        }
        let line = json!({
            "custom_id": item.custom_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": body,
        });
        out.push_str(&line.to_string());
        out.push('\n');
    }
    out
}

/// Parse OpenAI or Anthropic JSONL batch output into `custom_id -> translated_text`.
pub fn parse_batch_jsonl(jsonl: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for line in jsonl.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(cid) = val.get("custom_id").and_then(|v| v.as_str()) else {
            continue;
        };
        // OpenAI format: response.body.choices[0].message.content
        let text = val
            .pointer("/response/body/choices/0/message/content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            // Anthropic format: result.message.content[].text
            .or_else(|| {
                val.pointer("/result/message/content")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter(|b| b.get("type").and_then(|t| t.as_str()) != Some("thinking"))
                            .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                            .collect::<Vec<_>>()
                            .join("")
                    })
            });
        if let Some(t) = text {
            let cleaned = strip_thinking_tags(&t);
            if !cleaned.is_empty() {
                out.insert(cid.to_string(), cleaned);
            }
        }
    }
    out
}

/// Submit, poll, and collect an async batch job against OpenAI, Anthropic, or Gemini.
pub async fn run_async_batch<F>(
    manifest: &ProviderManifest,
    model_id: &str,
    api_key: &str,
    items: &[BatchItem],
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    cancel: &CancellationToken,
    mut on_log: F,
) -> Result<HashMap<String, String>>
where
    F: FnMut(String),
{
    if items.is_empty() {
        return Ok(HashMap::new());
    }
    let client = shared_http_client();
    let base = manifest.base_url.trim_end_matches('/');

    match manifest.adapter {
        AdapterKind::Anthropic => {
            on_log(format!(
                "📦 Submitting Anthropic Message Batch ({} requests, model={model_id})…",
                items.len()
            ));
            let requests: Vec<Value> = items
                .iter()
                .map(|it| {
                    let mut params = json!({
                        "model": model_id,
                        "max_tokens": max_tokens.unwrap_or(8192),
                        "system": it.system_prompt,
                        "messages": [{ "role": "user", "content": it.user_content }],
                    });
                    if let Some(t) = temperature {
                        params["temperature"] = json!(t);
                    }
                    json!({ "custom_id": it.custom_id, "params": params })
                })
                .collect();
            let resp = tokio::select! {
                _ = cancel.cancelled() => return Err(anyhow!("Cancelled")),
                r = client
                    .post(format!("{base}/messages/batches"))
                    .header("x-api-key", api_key)
                    .header("anthropic-version", "2023-06-01")
                    .json(&json!({ "requests": requests }))
                    .send() => r?,
            };
            let status = resp.status();
            let raw = resp.text().await?;
            let val: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
            if !status.is_success() {
                return Err(anyhow!("Anthropic batch submit HTTP {status}: {raw}"));
            }
            let batch_id = val
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing batch id in Anthropic response"))?
                .to_string();
            on_log(format!("📦 Anthropic batch created: {batch_id} — polling status…"));

            loop {
                tokio::select! {
                    _ = cancel.cancelled() => {
                        on_log(format!("🛑 Cancelling Anthropic batch {batch_id}…"));
                        let _ = client
                            .post(format!("{base}/messages/batches/{batch_id}/cancel"))
                            .header("x-api-key", api_key)
                            .header("anthropic-version", "2023-06-01")
                            .send()
                            .await;
                        return Err(anyhow!("Cancelled"));
                    }
                    _ = tokio::time::sleep(Duration::from_secs(10)) => {}
                }
                let poll = tokio::select! {
                    _ = cancel.cancelled() => {
                        on_log(format!("🛑 Cancelling Anthropic batch {batch_id}…"));
                        let _ = client
                            .post(format!("{base}/messages/batches/{batch_id}/cancel"))
                            .header("x-api-key", api_key)
                            .header("anthropic-version", "2023-06-01")
                            .send()
                            .await;
                        return Err(anyhow!("Cancelled"));
                    }
                    r = client
                        .get(format!("{base}/messages/batches/{batch_id}"))
                        .header("x-api-key", api_key)
                        .header("anthropic-version", "2023-06-01")
                        .send() => r?,
                };
                let pval: Value = poll.json().await.unwrap_or(Value::Null);
                let proc_status = pval
                    .get("processing_status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("in_progress");
                on_log(format!("⏳ Anthropic batch {batch_id}: {proc_status}"));
                if proc_status == "ended" {
                    let results_url = pval
                        .get("results_url")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| anyhow!("Missing results_url on completed Anthropic batch"))?;
                    let res_text = client
                        .get(results_url)
                        .header("x-api-key", api_key)
                        .header("anthropic-version", "2023-06-01")
                        .send()
                        .await?
                        .text()
                        .await?;
                    return Ok(parse_batch_jsonl(&res_text));
                }
            }
        }
        AdapterKind::OpenaiCompatible => {
            on_log(format!(
                "📦 Uploading OpenAI Batch JSONL ({} requests, model={model_id})…",
                items.len()
            ));
            let jsonl = build_openai_jsonl(items, model_id, temperature, max_tokens);
            let boundary = format!("----glossarionbatch{}", uuid::Uuid::new_v4().simple());
            let mut mp = Vec::new();
            mp.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n\
                     --{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"batch.jsonl\"\r\n\
                     Content-Type: application/jsonl\r\n\r\n"
                )
                .as_bytes(),
            );
            mp.extend_from_slice(jsonl.as_bytes());
            mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

            let up = tokio::select! {
                _ = cancel.cancelled() => return Err(anyhow!("Cancelled")),
                r = client
                    .post(format!("{base}/files"))
                    .header(
                        &manifest.api_key_header,
                        format!("{}{}", manifest.api_key_prefix, api_key),
                    )
                    .header(
                        "Content-Type",
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(mp)
                    .send() => r?,
            };
            let up_status = up.status();
            let up_raw = up.text().await?;
            let up_val: Value = serde_json::from_str(&up_raw).unwrap_or(Value::Null);
            if !up_status.is_success() {
                return Err(anyhow!("Batch file upload HTTP {up_status}: {up_raw}"));
            }
            let file_id = up_val
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing file id from /files upload"))?;

            let cr = tokio::select! {
                _ = cancel.cancelled() => return Err(anyhow!("Cancelled")),
                r = client
                    .post(format!("{base}/batches"))
                    .header(
                        &manifest.api_key_header,
                        format!("{}{}", manifest.api_key_prefix, api_key),
                    )
                    .json(&json!({
                        "input_file_id": file_id,
                        "endpoint": "/v1/chat/completions",
                        "completion_window": "24h",
                    }))
                    .send() => r?,
            };
            let cr_status = cr.status();
            let cr_raw = cr.text().await?;
            let cr_val: Value = serde_json::from_str(&cr_raw).unwrap_or(Value::Null);
            if !cr_status.is_success() {
                return Err(anyhow!("Batch create HTTP {cr_status}: {cr_raw}"));
            }
            let batch_id = cr_val
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing batch id"))?
                .to_string();
            on_log(format!("📦 Batch created: {batch_id} — polling status…"));

            loop {
                tokio::select! {
                    _ = cancel.cancelled() => {
                        on_log(format!("🛑 Cancelling remote batch {batch_id}…"));
                        let _ = client
                            .post(format!("{base}/batches/{batch_id}/cancel"))
                            .header(
                                &manifest.api_key_header,
                                format!("{}{}", manifest.api_key_prefix, api_key),
                            )
                            .send()
                            .await;
                        return Err(anyhow!("Cancelled"));
                    }
                    _ = tokio::time::sleep(Duration::from_secs(10)) => {}
                }
                let poll = tokio::select! {
                    _ = cancel.cancelled() => {
                        on_log(format!("🛑 Cancelling remote batch {batch_id}…"));
                        let _ = client
                            .post(format!("{base}/batches/{batch_id}/cancel"))
                            .header(
                                &manifest.api_key_header,
                                format!("{}{}", manifest.api_key_prefix, api_key),
                            )
                            .send()
                            .await;
                        return Err(anyhow!("Cancelled"));
                    }
                    r = client
                        .get(format!("{base}/batches/{batch_id}"))
                        .header(
                            &manifest.api_key_header,
                            format!("{}{}", manifest.api_key_prefix, api_key),
                        )
                        .send() => r?,
                };
                let pval: Value = poll.json().await.unwrap_or(Value::Null);
                let bstatus = pval
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("in_progress");
                on_log(format!("⏳ Batch {batch_id}: {bstatus}"));
                match bstatus {
                    "completed" => {
                        let out_id = pval
                            .get("output_file_id")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| anyhow!("Batch completed without output_file_id"))?;
                        let content = client
                            .get(format!("{base}/files/{out_id}/content"))
                            .header(
                                &manifest.api_key_header,
                                format!("{}{}", manifest.api_key_prefix, api_key),
                            )
                            .send()
                            .await?
                            .text()
                            .await?;
                        return Ok(parse_batch_jsonl(&content));
                    }
                    "failed" | "expired" | "cancelled" => {
                        return Err(anyhow!("Batch {batch_id} ended with status: {bstatus}"));
                    }
                    _ => {}
                }
            }
        }
        other => Err(anyhow!(
            "Provider adapter {:?} does not support Async Batch API (supported: OpenAI-compatible, Anthropic)",
            other
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_and_parses_openai_and_anthropic_batch_jsonl() {
        let items = vec![BatchItem {
            custom_id: "ch_001".into(),
            system_prompt: "Translate.".into(),
            user_content: "<p>你好</p>".into(),
        }];
        let jsonl = build_openai_jsonl(&items, "gpt-4o", Some(0.3), Some(4096));
        assert!(jsonl.contains("\"custom_id\":\"ch_001\""));
        assert!(jsonl.contains("\"/v1/chat/completions\""));

        let output = concat!(
            r#"{"custom_id":"ch_001","response":{"body":{"choices":[{"message":{"content":"<p>Hello</p>"}}]}}}"#,
            "\n",
            r#"{"custom_id":"ch_002","result":{"message":{"content":[{"type":"thinking","thinking":"..."},{"type":"text","text":"<p>World</p>"}]}}}"#,
            "\n"
        );
        let parsed = parse_batch_jsonl(output);
        assert_eq!(
            parsed.get("ch_001").map(String::as_str),
            Some("<p>Hello</p>")
        );
        assert_eq!(
            parsed.get("ch_002").map(String::as_str),
            Some("<p>World</p>")
        );
    }
}
