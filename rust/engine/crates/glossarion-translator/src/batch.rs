//! Native Provider Async Batch API: OpenAI `/v1/batches`, Groq (the same API under
//! `api.groq.com/openai/v1`), Mistral `/v1/batch/jobs` and Anthropic `/v1/messages/batches`.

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

/// Which batch API a provider speaks (`async_batch_core.get_provider_from_model`'s providers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchApi {
    Anthropic,
    /// OpenAI `/v1/files` + `/v1/batches`.
    OpenAi,
    /// Groq: the OpenAI batch API under `https://api.groq.com/openai/v1`.
    Groq,
    /// Mistral: `/v1/files` + `/v1/batch/jobs`.
    Mistral,
    Unsupported,
}

pub fn batch_api(manifest: &ProviderManifest) -> BatchApi {
    let id = manifest.id.to_ascii_lowercase();
    let base = manifest.base_url.to_ascii_lowercase();
    match manifest.adapter {
        AdapterKind::Anthropic => BatchApi::Anthropic,
        AdapterKind::OpenaiCompatible if id == "mistral" || base.contains("api.mistral.ai") => {
            BatchApi::Mistral
        }
        AdapterKind::OpenaiCompatible if id == "groq" || base.contains("api.groq.com") => {
            BatchApi::Groq
        }
        AdapterKind::OpenaiCompatible => BatchApi::OpenAi,
        _ => BatchApi::Unsupported,
    }
}

/// Mistral batch input JSONL. Each line carries what `_prepare_mistral_batch` puts in a request
/// (`custom_id`, the messages, `temperature`, `max_tokens`) in the shape Mistral's batch files
/// take: `{"custom_id", "body": {...}}`; the model goes on the job.
pub fn build_mistral_jsonl(
    items: &[BatchItem],
    temperature: Option<f32>,
    max_tokens: Option<u32>,
) -> String {
    let mut out = String::new();
    for item in items {
        let mut body = json!({
            "messages": [
                { "role": "system", "content": item.system_prompt },
                { "role": "user", "content": item.user_content }
            ],
            "temperature": temperature.unwrap_or(0.3),
            "max_tokens": max_tokens.unwrap_or(65536),
        });
        if item.system_prompt.trim().is_empty() {
            body["messages"] = json!([{ "role": "user", "content": item.user_content }]);
        }
        out.push_str(&json!({ "custom_id": item.custom_id, "body": body }).to_string());
        out.push('\n');
    }
    out
}

/// `POST https://api.mistral.ai/v1/batch/jobs` body for an uploaded input file.
pub fn mistral_job_body(file_id: &str, model: &str) -> Value {
    json!({
        "input_files": [file_id],
        "model": model,
        "endpoint": "/v1/chat/completions",
    })
}

#[derive(Debug, PartialEq)]
enum MistralState {
    Running(String),
    Succeeded(String),
    Ended(String),
}

/// Mistral job status: QUEUED / RUNNING / CANCELLATION_REQUESTED run on; SUCCESS hands over
/// `output_file`; FAILED / TIMEOUT_EXCEEDED / CANCELLED end the job.
fn mistral_job_state(job: &Value) -> MistralState {
    let status = job
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("QUEUED")
        .to_string();
    match status.as_str() {
        "SUCCESS" => match job.get("output_file").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            Some(file) => MistralState::Succeeded(file.to_string()),
            None => MistralState::Ended(format!(
                "SUCCESS without an output file ({} of {} requests failed)",
                job.get("failed_requests").and_then(Value::as_u64).unwrap_or(0),
                job.get("total_requests").and_then(Value::as_u64).unwrap_or(0)
            )),
        },
        "FAILED" | "TIMEOUT_EXCEEDED" | "CANCELLED" => MistralState::Ended(status),
        _ => MistralState::Running(status),
    }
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

/// `async_poll_interval`: seconds between status checks (the Async Processing dialog's spin box, 10-600,
/// default 60; `async_batch_core._async_poll_interval`).
pub const DEFAULT_POLL_INTERVAL_SECS: u64 = 60;

pub fn poll_interval_secs(raw: Option<&Value>) -> u64 {
    let n = match raw {
        Some(Value::Number(n)) => n.as_f64().map(|f| f.trunc() as i64),
        Some(Value::String(s)) => s.trim().parse::<i64>().ok(),
        Some(Value::Bool(b)) => Some(*b as i64),
        _ => None,
    };
    n.unwrap_or(DEFAULT_POLL_INTERVAL_SECS as i64).clamp(10, 600) as u64
}

/// How a run waits for its batch: `async_poll_interval` and `async_wait_for_completion` (off by default:
/// the batch is submitted and left to run; running Async Batch again checks it and collects the results).
#[derive(Debug, Clone)]
pub struct BatchWait {
    pub poll_interval: Duration,
    pub wait_for_completion: bool,
}

impl BatchWait {
    pub fn from_config(cfg: &glossarion_core::config::ConfigStore) -> Self {
        let raw = cfg.get("async_poll_interval").ok().flatten();
        BatchWait {
            poll_interval: Duration::from_secs(poll_interval_secs(raw.as_ref())),
            wait_for_completion: cfg.get_bool_any(&["async_wait_for_completion"], false),
        }
    }
}

/// What a run of [`run_async_batch`] ended with.
#[derive(Debug)]
pub enum BatchOutcome {
    /// The batch finished: `custom_id -> translated text`.
    Done(HashMap<String, String>),
    /// The batch is still running at the provider (not waiting for completion).
    Pending { batch_id: String, status: String },
}

enum PollState {
    Running(String),
    Completed(HashMap<String, String>),
    Failed(String),
}

struct Remote<'a> {
    client: reqwest::Client,
    base: String,
    manifest: &'a ProviderManifest,
    api_key: &'a str,
}

impl Remote<'_> {
    fn anthropic(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        rb.header("x-api-key", self.api_key)
            .header("anthropic-version", "2023-06-01")
    }

    fn openai(&self, rb: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        rb.header(
            &self.manifest.api_key_header,
            format!("{}{}", self.manifest.api_key_prefix, self.api_key),
        )
    }

    fn kind(&self) -> BatchApi {
        batch_api(self.manifest)
    }

    /// `POST {base}/files` with `purpose=batch` (OpenAI, Groq and Mistral take the same upload).
    async fn upload_jsonl(&self, jsonl: String) -> Result<String> {
        let base = &self.base;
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

        let up = self
            .openai(self.client.post(format!("{base}/files")))
            .header(
                "Content-Type",
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(mp)
            .send()
            .await?;
        let up_status = up.status();
        let up_raw = up.text().await?;
        let up_val: Value = serde_json::from_str(&up_raw).unwrap_or(Value::Null);
        if !up_status.is_success() {
            return Err(anyhow!("File upload failed: HTTP {up_status}: {up_raw}"));
        }
        Ok(up_val
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Missing file id from /files upload"))?
            .to_string())
    }

    async fn download_file(&self, file_id: &str) -> Result<String> {
        let base = &self.base;
        let resp = self
            .openai(self.client.get(format!("{base}/files/{file_id}/content")))
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(anyhow!("Failed to download results: {status} - {text}"));
        }
        Ok(text)
    }

    async fn submit<F: FnMut(String)>(
        &self,
        model_id: &str,
        items: &[BatchItem],
        temperature: Option<f32>,
        max_tokens: Option<u32>,
        on_log: &mut F,
    ) -> Result<String> {
        let base = &self.base;
        match self.manifest.adapter {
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
                let resp = self
                    .anthropic(self.client.post(format!("{base}/messages/batches")))
                    .json(&json!({ "requests": requests }))
                    .send()
                    .await?;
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
                on_log(format!("📦 Anthropic batch created: {batch_id}"));
                Ok(batch_id)
            }
            AdapterKind::OpenaiCompatible if self.kind() == BatchApi::Mistral => {
                on_log(format!(
                    "📦 Uploading Mistral batch JSONL ({} requests, model={model_id})…",
                    items.len()
                ));
                let jsonl = build_mistral_jsonl(items, temperature, max_tokens);
                let file_id = self.upload_jsonl(jsonl).await?;
                let cr = self
                    .openai(self.client.post(format!("{base}/batch/jobs")))
                    .json(&mistral_job_body(&file_id, model_id))
                    .send()
                    .await?;
                let cr_status = cr.status();
                let cr_raw = cr.text().await?;
                let cr_val: Value = serde_json::from_str(&cr_raw).unwrap_or(Value::Null);
                if !cr_status.is_success() {
                    return Err(anyhow!("Batch creation failed: HTTP {cr_status}: {cr_raw}"));
                }
                let batch_id = cr_val
                    .get("id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Missing job id in Mistral batch response"))?
                    .to_string();
                on_log(format!("📦 Mistral batch job created: {batch_id}"));
                Ok(batch_id)
            }
            AdapterKind::OpenaiCompatible => {
                let label = if self.kind() == BatchApi::Groq { "Groq" } else { "OpenAI" };
                on_log(format!(
                    "📦 Uploading {label} Batch JSONL ({} requests, model={model_id})…",
                    items.len()
                ));
                let jsonl = build_openai_jsonl(items, model_id, temperature, max_tokens);
                let file_id = self.upload_jsonl(jsonl).await?;

                let cr = self
                    .openai(self.client.post(format!("{base}/batches")))
                    .json(&json!({
                        "input_file_id": file_id,
                        "endpoint": "/v1/chat/completions",
                        "completion_window": "24h",
                    }))
                    .send()
                    .await?;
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
                on_log(format!("📦 Batch created: {batch_id}"));
                Ok(batch_id)
            }
            other => Err(anyhow!(
                "Provider adapter {:?} does not support Async Batch API (supported: OpenAI-compatible, Groq, Mistral, Anthropic)",
                other
            )),
        }
    }

    async fn poll(&self, batch_id: &str) -> Result<PollState> {
        let base = &self.base;
        match self.manifest.adapter {
            AdapterKind::Anthropic => {
                let pval: Value = self
                    .anthropic(self.client.get(format!("{base}/messages/batches/{batch_id}")))
                    .send()
                    .await?
                    .json()
                    .await
                    .unwrap_or(Value::Null);
                let status = pval
                    .get("processing_status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("in_progress")
                    .to_string();
                if status != "ended" {
                    return Ok(PollState::Running(status));
                }
                let results_url = pval
                    .get("results_url")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Missing results_url on completed Anthropic batch"))?;
                let text = self
                    .anthropic(self.client.get(results_url))
                    .send()
                    .await?
                    .text()
                    .await?;
                Ok(PollState::Completed(parse_batch_jsonl(&text)))
            }
            _ if self.kind() == BatchApi::Mistral => {
                let pval: Value = self
                    .openai(self.client.get(format!("{base}/batch/jobs/{batch_id}")))
                    .send()
                    .await?
                    .json()
                    .await
                    .unwrap_or(Value::Null);
                match mistral_job_state(&pval) {
                    MistralState::Succeeded(out_id) => {
                        let content = self.download_file(&out_id).await?;
                        Ok(PollState::Completed(parse_batch_jsonl(&content)))
                    }
                    MistralState::Ended(status) => Ok(PollState::Failed(status)),
                    MistralState::Running(status) => Ok(PollState::Running(status)),
                }
            }
            _ => {
                let pval: Value = self
                    .openai(self.client.get(format!("{base}/batches/{batch_id}")))
                    .send()
                    .await?
                    .json()
                    .await
                    .unwrap_or(Value::Null);
                let status = pval
                    .get("status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("in_progress")
                    .to_string();
                match status.as_str() {
                    "completed" => {
                        let out_id = pval
                            .get("output_file_id")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| anyhow!("Batch completed without output_file_id"))?;
                        let content = self.download_file(out_id).await?;
                        Ok(PollState::Completed(parse_batch_jsonl(&content)))
                    }
                    "failed" | "expired" | "cancelled" => Ok(PollState::Failed(status)),
                    _ => Ok(PollState::Running(status)),
                }
            }
        }
    }

    async fn cancel(&self, batch_id: &str) {
        let base = &self.base;
        let rb = match self.manifest.adapter {
            AdapterKind::Anthropic => self.anthropic(
                self.client
                    .post(format!("{base}/messages/batches/{batch_id}/cancel")),
            ),
            // `_cancel_mistral_job`: https://api.mistral.ai/v1/batch/jobs/{id}/cancel
            _ if self.kind() == BatchApi::Mistral => self.openai(
                self.client
                    .post(format!("{base}/batch/jobs/{batch_id}/cancel")),
            ),
            _ => self.openai(self.client.post(format!("{base}/batches/{batch_id}/cancel"))),
        };
        let _ = rb.send().await;
    }
}

/// Submit an async batch job against OpenAI or Anthropic (or check one submitted earlier:
/// `resume_batch_id`) and collect its results.
///
/// Like Glossarion's Async Processing dialog: with `async_wait_for_completion` on, the status is checked
/// right away and then every `async_poll_interval` seconds until the batch ends. With it off, a new batch is
/// submitted and left running, and a resumed one is checked once ([`BatchOutcome::Pending`] while it runs).
#[allow(clippy::too_many_arguments)]
pub async fn run_async_batch<F>(
    manifest: &ProviderManifest,
    model_id: &str,
    api_key: &str,
    items: &[BatchItem],
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    wait: &BatchWait,
    resume_batch_id: Option<&str>,
    cancel: &CancellationToken,
    mut on_log: F,
) -> Result<BatchOutcome>
where
    F: FnMut(String),
{
    if items.is_empty() && resume_batch_id.is_none() {
        return Ok(BatchOutcome::Done(HashMap::new()));
    }
    if !matches!(
        manifest.adapter,
        AdapterKind::Anthropic | AdapterKind::OpenaiCompatible
    ) {
        return Err(anyhow!(
            "Provider adapter {:?} does not support Async Batch API (supported: OpenAI-compatible, Groq, Mistral, Anthropic)",
            manifest.adapter
        ));
    }
    let remote = Remote {
        client: shared_http_client(),
        base: manifest.base_url.trim_end_matches('/').to_string(),
        manifest,
        api_key,
    };

    let batch_id = match resume_batch_id {
        Some(id) => {
            on_log(format!("📦 Checking batch {id} submitted earlier…"));
            id.to_string()
        }
        None => {
            let submitted = tokio::select! {
                _ = cancel.cancelled() => return Err(anyhow!("Cancelled")),
                r = remote.submit(model_id, items, temperature, max_tokens, &mut on_log) => r?,
            };
            if !wait.wait_for_completion {
                on_log(format!(
                    "✅ Batch submitted successfully! Job ID: {submitted} — run Async Batch API again to check it and collect the results (Async Wait for Completion is off)."
                ));
                return Ok(BatchOutcome::Pending {
                    batch_id: submitted,
                    status: "submitted".into(),
                });
            }
            submitted
        }
    };

    loop {
        let state = tokio::select! {
            _ = cancel.cancelled() => {
                on_log(format!("🛑 Cancelling remote batch {batch_id}…"));
                remote.cancel(&batch_id).await;
                return Err(anyhow!("Cancelled"));
            }
            r = remote.poll(&batch_id) => r?,
        };
        match state {
            PollState::Completed(results) => {
                on_log(format!("✅ Job {batch_id} completed!"));
                return Ok(BatchOutcome::Done(results));
            }
            PollState::Failed(status) => {
                return Err(anyhow!("Batch {batch_id} ended with status: {status}"));
            }
            PollState::Running(status) => {
                on_log(format!("⏳ Batch {batch_id}: {status}"));
                if !wait.wait_for_completion {
                    return Ok(BatchOutcome::Pending { batch_id, status });
                }
            }
        }
        tokio::select! {
            _ = cancel.cancelled() => {
                on_log(format!("🛑 Cancelling remote batch {batch_id}…"));
                remote.cancel(&batch_id).await;
                return Err(anyhow!("Cancelled"));
            }
            _ = tokio::time::sleep(wait.poll_interval) => {}
        }
    }
}

// ---------------------------------------------------------------------------------------------
// A batch left running (Async Wait for Completion off), kept with the book's output.
// ---------------------------------------------------------------------------------------------

pub const PENDING_BATCH_FILE: &str = "async_batch_pending.json";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PendingBatch {
    pub batch_id: String,
    pub provider: String,
    pub model: String,
    pub submitted_at: i64,
    /// Auto Redaction: the words of each chapter's request, to put back when the results are collected.
    #[serde(default)]
    pub auto_redaction: HashMap<String, glossarion_core::auto_redaction::Redaction>,
}

/// Auto Redaction of a batch about to be sent: `<Context_0001>` in place of every listed word.
pub fn redact_items(
    cfg: &glossarion_core::config::ConfigStore,
    items: &mut [BatchItem],
) -> HashMap<String, glossarion_core::auto_redaction::Redaction> {
    use glossarion_core::auto_redaction::{active_words, Redaction};
    let Some(words) = active_words(cfg) else { return HashMap::new() };
    items
        .iter_mut()
        .map(|item| {
            let mut redaction = Redaction::for_texts([item.system_prompt.as_str(), item.user_content.as_str()]);
            item.system_prompt = redaction.redact(&words, &item.system_prompt);
            item.user_content = redaction.redact(&words, &item.user_content);
            (item.custom_id.clone(), redaction)
        })
        .collect()
}

pub fn load_pending_batch(output_folder: &std::path::Path) -> Option<PendingBatch> {
    let text = std::fs::read_to_string(output_folder.join(PENDING_BATCH_FILE)).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn save_pending_batch(output_folder: &std::path::Path, pending: &PendingBatch) -> Result<()> {
    std::fs::create_dir_all(output_folder)?;
    std::fs::write(
        output_folder.join(PENDING_BATCH_FILE),
        serde_json::to_string_pretty(pending)?,
    )?;
    Ok(())
}

pub fn clear_pending_batch(output_folder: &std::path::Path) {
    let _ = std::fs::remove_file(output_folder.join(PENDING_BATCH_FILE));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poll_interval_is_clamped_to_the_dialogs_range() {
        assert_eq!(poll_interval_secs(None), 60);
        assert_eq!(poll_interval_secs(Some(&json!(120))), 120);
        assert_eq!(poll_interval_secs(Some(&json!(3))), 10);
        assert_eq!(poll_interval_secs(Some(&json!(9000))), 600);
        assert_eq!(poll_interval_secs(Some(&json!("45"))), 45);
        assert_eq!(poll_interval_secs(Some(&json!("soon"))), 60);
    }

    #[test]
    fn wait_settings_come_from_the_config() {
        let db = glossarion_core::db::Db::open_in_memory().unwrap();
        let cfg = glossarion_core::config::ConfigStore::new(db);
        let w = BatchWait::from_config(&cfg);
        assert_eq!(w.poll_interval, Duration::from_secs(60));
        assert!(!w.wait_for_completion);
        let mut m = serde_json::Map::new();
        m.insert("async_poll_interval".into(), json!(15));
        m.insert("async_wait_for_completion".into(), json!(true));
        cfg.patch(&m).unwrap();
        let w = BatchWait::from_config(&cfg);
        assert_eq!(w.poll_interval, Duration::from_secs(15));
        assert!(w.wait_for_completion);
    }

    #[test]
    fn pending_batch_round_trips_next_to_the_output() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(load_pending_batch(tmp.path()).is_none());
        let p = PendingBatch {
            batch_id: "batch_123".into(),
            provider: "openai".into(),
            model: "gpt-4o".into(),
            submitted_at: 1,
            auto_redaction: HashMap::from([(
                "ch_001".to_string(),
                glossarion_core::auto_redaction::Redaction { words: [(1, "김철수".to_string())].into(), ..Default::default() },
            )]),
        };
        save_pending_batch(tmp.path(), &p).unwrap();
        assert_eq!(load_pending_batch(tmp.path()), Some(p));
        clear_pending_batch(tmp.path());
        assert!(load_pending_batch(tmp.path()).is_none());
    }

    fn manifest(id: &str) -> ProviderManifest {
        glossarion_providers::manifest::builtin_manifests()
            .into_iter()
            .find(|m| m.id == id)
            .unwrap()
    }

    #[test]
    fn mistral_and_groq_get_their_own_batch_apis() {
        assert_eq!(batch_api(&manifest("mistral")), BatchApi::Mistral);
        assert_eq!(batch_api(&manifest("groq")), BatchApi::Groq);
        assert_eq!(batch_api(&manifest("openai")), BatchApi::OpenAi);
        assert_eq!(batch_api(&manifest("anthropic")), BatchApi::Anthropic);
    }

    #[test]
    fn mistral_batch_lines_and_job_follow_the_batch_jobs_api() {
        let items = vec![BatchItem {
            custom_id: "ch_001".into(),
            system_prompt: "Translate.".into(),
            user_content: "<p>你好</p>".into(),
        }];
        let jsonl = build_mistral_jsonl(&items, None, None);
        let line: Value = serde_json::from_str(jsonl.lines().next().unwrap()).unwrap();
        assert_eq!(line["custom_id"], "ch_001");
        assert_eq!(line["body"]["messages"][0]["role"], "system");
        assert_eq!(line["body"]["messages"][1]["content"], "<p>你好</p>");
        // `_prepare_mistral_batch` defaults: temperature 0.3, max_tokens 65536.
        assert!((line["body"]["temperature"].as_f64().unwrap() - 0.3).abs() < 1e-6);
        assert_eq!(line["body"]["max_tokens"], 65536);
        assert!(line["body"].get("model").is_none());
        let job = mistral_job_body("file-1", "mistral-large-latest");
        assert_eq!(job["input_files"][0], "file-1");
        assert_eq!(job["model"], "mistral-large-latest");
        assert_eq!(job["endpoint"], "/v1/chat/completions");
    }

    #[test]
    fn mistral_job_states_map_to_poll_states() {
        assert_eq!(
            mistral_job_state(&json!({"status": "RUNNING"})),
            MistralState::Running("RUNNING".into())
        );
        assert_eq!(
            mistral_job_state(&json!({"status": "SUCCESS", "output_file": "f-9"})),
            MistralState::Succeeded("f-9".into())
        );
        assert!(matches!(
            mistral_job_state(&json!({"status": "SUCCESS", "output_file": null, "failed_requests": 2, "total_requests": 2})),
            MistralState::Ended(_)
        ));
        assert_eq!(
            mistral_job_state(&json!({"status": "TIMEOUT_EXCEEDED"})),
            MistralState::Ended("TIMEOUT_EXCEEDED".into())
        );
        // Mistral's output lines carry an OpenAI chat completion under response.body.
        let output = r#"{"id":"b1","custom_id":"ch_001","response":{"status_code":200,"body":{"choices":[{"message":{"content":"<p>Hello</p>"}}]}},"error":null}"#;
        assert_eq!(parse_batch_jsonl(output).get("ch_001").map(String::as_str), Some("<p>Hello</p>"));
    }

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
