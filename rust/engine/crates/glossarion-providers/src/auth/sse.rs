use crate::adapter::{StreamCallback, StreamDelta};
use futures::StreamExt;
use serde_json::Value;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

fn emit_live_sse_deltas(
    data: &str,
    on_delta: &mut Option<StreamCallback>,
    ttft_ms: &mut Option<u64>,
    started: Instant,
) {
    let Some(cb) = on_delta.as_mut() else {
        return;
    };
    let trimmed = data.trim();
    if trimmed.is_empty() || trimmed == "[DONE]" {
        return;
    }
    let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
        return;
    };

    let mut emit = |is_thinking: bool, s: &str| {
        if !s.is_empty() {
            if ttft_ms.is_none() {
                *ttft_ms = Some(started.elapsed().as_millis() as u64);
            }
            if is_thinking {
                cb(StreamDelta::Thinking(s.to_string()));
            } else {
                cb(StreamDelta::Content(s.to_string()));
            }
        }
    };

    // 1. OpenAI / AuthND style: `choices[0].delta.{content, reasoning_content, reasoning}`
    if let Some(delta) = val
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("delta"))
    {
        if let Some(r) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(|v| v.as_str())
        {
            emit(true, r);
        }
        if let Some(c) = delta.get("content").and_then(|v| v.as_str()) {
            emit(false, c);
        }
        return;
    }

    // 2. Anthropic / AuthCD style: `type == "content_block_delta"` -> `delta.{text, thinking}`
    if val.get("type").and_then(|v| v.as_str()) == Some("content_block_delta") {
        if let Some(delta) = val.get("delta") {
            if let Some(t) = delta.get("thinking").and_then(|v| v.as_str()) {
                emit(true, t);
            }
            if let Some(c) = delta.get("text").and_then(|v| v.as_str()) {
                emit(false, c);
            }
        }
        return;
    }

    // 3. OpenAI Responses / AuthGPT style: `response.output_text.delta` / `response.reasoning_summary_text.delta`
    if let Some(ev_type) = val.get("type").and_then(|v| v.as_str()) {
        if let Some(delta_str) = val.get("delta").and_then(|v| v.as_str()) {
            if ev_type.contains("reasoning") || ev_type.contains("thinking") {
                emit(true, delta_str);
                return;
            }
            if ev_type.contains("output_text") || ev_type.ends_with(".delta") {
                emit(false, delta_str);
                return;
            }
        }
    }

    // 4. Opera Aria style: `message` / `response` / `text` / `thinking`
    if let Some(t) = val.get("thinking").and_then(|v| v.as_str()) {
        emit(true, t);
    }
    if let Some(c) = val
        .get("message")
        .or_else(|| val.get("response"))
        .or_else(|| val.get("text"))
        .and_then(|v| v.as_str())
    {
        emit(false, c);
    }
}

/// Incrementally read an HTTP response body via `bytes_stream()`, invoking `on_delta`
/// live as each SSE `data:` line arrives, while enforcing a per-chunk idle timeout so
/// stalled streams never hang indefinitely.
pub async fn read_sse_body_streaming(
    resp: reqwest::Response,
    on_delta: Option<StreamCallback>,
) -> anyhow::Result<(String, Option<u64>, bool)> {
    read_sse_body_streaming_with_timeout(resp, on_delta, None).await
}

pub async fn read_sse_body_streaming_with_timeout(
    resp: reqwest::Response,
    mut on_delta: Option<StreamCallback>,
    read_timeout_secs: Option<u64>,
) -> anyhow::Result<(String, Option<u64>, bool)> {
    let started = Instant::now();
    let chunk_timeout =
        std::time::Duration::from_secs(read_timeout_secs.unwrap_or(180).clamp(15, 600));
    if on_delta.is_none() {
        let raw = tokio::time::timeout(chunk_timeout, resp.text())
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "Response read timed out after {}s",
                    chunk_timeout.as_secs()
                )
            })??;
        return Ok((raw, None, false));
    }

    let mut raw = String::new();
    let mut line_buf = String::new();
    let mut ttft_ms: Option<u64> = None;
    let mut stream = resp.bytes_stream();

    loop {
        let next_chunk = tokio::time::timeout(chunk_timeout, stream.next())
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "Stream stalled (no data received for {}s)",
                    chunk_timeout.as_secs()
                )
            })?;
        let Some(chunk) = next_chunk else {
            break;
        };
        let bytes = chunk?;
        let text = String::from_utf8_lossy(&bytes);
        raw.push_str(&text);
        line_buf.push_str(&text);
        while let Some(nl) = line_buf.find('\n') {
            let line = line_buf[..nl].trim_end_matches('\r').to_string();
            line_buf.drain(..=nl);
            if let Some(rest) = line.strip_prefix("data:") {
                let had_ttft = ttft_ms.is_some();
                emit_live_sse_deltas(
                    rest.strip_prefix(' ').unwrap_or(rest),
                    &mut on_delta,
                    &mut ttft_ms,
                    started,
                );
                if !had_ttft {
                    if let (Some(ms), Some(cb)) = (ttft_ms, on_delta.as_ref()) {
                        cb(StreamDelta::Status(format!(
                            "📡 First token received in {:.1}s, streaming…",
                            ms as f64 / 1000.0
                        )));
                    }
                }
            }
        }
    }
    if let Some(rest) = line_buf.trim_end_matches('\r').strip_prefix("data:") {
        emit_live_sse_deltas(
            rest.strip_prefix(' ').unwrap_or(rest),
            &mut on_delta,
            &mut ttft_ms,
            started,
        );
    }
    Ok((raw, ttft_ms, true))
}

/// Parse a fully-buffered SSE response into events. The Rust engine collects the
/// whole response before parsing, so no live streaming state is needed here.
pub fn parse_sse(text: &str) -> Vec<SseEvent> {
    let mut events = Vec::new();
    let mut event: Option<String> = None;
    let mut data: Vec<String> = Vec::new();

    let flush = |event: &mut Option<String>, data: &mut Vec<String>, out: &mut Vec<SseEvent>| {
        if !data.is_empty() {
            out.push(SseEvent {
                event: event.take(),
                data: data.join("\n"),
            });
            data.clear();
        } else {
            *event = None;
        }
    };

    for raw in text.lines() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() {
            flush(&mut event, &mut data, &mut events);
            continue;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            event = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("data:") {
            data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
    }
    flush(&mut event, &mut data, &mut events);
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multiline_and_named_sse_events() {
        let raw = "event: message_start\ndata: {\"id\":1}\n\ndata: line1\ndata: line2\n\n:comment\ndata: [DONE]\n";
        let evs = parse_sse(raw);
        assert_eq!(evs.len(), 3);
        assert_eq!(evs[0].event.as_deref(), Some("message_start"));
        assert_eq!(evs[0].data, "{\"id\":1}");
        assert_eq!(evs[1].event, None);
        assert_eq!(evs[1].data, "line1\nline2");
        assert_eq!(evs[2].data, "[DONE]");
    }
}
