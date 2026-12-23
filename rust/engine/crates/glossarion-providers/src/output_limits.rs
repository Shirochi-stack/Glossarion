//! "Output limit too large -> retry with the provider's limit", as Glossarion's UnifiedClient does
//! it (`_parse_output_token_limit`, the token-limit branch of `_http_request_with_retries`, the
//! OpenAI-SDK branch, `_lower_anthropic_max_tokens` and the Vertex `maxOutputTokens ... (exclusive)`
//! fast path): when a provider rejects the output token limit and names the one it supports, the
//! request is sent again with that limit, and the limit is remembered for the model for the rest of
//! the session (`_model_token_limits`, `get_cached_output_token_limit`), so later requests and the
//! chunk budget start from it.
//!
//! [`OutputLimitRetry`] wraps every adapter `build_adapter` returns, so translation, refinement,
//! manga, RPG Maker, glossary and every other request get it.

use crate::adapter::{CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, StreamCallback, StreamDelta};
use crate::manifest::AdapterKind;
use anyhow::Result;
use async_trait::async_trait;
use regex::Regex;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

fn limits() -> &'static Mutex<HashMap<String, u32>> {
    static LIMITS: OnceLock<Mutex<HashMap<String, u32>>> = OnceLock::new();
    LIMITS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cache_key(model: &str) -> String {
    model.trim().to_ascii_lowercase()
}

/// Remember the output limit a provider named for `model` (the smallest one seen wins).
pub fn remember_output_limit(model: &str, limit: u32) {
    let key = cache_key(model);
    if key.is_empty() || limit == 0 {
        return;
    }
    if let Ok(mut map) = limits().lock() {
        let entry = map.entry(key).or_insert(limit);
        if limit < *entry {
            *entry = limit;
        }
    }
}

/// The output limit discovered for `model` this session (`get_cached_output_token_limit`). The
/// model may be given with or without its route prefix (`openai/gpt-4o`, `gpt-4o`): the full name,
/// then the name after the first `/`, then the last path segment are looked up; the smallest wins.
pub fn cached_output_limit(model: &str) -> Option<u32> {
    let full = cache_key(model);
    if full.is_empty() {
        return None;
    }
    let mut candidates = vec![full.clone()];
    if let Some((_, rest)) = full.split_once('/') {
        candidates.push(rest.to_string());
    }
    if let Some(last) = full.rsplit('/').next() {
        candidates.push(last.to_string());
    }
    let map = limits().lock().ok()?;
    candidates.iter().filter_map(|c| map.get(c).copied()).min()
}

#[cfg(test)]
pub(crate) fn forget_output_limit(model: &str) {
    if let Ok(mut map) = limits().lock() {
        map.remove(&cache_key(model));
    }
}

/// `(supported_min, supported_max)` named by an "output token limit" error
/// (`_parse_output_token_limit`), plus Vertex/Gemini's `... to N (exclusive)` range (max N-1).
pub fn parse_output_token_limit(error_text: &str) -> (Option<u32>, Option<u32>) {
    static AT_MOST: OnceLock<Regex> = OnceLock::new();
    static NUMBER: OnceLock<Regex> = OnceLock::new();
    static RANGE: OnceLock<Regex> = OnceLock::new();
    static ANTHROPIC: OnceLock<Regex> = OnceLock::new();
    static EXCLUSIVE: OnceLock<Regex> = OnceLock::new();
    let text = error_text;
    let num = |s: &str| s.parse::<u32>().ok();
    // Pattern 1: "supports at most X completion/output tokens"
    let at_most = AT_MOST.get_or_init(|| {
        Regex::new(r"supports at most (\d+) (?:completion|output) tokens").expect("valid regex")
    });
    let mut supported_min = None;
    let mut supported_max = at_most.captures(text).and_then(|c| num(&c[1]));
    // Pattern 2: "must be less than or equal to X"
    if supported_max.is_none() {
        if let Some(pos) = text.find("must be less than or equal to") {
            let window: String = text[pos..].chars().take(120).collect();
            let number = NUMBER.get_or_init(|| Regex::new(r"\d+").expect("valid regex"));
            supported_max = number.find(&window).and_then(|m| num(m.as_str()));
        }
    }
    // Pattern 3: "valid range of max_tokens is [MIN, MAX]" (DeepSeek)
    if supported_max.is_none() {
        let range = RANGE.get_or_init(|| {
            Regex::new(r"(?i)valid range of max_tokens is \[(\d+)\s*,\s*(\d+)\]").expect("valid regex")
        });
        if let Some(c) = range.captures(text) {
            supported_min = num(&c[1]);
            supported_max = num(&c[2]);
        }
    }
    // Pattern 4: "max_tokens: X > Y, which is the maximum allowed number of output tokens" (Anthropic)
    if supported_max.is_none() {
        let anthropic = ANTHROPIC.get_or_init(|| {
            Regex::new(r"max_tokens:\s*\d+\s*>\s*(\d+)\s*,\s*which is the maximum allowed").expect("valid regex")
        });
        supported_max = anthropic.captures(text).and_then(|c| num(&c[1]));
    }
    // Vertex / Gemini: "maxOutputTokens ... supported range is from 1 (inclusive) to 65537 (exclusive)"
    if supported_max.is_none()
        && (text.contains("maxOutputTokens") || text.contains("max_output_tokens"))
    {
        let exclusive = EXCLUSIVE
            .get_or_init(|| Regex::new(r"to\s+(\d+)\s*\(exclusive\)").expect("valid regex"));
        supported_max = exclusive
            .captures(text)
            .and_then(|c| num(&c[1]))
            .map(|n| n.saturating_sub(1).max(1));
    }
    (supported_min, supported_max)
}

/// Whether an error is one of the "output token limit" rejections Glossarion adjusts for.
pub fn is_output_limit_error(error_text: &str) -> bool {
    let lower = error_text.to_ascii_lowercase();
    // The limit messages all name the token parameter; a "must be less than or equal to" about
    // another parameter (temperature) must not lower the output limit.
    if !lower.contains("token") {
        return false;
    }
    error_text.contains("max_tokens is too large")
        || lower.contains("invalid max_tokens value")
        || lower.contains("valid range of max_tokens is")
        || error_text.contains("max_output_tokens")
        || error_text.contains("maxOutputTokens")
        || error_text.contains("supports at most")
        || error_text.contains("must be less than or equal to")
        || error_text.contains("which is the maximum allowed number of output tokens")
}

/// The corrected limit for a request that sent `current` and got `error_text` back:
/// `Some((new limit, supported max))` when the error names a range `current` is outside of.
pub fn adjusted_output_limit(error_text: &str, current: u32) -> Option<(u32, u32)> {
    if !is_output_limit_error(error_text) {
        return None;
    }
    let (supported_min, supported_max) = parse_output_token_limit(error_text);
    let supported_max = supported_max?;
    let new = match supported_min {
        Some(min) if current < min => min,
        _ if current > supported_max => supported_max,
        _ => return None,
    };
    (new != current).then_some((new, supported_max))
}

fn token_count(s: &str) -> Option<u32> {
    s.replace(',', "").trim().parse::<u32>().ok().filter(|n| *n > 0)
}

/// The output limit that fits the context window an OpenAI-compatible provider reported
/// (`context_length_error_info` and the SDK branch's context auto-adjust): `max context - input
/// tokens` (the input taken from the message, else the total requested minus `current`), when it
/// is positive and below `current`.
pub fn context_window_output_limit(error_text: &str, current: u32) -> Option<u32> {
    static MAX_RES: OnceLock<Vec<Regex>> = OnceLock::new();
    static INPUT_RES: OnceLock<Vec<Regex>> = OnceLock::new();
    static TOTAL_RES: OnceLock<Vec<Regex>> = OnceLock::new();
    const MARKERS: &[&str] = &[
        "maximum context length",
        "max context length",
        "context_length_exceeded",
        "context length exceeded",
        "prompt is too long",
        "input tokens exceed",
        "exceeds the context window",
        "exceeds the maximum number of tokens allowed",
    ];
    let lower = error_text.to_ascii_lowercase();
    if !MARKERS.iter().any(|m| lower.contains(m)) {
        return None;
    }
    let compile = |patterns: &[&str]| -> Vec<Regex> {
        patterns.iter().map(|p| Regex::new(p).expect("valid regex")).collect()
    };
    let max_res = MAX_RES.get_or_init(|| {
        compile(&[
            r#"(?i)max(?:imum)?[_ ]context(?:[_ ](?:length|tokens))?(?:\s+is)?['"]?\s*[=:]?\s*([\d,]+)"#,
            r"(?i)maximum number of tokens allowed\s*\(([\d,]+)\)",
            r"(?i)>\s*([\d,]+)\s+maximum",
        ])
    });
    let input_res = INPUT_RES.get_or_init(|| {
        compile(&[
            r"(?i)\((\d+)\s+of\s+(?:text\s+)?input",
            r"(?i)\((\d+)\s+in\s+the\s+messages",
            r"(?i)\((\d+)\s+in\s+the\s+prompt",
            r#"(?i)\binput[_ ]tokens?['"]?\s*[:=]\s*([\d,]+)"#,
        ])
    });
    let total_res = TOTAL_RES.get_or_init(|| {
        compile(&[r"(?i)resulted\s+in\s+(\d+)\s+tokens", r"(?i)requested\s+(?:about\s+)?(\d+)\s+tokens"])
    });
    let first = |res: &[Regex]| {
        res.iter()
            .find_map(|re| re.captures(error_text).and_then(|c| token_count(&c[1])))
    };
    let max_ctx = first(max_res)?;
    let input = first(input_res).or_else(|| {
        first(total_res).map(|total| match total.checked_sub(current) {
            Some(rest) if current > 0 => rest,
            _ => total,
        })
    })?;
    let allowed = max_ctx.checked_sub(input).filter(|a| *a > 0)?;
    (current > allowed).then_some(allowed)
}

/// The output limit a request is sent with: `requested`, lowered to the limit discovered for the
/// model (`_normalize_token_params`' cached cap).
pub fn capped_output_limit(model: &str, requested: u32) -> u32 {
    match cached_output_limit(model) {
        Some(cap) => requested.min(cap),
        None => requested,
    }
}

/// Every adapter, with the output-limit retry around it.
pub struct OutputLimitRetry {
    pub(crate) inner: Box<dyn ModelProvider>,
    pub(crate) kind: AdapterKind,
}

impl OutputLimitRetry {
    fn status(on_delta: &Option<StreamCallback>, text: String) {
        if let Some(cb) = on_delta {
            cb(StreamDelta::Status(text));
        }
    }

    /// "Output limit too large": `(limit to send, new thinking budget, the provider's limit)`.
    fn limit_retry(&self, req: &CompletionRequest, text: &str, current: u32) -> Option<(u32, Option<u32>, u32)> {
        if !is_output_limit_error(text) {
            return None;
        }
        let supported_max = parse_output_token_limit(text).1?;
        let new_max = adjusted_output_limit(text, current).map(|(n, _)| n);
        // `_lower_anthropic_max_tokens`: an extended-thinking budget stays below the limit (the
        // Anthropic body raises max_tokens above a larger budget, which the limit then rejects).
        let new_budget = if matches!(self.kind, AdapterKind::Anthropic | AdapterKind::AuthClaude) {
            req.thinking_budget
                .filter(|&b| b >= supported_max)
                .map(|_| (supported_max / 2).max(1024))
        } else {
            None
        };
        if new_max.is_none() && new_budget.is_none() {
            return None;
        }
        Some((new_max.unwrap_or(current), new_budget, supported_max))
    }

    /// "Request does not fit the context window" from an OpenAI-compatible provider: the output
    /// limit that fits (the SDK branch's context auto-adjust).
    fn context_retry(&self, text: &str, current: u32) -> Option<u32> {
        if !matches!(
            self.kind,
            AdapterKind::OpenaiCompatible | AdapterKind::OllamaPull | AdapterKind::KoboldPull
        ) {
            return None;
        }
        context_window_output_limit(text, current)
    }
}

#[async_trait]
impl ModelProvider for OutputLimitRetry {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn sign_in(&self, req: &CompletionRequest, interactive: bool, on_delta: Option<StreamCallback>) -> Result<()> {
        self.inner.sign_in(req, interactive, on_delta).await
    }

    async fn prepare(&self, req: &CompletionRequest, on_delta: Option<StreamCallback>) -> Result<()> {
        self.inner.prepare(req, on_delta).await
    }

    async fn complete_stream(
        &self,
        mut req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        if let Some(requested) = req.max_tokens {
            req.max_tokens = Some(capped_output_limit(&req.model, requested));
        }
        let err = match self.inner.complete_stream(req.clone(), on_delta.clone()).await {
            Ok(resp) => return Ok(resp),
            Err(e) => e,
        };
        let Some(current) = req.max_tokens else {
            return Err(err);
        };
        let text = format!("{err:#}");
        if let Some((sent, budget, supported_max)) = self.limit_retry(&req, &text, current) {
            remember_output_limit(&req.model, supported_max);
            Self::status(
                &on_delta,
                format!("🔧 AUTO-ADJUSTING: {} rejected the output token limit {current} (its limit is {supported_max}); retrying with {sent} (kept for this session)", req.model),
            );
            req.max_tokens = Some(sent);
            if budget.is_some() {
                req.thinking_budget = budget;
            }
        } else if let Some(allowed) = self.context_retry(&text, current) {
            remember_output_limit(&req.model, allowed);
            Self::status(
                &on_delta,
                format!("⚠️ {}: the request does not fit the context window; auto-adjusting the output token limit {current} → {allowed} and retrying", req.model),
            );
            req.max_tokens = Some(allowed);
        } else {
            return Err(err);
        }
        // Adjusted once, as the SDK branch does: a second rejection is returned as it is.
        self.inner.complete_stream(req, on_delta).await
    }

    async fn list_models(
        &self,
        api_key: &str,
        base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        self.inner.list_models(api_key, base_url_override).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;
    use std::sync::Arc;

    #[test]
    fn parses_every_provider_message() {
        assert_eq!(
            parse_output_token_limit("max_tokens is too large: 128000. This model supports at most 16384 completion tokens, whereas you provided 128000."),
            (None, Some(16384))
        );
        assert_eq!(
            parse_output_token_limit("max_tokens: must be less than or equal to 8192"),
            (None, Some(8192))
        );
        assert_eq!(
            parse_output_token_limit("Invalid max_tokens value, the valid range of max_tokens is [1, 8192]"),
            (Some(1), Some(8192))
        );
        assert_eq!(
            parse_output_token_limit("max_tokens: 128000 > 64000, which is the maximum allowed number of output tokens for claude-sonnet-4"),
            (None, Some(64000))
        );
        assert_eq!(
            parse_output_token_limit("Unable to submit request because it has a maxOutputTokens value of 128000 but the supported range is from 1 (inclusive) to 65537 (exclusive). Update the value and try again."),
            (None, Some(65536))
        );
        assert_eq!(parse_output_token_limit("Unsupported parameter: max_output_tokens"), (None, None));
    }

    #[test]
    fn adjusts_only_out_of_range_token_limits() {
        let openai = "HTTP 400 Bad Request: max_tokens is too large: 128000. This model supports at most 16384 completion tokens";
        assert_eq!(adjusted_output_limit(openai, 128_000), Some((16_384, 16_384)));
        assert_eq!(adjusted_output_limit(openai, 8_000), None);
        let deepseek = "Invalid max_tokens value, the valid range of max_tokens is [16, 8192]";
        assert_eq!(adjusted_output_limit(deepseek, 4), Some((16, 8192)));
        // another parameter's range is not an output limit
        assert_eq!(adjusted_output_limit("temperature must be less than or equal to 2", 128_000), None);
        assert_eq!(adjusted_output_limit("HTTP 429: rate limit", 128_000), None);
    }

    #[test]
    fn fits_the_output_limit_into_the_reported_context_window() {
        let openrouter = "HTTP 400 Bad Request: This endpoint's maximum context length is 32768 tokens. However, you requested about 72559 tokens (7023 of text input, 65536 in the output).";
        assert_eq!(context_window_output_limit(openrouter, 65_536), Some(32_768 - 7_023));
        // only the total: the input is the total minus the output limit that was sent
        let total = "maximum context length is 32768 tokens, requested about 40000 tokens";
        assert_eq!(context_window_output_limit(total, 30_000), Some(32_768 - 10_000));
        // the input alone does not fit: nothing to adjust
        let full = "maximum context length is 8192 tokens (9000 in the messages)";
        assert_eq!(context_window_output_limit(full, 4_000), None);
        assert_eq!(context_window_output_limit("HTTP 500: server error", 4_000), None);
    }

    #[test]
    fn remembers_the_smallest_limit_per_model() {
        let model = "test-provider/limit-model-a";
        forget_output_limit(model);
        assert_eq!(cached_output_limit(model), None);
        remember_output_limit(model, 32_000);
        remember_output_limit(model, 64_000);
        assert_eq!(cached_output_limit(model), Some(32_000));
        assert_eq!(cached_output_limit("TEST-PROVIDER/limit-model-a"), Some(32_000));
        assert_eq!(capped_output_limit(model, 128_000), 32_000);
        assert_eq!(capped_output_limit(model, 1_000), 1_000);
        forget_output_limit(model);
    }

    #[test]
    fn a_bare_model_finds_the_limit_of_its_routed_name() {
        remember_output_limit("limit-model-b", 8_192);
        assert_eq!(cached_output_limit("openai/limit-model-b"), Some(8_192));
        forget_output_limit("limit-model-b");
    }

    /// Rejects any request above `limit` the way OpenAI does and records what it was sent.
    struct Strict {
        limit: u32,
        seen: Arc<Mutex<Vec<(Option<u32>, Option<u32>)>>>,
    }

    #[async_trait]
    impl ModelProvider for Strict {
        async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
            self.seen.lock().unwrap().push((req.max_tokens, req.thinking_budget));
            match req.max_tokens {
                Some(m) if m > self.limit => Err(anyhow!(
                    "HTTP 400 Bad Request: max_tokens: {m} > {}, which is the maximum allowed number of output tokens for x",
                    self.limit
                )),
                _ => Ok(CompletionResponse { text: "ok".into(), ..Default::default() }),
            }
        }
        async fn list_models(&self, _: &str, _: Option<&str>) -> Result<Vec<ModelEntry>> {
            Ok(Vec::new())
        }
    }

    #[tokio::test]
    async fn retries_with_the_provider_limit_and_starts_there_next_time() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let wrapped = OutputLimitRetry {
            inner: Box::new(Strict { limit: 64_000, seen: seen.clone() }),
            kind: AdapterKind::Anthropic,
        };
        let model = "limit-model-c";
        forget_output_limit(model);
        let req = CompletionRequest {
            model: model.into(),
            max_tokens: Some(128_000),
            thinking_budget: Some(100_000),
            ..Default::default()
        };
        let out = wrapped.complete(req.clone()).await.unwrap();
        assert_eq!(out.text, "ok");
        assert_eq!(
            *seen.lock().unwrap(),
            vec![(Some(128_000), Some(100_000)), (Some(64_000), Some(32_000))]
        );
        seen.lock().unwrap().clear();
        wrapped.complete(req).await.unwrap();
        assert_eq!(*seen.lock().unwrap(), vec![(Some(64_000), Some(100_000))]);
        forget_output_limit(model);
    }

    #[tokio::test]
    async fn other_errors_are_returned_unchanged() {
        struct Fails;
        #[async_trait]
        impl ModelProvider for Fails {
            async fn complete(&self, _: CompletionRequest) -> Result<CompletionResponse> {
                Err(anyhow!("HTTP 401 Unauthorized: bad key"))
            }
            async fn list_models(&self, _: &str, _: Option<&str>) -> Result<Vec<ModelEntry>> {
                Ok(Vec::new())
            }
        }
        let wrapped = OutputLimitRetry { inner: Box::new(Fails), kind: AdapterKind::OpenaiCompatible };
        let req = CompletionRequest { max_tokens: Some(128_000), ..Default::default() };
        let err = wrapped.complete(req).await.unwrap_err();
        assert!(err.to_string().contains("401"));
    }
}
