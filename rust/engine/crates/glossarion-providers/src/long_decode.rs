//! Long Decode (Gemini 4), `gemini_long_decode`: google-genai's automatic continuation. A Gemini 4
//! answer stops after one 65,536-token decode hop with finish reason `CONTINUATION` and a
//! `continuationToken` on the first candidate; the SDK sends the same request again with that token
//! (top-level `continuationToken` of the request body) until the finish reason is no longer
//! `CONTINUATION`, and merges the hops (`_generate_content_with_continuation`,
//! `StreamContinuation`). The Gemini REST adapters here do the same.
//!
//! Whether it is on follows `gemini_policy.gemini_long_decode`: Off never, On always, Auto when the
//! output token limit is above one hop; only Gemini 4 (and later) models continue. A per-key custom
//! parameter `automatic_continuation` wins (`_apply_gemini_long_decode`). With it off the answer
//! stops after one hop and the `CONTINUATION` finish reason is handled as truncation.

use crate::adapter::{CompletionRequest, CompletionResponse};
use crate::stream_guards::extract_thinking_and_content;
use serde_json::Value;

/// One Gemini 4 decode hop ends at this many output tokens; more needs continuation.
pub const HOP_TOKENS: u32 = 65_536;

/// `(major, minor)` of a numbered Gemini model (`gemini-3-flash` -> (3, 0)), as `_gemini_version`.
pub fn gemini_version(model: &str) -> Option<(u32, u32)> {
    let lower = model.to_ascii_lowercase();
    let mut search = 0usize;
    while let Some(found) = lower[search..].find("gemini-") {
        let start = search + found;
        search = start + 1;
        if start > 0 && !lower[..start].ends_with('/') {
            continue;
        }
        let rest = &lower[start + "gemini-".len()..];
        let major_len = rest.bytes().take_while(u8::is_ascii_digit).count();
        if major_len == 0 {
            continue;
        }
        let Ok(major) = rest[..major_len].parse::<u32>() else {
            continue;
        };
        let mut tail = &rest[major_len..];
        let mut minor = 0u32;
        if let Some(after_dot) = tail.strip_prefix('.') {
            let minor_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
            if minor_len > 0 {
                minor = after_dot[..minor_len].parse().unwrap_or(0);
                tail = &after_dot[minor_len..];
            }
        }
        if tail.is_empty() || tail.starts_with(['-', '.', ':', '@']) {
            return Some((major, minor));
        }
    }
    None
}

/// First words of Gemini ids with no version number that are not a new generation (the 1.0 names,
/// the `-latest` aliases, experimental, embedding, Live, Nano and robotics ids), as
/// `gemini_policy._GEMINI_UNNUMBERED_OLD_WORDS`.
const UNNUMBERED_OLD_WORDS: [&str; 10] =
    ["pro", "flash", "ultra", "nano", "exp", "experimental", "embedding", "live", "robotics", "diffusion"];

/// The bare model id: no provider prefix (`…/`), version tag (`@…`) or `:suffix`.
fn gemini_model_id(model: &str) -> String {
    let lower = model.trim().to_ascii_lowercase();
    let id = lower.rsplit('/').next().unwrap_or("");
    id.split(['@', ':']).next().unwrap_or("").trim().to_string()
}

/// `is_unnumbered_gemini`: a Gemini id named by a word instead of a version number
/// (`gemini-helium`), handled like Gemini 3 and later (thinking levels, no sampling parameters).
pub fn is_unnumbered_gemini(model: &str) -> bool {
    let id = gemini_model_id(model);
    let Some(rest) = id.strip_prefix("gemini-") else {
        return false;
    };
    let word: String = rest.chars().take_while(|c| c.is_ascii_lowercase()).collect();
    let tail = &rest[word.len()..];
    !word.is_empty()
        && (tail.is_empty() || tail.starts_with('-'))
        && tail.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '.'))
        && !UNNUMBERED_OLD_WORDS.contains(&word.as_str())
}

/// `uses_gemini_thinking_level`: Gemini 3 and later, unnumbered ids and gemini-robotics-er send a
/// thinking level, not a budget.
pub fn uses_thinking_level(model: &str) -> bool {
    gemini_version(model).is_some_and(|(major, _)| major >= 3)
        || is_unnumbered_gemini(model)
        || gemini_model_id(model).starts_with("gemini-robotics-er-")
}

/// Older text models that think by a token budget (`_supports_thinking`: Gemini 2.5 and 2.0 Flash Thinking).
pub fn thinks_by_budget(model: &str) -> bool {
    let id = gemini_model_id(model);
    (id.contains("gemini-2.5") || id.contains("gemini-2.0-flash-thinking")) && !id.contains("image")
}

const THINKING_LEVELS: [&str; 5] = ["minimal", "low", "medium", "high", "xhigh"];

/// The thinking levels each model accepts, as `gemini_policy.GEMINI_THINKING_LEVEL_SUPPORT` (Google's
/// "Controlling thinking" table, checked 2026-12-22). Other models follow the family rules in
/// [`supported_thinking_levels`].
const THINKING_LEVEL_SUPPORT: [(&str, &[&str]); 14] = [
    ("gemini-helium", &["minimal", "low", "medium", "high", "xhigh"]),
    ("gemini-4-carbon", &["low", "medium", "high"]),
    ("gemini-4-argon", &["low", "medium", "high"]),
    ("gemini-4-neon", &["low", "medium", "high", "xhigh"]),
    ("gemini-4-hydrogen", &["low", "medium", "high", "xhigh"]),
    ("gemini-3.8-flash", &["low", "medium", "high"]),
    ("gemini-3.6-flash", &["minimal", "low", "medium", "high"]),
    ("gemini-3.5-flash-lite", &["minimal", "low", "medium", "high"]),
    ("gemini-3.1-pro-preview", &["low", "medium", "high"]),
    ("gemini-3.1-flash-lite", &["minimal", "low", "medium", "high"]),
    ("gemini-3.1-flash-lite-image", &["minimal", "high"]),
    ("gemini-3-flash-preview", &["minimal", "low", "medium", "high"]),
    ("gemini-3-pro-preview", &["low", "high"]),
    ("gemini-robotics-er-2-preview", &["minimal", "low", "medium", "high"]),
];

/// `gemini_supported_thinking_levels`: the levels `model` accepts (exact id, then without `-latest`
/// / with `-preview`, then the longest listed id it extends), else family rules. Empty for models
/// that do not use levels.
pub fn supported_thinking_levels(model: &str) -> &'static [&'static str] {
    let name = gemini_model_id(model);
    if !uses_thinking_level(&name) {
        return &[];
    }
    let stripped = name.strip_suffix("-latest").unwrap_or(&name);
    let listed = |id: &str| THINKING_LEVEL_SUPPORT.iter().find(|(key, _)| *key == id).map(|(_, levels)| *levels);
    if let Some(levels) =
        listed(&name).or_else(|| listed(stripped)).or_else(|| listed(&format!("{stripped}-preview")))
    {
        return levels;
    }
    let extends = |key: &str| stripped.strip_prefix(key).is_some_and(|rest| rest.starts_with('-'));
    if let Some((_, levels)) = THINKING_LEVEL_SUPPORT
        .iter()
        .filter(|(key, _)| extends(key) || key.strip_suffix("-preview").is_some_and(extends))
        .max_by_key(|(key, _)| key.len())
    {
        return levels;
    }
    if name.starts_with("gemini-robotics-er-") {
        return &["minimal", "low", "medium", "high"];
    }
    // an unlisted unnumbered id follows the newest family
    let version = gemini_version(&name).unwrap_or((4, 0));
    if version.0 >= 4 {
        return if name.contains("neon") || name.contains("hydrogen") {
            &["low", "medium", "high", "xhigh"]
        } else {
            &["low", "medium", "high"]
        };
    }
    if name.contains("image") && name.contains("flash-lite") {
        return &["minimal", "high"];
    }
    if name.contains("pro") && !name.contains("flash") {
        return if version == (3, 0) { &["low", "high"] } else { &["low", "medium", "high"] };
    }
    if version >= (3, 8) {
        return &["low", "medium", "high"];
    }
    &["minimal", "low", "medium", "high"]
}

/// `gemini_thinking_level`: the level to send for `model`. An unknown value becomes `high`; a level
/// the model does not accept becomes the nearest one it does (`xhigh` and `medium` `high`,
/// `minimal` `low`, `low` `minimal`).
pub fn thinking_level(model: &str, level: &str) -> &'static str {
    let level = level.trim().to_ascii_lowercase();
    let level = THINKING_LEVELS.iter().copied().find(|known| *known == level).unwrap_or("high");
    let supported = supported_thinking_levels(model);
    if supported.is_empty() || supported.contains(&level) {
        return level;
    }
    let (nearest, end) = match level {
        "minimal" => ("low", supported[0]),
        "low" => ("minimal", supported[0]),
        _ => ("high", supported[supported.len() - 1]),
    };
    if supported.contains(&nearest) { nearest } else { end }
}

/// `gemini_ignores_sampling`: Gemini 3.5 and later and unnumbered ids ignore temperature, top_p
/// and top_k; Gemini 3 and 3.1 still use them.
pub fn ignores_sampling(model: &str) -> bool {
    gemini_version(model).is_some_and(|v| v >= (3, 5)) || is_unnumbered_gemini(model)
}

/// `uses_gemini_long_decode`: Gemini 4 and later continue past one hop.
pub fn uses_long_decode(model: &str) -> bool {
    gemini_version(model).is_some_and(|(major, _)| major >= 4)
}

/// `gemini_long_decode(model, max_output_tokens, mode)`: `(enabled, reason)`.
pub fn gemini_long_decode(model: &str, max_output_tokens: Option<u32>, mode: &str) -> (bool, Option<String>) {
    let mode = mode.trim().to_ascii_lowercase();
    let mode = if matches!(mode.as_str(), "auto" | "off" | "on") { mode } else { "auto".into() };
    if mode == "off" || !uses_long_decode(model) {
        return (false, None);
    }
    if mode == "on" {
        return (true, Some("Long Decode is On".into()));
    }
    let limit = max_output_tokens.unwrap_or(0);
    if limit > HOP_TOKENS {
        return (
            true,
            Some(format!(
                "Long Decode is Auto and the output token limit {limit} is above {HOP_TOKENS}"
            )),
        );
    }
    (false, None)
}

/// Long Decode for one request: the per-key `automatic_continuation` custom parameter, else the
/// `gemini_long_decode` setting (env `GEMINI_LONG_DECODE`, default Auto).
pub fn for_request(req: &CompletionRequest) -> (bool, Option<String>) {
    if let Some(v) = req
        .extra_params
        .as_ref()
        .and_then(|p| p.get("automatic_continuation"))
        .and_then(Value::as_bool)
    {
        return (v, v.then(|| "automatic_continuation custom parameter".to_string()));
    }
    let mode = req.setting("gemini_long_decode", "GEMINI_LONG_DECODE", "auto");
    gemini_long_decode(&req.model, req.max_tokens, &mode)
}

/// The resumable continuation token of a hop (`should_continue_generation`): its token while the
/// finish reason is `CONTINUATION` (or none yet), and only when it is new.
pub fn next_token(finish_reason: Option<&str>, token: Option<&str>, previous: Option<&str>) -> Option<String> {
    let token = token.map(str::trim).filter(|t| !t.is_empty())?;
    let resumable = match finish_reason {
        None => true,
        Some(fr) => fr.eq_ignore_ascii_case("CONTINUATION"),
    };
    (resumable && Some(token) != previous).then(|| token.to_string())
}

/// Adds a hop to the answer so far: text, thinking and raw text are joined, usage is summed (each
/// hop is a separate request), the finish reason is the last hop's. With `text_from_raw` the raw
/// text is the model's own text and the answer is cleaned again from the joined raw text (thinking
/// tags may span hops); otherwise the hops' texts are joined.
pub fn merge_hop(acc: &mut CompletionResponse, hop: CompletionResponse, text_from_raw: bool) {
    acc.raw_text.push_str(&hop.raw_text);
    acc.thinking_text.push_str(&hop.thinking_text);
    if text_from_raw {
        acc.text = extract_thinking_and_content(&acc.raw_text).0;
    } else {
        acc.text.push_str(&hop.text);
    }
    let add = |a: Option<u64>, b: Option<u64>| match (a, b) {
        (None, None) => None,
        (x, y) => Some(x.unwrap_or(0) + y.unwrap_or(0)),
    };
    acc.input_tokens = add(acc.input_tokens, hop.input_tokens);
    acc.output_tokens = add(acc.output_tokens, hop.output_tokens);
    acc.reasoning_tokens = add(acc.reasoning_tokens, hop.reasoning_tokens);
    acc.cached_tokens = add(acc.cached_tokens, hop.cached_tokens);
    acc.finish_reason = hop.finish_reason;
    acc.forced_truncated |= hop.forced_truncated;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_gemini_versions_like_glossarion() {
        assert_eq!(gemini_version("gemini-3-flash"), Some((3, 0)));
        assert_eq!(gemini_version("gemini/gemini-2.5-pro"), Some((2, 5)));
        assert_eq!(gemini_version("gemini-4-carbon"), Some((4, 0)));
        assert_eq!(gemini_version("models/gemini-4"), Some((4, 0)));
        assert_eq!(gemini_version("vertex/gemini-4.1-neon@001"), Some((4, 1)));
        assert_eq!(gemini_version("my-gemini-4-proxy"), None);
        assert_eq!(gemini_version("gemini-exp-1206"), None);
        assert_eq!(gemini_version("gpt-4o"), None);
    }

    #[test]
    fn long_decode_modes_follow_gemini_policy() {
        assert_eq!(gemini_long_decode("gemini-4-carbon", Some(128_000), "auto").0, true);
        assert_eq!(gemini_long_decode("gemini-4-carbon", Some(65_536), "auto").0, false);
        assert_eq!(gemini_long_decode("gemini-4-carbon", Some(1_000), "on").0, true);
        assert_eq!(gemini_long_decode("gemini-4-carbon", Some(128_000), "off").0, false);
        assert_eq!(gemini_long_decode("gemini-3-pro", Some(128_000), "on").0, false);
        assert_eq!(gemini_long_decode("gemini-4-carbon", Some(128_000), "bogus").0, true);
    }

    #[test]
    fn the_custom_parameter_wins() {
        let mut req = CompletionRequest {
            model: "gemini-4-argon".into(),
            max_tokens: Some(128_000),
            ..Default::default()
        };
        req.provider_settings.insert("gemini_long_decode".into(), "off".into());
        assert!(!for_request(&req).0);
        req.provider_settings.insert("gemini_long_decode".into(), "auto".into());
        assert!(for_request(&req).0);
        let mut extra = serde_json::Map::new();
        extra.insert("automatic_continuation".into(), Value::Bool(false));
        req.extra_params = Some(extra);
        assert!(!for_request(&req).0);
    }

    #[test]
    fn unnumbered_gemini_ids_are_handled_like_gemini_3_and_later() {
        for model in ["gemini-helium", "models/gemini-helium-preview", "vertex/gemini-helium@001"] {
            assert!(is_unnumbered_gemini(model), "{model}");
            assert!(uses_thinking_level(model), "{model}");
            assert!(ignores_sampling(model), "{model}");
            assert!(!uses_long_decode(model), "{model}");
        }
        for model in ["gemini-pro", "gemini-pro-vision", "gemini-flash-latest", "gemini-exp-1206",
                      "gemini-embedding-001", "gemini-2.5-pro", "gemma-4", "gpt-4o"] {
            assert!(!is_unnumbered_gemini(model), "{model}");
            assert!(!uses_thinking_level(model), "{model}");
            assert!(!ignores_sampling(model), "{model}");
        }
        assert!(uses_thinking_level("gemini-4-argon") && ignores_sampling("gemini-4-argon"));
        assert!(uses_thinking_level("gemini-3.1-pro-preview") && !ignores_sampling("gemini-3.1-pro-preview"));
        assert!(uses_thinking_level("gemini-robotics-er-2-preview"));
    }

    #[test]
    fn thinking_levels_follow_gemini_policy() {
        for (model, level, sent) in [
            ("gemini-helium", "xhigh", "xhigh"),
            ("models/gemini-helium", "minimal", "minimal"),
            ("gemini-4-hydrogen", "XHIGH", "xhigh"),
            ("gemini-4-neon-latest", "xhigh", "xhigh"),
            ("gemini-4-neon", "minimal", "low"),
            ("gemini-4-argon", "xhigh", "high"),
            ("gemini-krypton", "xhigh", "high"),
            ("gemini-3-pro-preview-11-2025", "medium", "high"),
            ("gemini-3-flash", "xhigh", "high"),
            ("gemini-3-flash", "minimal", "minimal"),
            ("gemini-3.1-flash-lite-image", "low", "minimal"),
            ("gemini-4-argon", "nonsense", "high"),
        ] {
            assert_eq!(thinking_level(model, level), sent, "{model} {level}");
        }
        assert!(supported_thinking_levels("gemini-2.5-pro").is_empty());
    }

    #[test]
    fn continues_only_on_a_new_token() {
        assert_eq!(next_token(Some("CONTINUATION"), Some("abc"), None), Some("abc".into()));
        assert_eq!(next_token(None, Some("abc"), None), Some("abc".into()));
        assert_eq!(next_token(Some("CONTINUATION"), Some("abc"), Some("abc")), None);
        assert_eq!(next_token(Some("STOP"), Some("abc"), None), None);
        assert_eq!(next_token(Some("CONTINUATION"), None, None), None);
    }

    #[test]
    fn hops_are_joined_and_usage_summed() {
        let mut acc = CompletionResponse {
            raw_text: "Hello ".into(),
            text: "Hello".into(),
            input_tokens: Some(10),
            output_tokens: Some(65_536),
            finish_reason: Some("CONTINUATION".into()),
            ..Default::default()
        };
        merge_hop(
            &mut acc,
            CompletionResponse {
                raw_text: "world".into(),
                input_tokens: Some(10),
                output_tokens: Some(5),
                finish_reason: Some("STOP".into()),
                ..Default::default()
            },
            true,
        );
        assert_eq!(acc.text, "Hello world");
        assert_eq!(acc.input_tokens, Some(20));
        assert_eq!(acc.output_tokens, Some(65_541));
        assert_eq!(acc.finish_reason.as_deref(), Some("STOP"));
    }
}
