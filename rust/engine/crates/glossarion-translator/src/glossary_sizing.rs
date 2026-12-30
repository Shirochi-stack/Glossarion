//! Glossary request sizing and extraction context, as PySide6's extractor sizes them
//! (extract_glossary_from_epub.py):
//!
//! - the output limit of an extraction request (`_effective_glossary_output_limit`):
//!   `glossary_max_output_tokens` (-1: the main `max_output_tokens`), lowered to the smallest limit
//!   of the enabled keys of the glossary key pool (or the multi-key pool) while it is on;
//! - the refinement output limit (`_refinement_pool_output_limit`) and input budget
//!   (`_compute_safe_input_tokens` with the main effective compression factor);
//! - Partial B2's entries per request (TransateKRtoEN `_partial_b2_entries_per_request`);
//! - the extraction context history (`manual_context_limit` exchanges, HistoryManager's rolling
//!   window, `trim_context_history`).

use std::path::{Path, PathBuf};

use glossarion_core::config::ConfigStore;
use glossarion_providers::ChatMessage;
use serde_json::{json, Value};

use crate::tsettings::{effective_compression_factor, Settings};

/// A configured key pool (`glossary_keys`, `multi_api_keys`, ...): a JSON list, or its JSON text.
fn key_pool(config: &ConfigStore, key: &str) -> Vec<Value> {
    match config.get(key).ok().flatten() {
        Some(Value::Array(a)) => a,
        Some(Value::String(s)) => match serde_json::from_str::<Value>(&s) {
            Ok(Value::Array(a)) => a,
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

fn positive_int(v: Option<&Value>) -> Option<i64> {
    let n = match v? {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }?;
    (n > 0).then_some(n)
}

/// `_pool_output_limit_override`: the smallest output limit of the enabled keys (a key without its
/// own `individual_output_token_limit` counts as `global_limit`); None when no key is enabled.
/// A key added in this app's key editor keeps its limit as `max_output_tokens`
/// (`profiles::add_pool_key`), read the same way as in `tsettings::translation_output_routes`.
pub fn pool_output_limit_override(keys: &[Value], global_limit: i64) -> Option<i64> {
    keys.iter()
        .filter(|k| k.is_object())
        .filter(|k| k.get("enabled").and_then(Value::as_bool).unwrap_or(true))
        .map(|k| {
            positive_int(k.get("individual_output_token_limit"))
                .or_else(|| positive_int(k.get("max_output_tokens")))
                .unwrap_or(global_limit)
        })
        .min()
}

/// The main output token limit (`max_output_tokens`, default 128000).
fn main_output_limit(config: &ConfigStore) -> i64 {
    let main = Settings::new(config).int("max_output_tokens", 128_000);
    if main > 0 {
        main
    } else {
        128_000
    }
}

/// The configured glossary output limit, before any key pool or provider lowers it:
/// `glossary_max_output_tokens` when positive, else the main output limit. PySide6 picks the Auto
/// glossary compression factor from this limit (`settings_rules.apply_glossary_auto_compression`).
pub fn glossary_configured_output_limit(config: &ConfigStore) -> i64 {
    let own = Settings::new(config).int("glossary_max_output_tokens", -1);
    if own > 0 {
        own
    } else {
        main_output_limit(config)
    }
}

/// `_effective_glossary_output_limit`: `glossary_max_output_tokens` when positive, else the main
/// output limit; then, with "Use glossary keys" on, the glossary pool's limit, else with the
/// multi-key pool on, that pool's limit.
pub fn glossary_output_limit(config: &ConfigStore) -> i64 {
    let s = Settings::new(config);
    let effective = glossary_configured_output_limit(config);
    let pool = if s.boolean("use_glossary_keys", false) {
        pool_output_limit_override(&key_pool(config, "glossary_keys"), effective)
    } else if s.boolean("use_multi_api_keys", false) {
        pool_output_limit_override(&key_pool(config, "multi_api_keys"), effective)
    } else {
        None
    };
    pool.unwrap_or(effective)
}

/// `_refinement_pool_output_limit`: the refinement key pool's limit while it is on, else `fallback`.
pub fn refinement_output_limit(config: &ConfigStore, fallback: i64) -> i64 {
    if Settings::new(config).boolean("use_glossary_refinement_keys", false) {
        if let Some(limit) =
            pool_output_limit_override(&key_pool(config, "glossary_refinement_keys"), fallback)
        {
            return limit;
        }
    }
    fallback
}

/// `_compute_safe_input_tokens`: `max(1000, (output - 500) / factor)` (a factor of 0 or less is
/// treated as 1e-12, an output of 0 or less as 65536).
pub fn safe_input_tokens(max_output_tokens: i64, compression_factor: f64) -> usize {
    let effective = if max_output_tokens <= 0 { 65_536 } else { max_output_tokens };
    let cf = if compression_factor <= 0.0 { 0.000_000_000_001 } else { compression_factor };
    (((effective - 500) as f64 / cf) as i64).max(1000) as usize
}

/// The refinement request sizing: `(output limit, input budget, compression factor)`. The factor is
/// GLOSSARY_REFINEMENT_COMPRESSION_FACTOR, the main effective compression factor
/// (`compression_factor`, or the Auto table while Auto Compression Factor is on).
pub fn refinement_sizing(config: &ConfigStore) -> (i64, usize, f64) {
    let output = refinement_output_limit(config, glossary_output_limit(config));
    let factor = effective_compression_factor(config);
    (output, safe_input_tokens(output, factor), factor)
}

/// `_partial_b2_entries_per_request`: `partial_b2_entries_per_request` when positive, else
/// automatic: `max(10, (effective output limit / compression factor) // 50)`. The output limit is
/// `get_effective_output_limit` (the smallest per-key limit of the translation routes, lowered to a
/// limit a provider reported); a stored factor of 0 or less becomes 1e-12, as
/// `get_effective_compression_factor` returns it.
pub fn partial_b2_entries_per_request(config: &ConfigStore) -> usize {
    let s = Settings::new(config);
    let configured = s.int("partial_b2_entries_per_request", -1);
    if configured > 0 {
        return configured as usize;
    }
    let max_out = {
        let m = crate::tsettings::effective_output_limit(config) as i64;
        if m <= 0 {
            8192
        } else {
            m
        }
    };
    let cf = {
        let f = effective_compression_factor(config);
        if f <= 0.0 {
            0.000_000_000_001
        } else {
            f
        }
    };
    let available = (max_out as f64 / cf) as i64;
    (available / 50).max(10) as usize
}

// ---------------------------------------------------------------------------------------------
// Extraction context history
// ---------------------------------------------------------------------------------------------

/// "Manual Context Limit": how many earlier extraction exchanges a glossary request remembers
/// (GLOSSARY_CONTEXT_LIMIT, default 5; 0 or less keeps none).
pub fn context_limit(config: &ConfigStore) -> i64 {
    Settings::new(config).int("manual_context_limit", 5)
}

/// `{file_base}_glossary_history.json` beside the book's glossary.
pub fn history_path(output_folder: &Path, source_path: &str) -> PathBuf {
    let stem = Path::new(source_path)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "book".into());
    output_folder.join(format!("{stem}_glossary_history.json"))
}

/// The saved history (`[{role, content}, ...]`); empty when missing or unreadable.
pub fn load_history(path: &Path) -> Vec<ChatMessage> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|m| {
            Some(ChatMessage {
                role: m.get("role")?.as_str()?.to_string(),
                content: m.get("content").and_then(Value::as_str).unwrap_or("").to_string(),
            })
        })
        .collect()
}

/// `HistoryManager.append_to_history` with the rolling window (PySide6 forces it on): at the limit
/// only the last `limit - 1` exchanges stay, then the new exchange is added. A limit of 0 or less
/// keeps no history.
pub fn append_exchange(history: &mut Vec<ChatMessage>, user: &str, assistant: &str, limit: i64) {
    if limit <= 0 {
        history.clear();
        return;
    }
    if (history.len() / 2) as i64 >= limit {
        let keep = ((limit - 1) * 2) as usize;
        let drop = history.len().saturating_sub(keep);
        history.drain(..drop);
    }
    history.push(ChatMessage { role: "user".into(), content: user.to_string() });
    history.push(ChatMessage { role: "assistant".into(), content: assistant.to_string() });
}

/// Writes the history (temp file, then rename).
pub fn save_history(path: &Path, history: &[ChatMessage]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let items: Vec<Value> = history
        .iter()
        .map(|m| json!({"role": m.role, "content": m.content}))
        .collect();
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&Value::Array(items)).unwrap_or_default())?;
    std::fs::rename(&tmp, path)
}

/// Models that keep their thought signatures (`trim_context_history`): their earlier answers are
/// sent as they are, one assistant message each.
pub fn is_thought_signature_model(model_spec: &str) -> bool {
    let m = model_spec.to_lowercase();
    m.contains("gemini-3")
        // Gemini 4, unnumbered ids (gemini-helium) and the rest of the level-based models
        || glossarion_providers::long_decode::uses_thinking_level(&m)
        || m.contains("gemini-exp-1206")
        || m.contains("gemini-2.0-flash-thinking")
        || (m.starts_with("vertex/") && m.contains("thinking"))
}

/// `trim_context_history` with the rolling window: the context messages a request carries from the
/// saved history. At the limit the last `limit - 1` exchanges are used. Thought-signature models
/// get each earlier answer as its own assistant message; other models one assistant message of
/// MEMORY blocks (the source text is never sent back).
pub fn context_messages(history: &[ChatMessage], limit: i64, model_spec: &str) -> Vec<ChatMessage> {
    let exchanges = history.iter().filter(|m| m.role == "user").count() as i64;
    let mut slice: &[ChatMessage] = history;
    if limit > 0 && exchanges >= limit {
        let keep = if limit > 1 { ((limit - 1) * 2) as usize } else { 0 };
        slice = &history[history.len().saturating_sub(keep)..];
    }
    if is_thought_signature_model(model_spec) {
        return slice
            .iter()
            .filter(|m| m.role == "assistant")
            .cloned()
            .collect();
    }
    let mut blocks: Vec<String> = Vec::new();
    let mut i = 0;
    while i < slice.len() {
        let user = slice.get(i).filter(|m| m.role == "user");
        let assistant = slice.get(i + 1).filter(|m| m.role == "assistant");
        if let (Some(_), Some(a)) = (user, assistant) {
            let text = a.content.trim();
            if !text.is_empty() {
                blocks.push(format!(
                    "[MEMORY - PREVIOUSLY EXTRACTED GLOSSARY]\nThese are previously extracted glossary entries provided for context only.\nBuild upon these but do NOT repeat these entries verbatim in your response.\n\n{text}\n\n[END MEMORY BLOCK]\n"
                ));
            }
        }
        i += 2;
    }
    if blocks.is_empty() {
        return Vec::new();
    }
    vec![ChatMessage { role: "assistant".into(), content: blocks.join("\n") }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;

    #[test]
    fn thought_signature_models_include_gemini_4_and_unnumbered_ids() {
        for model in ["gemini-3-flash", "antigravity-gemini-3-flash", "gemini-4-argon", "vertex/gemini-4-neon",
                      "gemini-helium", "gemini-exp-1206", "gemini-flash-latest"] {
            assert!(is_thought_signature_model(model), "{model}");
        }
        for model in ["gemini-2.5-pro", "gpt-4o"] {
            assert!(!is_thought_signature_model(model), "{model}");
        }
    }

    fn cfg(pairs: &[(&str, Value)]) -> ConfigStore {
        let c = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut m = serde_json::Map::new();
        for (k, v) in pairs {
            m.insert((*k).into(), v.clone());
        }
        c.patch(&m).unwrap();
        c
    }

    #[test]
    fn output_limit_falls_back_to_the_main_limit_and_follows_the_pool() {
        assert_eq!(glossary_output_limit(&cfg(&[])), 128_000);
        assert_eq!(glossary_output_limit(&cfg(&[("max_output_tokens", json!(16000))])), 16_000);
        assert_eq!(
            glossary_output_limit(&cfg(&[("glossary_max_output_tokens", json!(9000))])),
            9000
        );
        let keys = json!([
            {"api_key": "a", "individual_output_token_limit": 4000},
            {"api_key": "b"},
            {"api_key": "c", "individual_output_token_limit": 1000, "enabled": false}
        ]);
        let c = cfg(&[
            ("glossary_max_output_tokens", json!(9000)),
            ("use_glossary_keys", json!(true)),
            ("glossary_keys", keys.clone()),
        ]);
        assert_eq!(glossary_output_limit(&c), 4000);
        // the multi-key pool counts only while the glossary pool is off
        let c = cfg(&[("use_multi_api_keys", json!(true)), ("multi_api_keys", keys)]);
        assert_eq!(glossary_output_limit(&c), 4000);
        let c = cfg(&[("use_multi_api_keys", json!(true)), ("multi_api_keys", json!([]))]);
        assert_eq!(glossary_output_limit(&c), 128_000);
        // a key saved by this app's key editor keeps its limit as max_output_tokens
        let c = cfg(&[
            ("use_glossary_keys", json!(true)),
            ("glossary_keys", json!([{"api_key": "a", "max_output_tokens": 6000}])),
        ]);
        assert_eq!(glossary_output_limit(&c), 6000);
    }

    #[test]
    fn refinement_budget_uses_the_main_compression_factor() {
        // auto on: 128000 -> factor 3.0
        let (out, budget, cf) = refinement_sizing(&cfg(&[]));
        assert_eq!((out, cf), (128_000, 3.0));
        assert_eq!(budget, ((128_000 - 500) as f64 / 3.0) as usize);
        let c = cfg(&[
            ("auto_compression_factor", json!(false)),
            ("compression_factor", json!(2.0)),
            ("glossary_max_output_tokens", json!(8500)),
        ]);
        let (out, budget, cf) = refinement_sizing(&c);
        assert_eq!((out, budget, cf), (8500, 4000, 2.0));
        let c = cfg(&[
            ("auto_compression_factor", json!(false)),
            ("compression_factor", json!(2.0)),
            ("use_glossary_refinement_keys", json!(true)),
            ("glossary_refinement_keys", json!([{"individual_output_token_limit": 2500}])),
        ]);
        assert_eq!(refinement_sizing(&c).1, 1000);
        assert_eq!(safe_input_tokens(1200, 1.0), 1000);
    }

    #[test]
    fn partial_b2_batch_size_is_automatic_at_minus_one() {
        // 128000 / 3.0 = 42666 -> 853
        assert_eq!(partial_b2_entries_per_request(&cfg(&[])), 853);
        let c = cfg(&[("max_output_tokens", json!(8192))]);
        // auto factor 1.5: 5461 / 50 = 109
        assert_eq!(partial_b2_entries_per_request(&c), 109);
        let c = cfg(&[
            ("max_output_tokens", json!(1000)),
            ("auto_compression_factor", json!(false)),
            ("compression_factor", json!(3.0)),
        ]);
        assert_eq!(partial_b2_entries_per_request(&c), 10);
        let c = cfg(&[("partial_b2_entries_per_request", json!(120))]);
        assert_eq!(partial_b2_entries_per_request(&c), 120);
        // get_effective_output_limit: the Multi API Keys' smallest limit (16000), factor still from
        // the main 128000 (3.0): 5333 / 50 = 106
        let c = cfg(&[
            ("use_multi_api_keys", json!(true)),
            (
                "multi_api_keys",
                json!([{"api_key": "a", "model": "openai/gpt-4o", "individual_output_token_limit": 16000}]),
            ),
        ]);
        assert_eq!(partial_b2_entries_per_request(&c), 106);
        // a stored factor of 0 drops out (1e-12), it does not become 3.0
        let c = cfg(&[
            ("auto_compression_factor", json!(false)),
            ("compression_factor", json!(0.0)),
        ]);
        assert!(partial_b2_entries_per_request(&c) > 1_000_000);
    }

    #[test]
    fn history_keeps_a_rolling_window_of_exchanges() {
        assert_eq!(context_limit(&cfg(&[])), 5);
        let mut h = Vec::new();
        for i in 0..4 {
            append_exchange(&mut h, &format!("src{i}"), &format!("out{i}"), 3);
        }
        // at the limit only the last 2 exchanges stay before the new one is added
        assert_eq!(h.len(), 6);
        assert_eq!(h[0].content, "src1");
        assert_eq!(h[5].content, "out3");
        append_exchange(&mut h, "x", "y", 0);
        assert!(h.is_empty());
    }

    #[test]
    fn context_is_one_memory_message_or_raw_answers() {
        let mut h = Vec::new();
        for i in 0..3 {
            append_exchange(&mut h, &format!("src{i}"), &format!("out{i}"), 5);
        }
        let msgs = context_messages(&h, 3, "openai/gpt-4o");
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].role, "assistant");
        // 3 exchanges at a limit of 3: the last 2 are sent, the source text never is
        assert!(!msgs[0].content.contains("out0"));
        assert!(msgs[0].content.contains("out1") && msgs[0].content.contains("out2"));
        assert!(!msgs[0].content.contains("src"));
        assert!(msgs[0].content.starts_with("[MEMORY - PREVIOUSLY EXTRACTED GLOSSARY]\n"));
        assert_eq!(msgs[0].content.matches("[END MEMORY BLOCK]\n").count(), 2);
        let msgs = context_messages(&h, 5, "gemini/gemini-3-pro");
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[2].content, "out2");
        assert!(context_messages(&[], 5, "x").is_empty());
    }

    #[test]
    fn history_round_trips_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = history_path(dir.path(), "C:/books/My Book.epub");
        assert!(path.ends_with("My Book_glossary_history.json"));
        let mut h = Vec::new();
        append_exchange(&mut h, "a", "b", 5);
        save_history(&path, &h).unwrap();
        let back = load_history(&path);
        assert_eq!(back.len(), 2);
        assert_eq!(back[1].content, "b");
    }
}
