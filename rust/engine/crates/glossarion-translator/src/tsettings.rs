//! Translation settings read the way Glossarion reads them, and the request texts they control.
//!
//! The engine used to hard-code several request texts and defaults. Every text here is a setting
//! the user can edit; its default is the taxonomy default (copied from Glossarion's own defaults),
//! so an untouched setting behaves exactly as it does in the PySide6 app. The message layouts
//! (which role carries what) follow `src/TransateKRtoEN.py`.
use crate::chunker::{strip_tags, top_level_nodes};
use glossarion_core::config::ConfigStore;
use glossarion_core::glossary::{GlossaryInjection, GlossaryStore};
use glossarion_core::glossary_request::GlossaryRequest;
use glossarion_providers::ChatMessage;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::OnceLock;

/// `DEFAULT_SINGLE_PASS_GLOSSARY_HEADER_PROMPT` (`src/extract_glossary_from_epub.py`), also the taxonomy
/// default of `single_pass_glossary_header_prompt`; an empty setting means this text.
pub const DEFAULT_SINGLE_PASS_GLOSSARY_HEADER_PROMPT: &str = "You have two tasks for this request.\n\n1. Extract a translation glossary from the source text according to the glossary instructions.\n2. Translate the source text using the generated glossary and the translation instructions.\n\nRules:\n- Output the generated glossary first inside <glossary>...</glossary> tags.\n- Inside <glossary>, follow the glossary prompt's requested schema, fields, and formatting exactly.\n- Any glossary prompt instruction to return only CSV/JSON applies only inside the <glossary> block.\n- After </glossary>, output only the translated content.\n- The translation must use the generated glossary consistently while still following the active translation prompt.\n- A response that contains only the glossary is invalid; the full translation after </glossary> is mandatory.\n- Do not explain the process, mention these tasks, or add notes outside the required glossary block and translation.\n\n[Glossary Prompt]\n{glossary_prompt}\n\n[Translation Prompt]\n{translation_prompt}\n\n[Final Single-Pass Override]\nThe final answer must contain exactly:\n1. One <glossary>...</glossary> block.\n2. The complete translated source text immediately after </glossary>.\nDo not stop after the glossary.";

/// `build_single_pass_translation_system_prompt`: the line added when the header has no override block.
const SINGLE_PASS_FINAL_OVERRIDE: &str = "\n\n[Final Single-Pass Override]\nThe final answer must contain exactly one <glossary>...</glossary> block followed immediately by the complete translated source text. Any instruction inside the glossary prompt to return only CSV/JSON applies only inside <glossary>; do not stop after the glossary.";

/// The instruction `generate_rolling_summary` appends to the summary system prompt.
const ROLLING_SUMMARY_INSTRUCTION: &str = "\n\n[Instruction: Update the rolling summary using any prior summary context provided, plus the newly provided translated text. Do not include warnings or explanations.]";

fn taxonomy_defaults() -> &'static HashMap<String, Value> {
    static MAP: OnceLock<HashMap<String, Value>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map: HashMap<String, Value> = HashMap::new();
        let mut add = |item: &Value| {
            if let (Some(key), Some(def)) = (item.get("key").and_then(|v| v.as_str()), item.get("default")) {
                if !def.is_null() {
                    map.entry(key.to_string()).or_insert_with(|| def.clone());
                }
            }
        };
        if let Ok(root) = serde_json::from_str::<Value>(glossarion_core::taxonomy::TAXONOMY_JSON) {
            if let Some(cats) = root.get("categories").and_then(|v| v.as_array()) {
                for cat in cats {
                    for sub in cat.get("subtabs").and_then(|v| v.as_array()).into_iter().flatten() {
                        for item in sub.get("settings").and_then(|v| v.as_array()).into_iter().flatten() {
                            add(item);
                        }
                    }
                }
            }
            for item in root.get("hidden").and_then(|v| v.as_array()).into_iter().flatten() {
                add(item);
            }
        }
        map
    })
}

/// The default the Settings screen shows for `key` (from `taxonomy.json`), if it has one.
pub fn taxonomy_default(key: &str) -> Option<&'static Value> {
    taxonomy_defaults().get(key)
}

/// Typed access to the config store that falls back to the Settings screen default, so the engine
/// agrees with what the UI shows for a setting nobody has touched.
pub struct Settings<'a> {
    cfg: &'a ConfigStore,
}

impl<'a> Settings<'a> {
    pub fn new(cfg: &'a ConfigStore) -> Self {
        Self { cfg }
    }

    /// The stored value, or the taxonomy default when nothing is stored.
    pub fn value(&self, key: &str) -> Option<Value> {
        match self.cfg.get(key).ok().flatten() {
            Some(v) if !v.is_null() => Some(v),
            _ => taxonomy_default(key).cloned(),
        }
    }

    /// Only what the user stored (no default).
    fn stored(&self, key: &str) -> Option<Value> {
        self.cfg.get(key).ok().flatten().filter(|v| !v.is_null())
    }

    pub fn string(&self, key: &str, fallback: &str) -> String {
        match self.value(key) {
            Some(Value::String(s)) => s,
            Some(Value::Number(n)) => n.to_string(),
            Some(Value::Bool(b)) => b.to_string(),
            _ => fallback.to_string(),
        }
    }

    /// A prompt text: the stored text when it is not blank, otherwise the default (taxonomy, then `fallback`).
    pub fn prompt(&self, key: &str, fallback: &str) -> String {
        if let Some(Value::String(s)) = self.stored(key) {
            if !s.trim().is_empty() {
                return s;
            }
        }
        match taxonomy_default(key) {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            _ => fallback.to_string(),
        }
    }

    /// Like [`Settings::prompt`], but an explicitly stored blank text stays blank (Glossarion's
    /// `_explicit_blank_prompt_value`: header/footer prompts may be emptied on purpose).
    pub fn prompt_allow_blank(&self, key: &str, fallback: &str) -> String {
        if let Some(Value::String(s)) = self.stored(key) {
            return s;
        }
        match taxonomy_default(key) {
            Some(Value::String(s)) => s.clone(),
            _ => fallback.to_string(),
        }
    }

    pub fn boolean(&self, key: &str, fallback: bool) -> bool {
        match self.value(key) {
            Some(Value::Bool(b)) => b,
            Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(fallback),
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" | "on" => true,
                "false" | "0" | "no" | "off" => false,
                _ => fallback,
            },
            _ => fallback,
        }
    }

    pub fn int(&self, key: &str, fallback: i64) -> i64 {
        match self.value(key) {
            Some(Value::Number(n)) => n
                .as_i64()
                .or_else(|| n.as_f64().map(|f| f.round() as i64))
                .unwrap_or(fallback),
            Some(Value::String(s)) => s
                .trim()
                .parse::<i64>()
                .ok()
                .or_else(|| s.trim().parse::<f64>().ok().map(|f| f.round() as i64))
                .unwrap_or(fallback),
            Some(Value::Bool(b)) => i64::from(b),
            _ => fallback,
        }
    }

    pub fn float(&self, key: &str, fallback: f64) -> f64 {
        match self.value(key) {
            Some(Value::Number(n)) => n.as_f64().unwrap_or(fallback),
            Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(fallback),
            _ => fallback,
        }
    }

    /// The Context Mode in effect: the explicit `context_mode` when valid, otherwise derived from the
    /// legacy `use_rolling_summary` / `rolling_summary_mode` / `contextual` keys, exactly as the Translate
    /// and Settings screens derive it.
    pub fn context_mode(&self) -> String {
        let explicit = self
            .stored("context_mode")
            .and_then(|v| v.as_str().map(|s| s.to_string()))
            .unwrap_or_default();
        derive_context_mode(
            &explicit,
            self.boolean("use_rolling_summary", false),
            &self.string("rolling_summary_mode", "replace"),
            self.boolean("contextual", false),
        )
        .to_string()
    }
}

/// `deriveContextMode` of the Translate screen (`TranslateWorkspace.tsx`).
pub fn derive_context_mode(
    explicit: &str,
    use_rolling_summary: bool,
    rolling_summary_mode: &str,
    contextual: bool,
) -> &'static str {
    match explicit.trim().to_ascii_lowercase().as_str() {
        "off" => return "off",
        "contextual_history" => return "contextual_history",
        "rolling_summary_replace" => return "rolling_summary_replace",
        "rolling_summary_append" => return "rolling_summary_append",
        _ => {}
    }
    if use_rolling_summary {
        if rolling_summary_mode.trim().eq_ignore_ascii_case("append") {
            "rolling_summary_append"
        } else {
            "rolling_summary_replace"
        }
    } else if contextual {
        "contextual_history"
    } else {
        "off"
    }
}

/// Everything the translation phase reads from settings, resolved once per run.
#[derive(Debug, Clone)]
pub struct TranslateSettings {
    pub context_mode: String,
    pub history_limit: usize,
    pub history_rolling: bool,
    pub include_source_in_history: bool,
    pub summary_exchanges: usize,
    pub summary_max_entries: usize,
    /// `rolling_summary_max_tokens`; -1 means the main Max Output Tokens.
    pub summary_max_tokens: i64,
    pub summary_role: String,
    pub summary_system_prompt: String,
    pub summary_user_prompt: String,
    pub append_glossary: bool,
    pub append_glossary_prompt: String,
    pub chunk_prompt_enabled: bool,
    pub chunk_prompt: String,
    pub chunk_prompt_role: String,
    pub include_previous_chunk: bool,
    pub previous_chunk_limit: i64,
    pub break_split_count: Option<usize>,
    pub batch_enabled: bool,
    pub batch_size: usize,
    pub batching_mode: String,
    pub batch_group_size: usize,
    pub request_merging: bool,
    pub request_merge_count: usize,
    pub split_the_merge: bool,
    pub disable_merge_fallback: bool,
    pub retry_split_failed: bool,
    pub split_failed_retry_attempts: usize,
    pub single_pass_header: String,
}

impl TranslateSettings {
    pub fn load(cfg: &ConfigStore) -> Self {
        let s = Settings::new(cfg);
        let break_split = s
            .string("break_split_count", "")
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|n| *n > 0);
        let mut batching_mode = s.string("batching_mode", "aggressive").trim().to_ascii_lowercase();
        if !matches!(batching_mode.as_str(), "direct" | "conservative" | "aggressive") {
            batching_mode = "direct".into();
        }
        // Backwards compatibility with the old CONSERVATIVE_BATCHING switch.
        if s.boolean("conservative_batching", false) {
            batching_mode = "conservative".into();
        }
        let group_size = s
            .int(
                "batch_group_size",
                s.int("conservative_batch_multiplier", 3),
            )
            .clamp(1, 64) as usize;
        let role = s.string("translation_chunk_prompt_role", "assistant").trim().to_ascii_lowercase();
        let chunk_role = if matches!(role.as_str(), "system" | "assistant" | "user") {
            role
        } else {
            "assistant".into()
        };
        let summary_role = s.string("summary_role", "system").trim().to_ascii_lowercase();
        let summary_role = if matches!(summary_role.as_str(), "system" | "user" | "both") {
            summary_role
        } else {
            "both".into()
        };
        Self {
            context_mode: s.context_mode(),
            history_limit: s.int("translation_history_limit", 2).clamp(0, 50) as usize,
            history_rolling: s.boolean("translation_history_rolling", true),
            include_source_in_history: s.boolean("include_source_in_history", false),
            summary_exchanges: s.int("rolling_summary_exchanges", 5).clamp(1, 100) as usize,
            summary_max_entries: s.int("rolling_summary_max_entries", 5).clamp(0, 200) as usize,
            summary_max_tokens: s.int("rolling_summary_max_tokens", -1),
            summary_role,
            summary_system_prompt: s.prompt(
                "rolling_summary_system_prompt",
                "You are a context summarization assistant. Create concise, informative summaries that preserve key story elements for translation continuity.",
            ),
            summary_user_prompt: s.prompt("rolling_summary_user_prompt", "{translations}"),
            append_glossary: s.boolean("append_glossary", true),
            append_glossary_prompt: s.prompt(
                "append_glossary_prompt",
                "- Follow this reference glossary for consistent translation (Do not output any raw entries):\n",
            ),
            chunk_prompt_enabled: s.boolean("enable_translation_chunk_prompt", false),
            chunk_prompt: s.prompt(
                "translation_chunk_prompt",
                "[This is part {chunk_idx}/{total_chunks}]. You must maintain the narrative flow with the previous chunks while following all system prompt guidelines previously mentioned.",
            ),
            chunk_prompt_role: chunk_role,
            include_previous_chunk: s.boolean("include_previous_chunk", false),
            previous_chunk_limit: s.int("previous_chunk_context_limit", 3).max(-1),
            break_split_count: break_split,
            batch_enabled: s.boolean("batch_translation", true)
                && s.boolean("enable_batch_translation", true),
            batch_size: s.int("batch_size", 5).clamp(1, 64) as usize,
            batching_mode,
            batch_group_size: group_size,
            request_merging: s.boolean("request_merging_enabled", false),
            request_merge_count: s.int("request_merge_count", 3).clamp(1, 50) as usize,
            split_the_merge: s.boolean("split_the_merge", true),
            disable_merge_fallback: s.boolean("disable_merge_fallback", true),
            retry_split_failed: s.boolean("retry_split_failed", true),
            split_failed_retry_attempts: s.int("split_failed_retry_attempts", 1).clamp(0, 10) as usize,
            single_pass_header: s.string("single_pass_glossary_header_prompt", ""),
        }
    }

    /// Chapters per dispatch group when the batching mode waits for a group to finish
    /// (`direct` waits for `batch_size`, `conservative` for `batch_size` x the group multiplier).
    /// `None` for `aggressive`, which keeps `batch_size` calls in flight continuously.
    pub fn dispatch_group_size(&self, concurrency: usize) -> Option<usize> {
        match self.batching_mode.as_str() {
            "conservative" => Some(concurrency.max(1) * self.batch_group_size.max(1)),
            "direct" => Some(concurrency.max(1)),
            _ => None,
        }
    }

    pub fn is_rolling_summary(&self) -> bool {
        self.context_mode.starts_with("rolling_summary")
    }

    pub fn is_summary_append(&self) -> bool {
        self.context_mode == "rolling_summary_append"
    }
}

/// Input chunk budget in tokens, as `get_chunk_budget_snapshot` computes it:
/// `max(1000, (max output tokens - 500) / compression factor)`. With Auto Compression Factor on the
/// factor comes from the output limit (`_update_auto_compression_factor`); with it off a Manual Chunk
/// Size wins, otherwise the stored Compression Factor is used.
///
/// The factor follows the Output Token Limit; the budget follows the cache-adjusted limit
/// (`cached_chunk_size`: the smallest per-key limit, lowered to what a provider said it accepts).
pub fn chunk_budget_tokens(cfg: &ConfigStore) -> usize {
    let s = Settings::new(cfg);
    let output_limit = effective_output_limit(cfg) as i64;
    let margin = 500i64;
    let minimum = 1000i64;
    let auto = s.boolean("auto_compression_factor", true);
    if !auto {
        let manual = s.int("manual_chunk_size", 0);
        if manual > 0 {
            return manual.max(minimum) as usize;
        }
    }
    let factor = effective_compression_factor(cfg);
    let factor = if factor <= 0.0 { 0.000_000_000_001 } else { factor };
    let raw = ((output_limit - margin) as f64 / factor) as i64;
    raw.max(minimum) as usize
}

/// PySide6's Output Token Limit default (`max_output_tokens`).
pub const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 128_000;

/// `_positive_output_limit`: a positive whole number, else `None`.
fn positive_limit(v: Option<&Value>) -> Option<u32> {
    let n = match v? {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64))?,
        Value::String(s) => s.trim().parse::<i64>().ok()?,
        _ => return None,
    };
    (n > 0).then(|| n.min(u32::MAX as i64) as u32)
}

/// `max_output_tokens` (Output Token Limit), sent with every request: the saved limit when it is
/// positive, else PySide6's 128000. A provider that rejects it gets its own limit and the request is
/// sent again (`glossarion_providers::output_limits`).
pub fn max_output_tokens(cfg: &ConfigStore) -> u32 {
    positive_limit(cfg.get("max_output_tokens").ok().flatten().as_ref())
        .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
}

/// `_clamp_output_tokens_for_selected_model`: Antigravity routes cap Claude and Gemini at their
/// proxy limit.
fn clamp_for_model(model: &str, limit: u32) -> u32 {
    if model.trim().to_ascii_lowercase().starts_with("antigravity") {
        glossarion_providers::adapter_antigravity::clamp_output_tokens(model, limit)
    } else {
        limit
    }
}

/// `_translation_output_routes`: `(model, configured limit)` of every enabled translation key
/// (Multi API Keys when on, else the fallback keys when on), each key's own output limit or the
/// Output Token Limit; the selected model when there are none.
pub fn translation_output_routes(cfg: &ConfigStore) -> Vec<(String, u32)> {
    let main_model = cfg
        .get_str("model")
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.to_string());
    let configured = max_output_tokens(cfg);
    let pool = |toggle: &str, key: &str| -> Vec<Value> {
        if !cfg.get_bool_any(&[toggle], false) {
            return Vec::new();
        }
        let mut entries = cfg
            .get(key)
            .ok()
            .flatten()
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default();
        if entries.is_empty() && key == "fallback_keys" {
            entries = cfg
                .get("fallback_api_keys")
                .ok()
                .flatten()
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
        }
        entries
    };
    let mut keys = pool("use_multi_api_keys", "multi_api_keys");
    if keys.is_empty() {
        keys = pool("use_fallback_keys", "fallback_keys");
    }
    let mut routes = Vec::new();
    for key in &keys {
        let Some(obj) = key.as_object() else {
            continue;
        };
        if !obj.get("enabled").and_then(Value::as_bool).unwrap_or(true) {
            continue;
        }
        let model = obj
            .get("model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or(&main_model)
            .to_string();
        let limit = positive_limit(obj.get("individual_output_token_limit"))
            .or_else(|| positive_limit(obj.get("max_output_tokens")))
            .unwrap_or(configured);
        routes.push((model, limit));
    }
    if routes.is_empty() {
        routes.push((main_model, configured));
    }
    routes
}

/// `get_initial_output_limit`: the smallest configured limit of the translation routes.
pub fn initial_output_limit(cfg: &ConfigStore) -> u32 {
    translation_output_routes(cfg)
        .iter()
        .map(|(model, limit)| clamp_for_model(model, *limit))
        .min()
        .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
}

/// `get_effective_output_limit`: like [`initial_output_limit`], each route lowered to the limit a
/// provider said it accepts this session (`get_cached_output_token_limit`).
pub fn effective_output_limit(cfg: &ConfigStore) -> u32 {
    translation_output_routes(cfg)
        .iter()
        .map(|(model, limit)| {
            let limit = clamp_for_model(model, *limit);
            glossarion_providers::output_limits::capped_output_limit(model, limit)
        })
        .min()
        .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
}

/// The main "Input->Output Compression" factor (`get_effective_compression_factor`, also
/// GLOSSARY_REFINEMENT_COMPRESSION_FACTOR): with Auto Compression Factor on (default) the table for
/// the main output token limit, otherwise the stored `compression_factor` (default 3.0).
pub fn effective_compression_factor(cfg: &ConfigStore) -> f64 {
    let s = Settings::new(cfg);
    if s.boolean("auto_compression_factor", true) {
        auto_compression_factor(max_output_tokens(cfg) as i64)
    } else {
        s.float("compression_factor", 3.0)
    }
}

/// `ConfigStateMixin._update_auto_compression_factor` thresholds.
pub fn auto_compression_factor(output_tokens: i64) -> f64 {
    if output_tokens < 16_379 {
        1.5
    } else if output_tokens < 32_769 {
        2.0
    } else if output_tokens < 65_536 {
        2.5
    } else {
        3.0
    }
}

// ---------------------------------------------------------------------------------------------
// Glossary block
// ---------------------------------------------------------------------------------------------

/// Put a glossary block behind the system prompt, led by the Glossary Append Prompt
/// (`system + "\n\n" + append_glossary_prompt + "\n" + glossary`).
pub fn with_glossary(system: &str, block: &str, append_prompt: &str) -> String {
    let append_prompt = append_prompt.trim();
    if block.trim().is_empty() || append_prompt.is_empty() {
        return system.to_string();
    }
    glossarion_core::auto_redaction::register_glossary_text(block);
    let gap = if system.is_empty() { "" } else { "\n\n" };
    format!("{system}{gap}{append_prompt}\n{block}")
}

/// `build_system_prompt`: the system prompt with the glossary this request needs. Nothing is added
/// with "Append Glossary to System Prompt" off or in No Glossary mode.
pub fn system_with_glossary(
    cfg: &ConfigStore,
    glossary: &GlossaryStore,
    system: &str,
    request: &GlossaryRequest,
) -> (String, GlossaryInjection) {
    let s = Settings::new(cfg);
    let mode = glossarion_core::glossary_rules::auto_glossary_mode(cfg).unwrap_or_default();
    if !s.boolean("append_glossary", true) || mode.trim().eq_ignore_ascii_case("no_glossary") {
        return (system.to_string(), GlossaryInjection::default());
    }
    match glossary.request_block(request) {
        Ok(found) => (with_glossary(system, &found.prompt_block, &s.prompt("append_glossary_prompt", "")), found),
        Err(e) => {
            tracing::warn!("the glossary could not be read for a request: {e}");
            (system.to_string(), GlossaryInjection::default())
        }
    }
}
// ---------------------------------------------------------------------------------------------
// Chunk prompt and previous-chunk context
// ---------------------------------------------------------------------------------------------

/// `_format_translation_chunk_prompt`.
pub fn format_chunk_prompt(template: &str, chunk_idx: usize, total_chunks: usize) -> String {
    template
        .replace("{chunk_idx}", &chunk_idx.to_string())
        .replace("{total_chunks}", &total_chunks.to_string())
        .replace("{chunk_html}", "")
        .trim()
        .to_string()
}

fn has_visible_text(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    if ["<img", "<svg", "<math", "<table"].iter().any(|t| lower.contains(t)) {
        return true;
    }
    let text = strip_tags(raw)
        .replace(['\u{200b}', '\u{feff}', '\u{a0}'], "");
    !text.trim().is_empty()
}

/// `_extract_previous_chunk_context`: the last `limit` visible top-level blocks of the previous
/// chunk (all of them for -1; the last lines when the chunk has no block structure).
pub fn extract_previous_chunk_context(previous_chunk_html: &str, limit: i64) -> String {
    let raw = previous_chunk_html.trim();
    if raw.is_empty() || limit == 0 || limit < -1 {
        return String::new();
    }
    let blocks: Vec<(String, bool)> = top_level_nodes(raw)
        .into_iter()
        .filter(|n| n.name.is_some())
        .map(|n| {
            let visible = has_visible_text(&n.raw);
            (n.raw.trim().to_string(), visible)
        })
        .filter(|(b, _)| !b.is_empty())
        .collect();
    if !blocks.is_empty() {
        if limit == -1 {
            return blocks
                .iter()
                .map(|(b, _)| b.as_str())
                .collect::<Vec<_>>()
                .join("\n")
                .trim()
                .to_string();
        }
        let mut seen = 0i64;
        let mut start = blocks.len();
        for idx in (0..blocks.len()).rev() {
            if blocks[idx].1 {
                seen += 1;
                if seen >= limit {
                    start = idx;
                    break;
                }
            }
        }
        if seen > 0 {
            return blocks[start.min(blocks.len() - 1)..]
                .iter()
                .map(|(b, _)| b.as_str())
                .collect::<Vec<_>>()
                .join("\n")
                .trim()
                .to_string();
        }
    }
    if limit == -1 {
        return raw.to_string();
    }
    let lines: Vec<&str> = raw
        .lines()
        .map(|l| l.trim_end())
        .filter(|l| !l.trim().is_empty())
        .collect();
    let keep = (limit as usize).min(lines.len());
    lines[lines.len() - keep..].join("\n").trim().to_string()
}

/// `_wrap_previous_chunk_context_memory`.
pub fn wrap_previous_chunk_memory(context: &str) -> String {
    let c = context.trim();
    if c.is_empty() {
        return String::new();
    }
    format!("[MEMORY - PREVIOUS CHUNK CONTEXT]\n{c}\n[END MEMORY - PREVIOUS CHUNK CONTEXT]")
}

/// What `_build_translation_chunk_prompt_parts` produces for one chunk.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChunkPromptParts {
    /// Text appended to the system prompt (role `system`), separated by a blank line.
    pub system_addition: String,
    /// Text placed in front of the chunk in the user message (role `user`).
    pub user_prefix: String,
    /// Content of an assistant message sent before the chunk (role `assistant`).
    pub assistant_message: String,
}

/// Port of `_build_translation_chunk_prompt_parts` (the Direct Text parts are out of scope).
pub fn build_chunk_prompt_parts(
    ts: &TranslateSettings,
    chunk_idx_one_based: usize,
    total_chunks: usize,
    previous_chunk_html: &str,
) -> ChunkPromptParts {
    let mut system: Vec<String> = Vec::new();
    let mut user: Vec<String> = Vec::new();
    let mut assistant: Vec<String> = Vec::new();
    if total_chunks > 1 {
        let mut push = |role: &str, text: String| match role {
            "system" => system.push(text),
            "user" => user.push(text),
            _ => assistant.push(text),
        };
        if ts.include_previous_chunk && chunk_idx_one_based > 1 {
            let ctx = extract_previous_chunk_context(previous_chunk_html, ts.previous_chunk_limit);
            let memory = wrap_previous_chunk_memory(&ctx);
            if !memory.is_empty() {
                push(&ts.chunk_prompt_role, memory);
            }
        }
        if ts.chunk_prompt_enabled && chunk_idx_one_based > 1 {
            let prompt = format_chunk_prompt(&ts.chunk_prompt, chunk_idx_one_based, total_chunks);
            if !prompt.is_empty() {
                push(&ts.chunk_prompt_role, prompt);
            }
        }
    }
    ChunkPromptParts {
        system_addition: system.join("\n\n"),
        user_prefix: user.join("\n"),
        assistant_message: assistant.join("\n"),
    }
}

// ---------------------------------------------------------------------------------------------
// Context history and rolling summary
// ---------------------------------------------------------------------------------------------

/// The assistant message carrying earlier chapters (Contextual Translation): one memory block per
/// remembered exchange; source text only when "include previous source text" is on.
pub fn history_memory_message(
    history: &[(String, String)],
    include_source: bool,
) -> Option<ChatMessage> {
    let mut blocks: Vec<String> = Vec::new();
    for (source, translation) in history {
        if include_source && !source.trim().is_empty() {
            blocks.push(format!(
                "[MEMORY - PREVIOUS SOURCE TEXT]\nThis is prior source content provided for context only.\nDo NOT translate or repeat this text directly in your response.\n\n{source}\n\n[END MEMORY BLOCK]\n"
            ));
        }
        if !translation.trim().is_empty() {
            blocks.push(format!(
                "[MEMORY - PREVIOUS TRANSLATION]\nThis is prior translated content provided for context only.\nDo NOT repeat or re-output this translation.\n\n{translation}\n\n[END MEMORY BLOCK]\n"
            ));
        }
    }
    if blocks.is_empty() {
        None
    } else {
        Some(ChatMessage {
            role: "assistant".into(),
            content: blocks.join("\n"),
        })
    }
}

/// Keep the history window as `append_to_history` does: when the limit is reached, a rolling window
/// keeps the newest `limit - 1` exchanges, otherwise the history is reset.
pub fn push_history(
    history: &mut std::collections::VecDeque<(String, String)>,
    entry: (String, String),
    limit: usize,
    rolling: bool,
) {
    if limit == 0 {
        history.clear();
        return;
    }
    if history.len() >= limit {
        if rolling {
            let keep = limit.saturating_sub(1);
            while history.len() > keep {
                history.pop_front();
            }
        } else {
            history.clear();
        }
    }
    history.push_back(entry);
}

/// The assistant message that carries the stored rolling summary into a translation request.
pub fn rolling_summary_message(summary: &str) -> Option<ChatMessage> {
    if summary.is_empty() {
        return None;
    }
    Some(ChatMessage {
        role: "assistant".into(),
        content: format!(
            "CONTEXT ONLY - DO NOT INCLUDE IN TRANSLATION:\n[MEMORY] Previous context summary:\n\n{summary}\n\n[END MEMORY]\nEND OF CONTEXT - BEGIN ACTUAL CONTENT TO TRANSLATE:"
        ),
    })
}

/// A summary request ready to send.
#[derive(Debug, Clone)]
pub struct SummaryRequestParts {
    pub system_prompt: String,
    pub messages: Vec<ChatMessage>,
}

/// Port of the message layout in `generate_rolling_summary`.
///
/// `translations_text` is the translated text being summarised; `previous_summary` is only given in
/// replace mode (it travels as an assistant message, never inside the user message).
pub fn build_summary_request(
    ts: &TranslateSettings,
    target_lang: &str,
    chapter_label: &str,
    translations_text: &str,
    previous_summary: Option<&str>,
    translations_only_user: bool,
) -> SummaryRequestParts {
    let system_prompt = format!(
        "{}{ROLLING_SUMMARY_INSTRUCTION}",
        ts.summary_system_prompt
            .trim()
            .replace("{target_lang}", target_lang)
    );
    let user_prompt = ts
        .summary_user_prompt
        .replace("{translations}", translations_text);
    let prev = previous_summary
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| ChatMessage {
            role: "assistant".into(),
            content: format!("[PREVIOUS ROLLING SUMMARY — UPDATE THIS]\n{s}\n[END PREVIOUS ROLLING SUMMARY]"),
        });
    let role = if translations_only_user {
        "system"
    } else {
        ts.summary_role.as_str()
    };
    let mut messages: Vec<ChatMessage> = Vec::new();
    let sys = match role {
        "system" => {
            if let Some(p) = prev {
                messages.push(p);
            }
            messages.push(ChatMessage {
                role: "user".into(),
                content: translations_text.to_string(),
            });
            system_prompt
        }
        "user" => {
            if let Some(p) = prev {
                messages.push(p);
            }
            messages.push(ChatMessage {
                role: "user".into(),
                content: user_prompt,
            });
            String::new()
        }
        _ => {
            if let Some(p) = prev {
                messages.push(p);
            }
            messages.push(ChatMessage {
                role: "user".into(),
                content: format!("[Rolling Summary of Chapter {chapter_label}]\n{user_prompt}"),
            });
            system_prompt
        }
    };
    SummaryRequestParts {
        system_prompt: sys,
        messages,
    }
}

/// Header line of a stored summary block (`generate_rolling_summary`).
pub fn summary_header(append: bool, chapter_label: &str, max_entries: usize) -> String {
    if append {
        format!("=== Rolling Summary of Chapter {chapter_label} ===")
    } else if max_entries > 0 {
        format!("=== Rolling Summary of Last {max_entries} Chapters ===")
    } else {
        "=== Rolling Summary ===".to_string()
    }
}

/// Fold a new summary into the stored rolling summary text (what Glossarion writes to
/// `rolling_summary.txt`): replace mode keeps one block, append mode keeps the last `max_entries`.
pub fn merge_summary(
    existing: &str,
    new_summary: &str,
    append: bool,
    chapter_label: &str,
    max_entries: usize,
) -> String {
    let header = summary_header(append, chapter_label, max_entries);
    let block = format!("{header}\n{}", new_summary.trim());
    if !append {
        return block;
    }
    let combined = if existing.trim().is_empty() {
        block
    } else {
        format!("{}\n\n{block}", existing.trim_end())
    };
    if max_entries == 0 {
        return combined;
    }
    let mut blocks: Vec<String> = Vec::new();
    let mut cur = String::new();
    for line in combined.lines() {
        if line.trim_start().starts_with("=== Rolling Summary") && !cur.trim().is_empty() {
            blocks.push(std::mem::take(&mut cur).trim().to_string());
        }
        cur.push_str(line);
        cur.push('\n');
    }
    if !cur.trim().is_empty() {
        blocks.push(cur.trim().to_string());
    }
    if blocks.len() > max_entries {
        blocks.drain(..blocks.len() - max_entries);
    }
    blocks.join("\n\n")
}

/// Max tokens for a summary request: `rolling_summary_max_tokens`, where -1 means the main Max Output
/// Tokens, and never more than that limit (`min(summary tokens, MAX_OUTPUT_TOKENS)`).
pub fn summary_max_tokens(setting: i64, main_max_tokens: Option<u32>) -> Option<u32> {
    if setting <= 0 {
        return main_max_tokens;
    }
    let want = setting.min(u32::MAX as i64) as u32;
    Some(match main_max_tokens {
        Some(main) => want.min(main),
        None => want,
    })
}

// ---------------------------------------------------------------------------------------------
// Single-pass glossary prompt
// ---------------------------------------------------------------------------------------------

/// `build_single_pass_translation_system_prompt`: the header prompt (the Single Pass Glossary Header
/// Prompt setting; empty means Glossarion's default) with the glossary and translation prompts filled in.
pub fn build_single_pass_prompt(header_setting: &str, glossary_prompt: &str, translation_prompt: &str) -> String {
    let mut header = header_setting.trim().to_string();
    let stale = ["Balanced/Full glossary logic", "standard Balanced/Full extraction"];
    if header.is_empty() || stale.iter().any(|m| header.contains(m)) {
        header = DEFAULT_SINGLE_PASS_GLOSSARY_HEADER_PROMPT.to_string();
    }
    let mut combined = if header.contains("{glossary_prompt}") || header.contains("{translation_prompt}") {
        header
            .replace("{glossary_prompt}", glossary_prompt)
            .replace("{translation_prompt}", translation_prompt)
    } else {
        format!("{header}\n\n[Balanced/Full Glossary Prompt]\n{glossary_prompt}\n\n[Translation Prompt]\n{translation_prompt}")
    };
    if !combined.contains("[Final Single-Pass Override]") {
        combined.push_str(SINGLE_PASS_FINAL_OVERRIDE);
    }
    combined
}

// ---------------------------------------------------------------------------------------------
// Refinement user prompts
// ---------------------------------------------------------------------------------------------

/// Config key of the user prompt for a Multipass Refinement mode.
pub fn refinement_user_prompt_key(mode: &str) -> &'static str {
    match mode {
        "full_with_raw" => "refinement_full_with_raw_user_prompt",
        "partial.b" => "refinement_partial_b_user_prompt",
        "partial.b2" => "refinement_partial_b2_user_prompt",
        "partial" => "refinement_partial_user_prompt",
        "failed" => "refinement_failed_user_prompt",
        _ => "refinement_user_prompt",
    }
}

/// `_replace_qa_issues_placeholder` (shared with the refinement system prompts in glossarion-core).
pub use glossarion_core::profiles::replace_qa_issues_placeholder;

/// `_format_refinement_prompt` for a user prompt: `{target_lang}`, the QA placeholders and
/// `{html}`/`{content}` are filled; without an HTML placeholder the HTML follows the prompt.
pub fn format_refinement_user_prompt(
    template: &str,
    target_lang: &str,
    html: &str,
    qa_issues: &str,
) -> String {
    let mut text = template.trim().replace("{target_lang}", target_lang);
    text = replace_qa_issues_placeholder(&text, qa_issues);
    if text.contains("{html}") || text.contains("{content}") {
        return text.replace("{html}", html).replace("{content}", html);
    }
    if !text.trim().is_empty() {
        return format!("{}\n\nHTML to refine:\n{html}", text.trim());
    }
    html.to_string()
}

/// The user message for a refinement request in `mode`, from the mode's user prompt setting.
pub fn refinement_user_message(
    cfg: &ConfigStore,
    mode: &str,
    target_lang: &str,
    html: &str,
    qa_issues: &str,
) -> String {
    let template = Settings::new(cfg).string(refinement_user_prompt_key(mode), "");
    format_refinement_user_prompt(&template, target_lang, html, qa_issues)
}

/// An Enhanced (html2text) refinement text (`refinement_enhanced_system_prompt` /
/// `refinement_enhanced_user_prefix`): the saved text, else PySide6's default, with `{target_lang}` and
/// the QA placeholders filled. Saved blank stays blank: nothing is sent for it.
pub fn refinement_enhanced_text(cfg: &ConfigStore, key: &str, target_lang: &str, qa_issues: &str) -> String {
    let text = Settings::new(cfg).prompt_allow_blank(key, "");
    replace_qa_issues_placeholder(&text.replace("{target_lang}", target_lang), qa_issues)
}

/// The message that carries the raw source in Full + Raw refinement (`_refinement_raw_source_message`):
/// header + source + footer, in the role set by Raw Prompt Role. `None` when the source is blank.
pub fn refinement_raw_source_message(cfg: &ConfigStore, raw_source: &str) -> Option<ChatMessage> {
    if raw_source.trim().is_empty() {
        return None;
    }
    let s = Settings::new(cfg);
    let role = s
        .string("refinement_full_with_raw_raw_role", "assistant")
        .trim()
        .to_ascii_lowercase();
    let role = if matches!(role.as_str(), "assistant" | "system" | "user") {
        role
    } else {
        "assistant".to_string()
    };
    let header = s.prompt_allow_blank("refinement_full_with_raw_raw_header", "");
    let footer = s.prompt_allow_blank("refinement_full_with_raw_raw_footer", "");
    Some(ChatMessage {
        role,
        content: format!("{header}{raw_source}{footer}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::json;

    fn cfg_with(entries: &[(&str, Value)]) -> ConfigStore {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut map = serde_json::Map::new();
        for (k, v) in entries {
            map.insert((*k).to_string(), v.clone());
        }
        cfg.patch(&map).unwrap();
        cfg
    }

    #[test]
    fn context_mode_honours_legacy_keys_like_the_settings_box() {
        assert_eq!(derive_context_mode("", false, "replace", false), "off");
        assert_eq!(derive_context_mode("", false, "replace", true), "contextual_history");
        assert_eq!(derive_context_mode("", true, "replace", true), "rolling_summary_replace");
        assert_eq!(derive_context_mode("", true, "append", false), "rolling_summary_append");
        assert_eq!(derive_context_mode("off", true, "append", true), "off");
        assert_eq!(
            derive_context_mode("Rolling_Summary_Append", false, "replace", false),
            "rolling_summary_append"
        );
        let cfg = cfg_with(&[("contextual", json!(true))]);
        assert_eq!(Settings::new(&cfg).context_mode(), "contextual_history");
        let cfg = cfg_with(&[("use_rolling_summary", json!(true)), ("rolling_summary_mode", json!("append"))]);
        assert_eq!(Settings::new(&cfg).context_mode(), "rolling_summary_append");
    }

    #[test]
    fn untouched_prompts_use_the_taxonomy_defaults() {
        let cfg = cfg_with(&[]);
        let ts = TranslateSettings::load(&cfg);
        assert!(ts.summary_system_prompt.starts_with("You are a context summarization assistant."));
        assert!(ts.summary_user_prompt.contains("{translations}"));
        assert!(ts.append_glossary_prompt.starts_with("- Follow this reference glossary"));
        assert!(ts.chunk_prompt.contains("{chunk_idx}"));
        assert!(ts.append_glossary);
        assert_eq!(ts.history_limit, 2);
        assert_eq!(ts.batching_mode, "aggressive");
        assert_eq!(ts.chunk_prompt_role, "assistant");
    }

    #[test]
    fn a_blank_stored_prompt_falls_back_to_the_default() {
        let cfg = cfg_with(&[("append_glossary_prompt", json!("  "))]);
        assert!(TranslateSettings::load(&cfg)
            .append_glossary_prompt
            .starts_with("- Follow this reference glossary"));
        let cfg = cfg_with(&[("append_glossary_prompt", json!("Use this:\n"))]);
        assert_eq!(TranslateSettings::load(&cfg).append_glossary_prompt, "Use this:\n");
    }

    #[test]
    fn chunk_budget_follows_output_limit_and_compression_factor() {
        let cfg = cfg_with(&[("max_output_tokens", json!(16_000))]);
        // auto factor 1.5 for < 16379 outputs
        assert_eq!(chunk_budget_tokens(&cfg), ((16_000.0 - 500.0) / 1.5) as usize);
        let cfg = cfg_with(&[
            ("auto_compression_factor", json!(false)),
            ("manual_chunk_size", json!(7_000)),
        ]);
        assert_eq!(chunk_budget_tokens(&cfg), 7_000);
        let cfg = cfg_with(&[
            ("auto_compression_factor", json!(false)),
            ("compression_factor", json!(2.0)),
            ("max_output_tokens", json!(8_500)),
        ]);
        assert_eq!(chunk_budget_tokens(&cfg), 4_000);
    }

    #[test]
    fn output_limit_defaults_to_pyside6s_128000() {
        assert_eq!(max_output_tokens(&cfg_with(&[])), 128_000);
        assert_eq!(max_output_tokens(&cfg_with(&[("max_output_tokens", json!(0))])), 128_000);
        assert_eq!(max_output_tokens(&cfg_with(&[("max_output_tokens", json!("9000"))])), 9_000);
    }

    #[test]
    fn output_routes_take_the_smallest_key_limit_and_discovered_caps() {
        let cfg = cfg_with(&[
            ("model", json!("routes-test/main-model")),
            ("max_output_tokens", json!(100_000)),
            ("use_multi_api_keys", json!(true)),
            (
                "multi_api_keys",
                json!([
                    {"model": "routes-test/key-a", "individual_output_token_limit": 50_000},
                    {"model": "", "enabled": true},
                    {"model": "routes-test/off", "enabled": false, "individual_output_token_limit": 10}
                ]),
            ),
        ]);
        assert_eq!(
            translation_output_routes(&cfg),
            vec![
                ("routes-test/key-a".to_string(), 50_000),
                ("routes-test/main-model".to_string(), 100_000)
            ]
        );
        assert_eq!(initial_output_limit(&cfg), 50_000);
        assert_eq!(effective_output_limit(&cfg), 50_000);
        // a provider said main-model accepts 16384: the chunk budget starts from it
        glossarion_providers::output_limits::remember_output_limit("main-model", 16_384);
        assert_eq!(initial_output_limit(&cfg), 50_000);
        assert_eq!(effective_output_limit(&cfg), 16_384);
        assert_eq!(chunk_budget_tokens(&cfg), ((16_384.0 - 500.0) / 3.0) as usize);
        // Antigravity routes are capped at the proxy's 64000
        let cfg = cfg_with(&[("model", json!("antigravity/claude-sonnet-4-6"))]);
        assert_eq!(initial_output_limit(&cfg), 64_000);
    }

    #[test]
    fn the_glossary_follows_the_append_prompt() {
        let block = "=== TERMS ===\n* a = b";
        assert_eq!(with_glossary("Translate.", block, "- Follow this:\n"), "Translate.\n\n- Follow this:\n=== TERMS ===\n* a = b");
        assert_eq!(with_glossary("", block, "- Follow this:\n"), "- Follow this:\n=== TERMS ===\n* a = b");
        assert_eq!(with_glossary("Translate.", "", "- Follow this:\n"), "Translate.");
        assert_eq!(with_glossary("Translate.", block, " \n"), "Translate.");
    }

    #[test]
    fn append_glossary_off_and_no_glossary_mode_send_none() {
        for (key, value) in [("append_glossary", json!(false)), ("auto_glossary_mode", json!("no_glossary")), ("append_glossary", json!(true))] {
            let store = GlossaryStore::new(glossarion_core::db::Db::open_in_memory().unwrap());
            let cfg = store.settings();
            cfg.patch(&[(key.to_string(), value.clone())].into_iter().collect()).unwrap();
            let term = glossarion_core::glossary::NewGlossaryTerm {
                source: "하린".into(),
                translation: "Harin".into(),
                category: "character".into(),
                gender: "female".into(),
                aliases: vec![],
                note: String::new(),
                auto_inject: true,
                extra: Default::default(),
            };
            store.add("b1", &term).unwrap();
            let request = GlossaryRequest { book_id: "b1", source_text: Some("하린이 웃었다."), ..Default::default() };
            let (system, found) = system_with_glossary(&cfg, &store, "Translate.", &request);
            let sent = value == json!(true);
            assert_eq!(system.contains("* 하린 = Harin [Female]"), sent, "{key}: {system}");
            assert_eq!(found.injected_count, usize::from(sent));
        }
    }
    #[test]
    fn chunk_prompt_goes_to_the_configured_role_from_the_second_chunk() {
        let cfg = cfg_with(&[
            ("enable_translation_chunk_prompt", json!(true)),
            ("translation_chunk_prompt_role", json!("user")),
        ]);
        let ts = TranslateSettings::load(&cfg);
        let first = build_chunk_prompt_parts(&ts, 1, 3, "");
        assert_eq!(first, ChunkPromptParts::default());
        let second = build_chunk_prompt_parts(&ts, 2, 3, "");
        assert!(second.user_prefix.starts_with("[This is part 2/3]."));
        assert!(second.assistant_message.is_empty());
        let single = build_chunk_prompt_parts(&ts, 1, 1, "");
        assert_eq!(single, ChunkPromptParts::default());
    }

    #[test]
    fn previous_chunk_context_keeps_the_last_visible_blocks() {
        let html = "<p>one</p><p>two</p><p>three</p><p></p>";
        assert_eq!(
            extract_previous_chunk_context("<p>one</p><p>two</p><p>three</p>", 2),
            "<p>two</p>\n<p>three</p>"
        );
        assert_eq!(extract_previous_chunk_context(html, -1), "<p>one</p>\n<p>two</p>\n<p>three</p>\n<p></p>");
        assert_eq!(extract_previous_chunk_context(html, 0), "");
        assert_eq!(extract_previous_chunk_context("a\nb\nc", 2), "b\nc");
        assert!(wrap_previous_chunk_memory("x").starts_with("[MEMORY - PREVIOUS CHUNK CONTEXT]\n"));
    }

    #[test]
    fn previous_chunk_memory_uses_the_include_previous_setting() {
        let cfg = cfg_with(&[("include_previous_chunk", json!(true))]);
        let ts = TranslateSettings::load(&cfg);
        let parts = build_chunk_prompt_parts(&ts, 2, 2, "<p>a</p><p>b</p>");
        assert!(parts.assistant_message.contains("[MEMORY - PREVIOUS CHUNK CONTEXT]"));
        assert!(parts.assistant_message.contains("<p>b</p>"));
    }

    #[test]
    fn history_window_rolls_or_resets_at_the_limit() {
        let mut h = std::collections::VecDeque::new();
        for i in 0..4 {
            push_history(&mut h, (format!("s{i}"), format!("t{i}")), 2, true);
        }
        assert_eq!(h.len(), 2);
        assert_eq!(h.back().unwrap().1, "t3");
        assert_eq!(h.front().unwrap().1, "t2");
        let mut h = std::collections::VecDeque::new();
        for i in 0..3 {
            push_history(&mut h, (format!("s{i}"), format!("t{i}")), 2, false);
        }
        assert_eq!(h.len(), 1);
        assert_eq!(h.front().unwrap().1, "t2");
        let msg = history_memory_message(&[("src".into(), "tr".into())], false).unwrap();
        assert_eq!(msg.role, "assistant");
        assert!(msg.content.contains("[MEMORY - PREVIOUS TRANSLATION]"));
        assert!(!msg.content.contains("PREVIOUS SOURCE TEXT"));
        let msg = history_memory_message(&[("src".into(), "tr".into())], true).unwrap();
        assert!(msg.content.contains("PREVIOUS SOURCE TEXT"));
    }

    #[test]
    fn summary_request_layout_follows_summary_role() {
        let cfg = cfg_with(&[("summary_role", json!("user"))]);
        let ts = TranslateSettings::load(&cfg);
        let req = build_summary_request(&ts, "English", "5", "TRANSLATED", Some("old"), false);
        assert!(req.system_prompt.is_empty());
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].role, "assistant");
        assert!(req.messages[0].content.contains("[PREVIOUS ROLLING SUMMARY"));
        assert!(req.messages[1].content.contains("TRANSLATED"));
        assert!(!req.messages[1].content.contains("{translations}"));

        let cfg = cfg_with(&[("summary_role", json!("system"))]);
        let ts = TranslateSettings::load(&cfg);
        let req = build_summary_request(&ts, "English", "5", "TRANSLATED", None, false);
        assert!(req.system_prompt.starts_with("You are a context summarization assistant."));
        assert!(req.system_prompt.contains("[Instruction: Update the rolling summary"));
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].role, "user");
        assert_eq!(req.messages[0].content, "TRANSLATED");

        let cfg = cfg_with(&[("summary_role", json!("both"))]);
        let ts = TranslateSettings::load(&cfg);
        let req = build_summary_request(&ts, "English", "5", "TRANSLATED", None, false);
        assert!(req.messages[0].content.starts_with("[Rolling Summary of Chapter 5]\n"));
    }

    #[test]
    fn summaries_replace_or_append_with_trimming() {
        let a = merge_summary("", "first", true, "1", 2);
        assert_eq!(a, "=== Rolling Summary of Chapter 1 ===\nfirst");
        let b = merge_summary(&a, "second", true, "2", 2);
        let c = merge_summary(&b, "third", true, "3", 2);
        assert!(!c.contains("first"));
        assert!(c.contains("second") && c.contains("third"));
        let r = merge_summary(&c, "only", false, "4", 5);
        assert_eq!(r, "=== Rolling Summary of Last 5 Chapters ===\nonly");
        assert!(rolling_summary_message("").is_none());
        assert!(rolling_summary_message("x").unwrap().content.contains("[MEMORY] Previous context summary:"));
    }

    #[test]
    fn summary_token_limit_is_capped_by_the_main_limit() {
        assert_eq!(summary_max_tokens(-1, Some(8000)), Some(8000));
        assert_eq!(summary_max_tokens(-1, None), None);
        assert_eq!(summary_max_tokens(1000, Some(8000)), Some(1000));
        assert_eq!(summary_max_tokens(20_000, Some(8000)), Some(8000));
        assert_eq!(summary_max_tokens(1000, None), Some(1000));
    }

    #[test]
    fn single_pass_prompt_fills_the_header_placeholders() {
        let out = build_single_pass_prompt("", "GLOSS", "TRANS");
        assert!(out.contains("[Glossary Prompt]\nGLOSS"));
        assert!(out.contains("[Translation Prompt]\nTRANS"));
        assert!(out.contains("[Final Single-Pass Override]"));
        let custom = build_single_pass_prompt("Do both.", "G", "T");
        assert!(custom.starts_with("Do both.\n\n[Balanced/Full Glossary Prompt]\nG"));
        assert!(custom.ends_with("do not stop after the glossary."));
    }

    #[test]
    fn refinement_user_prompt_formats_like_glossarion() {
        assert_eq!(format_refinement_user_prompt("", "English", "<p>x</p>", ""), "<p>x</p>");
        assert_eq!(
            format_refinement_user_prompt("Fix it.", "English", "<p>x</p>", ""),
            "Fix it.\n\nHTML to refine:\n<p>x</p>"
        );
        assert_eq!(
            format_refinement_user_prompt("Into {target_lang}: {html}", "French", "<p>x</p>", ""),
            "Into French: <p>x</p>"
        );
        assert_eq!(
            replace_qa_issues_placeholder("QA issues:\n{QA_Issues}\nDone", ""),
            "Done"
        );
        assert_eq!(
            replace_qa_issues_placeholder("Fix: {qa_issues}", "foreign text"),
            "Fix: QA issue(s) to address: foreign text"
        );
        assert_eq!(refinement_user_prompt_key("partial.b2"), "refinement_partial_b2_user_prompt");
        assert_eq!(refinement_user_prompt_key("full"), "refinement_user_prompt");
    }

    #[test]
    fn raw_source_message_uses_header_footer_and_role() {
        let cfg = cfg_with(&[("refinement_full_with_raw_raw_role", json!("user"))]);
        let m = refinement_raw_source_message(&cfg, "<p>raw</p>").unwrap();
        assert_eq!(m.role, "user");
        assert!(m.content.starts_with("Raw source HTML for reference only"));
        assert!(m.content.contains("<p>raw</p>"));
        assert!(m.content.ends_with("[END RAW SOURCE HTML]"));
        assert!(refinement_raw_source_message(&cfg, "  ").is_none());
    }

    #[test]
    fn dispatch_group_follows_the_batching_mode() {
        let cfg = cfg_with(&[("batching_mode", json!("conservative")), ("batch_group_size", json!(4))]);
        let ts = TranslateSettings::load(&cfg);
        assert_eq!(ts.dispatch_group_size(5), Some(20));
        let cfg = cfg_with(&[("batching_mode", json!("direct"))]);
        assert_eq!(TranslateSettings::load(&cfg).dispatch_group_size(5), Some(5));
        let cfg = cfg_with(&[]);
        assert_eq!(TranslateSettings::load(&cfg).dispatch_group_size(5), None);
    }
}
