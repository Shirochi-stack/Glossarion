//! Glossary extraction settings, applied the way PySide6 applies them:
//!
//! - the Glossary Manager's own anti-duplicate sampling (`glossary_top_p`, `glossary_top_k`,
//!   `glossary_min_p`; unified_api_client `_get_anti_duplicate_params` / `_min_p_params` /
//!   `_endpoint_params` with the `GLOSSARY_` prefix);
//! - the glossary target language (`glossary_target_language`, else the output language);
//! - the Minimal prompt's `{min_frequency}`, `{max_names}` and `{max_titles}`
//!   (GlossaryManager.minimal_prompt_limits);
//! - Full mode's "Glossary Request Merging" (`glossary_request_merging_enabled`);
//! - "Skip title/header-only chapters" (`glossary_skip_title_header_only`,
//!   epub_special_files.classify_glossary_html_document);
//! - "Skip identical entries" and Minimal's "Remove honorifics from extracted names";
//! - the retries of failed glossary chapters before translation and "Skip glossary retries for
//!   API_ERROR" (`glossary_skip_api_error_retries`, glossary_translation_gate).

use glossarion_core::config::ConfigStore;
use glossarion_core::glossary::NewGlossaryTerm;
use glossarion_core::glossary_prompt::GlossaryPromptSettings;
use glossarion_core::glossary_output::{is_identical_entry, skip_identical_entries};
use glossarion_providers::CompletionRequest;
use serde_json::json;

/// Providers that take every sampling setting (`_LOCAL_OPENAI_PROVIDERS`, OpenRouter, a custom endpoint).
fn own_server(provider_id: &str, base_url: &str) -> bool {
    let id = provider_id.trim().to_ascii_lowercase();
    if matches!(
        id.as_str(),
        "ollama" | "lmstudio" | "local" | "openrouter" | "custom_openai"
    ) {
        return true;
    }
    let url = base_url.trim().to_ascii_lowercase();
    let host = url
        .split("://")
        .nth(1)
        .unwrap_or(&url)
        .split(['/', ':'])
        .next()
        .unwrap_or("");
    matches!(host, "localhost" | "127.0.0.1" | "0.0.0.0" | "[::1]")
}

/// `_supports_anti_duplicate_min_p`: local / custom endpoints and the providers known to take min_p.
fn supports_min_p(provider_id: &str, base_url: &str) -> bool {
    own_server(provider_id, base_url)
        || matches!(
            provider_id.trim().to_ascii_lowercase().as_str(),
            "custom_openai"
                | "openrouter"
                | "opencode"
                | "chutes"
                | "nanogpt"
                | "nvidia"
                | "sambanova"
                | "fireworks"
        )
}

/// The Glossary Manager's Top-P / Top-K / Min-P for a glossary request with its anti-duplicate
/// parameters on. Top-P below 1 is sent as is (0 is the slider's OFF); Top-K goes to the APIs that
/// take it (the Anthropic and Gemini adapters) and to local / custom endpoints, which also get a Top-P
/// of 1 so their own preset does not apply; Min-P only where it is accepted.
pub fn apply_glossary_sampling(
    config: &ConfigStore,
    provider_id: &str,
    base_url: &str,
    req: &mut CompletionRequest,
) {
    let top_p = config.get_f64_any(&["glossary_top_p"], 1.0);
    let top_k = config.get_u64_any(&["glossary_top_k"], 0);
    let min_p = config.get_f64_any(&["glossary_min_p"], 0.0).clamp(0.0, 1.0);
    let own = own_server(provider_id, base_url);
    if top_p > 0.0 && top_p < 1.0 {
        req.top_p = Some(top_p as f32);
    } else if top_p >= 1.0 && own {
        req.top_p = Some(1.0);
    }
    if top_k > 0 {
        req.top_k = Some(top_k as u32);
        if own {
            req.extra_params
                .get_or_insert_with(serde_json::Map::new)
                .insert("top_k".into(), json!(top_k));
        }
    }
    if min_p > 0.0 && supports_min_p(provider_id, base_url) {
        req.extra_params
            .get_or_insert_with(serde_json::Map::new)
            .insert("min_p".into(), json!(min_p));
    }
}

/// The language glossary prompts fill `{language}` / `{target_lang}` with: the glossary target
/// language, else the output language, else English.
pub fn glossary_target_language(config: &ConfigStore) -> String {
    config
        .get_str_any(&["glossary_target_language", "output_language"])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "English".into())
}

/// What the glossary prompt builders read (`glossarion_core::glossary_prompt`): the entry types, the
/// custom columns (seeded with "description" as PySide6 seeds them), Minimal's "Include Description
/// Column", "Include Gender Context", the Relations Tracker and the placeholder texts, each the saved
/// value or PySide6's default.
pub fn prompt_settings(config: &ConfigStore) -> GlossaryPromptSettings {
    let s = crate::tsettings::Settings::new(config);
    let mut settings = GlossaryPromptSettings::from_lookup(|key| s.value(key));
    settings.language = glossary_target_language(config);
    settings.custom_fields = glossarion_core::glossary_output::configured_custom_fields(config);
    settings
}

/// The active prompt of a glossary bucket ("balanced_full" or "minimal"): the active profile's text,
/// PySide6's default when it is empty.
pub fn active_glossary_template(config: &ConfigStore, bucket: &str) -> String {
    let template = glossarion_core::profiles::list_glossary_profiles(config)
        .ok()
        .and_then(|p| {
            p.buckets.get(bucket).and_then(|b| {
                b.items
                    .iter()
                    .find(|i| i.name == b.active)
                    .map(|i| i.content.clone())
            })
        })
        .unwrap_or_default();
    if template.trim().is_empty() {
        glossarion_core::profiles::default_glossary_prompt(bucket).to_string()
    } else {
        template
    }
}

/// The custom columns a glossary response's rows carry after `gender`, in order
/// (`glossary_prompt::response_custom_fields` for the active prompt of the mode).
pub fn response_custom_fields(config: &ConfigStore, minimal: bool) -> Vec<String> {
    let bucket = if minimal { "minimal" } else { "balanced_full" };
    glossarion_core::glossary_prompt::response_custom_fields(
        &active_glossary_template(config, bucket),
        bucket,
        &prompt_settings(config),
    )
}

/// `minimal_prompt_limits`: `(min_frequency, max_names, max_titles)`.
pub fn minimal_prompt_limits(config: &ConfigStore) -> (u64, u64, u64) {
    (
        config.get_u64_any(&["glossary_min_frequency"], 2),
        config.get_u64_any(&["glossary_max_names"], 50),
        config.get_u64_any(&["glossary_max_titles"], 30),
    )
}

/// The Minimal prompt with `{min_frequency}`, `{max_names}` and `{max_titles}` filled from the settings
/// (build_minimal_system_prompt), before the other placeholders are filled.
pub fn fill_minimal_limits(template: &str, config: &ConfigStore) -> String {
    let (min_frequency, max_names, max_titles) = minimal_prompt_limits(config);
    template
        .replace("{min_frequency}", &min_frequency.to_string())
        .replace("{max_names}", &max_names.to_string())
        .replace("{max_titles}", &max_titles.to_string())
}

/// Chapters per Full-mode request: one unless "Glossary Request Merging" is on, then the merge count
/// (10 by default).
pub fn full_mode_merge_count(config: &ConfigStore) -> usize {
    if config.get_bool_any(&["glossary_request_merging_enabled"], false) {
        config
            .get_u64_any(&["glossary_request_merge_count"], 10)
            .clamp(1, 20) as usize
    } else {
        1
    }
}

/// "Skip title/header-only chapters" (on by default).
pub fn skip_title_header_only(config: &ConfigStore) -> bool {
    config.get_bool_any(&["glossary_skip_title_header_only"], true)
}

/// A chapter whose only text is in `<title>` and `<h1>`-`<h6>` (classify_glossary_html_document's
/// `title_header_only`): it has text, and none is left without those tags.
pub fn is_title_header_only(html: &str) -> bool {
    use std::sync::OnceLock;
    static SCRIPTS: OnceLock<regex::Regex> = OnceLock::new();
    static HEADINGS: OnceLock<regex::Regex> = OnceLock::new();
    static TAGS: OnceLock<regex::Regex> = OnceLock::new();
    let scripts = SCRIPTS.get_or_init(|| {
        regex::Regex::new(r"(?is)<(script|style|noscript|template)\b[^>]*>.*?</(script|style|noscript|template)\s*>")
            .expect("script pattern")
    });
    let headings = HEADINGS.get_or_init(|| {
        regex::Regex::new(r"(?is)<(title|h[1-6])\b[^>]*>.*?</(title|h[1-6])\s*>").expect("heading pattern")
    });
    let tags = TAGS.get_or_init(|| regex::Regex::new(r"(?s)<[^>]*>").expect("tag pattern"));
    let text_of = |s: &str| -> String {
        tags.replace_all(s, " ")
            .replace("&nbsp;", " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let body = scripts.replace_all(html, " ");
    let text = text_of(&body);
    if text.is_empty() {
        return false;
    }
    text_of(&headings.replace_all(&body, " ")).is_empty()
}

/// The extracted entries a glossary keeps: without the ones the AI returned unchanged ("Skip identical
/// entries") and, in Minimal, with honorifics removed from the raw names ("Remove honorifics from
/// extracted names").
pub fn filter_harvested_terms(config: &ConfigStore, terms: &mut Vec<NewGlossaryTerm>, minimal: bool) {
    if skip_identical_entries(config) {
        terms.retain(|t| !is_identical_entry(&t.source, &t.translation));
    }
    if minimal && config.get_bool_any(&["strip_honorifics"], true) {
        for t in terms.iter_mut() {
            t.source = glossarion_core::glossary::strip_honorifics(&t.source);
        }
    }
}

/// Minimal's fuzzy duplicate check runs unless `glossary_skip_frequency_check` is on.
pub fn minimal_fuzzy_threshold(config: &ConfigStore, threshold: f64) -> f64 {
    if config.get_bool_any(&["glossary_skip_frequency_check"], false) {
        1.0
    } else {
        threshold
    }
}

/// `retryable_glossary_qa_failures`: how many of the failed chapters a retry pass reruns. Glossarion
/// Rust records a chapter as failed only when its request failed (PySide6's API_ERROR), so "Skip
/// glossary retries for API_ERROR" leaves none to retry.
pub fn retryable_failed_chapters(failed: usize, skip_api_errors: bool) -> usize {
    if skip_api_errors {
        0
    } else {
        failed
    }
}

/// "Require 100% glossary progress before translation" (off by default).
pub fn require_complete_before_translation(config: &ConfigStore) -> bool {
    config.get_bool_any(&["glossary_require_complete_before_translation"], false)
}

/// The reason translation must wait with "Require 100% glossary progress before translation"
/// (glossary_translation_gate.glossary_complete), or None when the glossary is complete: every
/// selected chapter extracted (or skipped), and the refinement done when it is on.
pub fn glossary_gate_reason(
    chapter_statuses: &[Option<String>],
    refinement_pending: bool,
) -> Option<String> {
    let total = chapter_statuses.len();
    let represented = chapter_statuses
        .iter()
        .filter(|s| s.as_deref() == Some("completed"))
        .count();
    if represented < total {
        let failed = chapter_statuses
            .iter()
            .filter(|s| s.as_deref() == Some("failed"))
            .count();
        let reason = if failed > 0 {
            format!("{failed} chapter(s) failed")
        } else {
            format!("{} chapter(s) not extracted", total - represented)
        };
        return Some(format!(
            "extraction is incomplete ({represented}/{total}: {reason})"
        ));
    }
    if refinement_pending {
        return Some("refinement is incomplete".into());
    }
    None
}

/// "Skip glossary retries for API_ERROR" (off by default).
pub fn skip_api_error_retries(config: &ConfigStore) -> bool {
    config.get_bool_any(&["glossary_skip_api_error_retries"], false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::Value;

    fn cfg(pairs: &[(&str, Value)]) -> ConfigStore {
        let c = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut m = serde_json::Map::new();
        for (k, v) in pairs {
            m.insert((*k).into(), v.clone());
        }
        c.patch(&m).unwrap();
        c
    }

    fn term(src: &str, tr: &str) -> NewGlossaryTerm {
        NewGlossaryTerm {
            source: src.into(),
            translation: tr.into(),
            category: "character".into(),
            gender: String::new(),
            aliases: vec![],
            note: String::new(),
            auto_inject: true,
            extra: Default::default(),
        }
    }

    #[test]
    fn sampling_defaults_send_nothing() {
        let c = cfg(&[]);
        let mut req = CompletionRequest::default();
        apply_glossary_sampling(&c, "openai", "https://api.openai.com/v1", &mut req);
        assert_eq!(req.top_p, None);
        assert_eq!(req.top_k, None);
        assert!(req.extra_params.is_none());
    }

    #[test]
    fn sampling_follows_the_glossary_sliders() {
        let c = cfg(&[
            ("glossary_top_p", json!(0.8)),
            ("glossary_top_k", json!(40)),
            ("glossary_min_p", json!(0.05)),
        ]);
        let mut req = CompletionRequest::default();
        apply_glossary_sampling(&c, "openai", "https://api.openai.com/v1", &mut req);
        assert_eq!(req.top_p, Some(0.8));
        assert_eq!(req.top_k, Some(40));
        // min_p and the endpoint top_k only go to servers that take them
        assert!(req.extra_params.is_none());

        let mut req = CompletionRequest::default();
        apply_glossary_sampling(&c, "ollama", "http://localhost:11434/v1", &mut req);
        let extra = req.extra_params.unwrap();
        assert_eq!(extra["top_k"], json!(40));
        assert_eq!(extra["min_p"], json!(0.05));
    }

    #[test]
    fn target_language_prefers_the_glossary_setting() {
        assert_eq!(glossary_target_language(&cfg(&[])), "English");
        let c = cfg(&[("output_language", json!("French"))]);
        assert_eq!(glossary_target_language(&c), "French");
        let c = cfg(&[
            ("output_language", json!("French")),
            ("glossary_target_language", json!("Spanish")),
        ]);
        assert_eq!(glossary_target_language(&c), "Spanish");
    }

    #[test]
    fn minimal_limits_fill_the_prompt() {
        let t = "freq {min_frequency} names {max_names} titles {max_titles}";
        assert_eq!(fill_minimal_limits(t, &cfg(&[])), "freq 2 names 50 titles 30");
        let c = cfg(&[
            ("glossary_min_frequency", json!(4)),
            ("glossary_max_names", json!(120)),
            ("glossary_max_titles", json!(7)),
        ]);
        assert_eq!(fill_minimal_limits(t, &c), "freq 4 names 120 titles 7");
    }

    #[test]
    fn full_mode_merges_only_when_enabled() {
        assert_eq!(full_mode_merge_count(&cfg(&[])), 1);
        let c = cfg(&[("glossary_request_merging_enabled", json!(true))]);
        assert_eq!(full_mode_merge_count(&c), 10);
        let c = cfg(&[
            ("glossary_request_merging_enabled", json!(true)),
            ("glossary_request_merge_count", json!(4)),
        ]);
        assert_eq!(full_mode_merge_count(&c), 4);
    }

    #[test]
    fn title_header_only_chapters_are_recognised() {
        assert!(is_title_header_only(
            "<html><head><title>Ch 1</title></head><body><h1>Chapter 1</h1></body></html>"
        ));
        assert!(!is_title_header_only(
            "<html><body><h1>Chapter 1</h1><p>Lin walked in.</p></body></html>"
        ));
        assert!(!is_title_header_only("<html><body><img src='a.png'/></body></html>"));
    }

    #[test]
    fn harvested_terms_follow_identical_and_honorific_settings() {
        let mut terms = vec![term("Amazon", "Amazon"), term("린님", "Lin")];
        filter_harvested_terms(&cfg(&[]), &mut terms, true);
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].translation, "Lin");
        let mut terms = vec![term("Amazon", "Amazon"), term("김독자님", "Kim Dokja")];
        let c = cfg(&[
            ("glossary_skip_identical_entries", json!(false)),
            ("strip_honorifics", json!(false)),
        ]);
        filter_harvested_terms(&c, &mut terms, true);
        assert_eq!(terms.len(), 2);
        assert_eq!(terms[1].source, "김독자님");
        let mut terms = vec![term("김독자님", "Kim Dokja")];
        filter_harvested_terms(&cfg(&[]), &mut terms, true);
        assert_eq!(terms[0].source, "김독자");
    }

    #[test]
    fn gate_blocks_until_every_chapter_is_extracted() {
        let done = Some("completed".to_string());
        assert_eq!(glossary_gate_reason(&[done.clone(), done.clone()], false), None);
        assert_eq!(
            glossary_gate_reason(&[done.clone(), Some("failed".into())], false).unwrap(),
            "extraction is incomplete (1/2: 1 chapter(s) failed)"
        );
        assert_eq!(
            glossary_gate_reason(&[done.clone(), None], false).unwrap(),
            "extraction is incomplete (1/2: 1 chapter(s) not extracted)"
        );
        assert_eq!(
            glossary_gate_reason(&[done], true).unwrap(),
            "refinement is incomplete"
        );
    }

    #[test]
    fn api_error_retries_can_be_skipped() {
        assert_eq!(retryable_failed_chapters(3, false), 3);
        assert_eq!(retryable_failed_chapters(3, true), 0);
        assert!(!skip_api_error_retries(&cfg(&[])));
        assert!(!require_complete_before_translation(&cfg(&[])));
    }
}
