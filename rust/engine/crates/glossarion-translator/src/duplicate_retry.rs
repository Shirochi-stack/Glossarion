//! Retry Duplicate Bodies (`retry_duplicate_bodies`) with the Duplicate Detection Mode
//! (`duplicate_detection_mode`: basic / ai-hunter / cascading), and the failure output rules of
//! Save Partial Results, Save Prohibited Results and Preserve Original Text on Failure
//! (`_failure_output_for_save`), as PySide6's translation loop applies them.

use glossarion_core::config::ConfigStore;
use glossarion_qa::hunter::{self, AiHunterConfig};
use regex::Regex;
use serde_json::Value;
use std::sync::OnceLock;

/// The duplicate check of one run; `None` from `load` when Retry Duplicate Bodies is off.
#[derive(Debug, Clone)]
pub struct DuplicateCheck {
    pub mode: String,
    pub lookback: usize,
    pub max_retries: usize,
    pub disable_temperature_change: bool,
    pub hunter: AiHunterConfig,
}

impl DuplicateCheck {
    pub fn load(cfg: &ConfigStore) -> Option<Self> {
        if !cfg.get_bool_any(&["retry_duplicate_bodies"], false) {
            return None;
        }
        let mode = cfg
            .get_str("duplicate_detection_mode")
            .unwrap_or_else(|| "basic".into())
            .trim()
            .to_ascii_lowercase();
        if mode == "off" {
            return None;
        }
        let get = |k: &str| -> Option<Value> { cfg.get(k).ok().flatten() };
        let hunter = AiHunterConfig::from_lookup(&get);
        Some(Self {
            mode,
            lookback: cfg.get_u64_any(&["duplicate_lookback_chapters"], 5).max(1) as usize,
            // AI Hunter's Retry Attempts (spin box 1-10, default 6) is the duplicate retry count
            // in every detection mode (`max_duplicate_retries`).
            max_retries: hunter.retry_attempts.clamp(1, 10),
            disable_temperature_change: hunter.disable_temperature_change,
            hunter,
        })
    }

    /// `check_duplicate_content`: `Some(similarity %)` when `result` duplicates one of the
    /// earlier chapters' outputs (`previous`, nearest last).
    pub fn duplicate_of(&self, result: &str, previous: &[String]) -> Option<u32> {
        match self.mode.as_str() {
            "ai-hunter" | "ai_hunter" => self.ai_hunter(result, previous),
            "cascading" => {
                let (dup, best) = basic_check(result, previous);
                if dup {
                    return Some(best);
                }
                if best >= 60 {
                    return self.ai_hunter(result, previous);
                }
                None
            }
            _ => {
                let (dup, best) = basic_check(result, previous);
                dup.then_some(best)
            }
        }
    }

    fn ai_hunter(&self, result: &str, previous: &[String]) -> Option<u32> {
        let clean_a = hunter::preprocess_text(result, &self.hunter);
        let feat_a = hunter::extract_features(&clean_a);
        for prev in previous {
            let clean_b = hunter::preprocess_text(prev, &self.hunter);
            let feat_b = hunter::extract_features(&clean_b);
            let sims = hunter::all_similarities(&clean_a, &feat_a, &clean_b, &feat_b, &self.hunter);
            let (dup, conf, _) = hunter::evaluate_duplicate(&sims, &self.hunter);
            if dup {
                return Some((conf * 100.0).round().clamp(0.0, 100.0) as u32);
            }
        }
        None
    }

    /// The temperature of duplicate retry `attempt` (1-based): the same at first, +0.1 per retry,
    /// back to the original after the third (when Glossarion clears the history), then +0.1 again.
    pub fn retry_temperature(&self, original: Option<f32>, attempt: usize) -> Option<f32> {
        let t = original?;
        if self.disable_temperature_change || attempt <= 1 {
            return Some(t);
        }
        let steps = if attempt >= 3 { attempt - 3 } else { attempt - 1 };
        Some((t + 0.1 * steps as f32).min(1.0))
    }
}

fn plain_sample(html: &str) -> String {
    static TAGS: OnceLock<Regex> = OnceLock::new();
    let re = TAGS.get_or_init(|| Regex::new(r"<[^>]+>").expect("valid regex"));
    let clean = re.replace_all(html, "").trim().to_lowercase();
    clean.chars().take(1000).collect()
}

/// `_check_duplicate_basic`: tags removed, lower case, the first 1000 characters, duplicate at
/// a SequenceMatcher ratio of 85% or more. Returns `(duplicate, best similarity %)`.
pub fn basic_check(result: &str, previous: &[String]) -> (bool, u32) {
    let a = plain_sample(result);
    let mut best = 0u32;
    for prev in previous {
        let ratio = hunter::sequence_ratio(&a, &plain_sample(prev));
        let pct = (ratio * 100.0) as u32;
        if ratio >= 0.85 {
            return (true, pct);
        }
        best = best.max(pct);
    }
    (false, best)
}

/// What a failed chapter writes (`_failure_output_for_save`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureOutput {
    /// The provider's text (Save Partial / Save Prohibited Results).
    Provider,
    /// The source chapter (Preserve Original Text on Failure).
    Source,
    /// Nothing is written.
    Nothing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    Truncated,
    Prohibited,
    ApiError,
}

impl FailureKind {
    /// The QA issue Glossarion records for it.
    pub fn qa_issue(self) -> &'static str {
        match self {
            FailureKind::Truncated => "TRUNCATED",
            FailureKind::Prohibited => "PROHIBITED_CONTENT",
            FailureKind::ApiError => "API_ERROR",
        }
    }
}

/// The failure save switches of a run.
#[derive(Debug, Clone, Copy)]
pub struct FailureSave {
    pub save_partial: bool,
    pub save_prohibited: bool,
    pub preserve_original: bool,
}

impl FailureSave {
    pub fn load(cfg: &ConfigStore) -> Self {
        Self {
            save_partial: cfg.get_bool_any(&["save_partial_results"], true),
            save_prohibited: cfg.get_bool_any(&["save_prohibited_results"], false),
            preserve_original: cfg.get_bool_any(&["preserve_original_text_on_failure"], false),
        }
    }

    /// The dedicated switch of the failure wins; otherwise the source is kept when Preserve
    /// Original Text is on; otherwise nothing is saved.
    pub fn output_for(&self, kind: FailureKind) -> FailureOutput {
        let dedicated = match kind {
            FailureKind::Truncated => self.save_partial,
            FailureKind::Prohibited | FailureKind::ApiError => self.save_prohibited,
        };
        if dedicated {
            FailureOutput::Provider
        } else if self.preserve_original {
            FailureOutput::Source
        } else {
            FailureOutput::Nothing
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::{json, Map};

    fn cfg_with(pairs: &[(&str, Value)]) -> (tempfile::TempDir, ConfigStore) {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open(&tmp.path().join("cfg.db")).unwrap();
        let cfg = ConfigStore::new(db);
        let mut up = Map::new();
        for (k, v) in pairs {
            up.insert((*k).to_string(), v.clone());
        }
        if !up.is_empty() {
            cfg.patch(&up).unwrap();
        }
        (tmp, cfg)
    }

    #[test]
    fn duplicate_check_is_off_unless_retry_is_on() {
        let (_t, cfg) = cfg_with(&[]);
        assert!(DuplicateCheck::load(&cfg).is_none());
        let (_t, cfg) = cfg_with(&[("retry_duplicate_bodies", json!(true))]);
        let dc = DuplicateCheck::load(&cfg).unwrap();
        assert_eq!(dc.mode, "basic");
        assert_eq!(dc.max_retries, 6);
        let body = "<p>The knight drew his sword and the hall fell silent as the king rose.</p>";
        assert!(dc.duplicate_of(body, &[body.to_string()]).is_some());
        assert!(dc
            .duplicate_of(body, &["<p>A completely different chapter about the sea and boats.</p>".into()])
            .is_none());
    }

    #[test]
    fn retry_temperature_follows_glossarion() {
        let (_t, cfg) = cfg_with(&[("retry_duplicate_bodies", json!(true))]);
        let dc = DuplicateCheck::load(&cfg).unwrap();
        assert_eq!(dc.retry_temperature(Some(0.3), 1), Some(0.3));
        assert!((dc.retry_temperature(Some(0.3), 2).unwrap() - 0.4).abs() < 1e-6);
        assert_eq!(dc.retry_temperature(Some(0.3), 3), Some(0.3));
        assert!((dc.retry_temperature(Some(0.3), 5).unwrap() - 0.5).abs() < 1e-6);
        assert_eq!(dc.retry_temperature(None, 2), None);
    }

    #[test]
    fn ai_hunter_retry_settings_drive_the_duplicate_loop() {
        // saved as Glossarion saves them: inside the ai_hunter_config object
        let (_t, cfg) = cfg_with(&[
            ("retry_duplicate_bodies", json!(true)),
            (
                "ai_hunter_config",
                json!({"retry_attempts": 2, "disable_temperature_change": true}),
            ),
        ]);
        let dc = DuplicateCheck::load(&cfg).unwrap();
        assert_eq!(dc.max_retries, 2);
        // the configured temperature on every retry
        for attempt in 1..=5 {
            assert_eq!(dc.retry_temperature(Some(0.7), attempt), Some(0.7));
        }
        let (_t, cfg) = cfg_with(&[
            ("retry_duplicate_bodies", json!(true)),
            ("ai_hunter_config.retry_attempts", json!(4)),
        ]);
        let dc = DuplicateCheck::load(&cfg).unwrap();
        assert_eq!(dc.max_retries, 4);
        assert!(!dc.disable_temperature_change);
        // steps start from the configured temperature, capped at 1.0
        assert!((dc.retry_temperature(Some(0.95), 2).unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn failure_output_prefers_the_dedicated_switch() {
        let (_t, cfg) = cfg_with(&[]);
        let fs = FailureSave::load(&cfg);
        assert_eq!(fs.output_for(FailureKind::Truncated), FailureOutput::Provider);
        assert_eq!(fs.output_for(FailureKind::Prohibited), FailureOutput::Nothing);
        let (_t, cfg) = cfg_with(&[
            ("save_partial_results", json!(false)),
            ("preserve_original_text_on_failure", json!(true)),
        ]);
        let fs = FailureSave::load(&cfg);
        assert_eq!(fs.output_for(FailureKind::Truncated), FailureOutput::Source);
        assert_eq!(fs.output_for(FailureKind::ApiError), FailureOutput::Source);
        let (_t, cfg) = cfg_with(&[("save_prohibited_results", json!(true))]);
        assert_eq!(
            FailureSave::load(&cfg).output_for(FailureKind::Prohibited),
            FailureOutput::Provider
        );
    }
}
