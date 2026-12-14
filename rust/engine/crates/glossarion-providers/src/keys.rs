use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};

/// Logical request context used to route calls to dedicated key pools and check `disabled_contexts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KeyContext {
    Translation,
    GlossaryExtraction,
    GlossaryRefinement,
    MultipassRefinement,
    QaScan,
    /// AI truncation detection (and AI image review) of the QA scanner.
    AiTruncation,
    Metadata,
    RollingSummary,
    TruncationRetry,
    Fallback,
}

impl KeyContext {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Translation => "translation",
            Self::GlossaryExtraction => "glossary_extraction",
            Self::GlossaryRefinement => "glossary_refinement",
            Self::MultipassRefinement => "refinement",
            Self::QaScan => "qa_scan",
            Self::AiTruncation => "ai_truncation",
            Self::Metadata => "metadata",
            Self::RollingSummary => "rolling_summary",
            Self::TruncationRetry => "truncation_retry",
            Self::Fallback => "fallback",
        }
    }

    pub fn pool_id(&self) -> &'static str {
        match self {
            Self::Translation => "multi",
            Self::GlossaryExtraction => "glossary",
            Self::GlossaryRefinement => "glossary_refinement",
            Self::MultipassRefinement => "refinement",
            Self::QaScan => "qa_scan",
            Self::AiTruncation => "ai_truncation_detection",
            Self::Metadata => "metadata",
            Self::RollingSummary => "rolling_summary",
            Self::TruncationRetry => "truncation_retry",
            Self::Fallback => "fallback",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KeyPoolEntry {
    pub id: i64,
    pub name: String,
    #[serde(default)]
    pub provider: String,
    pub api_key: String,
    pub model: String,
    pub custom_endpoint: String,
    pub enabled: bool,
    pub cooldown_until: i64,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub thinking_budget: Option<u32>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default = "default_cooldown_secs")]
    pub cooldown_secs: u64,
    #[serde(default)]
    pub api_call_delay_ms: u64,
    #[serde(default)]
    pub api_call_delay_max_ms: u64,
    #[serde(default)]
    pub disabled_contexts: Vec<String>,
    #[serde(default)]
    pub request_parameters: Option<Map<String, Value>>,
    #[serde(default)]
    pub uses: u64,
    #[serde(default)]
    pub successes: u64,
    #[serde(default)]
    pub errors: u64,
    #[serde(default)]
    pub last_error: String,
    /// True for local/OAuth/browser entries that don't require a static API key string.
    #[serde(default)]
    pub keyless: bool,
}

fn default_cooldown_secs() -> u64 {
    60
}

/// Providers that work without an API key string: local servers (including the managed
/// `ollamapull` / `koboldpull`), sign-in routes (numbered accounts such as `authgpt2` too),
/// the free OpenCode tiers, and Vertex / Google Translate, which use a service-account file.
pub fn is_keyless_provider(provider: &str) -> bool {
    let p = provider.trim().to_ascii_lowercase();
    matches!(
        p.as_str(),
        "ollama"
            | "authcd"
            | "authgem"
            | "authgpt"
            | "authnd"
            | "opera"
            | "lmstudio"
            | "local"
            | "ollamapull"
            | "koboldpull"
            | "authgem-vertex"
            | "antigravity"
            | "authza"
            | "ocagy"
            | "autharena"
            | "search-gemini"
            | "authds"
            | "authchatgpt"
            | "authgrok"
            | "authnan"
            | "opencode"
            | "ocz"
            | "vertex"
            | "google-translate"
            | "google-translate-free"
    ) || matches!(
        crate::manifest::parse_numbered_account(&p),
        Some((_, _, len)) if len == p.len()
    )
}

impl KeyPoolEntry {
    pub fn is_eligible_for(&self, context: Option<KeyContext>) -> bool {
        if !self.enabled {
            return false;
        }
        if !self.keyless && self.api_key.trim().is_empty() {
            // Allow entries for keyless providers (local servers, sign-in routes, service accounts)
            if !is_keyless_provider(&self.provider) {
                return false;
            }
        }
        if let Some(ctx) = context {
            let ctx_name = ctx.as_str();
            if self
                .disabled_contexts
                .iter()
                .any(|d| d.eq_ignore_ascii_case(ctx_name))
            {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone)]
pub enum PoolPick {
    Ready(KeyPoolEntry),
    AllCoolingDown {
        wait_secs: u64,
        soonest: KeyPoolEntry,
    },
    Empty,
}

struct RotatorState {
    cursor: usize,
    sticky_uses: usize,
    entries: Vec<KeyPoolEntry>,
    force_rotation: bool,
    rotation_frequency: usize,
}

/// Thread-safe API key rotator supporting sticky reuse (for prompt caching),
/// configurable `force_key_rotation` / `rotation_frequency`, per-context filtering,
/// per-key cooldowns, and shortest-cooldown inspection without unnecessary sleeps.
#[derive(Clone)]
pub struct KeyRotator {
    inner: Arc<Mutex<RotatorState>>,
}

impl Default for KeyRotator {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl KeyRotator {
    pub fn new(entries: Vec<KeyPoolEntry>) -> Self {
        Self::with_rotation(entries, true, 1)
    }

    pub fn with_rotation(
        entries: Vec<KeyPoolEntry>,
        force_rotation: bool,
        rotation_frequency: usize,
    ) -> Self {
        Self {
            inner: Arc::new(Mutex::new(RotatorState {
                cursor: 0,
                sticky_uses: 0,
                entries,
                force_rotation,
                rotation_frequency: rotation_frequency.max(1),
            })),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pick the next ready key (or report shortest cooldown if all eligible keys are cooling down).
    pub fn pick_for(&self, context: Option<KeyContext>, exclude_ids: &HashSet<i64>) -> PoolPick {
        let Ok(mut guard) = self.inner.lock() else {
            return PoolPick::Empty;
        };
        let now = Utc::now().timestamp();
        let len = guard.entries.len();
        if len == 0 {
            return PoolPick::Empty;
        }

        // Determine starting index: sticky mode keeps current index if ready & not excluded;
        // force_rotation advances after `rotation_frequency` consecutive uses.
        let start_idx = guard.cursor % len;
        let mut soonest: Option<(i64, KeyPoolEntry)> = None;

        for offset in 0..len {
            let idx = (start_idx + offset) % len;
            let entry = &guard.entries[idx];
            if exclude_ids.contains(&entry.id) || !entry.is_eligible_for(context) {
                continue;
            }
            if entry.cooldown_until <= now {
                guard.entries[idx].uses += 1;
                let chosen = guard.entries[idx].clone();
                if guard.force_rotation {
                    guard.sticky_uses += 1;
                    if guard.sticky_uses >= guard.rotation_frequency || offset > 0 {
                        guard.cursor = (idx + 1) % len;
                        guard.sticky_uses = 0;
                    }
                } else {
                    // Sticky: stay pinned to this healthy key until it cools down
                    guard.cursor = idx;
                }
                return PoolPick::Ready(chosen);
            } else {
                let rem = (entry.cooldown_until - now).max(1);
                if soonest.as_ref().map(|(s, _)| rem < *s).unwrap_or(true) {
                    soonest = Some((rem, entry.clone()));
                }
            }
        }

        if let Some((wait_secs, soonest_entry)) = soonest {
            PoolPick::AllCoolingDown {
                wait_secs: wait_secs as u64,
                soonest: soonest_entry,
            }
        } else {
            PoolPick::Empty
        }
    }

    /// Convenience wrapper compatible with earlier callers.
    pub fn next_available(&self) -> Option<KeyPoolEntry> {
        match self.pick_for(None, &HashSet::new()) {
            PoolPick::Ready(e) => Some(e),
            _ => None,
        }
    }

    pub fn mark_cooldown(&self, entry_id: i64, seconds: i64) {
        if let Ok(mut guard) = self.inner.lock() {
            let until = Utc::now().timestamp() + seconds.max(1);
            let len = guard.entries.len();
            let mut advance_to = None;
            for (i, item) in guard.entries.iter_mut().enumerate() {
                if item.id == entry_id {
                    item.cooldown_until = until;
                    item.errors += 1;
                    advance_to = Some(i);
                }
            }
            if let Some(i) = advance_to {
                if len > 1 && guard.cursor % len == i {
                    guard.cursor = (i + 1) % len;
                    guard.sticky_uses = 0;
                }
            }
        }
    }

    pub fn record_success(&self, entry_id: i64) {
        if let Ok(mut guard) = self.inner.lock() {
            for item in &mut guard.entries {
                if item.id == entry_id {
                    item.successes += 1;
                    item.last_error.clear();
                }
            }
        }
    }

    pub fn record_error(&self, entry_id: i64, err: &str) {
        if let Ok(mut guard) = self.inner.lock() {
            for item in &mut guard.entries {
                if item.id == entry_id {
                    item.errors += 1;
                    item.last_error = err.chars().take(200).collect();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates_respects_cooldown_and_reports_shortest_wait() {
        let rot = KeyRotator::with_rotation(
            vec![
                KeyPoolEntry {
                    id: 1,
                    name: "K1".into(),
                    api_key: "sk-1".into(),
                    enabled: true,
                    ..Default::default()
                },
                KeyPoolEntry {
                    id: 2,
                    name: "K2".into(),
                    api_key: "sk-2".into(),
                    enabled: true,
                    ..Default::default()
                },
            ],
            true,
            1,
        );
        assert_eq!(rot.next_available().unwrap().id, 1);
        assert_eq!(rot.next_available().unwrap().id, 2);
        rot.mark_cooldown(1, 60);
        assert_eq!(rot.next_available().unwrap().id, 2);
        rot.mark_cooldown(2, 15);
        match rot.pick_for(None, &HashSet::new()) {
            PoolPick::AllCoolingDown { wait_secs, soonest } => {
                assert_eq!(soonest.id, 2);
                assert!(wait_secs <= 15 && wait_secs >= 1);
            }
            other => panic!("Expected AllCoolingDown, got {other:?}"),
        }
    }

    #[test]
    fn keyless_providers_include_the_new_local_and_numbered_ones() {
        for p in ["lmstudio", "local", "ollamapull", "koboldpull", "ocz", "vertex", "authgpt2", "AuthCd3"] {
            assert!(is_keyless_provider(p), "{p} should not need a key");
        }
        for p in ["mistral", "groq", "deepl", "authgpt2x", "authgpt0"] {
            assert!(!is_keyless_provider(p), "{p} needs a key");
        }
        let entry = KeyPoolEntry {
            provider: "authgpt2".into(),
            enabled: true,
            ..Default::default()
        };
        assert!(entry.is_eligible_for(None));
    }

    #[test]
    fn sticky_mode_stays_on_healthy_key_and_rotates_on_cooldown() {
        let rot = KeyRotator::with_rotation(
            vec![
                KeyPoolEntry {
                    id: 1,
                    name: "K1".into(),
                    api_key: "sk-1".into(),
                    enabled: true,
                    ..Default::default()
                },
                KeyPoolEntry {
                    id: 2,
                    name: "K2".into(),
                    api_key: "sk-2".into(),
                    enabled: true,
                    ..Default::default()
                },
            ],
            false,
            1,
        );
        assert_eq!(rot.next_available().unwrap().id, 1);
        assert_eq!(rot.next_available().unwrap().id, 1);
        rot.mark_cooldown(1, 30);
        assert_eq!(rot.next_available().unwrap().id, 2);
    }
}
