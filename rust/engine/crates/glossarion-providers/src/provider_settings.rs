//! Settings that browser/proxy providers read at request time.
//!
//! Adapters get a [`crate::CompletionRequest`] and nothing else, but a few taxonomy settings
//! steer them (Vertex AI location, the AuthGem GCP project, the AuthZA access mode). The
//! engine copies those values here with [`apply`] whenever it holds the settings (before a
//! translation call, when polling models, on sign-in); adapters read them with [`get`].
//! Environment variables Python Glossarion also honours stay a fallback.

use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// `(setting key, environment variable fallback)` for every setting this module carries.
pub const TRACKED: &[(&str, &str)] = &[
    ("vertex_ai_location", "VERTEX_AI_LOCATION"),
    ("authgem_project", "GOOGLE_CLOUD_PROJECT"),
    ("authza_use_general_api", "AUTHZA_USE_GENERAL_API"),
];

fn store() -> &'static RwLock<HashMap<String, String>> {
    static STORE: OnceLock<RwLock<HashMap<String, String>>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Copy the tracked settings out of the whole settings map.
pub fn apply(all: &Map<String, Value>) {
    for (key, _) in TRACKED {
        if let Some(value) = all.get(*key) {
            set(key, &value_to_string(value));
        }
    }
}

fn value_to_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.trim().to_string(),
        Value::Bool(b) => (if *b { "1" } else { "0" }).to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

pub fn set(key: &str, value: &str) {
    if let Ok(mut guard) = store().write() {
        guard.insert(key.to_string(), value.trim().to_string());
    }
}

/// The saved value, else the environment fallback, `None` when both are empty.
pub fn get(key: &str) -> Option<String> {
    if let Ok(guard) = store().read() {
        if let Some(value) = guard.get(key) {
            if !value.trim().is_empty() {
                return Some(value.trim().to_string());
            }
        }
    }
    let env_name = TRACKED.iter().find(|(k, _)| *k == key).map(|(_, e)| *e)?;
    std::env::var(env_name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

pub fn get_bool(key: &str) -> bool {
    get(key)
        .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn apply_copies_tracked_settings_and_converts_bools() {
        let all = json!({
            "vertex_ai_location": " us-central1 ",
            "authza_use_general_api": true,
            "unrelated": "x"
        });
        apply(all.as_object().unwrap());
        assert_eq!(get("vertex_ai_location").as_deref(), Some("us-central1"));
        assert!(get_bool("authza_use_general_api"));
        assert_eq!(get("unrelated"), None);
        let off = json!({ "authza_use_general_api": false });
        apply(off.as_object().unwrap());
        assert!(!get_bool("authza_use_general_api"));
    }
}
