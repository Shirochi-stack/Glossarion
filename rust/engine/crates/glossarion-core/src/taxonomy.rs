//! Glossarion Rust Settings taxonomy (`src/taxonomy.json`). The binary keeps it gzip-compressed
//! (build.rs; about a tenth of the 0.8 MB file) and inflates it once, on first use.

use std::io::Read;
use std::sync::OnceLock;

const TAXONOMY_GZ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/taxonomy.json.gz"));

/// The taxonomy JSON text.
pub fn json() -> &'static str {
    static JSON: OnceLock<String> = OnceLock::new();
    JSON.get_or_init(|| {
        let mut s = String::new();
        flate2::read::GzDecoder::new(TAXONOMY_GZ)
            .read_to_string(&mut s)
            .expect("the embedded taxonomy inflates (build.rs wrote it)");
        s
    })
}

/// Derefs to [`json()`], so `serde_json::from_str(TAXONOMY_JSON)` keeps working.
pub struct Taxonomy(());

impl std::ops::Deref for Taxonomy {
    type Target = str;
    fn deref(&self) -> &str {
        json()
    }
}

/// Full curated Settings taxonomy JSON (see [`json()`]).
pub static TAXONOMY_JSON: &Taxonomy = &Taxonomy(());

/// PySide6's default model (the `model` default in the Settings screen); the engine uses it when no
/// model is saved.
pub const DEFAULT_MODEL: &str = "authgpt/gpt-6-luna";

#[cfg(test)]
mod tests {
    use serde_json::Value;

    /// `pyside6_defaults.json`, written by `rust/scripts/sync_settings_defaults.py` from the PySide6 sources.
    fn pyside6_table() -> Value {
        serde_json::from_str(include_str!("pyside6_defaults.json")).unwrap()
    }

    fn taxonomy_defaults() -> std::collections::HashMap<String, Value> {
        let tax: Value = serde_json::from_str(super::TAXONOMY_JSON).unwrap();
        let mut out = std::collections::HashMap::new();
        let mut add = |item: &Value| {
            if let Some(key) = item.get("key").and_then(|k| k.as_str()) {
                out.insert(key.to_string(), item.get("default").cloned().unwrap_or(Value::Null));
            }
        };
        for cat in tax["categories"].as_array().unwrap() {
            for sub in cat["subtabs"].as_array().unwrap() {
                for item in sub["settings"].as_array().unwrap() {
                    add(item);
                }
            }
        }
        for item in tax["hidden"].as_array().unwrap() {
            add(item);
        }
        out
    }

    /// JSON equality with numbers compared by value (PySide6's `3.0` is the taxonomy's `3`).
    fn same(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
            (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
            (Value::Object(x), Value::Object(y)) => {
                x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
            }
            _ => a == b,
        }
    }

    #[test]
    fn taxonomy_defaults_match_pyside6() {
        let table = pyside6_table();
        let tax = taxonomy_defaults();
        let differs = table["rust_differs"].as_object().unwrap();
        let mut wrong = Vec::new();
        let mut checked = 0;
        for (key, want) in table["defaults"].as_object().unwrap() {
            let Some(have) = tax.get(key) else { continue };
            let want = differs.get(key).map(|d| &d["rust"]).unwrap_or(want);
            checked += 1;
            if !same(have, want) {
                wrong.push(format!("{key}: taxonomy {have} != PySide6 {want}"));
            }
        }
        assert!(checked > 800, "only {checked} taxonomy keys have a PySide6 default");
        assert!(wrong.is_empty(), "taxonomy defaults differ from PySide6:\n{}", wrong.join("\n"));
    }

    #[test]
    fn default_model_is_the_pyside6_default() {
        assert_eq!(pyside6_table()["defaults"]["model"], super::DEFAULT_MODEL);
        assert_eq!(taxonomy_defaults()["model"], super::DEFAULT_MODEL);
    }

    #[test]
    fn pyside6_run_defaults() {
        // The defaults the owner checks first: model, prompt profile, API delay, temperature,
        // output limit, batching, retries.
        let tax = taxonomy_defaults();
        assert_eq!(tax["active_profile"], "Universal");
        assert!(same(&tax["delay"], &serde_json::json!(3.0)));
        assert!(same(&tax["delay_max"], &serde_json::json!(7.0)));
        assert!(same(&tax["translation_temperature"], &serde_json::json!(0.3)));
        assert!(same(&tax["max_output_tokens"], &serde_json::json!(128000)));
        assert!(same(&tax["batch_size"], &serde_json::json!(5)));
        assert!(same(&tax["max_retries"], &serde_json::json!(7)));
    }

    #[test]
    fn the_compressed_taxonomy_matches_the_source_file() {
        assert_eq!(super::json(), include_str!("taxonomy.json"));
        let v: serde_json::Value = serde_json::from_str(super::TAXONOMY_JSON).unwrap();
        assert!(v.get("categories").and_then(|c| c.as_array()).is_some_and(|c| !c.is_empty()));
    }
}