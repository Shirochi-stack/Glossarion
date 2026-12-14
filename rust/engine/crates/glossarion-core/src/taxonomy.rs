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

#[cfg(test)]
mod tests {
    #[test]
    fn the_compressed_taxonomy_matches_the_source_file() {
        assert_eq!(super::json(), include_str!("taxonomy.json"));
        let v: serde_json::Value = serde_json::from_str(super::TAXONOMY_JSON).unwrap();
        assert!(v.get("categories").and_then(|c| c.as_array()).is_some_and(|c| !c.is_empty()));
    }
}