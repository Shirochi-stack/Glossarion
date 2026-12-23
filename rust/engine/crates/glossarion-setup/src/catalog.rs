//! The PySide6 app's package catalog (`catalog.json`): ids, titles, "what it is for" lines, groups and
//! rules, exported from `src/runtime_packages.py` `CATALOG` so the installer says the same words as the
//! app's Settings > Update Manager > Packages. `tests/test_setup_catalog.py` fails when the two differ.
//! The sizes are not here: they come from the release's package manifest.

use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct CatalogEntry {
    pub id: String,
    pub title: String,
    pub purpose: String,
    pub group: String,
    #[serde(default)]
    pub needs_any: Vec<String>,
    #[serde(default)]
    pub conflicts: Vec<String>,
    #[serde(default)]
    pub replaces: Vec<String>,
    #[serde(default)]
    pub platforms: Vec<String>,
    #[serde(default)]
    pub approx_size: u64,
    /// Another build of that package, offered beside it as a choice (`gpu` is the GPU build of `pytorch`).
    #[serde(default)]
    pub variant_of: String,
    #[serde(default)]
    pub delegate: String,
}

const CATALOG_JSON: &str = include_str!("catalog.json");

/// The catalog, in the app's display order.
pub fn python_catalog() -> Vec<CatalogEntry> {
    serde_json::from_str(CATALOG_JSON).expect("catalog.json is valid")
}

/// The target of the PySide6 build (`runtime_packages.current_target()` of Python 3.12 on Windows x64).
pub const PYSIDE_TARGET: &str = "cp312-win_amd64";

/// The release asset holding the package list of a target.
pub fn manifest_asset_name(target: &str) -> String {
    format!("Glossarion_packages_manifest_{target}.json")
}

/// What the installer reads of `Glossarion_packages_manifest_<target>.json`: the wheels' sizes per package.
#[derive(Clone, Debug, Default)]
pub struct Manifest {
    pub app_version: String,
    pub target: String,
    /// package id -> total bytes of its wheels
    pub sizes: BTreeMap<String, u64>,
}

impl Manifest {
    /// Parse and check the file (`runtime_packages.parse_manifest`: schema 1, the target, a wheel list per
    /// package with positive sizes).
    pub fn parse(json: &str, target: &str) -> Result<Manifest, String> {
        let bad = |detail: String| format!("The package list is damaged: {detail}");
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| bad(e.to_string()))?;
        if v.get("schema_version").and_then(|s| s.as_u64()) != Some(1) {
            return Err(bad("unknown schema".into()));
        }
        let got = v.get("target").and_then(|t| t.as_str()).unwrap_or("");
        if got != target {
            return Err(bad(format!("it is for {got}, this app needs {target}")));
        }
        let packages = v.get("packages").and_then(|p| p.as_object()).ok_or_else(|| bad("no packages".into()))?;
        let mut sizes = BTreeMap::new();
        for (id, entry) in packages {
            let wheels = entry
                .get("wheels")
                .and_then(|w| w.as_array())
                .ok_or_else(|| bad(format!("{id} has no wheel list")))?;
            let mut total = 0u64;
            for w in wheels {
                let size = w.get("size").and_then(|s| s.as_u64()).filter(|s| *s > 0);
                total += size.ok_or_else(|| bad(format!("{id}: a wheel has no size")))?;
            }
            sizes.insert(id.clone(), total);
        }
        Ok(Manifest {
            app_version: v.get("app_version").and_then(|s| s.as_str()).unwrap_or("").to_string(),
            target: got.to_string(),
            sizes,
        })
    }

    pub fn has(&self, id: &str) -> bool {
        self.sizes.contains_key(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalog_has_the_app_and_every_package() {
        let c = python_catalog();
        let ids: Vec<&str> = c.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(ids, ["app", "manga", "gpu", "pytorch", "huggingface", "qa_truncation", "argos", "local_voice", "ffmpeg"]);
        assert_eq!(c[0].group, "mandatory");
        let gpu = c.iter().find(|e| e.id == "gpu").unwrap();
        assert_eq!(gpu.variant_of, "pytorch");
        assert_eq!((gpu.group.as_str(), gpu.title.as_str()), ("recommended", "PyTorch (GPU)"));
        assert_eq!(gpu.replaces, ["pytorch"]);
    }

    #[test]
    fn the_manifest_is_checked() {
        let ok = r#"{"schema_version":1,"target":"cp312-win_amd64","app_version":"9.15.35","packages":{
            "manga":{"wheels":[{"size":10},{"size":5}]},"gpu":{"wheels":[{"size":7}]}}}"#;
        let m = Manifest::parse(ok, PYSIDE_TARGET).unwrap();
        assert_eq!(m.sizes["manga"], 15);
        assert!(m.has("gpu") && !m.has("argos"));
        assert_eq!(m.app_version, "9.15.35");
        assert!(Manifest::parse(ok, "cp313-win_amd64").is_err());
        assert!(Manifest::parse(&ok.replace("\"schema_version\":1", "\"schema_version\":2"), PYSIDE_TARGET).is_err());
        assert!(Manifest::parse(&ok.replace("{\"size\":7}", "{\"size\":0}"), PYSIDE_TARGET).is_err());
        assert!(Manifest::parse("[]", PYSIDE_TARGET).is_err());
    }
}
