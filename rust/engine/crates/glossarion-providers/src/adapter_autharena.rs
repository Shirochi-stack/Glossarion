//! `autharena/`: arena.ai through the LMArenaBridge runtime.
//!
//! The Python route (`autharena_proxy.py`) downloads LMArenaBridge (a ~5,000-line FastAPI server)
//! into a uv-managed Python venv, loads it inside Glossarion's own Python worker with its browser
//! factory swapped for `autharena_browser.py`, and relays that browser to a Qt WebEngine window
//! which holds the arena.ai login and mints the reCAPTCHA tokens every request needs. The Rust app
//! ships no Python worker files and no Qt WebEngine, and a headless Chrome is refused by Arena's
//! reCAPTCHA scoring, so this route cannot work here. The adapter registers it (so
//! `autharena/<model>` resolves and its default model list shows) and answers requests with that
//! reason; the desktop keeps its sign-in buttons disabled with the same text.
use crate::adapter::{CompletionRequest, CompletionResponse, ModelEntry, ModelProvider};
use crate::manifest::ProviderManifest;
use anyhow::{bail, Result};
use async_trait::async_trait;

pub const UNSUPPORTED_MESSAGE: &str = "AuthArena (arena.ai) is not available in the Rust app: it runs LMArenaBridge (a Python server) inside Glossarion's Python worker, with a Qt WebEngine browser that holds the arena.ai login and mints its reCAPTCHA tokens. The Rust app ships neither. Use the Python app for this route.";

pub struct AuthArenaAdapter {
    pub manifest: ProviderManifest,
}

#[async_trait]
impl ModelProvider for AuthArenaAdapter {
    async fn complete(&self, _req: CompletionRequest) -> Result<CompletionResponse> {
        bail!("{UNSUPPORTED_MESSAGE}")
    }

    async fn list_models(
        &self,
        _api_key: &str,
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        Ok(self
            .manifest
            .default_models
            .iter()
            .map(|id| ModelEntry {
                id: id.clone(),
                provider: self.manifest.id.clone(),
                polled: false,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_report_the_gap() {
        assert!(UNSUPPORTED_MESSAGE.contains("not available in the Rust app"));
    }
}
