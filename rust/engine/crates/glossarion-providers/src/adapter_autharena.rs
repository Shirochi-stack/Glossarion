//! `autharena/`: arena.ai through the LMArenaBridge runtime.
//!
//! The Python route (`autharena_proxy.py`) downloads LMArenaBridge, runs it on localhost and
//! relays its browser requests through an embedded Qt web view that carries the arena.ai login
//! and reCAPTCHA tokens. The Rust app has no embedded web view, and the bridge's browser relay
//! has not been ported, so this adapter registers the route (so `autharena/<model>` resolves,
//! shows in the provider list and its model list is the Python default list) but answers
//! requests with an explicit message instead of failing obscurely.

use crate::adapter::{CompletionRequest, CompletionResponse, ModelEntry, ModelProvider};
use crate::manifest::ProviderManifest;
use anyhow::{bail, Result};
use async_trait::async_trait;

pub const UNSUPPORTED_MESSAGE: &str = "AuthArena (arena.ai) is not available in the Rust app yet: it needs LMArenaBridge plus an in-app browser relay for the arena.ai login. Use the Python app for this route, or the other signed-in routes (authgem, authgpt, authclaude, search/gemini).";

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
        assert!(UNSUPPORTED_MESSAGE.contains("not available in the Rust app yet"));
    }
}
