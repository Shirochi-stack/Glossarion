//! One entry point for the sign-in state of the managed (local proxy / CLI) providers:
//! `antigravity/`, `authza/`, `ocagy/` and `autharena/`. The server routes their
//! `/api/auth/{id}` calls here instead of through the OAuth token store.

use crate::manifest::{AdapterKind, ProviderManifest};
use crate::managed_runtime::quiet_log;
use crate::{adapter_antigravity, adapter_authza, adapter_ocagy};
use anyhow::{bail, Result};

/// True for providers whose sign-in is handled here.
pub fn handles(manifest: &ProviderManifest) -> bool {
    manifest.adapter.is_managed()
}

/// `(signed in, account label)`.
pub fn status(manifest: &ProviderManifest) -> (bool, Option<String>) {
    match manifest.adapter {
        AdapterKind::Antigravity => adapter_antigravity::status(manifest),
        AdapterKind::AuthZa => adapter_authza::status(manifest),
        AdapterKind::Ocagy => adapter_ocagy::status(),
        _ => (false, None),
    }
}

/// The short status the provider list shows.
pub fn status_text(manifest: &ProviderManifest) -> String {
    match manifest.adapter {
        AdapterKind::AuthArena => "Not supported yet".to_string(),
        _ => {
            if status(manifest).0 {
                "Signed in".to_string()
            } else {
                "Sign in required".to_string()
            }
        }
    }
}

/// Start the provider's sign-in. Returns a short message for the Settings screen.
pub async fn login(manifest: &ProviderManifest) -> Result<String> {
    match manifest.adapter {
        AdapterKind::Antigravity => adapter_antigravity::login(manifest).await,
        AdapterKind::AuthZa => {
            adapter_authza::login(manifest, 0, &quiet_log()).await?;
            Ok("Z.AI login saved.".to_string())
        }
        AdapterKind::Ocagy => adapter_ocagy::launch_login(manifest),
        AdapterKind::AuthArena => bail!("{}", crate::adapter_autharena::UNSUPPORTED_MESSAGE),
        _ => bail!("Provider '{}' has no managed sign-in", manifest.id),
    }
}

/// Sign out. Returns a short message.
pub async fn logout(manifest: &ProviderManifest) -> Result<String> {
    match manifest.adapter {
        AdapterKind::Antigravity => {
            let removed = adapter_antigravity::logout(manifest).await?;
            Ok(format!("Removed {removed} Antigravity account(s)."))
        }
        AdapterKind::AuthZa => {
            let ids = adapter_authza::saved_account_ids(manifest);
            let mut removed = 0usize;
            for id in ids {
                if adapter_authza::logout(manifest, id)? {
                    removed += 1;
                }
            }
            Ok(format!("Removed {removed} Z.AI login(s)."))
        }
        AdapterKind::Ocagy => {
            let removed = adapter_ocagy::logout()?;
            Ok(format!("Removed {removed} OpenCode Antigravity account(s)."))
        }
        _ => Ok(String::new()),
    }
}

/// Re-check the sign-in (these providers keep their own tokens; nothing to refresh by hand).
pub fn refresh(manifest: &ProviderManifest) -> (bool, Option<String>) {
    status(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_managed_adapters_are_handled() {
        let handled: Vec<String> = crate::manifest::builtin_manifests()
            .iter()
            .filter(|m| handles(m))
            .map(|m| m.id.clone())
            .collect();
        for id in ["antigravity", "authza", "ocagy", "autharena"] {
            assert!(handled.contains(&id.to_string()), "{id} should be managed");
        }
        assert!(!handled.contains(&"authgem".to_string()));
    }
}
