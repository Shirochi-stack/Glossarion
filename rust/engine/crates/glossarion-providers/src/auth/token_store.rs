use anyhow::{Context, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::manifest::{AuthConfig, ProviderManifest};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenFile {
    #[serde(default)]
    pub access_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_in: Option<u64>,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

impl TokenFile {
    pub fn is_valid(&self, margin_seconds: u64) -> bool {
        if self.access_token.trim().is_empty() {
            return false;
        }
        match self.expires_at {
            Some(exp) => exp > chrono::Utc::now().timestamp() as f64 + margin_seconds as f64,
            None => true,
        }
    }

    pub fn account_label(&self) -> Option<String> {
        if let Some(acct) = self
            .extra
            .get("account")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(acct.to_string());
        }
        for token in [self.id_token.as_deref(), Some(self.access_token.as_str())]
            .into_iter()
            .flatten()
        {
            if let Some(payload) = decode_jwt_payload(token) {
                for key in ["email", "preferred_username", "name", "sub"] {
                    if let Some(value) = payload.get(key).and_then(|v| v.as_str()) {
                        if !value.trim().is_empty() {
                            return Some(value.to_string());
                        }
                    }
                }
            }
        }
        None
    }
}

pub fn decode_jwt_payload(token: &str) -> Option<Value> {
    let payload = token.split('.').nth(1)?;
    let bytes = URL_SAFE_NO_PAD.decode(payload).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Resolve token file path without creating parent directories (for read-only checks).
pub fn token_path_readonly(manifest: &ProviderManifest, auth: &AuthConfig) -> PathBuf {
    let file = if auth.token_file.trim().is_empty() {
        format!("{}_tokens.json", manifest.id)
    } else {
        auth.token_file.trim().to_string()
    };
    let path = PathBuf::from(&file);
    if path.is_absolute() {
        return path;
    }
    let root = manifest
        .auth_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from(".glossarion"));
    root.join(path)
}

pub fn token_path(manifest: &ProviderManifest, auth: &AuthConfig) -> Result<PathBuf> {
    let full = token_path_readonly(manifest, auth);
    if let Some(parent) = full.parent() {
        std::fs::create_dir_all(parent)?;
    }
    Ok(full)
}

pub fn read_tokens(path: &Path) -> Option<TokenFile> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

static TOKEN_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);
static TOKEN_WRITE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub fn write_tokens(path: &Path, tokens: &TokenFile) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let _guard = TOKEN_WRITE_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let raw = serde_json::to_string_pretty(tokens).context("Serializing tokens")?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("tokens.json");
    let tmp = path.with_file_name(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        TOKEN_WRITE_SEQ.fetch_add(1, Ordering::Relaxed)
    ));

    std::fs::write(&tmp, raw).with_context(|| format!("Writing {}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(windows)]
    {
        if path.exists() {
            let _ = std::fs::remove_file(path);
        }
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("Replacing {}", path.display()));
    }
    Ok(())
}

pub fn remove_tokens(path: &Path) -> Result<bool> {
    if path.is_file() {
        std::fs::remove_file(path)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

pub fn load_valid_tokens(
    manifest: &ProviderManifest,
    auth: &AuthConfig,
) -> Result<Option<TokenFile>> {
    let path = token_path_readonly(manifest, auth);
    let Some(tokens) = read_tokens(&path) else {
        return Ok(None);
    };
    if tokens.is_valid(auth.refresh_margin_seconds) {
        Ok(Some(tokens))
    } else {
        Ok(None)
    }
}

pub fn load_any_tokens(
    manifest: &ProviderManifest,
    auth: &AuthConfig,
) -> Result<Option<TokenFile>> {
    let path = token_path_readonly(manifest, auth);
    Ok(read_tokens(&path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_expiry_and_decodes_jwt_account_label() {
        let payload = URL_SAFE_NO_PAD.encode(r#"{"email":"alice@example.com","sub":"123"}"#);
        let fake_jwt = format!("hdr.{payload}.sig");
        let now = chrono::Utc::now().timestamp() as f64;

        let valid = TokenFile {
            access_token: fake_jwt.clone(),
            expires_at: Some(now + 600.0),
            ..Default::default()
        };
        assert!(valid.is_valid(60));
        assert!(!valid.is_valid(700));
        assert_eq!(valid.account_label().as_deref(), Some("alice@example.com"));

        let empty = TokenFile::default();
        assert!(!empty.is_valid(0));
    }

    #[test]
    fn roundtrips_token_file_without_creating_dir_on_readonly() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("nested").join("tok.json");
        assert!(read_tokens(&path).is_none());

        let tok = TokenFile {
            access_token: "secret-abc".into(),
            refresh_token: Some("ref-xyz".into()),
            expires_at: Some(chrono::Utc::now().timestamp() as f64 + 3600.0),
            ..Default::default()
        };
        write_tokens(&path, &tok).unwrap();
        let loaded = read_tokens(&path).expect("loaded");
        assert_eq!(loaded.access_token, "secret-abc");
        assert_eq!(loaded.refresh_token.as_deref(), Some("ref-xyz"));
        assert!(remove_tokens(&path).unwrap());
        assert!(read_tokens(&path).is_none());
    }
}

#[cfg(test)]
mod atomic_write_tests {
    use super::*;

    #[test]
    fn replaces_tokens_without_leaving_temp_files() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tokens.json");
        let first = TokenFile {
            access_token: "first".into(),
            ..Default::default()
        };
        let second = TokenFile {
            access_token: "second".into(),
            ..Default::default()
        };
        write_tokens(&path, &first).unwrap();
        write_tokens(&path, &second).unwrap();

        assert_eq!(read_tokens(&path).unwrap().access_token, "second");
        let leftovers: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty());
    }
}
