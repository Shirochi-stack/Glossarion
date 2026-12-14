//! Google service-account sign-in (RS256 JWT bearer grant), used by Vertex AI Model Garden and the
//! paid Google Translate API. It reads the same JSON key file Glossarion's `google_cloud_credentials`
//! setting points at (or `GOOGLE_APPLICATION_CREDENTIALS`).

use anyhow::{anyhow, Context, Result};
use base64::{engine::general_purpose::STANDARD, engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

pub const CLOUD_PLATFORM_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

#[derive(Debug, Clone, Deserialize)]
pub struct ServiceAccount {
    pub client_email: String,
    pub private_key: String,
    #[serde(default)]
    pub project_id: String,
    #[serde(default)]
    pub token_uri: String,
}

impl ServiceAccount {
    pub fn from_json(raw: &str) -> Result<Self> {
        let sa: ServiceAccount =
            serde_json::from_str(raw).context("The Google credentials file is not valid JSON")?;
        if sa.client_email.trim().is_empty() || sa.private_key.trim().is_empty() {
            return Err(anyhow!(
                "The Google credentials file has no client_email / private_key (is it a service account key?)"
            ));
        }
        Ok(sa)
    }

    pub fn token_uri(&self) -> &str {
        if self.token_uri.trim().is_empty() {
            "https://oauth2.googleapis.com/token"
        } else {
            self.token_uri.trim()
        }
    }
}

/// Where the credentials file is: the app setting, else `GOOGLE_APPLICATION_CREDENTIALS`,
/// else `GOOGLE_CLOUD_CREDENTIALS`.
pub fn credentials_path(setting: &str) -> Option<String> {
    let mut candidates = vec![setting.trim().to_string()];
    for var in ["GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_CREDENTIALS"] {
        candidates.push(std::env::var(var).unwrap_or_default());
    }
    candidates
        .into_iter()
        .map(|p| p.trim().to_string())
        .find(|p| !p.is_empty() && std::path::Path::new(p).is_file())
}

pub fn load_service_account(path: &str) -> Result<ServiceAccount> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Reading the Google credentials file {path}"))?;
    ServiceAccount::from_json(&raw)
}

fn pem_to_der(pem: &str) -> Result<Vec<u8>> {
    let body: String = pem
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("-----"))
        .collect();
    STANDARD
        .decode(body.as_bytes())
        .map_err(|e| anyhow!("The service account private key is not valid PEM: {e}"))
}

/// The signed `header.claims.signature` assertion for the token endpoint.
pub fn signed_assertion(sa: &ServiceAccount, scope: &str, now: i64) -> Result<String> {
    use ring::{
        rand::SystemRandom,
        signature::{RsaKeyPair, RSA_PKCS1_SHA256},
    };
    let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"RS256","typ":"JWT"}"#);
    let claims = json!({
        "iss": sa.client_email,
        "scope": scope,
        "aud": sa.token_uri(),
        "iat": now,
        "exp": now + 3600,
    });
    let claims = URL_SAFE_NO_PAD.encode(claims.to_string().as_bytes());
    let signing_input = format!("{header}.{claims}");

    let der = pem_to_der(&sa.private_key)?;
    let key = RsaKeyPair::from_pkcs8(&der)
        .map_err(|e| anyhow!("The service account private key was rejected: {e}"))?;
    let mut signature = vec![0u8; key.public().modulus_len()];
    key.sign(
        &RSA_PKCS1_SHA256,
        &SystemRandom::new(),
        signing_input.as_bytes(),
        &mut signature,
    )
    .map_err(|_| anyhow!("Signing the Google sign-in request failed"))?;
    Ok(format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(signature)))
}

struct CachedToken {
    token: String,
    expires_at: i64,
}

static TOKEN_CACHE: OnceLock<Mutex<HashMap<String, CachedToken>>> = OnceLock::new();

/// An access token for the service account in the file at `path` (cached until a minute before it ends).
pub async fn access_token(path: &str, scope: &str) -> Result<(String, ServiceAccount)> {
    let sa = load_service_account(path)?;
    let key = format!("{}|{}|{scope}", sa.client_email, sa.private_key.len());
    let now = chrono::Utc::now().timestamp();
    {
        let cache = TOKEN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let guard = cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(c) = guard.get(&key) {
            if c.expires_at > now + 60 {
                return Ok((c.token.clone(), sa));
            }
        }
    }
    let assertion = signed_assertion(&sa, scope, now)?;
    let client = crate::adapter::shared_auth_client();
    let resp = client
        .post(sa.token_uri())
        .form(&[
            ("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
            ("assertion", assertion.as_str()),
        ])
        .send()
        .await?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        let msg = body
            .get("error_description")
            .or_else(|| body.get("error"))
            .and_then(Value::as_str)
            .unwrap_or("sign-in rejected");
        return Err(anyhow!("Google sign-in failed (HTTP {status}): {msg}"));
    }
    let token = body
        .get("access_token")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Google sign-in returned no access token"))?
        .to_string();
    let expires_in = body.get("expires_in").and_then(Value::as_i64).unwrap_or(3600);
    let cache = TOKEN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    cache
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(
            key,
            CachedToken {
                token: token.clone(),
                expires_at: now + expires_in,
            },
        );
    Ok((token, sa))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_files_that_are_not_service_account_keys() {
        assert!(ServiceAccount::from_json("{}").is_err());
        assert!(ServiceAccount::from_json("not json").is_err());
        let ok = ServiceAccount::from_json(
            r#"{"client_email":"a@b.iam.gserviceaccount.com","private_key":"x","project_id":"p"}"#,
        )
        .unwrap();
        assert_eq!(ok.token_uri(), "https://oauth2.googleapis.com/token");
    }

    #[test]
    fn a_bad_private_key_is_an_error_not_a_panic() {
        let sa = ServiceAccount {
            client_email: "a@b".into(),
            private_key: "-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----".into(),
            project_id: "p".into(),
            token_uri: String::new(),
        };
        assert!(signed_assertion(&sa, CLOUD_PLATFORM_SCOPE, 0).is_err());
    }

    #[test]
    fn credentials_path_prefers_the_setting_when_the_file_exists() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("key.json");
        std::fs::write(&file, "{}").unwrap();
        let found = credentials_path(file.to_str().unwrap());
        assert_eq!(found.as_deref(), file.to_str());
    }
}
