//! `authza/` and `za/`: Z.AI (GLM) through the ZCode login, via a local proxy.
//!
//! Ported from `glm_proxy.py`. Glossarion downloads TriDefender/zcode-api, patches it so each
//! account keeps its own credential file, installs its packages with Bun, opens Z.AI's browser
//! login and runs the OpenAI-compatible server on localhost (one process and port per numbered
//! `authzaN/` account). The `AuthZA General API` setting (`authza_use_general_api`) switches
//! between the ZCode login plan (JWT, subscription quota) and a provisioned project API key sent
//! to Z.AI's general API; each mode keeps its own credential file.

use crate::adapter::{
    build_adapter, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider,
    StreamCallback,
};
use crate::auth::sign_in::{sign_in_once, SignInError, SignInText};
use crate::managed_runtime::{
    download_zip, ensure_bun, extract_zip, find_archive_root, install_runtime_dir, log_to,
    openai_proxy_manifest, plain_proxy_request, proxy_model_ids, provider_dir, quiet_log,
    run_command, safe_segment, spawn_managed, split_slot, stop_managed, wait_until_healthy, LogFn,
};
use crate::manifest::ProviderManifest;
use crate::provider_settings;
use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use rand::RngCore;
use regex::{NoExpand, Regex};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const PROXY_REPO: &str = "TriDefender/zcode-api";
const PROXY_DEFAULT_REVISION: &str = "9cec45e7268190050b4af6074ea4d852f8241b8a";
const RUNTIME_PATCH_VERSION: &str = "2026-10-16-zcode-dual-access-v8";
/// Must track zcode-api's `DEFAULT_APP_VERSION`; the control plane validates `app_version`.
const ZCODE_APP_VERSION: &str = "3.14.0";
const DEFAULT_PROXY_HOST: &str = "127.0.0.1";
const DEFAULT_PROXY_PORT: u16 = 18870;
const LOGIN_PLAN_MODELS_ENDPOINT: &str = "https://zcode.z.ai/api/v1/zcode-plan/billing/balance";
const LOGIN_PLAN_CLIENT_CONFIGS_ENDPOINT: &str = "https://zcode.z.ai/api/v1/client/configs";
const GENERAL_API_BASE: &str = "https://api.z.ai/api/paas/v4";
const GENERAL_API_MODELS_ENDPOINT: &str = "https://api.z.ai/api/paas/v4/models";
const GENERAL_API_CATALOG_MIN_TIMEOUT_SECS: u64 = 45;
const LOGIN_TIMEOUT: Duration = Duration::from_secs(360);
const PROXY_STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
const DEPENDENCY_INSTALL_TIMEOUT: Duration = Duration::from_secs(600);

pub const DEFAULT_MODELS: &[&str] = &[
    "glm-4.5-air",
    "glm-4.6",
    "glm-4.6v",
    "glm-4.7",
    "glm-5",
    "glm-5-turbo",
    "glm-5v-turbo",
    "glm-5.1",
    "glm-5.2",
    "glm-5.3",
];

/// Login-plan model catalog (client config plus paid-package capabilities), run by Bun inside the
/// proxy runtime so the login JWT never leaves the credential store.
const LOGIN_PLAN_CATALOG_SCRIPT: &str = r##"
import os from "node:os";
import { loadCredential } from "./src/auth/store.ts";

const appVersion = process.env.ZCODE_APP_VERSION || "3.14.0";
const timeoutMs = Math.max(1000, Number(process.env.ZCODE_MODEL_CATALOG_TIMEOUT_MS || "10000"));
const platform = `${process.env.ZCODE_IDENTITY_PLATFORM || process.platform}-${process.env.ZCODE_IDENTITY_ARCH || os.arch()}`;
const models = [];
const seen = new Set();
const addModels = (candidates) => {
  for (const raw of candidates) {
    const model = String(raw || "").trim().toLowerCase();
    if (model && !seen.has(model)) {
      seen.add(model);
      models.push(model);
    }
  }
};
const fetchEnvelope = async (url, headers) => {
  const response = await fetch(url, { headers, signal: AbortSignal.timeout(timeoutMs) });
  const text = await response.text();
  let payload = {};
  try { payload = JSON.parse(text); } catch {}
  if (!response.ok || (payload.code !== undefined && ![0, 200].includes(payload.code))) {
    const detail = payload.msg || payload.message || text.slice(0, 300) || "unknown error";
    const code = payload.code !== undefined ? ` code=${payload.code}` : "";
    throw new Error(`Z.AI HTTP ${response.status}${code}: ${detail} (${url.toString()})`);
  }
  return payload;
};

const configsUrl = new URL(process.env.ZCODE_CLIENT_CONFIGS_ENDPOINT);
configsUrl.searchParams.set("app_version", appVersion);
let catalogError = null;
try {
  const configs = await fetchEnvelope(configsUrl, {
    "User-Agent": `ZCode/${appVersion}`,
    "Accept": "application/json",
  });
  addModels((configs?.data?.builtinModels || []).map((entry) => entry?.modelId));
} catch (error) {
  catalogError = error;
}

const credential = await loadCredential();
if (credential?.jwt) {
  const balanceUrl = new URL(process.env.ZCODE_LOGIN_PLAN_MODELS_ENDPOINT);
  balanceUrl.searchParams.set("app_version", appVersion);
  balanceUrl.searchParams.set("platform", platform);
  let headers = {
    "Authorization": `Bearer ${credential.jwt}`,
    "HTTP-Referer": "https://zcode.z.ai",
    "User-Agent": `ZCode/${appVersion}`,
    "X-Title": "Z Code@glossarion",
    "X-ZCode-App-Version": appVersion,
    "X-Platform": platform,
    "Accept": "application/json",
  };
  try {
    const [{ buildIdentityHeaders }, { loadConfig }] = await Promise.all([
      import("./src/proxy/identity.ts"),
      import("./src/config/loader.ts"),
    ]);
    const config = loadConfig(process.env.ZCODE_PROXY_CONFIG);
    const identityHeaders = buildIdentityHeaders(config.identity);
    delete identityHeaders["X-ZCode-Agent"];
    headers = { ...identityHeaders, "Authorization": `Bearer ${credential.jwt}`, "Accept": "application/json" };
  } catch (error) {
    console.error(`identity headers unavailable: ${String(error).slice(0, 200)}`);
  }
  try {
    const billing = await fetchEnvelope(balanceUrl, headers);
    for (const entry of [...(billing?.data?.balances || []), ...(billing?.data?.plans || [])]) {
      addModels(
        (Array.isArray(entry?.capabilities) ? entry.capabilities : [])
          .filter((item) => typeof item === "string" && item.toLowerCase().startsWith("model:"))
          .map((item) => item.slice(6)),
      );
    }
  } catch (error) {
    console.error(`billing models unavailable: ${String(error).slice(0, 300)}`);
  }
}
if (!models.length && catalogError) throw catalogError;
process.stdout.write("GLOSSARION_MODELS=" + JSON.stringify(models));
"##;

/// General-API model catalog: the provisioned key stays inside Bun.
const GENERAL_API_CATALOG_SCRIPT: &str = r##"
import { loadCredential } from "./src/auth/store.ts";
import { credentialString } from "./src/auth/types.ts";

const credential = await loadCredential();
if (!credential?.apiKey || credential.apiKey === "zcode-login") {
  throw new Error("Z.AI general API key is unavailable; sign in again in general API mode");
}
const endpoint = process.env.ZCODE_GENERAL_API_MODELS_ENDPOINT;
const timeoutMs = Number(process.env.ZCODE_MODEL_CATALOG_TIMEOUT_MS || "10000");
const response = await fetch(endpoint, {
  headers: {
    "Authorization": `Bearer ${credentialString(credential)}`,
    "Accept-Language": "en-US,en",
    "User-Agent": `Glossarion/${process.env.ZCODE_APP_VERSION || "3.14.0"}`,
  },
  signal: AbortSignal.timeout(Math.max(1000, timeoutMs)),
});
const text = await response.text();
let payload = {};
try { payload = JSON.parse(text); } catch {}
if (!response.ok || payload?.error) {
  const detail = payload?.error?.message || payload?.msg || payload?.message || text.slice(0, 300) || "unknown error";
  throw new Error(`Z.AI general model catalog HTTP ${response.status}: ${detail}`);
}
const entries = Array.isArray(payload?.data)
  ? payload.data
  : Array.isArray(payload?.data?.models)
    ? payload.data.models
    : Array.isArray(payload?.models)
      ? payload.models
      : [];
const models = [];
const seen = new Set();
for (const entry of entries) {
  const model = String(typeof entry === "string" ? entry : entry?.id || entry?.model || entry?.name || "").trim();
  const key = model.toLowerCase();
  if (model && !seen.has(key)) {
    seen.add(key);
    models.push(model);
  }
}
process.stdout.write("GLOSSARION_MODELS=" + JSON.stringify(models));
"##;

pub fn uses_general_api() -> bool {
    provider_settings::get_bool("authza_use_general_api")
}

/// The isolated proxy account behind an `authza` route slot (`authza/` is account 0).
pub fn account_for_slot(slot: Option<u32>) -> u32 {
    slot.unwrap_or(0).min(9999)
}

fn data_root(manifest: &ProviderManifest) -> PathBuf {
    if let Ok(value) = std::env::var("GLM_PROXY_DATA_DIR") {
        if !value.trim().is_empty() {
            return PathBuf::from(value.trim());
        }
    }
    provider_dir(&manifest.auth_dir, "authza-proxy")
}

fn account_dir(manifest: &ProviderManifest, account: u32) -> PathBuf {
    let name = if account == 0 {
        "default".to_string()
    } else {
        account.to_string()
    };
    data_root(manifest).join("accounts").join(name)
}

fn credentials_path(manifest: &ProviderManifest, account: u32, general: bool) -> PathBuf {
    let file = if general {
        "credentials-general-api.json"
    } else {
        "credentials.json"
    };
    account_dir(manifest, account).join(file)
}

fn account_env(base: &str, account: u32) -> String {
    if account == 0 {
        base.to_string()
    } else {
        format!("{base}_{account}")
    }
}

fn proxy_port(account: u32) -> u16 {
    let parse = |value: String| value.trim().parse::<i64>().ok();
    let port = if let Some(specific) = std::env::var(account_env("GLM_PROXY_PORT", account))
        .ok()
        .and_then(parse)
    {
        specific
    } else if let Some(base) = std::env::var("GLM_PROXY_PORT_BASE").ok().and_then(parse) {
        base + i64::from(account)
    } else {
        i64::from(DEFAULT_PROXY_PORT) + i64::from(account)
    };
    if (1..=65535).contains(&port) {
        port as u16
    } else {
        DEFAULT_PROXY_PORT
    }
}

fn external_proxy_url(account: u32) -> Option<String> {
    let mut value = std::env::var(account_env("GLM_PROXY_URL", account))
        .unwrap_or_default()
        .trim()
        .to_string();
    if value.is_empty() && account != 0 {
        value = std::env::var("GLM_PROXY_URL").unwrap_or_default().trim().to_string();
    }
    let value = value.trim_end_matches('/').to_string();
    (!value.is_empty()).then_some(value)
}

fn listen_host() -> String {
    std::env::var("GLM_PROXY_LISTEN_HOST")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_PROXY_HOST.to_string())
}

pub fn proxy_url(account: u32) -> String {
    external_proxy_url(account)
        .unwrap_or_else(|| format!("http://{DEFAULT_PROXY_HOST}:{}", proxy_port(account)))
}

// ---------------------------------------------------------------------------
// Secrets and config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Secrets {
    proxy_api_key: String,
    credential_secret: String,
    device_mid: String,
}

fn random_token(bytes: usize) -> String {
    let mut buf = vec![0u8; bytes];
    rand::rng().fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(buf)
}

fn random_uuid() -> String {
    let mut b = [0u8; 16];
    rand::rng().fill_bytes(&mut b);
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

fn read_or_create_secrets(manifest: &ProviderManifest, account: u32) -> Result<Secrets> {
    let dir = account_dir(manifest, account);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("secrets.json");
    let mut data: serde_json::Map<String, Value> = std::fs::read_to_string(&path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    let mut changed = false;
    for (key, make) in [
        ("proxy_api_key", format!("sk-glossarion-{}", random_token(24))),
        ("credential_secret", random_token(48)),
        ("device_mid", random_uuid()),
    ] {
        let missing = data
            .get(key)
            .and_then(|v| v.as_str())
            .map(|s| s.trim().is_empty())
            .unwrap_or(true);
        if missing {
            data.insert(key.to_string(), Value::String(make));
            changed = true;
        }
    }
    if changed || !path.exists() {
        std::fs::write(&path, serde_json::to_string_pretty(&Value::Object(data.clone()))?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
        }
    }
    let read = |key: &str| {
        data.get(key)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    };
    Ok(Secrets {
        proxy_api_key: read("proxy_api_key"),
        credential_secret: read("credential_secret"),
        device_mid: read("device_mid"),
    })
}

fn proxy_api_key(manifest: &ProviderManifest, account: u32) -> Result<String> {
    let mut value = std::env::var(account_env("GLM_PROXY_API_KEY", account))
        .unwrap_or_default()
        .trim()
        .to_string();
    if value.is_empty() && account != 0 {
        value = std::env::var("GLM_PROXY_API_KEY").unwrap_or_default().trim().to_string();
    }
    if !value.is_empty() {
        return Ok(value);
    }
    Ok(read_or_create_secrets(manifest, account)?.proxy_api_key)
}

/// The `config.yaml` the proxy reads. Strings are JSON-quoted, which YAML accepts.
pub fn render_config(
    port: u16,
    host: &str,
    proxy_api_key: &str,
    credentials_path: &str,
    device_mid: &str,
    general_api: bool,
) -> String {
    let q = |s: &str| serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    let models: String = DEFAULT_MODELS
        .iter()
        .map(|m| format!("    - \"{m}\""))
        .collect::<Vec<_>>()
        .join("\n");
    let plan = if general_api { "coding-plan" } else { "start-plan" };
    let enabled_flag = if general_api { "false" } else { "true" };
    let openai_base = if general_api {
        GENERAL_API_BASE
    } else {
        "https://api.z.ai/api/coding/paas/v4"
    };
    format!(
        "server:\n  host: {host}\n  port: {port}\nauth:\n  mode: \"oauth\"\n  proxyApiKey: {key}\n  oauthCredentialsPath: {creds}\nprovider: \"zai\"\nplan: \"{plan}\"\nproviders:\n  zai:\n    anthropicBase: \"https://api.z.ai/api/anthropic\"\n    openaiBase: {openai}\nmodels:\n{models}\nresponses:\n  enabled: true\nidentity:\n  appVersion: {app}\n  deviceMid: {mid}\n  sourceTitle: \"glossarion\"\nendpointRouting:\n  enabled: {enabled_flag}\nclientSigning:\n  enabled: {enabled_flag}\nmcp:\n  enabled: false\n",
        host = q(host),
        key = q(proxy_api_key),
        creds = q(credentials_path),
        openai = q(openai_base),
        app = q(ZCODE_APP_VERSION),
        mid = q(device_mid),
    )
}

fn ensure_account_config(manifest: &ProviderManifest, account: u32) -> Result<PathBuf> {
    let secrets = read_or_create_secrets(manifest, account)?;
    let general = uses_general_api();
    let creds = credentials_path(manifest, account, general);
    let config = render_config(
        proxy_port(account),
        &listen_host(),
        &secrets.proxy_api_key,
        &creds.to_string_lossy(),
        &secrets.device_mid,
        general,
    );
    let path = account_dir(manifest, account).join("config.yaml");
    if std::fs::read_to_string(&path).ok().as_deref() != Some(config.as_str()) {
        std::fs::write(&path, config)?;
    }
    Ok(path)
}

fn runtime_env(manifest: &ProviderManifest, account: u32) -> Result<Vec<(String, String)>> {
    let secrets = read_or_create_secrets(manifest, account)?;
    let general = uses_general_api();
    Ok(vec![
        (
            "ZCODE_PROXY_CONFIG".to_string(),
            account_dir(manifest, account)
                .join("config.yaml")
                .to_string_lossy()
                .to_string(),
        ),
        (
            "ZCODE_PROXY_CREDENTIALS_PATH".to_string(),
            credentials_path(manifest, account, general)
                .to_string_lossy()
                .to_string(),
        ),
        ("ZCODE_PROXY_CREDENTIAL_SECRET".to_string(), secrets.credential_secret),
        (
            "GLOSSARION_ZCODE_LOGIN_PLAN_ONLY".to_string(),
            if general { "0" } else { "1" }.to_string(),
        ),
    ])
}

pub fn has_credentials(manifest: &ProviderManifest, account: u32) -> bool {
    if external_proxy_url(account).is_some() {
        return true;
    }
    let path = credentials_path(manifest, account, uses_general_api());
    std::fs::metadata(path).map(|m| m.is_file() && m.len() > 10).unwrap_or(false)
}

/// Accounts with a saved credential (`accounts/default` is account 0).
pub fn saved_account_ids(manifest: &ProviderManifest) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(data_root(manifest).join("accounts")) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let id = if name == "default" {
                Some(0)
            } else {
                name.parse::<u32>().ok().filter(|n| (1..=9999).contains(n))
            };
            if let Some(id) = id {
                if has_credentials(manifest, id) {
                    ids.push(id);
                }
            }
        }
    }
    ids.sort_unstable();
    ids
}

/// `(signed in, label)` for the Settings screen (account 0 plus any numbered accounts).
pub fn status(manifest: &ProviderManifest) -> (bool, Option<String>) {
    let ids = saved_account_ids(manifest);
    if ids.is_empty() {
        return (false, None);
    }
    let mode = if uses_general_api() { "general API" } else { "login plan" };
    let label = if ids.len() == 1 {
        let who = if ids[0] == 0 {
            "default account".to_string()
        } else {
            format!("account #{}", ids[0])
        };
        format!("Z.AI {mode} ({who})")
    } else {
        format!("Z.AI {mode} ({} accounts)", ids.len())
    };
    (true, Some(label))
}

// ---------------------------------------------------------------------------
// Runtime patches (zcode-api source)
// ---------------------------------------------------------------------------

fn patch_credentials_store(runtime_dir: &Path) -> Result<()> {
    let store_path = runtime_dir.join("src").join("auth").join("store.ts");
    let source = std::fs::read_to_string(&store_path)
        .with_context(|| "The downloaded zcode-api has no credential store")?;
    if source.contains("ZCODE_PROXY_CREDENTIALS_PATH") {
        return Ok(());
    }
    // zcode-api 4.x resolves the store path through helper functions; older versions use a constant.
    let first = Regex::new(
        r#"(function\s+storeFile\s*\(\s*\)\s*:\s*string\s*\{\s*return\s+)join\(storeDir\(\),\s*["']credentials\.json["']\)"#,
    )?;
    if first.is_match(&source) {
        let patched = first.replacen(
            &source,
            1,
            r#"${1}process.env.ZCODE_PROXY_CREDENTIALS_PATH ?? join(storeDir(), "credentials.json")"#,
        );
        std::fs::write(&store_path, patched.as_bytes())?;
        return Ok(());
    }
    let constants: [(&str, &str); 3] = [
        (
            r#"const STORE_FILE\s*=\s*join\(homedir\(\),\s*["']\.zcode-proxy["'],\s*["']credentials\.json["']\)\s*;"#,
            r#"const STORE_FILE = process.env.ZCODE_PROXY_CREDENTIALS_PATH ?? join(homedir(), ".zcode-proxy", "credentials.json");"#,
        ),
        (
            r#"const STORE_FILE\s*=\s*join\(STORE_DIR,\s*["']credentials\.json["']\)\s*;"#,
            r#"const STORE_FILE = process.env.ZCODE_PROXY_CREDENTIALS_PATH ?? join(STORE_DIR, "credentials.json");"#,
        ),
        (
            r#"const CREDENTIALS_FILE\s*=\s*join\(homedir\(\),\s*["']\.zcode-proxy["'],\s*["']credentials\.json["']\)\s*;"#,
            r#"const CREDENTIALS_FILE = process.env.ZCODE_PROXY_CREDENTIALS_PATH ?? join(homedir(), ".zcode-proxy", "credentials.json");"#,
        ),
    ];
    for (pattern, replacement) in constants {
        let re = Regex::new(pattern)?;
        if re.is_match(&source) {
            let patched = re.replacen(&source, 1, NoExpand(replacement));
            std::fs::write(&store_path, patched.as_bytes())?;
            return Ok(());
        }
    }
    let fallback = Regex::new(
        r#"join\(homedir\(\),\s*["']\.zcode-proxy["'],\s*["']credentials\.json["']\)"#,
    )?;
    if fallback.is_match(&source) {
        let patched = fallback.replacen(
            &source,
            1,
            NoExpand(
                r#"process.env.ZCODE_PROXY_CREDENTIALS_PATH ?? join(homedir(), ".zcode-proxy", "credentials.json")"#,
            ),
        );
        std::fs::write(&store_path, patched.as_bytes())?;
        return Ok(());
    }
    bail!("Could not patch zcode-api for isolated account credentials")
}

const LOGIN_PLAN_MARKER: &str = "GLOSSARION_ZCODE_LOGIN_PLAN_JWT_ONLY";

/// Support JWT-only login while keeping opt-in API-key provisioning.
fn patch_login_plan_only_auth(runtime_dir: &Path) -> Result<()> {
    let index_path = runtime_dir.join("src").join("index.ts");
    let source = std::fs::read_to_string(&index_path)
        .with_context(|| "The downloaded zcode-api has no CLI entrypoint")?;
    if source.contains(LOGIN_PLAN_MARKER) {
        return Ok(());
    }
    let login = Regex::new(
        r#"(?P<oauth>[ \t]*const \{ accessToken, userId, jwt \} = await runOAuth\([^)]*\);\n)[ \t]*console\.log\("\\nResolving API key\.\.\."\);\n[ \t]*const resolver = new KeyResolver\(\);\n[ \t]*cred = await resolver\.resolveCodingPlanCredential\(accessToken, provider, userId\);\n[ \t]*if \(jwt\) cred\.jwt = jwt;"#,
    )?;
    let new_login = format!(
        "    // {LOGIN_PLAN_MARKER}\n    if (process.env.GLOSSARION_ZCODE_LOGIN_PLAN_ONLY === \"1\" && provider === \"zai\") {{\n      if (!jwt) throw new Error(\"ZCode login did not return a login-plan JWT\");\n      cred = {{ apiKey: \"zcode-login\", provider: \"zai\", userId, jwt }};\n      console.log(\"\\nUsing ZCode login-plan credential (no API key provisioned).\");\n    }} else {{\n      console.log(\"\\nResolving API key...\");\n      const resolver = new KeyResolver();\n      cred = await resolver.resolveCodingPlanCredential(accessToken, provider, userId);\n      if (jwt) cred.jwt = jwt;\n    }}"
    );
    let Some(caps) = login.captures(&source) else {
        bail!("Could not patch zcode-api's API-key-provisioning login path");
    };
    let whole = caps.get(0).map(|m| (m.start(), m.end())).unwrap_or((0, 0));
    let oauth_line = caps.name("oauth").map(|m| m.as_str()).unwrap_or("");
    let mut patched = String::with_capacity(source.len() + new_login.len());
    patched.push_str(&source[..whole.0]);
    patched.push_str(oauth_line);
    patched.push_str(&new_login);
    patched.push_str(&source[whole.1..]);

    let api_key_log = "  console.log(`  API Key: ${cred.apiKey.substring(0, 12)}...`);";
    let credential_log = "  if (cred.apiKey === \"zcode-login\" && cred.jwt) console.log(\"  Login credential: ZCode JWT\");\n  else console.log(\"  API Key: stored securely\");";
    if patched.matches(api_key_log).count() < 2 {
        bail!("Could not patch zcode-api's API-key login/status output");
    }
    let patched = patched.replace(api_key_log, credential_log);
    std::fs::write(&index_path, patched)?;
    Ok(())
}

/// Point the login plan at the Anthropic-style endpoint current ZCode uses and let general-API
/// mode keep an OpenAI-compatible local surface.
fn patch_login_plan_endpoint(runtime_dir: &Path) -> Result<()> {
    let upstream_path = runtime_dir.join("src").join("proxy").join("upstream.ts");
    let handler_path = runtime_dir.join("src").join("proxy").join("handler.ts");
    let mut upstream = std::fs::read_to_string(&upstream_path)
        .with_context(|| "The downloaded zcode-api has no proxy routing sources")?;
    let mut handler = std::fs::read_to_string(&handler_path)
        .with_context(|| "The downloaded zcode-api has no proxy routing sources")?;

    let upstream_marker = "GLOSSARION_ZCODE_LOGIN_PLAN_ANTHROPIC";
    let already_anthropic = Regex::new(
        r"return\s+`\$\{STARTPLAN_[A-Z_]+\}(/anthropic)?/v1/messages`\s*;",
    )?
    .is_match(&upstream);
    if !upstream.contains(upstream_marker) && !already_anthropic {
        let base = Regex::new(r#"const\s+STARTPLAN_OPENAI_BASE\s*=\s*["'][^"']+["']\s*;"#)?;
        let route = Regex::new(r"return\s+`\$\{STARTPLAN_OPENAI_BASE\}/chat/completions`\s*;")?;
        if !base.is_match(&upstream) || !route.is_match(&upstream) {
            bail!("Could not patch zcode-api's obsolete login-plan endpoint");
        }
        let with_base = base
            .replacen(
                &upstream,
                1,
                NoExpand(
                    "// GLOSSARION_ZCODE_LOGIN_PLAN_ANTHROPIC\nconst STARTPLAN_ANTHROPIC_BASE = \"https://zcode.z.ai/api/v1/zcode-plan/anthropic\";",
                ),
            )
            .to_string();
        upstream = route
            .replacen(
                &with_base,
                1,
                NoExpand("return `${STARTPLAN_ANTHROPIC_BASE}/v1/messages`;"),
            )
            .to_string();
    }

    let handler_marker = "GLOSSARION_ZCODE_DUAL_ACCESS_ROUTING";
    if !handler.contains(handler_marker) {
        let routing = Regex::new(
            r#"const\s+startPlan\s*=\s*config\.plan\s*===\s*["']start-plan["']\s*;\s*const\s+translateAnthropicToOpenAI\s*=\s*[^;]+;\s*const\s+translateOpenAIToAnthropic\s*=\s*[^;]+;\s*const\s+upstreamFormat:\s*Format\s*=\s*[^;]+;"#,
        )?;
        if !routing.is_match(&handler) {
            bail!("Could not patch zcode-api's login-plan wire format");
        }
        let replacement = "// GLOSSARION_ZCODE_DUAL_ACCESS_ROUTING\n  const startPlan = config.plan === \"start-plan\";\n  const generalApi = !startPlan && config.providers[config.provider].openaiBase.includes(\"/api/paas/v4\");\n  const translateAnthropicToOpenAI = generalApi && format === \"anthropic\";\n  const translateOpenAIToAnthropic = !generalApi && format === \"openai\";\n  const upstreamFormat: Format = generalApi ? \"openai\" : \"anthropic\";";
        handler = routing.replacen(&handler, 1, NoExpand(replacement)).to_string();
    }
    std::fs::write(&upstream_path, upstream)?;
    std::fs::write(&handler_path, handler)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Runtime install
// ---------------------------------------------------------------------------

fn runtime_root(manifest: &ProviderManifest) -> PathBuf {
    data_root(manifest).join("runtime")
}

fn runtime_valid(dir: &Path) -> bool {
    if !dir.join("src").join("index.ts").is_file() {
        return false;
    }
    std::fs::read_to_string(dir.join(".glossarion-runtime.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| {
            v.get("patch_version")
                .and_then(|p| p.as_str())
                .map(|p| p == RUNTIME_PATCH_VERSION)
        })
        .unwrap_or(false)
}

fn latest_existing_runtime(root: &Path) -> Option<PathBuf> {
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in std::fs::read_dir(root).ok()?.flatten() {
        let path = entry.path();
        if !runtime_valid(&path) {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        if best.as_ref().map(|(t, _)| modified > *t).unwrap_or(true) {
            best = Some((modified, path));
        }
    }
    best.map(|(_, p)| p)
}

async fn download_runtime(revision: &str, runtime_dir: &Path, log: &LogFn) -> Result<()> {
    log("GLM proxy: downloading zcode-api...");
    let url = format!("https://codeload.github.com/{PROXY_REPO}/zip/{revision}");
    let bytes = download_zip(&url, Duration::from_secs(90)).await?;
    let parent = runtime_dir
        .parent()
        .ok_or_else(|| anyhow!("Runtime folder has no parent"))?
        .to_path_buf();
    std::fs::create_dir_all(&parent)?;
    let staging = parent.join(format!(".download-{}", std::process::id()));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    extract_zip(&bytes, &staging)?;
    let result = (|| -> Result<()> {
        let root = find_archive_root(&staging, "src/index.ts")
            .ok_or_else(|| anyhow!("The downloaded zcode-api archive did not contain src/index.ts"))?;
        patch_credentials_store(&root)?;
        patch_login_plan_only_auth(&root)?;
        patch_login_plan_endpoint(&root)?;
        std::fs::write(
            root.join(".glossarion-runtime.json"),
            serde_json::to_string_pretty(&json!({
                "revision": revision,
                "patch_version": RUNTIME_PATCH_VERSION,
                "source": url,
            }))?,
        )?;
        install_runtime_dir(&root, runtime_dir)
    })();
    let _ = std::fs::remove_dir_all(&staging);
    result
}

async fn ensure_runtime(manifest: &ProviderManifest, log: &LogFn) -> Result<PathBuf> {
    let root = runtime_root(manifest);
    let revision = std::env::var("GLM_PROXY_REVISION")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| v.len() == 40 && v.bytes().all(|b| b.is_ascii_hexdigit()))
        .unwrap_or_else(|| PROXY_DEFAULT_REVISION.to_string());
    let dir = root.join(safe_segment(&format!("main-{}", &revision[..12])));
    if runtime_valid(&dir) {
        return Ok(dir);
    }
    match download_runtime(&revision, &dir, log).await {
        Ok(()) => Ok(dir),
        Err(err) => match latest_existing_runtime(&root) {
            Some(cached) => {
                log(&format!("GLM proxy: update failed, using the cached runtime ({err})"));
                Ok(cached)
            }
            None => Err(err),
        },
    }
}

async fn ensure_dependencies(runtime: &Path, bun: &[String], log: &LogFn) -> Result<()> {
    let marker = runtime.join(".glossarion-dependencies.json");
    if runtime.join("node_modules").is_dir() && marker.is_file() {
        return Ok(());
    }
    log("GLM proxy: installing proxy packages...");
    let program = PathBuf::from(&bun[0]);
    let mut args: Vec<String> = bun[1..].to_vec();
    args.push("install".to_string());
    if runtime.join("bun.lock").is_file() || runtime.join("bun.lockb").is_file() {
        args.push("--frozen-lockfile".to_string());
    }
    let result = run_command(&program, &args, Some(runtime), &[], DEPENDENCY_INSTALL_TIMEOUT).await?;
    if result.code != 0 {
        bail!("GLM proxy package installation failed. {}", result.output);
    }
    std::fs::write(&marker, "{\"installed\": true}\n")?;
    Ok(())
}

async fn runtime_and_bun(manifest: &ProviderManifest, log: &LogFn) -> Result<(PathBuf, Vec<String>)> {
    let runtime = ensure_runtime(manifest, log).await?;
    let bun = ensure_bun("GLM_PROXY_BUN_CMD", log).await?;
    ensure_dependencies(&runtime, &bun, log).await?;
    Ok((runtime, bun))
}

// ---------------------------------------------------------------------------
// Login, proxy, catalog
// ---------------------------------------------------------------------------

fn child_key(account: u32) -> String {
    format!("authza-{account}")
}

/// Run the upstream Z.AI browser login for `account` (blocks until the browser flow ends).
pub async fn login(manifest: &ProviderManifest, account: u32, log: &LogFn) -> Result<()> {
    if external_proxy_url(account).is_some() {
        bail!("A remote GLM_PROXY_URL cannot perform local browser login");
    }
    let (runtime, bun) = runtime_and_bun(manifest, log).await?;
    ensure_account_config(manifest, account)?;
    let label = if account == 0 {
        "default account".to_string()
    } else {
        format!("account #{account}")
    };
    log(&format!("GLM proxy: opening Z.AI login for {label}..."));
    log("Wrong Z.AI account? Press Switch account on the Z.AI page. If Google signs you back in as the same account, first sign in to the other Google account in this browser, then try again.");
    let program = PathBuf::from(&bun[0]);
    let mut args: Vec<String> = bun[1..].to_vec();
    args.extend([
        "run".to_string(),
        runtime.join("src").join("index.ts").to_string_lossy().to_string(),
        "auth".to_string(),
        "login".to_string(),
        "zai".to_string(),
    ]);
    let result = run_command(
        &program,
        &args,
        Some(account_dir(manifest, account).as_path()),
        &runtime_env(manifest, account)?,
        LOGIN_TIMEOUT,
    )
    .await?;
    if result.code != 0 || !has_credentials(manifest, account) {
        let suffix = if result.timed_out { " (login timed out)" } else { "" };
        bail!("Z.AI login did not complete{suffix}. {}", result.output);
    }
    log(&format!("GLM proxy: Z.AI login saved for {label}."));
    Ok(())
}

/// Stop the account's proxy and delete its saved credential for the selected access mode.
pub fn logout(manifest: &ProviderManifest, account: u32) -> Result<bool> {
    if external_proxy_url(account).is_some() {
        bail!("A remote GLM_PROXY_URL keeps its own login; log out on that PC");
    }
    stop_managed(&child_key(account));
    let path = credentials_path(manifest, account, uses_general_api());
    if path.is_file() {
        std::fs::remove_file(&path)?;
        return Ok(true);
    }
    Ok(false)
}

fn api_headers(key: &str) -> Vec<(String, String)> {
    vec![
        ("Authorization".to_string(), format!("Bearer {key}")),
        ("x-api-key".to_string(), key.to_string()),
    ]
}

static LAST_GENERAL_MODE: AtomicBool = AtomicBool::new(false);

fn login_required() -> anyhow::Error {
    SignInError::Needed("Z.AI login required. Sign in under Settings, Providers, AuthZA (Z.AI login).".into()).into()
}

/// The Z.AI login a run's requests need: one browser login for all of them.
async fn sign_in(
    manifest: &ProviderManifest,
    account: u32,
    interactive: bool,
    on_delta: &Option<StreamCallback>,
) -> Result<()> {
    if external_proxy_url(account).is_some() || has_credentials(manifest, account) {
        return Ok(());
    }
    if !interactive {
        return Err(login_required());
    }
    let text = SignInText { label: "AuthZA", account, reason: "no Z.AI account is signed in", wait: LOGIN_TIMEOUT };
    let log = log_to(on_delta);
    let signed_in = || has_credentials(manifest, account);
    sign_in_once(&child_key(account), text, on_delta, signed_in, login(manifest, account, &log)).await
}

/// Make sure the account's proxy is healthy, logging in first when it has no credential.
pub async fn ensure_proxy_running(
    manifest: &ProviderManifest,
    account: u32,
    auto_login: bool,
    log: &LogFn,
) -> Result<()> {
    let general = uses_general_api();
    if LAST_GENERAL_MODE.swap(general, Ordering::SeqCst) != general {
        // The access mode changed: a proxy started in the other mode would use the wrong credential.
        stop_managed(&child_key(account));
    }
    let key = proxy_api_key(manifest, account)?;
    let health_url = format!("{}/health", proxy_url(account));
    let headers = api_headers(&key);
    if wait_until_healthy(&health_url, &headers, Duration::from_secs(1), None)
        .await
        .is_ok()
    {
        return Ok(());
    }
    if external_proxy_url(account).is_some() {
        bail!("The configured GLM proxy at {} is not answering", proxy_url(account));
    }
    if !has_credentials(manifest, account) {
        if !auto_login {
            return Err(login_required());
        }
        login(manifest, account, log).await?;
    }
    let (runtime, bun) = runtime_and_bun(manifest, log).await?;
    let config = ensure_account_config(manifest, account)?;
    let program = PathBuf::from(&bun[0]);
    let mut args: Vec<String> = bun[1..].to_vec();
    args.extend([
        "run".to_string(),
        runtime.join("src").join("index.ts").to_string_lossy().to_string(),
        "serve".to_string(),
        config.to_string_lossy().to_string(),
    ]);
    let key_name = child_key(account);
    let pid = spawn_managed(
        &key_name,
        &program,
        &args,
        &account_dir(manifest, account),
        &runtime_env(manifest, account)?,
    )?;
    log(&format!(
        "GLM proxy: started account {account} on {} (PID {pid}).",
        proxy_url(account)
    ));
    wait_until_healthy(&health_url, &headers, PROXY_STARTUP_TIMEOUT, Some(key_name.as_str())).await
}

fn thinking_fields(effort: Option<&str>) -> serde_json::Map<String, Value> {
    let mut fields = serde_json::Map::new();
    let level = effort
        .map(|e| e.trim().to_ascii_lowercase())
        .filter(|e| !e.is_empty() && e != "none" && e != "off");
    match level {
        Some(level) => {
            let level = if ["minimal", "low", "medium", "high", "xhigh", "max"]
                .contains(&level.as_str())
            {
                level
            } else {
                "medium".to_string()
            };
            fields.insert("thinking".into(), json!({ "type": "enabled" }));
            fields.insert("reasoning_effort".into(), json!(level));
        }
        None => {
            fields.insert("thinking".into(), json!({ "type": "disabled" }));
            fields.insert("reasoning_effort".into(), json!("none"));
        }
    }
    fields
}

fn parse_models_marker(output: &str) -> Result<Vec<String>> {
    let line = output
        .lines()
        .rev()
        .find(|l| l.starts_with("GLOSSARION_MODELS="))
        .ok_or_else(|| anyhow!("Z.AI model catalog returned no result"))?;
    let payload: Value = serde_json::from_str(line.trim_start_matches("GLOSSARION_MODELS="))
        .map_err(|_| anyhow!("Z.AI model catalog returned invalid JSON"))?;
    let mut models: Vec<String> = Vec::new();
    for item in payload.as_array().cloned().unwrap_or_default() {
        let value = item.as_str().unwrap_or("").trim().to_string();
        if !value.is_empty() && !models.iter().any(|m| m.eq_ignore_ascii_case(&value)) {
            models.push(value);
        }
    }
    Ok(models)
}

async fn fetch_catalog(manifest: &ProviderManifest, account: u32, log: &LogFn) -> Result<Vec<String>> {
    let general = uses_general_api();
    if let Some(external) = external_proxy_url(account) {
        let key = proxy_api_key(manifest, account)?;
        let ids = proxy_model_ids(&format!("{external}/v1"), &api_headers(&key)).await?;
        if ids.is_empty() {
            bail!("The GLM proxy returned no model IDs");
        }
        return Ok(ids);
    }
    ensure_proxy_running(manifest, account, general, log).await?;
    if !has_credentials(manifest, account) {
        bail!("GLM proxy has no saved Z.AI login for this account");
    }
    let (runtime, bun) = runtime_and_bun(manifest, log).await?;
    let timeout_secs = if general {
        GENERAL_API_CATALOG_MIN_TIMEOUT_SECS
    } else {
        10
    };
    let mut envs = runtime_env(manifest, account)?;
    envs.push(("ZCODE_APP_VERSION".to_string(), ZCODE_APP_VERSION.to_string()));
    envs.push((
        "ZCODE_MODEL_CATALOG_TIMEOUT_MS".to_string(),
        (timeout_secs * 1000).to_string(),
    ));
    let script = if general {
        envs.push((
            "ZCODE_GENERAL_API_MODELS_ENDPOINT".to_string(),
            GENERAL_API_MODELS_ENDPOINT.to_string(),
        ));
        GENERAL_API_CATALOG_SCRIPT
    } else {
        envs.push((
            "ZCODE_LOGIN_PLAN_MODELS_ENDPOINT".to_string(),
            LOGIN_PLAN_MODELS_ENDPOINT.to_string(),
        ));
        envs.push((
            "ZCODE_CLIENT_CONFIGS_ENDPOINT".to_string(),
            LOGIN_PLAN_CLIENT_CONFIGS_ENDPOINT.to_string(),
        ));
        LOGIN_PLAN_CATALOG_SCRIPT
    };
    let program = PathBuf::from(&bun[0]);
    let mut args: Vec<String> = bun[1..].to_vec();
    args.push("-e".to_string());
    args.push(script.to_string());
    let result = run_command(
        &program,
        &args,
        Some(runtime.as_path()),
        &envs,
        Duration::from_secs(timeout_secs + 2),
    )
    .await?;
    if result.code != 0 {
        let mode = if general { "general API" } else { "login plan" };
        let fallback = if result.timed_out {
            format!("Z.AI {mode} model catalog request failed after {timeout_secs}s")
        } else {
            format!("Z.AI {mode} model catalog request failed")
        };
        let detail = if result.output.trim().is_empty() {
            fallback
        } else {
            format!("{fallback}: {}", result.output)
        };
        bail!("{detail}");
    }
    let models = parse_models_marker(&result.output)?;
    if models.is_empty() {
        let mode = if general { "general API" } else { "login plan" };
        bail!("Z.AI {mode} returned no model IDs");
    }
    Ok(models)
}

pub struct AuthZaAdapter {
    pub manifest: ProviderManifest,
}

#[async_trait]
impl ModelProvider for AuthZaAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn sign_in(&self, req: &CompletionRequest, interactive: bool, on_delta: Option<StreamCallback>) -> Result<()> {
        let (slot, _) = split_slot(&req.model);
        sign_in(&self.manifest, account_for_slot(slot), interactive, &on_delta).await
    }

    /// The proxy start sends nothing: a graceful stop ends it.
    async fn prepare(&self, req: &CompletionRequest, on_delta: Option<StreamCallback>) -> Result<()> {
        let (slot, _) = split_slot(&req.model);
        ensure_proxy_running(&self.manifest, account_for_slot(slot), false, &log_to(&on_delta)).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let log = log_to(&on_delta);
        let (slot, bare_model) = split_slot(&req.model);
        let account = account_for_slot(slot);
        ensure_proxy_running(&self.manifest, account, false, &log).await?;
        let key = proxy_api_key(&self.manifest, account)?;
        let mut request = plain_proxy_request(&req, &key);
        request.model = if bare_model.trim().is_empty() {
            "glm-5.3".to_string()
        } else {
            bare_model.trim().to_string()
        };
        request.extra_params = Some(thinking_fields(req.reasoning_effort.as_deref()));
        let mut headers = BTreeMap::new();
        headers.insert("x-api-key".to_string(), key);
        let inner = openai_proxy_manifest(
            &self.manifest,
            &format!("{}/v1", proxy_url(account)),
            headers,
        );
        let mut response = build_adapter(inner).complete_stream(request, on_delta).await?;
        response.model = req.model.clone();
        Ok(response)
    }

    async fn list_models(
        &self,
        _api_key: &str,
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        let models = fetch_catalog(&self.manifest, 0, &quiet_log()).await?;
        Ok(models
            .into_iter()
            .map(|id| ModelEntry {
                id: format!("authza/{id}"),
                provider: self.manifest.id.clone(),
                polled: true,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_slots_are_account_numbers() {
        assert_eq!(account_for_slot(None), 0);
        assert_eq!(account_for_slot(Some(3)), 3);
        assert_eq!(account_for_slot(Some(70000)), 9999);
    }

    #[test]
    fn config_matches_the_python_template() {
        let login = render_config(18870, "127.0.0.1", "sk-x", "/c/credentials.json", "mid-1", false);
        assert!(login.contains("plan: \"start-plan\""));
        assert!(login.contains("openaiBase: \"https://api.z.ai/api/coding/paas/v4\""));
        assert!(login.contains("endpointRouting:\n  enabled: true"));
        assert!(login.contains("    - \"glm-5.3\""));
        let general = render_config(18871, "127.0.0.1", "sk-x", "/c/g.json", "mid-1", true);
        assert!(general.contains("plan: \"coding-plan\""));
        assert!(general.contains("openaiBase: \"https://api.z.ai/api/paas/v4\""));
        assert!(general.contains("clientSigning:\n  enabled: false"));
    }

    #[test]
    fn thinking_follows_the_effort() {
        let on = thinking_fields(Some("high"));
        assert_eq!(on["thinking"]["type"], "enabled");
        assert_eq!(on["reasoning_effort"], "high");
        let odd = thinking_fields(Some("weird"));
        assert_eq!(odd["reasoning_effort"], "medium");
        let off = thinking_fields(None);
        assert_eq!(off["thinking"]["type"], "disabled");
        assert_eq!(off["reasoning_effort"], "none");
        assert_eq!(thinking_fields(Some("none"))["reasoning_effort"], "none");
    }

    #[test]
    fn catalog_marker_line_is_parsed_and_deduplicated() {
        let out = "noise\nGLOSSARION_MODELS=[\"glm-5\",\"GLM-5\",\"glm-4.6\"]";
        assert_eq!(parse_models_marker(out).unwrap(), vec!["glm-5", "glm-4.6"]);
        assert!(parse_models_marker("nothing").is_err());
    }

    #[test]
    fn credential_store_patch_points_at_the_account_file() {
        let dir = tempfile::tempdir().unwrap();
        let auth = dir.path().join("src").join("auth");
        std::fs::create_dir_all(&auth).unwrap();
        let store = auth.join("store.ts");
        std::fs::write(
            &store,
            "const STORE_FILE = join(homedir(), \".zcode-proxy\", \"credentials.json\");\n",
        )
        .unwrap();
        patch_credentials_store(dir.path()).unwrap();
        let patched = std::fs::read_to_string(&store).unwrap();
        assert!(patched.contains("process.env.ZCODE_PROXY_CREDENTIALS_PATH ??"));
        // A second run is a no-op.
        patch_credentials_store(dir.path()).unwrap();
    }

    #[test]
    fn login_plan_patch_replaces_key_provisioning() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        let index = src.join("index.ts");
        let original = "    const { accessToken, userId, jwt } = await runOAuth(provider);\n    console.log(\"\\nResolving API key...\");\n    const resolver = new KeyResolver();\n    cred = await resolver.resolveCodingPlanCredential(accessToken, provider, userId);\n    if (jwt) cred.jwt = jwt;\n  console.log(`  API Key: ${cred.apiKey.substring(0, 12)}...`);\n  console.log(`  API Key: ${cred.apiKey.substring(0, 12)}...`);\n";
        std::fs::write(&index, original).unwrap();
        patch_login_plan_only_auth(dir.path()).unwrap();
        let patched = std::fs::read_to_string(&index).unwrap();
        assert!(patched.contains(LOGIN_PLAN_MARKER));
        assert!(patched.contains("zcode-login"));
        assert!(!patched.contains("cred.apiKey.substring"));
    }
}
