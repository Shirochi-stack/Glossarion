//! `ocagy/`: Gemini and Claude through OpenCode and its Antigravity auth plugin.
//!
//! Ported from `ocagy_cli.py`. Each request runs `opencode run --format json` in a throwaway,
//! tool-less workspace whose `opencode.json` loads the `opencode-antigravity-auth` plugin and the
//! `glossarion` agent (all permissions denied). `ocagy0/` uses the plugin's shared account pool;
//! `ocagy/` is the first saved account and `ocagyN/` the (N+1)th, each isolated into a private
//! config directory holding only that account.

use crate::adapter::{
    CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, StreamCallback, StreamDelta,
};
use crate::managed_runtime::{find_executable, log_to, provider_dir, split_slot, LogFn};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use serde_json::{json, Map, Value};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const PLUGIN_NAME: &str = "opencode-antigravity-auth";
const DEFAULT_TIMEOUT_SECS: u64 = 1800;
pub const OPENCODE_NPM_INSTALL: &str = "npm install -g --allow-scripts=opencode-ai opencode-ai";
const AGENT_PROMPT: &str = "Act only as a text-generation backend for Glossarion. Never use tools, never inspect files or the workspace, never browse, and never explain your process. Follow the supplied instructions and return only the requested final text.";

fn plugin_spec() -> String {
    std::env::var("OCAGY_PLUGIN_PACKAGE")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| format!("{PLUGIN_NAME}@latest"))
}

pub fn find_opencode() -> Option<PathBuf> {
    for var in ["OCAGY_CLI_PATH", "OPENCODE_CLI_PATH"] {
        if let Ok(value) = std::env::var(var) {
            let path = PathBuf::from(value.trim());
            if path.is_file() {
                return Some(path);
            }
        }
    }
    find_executable("opencode")
}

fn home_dir() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// The folder holding the plugin's `antigravity-accounts.json`.
pub fn config_dir() -> PathBuf {
    if let Ok(value) = std::env::var("OPENCODE_CONFIG_DIR") {
        if !value.trim().is_empty() {
            return PathBuf::from(value.trim());
        }
    }
    let modern = home_dir().join(".config").join("opencode");
    let legacy = std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join("AppData").join("Roaming"))
        .join("opencode");
    let file = "antigravity-accounts.json";
    if modern.join(file).exists() || !legacy.join(file).exists() {
        modern
    } else {
        legacy
    }
}

fn accounts_path() -> PathBuf {
    config_dir().join("antigravity-accounts.json")
}

fn load_account_store() -> Result<Value> {
    let path = accounts_path();
    if !path.is_file() {
        return Ok(json!({}));
    }
    let raw = std::fs::read_to_string(&path)?;
    serde_json::from_str::<Value>(&raw).map_err(|_| {
        anyhow!("The OpenCode Antigravity OAuth account store could not be read (it may be encrypted or damaged)")
    })
}

/// Enabled accounts as `(email, refresh token present)`.
pub fn enabled_accounts() -> Vec<String> {
    let Ok(store) = load_account_store() else {
        return Vec::new();
    };
    store
        .get("accounts")
        .and_then(|a| a.as_array())
        .map(|accounts| {
            accounts
                .iter()
                .filter(|a| a.get("enabled").and_then(|e| e.as_bool()).unwrap_or(true))
                .map(|a| a.get("email").and_then(|e| e.as_str()).unwrap_or("").to_string())
                .collect()
        })
        .unwrap_or_default()
}

pub fn status() -> (bool, Option<String>) {
    let accounts = enabled_accounts();
    if accounts.is_empty() {
        return (false, None);
    }
    let emails: Vec<&str> = accounts.iter().map(|e| e.as_str()).filter(|e| !e.is_empty()).collect();
    let label = if emails.is_empty() {
        format!("{} Antigravity account(s)", accounts.len())
    } else {
        emails.join(", ")
    };
    (true, Some(label))
}

/// `(account number, model suffix)`: 0 is the shared pool, `ocagy` is 1, `ocagyN` is N+1.
pub fn account_number(slot: Option<u32>) -> u32 {
    match slot {
        None => 1,
        Some(0) => 0,
        Some(n) => n + 1,
    }
}

/// Friendly route to OpenCode's `(model, variant)`.
pub fn resolve_model(suffix: &str) -> Result<(String, Option<String>)> {
    let raw = suffix.trim();
    let value = raw.to_ascii_lowercase();
    // provider/model runs any model of a provider OpenCode is signed in to.
    if let Some((provider, rest)) = raw.split_once('/') {
        let ok = !provider.is_empty()
            && provider.as_bytes()[0].is_ascii_alphanumeric()
            && provider.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && !rest.is_empty();
        if ok {
            return Ok((format!("{}/{}", provider.to_ascii_lowercase(), rest), None));
        }
    }
    const MAPPINGS: &[(&str, &str, Option<&str>)] = &[
        ("gemini-3.1-pro-high", "google/antigravity-gemini-3.1-pro", Some("high")),
        ("gemini-3.1-pro-low", "google/antigravity-gemini-3.1-pro", Some("low")),
        ("gemini-3-pro-high", "google/antigravity-gemini-3-pro", Some("high")),
        ("gemini-3-pro-low", "google/antigravity-gemini-3-pro", Some("low")),
        ("gemini-3-flash-minimal", "google/antigravity-gemini-3-flash", Some("minimal")),
        ("gemini-3-flash-low", "google/antigravity-gemini-3-flash", Some("low")),
        ("gemini-3-flash-medium", "google/antigravity-gemini-3-flash", Some("medium")),
        ("gemini-3-flash-high", "google/antigravity-gemini-3-flash", Some("high")),
        ("gemini-3.8-flash-low", "google/antigravity-gemini-3.8-flash-low", None),
        ("gemini-3.8-flash-medium", "google/antigravity-gemini-3.8-flash-medium", None),
        ("gemini-3.8-flash-high", "google/antigravity-gemini-3.8-flash-high", None),
        ("claude-sonnet-4-6", "google/antigravity-claude-sonnet-4-6", None),
        ("claude-opus-4-6-thinking-low", "google/antigravity-claude-opus-4-6-thinking", Some("low")),
        ("claude-opus-4-6-thinking-max", "google/antigravity-claude-opus-4-6-thinking", Some("max")),
    ];
    for (friendly, model, variant) in MAPPINGS {
        if value == *friendly {
            return Ok((model.to_string(), variant.map(|v| v.to_string())));
        }
    }
    if value.starts_with("antigravity-") {
        return Ok((format!("google/{value}"), None));
    }
    if value.is_empty() {
        return Ok(("google/antigravity-gemini-3.1-pro".into(), Some("high".into())));
    }
    bail!(
        "Unknown ocagy model '{suffix}'. Use ocagy/gemini-3.1-pro-high, ocagy1/gemini-3.1-pro-high, ocagy0/gemini-3.1-pro-high, or another listed model."
    )
}

/// OpenCode's `google` provider model declarations Glossarion always adds (Python `_STATIC_GOOGLE_MODELS`).
fn static_google_models() -> Value {
    let modalities = json!({"input": ["text", "image", "pdf"], "output": ["text"]});
    let mut models = Map::new();
    let mut add = |id: &str, name: &str, context: u64, output: u64, variants: Option<Value>| {
        let mut entry = json!({
            "name": name,
            "temperature": true,
            "limit": {"context": context, "output": output},
            "modalities": modalities.clone(),
        });
        if let Some(v) = variants {
            entry["variants"] = v;
        }
        models.insert(id.to_string(), entry);
    };
    add(
        "antigravity-gemini-3.1-pro",
        "Gemini 3.1 Pro (Antigravity OAuth)",
        1048576,
        65535,
        Some(json!({"low": {"thinkingLevel": "low"}, "high": {"thinkingLevel": "high"}})),
    );
    add(
        "antigravity-gemini-3-pro",
        "Gemini 3 Pro (Antigravity OAuth)",
        1048576,
        65535,
        Some(json!({"low": {"thinkingLevel": "low"}, "high": {"thinkingLevel": "high"}})),
    );
    add(
        "antigravity-gemini-3-flash",
        "Gemini 3 Flash (Antigravity OAuth)",
        1048576,
        65536,
        Some(json!({
            "minimal": {"thinkingLevel": "minimal"},
            "low": {"thinkingLevel": "low"},
            "medium": {"thinkingLevel": "medium"},
            "high": {"thinkingLevel": "high"}
        })),
    );
    add(
        "antigravity-claude-sonnet-4-6",
        "Claude Sonnet 4.6 (Antigravity OAuth)",
        200000,
        64000,
        None,
    );
    add(
        "antigravity-claude-opus-4-6-thinking",
        "Claude Opus 4.6 Thinking (Antigravity OAuth)",
        200000,
        64000,
        Some(json!({
            "low": {"thinkingConfig": {"thinkingBudget": 8192}},
            "max": {"thinkingConfig": {"thinkingBudget": 32768}}
        })),
    );
    for tier in ["low", "medium", "high"] {
        add(
            &format!("antigravity-gemini-3.8-flash-{tier}"),
            &format!("Gemini 3.8 Flash ({tier}) (Antigravity OAuth)"),
            1048576,
            65536,
            None,
        );
    }
    Value::Object(models)
}

/// `_model_output_limit`: the output limit `opencode.json` declares for an OpenCode model.
fn model_output_limit(model_id: &str) -> Option<u32> {
    let (provider, model) = model_id.split_once('/')?;
    if provider != "google" {
        return None;
    }
    static_google_models()
        .get(model)?
        .pointer("/limit/output")?
        .as_u64()
        .filter(|n| *n > 0)
        .map(|n| n.min(u32::MAX as u64) as u32)
}

/// `_effective_output_limit`: the requested limit, capped at the model's declared limit.
pub fn effective_output_limit(model_id: &str, requested: u32) -> u32 {
    let requested = requested.max(1);
    match model_output_limit(model_id) {
        Some(limit) => requested.min(limit),
        None => requested,
    }
}

pub fn workspace_config(temperature: Option<f32>) -> Value {
    let mut config = json!({
        "$schema": "https://opencode.ai/config.json",
        "plugin": [plugin_spec()],
        "share": "disabled",
        "permission": {"*": "deny"},
        "agent": {
            "glossarion": {
                "description": "Non-interactive text generation backend for Glossarion",
                "mode": "primary",
                "prompt": AGENT_PROMPT,
                "permission": {"*": "deny"}
            }
        },
        "provider": {"google": {"models": static_google_models()}}
    });
    if let Some(t) = temperature {
        config["agent"]["glossarion"]["temperature"] = json!(t);
    }
    config
}

fn clean_text(value: &str) -> String {
    // Strip ANSI escapes (\x1b[...m and friends).
    let mut out = String::with_capacity(value.len());
    let mut chars = value.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for n in chars.by_ref() {
                    if ('@'..='~').contains(&n) {
                        break;
                    }
                }
            } else {
                chars.next();
            }
            continue;
        }
        out.push(c);
    }
    out.replace('\r', "").trim().to_string()
}

fn message_text(content: &str) -> &str {
    content
}

/// The single prompt OpenCode receives on stdin (Python `build_prompt`).
pub fn build_prompt(system_prompt: &str, messages: &[crate::adapter::ChatMessage]) -> String {
    let mut system: Vec<String> = Vec::new();
    if !system_prompt.trim().is_empty() {
        system.push(system_prompt.to_string());
    }
    let mut conversation: Vec<String> = Vec::new();
    for message in messages {
        let role = message.role.trim().to_ascii_lowercase();
        let text = message_text(&message.content);
        if role == "system" || role == "developer" {
            system.push(text.to_string());
        } else {
            let label = if role == "assistant" { "ASSISTANT" } else { "USER" };
            conversation.push(format!("<{label}>\n{text}\n</{label}>"));
        }
    }
    let system: Vec<String> = system.into_iter().filter(|s| !s.is_empty()).collect();
    format!(
        "You are being called by Glossarion as a non-interactive text-generation backend.\nNever use tools. Do not inspect files, the current directory, or external resources.\nDo not explain your process. Return only the final text requested by the instructions.\n\n<SYSTEM_INSTRUCTIONS>\n{}\n</SYSTEM_INSTRUCTIONS>\n\n<CONVERSATION>\n{}\n</CONVERSATION>\n",
        system.join("\n\n"),
        conversation.join("\n\n")
    )
}

struct ParsedEvents {
    text: String,
    error: String,
    non_json: Vec<String>,
    usage: Option<(u64, u64, u64)>,
    finish_reason: Option<String>,
}

fn find_usage(value: &Value) -> Option<(u64, u64, u64)> {
    match value {
        Value::Object(map) => {
            let mut candidates: Vec<&Map<String, Value>> = Vec::new();
            for key in ["usage", "usageMetadata", "usage_metadata", "tokens"] {
                if let Some(Value::Object(inner)) = map.get(key) {
                    candidates.push(inner);
                }
            }
            candidates.push(map);
            for candidate in candidates {
                let number = |keys: &[&str]| -> u64 {
                    keys.iter()
                        .filter_map(|k| candidate.get(*k))
                        .find_map(|v| v.as_f64())
                        .map(|f| f as u64)
                        .unwrap_or(0)
                };
                let prompt = number(&["input_tokens", "prompt_tokens", "inputTokens", "promptTokenCount", "input"]);
                let completion = number(&["output_tokens", "completion_tokens", "outputTokens", "candidatesTokenCount", "output"]);
                if prompt > 0 || completion > 0 {
                    return Some((prompt, completion, prompt + completion));
                }
            }
            map.values().find_map(find_usage)
        }
        Value::Array(items) => items.iter().find_map(find_usage),
        _ => None,
    }
}

fn normalize_finish(reason: &str) -> Option<String> {
    let lower = reason.trim().to_ascii_lowercase();
    match lower.as_str() {
        "" => None,
        "stop" | "end_turn" | "end-turn" | "stop_sequence" | "completed" | "complete" => Some("stop".into()),
        "length" | "max_tokens" | "max-tokens" | "max_output_tokens" | "output_limit" => Some("length".into()),
        "content_filter" | "content-filter" | "safety" | "blocked" | "refusal" => Some("content_filter".into()),
        _ => None,
    }
}

fn find_finish(value: &Value) -> Option<String> {
    match value {
        Value::Object(map) => {
            for key in ["finish", "finishReason", "finish_reason", "stopReason", "stop_reason"] {
                if let Some(Value::String(s)) = map.get(key) {
                    if let Some(n) = normalize_finish(s) {
                        return Some(n);
                    }
                }
            }
            map.values().find_map(find_finish)
        }
        Value::Array(items) => items.iter().find_map(find_finish),
        _ => None,
    }
}

fn parse_events(stdout: &str) -> ParsedEvents {
    let mut text = String::new();
    let mut errors: Vec<String> = Vec::new();
    let mut non_json: Vec<String> = Vec::new();
    let mut events: Vec<Value> = Vec::new();
    for raw in clean_text(stdout).lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(item) = serde_json::from_str::<Value>(line) else {
            non_json.push(line.to_string());
            continue;
        };
        if !item.is_object() {
            continue;
        }
        match item.get("type").and_then(|t| t.as_str()) {
            Some("text") => {
                if let Some(part) = item.get("part").and_then(|p| p.get("text")).and_then(|t| t.as_str()) {
                    text.push_str(part);
                }
            }
            Some("error") => {
                if let Some(error) = item.get("error") {
                    let message = error
                        .pointer("/data/message")
                        .and_then(|m| m.as_str())
                        .or_else(|| error.get("message").and_then(|m| m.as_str()))
                        .map(|m| m.to_string())
                        .unwrap_or_else(|| error.to_string());
                    errors.push(message);
                }
            }
            _ => {}
        }
        events.push(item);
    }
    let all = Value::Array(events);
    ParsedEvents {
        text: text.trim().to_string(),
        error: errors.join("\n"),
        non_json,
        usage: find_usage(&all),
        finish_reason: find_finish(&all),
    }
}

/// Map OpenCode's failure text to an actionable message (Python `_classify_error`).
pub fn classify_error(detail: &str, code: i32) -> anyhow::Error {
    let text = {
        let t = clean_text(detail);
        if t.is_empty() {
            format!("opencode exited with code {code}")
        } else {
            t
        }
    };
    let lower = text.to_ascii_lowercase();
    let has = |needles: &[&str]| needles.iter().any(|n| lower.contains(n));
    if has(&["api key is missing", "api key missing", "google_generative_ai_api_key"]) {
        return anyhow!("OpenCode did not find an Antigravity OAuth session and fell back to its built-in Google provider. The ocagy/ route does not use or require a Google API key. Sign in with the OCAGY Login button, select Google, then OAuth with Google (Antigravity), finish signing in, and retry. Do not select Manually enter API Key.");
    }
    if has(&["invalid_grant", "not authenticated", "auth login", "oauth", "credential"]) {
        return anyhow!("OpenCode Antigravity authentication failed. Click the OCAGY Login button, select Google, then OAuth with Google (Antigravity), then retry. Details: {text}");
    }
    if has(&["rate limit", "rate-limited", "quota", "resource_exhausted", "too many requests", "429"]) {
        return anyhow!("OpenCode Antigravity quota/rate limit: {text}");
    }
    if has(&["model not found", "unknown model", "model does not exist", "cannot be resolved"]) {
        return anyhow!("OpenCode Antigravity model error: {text}");
    }
    if has(&["plugin", "opencode-antigravity-auth", "provider google"]) {
        return anyhow!("OpenCode Antigravity plugin/configuration error: {text}");
    }
    anyhow!("OpenCode Antigravity failed (exit {code}): {text}")
}

fn write_private(path: &Path, value: &Value) -> Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(value)? + "\n")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// A private config dir with only the selected account (`ocagy`/`ocagyN` routes).
fn prepare_isolated_config(request_dir: &Path, account_number: u32) -> Result<PathBuf> {
    let store = load_account_store()?;
    let accounts = store.get("accounts").and_then(|a| a.as_array()).cloned().unwrap_or_default();
    let index = account_number as usize - 1;
    let Some(account) = accounts.get(index) else {
        bail!("OcAgy account #{account_number} is not linked. Click OCAGY Login, add that Google account, then retry. Use ocagy0/ if you want the plugin-managed shared pool.");
    };
    if account.get("refreshToken").and_then(|t| t.as_str()).unwrap_or("").is_empty() {
        bail!("OcAgy account #{account_number} is not usable because its OAuth credential is missing. Sign in again with OCAGY Login.");
    }
    if !account.get("enabled").and_then(|e| e.as_bool()).unwrap_or(true) {
        bail!("OcAgy account #{account_number} is disabled in the OpenCode Antigravity account store. Enable it or use another numbered OcAgy prefix.");
    }
    let dir = request_dir.join(format!(".ocagy-account-{account_number}"));
    std::fs::create_dir_all(&dir)?;
    write_private(
        &dir.join("antigravity-accounts.json"),
        &json!({
            "version": store.get("version").cloned().unwrap_or(json!(1)),
            "accounts": [account],
            "activeIndex": 0,
            "activeIndexByFamily": {"gemini": 0, "claude": 0}
        }),
    )?;
    let mut settings: Map<String, Value> = std::fs::read_to_string(config_dir().join("antigravity.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    settings.insert("pid_offset_enabled".into(), json!(false));
    settings.insert("account_selection_strategy".into(), json!("sticky"));
    write_private(&dir.join("antigravity.json"), &Value::Object(settings))?;
    Ok(dir)
}

fn workspace_base(manifest: &ProviderManifest) -> PathBuf {
    std::env::var("OCAGY_WORKSPACE")
        .ok()
        .map(|v| PathBuf::from(v.trim()))
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| provider_dir(&manifest.auth_dir, "ocagy-workspace"))
}

struct RunOutput {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run_opencode_blocking(
    exe: PathBuf,
    args: Vec<String>,
    cwd: PathBuf,
    envs: Vec<(String, String)>,
    prompt: String,
    timeout: Duration,
) -> Result<RunOutput> {
    let mut command = Command::new(&exe);
    command
        .args(&args)
        .current_dir(&cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("NO_COLOR", "1")
        .env("TERM", "dumb");
    for (key, value) in &envs {
        command.env(key, value);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000 | 0x0000_0200);
    }
    let mut child = command
        .spawn()
        .map_err(|e| anyhow!("Could not start OpenCode ({}): {e}", exe.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(prompt.as_bytes());
    }
    let mut out = child.stdout.take();
    let mut err = child.stderr.take();
    let out_thread = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(o) = out.as_mut() {
            let _ = o.read_to_string(&mut buf);
        }
        buf
    });
    let err_thread = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(e) = err.as_mut() {
            let _ = e.read_to_string(&mut buf);
        }
        buf
    });
    let deadline = Instant::now() + timeout;
    let code = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code().unwrap_or(-1),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let secs = timeout.as_secs();
                    bail!("OpenCode Antigravity timed out after {secs}s. Increase the API timeout or use a shorter chunk.");
                }
                std::thread::sleep(Duration::from_millis(150));
            }
            Err(e) => bail!("Waiting for OpenCode failed: {e}"),
        }
    };
    Ok(RunOutput {
        code,
        stdout: out_thread.join().unwrap_or_default(),
        stderr: err_thread.join().unwrap_or_default(),
    })
}

/// Open OpenCode's plugin-aware OAuth login in a visible terminal.
pub fn launch_login(manifest: &ProviderManifest) -> Result<String> {
    let exe = find_opencode().ok_or_else(|| {
        anyhow!("OpenCode CLI is not installed. Install Node.js, then run: {OPENCODE_NPM_INSTALL}")
    })?;
    let workspace = workspace_base(manifest).join("login");
    std::fs::create_dir_all(&workspace)?;
    std::fs::write(
        workspace.join("opencode.json"),
        serde_json::to_string_pretty(&workspace_config(None))? + "\n",
    )?;
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let quote = |s: &str| format!("'{}'", s.replace('\'', "''"));
        let script = format!(
            "$Host.UI.RawUI.WindowTitle='Glossarion OCAGY Login'; Write-Host 'Glossarion OCAGY OAuth setup' -ForegroundColor Cyan; Write-Host 'Select Google, then OAuth with Google (Antigravity).' -ForegroundColor Yellow; Set-Location -LiteralPath {}; & {} auth login; Write-Host ''; Write-Host 'When login is complete, return to Glossarion.' -ForegroundColor Green",
            quote(&workspace.to_string_lossy()),
            quote(&exe.to_string_lossy())
        );
        Command::new("powershell.exe")
            .args(["-NoExit", "-ExecutionPolicy", "Bypass", "-Command", &script])
            .current_dir(&workspace)
            .creation_flags(0x0000_0010)
            .spawn()
            .map_err(|e| anyhow!("Could not open the OpenCode login terminal: {e}"))?;
    }
    #[cfg(not(windows))]
    {
        // No shell string: the terminal runs opencode directly in the workspace.
        let terminal = ["x-terminal-emulator", "gnome-terminal", "konsole", "xterm"]
            .iter()
            .find_map(|t| find_executable(t));
        let mut command = match terminal {
            Some(term) => {
                let mut c = Command::new(&term);
                if term.file_name().and_then(|n| n.to_str()) == Some("gnome-terminal") {
                    c.arg("--");
                } else {
                    c.arg("-e");
                }
                c.arg(&exe).arg("auth").arg("login");
                c
            }
            None => {
                let mut c = Command::new(&exe);
                c.arg("auth").arg("login");
                c
            }
        };
        command
            .current_dir(&workspace)
            .spawn()
            .map_err(|e| anyhow!("Could not open the OpenCode login terminal: {e}"))?;
    }
    Ok("OpenCode login opened. Select Google, then OAuth with Google (Antigravity), finish signing in, then return here.".to_string())
}

/// Empty the plugin's account store (OpenCode's other providers stay signed in).
pub fn logout() -> Result<usize> {
    let path = accounts_path();
    let mut store = load_account_store()?;
    let count = store
        .get("accounts")
        .and_then(|a| a.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if count == 0 {
        return Ok(0);
    }
    if let Some(map) = store.as_object_mut() {
        map.insert("accounts".into(), json!([]));
        let keys: Vec<String> = map.keys().filter(|k| k.starts_with("activeIndex")).cloned().collect();
        for key in keys {
            let reset = if map[&key].is_object() { json!({}) } else { json!(0) };
            map.insert(key, reset);
        }
    }
    write_private(&path, &store)?;
    Ok(count)
}

pub struct OcagyAdapter {
    pub manifest: ProviderManifest,
}

async fn run_request(
    manifest: &ProviderManifest,
    req: &CompletionRequest,
    log: &LogFn,
) -> Result<CompletionResponse> {
    let (slot, suffix) = split_slot(&req.model);
    let account = account_number(slot);
    let (model_id, variant) = resolve_model(&suffix)?;
    let exe = find_opencode().ok_or_else(|| {
        anyhow!("OpenCode CLI is not installed. Install Node.js, then run: {OPENCODE_NPM_INSTALL}")
    })?;
    let uses_google = model_id.starts_with("google/");
    if uses_google && account == 0 && enabled_accounts().is_empty() {
        bail!("OpenCode Antigravity OAuth is not configured. The ocagy/ route does not use or require a Google API key. Click the OCAGY Login button, select Google, then OAuth with Google (Antigravity), finish signing in, and retry. Do not select Manually enter API Key.");
    }
    let base = workspace_base(manifest);
    std::fs::create_dir_all(&base)?;
    let request_dir = base.join(format!("request-{}-{}", std::process::id(), uuid_like()));
    std::fs::create_dir_all(&request_dir)?;
    let result = async {
        let max_tokens = req.max_tokens.unwrap_or(65536).max(1);
        let mut envs = vec![(
            "OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX".to_string(),
            max_tokens.to_string(),
        )];
        if uses_google && account > 0 {
            let dir = prepare_isolated_config(&request_dir, account)?;
            envs.push(("OPENCODE_CONFIG_DIR".to_string(), dir.to_string_lossy().to_string()));
            log(&format!("OcAgy: using account slot #{account}"));
        } else {
            log("OcAgy: using the shared plugin account pool (ocagy0/)");
        }
        std::fs::write(
            request_dir.join("opencode.json"),
            serde_json::to_string_pretty(&workspace_config(req.temperature.or(Some(0.3))))? + "\n",
        )?;
        let dir_arg = request_dir.to_string_lossy().to_string();
        let mut args: Vec<String> = vec![
            "run".to_string(),
            "--format".to_string(),
            "json".to_string(),
            "--model".to_string(),
            model_id.clone(),
            "--agent".to_string(),
            "glossarion".to_string(),
            "--dir".to_string(),
            dir_arg,
            "--title".to_string(),
            "Glossarion translation".to_string(),
        ];
        if let Some(v) = &variant {
            args.push("--variant".into());
            args.push(v.clone());
        }
        log(&format!(
            "OpenCode Antigravity: opencode run --model {model_id}{}",
            variant.as_ref().map(|v| format!(" --variant {v}")).unwrap_or_default()
        ));
        // `_log_generation_controls`: OpenCode caps the limit at the model's declared output limit.
        let effective = effective_output_limit(&model_id, max_tokens);
        let temperature = req.temperature.unwrap_or(0.3);
        if effective < max_tokens {
            log(&format!(
                "🎛️ Glossarion controls OpenCode generation: temperature={temperature}, max_tokens={effective} (requested {max_tokens}; model cap {effective})."
            ));
        } else {
            log(&format!(
                "🎛️ Glossarion controls OpenCode generation: temperature={temperature}, max_tokens={effective}."
            ));
        }
        let prompt = build_prompt(&req.system_prompt, &req.messages);
        let timeout = Duration::from_secs(req.read_timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS).max(1));
        let cwd = request_dir.clone();
        let started = Instant::now();
        let run = tokio::task::spawn_blocking(move || {
            run_opencode_blocking(exe, args, cwd, envs, prompt, timeout)
        })
        .await
        .map_err(|e| anyhow!("OpenCode task failed: {e}"))??;
        let parsed = parse_events(&run.stdout);
        if run.code != 0 || !parsed.error.is_empty() {
            let detail = [parsed.error.clone(), clean_text(&run.stderr), parsed.non_json.join("\n")]
                .into_iter()
                .filter(|p| !p.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            return Err(classify_error(&detail, run.code));
        }
        let mut content = parsed.text.clone();
        if content.is_empty() {
            content = parsed.non_json.join("\n").trim().to_string();
        }
        let content = clean_text(&content);
        if content.to_ascii_lowercase().contains("this version of antigravity is no longer supported") {
            bail!("The OpenCode Antigravity plugin reports this version is no longer supported. Update the plugin ({PLUGIN_NAME}@latest) and retry.");
        }
        if content.is_empty() {
            let detail = clean_text(&run.stderr);
            bail!(
                "OpenCode Antigravity returned an empty response.{}",
                if detail.is_empty() { String::new() } else { format!(" Details: {detail}") }
            );
        }
        log(&format!("OpenCode Antigravity: completed in {:.1}s", started.elapsed().as_secs_f32()));
        let (input_tokens, output_tokens) = parsed
            .usage
            .map(|(p, c, _)| (Some(p), Some(c)))
            .unwrap_or((None, None));
        Ok(CompletionResponse {
            text: content.clone(),
            thinking_text: String::new(),
            raw_text: content,
            model: req.model.clone(),
            input_tokens,
            output_tokens,
            reasoning_tokens: None,
            cached_tokens: None,
            finish_reason: Some(parsed.finish_reason.unwrap_or_else(|| "stop".into())),
            ttft_ms: None,
            was_streamed: false,
            forced_truncated: false,
        })
    }
    .await;
    let _ = std::fs::remove_dir_all(&request_dir);
    result
}

fn uuid_like() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{nanos:x}")
}

#[async_trait]
impl ModelProvider for OcagyAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let log = log_to(&on_delta);
        let response = run_request(&self.manifest, &req, &log).await?;
        if let Some(cb) = &on_delta {
            // OpenCode's JSON output arrives whole; hand it over as a single delta.
            cb(StreamDelta::Content(response.text.clone()));
        }
        Ok(response)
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
    fn output_limit_is_capped_at_the_declared_model_limit() {
        assert_eq!(effective_output_limit("google/antigravity-claude-sonnet-4-6", 128_000), 64_000);
        assert_eq!(effective_output_limit("google/antigravity-gemini-3.1-pro", 128_000), 65_535);
        assert_eq!(effective_output_limit("google/antigravity-gemini-3.1-pro", 8_000), 8_000);
        assert_eq!(effective_output_limit("google/unknown-model", 128_000), 128_000);
    }

    #[test]
    fn route_numbers_follow_python() {
        assert_eq!(account_number(None), 1);
        assert_eq!(account_number(Some(0)), 0);
        assert_eq!(account_number(Some(1)), 2);
    }

    #[test]
    fn models_resolve_to_opencode_ids() {
        assert_eq!(
            resolve_model("gemini-3.1-pro-high").unwrap(),
            ("google/antigravity-gemini-3.1-pro".to_string(), Some("high".to_string()))
        );
        assert_eq!(
            resolve_model("gemini-3.8-flash-low").unwrap(),
            ("google/antigravity-gemini-3.8-flash-low".to_string(), None)
        );
        assert_eq!(
            resolve_model("Anthropic/claude-x").unwrap(),
            ("anthropic/claude-x".to_string(), None)
        );
        assert!(resolve_model("nonsense").is_err());
    }

    #[test]
    fn json_events_yield_text_usage_and_errors() {
        let out = "{\"type\":\"text\",\"part\":{\"text\":\"Hel\"}}\n{\"type\":\"text\",\"part\":{\"text\":\"lo\"}}\n{\"type\":\"step_finish\",\"part\":{\"tokens\":{\"input\":5,\"output\":2}}}\nplain";
        let parsed = parse_events(out);
        assert_eq!(parsed.text, "Hello");
        assert_eq!(parsed.usage, Some((5, 2, 7)));
        assert_eq!(parsed.non_json, vec!["plain".to_string()]);
        let err = parse_events("{\"type\":\"error\",\"error\":{\"data\":{\"message\":\"boom\"}}}");
        assert_eq!(err.error, "boom");
    }

    #[test]
    fn prompt_wraps_system_and_conversation() {
        let messages = vec![crate::adapter::ChatMessage { role: "user".into(), content: "hi".into() }];
        let prompt = build_prompt("be brief", &messages);
        assert!(prompt.contains("<SYSTEM_INSTRUCTIONS>\nbe brief\n</SYSTEM_INSTRUCTIONS>"));
        assert!(prompt.contains("<USER>\nhi\n</USER>"));
    }

    #[test]
    fn errors_are_classified() {
        assert!(classify_error("429 too many requests", 1).to_string().contains("quota/rate limit"));
        assert!(classify_error("invalid_grant", 1).to_string().contains("authentication failed"));
    }
}
