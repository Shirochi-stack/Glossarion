//! `ollamapull/` and `koboldpull/`: local models the app installs, starts and feeds by itself.
//!
//! Ported from Glossarion's `src/ollamapull.py` and `src/koboldpull.py` as far as a desktop app can:
//!
//! * `ollamapull/<model>`: finds Ollama (it is not installed for you), starts `ollama serve` when no
//!   server answers, pulls the model with `/api/pull` while reporting progress, then chats over
//!   Ollama's OpenAI-compatible endpoint.
//! * `koboldpull/hf.co/<user>/<repo>/<file.gguf>` or `...:<QUANT>`: downloads the KoboldCpp build for this
//!   computer and the GGUF model from Hugging Face (SHA-256 checked, with MB / % / speed / ETA lines),
//!   starts KoboldCpp on a free port and chats over its OpenAI-compatible endpoint. (Glossarion's Python
//!   module serves voice and image models here; the Rust app has no voice or image pipeline, so the
//!   managed server loads the GGUF as a text model.)

use crate::adapter::{
    CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, OpenAiCompatibleAdapter,
    StreamCallback, StreamDelta,
};
use crate::manifest::{AdapterKind, ProviderManifest};
use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use futures::StreamExt;
use regex::Regex;
use reqwest::Client;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const OLLAMA_PREFIX: &str = "ollamapull/";
pub const KOBOLD_PREFIX: &str = "koboldpull/";
const KOBOLD_DEFAULT_PORT: u16 = 5011;
const KOBOLD_START_SECONDS: u64 = 900;
const KOBOLD_RELEASE_URL: &str = "https://api.github.com/repos/LostRuins/koboldcpp/releases/latest";
const HF: &str = "https://huggingface.co";

pub struct ManagedLocalAdapter {
    pub(crate) manifest: ProviderManifest,
    pub(crate) client: Client,
}

fn say(cb: &Option<StreamCallback>, text: impl Into<String>) {
    if let Some(cb) = cb {
        cb(StreamDelta::Status(text.into()));
    }
}

fn lifecycle_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

fn hidden(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(not(any(windows, unix)))]
    let _ = cmd;
}

fn find_in_path(names: &[&str]) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Ollama
// ---------------------------------------------------------------------------------------------

/// The name `ollama pull` / `/api/pull` takes for what a user typed or pasted (Glossarion's
/// `normalize_pull_name`): a library tag, `hf.co/<user>/<repo>[:<quant>]`, a huggingface.co link
/// or a bare `<user>/<repo>-GGUF`.
pub fn normalize_pull_name(text: &str) -> Result<String> {
    let hf_re = Regex::new(
        r"^hf\.co/([A-Za-z0-9][A-Za-z0-9._-]{0,95})/([A-Za-z0-9][A-Za-z0-9._-]{0,95})(?::([A-Za-z0-9][A-Za-z0-9._-]{0,63}))?$",
    )
    .unwrap();
    let lib_re = Regex::new(
        r"^(?:[a-z0-9][a-z0-9._-]{0,63}/){0,2}[a-z0-9][a-z0-9._-]{0,95}(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?$",
    )
    .unwrap();

    let mut value = text.trim().to_string();
    if value.to_ascii_lowercase().starts_with(OLLAMA_PREFIX) {
        value = value[OLLAMA_PREFIX.len()..].trim().to_string();
    }
    let mut link = false;
    for scheme in ["https://", "http://"] {
        if value.to_ascii_lowercase().starts_with(scheme) {
            value = value[scheme.len()..].to_string();
            link = true;
        }
    }
    let lc = value.to_ascii_lowercase();
    if link
        && !(lc.starts_with("huggingface.co/")
            || lc.starts_with("www.huggingface.co/")
            || lc.starts_with("hf.co/"))
    {
        return Err(anyhow!(
            "Only Hugging Face links can be pulled; enter other models as name:tag."
        ));
    }
    if value.is_empty() {
        return Err(anyhow!("Enter an Ollama model tag or a Hugging Face id."));
    }
    if value.chars().any(char::is_whitespace) {
        return Err(anyhow!("A model name cannot contain spaces."));
    }
    let lowered = value.to_ascii_lowercase();
    let mut matched_host = false;
    for host in ["www.huggingface.co/", "huggingface.co/", "hf.co/"] {
        if lowered.starts_with(host) {
            value = format!("hf.co/{}", &value[host.len()..]);
            matched_host = true;
            break;
        }
    }
    if !matched_host {
        let repo = value.split(':').next().unwrap_or("");
        if repo.matches('/').count() == 1 && repo.to_ascii_lowercase().ends_with("-gguf") {
            value = format!("hf.co/{value}");
        }
    }
    if value.starts_with("hf.co/") {
        let (head, quant) = match value.split_once(':') {
            Some((h, q)) => (h.to_string(), q.to_string()),
            None => (value.clone(), String::new()),
        };
        let parts: Vec<&str> = head.split('/').collect();
        let head = if parts.len() > 3 { parts[..3].join("/") } else { head };
        let value = if quant.is_empty() { head } else { format!("{head}:{quant}") };
        if !hf_re.is_match(&value) {
            return Err(anyhow!(
                "A Hugging Face id looks like hf.co/<user>/<repo> or hf.co/<user>/<repo>:<quant>."
            ));
        }
        return Ok(value);
    }
    let value = value.to_ascii_lowercase();
    if !lib_re.is_match(&value) {
        return Err(anyhow!(
            "An Ollama model looks like name:tag (for example qwen3.5:2b) or hf.co/<user>/<repo>:<quant>."
        ));
    }
    Ok(value)
}

fn ollama_executable() -> Option<PathBuf> {
    if let Some(found) = find_in_path(&["ollama", "ollama.exe"]) {
        return Some(found);
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if cfg!(windows) {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            candidates.push(Path::new(&local).join("Programs").join("Ollama").join("ollama.exe"));
        }
    } else if cfg!(target_os = "macos") {
        candidates.push("/Applications/Ollama.app/Contents/Resources/ollama".into());
        if let Some(home) = dirs::home_dir() {
            candidates.push(home.join("Applications/Ollama.app/Contents/Resources/ollama"));
        }
    } else {
        candidates.push("/usr/local/bin/ollama".into());
        candidates.push("/usr/bin/ollama".into());
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn ollama_base(manifest: &ProviderManifest, req: &CompletionRequest) -> String {
    let from_req = req
        .base_url_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let from_env = std::env::var("OLLAMAPULL_BASE_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let base = from_req.or(from_env).unwrap_or_else(|| manifest.base_url.clone());
    base.trim_end_matches('/').trim_end_matches("/v1").to_string()
}

async fn ollama_alive(client: &Client, base: &str) -> bool {
    matches!(
        client
            .get(format!("{base}/api/version"))
            .timeout(Duration::from_secs(2))
            .send()
            .await,
        Ok(r) if r.status().is_success()
    )
}

async fn start_ollama_server(client: &Client, base: &str, progress: &Option<StreamCallback>) -> Result<()> {
    if ollama_alive(client, base).await {
        return Ok(());
    }
    let exe = ollama_executable().ok_or_else(|| {
        anyhow!(
            "Ollama is not installed. Install it from https://ollama.com/download, then run this again \
             (the Rust app does not install Ollama for you)."
        )
    })?;
    say(progress, "Starting the local Ollama server...");
    let mut cmd = std::process::Command::new(&exe);
    cmd.arg("serve")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    hidden(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| anyhow!("Could not start Ollama: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut exited: Option<std::process::ExitStatus> = None;
    while Instant::now() < deadline {
        if ollama_alive(client, base).await {
            return Ok(());
        }
        if exited.is_none() {
            if let Ok(Some(status)) = child.try_wait() {
                // The Ollama app may already own the port; keep waiting for its server.
                exited = Some(status);
                say(progress, "Ollama launch exited; checking whether its app server is starting...");
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    match exited {
        Some(status) => Err(anyhow!(
            "Ollama server exited ({status}); no local server became available within 30 seconds."
        )),
        None => Err(anyhow!("Ollama did not start within 30 seconds.")),
    }
}

pub fn model_is_installed(name: &str, tags: &Value) -> bool {
    let wanted = name.to_ascii_lowercase();
    let wanted_latest = if wanted.contains(':') { wanted.clone() } else { format!("{wanted}:latest") };
    tags.get("models")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(|m| [m.get("name"), m.get("model")])
        .flatten()
        .filter_map(Value::as_str)
        .any(|n| {
            let n = n.to_ascii_lowercase();
            n == wanted || n == wanted_latest
        })
}

fn eta(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

async fn pull_ollama_model(client: &Client, base: &str, name: &str, progress: &Option<StreamCallback>) -> Result<()> {
    say(progress, format!("Pulling Ollama model {name}..."));
    let resp = client
        .post(format!("{base}/api/pull"))
        .json(&json!({"model": name, "stream": true}))
        .timeout(Duration::from_secs(60 * 60 * 6))
        .send()
        .await
        .map_err(|e| anyhow!("Could not pull Ollama model {name}: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("Could not pull Ollama model {name}: HTTP {status} {}", body.chars().take(300).collect::<String>()));
    }
    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut completed = false;
    let mut last_status = String::new();
    let mut last_report = Instant::now()
        .checked_sub(Duration::from_secs(10))
        .unwrap_or_else(Instant::now);
    let started = Instant::now();
    while let Some(chunk) = stream.next().await {
        buf.push_str(&String::from_utf8_lossy(&chunk?));
        while let Some(nl) = buf.find('\n') {
            let line: String = buf.drain(..=nl).collect();
            let Ok(item) = serde_json::from_str::<Value>(line.trim()) else { continue };
            if let Some(err) = item.get("error").and_then(Value::as_str) {
                return Err(anyhow!("Ollama could not pull {name}: {err}"));
            }
            let mut status = item.get("status").and_then(Value::as_str).unwrap_or("").to_string();
            let total = item.get("total").and_then(Value::as_f64);
            let done = item.get("completed").and_then(Value::as_f64);
            if let (Some(total), Some(done)) = (total, done) {
                if total > 0.0 {
                    status = format!("{status} {:.0}%", done * 100.0 / total);
                    let secs = started.elapsed().as_secs_f64().max(0.001);
                    let speed = done / secs;
                    if speed > 0.0 {
                        status.push_str(&format!(
                            " · {:.1} MB/s · ETA {}",
                            speed / 1e6,
                            eta((total - done) / speed)
                        ));
                    }
                }
            }
            if item.get("status").and_then(Value::as_str) == Some("success") {
                completed = true;
            }
            if !status.is_empty()
                && status != last_status
                && (last_report.elapsed() >= Duration::from_secs(1) || completed)
            {
                say(progress, format!("{name}: {status}"));
                last_status = status;
                last_report = Instant::now();
            }
        }
    }
    if !completed {
        return Err(anyhow!("Ollama closed the pull stream before {name} completed."));
    }
    Ok(())
}

async fn ensure_ollama(client: &Client, base: &str, model: &str, progress: &Option<StreamCallback>) -> Result<()> {
    let _guard = lifecycle_lock().lock().await;
    start_ollama_server(client, base, progress).await?;
    let tags: Value = client
        .get(format!("{base}/api/tags"))
        .timeout(Duration::from_secs(15))
        .send()
        .await?
        .json()
        .await
        .unwrap_or(Value::Null);
    if !model_is_installed(model, &tags) {
        pull_ollama_model(client, base, model, progress).await?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// KoboldCpp
// ---------------------------------------------------------------------------------------------

/// `(repo, file, quant)` of a `koboldpull/` model; one of `file` / `quant` is empty.
pub fn parse_kobold_model(model: &str) -> Result<(String, String, String)> {
    let text = model.trim();
    let text = if text.to_ascii_lowercase().starts_with(KOBOLD_PREFIX) {
        &text[KOBOLD_PREFIX.len()..]
    } else {
        text
    };
    let re = Regex::new(
        r"(?i)^(?:hf\.co/|huggingface\.co/)?([A-Za-z0-9][A-Za-z0-9._-]{0,95})/([A-Za-z0-9][A-Za-z0-9._-]{0,95})(?:/(.+\.(?:gguf|safetensors))|:([A-Za-z0-9][A-Za-z0-9._-]{0,63}))$",
    )
    .unwrap();
    let caps = re.captures(text).filter(|c| !c.get(3).map(|m| m.as_str().contains("..")).unwrap_or(false));
    let Some(caps) = caps else {
        return Err(anyhow!(
            "'{KOBOLD_PREFIX}{text}' is not a KoboldCpp model name. Use {KOBOLD_PREFIX}hf.co/<user>/<repo>/<file.gguf> or \
             {KOBOLD_PREFIX}hf.co/<user>/<repo>:<QUANT>."
        ));
    };
    Ok((
        format!("{}/{}", &caps[1], &caps[2]),
        caps.get(3).map(|m| m.as_str().to_string()).unwrap_or_default(),
        caps.get(4).map(|m| m.as_str().to_string()).unwrap_or_default(),
    ))
}

/// The KoboldCpp release file for a platform (Glossarion's `asset_name`).
pub fn kobold_asset_name(os: &str, arch: &str, cuda: bool) -> Result<&'static str> {
    let x64 = matches!(arch, "x86_64" | "amd64");
    match (os, x64, arch) {
        ("windows", true, _) => Ok(if cuda { "koboldcpp.exe" } else { "koboldcpp-nocuda.exe" }),
        ("linux", true, _) => Ok(if cuda { "koboldcpp-linux-x64" } else { "koboldcpp-linux-x64-nocuda" }),
        ("macos", _, "aarch64") | ("macos", _, "arm64") => Ok("koboldcpp-mac-arm64"),
        _ => Err(anyhow!(
            "KoboldCpp has no ready-made build for {os} {arch} (it ships Windows x64, Linux x64 and Apple Silicon macOS)."
        )),
    }
}

fn nvidia_present() -> bool {
    if cfg!(windows) {
        find_in_path(&["nvidia-smi.exe"]).is_some()
            || std::env::var_os("SystemRoot")
                .map(|r| Path::new(&r).join("System32").join("nvidia-smi.exe").is_file())
                .unwrap_or(false)
    } else if cfg!(target_os = "linux") {
        Path::new("/proc/driver/nvidia/version").exists()
    } else {
        false
    }
}

fn kobold_root(manifest: &ProviderManifest) -> PathBuf {
    manifest
        .auth_dir
        .clone()
        .unwrap_or_else(crate::paths::data_dir_or_temp)
        .join("koboldcpp")
}

fn installed_kobold_binary(root: &Path, asset: &str) -> Option<PathBuf> {
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(root.join("bin")).ok()?.flatten() {
        let candidate = entry.path().join(asset);
        if let Ok(meta) = std::fs::metadata(&candidate) {
            if meta.is_file() {
                found.push((meta.modified().unwrap_or(std::time::UNIX_EPOCH), candidate));
            }
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().next().map(|(_, p)| p)
}

#[derive(Debug, Clone)]
struct Download {
    label: String,
    url: String,
    size: u64,
    source: String,
    target: PathBuf,
    sha256: String,
    binary: bool,
}

fn human_size(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1} GB", n as f64 / 1e9)
    } else {
        format!("{:.0} MB", n as f64 / 1e6)
    }
}

/// The tree entries of the model, every part of a split GGUF included.
pub fn pick_model_files(files: &[Value], repo: &str, file: &str, quant: &str) -> Result<Vec<Value>> {
    let split_re = Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
    let not_model = Regex::new(r"(?i)(mmproj|tokenizer|wavtokenizer|vae|clip|t5xxl)").unwrap();
    let path_of = |f: &Value| f.get("path").and_then(Value::as_str).unwrap_or("").to_string();
    let chosen: Vec<Value> = if !file.is_empty() {
        let c: Vec<Value> = files.iter().filter(|f| path_of(f) == file).cloned().collect();
        if c.is_empty() {
            return Err(anyhow!("KoboldCpp: {repo} has no file {file}."));
        }
        c
    } else {
        let q = quant.to_ascii_lowercase();
        let firsts: Vec<Value> = files
            .iter()
            .filter(|f| {
                let p = path_of(f);
                let base = p.rsplit('/').next().unwrap_or("").to_string();
                p.to_ascii_lowercase().ends_with(".gguf")
                    && base.to_ascii_lowercase().contains(&q)
                    && !not_model.is_match(&base)
                    && split_re
                        .captures(&p)
                        .map(|c| &c[1] == "00001")
                        .unwrap_or(true)
            })
            .cloned()
            .collect();
        if firsts.is_empty() {
            return Err(anyhow!("KoboldCpp: {repo} has no {quant} GGUF file."));
        }
        if firsts.len() > 1 {
            let names: Vec<String> = firsts.iter().map(path_of).collect();
            return Err(anyhow!(
                "KoboldCpp: several {quant} files in {repo} ({}); name the file instead.",
                names.join(", ")
            ));
        }
        firsts
    };
    let first_path = path_of(&chosen[0]);
    if let Some(m) = split_re.find(&first_path) {
        let stem = &first_path[..m.start()];
        let mut parts: Vec<Value> = files
            .iter()
            .filter(|f| {
                let p = path_of(f);
                p.starts_with(stem) && split_re.is_match(&p)
            })
            .cloned()
            .collect();
        parts.sort_by_key(|f| path_of(f));
        return Ok(parts);
    }
    Ok(chosen)
}

fn model_target(root: &Path, repo: &str, file: &str) -> PathBuf {
    root.join("models").join(repo.replace('/', "__")).join(file)
}

fn download_item(root: &Path, repo: &str, entry: &Value) -> Download {
    let path = entry.get("path").and_then(Value::as_str).unwrap_or("").to_string();
    let lfs = entry.get("lfs");
    let size = lfs
        .and_then(|l| l.get("size"))
        .and_then(Value::as_u64)
        .or_else(|| entry.get("size").and_then(Value::as_u64))
        .unwrap_or(0);
    Download {
        label: format!("{repo}/{path}"),
        url: format!("{HF}/{repo}/resolve/main/{path}"),
        size,
        source: "Hugging Face".into(),
        target: model_target(root, repo, &path),
        sha256: lfs
            .and_then(|l| l.get("oid"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        binary: false,
    }
}

async fn download_file(client: &Client, item: &Download, progress: &Option<StreamCallback>) -> Result<()> {
    use std::io::Write;
    if let Some(parent) = item.target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = item.target.with_file_name(format!(
        "{}.part",
        item.target.file_name().and_then(|n| n.to_str()).unwrap_or("download")
    ));
    say(
        progress,
        format!("Downloading {} ({}) from {}...", item.label, human_size(item.size), item.source),
    );
    let resp = client
        .get(&item.url)
        .header("User-Agent", "Glossarion")
        .timeout(Duration::from_secs(60 * 60 * 12))
        .send()
        .await?;
    if !resp.status().is_success() {
        return Err(anyhow!("KoboldCpp: {} answered HTTP {}.", item.url, resp.status()));
    }
    let mut out = std::fs::File::create(&part)?;
    let mut hasher = Sha256::new();
    let mut done: u64 = 0;
    let started = Instant::now();
    let mut reported = Instant::now()
        .checked_sub(Duration::from_secs(5))
        .unwrap_or_else(Instant::now);
    let mut stream = resp.bytes_stream();
    while let Some(block) = stream.next().await {
        let block = match block {
            Ok(b) => b,
            Err(e) => {
                let _ = std::fs::remove_file(&part);
                return Err(anyhow!("Download of {} failed: {e}", item.label));
            }
        };
        out.write_all(&block)?;
        hasher.update(&block);
        done += block.len() as u64;
        if reported.elapsed() >= Duration::from_secs(2) {
            reported = Instant::now();
            let speed = done as f64 / started.elapsed().as_secs_f64().max(1e-6);
            let left = if speed > 0.0 && item.size > done { (item.size - done) as f64 / speed } else { 0.0 };
            let pct = if item.size > 0 { format!("{:.0}%", done as f64 * 100.0 / item.size as f64) } else { String::new() };
            say(
                progress,
                format!(
                    "  {}: {:.0} / {:.0} MB {pct} ({:.1} MB/s, {} left)",
                    item.label,
                    done as f64 / 1e6,
                    item.size as f64 / 1e6,
                    speed / 1e6,
                    eta(left)
                ),
            );
        }
    }
    out.flush()?;
    drop(out);
    if !item.sha256.is_empty() {
        let digest = hex(&hasher.finalize());
        if digest != item.sha256.to_ascii_lowercase() {
            let _ = std::fs::remove_file(&part);
            return Err(anyhow!(
                "KoboldCpp: {} did not match its published checksum; try again.",
                item.label
            ));
        }
    }
    std::fs::rename(&part, &item.target)
        .with_context(|| format!("Moving the download into {}", item.target.display()))?;
    #[cfg(unix)]
    {
        if item.binary {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&item.target, std::fs::Permissions::from_mode(0o755));
        }
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

struct KoboldState {
    child: Option<std::process::Child>,
    model: String,
    port: u16,
}

fn kobold_state() -> &'static Mutex<KoboldState> {
    static STATE: OnceLock<Mutex<KoboldState>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(KoboldState {
            child: None,
            model: String::new(),
            port: 0,
        })
    })
}

/// Stop the KoboldCpp the app started (also its launcher's child: the bundle outlives a plain kill).
pub fn stop_managed_servers() -> bool {
    let mut st = kobold_state().lock().unwrap_or_else(|p| p.into_inner());
    st.model.clear();
    let Some(mut child) = st.child.take() else {
        return false;
    };
    #[cfg(windows)]
    {
        let mut cmd = std::process::Command::new("taskkill");
        cmd.args(["/PID", &child.id().to_string(), "/T", "/F"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        hidden(&mut cmd);
        let _ = cmd.status();
    }
    #[cfg(unix)]
    {
        // Started in its own process group (`hidden`): end the whole tree.
        let _ = unsafe { libc::killpg(child.id() as libc::pid_t, libc::SIGTERM) };
    }
    let _ = child.kill();
    let _ = child.wait();
    true
}

fn kobold_alive() -> Option<(u16, String)> {
    let mut st = kobold_state().lock().unwrap_or_else(|p| p.into_inner());
    let exited = match st.child.as_mut() {
        Some(c) => matches!(c.try_wait(), Ok(Some(_))),
        None => return None,
    };
    if exited {
        st.child = None;
        st.model.clear();
        return None;
    }
    Some((st.port, st.model.clone()))
}

fn free_port(start: u16) -> Result<u16> {
    for port in start..start.saturating_add(50) {
        if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Ok(port);
        }
    }
    Err(anyhow!("KoboldCpp: no free port from {start}."))
}

fn log_tail(path: &Path, lines: usize) -> String {
    std::fs::read_to_string(path)
        .map(|t| {
            let all: Vec<&str> = t.lines().collect();
            all[all.len().saturating_sub(lines)..].join("\n")
        })
        .unwrap_or_default()
}

/// Install KoboldCpp and the model when missing, serve the model, and return the server's base URL.
async fn ensure_kobold(
    client: &Client,
    manifest: &ProviderManifest,
    model: &str,
    progress: &Option<StreamCallback>,
) -> Result<String> {
    // A KoboldCpp the user runs themself: nothing to install or start.
    if let Ok(remote) = std::env::var("KOBOLDPULL_BASE_URL") {
        let remote = remote.trim().trim_end_matches('/').to_string();
        if !remote.is_empty() {
            return Ok(remote);
        }
    }
    let (repo, file, quant) = parse_kobold_model(model)?;
    let _guard = lifecycle_lock().lock().await;
    let root = kobold_root(manifest);

    // Which files are needed (the Hugging Face tree is only asked for when the model is not here).
    let local = if file.is_empty() { None } else { Some(model_target(&root, &repo, &file)) };
    let split_re = Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
    let mut model_path = local.clone().filter(|p| p.is_file() && !split_re.is_match(&file));
    let mut downloads: Vec<Download> = Vec::new();
    if model_path.is_none() {
        let tree: Value = client
            .get(format!("{HF}/api/models/{repo}/tree/main?recursive=1"))
            .header("User-Agent", "Glossarion")
            .timeout(Duration::from_secs(30))
            .send()
            .await?
            .error_for_status()
            .map_err(|e| anyhow!("KoboldCpp: Hugging Face {repo}: {e}"))?
            .json()
            .await?;
        let files: Vec<Value> = tree
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|f| f.get("type").and_then(Value::as_str) == Some("file"))
            .collect();
        let entries = pick_model_files(&files, &repo, &file, &quant)?;
        let items: Vec<Download> = entries.iter().map(|e| download_item(&root, &repo, e)).collect();
        model_path = items.first().map(|i| i.target.clone());
        downloads.extend(items.into_iter().filter(|i| !i.target.is_file()));
    }
    let model_path = model_path.ok_or_else(|| anyhow!("KoboldCpp: no model file found for {model}"))?;

    // The KoboldCpp program itself (downloaded once; it updates only when missing).
    let asset = kobold_asset_name(std::env::consts::OS, std::env::consts::ARCH, nvidia_present())?;
    let mut binary = installed_kobold_binary(&root, asset);
    if binary.is_none() {
        let release: Value = client
            .get(KOBOLD_RELEASE_URL)
            .header("User-Agent", "Glossarion")
            .timeout(Duration::from_secs(30))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let tag = release.get("tag_name").and_then(Value::as_str).unwrap_or("latest").to_string();
        let found = release
            .get("assets")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .find(|a| a.get("name").and_then(Value::as_str) == Some(asset))
            .ok_or_else(|| anyhow!("KoboldCpp {tag} has no {asset} download."))?;
        let digest = found.get("digest").and_then(Value::as_str).unwrap_or("");
        let safe_tag: String = tag
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' })
            .collect();
        downloads.insert(
            0,
            Download {
                label: format!("KoboldCpp {tag} ({asset})"),
                url: found
                    .get("browser_download_url")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                size: found.get("size").and_then(Value::as_u64).unwrap_or(0),
                source: "GitHub, LostRuins/koboldcpp".into(),
                target: root.join("bin").join(safe_tag).join(asset),
                sha256: digest.strip_prefix("sha256:").unwrap_or("").to_string(),
                binary: true,
            },
        );
    }
    if !downloads.is_empty() {
        let total: u64 = downloads.iter().map(|d| d.size).sum();
        let lines: Vec<String> = downloads
            .iter()
            .map(|d| format!("  - {}: {} ({})", d.label, human_size(d.size), d.source))
            .collect();
        say(
            progress,
            format!(
                "{model} needs a one-time download of {} into {}:\n{}",
                human_size(total),
                root.display(),
                lines.join("\n")
            ),
        );
        for item in &downloads {
            download_file(client, item, progress).await?;
            if item.binary {
                binary = Some(item.target.clone());
            }
        }
    }
    let binary = binary
        .or_else(|| installed_kobold_binary(&root, asset))
        .ok_or_else(|| anyhow!("KoboldCpp is not installed."))?;

    if let Some((port, loaded)) = kobold_alive() {
        if loaded == model_path.to_string_lossy() {
            return Ok(format!("http://127.0.0.1:{port}"));
        }
    }
    stop_managed_servers();
    let port = free_port(
        std::env::var("KOBOLDPULL_PORT")
            .ok()
            .and_then(|p| p.trim().parse().ok())
            .unwrap_or(KOBOLD_DEFAULT_PORT),
    )?;
    let log_path = root.join("koboldcpp.log");
    std::fs::create_dir_all(&root)?;
    let log = std::fs::File::create(&log_path)?;
    let log_err = log.try_clone()?;
    say(
        progress,
        format!(
            "Starting KoboldCpp on port {port} with {} (log: {})...",
            model_path.file_name().and_then(|n| n.to_str()).unwrap_or("the model"),
            log_path.display()
        ),
    );
    let mut cmd = std::process::Command::new(&binary);
    cmd.args(["--skiplauncher", "--quiet", "--host", "127.0.0.1", "--port", &port.to_string(), "--model"])
        .arg(&model_path);
    if matches!(
        binary.file_name().and_then(|n| n.to_str()),
        Some("koboldcpp.exe") | Some("koboldcpp-linux-x64")
    ) {
        cmd.args(["--usecuda", "--gpulayers", "99"]);
    }
    cmd.current_dir(binary.parent().unwrap_or(Path::new(".")))
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log_err);
    hidden(&mut cmd);
    let child = cmd.spawn().map_err(|e| anyhow!("Could not start KoboldCpp: {e}"))?;
    {
        let mut st = kobold_state().lock().unwrap_or_else(|p| p.into_inner());
        st.child = Some(child);
        st.model = model_path.to_string_lossy().to_string();
        st.port = port;
    }
    let url = format!("http://127.0.0.1:{port}");
    let started = Instant::now();
    let mut reported = Instant::now();
    loop {
        let exited = {
            let mut st = kobold_state().lock().unwrap_or_else(|p| p.into_inner());
            match st.child.as_mut().map(|c| c.try_wait()) {
                Some(Ok(Some(status))) => {
                    st.child = None;
                    st.model.clear();
                    Some(status)
                }
                _ => None,
            }
        };
        if let Some(status) = exited {
            return Err(anyhow!(
                "KoboldCpp exited while loading ({status}). Last lines of its log:\n{}",
                log_tail(&log_path, 12)
            ));
        }
        if let Ok(r) = client
            .get(format!("{url}/api/extra/version"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            if r.status().is_success() {
                say(progress, format!("KoboldCpp is ready ({:.0}s).", started.elapsed().as_secs_f64()));
                return Ok(url);
            }
        }
        if started.elapsed() > Duration::from_secs(KOBOLD_START_SECONDS) {
            stop_managed_servers();
            return Err(anyhow!(
                "KoboldCpp did not finish loading in {} minutes.\n{}",
                KOBOLD_START_SECONDS / 60,
                log_tail(&log_path, 12)
            ));
        }
        if reported.elapsed() >= Duration::from_secs(15) {
            reported = Instant::now();
            say(
                progress,
                format!("KoboldCpp is still loading the model ({:.0}s)...", started.elapsed().as_secs_f64()),
            );
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

// ---------------------------------------------------------------------------------------------
// The adapter
// ---------------------------------------------------------------------------------------------

impl ManagedLocalAdapter {
    fn openai_for(&self, base: String) -> OpenAiCompatibleAdapter {
        let mut m = self.manifest.clone();
        m.adapter = AdapterKind::OpenaiCompatible;
        m.base_url = base;
        m.models_endpoint = "/models".into();
        m.requires_api_key = false;
        OpenAiCompatibleAdapter {
            manifest: m,
            client: self.client.clone(),
        }
    }
}

#[async_trait]
impl ModelProvider for ManagedLocalAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let mut req = req;
        match self.manifest.adapter {
            AdapterKind::OllamaPull => {
                let name = normalize_pull_name(&req.model)?;
                let base = ollama_base(&self.manifest, &req);
                ensure_ollama(&self.client, &base, &name, &on_delta).await?;
                req.model = name;
                req.base_url_override = None;
                req.api_key = "ollama".into();
                self.openai_for(format!("{base}/v1")).complete_stream(req, on_delta).await
            }
            AdapterKind::KoboldPull => {
                let url = ensure_kobold(&self.client, &self.manifest, &req.model, &on_delta).await?;
                req.base_url_override = None;
                req.api_key = "koboldcpp".into();
                req.model = "koboldcpp".into();
                self.openai_for(format!("{url}/v1")).complete_stream(req, on_delta).await
            }
            _ => Err(anyhow!("{} is not a managed local provider", self.manifest.id)),
        }
    }

    async fn list_models(
        &self,
        _api_key: &str,
        base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        // ollamapull lists what Ollama has installed (when it is running); koboldpull has no list.
        if self.manifest.adapter == AdapterKind::OllamaPull {
            let req = CompletionRequest {
                base_url_override: base_url_override.map(String::from),
                ..Default::default()
            };
            let base = ollama_base(&self.manifest, &req);
            if let Ok(resp) = self
                .client
                .get(format!("{base}/api/tags"))
                .timeout(Duration::from_secs(3))
                .send()
                .await
            {
                if let Ok(tags) = resp.json::<Value>().await {
                    let out: Vec<ModelEntry> = tags
                        .get("models")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(|m| m.get("name").and_then(Value::as_str))
                        .map(|n| ModelEntry {
                            id: format!("ollamapull/{n}"),
                            provider: self.manifest.id.clone(),
                            polled: true,
                        })
                        .collect();
                    if !out.is_empty() {
                        return Ok(out);
                    }
                }
            }
        }
        Ok(self
            .manifest
            .default_models
            .iter()
            .map(|id| ModelEntry {
                id: format!("{}/{}", self.manifest.id, id),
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
    fn normalizes_ollama_pull_names() {
        assert_eq!(normalize_pull_name("ollamapull/Qwen3.5:2b").unwrap(), "qwen3.5:2b");
        assert_eq!(
            normalize_pull_name("https://huggingface.co/user/repo-GGUF/tree/main").unwrap(),
            "hf.co/user/repo-GGUF"
        );
        assert_eq!(
            normalize_pull_name("user/repo-GGUF:Q4_K_M").unwrap(),
            "hf.co/user/repo-GGUF:Q4_K_M"
        );
        assert!(normalize_pull_name("").is_err());
        assert!(normalize_pull_name("two words").is_err());
        assert!(normalize_pull_name("https://example.com/x").is_err());
    }

    #[test]
    fn finds_installed_models_with_the_latest_tag() {
        let tags = json!({"models": [{"name": "llama3:latest"}, {"name": "qwen3.5:2b"}]});
        assert!(model_is_installed("llama3", &tags));
        assert!(model_is_installed("qwen3.5:2b", &tags));
        assert!(!model_is_installed("qwen3.5:9b", &tags));
    }

    #[test]
    fn parses_koboldpull_names() {
        assert_eq!(
            parse_kobold_model("koboldpull/hf.co/user/repo/model-Q4_K_M.gguf").unwrap(),
            ("user/repo".into(), "model-Q4_K_M.gguf".into(), String::new())
        );
        assert_eq!(
            parse_kobold_model("koboldpull/user/repo:Q8_0").unwrap(),
            ("user/repo".into(), String::new(), "Q8_0".into())
        );
        assert!(parse_kobold_model("koboldpull/nonsense").is_err());
        assert!(parse_kobold_model("koboldpull/hf.co/u/r/../x.gguf").is_err());
    }

    #[test]
    fn picks_the_release_asset_per_platform() {
        assert_eq!(kobold_asset_name("windows", "x86_64", true).unwrap(), "koboldcpp.exe");
        assert_eq!(kobold_asset_name("windows", "x86_64", false).unwrap(), "koboldcpp-nocuda.exe");
        assert_eq!(kobold_asset_name("linux", "x86_64", false).unwrap(), "koboldcpp-linux-x64-nocuda");
        assert_eq!(kobold_asset_name("macos", "aarch64", false).unwrap(), "koboldcpp-mac-arm64");
        assert!(kobold_asset_name("macos", "x86_64", false).is_err());
    }

    #[test]
    fn picks_one_quant_and_all_parts_of_a_split_model() {
        let f = |p: &str| json!({"type": "file", "path": p, "size": 1});
        let files = vec![
            f("m-Q4_K_M.gguf"),
            f("m-Q8_0.gguf"),
            f("mmproj-Q8_0.gguf"),
            f("big-Q6_K-00001-of-00002.gguf"),
            f("big-Q6_K-00002-of-00002.gguf"),
        ];
        let q4 = pick_model_files(&files, "u/r", "", "Q4_K_M").unwrap();
        assert_eq!(q4.len(), 1);
        let q8 = pick_model_files(&files, "u/r", "", "Q8_0").unwrap();
        assert_eq!(q8.len(), 1, "the mmproj file is not a model");
        let split = pick_model_files(&files, "u/r", "", "Q6_K").unwrap();
        assert_eq!(split.len(), 2);
        assert!(pick_model_files(&files, "u/r", "", "Q2_K").is_err());
        assert!(pick_model_files(&files, "u/r", "nope.gguf", "").is_err());
    }
}
