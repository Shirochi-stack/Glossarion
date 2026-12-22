//! `ollamapull/` and `koboldpull/`: local models the app installs, starts and feeds by itself.
//!
//! Ported from Glossarion's `src/ollamapull.py`, `src/koboldpull.py` and the local voice of
//! `src/halgakos_local_voice.py`:
//!
//! * `ollamapull/<model>`: installs Ollama with its official installer when it is missing (asked
//!   first) and updates it (`ollama_settings.auto_update`, on by default), starts `ollama serve` when
//!   no server answers, pulls the model with `/api/pull` while reporting progress (a split GGUF on
//!   Hugging Face, which Ollama's registry refuses, is downloaded part by part, given to Ollama as blobs
//!   and created with `/api/create`; an Ollama that refuses split files gets them joined into one
//!   first), then chats over Ollama's OpenAI-compatible endpoint. "Block other scripts" sends the
//!   request to the llama-server that ships with Ollama, on the same model file, with a `logit_bias`
//!   built from the file's own vocabulary (`_token_ban_request`).
//! * `koboldpull/hf.co/<user>/<repo>/<file.gguf>` or `...:<QUANT>`: voice (text-to-speech) and image
//!   generation through a managed KoboldCpp. The KoboldCpp build for this computer and the model (with
//!   the companion file a voice model needs) download from GitHub and Hugging Face after a question
//!   that lists every file and its size (`download_confirm`), SHA-256 checked and resumable; one
//!   KoboldCpp serves the loaded voice, image and Whisper models. A `koboldpull/` request in a run
//!   generates an image (`_send_koboldpull`); read-aloud and the Audio output mode speak with
//!   [`kobold_speech`]; transcription gets its server from [`kobold_transcription_url`].
//! * The local Halgakos voice (`halgakos_local` TTS provider): Glossarion runs Qwen3-TTS in PyTorch;
//!   Glossarion Rust runs the same model as KoboldCpp's Qwen3-TTS GGUF (pinned by size and SHA-256),
//!   cloning the Halgakos reference clip from KoboldCpp's voice folder ([`halgakos_speech`]).

use crate::adapter::{
    CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, OpenAiCompatibleAdapter,
    StreamCallback, StreamDelta,
};
use crate::download_confirm::{self, Decision};
use crate::manifest::{AdapterKind, ProviderManifest};
use anyhow::{anyhow, bail, Context, Result};
use async_trait::async_trait;
use futures::StreamExt;
use regex::Regex;
use reqwest::Client;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub const OLLAMA_PREFIX: &str = "ollamapull/";
pub const KOBOLD_PREFIX: &str = "koboldpull/";
pub const OLLAMA_BASE: &str = "http://127.0.0.1:11434";
const KOBOLD_DEFAULT_PORT: u16 = 5011;
const KOBOLD_START_SECONDS: u64 = 900;
const KOBOLD_RELEASE_URL: &str = "https://api.github.com/repos/LostRuins/koboldcpp/releases/latest";
const OLLAMA_RELEASE_URL: &str = "https://api.github.com/repos/ollama/ollama/releases/latest";
const UPDATE_CHECK_SECONDS: u64 = 6 * 60 * 60;
const HF: &str = "https://huggingface.co";

pub struct ManagedLocalAdapter {
    pub(crate) manifest: ProviderManifest,
    pub(crate) client: Client,
}

fn say(cb: &Option<StreamCallback>, text: impl Into<String>) {
    let text = text.into();
    tracing::info!("{text}");
    if let Some(cb) = cb {
        cb(StreamDelta::Status(text));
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

fn eta(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

/// `_pull_eta`: hours and minutes past an hour.
fn pull_eta(seconds: f64) -> String {
    let s = (seconds.max(0.0) + 0.5) as u64;
    if s >= 3600 {
        format!("{}h {}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m {}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn free_port(start: u16) -> Result<u16> {
    for port in start..start.saturating_add(50) {
        if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Ok(port);
        }
    }
    Err(anyhow!("no free port from {start}."))
}

fn any_free_port() -> Result<u16> {
    let probe = std::net::TcpListener::bind(("127.0.0.1", 0))?;
    Ok(probe.local_addr()?.port())
}

fn kill_tree(child: &mut std::process::Child) {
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
}

// ---------------------------------------------------------------------------------------------
// Downloads (SHA-256 checked, resumable)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Download {
    pub label: String,
    pub url: String,
    pub size: u64,
    pub source: String,
    pub target: PathBuf,
    pub sha256: String,
    pub binary: bool,
}

impl Download {
    fn confirm_item(&self) -> download_confirm::Item {
        download_confirm::Item { label: self.label.clone(), size: self.size, source: self.source.clone() }
    }
}

fn part_path(target: &Path) -> PathBuf {
    target.with_file_name(format!(
        "{}.part",
        target.file_name().and_then(|n| n.to_str()).unwrap_or("download")
    ))
}

fn sha256_of(path: &Path) -> Result<(Sha256, u64)> {
    use std::io::Read;
    let mut hasher = Sha256::new();
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    let mut n_total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        n_total += n as u64;
    }
    Ok((hasher, n_total))
}

/// SHA-256 (hex) of a whole file.
pub fn sha256_file(path: &Path) -> Result<String> {
    Ok(hex(&sha256_of(path)?.0.finalize()))
}

/// Fetch one file to `<target>.part` with MB / % / speed / ETA lines (a `.part` left by an earlier
/// try is continued), check its SHA-256, then move it in place.
pub async fn download_file(client: &Client, item: &Download, progress: &Option<StreamCallback>) -> Result<()> {
    use std::io::Write;
    if let Some(parent) = item.target.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = part_path(&item.target);
    let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if item.size > 0 && have > item.size {
        let _ = std::fs::remove_file(&part);
        have = 0;
    }
    say(
        progress,
        format!(
            "Downloading {} ({}) from {}...",
            item.label,
            download_confirm::size_text(item.size),
            item.source
        ),
    );
    let mut req = client.get(&item.url).header("User-Agent", "Glossarion").timeout(Duration::from_secs(60 * 60 * 12));
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    let resp = req.send().await?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        bail!("{} answered HTTP {status}.", item.url);
    }
    let resumed = have > 0 && status == 206;
    let (mut hasher, mut done) = if resumed {
        let part_c = part.clone();
        tokio::task::spawn_blocking(move || sha256_of(&part_c)).await??
    } else {
        (Sha256::new(), 0u64)
    };
    let mut out = if resumed {
        std::fs::OpenOptions::new().append(true).open(&part)?
    } else {
        std::fs::File::create(&part)?
    };
    if resumed {
        say(progress, format!("  {}: continuing at {:.0} MB", item.label, done as f64 / 1e6));
    }
    let started = Instant::now();
    let start_done = done;
    let mut reported = Instant::now().checked_sub(Duration::from_secs(5)).unwrap_or_else(Instant::now);
    let mut stream = resp.bytes_stream();
    while let Some(block) = stream.next().await {
        let block = block.map_err(|e| anyhow!("Download of {} failed (it continues next time): {e}", item.label))?;
        out.write_all(&block)?;
        hasher.update(&block);
        done += block.len() as u64;
        if reported.elapsed() >= Duration::from_secs(2) {
            reported = Instant::now();
            let speed = (done - start_done) as f64 / started.elapsed().as_secs_f64().max(1e-6);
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
    if item.size > 0 && done != item.size {
        let _ = std::fs::remove_file(&part);
        bail!("{}: got {done} bytes, expected {}; try again.", item.label, item.size);
    }
    if !item.sha256.is_empty() {
        let digest = hex(&hasher.finalize());
        if digest != item.sha256.to_ascii_lowercase() {
            let _ = std::fs::remove_file(&part);
            bail!("{} did not match its published checksum; try again.", item.label);
        }
    }
    std::fs::rename(&part, &item.target).with_context(|| format!("Moving the download into {}", item.target.display()))?;
    #[cfg(unix)]
    {
        if item.binary {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&item.target, std::fs::Permissions::from_mode(0o755));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Ollama: names, install, update and server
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
        && !(lc.starts_with("huggingface.co/") || lc.starts_with("www.huggingface.co/") || lc.starts_with("hf.co/"))
    {
        return Err(anyhow!("Only Hugging Face links can be pulled; enter other models as name:tag."));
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
            return Err(anyhow!("A Hugging Face id looks like hf.co/<user>/<repo> or hf.co/<user>/<repo>:<quant>."));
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
    if cfg!(target_os = "macos") {
        if let Some(home) = dirs::home_dir() {
            let managed = home.join("Applications/Ollama.app/Contents/Resources/ollama");
            if managed.is_file() {
                return Some(managed);
            }
        }
    }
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

/// The loopback Ollama of this computer (the one the app may install, start and give a token ban).
pub fn is_local_ollama(base: &str) -> bool {
    let b = base.trim().trim_end_matches('/').to_ascii_lowercase();
    b == OLLAMA_BASE || b == "http://localhost:11434"
}

async fn ollama_alive(client: &Client, base: &str) -> bool {
    server_version(client, base).await.is_some()
}

async fn server_version(client: &Client, base: &str) -> Option<String> {
    let r = client.get(format!("{base}/api/version")).timeout(Duration::from_secs(2)).send().await.ok()?;
    if !r.status().is_success() {
        return None;
    }
    let v: Value = r.json().await.ok()?;
    v.get("version").and_then(Value::as_str).map(|s| s.trim_start_matches('v').to_string())
}

/// `x.y.z` of a version text, or None.
pub fn version_tuple(text: &str) -> Option<(u64, u64, u64)> {
    let re = Regex::new(r"^v?(\d+)\.(\d+)\.(\d+)").unwrap();
    let c = re.captures(text.trim())?;
    Some((c[1].parse().ok()?, c[2].parse().ok()?, c[3].parse().ok()?))
}

/// The version number in `ollama --version`'s output.
pub fn version_in_output(text: &str) -> Option<String> {
    let re = Regex::new(r"\b(\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.]+)?)\b").unwrap();
    re.captures(text).map(|c| c[1].to_string())
}

async fn binary_version() -> Option<String> {
    let exe = ollama_executable()?;
    tokio::task::spawn_blocking(move || {
        let mut cmd = std::process::Command::new(exe);
        cmd.arg("--version");
        hidden(&mut cmd);
        let out = cmd.output().ok()?;
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        version_in_output(&text)
    })
    .await
    .ok()
    .flatten()
}

/// The latest Ollama release (checked at most every 6 hours; offline keeps the last answer).
async fn latest_ollama_version(client: &Client) -> Option<String> {
    static CACHE: OnceLock<Mutex<(Option<Instant>, Option<String>)>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new((None, None)));
    {
        let c = cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(at) = c.0 {
            if at.elapsed() < Duration::from_secs(UPDATE_CHECK_SECONDS) {
                return c.1.clone();
            }
        }
    }
    let got = async {
        let v: Value = client
            .get(OLLAMA_RELEASE_URL)
            .header("Accept", "application/vnd.github+json")
            .header("User-Agent", "Glossarion")
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .ok()?
            .error_for_status()
            .ok()?
            .json()
            .await
            .ok()?;
        let tag = v.get("tag_name").and_then(Value::as_str)?.trim_start_matches('v').to_string();
        version_tuple(&tag).map(|_| tag)
    }
    .await;
    let mut c = cache.lock().unwrap_or_else(|p| p.into_inner());
    c.0 = Some(Instant::now());
    if got.is_some() {
        c.1 = got;
    }
    c.1.clone()
}

/// The official installer of this platform: (URL, what the script starts with).
pub fn installer_script(os: &str) -> Option<(&'static str, &'static str, &'static str)> {
    match os {
        "windows" => Some(("https://ollama.com/install.ps1", "<#", ".ps1")),
        "linux" => Some(("https://ollama.com/install.sh", "#!/bin/sh", ".sh")),
        _ => None,
    }
}

/// The downloaded script is the installer, not an error page.
pub fn looks_like_installer(script: &[u8], expected_start: &str) -> bool {
    let trimmed: &[u8] = {
        let start = script.iter().position(|b| !b.is_ascii_whitespace()).unwrap_or(script.len());
        &script[start..]
    };
    trimmed.starts_with(expected_start.as_bytes()) && script.len() >= 100
}

fn installer_command(script: &Path) -> Result<Vec<String>> {
    let path = script.to_string_lossy().to_string();
    if cfg!(windows) {
        let shell = find_in_path(&["powershell.exe"]).map(|p| p.to_string_lossy().to_string()).unwrap_or_else(|| "powershell.exe".into());
        return Ok(vec![shell, "-NoProfile".into(), "-ExecutionPolicy".into(), "Bypass".into(), "-File".into(), path]);
    }
    if cfg!(target_os = "linux") {
        #[cfg(unix)]
        let root = unsafe { libc::geteuid() } == 0;
        #[cfg(not(unix))]
        let root = false;
        if !root {
            let sudo_ok = std::process::Command::new("sudo")
                .args(["-n", "true"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !sudo_ok {
                let display = std::env::var_os("DISPLAY").is_some() || std::env::var_os("WAYLAND_DISPLAY").is_some();
                if let (Some(pkexec), true) = (find_in_path(&["pkexec"]), display) {
                    return Ok(vec![pkexec.to_string_lossy().to_string(), "/bin/sh".into(), path]);
                }
                bail!(
                    "Ollama needs administrator access on Linux, but no graphical authorization agent is available. \
                     Run Ollama's official installer in a terminal."
                );
            }
        }
        return Ok(vec!["/bin/sh".into(), path]);
    }
    bail!("Automatic Ollama installation is unavailable on {}.", std::env::consts::OS)
}

fn run_logged(command: Vec<String>, progress: Option<StreamCallback>) -> Result<()> {
    use std::io::{BufRead, BufReader};
    let mut cmd = std::process::Command::new(&command[0]);
    cmd.args(&command[1..])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    hidden(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| anyhow!("Could not start the Ollama installer: {e}"))?;
    let stderr = child.stderr.take();
    let err_thread = std::thread::spawn(move || {
        let mut lines = Vec::new();
        if let Some(e) = stderr {
            for line in BufReader::new(e).lines().map_while(|l| l.ok()) {
                lines.push(line);
            }
        }
        lines
    });
    let mut last: Vec<String> = Vec::new();
    if let Some(out) = child.stdout.take() {
        for line in BufReader::new(out).lines().map_while(|l| l.ok()) {
            let line = line.trim().to_string();
            if line.is_empty() {
                continue;
            }
            say(&progress, line.clone());
            last.push(line);
            if last.len() > 8 {
                last.remove(0);
            }
        }
    }
    for line in err_thread.join().unwrap_or_default() {
        let line = line.trim().to_string();
        if !line.is_empty() {
            say(&progress, line.clone());
            last.push(line);
            if last.len() > 8 {
                last.remove(0);
            }
        }
    }
    let status = child.wait()?;
    if !status.success() {
        bail!(
            "Ollama installer failed (exit {}): {}",
            status.code().unwrap_or(-1),
            if last.is_empty() { "check system permissions and disk space".to_string() } else { last.join("; ") }
        );
    }
    Ok(())
}

async fn install_macos_app(client: &Client, progress: &Option<StreamCallback>) -> Result<()> {
    say(progress, "Downloading the official Ollama app for macOS...");
    let dir = std::env::temp_dir().join(format!("glossarion-ollama-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let archive = dir.join("Ollama-darwin.zip");
    let resp = client
        .get("https://ollama.com/download/Ollama-darwin.zip")
        .timeout(Duration::from_secs(60 * 30))
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| anyhow!("Could not download Ollama for macOS: {e}"))?;
    let total = resp.content_length().unwrap_or(0);
    let mut out = std::fs::File::create(&archive)?;
    let mut done = 0u64;
    let mut shown = 0u64;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| anyhow!("Could not download Ollama for macOS: {e}"))?;
        std::io::Write::write_all(&mut out, &chunk)?;
        done += chunk.len() as u64;
        if total > 0 && done * 100 / total >= shown + 5 {
            shown = done * 100 / total;
            say(progress, format!("Ollama app download: {shown}%"));
        }
    }
    drop(out);
    let archive_c = archive.clone();
    let dir_c = dir.clone();
    let result = tokio::task::spawn_blocking(move || -> Result<PathBuf> {
        let file = std::fs::File::open(&archive_c)?;
        let mut zip = zip::ZipArchive::new(file).map_err(|_| anyhow!("The Ollama app download is not a valid ZIP archive."))?;
        for i in 0..zip.len() {
            let entry = zip.by_index(i)?;
            if entry.enclosed_name().is_none() {
                bail!("The Ollama app archive contains an unsafe path.");
            }
        }
        let extracted = dir_c.join("extracted");
        let status = std::process::Command::new("/usr/bin/ditto")
            .args(["-x", "-k"])
            .arg(&archive_c)
            .arg(&extracted)
            .status()
            .map_err(|e| anyhow!("Could not extract the Ollama app: {e}"))?;
        if !status.success() {
            bail!("Could not extract the Ollama app (ditto exit {:?}).", status.code());
        }
        let source = extracted.join("Ollama.app");
        if !source.join("Contents/Resources/ollama").is_file() {
            bail!("The Ollama app archive does not contain its CLI executable.");
        }
        let home = dirs::home_dir().ok_or_else(|| anyhow!("No home folder"))?;
        let destination = home.join("Applications").join("Ollama.app");
        std::fs::create_dir_all(destination.parent().unwrap())?;
        let backup = dir_c.join("previous-Ollama.app");
        if destination.exists() {
            std::fs::rename(&destination, &backup)?;
        }
        if let Err(e) = std::fs::rename(&source, &destination) {
            if backup.exists() {
                let _ = std::fs::rename(&backup, &destination);
            }
            return Err(e.into());
        }
        Ok(destination)
    })
    .await?;
    let _ = std::fs::remove_dir_all(&dir);
    let destination = result?;
    say(progress, format!("Ollama installed in {}.", destination.display()));
    Ok(())
}

/// Run Ollama's official installer (which installs or upgrades it).
async fn run_installer(client: &Client, progress: &Option<StreamCallback>) -> Result<()> {
    if cfg!(target_os = "macos") {
        return install_macos_app(client, progress).await;
    }
    let (url, start, suffix) = installer_script(std::env::consts::OS)
        .ok_or_else(|| anyhow!("Automatic Ollama installation is unavailable on {}.", std::env::consts::OS))?;
    say(progress, "Downloading the official Ollama installer...");
    let script = client
        .get(url)
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| anyhow!("Could not download Ollama's official installer: {e}"))?
        .bytes()
        .await
        .map_err(|e| anyhow!("Could not download Ollama's official installer: {e}"))?;
    if !looks_like_installer(&script, start) {
        bail!("The official Ollama installer response was not a valid install script.");
    }
    let dir = std::env::temp_dir().join(format!("glossarion-ollama-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("install{suffix}"));
    std::fs::write(&path, &script)?;
    let command = installer_command(&path)?;
    say(progress, "Installing Ollama; this may take several minutes...");
    let progress_c = progress.clone();
    let result = tokio::task::spawn_blocking(move || run_logged(command, progress_c)).await?;
    let _ = std::fs::remove_dir_all(&dir);
    result
}

/// The `ollama serve` this app started (restarted after an update).
fn managed_ollama() -> &'static Mutex<Option<std::process::Child>> {
    static S: OnceLock<Mutex<Option<std::process::Child>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(None))
}

async fn start_ollama_server(client: &Client, base: &str, progress: &Option<StreamCallback>) -> Result<()> {
    if ollama_alive(client, base).await {
        return Ok(());
    }
    if !is_local_ollama(base) {
        bail!("No Ollama server answers at {base}: start Ollama there (with OLLAMA_HOST=0.0.0.0 so this computer can reach it).");
    }
    let exe = ollama_executable().ok_or_else(|| anyhow!("Ollama was installed, but its executable could not be found."))?;
    say(progress, "Starting the local Ollama server...");
    let mut cmd = std::process::Command::new(&exe);
    cmd.arg("serve")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    hidden(&mut cmd);
    let child = cmd.spawn().map_err(|e| anyhow!("Could not start Ollama: {e}"))?;
    *managed_ollama().lock().unwrap_or_else(|p| p.into_inner()) = Some(child);
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut exited: Option<std::process::ExitStatus> = None;
    while Instant::now() < deadline {
        if ollama_alive(client, base).await {
            return Ok(());
        }
        if exited.is_none() {
            let mut m = managed_ollama().lock().unwrap_or_else(|p| p.into_inner());
            if let Some(Ok(Some(status))) = m.as_mut().map(|c| c.try_wait()) {
                // The Ollama app may already own the port; keep waiting for its server.
                exited = Some(status);
                *m = None;
                drop(m);
                say(progress, "Ollama launch exited; checking whether its app server is starting...");
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    if ollama_alive(client, base).await {
        return Ok(());
    }
    match exited {
        Some(status) => Err(anyhow!("Ollama server exited ({status}); no local server became available within 30 seconds.")),
        None => Err(anyhow!("Ollama did not start within 30 seconds.")),
    }
}

/// After an install or update: restart a server this app started, report one it did not.
async fn after_update(client: &Client, base: &str, progress: &Option<StreamCallback>) -> Result<()> {
    let binary = binary_version().await.and_then(|v| version_tuple(&v));
    let running = server_version(client, base).await.and_then(|v| version_tuple(&v));
    let (Some(binary), Some(running)) = (binary, running) else { return Ok(()) };
    if binary <= running {
        return Ok(());
    }
    let mut managed = managed_ollama().lock().unwrap_or_else(|p| p.into_inner()).take();
    let running_ours = managed.as_mut().map(|c| matches!(c.try_wait(), Ok(None))).unwrap_or(false);
    match managed {
        Some(mut child) if running_ours => {
            say(progress, "Restarting the managed Ollama server to apply the update...");
            let _ = child.kill();
            let _ = child.wait();
            start_ollama_server(client, base, progress).await
        }
        _ => {
            say(
                progress,
                "Ollama was updated, but an existing server is still running the previous version. Restart Ollama to use the update.",
            );
            Ok(())
        }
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

fn auto_update_attempted() -> &'static Mutex<std::collections::HashSet<(String, String)>> {
    static S: OnceLock<Mutex<std::collections::HashSet<(String, String)>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(Default::default()))
}

/// `ollama_settings` (the JSON the Ollama Settings dialog saves): `auto_update` (default on) and
/// `models.<name>` with `options`, `think`, `request`.
pub fn ollama_settings(req: &CompletionRequest) -> Value {
    let mut v = req
        .provider_settings
        .get("ollama_settings")
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    if v.get("auto_update").is_none() {
        v["auto_update"] = json!(true);
    }
    if !v.get("models").map(Value::is_object).unwrap_or(false) {
        v["models"] = json!({});
    }
    v
}

/// Install Ollama when missing (asked first), update it, start its server and pull a missing model.
async fn ensure_ollama(
    client: &Client,
    base: &str,
    model: &str,
    auto_update: bool,
    progress: &Option<StreamCallback>,
) -> Result<()> {
    let _guard = lifecycle_lock().lock().await;
    let local = is_local_ollama(base);
    let installed = (local && ollama_executable().is_some()) || ollama_alive(client, base).await;
    if !installed {
        if !local {
            bail!("No Ollama server answers at {base}.");
        }
        let item = download_confirm::Item {
            label: "Ollama (its official installer from ollama.com)".into(),
            size: 0,
            source: "ollama.com".into(),
        };
        let folder = if cfg!(target_os = "macos") {
            dirs::home_dir().map(|h| h.join("Applications")).unwrap_or_default()
        } else {
            PathBuf::from("the installer's own folder")
        };
        match download_confirm::ask("Ollama install", &format!("ollamapull/{model}"), &[item], &["ollama-install".to_string()], &folder).await {
            Decision::Go => {}
            Decision::GoUnasked(line) => say(progress, line),
            Decision::Declined => bail!("Ollama: the install was declined."),
            Decision::DeclinedEarlier => bail!("Ollama: the install was declined (restart to be asked again)."),
        }
        run_installer(client, progress).await?;
        after_update(client, base, progress).await?;
    } else if local && auto_update {
        let current = match binary_version().await {
            Some(v) => Some(v),
            None => server_version(client, base).await,
        };
        let available = latest_ollama_version(client).await;
        if let (Some(cur), Some(avail)) = (current.clone(), available.clone()) {
            if let (Some(c), Some(a)) = (version_tuple(&cur), version_tuple(&avail)) {
                let fresh = auto_update_attempted().lock().unwrap_or_else(|p| p.into_inner()).insert((cur, avail));
                if a > c && fresh {
                    say(progress, "Updating Ollama to the latest version...");
                    match run_installer(client, progress).await {
                        Ok(()) => after_update(client, base, progress).await?,
                        Err(e) => say(progress, format!("Ollama update failed; using the installed version: {e}")),
                    }
                }
            }
        }
    }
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
        pull_model(client, base, model, progress).await?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Ollama: pulls (the registry, and split GGUF files from Hugging Face)
// ---------------------------------------------------------------------------------------------

async fn pull_registry(client: &Client, base: &str, name: &str, progress: &Option<StreamCallback>) -> Result<()> {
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
    let mut transfer_key = String::new();
    let mut samples: std::collections::VecDeque<(Instant, f64)> = Default::default();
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
            let current = item.get("completed").and_then(Value::as_f64);
            if let (Some(total), Some(current)) = (total, current) {
                if total > 0.0 {
                    status = format!("{status} {:.0}%", current * 100.0 / total);
                    let key = item
                        .get("digest")
                        .and_then(Value::as_str)
                        .or_else(|| item.get("status").and_then(Value::as_str))
                        .unwrap_or("")
                        .to_string();
                    if key != transfer_key || samples.back().map(|s| current < s.1).unwrap_or(false) {
                        samples.clear();
                        transfer_key = key;
                    }
                    let now = Instant::now();
                    samples.push_back((now, current));
                    while samples.len() > 32 {
                        samples.pop_front();
                    }
                    while samples.len() > 2 && now.duration_since(samples[0].0) > Duration::from_secs(8) {
                        samples.pop_front();
                    }
                    if samples.len() >= 2 {
                        let elapsed = now.duration_since(samples[0].0).as_secs_f64();
                        let moved = current - samples[0].1;
                        if elapsed >= 0.25 && moved > 0.0 {
                            let speed = moved / elapsed;
                            status.push_str(&format!(" · {:.1} MB/s · ETA {}", speed / 1e6, pull_eta((total - current) / speed)));
                        }
                    }
                }
            }
            if !status.is_empty() && status != last_status {
                say(progress, format!("{name}: {status}"));
                last_status = status;
            }
            if item.get("status").and_then(Value::as_str) == Some("success") {
                completed = true;
            }
        }
    }
    if !completed {
        return Err(anyhow!("Ollama closed the pull stream before {name} completed."));
    }
    Ok(())
}

/// The quant a GGUF file name carries (`hf_search_core.quant_label`): `Qwen3.5-2B-Q4_K_M.gguf` ->
/// `Q4_K_M` (the last one when a name has several), upper-cased; "" when it names none.
pub fn quant_label(path: &str) -> String {
    let split_re = Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
    let quant_re = Regex::new(
        r"(?i)^(?:UD-)?(?:I?Q[1-8](?:_[A-Za-z0-9]{1,4}){0,3}|TQ[12]_0|PQ\d_\d|BF16|F16|FP16|F32|MXFP4(?:_MOE)?)$",
    )
    .unwrap();
    let base = path.rsplit('/').next().unwrap_or("");
    let mut name = split_re.replace(base, ".gguf").to_string();
    if name.to_ascii_lowercase().ends_with(".gguf") {
        name.truncate(name.len() - 5);
    }
    let chars: Vec<(usize, char)> = name.char_indices().collect();
    let alnum = |i: usize| chars.get(i).map(|(_, c)| c.is_ascii_alphanumeric()).unwrap_or(false);
    let byte_at = |i: usize| chars.get(i).map(|(b, _)| *b).unwrap_or(name.len());
    let mut found = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        if i > 0 && alnum(i - 1) {
            i += 1;
            continue;
        }
        let mut hit = None;
        let mut j = chars.len();
        while j > i {
            if j == chars.len() || !alnum(j) {
                if quant_re.is_match(&name[byte_at(i)..byte_at(j)]) {
                    hit = Some(j);
                    break;
                }
            }
            j -= 1;
        }
        match hit {
            Some(j) => {
                found = name[byte_at(i)..byte_at(j)].to_string();
                i = j;
            }
            None => i += 1,
        }
    }
    found.to_ascii_uppercase()
}

/// A runnable model file (`_is_candidate`): a GGUF that is not a projector, a drafter, an importance
/// matrix or a repacked Q4_0 layout llama.cpp no longer loads.
pub fn is_model_candidate(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or("").to_ascii_lowercase();
    if !name.ends_with(".gguf") {
        return false;
    }
    let drafter = Regex::new(r"(?i)(?:^mtp-|(?:^|[-_.])(?:dflash\d*|drafter)[-_.])").unwrap();
    let repacked = Regex::new(r"(?i)(?:^|[-_.])q4_0_[48]_[48]\.gguf$").unwrap();
    !(name.contains("mmproj") || drafter.is_match(&name) || name.contains("imatrix") || repacked.is_match(&name))
}

#[derive(Debug, Clone, PartialEq)]
pub struct Shard {
    pub name: String,
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

/// The parts of the one `quant` file of a repository listing when it is a split GGUF with every
/// part listed (`_hf_split_file`), else None.
pub fn split_shards(files: &[Value], quant: &str) -> Option<Vec<Shard>> {
    let split_re = Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
    let path_of = |f: &Value| f.get("path").and_then(Value::as_str).unwrap_or("").to_string();
    let q = quant.to_ascii_lowercase();
    let candidates: Vec<&Value> = files
        .iter()
        .filter(|f| f.get("type").and_then(Value::as_str).unwrap_or("file") == "file")
        .filter(|f| is_model_candidate(&path_of(f)))
        .collect();
    let firsts: Vec<&&Value> = candidates
        .iter()
        .filter(|f| {
            let p = path_of(f);
            split_re.captures(&p).map(|c| &c[1] == "00001").unwrap_or(true)
        })
        .filter(|f| quant_label(&path_of(f)).to_ascii_lowercase() == q)
        .collect();
    if firsts.len() != 1 {
        return None;
    }
    let first = path_of(firsts[0]);
    let caps = split_re.captures(&first)?;
    let count: usize = caps[2].parse().ok()?;
    let stem = &first[..caps.get(0)?.start()];
    let mut shards: Vec<Shard> = Vec::new();
    for n in 1..=count {
        let wanted = format!("{stem}-{n:05}-of-{}.gguf", &caps[2]);
        let f = candidates.iter().find(|f| path_of(f).eq_ignore_ascii_case(&wanted))?;
        let lfs = f.get("lfs");
        let sha = lfs.and_then(|l| l.get("oid")).and_then(Value::as_str).unwrap_or("").to_ascii_lowercase();
        let path = path_of(f);
        shards.push(Shard {
            name: path.rsplit('/').next().unwrap_or("").to_string(),
            size: lfs.and_then(|l| l.get("size")).and_then(Value::as_u64).or_else(|| f.get("size").and_then(Value::as_u64)).unwrap_or(0),
            sha256: if sha.len() == 64 && sha.chars().all(|c| c.is_ascii_hexdigit()) { sha } else { String::new() },
            path,
        });
    }
    Some(shards)
}

/// `(commit, parts)` when `name` (`hf.co/<user>/<repo>:<quant>`) is a split GGUF on Hugging Face,
/// which Hugging Face's Ollama registry refuses; None otherwise, and when Hugging Face cannot be
/// asked (Ollama's own pull then decides).
async fn hf_split_file(client: &Client, name: &str) -> Option<(String, String, Vec<Shard>)> {
    let re = Regex::new(r"^hf\.co/([A-Za-z0-9][A-Za-z0-9._-]{0,95})/([A-Za-z0-9][A-Za-z0-9._-]{0,95}):([A-Za-z0-9][A-Za-z0-9._-]{0,63})$").unwrap();
    let c = re.captures(name)?;
    let repo = format!("{}/{}", &c[1], &c[2]);
    let quant = c[3].to_string();
    let info: Value = client
        .get(format!("{HF}/api/models/{repo}/revision/main"))
        .header("Accept", "application/json")
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .await
        .ok()?;
    let commit = info.get("sha").and_then(Value::as_str).unwrap_or("main").to_string();
    let mut url = Some(format!("{HF}/api/models/{repo}/tree/{commit}?recursive=1"));
    let mut files: Vec<Value> = Vec::new();
    let mut pages = 0;
    while let Some(u) = url.take() {
        pages += 1;
        if pages > 20 {
            break;
        }
        let resp = client.get(&u).header("Accept", "application/json").timeout(Duration::from_secs(30)).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        url = resp
            .headers()
            .get("link")
            .and_then(|v| v.to_str().ok())
            .and_then(|l| {
                l.split(',').find(|p| p.contains("rel=\"next\"")).and_then(|p| {
                    let s = p.find('<')? + 1;
                    let e = p.find('>')?;
                    Some(p[s..e].to_string())
                })
            });
        let page: Value = resp.json().await.ok()?;
        files.extend(page.as_array().cloned().unwrap_or_default());
    }
    split_shards(&files, &quant).map(|s| (repo, commit, s))
}

/// Where a split GGUF's parts wait until Ollama has them: beside Ollama's own models.
fn split_folder(repo: &str, quant: &str) -> PathBuf {
    let root = std::env::var("OLLAMA_MODELS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| dirs::home_dir().unwrap_or_default().join(".ollama").join("models"));
    root.join("glossarion-split").join(repo.replace('/', "__")).join(quant)
}

/// Give Ollama the file as blob `sha256:<sha256>` (nothing to do when it has it).
async fn upload_blob(client: &Client, base: &str, path: &Path, sha256: &str, label: &str, progress: &Option<StreamCallback>) -> Result<()> {
    let url = format!("{base}/api/blobs/sha256:{sha256}");
    let head = client
        .head(&url)
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| anyhow!("Could not reach Ollama to add {}: {e}", path.display()))?;
    if head.status().as_u16() == 200 {
        return Ok(());
    }
    let size = std::fs::metadata(path)?.len().max(1);
    let file = std::fs::File::open(path)?;
    let label = label.to_string();
    let progress_c = progress.clone();
    let stream = futures::stream::unfold((Some(file), 0u64, -1i64), move |(file, done, shown)| {
        let label = label.clone();
        let progress_c = progress_c.clone();
        async move {
            let Some(mut file) = file else { return None };
            let read = tokio::task::spawn_blocking(move || {
                use std::io::Read;
                let mut buf = vec![0u8; 1 << 20];
                let n = file.read(&mut buf);
                (file, buf, n)
            })
            .await;
            let (file, mut buf, n) = match read {
                Ok(v) => v,
                Err(e) => return Some((Err(std::io::Error::other(e.to_string())), (None, done, shown))),
            };
            match n {
                Ok(0) => None,
                Ok(n) => {
                    buf.truncate(n);
                    let done = done + n as u64;
                    let pct = (done * 100 / size) as i64;
                    let mut shown = shown;
                    if pct != shown && pct % 5 == 0 {
                        shown = pct;
                        say(&progress_c, format!("{label} {pct}%"));
                    }
                    Some((Ok(buf), (Some(file), done, shown)))
                }
                Err(e) => Some((Err(e), (None, done, shown))),
            }
        }
    });
    let resp = client
        .post(&url)
        .body(reqwest::Body::wrap_stream(stream))
        .send()
        .await
        .map_err(|e| anyhow!("Could not copy {} into Ollama: {e}", path.display()))?;
    if !matches!(resp.status().as_u16(), 200 | 201) {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        bail!("Ollama blob upload failed: HTTP {status} {}", text.chars().take(300).collect::<String>());
    }
    Ok(())
}

/// `/api/create` the model `name` from blobs (`{file name: "sha256:..."}`).
async fn create_model(client: &Client, base: &str, name: &str, files: &Map<String, Value>, progress: &Option<StreamCallback>) -> Result<()> {
    say(progress, format!("{name}: adding the model to Ollama..."));
    let resp = client
        .post(format!("{base}/api/create"))
        .json(&json!({"model": name, "files": files, "stream": true}))
        .send()
        .await
        .map_err(|e| anyhow!("Could not add {name} to Ollama: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        bail!("Ollama model create failed: HTTP {status} {}", text.chars().take(300).collect::<String>());
    }
    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut completed = false;
    while let Some(chunk) = stream.next().await {
        buf.push_str(&String::from_utf8_lossy(&chunk?));
        while let Some(nl) = buf.find('\n') {
            let line: String = buf.drain(..=nl).collect();
            let Ok(item) = serde_json::from_str::<Value>(line.trim()) else { continue };
            if let Some(err) = item.get("error").and_then(Value::as_str) {
                bail!("Ollama could not create {name}: {err}");
            }
            if item.get("status").and_then(Value::as_str) == Some("success") {
                completed = true;
            }
        }
    }
    if !completed {
        bail!("Ollama stopped before {name} was created.");
    }
    Ok(())
}

/// A split GGUF: download its parts from Hugging Face (resumable, SHA-256 checked), give them to
/// Ollama and create `name` from them. An Ollama that refuses split files gets them joined first.
async fn pull_split(client: &Client, base: &str, name: &str, repo: &str, commit: &str, shards: &[Shard], progress: &Option<StreamCallback>) -> Result<()> {
    if shards.iter().any(|s| s.sha256.is_empty()) {
        bail!("Hugging Face lists no checksum for a part of {name}, so it cannot be checked");
    }
    let quant = name.split_once(':').map(|(_, q)| q).unwrap_or("");
    let folder = split_folder(repo, quant);
    let total: u64 = shards.iter().map(|s| s.size).sum();
    say(
        progress,
        format!(
            "{name}: split into {} files ({}); Glossarion downloads them for Ollama",
            shards.len(),
            download_confirm::size_text(total)
        ),
    );
    let mut paths: Vec<PathBuf> = Vec::new();
    for (index, shard) in shards.iter().enumerate() {
        let target = folder.join(&shard.name);
        let ok = std::fs::metadata(&target).map(|m| m.len() == shard.size).unwrap_or(false);
        if !ok {
            let item = Download {
                label: format!("{name}: part {}/{}", index + 1, shards.len()),
                url: format!("{HF}/{repo}/resolve/{commit}/{}", shard.path),
                size: shard.size,
                source: "Hugging Face".into(),
                target: target.clone(),
                sha256: shard.sha256.clone(),
                binary: false,
            };
            download_file(client, &item, progress).await.map_err(|e| anyhow!("Could not download {}: {e}", shard.name))?;
        }
        paths.push(target);
    }
    for (index, (shard, path)) in shards.iter().zip(paths.iter()).enumerate() {
        upload_blob(
            client,
            base,
            path,
            &shard.sha256,
            &format!("{name}: copying part {}/{} into Ollama", index + 1, shards.len()),
            progress,
        )
        .await?;
    }
    let files: Map<String, Value> = shards.iter().map(|s| (s.name.clone(), json!(format!("sha256:{}", s.sha256)))).collect();
    if let Err(e) = create_model(client, base, name, &files, progress).await {
        say(progress, format!("{name}: this Ollama does not take split files ({e}); joining them into one..."));
        let split_re = Regex::new(r"(?i)-\d{5}-of-\d{5}\.gguf$").unwrap();
        let merged = folder.join(split_re.replace(&shards[0].name, ".gguf").to_string());
        let parts = paths.clone();
        let merged_c = merged.clone();
        let digest = tokio::task::spawn_blocking(move || -> Result<String> {
            crate::gguf::merge(&parts, &merged_c, &|| false)?;
            sha256_file(&merged_c)
        })
        .await?
        .map_err(|e| anyhow!("Could not join the parts of {name}: {e}"))?;
        upload_blob(client, base, &merged, &digest, &format!("{name}: copying the joined file into Ollama"), progress).await?;
        let file_name = merged.file_name().and_then(|n| n.to_str()).unwrap_or("model.gguf").to_string();
        let mut one = Map::new();
        one.insert(file_name, json!(format!("sha256:{digest}")));
        create_model(client, base, name, &one, progress).await?;
    }
    let _ = std::fs::remove_dir_all(&folder); // Ollama keeps its own copy
    Ok(())
}

async fn pull_model(client: &Client, base: &str, name: &str, progress: &Option<StreamCallback>) -> Result<()> {
    if let Some((repo, commit, shards)) = hf_split_file(client, name).await {
        return pull_split(client, base, name, &repo, &commit, &shards, progress).await;
    }
    pull_registry(client, base, name, progress).await
}

// ---------------------------------------------------------------------------------------------
// Ollama: "Block other scripts" on the llama-server that ships with Ollama
// ---------------------------------------------------------------------------------------------

/// Builds the banned token ids from a vocabulary: `(tokens, scripts, allow_kaomoji, exempt chars)`.
/// The engine registers its script ban here (`glossarion-translator`'s `script_ban`).
pub type TokenBanBuilder = fn(&[String], &[String], bool, &str) -> Vec<u64>;

static BAN_BUILDER: OnceLock<TokenBanBuilder> = OnceLock::new();

pub fn set_token_ban_builder(builder: TokenBanBuilder) {
    let _ = BAN_BUILDER.set(builder);
}

/// Ollama options that are this request's sampling parameters, under the same names in llama-server.
const LLAMA_REQUEST_OPTIONS: &[&str] = &[
    "temperature", "top_k", "top_p", "min_p", "typical_p", "repeat_last_n", "repeat_penalty",
    "presence_penalty", "frequency_penalty", "seed", "stop", "mirostat", "mirostat_tau", "mirostat_eta", "tfs_z",
];
/// Ollama options set when the model loads -> llama-server's flag.
const LLAMA_LOAD_OPTIONS: &[(&str, &str)] = &[("num_gpu", "-ngl"), ("num_thread", "-t"), ("num_batch", "-b")];
const LLAMA_FALLBACK_CONTEXT: u64 = 32768;
const LLAMA_IDLE_SECONDS: u64 = 300;
const LLAMA_START_SECONDS: u64 = 300;

fn llama_server_executable() -> Option<PathBuf> {
    let exe = ollama_executable()?;
    let folder = std::fs::canonicalize(&exe).ok()?.parent()?.to_path_buf();
    let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    let mut candidates = vec![folder.join("lib").join("ollama").join(name)];
    if let Some(parent) = folder.parent() {
        candidates.push(parent.join("lib").join("ollama").join(name));
    }
    candidates.push(folder.join(name));
    candidates.into_iter().find(|p| p.is_file())
}

/// The environment that gives llama-server a GPU: Ollama keeps each backend in its own folder; the
/// first that lists a device wins (none: the CPU).
fn llama_backend_env(server: &Path) -> Vec<(String, String)> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Vec<(String, String)>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(hit) = cache.lock().unwrap_or_else(|p| p.into_inner()).get(server) {
        return hit.clone();
    }
    let folder = server.parent().map(Path::to_path_buf).unwrap_or_default();
    let device = Regex::new(r"(?m)^\s*\w+\d+:").unwrap();
    let mut chosen = Vec::new();
    for variant in ["cuda_v13", "cuda_v12", "rocm_v7_1", "vulkan"] {
        let dir = folder.join(variant);
        let mut libs: Vec<PathBuf> = std::fs::read_dir(&dir)
            .map(|rd| {
                rd.flatten()
                    .map(|e| e.path())
                    .filter(|p| p.file_name().and_then(|n| n.to_str()).map(|n| n.contains("ggml-")).unwrap_or(false))
                    .collect()
            })
            .unwrap_or_default();
        libs.sort();
        let Some(lib) = libs.first() else { continue };
        let path = std::env::join_paths(
            [dir.clone(), folder.clone()]
                .into_iter()
                .chain(std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default()),
        )
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
        let env = vec![("GGML_BACKEND_PATH".to_string(), lib.to_string_lossy().to_string()), ("PATH".to_string(), path)];
        let mut cmd = std::process::Command::new(server);
        cmd.arg("--list-devices").envs(env.iter().map(|(k, v)| (k.clone(), v.clone())));
        hidden(&mut cmd);
        if let Ok(out) = cmd.output() {
            let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            if device.is_match(&text) {
                chosen = env;
                break;
            }
        }
    }
    cache.lock().unwrap_or_else(|p| p.into_inner()).insert(server.to_path_buf(), chosen.clone());
    chosen
}

/// The `FROM` files of Ollama's Modelfile of a model: (model file, vision projector or None).
pub fn modelfile_files(modelfile: &str) -> Vec<String> {
    modelfile
        .lines()
        .filter_map(|l| l.strip_prefix("FROM "))
        .map(|p| p.trim().to_string())
        .collect()
}

async fn model_files(client: &Client, base: &str, name: &str) -> Result<(PathBuf, Option<PathBuf>)> {
    let shown: Value = client
        .post(format!("{base}/api/show"))
        .json(&json!({"model": name}))
        .timeout(Duration::from_secs(30))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let files: Vec<PathBuf> = modelfile_files(shown.get("modelfile").and_then(Value::as_str).unwrap_or(""))
        .into_iter()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .collect();
    let first = files.first().cloned().ok_or_else(|| anyhow!("Ollama does not list a model file for {name}."))?;
    Ok((first, files.get(1).cloned()))
}

struct BanServer {
    child: std::process::Child,
    url: String,
    key: (PathBuf, Vec<String>),
    ready: bool,
    started: Instant,
}

fn ban_server() -> &'static tokio::sync::Mutex<Option<BanServer>> {
    static S: OnceLock<tokio::sync::Mutex<Option<BanServer>>> = OnceLock::new();
    S.get_or_init(|| tokio::sync::Mutex::new(None))
}

fn ban_contexts() -> &'static Mutex<HashMap<String, u64>> {
    static S: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// Stop the llama-server of "Block other scripts" (its GPU memory is Ollama's again).
pub async fn stop_ban_server() {
    if let Some(mut s) = ban_server().lock().await.take() {
        let _ = s.child.kill();
        let _ = s.child.wait();
    }
}

/// The context size Ollama loads `name` with (it picks by the GPU's memory): loaded once to ask it.
async fn ollama_context(client: &Client, base: &str, name: &str, progress: &Option<StreamCallback>) -> u64 {
    if let Some(c) = ban_contexts().lock().unwrap_or_else(|p| p.into_inner()).get(name) {
        return *c;
    }
    say(progress, format!("Loading {name}; requests are sent once Ollama has it in memory."));
    let _ = client
        .post(format!("{base}/api/generate"))
        .json(&json!({"model": name, "stream": false}))
        .send()
        .await;
    let mut context = 0u64;
    if let Ok(r) = client.get(format!("{base}/api/ps")).timeout(Duration::from_secs(10)).send().await {
        if let Ok(v) = r.json::<Value>().await {
            for m in v.get("models").and_then(Value::as_array).into_iter().flatten() {
                if m.get("name").and_then(Value::as_str) == Some(name) {
                    context = m.get("context_length").and_then(Value::as_u64).unwrap_or(0);
                }
            }
        }
    }
    let context = if context == 0 { LLAMA_FALLBACK_CONTEXT } else { context };
    ban_contexts().lock().unwrap_or_else(|p| p.into_inner()).insert(name.to_string(), context);
    context
}

/// The llama-server arguments for the load settings of a request.
pub fn ban_server_args(context: u64, options: &Map<String, Value>, projector: Option<&Path>) -> Vec<String> {
    let mut args = vec!["-c".to_string(), context.to_string()];
    for (option, flag) in LLAMA_LOAD_OPTIONS {
        if let Some(v) = options.get(*option).filter(|v| !v.is_null()) {
            args.push(flag.to_string());
            args.push(match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            });
        }
    }
    if let Some(p) = projector {
        args.push("--mmproj".into());
        args.push(p.to_string_lossy().to_string());
    }
    args
}

/// (llama-server's URL, model file): the one running with these load settings, else a new one.
/// Ollama's copy of the model is unloaded first, or the GPU would hold it twice.
async fn start_ban_server(
    client: &Client,
    base: &str,
    name: &str,
    options: &Map<String, Value>,
    vision: bool,
    progress: &Option<StreamCallback>,
) -> Result<(String, PathBuf)> {
    let exe = llama_server_executable().ok_or_else(|| {
        anyhow!(
            "Block other scripts needs the llama-server of a current Ollama, and this install has none. Update Ollama, \
             or turn the toggle off in Ollama Settings."
        )
    })?;
    let (model_file, projector) = model_files(client, base, name).await?;
    let mut guard = ban_server().lock().await;
    let context = match options.get("num_ctx").and_then(Value::as_u64).filter(|n| *n > 0) {
        Some(n) => n,
        None => ollama_context(client, base, name, progress).await,
    };
    let args = ban_server_args(context, options, if vision { projector.as_deref() } else { None });
    let key = (model_file.clone(), args.clone());
    let reuse = match guard.as_mut() {
        Some(s) => s.key == key && matches!(s.child.try_wait(), Ok(None)),
        None => false,
    };
    if !reuse {
        if let Some(mut old) = guard.take() {
            let _ = old.child.kill();
            let _ = old.child.wait();
        }
        let _ = client
            .post(format!("{base}/api/generate"))
            .json(&json!({"model": name, "keep_alive": 0}))
            .timeout(Duration::from_secs(60))
            .send()
            .await;
        let port = any_free_port()?;
        say(progress, format!("Starting llama-server for {name} (Block other scripts)..."));
        let exe_c = exe.clone();
        let env = tokio::task::spawn_blocking(move || llama_backend_env(&exe_c)).await.unwrap_or_default();
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("--model")
            .arg(&model_file)
            .args(["--port", &port.to_string(), "--host", "127.0.0.1", "--no-webui", "--offline", "-np", "1"])
            .args(["--sleep-idle-seconds", &LLAMA_IDLE_SECONDS.to_string()])
            .args(&args)
            .envs(env)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        hidden(&mut cmd);
        let child = cmd.spawn().map_err(|e| anyhow!("Could not start llama-server: {e}"))?;
        *guard = Some(BanServer {
            child,
            url: format!("http://127.0.0.1:{port}"),
            key,
            ready: false,
            started: Instant::now(),
        });
    }
    let waited = match guard.as_mut() {
        Some(server) => await_ban_server(client, server, name, progress).await,
        None => Err(anyhow!("llama-server is not running.")),
    };
    if let Err(e) = waited {
        if let Some(mut s) = guard.take() {
            let _ = s.child.kill();
            let _ = s.child.wait();
        }
        return Err(e);
    }
    Ok((guard.as_ref().map(|s| s.url.clone()).unwrap_or_default(), model_file))
}

async fn await_ban_server(client: &Client, server: &mut BanServer, name: &str, progress: &Option<StreamCallback>) -> Result<()> {
    if server.ready {
        return Ok(());
    }
    let mut reported = Instant::now();
    while server.started.elapsed() < Duration::from_secs(LLAMA_START_SECONDS) {
        if let Ok(Some(status)) = server.child.try_wait() {
            bail!("llama-server stopped while loading {name} (exit code {status}).");
        }
        if let Ok(r) = client.get(format!("{}/health", server.url)).timeout(Duration::from_secs(2)).send().await {
            if r.status().is_success() {
                server.ready = true;
                return Ok(());
            }
        }
        if reported.elapsed() >= Duration::from_secs(15) {
            reported = Instant::now();
            say(progress, format!("Still loading {name} ({}s).", server.started.elapsed().as_secs()));
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    bail!("llama-server did not load {name} in {LLAMA_START_SECONDS} seconds.")
}

fn ban_bias_cache() -> &'static Mutex<HashMap<(PathBuf, Vec<String>, bool, String), Vec<u64>>> {
    static S: OnceLock<Mutex<HashMap<(PathBuf, Vec<String>, bool, String), Vec<u64>>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

fn vocab_cache() -> &'static Mutex<HashMap<PathBuf, std::sync::Arc<Vec<String>>>> {
    static S: OnceLock<Mutex<HashMap<PathBuf, std::sync::Arc<Vec<String>>>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// llama-server's `logit_bias` that forbids the banned tokens: `{"<id>": false}`.
async fn token_ban_bias(model_file: &Path, scripts: &[String], allow_kaomoji: bool, exempt: &str) -> Result<Map<String, Value>> {
    let builder = *BAN_BUILDER.get().ok_or_else(|| anyhow!("Block other scripts is not available in this build."))?;
    let key = (model_file.to_path_buf(), scripts.to_vec(), allow_kaomoji, exempt.to_string());
    let cached = ban_bias_cache().lock().unwrap_or_else(|p| p.into_inner()).get(&key).cloned();
    let ids = match cached {
        Some(ids) => ids,
        None => {
            let file = model_file.to_path_buf();
            let vocab = vocab_cache().lock().unwrap_or_else(|p| p.into_inner()).get(&file).cloned();
            let vocab = match vocab {
                Some(v) => v,
                None => {
                    let f = file.clone();
                    let v = std::sync::Arc::new(tokio::task::spawn_blocking(move || crate::gguf::tokens(&f)).await??);
                    vocab_cache().lock().unwrap_or_else(|p| p.into_inner()).insert(file, v.clone());
                    v
                }
            };
            let scripts_c = scripts.to_vec();
            let exempt_c = exempt.to_string();
            let ids = tokio::task::spawn_blocking(move || builder(&vocab, &scripts_c, allow_kaomoji, &exempt_c)).await?;
            ban_bias_cache().lock().unwrap_or_else(|p| p.into_inner()).insert(key, ids.clone());
            ids
        }
    };
    Ok(ids.into_iter().map(|id| (id.to_string(), Value::Bool(false))).collect())
}

/// The scripts a request bans (`ollama_ban_scripts`, set by the engine's script ban), with the
/// characters still allowed and the kaomoji switch.
pub fn requested_ban(req: &CompletionRequest) -> Option<(Vec<String>, String, bool)> {
    let scripts: Vec<String> = req
        .provider_settings
        .get("ollama_ban_scripts")
        .map(|s| s.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect())
        .unwrap_or_default();
    if scripts.is_empty() {
        return None;
    }
    let exempt = req.provider_settings.get("ollama_ban_exempt").cloned().unwrap_or_default();
    let kaomoji = req.provider_settings.get("ollama_ban_allow_kaomoji").map(|v| v == "1").unwrap_or(false);
    Some((scripts, exempt, kaomoji))
}

/// The llama-server chat request fields of the model's Ollama Settings (`_token_ban_request`).
pub fn ban_request_fields(model_settings: &Value) -> Map<String, Value> {
    let options = model_settings.get("options").and_then(Value::as_object).cloned().unwrap_or_default();
    let mut extra = Map::new();
    for key in LLAMA_REQUEST_OPTIONS {
        if let Some(v) = options.get(*key).filter(|v| !v.is_null()) {
            extra.insert(key.to_string(), v.clone());
        }
    }
    if let Some(v) = options.get("num_predict").filter(|v| !v.is_null()) {
        extra.insert("max_tokens".into(), v.clone());
    }
    // Off unless Ollama Settings asks for it: with thinking on under the ban small models spent
    // every token thinking and never answered.
    let think = model_settings.get("think");
    let enable = matches!(think, Some(v) if !v.is_null() && *v != Value::Bool(false));
    extra.insert("chat_template_kwargs".into(), json!({"enable_thinking": enable}));
    match model_settings.get("format") {
        Some(Value::Object(schema)) => {
            extra.insert("json_schema".into(), Value::Object(schema.clone()));
        }
        Some(Value::String(s)) if s == "json" => {
            extra.insert("response_format".into(), json!({"type": "json_object"}));
        }
        _ => {}
    }
    extra
}

// ---------------------------------------------------------------------------------------------
// KoboldCpp
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KoboldKind {
    Tts,
    Image,
    /// transcription (Whisper)
    Stt,
}

impl KoboldKind {
    /// `_KIND_NAMES`
    fn name(self) -> &'static str {
        match self {
            KoboldKind::Tts => "Voice",
            KoboldKind::Image => "Image",
            KoboldKind::Stt => "Transcription",
        }
    }
}

/// A Whisper model of whisper.cpp, pinned by size and SHA-256 (`koboldpull.STT_MODELS`).
#[derive(Debug, Clone, Copy)]
pub struct WhisperModel {
    pub name: &'static str,
    pub file: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub const STT_REPO: &str = "ggerganov/whisper.cpp";
pub const STT_MODELS: &[WhisperModel] = &[
    WhisperModel {
        name: "whisper-large-v3-turbo",
        file: "ggml-large-v3-turbo-q5_0.bin",
        size: 574_041_195,
        sha256: "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2",
    },
    WhisperModel {
        name: "whisper-large-v3",
        file: "ggml-large-v3-q5_0.bin",
        size: 1_081_140_203,
        sha256: "d75795ecff3f83b5faa89d1900604ad8c780abd5739fae406de19f23ecd98ad1",
    },
    WhisperModel {
        name: "whisper-medium",
        file: "ggml-medium-q5_0.bin",
        size: 539_212_467,
        sha256: "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f",
    },
    WhisperModel {
        name: "whisper-small",
        file: "ggml-small-q5_1.bin",
        size: 190_085_487,
        sha256: "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb",
    },
    WhisperModel {
        name: "whisper-base",
        file: "ggml-base-q5_1.bin",
        size: 59_707_625,
        sha256: "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898",
    },
    WhisperModel {
        name: "whisper-tiny",
        file: "ggml-tiny-q5_1.bin",
        size: 32_152_673,
        sha256: "818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7",
    },
];
/// The first KoboldCpp that gives Whisper's segment times (1.126.2 answers with the text alone).
pub const STT_VERSION: &[u32] = &[1, 127];

/// `(repo, file, quant)` of a `koboldpull/` model; one of `file` / `quant` is empty.
pub fn parse_kobold_model(model: &str) -> Result<(String, String, String)> {
    let text = model.trim();
    let text = if text.to_ascii_lowercase().starts_with(KOBOLD_PREFIX) { &text[KOBOLD_PREFIX.len()..] } else { text };
    if let Some(whisper) = STT_MODELS.iter().find(|m| m.name.eq_ignore_ascii_case(text)) {
        return Ok((STT_REPO.into(), whisper.file.into(), String::new()));
    }
    let re = Regex::new(
        r"(?i)^(?:hf\.co/|huggingface\.co/)?([A-Za-z0-9][A-Za-z0-9._-]{0,95})/([A-Za-z0-9][A-Za-z0-9._-]{0,95})(?:/(.+\.(?:gguf|safetensors|bin))|:([A-Za-z0-9][A-Za-z0-9._-]{0,63}))$",
    )
    .unwrap();
    let caps = re.captures(text).filter(|c| !c.get(3).map(|m| m.as_str().contains("..")).unwrap_or(false));
    let Some(caps) = caps else {
        return Err(anyhow!(
            "'{KOBOLD_PREFIX}{text}' is not a KoboldCpp model name. Use {KOBOLD_PREFIX}hf.co/<user>/<repo>/<file.gguf> or \
             {KOBOLD_PREFIX}hf.co/<user>/<repo>:<QUANT> (Search Hugging Face's \"Use with KoboldCpp\" fills it in)."
        ));
    };
    Ok((
        format!("{}/{}", &caps[1], &caps[2]),
        caps.get(3).map(|m| m.as_str().to_string()).unwrap_or_default(),
        caps.get(4).map(|m| m.as_str().to_string()).unwrap_or_default(),
    ))
}

/// `(repo, file, flag)` of the file a voice model needs beside it (`companion_for`), or None.
pub fn companion_for(file: &str) -> Option<(&'static str, &'static str, &'static str)> {
    let name = file.rsplit('/').next().unwrap_or(file);
    let lower = name.to_ascii_lowercase();
    let qwen = Regex::new(r"(?i)qwen3[-_]?tts").unwrap();
    let candidates: [(bool, &'static str, &'static str, &'static str); 2] = [
        (
            qwen.find(name).map(|m| !lower[m.end()..].contains("tokenizer")).unwrap_or(false),
            "koboldcpp/tts",
            "qwen3-tts-tokenizer-q8_0.gguf",
            "--ttswavtokenizer",
        ),
        (lower.contains("outetts"), "koboldcpp/tts", "WavTokenizer-Large-75-Q4_0.gguf", "--ttswavtokenizer"),
    ];
    candidates
        .into_iter()
        .find(|(hit, _, companion, _)| *hit && lower != companion.to_ascii_lowercase())
        .map(|(_, repo, companion, flag)| (repo, companion, flag))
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

/// `<data dir>/koboldcpp`.
pub fn kobold_root(data_dir: &Path) -> PathBuf {
    data_dir.join("koboldcpp")
}

/// `[1, 127]` of `.../bin/v1.127/koboldcpp.exe`; empty for a folder that names no version.
fn kobold_version(binary: &Path) -> Vec<u32> {
    let folder = binary.parent().and_then(Path::file_name).and_then(|n| n.to_str()).unwrap_or("");
    folder.split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse().ok()).collect()
}

/// The newest downloaded KoboldCpp of the build `asset`, at least version `oldest`.
fn installed_kobold_binary(root: &Path, asset: &str, oldest: &[u32]) -> Option<PathBuf> {
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(root.join("bin")).ok()?.flatten() {
        let candidate = entry.path().join(asset);
        if let Ok(meta) = std::fs::metadata(&candidate) {
            if meta.is_file() && kobold_version(&candidate).as_slice() >= oldest {
                found.push((meta.modified().unwrap_or(std::time::UNIX_EPOCH), candidate));
            }
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0));
    found.into_iter().next().map(|(_, p)| p)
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
                    && split_re.captures(&p).map(|c| &c[1] == "00001").unwrap_or(true)
            })
            .cloned()
            .collect();
        if firsts.is_empty() {
            return Err(anyhow!("KoboldCpp: {repo} has no {quant} GGUF file."));
        }
        if firsts.len() > 1 {
            let names: Vec<String> = firsts.iter().map(path_of).collect();
            return Err(anyhow!("KoboldCpp: several {quant} files in {repo} ({}); name the file instead.", names.join(", ")));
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
        sha256: lfs.and_then(|l| l.get("oid")).and_then(Value::as_str).unwrap_or("").to_string(),
        binary: false,
    }
}

async fn hf_tree(client: &Client, repo: &str) -> Result<Vec<Value>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Vec<Value>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(hit) = cache.lock().unwrap_or_else(|p| p.into_inner()).get(repo) {
        return Ok(hit.clone());
    }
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
    cache.lock().unwrap_or_else(|p| p.into_inner()).insert(repo.to_string(), files.clone());
    Ok(files)
}

/// One model a KoboldCpp serves: the model file and the companion (flag, file) a voice model needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KoboldLoad {
    pub model: PathBuf,
    pub companion: Option<(String, PathBuf)>,
}

/// What a model needs (`plan`): the files already downloaded are not asked for again (and need no
/// network).
#[derive(Debug, Clone)]
pub struct KoboldPlan {
    pub load: KoboldLoad,
    pub downloads: Vec<Download>,
}

async fn kobold_plan(client: &Client, root: &Path, model: &str, kind: KoboldKind) -> Result<KoboldPlan> {
    let (repo, file, quant) = parse_kobold_model(model)?;
    let split_re = Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
    let companion = if !file.is_empty() && kind == KoboldKind::Tts { companion_for(&file) } else { None };
    if !file.is_empty() {
        let local = model_target(root, &repo, &file);
        let companion_ok = companion.map(|(r, f, _)| model_target(root, r, f).is_file()).unwrap_or(true);
        if local.is_file() && !split_re.is_match(&file) && companion_ok {
            return Ok(KoboldPlan {
                load: KoboldLoad {
                    model: local,
                    companion: companion.map(|(r, f, flag)| (flag.to_string(), model_target(root, r, f))),
                },
                downloads: Vec::new(),
            });
        }
    }
    let entries = match STT_MODELS.iter().find(|m| repo == STT_REPO && m.file == file) {
        Some(m) => vec![json!({"path": m.file, "size": m.size, "lfs": {"oid": m.sha256}})],
        None => pick_model_files(&hf_tree(client, &repo).await?, &repo, &file, &quant)?,
    };
    let mut items: Vec<Download> = entries.iter().map(|e| download_item(root, &repo, e)).collect();
    let first_path = entries[0].get("path").and_then(Value::as_str).unwrap_or("").to_string();
    let companion = if kind == KoboldKind::Tts { companion_for(&first_path) } else { None };
    let mut companion_out = None;
    if let Some((c_repo, c_file, flag)) = companion {
        let tree = hf_tree(client, c_repo).await?;
        let entry = tree
            .iter()
            .find(|e| e.get("path").and_then(Value::as_str) == Some(c_file))
            .ok_or_else(|| anyhow!("KoboldCpp: the companion file {c_repo}/{c_file} is missing on Hugging Face."))?;
        items.push(download_item(root, c_repo, entry));
        companion_out = Some((flag.to_string(), model_target(root, c_repo, c_file)));
    }
    let model_path = items[0].target.clone();
    Ok(KoboldPlan {
        load: KoboldLoad { model: model_path, companion: companion_out },
        downloads: items.into_iter().filter(|i| !i.target.is_file()).collect(),
    })
}

async fn kobold_binary_item(client: &Client, root: &Path, asset: &str, oldest: &[u32]) -> Result<Option<Download>> {
    if installed_kobold_binary(root, asset, oldest).is_some() {
        return Ok(None);
    }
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
    let safe_tag: String = tag.chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).collect();
    Ok(Some(Download {
        label: format!("KoboldCpp {tag} ({asset})"),
        url: found.get("browser_download_url").and_then(Value::as_str).unwrap_or("").to_string(),
        size: found.get("size").and_then(Value::as_u64).unwrap_or(0),
        source: "GitHub, LostRuins/koboldcpp".into(),
        target: root.join("bin").join(safe_tag).join(asset),
        sha256: digest.strip_prefix("sha256:").unwrap_or("").to_string(),
        binary: true,
    }))
}

/// What one KoboldCpp serves: a voice model, an image model and / or a Whisper model.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KoboldConfig {
    pub tts: Option<KoboldLoad>,
    pub image: Option<KoboldLoad>,
    pub stt: Option<KoboldLoad>,
}

impl KoboldConfig {
    fn get(&self, kind: KoboldKind) -> Option<&KoboldLoad> {
        match kind {
            KoboldKind::Tts => self.tts.as_ref(),
            KoboldKind::Image => self.image.as_ref(),
            KoboldKind::Stt => self.stt.as_ref(),
        }
    }

    fn set(&mut self, kind: KoboldKind, load: KoboldLoad) {
        match kind {
            KoboldKind::Tts => self.tts = Some(load),
            KoboldKind::Image => self.image = Some(load),
            KoboldKind::Stt => self.stt = Some(load),
        }
    }
}

/// The KoboldCpp command line (`_command`): `cuda` for the CUDA builds, `voices` for `--ttsdir`.
pub fn kobold_command(binary: &Path, config: &KoboldConfig, port: u16, voices: Option<&Path>, macos: bool) -> Vec<String> {
    let mut command: Vec<String> = vec![
        binary.to_string_lossy().to_string(),
        "--skiplauncher".into(),
        "--quiet".into(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
    ];
    let name = binary.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let cuda = matches!(name, "koboldcpp.exe" | "koboldcpp-linux-x64");
    if cuda {
        command.extend(["--usecuda".into(), "--gpulayers".into(), "99".into()]);
    }
    if let Some(tts) = &config.tts {
        command.push("--ttsmodel".into());
        command.push(tts.model.to_string_lossy().to_string());
        if let Some((flag, path)) = &tts.companion {
            command.push(flag.clone());
            command.push(path.to_string_lossy().to_string());
        }
        if cuda || macos {
            command.push("--ttsgpu".into());
        }
        if let Some(v) = voices {
            command.push("--ttsdir".into());
            command.push(v.to_string_lossy().to_string());
        }
    }
    if let Some(image) = &config.image {
        command.push("--sdmodel".into());
        command.push(image.model.to_string_lossy().to_string());
    }
    if let Some(stt) = &config.stt {
        command.push("--transcribemodel".into());
        command.push(stt.model.to_string_lossy().to_string());
    }
    command
}

struct KoboldState {
    child: Option<std::process::Child>,
    config: KoboldConfig,
    port: u16,
    binary: PathBuf,
}

fn kobold_state() -> &'static Mutex<KoboldState> {
    static STATE: OnceLock<Mutex<KoboldState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(KoboldState { child: None, config: KoboldConfig::default(), port: 0, binary: PathBuf::new() }))
}

/// Stop the KoboldCpp the app started (also its launcher's child: the bundle outlives a plain kill)
/// and the llama-server of "Block other scripts".
pub fn stop_managed_servers() -> bool {
    if let Ok(mut guard) = ban_server().try_lock() {
        if let Some(mut s) = guard.take() {
            let _ = s.child.kill();
            let _ = s.child.wait();
        }
    }
    let mut st = kobold_state().lock().unwrap_or_else(|p| p.into_inner());
    st.config = KoboldConfig::default();
    let Some(mut child) = st.child.take() else {
        return false;
    };
    kill_tree(&mut child);
    true
}

/// Stop KoboldCpp when it serves a Whisper model: after Stop it would go on with a part nobody waits for.
pub fn stop_transcription_server() {
    if remote_kobold().is_none() && kobold_alive().is_some_and(|(_, config, _)| config.stt.is_some()) {
        stop_managed_servers();
    }
}

fn kobold_alive() -> Option<(u16, KoboldConfig, PathBuf)> {
    let mut st = kobold_state().lock().unwrap_or_else(|p| p.into_inner());
    let exited = match st.child.as_mut() {
        Some(c) => matches!(c.try_wait(), Ok(Some(_))),
        None => return None,
    };
    if exited {
        st.child = None;
        st.config = KoboldConfig::default();
        return None;
    }
    Some((st.port, st.config.clone(), st.binary.clone()))
}

fn log_tail(path: &Path, lines: usize) -> String {
    std::fs::read_to_string(path)
        .map(|t| {
            let all: Vec<&str> = t.lines().collect();
            all[all.len().saturating_sub(lines)..].join("\n")
        })
        .unwrap_or_default()
}

/// The bundled Halgakos reference clip, the voice KoboldCpp's cloning models speak in.
const HALGAKOS_CLIP: &[u8] = include_bytes!("../assets/halgakos.wav");

/// The folder of voices KoboldCpp can clone (`--ttsdir`, `_voice_dir`): the Halgakos clip.
pub fn voice_dir(root: &Path) -> Option<PathBuf> {
    let dir = root.join("voices");
    let clip = dir.join("halgakos.wav");
    let current = std::fs::metadata(&clip).map(|m| m.len() == HALGAKOS_CLIP.len() as u64).unwrap_or(false);
    if !current {
        std::fs::create_dir_all(&dir).ok()?;
        std::fs::write(&clip, HALGAKOS_CLIP).ok()?;
    }
    Some(dir)
}

fn remote_kobold() -> Option<String> {
    std::env::var("KOBOLDPULL_BASE_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

/// Download what the plan needs (asked first), and serve `load` as the `kind` model; the other kinds stay
/// loaded unless this one needs another build. `build`: the KoboldCpp build and its oldest version (None:
/// any version of this computer's). Returns the server's base URL.
async fn kobold_serve(
    client: &Client,
    root: &Path,
    kind: KoboldKind,
    plan: KoboldPlan,
    what: &str,
    build: Option<(&str, &[u32])>,
    progress: &Option<StreamCallback>,
) -> Result<String> {
    let (asset, oldest) = match build {
        Some(b) => b,
        None => (this_kobold_asset(nvidia_present())?, &[][..]),
    };
    let mut downloads = plan.downloads;
    if let Some(binary) = kobold_binary_item(client, root, asset, oldest).await? {
        downloads.insert(0, binary);
    }
    if !downloads.is_empty() {
        let items: Vec<download_confirm::Item> = downloads.iter().map(Download::confirm_item).collect();
        let targets: Vec<String> = downloads.iter().map(|d| d.target.to_string_lossy().to_string()).collect();
        match download_confirm::ask("KoboldCpp download", what, &items, &targets, root).await {
            Decision::Go => {}
            Decision::GoUnasked(line) => say(progress, line),
            Decision::Declined => bail!(SttStop::Declined(format!("KoboldCpp: the download for {what} was declined."))),
            Decision::DeclinedEarlier => {
                bail!(SttStop::Declined(format!("KoboldCpp: the download for {what} was declined (restart to be asked again).")))
            }
        }
        for item in &downloads {
            download_file(client, item, progress).await.map_err(|e| anyhow!("KoboldCpp: {e}"))?;
        }
    }
    let binary = installed_kobold_binary(root, asset, oldest).ok_or_else(|| anyhow!("KoboldCpp is not installed."))?;
    let mut config = match kobold_alive() {
        Some((port, config, running)) => {
            let same = running == binary;
            if config.get(kind) == Some(&plan.load) && (same || build.is_none()) {
                return Ok(format!("http://127.0.0.1:{port}"));
            }
            // another build: it serves only this model, the others load again when they are needed
            if same { config } else { KoboldConfig::default() }
        }
        None => KoboldConfig::default(),
    };
    config.set(kind, plan.load);
    stop_managed_servers();
    let port = free_port(
        std::env::var("KOBOLDPULL_PORT").ok().and_then(|p| p.trim().parse().ok()).unwrap_or(KOBOLD_DEFAULT_PORT),
    )
    .map_err(|e| anyhow!("KoboldCpp: {e}"))?;
    let log_path = root.join("koboldcpp.log");
    std::fs::create_dir_all(root)?;
    let log = std::fs::File::create(&log_path)?;
    let log_err = log.try_clone()?;
    let loaded: Vec<String> = [("tts", &config.tts), ("image", &config.image), ("stt", &config.stt)]
        .iter()
        .filter_map(|(k, c)| {
            c.as_ref().map(|c| format!("{k} {}", c.model.file_name().and_then(|n| n.to_str()).unwrap_or("model")))
        })
        .collect();
    say(progress, format!("Starting KoboldCpp on port {port} with {} (log: {})...", loaded.join(", "), log_path.display()));
    let command = kobold_command(&binary, &config, port, voice_dir(root).as_deref(), cfg!(target_os = "macos"));
    let mut cmd = std::process::Command::new(&command[0]);
    cmd.args(&command[1..])
        .current_dir(binary.parent().unwrap_or(Path::new(".")))
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log_err);
    hidden(&mut cmd);
    let child = cmd.spawn().map_err(|e| anyhow!("Could not start KoboldCpp: {e}"))?;
    {
        let mut st = kobold_state().lock().unwrap_or_else(|p| p.into_inner());
        st.child = Some(child);
        st.config = config;
        st.port = port;
        st.binary = binary;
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
                    st.config = KoboldConfig::default();
                    Some(status)
                }
                _ => None,
            }
        };
        if let Some(status) = exited {
            bail!("KoboldCpp exited while loading ({status}). Last lines of its log:\n{}", log_tail(&log_path, 12));
        }
        if let Ok(r) = client.get(format!("{url}/api/extra/version")).timeout(Duration::from_secs(2)).send().await {
            if r.status().is_success() {
                say(progress, format!("KoboldCpp is ready ({:.0}s).", started.elapsed().as_secs_f64()));
                return Ok(url);
            }
        }
        if started.elapsed() > Duration::from_secs(KOBOLD_START_SECONDS) {
            stop_managed_servers();
            bail!("KoboldCpp did not finish loading in {} minutes.\n{}", KOBOLD_START_SECONDS / 60, log_tail(&log_path, 12));
        }
        if reported.elapsed() >= Duration::from_secs(15) {
            reported = Instant::now();
            say(progress, format!("KoboldCpp is still loading the model ({:.0}s)...", started.elapsed().as_secs_f64()));
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

/// Install KoboldCpp and `model` when missing (asking first) and serve it as the `kind` model.
pub async fn kobold_ensure_ready(
    client: &Client,
    data_dir: &Path,
    model: &str,
    kind: KoboldKind,
    progress: &Option<StreamCallback>,
) -> Result<String> {
    let (repo, file, _) = parse_kobold_model(model)?;
    if kind != KoboldKind::Stt && (repo == STT_REPO || file.to_ascii_lowercase().ends_with(".bin")) {
        bail!("{model} is a Whisper model: it only transcribes audio (Transcription Keys).");
    }
    if let Some(remote) = remote_kobold() {
        return Ok(remote);
    }
    let _guard = lifecycle_lock().lock().await;
    let root = kobold_root(data_dir);
    let plan = kobold_plan(client, &root, model, kind).await?;
    kobold_serve(client, &root, kind, plan, &kobold_what(model, kind), None, progress).await
}

/// What the download question is about: `Voice model hf.co/...`.
fn kobold_what(model: &str, kind: KoboldKind) -> String {
    let shown = model.trim();
    let shown = if shown.to_ascii_lowercase().starts_with(KOBOLD_PREFIX) { &shown[KOBOLD_PREFIX.len()..] } else { shown };
    format!("{} model {shown}", kind.name())
}

fn this_kobold_asset(cuda: bool) -> Result<&'static str> {
    kobold_asset_name(std::env::consts::OS, std::env::consts::ARCH, cuda)
}

// ---- transcription: the GPU build or the CPU one -------------------------------------------------

/// The `transcription_local_device` setting: `ask` (the GPU question), `gpu` or `cpu`.
pub const STT_DEVICE_KEY: &str = "transcription_local_device";
/// The `video_transcribe_backend` setting: `ask`, `local` or `api`.
pub const STT_BACKEND_KEY: &str = "video_transcribe_backend";

const GPU_TITLE: &str = "Speed up transcription?";
const GPU_REMEMBER: &str = "Don't ask again (change it in Transcription Keys)";

/// The setting "Don't ask again" on the GPU question keeps for an answer (`remember_gpu_answer`).
pub fn remember_gpu_answer(answer: &str) -> Option<(&'static str, &'static str)> {
    match answer {
        "gpu" => Some((STT_DEVICE_KEY, "gpu")),
        "cpu" => Some((STT_DEVICE_KEY, "cpu")),
        "api" => Some((STT_BACKEND_KEY, "api")),
        _ => None,
    }
}

/// The GPU question's text and buttons (`GPU_TEXT`, `gpu_answers`); `size`: the GPU build's download.
fn gpu_question(gpu: &str, size: u64) -> (String, Vec<download_confirm::Choice>) {
    let size = if size > 0 { format!("{:.0} MB", size as f64 / 1e6) } else { "size unknown".into() };
    let choice = |id: &str, label: String| download_confirm::Choice { id: id.into(), label };
    (
        format!("{gpu} found. The GPU build of KoboldCpp transcribes several times faster."),
        vec![
            choice("gpu", format!("Use GPU (download about {size})")),
            choice("cpu", "Continue on CPU".into()),
            choice("api", "Use an API key instead".into()),
        ],
    )
}

/// Why a local transcription did not start, for the caller to act on.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SttStop {
    /// The GPU question was answered with "Use an API key instead".
    #[error("Transcribe with an API key instead.")]
    UseApi,
    #[error("Transcription stopped: no answer to the GPU question.")]
    NoAnswer,
    /// A download was declined (the text names it).
    #[error("{0}")]
    Declined(String),
}

/// [`SttDevice`]'s answer when the GPU question was closed.
const CLOSED: &str = "closed";

/// What transcription runs on during one run: the saved setting, and this run's answer to the GPU question.
#[derive(Debug, Default)]
pub struct SttDevice {
    saved: String,
    gpu_name: String,
    answer: Mutex<String>,
}

impl SttDevice {
    /// `saved`: the `transcription_local_device` setting; `gpu_name`: the NVIDIA card, for the question.
    pub fn new(saved: &str, gpu_name: Option<String>) -> Self {
        let saved = saved.trim().to_ascii_lowercase();
        SttDevice {
            saved: if saved == "gpu" || saved == "cpu" { saved } else { String::new() },
            gpu_name: gpu_name.filter(|n| !n.is_empty()).unwrap_or_else(|| "NVIDIA GPU".into()),
            answer: Mutex::default(),
        }
    }

    /// The KoboldCpp build transcription uses (`stt_build`). Asks when an NVIDIA card is there, its build is
    /// not installed yet, and neither the setting nor this run has an answer; with no window to ask it is
    /// the GPU build, as for voices and images.
    async fn asset(&self, client: &Client, root: &Path, nvidia: bool) -> Result<&'static str> {
        if !nvidia {
            return this_kobold_asset(false);
        }
        let mut choice = self.saved.clone();
        if choice.is_empty() {
            choice = self.answer.lock().unwrap_or_else(|p| p.into_inner()).clone();
        }
        if choice.is_empty() {
            let gpu_build = this_kobold_asset(true)?;
            choice = "gpu".into();
            if installed_kobold_binary(root, gpu_build, STT_VERSION).is_none() && download_confirm::can_ask() {
                let size = kobold_binary_item(client, root, gpu_build, STT_VERSION).await?.map(|d| d.size).unwrap_or(0);
                let (text, choices) = gpu_question(&self.gpu_name, size);
                choice = download_confirm::ask_choice(GPU_TITLE, &text, choices, GPU_REMEMBER).await;
                if choice.is_empty() {
                    choice = CLOSED.into();
                }
                *self.answer.lock().unwrap_or_else(|p| p.into_inner()) = choice.clone();
            }
        }
        if choice == CLOSED {
            return Err(SttStop::NoAnswer.into()); // the parts that were waiting stop too, without another question
        }
        if choice == "api" {
            return Err(SttStop::UseApi.into());
        }
        this_kobold_asset(choice == "gpu")
    }
}

/// Install KoboldCpp and the Whisper `model` when missing (asking first) and serve it. Returns the server's
/// base URL. An [`SttStop`] error says why nothing was started.
pub async fn kobold_transcription_url(
    client: &Client,
    data_dir: &Path,
    model: &str,
    device: &SttDevice,
    progress: &Option<StreamCallback>,
) -> Result<String> {
    parse_kobold_model(model)?;
    if let Some(remote) = remote_kobold() {
        return Ok(remote);
    }
    let _guard = lifecycle_lock().lock().await;
    let root = kobold_root(data_dir);
    let asset = device.asset(client, &root, nvidia_present()).await?; // asks before anything is downloaded
    let plan = kobold_plan(client, &root, model, KoboldKind::Stt).await?;
    if !plan.load.model.extension().is_some_and(|e| e.eq_ignore_ascii_case("bin")) {
        bail!(
            "KoboldCpp gives subtitle times only for Whisper .bin models, not {model}. Use {KOBOLD_PREFIX}whisper-large-v3-turbo."
        );
    }
    let what = kobold_what(model, KoboldKind::Stt);
    kobold_serve(client, &root, KoboldKind::Stt, plan, &what, Some((asset, STT_VERSION)), progress).await
}

/// The language code KoboldCpp passes to the voice model, from the script of `text` (`_language`).
pub fn speech_language_code(text: &str) -> &'static str {
    let has = |lo: u32, hi: u32| text.chars().any(|c| (lo..=hi).contains(&(c as u32)));
    if has(0x3040, 0x30FF) {
        "ja"
    } else if has(0xAC00, 0xD7AF) || has(0x1100, 0x11FF) {
        "ko"
    } else if has(0x4E00, 0x9FFF) {
        "zh"
    } else {
        "en"
    }
}

/// The voice a `koboldpull/` request sends: a cloning Qwen3-TTS Base model with no voice set speaks
/// in the Halgakos clip of the voice folder; other models get KoboldCpp's first built-in voice ('').
pub fn kobold_voice(model: &str, voice: &str) -> String {
    let voice = voice.trim();
    if voice.is_empty() && Regex::new(r"(?i)qwen3[-_]?tts.*base").unwrap().is_match(model) {
        return "halgakos.wav".into();
    }
    voice.to_string()
}

async fn speak(client: &Client, url: &str, text: &str, voice: &str, instructions: &str, read_timeout: Option<Duration>) -> Result<Vec<u8>> {
    let mut payload = json!({
        "input": text,
        "voice": voice,
        "response_format": "wav",
        "language": speech_language_code(text),
    });
    if !instructions.trim().is_empty() {
        payload["instructions"] = json!(instructions.trim());
    }
    let mut req = client.post(format!("{url}/v1/audio/speech")).json(&payload);
    req = req.timeout(read_timeout.unwrap_or(Duration::from_secs(60 * 60 * 24)));
    let resp = req.send().await.map_err(|e| anyhow!("KoboldCpp speech failed: {e}"))?;
    let status = resp.status();
    let body = resp.bytes().await.map_err(|e| anyhow!("KoboldCpp speech failed: {e}"))?;
    if !status.is_success() {
        bail!(
            "KoboldCpp speech failed: HTTP {} {}",
            status.as_u16(),
            String::from_utf8_lossy(&body).chars().take(300).collect::<String>()
        );
    }
    if body.is_empty() {
        bail!("KoboldCpp returned no audio.");
    }
    Ok(body.to_vec())
}

/// Speak `text` with the `koboldpull/` voice model (WAV bytes; `speech`). `voice`: a KoboldCpp voice
/// name (a clip in the voice folder such as `halgakos`, or a model's own speaker); `instructions`: the
/// speaking direction models with style control take.
pub async fn kobold_speech(
    client: &Client,
    data_dir: &Path,
    model: &str,
    text: &str,
    voice: &str,
    instructions: &str,
    read_timeout: Option<Duration>,
    progress: &Option<StreamCallback>,
) -> Result<Vec<u8>> {
    let url = kobold_ensure_ready(client, data_dir, model, KoboldKind::Tts, progress).await?;
    let voice = if remote_kobold().is_some() { voice.trim().to_string() } else { kobold_voice(model, voice) };
    speak(client, &url, text, &voice, instructions, read_timeout).await
}

/// A model of the local Halgakos voice (`tts_voice_setup.LOCAL_MODELS`) and the KoboldCpp GGUF that
/// runs it, pinned by size and SHA-256.
#[derive(Debug, Clone, Copy)]
pub struct HalgakosModel {
    pub id: &'static str,
    pub label: &'static str,
    pub file: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// The Hugging Face repository and commit the local voice's files are pinned to.
pub const HALGAKOS_REPO: &str = "koboldcpp/tts";
pub const HALGAKOS_COMMIT: &str = "6e48411db1e44b8bde019206eb567c3d989a7858";
pub const HALGAKOS_MODELS: &[HalgakosModel] = &[
    HalgakosModel {
        id: "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        label: "Qwen3-TTS 1.7B (best quality)",
        file: "Qwen3-TTS-12Hz-1.7B-Base-q8_0.gguf",
        size: 2_458_856_928,
        sha256: "e512b77ea4ff3ae3ddc5642b958733266b94554b50ba07d09cee9f8562e809c9",
    },
    HalgakosModel {
        id: "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        label: "Qwen3-TTS 0.6B (lighter, faster on a CPU)",
        file: "qwen3-tts-0.6b-q8_0.gguf",
        size: 1_342_925_920,
        sha256: "c6ed09d25e6ce06d5804233fcce3f0c62661cc12ab5549bc25edf3d61f0dd4f8",
    },
];
/// Qwen3-TTS's audio tokenizer, the companion file of both models.
pub const HALGAKOS_TOKENIZER: (&str, u64, &str) = (
    "qwen3-tts-tokenizer-q8_0.gguf",
    273_327_360,
    "ce396a0115b9e86c15c6a135c519952e3fcc7aaab91802fff0173d75f027eabb",
);
/// `tts_voice_setup.LOCAL_PROVIDERS` / `LOCAL_VOICE`.
pub const HALGAKOS_PROVIDERS: &[&str] = &["halgakos_local", "halgakos-local"];
pub const HALGAKOS_VOICE: &str = "halgakos";

/// The local voice model of a TTS model id ('' = the default, the 1.7B model).
pub fn halgakos_model(id: &str) -> Result<&'static HalgakosModel> {
    let id = id.trim();
    if id.is_empty() {
        return Ok(&HALGAKOS_MODELS[0]);
    }
    HALGAKOS_MODELS.iter().find(|m| m.id.eq_ignore_ascii_case(id)).ok_or_else(|| {
        anyhow!(
            "The local Halgakos voice runs {}; '{id}' is not one of them.",
            HALGAKOS_MODELS.iter().map(|m| m.id).collect::<Vec<_>>().join(" or ")
        )
    })
}

/// The pinned downloads and the KoboldCpp load of a local voice model.
pub fn halgakos_plan(root: &Path, model: &HalgakosModel) -> KoboldPlan {
    let item = |file: &str, size: u64, sha: &str| Download {
        label: format!("{HALGAKOS_REPO}/{file}"),
        url: format!("{HF}/{HALGAKOS_REPO}/resolve/{HALGAKOS_COMMIT}/{file}"),
        size,
        source: "Hugging Face".into(),
        target: model_target(root, HALGAKOS_REPO, file),
        sha256: sha.into(),
        binary: false,
    };
    let (t_file, t_size, t_sha) = HALGAKOS_TOKENIZER;
    let items = vec![item(model.file, model.size, model.sha256), item(t_file, t_size, t_sha)];
    KoboldPlan {
        load: KoboldLoad {
            model: model_target(root, HALGAKOS_REPO, model.file),
            companion: Some(("--ttswavtokenizer".into(), model_target(root, HALGAKOS_REPO, t_file))),
        },
        downloads: items
            .into_iter()
            .filter(|i| std::fs::metadata(&i.target).map(|m| m.len() != i.size).unwrap_or(true))
            .collect(),
    }
}

/// Speak `text` in the local Halgakos voice (WAV bytes): KoboldCpp with the Qwen3-TTS model, cloning
/// the Halgakos clip. `voice`: '' or `halgakos` for the Halgakos clip, else a voice of the folder.
pub async fn halgakos_speech(
    client: &Client,
    data_dir: &Path,
    model_id: &str,
    text: &str,
    voice: &str,
    read_timeout: Option<Duration>,
    progress: &Option<StreamCallback>,
) -> Result<Vec<u8>> {
    let model = halgakos_model(model_id)?;
    let url = match remote_kobold() {
        Some(remote) => remote,
        None => {
            let _guard = lifecycle_lock().lock().await;
            let root = kobold_root(data_dir);
            let plan = halgakos_plan(&root, model);
            let what = format!("The local Halgakos voice ({})", model.label);
            kobold_serve(client, &root, KoboldKind::Tts, plan, &what, None, progress).await?
        }
    };
    let voice = voice.trim();
    let voice = if voice.is_empty() || voice.eq_ignore_ascii_case(HALGAKOS_VOICE) { "halgakos.wav" } else { voice };
    speak(client, &url, text, voice, "", read_timeout).await
}

// ---------------------------------------------------------------------------------------------
// KoboldCpp image generation (`_send_koboldpull` -> `_send_openai_images_api` on a custom endpoint)
// ---------------------------------------------------------------------------------------------

/// The model name a `koboldpull/` image request sends: the file name without `.gguf`, else the quant.
pub fn kobold_image_model(model: &str) -> Result<String> {
    let (_repo, file, quant) = parse_kobold_model(model)?;
    if file.is_empty() {
        return Ok(quant);
    }
    let base = file.rsplit('/').next().unwrap_or(&file);
    Ok(match base.rfind('.') {
        Some(i) if i > 0 => base[..i].to_string(),
        _ => base.to_string(),
    })
}

/// The text of an images request: the last user message, else the system prompt, else
/// "Generate an image".
pub fn images_prompt(req: &CompletionRequest) -> String {
    crate::media_output::image_prompt(req)
}

/// The answer of an images API: every image as a URL or a PNG data URL, one per line.
pub fn images_answer(data: &Value) -> Result<String> {
    let items = data.get("data").and_then(Value::as_array).cloned().unwrap_or_default();
    if items.is_empty() {
        bail!("OpenAI Images API returned no data items");
    }
    let urls: Vec<String> = items
        .iter()
        .filter_map(|i| {
            i.get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .or_else(|| i.get("b64_json").and_then(Value::as_str).map(|b| format!("data:image/png;base64,{b}")))
        })
        .collect();
    Ok(if urls.is_empty() { items[0].to_string() } else { urls.join("\n") })
}

/// One OpenAI Images request: `/images/edits` (multipart, `image` or `image[]`) with reference
/// images, else `/images/generations`.
async fn images_request(
    client: &Client,
    base: &str,
    model: &str,
    prompt: &str,
    size: Option<&str>,
    edits: bool,
    imgs: Vec<(String, Vec<u8>)>,
) -> Result<reqwest::Response> {
    if edits {
        let mut form = reqwest::multipart::Form::new()
            .text("model", model.to_string())
            .text("prompt", prompt.to_string())
            .text("n", "1");
        if let Some(s) = size {
            form = form.text("size", s.to_string());
        }
        let one = imgs.len() == 1;
        for (i, (mime, data)) in imgs.into_iter().enumerate() {
            let ext = match mime.as_str() {
                "image/jpeg" => "jpg",
                "image/webp" => "webp",
                "image/gif" => "gif",
                _ => "png",
            };
            let name = if one { format!("input.{ext}") } else { format!("input{}.{ext}", i + 1) };
            let part = reqwest::multipart::Part::bytes(data).file_name(name).mime_str(&mime)?;
            form = form.part(if one { "image" } else { "image[]" }, part);
        }
        return Ok(client.post(format!("{base}/images/edits")).bearer_auth("koboldcpp").multipart(form).send().await?);
    }
    let mut payload = json!({"model": model, "prompt": prompt, "n": 1});
    if let Some(s) = size {
        payload["size"] = json!(s);
    }
    Ok(client.post(format!("{base}/images/generations")).bearer_auth("koboldcpp").json(&payload).send().await?)
}

async fn kobold_image(client: &Client, url: &str, req: &CompletionRequest, model: &str, cb: &Option<StreamCallback>) -> Result<CompletionResponse> {
    let base = format!("{url}/v1");
    let effective = kobold_image_model(model)?;
    let prompt = images_prompt(req);
    let size = Some(req.setting("openai_image_size", "OPENAI_IMAGE_SIZE", "")).filter(|s| !s.is_empty());
    let mut images: Vec<(String, Vec<u8>)> = Vec::new();
    for img in &req.images {
        use base64::Engine as _;
        if let Ok(b) = base64::engine::general_purpose::STANDARD.decode(img.data_b64.trim()) {
            images.push((if img.mime.is_empty() { "image/png".into() } else { img.mime.clone() }, b));
        }
    }
    let send = |edits: bool, imgs: Vec<(String, Vec<u8>)>| {
        images_request(client, &base, &effective, &prompt, size.as_deref(), edits, imgs)
    };
    let total = images.len();
    say(cb, format!("🖼️ [OpenAI Images] {effective} | n=1{}", if total > 0 { format!(" | {total} reference image(s)") } else { String::new() }));
    let mut resp = send(total > 0, images.clone()).await?;
    if total > 1 && matches!(resp.status().as_u16(), 400 | 413 | 415 | 422) {
        say(cb, format!("⚠️ [OpenAI Images] {base} rejected {total} images: {} reference image(s) were not used; retrying with the first one", total - 1));
        resp = send(true, images[..1].to_vec()).await?;
    }
    if total > 0 && matches!(resp.status().as_u16(), 404 | 405) {
        say(cb, format!("⚠️ [OpenAI Images] {base} has no /images/edits: {total} reference image(s) were not used; sending /images/generations with the text only"));
        resp = send(false, Vec::new()).await?;
    }
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        let msg = parsed
            .pointer("/error/message")
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or_else(|| text.chars().take(500).collect());
        bail!("OpenAI Images API error ({}): {msg}", status.as_u16());
    }
    let data: Value = serde_json::from_str(&text).map_err(|e| anyhow!("OpenAI Images API: bad JSON: {e}"))?;
    let content = images_answer(&data)?;
    say(cb, "✅ [OpenAI Images] Generated 1 image(s)".to_string());
    Ok(CompletionResponse {
        raw_text: content.clone(),
        text: content,
        model: model.to_string(),
        finish_reason: Some("stop".into()),
        ..Default::default()
    })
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
        OpenAiCompatibleAdapter { manifest: m, client: self.client.clone() }
    }

    fn data_dir(&self) -> PathBuf {
        self.manifest.auth_dir.clone().unwrap_or_else(crate::paths::data_dir_or_temp)
    }

    async fn ollama_complete(&self, mut req: CompletionRequest, on_delta: Option<StreamCallback>) -> Result<CompletionResponse> {
        let name = normalize_pull_name(&req.model)?;
        let base = ollama_base(&self.manifest, &req);
        let settings = ollama_settings(&req);
        let auto_update = settings.get("auto_update").and_then(Value::as_bool).unwrap_or(true);
        ensure_ollama(&self.client, &base, &name, auto_update, &on_delta).await?;
        let ban = requested_ban(&req);
        req.base_url_override = None;
        req.api_key = "ollama".into();
        let Some((scripts, exempt, kaomoji)) = ban.filter(|_| {
            if is_local_ollama(&base) {
                true
            } else {
                say(&on_delta, "Block other scripts is not applied: the token ban needs Ollama on this device.");
                false
            }
        }) else {
            stop_ban_server().await; // its GPU memory is Ollama's again
            req.model = name;
            return self.openai_for(format!("{base}/v1")).complete_stream(req, on_delta).await;
        };
        let model_settings = settings.pointer(&format!("/models/{}", name.replace('~', "~0").replace('/', "~1"))).cloned().unwrap_or(json!({}));
        let options = model_settings.get("options").and_then(Value::as_object).cloned().unwrap_or_default();
        let vision = !req.images.is_empty();
        let deadline = Instant::now() + Duration::from_secs(LLAMA_START_SECONDS);
        loop {
            let (url, model_file) = start_ban_server(&self.client, &base, &name, &options, vision, &on_delta).await?;
            let bias = token_ban_bias(&model_file, &scripts, kaomoji, &exempt).await?;
            let mut attempt = req.clone();
            attempt.model = name.clone();
            let mut lb = attempt.logit_bias.take().unwrap_or_default();
            lb.extend(bias);
            attempt.logit_bias = Some(lb);
            let mut extra = attempt.extra_params.take().unwrap_or_default();
            extra.extend(ban_request_fields(&model_settings));
            attempt.extra_params = Some(extra);
            match self.openai_for(format!("{url}/v1")).complete_stream(attempt, on_delta.clone()).await {
                Ok(r) => return Ok(r),
                Err(e) => {
                    // llama-server answers 503 "Loading model" while its model is not in memory: the
                    // request came too early and goes out again once /health says the model is there.
                    let msg = e.to_string().to_ascii_lowercase();
                    if msg.contains("503") && msg.contains("loading model") && Instant::now() < deadline {
                        if let Some(s) = ban_server().lock().await.as_mut() {
                            s.ready = false;
                            s.started = Instant::now();
                        }
                        tokio::time::sleep(Duration::from_millis(250)).await;
                        continue;
                    }
                    return Err(e);
                }
            }
        }
    }
}

#[async_trait]
impl ModelProvider for ManagedLocalAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_stream(req, None).await
    }

    async fn complete_stream(&self, req: CompletionRequest, on_delta: Option<StreamCallback>) -> Result<CompletionResponse> {
        match self.manifest.adapter {
            AdapterKind::OllamaPull => self.ollama_complete(req, on_delta).await,
            AdapterKind::KoboldPull => {
                // Image generation on the managed KoboldCpp: its OpenAI-compatible /v1/images API.
                let url = kobold_ensure_ready(&self.client, &self.data_dir(), &req.model, KoboldKind::Image, &on_delta).await?;
                let model = req.model.clone();
                kobold_image(&self.client, &url, &req, &model, &on_delta).await
            }
            _ => Err(anyhow!("{} is not a managed local provider", self.manifest.id)),
        }
    }

    async fn list_models(&self, _api_key: &str, base_url_override: Option<&str>) -> Result<Vec<ModelEntry>> {
        // ollamapull lists what Ollama has installed (when it is running); koboldpull has no list.
        if self.manifest.adapter == AdapterKind::OllamaPull {
            let req = CompletionRequest { base_url_override: base_url_override.map(String::from), ..Default::default() };
            let base = ollama_base(&self.manifest, &req);
            if let Ok(resp) = self.client.get(format!("{base}/api/tags")).timeout(Duration::from_secs(3)).send().await {
                if let Ok(tags) = resp.json::<Value>().await {
                    let out: Vec<ModelEntry> = tags
                        .get("models")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(|m| m.get("name").and_then(Value::as_str))
                        .map(|n| ModelEntry { id: format!("ollamapull/{n}"), provider: self.manifest.id.clone(), polled: true })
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
            .map(|id| ModelEntry { id: format!("{}/{}", self.manifest.id, id), provider: self.manifest.id.clone(), polled: false })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_ollama_pull_names() {
        assert_eq!(normalize_pull_name("ollamapull/Qwen3.5:2b").unwrap(), "qwen3.5:2b");
        assert_eq!(normalize_pull_name("https://huggingface.co/user/repo-GGUF/tree/main").unwrap(), "hf.co/user/repo-GGUF");
        assert_eq!(normalize_pull_name("user/repo-GGUF:Q4_K_M").unwrap(), "hf.co/user/repo-GGUF:Q4_K_M");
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
    fn reads_versions_and_checks_installer_scripts() {
        assert_eq!(version_tuple("v0.12.3"), Some((0, 12, 3)));
        assert_eq!(version_tuple("0.13.0-rc1"), Some((0, 13, 0)));
        assert_eq!(version_tuple("nope"), None);
        assert_eq!(version_in_output("ollama version is 0.12.3\n").as_deref(), Some("0.12.3"));
        let ps = format!("<#\n.SYNOPSIS\n{}", "x".repeat(120));
        assert!(looks_like_installer(ps.as_bytes(), "<#"));
        assert!(!looks_like_installer(b"<html>Not found</html>", "<#"));
        assert!(!looks_like_installer(b"#!/bin/sh\nshort", "#!/bin/sh"));
        assert_eq!(installer_script("linux").unwrap().0, "https://ollama.com/install.sh");
        assert!(installer_script("freebsd").is_none());
        assert!(is_local_ollama("http://127.0.0.1:11434/"));
        assert!(!is_local_ollama("http://192.168.1.5:11434"));
    }

    #[test]
    fn quant_labels_and_split_files_follow_hf_search_core() {
        assert_eq!(quant_label("Qwen3.5-2B-Q4_K_M.gguf"), "Q4_K_M");
        assert_eq!(quant_label("big-UD-Q4_K_XL-00001-of-00003.gguf"), "UD-Q4_K_XL");
        assert_eq!(quant_label("m-BF16.gguf"), "BF16");
        assert_eq!(quant_label("model.gguf"), "");
        assert!(is_model_candidate("x/m-Q4_K_M.gguf"));
        assert!(!is_model_candidate("mmproj-F16.gguf"));
        assert!(!is_model_candidate("m.imatrix.gguf"));
        assert!(!is_model_candidate("m-Q4_0_4_4.gguf"));
        let f = |p: &str, size: u64, sha: &str| json!({"type": "file", "path": p, "size": size, "lfs": {"size": size, "oid": sha}});
        let sha = "a".repeat(64);
        let files = vec![
            f("big-Q8_0-00001-of-00002.gguf", 10, &sha),
            f("big-Q8_0-00002-of-00002.gguf", 7, &sha),
            f("small-Q4_K_M.gguf", 5, &sha),
        ];
        let shards = split_shards(&files, "Q8_0").unwrap();
        assert_eq!(shards.len(), 2);
        assert_eq!(shards[1].name, "big-Q8_0-00002-of-00002.gguf");
        assert_eq!(shards[1].size, 7);
        assert!(split_shards(&files, "Q4_K_M").is_none(), "not split");
        assert!(split_shards(&files[..1], "Q8_0").is_none(), "a part is missing");
    }

    #[test]
    fn modelfile_and_ban_server_settings() {
        assert_eq!(modelfile_files("# x\nFROM /a/blob1\nFROM /a/proj\nPARAMETER x 1"), vec!["/a/blob1", "/a/proj"]);
        let opts: Map<String, Value> = serde_json::from_value(json!({"num_gpu": 20, "num_thread": 8, "temperature": 0.3})).unwrap();
        assert_eq!(ban_server_args(4096, &opts, Some(Path::new("/p"))), vec!["-c", "4096", "-ngl", "20", "-t", "8", "--mmproj", "/p"]);
        let fields = ban_request_fields(&json!({"options": {"temperature": 0.3, "num_predict": 900, "num_ctx": 8192}, "think": false}));
        assert_eq!(fields["temperature"], json!(0.3));
        assert_eq!(fields["max_tokens"], json!(900));
        assert!(fields.get("num_ctx").is_none());
        assert_eq!(fields["chat_template_kwargs"], json!({"enable_thinking": false}));
        assert_eq!(ban_request_fields(&json!({"think": true}))["chat_template_kwargs"], json!({"enable_thinking": true}));
        let mut req = CompletionRequest::default();
        assert!(requested_ban(&req).is_none());
        req.provider_settings.insert("ollama_ban_scripts".into(), "cjk, thai".into());
        req.provider_settings.insert("ollama_ban_exempt".into(), "中".into());
        assert_eq!(requested_ban(&req), Some((vec!["cjk".to_string(), "thai".to_string()], "中".to_string(), false)));
        let s = ollama_settings(&req);
        assert_eq!(s["auto_update"], json!(true));
        req.provider_settings.insert("ollama_settings".into(), r#"{"auto_update": false}"#.into());
        assert_eq!(ollama_settings(&req)["auto_update"], json!(false));
    }

    #[tokio::test]
    async fn the_token_ban_uses_the_registered_builder_on_the_model_vocabulary() {
        fn builder(tokens: &[String], scripts: &[String], _k: bool, exempt: &str) -> Vec<u64> {
            assert_eq!(scripts, ["cjk".to_string()]);
            tokens
                .iter()
                .enumerate()
                .filter(|(_, t)| t.chars().any(|c| (c as u32) >= 0x4E00 && !exempt.contains(c)))
                .map(|(i, _)| i as u64)
                .collect()
        }
        set_token_ban_builder(builder);
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        crate::gguf::tests::sample(&p, &["a", "中", "国", "b"], 1, 8);
        let bias = token_ban_bias(&p, &["cjk".to_string()], false, "国").await.unwrap();
        assert_eq!(bias.len(), 1);
        assert_eq!(bias["1"], Value::Bool(false));
    }

    #[test]
    fn parses_koboldpull_names() {
        assert_eq!(
            parse_kobold_model("koboldpull/hf.co/user/repo/model-Q4_K_M.gguf").unwrap(),
            ("user/repo".into(), "model-Q4_K_M.gguf".into(), String::new())
        );
        assert_eq!(parse_kobold_model("koboldpull/user/repo:Q8_0").unwrap(), ("user/repo".into(), String::new(), "Q8_0".into()));
        assert!(parse_kobold_model("koboldpull/nonsense").is_err());
        assert!(parse_kobold_model("koboldpull/hf.co/u/r/../x.gguf").is_err());
        assert_eq!(kobold_image_model("koboldpull/hf.co/u/r/sd/sdxl-Q4_0.gguf").unwrap(), "sdxl-Q4_0");
        assert_eq!(kobold_image_model("koboldpull/u/r:Q8_0").unwrap(), "Q8_0");
    }

    #[test]
    fn voice_models_get_their_companion_file_and_voice() {
        assert_eq!(
            companion_for("Qwen3-TTS-12Hz-1.7B-Base-q8_0.gguf"),
            Some(("koboldcpp/tts", "qwen3-tts-tokenizer-q8_0.gguf", "--ttswavtokenizer"))
        );
        assert_eq!(companion_for("qwen3-tts-tokenizer-q8_0.gguf"), None);
        assert_eq!(companion_for("OuteTTS-0.3-1B-Q4_0.gguf").unwrap().1, "WavTokenizer-Large-75-Q4_0.gguf");
        assert_eq!(companion_for("Kokoro_no_espeak_Q4.gguf"), None);
        assert_eq!(kobold_voice("koboldpull/hf.co/koboldcpp/tts/Qwen3-TTS-12Hz-1.7B-Base-q8_0.gguf", ""), "halgakos.wav");
        assert_eq!(kobold_voice("koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf", ""), "");
        assert_eq!(kobold_voice("koboldpull/x/y:Q8_0", "af_bella"), "af_bella");
        assert_eq!(speech_language_code("こんにちは"), "ja");
        assert_eq!(speech_language_code("안녕"), "ko");
        assert_eq!(speech_language_code("你好"), "zh");
        assert_eq!(speech_language_code("Hello"), "en");
    }

    #[test]
    fn the_command_line_loads_voice_and_image_models() {
        let config = KoboldConfig {
            tts: Some(KoboldLoad {
                model: PathBuf::from("/m/tts.gguf"),
                companion: Some(("--ttswavtokenizer".into(), PathBuf::from("/m/tok.gguf"))),
            }),
            image: Some(KoboldLoad { model: PathBuf::from("/m/sd.gguf"), companion: None }),
            stt: None,
        };
        let cmd = kobold_command(Path::new("/k/koboldcpp-linux-x64"), &config, 5011, Some(Path::new("/v")), false);
        let joined = cmd.join(" ");
        assert!(joined.contains("--port 5011 --usecuda --gpulayers 99"));
        assert!(joined.contains("--ttsmodel /m/tts.gguf --ttswavtokenizer /m/tok.gguf --ttsgpu --ttsdir /v"));
        assert!(joined.ends_with("--sdmodel /m/sd.gguf"));
        let cpu = kobold_command(Path::new("/k/koboldcpp-linux-x64-nocuda"), &KoboldConfig { tts: config.tts.clone(), ..Default::default() }, 1, None, false);
        assert!(!cpu.contains(&"--ttsgpu".to_string()));
        assert!(!cpu.contains(&"--usecuda".to_string()));
        let mut both = config;
        both.set(KoboldKind::Stt, KoboldLoad { model: PathBuf::from("/m/whisper.bin"), companion: None });
        let cmd = kobold_command(Path::new("/k/koboldcpp-linux-x64"), &both, 5011, None, false).join(" ");
        assert!(cmd.ends_with("--sdmodel /m/sd.gguf --transcribemodel /m/whisper.bin"));
    }

    fn fake_binary(root: &Path, version: &str, cuda: bool) -> PathBuf {
        let asset = this_kobold_asset(cuda).unwrap();
        let file = root.join("bin").join(version).join(asset);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, b"x").unwrap();
        file
    }

    #[test]
    fn whisper_names_are_pinned_files() {
        for m in STT_MODELS {
            assert_eq!(
                parse_kobold_model(&format!("koboldpull/{}", m.name)).unwrap(),
                (STT_REPO.to_string(), m.file.to_string(), String::new())
            );
            assert_eq!(m.sha256.len(), 64);
        }
        // the same files as the Python apps
        let py = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../src/koboldpull.py")).unwrap();
        for m in STT_MODELS {
            assert!(py.contains(&format!("\"{}\": (\"{}\", {},", m.name, m.file, m.size)), "{}", m.name);
            assert!(py.contains(m.sha256), "{}", m.name);
        }
        assert_eq!(parse_kobold_model("koboldpull/u/r/ggml-x.bin").unwrap().1, "ggml-x.bin");
        assert_eq!(kobold_what("koboldpull/whisper-tiny", KoboldKind::Stt), "Transcription model whisper-tiny");
        assert_eq!(kobold_what("koboldpull/u/r:Q4", KoboldKind::Image), "Image model u/r:Q4");
    }

    #[tokio::test]
    async fn a_pinned_whisper_model_is_planned_without_the_network() {
        let dir = tempfile::tempdir().unwrap();
        let plan = kobold_plan(&Client::new(), dir.path(), "koboldpull/whisper-large-v3-turbo", KoboldKind::Stt).await.unwrap();
        assert_eq!(plan.downloads.len(), 1);
        assert_eq!((plan.downloads[0].size, plan.downloads[0].sha256.as_str()), (STT_MODELS[0].size, STT_MODELS[0].sha256));
        assert!(plan.downloads[0].url.ends_with("/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"));
        assert!(plan.load.companion.is_none());
    }

    #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "linux", target_arch = "x86_64")))]
    #[tokio::test]
    async fn transcription_needs_kobold_1_127_and_takes_the_saved_device() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let old = fake_binary(root, "v1.126.2", true);
        assert_eq!(kobold_version(&old), [1, 126, 2]);
        let asset = this_kobold_asset(true).unwrap();
        assert_eq!(installed_kobold_binary(root, asset, &[]), Some(old));
        assert_eq!(installed_kobold_binary(root, asset, STT_VERSION), None);
        let new = fake_binary(root, "v1.127", true);
        assert_eq!(installed_kobold_binary(root, asset, STT_VERSION), Some(new));

        // with the GPU build installed there is nothing to ask; the setting and a missing card decide
        let client = Client::new();
        let cpu = this_kobold_asset(false).unwrap();
        assert_eq!(SttDevice::new("ask", None).asset(&client, root, true).await.unwrap(), asset);
        assert_eq!(SttDevice::new("CPU", None).asset(&client, root, true).await.unwrap(), cpu);
        assert_eq!(SttDevice::new("gpu", None).asset(&client, root, false).await.unwrap(), cpu);
        // this run's answer holds for the rest of the run
        let device = SttDevice::new("", Some("GeForce".into()));
        *device.answer.lock().unwrap() = "api".into();
        let err = device.asset(&client, root, true).await.unwrap_err();
        assert_eq!(err.downcast_ref::<SttStop>(), Some(&SttStop::UseApi));
    }

    /// A window that closes the GPU question: the parts that wait behind the first one are not asked again.
    #[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "linux", target_arch = "x86_64")))]
    #[tokio::test]
    async fn a_closed_gpu_question_counts_for_the_rest_of_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let device = SttDevice::new("ask", Some("GeForce".into()));
        *device.answer.lock().unwrap() = CLOSED.into();
        for _part in 0..3 {
            let err = device.asset(&Client::new(), dir.path(), true).await.unwrap_err();
            assert_eq!(err.downcast_ref::<SttStop>(), Some(&SttStop::NoAnswer));
        }
    }

    #[tokio::test]
    async fn whisper_models_are_never_served_as_another_kind() {
        for model in ["koboldpull/whisper-large-v3-turbo", "koboldpull/u/r/ggml-x.bin"] {
            for kind in [KoboldKind::Tts, KoboldKind::Image] {
                let err = kobold_ensure_ready(&Client::new(), Path::new("."), model, kind, &None).await.unwrap_err();
                assert!(err.to_string().contains("only transcribes audio"), "{err}");
            }
        }
    }

    #[test]
    fn the_gpu_question_reads_as_in_the_python_apps() {
        let py = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../src/transcription_core.py")).unwrap();
        let (text, choices) = gpu_question("{gpu}", 0);
        let labels = choices.iter().map(|c| format!("\"{}\", \"{}\"", c.id, c.label.replace("size unknown", "{size}")));
        for part in [GPU_TITLE.to_string(), GPU_REMEMBER.to_string(), text].into_iter().chain(labels) {
            assert!(py.contains(&part), "{part}");
        }
        assert_eq!(gpu_question("X", 692_367_120).1[0].label, "Use GPU (download about 692 MB)");
        assert_eq!(remember_gpu_answer("cpu"), Some((STT_DEVICE_KEY, "cpu")));
        assert_eq!(remember_gpu_answer("api"), Some((STT_BACKEND_KEY, "api")));
        assert_eq!(remember_gpu_answer(""), None);
    }

    #[test]
    fn the_local_voice_is_pinned_and_its_clip_is_written() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(halgakos_model("").unwrap().id, "Qwen/Qwen3-TTS-12Hz-1.7B-Base");
        assert_eq!(halgakos_model("Qwen/Qwen3-TTS-12Hz-0.6B-Base").unwrap().file, "qwen3-tts-0.6b-q8_0.gguf");
        assert!(halgakos_model("other/model").is_err());
        let plan = halgakos_plan(dir.path(), &HALGAKOS_MODELS[0]);
        assert_eq!(plan.downloads.len(), 2);
        assert!(plan.downloads.iter().all(|d| d.sha256.len() == 64 && d.size > 100_000_000));
        assert!(plan.downloads[0].url.contains(HALGAKOS_COMMIT));
        assert_eq!(plan.load.companion.as_ref().unwrap().0, "--ttswavtokenizer");
        let voices = voice_dir(dir.path()).unwrap();
        let clip = std::fs::read(voices.join("halgakos.wav")).unwrap();
        assert_eq!(&clip[..4], b"RIFF");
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
        assert_eq!(pick_model_files(&files, "u/r", "", "Q4_K_M").unwrap().len(), 1);
        assert_eq!(pick_model_files(&files, "u/r", "", "Q8_0").unwrap().len(), 1, "the mmproj file is not a model");
        assert_eq!(pick_model_files(&files, "u/r", "", "Q6_K").unwrap().len(), 2);
        assert!(pick_model_files(&files, "u/r", "", "Q2_K").is_err());
        assert!(pick_model_files(&files, "u/r", "nope.gguf", "").is_err());
    }

    #[test]
    fn image_answers_become_urls_or_data_urls() {
        assert_eq!(images_answer(&json!({"data": [{"b64_json": "AAA"}]})).unwrap(), "data:image/png;base64,AAA");
        assert_eq!(images_answer(&json!({"data": [{"url": "http://x/a.png"}, {"b64_json": "B"}]})).unwrap(), "http://x/a.png\ndata:image/png;base64,B");
        assert!(images_answer(&json!({"data": []})).is_err());
    }

    #[tokio::test]
    async fn downloads_resume_and_check_their_checksum() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let body: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let sha = hex(&Sha256::digest(&body));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let served = body.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break };
                let served = served.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
                    let from = req
                        .lines()
                        .find_map(|l| l.strip_prefix("range: bytes="))
                        .and_then(|r| r.trim_end_matches('-').trim().trim_end_matches('-').parse::<usize>().ok());
                    let (status, part) = match from {
                        Some(f) => ("206 Partial Content", &served[f..]),
                        None => ("200 OK", &served[..]),
                    };
                    let head = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", part.len());
                    let _ = sock.write_all(head.as_bytes()).await;
                    let _ = sock.write_all(part).await;
                });
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("f.bin");
        std::fs::write(part_path(&target), &body[..1234]).unwrap();
        let item = Download {
            label: "f".into(),
            url: format!("http://127.0.0.1:{port}/f"),
            size: body.len() as u64,
            source: "test".into(),
            target: target.clone(),
            sha256: sha.clone(),
            binary: false,
        };
        let client = Client::new();
        download_file(&client, &item, &None).await.unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), body);
        let bad = Download { target: dir.path().join("g.bin"), sha256: "0".repeat(64), ..item };
        assert!(download_file(&client, &bad, &None).await.is_err());
        assert!(!part_path(&bad.target).exists());
    }
}
