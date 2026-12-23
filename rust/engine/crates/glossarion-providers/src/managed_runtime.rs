//! Shared plumbing for providers that run a local runtime: the Antigravity and Z.AI proxies
//! (a downloaded Bun project), the OpenCode CLI and the Arena bridge.
//!
//! Everything here mirrors what the Python modules (`antigravity_proxy.py`, `glm_proxy.py`,
//! `ocagy_cli.py`, `autharena_proxy.py`) each do on their own: find or install Bun, download a
//! pinned source archive from GitHub, unzip it into the data folder, run commands and keep one
//! child process per proxy. Commands are always built as argument lists, never through a shell
//! with untrusted text.

use crate::adapter::{shared_auth_client, CompletionRequest, StreamCallback, StreamDelta};
use crate::manifest::{AdapterKind, ProviderManifest};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Progress sink: a stream status line while a request runs, the trace log otherwise.
pub type LogFn = Arc<dyn Fn(&str) + Send + Sync>;

pub fn log_to(on_delta: &Option<StreamCallback>) -> LogFn {
    match on_delta {
        Some(cb) => {
            let cb = cb.clone();
            Arc::new(move |msg: &str| cb(StreamDelta::Status(msg.to_string())))
        }
        None => Arc::new(|msg: &str| tracing::info!("{msg}")),
    }
}

pub fn quiet_log() -> LogFn {
    Arc::new(|msg: &str| tracing::debug!("{msg}"))
}

// ---------------------------------------------------------------------------
// Account slots
// ---------------------------------------------------------------------------

/// `slot3:model` (written by `ProviderRegistry::resolve_model` for `antigravity3/...`) back to
/// `(Some(3), "model")`. A plain model returns `(None, model)`.
pub fn split_slot(model: &str) -> (Option<u32>, String) {
    let trimmed = model.trim();
    if let Some(rest) = trimmed.strip_prefix("slot") {
        if let Some((digits, tail)) = rest.split_once(':') {
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(slot) = digits.parse::<u32>() {
                    return (Some(slot), tail.trim().to_string());
                }
            }
        }
    }
    (None, trimmed.to_string())
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// `<data folder>/<name>`: where a managed provider keeps its runtime, accounts and secrets.
pub fn provider_dir(auth_dir: &Option<PathBuf>, name: &str) -> PathBuf {
    auth_dir
        .clone()
        .unwrap_or_else(crate::paths::data_dir_or_temp)
        .join(name)
}

fn is_safe_segment(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        && value != "."
        && value != ".."
}

/// A runtime folder name derived from a release tag.
pub fn safe_segment(value: &str) -> String {
    let cleaned: String = value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('-').to_string();
    if is_safe_segment(&trimmed) {
        trimmed
    } else {
        "runtime".to_string()
    }
}

// ---------------------------------------------------------------------------
// Executables
// ---------------------------------------------------------------------------

fn executable_names(name: &str) -> Vec<String> {
    if cfg!(windows) {
        vec![
            format!("{name}.exe"),
            format!("{name}.cmd"),
            format!("{name}.bat"),
            name.to_string(),
        ]
    } else {
        vec![name.to_string()]
    }
}

/// `PATH` lookup, then the folders Bun and npm install into.
pub fn find_executable(name: &str) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(path) = std::env::var_os("PATH") {
        dirs.extend(std::env::split_paths(&path));
    }
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join(".bun").join("bin"));
        dirs.push(home.join(".local").join("bin"));
        dirs.push(home.join(".opencode").join("bin"));
    }
    if let Ok(bun_install) = std::env::var("BUN_INSTALL") {
        if !bun_install.trim().is_empty() {
            dirs.push(PathBuf::from(bun_install.trim()).join("bin"));
        }
    }
    if cfg!(windows) {
        if let Ok(appdata) = std::env::var("APPDATA") {
            dirs.push(PathBuf::from(appdata).join("npm"));
        }
        for var in ["ProgramFiles", "LOCALAPPDATA"] {
            if let Ok(base) = std::env::var(var) {
                let base = PathBuf::from(base);
                dirs.push(base.join("nodejs"));
                dirs.push(base.join("Programs").join("nodejs"));
                dirs.push(base.join("Programs").join("bun"));
            }
        }
    } else {
        dirs.push(PathBuf::from("/usr/local/bin"));
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
    }
    for dir in dirs {
        for file in executable_names(name) {
            let candidate = dir.join(&file);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Bun as an argument list: `bun`, else `npx --yes --package bun@latest bun`. `env_var` names the
/// provider's own override (a program plus arguments separated by spaces).
pub fn bun_command(env_var: &str) -> Option<Vec<String>> {
    if let Ok(custom) = std::env::var(env_var) {
        let parts: Vec<String> = custom.split_whitespace().map(str::to_string).collect();
        if !parts.is_empty() {
            return Some(parts);
        }
    }
    if let Some(bun) = find_executable("bun") {
        return Some(vec![bun.to_string_lossy().to_string()]);
    }
    let npx = find_executable("npx")?;
    let package = std::env::var("GLM_PROXY_BUN_PACKAGE")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "bun@latest".to_string());
    Some(vec![
        npx.to_string_lossy().to_string(),
        "--yes".to_string(),
        "--package".to_string(),
        package,
        "bun".to_string(),
    ])
}

fn bun_install_command() -> Option<(PathBuf, Vec<String>)> {
    if cfg!(windows) {
        let powershell = find_executable("powershell").or_else(|| find_executable("pwsh"))?;
        return Some((
            powershell,
            vec![
                "-NoLogo".into(),
                "-NoProfile".into(),
                "-NonInteractive".into(),
                "-ExecutionPolicy".into(),
                "Bypass".into(),
                "-Command".into(),
                "$ErrorActionPreference = 'Stop'; Invoke-RestMethod https://bun.sh/install.ps1 | Invoke-Expression"
                    .into(),
            ],
        ));
    }
    let bash = find_executable("bash").or_else(|| find_executable("sh"))?;
    find_executable("curl")?;
    Some((
        bash,
        vec![
            "-c".into(),
            "curl -fsSL https://bun.com/install | bash".into(),
        ],
    ))
}

/// Bun for a proxy runtime: found, else installed with Bun's official installer (as the Python
/// app does), else an error that says what to install.
pub async fn ensure_bun(env_var: &str, log: &LogFn) -> Result<Vec<String>> {
    if let Some(found) = bun_command(env_var) {
        return Ok(found);
    }
    let Some((program, args)) = bun_install_command() else {
        bail!("Bun is not installed and no installer could be started. Install Bun (https://bun.sh) or Node.js with npx, then retry.");
    };
    log("Installing the Bun JavaScript runtime...");
    let result = run_command(
        &program,
        &args,
        None,
        &[],
        Duration::from_secs(300),
    )
    .await?;
    if result.code != 0 {
        bail!(
            "Automatic Bun installation failed (exit {}). {}",
            result.code,
            result.output
        );
    }
    bun_command(env_var).ok_or_else(|| {
        anyhow!("The Bun installer finished but Bun was not found. Restart Glossarion or install Bun manually.")
    })
}

// ---------------------------------------------------------------------------
// Running commands
// ---------------------------------------------------------------------------

pub struct RunResult {
    pub code: i32,
    pub output: String,
    pub timed_out: bool,
}

fn hide_console(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    #[cfg(not(windows))]
    {
        let _ = command;
    }
}

fn tail_chars(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        return text.to_string();
    }
    text.chars().skip(count - max).collect()
}

/// Ends the process of a `run_command` whose future was dropped (Stop).
struct EndOnDrop(Arc<AtomicBool>);

impl Drop for EndOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Run `program args` to completion (or the timeout) and capture its combined output. The process
/// is ended when the future is dropped.
pub async fn run_command(
    program: &Path,
    args: &[String],
    cwd: Option<&Path>,
    envs: &[(String, String)],
    timeout: Duration,
) -> Result<RunResult> {
    let program = program.to_path_buf();
    let args = args.to_vec();
    let cwd = cwd.map(Path::to_path_buf);
    let envs = envs.to_vec();
    let abandoned = Arc::new(AtomicBool::new(false));
    let _end = EndOnDrop(abandoned.clone());
    tokio::task::spawn_blocking(move || {
        let mut command = Command::new(&program);
        command
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(dir) = &cwd {
            command.current_dir(dir);
        }
        for (key, value) in &envs {
            command.env(key, value);
        }
        hide_console(&mut command);
        let mut child = command
            .spawn()
            .with_context(|| format!("Starting {}", program.display()))?;
        let output = Arc::new(Mutex::new(String::new()));
        let mut readers = Vec::new();
        if let Some(mut out) = child.stdout.take() {
            let sink = output.clone();
            readers.push(std::thread::spawn(move || {
                let mut buf = String::new();
                let _ = out.read_to_string(&mut buf);
                if let Ok(mut guard) = sink.lock() {
                    guard.push_str(&buf);
                }
            }));
        }
        if let Some(mut err) = child.stderr.take() {
            let sink = output.clone();
            readers.push(std::thread::spawn(move || {
                let mut buf = String::new();
                let _ = err.read_to_string(&mut buf);
                if let Ok(mut guard) = sink.lock() {
                    guard.push_str(&buf);
                }
            }));
        }
        let deadline = Instant::now() + timeout;
        let mut timed_out = false;
        let code = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status.code().unwrap_or(-1),
                Ok(None) => {
                    let abandoned = abandoned.load(Ordering::SeqCst);
                    if abandoned || Instant::now() >= deadline {
                        timed_out = !abandoned;
                        let _ = child.kill();
                        let _ = child.wait();
                        break -1;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(err) => return Err(anyhow!("Waiting for {}: {err}", program.display())),
            }
        };
        for reader in readers {
            let _ = reader.join();
        }
        let text = output.lock().map(|g| g.clone()).unwrap_or_default();
        Ok(RunResult {
            code,
            output: tail_chars(text.trim(), 4000),
            timed_out,
        })
    })
    .await
    .map_err(|e| anyhow!("Command task failed: {e}"))?
}

// ---------------------------------------------------------------------------
// Long-running children (one per proxy)
// ---------------------------------------------------------------------------

fn children() -> &'static Mutex<HashMap<String, Child>> {
    static CHILDREN: OnceLock<Mutex<HashMap<String, Child>>> = OnceLock::new();
    CHILDREN.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Whether the child registered under `key` is still alive.
pub fn is_running(key: &str) -> bool {
    let Ok(mut map) = children().lock() else {
        return false;
    };
    let alive = match map.get_mut(key) {
        Some(child) => matches!(child.try_wait(), Ok(None)),
        None => return false,
    };
    if !alive {
        map.remove(key);
    }
    alive
}

/// Start `program args` detached from the app's console and remember it under `key`.
pub fn spawn_managed(
    key: &str,
    program: &Path,
    args: &[String],
    cwd: &Path,
    envs: &[(String, String)],
) -> Result<u32> {
    if is_running(key) {
        return Ok(children()
            .lock()
            .ok()
            .and_then(|m| m.get(key).map(|c| c.id()))
            .unwrap_or(0));
    }
    let mut command = Command::new(program);
    command
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (name, value) in envs {
        command.env(name, value);
    }
    hide_console(&mut command);
    let child = command
        .spawn()
        .with_context(|| format!("Starting {}", program.display()))?;
    let pid = child.id();
    if let Ok(mut map) = children().lock() {
        map.insert(key.to_string(), child);
    }
    Ok(pid)
}

/// Exit code of a registered child that already ended (None while it runs or is unknown).
pub fn exit_code(key: &str) -> Option<i32> {
    let mut map = children().lock().ok()?;
    let status = map.get_mut(key)?.try_wait().ok().flatten()?;
    map.remove(key);
    Some(status.code().unwrap_or(-1))
}

pub fn stop_managed(key: &str) {
    let child = children().lock().ok().and_then(|mut m| m.remove(key));
    if let Some(mut child) = child {
        #[cfg(windows)]
        {
            let pid = child.id().to_string();
            let mut kill = Command::new("taskkill");
            kill.args(["/PID", pid.as_str(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            hide_console(&mut kill);
            let _ = kill.status();
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Stop every proxy this process started (call when the app exits).
pub fn stop_all_managed() {
    let keys: Vec<String> = children()
        .lock()
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    for key in keys {
        stop_managed(&key);
    }
}

/// Kill whatever listens on a local TCP port (a proxy left over from an older run).
pub fn kill_port(port: u16) {
    #[cfg(windows)]
    {
        let mut netstat = Command::new("netstat");
        netstat
            .args(["-ano", "-p", "TCP"])
            .stdin(Stdio::null())
            .stderr(Stdio::null());
        hide_console(&mut netstat);
        if let Ok(output) = netstat.output() {
            let text = String::from_utf8_lossy(&output.stdout).to_string();
            let needle = format!(":{port} ");
            for line in text.lines() {
                if line.contains(&needle) && line.contains("LISTENING") {
                    if let Some(pid) = line.split_whitespace().last() {
                        if pid.bytes().all(|b| b.is_ascii_digit()) && pid != "0" {
                            let mut kill = Command::new("taskkill");
                            kill.args(["/F", "/PID", pid])
                                .stdin(Stdio::null())
                                .stdout(Stdio::null())
                                .stderr(Stdio::null());
                            hide_console(&mut kill);
                            let _ = kill.status();
                        }
                    }
                }
            }
        }
    }
    #[cfg(not(windows))]
    {
        let spec = format!("{port}/tcp");
        let _ = Command::new("fuser")
            .args(["-k", spec.as_str()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

// ---------------------------------------------------------------------------
// Downloads and archives
// ---------------------------------------------------------------------------

/// Download a ZIP archive (GitHub codeload) into memory.
pub async fn download_zip(url: &str, timeout: Duration) -> Result<Vec<u8>> {
    let resp = shared_auth_client()
        .get(url)
        .header("User-Agent", "Glossarion-Rust")
        .timeout(timeout)
        .send()
        .await
        .with_context(|| format!("Downloading {url}"))?;
    if !resp.status().is_success() {
        bail!("Download of {url} failed with HTTP {}", resp.status());
    }
    let bytes = resp.bytes().await?;
    if !bytes.starts_with(b"PK") {
        bail!("The response from {url} was not a ZIP archive");
    }
    Ok(bytes.to_vec())
}

/// Unzip into `dest`, skipping any entry that would land outside it.
pub fn extract_zip(bytes: &[u8], dest: &Path) -> Result<()> {
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes))
        .context("Opening the downloaded archive")?;
    std::fs::create_dir_all(dest)?;
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index)?;
        let Some(relative) = entry.enclosed_name() else {
            continue;
        };
        let target = dest.join(relative);
        if entry.is_dir() {
            std::fs::create_dir_all(&target)?;
            continue;
        }
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = std::fs::File::create(&target)
            .with_context(|| format!("Writing {}", target.display()))?;
        std::io::copy(&mut entry, &mut file)?;
    }
    Ok(())
}

/// The folder inside an extracted GitHub archive that holds `package.json` and `marker`.
pub fn find_archive_root(dir: &Path, marker: &str) -> Option<PathBuf> {
    fn walk(dir: &Path, marker: &str, depth: u8) -> Option<PathBuf> {
        if dir.join("package.json").is_file() && dir.join(marker).is_file() {
            return Some(dir.to_path_buf());
        }
        if depth == 0 {
            return None;
        }
        let entries = std::fs::read_dir(dir).ok()?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if let Some(found) = walk(&path, marker, depth - 1) {
                    return Some(found);
                }
            }
        }
        None
    }
    walk(dir, marker, 4)
}

pub fn copy_dir_all(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_all(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

/// Move a finished runtime into place (rename, else copy across drives).
pub fn install_runtime_dir(staged: &Path, runtime_dir: &Path) -> Result<()> {
    if runtime_dir.exists() {
        std::fs::remove_dir_all(runtime_dir)?;
    }
    if let Some(parent) = runtime_dir.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if std::fs::rename(staged, runtime_dir).is_err() {
        copy_dir_all(staged, runtime_dir)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Waiting for a proxy
// ---------------------------------------------------------------------------

/// GET `url` until it answers 200, the child dies or `total` passes.
pub async fn wait_until_healthy(
    url: &str,
    headers: &[(String, String)],
    total: Duration,
    child_key: Option<&str>,
) -> Result<()> {
    let client = shared_auth_client();
    let deadline = Instant::now() + total;
    while Instant::now() < deadline {
        if let Some(key) = child_key {
            if let Some(code) = exit_code(key) {
                bail!("The proxy exited with code {code} before it became healthy");
            }
        }
        let mut request = client.get(url).timeout(Duration::from_secs(5));
        for (name, value) in headers {
            request = request.header(name.as_str(), value.as_str());
        }
        if let Ok(resp) = request.send().await {
            if resp.status().is_success() {
                return Ok(());
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    bail!("The proxy did not become healthy within {}s", total.as_secs())
}

// ---------------------------------------------------------------------------
// OpenAI-compatible local proxies
// ---------------------------------------------------------------------------

/// A copy of `base` that speaks OpenAI chat completions to a local proxy at `base_url`
/// (`http://127.0.0.1:3000/v1`), sending `headers` on every request.
pub fn openai_proxy_manifest(
    base: &ProviderManifest,
    base_url: &str,
    headers: BTreeMap<String, String>,
) -> ProviderManifest {
    let mut inner = base.clone();
    inner.adapter = AdapterKind::OpenaiCompatible;
    inner.base_url = base_url.trim_end_matches('/').to_string();
    inner.models_endpoint = "/models".to_string();
    inner.api_key_header = "Authorization".to_string();
    inner.api_key_prefix = "Bearer ".to_string();
    inner.extra_headers = headers;
    inner
}

/// The request as the Python proxy adapters send it: model, messages, max tokens, temperature
/// and the stream flag, with no sampler extras the proxies do not take.
pub fn plain_proxy_request(req: &CompletionRequest, api_key: &str) -> CompletionRequest {
    let mut out = req.clone();
    out.api_key = api_key.to_string();
    out.base_url_override = None;
    out.top_p = None;
    out.top_k = None;
    out.reasoning_effort = None;
    out.thinking_budget = None;
    out.logit_bias = None;
    out.assistant_prefill = None;
    out.stop_sequences = None;
    out.frequency_penalty = None;
    out.presence_penalty = None;
    out.extra_params = None;
    out
}

/// `GET {base_url}/models` on a local proxy: the ids it lists.
pub async fn proxy_model_ids(
    base_url: &str,
    headers: &[(String, String)],
) -> Result<Vec<String>> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let mut request = shared_auth_client().get(&url).timeout(Duration::from_secs(30));
    for (name, value) in headers {
        request = request.header(name.as_str(), value.as_str());
    }
    let resp = request.send().await.with_context(|| format!("Calling {url}"))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        let short: String = body.chars().take(300).collect();
        bail!("HTTP {status} listing models: {short}");
    }
    let data: serde_json::Value = resp.json().await?;
    let items = data
        .get("data")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    Ok(items
        .iter()
        .filter_map(|item| item.get("id").and_then(|v| v.as_str()))
        .map(str::to_string)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_requests_drop_sampler_extras() {
        let req = CompletionRequest {
            model: "m".into(),
            top_p: Some(0.9),
            reasoning_effort: Some("high".into()),
            temperature: Some(0.3),
            max_tokens: Some(100),
            ..Default::default()
        };
        let out = plain_proxy_request(&req, "sk-test");
        assert_eq!(out.api_key, "sk-test");
        assert_eq!(out.top_p, None);
        assert_eq!(out.reasoning_effort, None);
        assert_eq!(out.temperature, Some(0.3));
        assert_eq!(out.max_tokens, Some(100));
    }

    #[test]
    fn slots_round_trip() {
        assert_eq!(
            split_slot("slot2:gemini-3-flash"),
            (Some(2), "gemini-3-flash".to_string())
        );
        assert_eq!(split_slot("glm-5"), (None, "glm-5".to_string()));
        assert_eq!(split_slot("slot:x"), (None, "slot:x".to_string()));
        assert_eq!(split_slot("slotx2:y"), (None, "slotx2:y".to_string()));
    }

    #[test]
    fn runtime_folder_names_are_safe() {
        assert_eq!(safe_segment("v2.6.0"), "v2.6.0");
        assert!(!safe_segment("../etc").contains('/'));
        assert_eq!(safe_segment(".."), "runtime");
        assert_eq!(safe_segment(""), "runtime");
        assert!(!safe_segment("a/b\\c").contains('/'));
    }

    #[test]
    fn archives_extract_inside_the_target_only() {
        use std::io::Write;
        let mut buffer = std::io::Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut buffer);
            let options = zip::write::SimpleFileOptions::default();
            writer.start_file("repo-main/package.json", options).unwrap();
            writer.write_all(b"{}").unwrap();
            writer.start_file("repo-main/src/index.ts", options).unwrap();
            writer.write_all(b"export {}").unwrap();
            writer.finish().unwrap();
        }
        let dir = tempfile::tempdir().unwrap();
        extract_zip(&buffer.into_inner(), dir.path()).unwrap();
        let root = find_archive_root(dir.path(), "src/index.ts").unwrap();
        assert!(root.ends_with("repo-main"));
    }

    #[tokio::test]
    async fn a_dropped_command_ends_its_process() {
        // The Z.AI login runs as a process: Stop drops the wait for it.
        let dir = tempfile::tempdir().unwrap();
        let mark = dir.path().join("finished");
        let (program, args) = if cfg!(windows) {
            ("cmd", vec!["/C".to_string(), format!("ping -n 3 127.0.0.1 >nul & echo x> \"{}\"", mark.display())])
        } else {
            ("sh", vec!["-c".to_string(), format!("sleep 2; echo x > '{}'", mark.display())])
        };
        let run = run_command(Path::new(program), &args, None, &[], Duration::from_secs(30));
        assert!(tokio::time::timeout(Duration::from_millis(300), run).await.is_err());
        tokio::time::sleep(Duration::from_secs(4)).await;
        assert!(!mark.exists());
    }
}
