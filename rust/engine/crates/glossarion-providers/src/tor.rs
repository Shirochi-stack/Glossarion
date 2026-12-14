//! "Enable TOR Proxy Rotation" (`tor_proxy_enabled`): a managed Tor HTTP CONNECT proxy with a fresh
//! circuit identity per request, for search/opera, search/opera-think and ocz/ (port of
//! `src/tor_proxy.py`).
//!
//! Tor is found (`GLOSSARION_TOR_BINARY`, `tor` on PATH, an earlier download, Tor Browser) or the
//! official expert bundle is downloaded once into the app's data folder. Up to four Tor instances
//! (`GLOSSARION_TOR_INSTANCES`, 1-8) are started lazily and used in turn; every request gets its own
//! client whose proxy login is a new random identity (`IsolateSOCKSAuth`), so it travels on its own
//! circuit. A blocked request asks its instance for new circuits (`SIGNAL NEWNYM`). Installer and
//! loopback control connections stay direct; a request never falls back to a direct connection.

use crate::adapter::{StreamCallback, StreamDelta};
use anyhow::{anyhow, bail, Context, Result};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub const DOWNLOAD_PAGE: &str = "https://download.torproject.org/tor/";
const BOOTSTRAP_WAIT: Duration = Duration::from_secs(120);
const MAX_INSTANCES: usize = 8;

#[derive(Default)]
struct TorInstance {
    process: Option<Child>,
    port: Option<u16>,
    starting_port: Option<u16>,
    control_port: Option<u16>,
    runtime: Option<PathBuf>,
    binary: Option<PathBuf>,
    last_newnym: Option<Instant>,
}

impl TorInstance {
    fn stop(&mut self) {
        if let Some(mut child) = self.process.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if let Some(dir) = self.runtime.take() {
            let _ = std::fs::remove_dir_all(dir);
        }
        *self = TorInstance::default();
    }
}

fn instances() -> &'static [tokio::sync::Mutex<TorInstance>] {
    static INSTANCES: OnceLock<Vec<tokio::sync::Mutex<TorInstance>>> = OnceLock::new();
    INSTANCES.get_or_init(|| (0..MAX_INSTANCES).map(|_| tokio::sync::Mutex::new(TorInstance::default())).collect())
}

fn install_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

static POOL_NEXT: AtomicUsize = AtomicUsize::new(0);

/// Whether the Tor toggle is on.
pub fn enabled() -> bool {
    crate::http_settings::current().tor_proxy_enabled
}

fn log(on_delta: Option<&StreamCallback>, msg: impl Into<String>) {
    if let Some(cb) = on_delta {
        cb(StreamDelta::Status(msg.into()));
    }
}

/// One request's way out through Tor: its own client and the instance that serves it.
pub struct TorRoute {
    pub client: reqwest::Client,
    pub port: u16,
    pub identity: String,
    instance: usize,
}

impl TorRoute {
    /// The short label Glossarion logs for the circuit identity.
    pub fn circuit_label(&self) -> String {
        use sha2::{Digest, Sha256};
        let url = format!("http://{}:tor@127.0.0.1:{}", self.identity, self.port);
        let digest = Sha256::digest(url.as_bytes());
        digest.iter().take(4).map(|b| format!("{b:02x}")).collect()
    }

    /// `notify_block`: ask this request's instance for new circuits (at most every 10 s) after a
    /// blocked or rate-limited answer. Failures are only logged; the request's own error stays.
    pub async fn notify_block(&self, on_delta: Option<&StreamCallback>) {
        let mut inst = instances()[self.instance].lock().await;
        if inst.last_newnym.map(|t| t.elapsed() < Duration::from_secs(10)).unwrap_or(false) {
            log(on_delta, "Tor NEWNYM cooldown active; the next attempt rotates to another instance.");
            return;
        }
        let (Some(runtime), Some(control_port)) = (inst.runtime.clone(), inst.control_port) else {
            return;
        };
        let result = tokio::task::spawn_blocking(move || signal_newnym(&runtime, control_port))
            .await
            .map_err(|e| anyhow!("{e}"))
            .and_then(|r| r);
        match result {
            Ok(()) => {
                inst.last_newnym = Some(Instant::now());
                log(
                    on_delta,
                    format!("Tor instance {}: SIGNAL NEWNYM accepted after blocked request.", self.instance + 1),
                );
            }
            Err(e) => log(on_delta, format!("Tor circuit renewal failed: {e}")),
        }
    }
}

fn signal_newnym(runtime: &Path, control_port: u16) -> Result<()> {
    let cookie = std::fs::read(runtime.join("data").join("control_auth_cookie"))?;
    let hex: String = cookie.iter().map(|b| format!("{b:02x}")).collect();
    let stream = TcpStream::connect_timeout(&([127, 0, 0, 1], control_port).into(), Duration::from_secs(5))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    let mut writer = stream.try_clone()?;
    let mut reader = BufReader::new(stream);
    for command in [format!("AUTHENTICATE {hex}"), "SIGNAL NEWNYM".to_string()] {
        writer.write_all(format!("{command}\r\n").as_bytes())?;
        writer.flush()?;
        loop {
            let mut reply = String::new();
            reader.read_line(&mut reply)?;
            if !reply.starts_with("250") {
                bail!("Tor control command was rejected.");
            }
            if reply.as_bytes().get(3) == Some(&b' ') {
                break;
            }
        }
    }
    Ok(())
}

/// How many instances rotate (`GLOSSARION_TOR_INSTANCES`, default 4, 1-8).
fn pool_size() -> usize {
    std::env::var("GLOSSARION_TOR_INSTANCES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(4)
        .clamp(1, MAX_INSTANCES)
}

/// A route through the next Tor instance (`new_proxy_url`), starting Tor first when needed.
pub async fn request_route(on_delta: Option<&StreamCallback>) -> Result<TorRoute> {
    let index = POOL_NEXT.fetch_add(1, Ordering::SeqCst) % pool_size();
    let port = instance_port(index, on_delta).await?;
    let identity = random_identity();
    let proxy = reqwest::Proxy::all(format!("http://127.0.0.1:{port}"))
        .context("Unable to set up Tor")?
        .basic_auth(&identity, "tor");
    let settings = crate::http_settings::current();
    let (connect, read) = settings.timeouts();
    let mut builder = reqwest::Client::builder()
        .proxy(proxy)
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(connect)
        .pool_max_idle_per_host(0);
    if let Some(read) = read {
        builder = builder.read_timeout(read);
    }
    let client = builder.build().context("Unable to set up Tor")?;
    Ok(TorRoute { client, port, identity, instance: index })
}

fn random_identity() -> String {
    let bytes: [u8; 16] = rand::random();
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn free_port() -> Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

/// The bootstrapped HTTP tunnel port of instance `index` (`_instance_proxy_url`).
async fn instance_port(index: usize, on_delta: Option<&StreamCallback>) -> Result<u16> {
    let mut inst = instances()[index].lock().await;
    let running = match inst.process.as_mut() {
        Some(child) => matches!(child.try_wait(), Ok(None)),
        None => false,
    };
    if !running {
        inst.stop();
        let binary = {
            let _install = install_lock().lock().await;
            ensure_tor_installed(on_delta).await?
        };
        let port = free_port()?;
        let control_port = free_port()?;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let runtime = std::env::temp_dir().join(format!("glossarion-tor-{}-{index}-{nanos:x}", std::process::id()));
        std::fs::create_dir_all(&runtime)?;
        std::fs::write(runtime.join("torrc"), torrc(&binary, &runtime, port, control_port))?;
        log(
            on_delta,
            format!(
                "🚀 Starting Tor instance {} ({}); waiting for network bootstrap (up to {}s)...",
                index + 1,
                binary.display(),
                BOOTSTRAP_WAIT.as_secs()
            ),
        );
        let console = std::fs::File::create(runtime.join("tor.log"))?;
        let mut command = Command::new(&binary);
        command
            .arg("-f")
            .arg(runtime.join("torrc"))
            .stdin(Stdio::null())
            .stdout(console.try_clone()?)
            .stderr(console);
        if let Some(dir) = binary.parent() {
            command.current_dir(dir);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let child = match command.spawn() {
            Ok(child) => child,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&runtime);
                bail!("Unable to set up Tor: {e}");
            }
        };
        inst.process = Some(child);
        inst.starting_port = Some(port);
        inst.control_port = Some(control_port);
        inst.runtime = Some(runtime);
        inst.binary = Some(binary);
    }
    if inst.port.is_none() {
        match wait_for_bootstrap(&mut inst).await {
            Ok(()) => {}
            // A timeout is a caller's wait limit, not a dead Tor process: keep it bootstrapping.
            Err(BootstrapError::Timeout(msg)) => bail!(msg),
            Err(BootstrapError::Failed(msg)) => {
                inst.stop();
                bail!(msg);
            }
        }
    }
    inst.port.ok_or_else(|| anyhow!("Tor has no proxy port"))
}

/// The torrc Glossarion writes: client only, an HTTP CONNECT tunnel isolated per proxy login, a
/// cookie-authenticated control port. `__OwningControllerProcess` ends Tor with this app (Python
/// stops its instances at exit).
fn torrc(binary: &Path, runtime: &Path, port: u16, control_port: u16) -> String {
    let data = serde_json::to_string(&runtime.join("data").to_string_lossy()).unwrap_or_default();
    format!(
        "ClientOnly 1\nSocksPort 0\nControlPort 127.0.0.1:{control_port}\nCookieAuthentication 1\n\
         HTTPTunnelPort 127.0.0.1:{port} IsolateSOCKSAuth\nDataDirectory {data}\nLog notice stdout\n\
         __OwningControllerProcess {}\n{}",
        std::process::id(),
        geoip_config(binary)
    )
}

/// GeoIP data beside Tor Browser, an expert bundle or a system Tor (`_geoip_config`).
fn geoip_config(binary: &Path) -> String {
    let base = binary
        .canonicalize()
        .unwrap_or_else(|_| binary.to_path_buf())
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let parent = base.parent().map(Path::to_path_buf).unwrap_or_default();
    let dirs = [
        base.clone(),
        base.join("data"),
        parent.join("data"),
        parent.join("Data").join("Tor"),
        parent.join("share").join("tor"),
        PathBuf::from("/usr/share/tor"),
        PathBuf::from("/usr/local/share/tor"),
        PathBuf::from("/opt/homebrew/share/tor"),
    ];
    let mut lines = String::new();
    for (option, filename) in [("GeoIPFile", "geoip"), ("GeoIPv6File", "geoip6")] {
        if let Some(found) = dirs.iter().map(|d| d.join(filename)).find(|p| p.is_file()) {
            let path = found.canonicalize().unwrap_or(found);
            let quoted = serde_json::to_string(&path.to_string_lossy()).unwrap_or_default();
            lines.push_str(&format!("{option} {quoted}\n"));
        }
    }
    lines
}

enum BootstrapError {
    Timeout(String),
    Failed(String),
}

fn tail(text: &str, max: usize) -> &str {
    let mut start = text.len().saturating_sub(max);
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

async fn wait_for_bootstrap(inst: &mut TorInstance) -> std::result::Result<(), BootstrapError> {
    let log_path = inst.runtime.as_ref().map(|r| r.join("tor.log")).unwrap_or_default();
    let deadline = Instant::now() + BOOTSTRAP_WAIT;
    let progress_re = regex::Regex::new(r"Bootstrapped \d+%[^\r\n]*").expect("valid regex");
    let mut last_progress = "no bootstrap progress reported".to_string();
    let mut status = String::new();
    while Instant::now() < deadline {
        status = std::fs::read(&log_path).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        if let Some(m) = progress_re.find_iter(&status).last() {
            last_progress = m.as_str().to_string();
        }
        if let Some(child) = inst.process.as_mut() {
            if let Ok(Some(code)) = child.try_wait() {
                let out = tail(&status, 2500);
                let binary = inst.binary.as_ref().map(|b| b.display().to_string()).unwrap_or_default();
                return Err(BootstrapError::Failed(format!(
                    "Tor exited during startup (code {}, binary {binary}): {}",
                    code.code().map(|c| c.to_string()).unwrap_or_else(|| "?".into()),
                    if out.is_empty() { "No console output was produced." } else { out }
                )));
            }
        }
        if status.contains("Bootstrapped 100%") {
            inst.port = inst.starting_port;
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let out = tail(&status, 2500);
    Err(BootstrapError::Timeout(format!(
        "Tor did not bootstrap within {} seconds. Last stage: {last_progress}. Tor is still running; \
         retries will continue waiting without restarting it. Recent Tor output:\n{}",
        BOOTSTRAP_WAIT.as_secs(),
        if out.is_empty() { "No console output was produced." } else { out }
    )))
}

/// Where a downloaded expert bundle lives (`GLOSSARION_TOR_DIR`, else `<app data>/tor`).
pub fn tor_root() -> PathBuf {
    std::env::var("GLOSSARION_TOR_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::paths::data_dir_or_temp().join("tor"))
}

fn exe_name() -> &'static str {
    if cfg!(windows) {
        "tor.exe"
    } else {
        "tor"
    }
}

fn find_in(dir: &Path, name: &str, depth: usize) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && entry.file_name().to_string_lossy() == name {
            return Some(path);
        }
        if path.is_dir() {
            subdirs.push(path);
        }
    }
    if depth == 0 {
        return None;
    }
    subdirs.into_iter().find_map(|d| find_in(&d, name, depth - 1))
}

/// `_find_binary`: the configured binary, `tor` on PATH, a downloaded bundle or Tor Browser.
pub fn find_binary() -> Result<Option<PathBuf>> {
    if let Ok(over) = std::env::var("GLOSSARION_TOR_BINARY") {
        let over = over.trim();
        if !over.is_empty() {
            let path = PathBuf::from(over);
            if !path.is_file() {
                bail!("Configured Tor binary was not found: {over}");
            }
            return Ok(Some(path.canonicalize().unwrap_or(path)));
        }
    }
    let name = exe_name();
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Ok(Some(candidate));
            }
        }
    }
    let home = dirs::home_dir().unwrap_or_default();
    let mut roots = vec![tor_root().join("bundle")];
    if cfg!(windows) {
        roots.push(home.join("Desktop").join("Tor Browser").join("Browser").join("TorBrowser"));
        let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|| home.clone());
        roots.push(local.join("Tor Browser").join("Browser").join("TorBrowser"));
    } else if cfg!(target_os = "macos") {
        roots.push(PathBuf::from("/Applications/Tor Browser.app/Contents"));
        roots.push(home.join("Applications/Tor Browser.app/Contents"));
    }
    Ok(roots.iter().filter(|r| r.is_dir()).find_map(|r| find_in(r, name, 8)))
}

/// `_bundle_url`: the stable expert bundle for this system on the official download page.
pub fn bundle_url(html: &str, system: &str, machine: &str) -> Result<String> {
    let arch = match machine.to_ascii_lowercase().as_str() {
        "amd64" | "x86_64" => "x86_64",
        "arm64" | "aarch64" => "aarch64",
        "i386" | "i686" | "x86" => "i686",
        other => bail!("Tor automatic installation does not support {system}/{other}."),
    };
    let file_re = regex::Regex::new(&format!(r"^tor-expert-bundle-{system}-{arch}-[0-9.]+\.tar\.gz$"))
        .expect("valid regex");
    let href_re = regex::Regex::new(r#"href=["']([^"']+)["']"#).expect("valid regex");
    let page = url::Url::parse(DOWNLOAD_PAGE).expect("valid url");
    for cap in href_re.captures_iter(html) {
        let Ok(url) = page.join(&cap[1]) else { continue };
        let name = url.path().rsplit('/').next().unwrap_or("");
        // Stable column appears before alpha on the official page.
        if url.scheme() == "https" && url.host_str() == Some("dist.torproject.org") && file_re.is_match(name) {
            return Ok(url.to_string());
        }
    }
    bail!("No stable Tor expert bundle found for {system}/{arch}.")
}

fn system_name() -> &'static str {
    if cfg!(windows) {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    }
}

/// Unpack the bundle like `tarfile`'s "data" filter: files, folders and links that stay inside
/// `destination`; anything else stops the install.
fn extract_bundle(archive: &Path, destination: &Path) -> Result<()> {
    use std::path::Component;
    let file = std::fs::File::open(archive)?;
    let mut bundle = tar::Archive::new(flate2::read::GzDecoder::new(file));
    for entry in bundle.entries()? {
        let mut entry = entry?;
        let kind = entry.header().entry_type();
        if kind.is_pax_global_extensions() || kind.is_pax_local_extensions() {
            continue;
        }
        if kind.is_symlink() || kind.is_hard_link() {
            let target = entry.link_name()?.map(|t| t.into_owned()).unwrap_or_default();
            let inside = !target.as_os_str().is_empty()
                && target.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
            if !inside {
                bail!("Unsafe entry in Tor archive.");
            }
        } else if !(kind.is_file() || kind.is_dir()) {
            bail!("Unsafe entry in Tor archive.");
        }
        if !entry.unpack_in(destination)? {
            bail!("Unsafe entry in Tor archive.");
        }
    }
    Ok(())
}

/// `ensure_tor_installed`: an existing Tor, else the official expert bundle (downloaded directly,
/// never through a proxy) unpacked into [`tor_root`]`/bundle`.
async fn ensure_tor_installed(on_delta: Option<&StreamCallback>) -> Result<PathBuf> {
    if let Some(binary) = find_binary()? {
        log(on_delta, format!("📍 Found existing Tor installation: {}", binary.display()));
        return Ok(binary);
    }
    log(on_delta, "Tor was not found; downloading the official expert bundle...");
    let root = tor_root();
    std::fs::create_dir_all(&root)?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(30))
        .build()?;
    let html = client
        .get(DOWNLOAD_PAGE)
        .timeout(Duration::from_secs(30))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    let url = bundle_url(&html, system_name(), std::env::consts::ARCH)?;
    let stage = root.join(format!("stage-{}", random_identity()));
    std::fs::create_dir_all(&stage)?;
    let result = async {
        let archive = stage.join("tor.tar.gz");
        let mut resp = client.get(&url).send().await?.error_for_status()?;
        {
            let mut out = std::fs::File::create(&archive)?;
            while let Some(chunk) = tokio::time::timeout(Duration::from_secs(60), resp.chunk())
                .await
                .map_err(|_| anyhow!("Tor download stalled"))??
            {
                out.write_all(&chunk)?;
            }
        }
        let extracted = stage.join("bundle");
        std::fs::create_dir_all(&extracted)?;
        let (a, e) = (archive.clone(), extracted.clone());
        tokio::task::spawn_blocking(move || extract_bundle(&a, &e)).await.map_err(|e| anyhow!("{e}"))??;
        if find_in(&extracted, exe_name(), 8).is_none() {
            bail!("The Tor expert bundle does not contain a Tor executable.");
        }
        let destination = root.join("bundle");
        if destination.exists() {
            // Preserve an incomplete previous install for inspection.
            std::fs::rename(&destination, root.join(format!("bundle-incomplete-{}", random_identity())))?;
        }
        std::fs::rename(&extracted, &destination)?;
        #[cfg(unix)]
        {
            if let Some(bin) = find_in(&destination, exe_name(), 8) {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755));
            }
        }
        Ok::<(), anyhow::Error>(())
    }
    .await;
    let _ = std::fs::remove_dir_all(&stage);
    result?;
    find_binary()?.ok_or_else(|| anyhow!("The Tor expert bundle does not contain a Tor executable."))
}

/// Whether an answer looks blocked (`ocagy_cli` / `opera_aria`: 403, 429, rate limit, captcha ...).
pub fn looks_blocked(text: &str) -> bool {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(r"(?i)\b(?:403|429)\b|rate.?limit|too many requests|captcha|cloudflare|access denied")
            .expect("valid regex")
    })
    .is_match(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_url_picks_the_stable_bundle_for_the_system() {
        let html = r#"<a href="https://dist.torproject.org/torbrowser/15.0/tor-expert-bundle-windows-x86_64-15.0.tar.gz">x</a>
            <a href="https://dist.torproject.org/torbrowser/15.5a1/tor-expert-bundle-windows-x86_64-15.5a1.tar.gz">alpha</a>
            <a href="https://evil.example/tor-expert-bundle-linux-x86_64-15.0.tar.gz">no</a>
            <a href='https://dist.torproject.org/torbrowser/15.0/tor-expert-bundle-linux-x86_64-15.0.tar.gz'>y</a>"#;
        assert_eq!(
            bundle_url(html, "windows", "AMD64").unwrap(),
            "https://dist.torproject.org/torbrowser/15.0/tor-expert-bundle-windows-x86_64-15.0.tar.gz"
        );
        assert_eq!(
            bundle_url(html, "linux", "x86_64").unwrap(),
            "https://dist.torproject.org/torbrowser/15.0/tor-expert-bundle-linux-x86_64-15.0.tar.gz"
        );
        assert!(bundle_url(html, "macos", "aarch64").is_err());
        assert!(bundle_url(html, "linux", "sparc").is_err());
    }

    #[test]
    fn torrc_isolates_requests_by_login_and_ends_with_the_app() {
        let rc = torrc(Path::new("/nonexistent/tor"), Path::new("/tmp/rt"), 9100, 9101);
        assert!(rc.contains("HTTPTunnelPort 127.0.0.1:9100 IsolateSOCKSAuth\n"));
        assert!(rc.contains("ControlPort 127.0.0.1:9101\nCookieAuthentication 1\n"));
        assert!(rc.contains("SocksPort 0\n"));
        assert!(rc.contains(&format!("__OwningControllerProcess {}", std::process::id())));
    }

    #[test]
    fn blocked_answers_are_recognised() {
        assert!(looks_blocked("HTTP 429 Too Many Requests"));
        assert!(looks_blocked("Cloudflare challenge"));
        assert!(!looks_blocked("HTTP 500 upstream error"));
    }
}
