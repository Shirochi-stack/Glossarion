use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Connection {
    pub port: u16,
    pub token: String,
}

#[derive(Default)]
struct Inner {
    result: Mutex<Option<Result<Connection, String>>>,
    ready: Condvar,
    child: Mutex<Option<Child>>,
    rust_shutdown: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

#[derive(Clone, Default)]
pub struct SidecarState(Arc<Inner>);

#[derive(Deserialize)]
struct Handshake {
    event: String,
    port: u16,
    token: String,
}

/// Where the Python modules live: `GLOSSARION_SRC` or `<repo>/src` (dev checkout).
fn source_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("GLOSSARION_SRC") {
        return PathBuf::from(dir);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("src")
}

fn resolve_python_in_dir(dir: &std::path::Path) -> Option<PathBuf> {
    let candidates: &[&str] = if cfg!(windows) {
        &["Scripts/python.exe", "python.exe"]
    } else {
        &["bin/python", "bin/python3"]
    };
    for rel in candidates {
        let cand = dir.join(rel);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Prefer an active or repo-local virtualenv so Glossarion's full deps (tiktoken, openai,
/// google-genai, etc.) are always available on Linux/macOS/Windows.
fn python() -> String {
    if let Ok(p) = std::env::var("GLOSSARION_PYTHON") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            let pb = PathBuf::from(trimmed);
            if pb.is_dir() {
                if let Some(found) = resolve_python_in_dir(&pb) {
                    return found.to_string_lossy().into_owned();
                }
            }
            return trimmed.to_string();
        }
    }
    for env_var in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Ok(venv) = std::env::var(env_var) {
            if let Some(found) = resolve_python_in_dir(&PathBuf::from(venv)) {
                return found.to_string_lossy().into_owned();
            }
        }
    }
    let src = source_dir();
    let mut roots: Vec<PathBuf> = vec![src.clone()];
    let mut cur = src.parent();
    for _ in 0..3 {
        if let Some(p) = cur {
            roots.push(p.to_path_buf());
            cur = p.parent();
        }
    }
    for root in roots {
        for name in ["venv", ".venv", "env", ".env"] {
            if let Some(found) = resolve_python_in_dir(&root.join(name)) {
                return found.to_string_lossy().into_owned();
            }
        }
    }
    if cfg!(windows) { "python".into() } else { "python3".into() }
}

/// A fresh bearer token per launch: 32 random bytes (OS-seeded CSPRNG), hex encoded.
fn session_token() -> String {
    let bytes: [u8; 32] = rand::random();
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

impl SidecarState {
    fn publish(&self, value: Result<Connection, String>) {
        *self.0.result.lock().unwrap() = Some(value);
        self.0.ready.notify_all();
    }

    /// Boot the embedded Rust engine by default (or legacy Python sidecar if `GLOSSARION_ENGINE=python`).
    /// `data_dir` is the app's own data folder (Tauri `app_data_dir()`, `io.glossarion.rust`), never
    /// Python Glossarion's `~/.glossarion`; an absolute `GLOSSARION_DATA_DIR` may point it elsewhere.
    pub fn start(&self, data_dir: PathBuf) {
        if std::env::var("GLOSSARION_ENGINE")
            .map(|v| v.eq_ignore_ascii_case("python"))
            .unwrap_or(false)
        {
            self.start_python_sidecar();
            return;
        }
        self.start_embedded_rust(data_dir);
    }

    fn start_embedded_rust(&self, app_data_dir: PathBuf) {
        let t0 = std::time::Instant::now();
        eprintln!("[glossarion-engine] starting embedded Rust engine in-process");
        let rt = match tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                return self.publish(Err(format!("Failed to start Tokio runtime: {e}")));
            }
        };
        let data_dir = std::env::var("GLOSSARION_DATA_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or(app_data_dir);
        eprintln!("[glossarion-engine] data folder: {}", data_dir.display());
        let token = session_token();
        let bind_addr: std::net::SocketAddr = "127.0.0.1:0".parse().unwrap();
        let (addr, server_task) = match rt.block_on(glossarion_server::start_server(
            &data_dir,
            bind_addr,
            token.clone(),
        )) {
            Ok(h) => h,
            Err(e) => {
                return self.publish(Err(format!("Failed to start Rust engine: {e}")));
            }
        };
        eprintln!(
            "[glossarion-engine] ready on http://127.0.0.1:{} in {} ms",
            addr.port(),
            t0.elapsed().as_millis()
        );
        let conn = Connection {
            port: addr.port(),
            token,
        };
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        *self.0.rust_shutdown.lock().unwrap() = Some(Box::new(move || {
            server_task.abort();
            let _ = tx.send(());
        }));
        self.publish(Ok(conn));
        // Keep the Tokio runtime alive on this helper thread until kill() signals shutdown.
        let _ = rx.recv();
        drop(rt);
    }

    fn start_python_sidecar(&self) {
        let py = python();
        eprintln!("[glossarion-sidecar] launching with Python: {py}");
        let mut cmd = Command::new(&py);
        cmd.args(["-m", "sidecar.server", "--exit-on-stdin-close"])
            .env("PYTHONUNBUFFERED", "1")
            .current_dir(source_dir())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        // If `py` lives inside a virtualenv, propagate VIRTUAL_ENV and PATH for child tools.
        let py_path = PathBuf::from(&py);
        if let Some(bin_dir) = py_path.parent() {
            if let Some(venv_root) = bin_dir.parent() {
                if venv_root.join("pyvenv.cfg").is_file() {
                    cmd.env("VIRTUAL_ENV", venv_root);
                    let sep = if cfg!(windows) { ";" } else { ":" };
                    let old_path = std::env::var("PATH").unwrap_or_default();
                    cmd.env("PATH", format!("{}{sep}{old_path}", bin_dir.display()));
                }
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => return self.publish(Err(format!("Could not start the Python engine ({py}): {e}"))),
        };
        let stdout = child.stdout.take();
        *self.0.child.lock().unwrap() = Some(child);
        let Some(stdout) = stdout else {
            return self.publish(Err("The engine has no stdout".into()));
        };
        // Keep draining stdout for the sidecar's whole life: a closed pipe would make the
        // backend's own prints raise BrokenPipe in the middle of a job.
        let mut announced = false;
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if announced {
                continue;
            }
            if let Ok(h) = serde_json::from_str::<Handshake>(&line) {
                if h.event == "ready" {
                    announced = true;
                    self.publish(Ok(Connection { port: h.port, token: h.token }));
                }
            }
        }
        if self.0.result.lock().unwrap().is_none() {
            self.publish(Err("The engine exited before it was ready".into()));
        }
    }

    pub fn wait_ready(&self, timeout: Duration) -> Result<Connection, String> {
        let guard = self.0.result.lock().unwrap();
        let (guard, _) = self
            .0
            .ready
            .wait_timeout_while(guard, timeout, |r| r.is_none())
            .unwrap();
        guard.clone().unwrap_or_else(|| Err("Timed out waiting for the engine".into()))
    }

    pub fn kill(&self) {
        if let Some(shutdown) = self.0.rust_shutdown.lock().unwrap().take() {
            shutdown();
        }
        if let Some(mut child) = self.0.child.lock().unwrap().take() {
            drop(child.stdin.take());
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
