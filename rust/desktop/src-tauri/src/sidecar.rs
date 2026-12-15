use serde::{Deserialize, Serialize};
use std::path::PathBuf;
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
    rust_shutdown: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

#[derive(Clone, Default)]
pub struct SidecarState(Arc<Inner>);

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

    /// Boot the embedded Rust engine in-process.
    /// `data_dir` is the app's own data folder (Tauri `app_data_dir()`, `io.glossarion.rust`), never
    /// Python Glossarion's `~/.glossarion`; an absolute `GLOSSARION_DATA_DIR` may point it elsewhere.
    pub fn start(&self, data_dir: PathBuf) {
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
        // the window asks before every one-time download (never downloads unasked)
        glossarion_server::expect_desktop_client();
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
    }
}
