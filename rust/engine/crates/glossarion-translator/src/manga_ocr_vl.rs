//! PaddleOCR-VL 1.8 (`paddleocr-vl` OCR provider): a vision-language OCR model in GGUF form, served by
//! llama.cpp's `llama-server` on the CPU. Like the other local OCR providers it reads one region crop
//! at a time and returns one text per region.
//!
//! Nothing ships with the app: the model and its vision projector are catalog models (`manga.rs`,
//! `paddleocr_vl`) and the official llama.cpp CPU build for this machine is downloaded next to them
//! (`models/manga/paddleocr-vl/llama.cpp-<build>/`), both pinned by size and SHA-256 and fetched with
//! the Manga tab's "Download dependencies". Intel Macs have no CPU build, so the provider is shown
//! disabled there.
//!
//! One server per process: started on the first read (`--host 127.0.0.1`, a free port, no console
//! window on Windows), reused by every later read and stopped when the last reader holding it is
//! dropped (the model cache is replaced or unloaded).

use anyhow::{anyhow, Result};
use base64::Engine as _;
use image::RgbImage;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// The llama.cpp release the provider runs.
pub const LLAMA_BUILD: &str = "b13526";

/// The catalog model of the GGUF files.
pub const MODEL_ID: &str = "paddleocr_vl";

/// Shown on machines with no llama.cpp CPU build (Intel Macs).
pub const INTEL_MAC_REASON: &str = "PaddleOCR-VL needs llama.cpp, which has no CPU build for this machine (Intel Macs). Choose Qota-OCR or PP-OCRv5 Korean instead.";

/// How long the server may take to load the model before the read fails.
const START_TIMEOUT: Duration = Duration::from_secs(300);
/// How long one region's read may take.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
const MARKER_FILE: &str = "installed.json";

/// One official llama.cpp CPU release archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LlamaAsset {
    pub os: &'static str,
    pub arch: &'static str,
    pub archive: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub const LLAMA_ASSETS: &[LlamaAsset] = &[
    LlamaAsset {
        os: "windows",
        arch: "x86_64",
        archive: "llama-b13526-bin-win-cpu-x64.zip",
        size: 27_726_376,
        sha256: "143ba3c139075cff930f65b2a8a042e4fdfbb1494df7d594e785d2d8a5477be2",
    },
    LlamaAsset {
        os: "macos",
        arch: "aarch64",
        archive: "llama-b13526-bin-macos-arm64.tar.gz",
        size: 17_859_127,
        sha256: "4e5908c1dcbea76e7465485be630e2799a56dab5015f1fbed447546a7f7c40d5",
    },
    LlamaAsset {
        os: "linux",
        arch: "x86_64",
        archive: "llama-b13526-bin-ubuntu-x64.tar.gz",
        size: 24_795_142,
        sha256: "517848f4ca9a4cee721bbfda48c410cc899716a2832d7dfb4edb7f57fdddde96",
    },
    LlamaAsset {
        os: "linux",
        arch: "aarch64",
        archive: "llama-b13526-bin-ubuntu-arm64.tar.gz",
        size: 20_202_897,
        sha256: "1c2bbfd50c50816ebc8e88f0639c0c8e45bf71399c29a9ffbb97a41476ef0bbb",
    },
];

impl LlamaAsset {
    pub fn url(&self) -> String {
        format!("https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/{}", self.archive)
    }
}

/// The llama.cpp archive for a platform (`std::env::consts` names).
pub fn llama_asset_for(os: &str, arch: &str) -> Option<&'static LlamaAsset> {
    LLAMA_ASSETS.iter().find(|a| a.os == os && a.arch == arch)
}

pub fn current_llama_asset() -> Option<&'static LlamaAsset> {
    llama_asset_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// Why PaddleOCR-VL cannot run on a platform (`None`: it can).
pub fn unsupported_reason_for(os: &str, arch: &str) -> Option<String> {
    if llama_asset_for(os, arch).is_some() {
        return None;
    }
    if os == "macos" {
        return Some(INTEL_MAC_REASON.to_string());
    }
    Some(format!(
        "PaddleOCR-VL needs llama.cpp, which has no CPU build for this machine ({os} {arch}). Choose Qota-OCR or PP-OCRv5 Korean instead."
    ))
}

pub fn unsupported_reason() -> Option<String> {
    unsupported_reason_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// `models/manga/paddleocr-vl/`.
pub fn vl_root(data_dir: &Path) -> PathBuf {
    crate::manga::manga_models_dir(data_dir).join("paddleocr-vl")
}

/// `models/manga/paddleocr-vl/llama.cpp-<build>/`: the unpacked release.
pub fn llama_dir(data_dir: &Path) -> PathBuf {
    vl_root(data_dir).join(format!("llama.cpp-{LLAMA_BUILD}"))
}

pub fn server_file_name() -> &'static str {
    if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    }
}

/// The first file named `name` anywhere under `dir` (breadth first).
pub fn find_file(dir: &Path, name: &str) -> Option<PathBuf> {
    let mut queue = vec![dir.to_path_buf()];
    while !queue.is_empty() {
        let mut next = Vec::new();
        for d in queue {
            let Ok(entries) = std::fs::read_dir(&d) else { continue };
            let mut entries: Vec<_> = entries.flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                let p = e.path();
                if p.is_dir() {
                    next.push(p);
                } else if e.file_name().to_string_lossy() == name {
                    return Some(p);
                }
            }
        }
        queue = next;
    }
    None
}

/// The installed `llama-server` (its folder is complete: the marker is written last).
pub fn installed_server(data_dir: &Path) -> Option<PathBuf> {
    let dir = llama_dir(data_dir);
    if !dir.join(MARKER_FILE).is_file() {
        return None;
    }
    find_file(&dir, server_file_name())
}

/// Bytes still to download for llama.cpp (0 when installed or when there is no build).
pub fn llama_download_bytes(data_dir: &Path) -> u64 {
    if installed_server(data_dir).is_some() {
        return 0;
    }
    current_llama_asset().map(|a| a.size).unwrap_or(0)
}

/// Download, check and unpack this machine's llama.cpp CPU build (no-op when installed).
pub async fn install_llama(
    client: &reqwest::Client,
    data_dir: &Path,
    cancel: &CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
    on_phase: &(dyn Fn(&str) + Sync),
) -> Result<PathBuf> {
    if let Some(exe) = installed_server(data_dir) {
        return Ok(exe);
    }
    let asset = current_llama_asset().ok_or_else(|| anyhow!(unsupported_reason().unwrap_or_default()))?;
    let root = vl_root(data_dir);
    let downloads = root.join(".downloads");
    std::fs::create_dir_all(&downloads)?;
    let archive = downloads.join(asset.archive);
    crate::manga_deps::download_verified(client, &asset.url(), &archive, Some(asset.size), Some(asset.sha256), cancel, on_bytes).await?;
    on_phase("unpacking");
    let (a, dest) = (archive.clone(), llama_dir(data_dir));
    let exe = tokio::task::spawn_blocking(move || unpack_llama(&a, asset, &dest))
        .await
        .map_err(|e| anyhow!("unpacking llama.cpp stopped: {e}"))??;
    let _ = std::fs::remove_file(&archive);
    let _ = std::fs::remove_dir(&downloads);
    Ok(exe)
}

/// Unpack a checked archive into a staging folder next to `dest` (paths kept, nothing outside the
/// folder), make `llama-server` executable, write the marker and rename the folder into place.
pub(crate) fn unpack_llama(archive: &Path, asset: &LlamaAsset, dest: &Path) -> Result<PathBuf> {
    let parent = dest.parent().ok_or_else(|| anyhow!("no parent folder for {}", dest.display()))?;
    std::fs::create_dir_all(parent)?;
    let staging = parent.join(format!(
        "{}.staging",
        dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    ));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    std::fs::create_dir_all(&staging)?;
    let result = (|| -> Result<PathBuf> {
        if asset.archive.ends_with(".zip") {
            let mut zip = zip::ZipArchive::new(std::fs::File::open(archive)?)?;
            for i in 0..zip.len() {
                let mut entry = zip.by_index(i)?;
                let Some(rel) = entry.enclosed_name() else { continue };
                let out = staging.join(rel);
                if entry.is_dir() {
                    std::fs::create_dir_all(&out)?;
                    continue;
                }
                if !entry.is_file() {
                    continue;
                }
                if let Some(p) = out.parent() {
                    std::fs::create_dir_all(p)?;
                }
                let mut f = std::fs::File::create(&out)?;
                std::io::copy(&mut entry, &mut f)?;
            }
        } else {
            let gz = flate2::read::GzDecoder::new(std::fs::File::open(archive)?);
            let mut tar = tar::Archive::new(gz);
            tar.set_preserve_permissions(true);
            for entry in tar.entries()? {
                // unpack_in refuses paths that leave the folder; links keep the .so names working
                entry?.unpack_in(&staging)?;
            }
        }
        let exe = find_file(&staging, server_file_name())
            .ok_or_else(|| anyhow!("{} is not in {}", server_file_name(), asset.archive))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755))?;
        }
        let marker = json!({ "build": LLAMA_BUILD, "archive": asset.archive, "sha256": asset.sha256 });
        std::fs::write(staging.join(MARKER_FILE), serde_json::to_vec_pretty(&marker)?)?;
        Ok(exe)
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(e);
    }
    if dest.exists() {
        std::fs::remove_dir_all(dest)?;
    }
    std::fs::rename(&staging, dest)?;
    find_file(dest, server_file_name()).ok_or_else(|| anyhow!("{} vanished after unpacking", server_file_name()))
}

// ---------------------------------------------------------------------------------------------
// The server and the requests
// ---------------------------------------------------------------------------------------------

/// The `llama-server` arguments for a model, its projector and a port.
pub fn server_args(model: &Path, mmproj: &Path, port: u16) -> Vec<String> {
    vec![
        "--model".into(),
        model.to_string_lossy().into_owned(),
        "--mmproj".into(),
        mmproj.to_string_lossy().into_owned(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "--ctx-size".into(),
        "4096".into(),
        "--parallel".into(),
        "1".into(),
        "--temp".into(),
        "0".into(),
    ]
}

/// The chat completion request of one region (the crop as a PNG data URL, then "OCR:").
pub fn request_body(png_base64: &str) -> Value {
    json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png_base64}")}},
                {"type": "text", "text": "OCR:"}
            ]
        }],
        "temperature": 0,
        "max_tokens": 512
    })
}

/// The text of a chat completion response with every whitespace run collapsed to one space; `None`
/// when it is empty.
pub fn response_text(resp: &Value) -> Option<String> {
    let content = resp.pointer("/choices/0/message/content")?.as_str()?;
    let text = content.split_whitespace().collect::<Vec<_>>().join(" ");
    (!text.is_empty()).then_some(text)
}

/// Run `fut` to completion from blocking code (the OCR runs in `spawn_blocking`); a small runtime of
/// its own when there is no Tokio runtime.
fn block_on<F: std::future::Future>(fut: F) -> Result<F::Output> {
    match tokio::runtime::Handle::try_current() {
        Ok(h) => Ok(h.block_on(fut)),
        Err(_) => Ok(tokio::runtime::Builder::new_current_thread().enable_all().build()?.block_on(fut)),
    }
}

struct LlamaServer {
    child: Mutex<Child>,
    port: u16,
    model: PathBuf,
    mmproj: PathBuf,
}

impl LlamaServer {
    fn alive(&self) -> bool {
        self.child.lock().map(|mut c| matches!(c.try_wait(), Ok(None))).unwrap_or(false)
    }

    fn start(exe: &Path, model: &Path, mmproj: &Path, log: &Path) -> Result<Self> {
        let port = std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let mut cmd = Command::new(exe);
        cmd.args(server_args(model, mmproj, port)).stdin(Stdio::null()).stdout(Stdio::null());
        match std::fs::File::create(log) {
            Ok(f) => cmd.stderr(Stdio::from(f)),
            Err(_) => cmd.stderr(Stdio::null()),
        };
        if let Some(dir) = exe.parent() {
            cmd.current_dir(dir);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // CREATE_NO_WINDOW
            cmd.creation_flags(0x0800_0000);
        }
        let child = cmd.spawn().map_err(|e| anyhow!("llama-server could not start ({}): {e}", exe.display()))?;
        let server = Self { child: Mutex::new(child), port, model: model.to_path_buf(), mmproj: mmproj.to_path_buf() };
        server.wait_ready(log)?;
        Ok(server)
    }

    /// Wait for `GET /health` to answer 200, failing at once when the process exits.
    fn wait_ready(&self, log: &Path) -> Result<()> {
        let client = reqwest::Client::builder().timeout(Duration::from_secs(5)).build()?;
        let url = format!("http://127.0.0.1:{}/health", self.port);
        let started = Instant::now();
        loop {
            if let Ok(mut c) = self.child.lock() {
                if let Ok(Some(status)) = c.try_wait() {
                    return Err(anyhow!("llama-server stopped while loading PaddleOCR-VL ({status}): {}", log_tail(log)));
                }
            }
            let ok = block_on(async { client.get(&url).send().await.map(|r| r.status().as_u16() == 200).unwrap_or(false) })?;
            if ok {
                return Ok(());
            }
            if started.elapsed() > START_TIMEOUT {
                return Err(anyhow!("llama-server did not get ready in {} s: {}", START_TIMEOUT.as_secs(), log_tail(log)));
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        if let Ok(mut c) = self.child.lock() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn log_tail(log: &Path) -> String {
    let text = std::fs::read_to_string(log).unwrap_or_default();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let tail = lines[lines.len().saturating_sub(5)..].join(" | ");
    if tail.is_empty() {
        format!("no output (log: {})", log.display())
    } else {
        tail
    }
}

/// The server every reader of this process shares while one holds it.
static SHARED_SERVER: Mutex<Weak<LlamaServer>> = Mutex::new(Weak::new());

/// The PaddleOCR-VL reader (`paddleocr-vl`).
pub struct PaddleOcrVl {
    exe: PathBuf,
    model: PathBuf,
    mmproj: PathBuf,
    log: PathBuf,
    server: Mutex<Option<Arc<LlamaServer>>>,
    client: reqwest::Client,
}

impl PaddleOcrVl {
    /// The downloaded llama-server and model files; the server starts on the first read.
    pub fn load(data_dir: &Path) -> Result<Self> {
        let exe = installed_server(data_dir).ok_or_else(|| anyhow!("llama.cpp is not installed (Manga > Download dependencies)"))?;
        if !crate::manga::model_installed(data_dir, MODEL_ID) {
            return Err(anyhow!("the PaddleOCR-VL model is not installed (Manga > Download dependencies)"));
        }
        let file = |i| crate::manga::model_file_path(data_dir, MODEL_ID, i).unwrap_or_default();
        Ok(Self {
            exe,
            model: file(0),
            mmproj: file(1),
            log: vl_root(data_dir).join("llama-server.log"),
            server: Mutex::new(None),
            client: reqwest::Client::builder().timeout(REQUEST_TIMEOUT).build()?,
        })
    }

    fn server(&self) -> Result<Arc<LlamaServer>> {
        let mut slot = self.server.lock().map_err(|_| anyhow!("PaddleOCR-VL server lock poisoned"))?;
        if let Some(s) = slot.as_ref().filter(|s| s.alive()) {
            return Ok(s.clone());
        }
        let mut shared = SHARED_SERVER.lock().map_err(|_| anyhow!("PaddleOCR-VL server lock poisoned"))?;
        let server = match shared.upgrade().filter(|s| s.alive() && s.model == self.model && s.mmproj == self.mmproj) {
            Some(s) => s,
            None => {
                let s = Arc::new(LlamaServer::start(&self.exe, &self.model, &self.mmproj, &self.log)?);
                *shared = Arc::downgrade(&s);
                s
            }
        };
        *slot = Some(server.clone());
        Ok(server)
    }

    /// The region's text (confidence 1.0), `None` when the model returned nothing.
    pub fn recognize_scored(&self, crop: &RgbImage) -> Result<Option<(String, f64)>> {
        if crop.width() == 0 || crop.height() == 0 {
            return Ok(None);
        }
        let mut png = Vec::new();
        crop.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)?;
        let body = request_body(&base64::engine::general_purpose::STANDARD.encode(&png));
        let server = self.server()?;
        let url = format!("http://127.0.0.1:{}/v1/chat/completions", server.port);
        let client = self.client.clone();
        let resp: Value = block_on(async move {
            let r = client.post(&url).json(&body).send().await.map_err(|e| anyhow!("PaddleOCR-VL request failed: {e}"))?;
            let status = r.status();
            if !status.is_success() {
                let text = r.text().await.unwrap_or_default();
                return Err(anyhow!("llama-server answered HTTP {status}: {}", text.chars().take(300).collect::<String>()));
            }
            r.json::<Value>().await.map_err(|e| anyhow!("bad llama-server response: {e}"))
        })??;
        Ok(response_text(&resp).map(|t| (t, 1.0)))
    }

    pub fn recognize(&self, crop: &RgbImage) -> Result<String> {
        Ok(self.recognize_scored(crop)?.map(|(t, _)| t).unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn each_machine_gets_its_own_pinned_build() {
        let pick = |os, arch| llama_asset_for(os, arch).map(|a| a.archive);
        assert_eq!(pick("windows", "x86_64"), Some("llama-b13526-bin-win-cpu-x64.zip"));
        assert_eq!(pick("macos", "aarch64"), Some("llama-b13526-bin-macos-arm64.tar.gz"));
        assert_eq!(pick("linux", "x86_64"), Some("llama-b13526-bin-ubuntu-x64.tar.gz"));
        assert_eq!(pick("linux", "aarch64"), Some("llama-b13526-bin-ubuntu-arm64.tar.gz"));
        assert_eq!(pick("macos", "x86_64"), None);
        assert_eq!(pick("windows", "aarch64"), None);
        for a in LLAMA_ASSETS {
            assert!(a.archive.contains(LLAMA_BUILD));
            assert_eq!(a.sha256.len(), 64);
            assert!(a.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
            assert!(a.size > 10_000_000);
            assert_eq!(a.url(), format!("https://github.com/ggml-org/llama.cpp/releases/download/b13526/{}", a.archive));
        }
        assert_eq!(llama_asset_for("windows", "x86_64").unwrap().size, 27_726_376);
    }

    #[test]
    fn intel_macs_get_the_reason() {
        assert_eq!(unsupported_reason_for("macos", "x86_64").as_deref(), Some(INTEL_MAC_REASON));
        assert!(unsupported_reason_for("macos", "aarch64").is_none());
        assert!(unsupported_reason_for("windows", "x86_64").is_none());
        let other = unsupported_reason_for("windows", "aarch64").unwrap();
        assert!(other.contains("windows aarch64") && other.contains("Qota-OCR"), "{other}");
    }

    #[test]
    fn the_request_matches_the_python_side() {
        let body = request_body("QUJD");
        assert_eq!(
            body,
            json!({
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
                    {"type": "text", "text": "OCR:"}
                ]}],
                "temperature": 0,
                "max_tokens": 512
            })
        );
        let args = server_args(Path::new("m.gguf"), Path::new("p.gguf"), 4321);
        assert_eq!(
            args.join(" "),
            "--model m.gguf --mmproj p.gguf --host 127.0.0.1 --port 4321 --ctx-size 4096 --parallel 1 --temp 0"
        );
    }

    #[test]
    fn the_response_text_collapses_whitespace() {
        let r = json!({"choices": [{"message": {"content": "  안녕\n\n하세요\t world  "}}]});
        assert_eq!(response_text(&r).as_deref(), Some("안녕 하세요 world"));
        assert_eq!(response_text(&json!({"choices": [{"message": {"content": " \n "}}]})), None);
        assert_eq!(response_text(&json!({})), None);
    }

    #[test]
    fn nothing_is_installed_in_a_new_data_folder() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(installed_server(tmp.path()).is_none());
        assert_eq!(llama_download_bytes(tmp.path()), current_llama_asset().map(|a| a.size).unwrap_or(0));
        assert!(PaddleOcrVl::load(tmp.path()).is_err());
    }

    #[test]
    fn unpack_keeps_folders_and_finds_the_server() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = llama_dir(tmp.path());
        let exe = server_file_name();
        // zip with the server in a subfolder
        let zpath = tmp.path().join("l.zip");
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&zpath).unwrap());
            let o = zip::write::SimpleFileOptions::default();
            for (n, b) in [(format!("build/bin/{exe}"), b"exe".as_slice()), ("build/bin/ggml.dll".into(), b"dll".as_slice()), ("LICENSE".into(), b"l".as_slice())] {
                z.start_file(n, o).unwrap();
                z.write_all(b).unwrap();
            }
            z.finish().unwrap();
        }
        let asset = LlamaAsset { os: "x", arch: "y", archive: "l.zip", size: 0, sha256: "" };
        let got = unpack_llama(&zpath, &asset, &dest).unwrap();
        assert_eq!(got, dest.join("build").join("bin").join(exe));
        assert!(dest.join("build/bin/ggml.dll").is_file() && dest.join("LICENSE").is_file());
        assert_eq!(installed_server(tmp.path()), Some(got));
        assert_eq!(llama_download_bytes(tmp.path()), 0);

        // tar.gz
        let tpath = tmp.path().join("l.tar.gz");
        {
            let gz = flate2::write::GzEncoder::new(std::fs::File::create(&tpath).unwrap(), flate2::Compression::fast());
            let mut t = tar::Builder::new(gz);
            let mut h = tar::Header::new_gnu();
            h.set_size(3);
            h.set_mode(0o644);
            h.set_cksum();
            t.append_data(&mut h, format!("llama-b13526/{exe}"), b"bin".as_slice()).unwrap();
            t.into_inner().unwrap().finish().unwrap();
        }
        let asset = LlamaAsset { archive: "l.tar.gz", ..asset };
        let got = unpack_llama(&tpath, &asset, &dest).unwrap();
        assert_eq!(std::fs::read(&got).unwrap(), b"bin");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&got).unwrap().permissions().mode() & 0o777, 0o755);
        }

        // no server in the archive: an error and no staging folder left
        let zpath2 = tmp.path().join("bad.zip");
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&zpath2).unwrap());
            z.start_file("README.md", zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(b"x").unwrap();
            z.finish().unwrap();
        }
        let bad = LlamaAsset { archive: "bad.zip", ..asset };
        assert!(unpack_llama(&zpath2, &bad, &dest).is_err());
        assert!(!vl_root(tmp.path()).join(format!("llama.cpp-{LLAMA_BUILD}.staging")).exists());
    }

    /// The real llama.cpp download of this machine: size and SHA-256 checked, unpacked, and the server
    /// answers `--version`. Set GLOSSARION_TEST_LLAMA_DATA to a data folder to keep it.
    #[tokio::test]
    #[ignore = "downloads llama.cpp (20-28 MB)"]
    async fn llama_cpp_downloads_unpacks_and_runs() {
        let Some(_) = current_llama_asset() else { return };
        let tmp = tempfile::tempdir().unwrap();
        let data = std::env::var("GLOSSARION_TEST_LLAMA_DATA").map(PathBuf::from).unwrap_or_else(|_| tmp.path().to_path_buf());
        let client = crate::manga_deps::download_client();
        let exe = install_llama(&client, &data, &CancellationToken::new(), &mut |_| {}, &|_| {}).await.unwrap();
        assert_eq!(installed_server(&data), Some(exe.clone()));
        let out = Command::new(&exe).arg("--version").output().unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        println!("{}: {text}", exe.display());
        assert!(text.contains("13526"), "{text}");
    }

    /// The real llama.cpp build and PaddleOCR-VL files on a crop: set GLOSSARION_TEST_VL_DATA to a data
    /// folder whose `models/manga` holds the downloads (Download dependencies puts them there) and
    /// GLOSSARION_TEST_VL_IMAGE to an image.
    #[test]
    #[ignore = "needs GLOSSARION_TEST_VL_DATA and GLOSSARION_TEST_VL_IMAGE (1.8 GB of downloads)"]
    fn paddleocr_vl_reads_a_real_crop() {
        let data = PathBuf::from(std::env::var("GLOSSARION_TEST_VL_DATA").unwrap());
        let img = image::open(std::env::var("GLOSSARION_TEST_VL_IMAGE").unwrap()).unwrap().to_rgb8();
        let vl = PaddleOcrVl::load(&data).unwrap();
        let read = vl.recognize_scored(&img).unwrap();
        println!("PaddleOCR-VL read: {read:?}");
        assert!(read.is_some());
    }
}
