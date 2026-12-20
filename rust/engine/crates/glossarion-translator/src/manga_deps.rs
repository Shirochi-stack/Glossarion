//! Runtime dependencies of the manga pipeline: the ONNX Runtime shared library and the local models
//! the chosen manga settings use (`manga_options::required_models`: the chosen RT-DETR export, a local
//! OCR model, a local inpainter; none at all with image edit cleaning, a cloud OCR and no detector).
//! Nothing of this ships in the release bundles:
//! the user downloads it from the Manga tab ("Download dependencies") into the app's data folder.
//!
//! - ONNX Runtime: the official `microsoft/onnxruntime` release archive for this OS and architecture,
//!   checked against the SHA-256 pinned below, unpacked into `deps/onnxruntime/<version>/`.
//! - Models: `models/manga/` (the folder the On-Demand Models panel already uses), checked against
//!   the Hugging Face LFS SHA-256 pinned in `manga.rs`.
//!
//! Downloads go to `.part` files that resume with an HTTP range request after a cancel or a dropped
//! connection. A file only gets its final name after its size and checksum match, and the runtime
//! folder only appears (renamed from a staging folder, marker file written last) once it is complete,
//! so a failed or cancelled run never leaves a half-installed dependency behind.
//!
//! CPU or GPU (`compute.rs`, the choice the welcome screen's PyTorch row sets): GPU downloads the
//! official CUDA build (`deps/onnxruntime-gpu/<version>/`, Windows / Linux x64) and sessions ask for
//! the CUDA execution provider; on macOS the one official build carries CoreML, which GPU turns on.
//! When the GPU provider cannot start (no NVIDIA driver, CUDA 12 / cuDNN 9 missing) a session falls
//! back to the CPU and says so in the log. CUDA and cuDNN come from the PyTorch GPU download when it
//! is installed (Windows: every library ONNX Runtime asks for is in it), else from the system.

use crate::compute::{self, Device};
use crate::manga_settings::MangaSettings;
use anyhow::{anyhow, Result};
use futures::StreamExt;
use ort::session::Session;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::future::Future;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// The ONNX Runtime release that matches the `ort` crate in use (`ort` 2.0.0-rc.10 is built against
/// the ONNX Runtime 1.22 C API, `ort_sys::ORT_API_VERSION = 22`; an older library is refused).
pub const ORT_VERSION: &str = "1.22.0";


/// Shown wherever a feature needs ONNX Runtime before the user downloaded it.
pub const NOT_INSTALLED: &str =
    "ONNX Runtime is not installed. Open the Manga tab and click \"Download dependencies\".";

const MARKER_FILE: &str = "installed.json";

/// One official ONNX Runtime release archive and the files the app takes out of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OrtAsset {
    pub os: &'static str,
    pub arch: &'static str,
    /// File name on the GitHub release page.
    pub archive: &'static str,
    /// Size of the archive in bytes.
    pub size: u64,
    /// SHA-256 of the archive (GitHub publishes none for this release; computed once and pinned).
    pub sha256: &'static str,
    /// The shared library inside the archive; it keeps its file name in the runtime folder.
    pub library: &'static str,
    /// Other files to take out of the archive next to it.
    pub extra: &'static [&'static str],
    /// The CUDA build (`deps/onnxruntime-gpu/`); false for the CPU builds (macOS's carries CoreML).
    pub gpu: bool,
}

pub const ORT_ASSETS: &[OrtAsset] = &[
    OrtAsset {
        os: "windows",
        arch: "x86_64",
        archive: "onnxruntime-win-x64-1.22.0.zip",
        size: 72_368_545,
        sha256: "174c616efc0271194488642a72f1a514e01487da4dfe84c49296d66e40ebe0da",
        library: "onnxruntime-win-x64-1.22.0/lib/onnxruntime.dll",
        extra: &["onnxruntime-win-x64-1.22.0/lib/onnxruntime_providers_shared.dll"],
        gpu: false,
    },
    // CUDA 12 + cuDNN 9 builds (the TensorRT provider in the archive is left out).
    OrtAsset {
        os: "windows",
        arch: "x86_64",
        archive: "onnxruntime-win-x64-gpu-1.22.0.zip",
        size: 312_740_706,
        sha256: "5b5241716b2628c1ab5e79ee620be767531021149ee68f30fc46c16263fb94dd",
        library: "onnxruntime-win-x64-gpu-1.22.0/lib/onnxruntime.dll",
        extra: &[
            "onnxruntime-win-x64-gpu-1.22.0/lib/onnxruntime_providers_shared.dll",
            "onnxruntime-win-x64-gpu-1.22.0/lib/onnxruntime_providers_cuda.dll",
        ],
        gpu: true,
    },
    OrtAsset {
        os: "linux",
        arch: "x86_64",
        archive: "onnxruntime-linux-x64-gpu-1.22.0.tgz",
        size: 227_317_516,
        sha256: "2a19dbfa403672ec27378c3d40a68f793ac7a6327712cd0e8240a86be2b10c55",
        library: "onnxruntime-linux-x64-gpu-1.22.0/lib/libonnxruntime.so.1.22.0",
        extra: &[
            "onnxruntime-linux-x64-gpu-1.22.0/lib/libonnxruntime_providers_shared.so",
            "onnxruntime-linux-x64-gpu-1.22.0/lib/libonnxruntime_providers_cuda.so",
        ],
        gpu: true,
    },
    OrtAsset {
        os: "windows",
        arch: "aarch64",
        archive: "onnxruntime-win-arm64-1.22.0.zip",
        size: 73_055_483,
        sha256: "7008f7ff82f8e7de563a22f2b590e08e706a1289eba606b93de2b56edfb1e04b",
        library: "onnxruntime-win-arm64-1.22.0/lib/onnxruntime.dll",
        extra: &["onnxruntime-win-arm64-1.22.0/lib/onnxruntime_providers_shared.dll"],
        gpu: false,
    },
    OrtAsset {
        os: "linux",
        arch: "x86_64",
        archive: "onnxruntime-linux-x64-1.22.0.tgz",
        size: 7_798_730,
        sha256: "8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3",
        library: "onnxruntime-linux-x64-1.22.0/lib/libonnxruntime.so.1.22.0",
        extra: &[],
        gpu: false,
    },
    OrtAsset {
        os: "linux",
        arch: "aarch64",
        archive: "onnxruntime-linux-aarch64-1.22.0.tgz",
        size: 6_849_865,
        sha256: "bb76395092d150b52c7092dc6b8f2fe4d80f0f3bf0416d2f269193e347e24702",
        library: "onnxruntime-linux-aarch64-1.22.0/lib/libonnxruntime.so.1.22.0",
        extra: &[],
        gpu: false,
    },
    OrtAsset {
        os: "macos",
        arch: "aarch64",
        archive: "onnxruntime-osx-arm64-1.22.0.tgz",
        size: 25_943_843,
        sha256: "cab6dcbd77e7ec775390e7b73a8939d45fec3379b017c7cb74f5b204c1a1cc07",
        library: "onnxruntime-osx-arm64-1.22.0/lib/libonnxruntime.1.22.0.dylib",
        extra: &[],
        gpu: false,
    },
    OrtAsset {
        os: "macos",
        arch: "x86_64",
        archive: "onnxruntime-osx-x86_64-1.22.0.tgz",
        size: 27_889_590,
        sha256: "e4ec94a7696de74fb1b12846569aa94e499958af6ffa186022cfde16c9d617f0",
        library: "onnxruntime-osx-x86_64-1.22.0/lib/libonnxruntime.1.22.0.dylib",
        extra: &[],
        gpu: false,
    },
];

impl OrtAsset {
    pub fn url(&self) -> String {
        format!("https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/{}", self.archive)
    }

    /// The library's file name in the runtime folder.
    pub fn library_file(&self) -> &'static str {
        file_name_of(self.library)
    }
}

fn file_name_of(member: &str) -> &str {
    member.rsplit('/').next().unwrap_or(member)
}

/// The CPU build for a platform.
pub fn ort_asset_for(os: &str, arch: &str) -> Option<&'static OrtAsset> {
    ORT_ASSETS.iter().find(|a| a.os == os && a.arch == arch && !a.gpu)
}

/// The build for a platform and device: GPU picks the CUDA build where there is one; elsewhere
/// (macOS: CoreML is in the CPU build) the CPU build.
pub fn ort_asset_for_device(os: &str, arch: &str, device: Device) -> Option<&'static OrtAsset> {
    if device == Device::Gpu {
        if let Some(a) = ORT_ASSETS.iter().find(|a| a.os == os && a.arch == arch && a.gpu) {
            return Some(a);
        }
    }
    ort_asset_for(os, arch)
}

/// The CPU archive for the machine the app runs on (a universal macOS app picks its running half).
pub fn current_ort_asset() -> Option<&'static OrtAsset> {
    ort_asset_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// The archive the CPU / GPU choice picks for this machine.
pub fn chosen_ort_asset(data_dir: &Path) -> Option<&'static OrtAsset> {
    ort_asset_for_device(std::env::consts::OS, std::env::consts::ARCH, compute::effective(data_dir))
}

/// The execution provider GPU sessions ask for with this build: `"cuda"` for a CUDA build,
/// `"coreml"` for a macOS build when GPU is chosen, `None` on the CPU.
fn provider_for(asset: &OrtAsset, device: Device) -> Option<&'static str> {
    if asset.gpu {
        Some("cuda")
    } else if device == Device::Gpu && asset.os == "macos" {
        Some("coreml")
    } else {
        None
    }
}

pub fn deps_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("deps")
}

/// `deps/onnxruntime/` (CPU builds).
pub fn ort_root(data_dir: &Path) -> PathBuf {
    deps_dir(data_dir).join("onnxruntime")
}

fn asset_root(data_dir: &Path, asset: &OrtAsset) -> PathBuf {
    if asset.gpu {
        deps_dir(data_dir).join("onnxruntime-gpu")
    } else {
        ort_root(data_dir)
    }
}

/// `deps/onnxruntime[-gpu]/<version>/`: where a build is unpacked.
pub fn asset_dir(data_dir: &Path, asset: &OrtAsset) -> PathBuf {
    asset_root(data_dir, asset).join(ORT_VERSION)
}

/// The unpacked runtime the CPU / GPU choice uses (`deps/onnxruntime/<version>/` for CPU).
pub fn ort_dir(data_dir: &Path) -> PathBuf {
    match chosen_ort_asset(data_dir) {
        Some(a) => asset_dir(data_dir, a),
        None => ort_root(data_dir).join(ORT_VERSION),
    }
}

fn installed_library(data_dir: &Path, asset: &OrtAsset) -> Option<PathBuf> {
    let dir = asset_dir(data_dir, asset);
    if !dir.join(MARKER_FILE).is_file() {
        return None;
    }
    let lib = dir.join(asset.library_file());
    let len = std::fs::metadata(&lib).map(|m| m.len()).unwrap_or(0);
    (len > 0).then_some(lib)
}

/// Whether one build's runtime folder is complete.
pub fn ort_build_installed(data_dir: &Path, asset: &OrtAsset) -> bool {
    installed_library(data_dir, asset).is_some()
}

/// The CUDA build for this machine (Windows / Linux x64), if there is one.
pub fn current_gpu_ort_asset() -> Option<&'static OrtAsset> {
    ORT_ASSETS
        .iter()
        .find(|a| a.os == std::env::consts::OS && a.arch == std::env::consts::ARCH && a.gpu)
}

/// The installed ONNX Runtime library of the chosen build, if its runtime folder is complete.
pub fn ort_library_path(data_dir: &Path) -> Option<PathBuf> {
    installed_library(data_dir, chosen_ort_asset(data_dir)?)
}

// ---------------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------------

struct LoadedOrt {
    library: PathBuf,
    /// The GPU execution provider sessions ask for (`None`: CPU only).
    provider: Option<&'static str>,
}

static ORT_LOADED: Mutex<Option<LoadedOrt>> = Mutex::new(None);
/// What the last session did with the GPU provider (shown in the deps status).
static GPU_NOTE: Mutex<Option<String>> = Mutex::new(None);

/// Whether ONNX Runtime was loaded in this process ([`ensure_ort`] succeeded).
pub fn ort_ready() -> bool {
    ORT_LOADED.lock().map(|g| g.is_some()).unwrap_or(false)
}

fn loaded_provider() -> Option<&'static str> {
    ORT_LOADED.lock().ok().and_then(|g| g.as_ref().and_then(|l| l.provider))
}

/// Load the CUDA and cuDNN libraries ONNX Runtime's CUDA provider needs from the PyTorch GPU
/// download, when it holds all of them; otherwise the provider looks for them on the system.
fn preload_cuda_from_torch(data_dir: &Path) {
    use ort::execution_providers::cuda;
    let Some(dir) = crate::torch_deps::cuda_library_dir(data_dir) else {
        return;
    };
    let has_all = |names: &[&str]| names.iter().all(|n| dir.join(n).is_file());
    let cuda_dir = has_all(cuda::CUDA_DYLIBS).then_some(dir.as_path());
    let cudnn_dir = has_all(cuda::CUDNN_DYLIBS).then_some(dir.as_path());
    if cuda_dir.is_none() && cudnn_dir.is_none() {
        return;
    }
    match cuda::preload_dylibs(cuda_dir, cudnn_dir) {
        Ok(()) => tracing::info!(
            "ONNX Runtime GPU: CUDA{} from the PyTorch download ({})",
            if cudnn_dir.is_some() { " and cuDNN" } else { "" },
            dir.display()
        ),
        Err(e) => tracing::warn!("ONNX Runtime GPU: the PyTorch download's CUDA libraries did not load: {e}"),
    }
}

/// Point `ort` at the downloaded library and load it, once per process. Must run before any other
/// `ort` call: without it `ort` would look for a system `onnxruntime` library and abort the app when
/// none is found. Loads the build the CPU / GPU choice picks; when only the other build is
/// installed it uses that one and says so in the log.
pub fn ensure_ort(data_dir: &Path) -> Result<()> {
    let mut loaded = ORT_LOADED.lock().map_err(|_| anyhow!("ONNX Runtime loader poisoned"))?;
    if loaded.is_some() {
        return Ok(());
    }
    if current_ort_asset().is_none() {
        return Err(anyhow!(
            "ONNX Runtime has no official build for {} {}; the local manga models cannot run here.",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
    }
    let device = compute::effective(data_dir);
    let chosen = chosen_ort_asset(data_dir).ok_or_else(|| anyhow!(NOT_INSTALLED))?;
    let (asset, lib) = match installed_library(data_dir, chosen) {
        Some(lib) => (chosen, lib),
        None => {
            let other = ORT_ASSETS
                .iter()
                .filter(|a| a.os == chosen.os && a.arch == chosen.arch && a.archive != chosen.archive)
                .find_map(|a| installed_library(data_dir, a).map(|lib| (a, lib)));
            match other {
                Some((a, lib)) => {
                    tracing::warn!(
                        "ONNX Runtime: the {} build is not downloaded; using the installed {}",
                        device.as_str().to_uppercase(),
                        a.archive
                    );
                    (a, lib)
                }
                None => return Err(anyhow!(NOT_INSTALLED)),
            }
        }
    };
    if asset.gpu {
        preload_cuda_from_torch(data_dir);
    }
    ort::init_from(lib.to_string_lossy().into_owned())
        .commit()
        .map_err(|e| anyhow!("ONNX Runtime at {} could not start: {e}", lib.display()))?;
    *loaded = Some(LoadedOrt { library: lib, provider: provider_for(asset, device) });
    Ok(())
}

/// Tests that run real models: load the ONNX Runtime library at `lib` (CPU only), as [`ensure_ort`]
/// does for the downloaded one.
#[cfg(test)]
pub(crate) fn load_ort_library_for_tests(lib: &Path) -> Result<()> {
    let mut loaded = ORT_LOADED.lock().map_err(|_| anyhow!("ONNX Runtime loader poisoned"))?;
    if loaded.is_some() {
        return Ok(());
    }
    ort::init_from(lib.to_string_lossy().into_owned())
        .commit()
        .map_err(|e| anyhow!("ONNX Runtime at {} could not start: {e}", lib.display()))?;
    *loaded = Some(LoadedOrt { library: lib.to_path_buf(), provider: None });
    Ok(())
}

/// A session for a local model file, on the GPU provider when the loaded build and the choice ask
/// for it. When the GPU provider fails (no NVIDIA driver, CUDA / cuDNN missing, an operator CoreML
/// refuses) the session is built again on the CPU and the log says why.
pub fn build_session(path: &Path) -> Result<Session> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    // Without the downloaded library `ort` would look for a system one and abort the app.
    if !ort_ready() {
        return Err(anyhow!("{}", NOT_INSTALLED));
    }
    let cpu = || -> Result<Session> {
        Session::builder()
            .map_err(|e| anyhow!("ONNX Runtime unavailable: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("ONNX Runtime thread setup failed: {e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow!("cannot load model {}: {e}", path.display()))
    };
    let Some(provider) = loaded_provider() else {
        return cpu();
    };
    let gpu = || -> Result<Session> {
        use ort::execution_providers::{CUDAExecutionProvider, CoreMLExecutionProvider, ExecutionProviderDispatch};
        let ep: ExecutionProviderDispatch = if provider == "cuda" {
            CUDAExecutionProvider::default().build().error_on_failure()
        } else {
            CoreMLExecutionProvider::default().build().error_on_failure()
        };
        Session::builder()
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("{e}"))?
            .with_execution_providers([ep])
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(path)
            .map_err(|e| anyhow!("{e}"))
    };
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let label = if provider == "cuda" { "CUDA" } else { "CoreML" };
    match gpu() {
        Ok(session) => {
            tracing::info!("ONNX Runtime: {name} runs on the GPU ({label})");
            set_gpu_note(format!("GPU ({label}) in use"));
            Ok(session)
        }
        Err(e) => {
            tracing::warn!("ONNX Runtime: the {label} provider failed for {name} ({e}); falling back to the CPU");
            set_gpu_note(format!("{label} failed, running on the CPU: {e}"));
            cpu()
        }
    }
}

fn set_gpu_note(note: String) {
    if let Ok(mut g) = GPU_NOTE.lock() {
        *g = Some(note);
    }
}

/// The loaded runtime for the status: library file name, provider and what the last session did.
fn loaded_summary() -> Option<String> {
    let g = ORT_LOADED.lock().ok()?;
    let l = g.as_ref()?;
    let file = l.library.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let note = GPU_NOTE.lock().ok().and_then(|n| n.clone());
    Some(match (l.provider, note) {
        (None, _) => format!("{file} loaded (CPU)"),
        (Some(p), None) => format!("{file} loaded ({} requested)", p.to_uppercase()),
        (Some(_), Some(n)) => format!("{file} loaded; {n}"),
    })
}

// ---------------------------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct DepItem {
    pub id: String,
    pub name: String,
    pub description: String,
    pub installed: bool,
    /// Bytes still to download for this item (0 when installed).
    pub download_bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct InstallProgress {
    pub running: bool,
    /// Name of the item being downloaded or unpacked.
    pub item: String,
    pub phase: String,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub error: Option<String>,
    pub cancelled: bool,
}

/// One ONNX Runtime build the CPU / GPU choice can pick on this machine.
#[derive(Debug, Clone, Serialize)]
pub struct OrtVariant {
    pub device: Device,
    pub archive: String,
    pub size: u64,
    pub installed: bool,
    /// The GPU execution provider of this build (`cuda`, `coreml`), `None` for the CPU.
    pub provider: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DepsStatus {
    pub installed: bool,
    pub supported: bool,
    pub platform: String,
    pub ort_version: String,
    pub deps_dir: String,
    pub models_dir: String,
    pub items: Vec<DepItem>,
    /// Bytes still to download for everything missing.
    pub download_bytes: u64,
    pub progress: InstallProgress,
    /// The CPU / GPU choice in effect (`compute.rs`).
    pub device: Device,
    /// The builds for each choice (CPU first), so a screen can show the size of each.
    pub ort_variants: Vec<OrtVariant>,
    /// The runtime loaded in this process and what the GPU provider did, if it was loaded.
    pub loaded: Option<String>,
}

fn runtime_description(asset: &OrtAsset, device: Device) -> String {
    match provider_for(asset, device) {
        Some("cuda") => format!(
            "Runs the local models on an NVIDIA GPU (CUDA 12 + cuDNN 9: from the PyTorch GPU download or an NVIDIA install), \
             on the CPU when the GPU cannot start (official Microsoft build, {}).",
            asset.archive
        ),
        Some(_) => format!(
            "Runs the local models through Apple's CoreML (GPU / Neural Engine), on the CPU for what CoreML cannot run (official Microsoft build, {}).",
            asset.archive
        ),
        None => format!("Runs the local models on the CPU (official Microsoft build, {}).", asset.archive),
    }
}

fn runtime_item(data_dir: &Path) -> DepItem {
    let device = compute::effective(data_dir);
    let asset = chosen_ort_asset(data_dir);
    let installed = ort_library_path(data_dir).is_some();
    DepItem {
        id: "onnxruntime".into(),
        name: match asset {
            Some(a) if a.gpu => format!("ONNX Runtime {ORT_VERSION} (GPU)"),
            _ => format!("ONNX Runtime {ORT_VERSION}"),
        },
        description: match asset {
            Some(a) => runtime_description(a, device),
            None => "No official build for this system.".into(),
        },
        installed,
        download_bytes: if installed { 0 } else { asset.map(|a| a.size).unwrap_or(0) },
    }
}

fn ort_variants(data_dir: &Path) -> Vec<OrtVariant> {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let mut devices = vec![Device::Cpu];
    if compute::gpu_kind().is_some() {
        devices.push(Device::Gpu);
    }
    devices
        .into_iter()
        .filter_map(|device| {
            let a = ort_asset_for_device(os, arch, device)?;
            Some(OrtVariant {
                device,
                archive: a.archive.into(),
                size: a.size,
                installed: installed_library(data_dir, a).is_some(),
                provider: provider_for(a, device).map(String::from),
            })
        })
        .collect()
}

/// The TorchScript runner a YOLOv8 detector runs on: the PyTorch (libtorch) download of the CPU / GPU
/// choice when none is installed, and its shim.
fn torch_runner_item(data_dir: &Path) -> DepItem {
    let download_bytes = crate::torch_runner::runner_download_bytes(data_dir);
    let installed = crate::torch_runner::runner_installed(data_dir);
    let name = match crate::torch_deps::installed_asset(data_dir) {
        Some(a) => format!("TorchScript runner for {}", a.label()),
        None => format!("PyTorch {} (libtorch) + TorchScript runner", crate::torch_deps::TORCH_VERSION),
    };
    DepItem {
        id: "torch_runner".into(),
        name,
        description: crate::torch_runner::unsupported_reason().unwrap_or_else(|| {
            "Runs the YOLOv8 detectors (TorchScript exports) on libtorch; the same download as Optional downloads > PyTorch.".into()
        }),
        installed,
        download_bytes: if installed { 0 } else { download_bytes },
    }
}

/// The llama.cpp CPU build PaddleOCR-VL's server runs on (`manga_ocr_vl.rs`).
fn llama_item(data_dir: &Path) -> DepItem {
    let installed = crate::manga_ocr_vl::installed_server(data_dir).is_some();
    DepItem {
        id: "llama_cpp".into(),
        name: format!("llama.cpp {} (llama-server, CPU)", crate::manga_ocr_vl::LLAMA_BUILD),
        description: match (crate::manga_ocr_vl::unsupported_reason(), crate::manga_ocr_vl::current_llama_asset()) {
            (Some(reason), _) => reason,
            (None, Some(a)) => format!("Serves PaddleOCR-VL on this computer (official ggml-org build, {}).", a.archive),
            (None, None) => String::new(),
        },
        installed,
        download_bytes: crate::manga_ocr_vl::llama_download_bytes(data_dir),
    }
}

fn model_items(data_dir: &Path, settings: &MangaSettings) -> Vec<DepItem> {
    let models = crate::manga::list_manga_models(data_dir);
    crate::manga_options::required_models(settings)
        .iter()
        .filter_map(|id| models.iter().find(|m| m.id == *id))
        .map(|m| DepItem {
            id: m.id.clone(),
            name: m.name.clone(),
            description: m.description.clone(),
            installed: m.installed,
            download_bytes: if m.installed { 0 } else { crate::manga::model_download_bytes(data_dir, &m.id) },
        })
        .collect()
}

/// What the chosen settings still need: ONNX Runtime only when they use a local model, and only the
/// models they use. `installed` is true when nothing is missing (also when nothing local is needed,
/// even on a system without an ONNX Runtime build).
pub fn status(data_dir: &Path, settings: &MangaSettings) -> DepsStatus {
    status_with(data_dir, settings, false)
}

/// The Packages view's "Manga translation" (`packages.rs`): ONNX Runtime even when the chosen settings
/// run no local model, plus what they need.
pub fn package_status(data_dir: &Path, settings: &MangaSettings) -> DepsStatus {
    status_with(data_dir, settings, true)
}

fn status_with(data_dir: &Path, settings: &MangaSettings, always_runtime: bool) -> DepsStatus {
    let mut items = Vec::new();
    let needs_runtime = always_runtime || crate::manga_options::needs_runtime(settings);
    if needs_runtime {
        items.push(runtime_item(data_dir));
    }
    let needs_torch = crate::manga_options::needs_torch(settings);
    if needs_torch {
        items.push(torch_runner_item(data_dir));
    }
    let needs_llama = crate::manga_options::uses_paddleocr_vl(settings);
    if needs_llama {
        items.push(llama_item(data_dir));
    }
    items.extend(model_items(data_dir, settings));
    let supported = current_ort_asset().is_some();
    let torch_ok = !needs_torch || crate::torch_runner::unsupported_reason().is_none();
    let llama_ok = !needs_llama || crate::manga_ocr_vl::unsupported_reason().is_none();
    DepsStatus {
        installed: (supported || !needs_runtime) && torch_ok && llama_ok && items.iter().all(|i| i.installed),
        supported,
        platform: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        ort_version: ORT_VERSION.into(),
        deps_dir: deps_dir(data_dir).to_string_lossy().into_owned(),
        models_dir: crate::manga::manga_models_dir(data_dir).to_string_lossy().into_owned(),
        download_bytes: items.iter().map(|i| i.download_bytes).sum(),
        items,
        progress: installer_for(data_dir, "manga").progress(),
        device: compute::effective(data_dir),
        ort_variants: ort_variants(data_dir),
        loaded: loaded_summary(),
    }
}

// ---------------------------------------------------------------------------------------------
// Install (one background run per data folder and kind: "manga" here, "libtorch" in torch_deps)
// ---------------------------------------------------------------------------------------------

pub(crate) struct Installer {
    progress: Mutex<InstallProgress>,
    cancel: Mutex<Option<CancellationToken>>,
}

impl Installer {
    pub(crate) fn progress(&self) -> InstallProgress {
        self.progress.lock().map(|p| p.clone()).unwrap_or_default()
    }

    pub(crate) fn update(&self, f: impl FnOnce(&mut InstallProgress)) {
        if let Ok(mut p) = self.progress.lock() {
            f(&mut p);
        }
    }
}

pub(crate) fn installer_for(data_dir: &Path, kind: &'static str) -> Arc<Installer> {
    static REGISTRY: OnceLock<Mutex<HashMap<(PathBuf, &'static str), Arc<Installer>>>> = OnceLock::new();
    let reg = REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .entry((data_dir.to_path_buf(), kind))
        .or_insert_with(|| {
            Arc::new(Installer { progress: Mutex::new(InstallProgress::default()), cancel: Mutex::new(None) })
        })
        .clone()
}

/// Run `job` in the background as the one install of `kind` for this data folder, keeping its
/// progress, cancel token and final phase / error. Returns `false` when one was already going on.
pub(crate) fn spawn_install<F, Fut>(data_dir: &Path, kind: &'static str, job: F) -> bool
where
    F: FnOnce(Arc<Installer>, CancellationToken) -> Fut,
    Fut: Future<Output = Result<()>> + Send + 'static,
{
    let inst = installer_for(data_dir, kind);
    let token = {
        let mut slot = inst.cancel.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return false;
        }
        let t = CancellationToken::new();
        *slot = Some(t.clone());
        t
    };
    inst.update(|p| *p = InstallProgress { running: true, phase: "starting".into(), ..Default::default() });
    let fut = job(inst.clone(), token.clone());
    tokio::spawn(async move {
        let result = fut.await;
        let cancelled = token.is_cancelled();
        inst.update(|p| {
            p.running = false;
            p.cancelled = cancelled;
            p.phase = if result.is_ok() { "done".into() } else if cancelled { "cancelled".into() } else { "failed".into() };
            p.error = match &result {
                Err(e) if !cancelled => Some(e.to_string()),
                _ => None,
            };
        });
        let mut slot = inst.cancel.lock().unwrap_or_else(|e| e.into_inner());
        *slot = None;
    });
    true
}

/// Stop the running install of `kind`; finished files stay, the current one resumes next time.
pub(crate) fn cancel_install_of(data_dir: &Path, kind: &'static str) {
    let inst = installer_for(data_dir, kind);
    let token = inst.cancel.lock().ok().and_then(|slot| slot.clone());
    if let Some(t) = token {
        t.cancel();
    }
}

/// Start downloading everything missing in the background (no-op while a run is going on).
/// Returns `false` when a run was already going on.
pub fn start_install(data_dir: &Path, settings: &MangaSettings) -> bool {
    let data = data_dir.to_path_buf();
    let settings = settings.clone();
    spawn_install(data_dir, "manga", move |inst, token| async move { install_all(&data, &settings, &inst, &token, false).await })
}

/// The Packages view's Install for "Manga translation": like [`start_install`], with ONNX Runtime even
/// when the settings need no local model. The same background run (and progress) as the Manga tab's.
pub fn start_package_install(data_dir: &Path, settings: &MangaSettings) -> bool {
    let data = data_dir.to_path_buf();
    let settings = settings.clone();
    spawn_install(data_dir, "manga", move |inst, token| async move { install_all(&data, &settings, &inst, &token, true).await })
}

/// Whether the install run of `kind` is going on for this data folder.
pub(crate) fn install_running(data_dir: &Path, kind: &'static str) -> bool {
    installer_for(data_dir, kind).cancel.lock().map(|slot| slot.is_some()).unwrap_or(false)
}

/// Stop the running download; finished files stay, the current one resumes next time.
pub fn cancel_install(data_dir: &Path) {
    cancel_install_of(data_dir, "manga");
}

async fn install_all(
    data_dir: &Path,
    settings: &MangaSettings,
    inst: &Installer,
    cancel: &CancellationToken,
    always_runtime: bool,
) -> Result<()> {
    let st = status_with(data_dir, settings, always_runtime);
    if !st.supported && (always_runtime || crate::manga_options::needs_runtime(settings)) {
        return Err(anyhow!(
            "ONNX Runtime has no official build for {}; the manga models cannot run here.",
            st.platform
        ));
    }
    if crate::manga_options::needs_torch(settings) {
        if let Some(reason) = crate::torch_runner::unsupported_reason() {
            return Err(anyhow!(reason));
        }
    }
    if crate::manga_options::uses_paddleocr_vl(settings) {
        if let Some(reason) = crate::manga_ocr_vl::unsupported_reason() {
            return Err(anyhow!(reason));
        }
    }
    let total: u64 = st.download_bytes;
    let mut base: u64 = 0;
    inst.update(|p| {
        p.total_bytes = total;
        p.done_bytes = 0;
    });
    let client = download_client();
    for item in st.items.iter().filter(|i| !i.installed) {
        inst.update(|p| {
            p.item = item.name.clone();
            p.phase = "downloading".into();
        });
        let start = base;
        let mut on_bytes = |done: u64| inst.update(|p| p.done_bytes = start + done);
        if item.id == "onnxruntime" {
            install_ort(&client, data_dir, cancel, &mut on_bytes, &|phase: &str| {
                inst.update(|p| p.phase = phase.into());
            })
            .await?;
        } else if item.id == "llama_cpp" {
            crate::manga_ocr_vl::install_llama(&client, data_dir, cancel, &mut on_bytes, &|phase: &str| {
                inst.update(|p| p.phase = phase.into());
            })
            .await?;
        } else if item.id == "torch_runner" {
            crate::torch_runner::install_runner(&client, data_dir, cancel, &mut on_bytes, &|phase: &str| {
                inst.update(|p| p.phase = phase.into());
            })
            .await?;
        } else {
            crate::manga::download_manga_model_with(&client, data_dir, &item.id, cancel, &mut on_bytes).await?;
        }
        base += item.download_bytes;
        inst.update(|p| p.done_bytes = base);
    }
    Ok(())
}

/// Download, check and unpack the ONNX Runtime build the CPU / GPU choice picks into
/// `deps/onnxruntime[-gpu]/<version>/`.
pub async fn install_ort(
    client: &reqwest::Client,
    data_dir: &Path,
    cancel: &CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
    on_phase: &(dyn Fn(&str) + Sync),
) -> Result<PathBuf> {
    let asset = chosen_ort_asset(data_dir).ok_or_else(|| anyhow!("no ONNX Runtime build for this system"))?;
    install_ort_build(client, data_dir, asset, cancel, on_bytes, on_phase).await
}

/// Download, check and unpack one ONNX Runtime build (no-op when it is installed).
pub(crate) async fn install_ort_build(
    client: &reqwest::Client,
    data_dir: &Path,
    asset: &'static OrtAsset,
    cancel: &CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
    on_phase: &(dyn Fn(&str) + Sync),
) -> Result<PathBuf> {
    if let Some(lib) = installed_library(data_dir, asset) {
        return Ok(lib);
    }
    let root = asset_root(data_dir, asset);
    let downloads = root.join(".downloads");
    std::fs::create_dir_all(&downloads)?;
    let archive = downloads.join(asset.archive);
    download_verified(client, &asset.url(), &archive, Some(asset.size), Some(asset.sha256), cancel, on_bytes).await?;
    on_phase("unpacking");
    let data = data_dir.to_path_buf();
    let archive2 = archive.clone();
    let lib = tokio::task::spawn_blocking(move || unpack_ort(&data, asset, &archive2))
        .await
        .map_err(|e| anyhow!("unpacking ONNX Runtime stopped: {e}"))??;
    let _ = std::fs::remove_file(&archive);
    let _ = std::fs::remove_dir(&downloads);
    Ok(lib)
}

/// Copy the members of a checked `.zip` or `.tgz` archive that `pick` accepts into `staging`, each
/// under its own file name (no folders). Returns the member names copied. Only regular files.
pub(crate) fn extract_members(archive: &Path, archive_name: &str, staging: &Path, pick: &dyn Fn(&str) -> bool) -> Result<Vec<String>> {
    let mut found = Vec::new();
    let put = |member: &str, reader: &mut dyn Read| -> Result<()> {
        let out_path = staging.join(file_name_of(member));
        let mut out = std::fs::File::create(&out_path)?;
        std::io::copy(reader, &mut out)?;
        out.flush()?;
        Ok(())
    };
    if archive_name.ends_with(".zip") {
        let mut zip = zip::ZipArchive::new(std::fs::File::open(archive)?)?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i)?;
            if !entry.is_file() {
                continue;
            }
            let name = entry.name()?.replace('\\', "/");
            if pick(&name) {
                put(&name, &mut entry)?;
                found.push(name);
            }
        }
    } else {
        let gz = flate2::read::GzDecoder::new(std::fs::File::open(archive)?);
        let mut tar = tar::Archive::new(gz);
        for entry in tar.entries()? {
            let mut entry = entry?;
            if !entry.header().entry_type().is_file() {
                continue;
            }
            let name = entry.path()?.to_string_lossy().replace('\\', "/");
            if pick(&name) {
                put(&name, &mut entry)?;
                found.push(name);
            }
        }
    }
    Ok(found)
}

/// Take the library out of the checked archive into a staging folder, write the marker, then rename
/// the folder into place.
fn unpack_ort(data_dir: &Path, asset: &OrtAsset, archive: &Path) -> Result<PathBuf> {
    let final_dir = asset_dir(data_dir, asset);
    let staging = asset_root(data_dir, asset).join(format!("{ORT_VERSION}.staging"));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    std::fs::create_dir_all(&staging)?;
    let mut wanted: Vec<&str> = vec![asset.library];
    wanted.extend(asset.extra.iter().copied());
    let found = match extract_members(archive, asset.archive, &staging, &|name: &str| wanted.contains(&name)) {
        Ok(f) => f,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    for member in &wanted {
        if !found.iter().any(|f| f == member) {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(anyhow!("{member} is not in {}", asset.archive));
        }
    }
    let marker = serde_json::json!({
        "version": ORT_VERSION,
        "archive": asset.archive,
        "sha256": asset.sha256,
        "library": asset.library_file(),
    });
    std::fs::write(staging.join(MARKER_FILE), serde_json::to_vec_pretty(&marker)?)?;
    if final_dir.exists() {
        std::fs::remove_dir_all(&final_dir)?;
    }
    std::fs::rename(&staging, &final_dir)?;
    Ok(final_dir.join(asset.library_file()))
}

// ---------------------------------------------------------------------------------------------
// Resumable, checked downloads
// ---------------------------------------------------------------------------------------------

/// HTTP client for large downloads: no overall timeout, only a stall timeout.
pub fn download_client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent("Glossarion-Rust")
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(90))
        .build()
        .unwrap_or_default()
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".part");
    dest.with_file_name(name)
}

/// Download `url` to `dest` through `dest.part`, resuming a partial file with a range request.
/// The file gets its final name only when its size (if known) and SHA-256 (if pinned) match; a
/// mismatch deletes the partial file so the next try starts clean. A cancel keeps the partial file.
/// `on_bytes` gets the bytes of this file written so far.
pub async fn download_verified(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    size: Option<u64>,
    sha256: Option<&str>,
    cancel: &CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let part = part_path(dest);
    let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if size.is_some_and(|s| have > s) {
        std::fs::remove_file(&part)?;
        have = 0;
    }
    let complete = size.is_some_and(|s| s > 0 && have == s);
    if !complete {
        let mut req = client.get(url);
        if have > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
        }
        let resp = tokio::select! {
            r = req.send() => r.map_err(|e| anyhow!("download of {url} failed: {e}"))?,
            _ = cancel.cancelled() => return Err(anyhow!("Cancelled")),
        };
        let status = resp.status();
        let append = if status == reqwest::StatusCode::PARTIAL_CONTENT {
            true
        } else if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && have > 0 {
            // The partial file is already whole (unknown size): check it below.
            have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            on_bytes(have);
            return finish(&part, dest, size, sha256).await;
        } else if status.is_success() {
            false
        } else {
            return Err(anyhow!("HTTP {status} downloading {url}"));
        };
        if !append {
            have = 0;
        }
        let mut out = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(&part)?;
        on_bytes(have);
        let mut stream = resp.bytes_stream();
        loop {
            let next = tokio::select! {
                c = stream.next() => c,
                _ = cancel.cancelled() => {
                    out.flush()?;
                    return Err(anyhow!("Cancelled"));
                }
            };
            match next {
                Some(Ok(chunk)) => {
                    out.write_all(&chunk)?;
                    have += chunk.len() as u64;
                    on_bytes(have);
                }
                Some(Err(e)) => {
                    out.flush()?;
                    return Err(anyhow!("download of {url} was interrupted ({e}); retry to resume it"));
                }
                None => break,
            }
        }
        out.flush()?;
        drop(out);
    } else {
        on_bytes(have);
    }
    finish(&part, dest, size, sha256).await
}

async fn finish(part: &Path, dest: &Path, size: Option<u64>, sha256: Option<&str>) -> Result<()> {
    let got = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if let Some(s) = size.filter(|s| *s > 0) {
        if got != s {
            if got > s {
                let _ = std::fs::remove_file(part);
            }
            return Err(anyhow!(
                "{} is incomplete ({got} of {s} bytes); retry to resume it",
                dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            ));
        }
    }
    if let Some(expected) = sha256.filter(|s| !s.is_empty()) {
        let p = part.to_path_buf();
        let actual = tokio::task::spawn_blocking(move || sha256_file(&p))
            .await
            .map_err(|e| anyhow!("checksum stopped: {e}"))??;
        if !actual.eq_ignore_ascii_case(expected) {
            let _ = std::fs::remove_file(part);
            return Err(anyhow!(
                "{} failed its SHA-256 check (expected {expected}, got {actual}); it was deleted, retry to download it again",
                dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            ));
        }
    }
    std::fs::rename(part, dest)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shipped_platform_has_a_pinned_archive() {
        for (os, arch) in [("windows", "x86_64"), ("macos", "aarch64"), ("macos", "x86_64"), ("linux", "x86_64")] {
            let a = ort_asset_for(os, arch).unwrap_or_else(|| panic!("no ONNX Runtime archive for {os} {arch}"));
            assert!(a.archive.contains(ORT_VERSION));
            assert!(a.library.contains(ORT_VERSION) || a.library.ends_with("onnxruntime.dll"));
            assert!(a.library.starts_with(a.archive.trim_end_matches(".zip").trim_end_matches(".tgz")));
            assert_eq!(a.sha256.len(), 64);
            assert!(a.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(a.size > 1_000_000);
            assert!(a.url().starts_with("https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/"));
            assert!(!a.gpu);
        }
    }

    #[test]
    fn gpu_picks_the_cuda_build_on_windows_and_linux_x64_and_coreml_on_macos() {
        for (os, arch) in [("windows", "x86_64"), ("linux", "x86_64")] {
            let g = ort_asset_for_device(os, arch, Device::Gpu).unwrap();
            assert!(g.gpu && g.archive.contains("-gpu-") && g.archive.contains(ORT_VERSION), "{os}");
            assert!(g.extra.iter().any(|e| e.contains("onnxruntime_providers_cuda")), "{os}");
            assert!(g.extra.iter().any(|e| e.contains("onnxruntime_providers_shared")), "{os}");
            assert!(!g.extra.iter().any(|e| e.contains("tensorrt")), "{os}");
            assert!(g.library.starts_with(g.archive.trim_end_matches(".zip").trim_end_matches(".tgz")));
            assert_eq!(g.sha256.len(), 64);
            assert!(g.size > 200_000_000);
            assert_eq!(provider_for(g, Device::Gpu), Some("cuda"));
            let c = ort_asset_for_device(os, arch, Device::Cpu).unwrap();
            assert!(!c.gpu);
            assert_eq!(provider_for(c, Device::Cpu), None);
        }
        for arch in ["aarch64", "x86_64"] {
            let g = ort_asset_for_device("macos", arch, Device::Gpu).unwrap();
            assert_eq!(g, ort_asset_for("macos", arch).unwrap(), "one macOS build for both");
            assert_eq!(provider_for(g, Device::Gpu), Some("coreml"));
            assert_eq!(provider_for(g, Device::Cpu), None);
        }
        // no GPU build: the CPU build
        assert_eq!(ort_asset_for_device("linux", "aarch64", Device::Gpu), ort_asset_for("linux", "aarch64"));
    }

    #[test]
    fn the_gpu_build_has_its_own_folder_and_the_choice_switches_the_runtime_item() {
        let tmp = tempfile::tempdir().unwrap();
        let gpu = ORT_ASSETS.iter().find(|a| a.gpu).unwrap();
        let cpu = ort_asset_for(gpu.os, gpu.arch).unwrap();
        assert_ne!(asset_dir(tmp.path(), gpu), asset_dir(tmp.path(), cpu));
        assert!(asset_dir(tmp.path(), gpu).ends_with(Path::new("onnxruntime-gpu").join(ORT_VERSION)));
        let s = settings_with(&[]);
        let st = status(tmp.path(), &s);
        assert_eq!(st.device, Device::Cpu);
        assert_eq!(st.ort_variants.first().map(|v| v.device), current_ort_asset().map(|_| Device::Cpu));
        if compute::gpu_kind().is_some() && current_ort_asset().is_some() {
            compute::save(tmp.path(), Device::Gpu).unwrap();
            let st = status(tmp.path(), &s);
            assert_eq!(st.device, Device::Gpu);
            assert_eq!(st.ort_variants.len(), 2);
            let item = st.items.iter().find(|i| i.id == "onnxruntime").unwrap();
            let chosen = chosen_ort_asset(tmp.path()).unwrap();
            assert_eq!(item.download_bytes, chosen.size);
            assert!(item.description.contains(chosen.archive));
        }
    }

    #[test]
    fn ort_version_matches_the_ort_crate() {
        let minor: u32 = ORT_VERSION.split('.').nth(1).unwrap().parse().unwrap();
        assert_eq!(minor, ort::MINOR_VERSION);
    }

    fn settings_with(values: &[(&str, serde_json::Value)]) -> MangaSettings {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        let cfg = glossarion_core::config::ConfigStore::new(db);
        let mut m = serde_json::Map::new();
        for (k, v) in values {
            m.insert(k.to_string(), v.clone());
        }
        if !m.is_empty() {
            cfg.patch(&m).unwrap();
        }
        MangaSettings::load(&cfg)
    }

    #[test]
    fn nothing_is_installed_in_a_new_data_folder() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(ort_library_path(tmp.path()).is_none());
        let st = status(tmp.path(), &settings_with(&[]));
        assert!(!st.installed);
        // defaults: ONNX Runtime + the full RT-DETR + the anime LaMa
        let ids: Vec<&str> = st.items.iter().map(|i| i.id.as_str()).collect();
        assert_eq!(ids, vec!["onnxruntime", "rtdetr", "anime_onnx"]);
        assert!(st.items.iter().all(|i| !i.installed));
        if st.supported {
            assert!(st.download_bytes > 200 * 1024 * 1024);
            assert!(ensure_ort(tmp.path()).unwrap_err().to_string().contains("Download dependencies"));
        }
    }

    #[test]
    fn yolo_asks_for_the_torchscript_runner_and_its_export_only() {
        let tmp = tempfile::tempdir().unwrap();
        let s = settings_with(&[
            ("manga_inpaint_method", serde_json::Value::from("api")),
            ("manga_settings.ocr.detector_type", serde_json::Value::from("yolo")),
            ("manga_settings.ocr.bubble_model_path", serde_json::Value::from("ogkalu/manga-text-detector-yolov8s")),
        ]);
        let st = status(tmp.path(), &s);
        // no ONNX Runtime: the export runs on libtorch
        let ids: Vec<&str> = st.items.iter().map(|i| i.id.as_str()).collect();
        assert_eq!(ids, vec!["torch_runner", "yolo_manga"]);
        assert!(!st.installed);
        let runner = &st.items[0];
        assert_eq!(runner.download_bytes, crate::torch_runner::runner_download_bytes(tmp.path()));
        assert_eq!(st.items[1].download_bytes, 44_948_918);
        if crate::torch_runner::unsupported_reason().is_none() {
            // libtorch (hundreds of MB) and the shim
            assert!(runner.download_bytes > 100 * 1024 * 1024, "{}", runner.download_bytes);
            assert!(runner.name.contains("libtorch"), "{}", runner.name);
        }
        // the default LaMa cleaning still needs ONNX Runtime next to it
        let s = settings_with(&[("manga_settings.ocr.detector_type", serde_json::Value::from("yolo"))]);
        let ids: Vec<String> = status(tmp.path(), &s).items.into_iter().map(|i| i.id).collect();
        assert_eq!(ids, vec!["onnxruntime", "torch_runner", "yolo_speech", "anime_onnx"]);
    }

    #[test]
    fn the_gate_asks_only_for_the_selected_models() {
        let tmp = tempfile::tempdir().unwrap();
        // image edit cleaning + the small INT8 detector: no LaMa
        let s = settings_with(&[
            ("manga_inpaint_method", serde_json::Value::from("api")),
            ("manga_settings.ocr.rtdetr_onnx_variant", serde_json::Value::from("detector-v4-s_int8.onnx")),
        ]);
        let st = status(tmp.path(), &s);
        let ids: Vec<&str> = st.items.iter().map(|i| i.id.as_str()).collect();
        assert_eq!(ids, vec!["onnxruntime", "rtdetr_v4_s_int8"]);
        if st.supported {
            assert_eq!(st.download_bytes, current_ort_asset().unwrap().size + 11_120_765);
        }

        // Hayai OCR + AOT
        let s = settings_with(&[
            ("manga_ocr_provider", serde_json::Value::from("hayai-ocr")),
            ("manga_local_inpaint_model", serde_json::Value::from("aot_onnx")),
            ("manga_settings.ocr.bubble_detection_enabled", serde_json::Value::Bool(false)),
        ]);
        let ids: Vec<String> = status(tmp.path(), &s).items.into_iter().map(|i| i.id).collect();
        assert_eq!(ids, vec!["onnxruntime", "hayai_ocr", "aot_onnx"]);

        // the Korean crop readers: the PP-OCRv6 detector and their reader
        for (provider, reader) in [("qota-ocr", "qota_ocr"), ("ppocrv5-korean", "ppocr_korean_rec")] {
            let s = settings_with(&[
                ("manga_ocr_provider", serde_json::Value::from(provider)),
                ("manga_inpaint_method", serde_json::Value::from("api")),
            ]);
            let ids: Vec<String> = status(tmp.path(), &s).items.into_iter().map(|i| i.id).collect();
            assert_eq!(ids, vec!["onnxruntime", "rtdetr", "ppocr_manga_det", reader]);
        }

        // PaddleOCR-VL with no detector: llama.cpp and the GGUF files, no ONNX Runtime
        let s = settings_with(&[
            ("manga_ocr_provider", serde_json::Value::from("paddleocr-vl")),
            ("manga_inpaint_method", serde_json::Value::from("api")),
            ("manga_settings.ocr.bubble_detection_enabled", serde_json::Value::Bool(false)),
        ]);
        let st = status(tmp.path(), &s);
        let ids: Vec<&str> = st.items.iter().map(|i| i.id.as_str()).collect();
        assert_eq!(ids, vec!["llama_cpp", "paddleocr_vl"]);
        assert!(!st.installed);
        assert_eq!(st.items[1].download_bytes, 935_768_736 + 881_770_560);
        assert_eq!(st.items[0].download_bytes, crate::manga_ocr_vl::current_llama_asset().map(|a| a.size).unwrap_or(0));

        // image edit cleaning + cloud OCR + no detector: nothing to download, the studio opens
        let s = settings_with(&[
            ("manga_inpaint_method", serde_json::Value::from("api")),
            ("manga_ocr_provider", serde_json::Value::from("google")),
            ("manga_settings.ocr.bubble_detection_enabled", serde_json::Value::Bool(false)),
        ]);
        let st = status(tmp.path(), &s);
        assert!(st.items.is_empty());
        assert!(st.installed);
        assert_eq!(st.download_bytes, 0);
    }

    #[test]
    fn a_runtime_folder_without_its_marker_is_not_installed() {
        let tmp = tempfile::tempdir().unwrap();
        let Some(asset) = current_ort_asset() else { return };
        let dir = ort_dir(tmp.path());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(asset.library_file()), b"lib").unwrap();
        assert!(ort_library_path(tmp.path()).is_none());
        std::fs::write(dir.join(MARKER_FILE), b"{}").unwrap();
        assert_eq!(ort_library_path(tmp.path()), Some(dir.join(asset.library_file())));
    }

    #[test]
    fn unpack_takes_the_library_out_of_a_zip_and_a_tgz() {
        let tmp = tempfile::tempdir().unwrap();
        // zip
        let zip_asset = OrtAsset {
            os: "x",
            arch: "y",
            archive: "rt.zip",
            size: 0,
            sha256: "",
            library: "rt/lib/onnxruntime.dll",
            extra: &["rt/lib/onnxruntime_providers_shared.dll"],
            gpu: false,
        };
        let zpath = tmp.path().join("rt.zip");
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&zpath).unwrap());
            let o = zip::write::SimpleFileOptions::default();
            for (n, b) in [("rt/lib/onnxruntime.dll", b"dll".as_slice()), ("rt/lib/onnxruntime_providers_shared.dll", b"p".as_slice()), ("rt/include/x.h", b"h".as_slice())] {
                z.start_file(n, o).unwrap();
                z.write_all(b).unwrap();
            }
            z.finish().unwrap();
        }
        let lib = unpack_ort(tmp.path(), &zip_asset, &zpath).unwrap();
        assert_eq!(std::fs::read(&lib).unwrap(), b"dll");
        assert!(ort_dir(tmp.path()).join("onnxruntime_providers_shared.dll").is_file());
        assert!(ort_dir(tmp.path()).join(MARKER_FILE).is_file());
        assert!(!ort_dir(tmp.path()).join("x.h").exists());

        // tgz
        let tgz_asset = OrtAsset {
            os: "x",
            arch: "y",
            archive: "rt.tgz",
            size: 0,
            sha256: "",
            library: "rt/lib/libonnxruntime.so.1.22.0",
            extra: &[],
            gpu: false,
        };
        let tpath = tmp.path().join("rt.tgz");
        {
            let gz = flate2::write::GzEncoder::new(std::fs::File::create(&tpath).unwrap(), flate2::Compression::fast());
            let mut t = tar::Builder::new(gz);
            let data = b"so-bytes";
            let mut h = tar::Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            t.append_data(&mut h, "rt/lib/libonnxruntime.so.1.22.0", data.as_slice()).unwrap();
            t.into_inner().unwrap().finish().unwrap();
        }
        let lib = unpack_ort(tmp.path(), &tgz_asset, &tpath).unwrap();
        assert_eq!(std::fs::read(&lib).unwrap(), b"so-bytes");

        // a missing member fails and leaves no staging folder
        let bad = OrtAsset { library: "rt/lib/missing.so", ..tgz_asset };
        assert!(unpack_ort(tmp.path(), &bad, &tpath).is_err());
        assert!(!ort_root(tmp.path()).join(format!("{ORT_VERSION}.staging")).exists());
    }

    #[tokio::test]
    async fn a_checksum_mismatch_deletes_the_partial_file() {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("f.bin");
        std::fs::write(part_path(&dest), b"abc").unwrap();
        let err = finish(&part_path(&dest), &dest, Some(3), Some("0".repeat(64).as_str())).await.unwrap_err();
        assert!(err.to_string().contains("SHA-256"));
        assert!(!part_path(&dest).exists());
        assert!(!dest.exists());

        std::fs::write(part_path(&dest), b"abc").unwrap();
        let good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        finish(&part_path(&dest), &dest, Some(3), Some(good)).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"abc");

        // a short file stays for resuming
        std::fs::write(part_path(&dest), b"ab").unwrap();
        assert!(finish(&part_path(&dest), &dest, Some(3), None).await.is_err());
        assert!(part_path(&dest).exists());
    }
}
