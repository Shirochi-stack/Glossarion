//! PyTorch as an optional runtime download: libtorch, PyTorch's C++ distribution from
//! download.pytorch.org, CPU or CUDA 12.6 build (the welcome screen's "PyTorch" row, off by default;
//! the CPU / GPU choice is `compute.rs`). Never packaged, never linked:
//!
//! - The app does not link libtorch in any form (no `tch` / `torch-sys`, no import library, no
//!   delay-load stub), so it starts and works without it; CI checks the binaries' imports.
//! - The pinned archive (size + SHA-256, below) is downloaded into `deps/libtorch/.downloads/`
//!   through the same resumable, checked download as ONNX Runtime, then only the runtime libraries
//!   (`libtorch/lib/*.dll|*.so*|*.dylib`, no tests, no Python binding) and `build-version` are
//!   unpacked into `deps/libtorch/<version>+<cpu|cu126>/` (staging folder, marker written last).
//! - At runtime the libraries are opened with `libloading` from that folder (Windows:
//!   `LoadLibraryExW` with `LOAD_WITH_ALTERED_SEARCH_PATH`, so c10.dll and the CUDA DLLs next to
//!   torch_cpu.dll resolve from it; Linux / macOS: libtorch's own `$ORIGIN` / `@loader_path` rpaths)
//!   and checked through libtorch's C ABI (the `aoti_torch_*` functions torch_cpu exports as
//!   `extern "C"`). Nothing in libtorch's C++ API is called: there is no Rust-side C++ binding.
//!
//! What uses it: the TorchScript runner (`torch_runner.rs`: a pinned C ABI shim over libtorch's
//! TorchScript API, downloaded with libtorch into the same folder) runs the YOLOv8 bubble detectors
//! (`yolo.rs`). The CUDA build also supplies CUDA 12.6 + cuDNN 9 to ONNX Runtime's CUDA provider
//! (`manga_deps::preload_cuda_from_torch`; on Windows it holds every library that provider loads).
//! The other PyTorch-only options (Qwen2-VL, EasyOCR, MAT, sd_local) stay disabled with their
//! reasons (`manga_options.rs`, rust/KNOWN_GAPS.md).

use crate::compute::{self, Device};
use crate::manga_deps::{download_client, download_verified, extract_members, installer_for, spawn_install, InstallProgress, Installer};
use anyhow::{anyhow, bail, Result};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tokio_util::sync::CancellationToken;

pub const TORCH_VERSION: &str = "2.14.1";
/// The CUDA release of the GPU builds (`cu126`): the newest CUDA 12 libtorch 2.14.1 is built for,
/// the CUDA major ONNX Runtime 1.22's CUDA provider needs, and the widest driver / GPU support.
pub const TORCH_CUDA: &str = "12.6";

const MARKER_FILE: &str = "installed.json";
const KIND: &str = "libtorch";

/// One official libtorch archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TorchAsset {
    pub os: &'static str,
    pub arch: &'static str,
    pub device: Device,
    /// `cpu` or `cu126`: the folder on download.pytorch.org and the local build tag.
    pub variant: &'static str,
    /// Path under `https://download.pytorch.org/libtorch/` (`+` is `%2B` there).
    pub path: &'static str,
    /// Size of the archive in bytes.
    pub size: u64,
    /// SHA-256 of the archive (download.pytorch.org publishes none; computed by streaming and pinned).
    pub sha256: &'static str,
    /// Bytes the unpacked runtime takes (the files [`wanted_member`] picks).
    pub unpacked_bytes: u64,
    /// How many files [`wanted_member`] picks (shared libraries + build-version).
    pub files: usize,
}

pub const TORCH_ASSETS: &[TorchAsset] = &[
    TorchAsset {
        os: "windows",
        arch: "x86_64",
        device: Device::Cpu,
        variant: "cpu",
        path: "cpu/libtorch-win-shared-with-deps-2.14.1%2Bcpu.zip",
        size: 201_165_149,
        sha256: "28ffdde0a7ff3b431139709b4a91b8b6d59fde3be67b76fd88d0c913ef8973f7",
        unpacked_bytes: 308_892_939,
        files: 9,
    },
    TorchAsset {
        os: "windows",
        arch: "x86_64",
        device: Device::Gpu,
        variant: "cu126",
        path: "cu126/libtorch-win-shared-with-deps-2.14.1%2Bcu126.zip",
        size: 5_158_600_319,
        sha256: "7e65f208302ebd8501fe6beba69ce2a8b582a3d1caf17b3f00fc0b7ecd20d6e8",
        unpacked_bytes: 4_022_519_501,
        files: 37,
    },
    TorchAsset {
        os: "linux",
        arch: "x86_64",
        device: Device::Cpu,
        variant: "cpu",
        path: "cpu/libtorch-shared-with-deps-2.14.1%2Bcpu.zip",
        size: 127_853_266,
        sha256: "0f02329a5266153cffa9dc12926ff2221fa626207b894d40bd61905cc2079821",
        unpacked_bytes: 441_570_340,
        files: 7,
    },
    TorchAsset {
        os: "linux",
        arch: "x86_64",
        device: Device::Gpu,
        variant: "cu126",
        path: "cu126/libtorch-shared-with-deps-2.14.1%2Bcu126.zip",
        size: 2_437_785_836,
        sha256: "78409e1d17eb439efab01bbdde385ef3531ac3fc651ceda1117317ae9903dc7c",
        unpacked_bytes: 3_986_500_062,
        files: 27,
    },
    // Apple Silicon only: PyTorch stopped publishing Intel macOS builds after 2.2. CPU only: there is
    // no separate GPU build, and nothing in the app would use libtorch's MPS backend.
    TorchAsset {
        os: "macos",
        arch: "aarch64",
        device: Device::Cpu,
        variant: "cpu",
        path: "cpu/libtorch-macos-arm64-2.14.1.zip",
        size: 103_834_077,
        sha256: "6ab4e92bed813981cb26434db0ea12aaae7ce7c548d031a5b25032a286de1b58",
        unpacked_bytes: 388_128_127,
        files: 7,
    },
];

impl TorchAsset {
    pub fn url(&self) -> String {
        format!("https://download.pytorch.org/libtorch/{}", self.path)
    }

    /// The archive's file name (`+` decoded).
    pub fn archive(&self) -> String {
        self.path.rsplit('/').next().unwrap_or(self.path).replace("%2B", "+")
    }

    /// `2.14.1+cpu` / `2.14.1+cu126`: the local folder name (and libtorch's own build-version).
    pub fn build(&self) -> String {
        format!("{TORCH_VERSION}+{}", self.variant)
    }

    pub fn label(&self) -> String {
        match self.device {
            Device::Cpu => "CPU".into(),
            Device::Gpu => format!("GPU (CUDA {TORCH_CUDA}, NVIDIA)"),
        }
    }
}

pub fn torch_asset_for(os: &str, arch: &str, device: Device) -> Option<&'static TorchAsset> {
    TORCH_ASSETS.iter().find(|a| a.os == os && a.arch == arch && a.device == device)
}

/// The build the CPU / GPU choice downloads: its own build, or on macOS (where GPU means CoreML for
/// ONNX Runtime and libtorch has only a CPU build) the CPU build.
pub fn asset_for_choice(os: &str, arch: &str, device: Device) -> Option<&'static TorchAsset> {
    torch_asset_for(os, arch, device).or_else(|| match (device, compute::gpu_kind_for(os, arch)) {
        (Device::Gpu, Some("coreml")) => torch_asset_for(os, arch, Device::Cpu),
        _ => None,
    })
}

/// The builds offered on a platform, CPU first.
pub fn variants_for(os: &str, arch: &str) -> Vec<&'static TorchAsset> {
    [Device::Cpu, Device::Gpu].into_iter().filter_map(|d| torch_asset_for(os, arch, d)).collect()
}

fn current_variants() -> Vec<&'static TorchAsset> {
    variants_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// Whether an archive member is part of the runtime: the shared libraries directly in
/// `libtorch/lib/` (not the test libraries or the Python binding, which needs a Python install)
/// and `libtorch/build-version`. Headers, import libraries, CMake files and the rest stay out.
pub fn wanted_member(name: &str) -> bool {
    if name == "libtorch/build-version" {
        return true;
    }
    let mut parts = name.split('/');
    let (Some("libtorch"), Some("lib"), Some(file), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let shared = file.ends_with(".dll")
        || file.ends_with(".dylib")
        || file.ends_with(".so")
        || file.split(".so.").nth(1).is_some_and(|v| !v.is_empty() && v.split('.').all(|p| p.chars().all(|c| c.is_ascii_digit())));
    let skipped = ["torch_python", "_test", "backend_with_compiler", "aoti_custom_ops"].iter().any(|s| file.contains(s));
    shared && !skipped
}

/// libtorch's core library on each OS (the one exporting the `aoti_torch_*` C functions).
pub fn core_library(os: &str) -> &'static str {
    match os {
        "windows" => "torch_cpu.dll",
        "macos" => "libtorch_cpu.dylib",
        _ => "libtorch_cpu.so",
    }
}

fn cuda_library(os: &str) -> &'static str {
    if os == "windows" {
        "torch_cuda.dll"
    } else {
        "libtorch_cuda.so"
    }
}

pub fn torch_root(data_dir: &Path) -> PathBuf {
    crate::manga_deps::deps_dir(data_dir).join("libtorch")
}

/// `deps/libtorch/<version>+<cpu|cu126>/`.
pub fn asset_dir(data_dir: &Path, asset: &TorchAsset) -> PathBuf {
    torch_root(data_dir).join(asset.build())
}

pub fn is_installed(data_dir: &Path, asset: &TorchAsset) -> bool {
    let dir = asset_dir(data_dir, asset);
    dir.join(MARKER_FILE).is_file() && std::fs::metadata(dir.join(core_library(asset.os))).map(|m| m.len() > 0).unwrap_or(false)
}

/// The installed build: the chosen one when installed, else the other.
pub fn installed_asset(data_dir: &Path) -> Option<&'static TorchAsset> {
    let chosen = compute::effective(data_dir);
    let mut variants = current_variants();
    variants.sort_by_key(|a| a.device != chosen);
    variants.into_iter().find(|a| is_installed(data_dir, a))
}

/// The folder of an installed CUDA build (its CUDA and cuDNN libraries serve ONNX Runtime too).
pub fn cuda_library_dir(data_dir: &Path) -> Option<PathBuf> {
    let a = torch_asset_for(std::env::consts::OS, std::env::consts::ARCH, Device::Gpu)?;
    is_installed(data_dir, a).then(|| asset_dir(data_dir, a))
}

// ---------------------------------------------------------------------------------------------
// Runtime loading (libloading; nothing is linked)
// ---------------------------------------------------------------------------------------------

/// The result of opening the installed libtorch in this process.
#[derive(Debug, Clone, Serialize)]
pub struct TorchCheck {
    pub ok: bool,
    /// libtorch's `build-version` (`2.14.1+cu126`).
    pub build: String,
    /// The CUDA libraries (torch_cuda and its CUDA / cuDNN dependencies) loaded too.
    pub cuda_loaded: bool,
    pub error: Option<String>,
}

static LAST_CHECK: Mutex<Option<TorchCheck>> = Mutex::new(None);

/// Open one library of the runtime folder (or the TorchScript runner shim next to it); callers keep
/// it loaded for the life of the process.
pub(crate) fn open_library(path: &Path) -> Result<libloading::Library> {
    // SAFETY: loading libtorch runs its static initialisers, which only register operators; the
    // library is never unloaded (callers forget it), so no symbol outlives it.
    #[cfg(windows)]
    let lib = unsafe {
        libloading::os::windows::Library::load_with_flags(path, libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH)
            .map(libloading::Library::from)
    };
    #[cfg(not(windows))]
    let lib = unsafe { libloading::Library::new(path) };
    lib.map_err(|e| anyhow!("{} did not load: {e}", path.display()))
}

fn check_installed(data_dir: &Path) -> Result<TorchCheck> {
    let asset = installed_asset(data_dir).ok_or_else(|| anyhow!("PyTorch (libtorch) is not installed"))?;
    let dir = asset_dir(data_dir, asset);
    let core = open_library(&dir.join(core_library(asset.os)))?;
    // c10::DeviceType codes through libtorch's C ABI: CPU = 0, CUDA = 1.
    let (cpu, cuda) = unsafe {
        let cpu_code: libloading::Symbol<unsafe extern "C" fn() -> i32> = core
            .get(b"aoti_torch_device_type_cpu\0")
            .map_err(|e| anyhow!("{} has no C ABI entry point: {e}", core_library(asset.os)))?;
        let cuda_code: libloading::Symbol<unsafe extern "C" fn() -> i32> = core
            .get(b"aoti_torch_device_type_cuda\0")
            .map_err(|e| anyhow!("{} has no C ABI entry point: {e}", core_library(asset.os)))?;
        (cpu_code(), cuda_code())
    };
    std::mem::forget(core);
    if (cpu, cuda) != (0, 1) {
        bail!("libtorch reported unexpected device codes ({cpu}, {cuda})");
    }
    let cuda_loaded = if asset.device == Device::Gpu {
        std::mem::forget(open_library(&dir.join(cuda_library(asset.os)))?);
        true
    } else {
        false
    };
    let build = std::fs::read_to_string(dir.join("build-version")).map(|s| s.trim().to_string()).unwrap_or_else(|_| asset.build());
    Ok(TorchCheck { ok: true, build, cuda_loaded, error: None })
}

/// Open the installed libtorch from the data folder and check it answers through its C ABI.
pub fn check(data_dir: &Path) -> TorchCheck {
    let result = check_installed(data_dir).unwrap_or_else(|e| TorchCheck {
        ok: false,
        build: installed_asset(data_dir).map(|a| a.build()).unwrap_or_default(),
        cuda_loaded: false,
        error: Some(e.to_string()),
    });
    match &result.error {
        None => tracing::info!("PyTorch: libtorch {} loaded{}", result.build, if result.cuda_loaded { " with CUDA" } else { "" }),
        Some(e) => tracing::warn!("PyTorch: {e}"),
    }
    if let Ok(mut g) = LAST_CHECK.lock() {
        *g = Some(result.clone());
    }
    result
}

static LOADED: Mutex<Option<(PathBuf, TorchCheck)>> = Mutex::new(None);

/// Load the installed libtorch once per process (the TorchScript runner's first step): the check of
/// the first successful load is kept, so later callers do not open the libraries again.
pub fn ensure_loaded(data_dir: &Path) -> Result<TorchCheck> {
    let dir = installed_asset(data_dir).map(|a| asset_dir(data_dir, a)).ok_or_else(|| anyhow!("PyTorch (libtorch) is not installed"))?;
    if let Ok(g) = LOADED.lock() {
        if let Some((d, c)) = g.as_ref() {
            if *d == dir {
                return Ok(c.clone());
            }
        }
    }
    let c = check(data_dir);
    if let Some(e) = &c.error {
        bail!("libtorch did not load: {e}");
    }
    if let Ok(mut g) = LOADED.lock() {
        *g = Some((dir, c.clone()));
    }
    Ok(c)
}

// ---------------------------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct TorchVariant {
    pub device: Device,
    pub label: String,
    pub archive: String,
    pub url: String,
    /// Download size.
    pub size: u64,
    /// Disk space once unpacked.
    pub unpacked_bytes: u64,
    pub installed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TorchStatus {
    pub version: String,
    /// A libtorch build exists for this system.
    pub supported: bool,
    pub platform: String,
    /// The GPU choice: `cuda` (Windows / Linux x64), `coreml` (macOS: ONNX Runtime only), `None`.
    pub gpu_kind: Option<String>,
    /// CPU first; GPU only where libtorch has a CUDA build.
    pub variants: Vec<TorchVariant>,
    /// The saved CPU / GPU choice that applies here.
    pub device: Device,
    /// The installed build, if any.
    pub installed: Option<Device>,
    /// NVIDIA GPUs the driver reports (`None`: no NVIDIA driver, or not asked on this system).
    pub nvidia_gpus: Option<u32>,
    /// The last load check of this process.
    pub check: Option<TorchCheck>,
    /// The TorchScript runner shim that comes with the download (`torch_runner.rs`).
    pub runner: crate::torch_runner::RunnerStatus,
    /// What the download is for, or why it is not offered here.
    pub note: String,
    pub progress: InstallProgress,
}

pub fn status(data_dir: &Path) -> TorchStatus {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let variants: Vec<TorchVariant> = current_variants()
        .into_iter()
        .map(|a| TorchVariant {
            device: a.device,
            label: a.label(),
            archive: a.archive(),
            url: a.url(),
            size: a.size,
            unpacked_bytes: a.unpacked_bytes,
            installed: is_installed(data_dir, a),
        })
        .collect();
    let gpu_kind = compute::gpu_kind();
    let note = match (os, arch) {
        _ if variants.is_empty() && os == "macos" => {
            "PyTorch publishes no libtorch build for Intel Macs after 2.2; not offered here.".to_string()
        }
        _ if variants.is_empty() => format!("PyTorch publishes no libtorch build for {os} {arch}; not offered here."),
        ("macos", _) => "Apple Silicon: libtorch's CPU build (PyTorch publishes no separate GPU build for macOS). \
                         GPU here turns on CoreML for ONNX Runtime."
            .to_string(),
        _ => format!(
            "libtorch {TORCH_VERSION}, PyTorch's C++ runtime, loaded at runtime from the data folder. The GPU build also gives \
             ONNX Runtime its CUDA {TORCH_CUDA} and cuDNN libraries. Glossarion's TorchScript runner comes with it and \
             runs the YOLOv8 bubble detectors (Manga)."
        ),
    };
    TorchStatus {
        version: TORCH_VERSION.into(),
        supported: !variants.is_empty(),
        platform: format!("{os} {arch}"),
        gpu_kind: gpu_kind.map(String::from),
        installed: installed_asset(data_dir).map(|a| a.device),
        variants,
        device: compute::effective(data_dir),
        nvidia_gpus: if gpu_kind == Some("cuda") { compute::nvidia_gpus() } else { None },
        check: LAST_CHECK.lock().ok().and_then(|g| g.clone()),
        runner: crate::torch_runner::runner_status(data_dir),
        note,
        progress: installer_for(data_dir, KIND).progress(),
    }
}

// ---------------------------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------------------------

/// Download and unpack the build for `device` in the background (no-op while one is going on), then
/// open it once to check it loads. Returns `false` when a run was already going on.
pub fn start_install(data_dir: &Path, device: Device) -> Result<bool> {
    let asset = asset_for_choice(std::env::consts::OS, std::env::consts::ARCH, device).ok_or_else(|| {
        anyhow!(
            "PyTorch has no {} libtorch build for {} {}",
            device.as_str().to_uppercase(),
            std::env::consts::OS,
            std::env::consts::ARCH
        )
    })?;
    let data = data_dir.to_path_buf();
    Ok(spawn_install(data_dir, KIND, move |inst, cancel| async move { install(data, asset, &inst, &cancel).await }))
}

async fn install(data: PathBuf, asset: &'static TorchAsset, inst: &Installer, cancel: &CancellationToken) -> Result<()> {
    inst.update(|p| {
        p.item = format!("PyTorch (libtorch {})", asset.build());
        p.phase = "downloading".into();
        p.total_bytes = crate::torch_runner::runner_download_bytes_for(&data, asset);
    });
    let client = download_client();
    let mut on_bytes = |n: u64| inst.update(|p| p.done_bytes = n);
    install_runtime(&client, &data, asset, cancel, &mut on_bytes, &|phase: &str| inst.update(|p| p.phase = phase.into())).await
}

/// Download, check and unpack `asset` when it is not installed, fetch the TorchScript runner shim
/// into its folder when missing, then open it once to check it loads. `on_bytes` counts the archive's
/// bytes, then the shim's after them.
pub(crate) async fn install_runtime(
    client: &reqwest::Client,
    data: &Path,
    asset: &'static TorchAsset,
    cancel: &CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
    on_phase: &(dyn Fn(&str) + Sync),
) -> Result<()> {
    let mut base = 0u64;
    if !is_installed(data, asset) {
        on_phase("downloading");
        let downloads = torch_root(data).join(".downloads");
        std::fs::create_dir_all(&downloads)?;
        let archive = downloads.join(asset.archive());
        download_verified(client, &asset.url(), &archive, Some(asset.size), Some(asset.sha256), cancel, on_bytes).await?;
        on_phase("unpacking");
        let (d, a) = (data.to_path_buf(), archive.clone());
        tokio::task::spawn_blocking(move || unpack(&d, asset, &a))
            .await
            .map_err(|e| anyhow!("unpacking libtorch stopped: {e}"))??;
        let _ = std::fs::remove_file(&archive);
        let _ = std::fs::remove_dir(&downloads);
        base = asset.size;
    }
    if !crate::torch_runner::shim_installed(data, asset) && crate::torch_runner::shim_for(asset.os, asset.arch).is_some() {
        on_phase("downloading the TorchScript runner");
        let mut shim_bytes = |n: u64| on_bytes(base + n);
        crate::torch_runner::install_shim(client, data, asset, cancel, &mut shim_bytes).await?;
    }
    on_phase("checking");
    let d = data.to_path_buf();
    let result = tokio::task::spawn_blocking(move || check(&d)).await.map_err(|e| anyhow!("{e}"))?;
    match result.error {
        None => Ok(()),
        Some(e) => Err(anyhow!("libtorch was installed but did not load: {e}")),
    }
}

pub fn cancel_install(data_dir: &Path) {
    crate::manga_deps::cancel_install_of(data_dir, KIND);
}

/// Take the runtime out of the checked archive into a staging folder, write the marker, then rename
/// the folder into place.
fn unpack(data_dir: &Path, asset: &TorchAsset, archive: &Path) -> Result<PathBuf> {
    let final_dir = asset_dir(data_dir, asset);
    let staging = torch_root(data_dir).join(format!("{}.staging", asset.build()));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    std::fs::create_dir_all(&staging)?;
    let found = match extract_members(archive, &asset.archive(), &staging, &wanted_member) {
        Ok(f) => f,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    let core = format!("libtorch/lib/{}", core_library(asset.os));
    if !found.iter().any(|f| *f == core) {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(anyhow!("{core} is not in {}", asset.archive()));
    }
    let marker = serde_json::json!({
        "version": TORCH_VERSION,
        "build": asset.build(),
        "archive": asset.archive(),
        "sha256": asset.sha256,
        "files": found,
    });
    std::fs::write(staging.join(MARKER_FILE), serde_json::to_vec_pretty(&marker)?)?;
    if final_dir.exists() {
        std::fs::remove_dir_all(&final_dir)?;
    }
    std::fs::rename(&staging, &final_dir)?;
    Ok(final_dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn the_catalog_pins_every_offered_platform() {
        // Windows and Linux x64: CPU and CUDA 12.6
        for os in ["windows", "linux"] {
            let v = variants_for(os, "x86_64");
            assert_eq!(v.iter().map(|a| a.device).collect::<Vec<_>>(), vec![Device::Cpu, Device::Gpu], "{os}");
            assert_eq!(v[0].variant, "cpu");
            assert_eq!(v[1].variant, "cu126");
            assert!(v[1].size > v[0].size * 5, "{os}: the CUDA build carries CUDA and cuDNN");
        }
        // Apple Silicon: CPU only; Intel Macs, Windows / Linux on ARM: nothing
        let mac = variants_for("macos", "aarch64");
        assert_eq!(mac.len(), 1);
        assert_eq!(mac[0].device, Device::Cpu);
        assert!(variants_for("macos", "x86_64").is_empty());
        assert!(variants_for("windows", "aarch64").is_empty());
        assert!(variants_for("linux", "aarch64").is_empty());
        // GPU on Apple Silicon means CoreML for ONNX Runtime; PyTorch stays the CPU build
        assert_eq!(asset_for_choice("macos", "aarch64", Device::Gpu), torch_asset_for("macos", "aarch64", Device::Cpu));
        assert_eq!(asset_for_choice("windows", "x86_64", Device::Gpu).unwrap().variant, "cu126");
        assert_eq!(asset_for_choice("linux", "aarch64", Device::Gpu), None);

        for a in TORCH_ASSETS {
            assert_eq!(a.sha256.len(), 64, "{}", a.path);
            assert!(a.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{}", a.path);
            assert!(a.size > 50_000_000 && a.unpacked_bytes > 100_000_000, "{}", a.path);
            assert!(a.files >= 7, "{}", a.path);
            assert!(a.path.starts_with(&format!("{}/", a.variant)), "{}", a.path);
            assert!(a.path.contains(TORCH_VERSION), "{}", a.path);
            assert!(a.url().starts_with("https://download.pytorch.org/libtorch/"));
            assert!(a.archive().ends_with(".zip") && !a.archive().contains('%'));
            assert_eq!(a.device == Device::Gpu, a.variant.starts_with("cu"));
            assert_eq!(a.device == Device::Gpu, compute::gpu_kind_for(a.os, a.arch) == Some("cuda") && a.variant != "cpu");
        }
        let hashes: std::collections::HashSet<_> = TORCH_ASSETS.iter().map(|a| a.sha256).collect();
        assert_eq!(hashes.len(), TORCH_ASSETS.len());
        assert_eq!(TORCH_CUDA.replace('.', ""), "126");
        assert_eq!(torch_asset_for("windows", "x86_64", Device::Gpu).unwrap().archive(), "libtorch-win-shared-with-deps-2.14.1+cu126.zip");
        assert_eq!(torch_asset_for("linux", "x86_64", Device::Cpu).unwrap().build(), "2.14.1+cpu");
    }

    #[test]
    fn only_the_runtime_libraries_are_unpacked() {
        for keep in [
            "libtorch/build-version",
            "libtorch/lib/torch_cpu.dll",
            "libtorch/lib/c10.dll",
            "libtorch/lib/cudnn64_9.dll",
            "libtorch/lib/libtorch_cpu.so",
            "libtorch/lib/libgomp.so.1",
            "libtorch/lib/libcudart.so.12",
            "libtorch/lib/libtorch_cpu.dylib",
        ] {
            assert!(wanted_member(keep), "{keep}");
        }
        for skip in [
            "libtorch/include/torch/torch.h",
            "libtorch/lib/torch_cpu.lib",
            "libtorch/lib/libtorch_cpu.a",
            "libtorch/lib/torch_python.dll",
            "libtorch/lib/libtorchbind_test.so",
            "libtorch/lib/libjitbackend_test.so",
            "libtorch/lib/libbackend_with_compiler.so",
            "libtorch/lib/libaoti_custom_ops.so",
            "libtorch/lib/sub/x.dll",
            "libtorch/share/cmake/Torch/TorchConfig.cmake",
            "libtorch/lib/libfoo.so.txt",
            "other/lib/torch_cpu.dll",
        ] {
            assert!(!wanted_member(skip), "{skip}");
        }
    }

    #[test]
    fn unpack_takes_the_runtime_out_and_the_marker_comes_last() {
        let tmp = tempfile::tempdir().unwrap();
        let asset = TorchAsset {
            os: "linux",
            arch: "x86_64",
            device: Device::Cpu,
            variant: "cpu",
            path: "cpu/t.zip",
            size: 0,
            sha256: "",
            unpacked_bytes: 0,
            files: 0,
        };
        let zpath = tmp.path().join("t.zip");
        let write = |members: &[(&str, &[u8])]| {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&zpath).unwrap());
            for (n, b) in members {
                z.start_file(*n, zip::write::SimpleFileOptions::default()).unwrap();
                z.write_all(b).unwrap();
            }
            z.finish().unwrap();
        };
        write(&[
            ("libtorch/build-version", b"2.14.1+cpu\n".as_slice()),
            ("libtorch/lib/libtorch_cpu.so", b"core".as_slice()),
            ("libtorch/lib/libc10.so", b"c10".as_slice()),
            ("libtorch/lib/libtorchbind_test.so", b"t".as_slice()),
            ("libtorch/include/torch.h", b"h".as_slice()),
        ]);
        let dir = unpack(tmp.path(), &asset, &zpath).unwrap();
        assert_eq!(dir, asset_dir(tmp.path(), &asset));
        assert!(dir.ends_with("2.14.1+cpu"));
        assert_eq!(std::fs::read(dir.join("libtorch_cpu.so")).unwrap(), b"core".as_slice());
        assert!(dir.join("libc10.so").is_file() && dir.join("build-version").is_file() && dir.join(MARKER_FILE).is_file());
        assert!(!dir.join("libtorchbind_test.so").exists() && !dir.join("torch.h").exists());
        assert!(is_installed(tmp.path(), &asset));

        // an archive without the core library fails and leaves nothing behind
        let tmp2 = tempfile::tempdir().unwrap();
        write(&[("libtorch/lib/libc10.so", b"c10".as_slice())]);
        assert!(unpack(tmp2.path(), &asset, &zpath).is_err());
        assert!(!asset_dir(tmp2.path(), &asset).exists());
        assert!(!torch_root(tmp2.path()).join("2.14.1+cpu.staging").exists());
        assert!(!is_installed(tmp2.path(), &asset));
    }

    #[test]
    fn nothing_is_installed_in_a_new_data_folder_and_the_check_says_so() {
        let tmp = tempfile::tempdir().unwrap();
        let st = status(tmp.path());
        assert_eq!(st.installed, None);
        assert_eq!(st.device, Device::Cpu);
        assert_eq!(st.supported, !st.variants.is_empty());
        assert!(st.variants.iter().all(|v| !v.installed));
        assert!(!st.note.is_empty());
        let c = check(tmp.path());
        assert!(!c.ok);
        assert!(c.error.unwrap().contains("not installed"));
        assert!(cuda_library_dir(tmp.path()).is_none());
        // a build this system does not have is refused before anything starts
        for device in [Device::Cpu, Device::Gpu] {
            if asset_for_choice(std::env::consts::OS, std::env::consts::ARCH, device).is_none() {
                assert!(start_install(tmp.path(), device).is_err());
            }
        }
    }
}
