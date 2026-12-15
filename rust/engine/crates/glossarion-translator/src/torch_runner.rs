//! TorchScript runner on the optional PyTorch (libtorch) download (`torch_deps.rs`).
//!
//! libtorch has no C API for TorchScript (`torch::jit::load` / `Module::forward` are C++), and the app
//! has no C++ binding. So a tiny shim (`rust/torch_runner/glossarion_torch_shim.cpp`) puts a C ABI on
//! those two calls. It is built once per platform in CI against the same pinned libtorch archive
//! `torch_deps.rs` downloads (build-rust.yml, dispatched with `torch_assets`), smoke-tested there with
//! the YOLOv8 exports, and published as a release asset of this repo; its size and SHA-256 are pinned
//! below. Like libtorch it is never packaged or linked: the PyTorch download fetches it into the
//! libtorch folder (`deps/libtorch/<build>/`), where its libtorch dependencies resolve (Windows'
//! altered search path, `$ORIGIN` / `@loader_path` rpaths), and it is opened with `libloading` after
//! libtorch itself (`torch_deps::ensure_loaded`, which also loads torch_cuda for the GPU build).
//!
//! Modules are loaded from their bytes (no narrow-path issues on Windows) onto the CPU or a CUDA device
//! in float32 / float16 / bfloat16; `forward` takes float32 tensors and returns every output tensor as
//! float32 (a tuple result is flattened). What runs on it: the YOLOv8 bubble detectors (`yolo.rs`).

use crate::compute::Device;
use crate::manga_deps::download_verified;
use crate::torch_deps::{self, TorchAsset};
use anyhow::{anyhow, bail, Result};
use serde::Serialize;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

/// The shim ABI this engine speaks (`gts_abi_version`).
pub const SHIM_ABI: i32 = 1;
/// The release of this repo that holds the runner files (shims and TorchScript exports).
pub const RELEASE_TAG: &str = "torch-runner-v1";
// A separate repository, so no Glossarion updater (old builds list every release of the app
// repository, pre-releases included) ever offers these runtime files as an app version.
const RELEASE_DOWNLOADS: &str = "https://github.com/Shirochi-stack/Glossarion-models/releases/download/";

/// The release URL of a runner file.
pub fn release_url(file: &str) -> String {
    format!("{RELEASE_DOWNLOADS}{RELEASE_TAG}/{file}")
}

/// One platform's shim build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShimAsset {
    pub os: &'static str,
    pub arch: &'static str,
    /// The library's name in the libtorch folder (what the loader opens).
    pub file: &'static str,
    /// The release file name.
    pub asset: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

/// Built against libtorch 2.14.1 CPU (`torch_deps::TORCH_ASSETS`): the CUDA build exports the same
/// C++ API from the same libraries, so one shim serves both builds of a platform.
pub const SHIM_ASSETS: &[ShimAsset] = &[
    ShimAsset {
        os: "windows",
        arch: "x86_64",
        file: "glossarion_torch_shim.dll",
        asset: "glossarion_torch_shim-2.14.1-windows-x86_64.dll",
        size: SHIM_WINDOWS_SIZE,
        sha256: SHIM_WINDOWS_SHA256,
    },
    ShimAsset {
        os: "linux",
        arch: "x86_64",
        file: "libglossarion_torch_shim.so",
        asset: "libglossarion_torch_shim-2.14.1-linux-x86_64.so",
        size: SHIM_LINUX_SIZE,
        sha256: SHIM_LINUX_SHA256,
    },
    ShimAsset {
        os: "macos",
        arch: "aarch64",
        file: "libglossarion_torch_shim.dylib",
        asset: "libglossarion_torch_shim-2.14.1-macos-aarch64.dylib",
        size: SHIM_MACOS_SIZE,
        sha256: SHIM_MACOS_SHA256,
    },
];

const SHIM_WINDOWS_SIZE: u64 = 114_176;
const SHIM_WINDOWS_SHA256: &str = "848403ab76ce11df623fd072c8fd21b44fe4f342ee68d04facabbb8025001564";
const SHIM_LINUX_SIZE: u64 = 109_696;
const SHIM_LINUX_SHA256: &str = "6b34f68e1ea023621c91ea77205d9e9b09cbbb847ad1e96d3e379f58fa180d35";
const SHIM_MACOS_SIZE: u64 = 112_736;
const SHIM_MACOS_SHA256: &str = "7f3ccec6cf2251113d9c74eec84310aa77921e916326d06389bbfebe8deb3929";

impl ShimAsset {
    pub fn url(&self) -> String {
        release_url(self.asset)
    }
}

pub fn shim_for(os: &str, arch: &str) -> Option<&'static ShimAsset> {
    SHIM_ASSETS.iter().find(|s| s.os == os && s.arch == arch)
}

/// Where the shim of a libtorch build lives: next to its libraries.
pub fn shim_path(data_dir: &Path, torch: &TorchAsset) -> Option<PathBuf> {
    shim_for(torch.os, torch.arch).map(|s| torch_deps::asset_dir(data_dir, torch).join(s.file))
}

/// Whether the shim of a libtorch build is downloaded whole (its pinned size).
pub fn shim_installed(data_dir: &Path, torch: &TorchAsset) -> bool {
    let Some(spec) = shim_for(torch.os, torch.arch) else { return false };
    shim_path(data_dir, torch)
        .and_then(|p| std::fs::metadata(p).ok())
        .is_some_and(|m| m.is_file() && m.len() == spec.size)
}

/// The runner is ready: a libtorch build and its shim are installed.
pub fn runner_installed(data_dir: &Path) -> bool {
    torch_deps::installed_asset(data_dir).is_some_and(|a| shim_installed(data_dir, a))
}

/// The libtorch build the runner uses or would download: the installed one, else the CPU / GPU choice's.
fn runner_torch_asset(data_dir: &Path) -> Option<&'static TorchAsset> {
    torch_deps::installed_asset(data_dir).or_else(|| {
        torch_deps::asset_for_choice(std::env::consts::OS, std::env::consts::ARCH, crate::compute::effective(data_dir))
    })
}

/// Bytes still to download for the runner (libtorch when missing, plus the shim).
pub fn runner_download_bytes(data_dir: &Path) -> u64 {
    runner_torch_asset(data_dir).map(|t| runner_download_bytes_for(data_dir, t)).unwrap_or(0)
}

/// Bytes still to download for one libtorch build and its shim.
pub fn runner_download_bytes_for(data_dir: &Path, torch: &TorchAsset) -> u64 {
    let torch_bytes = if torch_deps::is_installed(data_dir, torch) { 0 } else { torch.size };
    let shim_bytes = match shim_for(torch.os, torch.arch) {
        Some(s) if !shim_installed(data_dir, torch) => s.size,
        _ => 0,
    };
    torch_bytes + shim_bytes
}

/// Why the runner cannot be offered on this system (`None`: it can).
pub fn unsupported_reason() -> Option<String> {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    if torch_deps::variants_for(os, arch).is_empty() {
        return Some(format!("PyTorch publishes no libtorch build for {os} {arch}, so the TorchScript runner cannot run here."));
    }
    if shim_for(os, arch).is_none() {
        return Some(format!("The TorchScript runner has no build for {os} {arch}."));
    }
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct RunnerStatus {
    /// A shim build exists for this system.
    pub supported: bool,
    pub installed: bool,
    pub file: String,
    pub size: u64,
}

pub fn runner_status(data_dir: &Path) -> RunnerStatus {
    let spec = shim_for(std::env::consts::OS, std::env::consts::ARCH);
    RunnerStatus {
        supported: spec.is_some(),
        installed: runner_installed(data_dir),
        file: spec.map(|s| s.asset.to_string()).unwrap_or_default(),
        size: spec.map(|s| s.size).unwrap_or(0),
    }
}

/// Download the shim of an installed (or just unpacked) libtorch build into its folder. No-op when it
/// is there or this platform has none.
pub async fn install_shim(
    client: &reqwest::Client,
    data_dir: &Path,
    torch: &TorchAsset,
    cancel: &CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
) -> Result<()> {
    let Some(spec) = shim_for(torch.os, torch.arch) else { return Ok(()) };
    if shim_installed(data_dir, torch) {
        return Ok(());
    }
    if spec.size == 0 || spec.sha256.is_empty() {
        bail!("the TorchScript runner for {} {} is not published yet", torch.os, torch.arch);
    }
    let dest = torch_deps::asset_dir(data_dir, torch).join(spec.file);
    download_verified(client, &spec.url(), &dest, Some(spec.size), Some(spec.sha256), cancel, on_bytes).await
}

/// Make the runner usable: the libtorch build of the CPU / GPU choice (when none is installed), its
/// shim, then one load check. The Manga "Download dependencies" screen runs this for YOLOv8.
pub async fn install_runner(
    client: &reqwest::Client,
    data_dir: &Path,
    cancel: &CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
    on_phase: &(dyn Fn(&str) + Sync),
) -> Result<()> {
    if let Some(reason) = unsupported_reason() {
        bail!(reason);
    }
    let torch = runner_torch_asset(data_dir).ok_or_else(|| anyhow!("no libtorch build for this system"))?;
    torch_deps::install_runtime(client, data_dir, torch, cancel, on_bytes, on_phase).await?;
    let data = data_dir.to_path_buf();
    tokio::task::spawn_blocking(move || open_shim(&data).map(|_| ()))
        .await
        .map_err(|e| anyhow!("{e}"))?
}

// ---------------------------------------------------------------------------------------------
// The shim's C ABI (libloading; nothing is linked)
// ---------------------------------------------------------------------------------------------

type AbiFn = unsafe extern "C" fn() -> c_int;
type SetThreadsFn = unsafe extern "C" fn(c_int);
type LoadFn = unsafe extern "C" fn(*const u8, usize, c_int, c_int, *mut c_char, usize) -> *mut c_void;
type ConfigFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FreeFn = unsafe extern "C" fn(*mut c_void);
type ForwardFn =
    unsafe extern "C" fn(*mut c_void, c_int, *const *const f32, *const *const i64, *const c_int, *mut c_char, usize) -> *mut c_void;
type CountFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type NdimFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type ShapeFn = unsafe extern "C" fn(*mut c_void, c_int) -> *const i64;
type DataFn = unsafe extern "C" fn(*mut c_void, c_int) -> *const f32;

struct Shim {
    cuda_device_count: AbiFn,
    set_num_threads: SetThreadsFn,
    load: LoadFn,
    module_config: ConfigFn,
    free: FreeFn,
    forward: ForwardFn,
    output_count: CountFn,
    output_ndim: NdimFn,
    output_shape: ShapeFn,
    output_data: DataFn,
    output_free: FreeFn,
}

static SHIM: Mutex<Option<(PathBuf, Arc<Shim>)>> = Mutex::new(None);

/// Load libtorch (and torch_cuda for the GPU build), then the shim next to it; once per process.
fn open_shim(data_dir: &Path) -> Result<Arc<Shim>> {
    let torch = torch_deps::installed_asset(data_dir).ok_or_else(|| {
        anyhow!("PyTorch (libtorch) is not installed: download it under Optional downloads > PyTorch, or with Manga > Download dependencies")
    })?;
    let path = shim_path(data_dir, torch).ok_or_else(|| anyhow!("the TorchScript runner has no build for {} {}", torch.os, torch.arch))?;
    if let Ok(g) = SHIM.lock() {
        if let Some((p, s)) = g.as_ref() {
            if *p == path {
                return Ok(s.clone());
            }
        }
    }
    if !shim_installed(data_dir, torch) {
        bail!("the TorchScript runner ({}) is not installed: run Manga > Download dependencies", path.display());
    }
    torch_deps::ensure_loaded(data_dir)?;
    let lib = torch_deps::open_library(&path)?;
    // SAFETY: the symbols are the shim's extern "C" functions with these exact signatures (ABI
    // version checked below); the library is never unloaded (forgotten), so the pointers stay valid.
    let shim = unsafe {
        macro_rules! sym {
            ($name:literal, $t:ty) => {
                *lib.get::<$t>(concat!($name, "\0").as_bytes()).map_err(|e| anyhow!("the TorchScript runner lacks {}: {e}", $name))?
            };
        }
        let abi: AbiFn = sym!("gts_abi_version", AbiFn);
        let version = abi();
        if version != SHIM_ABI {
            bail!("the TorchScript runner speaks ABI {version}, this app needs {SHIM_ABI}; download it again");
        }
        Shim {
            cuda_device_count: sym!("gts_cuda_device_count", AbiFn),
            set_num_threads: sym!("gts_set_num_threads", SetThreadsFn),
            load: sym!("gts_load", LoadFn),
            module_config: sym!("gts_module_config", ConfigFn),
            free: sym!("gts_free", FreeFn),
            forward: sym!("gts_forward", ForwardFn),
            output_count: sym!("gts_output_count", CountFn),
            output_ndim: sym!("gts_output_ndim", NdimFn),
            output_shape: sym!("gts_output_shape", ShapeFn),
            output_data: sym!("gts_output_data", DataFn),
            output_free: sym!("gts_output_free", FreeFn),
        }
    };
    std::mem::forget(lib);
    let shim = Arc::new(shim);
    tracing::info!("PyTorch: TorchScript runner loaded ({})", path.display());
    if let Ok(mut g) = SHIM.lock() {
        *g = Some((path, shim.clone()));
    }
    Ok(shim)
}

fn err_text(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let s = String::from_utf8_lossy(&buf[..end]).trim().to_string();
    if s.is_empty() {
        "libtorch gave no error message".into()
    } else {
        s
    }
}

/// CUDA devices libtorch can use (0 with the CPU build or without an NVIDIA GPU / driver).
pub fn cuda_device_count(data_dir: &Path) -> Result<usize> {
    let shim = open_shim(data_dir)?;
    // SAFETY: no arguments; the shim catches everything.
    Ok(unsafe { (shim.cuda_device_count)() }.max(0) as usize)
}

/// libtorch's intra-op thread count (`torch.set_num_threads`); 0 or less leaves libtorch's default.
pub fn set_num_threads(data_dir: &Path, n: i32) -> Result<()> {
    let shim = open_shim(data_dir)?;
    // SAFETY: plain int argument; the shim catches everything.
    unsafe { (shim.set_num_threads)(n) };
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TorchDevice {
    Cpu,
    Cuda(i32),
}

impl TorchDevice {
    fn code(self) -> c_int {
        match self {
            TorchDevice::Cpu => -1,
            TorchDevice::Cuda(i) => i.max(0),
        }
    }

    pub fn is_cuda(self) -> bool {
        matches!(self, TorchDevice::Cuda(_))
    }
}

/// The device PySide6 would pick (`torch.cuda.is_available()`): the first CUDA device when the
/// installed libtorch is the CUDA build and sees a GPU, else the CPU.
pub fn default_device(data_dir: &Path) -> TorchDevice {
    let gpu_build = torch_deps::installed_asset(data_dir).is_some_and(|a| a.device == Device::Gpu);
    if gpu_build && cuda_device_count(data_dir).unwrap_or(0) > 0 {
        TorchDevice::Cuda(0)
    } else {
        TorchDevice::Cpu
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TorchDtype {
    F32,
    F16,
    Bf16,
}

impl TorchDtype {
    fn code(self) -> c_int {
        match self {
            TorchDtype::F32 => 0,
            TorchDtype::F16 => 1,
            TorchDtype::Bf16 => 2,
        }
    }
}

/// A float32 tensor: row-major data and its shape.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorF32 {
    pub shape: Vec<i64>,
    pub data: Vec<f32>,
}

impl TensorF32 {
    pub fn new(shape: Vec<i64>, data: Vec<f32>) -> Result<Self> {
        let n: i64 = shape.iter().product();
        if shape.iter().any(|d| *d < 0) || n as usize != data.len() {
            bail!("tensor shape {shape:?} does not hold {} values", data.len());
        }
        Ok(Self { shape, data })
    }
}

struct Handle(*mut c_void);
// SAFETY: the module handle is only used under the module's mutex; libtorch modules may move between threads.
unsafe impl Send for Handle {}

/// A loaded TorchScript module.
pub struct TorchModule {
    shim: Arc<Shim>,
    handle: Mutex<Handle>,
    pub device: TorchDevice,
    pub dtype: TorchDtype,
    /// The module's `config.txt` extra file (ultralytics' export metadata), `""` when it has none.
    pub config: String,
}

impl TorchModule {
    /// Load a TorchScript file onto `device` in `dtype` (eval mode).
    pub fn load(data_dir: &Path, path: &Path, device: TorchDevice, dtype: TorchDtype) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| anyhow!("cannot read {}: {e}", path.display()))?;
        Self::load_bytes(data_dir, &bytes, device, dtype)
            .map_err(|e| anyhow!("{} did not load: {e}", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()))
    }

    pub fn load_bytes(data_dir: &Path, bytes: &[u8], device: TorchDevice, dtype: TorchDtype) -> Result<Self> {
        let shim = open_shim(data_dir)?;
        let mut err = vec![0u8; 4096];
        // SAFETY: `bytes` and `err` outlive the call and their lengths are passed; the shim copies the bytes.
        let handle = unsafe { (shim.load)(bytes.as_ptr(), bytes.len(), device.code(), dtype.code(), err.as_mut_ptr().cast(), err.len()) };
        if handle.is_null() {
            bail!(err_text(&err));
        }
        // SAFETY: the handle is valid until gts_free; the returned string is NUL-terminated and owned by it.
        let config = unsafe {
            let p = (shim.module_config)(handle);
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Ok(Self { shim, handle: Mutex::new(Handle(handle)), device, dtype, config })
    }

    /// Run `forward(*inputs)`; every tensor of the result, as float32.
    pub fn forward(&self, inputs: &[TensorF32]) -> Result<Vec<TensorF32>> {
        for t in inputs {
            let n: i64 = t.shape.iter().product();
            if n as usize != t.data.len() {
                bail!("tensor shape {:?} does not hold {} values", t.shape, t.data.len());
            }
        }
        let datas: Vec<*const f32> = inputs.iter().map(|t| t.data.as_ptr()).collect();
        let shapes: Vec<*const i64> = inputs.iter().map(|t| t.shape.as_ptr()).collect();
        let ndims: Vec<c_int> = inputs.iter().map(|t| t.shape.len() as c_int).collect();
        let mut err = vec![0u8; 4096];
        let guard = self.handle.lock().map_err(|_| anyhow!("TorchScript module poisoned"))?;
        // SAFETY: every pointer array has `inputs.len()` entries pointing into `inputs`, which outlives
        // the call; the shim copies the inputs before running.
        let out = unsafe {
            (self.shim.forward)(
                guard.0,
                inputs.len() as c_int,
                datas.as_ptr(),
                shapes.as_ptr(),
                ndims.as_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        drop(guard);
        if out.is_null() {
            bail!("TorchScript forward failed: {}", err_text(&err));
        }
        // SAFETY: `out` is a live output set until gts_output_free; shapes and data are read within bounds.
        let result = unsafe {
            let mut tensors = Vec::new();
            for i in 0..(self.shim.output_count)(out) {
                let nd = (self.shim.output_ndim)(out, i);
                let sp = (self.shim.output_shape)(out, i);
                let dp = (self.shim.output_data)(out, i);
                if nd < 0 || (nd > 0 && sp.is_null()) {
                    continue;
                }
                let shape: Vec<i64> = if nd == 0 { Vec::new() } else { std::slice::from_raw_parts(sp, nd as usize).to_vec() };
                let n = shape.iter().product::<i64>().max(0) as usize;
                let data = if n == 0 || dp.is_null() { Vec::new() } else { std::slice::from_raw_parts(dp, n).to_vec() };
                tensors.push(TensorF32 { shape, data });
            }
            (self.shim.output_free)(out);
            tensors
        };
        Ok(result)
    }
}

impl Drop for TorchModule {
    fn drop(&mut self) {
        if let Ok(h) = self.handle.lock() {
            // SAFETY: the handle came from gts_load and is freed once.
            unsafe { (self.shim.free)(h.0) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_libtorch_platform_has_a_pinned_shim() {
        for t in torch_deps::TORCH_ASSETS {
            let s = shim_for(t.os, t.arch).unwrap_or_else(|| panic!("no shim for {} {}", t.os, t.arch));
            assert_eq!(s.sha256.len(), 64, "{}", s.asset);
            assert!(s.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{}", s.asset);
            assert!(s.size > 10_000 && s.size < 50_000_000, "{}: {}", s.asset, s.size);
            assert!(s.asset.contains(torch_deps::TORCH_VERSION) && s.asset.contains(s.os) && s.asset.contains(s.arch));
            assert!(s.url().starts_with("https://github.com/Shirochi-stack/Glossarion-models/releases/download/torch-runner-v1/"));
            let ext = s.file.rsplit('.').next().unwrap();
            assert!(s.asset.ends_with(&format!(".{ext}")));
            assert_eq!(ext, match s.os { "windows" => "dll", "macos" => "dylib", _ => "so" });
        }
        assert_eq!(SHIM_ASSETS.len(), 3);
        let hashes: std::collections::HashSet<_> = SHIM_ASSETS.iter().map(|s| s.sha256).collect();
        assert_eq!(hashes.len(), SHIM_ASSETS.len());
    }

    #[test]
    fn a_new_data_folder_has_no_runner_and_says_what_is_missing() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(!runner_installed(tmp.path()));
        let e = TorchModule::load_bytes(tmp.path(), b"x", TorchDevice::Cpu, TorchDtype::F32).err().unwrap().to_string();
        assert!(e.contains("not installed"), "{e}");
        assert_eq!(default_device(tmp.path()), TorchDevice::Cpu);
        match unsupported_reason() {
            None => {
                // the libtorch download of the choice plus the shim
                let torch = runner_torch_asset(tmp.path()).unwrap();
                assert_eq!(runner_download_bytes(tmp.path()), torch.size + shim_for(torch.os, torch.arch).unwrap().size);
                assert!(runner_status(tmp.path()).supported);
            }
            Some(r) => assert!(r.contains("no libtorch build") || r.contains("no build")),
        }
    }

    #[test]
    fn a_shim_of_the_wrong_size_is_not_installed() {
        let tmp = tempfile::tempdir().unwrap();
        let torch = torch_deps::torch_asset_for("linux", "x86_64", Device::Cpu).unwrap();
        let path = shim_path(tmp.path(), torch).unwrap();
        assert!(path.ends_with("deps/libtorch/2.14.1+cpu/libglossarion_torch_shim.so") || path.ends_with("deps\\libtorch\\2.14.1+cpu\\libglossarion_torch_shim.so"));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"short").unwrap();
        assert!(!shim_installed(tmp.path(), torch));
        std::fs::write(&path, vec![0u8; shim_for("linux", "x86_64").unwrap().size as usize]).unwrap();
        assert!(shim_installed(tmp.path(), torch));
    }

    #[test]
    fn tensors_check_their_shape() {
        assert!(TensorF32::new(vec![1, 3, 2, 2], vec![0.0; 12]).is_ok());
        assert!(TensorF32::new(vec![1, 3, 2, 2], vec![0.0; 11]).is_err());
        assert!(TensorF32::new(vec![-1, 2], vec![]).is_err());
        assert_eq!(TorchDevice::Cpu.code(), -1);
        assert_eq!(TorchDevice::Cuda(1).code(), 1);
        assert_eq!((TorchDtype::F32.code(), TorchDtype::F16.code(), TorchDtype::Bf16.code()), (0, 1, 2));
        assert_eq!(err_text(b"boom\0junk"), "boom");
        assert_eq!(err_text(b"\0"), "libtorch gave no error message");
    }
}
