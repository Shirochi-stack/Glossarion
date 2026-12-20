//! The CPU / GPU choice of the optional downloads (dependency welcome screen and Settings > Optional
//! downloads). One choice picks both runtime builds:
//!
//! - PyTorch (libtorch, `torch_deps.rs`): the CPU build or the CUDA 12.6 build (Windows / Linux x64).
//! - ONNX Runtime (manga, `manga_deps.rs`): the CPU build, or the CUDA build on Windows / Linux x64;
//!   on macOS the one official build carries the CoreML provider, which GPU turns on.
//!
//! The choice lives in `<data dir>/deps/compute.json` (`{"device": "cpu" | "gpu"}`); CPU when absent.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    #[default]
    Cpu,
    Gpu,
}

impl Device {
    pub fn as_str(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Gpu => "gpu",
        }
    }

    pub fn parse(s: &str) -> Option<Device> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Some(Device::Cpu),
            "gpu" | "cuda" => Some(Device::Gpu),
            _ => None,
        }
    }
}

/// How the GPU choice accelerates on a platform: `"cuda"` (NVIDIA, Windows / Linux x64) or
/// `"coreml"` (macOS, ONNX Runtime only; libtorch has no GPU build to download there). `None`: GPU
/// is not offered.
pub fn gpu_kind_for(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("windows", "x86_64") | ("linux", "x86_64") => Some("cuda"),
        ("macos", _) => Some("coreml"),
        _ => None,
    }
}

pub fn gpu_kind() -> Option<&'static str> {
    gpu_kind_for(std::env::consts::OS, std::env::consts::ARCH)
}

fn choice_path(data_dir: &Path) -> PathBuf {
    data_dir.join("deps").join("compute.json")
}

/// The saved choice (CPU when nothing was saved).
pub fn saved(data_dir: &Path) -> Device {
    std::fs::read(choice_path(data_dir))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v.get("device").and_then(|d| d.as_str()).and_then(Device::parse))
        .unwrap_or_default()
}

/// The choice that applies here: GPU only where it is offered.
pub fn effective(data_dir: &Path) -> Device {
    match saved(data_dir) {
        Device::Gpu if gpu_kind().is_some() => Device::Gpu,
        _ => Device::Cpu,
    }
}

pub fn save(data_dir: &Path, device: Device) -> Result<()> {
    let path = choice_path(data_dir);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(&serde_json::json!({ "device": device.as_str() }))?)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

/// NVIDIA GPUs the CUDA driver reports (`cuInit` + `cuDeviceGetCount` from nvcuda.dll / libcuda.so.1,
/// opened at runtime). `None` without an NVIDIA driver, and on macOS. Asked once per process.
pub fn nvidia_gpus() -> Option<u32> {
    static COUNT: OnceLock<Option<u32>> = OnceLock::new();
    *COUNT.get_or_init(probe_cuda_driver)
}

#[cfg(any(windows, target_os = "linux"))]
fn probe_cuda_driver() -> Option<u32> {
    let name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
    // SAFETY: the CUDA driver API's two plain C functions, called with valid arguments; the library
    // stays loaded for the life of the process (other CUDA users in the process share it).
    unsafe {
        let lib = libloading::Library::new(name).ok()?;
        let init: unsafe extern "system" fn(u32) -> i32 = *lib.get(b"cuInit\0").ok()?;
        let count: unsafe extern "system" fn(*mut i32) -> i32 = *lib.get(b"cuDeviceGetCount\0").ok()?;
        if init(0) != 0 {
            std::mem::forget(lib);
            return Some(0);
        }
        let mut n = 0i32;
        let ok = count(&mut n) == 0;
        std::mem::forget(lib);
        ok.then_some(n.max(0) as u32)
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
fn probe_cuda_driver() -> Option<u32> {
    None
}

/// The first NVIDIA card's name from the same driver (`cuDeviceGetName`, as `tts_voice_setup.nvidia_gpu`
/// in the Python apps): `None` without a card or driver. The setup installer shows it next to GPU
/// acceleration. Asked once per process.
pub fn nvidia_gpu_name() -> Option<String> {
    static NAME: OnceLock<Option<String>> = OnceLock::new();
    NAME.get_or_init(|| if nvidia_gpus().unwrap_or(0) > 0 { probe_cuda_name() } else { None }).clone()
}

#[cfg(any(windows, target_os = "linux"))]
fn probe_cuda_name() -> Option<String> {
    let lib_name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
    // SAFETY: the driver API's plain C functions with valid arguments (the library was opened and
    // initialised by `probe_cuda_driver`; it stays loaded).
    unsafe {
        let lib = libloading::Library::new(lib_name).ok()?;
        let get: unsafe extern "system" fn(*mut i32, i32) -> i32 = *lib.get(b"cuDeviceGet\0").ok()?;
        let get_name: unsafe extern "system" fn(*mut u8, i32, i32) -> i32 = *lib.get(b"cuDeviceGetName\0").ok()?;
        let mut device = 0i32;
        let mut buf = [0u8; 256];
        let name = if get(&mut device, 0) == 0 && get_name(buf.as_mut_ptr(), 256, device) == 0 {
            let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
            String::from_utf8_lossy(&buf[..end]).trim().to_string()
        } else {
            String::new()
        };
        std::mem::forget(lib);
        Some(if name.is_empty() { "NVIDIA GPU".to_string() } else { name })
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
fn probe_cuda_name() -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_is_the_default_and_the_choice_is_kept() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(saved(tmp.path()), Device::Cpu);
        assert_eq!(effective(tmp.path()), Device::Cpu);
        save(tmp.path(), Device::Gpu).unwrap();
        assert_eq!(saved(tmp.path()), Device::Gpu);
        assert_eq!(effective(tmp.path()), if gpu_kind().is_some() { Device::Gpu } else { Device::Cpu });
        save(tmp.path(), Device::Cpu).unwrap();
        assert_eq!(saved(tmp.path()), Device::Cpu);
    }

    #[test]
    fn gpu_is_cuda_on_windows_and_linux_x64_and_coreml_on_macos() {
        assert_eq!(gpu_kind_for("windows", "x86_64"), Some("cuda"));
        assert_eq!(gpu_kind_for("linux", "x86_64"), Some("cuda"));
        assert_eq!(gpu_kind_for("macos", "aarch64"), Some("coreml"));
        assert_eq!(gpu_kind_for("windows", "aarch64"), None);
        assert_eq!(gpu_kind_for("linux", "aarch64"), None);
        assert_eq!(Device::parse("GPU"), Some(Device::Gpu));
        assert_eq!(Device::parse("x"), None);
    }

    #[test]
    fn the_driver_probe_never_fails() {
        // CI runners have no NVIDIA driver: None (or Some(0)); never a crash.
        let _ = nvidia_gpus();
    }
}
