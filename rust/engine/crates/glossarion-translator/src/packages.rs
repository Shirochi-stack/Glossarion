//! Settings > About & Updates > Packages: the optional downloads of Glossarion Rust in the same
//! catalog, groups and words as the Python apps (`src/runtime_packages.py`), over the engine's own
//! download code. Rust's packages are native libraries and models, not Python wheels:
//!
//! - `app` (Mandatory, locked): the app itself.
//! - `manga` (Recommended): ONNX Runtime (`manga_deps.rs`) and the models the Manga Options use. It is
//!   the same background run as the Manga tab's "Download dependencies", so either screen shows it.
//! - `pytorch` (Recommended): CPU libtorch and its TorchScript runner (YOLOv8 detectors).
//! - `gpu` (Recommended, "PyTorch (GPU)"): ONNX Runtime's CUDA build and CUDA libtorch (`torch_deps.rs`), the
//!   GPU build of `pytorch` ([`variant_of`]): the Packages tab shows the two as one "PyTorch" entry with a
//!   CPU / GPU choice, CPU chosen by default. Installing it sets the CPU / GPU choice to GPU and replaces `pytorch`.
//! - `qa_truncation` (Optional): all-MiniLM-L6-v2's ONNX export (`runtime_data.rs`) on ONNX Runtime.
//! - `ffmpeg` (Optional): ffmpeg and ffprobe (`ffmpeg_deps.rs`), the same download and run as the Optional
//!   downloads screen's ffmpeg row.
//! - `huggingface`, `argos`: listed as "Not available here", with the reason (Rust has no port).
//!
//! The Python catalog's `local_voice` is left out: Glossarion Rust's local Halgakos voice runs on
//! KoboldCpp and asks before its own download the first time it is used (`download_confirm.rs`).
//!
//! A removal deletes the package's folders and files; what the running app still holds open (a
//! loaded ONNX Runtime or libtorch on Windows) is written to `deps/packages_pending.json` and
//! deleted by [`finish_pending`] when the engine next starts ("Restart Glossarion to finish.").

use crate::compute::{self, Device};
use crate::manga_deps::{self, download_client, install_running, installer_for, spawn_install, DepItem, InstallProgress};
use crate::manga_settings::MangaSettings;
use crate::{ffmpeg_deps, runtime_data, torch_deps};
use serde::Serialize;
use serde_json::json;
use std::path::{Path, PathBuf};

pub const GROUPS: &[(&str, &str)] = &[("mandatory", "Mandatory"), ("recommended", "Recommended"), ("optional", "Optional")];

pub const STATE_BUILT_IN: &str = "built_in";
pub const STATE_INSTALLED: &str = "installed";
pub const STATE_MISSING: &str = "missing";
pub const STATE_UNAVAILABLE: &str = "unavailable";

pub const RESTART_NOTE: &str = "Restart Glossarion to finish.";
pub const ERR_UNKNOWN: &str = "Unknown package: {id}.";
pub const ERR_PLATFORM: &str = "{title} is not available on this system.";
pub const ERR_INCLUDED: &str = "{other} already includes {title}.";
pub const ERR_BUILT_IN_REMOVE: &str = "{title} is built into this app and cannot be removed.";
pub const ERR_CANCELLED: &str = "Download cancelled. Starting it again resumes where it stopped.";
pub const ERR_BUSY: &str = "Another package download is running.";

/// `STATE_LABELS` of the Python apps.
pub fn state_label(state: &str) -> &'static str {
    match state {
        STATE_BUILT_IN => "Built in",
        STATE_INSTALLED => "Installed",
        STATE_MISSING => "Not installed",
        _ => "Not available here",
    }
}

/// One catalog entry: id, title and group as in `runtime_packages.CATALOG`; the "what it is for" line
/// says what the Rust package holds.
#[derive(Debug, Clone, Copy)]
pub struct PackageDef {
    pub id: &'static str,
    pub title: &'static str,
    pub purpose: &'static str,
    pub group: &'static str,
    /// Why Glossarion Rust cannot offer it (`None`: it can, where the platform has a build).
    pub not_in_rust: Option<&'static str>,
}

pub const CATALOG: &[PackageDef] = &[
    PackageDef { id: "app", title: "Glossarion", purpose: "The app itself.", group: "mandatory", not_in_rust: None },
    PackageDef {
        id: "manga",
        title: "Manga translation",
        purpose: "OCR, bubble detection and cleaning with ONNX models (ONNX Runtime and the models your Manga Options use).",
        group: "recommended",
        not_in_rust: None,
    },
    PackageDef {
        id: "gpu",
        title: "PyTorch (GPU)",
        purpose: "CUDA libtorch and ONNX Runtime GPU, so the manga models run on an NVIDIA card.",
        group: "recommended",
        not_in_rust: None,
    },
    PackageDef {
        id: "pytorch",
        title: "PyTorch (CPU)",
        purpose: "For the PyTorch (YOLOv8) bubble detectors: libtorch and its TorchScript runner.",
        group: "recommended",
        not_in_rust: None,
    },
    PackageDef {
        id: "huggingface",
        title: "Hugging Face models",
        purpose: "RT-DETR detector and Qwen-Image-Edit cleaning (transformers, diffusers).",
        group: "optional",
        not_in_rust: Some("Glossarion Rust runs RT-DETR in Manga translation and has no Qwen-Image-Edit cleaning."),
    },
    PackageDef {
        id: "qa_truncation",
        title: "QA truncation check",
        purpose: "Finds silently cut-off chapters in QA Scan (all-MiniLM-L6-v2 on ONNX Runtime).",
        group: "optional",
        not_in_rust: None,
    },
    PackageDef {
        id: "argos",
        title: "Offline translator",
        purpose: "Argos Translate: a fallback translator that works without internet.",
        group: "optional",
        not_in_rust: Some("Glossarion Rust has no Argos Translate."),
    },
    PackageDef {
        id: "ffmpeg",
        title: "Video subtitles (ffmpeg)",
        purpose: "Reads video and audio files, adds translated subtitles to them and makes Interactive Images GIFs (ffmpeg and ffprobe).",
        group: "optional",
        not_in_rust: None,
    },
];

pub fn get_package(id: &str) -> Result<&'static PackageDef, String> {
    CATALOG.iter().find(|p| p.id == id).ok_or_else(|| ERR_UNKNOWN.replace("{id}", id))
}

fn title_of(id: &str) -> &'static str {
    get_package(id).map(|p| p.title).unwrap_or("")
}

/// `verified_download.format_size`: "512 KB", "9.5 MB", "95 MB", "1.2 GB" (1024-based).
pub fn format_size(bytes: u64) -> String {
    let value = bytes as f64;
    for (unit, step) in [("GB", 1024f64.powi(3)), ("MB", 1024f64.powi(2)), ("KB", 1024f64)] {
        if value >= step {
            let scaled = value / step;
            return if scaled < 10.0 { format!("{scaled:.1} {unit}") } else { format!("{scaled:.0} {unit}") };
        }
    }
    format!("{bytes} B")
}

/// An NVIDIA GPU answered the driver probe (cached by `compute`).
pub fn nvidia_gpu() -> bool {
    compute::gpu_kind() == Some("cuda") && compute::nvidia_gpus().unwrap_or(0) > 0
}

/// The package this one is another build of (`gpu` of `pytorch`, as `runtime_packages.Package.variant_of`):
/// shown with it as one entry with a choice, the base package chosen by default.
pub fn variant_of(id: &str) -> Option<&'static str> {
    match id {
        "gpu" => Some("pytorch"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------------------------

/// One line of what a package downloads.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PackageItem {
    pub name: String,
    pub installed: bool,
    /// Bytes still to download (0 when installed).
    pub size: u64,
}

impl From<&DepItem> for PackageItem {
    fn from(i: &DepItem) -> Self {
        PackageItem { name: i.name.clone(), installed: i.installed, size: i.download_bytes }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PackageStatus {
    pub id: String,
    pub title: String,
    pub purpose: String,
    pub group: String,
    /// The package this one is another build of (`gpu`: `pytorch`).
    pub variant_of: Option<String>,
    pub state: String,
    pub label: String,
    /// Bytes still to download.
    pub size: u64,
    pub size_text: String,
    pub items: Vec<PackageItem>,
    pub installable: bool,
    pub removable: bool,
    pub locked: bool,
    /// The package that already holds this one (`pytorch` inside `gpu`).
    pub included_in: Option<String>,
    pub restart_required: bool,
    /// Why it cannot be installed or removed, or what is left to do.
    pub reason: Option<String>,
    pub progress: InstallProgress,
}

#[derive(Debug, Clone, Serialize)]
pub struct PackagesStatus {
    pub packages: Vec<PackageStatus>,
    /// `[id, title]` in display order.
    pub groups: Vec<(String, String)>,
    pub nvidia_gpu: bool,
    /// The NVIDIA card's name from the driver, for "NVIDIA GeForce RTX 4090 found" beside the GPU choice.
    pub gpu_name: Option<String>,
    /// The package whose download is running, if any.
    pub busy: Option<String>,
    pub folder: String,
    pub restart_note: String,
}

/// The install run of each package (`manga` is shared with the Manga tab).
fn kind_of(id: &str) -> Option<&'static str> {
    match id {
        "manga" => Some("manga"),
        "gpu" => Some("gpu"),
        "pytorch" => Some("libtorch"),
        "qa_truncation" => Some("qa_truncation"),
        "ffmpeg" => Some(ffmpeg_deps::KIND),
        _ => None,
    }
}

fn os_arch() -> (&'static str, &'static str) {
    (std::env::consts::OS, std::env::consts::ARCH)
}

fn cpu_torch() -> Option<&'static torch_deps::TorchAsset> {
    let (os, arch) = os_arch();
    torch_deps::torch_asset_for(os, arch, Device::Cpu)
}

fn gpu_torch() -> Option<&'static torch_deps::TorchAsset> {
    let (os, arch) = os_arch();
    torch_deps::torch_asset_for(os, arch, Device::Gpu)
}

/// Both halves of `gpu` exist for this machine (Windows / Linux x64).
fn gpu_assets() -> Option<(&'static manga_deps::OrtAsset, &'static torch_deps::TorchAsset)> {
    Some((manga_deps::current_gpu_ort_asset()?, gpu_torch()?))
}

fn gpu_installed(data_dir: &Path) -> bool {
    gpu_assets().is_some_and(|(o, t)| manga_deps::ort_build_installed(data_dir, o) && torch_deps::is_installed(data_dir, t))
}

fn any_ort_installed(data_dir: &Path) -> bool {
    manga_deps::ORT_ASSETS
        .iter()
        .filter(|a| (a.os, a.arch) == os_arch())
        .any(|a| manga_deps::ort_build_installed(data_dir, a))
}

const QA_ASSETS: [&runtime_data::DataAsset; 2] = [&runtime_data::MINILM_ONNX, &runtime_data::MINILM_VOCAB];

fn items_of(data_dir: &Path, settings: &MangaSettings, id: &str) -> Vec<PackageItem> {
    match id {
        "manga" => manga_deps::package_status(data_dir, settings).items.iter().map(PackageItem::from).collect(),
        "gpu" => match gpu_assets() {
            Some((o, t)) => {
                let ort = manga_deps::ort_build_installed(data_dir, o);
                let torch_left = crate::torch_runner::runner_download_bytes_for(data_dir, t);
                vec![
                    PackageItem {
                        name: format!("ONNX Runtime {} (GPU)", manga_deps::ORT_VERSION),
                        installed: ort,
                        size: if ort { 0 } else { o.size },
                    },
                    PackageItem {
                        name: format!("PyTorch (libtorch {})", t.build()),
                        installed: torch_left == 0 && torch_deps::is_installed(data_dir, t),
                        size: torch_left,
                    },
                ]
            }
            None => Vec::new(),
        },
        "pytorch" => match cpu_torch() {
            Some(t) => {
                let left = crate::torch_runner::runner_download_bytes_for(data_dir, t);
                vec![PackageItem {
                    name: format!("PyTorch (libtorch {}) + TorchScript runner", t.build()),
                    installed: left == 0 && torch_deps::is_installed(data_dir, t),
                    size: left,
                }]
            }
            None => Vec::new(),
        },
        "qa_truncation" => {
            let mut items: Vec<PackageItem> = QA_ASSETS
                .iter()
                .map(|a| {
                    let ok = runtime_data::installed_path(data_dir, a).is_some();
                    PackageItem { name: a.name.to_string(), installed: ok, size: if ok { 0 } else { a.size } }
                })
                .collect();
            // The check runs on ONNX Runtime: fetched with it when no build is there yet.
            if !any_ort_installed(data_dir) {
                if let Some(o) = manga_deps::chosen_ort_asset(data_dir) {
                    items.push(PackageItem {
                        name: format!("ONNX Runtime {}", manga_deps::ORT_VERSION),
                        installed: false,
                        size: o.size,
                    });
                }
            }
            items
        }
        "ffmpeg" => ffmpeg_deps::current_assets()
            .into_iter()
            .map(|a| {
                let ok = ffmpeg_deps::installed_path_for(data_dir, a).is_some();
                PackageItem { name: format!("{} {}", a.tool, ffmpeg_deps::FFMPEG_VERSION), installed: ok, size: if ok { 0 } else { a.size } }
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn progress_of(data_dir: &Path, id: &str) -> InstallProgress {
    kind_of(id).map(|k| installer_for(data_dir, k).progress()).unwrap_or_default()
}

/// The package whose download is running for this data folder.
pub fn busy(data_dir: &Path) -> Option<String> {
    ["manga", "gpu", "pytorch", "qa_truncation", "ffmpeg"]
        .into_iter()
        .find(|id| kind_of(id).is_some_and(|k| install_running(data_dir, k)))
        .map(String::from)
}

pub fn status(data_dir: &Path, settings: &MangaSettings, id: &str) -> Result<PackageStatus, String> {
    let p = get_package(id)?;
    let pending = pending_ids(data_dir);
    let mut st = PackageStatus {
        id: p.id.into(),
        title: p.title.into(),
        purpose: p.purpose.into(),
        group: p.group.into(),
        variant_of: variant_of(p.id).map(String::from),
        state: STATE_MISSING.into(),
        label: String::new(),
        size: 0,
        size_text: String::new(),
        items: Vec::new(),
        installable: false,
        removable: false,
        locked: p.group == "mandatory",
        included_in: None,
        restart_required: pending.iter().any(|x| x == p.id),
        reason: None,
        progress: progress_of(data_dir, p.id),
    };
    let supported = match p.id {
        "app" => true,
        "manga" | "qa_truncation" => manga_deps::current_ort_asset().is_some(),
        "gpu" => gpu_assets().is_some(),
        "pytorch" => cpu_torch().is_some(),
        "ffmpeg" => ffmpeg_deps::current_asset().is_some(),
        _ => false,
    };
    if p.id == "app" {
        st.state = STATE_BUILT_IN.into();
    } else if let Some(why) = p.not_in_rust {
        st.state = STATE_UNAVAILABLE.into();
        st.reason = Some(why.into());
    } else if !supported {
        st.state = STATE_UNAVAILABLE.into();
        st.reason = Some(ERR_PLATFORM.replace("{title}", p.title));
    } else {
        st.items = items_of(data_dir, settings, p.id);
        let installed = match p.id {
            "manga" => manga_deps::package_status(data_dir, settings).installed,
            "gpu" => gpu_installed(data_dir),
            _ => !st.items.is_empty() && st.items.iter().all(|i| i.installed),
        };
        if p.id == "pytorch" && gpu_installed(data_dir) {
            // GPU acceleration's CUDA libtorch serves everything the CPU build would.
            st.state = STATE_INSTALLED.into();
            st.included_in = Some("gpu".into());
            st.reason = Some(ERR_INCLUDED.replace("{other}", title_of("gpu")).replace("{title}", p.title));
            // a CPU build left from before can still be removed
            st.removable = cpu_torch().is_some_and(|t| torch_deps::is_installed(data_dir, t));
            st.items.iter_mut().for_each(|i| i.size = 0);
        } else if installed {
            st.state = STATE_INSTALLED.into();
            st.removable = true;
        } else {
            st.installable = !st.restart_required;
            st.removable = removable_leftovers(data_dir, settings, p.id);
        }
        st.size = st.items.iter().map(|i| i.size).sum();
        if st.state == STATE_INSTALLED {
            st.size = 0;
        }
    }
    if st.restart_required {
        st.reason = Some(RESTART_NOTE.into());
    }
    st.label = state_label(&st.state).into();
    st.size_text = if st.size > 0 { format_size(st.size) } else { String::new() };
    Ok(st)
}

/// Something of a missing package is on disk (part of it installed): Remove still frees it.
fn removable_leftovers(data_dir: &Path, settings: &MangaSettings, id: &str) -> bool {
    removal_paths(data_dir, settings, id).iter().any(|p| p.exists())
}

pub fn statuses(data_dir: &Path, settings: &MangaSettings) -> PackagesStatus {
    PackagesStatus {
        packages: CATALOG.iter().filter_map(|p| status(data_dir, settings, p.id).ok()).collect(),
        groups: GROUPS.iter().map(|(id, t)| (id.to_string(), t.to_string())).collect(),
        nvidia_gpu: nvidia_gpu(),
        gpu_name: if nvidia_gpu() { compute::nvidia_gpu_name() } else { None },
        busy: busy(data_dir),
        folder: manga_deps::deps_dir(data_dir).to_string_lossy().into_owned(),
        restart_note: RESTART_NOTE.into(),
    }
}

// ---------------------------------------------------------------------------------------------
// Install
// ---------------------------------------------------------------------------------------------

/// Start the download of one package in the background. `Err` is the text to show.
pub fn install(data_dir: &Path, settings: &MangaSettings, id: &str) -> Result<(), String> {
    let st = status(data_dir, settings, id)?;
    if st.locked || st.state == STATE_BUILT_IN {
        return Ok(());
    }
    if st.state == STATE_UNAVAILABLE {
        return Err(st.reason.unwrap_or_else(|| ERR_PLATFORM.replace("{title}", &st.title)));
    }
    if let Some(other) = &st.included_in {
        return Err(ERR_INCLUDED.replace("{other}", title_of(other)).replace("{title}", &st.title));
    }
    if st.restart_required {
        return Err(RESTART_NOTE.into());
    }
    if st.state == STATE_INSTALLED {
        return Ok(());
    }
    if let Some(other) = busy(data_dir) {
        if other == id {
            return Ok(());
        }
        return Err(ERR_BUSY.into());
    }
    match id {
        "manga" => {
            manga_deps::start_package_install(data_dir, settings);
        }
        "pytorch" => {
            torch_deps::start_install(data_dir, Device::Cpu).map_err(|e| e.to_string())?;
        }
        "gpu" => start_gpu_install(data_dir)?,
        "qa_truncation" => start_qa_install(data_dir),
        "ffmpeg" => {
            ffmpeg_deps::start_install(data_dir).map_err(|e| e.to_string())?;
        }
        _ => return Err(ERR_UNKNOWN.replace("{id}", id)),
    }
    Ok(())
}

/// ONNX Runtime's CUDA build, then CUDA libtorch and its runner; the CPU / GPU choice becomes GPU
/// first (so the Manga tab and the detectors use them), and the CPU libtorch goes afterwards.
fn start_gpu_install(data_dir: &Path) -> Result<(), String> {
    let (ort, torch) = gpu_assets().ok_or_else(|| ERR_PLATFORM.replace("{title}", title_of("gpu")))?;
    compute::save(data_dir, Device::Gpu).map_err(|e| format!("could not save the CPU / GPU choice: {e}"))?;
    let data = data_dir.to_path_buf();
    spawn_install(data_dir, "gpu", move |inst, cancel| async move {
        let ort_left = if manga_deps::ort_build_installed(&data, ort) { 0 } else { ort.size };
        let torch_left = crate::torch_runner::runner_download_bytes_for(&data, torch);
        inst.update(|p| {
            p.total_bytes = ort_left + torch_left;
            p.item = format!("ONNX Runtime {} (GPU)", manga_deps::ORT_VERSION);
            p.phase = "downloading".into();
        });
        let client = download_client();
        {
            let mut on_bytes = |n: u64| inst.update(|p| p.done_bytes = n);
            manga_deps::install_ort_build(&client, &data, ort, &cancel, &mut on_bytes, &|ph: &str| inst.update(|p| p.phase = ph.into()))
                .await?;
        }
        inst.update(|p| {
            p.item = format!("PyTorch (libtorch {})", torch.build());
            p.phase = "downloading".into();
            p.done_bytes = ort_left;
        });
        {
            let mut on_bytes = |n: u64| inst.update(|p| p.done_bytes = ort_left + n);
            torch_deps::install_runtime(&client, &data, torch, &cancel, &mut on_bytes, &|ph: &str| inst.update(|p| p.phase = ph.into()))
                .await?;
        }
        // GPU acceleration replaces PyTorch (CPU).
        if let Some(cpu) = cpu_torch() {
            if torch_deps::is_installed(&data, cpu) {
                delete_paths(&data, "pytorch", &[torch_deps::asset_dir(&data, cpu)]);
            }
        }
        Ok(())
    });
    Ok(())
}

fn start_qa_install(data_dir: &Path) {
    let data = data_dir.to_path_buf();
    spawn_install(data_dir, "qa_truncation", move |inst, cancel| async move {
        let client = download_client();
        let ort = (!any_ort_installed(&data)).then(|| manga_deps::chosen_ort_asset(&data)).flatten();
        let missing: Vec<&'static runtime_data::DataAsset> =
            QA_ASSETS.into_iter().filter(|a| runtime_data::installed_path(&data, a).is_none()).collect();
        let mut base = 0u64;
        inst.update(|p| {
            p.total_bytes = missing.iter().map(|a| a.size).sum::<u64>() + ort.map(|o| o.size).unwrap_or(0);
            p.phase = "downloading".into();
        });
        for a in missing {
            inst.update(|p| p.item = a.name.to_string());
            let start = base;
            let watch = {
                let inst = inst.clone();
                let cancel = cancel.clone();
                tokio::spawn(async move {
                    while !cancel.is_cancelled() {
                        let done = runtime_data::progress(a.id).done_bytes;
                        inst.update(|p| p.done_bytes = start + done);
                        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                    }
                })
            };
            let result = runtime_data::install(&data, a, &cancel).await;
            watch.abort();
            result?;
            base += a.size;
            inst.update(|p| p.done_bytes = base);
        }
        if let Some(o) = ort {
            inst.update(|p| p.item = format!("ONNX Runtime {}", manga_deps::ORT_VERSION));
            let mut on_bytes = |n: u64| inst.update(|p| p.done_bytes = base + n);
            manga_deps::install_ort_build(&client, &data, o, &cancel, &mut on_bytes, &|ph: &str| inst.update(|p| p.phase = ph.into()))
                .await?;
        }
        Ok(())
    });
}

/// Stop the download of one package (finished files stay; the next Install resumes).
pub fn cancel(data_dir: &Path, id: &str) -> Result<(), String> {
    get_package(id)?;
    if let Some(kind) = kind_of(id) {
        manga_deps::cancel_install_of(data_dir, kind);
    }
    if id == "qa_truncation" {
        runtime_data::cancel_all();
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Remove
// ---------------------------------------------------------------------------------------------

/// What Remove deletes for each package.
fn removal_paths(data_dir: &Path, settings: &MangaSettings, id: &str) -> Vec<PathBuf> {
    match id {
        "manga" => {
            let mut out: Vec<PathBuf> = manga_deps::current_ort_asset().map(|a| manga_deps::asset_dir(data_dir, a)).into_iter().collect();
            let dir = crate::manga::manga_models_dir(data_dir);
            for m in crate::manga_options::required_models(settings) {
                if let Some(spec) = crate::manga::model_spec(m) {
                    out.extend(spec.files.iter().map(|f| dir.join(f.filename)));
                }
            }
            out
        }
        "gpu" => match gpu_assets() {
            Some((o, t)) => vec![manga_deps::asset_dir(data_dir, o), torch_deps::asset_dir(data_dir, t)],
            None => Vec::new(),
        },
        "pytorch" => cpu_torch().map(|t| torch_deps::asset_dir(data_dir, t)).into_iter().collect(),
        "qa_truncation" => QA_ASSETS.iter().map(|a| runtime_data::asset_dir(data_dir, a)).collect(),
        "ffmpeg" => ffmpeg_deps::TOOLS.iter().map(|t| ffmpeg_deps::version_dir(data_dir, t)).collect(),
        _ => Vec::new(),
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RemoveResult {
    pub removed: String,
    pub restart_required: bool,
}

/// Delete a package. Files the running app holds open are deleted at the next start.
pub fn remove(data_dir: &Path, settings: &MangaSettings, id: &str) -> Result<RemoveResult, String> {
    let st = status(data_dir, settings, id)?;
    if st.locked || st.state == STATE_BUILT_IN {
        return Err(ERR_BUILT_IN_REMOVE.replace("{title}", &st.title));
    }
    if busy(data_dir).as_deref() == Some(id) {
        return Err(ERR_BUSY.into());
    }
    let paths = removal_paths(data_dir, settings, id);
    let restart_required = delete_paths(data_dir, id, &paths);
    if id == "gpu" {
        let _ = compute::save(data_dir, Device::Cpu);
    }
    Ok(RemoveResult { removed: id.into(), restart_required })
}

fn pending_path(data_dir: &Path) -> PathBuf {
    manga_deps::deps_dir(data_dir).join("packages_pending.json")
}

fn read_pending(data_dir: &Path) -> (Vec<String>, Vec<PathBuf>) {
    let v: serde_json::Value = std::fs::read(pending_path(data_dir))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let strings = |k: &str| -> Vec<String> {
        v.get(k)
            .and_then(|a| a.as_array())
            .map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect())
            .unwrap_or_default()
    };
    (strings("ids"), strings("paths").into_iter().map(PathBuf::from).collect())
}

fn write_pending(data_dir: &Path, ids: &[String], paths: &[PathBuf]) {
    let file = pending_path(data_dir);
    if ids.is_empty() && paths.is_empty() {
        let _ = std::fs::remove_file(&file);
        return;
    }
    if let Some(parent) = file.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let body = json!({ "ids": ids, "paths": paths.iter().map(|p| p.to_string_lossy()).collect::<Vec<_>>() });
    let tmp = file.with_extension("json.tmp");
    if std::fs::write(&tmp, serde_json::to_vec_pretty(&body).unwrap_or_default()).is_ok() {
        let _ = std::fs::rename(&tmp, &file);
    }
}

fn pending_ids(data_dir: &Path) -> Vec<String> {
    read_pending(data_dir).0
}

/// Delete one folder (its `installed.json` marker first, so it counts as gone at once) or file.
fn delete_one(path: &Path) -> bool {
    if path.is_dir() {
        let _ = std::fs::remove_file(path.join("installed.json"));
        std::fs::remove_dir_all(path).is_ok() || !path.exists()
    } else if path.exists() {
        std::fs::remove_file(path).is_ok()
    } else {
        true
    }
}

/// Delete `paths`; the ones that stay (open in this process) go to the pending list under `id`.
/// Returns whether a restart is needed.
fn delete_paths(data_dir: &Path, id: &str, paths: &[PathBuf]) -> bool {
    let left: Vec<PathBuf> = paths.iter().filter(|p| !delete_one(p)).cloned().collect();
    if left.is_empty() {
        return false;
    }
    let (mut ids, mut pending) = read_pending(data_dir);
    if !ids.iter().any(|x| x == id) {
        ids.push(id.to_string());
    }
    for p in left {
        if !pending.contains(&p) {
            pending.push(p);
        }
    }
    write_pending(data_dir, &ids, &pending);
    true
}

/// At engine start, before anything loads ONNX Runtime or libtorch: delete what a removal left.
pub fn finish_pending(data_dir: &Path) {
    let (ids, paths) = read_pending(data_dir);
    if ids.is_empty() && paths.is_empty() {
        return;
    }
    let left: Vec<PathBuf> = paths.into_iter().filter(|p| !delete_one(p)).collect();
    if left.is_empty() {
        write_pending(data_dir, &[], &[]);
    } else {
        tracing::warn!("Packages: {} removed file(s) could not be deleted yet", left.len());
        write_pending(data_dir, &ids, &left);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn the_catalog_matches_the_python_ids_titles_and_groups() {
        let ids: Vec<&str> = CATALOG.iter().map(|p| p.id).collect();
        assert_eq!(ids, vec!["app", "manga", "gpu", "pytorch", "huggingface", "qa_truncation", "argos", "ffmpeg"]);
        let t = |id: &str| get_package(id).unwrap().title;
        assert_eq!(t("app"), "Glossarion");
        assert_eq!(t("manga"), "Manga translation");
        assert_eq!(t("gpu"), "PyTorch (GPU)");
        assert_eq!(t("pytorch"), "PyTorch (CPU)");
        assert_eq!(t("qa_truncation"), "QA truncation check");
        assert_eq!(t("ffmpeg"), "Video subtitles (ffmpeg)");
        assert_eq!(get_package("manga").unwrap().group, "recommended");
        assert_eq!(get_package("app").unwrap().group, "mandatory");
        // PyTorch (CPU) and its GPU build are one Recommended entry; the rest is Optional
        assert_eq!((get_package("pytorch").unwrap().group, get_package("gpu").unwrap().group), ("recommended", "recommended"));
        assert_eq!((variant_of("gpu"), variant_of("pytorch")), (Some("pytorch"), None));
        assert!(CATALOG.iter().filter(|p| !["app", "manga", "gpu", "pytorch"].contains(&p.id)).all(|p| p.group == "optional"));
        assert_eq!(get_package("nope").unwrap_err(), "Unknown package: nope.");
        assert_eq!(GROUPS.iter().map(|g| g.1).collect::<Vec<_>>(), vec!["Mandatory", "Recommended", "Optional"]);
        assert_eq!(state_label(STATE_MISSING), "Not installed");
        assert_eq!(state_label(STATE_UNAVAILABLE), "Not available here");
    }

    #[test]
    fn sizes_read_like_the_python_apps() {
        assert_eq!(format_size(0), "0 B");
        assert_eq!(format_size(512 * 1024), "512 KB");
        assert_eq!(format_size(95 * 1024 * 1024 + 10), "95 MB");
        assert_eq!(format_size(72_368_545), "69 MB");
        assert_eq!(format_size(5 * 1024 * 1024 + 512 * 1024), "5.5 MB");
        assert_eq!(format_size(5_158_600_319), "4.8 GB");
    }

    #[test]
    fn a_new_data_folder_lists_every_package_with_its_state() {
        let tmp = tempfile::tempdir().unwrap();
        let s = settings_with(&[]);
        let all = statuses(tmp.path(), &s);
        assert_eq!(all.packages.len(), CATALOG.len());
        assert_eq!(all.busy, None);
        assert_eq!(all.restart_note, "Restart Glossarion to finish.");
        let by = |id: &str| all.packages.iter().find(|p| p.id == id).unwrap().clone();
        let app = by("app");
        assert_eq!((app.state.as_str(), app.label.as_str(), app.locked, app.installable, app.removable), ("built_in", "Built in", true, false, false));
        for id in ["huggingface", "argos"] {
            let p = by(id);
            assert_eq!(p.state, "unavailable");
            assert_eq!(p.label, "Not available here");
            assert!(p.reason.unwrap().contains("Glossarion Rust"));
            assert!(!p.installable && !p.removable);
        }
        let manga = by("manga");
        if manga_deps::current_ort_asset().is_some() {
            assert_eq!(manga.state, "missing");
            assert!(manga.installable && !manga.removable);
            // ONNX Runtime first, then the default models (full RT-DETR, anime LaMa)
            assert!(manga.items[0].name.starts_with("ONNX Runtime"));
            assert_eq!(manga.items.len(), 3);
            assert_eq!(manga.size, manga.items.iter().map(|i| i.size).sum::<u64>());
            assert_eq!(manga.size_text, format_size(manga.size));
        }
        let gpu = by("gpu");
        // an NVIDIA card changes nothing: the GPU build is a choice beside PyTorch (CPU), never the default
        assert_eq!((gpu.group.as_str(), gpu.variant_of.as_deref()), ("recommended", Some("pytorch")));
        assert_eq!(by("pytorch").variant_of, None);
        if gpu_assets().is_some() {
            assert_eq!(gpu.items.len(), 2);
            assert!(gpu.size > 1_000_000_000);
        } else {
            assert_eq!(gpu.state, "unavailable");
            assert_eq!(gpu.reason.as_deref(), Some("PyTorch (GPU) is not available on this system."));
        }
        let qa = by("qa_truncation");
        if manga_deps::current_ort_asset().is_some() {
            // the two MiniLM files and ONNX Runtime, which the check runs on
            assert_eq!(qa.items.len(), 3);
            assert!(qa.size > runtime_data::MINILM_ONNX.size);
        }
        let ffmpeg = by("ffmpeg");
        if ffmpeg_deps::current_asset().is_some() {
            assert_eq!(ffmpeg.items.iter().map(|i| i.name.as_str()).collect::<Vec<_>>(), ["ffmpeg 6.1.1", "ffprobe 6.1.1"]);
            assert_eq!((ffmpeg.state.as_str(), ffmpeg.installable, ffmpeg.size), ("missing", true, ffmpeg_deps::status(tmp.path()).size));
        } else {
            assert_eq!(ffmpeg.state, "unavailable");
        }
    }

    #[test]
    fn both_programs_make_the_ffmpeg_package_and_remove_takes_both() {
        let tmp = tempfile::tempdir().unwrap();
        let s = settings_with(&[]);
        for (n, a) in ffmpeg_deps::current_assets().into_iter().enumerate() {
            let dir = ffmpeg_deps::version_dir(tmp.path(), a.tool);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("installed.json"), b"{}").unwrap();
            std::fs::File::create(dir.join(ffmpeg_deps::binary_name(a.tool, a.os))).unwrap().set_len(a.binary_size).unwrap();
            let st = status(tmp.path(), &s, "ffmpeg").unwrap();
            assert_eq!((st.state.as_str(), st.removable), (if n == 0 { "missing" } else { "installed" }, true));
            assert_eq!(ffmpeg_deps::status(tmp.path()).installed, n == 1);
        }
        if ffmpeg_deps::current_asset().is_none() {
            return;
        }
        assert_eq!(remove(tmp.path(), &s, "ffmpeg").unwrap(), RemoveResult { removed: "ffmpeg".into(), restart_required: false });
        assert!(ffmpeg_deps::ffmpeg_path(tmp.path()).is_none());
        assert_eq!(status(tmp.path(), &s, "ffmpeg").unwrap().state, "missing");
    }

    #[test]
    fn manga_needs_onnx_runtime_even_with_cloud_settings() {
        let tmp = tempfile::tempdir().unwrap();
        let s = settings_with(&[
            ("manga_inpaint_method", serde_json::Value::from("api")),
            ("manga_settings.ocr.bubble_detection_enabled", serde_json::Value::from(false)),
            ("manga_ocr_provider", serde_json::Value::from("google")),
        ]);
        if manga_deps::current_ort_asset().is_none() {
            return;
        }
        let st = status(tmp.path(), &s, "manga").unwrap();
        assert_eq!(st.items.first().map(|i| i.name.starts_with("ONNX Runtime")), Some(true));
        assert_eq!(st.state, "missing");
    }

    #[test]
    fn installed_folders_show_installed_and_remove_deletes_them() {
        let tmp = tempfile::tempdir().unwrap();
        let s = settings_with(&[]);
        let Some(cpu) = cpu_torch() else { return };
        // a fake installed CPU libtorch with its runner shim
        let dir = torch_deps::asset_dir(tmp.path(), cpu);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("installed.json"), b"{}").unwrap();
        std::fs::write(dir.join(torch_deps::core_library(cpu.os)), b"core").unwrap();
        if let Some(shim) = crate::torch_runner::shim_for(cpu.os, cpu.arch) {
            std::fs::write(dir.join(shim.file), vec![0u8; shim.size as usize]).unwrap();
        }
        let st = status(tmp.path(), &s, "pytorch").unwrap();
        assert_eq!((st.state.as_str(), st.label.as_str()), ("installed", "Installed"));
        assert!(st.removable && !st.installable);
        assert_eq!(st.size, 0);
        assert_eq!(install(tmp.path(), &s, "pytorch"), Ok(()));
        let r = remove(tmp.path(), &s, "pytorch").unwrap();
        assert_eq!(r, RemoveResult { removed: "pytorch".into(), restart_required: false });
        assert!(!dir.exists());
        let st = status(tmp.path(), &s, "pytorch").unwrap();
        assert_eq!(st.state, "missing");
        assert!(st.installable);
        assert_eq!(remove(tmp.path(), &s, "app").unwrap_err(), "Glossarion is built into this app and cannot be removed.");
        assert!(remove(tmp.path(), &s, "nope").is_err());
    }

    #[test]
    fn pytorch_is_included_in_gpu_acceleration() {
        let tmp = tempfile::tempdir().unwrap();
        let s = settings_with(&[]);
        let Some((ort, torch)) = gpu_assets() else { return };
        let odir = manga_deps::asset_dir(tmp.path(), ort);
        std::fs::create_dir_all(&odir).unwrap();
        std::fs::write(odir.join("installed.json"), b"{}").unwrap();
        std::fs::write(odir.join(ort.library_file()), b"lib").unwrap();
        let tdir = torch_deps::asset_dir(tmp.path(), torch);
        std::fs::create_dir_all(&tdir).unwrap();
        std::fs::write(tdir.join("installed.json"), b"{}").unwrap();
        std::fs::write(tdir.join(torch_deps::core_library(torch.os)), b"core").unwrap();
        assert!(gpu_installed(tmp.path()));
        assert_eq!(status(tmp.path(), &s, "gpu").unwrap().state, "installed");
        let pt = status(tmp.path(), &s, "pytorch").unwrap();
        assert_eq!(pt.state, "installed");
        assert_eq!(pt.included_in.as_deref(), Some("gpu"));
        assert_eq!(pt.reason.as_deref(), Some("PyTorch (GPU) already includes PyTorch (CPU)."));
        assert!(!pt.installable && !pt.removable);
        assert_eq!(install(tmp.path(), &s, "pytorch").unwrap_err(), "PyTorch (GPU) already includes PyTorch (CPU).");
        // Remove takes both builds away and turns the CPU / GPU choice back to CPU
        compute::save(tmp.path(), Device::Gpu).unwrap();
        let r = remove(tmp.path(), &s, "gpu").unwrap();
        assert!(!r.restart_required);
        assert!(!odir.exists() && !tdir.exists());
        assert_eq!(compute::saved(tmp.path()), Device::Cpu);
        assert_eq!(status(tmp.path(), &s, "pytorch").unwrap().included_in, None);
    }

    #[test]
    fn unavailable_packages_refuse_to_install() {
        let tmp = tempfile::tempdir().unwrap();
        let s = settings_with(&[]);
        assert!(install(tmp.path(), &s, "argos").unwrap_err().contains("Argos"));
        assert!(install(tmp.path(), &s, "huggingface").is_err());
        assert_eq!(install(tmp.path(), &s, "app"), Ok(()));
        assert!(cancel(tmp.path(), "nope").is_err());
        assert_eq!(cancel(tmp.path(), "manga"), Ok(()));
    }

    #[test]
    fn what_cannot_be_deleted_now_waits_for_the_next_start() {
        let tmp = tempfile::tempdir().unwrap();
        let s = settings_with(&[]);
        let stuck = tmp.path().join("stuck");
        std::fs::write(&stuck, b"x").unwrap();
        // a path that is a file where a folder is expected deletes fine; simulate a held file by
        // recording it directly as delete_paths does
        write_pending(tmp.path(), &["pytorch".to_string()], &[stuck.clone()]);
        let st = status(tmp.path(), &s, "pytorch").unwrap();
        assert!(st.restart_required);
        assert_eq!(st.reason.as_deref(), Some(RESTART_NOTE));
        assert!(!st.installable);
        if cpu_torch().is_some() {
            assert_eq!(install(tmp.path(), &s, "pytorch").unwrap_err(), RESTART_NOTE);
        }
        finish_pending(tmp.path());
        assert!(!stuck.exists());
        assert!(!pending_path(tmp.path()).exists());
        assert!(!status(tmp.path(), &s, "pytorch").unwrap().restart_required);
    }

    #[cfg(windows)]
    #[test]
    fn a_file_held_open_is_deleted_at_the_next_start() {
        use std::os::windows::fs::OpenOptionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("deps").join("held");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("installed.json"), b"{}").unwrap();
        let lib = dir.join("lib.dll");
        std::fs::write(&lib, b"x").unwrap();
        // share_mode 0: nobody else may delete it while it is open (like a loaded DLL)
        let handle = std::fs::OpenOptions::new().read(true).share_mode(0).open(&lib).unwrap();
        assert!(delete_paths(tmp.path(), "manga", &[dir.clone()]));
        assert!(!dir.join("installed.json").exists(), "the marker goes first");
        assert_eq!(pending_ids(tmp.path()), vec!["manga".to_string()]);
        drop(handle);
        finish_pending(tmp.path());
        assert!(!dir.exists());
        assert!(pending_ids(tmp.path()).is_empty());
    }
}
