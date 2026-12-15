//! PDFium as an optional runtime download: the PDF page renderer (the welcome screen's "PDF page
//! renderer" row). PySide6 draws PDF pages with PyMuPDF for scanned PDFs (`prepare_pdf_images_for_vision_ocr`)
//! and the "Page Images" render mode; Glossarion Rust draws them with PDFium
//! (`glossarion_core::pdf_render`). Never packaged, never linked:
//!
//! - The pinned archive of bblanchon/pdfium-binaries (size + SHA-256 below, the release's published
//!   digests) is downloaded into `deps/pdfium/.downloads/` with the same resumable, checked download as
//!   ONNX Runtime, and only the shared library (plus the licence) is unpacked into
//!   `deps/pdfium/chromium-<build>/` (staging folder, marker written last).
//! - PDF imports pass the library's path to the PDF worker process, which opens it with `libloading`.
//!   Without it, scanned pages whose images the import cannot decode itself (JPEG 2000, JBIG2, CCITT
//!   fax) are listed in the import's note, and "Page Images" mode imports the text.

use crate::manga_deps::{download_client, download_verified, extract_members, installer_for, spawn_install, InstallProgress, Installer};
use anyhow::{anyhow, Result};
use serde::Serialize;
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

/// The pdfium-binaries release (`chromium/<build>`).
pub const PDFIUM_BUILD: &str = "8206";

const MARKER_FILE: &str = "installed.json";
const KIND: &str = "pdfium";

/// One archive of the pdfium-binaries release.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfiumAsset {
    pub os: &'static str,
    pub arch: &'static str,
    pub archive: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub const PDFIUM_ASSETS: &[PdfiumAsset] = &[
    PdfiumAsset {
        os: "windows",
        arch: "x86_64",
        archive: "pdfium-win-x64.tgz",
        size: 4_136_978,
        sha256: "6b24b1d1247e2471ef90042546ec8500bffc3d6948b03c367bc148e87dd45489",
    },
    PdfiumAsset {
        os: "windows",
        arch: "aarch64",
        archive: "pdfium-win-arm64.tgz",
        size: 3_810_357,
        sha256: "3cc5480ae11832940b54d974b7f1030fb42503361ae8d9ffd235673d3c6cf93d",
    },
    PdfiumAsset {
        os: "linux",
        arch: "x86_64",
        archive: "pdfium-linux-x64.tgz",
        size: 4_047_501,
        sha256: "d9a0530e58ba813240eb699ad47c1c699e4dd6f967941b4a76ca1e9e61f38d89",
    },
    PdfiumAsset {
        os: "linux",
        arch: "aarch64",
        archive: "pdfium-linux-arm64.tgz",
        size: 3_902_007,
        sha256: "f45c3e58b3d1a478533ac19fd8a508e19c6bb847a98de6b320c0e51b14628971",
    },
    PdfiumAsset {
        os: "macos",
        arch: "aarch64",
        archive: "pdfium-mac-arm64.tgz",
        size: 3_795_861,
        sha256: "ff8b91a67548f723170700a4b6ca68d4facf40c12996b503f33b7a8b440fbc45",
    },
    PdfiumAsset {
        os: "macos",
        arch: "x86_64",
        archive: "pdfium-mac-x64.tgz",
        size: 4_035_519,
        sha256: "db2e919b147fb3135ee7a8c4ee6266facf0639c29c15f4b057b13d57a0101122",
    },
];

impl PdfiumAsset {
    pub fn url(&self) -> String {
        format!(
            "https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/{PDFIUM_BUILD}/{}",
            self.archive
        )
    }
}

pub fn asset_for(os: &str, arch: &str) -> Option<&'static PdfiumAsset> {
    PDFIUM_ASSETS.iter().find(|a| a.os == os && a.arch == arch)
}

fn current_asset() -> Option<&'static PdfiumAsset> {
    asset_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// The library file inside the archive (`bin/pdfium.dll`, `lib/libpdfium.so`, `lib/libpdfium.dylib`).
pub fn library_file(os: &str) -> &'static str {
    match os {
        "windows" => "pdfium.dll",
        "macos" => "libpdfium.dylib",
        _ => "libpdfium.so",
    }
}

/// The members unpacked: the shared library and the licence.
pub fn wanted_member(os: &str, name: &str) -> bool {
    let n = name.trim_start_matches("./");
    let lib = library_file(os);
    n == format!("bin/{lib}") || n == format!("lib/{lib}") || n == "LICENSE"
}

pub fn pdfium_root(data_dir: &Path) -> PathBuf {
    crate::manga_deps::deps_dir(data_dir).join("pdfium")
}

/// `deps/pdfium/chromium-<build>/`.
pub fn asset_dir(data_dir: &Path) -> PathBuf {
    pdfium_root(data_dir).join(format!("chromium-{PDFIUM_BUILD}"))
}

/// The installed library, if any (marker written and the library there).
pub fn library_path(data_dir: &Path) -> Option<PathBuf> {
    let dir = asset_dir(data_dir);
    let lib = dir.join(library_file(std::env::consts::OS));
    let ok = dir.join(MARKER_FILE).is_file() && std::fs::metadata(&lib).map(|m| m.len() > 0).unwrap_or(false);
    ok.then_some(lib)
}

#[derive(Debug, Clone, Serialize)]
pub struct PdfiumStatus {
    pub build: String,
    /// pdfium-binaries has a build for this system.
    pub supported: bool,
    pub platform: String,
    pub archive: String,
    pub url: String,
    /// Download size.
    pub size: u64,
    pub installed: bool,
    /// What the download is for, or why it is not offered here.
    pub note: String,
    pub progress: InstallProgress,
}

pub fn status(data_dir: &Path) -> PdfiumStatus {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let asset = current_asset();
    PdfiumStatus {
        build: format!("chromium/{PDFIUM_BUILD}"),
        supported: asset.is_some(),
        platform: format!("{os} {arch}"),
        archive: asset.map(|a| a.archive.to_string()).unwrap_or_default(),
        url: asset.map(|a| a.url()).unwrap_or_default(),
        size: asset.map(|a| a.size).unwrap_or(0),
        installed: library_path(data_dir).is_some(),
        note: match asset {
            Some(_) => "Draws PDF pages as images: scanned PDFs (pages Glossarion cannot read itself) and the \
                        \"Page Images\" PDF render mode. Loaded at runtime from the data folder."
                .to_string(),
            None => format!("pdfium-binaries publishes no build for {os} {arch}; not offered here."),
        },
        progress: installer_for(data_dir, KIND).progress(),
    }
}

/// Download and unpack the library in the background (no-op while one is going on), then check it
/// loads. Returns `false` when a run was already going on.
pub fn start_install(data_dir: &Path) -> Result<bool> {
    let asset = current_asset().ok_or_else(|| {
        anyhow!("pdfium-binaries has no build for {} {}", std::env::consts::OS, std::env::consts::ARCH)
    })?;
    let data = data_dir.to_path_buf();
    Ok(spawn_install(data_dir, KIND, move |inst, cancel| async move { install(data, asset, &inst, &cancel).await }))
}

async fn install(data: PathBuf, asset: &'static PdfiumAsset, inst: &Installer, cancel: &CancellationToken) -> Result<()> {
    if library_path(&data).is_none() {
        inst.update(|p| {
            p.item = format!("PDF page renderer (PDFium chromium/{PDFIUM_BUILD})");
            p.phase = "downloading".into();
            p.total_bytes = asset.size;
        });
        let client = download_client();
        let downloads = pdfium_root(&data).join(".downloads");
        std::fs::create_dir_all(&downloads)?;
        let archive = downloads.join(asset.archive);
        let mut on_bytes = |n: u64| inst.update(|p| p.done_bytes = n);
        download_verified(&client, &asset.url(), &archive, Some(asset.size), Some(asset.sha256), cancel, &mut on_bytes).await?;
        inst.update(|p| p.phase = "unpacking".into());
        let (d, a) = (data.clone(), archive.clone());
        tokio::task::spawn_blocking(move || unpack(&d, asset, &a))
            .await
            .map_err(|e| anyhow!("unpacking PDFium stopped: {e}"))??;
        let _ = std::fs::remove_file(&archive);
        let _ = std::fs::remove_dir(&downloads);
    }
    inst.update(|p| p.phase = "checking".into());
    let lib = library_path(&data).ok_or_else(|| anyhow!("PDFium was unpacked but its library is missing"))?;
    tokio::task::spawn_blocking(move || glossarion_core::pdf_render::check_library(&lib))
        .await
        .map_err(|e| anyhow!("{e}"))?
        .map_err(|e| anyhow!("PDFium was installed but did not load: {e}"))
}

pub fn cancel_install(data_dir: &Path) {
    crate::manga_deps::cancel_install_of(data_dir, KIND);
}

/// Take the library out of the checked archive into a staging folder, write the marker, then rename
/// the folder into place.
fn unpack(data_dir: &Path, asset: &PdfiumAsset, archive: &Path) -> Result<PathBuf> {
    let final_dir = asset_dir(data_dir);
    let staging = pdfium_root(data_dir).join(format!("chromium-{PDFIUM_BUILD}.staging"));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    std::fs::create_dir_all(&staging)?;
    let os = asset.os;
    let found = match extract_members(archive, asset.archive, &staging, &|n: &str| wanted_member(os, n)) {
        Ok(f) => f,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    let lib = library_file(os);
    if !found.iter().any(|f| f.trim_start_matches("./").ends_with(&format!("/{lib}"))) {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(anyhow!("{lib} is not in {}", asset.archive));
    }
    let marker = serde_json::json!({
        "build": PDFIUM_BUILD,
        "archive": asset.archive,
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
    fn the_catalog_pins_every_desktop_platform() {
        for (os, arch) in [
            ("windows", "x86_64"),
            ("windows", "aarch64"),
            ("linux", "x86_64"),
            ("linux", "aarch64"),
            ("macos", "aarch64"),
            ("macos", "x86_64"),
        ] {
            let a = asset_for(os, arch).unwrap_or_else(|| panic!("no PDFium for {os} {arch}"));
            assert_eq!(a.sha256.len(), 64);
            assert!(a.sha256.chars().all(|c| c.is_ascii_hexdigit()));
            assert!(a.size > 1_000_000 && a.size < 20_000_000);
            assert!(a.url().starts_with("https://github.com/bblanchon/pdfium-binaries/releases/download/chromium/8206/"));
        }
        assert!(wanted_member("windows", "bin/pdfium.dll"));
        assert!(wanted_member("linux", "./lib/libpdfium.so"));
        assert!(wanted_member("macos", "lib/libpdfium.dylib"));
        assert!(wanted_member("linux", "LICENSE"));
        assert!(!wanted_member("windows", "lib/pdfium.dll.lib"));
        assert!(!wanted_member("linux", "include/fpdfview.h"));
    }

    #[test]
    fn unpack_takes_the_library_out_and_the_marker_comes_last() {
        let tmp = tempfile::tempdir().unwrap();
        let asset = asset_for("linux", "x86_64").unwrap();
        let archive = tmp.path().join(asset.archive);
        {
            let gz = flate2::write::GzEncoder::new(std::fs::File::create(&archive).unwrap(), flate2::Compression::fast());
            let mut tar = tar::Builder::new(gz);
            for (name, data) in [("lib/libpdfium.so", &b"ELF..."[..]), ("include/fpdfview.h", &b"//"[..]), ("LICENSE", &b"BSD"[..])] {
                let mut h = tar::Header::new_gnu();
                h.set_size(data.len() as u64);
                h.set_mode(0o644);
                h.set_cksum();
                tar.append_data(&mut h, name, data).unwrap();
            }
            tar.into_inner().unwrap().finish().unwrap().flush().unwrap();
        }
        let data = tmp.path().join("data");
        assert!(library_path(&data).is_none());
        let dir = unpack(&data, asset, &archive).unwrap();
        assert!(dir.join("libpdfium.so").is_file());
        assert!(dir.join("LICENSE").is_file());
        assert!(!dir.join("fpdfview.h").exists());
        assert!(dir.join(MARKER_FILE).is_file());
        if std::env::consts::OS == "linux" {
            assert_eq!(library_path(&data), Some(dir.join("libpdfium.so")));
        }
    }

    #[test]
    fn a_new_data_folder_has_nothing_installed() {
        let tmp = tempfile::tempdir().unwrap();
        let s = status(tmp.path());
        assert!(!s.installed);
        assert!(!s.progress.running);
        assert_eq!(s.build, "chromium/8206");
    }
}
