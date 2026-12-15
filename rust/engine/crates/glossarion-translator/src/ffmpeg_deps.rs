//! ffmpeg as an optional runtime download (the Optional downloads screen's "ffmpeg" row, off by
//! default). Never packaged: CI fails a bundle that carries an ffmpeg binary.
//!
//! Where Glossarion (PySide6) needs a video tool, and what Rust runs through this binary instead:
//!
//! - `interactive_images_media._read_frames` (OpenCV `cv2.VideoCapture`): the frames of an Interactive
//!   Images GIF-mode clip, every `step`-th frame scaled to the GIF width -> [`extract_frames`]
//!   (`interactive_gifs::video_to_gif` writes the GIF).
//! - `unified_api_client._probe_video_metadata` (`ffprobe -show_format -show_streams`): the duration and
//!   resolution of a `.mp4` / `.mov` / ... input sent to a NanoGPT video model -> [`probe`] (the
//!   container's own `Duration:` and the first video stream's size, which ffprobe reports too). Without
//!   ffmpeg both apps fall back to reading the MP4 boxes (`glossarion_providers::media_output`).
//!
//! The binary comes from the `ffmpeg-static` project's GitHub release `b6.1.1` (static ffmpeg 6.1.1
//! builds for every desktop platform, one gzip-compressed executable each). The archive is checked
//! against the size and SHA-256 GitHub publishes for it (pinned below), downloaded through the same
//! resumable, checked download as ONNX Runtime and libtorch (`manga_deps::download_verified`), then
//! only the executable is unpacked into `deps/ffmpeg/<version>/` (staging folder, the unpacked file's
//! own pinned size + SHA-256 checked, marker written last).

use crate::manga_deps::{download_client, download_verified, installer_for, spawn_install, InstallProgress, Installer};
use anyhow::{anyhow, bail, Result};
use regex::Regex;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

pub const FFMPEG_VERSION: &str = "6.1.1";
/// The `eugeneware/ffmpeg-static` release the archives come from.
pub const RELEASE_TAG: &str = "b6.1.1";
const RELEASE_BASE: &str = "https://github.com/eugeneware/ffmpeg-static/releases/download";
const MARKER_FILE: &str = "installed.json";
const KIND: &str = "ffmpeg";

/// Shown wherever a step needs ffmpeg before the user downloaded it.
pub const NOT_INSTALLED: &str =
    "ffmpeg is not installed. Download it in Settings > Optional downloads (the ffmpeg row).";

/// One pinned `ffmpeg-static` release asset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FfmpegAsset {
    pub os: &'static str,
    pub arch: &'static str,
    /// The release asset (a gzip-compressed executable).
    pub archive: &'static str,
    /// Size of the archive in bytes (GitHub's release data).
    pub size: u64,
    /// SHA-256 of the archive (GitHub's release digest).
    pub sha256: &'static str,
    /// Size of the unpacked executable.
    pub binary_size: u64,
    /// SHA-256 of the unpacked executable (GitHub's digest of the same release's uncompressed asset).
    pub binary_sha256: &'static str,
}

pub const FFMPEG_ASSETS: &[FfmpegAsset] = &[
    FfmpegAsset {
        os: "windows",
        arch: "x86_64",
        archive: "ffmpeg-win32-x64.gz",
        size: 29_581_307,
        sha256: "8883a3dffbd0a16cf4ef95206ea05283f78908dbfb118f73c83f4951dcc06d77",
        binary_size: 82_797_568,
        binary_sha256: "04e1307997530f9cf2fe35cba2ca7e8875ca91da02f89d6c7243df819c94ad00",
    },
    FfmpegAsset {
        os: "linux",
        arch: "x86_64",
        archive: "ffmpeg-linux-x64.gz",
        size: 29_354_986,
        sha256: "bfe8a8fc511530457b528c48d77b5737527b504a3797a9bc4866aeca69c2dffa",
        binary_size: 79_826_272,
        binary_sha256: "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99",
    },
    FfmpegAsset {
        os: "linux",
        arch: "aarch64",
        archive: "ffmpeg-linux-arm64.gz",
        size: 25_568_691,
        sha256: "754a678672298bc68156adff58aa7385a592c2b30b1d0ae8750c45c915c4bac0",
        binary_size: 51_134_160,
        binary_sha256: "6bb182d0d75d23028db82e9e4f723ca69b853d055698486e6984ddb2c06fb8ce",
    },
    FfmpegAsset {
        os: "macos",
        arch: "aarch64",
        archive: "ffmpeg-darwin-arm64.gz",
        size: 19_246_198,
        sha256: "8923876afa8db5585022d7860ec7e589af192f441c56793971276d450ed3bbfa",
        binary_size: 45_568_216,
        binary_sha256: "a90e3db6a3fd35f6074b013f948b1aa45b31c6375489d39e572bea3f18336584",
    },
    FfmpegAsset {
        os: "macos",
        arch: "x86_64",
        archive: "ffmpeg-darwin-x64.gz",
        size: 25_296_431,
        sha256: "929b375c1182d956c51f7ac25e0b2b0411fb01f6f407aa15c9758efeb4242106",
        binary_size: 78_862_176,
        binary_sha256: "ebdddc936f61e14049a2d4b549a412b8a40deeff6540e58a9f2a2da9e6b18894",
    },
];

impl FfmpegAsset {
    pub fn url(&self) -> String {
        format!("{RELEASE_BASE}/{RELEASE_TAG}/{}", self.archive)
    }
}

pub fn asset_for(os: &str, arch: &str) -> Option<&'static FfmpegAsset> {
    FFMPEG_ASSETS.iter().find(|a| a.os == os && a.arch == arch)
}

pub fn current_asset() -> Option<&'static FfmpegAsset> {
    asset_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// The executable's file name on an OS.
pub fn binary_name(os: &str) -> &'static str {
    if os == "windows" {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    }
}

pub fn ffmpeg_root(data_dir: &Path) -> PathBuf {
    crate::manga_deps::deps_dir(data_dir).join("ffmpeg")
}

/// `deps/ffmpeg/<version>/`.
pub fn version_dir(data_dir: &Path) -> PathBuf {
    ffmpeg_root(data_dir).join(FFMPEG_VERSION)
}

/// The installed executable, if the download finished (marker written and the file there).
pub fn installed_path_for(data_dir: &Path, asset: &FfmpegAsset) -> Option<PathBuf> {
    let dir = version_dir(data_dir);
    let bin = dir.join(binary_name(asset.os));
    let ok = dir.join(MARKER_FILE).is_file() && std::fs::metadata(&bin).map(|m| m.len() == asset.binary_size).unwrap_or(false);
    ok.then_some(bin)
}

/// The downloaded ffmpeg of this system, if installed.
pub fn ffmpeg_path(data_dir: &Path) -> Option<PathBuf> {
    if data_dir.as_os_str().is_empty() {
        return None;
    }
    current_asset().and_then(|a| installed_path_for(data_dir, a))
}

// ---------------------------------------------------------------------------------------------
// Status and install
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct FfmpegStatus {
    pub version: String,
    /// A build exists for this system.
    pub supported: bool,
    pub platform: String,
    pub installed: bool,
    /// The installed executable.
    pub path: Option<String>,
    pub archive: String,
    pub url: String,
    /// Download size.
    pub size: u64,
    /// Disk space once unpacked.
    pub unpacked_bytes: u64,
    /// What the download is for, or why it is not offered here.
    pub note: String,
    pub progress: InstallProgress,
}

pub fn status(data_dir: &Path) -> FfmpegStatus {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let asset = current_asset();
    let path = ffmpeg_path(data_dir);
    FfmpegStatus {
        version: FFMPEG_VERSION.into(),
        supported: asset.is_some(),
        platform: format!("{os} {arch}"),
        installed: path.is_some(),
        path: path.map(|p| p.to_string_lossy().into_owned()),
        archive: asset.map(|a| a.archive.to_string()).unwrap_or_default(),
        url: asset.map(|a| a.url()).unwrap_or_default(),
        size: asset.map(|a| a.size).unwrap_or(0),
        unpacked_bytes: asset.map(|a| a.binary_size).unwrap_or(0),
        note: match asset {
            Some(_) => format!(
                "ffmpeg {FFMPEG_VERSION} (static build, ffmpeg-static {RELEASE_TAG}). Turns Interactive Images GIF-mode clips into GIFs and reads the length and size of video inputs."
            ),
            None => format!("ffmpeg-static publishes no build for {os} {arch}; not offered here."),
        },
        progress: installer_for(data_dir, KIND).progress(),
    }
}

/// Download and unpack ffmpeg in the background (no-op while a run is going on). Returns `false`
/// when one was already going on.
pub fn start_install(data_dir: &Path) -> Result<bool> {
    let asset = current_asset()
        .ok_or_else(|| anyhow!("ffmpeg-static has no build for {} {}", std::env::consts::OS, std::env::consts::ARCH))?;
    let data = data_dir.to_path_buf();
    Ok(spawn_install(data_dir, KIND, move |inst, cancel| async move { install(data, asset, &inst, &cancel).await }))
}

pub fn cancel_install(data_dir: &Path) {
    crate::manga_deps::cancel_install_of(data_dir, KIND);
}

async fn install(data: PathBuf, asset: &'static FfmpegAsset, inst: &Installer, cancel: &CancellationToken) -> Result<()> {
    if installed_path_for(&data, asset).is_some() {
        return Ok(());
    }
    install_asset(&data, asset, &asset.url(), cancel, &mut |n| inst.update(|p| p.done_bytes = n), &|phase| {
        inst.update(|p| {
            p.item = format!("ffmpeg {FFMPEG_VERSION}");
            p.phase = phase.into();
            p.total_bytes = asset.size;
        })
    })
    .await?;
    Ok(())
}

/// Download `asset` from `url` (checked against its pinned size and SHA-256) and unpack it.
pub async fn install_asset(
    data: &Path,
    asset: &'static FfmpegAsset,
    url: &str,
    cancel: &CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
    on_phase: &(dyn Fn(&str) + Sync),
) -> Result<PathBuf> {
    on_phase("downloading");
    let client = download_client();
    let downloads = ffmpeg_root(data).join(".downloads");
    std::fs::create_dir_all(&downloads)?;
    let archive = downloads.join(asset.archive);
    download_verified(&client, url, &archive, Some(asset.size), Some(asset.sha256), cancel, on_bytes).await?;
    on_phase("unpacking");
    let (d, a) = (data.to_path_buf(), archive.clone());
    let bin = tokio::task::spawn_blocking(move || unpack(&d, asset, &a))
        .await
        .map_err(|e| anyhow!("unpacking ffmpeg stopped: {e}"))??;
    let _ = std::fs::remove_file(&archive);
    let _ = std::fs::remove_dir(&downloads);
    Ok(bin)
}

/// Unpack the checked `.gz` archive into a staging folder, check the executable's own size and
/// SHA-256, make it executable, write the marker, then rename the folder into place.
fn unpack(data_dir: &Path, asset: &FfmpegAsset, archive: &Path) -> Result<PathBuf> {
    let final_dir = version_dir(data_dir);
    let staging = ffmpeg_root(data_dir).join(format!("{FFMPEG_VERSION}.staging"));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    std::fs::create_dir_all(&staging)?;
    let result = (|| -> Result<()> {
        let bin = staging.join(binary_name(asset.os));
        let mut gz = flate2::read::GzDecoder::new(std::fs::File::open(archive)?);
        let mut out = std::fs::File::create(&bin)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut total = 0u64;
        loop {
            let n = gz.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            total += n as u64;
        }
        out.flush()?;
        drop(out);
        let digest: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if total != asset.binary_size || (!asset.binary_sha256.is_empty() && digest != asset.binary_sha256) {
            bail!(
                "the unpacked ffmpeg does not match the pinned build ({total} bytes, SHA-256 {digest}; expected {} bytes, {})",
                asset.binary_size,
                asset.binary_sha256
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755))?;
        }
        let marker = serde_json::json!({
            "version": FFMPEG_VERSION,
            "release": RELEASE_TAG,
            "archive": asset.archive,
            "sha256": asset.sha256,
            "binary_sha256": digest,
        });
        std::fs::write(staging.join(MARKER_FILE), serde_json::to_vec_pretty(&marker)?)?;
        Ok(())
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_dir_all(&staging);
        return Err(e);
    }
    if final_dir.exists() {
        std::fs::remove_dir_all(&final_dir)?;
    }
    std::fs::rename(&staging, &final_dir)?;
    Ok(final_dir.join(binary_name(asset.os)))
}

// ---------------------------------------------------------------------------------------------
// Running it
// ---------------------------------------------------------------------------------------------

/// Run ffmpeg with `args` (no console window on Windows), stopping it when `cancel` fires. Returns
/// whether it exited with success and what it wrote to stderr.
pub fn run(bin: &Path, args: &[String], cancel: Option<&CancellationToken>) -> Result<(bool, String)> {
    let mut cmd = Command::new(bin);
    cmd.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW, as PySide6 runs ffprobe
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().map_err(|e| anyhow!("ffmpeg could not start ({}): {e}", bin.display()))?;
    let mut stderr = child.stderr.take().ok_or_else(|| anyhow!("ffmpeg's stderr is not available"))?;
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        let mut raw = Vec::new();
        let _ = stderr.read_to_end(&mut raw);
        s.push_str(&String::from_utf8_lossy(&raw));
        s
    });
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if cancel.is_some_and(|c| c.is_cancelled()) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader.join();
            bail!("Cancelled");
        }
        std::thread::sleep(Duration::from_millis(30));
    };
    let text = reader.join().unwrap_or_default();
    Ok((status.success(), text))
}

/// What ffmpeg reports about a video file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VideoInfo {
    /// The container duration in seconds (`Duration: 00:00:05.20`).
    pub duration: Option<f64>,
    /// The first video stream's size.
    pub width: u32,
    pub height: u32,
    /// The first video stream's frame rate (`fps`, else `tbr`).
    pub fps: Option<f64>,
}

fn rx(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("valid built-in regex"))
}

/// Read `ffmpeg -i <file>`'s stream report.
pub fn parse_probe(stderr: &str) -> VideoInfo {
    static DURATION: OnceLock<Regex> = OnceLock::new();
    static SIZE: OnceLock<Regex> = OnceLock::new();
    static FPS: OnceLock<Regex> = OnceLock::new();
    static TBR: OnceLock<Regex> = OnceLock::new();
    let mut info = VideoInfo::default();
    if let Some(c) = rx(&DURATION, r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)").captures(stderr) {
        let h: f64 = c[1].parse().unwrap_or(0.0);
        let m: f64 = c[2].parse().unwrap_or(0.0);
        let s: f64 = c[3].parse().unwrap_or(0.0);
        info.duration = Some(h * 3600.0 + m * 60.0 + s);
    }
    if let Some(line) = stderr.lines().find(|l| l.contains("Stream #") && l.contains("Video:")) {
        let video = &line[line.find("Video:").unwrap_or(0)..];
        if let Some(c) = rx(&SIZE, r"\b(\d{2,5})x(\d{2,5})\b").captures(video) {
            info.width = c[1].parse().unwrap_or(0);
            info.height = c[2].parse().unwrap_or(0);
        }
        info.fps = rx(&FPS, r"(\d+(?:\.\d+)?)\s*fps\b")
            .captures(video)
            .or_else(|| rx(&TBR, r"(\d+(?:\.\d+)?)\s*tbr\b").captures(video))
            .and_then(|c| c[1].parse::<f64>().ok())
            .filter(|f| *f > 0.0);
    }
    info
}

/// The duration, size and frame rate of `video` (`ffmpeg -i`, which exits with an error because no
/// output is given; the report is read anyway).
pub fn probe(bin: &Path, video: &Path, cancel: Option<&CancellationToken>) -> Result<VideoInfo> {
    let args = vec!["-hide_banner".to_string(), "-nostdin".into(), "-i".into(), video.to_string_lossy().into_owned()];
    let (_, stderr) = run(bin, &args, cancel)?;
    let info = parse_probe(&stderr);
    if info.width == 0 && info.duration.is_none() {
        let last = stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
        bail!("ffmpeg could not read {}: {last}", video.display());
    }
    Ok(info)
}

/// `_read_frames`' picking: every frame whose index `n` is the first at or after a multiple of
/// `step` (a small tolerance keeps float steps like 2.5 from skipping a frame).
pub fn select_filter(step: f64) -> String {
    let step = if step.is_finite() && step >= 1.0 { step } else { 1.0 };
    format!("select=lt(mod(n+0.000001\\,{step})\\,1)")
}

/// `_read_frames`' resize: wider than `max_width` -> `max_width` wide, height
/// `max(2, round(h * max_width / w))`; otherwise the frame's own size.
pub fn scale_filter(max_width: u32) -> String {
    let w = max_width.max(1);
    format!("scale=w=min(iw\\,{w}):h=if(gt(iw\\,{w})\\,max(2\\,round(ih*{w}/iw))\\,ih):flags=lanczos")
}

/// The frames `_read_frames` reads: every `step`-th frame (step = max(1, source fps / `fps`)), each
/// at most `max_width` wide, at most `max_frames` (0 = all). Returns the frames (RGBA) and the frame
/// rate they play at (source fps / step), as Python does. The frames go through PNG files in a
/// temporary folder next to `work_dir`.
pub fn extract_frames(
    bin: &Path,
    video: &Path,
    fps: f64,
    max_width: u32,
    max_frames: usize,
    work_dir: &Path,
    cancel: Option<&CancellationToken>,
) -> Result<(Vec<image::RgbaImage>, f64)> {
    let info = probe(bin, video, cancel)?;
    let source_fps = info.fps.filter(|f| *f > 0.0).unwrap_or(24.0);
    let step = (source_fps / fps.max(0.001)).max(1.0);
    let tmp = work_dir.join(format!(".frames_{:08x}", rand::random::<u32>()));
    std::fs::create_dir_all(&tmp)?;
    let result = (|| -> Result<Vec<image::RgbaImage>> {
        let mut args: Vec<String> = vec![
            "-hide_banner".into(),
            "-nostdin".into(),
            "-loglevel".into(),
            "error".into(),
            "-i".into(),
            video.to_string_lossy().into_owned(),
            "-vf".into(),
            format!("{},{}", select_filter(step), scale_filter(max_width)),
            "-fps_mode".into(),
            "passthrough".into(),
            "-an".into(),
        ];
        if max_frames > 0 {
            args.push("-frames:v".into());
            args.push(max_frames.to_string());
        }
        args.push("-f".into());
        args.push("image2".into());
        args.push(tmp.join("f_%06d.png").to_string_lossy().into_owned());
        let (ok, stderr) = run(bin, &args, cancel)?;
        let mut names: Vec<PathBuf> = std::fs::read_dir(&tmp)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "png"))
            .collect();
        names.sort();
        if !ok && names.is_empty() {
            bail!("ffmpeg could not read the video: {}", stderr.trim());
        }
        let mut frames = Vec::with_capacity(names.len());
        for p in names {
            frames.push(image::open(&p).map_err(|e| anyhow!("frame {} unreadable: {e}", p.display()))?.to_rgba8());
        }
        Ok(frames)
    })();
    let _ = std::fs::remove_dir_all(&tmp);
    let frames = result?;
    if frames.is_empty() {
        bail!("no frames could be read from the video");
    }
    Ok((frames, source_fps / step))
}

/// PySide6 `str(round(x))`: Python rounds halves to the even number.
pub fn py_round(x: f64) -> i64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        let down = x.trunc();
        let up = down + x.signum();
        return if (down as i64) % 2 == 0 { down as i64 } else { up as i64 };
    }
    r as i64
}

/// `_probe_video_metadata`'s answer from ffmpeg: `videoDuration` (whole seconds) and
/// `videoResolution` (`WxH`), each only when known.
pub fn video_metadata(info: &VideoInfo) -> serde_json::Map<String, serde_json::Value> {
    let mut meta = serde_json::Map::new();
    if let Some(d) = info.duration {
        meta.insert("videoDuration".into(), serde_json::Value::String(py_round(d).to_string()));
    }
    if info.width > 0 && info.height > 0 {
        meta.insert("videoResolution".into(), serde_json::Value::String(format!("{}x{}", info.width, info.height)));
    }
    meta
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn the_catalog_pins_every_desktop_platform() {
        for (os, arch) in [("windows", "x86_64"), ("linux", "x86_64"), ("linux", "aarch64"), ("macos", "aarch64"), ("macos", "x86_64")] {
            let a = asset_for(os, arch).unwrap_or_else(|| panic!("{os} {arch}"));
            assert_eq!(a.sha256.len(), 64);
            assert_eq!(a.binary_sha256.len(), 64);
            assert!(a.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
            assert!(a.size > 10_000_000 && a.binary_size > a.size);
            assert!(a.archive.starts_with("ffmpeg-") && a.archive.ends_with(".gz"));
            assert!(a.url().starts_with("https://github.com/eugeneware/ffmpeg-static/releases/download/b6.1.1/"));
        }
        assert!(asset_for("windows", "aarch64").is_none());
        let hashes: std::collections::HashSet<_> = FFMPEG_ASSETS.iter().map(|a| a.sha256).collect();
        assert_eq!(hashes.len(), FFMPEG_ASSETS.len());
        assert_eq!(binary_name("windows"), "ffmpeg.exe");
        assert_eq!(binary_name("linux"), "ffmpeg");
    }

    #[test]
    fn nothing_is_installed_in_a_new_data_folder() {
        let tmp = tempfile::tempdir().unwrap();
        let st = status(tmp.path());
        assert!(!st.installed);
        assert_eq!(st.supported, current_asset().is_some());
        assert!(st.path.is_none());
        assert!(!st.note.is_empty());
        assert!(ffmpeg_path(tmp.path()).is_none());
        assert!(ffmpeg_path(Path::new("")).is_none());
    }

    #[test]
    fn unpack_checks_the_executable_and_writes_the_marker_last() {
        let tmp = tempfile::tempdir().unwrap();
        let body = b"#!/bin/sh\necho ffmpeg\n".to_vec();
        let digest: String = Sha256::digest(&body).iter().map(|b| format!("{b:02x}")).collect();
        let digest: &'static str = Box::leak(digest.into_boxed_str());
        let asset = FfmpegAsset {
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            archive: "ffmpeg-test.gz",
            size: 0,
            sha256: "",
            binary_size: body.len() as u64,
            binary_sha256: digest,
        };
        let gz_path = tmp.path().join("ffmpeg-test.gz");
        let mut enc = flate2::write::GzEncoder::new(std::fs::File::create(&gz_path).unwrap(), flate2::Compression::fast());
        enc.write_all(&body).unwrap();
        enc.finish().unwrap();
        let bin = unpack(tmp.path(), &asset, &gz_path).unwrap();
        assert_eq!(std::fs::read(&bin).unwrap(), body);
        assert!(version_dir(tmp.path()).join(MARKER_FILE).is_file());
        assert_eq!(installed_path_for(tmp.path(), &asset), Some(bin));

        // a different executable is refused and leaves nothing behind
        let tmp2 = tempfile::tempdir().unwrap();
        let bad = FfmpegAsset { binary_sha256: "0000000000000000000000000000000000000000000000000000000000000000", ..asset };
        assert!(unpack(tmp2.path(), &bad, &gz_path).is_err());
        assert!(!version_dir(tmp2.path()).exists());
        assert!(!ffmpeg_root(tmp2.path()).join(format!("{FFMPEG_VERSION}.staging")).exists());
    }

    #[test]
    fn the_stream_report_gives_duration_size_and_rate() {
        let report = "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'clip.mp4':\n  Metadata:\n    major_brand     : isom\n  Duration: 00:01:05.52, start: 0.000000, bitrate: 1205 kb/s\n  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 1280x720 [SAR 1:1 DAR 16:9], 1070 kb/s, 23.98 fps, 23.98 tbr, 24k tbn (default)\n  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 44100 Hz, stereo, fltp, 128 kb/s (default)\nAt least one output file must be specified\n";
        let info = parse_probe(report);
        assert!((info.duration.unwrap() - 65.52).abs() < 1e-9);
        assert_eq!((info.width, info.height), (1280, 720));
        assert!((info.fps.unwrap() - 23.98).abs() < 1e-9);
        let meta = video_metadata(&info);
        assert_eq!(meta["videoDuration"], "66");
        assert_eq!(meta["videoResolution"], "1280x720");
        // a stream with only tbr
        let info = parse_probe("  Stream #0:0: Video: vp9, yuv420p, 640x360, 30 tbr, 1k tbn\n");
        assert_eq!(info.fps, Some(30.0));
        assert_eq!(info.duration, None);
        assert!(parse_probe("nothing here").width == 0);
    }

    #[test]
    fn python_rounding_and_the_filters() {
        assert_eq!(py_round(2.5), 2);
        assert_eq!(py_round(3.5), 4);
        assert_eq!(py_round(5.2), 5);
        assert_eq!(py_round(5.7), 6);
        assert_eq!(select_filter(2.4), "select=lt(mod(n+0.000001\\,2.4)\\,1)");
        assert_eq!(select_filter(0.5), "select=lt(mod(n+0.000001\\,1)\\,1)");
        assert!(scale_filter(480).contains("min(iw\\,480)"));
    }

    /// The whole path on a real ffmpeg: the pinned download for this system, a clip made by that ffmpeg,
    /// the probe and the frames. Runs in CI (`GLOSSARION_FFMPEG_E2E=1`); downloads ~30 MB.
    #[tokio::test]
    async fn real_ffmpeg_downloads_probes_and_reads_frames() {
        if std::env::var("GLOSSARION_FFMPEG_E2E").ok().as_deref() != Some("1") {
            return;
        }
        let asset = current_asset().expect("an ffmpeg build for the CI runner");
        let tmp = tempfile::tempdir().unwrap();
        let cancel = CancellationToken::new();
        let bin = install_asset(tmp.path(), asset, &asset.url(), &cancel, &mut |_| {}, &|_| {}).await.unwrap();
        assert_eq!(ffmpeg_path(tmp.path()), Some(bin.clone()));
        assert!(status(tmp.path()).installed);

        let clip = tmp.path().join("clip.mp4");
        let args: Vec<String> = [
            "-hide_banner", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=640x360:rate=25",
            "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-y",
        ]
        .iter()
        .map(|s| s.to_string())
        .chain([clip.to_string_lossy().into_owned()])
        .collect();
        let (ok, err) = run(&bin, &args, Some(&cancel)).unwrap();
        assert!(ok, "{err}");
        let info = probe(&bin, &clip, None).unwrap();
        assert_eq!((info.width, info.height), (640, 360));
        assert!((info.duration.unwrap() - 2.0).abs() < 0.2, "{info:?}");
        assert_eq!(info.fps, Some(25.0));
        // 25 fps -> 10 fps: step 2.5, frames 0, 3, 5, 8, 10 ... of 50
        let (frames, real_fps) = extract_frames(&bin, &clip, 10.0, 320, 0, tmp.path(), None).unwrap();
        assert!((real_fps - 10.0).abs() < 1e-9);
        assert_eq!(frames.len(), 20, "every 2.5th of 50 frames");
        assert_eq!(frames[0].dimensions(), (320, 180));
        let (few, _) = extract_frames(&bin, &clip, 10.0, 1000, 4, tmp.path(), None).unwrap();
        assert_eq!(few.len(), 4);
        assert_eq!(few[0].dimensions(), (640, 360), "a narrower clip keeps its size");
        assert!(std::fs::read_dir(tmp.path()).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().starts_with(".frames_")));
    }
}
