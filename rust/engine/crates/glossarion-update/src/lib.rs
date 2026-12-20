//! Glossarion Rust (experimental) updates itself from Glossarion's GitHub releases.
//!
//! `build-rust.yml` attaches one file per platform to each `v<version>` release:
//!
//! ```text
//! R_Glossarion_Rust_v<ver>[_hotfixN]_Windows_x64.zip   one top folder holding the app's exe
//! R_Glossarion_Rust_v<ver>[_hotfixN]_MAC.dmg           the .app (universal)
//! R_Glossarion_Rust_v<ver>[_hotfixN]_Linux.zip         the AppImage
//! ```
//!
//! A rebuild of a release (`rebuild` N) adds `_hotfixN` files to that same release, like the
//! Flet Mini and mobile hotfixes (`src/mobile/.../services/updates.py`): the newest hotfix of a
//! release is the file to install, and a build knows its own hotfix number, so it offers a newer
//! hotfix of its own version. This crate holds the pure parts (no network): version and file-name
//! parsing, picking the update, the SHA-256 check and the zip extraction.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Every release of the repo, newest first (published ones only, unless the caller is signed in).
pub const RELEASES_API: &str = "https://api.github.com/repos/Shirochi-stack/Glossarion/releases";
/// Only files under this URL are downloaded.
pub const DOWNLOAD_PREFIX: &str = "https://github.com/Shirochi-stack/Glossarion/releases/download/";
/// The release files of this app start with this (the version follows).
pub const ASSET_PREFIX: &str = "R_Glossarion_Rust_v";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    Windows,
    Macos,
    Linux,
}

impl Platform {
    pub const ALL: [Platform; 3] = [Platform::Windows, Platform::Macos, Platform::Linux];

    /// The platform this build runs on (`None` elsewhere: no update files exist for it).
    pub fn current() -> Option<Self> {
        if cfg!(target_os = "windows") {
            Some(Platform::Windows)
        } else if cfg!(target_os = "macos") {
            Some(Platform::Macos)
        } else if cfg!(target_os = "linux") {
            Some(Platform::Linux)
        } else {
            None
        }
    }

    /// The end of this platform's release file name.
    pub fn suffix(self) -> &'static str {
        match self {
            Platform::Windows => "Windows_x64.zip",
            Platform::Macos => "MAC.dmg",
            Platform::Linux => "Linux.zip",
        }
    }
}

/// `9.15.30` / `v9.15.30` -> `[9, 15, 30]`; `None` for anything that is not dot-separated numbers.
pub fn parse_version(text: &str) -> Option<Vec<u64>> {
    let t = text.trim();
    let t = t.strip_prefix('v').or_else(|| t.strip_prefix('V')).unwrap_or(t);
    if t.is_empty() {
        return None;
    }
    t.split('.')
        .map(|part| {
            if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
                None
            } else {
                part.parse::<u64>().ok()
            }
        })
        .collect()
}

/// Compare two parsed versions, missing parts counting as 0 (`9.15` == `9.15.0`).
pub fn compare_versions(a: &[u64], b: &[u64]) -> Ordering {
    let len = a.len().max(b.len());
    for i in 0..len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        match x.cmp(&y) {
            Ordering::Equal => continue,
            other => return other,
        }
    }
    Ordering::Equal
}

/// The release file name `build-rust.yml` writes for `version`, `hotfix` (0: the release's own
/// file) and `platform`.
pub fn asset_name(version: &str, hotfix: u32, platform: Platform) -> String {
    let hf = if hotfix > 0 {
        format!("_hotfix{hotfix}")
    } else {
        String::new()
    };
    format!("{ASSET_PREFIX}{version}{hf}_{}", platform.suffix())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedAsset {
    pub version: String,
    pub hotfix: u32,
    pub platform: Platform,
}

/// Read a release file name back: `None` for any file that is not one of this app's
/// (PySide, Flet Mini, mobile, checksums...).
pub fn parse_asset_name(name: &str) -> Option<ParsedAsset> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let lower = base.to_ascii_lowercase();
    let rest = lower.strip_prefix(&ASSET_PREFIX.to_ascii_lowercase())?;
    for platform in Platform::ALL {
        let tail = format!("_{}", platform.suffix().to_ascii_lowercase());
        let Some(stem) = rest.strip_suffix(&tail) else {
            continue;
        };
        let (version, hotfix) = match stem.split_once("_hotfix") {
            Some((v, n)) => {
                if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
                    return None;
                }
                (v, n.parse::<u32>().ok()?)
            }
            None => (stem, 0),
        };
        parse_version(version)?;
        return Some(ParsedAsset {
            version: version.to_string(),
            hotfix,
            platform,
        });
    }
    None
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GhAsset {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
    /// `sha256:<hex>` (GitHub publishes it for each asset)
    #[serde(default)]
    pub digest: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct GhRelease {
    #[serde(default)]
    pub tag_name: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub body: Option<String>,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub prerelease: bool,
    #[serde(default)]
    pub html_url: String,
    #[serde(default)]
    pub published_at: Option<String>,
    #[serde(default)]
    pub assets: Vec<GhAsset>,
}

/// The update this build should offer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpdateInfo {
    pub version: String,
    pub hotfix: u32,
    pub tag: String,
    pub title: String,
    pub notes: String,
    pub html_url: String,
    pub published_at: String,
    pub asset_name: String,
    pub download_url: String,
    pub size: u64,
    /// lower-case hex, when GitHub published a digest
    pub sha256: Option<String>,
}

fn digest_hex(digest: Option<&str>) -> Option<String> {
    let hex = digest?.trim().strip_prefix("sha256:")?;
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then(|| hex.to_ascii_lowercase())
}

/// Pick the update for `platform` from `releases` (the GitHub API list): the newest published,
/// non-draft release whose tag version is above `current_version`, or the same version with a
/// higher `_hotfixN` than `current_hotfix`. Of a release's files for this platform the highest
/// hotfix wins. Files whose version differs from their release's tag, or that are not served
/// from this repo's release downloads, are ignored. `None`: up to date (or nothing for this
/// platform).
pub fn select_update(
    releases: &[GhRelease],
    current_version: &str,
    current_hotfix: u32,
    platform: Platform,
) -> Option<UpdateInfo> {
    let current = parse_version(current_version)?;
    let mut best: Option<(Vec<u64>, u32, UpdateInfo)> = None;
    for release in releases {
        if release.draft {
            continue;
        }
        let Some(tag_version) = parse_version(&release.tag_name) else {
            continue;
        };
        for asset in &release.assets {
            let Some(parsed) = parse_asset_name(&asset.name) else {
                continue;
            };
            if parsed.platform != platform {
                continue;
            }
            let Some(asset_version) = parse_version(&parsed.version) else {
                continue;
            };
            if compare_versions(&asset_version, &tag_version) != Ordering::Equal {
                continue;
            }
            if !asset.browser_download_url.starts_with(DOWNLOAD_PREFIX) {
                continue;
            }
            let newer = match compare_versions(&tag_version, &current) {
                Ordering::Greater => true,
                Ordering::Equal => parsed.hotfix > current_hotfix,
                Ordering::Less => false,
            };
            if !newer {
                continue;
            }
            let better = match &best {
                None => true,
                Some((v, h, _)) => match compare_versions(&tag_version, v) {
                    Ordering::Greater => true,
                    Ordering::Equal => parsed.hotfix > *h,
                    Ordering::Less => false,
                },
            };
            if better {
                let info = UpdateInfo {
                    version: parsed.version.clone(),
                    hotfix: parsed.hotfix,
                    tag: release.tag_name.clone(),
                    title: release
                        .name
                        .clone()
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| release.tag_name.clone()),
                    notes: release.body.clone().unwrap_or_default(),
                    html_url: release.html_url.clone(),
                    published_at: release.published_at.clone().unwrap_or_default(),
                    asset_name: asset.name.clone(),
                    download_url: asset.browser_download_url.clone(),
                    size: asset.size,
                    sha256: digest_hex(asset.digest.as_deref()),
                };
                best = Some((tag_version.clone(), parsed.hotfix, info));
            }
        }
    }
    best.map(|(_, _, info)| info)
}

/// Parse the GitHub API's release list and pick the update (see [`select_update`]).
pub fn select_update_from_json(
    json: &str,
    current_version: &str,
    current_hotfix: u32,
    platform: Platform,
) -> Result<Option<UpdateInfo>, String> {
    let releases: Vec<GhRelease> =
        serde_json::from_str(json).map_err(|e| format!("Unexpected release list: {e}"))?;
    Ok(select_update(&releases, current_version, current_hotfix, platform))
}

/// SHA-256 of a file, lower-case hex.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Check a download against the published size and (when there is one) SHA-256.
pub fn verify_download(path: &Path, size: u64, sha256: Option<&str>) -> Result<(), String> {
    let actual = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > 0 && actual != size {
        return Err(format!("Download is {actual} bytes, expected {size}"));
    }
    if let Some(expected) = sha256 {
        let got = sha256_file(path).map_err(|e| e.to_string())?;
        if !got.eq_ignore_ascii_case(expected) {
            return Err("Download checksum does not match the release".into());
        }
    }
    Ok(())
}

/// Extract the one zip entry whose file name satisfies `wanted` (e.g. ends with `.exe`) into
/// `dest_dir`, under its own file name only (no folders from the zip, so nothing can land
/// outside `dest_dir`). Returns the extracted path.
pub fn extract_one(
    zip_path: &Path,
    dest_dir: &Path,
    wanted: impl Fn(&str) -> bool,
) -> Result<PathBuf, String> {
    let file = std::fs::File::open(zip_path).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("Not a zip file: {e}"))?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        if entry.is_dir() {
            continue;
        }
        let Some(enclosed) = entry.enclosed_name() else {
            continue;
        };
        let Some(file_name) = enclosed.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        if !wanted(&file_name) {
            continue;
        }
        std::fs::create_dir_all(dest_dir).map_err(|e| e.to_string())?;
        let out_path = dest_dir.join(&file_name);
        let mut out = std::fs::File::create(&out_path).map_err(|e| e.to_string())?;
        std::io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
        return Ok(out_path);
    }
    Err("The update archive does not contain the app".into())
}

fn entry_name<R: Read>(entry: &zip::read::ZipFile<'_, R>) -> String {
    entry.name().map(|n| n.into_owned()).unwrap_or_else(|_| "?".into())
}

/// Extract a whole zip into `dest_dir`. When every entry sits under one top folder (the release zips
/// are made that way: `Glossarion_Base_v9.15.35/...`), that folder is dropped so the files land
/// directly in `dest_dir`. Entries with a path that escapes `dest_dir` are refused (the zip's own
/// `enclosed_name` check), as are links. `on_file(done, total)` gets the number of files written so
/// far and the number of files in the zip; `cancelled` is polled between files (`Err("Cancelled")`).
/// Returns the number of files written.
pub fn extract_all(
    zip_path: &Path,
    dest_dir: &Path,
    on_file: &mut dyn FnMut(usize, usize),
    cancelled: &dyn Fn() -> bool,
) -> Result<usize, String> {
    let file = std::fs::File::open(zip_path).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("Not a zip file: {e}"))?;
    let mut names: Vec<Option<PathBuf>> = Vec::with_capacity(archive.len());
    let mut total = 0usize;
    for i in 0..archive.len() {
        let entry = archive.by_index(i).map_err(|e| e.to_string())?;
        // refuse the whole archive before anything is written: an unsafe path or a link anywhere in it
        let name = entry.enclosed_name();
        if name.is_none() {
            return Err(format!("The archive has an unsafe path: {}", entry_name(&entry)));
        }
        if entry.is_symlink() {
            return Err(format!("The archive has a link, which is not allowed: {}", entry_name(&entry)));
        }
        if entry.is_file() {
            total += 1;
        }
        names.push(name);
    }
    // one shared first folder: drop it
    let first = |n: &Option<PathBuf>| {
        n.as_ref()
            .and_then(|p| p.components().next())
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
    };
    let strip = match names.first().and_then(first) {
        Some(top) => {
            names.iter().all(|n| first(n).as_deref() == Some(top.as_str()))
                && names.iter().flatten().any(|p| p.components().count() > 1)
        }
        None => false,
    };
    std::fs::create_dir_all(dest_dir).map_err(|e| e.to_string())?;
    let mut written = 0usize;
    for (i, name) in names.iter().enumerate() {
        if cancelled() {
            return Err("Cancelled".into());
        }
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let Some(rel) = name else {
            return Err(format!("The archive has an unsafe path: {}", entry_name(&entry)));
        };
        if entry.is_symlink() {
            return Err(format!("The archive has a link, which is not allowed: {}", entry_name(&entry)));
        }
        let rel: PathBuf = if strip { rel.components().skip(1).collect() } else { rel.clone() };
        if rel.as_os_str().is_empty() {
            continue;
        }
        let out_path = dest_dir.join(&rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| e.to_string())?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut out = std::fs::File::create(&out_path).map_err(|e| format!("{}: {e}", out_path.display()))?;
        std::io::copy(&mut entry, &mut out).map_err(|e| format!("{}: {e}", out_path.display()))?;
        // Keep a Unix file mode (the executable bit of a Linux or macOS binary), like the Python updater does.
        #[cfg(unix)]
        if let Some(mode) = entry.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&out_path, std::fs::Permissions::from_mode(mode & 0o7777))
                .map_err(|e| format!("{}: {e}", out_path.display()))?;
        }
        written += 1;
        on_file(written, total);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn extract_all_drops_the_one_top_folder_and_refuses_escapes() {
        let tmp = tempfile::tempdir().unwrap();
        let zip_path = tmp.path().join("a.zip");
        {
            let mut zw = zip::ZipWriter::new(std::fs::File::create(&zip_path).unwrap());
            let o = zip::write::SimpleFileOptions::default;
            zw.add_directory("App_v1/", o()).unwrap();
            zw.start_file("App_v1/app.exe", o()).unwrap();
            zw.write_all(b"exe").unwrap();
            zw.start_file("App_v1/_internal/lib/a.dll", o()).unwrap();
            zw.write_all(b"dll").unwrap();
            zw.finish().unwrap();
        }
        let out = tmp.path().join("out");
        let mut seen = (0, 0);
        let n = extract_all(&zip_path, &out, &mut |d, t| seen = (d, t), &|| false).unwrap();
        assert_eq!(n, 2);
        assert_eq!(seen, (2, 2));
        assert_eq!(std::fs::read(out.join("app.exe")).unwrap(), b"exe");
        assert_eq!(std::fs::read(out.join("_internal").join("lib").join("a.dll")).unwrap(), b"dll");

        // two top-level entries: nothing is stripped
        let zip2 = tmp.path().join("b.zip");
        {
            let mut zw = zip::ZipWriter::new(std::fs::File::create(&zip2).unwrap());
            let o = zip::write::SimpleFileOptions::default;
            zw.start_file("a.txt", o()).unwrap();
            zw.write_all(b"a").unwrap();
            zw.start_file("d/b.txt", o()).unwrap();
            zw.write_all(b"b").unwrap();
            zw.finish().unwrap();
        }
        let out2 = tmp.path().join("out2");
        extract_all(&zip2, &out2, &mut |_, _| {}, &|| false).unwrap();
        assert!(out2.join("a.txt").is_file() && out2.join("d").join("b.txt").is_file());

        // a path that climbs out of the folder is refused and nothing lands outside
        let zip3 = tmp.path().join("c.zip");
        {
            let mut zw = zip::ZipWriter::new(std::fs::File::create(&zip3).unwrap());
            let o = zip::write::SimpleFileOptions::default;
            zw.start_file("../evil.txt", o()).unwrap();
            zw.write_all(b"x").unwrap();
            zw.finish().unwrap();
        }
        let out3 = tmp.path().join("inner").join("out3");
        assert!(extract_all(&zip3, &out3, &mut |_, _| {}, &|| false).is_err());
        assert!(!tmp.path().join("inner").join("evil.txt").exists());

        // cancel
        assert_eq!(
            extract_all(&zip_path, &tmp.path().join("out4"), &mut |_, _| {}, &|| true),
            Err("Cancelled".to_string())
        );
    }

    fn asset(name: &str) -> GhAsset {
        GhAsset {
            name: name.into(),
            browser_download_url: format!("{DOWNLOAD_PREFIX}v0/{name}"),
            size: 10,
            digest: None,
        }
    }

    fn release(tag: &str, names: &[&str]) -> GhRelease {
        GhRelease {
            tag_name: tag.into(),
            name: Some(format!("Glossarion {tag}")),
            body: Some(format!("notes for {tag}")),
            html_url: format!("https://github.com/Shirochi-stack/Glossarion/releases/tag/{tag}"),
            assets: names.iter().map(|n| asset(n)).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn versions_parse_and_compare() {
        assert_eq!(parse_version("v9.15.31"), Some(vec![9, 15, 31]));
        assert_eq!(parse_version("9.15.30"), Some(vec![9, 15, 30]));
        assert_eq!(parse_version("9.15.30-beta"), None);
        assert_eq!(parse_version(""), None);
        assert_eq!(parse_version("v"), None);
        assert_eq!(compare_versions(&[9, 15, 31], &[9, 15, 30]), Ordering::Greater);
        assert_eq!(compare_versions(&[9, 16], &[9, 15, 99]), Ordering::Greater);
        assert_eq!(compare_versions(&[9, 15], &[9, 15, 0]), Ordering::Equal);
        assert_eq!(compare_versions(&[9, 9, 0], &[9, 15, 0]), Ordering::Less);
    }

    #[test]
    fn asset_names_roundtrip() {
        for platform in Platform::ALL {
            for hotfix in [0, 1, 12] {
                let name = asset_name("9.15.30", hotfix, platform);
                assert!(name.starts_with("R_Glossarion_Rust_v9.15.30_"));
                let parsed = parse_asset_name(&name).expect(&name);
                assert_eq!(parsed.version, "9.15.30");
                assert_eq!(parsed.hotfix, hotfix);
                assert_eq!(parsed.platform, platform);
            }
        }
        assert_eq!(
            asset_name("9.15.30", 0, Platform::Windows),
            "R_Glossarion_Rust_v9.15.30_Windows_x64.zip"
        );
        assert_eq!(
            asset_name("9.15.30", 2, Platform::Macos),
            "R_Glossarion_Rust_v9.15.30_hotfix2_MAC.dmg"
        );
        assert_eq!(
            asset_name("9.15.30", 0, Platform::Linux),
            "R_Glossarion_Rust_v9.15.30_Linux.zip"
        );
        for other in [
            "Glossarion_v9.15.30.exe",
            "Z_Glossarion_v9.15.30_Linux.zip",
            "X_Glossarion_Flet_Mini_v9.15.30_Windows_x64.zip",
            "X_Glossarion_Flet_Mini_v9.15.30_MAC.dmg",
            "R_Glossarion_Rust_v9.15.30_Windows_x64.exe",
            "R_Glossarion_Rust_v9.15.30_hotfix_Linux.zip",
            "R_Glossarion_Rust_vX_Linux.zip",
            "R_Glossarion_Rust_v9.15.30_Linux.zip.sha256",
            // Glossarion Setup (build-setup.yml) installs apps; it is never an update of this one
            "B_Glossarion_Setup_v9.15.30.exe",
            "B_Glossarion_Setup_v9.15.30_MAC.dmg",
            "B_Glossarion_Setup_v9.15.30_Linux.AppImage",
            "B_Glossarion_Setup_v9.15.30_hotfix1_MAC.dmg",
            "S_Glossarion_Setup_v9.15.30.exe",
            "Glossarion_v9.15.30.zip",
        ] {
            assert_eq!(parse_asset_name(other), None, "{other}");
        }
    }

    #[test]
    fn the_setup_files_are_never_offered_as_an_update() {
        let releases = vec![release(
            "v9.15.31",
            &[
                "B_Glossarion_Setup_v9.15.31.exe",
                "B_Glossarion_Setup_v9.15.31_MAC.dmg",
                "B_Glossarion_Setup_v9.15.31_Linux.AppImage",
            ],
        )];
        for platform in Platform::ALL {
            assert!(select_update(&releases, "9.15.30", 0, platform).is_none(), "{platform:?}");
        }
    }

    #[test]
    fn picks_the_newest_release_for_this_platform_only() {
        let releases = vec![
            release(
                "v9.15.32",
                &[
                    "Glossarion_v9.15.32.exe",
                    "X_Glossarion_Flet_Mini_v9.15.32_Windows_x64.zip",
                    "R_Glossarion_Rust_v9.15.32_MAC.dmg",
                    "R_Glossarion_Rust_v9.15.32_Linux.zip",
                ],
            ),
            release(
                "v9.15.31",
                &[
                    "R_Glossarion_Rust_v9.15.31_Windows_x64.zip",
                    "R_Glossarion_Rust_v9.15.31_MAC.dmg",
                    "R_Glossarion_Rust_v9.15.31_Linux.zip",
                ],
            ),
            release("v9.15.30", &["R_Glossarion_Rust_v9.15.30_Windows_x64.zip"]),
        ];
        let win = select_update(&releases, "9.15.30", 0, Platform::Windows).unwrap();
        assert_eq!(win.asset_name, "R_Glossarion_Rust_v9.15.31_Windows_x64.zip");
        assert_eq!(win.version, "9.15.31");
        assert_eq!(win.tag, "v9.15.31");
        assert_eq!(win.notes, "notes for v9.15.31");
        let mac = select_update(&releases, "9.15.30", 0, Platform::Macos).unwrap();
        assert_eq!(mac.asset_name, "R_Glossarion_Rust_v9.15.32_MAC.dmg");
        let linux = select_update(&releases, "9.15.30", 0, Platform::Linux).unwrap();
        assert_eq!(linux.asset_name, "R_Glossarion_Rust_v9.15.32_Linux.zip");
        assert!(select_update(&releases, "9.15.32", 0, Platform::Linux).is_none());
        assert!(select_update(&releases, "9.16.0", 0, Platform::Macos).is_none());
        assert!(select_update(&releases, "not-a-version", 0, Platform::Macos).is_none());
    }

    #[test]
    fn hotfixes_of_the_same_and_newer_releases() {
        let releases = vec![release(
            "v9.15.30",
            &[
                "R_Glossarion_Rust_v9.15.30_Linux.zip",
                "R_Glossarion_Rust_v9.15.30_hotfix1_Linux.zip",
                "R_Glossarion_Rust_v9.15.30_hotfix3_Linux.zip",
                "R_Glossarion_Rust_v9.15.30_hotfix2_Linux.zip",
            ],
        )];
        // the release's own build is offered its newest hotfix
        let up = select_update(&releases, "9.15.30", 0, Platform::Linux).unwrap();
        assert_eq!(up.asset_name, "R_Glossarion_Rust_v9.15.30_hotfix3_Linux.zip");
        assert_eq!(up.hotfix, 3);
        assert_eq!(
            select_update(&releases, "9.15.30", 2, Platform::Linux).unwrap().hotfix,
            3
        );
        // hotfix 3 itself is up to date
        assert!(select_update(&releases, "9.15.30", 3, Platform::Linux).is_none());
        // an older build gets the newest hotfix of the newer release
        let older = select_update(&releases, "9.15.29", 7, Platform::Linux).unwrap();
        assert_eq!(older.hotfix, 3);
        // a newer version beats any hotfix of an older one
        let mut more = releases.clone();
        more.insert(0, release("v9.15.31", &["R_Glossarion_Rust_v9.15.31_Linux.zip"]));
        let up = select_update(&more, "9.15.30", 0, Platform::Linux).unwrap();
        assert_eq!((up.version.as_str(), up.hotfix), ("9.15.31", 0));
    }

    #[test]
    fn skips_drafts_foreign_urls_and_mismatched_versions() {
        let mut draft = release("v9.15.40", &["R_Glossarion_Rust_v9.15.40_Linux.zip"]);
        draft.draft = true;
        let mut foreign = release("v9.15.39", &["R_Glossarion_Rust_v9.15.39_Linux.zip"]);
        foreign.assets[0].browser_download_url = "https://evil.example/R_Glossarion_Rust_v9.15.39_Linux.zip".into();
        let mismatched = release("v9.15.38", &["R_Glossarion_Rust_v9.15.99_Linux.zip"]);
        let bad_tag = release("nightly", &["R_Glossarion_Rust_v9.15.37_Linux.zip"]);
        let good = release("v9.15.31", &["R_Glossarion_Rust_v9.15.31_Linux.zip"]);
        let releases = vec![draft, foreign, mismatched, bad_tag, good];
        let up = select_update(&releases, "9.15.30", 0, Platform::Linux).unwrap();
        assert_eq!(up.asset_name, "R_Glossarion_Rust_v9.15.31_Linux.zip");
    }

    #[test]
    fn parses_the_github_json_and_digest() {
        let hex = "ab".repeat(32);
        let json = format!(
            r#"[{{"tag_name":"v9.15.31","name":"","body":"Fixes","draft":false,"prerelease":false,
               "html_url":"https://github.com/Shirochi-stack/Glossarion/releases/tag/v9.15.31",
               "published_at":"2026-12-20T00:00:00Z",
               "assets":[{{"name":"R_Glossarion_Rust_v9.15.31_MAC.dmg","size":1234,
                 "digest":"sha256:{hex}",
                 "browser_download_url":"https://github.com/Shirochi-stack/Glossarion/releases/download/v9.15.31/R_Glossarion_Rust_v9.15.31_MAC.dmg"}}]}}]"#
        );
        let up = select_update_from_json(&json, "9.15.30", 0, Platform::Macos)
            .unwrap()
            .unwrap();
        assert_eq!(up.title, "v9.15.31");
        assert_eq!(up.size, 1234);
        assert_eq!(up.sha256.as_deref(), Some(hex.as_str()));
        assert!(select_update_from_json("{}", "9.15.30", 0, Platform::Macos).is_err());
    }

    #[test]
    fn verifies_and_extracts_downloads() {
        let tmp = tempfile::tempdir().unwrap();
        let zip_path = tmp.path().join("u.zip");
        {
            let file = std::fs::File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default;
            zw.add_directory("Glossarion_Rust/", opts()).unwrap();
            zw.start_file("Glossarion_Rust/README.txt", opts()).unwrap();
            zw.write_all(b"readme").unwrap();
            zw.start_file("Glossarion_Rust/glossarion-rust.exe", opts()).unwrap();
            zw.write_all(b"MZ-new-exe").unwrap();
            zw.finish().unwrap();
        }
        let size = std::fs::metadata(&zip_path).unwrap().len();
        let sha = sha256_file(&zip_path).unwrap();
        assert!(verify_download(&zip_path, size, Some(&sha)).is_ok());
        assert!(verify_download(&zip_path, size + 1, None).is_err());
        assert!(verify_download(&zip_path, size, Some(&"00".repeat(32))).is_err());

        let out = tmp.path().join("staging");
        let exe = extract_one(&zip_path, &out, |n| n.to_ascii_lowercase().ends_with(".exe")).unwrap();
        assert_eq!(exe, out.join("glossarion-rust.exe"));
        assert_eq!(std::fs::read(&exe).unwrap(), b"MZ-new-exe");
        assert!(extract_one(&zip_path, &out, |n| n.ends_with(".AppImage")).is_err());
    }
}
