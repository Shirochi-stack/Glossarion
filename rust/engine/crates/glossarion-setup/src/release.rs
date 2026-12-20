//! Finding the release and each app's file, and the checksum rule of `update_core.py`
//! (`_prepare_update_asset`): a file is only downloaded when the release publishes its exact size and
//! SHA-256, through GitHub's `digest` and/or the `<file>.sha256.json` sidecar (schema 1, same tag, same
//! name, same size). No checksum, no download. GitHub releases carry no sidecars since v9.15.35 (the
//! digest is enough); the GitLab mirror and older releases still have them.
//!
//! Test overrides (never set by users): `--feed URL` reads `releases.json` (or `latest.json`) under a
//! loopback `http://127.0.0.1:PORT/` instead of the GitHub API, and `--release-tag vX.Y.Z` picks that
//! release instead of the newest one. Downloads of a feed's files are only allowed from the feed itself,
//! as `update_core.under_test_feed` does.

use crate::os::{Arch, Os, Target};
use crate::AppId;
use glossarion_update::{compare_versions, parse_version, GhAsset, GhRelease, DOWNLOAD_PREFIX, RELEASES_API};
use serde::Serialize;
use std::cmp::Ordering;
use std::time::Duration;

const USER_AGENT: &str = "Glossarion-Setup";
const SIDECAR_LIMIT: usize = 65536;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Feed {
    /// api.github.com, files from github.com/Shirochi-stack/Glossarion/releases/download/
    Github,
    /// A loopback test feed; the base URL ends with `/`.
    Local(String),
}

impl Feed {
    /// `--feed` value: an `http://127.0.0.1|localhost|[::1][:port]/` URL (no credentials, query or fragment).
    pub fn parse(arg: &str) -> Result<Feed, String> {
        let raw = arg.trim();
        let rest = raw.strip_prefix("http://").ok_or("The feed must be an http://127.0.0.1 address")?;
        if rest.contains(['@', '?', '#']) {
            return Err("The feed must not have credentials, a query or a fragment".into());
        }
        let host_port = rest.split('/').next().unwrap_or("");
        let host = if let Some(stripped) = host_port.strip_prefix('[') {
            stripped.split(']').next().unwrap_or("")
        } else {
            host_port.split(':').next().unwrap_or("")
        };
        if !["127.0.0.1", "localhost", "::1"].contains(&host) {
            return Err("The feed must be on this computer (127.0.0.1)".into());
        }
        Ok(Feed::Local(if raw.ends_with('/') { raw.to_string() } else { format!("{raw}/") }))
    }

    /// Whether a download address may be fetched under this feed.
    pub fn allows(&self, url: &str) -> bool {
        match self {
            Feed::Github => url.starts_with(DOWNLOAD_PREFIX),
            Feed::Local(base) => url.starts_with(base.as_str()) && !url.contains("/../"),
        }
    }
}

/// A client for the small API and sidecar requests (the bulk downloads use the engine's
/// `manga_deps::download_client`).
pub fn api_client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(40))
        .build()
        .unwrap_or_default()
}

async fn get_limited(client: &reqwest::Client, url: &str, limit: usize, accept: &str) -> Result<Vec<u8>, String> {
    let resp = client
        .get(url)
        .header("Accept", accept)
        .send()
        .await
        .map_err(|e| format!("Could not reach the release server: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("The release server answered {}", resp.status()));
    }
    let bytes = resp.bytes().await.map_err(|e| e.to_string())?;
    if bytes.len() > limit {
        return Err("The release server's answer is too large".into());
    }
    Ok(bytes.to_vec())
}

/// Every release the feed lists, newest first.
pub async fn fetch_releases(client: &reqwest::Client, feed: &Feed) -> Result<Vec<GhRelease>, String> {
    let (url, fallback) = match feed {
        Feed::Github => (format!("{RELEASES_API}?per_page=20"), None),
        Feed::Local(base) => (format!("{base}releases.json"), Some(format!("{base}latest.json"))),
    };
    let mut body = get_limited(client, &url, 16 << 20, "application/vnd.github+json").await;
    if body.is_err() {
        if let Some(fb) = fallback {
            body = get_limited(client, &fb, 16 << 20, "application/json").await;
        }
    }
    let body = body?;
    let text = String::from_utf8_lossy(&body);
    if let Ok(list) = serde_json::from_str::<Vec<GhRelease>>(&text) {
        return Ok(list);
    }
    serde_json::from_str::<GhRelease>(&text)
        .map(|r| vec![r])
        .map_err(|e| format!("Unexpected release list: {e}"))
}

/// `Some(version)` when `name` is `<prefix><version>[_hotfixN]<suffix>`, with its hotfix number.
fn numbered(name: &str, prefix: &str, suffix: &str) -> Option<(String, u32)> {
    let rest = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    let (version, hotfix) = match rest.split_once("_hotfix") {
        Some((v, n)) => {
            if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            (v, n.parse().ok()?)
        }
        None => (rest, 0),
    };
    parse_version(version)?;
    Some((version.to_string(), hotfix))
}

/// Why `app` cannot be installed on `target` at all (no release builds it for that system), else `None`:
///
/// * PySide6: Windows only (its folder build and package list exist for Windows x64 only).
/// * Flet: Windows x64, Apple silicon Macs (`_MAC.dmg`, build-flet-mini.yml) and Linux x64 (`_Linux.zip`).
/// * Rust: Windows x64, every Mac (a universal `_MAC.dmg`) and Linux x64 (the AppImage in `_Linux.zip`).
pub fn unavailable_reason(app: AppId, target: Target) -> Option<String> {
    let os = target.os.title();
    match (app, target.os, target.arch) {
        (_, Os::Windows, _) => None,
        (AppId::Pyside6, _, _) => Some(format!("Not available on {os} yet. The PySide6 app is built for Windows only.")),
        (AppId::Flet, Os::Macos, Arch::Arm64) | (AppId::Rust, Os::Macos, _) => None,
        (AppId::Flet, Os::Macos, _) => Some("Not available on Intel Macs yet. Flet is built for Apple silicon only.".into()),
        (_, Os::Linux, Arch::X64) => None,
        (_, Os::Linux, _) => Some(format!("Not available on this processor yet. {} is built for 64-bit Intel and AMD Linux only.", app.title())),
    }
}

/// The (version, hotfix) of `name` when it is `app`'s file for `target`:
///
/// | app     | Windows                                  | macOS                              | Linux                                |
/// |---------|------------------------------------------|------------------------------------|--------------------------------------|
/// | PySide6 | `Glossarion_v<ver>.zip` (the standard folder build, translatoronefileoff.spec) | none | none |
///
/// The PySide6 zip is exactly `Glossarion_v<ver>[_hotfixN].zip`: never a suffixed zip such as a Linux
/// `Z_Glossarion_v<ver>_Linux.zip` or `_Lite.zip`, a Flet Mini `X_...` or Rust `R_...` file, or a one-file exe.
/// | Flet    | `X_Glossarion_Flet_Mini_v<ver>_Windows_x64.zip` | `X_Glossarion_Flet_Mini_v<ver>_MAC.dmg` (Apple silicon) | `X_Glossarion_Flet_Mini_v<ver>_Linux.zip` |
/// | Rust    | `R_Glossarion_Rust_v<ver>_Windows_x64.zip` | `R_Glossarion_Rust_v<ver>_MAC.dmg` (universal) | `R_Glossarion_Rust_v<ver>_Linux.zip` (an AppImage) |
pub fn parse_app_asset(name: &str, app: AppId, target: Target) -> Option<(String, u32)> {
    if unavailable_reason(app, target).is_some() {
        return None;
    }
    match app {
        AppId::Pyside6 => numbered(name, "Glossarion_v", ".zip"),
        AppId::Flet => {
            let suffix = match target.os {
                Os::Windows => "_Windows_x64.zip",
                Os::Macos => "_MAC.dmg",
                Os::Linux => "_Linux.zip",
            };
            numbered(name, "X_Glossarion_Flet_Mini_v", suffix)
        }
        AppId::Rust => {
            let p = glossarion_update::parse_asset_name(name)?;
            (p.platform == target.os.platform()).then_some((p.version, p.hotfix))
        }
    }
}

/// The file of `app` for `target` in `release`: its version is the release's tag version, the highest
/// `_hotfixN` wins.
pub fn app_asset(release: &GhRelease, app: AppId, target: Target) -> Option<&GhAsset> {
    let tag = parse_version(&release.tag_name)?;
    release
        .assets
        .iter()
        .filter_map(|a| {
            let (version, hotfix) = parse_app_asset(&a.name, app, target)?;
            (compare_versions(&parse_version(&version)?, &tag) == Ordering::Equal).then_some((hotfix, a))
        })
        .max_by_key(|(hotfix, _)| *hotfix)
        .map(|(_, a)| a)
}

/// The release to install from: the one named by `tag` (`v9.15.35` or `9.15.35`), else the newest
/// published release that has a file for at least one app on `target`. Drafts are never offered.
pub fn pick_release<'a>(releases: &'a [GhRelease], tag: Option<&str>, target: Target) -> Option<&'a GhRelease> {
    let wanted = tag.map(|t| t.trim().trim_start_matches(['v', 'V']).to_string()).filter(|t| !t.is_empty());
    releases.iter().filter(|r| !r.draft).find(|r| match &wanted {
        Some(w) => r.tag_name.trim().trim_start_matches(['v', 'V']) == w,
        None => !r.prerelease && AppId::ALL.iter().any(|app| app_asset(r, *app, target).is_some()),
    })
}

/// A file of the release with its published size and SHA-256 (what the download is checked against).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct VerifiedAsset {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The exact check of `update_core._prepare_update_asset`, for `asset` of `release`; `sidecar_json` is the
/// body of `<asset>.sha256.json` when the release has one.
pub fn verify_metadata(
    feed: &Feed,
    release: &GhRelease,
    asset: &GhAsset,
    sidecar_json: Option<&[u8]>,
) -> Result<VerifiedAsset, String> {
    let blocked = "This release has no published SHA-256 for this file, so it will not be downloaded.";
    if asset.name.is_empty() || asset.name.contains(['/', '\\']) || asset.name.starts_with('.') {
        return Err("Unsafe file name in the release.".into());
    }
    if !feed.allows(&asset.browser_download_url) || !asset.browser_download_url.ends_with(&format!("/{}", asset.name)) {
        return Err("The release file is not served from the Glossarion releases.".into());
    }
    let mut digest: Option<String> = match asset.digest.as_deref() {
        Some(d) => {
            let hex = d.strip_prefix("sha256:").filter(|h| is_hex64(h)).ok_or("Invalid release SHA-256 digest.")?;
            Some(hex.to_ascii_lowercase())
        }
        None => None,
    };
    let mut size = asset.size;
    if let Some(body) = sidecar_json {
        let v: serde_json::Value = serde_json::from_slice(body).map_err(|_| "Damaged checksum file.")?;
        let side_size = v.get("size").and_then(|s| s.as_u64()).filter(|s| *s > 0);
        let side_hash = v.get("sha256").and_then(|s| s.as_str()).filter(|h| is_hex64(h));
        if v.get("schema_version").and_then(|s| s.as_u64()) != Some(1)
            || v.get("tag").and_then(|s| s.as_str()) != Some(release.tag_name.as_str())
            || v.get("name").and_then(|s| s.as_str()) != Some(asset.name.as_str())
            || side_size.is_none()
            || side_hash.is_none()
        {
            return Err("The checksum file does not match this release file.".into());
        }
        let (side_size, side_hash) = (side_size.unwrap(), side_hash.unwrap().to_ascii_lowercase());
        if size != 0 && size != side_size {
            return Err("The checksum file's size conflicts with the release file.".into());
        }
        if digest.as_deref().is_some_and(|d| d != side_hash) {
            return Err("The checksum file conflicts with GitHub's SHA-256 for this file.".into());
        }
        digest = Some(side_hash);
        size = side_size;
    }
    let sha256 = digest.ok_or(blocked)?;
    if size == 0 {
        return Err("This release file has no exact published size.".into());
    }
    Ok(VerifiedAsset { name: asset.name.clone(), url: asset.browser_download_url.clone(), size, sha256 })
}

/// [`verify_metadata`] for `name` in `release`, fetching its sidecar when the release has one.
pub async fn resolve_asset(
    client: &reqwest::Client,
    feed: &Feed,
    release: &GhRelease,
    name: &str,
) -> Result<VerifiedAsset, String> {
    let matches: Vec<&GhAsset> = release.assets.iter().filter(|a| a.name == name).collect();
    let [asset] = matches.as_slice() else {
        return Err(format!("The release has no single file named {name}."));
    };
    let sidecar_name = format!("{name}.sha256.json");
    let sidecars: Vec<&GhAsset> = release.assets.iter().filter(|a| a.name == sidecar_name).collect();
    if sidecars.len() > 1 {
        return Err("The release lists the checksum file twice.".into());
    }
    let body = match sidecars.first() {
        Some(s) => {
            if !feed.allows(&s.browser_download_url) {
                return Err("The checksum file is not served from the Glossarion releases.".into());
            }
            Some(get_limited(client, &s.browser_download_url, SIDECAR_LIMIT, "application/json").await?)
        }
        None => None,
    };
    verify_metadata(feed, release, asset, body.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset(name: &str, size: u64, digest: Option<&str>) -> GhAsset {
        GhAsset {
            name: name.into(),
            browser_download_url: format!("{DOWNLOAD_PREFIX}v9.15.35/{name}"),
            size,
            digest: digest.map(String::from),
        }
    }

    fn release(tag: &str, names: &[&str]) -> GhRelease {
        GhRelease { tag_name: tag.into(), assets: names.iter().map(|n| asset(n, 10, None)).collect(), ..Default::default() }
    }

    #[test]
    fn feed_arguments_are_loopback_only() {
        assert_eq!(Feed::parse("http://127.0.0.1:8123").unwrap(), Feed::Local("http://127.0.0.1:8123/".into()));
        assert!(Feed::parse("http://localhost/x/").is_ok());
        assert!(Feed::parse("http://[::1]:9/").is_ok());
        for bad in ["https://127.0.0.1/", "http://example.com/", "http://127.0.0.1@evil.com/", "http://127.0.0.1/?a=1", "C:/feed"] {
            assert!(Feed::parse(bad).is_err(), "{bad}");
        }
        let f = Feed::Local("http://127.0.0.1:8123/".into());
        assert!(f.allows("http://127.0.0.1:8123/dl/a.zip"));
        assert!(!f.allows("http://127.0.0.1:8124/dl/a.zip"));
        assert!(!f.allows("http://127.0.0.1:8123/../x"));
        assert!(Feed::Github.allows(&format!("{DOWNLOAD_PREFIX}v1/a.zip")));
        assert!(!Feed::Github.allows("https://evil.example/a.zip"));
    }

    #[test]
    fn each_app_gets_its_own_windows_file_and_the_highest_hotfix() {
        let r = release(
            "v9.15.35",
            &[
                "B_Glossarion_Setup_v9.15.35.exe",
                "Glossarion_v9.15.35.zip",
                "Glossarion_v9.15.35_hotfix2.zip",
                "Glossarion_v9.15.35_hotfix10.zip",
                "Glossarion_v9.15.35.zip.sha256.json",
                "Glossarion_v9.15.35.exe",
                "L_Glossarion_Lite.v9.15.35.exe",
                "Z_Glossarion_v9.15.35_Linux.zip",
                "X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip",
                "X_Glossarion_Flet_Mini_v9.15.35_Linux.zip",
                "R_Glossarion_Rust_v9.15.35_Windows_x64.zip",
                "R_Glossarion_Rust_v9.15.35_MAC.dmg",
                "Glossarion_v9.15.99.zip",
            ],
        );
        let win = Target::WINDOWS_X64;
        assert_eq!(app_asset(&r, AppId::Pyside6, win).unwrap().name, "Glossarion_v9.15.35_hotfix10.zip");
        assert_eq!(app_asset(&r, AppId::Flet, win).unwrap().name, "X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip");
        assert_eq!(app_asset(&r, AppId::Rust, win).unwrap().name, "R_Glossarion_Rust_v9.15.35_Windows_x64.zip");
        // the one-file exes, the setup exe, Linux zips and suffixed zips are no app file
        let none = release(
            "v9.15.35",
            &[
                "Glossarion_v9.15.35.exe",
                "L_Glossarion_Lite.v9.15.35.exe",
                "L_Glossarion_TurboLite.v9.15.35.exe",
                "B_Glossarion_Setup_v9.15.35.exe",
                "Glossarion_v9.15.35_Lite.zip",
                "Glossarion_v9.15.35_hotfix2_Lite.zip",
                "Glossarion_v9.15.35_hotfix.zip",
                "Glossarion_v9.15.35_Linux.zip",
                "Z_Glossarion_v9.15.35_Linux.zip",
                "B_Glossarion_Base_v9.15.35.zip",
            ],
        );
        assert!(AppId::ALL.iter().all(|a| app_asset(&none, *a, win).is_none()));
    }

    /// Every file a v9.15.35 release carries for the three apps on the three systems (and the Setup files
    /// themselves, which are never an app).
    fn full_release() -> GhRelease {
        release(
            "v9.15.35",
            &[
                // the PySide6 standard folder build (Windows): never a macOS or Linux file
                "Glossarion_v9.15.35.zip",
                "Glossarion_packages_manifest_cp312-win_amd64.json",
                "X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip",
                "X_Glossarion_Flet_Mini_v9.15.35_MAC.dmg",
                "X_Glossarion_Flet_Mini_v9.15.35_Linux.zip",
                "R_Glossarion_Rust_v9.15.35_Windows_x64.zip",
                "R_Glossarion_Rust_v9.15.35_MAC.dmg",
                "R_Glossarion_Rust_v9.15.35_Linux.zip",
                "R_Glossarion_Rust_v9.15.35_hotfix1_Linux.zip",
                "B_Glossarion_Setup_v9.15.35.exe",
                "B_Glossarion_Setup_v9.15.35_MAC.dmg",
                "B_Glossarion_Setup_v9.15.35_Linux.AppImage",
                "L_Glossarion_Lite_v9.15.35_MAC.dmg",
                "L_Glossarion_Lite_v9.15.35_MAC_Intel.dmg",
                "Z_Glossarion_v9.15.35_Linux.zip",
            ],
        )
    }

    #[test]
    fn each_system_gets_its_own_files() {
        let r = full_release();
        let name = |app, target| app_asset(&r, app, target).map(|a| a.name.as_str());
        // Apple silicon: the Flet dmg and the universal Rust dmg; no PySide6
        assert_eq!(name(AppId::Flet, Target::MAC_ARM64), Some("X_Glossarion_Flet_Mini_v9.15.35_MAC.dmg"));
        assert_eq!(name(AppId::Rust, Target::MAC_ARM64), Some("R_Glossarion_Rust_v9.15.35_MAC.dmg"));
        assert_eq!(name(AppId::Pyside6, Target::MAC_ARM64), None);
        // Intel Mac: the universal Rust dmg only (the Flet dmg is Apple silicon only)
        assert_eq!(name(AppId::Rust, Target::MAC_X64), Some("R_Glossarion_Rust_v9.15.35_MAC.dmg"));
        assert_eq!(name(AppId::Flet, Target::MAC_X64), None);
        assert_eq!(name(AppId::Pyside6, Target::MAC_X64), None);
        // Linux x64: the Flet zip and the newest Rust AppImage zip; never the PySide Z_ zip
        assert_eq!(name(AppId::Flet, Target::LINUX_X64), Some("X_Glossarion_Flet_Mini_v9.15.35_Linux.zip"));
        assert_eq!(name(AppId::Rust, Target::LINUX_X64), Some("R_Glossarion_Rust_v9.15.35_hotfix1_Linux.zip"));
        assert_eq!(name(AppId::Pyside6, Target::LINUX_X64), None);
        // ARM Linux: nothing is built for it
        let arm_linux = Target { os: Os::Linux, arch: Arch::Arm64 };
        assert!(AppId::ALL.iter().all(|a| name(*a, arm_linux).is_none()));
        // Windows keeps its own files
        assert_eq!(name(AppId::Flet, Target::WINDOWS_X64), Some("X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip"));
        assert_eq!(name(AppId::Pyside6, Target::WINDOWS_X64), Some("Glossarion_v9.15.35.zip"));
        // a Setup file is never taken for an app
        for t in [Target::WINDOWS_X64, Target::MAC_ARM64, Target::MAC_X64, Target::LINUX_X64] {
            for app in AppId::ALL {
                assert!(!name(app, t).unwrap_or("").contains("Setup"), "{app:?} {t:?}");
                if t.os != Os::Windows {
                    assert_ne!(name(app, t), Some("Glossarion_v9.15.35.zip"), "{app:?} {t:?}");
                }
            }
        }
    }

    #[test]
    fn the_reason_names_the_system() {
        assert!(AppId::ALL.iter().all(|a| unavailable_reason(*a, Target::WINDOWS_X64).is_none()));
        assert_eq!(
            unavailable_reason(AppId::Pyside6, Target::MAC_ARM64).unwrap(),
            "Not available on macOS yet. The PySide6 app is built for Windows only."
        );
        assert_eq!(
            unavailable_reason(AppId::Pyside6, Target::LINUX_X64).unwrap(),
            "Not available on Linux yet. The PySide6 app is built for Windows only."
        );
        assert!(unavailable_reason(AppId::Flet, Target::MAC_X64).unwrap().contains("Apple silicon"));
        assert!(unavailable_reason(AppId::Rust, Target::MAC_X64).is_none());
        assert!(unavailable_reason(AppId::Flet, Target::LINUX_X64).is_none());
    }

    #[test]
    fn the_pyside6_file_is_the_standard_folder_zip_only() {
        let win = Target::WINDOWS_X64;
        let p = |n| parse_app_asset(n, AppId::Pyside6, win);
        assert_eq!(p("Glossarion_v9.15.35.zip"), Some(("9.15.35".into(), 0)));
        assert_eq!(p("Glossarion_v9.15.35_hotfix3.zip"), Some(("9.15.35".into(), 3)));
        for not_it in [
            "Glossarion_v9.15.35_Lite.zip",
            "Glossarion_v9.15.35_hotfix3_Lite.zip",
            "Glossarion_v9.15.35.zip.sha256.json",
            "Glossarion_v9.15.35_Linux.zip",
            "Z_Glossarion_v9.15.35_Linux.zip",
            "X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip",
            "R_Glossarion_Rust_v9.15.35_Windows_x64.zip",
            "B_Glossarion_Setup_v9.15.35.exe",
            "Glossarion_v9.15.35.exe",
        ] {
            assert_eq!(p(not_it), None, "{not_it}");
        }
        assert_eq!(parse_app_asset("Glossarion_v9.15.35.zip", AppId::Flet, win), None);
        assert_eq!(parse_app_asset("Glossarion_v9.15.35.zip", AppId::Rust, win), None);
        for t in [Target::MAC_ARM64, Target::MAC_X64, Target::LINUX_X64] {
            assert_eq!(parse_app_asset("Glossarion_v9.15.35.zip", AppId::Pyside6, t), None);
        }
    }

    #[test]
    fn the_newest_release_with_an_app_file_wins_unless_a_tag_is_named() {
        let win = Target::WINDOWS_X64;
        let mut draft = release("v9.15.37", &["Glossarion_v9.15.37.zip"]);
        draft.draft = true;
        let empty = release("v9.15.36", &["Glossarion_v9.15.36.exe"]);
        let good = release("v9.15.35", &["Glossarion_v9.15.35.zip"]);
        let old = release("v9.15.30", &["Glossarion_v9.15.30.zip"]);
        let all = vec![draft, empty, good, old];
        assert_eq!(pick_release(&all, None, win).unwrap().tag_name, "v9.15.35");
        assert_eq!(pick_release(&all, Some("9.15.30"), win).unwrap().tag_name, "v9.15.30");
        assert_eq!(pick_release(&all, Some("v9.15.36"), win).unwrap().tag_name, "v9.15.36");
        assert!(pick_release(&all, Some("v9.15.37"), win).is_none());
        assert!(pick_release(&all, Some("v1.0.0"), win).is_none());
        // a release with only Windows files is not the one a Mac installs from
        let mac_too = release("v9.15.34", &["R_Glossarion_Rust_v9.15.34_MAC.dmg"]);
        let list = vec![release("v9.15.35", &["Glossarion_v9.15.35.zip"]), mac_too];
        assert_eq!(pick_release(&list, None, Target::MAC_X64).unwrap().tag_name, "v9.15.34");
        assert_eq!(pick_release(&list, None, win).unwrap().tag_name, "v9.15.35");
    }

    fn sidecar(tag: &str, name: &str, size: u64, hash: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({"schema_version":1,"tag":tag,"name":name,"size":size,"sha256":hash})).unwrap()
    }

    #[test]
    fn the_checksum_rule_is_update_cores() {
        let hash = "ab".repeat(32);
        let r = release("v9.15.35", &["Glossarion_v9.15.35.zip"]);
        let name = "Glossarion_v9.15.35.zip";
        let a = &r.assets[0];
        let ok = verify_metadata(&Feed::Github, &r, a, Some(&sidecar("v9.15.35", name, 10, &hash))).unwrap();
        assert_eq!((ok.size, ok.sha256.as_str()), (10, hash.as_str()));
        // no checksum anywhere: blocked
        assert!(verify_metadata(&Feed::Github, &r, a, None).unwrap_err().contains("no published SHA-256"));
        // GitHub's own digest is enough (GitHub releases carry no sidecars since v9.15.35)
        let mut d = a.clone();
        d.digest = Some(format!("sha256:{}", hash.to_ascii_uppercase()));
        let by_digest = verify_metadata(&Feed::Github, &r, &d, None).unwrap();
        assert_eq!((by_digest.size, by_digest.sha256.as_str()), (10, hash.as_str()));
        // a digest without a size is still refused
        let mut sizeless = d.clone();
        sizeless.size = 0;
        assert!(verify_metadata(&Feed::Github, &r, &sizeless, None).unwrap_err().contains("exact published size"));
        // a sidecar that disagrees with it, the tag, the name or the size is refused
        let other = "cd".repeat(32);
        assert!(verify_metadata(&Feed::Github, &r, &d, Some(&sidecar("v9.15.35", name, 10, &other))).is_err());
        assert!(verify_metadata(&Feed::Github, &r, a, Some(&sidecar("v9.15.34", name, 10, &hash))).is_err());
        assert!(verify_metadata(&Feed::Github, &r, a, Some(&sidecar("v9.15.35", "other.zip", 10, &hash))).is_err());
        assert!(verify_metadata(&Feed::Github, &r, a, Some(&sidecar("v9.15.35", name, 11, &hash))).is_err());
        assert!(verify_metadata(&Feed::Github, &r, a, Some(&sidecar("v9.15.35", name, 10, "xyz"))).is_err());
        assert!(verify_metadata(&Feed::Github, &r, a, Some(b"not json")).is_err());
        // a file from elsewhere or with a path in its name is refused
        let mut foreign = a.clone();
        foreign.browser_download_url = "https://evil.example/Glossarion_v9.15.35.zip".into();
        assert!(verify_metadata(&Feed::Github, &r, &foreign, Some(&sidecar("v9.15.35", name, 10, &hash))).is_err());
        let mut slashed = a.clone();
        slashed.name = "../x.zip".into();
        assert!(verify_metadata(&Feed::Github, &r, &slashed, None).is_err());
    }
}
