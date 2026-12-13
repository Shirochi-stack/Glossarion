//! In-app updates from Glossarion's GitHub releases (no tauri-plugin-updater: that needs a
//! signing key the repo doesn't have). The choice of file lives in `glossarion-update`
//! (unit-tested); this module does the network, the progress events and the install:
//!
//! * Windows: the zip's exe replaces the running one (a running exe can be renamed, not
//!   overwritten): `app.exe` -> `app.exe.old`, new exe -> `app.exe`, then a restart. The `.old`
//!   file is removed on the next start. If the folder isn't writable, the folder with the
//!   download is opened instead.
//! * macOS: the DMG is opened; the user drags the app over the old one.
//! * Linux: the AppImage named by `$APPIMAGE` is replaced in place (chmod 755), then a restart.
//!   Without `$APPIMAGE` (a dev build), the extracted AppImage's folder is opened.
//!
//! Nothing here runs a shell; files and folders open through `tauri-plugin-opener`.

use glossarion_update::{
    extract_one, parse_asset_name, select_update_from_json, verify_download, Platform, UpdateInfo,
    DOWNLOAD_PREFIX, RELEASES_API,
};
use serde::Serialize;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};

const USER_AGENT: &str = "Glossarion-Rust-Updater";
const STAGING_DIR: &str = ".glossarion-rust-update";

/// `rebuild` N of the CI run that built this binary (the `_hotfixN` in its file name), 0 otherwise.
pub fn build_hotfix() -> u32 {
    option_env!("GLOSSARION_RUST_HOTFIX")
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

#[derive(Default)]
pub struct UpdaterState {
    downloaded: Mutex<Option<(UpdateInfo, PathBuf)>>,
    restart_target: Mutex<Option<PathBuf>>,
}

#[derive(Serialize)]
pub struct AppInfo {
    version: String,
    hotfix: u32,
    platform: Option<Platform>,
    identifier: String,
    data_dir: String,
}

#[derive(Clone, Serialize)]
struct Progress {
    downloaded: u64,
    total: u64,
}

#[derive(Serialize)]
pub struct InstallOutcome {
    /// "restart": installed, call `restart_after_update`; "opened": the user finishes by hand
    action: &'static str,
    message: String,
}

#[tauri::command]
pub fn app_info(app: AppHandle) -> AppInfo {
    AppInfo {
        version: app.package_info().version.to_string(),
        hotfix: build_hotfix(),
        platform: Platform::current(),
        identifier: app.config().identifier.clone(),
        data_dir: app
            .path()
            .app_data_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_default(),
    }
}

fn http_client() -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn check_for_updates(app: AppHandle) -> Result<Option<UpdateInfo>, String> {
    let Some(platform) = Platform::current() else {
        return Ok(None);
    };
    let version = app.package_info().version.to_string();
    let resp = http_client()?
        .get(RELEASES_API)
        .query(&[("per_page", "30")])
        .header("Accept", "application/vnd.github+json")
        .timeout(Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("Could not reach GitHub: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("GitHub answered {status}"));
    }
    let body = resp.text().await.map_err(|e| e.to_string())?;
    select_update_from_json(&body, &version, build_hotfix(), platform)
}

/// The update must be one of this repo's release files for this platform, with a plain name.
fn check_update(info: &UpdateInfo) -> Result<Platform, String> {
    let platform = Platform::current().ok_or("No updates for this platform")?;
    let parsed = parse_asset_name(&info.asset_name).ok_or("Not a Glossarion Rust release file")?;
    if parsed.platform != platform
        || info.asset_name.contains(['/', '\\'])
        || !info.download_url.starts_with(DOWNLOAD_PREFIX)
        || !info.download_url.ends_with(&format!("/{}", info.asset_name))
    {
        return Err("This release file is not for this app".into());
    }
    Ok(platform)
}

#[tauri::command]
pub async fn download_update(
    app: AppHandle,
    state: tauri::State<'_, UpdaterState>,
    info: UpdateInfo,
) -> Result<String, String> {
    check_update(&info)?;
    let dir = app
        .path()
        .app_cache_dir()
        .map_err(|e| e.to_string())?
        .join("updates");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let dest = dir.join(&info.asset_name);
    let part = dir.join(format!("{}.part", info.asset_name));

    let mut resp = http_client()?
        .get(&info.download_url)
        .send()
        .await
        .map_err(|e| format!("Download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Download failed: {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(info.size);
    let mut file = std::fs::File::create(&part).map_err(|e| e.to_string())?;
    let mut downloaded: u64 = 0;
    let mut last_emit = Instant::now() - Duration::from_secs(1);
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("Download interrupted: {e}"))?
    {
        file.write_all(&chunk).map_err(|e| e.to_string())?;
        downloaded += chunk.len() as u64;
        if last_emit.elapsed() >= Duration::from_millis(120) {
            last_emit = Instant::now();
            let _ = app.emit("gl-update-progress", Progress { downloaded, total });
        }
    }
    file.flush().map_err(|e| e.to_string())?;
    drop(file);
    let _ = app.emit("gl-update-progress", Progress { downloaded, total });

    if let Err(e) = verify_download(&part, info.size, info.sha256.as_deref()) {
        let _ = std::fs::remove_file(&part);
        return Err(e);
    }
    let _ = std::fs::remove_file(&dest);
    std::fs::rename(&part, &dest).map_err(|e| e.to_string())?;
    *state.downloaded.lock().unwrap() = Some((info, dest.clone()));
    Ok(dest.display().to_string())
}

fn open_folder(path: &Path) {
    let _ = tauri_plugin_opener::open_path(path, None::<&str>);
}

#[cfg(target_os = "windows")]
fn install_windows(download: &Path) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let dir = exe.parent().ok_or("No install folder")?.to_path_buf();
    let staging = dir.join(STAGING_DIR);
    let _ = std::fs::remove_dir_all(&staging);
    let new_exe = extract_one(download, &staging, |n| n.to_ascii_lowercase().ends_with(".exe"))?;
    let old = exe.with_extension("exe.old");
    let _ = std::fs::remove_file(&old);
    std::fs::rename(&exe, &old).map_err(|e| format!("Could not move the running app aside: {e}"))?;
    if let Err(e) = std::fs::rename(&new_exe, &exe) {
        let _ = std::fs::rename(&old, &exe);
        return Err(format!("Could not put the new app in place: {e}"));
    }
    let _ = std::fs::remove_dir_all(&staging);
    Ok(exe)
}

#[cfg(target_os = "linux")]
fn install_linux(download: &Path) -> Result<PathBuf, String> {
    use std::os::unix::fs::PermissionsExt;
    let appimage = std::env::var_os("APPIMAGE")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .ok_or("Not running from an AppImage")?;
    let dir = appimage.parent().ok_or("No install folder")?.to_path_buf();
    let staging = dir.join(STAGING_DIR);
    let _ = std::fs::remove_dir_all(&staging);
    let new_image = extract_one(download, &staging, |n| n.to_ascii_lowercase().ends_with(".appimage"))?;
    std::fs::set_permissions(&new_image, std::fs::Permissions::from_mode(0o755))
        .map_err(|e| e.to_string())?;
    std::fs::rename(&new_image, &appimage).map_err(|e| format!("Could not replace the AppImage: {e}"))?;
    let _ = std::fs::remove_dir_all(&staging);
    Ok(appimage)
}

#[cfg(target_os = "windows")]
fn install_in_place(download: &Path) -> Result<PathBuf, String> {
    install_windows(download)
}

#[cfg(target_os = "linux")]
fn install_in_place(download: &Path) -> Result<PathBuf, String> {
    install_linux(download)
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn install_in_place(_download: &Path) -> Result<PathBuf, String> {
    Err("This platform installs updates by hand".into())
}

#[tauri::command]
pub fn install_update(state: tauri::State<'_, UpdaterState>) -> Result<InstallOutcome, String> {
    let Some((info, download)) = state.downloaded.lock().unwrap().clone() else {
        return Err("Download the update first".into());
    };
    let platform = check_update(&info)?;
    if !download.is_file() {
        return Err("The downloaded update is gone; download it again".into());
    }
    if platform == Platform::Macos {
        tauri_plugin_opener::open_path(&download, None::<&str>).map_err(|e| e.to_string())?;
        return Ok(InstallOutcome {
            action: "opened",
            message: "The disk image is open: drag Glossarion Rust onto Applications, replace the old copy, then reopen it.".into(),
        });
    }
    match install_in_place(&download) {
        Ok(path) => {
            *state.restart_target.lock().unwrap() = Some(path);
            Ok(InstallOutcome {
                action: "restart",
                message: format!("Glossarion Rust {} is installed. Restart to use it.", info.version),
            })
        }
        Err(e) => {
            // Couldn't swap in place (e.g. a read-only folder): unpack next to the download and
            // open that folder so the user can replace the app by hand.
            let folder = download.parent().map(Path::to_path_buf).unwrap_or_default();
            let out = folder.join(STAGING_DIR);
            let wanted = if platform == Platform::Windows { ".exe" } else { ".appimage" };
            let _ = std::fs::remove_dir_all(&out);
            let _ = extract_one(&download, &out, |n| n.to_ascii_lowercase().ends_with(wanted));
            open_folder(if out.is_dir() { &out } else { &folder });
            Ok(InstallOutcome {
                action: "opened",
                message: format!(
                    "{e}. The new version's folder is open: close Glossarion Rust and replace it with the file there."
                ),
            })
        }
    }
}
#[tauri::command]
pub fn restart_after_update(app: AppHandle, state: tauri::State<'_, UpdaterState>) -> Result<(), String> {
    let target = state
        .restart_target
        .lock()
        .unwrap()
        .clone()
        .ok_or("Nothing to restart into")?;
    std::process::Command::new(&target)
        .current_dir(target.parent().unwrap_or(Path::new(".")))
        .spawn()
        .map_err(|e| format!("Could not start the new version: {e}"))?;
    app.exit(0);
    Ok(())
}

/// Remove what a previous update left behind (the old exe, the staging folder).
pub fn cleanup_previous_update() {
    let Ok(exe) = std::env::current_exe() else { return };
    if let Some(dir) = exe.parent() {
        let _ = std::fs::remove_dir_all(dir.join(STAGING_DIR));
    }
    if cfg!(target_os = "windows") {
        let _ = std::fs::remove_file(exe.with_extension("exe.old"));
    }
}
