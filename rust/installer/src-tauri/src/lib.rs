//! Glossarion Setup (S_Glossarion_Setup_v<ver>.exe): the window over the `glossarion-setup` crate. The
//! commands below are all the screens call; the install logic, its checks and its tests live in the crate.
//!
//! Command line (the first two are for tests, never needed by users):
//!   --feed http://127.0.0.1:PORT/   read releases.json / latest.json and the files from a local test feed
//!   --release-tag v9.15.35          install that release instead of the newest
//!   --install-base DIR              the folder the app folders go under (default %LOCALAPPDATA%\Glossarion,
//!                                   ~/Applications/Glossarion on macOS, ~/.local/share/Glossarion on Linux)
//!   --uninstall DIR                 open on the Uninstall screen for that install (the "Uninstall Glossarion"
//!                                   shortcut runs this)
//!
//! Events: `setup://progress` (a `Progress` per tick) and `setup://finished` (`Finished`).

use glossarion_setup::install::{self, Env, InstallDone, InstallRequest, Progress, Reporter, Resolved};
use glossarion_setup::os::Os;
use glossarion_setup::plan::{self, PackageList, Resolution};
use glossarion_setup::record::{self, InstallRecord, UninstallOutcome, UninstallPreview};
use glossarion_setup::release::{self, Feed};
use glossarion_setup::{format_size, AppId, GhRelease};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Default, PartialEq)]
pub struct Args {
    pub feed: Option<Feed>,
    pub tag: Option<String>,
    pub base: Option<PathBuf>,
    pub uninstall: Option<PathBuf>,
}

pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Args, String> {
    let mut out = Args::default();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (a.clone(), None),
        };
        let mut value = |name: &str| inline.clone().or_else(|| it.next()).ok_or(format!("{name} needs a value"));
        match flag.as_str() {
            "--feed" => out.feed = Some(Feed::parse(&value("--feed")?)?),
            "--release-tag" => out.tag = Some(value("--release-tag")?),
            "--install-base" => out.base = Some(PathBuf::from(value("--install-base")?)),
            "--uninstall" => out.uninstall = Some(PathBuf::from(value("--uninstall")?)),
            _ => {}
        }
    }
    Ok(out)
}

pub struct AppState {
    pub args: Args,
    pub base: PathBuf,
    pub env: Env,
    releases: tokio::sync::Mutex<Option<Vec<GhRelease>>>,
    resolved: Mutex<HashMap<AppId, Resolved>>,
    lists: Mutex<HashMap<AppId, (PackageList, Option<PathBuf>)>>,
    running: Mutex<Option<CancellationToken>>,
}

impl AppState {
    pub fn new(args: Args) -> AppState {
        let base = args
            .base
            .clone()
            .or_else(|| std::env::var("GLOSSARION_SETUP_BASE").ok().filter(|s| !s.trim().is_empty()).map(PathBuf::from))
            .unwrap_or_else(record::default_base);
        let env = Env::new(args.feed.clone().unwrap_or(Feed::Github), args.tag.clone(), &base);
        AppState {
            args,
            base,
            env,
            releases: Default::default(),
            resolved: Default::default(),
            lists: Default::default(),
            running: Default::default(),
        }
    }

    async fn releases(&self) -> Result<Vec<GhRelease>, String> {
        let mut slot = self.releases.lock().await;
        if let Some(r) = slot.as_ref() {
            return Ok(r.clone());
        }
        let list = release::fetch_releases(&release::api_client(), &self.env.feed).await?;
        *slot = Some(list.clone());
        Ok(list)
    }

    async fn resolved(&self, app: AppId) -> Result<Resolved, String> {
        if let Some(r) = self.resolved.lock().unwrap().get(&app) {
            return Ok(r.clone());
        }
        let releases = self.releases().await?;
        let r = install::resolve_from(&release::api_client(), &self.env, &releases, app).await?;
        self.resolved.lock().unwrap().insert(app, r.clone());
        Ok(r)
    }

    pub fn default_folder(&self, app: AppId) -> PathBuf {
        self.base.join(app.folder_name())
    }
}

type Shared<'a> = State<'a, Arc<AppState>>;

#[derive(Serialize)]
pub struct ExistingInstall {
    pub app: AppId,
    pub folder: String,
    pub version: String,
    pub packages: Vec<String>,
    pub exe_exists: bool,
}

#[derive(Serialize)]
pub struct SetupInfo {
    pub version: &'static str,
    pub base: String,
    pub gpu_name: Option<String>,
    pub existing: Vec<ExistingInstall>,
    /// Opened with `--uninstall DIR`
    pub uninstall_folder: Option<String>,
    /// A test feed or release tag is in use (the screens say so)
    pub test_source: bool,
    pub windows: bool,
    /// `windows`, `macos` or `linux` (the shortcut choices and folder words differ)
    pub os: Os,
}

#[tauri::command]
fn setup_info(state: Shared<'_>) -> SetupInfo {
    let existing = record::find_installs(&state.base)
        .into_iter()
        .map(|(folder, rec): (PathBuf, InstallRecord)| ExistingInstall {
            exe_exists: folder.join(install::installed_exe(&folder, rec.app, &rec.exe, state.env.target.os)).exists(),
            app: rec.app,
            folder: folder.display().to_string(),
            version: rec.version,
            packages: rec.packages,
        })
        .collect();
    SetupInfo {
        version: glossarion_setup::SETUP_VERSION,
        base: state.base.display().to_string(),
        gpu_name: plan::gpu_name(),
        existing,
        uninstall_folder: state.args.uninstall.as_ref().map(|p| p.display().to_string()),
        test_source: state.args.feed.is_some() || state.args.tag.is_some(),
        windows: cfg!(windows),
        os: state.env.target.os,
    }
}

#[derive(Serialize)]
pub struct AppChoice {
    pub id: AppId,
    pub title: &'static str,
    pub available: bool,
    /// why it cannot be installed (no file in the release, no checksum, ...)
    pub reason: String,
    pub version: String,
    pub tag: String,
    pub file: String,
    pub size: u64,
    pub size_text: String,
    pub default_folder: String,
}

/// Screen 2: the three apps with the size of each one's download in the chosen release.
#[tauri::command]
async fn list_apps(state: Shared<'_>) -> Result<Vec<AppChoice>, String> {
    let mut out = Vec::new();
    for app in AppId::ALL {
        let mut c = AppChoice {
            id: app,
            title: app.title(),
            available: false,
            reason: String::new(),
            version: String::new(),
            tag: String::new(),
            file: String::new(),
            size: 0,
            size_text: String::new(),
            default_folder: state.default_folder(app).display().to_string(),
        };
        match state.resolved(app).await {
            Ok(r) => {
                c.available = true;
                c.version = r.version;
                c.tag = r.tag;
                c.file = r.app_file.name;
                c.size = r.app_file.size;
                c.size_text = format_size(r.app_file.size);
            }
            // the release list itself failed: every app fails the same way, tell the screen once
            Err(e) if state.releases.lock().await.is_none() => return Err(e),
            Err(e) => c.reason = e,
        }
        out.push(c);
    }
    Ok(out)
}

/// Screen 3: the packages of `app` in groups, with sizes; `installed` (Change packages) ticks what is there.
#[tauri::command]
async fn list_packages(state: Shared<'_>, app: AppId, installed: Option<Vec<String>>) -> Result<PackageList, String> {
    let resolved = state.resolved(app).await?;
    let (mut list, manifest) = install::package_list_for(&state.env, app, &resolved).await?;
    state.lists.lock().unwrap().insert(app, (list.clone(), manifest));
    if let Some(ids) = installed {
        plan::mark_installed(&mut list, &ids);
    }
    Ok(list)
}

/// What a set of ticks really installs and the total download (after `list_packages` for that app).
#[tauri::command]
fn resolve_selection(state: Shared<'_>, app: AppId, chosen: Vec<String>, installed: Option<Vec<String>>) -> Result<Resolution, String> {
    let lists = state.lists.lock().unwrap();
    let (list, _) = lists.get(&app).ok_or("The package list was not loaded.")?;
    Ok(match installed {
        Some(done) => plan::resolve_change(list, &chosen, &done),
        None => plan::resolve_selection(list, &chosen),
    })
}

#[tauri::command]
fn default_folder(state: Shared<'_>, app: AppId) -> String {
    state.default_folder(app).display().to_string()
}

#[derive(Serialize)]
pub struct FolderCheck {
    pub ok: bool,
    /// `new`, `same_app` (an install of this app is there: Repair / Change), `other_app`, `not_empty`, `bad`
    pub kind: &'static str,
    pub message: String,
}

/// Is `path` a folder the app can go into (absolute, writable, empty or this app's own earlier install)?
#[tauri::command]
fn check_folder(app: AppId, path: String) -> FolderCheck {
    check_folder_for(app, Path::new(path.trim()))
}

pub fn check_folder_for(app: AppId, path: &Path) -> FolderCheck {
    let bad = |message: &str| FolderCheck { ok: false, kind: "bad", message: message.into() };
    if path.as_os_str().is_empty() || !path.is_absolute() {
        return bad(if cfg!(windows) { "Type the full path of a folder, like C:\\Glossarion." } else { "Type the full path of a folder, like /home/you/Glossarion." });
    }
    if let Some(rec) = record::read_record(path) {
        return if rec.app == app {
            FolderCheck { ok: true, kind: "same_app", message: format!("Glossarion {} {} is installed here; it will be replaced.", app.title(), rec.version) }
        } else {
            FolderCheck { ok: false, kind: "other_app", message: format!("Glossarion {} is installed here. Pick another folder.", rec.app.title()) }
        };
    }
    if path.is_file() {
        return bad("That is a file, not a folder.");
    }
    if path.is_dir() && std::fs::read_dir(path).map(|mut d| d.next().is_some()).unwrap_or(false) {
        return FolderCheck { ok: false, kind: "not_empty", message: "That folder already has files in it. Pick an empty or new folder.".into() };
    }
    // can we write there?
    let existed = path.is_dir();
    let probe = std::fs::create_dir_all(path).and_then(|_| std::fs::write(path.join(".glossarion_write_test"), b"x"));
    let _ = std::fs::remove_file(path.join(".glossarion_write_test"));
    if !existed {
        let _ = std::fs::remove_dir(path);
    }
    match probe {
        Ok(()) => FolderCheck { ok: true, kind: "new", message: String::new() },
        Err(e) => bad(&format!("Glossarion cannot write there ({e}). Pick another folder.")),
    }
}

#[derive(Deserialize)]
pub struct StartRequest {
    pub app: AppId,
    pub folder: String,
    pub packages: Vec<String>,
    #[serde(default)]
    pub desktop_shortcut: bool,
    #[serde(default)]
    pub start_menu_shortcut: bool,
    /// Change packages
    #[serde(default)]
    pub packages_only: bool,
}

#[derive(Serialize, Clone)]
pub struct Finished {
    pub ok: bool,
    pub cancelled: bool,
    pub error: Option<String>,
    pub done: Option<InstallDone>,
}

/// Start the install in the background; progress arrives as `setup://progress`, the end as `setup://finished`.
#[tauri::command]
fn start_install(app: AppHandle, state: Shared<'_>, request: StartRequest) -> Result<(), String> {
    let folder = PathBuf::from(request.folder.trim());
    if !request.packages_only {
        let check = check_folder_for(request.app, &folder);
        if !check.ok {
            return Err(check.message);
        }
    }
    let token = {
        let mut slot = state.running.lock().unwrap();
        if slot.is_some() {
            return Err("An install is already running.".into());
        }
        let t = CancellationToken::new();
        *slot = Some(t.clone());
        t
    };
    let req = InstallRequest {
        app: request.app,
        folder,
        packages: request.packages,
        desktop_shortcut: request.desktop_shortcut,
        start_menu_shortcut: request.start_menu_shortcut,
        packages_only: request.packages_only,
    };
    let shared = state.inner().clone();
    tauri::async_runtime::spawn(async move {
        let handle = app.clone();
        let report: Reporter = Arc::new(move |p: Progress| {
            let _ = handle.emit("setup://progress", p);
        });
        let result = install::run_install(&shared.env, &req, report, token.clone()).await;
        *shared.running.lock().unwrap() = None;
        let finished = match result {
            Ok(done) => Finished { ok: true, cancelled: false, error: None, done: Some(done) },
            Err(e) => Finished { ok: false, cancelled: token.is_cancelled() || e == "Cancelled", error: Some(e), done: None },
        };
        let _ = app.emit("setup://finished", finished);
    });
    Ok(())
}

#[tauri::command]
fn cancel_install(state: Shared<'_>) {
    if let Some(t) = state.running.lock().unwrap().as_ref() {
        t.cancel();
    }
}

/// Start the installed app (detached).
#[tauri::command]
fn launch_app(folder: String) -> Result<(), String> {
    let folder = PathBuf::from(folder);
    let rec = record::read_record(&folder).ok_or("Nothing is installed in that folder.")?;
    let os = glossarion_setup::os::Target::current().os;
    let exe = folder.join(install::installed_exe(&folder, rec.app, &rec.exe, os));
    // macOS: the app is a .app folder, opened through Launch Services
    let mut cmd = if os == Os::Macos {
        let mut c = std::process::Command::new("open");
        c.arg(&exe);
        c
    } else {
        std::process::Command::new(&exe)
    };
    cmd.current_dir(&folder);
    // Linux: Setup runs as an AppImage, whose start script points library and data paths into its own
    // mount; the app must not inherit them
    if os == Os::Linux {
        clean_appimage_env(&mut cmd);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP: the app outlives the installer
        cmd.creation_flags(0x0000_0208);
    }
    cmd.spawn().map(|_| ()).map_err(|e| format!("Could not start {}: {e}", exe.display()))
}

/// The AppImage variables to drop, and path lists to strip of the AppImage's mount (`$APPDIR`).
const APPIMAGE_VARS: &[&str] = &["APPDIR", "APPIMAGE", "ARGV0", "OWD", "GDK_PIXBUF_MODULE_FILE", "GDK_PIXBUF_MODULEDIR", "GIO_MODULE_DIR", "GIO_EXTRA_MODULES", "GSETTINGS_SCHEMA_DIR", "GTK_PATH", "GTK_DATA_PREFIX", "GTK_EXE_PREFIX", "GTK_IM_MODULE_FILE", "PYTHONHOME", "PYTHONPATH", "PERLLIB", "QT_PLUGIN_PATH"];

/// The value of a `:`-separated path list without the entries under `appdir` (`None`: nothing left).
pub fn strip_appdir(value: &str, appdir: &str) -> Option<String> {
    let kept: Vec<&str> = value.split(':').filter(|p| !p.is_empty() && !p.starts_with(appdir)).collect();
    (!kept.is_empty()).then(|| kept.join(":"))
}

fn clean_appimage_env(cmd: &mut std::process::Command) {
    let Some(appdir) = std::env::var("APPDIR").ok().filter(|a| a.len() > 1) else { return };
    for (key, value) in std::env::vars() {
        if APPIMAGE_VARS.contains(&key.as_str()) {
            cmd.env_remove(&key);
        } else if value.contains(&appdir) {
            match strip_appdir(&value, &appdir) {
                Some(v) => cmd.env(&key, v),
                None => cmd.env_remove(&key),
            };
        }
    }
}

#[tauri::command]
fn open_folder(folder: String) -> Result<(), String> {
    tauri_plugin_opener::open_path(&folder, None::<&str>).map_err(|e| e.to_string())
}

#[tauri::command]
fn uninstall_preview(folder: String) -> UninstallPreview {
    record::uninstall_preview(Path::new(&folder))
}

/// Remove the install (the screen asked first). The installer's own copy inside the folder goes after exit.
#[tauri::command]
fn run_uninstall(folder: String) -> Result<UninstallOutcome, String> {
    let folder = PathBuf::from(folder);
    // only Windows cannot delete a running file (macOS and Linux remove the Setup copy with the folder)
    let me = if cfg!(windows) { std::env::current_exe().ok() } else { None };
    let out = record::uninstall(&folder, me.as_deref())?;
    if let (Some(left), Some(_)) = (&out.self_exe_left, &me) {
        record::schedule_self_delete(Path::new(left), &folder);
    }
    Ok(out)
}

#[tauri::command]
fn exit_app(app: AppHandle) {
    app.exit(0);
}

pub fn run() {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Glossarion Setup: {e}");
            Args::default()
        }
    };
    let state = Arc::new(AppState::new(args));
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(state)
        .setup(|app| {
            // a smaller window for small screens is the window manager's job; nothing to set up yet
            let _ = app.get_webview_window("main");
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            setup_info,
            list_apps,
            list_packages,
            resolve_selection,
            default_folder,
            check_folder,
            start_install,
            cancel_install,
            launch_app,
            open_folder,
            uninstall_preview,
            run_uninstall,
            exit_app,
        ])
        .run(tauri::generate_context!())
        .expect("Glossarion Setup could not start");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Result<Args, String> {
        parse_args(list.iter().map(|s| s.to_string()))
    }

    #[test]
    fn the_command_line() {
        let a = args(&["--feed", "http://127.0.0.1:8123", "--release-tag=v9.15.35", "--install-base", "C:\\x", "--uninstall", "C:\\y"]).unwrap();
        assert_eq!(a.feed, Some(Feed::Local("http://127.0.0.1:8123/".into())));
        assert_eq!(a.tag.as_deref(), Some("v9.15.35"));
        assert_eq!(a.base, Some(PathBuf::from("C:\\x")));
        assert_eq!(a.uninstall, Some(PathBuf::from("C:\\y")));
        assert_eq!(args(&[]).unwrap(), Args::default());
        assert!(args(&["--feed", "https://evil.example/"]).is_err());
        assert!(args(&["--feed"]).is_err());
    }

    #[test]
    fn folders_are_checked_before_anything_is_downloaded() {
        let tmp = tempfile_dir();
        let new = tmp.join("PySide6");
        let c = check_folder_for(AppId::Pyside6, &new);
        assert!(c.ok && c.kind == "new", "{}", c.message);
        assert!(!new.exists(), "the check leaves nothing behind");
        assert_eq!(check_folder_for(AppId::Pyside6, Path::new("relative")).kind, "bad");
        std::fs::create_dir_all(&new).unwrap();
        std::fs::write(new.join("a.txt"), b"x").unwrap();
        assert_eq!(check_folder_for(AppId::Pyside6, &new).kind, "not_empty");
        std::fs::remove_file(new.join("a.txt")).unwrap();
        let rec = InstallRecord {
            schema_version: 1,
            app: AppId::Flet,
            version: "9".into(),
            tag: "v9".into(),
            asset: "a.zip".into(),
            exe: "a.exe".into(),
            packages: vec![],
            shortcuts: vec![],
            rust_data_dir: None,
            installed_at: "now".into(),
        };
        record::write_record(&new, &rec).unwrap();
        assert_eq!(check_folder_for(AppId::Pyside6, &new).kind, "other_app");
        let same = check_folder_for(AppId::Flet, &new);
        assert!(same.ok && same.kind == "same_app");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn the_launched_app_does_not_inherit_setups_appimage_paths() {
        let appdir = "/tmp/.mount_SetupAb12";
        assert_eq!(strip_appdir("/tmp/.mount_SetupAb12/usr/lib:/usr/lib", appdir).as_deref(), Some("/usr/lib"));
        assert_eq!(strip_appdir("/tmp/.mount_SetupAb12/usr/share:/usr/local/share:/usr/share", appdir).as_deref(), Some("/usr/local/share:/usr/share"));
        assert_eq!(strip_appdir("/tmp/.mount_SetupAb12/usr/lib", appdir), None);
        assert!(APPIMAGE_VARS.contains(&"APPDIR") && APPIMAGE_VARS.contains(&"APPIMAGE"));
    }

    fn tempfile_dir() -> PathBuf {
        let p = std::env::temp_dir().join(format!("glossarion-setup-test-{}-{:?}", std::process::id(), std::thread::current().id()).replace(['(', ')'], ""));
        std::fs::create_dir_all(&p).unwrap();
        p
    }
}
