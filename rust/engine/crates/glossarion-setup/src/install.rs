//! The install itself: release -> checked download -> extract -> packages -> shortcuts -> record.
//!
//! * Downloads are the engine's `manga_deps::download_verified` (a `.part` file that resumes with an HTTP
//!   range request, final name only after size and SHA-256 match). A dropped connection is retried here,
//!   each retry resuming where the last one stopped.
//! * PySide6 packages: the installed app installs its own packages (`--package-install ids
//!   --package-manifest <release manifest> --package-out <json>`), so no Python logic is copied here. With
//!   `GLOSSARION_PACKAGE_PROGRESS=1` it prints `GLOSSARION_PROGRESS {json}` lines on stderr, shown as the
//!   progress.
//! * Rust packages: `glossarion_translator::packages` into the app's data folder.
//! * A failed or cancelled first install leaves nothing behind (the folder it created is removed);
//!   downloaded files stay so the next run resumes.

use crate::catalog::{manifest_asset_name, Manifest, PYSIDE_TARGET};
use crate::plan::{default_manga_settings, resolve_selection, PackageList};
use crate::record::{self, InstallRecord};
use crate::os::{Os, Target};
use crate::release::{self, Feed, VerifiedAsset};
use crate::{shortcuts, AppId};
use anyhow::{anyhow, Result};
use glossarion_translator::manga_deps::{download_client, download_verified};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// Where the installer reads from and writes to. Everything but `feed`/`tag` has a real default; tests
/// point them into a temp folder.
#[derive(Clone, Debug)]
pub struct Env {
    pub feed: Feed,
    pub tag: Option<String>,
    /// The system the apps are installed for (its release files, folders and shortcuts)
    pub target: Target,
    /// Downloaded files wait here (and resume after a cancel): `<base>/.downloads`
    pub work_dir: PathBuf,
    /// Rust: the app's data folder (`%APPDATA%\io.glossarion.rust`, `GLOSSARION_DATA_DIR` replaces it)
    pub rust_data_dir: PathBuf,
    pub desktop_dir: Option<PathBuf>,
    /// The Start menu folder (Windows) or the application-menu folder (Linux); none on macOS
    pub start_menu_dir: Option<PathBuf>,
    /// The installer's own file (`os::running_setup_file`), copied into the install folder for the Uninstall
    /// entry
    pub self_exe: Option<PathBuf>,
    /// Wait between download retries
    pub retry_delay: Duration,
    pub retries: u32,
}

impl Env {
    pub fn new(feed: Feed, tag: Option<String>, base: &Path) -> Env {
        let target = Target::current();
        Env {
            feed,
            tag,
            target,
            work_dir: base.join(".downloads"),
            rust_data_dir: rust_data_dir(),
            desktop_dir: shortcuts::desktop_dir(),
            start_menu_dir: shortcuts::start_menu_dir(),
            self_exe: crate::os::running_setup_file(target.os),
            retry_delay: Duration::from_secs(2),
            retries: 6,
        }
    }
}

/// The Rust app's data folder: Tauri's `app_data_dir()` for `io.glossarion.rust`.
pub fn rust_data_dir() -> PathBuf {
    std::env::var("GLOSSARION_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("io.glossarion.rust"))
}

#[derive(Clone, Debug)]
pub struct InstallRequest {
    pub app: AppId,
    pub folder: PathBuf,
    /// Package ids ticked (the app excluded); [`resolve_selection`] adds what they need
    pub packages: Vec<String>,
    pub desktop_shortcut: bool,
    pub start_menu_shortcut: bool,
    /// Change packages: no app download, only the package install / removal of an existing install
    pub packages_only: bool,
}

/// One progress report for the screen. `stage`: `release`, `download`, `verify`, `extract`, `packages`,
/// `shortcuts`, `done`. `step` / `steps` number the stages of this run (the bar of the whole install).
#[derive(Clone, Debug, Default, Serialize)]
pub struct Progress {
    pub stage: String,
    pub step: u32,
    pub steps: u32,
    pub title: String,
    pub file: String,
    pub done: u64,
    pub total: u64,
    /// bytes per second over the last seconds (0 when unknown)
    pub speed: f64,
    pub note: String,
    /// a download was cut and is being retried
    pub retrying: bool,
}

pub type Reporter = Arc<dyn Fn(Progress) + Send + Sync>;

#[derive(Clone, Debug, Serialize)]
pub struct InstallDone {
    pub app: AppId,
    pub folder: String,
    pub exe: String,
    pub version: String,
    pub tag: String,
    pub packages: Vec<String>,
    pub shortcuts: Vec<String>,
    /// plain sentences: what could not be done without stopping the install
    pub warnings: Vec<String>,
    pub restart_note: String,
}

/// A release resolved for the screens: the verified app file and (PySide6) its package manifest.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub tag: String,
    pub version: String,
    pub app_file: VerifiedAsset,
    pub manifest_file: Option<VerifiedAsset>,
}

/// Look up the release and verify the metadata of `app`'s file (and PySide6's package list).
pub async fn resolve(client: &reqwest::Client, env: &Env, app: AppId) -> Result<Resolved, String> {
    let releases = release::fetch_releases(client, &env.feed).await?;
    resolve_from(client, env, &releases, app).await
}

/// [`resolve`] over a release list fetched once (the app picker resolves all three apps from one request).
pub async fn resolve_from(
    client: &reqwest::Client,
    env: &Env,
    releases: &[glossarion_update::GhRelease],
    app: AppId,
) -> Result<Resolved, String> {
    if let Some(why) = release::unavailable_reason(app, env.target) {
        return Err(why);
    }
    let rel = release::pick_release(releases, env.tag.as_deref(), env.target).ok_or_else(|| match &env.tag {
        Some(t) => format!("Release {t} was not found."),
        None => "No Glossarion release was found.".to_string(),
    })?;
    let asset = release::app_asset(rel, app, env.target)
        .ok_or_else(|| format!("{} {} has no {} download for {}.", rel.tag_name, "release", app.title(), env.target.os.title()))?;
    let app_file = release::resolve_asset(client, &env.feed, rel, &asset.name).await?;
    let manifest_file = if app == AppId::Pyside6 {
        let name = manifest_asset_name(PYSIDE_TARGET);
        if rel.assets.iter().any(|a| a.name == name) {
            Some(release::resolve_asset(client, &env.feed, rel, &name).await?)
        } else {
            None
        }
    } else {
        None
    };
    let version = rel.tag_name.trim().trim_start_matches(['v', 'V']).to_string();
    Ok(Resolved { tag: rel.tag_name.clone(), version, app_file, manifest_file })
}

/// Download a small verified file (the package manifest) and parse it.
pub async fn fetch_manifest(env: &Env, file: &VerifiedAsset) -> Result<Manifest, String> {
    let dest = env.work_dir.join(&file.name);
    let cancel = CancellationToken::new();
    fetch_file(env, file, &dest, &cancel, &mut |_| {}).await.map_err(|e| e.to_string())?;
    let text = std::fs::read_to_string(&dest).map_err(|e| e.to_string())?;
    Manifest::parse(&text, PYSIDE_TARGET)
}

/// Download `file` to `dest` (verified), retrying a dropped connection with the partial file kept.
async fn fetch_file(
    env: &Env,
    file: &VerifiedAsset,
    dest: &Path,
    cancel: &CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
) -> Result<()> {
    if !env.feed.allows(&file.url) {
        return Err(anyhow!("The download address is not a Glossarion release address."));
    }
    let client = download_client();
    let mut attempt = 0;
    loop {
        match download_verified(&client, &file.url, dest, Some(file.size), Some(&file.sha256), cancel, on_bytes).await {
            Ok(()) => return Ok(()),
            Err(e) => {
                if cancel.is_cancelled() {
                    return Err(anyhow!("Cancelled"));
                }
                let text = e.to_string();
                // a failed checksum is not a connection problem: retrying the same bytes cannot help
                let retryable = !text.contains("SHA-256 check") && !text.starts_with("HTTP 4");
                attempt += 1;
                if !retryable || attempt > env.retries {
                    return Err(e);
                }
                tokio::select! {
                    _ = tokio::time::sleep(env.retry_delay) => {}
                    _ = cancel.cancelled() => return Err(anyhow!("Cancelled")),
                }
            }
        }
    }
}

/// Speed over a sliding window of the last ~3 seconds.
struct SpeedMeter {
    samples: std::collections::VecDeque<(Instant, u64)>,
}

impl SpeedMeter {
    fn new() -> Self {
        SpeedMeter { samples: Default::default() }
    }
    fn add(&mut self, done: u64) -> f64 {
        let now = Instant::now();
        self.samples.push_back((now, done));
        while self.samples.len() > 2 && now.duration_since(self.samples[0].0) > Duration::from_secs(3) {
            self.samples.pop_front();
        }
        let (t0, b0) = self.samples[0];
        let dt = now.duration_since(t0).as_secs_f64();
        if dt >= 0.25 && done >= b0 {
            (done - b0) as f64 / dt
        } else {
            0.0
        }
    }
}

fn friendly_io(err: String) -> String {
    if err.contains("os error 32") || err.contains("os error 5") || err.to_lowercase().contains("being used") {
        format!("{err}. Close Glossarion and try again.")
    } else {
        err
    }
}

/// Whether a top-level entry of an install folder is the app on `os` (by name only, so it is checked on any
/// system): Windows a `.exe`, macOS a `.app` folder, Linux an `.AppImage` or an extension-less Glossarion
/// binary (the Flet build's `glossarion`). Setup's own copy and uninstallers never count.
pub fn is_app_entry(name: &str, is_dir: bool, os: Os) -> bool {
    let l = name.to_ascii_lowercase();
    if l.starts_with("unins") || l.starts_with("uninstall") || l.starts_with("glossarion_setup") {
        return false;
    }
    match os {
        Os::Windows => !is_dir && l.ends_with(".exe"),
        Os::Macos => is_dir && l.ends_with(".app"),
        Os::Linux => !is_dir && (l.ends_with(".appimage") || (!l.contains('.') && l.contains("glossarion"))),
    }
}

/// The app in the install folder ([`is_app_entry`]), relative to it; Glossarion's own name first.
pub fn find_app_exe(folder: &Path, app: AppId, os: Os) -> Option<String> {
    let mut exes: Vec<String> = std::fs::read_dir(folder)
        .ok()?
        .flatten()
        .filter_map(|e| {
            let t = e.file_type().ok()?;
            let name = e.file_name().to_string_lossy().into_owned();
            is_app_entry(&name, t.is_dir(), os).then_some(name)
        })
        .collect();
    exes.sort();
    let want = match app {
        AppId::Rust => "glossarion-rust",
        _ => "glossarion",
    };
    exes.iter()
        .find(|n| n.to_ascii_lowercase().starts_with(want))
        .or_else(|| exes.iter().find(|n| n.to_ascii_lowercase().contains("glossarion")))
        .or_else(|| exes.first())
        .cloned()
}

/// The installed app's exe, relative to the folder. The record's name, unless that file is gone: the PySide6
/// app updates itself from the Update Manager and its exe name carries the version, so the file found in the
/// folder is the real one. (On macOS the "exe" is the `.app` folder.)
pub fn installed_exe(folder: &Path, app: AppId, recorded: &str, os: Os) -> String {
    if !recorded.is_empty() && folder.join(recorded).exists() {
        return recorded.to_string();
    }
    find_app_exe(folder, app, os).unwrap_or_else(|| recorded.to_string())
}

/// macOS: copy the `.app` out of a verified dmg into `folder` (`hdiutil attach` read-only, `ditto`,
/// `hdiutil detach`), replacing an earlier copy of the same name. Setup checked the dmg's size and SHA-256
/// itself, so the quarantine flag is removed from the dmg and from the copied app (and from nothing else):
/// the apps are not notarized, and Gatekeeper would otherwise refuse to open them. Returns the `.app` name.
#[cfg(target_os = "macos")]
fn install_dmg(dmg: &Path, folder: &Path) -> Result<String, String> {
    use std::process::Command;
    let _ = Command::new("xattr").args(["-d", "com.apple.quarantine"]).arg(dmg).output();
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mnt = std::env::temp_dir().join(format!("glossarion-setup-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&mnt).map_err(|e| e.to_string())?;
    let out = Command::new("hdiutil")
        .args(["attach", "-nobrowse", "-readonly", "-noautoopen", "-mountpoint"])
        .arg(&mnt)
        .arg(dmg)
        .output()
        .map_err(|e| format!("Could not start hdiutil: {e}"))?;
    if !out.status.success() {
        let _ = std::fs::remove_dir(&mnt);
        return Err(format!("Could not open the disk image: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    let copied = (|| {
        let mut apps: Vec<String> = std::fs::read_dir(&mnt)
            .map_err(|e| e.to_string())?
            .flatten()
            .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| is_app_entry(n, true, Os::Macos))
            .collect();
        apps.sort();
        let name = apps
            .iter()
            .find(|n| n.to_ascii_lowercase().contains("glossarion"))
            .or_else(|| apps.first())
            .cloned()
            .ok_or("The disk image has no app in it.")?;
        let dest = folder.join(&name);
        if dest.exists() {
            std::fs::remove_dir_all(&dest).map_err(|e| friendly_io(format!("{}: {e}", dest.display())))?;
        }
        let out = Command::new("ditto").arg(mnt.join(&name)).arg(&dest).output().map_err(|e| format!("Could not start ditto: {e}"))?;
        if !out.status.success() {
            return Err(format!("Could not copy {name}: {}", String::from_utf8_lossy(&out.stderr).trim()));
        }
        let _ = Command::new("xattr").args(["-dr", "com.apple.quarantine"]).arg(&dest).output();
        Ok(name)
    })();
    let detached = Command::new("hdiutil").arg("detach").arg(&mnt).output().map(|o| o.status.success()).unwrap_or(false);
    if !detached {
        let _ = Command::new("hdiutil").args(["detach", "-force"]).arg(&mnt).output();
    }
    let _ = std::fs::remove_dir(&mnt);
    copied
}

#[cfg(not(target_os = "macos"))]
fn install_dmg(_dmg: &Path, _folder: &Path) -> Result<String, String> {
    Err("A macOS disk image (.dmg) can only be installed on macOS.".into())
}

struct Steps {
    n: u32,
    of: u32,
    report: Reporter,
}

impl Steps {
    fn emit(&mut self, stage: &str, title: &str, p: impl FnOnce(&mut Progress)) {
        let mut pr = Progress { stage: stage.into(), step: self.n, steps: self.of, title: title.into(), ..Default::default() };
        p(&mut pr);
        (self.report)(pr);
    }
    fn next(&mut self) {
        self.n += 1;
    }
}

/// Run the whole install. `Err` carries the text for the screen ("Cancelled" after a cancel).
pub async fn run_install(env: &Env, req: &InstallRequest, report: Reporter, cancel: CancellationToken) -> Result<InstallDone, String> {
    let existed_before = req.folder.join(record::RECORD_FILE).is_file()
        || std::fs::read_dir(&req.folder).map(|mut d| d.next().is_some()).unwrap_or(false);
    let result = run_install_inner(env, req, report, &cancel).await;
    if result.is_err() && !existed_before {
        // a first install that stopped leaves nothing in the folder
        let _ = std::fs::remove_dir_all(&req.folder);
    }
    result
}

async fn run_install_inner(env: &Env, req: &InstallRequest, report: Reporter, cancel: &CancellationToken) -> Result<InstallDone, String> {
    let wants_packages = !req.packages.is_empty() && req.app != AppId::Flet;
    let existing = record::read_record(&req.folder);
    // Change packages: the installed version's own release, no app download
    let env_owned;
    let env = if req.packages_only {
        let rec = existing.as_ref().ok_or("Nothing is installed in that folder yet.")?;
        let mut e = env.clone();
        e.tag = Some(rec.tag.clone());
        env_owned = e;
        &env_owned
    } else {
        env
    };
    // release, download, extract, packages (if any), shortcuts, finish
    let of = if req.packages_only { 3 } else if wants_packages { 5 } else { 4 };
    let mut steps = Steps { n: 1, of, report };
    let api = release::api_client();
    steps.emit("release", "Looking up the release", |_| {});
    let resolved = resolve(&api, env, req.app).await?;
    if cancel.is_cancelled() {
        return Err("Cancelled".into());
    }

    // the package list this release offers (also the sizes the screen showed)
    let (list, manifest_path) = package_list_for(env, req.app, &resolved).await?;
    let selection = resolve_selection(&list, &req.packages);
    let mut warnings: Vec<String> = Vec::new();
    for n in &selection.notes {
        warnings.push(n.clone());
    }
    if wants_packages && !selection.ids.is_empty() && req.app == AppId::Pyside6 && manifest_path.is_none() {
        return Err("This release has no package list for the PySide6 app, so packages cannot be installed from here.".into());
    }

    // 1. download the app
    std::fs::create_dir_all(&env.work_dir).map_err(|e| e.to_string())?;
    let zip = env.work_dir.join(&resolved.app_file.name);
    let title = format!("Downloading Glossarion ({})", req.app.title());
    if !req.packages_only {
        steps.next();
        let mut meter = SpeedMeter::new();
        let report = steps.report.clone();
        let (n, of) = (steps.n, steps.of);
        let (name, total, t) = (resolved.app_file.name.clone(), resolved.app_file.size, title.clone());
        let mut on_bytes = move |done: u64| {
            report(Progress {
                stage: "download".into(),
                step: n,
                steps: of,
                title: t.clone(),
                file: name.clone(),
                done,
                total,
                speed: meter.add(done),
                ..Default::default()
            })
        };
        fetch_file(env, &resolved.app_file, &zip, cancel, &mut on_bytes).await.map_err(|e| e.to_string())?;
        steps.emit("verify", "Checked the download", |p| {
            p.file = resolved.app_file.name.clone();
            p.done = resolved.app_file.size;
            p.total = resolved.app_file.size;
        });
    }

    // 2. extract (a zip) or copy the app out of the disk image (a macOS dmg)
    let os = env.target.os;
    let is_dmg = resolved.app_file.name.to_ascii_lowercase().ends_with(".dmg");
    if !req.packages_only && is_dmg {
        steps.next();
        std::fs::create_dir_all(&req.folder).map_err(|e| friendly_io(e.to_string()))?;
        steps.emit("extract", "Copying the app", |p| p.note = "Opening the disk image".into());
        let (dmg, folder2) = (zip.clone(), req.folder.clone());
        tokio::task::spawn_blocking(move || install_dmg(&dmg, &folder2))
            .await
            .map_err(|e| format!("Copying stopped: {e}"))??;
        steps.emit("extract", "Copying the app", |p| {
            p.done = 1;
            p.total = 1;
        });
    } else if !req.packages_only {
        steps.next();
        std::fs::create_dir_all(&req.folder).map_err(|e| friendly_io(e.to_string()))?;
        let (zip2, folder2) = (zip.clone(), req.folder.clone());
        let report = steps.report.clone();
        let (n, of) = (steps.n, steps.of);
        let flag = cancel.clone();
        let handle = tokio::task::spawn_blocking(move || {
            let mut last = Instant::now() - Duration::from_secs(1);
            glossarion_update::extract_all(
                &zip2,
                &folder2,
                &mut |done, total| {
                    if done == total || last.elapsed() > Duration::from_millis(120) {
                        last = Instant::now();
                        report(Progress {
                            stage: "extract".into(),
                            step: n,
                            steps: of,
                            title: "Unpacking".into(),
                            done: done as u64,
                            total: total as u64,
                            note: format!("{done} of {total} files"),
                            ..Default::default()
                        });
                    }
                },
                &|| flag.is_cancelled(),
            )
        });
        handle
            .await
            .map_err(|e| format!("Unpacking stopped: {e}"))?
            .map_err(friendly_io)?;
    }
    let exe_rel = match (&existing, req.packages_only) {
        (Some(rec), true) => installed_exe(&req.folder, rec.app, &rec.exe, os),
        _ => find_app_exe(&req.folder, req.app, os).ok_or("The download has no Glossarion program in it.")?,
    };
    let exe = req.folder.join(&exe_rel);
    // Linux: the app must be executable (the zips keep the mode; an AppImage placed by hand may not)
    #[cfg(unix)]
    if os == Os::Linux && exe.is_file() {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(&exe) {
            let mode = meta.permissions().mode();
            if mode & 0o111 != 0o111 {
                let _ = std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(mode | 0o755));
            }
        }
    }

    // 3. packages: the ticked ones go in; in Change packages, the unticked ones that were installed go out
    let mut installed_packages: Vec<String> = Vec::new();
    let mut restart_note = String::new();
    let previously: Vec<String> = existing.as_ref().map(|r| r.packages.clone()).unwrap_or_default();
    let removing: Vec<String> = if req.packages_only {
        previously.iter().filter(|p| !selection.ids.contains(p) && !req.packages.contains(p)).cloned().collect()
    } else {
        Vec::new()
    };
    let to_add: Vec<String> = selection.ids.iter().filter(|i| !(req.packages_only && previously.contains(i))).cloned().collect();
    if (wants_packages && !to_add.is_empty()) || !removing.is_empty() {
        steps.next();
        match req.app {
            AppId::Pyside6 => {
                if !removing.is_empty() {
                    run_app_package_command(&exe, &req.folder, "--package-remove", &removing, None, &steps, cancel).await?;
                }
                if !to_add.is_empty() {
                    let manifest = manifest_path.as_ref().expect("checked above");
                    restart_note = install_pyside_packages(&exe, &req.folder, manifest, &to_add, &steps, cancel).await?;
                }
            }
            AppId::Rust => {
                if !removing.is_empty() {
                    remove_rust_packages(env, &removing)?;
                }
                if !to_add.is_empty() {
                    install_rust_packages(env, &to_add, &steps, cancel).await?;
                }
            }
            AppId::Flet => {}
        }
    }
    if req.packages_only {
        installed_packages = previously.iter().filter(|p| !removing.contains(p)).cloned().collect();
        for id in &to_add {
            if !installed_packages.contains(id) {
                installed_packages.push(id.clone());
            }
        }
    } else if wants_packages {
        installed_packages = selection.ids.clone();
    }
    if cancel.is_cancelled() {
        return Err("Cancelled".into());
    }

    // 4. shortcuts and the Uninstall copy (Change packages keeps the ones it made)
    // (macOS: none; the app is in the user's Applications folder)
    let mut made: Vec<String> = Vec::new();
    let setup_copy = crate::os::setup_copy_name(os).map(|n| req.folder.join(n));
    let mut have_copy = false;
    let mut icon: Option<PathBuf> = None;
    if req.packages_only {
        made = existing.as_ref().map(|r| r.shortcuts.clone()).unwrap_or_default();
    } else {
        steps.next();
        steps.emit("shortcuts", "Making shortcuts", |_| {});
        have_copy = match (&env.self_exe, &setup_copy) {
            (Some(me), Some(copy)) if me.is_file() => std::fs::copy(me, copy).is_ok(),
            _ => false,
        };
        if os == Os::Linux {
            let path = req.folder.join(shortcuts::LINUX_ICON_NAME);
            icon = std::fs::write(&path, shortcuts::LINUX_ICON).is_ok().then_some(path);
        }
    }
    let app_name = format!("Glossarion ({})", req.app.title());
    let mut make = |dir: &Path, uninstall: bool| {
        let file = shortcuts::shortcut_path(dir, os, req.app, uninstall);
        let (target, args, name, description) = if uninstall {
            let copy = setup_copy.as_deref().expect("an Uninstall entry needs the Setup copy");
            (copy, vec!["--uninstall".to_string(), req.folder.display().to_string()], format!("Uninstall {app_name}"), "Uninstall Glossarion")
        } else {
            (exe.as_path(), Vec::new(), app_name.clone(), "Glossarion")
        };
        let s = shortcuts::Shortcut { os, file: &file, target, args: &args, work_dir: &req.folder, name: &name, description, icon: icon.as_deref() };
        match shortcuts::create(&s) {
            Ok(()) => made.push(file.display().to_string()),
            Err(e) => warnings.push(e),
        }
    };
    if os != Os::Macos && !req.packages_only {
        if req.desktop_shortcut {
            if let Some(dir) = &env.desktop_dir {
                make(dir, false);
            }
        }
        if req.start_menu_shortcut {
            if let Some(dir) = &env.start_menu_dir {
                make(dir, false);
                if have_copy {
                    make(dir, true);
                }
            }
        }
    }

    // the record, last: its presence means the install finished
    let rec = InstallRecord {
        schema_version: 1,
        app: req.app,
        version: resolved.version.clone(),
        tag: resolved.tag.clone(),
        asset: resolved.app_file.name.clone(),
        exe: exe_rel.clone(),
        packages: installed_packages.clone(),
        shortcuts: made.clone(),
        rust_data_dir: (req.app == AppId::Rust).then(|| env.rust_data_dir.display().to_string()),
        installed_at: chrono::Utc::now().to_rfc3339(),
    };
    record::write_record(&req.folder, &rec)?;
    // the downloads (zip, manifest) are not needed any more; a cancel or failure keeps them so a retry resumes
    let _ = std::fs::remove_dir_all(&env.work_dir);
    steps.emit("done", "Done", |_| {});
    Ok(InstallDone {
        app: req.app,
        folder: req.folder.display().to_string(),
        exe: exe.display().to_string(),
        version: resolved.version,
        tag: resolved.tag,
        packages: installed_packages,
        shortcuts: made,
        warnings,
        restart_note,
    })
}

/// The package list of `app` for the release, and (PySide6) the downloaded manifest's path.
pub async fn package_list_for(
    env: &Env,
    app: AppId,
    resolved: &Resolved,
) -> Result<(PackageList, Option<PathBuf>), String> {
    let size = resolved.app_file.size;
    Ok(match app {
        AppId::Flet => (crate::plan::flet_list(size), None),
        AppId::Rust => (crate::plan::rust_list(size, &env.rust_data_dir), None),
        AppId::Pyside6 => match &resolved.manifest_file {
            Some(file) => {
                let manifest = fetch_manifest(env, file).await?;
                let list = crate::plan::pyside_list(size, &manifest, crate::plan::gpu_name().as_deref());
                (list, Some(env.work_dir.join(&file.name)))
            }
            // no package list in this release: the app alone
            None => (crate::plan::pyside_list(size, &Manifest::default(), None), None),
        },
    })
}

#[derive(Debug, serde::Deserialize)]
struct AppProgress {
    #[serde(default)]
    package_id: String,
    #[serde(default)]
    phase: String,
    #[serde(default)]
    filename: String,
    #[serde(default)]
    done_bytes: u64,
    #[serde(default)]
    total_bytes: u64,
    #[serde(default)]
    bytes_per_sec: f64,
    #[serde(default)]
    index: u32,
    #[serde(default)]
    count: u32,
}

/// `<exe> --package-install ids --package-manifest M --package-out O`, the app's own package install.
async fn install_pyside_packages(
    exe: &Path,
    folder: &Path,
    manifest: &Path,
    ids: &[String],
    steps: &Steps,
    cancel: &CancellationToken,
) -> Result<String, String> {
    run_app_package_command(exe, folder, "--package-install", ids, Some(manifest), steps, cancel).await
}

/// Run the installed app's package command (`--package-install` / `--package-remove`) and pass its progress
/// on; the app's own error text is the error.
async fn run_app_package_command(
    exe: &Path,
    folder: &Path,
    flag: &str,
    ids: &[String],
    manifest: Option<&Path>,
    steps: &Steps,
    cancel: &CancellationToken,
) -> Result<String, String> {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let out = folder.join(".package_install_result.json");
    let _ = std::fs::remove_file(&out);
    let mut cmd = tokio::process::Command::new(exe);
    cmd.arg(flag).args(ids);
    if let Some(m) = manifest {
        cmd.arg("--package-manifest").arg(m);
    }
    cmd.arg("--package-out")
        .arg(&out)
        .env("GLOSSARION_PACKAGE_PROGRESS", "1")
        .current_dir(folder)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let mut child = cmd.spawn().map_err(|e| format!("Could not start Glossarion to install the packages: {e}"))?;
    let stderr = child.stderr.take().ok_or("no output from the package install")?;
    let mut lines = BufReader::new(stderr).lines();
    let (n, of) = (steps.n, steps.of);
    let report = steps.report.clone();
    let mut tail: Vec<String> = Vec::new();
    let status = loop {
        tokio::select! {
            _ = cancel.cancelled() => {
                let _ = child.kill().await;
                return Err("Cancelled".into());
            }
            line = lines.next_line() => match line {
                Ok(Some(l)) => {
                    if let Some(json) = l.strip_prefix("GLOSSARION_PROGRESS ") {
                        if let Ok(p) = serde_json::from_str::<AppProgress>(json) {
                            let title = crate::catalog::python_catalog()
                                .into_iter()
                                .find(|e| e.id == p.package_id)
                                .map(|e| e.title)
                                .unwrap_or(p.package_id.clone());
                            report(Progress {
                                stage: "packages".into(), step: n, steps: of,
                                title: format!("Installing {title}"),
                                file: p.filename.clone(),
                                done: p.done_bytes, total: p.total_bytes, speed: p.bytes_per_sec,
                                note: match p.phase.as_str() {
                                    "unpack" => "Unpacking".to_string(),
                                    "verify" => "Checking".to_string(),
                                    "done" => "Done".to_string(),
                                    _ if p.count > 0 => format!("File {} of {}", p.index, p.count),
                                    _ => String::new(),
                                },
                                ..Default::default()
                            });
                        }
                    } else if !l.trim().is_empty() {
                        tail.push(l);
                        if tail.len() > 8 { tail.remove(0); }
                    }
                }
                Ok(None) => break child.wait().await.map_err(|e| e.to_string())?,
                Err(e) => return Err(e.to_string()),
            }
        }
    };
    let result: serde_json::Value = std::fs::read_to_string(&out)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(serde_json::Value::Null);
    let _ = std::fs::remove_file(&out);
    if !status.success() {
        let why = result.get("error").and_then(|e| e.as_str()).map(String::from).unwrap_or_else(|| tail.join(" "));
        return Err(if why.is_empty() { "The package install stopped.".to_string() } else { why });
    }
    Ok(if result.get("restart_required").and_then(|r| r.as_bool()).unwrap_or(false) {
        "Restart Glossarion to finish.".to_string()
    } else {
        String::new()
    })
}

/// Rust: the engine's own package installs into the app's data folder, one after the other (GPU first).
async fn install_rust_packages(env: &Env, ids: &[String], steps: &Steps, cancel: &CancellationToken) -> Result<(), String> {
    use glossarion_translator::packages;
    let data_dir = env.rust_data_dir.clone();
    std::fs::create_dir_all(&data_dir).map_err(|e| e.to_string())?;
    let settings = default_manga_settings();
    for id in ids {
        if cancel.is_cancelled() {
            packages::cancel(&data_dir, id).ok();
            return Err("Cancelled".into());
        }
        packages::install(&data_dir, &settings, id)?;
        let mut meter = SpeedMeter::new();
        loop {
            let st = packages::status(&data_dir, &settings, id)?;
            let p = st.progress;
            (steps.report)(Progress {
                stage: "packages".into(),
                step: steps.n,
                steps: steps.of,
                title: format!("Installing {}", st.title),
                file: p.item.clone(),
                done: p.done_bytes,
                total: p.total_bytes,
                speed: meter.add(p.done_bytes),
                note: p.phase.clone(),
                ..Default::default()
            });
            if !p.running {
                if p.cancelled {
                    return Err("Cancelled".into());
                }
                if let Some(e) = p.error {
                    return Err(e);
                }
                if st.state == packages::STATE_INSTALLED || st.state == packages::STATE_BUILT_IN || p.phase == "done" {
                    break;
                }
                // not running and nothing reported yet: the run has not started its first tick
                if p.phase.is_empty() && st.state == packages::STATE_MISSING {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    let again = packages::status(&data_dir, &settings, id)?;
                    if !again.progress.running && again.state == packages::STATE_MISSING && again.progress.phase.is_empty() {
                        return Err(format!("{} did not start.", st.title));
                    }
                    continue;
                }
                break;
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
                _ = cancel.cancelled() => {
                    packages::cancel(&data_dir, id).ok();
                    return Err("Cancelled".into());
                }
            }
        }
    }
    Ok(())
}

/// Rust: delete the packages' folders (the engine's own removal).
fn remove_rust_packages(env: &Env, ids: &[String]) -> Result<(), String> {
    let settings = default_manga_settings();
    for id in ids {
        glossarion_translator::packages::remove(&env.rust_data_dir, &settings, id)?;
    }
    Ok(())
}