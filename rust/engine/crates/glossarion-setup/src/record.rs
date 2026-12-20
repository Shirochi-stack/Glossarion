//! The install record (`glossarion_install.json` in the install folder): what was installed, so a second
//! run of the installer can offer Repair / Change packages / Uninstall, and Uninstall knows what to remove.

use crate::AppId;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const RECORD_FILE: &str = "glossarion_install.json";
/// The installer copy kept in the install folder (the "Uninstall Glossarion" shortcut runs it).
pub const SETUP_COPY: &str = "Glossarion_Setup.exe";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct InstallRecord {
    pub schema_version: u32,
    pub app: AppId,
    pub version: String,
    pub tag: String,
    pub asset: String,
    /// The app's exe, relative to the install folder
    pub exe: String,
    /// Package ids installed with it (the app excluded)
    pub packages: Vec<String>,
    /// Shortcut files the installer made (absolute paths)
    pub shortcuts: Vec<String>,
    /// Rust only: where the downloaded libraries went
    #[serde(default)]
    pub rust_data_dir: Option<String>,
    pub installed_at: String,
}

pub fn record_path(folder: &Path) -> PathBuf {
    folder.join(RECORD_FILE)
}

pub fn read_record(folder: &Path) -> Option<InstallRecord> {
    let text = std::fs::read_to_string(record_path(folder)).ok()?;
    serde_json::from_str(&text).ok().filter(|r: &InstallRecord| r.schema_version == 1)
}

pub fn write_record(folder: &Path, record: &InstallRecord) -> Result<(), String> {
    let text = serde_json::to_string_pretty(record).map_err(|e| e.to_string())?;
    let tmp = folder.join(format!("{RECORD_FILE}.tmp"));
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, record_path(folder)).map_err(|e| e.to_string())
}

/// `%LOCALAPPDATA%\Glossarion`, `~/Applications/Glossarion` (macOS) or `~/.local/share/Glossarion` (Linux): no
/// admin rights needed (`os::default_base_for`); `GLOSSARION_SETUP_BASE` and `--install-base` replace it.
pub fn default_base() -> PathBuf {
    crate::os::default_base_for(
        crate::os::Target::current().os,
        dirs::home_dir().as_deref(),
        dirs::data_local_dir().as_deref(),
        dirs::data_dir().as_deref(),
    )
}

/// The installs under `base` (`base/<App>/glossarion_install.json`).
pub fn find_installs(base: &Path) -> Vec<(PathBuf, InstallRecord)> {
    let mut found = Vec::new();
    for app in AppId::ALL {
        let folder = base.join(app.folder_name());
        if let Some(rec) = read_record(&folder) {
            found.push((folder, rec));
        }
    }
    found
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct UninstallPreview {
    pub folder: String,
    pub files: u64,
    pub bytes: u64,
    pub app: Option<AppId>,
    pub shortcuts: Vec<String>,
}

fn dir_stats(dir: &Path, files: &mut u64, bytes: &mut u64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let Ok(t) = e.file_type() else { continue };
        if t.is_dir() {
            dir_stats(&e.path(), files, bytes);
        } else {
            *files += 1;
            *bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
        }
    }
}

/// What Uninstall would remove (shown before it asks).
pub fn uninstall_preview(folder: &Path) -> UninstallPreview {
    let (mut files, mut bytes) = (0, 0);
    dir_stats(folder, &mut files, &mut bytes);
    let rec = read_record(folder);
    UninstallPreview {
        folder: folder.display().to_string(),
        files,
        bytes,
        app: rec.as_ref().map(|r| r.app),
        shortcuts: rec.map(|r| r.shortcuts).unwrap_or_default(),
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct UninstallOutcome {
    pub removed_folder: bool,
    /// The installer copy inside the folder is still running: delete it after exit (see [`schedule_self_delete`])
    pub self_exe_left: Option<String>,
    pub warnings: Vec<String>,
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

/// Remove the shortcuts the record lists and the install folder. Only a folder with an install record is
/// removed (so a wrong path never deletes someone's documents). `running_exe`: the installer's own exe;
/// when it lives inside the folder it is left in place (Windows cannot delete a running exe) and returned.
pub fn uninstall(folder: &Path, running_exe: Option<&Path>) -> Result<UninstallOutcome, String> {
    let rec = read_record(folder).ok_or("This folder has no Glossarion install record, so it was not removed.")?;
    let mut warnings = Vec::new();
    for s in &rec.shortcuts {
        let p = Path::new(s);
        if p.is_file() {
            if let Err(e) = std::fs::remove_file(p) {
                warnings.push(format!("Could not remove {s}: {e}"));
            }
        }
        if let Some(parent) = p.parent() {
            // the Start menu folder of Glossarion, when empty
            if parent.file_name().is_some_and(|n| n == "Glossarion") {
                let _ = std::fs::remove_dir(parent);
            }
        }
    }
    let inside = running_exe.filter(|e| e.starts_with(folder) || e.canonicalize().ok().zip(folder.canonicalize().ok()).is_some_and(|(e, f)| e.starts_with(f)));
    let mut left = None;
    let rd = std::fs::read_dir(folder).map_err(|e| e.to_string())?;
    for entry in rd.flatten() {
        let path = entry.path();
        if let Some(exe) = inside {
            if same_path(&path, exe) {
                left = Some(path.display().to_string());
                continue;
            }
        }
        let r = if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            std::fs::remove_dir_all(&path)
        } else {
            std::fs::remove_file(&path)
        };
        if let Err(e) = r {
            return Err(format!("Could not remove {}: {e}. Close Glossarion and try again.", path.display()));
        }
    }
    let removed_folder = if left.is_none() { std::fs::remove_dir(folder).is_ok() } else { false };
    Ok(UninstallOutcome { removed_folder, self_exe_left: left, warnings })
}

/// Windows: start a hidden `cmd` that waits for this process to exit, then deletes the installer copy and
/// the (now empty) folder.
pub fn schedule_self_delete(exe: &Path, folder: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // wait for this window to close (the screen stays open), then delete the exe and the empty folder
        let q = |p: &Path| format!("'{}'", p.display().to_string().replace('\'', "''"));
        let script = format!(
            "Wait-Process -Id {} -ErrorAction SilentlyContinue; for ($i = 0; $i -lt 30; $i++) {{ Remove-Item -LiteralPath {} -Force -ErrorAction SilentlyContinue; if (-not (Test-Path -LiteralPath {})) {{ break }}; Start-Sleep -Milliseconds 500 }}; Remove-Item -LiteralPath {} -ErrorAction SilentlyContinue",
            std::process::id(),
            q(exe),
            q(exe),
            q(folder)
        );
        let _ = std::process::Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", &script])
            .creation_flags(0x0800_0000)
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = (exe, folder);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(shortcuts: Vec<String>) -> InstallRecord {
        InstallRecord {
            schema_version: 1,
            app: AppId::Pyside6,
            version: "9.15.35".into(),
            tag: "v9.15.35".into(),
            asset: "B_Glossarion_Base_v9.15.35.zip".into(),
            exe: "Glossarion.exe".into(),
            packages: vec!["manga".into()],
            shortcuts,
            rust_data_dir: None,
            installed_at: "2026-12-20T00:00:00Z".into(),
        }
    }

    #[test]
    fn records_roundtrip_and_installs_are_found_under_the_base() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp.path().join("PySide6");
        std::fs::create_dir_all(&folder).unwrap();
        assert!(read_record(&folder).is_none());
        write_record(&folder, &record(vec![])).unwrap();
        assert_eq!(read_record(&folder).unwrap().version, "9.15.35");
        let found = find_installs(tmp.path());
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, folder);
        assert!(find_installs(&tmp.path().join("nothing")).is_empty());
    }

    #[test]
    fn uninstall_removes_only_a_recorded_folder_and_its_shortcuts() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp.path().join("PySide6");
        std::fs::create_dir_all(folder.join("_internal")).unwrap();
        std::fs::write(folder.join("Glossarion.exe"), b"x").unwrap();
        std::fs::write(folder.join("_internal").join("a.dll"), b"y").unwrap();
        let sc_dir = tmp.path().join("Programs").join("Glossarion");
        std::fs::create_dir_all(&sc_dir).unwrap();
        let sc = sc_dir.join("Glossarion.lnk");
        std::fs::write(&sc, b"l").unwrap();
        write_record(&folder, &record(vec![sc.display().to_string()])).unwrap();
        let p = uninstall_preview(&folder);
        assert_eq!((p.files, p.app), (3, Some(AppId::Pyside6)));

        // a folder without a record is refused and left alone
        let other = tmp.path().join("Documents");
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(other.join("a.txt"), b"keep").unwrap();
        assert!(uninstall(&other, None).is_err());
        assert!(other.join("a.txt").exists());

        let out = uninstall(&folder, None).unwrap();
        assert!(out.removed_folder && out.self_exe_left.is_none());
        assert!(!folder.exists() && !sc.exists() && !sc_dir.exists());
    }

    #[test]
    fn a_running_installer_copy_inside_the_folder_is_left_for_later() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = tmp.path().join("Rust");
        std::fs::create_dir_all(&folder).unwrap();
        let me = folder.join(SETUP_COPY);
        std::fs::write(&me, b"setup").unwrap();
        std::fs::write(folder.join("app.exe"), b"x").unwrap();
        write_record(&folder, &record(vec![])).unwrap();
        let out = uninstall(&folder, Some(&me)).unwrap();
        assert_eq!(out.self_exe_left.as_deref(), Some(me.display().to_string().as_str()));
        assert!(me.exists() && !folder.join("app.exe").exists() && !out.removed_folder);
    }
}
