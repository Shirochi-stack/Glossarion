//! Desktop and Start menu shortcuts (Windows `.lnk` files, made through the shell's `WScript.Shell`; the
//! installer carries no shell-link code of its own). Other platforms make none.

use std::path::{Path, PathBuf};

/// `'` doubled, for a PowerShell single-quoted string.
fn ps_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

/// Create the shortcut `lnk` -> `target` (with `args`, starting in `work_dir`). Windows only.
pub fn create_shortcut(lnk: &Path, target: &Path, args: &str, work_dir: &Path, description: &str) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        if let Some(parent) = lnk.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let script = format!(
            "$s=(New-Object -ComObject WScript.Shell).CreateShortcut({lnk}); $s.TargetPath={target}; $s.Arguments={args}; \
             $s.WorkingDirectory={wd}; $s.Description={desc}; $s.IconLocation={icon}; $s.Save()",
            lnk = ps_quote(&lnk.display().to_string()),
            target = ps_quote(&target.display().to_string()),
            args = ps_quote(args),
            wd = ps_quote(&work_dir.display().to_string()),
            desc = ps_quote(description),
            icon = ps_quote(&format!("{},0", target.display())),
        );
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", &script])
            .creation_flags(0x0800_0000)
            .output()
            .map_err(|e| format!("Could not start PowerShell: {e}"))?;
        if !out.status.success() || !lnk.is_file() {
            return Err(format!("Could not create the shortcut {}: {}", lnk.display(), String::from_utf8_lossy(&out.stderr).trim()));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (lnk, target, args, work_dir, description);
        Err("Shortcuts are only made on Windows.".into())
    }
}

pub fn desktop_dir() -> Option<PathBuf> {
    dirs::desktop_dir()
}

/// `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Glossarion`
pub fn start_menu_dir() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join("Microsoft").join("Windows").join("Start Menu").join("Programs").join("Glossarion"))
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn a_shortcut_with_a_quote_in_its_path_is_made() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("it's here");
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("app.exe");
        std::fs::write(&target, b"x").unwrap();
        let lnk = tmp.path().join("Start").join("Glossarion.lnk");
        create_shortcut(&lnk, &target, "--uninstall \"C:\\a b\"", &dir, "Glossarion").unwrap();
        assert!(lnk.is_file());
    }
}
