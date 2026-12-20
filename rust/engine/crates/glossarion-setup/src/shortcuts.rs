//! Shortcuts. Windows: Desktop and Start menu `.lnk` files, made through the shell's `WScript.Shell` (the
//! installer carries no shell-link code of its own). Linux: freedesktop desktop entries (`.desktop` files) in
//! `~/.local/share/applications` (the application menu) and on the Desktop. macOS makes none: the app sits
//! in the user's Applications folder, where Launchpad and Spotlight find it.

use crate::os::Os;
use crate::AppId;
use std::path::{Path, PathBuf};

/// `'` doubled, for a PowerShell single-quoted string.
fn ps_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

/// The shortcut file of `app` in `dir`: `Glossarion (Rust).lnk` / `Uninstall Glossarion (Rust).lnk` on
/// Windows, `glossarion-rust.desktop` / `glossarion-rust-uninstall.desktop` on Linux.
pub fn shortcut_path(dir: &Path, os: Os, app: AppId, uninstall: bool) -> PathBuf {
    match os {
        Os::Linux => {
            let id = app.title().to_ascii_lowercase();
            dir.join(if uninstall { format!("glossarion-{id}-uninstall.desktop") } else { format!("glossarion-{id}.desktop") })
        }
        _ => {
            let name = format!("Glossarion ({})", app.title());
            dir.join(if uninstall { format!("Uninstall {name}.lnk") } else { format!("{name}.lnk") })
        }
    }
}

/// One shortcut to make.
pub struct Shortcut<'a> {
    pub os: Os,
    /// The `.lnk` / `.desktop` file ([`shortcut_path`])
    pub file: &'a Path,
    pub target: &'a Path,
    pub args: &'a [String],
    pub work_dir: &'a Path,
    /// The menu name ("Glossarion (Rust)")
    pub name: &'a str,
    pub description: &'a str,
    /// Linux: the icon file (Windows takes the target's own icon)
    pub icon: Option<&'a Path>,
}

/// Make the shortcut on its system (a Linux entry is a plain file, so it is made on any system: tests).
pub fn create(s: &Shortcut<'_>) -> Result<(), String> {
    match s.os {
        Os::Windows => {
            let args: Vec<String> = s.args.iter().map(|a| windows_arg(a)).collect();
            create_shortcut(s.file, s.target, &args.join(" "), s.work_dir, s.description)
        }
        Os::Linux => {
            let text = desktop_entry(s.name, s.description, s.target, s.args, s.work_dir, s.icon)?;
            if let Some(parent) = s.file.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            std::fs::write(s.file, text).map_err(|e| format!("Could not create the shortcut {}: {e}", s.file.display()))?;
            // a desktop entry on the Desktop only starts when it is executable
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(s.file, std::fs::Permissions::from_mode(0o755));
            }
            Ok(())
        }
        Os::Macos => Err("Setup makes no shortcuts on macOS: the app is in your Applications folder.".into()),
    }
}

/// A Windows command-line argument: quoted when it has a space (paths cannot hold `"` on Windows).
fn windows_arg(a: &str) -> String {
    if a.is_empty() || a.contains([' ', '\t']) {
        format!("\"{a}\"")
    } else {
        a.to_string()
    }
}

/// A desktop-entry string value (`\`, newlines and tabs escaped).
fn entry_string(text: &str) -> String {
    text.replace('\\', "\\\\").replace('\n', "\\n").replace('\t', "\\t").replace('\r', "\\r")
}

/// One argument of a desktop entry's `Exec` key: always quoted, with the quoting rule's escapes (`"`, `` ` ``,
/// `$`, `\`), then the string rule's (a backslash doubled again) and `%` doubled (field codes).
fn exec_arg(arg: &str) -> String {
    let mut quoted = String::with_capacity(arg.len() + 2);
    for c in arg.chars() {
        match c {
            '"' | '`' | '$' | '\\' => {
                quoted.push('\\');
                quoted.push(c);
            }
            _ => quoted.push(c),
        }
    }
    format!("\"{}\"", quoted.replace('\\', "\\\\").replace('%', "%%"))
}

/// The text of a freedesktop desktop entry that starts `target` with `args` in `work_dir`.
pub fn desktop_entry(name: &str, comment: &str, target: &Path, args: &[String], work_dir: &Path, icon: Option<&Path>) -> Result<String, String> {
    let mut exec = vec![exec_arg(&target.display().to_string())];
    exec.extend(args.iter().map(|a| exec_arg(a)));
    let all = [name, comment, &target.display().to_string(), &work_dir.display().to_string()].concat();
    if all.contains(['\n', '\r']) || args.iter().any(|a| a.contains(['\n', '\r'])) {
        return Err("A path with a line break cannot go into a menu entry.".into());
    }
    let mut text = String::from("[Desktop Entry]\nType=Application\nVersion=1.0\n");
    text.push_str(&format!("Name={}\n", entry_string(name)));
    text.push_str(&format!("Comment={}\n", entry_string(comment)));
    text.push_str(&format!("Exec={}\n", exec.join(" ")));
    text.push_str(&format!("Path={}\n", entry_string(&work_dir.display().to_string())));
    if let Some(icon) = icon {
        text.push_str(&format!("Icon={}\n", entry_string(&icon.display().to_string())));
    }
    text.push_str("Terminal=false\nCategories=Office;Utility;\nStartupNotify=true\n");
    Ok(text)
}

/// The Glossarion icon a Linux menu entry shows (written into the install folder next to the app).
pub const LINUX_ICON_NAME: &str = "glossarion.png";
pub const LINUX_ICON: &[u8] = include_bytes!("../../../../desktop/src-tauri/icons/128x128@2x.png");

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
        let _ = (lnk, target, args, work_dir, description, ps_quote);
        Err("Windows shortcuts are only made on Windows.".into())
    }
}

/// The Desktop folder (none on macOS: see the module notes).
pub fn desktop_dir_for(os: Os) -> Option<PathBuf> {
    match os {
        Os::Macos => None,
        _ => dirs::desktop_dir(),
    }
}

pub fn desktop_dir() -> Option<PathBuf> {
    desktop_dir_for(crate::os::Target::current().os)
}

/// The Start menu folder (Windows) or the application-menu folder (Linux): `os::menu_dir_for`.
pub fn start_menu_dir() -> Option<PathBuf> {
    crate::os::menu_dir_for(crate::os::Target::current().os, dirs::data_dir().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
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

    #[test]
    fn shortcut_files_are_named_for_their_system() {
        let d = Path::new("/m");
        assert_eq!(shortcut_path(d, Os::Linux, AppId::Rust, false), Path::new("/m/glossarion-rust.desktop"));
        assert_eq!(shortcut_path(d, Os::Linux, AppId::Flet, true), Path::new("/m/glossarion-flet-uninstall.desktop"));
        assert_eq!(shortcut_path(d, Os::Windows, AppId::Pyside6, false), Path::new("/m/Glossarion (PySide6).lnk"));
        assert_eq!(shortcut_path(d, Os::Windows, AppId::Rust, true), Path::new("/m/Uninstall Glossarion (Rust).lnk"));
        assert_eq!(windows_arg("C:\\a b"), "\"C:\\a b\"");
        assert_eq!(windows_arg("--uninstall"), "--uninstall");
    }

    #[test]
    fn a_desktop_entry_quotes_every_argument() {
        let text = desktop_entry(
            "Glossarion (Rust)",
            "Glossarion",
            Path::new("/home/ann/my apps/Glossarion_Setup.AppImage"),
            &["--uninstall".into(), "/home/ann/100% \"$x\"".into()],
            Path::new("/home/ann/my apps"),
            Some(Path::new("/home/ann/my apps/glossarion.png")),
        )
        .unwrap();
        assert!(text.starts_with("[Desktop Entry]\nType=Application\n"), "{text}");
        assert!(text.contains("Name=Glossarion (Rust)\n"));
        assert!(
            text.contains(r#"Exec="/home/ann/my apps/Glossarion_Setup.AppImage" "--uninstall" "/home/ann/100%% \\"\\$x\\"""#),
            "{text}"
        );
        assert!(text.contains("Path=/home/ann/my apps\n"));
        assert!(text.contains("Icon=/home/ann/my apps/glossarion.png\n"));
        assert!(text.contains("Terminal=false\n"));
        assert!(desktop_entry("a", "b", Path::new("/x\ny"), &[], Path::new("/"), None).is_err());
    }

    #[test]
    fn a_linux_entry_is_written_and_macos_makes_none() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("applications").join("glossarion-flet.desktop");
        let target = tmp.path().join("glossarion");
        let s = Shortcut { os: Os::Linux, file: &file, target: &target, args: &[], work_dir: tmp.path(), name: "Glossarion (Flet)", description: "Glossarion", icon: None };
        create(&s).unwrap();
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains(&format!("Exec=\"{}\"\n", target.display().to_string().replace('\\', "\\\\\\\\"))), "{text}");
        let mac = Shortcut { os: Os::Macos, ..s };
        assert!(create(&mac).is_err());
        assert!(!LINUX_ICON.is_empty() && LINUX_ICON.starts_with(b"\x89PNG"));
    }
}
