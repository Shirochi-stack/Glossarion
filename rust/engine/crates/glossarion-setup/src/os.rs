//! The system Setup installs for: Windows, macOS or Linux, and the processor (Apple silicon and Intel Macs
//! get different Flet files). [`Target::current`] is the running system; tests pick another one so the
//! per-system choices (release file, install folder, shortcuts) are checked on any machine.

use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Os {
    Windows,
    Macos,
    Linux,
}

impl Os {
    pub fn title(self) -> &'static str {
        match self {
            Os::Windows => "Windows",
            Os::Macos => "macOS",
            Os::Linux => "Linux",
        }
    }

    /// The `glossarion_update::Platform` of the Rust app's release files.
    pub fn platform(self) -> glossarion_update::Platform {
        match self {
            Os::Windows => glossarion_update::Platform::Windows,
            Os::Macos => glossarion_update::Platform::Macos,
            Os::Linux => glossarion_update::Platform::Linux,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Arch {
    X64,
    Arm64,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct Target {
    pub os: Os,
    pub arch: Arch,
}

impl Target {
    pub const WINDOWS_X64: Target = Target { os: Os::Windows, arch: Arch::X64 };
    pub const MAC_ARM64: Target = Target { os: Os::Macos, arch: Arch::Arm64 };
    pub const MAC_X64: Target = Target { os: Os::Macos, arch: Arch::X64 };
    pub const LINUX_X64: Target = Target { os: Os::Linux, arch: Arch::X64 };

    /// The system this installer runs on. A Windows or Linux build that is neither x64 nor arm64 counts as
    /// "other"; an x64 Setup running on an Apple silicon Mac (Rosetta) is still an Intel build, so the
    /// universal Setup is the one to use there.
    pub fn current() -> Target {
        let os = if cfg!(target_os = "macos") {
            Os::Macos
        } else if cfg!(target_os = "linux") {
            Os::Linux
        } else {
            Os::Windows
        };
        let arch = if cfg!(target_arch = "x86_64") {
            Arch::X64
        } else if cfg!(target_arch = "aarch64") {
            Arch::Arm64
        } else {
            Arch::Other
        };
        Target { os, arch }
    }
}

/// Where the app folders go (`<base>/<App>`), per system, with no admin rights:
///
/// * Windows: `%LOCALAPPDATA%\Glossarion`
/// * macOS: `~/Applications/Glossarion` (the user's own Applications folder; /Applications needs an admin)
/// * Linux: `~/.local/share/Glossarion` (`$XDG_DATA_HOME/Glossarion`)
///
/// `home`, `local_data` and `data` are `dirs::home_dir`, `dirs::data_local_dir` and `dirs::data_dir`.
pub fn default_base_for(os: Os, home: Option<&Path>, local_data: Option<&Path>, data: Option<&Path>) -> PathBuf {
    let dot = PathBuf::from(".");
    match os {
        Os::Windows => local_data.map(Path::to_path_buf).unwrap_or(dot).join("Glossarion"),
        Os::Macos => home.map(|h| h.join("Applications")).unwrap_or(dot).join("Glossarion"),
        Os::Linux => data
            .map(Path::to_path_buf)
            .or_else(|| home.map(|h| h.join(".local").join("share")))
            .unwrap_or(dot)
            .join("Glossarion"),
    }
}

/// The folder for menu entries: Windows `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Glossarion`,
/// Linux `~/.local/share/applications` (the desktop's application menu), macOS none (the app in the
/// Applications folder is in Launchpad and Spotlight already).
pub fn menu_dir_for(os: Os, data: Option<&Path>) -> Option<PathBuf> {
    match os {
        Os::Windows => data.map(|d| d.join("Microsoft").join("Windows").join("Start Menu").join("Programs").join("Glossarion")),
        Os::Linux => data.map(|d| d.join("applications")),
        Os::Macos => None,
    }
}

/// The installer copy kept in the install folder for the Uninstall entry: Windows the exe, Linux the
/// AppImage; macOS none (Setup is opened again from its dmg to repair or uninstall).
pub fn setup_copy_name(os: Os) -> Option<&'static str> {
    match os {
        Os::Windows => Some(crate::record::SETUP_COPY),
        Os::Linux => Some("Glossarion_Setup.AppImage"),
        Os::Macos => None,
    }
}

/// The running installer file to copy (see [`setup_copy_name`]): Windows the exe itself; Linux the AppImage
/// it was started from (`$APPIMAGE`; the exe inside a mounted AppImage cannot run on its own).
pub fn running_setup_file(os: Os) -> Option<PathBuf> {
    match os {
        Os::Windows => std::env::current_exe().ok(),
        Os::Linux => std::env::var_os("APPIMAGE").map(PathBuf::from).filter(|p| p.is_absolute() && p.is_file()),
        Os::Macos => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_install_base_is_a_user_folder_on_every_system() {
        let home = Path::new("/home/ann");
        let data = Path::new("/home/ann/.local/share");
        assert_eq!(default_base_for(Os::Linux, Some(home), Some(data), Some(data)), Path::new("/home/ann/.local/share/Glossarion"));
        assert_eq!(default_base_for(Os::Linux, Some(home), None, None), Path::new("/home/ann/.local/share/Glossarion"));
        let mac = Path::new("/Users/ann");
        let support = Path::new("/Users/ann/Library/Application Support");
        assert_eq!(default_base_for(Os::Macos, Some(mac), Some(support), Some(support)), Path::new("/Users/ann/Applications/Glossarion"));
        let local = Path::new("C:/Users/ann/AppData/Local");
        assert_eq!(default_base_for(Os::Windows, Some(Path::new("C:/Users/ann")), Some(local), None), local.join("Glossarion"));
    }

    #[test]
    fn menu_entries_go_to_the_start_menu_or_the_applications_menu() {
        let data = Path::new("/home/ann/.local/share");
        assert_eq!(menu_dir_for(Os::Linux, Some(data)).unwrap(), Path::new("/home/ann/.local/share/applications"));
        assert!(menu_dir_for(Os::Macos, Some(data)).is_none());
        let roaming = Path::new("C:/Users/ann/AppData/Roaming");
        assert!(menu_dir_for(Os::Windows, Some(roaming)).unwrap().ends_with("Start Menu/Programs/Glossarion"));
        assert_eq!(setup_copy_name(Os::Windows), Some("Glossarion_Setup.exe"));
        assert_eq!(setup_copy_name(Os::Linux), Some("Glossarion_Setup.AppImage"));
        assert_eq!(setup_copy_name(Os::Macos), None);
    }
}
