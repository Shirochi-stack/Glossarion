//! Glossarion Setup: the logic behind `B_Glossarion_Setup_v<ver>.exe` (rust/installer, a Tauri shell
//! over this crate). Everything that can be tested without a window lives here:
//!
//! * [`release`]: finds the release (GitHub, or a test feed), picks each app's file, and checks its SHA-256
//!   the way `update_core.py` does: GitHub's asset `digest`, or a `.sha256.json` sidecar when the release
//!   has one (no checksum, no download).
//! * [`plan`]: the package list of each app (the words of `runtime_packages.CATALOG` / the Rust
//!   `packages.rs`), sizes, defaults (GPU ticked when an NVIDIA card is found) and what a tick implies.
//! * [`install`]: checked, resumable downloads (the engine's `manga_deps::download_verified`), the
//!   extraction, the packages (PySide6: the installed app's own `--package-install`; Rust: the engine's
//!   `packages.rs`), shortcuts and the install record.
//! * [`record`]: the install record, finding earlier installs, uninstalling.
//! * [`os`]: the system Setup installs for (Windows, macOS, Linux; Apple silicon or Intel), its install
//!   folder and menu folder. macOS gets the apps' dmg (the `.app` copied out of it), Linux the Flet zip
//!   and the Rust AppImage with an application-menu entry; PySide6 is Windows only.
//!
//! The installer never runs Python and has no copy of the download or verify code.

pub mod catalog;
pub mod install;
pub mod os;
pub mod plan;
pub mod record;
pub mod release;
pub mod shortcuts;

pub use glossarion_update::GhRelease;
use serde::{Deserialize, Serialize};

/// The three apps a user can pick (screen 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AppId {
    Pyside6,
    Flet,
    Rust,
}

impl AppId {
    pub const ALL: [AppId; 3] = [AppId::Pyside6, AppId::Flet, AppId::Rust];

    pub fn title(self) -> &'static str {
        match self {
            AppId::Pyside6 => "PySide6",
            AppId::Flet => "Flet",
            AppId::Rust => "Rust",
        }
    }

    /// The default install folder's last part: `%LOCALAPPDATA%\Glossarion\<this>`.
    pub fn folder_name(self) -> &'static str {
        self.title()
    }

    pub fn parse(text: &str) -> Option<AppId> {
        match text.trim().to_ascii_lowercase().as_str() {
            "pyside6" | "pyside" => Some(AppId::Pyside6),
            "flet" => Some(AppId::Flet),
            "rust" => Some(AppId::Rust),
            _ => None,
        }
    }
}

/// `verified_download.format_size` / `packages::format_size`: "512 KB", "9.5 MB", "95 MB", "1.2 GB".
pub fn format_size(bytes: u64) -> String {
    glossarion_translator::packages::format_size(bytes)
}

/// The installer's own version (the Glossarion version it was built with).
pub const SETUP_VERSION: &str = env!("CARGO_PKG_VERSION");
