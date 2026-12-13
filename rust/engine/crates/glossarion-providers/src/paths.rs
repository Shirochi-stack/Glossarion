//! Where Glossarion Rust keeps its data. It never shares Python Glossarion's `~/.glossarion`.

use std::path::PathBuf;

/// Same identifier as the Tauri app (`tauri.conf.json`), so the standalone server and the
/// desktop app use one folder: `%APPDATA%\io.glossarion.rust` on Windows,
/// `~/Library/Application Support/io.glossarion.rust` on macOS and
/// `$XDG_DATA_HOME/io.glossarion.rust` (`~/.local/share/...`) on Linux.
pub const APP_IDENTIFIER: &str = "io.glossarion.rust";

/// The platform data folder for Glossarion Rust, or `None` when the OS reports no home.
pub fn default_data_dir() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join(APP_IDENTIFIER))
}

/// `default_data_dir()`, else an absolute folder under the system temp dir (never relative).
pub fn data_dir_or_temp() -> PathBuf {
    default_data_dir().unwrap_or_else(|| std::env::temp_dir().join(APP_IDENTIFIER))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_dir_is_absolute_and_not_the_python_folder() {
        let dir = data_dir_or_temp();
        assert!(dir.is_absolute());
        assert!(dir.ends_with(APP_IDENTIFIER));
        assert!(!dir.components().any(|c| c.as_os_str() == ".glossarion"));
    }
}