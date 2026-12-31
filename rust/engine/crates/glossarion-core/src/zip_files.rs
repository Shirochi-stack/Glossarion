//! Many files in one zip (the Google Drive upload as one .zip, PySide6 `drive_sync_core.write_zip`).

use std::fs::File;
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

/// Already compressed: stored as they are.
const STORED: &[&str] = &["epub", "zip", "cbz", "jpg", "jpeg", "png", "webp", "gif", "mp3", "ogg", "mp4", "pdf"];

/// Packs `(file, name in the zip)` into `path`; the "name: reason" lines of files that could not be read. The same
/// files give the same zip.
pub fn write_zip(files: &[(PathBuf, String)], path: &Path) -> anyhow::Result<Vec<String>> {
    let mut zip = ZipWriter::new(File::create(path)?);
    let mut errors = Vec::new();
    for (local, name) in files {
        let mut file = match File::open(local) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue, // removed meanwhile
            Err(e) => {
                let short = name.rsplit('/').next().unwrap_or(name);
                errors.push(format!("{short}: could not read the file ({e})"));
                continue;
            }
        };
        let ext = local.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let method = if STORED.contains(&ext.as_str()) { CompressionMethod::Stored } else { CompressionMethod::Deflated };
        let large = file.metadata().is_ok_and(|m| m.len() > u64::from(u32::MAX));
        zip.start_file(name.as_str(), SimpleFileOptions::default().compression_method(method).large_file(large))?;
        std::io::copy(&mut file, &mut zip)?;
    }
    zip.finish()?;
    Ok(errors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn the_same_files_give_the_same_zip_with_their_folders_inside() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (dir.path().join("a.html"), dir.path().join("책.epub"));
        std::fs::write(&a, "<p>one</p>".repeat(50)).unwrap();
        std::fs::write(&b, b"PK").unwrap();
        let files = vec![
            (a, "Book/a.html".to_string()),
            (b, "RAW/책.epub".to_string()),
            (dir.path().join("gone.txt"), "Book/gone.txt".to_string()),
        ];
        let (one, two) = (dir.path().join("1.zip"), dir.path().join("2.zip"));
        assert!(write_zip(&files, &one).unwrap().is_empty());
        write_zip(&files, &two).unwrap();
        assert_eq!(std::fs::read(&one).unwrap(), std::fs::read(&two).unwrap());
        let mut zip = zip::ZipArchive::new(File::open(&one).unwrap()).unwrap();
        assert_eq!(zip.len(), 2);
        let mut raw = String::new();
        zip.by_name("RAW/책.epub").unwrap().read_to_string(&mut raw).unwrap();
        assert_eq!(raw, "PK");
    }
}
