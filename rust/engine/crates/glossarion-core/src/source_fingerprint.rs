//! The source EPUB's content fingerprint, as PySide6 computes it
//! (`epub_package.source_epub_content_fingerprint`): the SHA-256 and size of every byte of the file.
//!
//! The book keeps the fingerprint it was imported (or last refreshed) with, so a replaced EPUB at the
//! same path is noticed before translation, glossary extraction, compile and the EPUB preview. PySide6
//! records the same value in its output folder's `.resources_extracted` marker (`source_epub`), which
//! [`pyside6_resource_marker_fingerprint`] reads, so a folder PySide6 made for the same EPUB is
//! recognized.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::SystemTime;

/// PySide6's resource marker in the output folder (`Chapter_Extractor._extract_all_resources`).
pub const PYSIDE6_RESOURCE_MARKER: &str = ".resources_extracted";
/// `_RESOURCE_EXTRACTION_MARKER_VERSION`.
pub const PYSIDE6_RESOURCE_MARKER_VERSION: i64 = 3;

/// `{"algorithm": "sha256", "sha256": <hex>, "size": <bytes>}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceFingerprint {
    pub algorithm: String,
    pub sha256: String,
    pub size: u64,
}

impl SourceFingerprint {
    /// The same source by PySide6's comparison (`algorithm`, `sha256` and `size`).
    pub fn same_as(&self, other: &SourceFingerprint) -> bool {
        self.algorithm == "sha256" && self.algorithm == other.algorithm && self.sha256 == other.sha256 && self.size == other.size
    }
}

/// `source_epub_content_fingerprint(path)`: `None` when the file cannot be read.
pub fn source_epub_content_fingerprint(path: &Path) -> Option<SourceFingerprint> {
    let mut file = std::fs::File::open(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Some(SourceFingerprint { algorithm: "sha256".into(), sha256: format!("{:x}", hasher.finalize()), size: total })
}

/// A file version: path, modification time, creation time and size.
type CacheKey = (PathBuf, Option<SystemTime>, Option<SystemTime>, u64);
type Cache = Mutex<Option<HashMap<PathBuf, (CacheKey, SourceFingerprint)>>>;

static CACHE: Cache = Mutex::new(None);

fn cache_key(path: &Path) -> Option<(PathBuf, CacheKey)> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    Some((abs.clone(), (abs, meta.modified().ok(), meta.created().ok(), meta.len())))
}

fn remember(abs: PathBuf, key: CacheKey, fp: &SourceFingerprint) {
    if let Ok(mut guard) = CACHE.lock() {
        let map = guard.get_or_insert_with(HashMap::new);
        if map.len() > 64 {
            map.clear();
        }
        map.insert(abs, (key, fp.clone()));
    }
}

/// The fingerprint already hashed for this version of the file, without reading it.
pub fn peek_cached_source_fingerprint(path: &Path) -> Option<SourceFingerprint> {
    let (abs, key) = cache_key(path)?;
    let guard = CACHE.lock().ok()?;
    let (k, fp) = guard.as_ref()?.get(&abs)?;
    (*k == key).then(|| fp.clone())
}

/// [`source_epub_content_fingerprint`], hashed once per file version (path, modification time,
/// creation time and size, as PySide6 caches the source's chapter titles): the EPUB preview and the
/// chapter list ask often.
pub fn cached_source_fingerprint(path: &Path) -> Option<SourceFingerprint> {
    if let Some(fp) = peek_cached_source_fingerprint(path) {
        return Some(fp);
    }
    fresh_source_fingerprint(path)
}

/// [`source_epub_content_fingerprint`] read from every byte now, whatever the cache holds (PySide6
/// hashes the source on every run: a file replaced with one of the same size and modification time
/// is noticed too). The cache takes the new value.
pub fn fresh_source_fingerprint(path: &Path) -> Option<SourceFingerprint> {
    let (abs, key) = cache_key(path)?;
    let fp = source_epub_content_fingerprint(path)?;
    remember(abs, key, &fp);
    Some(fp)
}

/// `_resource_marker_source_fingerprint`: the `source_epub` of PySide6's version-3
/// `.resources_extracted` marker in `output_dir`, `None` when there is none or it is not valid.
pub fn pyside6_resource_marker_fingerprint(output_dir: &Path) -> Option<SourceFingerprint> {
    let text = std::fs::read_to_string(output_dir.join(PYSIDE6_RESOURCE_MARKER)).ok()?;
    let marker: serde_json::Value = serde_json::from_str(&text).ok()?;
    if marker.get("version").and_then(|v| v.as_i64()) != Some(PYSIDE6_RESOURCE_MARKER_VERSION) {
        return None;
    }
    let source = marker.get("source_epub")?.as_object()?;
    let algorithm = source.get("algorithm")?.as_str()?;
    let sha256 = source.get("sha256")?.as_str()?;
    // `isinstance(size, int)`: a JSON integer (a float or bool is not one)
    let size = source.get("size")?.as_u64()?;
    if algorithm != "sha256" || sha256.is_empty() {
        return None;
    }
    Some(SourceFingerprint { algorithm: algorithm.into(), sha256: sha256.into(), size })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixture's bytes: `b'PK\x03\x04glossarion fingerprint fixture\n' + bytes(range(256)) * 3`.
    fn fixture() -> Vec<u8> {
        let mut bytes = b"PK\x03\x04glossarion fingerprint fixture\n".to_vec();
        for _ in 0..3 {
            bytes.extend(0u8..=255);
        }
        bytes
    }

    #[test]
    fn fingerprint_equals_pyside6s() {
        // expected: `py -3.12 -c "import epub_package; print(epub_package.source_epub_content_fingerprint(p))"`
        // on the fixture file (src/epub_package.py)
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("f.epub");
        std::fs::write(&path, fixture()).unwrap();
        let fp = source_epub_content_fingerprint(&path).unwrap();
        assert_eq!(fp.algorithm, "sha256");
        assert_eq!(fp.sha256, "357b488fc026b2742b8c1d92a797b4f5d0bbf4e56137500da34524f63324e881");
        assert_eq!(fp.size, 803);
        assert_eq!(cached_source_fingerprint(&path), Some(fp.clone()));
        assert_eq!(
            serde_json::to_string(&fp).unwrap(),
            r#"{"algorithm":"sha256","sha256":"357b488fc026b2742b8c1d92a797b4f5d0bbf4e56137500da34524f63324e881","size":803}"#
        );
        assert!(source_epub_content_fingerprint(&tmp.path().join("missing.epub")).is_none());
    }

    #[test]
    fn a_fresh_fingerprint_sees_a_same_size_replacement_with_the_old_modification_time() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("same.epub");
        std::fs::write(&path, b"PK\x03\x04 version one").unwrap();
        let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        let first = cached_source_fingerprint(&path).unwrap();
        assert_eq!(peek_cached_source_fingerprint(&path), Some(first.clone()));
        // replaced in place: same size, its modification time put back (as an unzip or copy keeps it)
        std::fs::write(&path, b"PK\x03\x04 version two").unwrap();
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(mtime).unwrap();
        let fresh = fresh_source_fingerprint(&path).unwrap();
        assert!(!fresh.same_as(&first));
        assert_eq!(fresh, source_epub_content_fingerprint(&path).unwrap());
        // the cache took the new value
        assert_eq!(cached_source_fingerprint(&path), Some(fresh));
    }

    #[test]
    fn reads_pyside6s_resource_marker() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(pyside6_resource_marker_fingerprint(tmp.path()).is_none());
        let marker = r#"{"version": 3, "created_at": "2026-12-01T00:00:00+00:00",
            "source_epub": {"algorithm": "sha256", "sha256": "abc", "size": 12},
            "images": {"source_filenames": []}, "resources": {"css": [], "fonts": [], "epub_structure": [], "other": []}}"#;
        std::fs::write(tmp.path().join(PYSIDE6_RESOURCE_MARKER), marker).unwrap();
        let fp = pyside6_resource_marker_fingerprint(tmp.path()).unwrap();
        assert!(fp.same_as(&SourceFingerprint { algorithm: "sha256".into(), sha256: "abc".into(), size: 12 }));
        // an older marker version or a timestamp-only marker is never trusted
        std::fs::write(tmp.path().join(PYSIDE6_RESOURCE_MARKER), marker.replace("\"version\": 3", "\"version\": 2")).unwrap();
        assert!(pyside6_resource_marker_fingerprint(tmp.path()).is_none());
        std::fs::write(tmp.path().join(PYSIDE6_RESOURCE_MARKER), "1700000000.0").unwrap();
        assert!(pyside6_resource_marker_fingerprint(tmp.path()).is_none());
    }
}
