//! Pictures translated pages link to, kept when the source EPUB is replaced
//! (PySide6: `Chapter_Extractor._unmapped_workspace_image_filenames` / `_images_the_new_epub_dropped`
//! and `image_reference_map.snapshot_before_refresh`).
//!
//! PySide6 extracts the source's images into the output folder's `images/`, and when the source EPUB
//! is replaced, the images translated pages link to survive the re-extraction. The Rust app reads
//! images straight from the source EPUB and the book build copies them by file name
//! (`epub_compiler.rs`), so a picture a new source no longer has would be missing from the rebuilt
//! book. To end up the same, the pictures translated pages link to are copied into the output
//! folder's `kept_images/` while the source still has them (after each translated page is written,
//! and once per source version for the pages already there), and compile and the EPUB preview take
//! images from the source EPUB first and from `kept_images/` by file name after. A kept picture is
//! removed only when no page in the output folder links to its file name any more.
//!
//! The output folder's `.kept_images.json` records each kept file's identity (its path in the
//! source EPUB it came from and the SHA-256 of its bytes, as `image_reference_map.json` identifies
//! images) and the source fingerprint of the last full pass; `kept_images/` itself is only made
//! when a picture is kept.

use anyhow::{anyhow, Result};
use glossarion_core::source_fingerprint::SourceFingerprint;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::glossary_name_check::casefold;
use crate::image_repair::{digest, linked_image_names, SourceImage};

/// The folder of kept pictures inside the output folder.
pub const KEPT_DIR: &str = "kept_images";
const INDEX: &str = ".kept_images.json";
const IMAGE_EXTENSIONS: [&str; 7] = ["jpg", "jpeg", "png", "gif", "svg", "bmp", "webp"];

/// One kept picture: where it came from and the SHA-256 of its bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeptImage {
    pub source_path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Index {
    #[serde(default)]
    version: u32,
    /// The source the last full pass ran against.
    #[serde(default)]
    source_epub: Option<SourceFingerprint>,
    /// File name in `kept_images/` -> identity.
    #[serde(default)]
    images: BTreeMap<String, KeptImage>,
}

fn lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn is_image_name(name: &str) -> bool {
    name.rsplit_once('.').is_some_and(|(_, e)| IMAGE_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

fn load_index(folder: &Path) -> Index {
    std::fs::read_to_string(folder.join(INDEX))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

fn save_index(folder: &Path, index: &mut Index) -> Result<()> {
    if !folder.is_dir() {
        return Ok(());
    }
    index.version = 1;
    let text = serde_json::to_string_pretty(&*index)? + "\n";
    let path = folder.join(INDEX);
    if std::fs::read_to_string(&path).is_ok_and(|old| old == text) {
        return Ok(());
    }
    let tmp = folder.join(format!("{INDEX}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, &text)?;
    std::fs::rename(&tmp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        anyhow!("cannot write {INDEX}: {e}")
    })
}

/// The translated pages of the output folder: its top-level HTML files `(file name, html)`.
pub fn translated_pages(folder: &Path) -> Vec<(String, String)> {
    let Ok(rd) = std::fs::read_dir(folder) else { return Vec::new() };
    let mut out: Vec<(String, String)> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let lc = name.to_ascii_lowercase();
            (lc.ends_with(".html") || lc.ends_with(".xhtml") || lc.ends_with(".htm"))
                .then(|| std::fs::read_to_string(e.path()).ok().map(|h| (name, h)))
                .flatten()
        })
        .collect();
    out.sort();
    out
}

fn linked_names<'a>(pages: impl IntoIterator<Item = &'a str>) -> HashSet<String> {
    pages.into_iter().flat_map(linked_image_names).filter(|n| is_image_name(n)).map(|n| casefold(&n)).collect()
}

/// Copy the source's pictures named in `wanted` (casefolded file names) into `kept_images/`; a
/// file name two source members share establishes no picture and is skipped. Returns how many
/// files were written.
fn copy_from_source(folder: &Path, source: &Path, wanted: &HashSet<String>, index: &mut Index) -> Result<usize> {
    if wanted.is_empty() {
        return Ok(0);
    }
    let file = std::fs::File::open(source).map_err(|e| anyhow!("cannot open {}: {e}", source.display()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| anyhow!("{} is not a readable EPUB: {e}", source.display()))?;
    let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
    for i in 0..zip.len() {
        let Ok(entry) = zip.by_index(i) else { continue };
        if entry.is_dir() {
            continue;
        }
        let Ok(name) = entry.name().map(|n| n.into_owned()) else { continue };
        let base = name.rsplit('/').next().unwrap_or(&name).to_string();
        let key = casefold(&base);
        if is_image_name(&base) && wanted.contains(&key) {
            by_name.entry(key).or_default().push(i);
        }
    }
    let dir = folder.join(KEPT_DIR);
    let mut written = 0usize;
    for (key, members) in by_name {
        if members.len() != 1 {
            continue;
        }
        let mut entry = zip.by_index(members[0])?;
        let source_path = entry.name().map(|n| n.into_owned()).unwrap_or_default();
        let filename = source_path.rsplit('/').next().unwrap_or(&source_path).to_string();
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes)?;
        let sha256 = digest(&bytes);
        let same = index
            .images
            .get(&filename)
            .is_some_and(|k| k.sha256 == sha256 && k.source_path == source_path)
            && dir.join(&filename).is_file();
        if same {
            continue;
        }
        // the same name in another case: one file per name
        let stale: Vec<String> = index.images.keys().filter(|k| casefold(k) == key && **k != filename).cloned().collect();
        for old in stale {
            index.images.remove(&old);
            let _ = std::fs::remove_file(dir.join(&old));
        }
        std::fs::create_dir_all(&dir)?;
        let tmp = dir.join(format!(".kept-{}.tmp", std::process::id()));
        std::fs::write(&tmp, &bytes)?;
        if let Err(e) = std::fs::rename(&tmp, dir.join(&filename)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        index.images.insert(filename, KeptImage { source_path, sha256 });
        written += 1;
    }
    Ok(written)
}

/// After a translated page is written: keep a copy of the pictures it links to while the source
/// still has them. Returns how many files were written.
pub fn snapshot_page(folder: &Path, source: &Path, html: &str) -> Result<usize> {
    let wanted = linked_names([html]);
    if wanted.is_empty() {
        return Ok(0);
    }
    let _guard = lock();
    let mut index = load_index(folder);
    let wanted: HashSet<String> = wanted
        .into_iter()
        .filter(|k| !index.images.keys().any(|n| casefold(n) == *k) || index.source_epub.is_none())
        .collect();
    let n = copy_from_source(folder, source, &wanted, &mut index)?;
    if n > 0 {
        save_index(folder, &mut index)?;
    }
    Ok(n)
}

/// What a full pass did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeptReport {
    /// The pass ran (the source version or `force` asked for it).
    pub ran: bool,
    /// Pictures copied from the source.
    pub copied: usize,
    /// Kept pictures no page links to any more, removed.
    pub removed: usize,
    /// Kept pictures the source no longer has under their name (compile and preview use the kept copy).
    pub missing_from_source: Vec<String>,
}

/// The full pass, once per source version (or with `force`): every picture the output folder's
/// pages link to is copied from the source when the source has it; kept pictures no page links to
/// are removed; the rest stay (the pictures a replaced source dropped).
pub fn refresh(folder: &Path, source: &Path, fp: &SourceFingerprint, force: bool) -> Result<KeptReport> {
    let _guard = lock();
    let mut index = load_index(folder);
    if !force && index.source_epub.as_ref().is_some_and(|f| f.same_as(fp)) {
        return Ok(KeptReport::default());
    }
    let pages = translated_pages(folder);
    let wanted = linked_names(pages.iter().map(|(_, h)| h.as_str()));
    let mut report = KeptReport { ran: true, ..Default::default() };
    report.copied = copy_from_source(folder, source, &wanted, &mut index)?;
    let unlinked: Vec<String> = index.images.keys().filter(|n| !wanted.contains(&casefold(n))).cloned().collect();
    for name in unlinked {
        index.images.remove(&name);
        let _ = std::fs::remove_file(folder.join(KEPT_DIR).join(&name));
        report.removed += 1;
    }
    let source_names = source_image_names(source);
    report.missing_from_source =
        index.images.keys().filter(|n| !source_names.contains(&casefold(n))).cloned().collect();
    index.source_epub = Some(fp.clone());
    save_index(folder, &mut index)?;
    Ok(report)
}

/// The casefolded file names of the source's images.
fn source_image_names(source: &Path) -> HashSet<String> {
    let Ok(file) = std::fs::File::open(source) else { return HashSet::new() };
    let Ok(zip) = zip::ZipArchive::new(file) else { return HashSet::new() };
    zip.file_names()
        .filter_map(|n| n.ok())
        .map(|n| n.rsplit('/').next().unwrap_or(&n).to_string())
        .filter(|b| is_image_name(b))
        .map(|b| casefold(&b))
        .collect()
}

/// The kept picture with file name `name` (any case), if there is one.
pub fn find_kept(folder: &Path, name: &str) -> Option<PathBuf> {
    let base = name.replace('\\', "/");
    let base = base.rsplit('/').next().unwrap_or(&base);
    let key = casefold(base);
    let index = load_index(folder);
    let file = index.images.keys().find(|n| casefold(n) == key)?;
    let path = folder.join(KEPT_DIR).join(file);
    path.is_file().then_some(path)
}

/// The kept pictures `htmls` link to, for the book build's extra assets: the build takes the source
/// EPUB's images first, so a kept copy is used only for a name the source does not have.
pub fn kept_assets<'a>(folder: &Path, htmls: impl IntoIterator<Item = &'a str>) -> Vec<PathBuf> {
    let index = load_index(folder);
    if index.images.is_empty() {
        return Vec::new();
    }
    let wanted = linked_names(htmls);
    index
        .images
        .keys()
        .filter(|n| wanted.contains(&casefold(n)))
        .map(|n| folder.join(KEPT_DIR).join(n))
        .filter(|p| p.is_file())
        .collect()
}

/// The images there are now for image repair: the source EPUB's (`epub_images`), then the kept
/// pictures the source no longer has under their name (PySide6's `images/` keeps them the same way).
pub fn current_images(folder: &Path, source: &Path) -> Result<Vec<SourceImage>> {
    let mut images = crate::image_repair::epub_images(source)?;
    let names: HashSet<String> = source_image_names(source);
    for (filename, kept) in load_index(folder).images {
        if !names.contains(&casefold(&filename)) && folder.join(KEPT_DIR).join(&filename).is_file() {
            images.push(SourceImage { source_path: kept.source_path, sha256: kept.sha256, filename });
        }
    }
    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::epub_compiler::{compile_epub, CompileChapter, CompileEpubRequest, EpubBuildOptions};
    use glossarion_core::source_fingerprint::source_epub_content_fingerprint;
    use std::io::Write;

    fn epub(path: &Path, files: &[(&str, &[u8])]) {
        let mut zip = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        let opts = zip::write::SimpleFileOptions::default();
        for (n, bytes) in files {
            zip.start_file(*n, opts).unwrap();
            zip.write_all(bytes).unwrap();
        }
        zip.finish().unwrap();
    }

    fn entry(epub: &Path, name: &str) -> Option<Vec<u8>> {
        let mut zip = zip::ZipArchive::new(std::fs::File::open(epub).ok()?).ok()?;
        let mut e = zip.by_name(name).ok()?;
        let mut out = Vec::new();
        e.read_to_end(&mut out).ok()?;
        Some(out)
    }

    #[test]
    fn a_kept_image_is_used_by_compile_after_the_source_drops_it() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        let source = tmp.path().join("book.epub");
        let opf = br#"<package><manifest><item id="c1" href="Text/c1.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/></spine></package>"#;
        let container = br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#;
        epub(&source, &[
            ("META-INF/container.xml", container),
            ("OEBPS/content.opf", opf),
            ("OEBPS/Text/c1.xhtml", b"<p><img src=\"../Images/map.jpg\"/></p>"),
            ("OEBPS/Images/map.jpg", b"MAP-BYTES"),
            ("OEBPS/Images/unused.png", b"UNUSED"),
        ]);
        // a translated page is written: its picture is kept while the source has it
        let page = r#"<html><body><p><img src="../Images/map.jpg"/></p></body></html>"#;
        std::fs::write(out.join("response_0001_c1.html"), page).unwrap();
        assert_eq!(snapshot_page(&out, &source, page).unwrap(), 1);
        assert_eq!(std::fs::read(out.join(KEPT_DIR).join("map.jpg")).unwrap(), b"MAP-BYTES");
        let fp_old = source_epub_content_fingerprint(&source).unwrap();
        let r = refresh(&out, &source, &fp_old, false).unwrap();
        assert!(r.ran && r.missing_from_source.is_empty());
        assert!(!out.join(KEPT_DIR).join("unused.png").exists(), "only linked pictures are kept");
        assert!(!refresh(&out, &source, &fp_old, false).unwrap().ran, "once per source version");

        // the source EPUB is replaced by a build without the map
        epub(&source, &[
            ("META-INF/container.xml", container),
            ("OEBPS/content.opf", opf),
            ("OEBPS/Text/c1.xhtml", b"<p>no picture</p>"),
            ("OEBPS/Images/other.png", b"OTHER"),
        ]);
        let fp_new = source_epub_content_fingerprint(&source).unwrap();
        assert_ne!(fp_new, fp_old);
        let r = refresh(&out, &source, &fp_new, false).unwrap();
        assert!(r.ran);
        assert_eq!(r.missing_from_source, vec!["map.jpg".to_string()]);
        assert_eq!(r.removed, 0, "a page still links to it");
        assert_eq!(find_kept(&out, "../Images/MAP.jpg"), Some(out.join(KEPT_DIR).join("map.jpg")));
        let current = current_images(&out, &source).unwrap();
        assert!(current.iter().any(|i| i.filename == "map.jpg" && i.sha256 == digest(b"MAP-BYTES")));

        // compile: the source's images first, then the kept ones
        let book = out.join("book_translated.epub");
        let chapters = vec![CompileChapter {
            id: "1".into(),
            title: "One".into(),
            html: page.into(),
            source_title: "One".into(),
        }];
        let extra_assets = kept_assets(&out, chapters.iter().map(|c| c.html.as_str()));
        assert_eq!(extra_assets, vec![out.join(KEPT_DIR).join("map.jpg")]);
        compile_epub(&CompileEpubRequest {
            title: "Book".into(),
            author: String::new(),
            language: "en".into(),
            description: String::new(),
            subjects: Vec::new(),
            publisher: String::new(),
            cover_path: None,
            source_epub: Some(source.clone()),
            custom_css_path: None,
            extra_assets,
            chapters,
            output_path: book.clone(),
            options: EpubBuildOptions::default(),
        })
        .unwrap();
        assert_eq!(entry(&book, "OEBPS/assets/map.jpg").as_deref(), Some(&b"MAP-BYTES"[..]));

        // the page stops linking it: then it is removed
        std::fs::write(out.join("response_0001_c1.html"), "<p>no picture</p>").unwrap();
        let r = refresh(&out, &source, &fp_new, true).unwrap();
        assert_eq!(r.removed, 1);
        assert!(find_kept(&out, "map.jpg").is_none());
    }
}
