//! Vision OCR source prepass (port of `vision_ocr_source_epub.py` and the prepass in
//! `TransateKRtoEN.py`): in the Vision OCR output mode the images of the chapters are read (OCR only,
//! no translation) before glossary extraction and translation, and the text is kept as an OCR source:
//!
//! - `<output>/OCR/<stem>_OCR.epub` for an EPUB (the source EPUB with every OCR'd chapter's body
//!   replaced by its text in a `<pre>`, everything else kept), `<output>/OCR/<stem>_OCR.pdf` for a PDF
//!   (one section of text per page);
//! - `<output>/OCR/chapters/ch_<n>.html`: each chapter's text (its own text, then the text of its
//!   images), which glossary extraction and the QA scan read as the chapter's source in this mode.
//!
//! The OCR text of every image goes to the OCR cache (`image_translate::save_cached_ocr`), so the
//! translation reads each image once.

use anyhow::{anyhow, Result};
use glossarion_core::config::ConfigStore;
use regex::Regex;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// `_vision_ocr_source_prepass_enabled_for_mode`: the Vision OCR output mode with
/// `vision_ocr_source_prepass` on (`on`, or `auto` with a glossary mode that extracts: Minimal,
/// Balanced, Full).
pub fn prepass_enabled(cfg: &ConfigStore) -> bool {
    let vision = cfg
        .get_str("output_mode")
        .map(|m| m.trim().eq_ignore_ascii_case("vision"))
        .unwrap_or(false);
    if !vision {
        return false;
    }
    let raw = cfg
        .get("vision_ocr_source_prepass")
        .ok()
        .flatten()
        .map(|v| match v {
            serde_json::Value::Bool(b) => if b { "on".to_string() } else { "off".to_string() },
            serde_json::Value::String(s) => s.trim().to_ascii_lowercase(),
            other => other.to_string(),
        })
        .unwrap_or_else(|| "auto".into());
    match raw.as_str() {
        "1" | "true" | "yes" | "on" | "source" | "qa" | "new" => true,
        "0" | "false" | "no" | "off" | "direct" | "old" => false,
        _ => {
            let mode = glossarion_core::glossary_rules::auto_glossary_mode(cfg)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            matches!(mode.as_str(), "minimal" | "balanced" | "full")
        }
    }
}

/// Whether this run reads the images into the OCR source before glossary extraction and translation.
/// In the Vision OCR output mode PySide6 always does that for a PDF (`VISION OCR PDF SOURCE PHASE`)
/// and whenever "OCR only (skip translation)" is on (`VISION OCR ONLY PHASE`), whatever
/// `vision_ocr_source_prepass` says; otherwise it follows `prepass_enabled`.
pub fn should_run_prepass(cfg: &ConfigStore, source: &Path) -> bool {
    if prepass_enabled(cfg) {
        return true;
    }
    let vision = cfg
        .get_str("output_mode")
        .map(|m| m.trim().eq_ignore_ascii_case("vision"))
        .unwrap_or(false);
    if !vision {
        return false;
    }
    let is_pdf = source
        .extension()
        .map(|e| e.to_string_lossy().eq_ignore_ascii_case("pdf"))
        .unwrap_or(false);
    is_pdf || skip_translation(cfg)
}

/// "OCR only (skip translation)" in the Vision OCR output mode: the OCR source is the whole run.
pub fn skip_translation(cfg: &ConfigStore) -> bool {
    let vision = cfg
        .get_str("output_mode")
        .map(|m| m.trim().eq_ignore_ascii_case("vision"))
        .unwrap_or(false);
    vision && cfg.get_bool_any(&["vision_ocr_skip_translation"], false)
}

fn ocr_stem(source: &Path) -> String {
    let stem = source.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "book".into());
    let lower = stem.to_ascii_lowercase();
    if lower.ends_with("_ocr") && stem.len() > 4 {
        stem[..stem.len() - 4].to_string()
    } else {
        stem
    }
}

/// `<output>/OCR/<stem>_OCR.epub` (EPUB source) or `_OCR.pdf` (PDF source); `None` for other books.
pub fn ocr_source_path(source: &Path, output_dir: &Path) -> Option<PathBuf> {
    let ext = source.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let out_ext = match ext.as_str() {
        "epub" => "epub",
        "pdf" => "pdf",
        _ => return None,
    };
    Some(output_dir.join("OCR").join(format!("{}_OCR.{out_ext}", ocr_stem(source))))
}

/// `<output>/OCR/chapters/ch_<n>.html` of the chapter at `spine_index`.
pub fn chapter_text_path(output_dir: &Path, spine_index: i64) -> PathBuf {
    output_dir.join("OCR").join("chapters").join(format!("ch_{:04}.html", spine_index.max(0) + 1))
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// The `<pre>` the OCR EPUB puts in a chapter's body.
pub fn ocr_pre(text: &str) -> String {
    format!("<pre style=\"white-space: pre-wrap;\">{}</pre>", escape(text))
}

/// A chapter's OCR source document.
pub fn ocr_chapter_html(title: &str, text: &str) -> String {
    format!(
        "<!DOCTYPE html>\n<html xmlns=\"http://www.w3.org/1999/xhtml\">\n<head>\n<meta charset=\"utf-8\"/>\n<title>{}</title>\n</head>\n<body>\n{}\n</body>\n</html>\n",
        escape(title),
        ocr_pre(text)
    )
}

/// The OCR source of a chapter when this run reads one (Vision OCR output mode, prepass on, the
/// prepass wrote it).
pub fn read_ocr_chapter(cfg: &ConfigStore, output_dir: &Path, spine_index: i64) -> Option<String> {
    if !prepass_enabled(cfg) {
        return None;
    }
    std::fs::read_to_string(chapter_text_path(output_dir, spine_index)).ok()
}

/// `_vision_ocr_source_is_fresh`: the OCR book exists, is newer than the source and is not empty.
pub fn is_fresh(ocr_path: &Path, source: &Path) -> bool {
    let (Ok(out), Ok(src)) = (std::fs::metadata(ocr_path), std::fs::metadata(source)) else {
        return false;
    };
    match (out.modified(), src.modified()) {
        (Ok(o), Ok(s)) => out.len() > 0 && o >= s,
        _ => false,
    }
}

/// A chapter's text: its own text, then the OCR text of its images (`_combined_chapter_text`).
pub fn combined_chapter_text(chapter_text: &str, image_texts: &[String]) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if !chapter_text.trim().is_empty() {
        parts.push(chapter_text.trim());
    }
    for t in image_texts {
        if !t.trim().is_empty() {
            parts.push(t.trim());
        }
    }
    parts.join("\n\n")
}

fn body_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)(<body\b[^>]*>).*(</body\s*>)").unwrap())
}

/// Replace the body of a chapter document with the OCR text, keeping its head (title, styles).
pub fn replace_body(html: &str, text: &str) -> String {
    let pre = ocr_pre(text);
    if body_re().is_match(html) {
        body_re()
            .replace(html, |c: &regex::Captures| format!("{}\n{pre}\n{}", &c[1], &c[2]))
            .into_owned()
    } else {
        ocr_chapter_html("", text)
    }
}

/// `write_ocr_epub`: copy the source EPUB with the bodies of the chapters in `texts` (entry path ->
/// OCR text) replaced. Written to a temporary file, then moved into place.
pub fn write_ocr_epub(source_epub: &Path, out_path: &Path, texts: &HashMap<String, String>) -> Result<usize> {
    let mut zin = zip::ZipArchive::new(std::fs::File::open(source_epub)?)?;
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = out_path.with_extension("epub.tmp");
    let mut replaced = 0usize;
    {
        let mut zout = zip::ZipWriter::new(std::fs::File::create(&tmp)?);
        for i in 0..zin.len() {
            let mut entry = zin.by_index(i)?;
            if entry.is_dir() {
                continue;
            }
            let name = entry.name()?.to_string();
            let mut data = Vec::new();
            entry.read_to_end(&mut data)?;
            let stored = name == "mimetype";
            let opts = zip::write::SimpleFileOptions::default().compression_method(if stored {
                zip::CompressionMethod::Stored
            } else {
                zip::CompressionMethod::Deflated
            });
            if let Some(text) = texts.get(&name) {
                data = replace_body(&String::from_utf8_lossy(&data), text).into_bytes();
                replaced += 1;
            }
            zout.start_file(name, opts)?;
            zout.write_all(&data)?;
        }
        zout.finish()?;
    }
    if out_path.exists() {
        let _ = std::fs::remove_file(out_path);
    }
    std::fs::rename(&tmp, out_path)?;
    Ok(replaced)
}

/// The OCR PDF of a PDF book: one section of text per page (chapter), as `pdf_ocr` writes it.
pub fn write_ocr_pdf(out_path: &Path, title: &str, pages: &[(String, String)], opts: &glossarion_core::pdf_writer::PdfOptions) -> Result<usize> {
    let chapters: Vec<glossarion_core::pdf_writer::PdfChapter> = pages
        .iter()
        .map(|(t, text)| glossarion_core::pdf_writer::PdfChapter {
            title: t.clone(),
            html: format!("<section class=\"ocr-page\"><pre>{}</pre></section>", escape(text)),
            base_dir: String::new(),
        })
        .collect();
    if chapters.is_empty() {
        return Err(anyhow!("no OCR text to write"));
    }
    glossarion_core::pdf_writer::render_pdf(out_path, title, &chapters, opts, &|_, _| None)
}

/// Read an image a chapter refers to: from the EPUB, else as a file next to the chapter's source
/// file, in the output folder (a PDF's `images/`) or next to the book.
pub fn read_book_image(source_path: &Path, output_dir: &Path, chapter_href: &str, src: &str) -> Option<Vec<u8>> {
    if let Some(entry) = crate::image_translate::resolve_epub_ref(chapter_href, src) {
        if let Ok(bytes) = glossarion_core::epub::read_epub_entry_bytes(source_path, &entry) {
            return Some(bytes);
        }
    }
    let clean = src.split(['#', '?']).next().unwrap_or("").trim().replace("%20", " ");
    if clean.is_empty() || clean.starts_with("data:") || clean.contains("://") {
        return None;
    }
    // Only a relative path inside the book's folders: no absolute path, drive or `..`
    let rel = Path::new(&clean);
    if rel.is_absolute()
        || clean.starts_with('/')
        || clean.starts_with('\\')
        || !rel.components().all(|c| matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir))
    {
        return None;
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = Path::new(chapter_href).parent() {
        if dir.is_absolute() {
            candidates.push(dir.join(&clean));
        }
    }
    candidates.push(output_dir.join(&clean));
    if let Some(dir) = source_path.parent() {
        candidates.push(dir.join(&clean));
    }
    candidates.into_iter().find_map(|p| std::fs::read(p).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn store(values: &[(&str, serde_json::Value)]) -> (tempfile::TempDir, ConfigStore) {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("t.db")).unwrap();
        let cfg = ConfigStore::new(db);
        let mut m = serde_json::Map::new();
        for (k, v) in values {
            m.insert(k.to_string(), v.clone());
        }
        cfg.patch(&m).unwrap();
        (tmp, cfg)
    }

    #[test]
    fn the_prepass_follows_the_output_mode_and_the_setting() {
        let (_t, cfg) = store(&[("output_mode", json!("translation"))]);
        assert!(!prepass_enabled(&cfg));
        for (value, mode, want) in [
            ("on", "off", true),
            ("source", "off", true),
            ("off", "full", false),
            ("direct", "full", false),
            ("auto", "minimal", true),
            ("auto", "balanced", true),
            ("auto", "no_glossary", false),
        ] {
            let (_t, cfg) = store(&[
                ("output_mode", json!("vision")),
                ("vision_ocr_source_prepass", json!(value)),
                ("auto_glossary_mode", json!(mode)),
            ]);
            assert_eq!(prepass_enabled(&cfg), want, "{value} {mode}");
        }
    }

    #[test]
    fn vision_ocr_only_and_pdf_sources_run_the_source_pass_whatever_the_prepass_setting() {
        let epub = Path::new("/b/Novel.epub");
        let pdf = Path::new("/b/Scan.pdf");
        // prepass off, skip translation on: still the OCR-only phase
        let (_t, cfg) = store(&[
            ("output_mode", json!("vision")),
            ("vision_ocr_source_prepass", json!("off")),
            ("vision_ocr_skip_translation", json!(true)),
        ]);
        assert!(should_run_prepass(&cfg, epub));
        assert!(skip_translation(&cfg));
        // prepass auto with no glossary extraction, skip off: a PDF still gets its source pass
        let (_t, cfg) = store(&[
            ("output_mode", json!("vision")),
            ("vision_ocr_source_prepass", json!("auto")),
            ("auto_glossary_mode", json!("no_glossary")),
        ]);
        assert!(should_run_prepass(&cfg, pdf));
        assert!(!should_run_prepass(&cfg, epub));
        assert!(!skip_translation(&cfg));
        // outside the Vision OCR mode neither applies
        let (_t, cfg) = store(&[("output_mode", json!("translation")), ("vision_ocr_skip_translation", json!(true))]);
        assert!(!should_run_prepass(&cfg, pdf));
        assert!(!skip_translation(&cfg));
    }

    #[test]
    fn book_images_are_read_only_from_inside_the_book_folders() {
        let tmp = tempfile::tempdir().unwrap();
        let book_dir = tmp.path().join("book");
        let out = tmp.path().join("out");
        std::fs::create_dir_all(out.join("images")).unwrap();
        std::fs::create_dir_all(&book_dir).unwrap();
        std::fs::write(out.join("images").join("p1.png"), b"img").unwrap();
        std::fs::write(tmp.path().join("secret.png"), b"secret").unwrap();
        let source = book_dir.join("Scan.pdf");
        assert_eq!(read_book_image(&source, &out, "ch1.xhtml", "images/p1.png"), Some(b"img".to_vec()));
        assert_eq!(read_book_image(&source, &out, "ch1.xhtml", "../secret.png"), None);
        let abs = tmp.path().join("secret.png").to_string_lossy().into_owned();
        assert_eq!(read_book_image(&source, &out, "ch1.xhtml", &abs), None);
        assert_eq!(read_book_image(&source, &out, "ch1.xhtml", "/etc/passwd"), None);
    }

    #[test]
    fn ocr_paths_and_bodies() {
        let out = Path::new("/out");
        assert_eq!(ocr_source_path(Path::new("/b/Novel.epub"), out), Some(out.join("OCR").join("Novel_OCR.epub")));
        assert_eq!(ocr_source_path(Path::new("/b/Scan_ocr.pdf"), out), Some(out.join("OCR").join("Scan_OCR.pdf")));
        assert_eq!(ocr_source_path(Path::new("/b/a.txt"), out), None);
        assert_eq!(chapter_text_path(out, 0), out.join("OCR").join("chapters").join("ch_0001.html"));
        let html = "<html><head><title>T</title></head><body class=\"x\"><p>old</p><img src=\"a.png\"/></body></html>";
        let new = replace_body(html, "line 1\n<b>2</b>");
        assert!(new.contains("<title>T</title>"));
        assert!(new.contains("<body class=\"x\">\n<pre style=\"white-space: pre-wrap;\">line 1\n&lt;b&gt;2&lt;/b&gt;</pre>\n</body>"));
        assert!(!new.contains("old"));
        assert_eq!(combined_chapter_text(" Intro ", &["".into(), "Bubble".into()]), "Intro\n\nBubble");
    }

    #[test]
    fn the_ocr_epub_keeps_everything_but_the_chapter_bodies() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("b.epub");
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&src).unwrap());
            let o = zip::write::SimpleFileOptions::default();
            for (n, d) in [
                ("mimetype", "application/epub+zip"),
                ("OEBPS/ch1.xhtml", "<html><body><img src=\"i.png\"/></body></html>"),
                ("OEBPS/cover.xhtml", "<html><body><img src=\"c.png\"/></body></html>"),
            ] {
                z.start_file(n, o).unwrap();
                z.write_all(d.as_bytes()).unwrap();
            }
            z.finish().unwrap();
        }
        let out = tmp.path().join("OCR").join("b_OCR.epub");
        let mut texts = HashMap::new();
        texts.insert("OEBPS/ch1.xhtml".to_string(), "hello".to_string());
        assert_eq!(write_ocr_epub(&src, &out, &texts).unwrap(), 1);
        assert!(is_fresh(&out, &src));
        let mut z = zip::ZipArchive::new(std::fs::File::open(&out).unwrap()).unwrap();
        let mut s = String::new();
        z.by_name("OEBPS/ch1.xhtml").unwrap().read_to_string(&mut s).unwrap();
        assert!(s.contains("<pre style=\"white-space: pre-wrap;\">hello</pre>"));
        let mut c = String::new();
        z.by_name("OEBPS/cover.xhtml").unwrap().read_to_string(&mut c).unwrap();
        assert!(c.contains("c.png"));
    }

    #[test]
    fn pdf_page_images_are_read_from_the_output_folder() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        std::fs::create_dir_all(out.join("images")).unwrap();
        std::fs::write(out.join("images").join("page_1.png"), b"png").unwrap();
        let href = out.join(".source_chapters").join("ch_0001.html");
        let got = read_book_image(&tmp.path().join("b.pdf"), &out, &href.to_string_lossy(), "images/page_1.png");
        assert_eq!(got, Some(b"png".to_vec()));
        assert_eq!(read_book_image(&tmp.path().join("b.pdf"), &out, "x", "https://e.test/a.png"), None);
    }

    #[test]
    fn the_ocr_pdf_has_one_section_per_page() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("b_OCR.pdf");
        let pages = vec![("Page 1".to_string(), "first".to_string()), ("Page 2".to_string(), "second".to_string())];
        let n = write_ocr_pdf(&out, "b", &pages, &glossarion_core::pdf_writer::PdfOptions::default()).unwrap();
        assert!(n >= 3);
        assert!(std::fs::read(&out).unwrap().starts_with(b"%PDF-"));
    }
}
