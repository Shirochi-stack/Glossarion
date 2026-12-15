//! Book formats beyond EPUB / TXT / SRT: how an input file becomes translatable chapters and how the
//! translations are written back. The server's import and the runner's compile step both go through here.

use anyhow::{anyhow, bail, Result};
use std::path::{Path, PathBuf};

use crate::srt::SubtitleBatch;

/// Cues per HTML batch (the same size the SRT/VTT import uses).
pub const CUES_PER_BATCH: usize = 40;

pub fn ext_of(path: &Path) -> String {
    path.extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

/// Inputs that become cue batches: subtitles in every format and SDLXLIFF files.
pub fn is_cue_book_ext(ext: &str) -> bool {
    let e = ext.to_ascii_lowercase();
    crate::subtitle_formats::is_subtitle_ext(&e) || e == "sdlxliff" || e == "xlf" || e == "xliff"
}

/// Inputs packaged as an EPUB before they are imported.
pub fn is_packaged_epub_ext(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "html" | "htm" | "xhtml" | "zip" | "cbz"
    )
}

/// Split a subtitle / SDLXLIFF file into HTML batches for translation.
pub fn cue_batches(path: &Path) -> Result<Vec<SubtitleBatch>> {
    let ext = ext_of(path);
    let bytes = std::fs::read(path)?;
    match ext.as_str() {
        "srt" | "vtt" => {
            let (text, _) = crate::subtitle_formats::decode_subtitle(&bytes);
            let doc = crate::srt::parse_subtitles(&text);
            Ok(crate::srt::cues_to_html_batches(&doc, CUES_PER_BATCH))
        }
        "ass" | "ssa" | "sbv" | "lrc" => {
            let doc = crate::subtitle_formats::parse_span_document(&bytes, &ext);
            if doc.segments.is_empty() {
                bail!("No dialogue found in {}", path.display());
            }
            Ok(crate::subtitle_formats::span_document_to_batches(&doc, CUES_PER_BATCH))
        }
        "sdlxliff" | "xlf" | "xliff" => {
            let book = crate::sdlxliff_book::load_book(path)?;
            if book.eligible.is_empty() {
                bail!("No translatable segments found in {}", path.display());
            }
            Ok(crate::sdlxliff_book::book_to_batches(&book, CUES_PER_BATCH))
        }
        other => bail!("Not a subtitle format: {other}"),
    }
}

/// Write the translated cues (in file order) next to the other output as `<stem>_translated.<ext>`.
/// Returns the file and how many cues / segments were replaced.
pub fn rebuild_cue_output(
    src_path: &Path,
    translated: &[String],
    out_dir: &Path,
) -> Result<(PathBuf, usize)> {
    let ext = ext_of(src_path);
    let stem = src_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "subtitles".into());
    let out = out_dir.join(format!("{stem}_translated.{ext}"));
    std::fs::create_dir_all(out_dir)?;
    let bytes = std::fs::read(src_path)?;
    let (data, count): (Vec<u8>, usize) = match ext.as_str() {
        "srt" | "vtt" => {
            let (text, bom) = crate::subtitle_formats::decode_subtitle(&bytes);
            let doc = crate::srt::parse_subtitles(&text);
            let rebuilt = crate::srt::rebuild_subtitles(&doc, translated);
            let n = doc.cues.len();
            (crate::subtitle_formats::encode_subtitle(&rebuilt, bom), n)
        }
        "ass" | "ssa" | "sbv" | "lrc" => {
            let doc = crate::subtitle_formats::parse_span_document(&bytes, &ext);
            let (text, n) = crate::subtitle_formats::rebuild_span_document(&doc, translated);
            (crate::subtitle_formats::encode_subtitle(&text, doc.bom), n)
        }
        "sdlxliff" | "xlf" | "xliff" => {
            let (xml, bom) = crate::subtitle_formats::decode_subtitle(&bytes);
            let book = crate::sdlxliff_book::load_book(src_path)?;
            let (text, n) = crate::sdlxliff_book::write_targets(&xml, &book, translated);
            (crate::subtitle_formats::encode_subtitle(&text, bom), n)
        }
        other => return Err(anyhow!("Not a subtitle format: {other}")),
    };
    let tmp = out.with_extension(format!("{ext}.tmp"));
    std::fs::write(&tmp, data)?;
    if out.exists() {
        let _ = std::fs::remove_file(&out);
    }
    std::fs::rename(&tmp, &out)?;
    Ok((out, count))
}

/// Package an HTML file or a ZIP / CBZ as an EPUB at `epub_out`. Returns the chapter count.
/// A ZIP that already is an EPUB is copied as it is.
pub fn package_as_epub(src: &Path, epub_out: &Path) -> Result<usize> {
    let ext = ext_of(src);
    if matches!(ext.as_str(), "html" | "htm" | "xhtml") {
        return crate::html_book::convert_html_file_to_epub(src, epub_out);
    }
    if crate::html_book::is_epub_zip(src) {
        if let Some(parent) = epub_out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(src, epub_out)?;
        return Ok(crate::epub::inspect_epub(epub_out)?.spine.len());
    }
    if crate::html_book::is_html_archive(src) {
        return crate::html_book::convert_html_archive_to_epub(src, epub_out, None);
    }
    if crate::image_archive::is_image_archive(src) {
        return crate::image_archive::convert_image_archive_to_epub(src, epub_out, None);
    }
    bail!(
        "{} is neither an HTML chapter archive nor an image archive",
        src.display()
    )
}

/// Where the EPUB made from `src` is kept: `<output folder>/source_epub/<stem>.epub`.
pub fn packaged_epub_path(src: &Path, out_folder: &Path) -> PathBuf {
    let stem = src
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "book".into());
    out_folder.join("source_epub").join(format!("{stem}.epub"))
}

/// The chapters (title, HTML) of a PDF: bookmark sections when `use_toc_sections`, else one per page.
pub fn pdf_chapters(path: &Path, use_toc_sections: bool) -> Result<Vec<(String, String)>> {
    Ok(pdf_chapters_with(path, use_toc_sections, &crate::pdf_book::PdfImportOptions::default())?.0)
}

/// [`pdf_chapters`] with the page images saved (and pages drawn by the page renderer) as `opts`
/// asks; also returns the import's notes (what it could not read). A scanned PDF becomes chapters of
/// page images, which the Vision OCR output mode or image translation reads.
pub fn pdf_chapters_with(
    path: &Path,
    use_toc_sections: bool,
    opts: &crate::pdf_book::PdfImportOptions,
) -> Result<(Vec<(String, String)>, Vec<String>)> {
    let book = crate::pdf_book::read_pdf_with(path, opts)?;
    let chapters = crate::pdf_book::book_to_chapters(&book, use_toc_sections);
    if chapters.is_empty() {
        match book.notes.first() {
            Some(note) => bail!("The PDF has no extractable text or readable page images. {note}"),
            None if opts.images_dir.is_some() => bail!("The PDF has no extractable text or images"),
            None => bail!("The PDF has no extractable text"),
        }
    }
    Ok((chapters.into_iter().map(|c| (c.title, c.html)).collect(), book.notes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subtitle_and_xliff_round_trip_through_batches() {
        let tmp = tempfile::tempdir().unwrap();
        let lrc = tmp.path().join("song.lrc");
        std::fs::write(&lrc, "[00:01.00]你好\n[00:02.00]再见\n").unwrap();
        let batches = cue_batches(&lrc).unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].cue_count, 2);
        let cues = crate::srt::extract_translated_cues_from_html(&batches[0].html);
        assert_eq!(cues.len(), 2);
        let (out, n) = rebuild_cue_output(&lrc, &["Hello".into(), "Bye".into()], &tmp.path().join("out")).unwrap();
        assert_eq!(n, 2);
        assert_eq!(
            std::fs::read_to_string(out).unwrap(),
            "[00:01.00]Hello\n[00:02.00]Bye\n"
        );

        let srt = tmp.path().join("a.srt");
        std::fs::write(&srt, "1\n00:00:01,000 --> 00:00:02,000\n你好\n").unwrap();
        let (o2, _) = rebuild_cue_output(&srt, &["Hi".into()], tmp.path()).unwrap();
        assert!(std::fs::read_to_string(o2).unwrap().contains("00:00:01,000 --> 00:00:02,000\nHi"));
        assert!(is_cue_book_ext("SDLXLIFF") && is_cue_book_ext("ass") && !is_cue_book_ext("txt"));
    }
}
