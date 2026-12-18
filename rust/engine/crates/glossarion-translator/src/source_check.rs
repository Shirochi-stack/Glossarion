//! Noticing a replaced source EPUB (PySide6: the `.resources_extracted` / `.chapters_extracted`
//! source fingerprints, and `.cache/epub_text.json` for the glossary).
//!
//! A book keeps the fingerprint of its source EPUB (`source_fingerprint.rs`, PySide6's
//! `source_epub_content_fingerprint`). Before translation, glossary extraction, compile and the EPUB
//! preview the source is fingerprinted again; when it changed:
//! - the chapter rows are read again from the new spine: a chapter whose source document is still
//!   there keeps its key and progress (matched by its path in the EPUB, else by its file name when
//!   that is unique, as PySide6 finds a chapter's output by the source file name), a new document
//!   gets a new row, a row whose document is gone is removed (its output file stays);
//! - partial chunk results of unfinished chapters are dropped (PySide6 keys them by content hash);
//! - the pictures translated pages link to and the new source dropped stay in `kept_images/`
//!   (`kept_images.rs`);
//! - PySide6's `image_rename_map.json` is used only while its `.resources_extracted` marker belongs
//!   to the current source (`image_repair::rename_map_state`).

use anyhow::Result;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::{BookRecord, Db};
use glossarion_core::progress::{ChapterProgress, ProgressStore};
use glossarion_core::source_fingerprint::{
    cached_source_fingerprint, fresh_source_fingerprint, peek_cached_source_fingerprint, pyside6_resource_marker_fingerprint, SourceFingerprint,
};
use glossarion_qa::image_repair::RenameMapState;
use glossarion_qa::kept_images::KeptReport;
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// How the chapter rows were brought to a new spine.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct RowRefresh {
    pub kept: usize,
    pub added: usize,
    pub removed: usize,
    /// Unfinished chapters whose partial chunk results were dropped.
    pub chunks_cleared: usize,
}

/// What [`check_book_source`] found and did.
#[derive(Debug, Clone)]
pub struct SourceCheck {
    /// The book's source is an EPUB that could be fingerprinted.
    pub fingerprint: Option<SourceFingerprint>,
    /// The source differs from the one the book was imported (or last refreshed) with.
    pub changed: bool,
    /// The fingerprint was the stored one but the chapter rows were not the source's spine (a book
    /// imported, or replaced, before fingerprints were kept): the rows were brought to the spine.
    pub resynced: bool,
    pub rows: Option<RowRefresh>,
    pub kept: KeptReport,
    pub rename_map: RenameMapState,
    /// The output folder has PySide6's resource marker: `Some(true)` for this source.
    pub pyside6_folder: Option<bool>,
}

impl SourceCheck {
    fn none() -> Self {
        Self { fingerprint: None, changed: false, resynced: false, rows: None, kept: KeptReport::default(), rename_map: RenameMapState::Absent, pyside6_folder: None }
    }

    /// The lines to log about it (nothing when nothing happened).
    pub fn log_lines(&self) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        if self.changed {
            out.push(("warn", "🔄 The source EPUB changed since it was imported (its SHA-256 fingerprint differs): reading its chapters again".to_string()));
        }
        if self.resynced {
            out.push(("warn", "🔄 The chapter list is not the source EPUB's (it was replaced before its fingerprint was kept): reading its chapters again".to_string()));
        }
        if let Some(r) = &self.rows {
            out.push((
                "info",
                format!(
                    "📚 Chapters matched to the new source: {} kept with their progress, {} new, {} no longer in the book{}",
                    r.kept,
                    r.added,
                    r.removed,
                    if r.chunks_cleared > 0 { format!(", partial chunks of {} unfinished chapter(s) dropped", r.chunks_cleared) } else { String::new() }
                ),
            ));
        }
        if self.kept.ran && !self.kept.missing_from_source.is_empty() && self.changed {
            out.push((
                "info",
                format!(
                    "🛡️ Keeping {} picture(s) translated pages link to that the new source no longer has (kept_images/): {}",
                    self.kept.missing_from_source.len(),
                    self.kept.missing_from_source.iter().take(5).cloned().collect::<Vec<_>>().join(", ")
                ),
            ));
        }
        if let RenameMapState::Stale(reason) = &self.rename_map {
            out.push(("warn", format!("⚠️ image_rename_map.json is ignored: {reason}")));
        }
        out
    }
}

fn is_epub(path: &Path) -> bool {
    path.is_file() && path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("epub"))
}

/// Record the source fingerprint of a newly imported book.
pub fn record_import_fingerprint(db: &Db, book: &BookRecord) -> Option<SourceFingerprint> {
    let source = Path::new(&book.source_path);
    if !is_epub(source) {
        return None;
    }
    let fp = cached_source_fingerprint(source)?;
    let _ = db.set_source_fingerprint(&book.id, &fp);
    Some(fp)
}

/// How much reading the source fingerprint costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hashing {
    /// Every byte now, as PySide6 does on every run (translation, glossary, compile, re-adding the
    /// file): also notices a replacement with the same size and modification time.
    Fresh,
    /// Once per file version (path, modification and creation time, size): the chapter list and
    /// the EPUB preview.
    Cached,
    /// The library list (every book, on every load): a source whose size is still the stored one is
    /// not read again unless its version was hashed already.
    Quick,
}

/// The books whose chapter rows were compared with this source version's spine (book id, SHA-256).
fn spine_checked() -> &'static std::sync::Mutex<HashSet<(String, String)>> {
    static S: std::sync::OnceLock<std::sync::Mutex<HashSet<(String, String)>>> = std::sync::OnceLock::new();
    S.get_or_init(Default::default)
}

/// The chapter rows are not the source's spine: a document without its row, a row without its
/// document, or a row at another place or path.
fn rows_differ_from_spine(progress: &ProgressStore, book: &BookRecord) -> Result<bool> {
    let meta = glossarion_core::epub::inspect_epub(Path::new(&book.source_path))?;
    let (_, rows) = progress.list_chapters(&book.id)?;
    if rows.len() != meta.spine.len() {
        return Ok(true);
    }
    let spine: HashSet<(i64, &str)> = meta.spine.iter().map(|c| (c.spine_index as i64, c.full_path.as_str())).collect();
    Ok(rows.iter().any(|r| !spine.contains(&(r.spine_index, r.source_href.as_str()))))
}

/// [`check_book_source_with`] with the cached fingerprint.
pub fn check_book_source(db: &Db, progress: &ProgressStore, config: &ConfigStore, book: &BookRecord, allow_refresh: bool) -> Result<SourceCheck> {
    check_book_source_with(db, progress, config, book, allow_refresh, Hashing::Cached)
}

/// Check the book's source EPUB against the fingerprint it was imported with, and when it changed
/// refresh the chapter rows (`allow_refresh`; the EPUB preview and the chapter list pass false while
/// a job runs) and the kept pictures.
///
/// The rows are also compared with the spine once per source version: a book imported before
/// fingerprints were kept, or whose stored fingerprint was taken from a source replaced before it,
/// has the right fingerprint and the old chapter list; its rows follow the spine the same way.
pub fn check_book_source_with(
    db: &Db,
    progress: &ProgressStore,
    config: &ConfigStore,
    book: &BookRecord,
    allow_refresh: bool,
    hashing: Hashing,
) -> Result<SourceCheck> {
    let source = Path::new(&book.source_path);
    let out_dir = Path::new(&book.output_folder);
    if !is_epub(source) {
        return Ok(SourceCheck::none());
    }
    // one refresh at a time: the chapter list, the preview and a run start may ask together
    static REFRESH: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = allow_refresh.then(|| REFRESH.lock().unwrap_or_else(|e| e.into_inner()));
    let stored = db.get_source_fingerprint(&book.id)?;
    let fp = match hashing {
        Hashing::Fresh => fresh_source_fingerprint(source),
        Hashing::Cached => cached_source_fingerprint(source),
        Hashing::Quick => match &stored {
            Some(s) if std::fs::metadata(source).map(|m| m.len()).ok() == Some(s.size) => {
                Some(peek_cached_source_fingerprint(source).unwrap_or_else(|| s.clone()))
            }
            _ => cached_source_fingerprint(source),
        },
    };
    let Some(fp) = fp else {
        return Ok(SourceCheck::none());
    };
    let changed = stored.as_ref().is_some_and(|s| !s.same_as(&fp));
    let mut check = SourceCheck {
        fingerprint: Some(fp.clone()),
        changed,
        resynced: false,
        rows: None,
        kept: KeptReport::default(),
        rename_map: glossarion_qa::image_repair::rename_map_state(out_dir, source),
        pyside6_folder: pyside6_resource_marker_fingerprint(out_dir).map(|m| m.same_as(&fp)),
    };
    if changed && !allow_refresh {
        return Ok(check);
    }
    let memo_key = (book.id.clone(), fp.sha256.clone());
    if changed {
        check.rows = Some(refresh_chapter_rows(db, progress, config, book)?);
    } else if allow_refresh && !spine_checked().lock().map(|s| s.contains(&memo_key)).unwrap_or(false) && rows_differ_from_spine(progress, book)? {
        check.resynced = true;
        check.rows = Some(refresh_chapter_rows(db, progress, config, book)?);
    }
    if allow_refresh {
        if let Ok(mut s) = spine_checked().lock() {
            s.insert(memo_key);
        }
    }
    if out_dir.is_dir() {
        // a failure to keep pictures never stops the run
        if let Ok(report) = glossarion_qa::kept_images::refresh(out_dir, source, &fp, false) {
            check.kept = report;
        }
    }
    if stored.is_none() || changed {
        db.set_source_fingerprint(&book.id, &fp)?;
    }
    Ok(check)
}

fn casefold_basename(path: &str) -> String {
    path.replace('\\', "/").rsplit('/').next().unwrap_or("").to_lowercase()
}

/// A free output file name: `name`, else `name` with `_2`, `_3`, ... before its extension.
fn unique_output_name(name: String, used: &HashSet<String>) -> String {
    if !used.contains(&name.to_lowercase()) {
        return name;
    }
    let (stem, ext) = match name.rfind('.') {
        Some(i) => (name[..i].to_string(), name[i..].to_string()),
        None => (name.clone(), String::new()),
    };
    (2..).map(|n| format!("{stem}_{n}{ext}")).find(|c| !used.contains(&c.to_lowercase())).unwrap_or(name)
}

/// The row each spine document takes over: its exact source path first, so a file-name match never
/// takes a row another document owns, then its file name (case-folded) when that is unique on both
/// sides. `None`: a new document.
pub fn match_rows_to_spine(rows: &[ChapterProgress], spine: &[glossarion_core::epub::SpineChapter]) -> Vec<Option<usize>> {
    let mut by_path: HashMap<String, usize> = HashMap::new();
    let mut by_base: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, r) in rows.iter().enumerate() {
        by_path.entry(r.source_href.clone()).or_insert(i);
        by_base.entry(casefold_basename(&r.source_href)).or_default().push(i);
    }
    let mut new_base_count: HashMap<String, usize> = HashMap::new();
    for ch in spine {
        *new_base_count.entry(casefold_basename(&ch.full_path)).or_default() += 1;
    }

    let mut taken: HashSet<usize> = HashSet::new();
    let mut assignment: Vec<Option<usize>> = Vec::with_capacity(spine.len());
    for ch in spine {
        let hit = by_path.get(&ch.full_path).copied().filter(|i| !taken.contains(i));
        if let Some(i) = hit {
            taken.insert(i);
        }
        assignment.push(hit);
    }
    for (slot, ch) in assignment.iter_mut().zip(spine) {
        if slot.is_some() {
            continue;
        }
        let base = casefold_basename(&ch.full_path);
        if new_base_count.get(&base) != Some(&1) {
            continue;
        }
        let candidates: Vec<usize> = by_base.get(&base).map(|v| v.iter().copied().filter(|i| !taken.contains(i)).collect()).unwrap_or_default();
        if candidates.len() == 1 {
            taken.insert(candidates[0]);
            *slot = Some(candidates[0]);
        }
    }
    assignment
}

/// Bring the book's chapter rows to its (new) source spine. Matched rows keep their key, status,
/// output file and every other column; only their place and source path change.
pub fn refresh_chapter_rows(db: &Db, progress: &ProgressStore, config: &ConfigStore, book: &BookRecord) -> Result<RowRefresh> {
    let meta = glossarion_core::epub::inspect_epub(Path::new(&book.source_path))?;
    let (_, rows) = progress.list_chapters(&book.id)?;
    let assignment = match_rows_to_spine(&rows, &meta.spine);
    let taken: HashSet<usize> = assignment.iter().flatten().copied().collect();

    let mut used_keys: HashSet<String> = rows.iter().map(|r| r.key.clone()).collect();
    let mut used_outputs: HashSet<String> = rows.iter().map(|r| r.output_file.to_lowercase()).collect();
    let mut next_key = rows.iter().filter_map(|r| r.key.parse::<i64>().ok()).max().unwrap_or(0) + 1;
    let retain_names = config.get_bool_any(&["retain_source_extension"], false);
    let decimal_names = config.get_bool_any(&["enable_decimal_chapters"], true);
    let mut retained_used: HashSet<String> = HashSet::new();
    let mut report = RowRefresh::default();

    for (slot, ch) in assignment.iter().zip(&meta.spine) {
        match slot {
            Some(i) => {
                let r = &rows[*i];
                db.move_chapter_row(&book.id, &r.key, ch.spine_index as i64, &ch.href, &ch.full_path)?;
                if r.status != "completed" && r.chunks > 1 {
                    progress.clear_chunks(&book.id, &r.key)?;
                    report.chunks_cleared += 1;
                }
                report.kept += 1;
            }
            None => {
                while used_keys.contains(&next_key.to_string()) {
                    next_key += 1;
                }
                let key = next_key.to_string();
                used_keys.insert(key.clone());
                let name = retain_names
                    .then(|| glossarion_core::epub::retained_chapter_filename(&ch.href, &mut retained_used, decimal_names))
                    .flatten()
                    .unwrap_or_else(|| glossarion_core::epub::sanitize_chapter_filename(ch.spine_index, &ch.title));
                let output_file = unique_output_name(name, &used_outputs);
                used_outputs.insert(output_file.to_lowercase());
                progress.upsert_chapter(&ChapterProgress {
                    book_id: book.id.clone(),
                    key,
                    spine_index: ch.spine_index as i64,
                    title: format!("Chapter {}", ch.spine_index + 1),
                    subtitle: ch.href.clone(),
                    source_href: ch.full_path.clone(),
                    output_file,
                    status: "pending".into(),
                    previous_status: String::new(),
                    model: String::new(),
                    key_identifier: String::new(),
                    chunks: 1,
                    qa_failed: false,
                    qa_issues: Vec::new(),
                    qa_issue_previews: Vec::new(),
                    content_hash: String::new(),
                    refinement_status: String::new(),
                    refinement_model: String::new(),
                    refined_at: None,
                    refinement_error: String::new(),
                    unrefined_backup_file: String::new(),
                    qa_ignored: false,
                })?;
                report.added += 1;
            }
        }
    }
    for (i, r) in rows.iter().enumerate() {
        if taken.contains(&i) {
            continue;
        }
        db.delete_chapter_row(&book.id, &r.key)?;
        report.removed += 1;
    }
    progress.sync_book_counts(&book.id)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_epub(path: &Path, docs: &[&str]) {
        let mut zw = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        zw.start_file("META-INF/container.xml", o).unwrap();
        zw.write_all(br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#).unwrap();
        let manifest: String = docs.iter().map(|d| format!(r#"<item id="{d}" href="Text/{d}.xhtml" media-type="application/xhtml+xml"/>"#)).collect();
        let spine: String = docs.iter().map(|d| format!(r#"<itemref idref="{d}"/>"#)).collect();
        zw.start_file("OEBPS/content.opf", o).unwrap();
        zw.write_all(format!("<package><manifest>{manifest}</manifest><spine>{spine}</spine></package>").as_bytes()).unwrap();
        for d in docs {
            zw.start_file(format!("OEBPS/Text/{d}.xhtml"), o).unwrap();
            zw.write_all(format!("<html><body><h1>{d}</h1></body></html>").as_bytes()).unwrap();
        }
        zw.finish().unwrap();
    }

    #[test]
    fn a_replaced_source_refreshes_the_rows_and_keeps_progress() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        let config = ConfigStore::new(db.clone());
        let progress = ProgressStore::new(db.clone());
        let source = tmp.path().join("book.epub");
        write_epub(&source, &["c1", "c2", "c3"]);
        let out = tmp.path().join("book");
        std::fs::create_dir_all(&out).unwrap();
        let book = BookRecord {
            id: "b1".into(),
            title: "Book".into(),
            translated_title: None,
            author: String::new(),
            source_path: source.to_string_lossy().into_owned(),
            output_folder: out.to_string_lossy().into_owned(),
            cover_href: None,
            accent: String::new(),
            total_chapters: 3,
            completed_chapters: 0,
            status: "ready".into(),
            created_at: 0,
            updated_at: 0,
        };
        db.upsert_book(&book).unwrap();
        // the rows the import made
        let meta = glossarion_core::epub::inspect_epub(&source).unwrap();
        for ch in &meta.spine {
            progress
                .upsert_chapter(&ChapterProgress {
                    book_id: "b1".into(),
                    key: format!("{}", ch.spine_index + 1),
                    spine_index: ch.spine_index as i64,
                    title: format!("Chapter {}", ch.spine_index + 1),
                    subtitle: ch.href.clone(),
                    source_href: ch.full_path.clone(),
                    output_file: glossarion_core::epub::sanitize_chapter_filename(ch.spine_index, &ch.title),
                    status: "pending".into(),
                    previous_status: String::new(),
                    model: String::new(),
                    key_identifier: String::new(),
                    chunks: 1,
                    qa_failed: false,
                    qa_issues: Vec::new(),
                    qa_issue_previews: Vec::new(),
                    content_hash: String::new(),
                    refinement_status: String::new(),
                    refinement_model: String::new(),
                    refined_at: None,
                    refinement_error: String::new(),
                    unrefined_backup_file: String::new(),
                    qa_ignored: false,
                })
                .unwrap();
        }
        let first = record_import_fingerprint(&db, &book).unwrap();
        progress.mark_status("b1", "2", "completed", "m").unwrap();
        progress.mark_status("b1", "3", "completed", "m").unwrap();
        let unchanged = check_book_source(&db, &progress, &config, &book, true).unwrap();
        assert!(!unchanged.changed && unchanged.rows.is_none());

        // the new source drops c1 and puts a new chapter between c2 and c3
        write_epub(&source, &["c2", "new", "c3"]);
        // the preview while a job runs: noticed, nothing changed
        let seen = check_book_source(&db, &progress, &config, &book, false).unwrap();
        assert!(seen.changed && seen.rows.is_none());
        let check = check_book_source(&db, &progress, &config, &book, true).unwrap();
        assert!(check.changed);
        assert_eq!(check.rows, Some(RowRefresh { kept: 2, added: 1, removed: 1, chunks_cleared: 0 }));
        assert!(!check.fingerprint.as_ref().unwrap().same_as(&first));
        let (_, rows) = progress.list_chapters("b1").unwrap();
        let view: Vec<(String, i64, String)> = rows.iter().map(|r| (r.key.clone(), r.spine_index, r.status.clone())).collect();
        assert_eq!(
            view,
            vec![
                ("2".to_string(), 0, "completed".to_string()),
                ("4".to_string(), 1, "pending".to_string()),
                ("3".to_string(), 2, "completed".to_string()),
            ]
        );
        assert_eq!(rows[1].source_href, "OEBPS/Text/new.xhtml");
        assert_ne!(rows[1].output_file, rows[0].output_file);
        // the new fingerprint is the baseline now
        assert!(!check_book_source(&db, &progress, &config, &book, true).unwrap().changed);
    }

    fn pending_row(book_id: &str, key: String, ch: &glossarion_core::epub::SpineChapter) -> ChapterProgress {
        ChapterProgress {
            book_id: book_id.into(),
            key,
            spine_index: ch.spine_index as i64,
            title: format!("Chapter {}", ch.spine_index + 1),
            subtitle: ch.href.clone(),
            source_href: ch.full_path.clone(),
            output_file: glossarion_core::epub::sanitize_chapter_filename(ch.spine_index, &ch.title),
            status: "pending".into(),
            previous_status: String::new(),
            model: String::new(),
            key_identifier: String::new(),
            chunks: 1,
            qa_failed: false,
            qa_issues: Vec::new(),
            qa_issue_previews: Vec::new(),
            content_hash: String::new(),
            refinement_status: String::new(),
            refinement_model: String::new(),
            refined_at: None,
            refinement_error: String::new(),
            unrefined_backup_file: String::new(),
            qa_ignored: false,
        }
    }

    /// A book with rows for `docs`, its first two chapters translated, and no stored fingerprint.
    fn book_with_rows(db: &Db, progress: &ProgressStore, dir: &Path, id: &str, docs: &[&str]) -> BookRecord {
        let source = dir.join(format!("{id}.epub"));
        write_epub(&source, docs);
        let out = dir.join(id);
        std::fs::create_dir_all(&out).unwrap();
        let book = BookRecord {
            id: id.into(),
            title: "Book".into(),
            translated_title: None,
            author: String::new(),
            source_path: source.to_string_lossy().into_owned(),
            output_folder: out.to_string_lossy().into_owned(),
            cover_href: None,
            accent: String::new(),
            total_chapters: docs.len() as i64,
            completed_chapters: 0,
            status: "ready".into(),
            created_at: 0,
            updated_at: 0,
        };
        db.upsert_book(&book).unwrap();
        let meta = glossarion_core::epub::inspect_epub(&source).unwrap();
        for ch in &meta.spine {
            progress.upsert_chapter(&pending_row(id, format!("{}", ch.spine_index + 1), ch)).unwrap();
        }
        progress.mark_status(id, "1", "completed", "m").unwrap();
        progress.mark_status(id, "2", "completed", "m").unwrap();
        book
    }

    fn statuses(progress: &ProgressStore, id: &str) -> Vec<(String, String)> {
        let (_, rows) = progress.list_chapters(id).unwrap();
        rows.iter().map(|r| (r.source_href.clone(), r.status.clone())).collect()
    }

    fn expected_after_update() -> Vec<(String, String)> {
        vec![
            ("OEBPS/Text/c1.xhtml".to_string(), "completed".to_string()),
            ("OEBPS/Text/c2.xhtml".to_string(), "completed".to_string()),
            ("OEBPS/Text/c3.xhtml".to_string(), "pending".to_string()),
            ("OEBPS/Text/c4.xhtml".to_string(), "pending".to_string()),
            ("OEBPS/Text/c5.xhtml".to_string(), "pending".to_string()),
        ]
    }

    /// Imported before fingerprints were kept, then replaced with the longer edition: the first check
    /// takes the new file as its baseline, so the fingerprint alone never sees the change.
    #[test]
    fn a_book_without_a_stored_fingerprint_follows_its_replaced_source() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        let config = ConfigStore::new(db.clone());
        let progress = ProgressStore::new(db.clone());
        let book = book_with_rows(&db, &progress, tmp.path(), "old", &["c1", "c2", "c3"]);
        assert!(db.get_source_fingerprint("old").unwrap().is_none());
        write_epub(Path::new(&book.source_path), &["c1", "c2", "c3", "c4", "c5"]);

        // a job runs: nothing changes under it
        let busy = check_book_source_with(&db, &progress, &config, &book, false, Hashing::Cached).unwrap();
        assert!(busy.rows.is_none());
        assert_eq!(statuses(&progress, "old").len(), 3);

        let check = check_book_source_with(&db, &progress, &config, &book, true, Hashing::Cached).unwrap();
        assert!(check.resynced);
        assert_eq!(check.rows, Some(RowRefresh { kept: 3, added: 2, removed: 0, chunks_cleared: 0 }));
        assert_eq!(statuses(&progress, "old"), expected_after_update());
        assert_eq!(db.get_book("old").unwrap().unwrap().total_chapters, 5);
        // in step now: nothing more to do
        let again = check_book_source_with(&db, &progress, &config, &book, true, Hashing::Fresh).unwrap();
        assert!(!again.changed && !again.resynced && again.rows.is_none());
    }

    /// The stored fingerprint was already taken from the replaced file (a check made before this fix
    /// took it as the baseline): the rows are still the old edition's.
    #[test]
    fn a_baseline_taken_from_the_replaced_source_still_brings_the_rows_to_its_spine() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        let config = ConfigStore::new(db.clone());
        let progress = ProgressStore::new(db.clone());
        let book = book_with_rows(&db, &progress, tmp.path(), "poisoned", &["c1", "c2", "c3"]);
        write_epub(Path::new(&book.source_path), &["c1", "c2", "c3", "c4", "c5"]);
        record_import_fingerprint(&db, &book).unwrap();

        let check = check_book_source_with(&db, &progress, &config, &book, true, Hashing::Quick).unwrap();
        assert!(!check.changed && check.resynced);
        assert_eq!(statuses(&progress, "poisoned"), expected_after_update());
    }

    /// The library list's quick check: a source whose size changed is hashed and refreshed.
    #[test]
    fn the_quick_check_notices_a_longer_source() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        let config = ConfigStore::new(db.clone());
        let progress = ProgressStore::new(db.clone());
        let book = book_with_rows(&db, &progress, tmp.path(), "quick", &["c1", "c2", "c3"]);
        record_import_fingerprint(&db, &book).unwrap();
        assert!(check_book_source_with(&db, &progress, &config, &book, true, Hashing::Quick).unwrap().rows.is_none());
        write_epub(Path::new(&book.source_path), &["c1", "c2", "c3", "c4", "c5"]);
        let check = check_book_source_with(&db, &progress, &config, &book, true, Hashing::Quick).unwrap();
        assert!(check.changed);
        assert_eq!(statuses(&progress, "quick"), expected_after_update());
    }
}
