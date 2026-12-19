//! "🔄 Update EPUB…": give an existing book a newer source EPUB with any file name (PySide6 and
//! Flet: `src/source_update.py`, whose texts and steps this follows).
//!
//! A book is keyed by its source path and its output folder is named after the source file, so a
//! renamed edition ("Novel 1-1000.epub" -> "Novel 1-1200.epub") added to the library starts a new,
//! empty book. Update EPUB keeps the book instead: the current source is renamed to
//! `<name>.epub.bak` (`.bak2`, `.bak3`, ... when one exists), the new file is copied in under the
//! current name, and the chapter rows follow its spine with the same refresh a same-name
//! replacement gets (`source_check`): translated chapters keep their key, status, QA and output,
//! new documents become pending rows, rows whose document is gone are removed (their output stays).

use crate::source_check::{check_book_source_with, match_rows_to_spine, refresh_chapter_rows, Hashing, RowRefresh};
use glossarion_core::config::ConfigStore;
use glossarion_core::db::{BookRecord, Db};
use glossarion_core::epub::{inspect_epub, EpubMetadata};
use glossarion_core::progress::{ChapterProgress, ProgressStore};
use serde::Serialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub const TITLE: &str = "Update EPUB";
pub const BUTTON_LABEL: &str = "🔄️ Update Existing EPUB";
pub const TOOLTIP: &str =
    "Replace this book's source EPUB with a newer one (any file name). Translated chapters keep their progress; the old file is kept as .bak.";
pub const PICK_TITLE: &str = "Pick the new EPUB for this book";

pub const REFUSE_NO_BOOK: &str = "Select a book (one EPUB file) first.";
pub const REFUSE_RUNNING: &str =
    "A translation or glossary job is running. Stop it or wait for it to finish, then update the EPUB.";
const REFUSE_SOURCE_NOT_EPUB: &str = "Update EPUB works on EPUB books only: {name}";
const REFUSE_SOURCE_MISSING: &str = "This book's source EPUB was not found:\n{path}";
pub const REFUSE_SAME_FILE: &str = "The picked file is this book's current source EPUB. Pick the newer EPUB.";
const REFUSE_NOT_EPUB: &str = "The picked file is not a readable EPUB:\n{name}";
const FAILED: &str = "The EPUB could not be updated:\n{error}";

/// Missing chapter file names listed in the summary (the rest is counted).
const MISSING_LISTED: usize = 5;

/// The update is not possible; the text is the message to show (a warning titled [`TITLE`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateRefused(pub String);

impl std::fmt::Display for UpdateRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UpdateRefused {}

fn refused(msg: impl Into<String>) -> UpdateRefused {
    UpdateRefused(msg.into())
}

fn file_name(path: &str) -> String {
    Path::new(path).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.to_string())
}

fn has_epub_ext(path: &str) -> bool {
    path.to_lowercase().ends_with(".epub")
}

/// What Update EPUB will do (the confirmation summary).
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct UpdatePlan {
    pub source_path: String,
    pub new_path: String,
    pub output_dir: String,
    pub backup_path: String,
    pub old_chapters: usize,
    pub new_chapters: usize,
    pub kept: usize,
    pub new: usize,
    pub missing: usize,
    pub missing_files: Vec<String>,
    pub old_name: String,
    pub new_name: String,
    pub backup_name: String,
    /// The confirmation text shown before anything changes.
    pub text: String,
}

/// What [`apply_update`] did.
#[derive(Debug, Clone, Serialize)]
pub struct UpdateResult {
    pub plan: UpdatePlan,
    pub backup_path: String,
    /// How the chapter rows were brought to the new spine.
    pub rows: RowRefresh,
    /// The done message (an information box).
    pub message: String,
}

fn chapters(count: usize) -> String {
    format!("{count} chapter{}", if count == 1 { "" } else { "s" })
}

/// The confirmation text (PySide6 `source_update.summary_text`).
pub fn summary_text(plan: &UpdatePlan) -> String {
    let mut lines = vec![
        "Update the source EPUB of this book?".to_string(),
        String::new(),
        format!("Current file: {} ({})", plan.old_name, chapters(plan.old_chapters)),
        format!("New file: {} ({})", plan.new_name, chapters(plan.new_chapters)),
        String::new(),
        format!("Kept (translated chapters found in the new file): {}", plan.kept),
        format!("New chapters (pending): {}", plan.new),
        format!(
            "Missing from the new file: {}{}",
            plan.missing,
            if plan.missing > 0 { " (their translations stay in the output folder)" } else { "" }
        ),
    ];
    if !plan.missing_files.is_empty() {
        let listed = plan.missing_files.iter().take(MISSING_LISTED).cloned().collect::<Vec<_>>().join(", ");
        let more = plan.missing_files.len().saturating_sub(MISSING_LISTED);
        lines.push(format!("  {listed}{}", if more > 0 { format!(" (+{more} more)") } else { String::new() }));
    }
    lines.push(String::new());
    lines.push(format!(
        "The current file is renamed to {} and the new file is copied in under the current name, so the output folder, progress, glossary and history stay with this book.",
        plan.backup_name
    ));
    lines.join("\n")
}

/// `<source>.bak`, or `.bak2`, `.bak3`, ... when that file exists.
pub fn backup_path_for(source: &str) -> String {
    let base = format!("{source}.bak");
    if std::fs::symlink_metadata(&base).is_err() {
        return base;
    }
    (2..).map(|n| format!("{base}{n}")).find(|p| std::fs::symlink_metadata(p).is_err()).unwrap_or(base)
}

fn same_file(a: &str, b: &str) -> bool {
    if let (Ok(x), Ok(y)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        if x == y {
            return true;
        }
    }
    let norm = |p: &str| {
        let abs = std::path::absolute(p).unwrap_or_else(|_| PathBuf::from(p));
        let s = abs.to_string_lossy().replace('\\', "/");
        if cfg!(windows) { s.to_lowercase() } else { s }
    };
    norm(a) == norm(b)
}

/// The EPUB's spine, or None when it is not a readable EPUB (not `.epub`, not a zip, no spine
/// documents).
fn readable_epub(path: &str) -> Option<EpubMetadata> {
    if !has_epub_ext(path) || !Path::new(path).is_file() {
        return None;
    }
    inspect_epub(Path::new(path)).ok().filter(|m| !m.spine.is_empty())
}

/// Why the update cannot run, if it cannot. Checked in this order: no book, the source is not an
/// EPUB, the source is missing, a job runs; with a picked file: it is the current source, it is not
/// a readable EPUB.
pub fn check_refusal(source_path: &str, new_path: Option<&str>, job_running: bool) -> Option<String> {
    if let Some(msg) = source_refusal(source_path) {
        return Some(msg);
    }
    if job_running {
        return Some(REFUSE_RUNNING.to_string());
    }
    let new_path = new_path?;
    if same_file(source_path, new_path) {
        return Some(REFUSE_SAME_FILE.to_string());
    }
    if readable_epub(new_path).is_none() {
        return Some(REFUSE_NOT_EPUB.replace("{name}", &file_name(new_path)));
    }
    None
}

/// A row with progress: anything but "not started".
fn has_progress(row: &ChapterProgress) -> bool {
    !matches!(row.status.as_str(), "" | "unknown" | "pending" | "not_translated")
}

/// The confirmation summary: how many chapters of the new file keep their progress (matched to the
/// book's rows the way [`refresh_chapter_rows`] matches them), how many are new and how many
/// chapters with progress the new file no longer has. Nothing changes.
pub fn plan_update(progress: &ProgressStore, book: &BookRecord, new_path: &str, job_running: bool) -> Result<UpdatePlan, UpdateRefused> {
    read_update(progress, book, new_path, job_running).map(|r| r.0)
}

/// [`plan_update`] with what it read (both spines and the book's rows), so [`compare_update`]
/// reads each file once.
fn read_update(
    progress: &ProgressStore,
    book: &BookRecord,
    new_path: &str,
    job_running: bool,
) -> Result<(UpdatePlan, EpubMetadata, EpubMetadata, Vec<ChapterProgress>), UpdateRefused> {
    if let Some(msg) = check_refusal(&book.source_path, Some(new_path), job_running) {
        return Err(refused(msg));
    }
    let failed = |e: String| refused(FAILED.replace("{error}", &e));
    let old_meta = inspect_epub(Path::new(&book.source_path)).map_err(|e| failed(e.to_string()))?;
    let new_meta = readable_epub(new_path).ok_or_else(|| refused(REFUSE_NOT_EPUB.replace("{name}", &file_name(new_path))))?;
    let (_, rows) = progress.list_chapters(&book.id).map_err(|e| failed(e.to_string()))?;
    let assignment = match_rows_to_spine(&rows, &new_meta.spine);
    let taken: HashSet<usize> = assignment.iter().flatten().copied().collect();
    let kept = assignment.iter().flatten().filter(|&&i| has_progress(&rows[i])).count();
    let missing_files: Vec<String> = rows
        .iter()
        .enumerate()
        .filter(|(i, r)| !taken.contains(i) && has_progress(r))
        .map(|(_, r)| r.source_href.replace('\\', "/").rsplit('/').next().unwrap_or("").to_string())
        .collect();
    let backup_path = backup_path_for(&book.source_path);
    let mut plan = UpdatePlan {
        source_path: book.source_path.clone(),
        new_path: new_path.to_string(),
        output_dir: book.output_folder.clone(),
        old_name: file_name(&book.source_path),
        new_name: file_name(new_path),
        backup_name: file_name(&backup_path),
        backup_path,
        old_chapters: old_meta.spine.len(),
        new_chapters: new_meta.spine.len(),
        kept,
        new: new_meta.spine.len() - kept,
        missing: missing_files.len(),
        missing_files,
        text: String::new(),
    };
    plan.text = summary_text(&plan);
    Ok((plan, old_meta, new_meta, rows))
}

/// Rename the current source to its `.bak`, copy the new file in under the current name and bring
/// the chapter rows to its spine (the same-name replacement refresh). The refusals are checked again
/// (a job may have started while the summary was shown). When the copy fails the original is put
/// back. Nothing is deleted.
pub fn apply_update(
    db: &Db,
    progress: &ProgressStore,
    config: &ConfigStore,
    book: &BookRecord,
    new_path: &str,
    job_running: bool,
) -> Result<UpdateResult, UpdateRefused> {
    let plan = plan_update(progress, book, new_path, job_running)?;
    let failed = |e: String| refused(FAILED.replace("{error}", &e));
    let source = plan.source_path.as_str();
    let backup = backup_path_for(source);
    std::fs::rename(source, &backup).map_err(|e| failed(e.to_string()))?;
    if let Err(e) = std::fs::copy(new_path, source) {
        let _ = std::fs::remove_file(source);
        let _ = std::fs::rename(&backup, source);
        return Err(failed(e.to_string()));
    }
    // the same refresh as a same-name replacement: every byte hashed, rows follow the spine
    let check = check_book_source_with(db, progress, config, book, true, Hashing::Fresh).map_err(|e| failed(e.to_string()))?;
    let rows = match check.rows {
        Some(r) => r,
        // (the new file's fingerprint was this book's already: the rows are still brought to it)
        None => refresh_chapter_rows(db, progress, config, book).map_err(|e| failed(e.to_string()))?,
    };
    let backup_name = file_name(&backup);
    let message = format!("Updated {} from {}.\nThe old file is kept as {backup_name}.", plan.old_name, plan.new_name);
    Ok(UpdateResult { plan, backup_path: backup, rows, message })
}

// ---------------------------------------------------------------------------------------------
// The Progress Manager's "+ Update EPUB" tab: the Current / After update panels
// (PySide6 and Flet: `source_update.current_files` / `compare_update`).
// ---------------------------------------------------------------------------------------------

pub const TAB_TITLE: &str = "+ Update EPUB";
pub const PICK_BUTTON: &str = "Pick new EPUB…";
pub const CURRENT_PANEL: &str = "Current";
pub const AFTER_PANEL: &str = "After update";
pub const LOADING: &str = "Reading the EPUB files…";

/// A Current row before a new EPUB is picked.
pub const STATUS_CURRENT: &str = "";
pub const STATUS_NEW: &str = "new";
pub const STATUS_OVERWRITTEN: &str = "overwritten";
pub const STATUS_DELETED: &str = "deleted";
pub const STATUS_UNCHANGED: &str = "unchanged";
/// Row text colours (green new, orange overwritten, red deleted; the others the default).
pub const COLOUR_NEW: &str = "#2e9e44";
pub const COLOUR_OVERWRITTEN: &str = "#e8890c";
pub const COLOUR_DELETED: &str = "#d93a3a";

/// One HTML/XHTML file of a panel, in spine order.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct FileRow {
    /// The spine href (as the OPF writes it).
    pub name: String,
    /// [`STATUS_NEW`], [`STATUS_OVERWRITTEN`], [`STATUS_DELETED`], [`STATUS_UNCHANGED`] or
    /// [`STATUS_CURRENT`].
    pub status: String,
    /// The matched file's href on the other side ("" when none).
    pub counterpart: String,
    /// The current chapter's status ("" when not started); After-update rows show their matched
    /// current chapter's status.
    pub translation: String,
    /// Spine index.
    pub position: usize,
}

/// The two panels of the tab and their counts.
#[derive(Debug, Clone, Serialize)]
pub struct Comparison {
    pub source_path: String,
    pub new_path: String,
    pub output_dir: String,
    pub current: Vec<FileRow>,
    pub after: Vec<FileRow>,
    /// The plan Update applies (None before a file is picked).
    pub plan: Option<UpdatePlan>,
    pub new: usize,
    pub overwritten: usize,
    pub deleted: usize,
    pub unchanged: usize,
    pub overwritten_translated: usize,
    /// `N new · N overwritten · N deleted · N unchanged` ("" before a pick).
    pub counts_text: String,
    /// The orange warning line ("" when no current file is overwritten).
    pub warning_text: String,
    /// The one confirmation before Update: the counts, the warning, the plan summary.
    pub confirm_text: String,
}

impl Comparison {
    fn finish(mut self) -> Self {
        let count = |rows: &[FileRow], s: &str| rows.iter().filter(|r| r.status == s).count();
        self.new = count(&self.after, STATUS_NEW);
        self.overwritten = count(&self.current, STATUS_OVERWRITTEN);
        self.deleted = count(&self.current, STATUS_DELETED);
        self.unchanged = count(&self.current, STATUS_UNCHANGED);
        self.overwritten_translated =
            self.current.iter().filter(|r| r.status == STATUS_OVERWRITTEN && !r.translation.is_empty()).count();
        if self.overwritten > 0 {
            let n = self.overwritten;
            self.warning_text = format!(
                "Warning: {n} current HTML file{} will be overwritten with different content{}.",
                if n == 1 { "" } else { "s" },
                if self.overwritten_translated > 0 { format!(" ({} translated)", self.overwritten_translated) } else { String::new() }
            );
        }
        if let Some(plan) = &self.plan {
            self.counts_text = format!(
                "{} new · {} overwritten · {} deleted · {} unchanged",
                self.new, self.overwritten, self.deleted, self.unchanged
            );
            let mut head = self.counts_text.clone();
            if !self.warning_text.is_empty() {
                head.push('\n');
                head.push_str(&self.warning_text);
            }
            self.confirm_text = format!("{head}\n\n{}", plan.text);
        }
        self
    }
}

/// `{member: (crc32, size)}` of a zip, from its central directory: the CRC-32 the zip stores for
/// every member fingerprints the file bytes without decompressing anything.
fn zip_fingerprints(path: &str) -> std::collections::HashMap<String, (u32, u64)> {
    let mut out = std::collections::HashMap::new();
    let Ok(file) = std::fs::File::open(path) else { return out };
    let Ok(mut zip) = zip::ZipArchive::new(file) else { return out };
    for i in 0..zip.len() {
        if let Ok(f) = zip.by_index_raw(i) {
            if let (false, Ok(name)) = (f.is_dir(), f.name()) {
                out.insert(name.into_owned(), (f.crc32(), f.size()));
            }
        }
    }
    out
}

fn fingerprint(members: &std::collections::HashMap<String, (u32, u64)>, path: &str) -> Option<(u32, u64)> {
    members.get(path).copied().or_else(|| {
        let folded = path.to_lowercase();
        members.iter().find(|(k, _)| k.to_lowercase() == folded).map(|(_, v)| *v)
    })
}

fn casefold_basename(path: &str) -> String {
    path.replace('\\', "/").rsplit('/').next().unwrap_or("").to_lowercase()
}

fn file_rows(spine: &[glossarion_core::epub::SpineChapter]) -> Vec<FileRow> {
    spine
        .iter()
        .enumerate()
        .map(|(i, ch)| FileRow {
            name: ch.href.clone(),
            status: STATUS_CURRENT.to_string(),
            counterpart: String::new(),
            translation: String::new(),
            position: i,
        })
        .collect()
}

/// `old index -> new index`: the same file in both EPUBs. First the documents that take over the
/// same chapter row (Update EPUB's own matching, [`match_rows_to_spine`]), then the exact path
/// inside the EPUB, then the file name (case-folded) when it is unique on both sides.
fn match_files(
    rows: &[ChapterProgress],
    old: &[glossarion_core::epub::SpineChapter],
    new: &[glossarion_core::epub::SpineChapter],
) -> Vec<(usize, usize)> {
    let mut pairs: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut taken: HashSet<usize> = HashSet::new();
    // only rows with progress, as the PySide6 / Flet matching
    let old_by_row: std::collections::HashMap<usize, usize> = match_rows_to_spine(rows, old)
        .into_iter()
        .enumerate()
        .filter_map(|(i, r)| r.filter(|&r| has_progress(&rows[r])).map(|r| (r, i)))
        .collect();
    for (j, r) in match_rows_to_spine(rows, new).into_iter().enumerate() {
        let Some(r) = r.filter(|&r| has_progress(&rows[r])) else { continue };
        if let Some(&i) = old_by_row.get(&r) {
            if !pairs.contains_key(&i) && !taken.contains(&j) {
                pairs.insert(i, j);
                taken.insert(j);
            }
        }
    }
    let mut by_path: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (i, ch) in old.iter().enumerate() {
        if !pairs.contains_key(&i) {
            by_path.entry(ch.full_path.as_str()).or_insert(i);
        }
    }
    for (j, ch) in new.iter().enumerate() {
        if taken.contains(&j) {
            continue;
        }
        if let Some(&i) = by_path.get(ch.full_path.as_str()) {
            if !pairs.contains_key(&i) {
                pairs.insert(i, j);
                taken.insert(j);
            }
        }
    }
    let mut new_base_count: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for ch in new {
        *new_base_count.entry(casefold_basename(&ch.full_path)).or_default() += 1;
    }
    for (j, ch) in new.iter().enumerate() {
        let base = casefold_basename(&ch.full_path);
        if taken.contains(&j) || new_base_count.get(&base) != Some(&1) {
            continue;
        }
        let candidates: Vec<usize> =
            (0..old.len()).filter(|i| !pairs.contains_key(i) && casefold_basename(&old[*i].full_path) == base).collect();
        if candidates.len() == 1 {
            pairs.insert(candidates[0], j);
            taken.insert(j);
        }
    }
    let mut out: Vec<(usize, usize)> = pairs.into_iter().collect();
    out.sort_unstable();
    out
}

/// `spine index -> status` of the current source's rows with progress.
fn translations(rows: &[ChapterProgress], spine: &[glossarion_core::epub::SpineChapter]) -> Vec<String> {
    match_rows_to_spine(rows, spine)
        .into_iter()
        .map(|r| r.map(|r| &rows[r]).filter(|r| has_progress(r)).map(|r| r.status.clone()).unwrap_or_default())
        .collect()
}

/// The book-side refusals: no book, the source is not an EPUB, the source is missing.
fn source_refusal(source_path: &str) -> Option<String> {
    if source_path.trim().is_empty() {
        return Some(REFUSE_NO_BOOK.to_string());
    }
    if !has_epub_ext(source_path) {
        return Some(REFUSE_SOURCE_NOT_EPUB.replace("{name}", &file_name(source_path)));
    }
    if !Path::new(source_path).is_file() {
        return Some(REFUSE_SOURCE_MISSING.replace("{path}", source_path));
    }
    None
}

/// The Current panel alone (before a new EPUB is picked): the source's spine documents with their
/// translation status. Refuses when the book is not an EPUB or its file is missing (a running job
/// does not stop the preview).
pub fn current_files(progress: &ProgressStore, book: &BookRecord) -> Result<Comparison, UpdateRefused> {
    if let Some(msg) = source_refusal(&book.source_path) {
        return Err(refused(msg));
    }
    let failed = |e: String| refused(FAILED.replace("{error}", &e));
    let meta = inspect_epub(Path::new(&book.source_path)).map_err(|e| failed(e.to_string()))?;
    let (_, rows) = progress.list_chapters(&book.id).map_err(|e| failed(e.to_string()))?;
    let mut current = file_rows(&meta.spine);
    for (row, t) in current.iter_mut().zip(translations(&rows, &meta.spine)) {
        row.translation = t;
    }
    Ok(Comparison {
        source_path: book.source_path.clone(),
        new_path: String::new(),
        output_dir: book.output_folder.clone(),
        current,
        after: Vec::new(),
        plan: None,
        new: 0,
        overwritten: 0,
        deleted: 0,
        unchanged: 0,
        overwritten_translated: 0,
        counts_text: String::new(),
        warning_text: String::new(),
        confirm_text: String::new(),
    }
    .finish())
}

/// Both panels for `new_path`, with the plan Update applies. Current rows are deleted (gone after
/// the update), overwritten (the same file with different bytes) or unchanged; After-update rows
/// are new, overwritten or unchanged. Refuses exactly like [`plan_update`]. Reads the zip
/// directories only (no HTML is parsed).
pub fn compare_update(progress: &ProgressStore, book: &BookRecord, new_path: &str, job_running: bool) -> Result<Comparison, UpdateRefused> {
    let (plan, old_meta, new_meta, rows) = read_update(progress, book, new_path, job_running)?;
    let old_members = zip_fingerprints(&book.source_path);
    let new_members = zip_fingerprints(new_path);
    let mut current = file_rows(&old_meta.spine);
    let mut after = file_rows(&new_meta.spine);
    for (row, t) in current.iter_mut().zip(translations(&rows, &old_meta.spine)) {
        row.translation = t;
        row.status = STATUS_DELETED.to_string();
    }
    for row in after.iter_mut() {
        row.status = STATUS_NEW.to_string();
    }
    for (i, j) in match_files(&rows, &old_meta.spine, &new_meta.spine) {
        let same = fingerprint(&old_members, &old_meta.spine[i].full_path) == fingerprint(&new_members, &new_meta.spine[j].full_path);
        let status = if same { STATUS_UNCHANGED } else { STATUS_OVERWRITTEN };
        current[i].status = status.to_string();
        after[j].status = status.to_string();
        current[i].counterpart = after[j].name.clone();
        after[j].counterpart = current[i].name.clone();
        after[j].translation = current[i].translation.clone();
    }
    Ok(Comparison {
        source_path: book.source_path.clone(),
        new_path: new_path.to_string(),
        output_dir: plan.output_dir.clone(),
        current,
        after,
        plan: Some(plan),
        new: 0,
        overwritten: 0,
        deleted: 0,
        unchanged: 0,
        overwritten_translated: 0,
        counts_text: String::new(),
        warning_text: String::new(),
        confirm_text: String::new(),
    }
    .finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_epub(path: &Path, docs: &[&str]) {
        write_epub_with(path, docs, "Text/", &[]);
    }

    /// `folder`: where the documents sit under OEBPS; `changed`: documents with other text.
    fn write_epub_with(path: &Path, docs: &[&str], folder: &str, changed: &[&str]) {
        let mut zw = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        zw.start_file("META-INF/container.xml", o).unwrap();
        zw.write_all(br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#).unwrap();
        let manifest: String = docs.iter().map(|d| format!(r#"<item id="{d}" href="{folder}{d}.xhtml" media-type="application/xhtml+xml"/>"#)).collect();
        let spine: String = docs.iter().map(|d| format!(r#"<itemref idref="{d}"/>"#)).collect();
        zw.start_file("OEBPS/content.opf", o).unwrap();
        zw.write_all(format!("<package><manifest>{manifest}</manifest><spine>{spine}</spine></package>").as_bytes()).unwrap();
        for d in docs {
            zw.start_file(format!("OEBPS/{folder}{d}.xhtml"), o).unwrap();
            let text = if changed.contains(d) { "revised" } else { "text" };
            zw.write_all(format!("<html><body><h1>{d}</h1><p>{d} {text}</p></body></html>").as_bytes()).unwrap();
        }
        zw.finish().unwrap();
    }

    fn panel(rows: &[FileRow]) -> Vec<(String, String, String, String)> {
        rows.iter().map(|r| (r.name.clone(), r.status.clone(), r.counterpart.clone(), r.translation.clone())).collect()
    }

    fn row(name: &str, status: &str, counterpart: &str, translation: &str) -> (String, String, String, String) {
        (name.into(), status.into(), counterpart.into(), translation.into())
    }

    #[test]
    fn current_files_lists_the_spine_with_translation() {
        let f = fixture();
        let c = current_files(&f.progress, &f.book).unwrap();
        assert!(c.plan.is_none() && c.after.is_empty());
        assert_eq!(
            panel(&c.current),
            vec![
                row("Text/c1.xhtml", "", "", "completed"),
                row("Text/c2.xhtml", "", "", "completed"),
                row("Text/c3.xhtml", "", "", "completed"),
            ]
        );
        assert_eq!((c.counts_text.as_str(), c.warning_text.as_str(), c.confirm_text.as_str()), ("", "", ""));
        // a running job does not stop the preview; a missing source does
        let mut gone = f.book.clone();
        gone.source_path = f.dir.join("gone.epub").to_string_lossy().into_owned();
        assert!(current_files(&f.progress, &gone).unwrap_err().0.starts_with("This book's source EPUB was not found:\n"));
    }

    #[test]
    fn compare_marks_new_overwritten_deleted_unchanged() {
        let f = fixture();
        let p = f.dir.join("Novel 1-5 revised.epub");
        write_epub_with(&p, &["c1", "c3", "c4", "c5", "c6"], "Text/", &["c3"]);
        let new_path = p.to_string_lossy().into_owned();
        let c = compare_update(&f.progress, &f.book, &new_path, false).unwrap();
        assert_eq!(
            panel(&c.current),
            vec![
                row("Text/c1.xhtml", "unchanged", "Text/c1.xhtml", "completed"),
                row("Text/c2.xhtml", "deleted", "", "completed"),
                row("Text/c3.xhtml", "overwritten", "Text/c3.xhtml", "completed"),
            ]
        );
        assert_eq!(
            panel(&c.after),
            vec![
                row("Text/c1.xhtml", "unchanged", "Text/c1.xhtml", "completed"),
                row("Text/c3.xhtml", "overwritten", "Text/c3.xhtml", "completed"),
                row("Text/c4.xhtml", "new", "", ""),
                row("Text/c5.xhtml", "new", "", ""),
                row("Text/c6.xhtml", "new", "", ""),
            ]
        );
        assert_eq!((c.new, c.overwritten, c.deleted, c.unchanged, c.overwritten_translated), (3, 1, 1, 1, 1));
        assert_eq!(c.counts_text, "3 new · 1 overwritten · 1 deleted · 1 unchanged");
        assert_eq!(c.warning_text, "Warning: 1 current HTML file will be overwritten with different content (1 translated).");
        let plan = plan_update(&f.progress, &f.book, &new_path, false).unwrap();
        assert_eq!(c.plan.as_ref(), Some(&plan));
        assert_eq!(c.confirm_text, format!("{}\n{}\n\n{}", c.counts_text, c.warning_text, plan.text));
        assert!(!Path::new(&plan.backup_path).exists(), "comparing changes nothing");
    }

    #[test]
    fn compare_only_added_files_has_no_warning_and_matches_moved_files_by_name() {
        let f = fixture();
        let c = compare_update(&f.progress, &f.book, &newer(&f), false).unwrap();
        assert_eq!(c.counts_text, "3 new · 0 overwritten · 1 deleted · 2 unchanged");
        assert_eq!(c.warning_text, "");
        assert!(c.confirm_text.starts_with(&format!("{}\n\n", c.counts_text)));
        // the same documents in another folder, one of them changed, no chapter rows to go by
        let empty = ProgressStore::new(Db::open_in_memory().unwrap());
        let p = f.dir.join("Novel moved.epub");
        write_epub_with(&p, &["c1", "c2", "c3"], "", &["c2"]);
        let c = compare_update(&empty, &f.book, &p.to_string_lossy(), false).unwrap();
        assert_eq!(
            panel(&c.current),
            vec![
                row("Text/c1.xhtml", "unchanged", "c1.xhtml", ""),
                row("Text/c2.xhtml", "overwritten", "c2.xhtml", ""),
                row("Text/c3.xhtml", "unchanged", "c3.xhtml", ""),
            ]
        );
        assert_eq!(c.warning_text, "Warning: 1 current HTML file will be overwritten with different content.");
        // refusals as plan_update
        assert_eq!(compare_update(&f.progress, &f.book, &f.book.source_path, false).unwrap_err().0, REFUSE_SAME_FILE);
        assert_eq!(compare_update(&f.progress, &f.book, &p.to_string_lossy(), true).unwrap_err().0, REFUSE_RUNNING);
    }

    struct Fixture {
        _tmp: tempfile::TempDir,
        dir: PathBuf,
        db: Db,
        config: ConfigStore,
        progress: ProgressStore,
        book: BookRecord,
    }

    /// "Novel 1-3.epub", its three chapters translated, an output file each.
    fn fixture() -> Fixture {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_path_buf();
        let db = Db::open_in_memory().unwrap();
        let config = ConfigStore::new(db.clone());
        let progress = ProgressStore::new(db.clone());
        let source = dir.join("Novel 1-3.epub");
        write_epub(&source, &["c1", "c2", "c3"]);
        let out = dir.join("Novel 1-3");
        std::fs::create_dir_all(&out).unwrap();
        let book = BookRecord {
            id: "b1".into(),
            title: "Novel".into(),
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
        let meta = inspect_epub(&source).unwrap();
        for ch in &meta.spine {
            let output_file = glossarion_core::epub::sanitize_chapter_filename(ch.spine_index, &ch.title);
            std::fs::write(out.join(&output_file), format!("<p>translated {}</p>", ch.href)).unwrap();
            progress
                .upsert_chapter(&ChapterProgress {
                    book_id: "b1".into(),
                    key: format!("{}", ch.spine_index + 1),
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
                })
                .unwrap();
            progress.mark_status("b1", &format!("{}", ch.spine_index + 1), "completed", "m").unwrap();
        }
        crate::source_check::record_import_fingerprint(&db, &book).unwrap();
        Fixture { _tmp: tmp, dir, db, config, progress, book }
    }

    /// The newer edition under another name: c2 dropped, c4-c6 added.
    fn newer(f: &Fixture) -> String {
        let p = f.dir.join("Novel 1-5.epub");
        write_epub(&p, &["c1", "c3", "c4", "c5", "c6"]);
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn the_plan_counts_kept_new_and_missing_chapters() {
        let f = fixture();
        let new_path = newer(&f);
        let plan = plan_update(&f.progress, &f.book, &new_path, false).unwrap();
        assert_eq!((plan.old_chapters, plan.new_chapters), (3, 5));
        assert_eq!((plan.kept, plan.new, plan.missing), (2, 3, 1));
        assert_eq!(plan.missing_files, vec!["c2.xhtml".to_string()]);
        assert_eq!(plan.backup_name, "Novel 1-3.epub.bak");
        assert_eq!(
            plan.text,
            [
                "Update the source EPUB of this book?",
                "",
                "Current file: Novel 1-3.epub (3 chapters)",
                "New file: Novel 1-5.epub (5 chapters)",
                "",
                "Kept (translated chapters found in the new file): 2",
                "New chapters (pending): 3",
                "Missing from the new file: 1 (their translations stay in the output folder)",
                "  c2.xhtml",
                "",
                "The current file is renamed to Novel 1-3.epub.bak and the new file is copied in under the current name, so the output folder, progress, glossary and history stay with this book.",
            ]
            .join("\n")
        );
        // nothing changed
        assert!(!Path::new(&plan.backup_path).exists());
        assert_eq!(f.progress.list_chapters("b1").unwrap().1.len(), 3);
    }

    #[test]
    fn apply_keeps_translated_chapters_and_adds_the_new_ones_as_pending() {
        let f = fixture();
        let new_path = newer(&f);
        let before = std::fs::read(&f.book.source_path).unwrap();
        let res = apply_update(&f.db, &f.progress, &f.config, &f.book, &new_path, false).unwrap();
        assert_eq!(res.message, "Updated Novel 1-3.epub from Novel 1-5.epub.\nThe old file is kept as Novel 1-3.epub.bak.");
        assert_eq!(std::fs::read(&res.backup_path).unwrap(), before, "the .bak is the old source");
        assert_eq!(std::fs::read(&f.book.source_path).unwrap(), std::fs::read(&new_path).unwrap());
        assert!(Path::new(&new_path).is_file(), "the picked file stays");
        assert_eq!(res.rows, RowRefresh { kept: 2, added: 3, removed: 1, chunks_cleared: 0 });
        let (_, rows) = f.progress.list_chapters("b1").unwrap();
        let view: Vec<(String, String, String)> = rows.iter().map(|r| (r.key.clone(), r.source_href.clone(), r.status.clone())).collect();
        assert_eq!(
            view,
            vec![
                ("1".to_string(), "OEBPS/Text/c1.xhtml".to_string(), "completed".to_string()),
                ("3".to_string(), "OEBPS/Text/c3.xhtml".to_string(), "completed".to_string()),
                ("4".to_string(), "OEBPS/Text/c4.xhtml".to_string(), "pending".to_string()),
                ("5".to_string(), "OEBPS/Text/c5.xhtml".to_string(), "pending".to_string()),
                ("6".to_string(), "OEBPS/Text/c6.xhtml".to_string(), "pending".to_string()),
            ]
        );
        for r in rows.iter().filter(|r| r.status == "completed") {
            assert!(Path::new(&f.book.output_folder).join(&r.output_file).is_file());
        }
        // the dropped chapter's translation stays in the output folder
        let dropped = glossarion_core::epub::sanitize_chapter_filename(1, &inspect_epub(Path::new(&res.backup_path)).unwrap().spine[1].title);
        assert!(Path::new(&f.book.output_folder).join(dropped).is_file());
        assert_eq!(f.db.get_book("b1").unwrap().unwrap().total_chapters, 5);
    }

    #[test]
    fn a_second_update_numbers_its_backup() {
        let f = fixture();
        let new_path = newer(&f);
        apply_update(&f.db, &f.progress, &f.config, &f.book, &new_path, false).unwrap();
        let newest = f.dir.join("Novel 1-7.epub");
        write_epub(&newest, &["c1", "c3", "c4", "c5", "c6", "c7", "c8"]);
        let res = apply_update(&f.db, &f.progress, &f.config, &f.book, &newest.to_string_lossy(), false).unwrap();
        assert!(res.backup_path.ends_with("Novel 1-3.epub.bak2"), "{}", res.backup_path);
        assert!(Path::new(&format!("{}.bak", f.book.source_path)).is_file());
        assert_eq!(f.progress.list_chapters("b1").unwrap().1.len(), 7);
        assert_eq!(backup_path_for(&f.book.source_path), format!("{}.bak3", f.book.source_path));
    }

    #[test]
    fn refusals() {
        let f = fixture();
        let new_path = newer(&f);
        let src = f.book.source_path.clone();
        assert_eq!(check_refusal("", None, false).as_deref(), Some(REFUSE_NO_BOOK));
        assert_eq!(check_refusal("C:/x/book.txt", None, false).unwrap(), "Update EPUB works on EPUB books only: book.txt");
        assert!(check_refusal(&f.dir.join("gone.epub").to_string_lossy(), None, false).unwrap().starts_with("This book's source EPUB was not found:\n"));
        assert_eq!(check_refusal(&src, Some(&new_path), true).as_deref(), Some(REFUSE_RUNNING));
        assert_eq!(check_refusal(&src, Some(&src), false).as_deref(), Some(REFUSE_SAME_FILE));
        let text = f.dir.join("notes.epub");
        std::fs::write(&text, "not a zip").unwrap();
        assert_eq!(check_refusal(&src, Some(&text.to_string_lossy()), false).unwrap(), "The picked file is not a readable EPUB:\nnotes.epub");
        let txt = f.dir.join("Novel.txt");
        std::fs::write(&txt, "x").unwrap();
        assert!(check_refusal(&src, Some(&txt.to_string_lossy()), false).unwrap().starts_with("The picked file is not a readable EPUB"));
        assert_eq!(check_refusal(&src, Some(&new_path), false), None);
        // a refused apply changes nothing
        let err = apply_update(&f.db, &f.progress, &f.config, &f.book, &new_path, true).unwrap_err();
        assert_eq!(err.0, REFUSE_RUNNING);
        assert!(!Path::new(&format!("{src}.bak")).exists());
        assert_eq!(f.progress.list_chapters("b1").unwrap().1.len(), 3);
    }
}
