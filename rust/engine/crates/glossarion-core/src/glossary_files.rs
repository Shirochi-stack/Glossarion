//! Glossary files beside the per-book SQLite glossary, as PySide6 keeps them
//! (`glossary_files.py`, `glossary_paths.py`, `glossary_document.py`, `run_env.py`):
//!
//! - the shared `Glossary/` folder (`<output_directory>/Glossary` with "Default Output Folder
//!   Override", else `Glossary/` in the app folder) and each book's `Glossary/<book>/<book>_glossary.csv`,
//!   the file auto-mapping and the unified glossary read;
//! - the Glossary Editor's JSON backups in `Backups/` next to the glossary file
//!   (`<stem>_<operation>_<YYYYMMDD_HHMMSS>.json`): Backup Now ("manual") is pruned to
//!   `glossary_max_manual_backups`, every other operation to `glossary_max_backups`, each kind on
//!   its own (`create_glossary_backup`, `clean_old_backups`, `glossary_backup_limit`), and the
//!   restore list (`editor_backup_rows`, `backup_operation_label`);
//! - "Save Glossary Backup in Output" (`save_glossary_in_output`): the extraction's glossary files
//!   are also copied into `<book output>/Glossary_Backup/` (`_mirror_glossary_outputs_to_backup`);
//! - `_has_glossary_data`: a header-only or empty glossary file is not used.
use crate::config::ConfigStore;
use crate::glossary::GlossaryTerm;
use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use sha1::{Digest, Sha1};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

static APP_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Tell the glossary files where the app folder is (PySide6's `_get_app_dir()`): the shared
/// `Glossary/` folder lives in it unless "Default Output Folder Override" is set.
pub fn set_app_dir(dir: impl Into<PathBuf>) {
    if let Ok(mut g) = APP_DIR.lock() {
        *g = Some(dir.into());
    }
}

/// The app folder set by [`set_app_dir`], if any.
pub fn app_dir() -> Option<PathBuf> {
    APP_DIR.lock().ok().and_then(|g| g.clone())
}

const WINDOWS_RESERVED_NAMES: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

/// `glossary_paths.sanitize_glossary_folder_name`: a book title safe as a folder name (Unicode kept).
pub fn sanitize_glossary_folder_name(name: &str) -> String {
    let cleaned: String = name
        .trim()
        .chars()
        .map(|ch| {
            if (ch as u32) < 32 || "<>:\"/\\|?*".contains(ch) {
                '_'
            } else {
                ch
            }
        })
        .collect();
    let mut folder = cleaned.trim_matches(|c| c == ' ' || c == '.').to_string();
    while folder.contains("__") {
        folder = folder.replace("__", "_");
    }
    if folder.is_empty() {
        folder = "book".into();
    }
    if WINDOWS_RESERVED_NAMES.contains(&folder.to_uppercase().as_str()) {
        folder = format!("{folder}_book");
    }
    let cut: String = folder.chars().take(150).collect();
    let cut = cut.trim_end_matches([' ', '.']).to_string();
    if cut.is_empty() {
        "book".into()
    } else {
        cut
    }
}

/// The file stem of a source path (`os.path.splitext(os.path.basename(p))[0]`).
pub fn source_stem(source_path: &str) -> String {
    Path::new(source_path.trim())
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The configured "Default Output Folder Override" (`output_directory`), if set.
pub fn output_directory(cfg: &ConfigStore) -> Option<PathBuf> {
    cfg.get_str("output_directory")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// `glossary_document.unified_glossary_shared_dir` / `run_env._glossary_shared_dir`: the shared
/// `Glossary/` folder, under the output override when there is one, else under the app folder.
pub fn shared_glossary_dir(cfg: &ConfigStore) -> Option<PathBuf> {
    if let Some(dir) = output_directory(cfg) {
        return Some(dir.join("Glossary"));
    }
    app_dir().map(|d| d.join("Glossary"))
}

/// The Glossary folders auto-mapping searches, in order (`_guess_glossary_for_input_file`): the
/// output override's `Glossary/`, then the app folder's.
pub fn glossary_search_dirs(cfg: &ConfigStore) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    if let Some(dir) = output_directory(cfg) {
        out.push(dir.join("Glossary"));
    }
    if let Some(app) = app_dir() {
        let p = app.join("Glossary");
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// `get_book_glossary_dir`: `Glossary/<book>/`.
pub fn book_glossary_dir(shared: &Path, book_name: &str) -> PathBuf {
    shared.join(sanitize_glossary_folder_name(book_name))
}

/// The book's glossary file in the shared folder: `Glossary/<book>/<book>_glossary.csv`.
pub fn book_glossary_file(shared: &Path, stem: &str) -> PathBuf {
    book_glossary_dir(shared, stem).join(format!("{stem}_glossary.csv"))
}

/// The glossary files an output folder's book may have of its own (`Glossary/<book>/<book>_glossary.csv`): beside
/// the output folder, then under the app folder (PySide6 `own_book_glossaries`).
pub fn own_book_glossaries(output_folder: &Path) -> Vec<PathBuf> {
    let Some(book) = output_folder.file_name().map(|s| s.to_string_lossy().into_owned()) else { return Vec::new() };
    [output_folder.parent().map(Path::to_path_buf), app_dir()]
        .into_iter()
        .flatten()
        .map(|root| book_glossary_file(&root.join("Glossary"), &book))
        .collect()
}

/// The folder of the book's own glossary, when there is one (PySide6 `drive_sync_core.book_glossary_folder`).
pub fn book_glossary_folder(output_folder: &Path) -> Option<PathBuf> {
    own_book_glossaries(output_folder).iter().filter_map(|f| f.parent()).find(|d| d.is_dir()).map(Path::to_path_buf)
}

/// The JSON data the Glossary Editor keeps for a list glossary (what a backup holds): one object
/// per entry with the CSV columns.
pub fn entries_data(terms: &[GlossaryTerm]) -> Value {
    Value::Array(
        terms
            .iter()
            .map(|t| {
                let mut row = serde_json::Map::new();
                row.insert("type".into(), json!(t.category));
                row.insert("raw_name".into(), json!(t.source));
                row.insert("translated_name".into(), json!(t.translation));
                row.insert("gender".into(), json!(t.gender));
                row.insert("description".into(), json!(t.note));
                if !t.aliases.is_empty() {
                    row.insert("aliases".into(), json!(t.aliases));
                }
                Value::Object(row)
            })
            .collect(),
    )
}

/// `TransateKRtoEN._has_glossary_data`: a CSV / TXT / MD file needs a data line after its first
/// line, a JSON file at least one entry; any other file only has to be non-empty.
pub fn has_glossary_data(path: &Path) -> bool {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "csv" | "txt" | "md" => std::fs::read(path)
            .map(|b| {
                String::from_utf8_lossy(&b)
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .count()
                    > 1
            })
            .unwrap_or(false),
        "json" => std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(s.trim_start_matches('\u{FEFF}')).ok())
            .map(|v| match v {
                Value::Object(m) => match m.get("entries") {
                    Some(Value::Object(e)) => !e.is_empty(),
                    _ => !m.is_empty(),
                },
                Value::Array(a) => !a.is_empty(),
                _ => false,
            })
            .unwrap_or(false),
        _ => std::fs::metadata(path).map(|m| m.len() > 0).unwrap_or(false),
    }
}

// ---------------------------------------------------------------------------------------------
// Glossary Editor backups
// ---------------------------------------------------------------------------------------------

/// Backup Now.
pub const MANUAL_BACKUP: &str = "manual";
/// Made before an editor modification or after an extraction.
pub const AUTO_BACKUP: &str = "auto";

/// `backup_kind`: "manual" for Backup Now, "auto" for every other operation.
pub fn backup_kind(operation: &str) -> &'static str {
    if operation == MANUAL_BACKUP {
        MANUAL_BACKUP
    } else {
        AUTO_BACKUP
    }
}

/// `parse_backup_name`: `(operation, "YYYYMMDD_HHMMSS")` when `file_name` is a backup of the glossary
/// file `original_name` (a name or a path), else None.
pub fn parse_backup_name(original_name: &str, file_name: &str) -> Option<(String, String)> {
    let stem = Path::new(original_name)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let prefix = format!("{stem}_");
    let rest = file_name.strip_suffix(".json")?;
    if !file_name.starts_with(&prefix) {
        return None;
    }
    // `_(\d{8}_\d{6})\.json$`
    let bytes = rest.as_bytes();
    if bytes.len() < 16 {
        return None;
    }
    let stamp_start = bytes.len() - 15;
    let sb = &bytes[stamp_start..];
    let well_formed = sb[..8].iter().all(u8::is_ascii_digit)
        && sb[8] == b'_'
        && sb[9..].iter().all(u8::is_ascii_digit)
        && bytes[stamp_start - 1] == b'_';
    // The stamp must start after the prefix (an operation of at least one character).
    if !well_formed || stamp_start - 1 <= prefix.len() {
        return None;
    }
    // Every byte checked above is ASCII, so these offsets are character boundaries.
    Some((
        rest[prefix.len()..stamp_start - 1].to_string(),
        rest[stamp_start..].to_string(),
    ))
}

/// `glossary_backup_limit`: how many backups of the operation's kind are kept (0 or less: no limit).
/// A config without the manual limit keeps its one automatic number for both kinds.
pub fn glossary_backup_limit(cfg: &ConfigStore, operation: &str) -> i64 {
    let read = |key: &str| -> Option<i64> {
        let v = cfg.get(key).ok().flatten()?;
        v.as_i64()
            .or_else(|| v.as_f64().map(|f| f as i64))
            .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
    };
    if backup_kind(operation) == MANUAL_BACKUP {
        if let Ok(Some(_)) = cfg.get("glossary_max_manual_backups") {
            return read("glossary_max_manual_backups").unwrap_or(50);
        }
    }
    read("glossary_max_backups").unwrap_or(50)
}

/// `clean_old_backups`: remove the oldest backups of the operation's kind (each kind on its own when
/// `operation` is None) beyond `max_backups`, oldest first by the time in the name. Returns the
/// removed file names.
pub fn clean_old_backups(
    backup_dir: &Path,
    original_name: &str,
    max_backups: usize,
    operation: Option<&str>,
) -> Vec<String> {
    let kinds: Vec<&str> = match operation {
        Some(op) => vec![backup_kind(op)],
        None => vec![MANUAL_BACKUP, AUTO_BACKUP],
    };
    let Ok(rd) = std::fs::read_dir(backup_dir) else {
        return Vec::new();
    };
    let mut by_kind: std::collections::HashMap<&str, Vec<(String, String)>> = Default::default();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if let Some((op, stamp)) = parse_backup_name(original_name, &name) {
            let kind = backup_kind(&op);
            if kinds.contains(&kind) {
                by_kind.entry(kind).or_default().push((stamp, name));
            }
        }
    }
    let mut removed = Vec::new();
    for kind in kinds {
        let Some(list) = by_kind.get_mut(kind) else {
            continue;
        };
        list.sort();
        while list.len() > max_backups {
            let (_, old) = list.remove(0);
            if std::fs::remove_file(backup_dir.join(&old)).is_ok() {
                removed.push(old);
            }
        }
    }
    removed
}

/// `editor_backup_dir`: `Backups` next to the glossary file.
pub fn editor_backup_dir(glossary_path: &Path) -> PathBuf {
    glossary_path
        .parent()
        .map(|p| p.join("Backups"))
        .unwrap_or_else(|| PathBuf::from("Backups"))
}

/// What `create_glossary_backup` did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackupOutcome {
    /// The backup was written (its path) and these old ones were pruned.
    Written(PathBuf, Vec<String>),
    /// Nothing to back up, or automatic backups are off: the caller may go ahead.
    Skipped,
}

/// `create_glossary_backup`: write the glossary's data to
/// `Backups/<stem>_<operation>_<YYYYMMDD_HHMMSS>.json` next to `glossary_path`, then prune that kind to
/// its limit. Backup Now always writes; any other operation only with "Enable Automatic Backups
/// Before Modifications" (`glossary_auto_backup`, default on).
pub fn create_glossary_backup(
    cfg: &ConfigStore,
    glossary_path: &Path,
    data: &Value,
    operation: &str,
) -> Result<BackupOutcome> {
    if operation != MANUAL_BACKUP && !cfg.get_bool_any(&["glossary_auto_backup"], true) {
        return Ok(BackupOutcome::Skipped);
    }
    let empty = match data {
        Value::Array(a) => a.is_empty(),
        Value::Object(m) => m.is_empty(),
        Value::Null => true,
        _ => false,
    };
    if empty || glossary_path.as_os_str().is_empty() {
        return Ok(BackupOutcome::Skipped);
    }
    let original_name = glossary_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "glossary.csv".into());
    let stem = Path::new(&original_name)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "glossary".into());
    let backup_dir = editor_backup_dir(glossary_path);
    std::fs::create_dir_all(&backup_dir)
        .with_context(|| format!("Failed to create backup directory {}", backup_dir.display()))?;
    let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S").to_string();
    let path = backup_dir.join(format!("{stem}_{operation}_{stamp}.json"));
    std::fs::write(&path, serde_json::to_string_pretty(data)?)?;
    let limit = glossary_backup_limit(cfg, operation);
    let removed = if limit > 0 {
        clean_old_backups(&backup_dir, &original_name, limit as usize, Some(operation))
    } else {
        Vec::new()
    };
    Ok(BackupOutcome::Written(path, removed))
}

/// One row of the restore list (`editor_backup_rows`).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct BackupRow {
    pub path: String,
    pub name: String,
    /// `manual`, `auto` or `other` (a file starting with the glossary's name, not named like a backup).
    pub kind: String,
    pub operation: String,
    /// The operation in words (`backup_operation_label`).
    pub label: String,
    /// Seconds since the epoch: the time in the name, else the file's own time.
    pub time: f64,
    pub size: u64,
}

/// `backup_operation_label`: a backup's operation in words; an unknown one as it is.
pub fn backup_operation_label(operation: &str) -> String {
    let fixed = [
        ("manual", "Backup Now"),
        ("before_save", "Before Save"),
        ("before_export", "Before Convert Format"),
        ("before_clean", "Before Clean Empty Fields"),
        ("before_restore", "Before Restore Backup"),
        ("after_extraction", "After glossary extraction"),
        ("after_extraction_stopped", "After stopped glossary extraction"),
        ("after_extraction_partial", "After incomplete glossary extraction"),
    ];
    if let Some((_, label)) = fixed.iter().find(|(op, _)| *op == operation) {
        return (*label).to_string();
    }
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if let Some(n) = operation.strip_prefix("before_delete_").filter(|n| digits(n)) {
        return format!("Before deleting {n} entries");
    }
    if let Some(n) = operation
        .strip_prefix("before_remove_")
        .and_then(|r| r.strip_suffix("_dupes"))
        .filter(|n| digits(n))
    {
        return format!("Before removing {n} duplicates");
    }
    if let Some(n) = operation.strip_prefix("before_trim_").filter(|n| digits(n)) {
        return format!("Before trimming {n} entries");
    }
    if let Some(n) = operation.strip_prefix("before_filter_remove_").filter(|n| digits(n)) {
        return format!("Before filtering out {n} entries");
    }
    operation.to_string()
}

fn stamp_seconds(stamp: &str) -> Option<f64> {
    let dt = chrono::NaiveDateTime::parse_from_str(stamp, "%Y%m%d_%H%M%S").ok()?;
    use chrono::TimeZone;
    chrono::Local
        .from_local_datetime(&dt)
        .earliest()
        .map(|t| t.timestamp() as f64)
}

/// `editor_backup_rows`: this glossary's backups (`<stem>*.json` in its Backups folder), newest first.
pub fn editor_backup_rows(glossary_path: &Path) -> Vec<BackupRow> {
    let dir = editor_backup_dir(glossary_path);
    let prefix = glossary_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let original = glossary_path.to_string_lossy().into_owned();
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut rows: Vec<BackupRow> = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with(&prefix) || !name.ends_with(".json") {
            continue;
        }
        let path = e.path();
        let meta = std::fs::metadata(&path).ok();
        if meta.as_ref().is_some_and(|m| !m.is_file()) {
            continue;
        }
        let mut when = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let (kind, operation) = match parse_backup_name(&original, &name) {
            Some((op, stamp)) => {
                if let Some(t) = stamp_seconds(&stamp) {
                    when = t;
                }
                (backup_kind(&op).to_string(), op)
            }
            None => ("other".to_string(), String::new()),
        };
        rows.push(BackupRow {
            path: path.to_string_lossy().into_owned(),
            label: backup_operation_label(&operation),
            name,
            kind,
            operation,
            time: when,
            size,
        });
    }
    rows.sort_by(|a, b| {
        b.time
            .partial_cmp(&a.time)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.name.cmp(&a.name))
    });
    rows
}

/// `editor_backup_counts`: `(manual, auto)` backups of this glossary.
pub fn editor_backup_counts(glossary_path: &Path) -> (usize, usize) {
    let rows = editor_backup_rows(glossary_path);
    (
        rows.iter().filter(|r| r.kind == MANUAL_BACKUP).count(),
        rows.iter().filter(|r| r.kind == AUTO_BACKUP).count(),
    )
}

/// `load_editor_backup`: a backup's glossary data.
pub fn load_editor_backup(backup_path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(backup_path)?;
    Ok(serde_json::from_str(text.trim_start_matches('\u{FEFF}'))?)
}

/// The operation of the backup an extraction run leaves (`backup_extracted_glossary`).
pub fn extraction_backup_operation(complete: bool, stopped: bool) -> &'static str {
    if complete {
        "after_extraction"
    } else if stopped {
        "after_extraction_stopped"
    } else {
        "after_extraction_partial"
    }
}

/// `backup_extracted_glossary`'s check: the newest backup(s) already hold this data, so no new
/// backup is written (a run that added nothing). Returns that backup's name.
pub fn newest_backup_with_same_data(glossary_path: &Path, data: &Value) -> Option<String> {
    let rows = editor_backup_rows(glossary_path);
    let newest_time = rows.first()?.time;
    rows.iter()
        .take_while(|r| r.time == newest_time)
        .filter(|r| r.kind != "other")
        .find(|r| load_editor_backup(Path::new(&r.path)).ok().as_ref() == Some(data))
        .map(|r| r.name.clone())
}

// ---------------------------------------------------------------------------------------------
// Save Glossary Backup in Output
// ---------------------------------------------------------------------------------------------

/// `_output_side_glossary_backup_dir_for_source`: `<book output>/Glossary_Backup`.
pub fn output_backup_dir(output_folder: &Path) -> PathBuf {
    output_folder.join("Glossary_Backup")
}

/// `_mirror_glossary_outputs_to_backup`: with "Save Glossary Backup in Output" on, copy the glossary
/// files the extraction wrote into the book's `Glossary_Backup/` folder. Returns the copies made.
pub fn mirror_to_output_backup(
    cfg: &ConfigStore,
    output_folder: &Path,
    files: &[PathBuf],
) -> Vec<PathBuf> {
    if !cfg.get_bool_any(&["save_glossary_in_output"], false) {
        return Vec::new();
    }
    let backup = output_backup_dir(output_folder);
    let mut copied = Vec::new();
    for src in files {
        if !src.is_file() {
            continue;
        }
        if src.parent() == Some(backup.as_path()) {
            continue;
        }
        if std::fs::create_dir_all(&backup).is_err() {
            break;
        }
        if let Some(name) = src.file_name() {
            let dst = backup.join(name);
            if std::fs::copy(src, &dst).is_ok() {
                copied.push(dst);
            }
        }
    }
    copied
}

// ---------------------------------------------------------------------------------------------
// Which glossary file a book has loaded
// ---------------------------------------------------------------------------------------------

const LOADED_SIDECAR: &str = ".glossary_loaded_from.json";

/// `(path, size, modified ns)` of a file, the fingerprint a loaded glossary is remembered by.
pub fn file_fingerprint(path: &Path) -> Option<Value> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    Some(json!({
        "path": path.to_string_lossy(),
        "size": meta.len(),
        "mtime_ns": mtime,
    }))
}

/// Remember that the book's SQLite glossary holds `path` as it is now (so the next run does not
/// load it again unless it changed).
pub fn remember_loaded_glossary(output_folder: &Path, path: &Path) {
    if let Some(fp) = file_fingerprint(path) {
        let _ = std::fs::create_dir_all(output_folder);
        let _ = std::fs::write(output_folder.join(LOADED_SIDECAR), fp.to_string());
    }
}

/// Whether the book's SQLite glossary already holds `path` as it is now.
pub fn glossary_already_loaded(output_folder: &Path, path: &Path) -> bool {
    let Some(now) = file_fingerprint(path) else {
        return false;
    };
    std::fs::read_to_string(output_folder.join(LOADED_SIDECAR))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .is_some_and(|saved| saved == now)
}

const ROWS_SIDECAR: &str = ".glossary_rows";

/// The rows a glossary file was written from, as one digest.
fn rows_digest(terms: &[GlossaryTerm]) -> String {
    let mut hash = Sha1::new();
    for t in terms {
        let extra = t.extra.iter().flat_map(|(k, v)| [k, v]);
        for text in [&t.source, &t.translation, &t.category, &t.gender, &t.note].into_iter().chain(extra) {
            hash.update(text.as_bytes());
            hash.update([0x1f]);
        }
        hash.update([0x1e]);
    }
    hex(hash.finalize().as_slice())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Remember that the book's glossary file (`glossary.csv`, or the `glossary.json` it was loaded from)
/// holds these rows, and `order`, the rows as they stand in it.
pub fn remember_file_rows(output_folder: &Path, file: &str, terms: &[GlossaryTerm], order: &[&GlossaryTerm]) {
    let ids: Vec<String> = order.iter().map(|t| t.id.to_string()).collect();
    let text = file_digest(&output_folder.join("glossary.csv")).unwrap_or_default();
    let saved = format!("{}\n{}\n{file}\n{text}", rows_digest(terms), ids.join(" "));
    let _ = std::fs::write(output_folder.join(ROWS_SIDECAR), saved);
}

fn file_digest(path: &Path) -> Option<String> {
    Some(hex(Sha1::digest(std::fs::read(path).ok()?).as_slice()))
}

/// The glossary PySide6, or the user by hand, left in the book's output folder: a file this app has
/// not written or loaded as it is, or any glossary there when the book has no entries (it was removed
/// from the library and added again). A run uses it, as PySide6's run does. A book that has entries
/// and a file nothing is known about keeps its entries.
pub fn unread_book_file(output_folder: &Path, has_entries: bool) -> Option<PathBuf> {
    let file = ["csv", "md", "txt", "json"]
        .iter()
        .map(|ext| output_folder.join(format!("glossary.{ext}")))
        .find(|p| has_glossary_data(p))?;
    let saved = std::fs::read_to_string(output_folder.join(ROWS_SIDECAR)).ok();
    let unread = match saved.as_deref().and_then(|s| s.lines().nth(3)) {
        _ if !has_entries => true,
        Some(known) => file.ends_with("glossary.csv") && file_digest(&file)? != known,
        None => false,
    };
    unread.then_some(file)
}

/// The order of the rows after a change to them; the file has them so once it is saved
/// ([`crate::glossary::GlossaryStore::save_edited_files`]).
pub fn remember_row_order(output_folder: &Path, rows: &[GlossaryTerm]) {
    let path = output_folder.join(ROWS_SIDECAR);
    let Ok(saved) = std::fs::read_to_string(&path) else { return };
    let mut lines: Vec<&str> = saved.lines().collect();
    if lines.len() < 2 {
        return;
    }
    let ids = rows.iter().map(|t| t.id.to_string()).collect::<Vec<_>>().join(" ");
    lines[1] = &ids;
    let _ = std::fs::write(path, lines.join("\n"));
}

/// The rows as they stand in the book's `glossary.csv`, new ones last; None when their order is not known.
pub fn in_file_order<'a>(output_folder: &Path, terms: &'a [GlossaryTerm]) -> Option<Vec<&'a GlossaryTerm>> {
    let saved = std::fs::read_to_string(output_folder.join(ROWS_SIDECAR)).ok()?;
    let ids = saved.lines().nth(1)?.split(' ').enumerate();
    let place: std::collections::HashMap<i64, usize> = ids.filter_map(|(n, id)| Some((id.parse().ok()?, n))).collect();
    let mut rows: Vec<&GlossaryTerm> = terms.iter().collect();
    rows.sort_by_key(|t| (place.get(&t.id).copied().unwrap_or(usize::MAX), t.id));
    Some(rows)
}

/// The book's glossary file while it holds these rows. Then a request sends the file's own text, as
/// PySide6 does: its order and its lines, whatever the glossary format settings say now.
pub fn file_with_rows(output_folder: &Path, terms: &[GlossaryTerm]) -> Option<PathBuf> {
    let saved = std::fs::read_to_string(output_folder.join(ROWS_SIDECAR)).ok()?;
    let mut lines = saved.lines();
    (lines.next()? == rows_digest(terms)).then(|| output_folder.join(lines.nth(1).unwrap_or("glossary.csv")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;

    fn cfg_with(pairs: &[(&str, Value)]) -> ConfigStore {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut m = serde_json::Map::new();
        for (k, v) in pairs {
            m.insert((*k).to_string(), v.clone());
        }
        if !m.is_empty() {
            cfg.patch(&m).unwrap();
        }
        cfg
    }

    #[test]
    fn folder_names_are_sanitized_like_pyside6() {
        assert_eq!(sanitize_glossary_folder_name("  My: Book?. "), "My_ Book_");
        assert_eq!(sanitize_glossary_folder_name("a//b"), "a_b");
        assert_eq!(sanitize_glossary_folder_name("con"), "con_book");
        assert_eq!(sanitize_glossary_folder_name(" .. "), "book");
        assert_eq!(sanitize_glossary_folder_name("한국어 책"), "한국어 책");
    }

    #[test]
    fn backup_names_parse_only_for_this_glossary() {
        assert_eq!(
            parse_backup_name("glossary.csv", "glossary_before_delete_3_20240102_030405.json"),
            Some(("before_delete_3".into(), "20240102_030405".into()))
        );
        assert_eq!(
            parse_backup_name("/x/glossary.csv", "glossary_manual_20240102_030405.json"),
            Some(("manual".into(), "20240102_030405".into()))
        );
        assert_eq!(parse_backup_name("glossary.csv", "other_manual_20240102_030405.json"), None);
        assert_eq!(parse_backup_name("glossary.csv", "glossary__20240102_030405.json"), None);
        assert_eq!(parse_backup_name("glossary.csv", "glossary_manual.json"), None);
    }

    #[test]
    fn manual_limit_falls_back_to_the_automatic_one_until_saved() {
        let cfg = cfg_with(&[("glossary_max_backups", json!(7))]);
        assert_eq!(glossary_backup_limit(&cfg, "manual"), 7);
        assert_eq!(glossary_backup_limit(&cfg, "before_save"), 7);
        let cfg = cfg_with(&[
            ("glossary_max_backups", json!(7)),
            ("glossary_max_manual_backups", json!(2)),
        ]);
        assert_eq!(glossary_backup_limit(&cfg, "manual"), 2);
        assert_eq!(glossary_backup_limit(&cfg, "before_delete_1"), 7);
        assert_eq!(glossary_backup_limit(&cfg_with(&[]), "manual"), 50);
    }

    #[test]
    fn each_backup_kind_is_pruned_on_its_own() {
        let tmp = tempfile::tempdir().unwrap();
        let gpath = tmp.path().join("glossary.csv");
        let dir = editor_backup_dir(&gpath);
        std::fs::create_dir_all(&dir).unwrap();
        for (i, op) in ["manual", "manual", "before_save", "before_save", "before_save"]
            .iter()
            .enumerate()
        {
            std::fs::write(dir.join(format!("glossary_{op}_2020010{}_000000.json", i + 1)), "[]").unwrap();
        }
        std::fs::write(dir.join("unrelated.json"), "[]").unwrap();
        let removed = clean_old_backups(&dir, "glossary.csv", 1, Some("before_delete_2"));
        assert_eq!(
            removed,
            vec![
                "glossary_before_save_20200103_000000.json".to_string(),
                "glossary_before_save_20200104_000000.json".to_string()
            ]
        );
        let (manual, auto) = editor_backup_counts(&gpath);
        assert_eq!((manual, auto), (2, 1));
        let removed = clean_old_backups(&dir, "glossary.csv", 1, None);
        assert_eq!(removed, vec!["glossary_manual_20200101_000000.json".to_string()]);
        assert!(dir.join("unrelated.json").is_file());
    }

    #[test]
    fn automatic_backups_follow_the_toggle_and_manual_ones_always_write() {
        let tmp = tempfile::tempdir().unwrap();
        let gpath = tmp.path().join("glossary.csv");
        let data = json!([{"type": "character", "raw_name": "린", "translated_name": "Lin"}]);
        let cfg = cfg_with(&[("glossary_auto_backup", json!(false))]);
        assert_eq!(
            create_glossary_backup(&cfg, &gpath, &data, "before_save").unwrap(),
            BackupOutcome::Skipped
        );
        let BackupOutcome::Written(path, _) =
            create_glossary_backup(&cfg, &gpath, &data, "manual").unwrap()
        else {
            panic!("Backup Now always writes");
        };
        assert!(path.file_name().unwrap().to_string_lossy().starts_with("glossary_manual_"));
        assert_eq!(load_editor_backup(&path).unwrap(), data);
        assert_eq!(
            create_glossary_backup(&cfg_with(&[]), &gpath, &json!([]), "manual").unwrap(),
            BackupOutcome::Skipped
        );
        let rows = editor_backup_rows(&gpath);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].kind, "manual");
        assert_eq!(rows[0].label, "Backup Now");
        assert_eq!(newest_backup_with_same_data(&gpath, &data), Some(rows[0].name.clone()));
        assert_eq!(newest_backup_with_same_data(&gpath, &json!([1])), None);
    }

    #[test]
    fn operation_labels() {
        assert_eq!(backup_operation_label("before_delete_12"), "Before deleting 12 entries");
        assert_eq!(backup_operation_label("before_remove_3_dupes"), "Before removing 3 duplicates");
        assert_eq!(backup_operation_label("after_extraction_partial"), "After incomplete glossary extraction");
        assert_eq!(backup_operation_label("custom_op"), "custom_op");
    }

    #[test]
    fn header_only_glossaries_have_no_data() {
        let tmp = tempfile::tempdir().unwrap();
        let csv = tmp.path().join("g.csv");
        std::fs::write(&csv, "type,raw_name,translated_name\n\n").unwrap();
        assert!(!has_glossary_data(&csv));
        std::fs::write(&csv, "type,raw_name,translated_name\ncharacter,a,b\n").unwrap();
        assert!(has_glossary_data(&csv));
        let js = tmp.path().join("g.json");
        std::fs::write(&js, "[]").unwrap();
        assert!(!has_glossary_data(&js));
        std::fs::write(&js, "{\"entries\": {\"a\": \"b\"}}").unwrap();
        assert!(has_glossary_data(&js));
    }

    #[test]
    fn output_backup_copies_only_when_enabled() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("book");
        let src = tmp.path().join("Glossary").join("book").join("book_glossary.csv");
        std::fs::create_dir_all(src.parent().unwrap()).unwrap();
        std::fs::write(&src, "x\ny\n").unwrap();
        assert!(mirror_to_output_backup(&cfg_with(&[]), &out, &[src.clone()]).is_empty());
        let on = cfg_with(&[("save_glossary_in_output", json!(true))]);
        let copied = mirror_to_output_backup(&on, &out, &[src.clone()]);
        assert_eq!(copied, vec![out.join("Glossary_Backup").join("book_glossary.csv")]);
    }

    #[test]
    fn loaded_glossary_fingerprint_tracks_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        let file = tmp.path().join("g.csv");
        std::fs::write(&file, "a\nb\n").unwrap();
        assert!(!glossary_already_loaded(&out, &file));
        remember_loaded_glossary(&out, &file);
        assert!(glossary_already_loaded(&out, &file));
        std::fs::write(&file, "a\nb\nc\n").unwrap();
        assert!(!glossary_already_loaded(&out, &file));
    }

    #[test]
    fn shared_dir_prefers_the_output_override() {
        let cfg = cfg_with(&[("output_directory", json!("/data/out"))]);
        assert_eq!(shared_glossary_dir(&cfg), Some(PathBuf::from("/data/out").join("Glossary")));
        assert_eq!(
            book_glossary_file(Path::new("/g"), "Book"),
            Path::new("/g").join("Book").join("Book_glossary.csv")
        );
    }
}
