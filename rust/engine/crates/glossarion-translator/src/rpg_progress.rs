//! An RPG Maker game in the Progress Manager: the game is a book of the library, each file with text
//! (`data/*.json`, `scenario/*.json`, `js/plugins.js`: `discover_rpg_files`) is one of its chapter
//! rows, and a file sent in several requests has its chunk records under it (the same
//! `ProgressStore` tables the book translator writes).
//!
//! A chunk record keeps the translations it brought as `{string id: translation}`, so the next run
//! sends only what is missing, and resetting a file or a chunk sends exactly its strings again.

use crate::chunker::count_tokens;
use crate::events::EventBus;
use crate::rpgmaker::{discover_rpg_files, discover_rpg_json_files, extract_rpg_file_strings, RpgStringSlot};
use anyhow::{anyhow, Result};
use chrono::Utc;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::{BookRecord, Db};
use glossarion_core::progress::{ChapterProgress, ProgressStore};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// The folder the translated files are written to, below the game folder.
const OUTPUT_FOLDER: &str = "translated_data";

/// The game folder of a `Game.exe`, a game folder or its `www` / `data` folder.
pub fn game_folder(path: &Path) -> PathBuf {
    let folder = if path.is_file() { path.parent().unwrap_or(path) } else { path };
    crate::rpg_images::game_dir_of(folder)
}

pub fn output_dir(game_dir: &Path) -> PathBuf {
    game_dir.join(OUTPUT_FOLDER)
}

/// `Game.exe` (or another program) with RPG Maker MV / MZ data files next to it.
pub fn is_game_exe(path: &Path) -> bool {
    if !path.is_file() || !path.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")) {
        return false;
    }
    let root = game_folder(path);
    (root.join("data").is_dir() || root.join("www").join("data").is_dir())
        && discover_rpg_json_files(&root).is_ok_and(|files| !files.is_empty())
}

/// A library book that is an RPG Maker game: its rows are game files, not chapters.
pub fn is_game_book(book: &BookRecord) -> bool {
    Path::new(&book.output_folder).file_name().is_some_and(|n| n == OUTPUT_FOLDER)
}

/// Tokens of game text per request: max(500, (Output Token Limit - 200) / compression factor), as
/// `rpgmaker_job` (factor 3.0 when not positive).
pub fn chunk_budget(config: &ConfigStore) -> usize {
    let max_out = crate::tsettings::max_output_tokens(config) as f64;
    let compression = Some(config.get_f64_any(&["compression_factor"], 3.0)).filter(|f| *f > 0.0).unwrap_or(3.0);
    (((max_out - 200.0) / compression) as usize).max(500)
}

/// The strings of a file grouped into requests.
pub fn chunk_groups(slots: &[RpgStringSlot], budget: usize) -> Vec<Vec<usize>> {
    let texts: Vec<String> = slots.iter().map(|s| s.original.clone()).collect();
    crate::rpg_translate::build_chunks(&texts, budget, |t| count_tokens(t) as usize)
}

/// Changes with the strings (ids and texts), so a saved result is never put on other strings.
pub fn strings_fingerprint<'a>(slots: impl Iterator<Item = &'a RpgStringSlot>) -> String {
    let mut hasher = Sha256::new();
    for slot in slots {
        hasher.update(slot.id.as_bytes());
        hasher.update([0u8]);
        hasher.update(slot.original.as_bytes());
        hasher.update([1u8]);
    }
    format!("{:x}", hasher.finalize())[..16].to_string()
}

/// The key a chunk row is selected by: `Map001.json::chunk_2` (counted from 1, as the row shows it).
pub fn chunk_row_key(chapter_key: &str, chunk_index: usize) -> String {
    format!("{chapter_key}::chunk_{}", chunk_index + 1)
}

/// `Map001.json::chunk_2` -> (`Map001.json`, 1).
pub fn parse_chunk_row_key(key: &str) -> Option<(&str, usize)> {
    let (chapter, number) = key.rsplit_once("::chunk_")?;
    number.parse::<usize>().ok().filter(|n| *n > 0).map(|n| (chapter, n - 1))
}

fn game_book(db: &Db, path: &Path, root: &Path) -> Result<BookRecord> {
    let out = output_dir(root).to_string_lossy().into_owned();
    if let Some(book) = db.get_book(&out)? {
        return Ok(book);
    }
    // the program itself is the source when there is one, as in the other apps (`Game.exe`)
    let source = if path.is_file() {
        path.to_path_buf()
    } else {
        Some(root.join("Game.exe")).filter(|p| p.is_file()).unwrap_or_else(|| root.to_path_buf())
    };
    let now = Utc::now().timestamp();
    let title = root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "RPG Maker game".into());
    let book = BookRecord {
        id: Uuid::new_v4().to_string(),
        title,
        translated_title: None,
        author: String::new(),
        source_path: source.to_string_lossy().into_owned(),
        output_folder: out,
        cover_href: None,
        accent: "#0ea5e9".into(),
        total_chapters: 0,
        completed_chapters: 0,
        status: "ready".into(),
        created_at: now,
        updated_at: now,
    };
    db.upsert_book(&book)?;
    Ok(book)
}

/// The library book of a game, its rows brought up to date with the game folder: one row per file
/// with text (files without any are only copied, so they are not listed), and the chunk rows of a
/// file that takes several requests. What is already translated stays.
pub fn open_game(db: &Db, progress: &ProgressStore, config: &ConfigStore, path: &Path) -> Result<BookRecord> {
    let root = game_folder(path);
    let (files, references) = discover_rpg_files(&root)?;
    if files.is_empty() {
        return Err(anyhow!("No RPG Maker JSON files found in {}", root.display()));
    }
    let book = game_book(db, path, &root)?;
    progress.reconcile_missing_outputs(&book.id, Path::new(&book.output_folder))?;
    let (_, rows) = progress.list_chapters(&book.id)?;
    let mut known: HashMap<String, ChapterProgress> = rows.into_iter().map(|r| (r.key.clone(), r)).collect();
    let budget = chunk_budget(config);
    let mut index = 0i64;
    for file in &files {
        let name = file.output.clone();
        let Ok((doc, _, _)) = file.read() else {
            continue;
        };
        let slots = extract_rpg_file_strings(file, &doc, &references);
        if slots.is_empty() {
            continue;
        }
        let hash = strings_fingerprint(slots.iter());
        let old = known.remove(&name);
        let done = old.as_ref().is_some_and(|r| r.is_done() && r.content_hash == hash);
        let mut row = old.unwrap_or_else(|| new_row(&book.id, &name));
        if !done && row.is_done() {
            // the file's text changed since it was translated
            row.status = "pending".into();
            row.model = String::new();
            row.qa_failed = false;
            row.qa_issues.clear();
        }
        row.spine_index = index;
        row.subtitle = format!("{} string{}", slots.len(), if slots.len() == 1 { "" } else { "s" });
        row.source_href = file.path.to_string_lossy().into_owned();
        row.content_hash = hash;
        index += 1;
        if !done {
            let groups = chunk_groups(&slots, budget);
            row.chunks = groups.len() as i64;
            let prints: Vec<String> =
                groups.iter().map(|g| strings_fingerprint(g.iter().map(|&i| &slots[i]))).collect();
            progress.plan_chunks(&book.id, &name, &prints)?;
        }
        progress.upsert_chapter(&row)?;
    }
    // files that left the game, or have no text any more
    for name in known.keys() {
        db.delete_chapter_row(&book.id, name)?;
    }
    progress.sync_book_counts(&book.id)?;
    Ok(db.get_book(&book.id)?.unwrap_or(book))
}

fn new_row(book_id: &str, name: &str) -> ChapterProgress {
    ChapterProgress {
        book_id: book_id.into(),
        key: name.into(),
        spine_index: 0,
        title: name.into(),
        subtitle: String::new(),
        source_href: String::new(),
        output_file: name.into(),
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

/// The rows of a running game job. Every change is saved and sent to the Progress Manager at once.
pub struct GameRows<'a> {
    pub progress: &'a ProgressStore,
    pub bus: &'a EventBus,
    pub job_id: &'a str,
    pub book_id: &'a str,
}

/// One request of a file.
pub struct GameChunk<'a> {
    pub file: &'a str,
    pub index: usize,
    pub total: usize,
    pub fingerprint: &'a str,
}

impl GameRows<'_> {
    /// The files that need nothing: a run skips them.
    pub fn done_files(&self) -> HashSet<String> {
        let rows = self.progress.list_chapters(self.book_id).map(|(_, rows)| rows).unwrap_or_default();
        rows.into_iter().filter(|r| r.is_done()).map(|r| r.key).collect()
    }

    pub fn file(&self, name: &str, status: &str, model: &str, chunks: usize) {
        let _ = self.progress.mark_status(self.book_id, name, status, model);
        self.bus.emit_chapter_updated(self.job_id, self.book_id, name, status, "", false, model, chunks);
    }

    /// The translations already saved for a request of these strings.
    pub fn saved(&self, chunk: &GameChunk) -> HashMap<String, String> {
        self.progress
            .list_chapter_chunks(self.book_id, chunk.file)
            .unwrap_or_default()
            .into_iter()
            .find(|c| c.chunk_index == chunk.index && c.budget_fingerprint == chunk.fingerprint)
            .and_then(|c| serde_json::from_str(&c.result_html).ok())
            .unwrap_or_default()
    }

    pub fn chunk(&self, chunk: &GameChunk, status: &str, result: &HashMap<String, String>, model: &str) {
        let json = if result.is_empty() { String::new() } else { serde_json::to_string(result).unwrap_or_default() };
        let _ = self.progress.set_chunk(
            self.book_id,
            chunk.file,
            chunk.index,
            chunk.total,
            status,
            &json,
            chunk.fingerprint,
            model,
        );
        // the file itself is in progress while its requests run
        self.bus.emit_chapter_updated(self.job_id, self.book_id, chunk.file, "in_progress", "", false, model, chunk.total);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn message_map(lines: usize) -> serde_json::Value {
        let mut list = Vec::new();
        for i in 0..lines {
            list.push(json!({ "code": 401, "indent": 0, "parameters": [format!("こんにちは、勇者様！ {i} {}", "長い台詞です。".repeat(20))] }));
        }
        json!({ "displayName": "王都", "events": [null, { "id": 1, "pages": [{ "list": list }] }] })
    }

    fn game(root: &Path, map_lines: usize) -> PathBuf {
        let data = root.join("data");
        std::fs::create_dir_all(&data).unwrap();
        let write = |name: &str, v: serde_json::Value| std::fs::write(data.join(name), v.to_string()).unwrap();
        write("Actors.json", json!([null, { "id": 1, "name": "勇者", "nickname": "光の剣士" }]));
        write("Map001.json", message_map(map_lines));
        write("Items.json", json!([null]));
        write("MapInfos.json", json!([null, { "id": 1, "name": "王都" }]));
        let exe = root.join("Game.exe");
        std::fs::write(&exe, b"MZ").unwrap();
        exe
    }

    fn stores() -> (Db, ProgressStore, ConfigStore) {
        let db = Db::open_in_memory().unwrap();
        (db.clone(), ProgressStore::new(db.clone()), ConfigStore::new(db))
    }

    #[test]
    fn a_game_lists_its_files_with_text_and_their_chunks() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = game(tmp.path(), 60);
        assert!(is_game_exe(&exe));
        let (db, progress, config) = stores();
        // the smallest budget: 500 tokens a request
        config.patch(json!({ "max_output_tokens": 1700 }).as_object().unwrap()).unwrap();
        let book = open_game(&db, &progress, &config, &exe).unwrap();
        assert!(is_game_book(&book));
        assert_eq!(book.source_path, exe.to_string_lossy());
        assert_eq!(book.total_chapters, 2);

        let (summary, rows) = progress.list_chapters(&book.id).unwrap();
        // Items.json holds no text and MapInfos.json is never translated
        assert_eq!(rows.iter().map(|r| r.key.as_str()).collect::<Vec<_>>(), ["Actors.json", "Map001.json"]);
        assert_eq!((summary.total, summary.pending), (2, 2));
        assert_eq!(rows[0].chunks, 1);
        assert_eq!(rows[0].subtitle, "2 strings");
        let chunks = progress.list_chapter_chunks(&book.id, "Map001.json").unwrap();
        assert!(chunks.len() > 1);
        assert_eq!(chunks.len() as i64, rows[1].chunks);
        assert!(chunks.iter().all(|c| c.status == "pending"));

        // opened again from the folder: the same book and rows
        let again = open_game(&db, &progress, &config, tmp.path()).unwrap();
        assert_eq!(again.id, book.id);
        assert_eq!(progress.list_chapters(&book.id).unwrap().1.len(), 2);
    }

    #[test]
    fn a_changed_or_removed_file_is_followed_and_translated_ones_stay() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = game(tmp.path(), 1);
        let (db, progress, config) = stores();
        let book = open_game(&db, &progress, &config, &exe).unwrap();
        let out = output_dir(tmp.path());
        std::fs::create_dir_all(&out).unwrap();
        for name in ["Actors.json", "Map001.json"] {
            progress.mark_status(&book.id, name, "completed", "m").unwrap();
            std::fs::write(out.join(name), "[]").unwrap();
        }
        let status = || -> Vec<(String, String)> {
            progress.list_chapters(&book.id).unwrap().1.into_iter().map(|r| (r.key, r.status)).collect()
        };
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        open_game(&db, &progress, &config, &exe).unwrap();
        assert_eq!(status(), [pair("Actors.json", "completed"), pair("Map001.json", "completed")]);

        std::fs::write(tmp.path().join("data/Map001.json"), message_map(2).to_string()).unwrap();
        open_game(&db, &progress, &config, &exe).unwrap();
        assert_eq!(status(), [pair("Actors.json", "completed"), pair("Map001.json", "pending")]);

        // its translated file deleted by hand: not translated any more
        std::fs::remove_file(out.join("Actors.json")).unwrap();
        std::fs::remove_file(tmp.path().join("data/Map001.json")).unwrap();
        open_game(&db, &progress, &config, &exe).unwrap();
        assert_eq!(status(), [pair("Actors.json", "pending")]);
    }

    #[test]
    fn text_outside_the_data_folder_has_rows_too() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = game(tmp.path(), 1);
        let write = |name: &str, text: String| {
            let path = tmp.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        let line = |i: usize| json!({ "code": 401, "indent": 0, "parameters": [format!("第{i}話、{}", "王都の長い物語。".repeat(24))] });
        let story: Vec<serde_json::Value> =
            (0..12).flat_map(|i| [json!({ "code": 101, "indent": 0, "parameters": ["", 0, 0, 2] }), line(i)]).collect();
        write("scenario/Scenario.json", json!({ "序章_01": story }).to_string());
        write("Map001.json", json!([[line(1)]]).to_string());
        write("js/plugins.js", "var $plugins =\n[{\"name\":\"Menu\",\"status\":true,\"parameters\":{\"Help Text\":\"持ち物\"}}];\n".into());

        let (db, progress, config) = stores();
        config.patch(json!({ "max_output_tokens": 1700 }).as_object().unwrap()).unwrap();
        let book = open_game(&db, &progress, &config, &exe).unwrap();
        let rows = progress.list_chapters(&book.id).unwrap().1;
        let keys: Vec<&str> = rows.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(keys, ["Actors.json", "Map001.json", "_game_root/Map001.json", "scenario/Scenario.json", "js/plugins.js"]);
        let chunks = progress.list_chapter_chunks(&book.id, "scenario/Scenario.json").unwrap();
        assert!(chunks.len() > 1);
        assert_eq!(chunks.len() as i64, rows[3].chunks);

        // resetting a file removes its own translation, not that of the data file with its name
        let out = output_dir(tmp.path());
        for row in &rows {
            let path = out.join(&row.output_file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "[]").unwrap();
            progress.mark_status(&book.id, &row.key, "completed", "m").unwrap();
        }
        let reset = ["_game_root/Map001.json".to_string(), "scenario/Scenario.json".to_string()];
        assert_eq!(progress.reset_chapters_and_files_detailed(&book.id, &out, &reset, true).unwrap(), (2, 2));
        open_game(&db, &progress, &config, &exe).unwrap();
        let pending: Vec<String> =
            progress.list_chapters(&book.id).unwrap().1.into_iter().filter(|r| !r.is_done()).map(|r| r.key).collect();
        assert_eq!(pending, reset);
    }

    #[test]
    fn chunk_row_keys_round_trip() {
        assert_eq!(chunk_row_key("Map001.json", 1), "Map001.json::chunk_2");
        assert_eq!(parse_chunk_row_key("Map001.json::chunk_2"), Some(("Map001.json", 1)));
        assert_eq!(parse_chunk_row_key("Map001.json"), None);
        assert_eq!(parse_chunk_row_key("Map001.json::chunk_0"), None);
    }

    #[test]
    fn a_folder_without_game_files_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("setup.exe"), b"MZ").unwrap();
        std::fs::write(tmp.path().join("package.json"), "{}").unwrap();
        assert!(!is_game_exe(&tmp.path().join("setup.exe")));
        let (db, progress, config) = stores();
        std::fs::remove_file(tmp.path().join("package.json")).unwrap();
        assert!(open_game(&db, &progress, &config, tmp.path()).is_err());
        assert!(db.list_books().unwrap().is_empty());
    }
}
