//! Which glossary file a translation run loads, as PySide6 picks it:
//!
//! - "Manual Glossary Map" (`manual_glossary_map`): the glossary the user loaded for this input
//!   file (the Glossary page's Upload), keyed by the input's path (`_resolve_glossary_for_env`);
//! - "Auto-Mapping (Auto-Fill)" (`append_glossary_auto_load`): a glossary named after the input in a
//!   `Glossary/` folder (`_guess_glossary_for_input_file`), with "Fuzzy Auto-Mapping"
//!   (`fuzzy_auto_mapping`, `fuzzy_auto_mapping_threshold`) taking the closest name at or above the
//!   threshold when no name matches exactly. The Glossary Mode decides both toggles
//!   (`settings_rules.glossary_mode_toggle_steps`);
//! - "Manual Glossary Path" (`manual_glossary_path`): the glossary in effect otherwise.
//!
//! A file with no data (`_has_glossary_data`) is ignored. PySide6 copies the chosen file over the
//! book's output glossary; Glossarion Rust keeps the glossary in SQLite, so the file replaces the
//! book's entries, once per change of the file.
use crate::events::EventBus;
use crate::image_prep::sequence_ratio;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::BookRecord;
use glossarion_core::glossary::{GlossaryStore, GlossaryTerm};
use glossarion_core::glossary_files as gf;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Modes that force Auto-Mapping on / off (`GLOSSARY_AUTOMAP_ON_MODES`, `GLOSSARY_AUTOMAP_OFF_MODES`).
const AUTOMAP_ON_MODES: &[&str] = &["off", "off_fuzzy_automap", "balanced", "full", "single_pass"];
const AUTOMAP_OFF_MODES: &[&str] = &["off_no_automap", "minimal", "no_glossary"];

fn norm_mode(mode: &str) -> String {
    mode.trim().to_ascii_lowercase()
}

fn glossary_mode(cfg: &ConfigStore) -> String {
    norm_mode(&glossarion_core::glossary_rules::auto_glossary_mode(cfg).unwrap_or_default())
}

/// Auto-Mapping as the Glossary Mode leaves it: forced on or off by the known modes, else the
/// saved `append_glossary_auto_load` (default on).
pub fn effective_auto_load(cfg: &ConfigStore, mode: &str) -> bool {
    let m = norm_mode(mode);
    if AUTOMAP_ON_MODES.contains(&m.as_str()) {
        return true;
    }
    if AUTOMAP_OFF_MODES.contains(&m.as_str()) {
        return false;
    }
    cfg.get_bool_any(&["append_glossary_auto_load"], true)
}

/// Fuzzy Auto-Mapping: on only in "Off (Fuzzy Mapping)", locked off in every other mode.
pub fn effective_fuzzy(mode: &str) -> bool {
    norm_mode(mode) == "off_fuzzy_automap"
}

/// `fuzzy_auto_mapping_threshold` (80) as a 0..1 ratio.
pub fn fuzzy_threshold(cfg: &ConfigStore) -> f64 {
    let v = cfg.get("fuzzy_auto_mapping_threshold").ok().flatten();
    let pct = v
        .as_ref()
        .and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_f64().map(|f| f as i64))
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
        })
        .unwrap_or(80);
    pct as f64 / 100.0
}

/// Extensions auto-mapping takes, best first.
const EXT_PRIORITY: &[&str] = &["csv", "json", "txt", "md"];

fn is_relations_tracker_file(name: &str) -> bool {
    let lower = name.to_lowercase();
    lower.contains("_relations_tracker") || lower.starts_with("relations_tracker")
}

/// `_get_glossary_dir_candidates`: `(stem casefolded, extension rank, path)` of the glossary files in
/// the folder and its immediate subfolders, without progress / tracker / history helpers.
pub fn glossary_dir_candidates(dir: &Path) -> Vec<(String, usize, PathBuf)> {
    let mut out = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            if e.path().is_dir() {
                dirs.push(e.path());
            }
        }
    }
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let path = e.path();
            if !path.is_file() {
                continue;
            }
            let name = e.file_name().to_string_lossy().into_owned();
            let ext = path
                .extension()
                .map(|x| x.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            let Some(rank) = EXT_PRIORITY.iter().position(|x| *x == ext) else {
                continue;
            };
            let stem = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if stem.contains("_progress")
                || stem.ends_with("glossary_progress")
                || stem.ends_with("_gender_tracker")
                || is_relations_tracker_file(&name)
                || glossarion_core::description_tracker::is_tracker_file(&name)
                || stem.ends_with("_glossary_history")
            {
                continue;
            }
            out.push((stem, rank, path));
        }
    }
    out.sort_by(|a, b| a.2.cmp(&b.2));
    out
}

/// A glossary auto-mapping found: the file and, for a fuzzy match, its score in percent.
#[derive(Debug, Clone, PartialEq)]
pub struct GuessedGlossary {
    pub path: PathBuf,
    pub fuzzy_pct: Option<u32>,
}

/// `_find_in_dir`: an exact `<input>_glossary` / `<input>` name (in that order, then by extension),
/// else with fuzzy matching the best-scoring name at or above the threshold.
pub fn find_glossary_in_dir(
    dir: &Path,
    input_base: &str,
    fuzzy: bool,
    threshold: f64,
) -> Option<GuessedGlossary> {
    if !dir.is_dir() {
        return None;
    }
    let base_cf = input_base.to_lowercase();
    let base_glossary = format!("{input_base}_glossary").to_lowercase();
    let preferred = [base_glossary.clone(), base_cf.clone()];
    let mut direct: Vec<(usize, usize, PathBuf)> = Vec::new();
    let mut fuzzy_candidates: Vec<(String, usize, PathBuf)> = Vec::new();
    for (stem, rank, path) in glossary_dir_candidates(dir) {
        if let Some(i) = preferred.iter().position(|p| *p == stem) {
            direct.push((i, rank, path));
        } else if fuzzy {
            fuzzy_candidates.push((stem, rank, path));
        }
    }
    if !direct.is_empty() {
        direct.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        return Some(GuessedGlossary {
            path: direct.remove(0).2,
            fuzzy_pct: None,
        });
    }
    if fuzzy && !fuzzy_candidates.is_empty() {
        let mut best_score = 0.0_f64;
        let mut best: Option<PathBuf> = None;
        let mut best_rank = 99usize;
        for (stem, rank, path) in fuzzy_candidates {
            let score = sequence_ratio(&base_cf, &stem).max(sequence_ratio(&base_glossary, &stem));
            if score > best_score || (score == best_score && rank < best_rank) {
                best_score = score;
                best = Some(path);
                best_rank = rank;
            }
        }
        if best_score >= threshold {
            if let Some(path) = best {
                return Some(GuessedGlossary {
                    path,
                    fuzzy_pct: Some((best_score * 100.0) as u32),
                });
            }
        }
    }
    None
}

/// `_guess_glossary_for_input_file`: the output override's `Glossary/` first, then the app folder's.
pub fn guess_glossary_for_input(cfg: &ConfigStore, input_path: &str, mode: &str) -> Option<GuessedGlossary> {
    let base = gf::source_stem(input_path);
    if base.is_empty() {
        return None;
    }
    let fuzzy = effective_fuzzy(mode);
    let threshold = fuzzy_threshold(cfg);
    gf::glossary_search_dirs(cfg)
        .iter()
        .find_map(|d| find_glossary_in_dir(d, &base, fuzzy, threshold))
}

/// The `manual_glossary_map` entry for an input file (exact key, then the normalized path).
pub fn mapped_glossary(cfg: &ConfigStore, input_path: &str) -> Option<PathBuf> {
    let map = match cfg.get("manual_glossary_map").ok().flatten()? {
        Value::Object(m) => m,
        Value::String(s) => serde_json::from_str::<serde_json::Map<String, Value>>(&s).ok()?,
        _ => return None,
    };
    let wanted = normalize_key(input_path);
    map.iter()
        .find(|(k, _)| k.as_str() == input_path || normalize_key(k) == wanted)
        .and_then(|(_, v)| v.as_str())
        .map(PathBuf::from)
        .filter(|p| p.exists())
}

/// `os.path.normpath(os.path.abspath(p))`, compared case-insensitively on Windows.
pub fn normalize_key(path: &str) -> String {
    let p = Path::new(path.trim());
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().map(|d| d.join(p)).unwrap_or_else(|_| p.to_path_buf())
    };
    let mut out = PathBuf::new();
    for c in abs.components() {
        match c {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    let s = out.to_string_lossy().into_owned();
    if cfg!(windows) {
        s.replace('/', "\\").to_lowercase()
    } else {
        s
    }
}

/// Where the run's glossary came from (the log's "manual" / "auto-mapped").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlossarySource {
    Manual,
    AutoMapped,
}

impl GlossarySource {
    pub fn label(self) -> &'static str {
        match self {
            GlossarySource::Manual => "manual",
            GlossarySource::AutoMapped => "auto-mapped",
        }
    }
}

/// The glossary file a run uses for this input: none in "No Glossary" mode; else the
/// `manual_glossary_map` entry, else (Auto-Mapping on) the guessed file, else `manual_glossary_path`.
pub fn resolve_run_glossary(
    cfg: &ConfigStore,
    input_path: &str,
    mode: &str,
) -> Option<(PathBuf, GlossarySource, Option<u32>)> {
    if norm_mode(mode) == "no_glossary" {
        return None;
    }
    if let Some(p) = mapped_glossary(cfg, input_path) {
        return Some((p, GlossarySource::Manual, None));
    }
    if effective_auto_load(cfg, mode) {
        if let Some(g) = guess_glossary_for_input(cfg, input_path, mode) {
            return Some((g.path, GlossarySource::AutoMapped, g.fuzzy_pct));
        }
    }
    cfg.get_str("manual_glossary_path")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .map(|p| (p, GlossarySource::Manual, None))
}

/// The glossary a book has while the Glossary Mode is No glossary: the glossary mapped to this book, else the ones of
/// its output folder, else the one named after it in a `Glossary` folder. Never `manual_glossary_path` (loaded for
/// every book, it may be another book's). PySide6 `set_aside_glossary`.
pub fn set_aside_glossary(cfg: &ConfigStore, source_path: &str, output_folder: &Path) -> Option<PathBuf> {
    if let Some(p) = mapped_glossary(cfg, source_path) {
        return Some(p);
    }
    if let Some(p) = gf::unread_book_file(output_folder, false) {
        return Some(p);
    }
    let base = gf::source_stem(source_path);
    if base.is_empty() {
        return None;
    }
    let mut dirs = vec![output_folder.join("Glossary")];
    dirs.extend(output_folder.parent().map(|p| p.join("Glossary")));
    dirs.extend(gf::glossary_search_dirs(cfg));
    dirs.iter().find_map(|d| find_glossary_in_dir(d, &base, false, 1.0)).map(|g| g.path).filter(|p| gf::has_glossary_data(p))
}

/// The glossary Interactive Images lists a book's characters from, and its file: the book's rows, else (none yet) the
/// file a run would load. No glossary only keeps the glossary out of translation, so the book's own still counts there
/// ([`set_aside_glossary`]).
pub fn interactive_images_glossary(
    cfg: &ConfigStore,
    store: &GlossaryStore,
    book: &BookRecord,
) -> (Vec<GlossaryTerm>, Option<PathBuf>) {
    let out_dir = Path::new(&book.output_folder);
    let rows = store.list(&book.id).unwrap_or_default();
    if !rows.is_empty() {
        return (rows, Some(out_dir.join("glossary.csv")));
    }
    let mode = glossary_mode(cfg);
    let file = if mode == "no_glossary" {
        set_aside_glossary(cfg, &book.source_path, out_dir)
    } else {
        resolve_run_glossary(cfg, &book.source_path, &mode)
            .map(|(p, _, _)| p)
            .filter(|p| gf::has_glossary_data(p))
            .or_else(|| gf::unread_book_file(out_dir, false))
    };
    let Some(file) = file else { return (Vec::new(), None) };
    let types = glossarion_core::glossary_output::custom_entry_types(cfg);
    let items = glossarion_core::glossary::parse_glossary_file_items_typed(&file, &types).unwrap_or_default();
    let rows = items
        .into_iter()
        .enumerate()
        .map(|(i, (t, _))| GlossaryTerm {
            id: i as i64 + 1,
            book_id: book.id.clone(),
            source: t.source,
            translation: t.translation,
            category: t.category,
            gender: t.gender,
            aliases: t.aliases,
            note: t.note,
            auto_inject: t.auto_inject,
            occurrences: 1,
            first_chapter: String::new(),
            extra: t.extra,
        })
        .collect();
    (rows, Some(file))
}

/// The Characters page's line about the glossary its characters come from (PySide6 `book_glossary_line`).
pub fn book_glossary_line(cfg: &ConfigStore, file: Option<&Path>) -> String {
    let Some(file) = file else {
        return "This book has no glossary, so no characters are listed from one.".into();
    };
    if glossary_mode(cfg) == "no_glossary" {
        return format!(
            "Characters from this book's glossary (translation does not use it: Glossary Mode is No glossary): {}",
            file.display()
        );
    }
    format!("Characters from the glossary translation uses for this book: {}", file.display())
}

/// What [`apply_run_glossary`] did.
#[derive(Debug, Clone, PartialEq)]
pub enum AppliedGlossary {
    None,
    /// The file has no entries (`📑 Manual glossary is empty; ignoring ...`).
    Empty(PathBuf),
    /// The book's glossary already holds this file as it is now.
    AlreadyLoaded(PathBuf),
    /// The file replaced the book's glossary (entries loaded).
    Loaded(PathBuf, usize),
}

/// Load the run's glossary file into the book's glossary (PySide6 copies it over the output
/// glossary), unless the book already holds it unchanged. Logs the PySide6 lines.
pub fn apply_run_glossary(
    cfg: &ConfigStore,
    store: &GlossaryStore,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    mode: &str,
) -> AppliedGlossary {
    let out_dir = Path::new(&book.output_folder);
    let log = |text: String| {
        bus.log_stage(job_id, &book.id, "glossary", "info", "glossary_mapping", text, None);
    };
    let load = |path: &Path| {
        let types = glossarion_core::glossary_output::custom_entry_types(cfg);
        let items = glossarion_core::glossary::parse_glossary_file_items_typed(path, &types)
            .inspect_err(|e| {
                let text = format!("⚠️ Could not load glossary {}: {e}", path.display());
                bus.log_stage(job_id, &book.id, "glossary", "warn", "glossary_mapping", text, None);
            })
            .ok()?;
        let terms: Vec<_> = items.into_iter().map(|(t, _)| t).collect();
        Some(store.load_book_file(&book.id, path, &terms, out_dir).unwrap_or(0))
    };
    let has_entries = store.list(&book.id).is_ok_and(|rows| !rows.is_empty());
    let load_left = || {
        let path = gf::unread_book_file(out_dir, has_entries)?;
        let n = load(&path)?;
        log(format!("📑 Using existing glossary: {}", path.display()));
        Some(AppliedGlossary::Loaded(path, n))
    };
    let Some((path, source, fuzzy_pct)) = resolve_run_glossary(cfg, &book.source_path, mode) else {
        let left = if norm_mode(mode) == "no_glossary" { None } else { load_left() };
        return left.unwrap_or(AppliedGlossary::None);
    };
    if source == GlossarySource::AutoMapped {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        match fuzzy_pct {
            Some(pct) if pct > 0 => log(format!("📑 Auto-mapped glossary (fuzzy {pct}%): {name}")),
            _ => log(format!("📑 Auto-mapped glossary: {name}")),
        }
    }
    if !gf::has_glossary_data(&path) {
        log("📑 Manual glossary is empty; ignoring to allow automatic generation.".into());
        return AppliedGlossary::Empty(path);
    }
    if !has_entries && gf::glossary_already_loaded(out_dir, &path) {
        // the book was removed from the library and added again: its own copy has the edits made since
        if let Some(loaded) = load_left() {
            return loaded;
        }
    } else if gf::glossary_already_loaded(out_dir, &path) {
        log(format!("📑 Using existing glossary: {}", path.display()));
        return AppliedGlossary::AlreadyLoaded(path);
    }
    let Some(n) = load(&path) else { return AppliedGlossary::None };
    gf::remember_loaded_glossary(out_dir, &path);
    log(format!(
        "📑 Using {} glossary from: {}",
        source.label(),
        path.display()
    ));
    AppliedGlossary::Loaded(path, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::json;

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
    fn the_glossary_mode_decides_auto_mapping() {
        let off = cfg_with(&[("append_glossary_auto_load", json!(false))]);
        assert!(effective_auto_load(&off, "balanced"));
        assert!(effective_auto_load(&off, "off"));
        assert!(!effective_auto_load(&cfg_with(&[]), "minimal"));
        assert!(!effective_auto_load(&cfg_with(&[]), "off_no_automap"));
        // A mode the locks do not know keeps the saved value.
        assert!(!effective_auto_load(&off, "legacy"));
        assert!(effective_auto_load(&cfg_with(&[]), "legacy"));
        assert!(effective_fuzzy("off_fuzzy_automap"));
        assert!(!effective_fuzzy("off"));
    }

    /// No glossary keeps the glossary out of translation only: Interactive Images still lists its characters.
    #[test]
    fn no_glossary_still_lists_the_characters_for_interactive_images() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let (out, src) = (root.join("Book"), root.join("Book.epub"));
        std::fs::create_dir_all(&out).unwrap();
        let other = root.join("every_book.csv");
        std::fs::write(&other, "type,raw_name,translated_name\ncharacter,乙,Other\n").unwrap();
        let db = Db::open_in_memory().unwrap();
        let cfg = ConfigStore::new(db.clone());
        let mut m = serde_json::Map::new();
        m.insert("auto_glossary_mode".into(), json!("no_glossary"));
        m.insert("manual_glossary_path".into(), json!(other.to_string_lossy()));
        cfg.patch(&m).unwrap();
        let store = GlossaryStore::new(db);
        let book = BookRecord {
            id: "b".into(),
            source_path: src.to_string_lossy().into_owned(),
            output_folder: out.to_string_lossy().into_owned(),
            title: "Book".into(),
            translated_title: None,
            author: String::new(),
            cover_href: None,
            accent: String::new(),
            total_chapters: 0,
            completed_chapters: 0,
            status: String::new(),
            created_at: 0,
            updated_at: 0,
        };
        // no glossary of its own: none (never the one loaded for every book)
        assert_eq!(interactive_images_glossary(&cfg, &store, &book), (Vec::new(), None));
        assert_eq!(book_glossary_line(&cfg, None), "This book has no glossary, so no characters are listed from one.");
        // one in a Glossary folder beside it, then its own in the output folder
        std::fs::create_dir_all(root.join("Glossary")).unwrap();
        let shared = root.join("Glossary").join("Book_glossary.csv");
        std::fs::write(&shared, "type,raw_name,translated_name\ncharacter,丙,Shared\n").unwrap();
        assert_eq!(interactive_images_glossary(&cfg, &store, &book).1, Some(shared));
        let own = out.join("glossary.csv");
        std::fs::write(&own, "type,raw_name,translated_name,gender\ncharacter,甲,Mira,Female\nitem,剑,Sword,\n").unwrap();
        let (rows, file) = interactive_images_glossary(&cfg, &store, &book);
        assert_eq!(rows.iter().map(|r| r.translation.as_str()).collect::<Vec<_>>(), ["Mira", "Sword"]);
        assert_eq!((rows[0].gender.as_str(), file.as_deref()), ("Female", Some(own.as_path())));
        let line = book_glossary_line(&cfg, Some(&own));
        assert!(line.starts_with("Characters from this book's glossary (translation does not use it: Glossary Mode is No glossary): "));
        // translation itself stays without one
        assert!(resolve_run_glossary(&cfg, &book.source_path, "no_glossary").is_none());
        // the other modes list the glossary a run would load
        m.insert("auto_glossary_mode".into(), json!("off_no_automap"));
        cfg.patch(&m).unwrap();
        assert_eq!(interactive_images_glossary(&cfg, &store, &book).1, Some(other));
        assert!(book_glossary_line(&cfg, Some(&own)).starts_with("Characters from the glossary translation uses for this book: "));
    }

    #[test]
    fn exact_names_win_then_extension_order() {
        let tmp = tempfile::tempdir().unwrap();
        let g = tmp.path();
        std::fs::create_dir_all(g.join("Book")).unwrap();
        std::fs::write(g.join("Book").join("Book_glossary.json"), "[]").unwrap();
        std::fs::write(g.join("Book").join("Book_glossary.csv"), "a\nb").unwrap();
        std::fs::write(g.join("Book.csv"), "a\nb").unwrap();
        std::fs::write(g.join("Book_glossary_progress.json"), "{}").unwrap();
        let hit = find_glossary_in_dir(g, "Book", false, 0.8).unwrap();
        assert_eq!(hit.path, g.join("Book").join("Book_glossary.csv"));
        assert_eq!(hit.fuzzy_pct, None);
        // Deeper folders are not searched.
        let tmp2 = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp2.path().join("a").join("b")).unwrap();
        std::fs::write(tmp2.path().join("a").join("b").join("Book.csv"), "x\ny").unwrap();
        assert!(find_glossary_in_dir(tmp2.path(), "Book", false, 0.8).is_none());
    }

    #[test]
    fn fuzzy_matching_needs_the_mode_and_the_threshold() {
        let tmp = tempfile::tempdir().unwrap();
        let g = tmp.path();
        std::fs::write(g.join("My Novel Vol 1_glossary.csv"), "a\nb").unwrap();
        assert!(find_glossary_in_dir(g, "My Novel Vol 2", false, 0.8).is_none());
        let hit = find_glossary_in_dir(g, "My Novel Vol 2", true, 0.8).unwrap();
        assert!(hit.fuzzy_pct.unwrap() >= 80);
        assert!(find_glossary_in_dir(g, "Something Else", true, 0.8).is_none());
        assert_eq!(fuzzy_threshold(&cfg_with(&[("fuzzy_auto_mapping_threshold", json!(65))])), 0.65);
    }

    /// A book removed from the library and added again has no entries, but its output folder still says
    /// that the glossary is loaded.
    #[test]
    fn a_book_added_again_gets_its_glossary_back() {
        let tmp = tempfile::tempdir().unwrap();
        let (mine, out) = (tmp.path().join("mine.csv"), tmp.path().join("Book"));
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(&mine, "=== TERMS ===\n* 성문 = Gate\n").unwrap();
        let run = |manual: bool, rename: Option<&str>| {
            let db = Db::open_in_memory().unwrap();
            let store = GlossaryStore::new(db.clone());
            if manual {
                let path = json!(mine.to_string_lossy());
                store.settings().patch(&[("manual_glossary_path".into(), path)].into_iter().collect()).unwrap();
            }
            let book = BookRecord {
                id: "b1".into(),
                title: "Book".into(),
                output_folder: out.to_string_lossy().into(),
                source_path: tmp.path().join("Book.epub").to_string_lossy().into(),
                translated_title: None,
                author: String::new(),
                cover_href: None,
                accent: String::new(),
                total_chapters: 0,
                completed_chapters: 0,
                status: String::new(),
                created_at: 0,
                updated_at: 0,
            };
            db.upsert_book(&book).unwrap();
            let apply =
                || apply_run_glossary(&store.settings(), &store, &EventBus::new(4), "j", &book, "off_no_automap");
            apply();
            if let Some(name) = rename {
                let id = store.list("b1").unwrap()[0].id;
                store.update(id, &[("translation".into(), json!(name))].into_iter().collect()).unwrap();
                store.save_edited_files("b1", &out).unwrap();
                assert!(!matches!(apply(), AppliedGlossary::Loaded(..)));
            }
            store.list("b1").unwrap().iter().map(|t| t.translation.clone()).collect::<Vec<_>>()
        };
        assert_eq!(run(true, Some("Great Gate")), ["Great Gate"]);
        assert_eq!(run(true, None), ["Great Gate"]);
        assert_eq!(run(false, None), ["Great Gate"]);
        std::fs::remove_file(out.join("glossary.csv")).unwrap();
        assert_eq!(run(true, None), ["Gate"]);
    }

    /// The aliases and the Auto-inject switch are only in this app: the changed file does not take them away.
    #[test]
    fn a_changed_glossary_file_keeps_typed_aliases_and_switches_and_leaves_a_backup() {
        let tmp = tempfile::tempdir().unwrap();
        let (mine, out) = (tmp.path().join("mine.csv"), tmp.path().join("Book"));
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(&mine, "=== TERMS ===\n* 성문 = Gate\n* 탑 = Tower\n").unwrap();
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        let path = json!(mine.to_string_lossy());
        store.settings().patch(&[("manual_glossary_path".into(), path)].into_iter().collect()).unwrap();
        let book: BookRecord = serde_json::from_value(json!({
            "id": "b1", "title": "Book", "translated_title": null, "author": "", "cover_href": null, "accent": "",
            "source_path": tmp.path().join("Book.epub").to_string_lossy(), "output_folder": out.to_string_lossy(),
            "total_chapters": 0, "completed_chapters": 0, "status": "", "created_at": 0, "updated_at": 0,
        }))
        .unwrap();
        let apply = || apply_run_glossary(&store.settings(), &store, &EventBus::new(4), "j", &book, "off_no_automap");
        assert_eq!(apply(), AppliedGlossary::Loaded(mine.clone(), 2));
        let id = |raw: &str| store.list("b1").unwrap().iter().find(|t| t.source == raw).unwrap().id;
        store.update(id("성문"), &[("aliases".into(), json!(["큰문"]))].into_iter().collect()).unwrap();
        store.update(id("탑"), &[("auto_inject".into(), json!(false))].into_iter().collect()).unwrap();
        assert!(!out.join("Backups").exists());

        std::fs::write(&mine, "=== TERMS ===\n* 성문 = Great Gate\n* 탑 = Tower\n* 다리 = Bridge\n").unwrap();
        assert_eq!(apply(), AppliedGlossary::Loaded(mine.clone(), 3));
        let rows = store.list("b1").unwrap();
        let row = |raw: &str| rows.iter().find(|t| t.source == raw).unwrap();
        assert_eq!((row("성문").translation.as_str(), row("성문").aliases.clone()), ("Great Gate", vec!["큰문".to_string()]));
        assert!(row("성문").auto_inject && !row("탑").auto_inject && row("다리").auto_inject);
        // the entries it replaced, with "Enable Automatic Backups Before Modifications"
        let backups = gf::editor_backup_rows(&out.join("glossary.csv"));
        assert_eq!(backups.len(), 1);
        assert!(std::fs::read_to_string(&backups[0].path).unwrap().contains("\"Gate\""));
    }

    #[test]
    fn the_map_entry_beats_auto_mapping_and_the_manual_path() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("Book.epub");
        let mapped = tmp.path().join("mine.csv");
        let manual = tmp.path().join("manual.csv");
        std::fs::write(&mapped, "a\nb").unwrap();
        std::fs::write(&manual, "a\nb").unwrap();
        let src_s = src.to_string_lossy().to_string();
        let cfg = cfg_with(&[
            ("manual_glossary_map", {
                let mut m = serde_json::Map::new();
                m.insert(src_s.clone(), json!(mapped.to_string_lossy()));
                Value::Object(m)
            }),
            ("manual_glossary_path", json!(manual.to_string_lossy())),
        ]);
        let (p, s, _) = resolve_run_glossary(&cfg, &src_s, "off").unwrap();
        assert_eq!((p, s), (mapped.clone(), GlossarySource::Manual));
        assert!(resolve_run_glossary(&cfg, &src_s, "no_glossary").is_none());
        let cfg = cfg_with(&[("manual_glossary_path", json!(manual.to_string_lossy()))]);
        let (p, _, _) = resolve_run_glossary(&cfg, &src_s, "minimal").unwrap();
        assert_eq!(p, manual);
    }
}
