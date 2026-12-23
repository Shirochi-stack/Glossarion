//! The cross-novel unified glossary (PySide6 `unified_glossary.py`): one deduplicated glossary
//! shared by every novel, kept per source and target language in
//! `Glossary/Unified Glossary/<source>-<target>/glossary_unified.{csv,json}` with its
//! `unified_glossary_state.json`.
//!
//! - "Enable Unified Glossary" (`enable_unified_glossary`): each glossary run folds the book into it
//!   (start and end of the glossary phase) and requests send its matching entries after the book's
//!   own glossary and the extension;
//! - "Generate Unified Glossary" (`generate_unified_glossary`): the start of the phase rebuilds it
//!   from every book glossary instead (fingerprint-guarded);
//! - "Combine all languages" (`unified_glossary_combine_all_languages`): one `all-<target>` glossary;
//! - "Source language" (`unified_glossary_source_language`, "auto"): which language folder a book
//!   belongs to; Auto detects it from the script of the book's raw names;
//! - "Exclude gendered active entries" (`unified_glossary_exclude_gender_entries`, on).
//!
//! PySide6 reads the book glossaries from the files under `Glossary/<book>/`; Glossarion Rust keeps
//! each book's glossary in SQLite, so the books are the glossaries there.
use crate::config::ConfigStore;
use crate::glossary::{GlossaryStore, GlossaryTerm, NewGlossaryTerm};
use crate::glossary_dedup::{deduplicate, match_existing, DedupSettings, Row};
use crate::glossary_files as gf;
use crate::glossary_history::{self, PassInfo};
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const UNIFIED_FOLDER_NAME: &str = "Unified Glossary";
pub const UNIFIED_BASENAME: &str = "glossary_unified";
pub const STATE_FILENAME: &str = "unified_glossary_state.json";

/// One build / merge at a time in this process (PySide6's `unified_lock`).
static LOCK: Mutex<()> = Mutex::new(());
/// The folder key each book resolved to at its last sync (`UNIFIED_GLOSSARY_RESOLVED_KEY`).
static RESOLVED_KEYS: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);

// ---------------------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------------------

pub fn enabled(cfg: &ConfigStore) -> bool {
    cfg.get_bool_any(&["enable_unified_glossary"], false)
}

pub fn generate_enabled(cfg: &ConfigStore) -> bool {
    cfg.get_bool_any(&["generate_unified_glossary"], false)
}

pub fn combine_all_enabled(cfg: &ConfigStore) -> bool {
    cfg.get_bool_any(&["unified_glossary_combine_all_languages"], false)
}

pub fn exclude_gender_entries(cfg: &ConfigStore) -> bool {
    cfg.get_bool_any(&["unified_glossary_exclude_gender_entries"], true)
}

pub fn configured_source_language(cfg: &ConfigStore) -> String {
    normalize_language(&cfg.get_str("unified_glossary_source_language").unwrap_or_else(|| "auto".into()))
        .unwrap_or_else(|| "auto".into())
}

pub fn target_language(cfg: &ConfigStore) -> String {
    normalize_language(&cfg.get_str("output_language").unwrap_or_else(|| "English".into()))
        .unwrap_or_else(|| "english".into())
}

// ---------------------------------------------------------------------------------------------
// Languages and folder keys
// ---------------------------------------------------------------------------------------------

/// `_normalize_language`.
pub fn normalize_language(value: &str) -> Option<String> {
    let lang = value.trim().to_lowercase().replace(['_', '-'], " ");
    let lang = lang.split_whitespace().collect::<Vec<_>>().join(" ");
    if matches!(lang.as_str(), "" | "unknown" | "und" | "none" | "null") {
        return None;
    }
    if lang.contains("chinese") {
        return Some("chinese".into());
    }
    let alias = match lang.as_str() {
        "ko" | "kor" => "korean",
        "ja" | "jpn" => "japanese",
        "en" | "eng" => "english",
        "zh" | "zho" | "chi" | "mandarin" | "cantonese" => "chinese",
        _ => return Some(lang),
    };
    Some(alias.into())
}

/// `folder_key`: `<source>-<target>`, made safe as a folder name.
pub fn folder_key(source: &str, target: &str) -> String {
    let src = normalize_language(source).unwrap_or_else(|| "other".into());
    let tgt = normalize_language(target).unwrap_or_else(|| "english".into());
    gf::sanitize_glossary_folder_name(&format!("{src}-{tgt}").replace(' ', "_"))
}

/// `describe_folder_key`: the folder for display before a run resolved "auto".
pub fn describe_folder_key(cfg: &ConfigStore) -> String {
    let target = target_language(cfg);
    if combine_all_enabled(cfg) {
        return folder_key("all", &target);
    }
    folder_key(&configured_source_language(cfg), &target)
}

/// `detect_text_language`: Korean / Japanese / Chinese by the CJK share rules, else the dominant script.
pub fn detect_text_language(text: &str) -> String {
    let (mut hangul, mut kana, mut han) = (0usize, 0usize, 0usize);
    let (mut cyr, mut arabic, mut latin) = (0usize, 0usize, 0usize);
    for ch in text.chars().take(20000) {
        let c = ch as u32;
        if (0xAC00..=0xD7AF).contains(&c) || (0x1100..=0x11FF).contains(&c) || (0x3130..=0x318F).contains(&c) {
            hangul += 1;
        } else if (0x3040..=0x30FF).contains(&c) {
            kana += 1;
        } else if (0x4E00..=0x9FFF).contains(&c) || (0x3400..=0x4DBF).contains(&c) || (0x20000..=0x2A6DF).contains(&c) {
            han += 1;
        } else if (0x0400..=0x052F).contains(&c) {
            cyr += 1;
        } else if (0x0600..=0x06FF).contains(&c) || (0x0750..=0x077F).contains(&c) {
            arabic += 1;
        } else if ch.is_ascii_alphabetic() || (0x00C0..=0x024F).contains(&c) {
            latin += 1;
        }
    }
    let cjk = hangul + kana + han;
    if cjk > 0 {
        let cjk_f = cjk as f64;
        if hangul as f64 >= cjk_f * 0.3 {
            return "korean".into();
        }
        if kana as f64 >= (cjk_f * 0.05).max(1.0) {
            return "japanese".into();
        }
        if han as f64 >= cjk_f * 0.3 {
            return "chinese".into();
        }
    }
    // `_detect_dominant_script_glossary`, mapped by `_SCRIPT_TO_LANGUAGE`.
    let counts = [
        (han, "chinese"),
        (kana, "japanese"),
        (hangul, "korean"),
        (cyr, "russian"),
        (arabic, "arabic"),
        (latin, "english"),
    ];
    let best = counts.iter().fold((0usize, "other"), |acc, (n, l)| if *n > acc.0 { (*n, l) } else { acc });
    best.1.to_string()
}

/// `detect_entries_language`: from the script of up to 500 raw names.
pub fn detect_entries_language(terms: &[GlossaryTerm]) -> String {
    let names: Vec<&str> = terms
        .iter()
        .map(|t| t.source.trim())
        .filter(|s| !s.is_empty())
        .take(500)
        .collect();
    detect_text_language(&names.join(" "))
}

/// `resolve_source_language`: "all" when combining, the configured language, the language detected
/// for the book, the script of its entries, else "other".
pub fn resolve_source_language(cfg: &ConfigStore, store: &GlossaryStore, book_id: &str, entries: &[GlossaryTerm]) -> String {
    if combine_all_enabled(cfg) {
        return "all".into();
    }
    let configured = configured_source_language(cfg);
    if configured != "auto" {
        return configured;
    }
    book_language(store, book_id).unwrap_or_else(|| detect_entries_language(entries))
}

/// The book's own language: `detected_language` of its metadata.json (PySide6 writes it when it
/// extracts the chapters), else the script of its first ten chapters.
fn book_language(store: &GlossaryStore, book_id: &str) -> Option<String> {
    metadata_language(store, book_id)
        .or_else(|| Some(detect_text_language(&chapter_sample(store, book_id)?)).filter(|l| l != "other"))
}

fn metadata_language(store: &GlossaryStore, book_id: &str) -> Option<String> {
    let book = store.db().get_book(book_id).ok().flatten()?;
    let meta = std::fs::read_to_string(Path::new(&book.output_folder).join("metadata.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())?;
    ["detected_language", "source_language"]
        .iter()
        .filter_map(|k| meta.get(k)?.as_str())
        .find_map(normalize_language)
}

/// The start of a book's first ten chapters.
fn chapter_sample(store: &GlossaryStore, book_id: &str) -> Option<String> {
    let book = store.db().get_book(book_id).ok().flatten()?;
    let (_, chapters) = crate::progress::ProgressStore::new(store.db().clone()).list_chapters(book_id).ok()?;
    let mut sample = String::new();
    for chapter in chapters.iter().take(10) {
        let href = Path::new(&chapter.source_href);
        let html = if href.is_file() {
            std::fs::read_to_string(href).unwrap_or_default()
        } else {
            crate::epub::read_epub_chapter_html(Path::new(&book.source_path), &chapter.source_href).unwrap_or_default()
        };
        sample.extend(crate::glossary::strip_html_to_text(&html).trim().chars().take(5000));
        sample.push('\n');
    }
    Some(sample)
}

/// `_is_cjk_source_detected` for a book ("Filter CJK script entries"): its metadata's language, else the
/// script of its first chapters (read once per session). None when neither says anything.
pub fn book_source_is_cjk(store: &GlossaryStore, book_id: &str) -> Option<bool> {
    static BY_CHAPTERS: Mutex<Option<HashMap<String, bool>>> = Mutex::new(None);
    if let Some(language) = metadata_language(store, book_id) {
        return Some(matches!(language.as_str(), "chinese" | "japanese" | "korean"));
    }
    let mut known = BY_CHAPTERS.lock().unwrap_or_else(|e| e.into_inner());
    let known = known.get_or_insert_with(HashMap::new);
    if let Some(cjk) = known.get(book_id) {
        return Some(*cjk);
    }
    let sample = chapter_sample(store, book_id).filter(|s| !s.trim().is_empty())?;
    let cjk = crate::glossary_rules::sample_is_cjk(&sample, 50_000);
    known.insert(book_id.to_string(), cjk);
    Some(cjk)
}

/// The book's folder key: resolved once and remembered for its requests.
pub fn book_key(cfg: &ConfigStore, store: &GlossaryStore, book_id: &str, entries: &[GlossaryTerm]) -> String {
    let key = folder_key(&resolve_source_language(cfg, store, book_id, entries), &target_language(cfg));
    if let Ok(mut g) = RESOLVED_KEYS.lock() {
        g.get_or_insert_with(HashMap::new).insert(book_id.to_string(), key.clone());
    }
    key
}

fn remembered_key(book_id: &str) -> Option<String> {
    RESOLVED_KEYS.lock().ok().and_then(|g| g.as_ref().and_then(|m| m.get(book_id).cloned()))
}

// ---------------------------------------------------------------------------------------------
// Paths and state
// ---------------------------------------------------------------------------------------------

/// `unified_paths`: `(folder, json, csv, state)`.
pub fn unified_paths(shared_dir: &Path, key: &str) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let folder = shared_dir.join(UNIFIED_FOLDER_NAME).join(key);
    (
        folder.clone(),
        folder.join(format!("{UNIFIED_BASENAME}.json")),
        folder.join(format!("{UNIFIED_BASENAME}.csv")),
        folder.join(STATE_FILENAME),
    )
}

fn load_state(path: &Path) -> serde_json::Map<String, Value> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

fn save_state(path: &Path, state: &serde_json::Map<String, Value>) {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut s = state.clone();
    s.insert("version".into(), json!(1));
    let _ = std::fs::write(path, serde_json::to_string_pretty(&Value::Object(s)).unwrap_or_default());
}

fn stat_fingerprint(path: &Path) -> Value {
    gf::file_fingerprint(path)
        .map(|mut v| {
            if let Some(o) = v.as_object_mut() {
                o.remove("path");
            }
            v
        })
        .unwrap_or(Value::Null)
}

/// `_signature`: what invalidates a build besides the books.
fn signature(cfg: &ConfigStore, key: &str) -> Value {
    json!({
        "key": key,
        "combine_all": combine_all_enabled(cfg),
        "exclude_gender": exclude_gender_entries(cfg),
        "fuzzy_threshold": cfg.get_f64_any(&["glossary_fuzzy_threshold"], 0.90),
        "algorithm": cfg.get_str("glossary_duplicate_algorithm").unwrap_or_else(|| "auto".into()),
        "dedupe_translations": "1",
        "legacy_csv": cfg.get_bool_any(&["glossary_use_legacy_csv"], false),
    })
}

/// `_entries_digest`: a content fingerprint of a book's entries (FNV-1a over the fields).
pub fn entries_digest(terms: &[GlossaryTerm]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |s: &str| {
        for b in s.bytes().chain(std::iter::once(0u8)) {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    let mut rows: Vec<String> = terms
        .iter()
        .map(|t| format!("{}\u{1}{}\u{1}{}\u{1}{}\u{1}{}", t.category, t.source, t.translation, t.gender, t.note))
        .collect();
    rows.sort();
    for r in &rows {
        feed(r);
    }
    format!("{h:016x}:{}", rows.len())
}

// ---------------------------------------------------------------------------------------------
// What is shared
// ---------------------------------------------------------------------------------------------

fn singular(entry_type: &str) -> String {
    let t = entry_type.trim().to_lowercase();
    t.strip_suffix('s').map(str::to_string).unwrap_or(t)
}

/// `gender_entry_types`: enabled types with gender, singular; `character` when none.
pub fn gender_entry_types(cfg: &ConfigStore) -> HashSet<String> {
    let found: HashSet<String> = crate::glossary_output::custom_entry_types(cfg)
        .iter()
        .filter(|t| t.enabled && t.has_gender)
        .map(|t| singular(&t.name))
        .collect();
    if found.is_empty() {
        ["character".to_string()].into_iter().collect()
    } else {
        found
    }
}

/// `is_gender_entry`: a gender-enabled type, or a row that carries a real gender.
pub fn is_gender_entry(term: &GlossaryTerm, gender_types: &HashSet<String>) -> bool {
    if gender_types.contains(&singular(&term.category)) {
        return true;
    }
    !matches!(
        term.gender.trim().to_lowercase().as_str(),
        "" | "unknown" | "n/a" | "na" | "none" | "-" | "?"
    )
}

fn raw_key(source: &str) -> String {
    source.trim().to_lowercase()
}

/// `_strip_non_shareable`: no book-title rows, no empty raw names and (toggle on) no gendered rows.
pub fn strip_non_shareable(cfg: &ConfigStore, terms: Vec<GlossaryTerm>) -> Vec<GlossaryTerm> {
    let exclude = exclude_gender_entries(cfg);
    let gender_types = gender_entry_types(cfg);
    terms
        .into_iter()
        .filter(|t| {
            let ty = t.category.trim().to_lowercase();
            if ty == "book" || ty == "books" {
                return false;
            }
            if raw_key(&t.source).is_empty() {
                return false;
            }
            !(exclude && is_gender_entry(t, &gender_types))
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Deduplication
// ---------------------------------------------------------------------------------------------

fn dedup_settings(cfg: &ConfigStore) -> DedupSettings {
    DedupSettings { alias_aware: false, ..DedupSettings::from_config(cfg) }
}

/// The entries a deduplication left.
fn deduped_terms(settings: &DedupSettings, entries: Vec<GlossaryTerm>) -> Vec<GlossaryTerm> {
    let rows = deduplicate(settings, entries.iter().map(Row::from), None).rows;
    rows.into_iter()
        .map(|row| GlossaryTerm {
            source: row.raw,
            translation: row.translated,
            category: row.kind,
            gender: row.gender,
            note: row.note,
            extra: row.extra,
            ..entries[row.origin].clone()
        })
        .collect()
}

/// `_full_dedupe`: the glossary's deduplication without alias matching and without a gender tracker
/// (the current book goes first).
pub fn full_dedupe(cfg: &ConfigStore, entries: Vec<GlossaryTerm>) -> Vec<GlossaryTerm> {
    deduped_terms(&dedup_settings(cfg), entries)
}

/// `_incremental_merge`: a book entry that matches a unified row replaces it, one that matches
/// nothing is appended; the unified rows are not compared with one another again.
pub fn incremental_merge(cfg: &ConfigStore, book: Vec<GlossaryTerm>, existing: Vec<GlossaryTerm>) -> Vec<GlossaryTerm> {
    let settings = dedup_settings(cfg);
    let book = deduped_terms(&settings, book);
    if existing.is_empty() {
        return book;
    }
    let rows = |terms: &[GlossaryTerm]| terms.iter().map(Row::from).collect::<Vec<_>>();
    let places = match_existing(&settings, &rows(&book), &rows(&existing));
    let mut merged = existing;
    for (term, place) in book.into_iter().zip(places) {
        match place {
            Some(i) => merged[i] = term,
            None => merged.push(term),
        }
    }
    merged
}

// ---------------------------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------------------------

/// The unified glossary's entries (CSV, else JSON).
pub fn load_unified(csv: &Path) -> Vec<GlossaryTerm> {
    if csv.is_file() {
        let terms = crate::glossary::read_extension_terms(csv);
        if !terms.is_empty() {
            return terms;
        }
    }
    let json = csv.with_extension("json");
    if json.is_file() {
        return crate::glossary::read_extension_terms(&json);
    }
    Vec::new()
}

fn write_unified(cfg: &ConfigStore, json_path: &Path, csv_path: &Path, terms: &[GlossaryTerm]) -> Result<()> {
    if let Some(dir) = csv_path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(json_path, serde_json::to_string_pretty(&gf::entries_data(terms))?)?;
    let text = crate::glossary_output::ExportOptions::from_config(cfg).render(terms)?;
    std::fs::write(csv_path, text)?;
    Ok(())
}

/// [`write_unified`] with the unified glossary's diff history: the file as it was first (a change
/// made elsewhere since its newest version), then the written file as a named `unified` version
/// whose context says which write ("merge from <book>", "full rebuild (N books)", "this book's merge
/// (<book>)"), like PySide6. History off: only the write.
fn write_unified_recorded(
    cfg: &ConfigStore,
    json_path: &Path,
    csv_path: &Path,
    terms: &[GlossaryTerm],
    context: &str,
) -> Result<()> {
    let tracking = glossary_history::is_enabled(cfg);
    if tracking && csv_path.is_file() {
        glossary_history::catch_up(csv_path, &load_unified(csv_path), cfg, "outside");
    }
    write_unified(cfg, json_path, csv_path, terms)?;
    if tracking {
        // the entries as the file holds them, so a later catch-up sees the same file
        glossary_history::record_with_context(
            csv_path,
            glossary_history::OPERATION_UNIFIED,
            context,
            &load_unified(csv_path),
            cfg,
            false,
            "",
        );
    }
    Ok(())
}

fn book_entries(cfg: &ConfigStore, store: &GlossaryStore, book_id: &str) -> Vec<GlossaryTerm> {
    strip_non_shareable(cfg, store.list(book_id).unwrap_or_default())
}

/// The log lines of a sync, in PySide6's wording.
pub type Log<'a> = &'a mut dyn FnMut(String);

/// `merge_book`: fold one book into its unified glossary; skipped when the book is unchanged since
/// its last merge (fingerprint match). Returns whether the file was written.
pub fn merge_book(cfg: &ConfigStore, store: &GlossaryStore, shared: &Path, key: &str, book_id: &str, log: Log) -> Result<bool> {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_folder, json_path, csv_path, state_path) = unified_paths(shared, key);
    let book = book_entries(cfg, store, book_id);
    if !shared.join(UNIFIED_FOLDER_NAME).is_dir() && book.is_empty() {
        return Ok(false);
    }
    let mut state = load_state(&state_path);
    let sig = signature(cfg, key);
    let digest = entries_digest(&book);
    let mut inputs = state.get("inputs").and_then(Value::as_object).cloned().unwrap_or_default();
    if inputs.get(book_id).and_then(Value::as_str) == Some(digest.as_str())
        && state.get("signature") == Some(&sig)
        && state.get("output") == Some(&stat_fingerprint(&csv_path))
    {
        log(format!(
            "📚 Unified glossary [{key}]: this book's glossary is unchanged since it was last merged (fingerprint match) — skipping merge"
        ));
        return Ok(false);
    }
    if book.is_empty() {
        return Ok(false);
    }
    let existing = strip_non_shareable(cfg, load_unified(&csv_path));
    log(format!(
        "📚 Unified glossary [{key}]: merging {} entries from this book into {} existing unified entries…",
        book.len(),
        existing.len()
    ));
    let n_book = book.len();
    let book_name = store.book_title(book_id);
    // the diff history's dedup pass: the unified entries, then this book's, before -> the merge
    let pass_before: Option<Vec<GlossaryTerm>> = glossary_history::is_enabled(cfg)
        .then(|| existing.iter().cloned().chain(book.iter().cloned()).collect());
    let merged = incremental_merge(cfg, book, existing);
    if let Some(before) = &pass_before {
        let info = PassInfo::dedup(
            "dedup_unified",
            format!("Unified glossary [{key}] – this book's merge dedup ({book_name}, {n_book} book entries)"),
        );
        glossary_history::record_dedup(&csv_path, &info, before, &merged, cfg);
    }
    if merged.is_empty() {
        return Ok(false);
    }
    write_unified_recorded(cfg, &json_path, &csv_path, &merged, &format!("this book's merge ({book_name})"))?;
    inputs.insert(book_id.to_string(), json!(digest));
    state.insert("signature".into(), sig);
    state.insert("inputs".into(), Value::Object(inputs));
    state.insert("output".into(), stat_fingerprint(&csv_path));
    save_state(&state_path, &state);
    log(format!(
        "📚 Unified glossary [{key}] updated: {n_book} entries from this book → {} total → {}",
        merged.len(),
        csv_path.display()
    ));
    Ok(true)
}

/// `rebuild`: build the unified glossaries from every book glossary. Skipped when no book changed
/// (unless `force`); merges only the changed books when few changed; else a full rebuild with the
/// current book first. `key` None (Rebuild Now) rebuilds every language folder.
pub fn rebuild(
    cfg: &ConfigStore,
    store: &GlossaryStore,
    shared: &Path,
    key: Option<&str>,
    current_book: Option<&str>,
    force: bool,
    log: Log,
) -> Result<bool> {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let combine_all = combine_all_enabled(cfg);
    let target = target_language(cfg);
    let books = store.book_ids()?;
    let mut entries_by_book: BTreeMap<String, Vec<GlossaryTerm>> = BTreeMap::new();
    let mut inputs = serde_json::Map::new();
    for b in &books {
        let e = book_entries(cfg, store, b);
        inputs.insert(b.clone(), json!(entries_digest(&e)));
        entries_by_book.insert(b.clone(), e);
    }
    let force = force || key.is_none();
    let (state_path, csv_path, sig) = match key {
        Some(k) => {
            let (_, _, csv, st) = unified_paths(shared, k);
            (Some(st), Some(csv), Some(signature(cfg, k)))
        }
        None => (None, None, None),
    };
    let state = state_path.as_deref().map(load_state).unwrap_or_default();
    let previous = state.get("inputs").and_then(Value::as_object).cloned().unwrap_or_default();
    let output_fp = csv_path.as_deref().map(stat_fingerprint).unwrap_or(Value::Null);
    let same_build = sig.is_some() && state.get("signature") == sig.as_ref() && state.get("output") == Some(&output_fp);
    if !force && same_build && previous == inputs {
        log(format!(
            "📚 Unified glossary [{}] is up to date: none of the {} book glossaries changed since the last build — skipping rebuild",
            key.unwrap_or_default(),
            books.len()
        ));
        return Ok(false);
    }
    let group_of = |book: &str, entries: &[GlossaryTerm]| -> String {
        if Some(book) == current_book {
            if let Some(k) = key {
                return k.to_string();
            }
        }
        if combine_all {
            folder_key("all", &target)
        } else {
            folder_key(&detect_entries_language(entries), &target)
        }
    };
    let changed: Vec<&String> = books.iter().filter(|b| previous.get(*b) != inputs.get(*b)).collect();
    if !force && !previous.is_empty() && !output_fp.is_null() && same_build && changed.len() <= 3usize.max(books.len() / 4) {
        log(format!(
            "📚 Unified glossary: {} of {} book glossaries changed since the last build — merging only those",
            changed.len(),
            books.len()
        ));
        // the changed books of each unified glossary, merged one book at a time (PySide6: each book's
        // merge is its own deduplication pass and its own named version in the diff history)
        let mut by_group: BTreeMap<String, Vec<(String, Vec<GlossaryTerm>)>> = BTreeMap::new();
        for b in &changed {
            let e = &entries_by_book[*b];
            if e.is_empty() {
                continue;
            }
            by_group.entry(group_of(b, e)).or_default().push((store.book_title(b), e.clone()));
        }
        for (gk, books_in_group) in &by_group {
            let (_, gj, gc, gs) = unified_paths(shared, gk);
            let mut merged = strip_non_shareable(cfg, load_unified(&gc));
            log(format!(
                "📚 Unified glossary [{gk}]: merging {} entries from {} changed book(s) into {} existing unified entries…",
                books_in_group.iter().map(|(_, e)| e.len()).sum::<usize>(),
                books_in_group.len(),
                merged.len()
            ));
            let mut wrote = false;
            for (book, entries) in books_in_group {
                let existing = std::mem::take(&mut merged);
                let pass_before: Option<Vec<GlossaryTerm>> = glossary_history::is_enabled(cfg)
                    .then(|| existing.iter().cloned().chain(entries.iter().cloned()).collect());
                merged = incremental_merge(cfg, entries.clone(), existing);
                if let Some(before) = &pass_before {
                    let info = PassInfo::dedup(
                        "dedup_unified",
                        format!("Unified glossary [{gk}] – merge dedup from {book} ({} entries)", entries.len()),
                    );
                    glossary_history::record_dedup(&gc, &info, before, &merged, cfg);
                }
                if !merged.is_empty() {
                    write_unified_recorded(cfg, &gj, &gc, &merged, &format!("merge from {book}"))?;
                    wrote = true;
                }
            }
            if !wrote {
                continue;
            }
            let mut gstate = load_state(&gs);
            gstate.insert("signature".into(), signature(cfg, gk));
            gstate.insert("inputs".into(), Value::Object(inputs.clone()));
            gstate.insert("output".into(), stat_fingerprint(&gc));
            save_state(&gs, &gstate);
            log(format!("📚 Unified glossary [{gk}] updated: {} entries → {}", merged.len(), gc.display()));
        }
        if let (Some(k), Some(sp), Some(cp)) = (key, state_path.as_deref(), csv_path.as_deref()) {
            if !by_group.contains_key(k) {
                let mut s = state.clone();
                s.insert("inputs".into(), Value::Object(inputs.clone()));
                s.insert("output".into(), stat_fingerprint(cp));
                save_state(sp, &s);
            }
        }
        return Ok(true);
    }
    log(format!("📚 Unified glossary: rebuilding from {} book glossaries…", books.len()));
    let mut groups: BTreeMap<String, Vec<GlossaryTerm>> = BTreeMap::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut order: Vec<&String> = Vec::new();
    if let Some(c) = current_book {
        order.extend(books.iter().filter(|b| b.as_str() == c));
    }
    order.extend(books.iter().filter(|b| Some(b.as_str()) != current_book));
    for b in order {
        let e = &entries_by_book[b];
        if e.is_empty() {
            continue;
        }
        let gk = group_of(b, e);
        groups.entry(gk.clone()).or_default().extend(e.iter().cloned());
        *counts.entry(gk).or_default() += 1;
    }
    let mut written: HashSet<String> = HashSet::new();
    for (gk, entries) in groups {
        let n_books = counts.get(&gk).copied().unwrap_or(0);
        log(format!(
            "📚 Unified glossary [{gk}]: deduplicating {} entries combined from {n_books} book glossaries…",
            entries.len()
        ));
        let n_in = entries.len();
        let (_, gj, gc, gs) = unified_paths(shared, &gk);
        let pass_before: Option<Vec<GlossaryTerm>> = glossary_history::is_enabled(cfg).then(|| entries.clone());
        let deduped = full_dedupe(cfg, entries);
        if let Some(before) = &pass_before {
            let info = PassInfo::dedup(
                "dedup_unified",
                format!("Unified glossary [{gk}] – rebuild dedup ({n_books} book glossaries)"),
            );
            glossary_history::record_dedup(&gc, &info, before, &deduped, cfg);
        }
        if deduped.is_empty() {
            continue;
        }
        write_unified_recorded(cfg, &gj, &gc, &deduped, &format!("full rebuild ({n_books} books)"))?;
        let mut s = serde_json::Map::new();
        s.insert("signature".into(), signature(cfg, &gk));
        s.insert("inputs".into(), Value::Object(inputs.clone()));
        s.insert("output".into(), stat_fingerprint(&gc));
        save_state(&gs, &s);
        log(format!(
            "📚 Unified glossary [{gk}] rebuilt: {n_books} book glossaries, {n_in} → {} entries → {}",
            deduped.len(),
            gc.display()
        ));
        written.insert(gk);
    }
    if let (Some(k), Some(sp), Some(cp), Some(sg)) = (key, state_path.as_deref(), csv_path.as_deref(), sig) {
        if !written.contains(k) {
            let mut s = serde_json::Map::new();
            s.insert("signature".into(), sg);
            s.insert("inputs".into(), Value::Object(inputs.clone()));
            s.insert("output".into(), stat_fingerprint(cp));
            save_state(sp, &s);
        }
    }
    if written.is_empty() {
        log(format!(
            "📚 Unified glossary: nothing to build — no entries found in {} book glossaries",
            books.len()
        ));
    }
    Ok(true)
}

/// `rebuild_now` (the Rebuild Now button): a forced full rebuild of every language folder.
pub fn rebuild_now(cfg: &ConfigStore, store: &GlossaryStore, log: Log) -> Result<()> {
    let Some(shared) = gf::shared_glossary_dir(cfg) else {
        log("📚 Unified glossary: no Glossary folder — nothing to rebuild".into());
        return Ok(());
    };
    rebuild(cfg, store, &shared, None, None, true, log)?;
    log("📔 Unified glossary: rebuild finished".into());
    Ok(())
}

/// `sync_phase`: the start / end-of-phase hook. Generate on: the start rebuilds; otherwise the book
/// is merged. Never fails; returns the folder key.
pub fn sync_phase(cfg: &ConfigStore, store: &GlossaryStore, book_id: &str, stage: &str, log: Log) -> Option<String> {
    if !enabled(cfg) {
        return None;
    }
    let shared = gf::shared_glossary_dir(cfg)?;
    let entries = store.list(book_id).unwrap_or_default();
    let key = book_key(cfg, store, book_id, &entries);
    let result = if stage == "start" && generate_enabled(cfg) {
        rebuild(cfg, store, &shared, Some(&key), Some(book_id), false, log)
    } else {
        merge_book(cfg, store, &shared, &key, book_id, log)
    };
    if let Err(e) = result {
        log(format!("⚠️ Unified glossary ({stage}): {e} — continuing"));
    }
    Some(key)
}

/// The unified file a book's requests read (`resolve_prompt_glossary_path`), if it exists.
pub fn prompt_glossary_path(cfg: &ConfigStore, store: &GlossaryStore, book_id: &str) -> Option<PathBuf> {
    if !enabled(cfg) {
        return None;
    }
    let shared = gf::shared_glossary_dir(cfg)?;
    let key = remembered_key(book_id).unwrap_or_else(|| {
        let entries = store.list(book_id).unwrap_or_default();
        book_key(cfg, store, book_id, &entries)
    });
    let csv = unified_paths(&shared, &key).2;
    (csv.is_file() || csv.with_extension("json").is_file()).then_some(csv)
}

/// The unified glossary's text for a request, as the file has it (written out from its JSON when
/// only that is there).
pub fn prompt_glossary_text(path: &Path, export: &crate::glossary_output::ExportOptions) -> Option<String> {
    crate::py_text::read_text(path).or_else(|| export.render(&load_unified(path)).ok())
}
/// For the settings page: the folder, its entry count and the book count.
pub fn status(cfg: &ConfigStore, store: &GlossaryStore) -> Value {
    let shared = gf::shared_glossary_dir(cfg);
    let key = describe_folder_key(cfg);
    let mut folders = Vec::new();
    if let Some(root) = shared.as_ref().map(|s| s.join(UNIFIED_FOLDER_NAME)) {
        if let Ok(rd) = std::fs::read_dir(&root) {
            for e in rd.flatten().filter(|e| e.path().is_dir()) {
                let k = e.file_name().to_string_lossy().into_owned();
                let csv = e.path().join(format!("{UNIFIED_BASENAME}.csv"));
                folders.push(json!({
                    "key": k,
                    "path": csv.to_string_lossy(),
                    "entries": load_unified(&csv).len(),
                }));
            }
        }
    }
    json!({
        "enabled": enabled(cfg),
        "shared_dir": shared.map(|p| p.to_string_lossy().into_owned()),
        "location": format!("Glossary/{UNIFIED_FOLDER_NAME}/{key}/{UNIFIED_BASENAME}.csv"),
        "folder_key": key,
        "books": store.book_ids().map(|b| b.len()).unwrap_or(0),
        "folders": folders,
    })
}

/// A glossary term built from a unified row (for callers outside this module).
pub fn to_new_term(t: &GlossaryTerm) -> NewGlossaryTerm {
    NewGlossaryTerm {
        source: t.source.clone(),
        translation: t.translation.clone(),
        category: t.category.clone(),
        gender: t.gender.clone(),
        aliases: t.aliases.clone(),
        note: t.note.clone(),
        auto_inject: true,
        extra: t.extra.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;
    use crate::glossary_request::GlossaryRequest;

    fn term(src: &str, tr: &str, cat: &str, gender: &str) -> NewGlossaryTerm {
        NewGlossaryTerm {
            source: src.into(),
            translation: tr.into(),
            category: cat.into(),
            gender: gender.into(),
            aliases: vec![],
            note: String::new(),
            auto_inject: true,
            extra: Default::default(),
        }
    }

    fn setup(pairs: &[(&str, Value)]) -> (tempfile::TempDir, GlossaryStore, ConfigStore) {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        let store = GlossaryStore::new(db.clone());
        let cfg = ConfigStore::new(db);
        let mut m = serde_json::Map::new();
        m.insert("output_directory".into(), json!(tmp.path().to_string_lossy()));
        m.insert("enable_unified_glossary".into(), json!(true));
        for (k, v) in pairs {
            m.insert((*k).to_string(), v.clone());
        }
        cfg.patch(&m).unwrap();
        (tmp, store, cfg)
    }

    #[test]
    fn folder_keys_normalize_languages() {
        assert_eq!(folder_key("ko", "English"), "korean-english");
        assert_eq!(folder_key("Chinese (Traditional)", "en"), "chinese-english");
        assert_eq!(folder_key("", ""), "other-english");
        assert_eq!(detect_text_language("김철수 이영희"), "korean");
        assert_eq!(detect_text_language("太郎 カタカナ 魔法学院"), "japanese");
        assert_eq!(detect_text_language("李明 王芳"), "chinese");
    }

    #[test]
    fn gendered_and_title_rows_stay_out_unless_the_toggle_is_off() {
        let (_t, store, cfg) = setup(&[]);
        store.add("b1", &term("김철수", "Kim Cheol-su", "character", "male")).unwrap();
        store.add("b1", &term("마탑", "Magic Tower", "term", "")).unwrap();
        store.add("b1", &term("책", "The Book", "book", "")).unwrap();
        let kept = strip_non_shareable(&cfg, store.list("b1").unwrap());
        assert_eq!(kept.iter().map(|t| t.source.as_str()).collect::<Vec<_>>(), vec!["마탑"]);
        let mut m = serde_json::Map::new();
        m.insert("unified_glossary_exclude_gender_entries".into(), json!(false));
        cfg.patch(&m).unwrap();
        assert_eq!(strip_non_shareable(&cfg, store.list("b1").unwrap()).len(), 2);
    }

    #[test]
    fn merge_writes_once_and_skips_an_unchanged_book() {
        let (tmp, store, cfg) = setup(&[]);
        store.add("b1", &term("마탑", "Magic Tower", "term", "")).unwrap();
        let mut lines = Vec::new();
        let key = sync_phase(&cfg, &store, "b1", "start", &mut |l| lines.push(l)).unwrap();
        assert_eq!(key, "korean-english");
        let csv = tmp.path().join("Glossary").join(UNIFIED_FOLDER_NAME).join(&key).join("glossary_unified.csv");
        assert!(csv.is_file());
        lines.clear();
        sync_phase(&cfg, &store, "b1", "end", &mut |l| lines.push(l));
        assert!(lines.iter().any(|l| l.contains("skipping merge")), "{lines:?}");
        // A second book's entry joins; the same raw name from it replaces the row.
        store.add("b2", &term("마탑", "Mage Tower", "term", "")).unwrap();
        store.add("b2", &term("검성", "Sword Saint", "term", "")).unwrap();
        sync_phase(&cfg, &store, "b2", "end", &mut |_| {});
        let terms = load_unified(&csv);
        assert_eq!(terms.len(), 2);
        assert!(terms.iter().any(|t| t.translation == "Mage Tower"));
        // Requests leave out the raw names the book already sends.
        store.add("b3", &term("검성", "Saint of the Sword", "term", "")).unwrap();
        let req = GlossaryRequest { book_id: "b3", source_text: Some("검성이 마탑에 왔다."), ..Default::default() };
        let block = store.request_block(&req).unwrap().prompt_block;
        assert!(block.contains("* 검성 = Saint of the Sword") && !block.contains("Sword Saint"), "{block}");
        assert!(block.contains("* 마탑 = Mage Tower"), "{block}");
    }

    #[test]
    fn generate_rebuilds_from_every_book_and_combine_all_uses_one_folder() {
        let (tmp, store, cfg) = setup(&[
            ("generate_unified_glossary", json!(true)),
            ("unified_glossary_combine_all_languages", json!(true)),
        ]);
        store.add("b1", &term("마탑", "Magic Tower", "term", "")).unwrap();
        store.add("b2", &term("魔塔", "Demon Tower", "term", "")).unwrap();
        let key = sync_phase(&cfg, &store, "b1", "start", &mut |_| {}).unwrap();
        assert_eq!(key, "all-english");
        let csv = tmp.path().join("Glossary").join(UNIFIED_FOLDER_NAME).join("all-english").join("glossary_unified.csv");
        assert_eq!(load_unified(&csv).len(), 2);
        let mut lines = Vec::new();
        sync_phase(&cfg, &store, "b1", "start", &mut |l| lines.push(l));
        assert!(lines.iter().any(|l| l.contains("is up to date")), "{lines:?}");
    }

    #[test]
    fn disabled_does_nothing() {
        let (_t, store, cfg) = setup(&[("enable_unified_glossary", json!(false))]);
        store.add("b1", &term("마탑", "Magic Tower", "term", "")).unwrap();
        assert!(sync_phase(&cfg, &store, "b1", "start", &mut |_| {}).is_none());
        assert!(prompt_glossary_path(&cfg, &store, "b1").is_none());
    }

    #[test]
    fn diff_history_gets_a_dedup_pass_and_a_named_version_per_unified_write() {
        let (tmp, store, cfg) = setup(&[("glossary_diff_tracking", json!(true))]);
        store.add("b1", &term("Tower", "Magic Tower", "term", "")).unwrap();
        let key = sync_phase(&cfg, &store, "b1", "end", &mut |_| {}).unwrap();
        let csv = tmp.path().join("Glossary").join(UNIFIED_FOLDER_NAME).join(&key).join("glossary_unified.csv");
        assert!(csv.is_file());
        store.add("b2", &term("Tower", "Mage Tower", "term", "")).unwrap();
        store.add("b2", &term("Saint", "Sword Saint", "term", "")).unwrap();
        sync_phase(&cfg, &store, "b2", "end", &mut |_| {});

        let rows = glossary_history::versions(&csv); // newest first
        let files: Vec<_> = rows.iter().filter(|r| !glossary_history::is_pass(r)).collect();
        let passes: Vec<_> = rows.iter().filter(|r| glossary_history::is_pass(r)).collect();
        assert_eq!(files.len(), 2, "{rows:?}");
        assert!(files.iter().all(|r| r.operation == glossary_history::OPERATION_UNIFIED));
        assert_eq!(files[0].label, "Unified · this book's merge (b2)");
        assert_eq!(passes.len(), 2);
        assert!(passes.iter().all(|r| r.operation == "dedup_unified"));
        // b2's merge: the unified row and b2's two entries before, two after (one replaced)
        assert_eq!(passes[0].entries_before, Some(3));
        assert_eq!(passes[0].entries, 2);
        assert_eq!(passes[0].label, format!("Dedup · Unified [{key}] this book's merge (b2, 2 book entries)"));
    }
}
