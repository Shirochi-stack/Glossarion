//! The glossary block of one model request: PySide6's `build_system_prompt` without the prompt
//! itself.
//!
//! The book's own glossary, the glossary extension ("Add Additional Glossary") and the cross-novel
//! unified glossary ("Enable Unified Glossary") are compressed against the text of the request, a raw
//! name is taken from the first of them that has it, and what is left becomes one block. The caller
//! puts the user's "Glossary Append Format" in front of it.

use crate::gender_tracking::GenderContext;
use crate::glossary::{load_extension_terms, GlossaryInjection, GlossaryStore, GlossaryTerm};
use crate::glossary_compressor::{
    compress_prepared, count_entries, drop_covered_names, merge_glossary_texts, CompressOptions, Compressed, Piece,
};
use crate::glossary_files::file_with_rows;
use crate::glossary_matching::{Prepared, TranslatedText};
use crate::glossary_output::ExportOptions;
use crate::glossary_rules::CompressionSettings;
use crate::py_text;
use crate::relations_tracking;
use crate::relations_view::{self, RequestChapter};
use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// A unified glossary that was not compressed is left out above this size.
const MAX_WHOLE_UNIFIED_CHARS: usize = 200_000;

/// What a request needs a glossary for.
#[derive(Clone, Copy, Default)]
pub struct GlossaryRequest<'a> {
    pub book_id: &'a str,
    /// The text being translated, as it is sent. None sends the whole glossary: there is no text to
    /// match it against (a picture sent without OCR).
    pub source_text: Option<&'a str>,
    /// The translation so far (refinement): entries already applied in it are left out.
    pub translated_text: Option<&'a str>,
    /// The chapter of the request, whose genders and relations the Relations & Gender Tracker gives.
    pub chapter: Option<&'a RequestChapter>,
    /// The chapter whose genders the request has, when that is another one: refinement and headers have
    /// those of the chapter translated last. It gives no relations.
    pub gender_chapter: Option<&'a RequestChapter>,
    /// The text was read by OCR, which drops most Korean word spaces (manga pages).
    pub ocr_source: bool,
    /// Without the extension and the unified glossary (manga pages, async batch).
    pub book_only: bool,
}

/// One glossary to compress.
struct Source<'a> {
    text: String,
    path: Option<PathBuf>,
    exclude: HashSet<String>,
    aliases: Option<&'a HashMap<String, Vec<String>>>,
    max_whole_chars: Option<usize>,
}

impl GlossaryStore {
    /// The book's `glossary.csv`, beside which its trackers and reviewed overrides lie.
    pub fn glossary_path(&self, book_id: &str) -> Option<PathBuf> {
        let folder = self.db().get_book(book_id).ok().flatten()?.output_folder;
        (!folder.trim().is_empty()).then(|| Path::new(&folder).join("glossary.csv"))
    }

    /// The glossary text this request carries, empty when nothing in it matches.
    pub fn request_block(&self, req: &GlossaryRequest) -> Result<GlossaryInjection> {
        let cfg = self.settings();
        let settings = CompressionSettings::from_config(&cfg);
        let export = ExportOptions::from_config(&cfg);
        let path = self.glossary_path(req.book_id);

        let mut own = self.list(req.book_id)?;
        // The file's own text while it holds these rows; edited or switched-off ones are written out.
        let file_text = path
            .as_deref()
            .filter(|_| own.iter().all(|t| t.auto_inject))
            .and_then(|p| file_with_rows(p.parent()?, &own))
            .and_then(|p| py_text::read_text(&p))
            .filter(|text| !(settings.compress && is_json(text)));
        let in_file = own.len();
        if req.book_id != "global" {
            let names: HashSet<String> = own.iter().map(|t| py_text::nfc_casefold(py_text::strip(&t.source))).collect();
            let global = self.list("global").unwrap_or_default();
            own.extend(global.into_iter().filter(|t| !names.contains(&py_text::nfc_casefold(py_text::strip(&t.source)))));
        }
        if own.is_empty() && !path.as_ref().is_some_and(|p| p.is_file()) {
            // No glossary of its own: PySide6 sends the companions only after a book glossary.
            return Ok(GlossaryInjection::default());
        }
        let stored = own.len();
        let mut sent = match &file_text {
            Some(text) => names_read(text, &own),
            None => raw_names(&own),
        };
        // The editor's "Auto-inject" switch keeps an entry out of every request.
        let rows: Vec<GlossaryTerm> = own.into_iter().filter(|t| t.auto_inject && !t.source.trim().is_empty()).collect();
        let aliases: HashMap<String, Vec<String>> = rows
            .iter()
            .filter(|t| t.aliases.iter().any(|a| !a.trim().is_empty()))
            .map(|t| (py_text::strip(&t.source).to_string(), t.aliases.clone()))
            .collect();

        let mut sources = vec![Source {
            text: match file_text {
                Some(text) if stored == in_file => text,
                _ if rows.is_empty() => String::new(),
                _ => export.render(&rows)?,
            },
            path: path.clone(),
            exclude: HashSet::new(),
            aliases: Some(&aliases),
            max_whole_chars: None,
        }];
        if !req.book_only {
            if let Some(file) = extension_path(&cfg) {
                if let Some(text) = extension_text(&file, &export)? {
                    sources.push(Source {
                        text,
                        // PySide6 keeps its copy of the extension beside the book's glossary.
                        path: path.as_ref().map(|p| p.with_file_name("glossary_extension.csv")).or(Some(file.clone())),
                        exclude: sent.clone(),
                        aliases: None,
                        max_whole_chars: None,
                    });
                    let terms = load_extension_terms(&file);
                    sent.extend(py_text::read_text(&file).map(|t| names_read(&t, &terms)).unwrap_or_default());
                }
            }
            if let Some(file) = crate::unified_glossary::prompt_glossary_path(&cfg, self, req.book_id) {
                if let Some(text) = crate::unified_glossary::prompt_glossary_text(&file, &export) {
                    sources.push(Source {
                        text,
                        path: Some(file),
                        exclude: sent,
                        aliases: None,
                        max_whole_chars: Some(MAX_WHOLE_UNIFIED_CHARS),
                    });
                }
            }
        }

        let source_text = req.source_text.filter(|t| settings.compress && !t.is_empty());
        let prepared = source_text.map(Prepared::new);
        let translated = req.translated_text.filter(|t| !t.trim().is_empty()).map(TranslatedText::new);
        let mut out = GlossaryInjection { total_in_glossary: rows.len(), ..Default::default() };
        let mut texts: Vec<String> = Vec::new();
        for (n, s) in sources.iter().enumerate() {
            // each glossary's genders are those of the tracker beside it
            let genders = s.path.as_deref().and_then(|p| GenderContext::for_request(&cfg, p, req.gender_chapter.or(req.chapter)));
            let opts = CompressOptions {
                glossary_path: s.path.as_deref(),
                exclude_raw_names: Some(&s.exclude),
                translated_text: translated.as_ref(),
                genders: genders.as_ref(),
                ocr_source: req.ocr_source,
                aliases: s.aliases,
                logs_dir: self.logs_dir(),
                ..CompressOptions::new(&settings)
            };
            let piece = match (source_text, &prepared) {
                (Some(text), Some(prepared)) => compress_prepared(&s.text, text, prepared, opts),
                _ if s.max_whole_chars.is_some_and(|max| s.text.chars().count() > max) => Compressed::default(),
                _ if s.exclude.is_empty() => Compressed { text: s.text.clone(), ..Default::default() },
                _ => compress_prepared(
                    &s.text,
                    " ",
                    &Prepared::default(),
                    CompressOptions { keep_all: true, translated_text: None, ..opts },
                ),
            };
            out.excluded_applied_count += piece.excluded_applied;
            out.relaxed |= n == 0 && piece.relaxed;
            texts.push(piece.text);
        }
        // only the book's own glossary gets the relations column
        let relations = path.as_deref().and_then(|p| relations_column(&cfg, p, &texts[0], req.chapter?));
        let mut extra_column = None;
        if let Some((text, line, field)) = relations {
            out.relations_log = Some(line);
            extra_column = (text != texts[0]).then_some(field);
            texts[0] = text;
        }
        if let (Some(prepared), true) = (&prepared, texts.len() > 1) {
            // A short name that is only there inside a longer name another glossary sends.
            let pieces = texts
                .into_iter()
                .zip(&sources)
                .map(|(text, s)| Piece { text, glossary_path: s.path.as_deref(), aliases: s.aliases })
                .collect();
            texts = drop_covered_names(pieces, prepared, &settings);
        }
        out.injected_count = texts.iter().map(|t| count_entries(t)).sum();
        out.matched_count = out.injected_count + out.excluded_applied_count;
        out.prompt_block = merge_glossary_texts(&texts, extra_column.as_deref().as_slice());
        Ok(out)
    }
}

/// `_inject_glossary_relations`: the glossary text with what the Relations Tracker (when it is on)
/// knows up to `chapter`, the line for the log and the column's name.
fn relations_column(
    cfg: &crate::config::ConfigStore,
    glossary_path: &Path,
    text: &str,
    chapter: &RequestChapter,
) -> Option<(String, String, String)> {
    if !cfg.get_bool_any(&[relations_tracking::CONFIG_ENABLE], false) {
        return None;
    }
    let tracker = relations_tracking::load_for_glossary(glossary_path)?;
    let mode = cfg.get_str(relations_tracking::CONFIG_HISTORY_MODE).unwrap_or_default();
    let field = crate::glossary_prompt::relations_field_name(
        &cfg.get_str(relations_tracking::CONFIG_FIELD).unwrap_or_default(),
    );
    let (text, stats) =
        relations_view::inject_relations_column(text, &tracker, chapter, &field, relations_view::history_mode(&mode))?;
    Some((text, stats.log_line(), field))
}

fn raw_names(terms: &[GlossaryTerm]) -> HashSet<String> {
    terms
        .iter()
        .map(|t| py_text::nfc_casefold(py_text::strip(&t.source)))
        .filter(|n| !n.is_empty())
        .collect()
}

/// The raw names PySide6 finds in a glossary file (`glossary_raw_names`), so that the next glossaries
/// leave them out: none in one it does not know (a table without column names, a list with a byte order
/// mark, a JSON object), whose names are then sent again.
fn names_read(text: &str, terms: &[GlossaryTerm]) -> HashSet<String> {
    let first = text.lines().map(py_text::strip).find(|l| !l.is_empty()).unwrap_or_default();
    let known = first.starts_with('[')
        || first.to_lowercase().starts_with("glossary columns:")
        || first.starts_with("===")
        || first.starts_with("* ")
        || first.split(',').any(|column| column.trim_matches('"') == "raw_name");
    if known { raw_names(terms) } else { HashSet::new() }
}

fn is_json(text: &str) -> bool {
    matches!(py_text::strip(text).chars().next(), Some('{' | '['))
}

/// "Add Additional Glossary" with "Additional Glossary Path".
fn extension_path(cfg: &crate::config::ConfigStore) -> Option<PathBuf> {
    if !cfg.get_bool_any(&["add_additional_glossary"], false) {
        return None;
    }
    let path = PathBuf::from(cfg.get_str("additional_glossary_path")?.trim());
    path.is_file().then_some(path)
}

/// The extension as text; a JSON one is written out in the glossary format of the settings.
fn extension_text(file: &Path, export: &ExportOptions) -> Result<Option<String>> {
    let Some(text) = py_text::read_text(file) else {
        return Ok(None);
    };
    if is_json(&text) {
        let terms = load_extension_terms(file);
        return if terms.is_empty() { Ok(None) } else { export.render(&terms).map(Some) };
    }
    Ok(Some(text))
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::{BookRecord, Db};
    use crate::glossary::NewGlossaryTerm;
    use crate::glossary_files::shared_glossary_dir;
    use crate::unified_glossary::UNIFIED_FOLDER_NAME;
    use serde_json::{json, Value};

    fn term(source: &str, translation: &str, category: &str, gender: &str) -> NewGlossaryTerm {
        NewGlossaryTerm {
            source: source.into(),
            translation: translation.into(),
            category: category.into(),
            gender: gender.into(),
            aliases: vec![],
            note: String::new(),
            auto_inject: true,
            extra: Default::default(),
        }
    }

    /// A store whose book "b1" has its output folder in the returned directory.
    fn store(settings: &[(&str, Value)]) -> (tempfile::TempDir, GlossaryStore) {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        db.upsert_book(&BookRecord {
            id: "b1".into(),
            title: "Book".into(),
            translated_title: None,
            author: String::new(),
            source_path: String::new(),
            output_folder: dir.path().join("Book").to_string_lossy().into(),
            cover_href: None,
            accent: String::new(),
            total_chapters: 0,
            completed_chapters: 0,
            status: String::new(),
            created_at: 0,
            updated_at: 0,
        })
        .unwrap();
        std::fs::create_dir_all(dir.path().join("Book")).unwrap();
        let store = GlossaryStore::new(db);
        let mut all: serde_json::Map<String, Value> =
            [("output_directory".to_string(), json!(dir.path().to_string_lossy()))].into_iter().collect();
        all.extend(settings.iter().map(|(k, v)| (k.to_string(), v.clone())));
        store.settings().patch(&all).unwrap();
        (dir, store)
    }

    fn block(store: &GlossaryStore, text: Option<&str>) -> String {
        let req = GlossaryRequest { book_id: "b1", source_text: text, ..Default::default() };
        store.request_block(&req).unwrap().prompt_block
    }

    #[test]
    fn a_long_glossary_is_sent_without_a_size_limit() {
        let (_dir, store) = store(&[]);
        let names: Vec<String> = ('가'..='힣').step_by(9).take(900).map(|c| format!("{c}람산")).collect();
        for name in &names {
            store.add("b1", &term(name, &format!("The Mountain of {name}"), "term", "")).unwrap();
        }
        let sent = block(&store, Some(&names.join(" ")));
        assert!(sent.len() > 30_000);
        assert_eq!(sent.lines().filter(|l| l.starts_with("* ")).count(), 900);
        // with compression off, whatever the text says
        store.settings().patch(&[("compress_glossary_prompt".into(), json!(false))].into_iter().collect()).unwrap();
        assert_eq!(block(&store, Some("nothing")).lines().filter(|l| l.starts_with("* ")).count(), 900);
    }

    const OWN_FILE: &str = "Glossary Columns: translated_name, raw_name, gender, description\n\n\
        === TERMS ===\n* Frost Blade (서리검) [Male]: a sword\n* Gate (성문)\n\n\
        === CHARACTERS ===\n* Mina (미나) [Female]: a guard\n* Aron (아론) [Male]\n";

    /// Loads `text` as the book's glossary, as a run and "Load Glossary" do.
    fn load(dir: &tempfile::TempDir, store: &GlossaryStore, name: &str, text: &str) -> PathBuf {
        let (file, folder) = (dir.path().join(name), dir.path().join("Book"));
        std::fs::write(&file, text).unwrap();
        let items = crate::glossary::parse_glossary_file_items(&file).unwrap();
        let terms: Vec<_> = items.into_iter().map(|(t, _)| t).collect();
        store.load_book_file("b1", &file, &terms, &folder).unwrap();
        folder
    }

    /// PySide6 sends the lines of the glossary file, not a file of its own making.
    #[test]
    fn a_loaded_glossary_is_sent_as_its_file_has_it() {
        let (dir, store) = store(&[]);
        store.add("b1", &term("옛것", "Old Thing", "term", "")).unwrap();
        let folder = load(&dir, &store, "mine.csv", OWN_FILE);
        assert_eq!(std::fs::read_to_string(folder.join("glossary.csv")).unwrap(), OWN_FILE);
        let sent = block(&store, Some("미나와 아론이 서리검을 들고 성문에 섰다. 옛것."));
        assert_eq!(sent, OWN_FILE.trim());
        // a switched-off row is left out of the text written from the rows
        let id = store.list("b1").unwrap().iter().find(|t| t.source == "성문").unwrap().id;
        store.update(id, &[("auto_inject".into(), json!(false))].into_iter().collect()).unwrap();
        let sent = block(&store, Some("미나와 아론이 서리검을 들고 성문에 섰다."));
        assert!(!sent.contains("성문") && sent.contains("* 미나 = Mina [Female]: a guard"), "{sent}");
    }

    /// The text `glossary_document.write_token_csv` gives for the same edits.
    #[test]
    fn an_edited_glossary_keeps_the_order_of_its_file() {
        let (dir, store) = store(&[("custom_glossary_fields", json!(["description", "rank"]))]);
        let folder = load(&dir, &store, "mine.csv", OWN_FILE);
        let id = |raw: &str| store.list("b1").unwrap().iter().find(|t| t.source == raw).unwrap().id;
        store.update(id("아론"), &[("translation".into(), json!("Aaron"))].into_iter().collect()).unwrap();
        store.update(id("미나"), &[("extra".into(), json!({"rank": "A"}))].into_iter().collect()).unwrap();
        store.add("b1", &term("탑", "Tower", "terms", "")).unwrap();
        store.save_edited_files("b1", &folder).unwrap();
        let edited = "Glossary Columns: raw_name, translated_name, gender, description, description, rank\n\n\
            === TERMS ===\n* 서리검 = Frost Blade [Male]: a sword\n* 성문 = Gate\n* 탑 = Tower\n\n\
            === CHARACTERS ===\n* 미나 = Mina [Female]: a guard | rank: A\n* 아론 = Aaron [Male]\n";
        assert_eq!(std::fs::read_to_string(folder.join("glossary.csv")).unwrap(), edited);
        store.settings().patch(&[("compress_glossary_prompt".into(), json!(false))].into_iter().collect()).unwrap();
        assert_eq!(block(&store, Some("미나")), edited.trim());
        // an extraction writes it sorted again
        store.write_book_files("b1", &folder).unwrap();
        let text = std::fs::read_to_string(folder.join("glossary.csv")).unwrap();
        assert!(text.find("CHARACTERS").unwrap() < text.find("TERMS").unwrap());
    }

    /// The file `GlossaryDocument.remove_duplicates` leaves: the order and the sections of the file, genders
    /// with a capital, and a gender and a description that stood in each other's place put right.
    #[test]
    fn removing_duplicates_keeps_the_order_and_the_sections_of_the_file() {
        let (dir, store) = store(&[]);
        let text = "Glossary Columns: raw_name, translated_name, gender, description\n\n=== ABILITYS ===\n* 불꽃 = Flame\n\n\
            === CHARACTERS ===\n* 서린 = Seorin [female]\n* 민호 = Minho [male]: A guard\n\
            * 수아 = Sua [A quiet girl who sells flowers at the gate]\n* 민호님 = Minho [male]\n\
            * 하준 = Hajun: male,A boatman\n";
        let folder = load(&dir, &store, "mine.csv", text);
        assert_eq!(store.deduplicate("b1").unwrap().removed, 1);
        store.save_edited_files("b1", &folder).unwrap();
        assert_eq!(
            std::fs::read_to_string(folder.join("glossary.csv")).unwrap(),
            "Glossary Columns: raw_name, translated_name, gender, description, description\n\n=== ABILITYS ===\n* 불꽃 = Flame\n\n\
             === CHARACTERS ===\n* 서린 = Seorin [Female]\n* 민호 = Minho [Male]: A guard\n\
             * 수아 = Sua: A quiet girl who sells flowers at the gate\n* 하준 = Hajun [Male]: A boatman\n"
        );
    }

    /// PySide6 always uses the glossary in the book's output folder.
    #[test]
    fn a_glossary_another_program_left_in_the_output_folder_is_found() {
        use crate::glossary_files::unread_book_file;
        let (dir, store) = store(&[]);
        let folder = dir.path().join("Book");
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("glossary.csv");
        assert_eq!(unread_book_file(&folder, false), None);
        std::fs::write(&file, OWN_FILE).unwrap();
        assert_eq!(unread_book_file(&folder, false), Some(file.clone()));
        // entries of an older version of this app, with nothing known about the file
        assert_eq!(unread_book_file(&folder, true), None);
        load(&dir, &store, "Book/glossary.csv", OWN_FILE);
        assert_eq!(unread_book_file(&folder, true), None);
        store.add("b1", &term("탑", "Tower", "terms", "")).unwrap();
        store.save_edited_files("b1", &folder).unwrap();
        assert_eq!(unread_book_file(&folder, true), None);
        std::fs::write(&file, OWN_FILE).unwrap();
        assert_eq!(unread_book_file(&folder, true), Some(file));
    }

    #[test]
    fn a_table_stays_a_table_and_the_book_title_goes_on_top() {
        let (dir, store) = store(&[]);
        let table = "type,raw_name,translated_name,gender\nterms,성문,Gate,\ncharacter,미나,Mina,Female\n";
        let folder = load(&dir, &store, "table.csv", table);
        let id = store.list("b1").unwrap()[0].id;
        store.update(id, &[("translation".into(), json!("Great Gate"))].into_iter().collect()).unwrap();
        store.save_edited_files("b1", &folder).unwrap();
        assert_eq!(
            std::fs::read_to_string(folder.join("glossary.csv")).unwrap(),
            "type,raw_name,translated_name,gender,description\nterms,성문,Great Gate,,\ncharacter,미나,Mina,Female,\n"
        );
        load(&dir, &store, "mine.csv", OWN_FILE);
        store.add("b1", &term("푸른 탑", "Blue Tower", "book", "")).unwrap();
        store.insert_title_in_file("b1", &folder).unwrap();
        let with_title = OWN_FILE.replacen("\n\n", "\n\n=== BOOKS ===\n* 푸른 탑 = Blue Tower\n\n", 1);
        assert_eq!(std::fs::read_to_string(folder.join("glossary.csv")).unwrap(), with_title);
        assert_eq!(block(&store, None), with_title.trim());
    }

    /// Without compression a JSON glossary goes out as it is; compressed, its entries do.
    #[test]
    fn a_json_glossary_is_sent_as_it_is_only_uncompressed() {
        let (dir, store) = store(&[]);
        let json_text = "{\n  \"성문\": \"Gate\",\n  \"미나\": \"Mina\"\n}";
        let folder = load(&dir, &store, "old.json", json_text);
        assert!(std::fs::read_to_string(folder.join("glossary.csv")).unwrap().contains("* 성문 = Gate"));
        assert!(block(&store, Some("성문")).ends_with("* 성문 = Gate"));
        store.settings().patch(&[("compress_glossary_prompt".into(), json!(false))].into_iter().collect()).unwrap();
        assert_eq!(block(&store, Some("성문")), json_text);
    }

    #[test]
    fn the_auto_inject_switch_and_typed_aliases_keep_working() {
        let (_dir, store) = store(&[]);
        let mut off = term("서준", "Seojun", "term", "");
        off.auto_inject = false;
        store.add("b1", &off).unwrap();
        let mut aliased = term("하린", "Harin", "character", "Female");
        aliased.aliases = vec!["검은 늑대".into()];
        store.add("b1", &aliased).unwrap();
        assert!(block(&store, Some("검은 늑대가 서준을 보았다.")).ends_with("* 하린 = Harin [Female]"));
        assert_eq!(block(&store, Some("늑대가 서준을 보았다.")), "");
        let whole = block(&store, None);
        assert!(whole.contains("하린") && !whole.contains("서준"));
    }

    /// The trackers of the book speak for the chapter of the request; the extension has its own.
    #[test]
    fn a_request_carries_the_genders_and_relations_known_at_its_chapter() {
        let ext_dir = tempfile::tempdir().unwrap();
        let ext = ext_dir.path().join("more.csv");
        std::fs::write(&ext, "Glossary Columns: translated_name (raw_name) [gender]\n=== CHARACTERS ===\n* Doyun (도윤) [male]\n").unwrap();
        let (dir, store) = store(&[
            ("glossary_enable_relations_tracker", json!(true)),
            ("add_additional_glossary", json!(true)),
            ("additional_glossary_path", json!(ext.to_string_lossy())),
        ]);
        store.add("b1", &term("하린", "Harin", "character", "Female")).unwrap();
        store.add("b1", &term("서연", "Seoyeon", "character", "Female")).unwrap();
        let folder = dir.path().join("Book");
        let place = |n: i64| json!({"chapter_index": n - 1, "chapter_num": n, "chapter_file": format!("c{n}.xhtml")});
        let seen = |n: i64, field: &str, value: &str| {
            let mut o = place(n);
            o[field] = json!(value);
            o
        };
        let relations = json!({"version": 1, "entries": {"서연": {"raw_name": "서연", "translated_name": "Seoyeon", "relations": {
            "하린": {"target_raw": "하린", "target_translated": "Harin",
                    "occurrences": [seen(1, "label", "Rival"), seen(4, "label", "Friend")]}}}}});
        std::fs::write(folder.join("relations_tracker.json"), relations.to_string()).unwrap();
        let genders = json!({"entries": {"하린": {"raw_name": "하린", "decision": "auto", "genders": {},
            "occurrences": [seen(1, "gender", "male"), seen(4, "gender", "female")]}}});
        std::fs::write(folder.join("gender_gender_tracker.json"), genders.to_string()).unwrap();
        let request = |chapter: Option<&RequestChapter>, gender_chapter: Option<&RequestChapter>| {
            let source_text = Some("하린, 서연, 도윤");
            store.request_block(&GlossaryRequest { book_id: "b1", source_text, chapter, gender_chapter, ..Default::default() })
        };
        let send = |chapter: Option<&RequestChapter>| request(chapter, None).unwrap();
        let at = |n: i64| RequestChapter { num: Some(n as f64), file: format!("c{n}.xhtml"), ..Default::default() };
        let early = send(Some(&at(1)));
        assert!(early.prompt_block.contains("* 하린 = Harin [Male]"), "{}", early.prompt_block);
        assert!(early.prompt_block.contains("Rival") && !early.prompt_block.contains("Friend"), "{}", early.prompt_block);
        assert!(early.prompt_block.contains("도윤"));
        assert!(early.relations_log.unwrap().contains("up to Ch. 1"));
        let late = send(Some(&at(4))).prompt_block;
        assert!(late.contains("하린 = Harin [Female]") && late.contains("Friend"), "{late}");
        // refinement: the genders of the chapter translated last, no relations
        let refined = request(None, Some(&at(1))).unwrap().prompt_block;
        assert!(refined.contains("하린 = Harin [Male]") && !refined.contains("Rival"), "{refined}");
        // no chapter, or the book title: no relations
        let title = RequestChapter { whole_book: true, ..Default::default() };
        for chapter in [None, Some(&title)] {
            let sent = send(chapter);
            assert!(!sent.prompt_block.contains("Rival") && sent.relations_log.is_none());
        }
        store.settings().patch(&[("glossary_enable_relations_tracker".into(), json!(false))].into_iter().collect()).unwrap();
        assert!(!send(Some(&at(4))).prompt_block.contains("Friend"));
    }

    #[test]
    fn a_book_without_a_glossary_file_sends_nothing() {
        let (dir, store) = store(&[("enable_unified_glossary", json!(true))]);
        // the unified glossary of a Korean book, whose language only its metadata.json tells
        std::fs::write(dir.path().join("Book/metadata.json"), r#"{"detected_language": "korean"}"#).unwrap();
        let folder = shared_glossary_dir(&store.settings()).unwrap().join(UNIFIED_FOLDER_NAME).join("korean-english");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("glossary_unified.csv"), "=== TERMS ===\n* 마탑 = Mage Tower\n").unwrap();
        assert_eq!(block(&store, Some("마탑에 갔다.")), "");
        // an empty book glossary (only its header) does not hold the unified one back
        std::fs::write(dir.path().join("Book/glossary.csv"), "type,raw_name,translated_name\n").unwrap();
        assert_eq!(block(&store, Some("마탑에 갔다.")), "=== TERMS ===\n* 마탑 = Mage Tower");
        let manga = GlossaryRequest { book_id: "b1", source_text: Some("마탑"), book_only: true, ..Default::default() };
        assert_eq!(store.request_block(&manga).unwrap().prompt_block, "");
        // not compressed, a unified glossary this big is left out
        let big: String = (0..20_000).map(|i| format!("* 마탑{i} = Mage Tower {i}\n")).collect();
        std::fs::write(folder.join("glossary_unified.csv"), format!("=== TERMS ===\n{big}")).unwrap();
        assert_eq!(block(&store, None), "");
    }

    #[test]
    fn a_short_name_inside_a_longer_one_of_the_extension_is_left_out() {
        let (dir, store) = store(&[]);
        store.add("b1", &term("利奥", "Leo", "term", "")).unwrap();
        store.add("b1", &term("长剑", "Longsword", "term", "")).unwrap();
        let ext = dir.path().join("more.csv");
        std::fs::write(&ext, "=== CHARACTERS ===\n* Elliot (埃利奥特) [male]\n* Sword (长剑)\n").unwrap();
        store
            .settings()
            .patch(
                &[
                    ("add_additional_glossary".to_string(), json!(true)),
                    ("additional_glossary_path".to_string(), json!(ext.to_string_lossy())),
                ]
                .into_iter()
                .collect(),
            )
            .unwrap();
        let sent = block(&store, Some("埃利奥特拔出长剑。"));
        assert!(sent.contains("* Elliot (埃利奥特) [Male]"), "{sent}");
        assert!(sent.contains("* 长剑 = Longsword") && !sent.contains("Leo") && !sent.contains("* Sword"), "{sent}");
        assert!(block(&store, Some("埃利奥特和利奥。")).contains("* 利奥 = Leo"));
    }
}