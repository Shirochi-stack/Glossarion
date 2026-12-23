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
use crate::glossary_matching::{Prepared, TranslatedText};
use crate::glossary_output::ExportOptions;
use crate::glossary_rules::CompressionSettings;
use crate::py_text;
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
    /// The Relations & Gender Tracker's genders for this chapter.
    pub genders: Option<&'a GenderContext>,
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
    genders: Option<&'a GenderContext>,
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
        if req.book_id != "global" {
            let names: HashSet<String> = own.iter().map(|t| py_text::nfc_casefold(py_text::strip(&t.source))).collect();
            let global = self.list("global").unwrap_or_default();
            own.extend(global.into_iter().filter(|t| !names.contains(&py_text::nfc_casefold(py_text::strip(&t.source)))));
        }
        if own.is_empty() && !path.as_ref().is_some_and(|p| p.is_file()) {
            // No glossary of its own: PySide6 sends the companions only after a book glossary.
            return Ok(GlossaryInjection::default());
        }
        let mut sent = raw_names(&own);
        // The editor's "Auto-inject" switch keeps an entry out of every request.
        let rows: Vec<GlossaryTerm> = own.into_iter().filter(|t| t.auto_inject && !t.source.trim().is_empty()).collect();
        let aliases: HashMap<String, Vec<String>> = rows
            .iter()
            .filter(|t| t.aliases.iter().any(|a| !a.trim().is_empty()))
            .map(|t| (py_text::strip(&t.source).to_string(), t.aliases.clone()))
            .collect();

        let mut sources = vec![Source {
            text: if rows.is_empty() { String::new() } else { export.render(&rows)? },
            path: path.clone(),
            exclude: HashSet::new(),
            aliases: Some(&aliases),
            genders: req.genders,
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
                        genders: None,
                        max_whole_chars: None,
                    });
                    sent.extend(raw_names(&load_extension_terms(&file)));
                }
            }
            if let Some(file) = crate::unified_glossary::prompt_glossary_path(&cfg, self, req.book_id) {
                if let Some(text) = crate::unified_glossary::prompt_glossary_text(&file, &export) {
                    sources.push(Source {
                        text,
                        path: Some(file),
                        exclude: sent,
                        aliases: None,
                        genders: None,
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
            let opts = CompressOptions {
                glossary_path: s.path.as_deref(),
                exclude_raw_names: Some(&s.exclude),
                translated_text: translated.as_ref(),
                genders: s.genders,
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
        out.prompt_block = merge_glossary_texts(&texts, &[]);
        Ok(out)
    }
}

fn raw_names(terms: &[GlossaryTerm]) -> HashSet<String> {
    terms
        .iter()
        .map(|t| py_text::nfc_casefold(py_text::strip(&t.source)))
        .filter(|n| !n.is_empty())
        .collect()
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
    if matches!(py_text::strip(&text).chars().next(), Some('{' | '[')) {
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