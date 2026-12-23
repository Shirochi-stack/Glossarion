//! What a request's glossary compression sends, for both apps: `fixtures/glossary_request.json` holds
//! invented texts and glossaries with the results PySide6 gives (`tests/test_glossary_request_parity.py`
//! writes and checks them).

use glossarion_core::db::Db;
use glossarion_core::gender_tracking::{tracker_path_for_glossary, GenderContext};
use glossarion_core::glossary::GlossaryStore;
use glossarion_core::glossary_compressor::{
    allowlist_path, compress, drop_covered_names, merge_glossary_texts, CompressOptions, Piece,
};
use glossarion_core::glossary_matching::{MatchConfig, NameIndex, Prepared, ScopedMatcher, TranslatedText};
use glossarion_core::glossary_rules::{parse_strict_scope, CompressionSettings};
use glossarion_core::glossary_translit::is_transliterated;
use glossarion_core::relations_view::RequestChapter;
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

fn cases(kind: &str) -> Vec<Value> {
    let all: Value = serde_json::from_str(include_str!("fixtures/glossary_request.json")).unwrap();
    all[kind].as_array().unwrap().clone()
}

fn text<'a>(case: &'a Value, key: &str) -> &'a str {
    case[key].as_str().unwrap_or("")
}

fn strings(case: &Value, key: &str) -> Vec<String> {
    case[key].as_array().into_iter().flatten().filter_map(|v| v.as_str()).map(String::from).collect()
}

fn flag(case: &Value, key: &str) -> bool {
    case[key].as_bool().unwrap_or(false)
}

/// Compares every case before failing, so one run shows all the differences.
fn check(kind: &str, run: impl Fn(&Value) -> Value) {
    let mut wrong = Vec::new();
    for case in cases(kind) {
        let got = run(&case);
        if got != case["expected"] {
            wrong.push(format!("{}\n  expected {}\n  got      {got}", text(&case, "name"), case["expected"]));
        }
    }
    assert!(wrong.is_empty(), "{kind}: {} differ from PySide6\n{}", wrong.len(), wrong.join("\n"));
}

struct Setup {
    _folder: tempfile::TempDir,
    folder: PathBuf,
    store: GlossaryStore,
    settings: CompressionSettings,
}

fn setup(case: &Value) -> Setup {
    let folder = tempfile::tempdir().unwrap();
    let store = GlossaryStore::new(Db::open_in_memory().unwrap());
    if let Some(settings) = case["settings"].as_object() {
        store.settings().patch(settings).unwrap();
    }
    let settings = CompressionSettings::from_config(&store.settings());
    Setup { folder: folder.path().to_path_buf(), _folder: folder, store, settings }
}

/// The piece's glossary path, with its reviewed overrides and gender tracker beside it.
fn files(folder: &Path, piece: &Value) -> PathBuf {
    let path = folder.join(piece["file"].as_str().unwrap_or("glossary.csv"));
    if piece["allowlist"].is_object() {
        std::fs::write(allowlist_path(&path), piece["allowlist"].to_string()).unwrap();
    }
    if piece["tracker"].is_object() {
        let tracker = json!({"version": 2, "entries": piece["tracker"]});
        std::fs::write(tracker_path_for_glossary(&path), tracker.to_string()).unwrap();
    }
    path
}

#[test]
fn entries_match_as_in_pyside6() {
    check("match", |case| {
        let prepared = Prepared::new(text(case, "text"));
        let mut index = NameIndex::default();
        index.add(text(case, "term"));
        for name in strings(case, "names") {
            index.add(&name);
        }
        let matcher = ScopedMatcher {
            prepared: &prepared,
            cfg: MatchConfig { hangul_spaced: !flag(case, "ocr"), ..Default::default() },
            scope: parse_strict_scope(case["scope"].as_str().unwrap_or("all"), &strings(case, "scope_types")),
            index: Some(index),
        };
        let r = matcher.matches(text(case, "term"), flag(case, "is_name"), text(case, "type"), Some(text(case, "translated")));
        json!({"matched": r.matched, "rule": r.rule, "reject_reason": r.reject_reason})
    });
}

#[test]
fn name_parts_are_told_from_words_as_in_pyside6() {
    check("transliteration", |case| {
        let siblings = strings(case, "siblings");
        let siblings: Vec<&str> = siblings.iter().map(String::as_str).collect();
        json!({"verdict": is_transliterated(text(case, "part"), text(case, "translated"), &siblings)})
    });
}

#[test]
fn glossaries_are_compressed_as_in_pyside6() {
    check("compress", |case| {
        let s = setup(case);
        let path = files(&s.folder, case);
        let chapter = &case["chapter"];
        let chapter = RequestChapter {
            num: chapter["chapter_num"].as_f64(),
            file: text(chapter, "chapter_file").into(),
            whole_book: flag(chapter, "use_storage_gender"),
            ..Default::default()
        };
        let genders = GenderContext::for_request(&s.store.settings(), &path, Some(&chapter));
        let exclude: HashSet<String> = strings(case, "exclude").into_iter().collect();
        let translated = case["translated_text"].as_str().map(TranslatedText::new);
        let out = compress(
            text(case, "glossary"),
            text(case, "source"),
            CompressOptions {
                glossary_path: Some(&path),
                exclude_raw_names: Some(&exclude),
                keep_all: flag(case, "keep_all"),
                translated_text: translated.as_ref(),
                genders: genders.as_ref(),
                ocr_source: flag(case, "ocr"),
                ..CompressOptions::new(&s.settings)
            },
        );
        json!({"text": out.text, "excluded_applied": out.excluded_applied})
    });
}

#[test]
fn the_glossaries_of_a_request_become_one_block_as_in_pyside6() {
    check("merge", |case| {
        let s = setup(case);
        let pieces = case["pieces"].as_array().unwrap();
        let paths: Vec<PathBuf> = pieces.iter().map(|p| files(&s.folder, p)).collect();
        let texts = drop_covered_names(
            pieces
                .iter()
                .zip(&paths)
                .map(|(p, path)| Piece { text: text(p, "text").into(), glossary_path: Some(path), aliases: None })
                .collect(),
            &Prepared::new(text(case, "source")),
            &s.settings,
        );
        let extra = strings(case, "extra_columns");
        json!({"text": merge_glossary_texts(&texts, &extra.iter().map(String::as_str).collect::<Vec<_>>())})
    });
}

#[test]
fn every_fixture_kind_is_checked() {
    let all: Map<String, Value> = serde_json::from_str(include_str!("fixtures/glossary_request.json")).unwrap();
    let mut kinds: Vec<&str> = all.keys().map(String::as_str).collect();
    kinds.sort_unstable();
    assert_eq!(kinds, ["compress", "match", "merge", "transliteration"]);
}