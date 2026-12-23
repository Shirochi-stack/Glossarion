//! What the glossary deduplication keeps, for both apps: `fixtures/glossary_dedup.json` holds invented
//! glossaries with the results PySide6 gives (`tests/test_glossary_dedup_parity.py` writes and checks
//! them).

use glossarion_core::config::ConfigStore;
use glossarion_core::db::Db;
use glossarion_core::gender_tracking::tracker_path_for_glossary;
use glossarion_core::glossary::{GlossaryStore, GlossaryTerm, NewGlossaryTerm};
use glossarion_core::glossary_dedup::{deduplicate, DedupSettings, Row};
use glossarion_core::glossary_merge::{MergeOptions, RowOrder};
use glossarion_core::unified_glossary;
use serde_json::{json, Value};

fn cases(kind: &str) -> Vec<Value> {
    let all: Value = serde_json::from_str(include_str!("fixtures/glossary_dedup.json")).unwrap();
    all[kind].as_array().unwrap().clone()
}

/// `[type, raw name, translated name, gender, description, {other columns}]`.
fn term(row: &Value) -> NewGlossaryTerm {
    let cell = |i: usize| row[i].as_str().unwrap_or("").to_string();
    NewGlossaryTerm {
        category: cell(0),
        source: cell(1),
        translation: cell(2),
        gender: cell(3),
        note: cell(4),
        aliases: vec![],
        auto_inject: true,
        extra: row[5]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string()))
            .collect(),
    }
}

fn terms(rows: &Value) -> Vec<NewGlossaryTerm> {
    rows.as_array().into_iter().flatten().map(term).collect()
}

fn stored(rows: &Value) -> Vec<GlossaryTerm> {
    let store = GlossaryStore::new(Db::open_in_memory().unwrap());
    let items: Vec<_> = terms(rows).into_iter().map(|t| (t, String::new())).collect();
    store.append_terms("b", &items).unwrap();
    store.list("b").unwrap()
}

fn cells(row: &Row) -> Value {
    let mut out = vec![json!(row.kind), json!(row.raw), json!(row.translated), json!(row.gender), json!(row.note)];
    let extra: serde_json::Map<String, Value> =
        row.extra.iter().filter(|(_, v)| !v.is_empty()).map(|(k, v)| (k.clone(), json!(v))).collect();
    if !extra.is_empty() {
        out.push(Value::Object(extra));
    }
    Value::Array(out)
}

fn chapters(case: &Value) -> Vec<Value> {
    case["chapters"].as_array().cloned().unwrap_or_else(|| vec![case["entries"].clone()])
}

fn config(case: &Value) -> ConfigStore {
    let config = ConfigStore::new(Db::open_in_memory().unwrap());
    if let Some(settings) = case["settings"].as_object() {
        config.patch(settings).unwrap();
    }
    config
}

/// Compares every case before failing, so one run shows all the differences.
fn check(kind: &str, run: impl Fn(&Value) -> Vec<Value>) {
    let mut wrong = Vec::new();
    for case in cases(kind) {
        let got = json!(run(&case));
        if got != case["expected"] {
            wrong.push(format!("{}\n  expected {}\n  got      {got}", case["name"], case["expected"]));
        }
    }
    assert!(wrong.is_empty(), "{kind}: {} differ from PySide6\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn rows_are_deduplicated_as_in_pyside6() {
    check("deduplicate", |case| {
        let settings = DedupSettings::from_config(&config(case));
        let tracker = case["tracker"].is_object().then(|| json!({"version": 2, "entries": case["tracker"]}));
        let mut rows: Vec<Row> = Vec::new();
        for chapter in chapters(case) {
            rows.extend(terms(&chapter).iter().map(Row::from));
            rows = deduplicate(&settings, rows, tracker.as_ref()).rows;
        }
        rows.iter().map(cells).collect()
    });
}

/// The way an extraction goes: the entries are stored, then the book's glossary is deduplicated.
#[test]
fn a_stored_glossary_gives_the_same_rows() {
    check("deduplicate", |case| {
        let folder = tempfile::tempdir().unwrap();
        let glossary_csv = folder.path().join("glossary.csv");
        if case["tracker"].is_object() {
            let tracker = json!({"version": 2, "entries": case["tracker"]});
            std::fs::write(tracker_path_for_glossary(&glossary_csv), tracker.to_string()).unwrap();
        }
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        store.settings().patch(&config(case).get_all().unwrap()).unwrap();
        let options = MergeOptions {
            order: RowOrder::Run,
            new_since: Some(0),
            glossary_csv: Some(glossary_csv),
            ..Default::default()
        };
        for chapter in chapters(case) {
            let items: Vec<_> = terms(&chapter).into_iter().map(|t| (t, String::new())).collect();
            store.append_terms("b", &items).unwrap();
            store.merge_terms("b", &[], &options).unwrap();
        }
        store.list("b").unwrap().iter().map(|t| cells(&Row::from(t))).collect()
    });
}

#[test]
fn a_book_joins_the_unified_glossary_as_in_pyside6() {
    check("unified", |case| {
        let merged = unified_glossary::incremental_merge(&config(case), stored(&case["book"]), stored(&case["existing"]));
        merged.iter().map(|t| cells(&Row::from(t))).collect()
    });
}
