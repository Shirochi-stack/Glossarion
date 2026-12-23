//! The Relations & Gender Tracker, for both apps: `fixtures/trackers.json` holds invented trackers, the
//! steps done to them and what PySide6 gives (`tests/test_tracker_parity.py` writes and checks them).

use glossarion_core::config::ConfigStore;
use glossarion_core::db::Db;
use glossarion_core::gender_tracking as gender;
use glossarion_core::glossary_dedup::{collapse_gender_variants, DedupSettings, Row};
use glossarion_core::relations_settings as settings;
use glossarion_core::relations_tracking::{self as relations, EditChapter, GlossaryName, Pair, RelationRow, SideEdit};
use glossarion_core::relations_view::{self as view, GraphRequest, RequestChapter};
use glossarion_core::tracker_files::{ordered, to_text};
use serde_json::{json, Map, Value};
use std::path::PathBuf;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/trackers.json")).unwrap()
}

fn cases(kind: &str) -> Vec<Value> {
    fixture()[kind].as_array().unwrap().clone()
}

fn text(args: &Value, key: &str) -> String {
    args[key].as_str().unwrap_or("").to_string()
}

fn number(args: &Value, key: &str) -> Option<f64> {
    args[key].as_f64()
}

fn list(args: &Value, key: &str) -> Vec<Value> {
    args[key].as_array().cloned().unwrap_or_default()
}

fn strings(args: &Value, key: &str) -> Option<Vec<String>> {
    args[key].as_array().map(|v| v.iter().map(|s| s.as_str().unwrap_or("").to_string()).collect())
}

fn rows(args: &Value) -> Vec<RelationRow> {
    list(args, "rows")
        .iter()
        .map(|r| RelationRow {
            raw_name: text(r, "raw_name"),
            translated_name: text(r, "translated_name"),
            kind: text(r, "type"),
            relations: text(r, "relations"),
            description: text(r, "description"),
        })
        .collect()
}

fn glossary(args: &Value) -> Vec<GlossaryName> {
    list(args, "glossary")
        .iter()
        .map(|r| GlossaryName {
            raw_name: text(r, "raw_name"),
            translated_name: text(r, "translated_name"),
            kind: text(r, "type"),
            gender: text(r, "gender"),
            description: text(r, "description"),
        })
        .collect()
}

/// The chapter of a hand edit.
fn chapter(args: &Value) -> EditChapter {
    EditChapter { num: number(args, "chapter"), file: text(args, "chapter_file") }
}

/// The two names of a hand edit, under the names the Python function gives them.
fn pair(args: &Value, [a, b, a_translated, b_translated]: [&str; 4]) -> Pair {
    Pair { a: text(args, a), b: text(args, b), a_translated: text(args, a_translated), b_translated: text(args, b_translated) }
}

fn record_stats(s: relations::RecordStats) -> Value {
    json!({"new": s.new, "changed": s.changes.len(), "changes": s.changes, "pairs": s.pairs, "descriptions": s.descriptions,
           "same_character": s.same_character})
}

struct Book {
    _folder: tempfile::TempDir,
    config: ConfigStore,
    glossary: PathBuf,
    relations_edit: Option<relations::FileEdit>,
    gender_edit: Option<gender::FileEdit>,
}

impl Book {
    fn new(case: &Value) -> Self {
        let folder = tempfile::tempdir().unwrap();
        let glossary = folder.path().join(case["file"].as_str().unwrap_or("glossary.csv"));
        let book = Self {
            _folder: folder,
            config: ConfigStore::new(Db::open_in_memory().unwrap()),
            glossary,
            relations_edit: None,
            gender_edit: None,
        };
        for kind in ["relations", "gender"] {
            if case[kind].is_object() {
                std::fs::write(book.path(kind), case[kind].to_string()).unwrap();
            }
        }
        book
    }

    fn path(&self, kind: &str) -> PathBuf {
        match kind {
            "relations" => relations::tracker_path_for_glossary(&self.glossary),
            _ => gender::tracker_path_for_glossary(&self.glossary),
        }
    }

    fn relations(&self) -> Value {
        relations::load_tracker(&self.path("relations"))
    }

    fn gender(&self) -> Value {
        gender::load_tracker(&self.path("gender"))
    }

    fn edit(&mut self, change: impl FnOnce(&mut Value) -> Value) -> Value {
        let edit = relations::edit_tracker(&self.path("relations"), change).unwrap();
        let answer = json!({"written": edit.changed, "result": edit.result});
        self.relations_edit = Some(edit);
        answer
    }

    fn record(&self, batches: &[relations::RecordBatch], args: &Value) -> Value {
        json!(relations::record_batches(&self.glossary, &text(args, "source_path"), batches).unwrap())
    }

    fn step(&mut self, op: &str, args: &Value) -> Value {
        const NAMES: [&str; 4] = ["raw_name", "target", "translated_name", "target_translated"];
        const AB: [&str; 4] = ["a", "b", "translated_a", "translated_b"];
        let old = |key: &str| args[key].as_str().map(String::from);
        match op {
            "record_chapter" => {
                let rows = rows(args);
                let at = relations::RecordChapter {
                    index: args["index"].clone(),
                    num: args["num"].clone(),
                    file: text(args, "file"),
                };
                if args["gender"] == true {
                    let genders: Vec<String> = list(args, "rows").iter().map(|r| text(r, "gender")).collect();
                    let seen: Vec<gender::Observed> = rows
                        .iter()
                        .zip(&genders)
                        .map(|(r, g)| gender::Observed {
                            raw_name: &r.raw_name,
                            translated_name: &r.translated_name,
                            gender: g,
                            entry_type: &r.kind,
                        })
                        .collect();
                    let at = gender::ChapterRef { index: args["index"].as_i64(), num: args["num"].as_i64(), file: text(args, "file") };
                    gender::update_tracker_file(&self.config, &self.glossary, &text(args, "source_path"), &seen, &at).unwrap();
                }
                self.record(&[relations::RecordBatch { chapter: at, rows }], args)
            }
            "record_chapters" => {
                let units = list(args, "units");
                let units: Vec<relations::ChapterUnit> = units
                    .iter()
                    .map(|u| relations::ChapterUnit {
                        chapter: relations::RecordChapter {
                            index: u["index"].clone(),
                            num: u["num"].clone(),
                            file: text(u, "file"),
                        },
                        text: u["text"].as_str().unwrap(),
                    })
                    .collect();
                let fallback = units.iter().position(|u| u.chapter.index == args["fallback"]).unwrap();
                self.record(&relations::bucket_by_chapter(&rows(args), &units, fallback), args)
            }
            "record_refinement_links" => {
                record_stats(relations::record_refinement_links_for_glossary(&self.glossary, &rows(args)).unwrap())
            }
            "sync" => {
                let names = glossary(args);
                let genders: Vec<(String, String, String)> =
                    names.iter().map(|n| (n.kind.clone(), n.raw_name.clone(), n.translated_name.clone())).collect();
                gender::sync_tracker_file(&self.config, &self.glossary, &genders).unwrap();
                let mut tracker = self.relations();
                let stats = relations::sync_with_glossary(&mut tracker, &names);
                relations::sync_file(&self.glossary, &names).unwrap();
                if names.is_empty() { Value::Null } else { stats }
            }
            "add_relation" => self.edit(|t| {
                relations::add_relation(t, &pair(args, NAMES), &text(args, "label"), &text(args, "reverse_label"), &chapter(args))
            }),
            "set_relation_label" => self.edit(|t| {
                let old = old("old_label");
                relations::set_relation_label(t, &pair(args, NAMES), &text(args, "label"), old.as_deref(), &chapter(args))
            }),
            "edit_relation" => self.edit(|t| {
                let side = |label: &str, before: &str| {
                    old(label).map(|label| SideEdit { label, old_label: old(before) })
                };
                let (ab, ba) = (side("label_ab", "old_ab"), side("label_ba", "old_ba"));
                relations::edit_relation(t, &pair(args, AB), ab.as_ref(), ba.as_ref(), &chapter(args))
            }),
            "delete_relation" => self.edit(|t| relations::delete_relation(t, &text(args, "a"), &text(args, "b"))),
            "delete_history_entry" => self.edit(|t| {
                relations::delete_history_entry(
                    t,
                    &text(args, "raw_name"),
                    &text(args, "target"),
                    &text(args, "label"),
                    (number(args, "from_chapter"), number(args, "to_chapter")),
                    &text(args, "chapter_file"),
                )
            }),
            "remove_character" => self.edit(|t| relations::remove_character(t, &text(args, "raw_name"))),
            "set_description" => self.edit(|t| {
                let (name, translated) = (text(args, "raw_name"), text(args, "translated_name"));
                relations::set_description(t, &name, &translated, &text(args, "text"), &chapter(args))
            }),
            "delete_description" => self.edit(|t| {
                relations::delete_description(t, &text(args, "raw_name"), number(args, "chapter"), &text(args, "chapter_file"))
            }),
            "set_same_character" => self.edit(|t| {
                let pair = pair(args, ["main", "alias", "main_translated", "alias_translated"]);
                relations::set_same_character(t, &pair, args["on"] != false)
            }),
            "hide_names" => self.edit(|t| view::hide_names(t, &strings(args, "names").unwrap(), args["hide"] != false)),
            "set_view" => self.edit(|t| {
                let (relations, gender) = (args["show_relations"].as_bool(), args["show_gender"].as_bool());
                view::set_view(t, strings(args, "hidden").as_deref(), relations, gender)
            }),
            "set_gender" => {
                let at = args["chapter"].is_number().then(|| chapter(args));
                let (name, translated) = (text(args, "raw_name"), text(args, "translated_name"));
                let edit = view::set_gender(&self.glossary, &name, &translated, &text(args, "gender"), at.as_ref()).unwrap();
                let answer = json!({"written": edit.changed, "result": edit.result});
                self.gender_edit = Some(edit);
                answer
            }
            "undo_relations" | "undo_gender" => {
                let done = if op == "undo_gender" {
                    let edit = self.gender_edit.as_ref().unwrap();
                    gender::undo_edit(&self.path("gender"), &edit.before, &edit.tracker)
                } else {
                    let edit = self.relations_edit.as_ref().unwrap();
                    relations::undo_edit(&self.path("relations"), &edit.before, &edit.tracker)
                };
                let reason = match &done {
                    Ok(_) => "",
                    Err(relations::UndoProblem::Changed) => "changed",
                    Err(relations::UndoProblem::Unreadable) => "unreadable",
                    Err(relations::UndoProblem::Nothing) => "nothing",
                };
                json!({"undone": done.is_ok(), "reason": reason})
            }
            "decisions" => {
                let decisions: Vec<(String, String)> =
                    args.as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_str().unwrap().into())).collect();
                json!(gender::set_decisions(&self.config, &self.glossary, &decisions).unwrap())
            }
            "collapse" => self.collapse(args),
            "inject" => {
                let at = &args["chapter"];
                let at = RequestChapter {
                    num: number(at, "chapter_num"),
                    num_end: number(at, "chapter_num_end"),
                    file: text(at, "chapter_file"),
                    whole_book: at["use_storage_gender"] == true,
                };
                let (field, mode) = (args["field"].as_str().unwrap_or("relations"), args["mode"].as_str().unwrap_or(""));
                let own = text(args, "glossary");
                match view::inject_relations_column(&own, &self.relations(), &at, field, view::history_mode(mode)) {
                    Some((text, stats)) => json!({"text": text, "log": stats.log_line()}),
                    None => json!({"text": own, "log": null}),
                }
            }
            "graph" => {
                let (names, genders) = (glossary(args), self.gender());
                let request = GraphRequest {
                    glossary: args["glossary"].is_array().then_some(&names),
                    gender_tracker: (args["gender"] == true).then_some(&genders),
                    chapter: number(args, "chapter"),
                    show_unlisted: args["show_unlisted"] == true,
                    gender_only: args["gender_only"] == true,
                    mode: args["mode"].as_str().unwrap_or("previous"),
                };
                let mut graph = view::build_graph(&self.relations(), &request);
                let choices = view::view_settings(&json!({"view": args["view"]}));
                view::filter_graph(&mut graph, &choices);
                let texts: Vec<Value> = list(&graph, "edges")
                    .iter()
                    .map(|e| {
                        let lines = view::edge_description_lines(e, |id| id.to_uppercase());
                        json!([view::edge_label_text(e, false), view::edge_label_text(e, true), lines])
                    })
                    .collect();
                graph["texts"] = json!(texts);
                graph
            }
            "character" => {
                let (tracker, name, at) = (self.relations(), text(args, "raw_name"), number(args, "chapter"));
                let gender = view::gender_history(&self.gender(), &name, at, &text(args, "glossary_gender"));
                json!({
                    "history": view::character_history(&tracker, &name, at),
                    "descriptions": view::descriptions_shown(&tracker, &name, at, &glossary(args)),
                    "gender_text": view::gender_history_text(&gender),
                    "gender": gender,
                })
            }
            "refinement_cells" => json!(relations::refinement_cells(&self.relations())),
            "groups" => Value::Object(
                relations::character_groups(&self.relations()).into_iter().map(|g| (g.main, json!(g.aliases))).collect(),
            ),
            "labels" => {
                json!(view::relation_labels(&self.relations(), &text(args, "a"), &text(args, "b"), number(args, "up_to_chapter")))
            }
            "bounds" => match view::diagram_chapter_bounds(&self.relations(), &self.gender()) {
                Some(bounds) => json!(bounds),
                None => json!([null, null]),
            },
            "known_names" => json!(view::known_names(&self.relations(), &glossary(args), &self.gender())),
            other => panic!("no such step: {other}"),
        }
    }

    fn collapse(&self, args: &Value) -> Value {
        const COLUMNS: [&str; 5] = ["type", "raw_name", "translated_name", "gender", "description"];
        let given = list(args, "glossary");
        let rows: Vec<Row> = given
            .iter()
            .enumerate()
            .map(|(origin, r)| Row {
                origin,
                raw: text(r, "raw_name"),
                translated: text(r, "translated_name"),
                kind: text(r, "type"),
                gender: text(r, "gender"),
                note: text(r, "description"),
                extra: r
                    .as_object()
                    .unwrap()
                    .iter()
                    .filter(|(k, _)| !COLUMNS.contains(&k.as_str()))
                    .map(|(k, v)| (k.clone(), v.as_str().unwrap().into()))
                    .collect(),
                ..Default::default()
            })
            .collect();
        let tracker = gender::load_for_glossary(&self.config, &self.glossary);
        let kept = match tracker {
            Some(tracker) => collapse_gender_variants(&DedupSettings::from_config(&self.config), rows, &tracker),
            None => rows,
        };
        let merged = given.len() - kept.len();
        let kept: Vec<Value> = kept
            .into_iter()
            .map(|r| {
                let mut out = Map::new();
                for (name, value) in COLUMNS.iter().zip([r.kind, r.raw, r.translated, r.gender, r.note]) {
                    out.insert(name.to_string(), json!(value));
                }
                out.extend(r.extra.into_iter().map(|(k, v)| (k, json!(v))));
                Value::Object(out)
            })
            .collect();
        json!({"rows": kept, "merged": merged})
    }

    /// The trackers left, without the time of the write and the folder's paths.
    fn left(&self) -> Value {
        let mut left = Map::new();
        for kind in ["relations", "gender"] {
            let Ok(written) = std::fs::read_to_string(self.path(kind)) else { continue };
            let mut tracker: Value = serde_json::from_str(&written).unwrap();
            let keys = |v: &Value| ordered(Some(v)).into_iter().map(|(k, v)| (k.clone(), v.clone())).collect::<Vec<_>>();
            let entries = keys(&tracker["entries"]);
            let order = match kind {
                "gender" => json!(entries.iter().map(|(k, _)| k).collect::<Vec<_>>()),
                _ => entries
                    .iter()
                    .map(|(k, v)| json!([k, keys(&v["relations"]).into_iter().map(|(k, _)| k).collect::<Vec<_>>()]))
                    .collect(),
            };
            let map = tracker.as_object_mut().unwrap();
            map.remove("updated_at");
            map.remove("glossary_path");
            if let Some(ignored) = map.get_mut("edits").and_then(|e| e.get_mut("ignored")).and_then(Value::as_array_mut) {
                for record in ignored.iter_mut() {
                    record["label"] = json!(text(record, "label").to_lowercase());
                }
                ignored.sort_by_key(|r| {
                    (text(r, "entry"), text(r, "target"), text(r, "label"), r.get("chapter_num").map(|n| n.to_string()))
                });
            }
            left.insert(kind.into(), tracker);
            left.insert(format!("{kind}_order"), order);
        }
        Value::Object(left)
    }
}

/// A row without an empty value: Python leaves out what a row does not have.
fn filled(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            Value::Object(map.iter().filter(|(_, v)| **v != json!("")).map(|(k, v)| (k.clone(), filled(v))).collect())
        }
        Value::Array(items) => items.iter().map(filled).collect(),
        other => other.clone(),
    }
}

/// Where two values differ.
fn differences(at: &str, wanted: &Value, got: &Value, out: &mut Vec<String>) {
    match (wanted, got) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for k in keys {
                let missing = json!("(missing)");
                differences(&format!("{at}/{k}"), a.get(k).unwrap_or(&missing), b.get(k).unwrap_or(&missing), out);
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (n, (a, b)) in a.iter().zip(b).enumerate() {
                differences(&format!("{at}/{n}"), a, b, out);
            }
        }
        _ if wanted != got => out.push(format!("  {at}\n    PySide6 {wanted}\n    got     {got}")),
        _ => {}
    }
}

#[test]
fn trackers_are_as_pyside6_leaves_them() {
    let story = cases("story");
    let mut wrong = Vec::new();
    for case in cases("trackers") {
        let mut book = Book::new(&case);
        if case["story"] == true {
            for step in &story {
                book.step(step["op"].as_str().unwrap(), &step["args"]);
            }
        }
        let expected = &case["expected"];
        let mut found = Vec::new();
        for (n, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let op = step["op"].as_str().unwrap();
            let got = book.step(op, &step["args"]);
            let wanted = &expected["results"][n];
            match op {
                "collapse" => differences(&format!("step {n} {op}"), &filled(wanted), &filled(&got), &mut found),
                "record_refinement_links" => {
                    let mut wanted = wanted.clone();
                    wanted.as_object_mut().unwrap().entry("same_character").or_insert(json!(0));
                    differences(&format!("step {n} {op}"), &wanted, &got, &mut found);
                }
                _ => differences(&format!("step {n} {op} {}", step["args"]), wanted, &got, &mut found),
            }
        }
        if expected["left"].is_object() {
            differences("left", &expected["left"], &book.left(), &mut found);
        }
        if !found.is_empty() {
            wrong.push(format!("{}\n{}", case["name"], found.join("\n")));
        }
    }
    assert!(wrong.is_empty(), "{} differ from PySide6\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn relations_cells_are_read_alike() {
    for case in cases("cells") {
        let got = json!(relations::parse_relations_cell(case["text"].as_str().unwrap()));
        assert_eq!(got, case["expected"], "{}", case["text"]);
    }
}

#[test]
fn labels_are_compared_alike() {
    for case in cases("labels") {
        let got = relations::labels_equivalent(case["a"].as_str().unwrap(), case["b"].as_str().unwrap());
        assert_eq!(json!(got), case["expected"], "{case}");
    }
}

#[test]
fn a_minimal_answers_relations_are_taken_off_alike() {
    for case in cases("answers") {
        let lines = strings(&case, "lines").unwrap();
        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        let known = strings(&case, "known").unwrap_or_default().into_iter().map(|name| relations::tracker_key(&name));
        let sep = text(&case, "sep").chars().next().unwrap();
        let (left, rows) =
            relations::detach_relations_cells(&lines, sep, &strings(&case, "columns").unwrap(), &text(&case, "field"), known);
        let cells: Vec<[String; 3]> = rows.into_iter().map(|r| [r.raw_name, r.translated_name, r.relations]).collect();
        assert_eq!(json!({"lines": left, "cells": cells}), case["expected"], "{}", case["name"]);
    }
}

#[test]
fn the_settings_change_each_other_alike() {
    for case in cases("fields") {
        let fields = strings(&case, "fields").unwrap();
        let column = settings::enable_field_name(&fields, case["name"].as_str().unwrap_or("relations"));
        let on = settings::apply_relations_field(&fields, true, &column, None);
        let rename = case["rename"].as_str().unwrap_or("ties");
        let got = json!({
            "on": on,
            "off": settings::apply_relations_field(&on, false, &column, None),
            "renamed": settings::apply_relations_field(&on, true, rename, Some(&column)),
            "problem": settings::field_name_problem(rename, &fields),
        });
        assert_eq!(got, case["expected"], "{fields:?}");
    }
    for case in cases("questions") {
        let names = strings(&case, "names").unwrap();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        assert_eq!(json!(settings::reset_question(&names)), case["expected"]);
    }
    for case in cases("fresh") {
        let mut config = case["config"].as_object().unwrap().clone();
        settings::apply_fresh_defaults(&mut config);
        assert_eq!(json!(config), case["expected"], "{}", case["config"]);
    }
}

/// The tracker file itself: the keys and names in PySide6's order.
#[test]
fn a_tracker_is_written_as_pyside6_writes_it() {
    let written = include_str!("fixtures/relations_tracker.json").replace("\r\n", "\n");
    let mut tracker: Value = serde_json::from_str(&written).unwrap();
    let stamp = tracker["updated_at"].clone();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("relations_tracker.json");
    relations::write_tracker(&path, &mut tracker).unwrap();
    tracker["updated_at"] = stamp;
    assert_eq!(to_text(&tracker), written.trim_end());
}