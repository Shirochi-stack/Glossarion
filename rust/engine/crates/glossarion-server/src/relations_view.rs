//! The Relations & Gender Tracker window (`src/relations_diagram_dialog.py`) and the gender decisions of
//! the Glossary Editor. What the trackers say and every edit of them come from
//! `glossarion_core::{relations_view, relations_tracking, gender_tracking}`; the desktop UI draws the
//! diagram.

use crate::{err_resp, AppState};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use glossarion_core::gender_tracking as gt;
use glossarion_core::glossary_rules::EntryTypes;
use glossarion_core::glossary::GlossaryTerm;
use glossarion_core::relations_tracking::{self as rt, EditChapter, FileEdit, GlossaryName, Pair, SideEdit, UndoProblem};
use glossarion_core::relations_view::{self as view, GraphRequest};
use glossarion_core::tracker_files::{file_stamp, text, truthy};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// How many edits Undo can take back in one window, and how many windows are remembered.
const UNDO_LIMIT: usize = 30;
const UNDO_WINDOWS: usize = 8;

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/relations/graph", post(graph_route))
        .route("/api/relations/history", post(history_route))
        .route("/api/relations/labels", post(labels_route))
        .route("/api/relations/stamp", post(stamp_route))
        .route("/api/relations/edit", post(edit_route))
        .route("/api/relations/undo", post(undo_route))
        .route("/api/relations/prompts", post(prompts_route))
        .route("/api/relations/gender/statuses", post(gender_statuses_route))
        .route("/api/relations/gender", post(gender_summary_route))
        .route("/api/relations/gender/decision", post(gender_decision_route))
}

/// Runs `work` for the book of the request (`folder`) off the async threads.
async fn answer(
    st: AppState,
    headers: HeaderMap,
    body: Value,
    work: impl FnOnce(&Book, &Value) -> Result<Value, String> + Send + 'static,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let done = tokio::task::spawn_blocking(move || work(&Book::open(&st, &arg(&body, "folder"))?, &body)).await;
    match done {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, format!("The tracker request failed: {e}")),
    }
}

/// The glossary prompts that lack the relations line (`{reset: true}`: first puts the default text in them).
async fn prompts_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let check = match body["reset"] == true {
        true => glossarion_core::relations_settings::reset_prompts(&st.config),
        false => glossarion_core::relations_settings::prompt_check(&st.config),
    };
    match check {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

fn arg(body: &Value, name: &str) -> String {
    body[name].as_str().unwrap_or("").trim().to_string()
}

struct Book {
    st: AppState,
    id: String,
    folder: PathBuf,
    /// The glossary the trackers lie beside.
    glossary: PathBuf,
}

impl Book {
    fn open(st: &AppState, folder: &str) -> Result<Self, String> {
        let book = st.db.get_book(folder).ok().flatten().ok_or("Book not found")?;
        let folder = PathBuf::from(&book.output_folder);
        Ok(Self { st: st.clone(), id: book.id, glossary: tracked_glossary(&folder), folder })
    }

    fn terms(&self) -> Vec<GlossaryTerm> {
        self.st.glossary.list(&self.id).unwrap_or_default()
    }

    /// The glossary's names for the diagram; None for an empty glossary (nothing is unlisted then).
    fn names(&self) -> Option<Vec<GlossaryName>> {
        let name = |t: GlossaryTerm| GlossaryName {
            raw_name: t.source,
            translated_name: t.translation,
            kind: t.category,
            gender: t.gender,
            description: t.note,
        };
        Some(self.terms().into_iter().map(name).collect::<Vec<_>>()).filter(|names| !names.is_empty())
    }

    fn relations_path(&self) -> PathBuf {
        rt::tracker_path_for_glossary(&self.glossary)
    }

    fn gender_path(&self) -> PathBuf {
        gt::tracker_path_for_glossary(&self.glossary)
    }

    fn relations(&self) -> Result<Value, String> {
        rt::read_tracker(&self.relations_path()).ok_or_else(|| "The relations tracker cannot be read now.".to_string())
    }
}

/// The glossary whose trackers a book has: its own `glossary.csv`, or, when that has none, the one of the
/// newest `<name>_relations_tracker.json` in the book's folder or its `Glossary` folder, else the book's own
/// glossary in the shared Glossary folder (PySide6 / Flet keep the trackers there).
fn tracked_glossary(output_folder: &Path) -> PathBuf {
    let own = output_folder.join("glossary.csv");
    if rt::tracker_path_for_glossary(&own).is_file() || gt::tracker_path_for_glossary(&own).is_file() {
        return own;
    }
    let folders = [output_folder.to_path_buf(), output_folder.join("Glossary")];
    let files = folders.iter().filter_map(|dir| std::fs::read_dir(dir).ok()).flatten().flatten();
    let newest = files
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let glossary = match name.to_lowercase().strip_suffix(rt::TRACKER_SUFFIX) {
                Some(stem) => format!("{}_glossary.csv", name.get(..stem.len())?),
                None if name.eq_ignore_ascii_case(rt::TRACKER_BASENAME) => "glossary.csv".to_string(),
                None => return None,
            };
            Some((entry.metadata().ok()?.modified().ok()?, entry.path().with_file_name(glossary)))
        })
        .max_by_key(|(modified, _)| *modified);
    newest.map_or_else(|| rt::tracked_glossary_path(&own), |(_, glossary)| glossary)
}

// ─── The diagram ────────────────────────────────────────────────────────────────────────────────

/// What the window compares once a second to see that a tracker or the glossary changed.
fn stamp(book: &Book) -> String {
    let files = [book.relations_path(), book.gender_path(), book.folder.join("glossary.csv")];
    let parts: Vec<String> = files
        .iter()
        .map(|path| file_stamp(path).map_or(String::new(), |(modified, size)| format!("{modified}-{size}")))
        .collect();
    parts.join("|")
}

/// `{folder, chapter, show_unlisted, show_former, window}`: the graph as drawn, the graph of every
/// chapter the names are laid out by, the names to pick from and the state of the window's controls.
fn diagram(book: &Book, body: &Value) -> Result<Value, String> {
    let stamp = stamp(book);
    let tracker = book.relations()?;
    let genders = gt::read_tracker(&book.gender_path());
    let glossary = book.names();
    let choices = view::view_settings(&tracker);
    let former = body["show_former"] == true;
    let graph = |chapter: Option<f64>, show_unlisted: bool, former: bool| {
        view::build_graph(
            &tracker,
            &GraphRequest {
                glossary: glossary.as_deref(),
                gender_tracker: genders.as_ref(),
                chapter,
                show_unlisted,
                gender_only: genders.is_some(),
                mode: if former { "full" } else { "current" },
            },
        )
    };
    let show_unlisted = body["show_unlisted"] == true;
    let chapter = body["chapter"].as_f64();

    let every_name = graph(None, true, true);
    let label_of: HashMap<String, String> = list(&every_name, "nodes")
        .iter()
        .map(|n| (text(n.get("id")), text(n.get("label"))))
        .collect();
    let name_for = |id: &str| label_of.get(id).cloned().unwrap_or_else(|| id.to_string());
    let mut names: Vec<Value> = list(&every_name, "nodes")
        .iter()
        .map(|n| json!({"id": n["id"], "raw_name": n["raw_name"], "label": n["label"], "listed": n["listed"]}))
        .collect();
    names.sort_by_cached_key(|n| glossarion_core::py_text::casefold(&text(n.get("label"))));

    let whole = graph(None, show_unlisted, true);
    let arrange = json!({
        "nodes": list(&whole, "nodes").iter().map(|n| json!({"id": n["id"], "label": n["label"]})).collect::<Vec<_>>(),
        "edges": list(&whole, "edges")
            .iter()
            .map(|e| json!({"a": e["a"], "b": e["b"], "text": view::edge_label_text(e, true)}))
            .collect::<Vec<_>>(),
    });

    let mut drawn = graph(chapter, show_unlisted, former);
    view::filter_graph(&mut drawn, &choices);
    for node in drawn["nodes"].as_array_mut().into_iter().flatten() {
        let raw = text(node.get("raw_name"));
        let (written, _, _) = view::descriptions_shown(&tracker, &raw, chapter, glossary.as_deref().unwrap_or(&[]));
        node["description"] = written.get("text").cloned().unwrap_or(Value::Null);
    }
    for edge in drawn["edges"].as_array_mut().into_iter().flatten() {
        let mut lines = view::edge_description_lines(edge, name_for);
        if !edge["since"].is_null() {
            lines.push(format!("Since chapter {}", edge["since"]));
        }
        edge["text"] = json!(view::edge_label_text(edge, former));
        edge["lines"] = json!(lines);
        let (a, b) = (text(edge.get("a")), text(edge.get("b")));
        edge["main"] = json!(view::same_character_main(&tracker, &a, &b));
    }

    let has_relations = tracker["entries"].as_object().is_some_and(|e| e.values().any(|v| truthy(v.get("relations"))));
    let has_genders = genders.as_ref().is_some_and(|g| truthy(g.get("entries"))) && !names.is_empty();
    let tracking = book.st.config.get_bool_any(&[rt::CONFIG_ENABLE], false);
    Ok(json!({
        "found": has_relations || has_genders,
        "message": empty_text(&book.glossary, tracking),
        "nodes": drawn["nodes"],
        "edges": drawn["edges"],
        "arrange": arrange,
        "chapters": view::diagram_chapter_bounds(&tracker, genders.as_ref().unwrap_or(&Value::Null)),
        "view": choices.to_value(),
        "names": names,
        "known_names": view::known_names(&tracker, glossary.as_deref().unwrap_or(&[]), genders.as_ref().unwrap_or(&Value::Null)),
        "stamp": stamp,
        "undo": undo_text(&arg(body, "window"), &book.id),
    }))
}

fn list<'a>(v: &'a Value, name: &str) -> &'a [Value] {
    v[name].as_array().map_or(&[], Vec::as_slice)
}

/// The empty window: which glossary, and (with the tracker off) how to turn it on.
fn empty_text(glossary: &Path, tracking: bool) -> String {
    let name = glossary.file_name().unwrap_or_default().to_string_lossy();
    if tracking {
        format!(
            "Nothing is tracked for {name} yet.\n\nBalanced or Full glossary extraction fills it. \
             This window updates by itself."
        )
    } else {
        format!(
            "No relations tracked for {name} yet.\n\nTurn on Enable Relations Tracker in the glossary settings, \
             then run Balanced or Full glossary extraction."
        )
    }
}

async fn graph_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    answer(st, headers, body, diagram).await
}

async fn stamp_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    answer(st, headers, body, |book, _| Ok(json!({"stamp": stamp(book)}))).await
}

/// `{folder, raw_name, chapter}`: the side panel of one name, up to a chapter.
fn character(book: &Book, body: &Value) -> Result<Value, String> {
    let (raw, chapter) = (arg(body, "raw_name"), body["chapter"].as_f64());
    let tracker = book.relations()?;
    let genders = gt::read_tracker(&book.gender_path()).unwrap_or(Value::Null);
    let glossary = book.names().unwrap_or_default();
    let key = gt::tracker_key(&raw);
    let listed = glossary.iter().find(|row| gt::tracker_key(&row.raw_name) == key);
    let gender = view::gender_history(&genders, &raw, chapter, listed.map_or("", |row| &row.gender));
    let (written, earlier, source) = view::descriptions_shown(&tracker, &raw, chapter, &glossary);
    let group = rt::character_groups(&tracker).into_iter().find(|g| g.main == key || g.aliases.contains(&key));
    let same = group.map(|g| {
        let others: Vec<&String> = std::iter::once(&g.main).chain(&g.aliases).filter(|name| **name != key).collect();
        json!({"is_main": g.main == key, "others": others})
    });
    Ok(json!({
        "gender_text": view::gender_history_text(&gender),
        "gender": gender,
        "written": written,
        "earlier": earlier,
        "source": source,
        "descriptions": view::description_history(&tracker, &raw),
        "same_character": same,
        "relations": view::character_history(&tracker, &raw, chapter),
    }))
}

async fn history_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    answer(st, headers, body, character).await
}

/// `{folder, a, b, chapter}`: what b is to a, and what a is to b.
async fn labels_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    answer(st, headers, body, |book, body| {
        let (ab, ba) =
            view::relation_labels(&book.relations()?, &arg(body, "a"), &arg(body, "b"), body["chapter"].as_f64());
        Ok(json!({"ab": ab, "ba": ba}))
    })
    .await
}

// ─── Edits and Undo ─────────────────────────────────────────────────────────────────────────────

struct Undo {
    book: String,
    gender: bool,
    before: Value,
    after: Value,
    what: String,
}

/// The edits of each open window, newest last.
fn undo_lists() -> &'static Mutex<Vec<(String, Vec<Undo>)>> {
    static LISTS: OnceLock<Mutex<Vec<(String, Vec<Undo>)>>> = OnceLock::new();
    LISTS.get_or_init(Default::default)
}

fn undo_text(window: &str, book: &str) -> Option<String> {
    let lists = undo_lists().lock().unwrap_or_else(|e| e.into_inner());
    let edits = &lists.iter().find(|(id, _)| id == window)?.1;
    edits.last().filter(|e| e.book == book).map(|e| e.what.clone())
}

fn remember(window: String, edit: Undo) {
    if window.is_empty() {
        return;
    }
    let mut lists = undo_lists().lock().unwrap_or_else(|e| e.into_inner());
    let mut edits = match lists.iter().position(|(id, _)| *id == window) {
        Some(at) => lists.remove(at).1,
        None => Vec::new(),
    };
    edits.push(edit);
    let extra = edits.len().saturating_sub(UNDO_LIMIT);
    edits.drain(..extra);
    lists.push((window, edits));
    let extra = lists.len().saturating_sub(UNDO_WINDOWS);
    lists.drain(..extra);
}

/// `{folder, window, op, what, ...}`: one edit of the relations tracker or of a gender; `what` names it for Undo.
fn edit(book: &Book, body: &Value) -> Result<Value, String> {
    let (op, name) = (arg(body, "op"), arg(body, "raw_name"));
    let translated = arg(body, "translated");
    let chapter = EditChapter { num: body["chapter"].as_f64(), file: arg(body, "chapter_file") };
    // for two names, `raw_name` is the one the dialog is about
    let pair = Pair {
        a: name.clone(),
        b: arg(body, "other"),
        a_translated: translated.clone(),
        b_translated: arg(body, "other_translated"),
    };
    let relations = |change: &dyn Fn(&mut Value) -> Value| rt::edit_tracker(&book.relations_path(), change);
    let side = |new: &str, old: &str| {
        body[new].as_str().map(|label| SideEdit { label: label.trim().to_string(), old_label: Some(arg(body, old)) })
    };
    let done: FileEdit = match op.as_str() {
        "add_relation" => {
            relations(&|t| rt::add_relation(t, &pair, &arg(body, "label"), &arg(body, "reverse"), &chapter))
        }
        "edit_relation" => {
            let (ab, ba) = (side("label", "old_label"), side("reverse", "old_reverse"));
            relations(&|t| rt::edit_relation(t, &pair, ab.as_ref(), ba.as_ref(), &chapter))
        }
        "delete_relation" => relations(&|t| rt::delete_relation(t, &pair.a, &pair.b)),
        "same_character" => relations(&|t| rt::set_same_character(t, &pair, body["linked"] != false)),
        "rename_label" => relations(&|t| {
            rt::set_relation_label(t, &pair, &arg(body, "label"), Some(&arg(body, "old_label")), &EditChapter::default())
        }),
        "delete_entry" => {
            let span = (body["from_chapter"].as_f64(), body["to_chapter"].as_f64());
            relations(&|t| rt::delete_history_entry(t, &pair.a, &pair.b, &arg(body, "label"), span, &chapter.file))
        }
        "set_description" => {
            relations(&|t| rt::set_description(t, &name, &translated, &arg(body, "text"), &chapter))
        }
        "delete_description" => relations(&|t| rt::delete_description(t, &name, chapter.num, &chapter.file)),
        "remove_character" => relations(&|t| rt::remove_character(t, &name)),
        "set_view" => {
            let hidden: Option<Vec<String>> =
                body["hidden"].as_array().map(|names| names.iter().map(|n| text(Some(n))).collect());
            let (lines, tints) = (body["show_relations"].as_bool(), body["show_gender"].as_bool());
            relations(&|t| view::set_view(t, hidden.as_deref(), lines, tints))
        }
        "set_gender" => {
            let at = chapter.num.is_some().then_some(&chapter);
            view::set_gender(&book.glossary, &name, &translated, &arg(body, "gender"), at)
        }
        _ => return Err(format!("Unknown edit '{op}'")),
    }?;
    if done.changed {
        let (before, after) = (done.before, done.tracker);
        let what = arg(body, "what");
        remember(arg(body, "window"), Undo { book: book.id.clone(), gender: op == "set_gender", before, after, what });
    }
    Ok(json!({"changed": done.changed, "result": done.result}))
}

async fn edit_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    answer(st, headers, body, edit).await
}

/// `{folder, window}`: takes back the window's last edit, unless something else changed the same
/// characters since.
fn undo(book: &Book, body: &Value) -> Result<Value, String> {
    let window = arg(body, "window");
    let edit = {
        let mut lists = undo_lists().lock().unwrap_or_else(|e| e.into_inner());
        let edits = lists.iter_mut().find(|(id, _)| *id == window).map(|(_, edits)| edits);
        edits.filter(|edits| edits.last().is_some_and(|e| e.book == book.id)).and_then(Vec::pop)
    };
    let Some(edit) = edit else { return Ok(json!({"undone": false, "message": ""})) };
    let done = if edit.gender {
        gt::undo_edit(&book.gender_path(), &edit.before, &edit.after)
    } else {
        rt::undo_edit(&book.relations_path(), &edit.before, &edit.after)
    };
    let why = match done {
        Ok(_) => return Ok(json!({"undone": true, "message": format!("Undone: {}", edit.what)})),
        Err(UndoProblem::Changed) => "the tracker was changed since (an extraction?)",
        Err(UndoProblem::Unreadable) => "the tracker file cannot be read",
        Err(UndoProblem::Nothing) => "nothing to take back",
    };
    Ok(json!({"undone": false, "message": format!("Cannot undo “{}”: {why}.", edit.what)}))
}

async fn undo_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    answer(st, headers, body, undo).await
}

// ─── The gender decision editor ─────────────────────────────────────────────────────────────────
// PySide6 "Resolve Tracked Gender": GlossaryManager_GUI + glossary_document.gender_resolution_summary /
// apply_gender_decision

/// `{row id: {label, can_resolve, decision}}` for the rows of tracked names: the glossary views show the
/// label for the gender and "Resolve Gender…" where `can_resolve` is true.
async fn gender_statuses_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    answer(st, headers, body, |book, _| {
        let config = &book.st.config;
        let Some(tracker) = gt::load_for_glossary(config, &book.glossary) else {
            return Ok(json!({"found": false, "statuses": {}}));
        };
        let (threshold, bias) = (gt::noise_threshold(config), gt::tracking_bias(config));
        let types = EntryTypes::from_config(config);
        let mut statuses = Map::new();
        for term in book.terms() {
            if !types.tracks_gender(&term.category) {
                continue;
            }
            let Some(entry) = gt::tracker_entry(&tracker, &term.source) else { continue };
            let status = gt::editor_gender_status(Some(entry), &term.gender, threshold, &bias);
            statuses.insert(
                term.id.to_string(),
                json!({
                    "label": status["label"],
                    "decision": status["decision"],
                    "conflict": status["conflict"],
                    "can_resolve": gt::can_resolve_gender(&status),
                }),
            );
        }
        Ok(json!({"found": true, "statuses": statuses}))
    })
    .await
}

/// The "Resolve Tracked Gender" dialog's content for one raw name.
fn gender_summary(book: &Book, body: &Value) -> Result<Value, String> {
    let raw_name = arg(body, "raw_name");
    let config = &book.st.config;
    let Some(tracker) = gt::load_for_glossary(config, &book.glossary) else {
        return Ok(json!({"found": false, "message": "This book has no gender tracker yet (glossary extraction writes it), or gender tracking is off."}));
    };
    let Some(entry) = gt::tracker_entry(&tracker, &raw_name) else {
        return Ok(json!({"found": false, "message": format!("The gender tracker has no record of {raw_name}.")}));
    };
    let key = gt::tracker_key(&raw_name);
    let term = book.terms().into_iter().find(|t| gt::tracker_key(&t.source) == key);
    let stored = term.as_ref().map(|t| t.gender.clone()).unwrap_or_default();
    let threshold = config.get_f64_any(&["glossary_gender_noise_threshold"], 10.0);
    let mut summary = gt::gender_resolution_summary(Some(entry), &stored, threshold, &gt::tracking_bias(config));
    let translated = term.map(|t| t.translation).filter(|t| !t.trim().is_empty());
    summary["found"] = json!(true);
    summary["raw_name"] = json!(raw_name);
    summary["translated_name"] = json!(translated.unwrap_or_else(|| text(entry.get("translated_name"))));
    summary["note"] = json!("Counts are unique chapter/file tracker observations, not textual mention counts.");
    Ok(summary)
}

async fn gender_summary_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    answer(st, headers, body, gender_summary).await
}

/// Apply a decision (`apply_gender_decision` + the save's `set_gender_tracker_decisions`): the
/// tracker records it, and the book's glossary rows of that raw name take the resolved gender.
fn gender_decision(book: &Book, body: &Value) -> Result<Value, String> {
    let (raw_name, decision) = (arg(body, "raw_name"), arg(body, "decision").to_lowercase());
    let st = &book.st;
    if !gt::DECISION_CHOICES.iter().any(|(v, _)| *v == decision) {
        return Err(format!("Unknown decision '{decision}'"));
    }
    let entry_now = || {
        let tracker = gt::load_for_glossary(&st.config, &book.glossary)?;
        gt::tracker_entry(&tracker, &raw_name).cloned()
    };
    if entry_now().is_none() {
        return Err(format!("The gender tracker has no record of {raw_name}"));
    }
    gt::set_decisions(&st.config, &book.glossary, &[(raw_name.clone(), decision)]).map_err(|e| e.to_string())?;
    let entry = entry_now();
    let types = EntryTypes::from_config(&st.config);
    let key = gt::tracker_key(&raw_name);
    let mut updated = 0;
    for term in book.terms() {
        if gt::tracker_key(&term.source) != key || !types.tracks_gender(&term.category) {
            continue;
        }
        let gender = gt::display_gender(&gt::resolved_storage_gender(entry.as_ref(), &term.gender));
        updated += usize::from(gender != term.gender && set_term_gender(st, term.id, &gender));
    }
    if updated > 0 {
        let _ = st.glossary.save_edited_files(&book.id, &book.folder);
    }
    Ok(json!({"ok": true, "decision": gt::current_gender_decision(entry.as_ref()), "updated_rows": updated}))
}

async fn gender_decision_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    answer(st, headers, body, gender_decision).await
}

fn set_term_gender(st: &AppState, id: i64, gender: &str) -> bool {
    st.glossary.update(id, &Map::from_iter([("gender".to_string(), json!(gender))])).is_ok()
}

/// `apply_gender_edit`: a Male / Female typed for a tracked name is that name's decision, and its other
/// gendered rows take it. An emptied gender is the decision "Exclude Gender Column", or the tracker would
/// show and send its own again. Rows of a type without a gender are not the tracker's. Confirming the
/// gender the tracker already gives leaves it automatic.
/// `before` is the row before the edit. Call it before the glossary is saved.
pub(crate) fn gender_edited(st: &AppState, book_id: &str, output_folder: &Path, before: &GlossaryTerm) {
    let glossary = tracked_glossary(output_folder);
    let rows = st.glossary.list(book_id).unwrap_or_default();
    let Some(row) = rows.iter().find(|t| t.id == before.id) else { return };
    let types = EntryTypes::from_config(&st.config);
    if !types.tracks_gender(&row.category) {
        return;
    }
    let emptied = row.gender.trim().is_empty();
    let wanted = if emptied { gt::EXCLUDE_DECISION.to_string() } else { gt::normalize_gender(&row.gender) };
    let Some(tracker) = gt::load_for_glossary(&st.config, &glossary) else { return };
    let entry = gt::tracker_entry(&tracker, &row.source);
    let binary = |gender: &str| gt::BINARY_GENDERS.contains(&gt::normalize_gender(gender).as_str());
    let as_tracked = gt::current_gender_decision(entry) == "auto"
        && gt::normalize_gender(&before.gender) == wanted
        && gt::resolved_storage_gender(entry, &before.gender) == wanted;
    let settable = if emptied {
        !gt::gender_excluded(entry) && !gt::resolved_storage_gender(entry, "").is_empty()
    } else {
        binary(&wanted)
    };
    if entry.is_none() || !settable || as_tracked {
        return;
    }
    if gt::set_decisions(&st.config, &glossary, &[(row.source.clone(), wanted.clone())]).is_err() {
        return;
    }
    let shown = if emptied { String::new() } else { gt::display_gender(&wanted) };
    let key = gt::tracker_key(&row.source);
    for other in &rows {
        let same = other.id == row.id
            || (gt::tracker_key(&other.source) == key && types.tracks_gender(&other.category) && binary(&other.gender));
        if same && other.gender != shown {
            set_term_gender(st, other.id, &shown);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_books_own_trackers_come_before_older_ones_in_its_folder() {
        let tmp = tempfile::tempdir().unwrap();
        let own = tmp.path().join("glossary.csv");
        assert_eq!(tracked_glossary(tmp.path()), own);
        let folder = tmp.path().join("Glossary");
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(folder.join("Book_relations_tracker.json"), "{}").unwrap();
        assert_eq!(tracked_glossary(tmp.path()), folder.join("Book_glossary.csv"));
        std::fs::write(tmp.path().join("gender_gender_tracker.json"), "{}").unwrap();
        assert_eq!(tracked_glossary(tmp.path()), own);
    }

    #[test]
    fn a_book_without_trackers_uses_its_own_glossarys_in_the_shared_folder() {
        // PySide6 / Flet keep them there; with No glossary the diagram was empty (owner 2026-12-31)
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("[1] Book");
        let shared = tmp.path().join("Glossary").join("[1] Book");
        std::fs::create_dir_all(&out).unwrap();
        std::fs::create_dir_all(&shared).unwrap();
        assert_eq!(tracked_glossary(&out), out.join("glossary.csv"));
        std::fs::write(shared.join("[1] Book_relations_tracker.json"), "{}").unwrap();
        assert_eq!(tracked_glossary(&out), shared.join("[1] Book_glossary.csv"));
        assert_eq!(tracked_glossary(&tmp.path().join("[2] Book")), tmp.path().join("[2] Book").join("glossary.csv"));
    }

    struct App {
        base: String,
        client: reqwest::Client,
    }

    impl App {
        async fn post(&self, route: &str, body: Value) -> Value {
            let sent = self.client.post(format!("{}{route}", self.base)).bearer_auth("tok").json(&body).send();
            sent.await.unwrap().json().await.unwrap()
        }

        /// The gender of every row, by its translated name.
        async fn genders(&self, book: &str) -> Vec<(String, String)> {
            let sent = self.client.get(format!("{}/api/glossary?book={book}", self.base)).bearer_auth("tok").send();
            let glossary: Value = sent.await.unwrap().json().await.unwrap();
            let mut rows: Vec<_> = list(&glossary, "rows")
                .iter()
                .map(|r| (text(r.get("translation")), text(r.get("gender"))))
                .collect();
            rows.sort();
            rows
        }
    }

    #[tokio::test]
    async fn the_window_edits_the_trackers_of_an_imported_glossary() {
        let tmp = tempfile::tempdir().unwrap();
        let addr = "127.0.0.1:0".parse().unwrap();
        let (addr, server) = crate::start_server(&tmp.path().join("data"), addr, "tok".into()).await.expect("start_server");
        let app = App { base: format!("http://{addr}"), client: reqwest::Client::new() };
        let book = tmp.path().join("story.txt");
        std::fs::write(&book, "Chapter 1\n\n하린 met 도윤.\n").unwrap();
        let done = app.post("/api/library/import", json!({"paths": [book]})).await;
        let id = text(done.get("selected_path"));

        // the trackers of a glossary come along when it is imported
        let row = |name: &str, en: &str, rels: Value| json!({"raw_name": name, "translated_name": en, "relations": rels});
        let friend = json!({"도윤": {"target_raw": "도윤", "target_translated": "Doyun", "occurrences": [
            {"label": "Friend", "chapter_index": 0, "chapter_num": 1, "chapter_file": "c1.html"}]}});
        let relations = json!({"version": 1, "entries": {"하린": row("하린", "Harin", friend), "도윤": row("도윤", "Doyun", json!({}))}});
        let seen = |gender: &str, n: i64| json!({"gender": gender, "chapter_index": n, "chapter_num": n, "chapter_file": format!("c{n}.html")});
        let genders = json!({"version": 2, "entries": {"하린": {"raw_name": "하린", "translated_name": "Harin", "decision": "auto",
            "occurrences": [seen("female", 1), seen("male", 2), seen("male", 3)]}}});
        std::fs::write(tmp.path().join("story_relations_tracker.json"), relations.to_string()).unwrap();
        std::fs::write(tmp.path().join("story_gender_tracker.json"), genders.to_string()).unwrap();
        let csv = tmp.path().join("story_glossary.csv");
        std::fs::write(&csv, "type,raw_name,translated_name,gender\ncharacter,하린,Harin,Male\ncharacter,도윤,Doyun,Male\n").unwrap();
        app.post("/api/library/import", json!({"paths": [csv], "book_id": id})).await;

        let ask = json!({"folder": id, "window": "w1"});
        let graph = app.post("/api/relations/graph", ask.clone()).await;
        assert_eq!(graph["found"], true, "{graph}");
        assert_eq!(graph["chapters"], json!([1, 3]));
        assert_eq!(graph["edges"][0]["text"], "Friend");
        assert_eq!(graph["edges"][0]["lines"], json!(["Doyun is Friend to Harin", "Since chapter 1"]));
        assert_eq!(graph["undo"], Value::Null);

        // an edit, seen by the once-a-second check, and its Undo
        let mut edit = json!({"folder": id, "window": "w1", "op": "edit_relation", "what": "edit relation Harin – Doyun",
            "raw_name": "하린", "other": "도윤", "label": "Older Brother", "old_label": "Friend", "chapter": 1});
        assert_eq!(app.post("/api/relations/edit", edit.clone()).await["changed"], true);
        let edited = app.post("/api/relations/graph", ask.clone()).await;
        assert_eq!(edited["edges"][0]["text"], "Older Brother");
        assert_eq!(edited["undo"], "edit relation Harin – Doyun");
        assert_ne!(app.post("/api/relations/stamp", ask.clone()).await["stamp"], graph["stamp"]);
        let undone = app.post("/api/relations/undo", ask.clone()).await;
        assert_eq!(undone, json!({"undone": true, "message": "Undone: edit relation Harin – Doyun"}));
        assert_eq!(app.post("/api/relations/undo", ask.clone()).await["undone"], false);
        assert_eq!(app.post("/api/relations/graph", ask.clone()).await["edges"][0]["text"], "Friend");
        edit["op"] = json!("nonsense");
        assert!(app.post("/api/relations/edit", edit).await["changed"].is_null());

        // the side panel at a chapter
        let panel = app.post("/api/relations/history", json!({"folder": id, "raw_name": "하린", "chapter": 1})).await;
        assert_eq!(panel["gender_text"], "Female (Ch. 1)");
        assert_eq!(panel["relations"][0]["current"], "Friend");

        // a gender typed into the glossary is that name's decision: a save does not take it back
        let sent = app.client.get(format!("{}/api/glossary?book={id}", app.base)).bearer_auth("tok").send();
        let glossary: Value = sent.await.unwrap().json().await.unwrap();
        let harin = list(&glossary, "rows").iter().find(|r| r["translation"] == "Harin").unwrap()["id"].clone();
        let statuses = app.post("/api/relations/gender/statuses", ask.clone()).await;
        assert_eq!(statuses["statuses"][harin.to_string()]["label"], "Male / Female", "{statuses}");
        let patch = json!({"book_id": id, "id": harin, "fields": {"gender": "Female"}});
        app.client.patch(format!("{}/api/glossary/entry", app.base)).bearer_auth("tok").json(&patch).send().await.unwrap();
        let rows = [("Doyun".to_string(), "Male".to_string()), ("Harin".to_string(), "Female".to_string())];
        assert_eq!(app.genders(&id).await, rows);
        let panel = app.post("/api/relations/history", json!({"folder": id, "raw_name": "하린"})).await;
        assert_eq!(panel["gender_text"], "Female (all chapters)");

        // emptying a gender stays, for every row that has a gender; the decision can be changed back
        let empty = json!({"book_id": id, "id": harin, "fields": {"gender": ""}});
        app.client.patch(format!("{}/api/glossary/entry", app.base)).bearer_auth("tok").json(&empty).send().await.unwrap();
        assert_eq!(app.genders(&id).await[1], ("Harin".to_string(), String::new()));
        let statuses = app.post("/api/relations/gender/statuses", ask.clone()).await;
        assert_eq!(statuses["statuses"][harin.to_string()]["label"], "", "{statuses}");
        assert_eq!(statuses["statuses"][harin.to_string()]["can_resolve"], true, "{statuses}");
        app.post("/api/relations/gender/decision", json!({"folder": id, "raw_name": "하린", "decision": "auto"})).await;
        let statuses = app.post("/api/relations/gender/statuses", ask.clone()).await;
        assert_eq!(statuses["statuses"][harin.to_string()]["label"], "Male / Female", "{statuses}");

        // a name moved to a category without a gender is no longer the tracker's
        let moved = json!({"book_id": id, "id": harin, "fields": {"category": "ability", "gender": ""}});
        app.client.patch(format!("{}/api/glossary/entry", app.base)).bearer_auth("tok").json(&moved).send().await.unwrap();
        let statuses = app.post("/api/relations/gender/statuses", ask.clone()).await;
        assert_eq!(statuses["statuses"], json!({}), "{statuses}");
        let summary = app.post("/api/relations/gender", json!({"folder": id, "raw_name": "하린"})).await;
        assert_eq!(summary["current_decision"], "auto", "{summary}");

        // Reset of the glossary takes the trackers with it
        app.post("/api/glossary/reset", json!({"book_id": id})).await;
        assert_eq!(app.post("/api/relations/graph", ask).await["found"], false);
        server.abort();
    }
}
