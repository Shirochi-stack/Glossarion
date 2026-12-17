//! Relations & Gender Tracker diagram data (the read side of `src/relations_diagram_dialog.py` and
//! `src/relations_tracking.py`: `build_graph`, `character_history`, `gender_history`).
//!
//! The trackers are the `*_relations_tracker.json` / `*_gender_tracker.json` files next to a book's
//! glossary (the Python extractor writes them; the diagram only reads them). The graph is drawn by the
//! desktop UI; this module answers "who is what to whom, up to chapter N".

use crate::{err_resp, AppState};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use glossarion_core::relations_links as links;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

const TRACKER_SUFFIX: &str = "_relations_tracker.json";
const TRACKER_BASENAME: &str = "relations_tracker.json";
const BIG: f64 = 1e18;

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/relations/graph", post(graph_route))
        .route("/api/relations/history", post(history_route))
        .route("/api/relations/same-character", post(same_character_route))
        .route("/api/relations/gender/statuses", post(gender_statuses_route))
        .route("/api/relations/gender", post(gender_summary_route))
        .route("/api/relations/gender/decision", post(gender_decision_route))
}

// ---------------------------------------------------------------------------------------------
// The gender decision editor (PySide6 "Resolve Tracked Gender": GlossaryManager_GUI +
// glossary_document.gender_resolution_summary / apply_gender_decision)
// ---------------------------------------------------------------------------------------------

/// The glossary path whose gender tracker translation keeps for the book (glossary extraction and
/// Interactive Images use the same one).
fn book_glossary_csv(output_folder: &str) -> PathBuf {
    Path::new(output_folder).join("glossary.csv")
}

fn gender_settings(st: &AppState) -> (f64, String) {
    use glossarion_core::gender_tracking as gt;
    (st.config.get_f64_any(&["glossary_gender_noise_threshold"], 10.0), gt::tracking_bias(&st.config))
}

/// `{tracker key: {label, can_resolve, decision}}` for every tracked name: the glossary views show
/// "Resolve Gender…" where `can_resolve` is true.
async fn gender_statuses_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        use glossarion_core::gender_tracking as gt;
        let book = st2.db.get_book(&folder).ok().flatten().ok_or_else(|| "Book not found".to_string())?;
        let Some(tracker) = gt::load_for_glossary(&st2.config, &book_glossary_csv(&book.output_folder)) else {
            return Ok(json!({"found": false, "statuses": {}}));
        };
        let (threshold, bias) = gender_settings(&st2);
        let threshold = gt::normalize_threshold(threshold);
        let stored: HashMap<String, String> = st2
            .glossary
            .list(&book.id)
            .unwrap_or_default()
            .into_iter()
            .map(|t| (tracker_key(&t.source), t.gender))
            .collect();
        let mut statuses = serde_json::Map::new();
        if let Some(entries) = tracker.get("entries").and_then(Value::as_object) {
            for (key, entry) in entries {
                if !entry.is_object() {
                    continue;
                }
                let status = gt::editor_gender_status(
                    Some(entry),
                    stored.get(key).map(String::as_str).unwrap_or(""),
                    threshold,
                    &bias,
                );
                statuses.insert(
                    key.clone(),
                    json!({
                        "label": status["label"],
                        "decision": status["decision"],
                        "conflict": status["conflict"],
                        "can_resolve": gt::can_resolve_gender(&status),
                    }),
                );
            }
        }
        Ok(json!({"found": true, "statuses": statuses}))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Gender statuses failed"),
    }
}

/// The "Resolve Tracked Gender" dialog's content for one raw name.
async fn gender_summary_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let raw_name = body.get("raw_name").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        use glossarion_core::gender_tracking as gt;
        let book = st2.db.get_book(&folder).ok().flatten().ok_or_else(|| "Book not found".to_string())?;
        let Some(tracker) = gt::load_for_glossary(&st2.config, &book_glossary_csv(&book.output_folder)) else {
            return Ok(json!({"found": false, "message": "This book has no gender tracker yet (glossary extraction writes it), or gender tracking is off."}));
        };
        let Some(entry) = gt::tracker_entry(&tracker, &raw_name) else {
            return Ok(json!({"found": false, "message": format!("The gender tracker has no record of {raw_name}.")}));
        };
        let term = st2
            .glossary
            .list(&book.id)
            .unwrap_or_default()
            .into_iter()
            .find(|t| tracker_key(&t.source) == tracker_key(&raw_name));
        let stored = term.as_ref().map(|t| t.gender.clone()).unwrap_or_default();
        let (threshold, bias) = gender_settings(&st2);
        let mut summary = gt::gender_resolution_summary(Some(entry), &stored, threshold, &bias);
        summary["found"] = json!(true);
        summary["raw_name"] = json!(raw_name);
        summary["translated_name"] = json!(term
            .map(|t| t.translation)
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(|| s(entry.get("translated_name"))));
        summary["note"] = json!("Counts are unique chapter/file tracker observations, not textual mention counts.");
        Ok(summary)
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Gender summary failed"),
    }
}

/// Apply a decision (`apply_gender_decision` + the save's `set_gender_tracker_decisions`): the
/// tracker records it, and the book's glossary rows of that raw name take the resolved gender.
async fn gender_decision_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let raw_name = body.get("raw_name").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    let decision = body.get("decision").and_then(|v| v.as_str()).unwrap_or("auto").trim().to_lowercase();
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        use glossarion_core::gender_tracking as gt;
        if !gt::DECISION_CHOICES.iter().any(|(v, _)| *v == decision) {
            return Err(format!("Unknown decision '{decision}'"));
        }
        let book = st2.db.get_book(&folder).ok().flatten().ok_or_else(|| "Book not found".to_string())?;
        let gpath = book_glossary_csv(&book.output_folder);
        if gt::load_for_glossary(&st2.config, &gpath)
            .as_ref()
            .and_then(|t| gt::tracker_entry(t, &raw_name))
            .is_none()
        {
            return Err(format!("The gender tracker has no record of {raw_name}"));
        }
        gt::set_decisions(&st2.config, &gpath, &[(raw_name.clone(), decision.clone())]).map_err(|e| e.to_string())?;
        let tracker = gt::load_for_glossary(&st2.config, &gpath).unwrap_or_else(|| json!({}));
        let entry = gt::tracker_entry(&tracker, &raw_name);
        let types = glossarion_core::glossary_output::custom_entry_types(&st2.config);
        let mut updated = 0usize;
        for t in st2.glossary.list(&book.id).unwrap_or_default() {
            if tracker_key(&t.source) != tracker_key(&raw_name) || !gt::type_has_gender(&types, &t.category) {
                continue;
            }
            let gender = gt::display_gender(&gt::resolved_storage_gender(entry, &t.gender));
            if gender != t.gender {
                let mut patch = serde_json::Map::new();
                patch.insert("gender".into(), json!(gender));
                if st2.glossary.update(t.id, &patch).is_ok() {
                    updated += 1;
                }
            }
        }
        if updated > 0 {
            let _ = st2.glossary.export_book_files(&book.id, Path::new(&book.output_folder));
        }
        Ok(json!({"ok": true, "decision": gt::current_gender_decision(entry), "updated_rows": updated}))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Gender decision failed"),
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

fn tracker_key(raw: &str) -> String {
    raw.trim().to_lowercase()
}

fn num(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64().filter(|f| !f.is_nan()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|f| !f.is_nan()),
        _ => None,
    }
}

fn file_number(file: &str) -> Option<f64> {
    let digits: String = file
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<f64>().ok()
}

type SortKey = (f64, f64, f64, String);

/// chapter_index, chapter_num, number in the file name, file (the gender tracker's order).
fn chapter_sort_key(o: &Value) -> SortKey {
    let file = o
        .get("chapter_file")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    (
        num(o.get("chapter_index")).unwrap_or(BIG),
        num(o.get("chapter_num")).unwrap_or(BIG),
        file_number(&file).unwrap_or(BIG),
        file,
    )
}

fn key_lt(a: &SortKey, b: &SortKey) -> bool {
    a.partial_cmp(b) == Some(std::cmp::Ordering::Less)
}

fn first_key_of(item: &Value) -> SortKey {
    let mut best: Option<SortKey> = None;
    if let Some(rels) = item.get("relations").and_then(|r| r.as_object()) {
        for rel in rels.values() {
            for o in rel
                .get("occurrences")
                .and_then(|o| o.as_array())
                .into_iter()
                .flatten()
            {
                let k = chapter_sort_key(o);
                if best.as_ref().map(|b| key_lt(&k, b)).unwrap_or(true) {
                    best = Some(k);
                }
            }
        }
    }
    best.unwrap_or((BIG, BIG, BIG, String::new()))
}

fn ignored(o: &Value) -> bool {
    o.get("blip").and_then(|v| v.as_bool()).unwrap_or(false)
        || o.get("flip").and_then(|v| v.as_bool()).unwrap_or(false)
}

fn s(v: Option<&Value>) -> String {
    v.and_then(|v| v.as_str()).unwrap_or("").to_string()
}

fn display_num(n: &Value) -> String {
    match n {
        Value::Number(x) => {
            if let Some(f) = x.as_f64() {
                if f.fract() == 0.0 {
                    return format!("{}", f as i64);
                }
                return format!("{f}");
            }
            n.to_string()
        }
        Value::String(t) => t.clone(),
        _ => String::new(),
    }
}

/// The occurrences of a relation visible up to `bound` (None: all), blips and flips left out.
fn visible_occurrences<'a>(rel: &'a Value, bound: Option<f64>) -> Vec<&'a Value> {
    rel.get("occurrences")
        .and_then(|o| o.as_array())
        .into_iter()
        .flatten()
        .filter(|o| o.is_object() && !ignored(o))
        .filter(|o| o.get("label").and_then(|l| l.as_str()).map(|l| !l.is_empty()).unwrap_or(false))
        .filter(|o| match bound {
            None => true,
            Some(b) => num(o.get("chapter_num")).map(|n| n <= b).unwrap_or(false),
        })
        .collect()
}

struct RelState {
    label: String,
    former: Vec<String>,
    changed: bool,
    since: Option<Value>,
}

fn relation_state(rel: &Value, bound: Option<f64>, mode: &str) -> Option<RelState> {
    let occurrences = visible_occurrences(rel, bound);
    if occurrences.is_empty() {
        return None;
    }
    // runs: [label, first occurrence]
    let mut runs: Vec<(String, &Value)> = Vec::new();
    for o in occurrences {
        let label = s(o.get("label"));
        if runs.last().map(|r| r.0 == label).unwrap_or(false) {
            continue;
        }
        runs.push((label, o));
    }
    let current = runs.last()?.0.clone();
    let former: Vec<String> = match mode {
        "current" => Vec::new(),
        "full" => {
            let mut f: Vec<String> = Vec::new();
            for (label, _) in runs[..runs.len() - 1].iter().rev() {
                if *label != current && !f.contains(label) {
                    f.push(label.clone());
                }
            }
            f
        }
        _ => {
            if runs.len() > 1 {
                vec![runs[runs.len() - 2].0.clone()]
            } else {
                Vec::new()
            }
        }
    };
    Some(RelState {
        label: current,
        former,
        changed: runs.len() > 1,
        since: runs.last().and_then(|r| r.1.get("chapter_num").cloned()),
    })
}

// ---------------------------------------------------------------------------------------------
// Gender
// ---------------------------------------------------------------------------------------------

fn normalize_gender(v: &str) -> String {
    let g = v.trim().to_lowercase();
    match g.as_str() {
        "m" | "man" | "boy" | "masc" | "masculine" => "male".to_string(),
        "f" | "woman" | "girl" | "fem" | "feminine" => "female".to_string(),
        _ => g,
    }
}

fn is_unknown_gender(g: &str) -> bool {
    matches!(
        g,
        "" | "unknown" | "unspecified" | "n/a" | "na" | "none" | "-" | "ambiguous" | "mixed" | "various"
    )
}

pub(crate) struct GenderInfo {
    pub current: String,
    pub source: String,
    pub timeline: Vec<Value>,
}

/// A character's gender up to `bound`: the decision (male / female for every chapter), then the
/// tracker's last gender at or before the chapter, then the glossary's.
pub(crate) fn gender_history(
    gender_tracker: Option<&Value>,
    raw_name: &str,
    bound: Option<f64>,
    glossary_gender: &str,
) -> GenderInfo {
    let entry = gender_tracker
        .and_then(|g| g.get("entries"))
        .and_then(|e| e.get(tracker_key(raw_name)));
    let decision = entry
        .and_then(|e| e.get("decision"))
        .and_then(|d| d.as_str())
        .map(normalize_gender)
        .filter(|d| matches!(d.as_str(), "male" | "female"))
        .unwrap_or_else(|| "auto".to_string());

    // one gender per chapter in chapter order (a hand-set one wins at its chapter)
    struct Point {
        gender: String,
        num: Option<f64>,
        file: String,
        manual: bool,
    }
    let mut occ: Vec<(&Value, SortKey)> = entry
        .and_then(|e| e.get("occurrences"))
        .and_then(|o| o.as_array())
        .into_iter()
        .flatten()
        .filter(|o| o.is_object())
        .filter(|o| !is_unknown_gender(&normalize_gender(&s(o.get("gender")))))
        .map(|o| (o, chapter_sort_key(o)))
        .collect();
    occ.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut points: Vec<Point> = Vec::new();
    for (o, _) in occ {
        let p = Point {
            gender: normalize_gender(&s(o.get("gender"))),
            num: num(o.get("chapter_num")),
            file: Path::new(&s(o.get("chapter_file")))
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            manual: o.get("manual").and_then(|m| m.as_bool()).unwrap_or(false),
        };
        let same = points
            .last()
            .map(|l| l.num == p.num && l.file == p.file)
            .unwrap_or(false);
        if same {
            if points.last().map(|l| l.manual).unwrap_or(false) && !p.manual {
                continue;
            }
            *points.last_mut().unwrap() = p;
        } else {
            points.push(p);
        }
    }
    if let Some(limit) = bound {
        points.retain(|p| p.num.map(|n| n <= limit).unwrap_or(false));
    }
    let mut timeline: Vec<Value> = Vec::new();
    for p in &points {
        if let Some(last) = timeline.last_mut() {
            if last["gender"].as_str() == Some(p.gender.as_str()) {
                last["to_chapter"] = json!(p.num);
                last["count"] = json!(last["count"].as_u64().unwrap_or(1) + 1);
                if p.manual {
                    last["manual"] = json!(true);
                }
                continue;
            }
        }
        timeline.push(json!({
            "gender": p.gender,
            "from_chapter": p.num,
            "to_chapter": p.num,
            "count": 1,
            "manual": p.manual,
        }));
    }
    let (current, source) = if decision == "male" || decision == "female" {
        (decision, "decision".to_string())
    } else if let Some(last) = timeline.last() {
        (s(last.get("gender")), "tracker".to_string())
    } else {
        let fallback = normalize_gender(glossary_gender);
        if is_unknown_gender(&fallback) {
            (String::new(), String::new())
        } else {
            (fallback, "glossary".to_string())
        }
    };
    GenderInfo {
        current,
        source,
        timeline,
    }
}

// ---------------------------------------------------------------------------------------------
// Graph
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Default)]
pub(crate) struct GlossaryEntry {
    pub raw: String,
    pub translated: String,
    pub gender: String,
}

pub(crate) fn chapter_bounds(tracker: &Value) -> (Value, Value) {
    let mut low: Option<f64> = None;
    let mut high: Option<f64> = None;
    if let Some(entries) = tracker.get("entries").and_then(|e| e.as_object()) {
        for item in entries.values() {
            for rel in item
                .get("relations")
                .and_then(|r| r.as_object())
                .into_iter()
                .flat_map(|r| r.values())
            {
                for o in rel
                    .get("occurrences")
                    .and_then(|o| o.as_array())
                    .into_iter()
                    .flatten()
                {
                    if let Some(n) = num(o.get("chapter_num")) {
                        low = Some(low.map(|l| l.min(n)).unwrap_or(n));
                        high = Some(high.map(|h| h.max(n)).unwrap_or(n));
                    }
                }
            }
        }
    }
    (json!(low), json!(high))
}

/// Nodes and one edge per unordered pair of characters, as known up to `bound`.
pub(crate) fn build_graph(
    tracker: &Value,
    glossary: Option<&HashMap<String, GlossaryEntry>>,
    bound: Option<f64>,
    show_unlisted: bool,
    mode: &str,
    gender_tracker: Option<&Value>,
    include_gender_only: bool,
) -> Value {
    let (low, high) = chapter_bounds(tracker);
    let mut graph = json!({"nodes": [], "edges": [], "chapters": [low, high]});
    let Some(entries) = tracker.get("entries").and_then(|e| e.as_object()) else {
        return graph;
    };
    let listed = |key: &str| glossary.map(|g| g.contains_key(key)).unwrap_or(true);
    let mut raw_names: HashMap<String, String> = HashMap::new();
    let mut translated: HashMap<String, String> = HashMap::new();
    for (key, item) in entries {
        if !item.is_object() {
            continue;
        }
        let raw = s(item.get("raw_name"));
        raw_names
            .entry(key.clone())
            .or_insert(if raw.is_empty() { key.clone() } else { raw });
        let t = s(item.get("translated_name"));
        if !t.is_empty() {
            translated.entry(key.clone()).or_insert(t);
        }
    }
    struct Edge {
        label_ab: String,
        label_ba: String,
        former_ab: Vec<String>,
        former_ba: Vec<String>,
        changed: bool,
        since: Vec<Value>,
        /// The `same_character` flag: one of the two is another name of the other.
        same_character: bool,
        same_main: String,
    }
    let mut pairs: BTreeMap<(String, String), Edge> = BTreeMap::new();
    for (key, item) in entries {
        if !item.is_object() {
            continue;
        }
        let Some(rels) = item.get("relations").and_then(|r| r.as_object()) else {
            continue;
        };
        for (tkey, rel) in rels {
            if tkey == key || !rel.is_object() {
                continue;
            }
            // a same-character link is not dated: it shows at every chapter, even with no occurrences
            let same = rel.get(links::SAME_CHARACTER_KEY).and_then(|v| v.as_bool()).unwrap_or(false);
            let state = relation_state(rel, bound, mode);
            if state.is_none() && !same {
                continue;
            }
            let target_raw = s(rel.get("target_raw"));
            raw_names
                .entry(tkey.clone())
                .or_insert(if target_raw.is_empty() { tkey.clone() } else { target_raw });
            let mut target_translated = s(rel.get("target_translated"));
            if target_translated.is_empty() {
                target_translated = entries
                    .get(tkey)
                    .map(|t| s(t.get("translated_name")))
                    .unwrap_or_default();
            }
            if !target_translated.is_empty() {
                translated.entry(tkey.clone()).or_insert(target_translated);
            }
            if !show_unlisted && (!listed(key) || !listed(tkey)) {
                continue;
            }
            let (a, b) = if key < tkey {
                (key.clone(), tkey.clone())
            } else {
                (tkey.clone(), key.clone())
            };
            let edge = pairs.entry((a.clone(), b)).or_insert(Edge {
                label_ab: String::new(),
                label_ba: String::new(),
                former_ab: Vec::new(),
                former_ba: Vec::new(),
                changed: false,
                since: Vec::new(),
                same_character: false,
                same_main: String::new(),
            });
            if same {
                edge.same_character = true;
                edge.same_main = key.clone();
            }
            let Some(state) = state else {
                continue;
            };
            if *key == a {
                edge.label_ab = state.label.clone();
                edge.former_ab = state.former.clone();
            } else {
                edge.label_ba = state.label.clone();
                edge.former_ba = state.former.clone();
            }
            if state.changed {
                edge.changed = true;
            }
            if let Some(since) = state.since {
                edge.since.push(since);
            }
        }
    }
    let mut degree: HashMap<String, usize> = HashMap::new();
    let mut edges_json: Vec<Value> = Vec::new();
    for ((a, b), edge) in &pairs {
        let since = edge
            .since
            .iter()
            .max_by(|x, y| {
                let nx = num(Some(*x)).unwrap_or(-BIG);
                let ny = num(Some(*y)).unwrap_or(-BIG);
                nx.partial_cmp(&ny).unwrap_or(std::cmp::Ordering::Equal)
            })
            .cloned();
        edges_json.push(json!({
            "a": a,
            "b": b,
            "label_ab": edge.label_ab,
            "label_ba": edge.label_ba,
            "former_ab": edge.former_ab,
            "former_ba": edge.former_ba,
            "changed": edge.changed,
            "since": since,
            "same_character": edge.same_character,
            "same_main": if edge.same_character { json!(edge.same_main) } else { Value::Null },
        }));
        *degree.entry(a.clone()).or_insert(0) += 1;
        *degree.entry(b.clone()).or_insert(0) += 1;
    }
    let order = |key: &String| -> (SortKey, String) {
        (
            entries
                .get(key)
                .filter(|i| i.is_object())
                .map(first_key_of)
                .unwrap_or((BIG, BIG, BIG, String::new())),
            key.clone(),
        )
    };
    let mut keys: Vec<String> = degree.keys().cloned().collect();
    keys.sort_by(|x, y| {
        order(x)
            .partial_cmp(&order(y))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut nodes: Vec<Value> = Vec::new();
    for key in &keys {
        let entry = glossary.and_then(|g| g.get(key));
        let label = entry
            .map(|e| e.translated.clone())
            .filter(|t| !t.is_empty())
            .or_else(|| translated.get(key).cloned())
            .unwrap_or_else(|| raw_names.get(key).cloned().unwrap_or_else(|| key.clone()));
        let raw = entry
            .map(|e| e.raw.clone())
            .filter(|r| !r.is_empty())
            .unwrap_or_else(|| raw_names.get(key).cloned().unwrap_or_else(|| key.clone()));
        let mut gender = entry.map(|e| e.gender.clone()).unwrap_or_default();
        if gender_tracker.is_some() {
            gender = gender_history(gender_tracker, &raw, bound, &gender).current;
        }
        nodes.push(json!({
            "id": key,
            "raw_name": raw,
            "label": label,
            "gender": gender,
            "degree": degree[key],
            "listed": listed(key),
            "gender_only": false,
        }));
    }
    if include_gender_only {
        if let Some(gt) = gender_tracker {
            let removed: Vec<String> = tracker
                .get("edits")
                .and_then(|e| e.get("removed"))
                .and_then(|r| r.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default();
            if let Some(gentries) = gt.get("entries").and_then(|e| e.as_object()) {
                for (gkey, gitem) in gentries {
                    if !gitem.is_object() {
                        continue;
                    }
                    let raw = {
                        let r = s(gitem.get("raw_name"));
                        if r.trim().is_empty() {
                            gkey.clone()
                        } else {
                            r.trim().to_string()
                        }
                    };
                    let key = tracker_key(&raw);
                    if key.is_empty()
                        || degree.contains_key(&key)
                        || removed.contains(&key)
                        || (!show_unlisted && !listed(&key))
                    {
                        continue;
                    }
                    let entry = glossary.and_then(|g| g.get(&key));
                    let hist = gender_history(
                        Some(gt),
                        &raw,
                        bound,
                        &entry.map(|e| e.gender.clone()).unwrap_or_default(),
                    );
                    if !(hist.source == "tracker" || hist.source == "decision") || hist.current.is_empty() {
                        continue;
                    }
                    let label = entry
                        .map(|e| e.translated.clone())
                        .filter(|t| !t.is_empty())
                        .or_else(|| Some(s(gitem.get("translated_name"))).filter(|t| !t.is_empty()))
                        .or_else(|| translated.get(&key).cloned())
                        .unwrap_or_else(|| raw.clone());
                    degree.insert(key.clone(), 0);
                    nodes.push(json!({
                        "id": key,
                        "raw_name": entry.map(|e| e.raw.clone()).filter(|r| !r.is_empty()).unwrap_or(raw),
                        "label": label,
                        "gender": hist.current,
                        "degree": 0,
                        "listed": listed(&key),
                        "gender_only": true,
                    }));
                }
            }
        }
    }
    graph["nodes"] = Value::Array(nodes);
    graph["edges"] = Value::Array(edges_json);
    graph["same_character_groups"] = Value::Array(
        links::character_groups(tracker)
            .into_iter()
            .map(|g| json!({"main": g.main, "aliases": g.aliases}))
            .collect(),
    );
    graph
}

/// Per-target timeline: runs of labels with their chapter span, up to `bound`.
pub(crate) fn character_history(tracker: &Value, raw_name: &str, bound: Option<f64>) -> Vec<Value> {
    let Some(item) = tracker
        .get("entries")
        .and_then(|e| e.get(tracker_key(raw_name)))
        .filter(|i| i.is_object())
    else {
        return Vec::new();
    };
    let mut out: Vec<Value> = Vec::new();
    let Some(rels) = item.get("relations").and_then(|r| r.as_object()) else {
        return out;
    };
    for (tkey, rel) in rels {
        let occurrences = visible_occurrences(rel, bound);
        if occurrences.is_empty() {
            continue;
        }
        let mut runs: Vec<Value> = Vec::new();
        for o in occurrences {
            let label = s(o.get("label"));
            let chapter = o.get("chapter_num").cloned().unwrap_or(Value::Null);
            if let Some(last) = runs.last_mut() {
                if last["label"].as_str() == Some(label.as_str()) {
                    last["to_chapter"] = chapter;
                    last["count"] = json!(last["count"].as_u64().unwrap_or(1) + 1);
                    continue;
                }
            }
            runs.push(json!({
                "label": label,
                "from_chapter": chapter,
                "to_chapter": chapter,
                "count": 1,
            }));
        }
        out.push(json!({
            "target": tkey,
            "target_raw": s(rel.get("target_raw")),
            "target_translated": s(rel.get("target_translated")),
            "runs": runs,
        }));
    }
    out
}

fn descriptions_up_to(tracker: &Value, raw_name: &str, bound: Option<f64>) -> Vec<Value> {
    tracker
        .get("entries")
        .and_then(|e| e.get(tracker_key(raw_name)))
        .and_then(|i| i.get("descriptions"))
        .and_then(|d| d.as_array())
        .into_iter()
        .flatten()
        .filter(|d| d.is_object() && !s(d.get("text")).trim().is_empty())
        .filter(|d| match bound {
            None => true,
            Some(b) => num(d.get("chapter_num")).map(|n| n <= b).unwrap_or(false),
        })
        .map(|d| {
            json!({
                "chapter_num": d.get("chapter_num").cloned().unwrap_or(Value::Null),
                "chapter_file": s(d.get("chapter_file")),
                "text": s(d.get("text")),
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Files and routes
// ---------------------------------------------------------------------------------------------

fn find_tracker(output_folder: &Path) -> Option<PathBuf> {
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for dir in [output_folder.to_path_buf(), output_folder.join("Glossary")] {
        let Ok(read) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in read.flatten() {
            let name = entry.file_name().to_string_lossy().to_lowercase();
            if !(name == TRACKER_BASENAME || name.ends_with(TRACKER_SUFFIX)) {
                continue;
            }
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let modified = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            if best.as_ref().map(|(t, _)| modified > *t).unwrap_or(true) {
                best = Some((modified, path));
            }
        }
    }
    best.map(|(_, p)| p)
}

/// `X_relations_tracker.json` -> `X_gender_tracker.json`; `relations_tracker.json` ->
/// `gender_gender_tracker.json` (the Python extractor's names).
fn gender_tracker_path(relations_path: &Path) -> PathBuf {
    let dir = relations_path.parent().unwrap_or_else(|| Path::new("."));
    let name = relations_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let lower = name.to_lowercase();
    if lower.ends_with(TRACKER_SUFFIX) {
        let stem = &name[..name.len() - TRACKER_SUFFIX.len()];
        dir.join(format!("{stem}_gender_tracker.json"))
    } else {
        dir.join("gender_gender_tracker.json")
    }
}

fn read_json(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    if v.is_object() {
        Some(v)
    } else {
        None
    }
}

struct Loaded {
    tracker: Value,
    gender: Option<Value>,
    glossary: Option<HashMap<String, GlossaryEntry>>,
    path: PathBuf,
}

fn load(st: &AppState, folder: &str) -> Result<Option<Loaded>, String> {
    let book = st
        .db
        .get_book(folder)
        .ok()
        .flatten()
        .ok_or_else(|| "Book not found".to_string())?;
    let Some(path) = find_tracker(Path::new(&book.output_folder)) else {
        return Ok(None);
    };
    let tracker = read_json(&path).ok_or_else(|| "The relations tracker could not be read".to_string())?;
    let gender = read_json(&gender_tracker_path(&path));
    let terms = st.glossary.list(&book.id).unwrap_or_default();
    let glossary = if terms.is_empty() {
        None
    } else {
        let mut map: HashMap<String, GlossaryEntry> = HashMap::new();
        for t in terms {
            let key = tracker_key(&t.source);
            if key.is_empty() {
                continue;
            }
            map.entry(key).or_insert(GlossaryEntry {
                raw: t.source.clone(),
                translated: t.translation.clone(),
                gender: t.gender.clone(),
            });
        }
        Some(map)
    };
    Ok(Some(Loaded {
        tracker,
        gender,
        glossary,
        path,
    }))
}

fn mode_of(body: &Value, st: &AppState) -> String {
    let m = body
        .get("mode")
        .and_then(|v| v.as_str())
        .map(String::from)
        .or_else(|| st.config.get_str("glossary_relations_history_mode"))
        .unwrap_or_else(|| "previous".to_string());
    if matches!(m.as_str(), "previous" | "full" | "current") {
        m
    } else {
        "previous".to_string()
    }
}

async fn graph_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let bound = body.get("up_to_chapter").and_then(|v| num(Some(v)));
    let show_unlisted = body.get("show_unlisted").and_then(|v| v.as_bool()).unwrap_or(false);
    let show_gender = body.get("show_gender").and_then(|v| v.as_bool()).unwrap_or(true);
    let mode = mode_of(&body, &st);
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let Some(l) = load(&st2, &folder)? else {
            return Ok(json!({
                "found": false,
                "message": "No relations tracked for this book yet. Turn on Enable Relations Tracker in the glossary settings, then run Balanced or Full glossary extraction.",
                "nodes": [], "edges": [], "chapters": [null, null],
            }));
        };
        let mut graph = build_graph(
            &l.tracker,
            l.glossary.as_ref(),
            bound,
            show_unlisted,
            &mode,
            l.gender.as_ref(),
            show_gender,
        );
        graph["found"] = json!(true);
        graph["mode"] = json!(mode);
        graph["tracker_path"] = json!(l.path.to_string_lossy());
        graph["has_gender_tracker"] = json!(l.gender.is_some());
        let hidden = l
            .tracker
            .get("view")
            .and_then(|v| v.get("hidden"))
            .cloned()
            .unwrap_or(json!([]));
        graph["hidden"] = hidden;
        Ok(graph)
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Relations diagram failed"),
    }
}

async fn history_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let raw_name = body.get("raw_name").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let bound = body.get("up_to_chapter").and_then(|v| num(Some(v)));
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let Some(l) = load(&st2, &folder)? else {
            return Ok(json!({"found": false, "relations": [], "descriptions": [], "gender": null}));
        };
        let glossary_gender = l
            .glossary
            .as_ref()
            .and_then(|g| g.get(&tracker_key(&raw_name)))
            .map(|e| e.gender.clone())
            .unwrap_or_default();
        let g = gender_history(l.gender.as_ref(), &raw_name, bound, &glossary_gender);
        let timeline: Vec<Value> = g
            .timeline
            .iter()
            .map(|r| {
                let from = r.get("from_chapter").map(display_num).unwrap_or_default();
                let to = r.get("to_chapter").map(display_num).unwrap_or_default();
                let mut r = r.clone();
                r["span"] = json!(if from == to { format!("Ch. {from}") } else { format!("Ch. {from}-{to}") });
                r
            })
            .collect();
        Ok(json!({
            "found": true,
            "raw_name": raw_name,
            "relations": character_history(&l.tracker, &raw_name, bound),
            "descriptions": descriptions_up_to(&l.tracker, &raw_name, bound),
            "gender": {"current": g.current, "source": g.source, "timeline": timeline},
        }))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Relations history failed"),
    }
}

/// "Same character as…" / "Unlink": `{folder, main, alias, linked}` sets or removes the
/// `same_character` flag on `entries[main].relations[alias]` of the book's relations tracker.
async fn same_character_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let main = body.get("main").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    let alias = body.get("alias").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    let linked = body.get("linked").and_then(|v| v.as_bool()).unwrap_or(true);
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let book = st2.db.get_book(&folder).ok().flatten().ok_or_else(|| "Book not found".to_string())?;
        let path = find_tracker(Path::new(&book.output_folder))
            .ok_or_else(|| "This book has no relations tracker yet".to_string())?;
        let changed = links::update_tracker_file(&path, &main, &alias, linked)?;
        Ok(json!({"ok": true, "changed": changed}))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Same-character link failed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn occ(label: &str, chapter: i64) -> Value {
        json!({"label": label, "chapter_num": chapter, "chapter_file": format!("response_{chapter:03}.html")})
    }

    fn tracker() -> Value {
        json!({
            "version": 1,
            "entries": {
                "하린": {
                    "raw_name": "하린", "translated_name": "Ha-rin",
                    "relations": {
                        "민준": {"target_raw": "민준", "occurrences": [occ("Best Friend", 1), occ("Best Friend", 2), occ("Enemy", 5)]}
                    }
                },
                "민준": {
                    "raw_name": "민준", "translated_name": "Min-jun",
                    "relations": {
                        "하린": {"target_raw": "하린", "occurrences": [occ("Best Friend", 1), occ("Rival", 5)]}
                    },
                    "descriptions": [{"chapter_num": 1, "chapter_file": "response_001.html", "text": "A boy."}]
                }
            }
        })
    }

    #[test]
    fn graph_has_one_edge_per_pair_with_both_labels() {
        let g = build_graph(&tracker(), None, None, false, "previous", None, false);
        assert_eq!(g["nodes"].as_array().unwrap().len(), 2);
        let edges = g["edges"].as_array().unwrap();
        assert_eq!(edges.len(), 1);
        let e = &edges[0];
        assert_eq!(e["label_ab"], "Rival");
        assert_eq!(e["label_ba"], "Enemy");
        assert_eq!(e["former_ab"], json!(["Best Friend"]));
        assert_eq!(e["changed"], true);
        assert_eq!(g["chapters"], json!([1.0, 5.0]));
    }

    #[test]
    fn same_character_links_are_their_own_edges() {
        let mut t = tracker();
        // a flag-only relation (no occurrences) still draws a dashed edge at every chapter
        t["entries"]["하린"]["relations"]["하린이"] = json!({"target_raw": "하린이", "occurrences": [], "same_character": true});
        t["entries"]["민준"]["relations"]["하린"]["same_character"] = json!(false);
        let g = build_graph(&t, None, Some(0.0), false, "previous", None, false);
        let edges = g["edges"].as_array().unwrap();
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0]["same_character"], true);
        assert_eq!(edges[0]["same_main"], "하린");
        assert_eq!(edges[0]["label_ab"], "");
        let full = build_graph(&t, None, None, false, "previous", None, false);
        let plain = full["edges"].as_array().unwrap().iter().find(|e| e["b"] == "하린" || e["a"] == "민준").unwrap();
        assert_eq!(plain["same_character"], false);
        assert!(plain["same_main"].is_null());
        assert_eq!(full["same_character_groups"], json!([{"main": "하린", "aliases": ["하린이"]}]));
        let node = full["nodes"].as_array().unwrap().iter().find(|n| n["id"] == "하린이").unwrap();
        assert_eq!(node["label"], "하린이");
    }

    #[test]
    fn up_to_chapter_hides_later_changes() {
        let g = build_graph(&tracker(), None, Some(2.0), false, "previous", None, false);
        let e = &g["edges"].as_array().unwrap()[0];
        assert_eq!(e["label_ab"], "Best Friend");
        assert_eq!(e["label_ba"], "Best Friend");
        assert_eq!(e["changed"], false);
        // before the first chapter nothing is known
        let g0 = build_graph(&tracker(), None, Some(0.0), false, "previous", None, false);
        assert!(g0["edges"].as_array().unwrap().is_empty());
    }

    #[test]
    fn history_modes_control_the_former_labels() {
        let full = build_graph(&tracker(), None, None, false, "full", None, false);
        assert_eq!(full["edges"][0]["former_ab"], json!(["Best Friend"]));
        let current = build_graph(&tracker(), None, None, false, "current", None, false);
        assert_eq!(current["edges"][0]["former_ab"], json!([]));
    }

    #[test]
    fn unlisted_names_are_left_out_unless_asked() {
        let mut glossary = HashMap::new();
        glossary.insert(
            "하린".to_string(),
            GlossaryEntry { raw: "하린".into(), translated: "Ha-rin".into(), gender: "female".into() },
        );
        let hidden = build_graph(&tracker(), Some(&glossary), None, false, "previous", None, false);
        assert!(hidden["edges"].as_array().unwrap().is_empty());
        let shown = build_graph(&tracker(), Some(&glossary), None, true, "previous", None, false);
        assert_eq!(shown["edges"].as_array().unwrap().len(), 1);
        let ha = shown["nodes"].as_array().unwrap().iter().find(|n| n["id"] == "하린").unwrap();
        assert_eq!(ha["gender"], "female");
        assert_eq!(ha["listed"], true);
    }

    #[test]
    fn blips_and_flips_are_ignored() {
        let mut t = tracker();
        t["entries"]["하린"]["relations"]["민준"]["occurrences"][2]["flip"] = json!(true);
        let g = build_graph(&t, None, None, false, "previous", None, false);
        assert_eq!(g["edges"][0]["label_ba"], "Best Friend");
    }

    #[test]
    fn gender_follows_the_decision_then_the_tracker_then_the_glossary() {
        let gt = json!({"entries": {
            "하린": {"raw_name": "하린", "decision": "auto", "occurrences": [
                {"gender": "male", "chapter_num": 1, "chapter_file": "a.html"},
                {"gender": "female", "chapter_num": 3, "chapter_file": "c.html"}
            ]},
            "민준": {"raw_name": "민준", "decision": "male", "occurrences": []}
        }});
        assert_eq!(gender_history(Some(&gt), "하린", Some(2.0), "").current, "male");
        assert_eq!(gender_history(Some(&gt), "하린", None, "").current, "female");
        assert_eq!(gender_history(Some(&gt), "하린", None, "").source, "tracker");
        let d = gender_history(Some(&gt), "민준", None, "female");
        assert_eq!((d.current.as_str(), d.source.as_str()), ("male", "decision"));
        let g = gender_history(Some(&gt), "nobody", None, "F");
        assert_eq!((g.current.as_str(), g.source.as_str()), ("female", "glossary"));
        assert_eq!(gender_history(None, "x", None, "unknown").current, "");
    }

    #[test]
    fn gender_only_names_are_added_on_request() {
        let gt = json!({"entries": {
            "서아": {"raw_name": "서아", "translated_name": "Seo-ah", "occurrences": [
                {"gender": "female", "chapter_num": 1, "chapter_file": "a.html"}
            ]}
        }});
        let g = build_graph(&tracker(), None, None, false, "previous", Some(&gt), true);
        let seo = g["nodes"].as_array().unwrap().iter().find(|n| n["id"] == "서아").unwrap();
        assert_eq!(seo["gender_only"], true);
        assert_eq!(seo["degree"], 0);
        assert_eq!(seo["label"], "Seo-ah");
    }

    #[test]
    fn history_lists_runs_per_target_and_descriptions() {
        let h = character_history(&tracker(), "하린", None);
        assert_eq!(h.len(), 1);
        let runs = h[0]["runs"].as_array().unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0]["label"], "Best Friend");
        assert_eq!(runs[0]["count"], 2);
        assert_eq!(runs[1]["label"], "Enemy");
        let upto = character_history(&tracker(), "하린", Some(2.0));
        assert_eq!(upto[0]["runs"].as_array().unwrap().len(), 1);
        assert_eq!(descriptions_up_to(&tracker(), "민준", None).len(), 1);
        assert!(descriptions_up_to(&tracker(), "민준", Some(0.0)).is_empty());
    }

    #[test]
    fn tracker_files_are_found_and_paired_with_the_gender_tracker() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("Glossary");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("Book_relations_tracker.json");
        std::fs::write(&p, "{}").unwrap();
        assert_eq!(find_tracker(tmp.path()).unwrap(), p);
        assert!(gender_tracker_path(&p).ends_with("Book_gender_tracker.json"));
        let plain = dir.join("relations_tracker.json");
        assert!(gender_tracker_path(&plain).ends_with("gender_gender_tracker.json"));
        assert!(find_tracker(&tmp.path().join("missing")).is_none());
    }
}
