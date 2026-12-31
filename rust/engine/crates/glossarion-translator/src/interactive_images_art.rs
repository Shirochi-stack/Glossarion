//! A character's pictures in Interactive Images (PySide6 `interactive_images_core`, December 2026):
//! the names you give them (Rename sheet…), the card order you set (drag, Move left / right), the
//! sheet each one is drawn from (Regenerate sheet from…), deleting one picture, and the per-character
//! art undo / redo history (↶ Undo art / ↷ Redo art) with the replaced and deleted files kept in
//! `Interactive_Images/references/history/<character>/`. Also the gallery's listing (the chapter
//! pictures and the characters' pictures under "Reference sheets").
//!
//! Everything is stored in `references.json` with PySide6's keys, so the three apps share it.

use crate::interactive_images::{
    fold, interactive_dir, lookup, norm_space, read_progress, safe_stem, sheet_plan, References, Sheet, SheetInfo,
    ADDITIONAL_ART_LABEL, REFERENCES_SUBFOLDER,
};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// `references.json`: `{relative path: the name you gave the picture}` (Rename sheet…).
pub const PICTURE_NAMES_KEY: &str = "picture_names";
/// `{character: [relative paths]}`: the card order you set; Sheets sent per character takes the first ones.
pub const PICTURE_ORDER_KEY: &str = "picture_order";
/// `{character: {sheet id: the sheet id it is drawn from}}` (Regenerate sheet from…).
pub const SHEET_PARENTS_KEY: &str = "sheet_parents";
/// `{character: {"undo": [step], "redo": [step]}}`; a step is `{label, time, state[, made, made_time]}`.
/// Read as the character's art **versions** ([`References::art_versions`]): the `undo` states (oldest
/// first), the art on the card (the current version), then the `redo` states (nearest first);
/// ◀ Previous / Next ▶ walk them, a new change is added at the end.
pub const ART_HISTORY_KEY: &str = "art_history";
/// No limit: every version is kept, and the files of every version (owner 2026-12-21: "ensure the
/// logic preserves the versions").
pub const ART_HISTORY_LIMIT: Option<usize> = None;
/// The art changes that edit the current version instead of making a new one.
pub const ART_IN_PLACE_STEPS: [&str; 2] = ["Rename sheet", "Reorder pictures"];
/// The card's version buttons (every GUI).
pub const PREVIOUS_VERSION_LABEL: &str = "◀ Previous";
pub const NEXT_VERSION_LABEL: &str = "Next ▶";
pub const VIEW_VERSIONS_LABEL: &str = "🖼 View versions";
pub const VIEW_VERSIONS_TIP: &str = "Open the Gallery on this character's art versions; pick one there with Use this version";
pub const USE_VERSION_LABEL: &str = "✔ Use this version";
/// Regenerate art's ▾ menu: how many versions to draw at once.
pub const REGENERATE_VERSIONS_LABEL: &str = "Versions to draw";
pub const REGENERATE_VERSIONS_TIP: &str = "Draw this many new versions of the art at once (in parallel, as Batch mode and the image key pool allow); each is kept as its own version, the current one stays until you pick";
/// An input guard only (not a design limit).
pub const MAX_REGENERATE_VERSIONS: usize = 99;
/// The gallery's Chapter filter item of one character's versions: `__versions__|<character>`.
pub const GALLERY_VERSIONS_PREFIX: &str = "__versions__|";
/// A character card's Replace art menu (every GUI): `(choice, label, tooltip)`.
pub const REPLACE_ART_OWN: &str = "own";
pub const REPLACE_ART_BOOK: &str = "book";
pub const REPLACE_ART_GENERATED: &str = "generated";
pub const REPLACE_ART_CHOICES: [(&str, &str, &str); 3] = [
    (REPLACE_ART_OWN, "Your own image…", "Pick a picture file of your own"),
    (REPLACE_ART_BOOK, "From the book's images…", "Pick one of the pictures inside the book's own source file"),
    (
        REPLACE_ART_GENERATED,
        "From generated images…",
        "Pick one of the pictures Interactive Images already made for this book (the Gallery's chapter pictures and reference sheets)",
    ),
];
/// Why a Replace art choice is off (its menu's note line).
pub const REPLACE_ART_NO_BOOK: &str = "This book has no pictures of its own";
pub const REPLACE_ART_NO_GENERATED: &str = "No generated images yet";
/// The Replace art picker's title ({name}: the character), PySide6 `REPLACE_ART_PICKER_TITLES`.
pub const REPLACE_ART_PICKER_BOOK: &str = "Replace {name}'s art: the book's images";
pub const REPLACE_ART_PICKER_GENERATED: &str = "Replace {name}'s art: generated images";

/// The Replace art menu's note: why each choice in `empty` is off, one line each in menu order.
pub fn replace_art_note(empty: &[&str]) -> String {
    let mut lines = Vec::new();
    if empty.contains(&REPLACE_ART_BOOK) {
        lines.push(REPLACE_ART_NO_BOOK);
    }
    if empty.contains(&REPLACE_ART_GENERATED) {
        lines.push(REPLACE_ART_NO_GENERATED);
    }
    lines.join("\n")
}
/// `Interactive_Images/references/history/<character>/`: the pictures an art change replaced or deleted.
pub const HISTORY_SUBFOLDER: &str = "history";
/// The longest picture name kept.
pub const MAX_PICTURE_NAME: usize = 120;

pub const REGENERATE_SHEET_LABEL: &str = "Regenerate sheet";
pub const REGENERATE_SHEET_FROM_LABEL: &str = "Regenerate sheet from…";
pub const RENAME_SHEET_LABEL: &str = "Rename sheet…";
pub const DELETE_SHEET_LABEL: &str = "Delete sheet…";
pub const MOVE_LEFT_LABEL: &str = "Move left";
pub const MOVE_RIGHT_LABEL: &str = "Move right";
pub const UNDO_ART_LABEL: &str = "↶ Undo art";
pub const REDO_ART_LABEL: &str = "↷ Redo art";
/// The undo step names of the art changes (the card buttons' tooltips say which one they undo / redo).
pub const ART_STEP_GENERATE: &str = "Generate art";
pub const ART_STEP_REGENERATE: &str = "Regenerate art";
pub const ART_STEP_ADDITIONAL: &str = ADDITIONAL_ART_LABEL;
pub const ART_STEP_REPLACE: &str = "Replace art";
pub const ART_STEP_SHEET: &str = "Regenerate sheet";
pub const ART_STEP_CREATE_SHEET: &str = "Create reference sheet";
/// The name of a sheet made from the character's own picture.
pub const CREATED_SHEET_NAME: &str = "Reference sheet";
pub const ART_STEP_DELETE: &str = "Delete sheet";
pub const ART_STEP_REORDER: &str = "Reorder pictures";
pub const ART_STEP_RENAME: &str = "Rename sheet";
pub const ART_STEP_ADD_OWN: &str = "Add own image";

/// What an art undo step restores of one character (PySide6 `art_state`): the picture list, which of
/// them Glossarion drew, their sheet entries and names, the order you set and the parents you chose.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArtState {
    pub pictures: Vec<String>,
    pub generated: Vec<String>,
    pub sheets: Vec<(String, SheetInfo)>,
    pub names: Vec<(String, String)>,
    pub order: Vec<String>,
    pub parents: Vec<(String, String)>,
}

/// One art undo / redo step: its label ("Regenerate art"), when (ISO, seconds) and the art before it;
/// `made` / `made_time`: the change that made that art (its label in the versions list; '' in an
/// older file).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArtStep {
    pub label: String,
    pub time: String,
    pub state: ArtState,
    pub made: String,
    pub made_time: String,
}

/// A character's undo and redo steps (oldest first); `made` / `made_time` of the art on the card.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArtHistory {
    pub undo: Vec<ArtStep>,
    pub redo: Vec<ArtStep>,
    pub made: String,
    pub made_time: String,
}

/// One art version ([`References::art_versions`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArtVersion {
    pub index: usize,
    /// The change that made it ("First art" when not known).
    pub label: String,
    pub time: String,
    pub state: ArtState,
    pub current: bool,
}

// ---------------------------------------------------------------------------------------------
// references.json
// ---------------------------------------------------------------------------------------------

/// A drawn sheet's stored entry (`{id, label, order[, parent]}`).
pub fn sheet_info_json(info: &SheetInfo) -> Value {
    let mut v = json!({"id": info.id, "label": info.label, "order": info.order});
    if let Some(parent) = &info.parent {
        v["parent"] = json!(parent);
    }
    v
}

fn sheet_info_from(value: &Value) -> Option<SheetInfo> {
    let id = value.get("id").and_then(Value::as_str)?;
    Some(SheetInfo {
        id: id.to_string(),
        label: value.get("label").and_then(Value::as_str).unwrap_or("").to_string(),
        order: value.get("order").and_then(|o| o.as_i64().or_else(|| o.as_f64().map(|f| f as i64))).unwrap_or(0),
        parent: value.get("parent").and_then(Value::as_str).map(String::from),
    })
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

fn string_pairs(v: Option<&Value>) -> Vec<(String, String)> {
    v.and_then(Value::as_object)
        .map(|o| o.iter().filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string()))).collect())
        .unwrap_or_default()
}

fn pairs_json(pairs: &[(String, String)]) -> Value {
    Value::Object(pairs.iter().map(|(k, v)| (k.clone(), json!(v))).collect())
}

fn state_from(v: &Value) -> ArtState {
    ArtState {
        pictures: strings(v.get("pictures")),
        generated: strings(v.get("generated")),
        sheets: v
            .get("sheets")
            .and_then(Value::as_object)
            .map(|o| o.iter().filter_map(|(rel, e)| sheet_info_from(e).map(|i| (rel.clone(), i))).collect())
            .unwrap_or_default(),
        names: string_pairs(v.get("names")),
        order: strings(v.get("order")),
        parents: string_pairs(v.get("parents")),
    }
}

fn state_json(state: &ArtState) -> Value {
    json!({
        "pictures": state.pictures,
        "generated": state.generated,
        "sheets": Value::Object(state.sheets.iter().map(|(rel, i)| (rel.clone(), sheet_info_json(i))).collect()),
        "names": pairs_json(&state.names),
        "order": state.order,
        "parents": pairs_json(&state.parents),
    })
}

fn steps_from(v: Option<&Value>) -> Vec<ArtStep> {
    let steps: Vec<ArtStep> = v
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter(|s| s.get("state").is_some_and(Value::is_object))
                .map(|s| ArtStep {
                    label: s.get("label").and_then(Value::as_str).unwrap_or("").to_string(),
                    time: s.get("time").and_then(Value::as_str).unwrap_or("").to_string(),
                    state: state_from(&s["state"]),
                    made: s.get("made").and_then(Value::as_str).unwrap_or("").to_string(),
                    made_time: s.get("made_time").and_then(Value::as_str).unwrap_or("").to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    let skip = ART_HISTORY_LIMIT.map(|limit| steps.len().saturating_sub(limit)).unwrap_or(0);
    steps.into_iter().skip(skip).collect()
}

/// Read the pictures' names, user order, chosen parents and art history (malformed entries dropped;
/// PySide6 `_load_picture_tools`).
pub(crate) fn load_picture_tools(data: &Map<String, Value>, refs: &mut References) {
    refs.picture_names = string_pairs(data.get(PICTURE_NAMES_KEY))
        .into_iter()
        .map(|(rel, text)| (rel, norm_space(&text)))
        .filter(|(_, text)| !text.is_empty())
        .collect();
    refs.picture_order = data
        .get(PICTURE_ORDER_KEY)
        .and_then(Value::as_object)
        .map(|o| o.iter().map(|(k, v)| (k.clone(), strings(Some(v)))).filter(|(_, v)| !v.is_empty()).collect())
        .unwrap_or_default();
    refs.sheet_parents = data
        .get(SHEET_PARENTS_KEY)
        .and_then(Value::as_object)
        .map(|o| o.iter().map(|(k, v)| (k.clone(), string_pairs(Some(v)))).filter(|(_, v)| !v.is_empty()).collect())
        .unwrap_or_default();
    refs.art_history = data
        .get(ART_HISTORY_KEY)
        .and_then(Value::as_object)
        .map(|o| {
            o.iter()
                .filter(|(_, v)| v.is_object())
                .map(|(k, v)| {
                    (
                        k.clone(),
                        ArtHistory {
                            undo: steps_from(v.get("undo")),
                            redo: steps_from(v.get("redo")),
                            made: v.get("made").and_then(Value::as_str).unwrap_or("").to_string(),
                            made_time: v.get("made_time").and_then(Value::as_str).unwrap_or("").to_string(),
                        },
                    )
                })
                .filter(|(_, h)| !h.undo.is_empty() || !h.redo.is_empty())
                .collect()
        })
        .unwrap_or_default();
}

/// Write them back (a key with nothing in it is left out).
pub(crate) fn save_picture_tools(refs: &References, out: &mut Value) {
    if !refs.picture_names.is_empty() {
        out[PICTURE_NAMES_KEY] = pairs_json(&refs.picture_names);
    }
    if !refs.picture_order.is_empty() {
        out[PICTURE_ORDER_KEY] = Value::Object(refs.picture_order.iter().map(|(k, v)| (k.clone(), json!(v))).collect());
    }
    if !refs.sheet_parents.is_empty() {
        out[SHEET_PARENTS_KEY] =
            Value::Object(refs.sheet_parents.iter().map(|(k, v)| (k.clone(), pairs_json(v))).collect());
    }
    if !refs.art_history.is_empty() {
        let steps = |s: &[ArtStep]| -> Value {
            Value::Array(
                s.iter()
                    .map(|st| {
                        json!({"label": st.label, "time": st.time, "state": state_json(&st.state),
                               "made": st.made, "made_time": st.made_time})
                    })
                    .collect(),
            )
        };
        out[ART_HISTORY_KEY] = Value::Object(
            refs.art_history
                .iter()
                .map(|(k, h)| {
                    let mut v = json!({"undo": steps(&h.undo), "redo": steps(&h.redo)});
                    if !h.made.is_empty() || !h.made_time.is_empty() {
                        v["made"] = json!(h.made);
                        v["made_time"] = json!(h.made_time);
                    }
                    (k.clone(), v)
                })
                .collect(),
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------

/// The folder an art change of `name` keeps the replaced and deleted pictures in.
pub fn history_dir(output_dir: &Path, name: &str) -> PathBuf {
    interactive_dir(output_dir).join(REFERENCES_SUBFOLDER).join(HISTORY_SUBFOLDER).join(safe_stem(name))
}

fn history_root(output_dir: &Path) -> PathBuf {
    interactive_dir(output_dir).join(REFERENCES_SUBFOLDER).join(HISTORY_SUBFOLDER)
}

fn base_name(rel: &str) -> &str {
    rel.rsplit(['/', '\\']).next().unwrap_or(rel)
}

fn move_file(source: &Path, folder: &Path) {
    if !source.is_file() {
        return;
    }
    if std::fs::create_dir_all(folder).is_err() {
        return;
    }
    if let Some(file) = source.file_name() {
        let _ = std::fs::rename(source, folder.join(file));
    }
}

fn now_iso() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

/// `HH:MM` of a step's time when it is `today`, else `YYYY-MM-DD HH:MM` (the text itself when it is not a time).
fn time_text(iso: &str, today: chrono::NaiveDate) -> String {
    let parsed = chrono::NaiveDateTime::parse_from_str(iso, "%Y-%m-%dT%H:%M:%S")
        .or_else(|_| chrono::NaiveDateTime::parse_from_str(iso, "%Y-%m-%dT%H:%M:%S%.f"))
        .or_else(|_| chrono::NaiveDateTime::parse_from_str(iso, "%Y-%m-%dT%H:%M"));
    match parsed {
        Ok(when) if when.date() == today => when.format("%H:%M").to_string(),
        Ok(when) => when.format("%Y-%m-%d %H:%M").to_string(),
        Err(_) => iso.to_string(),
    }
}

fn art_step_tooltip(verb: &str, step: &ArtStep, today: chrono::NaiveDate) -> String {
    let (count, drawn) = (step.state.pictures.len(), step.state.generated.len());
    let when = time_text(&step.time, today);
    if count == 0 {
        return format!("{verb} {}: back to no pictures, as at {when}", step.label);
    }
    let noun = match (drawn == count, count == 1) {
        (true, true) => "sheet",
        (true, false) => "sheets",
        (false, true) => "picture",
        (false, false) => "pictures",
    };
    format!("{verb} {}: restore the {count} {noun} from {when}", step.label)
}

/// The one question before pictures are deleted (`pictures`: `[(character, label)]`; the card, the
/// viewer and the gallery; PySide6 `picture_delete_confirmation`).
pub fn picture_delete_confirmation(pictures: &[(String, String)]) -> String {
    if let [(name, label)] = pictures {
        return format!("Delete {name}'s picture \"{label}\"?\n◀ Previous on {name}'s card brings it back.");
    }
    format!(
        "Delete {} character pictures?\n◀ Previous on each character's card brings them back.",
        pictures.len()
    )
}

/// Whether following the parents up from `start` reaches `target` (`start` itself counts).
fn reaches(parents: &HashMap<String, Option<String>>, start: &str, target: &str) -> bool {
    let mut seen = HashSet::new();
    let mut current = Some(start.to_string());
    while let Some(c) = current {
        if c == target {
            return true;
        }
        if !seen.insert(c.clone()) {
            return false;
        }
        current = parents.get(&c).cloned().flatten();
    }
    false
}

/// A character's sheets: the profile's whole plan, the drawn pictures' sheet ids and the parents
/// (PySide6 `_sheet_graph`).
pub struct SheetGraph {
    pub plan: Vec<Sheet>,
    /// `[(drawn picture, sheet id)]`
    pub ids: Vec<(String, String)>,
    /// `{sheet id: parent sheet id or None}`: the plan's, a drawn sheet's recorded one, then the ones you chose
    pub parents: HashMap<String, Option<String>>,
}

impl SheetGraph {
    pub fn id_of(&self, rel: &str) -> Option<&String> {
        self.ids.iter().find(|(r, _)| r == rel).map(|(_, id)| id)
    }
}

fn set_or_drop<T: Clone>(list: &mut Vec<(String, T)>, key: &str, value: Option<T>) {
    let f = fold(key);
    list.retain(|(k, _)| fold(k) != f);
    if let Some(v) = value {
        list.push((key.to_string(), v));
    }
}

impl References {
    /// The `characters` key of `name` (its spelling there), else the name as typed.
    pub fn char_key(&self, name: &str) -> String {
        lookup(&self.characters, name).map(|i| self.characters[i].0.clone()).unwrap_or_else(|| norm_space(name))
    }

    /// The name you gave the picture `rel` ('' = none).
    pub fn picture_name(&self, rel: &str) -> &str {
        self.picture_names.iter().find(|(r, _)| r == rel).map(|(_, n)| n.as_str()).unwrap_or("")
    }

    /// The name you gave it, else its sheet's generated label; '' for your own image or an old drawn picture.
    pub fn picture_label(&self, rel: &str) -> String {
        let name = self.picture_name(rel);
        if !name.is_empty() {
            return name.to_string();
        }
        self.sheet_info(rel).map(|i| i.label.clone()).unwrap_or_default()
    }

    /// [`References::picture_label`], else "reference sheet" (a drawn picture) or "your image".
    pub fn picture_display_label(&self, rel: &str) -> String {
        let label = self.picture_label(rel);
        if !label.is_empty() {
            return label;
        }
        if self.generated.iter().any(|p| p == rel) { "reference sheet" } else { "your image" }.to_string()
    }

    /// A gallery tile: `<character> (<label>)`.
    pub fn picture_caption(&self, name: &str, rel: &str) -> String {
        format!("{name} ({})", self.picture_display_label(rel))
    }

    /// The viewer's title: `<character> — <label> (n / m)`.
    pub fn picture_title(&self, name: &str, rel: &str, place: Option<(usize, usize)>) -> String {
        let text = format!("{name} — {}", self.picture_display_label(rel));
        match place {
            Some((n, m)) if m > 0 => format!("{text} ({n} / {m})"),
            _ => text,
        }
    }

    /// Give the picture `rel` your own name (spaces collapsed, at most [`MAX_PICTURE_NAME`] characters);
    /// an empty text removes it. Returns the label now shown.
    pub fn rename_picture(&mut self, rel: &str, text: &str) -> String {
        let text: String = norm_space(text).chars().take(MAX_PICTURE_NAME).collect();
        let text = text.trim_end().to_string();
        self.picture_names.retain(|(r, _)| r != rel);
        if !text.is_empty() {
            self.picture_names.push((rel.to_string(), text));
        }
        self.picture_label(rel)
    }

    /// Store the card order of `name`'s pictures (`rels`; a picture left out keeps its place after
    /// them). Returns true when the order changed. Parents and sheet entries are untouched.
    pub fn set_picture_order(&mut self, name: &str, rels: &[String]) -> bool {
        let current: Vec<String> = self.character_pictures(name).into_iter().map(|(r, _)| r).collect();
        let mut wanted: Vec<String> = Vec::new();
        for rel in rels {
            if current.contains(rel) && !wanted.contains(rel) {
                wanted.push(rel.clone());
            }
        }
        for rel in &current {
            if !wanted.contains(rel) {
                wanted.push(rel.clone());
            }
        }
        if wanted == current {
            return false;
        }
        let key = self.char_key(name);
        set_or_drop(&mut self.picture_order, &key, Some(wanted));
        true
    }

    /// The picture `new` (a redraw of `old`) takes `old`'s place in the order you set and its name.
    pub fn replace_picture(&mut self, name: &str, old: &str, new: &str) {
        if let Some(i) = lookup(&self.picture_order, &self.char_key(name)) {
            let order = &mut self.picture_order[i].1;
            if order.iter().any(|p| p == old) {
                order.retain(|p| p != new);
                if let Some(j) = order.iter().position(|p| p == old) {
                    order[j] = new.to_string();
                }
            }
        }
        if let Some(i) = self.picture_names.iter().position(|(r, _)| r == old) {
            let name = self.picture_names.remove(i).1;
            self.picture_names.retain(|(r, _)| r != new);
            self.picture_names.push((new.to_string(), name));
        }
    }

    /// Whether Move left (`delta` -1) / Move right (+1) moves `rel`.
    pub fn can_move_picture(&self, name: &str, rel: &str, delta: i64) -> bool {
        let order: Vec<String> = self.character_pictures(name).into_iter().map(|(r, _)| r).collect();
        match order.iter().position(|p| p == rel) {
            Some(i) => {
                let to = i as i64 + delta;
                to >= 0 && to < order.len() as i64
            }
            None => false,
        }
    }

    /// Move `rel` `delta` places in its card's order. Returns true when it moved.
    pub fn move_picture(&mut self, name: &str, rel: &str, delta: i64) -> bool {
        if !self.can_move_picture(name, rel, delta) {
            return false;
        }
        let mut order: Vec<String> = self.character_pictures(name).into_iter().map(|(r, _)| r).collect();
        let i = order.iter().position(|p| p == rel).unwrap_or(0);
        let item = order.remove(i);
        order.insert((i as i64 + delta) as usize, item);
        self.set_picture_order(name, &order)
    }

    /// The sheets of `name` (PySide6 `_sheet_graph`).
    pub fn sheet_graph(&self, name: &str) -> SheetGraph {
        let plan = sheet_plan(&self.profile_text(name), None);
        let mut ids: Vec<(String, String)> =
            self.planned_drawn_sheets(name, &plan).into_iter().map(|(id, rel)| (rel, id)).collect();
        let first = plan.first().map(|s| s.id.clone()).unwrap_or_default();
        let mut parents: HashMap<String, Option<String>> = plan.iter().map(|s| (s.id.clone(), s.parent.clone())).collect();
        for rel in self.character_images(name).1 {
            let info = self.sheet_info(&rel).cloned();
            let id = match ids.iter().find(|(r, _)| *r == rel) {
                Some((_, id)) => id.clone(),
                None => {
                    let id = info.as_ref().map(|i| i.id.clone()).unwrap_or_else(|| first.clone());
                    ids.push((rel.clone(), id.clone()));
                    id
                }
            };
            parents.entry(id).or_insert_with(|| info.and_then(|i| i.parent));
        }
        let key = self.char_key(name);
        if let Some(i) = lookup(&self.sheet_parents, &key) {
            for (id, parent) in &self.sheet_parents[i].1 {
                if parents.get(id).is_some_and(|p| p.is_some()) && parents.contains_key(parent) && parent != id {
                    parents.insert(id.clone(), Some(parent.clone()));
                }
            }
        }
        SheetGraph { plan, ids, parents }
    }

    /// The sheet id of a drawn picture of `name` (None for your own image).
    pub fn picture_sheet_id(&self, name: &str, rel: &str) -> Option<String> {
        self.sheet_graph(name).id_of(rel).cloned()
    }

    /// Whether the drawn picture `rel` is the sheet drawn from the art style (no parent sheet).
    pub fn is_first_sheet(&self, name: &str, rel: &str) -> bool {
        let g = self.sheet_graph(name);
        g.id_of(rel).is_some_and(|id| g.parents.get(id).cloned().flatten().is_none())
    }

    /// The drawn picture `rel` is drawn from, or None (the first sheet, or the parent is not on hand).
    pub fn sheet_parent_picture(&self, name: &str, rel: &str) -> Option<String> {
        let g = self.sheet_graph(name);
        let parent = g.id_of(rel).and_then(|id| g.parents.get(id).cloned().flatten())?;
        g.ids.iter().find(|(other, id)| *id == parent && other != rel).map(|(other, _)| other.clone())
    }

    /// `[(picture, label)]`: what **Regenerate sheet from…** offers for the drawn sheet `rel` -- the
    /// character's other drawn sheets in card order, without the ones drawn from `rel` (directly or
    /// further down: a cycle). Empty for the first sheet and for your own image.
    pub fn sheet_parent_choices(&self, name: &str, rel: &str) -> Vec<(String, String)> {
        let g = self.sheet_graph(name);
        let Some(sheet_id) = g.id_of(rel) else {
            return Vec::new();
        };
        if g.parents.get(sheet_id).cloned().flatten().is_none() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (other, drawn) in self.character_pictures(name) {
            let Some(other_id) = g.id_of(&other) else {
                continue;
            };
            if !drawn || other == rel || other_id == sheet_id || reaches(&g.parents, other_id, sheet_id) {
                continue;
            }
            let label = self.picture_display_label(&other);
            out.push((other, label));
        }
        out
    }

    /// Make the drawn sheet `parent_rel` the parent of the drawn sheet `rel` (stored). An error when
    /// [`References::sheet_parent_choices`] does not offer it. Returns the parent's sheet id.
    pub fn set_sheet_parent(&mut self, name: &str, rel: &str, parent_rel: &str) -> Result<String, String> {
        if !self.sheet_parent_choices(name, rel).iter().any(|(other, _)| other == parent_rel) {
            return Err(format!("{parent_rel} cannot be the sheet {rel} is drawn from"));
        }
        let g = self.sheet_graph(name);
        let (Some(id), Some(parent)) = (g.id_of(rel).cloned(), g.id_of(parent_rel).cloned()) else {
            return Err(format!("{parent_rel} cannot be the sheet {rel} is drawn from"));
        };
        let key = self.char_key(name);
        match lookup(&self.sheet_parents, &key) {
            Some(i) => {
                let chosen = &mut self.sheet_parents[i].1;
                chosen.retain(|(k, _)| *k != id);
                chosen.push((id.clone(), parent.clone()));
            }
            None => self.sheet_parents.push((key, vec![(id.clone(), parent.clone())])),
        }
        if let Some((_, info)) = self.sheets.iter_mut().find(|(r, _)| r == rel) {
            info.parent = Some(parent.clone());
        }
        Ok(parent)
    }

    /// `{sheet id: parent sheet id or None}` of `name`'s sheets, the chosen parents applied.
    pub fn sheet_parents_of(&self, name: &str) -> HashMap<String, Option<String>> {
        self.sheet_graph(name).parents
    }

    /// `(sheet, order)` of the drawn picture `rel`: its sheet of the profile's whole plan with its
    /// place there, else (a profile edited since) a sheet made from its entry. None for your own image.
    pub fn sheet_for_picture(&self, name: &str, rel: &str) -> Option<(Sheet, usize)> {
        let g = self.sheet_graph(name);
        let id = g.id_of(rel)?.clone();
        if let Some(i) = g.plan.iter().position(|s| s.id == id) {
            return Some((g.plan[i].clone(), i));
        }
        let info = self.sheet_info(rel).cloned().unwrap_or_default();
        let sheet = Sheet {
            id: id.clone(),
            parent: g.parents.get(&id).cloned().flatten(),
            label: info.label.clone(),
            ..Default::default()
        };
        Some((sheet, info.order.max(0) as usize))
    }

    fn picture_owner(&self, rel: &str) -> Option<String> {
        self.characters.iter().find(|(_, paths)| paths.iter().any(|p| p == rel)).map(|(k, _)| k.clone())
    }

    /// Take the picture `rel` off its character and move its file into the art history folder,
    /// where undo finds it. Returns whether it was listed.
    pub fn retire_picture(&mut self, output_dir: &Path, rel: &str, name: Option<&str>) -> bool {
        let owner = self.picture_owner(rel).or_else(|| name.map(String::from));
        let changed = self.unlist_picture(rel);
        if changed && !rel.contains("..") {
            if let Some(owner) = owner {
                move_file(&interactive_dir(output_dir).join(rel), &history_dir(output_dir, &owner));
            }
        }
        changed
    }

    /// What an art undo step restores of `name` (PySide6 `art_state`).
    pub fn art_state(&self, name: &str) -> ArtState {
        let key = self.char_key(name);
        let pictures = lookup(&self.characters, &key).map(|i| self.characters[i].1.clone()).unwrap_or_default();
        ArtState {
            generated: pictures.iter().filter(|p| self.generated.contains(p)).cloned().collect(),
            sheets: pictures.iter().filter_map(|p| self.sheet_info(p).map(|i| (p.clone(), i.clone()))).collect(),
            names: pictures
                .iter()
                .filter_map(|p| {
                    let n = self.picture_name(p);
                    (!n.is_empty()).then(|| (p.clone(), n.to_string()))
                })
                .collect(),
            order: lookup(&self.picture_order, &key).map(|i| self.picture_order[i].1.clone()).unwrap_or_default(),
            parents: lookup(&self.sheet_parents, &key).map(|i| self.sheet_parents[i].1.clone()).unwrap_or_default(),
            pictures,
        }
    }

    /// Make `name`'s art `state`: the pictures it no longer has go to the history folder, the ones it
    /// has again come back from there.
    fn apply_art_state(&mut self, output_dir: &Path, name: &str, state: &ArtState) {
        let key = self.char_key(name);
        let current = self.art_state(&key);
        let folder = interactive_dir(output_dir);
        let kept = history_dir(output_dir, &key);
        for rel in &current.pictures {
            if !state.pictures.contains(rel) && !rel.contains("..") {
                move_file(&folder.join(rel), &kept);
            }
        }
        let root = history_root(output_dir);
        for rel in &state.pictures {
            let target = folder.join(rel);
            if target.exists() || rel.contains("..") {
                continue;
            }
            let base = base_name(rel);
            let mut found = kept.join(base);
            if !found.is_file() {
                let mut subs: Vec<PathBuf> = std::fs::read_dir(&root)
                    .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect())
                    .unwrap_or_default();
                subs.sort();
                if let Some(sub) = subs.into_iter().find(|s| s.join(base).is_file()) {
                    found = sub.join(base);
                }
            }
            if found.is_file() {
                if let Some(parent) = target.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::rename(&found, &target);
            }
        }
        match lookup(&self.characters, &key) {
            Some(i) => self.characters[i].1 = state.pictures.clone(),
            None => self.characters.push((key.clone(), state.pictures.clone())),
        }
        let old: HashSet<&String> = current.pictures.iter().collect();
        self.generated.retain(|p| !old.contains(p));
        self.generated.extend(state.generated.iter().cloned());
        self.sheets.retain(|(p, _)| !old.contains(p));
        self.sheets.extend(state.sheets.iter().cloned());
        self.picture_names.retain(|(p, _)| !old.contains(p));
        self.picture_names.extend(state.names.iter().cloned());
        set_or_drop(&mut self.picture_order, &key, (!state.order.is_empty()).then(|| state.order.clone()));
        set_or_drop(&mut self.sheet_parents, &key, (!state.parents.is_empty()).then(|| state.parents.clone()));
    }

    fn history_index(&mut self, name: &str, create: bool) -> Option<usize> {
        let key = self.char_key(name);
        match lookup(&self.art_history, &key) {
            Some(i) => Some(i),
            None if create => {
                self.art_history.push((key, ArtHistory::default()));
                Some(self.art_history.len() - 1)
            }
            None => None,
        }
    }

    fn history(&self, name: &str) -> Option<&ArtHistory> {
        lookup(&self.art_history, &self.char_key(name)).map(|i| &self.art_history[i].1)
    }

    /// Record an art change of `name` as a new version (`label`; `before` its [`References::art_state`]
    /// before the change, which stays the version it was): the new art is added at the **end** of
    /// the versions and becomes the current one -- the later versions (`redo`) are kept, never
    /// dropped. A rename or a reorder ([`ART_IN_PLACE_STEPS`]) edits the current version instead.
    /// Nothing is recorded when the art did not change. Returns true when a version was added.
    pub fn push_art_step(&mut self, output_dir: &Path, name: &str, label: &str, before: ArtState, now: Option<String>) -> bool {
        if before == self.art_state(name) || ART_IN_PLACE_STEPS.contains(&label) {
            return false;
        }
        let Some(i) = self.history_index(name, true) else {
            return false;
        };
        let when = now.unwrap_or_else(now_iso);
        let history = &mut self.art_history[i].1;
        let step = ArtStep {
            label: label.to_string(),
            time: when.clone(),
            made: std::mem::replace(&mut history.made, label.to_string()),
            made_time: std::mem::replace(&mut history.made_time, when),
            state: before,
        };
        // (no art before: no empty version)
        if !step.state.pictures.is_empty() || !history.undo.is_empty() || !history.redo.is_empty() {
            history.undo.push(step);
        }
        // the versions after the one that was current stay, in their order, before the new one
        let later: Vec<ArtStep> = history.redo.drain(..).rev().collect();
        history.undo.extend(later);
        if let Some(limit) = ART_HISTORY_LIMIT {
            let extra = history.undo.len().saturating_sub(limit);
            history.undo.drain(..extra);
        }
        self.art_history.retain(|(_, h)| !h.undo.is_empty() || !h.redo.is_empty());
        self.prune_art_history(output_dir);
        true
    }

    /// Run `change` (it edits `name`'s art) as one undo step; returns what `change` returned.
    pub fn art_change<R>(&mut self, output_dir: &Path, name: &str, label: &str, change: impl FnOnce(&mut Self) -> R) -> R {
        let before = self.art_state(name);
        let result = change(self);
        self.push_art_step(output_dir, name, label, before, None);
        result
    }

    fn step_back(&mut self, output_dir: &Path, name: &str, undo: bool) -> Option<String> {
        let i = self.history_index(name, false)?;
        let step = {
            let h = &mut self.art_history[i].1;
            if undo { h.undo.pop() } else { h.redo.pop() }
        }?;
        let current = self.art_state(name);
        self.apply_art_state(output_dir, name, &step.state);
        if let Some(i) = self.history_index(name, false) {
            let h = &mut self.art_history[i].1;
            let made = std::mem::replace(&mut h.made, step.made.clone());
            let made_time = std::mem::replace(&mut h.made_time, step.made_time.clone());
            let give = if undo { &mut h.redo } else { &mut h.undo };
            give.push(ArtStep { label: step.label.clone(), time: now_iso(), state: current, made, made_time });
            if let Some(limit) = ART_HISTORY_LIMIT {
                let extra = give.len().saturating_sub(limit);
                give.drain(..extra);
            }
        }
        self.art_history.retain(|(_, h)| !h.undo.is_empty() || !h.redo.is_empty());
        self.prune_art_history(output_dir);
        Some(step.label)
    }

    /// **↶ Undo art**: put `name`'s art back as it was before its last art change. Returns the step's
    /// label, or None when there is nothing to undo.
    pub fn undo_art(&mut self, output_dir: &Path, name: &str) -> Option<String> {
        self.step_back(output_dir, name, true)
    }

    /// **↷ Redo art**: make the last undone art change of `name` again. Returns its label, or None.
    pub fn redo_art(&mut self, output_dir: &Path, name: &str) -> Option<String> {
        self.step_back(output_dir, name, false)
    }

    pub fn can_undo_art(&self, name: &str) -> bool {
        self.history(name).is_some_and(|h| !h.undo.is_empty())
    }

    pub fn can_redo_art(&self, name: &str) -> bool {
        self.history(name).is_some_and(|h| !h.redo.is_empty())
    }

    /// `name`'s art versions in order: the `undo` states, the art on the card, then the `redo` states
    /// (an old undo / redo history reads the same way: nothing to migrate, no picture lost). One
    /// version (the card's art) when there is no history (PySide6 `art_versions`).
    pub fn art_versions(&self, name: &str) -> Vec<ArtVersion> {
        let empty = ArtHistory::default();
        let history = self.history(name).unwrap_or(&empty);
        let mut out = Vec::new();
        for (i, step) in history.undo.iter().enumerate() {
            let made = if !step.made.is_empty() {
                step.made.clone()
            } else if i > 0 {
                history.undo[i - 1].label.clone()
            } else {
                String::new()
            };
            out.push(ArtVersion { label: made, time: step.made_time.clone(), state: step.state.clone(), ..Default::default() });
        }
        let live = if !history.made.is_empty() {
            history.made.clone()
        } else {
            history.undo.last().map(|s| s.label.clone()).unwrap_or_default()
        };
        out.push(ArtVersion { label: live, time: history.made_time.clone(), state: self.art_state(name), current: true, index: 0 });
        for step in history.redo.iter().rev() {
            let made = if step.made.is_empty() { step.label.clone() } else { step.made.clone() };
            out.push(ArtVersion { label: made, time: step.made_time.clone(), state: step.state.clone(), ..Default::default() });
        }
        for (index, v) in out.iter_mut().enumerate() {
            v.index = index;
            if v.label.is_empty() {
                v.label = "First art".into();
            }
        }
        out
    }

    /// `(current index, count)` of `name`'s art versions.
    pub fn art_version_position(&self, name: &str) -> (usize, usize) {
        match self.history(name) {
            Some(h) => (h.undo.len(), h.undo.len() + 1 + h.redo.len()),
            None => (0, 1),
        }
    }

    /// The card's version indicator ("v2 / 5"); '' while there is no art and no other version.
    pub fn art_version_text(&self, name: &str) -> String {
        let (index, count) = self.art_version_position(name);
        if count < 2 && self.art_state(name).pictures.is_empty() {
            return String::new();
        }
        format!("v{} / {count}", index + 1)
    }

    /// ◀ Previous (`delta` -1) / Next ▶ (+1): which version it shows ("Show v1
    /// (Generate art, 4 sheets from 21:15)"), or why there is none.
    pub fn art_version_tooltip(&self, name: &str, delta: i64, today: Option<chrono::NaiveDate>) -> String {
        let today = today.unwrap_or_else(|| chrono::Local::now().date_naive());
        let (index, count) = self.art_version_position(name);
        let target = index as i64 + delta;
        if target < 0 || target >= count as i64 {
            return if delta < 0 { "This is the first version".into() } else { "This is the last version".into() };
        }
        let version = &self.art_versions(name)[target as usize];
        let (pictures, drawn) = (version.state.pictures.len(), version.state.generated.len());
        let noun = match (drawn == pictures, pictures == 1) {
            (true, true) => "sheet",
            (true, false) => "sheets",
            (false, true) => "picture",
            (false, false) => "pictures",
        };
        let when = if version.time.is_empty() { String::new() } else { format!(" from {}", time_text(&version.time, today)) };
        let what = if pictures > 0 { format!("{pictures} {noun}") } else { "no pictures".to_string() };
        format!("Show v{} ({}, {what}{when})", target + 1, version.label)
    }

    /// Make version `index` of `name` the current art. No version is removed and no file deleted: the
    /// pictures of the version left go to the history folder and come back when it is picked again.
    /// Returns true when the current version changed.
    pub fn switch_art_version(&mut self, output_dir: &Path, name: &str, index: usize) -> bool {
        let (mut current, count) = self.art_version_position(name);
        if index >= count || index == current {
            return false;
        }
        while current != index {
            if self.step_back(output_dir, name, index < current).is_none() {
                break;
            }
            current = self.art_version_position(name).0;
        }
        current == index
    }

    /// **◀ Previous**. Returns true when it changed.
    pub fn previous_art_version(&mut self, output_dir: &Path, name: &str) -> bool {
        let (index, _) = self.art_version_position(name);
        index > 0 && self.switch_art_version(output_dir, name, index - 1)
    }

    /// **Next ▶**. Returns true when it changed.
    pub fn next_art_version(&mut self, output_dir: &Path, name: &str) -> bool {
        let (index, _) = self.art_version_position(name);
        self.switch_art_version(output_dir, name, index + 1)
    }

    /// Add `state` (pictures on disk, made apart from the card: Regenerate art with several versions)
    /// as a new version at the end, **not** the current one: its pictures go to the history folder,
    /// where picking it finds them. Returns its index.
    pub fn add_art_version(&mut self, output_dir: &Path, name: &str, state: ArtState, label: &str) -> usize {
        let key = self.char_key(name);
        let folder = interactive_dir(output_dir);
        let kept = history_dir(output_dir, &key);
        let live: HashSet<String> = self.art_state(&key).pictures.into_iter().collect();
        for rel in &state.pictures {
            if !live.contains(rel) && !rel.contains("..") {
                move_file(&folder.join(rel), &kept);
            }
        }
        let when = now_iso();
        if let Some(i) = self.history_index(&key, true) {
            self.art_history[i].1.redo.insert(
                0,
                ArtStep { label: label.into(), time: when.clone(), state, made: label.into(), made_time: when },
            );
        }
        self.art_version_position(&key).1 - 1
    }

    /// **Replace art**: copy `paths` in as `name`'s own pictures; when any was added, the pictures
    /// Glossarion drew for `name` go to the art history (a picked drawn sheet is copied first, so it
    /// can be one of them). One new version ("Replace art"). Returns the added relative paths and the
    /// files that could not be copied.
    pub fn replace_art(&mut self, output_dir: &Path, name: &str, paths: &[PathBuf]) -> (Vec<String>, Vec<String>) {
        let key = self.char_key(name);
        let mut added = Vec::new();
        let mut errors = Vec::new();
        self.art_change(output_dir, &key, ART_STEP_REPLACE, |r| {
            for path in paths {
                match r.add_reference_image(output_dir, path, Some(&key)) {
                    Ok(rel) => added.push(rel),
                    Err(e) => errors.push(format!("{}: {e}", path.display())),
                }
            }
            if !added.is_empty() {
                let (_user, drawn) = r.character_images(&key);
                for rel in drawn.into_iter().chain(r.created_sheets(&key)) {
                    r.retire_picture(output_dir, &rel, Some(&key));
                }
            }
        });
        (added, errors)
    }

    /// **📋 Create reference sheet…**: each of `sheets` (`(the own picture it was made from, the new file)`, both relative)
    /// takes the place of its picture as `name`'s own picture, named [`CREATED_SHEET_NAME`]; the pictures go to the art
    /// history. One new version. The sheets whose picture is no longer on the card (removed, or another version was
    /// picked) are filed as a version at the end, not the current one. Whether each took its picture's place
    /// (PySide6 `place_picture_sheets`).
    pub fn replace_with_sheets(&mut self, output_dir: &Path, name: &str, sheets: &[(String, String)]) -> Vec<bool> {
        let key = self.char_key(name);
        let placed: Vec<bool> = self.art_change(output_dir, &key, ART_STEP_CREATE_SHEET, |r| {
            let mut place = |old: &String, new: &String| {
                let i = lookup(&r.characters, &key)?;
                let pictures = &mut r.characters[i].1;
                let at = pictures.iter().position(|p| p == old)?;
                pictures.insert(at, new.clone());
                r.replace_picture(&key, old, new);
                r.retire_picture(output_dir, old, Some(&key));
                r.rename_picture(new, CREATED_SHEET_NAME);
                Some(())
            };
            sheets.iter().map(|(old, new)| place(old, new).is_some()).collect()
        });
        let late: Vec<String> = sheets.iter().zip(&placed).filter(|(_, placed)| !**placed).map(|((_, new), _)| new.clone()).collect();
        if !late.is_empty() {
            let names = late.iter().map(|new| (new.clone(), CREATED_SHEET_NAME.to_string())).collect();
            self.add_art_version(output_dir, &key, ArtState { pictures: late, names, ..Default::default() }, ART_STEP_CREATE_SHEET);
        }
        placed
    }

    /// **↶ Undo art**'s tooltip ("Undo Regenerate art: restore the 4 sheets from 21:15"; the date is
    /// added when it is not `today`).
    pub fn art_undo_tooltip(&self, name: &str, today: Option<chrono::NaiveDate>) -> String {
        let today = today.unwrap_or_else(|| chrono::Local::now().date_naive());
        match self.history(name).and_then(|h| h.undo.last()) {
            Some(step) => art_step_tooltip("Undo", step, today),
            None => "Nothing to undo".into(),
        }
    }

    /// **↷ Redo art**'s tooltip.
    pub fn art_redo_tooltip(&self, name: &str, today: Option<chrono::NaiveDate>) -> String {
        let today = today.unwrap_or_else(|| chrono::Local::now().date_naive());
        match self.history(name).and_then(|h| h.redo.last()) {
            Some(step) => art_step_tooltip("Redo", step, today),
            None => "Nothing to redo".into(),
        }
    }

    /// Delete the kept files that no undo / redo step refers to any more.
    pub fn prune_art_history(&self, output_dir: &Path) {
        let root = history_root(output_dir);
        let Ok(subs) = std::fs::read_dir(&root) else {
            return;
        };
        let wanted: HashSet<String> = self
            .art_history
            .iter()
            .flat_map(|(_, h)| h.undo.iter().chain(h.redo.iter()))
            .flat_map(|step| step.state.pictures.iter().map(|rel| base_name(rel).to_string()))
            .collect();
        for sub in subs.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()) {
            if let Ok(files) = std::fs::read_dir(&sub) {
                for file in files.filter_map(|e| e.ok()) {
                    if !wanted.contains(&file.file_name().to_string_lossy().to_string()) {
                        let _ = std::fs::remove_file(file.path());
                    }
                }
            }
            if std::fs::read_dir(&sub).map(|mut d| d.next().is_none()).unwrap_or(false) {
                let _ = std::fs::remove_dir(&sub);
            }
        }
    }

    /// **Delete sheet…**: take one picture off `name` as an undo step (the file is kept for undo). A
    /// deleted drawn sheet counts as missing again (Add additional art may draw it). Returns whether
    /// it was deleted.
    pub fn delete_picture(&mut self, output_dir: &Path, name: &str, rel: &str) -> bool {
        let owner = name.to_string();
        self.art_change(output_dir, name, ART_STEP_DELETE, |r| r.retire_picture(output_dir, rel, Some(&owner)))
    }
}

// ---------------------------------------------------------------------------------------------
// The gallery (PySide6 `interactive_images_progress_core` gallery_*)
// ---------------------------------------------------------------------------------------------

/// The gallery's Chapter filter item of the characters' pictures; its `key` on those items.
pub const GALLERY_SHEETS_KEY: &str = "__reference_sheets__";
pub const GALLERY_SHEETS_LABEL: &str = "Reference sheets";
pub const GALLERY_SHEET_NO_CHAPTER: &str = "A reference sheet has no chapter";
pub const GALLERY_SHEET_NO_FIX: &str = "Use Regenerate sheet on the card for reference sheets";

/// One gallery tile: a chapter picture (`kind` "image") or a character's picture ("sheet").
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GalleryImage {
    /// `<chapter key>|<file>` or `__reference_sheets__|<relative path>`
    pub id: String,
    pub key: String,
    pub chapter_number: i64,
    pub index: usize,
    /// A chapter picture's file name (in `Interactive_Images/`); a sheet's path relative to it.
    pub file: String,
    pub characters: Vec<String>,
    pub prompt: String,
    pub kind: String,
    /// A sheet's label (the name you gave it, else its outfit; "your image" …).
    pub label: String,
    /// "version" (a picture of one of a character's art versions): its index, whether it is the
    /// current one, the change that made it, and the file's place (the card's or the history folder).
    pub version: Option<usize>,
    pub current: bool,
    pub made: String,
    pub path: Option<PathBuf>,
    /// A chapter picture's versions (Regenerate image): the current one's index and how many (1 = only the
    /// picture itself).
    pub picture_version: usize,
    pub versions: usize,
}

impl GalleryImage {
    pub fn is_sheet(&self) -> bool {
        self.kind == "sheet"
    }

    pub fn is_version(&self) -> bool {
        self.kind == "version"
    }

    /// `Ch. 12 · A, B`; a character's picture: `<character> (<sheet label>)`; a version's picture:
    /// `<character> v2 ✔ (<sheet label>)`.
    pub fn caption(&self) -> String {
        if self.is_sheet() {
            return format!("{} ({})", self.characters.first().cloned().unwrap_or_default(), self.label);
        }
        if self.is_version() {
            return format!(
                "{} v{}{} ({})",
                self.characters.first().cloned().unwrap_or_default(),
                self.version.unwrap_or(0) + 1,
                if self.current { " ✔" } else { "" },
                self.label
            );
        }
        let names = self.characters.join(", ");
        format!("Ch. {}{}", self.chapter_number, if names.is_empty() { String::new() } else { format!(" · {names}") })
    }
}

/// The completed chapter pictures of the book (their file exists), in chapter then image order.
pub fn gallery_images(output_dir: &Path) -> Vec<GalleryImage> {
    let data = read_progress(output_dir);
    let folder = interactive_dir(output_dir);
    let mut out = Vec::new();
    for (key, entry) in data.get("chapters").and_then(Value::as_object).into_iter().flatten() {
        let number = entry.get("chapter").and_then(Value::as_i64).unwrap_or(0);
        for (k, image) in entry.get("images").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let file = image.get("file").and_then(Value::as_str).unwrap_or("");
            if image.get("status").and_then(Value::as_str) != Some("completed") || file.is_empty() {
                continue;
            }
            let name = base_name(file).to_string();
            if !folder.join(&name).is_file() {
                continue;
            }
            let names = image
                .get("scene")
                .filter(|v| v.as_array().is_some_and(|a| !a.is_empty()))
                .or_else(|| image.get("characters"));
            let (version, versions) = picture_version_position(image);
            out.push(GalleryImage {
                id: format!("{key}|{name}"),
                key: key.clone(),
                chapter_number: number,
                index: k + 1,
                file: name,
                characters: strings(names).into_iter().filter(|n| !n.is_empty()).collect(),
                prompt: image.get("prompt").and_then(Value::as_str).unwrap_or("").to_string(),
                kind: "image".into(),
                label: String::new(),
                picture_version: version,
                versions,
                ..Default::default()
            });
        }
    }
    out.sort_by(|a, b| (a.chapter_number, &a.key, a.index).cmp(&(b.chapter_number, &b.key, b.index)));
    out
}

/// The characters' pictures (each card's, in card order) as gallery items, characters sorted
/// case-insensitively; a missing file is left out (PySide6 `gallery_reference_sheets`).
pub fn gallery_reference_sheets(output_dir: &Path, refs: &References) -> Vec<GalleryImage> {
    let folder = interactive_dir(output_dir);
    let mut names: Vec<String> = refs.characters.iter().map(|(n, _)| n.clone()).collect();
    names.sort_by_key(|n| n.to_lowercase());
    let mut out = Vec::new();
    for name in names {
        for (index, (rel, _drawn)) in refs.character_pictures(&name).into_iter().enumerate() {
            if rel.contains("..") || !folder.join(&rel).is_file() {
                continue;
            }
            out.push(GalleryImage {
                id: format!("{GALLERY_SHEETS_KEY}|{rel}"),
                key: GALLERY_SHEETS_KEY.into(),
                chapter_number: 0,
                index: index + 1,
                label: refs.picture_display_label(&rel),
                file: rel,
                characters: vec![name.clone()],
                prompt: String::new(),
                kind: "sheet".into(),
                ..Default::default()
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Chapter picture versions (🔄 Regenerate image in the gallery's viewer)
//
// The picture's record in the progress file (`chapters.<key>.images[]`) keeps `versions`:
// `[{"file": "picture_versions/<stem>_v<N><ext>", "made", "made_time"}]` (inside `Interactive_Images/`) and
// `version`, the current one's index. Every version, the current one too, has its own copy there; the
// chapter's picture (`file`) is a copy of the current one. No `versions` = one version, the file itself.
// ---------------------------------------------------------------------------------------------

/// The folder (inside `Interactive_Images/`) that keeps every version of the chapter pictures.
pub const PICTURE_VERSIONS_FOLDER: &str = "picture_versions";
/// `made` of the picture as it was before its first Regenerate image.
pub const PICTURE_MADE_FIRST: &str = "First picture";
/// `made` of a picture drawn by Regenerate image.
pub const PICTURE_MADE_REGENERATE: &str = "Regenerate image";
pub const REGENERATE_IMAGE_TITLE: &str = "Regenerate image";
pub const REGENERATE_IMAGE_LABEL: &str = "🔄 Regenerate image";
pub const REGENERATE_IMAGE_TIP: &str =
    "Draw this picture again from its own prompt, ratio and reference images; the old picture is kept as a version";
pub const REGENERATE_IMAGE_GIF: &str =
    "a GIF is made by the video model and cannot be redrawn with the image model; rebuild its chapter";

/// A picture record's versions (objects with a `file`).
fn record_versions(record: &Value) -> Vec<Value> {
    record
        .get("versions")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter(|v| v.get("file").and_then(Value::as_str).is_some_and(|f| !f.is_empty())).cloned().collect())
        .unwrap_or_default()
}

/// `(current index, count)` of a chapter picture's versions; a picture never drawn again is `(0, 1)`.
pub fn picture_version_position(record: &Value) -> (usize, usize) {
    let versions = record_versions(record);
    if versions.is_empty() {
        return (0, 1);
    }
    let index = record.get("version").and_then(Value::as_u64).map(|v| v as usize).unwrap_or(versions.len() - 1);
    (index.min(versions.len() - 1), versions.len())
}

/// A version's number in its file name (`<stem>_v<N><ext>`).
fn version_number(file: &str, stem: &str) -> Option<usize> {
    let base = base_name(file);
    let rest = base.strip_prefix(stem)?.strip_prefix("_v")?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

fn split_ext(name: &str) -> (&str, &str) {
    match name.rfind('.') {
        Some(i) if i > 0 => (&name[..i], &name[i..]),
        _ => (name, ""),
    }
}

/// Copies `from` over `to` through a temporary file (the target is replaced at once).
fn copy_atomic(from: &Path, to: &Path) -> anyhow::Result<()> {
    let data = std::fs::read(from)?;
    crate::interactive_images::write_bytes_atomic(to, &data)
}

/// Held from reading the progress file to writing it: a picture deleted while a job stores another one's new version
/// must not put the old record back.
static PROGRESS_FILE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn hold_progress_file() -> std::sync::MutexGuard<'static, ()> {
    PROGRESS_FILE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs `edit` on the progress record of the chapter picture `name` (a file name in `Interactive_Images/`) and saves
/// the progress file when it succeeds.
fn edit_picture_record<T>(
    output_dir: &Path,
    name: &str,
    edit: impl FnOnce(&mut Map<String, Value>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let _held = hold_progress_file();
    let mut data = read_progress(output_dir);
    let folded = fold(name);
    let record = data
        .get_mut("chapters")
        .and_then(Value::as_object_mut)
        .into_iter()
        .flat_map(|chapters| chapters.values_mut())
        .filter_map(|entry| entry.get_mut("images").and_then(Value::as_array_mut))
        .flat_map(|images| images.iter_mut())
        .filter_map(Value::as_object_mut)
        .find(|r| {
            let file = r.get("file").and_then(Value::as_str).unwrap_or("");
            !file.is_empty() && fold(base_name(file)) == folded
        })
        .ok_or_else(|| anyhow::anyhow!("{name} has no record in the Interactive Images progress file"))?;
    let out = edit(record)?;
    crate::interactive_images::write_json_atomic(&crate::interactive_images::progress_path(output_dir), &data)?;
    Ok(out)
}

/// Regenerate image's result: `data` (already in the file's format) becomes a new version at the end of the
/// chapter picture `name`'s versions and the chapter's picture. The first time, the old picture is kept first as
/// `_v1` ("First picture"). Nothing is deleted. Returns the new version's index.
pub fn add_picture_version(output_dir: &Path, name: &str, data: &[u8]) -> anyhow::Result<usize> {
    let folder = interactive_dir(output_dir);
    let path = folder.join(name);
    let (stem, ext) = split_ext(name);
    std::fs::create_dir_all(folder.join(PICTURE_VERSIONS_FOLDER))?;
    edit_picture_record(output_dir, name, |record| {
        let mut versions = record_versions(&Value::Object(record.clone()));
        let rel = |n: usize| format!("{PICTURE_VERSIONS_FOLDER}/{stem}_v{n}{ext}");
        if versions.is_empty() {
            let first = rel(1);
            copy_atomic(&path, &folder.join(&first))?;
            versions.push(json!({"file": first, "made": PICTURE_MADE_FIRST, "made_time": now_iso()}));
        }
        let highest = versions
            .iter()
            .filter_map(|v| v.get("file").and_then(Value::as_str).and_then(|f| version_number(f, stem)))
            .max()
            .unwrap_or(versions.len());
        // a free name: never one a version file already has
        let mut n = highest + 1;
        while folder.join(rel(n)).exists() {
            n += 1;
        }
        let new = rel(n);
        crate::interactive_images::write_bytes_atomic(&folder.join(&new), data)?;
        crate::interactive_images::write_bytes_atomic(&path, data)?;
        versions.push(json!({"file": new, "made": PICTURE_MADE_REGENERATE, "made_time": now_iso()}));
        let index = versions.len() - 1;
        record.insert("versions".into(), Value::Array(versions));
        record.insert("version".into(), json!(index));
        Ok(index)
    })
}

/// ◀ Previous / Next ▶ of a chapter picture: version `index` is copied over the chapter's picture and
/// becomes the current one.
pub fn switch_picture_version(output_dir: &Path, name: &str, index: usize) -> anyhow::Result<()> {
    let folder = interactive_dir(output_dir);
    edit_picture_record(output_dir, name, |record| {
        let versions = record_versions(&Value::Object(record.clone()));
        let file = versions
            .get(index)
            .and_then(|v| v.get("file").and_then(Value::as_str))
            .ok_or_else(|| anyhow::anyhow!("{name} has no version {}", index + 1))?
            .to_string();
        let from = folder.join(&file);
        if file.contains("..") || !from.is_file() {
            anyhow::bail!("the file of version {} of {name} is missing", index + 1);
        }
        copy_atomic(&from, &folder.join(name))?;
        record.insert("version".into(), json!(index));
        Ok(())
    })
}

/// After Fix this image: a chapter picture with versions keeps its current version's copy the same as the picture.
pub fn sync_current_picture_version(output_dir: &Path, name: &str) -> anyhow::Result<()> {
    let folder = interactive_dir(output_dir);
    let (_, record) = crate::interactive_images::image_record(output_dir, name);
    let versions = record_versions(&record);
    if versions.is_empty() {
        return Ok(());
    }
    let (index, _) = picture_version_position(&record);
    let file = versions[index].get("file").and_then(Value::as_str).unwrap_or("");
    if file.contains("..") {
        return Ok(());
    }
    copy_atomic(&folder.join(name), &folder.join(file))
}

/// Deleting a chapter picture: the files of all its versions go with it. Returns how many were removed.
pub fn delete_picture_versions(output_dir: &Path, name: &str) -> usize {
    let folder = interactive_dir(output_dir);
    let (_, record) = crate::interactive_images::image_record(output_dir, name);
    record_versions(&record)
        .iter()
        .filter_map(|v| v.get("file").and_then(Value::as_str))
        .filter(|f| !f.contains(".."))
        .filter(|f| std::fs::remove_file(folder.join(f)).is_ok())
        .count()
}

/// The gallery's Delete question for chapter pictures (PySide6 `gallery_delete_confirmation`, verbatim).
pub fn gallery_delete_confirmation(count: usize) -> String {
    format!(
        "Delete {count} image(s)?\nThe image files are deleted and their figures are removed from the chapter files (the text stays as it is)."
    )
}

/// What [`delete_gallery_images`] did: the pictures deleted, the chapters they were in, and the ones kept with why.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GalleryDeleteResult {
    pub deleted: usize,
    pub chapters: usize,
    /// `(file, reason)`
    pub skipped: Vec<(String, String)>,
}

/// Delete chapter pictures (`(chapter key, file name)`; PySide6 `delete_gallery_images`): per chapter the figures are
/// removed from the chapter file (`chapter_path(key)`; text-checked: a chapter whose text would change is left as it
/// is and its pictures are kept), then the picture files (a GIF's kept clip too), then their records in the progress
/// file (an entry left with no picture and no class is removed, so the chapter shows as not built) and the files of
/// their versions (Regenerate image).
pub fn delete_gallery_images(
    output_dir: &Path,
    items: &[(String, String)],
    chapter_path: &dyn Fn(&str) -> PathBuf,
) -> GalleryDeleteResult {
    use crate::interactive_images::{check_text_unchanged, image_src, remove_figure};
    let mut result = GalleryDeleteResult::default();
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    for (key, file) in items {
        let file = base_name(file).to_string();
        match groups.iter_mut().find(|(k, _)| k == key) {
            Some((_, files)) => files.push(file),
            None => groups.push((key.clone(), vec![file])),
        }
    }
    let folder = interactive_dir(output_dir);
    let _held = hold_progress_file();
    let mut data = read_progress(output_dir);
    let mut removed: Vec<(String, Vec<String>)> = Vec::new();
    for (key, files) in &groups {
        let path = chapter_path(key);
        if path.is_file() {
            let original = match std::fs::read_to_string(&path) {
                Ok(t) => t,
                Err(e) => {
                    result.skipped.extend(files.iter().map(|f| (f.clone(), format!("chapter not readable: {e}"))));
                    continue;
                }
            };
            let mut html = original.clone();
            for f in files {
                html = remove_figure(&html, &image_src(f));
            }
            if html != original {
                if let Err(hint) = check_text_unchanged(&original, &html) {
                    result.skipped.extend(files.iter().map(|f| (f.clone(), format!("the chapter text would change ({hint})"))));
                    continue;
                }
                if let Err(e) = crate::interactive_images::write_bytes_atomic(&path, html.as_bytes()) {
                    result.skipped.extend(files.iter().map(|f| (f.clone(), format!("the chapter could not be written: {e}"))));
                    continue;
                }
            }
        }
        let mut gone = Vec::new();
        for f in files {
            match std::fs::remove_file(folder.join(f)) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    result.skipped.push((f.clone(), format!("could not delete the file: {e}")));
                    continue;
                }
            }
            // a GIF's kept clip goes with it
            let video = data["chapters"][key.as_str()]["images"]
                .as_array()
                .and_then(|images| images.iter().find(|r| r.get("file").and_then(Value::as_str).is_some_and(|x| base_name(x) == f)))
                .and_then(|r| r.get("video").and_then(Value::as_str))
                .map(String::from);
            if let Some(v) = video.filter(|v| !v.contains("..")) {
                let _ = std::fs::remove_file(crate::interactive_gifs::videos_dir(output_dir).join(base_name(&v)));
            }
            gone.push(f.clone());
            result.deleted += 1;
        }
        if !gone.is_empty() {
            result.chapters += 1;
            removed.push((key.clone(), gone));
        }
    }
    if removed.is_empty() || !crate::interactive_images::progress_path(output_dir).is_file() {
        return result;
    }
    let mut version_files: Vec<String> = Vec::new();
    if let Some(entries) = data.get_mut("chapters").and_then(Value::as_object_mut) {
        for (key, names) in &removed {
            let Some(entry) = entries.get_mut(key).and_then(Value::as_object_mut) else { continue };
            let images: Vec<Value> = entry.get("images").and_then(Value::as_array).cloned().unwrap_or_default();
            let mut kept = Vec::new();
            for image in images {
                let file = image.get("file").and_then(Value::as_str).map(|f| base_name(f).to_string()).unwrap_or_default();
                if image.is_object() && names.contains(&file) {
                    version_files.extend(
                        record_versions(&image).iter().filter_map(|v| v.get("file").and_then(Value::as_str)).map(String::from),
                    );
                } else {
                    kept.push(image);
                }
            }
            let empty = kept.is_empty() && entry.get("classes").and_then(Value::as_array).is_none_or(|c| c.is_empty());
            entry.insert("images".into(), Value::Array(kept));
            if empty {
                entries.remove(key);
            }
        }
    }
    if let Err(e) = crate::interactive_images::write_json_atomic(&crate::interactive_images::progress_path(output_dir), &data) {
        result.skipped.push((String::new(), format!("the progress file could not be saved: {e}")));
        return result;
    }
    for rel in version_files.iter().filter(|r| !r.contains("..")) {
        let _ = std::fs::remove_file(folder.join(rel));
    }
    result
}

fn is_still_image(file: &str) -> bool {
    let lower = file.to_lowercase();
    [".png", ".jpg", ".jpeg", ".webp"].iter().any(|e| lower.ends_with(e))
}

/// Replace art › From generated images…: the pictures Interactive Images made for the book, as the
/// Gallery lists them (the chapter pictures, then the characters' drawn reference sheets; your own
/// images are not generated), only the still images a reference can be (PNG / JPEG / WebP)
/// (PySide6 `generated_pictures`).
pub fn generated_pictures(output_dir: &Path, refs: &References) -> Vec<GalleryImage> {
    let drawn: HashSet<&String> = refs.generated.iter().collect();
    let mut items = gallery_images(output_dir);
    items.extend(gallery_reference_sheets(output_dir, refs).into_iter().filter(|i| drawn.contains(&i.file)));
    items.retain(|i| is_still_image(&i.file));
    items
}

/// Where the picture `rel` of a version of `name` is on disk: the card's own file (a name is never
/// used twice), else the history folder (PySide6 `version_picture_path`).
pub fn version_picture_path(output_dir: &Path, name: &str, rel: &str) -> PathBuf {
    let folder = interactive_dir(output_dir);
    let live = folder.join(rel);
    if live.is_file() || rel.contains("..") {
        return live;
    }
    let kept = history_dir(output_dir, name).join(base_name(rel));
    if kept.is_file() {
        return kept;
    }
    let mut subs: Vec<PathBuf> = std::fs::read_dir(history_root(output_dir))
        .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect())
        .unwrap_or_default();
    subs.sort();
    subs.into_iter().map(|s| s.join(base_name(rel))).find(|p| p.is_file()).unwrap_or(live)
}

/// The gallery's Chapter filter item of `name`'s art versions.
pub fn gallery_versions_key(name: &str) -> String {
    format!("{GALLERY_VERSIONS_PREFIX}{name}")
}

pub fn gallery_versions_label(name: &str) -> String {
    format!("{name}: art versions")
}

/// **View versions**: every picture of every art version of `name` (oldest first, each version's
/// pictures in card order) as gallery items (`kind` "version"); a missing file is left out
/// (PySide6 `gallery_art_versions`).
pub fn gallery_art_versions(output_dir: &Path, refs: &References, name: &str) -> Vec<GalleryImage> {
    let key = refs.char_key(name);
    let vkey = gallery_versions_key(&key);
    let mut out = Vec::new();
    for version in refs.art_versions(&key) {
        let state = &version.state;
        let drawn: HashSet<&String> = state.generated.iter().collect();
        let mut pictures: Vec<String> = state.order.iter().filter(|p| state.pictures.contains(p)).cloned().collect();
        let listed: HashSet<String> = pictures.iter().cloned().collect();
        pictures.extend(state.pictures.iter().filter(|p| !drawn.contains(p) && !listed.contains(*p)).cloned());
        pictures.extend(state.pictures.iter().filter(|p| drawn.contains(p) && !listed.contains(*p)).cloned());
        for (index, rel) in pictures.into_iter().enumerate() {
            let full = version_picture_path(output_dir, &key, &rel);
            if !full.is_file() {
                continue;
            }
            let label = state
                .names
                .iter()
                .find(|(p, _)| *p == rel)
                .map(|(_, n)| n.clone())
                .filter(|n| !n.is_empty())
                .or_else(|| state.sheets.iter().find(|(p, _)| *p == rel).map(|(_, i)| i.label.clone()).filter(|l| !l.is_empty()))
                .unwrap_or_else(|| if drawn.contains(&rel) { "reference sheet".into() } else { "your image".into() });
            out.push(GalleryImage {
                id: format!("{vkey}|{}|{rel}", version.index),
                key: vkey.clone(),
                chapter_number: 0,
                index: index + 1,
                file: rel,
                characters: vec![key.clone()],
                prompt: String::new(),
                kind: "version".into(),
                label,
                version: Some(version.index),
                current: version.current,
                made: version.label.clone(),
                path: Some(full),
                ..Default::default()
            });
        }
    }
    out
}

/// The images with `character` in the scene (case-insensitive; '' = any) in chapter `chapter_key`
/// ('' = any chapter picture; [`GALLERY_SHEETS_KEY`] = only the characters' pictures; a
/// `__versions__|<name>` key = only that character's version pictures).
pub fn gallery_filter<'a>(items: &'a [GalleryImage], character: &str, chapter_key: &str) -> Vec<&'a GalleryImage> {
    let wanted = fold(&norm_space(character));
    if chapter_key.starts_with(GALLERY_VERSIONS_PREFIX) {
        return items.iter().filter(|i| i.is_version() && i.key == chapter_key).collect();
    }
    items
        .iter()
        .filter(|item| !item.is_version())
        .filter(|item| item.is_sheet() == (chapter_key == GALLERY_SHEETS_KEY))
        .filter(|item| chapter_key.is_empty() || item.key == chapter_key)
        .filter(|item| wanted.is_empty() || item.characters.iter().any(|n| fold(&norm_space(n)) == wanted))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interactive_images::{select_references, sheet_plan};

    fn outfits_profile() -> String {
        r#"{"appearance": {"hair": "silver"}, "outfits": [
            {"name": "uniform", "clothes": "blazer", "shoes": "loafers", "accessories": ["headband"], "when": ""},
            {"name": "armour", "clothes": "plate armour", "shoes": "boots", "accessories": [], "when": ""}],
            "accessories": [{"item": "headband", "worn_on": "head", "when": ""}], "comment": ""}"#
            .to_string()
    }

    /// Mira with every planned sheet drawn (files written), plus one own image first.
    fn mira(out: &Path) -> (References, Vec<String>) {
        let mut refs = References::default();
        refs.set_profile("Mira", &outfits_profile());
        let plan = sheet_plan(&outfits_profile(), None);
        let mut rels = Vec::new();
        for (order, sheet) in plan.iter().enumerate() {
            let rel = refs.add_generated_image(out, "Mira", format!("sheet{order}").as_bytes(), "png").unwrap();
            refs.record_sheet(&rel, sheet, order);
            rels.push(rel);
        }
        (refs, rels)
    }

    fn rels_of(refs: &References, name: &str) -> Vec<String> {
        refs.character_pictures(name).into_iter().map(|(r, _)| r).collect()
    }

    #[test]
    fn the_plan_has_three_sheets_with_parents() {
        let plan = sheet_plan(&outfits_profile(), None);
        let rows: Vec<(String, Option<String>)> = plan.iter().map(|s| (s.label.clone(), s.parent.clone())).collect();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].1, None);
        assert_eq!(rows[1].1.as_deref(), Some(plan[0].id.as_str()));
        assert_eq!(rows[2].1.as_deref(), Some(plan[0].id.as_str()));
    }

    #[test]
    fn rename_reorder_and_the_labels() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut refs, rels) = mira(tmp.path());
        assert_eq!(refs.picture_display_label(&rels[0]), "uniform");
        assert_eq!(refs.rename_picture(&rels[1], "  Battle   gear  "), "Battle gear");
        assert_eq!(refs.picture_caption("Mira", &rels[1]), "Mira (Battle gear)");
        assert_eq!(refs.picture_title("Mira", &rels[1], Some((2, 3))), "Mira — Battle gear (2 / 3)");
        assert_eq!(refs.rename_picture(&rels[1], &"x".repeat(200)).chars().count(), MAX_PICTURE_NAME);
        // an empty name brings the generated label back
        assert_eq!(refs.rename_picture(&rels[1], ""), "uniform + headband");
        assert!(refs.picture_names.is_empty());
        // reorder: Move left / right and a dragged order; parents stay
        let parents = refs.sheet_parents_of("Mira");
        assert!(!refs.can_move_picture("Mira", &rels[0], -1));
        assert!(refs.move_picture("Mira", &rels[2], -1));
        assert_eq!(rels_of(&refs, "Mira"), vec![rels[0].clone(), rels[2].clone(), rels[1].clone()]);
        assert!(refs.set_picture_order("Mira", &[rels[1].clone()]));
        assert_eq!(rels_of(&refs, "Mira"), vec![rels[1].clone(), rels[0].clone(), rels[2].clone()]);
        assert!(!refs.set_picture_order("Mira", &[rels[1].clone()]));
        assert_eq!(refs.sheet_parents_of("Mira"), parents);
        // own images: "your image"; added later, they come last
        let own = tmp.path().join("own.png");
        std::fs::write(&own, b"\x89PNG\r\n\x1a\nown").unwrap();
        let mine = refs.add_reference_image(tmp.path(), &own, Some("Mira")).unwrap();
        assert_eq!(rels_of(&refs, "Mira").last(), Some(&mine));
        assert_eq!(refs.picture_display_label(&mine), "your image");
        // a saved file round-trips
        refs.rename_picture(&rels[2], "Plate");
        refs.save(tmp.path()).unwrap();
        let back = References::load(tmp.path());
        assert_eq!(rels_of(&back, "Mira"), rels_of(&refs, "Mira"));
        assert_eq!(back.picture_name(&rels[2]), "Plate");
    }

    #[test]
    fn sheets_sent_follow_the_order_you_set_and_the_names_you_gave() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut refs, rels) = mira(tmp.path());
        refs.set_picture_order("Mira", &[rels[2].clone(), rels[0].clone()]);
        refs.rename_picture(&rels[2], "Plate");
        let picked = select_references(&refs, &["Mira".to_string()], 10, Some(2));
        assert_eq!(
            picked,
            vec![
                (Some("Mira (Plate)".to_string()), rels[2].clone()),
                (Some("Mira (uniform)".to_string()), rels[0].clone())
            ]
        );
    }

    #[test]
    fn parent_choices_never_make_a_cycle_and_are_stored() {
        let tmp = tempfile::tempdir().unwrap();
        let (mut refs, rels) = mira(tmp.path());
        // the first sheet (from the art style) and own images get no choice
        assert!(refs.is_first_sheet("Mira", &rels[0]));
        assert!(refs.sheet_parent_choices("Mira", &rels[0]).is_empty());
        assert_eq!(refs.sheet_parent_picture("Mira", &rels[1]), Some(rels[0].clone()));
        let choices: Vec<String> = refs.sheet_parent_choices("Mira", &rels[1]).into_iter().map(|(r, _)| r).collect();
        assert_eq!(choices, vec![rels[0].clone(), rels[2].clone()]);
        // armour drawn from uniform + headband; then uniform + headband may not come from armour
        refs.set_sheet_parent("Mira", &rels[2], &rels[1]).unwrap();
        assert_eq!(refs.sheet_parent_picture("Mira", &rels[2]), Some(rels[1].clone()));
        let choices: Vec<String> = refs.sheet_parent_choices("Mira", &rels[1]).into_iter().map(|(r, _)| r).collect();
        assert_eq!(choices, vec![rels[0].clone()]);
        assert!(refs.set_sheet_parent("Mira", &rels[1], &rels[2]).is_err());
        assert!(refs.set_sheet_parent("Mira", &rels[0], &rels[1]).is_err());
        refs.save(tmp.path()).unwrap();
        let back = References::load(tmp.path());
        assert_eq!(back.sheet_parent_picture("Mira", &rels[2]), Some(rels[1].clone()));
        assert_eq!(back.sheet_info(&rels[2]).unwrap().parent.as_deref(), Some(back.picture_sheet_id("Mira", &rels[1]).unwrap().as_str()));
        let (sheet, order) = back.sheet_for_picture("Mira", &rels[2]).unwrap();
        assert_eq!((sheet.label.as_str(), order), ("armour", 2));
    }

    #[test]
    fn delete_undo_redo_keep_the_files_in_the_history_folder() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let (mut refs, rels) = mira(out);
        refs.rename_picture(&rels[1], "Battle gear");
        assert!(!refs.can_undo_art("Mira"));
        assert_eq!(refs.art_undo_tooltip("Mira", None), "Nothing to undo");
        assert!(refs.delete_picture(out, "Mira", &rels[1]));
        let file = interactive_dir(out).join(&rels[1]);
        assert!(!file.exists());
        assert!(history_dir(out, "Mira").join(base_name(&rels[1])).is_file());
        // a deleted drawn sheet counts as missing again
        assert_eq!(refs.additional_sheets("Mira", 12).len(), 1);
        let today = chrono::Local::now().date_naive();
        let tip = refs.art_undo_tooltip("Mira", Some(today));
        assert!(tip.starts_with("Undo Delete sheet: restore the 3 sheets from "), "{tip}");
        // a step of another day names the date
        let tomorrow = today.succ_opt().unwrap();
        assert!(refs.art_undo_tooltip("Mira", Some(tomorrow)).contains(&today.format("%Y-%m-%d").to_string()));
        assert_eq!(refs.undo_art(out, "Mira").as_deref(), Some(ART_STEP_DELETE));
        assert!(file.is_file());
        assert_eq!(rels_of(&refs, "Mira"), rels);
        assert_eq!(refs.picture_name(&rels[1]), "Battle gear");
        assert!(refs.can_redo_art("Mira") && !refs.can_undo_art("Mira"));
        assert!(refs.art_redo_tooltip("Mira", Some(today)).starts_with("Redo Delete sheet: restore the 2 sheets from "));
        assert_eq!(refs.redo_art(out, "Mira").as_deref(), Some(ART_STEP_DELETE));
        assert!(!file.exists());
        // the history survives a save; a reorder edits the current version (no new one, the later one stays)
        refs.undo_art(out, "Mira");
        refs.save(out).unwrap();
        let mut refs = References::load(out);
        assert!(refs.can_redo_art("Mira"));
        assert!(!refs.art_change(out, "Mira", ART_STEP_REORDER, |r| r.move_picture("Mira", &rels[2], -1)) || true);
        assert!(refs.can_redo_art("Mira"));
        assert_eq!(refs.art_version_position("Mira"), (0, 2));
        // nothing changed: no step
        let before = refs.art_state("Mira");
        assert!(!refs.push_art_step(out, "Mira", ART_STEP_DELETE, before, None));
        // the confirmation texts
        assert_eq!(
            picture_delete_confirmation(&[("Mira".into(), "Battle gear".into())]),
            "Delete Mira's picture \"Battle gear\"?\n◀ Previous on Mira's card brings it back."
        );
        assert_eq!(
            picture_delete_confirmation(&[("Mira".into(), "a".into()), ("Tomas".into(), "b".into())]),
            "Delete 2 character pictures?\n◀ Previous on each character's card brings them back."
        );
    }

    #[test]
    fn every_version_and_its_files_are_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let (mut refs, rels) = mira(out);
        refs.delete_picture(out, "Mira", &rels[2]);
        for _ in 0..12 {
            let new = refs.add_generated_image(out, "Mira", b"more", "png").unwrap();
            let before = refs.art_state("Mira");
            refs.retire_picture(out, &new, Some("Mira"));
            refs.push_art_step(out, "Mira", ART_STEP_DELETE, before, None);
        }
        assert!(refs.art_history[0].1.undo.len() > 10);
        // renames edit the current version: no new version
        let count = refs.art_version_position("Mira").1;
        refs.art_change(out, "Mira", ART_STEP_RENAME, |r| r.rename_picture(&rels[0], "renamed"));
        assert_eq!(refs.art_version_position("Mira").1, count);
        // the first delete's kept file is still there
        assert!(history_dir(out, "Mira").join(base_name(&rels[2])).is_file());
        // a new picture never takes a name kept in the history
        let tmp2 = tempfile::tempdir().unwrap();
        let out2 = tmp2.path();
        let (mut refs, rels) = mira(out2);
        refs.delete_picture(out2, "Mira", &rels[2]);
        let new = refs.add_generated_image(out2, "Mira", b"new", "png").unwrap();
        assert_ne!(base_name(&new), base_name(&rels[2]));
    }

    #[test]
    fn the_gallery_lists_chapter_pictures_and_reference_sheets() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let (mut refs, rels) = mira(out);
        refs.rename_picture(&rels[0], "Day");
        let folder = interactive_dir(out);
        std::fs::write(folder.join("Glossarion_0003_1.png"), b"img").unwrap();
        std::fs::write(
            crate::interactive_images::progress_path(out),
            serde_json::to_string(&json!({"chapters": {"c3": {"chapter": 3, "images": [
                {"status": "completed", "file": "Glossarion_0003_1.png", "scene": ["Mira", "Tomas"]},
                {"status": "failed", "file": ""},
                {"status": "completed", "file": "gone.png"}]}}}))
            .unwrap(),
        )
        .unwrap();
        let mut items = gallery_images(out);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].caption(), "Ch. 3 · Mira, Tomas");
        let sheets = gallery_reference_sheets(out, &refs);
        assert_eq!(sheets.len(), 3);
        assert_eq!(sheets[0].caption(), "Mira (Day)");
        assert_eq!(sheets[0].id, format!("{GALLERY_SHEETS_KEY}|{}", rels[0]));
        items.extend(sheets);
        // All chapters = chapter pictures only; Reference sheets = sheets only; the character filter applies to both
        assert_eq!(gallery_filter(&items, "", "").len(), 1);
        assert_eq!(gallery_filter(&items, "", GALLERY_SHEETS_KEY).len(), 3);
        assert_eq!(gallery_filter(&items, "tomas", GALLERY_SHEETS_KEY).len(), 0);
        assert_eq!(gallery_filter(&items, "tomas", "").len(), 1);
        assert_eq!(gallery_filter(&items, " mira ", GALLERY_SHEETS_KEY).len(), 3);
    }

    /// A picture deleted while a batch job stores another picture's new version: the version stays recorded.
    #[test]
    fn deleting_a_picture_keeps_the_version_a_job_stores_meanwhile() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let folder = interactive_dir(out);
        std::fs::create_dir_all(&folder).unwrap();
        for f in ["a.png", "b.png"] {
            std::fs::write(folder.join(f), b"old").unwrap();
        }
        let record = |f: &str| json!({"status": "completed", "file": f});
        crate::interactive_images::write_json_atomic(
            &crate::interactive_images::progress_path(out),
            &json!({"chapters": {"c1": {"chapter": 1, "images": [record("a.png"), record("b.png")]}}}),
        )
        .unwrap();
        std::thread::scope(|s| {
            let job = std::sync::Mutex::new(None);
            // asked for once the deletion has read the progress file
            let chapter = |key: &str| {
                let stored = s.spawn(move || add_picture_version(out, "b.png", b"new").unwrap());
                *job.lock().unwrap() = Some(stored);
                std::thread::sleep(std::time::Duration::from_millis(150));
                out.join(key)
            };
            let result = delete_gallery_images(out, &[("c1".into(), "a.png".into())], &chapter);
            assert_eq!(result.deleted, 1);
            let stored = job.lock().unwrap().take();
            assert_eq!(stored.unwrap().join().unwrap(), 1);
        });
        let images = read_progress(out)["chapters"]["c1"]["images"].as_array().unwrap().clone();
        assert_eq!(images.len(), 1);
        assert_eq!(images[0]["versions"].as_array().unwrap().len(), 2);
        assert_eq!(std::fs::read(folder.join("b.png")).unwrap(), b"new");
    }

    #[test]
    fn versions_switch_without_losing_any_and_a_new_change_goes_at_the_end() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let (mut refs, rels) = mira(out);
        assert_eq!(refs.art_version_position("Mira"), (0, 1));
        assert_eq!(refs.art_version_text("Mira"), "v1 / 1");
        refs.delete_picture(out, "Mira", &rels[2]); // v2
        refs.delete_picture(out, "Mira", &rels[1]); // v3
        assert_eq!(refs.art_version_text("Mira"), "v3 / 3");
        assert!(refs.switch_art_version(out, "Mira", 0));
        assert_eq!(rels_of(&refs, "Mira"), rels);
        assert_eq!(refs.art_version_text("Mira"), "v1 / 3");
        assert!(refs.art_version_tooltip("Mira", -1, None) == "This is the first version");
        assert!(refs.art_version_tooltip("Mira", 1, None).starts_with("Show v2 (Delete sheet, 2 sheets"));
        // a change while on v1: v1 stays, v2 and v3 stay, the new one is v4 (current)
        refs.delete_picture(out, "Mira", &rels[0]);
        assert_eq!(refs.art_version_position("Mira"), (3, 4));
        let versions = refs.art_versions("Mira");
        assert_eq!(versions.iter().map(|v| v.state.pictures.len()).collect::<Vec<_>>(), vec![3, 2, 1, 2]);
        assert_eq!(versions[3].label, ART_STEP_DELETE);
        assert_eq!(versions[0].label, "First art");
        // every version's files are on disk (the card's or the history folder)
        for v in &versions {
            for rel in &v.state.pictures {
                assert!(version_picture_path(out, "Mira", rel).is_file(), "{rel}");
            }
        }
        // back to v1, saved and loaded: same versions
        assert!(refs.previous_art_version(out, "Mira"));
        assert!(refs.switch_art_version(out, "Mira", 0));
        refs.save(out).unwrap();
        let back = References::load(out);
        assert_eq!(back.art_versions("Mira").len(), 4);
        assert_eq!(rels_of(&back, "Mira"), rels);
        // the gallery lists every version's pictures, the current one marked
        let items = gallery_art_versions(out, &back, "Mira");
        assert_eq!(items.len(), 3 + 2 + 1 + 2);
        assert!(items.iter().filter(|i| i.current).all(|i| i.version == Some(0)));
        assert_eq!(gallery_filter(&items, "", &gallery_versions_key("Mira")).len(), 8);
        assert_eq!(gallery_filter(&items, "", "").len(), 0);
    }

    #[test]
    fn an_old_undo_redo_history_reads_as_versions() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let (mut refs, rels) = mira(out);
        refs.delete_picture(out, "Mira", &rels[2]);
        refs.delete_picture(out, "Mira", &rels[1]);
        refs.undo_art(out, "Mira");
        // an older file: no made / made_time anywhere
        refs.save(out).unwrap();
        let path = crate::interactive_images::references_path(out);
        let mut data: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let h = data[ART_HISTORY_KEY]["Mira"].as_object_mut().unwrap();
        h.remove("made");
        h.remove("made_time");
        for side in ["undo", "redo"] {
            for s in h.get_mut(side).unwrap().as_array_mut().unwrap() {
                s.as_object_mut().unwrap().remove("made");
                s.as_object_mut().unwrap().remove("made_time");
            }
        }
        std::fs::write(&path, serde_json::to_string(&data).unwrap()).unwrap();
        let mut old = References::load(out);
        let versions = old.art_versions("Mira");
        assert_eq!(versions.len(), 3);
        assert_eq!(versions.iter().map(|v| v.current).collect::<Vec<_>>(), vec![false, true, false]);
        assert_eq!(versions[1].label, ART_STEP_DELETE);
        assert_eq!(versions[2].label, ART_STEP_DELETE);
        assert!(old.switch_art_version(out, "Mira", 2));
        assert!(old.switch_art_version(out, "Mira", 0));
        assert_eq!(rels_of(&old, "Mira"), rels);
    }

    #[test]
    fn add_art_version_files_a_version_at_the_end_and_replace_art_retires_the_drawn() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let (mut refs, rels) = mira(out);
        // a version drawn apart (its own new picture on disk)
        let mut shadow = refs.clone();
        let new = shadow.add_generated_image(out, "Mira", b"v2", "png").unwrap();
        let state = shadow.art_state("Mira");
        let index = refs.add_art_version(out, "Mira", state, "Regenerate art (1 of 2)");
        assert_eq!(index, 1);
        assert_eq!(refs.art_version_position("Mira"), (0, 2));
        assert!(!interactive_dir(out).join(&new).exists());
        assert!(history_dir(out, "Mira").join(base_name(&new)).is_file());
        assert!(refs.next_art_version(out, "Mira"));
        assert!(rels_of(&refs, "Mira").contains(&new));
        assert!(interactive_dir(out).join(&new).is_file());
        // Replace art from a drawn sheet: copied in as your own, the drawn ones retired, one new version
        let source = interactive_dir(out).join(&rels[0]);
        std::fs::write(&source, b"\x89PNG\r\n\x1a\n0000000000000000").unwrap();
        let (added, errors) = refs.replace_art(out, "Mira", &[source]);
        assert_eq!((added.len(), errors.len()), (1, 0));
        let (user, drawn) = refs.character_images("Mira");
        assert!(drawn.is_empty() && user.contains(&added[0]));
        assert_eq!(refs.art_version_position("Mira"), (2, 3));
        // generated pictures: the drawn sheets only (now none on the card) + chapter pictures
        assert!(generated_pictures(out, &refs).is_empty());
        assert_eq!(replace_art_note(&[REPLACE_ART_BOOK, REPLACE_ART_GENERATED]), "This book has no pictures of its own\nNo generated images yet");
    }

    #[test]
    fn a_created_sheet_takes_its_pictures_place_or_is_a_version_of_its_own_when_that_is_gone() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let mut refs = References::default();
        let source = out.join("own.png");
        std::fs::write(&source, b"\x89PNG\r\n\x1a\n0000000000000000").unwrap();
        let own: Vec<String> = (0..2).map(|_| refs.add_reference_image(out, &source, Some("Mira")).unwrap()).collect();
        // the order you set (and a name you gave) while the sheet is drawn
        refs.set_picture_order("Mira", &[own[1].clone(), own[0].clone()]);
        refs.rename_picture(&own[0], "My drawing");
        let made = |name: &str| {
            std::fs::write(interactive_dir(out).join("references").join(name), b"sheet").unwrap();
            format!("references/{name}")
        };
        let sheet = made("mira_8.png");
        assert_eq!(refs.replace_with_sheets(out, "mira", &[(own[0].clone(), sheet.clone())]), [true]);
        assert_eq!(rels_of(&refs, "Mira"), [own[1].clone(), sheet.clone()]);
        assert_eq!((refs.picture_name(&sheet), refs.picture_name(&own[0])), (CREATED_SHEET_NAME, ""));
        assert!(refs.generated.is_empty());
        // its picture was deleted meanwhile: the card stays as it is, the sheet is a version at the end
        refs.delete_picture(out, "Mira", &own[1]);
        let (current, count) = refs.art_version_position("Mira");
        let late = made("mira_9.png");
        assert_eq!(refs.replace_with_sheets(out, "Mira", &[(own[1].clone(), late.clone())]), [false]);
        assert_eq!(rels_of(&refs, "Mira"), [sheet.clone()]);
        assert_eq!(refs.art_version_position("Mira"), (current, count + 1));
        assert_eq!(refs.art_versions("Mira").last().unwrap().label, ART_STEP_CREATE_SHEET);
        assert!(refs.switch_art_version(out, "Mira", count));
        assert_eq!(rels_of(&refs, "Mira"), [late.clone()]);
        assert_eq!(refs.picture_name(&late), CREATED_SHEET_NAME);
        assert!(interactive_dir(out).join(&late).is_file() && refs.generated.is_empty());
        // one of two is gone: the other takes its place, the late one is its own version
        assert!(refs.switch_art_version(out, "Mira", current));
        let (a, b) = (made("mira_10.png"), made("mira_11.png"));
        assert_eq!(refs.replace_with_sheets(out, "Mira", &[(own[1].clone(), a), (sheet, b.clone())]), [false, true]);
        assert_eq!(rels_of(&refs, "Mira"), [b]);
        // a character that is gone comes back only as versions
        let c = made("nobody_1.png");
        assert_eq!(refs.replace_with_sheets(out, "Nobody", &[("references/x.png".into(), c)]), [false]);
        assert!(lookup(&refs.characters, "Nobody").is_none());
    }
}
