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
/// `{character: {"undo": [step], "redo": [step]}}`; a step is `{label, time, state}`.
pub const ART_HISTORY_KEY: &str = "art_history";
/// The art steps kept per character (an older one, and the files only it kept, are removed).
pub const ART_HISTORY_LIMIT: usize = 10;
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

/// One art undo / redo step: its label ("Regenerate art"), when (ISO, seconds) and the art before it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArtStep {
    pub label: String,
    pub time: String,
    pub state: ArtState,
}

/// A character's undo and redo steps (oldest first).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ArtHistory {
    pub undo: Vec<ArtStep>,
    pub redo: Vec<ArtStep>,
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
                })
                .collect()
        })
        .unwrap_or_default();
    let skip = steps.len().saturating_sub(ART_HISTORY_LIMIT);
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
                .map(|(k, v)| (k.clone(), ArtHistory { undo: steps_from(v.get("undo")), redo: steps_from(v.get("redo")) }))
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
            Value::Array(s.iter().map(|st| json!({"label": st.label, "time": st.time, "state": state_json(&st.state)})).collect())
        };
        out[ART_HISTORY_KEY] = Value::Object(
            refs.art_history.iter().map(|(k, h)| (k.clone(), json!({"undo": steps(&h.undo), "redo": steps(&h.redo)}))).collect(),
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
        return format!("Delete {name}'s picture \"{label}\"?\n↶ Undo art on {name}'s card brings it back.");
    }
    format!(
        "Delete {} character pictures?\n↶ Undo art on each character's card brings them back.",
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

    /// Record an art change of `name` as one undo step (`label`; `before` its [`References::art_state`]
    /// before the change): the redo steps go, at most [`ART_HISTORY_LIMIT`] steps stay, and the kept
    /// files nothing refers to any more are deleted. Nothing is recorded when the art did not change.
    pub fn push_art_step(&mut self, output_dir: &Path, name: &str, label: &str, before: ArtState, now: Option<String>) -> bool {
        if before == self.art_state(name) {
            return false;
        }
        let Some(i) = self.history_index(name, true) else {
            return false;
        };
        let history = &mut self.art_history[i].1;
        history.undo.push(ArtStep { label: label.to_string(), time: now.unwrap_or_else(now_iso), state: before });
        let extra = history.undo.len().saturating_sub(ART_HISTORY_LIMIT);
        history.undo.drain(..extra);
        history.redo.clear();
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
            let give = if undo { &mut h.redo } else { &mut h.undo };
            give.push(ArtStep { label: step.label.clone(), time: now_iso(), state: current });
            let extra = give.len().saturating_sub(ART_HISTORY_LIMIT);
            give.drain(..extra);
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
}

impl GalleryImage {
    pub fn is_sheet(&self) -> bool {
        self.kind == "sheet"
    }

    /// `Ch. 12 · A, B`; a character's picture: `<character> (<sheet label>)`.
    pub fn caption(&self) -> String {
        if self.is_sheet() {
            return format!("{} ({})", self.characters.first().cloned().unwrap_or_default(), self.label);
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
            });
        }
    }
    out
}

/// The images with `character` in the scene (case-insensitive; '' = any) in chapter `chapter_key`
/// ('' = any chapter picture; [`GALLERY_SHEETS_KEY`] = only the characters' pictures).
pub fn gallery_filter<'a>(items: &'a [GalleryImage], character: &str, chapter_key: &str) -> Vec<&'a GalleryImage> {
    let wanted = fold(&norm_space(character));
    items
        .iter()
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
        // the history survives a save; a new change clears redo
        refs.undo_art(out, "Mira");
        refs.save(out).unwrap();
        let mut refs = References::load(out);
        assert!(refs.can_redo_art("Mira"));
        refs.art_change(out, "Mira", ART_STEP_REORDER, |r| r.move_picture("Mira", &rels[2], -1));
        assert!(!refs.can_redo_art("Mira"));
        // nothing changed: no step
        let before = refs.art_state("Mira");
        assert!(!refs.push_art_step(out, "Mira", ART_STEP_RENAME, before, None));
        // the confirmation texts
        assert_eq!(
            picture_delete_confirmation(&[("Mira".into(), "Battle gear".into())]),
            "Delete Mira's picture \"Battle gear\"?\n↶ Undo art on Mira's card brings it back."
        );
        assert_eq!(
            picture_delete_confirmation(&[("Mira".into(), "a".into()), ("Tomas".into(), "b".into())]),
            "Delete 2 character pictures?\n↶ Undo art on each character's card brings them back."
        );
    }

    #[test]
    fn ten_steps_are_kept_and_the_files_only_older_ones_kept_are_pruned() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let (mut refs, rels) = mira(out);
        refs.delete_picture(out, "Mira", &rels[2]);
        for k in 0..ART_HISTORY_LIMIT {
            refs.art_change(out, "Mira", ART_STEP_RENAME, |r| r.rename_picture(&rels[0], &format!("name {k}")));
        }
        assert_eq!(refs.art_history[0].1.undo.len(), ART_HISTORY_LIMIT);
        // the delete step fell off: its kept file went
        assert!(!history_dir(out, "Mira").join(base_name(&rels[2])).exists());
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
}
