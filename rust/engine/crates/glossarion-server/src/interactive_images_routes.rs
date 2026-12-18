//! The Interactive Images editors (PySide6 `interactive_images_dialogs.py`): the character
//! references (profiles, the user's own pictures, the art-style pictures, the book's own picture
//! for the art style), the prompt texts and the interactive styles (CSS presets).
//!
//! Everything here reads and writes the same files and settings the run uses
//! (`Interactive_Images/references.json`, `interactive_images_*_prompt`,
//! `interactive_css_user_presets`), so an edit takes effect on the next run.

use crate::{err_resp, AppState};
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use glossarion_translator::interactive_css as css;
use glossarion_translator::interactive_images as ii;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// `<file size>-<change time>` of a picture ('' when it cannot be read): the folded card's picture
/// URL carries it, so the webview keeps the picture until the file changes.
fn picture_version(path: &Path) -> String {
    let Ok(meta) = std::fs::metadata(path) else {
        return String::new();
    };
    let changed = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}-{changed}", meta.len())
}

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/interactive-images/references", post(references_route))
        .route("/api/interactive-images/references/edit", post(references_edit_route))
        .route("/api/interactive-images/additional-art", post(additional_art_route))
        .route("/api/interactive-images/picture", get(picture_route))
        .route("/api/interactive-images/prompts", get(prompts_route))
        .route("/api/interactive-images/placeholders", get(placeholders_route))
        .route("/api/interactive-images/styles", get(styles_route))
        .route("/api/interactive-images/styles/save", post(styles_save_route))
        .route("/api/interactive-images/styles/delete", post(styles_delete_route))
        .route("/api/interactive-images/styles/generate", post(styles_generate_route))
        .route("/api/interactive-images/styles/preview", post(styles_preview_route))
}

/// The prompt texts the editor offers: `(setting key, label, built-in text, placeholders)`.
/// The texts are PySide6's (`prompt_defaults.py`), verbatim; the run reads the same keys.
pub(crate) fn prompt_fields() -> Vec<(&'static str, &'static str, String, &'static [&'static str])> {
    vec![
        (
            "interactive_images_planner_prompt",
            "Planner prompt",
            ii::DEFAULT_PLANNER_PROMPT.to_string(),
            &["images_per_chapter", "character_names", "priority_characters", "image_subjects", "css_classes", "chapter_title", "paragraphs"],
        ),
        (
            "interactive_images_image_system_prompt",
            "Image system prompt",
            ii::DEFAULT_IMAGE_SYSTEM_PROMPT.to_string(),
            &[],
        ),
        (
            "interactive_images_image_prompt",
            "Image prompt",
            ii::DEFAULT_IMAGE_PROMPT.to_string(),
            &["scene_prompt", "characters", "art_style", "glossary_entries", "character_profiles", "reference_list"],
        ),
        (
            "interactive_images_profile_prompt",
            "Character profile prompt",
            ii::DEFAULT_PROFILE_PROMPT.to_string(),
            &["character_name", "glossary_entry", "gender", "passages"],
        ),
        (
            "interactive_images_reference_prompt",
            "Reference picture prompt",
            ii::DEFAULT_REFERENCE_PROMPT.to_string(),
            &["art_style", "character_name", "glossary_entry", "character_profile", "sheet_outfit", "reference_list"],
        ),
        (
            // PySide6's "Other sheets" tab: a character's other outfits and accessories, each drawn
            // from an earlier sheet (the only image attached)
            "interactive_images_reference_variant_prompt",
            "Other reference sheets prompt",
            ii::DEFAULT_REFERENCE_VARIANT_PROMPT.to_string(),
            &["art_style", "character_name", "glossary_entry", "character_profile", "sheet_outfit", "reference_list"],
        ),
        (
            "interactive_images_css_prompt",
            "Style (CSS) prompt",
            css::default_css_prompt().to_string(),
            &["user_request", "css_classes"],
        ),
        (
            "interactive_images_gif_prompt",
            "GIF prompt (video model)",
            ii::DEFAULT_GIF_PROMPT.to_string(),
            &["duration", "art_style", "scene_prompt", "characters", "reference_list"],
        ),
    ]
}

fn book_output(st: &AppState, folder: &str) -> Result<(PathBuf, PathBuf), String> {
    let book = st.db.get_book(folder).ok().flatten().ok_or_else(|| "Book not found".to_string())?;
    if book.output_folder.trim().is_empty() {
        return Err("This book has no output folder yet".into());
    }
    Ok((PathBuf::from(book.output_folder), PathBuf::from(book.source_path)))
}

/// A path inside `Interactive_Images/` (no `..`, not absolute).
fn safe_rel(rel: &str) -> Option<PathBuf> {
    let p = Path::new(rel);
    if rel.trim().is_empty() || p.is_absolute() || p.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
        return None;
    }
    Some(p.to_path_buf())
}

/// The book's glossary rows as the run sees them (same-character links folded in).
fn book_entries(st: &AppState, folder: &str, out: &Path, cfg: &Map<String, Value>) -> Vec<ii::GEntry> {
    let Some(book) = st.db.get_book(folder).ok().flatten() else {
        return Vec::new();
    };
    let entries: Vec<ii::GEntry> = st.glossary.list(&book.id).unwrap_or_default().iter().map(ii::GEntry::from_term).collect();
    ii::merge_linked_entries(entries, ii::load_relations_tracker(cfg, out).as_ref())
}

fn references_json(
    out: &Path,
    source: &Path,
    refs: &ii::References,
    cfg: &Map<String, Value>,
    entries: &[ii::GEntry],
) -> Value {
    let s = ii::Settings::from_map(cfg);
    // one index for every card and every Pick characters row: a glossary pass per name froze the
    // editor on a book with a thousand entries
    let index = ii::SpellingIndex::new(entries);
    let listed: HashSet<String> = refs.characters.iter().map(|(c, _)| c.to_lowercase()).collect();
    let characters: Vec<Value> = refs
        .characters
        .iter()
        .map(|(name, _)| (name.clone(), true))
        .chain(
            refs.profiles
                .iter()
                .filter(|(n, _)| !listed.contains(&n.to_lowercase()))
                .map(|(n, _)| (n.clone(), false)),
        )
        .map(|(name, _)| {
            let (user, drawn) = refs.character_images(&name);
            let profile = refs.profile(&name);
            // the folded card's picture: the first of your own, else the first drawn one; its
            // version (file size and change time) lets the webview cache it until the file changes
            let thumb = user.first().or(drawn.first()).cloned();
            let thumb_version = thumb.as_deref().map(|rel| picture_version(&ii::interactive_dir(out).join(rel)));
            json!({
                "name": name,
                "gender": index.gender(&name),
                "thumb": thumb,
                "thumb_version": thumb_version,
                "profile": profile.map(|p| p.text.clone()).unwrap_or_default(),
                "profile_source": profile.map(|p| p.source.clone()).unwrap_or_default(),
                "profile_updated": profile.map(|p| p.updated.clone()).unwrap_or_default(),
                "user_images": user,
                // the reference sheet each drawn picture is ("" = not a sheet, a picture drawn before them)
                "drawn_sheets": drawn.iter().map(|rel| refs.sheet_info(rel).map(|i| i.label.clone()).unwrap_or_default()).collect::<Vec<_>>(),
                "drawn_images": drawn,
                // Add additional art: shown with drawn art; the sheets it would draw for each
                // Reference sheets per character value (index 0 = 1 sheet), so the card follows
                // the setting as it is changed
                "has_drawn_art": refs.has_drawn_art(&name),
                "additional_sheets": (1..=ii::MAX_REFERENCE_SHEETS as usize).map(|cap| refs.additional_sheets(&name, cap).len()).collect::<Vec<_>>(),
                // the card's Priority slider (0 = none, 5 = most important)
                "priority": refs.character_priority(&name),
                "narrator": refs.is_narrator(&name),
                // the card's "no appearance given" (PySide6 profile_state_text)
                "appearance_unspecified": ii::appearance_unspecified(&profile.map(|p| p.text.clone()).unwrap_or_default()),
                // the card's glossary text (PySide6 character_entry_text: a line per linked name)
                "entry": index.entry_text(&name, &s),
            })
        })
        .collect();
    let books: Vec<String> = ii::book_images(out, Some(source))
        .iter()
        .map(|p| p.strip_prefix(out).unwrap_or(p.as_path()).to_string_lossy().replace('\\', "/"))
        .collect();
    let style_book = ii::book_style_image(out, refs, Some(source))
        .map(|p| p.strip_prefix(out).unwrap_or(p.as_path()).to_string_lossy().replace('\\', "/"));
    // Pick characters (PySide6 / Flet): every glossary entry of any type, ticked when it gets a
    // profile and art now (the pick, or the filter and Max characters)
    // and the glossary gender of each (PySide6 entry_genders: '' = unknown)
    let ticked: HashSet<String> = ii::selected_glossary_reference_characters(entries, &s, refs).into_iter().collect();
    let pool: Vec<Value> = ii::pick_pool(entries)
        .into_iter()
        .map(|(name, kind)| {
            let checked = ticked.contains(&name);
            let gender = index.gender(&name);
            json!({"name": name, "kind": kind, "ticked": checked, "gender": gender})
        })
        .collect();
    json!({
        "pick": {
            "pool": pool,
            "picked": refs.picked.is_some(),
            "state": ii::pick_state_text(entries, &s, refs),
        },
        "characters": characters,
        "narrator": refs.narrator_name(),
        "style": refs.style,
        "book_images": books,
        "style_book": style_book,
        "style_reference": s.style_reference,
        "style_reference_label": ii::style_reference_label(&s.style_reference),
        "style_reference_options": ii::STYLE_REFERENCE_OPTIONS.iter().map(|(v, l)| json!({"value": v, "label": l})).collect::<Vec<_>>(),
        "style_reference_hint": ii::STYLE_REFERENCE_HINT,
    })
}

async fn references_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (out, source) = book_output(&st2, &folder)?;
        let refs = ii::References::load(&out);
        let cfg = st2.config.get_all().unwrap_or_default();
        let entries = book_entries(&st2, &folder, &out, &cfg);
        Ok(references_json(&out, &source, &refs, &cfg, &entries))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "References failed"),
    }
}

/// One edit of `references.json` (`action`: set_profile, add_image, remove_image, add_character,
/// remove_character, set_style_book, set_pick, clear_pick, set_narrator, set_priority). Answers with the references after the edit.
async fn references_edit_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let (out, source) = book_output(&st2, &text("folder"))?;
        let mut refs = ii::References::load(&out);
        let cfg = st2.config.get_all().unwrap_or_default();
        let entries = book_entries(&st2, &text("folder"), &out, &cfg);
        let name = text("name");
        let character = (!name.trim().is_empty()).then(|| name.trim().to_string());
        match text("action").as_str() {
            "set_profile" => {
                let who = character.ok_or("A character name is needed")?;
                refs.set_profile_from(&who, &text("text"), "edited");
            }
            "add_image" => {
                let path = PathBuf::from(text("path"));
                refs.add_reference_image(&out, &path, character.as_deref()).map_err(|e| e.to_string())?;
            }
            "remove_image" => {
                let rel = text("rel");
                safe_rel(&rel).ok_or("Invalid picture")?;
                refs.remove_reference_image(&out, &rel);
            }
            "add_character" => {
                let who = character.ok_or("A character name is needed")?;
                if !refs.add_character(&who) {
                    return Err(format!("{who} is already listed"));
                }
            }
            "remove_character" => {
                let who = character.ok_or("A character name is needed")?;
                refs.remove_character(&out, &who);
            }
            "set_style_book" => {
                let rel = text("rel");
                let rel_path = safe_rel(&rel).ok_or("Invalid picture")?;
                let full = out.join(rel_path);
                if !ii::book_images(&out, Some(&source)).iter().any(|p| *p == full) {
                    return Err("That picture is not one of the book's own pictures".into());
                }
                ii::set_book_style_image(&out, &mut refs, &full);
            }
            "set_pick" => {
                // the Pick characters list saved: the ticked names, plus earlier picks no longer in the glossary
                let ticked: Vec<String> = body
                    .get("names")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
                    .unwrap_or_default();
                refs.picked = Some(ii::updated_pick(&entries, &refs, &ticked));
            }
            "clear_pick" => refs.picked = None,
            // a card's Narrator ("I") box: this character tells the story (the others' boxes
            // clear); no name clears it
            "set_narrator" => refs.set_narrator(character.as_deref()),
            // a card's Priority slider: 0 removes it, at most 5
            "set_priority" => {
                let who = character.ok_or("A character name is needed")?;
                let value = body.get("value").and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))).unwrap_or(0);
                refs.set_character_priority(&who, value);
            }
            other => return Err(format!("Unknown action '{other}'")),
        }
        refs.save(&out).map_err(|e| e.to_string())?;
        Ok(references_json(&out, &source, &refs, &cfg, &entries))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "References edit failed"),
    }
}

/// A card's **Add additional art** (`folder`, `name`): starts the job that draws the planned
/// reference sheets the character has not got yet. Answers with the job; its progress, the Stop
/// (`/api/jobs/stop`) and the end are those of any job.
async fn additional_art_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let name = body.get("name").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if name.is_empty() {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "A character name is needed");
    }
    match st.jobs.submit_additional_art_job(folder, name) {
        Ok(info) => Json(info).into_response(),
        Err(e) => err_resp(StatusCode::CONFLICT, e.to_string()),
    }
}

/// A picture for the editors' thumbnails: `rel` inside `Interactive_Images/` (`references/...`),
/// or (`book=1`) relative to the output folder (the book's own pictures), or (`builtin=VALUE`) a
/// built-in art-style picture.
async fn picture_route(State(st): State<AppState>, headers: HeaderMap, Query(q): Query<HashMap<String, String>>) -> Response {
    if !st.authorized(&headers, q.get("token").map(|s| s.as_str())) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let mime = |name: &str| {
        let lc = name.to_ascii_lowercase();
        if lc.ends_with(".png") {
            "image/png"
        } else if lc.ends_with(".webp") {
            "image/webp"
        } else {
            "image/jpeg"
        }
    };
    if let Some(value) = q.get("builtin") {
        return match ii::builtin_style_reference(value) {
            Some((file, bytes)) => ([(header::CONTENT_TYPE, mime(file))], bytes.to_vec()).into_response(),
            None => err_resp(StatusCode::NOT_FOUND, "No such picture"),
        };
    }
    let rel = q.get("rel").cloned().unwrap_or_default();
    let Some(rel_path) = safe_rel(&rel) else {
        return err_resp(StatusCode::BAD_REQUEST, "Invalid picture");
    };
    let (out, _) = match book_output(&st, q.get("folder").map(String::as_str).unwrap_or("")) {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::NOT_FOUND, e),
    };
    let full = if q.get("book").map(|v| v == "1").unwrap_or(false) {
        out.join(rel_path)
    } else {
        ii::interactive_dir(&out).join(rel_path)
    };
    if !ii::is_reference_image(&full) {
        return err_resp(StatusCode::NOT_FOUND, "No such picture");
    }
    // a versioned URL (`v` = file size and change time) names one state of the file: it can be kept
    let cache = if q.get("v").is_some_and(|v| !v.is_empty()) { "private, max-age=31536000, immutable" } else { "no-cache" };
    match tokio::fs::read(&full).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, mime(&rel)), (header::CACHE_CONTROL, cache)], bytes).into_response(),
        Err(_) => err_resp(StatusCode::NOT_FOUND, "No such picture"),
    }
}

async fn prompts_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let cfg = st.config.get_all().unwrap_or_default();
    let prompts: Vec<Value> = prompt_fields()
        .into_iter()
        .map(|(key, label, default, placeholders)| {
            let value = cfg.get(key).and_then(Value::as_str).map(String::from).unwrap_or_else(|| default.clone());
            json!({"key": key, "label": label, "default": default, "value": value, "placeholders": placeholders})
        })
        .collect();
    Json(json!({"prompts": prompts})).into_response()
}

/// The editable placeholder texts ("Edit placeholder text…", PySide6 `PlaceholderTextDialog`):
/// each with its built-in text, the text a run uses now (stored, else built-in), the note and the
/// tokens. The fields are the glossary placeholder editor's, with no conditions.
pub(crate) fn placeholders_json(cfg: &Map<String, Value>) -> Value {
    let s = ii::Settings::from_map(cfg);
    let items: Vec<Value> = ii::placeholder_text_defs()
        .into_iter()
        .map(|d| {
            let text = s.placeholder_text(d.name);
            json!({
                "name": d.name,
                "default": d.default,
                "text": text,
                "stored": text != d.default,
                "note": d.note,
                "tokens": d.tokens,
                "conditions": [],
                "saved_conditions": [],
                "default_conditions": [],
                "locked": [],
                "options": [],
                "status": [],
                "refinement_only": false,
            })
        })
        .collect();
    json!({"items": items})
}

async fn placeholders_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(placeholders_json(&st.config.get_all().unwrap_or_default())).into_response()
}

fn styles_json(cfg: &Map<String, Value>) -> Value {
    let presets: Vec<Value> = css::preset_names(cfg)
        .into_iter()
        .map(|name| {
            let text = css::preset_css(cfg, &name).unwrap_or_default();
            json!({
                "name": name,
                "builtin": css::is_builtin(&name),
                "css": text,
                "classes": css::assignable_classes(&text),
            })
        })
        .collect();
    json!({
        "enabled": css::styles_on(cfg),
        "active": css::active_preset_name(cfg),
        "default": css::default_preset(),
        "class_vocabulary": css::class_vocabulary(),
        "presets": presets,
    })
}

async fn styles_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(styles_json(&st.config.get_all().unwrap_or_default())).into_response()
}

/// Save a user style (scoped first; built-in names are refused) and make it the active one.
async fn styles_save_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let cfg = st.config.get_all().unwrap_or_default();
    let name = body.get("name").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let text = body.get("css").and_then(Value::as_str).unwrap_or("");
    let (presets, warnings) = match css::save_user_preset(&cfg, &name, text) {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    };
    let mut updates = Map::new();
    updates.insert(css::USER_PRESETS_KEY.into(), presets);
    updates.insert(css::PRESET_KEY.into(), json!(name));
    if let Err(e) = st.config.patch(&updates) {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string());
    }
    let mut out = styles_json(&st.config.get_all().unwrap_or_default());
    out["warnings"] = json!(warnings);
    Json(out).into_response()
}

async fn styles_delete_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let cfg = st.config.get_all().unwrap_or_default();
    let name = body.get("name").and_then(Value::as_str).unwrap_or("");
    let Some(updates) = css::delete_user_preset(&cfg, name) else {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, format!("'{name}' is not one of your own styles"));
    };
    if let Err(e) = st.config.patch(&updates) {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string());
    }
    Json(styles_json(&st.config.get_all().unwrap_or_default())).into_response()
}

/// "New from prompt" (PySide6 `generate_stylesheet`): the text model writes a stylesheet for the
/// user's `request`. Nothing is stored here: the answer carries the CSS and the name the new style
/// gets, and the editor saves it (styles/save) unless the user cancelled meanwhile.
async fn styles_generate_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let request = body.get("request").and_then(Value::as_str).unwrap_or("").to_string();
    if request.trim().is_empty() {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Describe the style first");
    }
    let cancel = tokio_util::sync::CancellationToken::new();
    match ii::generate_stylesheet(&st.config, &st.providers, &request, &cancel).await {
        Ok((text, warnings)) => {
            let cfg = st.config.get_all().unwrap_or_default();
            let name = css::preset_name_for_request(&cfg, &request);
            Json(json!({"name": name, "css": text, "warnings": warnings})).into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, format!("The text model did not return a stylesheet: {e}")),
    }
}

/// The styles editor's preview (PySide6 `StylePreview`): the sample chapter under `css`.
async fn styles_preview_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let text = body.get("css").and_then(Value::as_str).unwrap_or("");
    Json(json!({"html": css::preview_document(text)})).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_defaults_are_the_engine_texts() {
        let fields = prompt_fields();
        assert_eq!(fields.len(), 8);
        let gif = fields.iter().find(|f| f.0 == "interactive_images_gif_prompt").unwrap();
        assert_eq!(gif.2, ii::DEFAULT_GIF_PROMPT);
        assert!(gif.3.iter().all(|p| gif.2.contains(&format!("{{{p}}}"))));
        assert!(fields.iter().all(|(k, _, _, _)| k.starts_with("interactive_images_")));
        // Every built-in text is there except the image system prompt, which is empty in PySide6 too.
        assert!(fields.iter().all(|(k, _, d, _)| *k == "interactive_images_image_system_prompt" || !d.trim().is_empty()));
        let planner = &fields[0];
        assert_eq!(planner.2, ii::DEFAULT_PLANNER_PROMPT);
        assert!(planner.3.iter().all(|p| planner.2.contains(&format!("{{{p}}}"))));
        let css_prompt = fields.iter().find(|f| f.0 == "interactive_images_css_prompt").unwrap();
        assert!(css_prompt.2.contains("{user_request}") && css_prompt.2.contains("{css_classes}"));
    }

    #[test]
    fn references_json_marks_the_narrator() {
        let tmp = tempfile::tempdir().unwrap();
        let mut refs = ii::References::default();
        refs.set_profile("Mira", "Tall.");
        refs.set_profile("Tomas", "Short.");
        refs.set_narrator(Some("mira"));
        let v = references_json(tmp.path(), &tmp.path().join("book.epub"), &refs, &Map::new(), &[]);
        assert_eq!(v["narrator"], "mira");
        let flags: Vec<(String, bool)> = v["characters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c["name"].as_str().unwrap().to_string(), c["narrator"].as_bool().unwrap()))
            .collect();
        assert_eq!(flags, vec![("Mira".to_string(), true), ("Tomas".to_string(), false)]);
        refs.set_narrator(None);
        let v = references_json(tmp.path(), &tmp.path().join("book.epub"), &refs, &Map::new(), &[]);
        assert!(v["narrator"].is_null());
        assert!(v["characters"].as_array().unwrap().iter().all(|c| c["narrator"] == false));
    }

    #[test]
    fn references_json_flags_a_profile_with_no_appearance() {
        let tmp = tempfile::tempdir().unwrap();
        let mut refs = ii::References::default();
        refs.set_profile("Mira", "{\"appearance\": {\"age\": \"20s\", \"hair\": \"unspecified\"}, \"comment\": \"\"}");
        refs.set_profile("Tomas", "{\"appearance\": {\"hair\": \"black\"}, \"comment\": \"\"}");
        refs.set_profile("Kael", "Tall.");
        let v = references_json(tmp.path(), &tmp.path().join("book.epub"), &refs, &Map::new(), &[]);
        let flag = |n: &str| {
            v["characters"].as_array().unwrap().iter().find(|c| c["name"] == n).unwrap()["appearance_unspecified"]
                .as_bool()
                .unwrap()
        };
        assert!(flag("Mira"));
        assert!(!flag("Tomas"));
        assert!(!flag("Kael"));
    }

    #[test]
    fn references_json_gives_genders_and_the_folded_picture() {
        let tmp = tempfile::tempdir().unwrap();
        let entry = |name: &str, gender: &str| ii::GEntry {
            kind: "character".into(),
            translated: name.into(),
            raw: format!("{name}-raw"),
            gender: gender.into(),
            ..Default::default()
        };
        let entries = vec![entry("Mira", " female "), entry("Tomas", "Male"), entry("Hana", "Female"), entry("Kael", "n/a")];
        let mut refs = ii::References::default();
        refs.set_profile("Mira", "Tall.");
        refs.set_profile("Tomas", "Short.");
        let pic = tmp.path().join("own.png");
        std::fs::write(&pic, b"\x89PNG fake").unwrap();
        refs.add_reference_image(tmp.path(), &pic, Some("Mira")).unwrap();
        let v = references_json(tmp.path(), &tmp.path().join("book.epub"), &refs, &Map::new(), &entries);
        let pool: Vec<(String, String)> = v["pick"]["pool"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p["name"].as_str().unwrap().to_string(), p["gender"].as_str().unwrap().to_string()))
            .collect();
        assert_eq!(
            pool,
            [("Mira", "Female"), ("Tomas", "Male"), ("Hana", "Female"), ("Kael", "")]
                .map(|(a, b)| (a.to_string(), b.to_string()))
        );
        let card = |n: &str| v["characters"].as_array().unwrap().iter().find(|c| c["name"] == n).unwrap().clone();
        assert_eq!(card("Mira")["gender"], "Female");
        assert_eq!(card("Tomas")["gender"], "Male");
        let thumb = card("Mira")["thumb"].as_str().unwrap().to_string();
        assert_eq!(card("Mira")["user_images"][0], thumb.as_str());
        let version = card("Mira")["thumb_version"].as_str().unwrap().to_string();
        assert!(version.starts_with("9-"), "{version}");
        assert!(card("Tomas")["thumb"].is_null());
    }

    #[test]
    fn placeholders_list_the_texts_a_run_uses() {
        let mut cfg = Map::new();
        cfg.insert(ii::PLACEHOLDER_TEXTS_KEY.into(), json!({"narrator_line": "{name} is I.", "bogus": "x"}));
        cfg.insert(ii::REFERENCE_LINE_KEY.into(), json!("Ref {n} = {name}"));
        let v = placeholders_json(&cfg);
        let items = v["items"].as_array().unwrap();
        assert_eq!(items.len(), 15);
        assert!(items.iter().all(|i| i["name"] != "bogus"));
        let item = |n: &str| items.iter().find(|i| i["name"] == n).unwrap().clone();
        assert_eq!(item("narrator_line")["text"], "{name} is I.");
        assert_eq!(item("narrator_line")["stored"], true);
        assert_eq!(item("narrator_line")["tokens"], json!(["name"]));
        assert_eq!(item("reference_line")["text"], "Ref {n} = {name}");
        assert_eq!(item("reference_line")["default"], ii::DEFAULT_REFERENCE_LINE);
        assert_eq!(item("reference_line")["stored"], true);
        assert_eq!(item("gender_male")["text"], "male");
        assert_eq!(item("gender_male")["stored"], false);
        assert_eq!(item("gender_male")["note"], "The word {gender} stands for when the character is male.");
    }

    #[test]
    fn references_json_gives_the_priority_and_the_sheet_of_each_drawn_picture() {
        let tmp = tempfile::tempdir().unwrap();
        let profile = r#"{"appearance": {"hair": "silver"}, "outfits": [{"name": "uniform", "clothes": "blazer", "shoes": "", "accessories": ["headband"], "when": ""}], "accessories": [{"item": "headband", "worn_on": "head", "when": ""}], "comment": ""}"#;
        let mut refs = ii::References::default();
        refs.set_profile("Mira", profile);
        refs.set_profile("Tomas", "Tall.");
        refs.set_character_priority("Mira", 4);
        let plan = ii::sheet_plan(profile, Some(4));
        assert_eq!(plan.len(), 2);
        for (order, sheet) in plan.iter().enumerate() {
            let rel = refs.add_generated_image(tmp.path(), "Mira", format!("{order}").as_bytes(), "png").unwrap();
            refs.record_sheet(&rel, sheet, order);
        }
        let v = references_json(tmp.path(), &tmp.path().join("book.epub"), &refs, &Map::new(), &[]);
        let card = |n: &str| v["characters"].as_array().unwrap().iter().find(|c| c["name"] == n).unwrap().clone();
        assert_eq!(card("Mira")["priority"], 4);
        assert_eq!(card("Tomas")["priority"], 0);
        assert_eq!(card("Mira")["drawn_sheets"], json!(["uniform", "uniform + headband"]));
        assert_eq!(card("Mira")["drawn_images"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn relative_pictures_stay_inside_the_folder() {
        assert!(safe_rel("references/mira_1.png").is_some());
        assert!(safe_rel("../secret.png").is_none());
        assert!(safe_rel("").is_none());
        assert!(safe_rel("/etc/passwd").is_none());
    }

    #[test]
    fn styles_list_builtins_then_user_presets() {
        let mut cfg = Map::new();
        cfg.insert(css::USER_PRESETS_KEY.into(), json!({"Mine": ".glx-book { color: red; }\n"}));
        let v = styles_json(&cfg);
        assert_eq!(v["active"], "Classic Book");
        assert_eq!(v["enabled"], false);
        let presets = v["presets"].as_array().unwrap();
        assert_eq!(presets.last().unwrap()["name"], "Mine");
        assert_eq!(presets.last().unwrap()["builtin"], false);
        assert_eq!(presets[0]["builtin"], true);
    }
}
