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
use glossarion_translator::glossary_files;
use glossarion_translator::interactive_css as css;
use glossarion_translator::interactive_images as ii;
use glossarion_translator::interactive_images_art as art;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// `<file size>-<change time>` of a picture ('' when it cannot be read): every picture URL carries it, so the
/// webview keeps the picture until the file changes and shows the new one when it does.
fn picture_version(path: &Path) -> String {
    ii::file_stamp(path)
}

/// The size of a picture (its header is read once per state of the file): the tiles take its shape before it loads.
fn picture_size(path: &Path, stamp: &str) -> Option<(u32, u32)> {
    type Sizes = HashMap<PathBuf, (String, Option<(u32, u32)>)>;
    static SIZES: std::sync::OnceLock<std::sync::Mutex<Sizes>> = std::sync::OnceLock::new();
    let sizes = SIZES.get_or_init(Default::default);
    if let Some((known, size)) = sizes.lock().ok()?.get(path) {
        if known == stamp {
            return *size;
        }
    }
    let size = ii::picture_dimensions(path);
    sizes.lock().ok()?.insert(path.to_path_buf(), (stamp.to_string(), size));
    size
}

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/interactive-images/references", post(references_route))
        .route("/api/interactive-images/references/edit", post(references_edit_route))
        .route("/api/interactive-images/pick-frequency", post(pick_frequency_route))
        .route("/api/interactive-images/additional-art", post(additional_art_route))
        .route("/api/interactive-images/generate", post(generate_route))
        .route("/api/interactive-images/expand-style", post(expand_style_route))
        .route("/api/interactive-images/create-sheet", post(create_sheet_route))
        .route("/api/interactive-images/card-sheet", post(card_sheet_route))
        .route("/api/interactive-images/expanded-references", post(expanded_references_route))
        .route("/api/interactive-images/save-picture", post(save_picture_route))
        .route("/api/interactive-images/pending", post(pending_route))
        .route("/api/interactive-images/regenerate-sheet", post(regenerate_sheet_route))
        .route("/api/interactive-images/gallery", post(gallery_route))
        .route("/api/interactive-images/regenerate-image", post(regenerate_image_route))
        .route("/api/interactive-images/picture-version", post(picture_version_route))
        .route("/api/interactive-images/fix-image", post(fix_image_route))
        .route("/api/interactive-images/fix-presets", get(fix_presets_route))
        .route("/api/interactive-images/fix-presets/save", post(fix_presets_save_route))
        .route("/api/interactive-images/fix-presets/delete", post(fix_presets_delete_route))
        .route("/api/interactive-images/fix-presets/text", post(fix_presets_text_route))
        .route("/api/interactive-images/fix-presets/reset", post(fix_presets_reset_route))
        .route("/api/interactive-images/redraw-images", post(redraw_images_route))
        .route("/api/interactive-images/style-picture", post(style_picture_route))
        .route("/api/interactive-images/style-crop", post(style_crop_route))
        .route("/api/interactive-images/delete-images", post(delete_images_route))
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
            // PySide6's "Object profile" tab: what a glossary entry that is not a character looks like; a reply of
            // just "unspecified" marks it "Not a visible thing"
            "interactive_images_object_profile_prompt",
            "Object profile",
            ii::DEFAULT_OBJECT_PROFILE_PROMPT.to_string(),
            &["character_name", "glossary_entry", "passages"],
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
            // PySide6's "Object art" tab: the reference sheet of a glossary entry that is not a character
            // (Auto Expand Profiles, a card's Generate art on an item)
            "interactive_images_object_reference_prompt",
            "Object art",
            ii::DEFAULT_OBJECT_REFERENCE_PROMPT.to_string(),
            &["art_style", "character_name", "glossary_entry", "character_profile", "reference_list"],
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

/// The book's glossary rows as the run sees them (same-character links folded in), also in the No glossary mode, and
/// the Characters page's line about that glossary.
fn book_entries(st: &AppState, folder: &str, out: &Path, cfg: &Map<String, Value>) -> (Vec<ii::GEntry>, String) {
    let Some(book) = st.db.get_book(folder).ok().flatten() else {
        return (Vec::new(), String::new());
    };
    let (rows, file) = glossary_files::interactive_images_glossary(&st.config, &st.glossary, &book);
    let note = glossary_files::book_glossary_line(&st.config, file.as_deref());
    let entries: Vec<ii::GEntry> = rows.iter().map(ii::GEntry::from_term).collect();
    (ii::merge_linked_entries(entries, ii::load_relations_tracker(cfg, out).as_ref()), note)
}

/// A card's pictures in its order, each with its label and what its menu offers.
fn card_pictures(dir: &Path, refs: &ii::References, name: &str) -> Vec<Value> {
    let pictures = refs.character_pictures(name);
    let count = pictures.len();
    pictures
        .iter()
        .enumerate()
        .map(|(i, (rel, drawn))| {
            let first = *drawn && refs.is_first_sheet(name, rel);
            let choices: Vec<Value> = if *drawn {
                refs.sheet_parent_choices(name, rel).into_iter().map(|(r, l)| json!({"rel": r, "label": l})).collect()
            } else {
                Vec::new()
            };
            json!({
                "rel": rel,
                "stamp": picture_version(&dir.join(rel)),
                "drawn": drawn,
                "label": refs.picture_display_label(rel),
                "name": refs.picture_name(rel),
                "title": refs.picture_title(name, rel, Some((i + 1, count))),
                "first_sheet": first,
                "parent": if *drawn { refs.sheet_parent_picture(name, rel) } else { None },
                "parent_choices": choices,
                "can_left": i > 0,
                "can_right": i + 1 < count,
            })
        })
        .collect()
}

fn gallery_item_path(out: &Path, i: &art::GalleryImage) -> PathBuf {
    i.path.clone().unwrap_or_else(|| ii::interactive_dir(out).join(&i.file))
}

/// Reads the pictures' sizes several at a time: a virus scanner makes the first opening of each file slow.
fn read_sizes(out: &Path, items: &[art::GalleryImage]) {
    std::thread::scope(|s| {
        for part in items.chunks(items.len().div_ceil(12).max(1)) {
            s.spawn(move || {
                for i in part {
                    let path = gallery_item_path(out, i);
                    picture_size(&path, &picture_version(&path));
                }
            });
        }
    });
}

/// The gallery (PySide6 InteractiveImagesGalleryDialog): the book's chapter pictures, then the
/// characters' pictures (the Chapter filter's "Reference sheets"), with the filters' choices.
fn gallery_item_json(out: &Path, i: &art::GalleryImage) -> Value {
    let path = gallery_item_path(out, i);
    let stamp = picture_version(&path);
    let (width, height) = picture_size(&path, &stamp).unwrap_or_default();
    json!({
        // this state of the file: a picture drawn again under the same name has another one
        "stamp": stamp,
        "width": width,
        "height": height,
        "id": i.id,
        "key": i.key,
        "chapter": i.chapter_number,
        "index": i.index,
        "file": i.file,
        "characters": i.characters,
        "caption": i.caption(),
        "kind": i.kind,
        "label": i.label,
        "prompt": i.prompt,
        "version": i.version,
        "current": i.current,
        "made": i.made,
        // a chapter picture's versions (Regenerate image)
        "picture_version": i.picture_version,
        "picture_versions": i.versions.max(1),
    })
}

/// **View versions** of `name`: every picture of every art version (kind "version", the current one marked), the
/// gallery's Chapter filter item "<name>: art versions".
fn versions_gallery_json(out: &Path, refs: &ii::References, name: &str) -> Value {
    let key = refs.char_key(name);
    let items = art::gallery_art_versions(out, refs, &key);
    read_sizes(out, &items);
    let (current, count) = refs.art_version_position(&key);
    json!({
        "items": items.iter().map(|i| gallery_item_json(out, i)).collect::<Vec<_>>(),
        "chapters": [{"key": art::gallery_versions_key(&key), "label": art::gallery_versions_label(&key)}],
        "characters": [key.clone()],
        "sheets_key": art::GALLERY_SHEETS_KEY,
        "sheets_label": art::GALLERY_SHEETS_LABEL,
        "versions_of": key,
        "versions_key": art::gallery_versions_key(&key),
        "version_index": current,
        "version_count": count,
        "use_version_label": art::USE_VERSION_LABEL,
    })
}

fn gallery_json(out: &Path, refs: &ii::References) -> Value {
    let mut items = art::gallery_images(out);
    items.extend(art::gallery_reference_sheets(out, refs));
    read_sizes(out, &items);
    let mut chapters: Vec<Value> = Vec::new();
    let mut seen = HashSet::new();
    for item in items.iter().filter(|i| !i.is_sheet()) {
        if seen.insert(item.key.clone()) {
            chapters.push(json!({"key": item.key, "label": format!("Ch. {}", item.chapter_number)}));
        }
    }
    let mut names: Vec<String> = Vec::new();
    let mut folded = HashSet::new();
    for n in items.iter().flat_map(|i| i.characters.iter()) {
        let n = ii::norm_space(n);
        if !n.is_empty() && folded.insert(n.to_lowercase()) {
            names.push(n);
        }
    }
    names.sort_by_key(|n| n.to_lowercase());
    let items: Vec<Value> = items
        .iter()
        .map(|i| {
            let mut v = gallery_item_json(out, i);
            // a chapter picture's chapter file (📄 Go to chapter opens it, as PySide6's open_path)
            if !i.is_sheet() && !i.key.is_empty() && safe_rel(&i.key).is_some() {
                v["chapter_path"] = json!(out.join(&i.key).to_string_lossy());
            }
            v
        })
        .collect();
    json!({
        "items": items,
        "chapters": chapters,
        "characters": names,
        "sheets_key": art::GALLERY_SHEETS_KEY,
        "sheets_label": art::GALLERY_SHEETS_LABEL,
        "regenerate_image": {"label": art::REGENERATE_IMAGE_LABEL, "tip": art::REGENERATE_IMAGE_TIP, "gif": art::REGENERATE_IMAGE_GIF},
        // 🗑 Delete's question for one chapter picture (PySide6 gallery_delete_confirmation)
        "delete_question": art::gallery_delete_confirmation(1),
    })
}

/// A chapter picture's file name from a request (`file`): one file directly in `Interactive_Images/`.
fn chapter_picture_name(body: &Value) -> Option<String> {
    let file = body.get("file").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let ok = !file.is_empty() && !file.contains(['/', '\\']) && file != "." && file != "..";
    ok.then_some(file)
}

/// The viewer's **🔄 Regenerate image** (`folder`, `file`: a chapter picture): starts the job that draws it again
/// from its own record; the old picture is kept as a version. Answers with the job (progress, Stop and the end are
/// those of any job). A GIF is refused.
async fn regenerate_image_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let Some(file) = chapter_picture_name(&body) else {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Invalid picture");
    };
    if file.to_ascii_lowercase().ends_with(".gif") {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, art::REGENERATE_IMAGE_GIF);
    }
    if let Ok((out, _)) = book_output(&st, &folder) {
        if ii::image_record(&out, &file).0.is_empty() {
            return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "That picture is not one of the book's chapter pictures");
        }
    }
    match st.jobs.submit_regenerate_image_job(folder, file) {
        Ok(info) => Json(info).into_response(),
        Err(e) => err_resp(StatusCode::CONFLICT, e.to_string()),
    }
}

/// The gallery's **🛠 Fix selected (N)…** (`prompt`, `preset` as in Fix this image) / **🔄 Regenerate selected (N)** (no
/// `prompt`) of `files` (chapter pictures): one job that redraws them in parallel. A GIF is refused.
async fn redraw_images_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let listed = body.get("files").and_then(Value::as_array).cloned().unwrap_or_default();
    let files: Vec<String> = listed.iter().filter_map(|f| chapter_picture_name(&json!({"file": f}))).collect();
    if files.is_empty() || files.len() != listed.len() || files.iter().any(|f| f.to_ascii_lowercase().ends_with(".gif")) {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Choose chapter pictures (no GIFs)");
    }
    let prompt = body.get("prompt").and_then(Value::as_str).map(String::from);
    if prompt.as_deref().is_some_and(|p| p.trim().is_empty()) {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Write what to fix first.");
    }
    let info = match st.jobs.submit_redraw_images_job(folder, files, prompt.clone()) {
        Ok(info) => info,
        Err(e) => return err_resp(StatusCode::CONFLICT, e.to_string()),
    };
    if let Some(prompt) = prompt {
        remember_fix_preset(&st, body.get("preset").and_then(Value::as_str).unwrap_or(""), &prompt);
    }
    Json(info).into_response()
}

/// The viewer's **◀ Previous / Next ▶** of a chapter picture (`folder`, `file`, `index`): that
/// version becomes the chapter's picture. Answers `{version, versions}`.
async fn picture_version_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let Some(file) = chapter_picture_name(&body) else {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Invalid picture");
    };
    let Some(index) = body.get("index").and_then(Value::as_u64).map(|i| i as usize) else {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "A version index is needed");
    };
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (out, _) = book_output(&st, &folder)?;
        art::switch_picture_version(&out, &file, index).map_err(|e| e.to_string())?;
        let (version, versions) = art::picture_version_position(&ii::image_record(&out, &file).1);
        Ok(json!({"version": version, "versions": versions}))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Switching the version failed"),
    }
}

/// The Fix this image window's presets (PySide6 `FixImageDialog`): the built-ins, then yours; the one it opens with.
fn fix_presets_json(cfg: &Map<String, Value>) -> Value {
    let presets: Vec<Value> = ii::fix_presets(cfg)
        .into_iter()
        .map(|(name, text, builtin)| {
            // a built-in's own text (Reset to default puts it back) and whether yours differs
            let default = ii::fix_preset_default(&name);
            json!({"name": name, "edited": default.is_some_and(|d| d != text), "text": text, "builtin": builtin, "default": default})
        })
        .collect();
    json!({"presets": presets, "last": ii::last_fix_preset(cfg), "reset_label": ii::FIX_RESET_LABEL, "reset_tip": ii::FIX_RESET_TOOLTIP})
}

/// One setting written, then the presets as they are now (`saved`: the preset's name).
fn fix_presets_after(st: &AppState, key: &str, value: Value, name: &str) -> Response {
    let mut updates = Map::new();
    updates.insert(key.into(), value);
    if let Err(e) = st.config.patch(&updates) {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string());
    }
    let mut out = fix_presets_json(&st.config.get_all().unwrap_or_default());
    out["saved"] = json!(name);
    Json(out).into_response()
}

/// The Fix window's **💾 Save** (`name`, `text`): the text becomes that preset's text (a built-in keeps it as your edit
/// until Reset to default; one of yours is updated).
async fn fix_presets_text_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let cfg = st.config.get_all().unwrap_or_default();
    let name = body.get("name").and_then(Value::as_str).unwrap_or("");
    let text = body.get("text").and_then(Value::as_str).unwrap_or("");
    match ii::set_fix_preset_text(&cfg, name, text) {
        Ok((key, value)) => fix_presets_after(&st, key, value, name),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

/// The Fix window's **Reset to default** (`name`: a built-in preset): its own text back.
async fn fix_presets_reset_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let cfg = st.config.get_all().unwrap_or_default();
    let name = body.get("name").and_then(Value::as_str).unwrap_or("");
    match ii::reset_fix_preset(&cfg, name) {
        Some((value, _)) => fix_presets_after(&st, ii::FIX_BUILTIN_OVERRIDES_KEY, value, name),
        None => err_resp(StatusCode::UNPROCESSABLE_ENTITY, format!("'{name}' is not a built-in preset")),
    }
}

async fn fix_presets_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(fix_presets_json(&st.config.get_all().unwrap_or_default())).into_response()
}

/// **💾 Save as preset…** of the Fix window (`name`, `text`): a built-in name, a blank name or an empty text is refused.
async fn fix_presets_save_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let cfg = st.config.get_all().unwrap_or_default();
    let name = body.get("name").and_then(Value::as_str).unwrap_or("");
    let text = body.get("text").and_then(Value::as_str).unwrap_or("");
    let (presets, name) = match ii::save_fix_preset(&cfg, name, text) {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    let mut updates = Map::new();
    updates.insert(ii::FIX_USER_PRESETS_KEY.into(), presets);
    if let Err(e) = st.config.patch(&updates) {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string());
    }
    let mut out = fix_presets_json(&st.config.get_all().unwrap_or_default());
    out["saved"] = json!(name);
    Json(out).into_response()
}

/// The Fix window's 🗑 (`name`: one of your presets; the last-used choice falls back to the default when it was this).
async fn fix_presets_delete_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let cfg = st.config.get_all().unwrap_or_default();
    let name = body.get("name").and_then(Value::as_str).unwrap_or("");
    let Some(presets) = ii::delete_fix_preset(&cfg, name) else {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, format!("'{name}' is not one of your own presets"));
    };
    let mut updates = Map::new();
    updates.insert(ii::FIX_USER_PRESETS_KEY.into(), presets);
    if cfg.get(ii::FIX_LAST_PRESET_KEY).and_then(Value::as_str) == Some(name) {
        updates.insert(ii::FIX_LAST_PRESET_KEY.into(), Value::Null);
    }
    if let Err(e) = st.config.patch(&updates) {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string());
    }
    Json(fix_presets_json(&st.config.get_all().unwrap_or_default())).into_response()
}

/// The Fix window's **🛠 Fix** (`folder`, `file`: a chapter picture, `prompt`: the text as the user left it, `preset`:
/// remembered as the last one used): starts the job that sends the picture back to the image model and replaces it.
/// Answers with the job (progress, Stop and the end are those of any job). A GIF and an empty text are refused.
async fn fix_image_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let Some(file) = chapter_picture_name(&body) else {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Invalid picture");
    };
    let prompt = body.get("prompt").and_then(Value::as_str).unwrap_or("").to_string();
    if prompt.trim().is_empty() {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Write what to fix first.");
    }
    if file.to_ascii_lowercase().ends_with(".gif") {
        return err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "a GIF is made by the video model and cannot be fixed with the image model; rebuild its chapter",
        );
    }
    if let Ok((out, _)) = book_output(&st, &folder) {
        if ii::image_record(&out, &file).0.is_empty() {
            return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "That picture is not one of the book's chapter pictures");
        }
    }
    let preset = body.get("preset").and_then(Value::as_str).unwrap_or("").to_string();
    let info = match st.jobs.submit_fix_image_job(folder, file, prompt.clone()) {
        Ok(info) => info,
        Err(e) => return err_resp(StatusCode::CONFLICT, e.to_string()),
    };
    remember_fix_preset(&st, &preset, &prompt);
    Json(info).into_response()
}

/// The last preset used, and (PySide6's Fix) the preset keeps the text it was fixed with (a built-in as your edit).
fn remember_fix_preset(st: &AppState, preset: &str, prompt: &str) {
    let cfg = st.config.get_all().unwrap_or_default();
    let mut updates = Map::new();
    if !preset.is_empty() && cfg.get(ii::FIX_LAST_PRESET_KEY).and_then(Value::as_str) != Some(preset) {
        updates.insert(ii::FIX_LAST_PRESET_KEY.into(), json!(preset));
    }
    if let Ok((key, value)) = ii::set_fix_preset_text(&cfg, preset, prompt) {
        if cfg.get(key) != Some(&value) && !(value.is_null() && cfg.get(key).is_none()) {
            updates.insert(key.into(), value);
        }
    }
    if !updates.is_empty() {
        let _ = st.config.patch(&updates);
    }
}

/// The Art style reference picture of `choice` for a book (`folder`; not needed for a built-in or your own image),
/// without its crop. Your own image is the one in the settings; `expanded:<path>` is that picture of the Expanded
/// references.
fn style_original(st: &AppState, folder: &str, choice: &str) -> Option<PathBuf> {
    let mut s = ii::Settings::from_map(&st.config.get_all().unwrap_or_default());
    if let Some(path) = choice.strip_prefix(EXPANDED_CHOICE) {
        let found = s.style_reference_expanded.iter().find(|e| e.is(path)).map(|e| PathBuf::from(&e.path));
        return found.filter(|p| ii::is_reference_image(p));
    }
    s.style_reference = ii::coerce_style_reference(choice);
    let book = book_output(st, folder).ok();
    let refs = book.as_ref().map(|(out, _)| ii::References::load(out)).unwrap_or_default();
    let (out, source) = (book.as_ref().map(|b| b.0.as_path()), book.as_ref().map(|b| b.1.as_path()));
    ii::style_reference_original(&s, out, &refs, source)
}

/// The art style choice that names one picture of the Expanded references: this and its path.
const EXPANDED_CHOICE: &str = "expanded:";

/// What the Art style section shows of `choice`'s picture: whether there is one, its size and its crop.
fn style_picture_json(st: &AppState, folder: &str, choice: &str) -> Value {
    let Some(path) = style_original(st, folder, choice) else {
        return json!({"available": false});
    };
    picture_info(&path, &ii::Settings::from_map(&st.config.get_all().unwrap_or_default()).style_reference_crops)
}

fn picture_info(path: &Path, crops: &Map<String, Value>) -> Value {
    let stamp = picture_version(path);
    let (width, height) = picture_size(path, &stamp).unwrap_or_default();
    json!({
        "available": true,
        "name": path.file_name().unwrap_or_default().to_string_lossy(),
        "key": ii::style_reference_crop_key(path),
        "box": ii::style_reference_crop(crops, path),
        "stamp": stamp,
        "width": width,
        "height": height,
    })
}

/// The Expanded references gallery: its pictures, and the settings that store it.
fn expanded_references_json(cfg: &Map<String, Value>) -> Value {
    let s = ii::Settings::from_map(cfg);
    let items: Vec<Value> = s
        .style_reference_expanded
        .iter()
        .map(|e| {
            let path = Path::new(&e.path);
            let mut item = if ii::is_reference_image(path) {
                picture_info(path, &s.style_reference_crops)
            } else {
                json!({"available": false, "name": path.file_name().unwrap_or_default().to_string_lossy()})
            };
            item["path"] = json!(e.path);
            item["on"] = json!(e.on);
            item["kind"] = json!(e.kind);
            item["label"] = json!(ii::EXPANDED_KINDS.iter().find(|k| k.0 == e.kind).map(|k| k.1));
            item
        })
        .collect();
    let mut settings = ii::expanded_settings(&s.style_reference_expanded);
    if items.is_empty() {
        // the last picture is gone: the choice went back to the default
        settings.insert(ii::STYLE_REFERENCE_KEY.into(), json!(s.style_reference));
    }
    json!({"items": items, "settings": settings})
}

/// One change of the gallery: `action` `add` (your own pictures, in the rotation), `set_on` (`on`: Use in rotation) or
/// `remove` (off the list only: the files stay) of `paths`; none = just the list. `refused`: files that are no picture.
fn change_expanded_references(cfg: &glossarion_core::config::ConfigStore, body: &Value) -> Result<Value, String> {
    let paths: Vec<&str> = body.get("paths").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect();
    let on = body.get("on").and_then(Value::as_bool).unwrap_or(true);
    let picked = |e: &ii::ExpandedReference| paths.iter().any(|p| e.is(p));
    let (good, bad): (Vec<&str>, Vec<&str>) = paths.iter().copied().partition(|p| ii::is_reference_image(Path::new(p)));
    let mut refused = Vec::new();
    let done = match body.get("action").and_then(Value::as_str).unwrap_or("") {
        "" => Ok(Vec::new()),
        "add" => {
            refused = bad;
            ii::add_own_pictures(cfg, &good)
        }
        "set_on" => ii::update_expanded_references(cfg, false, |list| {
            list.iter_mut().filter(|e| picked(e)).for_each(|e| e.on = on);
        }),
        "remove" => ii::update_expanded_references(cfg, false, |list| list.retain(|e| !picked(e))),
        other => return Err(format!("Unknown action: {other}")),
    };
    done.map_err(|e| e.to_string())?;
    let mut answer = expanded_references_json(&cfg.get_all().map_err(|e| e.to_string())?);
    answer["refused"] = json!(refused);
    Ok(answer)
}

/// The Expanded references gallery, read or changed ([`change_expanded_references`]).
async fn expanded_references_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match tokio::task::spawn_blocking(move || change_expanded_references(&st.config, &body)).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "The gallery could not be changed"),
    }
}

/// The Art style reference picture (`folder`, `choice`) and its crop.
async fn style_picture_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let (folder, choice) = (text("folder"), text("choice"));
    match tokio::task::spawn_blocking(move || style_picture_json(&st, &folder, &choice)).await {
        Ok(v) => Json(v).into_response(),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "The picture could not be read"),
    }
}

/// **✂ Crop…** saved (`folder`, `choice`, `box`: fractions, null = the whole picture): stored in the settings, the
/// picture file is never changed. Answers like [`style_picture_route`].
async fn style_crop_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let (folder, choice) = (text("folder"), text("choice"));
        let path = style_original(&st, &folder, &choice).ok_or("The picture file is missing")?;
        let crops = ii::Settings::from_map(&st.config.get_all().unwrap_or_default()).style_reference_crops;
        let crops = ii::with_style_reference_crop(&crops, &path, body.get("box")).map_err(|e| e.to_string())?;
        let mut updates = Map::new();
        updates.insert(ii::STYLE_REFERENCE_CROPS_KEY.into(), Value::Object(crops));
        st.config.patch(&updates).map_err(|e| e.to_string())?;
        Ok(style_picture_json(&st, &folder, &choice))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "The crop could not be saved"),
    }
}

/// The chapter pictures of a Delete request (`items`: `[{key, file}]`): one file directly in `Interactive_Images/`
/// and a chapter file name each.
fn delete_items(body: &Value) -> Vec<(String, String)> {
    body.get("items")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| {
            let key = item.get("key").and_then(Value::as_str).unwrap_or("").trim().to_string();
            let file = chapter_picture_name(item)?;
            let key_ok = !key.is_empty() && safe_rel(&key).is_some_and(|p| p.components().count() == 1);
            key_ok.then_some((key, file))
        })
        .collect()
}

/// The gallery's **🗑 Delete** of chapter pictures (`folder`, `items`: `[{key, file}]`; PySide6
/// `delete_gallery_images`): their figures leave the chapter files (text-checked), the files, their progress records
/// and their versions are deleted. Answers `{deleted, chapters, skipped: [{file, reason}]}`.
async fn delete_images_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let items = delete_items(&body);
    if items.is_empty() {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "No chapter picture to delete");
    }
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (out, _) = book_output(&st, &folder)?;
        let chapter_dir = out.clone();
        let result = art::delete_gallery_images(&out, &items, &|key: &str| chapter_dir.join(key));
        Ok(delete_result_json(&result))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Deleting the images failed"),
    }
}

fn delete_result_json(result: &art::GalleryDeleteResult) -> Value {
    json!({
        "deleted": result.deleted,
        "chapters": result.chapters,
        "skipped": result.skipped.iter().map(|(file, reason)| json!({"file": file, "reason": reason})).collect::<Vec<_>>(),
    })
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
        // an entry marked "Not a visible thing" has no picture and no profile but keeps a card to clear the mark on
        .chain(
            refs.not_visible
                .iter()
                .filter(|n| {
                    let folded = n.to_lowercase();
                    !listed.contains(&folded) && !refs.profiles.iter().any(|(p, _)| p.to_lowercase() == folded)
                })
                .map(|n| (n.clone(), false)),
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
                // the glossary's original name (the character search finds it too)
                "raw_name": index.raw_name(&name),
                "thumb": thumb,
                "thumb_version": thumb_version,
                "profile": profile.map(|p| p.text.clone()).unwrap_or_default(),
                "profile_source": profile.map(|p| p.source.clone()).unwrap_or_default(),
                "profile_updated": profile.map(|p| p.updated.clone()).unwrap_or_default(),
                "user_images": user,
                // the reference sheet each drawn picture is ("" = not a sheet, a picture drawn before them)
                "drawn_sheets": drawn.iter().map(|rel| refs.sheet_info(rel).map(|i| i.label.clone()).unwrap_or_default()).collect::<Vec<_>>(),
                "drawn_images": drawn,
                // every picture in the card's order (the order you set) with what its menu and the
                // viewer offer: the label (your name, else the sheet's), Regenerate sheet from…'s
                // choices (never a cycle; none for the first sheet), Move left / right
                "pictures": card_pictures(&ii::interactive_dir(out), refs, &name),
                // ↶ Undo art / ↷ Redo art and their tooltips
                "can_undo": refs.can_undo_art(&name),
                "can_redo": refs.can_redo_art(&name),
                "undo_tip": refs.art_undo_tooltip(&name, None),
                "redo_tip": refs.art_redo_tooltip(&name, None),
                // ◀ Previous / Next ▶, the card's "v2 / 5" and their tooltips
                "version_text": refs.art_version_text(&name),
                "version_index": refs.art_version_position(&name).0,
                "version_count": refs.art_version_position(&name).1,
                "previous_version_tip": refs.art_version_tooltip(&name, -1, None),
                "next_version_tip": refs.art_version_tooltip(&name, 1, None),
                // Regenerate art (else Generate art): a drawn picture or a created sheet to replace
                "has_drawn_art": refs.has_sheets(&name),
                // Add additional art: the planned sheets not drawn yet for each Reference sheets per
                // character value (index 0 = 1 sheet; 0 = it draws one more), so the card follows the
                // setting as it is changed
                "additional_sheets": (1..=ii::MAX_REFERENCE_SHEETS as usize).map(|cap| refs.planned_additions(&name, cap).len()).collect::<Vec<_>>(),
                // the card's Priority slider (0 = none, 5 = most important)
                "priority": refs.character_priority(&name),
                "narrator": refs.is_narrator(&name),
                // the profile's type: Character / Object / Other ('' = an object not asked yet); the card
                // shows Character and Object, Other is the "Not a visible thing" mark
                "profile_type": ii::profile_type(refs, entries, &name, &s.entry_types),
                // the card's "Not a visible thing" mark (its Ask again button clears it)
                "not_visible": refs.is_not_visible(&name),
                // the profile reply's "comment" of a "Not a visible thing" entry ('' when none)
                "not_visible_comment": refs.not_visible_comment(&name),
                // the card's "no appearance given" (PySide6 profile_state_text)
                "appearance_unspecified": ii::appearance_unspecified(&profile.map(|p| p.text.clone()).unwrap_or_default()),
                // the card's glossary text (PySide6 character_entry_text: a line per linked name)
                "entry": index.entry_text(&name, &s),
            })
        })
        .collect();
    let own = ii::book_images(out, Some(source));
    let generated = art::generated_pictures(out, refs);
    let books: Vec<String> = own
        .iter()
        .map(|p| p.strip_prefix(out).unwrap_or(p.as_path()).to_string_lossy().replace('\\', "/"))
        .collect();
    let style_book = ii::book_style_image(out, refs, Some(source))
        .map(|p| p.strip_prefix(out).unwrap_or(p.as_path()).to_string_lossy().replace('\\', "/"));
    // Generated image: the picture it uses, inside Interactive_Images/ (as the generated pictures' list gives them)
    let folder = ii::interactive_dir(out);
    let style_generated = ii::generated_style_image(out, refs)
        .map(|p| p.strip_prefix(&folder).unwrap_or(p.as_path()).to_string_lossy().replace('\\', "/"));
    // Pick characters (PySide6 / Flet): every glossary entry of any type, ticked when it gets a
    // profile and art now (the pick, or the filter and Max characters)
    // and the glossary gender of each (PySide6 entry_genders: '' = unknown)
    let ticked: HashSet<String> = ii::selected_glossary_reference_characters(entries, &s, refs).into_iter().collect();
    let links = ii::pick_links(entries);
    let pool: Vec<Value> = ii::pick_pool(entries)
        .into_iter()
        .flat_map(|(name, kind)| {
            let checked = ticked.contains(&name);
            let gender = index.gender(&name);
            let row = json!({"name": name, "kind": kind, "ticked": checked, "gender": gender});
            // the other names of a character (Relations Tracker links): under the main one, one tick for all
            let others: Vec<Value> = links
                .get(&name)
                .into_iter()
                .flatten()
                .map(|(other, kind)| {
                    json!({"name": other, "kind": kind, "ticked": checked, "gender": gender, "main": name})
                })
                .collect();
            std::iter::once(row).chain(others)
        })
        .collect();
    json!({
        "pick": {
            "pool": pool,
            "picked": refs.picked.is_some(),
            "state": ii::pick_state_text(entries, &s, refs),
        },
        "characters": characters,
        // the words of the "Not a visible thing" mark and its button, the same in every GUI
        "not_visible_label": ii::NOT_VISIBLE_LABEL,
        "not_visible_clear_label": ii::NOT_VISIBLE_CLEAR_LABEL,
        "not_visible_tooltip": ii::NOT_VISIBLE_TOOLTIP,
        "narrator": refs.narrator_name(),
        "style": refs.style,
        "book_images": books,
        "style_book": style_book,
        "style_generated": style_generated,
        "style_generated_none": ii::STYLE_GENERATED_NONE,
        "style_reference": s.style_reference,
        "style_reference_label": ii::style_reference_label(&s.style_reference),
        "style_reference_options": ii::style_reference_options(&s).iter().map(|(v, l)| json!({"value": v, "label": l})).collect::<Vec<_>>(),
        "style_reference_hint": ii::STYLE_REFERENCE_HINT,
        // Replace art ▾: Your own image… / From the book's images… / From generated images…; a choice with no
        // pictures is greyed out and the note says why
        "replace_art": {
            "choices": art::REPLACE_ART_CHOICES.iter().map(|(v, l, tip)| json!({"value": v, "label": l, "tip": tip})).collect::<Vec<_>>(),
            "has_book": !own.is_empty(),
            "has_generated": !generated.is_empty(),
            // From generated images…'s picker: each picture (inside Interactive_Images/) and its caption
            "generated": generated
                .iter()
                .map(|i| json!({"rel": i.file, "caption": i.caption(), "stamp": picture_version(&folder.join(&i.file))}))
                .collect::<Vec<_>>(),
            "picker_titles": {"book": art::REPLACE_ART_PICKER_BOOK, "generated": art::REPLACE_ART_PICKER_GENERATED},
            "note": art::replace_art_note(&replace_art_empty(own.is_empty(), generated.is_empty())),
        },
    })
}

/// The Replace art choices with no pictures to pick (the book's, the generated ones).
fn replace_art_empty(no_book: bool, no_generated: bool) -> Vec<&'static str> {
    let mut empty = Vec::new();
    if no_book {
        empty.push(art::REPLACE_ART_BOOK);
    }
    if no_generated {
        empty.push(art::REPLACE_ART_GENERATED);
    }
    empty
}

/// **Replace art** (`name`, `source`: own | book | generated; `paths` for own, `rels` for the others): the pictures
/// are checked (a book picture is one of [`ii::book_images`], relative to the output folder; a generated one is one
/// of [`art::generated_pictures`], relative to `Interactive_Images/`), copied in as the character's own pictures,
/// and the drawn ones go to the art history: one new version. Returns the added pictures.
fn replace_art_edit(out: &Path, source: &Path, refs: &mut ii::References, body: &Value) -> Result<Vec<String>, String> {
    let name = body.get("name").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if name.is_empty() {
        return Err("A character name is needed".into());
    }
    let list = |k: &str| -> Vec<String> {
        body.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect()).unwrap_or_default()
    };
    let paths: Vec<PathBuf> = match body.get("source").and_then(Value::as_str).unwrap_or("") {
        art::REPLACE_ART_OWN => list("paths").into_iter().map(PathBuf::from).collect(),
        art::REPLACE_ART_BOOK => {
            let books = ii::book_images(out, Some(source));
            list("rels")
                .iter()
                .map(|rel| {
                    let full = out.join(safe_rel(rel).ok_or("Invalid picture")?);
                    if books.contains(&full) { Ok(full) } else { Err("That picture is not one of the book's own pictures".to_string()) }
                })
                .collect::<Result<_, String>>()?
        }
        art::REPLACE_ART_GENERATED => {
            let made: HashSet<String> = art::generated_pictures(out, refs).into_iter().map(|i| i.file).collect();
            list("rels")
                .iter()
                .map(|rel| {
                    safe_rel(rel).ok_or("Invalid picture")?;
                    if made.contains(rel) { Ok(ii::interactive_dir(out).join(rel)) } else { Err("That picture is not one of the generated images".to_string()) }
                })
                .collect::<Result<_, String>>()?
        }
        _ => return Err("The source is own, book or generated".into()),
    };
    if paths.is_empty() {
        return Err("No picture chosen".into());
    }
    let (added, errors) = refs.replace_art(out, &name, &paths);
    if added.is_empty() {
        return Err(errors.join("\n"));
    }
    Ok(added)
}

async fn references_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (out, source) = book_output(&st2, &folder)?;
        let cfg = st2.config.get_all().unwrap_or_default();
        let (entries, note) = book_entries(&st2, &folder, &out, &cfg);
        let guard = ii::references_lock();
        let mut refs = ii::References::load(&out);
        // profiles saved before the "type" field get theirs (PySide6 ReferencesEditor._render_cards)
        if ii::migrate_profile_types(&mut refs, &entries, &ii::Settings::from_map(&cfg).entry_types) {
            refs.save(&out).map_err(|e| e.to_string())?;
        }
        drop(guard);
        let mut answer = references_json(&out, &source, &refs, &cfg, &entries);
        answer["glossary_note"] = json!(note);
        Ok(answer)
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "References failed"),
    }
}

/// Pick characters' Most frequent order (PySide6 `count_pick_mentions`): how often the book's source text (else
/// its translated chapters) mentions each entry of the list, every spelling and alias counted. The list asks for it
/// after it opens and shows glossary order with "counting…" until the answer comes; cached per book.
async fn pick_frequency_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (out, source) = book_output(&st2, &folder)?;
        let cfg = st2.config.get_all().unwrap_or_default();
        let (entries, _) = book_entries(&st2, &folder, &out, &cfg);
        let translated: Vec<PathBuf> = match st2.db.get_book(&folder).ok().flatten() {
            Some(book) => ii::book_chapters(&st2.progress, &book)
                .unwrap_or_default()
                .into_iter()
                .filter(|c| c.translation_completed())
                .map(|c| c.path)
                .collect(),
            None => Vec::new(),
        };
        let spellings = ii::pick_spellings(&entries);
        let (counts, kind) = ii::pick_frequencies(&out, &source, &translated, &spellings);
        let names: Vec<String> = spellings.iter().map(|(n, _)| n.clone()).collect();
        Ok(json!({
            "counts": counts,
            "order": ii::frequency_order(&names, &counts),
            "kind": kind,
        }))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Counting failed"),
    }
}

/// One edit of `references.json` (`action`: set_profile, add_image, remove_image, add_character,
/// remove_character, set_style_book, set_style_generated, set_pick, clear_pick, set_narrator, clear_not_visible, set_priority, and the art
/// edits of [`art_edit`]). Answers with the references after the edit.
async fn references_edit_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let (out, source) = book_output(&st2, &text("folder"))?;
        let cfg = st2.config.get_all().unwrap_or_default();
        let (entries, note) = book_entries(&st2, &text("folder"), &out, &cfg);
        // a card job saves its results meanwhile
        let guard = ii::references_lock();
        let mut refs = ii::References::load(&out);
        let name = text("name");
        let mut added = Vec::new();
        let mut card = String::new();
        let character = (!name.trim().is_empty()).then(|| name.trim().to_string());
        match text("action").as_str() {
            "set_profile" => {
                let who = character.ok_or("A character name is needed")?;
                refs.set_profile_from(&who, &text("text"), "edited");
            }
            "add_image" => {
                let path = PathBuf::from(text("path"));
                match character.as_deref() {
                    // a character's own image is one art undo step
                    Some(who) => {
                        let out2 = out.clone();
                        refs.art_change(&out, who, art::ART_STEP_ADD_OWN, |r| r.add_reference_image(&out2, &path, Some(who)))
                            .map_err(|e| e.to_string())?;
                    }
                    None => {
                        refs.add_reference_image(&out, &path, None).map_err(|e| e.to_string())?;
                    }
                }
            }
            "remove_image" => {
                let rel = text("rel");
                safe_rel(&rel).ok_or("Invalid picture")?;
                refs.remove_reference_image(&out, &rel);
            }
            "add_character" => {
                let who = character.ok_or("A character name is needed")?;
                card = refs.add_typed_character(&entries, &who);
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
            "set_style_generated" => {
                // `rel`: one of the generated pictures (inside Interactive_Images/), stored relative to the output folder
                let rel = text("rel");
                let rel_path = safe_rel(&rel).ok_or("Invalid picture")?;
                let full = ii::interactive_dir(&out).join(rel_path);
                if !ii::generated_style_images(&out, &refs).iter().any(|p| *p == full) {
                    return Err("That picture is not one of the book's generated pictures".into());
                }
                refs.style_generated = Some(ii::style_generated_rel(&out, &full));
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
            // a card's Ask again: the "Not a visible thing" mark is cleared (the next Auto Expand Profiles or Generate
            // profile asks the text model about the entry again)
            "clear_not_visible" => {
                let who = character.ok_or("A character name is needed")?;
                refs.set_not_visible(&who, false);
            }
            "set_priority" => {
                let who = character.ok_or("A character name is needed")?;
                let value = body.get("value").and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))).unwrap_or(0);
                refs.set_character_priority(&who, value);
            }
            "replace_art" => added = replace_art_edit(&out, &source, &mut refs, &body)?,
            other => art_edit(&out, &mut refs, other, &body)?,
        }
        refs.save(&out).map_err(|e| e.to_string())?;
        drop(guard);
        let mut answer = references_json(&out, &source, &refs, &cfg, &entries);
        if !added.is_empty() {
            // Replace art: the pictures its Create reference sheet question is about
            answer["added"] = json!(added);
        }
        if !card.is_empty() {
            // + Add character…: the card to go to (the typed name may be another spelling of it)
            answer["character"] = json!(card);
        }
        answer["glossary_note"] = json!(note);
        Ok(answer)
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "References edit failed"),
    }
}

/// The picture `rel` of the character `name` (`body`), checked: a safe path on that card.
fn card_picture(refs: &ii::References, body: &Value, name_key: &str, rel_key: &str) -> Result<(String, String), String> {
    let name = body.get(name_key).and_then(Value::as_str).unwrap_or("").trim().to_string();
    let rel = body.get(rel_key).and_then(Value::as_str).unwrap_or("").to_string();
    if name.is_empty() {
        return Err("A character name is needed".into());
    }
    safe_rel(&rel).ok_or("Invalid picture")?;
    if !refs.character_pictures(&name).iter().any(|(r, _)| *r == rel) {
        return Err(format!("That picture is not one of {name}'s pictures"));
    }
    Ok((refs.char_key(&name), rel))
}

/// The art edits of a card, the viewer and the gallery, each one art undo step (PySide6 card
/// picture menu): delete_picture (`name`, `rel`, or `pictures`: `[{name, rel}]` from the gallery),
/// rename_picture (`text`; '' restores the label), move_picture (`delta` -1 / +1), set_picture_order
/// (`rels`, a drag), undo_art and redo_art; and the versions: previous_version, next_version and use_version
/// (`index`, from the versions gallery). A rename or a reorder edits the current version.
fn art_edit(out: &Path, refs: &mut ii::References, action: &str, body: &Value) -> Result<(), String> {
    match action {
        "delete_picture" => {
            let list: Vec<Value> = match body.get("pictures").and_then(Value::as_array) {
                Some(items) => items.clone(),
                None => vec![body.clone()],
            };
            let checked: Vec<(String, String)> =
                list.iter().map(|item| card_picture(refs, item, "name", "rel")).collect::<Result<_, _>>()?;
            for (name, rel) in checked {
                refs.delete_picture(out, &name, &rel);
            }
        }
        "rename_picture" => {
            let (name, rel) = card_picture(refs, body, "name", "rel")?;
            let text = body.get("text").and_then(Value::as_str).unwrap_or("").to_string();
            refs.art_change(out, &name, art::ART_STEP_RENAME, |r| r.rename_picture(&rel, &text));
        }
        "move_picture" => {
            let (name, rel) = card_picture(refs, body, "name", "rel")?;
            let delta = body.get("delta").and_then(Value::as_i64).unwrap_or(0).signum();
            refs.art_change(out, &name, art::ART_STEP_REORDER, |r| r.move_picture(&name, &rel, delta));
        }
        "set_picture_order" => {
            let name = body.get("name").and_then(Value::as_str).unwrap_or("").trim().to_string();
            if name.is_empty() {
                return Err("A character name is needed".into());
            }
            let rels: Vec<String> = body
                .get("rels")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
                .unwrap_or_default();
            let key = refs.char_key(&name);
            refs.art_change(out, &key, art::ART_STEP_REORDER, |r| r.set_picture_order(&key, &rels));
        }
        "undo_art" | "redo_art" => {
            let name = body.get("name").and_then(Value::as_str).unwrap_or("").trim().to_string();
            if name.is_empty() {
                return Err("A character name is needed".into());
            }
            let done = if action == "undo_art" { refs.undo_art(out, &name) } else { refs.redo_art(out, &name) };
            if done.is_none() {
                return Err(if action == "undo_art" { "Nothing to undo" } else { "Nothing to redo" }.into());
            }
        }
        "previous_version" | "next_version" | "use_version" => {
            let name = body.get("name").and_then(Value::as_str).unwrap_or("").trim().to_string();
            if name.is_empty() {
                return Err("A character name is needed".into());
            }
            let changed = match action {
                "previous_version" => refs.previous_art_version(out, &name),
                "next_version" => refs.next_art_version(out, &name),
                _ => {
                    let index = body.get("index").and_then(Value::as_u64).ok_or("A version number is needed")? as usize;
                    let (current, count) = refs.art_version_position(&name);
                    if index >= count {
                        return Err("No such version".into());
                    }
                    index == current || refs.switch_art_version(out, &name, index)
                }
            };
            if !changed {
                return Err(match action {
                    "previous_version" => "This is the first version",
                    "next_version" => "This is the last version",
                    _ => "That version could not be shown",
                }
                .into());
            }
        }
        other => return Err(format!("Unknown action '{other}'")),
    }
    Ok(())
}

/// A card picture's **Regenerate sheet** (`folder`, `name`, `rel`) or **Regenerate sheet from…**
/// (`parent`: the drawn sheet to draw it from, stored as its parent): the card's job (working…, Stop).
async fn regenerate_sheet_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
    let (folder, name, rel) = (text("folder"), text("name"), text("rel"));
    let parent = Some(text("parent")).filter(|p| !p.is_empty());
    if name.is_empty() {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "A character name is needed");
    }
    if safe_rel(&rel).is_none() || parent.as_deref().is_some_and(|p| safe_rel(p).is_none()) {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Invalid picture");
    }
    // checked before the job starts: a drawn sheet of the card, and a parent that is offered
    if let Ok((out, _)) = book_output(&st, &folder) {
        let refs = ii::References::load(&out);
        if !refs.character_images(&name).1.contains(&rel) {
            return err_resp(StatusCode::UNPROCESSABLE_ENTITY, format!("That picture is not a reference sheet of {name}"));
        }
        if let Some(p) = &parent {
            if !refs.sheet_parent_choices(&name, &rel).iter().any(|(r, _)| r == p) {
                return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "That sheet cannot be the one it is drawn from");
            }
        }
    }
    match st.jobs.submit_regenerate_sheet_job(folder, name, rel, parent) {
        Ok(info) => Json(info).into_response(),
        Err(e) => err_resp(StatusCode::CONFLICT, e.to_string()),
    }
}

/// The gallery's pictures (`folder`): the chapter pictures and the characters' pictures; with `versions_of` (View
/// versions) the pictures of every art version of that character.
async fn gallery_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let versions_of = body.get("versions_of").and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty()).map(String::from);
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (out, _) = book_output(&st2, &folder)?;
        let refs = ii::References::load(&out);
        // View versions: one character's art versions only
        match versions_of.as_deref() {
            Some(name) => Ok(versions_gallery_json(&out, &refs, name)),
            None => Ok(gallery_json(&out, &refs)),
        }
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Gallery failed"),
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

/// **Generate profile / Generate art / Add additional art** of one card or of all the selected cards at once
/// (`folder`, `names`, `step`: `profile` | `art` | `additional`): one job, one request per entry, in parallel (batch
/// mode decides how many at a time), each result saved as it arrives. Answers with the job; its progress, the Stop
/// (`/api/jobs/stop`) and the end are those of any job. `missing: true` instead of `names`: **Generate references**, what
/// the characters the settings select still lack.
async fn generate_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let names: Vec<String> = body
        .get("names")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(|n| ii::norm_space(n)).filter(|n| !n.is_empty()).collect())
        .unwrap_or_default();
    let Some(step) = body.get("step").and_then(Value::as_str).and_then(ii::CardStep::parse) else {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "The step is profile, art, both or additional");
    };
    let missing = body.get("missing").and_then(Value::as_bool).unwrap_or(false);
    if names.is_empty() && !missing {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "A character name is needed");
    }
    // Regenerate art ▾: how many versions to draw (1 = Regenerate art as before)
    let versions = body.get("versions").and_then(Value::as_u64).unwrap_or(1).clamp(1, art::MAX_REGENERATE_VERSIONS as u64) as usize;
    match st.jobs.submit_card_references_job(folder, (!missing).then_some(names), step, versions) {
        Ok(info) => Json(info).into_response(),
        Err(e) => err_resp(StatusCode::CONFLICT, e.to_string()),
    }
}

/// **📋 Create Reference sheet** (`folder`, `path`: your picture): starts the job that draws a reference sheet of the
/// character in it; done, the sheet is in the Expanded references and its path is the job's output.
async fn create_sheet_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
    let picture = PathBuf::from(text("path"));
    if !ii::is_reference_image(&picture) {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "The file is not a PNG, JPEG or WebP picture");
    }
    match st.jobs.submit_create_sheet_job(text("folder"), picture) {
        Ok(info) => Json(info).into_response(),
        Err(e) => err_resp(StatusCode::CONFLICT, e.to_string()),
    }
}

/// The checked pictures of [`card_sheet_route`]: `(relative path, the part to send)`, each one of `name`'s own.
fn card_sheet_pictures(refs: &ii::References, name: &str, body: &Value) -> Result<Vec<(String, Option<ii::CropBox>)>, String> {
    if name.is_empty() {
        return Err("A character name is needed".into());
    }
    let own = refs.character_images(name).0;
    let mut out: Vec<(String, Option<ii::CropBox>)> = Vec::new();
    for item in body.get("pictures").and_then(Value::as_array).into_iter().flatten() {
        let rel = item.get("rel").and_then(Value::as_str).unwrap_or("");
        safe_rel(rel).ok_or("Invalid picture")?;
        if !own.iter().any(|p| p == rel) {
            return Err(format!("That picture is not one of {name}'s own pictures"));
        }
        if !out.iter().any(|(r, _)| r == rel) {
            out.push((rel.into(), item.get("box").and_then(ii::coerce_crop_box)));
        }
    }
    if out.is_empty() { Err("No picture chosen".into()) } else { Ok(out) }
}

/// **📋 Create reference sheet…** of a card's own pictures (`folder`, `name`, `pictures`: `[{rel, box}]`, `box` the part
/// to send, for this request only): the card's job; each sheet takes the place of its picture.
async fn card_sheet_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let text = |k: &str| body.get(k).and_then(Value::as_str).unwrap_or("").trim().to_string();
    let (folder, name) = (text("folder"), text("name"));
    let pictures = book_output(&st, &folder).and_then(|(out, _)| card_sheet_pictures(&ii::References::load(&out), &name, &body));
    let pictures = match pictures {
        Ok(pictures) => pictures,
        Err(e) => return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    match st.jobs.submit_card_sheets_job(folder, name, pictures) {
        Ok(info) => Json(info).into_response(),
        Err(e) => err_resp(StatusCode::CONFLICT, e.to_string()),
    }
}

/// **✨ Expand Art style reference** (`folder`, `count`): starts the job that draws `count` (1) new pictures in the selected
/// art style; each is one of the Expanded references, which are the art style then; their paths are the job's outputs.
async fn expand_style_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let count = body.get("count").and_then(Value::as_u64).unwrap_or(1) as usize;
    match st.jobs.submit_expand_style_job(folder, count) {
        Ok(info) => Json(info).into_response(),
        Err(e) => err_resp(StatusCode::CONFLICT, e.to_string()),
    }
}

/// What an Interactive Images run of the book (`folder`) would make (`{chapters, characters}`: the numbers in its
/// question; `characters` get their missing profile or reference picture first).
async fn pending_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(Value::as_str).unwrap_or("").to_string();
    let count = tokio::task::spawn_blocking(move || {
        let book = st.db.get_book(&folder).ok().flatten()?;
        let chapters = ii::book_chapters(&st.progress, &book).ok()?;
        let cfg = st.config.get_all().unwrap_or_default();
        let out = Path::new(&book.output_folder);
        let (entries, _) = book_entries(&st, &folder, out, &cfg);
        Some((ii::pending_chapter_count(&chapters, &cfg, out), ii::missing_reference_count(&entries, &cfg, out)))
    })
    .await;
    match count {
        Ok(Some((chapters, characters))) => Json(json!({"chapters": chapters, "characters": characters})).into_response(),
        Ok(None) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Book not found"),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Counting failed"),
    }
}

/// A picture for the editors' thumbnails: `rel` inside `Interactive_Images/` (`references/...`),
/// or (`book=1`) relative to the output folder (the book's own pictures), or (`builtin=VALUE`) a
/// built-in art-style picture, or (`style=CHOICE`, `crop=1` for its crop) the Art style reference picture.
/// `thumb=N`: a reduced copy at most N pixels on its long side (made once per state of the file).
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
        } else if lc.ends_with(".gif") {
            "image/gif"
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
    let query = q.clone();
    let found = tokio::task::spawn_blocking(move || {
        let path = picture_file(&st, &query)?;
        if !(query.contains_key("style") && query.get("crop").is_some_and(|c| c == "1")) {
            return Ok(path);
        }
        let crops = ii::Settings::from_map(&st.config.get_all().unwrap_or_default()).style_reference_crops;
        Ok(match ii::style_reference_crop(&crops, &path) {
            Some(found) => ii::cropped_style_reference(&path, found),
            None => path,
        })
    })
    .await
    .unwrap_or_else(|_| Err((StatusCode::NOT_FOUND, "No such picture".to_string())));
    match found {
        Ok(path) => send_picture(path, &q, mime).await,
        Err((status, message)) => err_resp(status, message),
    }
}

/// The file of the picture a [`picture_route`] query names, whole (not its crop or its reduced copy).
fn picture_file(st: &AppState, q: &HashMap<String, String>) -> Result<PathBuf, (StatusCode, String)> {
    let missing = || (StatusCode::NOT_FOUND, "No such picture".to_string());
    if let Some(value) = q.get("builtin") {
        return ii::builtin_style_reference_path(value).ok_or_else(missing);
    }
    let folder = q.get("folder").cloned().unwrap_or_default();
    if let Some(choice) = q.get("style") {
        return style_original(st, &folder, choice).ok_or_else(missing);
    }
    let rel = q.get("rel").cloned().unwrap_or_default();
    let rel_path = safe_rel(&rel).ok_or((StatusCode::BAD_REQUEST, "Invalid picture".to_string()))?;
    let (out, _) = book_output(st, &folder).map_err(|e| (StatusCode::NOT_FOUND, e))?;
    let version_of = q.get("version_of").map(|n| n.trim()).filter(|n| !n.is_empty());
    let full = if q.get("book").map(|v| v == "1").unwrap_or(false) {
        out.join(rel_path)
    } else if let Some(name) = version_of {
        // a picture of one of the character's art versions: the card's file or the art history folder's
        art::version_picture_path(&out, name, &rel)
    } else {
        ii::interactive_dir(&out).join(rel_path)
    };
    let gif = rel.to_ascii_lowercase().ends_with(".gif") && full.is_file(); // GIF mode's chapter pictures
    if gif || ii::is_reference_image(&full) { Ok(full) } else { Err(missing()) }
}

/// **💾 Save image…** of the viewer: the picture `picture` (a [`picture_route`] query) written to `target` as it is.
async fn save_picture_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let query: HashMap<String, String> = body
        .get("picture")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
        .collect();
    let target = PathBuf::from(body.get("target").and_then(Value::as_str).unwrap_or("").trim());
    let res = tokio::task::spawn_blocking(move || {
        let source = picture_file(&st, &query)?;
        save_picture(&source, &target).map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))
    })
    .await;
    match res {
        Ok(Ok(path)) => Json(json!({"path": path})).into_response(),
        Ok(Err((status, message))) => err_resp(status, message),
        Err(_) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "The picture could not be saved"),
    }
}

/// Write `source`'s bytes unchanged to `target`.
fn save_picture(source: &Path, target: &Path) -> Result<String, String> {
    if !target.is_absolute() {
        return Err("A full path is needed".into());
    }
    // read first: the target may be the picture itself
    let data = std::fs::read(source).map_err(|e| format!("The picture could not be read: {e}"))?;
    std::fs::write(target, data).map_err(|e| format!("The picture could not be saved: {e}"))?;
    Ok(target.to_string_lossy().into_owned())
}

/// The picture file `full` (its reduced copy with `thumb=N`).
async fn send_picture(mut full: PathBuf, q: &HashMap<String, String>, mime: impl Fn(&str) -> &'static str) -> Response {
    // decoding is processor work: a few at a time, so a gallery of 130 pictures leaves the app responsive
    static DECODES: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);
    if let Some(edge) = q.get("thumb").and_then(|t| t.parse::<u32>().ok()) {
        let edge = edge.clamp(64, 2048);
        let path = full.clone();
        let _slot = DECODES.acquire().await;
        let small = tokio::task::spawn_blocking(move || {
            ii::prune_thumbnails();
            ii::picture_thumbnail(&path, edge)
        })
        .await;
        if let Ok(Some(small)) = small {
            full = small;
        }
    }
    // a versioned URL (`v` = file size and change time) names one state of the file: it can be kept
    let cache = if q.get("v").is_some_and(|v| !v.is_empty()) { "private, max-age=31536000, immutable" } else { "no-cache" };
    let kind = mime(&full.to_string_lossy());
    match tokio::fs::read(&full).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, kind), (header::CACHE_CONTROL, cache)], bytes).into_response(),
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
            // a stored copy of an earlier built-in text reads as the current one (an edited text stays)
            let value = cfg
                .get(key)
                .and_then(Value::as_str)
                .map(|stored| ii::upgrade_prompt(key, stored.to_string()))
                .unwrap_or_else(|| default.clone());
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
        assert_eq!(fields.len(), 10);
        let object = fields.iter().find(|f| f.0 == "interactive_images_object_reference_prompt").unwrap();
        assert_eq!((object.1, &object.2), ("Object art", &ii::DEFAULT_OBJECT_REFERENCE_PROMPT.to_string()));
        assert!(object.3.iter().all(|p| object.2.contains(&format!("{{{p}}}"))));
        assert!(object.3.contains(&"character_profile"));
        let profile = fields.iter().find(|f| f.0 == "interactive_images_object_profile_prompt").unwrap();
        assert_eq!((profile.1, &profile.2), ("Object profile", &ii::DEFAULT_OBJECT_PROFILE_PROMPT.to_string()));
        assert_eq!(profile.3, &["character_name", "glossary_entry", "passages"]);
        assert!(profile.3.iter().all(|p| profile.2.contains(&format!("{{{p}}}"))));
        // it sits right after the character profile, like PySide6's tabs
        let at = |key: &str| fields.iter().position(|f| f.0 == key).unwrap();
        assert_eq!(at("interactive_images_object_profile_prompt"), at("interactive_images_profile_prompt") + 1);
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
    fn a_not_a_visible_thing_has_a_card_with_the_mark_and_the_words() {
        let tmp = tempfile::tempdir().unwrap();
        let mut refs = ii::References::default();
        refs.set_profile("Mira", "Tall.");
        refs.set_not_visible("Lantern", true);
        let v = references_json(tmp.path(), &tmp.path().join("book.epub"), &refs, &Map::new(), &[]);
        let marks: Vec<(String, bool)> = v["characters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c["name"].as_str().unwrap().to_string(), c["not_visible"].as_bool().unwrap()))
            .collect();
        assert_eq!(marks, vec![("Mira".to_string(), false), ("Lantern".to_string(), true)]);
        // the profile's type: a character (no glossary entry: added by hand) and the Other of the mark
        let kinds: Vec<&str> = v["characters"].as_array().unwrap().iter().map(|c| c["profile_type"].as_str().unwrap()).collect();
        assert_eq!(kinds, vec!["Character", "Other"]);
        assert_eq!(v["not_visible_label"], "Not a visible thing");
        assert_eq!(v["not_visible_clear_label"], "Ask again");
        assert_eq!(v["not_visible_tooltip"], ii::NOT_VISIBLE_TOOLTIP);
        // a profile written later (it is a thing after all) leaves one card
        refs.set_profile("Lantern", "A paper lantern.");
        let v = references_json(tmp.path(), &tmp.path().join("book.epub"), &refs, &Map::new(), &[]);
        assert_eq!(v["characters"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn the_stored_first_pass_object_prompt_is_listed_as_the_current_text() {
        let old = ii::upgrade_prompt("interactive_images_object_reference_prompt", ii::OLD_OBJECT_REFERENCE_PROMPT.to_string());
        assert_eq!(old, ii::DEFAULT_OBJECT_REFERENCE_PROMPT);
        let mine = "Draw {character_name}.".to_string();
        assert_eq!(ii::upgrade_prompt("interactive_images_object_reference_prompt", mine.clone()), mine);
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
    fn a_picture_drawn_again_under_its_name_has_another_stamp_and_its_size() {
        // the header of a PNG of 30 x 40 (the size is read from it)
        let png: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x1e\0\0\0\x28\x08\x02\0\0\0\x66\x71\xdd\x45\0\0\0\0IDAT\x35\xaf\x06\x1e";
        let tmp = tempfile::tempdir().unwrap();
        let pic = tmp.path().join("own.png");
        std::fs::write(&pic, png).unwrap();
        let mut refs = ii::References::default();
        let rel = refs.add_reference_image(tmp.path(), &pic, Some("Mira")).unwrap();
        let first = gallery_json(tmp.path(), &refs)["items"][0].clone();
        assert_eq!((first["width"].as_u64(), first["height"].as_u64()), (Some(30), Some(40)));
        std::fs::write(ii::interactive_dir(tmp.path()).join(&rel), [png, b"more".as_slice()].concat()).unwrap();
        let again = gallery_json(tmp.path(), &refs)["items"][0].clone();
        assert_eq!(first["file"], again["file"]);
        assert_ne!(first["stamp"], again["stamp"]);
        assert_eq!(card_pictures(&ii::interactive_dir(tmp.path()), &refs, "Mira")[0]["stamp"], again["stamp"]);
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
        assert_eq!(card("Mira")["raw_name"], "Mira-raw");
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
        assert_eq!(items.len(), 18);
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
    fn the_art_edits_make_versions_and_the_card_lists_its_pictures_in_order() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let profile = r#"{"appearance": {"hair": "silver"}, "outfits": [{"name": "uniform", "clothes": "blazer", "shoes": "", "accessories": ["headband"], "when": ""}, {"name": "armour", "clothes": "plate", "shoes": "", "accessories": [], "when": ""}], "accessories": [{"item": "headband", "worn_on": "head", "when": ""}], "comment": ""}"#;
        let mut refs = ii::References::default();
        refs.set_profile("Mira", profile);
        let plan = ii::sheet_plan(profile, None);
        let mut rels = Vec::new();
        for (order, sheet) in plan.iter().enumerate() {
            let rel = refs.add_generated_image(out, "Mira", format!("{order}").as_bytes(), "png").unwrap();
            refs.record_sheet(&rel, sheet, order);
            rels.push(rel);
        }
        art_edit(out, &mut refs, "rename_picture", &json!({"name": "mira", "rel": rels[2], "text": "Plate"})).unwrap();
        art_edit(out, &mut refs, "move_picture", &json!({"name": "Mira", "rel": rels[2], "delta": -1})).unwrap();
        let v = references_json(out, &out.join("book.epub"), &refs, &Map::new(), &[]);
        let card = v["characters"][0].clone();
        let pics = card["pictures"].as_array().unwrap();
        assert_eq!(pics[1]["rel"], rels[2].as_str());
        assert_eq!(pics[1]["label"], "Plate");
        assert_eq!(pics[1]["title"], "Mira — Plate (2 / 3)");
        assert_eq!(pics[0]["first_sheet"], true);
        assert_eq!(pics[0]["parent_choices"], json!([]));
        assert_eq!(pics[0]["can_left"], false);
        assert_eq!(pics[2]["can_right"], false);
        assert_eq!(pics[1]["parent"], rels[0].as_str());
        // a rename and a reorder edit the current version: still one version
        assert_eq!(card["version_text"], "v1 / 1");
        assert_eq!(card["previous_version_tip"], "This is the first version");
        // the dragged order (in place), then a delete from the gallery: a new version
        art_edit(out, &mut refs, "set_picture_order", &json!({"name": "Mira", "rels": [rels[1], rels[0]]})).unwrap();
        art_edit(out, &mut refs, "delete_picture", &json!({"pictures": [{"name": "Mira", "rel": rels[0]}]})).unwrap();
        assert_eq!(refs.character_pictures("Mira").len(), 2);
        let v = references_json(out, &out.join("book.epub"), &refs, &Map::new(), &[]);
        let card = v["characters"][0].clone();
        assert_eq!((card["version_text"].as_str(), card["version_index"].as_u64(), card["version_count"].as_u64()), (Some("v2 / 2"), Some(1), Some(2)));
        assert!(card["previous_version_tip"].as_str().unwrap().starts_with("Show v1 (First art, 3 sheets"), "{}", card["previous_version_tip"]);
        assert_eq!(card["next_version_tip"], "This is the last version");
        assert_eq!(art_edit(out, &mut refs, "next_version", &json!({"name": "Mira"})), Err("This is the last version".into()));
        art_edit(out, &mut refs, "previous_version", &json!({"name": "Mira"})).unwrap();
        assert_eq!(refs.character_pictures("Mira").len(), 3);
        assert_eq!(refs.picture_name(&rels[2]), "Plate");
        assert_eq!(art_edit(out, &mut refs, "previous_version", &json!({"name": "Mira"})), Err("This is the first version".into()));
        art_edit(out, &mut refs, "use_version", &json!({"name": "Mira", "index": 1})).unwrap();
        assert_eq!(refs.character_pictures("Mira").len(), 2);
        assert_eq!(art_edit(out, &mut refs, "use_version", &json!({"name": "Mira", "index": 5})), Err("No such version".into()));
        art_edit(out, &mut refs, "next_version", &json!({"name": "Mira"})).unwrap_err();
        art_edit(out, &mut refs, "use_version", &json!({"name": "Mira", "index": 0})).unwrap();
        // View versions: every picture of both versions, the current one marked, served from the history folder too
        let vg = versions_gallery_json(out, &refs, "mira");
        let items = vg["items"].as_array().unwrap();
        assert_eq!(items.len(), 3 + 2);
        assert!(items.iter().all(|i| i["kind"] == "version" && i["key"] == "__versions__|Mira"));
        assert_eq!(items.iter().filter(|i| i["current"] == true).count(), 3);
        assert_eq!(vg["chapters"][0]["label"], "Mira: art versions");
        assert_eq!((vg["version_index"].as_u64(), vg["version_count"].as_u64()), (Some(0), Some(2)));
        for i in items {
            assert!(art::version_picture_path(out, "Mira", i["file"].as_str().unwrap()).is_file());
        }
        // a picture of another card, or outside the folder, is refused
        assert!(art_edit(out, &mut refs, "delete_picture", &json!({"name": "Tomas", "rel": rels[1]})).is_err());
        assert!(art_edit(out, &mut refs, "rename_picture", &json!({"name": "Mira", "rel": "../x.png", "text": "x"})).is_err());
        // the gallery lists the sheets under "Reference sheets"
        let g = gallery_json(out, &refs);
        assert_eq!(g["items"].as_array().unwrap().len(), 3);
        assert!(g["items"].as_array().unwrap().iter().all(|i| i["kind"] == "sheet" && i["key"] == art::GALLERY_SHEETS_KEY));
        assert!(g["items"].as_array().unwrap().iter().any(|i| i["caption"] == "Mira (Plate)"));
        assert_eq!(g["characters"], json!(["Mira"]));
        assert_eq!(g["chapters"], json!([]));
    }

    #[test]
    fn replace_art_takes_checked_pictures_and_retires_the_drawn_ones() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let source = out.join("book.epub");
        let mut refs = ii::References::default();
        refs.set_profile("Mira", "Silver hair.");
        let drawn = refs.add_generated_image(out, "Mira", &png(), "png").unwrap();
        // no book pictures, one generated (the drawn sheet): the book choice is greyed out and the note says why
        let v = references_json(out, &source, &refs, &Map::new(), &[]);
        assert_eq!(v["replace_art"]["has_book"], false);
        assert_eq!(v["replace_art"]["has_generated"], true);
        assert_eq!(v["replace_art"]["generated"][0]["rel"], drawn.as_str());
        assert_eq!(v["replace_art"]["note"], "This book has no pictures of its own");
        assert_eq!(v["replace_art"]["choices"].as_array().unwrap().len(), 3);
        // a picture that is not one of the generated ones, or a bad source, is refused
        let bad = json!({"name": "Mira", "source": "generated", "rels": ["references/other.png"]});
        assert!(replace_art_edit(out, &source, &mut refs, &bad).is_err());
        assert!(replace_art_edit(out, &source, &mut refs, &json!({"name": "Mira", "source": "book", "rels": ["../x.png"]})).is_err());
        assert!(replace_art_edit(out, &source, &mut refs, &json!({"name": "Mira", "source": "web", "rels": [drawn]})).is_err());
        // the drawn sheet picked: copied in as Mira's own picture, the drawn one goes to the history
        let added = replace_art_edit(out, &source, &mut refs, &json!({"name": "Mira", "source": "generated", "rels": [drawn]})).unwrap();
        let (user, now_drawn) = refs.character_images("Mira");
        assert_eq!((&user, now_drawn.len()), (&added, 0));
        // Create reference sheet: of the card's own pictures only, each once, with the part to send
        let body = |rel: &str| json!({"pictures": [{"rel": rel, "box": [0, 0, 0.5, 1]}, {"rel": rel}]});
        assert_eq!(card_sheet_pictures(&refs, "Mira", &body(&added[0])).unwrap(), [(added[0].clone(), Some([0.0, 0.0, 0.5, 1.0]))]);
        let whole = json!({"pictures": [{"rel": added[0], "box": [0, 0, 1, 1]}]});
        assert_eq!(card_sheet_pictures(&refs, "Mira", &whole).unwrap(), [(added[0].clone(), None)]);
        assert!(card_sheet_pictures(&refs, "Mira", &body(&drawn)).is_err());
        assert!(card_sheet_pictures(&refs, "Mira", &json!({})).is_err());
        assert_eq!(refs.art_version_text("Mira"), "v2 / 2");
        // a book picture (relative to the output folder)
        std::fs::create_dir_all(out.join("images")).unwrap();
        std::fs::write(out.join("images").join("cover.png"), png()).unwrap();
        let books = ii::book_images(out, Some(&source));
        if let Some(first) = books.first() {
            let rel = first.strip_prefix(out).unwrap().to_string_lossy().replace('\\', "/");
            replace_art_edit(out, &source, &mut refs, &json!({"name": "Mira", "source": "book", "rels": [rel]})).unwrap();
            assert_eq!(refs.character_images("Mira").0.len(), 2);
        }
    }

    fn png() -> Vec<u8> {
        // the PNG signature: what the picture check reads
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(&[0; 16]);
        bytes
    }

    #[test]
    fn the_gallery_gives_a_chapter_pictures_versions_and_switching_one_copies_it() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let folder = ii::interactive_dir(out);
        std::fs::create_dir_all(folder.join(art::PICTURE_VERSIONS_FOLDER)).unwrap();
        let mut one = png();
        one.extend_from_slice(b"one");
        let mut two = png();
        two.extend_from_slice(b"two");
        std::fs::write(folder.join("ch1_img1.png"), &two).unwrap();
        std::fs::write(folder.join("picture_versions/ch1_img1_v1.png"), &one).unwrap();
        std::fs::write(folder.join("picture_versions/ch1_img1_v2.png"), &two).unwrap();
        let progress = json!({"chapters": {"ch1": {"chapter": 1, "images": [{"file": "ch1_img1.png", "status": "completed",
            "prompt": "p", "version": 1, "versions": [
                {"file": "picture_versions/ch1_img1_v1.png", "made": art::PICTURE_MADE_FIRST, "made_time": "2026-12-21T10:00:00"},
                {"file": "picture_versions/ch1_img1_v2.png", "made": art::PICTURE_MADE_REGENERATE, "made_time": "2026-12-21T10:05:00"}]}]}}});
        std::fs::write(ii::progress_path(out), progress.to_string()).unwrap();
        let g = gallery_json(out, &ii::References::default());
        let item = &g["items"][0];
        assert_eq!((item["picture_version"].as_u64(), item["picture_versions"].as_u64()), (Some(1), Some(2)));
        assert!(item["version"].is_null(), "not an art version tile");
        assert_eq!(g["regenerate_image"]["label"], "🔄 Regenerate image");
        assert_eq!(
            g["regenerate_image"]["tip"],
            "Draw this picture again from its own prompt, ratio and reference images; the old picture is kept as a version"
        );
        art::switch_picture_version(out, "ch1_img1.png", 0).unwrap();
        assert_eq!(std::fs::read(folder.join("ch1_img1.png")).unwrap(), one);
        assert_eq!(gallery_json(out, &ii::References::default())["items"][0]["picture_version"], 0);
        // only a file directly in Interactive_Images/
        assert_eq!(chapter_picture_name(&json!({"file": "ch1_img1.png"})).as_deref(), Some("ch1_img1.png"));
        assert!(chapter_picture_name(&json!({"file": "../x.png"})).is_none());
        assert!(chapter_picture_name(&json!({"file": "references/m.png"})).is_none());
    }

    #[test]
    fn delete_removes_the_picture_its_figure_its_record_and_its_versions() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let folder = ii::interactive_dir(out);
        std::fs::create_dir_all(folder.join(art::PICTURE_VERSIONS_FOLDER)).unwrap();
        for f in ["ch1_img1.png", "ch1_img2.png", "picture_versions/ch1_img1_v1.png", "picture_versions/ch1_img1_v2.png"] {
            std::fs::write(folder.join(f), png()).unwrap();
        }
        let chapter = "<html><body><p>One.</p><figure data-glx=\"img\"><img src=\"Interactive_Images/ch1_img1.png\" alt=\"\"/></figure><p>Two.</p><figure data-glx=\"img\"><img src=\"Interactive_Images/ch1_img2.png\" alt=\"\"/></figure></body></html>";
        std::fs::write(out.join("response_001.html"), chapter).unwrap();
        let progress = json!({"chapters": {"response_001.html": {"chapter": 1, "classes": [], "images": [
            {"file": "ch1_img1.png", "status": "completed", "prompt": "p", "version": 1, "versions": [
                {"file": "picture_versions/ch1_img1_v1.png", "made": art::PICTURE_MADE_FIRST, "made_time": ""},
                {"file": "picture_versions/ch1_img1_v2.png", "made": art::PICTURE_MADE_REGENERATE, "made_time": ""}]},
            {"file": "ch1_img2.png", "status": "completed", "prompt": "q"}]}}});
        std::fs::write(ii::progress_path(out), progress.to_string()).unwrap();
        // the gallery: Go to chapter's file and the Delete question
        let g = gallery_json(out, &ii::References::default());
        assert_eq!(g["items"][0]["chapter_path"], json!(out.join("response_001.html").to_string_lossy()));
        assert_eq!(
            g["delete_question"],
            "Delete 1 image(s)?\nThe image files are deleted and their figures are removed from the chapter files (the text stays as it is)."
        );
        // the request: a chapter file name and a picture directly in Interactive_Images/ only
        let items = delete_items(&json!({"items": [
            {"key": "response_001.html", "file": "ch1_img1.png"},
            {"key": "../x.html", "file": "ch1_img2.png"},
            {"key": "response_001.html", "file": "../ch1_img2.png"}]}));
        assert_eq!(items, vec![("response_001.html".to_string(), "ch1_img1.png".to_string())]);
        let result = art::delete_gallery_images(out, &items, &|key: &str| out.join(key));
        assert_eq!(delete_result_json(&result), json!({"deleted": 1, "chapters": 1, "skipped": []}));
        let html = std::fs::read_to_string(out.join("response_001.html")).unwrap();
        assert!(!html.contains("ch1_img1.png") && html.contains("ch1_img2.png") && html.contains("One.") && html.contains("Two."));
        assert!(!folder.join("ch1_img1.png").exists() && folder.join("ch1_img2.png").exists());
        assert!(!folder.join("picture_versions/ch1_img1_v1.png").exists() && !folder.join("picture_versions/ch1_img1_v2.png").exists());
        let left = gallery_json(out, &ii::References::default());
        assert_eq!(left["items"].as_array().unwrap().len(), 1);
        assert_eq!(left["items"][0]["file"], "ch1_img2.png");
        // the last picture of a chapter with no classes: its entry goes (the chapter shows as not built)
        let result = art::delete_gallery_images(out, &[("response_001.html".into(), "ch1_img2.png".into())], &|key: &str| out.join(key));
        assert_eq!(result.deleted, 1);
        let data: Value = serde_json::from_str(&std::fs::read_to_string(ii::progress_path(out)).unwrap()).unwrap();
        assert!(data["chapters"].get("response_001.html").is_none());
    }

    #[test]
    fn the_fix_window_lists_the_built_in_presets_first_then_yours() {
        let mut cfg = Map::new();
        let v = fix_presets_json(&cfg);
        let presets = v["presets"].as_array().unwrap();
        assert_eq!(presets.len(), 7);
        assert_eq!(presets[0]["name"], "Find and fix mistakes");
        assert_eq!(presets[0]["builtin"], true);
        assert_eq!(v["last"], "Find and fix mistakes");
        let (stored, name) = ii::save_fix_preset(&cfg, "  my   fix ", "Fix the sword.").unwrap();
        assert_eq!(name, "my fix");
        cfg.insert(ii::FIX_USER_PRESETS_KEY.into(), stored);
        cfg.insert(ii::FIX_LAST_PRESET_KEY.into(), json!("my fix"));
        let v = fix_presets_json(&cfg);
        assert_eq!(v["presets"][7], json!({"name": "my fix", "text": "Fix the sword.", "builtin": false, "default": null, "edited": false}));
        assert_eq!(v["last"], "my fix");
        assert_eq!(ii::save_fix_preset(&cfg, "Hands and fingers", "x").unwrap_err(), "'Hands and fingers' is a built-in preset; save your text under another name");
        assert_eq!(ii::save_fix_preset(&cfg, " ", "x").unwrap_err(), "A preset needs a name");
        assert_eq!(ii::save_fix_preset(&cfg, "a", " ").unwrap_err(), "The preset text is empty");
        assert!(ii::delete_fix_preset(&cfg, "Hands and fingers").is_none());
        cfg.insert(ii::FIX_USER_PRESETS_KEY.into(), ii::delete_fix_preset(&cfg, "my fix").unwrap());
        assert_eq!(fix_presets_json(&cfg)["presets"].as_array().unwrap().len(), 7);
        assert_eq!(fix_presets_json(&cfg)["last"], "Find and fix mistakes");
    }

    #[test]
    fn a_built_in_fix_preset_is_edited_in_place_and_reset_to_default() {
        let mut cfg = Map::new();
        let default = "Fix the hands: each hand has five fingers and a natural shape. Keep everything else the same.";
        let v = fix_presets_json(&cfg);
        assert_eq!(v["presets"][1], json!({"name": "Hands and fingers", "text": default, "builtin": true, "default": default, "edited": false}));
        assert_eq!((v["reset_label"].as_str(), v["reset_tip"].as_str()), (Some("Reset to default"), Some("Put this built-in preset's own text back")));
        // 💾 Save on a built-in: your text under its own name, in PySide6's setting and shape
        let (key, value) = ii::set_fix_preset_text(&cfg, "Hands and fingers", "Five fingers on each hand.").unwrap();
        assert_eq!(key, "interactive_images_fix_builtin_overrides");
        assert_eq!(value, json!({"Hands and fingers": "Five fingers on each hand."}));
        cfg.insert(key.into(), value);
        let v = fix_presets_json(&cfg);
        assert_eq!(v["presets"][1]["text"], "Five fingers on each hand.");
        assert_eq!(v["presets"][1]["edited"], true);
        assert_eq!(v["presets"][1]["default"], default);
        assert_eq!(v["presets"][3]["edited"], false, "the others follow the built-in texts");
        assert_eq!(v["presets"].as_array().unwrap().len(), 7, "still a built-in, not a copy");
        // a PySide6 config with a stray name or a non-text value: ignored
        let mut odd = cfg.clone();
        odd.insert(ii::FIX_BUILTIN_OVERRIDES_KEY.into(), json!({"Gone": "x", "Face and eyes": 3, "Hands and fingers": "Mine."}));
        assert_eq!(Value::Object(ii::fix_builtin_overrides(&odd)), json!({"Hands and fingers": "Mine."}));
        // Reset to default: the edit is gone (Null once none is left: PySide6 drops the key)
        let (value, text) = ii::reset_fix_preset(&cfg, "Hands and fingers").unwrap();
        assert_eq!((value.clone(), text), (Value::Null, default));
        cfg.insert(ii::FIX_BUILTIN_OVERRIDES_KEY.into(), value);
        assert_eq!(fix_presets_json(&cfg)["presets"][1]["text"], default);
        assert!(ii::reset_fix_preset(&cfg, "mine").is_none());
        // the built-in text typed back drops the edit; empty text and unknown names are refused; yours is updated
        assert_eq!(ii::set_fix_preset_text(&cfg, "Hands and fingers", default).unwrap().1, Value::Null);
        assert_eq!(ii::set_fix_preset_text(&cfg, "Hands and fingers", " ").unwrap_err(), "The preset text is empty");
        assert_eq!(ii::set_fix_preset_text(&cfg, "Nobody", "x").unwrap_err(), "'Nobody' is not a preset");
        let (stored, _) = ii::save_fix_preset(&cfg, "Mine", "One.").unwrap();
        cfg.insert(ii::FIX_USER_PRESETS_KEY.into(), stored);
        assert_eq!(ii::set_fix_preset_text(&cfg, "Mine", "Two.").unwrap(), ("interactive_images_fix_user_presets", json!({"Mine": "Two."})));
    }

    #[test]
    fn the_style_choices_list_generated_image_with_its_picture() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let mut refs = ii::References::default();
        let v = references_json(out, &out.join("book.epub"), &refs, &Map::new(), &[]);
        let labels: Vec<&str> = v["style_reference_options"].as_array().unwrap().iter().map(|o| o["label"].as_str().unwrap()).collect();
        assert_eq!(labels[4..], ["Book's own image", "Generated image", "Your own image"]);
        assert!(v["style_generated"].is_null(), "no generated pictures");
        assert_eq!(v["style_generated_none"], "This book has no generated images");
        let folder = ii::interactive_dir(out);
        std::fs::create_dir_all(&folder).unwrap();
        for f in ["Glossarion_ch001_1.png", "Glossarion_ch002_1.png"] {
            std::fs::write(folder.join(f), png()).unwrap();
        }
        let progress = json!({"chapters": {
            "ch1": {"chapter": 1, "images": [{"file": "Glossarion_ch001_1.png", "status": "completed"}]},
            "ch2": {"chapter": 2, "images": [{"file": "Glossarion_ch002_1.png", "status": "completed"}]}}});
        std::fs::write(ii::progress_path(out), progress.to_string()).unwrap();
        // nothing picked: the first; picked: that one (stored relative to the output folder)
        assert_eq!(references_json(out, &out.join("book.epub"), &refs, &Map::new(), &[])["style_generated"], "Glossarion_ch001_1.png");
        refs.style_generated = Some("Interactive_Images/Glossarion_ch002_1.png".into());
        let v = references_json(out, &out.join("book.epub"), &refs, &Map::new(), &[]);
        assert_eq!(v["style_generated"], "Glossarion_ch002_1.png");
        assert_eq!(v["replace_art"]["generated"].as_array().unwrap().len(), 2, "the picker's list");
    }

    #[test]
    fn the_expanded_references_gallery_is_changed_and_stored() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = glossarion_core::config::ConfigStore::new(glossarion_core::db::Db::open_in_memory().unwrap());
        let file = |name: &str| {
            let path = tmp.path().join(name);
            std::fs::write(&path, png()).unwrap();
            path.to_string_lossy().into_owned()
        };
        let (a, b, gone) = (file("a.png"), file("b.png"), tmp.path().join("gone.png").to_string_lossy().into_owned());
        // an earlier version's one picture is the gallery
        cfg.patch(json!({"interactive_images_style_reference_expanded_path": a}).as_object().unwrap()).unwrap();
        let v = change_expanded_references(&cfg, &json!({})).unwrap();
        assert_eq!((&v["items"][0]["label"], &v["items"][0]["on"], &v["items"][0]["available"]), (&json!("Expanded"), &json!(true), &json!(true)));
        let v = change_expanded_references(&cfg, &json!({"action": "add", "paths": [b, a, gone]})).unwrap();
        assert_eq!((v["items"].as_array().unwrap().len(), &v["refused"]), (2, &json!([gone])));
        assert_eq!(v["items"][1]["label"], "Your picture");
        let v = change_expanded_references(&cfg, &json!({"action": "set_on", "paths": [a], "on": false})).unwrap();
        assert_eq!(v["settings"]["interactive_images_style_reference_expanded_path"], json!(b), "the newest in the rotation");
        assert_eq!(cfg.get_all().unwrap()["interactive_images_style_reference_expanded"], v["settings"]["interactive_images_style_reference_expanded"]);
        // a listed picture added again is ticked again, and stays what and where it is
        let v = change_expanded_references(&cfg, &json!({"action": "add", "paths": [a]})).unwrap();
        assert_eq!((v["items"].as_array().unwrap().len(), &v["items"][0]["on"], &v["items"][0]["kind"]), (2, &json!(true), &json!("expanded")));
        // removed from the list only; the emptied gallery is not the art style any more
        cfg.patch(json!({"interactive_images_style_reference": "expanded"}).as_object().unwrap()).unwrap();
        let v = change_expanded_references(&cfg, &json!({"action": "remove", "paths": [a, b]})).unwrap();
        assert!(v["items"].as_array().unwrap().is_empty() && Path::new(&a).is_file());
        assert_eq!(cfg.get_all().unwrap()["interactive_images_style_reference_expanded_path"], "");
        assert_eq!((&v["settings"]["interactive_images_style_reference"], &cfg.get_all().unwrap()["interactive_images_style_reference"]),
            (&json!(ii::STYLE_REFERENCE_DEFAULT), &json!(ii::STYLE_REFERENCE_DEFAULT)));
        assert!(change_expanded_references(&cfg, &json!({"action": "nope"})).is_err());
    }

    #[test]
    fn a_saved_picture_is_the_original_byte_for_byte() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("a.png");
        std::fs::write(&source, png()).unwrap();
        let target = tmp.path().join("copy.png");
        save_picture(&source, &target).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), png());
        // over itself: it stays whole; no folder or no full path: said
        save_picture(&source, &source).unwrap();
        assert_eq!(std::fs::read(&source).unwrap(), png());
        assert!(save_picture(&source, &tmp.path().join("none").join("x.png")).unwrap_err().starts_with("The picture could not be saved"));
        assert!(save_picture(&source, Path::new("x.png")).is_err());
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
