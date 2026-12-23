use crate::{err_resp, AppState};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, patch, post};
use axum::{Json, Router};
use glossarion_core::glossary_history;
use glossarion_core::profiles;
use glossarion_core::sdlxliff::{self, SdlxliffSegment};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Mount all Desktop UI parity routes onto the Axum router.
pub fn attach_parity_routes(router: Router<AppState>) -> Router<AppState> {
    router
        // Settings taxonomy & backups
        .route("/api/taxonomy", get(get_taxonomy))
        .route("/api/config/reset-category", post(reset_category))
        .route("/api/config/backups", get(list_backups))
        .route("/api/config/backups/restore", post(restore_backup))
        .route("/api/config/export", get(export_config))
        .route("/api/config/import", post(import_config))
        // Translation profiles
        .route("/api/profiles", get(get_profiles).post(save_profile))
        .route("/api/profiles/{name}", delete(delete_profile))
        .route("/api/profiles/switch", post(switch_profile))
        // Glossary profiles & per-book summary/sync/attach
        .route(
            "/api/glossary/profiles",
            get(get_glossary_profiles).post(save_glossary_profile),
        )
        .route(
            "/api/glossary/profiles/{name}",
            delete(delete_glossary_profile),
        )
        .route(
            "/api/glossary/profiles/switch",
            post(switch_glossary_profile),
        )
        // Placeholder Text editor (PySide6's "Edit placeholder text…" dialog)
        .route("/api/glossary/placeholders", post(glossary_placeholders))
        .route("/api/glossary/summary", get(glossary_summary))
        .route("/api/glossary/sync-book", post(glossary_sync_book))
        .route("/api/glossary/attach", post(glossary_attach))
        // Glossary diff history (adapted from Legacy PR #320/#321)
        .route("/api/glossary/history", get(glossary_history_list))
        .route("/api/glossary/history/toggle", post(glossary_history_toggle))
        .route(
            "/api/glossary/history/settings",
            post(glossary_history_settings),
        )
        .route(
            "/api/glossary/history/compare",
            post(glossary_history_compare),
        )
        .route(
            "/api/glossary/history/restore",
            post(glossary_history_restore),
        )
        .route("/api/glossary/history/clear", post(glossary_history_clear))
        // Model management
        .route("/api/models/custom", post(add_custom_model))
        .route("/api/models/remove", post(remove_model))
        .route("/api/models/restore", post(restore_models))
        // Key pools
        .route("/api/keys/pools", get(get_key_pools))
        .route("/api/keys/pools/export", get(export_key_pools))
        .route("/api/keys/pools/import", post(import_key_pools))
        .route("/api/keys/pools/transcription/local-entry", post(ensure_local_transcription))
        .route("/api/keys/pools/{id}/toggle", patch(toggle_key_pool))
        .route("/api/keys/pools/{id}/reorder", post(reorder_pool_key))
        .route("/api/keys/pools/{id}/entry", post(add_pool_key))
        .route(
            "/api/keys/pools/{id}/entry/{index}",
            patch(update_pool_key).delete(delete_pool_key),
        )
        .route("/api/keys/test", post(test_api_key))
        // Progress file editor
        .route(
            "/api/progress/file",
            get(get_progress_file).put(save_progress_file),
        )
        // QA Studio
        .route("/api/qa/chapters", get(qa_chapters))
        .route("/api/qa/diff", get(qa_diff))
        .route("/api/qa/fix", post(qa_fix))
        .route("/api/qa/allow_alias", post(qa_allow_alias))
        // EPUB validation
        .route("/api/epub/validate", post(epub_validate))
        // SDLXLIFF review modal
        .route("/api/sdlxliff/open", post(sdlxliff_open))
        .route("/api/sdlxliff/piece", get(sdlxliff_piece))
        // save-row, undo-row, flag-inaccurate, mt-preview, mt-inject and mt-settings are in
        // sdlxliff_review.rs
        .route("/api/sdlxliff/save-notepad", post(sdlxliff_save_notepad))
        // Tools & Manga
        .route("/api/tools/payloads/info", get(payloads_info))
        .route("/api/tools/payloads/summary", post(payloads_summary))
        .route("/api/manga/pages", get(manga_pages).post(manga_pages_for_files))
        .route("/api/manga/options", get(manga_options))
        .route("/api/manga/image", get(manga_image))
        .route("/api/manga/save_translation", post(manga_save_translation))
        .route("/api/manga/translate_page", post(manga_translate_page))
        .route("/api/manga/models", get(manga_models_list))
        .route("/api/manga/models/download", post(manga_models_download))
        .route("/api/manga/models/{id}", delete(manga_models_delete))
        // Runtime dependencies (ONNX Runtime + default models), downloaded only when the user asks
        .route("/api/manga/deps", get(manga_deps_status))
        .route("/api/manga/deps/download", post(manga_deps_download))
        .route("/api/manga/deps/cancel", post(manga_deps_cancel))
        // Glossary Name Check: what NER needs (status line + Install) and the existing-output review
        .route("/api/glossary-names/ner", get(ner_status))
        .route("/api/glossary-names/ner/install", post(ner_install))
        .route("/api/glossary-names/ner/cancel", post(ner_cancel))
        .route("/api/glossary-names/review", get(glossary_name_review))
        .route("/api/glossary-names/apply", post(glossary_name_apply))
        .route("/api/glossary-names/preview", post(glossary_name_preview))
        .route("/api/glossary-names/report", get(glossary_name_report))
        // Interactive job answer hook
        .route("/api/jobs/{id}/answer", post(answer_job))
}

// ---------------------------------------------------------------------------
// Taxonomy & Config Backups
// ---------------------------------------------------------------------------
async fn get_taxonomy(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let new_levels = glossarion_providers::gemini_levels::all_levels().split_off(glossarion_providers::gemini_levels::LEVELS.len());
    (
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        taxonomy_with_levels(&new_levels),
    )
        .into_response()
}

/// The settings taxonomy, with the thinking levels the poll found in Google's table added to the
/// Gemini Thinking Effort list (`_add_new_thinking_levels`).
fn taxonomy_with_levels(new_levels: &[String]) -> std::borrow::Cow<'static, str> {
    fn add(value: &mut Value, new_levels: &[String]) {
        match value {
            Value::Object(map) => {
                if map.get("key").and_then(Value::as_str) == Some("thinking_level") {
                    if let Some(choices) = map.get_mut("choices").and_then(Value::as_array_mut) {
                        choices.extend(new_levels.iter().map(|level| {
                            json!([level, format!("{}{}", level[..1].to_ascii_uppercase(), &level[1..])])
                        }));
                    }
                }
                map.values_mut().for_each(|child| add(child, new_levels));
            }
            Value::Array(items) => items.iter_mut().for_each(|child| add(child, new_levels)),
            _ => {}
        }
    }
    let text = glossarion_core::taxonomy::json();
    if new_levels.is_empty() {
        return text.into();
    }
    let Ok(mut taxonomy) = serde_json::from_str::<Value>(text) else {
        return text.into();
    };
    add(&mut taxonomy, new_levels);
    taxonomy.to_string().into()
}

async fn reset_category(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let category = body
        .get("category")
        .or_else(|| body.get("category_id"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    match st.config.reset_category(category) {
        Ok((reset, cfg)) => {
            Json(json!({ "reset": reset, "state": {}, "config": cfg })).into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn list_backups(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let mut backups = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&st.paths.backups_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if p.is_file() && !name.starts_with('.') {
                let meta = p.metadata().ok();
                let mtime = meta
                    .as_ref()
                    .and_then(|m| m.modified().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs_f64());
                backups.push(json!({
                    "name": name,
                    "mtime": mtime,
                    "size": meta.map(|m| m.len()),
                }));
            }
        }
    }
    backups.sort_by(|a, b| {
        let ma = a.get("mtime").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let mb = b.get("mtime").and_then(|v| v.as_f64()).unwrap_or(0.0);
        mb.partial_cmp(&ma).unwrap_or(std::cmp::Ordering::Equal)
    });
    Json(json!({ "backups": backups })).into_response()
}

async fn restore_backup(
    State(st): State<AppState>,
    headers: HeaderMap,
    body: Option<Json<Value>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let name_opt = body
        .as_ref()
        .and_then(|Json(v)| v.get("name").and_then(|s| s.as_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match st.config.restore_backup(name_opt) {
        Ok((restored, config)) => {
            Json(json!({ "restored": restored, "config": config })).into_response()
        }
        Err(e) => err_resp(StatusCode::NOT_FOUND, e.to_string()),
    }
}

async fn export_config(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let redact = matches!(
        q.get("redact").map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes")
    );
    let settings = if redact {
        st.config.get_all_masked()
    } else {
        st.config.get_all()
    };
    match settings {
        Ok(map) => Json(json!({
            "schema_version": 2,
            "app": "glossarion-rust",
            "exported_at": chrono::Utc::now().to_rfc3339(),
            "redacted": redact,
            "count": map.len(),
            "settings": map,
        }))
        .into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn import_config(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    // `{ import_request: { config? | source_path?, key_file?, fernet_key? } }`: the desktop's
    // Import Config. It names the picked file (so Glossarion's key file next to it is found) and,
    // when the user picked one, Glossarion's key file or key text.
    let mut source_dir: Option<std::path::PathBuf> = None;
    let mut explicit_keys: Vec<glossarion_core::fernet::FernetKey> = Vec::new();
    let import_request: Option<Map<String, Value>> =
        body.get("import_request").and_then(|v| v.as_object()).cloned();
    let body: Value = match import_request {
        None => body,
        Some(req) => {
            if let Some(kf) = req.get("key_file").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                match glossarion_core::fernet::read_key_file(std::path::Path::new(kf.trim())) {
                    Some(k) => explicit_keys.push(k),
                    None => {
                        return err_resp(
                            StatusCode::BAD_REQUEST,
                            format!("{kf} is not a Glossarion encryption key file (.glossarion_key / glossarion_key.txt)"),
                        )
                    }
                }
            }
            if let Some(text) = req.get("fernet_key").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                match glossarion_core::fernet::FernetKey::parse(text.as_bytes(), "the chosen key file") {
                    Some(k) => explicit_keys.push(k),
                    None => {
                        return err_resp(
                            StatusCode::BAD_REQUEST,
                            "The chosen file is not a Glossarion encryption key file (.glossarion_key / glossarion_key.txt)",
                        )
                    }
                }
            }
            let source = req.get("source_path").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty());
            if let Some(p) = source {
                source_dir = std::path::Path::new(p.trim()).parent().map(|d| d.to_path_buf());
            }
            match (req.get("config"), source) {
                (Some(cfg), _) => cfg.clone(),
                (None, Some(p)) => {
                    let text = match std::fs::read_to_string(p.trim()) {
                        Ok(t) => t,
                        Err(e) => return err_resp(StatusCode::BAD_REQUEST, format!("Can't read {p}: {e}")),
                    };
                    match serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')) {
                        Ok(v) => v,
                        Err(e) => return err_resp(StatusCode::BAD_REQUEST, format!("{p} is not JSON: {e}")),
                    }
                }
                (None, None) => {
                    return err_resp(StatusCode::BAD_REQUEST, "import_request needs config or source_path")
                }
            }
        }
    };
    // Accept either a Glossarion Rust v2 bundle (`{ settings: { ... } }`) or a flat legacy config.json object
    let incoming = body
        .get("settings")
        .and_then(|v| v.as_object())
        .or_else(|| body.as_object());
    let Some(map) = incoming else {
        return err_resp(
            StatusCode::BAD_REQUEST,
            "Expected a JSON config object or Glossarion Rust config bundle",
        );
    };
    if map.is_empty() {
        return err_resp(
            StatusCode::BAD_REQUEST,
            "Config bundle contains no settings",
        );
    }

    // Save a pre-import safety backup so updates/imports can never lose current config
    let _ = std::fs::create_dir_all(&st.paths.backups_dir);
    let backup_name = format!(
        "pre_import_{}.json",
        chrono::Utc::now().format("%Y%m%d_%H%M%S")
    );
    let backup_path = st.paths.backups_dir.join(&backup_name);
    if let Ok(current) = st.config.get_all() {
        if let Ok(pretty) = serde_json::to_string_pretty(&current) {
            let _ = std::fs::write(&backup_path, pretty);
        }
    }

    // Filter out masked secret placeholders so redacted exports never clobber real API keys
    let mut filtered = serde_json::Map::new();
    for (k, v) in map {
        if let Value::String(s) = v {
            if s.starts_with(glossarion_core::config::SECRET_MASK) {
                continue;
            }
        }
        filtered.insert(k.clone(), v.clone());
    }
    // Glossarion's `ENC:` keys: decrypt them with Glossarion's Fernet key (the one the user chose,
    // GLOSSARION_API_KEY_FERNET, the key file next to the picked config.json or PySide6's home
    // fallbacks). The ones no key decrypts are skipped, like the first-start import does, and
    // the answer names them so the user can choose the key file or enter them again.
    let keys = if glossarion_core::config::has_encrypted_values(&filtered) {
        glossarion_core::fernet::find_keys(source_dir.as_deref(), explicit_keys)
    } else {
        Vec::new()
    };
    let dec = glossarion_core::config::decrypt_encrypted_values(filtered, &keys);
    if !dec.skipped.is_empty() {
        tracing::warn!(
            "config import: no Glossarion key decrypts {} ENC: value(s): {}",
            dec.skipped.len(),
            dec.skipped.join(", ")
        );
    }
    let filtered = dec.settings;

    match st.config.patch(&filtered) {
        Ok(_) => Json(json!({
            "imported": filtered.len(),
            "backup": backup_name,
            "skipped_encrypted": dec.skipped,
            "decrypted": dec.decrypted,
            "key_source": dec.key_source,
        }))
        .into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

/// The Placeholder Text editor's data: every editable placeholder with its built-in and saved text,
/// its conditions (the body's unsaved `conditions` {name: [...]} in place of the saved ones), the
/// note, the condition pickers and whether it is active right now with the saved settings
/// (`GlossaryManager_GUI._open_placeholder_text_dialog`). The texts are saved like any setting
/// (`glossary_placeholder_texts`: {name: text, "@conditions": {name: [...]}}).
async fn glossary_placeholders(
    State(st): State<AppState>,
    headers: HeaderMap,
    body: Option<Json<Value>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    use glossarion_core::glossary_prompt as gp;
    let mut settings = gp::GlossaryPromptSettings::from_lookup(|key| st.config.get(key).ok().flatten());
    // The live custom columns, as the Glossary Manager shows them (description seeded while empty).
    settings.custom_fields = glossarion_core::glossary_output::configured_custom_fields(&st.config);
    let drafts = body
        .as_ref()
        .and_then(|Json(b)| b.get("conditions"))
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    Json(json!({ "items": gp::placeholder_editor_items(&settings, &drafts) })).into_response()
}

// ---------------------------------------------------------------------------
// Translation & Glossary Profiles
// ---------------------------------------------------------------------------
async fn get_profiles(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match profiles::list_profiles(&st.config) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SaveProfileBody {
    name: String,
    content: String,
    source_name: Option<String>,
}

async fn save_profile(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<SaveProfileBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match profiles::save_profile(
        &st.config,
        &body.name,
        &body.content,
        body.source_name.as_deref(),
    ) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn delete_profile(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match profiles::delete_profile(&st.config, &name) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SwitchProfileBody {
    name: String,
}

async fn switch_profile(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<SwitchProfileBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match profiles::switch_profile(&st.config, &body.name) {
        Ok((active, prompt)) => Json(json!({ "active": active, "prompt": prompt })).into_response(),
        Err(e) => err_resp(StatusCode::NOT_FOUND, e.to_string()),
    }
}

async fn get_glossary_profiles(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match profiles::list_glossary_profiles(&st.config) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SaveGlossaryProfileBody {
    name: String,
    content: String,
    bucket: Option<String>,
    source_name: Option<String>,
}

async fn save_glossary_profile(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<SaveGlossaryProfileBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match profiles::save_glossary_profile(
        &st.config,
        &body.name,
        &body.content,
        body.bucket.as_deref(),
        body.source_name.as_deref(),
    ) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn delete_glossary_profile(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match profiles::delete_glossary_profile(&st.config, &name, q.get("bucket").map(|s| s.as_str()))
    {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

#[derive(Deserialize)]
struct SwitchGlossaryProfileBody {
    name: String,
    bucket: Option<String>,
}

async fn switch_glossary_profile(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<SwitchGlossaryProfileBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match profiles::switch_glossary_profile(&st.config, &body.name, body.bucket.as_deref()) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn glossary_summary(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book_ref = q.get("book").cloned().unwrap_or_default();
    let matched_book = if book_ref.is_empty() {
        None
    } else {
        st.db.get_book(&book_ref).ok().flatten()
    };
    let (book_id, display_name) = match matched_book {
        Some(b) => (b.id, b.title),
        None => ("global".to_string(), "Global Glossary".to_string()),
    };
    let terms = st.glossary.list(&book_id).map(|r| r.len()).unwrap_or(0);
    Json(json!({
        "path": if terms > 0 { book_id } else { String::new() },
        "name": if terms > 0 { display_name } else { String::new() },
        "terms": terms,
        "mode": "sqlite",
    }))
    .into_response()
}

async fn glossary_sync_book(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book_ref = body.get("book").and_then(|v| v.as_str()).unwrap_or("");
    let matched_book = if book_ref.is_empty() {
        None
    } else {
        st.db.get_book(book_ref).ok().flatten()
    };
    let (book_id, display_name) = match matched_book {
        Some(b) => (b.id, b.title),
        None => ("global".to_string(), "Global Glossary".to_string()),
    };
    let terms = st.glossary.list(&book_id).map(|r| r.len()).unwrap_or(0);
    Json(json!({
        "path": if terms > 0 { book_id } else { String::new() },
        "name": if terms > 0 { display_name } else { String::new() },
        "terms": terms,
        "mode": "sqlite",
    }))
    .into_response()
}

async fn glossary_attach(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book_ref = body
        .get("book")
        .and_then(|v| v.as_str())
        .unwrap_or("global");
    let path_str = body
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let (book_id, display_name, out_dir) = crate::resolve_glossary_target(&st, book_ref);

    let st_bg = st.clone();
    let book_id_bg = book_id.clone();
    let path_str_bg = path_str.to_string();
    let out_dir_bg = out_dir.clone();
    let (added, total, did_update) = tokio::task::spawn_blocking(move || {
        let mut did = false;
        let mut added = 0usize;
        if path_str_bg == "global" && book_id_bg != "global" {
            added = st_bg.glossary.copy_to_book("global", &book_id_bg).unwrap_or(0);
            if let Some(ref dir) = out_dir_bg {
                let _ = st_bg.glossary.export_book_files(&book_id_bg, dir);
            }
            did = true;
        } else if !path_str_bg.is_empty() && Path::new(&path_str_bg).is_file() {
            let file = Path::new(&path_str_bg);
            if let Some(ref dir) = out_dir_bg {
                // The book's glossary is this file, as in a run (`apply_run_glossary`).
                let types = glossarion_core::glossary_output::custom_entry_types(&st_bg.config);
                let items = glossarion_core::glossary::parse_glossary_file_items_typed(file, &types);
                let loaded = items.and_then(|items| {
                    let terms: Vec<_> = items.into_iter().map(|(t, _)| t).collect();
                    st_bg.glossary.load_book_file(&book_id_bg, file, &terms, dir)
                });
                match loaded {
                    Ok(n) => {
                        added = n;
                        // A run does not load it again until it changes.
                        glossarion_core::glossary_files::remember_loaded_glossary(dir, file);
                    }
                    Err(e) => tracing::warn!("could not load {}: {e}", file.display()),
                }
            } else {
                added = st_bg.glossary.import_file(&book_id_bg, file).unwrap_or(0);
            }
            // "Load Glossary" for this input: `manual_glossary_map[source] = file` (PySide6
            // `_resolve_glossary_for_env`). `manual_glossary_path` is left alone: it applies to
            // every input without a map entry.
            if let Ok(Some(book)) = st_bg.db.get_book(&book_id_bg) {
                let mut map = match st_bg.config.get("manual_glossary_map").ok().flatten() {
                    Some(Value::Object(m)) => m,
                    _ => Map::new(),
                };
                map.insert(book.source_path.clone(), json!(path_str_bg));
                let mut values = Map::new();
                values.insert("manual_glossary_map".into(), Value::Object(map));
                let _ = st_bg.config.patch(&values);
            }
            did = true;
        }
        let total = st_bg.glossary.list(&book_id_bg).map(|r| r.len()).unwrap_or(0);
        (added, total, did)
    })
    .await
    .unwrap_or((0, 0, false));

    if did_update {
        st.bus
            .emit_glossary_updated("attach", &book_id, added, 0, total, vec![]);
    }

    let terms = total;
    Json(json!({
        "path": book_id,
        "name": Path::new(path_str)
            .file_name()
            .filter(|_| !path_str.is_empty() && path_str != "global")
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or(display_name),
        "terms": terms,
        "mode": "sqlite",
    }))
    .into_response()
}

// ---------------------------------------------------------------------------
// Custom Models
// ---------------------------------------------------------------------------
async fn add_custom_model(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if model.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Model ID cannot be empty");
    }
    let select = body.get("select").and_then(|v| v.as_bool()).unwrap_or(true);
    let mut custom = st
        .config
        .get_all()
        .ok()
        .and_then(|m| m.get("custom_models").and_then(|v| v.as_array()).cloned())
        .unwrap_or_default();
    if !custom.iter().any(|v| v.as_str() == Some(model)) {
        custom.push(Value::String(model.to_string()));
    }
    let mut updates = Map::new();
    updates.insert("custom_models".into(), Value::Array(custom));
    // An explicit re-add clears the model's deletion tombstone and joins the saved order.
    model_list_edit(&st, model, false, &mut updates);
    if select {
        updates.insert("model".into(), Value::String(model.to_string()));
    }
    let _ = st.config.patch(&updates);
    build_models_response(&st)
}

async fn remove_model(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let mut custom = st
        .config
        .get_all()
        .ok()
        .and_then(|m| m.get("custom_models").and_then(|v| v.as_array()).cloned())
        .unwrap_or_default();
    custom.retain(|v| v.as_str() != Some(model));
    let mut updates = Map::new();
    updates.insert("custom_models".into(), Value::Array(custom));
    // Removing a catalog model tombstones it so later polls do not bring it back.
    model_list_edit(&st, model, true, &mut updates);
    let _ = st.config.patch(&updates);
    build_models_response(&st)
}

async fn restore_models(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    // Restore removed models: the deletion tombstones are cleared.
    let mut updates = Map::new();
    updates.insert("model_manager_removed_models".into(), Value::Array(Vec::new()));
    let _ = st.config.patch(&updates);
    build_models_response(&st)
}

fn build_models_response(st: &AppState) -> Response {
    Json(crate::build_models_view(st, None)).into_response()
}

/// The Model Manager lists of Glossarion for one add (`remove = false`) or removal:
/// `model_manager_removed_models` (case-insensitive tombstones) and the saved order
/// `custom_model_list` (only edited when the user has one).
fn model_list_edit(st: &AppState, model: &str, remove: bool, updates: &mut Map<String, Value>) {
    let model = model.trim();
    if model.is_empty() {
        return;
    }
    let key = model.to_lowercase();
    let list = |k: &str| -> Option<Vec<Value>> {
        st.config.get(k).ok().flatten().and_then(|v| v.as_array().cloned())
    };
    let same = |v: &Value| v.as_str().is_some_and(|s| s.trim().to_lowercase() == key);
    let mut removed = list("model_manager_removed_models").unwrap_or_default();
    let had_tombstone = removed.iter().any(|v| same(v));
    removed.retain(|v| !same(v));
    if remove {
        removed.push(Value::String(model.to_string()));
    }
    if remove || had_tombstone {
        updates.insert("model_manager_removed_models".into(), Value::Array(removed));
    }
    if let Some(mut saved) = list("custom_model_list") {
        let present = saved.iter().any(|v| same(v));
        if remove && present {
            saved.retain(|v| !same(v));
            updates.insert("custom_model_list".into(), Value::Array(saved));
        } else if !remove && !present {
            saved.push(Value::String(model.to_string()));
            updates.insert("custom_model_list".into(), Value::Array(saved));
        }
    }
}

// ---------------------------------------------------------------------------
// Key Pools
// ---------------------------------------------------------------------------
async fn get_key_pools(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match profiles::list_key_pools(&st.config) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// Opening the Transcription pool: the free local Whisper entry is added when it has none.
async fn ensure_local_transcription(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let _guard = st.pool_lock.lock().unwrap();
    if let Err(e) = glossarion_translator::transcription::ensure_local_entry(&st.config) {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    match profiles::list_key_pools(&st.config) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn toggle_key_pool(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let _guard = st.pool_lock.lock().unwrap();
    let enabled = body
        .get("enabled")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    match profiles::toggle_key_pool(&st.config, &id, enabled) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn add_pool_key(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<Map<String, Value>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let _guard = st.pool_lock.lock().unwrap();
    match profiles::add_pool_key(&st.config, &id, &body) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn update_pool_key(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath((id, index)): AxumPath<(String, usize)>,
    Json(body): Json<Map<String, Value>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let _guard = st.pool_lock.lock().unwrap();
    match profiles::update_pool_key(&st.config, &id, index, &body) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn delete_pool_key(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath((id, index)): AxumPath<(String, usize)>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let _guard = st.pool_lock.lock().unwrap();
    match profiles::delete_pool_key(&st.config, &id, index) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn reorder_pool_key(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let _guard = st.pool_lock.lock().unwrap();
    let from = body.get("from").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let to = body.get("to").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    match profiles::reorder_pool_key(&st.config, &id, from, to) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn export_key_pools(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let redact = matches!(
        q.get("redact").map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes")
    );
    match profiles::export_key_pools(&st.config, redact) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn import_key_pools(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let _guard = st.pool_lock.lock().unwrap();
    match profiles::import_key_pools(&st.config, &body) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

/// `key_pool_service.UNTESTABLE_POOLS`: the key test is a chat request.
fn untestable_pool(pool_id: &str) -> Option<&'static str> {
    match pool_id {
        "tts" => Some("Audio / TTS keys need a speech request; the key test sends a chat request, which speech models reject."),
        "transcription" => Some(
            "Transcription keys need an audio request; the key test sends a chat request, which transcription models reject.",
        ),
        _ => None,
    }
}

async fn test_api_key(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let start = std::time::Instant::now();
    let pool_id = body
        .get("pool_id")
        .and_then(|v| v.as_str())
        .unwrap_or("main");
    if let Some(reason) = untestable_pool(pool_id) {
        return Json(json!({ "ok": false, "message": reason, "latency_ms": 0 })).into_response();
    }
    let index = body
        .get("index")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    let default_model = st
        .config
        .get_str("model")
        .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());

    let (api_key, provider_hint, model_hint, endpoint_override) = if pool_id != "main" {
        if let Some(idx) = index {
            match profiles::get_raw_pool_entry(&st.config, pool_id, idx) {
                Ok(Some(entry)) => (
                    entry.api_key,
                    entry.provider,
                    entry.model,
                    (!entry.custom_endpoint.is_empty()).then_some(entry.custom_endpoint),
                ),
                _ => return err_resp(StatusCode::NOT_FOUND, "Pool key entry not found"),
            }
        } else {
            return err_resp(StatusCode::BAD_REQUEST, "Missing key index");
        }
    } else {
        (
            st.config.get_str("api_key").unwrap_or_default(),
            String::new(),
            default_model.clone(),
            st.config
                .get_str_any(&["openai_base_url", "custom_endpoint"]),
        )
    };

    let (manifest, model_id) = {
        let reg = st.providers.lock().unwrap();
        reg.resolve_for_key(&provider_hint, &model_hint, &default_model)
    };

    let target_label = if let Some(ep) = &endpoint_override {
        format!("{} / {} ({ep})", manifest.name, model_id)
    } else {
        format!("{} / {}", manifest.name, model_id)
    };

    // Real minimal completion probe (avoids false positives on public `/models` catalogs!)
    let adapter = glossarion_providers::build_adapter(manifest.clone());
    let probe_req = glossarion_providers::CompletionRequest {
        model: model_id.clone(),
        api_key: api_key.clone(),
        base_url_override: endpoint_override.clone(),
        system_prompt: "Reply with OK.".into(),
        messages: vec![glossarion_providers::ChatMessage {
            role: "user".into(),
            content: "ping".into(),
        }],
        temperature: Some(0.0),
        // room for a reasoning model's thinking before its reply (16 left authnd/ replies empty)
        max_tokens: Some(1024),
        stream: false,
        read_timeout_secs: Some(25),
        ..Default::default()
    };

    let probe_res = if !model_id.trim().is_empty() {
        glossarion_providers::forget_sign_in_failures();
        let answer = match adapter.sign_in(&probe_req, true, None).await {
            Ok(()) => adapter.complete(probe_req).await,
            Err(e) => Err(e),
        };
        answer.map(|r| {
            format!(
                "Verified {} (reply: \"{}\")",
                target_label,
                r.text.trim().chars().take(32).collect::<String>()
            )
        })
    } else {
        adapter
            .list_models(&api_key, endpoint_override.as_deref())
            .await
            .map(|models| format!("Connected to {} ({} models)", target_label, models.len()))
    };

    let latency_ms = start.elapsed().as_millis();
    match probe_res {
        Ok(msg) => {
            if let Some(idx) = index {
                let _ = profiles::record_key_test_result(&st.config, pool_id, idx, true, &msg);
            }
            Json(json!({
                "ok": true,
                "message": msg,
                "latency_ms": latency_ms,
            }))
            .into_response()
        }
        Err(e) => {
            let msg = format!("{target_label} — {e}");
            if let Some(idx) = index {
                let _ = profiles::record_key_test_result(&st.config, pool_id, idx, false, &msg);
            }
            Json(json!({
                "ok": false,
                "message": msg,
                "latency_ms": latency_ms,
            }))
            .into_response()
        }
    }
}

// ---------------------------------------------------------------------------
// Progress File Editor
// ---------------------------------------------------------------------------
async fn get_progress_file(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = q.get("folder").cloned().unwrap_or_default();
    let key = q.get("key").cloned().unwrap_or_default();
    let Some(path) = resolve_chapter_file(&st, &folder, &key) else {
        return err_resp(StatusCode::NOT_FOUND, "Translated chapter file not found");
    };
    let content = std::fs::read_to_string(&path).unwrap_or_default();
    let notepad_text = glossarion_qa::split_paragraphs(&content).join("\n\n");
    let sdl_path = path.with_extension("sdlxliff");
    let has_sdl = sdl_path.is_file();
    let segments = if has_sdl {
        sdlxliff::read_sdlxliff(&sdl_path).unwrap_or_default()
    } else {
        Vec::new()
    };
    Json(json!({
        "folder": folder,
        "key": key,
        "path": path.to_string_lossy(),
        "name": path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        "content": content,
        "notepad_text": notepad_text,
        "sdlxliff_path": if has_sdl { sdl_path.to_string_lossy().into_owned() } else { String::new() },
        "has_sdlxliff": has_sdl,
        "segments": segments,
    }))
    .into_response()
}

async fn save_progress_file(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("");
    let key = body.get("key").and_then(|v| v.as_str()).unwrap_or("");
    let Some(path) = resolve_chapter_file(&st, folder, key) else {
        return err_resp(StatusCode::NOT_FOUND, "Translated chapter file not found");
    };
    let mode = body.get("mode").and_then(|v| v.as_str()).unwrap_or("raw");
    let content = if mode == "notepad" {
        let text = body
            .get("notepad_text")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let mut html =
            String::from("<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"/></head><body>\n");
        for para in text.split("\n\n") {
            let t = para.trim();
            if !t.is_empty() {
                html.push_str("<p>");
                html.push_str(
                    &t.replace('&', "&amp;")
                        .replace('<', "&lt;")
                        .replace('>', "&gt;"),
                );
                html.push_str("</p>\n");
            }
        }
        html.push_str("</body></html>\n");
        html
    } else {
        body.get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    };
    if let Err(e) = std::fs::write(&path, &content) {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    if let Some(segs_val) = body.get("segments") {
        if let Ok(segs) = serde_json::from_value::<Vec<SdlxliffSegment>>(segs_val.clone()) {
            if !segs.is_empty() {
                let _ = sdlxliff::write_sdlxliff(&path.with_extension("sdlxliff"), &segs);
            }
        }
    }
    Json(json!({
        "ok": true,
        "path": path.to_string_lossy(),
        "bytes": content.len(),
        "content": content,
    }))
    .into_response()
}

pub(crate) fn resolve_chapter_file(st: &AppState, folder: &str, key: &str) -> Option<PathBuf> {
    if let Ok(Some(book)) = st.db.get_book(folder) {
        if key == "metadata.json" {
            let meta = Path::new(&book.output_folder).join("metadata.json");
            if meta.is_file() {
                return Some(meta);
            }
        }
        if let Ok((_, chapters)) = st.progress.list_chapters(&book.id) {
            if let Some(ch) = chapters.iter().find(|c| c.key == key) {
                if !ch.output_file.is_empty() {
                    let joined = Path::new(&book.output_folder).join(&ch.output_file);
                    if joined.is_file() {
                        return Some(joined);
                    }
                    let direct = PathBuf::from(&ch.output_file);
                    if direct.is_file() {
                        return Some(direct);
                    }
                }
                let fallback = Path::new(&book.output_folder)
                    .join(format!("chapter_{:04}.html", ch.spine_index + 1));
                if fallback.is_file() {
                    return Some(fallback);
                }
            }
        }
    }
    let direct = Path::new(folder).join(key);
    if direct.is_file() {
        return Some(direct);
    }
    None
}

// ---------------------------------------------------------------------------
// QA Studio Endpoints
// ---------------------------------------------------------------------------
async fn qa_chapters(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = q.get("folder").cloned().unwrap_or_default();
    let book = match st.db.get_book(&folder) {
        Ok(Some(b)) => b,
        _ => {
            return Json(json!({
                "folder": folder,
                "latest_report": "",
                "flagged_count": 0,
                "issue_counts": {},
                "chapters": [],
            }))
            .into_response()
        }
    };

    let report_path = Path::new(&book.output_folder).join("qa_report.json");
    let saved_report: Option<glossarion_qa::QaScanReport> = std::fs::read_to_string(&report_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());

    let chapters = st
        .progress
        .list_chapters(&book.id)
        .map(|(_, c)| c)
        .unwrap_or_default();
    let mut issue_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut flagged_count = 0usize;
    let mut out_chapters = Vec::new();

    for ch in chapters {
        let rep = saved_report
            .as_ref()
            .and_then(|r| r.chapters.iter().find(|rc| rc.id == ch.key));
        let qa_failed = rep.map(|r| r.qa_failed).unwrap_or(ch.qa_failed);
        let issues = rep
            .map(|r| r.issues.clone())
            .unwrap_or_else(|| ch.qa_issues.clone());
        let issue_classes = rep.map(|r| r.issue_classes.clone()).unwrap_or_default();
        let issue_previews = rep.map(|r| r.issue_previews.clone()).unwrap_or_default();
        if qa_failed {
            flagged_count += 1;
        }
        for cls in &issue_classes {
            *issue_counts.entry(cls.clone()).or_insert(0) += 1;
        }
        out_chapters.push(json!({
            "id": ch.key,
            "title": ch.title,
            "status": ch.display_status(),
            "qa_failed": qa_failed,
            "qa_ignored": ch.is_qa_ignored(),
            "issue_count": issues.len(),
            "issues": issues,
            "issue_classes": issue_classes,
            "issue_previews": issue_previews,
            "output_file": ch.output_file,
        }));
    }

    Json(json!({
        "folder": book.output_folder,
        "latest_report": if report_path.is_file() { report_path.to_string_lossy().into_owned() } else { String::new() },
        "flagged_count": flagged_count,
        "issue_counts": issue_counts,
        "chapters": out_chapters,
    }))
    .into_response()
}

async fn qa_diff(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = q.get("folder").cloned().unwrap_or_default();
    let chapter = q.get("chapter").cloned().unwrap_or_default();
    let strict_terms = matches!(
        q.get("strict_terms").map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes")
    );
    let st_bg = st.clone();
    let diff = tokio::task::spawn_blocking(move || {
        build_qa_diff_with_opts(&st_bg, &folder, &chapter, strict_terms)
    })
    .await
    .unwrap_or_else(|_| glossarion_qa::QaDiffData {
        chapter_id: String::new(),
        trans_path: String::new(),
        paragraphs: Vec::new(),
        issues: Vec::new(),
        source_unit_count: 0,
        target_unit_count: 0,
    });
    Json(diff).into_response()
}

#[derive(Deserialize)]
struct QaFixBody {
    chapter: String,
    paragraph: usize,
    #[serde(default)]
    tr_end: Option<usize>,
    new_text: String,
    #[serde(default)]
    folder: String,
    #[serde(default)]
    strict_terms: bool,
}

async fn qa_fix(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<QaFixBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Some(trans_path) = resolve_chapter_file(&st, &body.folder, &body.chapter) else {
        return err_resp(StatusCode::NOT_FOUND, "Chapter translation file not found");
    };
    let end_idx = body.tr_end.unwrap_or(body.paragraph).max(body.paragraph);
    if let Err(e) =
        glossarion_qa::apply_paragraph_fix_range(&trans_path, body.paragraph, end_idx, &body.new_text)
    {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string());
    }
    let diff = build_qa_diff_with_opts(&st, &body.folder, &body.chapter, body.strict_terms);
    Json(diff).into_response()
}

#[derive(Deserialize)]
struct QaAllowAliasBody {
    chapter: String,
    source: String,
    alias: String,
    #[serde(default)]
    folder: String,
    #[serde(default)]
    strict_terms: bool,
}

async fn qa_allow_alias(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<QaAllowAliasBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let src = body.source.trim();
    let alias = body.alias.trim();
    if src.is_empty() || alias.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "source and alias are required");
    }
    let (book_id, _display_name, out_dir) = crate::resolve_glossary_target(&st, &body.folder);
    let mut target_book = book_id.clone();
    let mut terms = st.glossary.list(&target_book).unwrap_or_default();
    if !terms.iter().any(|t| t.source.trim().eq_ignore_ascii_case(src)) {
        let global_terms = st.glossary.list("global").unwrap_or_default();
        if global_terms.iter().any(|t| t.source.trim().eq_ignore_ascii_case(src)) {
            target_book = "global".into();
            terms = global_terms;
        }
    }
    if let Some(existing) = terms.iter().find(|t| t.source.trim().eq_ignore_ascii_case(src)) {
        let mut aliases = existing.aliases.clone();
        if !aliases.iter().any(|a| a.eq_ignore_ascii_case(alias)) {
            aliases.push(alias.to_string());
        }
        let patch = Map::from_iter([("aliases".to_string(), json!(aliases))]);
        if let Err(e) = st.glossary.update(existing.id, &patch) {
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
        if target_book == book_id {
            if let Some(dir) = out_dir.as_deref() {
                let _ = st.glossary.save_edited_files(&book_id, dir);
            }
        }
        crate::record_glossary_history(
            &st,
            &target_book,
            if target_book == book_id { out_dir.as_deref() } else { None },
            "qa_allow_alias",
            false,
            &format!("Allow alias '{alias}' for '{src}'"),
        );
        let total = st.glossary.list(&target_book).map(|v| v.len()).unwrap_or(0);
        st.bus
            .emit_glossary_updated("qa_allow_alias", &target_book, 0, 1, total, vec![]);
    }
    let diff = build_qa_diff_with_opts(&st, &body.folder, &body.chapter, body.strict_terms);
    Json(diff).into_response()
}

pub(crate) fn build_qa_diff(
    st: &AppState,
    folder: &str,
    chapter_key: &str,
) -> glossarion_qa::QaDiffData {
    // the SDLXLIFF review: the multiple-headers issue sits on the row holding the extra header
    build_qa_diff_inner(st, folder, chapter_key, false, true)
}

/// A .txt or .pdf source: the QA Scanner checks such books in text file mode.
fn is_text_source(source_path: &str) -> bool {
    let lc = source_path.to_ascii_lowercase();
    lc.ends_with(".txt") || lc.ends_with(".pdf")
}

fn build_qa_diff_with_opts(
    st: &AppState,
    folder: &str,
    chapter_key: &str,
    strict_terms: bool,
) -> glossarion_qa::QaDiffData {
    build_qa_diff_inner(st, folder, chapter_key, strict_terms, false)
}

fn build_qa_diff_inner(
    st: &AppState,
    folder: &str,
    chapter_key: &str,
    strict_terms: bool,
    review: bool,
) -> glossarion_qa::QaDiffData {
    let book = st.db.get_book(folder).ok().flatten();
    let trans_path = resolve_chapter_file(st, folder, chapter_key);
    let translated_html = trans_path
        .as_ref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .unwrap_or_default();
    let source_html = book
        .as_ref()
        .and_then(|b| {
            let href = st
                .progress
                .list_chapters(&b.id)
                .ok()
                .and_then(|(_, chs)| chs.into_iter().find(|c| c.key == chapter_key))
                .map(|c| c.source_href)
                .unwrap_or_else(|| chapter_key.to_string());
            let direct = Path::new(&href);
            if direct.is_file() {
                return std::fs::read_to_string(direct).ok();
            }
            let epub = Path::new(&b.source_path);
            if epub.is_file() {
                return glossarion_core::epub::read_epub_chapter_html(epub, &href).ok();
            }
            None
        })
        .unwrap_or_default();
    let mut terms = book
        .as_ref()
        .and_then(|b| st.glossary.list(&b.id).ok())
        .unwrap_or_default();
    if terms.is_empty() {
        terms = st.glossary.list("global").unwrap_or_default();
    }
    // the per-file checks follow the QA Scanner settings (qa_scanner_settings.*)
    let mut checks =
        glossarion_qa::file_checks::QaCheckSettings::from_lookup(&|k| st.config.get(k).ok().flatten());
    if book.as_ref().is_some_and(|b| is_text_source(&b.source_path)) {
        checks.text_file_mode = true;
    }
    let opts = glossarion_qa::QaScanOptions {
        strict_terms,
        checks: Some(glossarion_translator::runner::qa_check_settings(&st.config)),
        file_checks: checks,
        ..Default::default()
    };
    let analyze = if review {
        glossarion_qa::analyze_chapter_review
    } else {
        glossarion_qa::analyze_chapter_diff
    };
    analyze(
        chapter_key,
        &trans_path
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default(),
        &source_html,
        &translated_html,
        &terms,
        &opts,
    )
}

// ---------------------------------------------------------------------------
// EPUB Validate
// ---------------------------------------------------------------------------
async fn epub_validate(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("");
    let target = if let Ok(Some(book)) = st.db.get_book(folder) {
        let out_dir = PathBuf::from(&book.output_folder);
        if out_dir.is_dir() {
            out_dir
        } else {
            PathBuf::from(&book.source_path)
        }
    } else {
        PathBuf::from(folder)
    };
    let res = glossarion_core::epub_compiler::validate_epub_path(&target);
    Json(res).into_response()
}

// ---------------------------------------------------------------------------
// SDLXLIFF Source -> Output Review Modal
// ---------------------------------------------------------------------------
/// The last number in a file name (PySide6's `_chapter_number_from_name`), 0 when it has none.
fn chapter_number_from_name(name: &str) -> u64 {
    let stem = Path::new(name)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    stem.split(|c: char| !c.is_ascii_digit())
        .filter(|d| !d.is_empty())
        .last()
        .and_then(|d| d.parse().ok())
        .unwrap_or(0)
}

/// PySide6's `nonreset_chapter_display_numbers`: once a positive number has appeared, a lower one
/// (a file-name sequence restart) becomes the previous number + 1.
fn nonreset_chapter_display_numbers(raw: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(raw.len());
    let (mut started, mut previous) = (false, 0u64);
    for &n in raw {
        let n = if started && n < previous { previous + 1 } else { n };
        out.push(n);
        previous = n;
        started |= n > 0;
    }
    out
}

/// The chapter list entry of the review, as PySide6's `_sidebar_label_for_piece` writes it:
/// `[OPF position] Ch.chapter | source units -> output units`.
fn review_sidebar_label(position: usize, chapter: u64, source_count: usize, target_count: usize) -> String {
    format!("[{position:03}] Ch.{chapter:03} | {source_count} -> {target_count}")
}

/// A chapter's output file, resolved like `resolve_chapter_file` (without re-listing the chapters).
fn chapter_output_path(output_folder: &str, ch: &glossarion_core::progress::ChapterProgress) -> Option<PathBuf> {
    if !ch.output_file.is_empty() {
        let joined = Path::new(output_folder).join(&ch.output_file);
        if joined.is_file() {
            return Some(joined);
        }
        let direct = PathBuf::from(&ch.output_file);
        if direct.is_file() {
            return Some(direct);
        }
    }
    let fallback = Path::new(output_folder).join(format!("chapter_{:04}.html", ch.spine_index + 1));
    fallback.is_file().then_some(fallback)
}

/// (modified time, length) of a file, the cache stamp of its counts.
fn file_stamp(path: &Path) -> Option<(u128, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some((mtime, meta.len()))
}

type CountCache = std::sync::Mutex<HashMap<String, ((u128, u64), usize)>>;

/// Unit counts by file (and EPUB entry), kept while the file is unchanged: the review rebuilds the
/// chapter list after every save, and a book has hundreds of chapters.
fn review_count_cache() -> &'static CountCache {
    static CACHE: std::sync::OnceLock<CountCache> = std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

/// The review's `source -> output` unit counts of every chapter (PySide6's sidebar counter).
fn review_sidebar_counts(
    source_path: &str,
    output_folder: &str,
    chapters: &[glossarion_core::progress::ChapterProgress],
) -> Vec<(usize, usize)> {
    let cache = review_count_cache();
    let cached = |key: &str, stamp: (u128, u64)| -> Option<usize> {
        let map = cache.lock().ok()?;
        map.get(key).filter(|(s, _)| *s == stamp).map(|(_, n)| *n)
    };
    let store = |key: String, stamp: (u128, u64), n: usize| {
        if let Ok(mut map) = cache.lock() {
            map.insert(key, (stamp, n));
        }
    };
    let epub = Path::new(source_path);
    let epub_stamp = if epub.is_file() { file_stamp(epub) } else { None };
    let mut source_counts: Vec<Option<usize>> = vec![None; chapters.len()];
    let mut from_epub: Vec<usize> = Vec::new();
    for (i, ch) in chapters.iter().enumerate() {
        let direct = Path::new(&ch.source_href);
        if !ch.source_href.is_empty() && direct.is_file() {
            if let Some(stamp) = file_stamp(direct) {
                let key = format!("s|{}", ch.source_href);
                source_counts[i] = Some(cached(&key, stamp).unwrap_or_else(|| {
                    let n = std::fs::read_to_string(direct)
                        .map(|h| glossarion_qa::review_source_unit_count(&h))
                        .unwrap_or(0);
                    store(key, stamp, n);
                    n
                }));
            }
        } else if let Some(stamp) = epub_stamp {
            let key = format!("e|{source_path}|{}", ch.source_href);
            match cached(&key, stamp) {
                Some(n) => source_counts[i] = Some(n),
                None => from_epub.push(i),
            }
        }
    }
    if let (Some(stamp), false) = (epub_stamp, from_epub.is_empty()) {
        let hrefs: Vec<&str> = from_epub.iter().map(|&i| chapters[i].source_href.as_str()).collect();
        let htmls = glossarion_core::epub::read_epub_chapters_html(epub, &hrefs);
        for (&i, html) in from_epub.iter().zip(htmls) {
            let n = html.map(|h| glossarion_qa::review_source_unit_count(&h)).unwrap_or(0);
            store(format!("e|{source_path}|{}", chapters[i].source_href), stamp, n);
            source_counts[i] = Some(n);
        }
    }
    chapters
        .iter()
        .enumerate()
        .map(|(i, ch)| {
            let target = chapter_output_path(output_folder, ch)
                .and_then(|p| {
                    let stamp = file_stamp(&p)?;
                    let key = format!("t|{}", p.display());
                    Some(cached(&key, stamp).unwrap_or_else(|| {
                        let n = std::fs::read_to_string(&p)
                            .map(|h| glossarion_qa::review_target_unit_count(&h))
                            .unwrap_or(0);
                        store(key, stamp, n);
                        n
                    }))
                })
                .unwrap_or(0);
            (source_counts[i].unwrap_or(0), target)
        })
        .collect()
}

/// The review label of every chapter: `[OPF position] Ch.chapter |` numbers as PySide6's
/// `_review_label_from_metadata` computes them (the chapter number from the source file name, else
/// the output file name, never going back once positive).
fn review_chapter_numbers(chapters: &[glossarion_core::progress::ChapterProgress]) -> Vec<(usize, u64)> {
    let raw: Vec<u64> = chapters
        .iter()
        .map(|ch| match chapter_number_from_name(&ch.source_href) {
            0 => chapter_number_from_name(&ch.output_file),
            n => n,
        })
        .collect();
    let numbers = nonreset_chapter_display_numbers(&raw);
    chapters
        .iter()
        .enumerate()
        .map(|(i, ch)| {
            let position = if ch.spine_index >= 0 { ch.spine_index as usize + 1 } else { i + 1 };
            (position, numbers[i])
        })
        .collect()
}

fn build_sdlxliff_piece_with_key(
    st: &AppState,
    folder: &str,
    index: usize,
    chapter_key: Option<&str>,
) -> Option<(usize, Vec<Value>, Value)> {
    let book = st.db.get_book(folder).ok().flatten()?;
    let (_, chapters) = st.progress.list_chapters(&book.id).ok()?;
    let active_idx = chapter_key
        .filter(|k| !k.is_empty())
        .and_then(|k| chapters.iter().position(|c| c.key == k))
        .unwrap_or(index);
    let mut pieces = Vec::with_capacity(chapters.len());
    let counts = review_sidebar_counts(&book.source_path, &book.output_folder, &chapters);
    let numbers = review_chapter_numbers(&chapters);
    for (idx, ch) in chapters.iter().enumerate() {
        let (source_count, target_count) = counts[idx];
        let (position, chapter) = numbers[idx];
        pieces.push(json!({
            "index": idx,
            "label": ch.title,
            // PySide6's chapter list entry: `[NNN] Ch.N | source units -> output units`
            "sidebar_label": review_sidebar_label(position, chapter, source_count, target_count),
            "header": ch.title,
            "output_name": Path::new(&ch.output_file)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("chapter_{:04}.html", idx + 1)),
            "progress_key": ch.key,
            "status_color": if ch.is_qa_ignored() { "pink" } else if ch.qa_failed { "red" } else if ch.is_completed() { "green" } else { "yellow" },
            "red_count": if ch.qa_failed { ch.qa_issues.len() } else { 0 },
            "yellow_count": 0,
            "purple_count": 0,
            "source_count": source_count,
            "target_count": target_count,
            "completed": ch.is_done(),
        }));
    }
    let active = chapters.get(active_idx)?;
    let diff = build_qa_diff(st, folder, &active.key);
    let mut red_count = 0usize;
    let mut yellow_count = 0usize;
    let rows: Vec<Value> = diff
        .paragraphs
        .iter()
        .enumerate()
        .map(|(r_idx, p)| {
            let s_len = p.source.trim().chars().count();
            let t_len = p.translation.trim().chars().count();
            let (status, reason) = if !p.issues.is_empty() {
                red_count += 1;
                (
                    "red",
                    p.issues
                        .iter()
                        .map(|i| {
                            if !i.token.is_empty() && !i.expected.is_empty() {
                                format!("{}: {} → {}", i.label, i.token, i.expected)
                            } else if !i.token.is_empty() {
                                format!("{}: {}", i.label, i.token)
                            } else {
                                i.label.clone()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("; "),
                )
            } else if s_len > 0 && t_len == 0 {
                red_count += 1;
                ("red", "dropped / empty translation".into())
            } else if s_len == 0 && t_len > 0 {
                yellow_count += 1;
                ("yellow", "extra translated paragraph".into())
            } else if s_len > 0 {
                let ratio = t_len as f64 / s_len as f64;
                let density_off = (s_len < 12 && t_len > 180)
                    || (s_len < 30
                        && (t_len > (8 * s_len).max(220)
                            || t_len < ((0.10 * s_len as f64) as usize).max(2)))
                    || (s_len >= 30 && !(0.12..=6.0).contains(&ratio));
                if density_off {
                    yellow_count += 1;
                    ("yellow", format!("density-off ({s_len} → {t_len} chars)"))
                } else {
                    ("green", String::new())
                }
            } else {
                ("green", String::new())
            };
            let issues_json: Vec<Value> = p
                .issues
                .iter()
                .map(|i| {
                    json!({
                        "id": i.id,
                        "category": i.category,
                        "label": i.label,
                        "token": i.token,
                        "expected": i.expected,
                    })
                })
                .collect();
            json!({
                "row_index": r_idx,
                "tag_label": format!("¶{}", p.index),
                // PySide6's per-entry HTML counter (p, p(2), h2(2), text for untagged text)
                "source_tag_label": p.source_tag_label,
                "target_tag_label": p.target_tag_label,
                "untagged": p.untagged,
                "source": p.source,
                "target": p.translation,
                "target_original": p.translation,
                "status": status,
                "reason": reason,
                "issues": issues_json,
                "mt_preview": "",
                "mt_error": "",
            })
        })
        .collect();
    // saved Machine Translation previews, the pre-edit texts (Undo All Edits) and the
    // Flag Inaccurate marks (purple rows)
    let mut rows = rows;
    let overlay_name = Path::new(&active.output_file)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| format!("chapter_{:04}.html", active_idx + 1));
    crate::sdlxliff_review::overlay_rows(
        st,
        &book.id,
        &book.output_folder,
        &active.key,
        &overlay_name,
        &mut rows,
    );
    let count_status = |wanted: &str| {
        rows.iter()
            .filter(|r| r.get("status").and_then(|v| v.as_str()) == Some(wanted))
            .count()
    };
    let red_count = count_status("red");
    let yellow_count = count_status("yellow");
    let purple_count = count_status("purple");
    let status_color = if red_count > 0 {
        "red"
    } else if yellow_count > 0 {
        "yellow"
    } else if purple_count > 0 {
        "purple"
    } else {
        "green"
    };
    let (source_count, target_count) = (diff.source_unit_count, diff.target_unit_count);
    let sidebar_label = {
        let (position, chapter) = review_chapter_numbers(&chapters)[active_idx];
        review_sidebar_label(position, chapter, source_count, target_count)
    };
    if let Some(entry) = pieces.get_mut(active_idx) {
        entry["status_color"] = json!(status_color);
        entry["red_count"] = json!(red_count);
        entry["yellow_count"] = json!(yellow_count);
        entry["purple_count"] = json!(purple_count);
        entry["source_count"] = json!(source_count);
        entry["target_count"] = json!(target_count);
        entry["sidebar_label"] = json!(sidebar_label);
    }
    let notepad_text = diff
        .paragraphs
        .iter()
        .map(|p| p.translation.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let piece = json!({
        "index": active_idx,
        "label": active.title,
        "header": active.title,
        "output_name": Path::new(&active.output_file)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        "progress_key": active.key,
        "status_color": status_color,
        "red_count": red_count,
        "yellow_count": yellow_count,
        "purple_count": purple_count,
        "source_count": source_count,
        "target_count": target_count,
        "sidebar_label": sidebar_label,
        "completed": active.is_completed(),
        "output_path": diff.trans_path,
        "notepad_html": "",
        "notepad_text": notepad_text,
        "rows": rows,
    });
    Some((active_idx, pieces, piece))
}

pub(crate) fn build_sdlxliff_piece(
    st: &AppState,
    folder: &str,
    index: usize,
) -> Option<(Vec<Value>, Value)> {
    build_sdlxliff_piece_with_key(st, folder, index, None).map(|(_, pieces, piece)| (pieces, piece))
}

async fn sdlxliff_open(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body
        .get("folder")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let chapter_key = body
        .get("chapter_key")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let st_bg = st.clone();
    let folder_bg = folder.clone();
    let res = tokio::task::spawn_blocking(move || {
        build_sdlxliff_piece_with_key(&st_bg, &folder_bg, 0, Some(&chapter_key))
    })
    .await
    .ok()
    .flatten();
    match res {
        Some((active_idx, pieces, piece)) => Json(json!({
            "folder": folder,
            "status": "ok",
            "provider": "native",
            "inaccuracy_threshold": 0.35,
            "pieces": pieces,
            "active_index": active_idx,
            "piece": piece,
        }))
        .into_response(),
        None => Json(json!({
            "folder": folder,
            "status": "empty",
            "provider": "native",
            "inaccuracy_threshold": 0.35,
            "pieces": [],
            "active_index": 0,
            "piece": null,
        }))
        .into_response(),
    }
}

async fn sdlxliff_piece(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = q.get("folder").cloned().unwrap_or_default();
    let index: usize = q.get("index").and_then(|s| s.parse().ok()).unwrap_or(0);
    let st_bg = st.clone();
    let res = tokio::task::spawn_blocking(move || build_sdlxliff_piece(&st_bg, &folder, index))
        .await
        .ok()
        .flatten();
    match res {
        Some((_, piece)) => Json(json!({ "status": "ok", "piece": piece })).into_response(),
        None => err_resp(StatusCode::NOT_FOUND, "Piece not found"),
    }
}

async fn sdlxliff_save_notepad(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("");
    let piece_index = body
        .get("piece_index")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let notepad_text = body
        .get("notepad_text")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if let Ok(Some(book)) = st.db.get_book(folder) {
        if let Ok((_, chapters)) = st.progress.list_chapters(&book.id) {
            if let Some(ch) = chapters.get(piece_index) {
                if let Some(path) = resolve_chapter_file(&st, folder, &ch.key) {
                    let mut html = String::from(
                        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"/></head><body>\n",
                    );
                    for para in notepad_text.split("\n\n") {
                        let t = para.trim();
                        if !t.is_empty() {
                            html.push_str("<p>");
                            html.push_str(
                                &t.replace('&', "&amp;")
                                    .replace('<', "&lt;")
                                    .replace('>', "&gt;"),
                            );
                            html.push_str("</p>\n");
                        }
                    }
                    html.push_str("</body></html>\n");
                    let _ = std::fs::write(&path, html);
                }
            }
        }
    }
    match build_sdlxliff_piece(&st, folder, piece_index) {
        Some((pieces, piece)) => {
            let summary = pieces.get(piece_index).cloned().unwrap_or(Value::Null);
            Json(json!({ "status": "ok", "summary": summary, "piece": piece })).into_response()
        }
        None => err_resp(StatusCode::NOT_FOUND, "Piece not found"),
    }
}

// ---------------------------------------------------------------------------
// Tools, Payloads, Manga, Job Answers
// ---------------------------------------------------------------------------
async fn payloads_info(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let dir = st.paths.data_dir.join("payloads");
    let summary = dir.join("summary.html");
    let mut file_count = 0usize;
    let mut total_bytes = 0u64;
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            if let Ok(meta) = e.metadata() {
                if meta.is_file() {
                    file_count += 1;
                    total_bytes += meta.len();
                }
            }
        }
    }
    Json(json!({
        "payloads_dir": dir.to_string_lossy(),
        "summary_path": summary.to_string_lossy(),
        "summary_exists": summary.is_file(),
        "file_count": file_count,
        "total_mb": (total_bytes as f64) / (1024.0 * 1024.0),
    }))
    .into_response()
}

fn esc_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

pub(crate) async fn payloads_summary(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let dir = st.paths.data_dir.join("payloads");
    let _ = std::fs::create_dir_all(&dir);
    let summary = dir.join("summary.html");

    // Payloads > "Decode Images": the requests' inline images go to details/images and show in
    // their cards (about three quarters of their base64 size on disk). The previous summary's
    // images are removed first.
    let decode_images = st.config.get_bool_any(&["payload_summary_decode_images"], false);
    let images_dir = dir.join("details").join("images");
    let _ = std::fs::remove_dir_all(&images_dir);

    let mut files: Vec<(String, u64, std::path::PathBuf)> = Vec::new();
    let mut total_bytes = 0u64;
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if name == "summary.html" || !p.is_file() {
                continue;
            }
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            total_bytes += size;
            files.push((name, size, p));
        }
    }
    files.sort_by(|a, b| b.0.cmp(&a.0));
    let mut entries: Vec<(String, u64, String, Vec<String>)> = Vec::new();
    for (number, (name, size, path)) in files.into_iter().enumerate() {
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let images = if decode_images {
            serde_json::from_str::<Value>(&text)
                .map(|data| {
                    crate::payload_images::write_images(&data, &images_dir, number + 1, "details/images")
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let preview: String = text.chars().take(4000).collect();
        entries.push((name, size, preview, images));
    }

    let mut rows = String::new();
    for (name, size, preview, images) in &entries {
        let kb = (*size as f64) / 1024.0;
        let pictures: String = images
            .iter()
            .enumerate()
            .map(|(k, src)| {
                format!(
                    r#"<a href="{src}" target="_blank"><img src="{src}" loading="lazy" alt="image {n}"></a>"#,
                    src = esc_html(src),
                    n = k + 1
                )
            })
            .collect();
        let pictures = if pictures.is_empty() {
            String::new()
        } else {
            format!(r#"<div class="imgs">{pictures}</div>"#)
        };
        rows.push_str(&format!(
            r#"<details class="card" data-search="{search}">
  <summary><strong class="mono">{name}</strong><span class="meta">{kb:.1} KB</span></summary>
  {pictures}<pre>{preview}</pre>
</details>
"#,
            search = esc_html(&name.to_lowercase()),
            name = esc_html(name),
            kb = kb,
            pictures = pictures,
            preview = esc_html(preview),
        ));
    }
    if rows.is_empty() {
        rows.push_str(r#"<div class="empty">No debug payload snapshots recorded yet. Enable Debug Payload Logging in Settings to capture API requests &amp; responses.</div>"#);
    }

    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Glossarion Rust — Debug Payloads Summary</title>
<style>
  :root {{ --bg:#faf8f8; --card:#ffffff; --fg:#18181b; --muted:#71717a; --line:#e4e4e7; --accent:#e11d48; }}
  @media (prefers-color-scheme:dark) {{ :root {{ --bg:#111114; --card:#18181d; --fg:#f4f4f5; --muted:#a1a1aa; --line:#27272f; }} }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:var(--bg); color:var(--fg); }}
  .wrap {{ max-width:1160px; margin:0 auto; padding:28px 24px 56px; }}
  h1 {{ margin:0 0 4px; font-size:20px; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); font-weight:600; }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .search {{ width:100%; padding:10px 14px; border-radius:10px; border:1px solid var(--line); background:var(--card); color:var(--fg); font-size:13px; margin-bottom:14px; outline:none; }}
  .search:focus {{ border-color:var(--accent); }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; margin-bottom:10px; overflow:hidden; }}
  .card summary {{ cursor:pointer; padding:12px 16px; display:flex; align-items:center; justify-content:space-between; list-style:none; }}
  .mono {{ font-family:"JetBrains Mono",ui-monospace,monospace; font-size:12.5px; }}
  .meta {{ font-size:12px; color:var(--muted); }}
  pre {{ margin:0; padding:14px 16px; border-top:1px solid var(--line); font-family:"JetBrains Mono",ui-monospace,monospace; font-size:11.5px; overflow-x:auto; white-space:pre-wrap; word-break:break-word; max-height:420px; }}
  .imgs {{ display:flex; flex-wrap:wrap; gap:8px; padding:12px 16px; border-top:1px solid var(--line); }}
  .imgs img {{ max-width:320px; max-height:320px; border-radius:6px; border:1px solid var(--line); }}
  .empty {{ text-align:center; padding:44px 20px; color:var(--muted); background:var(--card); border:1px solid var(--line); border-radius:12px; font-size:13.5px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Debug Payloads Summary</h1>
  <div class="sub mono">{dir}</div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Payload Files</div><div class="val">{cnt}</div></div>
    <div class="kpi"><div class="lbl">Total Size</div><div class="val">{mb:.2} MB</div></div>
  </div>
  <input class="search" id="q" type="search" placeholder="Filter payload files…"/>
  <div id="list">{rows}</div>
</div>
<script>
document.getElementById('q').addEventListener('input', e => {{
  const q = e.target.value.trim().toLowerCase();
  for (const el of document.querySelectorAll('#list .card')) {{
    el.style.display = !q || el.dataset.search.includes(q) ? '' : 'none';
  }}
}});
</script>
</body>
</html>
"#,
        dir = esc_html(&dir.to_string_lossy()),
        cnt = entries.len(),
        mb = (total_bytes as f64) / (1024.0 * 1024.0),
        rows = rows,
    );

    let _ = std::fs::write(&summary, html);
    Json(json!({
        "ok": true,
        "index_path": summary.to_string_lossy(),
        "payloads_dir": dir.to_string_lossy(),
        "file_count": entries.len(),
    }))
    .into_response()
}

async fn manga_pages(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = q.get("folder").cloned().unwrap_or_default();
    let mut pages = Vec::new();
    if !folder.trim().is_empty() {
        if let Ok(found) = glossarion_translator::manga::discover_manga_pages(Path::new(&folder)) {
            pages = found.iter().map(|p| manga_page_json(p)).collect();
        }
    }
    Json(json!({ "folder": folder, "pages": pages })).into_response()
}

fn manga_settings(st: &AppState) -> glossarion_translator::manga_settings::MangaSettings {
    glossarion_translator::manga_settings::MangaSettings::load(&st.config)
}

/// One page of the Manga Studio list: its saved translation and translated image, if any.
fn manga_page_json(p: &Path) -> Value {
    let (tr_opt, bubbles) = glossarion_translator::manga::read_page_translation(p);
    let translated = tr_opt.is_some();
    let translated_image = ["png", "jpg", "webp"].iter().find_map(|ext| {
        let stem = p.file_stem()?.to_string_lossy().into_owned();
        let dir = p.parent()?.join("translated");
        [format!("{stem}.{ext}"), format!("{stem}_translated.{ext}")]
            .into_iter()
            .map(|n| if n.contains("_translated") { p.with_file_name(&n) } else { dir.join(&n) })
            .find(|c| c.is_file())
    });
    json!({
        "translated_image": translated_image.map(|t| t.to_string_lossy().into_owned()),
        "name": p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        "path": p.to_string_lossy(),
        "translation": tr_opt.unwrap_or_default(),
        "bubbles": bubbles,
        "translated": translated,
    })
}

/// `POST /api/manga/pages {"files": [...]}`: the pages of the Manga Studio's image list, in its order
/// (image files as they are, folders and archives expanded).
async fn manga_pages_for_files(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let files: Vec<String> = body
        .get("files")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    match glossarion_translator::manga::discover_manga_inputs(&files) {
        Ok(found) => {
            let pages: Vec<Value> = found.iter().map(|p| manga_page_json(p)).collect();
            Json(json!({ "folder": "", "pages": pages })).into_response()
        }
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

/// `GET /api/manga/options`: the Manga Options panel's choices, what each needs, and the current values.
async fn manga_options(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let s = manga_settings(&st);
    Json(glossarion_translator::manga_options::options_view(&st.paths.data_dir, &st.config, &s)).into_response()
}

async fn manga_save_translation(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let path_str = body.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
    let translation = body.get("translation").and_then(|v| v.as_str()).unwrap_or("");
    if path_str.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "path is required");
    }
    let page_path = Path::new(path_str);
    if !page_path.is_file() {
        return err_resp(StatusCode::NOT_FOUND, "Manga page file not found");
    }
    match glossarion_translator::manga::save_page_translation(page_path, translation, None) {
        Ok(()) => Json(json!({ "ok": true, "translation": translation })).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn manga_translate_page(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let path_str = body.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
    let folder = body.get("folder").and_then(|v| v.as_str()).unwrap_or("");
    if path_str.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "path is required");
    }
    let page_path = Path::new(path_str);
    if !page_path.is_file() {
        return err_resp(StatusCode::NOT_FOUND, "Manga page file not found");
    }
    match st.jobs.translate_single_manga_page(page_path, folder).await {
        Ok(parsed) => Json(json!({
            "ok": true,
            "translation": parsed.text,
            "bubbles": parsed.bubbles,
        }))
        .into_response(),
        Err(e) => err_resp(StatusCode::BAD_GATEWAY, e.to_string()),
    }
}

async fn manga_image(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, q.get("token").map(|s| s.as_str())) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let path_str = q.get("path").cloned().unwrap_or_default();
    let path = Path::new(&path_str);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let mime = match ext.as_str() {
        "png" => "image/png",
        "webp" => "image/webp",
        "jpg" | "jpeg" => "image/jpeg",
        "bmp" => "image/bmp",
        "gif" => "image/gif",
        _ => return err_resp(StatusCode::BAD_REQUEST, "Unsupported image format"),
    };
    match std::fs::read(path) {
        Ok(bytes) => ([(axum::http::header::CONTENT_TYPE, mime)], bytes).into_response(),
        Err(_) => err_resp(StatusCode::NOT_FOUND, "Image not found"),
    }
}

async fn manga_models_list(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let models = glossarion_translator::manga::list_manga_models(&st.paths.data_dir);
    let dir = glossarion_translator::manga::manga_models_dir(&st.paths.data_dir);
    let installed_bytes: u64 = models.iter().map(|m| m.size_bytes).sum();
    Json(json!({
        "models_dir": dir.to_string_lossy(),
        "installed_mb": (installed_bytes as f64) / (1024.0 * 1024.0),
        "models": models,
    }))
    .into_response()
}

async fn manga_models_download(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let id = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
    match glossarion_translator::manga::download_manga_model(&st.paths.data_dir, id).await {
        Ok(model) => {
            let models = glossarion_translator::manga::list_manga_models(&st.paths.data_dir);
            let dir = glossarion_translator::manga::manga_models_dir(&st.paths.data_dir);
            let installed_bytes: u64 = models.iter().map(|m| m.size_bytes).sum();
            Json(json!({
                "ok": true,
                "downloaded": model,
                "models_dir": dir.to_string_lossy(),
                "installed_mb": (installed_bytes as f64) / (1024.0 * 1024.0),
                "models": models,
            }))
            .into_response()
        }
        Err(e) => err_resp(StatusCode::BAD_GATEWAY, e.to_string()),
    }
}

async fn ner_status(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(glossarion_translator::name_check::ner_status(&st.paths.data_dir)).into_response()
}

async fn ner_install(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    glossarion_translator::name_check::start_ner_install(&st.paths.data_dir);
    Json(glossarion_translator::name_check::ner_status(&st.paths.data_dir)).into_response()
}

async fn ner_cancel(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    glossarion_translator::name_check::cancel_ner_install(&st.paths.data_dir);
    Json(glossarion_translator::name_check::ner_status(&st.paths.data_dir)).into_response()
}

#[derive(Deserialize)]
struct NameCheckBookQuery {
    book_id: String,
}

/// The last "Check glossary names in existing output…" result of a book (`null`: never checked).
async fn glossary_name_review(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<NameCheckBookQuery>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match st.jobs.glossary_name_review(&q.book_id) {
        Ok(review) => Json(json!({ "review": review })).into_response(),
        Err(e) => err_resp(StatusCode::NOT_FOUND, &e.to_string()),
    }
}

#[derive(Deserialize)]
struct GlossaryNameApplyBody {
    book_id: String,
    #[serde(default)]
    items: Vec<Value>,
}

/// "Apply checked": the checked rows' variants become the glossary names (each file backed up once).
async fn glossary_name_apply(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<GlossaryNameApplyBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match st.jobs.apply_glossary_name_fixes(&body.book_id, &body.items) {
        Ok(done) => Json(done).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

#[derive(Deserialize)]
struct GlossaryNamePreviewBody {
    book_id: String,
    item: Value,
}

/// A finding's Preview: `{file, translation: [[before, hit, after]], source: [[...]] | null}`.
async fn glossary_name_preview(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<GlossaryNamePreviewBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match st.jobs.glossary_name_preview(&body.book_id, &body.item) {
        Ok(preview) => Json(preview).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

/// The book's glossary_name_check/report.html ("Open report").
async fn glossary_name_report(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<NameCheckBookQuery>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match st.jobs.glossary_name_report(&q.book_id) {
        Ok(Some(html)) => Json(json!({ "html": html })).into_response(),
        Ok(None) => err_resp(StatusCode::NOT_FOUND, "No glossary name check report for this book yet."),
        Err(e) => err_resp(StatusCode::NOT_FOUND, &e.to_string()),
    }
}

async fn manga_deps_status(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(glossarion_translator::manga_deps::status(&st.paths.data_dir, &manga_settings(&st))).into_response()
}

async fn manga_deps_download(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    glossarion_translator::manga_deps::start_install(&st.paths.data_dir, &manga_settings(&st));
    Json(glossarion_translator::manga_deps::status(&st.paths.data_dir, &manga_settings(&st))).into_response()
}

async fn manga_deps_cancel(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    glossarion_translator::manga_deps::cancel_install(&st.paths.data_dir);
    Json(glossarion_translator::manga_deps::status(&st.paths.data_dir, &manga_settings(&st))).into_response()
}

async fn manga_models_delete(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match glossarion_translator::manga::delete_manga_model(&st.paths.data_dir, &id) {
        Ok(removed) => {
            let models = glossarion_translator::manga::list_manga_models(&st.paths.data_dir);
            let dir = glossarion_translator::manga::manga_models_dir(&st.paths.data_dir);
            let installed_bytes: u64 = models.iter().map(|m| m.size_bytes).sum();
            Json(json!({
                "ok": true,
                "removed": removed,
                "models_dir": dir.to_string_lossy(),
                "installed_mb": (installed_bytes as f64) / (1024.0 * 1024.0),
                "models": models,
            }))
            .into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn answer_job(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<Value>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    // true / false for the glossary, an object for the questions about videos (null: closed)
    let answer = body.as_ref().and_then(|Json(v)| v.get("answer").cloned()).unwrap_or(json!(true));
    match st.jobs.answer_question(&id, answer.clone()) {
        Ok(delivered) => {
            Json(json!({ "ok": true, "delivered": delivered, "answer": answer })).into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Glossary Diff History Endpoints (adapted from Legacy PR #320/#321)
// ---------------------------------------------------------------------------
fn build_glossary_history_view(st: &AppState, raw_ref: &str, catch_up_op: Option<&str>) -> Value {
    let (book_id, display_name, out_dir) = crate::resolve_glossary_target(st, raw_ref);
    let gpath = crate::glossary_file_path_for(st, &book_id, out_dir.as_deref());
    let terms = st.glossary.list(&book_id).unwrap_or_default();
    if let Some(op) = catch_up_op {
        let _ = glossary_history::catch_up(&gpath, &terms, &st.config, op);
    }
    let enabled = glossary_history::is_enabled(&st.config);
    let max_versions = glossary_history::max_versions(&st.config);
    let text_wrap = st.config.get_bool_any(&["glossary_diff_text_wrap"], true);
    let hist_dir = glossary_history::history_dir(&gpath);
    let versions = glossary_history::versions(&gpath);
    json!({
        "book_id": book_id,
        "name": display_name,
        "glossary_path": gpath.to_string_lossy(),
        "history_dir": hist_dir.to_string_lossy(),
        "enabled": enabled,
        "max_versions": max_versions,
        "text_wrap": text_wrap,
        "versions": versions,
    })
}

async fn glossary_history_list(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = q
        .get("book")
        .or_else(|| q.get("path"))
        .or_else(|| q.get("book_id"))
        .map(|s| s.as_str())
        .unwrap_or("");
    let catch_up = q.get("catch_up").map(|s| s != "0" && s != "false").unwrap_or(true);
    Json(build_glossary_history_view(
        &st,
        raw_ref,
        catch_up.then_some("opened"),
    ))
    .into_response()
}

async fn glossary_history_toggle(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let enabled = body
        .get("enabled")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let raw_ref = body
        .get("book")
        .or_else(|| body.get("book_id"))
        .or_else(|| body.get("path"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let mut updates = Map::new();
    updates.insert(
        glossary_history::SETTING_TRACKING.into(),
        Value::Bool(enabled),
    );
    let _ = st.config.patch(&updates);
    Json(build_glossary_history_view(
        &st,
        raw_ref,
        enabled.then_some("outside"),
    ))
    .into_response()
}

async fn glossary_history_settings(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = body
        .get("book")
        .or_else(|| body.get("book_id"))
        .or_else(|| body.get("path"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let mut updates = Map::new();
    if let Some(mv) = body.get("max_versions").and_then(|v| v.as_u64()) {
        updates.insert(glossary_history::SETTING_MAX_VERSIONS.into(), json!(mv));
    }
    if let Some(tw) = body.get("text_wrap").and_then(|v| v.as_bool()) {
        updates.insert("glossary_diff_text_wrap".into(), Value::Bool(tw));
    }
    if !updates.is_empty() {
        let _ = st.config.patch(&updates);
    }
    Json(build_glossary_history_view(&st, raw_ref, None)).into_response()
}

async fn glossary_history_compare(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = body
        .get("book")
        .or_else(|| body.get("book_id"))
        .or_else(|| body.get("path"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let newer_id = body.get("newer_id").and_then(|v| v.as_str()).unwrap_or("");
    let older_id = body.get("older_id").and_then(|v| v.as_str());
    let context = body.get("context").and_then(|v| v.as_u64()).unwrap_or(3) as usize;
    let (book_id, _, out_dir) = crate::resolve_glossary_target(&st, raw_ref);
    let gpath = crate::glossary_file_path_for(&st, &book_id, out_dir.as_deref());
    let terms = st.glossary.list(&book_id).unwrap_or_default();
    let cmp = glossary_history::compare(&gpath, newer_id, older_id, &terms, context);
    Json(cmp).into_response()
}

async fn glossary_history_restore(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = body
        .get("book")
        .or_else(|| body.get("book_id"))
        .or_else(|| body.get("path"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let version_id = body
        .get("version_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if version_id.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Missing version_id");
    }
    let (book_id, display_name, out_dir) = crate::resolve_glossary_target(&st, raw_ref);
    let gpath = crate::glossary_file_path_for(&st, &book_id, out_dir.as_deref());
    let current_terms = st.glossary.list(&book_id).unwrap_or_default();
    let (restored_terms, _raw_text) =
        match glossary_history::load_restore_target(&gpath, version_id, &current_terms, &st.config)
        {
            Ok(v) => v,
            Err(e) => return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        };
    if let Err(e) = st.glossary.replace_all(&book_id, &restored_terms) {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    if let Some(ref dir) = out_dir {
        let _ = st.glossary.save_edited_files(&book_id, dir);
    }
    crate::record_glossary_history(
        &st,
        &book_id,
        out_dir.as_deref(),
        "restore_version",
        true,
        version_id,
    );
    let total = st.glossary.list(&book_id).map(|v| v.len()).unwrap_or(0);
    st.bus
        .emit_glossary_updated("restore", &book_id, 0, 0, total, vec![]);
    let history = build_glossary_history_view(&st, raw_ref, None);
    let glossary =
        crate::build_glossary_view(&st, &book_id, &display_name).unwrap_or_else(|_| json!({}));
    Json(json!({
        "ok": true,
        "restored_version": version_id,
        "history": history,
        "glossary": glossary,
    }))
    .into_response()
}

async fn glossary_history_clear(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = body
        .get("book")
        .or_else(|| body.get("book_id"))
        .or_else(|| body.get("path"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let (book_id, _, out_dir) = crate::resolve_glossary_target(&st, raw_ref);
    let gpath = crate::glossary_file_path_for(&st, &book_id, out_dir.as_deref());
    if let Err(e) = glossary_history::clear(&gpath) {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    Json(build_glossary_history_view(&st, raw_ref, None)).into_response()
}

#[cfg(test)]
mod review_list_tests {
    use super::*;

    fn chapter(spine: i64, source_href: &str, output_file: &str) -> glossarion_core::progress::ChapterProgress {
        serde_json::from_value(json!({
            "book_id": "b", "key": spine.to_string(), "spine_index": spine, "title": "t", "subtitle": "",
            "source_href": source_href, "output_file": output_file, "status": "completed", "model": "",
            "chunks": 1, "qa_failed": false, "qa_issues": [],
        }))
        .unwrap()
    }

    #[test]
    fn chapter_list_counter_matches_pyside6_for_chapter_386() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().to_string_lossy().into_owned();
        // chapter 386 "请假条": the source <p> came back as <h2> + <p>, with leaked reasoning
        // outside any tag in between (PySide6 shows "[001] Ch.386 | 2 -> 5")
        let source = tmp.path().join("chapter386.xhtml");
        std::fs::write(&source, "<html><body><h2>请假条</h2><p>请假一天，明天恢复正常更新！！！！</p></body></html>").unwrap();
        std::fs::write(
            tmp.path().join("response_chapter0386.html"),
            "<html><body><h2>Leave Note</h2><p>Taking one day off \u{2014} normal updates resume tomorrow!!!!</p>\n\
             Wait, I must output only the translated text.\n<h2>Leave Note</h2><p>Taking one day off, normal updates resume tomorrow!!!!</p></body></html>",
        )
        .unwrap();
        let source2 = tmp.path().join("chapter387.xhtml");
        std::fs::write(&source2, "<p>一</p><p>二</p><p>三</p>").unwrap();
        std::fs::write(tmp.path().join("response_chapter0387.html"), "<p>One</p><p>Two</p><p>Three</p>").unwrap();
        let chapters = vec![
            chapter(0, &source.to_string_lossy(), "response_chapter0386.html"),
            chapter(1, &source2.to_string_lossy(), "response_chapter0387.html"),
        ];
        let counts = review_sidebar_counts("", &out, &chapters);
        assert_eq!(counts, vec![(2, 5), (3, 3)]);
        // a second call is served from the cache and gives the same numbers
        assert_eq!(review_sidebar_counts("", &out, &chapters), counts);
        let numbers = review_chapter_numbers(&chapters);
        assert_eq!(numbers, vec![(1, 386), (2, 387)]);
        let labels: Vec<String> =
            numbers.iter().zip(&counts).map(|(&(pos, ch), &(s, t))| review_sidebar_label(pos, ch, s, t)).collect();
        assert_eq!(labels, vec!["[001] Ch.386 | 2 -> 5", "[002] Ch.387 | 3 -> 3"]);
        // the output changes: the count follows the file
        std::fs::write(tmp.path().join("response_chapter0387.html"), "<p>One</p><p>Two</p>").unwrap();
        assert_eq!(review_sidebar_counts("", &out, &chapters)[1], (3, 2));
    }

    #[test]
    fn a_new_thinking_level_joins_the_effort_list() {
        let choices = |text: &str| {
            let tax: Value = serde_json::from_str(text).unwrap();
            fn find(value: &Value) -> Option<Value> {
                if value["key"] == "thinking_level" {
                    return Some(value["choices"].clone());
                }
                match value {
                    Value::Object(map) => map.values().find_map(find),
                    Value::Array(items) => items.iter().find_map(find),
                    _ => None,
                }
            }
            find(&tax).unwrap().as_array().unwrap().iter().map(|c| c[0].as_str().unwrap().to_string()).collect::<Vec<_>>()
        };
        assert_eq!(choices(&taxonomy_with_levels(&[])), glossarion_providers::gemini_levels::LEVELS);
        assert_eq!(choices(&taxonomy_with_levels(&["ultra".into()])).last().unwrap(), "ultra");
    }
    #[test]
    fn chapter_numbers_never_go_back_once_positive() {
        assert_eq!(nonreset_chapter_display_numbers(&[0, 0, 1, 2, 1, 2, 10]), vec![0, 0, 1, 2, 3, 4, 10]);
        assert_eq!(chapter_number_from_name("OEBPS/Text/Section0012_v2.xhtml"), 2);
        assert_eq!(chapter_number_from_name("cover.xhtml"), 0);
        let chapters = vec![chapter(4, "cover.xhtml", "response_cover.html"), chapter(-1, "x/ch7.html", "")];
        assert_eq!(review_chapter_numbers(&chapters), vec![(5, 0), (2, 7)]);
    }
}
