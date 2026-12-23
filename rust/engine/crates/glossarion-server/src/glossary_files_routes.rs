//! Routes of the glossary files: the Glossary Editor's backups (list / Backup Now / restore),
//! the auto-mapping preview, the cross-novel unified glossary (status / Rebuild Now) and the
//! Parallel EPUB Glossary tool (load a pair, run it, clear the saved pair).
use crate::{err_resp, AppState};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use glossarion_core::glossary_files as gf;
use glossarion_core::unified_glossary;
use glossarion_translator::glossary_files as tgf;
use glossarion_translator::parallel_epub as pe;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/glossary/backups", get(list_backups))
        .route("/api/glossary/backups/create", post(create_backup))
        .route("/api/glossary/backups/restore", post(restore_backup))
        .route("/api/glossary/mapping", get(mapping_preview))
        .route("/api/glossary/unified", get(unified_status))
        .route("/api/glossary/unified/rebuild", post(unified_rebuild))
        .route("/api/glossary/parallel-epub", get(parallel_settings))
        .route("/api/glossary/parallel-epub/load", post(parallel_load))
        .route("/api/glossary/parallel-epub/run", post(parallel_run))
        .route("/api/glossary/parallel-epub/clear", post(parallel_clear))
}

fn patch_config(st: &AppState, pairs: Vec<(&str, Value)>) {
    let mut m = Map::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    let _ = st.config.patch(&m);
}

// ---------------------------------------------------------------------------------------------
// Backups
// ---------------------------------------------------------------------------------------------

fn backup_view(st: &AppState, book_id: &str, out_dir: Option<&Path>) -> Value {
    let gpath = crate::glossary_file_path_for(st, book_id, out_dir);
    let rows = gf::editor_backup_rows(&gpath);
    let manual = rows.iter().filter(|r| r.kind == gf::MANUAL_BACKUP).count();
    let auto = rows.iter().filter(|r| r.kind == gf::AUTO_BACKUP).count();
    json!({
        "book_id": book_id,
        "glossary_path": gpath.to_string_lossy(),
        "backup_dir": gf::editor_backup_dir(&gpath).to_string_lossy(),
        "rows": rows,
        "manual": manual,
        "auto": auto,
        "max_backups": gf::glossary_backup_limit(&st.config, "auto"),
        "max_manual_backups": gf::glossary_backup_limit(&st.config, gf::MANUAL_BACKUP),
    })
}

async fn list_backups(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let (book_id, _, out_dir) = crate::resolve_glossary_target(&st, q.get("book").map(String::as_str).unwrap_or(""));
    Json(backup_view(&st, &book_id, out_dir.as_deref())).into_response()
}

#[derive(Deserialize)]
struct BookBody {
    #[serde(default)]
    book: String,
}

async fn create_backup(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<BookBody>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let (book_id, _, out_dir) = crate::resolve_glossary_target(&st, &body.book);
    let terms = st.glossary.list(&book_id).unwrap_or_default();
    if terms.is_empty() {
        return err_resp(StatusCode::UNPROCESSABLE_ENTITY, "The glossary is empty: nothing to back up.");
    }
    let gpath = crate::glossary_file_path_for(&st, &book_id, out_dir.as_deref());
    match gf::create_glossary_backup(&st.config, &gpath, &gf::entries_data(&terms), gf::MANUAL_BACKUP) {
        Ok(gf::BackupOutcome::Written(path, removed)) => {
            let mut view = backup_view(&st, &book_id, out_dir.as_deref());
            view["created"] = json!(path.to_string_lossy());
            view["removed"] = json!(removed);
            Json(view).into_response()
        }
        Ok(gf::BackupOutcome::Skipped) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, "Nothing to back up."),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct RestoreBody {
    #[serde(default)]
    book: String,
    path: String,
}

async fn restore_backup(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<RestoreBody>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let (book_id, name, out_dir) = crate::resolve_glossary_target(&st, &body.book);
    let gpath = crate::glossary_file_path_for(&st, &book_id, out_dir.as_deref());
    let backup = PathBuf::from(&body.path);
    // Only this glossary's own backups can be restored.
    if backup.parent() != Some(gf::editor_backup_dir(&gpath).as_path()) || !backup.is_file() {
        return err_resp(StatusCode::NOT_FOUND, "Backup not found");
    }
    let types = glossarion_core::glossary_output::custom_entry_types(&st.config);
    let items = match glossarion_core::glossary::parse_glossary_file_items_typed(&backup, &types) {
        Ok(items) => items,
        Err(e) => return err_resp(StatusCode::UNPROCESSABLE_ENTITY, format!("Could not read the backup: {e}")),
    };
    let terms: Vec<_> = items.into_iter().map(|(t, _)| t).collect();
    // "Before Restore Backup": the current glossary is backed up first.
    let current = st.glossary.list(&book_id).unwrap_or_default();
    let _ = gf::create_glossary_backup(&st.config, &gpath, &gf::entries_data(&current), "before_restore");
    if let Err(e) = st.glossary.replace_all(&book_id, &terms) {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    if let Some(dir) = out_dir.as_deref() {
        let _ = st.glossary.save_edited_files(&book_id, dir);
    }
    crate::record_glossary_history(&st, &book_id, out_dir.as_deref(), "editor_save", false, "restore backup");
    let total = st.glossary.list(&book_id).map(|v| v.len()).unwrap_or(0);
    st.bus.emit_glossary_updated("restore", &book_id, total, 0, total, vec![]);
    let glossary = crate::build_glossary_view(&st, &book_id, &name).unwrap_or(Value::Null);
    let mut view = backup_view(&st, &book_id, out_dir.as_deref());
    view["glossary"] = glossary;
    view["restored"] = json!(terms.len());
    Json(view).into_response()
}

// ---------------------------------------------------------------------------------------------
// Auto-mapping preview
// ---------------------------------------------------------------------------------------------

async fn mapping_preview(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let mode = glossarion_core::glossary_rules::auto_glossary_mode(&st.config)
        .unwrap_or_else(|| "off".into())
        .trim()
        .to_ascii_lowercase();
    let source = q
        .get("book")
        .and_then(|b| st.db.get_book(b).ok().flatten())
        .map(|b| b.source_path)
        .unwrap_or_default();
    let resolved = if source.is_empty() {
        None
    } else {
        tgf::resolve_run_glossary(&st.config, &source, &mode)
    };
    Json(json!({
        "mode": mode,
        "auto_load": tgf::effective_auto_load(&st.config, &mode),
        "fuzzy": tgf::effective_fuzzy(&mode),
        "search_dirs": gf::glossary_search_dirs(&st.config).iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
        "source": source,
        "glossary": resolved.as_ref().map(|(p, _, _)| p.to_string_lossy().into_owned()),
        "origin": resolved.as_ref().map(|(_, s, _)| s.label()),
        "fuzzy_pct": resolved.as_ref().and_then(|(_, _, f)| *f),
    }))
    .into_response()
}

// ---------------------------------------------------------------------------------------------
// Unified glossary
// ---------------------------------------------------------------------------------------------

async fn unified_status(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(unified_glossary::status(&st.config, &st.glossary)).into_response()
}

async fn unified_rebuild(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    if st.jobs.snapshot().current.is_some() {
        return err_resp(
            StatusCode::CONFLICT,
            "Wait for the current translation/glossary run to finish before rebuilding.",
        );
    }
    let st_bg = st.clone();
    let lines = tokio::task::spawn_blocking(move || {
        let mut lines: Vec<String> = Vec::new();
        let bus = st_bg.bus.clone();
        let mut log = |text: String| {
            bus.log_stage("", "", "glossary", "info", "unified_glossary", text.clone(), None);
            lines.push(text);
        };
        log(format!(
            "📚 Unified glossary: Rebuild Now started ({})",
            gf::shared_glossary_dir(&st_bg.config)
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        ));
        if let Err(e) = unified_glossary::rebuild_now(&st_bg.config, &st_bg.glossary, &mut log) {
            log(format!("⚠️ Unified glossary rebuild failed: {e}"));
        }
        lines
    })
    .await
    .unwrap_or_default();
    let mut view = unified_glossary::status(&st.config, &st.glossary);
    view["log"] = json!(lines);
    Json(view).into_response()
}

// ---------------------------------------------------------------------------------------------
// Parallel EPUB Glossary
// ---------------------------------------------------------------------------------------------

fn parallel_prompts(st: &AppState) -> Value {
    let profiles = pe::profiles_from_config(&st.config);
    let active = pe::active_profile(&st.config, &profiles);
    let selection = st.config.get(pe::PARALLEL_EPUB_SELECTION_CONFIG_KEY).ok().flatten();
    json!({
        "profiles": profiles,
        "active_profile": active,
        "default_profile": pe::DEFAULT_PARALLEL_EPUB_PROFILE,
        "default_system_prompt": pe::default_system_prompt(),
        "wrapper_prompt": pe::wrapper_prompt(&st.config),
        "default_wrapper_prompt": pe::DEFAULT_PARALLEL_EPUB_WRAPPER_PROMPT,
        "last_raw_epub": st.config.get_str("parallel_epub_glossary_last_raw_epub").unwrap_or_default(),
        "last_translated_epub": st.config.get_str("parallel_epub_glossary_last_translated_epub").unwrap_or_default(),
        "selection": selection.unwrap_or(Value::Null),
    })
}

async fn parallel_settings(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(parallel_prompts(&st)).into_response()
}

#[derive(Deserialize)]
struct PairPaths {
    raw_path: String,
    translated_path: String,
}

struct LoadedPair {
    raw: Vec<pe::Document>,
    translated: Vec<pe::Document>,
    raw_order: Vec<String>,
    translated_order: Vec<String>,
    raw_error: String,
    translated_error: String,
}

fn load_pair(raw_path: &str, translated_path: &str) -> LoadedPair {
    let (raw, raw_order, raw_error) = pe::load_documents(Path::new(raw_path));
    let (translated, translated_order, translated_error) = pe::load_documents(Path::new(translated_path));
    LoadedPair { raw, translated, raw_order, translated_order, raw_error, translated_error }
}

fn doc_rows(docs: &[pe::Document], special: &[bool]) -> Vec<Value> {
    docs.iter()
        .enumerate()
        .map(|(i, d)| {
            json!({
                "filename": d.filename,
                "chars": d.text.chars().count(),
                "preview": d.text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(160).collect::<String>(),
                "special": special.get(i).copied().unwrap_or(false),
            })
        })
        .collect()
}

async fn parallel_load(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<PairPaths>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let cfg = st.config.clone();
    let raw_path = body.raw_path.trim().to_string();
    let translated_path = body.translated_path.trim().to_string();
    let result = tokio::task::spawn_blocking(move || {
        let pair = load_pair(&raw_path, &translated_path);
        let rule = glossarion_translator::chapter_rules::SpecialFileRule::load(&cfg);
        let pred = |f: &str| rule.is_special(f);
        // "Never consider in-between files as special" (on): documents between chapters are protected.
        let protect = cfg.get_bool_any(&["never_consider_in_between_files_as_special"], true);
        let raw_special = pe::chapter_special_flags(&pair.raw, &pred, protect, &pair.raw_order);
        let tr_special = pe::chapter_special_flags(&pair.translated, &pred, protect, &pair.translated_order);
        let auto = pe::auto_map(&pair.raw, &pair.translated, true, Some(&raw_special), Some(&tr_special));
        // A pair used before comes back as it was saved (the mapping sidecar, else the last selection).
        let saved = pe::read_mapping_sidecar(&cfg, &raw_path).or_else(|| {
            cfg.get(pe::PARALLEL_EPUB_SELECTION_CONFIG_KEY)
                .ok()
                .flatten()
                .and_then(|v| serde_json::from_value::<pe::Selection>(v).ok())
                .filter(|s| {
                    tgf::normalize_key(&s.raw_path) == tgf::normalize_key(&raw_path)
                        && tgf::normalize_key(&s.translated_path) == tgf::normalize_key(&translated_path)
                })
        });
        let restored = saved.as_ref().map(|s| {
            let (pairs, skipped) = pe::restore_pairs(&pair.raw, &pair.translated, &s.mapping);
            json!({
                "pairs": pairs.iter().map(|(r, t)| json!([r, t])).collect::<Vec<_>>(),
                "skipped": skipped,
                "wrapper_prompt": s.wrapper_prompt,
                "system_prompt": s.system_prompt,
                "profile_name": s.profile_name,
            })
        });
        json!({
            "raw_path": raw_path,
            "translated_path": translated_path,
            "raw": doc_rows(&pair.raw, &raw_special),
            "translated": doc_rows(&pair.translated, &tr_special),
            "raw_error": pair.raw_error,
            "translated_error": pair.translated_error,
            "auto_mapping": auto,
            "saved": restored.unwrap_or(Value::Null),
        })
    })
    .await;
    match result {
        Ok(v) => {
            // The dialog opens with these files next time.
            patch_config(
                &st,
                vec![
                    ("parallel_epub_glossary_last_raw_epub", v["raw_path"].clone()),
                    ("parallel_epub_glossary_last_translated_epub", v["translated_path"].clone()),
                ],
            );
            Json(v).into_response()
        }
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct RunBody {
    raw_path: String,
    translated_path: String,
    /// `[raw index, translated index]` of each mapped row.
    mapping: Vec<(usize, usize)>,
    wrapper_prompt: String,
    system_prompt: String,
    #[serde(default)]
    profile_name: String,
    /// The profiles as edited in the dialog (saved like `_persist_prompt_settings`).
    #[serde(default)]
    profiles: Option<Map<String, Value>>,
}

async fn parallel_run(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<RunBody>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_path = body.raw_path.trim().to_string();
    let translated_path = body.translated_path.trim().to_string();
    let Some(book) = st.db.get_book(&raw_path).ok().flatten() else {
        return err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Add the raw EPUB to the Library first: its glossary is the book's glossary.",
        );
    };
    let profile_name = if body.profile_name.trim().is_empty() {
        pe::DEFAULT_PARALLEL_EPUB_PROFILE.to_string()
    } else {
        body.profile_name.trim().to_string()
    };
    let cfg = st.config.clone();
    let book_id = book.id.clone();
    let out_dir = PathBuf::from(&book.output_folder);
    let wrapper = body.wrapper_prompt.clone();
    let system_prompt = body.system_prompt.clone();
    let mapping = body.mapping.clone();
    let (rp, tp) = (raw_path.clone(), translated_path.clone());
    let prepared = tokio::task::spawn_blocking(move || -> Result<(Vec<glossarion_core::progress::ChapterProgress>, pe::Selection), String> {
        let pair = load_pair(&rp, &tp);
        if let Some((title, text)) =
            pe::validate_pair(&rp, &tp, &pair.raw, &pair.translated, &wrapper, &system_prompt, &mapping)
        {
            return Err(format!("{title}: {text}"));
        }
        if mapping.iter().any(|(r, t)| *r >= pair.raw.len() || *t >= pair.translated.len()) {
            return Err("Mapping Required: a mapped HTML file no longer exists; load the pair again.".into());
        }
        let selection = pe::Selection {
            version: 1,
            raw_path: rp.clone(),
            translated_path: tp.clone(),
            mapping: mapping
                .iter()
                .map(|(r, t)| pe::SavedPair {
                    raw_index: *r as i64,
                    translated_index: *t as i64,
                    raw_filename: pair.raw[*r].filename.clone(),
                    translated_filename: pair.translated[*t].filename.clone(),
                })
                .collect(),
            wrapper_prompt: wrapper.clone(),
            system_prompt: system_prompt.clone(),
            profile_name: String::new(),
        };
        let _ = pe::write_mapping_sidecar(&cfg, &selection);
        let chapters = pe::write_pair_documents(
            &out_dir.join("parallel_epub_pairs"),
            &book_id,
            &pair.raw,
            &pair.translated,
            &mapping,
            &wrapper,
        )
        .map_err(|e| e.to_string())?;
        Ok((chapters, selection))
    })
    .await;
    let (chapters, mut selection) = match prepared {
        Ok(Ok(v)) => v,
        Ok(Err(msg)) => return err_resp(StatusCode::UNPROCESSABLE_ENTITY, msg),
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    selection.profile_name = profile_name.clone();
    // `_persist_prompt_settings` and the activated pair (`parallel_epub_pair_selection`).
    let mut values: Vec<(&str, Value)> = vec![
        ("parallel_epub_glossary_active_profile", json!(profile_name)),
        ("parallel_epub_glossary_wrapper_prompt", json!(body.wrapper_prompt)),
        (pe::PARALLEL_EPUB_SELECTION_CONFIG_KEY, serde_json::to_value(&selection).unwrap_or(Value::Null)),
        ("parallel_epub_glossary_last_raw_epub", json!(raw_path)),
        ("parallel_epub_glossary_last_translated_epub", json!(translated_path)),
    ];
    if let Some(p) = body.profiles {
        values.push(("parallel_epub_glossary_profiles", Value::Object(p)));
    }
    patch_config(&st, values);
    match st
        .jobs
        .submit_parallel_epub_glossary_job(book.id.clone(), chapters, body.system_prompt.clone())
    {
        Ok(info) => Json(json!({ "job": info, "book_id": book.id, "pairs": body.mapping.len() })).into_response(),
        Err(e) => err_resp(StatusCode::CONFLICT, e.to_string()),
    }
}

async fn parallel_clear(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    patch_config(
        &st,
        vec![
            (pe::PARALLEL_EPUB_SELECTION_CONFIG_KEY, json!({})),
            ("parallel_epub_glossary_last_raw_epub", json!("")),
            ("parallel_epub_glossary_last_translated_epub", json!("")),
        ],
    );
    Json(parallel_prompts(&st)).into_response()
}
