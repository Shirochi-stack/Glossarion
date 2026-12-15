//! Book review files for the Review panel (`review_dialog.py`'s load, 💾 Save, 🗑️ Delete and
//! ↩️ Restore). The review itself runs as the "review" job (`JobEngine::submit_review_job`).
//!
//! Every request names the selected books in order (`inputs`); the review paths follow Volume Mode
//! (`review_volume_mode`) like `review_paths_for`.

use crate::{err_resp, AppState};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use glossarion_translator::review::{
    count_review_tokens, latest_review_backup, move_review_to_backups, restore_review_backup, review_paths_for,
    ReviewSettings, SpecialFileRules, BUILTIN_REVIEW_PROMPT_PROFILES, DEFAULT_FINAL_REVIEW_PROMPT, DEFAULT_REVIEW_PROMPT,
};
use serde_json::{json, Value};
use std::path::PathBuf;

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/review/state", post(review_state))
        .route("/api/review/save", post(review_save))
        .route("/api/review/delete", post(review_delete))
        .route("/api/review/restore", post(review_restore))
}

struct Selection {
    sources: Vec<PathBuf>,
    folders: Vec<PathBuf>,
    volume_mode: bool,
}

impl Selection {
    fn review_paths(&self) -> Vec<PathBuf> {
        review_paths_for(&self.folders, self.volume_mode)
    }
}

fn selection(st: &AppState, body: &Value) -> Result<Selection, String> {
    let inputs: Vec<String> = body
        .get("inputs")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let mut sources = Vec::new();
    let mut folders = Vec::new();
    for input in &inputs {
        let book = st
            .db
            .get_book(input)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("Book not found: {input}"))?;
        let folder = PathBuf::from(&book.output_folder);
        if !folders.contains(&folder) {
            sources.push(PathBuf::from(&book.source_path));
            folders.push(folder);
        }
    }
    if folders.is_empty() {
        return Err("No file selected".into());
    }
    let volume_mode = ReviewSettings::from_config(&st.config).volume_mode;
    Ok(Selection { sources, folders, volume_mode })
}

fn paths_json(paths: &[PathBuf]) -> Vec<String> {
    paths.iter().map(|p| p.to_string_lossy().into_owned()).collect()
}

fn state_json(sel: &Selection, tokens: Option<usize>) -> Value {
    let paths = sel.review_paths();
    let text = paths.first().and_then(|p| std::fs::read_to_string(p).ok());
    let backup = latest_review_backup(&paths)
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
    json!({
        "paths": paths_json(&paths),
        "text": text,
        "latest_backup": backup,
        "volume_mode": sel.volume_mode,
        "tokens": tokens,
        "default_system_prompt": DEFAULT_REVIEW_PROMPT,
        "default_final_prompt": DEFAULT_FINAL_REVIEW_PROMPT,
        // The built-in review prompt profiles (Default, On-device) with their shipped texts.
        "builtin_profiles": BUILTIN_REVIEW_PROMPT_PROFILES
            .iter()
            .map(|(name, system, final_prompt)| json!({ "name": name, "system": system, "final": final_prompt }))
            .collect::<Vec<_>>(),
    })
}

async fn run_blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    tokio::task::spawn_blocking(f).await.map_err(|e| e.to_string())?
}

/// The review shown for the selection, its latest backup and "📊 File tokens" (`count_tokens`).
async fn review_state(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let with_tokens = body.get("tokens").and_then(|v| v.as_bool()).unwrap_or(false);
    let st2 = st.clone();
    let res = run_blocking(move || {
        let sel = selection(&st2, &body)?;
        // the dialog counts the input of the review: every volume in Volume Mode, else the first file
        let tokens = with_tokens.then(|| {
            let rules = SpecialFileRules::from_config(&st2.config);
            let inputs = if sel.volume_mode { sel.sources.clone() } else { sel.sources[..1].to_vec() };
            count_review_tokens(&inputs, &rules)
        });
        Ok(state_json(&sel, tokens))
    })
    .await;
    match res {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

/// 💾 Save: the edited review into every review path.
async fn review_save(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let st2 = st.clone();
    let res = run_blocking(move || {
        let sel = selection(&st2, &body)?;
        let text = body.get("text").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        if !text.is_empty() {
            for p in sel.review_paths() {
                if let Some(parent) = p.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                std::fs::write(&p, &text).map_err(|e| e.to_string())?;
            }
        }
        Ok(state_json(&sel, None))
    })
    .await;
    match res {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

/// 🗑️ Delete: the review moved to `backups/review_<timestamp>.md` (`📭 No Review` when there is none).
async fn review_delete(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let st2 = st.clone();
    let res = run_blocking(move || {
        let sel = selection(&st2, &body)?;
        let stamp = chrono::Local::now().format("%Y%m%d_%H%M%S_%6f").to_string();
        let moved = move_review_to_backups(&sel.review_paths(), &stamp).map_err(|e| e.to_string())?;
        let mut v = state_json(&sel, None);
        v["backup"] = json!(moved);
        Ok(v)
    })
    .await;
    match res {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

/// ↩️ Restore: the newest backup copied over every review path.
async fn review_restore(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let st2 = st.clone();
    let res = run_blocking(move || {
        let sel = selection(&st2, &body)?;
        let restored = restore_review_backup(&sel.review_paths()).map_err(|e| e.to_string())?;
        if restored.is_none() {
            return Err("No backup found".into());
        }
        Ok(state_json(&sel, None))
    })
    .await;
    match res {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}
