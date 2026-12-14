//! The dependency welcome screen's API: the runtime data files (glossarion_translator::runtime_data)
//! and whether the screen was answered. Manga's ONNX Runtime and models keep their own API
//! (`/api/manga/deps*`, parity.rs); the screen calls both.
//!
//! - `GET  /api/runtime-deps`           data items (size, installed, progress) and the welcome state
//! - `POST /api/runtime-deps/download`  `{"ids": [...]}`: download those items in the background
//! - `POST /api/runtime-deps/cancel`    stop running data downloads (partial files resume later)
//! - `POST /api/runtime-deps/welcome`   `{"choice": {...}}`: remember the answer; the screen stays away
//!
//! The answer lives in `<data dir>/deps/welcome.json`.

use crate::{err_resp, AppState};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use glossarion_translator::runtime_data;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/runtime-deps", get(status_route))
        .route("/api/runtime-deps/download", post(download_route))
        .route("/api/runtime-deps/cancel", post(cancel_route))
        .route("/api/runtime-deps/welcome", post(welcome_route))
}

fn welcome_path(data_dir: &Path) -> PathBuf {
    glossarion_translator::manga_deps::deps_dir(data_dir).join("welcome.json")
}

fn read_welcome(data_dir: &Path) -> Value {
    std::fs::read(welcome_path(data_dir))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .filter(|v| v.is_object())
        .unwrap_or(Value::Null)
}

fn status_json(data_dir: &Path) -> Value {
    let welcome = read_welcome(data_dir);
    json!({
        "items": runtime_data::status(data_dir),
        "welcome": {
            "done": !welcome.is_null(),
            "choice": welcome.get("choice").cloned().unwrap_or(Value::Null),
        },
        "deps_dir": glossarion_translator::manga_deps::deps_dir(data_dir).to_string_lossy(),
    })
}

async fn status_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(status_json(&st.paths.data_dir)).into_response()
}

async fn download_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let ids: Vec<&str> = body
        .get("ids")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
        .unwrap_or_default();
    for id in ids {
        let Some(asset) = runtime_data::asset(id) else {
            return err_resp(StatusCode::BAD_REQUEST, format!("unknown runtime dependency: {id}"));
        };
        runtime_data::request(&st.paths.data_dir, asset, false);
    }
    Json(status_json(&st.paths.data_dir)).into_response()
}

async fn cancel_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    runtime_data::cancel_all();
    Json(status_json(&st.paths.data_dir)).into_response()
}

async fn welcome_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let path = welcome_path(&st.paths.data_dir);
    let record = json!({
        "choice": body.get("choice").cloned().unwrap_or(Value::Null),
        "at": chrono::Utc::now().to_rfc3339(),
    });
    let write = || -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&record).unwrap_or_default())?;
        std::fs::rename(&tmp, &path)
    };
    if let Err(e) = write() {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, format!("could not save {}: {e}", path.display()));
    }
    Json(status_json(&st.paths.data_dir)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_welcome_answer_is_remembered() {
        let tmp = tempfile::tempdir().unwrap();
        let s = status_json(tmp.path());
        assert_eq!(s["welcome"]["done"], json!(false));
        assert_eq!(s["items"].as_array().unwrap().len(), runtime_data::ASSETS.len());
        assert!(s["items"][0]["size"].as_u64().unwrap() > 1_000_000);
        std::fs::create_dir_all(welcome_path(tmp.path()).parent().unwrap()).unwrap();
        std::fs::write(welcome_path(tmp.path()), br#"{"choice":{"manga":false,"tokenizer":true}}"#).unwrap();
        let s = status_json(tmp.path());
        assert_eq!(s["welcome"]["done"], json!(true));
        assert_eq!(s["welcome"]["choice"]["manga"], json!(false));
    }
}
