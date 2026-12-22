//! The dependency welcome screen's API: the runtime data files (glossarion_translator::runtime_data)
//! and whether the screen was answered. Manga's ONNX Runtime and models keep their own API
//! (`/api/manga/deps*`, parity.rs); the screen calls both.
//!
//! - `GET  /api/runtime-deps`           data items (size, installed, progress) and the welcome state
//! - `POST /api/runtime-deps/download`  `{"ids": [...]}`: download those items in the background
//! - `POST /api/runtime-deps/cancel`    stop running data downloads (partial files resume later)
//! - `POST /api/runtime-deps/welcome`   `{"choice": {...}}`: remember the answer; the screen stays away
//! - `POST /api/runtime-deps/compute`   `{"device": "cpu"|"gpu"}`: the CPU / GPU choice (PyTorch and ONNX Runtime)
//! - `POST /api/runtime-deps/torch/download` `{"device": "cpu"|"gpu"}`: save the choice, download that libtorch
//! - `POST /api/runtime-deps/torch/cancel`   stop the libtorch download (it resumes later)
//! - `POST /api/runtime-deps/torch/check`    open the installed libtorch once and report whether it loads
//! - `POST /api/runtime-deps/ffmpeg/download` download the pinned ffmpeg and ffprobe (`ffmpeg_deps`, never bundled)
//! - `POST /api/runtime-deps/ffmpeg/cancel`   stop the ffmpeg download (it resumes later)
//! - `POST /api/runtime-deps/pdfium/download` download the PDF page renderer (PDFium)
//! - `POST /api/runtime-deps/pdfium/cancel`   stop the PDFium download (it resumes later)
//! - `GET  /api/download-confirm`        the one-time download questions waiting for an answer
//! - `POST /api/download-confirm/answer` `{"id": n, "accept": bool}`, or `{"id", "choice", "remember"}`
//! - `GET  /api/packages`                Settings > About & Updates > Packages (`glossarion_translator::packages`)
//! - `POST /api/packages/install`        `{"id": "manga"}`: start that package's download
//! - `POST /api/packages/cancel`         `{"id": "manga"}`: stop it (it resumes later)
//! - `POST /api/packages/remove`         `{"id": "manga"}`: delete it (`restart_required` when files are in use)
//!
//! The answer lives in `<data dir>/deps/welcome.json`, the CPU / GPU choice in `deps/compute.json`.

use crate::{err_resp, AppState};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use glossarion_translator::compute::{self, Device};
use glossarion_translator::{ffmpeg_deps, packages, pdfium_deps, runtime_data, torch_deps};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/runtime-deps", get(status_route))
        .route("/api/runtime-deps/download", post(download_route))
        .route("/api/runtime-deps/cancel", post(cancel_route))
        .route("/api/runtime-deps/welcome", post(welcome_route))
        .route("/api/runtime-deps/compute", post(compute_route))
        .route("/api/runtime-deps/torch/download", post(torch_download_route))
        .route("/api/runtime-deps/torch/cancel", post(torch_cancel_route))
        .route("/api/runtime-deps/torch/check", post(torch_check_route))
        .route("/api/runtime-deps/ffmpeg/download", post(ffmpeg_download_route))
        .route("/api/runtime-deps/ffmpeg/cancel", post(ffmpeg_cancel_route))
        .route("/api/runtime-deps/pdfium/download", post(pdfium_download_route))
        .route("/api/runtime-deps/pdfium/cancel", post(pdfium_cancel_route))
        .route("/api/download-confirm", get(confirm_pending_route))
        .route("/api/download-confirm/answer", post(confirm_answer_route))
        .route("/api/packages", get(packages_route))
        .route("/api/packages/install", post(packages_install_route))
        .route("/api/packages/cancel", post(packages_cancel_route))
        .route("/api/packages/remove", post(packages_remove_route))
}

fn manga_settings(st: &AppState) -> glossarion_translator::manga_settings::MangaSettings {
    glossarion_translator::manga_settings::MangaSettings::load(&st.config)
}

fn packages_json(st: &AppState) -> Value {
    serde_json::to_value(packages::statuses(&st.paths.data_dir, &manga_settings(st))).unwrap_or(Value::Null)
}

fn body_id(body: &Value) -> &str {
    body.get("id").and_then(Value::as_str).unwrap_or("")
}

async fn packages_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(packages_json(&st)).into_response()
}

async fn packages_install_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    if let Err(e) = packages::install(&st.paths.data_dir, &manga_settings(&st), body_id(&body)) {
        return err_resp(StatusCode::BAD_REQUEST, e);
    }
    Json(packages_json(&st)).into_response()
}

async fn packages_cancel_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    if let Err(e) = packages::cancel(&st.paths.data_dir, body_id(&body)) {
        return err_resp(StatusCode::BAD_REQUEST, e);
    }
    Json(packages_json(&st)).into_response()
}

async fn packages_remove_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match packages::remove(&st.paths.data_dir, &manga_settings(&st), body_id(&body)) {
        Ok(r) => {
            let mut v = packages_json(&st);
            v["removed"] = json!(r);
            Json(v).into_response()
        }
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e),
    }
}

/// The one-time download questions waiting for the user (KoboldCpp models, the local voice, the
/// Ollama install). Polling marks a window as there to ask: with none, downloads go ahead.
async fn confirm_pending_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    glossarion_providers::download_confirm::mark_watched();
    Json(json!({ "questions": glossarion_providers::download_confirm::pending() })).into_response()
}

/// `{"id": n, "accept": bool}`, or for a question with its own buttons `{"id": n, "choice": id,
/// "remember": bool}` ("Don't ask again": the answer's setting is saved and returned in `saved`).
async fn confirm_answer_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Some(id) = body.get("id").and_then(Value::as_u64) else {
        return err_resp(StatusCode::BAD_REQUEST, "id is required");
    };
    let accept = body.get("accept").and_then(Value::as_bool).unwrap_or(false);
    let choice = body.get("choice").and_then(Value::as_str);
    let found = match choice {
        Some(c) => glossarion_providers::download_confirm::answer_choice(id, c),
        None => glossarion_providers::download_confirm::answer(id, accept),
    };
    if !found {
        return err_resp(StatusCode::NOT_FOUND, "That question was already answered");
    }
    let mut saved = serde_json::Map::new();
    if body.get("remember").and_then(Value::as_bool).unwrap_or(false) {
        if let Some((key, value)) = glossarion_providers::local_models::remember_gpu_answer(choice.unwrap_or("")) {
            saved.insert(key.into(), json!(value));
            if let Err(e) = st.config.patch(&saved) {
                return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
            }
        }
    }
    Json(json!({ "ok": true, "saved": saved })).into_response()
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
        "compute": {
            "device": compute::effective(data_dir),
            "gpu_kind": compute::gpu_kind(),
        },
        "torch": torch_deps::status(data_dir),
        "ffmpeg": ffmpeg_deps::status(data_dir),
        "pdfium": pdfium_deps::status(data_dir),
    })
}

async fn pdfium_download_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    if let Err(e) = pdfium_deps::start_install(&st.paths.data_dir) {
        return err_resp(StatusCode::BAD_REQUEST, e.to_string());
    }
    Json(status_json(&st.paths.data_dir)).into_response()
}

async fn pdfium_cancel_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    pdfium_deps::cancel_install(&st.paths.data_dir);
    Json(status_json(&st.paths.data_dir)).into_response()
}

fn body_device(body: &Value) -> Result<Device, Response> {
    let raw = body.get("device").and_then(|v| v.as_str()).unwrap_or("");
    let device = Device::parse(raw).ok_or_else(|| err_resp(StatusCode::BAD_REQUEST, format!("device must be cpu or gpu (got {raw:?})")))?;
    if device == Device::Gpu && compute::gpu_kind().is_none() {
        return Err(err_resp(StatusCode::BAD_REQUEST, "GPU is not offered on this system"));
    }
    Ok(device)
}

async fn compute_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let device = match body_device(&body) {
        Ok(d) => d,
        Err(r) => return r,
    };
    if let Err(e) = compute::save(&st.paths.data_dir, device) {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, format!("could not save the CPU / GPU choice: {e}"));
    }
    Json(status_json(&st.paths.data_dir)).into_response()
}

async fn torch_download_route(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let device = match body_device(&body) {
        Ok(d) => d,
        Err(r) => return r,
    };
    if let Err(e) = compute::save(&st.paths.data_dir, device) {
        return err_resp(StatusCode::INTERNAL_SERVER_ERROR, format!("could not save the CPU / GPU choice: {e}"));
    }
    if let Err(e) = torch_deps::start_install(&st.paths.data_dir, device) {
        return err_resp(StatusCode::BAD_REQUEST, e.to_string());
    }
    Json(status_json(&st.paths.data_dir)).into_response()
}

async fn torch_cancel_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    torch_deps::cancel_install(&st.paths.data_dir);
    Json(status_json(&st.paths.data_dir)).into_response()
}

async fn torch_check_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let data_dir = st.paths.data_dir.clone();
    let _ = tokio::task::spawn_blocking(move || torch_deps::check(&data_dir)).await;
    Json(status_json(&st.paths.data_dir)).into_response()
}

async fn ffmpeg_download_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    if let Err(e) = ffmpeg_deps::start_install(&st.paths.data_dir) {
        return err_resp(StatusCode::BAD_REQUEST, e.to_string());
    }
    Json(status_json(&st.paths.data_dir)).into_response()
}

async fn ffmpeg_cancel_route(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    ffmpeg_deps::cancel_install(&st.paths.data_dir);
    Json(status_json(&st.paths.data_dir)).into_response()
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

    #[test]
    fn the_status_carries_the_compute_choice_and_pytorch_off() {
        let tmp = tempfile::tempdir().unwrap();
        let s = status_json(tmp.path());
        assert_eq!(s["compute"]["device"], json!("cpu"));
        assert_eq!(s["torch"]["installed"], Value::Null);
        assert_eq!(s["torch"]["version"], json!(torch_deps::TORCH_VERSION));
        let variants = s["torch"]["variants"].as_array().unwrap();
        if let Some(cpu) = variants.first() {
            assert_eq!(cpu["device"], json!("cpu"));
            assert!(cpu["size"].as_u64().unwrap() > 50_000_000);
            assert_eq!(cpu["installed"], json!(false));
        }
        assert!(body_device(&json!({"device": "tpu"})).is_err());
        assert_eq!(body_device(&json!({"device": "cpu"})).ok(), Some(Device::Cpu));
        assert_eq!(body_device(&json!({"device": "gpu"})).is_ok(), compute::gpu_kind().is_some());
        compute::save(tmp.path(), Device::Gpu).unwrap();
        let s = status_json(tmp.path());
        assert_eq!(s["compute"]["device"], json!(if compute::gpu_kind().is_some() { "gpu" } else { "cpu" }));
    }

    #[test]
    fn the_status_offers_ffmpeg_not_installed() {
        let tmp = tempfile::tempdir().unwrap();
        let s = status_json(tmp.path());
        assert_eq!(s["ffmpeg"]["installed"], json!(false));
        assert_eq!(s["ffmpeg"]["version"], json!(ffmpeg_deps::FFMPEG_VERSION));
        assert_eq!(s["ffmpeg"]["supported"], json!(ffmpeg_deps::current_asset().is_some()));
        if ffmpeg_deps::current_asset().is_some() {
            assert!(s["ffmpeg"]["size"].as_u64().unwrap() > 10_000_000);
        }
        assert_eq!(s["ffmpeg"]["progress"]["running"], json!(false));
    }

    async fn body_of(r: Response) -> (StatusCode, Value) {
        let status = r.status();
        let bytes = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn the_packages_routes_list_refuse_and_remove() {
        let tmp = tempfile::tempdir().unwrap();
        let st = AppState::open(tmp.path(), String::new()).unwrap();
        let (code, v) = body_of(packages_route(State(st.clone()), HeaderMap::new()).await).await;
        assert_eq!(code, StatusCode::OK);
        let ids: Vec<&str> = v["packages"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect();
        assert_eq!(ids, vec!["app", "manga", "gpu", "pytorch", "huggingface", "qa_truncation", "argos", "ffmpeg"]);
        assert_eq!(v["packages"][0]["label"], json!("Built in"));
        assert_eq!(v["groups"][0], json!(["mandatory", "Mandatory"]));
        assert_eq!(v["busy"], Value::Null);

        // not in Glossarion Rust / unknown / the app itself
        let (code, v) = body_of(packages_install_route(State(st.clone()), HeaderMap::new(), Json(json!({"id": "argos"}))).await).await;
        assert_eq!(code, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], json!("Glossarion Rust has no Argos Translate."));
        let (code, v) = body_of(packages_remove_route(State(st.clone()), HeaderMap::new(), Json(json!({"id": "app"}))).await).await;
        assert_eq!(code, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"], json!("Glossarion is built into this app and cannot be removed."));
        let (code, _) = body_of(packages_cancel_route(State(st.clone()), HeaderMap::new(), Json(json!({"id": "x"}))).await).await;
        assert_eq!(code, StatusCode::BAD_REQUEST);

        // removing a package that is not there is a no-op that still answers with the list
        let (code, v) = body_of(packages_remove_route(State(st.clone()), HeaderMap::new(), Json(json!({"id": "qa_truncation"}))).await).await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(v["removed"], json!({"removed": "qa_truncation", "restart_required": false}));
        assert_eq!(v["packages"].as_array().unwrap().len(), 8);
    }

    #[test]
    fn the_status_offers_the_pdf_page_renderer_not_installed() {
        let tmp = tempfile::tempdir().unwrap();
        let s = status_json(tmp.path());
        assert_eq!(s["pdfium"]["installed"], json!(false));
        assert_eq!(s["pdfium"]["build"], json!("chromium/8206"));
        if s["pdfium"]["supported"] == json!(true) {
            assert!(s["pdfium"]["size"].as_u64().unwrap() > 1_000_000);
        }
    }
}
