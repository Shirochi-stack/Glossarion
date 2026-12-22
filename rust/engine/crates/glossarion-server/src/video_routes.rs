//! A video's page of the Progress manager (`video_job.rs`, PySide6 `Retranslation_GUI`'s video view): its stages, and
//! what its buttons do. The batches of one language are an ordinary book's progress.

use crate::{err_resp, AppState};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use glossarion_core::db::BookRecord;
use glossarion_translator::runner::{JobInfo, PipelineOptions};
use glossarion_translator::subtitle_ocr;
use glossarion_translator::subtitle_style::{font_name, load_styles};
use glossarion_translator::video_job::{backend_choices, first_api_entry, is_video_book};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/video/progress", get(progress))
        .route("/api/video/backends", get(backends))
        .route("/api/video/retranslate", post(retranslate))
        .route("/api/video/retranscribe", post(retranscribe))
        .route("/api/video/reread", post(reread))
        .route("/api/video/output", post(output))
        .route("/api/video/ocr/models", get(ocr_models))
        .route("/api/video/ocr/custom", post(ocr_custom))
        .route("/api/video/style/load", post(load_style))
        .route("/api/video/style/font", post(load_font))
}

/// `book`: the video's id, path or output folder, or one of its languages.
#[derive(Deserialize)]
struct BookRef {
    book: String,
    /// The language to translate again; none: all of them.
    #[serde(default)]
    tag: Option<String>,
    /// The audio parts to transcribe again.
    #[serde(default)]
    parts: Vec<usize>,
}

fn answer(st: &AppState, headers: &HeaderMap, work: impl FnOnce() -> anyhow::Result<Value>) -> Response {
    if !st.authorized(headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match work() {
        Ok(value) => Json(value).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn progress(State(st): State<AppState>, headers: HeaderMap, Query(q): Query<BookRef>) -> Response {
    answer(&st, &headers, || st.jobs.video_progress(&q.book))
}

async fn backends(State(st): State<AppState>, headers: HeaderMap) -> Response {
    answer(&st, &headers, || Ok(json!({"backends": backend_choices(&st.config), "api_entry": first_api_entry(&st.config)})))
}

async fn retranslate(State(st): State<AppState>, headers: HeaderMap, Json(q): Json<BookRef>) -> Response {
    answer(&st, &headers, || st.jobs.retranslate_video(&q.book, q.tag.as_deref()).map(|_| json!({"ok": true})))
}

async fn retranscribe(State(st): State<AppState>, headers: HeaderMap, Json(q): Json<BookRef>) -> Response {
    answer(&st, &headers, || st.jobs.retranscribe_video(&q.book, &q.parts).map(|_| json!({"ok": true})))
}

async fn reread(State(st): State<AppState>, headers: HeaderMap, Json(q): Json<BookRef>) -> Response {
    answer(&st, &headers, || st.jobs.reread_video(&q.book).map(|_| json!({"ok": true})))
}

/// "Read with" under Settings > Subtitles: `[value, label]`.
async fn ocr_models(State(st): State<AppState>, headers: HeaderMap) -> Response {
    answer(&st, &headers, || Ok(json!({"models": subtitle_ocr::model_choices(&st.config)})))
}

#[derive(Deserialize)]
struct CustomModel {
    id: String,
}

/// The setting's value for a Hugging Face model the user typed.
async fn ocr_custom(State(st): State<AppState>, headers: HeaderMap, Json(q): Json<CustomModel>) -> Response {
    answer(&st, &headers, || Ok(json!({"model": subtitle_ocr::custom_choice(&q.id)?})))
}

async fn output(State(st): State<AppState>, headers: HeaderMap, Json(q): Json<BookRef>) -> Response {
    answer(&st, &headers, || Ok(json!(st.jobs.submit_video_output(&q.book)?)))
}

/// A file picked in the subtitle style editor.
#[derive(Deserialize)]
struct StyleFile {
    path: PathBuf,
}

/// "Load ASS style": the styles of an .ass or .ssa file as `[name, style line]`.
async fn load_style(State(st): State<AppState>, headers: HeaderMap, Json(q): Json<StyleFile>) -> Response {
    answer(&st, &headers, || Ok(json!({"styles": load_styles(&q.path)?})))
}

/// The name a font file has in a style, and the file itself for the preview.
async fn load_font(State(st): State<AppState>, headers: HeaderMap, Json(q): Json<StyleFile>) -> Response {
    answer(&st, &headers, || {
        let font = font_name(&q.path)?;
        Ok(json!({"font": font, "data": BASE64.encode(std::fs::read(&q.path)?)}))
    })
}

/// The book of a video or audio file (not one of its languages).
pub(crate) fn is_video(st: &AppState, book: &BookRecord) -> bool {
    st.progress.list_chapters(&book.id).is_ok_and(|(_, rows)| is_video_book(book, rows.len()))
}

/// "Retranslate" on a video's row translates all its languages again (`keys`: the row was picked), or what is
/// missing of them; its output stays until the new one is there. None: `target` is not a video.
pub(crate) fn retranslate_picked(st: &AppState, target: &str, keys: Option<&[String]>) -> Option<anyhow::Result<JobInfo>> {
    let book = st.db.get_book(target).ok().flatten().filter(|b| is_video(st, b))?;
    if keys.is_some_and(|k| !k.is_empty()) {
        if let Err(e) = st.jobs.retranslate_video(&book.id, None) {
            return Some(Err(e));
        }
    }
    Some(st.jobs.submit_translation_with_options(vec![book.id], PipelineOptions::default()))
}
