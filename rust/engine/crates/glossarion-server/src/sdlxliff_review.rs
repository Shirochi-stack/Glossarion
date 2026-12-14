//! SDLXLIFF review: Machine Translation preview, Inject Machine Translation, Flag Inaccurate and
//! Undo All Edits (the Rust side of `src/sdlxliff_review_core.py`).
//!
//! State is kept on disk because every request is stateless:
//! * previews live in `<output>/SDLXLIFF/Machine_Translation/<output name>.json`, the file the
//!   Python reviewer writes;
//! * the text a row had before its first edit (for Undo All Edits) and the Flag Inaccurate marks
//!   live in the app data folder (`review_originals/<book>/<chapter>.json`), not in the output.

use crate::parity::{build_qa_diff, build_sdlxliff_piece, resolve_chapter_file};
use crate::sdlxliff_text::{
    accuracy_score, batch_html, extract_batch, inaccurate_reason, is_unchanged, language_code,
    normalize_provider, safe_file_stem, sanitize_id, source_hash, split_batches, DEFAULT_THRESHOLD,
};
use crate::{err_resp, AppState};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use glossarion_core::config::ConfigStore;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

const PROVIDER_KEY: &str = "sdlxliff_machine_translation_provider";
const THRESHOLD_KEY: &str = "sdlxliff_machine_translation_inaccuracy_threshold";
const DEEPL_KEY: &str = "sdlxliff_machine_translation_deepl_api_key";
const BING_KEY: &str = "sdlxliff_machine_translation_bing_api_key";
const BING_REGION: &str = "sdlxliff_machine_translation_bing_region";
const YANDEX_KEY: &str = "sdlxliff_machine_translation_yandex_api_key";
const YANDEX_FOLDER: &str = "sdlxliff_machine_translation_yandex_folder_id";

/// `MACHINE_TRANSLATION_PROVIDER_LABELS`.
const PROVIDER_LABELS: &[(&str, &str)] = &[
    ("auto", "Auto"),
    ("google", "Google"),
    ("deepl", "DeepL"),
    ("bing", "Bing"),
    ("argos", "Argos Translate"),
    ("yandex", "Yandex"),
];

pub(crate) fn attach(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/sdlxliff/save-row", post(save_row))
        .route("/api/sdlxliff/undo-row", post(undo_row))
        .route("/api/sdlxliff/flag-inaccurate", post(flag_inaccurate))
        .route("/api/sdlxliff/mt-preview", post(mt_preview))
        .route("/api/sdlxliff/mt-inject", post(mt_inject))
        .route(
            "/api/sdlxliff/mt-settings",
            get(get_mt_settings).post(set_mt_settings),
        )
}

// ---------------------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------------------

struct MtSettings {
    provider: String,
    threshold: f64,
    deepl_key: String,
    bing_key: String,
    bing_region: String,
    yandex_key: String,
    yandex_folder: String,
}

impl MtSettings {
    fn load(cfg: &ConfigStore) -> Self {
        let s = |k: &str| cfg.get_str(k).unwrap_or_default().trim().to_string();
        let mut threshold = cfg.get_f64_any(&[THRESHOLD_KEY], DEFAULT_THRESHOLD);
        if !(threshold > 0.0) {
            threshold = DEFAULT_THRESHOLD;
        }
        MtSettings {
            provider: normalize_provider(&s(PROVIDER_KEY)),
            threshold: threshold.clamp(1.0, 1000.0),
            deepl_key: s(DEEPL_KEY),
            bing_key: s(BING_KEY),
            bing_region: s(BING_REGION),
            yandex_key: s(YANDEX_KEY),
            yandex_folder: s(YANDEX_FOLDER),
        }
    }

    fn label(&self) -> &'static str {
        PROVIDER_LABELS
            .iter()
            .find(|(id, _)| *id == self.provider)
            .map(|(_, l)| *l)
            .unwrap_or("Auto")
    }

    fn deepl_ready(&self) -> bool {
        !self.deepl_key.is_empty()
    }
    fn bing_ready(&self) -> bool {
        !self.bing_key.is_empty()
    }
    fn yandex_ready(&self) -> bool {
        !self.yandex_key.is_empty() && !self.yandex_folder.is_empty()
    }
}

fn target_code(cfg: &ConfigStore) -> String {
    language_code(
        &cfg.get_str("output_language")
            .unwrap_or_else(|| "English".to_string()),
    )
}

fn authorized(st: &AppState, headers: &HeaderMap) -> bool {
    st.authorized(headers, None)
}

async fn get_mt_settings(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let s = MtSettings::load(&st.config);
    Json(json!({
        "provider": s.provider,
        "providers": PROVIDER_LABELS.iter().map(|(id, label)| json!({"id": id, "label": label})).collect::<Vec<_>>(),
        "threshold": s.threshold,
        "default_threshold": DEFAULT_THRESHOLD,
        "has_deepl_key": s.deepl_ready(),
        "has_bing_key": s.bing_ready(),
        "bing_region": s.bing_region,
        "has_yandex_key": !s.yandex_key.is_empty(),
        "yandex_folder_id": s.yandex_folder,
    }))
    .into_response()
}

async fn set_mt_settings(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&st, &headers) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let mut patch = Map::new();
    if let Some(p) = body.get("provider").and_then(|v| v.as_str()) {
        patch.insert(PROVIDER_KEY.into(), json!(normalize_provider(p)));
    }
    if let Some(t) = body.get("threshold").and_then(|v| v.as_f64()) {
        let mut t = if t > 0.0 { t.clamp(1.0, 1000.0) } else { DEFAULT_THRESHOLD };
        if (t - t.round()).abs() < 0.05 {
            t = t.round();
        }
        patch.insert(THRESHOLD_KEY.into(), json!(t));
    }
    for (field, key) in [
        ("deepl_api_key", DEEPL_KEY),
        ("bing_api_key", BING_KEY),
        ("bing_region", BING_REGION),
        ("yandex_api_key", YANDEX_KEY),
        ("yandex_folder_id", YANDEX_FOLDER),
    ] {
        if let Some(v) = body.get(field).and_then(|v| v.as_str()) {
            patch.insert(key.into(), json!(v.trim()));
        }
    }
    if !patch.is_empty() {
        if let Err(e) = st.config.patch(&patch) {
            return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
        }
    }
    get_mt_settings(State(st), headers).await
}

// ---------------------------------------------------------------------------------------------
// Files: Machine Translation entries and the originals / flags state
// ---------------------------------------------------------------------------------------------

fn mt_file_path(output_folder: &Path, output_name: &str) -> PathBuf {
    output_folder
        .join("SDLXLIFF")
        .join("Machine_Translation")
        .join(format!("{}.json", safe_file_stem(output_name)))
}

fn row_key(code: &str, row_index: usize, source: &str) -> String {
    format!("{code}|{row_index}||{}", source_hash(source))
}

fn read_mt_entries(path: &Path) -> Map<String, Value> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| v.get("entries").and_then(|e| e.as_object().cloned()))
        .unwrap_or_default()
}

/// Add `(row index, source, translation)` items to the Machine Translation file.
fn write_mt_entries(path: &Path, output_name: &str, code: &str, items: &[(usize, String, String)]) {
    if items.is_empty() {
        return;
    }
    let mut data = std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| json!({}));
    let mut entries = data
        .get("entries")
        .and_then(|e| e.as_object().cloned())
        .unwrap_or_default();
    for (row, source, translated) in items {
        entries.insert(
            row_key(code, *row, source),
            json!({
                "source_index": row,
                "source_tag": "",
                "source_hash": source_hash(source),
                "target_language": code,
                "translation": translated,
            }),
        );
    }
    data["version"] = json!(1);
    data["sidecar"] = json!(output_name);
    data["entries"] = Value::Object(entries);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string_pretty(&data) {
        let _ = std::fs::write(path, text);
    }
}

fn state_path(st: &AppState, book_id: &str, chapter_key: &str) -> PathBuf {
    st.paths
        .data_dir
        .join("review_originals")
        .join(sanitize_id(book_id))
        .join(format!("{}.json", sanitize_id(chapter_key)))
}

fn load_state(path: &Path) -> Value {
    let mut v = std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .unwrap_or_else(|| json!({}));
    if !v.is_object() {
        v = json!({});
    }
    for k in ["rows", "flags"] {
        if !v.get(k).map(|x| x.is_object()).unwrap_or(false) {
            v[k] = json!({});
        }
    }
    v
}

fn save_state(path: &Path, state: &Value) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string_pretty(state) {
        let _ = std::fs::write(path, text);
    }
}

/// Put the saved previews, the pre-edit texts and the Flag Inaccurate marks onto the rows of a
/// piece (called by the piece builder). `rows` are the JSON rows the review modal draws.
pub(crate) fn overlay_rows(
    st: &AppState,
    book_id: &str,
    output_folder: &str,
    chapter_key: &str,
    output_name: &str,
    rows: &mut [Value],
) {
    let code = target_code(&st.config);
    let entries = read_mt_entries(&mt_file_path(Path::new(output_folder), output_name));
    let state = load_state(&state_path(st, book_id, chapter_key));
    for row in rows.iter_mut() {
        let idx = row.get("row_index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let source = row
            .get("source")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let hash = source_hash(&source);
        let idx_key = idx.to_string();
        if let Some(e) = entries.get(&row_key(&code, idx, &source)) {
            let same = e.get("source_hash").and_then(|v| v.as_str()) == Some(hash.as_str())
                && e.get("target_language").and_then(|v| v.as_str()) == Some(code.as_str());
            let text = e
                .get("translation")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if same && !text.is_empty() {
                row["mt_preview"] = json!(text);
            }
        }
        if let Some(o) = state["rows"].get(idx_key.as_str()) {
            if o.get("source_hash").and_then(|v| v.as_str()) == Some(hash.as_str()) {
                if let Some(orig) = o.get("original").and_then(|v| v.as_str()) {
                    row["target_original"] = json!(orig);
                }
            }
        }
        if let Some(f) = state["flags"].get(idx_key.as_str()) {
            let status = row.get("status").and_then(|v| v.as_str()).unwrap_or("");
            if f.get("source_hash").and_then(|v| v.as_str()) == Some(hash.as_str())
                && (status == "green" || status == "yellow")
            {
                let reason = f
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("machine translation inaccurate")
                    .to_string();
                row["status"] = json!("purple");
                row["reason"] = json!(reason);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Row context
// ---------------------------------------------------------------------------------------------

struct RowCtx {
    book_id: String,
    output_folder: PathBuf,
    chapter_key: String,
    output_name: String,
    path: PathBuf,
    diff: glossarion_qa::QaDiffData,
}

/// "Manual editing (Chapters ⋯)" (`retranslation_manual_editing`, off by default): Not Translated
/// chapters can be translated by hand in the review; their HTML output is created when a target row is
/// first edited (PySide6's source-only manual sidecars).
const MANUAL_EDITING_KEY: &str = "retranslation_manual_editing";

fn manual_editing_enabled(cfg: &ConfigStore) -> bool {
    cfg.get_bool_any(&[MANUAL_EDITING_KEY], false)
}

/// The output file a manually edited chapter gets: its progress entry's output file, else
/// `chapter_NNNN.html`.
fn manual_output_path(output_folder: &str, output_file: &str, spine_index: i64) -> PathBuf {
    let name = output_file.trim();
    if name.is_empty() {
        return Path::new(output_folder).join(format!("chapter_{:04}.html", spine_index + 1));
    }
    let p = Path::new(name);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        Path::new(output_folder).join(p)
    }
}

/// The source chapter's HTML (the progress entry's source file, or its document in the source EPUB).
fn source_chapter_html(source_path: &str, source_href: &str) -> Option<String> {
    let direct = Path::new(source_href);
    if !source_href.is_empty() && direct.is_file() {
        return std::fs::read_to_string(direct).ok();
    }
    let epub = Path::new(source_path);
    if epub.is_file() {
        return glossarion_core::epub::read_epub_chapter_html(epub, source_href).ok();
    }
    None
}

/// Create the HTML output of a manually edited chapter from the source chapter's markup, so the
/// edited row can be written into it (the rows not edited yet keep the source text).
fn create_manual_output(path: &Path, source_html: &str) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(path, source_html).map_err(|e| e.to_string())
}

fn row_ctx(st: &AppState, folder: &str, piece_index: usize) -> Result<RowCtx, String> {
    row_ctx_for(st, folder, piece_index, false)
}

/// `create`: the request writes a target row, so a manually edited chapter's output is created now.
fn row_ctx_for(st: &AppState, folder: &str, piece_index: usize, create: bool) -> Result<RowCtx, String> {
    let book = st
        .db
        .get_book(folder)
        .ok()
        .flatten()
        .ok_or_else(|| "Book not found".to_string())?;
    let (_, chapters) = st
        .progress
        .list_chapters(&book.id)
        .map_err(|e| e.to_string())?;
    let ch = chapters
        .get(piece_index)
        .ok_or_else(|| "Piece not found".to_string())?;
    let path = match resolve_chapter_file(st, folder, &ch.key) {
        Some(p) => p,
        None if manual_editing_enabled(&st.config) => {
            let p = manual_output_path(&book.output_folder, &ch.output_file, ch.spine_index);
            if create && !p.is_file() {
                let src = source_chapter_html(&book.source_path, &ch.source_href)
                    .ok_or_else(|| "Source chapter not found".to_string())?;
                create_manual_output(&p, &src)?;
            }
            p
        }
        None => {
            return Err(
                "Chapter translation file not found (turn on Manual editing to translate it by hand)"
                    .to_string(),
            )
        }
    };
    let diff = build_qa_diff(st, folder, &ch.key);
    let output_name = Path::new(&ch.output_file)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| format!("chapter_{:04}.html", piece_index + 1));
    Ok(RowCtx {
        book_id: book.id.clone(),
        output_folder: PathBuf::from(&book.output_folder),
        chapter_key: ch.key.clone(),
        output_name,
        path,
        diff,
    })
}

/// Replace one review row's translated paragraph(s) in the chapter file.
fn apply_text(ctx: &RowCtx, row_index: usize, text: &str) -> Result<(), String> {
    let (start, end) = match ctx.diff.paragraphs.get(row_index) {
        Some(p) if p.tr_index > 0 => (p.tr_index, p.tr_end.max(p.tr_index)),
        _ => (row_index + 1, row_index + 1),
    };
    glossarion_qa::apply_paragraph_fix_range(&ctx.path, start, end, text)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Remember the text a row had before its first edit; drop its Flag Inaccurate mark.
fn record_original(st: &AppState, ctx: &RowCtx, row_index: usize) {
    let Some(p) = ctx.diff.paragraphs.get(row_index) else {
        return;
    };
    let path = state_path(st, &ctx.book_id, &ctx.chapter_key);
    let mut state = load_state(&path);
    let hash = source_hash(&p.source);
    let key = row_index.to_string();
    let have = state["rows"]
        .get(key.as_str())
        .and_then(|o| o.get("source_hash"))
        .and_then(|v| v.as_str())
        == Some(hash.as_str());
    if !have {
        state["rows"][key.as_str()] = json!({ "source_hash": hash, "original": p.translation });
    }
    if let Some(flags) = state["flags"].as_object_mut() {
        flags.remove(&key);
    }
    save_state(&path, &state);
}

fn stored_original(st: &AppState, ctx: &RowCtx, row_index: usize) -> Option<String> {
    let p = ctx.diff.paragraphs.get(row_index)?;
    let state = load_state(&state_path(st, &ctx.book_id, &ctx.chapter_key));
    let o = state["rows"].get(row_index.to_string().as_str())?;
    if o.get("source_hash").and_then(|v| v.as_str()) != Some(source_hash(&p.source).as_str()) {
        return None;
    }
    o.get("original")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

fn forget_original(st: &AppState, ctx: &RowCtx, row_index: usize) {
    let path = state_path(st, &ctx.book_id, &ctx.chapter_key);
    let mut state = load_state(&path);
    if let Some(rows) = state["rows"].as_object_mut() {
        rows.remove(&row_index.to_string());
    }
    if let Some(flags) = state["flags"].as_object_mut() {
        flags.remove(&row_index.to_string());
    }
    save_state(&path, &state);
}

fn lookup_preview(st: &AppState, ctx: &RowCtx, row_index: usize) -> Option<String> {
    let p = ctx.diff.paragraphs.get(row_index)?;
    let code = target_code(&st.config);
    let entries = read_mt_entries(&mt_file_path(&ctx.output_folder, &ctx.output_name));
    let e = entries.get(&row_key(&code, row_index, &p.source))?;
    if e.get("source_hash")?.as_str()? != source_hash(&p.source).as_str() {
        return None;
    }
    let t = e.get("translation")?.as_str()?.trim().to_string();
    if t.is_empty() {
        None
    } else {
        Some(t)
    }
}

// ---------------------------------------------------------------------------------------------
// Responses
// ---------------------------------------------------------------------------------------------

fn piece_response(
    st: &AppState,
    folder: &str,
    piece_index: usize,
    message: &str,
    result: Option<Value>,
) -> Response {
    match build_sdlxliff_piece(st, folder, piece_index) {
        Some((pieces, piece)) => {
            let summary = pieces.get(piece_index).cloned().unwrap_or(Value::Null);
            let mut v = json!({
                "status": "ok",
                "message": message,
                "summary": summary,
                "piece": piece,
            });
            if let Some(r) = result {
                v["result"] = r;
            }
            Json(v).into_response()
        }
        None => err_resp(StatusCode::NOT_FOUND, "Piece not found"),
    }
}

fn body_str(body: &Value, key: &str) -> String {
    body.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

fn body_usize(body: &Value, key: &str) -> usize {
    body.get(key).and_then(|v| v.as_u64()).unwrap_or(0) as usize
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    tokio::task::spawn_blocking(f).await.ok()
}

// ---------------------------------------------------------------------------------------------
// Save row, Undo All Edits, Inject
// ---------------------------------------------------------------------------------------------

async fn save_row(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !authorized(&st, &headers) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body_str(&body, "folder");
    let piece_index = body_usize(&body, "piece_index");
    let row_index = body_usize(&body, "row_index");
    let text = body_str(&body, "text");
    let st2 = st.clone();
    let res = blocking(move || -> Result<String, String> {
        let ctx = row_ctx_for(&st2, &folder, piece_index, true)?;
        record_original(&st2, &ctx, row_index);
        apply_text(&ctx, row_index, &text)?;
        Ok(folder)
    })
    .await;
    match res {
        Some(Ok(folder)) => piece_response(&st, &folder, piece_index, "Saved row", None),
        Some(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        None => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Save failed"),
    }
}

async fn undo_row(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !authorized(&st, &headers) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body_str(&body, "folder");
    let piece_index = body_usize(&body, "piece_index");
    let row_index = body_usize(&body, "row_index");
    let st2 = st.clone();
    let res = blocking(move || -> Result<(String, String), String> {
        let ctx = row_ctx(&st2, &folder, piece_index)?;
        let message = match stored_original(&st2, &ctx, row_index) {
            Some(original) => {
                apply_text(&ctx, row_index, &original)?;
                forget_original(&st2, &ctx, row_index);
                "Reverted row to its original text"
            }
            None => "Nothing to undo: this row was not edited",
        };
        Ok((folder, message.to_string()))
    })
    .await;
    match res {
        Some(Ok((folder, message))) => piece_response(&st, &folder, piece_index, &message, None),
        Some(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        None => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Undo failed"),
    }
}

async fn mt_inject(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !authorized(&st, &headers) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body_str(&body, "folder");
    let piece_index = body_usize(&body, "piece_index");
    let row_index = body_usize(&body, "row_index");
    let st2 = st.clone();
    let res = blocking(move || -> Result<(String, String), String> {
        let has_preview = row_ctx(&st2, &folder, piece_index)
            .map(|c| lookup_preview(&st2, &c, row_index).is_some())
            .unwrap_or(false);
        let ctx = row_ctx_for(&st2, &folder, piece_index, has_preview)?;
        let message = match lookup_preview(&st2, &ctx, row_index) {
            Some(preview) => {
                record_original(&st2, &ctx, row_index);
                apply_text(&ctx, row_index, &preview)?;
                "Injected machine translation"
            }
            None => "No machine translation preview",
        };
        Ok((folder, message.to_string()))
    })
    .await;
    match res {
        Some(Ok((folder, message))) => piece_response(&st, &folder, piece_index, &message, None),
        Some(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, format!("Inject failed: {e}")),
        None => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Inject failed"),
    }
}

// ---------------------------------------------------------------------------------------------
// Flag Inaccurate
// ---------------------------------------------------------------------------------------------

async fn flag_inaccurate(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&st, &headers) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body_str(&body, "folder");
    let piece_index = body_usize(&body, "piece_index");
    let st2 = st.clone();
    let res = blocking(move || -> Result<(String, String), String> {
        let ctx = row_ctx(&st2, &folder, piece_index)?;
        let threshold = MtSettings::load(&st2.config).threshold;
        let path = state_path(&st2, &ctx.book_id, &ctx.chapter_key);
        let mut state = load_state(&path);
        state["flags"] = json!({});
        save_state(&path, &state);
        // the rows as the modal shows them without any mark (status red rows are not scored)
        let (_, piece) = build_sdlxliff_piece(&st2, &folder, piece_index)
            .ok_or_else(|| "Piece not found".to_string())?;
        let rows = piece
            .get("rows")
            .and_then(|r| r.as_array())
            .cloned()
            .unwrap_or_default();
        let mut scored = 0usize;
        let mut flagged = 0usize;
        for row in &rows {
            if row.get("status").and_then(|v| v.as_str()) == Some("red") {
                continue;
            }
            let preview = row.get("mt_preview").and_then(|v| v.as_str()).unwrap_or("");
            let target = row.get("target").and_then(|v| v.as_str()).unwrap_or("");
            let Some(score) = accuracy_score(preview, target) else {
                continue;
            };
            scored += 1;
            if score >= threshold {
                flagged += 1;
                let idx = row.get("row_index").and_then(|v| v.as_u64()).unwrap_or(0);
                let source = row.get("source").and_then(|v| v.as_str()).unwrap_or("");
                state["flags"][idx.to_string().as_str()] = json!({
                    "source_hash": source_hash(source),
                    "reason": inaccurate_reason(score, threshold),
                });
            }
        }
        let message = if scored == 0 {
            "Generate Machine Translation Preview first".to_string()
        } else if flagged > 0 {
            save_state(&path, &state);
            format!("Flagged {flagged} inaccurate machine translation row(s)")
        } else {
            "No inaccurate machine translation rows found".to_string()
        };
        Ok((folder, message))
    })
    .await;
    match res {
        Some(Ok((folder, message))) => piece_response(&st, &folder, piece_index, &message, None),
        Some(Err(e)) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e),
        None => err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Flag Inaccurate failed"),
    }
}

// ---------------------------------------------------------------------------------------------
// Machine Translation preview
// ---------------------------------------------------------------------------------------------

async fn mt_preview(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    if !authorized(&st, &headers) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let folder = body_str(&body, "folder");
    let piece_index = body_usize(&body, "piece_index");
    let only_row = body.get("row_index").and_then(|v| v.as_u64()).map(|v| v as usize);

    let st2 = st.clone();
    let folder2 = folder.clone();
    let prep = blocking(move || row_ctx(&st2, &folder2, piece_index)).await;
    let ctx = match prep {
        Some(Ok(ctx)) => ctx,
        Some(Err(e)) => return err_resp(StatusCode::NOT_FOUND, e),
        None => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Preview failed"),
    };
    let work: Vec<(usize, String)> = ctx
        .diff
        .paragraphs
        .iter()
        .enumerate()
        .filter(|(i, p)| only_row.map(|r| r == *i).unwrap_or(true) && !p.source.trim().is_empty())
        .map(|(i, p)| (i, p.source.trim().to_string()))
        .collect();
    if work.is_empty() {
        return piece_response(
            &st,
            &folder,
            piece_index,
            "Preview Ready",
            Some(json!({"translated": 0, "error": "", "message": "Preview Ready"})),
        );
    }

    let settings = MtSettings::load(&st.config);
    let code = target_code(&st.config);
    let (translations, error) = translate_work(&settings, &code, &work).await;

    let mut stored = 0usize;
    let mut unchanged = 0usize;
    let mut items: Vec<(usize, String, String)> = Vec::new();
    for (row, source) in &work {
        if let Some(t) = translations.get(row) {
            if is_unchanged(source, t) {
                unchanged += 1;
            } else {
                items.push((*row, source.clone(), t.clone()));
                stored += 1;
            }
        }
    }
    let mut error = error;
    if stored == 0 && unchanged > 0 && error.is_empty() {
        error = format!(
            "Machine translation returned source text unchanged for {unchanged}/{} row(s); refusing to save raw source as preview.",
            work.len()
        );
    } else if unchanged > 0 && error.is_empty() {
        error = format!(
            "Machine translation returned source text unchanged for {unchanged}/{} row(s); skipped those rows.",
            work.len()
        );
    }
    let path = mt_file_path(&ctx.output_folder, &ctx.output_name);
    let out_name = ctx.output_name.clone();
    let code2 = code.clone();
    let _ = blocking(move || write_mt_entries(&path, &out_name, &code2, &items)).await;

    let message = if stored == 0 {
        if error.is_empty() {
            "Machine translation preview failed: no usable preview translations".to_string()
        } else {
            format!("Machine translation preview failed: {}", compact_error(&error))
        }
    } else {
        let mut m = format!("Generated {stored} {} machine translation preview(s)", settings.label());
        if !error.is_empty() {
            m = format!("{m}. {}", compact_error(&error));
        }
        m
    };
    piece_response(
        &st,
        &folder,
        piece_index,
        &message,
        Some(json!({ "translated": stored, "error": if stored == 0 { error } else { String::new() }, "message": message })),
    )
}

/// `_compact_machine_translation_error`.
fn compact_error(error: &str) -> String {
    let first = error.lines().next().unwrap_or("").trim();
    if first.is_empty() {
        return "Machine translation preview failed".to_string();
    }
    if first.chars().count() > 180 {
        let cut: String = first.chars().take(177).collect();
        return format!("{}...", cut.trim_end());
    }
    first.to_string()
}

/// Translate the rows in batches. Returns `(row index -> translation, first error)`.
async fn translate_work(
    settings: &MtSettings,
    code: &str,
    work: &[(usize, String)],
) -> (HashMap<usize, String>, String) {
    let mut out: HashMap<usize, String> = HashMap::new();
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(25))
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        .build()
    {
        Ok(c) => c,
        Err(e) => return (out, e.to_string()),
    };
    let mut note = String::new();
    for batch in split_batches(work, 3500) {
        let html = batch_html(&batch);
        match translate_html(&client, settings, code, &html).await {
            Ok((translated, batch_note)) => {
                if note.is_empty() {
                    note = batch_note;
                }
                for (pos, text) in extract_batch(&translated) {
                    out.insert(pos, text);
                }
            }
            Err(e) => return (out, e),
        }
    }
    (out, note)
}

async fn translate_html(
    client: &reqwest::Client,
    s: &MtSettings,
    code: &str,
    html: &str,
) -> Result<(String, String), String> {
    match s.provider.as_str() {
        "google" => google(client, code, html).await.map(|t| (t, String::new())),
        "deepl" => deepl(client, s, code, html).await.map(|t| (t, String::new())),
        "bing" => bing(client, s, code, html).await.map(|t| (t, String::new())),
        "yandex" => yandex(client, s, code, html).await.map(|t| (t, String::new())),
        "argos" => Err(
            "Argos Translate is a local Python model and is not part of Glossarion Rust; choose Google, DeepL, Bing or Yandex"
                .to_string(),
        ),
        _ => match google(client, code, html).await {
            Ok(t) => Ok((t, String::new())),
            Err(google_error) => {
                if s.deepl_ready() {
                    if let Ok(t) = deepl(client, s, code, html).await {
                        return Ok((t, "Auto fell back to DeepL after Google failed".to_string()));
                    }
                }
                if s.bing_ready() {
                    if let Ok(t) = bing(client, s, code, html).await {
                        return Ok((t, "Auto fell back to Bing after Google failed".to_string()));
                    }
                }
                if s.yandex_ready() {
                    if let Ok(t) = yandex(client, s, code, html).await {
                        return Ok((t, "Auto fell back to Yandex after Google failed".to_string()));
                    }
                }
                Err(google_error)
            }
        },
    }
}

async fn http_error(provider: &str, resp: reqwest::Response) -> String {
    let status = resp.status().as_u16();
    let body = resp.text().await.unwrap_or_default();
    let body = body.split_whitespace().collect::<Vec<_>>().join(" ");
    let body: String = body.chars().take(240).collect();
    if body.is_empty() {
        format!("{provider} HTTP {status}")
    } else {
        format!("{provider} HTTP {status}: {body}")
    }
}

fn parse_google(body: &str) -> Result<String, String> {
    let v: Value = serde_json::from_str(body).map_err(|_| "Parse Error".to_string())?;
    let text: String = v
        .get(0)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|part| part.get(0).and_then(Value::as_str))
        .collect();
    if text.is_empty() {
        Err("no translated text".to_string())
    } else {
        Ok(text)
    }
}

/// The free Google endpoints in Python's order (co.in first: it takes the longest bodies).
async fn google(client: &reqwest::Client, code: &str, text: &str) -> Result<String, String> {
    let endpoints: [(&str, bool); 5] = [
        ("https://translate.google.co.in/translate_a/single", true),
        ("https://translate.google.com/translate_a/single", true),
        ("https://clients5.google.com/translate_a/single", true),
        ("https://clients1.google.com/translate_a/single", true),
        ("https://translate.googleapis.com/translate_a/single", false),
    ];
    let params = [
        ("client", "gtx"),
        ("sl", "auto"),
        ("tl", code),
        ("dt", "t"),
        ("q", text),
    ];
    let mut errors: Vec<String> = Vec::new();
    for (endpoint, use_post) in endpoints {
        let req = if use_post {
            client.post(endpoint).form(&params)
        } else {
            client.get(endpoint).query(&params)
        };
        let req = req
            .header("Referer", "https://translate.google.com/")
            .header("Origin", "https://translate.google.com");
        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                if !status.is_success() {
                    errors.push(format!("{endpoint}: HTTP {}", status.as_u16()));
                    continue;
                }
                match resp.text().await {
                    Ok(body) => match parse_google(&body) {
                        Ok(t) => return Ok(t),
                        Err(e) => errors.push(format!("{endpoint}: {e}")),
                    },
                    Err(e) => errors.push(format!("{endpoint}: {e}")),
                }
            }
            Err(e) => errors.push(format!("{endpoint}: {e}")),
        }
    }
    let list = errors
        .iter()
        .map(|e| format!("  - {e}"))
        .collect::<Vec<_>>()
        .join("\n");
    Err(format!("All Google Translate endpoints failed:\n{list}"))
}

fn deepl_code(code: &str) -> String {
    match code.to_uppercase().as_str() {
        "ZH-CN" => "ZH-HANS".to_string(),
        "ZH-TW" => "ZH-HANT".to_string(),
        "EN" => "EN-US".to_string(),
        other => other.to_string(),
    }
}

fn yandex_code(code: &str) -> String {
    match code {
        "zh-CN" | "zh-TW" => "zh".to_string(),
        other => other.split('-').next().unwrap_or("").to_lowercase(),
    }
}

async fn deepl(client: &reqwest::Client, s: &MtSettings, code: &str, text: &str) -> Result<String, String> {
    if s.deepl_key.is_empty() {
        return Err("DeepL requires an API key".to_string());
    }
    let endpoint = if s.deepl_key.ends_with(":fx") {
        "https://api-free.deepl.com/v2/translate"
    } else {
        "https://api.deepl.com/v2/translate"
    };
    let target = deepl_code(code);
    let params = [
        ("text", text),
        ("target_lang", target.as_str()),
        ("tag_handling", "html"),
    ];
    let resp = client
        .post(endpoint)
        .header("Authorization", format!("DeepL-Auth-Key {}", s.deepl_key))
        .form(&params)
        .send()
        .await
        .map_err(|e| format!("DeepL request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(http_error("DeepL", resp).await);
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    let t = v
        .pointer("/translations/0/text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if t.is_empty() {
        Err("DeepL returned an empty translation".to_string())
    } else {
        Ok(t)
    }
}

async fn bing(client: &reqwest::Client, s: &MtSettings, code: &str, text: &str) -> Result<String, String> {
    if s.bing_key.is_empty() {
        return Err("Bing requires a Microsoft Translator API key".to_string());
    }
    let mut req = client
        .post("https://api.cognitive.microsofttranslator.com/translate")
        .query(&[("api-version", "3.0"), ("to", code), ("textType", "html")])
        .header("Ocp-Apim-Subscription-Key", s.bing_key.as_str())
        .json(&json!([{ "Text": text }]));
    if !s.bing_region.is_empty() {
        req = req.header("Ocp-Apim-Subscription-Region", s.bing_region.as_str());
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Microsoft Translator request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(http_error("Microsoft Translator", resp).await);
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    let t = v
        .pointer("/0/translations/0/text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if t.is_empty() {
        Err("Microsoft Translator returned an empty translation".to_string())
    } else {
        Ok(t)
    }
}

async fn yandex(client: &reqwest::Client, s: &MtSettings, code: &str, text: &str) -> Result<String, String> {
    if s.yandex_key.is_empty() {
        return Err("Yandex requires an API key".to_string());
    }
    if s.yandex_folder.is_empty() {
        return Err("Yandex requires a folder id".to_string());
    }
    let body = json!({
        "targetLanguageCode": yandex_code(code),
        "texts": [text],
        "folderId": s.yandex_folder,
        "format": "HTML",
    });
    let resp = client
        .post("https://translate.api.cloud.yandex.net/translate/v2/translate")
        .header("Authorization", format!("Api-Key {}", s.yandex_key))
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("Yandex request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(http_error("Yandex Translate", resp).await);
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    let t = v
        .pointer("/translations/0/text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if t.is_empty() {
        Err("Yandex Translate returned an empty translation".to_string())
    } else {
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn google_response_parts_are_joined() {
        let body = r#"[[["Hello ","Hola",null,null],["world","mundo"]],null,"es"]"#;
        assert_eq!(parse_google(body).unwrap(), "Hello world");
        assert!(parse_google("[]").is_err());
        assert!(parse_google("not json").is_err());
    }

    #[test]
    fn manual_editing_output_is_created_from_the_source_and_takes_the_edit() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().to_string_lossy().into_owned();
        assert_eq!(
            manual_output_path(&out, "", 4),
            tmp.path().join("chapter_0005.html")
        );
        let path = manual_output_path(&out, "response_005_ch5.html", 4);
        assert_eq!(path, tmp.path().join("response_005_ch5.html"));

        let src_file = tmp.path().join("src.xhtml");
        let source = "<html><body><h1>第一章</h1><p>你好</p><p>世界</p></body></html>";
        std::fs::write(&src_file, source).unwrap();
        let src = source_chapter_html("", &src_file.to_string_lossy()).expect("source");
        create_manual_output(&path, &src).unwrap();
        glossarion_qa::apply_paragraph_fix_range(&path, 2, 2, "Hello").unwrap();
        let written = std::fs::read_to_string(&path).unwrap();
        assert!(written.contains("<p>Hello</p>"));
        assert!(written.contains("<h1>第一章</h1>"));
        assert!(written.contains("<p>世界</p>"));
    }

    #[test]
    fn provider_codes() {
        assert_eq!(deepl_code("en"), "EN-US");
        assert_eq!(deepl_code("zh-CN"), "ZH-HANS");
        assert_eq!(yandex_code("zh-TW"), "zh");
        assert_eq!(yandex_code("pt-BR"), "pt");
    }

    #[test]
    fn mt_entries_round_trip_and_overlay_keys_match() {
        let tmp = tempfile::tempdir().unwrap();
        let path = mt_file_path(tmp.path(), "response_001.html");
        assert!(path.ends_with("SDLXLIFF/Machine_Translation/response_001.html.json")
            || path.to_string_lossy().ends_with("response_001.html.json"));
        write_mt_entries(
            &path,
            "response_001.html",
            "en",
            &[(2usize, "原文".to_string(), "Original".to_string())],
        );
        let entries = read_mt_entries(&path);
        let e = entries.get(&row_key("en", 2, "原文")).expect("entry");
        assert_eq!(e["translation"], "Original");
        assert_eq!(e["source_hash"], source_hash("原文"));
    }

    #[test]
    fn state_file_round_trips() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("a").join("state.json");
        let mut st = load_state(&path);
        assert!(st["rows"].is_object() && st["flags"].is_object());
        st["rows"]["3"] = json!({"source_hash": "h", "original": "x"});
        save_state(&path, &st);
        let again = load_state(&path);
        assert_eq!(again["rows"]["3"]["original"], "x");
    }

    #[test]
    fn compact_error_keeps_the_first_line() {
        assert_eq!(compact_error("a\nb"), "a");
        assert_eq!(compact_error(""), "Machine translation preview failed");
        assert!(compact_error(&"x".repeat(400)).ends_with("..."));
    }
}
