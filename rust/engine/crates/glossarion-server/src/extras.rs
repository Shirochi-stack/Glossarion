//! Routes and background work for the features in `glossarion-extras`: share hosting, Google Drive
//! sync, text-to-speech, plus the small general settings that have no other home
//! (`output_directory`, `payload_cleanup_limit_mb`, `payload_summary_auto_update`).
//!
//! Secrets (the Google refresh token, the Gofile guest token, the pixeldrain key)
//! are stored in the settings database under keys that end in `_token` / `_api_key` / `_secret`, so
//! `GET /api/config` masks them like every other key. Share links (with their delete handles) and the
//! Drive sync state live in `library_cloud.json` beside the database and are never sent to the UI whole.

use super::{err_resp, AppState};
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use glossarion_extras::{drive, http_client, send, share, tts};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use uuid::Uuid;

const STORE_FILE: &str = "library_cloud.json";
const DEFAULT_PAYLOAD_LIMIT_MB: u64 = 400;

pub fn attach_extras_routes(router: Router<AppState>) -> Router<AppState> {
    router
        .route("/api/extras/share", get(share_get))
        .route("/api/extras/share/settings", post(share_settings))
        .route("/api/extras/share/consent", get(share_consent))
        .route("/api/extras/share/upload", post(share_upload))
        .route("/api/extras/share/delete", post(share_delete))
        .route("/api/extras/share/transferit", post(share_transferit))
        .route("/api/extras/share/pixeldrain-check", post(share_pixeldrain_check))
        .route("/api/extras/open", post(open_link))
        .route("/api/extras/drive", get(drive_get))
        .route("/api/extras/drive/settings", post(drive_settings))
        .route("/api/extras/drive/signin", post(drive_signin))
        .route("/api/extras/drive/signout", post(drive_signout))
        .route("/api/extras/drive/sync", post(drive_sync))
        .route("/api/extras/tts", get(tts_get))
        .route("/api/extras/tts/synthesize", post(tts_synthesize))
        .route("/api/extras/tts/local-voice", post(tts_local_voice))
}

// ---------------------------------------------------------------------------
// Runtime state (one per data folder)
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
struct SignIn {
    generation: u64,
    phase: String,
    message: String,
    auth_url: String,
}

struct Runtime {
    signin: Mutex<SignIn>,
    tts_next: AtomicUsize,
    store_lock: Mutex<()>,
    sync_lock: tokio::sync::Mutex<()>,
    background: AtomicBool,
}

fn runtime(st: &AppState) -> Arc<Runtime> {
    static REGISTRY: OnceLock<Mutex<HashMap<PathBuf, Arc<Runtime>>>> = OnceLock::new();
    let reg = REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = reg.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .entry(st.paths.data_dir.clone())
        .or_insert_with(|| {
            Arc::new(Runtime {
                signin: Mutex::new(SignIn { phase: "idle".into(), ..Default::default() }),
                tts_next: AtomicUsize::new(0),
                store_lock: Mutex::new(()),
                sync_lock: tokio::sync::Mutex::new(()),
                background: AtomicBool::new(false),
            })
        })
        .clone()
}

// ---------------------------------------------------------------------------
// Settings and store helpers
// ---------------------------------------------------------------------------

fn deny(st: &AppState, headers: &HeaderMap) -> Option<Response> {
    if st.authorized(headers, None) {
        None
    } else {
        Some(err_resp(StatusCode::UNAUTHORIZED, "Unauthorized"))
    }
}

fn cfg_s(st: &AppState, key: &str) -> String {
    st.config.get_str(key).unwrap_or_default().trim().to_string()
}

fn cfg_b(st: &AppState, key: &str, default: bool) -> bool {
    st.config.get_bool_any(&[key], default)
}

fn cfg_set(st: &AppState, pairs: Vec<(&str, Value)>) {
    let mut m = Map::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    let _ = st.config.patch(&m);
}

fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn store_path(st: &AppState) -> PathBuf {
    st.paths.data_dir.join(STORE_FILE)
}

fn store_read(st: &AppState) -> Map<String, Value> {
    let raw = std::fs::read_to_string(store_path(st)).unwrap_or_default();
    match serde_json::from_str::<Value>(&raw) {
        Ok(Value::Object(m)) => m,
        _ => Map::new(),
    }
}

fn store_update<R>(st: &AppState, f: impl FnOnce(&mut Map<String, Value>) -> R) -> R {
    let rt = runtime(st);
    let _guard = rt.store_lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut m = store_read(st);
    let out = f(&mut m);
    m.insert("version".into(), json!(1));
    let path = store_path(st);
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    if let Ok(bytes) = serde_json::to_vec_pretty(&Value::Object(m)) {
        if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::write(&path, &bytes);
            let _ = std::fs::remove_file(&tmp);
        }
    }
    out
}

fn log_line(st: &AppState, stage: &str, level: &str, text: String) {
    st.bus.log_stage("system", "", stage, level, stage, text, None);
}

fn bad(msg: impl Into<String>) -> Response {
    err_resp(StatusCode::UNPROCESSABLE_ENTITY, msg)
}

// ---------------------------------------------------------------------------
// General settings: output_directory, payload cleanup, payload summary
// ---------------------------------------------------------------------------

/// `output_directory` ("Default Output Folder Override"): when set, a book's translation workspace is
/// `<output_directory>/<book name>` instead of a folder next to the source file.
pub(crate) fn output_folder_for(st: &AppState, source: &Path) -> PathBuf {
    let base = cfg_s(st, "output_directory");
    if base.is_empty() {
        return glossarion_core::epub::default_output_folder_for(source);
    }
    let stem = source
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "book".to_string());
    PathBuf::from(base).join(stem)
}

/// Delete the oldest files under `dir` until the folder holds at most `limit_bytes`. Returns the number
/// of files removed. `limit_bytes == 0` means unlimited.
pub(crate) fn trim_dir_to_limit(dir: &Path, limit_bytes: u64) -> usize {
    if limit_bytes == 0 {
        return 0;
    }
    fn collect(dir: &Path, out: &mut Vec<(std::time::SystemTime, u64, PathBuf)>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(meta) = e.metadata() else { continue };
            if meta.is_dir() {
                collect(&p, out);
            } else if meta.is_file() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name == "summary.html" {
                    continue;
                }
                out.push((meta.modified().unwrap_or(std::time::UNIX_EPOCH), meta.len(), p));
            }
        }
    }
    let mut files = Vec::new();
    collect(dir, &mut files);
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    if total <= limit_bytes {
        return 0;
    }
    files.sort_by_key(|f| f.0);
    let mut removed = 0;
    for (_, size, path) in files {
        if total <= limit_bytes {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(size);
            removed += 1;
        }
    }
    removed
}

fn trim_payloads(st: &AppState) {
    let mb = st.config.get_u64_any(&["payload_cleanup_limit_mb"], DEFAULT_PAYLOAD_LIMIT_MB);
    let n = trim_dir_to_limit(&st.paths.payloads_dir, mb.saturating_mul(1024 * 1024));
    if n > 0 {
        log_line(st, "debug", "info", format!("Payload cleanup: removed {n} oldest file(s) to stay under {mb} MB."));
    }
}

/// Start the work that runs for the life of the server: payload trimming, Drive sync after a job,
/// and the payload summary rebuild.
pub fn start_background(st: AppState) {
    let rt = runtime(&st);
    if rt.background.swap(true, Ordering::SeqCst) {
        return;
    }
    let st_trim = st.clone();
    tokio::task::spawn_blocking(move || trim_payloads(&st_trim));
    let st_listen = st.clone();
    tokio::spawn(async move {
        let mut rx = st_listen.bus.subscribe();
        loop {
            match rx.recv().await {
                Ok(frame) => {
                    if frame.kind != "state" {
                        continue;
                    }
                    let state = frame.data.get("state").and_then(|v| v.as_str()).unwrap_or("");
                    if !matches!(state, "done" | "failed" | "stopped") {
                        continue;
                    }
                    let job = frame.data.get("job").cloned().unwrap_or(Value::Null);
                    let st2 = st_listen.clone();
                    let state = state.to_string();
                    tokio::spawn(async move { after_job(st2, state, job).await });
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => break,
            }
        }
    });
}

async fn after_job(st: AppState, state: String, job: Value) {
    let st_trim = st.clone();
    let _ = tokio::task::spawn_blocking(move || trim_payloads(&st_trim)).await;
    if cfg_b(&st, "payload_summary_auto_update", false) {
        let mut h = HeaderMap::new();
        if !st.token.is_empty() {
            if let Ok(v) = HeaderValue::from_str(&format!("Bearer {}", st.token)) {
                h.insert(header::AUTHORIZATION, v);
            }
        }
        let _ = super::parity::payloads_summary(State(st.clone()), h).await;
    }
    let kind = job.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    if state == "done"
        && matches!(kind, "compile" | "translate" | "async_batch")
        && cfg_b(&st, "drive_sync_enabled", false)
        && !cfg_s(&st, "gdrive_refresh_token").is_empty()
    {
        let inputs: Vec<String> = job
            .get("inputs")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
        for input in inputs {
            if let Ok(Some(book)) = st.db.get_book(&input) {
                let res = do_drive_sync(&st, &book.id, None).await;
                if let Err(e) = res {
                    log_line(&st, "drive", "warn", format!("Drive sync after the job failed: {e}"));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Share hosting
// ---------------------------------------------------------------------------

fn provider_flags(st: &AppState, id: &str) -> (bool, bool) {
    let info = match share::provider_info(id) {
        Some(i) => i,
        None => return (false, false),
    };
    let enabled = cfg_b(st, &format!("share_{id}_enabled"), false);
    let key = format!("share_{id}_consent_version");
    let consented = st.config.get_u64_any(&[key.as_str()], 0) >= info.consent_version as u64;
    (enabled, consented)
}

fn public_link(rec: &Value) -> Value {
    let mut m = rec.as_object().cloned().unwrap_or_default();
    let can_delete = m.get("delete_handle").map(|v| !v.is_null()).unwrap_or(false);
    m.remove("delete_handle");
    m.insert("can_delete".into(), json!(can_delete));
    Value::Object(m)
}

fn share_payload(st: &AppState) -> Value {
    let drive_signed_in = !cfg_s(st, "gdrive_refresh_token").is_empty();
    let pixel_key = !cfg_s(st, "pixeldrain_api_key").is_empty();
    let providers: Vec<Value> = share::all_provider_infos()
        .into_iter()
        .map(|info| {
            let (enabled, consented) = provider_flags(st, info.id);
            let configured = match info.id {
                "pixeldrain" => pixel_key,
                "gdrive" => drive_signed_in,
                _ => true,
            };
            let mut v = serde_json::to_value(&info).unwrap_or(Value::Null);
            if let Some(m) = v.as_object_mut() {
                m.insert("enabled".into(), json!(enabled));
                m.insert("consented".into(), json!(consented));
                m.insert("configured".into(), json!(configured));
                m.insert("ready".into(), json!(enabled && consented && configured));
            }
            v
        })
        .collect();
    let links: Vec<Value> = store_read(st)
        .get("links")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().map(public_link).collect())
        .unwrap_or_default();
    let send_expire = st.config.get_u64_any(&["send_expire"], send::DEFAULT_EXPIRE);
    let send_downloads = st.config.get_u64_any(&["send_downloads"], send::DEFAULT_DOWNLOADS as u64);
    json!({
        "providers": providers,
        "links": links,
        "settings": {
            "litterbox_time": share::litterbox_time(&cfg_s(st, "litterbox_time")),
            "send_expire": send_expire,
            "send_downloads": send_downloads,
            "pixeldrain_key_set": pixel_key,
        },
        "litterbox_times": share::LITTERBOX_TIMES.iter().map(|(v, l, _)| json!([v, l])).collect::<Vec<_>>(),
        "send_expiry_choices": send::EXPIRY_CHOICES,
        "send_download_choices": send::DOWNLOAD_CHOICES,
        "transferit_start_url": share::TRANSFERIT_START,
    })
}

async fn share_get(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    Json(share_payload(&st)).into_response()
}

#[derive(Deserialize, Default)]
struct ShareSettingsBody {
    #[serde(default)]
    provider: String,
    #[serde(default)]
    enabled: Option<bool>,
    /// The user ticked the consent checkbox for this provider.
    #[serde(default)]
    consent: Option<bool>,
    #[serde(default)]
    pixeldrain_api_key: Option<String>,
    #[serde(default)]
    litterbox_time: Option<String>,
    #[serde(default)]
    send_expire: Option<u64>,
    #[serde(default)]
    send_downloads: Option<u32>,
}

async fn share_settings(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ShareSettingsBody>,
) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    if !body.provider.is_empty() {
        let Some(info) = share::provider_info(&body.provider) else {
            return bad("Unknown sharing service");
        };
        let id = info.id;
        if body.consent == Some(true) {
            cfg_set(&st, vec![(leak(format!("share_{id}_consent_version")), json!(info.consent_version))]);
        }
        if body.consent == Some(false) {
            cfg_set(
                &st,
                vec![
                    (leak(format!("share_{id}_consent_version")), json!(0)),
                    (leak(format!("share_{id}_enabled")), json!(false)),
                ],
            );
        }
        if let Some(en) = body.enabled {
            let (_, consented) = provider_flags(&st, id);
            if en && !consented {
                return bad("Read and accept the sharing notice for this service first.");
            }
            cfg_set(&st, vec![(leak(format!("share_{id}_enabled")), json!(en))]);
        }
    }
    if let Some(key) = body.pixeldrain_api_key {
        if key.trim().is_empty() {
            cfg_set(&st, vec![("pixeldrain_api_key", json!(""))]);
        } else if !key.starts_with(glossarion_core::config::SECRET_MASK) {
            match share::clean_pixeldrain_key(&key) {
                Ok(k) => cfg_set(&st, vec![("pixeldrain_api_key", json!(k))]),
                Err(e) => return bad(e.to_string()),
            }
        }
    }
    if let Some(t) = body.litterbox_time {
        cfg_set(&st, vec![("litterbox_time", json!(share::litterbox_time(&t)))]);
    }
    if body.send_expire.is_some() || body.send_downloads.is_some() {
        let (e, d) = send::clamp_options(body.send_expire, body.send_downloads);
        cfg_set(&st, vec![("send_expire", json!(e)), ("send_downloads", json!(d))]);
    }
    Json(share_payload(&st)).into_response()
}

/// Config keys are `&'static str` in `cfg_set`; per-provider keys are built at run time, so give them
/// a stable `'static` home. There are only a handful (providers x 2) so the leak is bounded.
fn leak(s: String) -> &'static str {
    static KEYS: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let map = KEYS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut g = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = g.get(&s) {
        return v;
    }
    let boxed: &'static str = Box::leak(s.clone().into_boxed_str());
    g.insert(s, boxed);
    boxed
}

async fn share_consent(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    let provider = q.get("provider").cloned().unwrap_or_default();
    let file = q.get("file").cloned().unwrap_or_default();
    let size = q.get("size").and_then(|s| s.parse::<u64>().ok());
    match share::consent_text(&provider, &file, size) {
        Ok(c) => Json(c).into_response(),
        Err(e) => bad(e.to_string()),
    }
}

/// A file may be shared when it is a book's source file, a file inside a book's output folder, or a
/// file inside the Library folder. Anything else (the rest of the disk) is refused.
fn allowed_share_path(st: &AppState, raw: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(raw.trim());
    let canon = std::fs::canonicalize(&p).map_err(|_| "That file does not exist.".to_string())?;
    if !canon.is_file() {
        return Err("That is not a file.".into());
    }
    let mut roots: Vec<PathBuf> = vec![st.paths.library_dir.clone()];
    if let Ok(books) = st.db.list_books() {
        for b in books {
            if !b.output_folder.is_empty() {
                roots.push(PathBuf::from(&b.output_folder));
            }
            if let Ok(src) = std::fs::canonicalize(&b.source_path) {
                if src == canon {
                    return Ok(canon);
                }
            }
        }
    }
    for root in roots {
        if let Ok(r) = std::fs::canonicalize(&root) {
            if canon.starts_with(&r) {
                return Ok(canon);
            }
        }
    }
    Err("Only a book's source file, its output folder or the Library folder can be shared.".into())
}

#[derive(Deserialize)]
struct UploadBody {
    provider: String,
    path: String,
    #[serde(default)]
    book: String,
}

fn add_link(st: &AppState, book: &str, path: &Path, provider: &str, r: &share::UploadResult) -> Value {
    let rec = json!({
        "id": Uuid::new_v4().to_string(),
        "book": book,
        "file_name": path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        "provider": provider,
        "url": r.url,
        "remote_id": r.remote_id,
        "delete_handle": r.delete_handle,
        "expires": r.expires,
        "downloads_limit": r.downloads_limit,
        "created": now_secs(),
    });
    store_update(st, |m| {
        let links = m.entry("links").or_insert_with(|| json!([]));
        if let Some(a) = links.as_array_mut() {
            a.insert(0, rec.clone());
        }
    });
    public_link(&rec)
}

async fn share_upload(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<UploadBody>) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    let Some(info) = share::provider_info(&body.provider) else {
        return bad("Unknown sharing service");
    };
    let (enabled, consented) = provider_flags(&st, info.id);
    if !enabled || !consented {
        return bad(format!("Turn on {} in the sharing settings first.", info.label));
    }
    let path = match allowed_share_path(&st, &body.path) {
        Ok(p) => p,
        Err(e) => return bad(e),
    };
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "file".into());
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    if let Some(max) = info.max_bytes {
        if size > max {
            return bad(format!(
                "The file ({}) is larger than {} allows ({}).",
                share::format_size(size),
                info.label,
                share::format_size(max)
            ));
        }
    }
    if !info.direct {
        // transfer.it: a browser handoff. Nothing is sent from here.
        return Json(json!({
            "handoff": true,
            "url": share::TRANSFERIT_START,
            "file_name": name,
            "location": path.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            "hint": format!(
                "On transfer.it add {name} from {}. Keep the page open until transfer.it shows the link, then copy the link and paste it here.",
                path.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
            ),
        }))
        .into_response();
    }
    let http = http_client();
    log_line(&st, "share", "info", format!("Share: uploading {name} to {} ({})...", info.label, share::format_size(size)));
    let result: anyhow::Result<share::UploadResult> = match info.id {
        "litterbox" => share::upload_litterbox(&http, &path, &name, &cfg_s(&st, "litterbox_time")).await,
        "gofile" => share::upload_gofile(&http, &path, &name, &cfg_s(&st, "gofile_guest_token")).await,
        "pixeldrain" => share::upload_pixeldrain(&http, &path, &name, &cfg_s(&st, "pixeldrain_api_key")).await,
        "send" => {
            let e = st.config.get_u64_any(&["send_expire"], send::DEFAULT_EXPIRE);
            let d = st.config.get_u64_any(&["send_downloads"], send::DEFAULT_DOWNLOADS as u64);
            send::upload(&path, &name, Some(e), Some(d as u32)).await
        }
        "gdrive" => drive_share_upload(&st, &http, &path, &name).await,
        _ => Err(anyhow::anyhow!("Unknown sharing service")),
    };
    match result {
        Ok(r) => {
            if let Some(tok) = &r.account_token {
                cfg_set(&st, vec![("gofile_guest_token", json!(tok))]);
            }
            let link = add_link(&st, &body.book, &path, info.id, &r);
            log_line(&st, "share", "info", format!("Share: {name} is up on {}.", info.label));
            Json(json!({ "link": link, "state": share_payload(&st) })).into_response()
        }
        Err(e) => {
            log_line(&st, "share", "warn", format!("Share: {} upload failed: {e}", info.label));
            bad(e.to_string())
        }
    }
}

async fn drive_share_upload(
    st: &AppState,
    http: &reqwest::Client,
    path: &Path,
    name: &str,
) -> anyhow::Result<share::UploadResult> {
    let client = drive_access(st).await?;
    let mut known = store_read(st)
        .get("sync_state")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let mut parts = drive::folder_parts(&cfg_s(st, "drive_sync_folder"));
    parts.push("Shared".into());
    let mut created = 0usize;
    let parent = client.ensure_folder_path(&parts, &mut known, &mut created).await?;
    let bytes = tokio::fs::read(path).await?;
    let id = client.upload_file(path, name, &parent, None, bytes).await?;
    let url = client.share_anyone(&id).await?;
    let _ = http;
    store_update(st, |m| {
        m.insert("sync_state".into(), Value::Object(known));
    });
    Ok(share::UploadResult {
        url,
        remote_id: id.clone(),
        delete_handle: Some(json!({ "id": id })),
        ..Default::default()
    })
}

#[derive(Deserialize)]
struct DeleteLinkBody {
    id: String,
    /// Only forget the record (for services that cannot delete, or when the file is already gone).
    #[serde(default)]
    forget: bool,
}

async fn share_delete(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<DeleteLinkBody>) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    let rec = store_read(&st)
        .get("links")
        .and_then(|v| v.as_array())
        .and_then(|a| a.iter().find(|l| l.get("id").and_then(|i| i.as_str()) == Some(body.id.as_str())).cloned());
    let Some(rec) = rec else {
        return err_resp(StatusCode::NOT_FOUND, "That link is not in the list.");
    };
    let provider = rec.get("provider").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let handle = rec.get("delete_handle").cloned().unwrap_or(Value::Null);
    if !body.forget {
        if handle.is_null() {
            return bad("This service does not let the app delete the upload; it expires by itself. You can remove it from the list.");
        }
        let http = http_client();
        let res: anyhow::Result<bool> = match provider.as_str() {
            "gofile" => share::delete_gofile(&http, &handle).await,
            "pixeldrain" => share::delete_pixeldrain(&http, &handle, &cfg_s(&st, "pixeldrain_api_key")).await,
            "send" => send::delete(&http, &handle).await,
            "gdrive" => match drive_access(&st).await {
                Ok(c) => c.trash(handle.get("id").and_then(|v| v.as_str()).unwrap_or("")).await,
                Err(e) => Err(e),
            },
            _ => Ok(false),
        };
        if let Err(e) = res {
            return bad(e.to_string());
        }
    }
    store_update(&st, |m| {
        if let Some(a) = m.get_mut("links").and_then(|v| v.as_array_mut()) {
            a.retain(|l| l.get("id").and_then(|i| i.as_str()) != Some(body.id.as_str()));
        }
    });
    Json(share_payload(&st)).into_response()
}

#[derive(Deserialize)]
struct TransferItBody {
    path: String,
    text: String,
    #[serde(default)]
    book: String,
}

async fn share_transferit(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<TransferItBody>) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    let url = match share::parse_transferit_link(&body.text) {
        Ok(u) => u,
        Err(e) => return bad(e.to_string()),
    };
    let path = match allowed_share_path(&st, &body.path) {
        Ok(p) => p,
        Err(e) => return bad(e),
    };
    let r = share::UploadResult { url: url.clone(), remote_id: url, ..Default::default() };
    let link = add_link(&st, &body.book, &path, "transferit", &r);
    Json(json!({ "link": link, "state": share_payload(&st) })).into_response()
}

async fn share_pixeldrain_check(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    let key = cfg_s(&st, "pixeldrain_api_key");
    if key.is_empty() {
        return bad("Add your pixeldrain API key first.");
    }
    match share::check_pixeldrain_key(&http_client(), &key).await {
        Ok(valid) => Json(json!({ "valid": valid })).into_response(),
        Err(e) => bad(e.to_string()),
    }
}

/// Hosts a share link or a hand-off page can be on. The UI may only open https links on these.
const OPENABLE_HOSTS: &[&str] = &[
    "transfer.it",
    "litter.catbox.moe",
    "gofile.io",
    "pixeldrain.com",
    "send.vis.ee",
    "drive.google.com",
    "docs.google.com",
];

pub(crate) fn is_openable_url(raw: &str) -> bool {
    let Ok(u) = url::Url::parse(raw.trim()) else { return false };
    if u.scheme() != "https" {
        return false;
    }
    match u.host_str() {
        Some(h) => OPENABLE_HOSTS.iter().any(|ok| h == *ok || h.ends_with(&format!(".{ok}"))),
        None => false,
    }
}

#[derive(Deserialize)]
struct OpenBody {
    url: String,
}

async fn open_link(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<OpenBody>) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    if !is_openable_url(&body.url) {
        return bad("That link is not one of the sharing services.");
    }
    glossarion_providers::auth::oauth::open_url(body.url.trim());
    Json(json!({ "ok": true })).into_response()
}

// ---------------------------------------------------------------------------
// Google Drive
// ---------------------------------------------------------------------------

fn drive_oauth_client(st: &AppState) -> Option<drive::OAuthClient> {
    drive::OAuthClient::from_settings(
        &cfg_s(st, "drive_own_client_id"),
        &cfg_s(st, "drive_own_client_secret"),
        cfg_b(st, "drive_use_own_client", false),
    )
}

async fn drive_access(st: &AppState) -> anyhow::Result<drive::DriveClient> {
    let refresh = cfg_s(st, "gdrive_refresh_token");
    if refresh.is_empty() {
        anyhow::bail!("Connect your Google account first.");
    }
    let client = drive_oauth_client(st).ok_or_else(|| anyhow::anyhow!("Enter your own OAuth client ID first."))?;
    let http = http_client();
    match drive::refresh_access_token(&http, &client, &refresh).await {
        Ok(token) => Ok(drive::DriveClient::new(http, token).renewing(client, refresh)),
        Err(e) => {
            if drive::is_sign_in_required(&e) {
                cfg_set(st, vec![("gdrive_refresh_token", json!(""))]);
            }
            Err(e)
        }
    }
}

fn drive_payload(st: &AppState) -> Value {
    let rt = runtime(st);
    let signin = rt.signin.lock().map(|s| s.clone()).unwrap_or_default();
    let store = store_read(st);
    json!({
        "signed_in": !cfg_s(st, "gdrive_refresh_token").is_empty(),
        "enabled": cfg_b(st, "drive_sync_enabled", false),
        "mode": drive::normalize_mode(&cfg_s(st, "drive_sync_mode")),
        "modes": drive::MODES.iter().map(|(v, l)| json!([v, l])).collect::<Vec<_>>(),
        "folder": { "value": cfg_s(st, "drive_sync_folder"), "default": drive::DEFAULT_FOLDER, "note": drive::FOLDER_NOTE },
        "one_zip": cfg_b(st, "drive_sync_one_zip", false),
        "use_own_client": cfg_b(st, "drive_use_own_client", false),
        "own_client_id": cfg_s(st, "drive_own_client_id"),
        "own_client_secret_set": !cfg_s(st, "drive_own_client_secret").is_empty(),
        "last_sync": store.get("last_sync").cloned().unwrap_or(Value::Null),
        "signin": { "phase": signin.phase, "message": signin.message, "auth_url": signin.auth_url },
    })
}

async fn drive_get(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    Json(drive_payload(&st)).into_response()
}

#[derive(Deserialize, Default)]
struct DriveSettingsBody {
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    folder: Option<String>,
    #[serde(default)]
    one_zip: Option<bool>,
    #[serde(default)]
    use_own_client: Option<bool>,
    #[serde(default)]
    own_client_id: Option<String>,
    #[serde(default)]
    own_client_secret: Option<String>,
}

async fn drive_settings(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<DriveSettingsBody>) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    if let Some(en) = body.enabled {
        cfg_set(&st, vec![("drive_sync_enabled", json!(en))]);
    }
    if let Some(m) = body.mode {
        cfg_set(&st, vec![("drive_sync_mode", json!(drive::normalize_mode(&m)))]);
    }
    if let Some(f) = body.folder {
        let parts = if f.trim().is_empty() { String::new() } else { drive::folder_parts(&f).join("/") };
        cfg_set(&st, vec![("drive_sync_folder", json!(parts))]);
    }
    if let Some(z) = body.one_zip {
        cfg_set(&st, vec![("drive_sync_one_zip", json!(z))]);
    }
    let mut client_changed = false;
    if let Some(u) = body.use_own_client {
        client_changed |= u != cfg_b(&st, "drive_use_own_client", false);
        cfg_set(&st, vec![("drive_use_own_client", json!(u))]);
    }
    if let Some(id) = body.own_client_id {
        client_changed |= id.trim() != cfg_s(&st, "drive_own_client_id");
        cfg_set(&st, vec![("drive_own_client_id", json!(id.trim()))]);
    }
    if let Some(secret) = body.own_client_secret {
        if !secret.starts_with(glossarion_core::config::SECRET_MASK) {
            client_changed |= secret.trim() != cfg_s(&st, "drive_own_client_secret");
            cfg_set(&st, vec![("drive_own_client_secret", json!(secret.trim()))]);
        }
    }
    if client_changed && !cfg_s(&st, "gdrive_refresh_token").is_empty() {
        // A refresh token belongs to the client that issued it.
        cfg_set(&st, vec![("gdrive_refresh_token", json!(""))]);
        store_update(&st, |m| {
            m.remove("sync_state");
        });
    }
    Json(drive_payload(&st)).into_response()
}

async fn drive_signin(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    let Some(client) = drive_oauth_client(&st) else {
        return bad("Enter your own OAuth client ID first, or turn off \"Use my own Google OAuth client\".");
    };
    let (listener, redirect) = match drive::bind_loopback().await {
        Ok(v) => v,
        Err(e) => return bad(e.to_string()),
    };
    let (verifier, challenge) = drive::make_pkce();
    let state = drive::random_state();
    let auth_url = match drive::authorization_url(&client, &redirect, &challenge, &state) {
        Ok(u) => u,
        Err(e) => return bad(e.to_string()),
    };
    let rt = runtime(&st);
    let generation = {
        let mut s = rt.signin.lock().unwrap_or_else(|e| e.into_inner());
        s.generation += 1;
        s.phase = "waiting".into();
        s.message = "Finish signing in to Google in your browser.".into();
        s.auth_url = auth_url.clone();
        s.generation
    };
    glossarion_providers::auth::oauth::open_url(&auth_url);
    let st2 = st.clone();
    tokio::spawn(async move {
        let http = http_client();
        let outcome: anyhow::Result<()> = async {
            let code = drive::wait_for_code(listener, &state, Duration::from_secs(300)).await?;
            let tokens = drive::exchange_code(&http, &client, &code, &verifier, &redirect).await?;
            cfg_set(&st2, vec![("gdrive_refresh_token", json!(tokens.refresh_token))]);
            Ok(())
        }
        .await;
        let rt = runtime(&st2);
        let mut s = rt.signin.lock().unwrap_or_else(|e| e.into_inner());
        if s.generation != generation {
            return; // a newer sign-in replaced this one
        }
        s.auth_url.clear();
        match outcome {
            Ok(()) => {
                s.phase = "done".into();
                s.message = "Connected to Google Drive.".into();
            }
            Err(e) => {
                s.phase = "error".into();
                s.message = e.to_string();
            }
        }
    });
    Json(drive_payload(&st)).into_response()
}

async fn drive_signout(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    let token = cfg_s(&st, "gdrive_refresh_token");
    if !token.is_empty() {
        let _ = drive::revoke(&http_client(), &token).await;
    }
    cfg_set(&st, vec![("gdrive_refresh_token", json!(""))]);
    store_update(&st, |m| {
        m.remove("sync_state");
    });
    let rt = runtime(&st);
    if let Ok(mut s) = rt.signin.lock() {
        s.generation += 1;
        s.phase = "idle".into();
        s.message.clear();
        s.auth_url.clear();
    }
    Json(drive_payload(&st)).into_response()
}

/// A temporary folder that goes when it is dropped.
struct TempFolder(PathBuf);

impl Drop for TempFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) async fn do_drive_sync(
    st: &AppState,
    book_ref: &str,
    mode_override: Option<&str>,
) -> anyhow::Result<drive::SyncResult> {
    let rt = runtime(st);
    let _guard = rt.sync_lock.lock().await;
    let book = st
        .db
        .get_book(book_ref)?
        .ok_or_else(|| anyhow::anyhow!("Book not found: {book_ref}"))?;
    let mode = drive::normalize_mode(mode_override.unwrap_or(&cfg_s(st, "drive_sync_mode")));
    let out = PathBuf::from(&book.output_folder);
    let source = PathBuf::from(&book.source_path);
    let compiled = drive::compiled_files_in(&out);
    let glossary = glossarion_core::glossary_files::book_glossary_folder(&out);
    let mut plan = drive::plan_sync(mode, &out, &compiled, Some(&source), glossary.as_deref());
    if plan.items.is_empty() {
        anyhow::bail!(
            "Nothing to upload yet: {}",
            if mode == drive::MODE_COMPILED {
                "compile the EPUB first (or pick a Full output folder mode)."
            } else {
                "the output folder is empty."
            }
        );
    }
    let client = drive_access(st).await?;
    let base = drive::folder_parts(&cfg_s(st, "drive_sync_folder"));
    let mut state = store_read(st)
        .get("sync_state")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let mut lines: Vec<String> = Vec::new();
    // one zip instead of every file on its own (the folder goes with `_packed`)
    let mut unread = Vec::new();
    let mut _packed = None;
    if cfg_b(st, "drive_sync_one_zip", false) && mode != drive::MODE_COMPILED {
        let name = plan.zip_name();
        let dir = TempFolder(std::env::temp_dir().join(format!("glossarion_drive_{}", uuid::Uuid::new_v4())));
        std::fs::create_dir_all(&dir.0)?;
        log_line(st, "drive", "info", format!("📦 Packing {} files into {name}…", plan.items.len()));
        let path = dir.0.join(&name);
        let files: Vec<(PathBuf, String)> = plan.items.iter().map(|i| (i.local.clone(), i.parts[1..].join("/"))).collect();
        let target = path.clone();
        unread = tokio::task::spawn_blocking(move || glossarion_core::zip_files::write_zip(&files, &target)).await??;
        plan = drive::SyncPlan {
            mode: plan.mode.clone(),
            items: vec![drive::PlanItem { local: path, parts: vec![name], role: "compiled" }],
            ..Default::default()
        };
        _packed = Some(dir);
    }
    let mut res = drive::run_plan(&client, &plan, &base, &mut state, &book.title, &mut |l| lines.push(l)).await;
    for l in lines {
        log_line(st, "drive", "info", l);
    }
    res.failed += unread.len();
    res.errors.extend(unread);
    let record = json!({
        "time": res.finished,
        "ok": res.ok(),
        "mode": res.mode,
        "label": res.label,
        "summary": res.summary(),
        "uploaded": res.uploaded,
        "updated": res.updated,
        "unchanged": res.unchanged,
        "failed": res.failed,
    });
    store_update(st, |m| {
        m.insert("sync_state".into(), Value::Object(state));
        m.insert("last_sync".into(), record);
    });
    if res.sign_in_lost {
        cfg_set(st, vec![("gdrive_refresh_token", json!(""))]);
    }
    let level = if res.ok() { "info" } else { "warn" };
    log_line(st, "drive", level, format!("Drive sync of \"{}\": {}", book.title, res.summary()));
    for e in res.errors.iter().take(5) {
        log_line(st, "drive", "warn", format!("Drive: {e}"));
    }
    Ok(res)
}

#[derive(Deserialize)]
struct DriveSyncBody {
    book: String,
    #[serde(default)]
    mode: Option<String>,
}

async fn drive_sync(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<DriveSyncBody>) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    match do_drive_sync(&st, &body.book, body.mode.as_deref()).await {
        Ok(res) => Json(json!({ "result": res, "summary": res.summary(), "state": drive_payload(&st) })).into_response(),
        Err(e) => bad(e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Text-to-speech
// ---------------------------------------------------------------------------

/// What read-aloud uses: `tts::resolve_setup` with the next pool entry when `rotate`.
fn resolve_tts_setup(st: &AppState, rotate: bool) -> Result<tts::TtsSetup, String> {
    let all = st.config.get_all().unwrap_or_default();
    let turn = if rotate { runtime(st).tts_next.fetch_add(1, Ordering::Relaxed) } else { 0 };
    let mut setup = tts::resolve_setup(&all, turn)?;
    setup.data_dir = st.paths.data_dir.clone();
    Ok(setup)
}

async fn tts_get(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    let setup = resolve_tts_setup(&st, false);
    let (ok, err, info) = match &setup {
        Ok(s) => (
            true,
            String::new(),
            json!({
                "source": s.source, "provider": s.provider, "model": s.model, "voice": s.voice,
                "endpoint": s.endpoint, "route": format!("{:?}", tts::pick_route(s)).to_lowercase(),
                "extension": tts::preferred_extension(s),
            }),
        ),
        Err(e) => (false, e.clone(), Value::Null),
    };
    Json(json!({
        "ok": ok,
        "error": err,
        "setup": info,
        "speeds": tts::READER_SPEEDS,
        "provider_choices": tts::PROVIDER_CHOICES,
        "pool_enabled": cfg_b(&st, "use_tts_keys", false),
        "local_voice_models": glossarion_providers::local_models::HALGAKOS_MODELS
            .iter()
            .map(|m| json!({"id": m.id, "label": m.label, "size": m.size}))
            .collect::<Vec<_>>(),
    }))
    .into_response()
}

#[derive(Deserialize)]
struct LocalVoiceBody {
    #[serde(default)]
    model: String,
}

/// "Set up the local Halgakos voice": its pool entry goes first in the Audio / TTS pool and the pool
/// is turned on (`tts_voice_setup.add_tts_pool_entry`). The model downloads, after a question, the
/// first time it speaks.
async fn tts_local_voice(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<LocalVoiceBody>) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    if let Err(e) = glossarion_providers::local_models::halgakos_model(&body.model) {
        return bad(e.to_string());
    }
    let all = st.config.get_all().unwrap_or_default();
    let keys = tts::add_tts_pool_entry(&all, tts::local_voice_entry(&body.model));
    cfg_set(&st, vec![("tts_keys", Value::Array(keys)), ("use_tts_keys", Value::Bool(true))]);
    runtime(&st).tts_next.store(0, Ordering::Relaxed);
    tts_get(State(st), headers).await
}

#[derive(Deserialize)]
struct SynthBody {
    text: String,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
}

async fn tts_synthesize(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<SynthBody>) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    if body.text.chars().count() > 20_000 {
        return bad("That text is too long for one read-aloud clip.");
    }
    let setup = match resolve_tts_setup(&st, true) {
        Ok(s) => s,
        Err(e) => return bad(e),
    };
    let retries = st.config.get_u64_any(&["max_retries"], 7).clamp(1, 10) as u32;
    match tts::synthesize(
        &http_client(),
        &setup,
        &body.text,
        body.voice.as_deref(),
        body.instructions.as_deref(),
        retries,
    )
    .await
    {
        Ok(audio) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, audio.mime.to_string()),
                (header::CACHE_CONTROL, "no-store".to_string()),
            ],
            audio.bytes,
        )
            .into_response(),
        Err(e) => bad(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_trim_removes_the_oldest_files_first() {
        let dir = tempfile::tempdir().unwrap();
        for (i, name) in ["a.json", "b.json", "c.json"].iter().enumerate() {
            let p = dir.path().join(name);
            std::fs::write(&p, vec![b'x'; 1000]).unwrap();
            let t = std::time::SystemTime::now() - Duration::from_secs(1000 - i as u64 * 100);
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            let _ = f.set_modified(t);
        }
        std::fs::write(dir.path().join("summary.html"), vec![b'y'; 5000]).unwrap();
        assert_eq!(trim_dir_to_limit(dir.path(), 0), 0, "0 is unlimited");
        assert_eq!(trim_dir_to_limit(dir.path(), 5000), 0, "under the limit");
        let removed = trim_dir_to_limit(dir.path(), 1500);
        assert_eq!(removed, 2);
        assert!(!dir.path().join("a.json").exists());
        assert!(!dir.path().join("b.json").exists());
        assert!(dir.path().join("c.json").exists());
        assert!(dir.path().join("summary.html").exists());
    }

    #[test]
    fn only_sharing_hosts_over_https_can_be_opened() {
        assert!(is_openable_url("https://gofile.io/d/abc"));
        assert!(is_openable_url("https://send.vis.ee/download/x/#y"));
        assert!(!is_openable_url("http://gofile.io/d/abc"));
        assert!(!is_openable_url("https://evilgofile.io/d/abc"));
        assert!(!is_openable_url("file:///C:/Windows/System32/calc.exe"));
        assert!(!is_openable_url("javascript:alert(1)"));
    }

    #[test]
    fn public_links_hide_the_delete_handle() {
        let rec = json!({ "id": "1", "url": "u", "delete_handle": { "token": "secret" } });
        let public = public_link(&rec);
        assert!(public.get("delete_handle").is_none());
        assert_eq!(public["can_delete"], json!(true));
        let none = public_link(&json!({ "id": "2", "delete_handle": null }));
        assert_eq!(none["can_delete"], json!(false));
    }
}
