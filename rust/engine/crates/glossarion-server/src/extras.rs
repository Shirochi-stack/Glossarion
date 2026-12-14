//! Routes and background work for the features in `glossarion-extras`: share hosting, Google Drive
//! sync, text-to-speech, the Discord bot, plus the small general settings that have no other home
//! (`output_directory`, `payload_cleanup_limit_mb`, `payload_summary_auto_update`).
//!
//! Secrets (the Google refresh token, the Gofile guest token, the pixeldrain key, the Discord bot token)
//! are stored in the settings database under keys that end in `_token` / `_api_key` / `_secret`, so
//! `GET /api/config` masks them like every other key. Share links (with their delete handles) and the
//! Drive sync state live in `library_cloud.json` beside the database and are never sent to the UI whole.

use super::{err_resp, AppState, ImportBody};
use async_trait::async_trait;
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use glossarion_extras::discord::{self, BotBackend, BotConfig, BotOutput, BotStatus, JobKind, JobRequest};
use glossarion_extras::{drive, http_client, send, share, tts};
use glossarion_translator::PipelineOptions;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio::sync::watch;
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
        .route("/api/extras/discord", get(discord_get))
        .route("/api/extras/discord/settings", post(discord_settings))
        .route("/api/extras/discord/start", post(discord_start))
        .route("/api/extras/discord/stop", post(discord_stop))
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
    bot_stop: Mutex<Option<watch::Sender<bool>>>,
    bot_status: Arc<Mutex<BotStatus>>,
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
                bot_stop: Mutex::new(None),
                bot_status: Arc::new(Mutex::new(BotStatus { state: "stopped".into(), ..Default::default() })),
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
/// the payload summary rebuild, and the Discord bot when its autostart is on.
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
    if cfg_b(&st, "discord_bot_autostart", false) && !cfg_s(&st, "discord_bot_token").is_empty() {
        let _ = start_bot(&st);
    }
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
        Ok(token) => Ok(drive::DriveClient::new(http, token)),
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
    let plan = drive::plan_sync(mode, &out, &compiled, Some(&source));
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
    let res = drive::run_plan(&client, &plan, &base, &mut state, &book.title, &mut |l| lines.push(l)).await;
    for l in lines {
        log_line(st, "drive", "info", l);
    }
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

fn entry_str(entry: &Value, keys: &[&str]) -> String {
    for k in keys {
        if let Some(s) = entry.get(*k).and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                return s.trim().to_string();
            }
        }
    }
    String::new()
}

/// What read-aloud uses (`tts_core.resolve_tts_setup`): the next enabled Audio / TTS pool entry when
/// the pool is on (round-robin), else the TTS endpoint override, else the main API key.
fn resolve_tts_setup(st: &AppState, rotate: bool) -> Result<tts::TtsSetup, String> {
    let global_voice = cfg_s(st, "tts_voice");
    let global_endpoint = {
        let e = cfg_s(st, "openai_tts_endpoint");
        if e.is_empty() && cfg_b(st, "use_custom_openai_endpoint", false) {
            cfg_s(st, "openai_base_url")
        } else {
            e
        }
    };
    let base = tts::TtsSetup {
        voice: global_voice,
        endpoint: global_endpoint.clone(),
        audio_format: {
            let f = cfg_s(st, "tts_audio_format");
            if f.is_empty() { "mp3".into() } else { f }
        },
        language_code: cfg_s(st, "tts_language_code"),
        provider: cfg_s(st, "tts_provider"),
        model: cfg_s(st, "tts_model"),
        ..Default::default()
    };
    if cfg_b(st, "use_tts_keys", false) {
        let all = st.config.get_all().unwrap_or_default();
        let entries: Vec<Value> = all
            .get("tts_keys")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter(|e| e.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        if !entries.is_empty() {
            let rt = runtime(st);
            let idx = if rotate { rt.tts_next.fetch_add(1, Ordering::Relaxed) } else { 0 } % entries.len();
            let e = &entries[idx];
            let individual = e.get("use_individual_endpoint").and_then(|v| v.as_bool()).unwrap_or(false);
            let own_endpoint = entry_str(e, &["custom_endpoint", "azure_endpoint"]);
            let mut s = base.clone();
            s.source = "pool".into();
            s.provider = {
                let p = entry_str(e, &["tts_provider", "provider"]);
                if p.is_empty() { s.provider } else { p }
            };
            s.model = entry_str(e, &["model"]);
            s.api_key = entry_str(e, &["api_key"]);
            let v = entry_str(e, &["tts_voice"]);
            if !v.is_empty() {
                s.voice = v;
            }
            if individual && !own_endpoint.is_empty() {
                s.endpoint = own_endpoint;
            }
            return Ok(s);
        }
    }
    if !global_endpoint.is_empty() {
        let mut s = base;
        s.source = "endpoint".into();
        s.api_key = cfg_s(st, "api_key");
        return Ok(s);
    }
    let key = {
        let k = cfg_s(st, "api_key");
        if k.is_empty() { cfg_s(st, "openai_api_key") } else { k }
    };
    if !key.is_empty() {
        let mut s = base;
        s.source = "key".into();
        s.api_key = key;
        return Ok(s);
    }
    Err("No text-to-speech provider is set. Add a key to the Audio / TTS key pool (Inworld, an OpenAI-compatible or local server, or Gemini).".into())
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
    }))
    .into_response()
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
    let retries = st.config.get_u64_any(&["max_retries"], 3).clamp(1, 10) as u32;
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

// ---------------------------------------------------------------------------
// Discord bot
// ---------------------------------------------------------------------------

struct EngineBot {
    st: AppState,
}

fn auth_headers(st: &AppState) -> HeaderMap {
    let mut h = HeaderMap::new();
    if !st.token.is_empty() {
        if let Ok(v) = HeaderValue::from_str(&format!("Bearer {}", st.token)) {
            h.insert(header::AUTHORIZATION, v);
        }
    }
    h
}

async fn wait_for_job(st: &AppState, id: &str) -> anyhow::Result<()> {
    let started = std::time::Instant::now();
    loop {
        tokio::time::sleep(Duration::from_secs(2)).await;
        let snap = serde_json::to_value(st.jobs.snapshot())?;
        let running = snap.pointer("/current/id").and_then(|v| v.as_str()) == Some(id);
        if running {
            if started.elapsed() > Duration::from_secs(12 * 3600) {
                anyhow::bail!("The job ran for more than 12 hours; it was left running in the app.");
            }
            continue;
        }
        let hist = snap.get("history").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        if let Some(job) = hist.iter().find(|j| j.get("id").and_then(|v| v.as_str()) == Some(id)) {
            let state = job.get("state").and_then(|v| v.as_str()).unwrap_or("");
            if state == "done" {
                return Ok(());
            }
            let err = job.get("error").and_then(|v| v.as_str()).unwrap_or("");
            anyhow::bail!("The job ended as {state}{}", if err.is_empty() { String::new() } else { format!(": {err}") });
        }
        if started.elapsed() > Duration::from_secs(30) {
            anyhow::bail!("The job disappeared from the engine's list.");
        }
    }
}

fn zip_folder(dir: &Path) -> anyhow::Result<Vec<u8>> {
    use std::io::Write;
    let mut buf = std::io::Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut buf);
        let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        fn add(
            zip: &mut zip::ZipWriter<&mut std::io::Cursor<Vec<u8>>>,
            opts: zip::write::SimpleFileOptions,
            root: &Path,
            dir: &Path,
        ) -> anyhow::Result<()> {
            use std::io::Write;
            let mut entries: Vec<_> = std::fs::read_dir(dir)?.flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                let p = e.path();
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') || glossarion_extras::drive::is_skipped_name(&name) {
                    continue;
                }
                if p.is_dir() {
                    add(zip, opts, root, &p)?;
                } else if p.is_file() {
                    let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                    zip.start_file(rel, opts)?;
                    zip.write_all(&std::fs::read(&p)?)?;
                }
            }
            Ok(())
        }
        add(&mut zip, opts, dir, dir)?;
        zip.finish()?;
    }
    let _ = buf.flush();
    Ok(buf.into_inner())
}

#[async_trait]
impl BotBackend for EngineBot {
    async fn run_job(&self, req: JobRequest, progress: &(dyn Fn(String) + Send + Sync)) -> anyhow::Result<BotOutput> {
        let st = &self.st;
        let work = st.paths.library_dir.join("discord").join(Uuid::new_v4().to_string());
        std::fs::create_dir_all(&work)?;
        let input = work.join(&req.file_name);
        std::fs::write(&input, &req.bytes)?;
        let resp = super::import_library(
            State(st.clone()),
            auth_headers(st),
            Json(ImportBody { paths: vec![input.to_string_lossy().into_owned()], files: Vec::new(), book_id: None }),
        )
        .await;
        let bytes = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024).await?;
        let v: Value = serde_json::from_slice(&bytes)?;
        let book_path = match v.get("selected_path").and_then(|p| p.as_str()) {
            Some(p) => p.to_string(),
            None => {
                let err = v
                    .get("errors")
                    .and_then(|e| e.as_array())
                    .and_then(|a| a.first())
                    .and_then(|e| e.as_str())
                    .unwrap_or("The file could not be imported.");
                anyhow::bail!("{err}");
            }
        };
        let book = st
            .db
            .get_book(&book_path)?
            .ok_or_else(|| anyhow::anyhow!("The imported book was not found."))?;
        let out_folder = PathBuf::from(&book.output_folder);
        progress(format!("Imported {}", book.title));
        match req.kind {
            JobKind::Translate => {
                let job = st.jobs.submit_translation_with_options(
                    vec![book.id.clone()],
                    PipelineOptions { mode: "auto".into(), auto_compile: Some(true), ..Default::default() },
                )?;
                let id = serde_json::to_value(&job)?.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                wait_for_job(st, &id).await?;
                let mut compiled = drive::compiled_files_in(&out_folder);
                compiled.retain(|p| p.extension().map(|e| e.eq_ignore_ascii_case("epub")).unwrap_or(false));
                compiled.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
                let stem = Path::new(&req.file_name)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "book".into());
                match compiled.last() {
                    Some(epub) if !req.send_zip => Ok(BotOutput {
                        name: epub.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| format!("{stem}.epub")),
                        bytes: std::fs::read(epub)?,
                    }),
                    _ => Ok(BotOutput { name: format!("{stem}_translated.zip"), bytes: zip_folder(&out_folder)? }),
                }
            }
            JobKind::ExtractGlossary => {
                let job = st.jobs.submit_glossary_job(book.id.clone(), "extract".into(), false)?;
                let id = serde_json::to_value(&job)?.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                wait_for_job(st, &id).await?;
                let _ = st.glossary.export_book_files(&book.id, &out_folder);
                let csv = out_folder.join("glossary.csv");
                let json_path = out_folder.join("glossary.json");
                let stem = Path::new(&req.file_name)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "book".into());
                if req.send_zip {
                    Ok(BotOutput { name: format!("{stem}_glossary.zip"), bytes: zip_folder(&out_folder)? })
                } else if csv.is_file() {
                    Ok(BotOutput { name: format!("{stem}_glossary.csv"), bytes: std::fs::read(&csv)? })
                } else if json_path.is_file() {
                    Ok(BotOutput { name: format!("{stem}_glossary.json"), bytes: std::fs::read(&json_path)? })
                } else {
                    anyhow::bail!("No glossary was produced.")
                }
            }
        }
    }

    fn models(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Ok(cache) = self.st.poll_cache.lock() {
            for list in cache.models.values() {
                out.extend(list.iter().cloned());
            }
        }
        out.sort();
        out.dedup();
        out
    }

    fn settings_summary(&self) -> String {
        let st = &self.st;
        let mut lines = vec!["**Glossarion settings the bot uses**".to_string()];
        for (label, key) in [
            ("Model", "model"),
            ("Temperature", "temperature"),
            ("Max output tokens", "max_output_tokens"),
            ("Target language", "target_language"),
            ("Batch size", "batch_size"),
        ] {
            if let Ok(Some(v)) = st.config.get(key) {
                let text = match &v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                if !text.is_empty() && text != "null" {
                    lines.push(format!("\u{2022} {label}: `{text}`"));
                }
            }
        }
        if lines.len() == 1 {
            lines.push("No settings are saved yet.".into());
        }
        lines.join("\n")
    }
}

fn bot_config(st: &AppState) -> BotConfig {
    BotConfig {
        token: cfg_s(st, "discord_bot_token"),
        allowed_users: BotConfig::parse_ids(&cfg_s(st, "discord_bot_allowed_users")),
        allowed_guilds: BotConfig::parse_ids(&cfg_s(st, "discord_bot_allowed_guilds")),
    }
}

fn start_bot(st: &AppState) -> Result<(), String> {
    let cfg = bot_config(st);
    if cfg.token.is_empty() {
        return Err("Enter the Discord bot token first.".into());
    }
    let rt = runtime(st);
    let mut slot = rt.bot_stop.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_some() {
        return Ok(());
    }
    let (tx, rx) = watch::channel(false);
    *slot = Some(tx);
    drop(slot);
    let status = rt.bot_status.clone();
    let backend: Arc<dyn BotBackend> = Arc::new(EngineBot { st: st.clone() });
    let rt2 = rt.clone();
    tokio::spawn(async move {
        discord::run(cfg, backend, status, rx).await;
        let mut slot = rt2.bot_stop.lock().unwrap_or_else(|e| e.into_inner());
        *slot = None;
    });
    Ok(())
}

fn discord_payload(st: &AppState) -> Value {
    let rt = runtime(st);
    let status = rt.bot_status.lock().map(|s| s.clone()).unwrap_or_default();
    let running = rt.bot_stop.lock().map(|s| s.is_some()).unwrap_or(false);
    json!({
        "status": status,
        "running": running,
        "token_set": !cfg_s(st, "discord_bot_token").is_empty(),
        "autostart": cfg_b(st, "discord_bot_autostart", false),
        "allowed_users": cfg_s(st, "discord_bot_allowed_users"),
        "allowed_guilds": cfg_s(st, "discord_bot_allowed_guilds"),
        "commands": ["/translate", "/extract", "/models", "/settings", "/help"],
    })
}

async fn discord_get(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    Json(discord_payload(&st)).into_response()
}

#[derive(Deserialize, Default)]
struct DiscordSettingsBody {
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    autostart: Option<bool>,
    #[serde(default)]
    allowed_users: Option<String>,
    #[serde(default)]
    allowed_guilds: Option<String>,
}

async fn discord_settings(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<DiscordSettingsBody>) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    if let Some(t) = body.token {
        if !t.starts_with(glossarion_core::config::SECRET_MASK) {
            cfg_set(&st, vec![("discord_bot_token", json!(t.trim()))]);
        }
    }
    if let Some(a) = body.autostart {
        cfg_set(&st, vec![("discord_bot_autostart", json!(a))]);
    }
    if let Some(u) = body.allowed_users {
        let ids: Vec<String> = { let mut v: Vec<String> = BotConfig::parse_ids(&u).into_iter().collect(); v.sort(); v };
        cfg_set(&st, vec![("discord_bot_allowed_users", json!(ids.join(", ")))]);
    }
    if let Some(g) = body.allowed_guilds {
        let ids: Vec<String> = { let mut v: Vec<String> = BotConfig::parse_ids(&g).into_iter().collect(); v.sort(); v };
        cfg_set(&st, vec![("discord_bot_allowed_guilds", json!(ids.join(", ")))]);
    }
    Json(discord_payload(&st)).into_response()
}

async fn discord_start(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    if let Err(e) = start_bot(&st) {
        return bad(e);
    }
    Json(discord_payload(&st)).into_response()
}

async fn discord_stop(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if let Some(r) = deny(&st, &headers) {
        return r;
    }
    let rt = runtime(&st);
    if let Ok(slot) = rt.bot_stop.lock() {
        if let Some(tx) = slot.as_ref() {
            let _ = tx.send(true);
        }
    }
    Json(discord_payload(&st)).into_response()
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

    #[test]
    fn zip_folder_skips_hidden_and_temp_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.html"), b"a").unwrap();
        std::fs::write(dir.path().join(".hidden"), b"h").unwrap();
        std::fs::create_dir_all(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("sub").join("b.html"), b"b").unwrap();
        std::fs::write(dir.path().join("x.tmp"), b"t").unwrap();
        let bytes = zip_folder(dir.path()).unwrap();
        let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
        let mut names: Vec<String> = (0..archive.len()).map(|i| archive.by_index(i).unwrap().name().to_string()).collect();
        names.sort();
        assert_eq!(names, vec!["a.html", "sub/b.html"]);
    }
}
