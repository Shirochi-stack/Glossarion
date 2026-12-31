mod book_review;
mod console_echo;
mod extras;
mod glossary_files_routes;
mod interactive_images_routes;
mod parity;
mod payload_images;
mod relations_layout_route;
mod relations_view;
mod runtime_deps;
mod sdlxliff_review;
mod sdlxliff_text;
mod video_routes;

use anyhow::Result;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use base64::Engine as _;
use chrono::Utc;
use futures::{SinkExt, StreamExt};
/// Call first thing in `main`: PDF imports run in a worker process (pdf-extract panics on malformed files).
pub use glossarion_core::pdf_book::run_pdf_worker_if_requested;
/// "Show CMD": echo the run log to standard output while the console window is shown.
pub use console_echo::set_console_echo;

/// The engine runs inside the desktop app: a window is there to ask before every one-time
/// download, from the very first request (Glossarion's GUI always registers its dialog).
pub fn expect_desktop_client() {
    glossarion_providers::download_confirm::expect_client();
}
use glossarion_core::config::ConfigStore;
use glossarion_core::db::{BookRecord, Db, LogQuery};
use glossarion_core::epub::{
    extract_html_heading, inspect_epub, is_generic_chapter_stem,
    read_epub_chapter_html, read_epub_entry_bytes, sanitize_chapter_filename,
};
use glossarion_core::glossary::{GlossaryStore, GlossaryTerm, NewGlossaryTerm};
use glossarion_core::glossary_history;
use glossarion_core::progress::{ChapterProgress, ProgressStore};
use glossarion_core::EnginePaths;
use glossarion_providers::auth::{
    complete_login, opera_token_force, refresh_tokens, start_login, token_store,
};
use glossarion_providers::manifest::AuthKind;
use glossarion_providers::{
    authchatgpt_has_login, authds_has_session, authds_login, authds_logout, authgem_has_session,
    authgem_login, authgem_logout, authgem_logout_warning, authgrok_begin_login, authgrok_has_login, authgrok_login_state,
    authgrok_logout, authgrok_refresh, authnan_begin_login, authnan_complete, authnan_has_login,
    authnan_logout, build_adapter, AdapterKind, ProviderManifest, ProviderRegistry,
};
use glossarion_translator::{EventBus, JobEngine, PipelineOptions};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use axum::http::HeaderValue;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use uuid::Uuid;

pub const DEFAULT_POLL_CACHE_TTL_SECS: u64 = 24 * 3600;

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct PollCache {
    #[serde(default)]
    pub models: std::collections::BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub statuses: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    pub provider_poll_ts: std::collections::BTreeMap<String, i64>,
    #[serde(default)]
    pub last_poll_ts: Option<f64>,
}

impl PollCache {
    fn cache_file(data_dir: &Path) -> std::path::PathBuf {
        data_dir.join("model_poll_cache.json")
    }

    pub fn load(data_dir: &Path, ttl_secs: u64) -> Self {
        let path = Self::cache_file(data_dir);
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        let mut cache: Self = serde_json::from_str(&raw).unwrap_or_default();
        cache.prune_expired(ttl_secs);
        cache
    }

    pub fn prune_expired(&mut self, ttl_secs: u64) -> bool {
        if ttl_secs == 0 {
            return false;
        }
        let now = Utc::now().timestamp();
        let ttl = ttl_secs as i64;
        let expired: Vec<String> = self
            .models
            .keys()
            .filter(|pid| {
                let ts = self
                    .provider_poll_ts
                    .get(*pid)
                    .copied()
                    .or_else(|| self.last_poll_ts.map(|t| t as i64))
                    .unwrap_or(0);
                now.saturating_sub(ts) > ttl
            })
            .cloned()
            .collect();
        if expired.is_empty() {
            return false;
        }
        for pid in expired {
            self.models.remove(&pid);
            self.statuses.remove(&pid);
            self.provider_poll_ts.remove(&pid);
        }
        if self.models.is_empty() {
            self.last_poll_ts = None;
        }
        true
    }

    pub fn save(&self, data_dir: &Path) {
        let path = Self::cache_file(data_dir);
        if let Ok(bytes) = serde_json::to_vec_pretty(self) {
            let tmp = data_dir.join(format!(".model_poll_cache.tmp.{}", std::process::id()));
            if std::fs::write(&tmp, &bytes).is_ok() {
                if std::fs::rename(&tmp, &path).is_err() {
                    let _ = std::fs::remove_file(&tmp);
                    let _ = std::fs::write(&path, &bytes);
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub paths: EnginePaths,
    pub token: String,
    pub db: Db,
    pub config: ConfigStore,
    pub glossary: GlossaryStore,
    pub progress: ProgressStore,
    pub providers: Arc<Mutex<ProviderRegistry>>,
    pub poll_cache: Arc<Mutex<PollCache>>,
    pub pool_lock: Arc<Mutex<()>>,
    pub epub_meta_cache: Arc<Mutex<HashMap<String, glossarion_core::epub::EpubMetadata>>>,
    pub bus: EventBus,
    pub jobs: JobEngine,
}

impl AppState {
    pub fn open(data_dir: impl AsRef<Path>, token: String) -> Result<Self> {
        let paths = EnginePaths::new(data_dir)?;
        // The shared Glossary/ folder (auto-mapping, the unified glossary) lives in the app folder
        // unless "Default Output Folder Override" is set.
        glossarion_core::glossary_files::set_app_dir(paths.data_dir.clone());
        let db = Db::open(&paths.db_path)?;
        let config = ConfigStore::with_backups_dir(db.clone(), paths.backups_dir.clone());
        let bus = EventBus::with_persistence(
            8192,
            db.clone(),
            paths.logs_dir.clone(),
            paths.payloads_dir.clone(),
        );
        // Runtime data (tokenizer tables) downloads into this data folder and logs to the Live Activity.
        glossarion_translator::runtime_data::init(&paths.data_dir, Some(bus.clone()));
        // Packages removed while their libraries were loaded: delete them before anything loads them again.
        glossarion_translator::packages::finish_pending(&paths.data_dir);
        // First-boot migration: if SQLite settings are empty, auto-import legacy config.json if present.
        if config.get_all().map(|m| m.is_empty()).unwrap_or(false) {
            let candidates = [
                paths.data_dir.join("config.json"),
                std::path::PathBuf::from("config.json"),
                std::path::PathBuf::from("src/config.json"),
            ];
            for cand in candidates {
                if cand.is_file() {
                    if let Ok((imported, enc_warnings)) = config.import_legacy_json_detailed(&cand)
                    {
                        if !enc_warnings.is_empty() {
                            bus.log_stage(
                                "system",
                                "",
                                "config",
                                "warn",
                                "legacy_enc_keys",
                                format!(
                                    "⚠️ Imported {imported} legacy settings from {}, but no Glossarion encryption key decrypts {} Fernet-encrypted (ENC:) API key field(s): {}. Import the config again with Settings → Import Config → Choose Key File (Glossarion's .glossarion_key), or re-enter them in Settings → Keys.",
                                    cand.display(),
                                    enc_warnings.len(),
                                    enc_warnings.join(", ")
                                ),
                                None,
                            );
                        }
                    }
                    break;
                }
            }
        }
        // No config of any kind: the Relations Tracker toggles start on, as PySide6's fresh config has them.
        if config.get_all().map(|m| m.is_empty()).unwrap_or(false) {
            let _ = config.patch(&glossarion_core::relations_settings::fresh_settings());
        }
        // Interactive Images, once: the saved planner / reference prompts get their new
        // {priority_characters} / "This sheet" lines and the profile prompt its outfits JSON
        // (PySide6 InteractiveImagesProfiles' one-time migration); a line removed later stays removed.
        if let Ok(all) = config.get_all() {
            let updates = glossarion_translator::interactive_images::stored_prompt_migration(&all);
            if !updates.is_empty() {
                let _ = config.patch(&updates);
            }
        }
        // A saved batch header prompt that is exactly the old default becomes the new default (its
        // chapter number line now ends "entirely in {target_lang}."); an edited one stays (metadata_defaults.py).
        if let Ok(all) = config.get_all() {
            let updates = glossarion_translator::headers::stored_prompt_migration(&all);
            if !updates.is_empty() {
                let _ = config.patch(&updates);
            }
        }
        let glossary = GlossaryStore::new(db.clone()).with_logs_dir(paths.logs_dir.clone());
        let progress = ProgressStore::new(db.clone());
        let providers = Arc::new(Mutex::new(ProviderRegistry::load(&paths.providers_dir)?));
        let jobs = JobEngine::new(
            db.clone(),
            config.clone(),
            glossary.clone(),
            progress.clone(),
            providers.clone(),
            bus.clone(),
        )
        .with_data_dir(paths.data_dir.clone());
        let ttl_secs = config.get_u64_any(&["model_poll_cache_ttl_secs"], DEFAULT_POLL_CACHE_TTL_SECS);
        let initial_poll_cache = PollCache::load(&paths.data_dir, ttl_secs);
        // The Gemini thinking levels an earlier poll read from Google's docs.
        glossarion_providers::gemini_levels::load(&paths.data_dir);
        Ok(Self {
            paths,
            token,
            db,
            config,
            glossary,
            progress,
            providers,
            poll_cache: Arc::new(Mutex::new(initial_poll_cache)),
            pool_lock: Arc::new(Mutex::new(())),
            epub_meta_cache: Arc::new(Mutex::new(HashMap::new())),
            bus,
            jobs,
        })
    }

    pub(crate) fn authorized(&self, headers: &HeaderMap, query_token: Option<&str>) -> bool {
        if self.token.is_empty() {
            return true;
        }
        if let Some(qt) = query_token {
            if qt == self.token {
                return true;
            }
        }
        if let Some(auth) = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
        {
            if let Some(bearer) = auth.strip_prefix("Bearer ") {
                return bearer.trim() == self.token;
            }
        }
        false
    }
}

/// Browser origins allowed to call the engine: the Tauri webview on each platform and the
/// Vite dev server (`npm run tauri dev`). Other web pages can't read its responses.
pub const ALLOWED_ORIGINS: &[&str] = &[
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
];

/// Keep an `epub_asset` name inside the book folder: a relative path made only of normal
/// components (no `..`, no root, no drive letter). Returns `None` for anything else.
pub(crate) fn safe_relative_asset_path(name: &str) -> Option<std::path::PathBuf> {
    let mut out = std::path::PathBuf::new();
    for part in name.split(['/', '\\']) {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." || part.contains(':') || part.contains('\0') {
            return None;
        }
        out.push(part);
    }
    if name.starts_with('/') || name.starts_with('\\') || out.as_os_str().is_empty() {
        return None;
    }
    Some(out)
}

pub fn build_router(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::list(
            ALLOWED_ORIGINS.iter().copied().map(HeaderValue::from_static),
        ))
        .allow_methods(Any)
        .allow_headers(Any);

    let router = Router::new()
        .route("/api/health", get(health))
        .route("/api/config", get(get_config).patch(patch_config))
        .route("/api/providers", get(list_providers).post(save_provider))
        .route("/api/providers/{id}", delete(delete_provider))
        .route("/api/providers/{id}/accounts", post(add_provider_account))
        .route("/api/models", get(list_models))
        .route("/api/models/poll", post(poll_models))
        .route("/api/auth/{id}", get(get_auth_status))
        .route("/api/auth/{id}/login", post(start_auth_login))
        .route("/api/auth/{id}/complete", post(complete_auth_login))
        .route("/api/auth/{id}/refresh", post(refresh_auth_login))
        .route("/api/auth/{id}/logout", post(logout_auth))
        .route("/api/library", get(list_library))
        .route("/api/library/import", post(import_library))
        .route("/api/library/book/{id}", delete(delete_book))
        .route("/api/library/update-source/plan", post(plan_source_update))
        .route("/api/library/update-source/apply", post(apply_source_update))
        .route("/api/library/update-source/compare", post(compare_source_update))
        .route("/api/epub/preview", get(epub_preview))
        .route("/api/epub/asset", get(epub_asset))
        .route("/api/glossary", get(get_glossary))
        .route(
            "/api/glossary/entry",
            post(add_glossary_entry).patch(patch_glossary_entry),
        )
        .route("/api/glossary/delete", post(delete_glossary_entries))
        .route("/api/glossary/deduplicate", post(deduplicate_glossary))
        .route("/api/glossary/replace", post(replace_glossary_entries))
        .route("/api/glossary/reset", post(reset_glossary))
        .route("/api/progress", get(get_progress))
        .route("/api/progress/reset", post(reset_progress))
        .route("/api/progress/qa-ignore", post(set_progress_qa_ignored))
        .route("/api/progress/replace", post(replace_progress_chapters))
        .route("/api/jobs", get(get_jobs).post(submit_job))
        .route("/api/jobs/stop", post(stop_job))
        .route("/api/logs", get(get_logs))
        .route("/api/logs/export", get(export_logs))
        .route("/api/logs/clear", post(clear_logs))
        .route("/ws", get(ws_handler))
        .route("/ws/events", get(ws_handler));

    let router = parity::attach_parity_routes(router);
    let router = glossary_files_routes::attach(router);
    // The dependency welcome screen's routes (runtime data downloads + its remembered answer)
    let router = runtime_deps::attach(router);
    // The Interactive Images editors (references, prompts, styles)
    let router = interactive_images_routes::attach(router);
    let router = video_routes::attach(router);
    let router = relations_layout_route::attach(router);
    extras::attach_extras_routes(relations_view::attach(sdlxliff_review::attach(book_review::attach(router))))
        .layer(cors)
        .with_state(state)
}

/// Start the embedded HTTP + WebSocket server on `bind_addr` (use `127.0.0.1:0` for an ephemeral port).
pub async fn start_server(
    data_dir: impl AsRef<Path>,
    bind_addr: SocketAddr,
    token: String,
) -> Result<(SocketAddr, tokio::task::JoinHandle<Result<()>>)> {
    let state = AppState::open(data_dir, token)?;
    let app = build_router(state.clone());
    let listener = TcpListener::bind(bind_addr).await?;
    console_echo::start(state.bus.clone());
    extras::start_background(state);
    let local_addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await?;
        Ok(())
    });
    Ok((local_addr, handle))
}

pub(crate) fn err_resp(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

async fn health() -> impl IntoResponse {
    Json(json!({
        "ok": true,
        "engine": "glossarion-rust",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
async fn get_config(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    match st.config.get_all_masked() {
        Ok(cfg) => Json(json!({
            "config": cfg,
            "state": {},
            "path": st.paths.db_path.to_string_lossy(),
        }))
        .into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn patch_config(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<Map<String, Value>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let updates = body
        .get("values")
        .or_else(|| body.get("updates"))
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or(body);
    match st.config.patch_with_backup(&updates) {
        Ok((cfg, backup)) => {
            // Saving one of these changes the others too (the Relations Tracker's column).
            let mut applied = updates;
            let linked = ["glossary_enable_relations_tracker", "glossary_relations_field_name", "custom_glossary_fields"];
            if linked.iter().any(|k| applied.contains_key(*k)) {
                applied.extend(linked.iter().filter_map(|k| Some((k.to_string(), cfg.get(*k)?.clone()))));
            }
            Json(json!({
                "applied": applied,
                "state": {},
                "backup": backup,
                "config": cfg,
            }))
            .into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// User-Swappable Providers & Models
// ---------------------------------------------------------------------------
async fn list_providers(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let list = st.providers.lock().unwrap().list();
    Json(json!({ "providers": list })).into_response()
}

async fn save_provider(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(manifest): Json<ProviderManifest>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let res = st.providers.lock().unwrap().save_manifest(manifest);
    match res {
        Ok(()) => {
            let list = st.providers.lock().unwrap().list();
            Json(json!({ "providers": list })).into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn delete_provider(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    // Removing a numbered sign-in (`authgpt2`) also forgets its saved login.
    let account_login = st
        .providers
        .lock()
        .unwrap()
        .get(&id)
        .filter(|m| !m.account_of.is_empty())
        .cloned();
    if let Some(m) = account_login {
        if let Some(auth) = m.auth.as_ref() {
            if auth.kind == AuthKind::GeminiWeb {
                let _ = authgem_logout(&m).await;
            } else if let Ok(path) = token_store::token_path(&m, auth) {
                let _ = token_store::remove_tokens(&path);
            }
        }
    }
    let res = st.providers.lock().unwrap().delete_manifest(&id);
    match res {
        Ok(_) => {
            let list = st.providers.lock().unwrap().list();
            Json(json!({ "providers": list })).into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

/// Add another sign-in of a provider that supports several (`authgpt`, `authcd`, `authnd`):
/// `authgpt2`, `authgpt3` ... Each has its own token file, like Glossarion's `authgptN/` routes.
async fn add_provider_account(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<Value>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let number = body
        .as_ref()
        .and_then(|Json(v)| v.get("number"))
        .and_then(|v| v.as_u64())
        .map(|n| n.min(u32::MAX as u64) as u32);
    let res = st.providers.lock().unwrap().add_numbered_account(&id, number);
    match res {
        Ok(account) => {
            let list = st.providers.lock().unwrap().list();
            Json(json!({ "ok": true, "account": account, "providers": list })).into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

fn format_model_id(p: &ProviderManifest, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with(&format!("{}/", p.id)) {
        return trimmed.to_string();
    }
    for alias in &p.aliases {
        if trimmed.starts_with(&format!("{alias}/")) {
            return trimmed.to_string();
        }
    }
    for route in &p.route_prefixes {
        if trimmed == route || trimmed.starts_with(&format!("{route}/")) {
            return trimmed.to_string();
        }
    }
    if let Some(prefix) = &p.model_prefix {
        return format!("{prefix}/{trimmed}");
    }
    if matches!(
        p.adapter,
        AdapterKind::AuthClaude
            | AdapterKind::AuthGem
            | AdapterKind::AuthGpt
            | AdapterKind::AuthNd
    ) {
        return format!("{}/{trimmed}", p.id);
    }
    // Use short alias if available (e.g. lr/..., or/..., nim/...), else plain for OpenAI/Anthropic/Gemini/DeepSeek
    if let Some(first_alias) = p.aliases.first() {
        return format!("{first_alias}/{trimmed}");
    }
    if matches!(
        p.id.as_str(),
        "openai" | "anthropic" | "gemini" | "deepseek"
    ) {
        return trimmed.to_string();
    }
    format!("{}/{trimmed}", p.id)
}

/// Hand the settings browser/proxy providers read at request time (Vertex location, the AuthGem
/// GCP project, the AuthZA access mode) to the provider crate.
fn apply_provider_settings(st: &AppState) {
    if let Ok(all) = st.config.get_all() {
        glossarion_providers::provider_settings::apply(&all);
        glossarion_providers::http_settings::apply(&all);
    }
}

fn resolve_provider_key(st: &AppState, provider_id: &str) -> String {
    // Sign-in routes and local servers (including numbered accounts) never use a key string;
    // a key set on OpenCode / Vertex / Google Translate is still honoured below.
    if matches!(
        provider_id,
        "authcd" | "authgem" | "authgpt" | "authnd" | "opera" | "lmstudio" | "local"
            | "ollamapull" | "koboldpull" | "authds" | "authchatgpt" | "authgrok" | "authnan" | "authgem-vertex" | "antigravity" | "authza" | "ocagy" | "autharena" | "search-gemini"
    ) || glossarion_providers::manifest::parse_numbered_account(provider_id)
        .map(|(_, _, len)| len == provider_id.len())
        .unwrap_or(false)
    {
        return String::new();
    }
    glossarion_translator::dispatch::resolve_api_key_for_provider(&st.config, provider_id)
}

/// `merge_saved_model_options` plus the picker filter: the saved order first (saved entries are
/// never tombstoned), then new catalog models that are not removed (case-insensitive); with
/// `hide_unpolled` only polled models stay. The active model is always kept.
pub(crate) fn apply_model_list_settings(
    models: Vec<Value>,
    saved: Option<Vec<String>>,
    removed: &[String],
    hide_unpolled: bool,
    active: &str,
) -> Vec<Value> {
    use std::collections::{HashMap, HashSet};
    let id_of = |m: &Value| m.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let removed: HashSet<String> = removed.iter().map(|s| s.trim().to_lowercase()).collect();
    let mut by_key: HashMap<String, Value> = HashMap::new();
    let mut catalog_order = Vec::new();
    for m in models {
        let key = id_of(&m).to_lowercase();
        if !by_key.contains_key(&key) {
            catalog_order.push(key.clone());
            by_key.insert(key, m);
        }
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for id in saved.unwrap_or_default() {
        let key = id.to_lowercase();
        if !seen.insert(key.clone()) {
            continue;
        }
        out.push(by_key.remove(&key).unwrap_or_else(|| {
            json!({ "id": id, "provider": "custom", "polled": false, "custom": true })
        }));
    }
    for key in catalog_order {
        if seen.contains(&key) || removed.contains(&key) {
            continue;
        }
        if let Some(m) = by_key.remove(&key) {
            seen.insert(key);
            out.push(m);
        }
    }
    let active_key = active.trim().to_lowercase();
    if hide_unpolled {
        out.retain(|m| {
            m.get("polled").and_then(|v| v.as_bool()).unwrap_or(false)
                || id_of(m).to_lowercase() == active_key
        });
    }
    if !active_key.is_empty() && !out.iter().any(|m| id_of(m).to_lowercase() == active_key) {
        if let Some(m) = by_key.remove(&active_key) {
            out.push(m);
        }
    }
    out
}

pub(crate) fn build_models_view(st: &AppState, poll_summary: Option<String>) -> Value {
    let active = st
        .config
        .get_str("model")
        .unwrap_or_default()
        .trim()
        .to_string();
    let providers = st.providers.lock().unwrap().list();
    let ttl_secs = st
        .config
        .get_u64_any(&["model_poll_cache_ttl_secs"], DEFAULT_POLL_CACHE_TTL_SECS);
    let (cached_models, cached_statuses, cached_provider_ts, cached_last_poll_ts) = {
        let mut cache = st.poll_cache.lock().unwrap();
        if cache.prune_expired(ttl_secs) {
            cache.save(&st.paths.data_dir);
        }
        (
            cache.models.clone(),
            cache.statuses.clone(),
            cache.provider_poll_ts.clone(),
            cache.last_poll_ts,
        )
    };

    let mut seen = std::collections::HashSet::new();
    let mut models = Vec::new();
    let mut summaries = Vec::new();
    let mut polled_total = 0usize;

    for p in &providers {
        let mut p_total = 0usize;
        let mut p_polled = 0usize;

        // 1. Live polled models first
        if let Some(live) = cached_models.get(&p.id) {
            for raw_id in live {
                let id = format_model_id(p, raw_id);
                if seen.insert(id.clone()) {
                    models.push(json!({
                        "id": id,
                        "provider": p.id,
                        "polled": true,
                        "custom": !p.builtin,
                    }));
                    p_total += 1;
                    p_polled += 1;
                    polled_total += 1;
                }
            }
        }

        // 2. Built-in / manifest default models. authgem/: the account's live picker list replaces
        // them (as in Glossarion), so a model the plan lacks (a locked 4 Carbon) is not offered.
        let live_replaces_defaults = matches!(p.adapter, AdapterKind::AuthGem)
            && cached_models.get(&p.id).is_some_and(|live| !live.is_empty());
        let defaults: &[String] = if live_replaces_defaults {
            &[]
        } else {
            &p.default_models
        };
        for raw_id in defaults {
            let id = format_model_id(p, raw_id);
            if seen.insert(id.clone()) {
                models.push(json!({
                    "id": id,
                    "provider": p.id,
                    "polled": false,
                    "custom": !p.builtin,
                }));
                p_total += 1;
            }
        }

        let has_key = !resolve_provider_key(st, &p.id).is_empty();
        let status = cached_statuses.get(&p.id).cloned().unwrap_or_else(|| {
            if matches!(p.id.as_str(), "ollama" | "lmstudio" | "local") {
                "Local".into()
            } else if !p.requires_api_key {
                match p.adapter {
                    AdapterKind::OllamaPull | AdapterKind::KoboldPull => "Managed local".into(),
                    AdapterKind::Vertex | AdapterKind::GoogleTranslate => {
                        "Google credentials file".into()
                    }
                    _ if matches!(p.id.as_str(), "opencode" | "ocz") => {
                        if has_key { "Key set".into() } else { "Free tier".into() }
                    }
                    AdapterKind::Antigravity
                    | AdapterKind::AuthZa
                    | AdapterKind::Ocagy
                    | AdapterKind::AuthArena => glossarion_providers::managed_auth::status_text(p),
                    AdapterKind::AuthClaude | AdapterKind::AuthGpt | AdapterKind::AuthGemVertex => {
                        let signed_in = p
                            .auth
                            .as_ref()
                            .and_then(|a| token_store::load_any_tokens(p, a).ok().flatten())
                            .map(|tokens| {
                                tokens.is_valid(
                                    p.auth
                                        .as_ref()
                                        .map(|a| a.refresh_margin_seconds)
                                        .unwrap_or(0),
                                ) || tokens.refresh_token.is_some()
                            })
                            .unwrap_or(false);
                        if signed_in {
                            "Signed in".into()
                        } else {
                            "Sign in required".into()
                        }
                    }
                    AdapterKind::AuthGem | AdapterKind::SearchGemini => {
                        if authgem_has_session(p) {
                            "Signed in".into()
                        } else {
                            "Sign in required".into()
                        }
                    }
                    AdapterKind::AuthNd => "Browser CAPTCHA".into(),
                    AdapterKind::Opera => "Opera CDP".into(),
                    AdapterKind::AuthDs => {
                        if authds_has_session(p) {
                            "Signed in".into()
                        } else {
                            "Sign in required".into()
                        }
                    }
                    // Works without a login: logged-out chatgpt.com answers guests.
                    AdapterKind::AuthChatGpt => {
                        if authchatgpt_has_login(p) {
                            "Signed in".into()
                        } else {
                            "Guest (logged out)".into()
                        }
                    }
                    AdapterKind::AuthGrok => {
                        if authgrok_has_login(p) {
                            "Signed in".into()
                        } else {
                            "Sign in required".into()
                        }
                    }
                    AdapterKind::AuthNan => {
                        if authnan_has_login(p) {
                            "Signed in".into()
                        } else {
                            "Sign in required".into()
                        }
                    }
                    _ => "No key".into(),
                }
            } else if has_key {
                "Key set".into()
            } else {
                "Needs key".into()
            }
        });

        summaries.push(json!({
            "id": p.id,
            "label": p.name,
            "total": p_total,
            "polled": p_polled,
            "polled_at": cached_provider_ts.get(&p.id).copied(),
            "status": status,
            "requires_api_key": p.requires_api_key,
        }));
    }

    // 3. User custom models
    if let Ok(all) = st.config.get_all() {
        if let Some(arr) = all.get("custom_models").and_then(|v| v.as_array()) {
            for v in arr {
                if let Some(id) = v.as_str() {
                    if seen.insert(id.to_string()) {
                        models.push(json!({
                            "id": id,
                            "provider": "custom",
                            "polled": false,
                            "custom": true,
                        }));
                    }
                }
            }
        }
    }

    // The Model Manager's saved order (custom_model_list), its deletion tombstones
    // (model_manager_removed_models) and "Hide unpolled models", as Glossarion's picker uses them.
    let str_list = |key: &str| -> Option<Vec<String>> {
        st.config.get(key).ok().flatten().and_then(|v| {
            v.as_array().map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .collect()
            })
        })
    };
    let models = apply_model_list_settings(
        models,
        str_list("custom_model_list"),
        &str_list("model_manager_removed_models").unwrap_or_default(),
        st.config.get_bool_any(&["model_manager_hide_unpolled_models"], false),
        &active,
    );

    let (active_provider, needs_key, has_key) = if active.is_empty() {
        (String::new(), false, false)
    } else {
        let reg = st.providers.lock().unwrap();
        let (m, _) = reg.resolve_model(&active);
        let pid = m.id.clone();
        let needs = m.requires_api_key;
        let has = !needs || !resolve_provider_key(st, &pid).is_empty();
        (pid, needs, has)
    };

    json!({
        "active": active,
        "models": models,
        "providers": summaries,
        "polled_total": polled_total,
        "last_poll_ts": cached_last_poll_ts,
        "cache_ttl_secs": ttl_secs,
        "poll_summary": poll_summary.unwrap_or_default(),
        "route": {
            "provider": active_provider,
            "needs_api_key": needs_key,
            "has_key": has_key,
            "needs_google_creds": false,
            "google_creds_text": "",
            "logins": [],
        },
    })
}

async fn list_models(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(build_models_view(&st, None)).into_response()
}

#[derive(Deserialize, Default)]
struct PollBody {
    provider: Option<String>,
    api_key: Option<String>,
}

async fn poll_models(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<PollBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }

    // If caller provided an inline api_key for a specific provider, persist it cleanly.
    if let (Some(pid), Some(key)) = (
        body.provider.as_deref().filter(|s| !s.is_empty()),
        body.api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.starts_with(glossarion_core::config::SECRET_MASK)),
    ) {
        let mut pkeys = st
            .config
            .get_all()
            .ok()
            .and_then(|m| m.get("provider_keys").and_then(|v| v.as_object()).cloned())
            .unwrap_or_default();
        pkeys.insert(pid.to_string(), Value::String(key.to_string()));
        let mut updates = Map::new();
        updates.insert("provider_keys".into(), Value::Object(pkeys));
        // Also populate main api_key if it is currently empty
        if st.config.get_str("api_key").unwrap_or_default().is_empty() {
            updates.insert("api_key".into(), Value::String(key.to_string()));
        }
        let _ = st.config.patch(&updates);
    }

    let only_provider = body.provider.as_deref().filter(|s| !s.is_empty() && *s != "all");
    let targets: Vec<ProviderManifest> = {
        let reg = st.providers.lock().unwrap();
        if let Some(pid) = only_provider {
            reg.get(pid).cloned().into_iter().collect()
        } else {
            reg.list()
                .into_iter()
                .filter(|p| p.enabled && p.poll_models)
                .collect()
        }
    };

    apply_provider_settings(&st);
    let mut join_set = tokio::task::JoinSet::new();
    for manifest in targets {
        let key = resolve_provider_key(&st, &manifest.id);
        if glossarion_providers::managed_auth::handles(&manifest)
            && !glossarion_providers::managed_auth::status(&manifest).0
        {
            st.poll_cache
                .lock()
                .unwrap()
                .statuses
                .insert(manifest.id.clone(), "Sign in required".into());
            continue;
        }
        let public_catalog = matches!(manifest.id.as_str(), "openrouter" | "literouter" | "ollama");
        if manifest.requires_api_key && key.is_empty() && !public_catalog {
            st.poll_cache
                .lock()
                .unwrap()
                .statuses
                .insert(manifest.id.clone(), "Needs API key".into());
            continue;
        }
        if let Some(auth) = manifest.auth.as_ref() {
            let missing_auth = match auth.kind {
                // ChatGPT web works logged out: its model list is read as a guest too.
                AuthKind::Oauth if manifest.adapter == AdapterKind::AuthChatGpt => false,
                AuthKind::Oauth => token_store::load_any_tokens(&manifest, auth)
                    .ok()
                    .flatten()
                    .is_none(),
                AuthKind::GeminiWeb => !authgem_has_session(&manifest),
                AuthKind::DeepseekWeb => !authds_has_session(&manifest),
                AuthKind::NanoKey => !authnan_has_login(&manifest),
                // Grok may also sign in from the Grok CLI's login or the environment.
                _ => false,
            };
            if missing_auth {
                st.poll_cache
                    .lock()
                    .unwrap()
                    .statuses
                    .insert(manifest.id.clone(), "Sign in required".into());
                continue;
            }
        }
        // `groq_base_url` / `fireworks_base_url`: polling honours the Settings override too.
        let base_override = (!manifest.base_url_setting.is_empty())
            .then(|| st.config.get_str(&manifest.base_url_setting))
            .flatten()
            .map(|u| u.trim().to_string())
            .filter(|u| !u.is_empty());
        join_set.spawn(async move {
            let adapter = build_adapter(manifest.clone());
            let res = adapter.list_models(&key, base_override.as_deref()).await;
            (manifest, res)
        });
    }

    let mut results = Vec::new();
    while let Some(joined) = join_set.join_next().await {
        if let Ok(item) = joined {
            results.push(item);
        }
    }
    // A Gemini catalog came back: refresh the thinking levels per model too (Google's models list does
    // not carry them; its thinking docs do). A poll of one provider reads the page once a day.
    let gemini_answered = results.iter().any(|(manifest, res)| {
        matches!(res, Ok(items) if !items.is_empty())
            && matches!(
                manifest.adapter,
                AdapterKind::Gemini | AdapterKind::AuthGem | AdapterKind::AuthGemVertex | AdapterKind::Vertex
            )
    });
    if gemini_answered {
        let new_levels = glossarion_providers::gemini_levels::poll(&st.paths.data_dir, only_provider.is_none()).await;
        if let Some(message) = glossarion_providers::gemini_levels::new_levels_message(&new_levels) {
            st.bus.log_stage("system", "", "models", "info", "gemini_thinking_levels", message, None);
        }
    }

    let mut refreshed = Vec::new();
    let mut errors = Vec::new();
    let mut total_live = 0usize;

    {
        let mut cache = st.poll_cache.lock().unwrap();
        for (manifest, res) in results {
            match res {
                Ok(items) if !items.is_empty() => {
                    let ids: Vec<String> = items.into_iter().map(|m| m.id).collect();
                    let now_ts = Utc::now().timestamp();
                    total_live += ids.len();
                    cache
                        .statuses
                        .insert(manifest.id.clone(), format!("OK ({} live)", ids.len()));
                    cache.models.insert(manifest.id.clone(), ids);
                    cache.provider_poll_ts.insert(manifest.id.clone(), now_ts);
                    cache.last_poll_ts = Some(now_ts as f64);
                    refreshed.push(manifest.name.clone());
                }
                Ok(_) => {
                    cache
                        .statuses
                        .insert(manifest.id.clone(), "0 models".into());
                }
                Err(e) => {
                    let msg = e.to_string();
                    cache.statuses.insert(
                        manifest.id.clone(),
                        format!("Error: {}", msg.chars().take(48).collect::<String>()),
                    );
                    errors.push(format!("{}: {}", manifest.name, msg));
                }
            }
        }
        if !refreshed.is_empty() {
            cache.save(&st.paths.data_dir);
        }
    }

    let summary = if !refreshed.is_empty() {
        format!(
            "Polled {} provider(s) ({} live models): {}",
            refreshed.len(),
            total_live,
            refreshed.join(", ")
        )
    } else if !errors.is_empty() {
        format!("Poll failed — {}", errors[0])
    } else {
        "Add an API key for a provider first, then click Poll Models.".to_string()
    };

    Json(build_models_view(&st, Some(summary))).into_response()
}

// ---------------------------------------------------------------------------
// Subscription / browser auth
// ---------------------------------------------------------------------------
/// Status of a managed (local proxy / CLI) provider, in the shape the Settings screen reads.
fn managed_status_value(manifest: &ProviderManifest) -> Value {
    let (logged_in, account) = glossarion_providers::managed_auth::status(manifest);
    json!({
        "ok": true,
        "provider": manifest.id,
        "kind": "managed",
        "logged_in": logged_in,
        "needs_login": !logged_in,
        "account": account,
        "expires_at": Value::Null,
        "has_refresh_token": false,
        "token_path": "",
    })
}

fn auth_status_value(manifest: &ProviderManifest) -> Value {
    if glossarion_providers::managed_auth::handles(manifest) {
        return managed_status_value(manifest);
    }
    let Some(auth) = manifest.auth.as_ref() else {
        return json!({ "ok": false, "error": "Provider has no auth configuration" });
    };
    let kind = match auth.kind {
        AuthKind::Oauth => "oauth",
        AuthKind::GeminiWeb => "gemini_web",
        AuthKind::OperaCdp => "opera_cdp",
        AuthKind::NvidiaHcaptcha => "nvidia_hcaptcha",
        AuthKind::DeepseekWeb => "deepseek_web",
        AuthKind::GrokDevice => "grok_device",
        AuthKind::NanoKey => "nano_key",
    };
    let token_path = token_store::token_path(manifest, auth)
        .ok()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let tokens = token_store::load_any_tokens(manifest, auth).ok().flatten();

    let (logged_in, needs_login, account, expires_at, has_refresh) = match auth.kind {
        AuthKind::NvidiaHcaptcha => (
            true,
            false,
            Some("Browser CAPTCHA".to_string()),
            None,
            false,
        ),
        AuthKind::GeminiWeb => {
            let signed_in = authgem_has_session(manifest);
            let label = tokens
                .as_ref()
                .and_then(|t| t.account_label())
                .or_else(|| signed_in.then(|| "Google (gemini.google.com)".to_string()));
            (signed_in, !signed_in, label, None, false)
        }
        AuthKind::DeepseekWeb => {
            let signed_in = authds_has_session(manifest);
            (
                signed_in,
                !signed_in,
                signed_in.then(|| "DeepSeek (chat.deepseek.com)".to_string()),
                None,
                false,
            )
        }
        AuthKind::NanoKey => {
            let signed_in = authnan_has_login(manifest);
            (
                signed_in,
                !signed_in,
                tokens.as_ref().and_then(|t| t.account_label()),
                tokens.as_ref().and_then(|t| t.expires_at),
                false,
            )
        }
        _ => {
            let has_refresh = tokens
                .as_ref()
                .and_then(|t| t.refresh_token.as_deref())
                .map(|t| !t.trim().is_empty())
                .unwrap_or(false);
            let valid = tokens
                .as_ref()
                .map(|t| t.is_valid(auth.refresh_margin_seconds))
                .unwrap_or(false);
            (
                valid || has_refresh,
                !(valid || has_refresh),
                tokens.as_ref().and_then(|t| t.account_label()),
                tokens.as_ref().and_then(|t| t.expires_at),
                has_refresh,
            )
        }
    };

    let mut status = json!({
        "ok": true,
        "provider": manifest.id,
        "kind": kind,
        "logged_in": logged_in,
        "needs_login": needs_login,
        "account": account,
        "expires_at": expires_at,
        "has_refresh_token": has_refresh,
        "token_path": token_path,
    });
    // Grok's device login: the code to approve, while one is open.
    if auth.kind == AuthKind::GrokDevice {
        if let Some(state) = authgrok_login_state(manifest) {
            status["pending"] = json!(state.pending);
            status["login_error"] = json!(state.error);
            if state.pending {
                status["user_code"] = json!(state.login.user_code);
                status["verification_uri"] = json!(state.login.verification_uri);
                status["auth_url"] = json!(state.login.open_url);
                status["expires_in"] = json!(state.login.expires_in);
            }
        }
    }
    status
}

async fn get_auth_status(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let manifest = st.providers.lock().unwrap().find_or_numbered(&id);
    match manifest {
        Some(manifest) => {
            let mut status = auth_status_value(&manifest);
            if status["kind"] == "gemini_web" && status["logged_in"] == true {
                let warning = tokio::task::spawn_blocking(move || authgem_logout_warning(&manifest)).await;
                status["logout_warning"] = json!(warning.ok().flatten());
            }
            Json(status).into_response()
        }
        None => err_resp(StatusCode::NOT_FOUND, format!("Unknown provider '{id}'")),
    }
}

async fn start_auth_login(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<Value>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let manifest = st.providers.lock().unwrap().find_or_numbered(&id);
    let Some(manifest) = manifest else {
        return err_resp(StatusCode::NOT_FOUND, format!("Unknown provider '{id}'"));
    };
    apply_provider_settings(&st);
    if glossarion_providers::managed_auth::handles(&manifest) {
        return match glossarion_providers::managed_auth::login(&manifest).await {
            Ok(message) => {
                st.poll_cache.lock().unwrap().statuses.remove(&manifest.id);
                Json(json!({
                    "ok": true,
                    "provider": manifest.id,
                    "message": message,
                    "status": managed_status_value(&manifest),
                }))
                .into_response()
            }
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        };
    }
    let Some(auth) = manifest.auth.as_ref() else {
        return err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Provider has no auth configuration",
        );
    };
    let open_browser = body
        .as_ref()
        .and_then(|Json(v)| v.get("open_browser"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    match auth.kind {
        AuthKind::Oauth => match start_login(&manifest).await {
            Ok(start) => {
                if open_browser {
                    glossarion_providers::auth::oauth::open_url(&start.auth_url);
                }
                Json(json!({
                    "ok": true,
                    "provider": manifest.id,
                    "auth_url": start.auth_url,
                    "manual_url": start.manual_url,
                    "state": start.state,
                    "redirect_uri": start.redirect_uri,
                }))
                .into_response()
            }
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        AuthKind::GeminiWeb => match authgem_login(&manifest).await {
            Ok(message) => {
                st.poll_cache.lock().unwrap().statuses.remove(&manifest.id);
                Json(json!({
                    "ok": true,
                    "provider": manifest.id,
                    "account": message,
                    "message": message,
                    "status": auth_status_value(&manifest),
                }))
                .into_response()
            }
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        AuthKind::OperaCdp => match opera_token_force(&manifest).await {
            Ok(token) => Json(json!({
                "ok": true,
                "provider": manifest.id,
                "token": token,
                "status": auth_status_value(&manifest),
            }))
            .into_response(),
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        AuthKind::NvidiaHcaptcha => Json(json!({
            "ok": true,
            "provider": manifest.id,
            "status": auth_status_value(&manifest),
        }))
        .into_response(),
        // A visible DeepSeek window on the route's own browser profile; returns once signed in.
        AuthKind::DeepseekWeb => match authds_login(&manifest).await {
            Ok(account) => {
                st.poll_cache.lock().unwrap().statuses.remove(&manifest.id);
                Json(json!({
                    "ok": true,
                    "provider": manifest.id,
                    "account": account,
                    "status": auth_status_value(&manifest),
                }))
                .into_response()
            }
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        // xAI device login: the code to approve and the page to open; the approval is polled in
        // the background and the status route shows when it is done.
        AuthKind::GrokDevice => match authgrok_begin_login(&manifest).await {
            Ok(login) => {
                if open_browser {
                    glossarion_providers::auth::oauth::open_url(&login.open_url);
                }
                st.poll_cache.lock().unwrap().statuses.remove(&manifest.id);
                Json(json!({
                    "ok": true,
                    "provider": manifest.id,
                    "auth_url": login.open_url,
                    "manual_url": login.verification_uri,
                    "user_code": login.user_code,
                    "verification_uri": login.verification_uri,
                    "expires_in": login.expires_in,
                    "pending": true,
                }))
                .into_response()
            }
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        AuthKind::NanoKey => match authnan_begin_login(&manifest).await {
            Ok(start) => {
                if open_browser {
                    glossarion_providers::auth::oauth::open_url(&start.auth_url);
                }
                Json(json!({
                    "ok": true,
                    "provider": manifest.id,
                    "auth_url": start.auth_url,
                    "manual_url": start.manual_url,
                    "state": start.state,
                    "redirect_uri": start.redirect_uri,
                }))
                .into_response()
            }
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
    }
}

async fn complete_auth_login(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let manifest = st.providers.lock().unwrap().find_or_numbered(&id);
    let Some(manifest) = manifest else {
        return err_resp(StatusCode::NOT_FOUND, format!("Unknown provider '{id}'"));
    };
    let input = body
        .get("code")
        .or_else(|| body.get("input"))
        .or_else(|| body.get("redirect_url"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if input.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Missing authorization code");
    }
    let completed = match manifest.adapter {
        AdapterKind::AuthNan => authnan_complete(&manifest, input).await,
        AdapterKind::AuthGrok => Err(anyhow::anyhow!(
            "Grok sign-in finishes by itself once you approve the code on accounts.x.ai"
        )),
        AdapterKind::AuthDs => Err(anyhow::anyhow!(
            "DeepSeek sign-in is done in its own browser window"
        )),
        _ => complete_login(&manifest, input).await,
    };
    match completed {
        Ok(tokens) => Json(json!({
            "ok": true,
            "provider": manifest.id,
            "account": tokens.account_label(),
            "expires_at": tokens.expires_at,
            "status": auth_status_value(&manifest),
        }))
        .into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn refresh_auth_login(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let manifest = st.providers.lock().unwrap().find_or_numbered(&id);
    let Some(manifest) = manifest else {
        return err_resp(StatusCode::NOT_FOUND, format!("Unknown provider '{id}'"));
    };
    if glossarion_providers::managed_auth::handles(&manifest) {
        apply_provider_settings(&st);
        st.poll_cache.lock().unwrap().statuses.remove(&manifest.id);
        return Json(json!({
            "ok": true,
            "provider": manifest.id,
            "status": managed_status_value(&manifest),
        }))
        .into_response();
    }
    let Some(auth) = manifest.auth.clone() else {
        return err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Provider has no auth configuration",
        );
    };
    // The ChatGPT web route refreshes the shared authgpt login under authgpt's own lock.
    let mut refresh_manifest = manifest.clone();
    if manifest.adapter == AdapterKind::AuthChatGpt {
        refresh_manifest.id = "authgpt".into();
    }
    match auth.kind {
        AuthKind::Oauth => match refresh_tokens(&refresh_manifest, &auth).await {
            Ok(tokens) => Json(json!({
                "ok": true,
                "provider": manifest.id,
                "account": tokens.account_label(),
                "expires_at": tokens.expires_at,
                "status": auth_status_value(&manifest),
            }))
            .into_response(),
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        AuthKind::GeminiWeb => Json(json!({
            "ok": true,
            "provider": manifest.id,
            "status": auth_status_value(&manifest),
        }))
        .into_response(),
        AuthKind::OperaCdp => match opera_token_force(&manifest).await {
            Ok(_) => Json(json!({
                "ok": true,
                "provider": manifest.id,
                "status": auth_status_value(&manifest),
            }))
            .into_response(),
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        AuthKind::NvidiaHcaptcha => Json(json!({
            "ok": true,
            "provider": manifest.id,
            "status": auth_status_value(&manifest),
        }))
        .into_response(),
        // The DeepSeek session lives in the browser profile and a NanoGPT key has no refresh
        // token: nothing to refresh.
        AuthKind::DeepseekWeb | AuthKind::NanoKey => Json(json!({
            "ok": true,
            "provider": manifest.id,
            "status": auth_status_value(&manifest),
        }))
        .into_response(),
        AuthKind::GrokDevice => match authgrok_refresh(&manifest).await {
            Ok(account) => Json(json!({
                "ok": true,
                "provider": manifest.id,
                "account": account,
                "status": auth_status_value(&manifest),
            }))
            .into_response(),
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
    }
}

async fn logout_auth(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let manifest = st.providers.lock().unwrap().find_or_numbered(&id);
    let Some(manifest) = manifest else {
        return err_resp(StatusCode::NOT_FOUND, format!("Unknown provider '{id}'"));
    };
    if glossarion_providers::managed_auth::handles(&manifest) {
        apply_provider_settings(&st);
        let result = glossarion_providers::managed_auth::logout(&manifest).await;
        st.poll_cache.lock().unwrap().statuses.remove(&manifest.id);
        return match result {
            Ok(message) => Json(json!({
                "ok": true,
                "provider": manifest.id,
                "message": message,
                "status": managed_status_value(&manifest),
            }))
            .into_response(),
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        };
    }
    let Some(auth) = manifest.auth.as_ref() else {
        return err_resp(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Provider has no auth configuration",
        );
    };
    if auth.kind == AuthKind::GeminiWeb {
        let _ = authgem_logout(&manifest).await;
        st.poll_cache.lock().unwrap().statuses.remove(&manifest.id);
        return Json(json!({
            "ok": true,
            "provider": manifest.id,
            "status": auth_status_value(&manifest),
        }))
        .into_response();
    }
    if auth.kind == AuthKind::DeepseekWeb {
        let result = authds_logout(&manifest).await;
        st.poll_cache.lock().unwrap().statuses.remove(&manifest.id);
        return match result {
            Ok(()) => Json(json!({
                "ok": true,
                "provider": manifest.id,
                "status": auth_status_value(&manifest),
            }))
            .into_response(),
            Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        };
    }
    if matches!(auth.kind, AuthKind::GrokDevice | AuthKind::NanoKey) {
        let result = if auth.kind == AuthKind::GrokDevice {
            authgrok_logout(&manifest)
        } else {
            authnan_logout(&manifest)
        };
        st.poll_cache.lock().unwrap().statuses.remove(&manifest.id);
        return match result {
            Ok(_) => Json(json!({
                "ok": true,
                "provider": manifest.id,
                "status": auth_status_value(&manifest),
            }))
            .into_response(),
            Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
    }
    match token_store::token_path(&manifest, auth) {
        Ok(path) => {
            let _ = token_store::remove_tokens(&path);
            Json(json!({
                "ok": true,
                "provider": manifest.id,
                "status": auth_status_value(&manifest),
            }))
            .into_response()
        }
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Library & EPUB Studio
// ---------------------------------------------------------------------------
fn book_to_card(st: &AppState, b: &BookRecord) -> Value {
    let total = b.total_chapters.max(0);
    let completed = b.completed_chapters.max(0).min(total);
    let failed = st.db.book_failed_count(&b.id);
    let pending = (total - completed).max(0);
    let percent = if total > 0 {
        ((completed as f64 / total as f64) * 100.0).round() as i64
    } else {
        0
    };
    let status = if total > 0 && completed >= total {
        "completed"
    } else if b.status == "translating" || completed > 0 || failed > 0 {
        "translating"
    } else {
        "ready"
    };
    let p = Path::new(&b.source_path);
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| b.title.clone());
    let format = p
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_else(|| "epub".into());
    let size = p.metadata().map(|m| m.len()).unwrap_or(0);
    let cover_url = b
        .cover_href
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|href| format!("/api/epub/asset?folder={}&name={}", b.id, href));

    let meta_json: Option<Value> =
        std::fs::read_to_string(Path::new(&b.output_folder).join("metadata.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
    let display_title = meta_json
        .as_ref()
        .and_then(|v| {
            v.get("translated_title")
                .or_else(|| v.get("title"))
                .and_then(|x| x.as_str())
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| b.translated_title.clone().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| b.title.clone());
    let display_author = meta_json
        .as_ref()
        .and_then(|v| v.get("author").and_then(|x| x.as_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| b.author.clone());

    json!({
        "id": b.id,
        "name": name,
        "title": display_title,
        "original_title": b.title,
        "author": display_author,
        "path": b.source_path,
        "source_path": b.source_path,
        "output_folder": b.output_folder,
        "format": format,
        "status": status,
        "is_in_progress": status == "translating",
        "total_chapters": total,
        "completed_chapters": completed,
        "failed_chapters": failed,
        "pending_chapters": pending,
        "percent": percent,
        "size": size,
        "mtime": b.updated_at,
        "target_lang": "EN",
        "cover_url": cover_url,
        "accent": b.accent,
    })
}

fn list_book_cards(st: &AppState) -> Result<Vec<Value>> {
    let books = st.db.list_books()?;
    let mut seen_paths = std::collections::HashSet::new();
    let mut cards = Vec::new();
    for b in books {
        if !b.source_path.is_empty() && !seen_paths.insert(b.source_path.clone()) {
            // Auto-clean duplicate rows created by double drop events
            let _ = st.db.delete_book(&b.id);
            continue;
        }
        cards.push(book_to_card(st, &b));
    }
    Ok(cards)
}

async fn list_library(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    // a source EPUB replaced under the same name: its chapter list follows it before the cards are
    // made (a reload, Ctrl+R, shows the new chapters; translated ones keep their progress)
    let st_bg = st.clone();
    let cards = tokio::task::spawn_blocking(move || {
        if let Ok(books) = st_bg.db.list_books() {
            for b in &books {
                st_bg.jobs.check_book_source_idle(b, glossarion_translator::source_check::Hashing::Quick);
            }
        }
        list_book_cards(&st_bg)
    })
    .await
    .unwrap_or_else(|e| Err(anyhow::anyhow!(e.to_string())));
    match cards {
        Ok(books) => Json(json!({
            "books": books,
            "library_dir": st.paths.library_dir,
        }))
        .into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct UploadedFile {
    name: String,
    data_base64: String,
}

#[derive(Deserialize)]
struct ImportBody {
    #[serde(default)]
    paths: Vec<String>,
    #[serde(default)]
    files: Vec<UploadedFile>,
    #[serde(default)]
    book_id: Option<String>,
}

fn make_chapter_row(
    book_id: String,
    key: String,
    spine_index: i64,
    title: String,
    subtitle: String,
    source_href: String,
    output_file: String,
) -> ChapterProgress {
    ChapterProgress {
        book_id,
        key,
        spine_index,
        title,
        subtitle,
        source_href,
        output_file,
        status: "pending".into(),
        previous_status: String::new(),
        model: String::new(),
        key_identifier: String::new(),
        chunks: 1,
        qa_failed: false,
        qa_issues: Vec::new(),
        qa_issue_previews: Vec::new(),
        content_hash: String::new(),
        refinement_status: String::new(),
        refinement_model: String::new(),
        refined_at: None,
        refinement_error: String::new(),
        unrefined_backup_file: String::new(),
        qa_ignored: false,
    }
}

/// The extensions Glossarion's Select Folder picks up (`browse_folder`).
const FOLDER_IMPORT_EXTENSIONS: &[&str] = &[
    "epub", "zip", "cbz", "pdf", "html", "htm", "xhtml", "txt", "json", "csv", "md", "sdlxliff",
    "png", "jpg", "jpeg", "gif", "bmp", "webp", "exe",
];

/// The supported files of a dropped / picked folder, sorted: its own files, or with `deep_scan` ("include
/// subfolders") every file below it, as Glossarion's Select Folder lists them.
fn folder_import_files(dir: &Path, deep_scan: bool) -> Vec<String> {
    fn supported(p: &Path) -> bool {
        let ext = glossarion_core::book_formats::ext_of(p);
        FOLDER_IMPORT_EXTENSIONS.contains(&ext.as_str())
            || glossarion_core::subtitle_formats::SUBTITLE_EXTENSIONS.contains(&ext.as_str())
            || glossarion_translator::video_job::is_media(p)
    }
    fn walk(dir: &Path, deep: bool, out: &mut Vec<String>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if deep {
                    walk(&p, deep, out);
                }
            } else if p.is_file() && supported(&p) {
                out.push(p.to_string_lossy().into_owned());
            }
        }
    }
    let mut files = Vec::new();
    walk(dir, deep_scan, &mut files);
    files.sort();
    files
}

async fn import_library(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ImportBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let mut imported = Vec::new();
    let mut skipped = Vec::new();
    let mut errors = Vec::new();
    let mut selected_path: Option<String> = None;
    let now = Utc::now().timestamp();

    // A folder brings in its supported files (with its subfolders when `deep_scan` is on).
    let deep_scan = st.config.get_bool_any(&["deep_scan"], false);
    let mut all_paths = Vec::with_capacity(body.paths.len());
    for raw in body.paths {
        let dir = Path::new(&raw);
        if dir.is_dir() {
            let found = folder_import_files(dir, deep_scan);
            if found.is_empty() {
                errors.push(format!("No supported files found in: {raw}"));
            }
            all_paths.extend(found);
        } else {
            all_paths.push(raw);
        }
    }
    // Materialize browser drag-and-drop base64 uploads into `<library_dir>/imports/`
    if !body.files.is_empty() {
        let imports_dir = st.paths.library_dir.join("imports");
        let _ = std::fs::create_dir_all(&imports_dir);
        for f in body.files {
            let safe_name = Path::new(&f.name)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("upload_{now}.epub"));
            match base64::engine::general_purpose::STANDARD.decode(f.data_base64.trim()) {
                Ok(bytes) => {
                    let dest = imports_dir.join(&safe_name);
                    if std::fs::write(&dest, &bytes).is_ok() {
                        all_paths.push(dest.to_string_lossy().into_owned());
                    } else {
                        errors.push(format!("Failed to save uploaded file: {safe_name}"));
                    }
                }
                Err(e) => errors.push(format!("Invalid base64 for {safe_name}: {e}")),
            }
        }
    }

    // Picture files (single image input, PySide6's image job): one file is a book of
    // its own; several picked together are one book named after their folder, as PySide6 runs them
    // into one combined output folder (with an `images/` subfolder for covers and skipped pictures).
    let (media_paths, all_paths): (Vec<String>, Vec<String>) = all_paths.into_iter().partition(|p| {
        let p = Path::new(p);
        p.is_file() && glossarion_translator::image_job::is_image_path(p)
    });
    let media_files: Vec<std::path::PathBuf> = media_paths.iter().map(std::path::PathBuf::from).collect();
    if let Some(plan) = glossarion_translator::image_job::plan_import(&media_files) {
        let source = plan.source.to_string_lossy().into_owned();
        if let Ok(Some(existing)) = st.db.get_book(&source) {
            selected_path = Some(existing.source_path);
            skipped.extend(media_paths.iter().cloned());
        } else {
            let book_id = Uuid::new_v4().to_string();
            let out_folder = extras::output_folder_for(&st, &plan.folder_basis);
            let record = BookRecord {
                id: book_id.clone(),
                title: plan.title.clone(),
                translated_title: None,
                author: String::new(),
                source_path: source.clone(),
                output_folder: out_folder.to_string_lossy().to_string(),
                cover_href: None,
                accent: "#10b981".into(),
                total_chapters: plan.files.len() as i64,
                completed_chapters: 0,
                status: "ready".into(),
                created_at: now,
                updated_at: now,
            };
            match st.db.upsert_book(&record) {
                Ok(_) => {
                    let _ = std::fs::create_dir_all(&out_folder);
                    if plan.files.len() > 1 {
                        let _ = std::fs::create_dir_all(out_folder.join("images"));
                    }
                    for row in glossarion_translator::image_job::chapter_rows(&book_id, &plan.files) {
                        let _ = st.progress.upsert_chapter(&row);
                    }
                    selected_path = Some(source);
                    imported.extend(media_paths.iter().cloned());
                }
                Err(e) => errors.push(e.to_string()),
            }
        }
    }
    for raw_path in all_paths {
        let mut raw_path = raw_path;
        // HTML files, HTML / image ZIP archives and CBZ are wrapped into an EPUB first (as Glossarion
        // does) and then imported like any EPUB; the results stay in the original file's output folder.
        let mut out_override: Option<std::path::PathBuf> = None;
        {
            let orig = std::path::PathBuf::from(&raw_path);
            let orig_ext = glossarion_core::book_formats::ext_of(&orig);
            if orig.is_file() && glossarion_core::book_formats::is_packaged_epub_ext(&orig_ext) {
                let folder = extras::output_folder_for(&st, &orig);
                let epub_out = glossarion_core::book_formats::packaged_epub_path(&orig, &folder);
                if !epub_out.is_file() {
                    let (o, e) = (orig.clone(), epub_out.clone());
                    let packed = tokio::task::spawn_blocking(move || {
                        glossarion_core::book_formats::package_as_epub(&o, &e)
                    })
                    .await;
                    match packed {
                        Ok(Ok(_)) => {}
                        Ok(Err(e)) => {
                            errors.push(format!("{raw_path}: {e}"));
                            continue;
                        }
                        Err(e) => {
                            errors.push(format!("{raw_path}: {e}"));
                            continue;
                        }
                    }
                }
                raw_path = epub_out.to_string_lossy().into_owned();
                out_override = Some(folder);
            }
        }
        let p = Path::new(&raw_path);
        if !p.is_file() {
            errors.push(format!("File not found: {raw_path}"));
            continue;
        }
        let ext = p
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if ext == "epub" {
            if let Ok(Some(existing)) = st.db.get_book(&raw_path) {
                // the file added again (replaced under the same name): every byte is checked and a
                // changed source's chapter list follows it, keeping the translated chapters
                {
                    let (jobs, b) = (st.jobs.clone(), existing.clone());
                    let _ = tokio::task::spawn_blocking(move || {
                        jobs.check_book_source_idle(&b, glossarion_translator::source_check::Hashing::Fresh)
                    })
                    .await;
                }
                selected_path = Some(existing.source_path);
                skipped.push(raw_path);
                continue;
            }
            match inspect_epub(p) {
                Ok(meta) => {
                    let book_id = Uuid::new_v4().to_string();
                    let out_folder = out_override
                        .clone()
                        .unwrap_or_else(|| extras::output_folder_for(&st, p));
                    let record = BookRecord {
                        id: book_id.clone(),
                        title: meta.title.clone(),
                        translated_title: None,
                        author: meta.author.clone(),
                        source_path: raw_path.clone(),
                        output_folder: out_folder.to_string_lossy().to_string(),
                        cover_href: meta.cover_path.clone(),
                        accent: "#8b6df7".into(),
                        total_chapters: meta.spine.len() as i64,
                        completed_chapters: 0,
                        status: "ready".into(),
                        created_at: now,
                        updated_at: now,
                    };
                    if let Err(e) = st.db.upsert_book(&record) {
                        errors.push(e.to_string());
                        continue;
                    }
                    // the source fingerprint the book is checked against before every run
                    // (PySide6's `source_epub_content_fingerprint`)
                    {
                        let (db, rec) = (st.db.clone(), record.clone());
                        let _ = tokio::task::spawn_blocking(move || {
                            glossarion_translator::source_check::record_import_fingerprint(&db, &rec)
                        })
                        .await;
                    }
                    // `retain_source_extension`: outputs keep the source file names
                    let retain_names = st.config.get_bool_any(&["retain_source_extension"], false);
                    // `enable_decimal_chapters` (PySide6 default on): `Chapter_1.5` keeps its number as `Chapter_1_5`
                    let decimal_names = st.config.get_bool_any(&["enable_decimal_chapters"], true);
                    let mut used_names = std::collections::HashSet::new();
                    for ch in &meta.spine {
                        let key = format!("{}", ch.spine_index + 1);
                        let safe_out = retain_names
                            .then(|| glossarion_core::epub::retained_chapter_filename(&ch.href, &mut used_names, decimal_names))
                            .flatten()
                            .unwrap_or_else(|| sanitize_chapter_filename(ch.spine_index, &ch.title));
                        let _ = st.progress.upsert_chapter(&make_chapter_row(
                            book_id.clone(),
                            key,
                            ch.spine_index as i64,
                            format!("Chapter {}", ch.spine_index + 1),
                            ch.href.clone(),
                            ch.full_path.clone(),
                            safe_out,
                        ));
                    }
                    selected_path = Some(raw_path.clone());
                    imported.push(raw_path);
                }
                Err(e) => errors.push(format!("{raw_path}: {e}")),
            }
        } else if glossarion_core::book_formats::is_cue_book_ext(&ext) {
            if let Ok(Some(existing)) = st.db.get_book(&raw_path) {
                selected_path = Some(existing.source_path);
                skipped.push(raw_path);
                continue;
            }
            match glossarion_core::book_formats::cue_batches(p) {
                Ok(batches) => {
                    let book_id = Uuid::new_v4().to_string();
                    let out_folder = extras::output_folder_for(&st, p);
                    let src_cache_dir = out_folder.join(".source_chapters");
                    let _ = std::fs::create_dir_all(&src_cache_dir);
                    let title = p
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "Subtitles".into());
                    let record = BookRecord {
                        id: book_id.clone(),
                        title,
                        translated_title: None,
                        author: String::new(),
                        source_path: raw_path.clone(),
                        output_folder: out_folder.to_string_lossy().to_string(),
                        cover_href: None,
                        accent: "#06b6d4".into(),
                        total_chapters: batches.len() as i64,
                        completed_chapters: 0,
                        status: "ready".into(),
                        created_at: now,
                        updated_at: now,
                    };
                    if let Err(e) = st.db.upsert_book(&record) {
                        errors.push(e.to_string());
                        continue;
                    }
                    for b in &batches {
                        let key = format!("{}", b.index + 1);
                        let src_file = src_cache_dir.join(format!("sub_{:04}.html", b.index + 1));
                        let _ = std::fs::write(&src_file, &b.html);
                        let _ = st.progress.upsert_chapter(&make_chapter_row(
                            book_id.clone(),
                            key,
                            b.index as i64,
                            b.title.clone(),
                            format!("sub_{:04}.html", b.index + 1),
                            src_file.to_string_lossy().to_string(),
                            format!("sub_{:04}.html", b.index + 1),
                        ));
                    }
                    selected_path = Some(raw_path.clone());
                    imported.push(raw_path);
                }
                Err(e) => errors.push(format!("{raw_path}: {e}")),
            }
        } else if glossarion_translator::video_job::is_media(p) {
            // A video or audio file: its subtitles or its speech are translated (`video_job.rs`)
            if let Ok(Some(existing)) = st.db.get_book(&raw_path) {
                selected_path = Some(existing.source_path);
                skipped.push(raw_path);
                continue;
            }
            let out_folder = extras::output_folder_for(&st, p);
            let row = glossarion_translator::video_job::import_row(&Uuid::new_v4().to_string(), p);
            let record = BookRecord {
                id: row.book_id.clone(),
                title: row.title.clone(),
                translated_title: None,
                author: String::new(),
                source_path: raw_path.clone(),
                output_folder: out_folder.to_string_lossy().to_string(),
                cover_href: None,
                accent: "#f59e0b".into(),
                total_chapters: 1,
                completed_chapters: 0,
                status: "ready".into(),
                created_at: now,
                updated_at: now,
            };
            if let Err(e) = st.db.upsert_book(&record) {
                errors.push(e.to_string());
                continue;
            }
            let _ = std::fs::create_dir_all(&out_folder);
            let _ = st.progress.upsert_chapter(&row);
            selected_path = Some(raw_path.clone());
            imported.push(raw_path);
        } else if ext == "pdf" {
            if let Ok(Some(existing)) = st.db.get_book(&raw_path) {
                selected_path = Some(existing.source_path);
                skipped.push(raw_path);
                continue;
            }
            let use_sections = st.config.get_bool_any(&["pdf_use_toc_sections"], true);
            let pdf_path = p.to_path_buf();
            let out_folder = extras::output_folder_for(&st, p);
            // the page images go to <output>/images (pdf_extractor.py); scanned pages and "Page
            // Images" mode are drawn with PDFium when it is installed (Optional downloads)
            let import_opts = glossarion_core::pdf_book::PdfImportOptions {
                images_dir: Some(out_folder.join("images")),
                render_mode: st.config.get_str("pdf_render_mode").unwrap_or_default(),
                renderer: glossarion_translator::pdfium_deps::library_path(&st.paths.data_dir),
                render_scale: glossarion_core::pdf_render::DEFAULT_RENDER_SCALE,
            };
            let extracted = tokio::task::spawn_blocking(move || {
                glossarion_core::book_formats::pdf_chapters_with(&pdf_path, use_sections, &import_opts)
            })
            .await;
            match extracted {
                Ok(Ok((chs, notes))) => {
                    let book_id = Uuid::new_v4().to_string();
                    for note in &notes {
                        st.bus.log_stage(
                            "system",
                            &book_id,
                            "import",
                            "warn",
                            "pdf_import_note",
                            format!("\u{26A0}\u{FE0F} {}: {note}", p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()),
                            None,
                        );
                    }
                    let src_cache_dir = out_folder.join(".source_chapters");
                    let _ = std::fs::create_dir_all(&src_cache_dir);
                    let title = p
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "Untitled".into());
                    let record = BookRecord {
                        id: book_id.clone(),
                        title,
                        translated_title: None,
                        author: String::new(),
                        source_path: raw_path.clone(),
                        output_folder: out_folder.to_string_lossy().to_string(),
                        cover_href: None,
                        accent: "#ef4444".into(),
                        total_chapters: chs.len() as i64,
                        completed_chapters: 0,
                        status: "ready".into(),
                        created_at: now,
                        updated_at: now,
                    };
                    if let Err(e) = st.db.upsert_book(&record) {
                        errors.push(e.to_string());
                        continue;
                    }
                    for (i, (ch_title, ch_html)) in chs.iter().enumerate() {
                        let key = format!("{}", i + 1);
                        let src_file = src_cache_dir.join(format!("ch_{:04}.html", i + 1));
                        let _ = std::fs::write(&src_file, ch_html);
                        let _ = st.progress.upsert_chapter(&make_chapter_row(
                            book_id.clone(),
                            key,
                            i as i64,
                            ch_title.clone(),
                            format!("ch_{:04}.html", i + 1),
                            src_file.to_string_lossy().to_string(),
                            format!("chapter_{:04}.html", i + 1),
                        ));
                    }
                    selected_path = Some(raw_path.clone());
                    imported.push(raw_path);
                }
                Ok(Err(e)) => errors.push(format!("{raw_path}: {e}")),
                Err(e) => errors.push(format!("{raw_path}: {e}")),
            }
        } else if ext == "exe" && glossarion_translator::rpg_progress::is_game_exe(p) {
            // an RPG Maker MV / MZ game: a book whose rows are its data files
            let known = matches!(st.db.get_book(&raw_path), Ok(Some(_)));
            let (jobs, exe) = (st.jobs.clone(), p.to_path_buf());
            match tokio::task::spawn_blocking(move || jobs.open_rpgmaker_game(&exe)).await {
                Ok(Ok(book)) => {
                    selected_path = Some(book.source_path);
                    if known { skipped.push(raw_path) } else { imported.push(raw_path) }
                }
                Ok(Err(e)) => errors.push(format!("{raw_path}: {e}")),
                Err(e) => errors.push(format!("{raw_path}: {e}")),
            }
        } else if matches!(ext.as_str(), "txt" | "md") {
            if let Ok(Some(existing)) = st.db.get_book(&raw_path) {
                selected_path = Some(existing.source_path);
                skipped.push(raw_path);
                continue;
            }
            match glossarion_core::txt::split_text_file(p) {
                Ok(chs) => {
                    let book_id = Uuid::new_v4().to_string();
                    let out_folder = extras::output_folder_for(&st, p);
                    let src_cache_dir = out_folder.join(".source_chapters");
                    let _ = std::fs::create_dir_all(&src_cache_dir);
                    let title = p
                        .file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "Untitled".into());
                    let record = BookRecord {
                        id: book_id.clone(),
                        title,
                        translated_title: None,
                        author: String::new(),
                        source_path: raw_path.clone(),
                        output_folder: out_folder.to_string_lossy().to_string(),
                        cover_href: None,
                        accent: "#10b981".into(),
                        total_chapters: chs.len() as i64,
                        completed_chapters: 0,
                        status: "ready".into(),
                        created_at: now,
                        updated_at: now,
                    };
                    if let Err(e) = st.db.upsert_book(&record) {
                        errors.push(e.to_string());
                        continue;
                    }
                    for ch in &chs {
                        let key = format!("{}", ch.index + 1);
                        let src_file = src_cache_dir.join(format!("ch_{:04}.html", ch.index + 1));
                        let _ = std::fs::write(&src_file, &ch.html);
                        let _ = st.progress.upsert_chapter(&make_chapter_row(
                            book_id.clone(),
                            key,
                            ch.index as i64,
                            ch.title.clone(),
                            format!("ch_{:04}.html", ch.index + 1),
                            src_file.to_string_lossy().to_string(),
                            format!("chapter_{:04}.html", ch.index + 1),
                        ));
                    }
                    selected_path = Some(raw_path.clone());
                    imported.push(raw_path);
                }
                Err(e) => errors.push(format!("{raw_path}: {e}")),
            }
        } else if matches!(ext.as_str(), "csv" | "json") {
            let target_book = body
                .book_id
                .as_deref()
                .and_then(|r| st.db.get_book(r).ok().flatten());
            let target_book_id = target_book
                .as_ref()
                .map(|b| b.id.clone())
                .unwrap_or_else(|| "global".into());
            let target_out_dir = target_book
                .as_ref()
                .map(|b| std::path::PathBuf::from(&b.output_folder));
            let st_bg = st.clone();
            let bid_bg = target_book_id.clone();
            let out_bg = target_out_dir.clone();
            let path_bg = p.to_path_buf();
            let import_res = tokio::task::spawn_blocking(move || -> anyhow::Result<(usize, usize)> {
                let n = st_bg.glossary.import_file(&bid_bg, &path_bg)?;
                if let Some(ref dir) = out_bg {
                    glossarion_core::tracker_files::carry(&path_bg, &dir.join("glossary.csv"));
                    let _ = st_bg.glossary.export_book_files(&bid_bg, dir);
                }
                if n > 0 {
                    record_glossary_history(
                        &st_bg,
                        &bid_bg,
                        out_bg.as_deref(),
                        "manual_import",
                        false,
                        "",
                    );
                }
                let total = st_bg.glossary.list(&bid_bg).map(|v| v.len()).unwrap_or(0);
                Ok((n, total))
            })
            .await;
            match import_res {
                Ok(Ok((n, total))) => {
                    st.bus
                        .emit_glossary_updated("import", &target_book_id, n, 0, total, vec![]);
                    imported.push(raw_path);
                }
                Ok(Err(e)) => errors.push(format!("{raw_path}: {e}")),
                Err(e) => errors.push(format!("{raw_path}: {e}")),
            }
        } else {
            errors.push(format!("Unsupported file type: {raw_path}"));
        }
    }

    Json(json!({
        "imported": imported,
        "skipped": skipped,
        "errors": errors,
        "selected_path": selected_path,
    }))
    .into_response()
}

async fn delete_book(
    State(st): State<AppState>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let _ = st.db.delete_book(&id);
    let books = list_book_cards(&st).unwrap_or_default();
    Json(json!({
        "deleted": id,
        "removed": [id],
        "books": books,
        "library_dir": st.paths.library_dir,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct UpdateSourceBody {
    /// The book's id, source path or output folder.
    #[serde(default)]
    book: String,
    /// The newer EPUB (any name); absent: only the book-side refusals are checked (before the
    /// file picker opens).
    #[serde(default)]
    new_path: Option<String>,
}

/// "🔄 Update EPUB…" (`source_update`): the refusal check (no `new_path`) or the confirmation
/// summary. Nothing changes. A refusal answers 409 with the text to show.
async fn plan_source_update(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<UpdateSourceBody>) -> Response {
    use glossarion_translator::source_update as su;
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book = match st.db.get_book(&body.book) {
        Ok(Some(b)) => b,
        _ => return err_resp(StatusCode::CONFLICT, su::REFUSE_NO_BOOK),
    };
    let jobs = st.jobs.clone();
    let res = tokio::task::spawn_blocking(move || match body.new_path.filter(|p| !p.trim().is_empty()) {
        None => match su::check_refusal(&book.source_path, None, !jobs.is_idle()) {
            Some(msg) => Err(su::UpdateRefused(msg)),
            None => Ok(json!({ "ok": true, "source_path": book.source_path })),
        },
        Some(new_path) => jobs.plan_source_update(&book, &new_path).map(|plan| json!({ "ok": true, "plan": plan })),
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(refused)) => err_resp(StatusCode::CONFLICT, refused.0),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// The Progress Manager's "+ Update EPUB" tab (`source_update::compare_update`): the Current panel
/// alone (no `new_path`) or both panels, their counts and the plan for the picked file. Nothing
/// changes. A refusal answers 409 with the text to show.
async fn compare_source_update(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<UpdateSourceBody>) -> Response {
    use glossarion_translator::source_update as su;
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book = match st.db.get_book(&body.book) {
        Ok(Some(b)) => b,
        _ => return err_resp(StatusCode::CONFLICT, su::REFUSE_NO_BOOK),
    };
    let jobs = st.jobs.clone();
    let res = tokio::task::spawn_blocking(move || {
        let new_path = body.new_path.filter(|p| !p.trim().is_empty());
        jobs.compare_source_update(&book, new_path.as_deref()).map(|comparison| json!({ "ok": true, "comparison": comparison }))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(refused)) => err_resp(StatusCode::CONFLICT, refused.0),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// "🔄 Update EPUB…" after Update in the confirmation: the old source kept as `.bak`, the new file
/// copied in under its name, the chapter rows following it. Answers the result and the new cards.
async fn apply_source_update(State(st): State<AppState>, headers: HeaderMap, Json(body): Json<UpdateSourceBody>) -> Response {
    use glossarion_translator::source_update as su;
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book = match st.db.get_book(&body.book) {
        Ok(Some(b)) => b,
        _ => return err_resp(StatusCode::CONFLICT, su::REFUSE_NO_BOOK),
    };
    let new_path = body.new_path.unwrap_or_default();
    let st_bg = st.clone();
    let res = tokio::task::spawn_blocking(move || {
        st_bg.jobs.apply_source_update(&book, &new_path).map(|result| {
            let books = list_book_cards(&st_bg).unwrap_or_default();
            json!({ "ok": true, "result": result, "books": books, "library_dir": st_bg.paths.library_dir })
        })
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(refused)) => err_resp(StatusCode::CONFLICT, refused.0),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn read_translated_heading_cached(path: &Path) -> Option<String> {
    use std::io::Read as _;
    use std::sync::OnceLock;
    static HEADING_CACHE: OnceLock<Mutex<HashMap<std::path::PathBuf, (u64, Option<String>)>>> =
        OnceLock::new();
    let mtime = std::fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let cache = HEADING_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some((cached_mtime, cached_title)) = guard.get(path) {
            if *cached_mtime == mtime {
                return cached_title.clone();
            }
        }
    }
    let extracted = std::fs::File::open(path).ok().and_then(|f| {
        let mut raw = Vec::with_capacity(4096);
        let _ = f.take(4096).read_to_end(&mut raw);
        let snippet = String::from_utf8_lossy(&raw);
        extract_html_heading(&snippet)
    });
    if let Ok(mut guard) = cache.lock() {
        if guard.len() > 8192 {
            guard.clear();
        }
        guard.insert(path.to_path_buf(), (mtime, extracted.clone()));
    }
    extracted
}

async fn epub_preview(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, q.get("token").map(|s| s.as_str())) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book_ref = q
        .get("book")
        .or_else(|| q.get("folder"))
        .cloned()
        .unwrap_or_default();
    let chapter_idx: usize = q.get("chapter").and_then(|s| s.parse().ok()).unwrap_or(0);
    let source_pref = q.get("source").map(|s| s.as_str()).unwrap_or("translated");
    let book = match st.db.get_book(&book_ref) {
        Ok(Some(b)) => b,
        _ => return err_resp(StatusCode::NOT_FOUND, "Book not found"),
    };

    // a replaced source EPUB (its fingerprint changed): the chapters are read again (not while a
    // job runs), and the spine is cached per source version
    let meta_key = {
        let (jobs, b) = (st.jobs.clone(), book.clone());
        let check = tokio::task::spawn_blocking(move || jobs.check_book_source_for_preview(&b)).await.ok().flatten();
        match check.and_then(|c| c.fingerprint) {
            Some(fp) => format!("{}\u{0}{}", book.source_path, fp.sha256),
            None => book.source_path.clone(),
        }
    };

    let epub_meta = {
        let cached = st
            .epub_meta_cache
            .lock()
            .ok()
            .and_then(|m| m.get(&meta_key).cloned());
        if cached.is_some() {
            cached
        } else {
            let sp = book.source_path.clone();
            let parsed = tokio::task::spawn_blocking(move || inspect_epub(Path::new(&sp)).ok())
                .await
                .ok()
                .flatten();
            if let Some(ref meta) = parsed {
                if let Ok(mut guard) = st.epub_meta_cache.lock() {
                    // one version per book
                    let prefix = format!("{}\u{0}", book.source_path);
                    guard.retain(|k, _| k != &book.source_path && !k.starts_with(&prefix));
                    guard.insert(meta_key.clone(), meta.clone());
                }
            }
            parsed
        }
    };
    let progress_chapters = st
        .progress
        .list_chapters(&book.id)
        .map(|(_, chs)| chs)
        .unwrap_or_default();

    let out_dir = Path::new(&book.output_folder);
    let existing_outputs: std::collections::HashSet<String> = std::fs::read_dir(out_dir)
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter(|e| {
                    e.metadata()
                        .map(|m| m.is_file() && m.len() > 0)
                        .unwrap_or(false)
                })
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    let reader = reader_settings_json(&st.config);
    // "Use the Book's Own Table of Contents": the chapter list shows the book's TOC labels.
    let native_toc = reader["native_toc"].as_bool().unwrap_or(false);
    // Book Details' special files (`library_core._is_configured_special_file`): the configured special
    // names, except numbered ones while "Translate All Numbered HTML" is on; shown with "Show special
    // files" (`epub_details_show_special_files`) or "Translate Special Files".
    let special_rule = glossarion_translator::chapter_rules::SpecialFileRule::load(&st.config);
    let show_special_files =
        st.config.get_bool_any(&["epub_details_show_special_files"], false) || special_rule.translate_special;
    let is_special_file = |href: &str| -> bool {
        let base = href.replace('\\', "/");
        let base = base.rsplit('/').next().unwrap_or("").to_string();
        let numbered = base.rsplit_once('.').map(|(s, _)| s).unwrap_or(base.as_str()).chars().any(|c| c.is_ascii_digit());
        special_rule.is_special(&base) && !(special_rule.translate_all_numbered && numbered)
    };
    let mut chapters_json = Vec::new();
    let mut active_html = String::new();
    let mut active_source_mode = "original";
    let mut active_has_translation = false;

    if !progress_chapters.is_empty() {
        // cached titles moved to this book's chapter numbers (never taken by position alone)
        let cached_headers: HashMap<String, String> = if source_pref != "original" {
            let (sp, od, rows) = (book.source_path.clone(), out_dir.to_path_buf(), progress_chapters.clone());
            tokio::task::spawn_blocking(move || {
                let spine = glossarion_translator::headers::spine_header_infos(Path::new(&sp), &od, &rows, false);
                glossarion_translator::headers::load_compile_headers(&od, &spine)
            })
            .await
            .unwrap_or_default()
        } else {
            HashMap::new()
        };
        for (idx, ch) in progress_chapters.iter().enumerate() {
            let trans_path = out_dir.join(&ch.output_file);
            let has_trans = existing_outputs.contains(&ch.output_file);
            let epub_title = epub_meta
                .as_ref()
                .and_then(|m| m.spine.get(idx))
                .map(|s| s.title.as_str())
                .unwrap_or("");
            let base_title = if !epub_title.is_empty()
                && !is_generic_chapter_stem(epub_title, &ch.source_href, &ch.key)
                && is_generic_chapter_stem(&ch.title, &ch.source_href, &ch.key)
            {
                epub_title.to_string()
            } else {
                ch.title.clone()
            };
            let display_title = if native_toc && !epub_title.trim().is_empty() {
                epub_title.to_string()
            } else if source_pref != "original" {
                cached_headers
                    .get(&ch.key)
                    .cloned()
                    .or_else(|| {
                        if has_trans {
                            read_translated_heading_cached(&trans_path)
                        } else {
                            None
                        }
                    })
                    .unwrap_or(base_title)
            } else {
                base_title
            };
            chapters_json.push(json!({
                "index": idx,
                "key": ch.key,
                "spine_index": ch.spine_index,
                "name": if ch.subtitle.is_empty() { &ch.output_file } else { &ch.subtitle },
                "title": display_title,
                "translated": has_trans,
                "status": ch.display_status(),
                "special": is_special_file(&ch.source_href),
            }));

            if idx == chapter_idx {
                active_has_translation = has_trans;
                if source_pref != "original" && has_trans {
                    if let Ok(t) = std::fs::read_to_string(&trans_path) {
                        active_html = t;
                        active_source_mode = "translated";
                    }
                }
                if active_html.is_empty() {
                    let direct = Path::new(&ch.source_href);
                    if direct.is_file() {
                        active_html = std::fs::read_to_string(direct).unwrap_or_default();
                    } else if let Ok(h) =
                        read_epub_chapter_html(Path::new(&book.source_path), &ch.source_href)
                    {
                        active_html = h;
                    } else if let Some(sp) = epub_meta.as_ref().and_then(|m| m.spine.get(idx)) {
                        active_html =
                            read_epub_chapter_html(Path::new(&book.source_path), &sp.full_path)
                                .unwrap_or_default();
                    }
                    active_source_mode = "original";
                }
            }
        }
    } else if let Some(ref meta) = epub_meta {
        for (idx, sp) in meta.spine.iter().enumerate() {
            chapters_json.push(json!({
                "index": idx,
                "spine_index": sp.spine_index,
                "name": sp.href,
                "title": sp.title,
                "translated": false,
                "status": "pending",
                "special": is_special_file(&sp.href),
            }));
        }
        active_html = meta
            .spine
            .get(chapter_idx)
            .and_then(|sp| read_epub_chapter_html(Path::new(&book.source_path), &sp.full_path).ok())
            .unwrap_or_default();
    }

    let illustrations = epub_meta
        .as_ref()
        .map(|m| m.illustrations.clone())
        .unwrap_or_default();

    Json(json!({
        "book_id": book.id,
        "folder": book.output_folder,
        "title": book.translated_title.unwrap_or(book.title),
        "chapters": chapters_json,
        "show_special_files": show_special_files,
        "illustrations": illustrations,
        "html": active_html,
        "source_mode": active_source_mode,
        "has_translation": active_has_translation,
        "reader": reader,
        "valid": true,
    }))
    .into_response()
}

/// The EPUB reader's saved look (Glossarion's reader: `epub_reader_font_size` in pt,
/// `epub_reader_line_spacing`, `epub_reader_theme` = index into its six colour themes,
/// `epub_reader_layout`, `epub_reader_native_toc`).
pub fn reader_settings_json(cfg: &ConfigStore) -> Value {
    // (name, background, text, heading, link): `epub_library._READER_THEMES`
    const THEMES: [(&str, &str, &str, &str, &str); 6] = [
        ("Dark", "#1e1e1e", "#d4d4d4", "#c8c8f0", "#6c9bd2"),
        ("Light", "#faf9f6", "#2c2c2c", "#333333", "#1a73e8"),
        ("Sepia", "#f4ecd8", "#5b4636", "#3e2c1c", "#8b5e3c"),
        ("Midnight", "#0d1117", "#c9d1d9", "#58a6ff", "#58a6ff"),
        ("Forest", "#1a2e1a", "#c8d8c8", "#7ec87e", "#5dbd5d"),
        ("Rose", "#2e1a2e", "#e0c8e0", "#d89ad8", "#c074c0"),
    ];
    let s = glossarion_translator::tsettings::Settings::new(cfg);
    let theme_index = s.int("epub_reader_theme", 0);
    let theme_index = if (0..THEMES.len() as i64).contains(&theme_index) { theme_index as usize } else { 0 };
    let (name, bg, fg, heading, link) = THEMES[theme_index];
    let layout = s.string("epub_reader_layout", "single_page");
    let layout = if matches!(layout.as_str(), "scroll" | "single_page" | "double_page" | "all_scroll") {
        layout
    } else {
        "single_page".to_string()
    };
    json!({
        "font_size_pt": s.int("epub_reader_font_size", 12).clamp(8, 32),
        "line_spacing": s.float("epub_reader_line_spacing", 1.6).clamp(1.0, 3.0),
        "theme": { "index": theme_index, "name": name, "bg": bg, "fg": fg, "heading": heading, "link": link },
        "layout": layout,
        "native_toc": s.boolean("epub_reader_native_toc", false),
    })
}

async fn epub_asset(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, q.get("token").map(|s| s.as_str())) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book_ref = q
        .get("book")
        .or_else(|| q.get("folder"))
        .cloned()
        .unwrap_or_default();
    let name = q.get("name").cloned().unwrap_or_default();
    let Some(rel_name) = safe_relative_asset_path(&name) else {
        return err_resp(StatusCode::BAD_REQUEST, "Invalid asset name");
    };
    let book = match st.db.get_book(&book_ref) {
        Ok(Some(b)) => b,
        _ => return err_resp(StatusCode::NOT_FOUND, "Book not found"),
    };
    let lc = name.to_ascii_lowercase();
    let mime = if lc.ends_with(".png") {
        "image/png"
    } else if lc.ends_with(".webp") {
        "image/webp"
    } else if lc.ends_with(".svg") {
        "image/svg+xml"
    } else if lc.ends_with(".gif") {
        "image/gif"
    } else {
        "image/jpeg"
    };

    // Check output folder assets first, then fall back to source EPUB archive
    let out_dir = Path::new(&book.output_folder);
    let base = rel_name
        .file_name()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| rel_name.clone());
    for candidate in [
        out_dir.join("assets").join(&base),
        out_dir.join(&rel_name),
        out_dir.join(&base),
    ] {
        if candidate.is_file() {
            if let Ok(bytes) = std::fs::read(&candidate) {
                return ([(header::CONTENT_TYPE, mime)], bytes).into_response();
            }
        }
    }

    match read_epub_entry_bytes(Path::new(&book.source_path), &name) {
        Ok(bytes) => ([(header::CONTENT_TYPE, mime)], bytes).into_response(),
        // a picture a replaced source EPUB dropped, kept for the translated pages that link to it
        Err(e) => match glossarion_qa::kept_images::find_kept(out_dir, &name).and_then(|p| std::fs::read(p).ok()) {
            Some(bytes) => ([(header::CONTENT_TYPE, mime)], bytes).into_response(),
            None => err_resp(StatusCode::NOT_FOUND, e.to_string()),
        },
    }
}

// ---------------------------------------------------------------------------
// Glossary (Unified Contract: resolves book_id/source_path/output_folder + returns id & ref)
// ---------------------------------------------------------------------------
pub(crate) fn resolve_glossary_target(
    st: &AppState,
    raw_ref: &str,
) -> (String, String, Option<std::path::PathBuf>) {
    let trimmed = raw_ref.trim();
    if !trimmed.is_empty() && trimmed != "global" {
        if let Ok(Some(b)) = st.db.get_book(trimmed) {
            let name = b
                .translated_title
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| b.title.clone());
            return (b.id, name, Some(std::path::PathBuf::from(b.output_folder)));
        }
    }
    ("global".to_string(), "Global Glossary".to_string(), None)
}

fn format_glossary_row(t: &GlossaryTerm) -> Value {
    json!({
        "id": t.id,
        "ref": t.id.to_string(),
        "book_id": t.book_id,
        "source": t.source,
        "translation": t.translation,
        "category": t.category,
        "gender": t.gender,
        "aliases": t.aliases,
        "note": t.note,
        "auto_inject": t.auto_inject,
        "count": t.occurrences,
        "occurrences": t.occurrences,
        "first_chapter": t.first_chapter,
        "extra": t.extra,
    })
}

pub(crate) fn glossary_file_path_for(
    st: &AppState,
    book_id: &str,
    out_dir: Option<&Path>,
) -> std::path::PathBuf {
    if let Some(dir) = out_dir {
        dir.join("glossary.csv")
    } else {
        st.paths
            .data_dir
            .join(format!("glossary_{}.csv", book_id.replace(['/', '\\'], "_")))
    }
}

pub(crate) fn record_glossary_history(
    st: &AppState,
    book_id: &str,
    out_dir: Option<&Path>,
    operation: &str,
    force: bool,
    note: &str,
) {
    let gpath = glossary_file_path_for(st, book_id, out_dir);
    if let Ok(terms) = st.glossary.list(book_id) {
        let _ = glossary_history::record(&gpath, operation, &terms, &st.config, force, note);
    }
}

pub(crate) fn build_glossary_view(st: &AppState, book_id: &str, display_name: &str) -> Result<Value> {
    let rows = st.glossary.list(book_id)?;
    let duplicates = st.glossary.count_duplicates(book_id).unwrap_or(0);
    let extracted_chapters = st
        .glossary
        .completed_extraction_keys(book_id)
        .map(|s| s.len())
        .unwrap_or(0);
    let mut cats: Vec<String> = rows.iter().map(|r| r.category.clone()).collect();
    cats.sort();
    cats.dedup();
    let refinement_progress = st
        .glossary
        .list_refinement_progress(book_id)
        .unwrap_or_default();
    let json_rows: Vec<Value> = rows.iter().map(format_glossary_row).collect();
    Ok(json!({
        "book_id": book_id,
        "path": book_id,
        "name": display_name,
        "format": "sqlite",
        "duplicates": duplicates,
        "terms": rows.len(),
        "extracted_chapters": extracted_chapters,
        "categories": cats,
        "refinement_progress": refinement_progress,
        // The custom columns the editor shows (description is the note column).
        "custom_fields": glossarion_core::glossary_output::persisted_custom_fields(&st.config),
        "rows": json_rows,
    }))
}

async fn get_glossary(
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
    let (book_id, name, _) = resolve_glossary_target(&st, raw_ref);
    match build_glossary_view(&st, &book_id, &name) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct AddGlossaryBody {
    #[serde(default)]
    book_id: String,
    #[serde(default)]
    path: String,
    entry: NewGlossaryTerm,
}

async fn add_glossary_entry(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<AddGlossaryBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = if !body.book_id.is_empty() {
        &body.book_id
    } else {
        &body.path
    };
    let (book_id, name, out_dir) = resolve_glossary_target(&st, raw_ref);
    match st.glossary.add(&book_id, &body.entry) {
        Ok(id) => {
            if let Some(ref dir) = out_dir {
                let _ = st.glossary.save_edited_files(&book_id, dir);
            }
            record_glossary_history(&st, &book_id, out_dir.as_deref(), "editor_save", false, "");
            let total = st.glossary.list(&book_id).map(|v| v.len()).unwrap_or(0);
            st.bus
                .emit_glossary_updated("manual", &book_id, 1, 0, total, vec![]);
            let mut view = build_glossary_view(&st, &book_id, &name).unwrap_or_else(|_| json!({}));
            if let Some(obj) = view.as_object_mut() {
                obj.insert("id".into(), json!(id));
                obj.insert("ref".into(), json!(id.to_string()));
            }
            Json(view).into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

#[derive(Deserialize)]
struct PatchGlossaryBody {
    #[serde(default)]
    book_id: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    id: Option<i64>,
    #[serde(default, rename = "ref")]
    ref_id: Option<Value>,
    fields: Map<String, Value>,
}

fn parse_entry_id(id: Option<i64>, ref_id: Option<&Value>) -> Option<i64> {
    id.or_else(|| {
        ref_id.and_then(|v| {
            v.as_i64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
        })
    })
}

async fn patch_glossary_entry(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<PatchGlossaryBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let Some(entry_id) = parse_entry_id(body.id, body.ref_id.as_ref()) else {
        return err_resp(StatusCode::BAD_REQUEST, "Missing glossary entry id/ref");
    };
    let raw_ref = if !body.book_id.is_empty() {
        &body.book_id
    } else {
        &body.path
    };
    let (book_id, name, out_dir) = resolve_glossary_target(&st, raw_ref);
    let before = st
        .glossary
        .list(&book_id)
        .ok()
        .and_then(|terms| terms.into_iter().find(|t| t.id == entry_id));
    match st.glossary.update(entry_id, &body.fields) {
        Ok(()) => {
            if let Some(ref dir) = out_dir {
                if let Some(before) = before.as_ref().filter(|_| body.fields.contains_key("gender")) {
                    relations_view::gender_edited(&st, &book_id, dir, before);
                }
                let _ = st.glossary.save_edited_files(&book_id, dir);
                // "Update output files on save": the changed translated name in the book's files too
                let new_translation = body.fields.get("translation").and_then(|v| v.as_str());
                if let (Some(old), Some(new)) = (before.map(|t| t.translation), new_translation) {
                    if glossarion_core::glossary_output::update_html_on_save(&st.config) {
                        let (files, repl) = glossarion_core::glossary_output::update_output_files(
                            dir,
                            &[(old.trim().to_string(), new.trim().to_string())],
                        );
                        if files > 0 {
                            tracing::info!(
                                "Updated {files} files with translated-name changes ({repl} replacements)."
                            );
                        }
                    }
                }
            }
            record_glossary_history(&st, &book_id, out_dir.as_deref(), "editor_save", false, "");
            let total = st.glossary.list(&book_id).map(|v| v.len()).unwrap_or(0);
            st.bus
                .emit_glossary_updated("manual", &book_id, 0, 1, total, vec![]);
            match build_glossary_view(&st, &book_id, &name) {
                Ok(v) => Json(v).into_response(),
                Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            }
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

#[derive(Deserialize)]
struct DeleteGlossaryBody {
    #[serde(default)]
    book_id: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    ids: Vec<i64>,
    #[serde(default)]
    refs: Vec<Value>,
}

async fn delete_glossary_entries(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<DeleteGlossaryBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = if !body.book_id.is_empty() {
        &body.book_id
    } else {
        &body.path
    };
    let (book_id, name, out_dir) = resolve_glossary_target(&st, raw_ref);
    let mut all_ids = body.ids;
    for r in &body.refs {
        if let Some(parsed) = parse_entry_id(None, Some(r)) {
            all_ids.push(parsed);
        }
    }
    if let Some(ref dir) = out_dir {
        if !all_ids.is_empty() {
            let op = format!("before_delete_{}", all_ids.len());
            let _ = glossarion_core::glossary::auto_backup_glossary_file(&st.glossary, &book_id, dir, &op);
        }
    }
    let _ = st.glossary.delete_many(&all_ids);
    let remaining = st.glossary.list(&book_id).map(|v| v.len()).unwrap_or(0);
    if remaining == 0 {
        // When the last entry is deleted, reset extraction checkpoints & remove empty files
        // so the next extraction restarts cleanly from Chapter 1 (matching Legacy).
        let _ = st
            .glossary
            .clear_book_glossary(&book_id, out_dir.as_deref(), false);
    } else if let Some(ref dir) = out_dir {
        let _ = st.glossary.save_edited_files(&book_id, dir);
    }
    record_glossary_history(&st, &book_id, out_dir.as_deref(), "editor_save", false, "");
    st.bus
        .emit_glossary_updated("manual", &book_id, 0, 0, remaining, vec![]);
    match build_glossary_view(&st, &book_id, &name) {
        Ok(v) => Json(v).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct ReplaceGlossaryBody {
    #[serde(default)]
    book_id: String,
    #[serde(default)]
    path: String,
    find: String,
    #[serde(default)]
    replace: String,
    #[serde(default = "default_replace_field")]
    field: String,
    #[serde(default)]
    is_regex: bool,
    #[serde(default)]
    case_sensitive: bool,
}

fn default_replace_field() -> String {
    "translation".into()
}

async fn replace_glossary_entries(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ReplaceGlossaryBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = if !body.book_id.is_empty() {
        &body.book_id
    } else {
        &body.path
    };
    let (book_id, name, out_dir) = resolve_glossary_target(&st, raw_ref);
    if let Some(ref dir) = out_dir {
        let _ = glossarion_core::glossary::auto_backup_glossary_file(&st.glossary, &book_id, dir, "before_save");
    }
    match st.glossary.bulk_replace(
        &book_id,
        &body.find,
        &body.replace,
        &body.field,
        body.is_regex,
        body.case_sensitive,
    ) {
        Ok(replaced) => {
            if let Some(ref dir) = out_dir {
                let _ = st.glossary.save_edited_files(&book_id, dir);
            }
            if replaced > 0 {
                record_glossary_history(&st, &book_id, out_dir.as_deref(), "editor_save", false, "");
            }
            let total = st.glossary.list(&book_id).map(|v| v.len()).unwrap_or(0);
            st.bus
                .emit_glossary_updated("manual_replace", &book_id, 0, replaced, total, vec![]);
            let mut view = build_glossary_view(&st, &book_id, &name).unwrap_or_else(|_| json!({}));
            if let Some(obj) = view.as_object_mut() {
                obj.insert("replaced".into(), json!(replaced));
            }
            Json(view).into_response()
        }
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

#[derive(Deserialize)]
struct ResetGlossaryBody {
    #[serde(default)]
    book_id: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    progress_only: bool,
}

async fn reset_glossary(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ResetGlossaryBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = if !body.book_id.is_empty() {
        &body.book_id
    } else {
        &body.path
    };
    let (book_id, name, out_dir) = resolve_glossary_target(&st, raw_ref);
    if let (Some(dir), false) = (out_dir.as_deref(), body.progress_only) {
        let _ = glossarion_core::glossary::auto_backup_glossary_file(&st.glossary, &book_id, dir, "before_clean");
    }
    match st
        .glossary
        .clear_book_glossary(&book_id, out_dir.as_deref(), body.progress_only)
    {
        Ok((removed_terms, removed_progress)) => {
            if !body.progress_only {
                // the names it tracked go with it (PySide6's Delete Glossary)
                if let Some(dir) = out_dir.as_deref() {
                    glossarion_core::tracker_files::remove(&dir.join("glossary.csv"));
                }
                record_glossary_history(&st, &book_id, out_dir.as_deref(), "editor_save", false, "reset");
            }
            let total = st.glossary.list(&book_id).map(|v| v.len()).unwrap_or(0);
            st.bus
                .emit_glossary_updated("manual_reset", &book_id, 0, 0, total, vec![]);
            let mut view = build_glossary_view(&st, &book_id, &name).unwrap_or_else(|_| json!({}));
            if let Some(obj) = view.as_object_mut() {
                obj.insert("removed_terms".into(), json!(removed_terms));
                obj.insert("removed_progress".into(), json!(removed_progress));
            }
            Json(view).into_response()
        }
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct DedupeBody {
    #[serde(default)]
    book_id: String,
    #[serde(default)]
    path: String,
}

async fn deduplicate_glossary(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<DedupeBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let raw_ref = if !body.book_id.is_empty() {
        &body.book_id
    } else {
        &body.path
    };
    let (book_id, name, out_dir) = resolve_glossary_target(&st, raw_ref);
    if let Some(ref dir) = out_dir {
        let _ = glossarion_core::glossary::auto_backup_glossary_file(&st.glossary, &book_id, dir, "before_remove_dupes");
    }
    // Remove Duplicates is a dedup pass of the diff history (the file as it was is recorded first)
    let gpath = glossary_file_path_for(&st, &book_id, out_dir.as_deref());
    if glossary_history::is_enabled(&st.config) {
        let terms = st.glossary.list(&book_id).unwrap_or_default();
        let _ = glossary_history::catch_up(&gpath, &terms, &st.config, "outside");
    }
    let info = glossary_history::PassInfo::dedup("dedup_editor", "Glossary Editor – Remove Duplicates");
    let removed = match glossarion_translator::glossary_engine::merge_and_record(
        &st.glossary,
        &gpath,
        &book_id,
        &[],
        Default::default(),
        Some(&info),
        None,
    ) {
        Ok(report) => report.removed,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    if let Some(dir) = out_dir.as_ref().filter(|_| removed > 0) {
        let _ = st.glossary.save_edited_files(&book_id, dir);
    }
    if removed > 0 {
        record_glossary_history(&st, &book_id, out_dir.as_deref(), "editor_save", false, "deduplicate");
    }
    let total = st.glossary.list(&book_id).map(|v| v.len()).unwrap_or(0);
    st.bus
        .emit_glossary_updated("manual", &book_id, 0, removed, total, vec![]);
    let mut view = build_glossary_view(&st, &book_id, &name).unwrap_or_else(|_| json!({}));
    if let Some(obj) = view.as_object_mut() {
        obj.insert("removed".into(), json!(removed));
    }
    Json(view).into_response()
}

// ---------------------------------------------------------------------------
// Progress
// ---------------------------------------------------------------------------
/// The chunk rows under a game file that is sent in several requests (none for a file sent whole,
/// as for a chapter: `1/1` is the file itself).
fn game_chunk_rows(st: &AppState, book_id: &str, chapter_key: &str) -> Vec<Value> {
    let chunks = st.progress.list_chapter_chunks(book_id, chapter_key).unwrap_or_default();
    if chunks.len() < 2 {
        return Vec::new();
    }
    chunks
        .iter()
        .map(|c| {
            json!({
                "key": glossarion_translator::rpg_progress::chunk_row_key(chapter_key, c.chunk_index),
                "number": c.chunk_index + 1,
                "total": c.total_chunks,
                "status": c.status,
                "model": c.model_name,
            })
        })
        .collect()
}

fn attach_metadata_progress_row(
    book: &glossarion_core::db::BookRecord,
    mut summary: glossarion_core::progress::ProgressSummary,
    chapters: Vec<glossarion_core::progress::ChapterProgress>,
) -> (glossarion_core::progress::ProgressSummary, Vec<Value>) {
    let meta_path = Path::new(&book.output_folder).join("metadata.json");
    let meta_exists = meta_path.is_file();
    let meta_model = if meta_exists {
        std::fs::read_to_string(&meta_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(String::from))
            .unwrap_or_default()
    } else {
        String::new()
    };
    summary.total += 1;
    if meta_exists {
        summary.completed += 1;
    } else {
        summary.pending += 1;
    }
    let mut rows: Vec<Value> = Vec::with_capacity(chapters.len() + 1);
    rows.push(json!({
        "key": "metadata.json",
        "spine_index": -1,
        "title": "Book Metadata & Title",
        "subtitle": "metadata.json",
        "source_href": "",
        "output_file": "metadata.json",
        "status": if meta_exists { "completed" } else { "pending" },
        "model": meta_model,
        "chunks": 1,
        "qa_failed": false,
        "qa_issues": [],
    }));
    for ch in chapters {
        if let Ok(v) = serde_json::to_value(ch) {
            rows.push(v);
        }
    }
    (summary, rows)
}

#[derive(Serialize)]
struct ProgressChapterRow<'a> {
    key: &'a str,
    spine_index: i64,
    title: &'a str,
    subtitle: &'a str,
    source_href: &'a str,
    output_file: &'a str,
    status: &'a str,
    model: &'a str,
    chunks: i64,
    qa_failed: bool,
    qa_issues: &'a [String],
    /// An ignored QA failure (status stays `qa_failed`; treated as completed).
    qa_ignored: bool,
    refinement_status: &'a str,
    refinement_model: &'a str,
    refined_at: Option<i64>,
    refinement_error: &'a str,
    glossary_extracted: bool,
    glossary_terms: usize,
    glossary_model: &'a str,
    /// The chunk rows below an RPG Maker game file.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    chunk_rows: Vec<Value>,
}

#[derive(Serialize)]
struct ProgressSummaryOut {
    total: usize,
    completed: usize,
    failed: usize,
    in_progress: usize,
    pending: usize,
    qa_failed: usize,
    qa_ignored: usize,
    refined: usize,
    glossary_extracted: usize,
}

async fn get_progress(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book_ref = q
        .get("book")
        .or_else(|| q.get("folder"))
        .cloned()
        .unwrap_or_default();
    let st_bg = st.clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<Option<Value>> {
        let Some(book) = st_bg.db.get_book(&book_ref)? else {
            return Ok(None);
        };
        // a replaced source EPUB: the chapter list follows its spine (not while a job runs)
        st_bg.jobs.check_book_source_idle(&book, glossarion_translator::source_check::Hashing::Cached);
        let is_game = glossarion_translator::rpg_progress::is_game_book(&book);
        let (mut summary, chapters) = st_bg.progress.list_chapters(&book.id)?;
        let g_prog = st_bg
            .glossary
            .list_extraction_progress(&book.id)
            .unwrap_or_default();
        let glossary_extracted_total =
            g_prog.values().filter(|(s, _, _)| s == "completed").count();
        let refined_total = chapters
            .iter()
            .filter(|c| c.refinement_status == "refined")
            .count();

        let meta_path = Path::new(&book.output_folder).join("metadata.json");
        let meta_exists = meta_path.is_file();
        let meta_model = if meta_exists {
            std::fs::read_to_string(&meta_path)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(String::from))
                .unwrap_or_default()
        } else {
            String::new()
        };
        // (a game has no book metadata: its rows are its files)
        if !is_game {
            summary.total += 1;
            if meta_exists {
                summary.completed += 1;
            } else {
                summary.pending += 1;
            }
        }

        let empty_issues: [String; 0] = [];
        let mut rows = Vec::with_capacity(chapters.len() + 1);
        let (meta_g_ext, meta_g_cnt, meta_g_model) = g_prog
            .get("metadata.json")
            .map(|(s, c, m)| (s == "completed", *c, m.as_str()))
            .unwrap_or((false, 0, ""));
        let metadata_row = ProgressChapterRow {
            key: "metadata.json",
            spine_index: -1,
            title: "Book Metadata & Title",
            subtitle: "metadata.json",
            source_href: "",
            output_file: "metadata.json",
            status: if meta_exists { "completed" } else { "pending" },
            model: if meta_exists { meta_model.as_str() } else { "" },
            chunks: 1,
            qa_failed: false,
            qa_issues: &empty_issues,
            qa_ignored: false,
            refinement_status: "",
            refinement_model: "",
            refined_at: None,
            refinement_error: "",
            glossary_extracted: meta_g_ext,
            glossary_terms: meta_g_cnt,
            glossary_model: meta_g_model,
            chunk_rows: Vec::new(),
        };
        if !is_game {
            rows.push(metadata_row);
        }

        for ch in &chapters {
            let (g_ext, g_cnt, g_model) = g_prog
                .get(&ch.key)
                .map(|(s, c, m)| (s == "completed", *c, m.as_str()))
                .unwrap_or((false, 0, ""));
            rows.push(ProgressChapterRow {
                key: &ch.key,
                spine_index: ch.spine_index,
                title: &ch.title,
                subtitle: &ch.subtitle,
                source_href: &ch.source_href,
                output_file: &ch.output_file,
                // copied pages (completed_empty / completed_image_only) show as Completed, an
                // image-only copy with COPIED (PySide6 `_progress_display_status` / model column)
                status: ch.display_status(),
                model: ch.display_model(),
                chunks: ch.chunks,
                qa_failed: ch.qa_failed,
                qa_issues: &ch.qa_issues,
                qa_ignored: ch.is_qa_ignored(),
                refinement_status: &ch.refinement_status,
                refinement_model: &ch.refinement_model,
                refined_at: ch.refined_at,
                refinement_error: &ch.refinement_error,
                glossary_extracted: g_ext,
                glossary_terms: g_cnt,
                glossary_model: g_model,
                chunk_rows: if is_game { game_chunk_rows(&st_bg, &book.id, &ch.key) } else { Vec::new() },
            });
        }

        let summary_out = ProgressSummaryOut {
            total: summary.total,
            completed: summary.completed,
            failed: summary.failed,
            in_progress: summary.in_progress,
            pending: summary.pending,
            qa_failed: summary.qa_failed,
            qa_ignored: summary.qa_ignored,
            refined: refined_total,
            glossary_extracted: glossary_extracted_total,
        };
        Ok(Some(json!({
            "book_id": book.id,
            "folder": book.output_folder,
            "game": is_game,
            "summary": summary_out,
            "chapters": rows,
        })))
    })
    .await;

    match result {
        Ok(Ok(Some(payload))) => Json(payload).into_response(),
        Ok(Ok(None)) => Json(json!({
            "folder": "",
            "summary": { "total": 0, "completed": 0, "failed": 0, "in_progress": 0, "pending": 0, "qa_failed": 0, "qa_ignored": 0, "refined": 0, "glossary_extracted": 0 },
            "chapters": []
        }))
        .into_response(),
        Ok(Err(e)) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct ResetBody {
    #[serde(default)]
    book_id: String,
    #[serde(default)]
    folder: String,
    #[serde(default)]
    keys: Vec<String>,
    #[serde(default = "default_true_flag")]
    delete_files: bool,
}

fn default_true_flag() -> bool {
    true
}

#[derive(Deserialize)]
struct ReplaceProgressBody {
    folder: String,
    #[serde(default)]
    keys: Vec<String>,
    find: String,
    #[serde(default)]
    replace: String,
    #[serde(default)]
    is_regex: bool,
    #[serde(default)]
    case_sensitive: bool,
    #[serde(default)]
    dry_run: bool,
}

/// Replace text ONLY in text segments outside HTML `<...>` tags so tag names, classes,
/// and image `src` attributes are never corrupted during bulk chapter Find & Replace.
fn replace_html_text_nodes(
    html: &str,
    find: &str,
    replace_with: &str,
    re: Option<&regex::Regex>,
    is_regex: bool,
) -> (String, usize) {
    let mut out = String::with_capacity(html.len());
    let mut count = 0usize;
    let mut pos = 0usize;
    let bytes = html.as_bytes();
    while pos < bytes.len() {
        if bytes[pos] == b'<' {
            let end = html[pos..]
                .find('>')
                .map(|i| pos + i + 1)
                .unwrap_or(bytes.len());
            out.push_str(&html[pos..end]);
            pos = end;
        } else {
            let end = html[pos..]
                .find('<')
                .map(|i| pos + i)
                .unwrap_or(bytes.len());
            let seg = &html[pos..end];
            if let Some(r) = re {
                let hits = r.find_iter(seg).count();
                if hits > 0 {
                    count += hits;
                    if is_regex {
                        out.push_str(&r.replace_all(seg, replace_with));
                    } else {
                        out.push_str(&r.replace_all(seg, regex::NoExpand(replace_with)));
                    }
                } else {
                    out.push_str(seg);
                }
            } else {
                let hits = seg.matches(find).count();
                if hits > 0 {
                    count += hits;
                    out.push_str(&seg.replace(find, replace_with));
                } else {
                    out.push_str(seg);
                }
            }
            pos = end;
        }
    }
    (out, count)
}

async fn replace_progress_chapters(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ReplaceProgressBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    if body.find.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Find text cannot be empty");
    }
    let book = match st.db.get_book(&body.folder) {
        Ok(Some(b)) => b,
        _ => return err_resp(StatusCode::NOT_FOUND, "Book not found"),
    };
    let re = if body.is_regex {
        let pat = if body.case_sensitive {
            body.find.clone()
        } else {
            format!("(?i){}", body.find)
        };
        match regex::Regex::new(&pat) {
            Ok(r) => Some(r),
            Err(e) => {
                return err_resp(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    format!("Invalid regex: {e}"),
                )
            }
        }
    } else if !body.case_sensitive {
        match regex::Regex::new(&format!("(?i){}", regex::escape(&body.find))) {
            Ok(r) => Some(r),
            Err(e) => return err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        }
    } else {
        None
    };

    let (_, chapters) = match st.progress.list_chapters(&book.id) {
        Ok(v) => v,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let key_filter: std::collections::HashSet<&str> =
        body.keys.iter().map(|s| s.as_str()).collect();
    let out_dir = Path::new(&book.output_folder);

    let mut chapters_matched = 0usize;
    let mut total_replacements = 0usize;

    for ch in &chapters {
        if !key_filter.is_empty() && !key_filter.contains(ch.key.as_str()) {
            continue;
        }
        let html_path = out_dir.join(&ch.output_file);
        if !html_path.is_file() {
            continue;
        }
        let Ok(raw_html) = std::fs::read_to_string(&html_path) else {
            continue;
        };
        let (updated_html, hits) = replace_html_text_nodes(
            &raw_html,
            &body.find,
            &body.replace,
            re.as_ref(),
            body.is_regex,
        );
        if hits == 0 {
            continue;
        }
        chapters_matched += 1;
        total_replacements += hits;

        if !body.dry_run {
            let tmp = out_dir.join(format!(".{}.tmp.{}", ch.output_file, std::process::id()));
            if std::fs::write(&tmp, &updated_html).is_ok() {
                if std::fs::rename(&tmp, &html_path).is_err() {
                    let _ = std::fs::remove_file(&tmp);
                    let _ = std::fs::write(&html_path, &updated_html);
                }
            }
            // Keep .sdlxliff sidecar target segments in sync if present
            let sdl_path = html_path.with_extension("sdlxliff");
            if sdl_path.is_file() {
                if let Ok(mut segs) = glossarion_core::sdlxliff::read_sdlxliff(&sdl_path) {
                    let mut sdl_changed = false;
                    for seg in &mut segs {
                        let (new_t, h) = replace_html_text_nodes(
                            &seg.target,
                            &body.find,
                            &body.replace,
                            re.as_ref(),
                            body.is_regex,
                        );
                        if h > 0 {
                            seg.target = new_t;
                            sdl_changed = true;
                        }
                    }
                    if sdl_changed {
                        let _ = glossarion_core::sdlxliff::write_sdlxliff(&sdl_path, &segs);
                    }
                }
            }
        }
    }

    Json(json!({
        "ok": true,
        "dry_run": body.dry_run,
        "chapters_matched": chapters_matched,
        "total_replacements": total_replacements,
    }))
    .into_response()
}

/// "Retranslate Selected" in a game: a file sends all its strings again, a chunk row only its own
/// (a chunk whose file is selected too goes with the file).
fn reset_game_progress(st: &AppState, book: &BookRecord, body: ResetBody) -> Response {
    use glossarion_translator::rpg_progress::parse_chunk_row_key;
    let (chunks, files): (Vec<String>, Vec<String>) =
        body.keys.into_iter().partition(|k| parse_chunk_row_key(k).is_some());
    let mut reset = 0usize;
    let mut deleted_files = 0usize;
    if !files.is_empty() || chunks.is_empty() {
        let out = Path::new(&book.output_folder);
        let (n, deleted) = st
            .progress
            .reset_chapters_and_files_detailed(&book.id, out, &files, body.delete_files)
            .unwrap_or((0, 0));
        reset += n;
        deleted_files += deleted;
    }
    for key in &chunks {
        if let Some((file, index)) = parse_chunk_row_key(key) {
            if !files.iter().any(|f| f == file) && st.progress.reset_chunk(&book.id, file, index).unwrap_or(false) {
                reset += 1;
            }
        }
    }
    if st.jobs.is_idle() {
        // the reset files get their (pending) chunk rows back
        let _ = st.jobs.open_rpgmaker_game(Path::new(&book.source_path));
    }
    match st.progress.list_chapters(&book.id) {
        Ok((summary, chapters)) => {
            let rows: Vec<Value> = chapters
                .into_iter()
                .filter_map(|ch| {
                    let chunk_rows = game_chunk_rows(st, &book.id, &ch.key);
                    let mut row = serde_json::to_value(ch).ok()?;
                    row["chunk_rows"] = json!(chunk_rows);
                    Some(row)
                })
                .collect();
            Json(json!({
                "book_id": book.id,
                "folder": book.output_folder,
                "game": true,
                "reset": reset,
                "deleted_files": deleted_files,
                "summary": summary,
                "chapters": rows,
            }))
            .into_response()
        }
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn reset_progress(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ResetBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book_ref = if !body.book_id.is_empty() {
        body.book_id.as_str()
    } else {
        body.folder.as_str()
    };
    let book = match st.db.get_book(book_ref) {
        Ok(Some(b)) => b,
        _ => return err_resp(StatusCode::NOT_FOUND, format!("Book not found: {book_ref}")),
    };
    if glossarion_translator::rpg_progress::is_game_book(&book) {
        return reset_game_progress(&st, &book, body);
    }
    let mut reset = 0usize;
    let mut deleted_files = 0usize;
    let video = video_routes::is_video(&st, &book);
    if video {
        // its row is the finished output: its languages are translated again
        let _ = st.jobs.retranslate_video(&book.id, None);
    }
    let reset_all = body.keys.is_empty();
    let reset_meta = reset_all || body.keys.iter().any(|k| k == "metadata.json");
    if reset_meta {
        let meta_path = Path::new(&book.output_folder).join("metadata.json");
        if meta_path.is_file() {
            if std::fs::remove_file(&meta_path).is_ok() {
                deleted_files += 1;
            }
            reset += 1;
        }
        let _ = st.db.set_book_translated_title(&book.id, "");
    }
    let ch_keys: Vec<String> = body
        .keys
        .into_iter()
        .filter(|k| k != "metadata.json")
        .collect();
    if !video && (!ch_keys.is_empty() || reset_all) {
        let (ch_reset, ch_deleted) = st
            .progress
            .reset_chapters_and_files_detailed(
                &book.id,
                Path::new(&book.output_folder),
                &ch_keys,
                body.delete_files,
            )
            .unwrap_or((0, 0));
        reset += ch_reset;
        deleted_files += ch_deleted;
        let _ = st.jobs.language_batches_reset(&book.id);
    }
    match st.progress.list_chapters(&book.id) {
        Ok((summary, chapters)) => {
            let (summary, rows) = attach_metadata_progress_row(&book, summary, chapters);
            Json(json!({
                "book_id": book.id,
                "folder": book.output_folder,
                "reset": reset,
                "deleted_files": deleted_files,
                "summary": summary,
                "chapters": rows,
            }))
            .into_response()
        }
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize)]
struct QaIgnoreBody {
    #[serde(default)]
    book_id: String,
    #[serde(default)]
    folder: String,
    #[serde(default)]
    keys: Vec<String>,
    /// true: "Ignore QA failure"; false: "Unignore".
    ignored: bool,
}

/// "Ignore QA failure" / "Unignore" on the selected chapters. Only QA-failed chapters change (see
/// `ProgressStore::set_qa_ignored`); returns `changed`, and the client reloads `/api/progress`.
async fn set_progress_qa_ignored(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<QaIgnoreBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book_ref = if !body.book_id.is_empty() {
        body.book_id.as_str()
    } else {
        body.folder.as_str()
    };
    let book = match st.db.get_book(book_ref) {
        Ok(Some(b)) => b,
        _ => return err_resp(StatusCode::NOT_FOUND, format!("Book not found: {book_ref}")),
    };
    match st.progress.set_qa_ignored(&book.id, &body.keys, body.ignored) {
        Ok(changed) => Json(json!({
            "book_id": book.id,
            "folder": book.output_folder,
            "ignored": body.ignored,
            "changed": changed,
        }))
        .into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Jobs, Persistent Logs & WebSocket (Zero-Drop Lag Recovery)
// ---------------------------------------------------------------------------
async fn get_jobs(State(st): State<AppState>, headers: HeaderMap) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    Json(st.jobs.snapshot()).into_response()
}

#[derive(Deserialize)]
struct SubmitJobBody {
    kind: String,
    #[serde(default)]
    inputs: Vec<String>,
    #[serde(default)]
    params: Map<String, Value>,
}

async fn submit_job(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<SubmitJobBody>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let target = body.inputs.first().cloned().unwrap_or_default();
    let chapter_keys: Option<Vec<String>> = body
        .params
        .get("chapter_keys")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        });
    let is_game = match st.db.get_book(&target) {
        Ok(Some(book)) => glossarion_translator::rpg_progress::is_game_book(&book),
        _ => glossarion_translator::rpg_progress::is_game_exe(Path::new(&target)),
    };
    let res = match body.kind.as_str() {
        // Translate on an RPG Maker game: its data files (what is translated already is skipped)
        "translate" | "retranslate" if is_game => st.jobs.submit_rpgmaker_job(target),
        "translate" => {
            let opts = PipelineOptions {
                mode: body
                    .params
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("auto")
                    .to_string(),
                chapter_keys,
                multipass_mode: body
                    .params
                    .get("multipass_mode")
                    .or_else(|| body.params.get("multipass_refinement_mode"))
                    .and_then(|v| v.as_str())
                    .map(String::from),
                skip_glossary_extract: body
                    .params
                    .get("skip_glossary_extract")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                skip_multipass: body
                    .params
                    .get("skip_multipass")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                auto_compile: body.params.get("auto_compile").and_then(|v| v.as_bool()),
                force_refine: body
                    .params
                    .get("force_refine")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            };
            st.jobs.submit_translation_with_options(body.inputs, opts)
        }
        "refine" => {
            let mode = body
                .params
                .get("mode")
                .or_else(|| body.params.get("multipass_refinement_mode"))
                .and_then(|v| v.as_str())
                .map(String::from);
            let force = body
                .params
                .get("force")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            st.jobs
                .submit_refinement_job(target, mode, chapter_keys, force)
        }
        "retranslate" => {
            if let Some(job) = video_routes::retranslate_picked(&st, &target, chapter_keys.as_deref()) {
                job
            } else if let Ok(Some(book)) = st.db.get_book(&target) {
                let keys_to_reset = if let Some(ref k) = chapter_keys {
                    k.clone()
                } else {
                    st.progress
                        .list_chapters(&book.id)
                        .map(|(_, chs)| {
                            chs.into_iter()
                                // Ignored QA failures count as completed: not retried.
                                .filter(|c| c.status == "failed" || c.needs_qa_retry())
                                .map(|c| c.key)
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default()
                };
                if !keys_to_reset.is_empty() {
                    let _ = st.progress.reset_chapters_and_files(
                        &book.id,
                        Path::new(&book.output_folder),
                        &keys_to_reset,
                        true,
                    );
                }
                let opts = PipelineOptions {
                    mode: "translate_only".into(),
                    chapter_keys: if keys_to_reset.is_empty() {
                        None
                    } else {
                        Some(keys_to_reset)
                    },
                    skip_glossary_extract: true,
                    skip_multipass: true,
                    ..Default::default()
                };
                st.jobs.submit_translation_with_options(vec![book.id], opts)
            } else {
                Err(anyhow::anyhow!("Book not found: {target}"))
            }
        }
        "qa" => {
            let mode = body
                .params
                .get("mode")
                .or_else(|| body.params.get("scan_mode"))
                .and_then(|v| v.as_str())
                .unwrap_or("quick")
                .to_string();
            st.jobs.submit_qa_scan(target, mode)
        }
        "glossary_names" => st.jobs.submit_glossary_name_review(target),
        "compile" => {
            let pdf_after_epub = body
                .params
                .get("pdf_after_epub")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            st.jobs.submit_compile_epub(target, pdf_after_epub)
        }
        "metadata" => st.jobs.submit_metadata_job(target),
        "review" => {
            let all = body.params.get("all").and_then(|v| v.as_bool()).unwrap_or(false);
            st.jobs.submit_review_job(body.inputs.clone(), all)
        }
        "interactive_images" => st.jobs.submit_interactive_images_job(target),
        "translate_headers" => {
            let force = body
                .params
                .get("force")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            st.jobs.submit_translate_headers_job(target, force)
        }
        "async_batch" => st.jobs.submit_async_batch_job(target),
        "manga" => st.jobs.submit_manga_inputs(body.inputs.clone()),
        "rpgmaker" => st.jobs.submit_rpgmaker_job(target),
        "glossary" => {
            let want_refine = body
                .params
                .get("enable_refinement")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || body
                    .params
                    .get("action")
                    .and_then(|v| v.as_str())
                    .map(|s| s.eq_ignore_ascii_case("refine"))
                    .unwrap_or(false);
            let action = if want_refine { "refine" } else { "extract" }.to_string();
            let force_refine = body
                .params
                .get("force")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            st.jobs.submit_glossary_job(target, action, force_refine)
        }
        other => {
            return err_resp(
                StatusCode::BAD_REQUEST,
                format!("Unsupported job kind: {other}"),
            )
        }
    };
    match res {
        Ok(job) => (StatusCode::ACCEPTED, Json(job)).into_response(),
        Err(e) => err_resp(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    }
}

async fn get_logs(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, q.get("token").map(|s| s.as_str())) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let book_id = q.get("book").or_else(|| q.get("book_id")).map(|r| {
        st.db
            .get_book(r)
            .ok()
            .flatten()
            .map(|b| b.id)
            .unwrap_or_else(|| r.clone())
    });
    let limit = q
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0);
    let query = LogQuery {
        job_id: q.get("job_id").cloned().filter(|s| !s.trim().is_empty()),
        book_id: book_id.filter(|s| !s.trim().is_empty()),
        stage: q.get("stage").cloned(),
        level: q.get("level").cloned(),
        search: q.get("search").cloned(),
        before_id: q.get("before_id").and_then(|s| s.parse::<i64>().ok()),
        after_id: q.get("after_id").and_then(|s| s.parse::<i64>().ok()),
        limit,
    };
    match st.db.query_logs(&query) {
        Ok((logs, total)) => {
            let has_more = (logs.len() as i64) < total;
            let items: Vec<Value> = logs
                .into_iter()
                .map(|r| {
                    let detail = if r.detail_json.is_empty() {
                        Value::Null
                    } else {
                        serde_json::from_str::<Value>(&r.detail_json)
                            .unwrap_or(Value::String(r.detail_json))
                    };
                    json!({
                        "id": r.id,
                        "seq": r.seq,
                        "job_id": r.job_id,
                        "book_id": r.book_id,
                        "stage": r.stage,
                        "level": r.level,
                        "category": r.category,
                        "text": r.text,
                        "detail": detail,
                        "ts": r.ts,
                    })
                })
                .collect();
            Json(json!({
                "logs": items,
                "total": total,
                "has_more": has_more,
                "boot_id": st.bus.boot_id(),
                "latest_seq": st.bus.latest_seq(),
            }))
            .into_response()
        }
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn export_logs(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, q.get("token").map(|s| s.as_str())) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let query = LogQuery {
        job_id: q.get("job_id").cloned().filter(|s| !s.trim().is_empty()),
        stage: q.get("stage").cloned(),
        level: q.get("level").cloned(),
        search: q.get("search").cloned(),
        ..Default::default()
    };
    match st.db.query_logs(&query) {
        Ok((logs, _)) => {
            let mut out = String::new();
            for l in logs {
                let dt = chrono::DateTime::from_timestamp_millis((l.ts * 1000.0) as i64)
                    .map(|d| d.format("%Y-%m-%d %H:%M:%S%.3f").to_string())
                    .unwrap_or_default();
                out.push_str(&format!("[{dt}] [{}] [{}] {}\n", l.level, l.stage, l.text));
                if !l.detail_json.is_empty() {
                    out.push_str(&format!("    DETAIL: {}\n", l.detail_json));
                }
            }
            (
                [
                    (header::CONTENT_TYPE, "text/plain; charset=utf-8"),
                    (
                        header::CONTENT_DISPOSITION,
                        "attachment; filename=\"glossarion_logs.log\"",
                    ),
                ],
                out,
            )
                .into_response()
        }
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn clear_logs(
    State(st): State<AppState>,
    headers: HeaderMap,
    body: Option<Json<Value>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let job_id = body
        .as_ref()
        .and_then(|Json(v)| v.get("job_id").and_then(|s| s.as_str()).map(String::from));
    match st.db.clear_logs(job_id.as_deref()) {
        Ok(deleted) => Json(json!({ "ok": true, "deleted": deleted })).into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

#[derive(Deserialize, Default)]
struct StopBody {
    #[serde(default)]
    force: bool,
}

async fn stop_job(
    State(st): State<AppState>,
    headers: HeaderMap,
    body: Option<Json<StopBody>>,
) -> Response {
    if !st.authorized(&headers, None) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let force = body.map(|b| b.force).unwrap_or(false);
    match st.jobs.stop_current(force) {
        Some(job) => Json(job).into_response(),
        None => Json(Value::Null).into_response(),
    }
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !st.authorized(&headers, q.get("token").map(|s| s.as_str())) {
        return err_resp(StatusCode::UNAUTHORIZED, "Unauthorized");
    }
    let client_boot_id = q.get("boot_id").map(String::as_str);
    let boot_changed = client_boot_id
        .map(|boot_id| boot_id != st.bus.boot_id())
        .unwrap_or(false);
    let latest_seq = st.bus.latest_seq();
    let after_seq: u64 = if boot_changed {
        // Sequence numbers may restart or differ across boots; replay this boot from the start.
        0
    } else {
        q.get("since")
            .or_else(|| q.get("after_seq"))
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0)
            .min(latest_seq)
    };
    ws.on_upgrade(move |socket| handle_ws(socket, st, after_seq))
}

async fn handle_ws(socket: WebSocket, st: AppState, after_seq: u64) {
    let (mut sender, mut receiver) = socket.split();

    // 1. Subscribe BEFORE replay so ZERO events are dropped in the replay-to-live window!
    let mut rx = st.bus.subscribe();

    // 2. Send server `hello` frame with `boot_id` so client resets `lastSeq` cleanly on restart.
    let hello = json!({
        "kind": "hello",
        "boot_id": st.bus.boot_id(),
        "latest_seq": st.bus.latest_seq(),
    });
    if sender
        .send(Message::Text(hello.to_string().into()))
        .await
        .is_err()
    {
        return;
    }

    let mut last_sent_seq = after_seq;
    for frame in st.bus.replay_since(after_seq) {
        if frame.seq <= last_sent_seq {
            continue;
        }
        last_sent_seq = frame.seq;
        if let Ok(txt) = serde_json::to_string(&frame) {
            if sender.send(Message::Text(txt.into())).await.is_err() {
                return;
            }
        }
    }

    let bus_for_lag = st.bus.clone();
    let send_task = tokio::spawn(async move {
        loop {
            match rx.recv().await {
                Ok(frame) => {
                    if frame.seq > 0 {
                        if frame.seq <= last_sent_seq {
                            continue;
                        }
                        last_sent_seq = frame.seq;
                    }
                    if let Ok(txt) = serde_json::to_string(&frame) {
                        if sender.send(Message::Text(txt.into())).await.is_err() {
                            break;
                        }
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_skipped)) => {
                    // Recover cleanly from broadcast lag by replaying every missed frame from bus/SQLite!
                    for frame in bus_for_lag.replay_since(last_sent_seq) {
                        if frame.seq <= last_sent_seq {
                            continue;
                        }
                        last_sent_seq = frame.seq;
                        if let Ok(txt) = serde_json::to_string(&frame) {
                            if sender.send(Message::Text(txt.into())).await.is_err() {
                                return;
                            }
                        }
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });
    while let Some(Ok(_msg)) = receiver.next().await {}
    send_task.abort();
}

#[cfg(test)]
mod tests {
    #[test]
    fn reader_settings_follow_the_epub_reader_keys() {
        let cfg = super::ConfigStore::new(super::Db::open_in_memory().unwrap());
        let d = super::reader_settings_json(&cfg);
        assert_eq!(d["font_size_pt"], 12);
        assert_eq!(d["theme"]["name"], "Dark");
        assert_eq!(d["layout"], "single_page");
        assert_eq!(d["native_toc"], false);
        let mut up = serde_json::Map::new();
        up.insert("epub_reader_font_size".into(), serde_json::json!(40));
        up.insert("epub_reader_line_spacing".into(), serde_json::json!(2.2));
        up.insert("epub_reader_theme".into(), serde_json::json!(2));
        up.insert("epub_reader_layout".into(), serde_json::json!("all_scroll"));
        up.insert("epub_reader_native_toc".into(), serde_json::json!(true));
        cfg.patch(&up).unwrap();
        let r = super::reader_settings_json(&cfg);
        assert_eq!(r["font_size_pt"], 32);
        assert_eq!(r["line_spacing"], 2.2);
        assert_eq!(r["theme"]["bg"], "#f4ecd8");
        assert_eq!(r["layout"], "all_scroll");
        assert_eq!(r["native_toc"], true);
    }

    use super::*;

    #[test]
    fn folder_import_lists_supported_files_and_subfolders_with_deep_scan() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::write(root.join("b.epub"), b"x").unwrap();
        std::fs::write(root.join("a.srt"), b"x").unwrap();
        std::fs::write(root.join("notes.docx"), b"x").unwrap();
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub").join("c.txt"), b"x").unwrap();
        let names = |files: Vec<String>| -> Vec<String> {
            files
                .iter()
                .map(|f| Path::new(f).file_name().unwrap().to_string_lossy().into_owned())
                .collect()
        };
        assert_eq!(names(folder_import_files(root, false)), vec!["a.srt", "b.epub"]);
        let deep = folder_import_files(root, true);
        assert_eq!(deep.len(), 3);
        assert!(names(deep).contains(&"c.txt".to_string()));
    }
    #[test]
    fn model_list_keeps_saved_order_tombstones_and_hides_unpolled() {
        let m = |id: &str, polled: bool| json!({ "id": id, "provider": "x", "polled": polled, "custom": false });
        let catalog = vec![m("a", true), m("b", false), m("c", true), m("Gone", true)];
        let ids = |v: &[Value]| v.iter().map(|x| x["id"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        let out = apply_model_list_settings(catalog.clone(), None, &["gone".into()], false, "");
        assert_eq!(ids(&out), ["a", "b", "c"]);
        let out = apply_model_list_settings(
            catalog.clone(),
            Some(vec!["c".into(), "mine".into()]),
            &[],
            false,
            "",
        );
        assert_eq!(ids(&out), ["c", "mine", "a", "b", "Gone"]);
        let out = apply_model_list_settings(catalog.clone(), None, &[], true, "b");
        assert_eq!(ids(&out), ["a", "b", "c", "Gone"]);
        let out = apply_model_list_settings(catalog, None, &["gone".into()], true, "");
        assert_eq!(ids(&out), ["a", "c"]);
    }

    #[test]
    fn epub_asset_names_stay_inside_the_book_folder() {
        use std::path::PathBuf;
        assert_eq!(
            safe_relative_asset_path("images/cover.jpg"),
            Some(PathBuf::from("images").join("cover.jpg"))
        );
        assert_eq!(
            safe_relative_asset_path("OEBPS\\img\\a.png"),
            Some(PathBuf::from("OEBPS").join("img").join("a.png"))
        );
        assert_eq!(safe_relative_asset_path("./a.png"), Some(PathBuf::from("a.png")));
        for bad in [
            "",
            "../secret.png",
            "images/../../x.png",
            "..\\..\\x.png",
            "/etc/passwd",
            "\\\\server\\share\\x.png",
            "C:\\Windows\\win.ini",
            "C:x.png",
        ] {
            assert_eq!(safe_relative_asset_path(bad), None, "{bad:?} must be refused");
        }
    }

    #[tokio::test]
    async fn cors_only_allows_tauri_and_dev_origins() {
        let tmp = tempfile::tempdir().unwrap();
        let (addr, server_task) =
            start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), "tok".into())
                .await
                .expect("start_server");
        let client = reqwest::Client::new();
        for (origin, allowed) in [
            ("tauri://localhost", true),
            ("http://tauri.localhost", true),
            ("https://tauri.localhost", true),
            ("http://127.0.0.1:5173", true),
            ("https://evil.example", false),
        ] {
            let resp = client
                .get(format!("http://{addr}/api/health"))
                .header("Origin", origin)
                .send()
                .await
                .unwrap();
            let echoed = resp
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            if allowed {
                assert_eq!(echoed.as_deref(), Some(origin));
            } else {
                assert!(echoed.is_none(), "{origin} must not be allowed");
            }
        }
        server_task.abort();
    }

    #[tokio::test]
    async fn server_health_config_providers_and_glossary_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let token = "test-token-123".to_string();
        let (addr, server_task) =
            start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
                .await
                .expect("start_server");

        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // 1. Health endpoint (unauthenticated)
        let health: serde_json::Value = client
            .get(format!("{base}/api/health"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(health["ok"], true);
        assert_eq!(health["engine"], "glossarion-rust");

        // 2. Auth gate blocks unauthorized requests
        let unauth = client
            .get(format!("{base}/api/config"))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

        // 3. Config patch + secret masking
        let patch_resp: serde_json::Value = client
            .patch(format!("{base}/api/config"))
            .bearer_auth(&token)
            .json(&json!({
                "model": "gpt-4o-mini",
                "api_key": "sk-super-secret-value"
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(patch_resp["config"]["model"], "gpt-4o-mini");
        let masked_key = patch_resp["config"]["api_key"].as_str().unwrap_or("");
        assert!(masked_key.starts_with(glossarion_core::config::SECRET_MASK));
        assert!(!masked_key.contains("super-secret"));

        // 4. Modular user-swappable provider CRUD
        let providers: serde_json::Value = client
            .get(format!("{base}/api/providers"))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(providers["providers"].as_array().unwrap().len() >= 7);

        let custom = json!({
            "id": "my-vllm",
            "name": "Local vLLM",
            "adapter": "openai_compatible",
            "base_url": "http://127.0.0.1:8000/v1",
            "default_models": ["vllm/qwen2.5-72b"]
        });
        let saved: serde_json::Value = client
            .post(format!("{base}/api/providers"))
            .bearer_auth(&token)
            .json(&custom)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(saved["providers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["id"] == "my-vllm"));

        let del: serde_json::Value = client
            .delete(format!("{base}/api/providers/my-vllm"))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(!del["providers"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["id"] == "my-vllm"));

        // 5. Glossary CRUD + deduplication
        let added: serde_json::Value = client
            .post(format!("{base}/api/glossary/entry"))
            .bearer_auth(&token)
            .json(&json!({
                "book_id": "global",
                "entry": {
                    "source": "天道",
                    "translation": "Heavenly Dao",
                    "category": "concept"
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(added["rows"].as_array().unwrap().len(), 1);
        assert_eq!(added["rows"][0]["translation"], "Heavenly Dao");

        // 6. Phase 3 parity endpoints: taxonomy, profiles, key pools, QA chapters
        let tax: serde_json::Value = client
            .get(format!("{base}/api/taxonomy"))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(tax["categories"].as_array().unwrap().len() >= 5);

        let prof: serde_json::Value = client
            .post(format!("{base}/api/profiles"))
            .bearer_auth(&token)
            .json(&json!({ "name": "Xianxia", "content": "Translate xianxia faithfully." }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(prof["active"], "Xianxia");

        let pools: serde_json::Value = client
            .get(format!("{base}/api/keys/pools"))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(pools["pools"].as_array().unwrap().len(), 13);

        let qa: serde_json::Value = client
            .get(format!("{base}/api/qa/chapters"))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(qa["flagged_count"], 0);

        // the Glossary Name Check's NER status (authorized like the manga deps) and its review
        let unauthorized = client.get(format!("{base}/api/glossary-names/ner")).send().await.unwrap();
        assert_eq!(unauthorized.status(), reqwest::StatusCode::UNAUTHORIZED);
        let ner: serde_json::Value = client
            .get(format!("{base}/api/glossary-names/ner"))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(["no_runtime", "no_model", "ready", "unsupported"].contains(&ner["state"].as_str().unwrap()), "{ner}");
        assert!(ner["items"].as_array().unwrap().iter().any(|i| i["id"] == "ner_model"));
        assert!(ner["text"].as_str().unwrap().starts_with("NER"));
        let missing = client
            .get(format!("{base}/api/glossary-names/review?book_id=nope"))
            .bearer_auth(&token)
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), reqwest::StatusCode::NOT_FOUND);

        server_task.abort();
    }

    #[tokio::test]
    async fn the_transcription_pool_gets_its_local_entry_and_a_remembered_gpu_answer() {
        use glossarion_providers::download_confirm as confirm;
        let tmp = tempfile::tempdir().unwrap();
        let token = "tok".to_string();
        let (addr, server_task) =
            start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone()).await.expect("start_server");
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        let post = |path: &str, body: Value| {
            let request = client.post(format!("{base}{path}")).bearer_auth(&token).json(&body);
            async move { request.send().await.unwrap().json::<Value>().await.unwrap() }
        };
        for _ in 0..2 {
            let view = post("/api/keys/pools/transcription/local-entry", json!({})).await;
            let pool = view["pools"].as_array().unwrap().iter().find(|p| p["id"] == "transcription").unwrap();
            assert_eq!((pool["enabled"].clone(), pool["entries"].as_array().unwrap().len()), (json!(true), 1));
            assert_eq!(pool["entries"][0]["model"], glossarion_translator::transcription::LOCAL_MODEL);
        }
        // the key test is a chat request: these keys are not sent one
        let tested = post("/api/keys/test", json!({"pool_id": "transcription", "index": 0})).await;
        assert!(tested["ok"] == false && tested["message"].as_str().unwrap().contains("audio request"));

        let choice = |id: &str| confirm::Choice { id: id.into(), label: id.into() };
        let choices = vec![choice("gpu"), choice("cpu"), choice("api")];
        let asked = tokio::spawn(async move { confirm::ask_choice("GPU?", "text", choices, "remember").await });
        let id = loop {
            if let Some(q) = confirm::pending().into_iter().find(|q| q.title == "GPU?") {
                break q.id;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        };
        let answered = post("/api/download-confirm/answer", json!({"id": id, "choice": "cpu", "remember": true})).await;
        assert_eq!(answered, json!({"ok": true, "saved": {"transcription_local_device": "cpu"}}));
        assert_eq!(asked.await.unwrap(), "cpu");
        let config: Value =
            client.get(format!("{base}/api/config")).bearer_auth(&token).send().await.unwrap().json().await.unwrap();
        assert_eq!(config["config"]["transcription_local_device"], "cpu");
        server_task.abort();
    }

    #[tokio::test]
    async fn remove_duplicates_keeps_the_dropped_descriptions_in_the_description_tracker() {
        // PySide6: the editor's Remove Duplicates -> skip_duplicate_entries(glossary_path=...) records them
        let tmp = tempfile::tempdir().unwrap();
        let token = "tok".to_string();
        let (addr, server_task) = start_server(tmp.path(), "127.0.0.1:0".parse().unwrap(), token.clone())
            .await
            .expect("start_server");
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();
        let tracker_files = || -> Vec<std::path::PathBuf> {
            let mut out = Vec::new();
            let mut stack = vec![tmp.path().to_path_buf()];
            while let Some(dir) = stack.pop() {
                for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if glossarion_core::description_tracker::is_tracker_file(&p.to_string_lossy()) {
                        out.push(p);
                    }
                }
            }
            out
        };
        let add = |source: &'static str, note: &'static str| {
            let client = client.clone();
            let (base, token) = (base.clone(), token.clone());
            async move {
                client
                    .post(format!("{base}/api/glossary/entry"))
                    .bearer_auth(&token)
                    .json(&json!({"book_id": "global",
                                  "entry": {"source": source, "translation": "Mira", "category": "character", "note": note}}))
                    .send()
                    .await
                    .unwrap();
            }
        };
        let dedupe = || {
            let client = client.clone();
            let (base, token) = (base.clone(), token.clone());
            async move {
                let v: Value = client
                    .post(format!("{base}/api/glossary/deduplicate"))
                    .bearer_auth(&token)
                    .json(&json!({"book_id": "global"}))
                    .send()
                    .await
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                v["removed"].as_u64().unwrap_or(0)
            }
        };
        // tracker off: nothing is written
        add("미라", "a young mage").await;
        add("미라님", "a child").await;
        assert_eq!(dedupe().await, 1);
        assert!(tracker_files().is_empty());
        // tracker on: the honorific spelling's description goes to the row it was folded into
        client
            .patch(format!("{base}/api/config"))
            .bearer_auth(&token)
            .json(&json!({"glossary_description_tracker": true}))
            .send()
            .await
            .unwrap();
        add("미라님", "an orphan").await;
        assert_eq!(dedupe().await, 1);
        let files = tracker_files();
        assert_eq!(files.len(), 1, "{files:?}");
        let tracker = glossarion_core::description_tracker::load_tracker(&files[0]);
        let previous = glossarion_core::description_tracker::previous_descriptions(&tracker, "미라", "a young mage");
        assert_eq!(previous, vec!["an orphan"]);
        assert_eq!(tracker["entries"]["미라"]["previous"][0]["source"], "dedup");
        server_task.abort();
    }

    #[test]
    fn poll_cache_persists_to_disk_and_prunes_expired_providers() {
        let tmp = tempfile::tempdir().unwrap();
        let now = Utc::now().timestamp();
        let mut cache = PollCache::default();
        cache
            .models
            .insert("openai".into(), vec!["gpt-4o".into(), "gpt-4.1".into()]);
        cache
            .statuses
            .insert("openai".into(), "OK (2 live)".into());
        cache.provider_poll_ts.insert("openai".into(), now - 60);
        cache
            .models
            .insert("stale_prov".into(), vec!["old-model".into()]);
        cache
            .statuses
            .insert("stale_prov".into(), "OK (1 live)".into());
        cache
            .provider_poll_ts
            .insert("stale_prov".into(), now - 90_000);
        cache.last_poll_ts = Some((now - 60) as f64);
        cache.save(tmp.path());

        let reloaded = PollCache::load(tmp.path(), DEFAULT_POLL_CACHE_TTL_SECS);
        assert!(reloaded.models.contains_key("openai"));
        assert_eq!(reloaded.models["openai"].len(), 2);
        assert!(!reloaded.models.contains_key("stale_prov"));
    }
}
