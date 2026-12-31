//! Google Drive sign-in and sync (port of `src/google_drive_core.py` and `src/drive_sync_core.py`).
//!
//! Sign-in is the desktop loopback flow with PKCE in the system browser, using the same built-in
//! "Glossarion Desktop" OAuth client Glossarion uses (an installed-app client: its "secret" is not
//! confidential, Google documents embedding it). The scope is `drive.file`: the app sees only the
//! files and folders it created.
//!
//! Sync modes: `compiled` (the compiled EPUB/PDF into the chosen folder, updating in place),
//! `full` (the whole output folder, incremental by md5) and `full_raw` (as `full` plus the raw source
//! file in `RAW/`, in the book's own folder). Both full modes give each book `<book>/<book>/` (its output) and `<book>/Glossary/<book>/`. Nothing is ever deleted on Drive.

use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use md5::{Digest as Md5Digest, Md5};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

pub const SCOPE: &str = "https://www.googleapis.com/auth/drive.file";
pub const AUTH_URL: &str = "https://accounts.google.com/o/oauth2/v2/auth";
pub const TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
pub const REVOKE_URL: &str = "https://oauth2.googleapis.com/revoke";
pub const API_BASE: &str = "https://www.googleapis.com/drive/v3";
pub const UPLOAD_BASE: &str = "https://www.googleapis.com/upload/drive/v3";
pub const FOLDER_MIME: &str = "application/vnd.google-apps.folder";
pub const FILE_FIELDS: &str = "id,name,mimeType,md5Checksum,size,trashed,parents";

/// "Glossarion Desktop" (type Desktop app, loopback redirect) in Glossarion's Google Cloud project.
pub const BUILTIN_DESKTOP_CLIENT_ID: &str =
    "367122224200-psg7gq88gnm122uccea967lf8vs491ch.apps.googleusercontent.com";
pub const BUILTIN_DESKTOP_CLIENT_SECRET: &str = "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";

pub const MODE_COMPILED: &str = "compiled";
pub const MODE_FULL: &str = "full";
pub const MODE_FULL_RAW: &str = "full_raw";
pub const MODES: &[(&str, &str)] = &[
    (MODE_COMPILED, "Compiled output only"),
    (MODE_FULL, "Full output folder"),
    (MODE_FULL_RAW, "Full output folder + raw source"),
];
pub const DEFAULT_FOLDER: &str = "Glossarion";
pub const RAW_FOLDER: &str = "RAW";
pub const GLOSSARY_FOLDER: &str = "Glossary";
pub const FOLDER_NOTE: &str =
    "Glossarion can only see folders it made in your Drive, so type a folder name; it is created if missing.";

#[derive(Debug, Clone)]
pub struct OAuthClient {
    pub client_id: String,
    pub client_secret: String,
}

impl OAuthClient {
    pub fn builtin() -> Self {
        Self {
            client_id: BUILTIN_DESKTOP_CLIENT_ID.into(),
            client_secret: BUILTIN_DESKTOP_CLIENT_SECRET.into(),
        }
    }

    /// The user's own client when an id is given, else the built-in one.
    pub fn from_settings(own_id: &str, own_secret: &str, use_own: bool) -> Option<Self> {
        if use_own {
            let id = own_id.trim();
            if id.is_empty() {
                return None;
            }
            return Some(Self { client_id: id.into(), client_secret: own_secret.trim().into() });
        }
        Some(Self::builtin())
    }
}

pub fn normalize_mode(mode: &str) -> &'static str {
    let m = mode.trim().to_ascii_lowercase();
    MODES.iter().find(|(v, _)| *v == m).map(|(v, _)| *v).unwrap_or(MODE_COMPILED)
}

/// `"Books/Glossarion"` -> `["Books", "Glossarion"]`; empty -> `["Glossarion"]`.
pub fn folder_parts(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    for raw in text.replace('\\', "/").split('/') {
        let part = raw.trim();
        if part.is_empty() || part == "." || part == ".." {
            continue;
        }
        parts.push(part.chars().take(255).collect::<String>());
    }
    if parts.is_empty() {
        parts.push(DEFAULT_FOLDER.to_string());
    }
    parts
}

/// Temp, lock and OS clutter files (and VCS / cache folders) a sync never uploads.
pub fn is_skipped_name(name: &str) -> bool {
    let low = name.to_lowercase();
    const NAMES: &[&str] = &["thumbs.db", "desktop.ini", ".ds_store", "__pycache__", ".cache", ".git", ".svn"];
    const SUFFIXES: &[&str] = &[".tmp", ".temp", ".part", ".partial", ".crdownload", ".lock", ".lck", ".swp", ".swx", ".bak~"];
    const PREFIXES: &[&str] = &["~$", ".~lock.", ".#"];
    if NAMES.contains(&low.as_str())
        || SUFFIXES.iter().any(|s| low.ends_with(s))
        || PREFIXES.iter().any(|p| low.starts_with(p))
    {
        return true;
    }
    low.starts_with('.') && low.contains(".tmp")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanItem {
    pub local: PathBuf,
    /// The remote path below the chosen folder, the file name last.
    pub parts: Vec<String>,
    /// "compiled" | "output" | "raw"
    pub role: &'static str,
}

impl SyncPlan {
    /// The one zip of a full mode's upload: it stands for the book's own folder (and has that folder's name).
    pub fn zip_name(&self) -> String {
        format!("{}.zip", self.folders.first().and_then(|f| f.first()).map_or("Book", String::as_str))
    }
}

#[derive(Debug, Clone, Default)]
pub struct SyncPlan {
    pub mode: String,
    pub items: Vec<PlanItem>,
    /// Remote folder paths to ensure, parents first.
    pub folders: Vec<Vec<String>>,
    pub skipped: Vec<PathBuf>,
}

fn is_link(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false)
}

fn inside(path: &Path, root: &Path) -> bool {
    path.starts_with(root)
}

/// The compiled EPUB / PDF files directly in `folder`.
pub fn compiled_files_in(folder: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(folder) {
        for e in rd.flatten() {
            let p = e.path();
            let ext = p
                .extension()
                .map(|x| x.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            let name = e.file_name().to_string_lossy().to_string();
            if p.is_file() && !is_link(&p) && (ext == "epub" || ext == "pdf") && !is_skipped_name(&name) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// What one book's sync uploads, and where (local only; nothing touches the network).
pub fn plan_sync(
    mode: &str,
    output_folder: &Path,
    compiled: &[PathBuf],
    source_file: Option<&Path>,
    glossary_folder: Option<&Path>,
) -> SyncPlan {
    let mode = normalize_mode(mode);
    let mut plan = SyncPlan { mode: mode.to_string(), ..Default::default() };
    let mut comp: Vec<PathBuf> = Vec::new();
    for p in compiled {
        if p.is_file() && !comp.contains(p) {
            comp.push(p.clone());
        }
    }
    if mode == MODE_COMPILED {
        for p in &comp {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            plan.items.push(PlanItem { local: p.clone(), parts: vec![name], role: "compiled" });
        }
        return plan;
    }
    if !output_folder.is_dir() {
        return plan;
    }
    let root = output_folder.to_path_buf();
    let real_root = std::fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
    let top = root
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Book".into());
    plan.folders.push(vec![top.clone()]);
    // the book's own folder holds its output folder, Glossary and RAW
    let output = vec![top.clone(), top.clone()];
    plan.folders.push(output.clone());
    walk(&root, &real_root, &output, "output", &mut plan);
    if let Some(folder) = glossary_folder.filter(|f| f.is_dir() && !inside(f, &root)) {
        let book = folder.file_name().map_or_else(|| top.clone(), |n| n.to_string_lossy().into_owned());
        let base = vec![top.clone(), GLOSSARY_FOLDER.to_string(), book];
        let real = std::fs::canonicalize(folder).unwrap_or_else(|_| folder.to_path_buf());
        plan.folders.push(base.clone());
        walk(folder, &real, &base, "glossary", &mut plan);
    }
    for p in &comp {
        if !inside(p, &root) {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            plan.items.push(PlanItem { local: p.clone(), parts: vec![top.clone(), top.clone(), name], role: "compiled" });
        }
    }
    if mode == MODE_FULL_RAW {
        if let Some(src) = source_file {
            if src.is_file() && !is_link(src) {
                plan.folders.push(vec![top.clone(), RAW_FOLDER.into()]);
                let name = src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                plan.items.push(PlanItem {
                    local: src.to_path_buf(),
                    parts: vec![top.clone(), RAW_FOLDER.into(), name],
                    role: "raw",
                });
            }
        }
    }
    plan
}

fn walk(dir: &Path, real_root: &Path, remote: &[String], role: &'static str, plan: &mut SyncPlan) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let path = e.path();
        let name = e.file_name().to_string_lossy().into_owned();
        let real = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if is_skipped_name(&name) || is_link(&path) || !real.starts_with(real_root) {
            plan.skipped.push(path);
            continue;
        }
        let mut next = remote.to_vec();
        next.push(name);
        if path.is_dir() {
            plan.folders.push(next.clone());
            walk(&path, real_root, &next, role, plan);
        } else if path.is_file() {
            plan.items.push(PlanItem { local: path, parts: next, role });
        }
    }
}

// ---- OAuth ---------------------------------------------------------------------------------------

/// `(verifier, S256 challenge)`
pub fn make_pkce() -> (String, String) {
    let mut bytes = [0u8; 48];
    rand::rng().fill_bytes(&mut bytes);
    let verifier = URL_SAFE_NO_PAD.encode(bytes);
    let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
    (verifier, challenge)
}

pub fn random_state() -> String {
    let mut bytes = [0u8; 32];
    rand::rng().fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

pub fn authorization_url(client: &OAuthClient, redirect_uri: &str, challenge: &str, state: &str) -> Result<String> {
    let mut url = url::Url::parse(AUTH_URL)?;
    url.query_pairs_mut()
        .append_pair("client_id", &client.client_id)
        .append_pair("redirect_uri", redirect_uri)
        .append_pair("response_type", "code")
        .append_pair("scope", SCOPE)
        .append_pair("code_challenge", challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("state", state)
        .append_pair("access_type", "offline")
        .append_pair("prompt", "consent");
    Ok(url.to_string())
}

#[derive(Debug, Clone)]
pub struct Tokens {
    pub refresh_token: String,
    pub access_token: String,
    pub expires_in: u64,
}

/// "sign_in" errors mean Google says the grant is no longer valid: the user must sign in again.
#[derive(Debug)]
pub struct SignInRequired;

impl std::fmt::Display for SignInRequired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Google Drive needs you to connect your account again.")
    }
}

impl std::error::Error for SignInRequired {}

pub fn is_sign_in_required(err: &anyhow::Error) -> bool {
    err.downcast_ref::<SignInRequired>().is_some()
}

async fn token_request(http: &reqwest::Client, client: &OAuthClient, extra: &[(&str, &str)]) -> Result<Value> {
    let mut form: Vec<(&str, &str)> = vec![("client_id", client.client_id.as_str())];
    if !client.client_secret.is_empty() {
        form.push(("client_secret", client.client_secret.as_str()));
    }
    form.extend_from_slice(extra);
    let resp = http
        .post(TOKEN_URL)
        .form(&form)
        .send()
        .await
        .map_err(|_| anyhow!("Google's sign-in service did not answer."))?;
    let status = resp.status().as_u16();
    let payload: Value = resp.json().await.unwrap_or(Value::Null);
    if status >= 500 {
        bail!("Google's sign-in service is temporarily unavailable.");
    }
    if status != 200 || payload.get("access_token").and_then(|v| v.as_str()).is_none() {
        if payload.get("error").and_then(|v| v.as_str()) == Some("invalid_grant") {
            return Err(SignInRequired.into());
        }
        bail!("Google Drive needs you to connect your account again.");
    }
    Ok(payload)
}

pub async fn exchange_code(
    http: &reqwest::Client,
    client: &OAuthClient,
    code: &str,
    verifier: &str,
    redirect_uri: &str,
) -> Result<Tokens> {
    let p = token_request(
        http,
        client,
        &[
            ("grant_type", "authorization_code"),
            ("code", code),
            ("code_verifier", verifier),
            ("redirect_uri", redirect_uri),
        ],
    )
    .await?;
    let refresh = p.get("refresh_token").and_then(|v| v.as_str()).unwrap_or("").to_string();
    if refresh.is_empty() {
        bail!("Google did not return a Drive refresh token.");
    }
    Ok(Tokens {
        refresh_token: refresh,
        access_token: p.get("access_token").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        expires_in: p.get("expires_in").and_then(|v| v.as_u64()).unwrap_or(3600),
    })
}

/// A fresh access token for a stored refresh token.
pub async fn refresh_access_token(http: &reqwest::Client, client: &OAuthClient, refresh: &str) -> Result<String> {
    let p = token_request(http, client, &[("grant_type", "refresh_token"), ("refresh_token", refresh)]).await?;
    Ok(p.get("access_token").and_then(|v| v.as_str()).unwrap_or("").to_string())
}

pub async fn revoke(http: &reqwest::Client, token: &str) -> bool {
    match http.post(REVOKE_URL).form(&[("token", token)]).send().await {
        Ok(r) => r.status().is_success(),
        Err(_) => false,
    }
}

/// Bind the loopback listener Google redirects to: `(listener, redirect_uri)`.
pub async fn bind_loopback() -> Result<(TcpListener, String)> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.context("Could not open the sign-in listener")?;
    let port = listener.local_addr()?.port();
    Ok((listener, format!("http://127.0.0.1:{port}")))
}

/// Wait for Google's redirect and return the authorization code (state checked).
pub async fn wait_for_code(listener: TcpListener, state: &str, timeout: Duration) -> Result<String> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            bail!("Google Drive sign-in timed out. Try again.");
        }
        let (mut socket, _) = tokio::time::timeout(remaining, listener.accept())
            .await
            .map_err(|_| anyhow!("Google Drive sign-in timed out. Try again."))??;
        let mut buf = vec![0u8; 8192];
        let n = match tokio::time::timeout(Duration::from_secs(10), socket.read(&mut buf)).await {
            Ok(Ok(n)) => n,
            _ => continue,
        };
        let request = String::from_utf8_lossy(&buf[..n]).to_string();
        let target = request
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .unwrap_or("/")
            .to_string();
        let parsed = url::Url::parse(&format!("http://127.0.0.1{target}"));
        let (body, outcome) = match parsed {
            Ok(u) => {
                let q: Vec<(String, String)> = u.query_pairs().map(|(k, v)| (k.into_owned(), v.into_owned())).collect();
                let get = |k: &str| q.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.clone());
                if let Some(err) = get("error") {
                    let msg = if err == "access_denied" {
                        "Google Drive sign-in was cancelled.".to_string()
                    } else {
                        "Google sign-in did not complete. Try again.".to_string()
                    };
                    ("Sign-in was not completed. You can close this tab.", Some(Err(msg)))
                } else if let Some(code) = get("code") {
                    if get("state").as_deref() != Some(state) {
                        (
                            "Sign-in could not be verified. You can close this tab.",
                            Some(Err("Google sign-in could not be verified. Try again.".to_string())),
                        )
                    } else {
                        ("Glossarion is connected to Google Drive. You can close this tab.", Some(Ok(code)))
                    }
                } else {
                    ("", None)
                }
            }
            Err(_) => ("", None),
        };
        let html = format!(
            "<!doctype html><meta charset=utf-8><title>Glossarion</title><body style=\"font-family:sans-serif;padding:2em\"><p>{body}</p></body>"
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            html.len(),
            html
        );
        let _ = socket.write_all(resp.as_bytes()).await;
        let _ = socket.shutdown().await;
        match outcome {
            Some(Ok(code)) => return Ok(code),
            Some(Err(msg)) => bail!("{msg}"),
            None => continue, // a favicon request or similar: keep waiting
        }
    }
}

// ---- Drive REST ------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DriveFile {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default, rename = "mimeType")]
    pub mime: String,
    #[serde(default, rename = "md5Checksum")]
    pub md5: String,
    #[serde(default)]
    pub trashed: bool,
    #[serde(default)]
    pub parents: Vec<String>,
}

pub fn drive_q_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\'', "\\'")
}

pub fn file_md5(bytes: &[u8]) -> String {
    let digest = Md5::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn mime_for(path: &Path) -> &'static str {
    crate::share::guess_mime(&path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())
}

pub struct DriveClient {
    http: reqwest::Client,
    token: std::sync::Mutex<String>,
    renewal: Option<(OAuthClient, String)>,
}

/// A dropped connection or a busy server: the same step is tried again after these waits.
#[cfg(not(test))]
const RETRY_WAITS: &[Duration] = &[
    Duration::from_secs(1),
    Duration::from_secs(2),
    Duration::from_secs(4),
    Duration::from_secs(8),
    Duration::from_secs(15),
];
#[cfg(test)]
const RETRY_WAITS: &[Duration] = &[Duration::from_millis(5); 5];

/// Drive could not be reached after every retry: the next file would fail the same way.
#[derive(Debug)]
struct ConnectionLost;

impl std::fmt::Display for ConnectionLost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "The connection to Google Drive kept breaking. Sync again to send the rest; files that arrived are not sent twice.",
        )
    }
}

impl std::error::Error for ConnectionLost {}

fn connection_lost(e: anyhow::Error) -> anyhow::Error {
    if e.is::<reqwest::Error>() { anyhow::Error::new(ConnectionLost) } else { e }
}

fn may_retry(answer: &Result<reqwest::Response>) -> bool {
    match answer {
        Ok(resp) => resp.status().as_u16() == 429 || resp.status().is_server_error(),
        Err(e) => e.is::<reqwest::Error>(),
    }
}

fn api_error(status: u16, action: &str) -> anyhow::Error {
    match status {
        401 => anyhow::Error::new(SignInRequired),
        403 => anyhow!("Google Drive refused to {action} (permission or quota)."),
        404 => anyhow!("Google Drive no longer has that file."),
        429 => anyhow!("Google Drive is busy (too many requests). Try again later."),
        s if s >= 500 => anyhow!("Google Drive could not {action} right now (HTTP {s})."),
        s => anyhow!("Google Drive could not {action} (HTTP {s})."),
    }
}

impl DriveClient {
    pub fn new(http: reqwest::Client, token: String) -> Self {
        Self { http, token: std::sync::Mutex::new(token), renewal: None }
    }

    /// Gets a new access token when Google ends this one (after an hour), so a long sync goes on.
    pub fn renewing(mut self, client: OAuthClient, refresh: String) -> Self {
        self.renewal = Some((client, refresh));
        self
    }

    fn token(&self) -> String {
        self.token.lock().map(|t| t.clone()).unwrap_or_default()
    }

    async fn send_once(&self, request: &reqwest::RequestBuilder) -> Result<reqwest::Response> {
        let copy = || request.try_clone().ok_or_else(|| anyhow!("The request cannot be repeated."));
        let resp = copy()?.bearer_auth(self.token()).send().await?;
        let Some((client, refresh)) = self.renewal.as_ref().filter(|_| resp.status().as_u16() == 401) else {
            return Ok(resp);
        };
        let fresh = refresh_access_token(&self.http, client, refresh).await?;
        if let Ok(mut token) = self.token.lock() {
            token.clone_from(&fresh);
        }
        Ok(copy()?.bearer_auth(fresh).send().await?)
    }

    /// One request; with `again` (it is safe to repeat) a dropped connection or a busy server gets more tries.
    async fn send(&self, request: reqwest::RequestBuilder, again: bool) -> Result<reqwest::Response> {
        let mut waits = if again { RETRY_WAITS } else { &[] }.iter();
        loop {
            let answer = self.send_once(&request).await;
            if !may_retry(&answer) {
                return answer;
            }
            match waits.next() {
                Some(wait) => tokio::time::sleep(*wait).await,
                None => return answer.map_err(connection_lost),
            }
        }
    }

    /// Sends the whole file to its upload address. After a dropped connection Drive is asked how much of it arrived,
    /// so a file that did arrive is not sent again and no second copy is made.
    async fn put_all(&self, location: &str, mime: &str, bytes: bytes::Bytes) -> Result<reqwest::Response> {
        let size = bytes.len();
        let mut waits = RETRY_WAITS.iter();
        let mut request = self.http.put(location).header(reqwest::header::CONTENT_TYPE, mime).body(bytes.clone());
        loop {
            let answer = self.send_once(&request).await;
            if let Ok(resp) = &answer {
                let status = resp.status().as_u16();
                if status == 308 {
                    // "bytes=0-99": the first 100 bytes are there; no header: none
                    let have = resp
                        .headers()
                        .get(reqwest::header::RANGE)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.rsplit('-').next()?.parse::<usize>().ok())
                        .map_or(0, |last| last + 1);
                    if have >= size {
                        bail!("Google Drive did not finish the upload.");
                    }
                    request = self
                        .http
                        .put(location)
                        .header(reqwest::header::CONTENT_TYPE, mime)
                        .header(reqwest::header::CONTENT_RANGE, format!("bytes {have}-{}/{size}", size - 1))
                        .body(bytes.slice(have..));
                    if waits.next().is_none() {
                        return answer.map_err(connection_lost);
                    }
                    continue;
                }
                if !may_retry(&answer) {
                    return if status == 200 || status == 201 { answer } else { Err(api_error(status, "upload the file")) };
                }
            } else if !may_retry(&answer) {
                return answer;
            }
            let Some(wait) = waits.next() else {
                return match answer {
                    Ok(resp) => Err(api_error(resp.status().as_u16(), "upload the file")),
                    Err(e) => Err(connection_lost(e)),
                };
            };
            tokio::time::sleep(*wait).await;
            request = self
                .http
                .put(location)
                .header(reqwest::header::CONTENT_RANGE, format!("bytes */{size}"))
                .body(bytes::Bytes::new());
        }
    }

    async fn find_in_folder(&self, name: &str, parent: &str, folder: bool) -> Result<Option<DriveFile>> {
        let mime_clause = if folder {
            format!("mimeType = '{FOLDER_MIME}'")
        } else {
            format!("mimeType != '{FOLDER_MIME}'")
        };
        let q = format!(
            "name = '{}' and {mime_clause} and '{}' in parents and trashed = false",
            drive_q_escape(name),
            drive_q_escape(parent)
        );
        let fields = format!("files({FILE_FIELDS})");
        let resp = self.send(self.http.get(format!("{API_BASE}/files"))
            .query(&[
                ("q", q.as_str()),
                ("fields", fields.as_str()),
                ("pageSize", "10"),
                ("spaces", "drive"),
            ]), true).await?;
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(api_error(status, "look for a file"));
        }
        let payload: Value = resp.json().await?;
        let first = payload
            .get("files")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .cloned();
        match first {
            Some(v) => Ok(serde_json::from_value::<DriveFile>(v).ok()),
            None => Ok(None),
        }
    }

    pub async fn get_file(&self, id: &str) -> Result<Option<DriveFile>> {
        if !valid_id(id) {
            return Ok(None);
        }
        let resp = self.send(self.http.get(format!("{API_BASE}/files/{id}"))
            .query(&[("fields", FILE_FIELDS)]), true).await?;
        let status = resp.status().as_u16();
        if status == 404 {
            return Ok(None);
        }
        if status != 200 {
            return Err(api_error(status, "read a file"));
        }
        Ok(resp.json::<DriveFile>().await.ok())
    }

    async fn create_folder(&self, name: &str, parent: &str) -> Result<String> {
        let resp = self.send(self.http.post(format!("{API_BASE}/files"))
            .query(&[("fields", "id")])
            .json(&json!({ "name": name, "mimeType": FOLDER_MIME, "parents": [parent] })), false).await?;
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(api_error(status, "create a folder"));
        }
        let payload: Value = resp.json().await?;
        let id = payload.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if !valid_id(&id) {
            bail!("Google Drive did not return a folder ID.");
        }
        Ok(id)
    }

    /// The id of the folder path below My Drive, creating what is missing. `known` is the caller's
    /// remembered path -> id map (updated); `created` counts the folders made.
    pub async fn ensure_folder_path(
        &self,
        parts: &[String],
        known: &mut Map<String, Value>,
        created: &mut usize,
    ) -> Result<String> {
        let mut parent = "root".to_string();
        let mut key = String::from("folder:");
        for part in parts {
            key.push('/');
            key.push_str(part);
            if let Some(id) = known.get(&key).and_then(|v| v.as_str()) {
                if let Some(f) = self.get_file(id).await? {
                    if !f.trashed && f.mime == FOLDER_MIME {
                        parent = id.to_string();
                        continue;
                    }
                }
            }
            let id = match self.find_in_folder(part, &parent, true).await? {
                Some(f) => f.id,
                None => {
                    *created += 1;
                    self.create_folder(part, &parent).await?
                }
            };
            known.insert(key.clone(), Value::String(id.clone()));
            parent = id;
        }
        Ok(parent)
    }

    /// Resumable upload of the whole file in one request. `existing`: update that file in place.
    pub async fn upload_file(
        &self,
        local: &Path,
        name: &str,
        parent: &str,
        existing: Option<&str>,
        bytes: Vec<u8>,
    ) -> Result<String> {
        let mime = mime_for(local);
        let init = match existing {
            Some(id) if valid_id(id) => self.http.patch(format!("{UPLOAD_BASE}/files/{id}?uploadType=resumable&fields=id"))
                .header("X-Upload-Content-Type", mime)
                .json(&json!({})),
            _ => self.http.post(format!("{UPLOAD_BASE}/files?uploadType=resumable&fields=id"))
                .header("X-Upload-Content-Type", mime)
                .json(&json!({ "name": name, "parents": [parent], "mimeType": mime })),
        };
        let resp = self.send(init, true).await?;
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(api_error(status, "start the upload"));
        }
        let location = resp
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        if !location.starts_with("https://www.googleapis.com/") {
            bail!("Google Drive did not return an upload address.");
        }
        let put = self.put_all(&location, mime, bytes.into()).await?;
        let payload: Value = put.json().await?;
        let id = payload.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if !valid_id(&id) {
            bail!("Google Drive did not return a file ID.");
        }
        Ok(id)
    }

    /// Make a file readable by anyone with the link (Viewer) and return its web link.
    pub async fn share_anyone(&self, id: &str) -> Result<String> {
        if !valid_id(id) {
            bail!("Google Drive did not return a file ID.");
        }
        let resp = self.send(self.http.post(format!("{API_BASE}/files/{id}/permissions"))
            .json(&json!({ "role": "reader", "type": "anyone" })), true).await?;
        let status = resp.status().as_u16();
        if status != 200 {
            return Err(api_error(status, "share the file"));
        }
        Ok(format!("https://drive.google.com/file/d/{id}/view?usp=sharing"))
    }

    /// Move a shared file to Trash (the only delete a `drive.file` app is asked to do).
    pub async fn trash(&self, id: &str) -> Result<bool> {
        if !valid_id(id) {
            return Ok(false);
        }
        let resp = self.send(self.http.patch(format!("{API_BASE}/files/{id}"))
            .json(&json!({ "trashed": true })), true).await?;
        let status = resp.status().as_u16();
        if status == 404 {
            return Ok(false);
        }
        if status != 200 {
            return Err(api_error(status, "delete the file"));
        }
        Ok(true)
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SyncResult {
    pub mode: String,
    pub label: String,
    pub uploaded: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub failed: usize,
    pub folders_created: usize,
    pub errors: Vec<String>,
    pub error: String,
    pub sign_in_lost: bool,
    pub started: f64,
    pub finished: f64,
}

impl SyncResult {
    pub fn ok(&self) -> bool {
        self.error.is_empty() && self.failed == 0
    }

    pub fn summary(&self) -> String {
        if !self.error.is_empty() {
            return self.error.clone();
        }
        let mut counts = vec![
            format!("{} new", self.uploaded),
            format!("{} updated", self.updated),
            format!("{} unchanged", self.unchanged),
        ];
        if self.failed > 0 {
            counts.push(format!("{} failed", self.failed));
        }
        counts.join(", ")
    }
}

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Carry out one plan. `state` is the caller-owned map of remembered ids (folders and files); it is
/// updated in place and the caller stores it. `log` receives one line per file.
pub async fn run_plan(
    client: &DriveClient,
    plan: &SyncPlan,
    base_folder: &[String],
    state: &mut Map<String, Value>,
    label: &str,
    log: &mut (dyn FnMut(String) + Send),
) -> SyncResult {
    let mut res = SyncResult {
        mode: plan.mode.clone(),
        label: label.to_string(),
        started: now(),
        ..Default::default()
    };
    macro_rules! fail_early {
        ($e:expr) => {{
            let e: anyhow::Error = $e;
            res.sign_in_lost = is_sign_in_required(&e);
            res.error = e.to_string();
            res.finished = now();
            return res;
        }};
    }
    let base_id = match client.ensure_folder_path(base_folder, state, &mut res.folders_created).await {
        Ok(id) => id,
        Err(e) => fail_early!(e),
    };
    // remote folder tuple -> id
    let mut folder_ids: Map<String, Value> = Map::new();
    folder_ids.insert(String::new(), Value::String(base_id.clone()));
    let mut done_folders: HashSet<String> = HashSet::new();
    for parts in &plan.folders {
        let mut parent = base_id.clone();
        let mut key = String::new();
        for part in parts {
            key.push('/');
            key.push_str(part);
            if let Some(id) = folder_ids.get(&key).and_then(|v| v.as_str()) {
                parent = id.to_string();
                continue;
            }
            let state_key = format!("folder:{}/{}", base_folder.join("/"), key.trim_start_matches('/'));
            let mut found: Option<String> = None;
            if let Some(id) = state.get(&state_key).and_then(|v| v.as_str()) {
                if let Ok(Some(f)) = client.get_file(id).await {
                    if !f.trashed && f.mime == FOLDER_MIME {
                        found = Some(id.to_string());
                    }
                }
            }
            let id = match found {
                Some(id) => id,
                None => {
                    let existing = match client.find_in_folder(part, &parent, true).await {
                        Ok(v) => v,
                        Err(e) => fail_early!(e),
                    };
                    match existing {
                        Some(f) => f.id,
                        None => match client.create_folder(part, &parent).await {
                            Ok(id) => {
                                res.folders_created += 1;
                                id
                            }
                            Err(e) => fail_early!(e),
                        },
                    }
                }
            };
            state.insert(state_key, Value::String(id.clone()));
            folder_ids.insert(key.clone(), Value::String(id.clone()));
            done_folders.insert(key.clone());
            parent = id;
        }
    }
    for item in &plan.items {
        let name = item.parts.last().cloned().unwrap_or_default();
        let parent_parts = &item.parts[..item.parts.len().saturating_sub(1)];
        let mut key = String::new();
        for p in parent_parts {
            key.push('/');
            key.push_str(p);
        }
        let parent = folder_ids.get(&key).and_then(|v| v.as_str()).unwrap_or(&base_id).to_string();
        let bytes = match tokio::fs::read(&item.local).await {
            Ok(b) => b,
            Err(e) => {
                res.failed += 1;
                res.errors.push(format!("{name}: could not read the file ({e})"));
                continue;
            }
        };
        let local_md5 = file_md5(&bytes);
        let file_key = format!("file:{}/{}", base_folder.join("/"), item.parts.join("/"));
        let mut target: Option<DriveFile> = None;
        if let Some(id) = state.get(&file_key).and_then(|v| v.as_str()) {
            if let Ok(Some(f)) = client.get_file(id).await {
                if !f.trashed && f.parents.iter().any(|p| *p == parent) {
                    target = Some(f);
                }
            }
        }
        if target.is_none() {
            match client.find_in_folder(&name, &parent, false).await {
                Ok(Some(f)) => target = Some(f),
                Ok(None) => {}
                Err(e) => {
                    if is_sign_in_required(&e) || e.is::<ConnectionLost>() {
                        res.sign_in_lost = is_sign_in_required(&e);
                        res.error = e.to_string();
                        res.finished = now();
                        return res;
                    }
                    res.failed += 1;
                    res.errors.push(format!("{name}: {e}"));
                    continue;
                }
            }
        }
        if let Some(f) = &target {
            if !f.md5.is_empty() && f.md5 == local_md5 {
                res.unchanged += 1;
                state.insert(file_key, Value::String(f.id.clone()));
                continue;
            }
        }
        let existing_id = target.as_ref().map(|f| f.id.clone());
        log(format!("Drive upload: {name} ({} bytes)", bytes.len()));
        match client
            .upload_file(&item.local, &name, &parent, existing_id.as_deref(), bytes)
            .await
        {
            Ok(id) => {
                if existing_id.is_some() {
                    res.updated += 1;
                } else {
                    res.uploaded += 1;
                }
                state.insert(file_key, Value::String(id));
            }
            Err(e) => {
                if is_sign_in_required(&e) || e.is::<ConnectionLost>() {
                    res.sign_in_lost = is_sign_in_required(&e);
                    res.error = e.to_string();
                    res.finished = now();
                    return res;
                }
                res.failed += 1;
                res.errors.push(format!("{name}: {e}"));
            }
        }
    }
    res.finished = now();
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_normalize_to_known_values() {
        assert_eq!(normalize_mode("FULL"), "full");
        assert_eq!(normalize_mode("full_raw"), "full_raw");
        assert_eq!(normalize_mode("nonsense"), "compiled");
    }

    #[test]
    fn folder_names_split_into_safe_parts() {
        assert_eq!(folder_parts("Books/Glossarion"), vec!["Books", "Glossarion"]);
        assert_eq!(folder_parts("..\\a//./b"), vec!["a", "b"]);
        assert_eq!(folder_parts(""), vec!["Glossarion"]);
    }

    #[test]
    fn clutter_is_skipped() {
        for n in ["Thumbs.db", ".DS_Store", "x.tmp", "~$doc.docx", ".git", ".name.json.abc.tmp", "a.lock"] {
            assert!(is_skipped_name(n), "{n}");
        }
        assert!(!is_skipped_name("book.epub"));
        assert!(!is_skipped_name("chapter_0001.html"));
    }

    #[test]
    fn pkce_challenge_matches_the_verifier() {
        let (v, c) = make_pkce();
        assert_eq!(c, URL_SAFE_NO_PAD.encode(Sha256::digest(v.as_bytes())));
        assert!(v.len() >= 43);
    }

    #[test]
    fn auth_url_carries_the_loopback_and_scope() {
        let url = authorization_url(&OAuthClient::builtin(), "http://127.0.0.1:5555", "chal", "st").unwrap();
        assert!(url.starts_with(AUTH_URL));
        assert!(url.contains("redirect_uri=http%3A%2F%2F127.0.0.1%3A5555"));
        assert!(url.contains("code_challenge_method=S256"));
        assert!(url.contains("drive.file"));
    }

    #[test]
    fn md5_is_lowercase_hex() {
        assert_eq!(file_md5(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(file_md5(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
    }

    #[test]
    fn q_strings_are_escaped() {
        assert_eq!(drive_q_escape("it's a\\b"), "it\\'s a\\\\b");
    }

    #[test]
    fn plan_for_compiled_mode_lists_only_compiled_files() {
        let dir = tempfile::tempdir().unwrap();
        let epub = dir.path().join("Book.epub");
        std::fs::write(&epub, b"x").unwrap();
        std::fs::write(dir.path().join("chapter.html"), b"y").unwrap();
        let compiled = compiled_files_in(dir.path());
        assert_eq!(compiled, vec![epub.clone()]);
        let plan = plan_sync("compiled", dir.path(), &compiled, None, None);
        assert_eq!(plan.items.len(), 1);
        assert_eq!(plan.items[0].parts, vec!["Book.epub"]);
    }

    #[test]
    fn plan_for_full_raw_mode_walks_the_folder_and_adds_the_raw_file() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("MyBook");
        std::fs::create_dir_all(out.join("images")).unwrap();
        std::fs::write(out.join("a.html"), b"a").unwrap();
        std::fs::write(out.join("images").join("c.png"), b"c").unwrap();
        std::fs::write(out.join("x.tmp"), b"t").unwrap();
        let src = dir.path().join("MyBook.epub");
        std::fs::write(&src, b"raw").unwrap();
        let own = dir.path().join("Glossary").join("MyBook");
        std::fs::create_dir_all(own.join("Backups")).unwrap();
        std::fs::write(own.join("MyBook_glossary.csv"), b"own").unwrap();
        std::fs::write(own.join("Backups").join("old.json"), b"[]").unwrap();
        std::fs::write(own.join("p.json.lock"), b"").unwrap();
        let plan = plan_sync("full_raw", &out, &[], Some(&src), Some(&own));
        let glossary: Vec<String> = plan.items.iter().filter(|i| i.role == "glossary").map(|i| i.parts.join("/")).collect();
        assert_eq!(glossary.len(), 2);
        assert!(glossary.contains(&"MyBook/Glossary/MyBook/MyBook_glossary.csv".to_string()));
        assert!(glossary.contains(&"MyBook/Glossary/MyBook/Backups/old.json".to_string()));
        assert_eq!(plan.folders[0], vec!["MyBook"]);
        assert!(plan_sync("compiled", &out, &[], None, Some(&own)).items.is_empty());
        let remote: Vec<String> = plan.items.iter().map(|i| i.parts.join("/")).collect();
        assert!(remote.contains(&"MyBook/MyBook/a.html".to_string()));
        assert!(remote.contains(&"MyBook/MyBook/images/c.png".to_string()));
        assert!(remote.contains(&"MyBook/RAW/MyBook.epub".to_string()));
        assert!(!remote.iter().any(|r| r.ends_with("x.tmp")));
        assert!(plan.folders.contains(&vec!["MyBook".to_string(), "MyBook".to_string(), "images".to_string()]));
    }

    #[tokio::test]
    async fn a_dropped_upload_asks_drive_what_arrived_and_goes_on() {
        // each script line answers one request: None drops the connection
        async fn run(script: Vec<Option<&'static str>>) -> (Result<u16>, Vec<String>) {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let url = format!("http://{}/up", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let mut seen = Vec::new();
                for answer in script {
                    let (mut sock, _) = listener.accept().await.unwrap();
                    let mut got = Vec::new();
                    let mut buf = [0u8; 4096];
                    loop {
                        let n = sock.read(&mut buf).await.unwrap();
                        got.extend_from_slice(&buf[..n]);
                        let text = String::from_utf8_lossy(&got).to_lowercase();
                        let Some(end) = text.find("\r\n\r\n") else { continue };
                        let length = text.split("content-length: ").nth(1).map_or(0, |v| v.lines().next().unwrap().parse().unwrap());
                        if n == 0 || got.len() >= end + 4 + length {
                            let range = text.split("content-range: ").nth(1).map_or("", |v| v.lines().next().unwrap());
                            seen.push(format!("{range}|{}", &text[end + 4..]));
                            break;
                        }
                    }
                    if let Some(answer) = answer {
                        let reply = format!("HTTP/1.1 {answer}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                        sock.write_all(reply.as_bytes()).await.unwrap();
                    }
                }
                seen
            });
            let client = DriveClient::new(reqwest::Client::new(), "t".into());
            let status = client.put_all(&url, "text/html", bytes::Bytes::from_static(b"0123456789")).await.map(|r| r.status().as_u16());
            let seen = tokio::time::timeout(Duration::from_secs(5), server).await.unwrap().unwrap();
            (status, seen)
        }
        // it had arrived: only asked, never sent twice
        let (status, seen) = run(vec![None, Some("200 OK")]).await;
        assert_eq!((status.unwrap(), seen), (200, vec!["|0123456789".into(), "bytes */10|".into()]));
        // half of it had arrived: only the rest goes
        let (status, seen) = run(vec![None, Some("308 Resume\r\nRange: bytes=0-3"), Some("200 OK")]).await;
        assert_eq!((status.unwrap(), seen[2].as_str()), (200, "bytes 4-9/10|456789"));
        // it keeps breaking: a plain reason, and the sync stops there
        let (status, _) = run(vec![None; 6]).await;
        assert!(status.unwrap_err().is::<ConnectionLost>());
    }
}
