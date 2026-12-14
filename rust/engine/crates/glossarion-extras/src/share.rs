//! "Share file via link": uploads to file-sharing hosts (port of `src/share_hosting*.py`).
//!
//! Providers: Litterbox, Gofile (guest account), pixeldrain (own API key), Send (end-to-end encrypted,
//! see `send.rs`), transfer.it (a browser handoff: the app never calls it, the user pastes the link back)
//! and Google Drive (see `drive.rs`). Nothing here reads or stores settings: the server passes the
//! credentials in and stores what comes back.

use anyhow::{anyhow, bail, Result};
use regex::Regex;
use reqwest::multipart::{Form, Part};
use serde::Serialize;
use serde_json::{json, Value};
use std::path::Path;

pub const PROVIDER_IDS: &[&str] = &["gdrive", "litterbox", "gofile", "send", "transferit", "pixeldrain"];

pub const LITTERBOX_API: &str = "https://litterbox.catbox.moe/resources/internals/api.php";
pub const LITTERBOX_PREFIX: &str = "https://litter.catbox.moe/";
pub const LITTERBOX_DEFAULT_TIME: &str = "72h";
/// `(value, label, lifetime in seconds)`
pub const LITTERBOX_TIMES: &[(&str, &str, u64)] = &[
    ("1h", "1 hour", 3600),
    ("12h", "12 hours", 12 * 3600),
    ("24h", "1 day", 86400),
    ("72h", "3 days", 3 * 86400),
];
pub const GOFILE_API: &str = "https://api.gofile.io";
pub const GOFILE_UPLOAD: &str = "https://upload.gofile.io/uploadfile";
pub const GOFILE_PREFIX: &str = "https://gofile.io/d/";
pub const PIXELDRAIN_API: &str = "https://pixeldrain.com/api";
pub const PIXELDRAIN_PREFIX: &str = "https://pixeldrain.com/u/";
pub const TRANSFERIT_START: &str = "https://transfer.it/start";

const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, Serialize)]
pub struct ProviderInfo {
    pub id: &'static str,
    pub label: &'static str,
    pub operator: &'static str,
    pub country: &'static str,
    pub site: &'static str,
    /// End-to-end encrypted: the service cannot read the file.
    pub e2ee: bool,
    /// false: a browser handoff (Glossarion makes no request).
    pub direct: bool,
    pub needs_api_key: bool,
    pub can_delete: bool,
    pub max_bytes: Option<u64>,
    pub retention: &'static str,
    pub at_rest_note: &'static str,
    pub terms_url: &'static str,
    pub consent_version: u32,
}

pub fn provider_info(id: &str) -> Option<ProviderInfo> {
    let info = match id {
        "litterbox" => ProviderInfo {
            id: "litterbox",
            label: "Litterbox",
            operator: "Catbox LLC",
            country: "United States",
            site: "https://litterbox.catbox.moe",
            e2ee: false,
            direct: true,
            needs_api_key: false,
            can_delete: false,
            max_bytes: Some(1000 * 1000 * 1000),
            retention: "Deleted automatically after the time chosen in the share settings (1 hour to 3 days; 3 days unless you change it). It cannot be deleted earlier, not even by you.",
            at_rest_note: "",
            terms_url: "https://catbox.moe/legal.php",
            consent_version: 1,
        },
        "transferit" => ProviderInfo {
            id: "transferit",
            label: "transfer.it",
            operator: "Mega Privacy (NZ) Limited, a MEGA group company",
            country: "New Zealand",
            site: "https://transfer.it",
            e2ee: false,
            direct: false,
            needs_api_key: false,
            can_delete: false,
            max_bytes: None,
            retention: "Free transfers last up to 90 days. Delete them on transfer.it itself; Glossarion only keeps the link.",
            at_rest_note: "transfer.it encrypts files on its servers but holds the keys (it is not zero-knowledge).",
            terms_url: "https://transfer.it",
            consent_version: 1,
        },
        "gofile" => ProviderInfo {
            id: "gofile",
            label: "Gofile",
            operator: "WOJTEK SAS",
            country: "France",
            site: "https://gofile.io",
            e2ee: false,
            direct: true,
            needs_api_key: false,
            can_delete: true,
            max_bytes: None,
            retention: "Kept while people download it; Gofile removes it after about 10 days without downloads. You can delete it from the Book page.",
            at_rest_note: "Gofile says files are encrypted at rest on its servers.",
            terms_url: "https://gofile.io/terms",
            consent_version: 1,
        },
        "send" => ProviderInfo {
            id: "send",
            label: "Send (send.vis.ee)",
            operator: "a volunteer (a hobby instance of the open-source Send project)",
            country: "",
            site: "https://send.vis.ee",
            e2ee: true,
            direct: true,
            needs_api_key: false,
            can_delete: true,
            max_bytes: Some(GIB * 5 / 2),
            retention: "Expires after at most 3 days or 20 downloads, whichever comes first. You can delete it earlier.",
            at_rest_note: "",
            terms_url: "https://github.com/timvisee/send",
            consent_version: 1,
        },
        "pixeldrain" => ProviderInfo {
            id: "pixeldrain",
            label: "pixeldrain",
            operator: "Fornaxian Technologies",
            country: "",
            site: "https://pixeldrain.com",
            e2ee: false,
            direct: true,
            needs_api_key: true,
            can_delete: true,
            max_bytes: Some(10 * 1000 * 1000 * 1000),
            retention: "Removed 60 days after the last download. You can delete it from the Book page.",
            at_rest_note: "",
            terms_url: "https://pixeldrain.com/about",
            consent_version: 1,
        },
        "gdrive" => ProviderInfo {
            id: "gdrive",
            label: "Google Drive",
            operator: "Google",
            country: "",
            site: "https://drive.google.com",
            e2ee: false,
            direct: true,
            needs_api_key: false,
            can_delete: true,
            max_bytes: Some(5_000_000_000_000),
            retention: "Uses your Drive storage. Files stay there until you move them to Trash.",
            at_rest_note: "",
            terms_url: "https://www.google.com/drive/terms-of-service/",
            consent_version: 1,
        },
        _ => return None,
    };
    Some(info)
}

pub fn all_provider_infos() -> Vec<ProviderInfo> {
    PROVIDER_IDS.iter().filter_map(|id| provider_info(id)).collect()
}

pub fn format_size(size: u64) -> String {
    let mut value = size as f64;
    for unit in ["B", "KB", "MB", "GB"] {
        if value < 1024.0 || unit == "GB" {
            return if unit == "B" {
                format!("{value:.0} {unit}")
            } else {
                format!("{value:.1} {unit}")
            };
        }
        value /= 1024.0;
    }
    format!("{value:.1} GB")
}

#[derive(Debug, Clone, Serialize)]
pub struct ConsentText {
    pub provider: String,
    pub version: u32,
    pub title: String,
    pub lines: Vec<String>,
    pub checkbox: String,
    pub confirm: String,
    pub terms_url: String,
}

/// The consent sheet for a provider (`share_hosting.consent_text`, with the device word "computer").
pub fn consent_text(id: &str, file_name: &str, size: Option<u64>) -> Result<ConsentText> {
    let info = provider_info(id).ok_or_else(|| anyhow!("Unknown sharing service"))?;
    let device = "computer";
    let mut what = if file_name.is_empty() {
        "the file you pick".to_string()
    } else {
        format!("\u{201c}{file_name}\u{201d}")
    };
    if let Some(s) = size {
        if s > 0 {
            what.push_str(&format!(" ({})", format_size(s)));
        }
    }
    let run_by = if info.operator.is_empty() {
        String::new()
    } else if info.country.is_empty() {
        format!(" {} is run by {}.", info.label, info.operator)
    } else {
        format!(" {} is run by {} ({}).", info.label, info.operator, info.country)
    };
    let mut lines: Vec<String> = Vec::new();
    if info.direct {
        lines.push(format!(
            "Share file via link sends {what} from this {device} to {}, which gives you a link.{run_by} Glossarion normally keeps everything on your {device}.",
            info.label
        ));
    } else {
        let chosen = if file_name.is_empty() { "the file".to_string() } else { what.clone() };
        lines.push(format!(
            "Share file via link opens {} in the browser.{run_by} You pick {chosen} there and upload it yourself; Glossarion sends nothing to {}.",
            info.label, info.label
        ));
    }
    lines.push("Anyone who has the link can download the file, and links can be forwarded. Share it only with people you trust.".into());
    if info.e2ee {
        lines.push(format!(
            "End-to-end encrypted: the file is encrypted on this {device} and the key is only in the link (after the #). {} cannot read the file.",
            info.label
        ));
    } else {
        let mut line = format!("Not end-to-end encrypted: {} can read the file.", info.label);
        if !info.at_rest_note.is_empty() {
            line.push(' ');
            line.push_str(info.at_rest_note);
        }
        lines.push(line);
    }
    lines.push(format!(
        "{} sees your IP address and when you upload. Glossarion's developers receive nothing: the file goes straight from your {device} to the service.",
        info.label
    ));
    lines.push(info.retention.to_string());
    if info.needs_api_key {
        lines.push(format!(
            "Uploads use your own {} account (your API key, stored in this app's settings on this {device}).",
            info.label
        ));
    }
    if info.id == "gdrive" {
        lines.push("Sign in with Google to upload to your Drive. Glossarion can access only Drive files you use with the app. Shared files are set to Anyone with the link (Viewer).".into());
    }
    lines.push(format!(
        "Only share files you have the right to share. {} removes files reported as infringing and can block your access.",
        info.label
    ));
    Ok(ConsentText {
        provider: info.id.to_string(),
        version: info.consent_version,
        title: format!("Share file via link \u{b7} {}", info.label),
        lines,
        checkbox: "I have the right to share the files I upload".into(),
        confirm: if info.direct {
            format!("Use {}", info.label)
        } else {
            format!("Open {}", info.label)
        },
        terms_url: info.terms_url.to_string(),
    })
}

/// What an upload returns. `delete_handle` holds the provider data needed to delete it later.
#[derive(Debug, Clone, Serialize, Default)]
pub struct UploadResult {
    pub url: String,
    pub remote_id: String,
    pub delete_handle: Option<Value>,
    pub expires: Option<f64>,
    pub downloads_limit: Option<u32>,
    /// A new Gofile guest token the caller should store.
    pub account_token: Option<String>,
}

pub fn guess_mime(name: &str) -> &'static str {
    let ext = Path::new(name)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "epub" => "application/epub+zip",
        "pdf" => "application/pdf",
        "zip" => "application/zip",
        "txt" | "md" => "text/plain",
        "html" | "htm" | "xhtml" => "text/html",
        "json" => "application/json",
        "csv" => "text/csv",
        "srt" | "vtt" => "text/plain",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        _ => "application/octet-stream",
    }
}

fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn file_part(bytes: Vec<u8>, name: &str) -> Result<Part> {
    Part::bytes(bytes)
        .file_name(name.to_string())
        .mime_str(guess_mime(name))
        .map_err(|e| anyhow!("{e}"))
}

async fn read_file(path: &Path) -> Result<Vec<u8>> {
    tokio::fs::read(path)
        .await
        .map_err(|e| anyhow!("Could not read the file: {e}"))
}

/// The expiry a Litterbox upload uses: one of the API's values, else the default.
pub fn litterbox_time(raw: &str) -> &'static str {
    let t = raw.trim().to_ascii_lowercase();
    LITTERBOX_TIMES
        .iter()
        .find(|(v, _, _)| *v == t)
        .map(|(v, _, _)| *v)
        .unwrap_or(LITTERBOX_DEFAULT_TIME)
}

pub async fn upload_litterbox(
    http: &reqwest::Client,
    path: &Path,
    name: &str,
    time: &str,
) -> Result<UploadResult> {
    let expiry = litterbox_time(time);
    let bytes = read_file(path).await?;
    let form = Form::new()
        .text("reqtype", "fileupload")
        .text("time", expiry.to_string())
        .part("fileToUpload", file_part(bytes, name)?);
    let resp = http.post(LITTERBOX_API).multipart(form).send().await?;
    let status = resp.status().as_u16();
    if status == 413 {
        bail!("The file is larger than Litterbox allows.");
    }
    if status == 429 {
        bail!("Litterbox is busy (too many uploads). Try again later.");
    }
    if status >= 500 {
        bail!("Litterbox could not take the upload right now (HTTP {status}).");
    }
    let body = resp.text().await.unwrap_or_default();
    let url = body.trim().to_string();
    if status != 200 || !url.starts_with(LITTERBOX_PREFIX) || url.chars().any(|c| c.is_whitespace()) {
        // The answer is not a link (e.g. a refused file type): never shown verbatim (it could be HTML).
        bail!("Litterbox did not accept the upload (HTTP {status}).");
    }
    let secs = LITTERBOX_TIMES
        .iter()
        .find(|(v, _, _)| *v == expiry)
        .map(|(_, _, s)| *s)
        .unwrap_or(0);
    Ok(UploadResult {
        remote_id: url[LITTERBOX_PREFIX.len()..].to_string(),
        url,
        delete_handle: None,
        expires: Some(now_secs() + secs as f64),
        ..Default::default()
    })
}

fn gofile_error(status: u16, payload: &Value, action: &str) -> anyhow::Error {
    let st = payload.get("status").and_then(|v| v.as_str()).unwrap_or("");
    if status == 429 || st == "error-rateLimit" {
        return anyhow!("Gofile is busy (too many requests). Try again later.");
    }
    if st == "error-limits" {
        return anyhow!("Gofile's free limits for this guest account are reached.");
    }
    if matches!(status, 401 | 403) || matches!(st, "error-auth" | "error-token" | "error-notPremium") {
        return anyhow!("Gofile did not accept the saved guest account. Try again to use a new one.");
    }
    if status == 404 || st == "error-notFound" {
        return anyhow!("Gofile no longer has this upload.");
    }
    if status >= 500 {
        return anyhow!("Gofile could not {action} right now (HTTP {status}).");
    }
    let what = if st.is_empty() { format!("HTTP {status}") } else { st.to_string() };
    anyhow!("Gofile could not {action} ({what}).")
}

/// One guest account per install: the first upload goes without a token and Gofile answers with
/// `data.guestToken`, which the caller stores and reuses.
pub async fn upload_gofile(
    http: &reqwest::Client,
    path: &Path,
    name: &str,
    token: &str,
) -> Result<UploadResult> {
    let bytes = read_file(path).await?;
    let form = Form::new().part("file", file_part(bytes, name)?);
    let mut req = http.post(GOFILE_UPLOAD).multipart(form);
    if !token.is_empty() {
        req = req.bearer_auth(token);
    }
    let resp = req.send().await?;
    let status = resp.status().as_u16();
    let payload: Value = resp.json().await.unwrap_or(Value::Null);
    let ok = payload.get("status").and_then(|v| v.as_str()) == Some("ok");
    if status != 200 || !ok {
        return Err(gofile_error(status, &payload, "take the upload"));
    }
    let data = payload.get("data").cloned().unwrap_or(Value::Null);
    let url = data.get("downloadPage").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let folder = data.get("parentFolder").and_then(|v| v.as_str()).unwrap_or("").to_string();
    if !url.starts_with(GOFILE_PREFIX) || folder.is_empty() {
        bail!("Gofile's answer did not contain a link");
    }
    let new_token = if token.is_empty() {
        data.get("guestToken").and_then(|v| v.as_str()).unwrap_or("").to_string()
    } else {
        String::new()
    };
    let used = if token.is_empty() { new_token.clone() } else { token.to_string() };
    Ok(UploadResult {
        url,
        remote_id: data.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        delete_handle: if used.is_empty() {
            None
        } else {
            Some(json!({ "folder": folder, "token": used }))
        },
        account_token: if new_token.is_empty() { None } else { Some(new_token) },
        ..Default::default()
    })
}

/// true when deleted, false when Gofile no longer had it.
pub async fn delete_gofile(http: &reqwest::Client, handle: &Value) -> Result<bool> {
    let folder = handle.get("folder").and_then(|v| v.as_str()).unwrap_or("");
    let token = handle.get("token").and_then(|v| v.as_str()).unwrap_or("");
    if folder.is_empty() || token.is_empty() {
        bail!("This Gofile link cannot be deleted from the app (no guest account saved).");
    }
    let resp = http
        .delete(format!("{GOFILE_API}/contents"))
        .bearer_auth(token)
        .json(&json!({ "contentsId": folder }))
        .send()
        .await?;
    let status = resp.status().as_u16();
    let payload: Value = resp.json().await.unwrap_or(Value::Null);
    if status == 200 && payload.get("status").and_then(|v| v.as_str()) == Some("ok") {
        return Ok(true);
    }
    if status == 404 || payload.get("status").and_then(|v| v.as_str()) == Some("error-notFound") {
        return Ok(false);
    }
    Err(gofile_error(status, &payload, "delete the upload"))
}

/// The pasted pixeldrain key without surrounding whitespace; an error when it cannot be one.
pub fn clean_pixeldrain_key(value: &str) -> Result<String> {
    let key = value.trim().to_string();
    let ok = key.len() >= 8 && key.len() <= 128 && key.bytes().all(|b| (0x21..=0x7e).contains(&b));
    if !ok {
        bail!("That does not look like a pixeldrain API key (copy it from pixeldrain > Account > API keys).");
    }
    Ok(key)
}

fn valid_file_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn pixeldrain_error(status: u16, payload: &Value, action: &str) -> anyhow::Error {
    let value = payload.get("value").and_then(|v| v.as_str()).unwrap_or("");
    if matches!(status, 401 | 403)
        || matches!(value, "authentication_required" | "authentication_failed" | "unauthorized")
    {
        return anyhow!("pixeldrain did not accept the API key. Check it in Settings.");
    }
    if status == 413 || value == "file_too_large" {
        return anyhow!("The file is larger than pixeldrain allows for this account.");
    }
    if status == 404 || value == "not_found" {
        return anyhow!("pixeldrain no longer has this file.");
    }
    if status == 429 {
        return anyhow!("pixeldrain is busy (too many requests). Try again later.");
    }
    if status >= 500 {
        return anyhow!("pixeldrain could not {action} right now (HTTP {status}).");
    }
    let what = if value.is_empty() { format!("HTTP {status}") } else { value.to_string() };
    anyhow!("pixeldrain could not {action} ({what}).")
}

pub async fn upload_pixeldrain(
    http: &reqwest::Client,
    path: &Path,
    name: &str,
    api_key: &str,
) -> Result<UploadResult> {
    if api_key.trim().is_empty() {
        bail!("Add your pixeldrain API key in Settings first.");
    }
    let bytes = read_file(path).await?;
    let mut url = url::Url::parse(&format!("{PIXELDRAIN_API}/file/"))?;
    {
        let mut segs = url
            .path_segments_mut()
            .map_err(|_| anyhow!("Bad pixeldrain URL"))?;
        segs.pop_if_empty();
        segs.push(name);
    }
    let resp = http
        .put(url)
        .basic_auth("", Some(api_key))
        .header(reqwest::header::CONTENT_TYPE, guess_mime(name))
        .body(bytes)
        .send()
        .await?;
    let status = resp.status().as_u16();
    let payload: Value = resp.json().await.unwrap_or(Value::Null);
    if status != 200 && status != 201 {
        return Err(pixeldrain_error(status, &payload, "take the upload"));
    }
    let id = payload.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
    if !valid_file_id(&id) {
        bail!("pixeldrain's answer did not contain a file id");
    }
    Ok(UploadResult {
        url: format!("{PIXELDRAIN_PREFIX}{id}"),
        remote_id: id.clone(),
        delete_handle: Some(json!({ "id": id })),
        ..Default::default()
    })
}

pub async fn delete_pixeldrain(http: &reqwest::Client, handle: &Value, api_key: &str) -> Result<bool> {
    let id = handle.get("id").and_then(|v| v.as_str()).unwrap_or("");
    if !valid_file_id(id) {
        bail!("This pixeldrain link has no file id to delete.");
    }
    let resp = http
        .delete(format!("{PIXELDRAIN_API}/file/{id}"))
        .basic_auth("", Some(api_key))
        .send()
        .await?;
    let status = resp.status().as_u16();
    if status == 200 || status == 204 {
        return Ok(true);
    }
    let payload: Value = resp.json().await.unwrap_or(Value::Null);
    if status == 404 {
        return Ok(false);
    }
    Err(pixeldrain_error(status, &payload, "delete the file"))
}

/// true when pixeldrain accepts the key (`GET /user`).
pub async fn check_pixeldrain_key(http: &reqwest::Client, api_key: &str) -> Result<bool> {
    let resp = http
        .get(format!("{PIXELDRAIN_API}/user"))
        .basic_auth("", Some(api_key))
        .send()
        .await?;
    let status = resp.status().as_u16();
    if status == 200 {
        return Ok(true);
    }
    let payload: Value = resp.json().await.unwrap_or(Value::Null);
    if matches!(status, 401 | 403) {
        return Ok(false);
    }
    Err(pixeldrain_error(status, &payload, "check the key"))
}

/// The transfer.it link in pasted text (`https://transfer.it/t/<handle>`).
pub fn parse_transferit_link(text: &str) -> Result<String> {
    let re = Regex::new(r"(?i)https://transfer\.it/t/([A-Za-z0-9_-]{6,64})/?")?;
    match re.captures(text.trim()) {
        Some(c) => Ok(format!("https://transfer.it/t/{}", &c[1])),
        None => bail!("Paste the link transfer.it shows (it starts with https://transfer.it/t/)."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn litterbox_times_fall_back_to_the_default() {
        assert_eq!(litterbox_time("24H"), "24h");
        assert_eq!(litterbox_time("1h"), "1h");
        assert_eq!(litterbox_time("2 weeks"), "72h");
        assert_eq!(litterbox_time(""), "72h");
    }

    #[test]
    fn pixeldrain_keys_are_checked() {
        assert!(clean_pixeldrain_key("  abcd1234-efgh  ").is_ok());
        assert!(clean_pixeldrain_key("short").is_err());
        assert!(clean_pixeldrain_key("has space inside key").is_err());
    }

    #[test]
    fn transferit_links_are_extracted() {
        assert_eq!(
            parse_transferit_link("here: https://transfer.it/t/AbC123xyz/ thanks").unwrap(),
            "https://transfer.it/t/AbC123xyz"
        );
        assert!(parse_transferit_link("https://example.com/t/abcdef").is_err());
        assert!(parse_transferit_link("http://transfer.it/t/abcdef").is_err());
    }

    #[test]
    fn consent_text_covers_encryption_and_retention() {
        let send = consent_text("send", "book.epub", Some(2048)).unwrap();
        assert!(send.lines.iter().any(|l| l.starts_with("End-to-end encrypted")));
        assert!(send.lines.iter().any(|l| l.contains("20 downloads")));
        let lit = consent_text("litterbox", "", None).unwrap();
        assert!(lit.lines.iter().any(|l| l.starts_with("Not end-to-end encrypted")));
        let tr = consent_text("transferit", "x.epub", None).unwrap();
        assert!(tr.lines[0].contains("opens transfer.it in the browser"));
        assert!(consent_text("nope", "", None).is_err());
    }

    #[test]
    fn mime_guesses_by_extension() {
        assert_eq!(guess_mime("a.EPUB"), "application/epub+zip");
        assert_eq!(guess_mime("a.bin"), "application/octet-stream");
    }

    #[test]
    fn sizes_are_formatted() {
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(2048), "2.0 KB");
        assert_eq!(format_size(5 * 1024 * 1024), "5.0 MB");
    }
}
