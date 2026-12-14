//! Image and video output modes: NanoGPT image / video generation and saving the media a model
//! returns (PySide6 `unified_api_client`: `_send_nanogpt`, `_send_nanogpt_image`,
//! `_send_nanogpt_video` and the media interception of `_get_response`).
//!
//! The engine passes the run's flags in [`CompletionRequest::provider_settings`]:
//! `image_output_mode` / `video_output_mode` (`1` / `0`, PySide6's `ENABLE_IMAGE_OUTPUT_MODE` /
//! `ENABLE_VIDEO_OUTPUT_MODE`), `nanogpt_video_duration` (`60s`), `nanogpt_video_resolution`
//! (`720p`) and `media_output_dir` (PySide6's `OUTPUT_DIRECTORY`).

use crate::adapter::{CompletionRequest, CompletionResponse, StreamCallback, StreamDelta};
use anyhow::{anyhow, bail, Result};
use base64::Engine;
use reqwest::Client;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The resolutions NanoGPT's video API offers (`_NANOGPT_VIDEO_RESOLUTIONS`).
pub const VIDEO_RESOLUTIONS: [&str; 4] = ["360p", "480p", "720p", "1080p"];

/// `_is_image_gen_model`: "image" in the name, or nano-banana.
pub fn is_image_gen_model(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    m.contains("image") || m.contains("nano-banana")
}

/// `_is_video_gen_model`: "video" in the name, or seedance / kling / pixverse / veo- / gemini-omni-.
pub fn is_video_gen_model(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    m.contains("video") || ["seedance", "kling", "pixverse", "veo-", "gemini-omni-"].iter().any(|a| m.contains(a))
}

/// `_clamp_nanogpt_video_resolution`: the offered resolution nearest the one asked for
/// (`4k` = 2160p, no digits = 720p; a tie goes to the smaller one).
pub fn clamp_video_resolution(value: &str) -> String {
    let text = value.trim().to_ascii_lowercase();
    if VIDEO_RESOLUTIONS.contains(&text.as_str()) {
        return text;
    }
    let digits: String = text.chars().filter(|c| c.is_ascii_digit()).collect();
    let wanted: i64 = if text == "4k" { 2160 } else { digits.parse().unwrap_or(720) };
    VIDEO_RESOLUTIONS
        .iter()
        .min_by_key(|r| {
            let n: i64 = r.trim_end_matches('p').parse().unwrap_or(0);
            ((n - wanted).abs(), n)
        })
        .map(|r| r.to_string())
        .unwrap_or_else(|| "720p".into())
}

/// `_authnan_image_size`: an authnan/ image request never asks for less than 2K.
pub fn authnan_image_size(requested: &str) -> String {
    let value = requested.trim().to_ascii_lowercase();
    if let Some(num) = value.strip_suffix('k').map(str::trim) {
        if let Ok(n) = num.parse::<f64>() {
            return if n > 2.0 { format!("{}k", n as i64) } else { "2k".into() };
        }
    }
    let parts: Vec<&str> = value.split(|c| c == 'x' || c == '*').map(str::trim).collect();
    if parts.len() == 2 {
        if let (Ok(w), Ok(h)) = (parts[0].parse::<u64>(), parts[1].parse::<u64>()) {
            if w.max(h) >= 2048 {
                return value;
            }
        }
    }
    "2k".into()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
}

fn flag(req: &CompletionRequest, key: &str) -> bool {
    req.provider_settings
        .get(key)
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

/// The media a request asks for (`_send_nanogpt`): the output mode flags, where a video model
/// always makes video and an image model an image (unless the request is a vision scan).
pub fn requested_media(req: &CompletionRequest, model: &str) -> Option<MediaKind> {
    let mut video = flag(req, "video_output_mode");
    let mut image = flag(req, "image_output_mode");
    if is_video_gen_model(model) {
        video = true;
        image = false;
    } else if is_image_gen_model(model) && !flag(req, "force_vision") {
        image = true;
    }
    if video {
        Some(MediaKind::Video)
    } else if image {
        Some(MediaKind::Image)
    } else {
        None
    }
}

/// nano-gpt.com without the API path (`NANOGPT_API_URL`, default `https://nano-gpt.com`).
pub fn nanogpt_host(base: &str) -> String {
    let mut b = base.trim().trim_end_matches('/').to_string();
    for suffix in ["/api/subscription/v1", "/api/v1", "/v1"] {
        if b.to_ascii_lowercase().ends_with(suffix) {
            b.truncate(b.len() - suffix.len());
            break;
        }
    }
    if b.is_empty() {
        "https://nano-gpt.com".into()
    } else {
        b
    }
}

fn last_user_text(req: &CompletionRequest) -> String {
    req.messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default()
}

/// The text of an image request: the last user message, else the system prompt, else
/// "Generate an image" (as `_send_nanogpt_image`).
pub fn image_prompt(req: &CompletionRequest) -> String {
    let mut prompt = last_user_text(req);
    if prompt.is_empty() {
        prompt = if !req.system_prompt.is_empty() {
            req.system_prompt.clone()
        } else {
            req.messages.iter().find(|m| m.role == "system").map(|m| m.content.clone()).unwrap_or_default()
        };
    }
    if prompt.is_empty() {
        "Generate an image".into()
    } else {
        prompt
    }
}

/// `_send_nanogpt_image`'s request body: model, prompt, size and `response_format: url`, with the
/// request's images as `imageDataUrl` (one) or `imageDataUrls` (several) for an edit.
pub fn image_body(req: &CompletionRequest, model: &str, size: &str) -> Value {
    let mut body = json!({
        "model": model,
        "prompt": image_prompt(req),
        "size": size,
        "response_format": "url",
    });
    let urls: Vec<String> = req.images.iter().map(|i| i.data_uri()).collect();
    if urls.len() == 1 {
        body["imageDataUrl"] = json!(urls[0]);
    } else if urls.len() > 1 {
        body["imageDataUrls"] = json!(urls);
    }
    body
}

/// `_send_nanogpt_video`'s request body.
pub fn video_body(req: &CompletionRequest, model: &str) -> Value {
    let mut prompt = last_user_text(req);
    if prompt.is_empty() {
        prompt = "Generate a video".into();
    }
    json!({
        "model": model,
        "prompt": prompt,
        "duration": req.setting("nanogpt_video_duration", "NANOGPT_VIDEO_DURATION", "60s"),
        "aspect_ratio": req.setting("nanogpt_video_aspect_ratio", "NANOGPT_VIDEO_ASPECT_RATIO", "16:9"),
        "resolution": clamp_video_resolution(&req.setting("nanogpt_video_resolution", "NANOGPT_VIDEO_RESOLUTION", "720p")),
    })
}

fn status(cb: Option<&StreamCallback>, text: String) {
    if let Some(cb) = cb {
        cb(StreamDelta::Status(text));
    }
}

fn response(text: String, model: &str) -> CompletionResponse {
    CompletionResponse {
        raw_text: text.clone(),
        text,
        model: model.to_string(),
        finish_reason: Some("stop".into()),
        ..Default::default()
    }
}

fn error_text(body: &str) -> String {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let msg = parsed.as_ref().and_then(|v| {
        let e = v.get("error")?;
        e.get("message").and_then(|m| m.as_str()).map(String::from).or_else(|| e.as_str().map(String::from))
    });
    msg.unwrap_or_else(|| body.chars().take(400).collect())
}

/// The image URL (or base64) of an images/generations answer.
pub fn image_result(data: &Value) -> String {
    let first = data.get("data").and_then(|d| d.as_array()).and_then(|a| a.first());
    let from_item = first
        .and_then(|i| {
            i.get("url")
                .and_then(|u| u.as_str())
                .filter(|s| !s.is_empty())
                .or_else(|| i.get("b64_json").and_then(|u| u.as_str()))
        })
        .unwrap_or("");
    if !from_item.is_empty() {
        return from_item.to_string();
    }
    data.get("url").and_then(|u| u.as_str()).unwrap_or("").to_string()
}

/// POST `/v1/images/generations` (authnan/: `/api/v1/images/generations`) on nano-gpt.com.
pub async fn send_image(
    client: &Client,
    host: &str,
    req: &CompletionRequest,
    model: &str,
    authnan: bool,
    cb: Option<&StreamCallback>,
) -> Result<CompletionResponse> {
    let (size, path) = if authnan {
        (authnan_image_size(&req.setting("nanogpt_image_size", "NANOGPT_IMAGE_SIZE", "1K")), "/api/v1/images/generations")
    } else {
        (req.setting("nanogpt_image_size", "NANOGPT_IMAGE_SIZE", "1024x1024"), "/v1/images/generations")
    };
    let url = format!("{host}{path}");
    let body = image_body(req, model, &size);
    status(cb, format!("🖼️ [NanoGPT] Generating image via {url} (model={model})"));
    let resp = client
        .post(&url)
        .bearer_auth(&req.api_key)
        .json(&body)
        .timeout(Duration::from_secs(120))
        .send()
        .await?;
    let code = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if code != 200 && code != 201 {
        let err = error_text(&text);
        if code == 451 || err.to_ascii_lowercase().contains("censorship_blocked") {
            bail!("NanoGPT image content blocked (HTTP {code}): {err}");
        }
        bail!("NanoGPT image API error (HTTP {code}): {err}");
    }
    let data: Value = serde_json::from_str(&text).map_err(|e| anyhow!("NanoGPT image: bad JSON: {e}"))?;
    let image = image_result(&data);
    status(cb, format!("✅ [NanoGPT] Image generated: {}…", image.chars().take(80).collect::<String>()));
    Ok(response(image, model))
}

/// The state of a video job (`COMPLETED` with its URL, `FAILED` with its error, else pending).
pub fn video_poll_result(data: &Value) -> Option<Result<String>> {
    let inner = data.get("data").filter(|d| !d.is_null()).unwrap_or(data);
    let state = inner.get("status").and_then(|s| s.as_str()).unwrap_or("").to_ascii_uppercase();
    if state == "COMPLETED" {
        let url = inner
            .pointer("/output/video/url")
            .and_then(|u| u.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| inner.get("videoUrl").and_then(|u| u.as_str()).filter(|s| !s.is_empty()))
            .or_else(|| inner.get("url").and_then(|u| u.as_str()).filter(|s| !s.is_empty()))
            .or_else(|| inner.pointer("/output/url").and_then(|u| u.as_str()).filter(|s| !s.is_empty()))
            .map(String::from)
            .unwrap_or_else(|| inner.to_string());
        return Some(Ok(url));
    }
    if state == "FAILED" {
        let msg = match inner.get("error") {
            Some(Value::Object(e)) => e
                .get("message")
                .or_else(|| e.get("error"))
                .and_then(|m| m.as_str())
                .map(String::from)
                .unwrap_or_else(|| Value::Object(e.clone()).to_string()),
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            _ => inner
                .get("message")
                .and_then(|m| m.as_str())
                .map(String::from)
                .unwrap_or_else(|| "Video generation failed".into()),
        };
        return Some(Err(anyhow!("NanoGPT video generation FAILED: {msg}")));
    }
    None
}

/// POST `/api/generate-video` on nano-gpt.com, then poll its status every 5 s (up to 120 times).
pub async fn send_video(
    client: &Client,
    host: &str,
    req: &CompletionRequest,
    model: &str,
    cb: Option<&StreamCallback>,
) -> Result<CompletionResponse> {
    let body = video_body(req, model);
    status(
        cb,
        format!(
            "🎬 [NanoGPT] Submitting video job (model={model}, duration={}, resolution={})",
            body["duration"].as_str().unwrap_or(""),
            body["resolution"].as_str().unwrap_or("")
        ),
    );
    let resp = client
        .post(format!("{host}/api/generate-video"))
        .header("x-api-key", &req.api_key)
        .json(&body)
        .timeout(Duration::from_secs(60))
        .send()
        .await
        .map_err(|e| anyhow!("NanoGPT video submit failed: {e}"))?;
    let code = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    if !matches!(code, 200 | 201 | 202) {
        bail!("NanoGPT video submit error (HTTP {code}): {}", error_text(&text));
    }
    let init: Value = serde_json::from_str(&text).map_err(|e| anyhow!("NanoGPT video submit failed: {e}"))?;
    let run_id = init
        .get("runId")
        .or_else(|| init.get("id"))
        .map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_string()))
        .filter(|s| !s.is_empty() && s != "null")
        .ok_or_else(|| anyhow!("NanoGPT video: no runId in response: {}", text.chars().take(200).collect::<String>()))?;
    status(cb, format!("   ✅ Job accepted – runId={run_id}"));
    let slug = model.rsplit('/').next().unwrap_or(model).to_string();
    const ATTEMPTS: usize = 120;
    for attempt in 0..ATTEMPTS {
        tokio::time::sleep(Duration::from_secs(5)).await;
        let poll = client
            .get(format!("{host}/api/generate-video/status"))
            .query(&[("runId", run_id.as_str()), ("modelSlug", slug.as_str())])
            .header("x-api-key", &req.api_key)
            .timeout(Duration::from_secs(30))
            .send()
            .await;
        let Ok(poll) = poll else { continue };
        if poll.status().as_u16() != 200 {
            status(cb, format!("   ⚠️ [NanoGPT] Poll {}: HTTP {} – retrying…", attempt + 1, poll.status().as_u16()));
            continue;
        }
        let Ok(data) = poll.json::<Value>().await else { continue };
        if let Some(done) = video_poll_result(&data) {
            let url = done?;
            status(cb, format!("✅ [NanoGPT] Video ready: {}…", url.chars().take(80).collect::<String>()));
            return Ok(response(url, model));
        }
    }
    bail!("NanoGPT video generation timed out after {}s (runId={run_id})", ATTEMPTS * 5)
}

/// Whether an answer is a media URL or a base64 data URL, and the URL (first `http` line).
pub fn media_reference(text: &str) -> Option<String> {
    let text = text.trim();
    let url = text
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("http://") || l.starts_with("https://"))
        .unwrap_or(text);
    let is_url = (url.starts_with("http://") || url.starts_with("https://")) && !url.chars().any(char::is_whitespace);
    let head: String = text.chars().take(100).collect();
    let is_b64 = text.starts_with("data:image") || text.starts_with("data:video") || head.contains(";base64,");
    if is_url {
        Some(url.to_string())
    } else if is_b64 {
        Some(text.to_string())
    } else {
        None
    }
}

fn url_extension(url: &str) -> &'static str {
    let clean = url.split('?').next().unwrap_or(url).to_ascii_lowercase();
    for (suffix, ext) in [
        (".mp4", ".mp4"),
        (".webm", ".webm"),
        (".mov", ".mov"),
        (".mkv", ".mkv"),
        (".avi", ".avi"),
        (".m4v", ".m4v"),
        (".mpeg", ".mpeg"),
        (".mpg", ".mpg"),
        (".png", ".png"),
        (".jpg", ".jpg"),
        (".jpeg", ".jpg"),
        (".webp", ".webp"),
        (".gif", ".gif"),
    ] {
        if clean.ends_with(suffix) {
            return ext;
        }
    }
    ".bin"
}

fn mime_extension(mime: &str) -> &'static str {
    match mime.to_ascii_lowercase().as_str() {
        "image/jpeg" | "image/jpg" => ".jpg",
        "image/webp" => ".webp",
        "image/gif" => ".gif",
        "image/bmp" => ".bmp",
        "video/mp4" => ".mp4",
        "video/webm" => ".webm",
        "video/quicktime" => ".mov",
        _ => ".png",
    }
}

/// The folder generated media go to: `media_output_dir` (the run's output folder), else
/// `Generated_Media` in the working folder.
pub fn media_dir(req_settings: &std::collections::BTreeMap<String, String>) -> PathBuf {
    req_settings
        .get("media_output_dir")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default().join("Generated_Media"))
}

/// Save the media an answer points to (a URL is downloaded with 3 tries, a data URL decoded) as
/// `generated_media_<8 hex>.<ext>` in `dir`, and return `[GENERATED_IMAGE:path]` /
/// `[GENERATED_VIDEO:path]`. `None` when the answer holds no media.
pub async fn save_generated_media(client: &Client, text: &str, video_mode: bool, dir: &Path) -> Result<Option<String>> {
    let Some(reference) = media_reference(text) else {
        return Ok(None);
    };
    std::fs::create_dir_all(dir)?;
    let name = || format!("generated_media_{:08x}", rand::random::<u32>());
    let (path, is_video) = if reference.starts_with("http://") || reference.starts_with("https://") {
        let mut ext = url_extension(&reference);
        if ext == ".bin" {
            ext = if video_mode { ".mp4" } else { ".png" };
        }
        let path = dir.join(format!("{}{ext}", name()));
        let mut last = None;
        for attempt in 1..=3u64 {
            let got = async {
                let r = client
                    .get(&reference)
                    .header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)")
                    .timeout(Duration::from_secs(60))
                    .send()
                    .await?
                    .error_for_status()?;
                Ok::<_, anyhow::Error>(r.bytes().await?)
            }
            .await;
            match got {
                Ok(bytes) => {
                    std::fs::write(&path, &bytes)?;
                    last = None;
                    break;
                }
                Err(e) => {
                    last = Some(e);
                    if attempt < 3 {
                        tokio::time::sleep(Duration::from_secs(3 * attempt)).await;
                    }
                }
            }
        }
        if let Some(e) = last {
            return Err(e);
        }
        (path, video_mode)
    } else {
        let (header, data) = reference.split_once(',').unwrap_or(("data:image/png;base64", reference.as_str()));
        let mime = header
            .split(';')
            .next()
            .and_then(|h| h.split(':').nth(1))
            .filter(|m| !m.is_empty())
            .unwrap_or("image/png")
            .to_string();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data.trim())
            .map_err(|e| anyhow!("bad base64 media: {e}"))?;
        let path = dir.join(format!("{}{}", name(), mime_extension(&mime)));
        std::fs::write(&path, bytes)?;
        (path, video_mode || mime.starts_with("video/"))
    };
    let kind = if is_video { "VIDEO" } else { "IMAGE" };
    Ok(Some(format!("[GENERATED_{kind}:{}]", path.display())))
}

/// The file of a `[GENERATED_IMAGE:path]` / `[GENERATED_VIDEO:path]` marker.
pub fn generated_media_path(text: &str) -> Option<PathBuf> {
    let t = text.trim();
    let rest = t.strip_prefix("[GENERATED_IMAGE:").or_else(|| t.strip_prefix("[GENERATED_VIDEO:"))?;
    let path = rest.strip_suffix(']')?;
    Some(PathBuf::from(path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{ChatMessage, ImageAttachment};

    fn req(settings: &[(&str, &str)]) -> CompletionRequest {
        CompletionRequest {
            messages: vec![ChatMessage { role: "user".into(), content: "a cat".into() }],
            provider_settings: settings.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn models_and_flags_pick_the_media() {
        assert_eq!(requested_media(&req(&[]), "gpt-4o"), None);
        assert_eq!(requested_media(&req(&[("image_output_mode", "1")]), "flux"), Some(MediaKind::Image));
        assert_eq!(requested_media(&req(&[("video_output_mode", "1")]), "flux"), Some(MediaKind::Video));
        assert_eq!(requested_media(&req(&[("image_output_mode", "1")]), "kling-v2"), Some(MediaKind::Video));
        assert_eq!(requested_media(&req(&[]), "nano-banana-pro"), Some(MediaKind::Image));
        assert_eq!(requested_media(&req(&[("force_vision", "1")]), "gemini-image"), None);
    }

    #[test]
    fn resolutions_clamp_like_pyside6() {
        assert_eq!(clamp_video_resolution("720p"), "720p");
        assert_eq!(clamp_video_resolution("4k"), "1080p");
        assert_eq!(clamp_video_resolution("240p"), "360p");
        assert_eq!(clamp_video_resolution("540p"), "480p");
        assert_eq!(clamp_video_resolution("auto"), "720p");
        assert_eq!(authnan_image_size("1K"), "2k");
        assert_eq!(authnan_image_size("4k"), "4k");
        assert_eq!(authnan_image_size("2048x2048"), "2048x2048");
        assert_eq!(authnan_image_size("1024x1024"), "2k");
    }

    #[test]
    fn bodies_carry_the_settings() {
        let mut r = req(&[("nanogpt_video_duration", "15s"), ("nanogpt_video_resolution", "1080p")]);
        let v = video_body(&r, "kling");
        assert_eq!(v["duration"], "15s");
        assert_eq!(v["resolution"], "1080p");
        assert_eq!(v["aspect_ratio"], "16:9");
        assert_eq!(v["prompt"], "a cat");
        r.images.push(ImageAttachment { mime: "image/png".into(), data_b64: "AAA".into() });
        let i = image_body(&r, "flux", "1024x1024");
        assert_eq!(i["imageDataUrl"], "data:image/png;base64,AAA");
        assert_eq!(i["response_format"], "url");
        r.messages.clear();
        r.system_prompt = "draw".into();
        assert_eq!(image_prompt(&r), "draw");
        assert_eq!(nanogpt_host("https://nano-gpt.com/api/v1"), "https://nano-gpt.com");
        assert_eq!(nanogpt_host("https://nano-gpt.com/api/subscription/v1/"), "https://nano-gpt.com");
    }

    #[test]
    fn video_status_is_read_from_either_shape() {
        let done = json!({ "data": { "status": "COMPLETED", "output": { "video": { "url": "https://x/v.mp4" } } } });
        assert_eq!(video_poll_result(&done).unwrap().unwrap(), "https://x/v.mp4");
        let failed = json!({ "status": "FAILED", "error": { "message": "nope" } });
        assert!(video_poll_result(&failed).unwrap().unwrap_err().to_string().contains("nope"));
        assert!(video_poll_result(&json!({ "status": "IN_PROGRESS" })).is_none());
        assert_eq!(image_result(&json!({ "data": [{ "url": "https://x/a.png" }] })), "https://x/a.png");
    }

    #[tokio::test]
    async fn base64_media_is_saved_with_a_marker() {
        let dir = tempfile::tempdir().unwrap();
        let client = Client::new();
        let marker = save_generated_media(&client, "data:image/png;base64,iVBORw0KGgo=", false, dir.path())
            .await
            .unwrap()
            .unwrap();
        assert!(marker.starts_with("[GENERATED_IMAGE:"));
        let path = generated_media_path(&marker).unwrap();
        assert!(path.is_file());
        assert_eq!(path.extension().unwrap(), "png");
        assert!(save_generated_media(&client, "plain text answer", false, dir.path()).await.unwrap().is_none());
        assert_eq!(media_reference("Here:\nhttps://x/y.png").as_deref(), Some("https://x/y.png"));
    }
}
