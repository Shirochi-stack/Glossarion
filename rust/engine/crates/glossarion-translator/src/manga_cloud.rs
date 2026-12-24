//! The network steps of the manga pipeline that PySide6 runs through cloud APIs:
//!
//! - OCR with Google Cloud Vision (`google`), Azure Computer Vision Read (`azure`) and Azure Document
//!   Intelligence (`azure-document-intelligence`), as `src/ocr_manager.py` does;
//! - cleaning with an image edit model (`manga_inpaint_method = api`, PySide6's
//!   `LocalInpainter._custom_image_edit_inpaint`): the custom image edit endpoint
//!   (`/images/edits`), else the Image Gen / Edit key pool, else the main model;
//! - cleaning with Replicate (`manga_inpaint_method = cloud`, `MangaTranslator._cloud_inpaint`).
//!
//! The cleaning helpers return a whole edited image; the pipeline keeps only the masked pixels of it,
//! so a model that redraws more than the text cannot change the rest of the page.

use crate::manga_settings::MangaSettings;
use anyhow::{anyhow, Result};
use base64::Engine as _;
use glossarion_core::config::ConfigStore;
use glossarion_providers::{
    media_output::chat_route_picture, AdapterKind, ImageAttachment, KeyContext, ProviderManifest, ProviderRegistry,
};
use image::{GrayImage, ImageEncoder, RgbImage, RgbaImage};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

pub fn png_bytes(img: &RgbImage) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    image::codecs::png::PngEncoder::new(&mut buf).write_image(
        img.as_raw(),
        img.width(),
        img.height(),
        image::ExtendedColorType::Rgb8,
    )?;
    Ok(buf)
}

fn gray_png(mask: &GrayImage) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    image::codecs::png::PngEncoder::new(&mut buf).write_image(
        mask.as_raw(),
        mask.width(),
        mask.height(),
        image::ExtendedColorType::L8,
    )?;
    Ok(buf)
}

/// OpenAI's `/images/edits` mask: fully transparent where the image may change, opaque elsewhere.
pub fn openai_mask_png(mask: &GrayImage) -> Result<Vec<u8>> {
    let (w, h) = mask.dimensions();
    let mut rgba = RgbaImage::new(w, h);
    for (x, y, p) in mask.enumerate_pixels() {
        let a = if p[0] > 127 { 0 } else { 255 };
        rgba.put_pixel(x, y, image::Rgba([0, 0, 0, a]));
    }
    let mut buf = Vec::new();
    image::codecs::png::PngEncoder::new(&mut buf).write_image(rgba.as_raw(), w, h, image::ExtendedColorType::Rgba8)?;
    Ok(buf)
}

fn client(timeout_secs: u64) -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent("Glossarion-Rust")
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(timeout_secs.max(30)))
        .build()
        .unwrap_or_default()
}

/// CJK text joins its lines without a space, other scripts with one.
pub fn join_lines(lines: &[String]) -> String {
    let cjk = lines.iter().any(|l| {
        l.chars().any(|c| {
            matches!(c as u32, 0x3040..=0x30FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0x1100..=0x11FF | 0xFF00..=0xFFEF)
        })
    });
    let sep = if cjk { "" } else { " " };
    lines.iter().map(|l| l.trim()).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(sep)
}

// ---------------------------------------------------------------------------------------------
// Cloud OCR
// ---------------------------------------------------------------------------------------------

fn cfg_str(cfg: &ConfigStore, keys: &[&str]) -> String {
    keys.iter()
        .filter_map(|k| cfg.get_str(k))
        .map(|s| s.trim().to_string())
        .find(|s| !s.is_empty())
        .unwrap_or_default()
}

/// The text of one region crop through a cloud OCR provider (`google`, `azure`,
/// `azure-document-intelligence`).
pub async fn cloud_ocr(cfg: &ConfigStore, provider: &str, crop: &RgbImage, hints: &[String]) -> Result<String> {
    let png = png_bytes(crop)?;
    let raw = cloud_ocr_raw(cfg, provider, &png, hints).await?;
    match provider {
        "google" => parse_google_vision(&raw),
        "azure" => parse_azure_read(&raw),
        _ => parse_azure_document(&raw),
    }
}

/// One text block / line of a full-page cloud OCR answer, in page pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrLine {
    pub text: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub confidence: f32,
}

/// The blocks (Google) or lines (Azure) of a whole image, each with its box and confidence. Google's
/// words under `min_confidence` are left out of their block (`detect_text_regions`); Azure lines carry
/// the fixed confidences PySide6 gives them (0.95 Read, 0.9 Document Intelligence) and are dropped as a
/// whole when that is under the threshold.
pub async fn cloud_ocr_lines(
    cfg: &ConfigStore,
    provider: &str,
    img: &RgbImage,
    hints: &[String],
    min_confidence: f32,
) -> Result<Vec<OcrLine>> {
    let png = png_bytes(img)?;
    let raw = cloud_ocr_raw(cfg, provider, &png, hints).await?;
    let lines = match provider {
        "google" => parse_google_vision_blocks(&raw, min_confidence)?,
        "azure" => parse_azure_read_lines(&raw),
        _ => parse_azure_document_lines(&raw),
    };
    Ok(lines.into_iter().filter(|l| l.confidence >= min_confidence).collect())
}

async fn cloud_ocr_raw(cfg: &ConfigStore, provider: &str, png: &[u8], hints: &[String]) -> Result<Value> {
    match provider {
        "google" => google_vision_ocr(cfg, png, hints).await,
        "azure" => azure_read_ocr(cfg, png).await,
        "azure-document-intelligence" => azure_document_ocr(cfg, png).await,
        other => Err(anyhow!("'{other}' is not a cloud OCR provider")),
    }
}

/// `(x, y, w, h)` of a polygon given as `[{x, y}, ...]` (Google) or `[x1, y1, x2, y2, ...]` (Azure).
fn polygon_box(v: &Value) -> Option<(f32, f32, f32, f32)> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (i, p) in v.as_array()?.iter().enumerate() {
        if p.is_object() {
            xs.push(p["x"].as_f64().unwrap_or(0.0) as f32);
            ys.push(p["y"].as_f64().unwrap_or(0.0) as f32);
        } else if let Some(n) = p.as_f64() {
            if i % 2 == 0 {
                xs.push(n as f32);
            } else {
                ys.push(n as f32);
            }
        }
    }
    if xs.is_empty() || ys.is_empty() {
        return None;
    }
    let (x0, x1) = xs.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let (y0, y1) = ys.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    Some((x0, y0, x1 - x0, y1 - y0))
}

/// Google's full-page blocks: the words at or above `min_confidence` joined with spaces, the average
/// word confidence, the block's bounding box.
pub fn parse_google_vision_blocks(v: &Value, min_confidence: f32) -> Result<Vec<OcrLine>> {
    let r = &v["responses"][0];
    if let Some(msg) = r["error"]["message"].as_str() {
        return Err(anyhow!("Google Cloud Vision: {msg}"));
    }
    let mut out = Vec::new();
    for page in r["fullTextAnnotation"]["pages"].as_array().into_iter().flatten() {
        for block in page["blocks"].as_array().into_iter().flatten() {
            let mut text = String::new();
            let (mut total, mut count) = (0f32, 0u32);
            for para in block["paragraphs"].as_array().into_iter().flatten() {
                for word in para["words"].as_array().into_iter().flatten() {
                    let conf = word["confidence"].as_f64().unwrap_or(0.0) as f32;
                    if conf < min_confidence {
                        continue;
                    }
                    for sym in word["symbols"].as_array().into_iter().flatten() {
                        text.push_str(sym["text"].as_str().unwrap_or(""));
                    }
                    text.push(' ');
                    total += conf;
                    count += 1;
                }
            }
            let text = text.trim().to_string();
            if count == 0 || text.is_empty() {
                continue;
            }
            let Some((x, y, w, h)) = polygon_box(&block["boundingBox"]["vertices"]) else { continue };
            out.push(OcrLine { text, x, y, w, h, confidence: total / count as f32 });
        }
    }
    Ok(out)
}

pub fn parse_azure_read_lines(v: &Value) -> Vec<OcrLine> {
    let mut out = Vec::new();
    for page in v["analyzeResult"]["readResults"].as_array().into_iter().flatten() {
        for line in page["lines"].as_array().into_iter().flatten() {
            let text = line["text"].as_str().unwrap_or("").trim().to_string();
            if let (false, Some((x, y, w, h))) = (text.is_empty(), polygon_box(&line["boundingBox"])) {
                out.push(OcrLine { text, x, y, w, h, confidence: 0.95 });
            }
        }
    }
    out
}

pub fn parse_azure_document_lines(v: &Value) -> Vec<OcrLine> {
    let mut out = Vec::new();
    for page in v["analyzeResult"]["pages"].as_array().into_iter().flatten() {
        for line in page["lines"].as_array().into_iter().flatten() {
            let text = line["content"].as_str().unwrap_or("").trim().to_string();
            if let (false, Some((x, y, w, h))) = (text.is_empty(), polygon_box(&line["polygon"])) {
                out.push(OcrLine { text, x, y, w, h, confidence: 0.9 });
            }
        }
    }
    out
}

async fn google_vision_ocr(cfg: &ConfigStore, png: &[u8], hints: &[String]) -> Result<Value> {
    let setting = cfg_str(cfg, &["google_vision_credentials", "google_cloud_credentials"]);
    let path = glossarion_providers::google_auth::credentials_path(&setting).ok_or_else(|| {
        anyhow!("Google Cloud Vision needs a service-account JSON file (Manga Options > OCR > Google credentials)")
    })?;
    let (token, _) =
        glossarion_providers::google_auth::access_token(&path, "https://www.googleapis.com/auth/cloud-vision").await?;
    let body = json!({
        "requests": [{
            "image": { "content": b64(png) },
            "features": [{ "type": google_feature_type(cfg) }],
            "imageContext": { "languageHints": hints },
        }]
    });
    let resp = client(60)
        .post("https://vision.googleapis.com/v1/images:annotate")
        .bearer_auth(token)
        .json(&body)
        .send()
        .await
        .map_err(|e| anyhow!("Google Cloud Vision request failed: {e}"))?;
    let status = resp.status();
    let v: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        return Err(anyhow!("Google Cloud Vision error {status}: {}", v["error"]["message"].as_str().unwrap_or("")));
    }
    Ok(v)
}

/// Manga Settings > OCR > Text Detection Mode: `document` (default) is Google's
/// DOCUMENT_TEXT_DETECTION, anything else TEXT_DETECTION (`manga_translator.py`).
pub fn google_feature_type(cfg: &ConfigStore) -> &'static str {
    match cfg.get_str("manga_settings.ocr.text_detection_mode") {
        Some(m) if m.trim() != "document" => "TEXT_DETECTION",
        _ => "DOCUMENT_TEXT_DETECTION",
    }
}

pub fn parse_google_vision(v: &Value) -> Result<String> {
    let r = &v["responses"][0];
    if let Some(msg) = r["error"]["message"].as_str() {
        return Err(anyhow!("Google Cloud Vision: {msg}"));
    }
    let text = r["fullTextAnnotation"]["text"]
        .as_str()
        .or_else(|| r["textAnnotations"][0]["description"].as_str())
        .unwrap_or("");
    let lines: Vec<String> = text.lines().map(String::from).collect();
    Ok(join_lines(&lines))
}

/// Poll an Azure `Operation-Location` until the analysis finishes.
async fn azure_poll(http: &reqwest::Client, url: &str, key: &str) -> Result<Value> {
    for _ in 0..120 {
        tokio::time::sleep(Duration::from_millis(500)).await;
        let v: Value = http
            .get(url)
            .header("Ocp-Apim-Subscription-Key", key)
            .send()
            .await
            .map_err(|e| anyhow!("Azure OCR poll failed: {e}"))?
            .json()
            .await
            .map_err(|e| anyhow!("Azure OCR poll answer: {e}"))?;
        match v["status"].as_str().unwrap_or("").to_ascii_lowercase().as_str() {
            "succeeded" => return Ok(v),
            "failed" => return Err(anyhow!("Azure OCR failed: {}", v["error"]["message"].as_str().unwrap_or(""))),
            _ => {}
        }
    }
    Err(anyhow!("Azure OCR did not finish within 60 seconds"))
}

async fn azure_start(req: reqwest::RequestBuilder, what: &str) -> Result<String> {
    let resp = req.send().await.map_err(|e| anyhow!("{what} request failed: {e}"))?;
    let status = resp.status();
    let location = resp
        .headers()
        .get("Operation-Location")
        .or_else(|| resp.headers().get("operation-location"))
        .and_then(|h| h.to_str().ok())
        .map(String::from);
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("{what} error {status}: {}", body.chars().take(300).collect::<String>()));
    }
    location.ok_or_else(|| anyhow!("{what} returned no Operation-Location"))
}

fn azure_endpoint(raw: &str) -> String {
    let e = raw.trim().trim_end_matches('/');
    if e.starts_with("http") {
        e.to_string()
    } else {
        format!("https://{e}")
    }
}

async fn azure_read_ocr(cfg: &ConfigStore, png: &[u8]) -> Result<Value> {
    let key = cfg_str(cfg, &["azure_vision_key"]);
    let endpoint = cfg_str(cfg, &["azure_vision_endpoint"]);
    if key.is_empty() || endpoint.is_empty() {
        return Err(anyhow!("Azure Computer Vision needs a key and an endpoint (Manga Options > OCR)"));
    }
    let http = client(60);
    let url = format!("{}/vision/v3.2/read/analyze", azure_endpoint(&endpoint));
    let req = http
        .post(url)
        .header("Ocp-Apim-Subscription-Key", &key)
        .header("Content-Type", "application/octet-stream")
        .body(png.to_vec());
    let location = azure_start(req, "Azure Computer Vision").await?;
    azure_poll(&http, &location, &key).await
}

pub fn parse_azure_read(v: &Value) -> Result<String> {
    let mut lines = Vec::new();
    for page in v["analyzeResult"]["readResults"].as_array().into_iter().flatten() {
        for line in page["lines"].as_array().into_iter().flatten() {
            if let Some(t) = line["text"].as_str() {
                lines.push(t.to_string());
            }
        }
    }
    Ok(join_lines(&lines))
}

async fn azure_document_ocr(cfg: &ConfigStore, png: &[u8]) -> Result<Value> {
    let key = cfg_str(cfg, &["azure_document_intelligence_key", "azure_vision_key"]);
    let endpoint = cfg_str(cfg, &["azure_document_intelligence_endpoint", "azure_vision_endpoint"]);
    if key.is_empty() || endpoint.is_empty() {
        return Err(anyhow!("Azure Document Intelligence needs a key and an endpoint (Manga Options > OCR)"));
    }
    let http = client(60);
    let url = format!(
        "{}/documentintelligence/documentModels/prebuilt-read:analyze?api-version=2024-11-30",
        azure_endpoint(&endpoint)
    );
    let req = http
        .post(url)
        .header("Ocp-Apim-Subscription-Key", &key)
        .json(&json!({ "base64Source": b64(png) }));
    let location = azure_start(req, "Azure Document Intelligence").await?;
    azure_poll(&http, &location, &key).await
}

pub fn parse_azure_document(v: &Value) -> Result<String> {
    let mut lines = Vec::new();
    for page in v["analyzeResult"]["pages"].as_array().into_iter().flatten() {
        for line in page["lines"].as_array().into_iter().flatten() {
            if let Some(t) = line["content"].as_str() {
                lines.push(t.to_string());
            }
        }
    }
    if lines.is_empty() {
        if let Some(c) = v["analyzeResult"]["content"].as_str() {
            lines = c.lines().map(String::from).collect();
        }
    }
    Ok(join_lines(&lines))
}

// ---------------------------------------------------------------------------------------------
// Image edit model cleaning
// ---------------------------------------------------------------------------------------------

/// Where an image edit request goes.
#[derive(Debug, Clone)]
pub enum EditRoute {
    /// OpenAI-compatible `{base}/images/edits` (multipart), with a `{base}/chat/completions`
    /// image-output request when the server only speaks JSON.
    OpenAi { base: String, api_key: String, model: String },
    /// Gemini `models/{model}:generateContent` with image output (Nano Banana).
    Gemini { base: String, api_key: String, model: String },
    /// The Gemini app of the signed-in Google account (`authgem/`) or the image tool of the
    /// ChatGPT account (`authgpt/`).
    ChatRoute { manifest: Box<ProviderManifest>, model: String, thinking: (Option<String>, Option<u32>) },
}

/// The base URL of an explicit endpoint (a trailing `/images/edits` or `/chat/completions` is cut).
pub fn edit_base(endpoint: &str) -> String {
    let mut e = endpoint.trim().trim_end_matches('/').to_string();
    for tail in ["/images/edits", "/chat/completions"] {
        if e.ends_with(tail) {
            e.truncate(e.len() - tail.len());
        }
    }
    if !e.starts_with("http") && !e.is_empty() {
        e = format!("http://{e}");
    }
    e
}

/// LocalInpainter's `model_path_is_url`: an http(s) URL, or a local server address that is not a file.
pub fn model_path_is_url(path: &str) -> bool {
    let p = path.trim();
    if p.is_empty() {
        return false;
    }
    if p.starts_with("http://") || p.starts_with("https://") {
        return true;
    }
    let lc = p.to_ascii_lowercase();
    !std::path::Path::new(p).exists() && ["localhost", "127.", "0.0.0.0", "/v1"].iter().any(|m| lc.contains(m))
}

/// Pick the image edit route PySide6 would: the custom image edit endpoint when it is on and set,
/// else the Image Gen / Edit key pool, else the main model and key.
pub fn resolve_edit_route(
    cfg: &ConfigStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    s: &MangaSettings,
    main_model_spec: &str,
) -> Result<EditRoute> {
    let rotators =
        crate::dispatch::build_context_rotators(cfg, providers, KeyContext::Inpainter, main_model_spec);
    let entry = rotators.primary.next_available();
    // `_resolve_custom_image_edit_endpoint`: the override endpoint when it is on, else a URL typed in
    // the method's Image Edit URL box (`manga_custom-image-edit_model_path`)
    let explicit = if s.use_custom_image_edit_endpoint && !s.custom_image_edit_endpoint.trim().is_empty() {
        Some(s.custom_image_edit_endpoint.clone())
    } else if model_path_is_url(&s.custom_image_edit_model_path) {
        Some(s.custom_image_edit_model_path.clone())
    } else {
        None
    };
    if let Some(endpoint) = explicit {
        let model = [
            s.custom_image_edit_model.clone(),
            entry.as_ref().map(|e| e.model.clone()).unwrap_or_default(),
            main_model_spec.to_string(),
        ]
        .into_iter()
        .map(|m| m.trim().to_string())
        .find(|m| !m.is_empty())
        .unwrap_or_default();
        let api_key = [
            cfg.get_str("custom_image_edit_api_key").unwrap_or_default(),
            entry.as_ref().map(|e| e.api_key.clone()).unwrap_or_default(),
        ]
        .into_iter()
        .find(|k| !k.trim().is_empty())
        .unwrap_or_default();
        return Ok(EditRoute::OpenAi { base: edit_base(&endpoint), api_key, model });
    }
    let entry = entry.ok_or_else(|| anyhow!("no enabled key for image edit requests (Image Gen / Edit pool or main key)"))?;
    let model = if !s.custom_image_edit_model.trim().is_empty() {
        s.custom_image_edit_model.trim().to_string()
    } else if !entry.model.trim().is_empty() {
        entry.model.trim().to_string()
    } else {
        main_model_spec.to_string()
    };
    let spec = if !entry.provider.is_empty()
        && !model.to_ascii_lowercase().starts_with(&format!("{}/", entry.provider.to_ascii_lowercase()))
        && entry.model.trim() == model
    {
        format!("{}/{}", entry.provider, model)
    } else {
        model.clone()
    };
    let reg = providers.lock().map_err(|_| anyhow!("provider registry poisoned"))?;
    let (manifest, wire_model) = reg.resolve_model(&spec);
    let base = if !entry.custom_endpoint.trim().is_empty() {
        edit_base(&entry.custom_endpoint)
    } else {
        manifest.effective_base_url().trim_end_matches('/').to_string()
    };
    let api_key = entry.api_key.clone();
    let wire = manifest.wire_model(&wire_model);
    Ok(match &manifest.adapter {
        AdapterKind::Gemini => EditRoute::Gemini { base, api_key, model: wire },
        AdapterKind::AuthGem | AdapterKind::AuthGpt => EditRoute::ChatRoute {
            manifest: Box::new(manifest.clone()),
            model: wire,
            thinking: crate::dispatch::chat_route_thinking(cfg, &manifest.adapter),
        },
        AdapterKind::OpenaiCompatible | AdapterKind::Xai | AdapterKind::Azure => {
            EditRoute::OpenAi { base, api_key, model: wire }
        }
        other => {
            return Err(anyhow!(
                "the image edit model '{spec}' uses the {other:?} provider, which has no image edit API here; \
                 choose an OpenAI-compatible or Gemini image model, or set the custom image edit endpoint"
            ))
        }
    })
}

/// A multipart/form-data body (reqwest's multipart feature is not enabled in this workspace).
pub fn multipart_body(boundary: &str, fields: &[(&str, &str)], files: &[(&str, &str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, value) in fields {
        out.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
    }
    for (name, filename, bytes) in files {
        out.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n"
            )
            .as_bytes(),
        );
        out.extend_from_slice(bytes);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    out
}

/// The first image in a reply: `b64_json` / `base64` / inline data / a data URL / an image URL,
/// anywhere in the JSON. Returns the bytes, or the URL to download.
pub enum FoundImage {
    Bytes(Vec<u8>),
    Url(String),
}

pub fn find_image(v: &Value) -> Option<FoundImage> {
    match v {
        Value::Object(m) => {
            for key in ["b64_json", "base64"] {
                if let Some(s) = m.get(key).and_then(|x| x.as_str()) {
                    if let Ok(b) = base64::engine::general_purpose::STANDARD.decode(s.trim()) {
                        return Some(FoundImage::Bytes(b));
                    }
                }
            }
            for key in ["inline_data", "inlineData"] {
                if let Some(d) = m.get(key).and_then(|x| x.get("data")).and_then(|x| x.as_str()) {
                    if let Ok(b) = base64::engine::general_purpose::STANDARD.decode(d.trim()) {
                        return Some(FoundImage::Bytes(b));
                    }
                }
            }
            for key in ["url", "image_url", "output"] {
                if let Some(s) = m.get(key).and_then(|x| x.as_str()) {
                    if let Some(f) = image_from_str(s) {
                        return Some(f);
                    }
                }
            }
            m.values().find_map(find_image)
        }
        Value::Array(a) => a.iter().find_map(find_image),
        Value::String(s) => image_from_str(s).filter(|f| matches!(f, FoundImage::Bytes(_))),
        _ => None,
    }
}

fn image_from_str(s: &str) -> Option<FoundImage> {
    let s = s.trim();
    if let Some(rest) = s.strip_prefix("data:image/") {
        let data = rest.split_once("base64,")?.1;
        return base64::engine::general_purpose::STANDARD.decode(data.trim()).ok().map(FoundImage::Bytes);
    }
    // a markdown image or a bare link in a chat reply
    let start = s.find("https://").or_else(|| s.find("http://"))?;
    let url: String = s[start..].chars().take_while(|c| !c.is_whitespace() && *c != ')' && *c != '"').collect();
    (url.len() > 10).then_some(FoundImage::Url(url))
}

async fn found_to_image(http: &reqwest::Client, found: FoundImage) -> Result<RgbImage> {
    let bytes = match found {
        FoundImage::Bytes(b) => b,
        FoundImage::Url(u) => http
            .get(&u)
            .send()
            .await
            .map_err(|e| anyhow!("downloading the edited image failed: {e}"))?
            .bytes()
            .await
            .map_err(|e| anyhow!("downloading the edited image failed: {e}"))?
            .to_vec(),
    };
    Ok(image::load_from_memory(&bytes).map_err(|e| anyhow!("the edited image could not be read: {e}"))?.to_rgb8())
}

fn edit_prompt(s: &MangaSettings, target_language: &str) -> String {
    let mut p = s.custom_image_edit_system_prompt.replace("{target_lang}", target_language);
    if !s.custom_image_edit_user_prompt.trim().is_empty() {
        p.push_str("\n\n");
        p.push_str(&s.custom_image_edit_user_prompt.replace("{target_lang}", target_language));
    }
    p
}

/// Clean `img` (the masked text) with an image edit model. Returns the model's image at `img`'s size.
pub async fn image_edit(route: &EditRoute, s: &MangaSettings, img: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
    let http = client(300);
    let prompt = edit_prompt(s, &s.target_language);
    let png = png_bytes(img)?;
    let out = match route {
        EditRoute::ChatRoute { manifest, model, thinking } => {
            let image = ImageAttachment { mime: "image/png".into(), data_b64: b64(&png) };
            let bytes = chat_route_picture(manifest, model, "", &prompt, vec![image], "", thinking.clone()).await?;
            found_to_image(&http, FoundImage::Bytes(bytes)).await?
        }
        EditRoute::Gemini { base, api_key, model } => {
            let body = json!({
                "contents": [{ "role": "user", "parts": [
                    { "text": prompt },
                    { "inline_data": { "mime_type": "image/png", "data": b64(&png) } },
                ]}],
                "generationConfig": { "responseModalities": ["TEXT", "IMAGE"] },
            });
            let model = model.trim_start_matches("models/");
            let resp = http
                .post(format!("{base}/models/{model}:generateContent"))
                .header("x-goog-api-key", api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| anyhow!("image edit request failed: {e}"))?;
            let status = resp.status();
            let v: Value = resp.json().await.unwrap_or(Value::Null);
            if !status.is_success() {
                return Err(anyhow!("image edit error {status}: {}", v["error"]["message"].as_str().unwrap_or("")));
            }
            let found = find_image(&v).ok_or_else(|| anyhow!("the image edit model returned no image"))?;
            found_to_image(&http, found).await?
        }
        EditRoute::OpenAi { base, api_key, model } => {
            let boundary = format!("glossarion{}", uuid::Uuid::new_v4().simple());
            let mask_png = openai_mask_png(mask)?;
            let body = multipart_body(
                &boundary,
                &[("model", model.as_str()), ("prompt", prompt.as_str()), ("n", "1")],
                &[("image", "input.png", &png), ("mask", "mask.png", &mask_png)],
            );
            let mut req = http
                .post(format!("{base}/images/edits"))
                .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
                .body(body);
            if !api_key.trim().is_empty() {
                req = req.bearer_auth(api_key);
            }
            let resp = req.send().await.map_err(|e| anyhow!("image edit request failed: {e}"))?;
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let v: Value = if status.is_success() {
                serde_json::from_str(&text).map_err(|e| anyhow!("image edit reply is not JSON: {e}"))?
            } else if matches!(status.as_u16(), 400 | 404 | 405 | 415 | 422) {
                // PySide6: a server that only speaks JSON gets a chat request with image output.
                chat_image_request(&http, base, api_key, model, &prompt, &png, &s.image_output_resolution).await?
            } else {
                return Err(anyhow!("image edit endpoint error {status}: {}", text.chars().take(400).collect::<String>()));
            };
            let found = find_image(&v).ok_or_else(|| anyhow!("the image edit model returned no image"))?;
            found_to_image(&http, found).await?
        }
    };
    Ok(fit_to(&out, img.width(), img.height()))
}

async fn chat_image_request(
    http: &reqwest::Client,
    base: &str,
    api_key: &str,
    model: &str,
    prompt: &str,
    png: &[u8],
    resolution: &str,
) -> Result<Value> {
    let payload = chat_image_payload(model, prompt, png, resolution);
    let mut req = http.post(format!("{base}/chat/completions")).json(&payload);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key);
    }
    let resp = req.send().await.map_err(|e| anyhow!("image edit chat request failed: {e}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(anyhow!("image edit chat error {status}: {}", text.chars().take(400).collect::<String>()));
    }
    serde_json::from_str(&text).map_err(|e| anyhow!("image edit chat reply is not JSON: {e}"))
}

/// The JSON image edit request; `image_size` is the Output Resolution (`image_output_resolution`).
pub fn chat_image_payload(model: &str, prompt: &str, png: &[u8], resolution: &str) -> Value {
    let size = match resolution.trim().to_ascii_uppercase().as_str() {
        r @ ("1K" | "2K" | "4K") => r.to_string(),
        _ => "1K".to_string(),
    };
    json!({
        "model": model,
        "messages": [
            { "role": "system", "content": prompt },
            { "role": "user", "content": [
                { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{}", b64(png)) } },
            ]},
        ],
        "modalities": ["image", "text"],
        "response_modalities": ["IMAGE", "TEXT"],
        "image_generation_config": { "image_size": size },
    })
}

/// Resize a model's output back to the size that was sent.
pub fn fit_to(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    if img.dimensions() == (w, h) {
        return img.clone();
    }
    image::imageops::resize(img, w, h, image::imageops::FilterType::Lanczos3)
}

// ---------------------------------------------------------------------------------------------
// Replicate
// ---------------------------------------------------------------------------------------------

/// The Replicate model of `manga_settings.cloud_inpaint_model` (PySide6's mapping).
pub fn replicate_model(s: &MangaSettings) -> Result<String> {
    Ok(match s.cloud_inpaint_model.as_str() {
        "sd-inpainting" => "stability-ai/stable-diffusion-inpainting".into(),
        "flux-inpainting" => "zsxkib/flux-dev-inpainting".into(),
        "custom" => {
            if s.cloud_custom_version.trim().is_empty() {
                return Err(anyhow!("no custom Replicate model set (owner/model:version)"));
            }
            s.cloud_custom_version.trim().to_string()
        }
        _ => "ideogram-ai/ideogram-v2".into(),
    })
}

/// Inpaint through Replicate: latest model version (or `owner/model:version`), a prediction with the
/// image and mask as data URLs, polled once a second up to `cloud_timeout`.
pub async fn replicate_inpaint(cfg: &ConfigStore, s: &MangaSettings, img: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
    let key = cfg_str(cfg, &["replicate_api_key"]);
    if key.is_empty() {
        return Err(anyhow!("Replicate needs an API key (Manga Options > Cleaning > Replicate)"));
    }
    let model = replicate_model(s)?;
    let http = client(120);
    let auth = format!("Token {key}");
    let mut input = json!({
        "image": format!("data:image/png;base64,{}", b64(&png_bytes(img)?)),
        "mask": format!("data:image/png;base64,{}", b64(&gray_png(mask)?)),
        "prompt": s.cloud_inpaint_prompt,
    });
    if s.cloud_inpaint_model == "sd-inpainting" {
        input["negative_prompt"] = json!(s.cloud_negative_prompt);
        input["num_inference_steps"] = json!(s.cloud_inference_steps);
    }
    let version = if let Some((_, v)) = model.split_once(':') {
        v.to_string()
    } else {
        let info: Value = http
            .get(format!("https://api.replicate.com/v1/models/{model}"))
            .header("Authorization", &auth)
            .send()
            .await
            .map_err(|e| anyhow!("Replicate model lookup failed: {e}"))?
            .json()
            .await
            .map_err(|e| anyhow!("Replicate model lookup answer: {e}"))?;
        info["latest_version"]["id"]
            .as_str()
            .map(String::from)
            .ok_or_else(|| anyhow!("could not get the latest version of {model}; use owner/model:version"))?
    };
    let resp = http
        .post("https://api.replicate.com/v1/predictions")
        .header("Authorization", &auth)
        .json(&json!({ "version": version, "input": input }))
        .send()
        .await
        .map_err(|e| anyhow!("Replicate request failed: {e}"))?;
    let status = resp.status();
    let pred: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        return Err(anyhow!("Replicate error {status}: {}", pred["detail"].as_str().unwrap_or("")));
    }
    let url = pred["urls"]["get"]
        .as_str()
        .map(String::from)
        .or_else(|| pred["id"].as_str().map(|id| format!("https://api.replicate.com/v1/predictions/{id}")))
        .ok_or_else(|| anyhow!("Replicate returned no prediction URL"))?;
    for _ in 0..s.cloud_timeout_secs {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let r: Value = http
            .get(&url)
            .header("Authorization", &auth)
            .send()
            .await
            .map_err(|e| anyhow!("Replicate poll failed: {e}"))?
            .json()
            .await
            .map_err(|e| anyhow!("Replicate poll answer: {e}"))?;
        match r["status"].as_str().unwrap_or("") {
            "succeeded" => {
                let out = match &r["output"] {
                    Value::Array(a) => a.first().and_then(|x| x.as_str()).map(String::from),
                    Value::String(s) => Some(s.clone()),
                    _ => None,
                }
                .ok_or_else(|| anyhow!("Replicate returned no output"))?;
                let found = image_from_str(&out).ok_or_else(|| anyhow!("Replicate output is not an image"))?;
                let edited = found_to_image(&http, found).await?;
                return Ok(fit_to(&edited, img.width(), img.height()));
            }
            "failed" | "canceled" => {
                return Err(anyhow!("Replicate inpainting failed: {}", r["error"].as_str().unwrap_or("unknown error")))
            }
            _ => {}
        }
    }
    Err(anyhow!("Replicate did not finish within {} seconds", s.cloud_timeout_secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(values: &[(&str, Value)]) -> (tempfile::TempDir, ConfigStore) {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        let cfg = ConfigStore::new(db);
        let mut m = serde_json::Map::new();
        for (k, v) in values {
            m.insert(k.to_string(), v.clone());
        }
        cfg.patch(&m).unwrap();
        (tmp, cfg)
    }

    #[test]
    fn text_detection_mode_picks_the_google_feature() {
        let (_t, c) = store(&[]);
        assert_eq!(google_feature_type(&c), "DOCUMENT_TEXT_DETECTION");
        let (_t, c) = store(&[("manga_settings", json!({ "ocr": { "text_detection_mode": "text" } }))]);
        assert_eq!(google_feature_type(&c), "TEXT_DETECTION");
    }

    #[test]
    fn image_edit_url_in_the_model_path_is_an_endpoint() {
        assert!(model_path_is_url("https://edit.example/v1"));
        assert!(model_path_is_url("localhost:8000/v1"));
        assert!(!model_path_is_url(""));
        assert!(!model_path_is_url("C:/models/lama.onnx"));
    }

    #[test]
    fn output_resolution_goes_into_the_json_edit_request() {
        let p = chat_image_payload("m", "clean", b"x", "2k");
        assert_eq!(p["image_generation_config"]["image_size"], "2K");
        let p = chat_image_payload("m", "clean", b"x", "8K");
        assert_eq!(p["image_generation_config"]["image_size"], "1K");
    }

    #[test]
    fn joins_cjk_without_spaces_and_latin_with_spaces() {
        assert_eq!(join_lines(&["こんにちは".into(), "世界".into()]), "こんにちは世界");
        assert_eq!(join_lines(&["HELLO".into(), " world ".into()]), "HELLO world");
    }

    #[test]
    fn parses_cloud_ocr_replies() {
        let g = json!({"responses":[{"fullTextAnnotation":{"text":"行くぞ\n！"}}]});
        assert_eq!(parse_google_vision(&g).unwrap(), "行くぞ！");
        let g = json!({"responses":[{"error":{"message":"bad key"}}]});
        assert!(parse_google_vision(&g).is_err());
        let a = json!({"status":"succeeded","analyzeResult":{"readResults":[{"lines":[{"text":"WAIT"},{"text":"FOR ME"}]}]}});
        assert_eq!(parse_azure_read(&a).unwrap(), "WAIT FOR ME");
        let d = json!({"analyzeResult":{"pages":[{"lines":[{"content":"안녕"},{"content":"하세요"}]}]}});
        assert_eq!(parse_azure_document(&d).unwrap(), "안녕하세요");
    }

    #[test]
    fn finds_images_in_every_reply_shape() {
        let png = png_bytes(&RgbImage::new(2, 2)).unwrap();
        let data = b64(&png);
        let openai = json!({"data":[{"b64_json": data}]});
        assert!(matches!(find_image(&openai), Some(FoundImage::Bytes(_))));
        let gemini = json!({"candidates":[{"content":{"parts":[{"text":"ok"},{"inlineData":{"mimeType":"image/png","data": data}}]}}]});
        assert!(matches!(find_image(&gemini), Some(FoundImage::Bytes(_))));
        let openrouter = json!({"choices":[{"message":{"images":[{"image_url":{"url": format!("data:image/png;base64,{data}")}}]}}]});
        assert!(matches!(find_image(&openrouter), Some(FoundImage::Bytes(_))));
        let url = json!({"data":[{"url":"https://example.com/out.png"}]});
        assert!(matches!(find_image(&url), Some(FoundImage::Url(u)) if u == "https://example.com/out.png"));
        assert!(find_image(&json!({"choices":[{"message":{"content":"no image here"}}]})).is_none());
    }

    #[test]
    fn multipart_has_fields_files_and_the_closing_boundary() {
        let body = multipart_body("B", &[("model", "m")], &[("image", "i.png", b"PNG")]);
        let s = String::from_utf8_lossy(&body);
        assert!(s.starts_with("--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n"));
        assert!(s.contains("name=\"image\"; filename=\"i.png\"\r\nContent-Type: image/png\r\n\r\nPNG\r\n"));
        assert!(s.ends_with("--B--\r\n"));
    }

    #[test]
    fn endpoint_bases_drop_the_route() {
        assert_eq!(edit_base("http://localhost:8080/v1/images/edits/"), "http://localhost:8080/v1");
        assert_eq!(edit_base("https://api.openai.com/v1"), "https://api.openai.com/v1");
        assert_eq!(edit_base("localhost:1234/v1/chat/completions"), "http://localhost:1234/v1");
    }

    #[test]
    fn openai_mask_is_transparent_where_text_is() {
        let mut m = GrayImage::new(2, 1);
        m.put_pixel(0, 0, image::Luma([255]));
        let png = openai_mask_png(&m).unwrap();
        let back = image::load_from_memory(&png).unwrap().to_rgba8();
        assert_eq!(back.get_pixel(0, 0)[3], 0);
        assert_eq!(back.get_pixel(1, 0)[3], 255);
    }
}
