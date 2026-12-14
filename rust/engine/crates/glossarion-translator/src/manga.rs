//! Native Vision-LLM Manga Page Translator.
//! Scans manga image folders, encodes pages to base64, and calls OpenAI / Anthropic / Gemini
//! multimodal vision endpoints to extract & translate dialogue bubbles cleanly.

use anyhow::{anyhow, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use glossarion_providers::{
    adapter::{shared_http_client, strip_thinking_tags},
    AdapterKind, ProviderManifest,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MangaModelInfo {
    pub id: String,
    pub name: String,
    pub role: String,
    pub description: String,
    pub filename: String,
    pub approx_mb: u32,
    pub url: String,
    pub installed: bool,
    pub size_bytes: u64,
    pub path: String,
}

const MANGA_MODEL_CATALOG: &[(&str, &str, &str, &str, &str, u32, &str)] = &[
    (
        "rtdetr_bubble_v1",
        "RT-DETR Speech Bubble Detector",
        "detector",
        "Detects manga speech bubbles and narration boxes (ONNX).",
        "rtdetr_bubble_v1.onnx",
        38,
        "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector.onnx",
    ),
    (
        // Carve/LaMa-ONNX has only an fp32 file (lama_fp32.onnx, 208 MB); there is no fp16 export.
        "lama_inpaint_fp32",
        "LaMa Text Inpainter (FP32)",
        "inpaint",
        "Erases original Japanese/Korean/Chinese text cleanly inside bubbles (ONNX).",
        "lama_fp32.onnx",
        199,
        "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
    ),
    (
        "manga_ocr_onnx",
        "MangaOCR Local Vision Model",
        "ocr",
        "Optional offline Japanese manga OCR model (ONNX).",
        // MangaOCR is an encoder + decoder pair; the extra files below (decoder, vocabulary and
        // tokenizer/preprocessor configs) are downloaded into the same folder.
        "manga_ocr/encoder_model.onnx",
        440,
        "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/encoder_model.onnx",
    ),
];

/// Files a model needs besides its main file: `(model id, file name under the models folder, url)`.
const MANGA_MODEL_EXTRA_FILES: &[(&str, &str, &str)] = &[
    ("manga_ocr_onnx", "manga_ocr/decoder_model.onnx", "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/decoder_model.onnx"),
    ("manga_ocr_onnx", "manga_ocr/vocab.txt", "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/vocab.txt"),
    ("manga_ocr_onnx", "manga_ocr/config.json", "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/config.json"),
    ("manga_ocr_onnx", "manga_ocr/generation_config.json", "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/generation_config.json"),
    ("manga_ocr_onnx", "manga_ocr/preprocessor_config.json", "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/preprocessor_config.json"),
    ("manga_ocr_onnx", "manga_ocr/special_tokens_map.json", "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/special_tokens_map.json"),
    ("manga_ocr_onnx", "manga_ocr/tokenizer_config.json", "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/tokenizer_config.json"),
];

/// Every file of a model: its main file first, then its extra files, as `(file name, url)`.
fn manga_model_files(id: &str, main_file: &str, main_url: &str) -> Vec<(String, String)> {
    let mut files = vec![(main_file.to_string(), main_url.to_string())];
    for (mid, name, url) in MANGA_MODEL_EXTRA_FILES {
        if *mid == id {
            files.push(((*name).to_string(), (*url).to_string()));
        }
    }
    files
}

pub fn manga_models_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("models").join("manga")
}

/// List all on-demand Manga ONNX models and their local install status (0 MB until downloaded).
pub fn list_manga_models(data_dir: &Path) -> Vec<MangaModelInfo> {
    let dir = manga_models_dir(data_dir);
    MANGA_MODEL_CATALOG
        .iter()
        .map(|(id, name, role, desc, filename, approx_mb, url)| {
            let full = dir.join(filename);
            let mut size_bytes = 0u64;
            let mut installed = true;
            for (file, _) in manga_model_files(id, filename, url) {
                match std::fs::metadata(dir.join(&file)) {
                    Ok(m) if m.is_file() && m.len() > 0 => size_bytes += m.len(),
                    _ => installed = false,
                }
            }
            MangaModelInfo {
                id: (*id).into(),
                name: (*name).into(),
                role: (*role).into(),
                description: (*desc).into(),
                filename: (*filename).into(),
                approx_mb: *approx_mb,
                url: (*url).into(),
                installed,
                size_bytes,
                path: full.to_string_lossy().into_owned(),
            }
        })
        .collect()
}

/// Download a specific on-demand Manga model atomically (`.part` -> final filename).
pub async fn download_manga_model(data_dir: &Path, model_id: &str) -> Result<MangaModelInfo> {
    let spec = MANGA_MODEL_CATALOG
        .iter()
        .find(|m| m.0 == model_id)
        .ok_or_else(|| anyhow!("Unknown manga model '{model_id}'"))?;
    let dir = manga_models_dir(data_dir);
    std::fs::create_dir_all(&dir)?;
    let client = shared_http_client();
    for (file, url) in manga_model_files(spec.0, spec.4, spec.6) {
        let final_path = dir.join(&file);
        if std::fs::metadata(&final_path).map(|m| m.is_file() && m.len() > 0).unwrap_or(false) {
            continue;
        }
        if let Some(parent) = final_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let part_path = dir.join(format!("{file}.part"));
        let resp = client.get(&url).send().await?;
        if !resp.status().is_success() {
            return Err(anyhow!(
                "HTTP {} downloading {} from {}",
                resp.status(),
                spec.1,
                url
            ));
        }
        let bytes = resp.bytes().await?;
        std::fs::write(&part_path, &bytes)?;
        std::fs::rename(&part_path, &final_path)?;
    }

    list_manga_models(data_dir)
        .into_iter()
        .find(|m| m.id == model_id)
        .ok_or_else(|| anyhow!("Model vanished after download"))
}

/// Delete a downloaded on-demand Manga model to reclaim disk space.
pub fn delete_manga_model(data_dir: &Path, model_id: &str) -> Result<bool> {
    let spec = MANGA_MODEL_CATALOG
        .iter()
        .find(|m| m.0 == model_id)
        .ok_or_else(|| anyhow!("Unknown manga model '{model_id}'"))?;
    let dir = manga_models_dir(data_dir);
    let mut removed = false;
    for (file, _) in manga_model_files(spec.0, spec.4, spec.6) {
        let path = dir.join(&file);
        if path.is_file() {
            std::fs::remove_file(&path)?;
            removed = true;
        }
    }
    // a model with its own folder (MangaOCR): drop the folder once it is empty
    if let Some(parent) = Path::new(spec.4).parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::remove_dir(dir.join(parent));
    }
    Ok(removed)
}

const MANGA_SYSTEM_PROMPT: &str = "You are an expert manga translator. Read every speech bubble, narration box, and important SFX in reading order (right-to-left for manga, top-to-bottom for webtoons). Return ONLY a JSON object {\"bubbles\":[{\"speaker\":\"\",\"source\":\"original text\",\"translation\":\"natural English translation\"}]} or a clean numbered list of translated English dialogue lines if JSON is not possible.";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MangaBubble {
    #[serde(rename = "box", default, skip_serializing_if = "Option::is_none")]
    pub box_norm: Option<[f32; 4]>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub speaker: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    pub translation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MangaPageTranslation {
    pub text: String,
    #[serde(default)]
    pub bubbles: Vec<MangaBubble>,
}

fn is_supported_image_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp"))
        .unwrap_or(false)
}

fn is_archive_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "cbz" | "zip"))
        .unwrap_or(false)
}

/// Split a filename into alternating text & numeric chunks so `page_2.png` sorts before `page_10.png`.
pub fn natural_sort_key(name: &str) -> Vec<(u8, u64, String)> {
    let mut parts = Vec::new();
    let mut chars = name.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_ascii_digit() {
            let mut num_str = String::new();
            while let Some(&d) = chars.peek() {
                if d.is_ascii_digit() {
                    num_str.push(d);
                    chars.next();
                } else {
                    break;
                }
            }
            let n = num_str.parse::<u64>().unwrap_or(u64::MAX);
            parts.push((1u8, n, num_str));
        } else {
            let mut txt = String::new();
            while let Some(&t) = chars.peek() {
                if !t.is_ascii_digit() {
                    txt.push(t.to_ascii_lowercase());
                    chars.next();
                } else {
                    break;
                }
            }
            parts.push((0u8, 0, txt));
        }
    }
    parts
}

/// Safely unpack image pages from a `.cbz` / `.zip` archive into `<parent>/<stem>_pages/`.
pub fn extract_manga_archive(archive_path: &Path) -> Result<PathBuf> {
    let stem = archive_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("manga");
    let out_dir = archive_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(format!("{stem}_pages"));
    std::fs::create_dir_all(&out_dir)?;

    let file = std::fs::File::open(archive_path)?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut extracted_any = false;

    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(enclosed) = entry.enclosed_name().map(|p| p.to_path_buf()) else {
            continue; // Reject zip-slip paths
        };
        let path_str = enclosed.to_string_lossy();
        if path_str.contains("__MACOSX") {
            continue;
        }
        let Some(fname) = enclosed.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with('.') || !is_supported_image_ext(&enclosed) {
            continue;
        }
        // Flatten subfolder hierarchy safely while keeping relative order prefix when nested
        let safe_name = enclosed
            .components()
            .filter_map(|c| match c {
                std::path::Component::Normal(os) => Some(os.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("_");
        let dest = out_dir.join(safe_name);
        if !dest.is_file() {
            let mut out = std::fs::File::create(&dest)?;
            std::io::copy(&mut entry, &mut out)?;
        }
        extracted_any = true;
    }

    if !extracted_any {
        return Err(anyhow!(
            "No supported manga images (.png/.jpg/.webp) found inside {}",
            archive_path.display()
        ));
    }
    Ok(out_dir)
}

pub fn discover_manga_pages(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut pages = Vec::new();
    if folder.is_file() {
        if is_archive_ext(folder) {
            let unpacked = extract_manga_archive(folder)?;
            return discover_manga_pages(&unpacked);
        }
        if is_supported_image_ext(folder) {
            pages.push(folder.to_path_buf());
        }
        return Ok(pages);
    }
    if let Ok(rd) = std::fs::read_dir(folder) {
        let mut archives = Vec::new();
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() {
                if is_supported_image_ext(&p) {
                    pages.push(p);
                } else if is_archive_ext(&p) {
                    archives.push(p);
                }
            }
        }
        if pages.is_empty() && !archives.is_empty() {
            archives.sort_by(|a, b| {
                natural_sort_key(&a.file_name().unwrap_or_default().to_string_lossy())
                    .cmp(&natural_sort_key(&b.file_name().unwrap_or_default().to_string_lossy()))
            });
            let unpacked = extract_manga_archive(&archives[0])?;
            return discover_manga_pages(&unpacked);
        }
    }
    pages.sort_by(|a, b| {
        let an = a.file_name().unwrap_or_default().to_string_lossy();
        let bn = b.file_name().unwrap_or_default().to_string_lossy();
        natural_sort_key(&an).cmp(&natural_sort_key(&bn))
    });
    Ok(pages)
}

pub fn page_translation_txt_path(page_path: &Path) -> PathBuf {
    let name = page_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "page".into());
    page_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("translated")
        .join(format!("{name}.txt"))
}

pub fn page_translation_json_path(page_path: &Path) -> PathBuf {
    let name = page_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "page".into());
    page_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("translated")
        .join(format!("{name}.json"))
}

pub fn read_page_translation(page_path: &Path) -> (Option<String>, Vec<MangaBubble>) {
    let txt_path = page_translation_txt_path(page_path);
    let json_path = page_translation_json_path(page_path);
    let text = std::fs::read_to_string(&txt_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let bubbles: Vec<MangaBubble> = std::fs::read_to_string(&json_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<MangaBubble>>(&s).ok())
        .unwrap_or_default();
    (text, bubbles)
}

pub fn save_page_translation(
    page_path: &Path,
    text: &str,
    bubbles: Option<&[MangaBubble]>,
) -> Result<()> {
    let txt_path = page_translation_txt_path(page_path);
    if let Some(parent) = txt_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&txt_path, text)?;
    if let Some(b) = bubbles {
        if !b.is_empty() {
            let json_path = page_translation_json_path(page_path);
            let _ = std::fs::write(&json_path, serde_json::to_string_pretty(b)?);
        }
    }
    Ok(())
}

/// Parse Vision-LLM output that may be structured JSON (`{"bubbles":[...]}` or `[...]`)
/// or plain numbered dialogue text into `(display_text, bubbles)`.
pub fn parse_manga_translation_output(raw: &str) -> MangaPageTranslation {
    let cleaned = strip_thinking_tags(raw).trim().to_string();
    let candidate = if let Some(start) = cleaned.find("```") {
        let rest = &cleaned[start + 3..];
        let body = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest)
            .trim_start();
        if let Some(end) = body.find("```") {
            body[..end].trim()
        } else {
            cleaned.as_str()
        }
    } else {
        cleaned.as_str()
    };

    let parsed_bubbles: Option<Vec<MangaBubble>> = serde_json::from_str::<Value>(candidate)
        .ok()
        .and_then(|v| {
            let arr = if let Some(a) = v.as_array() {
                Some(a)
            } else {
                v.get("bubbles").and_then(|b| b.as_array())
            }?;
            let mut out = Vec::new();
            for item in arr {
                let translation = item
                    .get("translation")
                    .or_else(|| item.get("text"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if translation.is_empty() {
                    continue;
                }
                let speaker = item
                    .get("speaker")
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let source = item
                    .get("source")
                    .or_else(|| item.get("original"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let box_norm = item.get("box").and_then(|b| b.as_array()).and_then(|a| {
                    if a.len() == 4 {
                        Some([
                            a[0].as_f64()? as f32,
                            a[1].as_f64()? as f32,
                            a[2].as_f64()? as f32,
                            a[3].as_f64()? as f32,
                        ])
                    } else {
                        None
                    }
                });
                out.push(MangaBubble {
                    box_norm,
                    speaker,
                    source,
                    translation,
                });
            }
            if out.is_empty() {
                None
            } else {
                Some(out)
            }
        });

    if let Some(bubbles) = parsed_bubbles {
        let mut lines = Vec::with_capacity(bubbles.len());
        for (idx, b) in bubbles.iter().enumerate() {
            if !b.speaker.is_empty() {
                lines.push(format!("{}. [{}] {}", idx + 1, b.speaker, b.translation));
            } else {
                lines.push(format!("{}. {}", idx + 1, b.translation));
            }
        }
        return MangaPageTranslation {
            text: lines.join("\n"),
            bubbles,
        };
    }

    MangaPageTranslation {
        text: cleaned,
        bubbles: Vec::new(),
    }
}

pub fn extract_anthropic_vision_text(val: &Value) -> String {
    let txt = val
        .get("content")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();
    strip_thinking_tags(&txt)
}

pub fn extract_gemini_vision_text(val: &Value) -> String {
    let txt = val
        .pointer("/candidates/0/content/parts")
        .and_then(|v| v.as_array())
        .map(|parts| {
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();
    strip_thinking_tags(&txt)
}

pub fn extract_openai_vision_text(val: &Value) -> String {
    let txt = val
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    strip_thinking_tags(txt)
}

pub fn build_manga_html_export(pages: &[PathBuf]) -> String {
    let mut combined = String::from(
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\"/><title>Manga Translation</title>\
        <style>body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:24px}\
        .page{display:grid;grid-template-columns:minmax(280px,1fr) 1fr;gap:20px;margin-bottom:32px;background:#1a1a22;border-radius:12px;padding:16px}\
        .page img{max-width:100%;height:auto;border-radius:8px;display:block}\
        .page pre{white-space:pre-wrap;word-break:break-word;font:14px/1.6 system-ui,sans-serif;margin:0}</style></head><body>\n",
    );
    for page in pages {
        let name = page
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (tr_opt, _) = read_page_translation(page);
        let tr = tr_opt.unwrap_or_default();
        let rel_img = format!("../{name}");
        combined.push_str(&format!(
            "<section class=\"page\"><div><h3>{}</h3><img src=\"{}\" alt=\"{}\"/></div><div><h3>Translation</h3><pre>{}</pre></div></section>\n",
            name.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;"),
            rel_img.replace('"', "&quot;"),
            name.replace('"', "&quot;"),
            tr.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
        ));
    }
    combined.push_str("</body></html>\n");
    combined
}

fn mime_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        _ => "image/jpeg",
    }
}

/// Translate a single manga image page using a multimodal Vision LLM.
pub async fn translate_manga_page(
    manifest: &ProviderManifest,
    model_id: &str,
    api_key: &str,
    page_path: &Path,
    extra_glossary: &str,
) -> Result<String> {
    let bytes = std::fs::read(page_path)?;
    let b64 = B64.encode(&bytes);
    let mime = mime_for(page_path);
    let client = shared_http_client();
    let base = manifest.base_url.trim_end_matches('/');

    let mut prompt = MANGA_SYSTEM_PROMPT.to_string();
    if !extra_glossary.trim().is_empty() {
        prompt.push_str("\n\nGlossary:\n");
        prompt.push_str(extra_glossary);
    }

    match manifest.adapter {
        AdapterKind::Anthropic => {
            let body = json!({
                "model": model_id,
                "max_tokens": 2048,
                "system": prompt,
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": { "type": "base64", "media_type": mime, "data": b64 }
                        },
                        { "type": "text", "text": "Translate all dialogue and narration on this page into English." }
                    ]
                }]
            });
            let resp = client
                .post(format!("{base}/messages"))
                .header("x-api-key", api_key)
                .header("anthropic-version", "2023-06-01")
                .json(&body)
                .send()
                .await?;
            let status = resp.status();
            let raw = resp.text().await?;
            let val: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
            if !status.is_success() {
                return Err(anyhow!("HTTP {status}: {raw}"));
            }
            Ok(extract_anthropic_vision_text(&val))
        }
        AdapterKind::Gemini => {
            let model_clean = model_id.trim_start_matches("models/");
            let body = json!({
                "systemInstruction": { "parts": [{ "text": prompt }] },
                "contents": [{
                    "role": "user",
                    "parts": [
                        { "inline_data": { "mime_type": mime, "data": b64 } },
                        { "text": "Translate all dialogue and narration on this page into English." }
                    ]
                }]
            });
            let resp = client
                .post(format!("{base}/models/{model_clean}:generateContent"))
                .header("x-goog-api-key", api_key)
                .json(&body)
                .send()
                .await?;
            let status = resp.status();
            let raw = resp.text().await?;
            let val: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
            if !status.is_success() {
                return Err(anyhow!("HTTP {status}: {raw}"));
            }
            Ok(extract_gemini_vision_text(&val))
        }
        _ => {
            let data_uri = format!("data:{mime};base64,{b64}");
            let body = json!({
                "model": model_id,
                "messages": [
                    { "role": "system", "content": prompt },
                    {
                        "role": "user",
                        "content": [
                            { "type": "image_url", "image_url": { "url": data_uri } },
                            { "type": "text", "text": "Translate all dialogue and narration on this page into English." }
                        ]
                    }
                ],
                "max_tokens": 2048
            });
            let mut builder = client.post(format!("{base}/chat/completions")).json(&body);
            if !api_key.is_empty() {
                builder = builder.header(
                    &manifest.api_key_header,
                    format!("{}{}", manifest.api_key_prefix, api_key),
                );
            }
            let resp = builder.send().await?;
            let status = resp.status();
            let raw = resp.text().await?;
            let val: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
            if !status.is_success() {
                return Err(anyhow!("HTTP {status}: {raw}"));
            }
            Ok(extract_openai_vision_text(&val))
        }
    }
}

/// Translate a single manga page and parse structured bubbles + clean numbered script.
pub async fn translate_manga_page_structured(
    manifest: &ProviderManifest,
    model_id: &str,
    api_key: &str,
    page_path: &Path,
    extra_glossary: &str,
) -> Result<MangaPageTranslation> {
    let raw = translate_manga_page(manifest, model_id, api_key, page_path, extra_glossary).await?;
    Ok(parse_manga_translation_output(&raw))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn natural_sort_orders_manga_pages_numerically() {
        let mut names = vec!["page_10.png", "page_2.png", "page_1.png", "ch10_p2.jpg", "ch2_p10.jpg", "ch2_p2.jpg"];
        names.sort_by(|a, b| natural_sort_key(a).cmp(&natural_sort_key(b)));
        assert_eq!(
            names,
            vec!["ch2_p2.jpg", "ch2_p10.jpg", "ch10_p2.jpg", "page_1.png", "page_2.png", "page_10.png"]
        );
    }

    #[test]
    fn discovers_and_unpacks_cbz_archives_safely_in_natural_order() {
        let tmp = tempfile::tempdir().unwrap();
        let cbz_path = tmp.path().join("vol01.cbz");
        {
            let file = std::fs::File::create(&cbz_path).unwrap();
            let mut zw = zip::ZipWriter::new(file);
            let opts = zip::write::SimpleFileOptions::default();
            for (entry_name, bytes) in [
                ("ch1/page_10.png", b"png10".as_slice()),
                ("ch1/page_2.png", b"png2".as_slice()),
                ("ch1/page_1.png", b"png1".as_slice()),
                ("__MACOSX/ch1/._page_1.png", b"junk".as_slice()),
                ("ch1/.DS_Store", b"junk".as_slice()),
                ("../escape.png", b"evil".as_slice()),
                ("ch1/readme.txt", b"ignored".as_slice()),
            ] {
                zw.start_file(entry_name, opts).unwrap();
                zw.write_all(bytes).unwrap();
            }
            zw.finish().unwrap();
        }

        let pages = discover_manga_pages(&cbz_path).unwrap();
        let names: Vec<String> = pages
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec!["ch1_page_1.png", "ch1_page_2.png", "ch1_page_10.png"]
        );
        assert!(
            !tmp.path().join("escape.png").exists(),
            "zip-slip entry must never escape extraction folder"
        );
    }

    #[test]
    fn parses_structured_fenced_and_plain_manga_outputs() {
        let raw_fenced = "<think>reading bubbles right to left</think>\n```json\n{\"bubbles\":[{\"speaker\":\"Hero\",\"source\":\"行くぞ！\",\"translation\":\"Let's go!\",\"box\":[10,20,200,80]},{\"translation\":\"Wait for me!\"}]}\n```";
        let parsed = parse_manga_translation_output(raw_fenced);
        assert_eq!(parsed.bubbles.len(), 2);
        assert_eq!(parsed.bubbles[0].speaker, "Hero");
        assert_eq!(parsed.bubbles[0].source, "行くぞ！");
        assert_eq!(parsed.bubbles[0].box_norm, Some([10.0, 20.0, 200.0, 80.0]));
        assert_eq!(parsed.text, "1. [Hero] Let's go!\n2. Wait for me!");

        let raw_plain = "1. Watch out!\n2. Too late!";
        let plain = parse_manga_translation_output(raw_plain);
        assert!(plain.bubbles.is_empty());
        assert_eq!(plain.text, "1. Watch out!\n2. Too late!");
    }

    #[test]
    fn extracts_vision_text_from_anthropic_gemini_and_openai_responses() {
        let anthropic = json!({
            "content": [{ "type": "text", "text": "<think>hmm</think>1. Hello!" }]
        });
        assert_eq!(extract_anthropic_vision_text(&anthropic), "1. Hello!");

        let gemini = json!({
            "candidates": [{ "content": { "parts": [{ "text": "1. Hey " }, { "text": "there!" }] } }]
        });
        assert_eq!(extract_gemini_vision_text(&gemini), "1. Hey there!");

        let openai = json!({
            "choices": [{ "message": { "content": "1. OpenAI bubble" } }]
        });
        assert_eq!(extract_openai_vision_text(&openai), "1. OpenAI bubble");
    }

    #[test]
    fn saves_reads_and_exports_manga_translations_to_html() {
        let tmp = tempfile::tempdir().unwrap();
        let p1 = tmp.path().join("01.png");
        let p2 = tmp.path().join("02.png");
        std::fs::write(&p1, b"fake-png-1").unwrap();
        std::fs::write(&p2, b"fake-png-2").unwrap();

        let bubbles = vec![MangaBubble {
            box_norm: None,
            speaker: "Rin".into(),
            source: "すごい！".into(),
            translation: "Amazing <wow> & cool!".into(),
        }];
        save_page_translation(&p1, "1. [Rin] Amazing <wow> & cool!", Some(&bubbles)).unwrap();

        let (read_txt, read_bubbles) = read_page_translation(&p1);
        assert_eq!(read_txt.as_deref(), Some("1. [Rin] Amazing <wow> & cool!"));
        assert_eq!(read_bubbles, bubbles);

        let (empty_txt, empty_bubbles) = read_page_translation(&p2);
        assert!(empty_txt.is_none());
        assert!(empty_bubbles.is_empty());

        let html = build_manga_html_export(&[p1, p2]);
        assert!(html.contains("src=\"../01.png\""));
        assert!(html.contains("Amazing &lt;wow&gt; &amp; cool!"));
        assert!(html.contains("src=\"../02.png\""));
    }

    #[test]
    fn lists_and_deletes_on_demand_manga_models_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        let initial = list_manga_models(tmp.path());
        assert_eq!(initial.len(), 3);
        assert!(initial.iter().all(|m| !m.installed && m.size_bytes == 0));

        // Simulate an installed model file and verify detection + deletion
        let dir = manga_models_dir(tmp.path());
        std::fs::create_dir_all(&dir).unwrap();
        let model_file = dir.join("rtdetr_bubble_v1.onnx");
        std::fs::write(&model_file, b"onnx-stub-bytes").unwrap();

        let after = list_manga_models(tmp.path());
        let det = after.iter().find(|m| m.id == "rtdetr_bubble_v1").unwrap();
        assert!(det.installed);
        assert_eq!(det.size_bytes, 15);

        assert!(delete_manga_model(tmp.path(), "rtdetr_bubble_v1").unwrap());
        assert!(!model_file.exists());
        assert!(!delete_manga_model(tmp.path(), "rtdetr_bubble_v1").unwrap());
    }

    #[test]
    fn manga_ocr_needs_all_its_files_and_lama_is_fp32() {
        let tmp = tempfile::tempdir().unwrap();
        let models = list_manga_models(tmp.path());
        assert!(models.iter().any(|m| m.id == "lama_inpaint_fp32" && m.filename == "lama_fp32.onnx"));
        assert!(!models.iter().any(|m| m.id == "lama_inpaint_fp16"));
        let ocr = models.iter().find(|m| m.id == "manga_ocr_onnx").unwrap();
        assert!(!ocr.installed);

        // the encoder alone is not an installed model
        let dir = manga_models_dir(tmp.path()).join("manga_ocr");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("encoder_model.onnx"), b"x").unwrap();
        let ocr = list_manga_models(tmp.path()).into_iter().find(|m| m.id == "manga_ocr_onnx").unwrap();
        assert!(!ocr.installed);

        for (id, file, _) in MANGA_MODEL_EXTRA_FILES {
            assert_eq!(*id, "manga_ocr_onnx");
            std::fs::write(manga_models_dir(tmp.path()).join(file), b"x").unwrap();
        }
        let ocr = list_manga_models(tmp.path()).into_iter().find(|m| m.id == "manga_ocr_onnx").unwrap();
        assert!(ocr.installed);
        assert!(MANGA_MODEL_EXTRA_FILES.iter().any(|(_, f, _)| f.ends_with("decoder_model.onnx")));
        assert!(MANGA_MODEL_EXTRA_FILES.iter().any(|(_, f, _)| f.ends_with("vocab.txt")));

        assert!(delete_manga_model(tmp.path(), "manga_ocr_onnx").unwrap());
        assert!(!dir.exists());
    }
}