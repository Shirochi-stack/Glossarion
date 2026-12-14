//! Manga page files, local model downloads and the structured translation output of a page.
//! The page pipeline itself (detection, OCR, translation, cleaning, typesetting) is in `manga_pipeline`.

use anyhow::{anyhow, Result};
use glossarion_providers::adapter::strip_thinking_tags;
use serde::{Deserialize, Serialize};
use serde_json::Value;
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

/// One downloadable file of a local model, with its size and the SHA-256 Hugging Face publishes for
/// it (LFS object id; empty for small non-LFS files).
struct ModelFile {
    filename: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
}

struct ModelSpec {
    id: &'static str,
    name: &'static str,
    role: &'static str,
    description: &'static str,
    approx_mb: u32,
    files: &'static [ModelFile],
}

const MANGA_MODEL_CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "rtdetr_bubble_v1",
        name: "RT-DETR Speech Bubble Detector",
        role: "detector",
        description: "Detects manga speech bubbles, text bubbles and free text (ONNX).",
        approx_mb: 161,
        files: &[ModelFile {
            filename: "rtdetr_bubble_v1.onnx",
            url: "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/main/detector.onnx",
            size: 168_481_531,
            sha256: "065744e91c0594ad8663aa8b870ce3fb27222942eded5a3cc388ce23421bd195",
        }],
    },
    ModelSpec {
        id: "lama_manga_onnx",
        name: "LaMa Manga Inpainter (anime / manga)",
        role: "inpaint",
        description: "Erases the original text and redraws the bubble or art behind it (ONNX, any size). Used for the anime / manga cleaning method.",
        approx_mb: 197,
        files: &[ModelFile {
            filename: "lama-manga-dynamic.onnx",
            url: "https://huggingface.co/ogkalu/lama-manga-onnx-dynamic/resolve/main/lama-manga-dynamic.onnx",
            size: 206_291_843,
            sha256: "de31ffa5ba26916b8ea35319f6c12151ff9654d4261bccf0583a69bb095315f9",
        }],
    },
    ModelSpec {
        id: "lama_inpaint_fp16",
        name: "LaMa Inpainter (Carve, 512 x 512)",
        role: "inpaint",
        description: "General LaMa text inpainter (ONNX, fixed 512 x 512). Used for the lama cleaning method.",
        approx_mb: 199,
        files: &[ModelFile {
            filename: "lama_fp32.onnx",
            url: "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
            size: 208_044_816,
            sha256: "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
        }],
    },
    ModelSpec {
        id: "manga_ocr_onnx",
        name: "MangaOCR Local Model",
        role: "ocr",
        description: "Offline Japanese manga OCR (ONNX encoder, decoder and vocabulary). Used when the OCR provider is manga-ocr.",
        approx_mb: 440,
        files: &[
            ModelFile {
                filename: "manga_ocr_encoder.onnx",
                url: "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/encoder_model.onnx",
                size: 343_454_249,
                sha256: "15fa8155fe9bc1a7d25d9bb353debaa4def033d0174e907dbd2dd6d995def85f",
            },
            ModelFile {
                filename: "manga_ocr_decoder.onnx",
                url: "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/decoder_model.onnx",
                size: 117_480_262,
                sha256: "ef7765261e9d1cdc34d89356986c2bbc2a082897f753a89605ae80fdfa61f5e8",
            },
            ModelFile {
                filename: "manga_ocr_vocab.txt",
                url: "https://huggingface.co/mayocream/manga-ocr-onnx/resolve/main/vocab.txt",
                size: 30_216,
                sha256: "",
            },
        ],
    },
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

fn spec_info(dir: &Path, spec: &ModelSpec) -> MangaModelInfo {
    let mut size_bytes = 0u64;
    let mut installed = true;
    for f in spec.files {
        match std::fs::metadata(dir.join(f.filename)) {
            Ok(m) if m.is_file() && m.len() > 0 => size_bytes += m.len(),
            _ => installed = false,
        }
    }
    let primary = &spec.files[0];
    MangaModelInfo {
        id: spec.id.into(),
        name: spec.name.into(),
        role: spec.role.into(),
        description: spec.description.into(),
        filename: primary.filename.into(),
        approx_mb: spec.approx_mb,
        url: primary.url.into(),
        installed,
        size_bytes,
        path: dir.join(primary.filename).to_string_lossy().into_owned(),
    }
}

/// List all on-demand Manga ONNX models and their local install status (0 MB until downloaded).
pub fn list_manga_models(data_dir: &Path) -> Vec<MangaModelInfo> {
    let dir = manga_models_dir(data_dir);
    MANGA_MODEL_CATALOG.iter().map(|s| spec_info(&dir, s)).collect()
}

/// Size of a model's missing files (a resumed `.part` file counts as not yet downloaded).
pub fn model_download_bytes(data_dir: &Path, model_id: &str) -> u64 {
    let Some(spec) = MANGA_MODEL_CATALOG.iter().find(|m| m.id == model_id) else {
        return 0;
    };
    let dir = manga_models_dir(data_dir);
    spec.files
        .iter()
        .filter(|f| !std::fs::metadata(dir.join(f.filename)).map(|m| m.len() > 0).unwrap_or(false))
        .map(|f| f.size)
        .sum()
}

/// Download a specific on-demand Manga model (resumable `.part` files, size and SHA-256 checked,
/// renamed to the final name only when whole).
pub async fn download_manga_model(data_dir: &Path, model_id: &str) -> Result<MangaModelInfo> {
    let client = crate::manga_deps::download_client();
    let cancel = tokio_util::sync::CancellationToken::new();
    download_manga_model_with(&client, data_dir, model_id, &cancel, &mut |_| {}).await
}

/// [`download_manga_model`] with a cancel token and a progress callback (bytes of this model so far).
pub async fn download_manga_model_with(
    client: &reqwest::Client,
    data_dir: &Path,
    model_id: &str,
    cancel: &tokio_util::sync::CancellationToken,
    on_bytes: &mut (dyn FnMut(u64) + Send),
) -> Result<MangaModelInfo> {
    let spec = MANGA_MODEL_CATALOG
        .iter()
        .find(|m| m.id == model_id)
        .ok_or_else(|| anyhow!("Unknown manga model '{model_id}'"))?;
    let dir = manga_models_dir(data_dir);
    std::fs::create_dir_all(&dir)?;
    let mut done_before: u64 = 0;
    for file in spec.files {
        let final_path = dir.join(file.filename);
        if std::fs::metadata(&final_path).map(|m| m.len() > 0).unwrap_or(false) {
            continue;
        }
        let base = done_before;
        let size = (file.size > 0).then_some(file.size);
        let sha = (!file.sha256.is_empty()).then_some(file.sha256);
        crate::manga_deps::download_verified(client, file.url, &final_path, size, sha, cancel, &mut |n| on_bytes(base + n))
            .await?;
        done_before += file.size;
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
        .find(|m| m.id == model_id)
        .ok_or_else(|| anyhow!("Unknown manga model '{model_id}'"))?;
    let dir = manga_models_dir(data_dir);
    let mut removed = false;
    for f in spec.files {
        let path = dir.join(f.filename);
        if path.is_file() {
            std::fs::remove_file(&path)?;
            removed = true;
        }
    }
    Ok(removed)
}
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
        assert_eq!(initial.len(), 4);
        assert!(initial.iter().all(|m| !m.installed && m.size_bytes == 0));

        let dir = manga_models_dir(tmp.path());
        std::fs::create_dir_all(&dir).unwrap();
        let model_file = dir.join("rtdetr_bubble_v1.onnx");
        std::fs::write(&model_file, b"onnx-stub-bytes").unwrap();

        let after = list_manga_models(tmp.path());
        let det = after.iter().find(|m| m.id == "rtdetr_bubble_v1").unwrap();
        assert!(det.installed);
        assert_eq!(det.size_bytes, 15);

        // MangaOCR is only installed when all three files are there
        std::fs::write(dir.join("manga_ocr_encoder.onnx"), b"e").unwrap();
        std::fs::write(dir.join("manga_ocr_decoder.onnx"), b"d").unwrap();
        let ocr = list_manga_models(tmp.path()).into_iter().find(|m| m.id == "manga_ocr_onnx").unwrap();
        assert!(!ocr.installed);
        std::fs::write(dir.join("manga_ocr_vocab.txt"), b"v").unwrap();
        let ocr = list_manga_models(tmp.path()).into_iter().find(|m| m.id == "manga_ocr_onnx").unwrap();
        assert!(ocr.installed);
        assert_eq!(ocr.size_bytes, 3);
        assert!(delete_manga_model(tmp.path(), "manga_ocr_onnx").unwrap());
        assert!(!dir.join("manga_ocr_vocab.txt").exists());

        assert!(delete_manga_model(tmp.path(), "rtdetr_bubble_v1").unwrap());
        assert!(!model_file.exists());
        assert!(!delete_manga_model(tmp.path(), "rtdetr_bubble_v1").unwrap());
    }

    #[test]
    fn model_catalog_files_match_the_vision_module() {
        use crate::manga_vision::*;
        let files: Vec<&str> = MANGA_MODEL_CATALOG.iter().flat_map(|s| s.files.iter().map(|f| f.filename)).collect();
        for expected in [DETECTOR_FILE, LAMA_CARVE_FILE, LAMA_MANGA_FILE, OCR_ENCODER_FILE, OCR_DECODER_FILE, OCR_VOCAB_FILE] {
            assert!(files.contains(&expected), "{expected} missing from the catalog");
        }
    }
}