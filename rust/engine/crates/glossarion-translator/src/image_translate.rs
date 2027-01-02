//! Translation of the images inside EPUB chapters (`src/image_translator.py`, the image part of
//! `TransateKRtoEN.py`) and vision OCR of image-only books (`vision_ocr_source_epub.py`).
//!
//! Each `<img>` of a chapter goes to a vision model through the shared dispatcher. Before that the
//! image is compressed (Compression settings) and cleaned of watermarks, as PySide6 does
//! (`image_prep.rs`). Tall images are cut into chunks (at whitespace gaps with Smart Line-boundary
//! Chunking, else overlapping slices). In "vision" output mode the chunks are read first (OCR prompts,
//! several at once with Batch Vision API Requests), merged, and the text is then translated; otherwise
//! the model reads and translates each chunk, or every chunk in one request in the direct-image legacy
//! mode. Every prompt is a setting whose default is Python's wording.

use crate::image_prep::{self, CompressionSettings, WatermarkSettings};
use crate::manga_pipeline::PageEnv;
use anyhow::{anyhow, Result};
use base64::Engine as _;
use futures::StreamExt;
use glossarion_core::config::ConfigStore;
use glossarion_core::relations_view::RequestChapter;
use glossarion_core::glossary_request::GlossaryRequest;
use glossarion_providers::ImageAttachment;
use image::DynamicImage;
use regex::Regex;
use std::path::{Path, PathBuf};

pub const DEFAULT_VISION_OCR_PROMPT: &str = "Extract all readable text that is physically present in the image, in natural reading order. Return Markdown only, not HTML. \
Output plain text by default. Use Markdown only to preserve visible source structure or styling when it is actually present in the image: paragraph breaks, meaningful line breaks, bullet lists, numbered lists, blockquotes, tables, bold, italic, strikethrough/deleted text, inline code/code blocks, or visibly printed Markdown characters. \
Do not invent Markdown formatting. \
If the image is primarily cover art, character art, scene illustration, splash art, decorative art, a poster, or a promotional image, reply exactly No when the only readable text is a logo, watermark, title/author/credit text, short decorative words, background writing, or other incidental non-story text. \
Do not OCR incidental text from illustrated covers or splash images. \
If the image is primarily a text page, title page, chapter title page, document/table/list page, speech-bubble comic page, or mostly blank page with readable non-decorative text, output the readable text. \
Reply exactly No only when there is no readable text, or when the image is illustration/decorative/cover art whose readable text is only incidental. \
Do not reproduce every visual wrap from the image; merge wrapped lines that belong to the same sentence or paragraph unless the line break is semantically intentional. \
Preserve visible textual marks when possible, including brackets, parentheses, quote marks, symbols, and emotes/emoticons. \
For Chinese/Japanese/Korean text with small pronunciation guides above or beside the main characters, OCR only the main/base characters and ignore the pronunciation guides. \
For pinyin-over-Chinese images, output the Chinese characters only; do not output the pinyin unless the pinyin is standalone text with no matching Chinese base text. \
Do not translate, summarize, explain, annotate, transliterate, romanize, or add pronunciation guides. \
Do not output duplicate reading lines such as pinyin, romaji, furigana, Jyutping, or Latin readings when they are attached to the same base text.";

pub const DEFAULT_VISION_OCR_USER_PROMPT: &str = "OCR this image/chunk. Return Markdown only with the literal main/base source text. \
If this is primarily cover/illustration/splash/decorative art and the readable text is only logo, watermark, title/author/credit text, short decorative words, or background writing, reply exactly No. \
If this is primarily a text/title/chapter/document/comic page with readable non-decorative text, output it. Reply exactly No only when there is no readable text or only incidental cover/illustration text. \
Ignore pinyin/romaji/furigana/Jyutping pronunciation guides attached to base characters. Do not translate.\n\nContext:\n{context}";

pub const DEFAULT_VISION_OCR_COMBINED_CONTEXT_PROMPT: &str = "The Markdown OCR text below was assembled from {chunk_count} tall-image chunk(s). \
Translate it as one continuous passage, preserving narrative flow and Markdown structure. {ocr_overlap_instruction}";

pub const DEFAULT_VISION_OCR_OVERLAP_INSTRUCTION: &str =
    "Remove OCR-only duplicated text caused by the overlapping pixels between adjacent image chunks.";

pub const DEFAULT_VISION_OCR_TRANSLATION_USER_PROMPT: &str = "{context}\n\n\
Translate the following Markdown OCR text according to the system prompt. \
Return only the translated text. Preserve the Markdown paragraph, heading, list, table, blockquote, emphasis, and line-break structure.\n\n\
<OCR_TEXT>\n{ocr_text}\n</OCR_TEXT>";

pub const DEFAULT_IMAGE_CHUNK_PROMPT: &str = "This is part {chunk_idx} of {total_chunks} of a longer image. You must maintain the narrative flow with the previous chunks while following all system prompt guidelines previously mentioned. {context}";

#[derive(Debug, Clone, PartialEq)]
pub struct ImageSettings {
    pub enabled: bool,
    pub vision_mode: bool,
    pub skip_translation: bool,
    pub chunk_height: u32,
    pub overlap_percent: f32,
    pub min_overlap_px: u32,
    /// `< 0` means no limit.
    pub max_images: i64,
    pub chunk_prompt: String,
    pub ocr_prompt: String,
    pub ocr_user_prompt: String,
    pub combined_context_prompt: String,
    pub translation_user_prompt: String,
    /// `hide_image_translation_label`: no image beside the translation, web links removed.
    pub hide_label: bool,
    /// `webnovel_min_height`: taller (and narrow) images are long text images; the original is
    /// folded into a "View Original Image" box.
    pub webnovel_min_height: u32,
    /// `image_smart_chunking`
    pub smart_chunking: bool,
    /// `single_api_image_chunks`: every chunk of a tall image in one request.
    pub single_api_chunks: bool,
    /// `vision_ocr_fuzzy_chunk_dedupe`
    pub fuzzy_chunk_dedupe: bool,
    /// Parallel OCR requests for the chunks of one image (`vision_ocr_batch_translation`,
    /// `vision_ocr_batch_size`); 1 when batching is off.
    pub ocr_parallel: usize,
    pub compression: CompressionSettings,
    pub watermark: WatermarkSettings,
    /// The book's output folder: compressed / cleaned copies are saved under its `OCR/`.
    pub output_dir: Option<PathBuf>,
}

fn int_setting(cfg: &ConfigStore, key: &str, default: i64) -> i64 {
    cfg.get(key)
        .ok()
        .flatten()
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
        .unwrap_or(default)
}

/// `_vision_ocr_batch_size_for_run`: Vision OCR Batch Size when set (shared between the chapter
/// workers of Batch Translation), else the Batch Translation size per chapter worker, else 1.
/// Python counts every one of `batch_size` chapter workers as busy unless a scheduler says otherwise.
pub fn vision_ocr_parallel(cfg: &ConfigStore) -> usize {
    if !cfg.get_bool_any(&["vision_ocr_batch_translation"], true) {
        return 1;
    }
    let batch_enabled =
        cfg.get_bool_any(&["batch_translation"], true) && cfg.get_bool_any(&["enable_batch_translation"], true);
    let batch_size = cfg.get_u64_any(&["batch_size"], 5).clamp(1, 64) as i64;
    let chapter_workers = batch_size.max(1);
    let requested = int_setting(cfg, "vision_ocr_batch_size", -1);
    let n = if requested <= 0 {
        if batch_enabled {
            (batch_size / chapter_workers).max(1)
        } else {
            1
        }
    } else if batch_enabled && chapter_workers > 1 {
        (requested / chapter_workers).max(1)
    } else {
        requested
    };
    n.clamp(1, 64) as usize
}

fn prompt_or(cfg: &ConfigStore, key: &str, default: &str) -> String {
    match cfg.get_str(key) {
        Some(s) if !s.trim().is_empty() => s.trim().to_string(),
        _ => default.to_string(),
    }
}

impl ImageSettings {
    pub fn load(cfg: &ConfigStore) -> Self {
        let max = cfg
            .get("max_images_per_chapter_v2")
            .ok()
            .flatten()
            .or_else(|| cfg.get("max_images_per_chapter").ok().flatten())
            .and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
            .unwrap_or(-1);
        Self {
            enabled: cfg.get_bool_any(&["enable_image_translation"], false),
            vision_mode: cfg
                .get_str("output_mode")
                .map(|m| m.trim().eq_ignore_ascii_case("vision"))
                .unwrap_or(false),
            skip_translation: cfg.get_bool_any(&["vision_ocr_skip_translation"], false),
            chunk_height: cfg.get_u64_any(&["image_chunk_height"], 1500) as u32,
            overlap_percent: cfg.get_f64_any(&["image_chunk_overlap", "image_chunk_overlap_percent"], 3.0) as f32,
            min_overlap_px: cfg.get_u64_any(&["image_chunk_min_overlap_pixels"], 80) as u32,
            max_images: max,
            chunk_prompt: prompt_or(cfg, "image_chunk_prompt", DEFAULT_IMAGE_CHUNK_PROMPT),
            ocr_prompt: prompt_or(cfg, "vision_ocr_prompt", DEFAULT_VISION_OCR_PROMPT),
            ocr_user_prompt: prompt_or(cfg, "vision_ocr_user_prompt", DEFAULT_VISION_OCR_USER_PROMPT),
            combined_context_prompt: prompt_or(
                cfg,
                "vision_ocr_combined_context_prompt",
                DEFAULT_VISION_OCR_COMBINED_CONTEXT_PROMPT,
            ),
            translation_user_prompt: prompt_or(
                cfg,
                "vision_ocr_translation_user_prompt",
                DEFAULT_VISION_OCR_TRANSLATION_USER_PROMPT,
            ),
            hide_label: cfg.get_bool_any(&["hide_image_translation_label"], true),
            webnovel_min_height: cfg.get_u64_any(&["webnovel_min_height"], 1000) as u32,
            smart_chunking: cfg.get_bool_any(&["image_smart_chunking"], true),
            single_api_chunks: cfg.get_bool_any(&["single_api_image_chunks"], false),
            fuzzy_chunk_dedupe: cfg.get_bool_any(&["vision_ocr_fuzzy_chunk_dedupe"], false),
            ocr_parallel: vision_ocr_parallel(cfg),
            compression: CompressionSettings::load(cfg),
            watermark: WatermarkSettings::load(cfg),
            output_dir: None,
        }
    }
}

/// `[start, end)` rows of each chunk of an image `height` pixels tall (plain overlapping slices;
/// `translate_image_bytes` uses the smart whitespace cuts when they are on).
pub fn chunk_ranges(height: u32, s: &ImageSettings) -> Vec<(u32, u32)> {
    if s.chunk_height == 0 || height <= s.chunk_height {
        return vec![(0, height)];
    }
    image_prep::plan_chunks(None, height, s.chunk_height, s.overlap_percent, s.min_overlap_px, false)
}

/// Python's `is_long_text`: a tall, narrow web-novel text image.
pub fn is_long_text(width: u32, height: u32, min_height: u32) -> bool {
    height > min_height && height > 0 && (width as f64 / height as f64) < 0.5
}

/// An OCR reply that means "no story text here".
pub fn is_ocr_no(text: &str) -> bool {
    let t = text.trim().trim_matches(|c: char| c == '.' || c == '"' || c == '`').trim();
    t.eq_ignore_ascii_case("no") || t.is_empty()
}

fn fill(template: &str, pairs: &[(&str, String)]) -> String {
    let mut out = template.to_string();
    for (k, v) in pairs {
        out = out.replace(&format!("{{{k}}}"), v);
    }
    out
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn url_re() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"https?://[^\s<>"{}|\\^`\[\]]+(?:\.[^\s<>"{}|\\^`\[\]]+)*"#).unwrap())
}

/// `_remove_http_links`: web links removed and whitespace runs collapsed.
pub fn remove_http_links(text: &str) -> String {
    let no_urls = url_re().replace_all(text, "");
    no_urls.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Hide Image Translation Label: links removed from the translation (`_create_html_output`).
pub fn hidden_label_text(text: &str) -> String {
    let cleaned = remove_http_links(text);
    let trimmed = text.trim();
    let only_url = url_re().find(trimmed).map(|m| m.start() == 0 && m.end() == trimmed.len()).unwrap_or(false);
    if cleaned.is_empty() && only_url {
        "[Image contains only URL]".to_string()
    } else {
        cleaned
    }
}

/// The image of a long web-novel text image, folded away as in Python's `_create_html_output`.
pub fn webnovel_image_html(img_tag: &str) -> String {
    format!("<details>\n<summary>📖 View Original Image</summary>\n{img_tag}\n</details>")
}

/// The translation block with the image as PySide6 lays it out: no image (and no links) with Hide
/// Image Translation Label, the image folded in a details box for long text images, else beside it.
pub fn image_output_html(img_tag: &str, text: &str, keep_image: bool, hide_label: bool, long_text: bool) -> String {
    if hide_label {
        return translation_html(img_tag, &hidden_label_text(text), false);
    }
    if keep_image && long_text {
        let block = translation_html("", text, false);
        let inner = block
            .strip_prefix("<div class=\"translated-text-only\">")
            .and_then(|b| b.strip_suffix("</div>"))
            .unwrap_or(&block)
            .to_string();
        return format!(
            "<div class=\"image-with-translation webnovel-image\">{}{inner}</div>",
            webnovel_image_html(img_tag)
        );
    }
    translation_html(img_tag, text, keep_image)
}

/// The translated text as the `image-translation` block Python writes under the image.
pub fn translation_html(img_tag: &str, text: &str, keep_image: bool) -> String {
    let paragraphs: String = text
        .split("\n\n")
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .map(|p| format!("<p>{}</p>", escape_html(p).replace('\n', "<br/>")))
        .collect::<Vec<_>>()
        .join("\n");
    let block = format!("<div class=\"image-translation\">{paragraphs}</div>");
    if keep_image {
        format!("<div class=\"image-with-translation\">{img_tag}{block}</div>")
    } else {
        format!("<div class=\"translated-text-only\">{block}</div>")
    }
}

/// One image's translation and whether it is a long web-novel text image.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageText {
    pub text: String,
    pub long_text: bool,
}

fn to_attachment(bytes: Vec<u8>, format: &str) -> ImageAttachment {
    ImageAttachment {
        mime: glossarion_core::image_codec::mime_for(format).to_string(),
        data_b64: base64::engine::general_purpose::STANDARD.encode(bytes),
    }
}

/// The image the model sees: compressed first (Compression settings), then cleaned of watermarks,
/// as `translate_image` does. Failures keep the image as it was (Python logs and goes on).
pub fn prepare_image(env: Option<&PageEnv<'_>>, s: &ImageSettings, bytes: &[u8], name: &str) -> Result<DynamicImage> {
    let warn = |text: String| {
        if let Some(env) = env {
            env.bus.log_stage(env.job_id, env.book_id, "translate", "warn", "image_prep", text, None);
        }
    };
    let out_dir = s.output_dir.as_deref();
    let mut work_name = name.to_string();
    let compressed = match image_prep::compress_image(bytes, name, s.chunk_height.max(1), &s.compression, out_dir) {
        Ok(c) => c,
        Err(e) => {
            warn(format!("image compression of {name} failed: {e}"));
            None
        }
    };
    let img = match &compressed {
        Some(c) => {
            let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
            let stem = base.rsplit_once('.').map(|(a, _)| a).unwrap_or(base);
            work_name = format!("{stem}_compressed.{}", c.format);
            image::load_from_memory(&c.bytes).map_err(|e| anyhow!("cannot decode the compressed image {name}: {e}"))?
        }
        None => image::load_from_memory(bytes).map_err(|e| anyhow!("cannot decode image {name}: {e}"))?,
    };
    match image_prep::preprocess_for_watermarks(&img, &work_name, &s.watermark, out_dir) {
        Ok((cleaned, _)) => Ok(cleaned),
        Err(e) => {
            warn(format!("watermark preprocessing of {name} failed: {e}"));
            Ok(img)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Vision OCR text cache (`_load_saved_ocr_text` / `_save_ocr_text` in image_translator.py)
// ---------------------------------------------------------------------------------------------

/// Which image a cached OCR text belongs to: the chapter number, the image's place in the chapter
/// (both from 1) and its file name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrCacheId {
    pub chapter_num: usize,
    pub image_idx: usize,
    pub basename: String,
}

/// `_safe_ocr_stem`: the file name without its extension, with characters Windows forbids replaced.
pub fn safe_ocr_stem(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stem = match base.rfind('.') {
        Some(dot) if dot > 0 => &base[..dot],
        _ => base,
    };
    let cleaned: String = stem
        .chars()
        .map(|c| if "<>:\"/\\|?*".contains(c) || c.is_control() { '_' } else { c })
        .collect();
    let cleaned = cleaned.trim_matches(|c| c == ' ' || c == '.' || c == '_').to_string();
    if cleaned.is_empty() { "image".into() } else { cleaned }
}

impl OcrCacheId {
    /// `ch{NNN}_img{NN}_{stem}`.
    pub fn stem(&self) -> String {
        format!("ch{:03}_img{:02}_{}", self.chapter_num, self.image_idx, safe_ocr_stem(&self.basename))
    }
}

/// The settings that change what OCR reads from an image (`_ocr_cache_settings_signature`): another
/// value empties the cache.
pub fn ocr_cache_signature(s: &ImageSettings) -> serde_json::Value {
    serde_json::json!({
        "cache_version": 1,
        "webnovel_min_height": s.webnovel_min_height,
        "max_images_per_chapter": s.max_images,
        "image_chunk_height": s.chunk_height,
        "image_chunk_overlap_percent": s.overlap_percent,
        "image_chunk_min_overlap_pixels": s.min_overlap_px,
        "image_smart_chunking": s.smart_chunking,
        "vision_ocr_fuzzy_chunk_dedupe": s.fuzzy_chunk_dedupe,
    })
}

const OCR_CACHE_KINDS: [&str; 3] = ["single", "chunks", "combined"];

/// Check the cache's settings signature (`<output>/OCR/.cache`); a different one empties the cache.
pub fn ensure_ocr_cache(output_dir: &Path, s: &ImageSettings) {
    let ocr = output_dir.join("OCR");
    let marker = ocr.join(".cache");
    let signature = ocr_cache_signature(s);
    let current = std::fs::read(&marker)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v.get("settings").cloned());
    if current.as_ref() == Some(&signature) {
        return;
    }
    if current.is_some() {
        for kind in OCR_CACHE_KINDS {
            let _ = std::fs::remove_dir_all(ocr.join(kind));
        }
    }
    let _ = std::fs::create_dir_all(&ocr);
    let body = serde_json::json!({ "settings": signature, "updated_at": chrono::Utc::now().to_rfc3339() });
    let _ = std::fs::write(&marker, serde_json::to_vec_pretty(&body).unwrap_or_default());
}

/// The saved OCR text of an image and whether it came from several chunks; `""` is an image OCR
/// found no text in.
pub fn load_cached_ocr(output_dir: &Path, id: &OcrCacheId) -> Option<(String, bool)> {
    let stem = id.stem();
    for (kind, multi) in [("single", false), ("combined", true)] {
        if let Ok(text) = std::fs::read_to_string(output_dir.join("OCR").join(kind).join(format!("{stem}.txt"))) {
            return Some((text, multi));
        }
    }
    None
}

/// Save the OCR text of an image (`single/` for one chunk, `combined/` for several).
pub fn save_cached_ocr(output_dir: &Path, id: &OcrCacheId, multi: bool, text: &str) {
    let dir = output_dir.join("OCR").join(if multi { "combined" } else { "single" });
    if std::fs::create_dir_all(&dir).is_ok() {
        let _ = std::fs::write(dir.join(format!("{}.txt", id.stem())), text);
    }
}

/// The OCR of one image: its text (chunks merged), how many chunks were read and whether it is a long
/// web-novel text image.
#[derive(Debug, Clone, PartialEq)]
pub struct OcrText {
    pub text: String,
    pub chunks: usize,
    pub long_text: bool,
}

/// Read the text of one image with the vision model (no translation), or take it from the OCR cache
/// when `cache` names the image. `None` when the image has no text.
pub async fn ocr_image_bytes(
    env: &PageEnv<'_>,
    s: &ImageSettings,
    bytes: &[u8],
    tag: &str,
    cache: Option<&OcrCacheId>,
) -> Result<Option<OcrText>> {
    let out_dir = s.output_dir.clone();
    if let (Some(dir), Some(id)) = (out_dir.as_deref(), cache) {
        if let Some((text, multi)) = load_cached_ocr(dir, id) {
            let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes))
                .with_guessed_format()
                .ok()
                .and_then(|r| r.into_dimensions().ok())
                .unwrap_or((0, 0));
            if text.trim().is_empty() {
                return Ok(None);
            }
            let chunks = if multi { chunk_ranges(h, s).len().max(2) } else { 1 };
            return Ok(Some(OcrText { text, chunks, long_text: is_long_text(w, h, s.webnovel_min_height) }));
        }
    }
    let img = prepare_image(Some(env), s, bytes, tag)?;
    let (w, h) = (img.width(), img.height());
    let long_text = is_long_text(w, h, s.webnovel_min_height);
    let ranges = if s.chunk_height == 0 || h <= s.chunk_height {
        vec![(0, h)]
    } else {
        image_prep::plan_chunks(Some(&img), h, s.chunk_height, s.overlap_percent, s.min_overlap_px, s.smart_chunking)
    };
    let total = ranges.len();
    let max_tokens = Some(env.settings.output_token_limit(env.config).unwrap_or(8192));
    // read every chunk (several at once with Batch Vision API Requests), then merge
    let mut atts = Vec::with_capacity(total);
    for (y0, y1) in &ranges {
        let (b, f) = image_prep::chunk_bytes(&img.crop_imm(0, *y0, w, y1 - y0), &s.compression, None)?;
        atts.push(to_attachment(b, &f));
    }
    let user = fill(&s.ocr_user_prompt, &[("context", String::new())]);
    let system_ocr = s.ocr_prompt.clone();
    let results: Vec<Result<String>> = futures::stream::iter(atts.into_iter().enumerate().map(|(i, att)| {
        let user = user.clone();
        let system_ocr = system_ocr.clone();
        let chunk_tag = format!("{tag}#{}", i + 1);
        async move {
            if env.cancel.is_cancelled() {
                return Err(anyhow!("stopped"));
            }
            env.call("image_translate", &chunk_tag, &system_ocr, &user, vec![att], max_tokens).await
        }
    }))
    .buffered(s.ocr_parallel.max(1))
    .collect()
    .await;
    let mut pieces = Vec::new();
    for r in results {
        let ocr = glossarion_providers::adapter::strip_thinking_tags(&r?).trim().to_string();
        if !is_ocr_no(&ocr) {
            pieces.push(ocr);
        }
    }
    let joined = if pieces.is_empty() {
        String::new()
    } else if total > 1 {
        image_prep::combine_ocr_chunks(&pieces, s.fuzzy_chunk_dedupe)
    } else {
        pieces.join("\n\n")
    };
    if let (Some(dir), Some(id)) = (out_dir.as_deref(), cache) {
        save_cached_ocr(dir, id, total > 1, &joined);
    }
    if joined.trim().is_empty() {
        return Ok(None);
    }
    Ok(Some(OcrText { text: joined, chunks: total, long_text }))
}

// ---------------------------------------------------------------------------------------------
// Finished image translations, kept so that translating a chapter's prose again does not translate
// its images again (`reusing_saved_translations` in image_translator.py)
// ---------------------------------------------------------------------------------------------

/// The file of this exact request: another model, prompt, glossary entry or picture is another file.
pub fn saved_translation_path(output_dir: &Path, model: &str, system: &str, user: &str, atts: &[ImageAttachment]) -> PathBuf {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for part in [model, system, user].into_iter().chain(atts.iter().flat_map(|a| [a.mime.as_str(), a.data_b64.as_str()])) {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part.as_bytes());
    }
    let name: String = hash.finalize().iter().take(20).map(|b| format!("{b:02x}")).collect();
    output_dir.join("OCR").join("translations").join("reuse").join(format!("{name}.json"))
}

pub fn load_saved_translation(path: &Path) -> Option<String> {
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    value.get("text")?.as_str().filter(|t| !t.trim().is_empty()).map(str::to_string)
}

pub fn store_saved_translation(path: &Path, text: &str) {
    if text.trim().is_empty() {
        return;
    }
    let Some(dir) = path.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let temp = path.with_extension(format!("{}.tmp", uuid::Uuid::new_v4().simple()));
    let body = serde_json::json!({ "text": text }).to_string();
    if std::fs::write(&temp, body).is_ok() && std::fs::rename(&temp, path).is_err() {
        let _ = std::fs::remove_file(&temp);
    }
}

/// Characters of page text outside headings, `<head>` and pictures.
fn non_header_text_length(html: &str) -> usize {
    static SKIP: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static TAG: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let skip = SKIP.get_or_init(|| {
        Regex::new(r"(?is)<head\b.*?</head\s*>|<title\b.*?</title\s*>|<script\b.*?</script\s*>|<style\b.*?</style\s*>|<h1\b.*?</h1\s*>|<h2\b.*?</h2\s*>|<h3\b.*?</h3\s*>|<h4\b.*?</h4\s*>|<h5\b.*?</h5\s*>|<h6\b.*?</h6\s*>").unwrap()
    });
    let tag = TAG.get_or_init(|| Regex::new(r"(?s)<[^>]*>").unwrap());
    let body = skip.replace_all(html, "");
    tag.replace_all(&body, "").chars().filter(|c| !c.is_whitespace()).count()
}

/// Send one image translation request, or take the saved answer to the same request when `reuse` is on.
/// Every complete answer is saved (`_store_saved_translation`).
#[allow(clippy::too_many_arguments)]
async fn call_saved(
    env: &PageEnv<'_>,
    s: &ImageSettings,
    reuse: bool,
    tag: &str,
    system: &str,
    user: &str,
    atts: Vec<ImageAttachment>,
    max_tokens: Option<u32>,
) -> Result<String> {
    let path = s.output_dir.as_deref().map(|dir| saved_translation_path(dir, env.model_spec, system, user, &atts));
    if let Some(saved) = path.as_deref().filter(|_| reuse).and_then(load_saved_translation) {
        env.bus.log_stage(
            env.job_id,
            env.book_id,
            "translate",
            "info",
            "image_translation_reused",
            format!("♻️ {tag}: image unchanged since its last translation; using the saved translation"),
            None,
        );
        return Ok(saved);
    }
    let response = env.call_response("image_translate", tag, system, user, atts, max_tokens).await?;
    let text = glossarion_providers::adapter::strip_thinking_tags(&response.text).trim().to_string();
    // truncated, refused and error answers are never reused
    let reason = response.finish_reason.as_deref().unwrap_or("stop").trim().to_ascii_lowercase();
    let complete = !response.forced_truncated
        && matches!(reason.as_str(), "stop" | "end_turn" | "stop_sequence" | "completed" | "none")
        && !crate::chapter_rules::is_qa_failed_response(&text, false, 500);
    if let Some(path) = path.filter(|_| complete) {
        store_saved_translation(&path, &text);
    }
    Ok(text)
}

/// Read and translate one image's bytes; `None` when the image has no story text.
pub async fn translate_image_bytes(env: &PageEnv<'_>, s: &ImageSettings, bytes: &[u8], tag: &str) -> Result<Option<ImageText>> {
    translate_image_bytes_cached(env, s, bytes, tag, None, false).await
}

/// [`translate_image_bytes`]; in the Vision OCR output mode the OCR text of the image named by
/// `cache` comes from (and goes to) the OCR cache, so the source prepass and the translation read
/// each image once. With `reuse`, a request identical to a finished one takes its saved answer.
pub async fn translate_image_bytes_cached(
    env: &PageEnv<'_>,
    s: &ImageSettings,
    bytes: &[u8],
    tag: &str,
    cache: Option<&OcrCacheId>,
    reuse: bool,
) -> Result<Option<ImageText>> {
    let max_tokens = Some(env.settings.output_token_limit(env.config).unwrap_or(8192));
    let language = env.settings.target_language.clone();
    let main_prompt = crate::manga_pipeline::apply_language(
        &glossarion_core::profiles::apply_split_marker_instruction(
            &glossarion_core::profiles::active_system_prompt(env.config),
            "",
        ),
        &language,
    );
    // the whole glossary with a picture; the OCR text, once there is one, says which entries are needed
    let system_for = |source_text: Option<&str>, chapter: Option<&RequestChapter>| {
        let request = GlossaryRequest { book_id: env.book_id, source_text, chapter, ..Default::default() };
        crate::tsettings::system_with_glossary(env.config, env.glossary, &main_prompt, &request).0
    };
    if s.vision_mode {
        // OCR-first: read the image (or take its text from the OCR cache), then translate the text
        let Some(ocr) = ocr_image_bytes(env, s, bytes, tag, cache).await? else {
            return Ok(None);
        };
        let long_text = ocr.long_text;
        if s.skip_translation {
            return Ok(Some(ImageText { text: ocr.text, long_text }));
        }
        let context = if ocr.chunks > 1 {
            fill(
                &s.combined_context_prompt,
                &[
                    ("chunk_count", ocr.chunks.to_string()),
                    ("ocr_overlap_instruction", DEFAULT_VISION_OCR_OVERLAP_INSTRUCTION.to_string()),
                ],
            )
        } else {
            String::new()
        };
        // with the OCR source prepass, the text of the whole chapter
        let folder = env.glossary.glossary_path(env.book_id).and_then(|p| p.parent().map(Path::to_path_buf));
        let chapter_text = cache.zip(folder.as_deref()).and_then(|(id, dir)| {
            crate::vision_prepass::read_ocr_chapter(env.config, dir, id.chapter_num as i64 - 1)
                .map(|html| glossarion_core::glossary::strip_html_to_text(&html))
        });
        let system = system_for(Some(chapter_text.as_deref().unwrap_or(&ocr.text)), env.chapter);
        let user = fill(&s.translation_user_prompt, &[("context", context), ("ocr_text", ocr.text)]);
        let text = call_saved(env, s, reuse, &format!("{tag}#translate"), &system, &user, Vec::new(), max_tokens).await?;
        return Ok(if text.is_empty() { None } else { Some(ImageText { text, long_text }) });
    }

    let system = system_for(None, None);
    let original_format = glossarion_core::image_codec::sniff_format(bytes);
    let img = prepare_image(Some(env), s, bytes, tag)?;
    let (w, h) = (img.width(), img.height());
    let long_text = is_long_text(w, h, s.webnovel_min_height);
    let ranges = if s.chunk_height == 0 || h <= s.chunk_height {
        vec![(0, h)]
    } else {
        image_prep::plan_chunks(Some(&img), h, s.chunk_height, s.overlap_percent, s.min_overlap_px, s.smart_chunking)
    };
    let total = ranges.len();
    let crop = |y0: u32, y1: u32| img.crop_imm(0, y0, w, y1 - y0);
    let wrap = |text: String| Some(ImageText { text, long_text });

    if total > 1 && s.single_api_chunks {
        // every chunk in one request; the user message is the images only (Python's single API mode)
        let original = original_format.filter(|_| s.compression.preserve_original_format);
        let prepared: Result<Vec<ImageAttachment>> = ranges
            .iter()
            .map(|(y0, y1)| {
                let chunk = crop(*y0, *y1);
                let (b, f) = if !s.compression.enabled && original == Some("gif") {
                    (glossarion_core::image_codec::encode_gif(&chunk)?, "gif".to_string())
                } else {
                    image_prep::chunk_bytes(&chunk, &s.compression, original)?
                };
                Ok(to_attachment(b, &f))
            })
            .collect();
        match prepared {
            Ok(atts) => {
                if env.cancel.is_cancelled() {
                    return Err(anyhow!("stopped"));
                }
                let text = call_saved(env, s, reuse, &format!("{tag}#all"), &system, "", atts, max_tokens).await?;
                return Ok(if text.is_empty() { None } else { wrap(text) });
            }
            Err(e) => {
                // Python falls back to one request per chunk when the chunks cannot be prepared
                env.bus.log_stage(
                    env.job_id,
                    env.book_id,
                    "translate",
                    "warn",
                    "image_prep",
                    format!("preparing the chunks of {tag} failed ({e}); sending them one by one"),
                    None,
                );
            }
        }
    }

    let mut pieces: Vec<String> = Vec::new();
    for (i, (y0, y1)) in ranges.iter().enumerate() {
        if env.cancel.is_cancelled() {
            return Err(anyhow!("stopped"));
        }
        let (b, f) = image_prep::chunk_bytes(&crop(*y0, *y1), &s.compression, None)?;
        let att = to_attachment(b, &f);
        let chunk_tag = format!("{tag}#{}", i + 1);
        let pairs = [
            ("chunk_idx", (i + 1).to_string()),
            ("total_chunks", total.to_string()),
            ("context", String::new()),
        ];
        let user = fill(&s.chunk_prompt, &pairs);
        let text = call_saved(env, s, reuse, &chunk_tag, &system, &user, vec![att], max_tokens).await?;
        if !text.is_empty() {
            pieces.push(text);
        }
    }
    if pieces.is_empty() {
        return Ok(None);
    }
    Ok(wrap(pieces.join("\n\n")))
}

/// Entry path inside the EPUB for an `<img src>` of the chapter at `chapter_href`
/// (`../Images/a.png` from `Text/ch1.xhtml` is `Images/a.png`). `None` for data and web URLs.
pub fn resolve_epub_ref(chapter_href: &str, src: &str) -> Option<String> {
    let src = src.split(['#', '?']).next().unwrap_or("").trim();
    if src.is_empty() || src.starts_with("data:") || src.contains("://") {
        return None;
    }
    let src = src.replace("%20", " ");
    let base = chapter_href.split('#').next().unwrap_or("");
    let mut parts: Vec<&str> = if src.starts_with('/') {
        Vec::new()
    } else {
        let mut v: Vec<&str> = base.split('/').collect();
        v.pop();
        v
    };
    for seg in src.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

/// The `src` of every `<img>` of a chapter the image translation reads, with its place in the
/// chapter (from 1): all of them, or the first `max_images` when that is not negative.
pub fn chapter_image_sources(html: &str, max_images: i64) -> Vec<(usize, String)> {
    static IMG: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static SRC: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let img_re = IMG.get_or_init(|| Regex::new(r#"(?is)<img\b[^>]*>"#).unwrap());
    let src_re = SRC.get_or_init(|| Regex::new(r#"(?is)\bsrc\s*=\s*["']([^"']+)["']"#).unwrap());
    let mut out = Vec::new();
    for (i, m) in img_re.find_iter(html).enumerate() {
        if max_images >= 0 && (i + 1) as i64 > max_images {
            break;
        }
        if let Some(src) = src_re.captures(m.as_str()).and_then(|c| c.get(1)) {
            out.push((i + 1, src.as_str().to_string()));
        }
    }
    out
}

/// The OCR cache entry of the `index`-th image (`src`) of chapter `chapter_num`.
pub fn ocr_cache_id(chapter_num: usize, index: usize, src: &str) -> OcrCacheId {
    let clean = src.split(['#', '?']).next().unwrap_or(src);
    OcrCacheId {
        chapter_num,
        image_idx: index,
        basename: clean.rsplit(['/', '\\']).next().unwrap_or(clean).to_string(),
    }
}

/// Translate every `<img>` of a chapter. `read_image` turns the `src` into the image's bytes.
/// `chapter_num` (from 1) names the chapter's images in the Vision OCR cache.
/// Returns the new HTML and how many images got a translation.
pub async fn translate_chapter_images<F>(
    env: &PageEnv<'_>,
    s: &ImageSettings,
    html: &str,
    chapter: &str,
    chapter_num: Option<usize>,
    read_image: F,
) -> Result<(String, usize)>
where
    F: Fn(&str) -> Option<Vec<u8>>,
{
    let img_re = Regex::new(r#"(?is)<img\b[^>]*>"#).map_err(|e| anyhow!("{e}"))?;
    let src_re = Regex::new(r#"(?is)\bsrc\s*=\s*["']([^"']+)["']"#).map_err(|e| anyhow!("{e}"))?;
    // A page with prose of its own is mostly retranslated for the prose: its finished image translations
    // are used again. A page that is only images is translated anew.
    let reuse = non_header_text_length(html) >= 20;
    // Vision OCR pages follow Keep Images; the image translator follows Hide Image Translation Label.
    // Emergency Image Restoration promises that the pictures of a translated page are there.
    let restored = reuse && env.config.get_bool_any(&["emergency_image_restore"], false);
    let (keep_image, hide_label) = if s.vision_mode {
        (restored || env.config.get_bool_any(&["vision_ocr_keep_images"], false), false)
    } else {
        (restored || !s.hide_label, !restored && s.hide_label)
    };
    // a picture that was asked for is shown right above its text, not folded away
    let fold_long = !s.vision_mode && !restored;
    let mut out = String::with_capacity(html.len());
    let mut last = 0usize;
    let mut done = 0usize;
    let mut seen = 0usize;
    for m in img_re.find_iter(html) {
        out.push_str(&html[last..m.start()]);
        last = m.end();
        let tag = m.as_str();
        seen += 1;
        if s.max_images >= 0 && seen as i64 > s.max_images {
            out.push_str(tag);
            continue;
        }
        let Some(src) = src_re.captures(tag).and_then(|c| c.get(1)).map(|g| g.as_str().to_string()) else {
            out.push_str(tag);
            continue;
        };
        let Some(bytes) = read_image(&src) else {
            env.bus.log_stage(
                env.job_id,
                env.book_id,
                "translate",
                "warn",
                "image_missing",
                format!("image {src} of {chapter} could not be read"),
                None,
            );
            out.push_str(tag);
            continue;
        };
        let cache_id = chapter_num.map(|n| ocr_cache_id(n, seen, &src));
        match translate_image_bytes_cached(env, s, &bytes, &format!("{chapter}:{src}"), cache_id.as_ref(), reuse).await {
            Ok(Some(res)) => {
                out.push_str(&image_output_html(tag, &res.text, keep_image, hide_label, fold_long && res.long_text));
                done += 1;
            }
            Ok(None) => out.push_str(tag),
            Err(e) => {
                if env.cancel.is_cancelled() {
                    return Err(e);
                }
                env.bus.log_stage(
                    env.job_id,
                    env.book_id,
                    "translate",
                    "error",
                    "image_error",
                    format!("image {src} of {chapter} failed: {e}"),
                    None,
                );
                out.push_str(tag);
            }
        }
    }
    out.push_str(&html[last..]);
    Ok((out, done))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> ImageSettings {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        ImageSettings::load(&ConfigStore::new(db))
    }

    #[test]
    fn defaults_come_from_python() {
        let s = settings();
        assert!(!s.enabled);
        assert!(s.chunk_prompt.starts_with("This is part {chunk_idx} of {total_chunks}"));
        assert!(s.ocr_prompt.starts_with("Extract all readable text"));
        assert!(s.translation_user_prompt.contains("<OCR_TEXT>"));
        // run_env always exports the GUI's image_chunk_height (1500 on a fresh install)
        assert_eq!(s.chunk_height, 1500);
        assert_eq!(s.max_images, -1);
    }

    #[test]
    fn short_images_are_one_chunk_and_tall_ones_overlap() {
        let s = settings();
        assert_eq!(chunk_ranges(1500, &s), vec![(0, 1500)]);
        let r = chunk_ranges(6000, &s);
        assert!(r.len() >= 3);
        assert_eq!(r.last().map(|x| x.1), Some(6000));
        assert!(r[1].0 < r[0].1);
    }

    #[test]
    fn finished_image_translations_are_kept_per_request() {
        let tmp = tempfile::tempdir().unwrap();
        let path = |user: &str| saved_translation_path(tmp.path(), "m", "sys", user, &[]);
        assert_eq!(load_saved_translation(&path("a")), None);
        store_saved_translation(&path("a"), "Hello");
        store_saved_translation(&path("b"), "  ");
        assert_eq!(load_saved_translation(&path("a")).as_deref(), Some("Hello"));
        assert_eq!(load_saved_translation(&path("b")), None);
        assert_ne!(path("a"), saved_translation_path(tmp.path(), "m", "sys2", "a", &[]));
        assert_ne!(path("a"), saved_translation_path(tmp.path(), "m2", "sys", "a", &[]));
    }

    #[test]
    fn only_pages_with_prose_reuse_image_translations() {
        assert!(non_header_text_length("<body><h1>T</h1><p>A paragraph with enough story text.</p><img src='a'/></body>") >= 20);
        assert_eq!(non_header_text_length("<html><head><title>A long enough title here</title></head><body><h2>A long enough heading too</h2><img src='a'/></body></html>"), 0);
    }

    #[test]
    fn ocr_no_means_skip() {
        assert!(is_ocr_no("No"));
        assert!(is_ocr_no(" no. "));
        assert!(is_ocr_no(""));
        assert!(!is_ocr_no("Chapter 1"));
    }

    #[test]
    fn builds_the_translation_block() {
        let h = translation_html("<img src=\"a.png\"/>", "Hi <b>\n\nBye", true);
        assert!(h.starts_with("<div class=\"image-with-translation\"><img src=\"a.png\"/>"));
        assert!(h.contains("<p>Hi &lt;b&gt;</p>"));
        assert!(h.contains("<p>Bye</p>"));
        let only = translation_html("<img/>", "x", false);
        assert!(only.starts_with("<div class=\"translated-text-only\">"));
        assert!(!only.contains("<img"));
    }

    #[test]
    fn resolves_image_paths_inside_the_epub() {
        assert_eq!(resolve_epub_ref("OEBPS/Text/ch1.xhtml", "../Images/a.png").as_deref(), Some("OEBPS/Images/a.png"));
        assert_eq!(resolve_epub_ref("ch1.xhtml", "img/a%20b.png?x=1").as_deref(), Some("img/a b.png"));
        assert_eq!(resolve_epub_ref("a/ch1.xhtml", "/img/a.png").as_deref(), Some("img/a.png"));
        assert_eq!(resolve_epub_ref("ch1.xhtml", "data:image/png;base64,AAAA"), None);
        assert_eq!(resolve_epub_ref("ch1.xhtml", "https://x.test/a.png"), None);
    }

    fn put(c: &ConfigStore, key: &str, v: serde_json::Value) {
        let mut m = serde_json::Map::new();
        m.insert(key.to_string(), v);
        c.patch(&m).unwrap();
    }

    fn store() -> (tempfile::TempDir, ConfigStore) {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        (tmp, ConfigStore::new(db))
    }

    #[test]
    fn image_settings_defaults_match_pyside6() {
        let s = settings();
        assert!(s.hide_label);
        assert_eq!(s.webnovel_min_height, 1000);
        assert!(s.smart_chunking);
        assert!(!s.single_api_chunks);
        assert!(!s.fuzzy_chunk_dedupe);
        assert!(s.watermark.enabled);
        assert!(!s.compression.enabled);
    }

    #[test]
    fn vision_ocr_batch_size_follows_python() {
        let (_t, c) = store();
        // default: Batch Translation on, 5 chapter workers sharing 5 slots
        assert_eq!(vision_ocr_parallel(&c), 1);
        put(&c, "vision_ocr_batch_size", serde_json::json!(20));
        assert_eq!(vision_ocr_parallel(&c), 4);
        put(&c, "batch_translation", serde_json::json!(false));
        assert_eq!(vision_ocr_parallel(&c), 20);
        put(&c, "vision_ocr_batch_translation", serde_json::json!(false));
        assert_eq!(vision_ocr_parallel(&c), 1);
    }

    #[test]
    fn hidden_label_drops_the_image_and_links() {
        let h = image_output_html("<img src=\"a.png\"/>", "See https://x.test/a now", false, true, false);
        assert!(h.starts_with("<div class=\"translated-text-only\">"));
        assert!(!h.contains("<img") && !h.contains("https://"));
        assert!(h.contains("See now"));
        assert_eq!(hidden_label_text(" https://x.test/a "), "[Image contains only URL]");
    }

    #[test]
    fn long_text_images_are_folded() {
        assert!(is_long_text(400, 3000, 1000));
        assert!(!is_long_text(800, 1200, 1000));
        assert!(!is_long_text(400, 900, 1000));
        let h = image_output_html("<img src=\"a.png\"/>", "Text", true, false, true);
        assert!(h.starts_with("<div class=\"image-with-translation webnovel-image\"><details>"));
        assert!(h.contains("View Original Image"));
        assert!(h.contains("<div class=\"image-translation\"><p>Text</p></div>"));
        let plain = image_output_html("<img src=\"a.png\"/>", "Text", true, false, false);
        assert!(plain.starts_with("<div class=\"image-with-translation\"><img"));
    }

    #[test]
    fn prepare_image_compresses_and_cleans() {
        let (t, c) = store();
        put(&c, "enable_image_compression", serde_json::json!(true));
        put(&c, "max_image_dimension", serde_json::json!(50));
        put(&c, "save_cleaned_images", serde_json::json!(true));
        let mut s = ImageSettings::load(&c);
        s.output_dir = Some(t.path().to_path_buf());
        let src = image::RgbImage::from_fn(200, 100, |x, y| image::Rgb([(x % 256) as u8, (y * 2) as u8, 90]));
        let png = glossarion_core::image_codec::encode_png(&DynamicImage::ImageRgb8(src), 6).unwrap();
        let img = prepare_image(None, &s, &png, "ch1:Images/p.png").unwrap();
        assert_eq!((img.width(), img.height()), (50, 25));
        assert!(t.path().join("OCR").join("cleaned").join("p_compressed_cleaned.jpeg").is_file());
    }

    #[test]
    fn fills_placeholders() {
        assert_eq!(fill("a {x} b {y}", &[("x", "1".into()), ("y", "2".into())]), "a 1 b 2");
    }

    #[test]
    fn the_ocr_cache_names_images_and_empties_on_new_settings() {
        assert_eq!(safe_ocr_stem("../Images/p:1?.png"), "p_1");
        assert_eq!(safe_ocr_stem(".png"), "png");
        assert_eq!(safe_ocr_stem("???"), "image");
        let id = ocr_cache_id(3, 2, "images/page_3.png?x=1");
        assert_eq!(id.stem(), "ch003_img02_page_3");
        let tmp = tempfile::tempdir().unwrap();
        let mut s = settings();
        ensure_ocr_cache(tmp.path(), &s);
        assert!(load_cached_ocr(tmp.path(), &id).is_none());
        save_cached_ocr(tmp.path(), &id, true, "text of the page");
        assert_eq!(load_cached_ocr(tmp.path(), &id), Some(("text of the page".to_string(), true)));
        // same settings: kept; another chunk height: emptied
        ensure_ocr_cache(tmp.path(), &s);
        assert!(load_cached_ocr(tmp.path(), &id).is_some());
        s.chunk_height += 100;
        ensure_ocr_cache(tmp.path(), &s);
        assert!(load_cached_ocr(tmp.path(), &id).is_none());
    }

    #[test]
    fn chapter_images_are_counted_like_the_translation() {
        let html = r#"<img src="a.png"/><p>x</p><img alt="no source"/><img src='b.jpg'>"#;
        assert_eq!(chapter_image_sources(html, -1), vec![(1, "a.png".to_string()), (3, "b.jpg".to_string())]);
        assert_eq!(chapter_image_sources(html, 1), vec![(1, "a.png".to_string())]);
    }
}
