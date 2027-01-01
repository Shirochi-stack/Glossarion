//! The manga page pipeline, following `src/manga_translator.py`:
//! detect speech bubbles (RT-DETR) -> read the text (MangaOCR, or a vision LLM) -> translate through the
//! shared dispatcher (every provider, key pool, retry and fallback) -> clean the original text
//! (LaMa) -> typeset the translation back onto the page.

use crate::dispatch::{dispatch_completion, ContextRotators, DispatchContext};
use crate::events::EventBus;
use crate::manga::{MangaBubble, MangaPageTranslation};
use crate::manga_render as render;
use crate::manga_settings::{MangaSettings, OCR_UNAVAILABLE_MARKER};
use crate::manga_ocr_local::{HayaiOcr, LineOcr, RapidOcr};
use crate::manga_vision::{Detection, Detector, Inpainter, MangaModels, MangaOcr};
use anyhow::{anyhow, Result};
use base64::Engine as _;
use futures::StreamExt;
use glossarion_core::config::ConfigStore;
use glossarion_core::glossary::GlossaryStore;
use glossarion_core::glossary_request::GlossaryRequest;
use glossarion_providers::{ChatMessage, CompletionRequest, ImageAttachment, ProviderRegistry};
use image::{GrayImage, ImageEncoder, Luma, Rgb, RgbImage};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

/// Everything a page needs from the running job. All references, so it is `Copy`.
#[derive(Clone, Copy)]
pub struct PageEnv<'a> {
    pub config: &'a ConfigStore,
    pub providers: &'a Arc<Mutex<ProviderRegistry>>,
    pub rotators: &'a ContextRotators,
    pub bus: &'a EventBus,
    pub cancel: &'a CancellationToken,
    pub glossary: &'a GlossaryStore,
    pub job_id: &'a str,
    pub book_id: &'a str,
    pub model_spec: &'a str,
    pub data_dir: &'a Path,
    pub models: &'a MangaModels,
    pub settings: &'a MangaSettings,
    /// Advanced > RAM cap: the gate before reading, mask creation and inpainting.
    pub ram_gate: Option<&'a crate::manga_ram::RamGate>,
    /// The book chapter the page belongs to.
    pub chapter: Option<&'a glossarion_core::relations_view::RequestChapter>,
}

impl PageEnv<'_> {
    /// A page log line, filtered like `MangaTranslator._log` (Concise pipeline logs).
    fn log(&self, level: &str, category: &str, text: String) {
        if !log_passes(self.settings.concise_logs, level, &text) {
            return;
        }
        self.bus
            .log_stage(self.job_id, self.book_id, "translate", level, category, text, None);
    }

    /// Wait at the RAM gate (Advanced > RAM cap) before `stage`.
    async fn ram_gate(&self, stage: &str) {
        if let Some(gate) = self.ram_gate {
            gate.block_if_over_cap(stage, || self.cancel.is_cancelled(), |level, text| self.log(level, "manga_ram", text))
                .await;
        }
    }

    /// The extra detail PySide6 logs only with Manga Settings > Advanced > Debug mode.
    fn debug(&self, category: &str, text: String) {
        if self.settings.debug_mode {
            self.log("debug", category, text);
        }
    }

    fn temperature(&self) -> Option<f32> {
        Some(self.config.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32)
    }

    /// One request through the shared dispatcher.
    pub(crate) async fn call(
        &self,
        stage: &str,
        tag: &str,
        system: &str,
        user: &str,
        images: Vec<ImageAttachment>,
        max_tokens: Option<u32>,
    ) -> Result<String> {
        Ok(self.call_response(stage, tag, system, user, images, max_tokens).await?.text)
    }

    /// [`Self::call`] with the whole response, for a caller that needs to know how it ended.
    pub(crate) async fn call_response(
        &self,
        stage: &str,
        tag: &str,
        system: &str,
        user: &str,
        images: Vec<ImageAttachment>,
        max_tokens: Option<u32>,
    ) -> Result<glossarion_providers::CompletionResponse> {
        let req = CompletionRequest {
            model: self.model_spec.to_string(),
            system_prompt: system.to_string(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: user.to_string(),
            }],
            temperature: self.temperature(),
            max_tokens,
            images,
            ..Default::default()
        };
        let res = dispatch_completion(DispatchContext {
            config: self.config,
            providers: self.providers,
            rotators: self.rotators,
            default_model_spec: self.model_spec,
            base_req: &req,
            max_retries: self.settings.ocr_max_retries.max(1),
            cancel: self.cancel,
            soft_stop: None,
            bus: Some(self.bus),
            job_id: self.job_id,
            book_id: self.book_id,
            stage,
            tag,
            chapter_key: tag,
            allow_streaming: false,
            check_refusals: false,
            retry_truncated: false,
        })
        .await?;
        Ok(res.response)
    }
}

/// `MangaTranslator._log` with Concise pipeline logs on: debug lines are dropped, warnings and errors
/// kept, and other lines only when they start with an emoji or name an API step.
pub fn log_passes(concise: bool, level: &str, text: &str) -> bool {
    if !concise {
        return true;
    }
    match level {
        "debug" => return false,
        "warn" | "warning" | "error" => return true,
        _ => {}
    }
    const API: &[&str] = &[
        "[Thread-", "Thread-Thread", "🔑", "HTTP Request:", "Sending request", "API call", "Using Key#", "Temperature:",
        "Max tokens:", "Waiting", "waiting", "before next API", "staggered", "staggering", "queuing", "marked",
        "rotation", "error", "thinking", "Thinking", "fallback", "Fallback", "main", "refusal", "Refusal",
        "Extracting text", "Got text from", "openai client", "Gemini", "gemini", "Safety",
    ];
    let msg = text.trim_start();
    if API.iter().any(|a| msg.contains(a)) {
        return true;
    }
    let Some(c) = msg.chars().next() else { return true };
    ('\u{1F300}'..='\u{1F9FF}').contains(&c)
        || ('\u{2600}'..='\u{26FF}').contains(&c)
        || ('\u{2700}'..='\u{27BF}').contains(&c)
        || "✅❌⚠ℹ✍❤⭐⭕⬇⬆".contains(c)
}

/// `{language}` / `{target_lang}` in a prompt template become the output language.
pub fn apply_language(prompt: &str, language: &str) -> String {
    prompt.replace("{language}", language).replace("{target_lang}", language)
}

// ---------------------------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------------------------

/// Load the downloaded local models the settings ask for (`manga_options::required_models`). Missing
/// models are not an error: the pipeline falls back to the vision LLM (OCR) or the surrounding colour
/// (cleaning), and `notes` tells the job log why.
pub fn load_models(data_dir: &Path, s: &MangaSettings) -> MangaModels {
    let mut models = MangaModels::default();
    if data_dir.as_os_str().is_empty() {
        models.notes.push("no data folder, local manga models are unavailable".into());
        return models;
    }
    let path = |id: &str, i: usize| crate::manga::model_file_path(data_dir, id, i).unwrap_or_default();
    let installed = |id: &str| crate::manga::model_installed(data_dir, id);

    // YOLOv8 (PySide6's `yolo` detector type): its TorchScript export on the TorchScript runner
    if crate::manga_options::uses_yolo(s) {
        let id = crate::manga_options::yolo_model_for_path(&s.bubble_model_path);
        if !crate::torch_runner::runner_installed(data_dir) {
            models
                .notes
                .push("YOLOv8 needs the PyTorch download and its TorchScript runner (Manga > Download dependencies); using the whole page".into());
        } else if !installed(id) {
            models.notes.push(format!(
                "bubble detector {} is not installed (Manga > Download dependencies); using the whole page",
                crate::manga::model_spec(id).map(|m| m.files[0].filename).unwrap_or(id)
            ));
        } else {
            let max_det = crate::yolo::max_detections(s.bubble_max_detections, s.bubble_max_detections_yolo);
            match crate::yolo::YoloDetector::load(data_dir, &path(id, 0), s.quantize_models, max_det) {
                Ok(d) => models.detector = Some(Arc::new(Detector::from_yolo(d))),
                Err(e) => models.notes.push(format!("bubble detector not loaded: {e}")),
            }
        }
    }
    // PaddleOCR-VL: GGUF files on the downloaded llama.cpp server (started on the first read)
    if crate::manga_options::uses_paddleocr_vl(s) {
        if let Some(reason) = crate::manga_ocr_vl::unsupported_reason() {
            models.notes.push(format!("{reason} Reading text with the vision model instead"));
        } else {
            match crate::manga_ocr_vl::PaddleOcrVl::load(data_dir) {
                Ok(o) => models.paddle_vl = Some(Arc::new(o)),
                Err(err) => models.notes.push(format!("PaddleOCR-VL not loaded: {err}; reading text with the vision model instead")),
            }
        }
    }
    if !crate::manga_options::needs_runtime(s) {
        return models;
    }
    // ONNX Runtime is downloaded at runtime (Manga tab > Download dependencies), never bundled.
    if let Err(e) = crate::manga_deps::ensure_ort(data_dir) {
        models.notes.push(format!("local manga models are unavailable: {e}"));
        return models;
    }

    // detector: the chosen RT-DETR export, or the user's own file
    let detector_path = if crate::manga_options::custom_detector(s) {
        Some(PathBuf::from(s.custom_detector_path()))
    } else {
        crate::manga_options::detector_model(s).filter(|id| !crate::manga_options::is_torchscript_model(id)).map(|id| path(id, 0))
    };
    if let Some(p) = detector_path {
        if p.is_file() {
            match Detector::load(&p) {
                Ok(d) => models.detector = Some(Arc::new(d)),
                Err(e) => models.notes.push(format!("bubble detector not loaded: {e}")),
            }
        } else {
            models.notes.push(format!(
                "bubble detector {} is not installed (Manga Studio > On-Demand Models); using the whole page",
                p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            ));
        }
    }

    match s.ocr_provider.to_ascii_lowercase().as_str() {
        "manga-ocr" => {
            if installed("manga_ocr_onnx") {
                match MangaOcr::load(&path("manga_ocr_onnx", 0), &path("manga_ocr_onnx", 1), &path("manga_ocr_onnx", 2)) {
                    Ok(o) => models.ocr = Some(Arc::new(o)),
                    Err(err) => models.notes.push(format!("Manga OCR not loaded: {err}")),
                }
            } else {
                models.notes.push("Manga OCR is not installed; reading text with the vision model instead".into());
            }
        }
        "hayai-ocr" => {
            if installed("hayai_ocr") {
                match HayaiOcr::load(&path("hayai_ocr", 0), &path("hayai_ocr", 1), &path("hayai_ocr", 2)) {
                    Ok(o) => models.hayai = Some(Arc::new(o)),
                    Err(err) => models.notes.push(format!("Hayai OCR not loaded: {err}")),
                }
            } else {
                models.notes.push("Hayai OCR is not installed; reading text with the vision model instead".into());
            }
        }
        provider @ ("qota-ocr" | "ppocrv5-korean") => {
            let ids = crate::manga_options::ocr_models(s);
            let name = if provider == "qota-ocr" { "Qota-OCR" } else { "PP-OCRv5 Korean" };
            if ids.iter().all(|id| installed(*id)) {
                let loaded = if provider == "qota-ocr" {
                    LineOcr::load_qota(&path(ids[0], 0), &path(ids[1], 0), &path(ids[1], 1))
                } else {
                    LineOcr::load_ppocrv5_korean(&path(ids[0], 0), &path(ids[1], 0), &path(ids[1], 1))
                };
                match loaded {
                    Ok(o) => models.line_ocr = Some(Arc::new(o)),
                    Err(err) => models.notes.push(format!("{name} not loaded: {err}")),
                }
            } else {
                models.notes.push(format!("{name} is not installed; reading text with the vision model instead"));
            }
        }
        "rapidocr" => {
            let ids = crate::manga_options::rapidocr_models(s);
            if ids.iter().all(|id| installed(*id)) {
                let recognizers: Vec<(PathBuf, PathBuf)> =
                    ids.iter().skip(1).map(|id| (path(*id, 0), path(*id, 1))).collect();
                let loaded = if ids[..] == ["ppocr_builtin"] {
                    RapidOcr::load_builtin(&path(ids[0], 0), &path(ids[0], 1), &path(ids[0], 2))
                } else {
                    RapidOcr::load(&path(ids[0], 0), &recognizers)
                };
                match loaded {
                    Ok(o) => models.rapid = Some(Arc::new(o)),
                    Err(err) => models.notes.push(format!("RapidOCR not loaded: {err}")),
                }
            } else {
                models.notes.push("RapidOCR models are not installed; reading text with the vision model instead".into());
            }
        }
        "doctr" => {
            if installed("doctr_onnx") {
                match crate::manga_ocr_doctr::DocTr::load(&path("doctr_onnx", 0), &path("doctr_onnx", 1)) {
                    Ok(o) => models.doctr = Some(Arc::new(o)),
                    Err(err) => models.notes.push(format!("DocTR not loaded: {err}")),
                }
            } else {
                models.notes.push("DocTR is not installed; reading text with the vision model instead".into());
            }
        }
        _ => {}
    }

    if let Some(id) = crate::manga_options::inpaint_model(s) {
        if installed(id) {
            match Inpainter::load(&path(id, 0)) {
                Ok(i) => models.inpainter = Some(Arc::new(i)),
                Err(e) => models.notes.push(format!("inpainter {id} not loaded: {e}")),
            }
        } else {
            models
                .notes
                .push(format!("inpainter {id} is not installed; the text area is filled with the surrounding color"));
        }
    } else if let Some(file) = crate::manga_options::user_inpaint_model(s) {
        match Inpainter::load_user_model(Path::new(file)) {
            Ok(i) => models.inpainter = Some(Arc::new(i)),
            Err(e) => models.notes.push(format!(
                "inpainter '{}' not loaded: {e}; the text area is filled with the surrounding color",
                s.local_inpaint_method
            )),
        }
    } else if crate::manga_options::uses_local_inpainting(s) {
        models.notes.push(format!(
            "the local inpainting model '{}' has no model file here ({}); the text area is filled with the surrounding color",
            s.local_inpaint_method,
            crate::manga_options::local_inpaint_reason(&s.local_inpaint_method)
        ));
    }
    models
}

/// What decides which local models a job loads (and whether the cached ones still fit).
fn model_cache_key(data_dir: &Path, s: &MangaSettings) -> String {
    let installed: Vec<String> = crate::manga_options::required_models(s)
        .iter()
        .map(|id| format!("{id}={}", crate::manga::model_installed(data_dir, id)))
        .collect();
    format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}",
        data_dir.display(),
        crate::manga_options::custom_detector(s).then(|| s.custom_detector_path()).unwrap_or(""),
        s.detector_type,
        s.ocr_provider,
        s.local_inpaint_method,
        crate::manga_options::user_inpaint_model(s).unwrap_or(""),
        installed.join(","),
        // PaddleOCR-VL also needs its llama.cpp build
        if crate::manga_options::uses_paddleocr_vl(s) {
            format!("llama={}", crate::manga_ocr_vl::installed_server(data_dir).is_some())
        } else {
            String::new()
        },
        // YOLOv8: the runner, FP16 (quantize_models) and the detection cap are fixed at load
        if crate::manga_options::uses_yolo(s) {
            format!(
                "{}/{}/{}",
                crate::torch_runner::runner_installed(data_dir),
                s.quantize_models,
                crate::yolo::max_detections(s.bubble_max_detections, s.bubble_max_detections_yolo)
            )
        } else {
            String::new()
        }
    )
}

static MODEL_CACHE: Mutex<Option<(String, MangaModels)>> = Mutex::new(None);

/// [`load_models`], keeping the loaded models between jobs as PySide6 keeps its detector, OCR and
/// inpainter loaded (Advanced > Unload models after translation / Auto cleanup models free them, see
/// [`release_models`]). Returns the models and whether they were reused.
pub fn models_for_job(data_dir: &Path, s: &MangaSettings) -> (MangaModels, bool) {
    let key = model_cache_key(data_dir, s);
    if let Ok(cache) = MODEL_CACHE.lock() {
        if let Some((k, m)) = cache.as_ref() {
            if *k == key {
                return (m.clone(), true);
            }
        }
    }
    let models = load_models(data_dir, s);
    if let Ok(mut cache) = MODEL_CACHE.lock() {
        *cache = Some((key, models.clone()));
    }
    (models, false)
}

/// After a manga job: with Unload models after translation or Auto cleanup models on, drop the kept
/// models so their memory is freed once the job lets go of them. Returns true when it did.
pub fn release_models(s: &MangaSettings) -> bool {
    if !(s.unload_models_after_translation || s.auto_cleanup_models) {
        return false;
    }
    if let Ok(mut cache) = MODEL_CACHE.lock() {
        *cache = None;
    }
    true
}

/// One more instance of the local inpainter (panel workers each get their own, PySide6's
/// `preload_local_inpainters_concurrent`). `None` when the settings use none or it fails to load.
pub fn load_extra_inpainter(data_dir: &Path, s: &MangaSettings) -> Option<Arc<Inpainter>> {
    if let Some(file) = crate::manga_options::user_inpaint_model(s) {
        return Inpainter::load_user_model(Path::new(file)).ok().map(Arc::new);
    }
    let id = crate::manga_options::inpaint_model(s)?;
    if !crate::manga::model_installed(data_dir, id) {
        return None;
    }
    let path = crate::manga::model_file_path(data_dir, id, 0)?;
    Inpainter::load(&path).ok().map(Arc::new)
}

// ---------------------------------------------------------------------------------------------
// Image helpers
// ---------------------------------------------------------------------------------------------

/// Encode with one of png / jpeg / webp using the compression settings. Returns bytes and MIME type.
pub fn encode_image(img: &RgbImage, format: &str, s: &MangaSettings) -> Result<(Vec<u8>, &'static str)> {
    let (w, h) = img.dimensions();
    let mut buf = Vec::new();
    match format.to_ascii_lowercase().as_str() {
        "jpeg" | "jpg" => {
            let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, s.jpeg_quality.clamp(1, 100));
            enc.write_image(img.as_raw(), w, h, image::ExtendedColorType::Rgb8)?;
            Ok((buf, "image/jpeg"))
        }
        "webp" => {
            let enc = image::codecs::webp::WebPEncoder::new_lossless(&mut buf);
            enc.write_image(img.as_raw(), w, h, image::ExtendedColorType::Rgb8)?;
            Ok((buf, "image/webp"))
        }
        _ => {
            let level = match s.png_compress_level {
                0..=3 => image::codecs::png::CompressionType::Fast,
                4..=7 => image::codecs::png::CompressionType::Default,
                _ => image::codecs::png::CompressionType::Best,
            };
            let enc = image::codecs::png::PngEncoder::new_with_quality(
                &mut buf,
                level,
                image::codecs::png::FilterType::Adaptive,
            );
            enc.write_image(img.as_raw(), w, h, image::ExtendedColorType::Rgb8)?;
            Ok((buf, "image/png"))
        }
    }
}

/// An image sent to a model, encoded as PySide6 encodes its request images
/// (`_get_image_request_quality_config` and the OCR crop / page encoders): JPEG at quality 1-95,
/// optimized and progressive; lossy WEBP at `webp_quality`; PNG otherwise.
pub fn encode_request_image(img: &RgbImage, format: &str, s: &MangaSettings) -> Result<(Vec<u8>, &'static str)> {
    use glossarion_core::image_codec as codec;
    match format.to_ascii_lowercase().as_str() {
        "jpeg" | "jpg" => {
            let dynamic = image::DynamicImage::ImageRgb8(img.clone());
            Ok((codec::encode_jpeg(&dynamic, s.jpeg_quality.clamp(1, 95), true)?, "image/jpeg"))
        }
        "webp" => {
            let dynamic = image::DynamicImage::ImageRgb8(img.clone());
            Ok((codec::encode_webp(&dynamic, Some(s.webp_quality.clamp(1, 100) as f32), false)?, "image/webp"))
        }
        _ => encode_image(img, "png", s),
    }
}

pub fn attachment(img: &RgbImage, format: &str, s: &MangaSettings) -> Result<ImageAttachment> {
    let (bytes, mime) = encode_request_image(img, format, s)?;
    Ok(ImageAttachment {
        mime: mime.to_string(),
        data_b64: base64::engine::general_purpose::STANDARD.encode(bytes),
    })
}

/// Format of images sent to the model: the compression format when compression is on, else PNG.
fn request_format(s: &MangaSettings) -> &str {
    if s.compression_enabled {
        s.compression_format.as_str()
    } else {
        "png"
    }
}

/// Shrink so neither side is above `max_dim` (0 = keep).
pub fn limit_dimension(img: &RgbImage, max_dim: u32) -> RgbImage {
    let (w, h) = img.dimensions();
    let longest = w.max(h);
    if max_dim == 0 || longest <= max_dim {
        return img.clone();
    }
    let f = max_dim as f32 / longest as f32;
    image::imageops::resize(
        img,
        ((w as f32 * f) as u32).max(1),
        ((h as f32 * f) as u32).max(1),
        image::imageops::FilterType::Triangle,
    )
}

/// Separable max filter: grows white regions of `m` by `r` pixels.
pub fn dilate(m: &GrayImage, r: u32) -> GrayImage {
    if r == 0 {
        return m.clone();
    }
    let (w, h) = m.dimensions();
    let r = r as i32;
    let mut tmp = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w as i32 {
            let mut v = 0u8;
            for dx in -r..=r {
                let xx = x + dx;
                if xx >= 0 && xx < w as i32 && m.get_pixel(xx as u32, y)[0] > 127 {
                    v = 255;
                    break;
                }
            }
            tmp.put_pixel(x as u32, y, Luma([v]));
        }
    }
    let mut out = GrayImage::new(w, h);
    for x in 0..w {
        for y in 0..h as i32 {
            let mut v = 0u8;
            for dy in -r..=r {
                let yy = y + dy;
                if yy >= 0 && yy < h as i32 && tmp.get_pixel(x, yy as u32)[0] > 127 {
                    v = 255;
                    break;
                }
            }
            out.put_pixel(x, y as u32, Luma([v]));
        }
    }
    out
}

fn luma(p: &Rgb<u8>) -> f32 {
    0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
}

/// Box rectangle in whole pixels, clamped to the image: (x, y, w, h).
fn int_rect(d: &Detection, w: u32, h: u32, pad: i32) -> (u32, u32, u32, u32) {
    let x1 = (d.x1.floor() as i32 - pad).clamp(0, w as i32);
    let y1 = (d.y1.floor() as i32 - pad).clamp(0, h as i32);
    let x2 = (d.x2.ceil() as i32 + pad).clamp(0, w as i32);
    let y2 = (d.y2.ceil() as i32 + pad).clamp(0, h as i32);
    (x1 as u32, y1 as u32, (x2 - x1).max(0) as u32, (y2 - y1).max(0) as u32)
}

/// Mark the text pixels of one region: pixels that differ clearly from the region's median brightness
/// (dark text on a light bubble, light text on a dark one), grown by `grow` pixels.
pub fn text_pixels(img: &RgbImage, rect: (u32, u32, u32, u32), grow: u32, mask: &mut GrayImage) {
    let (x, y, w, h) = rect;
    if w == 0 || h == 0 {
        return;
    }
    let mut lumas: Vec<f32> = Vec::with_capacity((w * h) as usize);
    for py in y..y + h {
        for px in x..x + w {
            lumas.push(luma(img.get_pixel(px, py)));
        }
    }
    let mut sorted = lumas.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted[sorted.len() / 2];
    let mut local = GrayImage::new(w, h);
    for py in 0..h {
        for px in 0..w {
            if (lumas[(py * w + px) as usize] - median).abs() > 45.0 {
                local.put_pixel(px, py, Luma([255]));
            }
        }
    }
    let grown = dilate(&local, grow);
    for py in 0..h {
        for px in 0..w {
            if grown.get_pixel(px, py)[0] > 127 {
                mask.put_pixel(x + px, y + py, Luma([255]));
            }
        }
    }
}

/// Median color of the pixels of a rect.
fn median_color(img: &RgbImage, rect: (u32, u32, u32, u32)) -> Rgb<u8> {
    let (x, y, w, h) = rect;
    let mut c: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for py in y..y + h {
        for px in x..x + w {
            let p = img.get_pixel(px, py);
            for i in 0..3 {
                c[i].push(p[i]);
            }
        }
    }
    let mut out = [255u8; 3];
    for i in 0..3 {
        if !c[i].is_empty() {
            c[i].sort_unstable();
            out[i] = c[i][c[i].len() / 2];
        }
    }
    Rgb(out)
}

// ---------------------------------------------------------------------------------------------
// Reading, ordering, parsing
// ---------------------------------------------------------------------------------------------

/// Reading order: webtoons top to bottom, manga rows top to bottom with each row right to left.
pub fn sort_reading_order(dets: &mut [Detection], page_w: u32, page_h: u32, webtoon: bool) {
    let _ = page_w;
    dets.sort_by(|a, b| reading_cmp(a, b, page_h, webtoon));
}

/// The order of [`sort_reading_order`] for two detections.
fn reading_cmp(a: &Detection, b: &Detection, page_h: u32, webtoon: bool) -> std::cmp::Ordering {
    use std::cmp::Ordering::Equal;
    if webtoon {
        return (a.y1, a.x1).partial_cmp(&(b.y1, b.x1)).unwrap_or(Equal);
    }
    let band = (page_h as f32 * 0.12).max(1.0);
    let ra = (a.y1 / band).floor();
    let rb = (b.y1 / band).floor();
    ra.partial_cmp(&rb)
        .unwrap_or(Equal)
        .then(b.x2.partial_cmp(&a.x2).unwrap_or(Equal))
}

/// Translation map from the model's reply: `{"[0] source": "translation", ...}` or `[0] translation` lines.
pub fn parse_indexed(raw: &str, count: usize) -> Vec<Option<String>> {
    let mut out: Vec<Option<String>> = vec![None; count];
    let cleaned = glossarion_providers::adapter::strip_thinking_tags(raw);
    let take_index = |key: &str| -> Option<usize> {
        let t = key.trim_start();
        let rest = t.strip_prefix('[')?;
        let end = rest.find(']')?;
        rest[..end].trim().parse::<usize>().ok()
    };
    let start = cleaned.find('{');
    let end = cleaned.rfind('}');
    if let (Some(a), Some(b)) = (start, end) {
        if b > a {
            if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&cleaned[a..=b]) {
                for (k, v) in obj {
                    if let (Some(i), Some(s)) = (take_index(&k), v.as_str()) {
                        if i < count {
                            out[i] = Some(s.trim().to_string());
                        }
                    }
                }
                if out.iter().any(|o| o.is_some()) {
                    return out;
                }
            }
        }
    }
    for line in cleaned.lines() {
        if let Some(i) = take_index(line) {
            if i < count {
                let rest = line.trim_start();
                let after = rest.find(']').map(|p| &rest[p + 1..]).unwrap_or("");
                out[i] = Some(after.trim().trim_matches('"').to_string());
            }
        }
    }
    out
}

/// True when the text is mostly Latin letters (Python's "exclude English text" check).
pub fn mostly_english(text: &str, threshold: f32, min_chars: usize) -> bool {
    let chars: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    if chars.is_empty() || chars.len() < min_chars {
        return false;
    }
    let latin = chars.iter().filter(|c| c.is_ascii_alphabetic()).count();
    latin as f32 / chars.len() as f32 >= threshold
}

fn is_unavailable(text: &str) -> bool {
    text.trim().eq_ignore_ascii_case(OCR_UNAVAILABLE_MARKER) || text.contains(OCR_UNAVAILABLE_MARKER)
}

// ---------------------------------------------------------------------------------------------
// Steps
// ---------------------------------------------------------------------------------------------

struct Region {
    det: Detection,
    source: String,
    translation: String,
}

async fn detect(env: &PageEnv<'_>, img: &RgbImage) -> Result<Vec<Detection>> {
    let s = env.settings;
    let (w, h) = img.dimensions();
    let Some(detector) = env.models.detector.clone() else {
        return Ok(vec![Detection {
            class_id: 1,
            score: 1.0,
            x1: 0.0,
            y1: 0.0,
            x2: w as f32,
            y2: h as f32,
        }]);
    };
    // PySide6: YOLO runs at bubble_confidence (0 -> 0.3), RT-DETR at rtdetr_confidence
    let yolo = detector.is_yolo();
    let conf = if yolo {
        crate::yolo::confidence(s.bubble_confidence)
    } else if s.rtdetr_confidence > 0.0 {
        s.rtdetr_confidence
    } else {
        s.bubble_confidence
    };
    let (chunk, overlap) = (s.chunk_height, s.chunk_overlap);
    // Webtoon Mode / Format Detection: chunked detection only for pages they pick
    let chunked = s.chunk_page(w, h);
    if chunked {
        env.log("info", "manga_format", "🔄 Webtoon mode active - will process in chunks for better OCR".into());
    }
    let page = img.clone();
    let mut dets = tokio::task::spawn_blocking(move || {
        if chunked {
            detector.detect_slices(&page, conf, chunk, overlap)
        } else {
            detector.detect(&page, conf)
        }
    })
    .await
    .map_err(|e| anyhow!("detector task failed: {e}"))??;
    env.debug("manga_detect", format!("{} found {} regions (confidence {conf:.2})", if yolo { "YOLOv8" } else { "RT-DETR" }, dets.len()));
    // PySide6's YOLO path returns every box as a text bubble without the RT-DETR class switches
    if !yolo {
        dets.retain(|d| match d.class_id {
            0 => s.detect_empty_bubbles,
            1 => s.detect_text_bubbles,
            _ => s.detect_free_text,
        });
    }
    dets.retain(|d| d.width() >= s.min_region_size as f32 && d.height() >= s.min_region_size as f32);
    Ok(dets)
}

/// A loaded local OCR model.
#[derive(Clone)]
enum LocalReader {
    MangaOcr(Arc<MangaOcr>),
    Hayai(Arc<HayaiOcr>),
    Rapid(Arc<RapidOcr>),
    Line(Arc<LineOcr>),
    PaddleVl(Arc<crate::manga_ocr_vl::PaddleOcrVl>),
    DocTr(Arc<crate::manga_ocr_doctr::DocTr>),
}

impl LocalReader {
    fn recognize(&self, crop: &RgbImage) -> Result<String> {
        match self {
            Self::MangaOcr(o) => o.recognize(crop),
            Self::Hayai(o) => o.recognize(crop),
            Self::Rapid(o) => o.recognize(crop),
            Self::Line(o) => o.recognize(crop),
            Self::PaddleVl(o) => o.recognize(crop),
            Self::DocTr(o) => o.recognize(crop),
        }
    }
}

/// Read the text of every region: a local model (Manga OCR, Hayai OCR, Qota-OCR, PP-OCRv5 Korean,
/// PaddleOCR-VL, RapidOCR, DocTR), a cloud OCR
/// API (Google Cloud Vision, Azure) or the vision model.
async fn read_regions(env: &PageEnv<'_>, img: &RgbImage, dets: &[Detection], concurrency: Option<usize>, roi_enhance: bool) -> Vec<String> {
    let s = env.settings;
    let (w, h) = img.dimensions();
    let local: Option<LocalReader> = if let Some(o) = env.models.hayai.clone() {
        Some(LocalReader::Hayai(o))
    } else if let Some(o) = env.models.line_ocr.clone() {
        Some(LocalReader::Line(o))
    } else if let Some(o) = env.models.paddle_vl.clone() {
        Some(LocalReader::PaddleVl(o))
    } else if let Some(o) = env.models.rapid.clone() {
        Some(LocalReader::Rapid(o))
    } else if let Some(o) = env.models.doctr.clone() {
        Some(LocalReader::DocTr(o))
    } else {
        env.models.ocr.clone().map(LocalReader::MangaOcr)
    };
    let provider = s.ocr_provider.to_ascii_lowercase();
    let cloud = matches!(provider.as_str(), "google" | "azure" | "azure-document-intelligence").then_some(provider);
    let format = request_format(s).to_string();
    let ocr_prompt = apply_language(&s.ocr_prompt, &s.target_language);
    let max_tokens = Some(s.output_token_limit(env.config).unwrap_or(8192));
    let concurrency = concurrency.unwrap_or(if s.ocr_batch_enabled { s.ocr_max_concurrency.max(1) } else { 1 });
    let jobs: Vec<(usize, Detection)> = dets.iter().copied().enumerate().collect();
    let results: Vec<(usize, String)> = futures::stream::iter(jobs)
        .map(|(i, d)| {
            let local = local.clone();
            let cloud = cloud.clone();
            let format = format.clone();
            let ocr_prompt = ocr_prompt.clone();
            async move {
                if env.cancel.is_cancelled() {
                    return (i, String::new());
                }
                if d.class_id == 0 {
                    // empty bubble: no text to read
                    return (i, String::new());
                }
                let pad = ((d.width().max(d.height())) * s.roi_padding_ratio) as i32;
                let (x, y, cw, ch) = int_rect(&d, w, h, pad);
                if cw == 0 || ch == 0 || cw * ch < s.roi_min_area_px {
                    return (i, String::new());
                }
                let crop = image::imageops::crop_imm(img, x, y, cw, ch).to_image();
                let crop = if roi_enhance { crate::manga_imgproc::enhance_roi(&crop, s) } else { crop };
                let text = if let Some(reader) = local {
                    let c = crop.clone();
                    tokio::task::spawn_blocking(move || reader.recognize(&c))
                        .await
                        .map_err(|e| anyhow!("OCR task failed: {e}"))
                        .and_then(|r| r)
                } else if let Some(provider) = cloud {
                    if s.ocr_request_delay_ms > 0 {
                        tokio::time::sleep(std::time::Duration::from_millis(s.ocr_request_delay_ms)).await;
                    }
                    crate::manga_cloud::cloud_ocr(env.config, &provider, &crop, &s.language_hints).await
                } else {
                    let mut crop = crop;
                    let (cw, ch) = crop.dimensions();
                    let shortest = cw.min(ch);
                    if shortest < s.roi_min_side_px && shortest > 0 {
                        let f = s.roi_min_side_px as f32 / shortest as f32;
                        crop = image::imageops::resize(
                            &crop,
                            (cw as f32 * f) as u32,
                            (ch as f32 * f) as u32,
                            image::imageops::FilterType::CatmullRom,
                        );
                    }
                    let crop = limit_dimension(&crop, s.roi_max_side);
                    match attachment(&crop, &format, s) {
                        Ok(att) => {
                            if s.ocr_request_delay_ms > 0 {
                                tokio::time::sleep(std::time::Duration::from_millis(s.ocr_request_delay_ms)).await;
                            }
                            env.call("manga_ocr", &format!("ocr-{i}"), &ocr_prompt, "Image:", vec![att], max_tokens)
                                .await
                        }
                        Err(e) => Err(e),
                    }
                };
                match text {
                    Ok(t) => (i, t.trim().to_string()),
                    Err(e) => {
                        env.log("warn", "manga_ocr", format!("OCR of region {i} failed: {e}"));
                        (i, String::new())
                    }
                }
            }
        })
        .buffer_unordered(concurrency)
        .collect()
        .await;
    let mut out = vec![String::new(); dets.len()];
    for (i, t) in results {
        out[i] = if is_unavailable(&t) { String::new() } else { t };
    }
    out
}

/// The whole page through the cloud OCR provider (preprocessed first when Preprocessing is on), as
/// lines in page pixels, without those under `ocr.cloud_ocr_confidence`.
async fn cloud_page_lines(env: &PageEnv<'_>, img: &RgbImage, provider: &str) -> Result<Vec<crate::manga_cloud::OcrLine>> {
    let s = env.settings;
    let pre = crate::manga_imgproc::preprocess_page(img, s);
    if s.preprocessing_enabled {
        env.log("info", "manga_ocr", "📐 Preprocessing enabled - enhancing image quality".into());
        if let Some(issue) = pre.issue {
            env.debug("manga_ocr", format!("quality check: {issue:?}, enhancing the page"));
        }
    }
    if s.ocr_request_delay_ms > 0 {
        tokio::time::sleep(std::time::Duration::from_millis(s.ocr_request_delay_ms)).await;
    }
    let mut lines =
        crate::manga_cloud::cloud_ocr_lines(env.config, provider, &pre.image, &s.language_hints, s.cloud_ocr_confidence).await?;
    crate::manga_cloud_flow::scale_lines(&mut lines, pre.scale);
    Ok(lines)
}

/// The regions and texts of a page read by a cloud OCR provider, along the path PySide6 takes
/// (`manga_cloud_flow`), in reading order.
async fn cloud_read(env: &PageEnv<'_>, img: &RgbImage, dets: &[Detection]) -> Vec<(Detection, String)> {
    use crate::manga_cloud_flow as flow;
    let s = env.settings;
    let provider = s.ocr_provider.to_ascii_lowercase();
    let (w, h) = img.dimensions();
    let has_detector = env.models.detector.is_some() && s.bubble_detection_enabled;
    let lang = flow::source_lang(s);
    let mut out: Vec<(Detection, String)> = Vec::new();
    let mut full_page = false;
    match flow::cloud_ocr_plan(s, &provider, has_detector.then_some(dets.len())) {
        flow::CloudOcrPlan::GuidedRegions { concurrency } => {
            env.log("info", "manga_ocr", format!("🎯 Using RT-DETR to guide Google Cloud Vision OCR ({} regions, {concurrency} at a time)", dets.len()));
            let texts = read_regions(env, img, dets, Some(concurrency), false).await;
            out = dets.iter().copied().zip(texts).filter(|(_, t)| !t.trim().is_empty()).collect();
            if out.is_empty() {
                env.log("warn", "manga_ocr", "⚠️ No text found in RT-DETR regions, falling back to full-page OCR".into());
                full_page = true;
            }
        }
        flow::CloudOcrPlan::GuidedFullPage => {
            env.log("info", "manga_ocr", "🎯 Azure full image → match to RT-DETR blocks".into());
            let lines = match cloud_page_lines(env, img, &provider).await {
                Ok(l) => l,
                Err(e) => {
                    env.log("warn", "manga_ocr", format!("cloud OCR failed: {e}"));
                    return Vec::new();
                }
            };
            // text bubbles and free text (empty bubbles are not OCR blocks)
            let blocks: Vec<Detection> = dets.iter().filter(|d| d.class_id != 0).copied().collect();
            let texts = flow::match_lines_to_blocks(&lines, &blocks, &lang);
            let empty = texts.iter().filter(|t| t.trim().is_empty()).count();
            if empty > 0 {
                env.log("info", "manga_ocr", format!("⚠️ {empty} blocks have NO matched OCR text"));
            }
            for (d, t) in blocks.iter().zip(texts) {
                if !t.trim().is_empty() {
                    out.push((*d, t));
                    continue;
                }
                if !s.enable_fallback_ocr {
                    // dropped (an empty block kept by Preserve empty blocks has no text to translate)
                    continue;
                }
                let (x, y, cw, ch) = flow::fallback_crop(d, w, h);
                if cw == 0 || ch == 0 {
                    continue;
                }
                let mut crop = image::imageops::crop_imm(img, x, y, cw, ch).to_image();
                let short = cw.min(ch);
                if short < 100 {
                    let f = 100.0 / short as f32;
                    crop = image::imageops::resize(&crop, (cw as f32 * f) as u32, (ch as f32 * f) as u32, image::imageops::FilterType::CatmullRom);
                }
                match crate::manga_cloud::cloud_ocr(env.config, &provider, &crop, &s.language_hints).await {
                    Ok(t) if !t.trim().is_empty() => {
                        env.debug("manga_ocr", format!("fallback OCR read '{}'", t.chars().take(30).collect::<String>()));
                        out.push((*d, t.trim().to_string()));
                    }
                    Ok(_) => {}
                    Err(e) => env.log("warn", "manga_ocr", format!("fallback OCR failed: {e}")),
                }
            }
        }
        flow::CloudOcrPlan::RoiLocality { concurrency } => {
            let texts = read_regions(env, img, dets, Some(concurrency), true).await;
            out = dets.iter().copied().zip(texts).filter(|(_, t)| !t.trim().is_empty()).collect();
            env.log("info", "manga_ocr", format!("✅ Cloud OCR over {} ROIs → {} regions (cc={concurrency})", dets.len(), out.len()));
            full_page = out.is_empty();
        }
        flow::CloudOcrPlan::FullPage => full_page = true,
    }
    if full_page {
        let lines = match cloud_page_lines(env, img, &provider).await {
            Ok(l) => l,
            Err(e) => {
                env.log("warn", "manga_ocr", format!("cloud OCR failed: {e}"));
                return Vec::new();
            }
        };
        env.debug("manga_ocr", format!("cloud OCR returned {} lines", lines.len()));
        let threshold = s.merge_nearby_threshold as f32;
        out = if has_detector && !dets.is_empty() {
            env.log("info", "manga_ocr", "🤖 Using AI bubble detection for merging".into());
            flow::group_lines_into_blocks(&lines, dets, &lang, threshold, s)
        } else if provider == "azure" {
            let t = (threshold * s.azure_merge_multiplier).floor();
            env.log("info", "manga_ocr", format!("📋 Using Azure-adjusted merge threshold: {t}px"));
            let grouped = flow::pregroup_azure_lines(&lines);
            flow::merge_nearby(&grouped, t, true, s).into_iter().map(|l| (flow::line_detection(&l, 1), l.text)).collect()
        } else {
            flow::merge_nearby(&lines, threshold, false, s).into_iter().map(|l| (flow::line_detection(&l, 1), l.text)).collect()
        };
    }
    let webtoon = s.is_webtoon(w, h);
    out.sort_by(|a, b| reading_cmp(&a.0, &b.0, h, webtoon));
    out
}

/// The entries of the page's glossary (the book's own only) that `text`, read by OCR, needs. The page's
/// file name stands for the chapter, as in PySide6, so the known relations are in it.
fn page_glossary(glossary: &GlossaryStore, book_id: &str, page: &Path, text: &str) -> String {
    let file = page.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let chapter = glossarion_core::relations_view::RequestChapter { file, ..Default::default() };
    let request = GlossaryRequest {
        book_id,
        source_text: Some(text),
        chapter: Some(&chapter),
        ocr_source: true,
        book_only: true,
        ..Default::default()
    };
    glossary.request_block(&request).map(|g| g.prompt_block).unwrap_or_default()
}

/// Translate the read texts. With full page context all segments go in one request (optionally with the
/// page image); otherwise each segment is its own request.
async fn translate_texts(env: &PageEnv<'_>, page: &RgbImage, file: &Path, texts: &[String]) -> Result<Vec<String>> {
    let s = env.settings;
    let max_tokens = s.output_token_limit(env.config);
    let language = s.target_language.as_str();
    let joined: String = texts.join("\n");
    let glossary_block = if env.config.get_bool_any(&["manga_no_glossary", "no_glossary"], false) {
        String::new()
    } else {
        page_glossary(env.glossary, env.book_id, file, &joined)
    };
    let append_prompt = crate::tsettings::Settings::new(env.config).prompt("append_glossary_prompt", "");
    let with_glossary = |system: String| crate::tsettings::with_glossary(&system, &glossary_block, &append_prompt);
    let main_prompt = glossarion_core::profiles::apply_split_marker_instruction(
        &glossarion_core::profiles::active_system_prompt(env.config),
        "",
    );
    if s.full_page_context {
        let mut system = apply_language(&s.full_page_context_prompt, language);
        if !main_prompt.trim().is_empty() {
            system.push_str("\n\n");
            system.push_str(&apply_language(&main_prompt, language));
        }
        let system = with_glossary(system);
        let user = texts
            .iter()
            .enumerate()
            .map(|(i, t)| format!("[{i}] {t}"))
            .collect::<Vec<_>>()
            .join("\n");
        let images = if s.visual_context {
            vec![attachment(&limit_dimension(page, s.max_image_dimension), request_format(s), s)?]
        } else {
            Vec::new()
        };
        let raw = env.call("manga_translate", "page", &system, &user, images, max_tokens).await?;
        let parsed = parse_indexed(&raw, texts.len());
        if parsed.iter().all(|p| p.is_none()) && !texts.is_empty() {
            return Err(anyhow!("the model's reply had no usable [index] translations"));
        }
        return Ok(parsed.into_iter().map(|p| p.unwrap_or_default()).collect());
    }
    let system = with_glossary(apply_language(&main_prompt, language));
    let mut out = Vec::with_capacity(texts.len());
    for (i, t) in texts.iter().enumerate() {
        if env.cancel.is_cancelled() {
            return Err(anyhow!("stopped"));
        }
        let r = env.call("manga_translate", &format!("seg-{i}"), &system, t, Vec::new(), max_tokens).await?;
        out.push(glossarion_providers::adapter::strip_thinking_tags(&r).trim().to_string());
    }
    Ok(out)
}

/// Translate one piece of text with the editable `manual_edit.translate_prompt`
/// (the "translate this text" action; thinking is disabled by `translate_this_text_disable_thinking`).
pub async fn translate_snippet(env: &PageEnv<'_>, text: &str) -> Result<String> {
    let s = env.settings;
    let template = if s.translate_prompt.trim().is_empty() {
        crate::manga_settings::DEFAULT_MANGA_TRANSLATE_PROMPT
    } else {
        s.translate_prompt.as_str()
    };
    let language = if s.translate_target_language.trim().is_empty() {
        s.target_language.as_str()
    } else {
        s.translate_target_language.as_str()
    };
    let system = crate::manga_settings::format_translate_prompt(template, language);
    let tokens = if s.translate_this_text_tokens > 0 { Some(s.translate_this_text_tokens) } else { None };
    let raw = env.call("manga_manual_translate", "snippet", &system, text, Vec::new(), tokens).await?;
    Ok(glossarion_providers::adapter::strip_thinking_tags(&raw).trim().to_string())
}

/// The text mask of one region (text pixels grown by the dilation settings).
fn region_mask(s: &MangaSettings, img: &RgbImage, r: &Region, page_bw: bool, mask: &mut GrayImage) {
    let (w, h) = img.dimensions();
    // Auto Iterations: base dilation by OCR provider, iterations by page colors, 5x5 kernel
    let g = crate::manga_imgproc::mask_growth(s, r.det.class_id, page_bw);
    let grow = if s.auto_iterations {
        g.base + g.iterations * (g.kernel / 2)
    } else {
        s.mask_dilation + s.inpaint_dilation.min(30) + g.iterations * (s.dilation_kernel_size / 2).max(1)
    };
    let rect = int_rect(&r.det, w, h, 0);
    if rect.2 == 0 || rect.3 == 0 {
        return;
    }
    text_pixels(img, rect, grow.min(40), mask);
}

/// Paint the masked pixels of `rect` with the rect's median colour (no inpainter).
fn fill_with_surroundings(img: &mut RgbImage, rect: (u32, u32, u32, u32), mask: &GrayImage) {
    let fill = median_color(img, rect);
    for py in rect.1..rect.1 + rect.3 {
        for px in rect.0..rect.0 + rect.2 {
            if mask.get_pixel(px, py)[0] > 127 {
                img.put_pixel(px, py, fill);
            }
        }
    }
}

/// Squared distance of every pixel to the nearest set mask pixel (Felzenszwalb's exact transform).
fn squared_distance_to_mask(mask: &GrayImage) -> Vec<f64> {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    const INF: f64 = 1e20;
    fn dt1(f: &[f64], out: &mut [f64]) {
        let n = f.len();
        let mut v = vec![0usize; n];
        let mut z = vec![0f64; n + 1];
        if n == 0 {
            return;
        }
        let mut k = 0usize;
        z[0] = -INF;
        z[1] = INF;
        let meet = |q: usize, p: usize| ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
        for q in 1..n {
            let mut s = meet(q, v[k]);
            // z[0] is -INF (far below any meeting point), so k never goes below 0
            while s <= z[k] && k > 0 {
                k -= 1;
                s = meet(q, v[k]);
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = INF;
        }
        k = 0;
        for (q, o) in out.iter_mut().enumerate() {
            while z[k + 1] < q as f64 {
                k += 1;
            }
            let p = v[k];
            *o = (q as f64 - p as f64).powi(2) + f[p];
        }
    }
    let mut grid: Vec<f64> = mask.pixels().map(|p| if p[0] > 0 { 0.0 } else { INF }).collect();
    let mut col = vec![0f64; h];
    let mut out_col = vec![0f64; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = grid[y * w + x];
        }
        dt1(&col, &mut out_col);
        for y in 0..h {
            grid[y * w + x] = out_col[y];
        }
    }
    let mut out_row = vec![0f64; w];
    for y in 0..h {
        dt1(&grid[y * w..(y + 1) * w], &mut out_row);
        grid[y * w..(y + 1) * w].copy_from_slice(&out_row);
    }
    grid
}

/// `cv2.GaussianBlur(mask, (21, 21), 5)` on a 0..1 plane (border reflect 101).
fn gaussian_blur_21(plane: &[f32], w: usize, h: usize) -> Vec<f32> {
    let sigma = 5.0f32;
    let k: Vec<f32> = (-10..=10).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = k.iter().sum();
    let k: Vec<f32> = k.iter().map(|v| v / sum).collect();
    let refl = |i: i64, n: usize| -> usize {
        let n = n as i64;
        if n == 1 {
            return 0;
        }
        let mut i = i;
        while i < 0 || i >= n {
            if i < 0 {
                i = -i;
            }
            if i >= n {
                i = 2 * (n - 1) - i;
            }
        }
        i as usize
    };
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (j, kv) in k.iter().enumerate() {
                acc += plane[y * w + refl(x as i64 + j as i64 - 10, w)] * kv;
            }
            tmp[y * w + x] = acc;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (j, kv) in k.iter().enumerate() {
                acc += tmp[refl(y as i64 + j as i64 - 10, h) * w + x] * kv;
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// LocalInpainter's Edit Output Area for image edit models: at 100% on a full-page request the
/// model's image is used whole; otherwise the text mask is grown by `area_pct`% (an ellipse of
/// `diag * pct / 100 * 0.2` pixels), feathered, and the model's pixels are blended in under it.
pub fn blend_edit_output(src: &RgbImage, edited: &RgbImage, mask: &GrayImage, area_pct: u32, full_page: bool) -> RgbImage {
    let pct = area_pct.min(100);
    if pct >= 100 && full_page && edited.dimensions() == src.dimensions() {
        return edited.clone();
    }
    let (w, h) = (src.width() as usize, src.height() as usize);
    let mut grown: Vec<f32> = mask.pixels().map(|p| if p[0] > 0 { 1.0 } else { 0.0 }).collect();
    if pct > 0 {
        let diag = ((w * w + h * h) as f64).sqrt().max(1.0) as u64;
        let radius = ((diag as f64 * pct as f64 / 100.0 * 0.2) as u64).max(1) as f64;
        let d2 = squared_distance_to_mask(mask);
        for (g, d) in grown.iter_mut().zip(d2) {
            if d <= radius * radius {
                *g = 1.0;
            }
        }
    }
    let soft = gaussian_blur_21(&grown, w, h);
    let mut out = src.clone();
    for (i, p) in out.pixels_mut().enumerate() {
        let a = soft[i].clamp(0.0, 1.0);
        let (x, y) = ((i % w) as u32, (i / w) as u32);
        let e = edited.get_pixel(x, y);
        for c in 0..3 {
            p[c] = (e[c] as f32 * a + p[c] as f32 * (1.0 - a)).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Row bands (`[y0, y1)`) of the area to send to an image edit model or Replicate: the box around
/// every masked pixel plus a margin, cut into `chunk` rows for tall webtoon pages.
pub fn edit_bands(mask: &GrayImage, margin: u32, chunk: u32) -> Option<(u32, u32, Vec<(u32, u32)>)> {
    let (w, h) = mask.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    for (x, y, p) in mask.enumerate_pixels() {
        if p[0] > 127 {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        }
    }
    if x0 == u32::MAX {
        return None;
    }
    let x0 = x0.saturating_sub(margin);
    let y0 = y0.saturating_sub(margin);
    let x1 = (x1 + margin).min(w);
    let y1 = (y1 + margin).min(h);
    let bands = crate::manga_vision::slice_ranges(y1 - y0, chunk.max(256), 0)
        .into_iter()
        .map(|(a, b)| (y0 + a, y0 + b))
        .collect();
    Some((x0, x1, bands))
}

/// Clean the whole page through an image edit model or Replicate: one request per band, then only the
/// masked pixels of the answer are kept.
async fn clean_remote(env: &PageEnv<'_>, img: &mut RgbImage, mask: &GrayImage, replicate: bool) -> Result<()> {
    let s = env.settings;
    let Some((x0, x1, bands)) = edit_bands(mask, 32, s.chunk_height) else {
        return Ok(());
    };
    let route = if replicate {
        None
    } else {
        Some(crate::manga_cloud::resolve_edit_route(env.config, env.providers, s, env.model_spec)?)
    };
    for (y0, y1) in bands {
        if env.cancel.is_cancelled() {
            return Err(anyhow!("stopped"));
        }
        let (cw, ch) = (x1 - x0, y1 - y0);
        let crop_img = image::imageops::crop_imm(img, x0, y0, cw, ch).to_image();
        let crop_mask = image::imageops::crop_imm(mask, x0, y0, cw, ch).to_image();
        if !crop_mask.pixels().any(|p| p[0] > 127) {
            continue;
        }
        let edited = match &route {
            Some(r) => tokio::select! {
                _ = env.cancel.cancelled() => return Err(anyhow!("stopped")),
                edited = crate::manga_cloud::image_edit(r, s, &crop_img, &crop_mask) => edited?,
            },
            None => crate::manga_cloud::replicate_inpaint(env.config, s, &crop_img, &crop_mask).await?,
        };
        if route.is_some() {
            // Edit Output Area (custom_image_edit_full_page_output), as LocalInpainter blends it
            let full_page = x0 == 0 && y0 == 0 && cw == img.width() && ch == img.height();
            let blended = blend_edit_output(&crop_img, &edited, &crop_mask, s.custom_image_edit_full_page_output, full_page);
            image::imageops::replace(img, &blended, x0 as i64, y0 as i64);
            continue;
        }
        for py in 0..ch {
            for px in 0..cw {
                if crop_mask.get_pixel(px, py)[0] > 127 {
                    img.put_pixel(x0 + px, y0 + py, *edited.get_pixel(px, py));
                }
            }
        }
    }
    Ok(())
}

/// Remove the original text from `img` for every region with a translation, with the chosen cleaning
/// method: a local inpainter (`local`), an image edit model (`api`), Replicate (`cloud`), the local
/// model else Replicate (`hybrid`); the surrounding colour when none is available or a request fails.
async fn clean_regions(env: &PageEnv<'_>, img: &mut RgbImage, regions: &[Region], page_bw: bool) -> Result<()> {
    let s = env.settings;
    if s.skip_inpainting {
        return Ok(());
    }
    let (w, h) = img.dimensions();
    let todo: Vec<&Region> = regions.iter().filter(|r| !r.translation.trim().is_empty()).collect();
    let remote = match s.inpaint_method.as_str() {
        "api" => Some(false),
        "cloud" => Some(true),
        "hybrid" if env.models.inpainter.is_none() => Some(true),
        _ => None,
    };
    if let Some(replicate) = remote {
        let mut mask = GrayImage::new(w, h);
        for r in &todo {
            region_mask(s, img, r, page_bw, &mut mask);
        }
        let original = img.clone();
        match clean_remote(env, img, &mask, replicate).await {
            Ok(()) => return Ok(()),
            Err(e) if e.to_string() == "stopped" => return Err(e),
            Err(e) => {
                *img = original;
                env.log(
                    "warn",
                    "manga_clean",
                    format!(
                        "{} cleaning failed ({e}); the text area is filled with the surrounding color",
                        if replicate { "Replicate" } else { "Image edit" }
                    ),
                );
                for r in &todo {
                    let rect = int_rect(&r.det, w, h, 0);
                    if rect.2 > 0 && rect.3 > 0 {
                        fill_with_surroundings(img, rect, &mask);
                    }
                }
                return Ok(());
            }
        }
    }
    // Disable Performance Mode: the local model works on the whole page at full resolution (no HD
    // crops, no tiling), as LocalInpainter.inpaint does with `_skip_hd` / `_skip_tiling`. With
    // Tiling on, the page goes through LocalInpainter's HD strategy and then tile by tile.
    if (s.disable_inpaint_performance_mode || s.tiling_enabled) && !todo.is_empty() {
        if let Some(inp) = env.models.inpainter.clone() {
            let mut mask = GrayImage::new(w, h);
            for r in &todo {
                region_mask(s, img, r, page_bw, &mut mask);
            }
            let page = img.clone();
            let passes = crate::manga_imgproc::inpainter_passes(s);
            let plan = crate::manga_imgproc::InpaintPlan::from_settings(s);
            if let Some((tile, overlap)) = plan.tiling.filter(|_| !plan.whole_page) {
                env.debug("manga_clean", format!("tiling on: {tile}px tiles, {overlap}px overlap"));
            }
            let done = tokio::task::spawn_blocking(move || -> Result<RgbImage> {
                let core = |i: &RgbImage, m: &GrayImage| -> Result<RgbImage> {
                    let mut cur = i.clone();
                    for _ in 0..passes {
                        cur = inp.inpaint(&cur, m)?;
                    }
                    Ok(cur)
                };
                crate::manga_imgproc::local_inpaint(&page, &mask, &plan, &core)
            })
            .await
            .map_err(|e| anyhow!("inpaint task failed: {e}"))??;
            if done.dimensions() == (w, h) {
                *img = done;
                return Ok(());
            }
        }
    }
    for r in todo {
        if env.cancel.is_cancelled() {
            return Err(anyhow!("stopped"));
        }
        let rect = int_rect(&r.det, w, h, 0);
        if rect.2 == 0 || rect.3 == 0 {
            continue;
        }
        let mut mask = GrayImage::new(w, h);
        region_mask(s, img, r, page_bw, &mut mask);
        if let Some(inp) = env.models.inpainter.clone() {
            let margin = s.hd_strategy_crop_margin.clamp(16, 512) as i32;
            let (cx, cy, cw, ch) = int_rect(&r.det, w, h, margin);
            let crop_img = image::imageops::crop_imm(img, cx, cy, cw, ch).to_image();
            let crop_mask = image::imageops::crop_imm(&mask, cx, cy, cw, ch).to_image();
            let passes = crate::manga_imgproc::inpainter_passes(s);
            let done = tokio::task::spawn_blocking(move || -> Result<RgbImage> {
                let mut cur = crop_img;
                for _ in 0..passes {
                    cur = inp.inpaint(&cur, &crop_mask)?;
                }
                Ok(cur)
            })
            .await
            .map_err(|e| anyhow!("inpaint task failed: {e}"))??;
            for py in 0..ch {
                for px in 0..cw {
                    img.put_pixel(cx + px, cy + py, *done.get_pixel(px, py));
                }
            }
        } else {
            // No local inpainter: paint the text pixels with the region's surrounding color.
            fill_with_surroundings(img, rect, &mask);
        }
    }
    Ok(())
}

/// Typeset every translation into its region.
fn render_regions(env: &PageEnv<'_>, img: &mut RgbImage, regions: &[Region]) -> Result<()> {
    let s = env.settings;
    let Some(font) = render::load_font(s, env.data_dir) else {
        env.log(
            "warn",
            "manga_font",
            format!(
                "no usable font found; put a .ttf in {} or choose one in the Manga font setting. The page is cleaned but no text was drawn.",
                render::custom_fonts_dir(env.data_dir).display()
            ),
        );
        return Ok(());
    };
    let (w, h) = img.dimensions();
    let mut items: Vec<(&Region, (i32, i32, i32, i32))> = Vec::new();
    for r in regions.iter().filter(|r| !r.translation.trim().is_empty()) {
        let margin = (r.det.width().min(r.det.height()) * 0.06).round() as i32;
        let (x, y, bw, bh) = int_rect(&r.det, w, h, 0);
        let rect = (x as i32 + margin, y as i32 + margin, bw as i32 - 2 * margin, bh as i32 - 2 * margin);
        if rect.2 >= 8 && rect.3 >= 8 {
            items.push((r, rect));
        }
    }
    let fit = |r: &Region, rect: (i32, i32, i32, i32)| {
        render::fit_layout(&r.translation, rect.2 as f32, rect.3 as f32, s, |t, size| render::measure(&font, size, t))
    };
    // Parallel rendering (Advanced > render_parallel): the regions are fitted at the same time, the
    // drawing stays in order
    let layouts: Vec<render::Layout> = if s.render_parallel && items.len() > 1 {
        let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8);
        let chunk = items.len().div_ceil(workers);
        let fit = &fit;
        std::thread::scope(|scope| {
            let handles: Vec<_> = items
                .chunks(chunk)
                .map(|part| scope.spawn(move || part.iter().map(|(r, rect)| fit(r, *rect)).collect::<Vec<_>>()))
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("layout thread")).collect()
        })
    } else {
        items.iter().map(|(r, rect)| fit(r, *rect)).collect()
    };
    for ((r, rect), layout) in items.into_iter().zip(layouts) {
        let mut settings = s.clone();
        // keep the text readable when the box is dark and the chosen color is dark too
        let bg = render::mean_luma(img, rect);
        let text_l = 0.299 * s.text_color[0] as f32 + 0.587 * s.text_color[1] as f32 + 0.114 * s.text_color[2] as f32;
        if bg < 90.0 && text_l < 90.0 {
            settings.text_color = [255, 255, 255];
        }
        render::draw_layout(img, &font, &layout, rect, &settings, r.det.class_id == 2);
    }
    Ok(())
}

/// Where the translated page image goes: `translated/<name>` next to the pages, or `<name>_translated`
/// beside the page when subfolders are off. The extension follows the compression format.
pub fn output_image_path(page: &Path, out_dir: &Path, s: &MangaSettings) -> PathBuf {
    let stem = page.file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_else(|| "page".into());
    let src_ext = page.extension().map(|x| x.to_string_lossy().to_ascii_lowercase()).unwrap_or_else(|| "png".into());
    let ext = if s.compression_enabled {
        match s.compression_format.to_ascii_lowercase().as_str() {
            "jpeg" | "jpg" => "jpg".to_string(),
            "webp" => "webp".to_string(),
            _ => "png".to_string(),
        }
    } else {
        match src_ext.as_str() {
            "jpg" | "jpeg" => "jpg".to_string(),
            "webp" => "webp".to_string(),
            _ => "png".to_string(),
        }
    };
    if s.create_subfolder {
        out_dir.join(format!("{stem}.{ext}"))
    } else {
        page.with_file_name(format!("{stem}_translated.{ext}"))
    }
}

/// Save intermediate images: the region, mask, heatmap and crop pictures plus the mask dump.
fn save_debug_images(env: &PageEnv<'_>, page: &Path, out_dir: &Path, img: &RgbImage, regions: &[Region], mask: &GrayImage) {
    let (w, h) = img.dimensions();
    let shown: Vec<crate::manga_debug::DebugRegion> = regions
        .iter()
        .map(|r| crate::manga_debug::DebugRegion { rect: int_rect(&r.det, w, h, 0), confidence: r.det.score, text: &r.source })
        .collect();
    match crate::manga_debug::save_region_images(page, out_dir, img, &shown, mask) {
        Ok(files) => {
            if let Some(first) = files.first() {
                env.log("info", "manga_debug", format!("   📸 Saved debug image: {}", first.display()));
            }
        }
        Err(e) => env.log("warn", "manga_debug", format!("   ❌ Failed to save debug image: {e}")),
    }
    match crate::manga_debug::save_mask(page, out_dir, img, mask) {
        Ok(pct) => env.log("info", "manga_debug", format!("   📊 Mask coverage: {pct:.1}% of image")),
        Err(e) => env.log("error", "manga_debug", format!("   ❌ Failed to save mask debug: {e}")),
    }
}

pub struct PageOutcome {
    pub translation: MangaPageTranslation,
    pub output_image: Option<PathBuf>,
}

/// Run the whole pipeline for one page image and write the translated image to `out_dir`.
pub async fn translate_page(env: &PageEnv<'_>, page: &Path, out_dir: &Path) -> Result<PageOutcome> {
    let s = env.settings;
    let mut img = image::open(page)
        .map_err(|e| anyhow!("cannot read {}: {e}", page.display()))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    if s.max_image_pixels > 0 && (w as u64 * h as u64) > s.max_image_pixels {
        return Err(anyhow!(
            "{w}x{h} is above the max image pixels setting ({})",
            s.max_image_pixels
        ));
    }
    env.ram_gate("processing image").await;
    if let Some(format) = s.page_format(w, h) {
        let line = match format {
            "webtoon" => "📱 Detected WEBTOON format - vertical scroll manga",
            "spread" => "📖 Detected SPREAD format - two-page layout",
            _ => "📄 Detected SINGLE PAGE format",
        };
        env.log("info", "manga_format", line.into());
    }
    if s.save_intermediate {
        if let Err(e) = crate::manga_debug::save_stage(page, out_dir, &img, "original") {
            env.log("warn", "manga_debug", format!("❌ Failed to save debug image: {e}"));
        }
    }
    let mut dets = detect(env, &img).await?;
    sort_reading_order(&mut dets, w, h, s.is_webtoon(w, h));
    let read: Vec<(Detection, String)> = if s.cloud_ocr() {
        cloud_read(env, &img, &dets).await
    } else {
        let texts = read_regions(env, &img, &dets, None, false).await;
        dets.iter().copied().zip(texts).collect()
    };

    // keep regions that have text and pass the text filters
    let mut regions: Vec<Region> = Vec::new();
    for (d, t) in read.iter().map(|(d, t)| (d, t.clone())) {
        let t = t.trim().to_string();
        if t.is_empty() || t.chars().count() < s.min_text_length {
            continue;
        }
        if s.exclude_english_text && mostly_english(&t, s.english_exclude_threshold, s.english_exclude_min_chars) {
            continue;
        }
        regions.push(Region {
            det: *d,
            source: t,
            translation: String::new(),
        });
    }
    if regions.is_empty() {
        env.log("info", "manga_empty", format!("no text found on {}", page.display()));
        return Ok(PageOutcome {
            translation: MangaPageTranslation {
                text: String::new(),
                bubbles: Vec::new(),
            },
            output_image: None,
        });
    }
    let sources: Vec<String> = regions.iter().map(|r| r.source.clone()).collect();
    let translated = translate_texts(env, &img, page, &sources).await?;
    for (r, t) in regions.iter_mut().zip(translated.into_iter()) {
        r.translation = t;
    }

    for (i, r) in regions.iter().enumerate() {
        env.debug("manga_translate", format!("region {i}: '{}' → '{}'", r.source.chars().take(40).collect::<String>(), r.translation.chars().take(40).collect::<String>()));
    }

    // Auto Iterations reads the page colors before anything is painted over
    let page_bw = crate::manga_imgproc::is_black_and_white(&img);
    env.ram_gate("mask creation").await;
    if s.save_intermediate {
        let mut mask = GrayImage::new(w, h);
        for r in regions.iter().filter(|r| !r.translation.trim().is_empty()) {
            region_mask(s, &img, r, page_bw, &mut mask);
        }
        save_debug_images(env, page, out_dir, &img, &regions, &mask);
    }
    env.ram_gate("inpainting").await;
    clean_regions(env, &mut img, &regions, page_bw).await?;
    if s.save_intermediate && !s.skip_inpainting {
        if let Err(e) = crate::manga_debug::save_stage(page, out_dir, &img, "inpainted") {
            env.log("warn", "manga_debug", format!("❌ Failed to save debug image: {e}"));
        }
    }
    render_regions(env, &mut img, &regions)?;

    let out_path = output_image_path(page, out_dir, s);
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let format = out_path.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_else(|| "png".into());
    let (bytes, _) = encode_image(&img, &format, s)?;
    std::fs::write(&out_path, bytes)?;

    let bubbles: Vec<MangaBubble> = regions
        .iter()
        .map(|r| MangaBubble {
            box_norm: Some([r.det.x1 / w as f32, r.det.y1 / h as f32, r.det.x2 / w as f32, r.det.y2 / h as f32]),
            speaker: String::new(),
            source: r.source.clone(),
            translation: r.translation.clone(),
        })
        .collect();
    let text = regions
        .iter()
        .map(|r| r.translation.trim())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    Ok(PageOutcome {
        translation: MangaPageTranslation { text, bubbles },
        output_image: Some(out_path),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_gets_the_relations_of_its_names() {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open_in_memory().unwrap();
        let book: glossarion_core::db::BookRecord = serde_json::from_value(serde_json::json!({
            "id": "b1", "title": "Comic", "translated_title": null, "author": "", "source_path": "",
            "output_folder": tmp.path().to_string_lossy(), "cover_href": null, "accent": "", "total_chapters": 0,
            "completed_chapters": 0, "status": "", "created_at": 0, "updated_at": 0
        }))
        .unwrap();
        db.upsert_book(&book).unwrap();
        let store = GlossaryStore::new(db);
        let file = tmp.path().join("glossary.csv");
        std::fs::write(&file, "=== CHARACTERS ===\n* 하린 = Harin [Female]\n* 서연 = Seoyeon\n").unwrap();
        store.import_file("b1", &file).unwrap();
        let friend = serde_json::json!({"target_raw": "서연", "target_translated": "Seoyeon", "occurrences": [
            {"chapter_index": 0, "chapter_num": 1, "chapter_file": "001.png", "label": "Friend"}]});
        let tracker = serde_json::json!({"version": 1, "entries": {"하린": {"raw_name": "하린",
            "translated_name": "Harin", "relations": {"서연": friend}}}});
        std::fs::write(tmp.path().join("relations_tracker.json"), tracker.to_string()).unwrap();
        let sent = || page_glossary(&store, "b1", Path::new("pages/007.png"), "하린아! 서연이가 왔어.");
        assert!(!sent().contains("Friend"));
        let on = [("glossary_enable_relations_tracker".to_string(), serde_json::json!(true))];
        store.settings().patch(&on.into_iter().collect()).unwrap();
        assert!(sent().contains("(relations: Seoyeon: Friend)"), "{}", sent());
    }

    #[test]
    fn concise_logs_keep_emoji_lines_warnings_and_api_steps() {
        assert!(log_passes(false, "debug", "anything"));
        assert!(!log_passes(true, "debug", "✅ done"));
        assert!(log_passes(true, "warn", "plain warning"));
        assert!(log_passes(true, "info", "✅ [1/2] page translated"));
        assert!(log_passes(true, "info", "   📸 Saved debug image"));
        assert!(!log_passes(true, "info", "no text found on p.png"));
        assert!(log_passes(true, "info", "Sending request to the model"));
    }

    #[test]
    fn edit_output_area_controls_how_much_of_the_edit_is_kept() {
        let src = RgbImage::from_pixel(60, 60, Rgb([0, 0, 0]));
        let edited = RgbImage::from_pixel(60, 60, Rgb([200, 200, 200]));
        let mut mask = GrayImage::new(60, 60);
        for y in 24..36 {
            for x in 24..36 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // 100% on a full-page request: the model's image as it is
        assert_eq!(blend_edit_output(&src, &edited, &mask, 100, true), edited);
        // 0%: only the feathered text mask takes the edit
        let none = blend_edit_output(&src, &edited, &mask, 0, false);
        assert!(none.get_pixel(30, 30)[0] > 50);
        assert_eq!(none.get_pixel(2, 2)[0], 0);
        // 50%: the mask grows by about 8 px (diag 84 * 0.5 * 0.2), so nearby pixels change too
        let half = blend_edit_output(&src, &edited, &mask, 50, false);
        assert!(half.get_pixel(30, 41)[0] > none.get_pixel(30, 41)[0]);
        assert_eq!(half.get_pixel(2, 2)[0], 0);
    }

    #[test]
    fn distance_transform_is_exact() {
        let mut mask = GrayImage::new(10, 10);
        mask.put_pixel(2, 3, Luma([255]));
        let d = squared_distance_to_mask(&mask);
        assert_eq!(d[3 * 10 + 2], 0.0);
        assert_eq!(d[3 * 10 + 5], 9.0);
        assert_eq!(d[7 * 10 + 5], 25.0);
    }

    #[test]
    fn parses_json_replies_keyed_by_index() {
        let raw = "```json\n{\"[0] こんにちは\": \"Hello\", \"[1] ありがとう\": \"Thank you\"}\n```";
        let p = parse_indexed(raw, 3);
        assert_eq!(p, vec![Some("Hello".into()), Some("Thank you".into()), None]);
    }

    #[test]
    fn parses_line_replies_when_the_json_is_broken() {
        let p = parse_indexed("[0] Hi there\n[1] Bye", 2);
        assert_eq!(p, vec![Some("Hi there".into()), Some("Bye".into())]);
    }

    #[test]
    fn ignores_indexes_out_of_range() {
        let p = parse_indexed("{\"[5] x\": \"y\"}", 2);
        assert_eq!(p, vec![None, None]);
    }

    #[test]
    fn english_exclusion_needs_enough_letters() {
        assert!(mostly_english("Hello world", 0.7, 4));
        assert!(!mostly_english("こんにちは", 0.7, 2));
        assert!(!mostly_english("Hi", 0.7, 4));
    }

    #[test]
    fn language_placeholders_are_replaced() {
        assert_eq!(apply_language("to {language} / {target_lang}", "French"), "to French / French");
    }

    #[test]
    fn unavailable_marker_is_detected() {
        assert!(is_unavailable("[AI RESPONSE UNAVAILABLE]"));
        assert!(!is_unavailable("hello"));
    }

    #[test]
    fn dilate_grows_a_dot() {
        let mut m = GrayImage::new(9, 9);
        m.put_pixel(4, 4, Luma([255]));
        let g = dilate(&m, 2);
        assert_eq!(g.get_pixel(2, 2)[0], 255);
        assert_eq!(g.get_pixel(6, 6)[0], 255);
        assert_eq!(g.get_pixel(1, 1)[0], 0);
    }

    #[test]
    fn text_pixels_find_dark_text_on_white() {
        let mut img = RgbImage::from_pixel(20, 20, Rgb([255, 255, 255]));
        for x in 8..12 {
            img.put_pixel(x, 10, Rgb([0, 0, 0]));
        }
        let mut mask = GrayImage::new(20, 20);
        text_pixels(&img, (0, 0, 20, 20), 0, &mut mask);
        assert_eq!(mask.get_pixel(9, 10)[0], 255);
        assert_eq!(mask.get_pixel(0, 0)[0], 0);
    }

    #[test]
    fn reading_order_is_right_to_left_for_manga_and_top_down_for_webtoons() {
        let d = |x1: f32, y1: f32| Detection {
            class_id: 1,
            score: 1.0,
            x1,
            y1,
            x2: x1 + 10.0,
            y2: y1 + 10.0,
        };
        let mut manga = vec![d(0.0, 0.0), d(80.0, 0.0), d(40.0, 0.0)];
        sort_reading_order(&mut manga, 100, 100, false);
        assert_eq!(manga.iter().map(|m| m.x1 as i32).collect::<Vec<_>>(), vec![80, 40, 0]);
        let mut web = vec![d(0.0, 50.0), d(0.0, 5.0)];
        sort_reading_order(&mut web, 100, 100, true);
        assert_eq!(web[0].y1 as i32, 5);
    }

    #[test]
    fn output_names_follow_compression_settings() {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        let mut s = MangaSettings::load(&ConfigStore::new(db));
        s.compression_enabled = true;
        s.compression_format = "jpeg".into();
        s.create_subfolder = true;
        let p = output_image_path(Path::new("/a/page01.png"), Path::new("/a/translated"), &s);
        assert!(p.ends_with("page01.jpg"));
        s.create_subfolder = false;
        let p = output_image_path(Path::new("/a/page01.png"), Path::new("/a/translated"), &s);
        assert!(p.to_string_lossy().ends_with("page01_translated.jpg"));
    }

    #[test]
    fn encodes_png_and_jpeg() {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        let s = MangaSettings::load(&ConfigStore::new(db));
        let img = RgbImage::from_pixel(4, 4, Rgb([10, 20, 30]));
        assert_eq!(encode_image(&img, "png", &s).unwrap().1, "image/png");
        assert_eq!(encode_image(&img, "jpeg", &s).unwrap().1, "image/jpeg");
        assert_eq!(encode_image(&img, "webp", &s).unwrap().1, "image/webp");
    }

    #[test]
    fn request_images_use_pyside6_quality_limits() {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        let mut s = MangaSettings::load(&ConfigStore::new(db));
        let img = RgbImage::from_fn(32, 24, |x, y| Rgb([(x * 7) as u8, (y * 9) as u8, ((x + y) * 3) as u8]));
        let dynamic = image::DynamicImage::ImageRgb8(img.clone());
        // JPEG quality is capped at 95 and the file is progressive (`max(1, min(95, q))`)
        s.jpeg_quality = 100;
        let (jpeg, mime) = encode_request_image(&img, "jpg", &s).unwrap();
        assert_eq!(mime, "image/jpeg");
        assert_eq!(jpeg, glossarion_core::image_codec::encode_jpeg(&dynamic, 95, true).unwrap());
        // WEBP is lossy at webp_quality (Pillow's `save(format='WEBP', quality=q)`), not lossless
        s.webp_quality = 60;
        let (webp, mime) = encode_request_image(&img, "webp", &s).unwrap();
        assert_eq!(mime, "image/webp");
        assert_eq!(&webp[12..16], b"VP8 ");
        assert_eq!(encode_request_image(&img, "png", &s).unwrap().1, "image/png");
        // the attachment sent to the model carries those bytes
        let att = attachment(&img, "jpeg", &s).unwrap();
        assert_eq!(att.mime, "image/jpeg");
        assert_eq!(base64::Engine::decode(&base64::engine::general_purpose::STANDARD, att.data_b64).unwrap(), jpeg);
    }

    #[test]
    fn edit_bands_box_the_mask_and_split_tall_pages() {
        let mut m = GrayImage::new(100, 5000);
        assert!(edit_bands(&m, 32, 2000).is_none());
        m.put_pixel(50, 100, Luma([255]));
        m.put_pixel(60, 4000, Luma([255]));
        let (x0, x1, bands) = edit_bands(&m, 10, 2000).unwrap();
        assert_eq!((x0, x1), (40, 71));
        assert_eq!(bands.first().unwrap().0, 90);
        assert_eq!(bands.last().unwrap().1, 4011);
        assert!(bands.len() >= 2);
        assert!(bands.iter().all(|(a, b)| b - a <= 2000));
    }

    /// The webtoon test panels (`tests/fixtures/ocr_panels`, lettering drawn by code so every text is
    /// exact) through the page's own path: `load_models` for the settings, then `detect` (RT-DETR),
    /// `sort_reading_order` and `read_regions`, as `translate_page` runs them. Each expected region gets
    /// the texts of the detections whose centre lies in its bubble (its text box grown by 20 px when it
    /// has none); a region passes when one text, or all of them in order, equal the expected text with
    /// whitespace ignored. Returns (region id, lang, kind, expected, found, passed) per region.
    async fn read_ocr_panels(data_dir: &Path, provider: &str) -> Vec<(String, String, String, String, Vec<String>, bool)> {
        use glossarion_core::db::Db;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../tests/fixtures/ocr_panels");
        let expected: Value = serde_json::from_str(&std::fs::read_to_string(root.join("expected.json")).unwrap()).unwrap();
        let config = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut settings = MangaSettings::load(&config);
        settings.ocr_provider = provider.to_string();
        let models = load_models(data_dir, &settings);
        assert!(models.detector.is_some(), "RT-DETR not loaded: {:?}", models.notes);
        assert!(
            models.line_ocr.is_some() || models.paddle_vl.is_some(),
            "{provider} not loaded: {:?}",
            models.notes
        );
        let tmp = tempfile::tempdir().unwrap();
        let providers = Arc::new(Mutex::new(ProviderRegistry::load(tmp.path().join("providers")).unwrap()));
        let rotators = crate::dispatch::build_context_rotators(
            &config,
            &providers,
            glossarion_providers::KeyContext::Translation,
            "test",
        );
        let bus = EventBus::new(256);
        let cancel = CancellationToken::new();
        let glossary = GlossaryStore::new(Db::open_in_memory().unwrap());
        let env = PageEnv {
            config: &config,
            providers: &providers,
            rotators: &rotators,
            bus: &bus,
            cancel: &cancel,
            glossary: &glossary,
            job_id: "ocr-panels",
            book_id: "ocr-panels",
            model_spec: "test",
            data_dir,
            models: &models,
            settings: &settings,
            ram_gate: None,
            chapter: None,
        };
        let squash = |t: &str| t.chars().filter(|c| !c.is_whitespace()).collect::<String>();
        let mut out = Vec::new();
        for panel in expected["panels"].as_array().unwrap() {
            let img = image::open(root.join(panel["file"].as_str().unwrap())).unwrap().to_rgb8();
            let (w, h) = img.dimensions();
            let mut dets = detect(&env, &img).await.unwrap();
            sort_reading_order(&mut dets, w, h, settings.is_webtoon(w, h));
            let texts = read_regions(&env, &img, &dets, None, false).await;
            for (d, t) in dets.iter().zip(&texts) {
                println!(
                    "  {} class {} score {:.2} box [{:.0}, {:.0}, {:.0}, {:.0}] read {t:?}",
                    panel["file"].as_str().unwrap(),
                    d.class_id,
                    d.score,
                    d.x1,
                    d.y1,
                    d.x2,
                    d.y2
                );
            }
            for r in panel["regions"].as_array().unwrap() {
                let rect = |v: &Value| -> [f32; 4] {
                    let a: Vec<f32> = v.as_array().unwrap().iter().map(|n| n.as_f64().unwrap() as f32).collect();
                    [a[0], a[1], a[0] + a[2], a[1] + a[3]]
                };
                let area = if r["bubble_box"].is_null() {
                    let t = rect(&r["text_box"]);
                    [t[0] - 20.0, t[1] - 20.0, t[2] + 20.0, t[3] + 20.0]
                } else {
                    rect(&r["bubble_box"])
                };
                let found: Vec<String> = dets
                    .iter()
                    .zip(&texts)
                    .filter(|(d, t)| {
                        let (cx, cy) = ((d.x1 + d.x2) / 2.0, (d.y1 + d.y2) / 2.0);
                        !t.trim().is_empty() && cx >= area[0] && cx <= area[2] && cy >= area[1] && cy <= area[3]
                    })
                    .map(|(_, t)| t.clone())
                    .collect();
                let want = r["text"].as_str().unwrap().to_string();
                let passed = found.iter().any(|t| squash(t) == squash(&want)) || squash(&found.concat()) == squash(&want);
                out.push((
                    r["id"].as_str().unwrap().to_string(),
                    r["lang"].as_str().unwrap().to_string(),
                    r["kind"].as_str().unwrap().to_string(),
                    want,
                    found,
                    passed,
                ));
            }
        }
        println!("{provider}:");
        println!("  {:<5} {:<3} {:<14} {:<4} {:<32} found", "id", "lng", "kind", "ok", "expected");
        for (id, lang, kind, want, found, passed) in &out {
            println!("  {id:<5} {lang:<3} {kind:<14} {:<4} {want:<32} {found:?}", if *passed { "yes" } else { "NO" });
        }
        out
    }

    /// The ids of the regions in `langs` (and not of a kind in `skip_kinds`) that were not read exactly.
    fn misread_panels(rows: &[(String, String, String, String, Vec<String>, bool)], langs: &[&str], skip_kinds: &[&str]) -> Vec<String> {
        rows.iter()
            .filter(|(_, lang, kind, _, _, passed)| langs.contains(&lang.as_str()) && !skip_kinds.contains(&kind.as_str()) && !passed)
            .map(|(id, ..)| id.clone())
            .collect()
    }

    /// Qota-OCR and PP-OCRv5 Korean on the test panels: set GLOSSARION_TEST_ORT_LIB to the ONNX Runtime
    /// library and GLOSSARION_TEST_MANGA_DATA to a data folder whose `models/manga` holds
    /// `rtdetr_bubble_v1.onnx`, `ppocr_manga_det.onnx` and the two readers' files (Download dependencies
    /// puts them there). Every Korean speech bubble must be read exactly. Not asserted: the sound effect
    /// (Qota-OCR reads 주룩주룩 as 주묵주묵) and the narration boxes, which RT-DETR finds only as empty
    /// bubbles (class 0), so the page never reads them (both readers read them exactly when given that box).
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs GLOSSARION_TEST_ORT_LIB and GLOSSARION_TEST_MANGA_DATA"]
    async fn line_readers_read_the_test_panels() {
        let lib = std::env::var("GLOSSARION_TEST_ORT_LIB").expect("GLOSSARION_TEST_ORT_LIB");
        let data = PathBuf::from(std::env::var("GLOSSARION_TEST_MANGA_DATA").expect("GLOSSARION_TEST_MANGA_DATA"));
        crate::manga_deps::load_ort_library_for_tests(Path::new(&lib)).unwrap();
        let mut failures = Vec::new();
        for provider in ["qota-ocr", "ppocrv5-korean"] {
            let rows = read_ocr_panels(&data, provider).await;
            let misread = misread_panels(&rows, &["ko"], &["sfx", "narration_box"]);
            if !misread.is_empty() {
                failures.push(format!("{provider} misread {misread:?}"));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("; "));
    }

    /// PaddleOCR-VL on the test panels: GLOSSARION_TEST_ORT_LIB (for RT-DETR) and GLOSSARION_TEST_VL_DATA,
    /// a data folder whose `models/manga` holds `rtdetr_bubble_v1.onnx`, the two GGUF files and
    /// `paddleocr-vl/llama.cpp-<build>`. Every Korean and Japanese speech bubble must be read exactly; the
    /// sound effect (read as 주륙주륙) and the narration boxes (RT-DETR's empty bubbles, never read) are
    /// only reported.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs GLOSSARION_TEST_ORT_LIB and GLOSSARION_TEST_VL_DATA (1.8 GB of downloads)"]
    async fn paddleocr_vl_reads_the_test_panels() {
        let lib = std::env::var("GLOSSARION_TEST_ORT_LIB").expect("GLOSSARION_TEST_ORT_LIB");
        let data = PathBuf::from(std::env::var("GLOSSARION_TEST_VL_DATA").expect("GLOSSARION_TEST_VL_DATA"));
        crate::manga_deps::load_ort_library_for_tests(Path::new(&lib)).unwrap();
        let rows = read_ocr_panels(&data, "paddleocr-vl").await;
        let misread = misread_panels(&rows, &["ko", "ja"], &["sfx", "narration_box"]);
        assert!(misread.is_empty(), "paddleocr-vl misread {misread:?}");
    }
}
