//! Manga translator settings, read from the config store with the defaults Glossarion's manga
//! translator tab runs with (`src/manga_settings_defaults.py`, `src/manga_env.py`).
//!
//! Every `manga_settings.*` key of the Settings screen is read here, so changing it in the app
//! changes what the engine does. A handful of Python-only keys (PyTorch precision, RAM caps for the
//! Python worker processes, ONNX conversion of PyTorch models) have no meaning in the Rust engine; they
//! are listed in [`PYTHON_ONLY_KEYS`] and reported in the job log when a user changed them.

use glossarion_core::config::ConfigStore;
use serde_json::Value;

/// Python's built-in manga OCR prompt (`MangaEnvMixin._default_manga_ocr_prompt`), word for word.
pub const DEFAULT_MANGA_OCR_PROMPT: &str = "YOU ARE A TEXT EXTRACTION MACHINE. EXTRACT EXACTLY WHAT YOU SEE.\n\n\
The image was selected by an automatic text detector. Detection can be wrong, so verify the image itself.\n\n\
ABSOLUTE RULES:\n\
1. OUTPUT ONLY THE VISIBLE TEXT/SYMBOLS - NOTHING ELSE\n\
2. NEVER TRANSLATE OR MODIFY\n\
3. NEVER EXPLAIN, DESCRIBE, OR COMMENT\n\
4. NEVER SAY \"I can't\" or \"I cannot\" or \"no text\" or \"blank image\"\n\
5. IF YOU SEE DOTS, OUTPUT THE DOTS: .\n\
6. IF YOU SEE PUNCTUATION, OUTPUT THE PUNCTUATION\n\
7. IF YOU SEE A SINGLE CHARACTER, OUTPUT THAT CHARACTER\n\
8. IF THERE ARE NO VISIBLE / illegible CHARACTERS, PUNCTUATION, OR SYMBOLS TO TRANSCRIBE, OUTPUT EXACTLY [AI RESPONSE UNAVAILABLE]\n\n\
LANGUAGE PRESERVATION:\n\
- Korean text → Output in Korean\n\
- Japanese text → Output in Japanese\n\
- Chinese text → Output in Chinese\n\
- English text → Output in English\n\
- CJK quotation marks (「」『』【】《》〈〉) → Preserve exactly as shown\n\n\
FORMATTING:\n\
- OUTPUT ALL TEXT ON A SINGLE LINE WITH NO LINE BREAKS\n\
- NEVER use \\n or line breaks in your output\n\n\
FORBIDDEN RESPONSES:\n\
- \"I can see this appears to be...\"\n\
- \"I cannot make out any clear text...\"\n\
- \"This appears to be blank...\"\n\
- \"If there is text present...\"\n\
- ANY explanatory text\n\n\
YOUR ONLY OUTPUT: The exact visible text. Nothing more. Nothing less.\n\
If image has a dot → Output: .\n\
If image has two dots → Output: . .\n\
If image has text → Output: [that text]\n\
If image has no visible / illegible text or symbols → Output: [AI RESPONSE UNAVAILABLE]";

/// Python's built-in full page context prompt (`manga_env.py`, `full_page_context_prompt_default`).
pub const DEFAULT_MANGA_FULL_PAGE_CONTEXT_PROMPT: &str = "You will receive multiple text segments from a manga page, each prefixed with an index like [0], [1], etc. \
Translate each segment considering the context of all segments together. \
Maintain consistency in character names, tone, and style across all translations.\n\n\
CRITICAL: Return your response as a valid JSON object where each key includes BOTH the index prefix \
AND the original text EXACTLY as provided (e.g., '[0] こんにちは'), and each value is the translation.\n\
This is essential for correct mapping - do not modify or omit the index prefixes!\n\n\
Make sure to properly escape any special characters in the JSON:\n\
- Use \\n for newlines\n\
- Use \\\" for quotes\n\
- Use \\\\ for backslashes\n\n\
Example:\n\
{\n  \"[0] こんにちは\": \"Hello\",\n  \"[1] ありがとう\": \"Thank you\",\n  \"[2] さようなら\": \"Goodbye\"\n}\n\n\
REMEMBER: Keep the [index] prefix in each JSON key exactly as shown in the input!";

/// Python's default for `manga_settings.manual_edit.translate_prompt` (`{language}` placeholder).
pub const DEFAULT_MANGA_TRANSLATE_PROMPT: &str = "output only the {language} translation of this text:";

/// PySide6's built-in image edit cleaning prompt (`LocalInpainter._custom_image_edit_prompt_templates`).
pub const DEFAULT_IMAGE_EDIT_PROMPT: &str = "Remove the written text from this image. Redraw only the areas it covered to match their immediate surroundings. Keep speech-bubble outlines, text-box borders, panel frames, other artwork, and image dimensions unchanged. Do not add text. Return only the edited image.";

/// `manga_models.normalize_inpaint_method`: `api` for `api` and for the old `local` +
/// `custom-image-edit` (or `qwen_image_edit`) pair, else the stored method (`local` when unset).
pub fn normalize_inpaint_method(method: &str, local_model: &str) -> String {
    let name = method.trim().to_ascii_lowercase();
    let name = if name.is_empty() { "local".to_string() } else { name };
    if name == "local" && matches!(local_model.trim().to_ascii_lowercase().as_str(), "custom-image-edit" | "qwen_image_edit") {
        return "api".into();
    }
    name
}

/// The OCR answer that means "no text here" (the last rule of the OCR prompt).
pub const OCR_UNAVAILABLE_MARKER: &str = "[AI RESPONSE UNAVAILABLE]";

/// `manga_settings.*` keys that only configure Glossarion's Python runtime: its PyTorch inpainters
/// (precision, conversion to ONNX), Python-side ONNX quantization and the Python inpainter worker
/// process. They stay hidden in the Settings screen (taxonomy `hidden`, with the reason); the job log
/// names any that a user set.
pub const PYTHON_ONLY_KEYS: &[&str] = &[
    "manga_settings.advanced.torch_precision",
    "manga_settings.advanced.auto_convert_to_onnx",
    "manga_settings.advanced.auto_convert_to_onnx_background",
    "manga_settings.advanced.onnx_quantize",
    "manga_settings.inpainting.disable_worker_process",
];

#[derive(Debug, Clone, PartialEq)]
pub struct MangaSettings {
    // --- language and prompts ---
    pub target_language: String,
    pub ocr_provider: String,
    pub ocr_prompt: String,
    pub full_page_context_prompt: String,
    pub full_page_context: bool,
    pub visual_context: bool,
    pub translate_prompt: String,
    pub translate_target_language: String,
    pub translate_this_text_tokens: u32,
    /// `manga_settings.manual_edit.manga_output_token_limit`: <= 0 means the main output token limit.
    pub manga_output_token_limit: i64,
    // --- preprocessing / compression ---
    pub preprocessing_enabled: bool,
    pub enhancement_strength: f32,
    pub max_image_dimension: u32,
    pub max_image_pixels: u64,
    pub chunk_height: u32,
    pub chunk_overlap: u32,
    pub inpaint_tiling_enabled: bool,
    pub inpaint_tile_size: u32,
    pub inpaint_tile_overlap: u32,
    pub compression_enabled: bool,
    pub compression_format: String,
    pub jpeg_quality: u8,
    pub png_compress_level: u8,
    pub webp_quality: u8,
    // --- detection / OCR ---
    pub bubble_detection_enabled: bool,
    pub detector_type: String,
    pub rtdetr_onnx_variant: String,
    pub rtdetr_model_url: String,
    pub bubble_model_path: String,
    pub rtdetr_confidence: f32,
    pub bubble_confidence: f32,
    /// `ocr.bubble_max_detections` (no UI; 100) and `ocr.bubble_max_detections_yolo` (its own default):
    /// PySide6's YOLO detector keeps at most the smaller of the two.
    pub bubble_max_detections: u32,
    pub bubble_max_detections_yolo: u32,
    /// `advanced.quantize_models` or `ocr.quantize_bubble_detector`: PySide6 halves the YOLO model on a
    /// CUDA GPU (its PyTorch inpainters, which Rust does not have, read it too).
    pub quantize_models: bool,
    pub detect_empty_bubbles: bool,
    pub detect_text_bubbles: bool,
    pub detect_free_text: bool,
    pub use_rtdetr_for_ocr_regions: bool,
    pub skip_rtdetr_merging: bool,
    pub preserve_empty_blocks: bool,
    pub merge_nearby_threshold: u32,
    pub min_region_size: u32,
    pub roi_padding_ratio: f32,
    pub roi_min_area_px: u32,
    pub roi_min_side_px: u32,
    pub roi_max_side: u32,
    pub confidence_threshold: f32,
    pub min_text_length: usize,
    pub exclude_english_text: bool,
    pub english_exclude_threshold: f32,
    pub english_exclude_min_chars: usize,
    pub english_exclude_short_tokens: bool,
    pub enable_rotation_correction: bool,
    pub language_hints: Vec<String>,
    pub ocr_batch_enabled: bool,
    pub ocr_batch_size: usize,
    pub ocr_max_concurrency: usize,
    pub ocr_request_delay_ms: u64,
    pub ocr_max_retries: usize,
    pub ocr_disable_thinking: bool,
    pub webtoon_mode: String,
    pub parallel_processing: bool,
    pub max_workers: usize,
    pub parallel_panel_translation: bool,
    pub panel_max_workers: usize,
    pub hd_strategy: String,
    pub hd_strategy_resize_limit: u32,
    pub hd_strategy_crop_margin: u32,
    pub hd_strategy_crop_trigger_size: u32,
    // --- cleaning ---
    pub skip_inpainting: bool,
    /// `local` | `api` (image edit model) | `cloud` (Replicate) | `hybrid`, normalized like PySide6's
    /// `manga_models.normalize_inpaint_method`.
    pub inpaint_method: String,
    /// The local inpainting model (`manga_local_inpaint_model`: aot / aot_onnx / lama / lama_onnx / anime / anime_onnx / ...).
    pub local_inpaint_method: String,
    /// The model file picked for the local inpainting model (`manga_{method}_model_path`, else the
    /// older `{method}_model_path`); only mat / ollama / sd_local run it (`manga_options::user_inpaint_model`).
    pub local_inpaint_model_path: String,
    pub rapidocr_language: String,
    pub use_custom_image_edit_endpoint: bool,
    pub custom_image_edit_endpoint: String,
    pub custom_image_edit_model: String,
    pub custom_image_edit_system_prompt: String,
    pub custom_image_edit_user_prompt: String,
    /// `manga_custom-image-edit_model_path`: the Model File / Image Edit URL box of the custom image
    /// edit method. A URL there is the edit endpoint even when the endpoint override is off.
    pub custom_image_edit_model_path: String,
    /// `custom_image_edit_full_page_output`: Edit Output Area, 0-100 %.
    pub custom_image_edit_full_page_output: u32,
    /// `image_output_resolution`: 1K / 2K / 4K for image edit requests that ask for an image back.
    pub image_output_resolution: String,
    /// `manga_disable_inpaint_performance_mode`: local inpainting on the whole page, no HD crops.
    pub disable_inpaint_performance_mode: bool,
    pub cloud_inpaint_model: String,
    pub cloud_custom_version: String,
    pub cloud_inpaint_prompt: String,
    pub cloud_negative_prompt: String,
    pub cloud_inference_steps: u32,
    pub cloud_timeout_secs: u64,
    pub inpaint_dilation: u32,
    pub inpaint_passes: u32,
    pub mask_dilation: u32,
    pub dilation_kernel_size: u32,
    pub use_all_iterations: bool,
    pub all_iterations: u32,
    pub text_bubble_dilation_iterations: u32,
    pub empty_bubble_dilation_iterations: u32,
    pub free_text_dilation_iterations: u32,
    // --- rendering ---
    pub font_path: String,
    pub font_style: String,
    pub font_size: u32,
    pub font_size_mode: String,
    pub font_size_multiplier: f32,
    pub fixed_font_size: u32,
    pub auto_min_size: u32,
    pub auto_max_size: u32,
    pub auto_fit_style: String,
    pub max_font_size: u32,
    pub font_algorithm: String,
    pub prefer_larger: bool,
    pub max_lines: u32,
    pub line_spacing: f32,
    pub bubble_size_factor: bool,
    pub force_caps: bool,
    pub constrain_to_bubble: bool,
    pub strict_wrapping: bool,
    pub text_color: [u8; 3],
    pub shadow_enabled: bool,
    pub shadow_color: [u8; 3],
    pub shadow_offset_x: i32,
    pub shadow_offset_y: i32,
    pub shadow_blur: u32,
    pub bg_opacity: u8,
    pub free_text_only_bg_opacity: bool,
    pub bg_style: String,
    pub bg_reduction: f32,
    pub create_subfolder: bool,
    // --- OCR flow, preprocessing, tiling and advanced (manga_translator.py / local_inpainter.py) ---
    /// `ocr.cloud_ocr_confidence`: words / lines of a full-page cloud OCR below it are dropped.
    pub cloud_ocr_confidence: f32,
    /// `ocr.azure_merge_multiplier`: Azure's proximity merge threshold is `merge_nearby_threshold` times this.
    pub azure_merge_multiplier: f32,
    /// `ocr.enable_fallback_ocr`: Azure re-reads detector blocks the full-page OCR left empty.
    pub enable_fallback_ocr: bool,
    /// `ocr.roi_locality_enabled`: cloud OCR reads each detected bubble instead of the whole page.
    pub roi_locality_enabled: bool,
    /// `ocr.rtdetr_max_concurrency`: parallel Google requests of the RT-DETR guided OCR.
    pub rtdetr_max_concurrency: usize,
    /// `ocr.custom_model_path` when it is saved (the custom detector file; else `bubble_model_path`).
    pub custom_model_path: Option<String>,
    pub tiling_enabled: bool,
    pub tile_size: u32,
    pub tile_overlap: u32,
    pub auto_detect_quality: bool,
    pub sharpness_threshold: f32,
    pub contrast_threshold: f32,
    pub debug_mode: bool,
    pub concise_logs: bool,
    pub save_intermediate: bool,
    pub format_detection: bool,
    pub panel_start_stagger_ms: u64,
    pub render_parallel: bool,
    /// `auto_iterations`: dilation and inpainter passes chosen from the OCR provider and the page colors.
    pub auto_iterations: bool,
    pub ram_cap_enabled: bool,
    pub ram_cap_mb: u64,
    pub ram_cap_mode: String,
    pub ram_gate_timeout_sec: f64,
    pub ram_min_floor_over_baseline_mb: u64,
    pub auto_cleanup_models: bool,
    pub unload_models_after_translation: bool,
    pub preload_local_inpainting_for_panels: bool,
}

/// The model file picked for a local inpainting model: `manga_{method}_model_path`, else the older
/// `{method}_model_path` (`MangaTranslator` reads both, in that order).
pub fn user_inpaint_path(cfg: &ConfigStore, method: &str) -> String {
    let method = method.trim().to_ascii_lowercase();
    [format!("manga_{method}_model_path"), format!("{method}_model_path")]
        .iter()
        .filter_map(|k| cfg.get_str(k))
        .map(|p| p.trim().to_string())
        .find(|p| !p.is_empty())
        .unwrap_or_default()
}

fn str_or(cfg: &ConfigStore, key: &str, default: &str) -> String {
    cfg.get_str(key).unwrap_or_else(|| default.to_string())
}

/// A string setting whose empty value means "use the default" (prompts).
fn text_or_default(cfg: &ConfigStore, key: &str, default: &str) -> String {
    match cfg.get_str(key) {
        Some(s) if !s.trim().is_empty() => s,
        _ => default.to_string(),
    }
}

fn rgb_or(cfg: &ConfigStore, key: &str, default: [u8; 3]) -> [u8; 3] {
    let Ok(Some(Value::Array(a))) = cfg.get(key) else {
        return default;
    };
    if a.len() < 3 {
        return default;
    }
    let ch = |i: usize, d: u8| a[i].as_f64().map(|f| f.round().clamp(0.0, 255.0) as u8).unwrap_or(d);
    [ch(0, default[0]), ch(1, default[1]), ch(2, default[2])]
}

fn i64_or(cfg: &ConfigStore, key: &str, default: i64) -> i64 {
    match cfg.get(key).ok().flatten() {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).unwrap_or(default),
        Some(Value::String(s)) => s.trim().parse::<i64>().unwrap_or(default),
        _ => default,
    }
}

fn list_or(cfg: &ConfigStore, key: &str, default: &[&str]) -> Vec<String> {
    match cfg.get(key).ok().flatten() {
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        Some(Value::String(s)) if !s.trim().is_empty() => s
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        _ => default.iter().map(|s| s.to_string()).collect(),
    }
}

/// `custom_image_edit_full_page_output` as LocalInpainter reads it: old booleans are 100 / 10 %,
/// anything unreadable 10 %, clamped to 0-100.
pub fn full_page_output(cfg: &ConfigStore) -> u32 {
    let pct = match cfg.get("custom_image_edit_full_page_output").ok().flatten() {
        Some(Value::Bool(v)) => if v { 100 } else { 10 },
        Some(Value::Number(n)) => n.as_f64().map(|f| f as i64).unwrap_or(10),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "yes" | "on" => 100,
            "false" | "no" | "off" => 0,
            other => other.parse::<f64>().map(|f| f as i64).unwrap_or(10),
        },
        _ => 10,
    };
    pct.clamp(0, 100) as u32
}

impl MangaSettings {
    pub fn load(cfg: &ConfigStore) -> Self {
        let u = |k: &str, d: u64| cfg.get_u64_any(&[k], d);
        let b = |k: &str, d: bool| cfg.get_bool_any(&[k], d);
        let f = |k: &str, d: f64| cfg.get_f64_any(&[k], d) as f32;

        let use_all = b("manga_settings.use_all_iterations", true);
        let all_iter = u("manga_settings.all_iterations", 2) as u32;
        // PySide6: text_bubble_dilation_iterations, else the older bubble_dilation_iterations, else 2
        let text_bubble_iter = cfg.get_u64_any(
            &["manga_settings.text_bubble_dilation_iterations", "manga_settings.bubble_dilation_iterations"],
            2,
        ) as u32;
        let empty_bubble_iter = u("manga_settings.empty_bubble_dilation_iterations", 3) as u32;
        let free_text_iter = u("manga_settings.free_text_dilation_iterations", 0) as u32;

        // PySide6 stores the cleaning choice at the top level (`manga_inpaint_method` /
        // `manga_local_inpaint_model`) and mirrors it under `manga_settings.inpainting`.
        let local_model = cfg
            .get_str("manga_local_inpaint_model")
            .filter(|s| !s.trim().is_empty())
            .or_else(|| cfg.get_str("manga_settings.inpainting.local_method").filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "anime_onnx".into())
            .trim()
            .to_ascii_lowercase();
        let raw_method = cfg
            .get_str("manga_inpaint_method")
            .filter(|s| !s.trim().is_empty())
            .or_else(|| cfg.get_str("manga_settings.inpainting.method").filter(|s| !s.trim().is_empty()))
            .unwrap_or_else(|| "local".into());
        let inpaint_method = normalize_inpaint_method(&raw_method, &local_model);

        // Python's tab: bubble detection runs when the RT-DETR detector is the chosen detector.
        let detector_type = str_or(cfg, "manga_settings.ocr.detector_type", "rtdetr_onnx");
        let auto_max = u("manga_settings.rendering.auto_max_size", 0) as u32;
        let max_font = u("manga_max_font_size", 0) as u32;
        let max_font_size = if max_font > 0 {
            max_font
        } else if auto_max > 0 {
            auto_max
        } else {
            u("manga_settings.font_sizing.max_size", 48) as u32
        };

        MangaSettings {
            target_language: str_or(cfg, "output_language", "English"),
            ocr_provider: cfg
                .get_str("manga_ocr_provider")
                .filter(|s| !s.trim().is_empty())
                .or_else(|| cfg.get_str("ocr_provider").filter(|s| !s.trim().is_empty()))
                .unwrap_or_else(|| "custom-api".into())
                .trim()
                .to_string(),
            ocr_prompt: text_or_default(cfg, "manga_ocr_prompt", DEFAULT_MANGA_OCR_PROMPT),
            full_page_context_prompt: text_or_default(
                cfg,
                "manga_full_page_context_prompt",
                DEFAULT_MANGA_FULL_PAGE_CONTEXT_PROMPT,
            ),
            full_page_context: b("manga_full_page_context", true),
            visual_context: b("manga_visual_context_enabled", true),
            translate_prompt: text_or_default(
                cfg,
                "manga_settings.manual_edit.translate_prompt",
                DEFAULT_MANGA_TRANSLATE_PROMPT,
            ),
            translate_target_language: str_or(
                cfg,
                "manga_settings.manual_edit.translate_target_language",
                "English",
            ),
            translate_this_text_tokens: u("manga_settings.manual_edit.translate_this_text_tokens", 2048)
                .max(64) as u32,
            manga_output_token_limit: i64_or(cfg, "manga_settings.manual_edit.manga_output_token_limit", -1),

            preprocessing_enabled: b("manga_settings.preprocessing.enabled", false),
            enhancement_strength: f("manga_settings.preprocessing.enhancement_strength", 1.5),
            max_image_dimension: u("manga_settings.preprocessing.max_image_dimension", 2000) as u32,
            max_image_pixels: u("manga_settings.preprocessing.max_image_pixels", 2_000_000),
            chunk_height: u("manga_settings.preprocessing.chunk_height", 2000).max(256) as u32,
            chunk_overlap: u("manga_settings.preprocessing.chunk_overlap", 100) as u32,
            inpaint_tiling_enabled: b("manga_settings.preprocessing.inpaint_tiling_enabled", false),
            inpaint_tile_size: u("manga_settings.preprocessing.inpaint_tile_size", 512).max(64) as u32,
            inpaint_tile_overlap: u("manga_settings.preprocessing.inpaint_tile_overlap", 64) as u32,
            compression_enabled: b("manga_settings.compression.enabled", false),
            compression_format: str_or(cfg, "manga_settings.compression.format", "jpeg").to_ascii_lowercase(),
            jpeg_quality: u("manga_settings.compression.jpeg_quality", 85).clamp(1, 100) as u8,
            png_compress_level: u("manga_settings.compression.png_compress_level", 6).min(9) as u8,
            webp_quality: u("manga_settings.compression.webp_quality", 85).clamp(1, 100) as u8,

            bubble_detection_enabled: b("manga_settings.ocr.bubble_detection_enabled", true),
            detector_type,
            rtdetr_onnx_variant: str_or(cfg, "manga_settings.ocr.rtdetr_onnx_variant", "detector.onnx"),
            rtdetr_model_url: str_or(cfg, "manga_settings.ocr.rtdetr_model_url", ""),
            bubble_model_path: str_or(cfg, "manga_settings.ocr.bubble_model_path", ""),
            rtdetr_confidence: f("manga_settings.ocr.rtdetr_confidence", 0.3),
            bubble_confidence: f("manga_settings.ocr.bubble_confidence", 0.3),
            bubble_max_detections: u("manga_settings.ocr.bubble_max_detections", 100).max(1) as u32,
            bubble_max_detections_yolo: cfg.get_u64_any(
                &["manga_settings.ocr.bubble_max_detections_yolo", "manga_settings.ocr.bubble_max_detections"],
                100,
            )
            .max(1) as u32,
            quantize_models: b("manga_settings.advanced.quantize_models", false)
                || b("manga_settings.ocr.quantize_bubble_detector", false),
            detect_empty_bubbles: b("manga_settings.ocr.detect_empty_bubbles", true),
            detect_text_bubbles: b("manga_settings.ocr.detect_text_bubbles", true),
            detect_free_text: b("manga_settings.ocr.detect_free_text", true),
            use_rtdetr_for_ocr_regions: b("manga_settings.ocr.use_rtdetr_for_ocr_regions", true),
            skip_rtdetr_merging: b("manga_settings.ocr.skip_rtdetr_merging", false),
            preserve_empty_blocks: b("manga_settings.ocr.preserve_empty_blocks", false),
            merge_nearby_threshold: u("manga_settings.ocr.merge_nearby_threshold", 20) as u32,
            min_region_size: u("manga_settings.ocr.min_region_size", 50) as u32,
            roi_padding_ratio: f("manga_settings.ocr.roi_padding_ratio", 0.08).clamp(0.0, 0.5),
            roi_min_area_px: u("manga_settings.ocr.roi_min_area_px", 100) as u32,
            roi_min_side_px: u("manga_settings.ocr.roi_min_side_px", 12) as u32,
            roi_max_side: u("manga_settings.ocr.roi_max_side", 0) as u32,
            confidence_threshold: f("manga_settings.ocr.confidence_threshold", 0.0),
            min_text_length: u("manga_settings.ocr.min_text_length", 0) as usize,
            exclude_english_text: b("manga_settings.ocr.exclude_english_text", false),
            english_exclude_threshold: f("manga_settings.ocr.english_exclude_threshold", 0.7),
            english_exclude_min_chars: u("manga_settings.ocr.english_exclude_min_chars", 4) as usize,
            english_exclude_short_tokens: b("manga_settings.ocr.english_exclude_short_tokens", false),
            enable_rotation_correction: b("manga_settings.ocr.enable_rotation_correction", true),
            language_hints: list_or(cfg, "manga_settings.ocr.language_hints", &["ja", "ko", "zh"]),
            ocr_batch_enabled: b("manga_settings.ocr.ocr_batch_enabled", true),
            ocr_batch_size: u("manga_settings.ocr.ocr_batch_size", 8).clamp(1, 64) as usize,
            ocr_max_concurrency: u("manga_settings.ocr.ocr_max_concurrency", 2).clamp(1, 16) as usize,
            ocr_request_delay_ms: u("manga_settings.ocr.ocr_request_delay_ms", 100),
            ocr_max_retries: u("manga_settings.ocr.ocr_max_retries", 0).min(10) as usize,
            ocr_disable_thinking: b("manga_settings.ocr.manga_ocr_disable_thinking", true),
            webtoon_mode: str_or(cfg, "manga_settings.advanced.webtoon_mode", "auto").to_ascii_lowercase(),
            parallel_processing: b("manga_settings.advanced.parallel_processing", true),
            max_workers: u("manga_settings.advanced.max_workers", 2).clamp(1, 16) as usize,
            parallel_panel_translation: b("manga_settings.advanced.parallel_panel_translation", false),
            panel_max_workers: u("manga_settings.advanced.panel_max_workers", 2).clamp(1, 16) as usize,
            hd_strategy: str_or(cfg, "manga_settings.advanced.hd_strategy", "resize").to_ascii_lowercase(),
            hd_strategy_resize_limit: u("manga_settings.advanced.hd_strategy_resize_limit", 1536) as u32,
            hd_strategy_crop_margin: u("manga_settings.advanced.hd_strategy_crop_margin", 16) as u32,
            hd_strategy_crop_trigger_size: u("manga_settings.advanced.hd_strategy_crop_trigger_size", 1024) as u32,

            skip_inpainting: b("manga_skip_inpainting", false),
            inpaint_method,
            local_inpaint_model_path: user_inpaint_path(cfg, &local_model),
            local_inpaint_method: local_model,
            rapidocr_language: str_or(cfg, "rapidocr_language", "auto").trim().to_ascii_lowercase(),
            use_custom_image_edit_endpoint: b("use_custom_image_edit_endpoint", false),
            custom_image_edit_endpoint: str_or(cfg, "custom_image_edit_endpoint", "").trim().to_string(),
            custom_image_edit_model: str_or(cfg, "custom_image_edit_model", "").trim().to_string(),
            custom_image_edit_system_prompt: {
                let p = text_or_default(cfg, "custom_image_edit_system_prompt", "");
                if p.trim().is_empty() { text_or_default(cfg, "custom_image_edit_prompt", DEFAULT_IMAGE_EDIT_PROMPT) } else { p }
            },
            custom_image_edit_user_prompt: str_or(cfg, "custom_image_edit_user_prompt", ""),
            custom_image_edit_model_path: str_or(cfg, "manga_custom-image-edit_model_path", "").trim().to_string(),
            custom_image_edit_full_page_output: full_page_output(cfg),
            image_output_resolution: {
                let r = str_or(cfg, "image_output_resolution", "1K").trim().to_ascii_uppercase();
                if matches!(r.as_str(), "1K" | "2K" | "4K") { r } else { "1K".into() }
            },
            disable_inpaint_performance_mode: b("manga_disable_inpaint_performance_mode", false),
            cloud_inpaint_model: str_or(cfg, "manga_settings.cloud_inpaint_model", "ideogram-v2").trim().to_ascii_lowercase(),
            cloud_custom_version: str_or(cfg, "manga_settings.cloud_custom_version", "").trim().to_string(),
            cloud_inpaint_prompt: text_or_default(cfg, "manga_settings.cloud_inpaint_prompt", "clean background, smooth surface"),
            cloud_negative_prompt: text_or_default(cfg, "manga_settings.cloud_negative_prompt", "text, writing, letters"),
            cloud_inference_steps: u("manga_settings.cloud_inference_steps", 20).clamp(1, 150) as u32,
            cloud_timeout_secs: u("manga_settings.cloud_timeout", 60).clamp(5, 3600),
            inpaint_dilation: u("manga_inpaint_dilation", 15) as u32,
            inpaint_passes: u("manga_inpaint_passes", 2).clamp(1, 4) as u32,
            mask_dilation: u("manga_settings.mask_dilation", 0) as u32,
            dilation_kernel_size: u("manga_settings.dilation_kernel_size", 5).clamp(1, 31) as u32,
            use_all_iterations: use_all,
            all_iterations: all_iter,
            text_bubble_dilation_iterations: text_bubble_iter,
            empty_bubble_dilation_iterations: empty_bubble_iter,
            free_text_dilation_iterations: free_text_iter,

            font_path: str_or(cfg, "manga_font_path", ""),
            font_style: str_or(cfg, "manga_font_style", "Default"),
            font_size: u("manga_font_size", 0) as u32,
            font_size_mode: str_or(cfg, "manga_font_size_mode", "fixed").to_ascii_lowercase(),
            font_size_multiplier: f("manga_font_size_multiplier", 1.0).clamp(0.2, 5.0),
            fixed_font_size: u("manga_settings.rendering.fixed_font_size", 0) as u32,
            auto_min_size: u("manga_settings.rendering.auto_min_size", 8).max(4) as u32,
            auto_max_size: auto_max,
            auto_fit_style: str_or(cfg, "manga_settings.rendering.auto_fit_style", "compact")
                .to_ascii_lowercase(),
            max_font_size,
            font_algorithm: str_or(cfg, "manga_settings.font_sizing.algorithm", "smart").to_ascii_lowercase(),
            prefer_larger: b("manga_settings.font_sizing.prefer_larger", true),
            max_lines: u("manga_settings.font_sizing.max_lines", 10).max(1) as u32,
            line_spacing: f("manga_settings.font_sizing.line_spacing", 1.3).clamp(0.8, 3.0),
            bubble_size_factor: b("manga_settings.font_sizing.bubble_size_factor", true),
            force_caps: b("manga_force_caps_lock", true),
            constrain_to_bubble: b("manga_constrain_to_bubble", true),
            strict_wrapping: b("manga_strict_text_wrapping", true),
            text_color: rgb_or(cfg, "manga_text_color", [102, 0, 0]),
            shadow_enabled: b("manga_shadow_enabled", true),
            shadow_color: rgb_or(cfg, "manga_shadow_color", [255, 255, 255]),
            shadow_offset_x: i64_or(cfg, "manga_shadow_offset_x", 2) as i32,
            shadow_offset_y: i64_or(cfg, "manga_shadow_offset_y", 2) as i32,
            shadow_blur: u("manga_shadow_blur", 0) as u32,
            bg_opacity: u("manga_bg_opacity", 0).min(255) as u8,
            free_text_only_bg_opacity: b("manga_free_text_only_bg_opacity", false),
            bg_style: str_or(cfg, "manga_bg_style", "circle").to_ascii_lowercase(),
            bg_reduction: f("manga_bg_reduction", 1.0).clamp(0.1, 2.0),
            create_subfolder: b("manga_create_subfolder", true),

            cloud_ocr_confidence: f("manga_settings.ocr.cloud_ocr_confidence", 0.0),
            azure_merge_multiplier: f("manga_settings.ocr.azure_merge_multiplier", 3.0),
            enable_fallback_ocr: b("manga_settings.ocr.enable_fallback_ocr", false),
            roi_locality_enabled: b("manga_settings.ocr.roi_locality_enabled", false),
            rtdetr_max_concurrency: u("manga_settings.ocr.rtdetr_max_concurrency", 12).clamp(1, 64) as usize,
            custom_model_path: cfg.get_str("manga_settings.ocr.custom_model_path").map(|p| p.trim().to_string()),
            tiling_enabled: b("manga_settings.tiling.enabled", false),
            tile_size: u("manga_settings.tiling.tile_size", 512).max(64) as u32,
            tile_overlap: u("manga_settings.tiling.tile_overlap", 64) as u32,
            auto_detect_quality: b("manga_settings.preprocessing.auto_detect_quality", true),
            sharpness_threshold: f("manga_settings.preprocessing.sharpness_threshold", 0.3),
            contrast_threshold: f("manga_settings.preprocessing.contrast_threshold", 0.4),
            debug_mode: b("manga_settings.advanced.debug_mode", false),
            concise_logs: b("manga_settings.advanced.concise_logs", true),
            save_intermediate: b("manga_settings.advanced.save_intermediate", false),
            format_detection: b("manga_settings.advanced.format_detection", true),
            panel_start_stagger_ms: u("manga_settings.advanced.panel_start_stagger_ms", 30).min(60_000),
            render_parallel: b("manga_settings.advanced.render_parallel", true),
            auto_iterations: b("manga_settings.auto_iterations", true),
            ram_cap_enabled: b("manga_settings.advanced.ram_cap_enabled", false),
            ram_cap_mb: u("manga_settings.advanced.ram_cap_mb", 4096),
            ram_cap_mode: str_or(cfg, "manga_settings.advanced.ram_cap_mode", "soft").trim().to_ascii_lowercase(),
            ram_gate_timeout_sec: cfg.get_f64_any(&["manga_settings.advanced.ram_gate_timeout_sec"], 15.0),
            ram_min_floor_over_baseline_mb: u("manga_settings.advanced.ram_min_floor_over_baseline_mb", 256),
            auto_cleanup_models: b("manga_settings.advanced.auto_cleanup_models", false),
            unload_models_after_translation: b("manga_settings.advanced.unload_models_after_translation", false),
            preload_local_inpainting_for_panels: b("manga_settings.advanced.preload_local_inpainting_for_panels", true),
        }
    }

    /// The detector file of the `custom` detector type: `ocr.custom_model_path` when saved, else the
    /// bubble model path (`settings.get('custom_model_path', model_path)` in `_load_bubble_detector`).
    pub fn custom_detector_path(&self) -> &str {
        match &self.custom_model_path {
            Some(p) => p.as_str(),
            None => self.bubble_model_path.trim(),
        }
    }

    /// True for the cloud OCR providers (Google Cloud Vision, Azure, Azure Document Intelligence).
    pub fn cloud_ocr(&self) -> bool {
        matches!(
            self.ocr_provider.to_ascii_lowercase().as_str(),
            "google" | "azure" | "azure-document-intelligence"
        )
    }

    /// The mask dilation iterations for one detected class (`0` empty bubble, `1` text bubble, `2` free text),
    /// as Python's `use_all_iterations` master switch and per-class values decide.
    pub fn dilation_iterations_for(&self, class_id: u8) -> u32 {
        if self.use_all_iterations {
            return self.all_iterations;
        }
        match class_id {
            0 => self.empty_bubble_dilation_iterations,
            1 => self.text_bubble_dilation_iterations,
            _ => self.free_text_dilation_iterations,
        }
    }

    /// Token limit for page requests: `manga_output_token_limit` when positive, else the main limit.
    pub fn output_token_limit(&self, cfg: &ConfigStore) -> Option<u32> {
        if self.manga_output_token_limit > 0 {
            return Some(self.manga_output_token_limit as u32);
        }
        Some(crate::tsettings::max_output_tokens(cfg))
    }

    /// `process_image`'s format step: Format Detection (or Webtoon Mode `enabled`) names the page
    /// format; `None` when neither is on.
    pub fn page_format(&self, width: u32, height: u32) -> Option<&'static str> {
        if !self.format_detection && self.webtoon_chunk_mode() != "enabled" {
            return None;
        }
        let (w, h) = (width.max(1) as f32, height as f32);
        Some(if h / w > 3.0 {
            "webtoon"
        } else if w > h * 1.3 {
            "spread"
        } else {
            "single_page"
        })
    }

    /// `_normalize_webtoon_mode`: `enabled`, `disabled` or `auto`.
    fn webtoon_chunk_mode(&self) -> &'static str {
        match self.webtoon_mode.as_str() {
            "enabled" | "true" | "on" | "webtoon" | "always" | "1" => "enabled",
            "disabled" | "false" | "off" | "never" | "manga" | "0" => "disabled",
            _ => "auto",
        }
    }

    /// Whether the page is processed in `chunk_height` slices: Webtoon Mode `enabled` chunks any page
    /// taller than one chunk, `auto` a page Format Detection finds to be a webtoon strip (taller than 3x
    /// its width), `disabled` never.
    pub fn chunk_page(&self, width: u32, height: u32) -> bool {
        match self.webtoon_chunk_mode() {
            "enabled" => height > self.chunk_height,
            "auto" => self.page_format(width, height) == Some("webtoon"),
            _ => false,
        }
    }

    /// Reading order for a page of this shape: `webtoon` reads top to bottom, `manga` right to left.
    pub fn is_webtoon(&self, width: u32, height: u32) -> bool {
        match self.webtoon_mode.as_str() {
            "webtoon" | "true" | "on" | "always" => true,
            "off" | "manga" | "false" | "never" => false,
            _ => height as f32 > width as f32 * 2.5,
        }
    }
}

/// The Python-only manga settings the user changed from their default, as `key = value` lines, so the
/// job log can tell what has no effect in Glossarion Rust.
pub fn changed_python_only_settings(cfg: &ConfigStore) -> Vec<String> {
    let mut out = Vec::new();
    for key in PYTHON_ONLY_KEYS {
        if let Ok(Some(v)) = cfg.get(key) {
            out.push(format!("{key} = {v}"));
        }
    }
    out
}

/// `{language}` substitution for the manual edit translate prompt.
pub fn format_translate_prompt(template: &str, language: &str) -> String {
    template.replace("{language}", language)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_prompts_match_python_wording() {
        assert!(DEFAULT_MANGA_OCR_PROMPT.starts_with("YOU ARE A TEXT EXTRACTION MACHINE."));
        assert!(DEFAULT_MANGA_OCR_PROMPT.contains("OUTPUT EXACTLY [AI RESPONSE UNAVAILABLE]"));
        assert!(DEFAULT_MANGA_OCR_PROMPT.ends_with("Output: [AI RESPONSE UNAVAILABLE]"));
        assert!(DEFAULT_MANGA_FULL_PAGE_CONTEXT_PROMPT.starts_with("You will receive multiple text segments"));
        assert!(DEFAULT_MANGA_FULL_PAGE_CONTEXT_PROMPT.contains("\"[0] こんにちは\": \"Hello\""));
        assert!(DEFAULT_MANGA_FULL_PAGE_CONTEXT_PROMPT.ends_with("exactly as shown in the input!"));
    }

    #[test]
    fn translate_prompt_fills_language() {
        assert_eq!(
            format_translate_prompt(DEFAULT_MANGA_TRANSLATE_PROMPT, "French"),
            "output only the French translation of this text:"
        );
    }

    #[test]
    fn python_only_keys_are_manga_settings() {
        assert!(PYTHON_ONLY_KEYS.iter().all(|k| k.starts_with("manga_settings.")));
        // the YOLO detector reads these in Glossarion Rust too
        assert!(!PYTHON_ONLY_KEYS.contains(&"manga_settings.advanced.quantize_models"));
        assert!(!PYTHON_ONLY_KEYS.contains(&"manga_settings.ocr.bubble_max_detections_yolo"));
    }

    #[test]
    fn yolo_settings_read_like_pyside6() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::new(glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap());
        let s = MangaSettings::load(&cfg);
        assert_eq!((s.bubble_max_detections, s.bubble_max_detections_yolo), (100, 100));
        assert!(!s.quantize_models);
        let mut m = serde_json::Map::new();
        // max_det_yolo falls back to bubble_max_detections; quantize_bubble_detector also halves YOLO
        m.insert("manga_settings.ocr.bubble_max_detections".into(), serde_json::Value::from(40));
        m.insert("manga_settings.ocr.quantize_bubble_detector".into(), serde_json::Value::Bool(true));
        cfg.patch(&m).unwrap();
        let s = MangaSettings::load(&cfg);
        assert_eq!((s.bubble_max_detections, s.bubble_max_detections_yolo), (40, 40));
        assert!(s.quantize_models);
        m.clear();
        m.insert("manga_settings.ocr.bubble_max_detections_yolo".into(), serde_json::Value::from(500));
        cfg.patch(&m).unwrap();
        assert_eq!(MangaSettings::load(&cfg).bubble_max_detections_yolo, 500);
    }

    #[test]
    fn pipeline_settings_default_like_pyside6() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::new(glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap());
        let s = MangaSettings::load(&cfg);
        assert_eq!(s.cloud_ocr_confidence, 0.0);
        assert_eq!(s.azure_merge_multiplier, 3.0);
        assert!(!s.enable_fallback_ocr && !s.roi_locality_enabled);
        assert_eq!(s.rtdetr_max_concurrency, 12);
        assert!(!s.tiling_enabled);
        assert_eq!((s.tile_size, s.tile_overlap), (512, 64));
        assert!(s.auto_detect_quality && s.concise_logs && s.format_detection && s.render_parallel && s.auto_iterations);
        assert!(!s.debug_mode && !s.save_intermediate);
        assert_eq!(s.panel_start_stagger_ms, 30);
        assert_eq!((s.ram_cap_mb, s.ram_cap_mode.as_str(), s.ram_min_floor_over_baseline_mb), (4096, "soft", 256));
        assert_eq!(s.ram_gate_timeout_sec, 15.0);
        assert!(s.preload_local_inpainting_for_panels && !s.unload_models_after_translation && !s.auto_cleanup_models);
        // custom detector: ocr.custom_model_path, else the bubble model path
        assert_eq!(s.custom_detector_path(), "");
        let mut m = serde_json::Map::new();
        m.insert("manga_settings.ocr.bubble_model_path".into(), Value::String("/m/bubbles.onnx".into()));
        cfg.patch(&m).unwrap();
        assert_eq!(MangaSettings::load(&cfg).custom_detector_path(), "/m/bubbles.onnx");
        m.insert("manga_settings.ocr.custom_model_path".into(), Value::String("/m/custom.onnx".into()));
        m.insert("manga_settings.bubble_dilation_iterations".into(), serde_json::json!(5));
        cfg.patch(&m).unwrap();
        let s = MangaSettings::load(&cfg);
        assert_eq!(s.custom_detector_path(), "/m/custom.onnx");
        assert_eq!(s.text_bubble_dilation_iterations, 5);
    }

    #[test]
    fn format_detection_decides_chunked_pages() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::new(glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap());
        let s = MangaSettings::load(&cfg);
        assert_eq!(s.page_format(800, 4000), Some("webtoon"));
        assert_eq!(s.page_format(2000, 1200), Some("spread"));
        assert_eq!(s.page_format(800, 1200), Some("single_page"));
        assert!(s.chunk_page(800, 4000));
        assert!(!s.chunk_page(800, 2000));
        let mut m = serde_json::Map::new();
        m.insert("manga_settings.advanced.format_detection".into(), Value::Bool(false));
        cfg.patch(&m).unwrap();
        let s = MangaSettings::load(&cfg);
        assert_eq!(s.page_format(800, 4000), None);
        assert!(!s.chunk_page(800, 4000));
        m.insert("manga_settings.advanced.webtoon_mode".into(), Value::String("enabled".into()));
        cfg.patch(&m).unwrap();
        let s = MangaSettings::load(&cfg);
        assert!(s.chunk_page(800, s.chunk_height + 1));
        assert!(s.page_format(800, 1200).is_some());
    }

    #[test]
    fn image_edit_settings_read_like_pyside6() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::new(glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap());
        let s = MangaSettings::load(&cfg);
        assert_eq!(s.custom_image_edit_full_page_output, 10);
        assert_eq!(s.image_output_resolution, "1K");
        assert!(!s.disable_inpaint_performance_mode);
        let mut m = serde_json::Map::new();
        m.insert("custom_image_edit_full_page_output".into(), Value::Bool(true));
        m.insert("image_output_resolution".into(), Value::String("4k".into()));
        m.insert("manga_disable_inpaint_performance_mode".into(), Value::Bool(true));
        m.insert("manga_custom-image-edit_model_path".into(), Value::String(" http://localhost:8000/v1 ".into()));
        cfg.patch(&m).unwrap();
        let s = MangaSettings::load(&cfg);
        assert_eq!(s.custom_image_edit_full_page_output, 100);
        assert_eq!(s.image_output_resolution, "4K");
        assert!(s.disable_inpaint_performance_mode);
        assert_eq!(s.custom_image_edit_model_path, "http://localhost:8000/v1");
        m.clear();
        m.insert("custom_image_edit_full_page_output".into(), Value::from(250));
        cfg.patch(&m).unwrap();
        assert_eq!(full_page_output(&cfg), 100);
    }
}
