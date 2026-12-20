//! Which local models the chosen manga settings use, and the option lists of the Manga Studio's
//! "Manga Options" panel with what each choice needs (or why it is not available in Glossarion Rust).
//!
//! The values are PySide6's: `manga_settings.ocr.detector_type` / `rtdetr_onnx_variant`,
//! `manga_ocr_provider` (+ `rapidocr_language`), `manga_inpaint_method` / `manga_local_inpaint_model`
//! and `manga_settings.cloud_inpaint_model`. Nothing here downloads; `manga_deps` downloads exactly
//! [`required_models`] after the user agrees.

use crate::manga::{model_download_bytes, model_spec};
use crate::manga_settings::MangaSettings;
use glossarion_core::config::ConfigStore;
use serde::Serialize;
use serde_json::{Map, Value};
use std::path::Path;

/// The RT-DETR ONNX exports PySide6 offers (`rtdetr_onnx_variant` value -> catalog id).
pub const RTDETR_VARIANTS: &[(&str, &str)] = &[
    ("detector.onnx", "rtdetr"),
    ("detector_int8.onnx", "rtdetr_int8"),
    ("detector-v4-s_int8.onnx", "rtdetr_v4_s_int8"),
];

/// The catalog id of an `rtdetr_onnx_variant` value. Like PySide6's bubble detector, an unknown file
/// name falls back to the full `detector.onnx`.
pub fn detector_model_for_variant(variant: &str) -> &'static str {
    let name = variant.trim().rsplit(['/', '\\']).next().unwrap_or("").to_ascii_lowercase();
    RTDETR_VARIANTS
        .iter()
        .find(|(v, _)| *v == name)
        .map(|(_, id)| *id)
        .unwrap_or("rtdetr")
}

/// The catalog model a local inpainting model value runs. PySide6's PyTorch JIT models (`aot`,
/// `lama`, `anime`) run their ONNX export here; models with no ONNX export return `None`.
pub fn inpaint_model_for(local_model: &str) -> Option<&'static str> {
    match local_model.trim().to_ascii_lowercase().as_str() {
        "aot" | "aot_onnx" => Some("aot_onnx"),
        "lama" | "lama_onnx" | "lama_official" | "carve" => Some("lama_onnx"),
        "anime" | "anime_onnx" | "manga" | "" => Some("anime_onnx"),
        _ => None,
    }
}

/// The RapidOCR model sets a run loads (`manga_models.rapidocr_model_sets`): `manga` / `korean` as
/// picked; none for `builtin` (the models the rapidocr Python package ships, see
/// [`rapidocr_models`]); for `auto` the OCR language hints decide (Korean only -> korean, ja/zh
/// only -> manga, both -> manga with the Korean reader for the lines it reads better).
pub fn rapidocr_sets(language: &str, hints: &[String]) -> Vec<&'static str> {
    match language.trim().to_ascii_lowercase().as_str() {
        "manga" => return vec!["manga"],
        "korean" => return vec!["korean"],
        "builtin" => return Vec::new(),
        _ => {}
    }
    let hints: Vec<String> = hints.iter().map(|h| h.trim().to_ascii_lowercase().chars().take(2).collect()).collect();
    let korean = hints.iter().any(|h| h == "ko");
    let other = hints.iter().any(|h| h != "ko") || !korean;
    let mut out = Vec::new();
    if other {
        out.push("manga");
    }
    if korean {
        out.push("korean");
    }
    out
}

/// Catalog ids of the RapidOCR models for the settings (detector first, then the readers). With no
/// model set (`builtin`) it is the package's own PP-OCRv4 models (detector, reader, classifier).
pub fn rapidocr_models(s: &MangaSettings) -> Vec<&'static str> {
    let sets = rapidocr_sets(&s.rapidocr_language, &s.language_hints);
    if sets.is_empty() {
        return vec!["ppocr_builtin"];
    }
    let mut out = vec!["ppocr_manga_det"];
    for set in sets {
        out.push(if set == "korean" { "ppocr_korean_rec" } else { "ppocr_manga_rec" });
    }
    out
}

/// PySide6's YOLOv8 detectors (`manga_settings_dialog.detector_models`): the `bubble_model_path` value
/// (Hugging Face repo), the catalog id of its TorchScript export and the dialog's label.
pub const YOLO_MODELS: &[(&str, &str, &str)] = &[
    ("ogkalu/comic-speech-bubble-detector-yolov8m", "yolo_speech", "YOLOv8 Speech"),
    ("ogkalu/comic-text-segmenter-yolov8m", "yolo_text", "YOLOv8 Text"),
    ("ogkalu/manga-text-detector-yolov8s", "yolo_manga", "YOLOv8 Manga"),
];

/// The YOLOv8 export a `bubble_model_path` selects: the repo id, or the local file PySide6's Download
/// button makes (`models/comic-speech-bubble-detector.pt` ...). Anything else reads as YOLOv8 Speech,
/// the model PySide6's dialog shows for the `yolo` detector type.
pub fn yolo_model_for_path(path: &str) -> &'static str {
    let p = path.trim().to_ascii_lowercase().replace('\\', "/");
    for (repo, id, _) in YOLO_MODELS {
        let name = repo.rsplit('/').next().unwrap_or(repo);
        // the repo name, or the .pt name (the repo name without its -yolov8m / -yolov8s suffix)
        let stem = name.rsplit_once("-yolov8").map(|(s, _)| s).unwrap_or(name);
        if p.contains(name) || p.rsplit('/').next().is_some_and(|f| f.starts_with(stem)) {
            return id;
        }
    }
    "yolo_speech"
}

/// True when the settings run a YOLOv8 detector (PySide6's `yolo` detector type).
pub fn uses_yolo(s: &MangaSettings) -> bool {
    s.bubble_detection_enabled && s.detector_type.trim().eq_ignore_ascii_case("yolo")
}

/// True when a catalog model runs on the TorchScript runner instead of ONNX Runtime.
pub fn is_torchscript_model(id: &str) -> bool {
    model_spec(id).is_some_and(|s| s.files.iter().any(|f| f.filename.ends_with(".torchscript")))
}

/// The detector model the settings use: `None` with bubble detection off or a custom model file; an
/// RT-DETR ONNX export or a YOLOv8 TorchScript export.
pub fn detector_model(s: &MangaSettings) -> Option<&'static str> {
    if !s.bubble_detection_enabled {
        return None;
    }
    match s.detector_type.trim().to_ascii_lowercase().as_str() {
        "rtdetr_onnx" | "rtdetr" | "" => Some(detector_model_for_variant(&s.rtdetr_onnx_variant)),
        "yolo" => Some(yolo_model_for_path(&s.bubble_model_path)),
        _ => None,
    }
}

/// True when the settings point at the user's own detector file.
pub fn custom_detector(s: &MangaSettings) -> bool {
    s.bubble_detection_enabled
        && s.detector_type.trim().eq_ignore_ascii_case("custom")
        && !s.custom_detector_path().is_empty()
}

/// The OCR models of the chosen provider (none for the cloud and vision-model providers).
pub fn ocr_models(s: &MangaSettings) -> Vec<&'static str> {
    match s.ocr_provider.trim().to_ascii_lowercase().as_str() {
        "manga-ocr" => vec!["manga_ocr_onnx"],
        "hayai-ocr" => vec!["hayai_ocr"],
        "qota-ocr" => vec!["ppocr_manga_det", "qota_ocr"],
        "ppocrv5-korean" => vec!["ppocr_manga_det", "ppocr_korean_rec"],
        "paddleocr-vl" => vec![crate::manga_ocr_vl::MODEL_ID],
        "rapidocr" => rapidocr_models(s),
        "doctr" => vec!["doctr_onnx"],
        _ => Vec::new(),
    }
}

/// True when the OCR provider is PaddleOCR-VL (its GGUF files run on a downloaded llama.cpp server).
pub fn uses_paddleocr_vl(s: &MangaSettings) -> bool {
    s.ocr_provider.trim().eq_ignore_ascii_case("paddleocr-vl")
}

/// True when the cleaning step runs a local inpainting model.
pub fn uses_local_inpainting(s: &MangaSettings) -> bool {
    !s.skip_inpainting && matches!(s.inpaint_method.as_str(), "local" | "hybrid")
}

/// The local inpainting models with no built-in ONNX model here: PySide6 loads the file the user
/// picked for them (`manga_{method}_model_path`, the Browse button of the Manga panel) and runs an
/// `.onnx` file as a LaMa-style inpainter; its own MAT checkpoint and any `.pt` / `.ckpt` /
/// `.safetensors` file need PyTorch.
pub const USER_FILE_INPAINT_METHODS: &[&str] = &["mat", "ollama", "sd_local"];

/// The config key of a user-file inpainting method's model file (`manga_{method}_model_path`).
pub fn user_inpaint_path_key(method: &str) -> String {
    format!("manga_{}_model_path", method.trim().to_ascii_lowercase())
}

/// The user's own model file the settings run for cleaning (`mat`, `ollama` or `sd_local` with a
/// model file set), else `None`.
pub fn user_inpaint_model(s: &MangaSettings) -> Option<&str> {
    if !uses_local_inpainting(s) {
        return None;
    }
    let method = s.local_inpaint_method.trim().to_ascii_lowercase();
    if !USER_FILE_INPAINT_METHODS.contains(&method.as_str()) {
        return None;
    }
    let path = s.local_inpaint_model_path.trim();
    (!path.is_empty()).then_some(path)
}

/// Why a local inpainting method has no model to run here (for the job log).
pub fn local_inpaint_reason(method: &str) -> &'static str {
    match method.trim().to_ascii_lowercase().as_str() {
        "mat" => MAT_REASON,
        "ollama" => OLLAMA_REASON,
        "sd_local" => SD_REASON,
        _ => "it has no ONNX model in Glossarion Rust",
    }
}

/// The local inpainting model the settings use (`None` when cleaning is skipped or runs through an
/// image edit model / Replicate).
pub fn inpaint_model(s: &MangaSettings) -> Option<&'static str> {
    if !uses_local_inpainting(s) {
        return None;
    }
    inpaint_model_for(&s.local_inpaint_method)
}

/// Every local model the settings use, in pipeline order, without duplicates.
pub fn required_models(s: &MangaSettings) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    let mut push = |id: &'static str| {
        if !out.contains(&id) {
            out.push(id);
        }
    };
    if let Some(d) = detector_model(s) {
        push(d);
    }
    for m in ocr_models(s) {
        push(m);
    }
    if let Some(i) = inpaint_model(s) {
        push(i);
    }
    out
}

/// True when a catalog model runs on ONNX Runtime (not the TorchScript exports or PaddleOCR-VL's GGUF).
pub fn is_onnx_model(id: &str) -> bool {
    model_spec(id).is_some_and(|s| s.files.iter().any(|f| f.filename.ends_with(".onnx")))
}

/// True when the settings need ONNX Runtime (a local ONNX model or the user's own detector or
/// inpainting model file).
pub fn needs_runtime(s: &MangaSettings) -> bool {
    required_models(s).iter().any(|id| is_onnx_model(id))
        || custom_detector(s)
        || user_inpaint_model(s).is_some()
}

/// True when the settings need the TorchScript runner (libtorch + its shim): a YOLOv8 detector.
pub fn needs_torch(s: &MangaSettings) -> bool {
    uses_yolo(s)
}

// ---------------------------------------------------------------------------------------------
// The options panel
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct OptionChoice {
    pub value: String,
    pub label: String,
    pub available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub models: Vec<String>,
    /// Bytes still to download for this choice's models (0 when installed or none needed).
    pub download_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

fn choice(data_dir: &Path, value: &str, label: &str, models: &[&str], description: Option<&str>) -> OptionChoice {
    OptionChoice {
        value: value.into(),
        label: label.into(),
        available: true,
        reason: None,
        models: models.iter().map(|m| m.to_string()).collect(),
        download_bytes: models.iter().map(|m| model_download_bytes(data_dir, m)).sum(),
        description: description.map(String::from),
    }
}

fn unavailable(value: &str, label: &str, reason: &str) -> OptionChoice {
    OptionChoice {
        value: value.into(),
        label: label.into(),
        available: false,
        reason: Some(reason.into()),
        models: Vec::new(),
        download_bytes: 0,
        description: None,
    }
}

fn mb(id: &str) -> String {
    let bytes = model_spec(id).map(|s| s.total_bytes()).unwrap_or(0);
    let mb = bytes as f64 / (1024.0 * 1024.0);
    if mb >= 100.0 {
        format!("{mb:.0} MB")
    } else {
        format!("{mb:.1} MB")
    }
}

/// Why an option is not available in Glossarion Rust (also in rust/KNOWN_GAPS.md). YOLOv8 runs on the
/// TorchScript runner once the PyTorch download is installed; the others need Python model code.
pub const YOLO_REASON: &str = "Needs the PyTorch (libtorch) download: get it under Optional downloads > PyTorch, then pick a YOLOv8 model here (its TorchScript export downloads with Download dependencies).";
pub const QWEN2VL_REASON: &str = "PySide6 runs Qwen2-VL on PyTorch (transformers). Its ONNX export (onnx-community/Qwen2-VL-2B-Instruct, 1.9 GB quantized) needs a vision encoder, M-RoPE decoder and Qwen tokenizer pipeline that is not ported here. Use custom-api with a Qwen-VL model (for example through Ollama) instead.";
pub const EASYOCR_REASON: &str = "PySide6 runs EasyOCR on PyTorch. The only ONNX exports (itext-EasyOCR on Hugging Face) were checked against EasyOCR's own weights: the CRAFT detector matches, but the japanese_g2 / korean_g2 readers give different scores (about 2% of the steps decode differently), and EasyOCR's box grouping and reader pipeline is not ported.";
/// mat / ollama / sd_local with no model file: what PySide6 would run instead and why it cannot here.
pub const MAT_REASON: &str = "MAT's own checkpoint (Acly/MAT safetensors) runs on PyTorch with Python model code and has no ONNX export; pick your own .onnx inpainting model file for mat.";
pub const SD_REASON: &str = "PySide6 has no built-in model for sd_local: it loads the file you pick. Pick an .onnx inpainting model file (.ckpt / .safetensors files need PyTorch).";
pub const OLLAMA_REASON: &str = "PySide6 has no built-in model for ollama (Ollama has no image output API): it loads the file you pick. Pick an .onnx inpainting model file (.pt / .safetensors files need PyTorch).";

/// The config keys the options panel edits, reported back as `values`.
pub const OPTION_KEYS: &[&str] = &[
    "manga_settings.ocr.bubble_detection_enabled",
    "manga_settings.ocr.detector_type",
    "manga_settings.ocr.rtdetr_onnx_variant",
    "manga_settings.ocr.bubble_model_path",
    "manga_ocr_provider",
    "rapidocr_language",
    "google_vision_credentials",
    "azure_vision_key",
    "azure_vision_endpoint",
    "azure_document_intelligence_key",
    "azure_document_intelligence_endpoint",
    "manga_skip_inpainting",
    "manga_inpaint_method",
    "manga_local_inpaint_model",
    "manga_mat_model_path",
    "manga_ollama_model_path",
    "manga_sd_local_model_path",
    "use_custom_image_edit_endpoint",
    "custom_image_edit_endpoint",
    "custom_image_edit_model",
    "custom_image_edit_system_prompt",
    "replicate_api_key",
    "manga_settings.cloud_inpaint_model",
    "manga_settings.cloud_custom_version",
    "manga_settings.cloud_inpaint_prompt",
    "manga_settings.cloud_timeout",
];

const SECRET_KEYS: &[&str] = &["azure_vision_key", "azure_document_intelligence_key", "replicate_api_key"];

fn mask_secret(v: &str) -> String {
    if v.is_empty() {
        return String::new();
    }
    let tail: String = v.chars().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect();
    format!("••••{tail}")
}

/// The effective value of every option key (the loaded settings, so defaults show too).
pub fn option_values(cfg: &ConfigStore, s: &MangaSettings) -> Map<String, Value> {
    let mut m = Map::new();
    let mut put = |k: &str, v: Value| {
        m.insert(k.to_string(), v);
    };
    put("manga_settings.ocr.bubble_detection_enabled", Value::Bool(s.bubble_detection_enabled));
    put("manga_settings.ocr.detector_type", Value::String(s.detector_type.clone()));
    put("manga_settings.ocr.rtdetr_onnx_variant", Value::String(s.rtdetr_onnx_variant.clone()));
    put("manga_settings.ocr.bubble_model_path", Value::String(s.bubble_model_path.clone()));
    put("manga_ocr_provider", Value::String(s.ocr_provider.clone()));
    put("rapidocr_language", Value::String(s.rapidocr_language.clone()));
    put("manga_skip_inpainting", Value::Bool(s.skip_inpainting));
    put("manga_inpaint_method", Value::String(s.inpaint_method.clone()));
    put("manga_local_inpaint_model", Value::String(s.local_inpaint_method.clone()));
    put("use_custom_image_edit_endpoint", Value::Bool(s.use_custom_image_edit_endpoint));
    put("custom_image_edit_endpoint", Value::String(s.custom_image_edit_endpoint.clone()));
    put("custom_image_edit_model", Value::String(s.custom_image_edit_model.clone()));
    put("custom_image_edit_system_prompt", Value::String(s.custom_image_edit_system_prompt.clone()));
    put("manga_settings.cloud_inpaint_model", Value::String(s.cloud_inpaint_model.clone()));
    put("manga_settings.cloud_custom_version", Value::String(s.cloud_custom_version.clone()));
    put("manga_settings.cloud_inpaint_prompt", Value::String(s.cloud_inpaint_prompt.clone()));
    put("manga_settings.cloud_timeout", Value::from(s.cloud_timeout_secs));
    for k in ["google_vision_credentials", "azure_vision_endpoint", "azure_document_intelligence_endpoint"] {
        put(k, Value::String(cfg.get_str(k).unwrap_or_default()));
    }
    for method in USER_FILE_INPAINT_METHODS {
        let key = user_inpaint_path_key(method);
        put(&key, Value::String(crate::manga_settings::user_inpaint_path(cfg, method)));
    }
    for k in SECRET_KEYS {
        put(k, Value::String(mask_secret(&cfg.get_str(k).unwrap_or_default())));
    }
    m
}

#[derive(Debug, Clone, Serialize)]
pub struct OptionsView {
    pub detector_types: Vec<OptionChoice>,
    pub rtdetr_variants: Vec<OptionChoice>,
    /// PySide6's YOLOv8 models (values: the `bubble_model_path` repo ids).
    pub yolo_models: Vec<OptionChoice>,
    /// The YOLOv8 model `bubble_model_path` selects (a `yolo_models` value).
    pub yolo_model: String,
    pub ocr_providers: Vec<OptionChoice>,
    pub rapidocr_languages: Vec<OptionChoice>,
    pub inpaint_methods: Vec<OptionChoice>,
    pub local_inpaint_models: Vec<OptionChoice>,
    pub cloud_inpaint_models: Vec<OptionChoice>,
    /// For mat / ollama / sd_local: the config key of their model file and what runs without one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_model_file: Option<LocalModelFile>,
    pub values: Map<String, Value>,
    pub required_models: Vec<String>,
    pub download_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalModelFile {
    /// `manga_{method}_model_path`.
    pub key: String,
    /// Shown while no `.onnx` file is set.
    pub note: String,
}

fn local_model_file(s: &MangaSettings) -> Option<LocalModelFile> {
    let method = s.local_inpaint_method.trim().to_ascii_lowercase();
    USER_FILE_INPAINT_METHODS.contains(&method.as_str()).then(|| LocalModelFile {
        key: user_inpaint_path_key(&method),
        note: local_inpaint_reason(&method).to_string(),
    })
}

pub fn options_view(data_dir: &Path, cfg: &ConfigStore, s: &MangaSettings) -> OptionsView {
    let variant_model = detector_model_for_variant(&s.rtdetr_onnx_variant);
    let d = data_dir;
    let detector_types = vec![
        choice(d, "rtdetr_onnx", "RT-DETR (ONNX)", &[variant_model], Some("Comic text and bubble detector on ONNX Runtime (PySide6 default).")),
        choice(
            d,
            "rtdetr",
            "RT-DETR",
            &[variant_model],
            Some("PySide6 runs these weights on PyTorch; Glossarion Rust runs the same model's ONNX export."),
        ),
        yolo_choice(d),
        choice(d, "custom", "Custom model (.onnx)", &[], Some("Your own RT-DETR-compatible ONNX file (bubble model path).")),
    ];
    let rtdetr_variants = vec![
        choice(d, "detector.onnx", &format!("Full (detector.onnx, {})", mb("rtdetr")), &["rtdetr"], Some("Most conservative; PySide6 default.")),
        choice(d, "detector_int8.onnx", &format!("INT8 (detector_int8.onnx, {})", mb("rtdetr_int8")), &["rtdetr_int8"], Some("Quantized: smaller and faster.")),
        choice(
            d,
            "detector-v4-s_int8.onnx",
            &format!("V4 Small INT8 (detector-v4-s_int8.onnx, {})", mb("rtdetr_v4_s_int8")),
            &["rtdetr_v4_s_int8"],
            Some("Smallest and fastest."),
        ),
    ];
    let yolo_models: Vec<OptionChoice> = YOLO_MODELS
        .iter()
        .map(|(repo, id, label)| {
            let description = model_spec(id).map(|m| m.description).unwrap_or_default();
            choice(d, repo, &format!("{label} ({repo}, {})", mb(id)), &[*id], Some(description))
        })
        .collect();
    let rapid = rapidocr_models(s);
    let ocr_providers = vec![
        choice(d, "custom-api", "Your own key (vision model)", &[], Some("Reads each bubble with your main model or key pool.")),
        choice(d, "google", "Google Cloud Vision", &[], Some("Needs a Google service-account JSON file.")),
        choice(d, "azure", "Azure Computer Vision", &[], Some("Needs an Azure key and endpoint.")),
        choice(d, "azure-document-intelligence", "Azure Document Intelligence", &[], Some("Successor to Azure AI Vision; needs a key and endpoint.")),
        choice(d, "rapidocr", "RapidOCR (fast & local)", &rapid, Some("PP-OCR manga / Korean models on ONNX Runtime.")),
        choice(d, "manga-ocr", "Manga OCR (Japanese)", &["manga_ocr_onnx"], Some("ONNX export of manga-ocr (PySide6 runs it on PyTorch).")),
        choice(d, "hayai-ocr", "Hayai OCR (CJK, local)", &["hayai_ocr"], Some("Japanese / Chinese / Korean / English bubble OCR on ONNX Runtime.")),
        choice(
            d,
            "qota-ocr",
            "Qota-OCR (Korean + CJK, about 27 MB)",
            &["ppocr_manga_det", "qota_ocr"],
            Some("PP-OCRv6 small reader with Korean added, on the lines the PP-OCRv6 manga detector finds (ONNX Runtime)."),
        ),
        choice(
            d,
            "ppocrv5-korean",
            "PP-OCRv5 Korean (about 13 MB)",
            &["ppocr_manga_det", "ppocr_korean_rec"],
            Some("PaddleOCR's Korean PP-OCRv5 reader on the lines the PP-OCRv6 manga detector finds (ONNX Runtime)."),
        ),
        paddleocr_vl_choice(d),
        unavailable("Qwen2-VL", "Qwen2-VL (Korean)", QWEN2VL_REASON),
        unavailable("easyocr", "EasyOCR (multi-language)", EASYOCR_REASON),
        choice(
            d,
            "doctr",
            "DocTR",
            &["doctr_onnx"],
            Some("DocTR's default models (FAST detector, CRNN reader) through their OnnxTR ONNX exports; Latin script."),
        ),
    ];
    let rapidocr_languages = vec![
        choice(d, "auto", "Auto (from the OCR language hints)", &rapid_for(s, "auto"), None),
        choice(d, "manga", "Japanese / Chinese manga", &["ppocr_manga_det", "ppocr_manga_rec"], None),
        choice(d, "korean", "Korean", &["ppocr_manga_det", "ppocr_korean_rec"], None),
        choice(
            d,
            "builtin",
            "Built-in (rapidocr package)",
            &["ppocr_builtin"],
            Some("The PP-OCRv4 Chinese models the rapidocr Python package ships, with its line classifier."),
        ),
    ];
    let local = inpaint_model_for(&s.local_inpaint_method).map(|m| vec![m]).unwrap_or_default();
    let inpaint_methods = vec![
        choice(d, "local", "Local (light-weight)", &local, Some("Runs a local inpainting model (AOT / LaMa) on ONNX Runtime.")),
        choice(
            d,
            "api",
            "API (image edit model, recommended)",
            &[],
            Some("Cleans the text with an image edit model: the custom image edit endpoint, else the Image Gen / Edit key pool, else your main model. No local download."),
        ),
        choice(d, "cloud", "Replicate (cloud, not recommended)", &[], Some("Replicate inpainting with your Replicate API key.")),
        choice(d, "hybrid", "Hybrid", &local, Some("The local model; Replicate when no local model is installed.")),
    ];
    let local_inpaint_models = vec![
        choice(d, "aot_onnx", &format!("aot_onnx ({})", mb("aot_onnx")), &["aot_onnx"], Some("Fast, light.")),
        choice(d, "anime_onnx", &format!("anime_onnx ({})", mb("anime_onnx")), &["anime_onnx"], Some("LaMa tuned for manga (PySide6 default).")),
        choice(d, "lama_onnx", &format!("lama_onnx ({})", mb("lama_onnx")), &["lama_onnx"], Some("General LaMa (512 x 512).")),
        choice(d, "aot", "aot", &["aot_onnx"], Some("PySide6's PyTorch JIT AOT; runs the AOT ONNX export here.")),
        choice(d, "anime", "anime", &["anime_onnx"], Some("PySide6's PyTorch JIT anime LaMa; runs its ONNX export here.")),
        choice(d, "lama", "lama", &["lama_onnx"], Some("PySide6's PyTorch JIT LaMa; runs the LaMa ONNX export here.")),
        choice(d, "mat", "mat", &[], Some("Runs your own .onnx inpainting model file (Model file below), as PySide6 runs a picked file.")),
        choice(d, "ollama", "ollama", &[], Some("Runs your own .onnx inpainting model file (Model file below), as PySide6 runs a picked file.")),
        choice(d, "sd_local", "sd_local", &[], Some("Runs your own .onnx inpainting model file (Model file below), as PySide6 runs a picked file.")),
    ];
    let cloud_inpaint_models = vec![
        choice(d, "ideogram-v2", "Ideogram V2", &[], None),
        choice(d, "sd-inpainting", "Stable Diffusion inpainting", &[], None),
        choice(d, "flux-inpainting", "FLUX dev inpainting", &[], None),
        choice(d, "custom", "Custom (owner/model:version)", &[], None),
    ];
    let required: Vec<String> = required_models(s).into_iter().map(String::from).collect();
    let download_bytes = required.iter().map(|m| model_download_bytes(data_dir, m)).sum();
    OptionsView {
        detector_types,
        rtdetr_variants,
        yolo_models,
        yolo_model: YOLO_MODELS
            .iter()
            .find(|(_, id, _)| *id == yolo_model_for_path(&s.bubble_model_path))
            .map(|(repo, _, _)| repo.to_string())
            .unwrap_or_default(),
        ocr_providers,
        rapidocr_languages,
        inpaint_methods,
        local_inpaint_models,
        cloud_inpaint_models,
        local_model_file: local_model_file(s),
        values: option_values(cfg, s),
        required_models: required,
        download_bytes,
    }
}

/// The YOLOv8 detector type: available once the TorchScript runner (libtorch + its shim) is
/// installed; the YOLOv8 model list shows each export's download.
fn yolo_choice(data_dir: &Path) -> OptionChoice {
    let label = "YOLOv8 (speech / text / manga)";
    if let Some(reason) = crate::torch_runner::unsupported_reason() {
        return unavailable("yolo", label, &reason);
    }
    if crate::torch_deps::installed_asset(data_dir).is_none() {
        return unavailable("yolo", label, YOLO_REASON);
    }
    let mut c = choice(data_dir, "yolo", label, &[], Some("PySide6's ultralytics detectors, run as TorchScript exports on the PyTorch download."));
    // the shim of an older PyTorch download comes with Download dependencies
    c.download_bytes = crate::torch_runner::runner_download_bytes(data_dir);
    c
}

pub const PADDLEOCR_VL_LABEL: &str = "PaddleOCR-VL 1.8 (most capable, about 1.8 GB, slow without a GPU)";

/// PaddleOCR-VL: its GGUF files plus the llama.cpp build of this machine; disabled where llama.cpp has
/// no CPU build (Intel Macs).
fn paddleocr_vl_choice(data_dir: &Path) -> OptionChoice {
    paddleocr_vl_choice_for(data_dir, crate::manga_ocr_vl::unsupported_reason())
}

fn paddleocr_vl_choice_for(data_dir: &Path, unsupported: Option<String>) -> OptionChoice {
    if let Some(reason) = unsupported {
        return unavailable("paddleocr-vl", PADDLEOCR_VL_LABEL, &reason);
    }
    let mut c = choice(
        data_dir,
        "paddleocr-vl",
        PADDLEOCR_VL_LABEL,
        &[crate::manga_ocr_vl::MODEL_ID],
        Some("Vision-language OCR (GGUF) on a local llama.cpp server, downloaded with it. Reads each bubble whole."),
    );
    c.download_bytes += crate::manga_ocr_vl::llama_download_bytes(data_dir);
    c
}

fn rapid_for(s: &MangaSettings, language: &str) -> Vec<&'static str> {
    let mut t = s.clone();
    t.rapidocr_language = language.into();
    rapidocr_models(&t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(values: &[(&str, Value)]) -> MangaSettings {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        let cfg = ConfigStore::new(db);
        let mut m = Map::new();
        for (k, v) in values {
            m.insert(k.to_string(), v.clone());
        }
        if !m.is_empty() {
            cfg.patch(&m).unwrap();
        }
        MangaSettings::load(&cfg)
    }

    #[test]
    fn defaults_need_the_full_detector_and_the_anime_lama() {
        let s = settings(&[]);
        assert_eq!(required_models(&s), vec!["rtdetr", "anime_onnx"]);
        assert!(needs_runtime(&s));
    }

    #[test]
    fn the_detector_follows_the_rtdetr_variant() {
        for (variant, id) in RTDETR_VARIANTS {
            let s = settings(&[("manga_settings.ocr.rtdetr_onnx_variant", Value::from(*variant))]);
            assert_eq!(detector_model(&s), Some(*id));
        }
        let s = settings(&[("manga_settings.ocr.rtdetr_onnx_variant", Value::from("nonsense.onnx"))]);
        assert_eq!(detector_model(&s), Some("rtdetr"));
        let s = settings(&[("manga_settings.ocr.bubble_detection_enabled", Value::Bool(false))]);
        assert_eq!(detector_model(&s), None);
        let s = settings(&[("manga_settings.ocr.detector_type", Value::from("custom"))]);
        assert_eq!(detector_model(&s), None);
    }

    #[test]
    fn yolo_picks_the_export_of_the_bubble_model_path() {
        for (path, id) in [
            ("ogkalu/comic-speech-bubble-detector-yolov8m", "yolo_speech"),
            ("ogkalu/comic-text-segmenter-yolov8m", "yolo_text"),
            ("ogkalu/manga-text-detector-yolov8s", "yolo_manga"),
            // PySide6's Download button copies the .pt to models/<name>.pt
            ("models/comic-text-segmenter.pt", "yolo_text"),
            ("C:\\Glossarion\\models\\manga-text-detector.pt", "yolo_manga"),
            // empty, or left over from another detector: YOLOv8 Speech, as PySide6's dialog shows
            ("", "yolo_speech"),
            ("ogkalu/comic-text-and-bubble-detector", "yolo_speech"),
        ] {
            assert_eq!(yolo_model_for_path(path), id, "{path}");
        }
        let s = settings(&[
            ("manga_settings.ocr.detector_type", Value::from("yolo")),
            ("manga_settings.ocr.bubble_model_path", Value::from("ogkalu/manga-text-detector-yolov8s")),
            ("manga_inpaint_method", Value::from("api")),
        ]);
        assert!(uses_yolo(&s) && needs_torch(&s));
        assert_eq!(detector_model(&s), Some("yolo_manga"));
        assert_eq!(required_models(&s), vec!["yolo_manga"]);
        // a TorchScript export alone needs no ONNX Runtime
        assert!(is_torchscript_model("yolo_manga") && !is_torchscript_model("rtdetr"));
        assert!(!needs_runtime(&s));
        let s = settings(&[("manga_settings.ocr.detector_type", Value::from("yolo"))]);
        assert_eq!(required_models(&s), vec!["yolo_speech", "anime_onnx"]);
        assert!(needs_runtime(&s));
        let s = settings(&[
            ("manga_settings.ocr.detector_type", Value::from("yolo")),
            ("manga_settings.ocr.bubble_detection_enabled", Value::Bool(false)),
        ]);
        assert!(!uses_yolo(&s) && !needs_torch(&s) && detector_model(&s).is_none());
    }

    #[test]
    fn yolo_waits_for_the_pytorch_download() {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        let cfg = ConfigStore::new(db);
        let mut m = Map::new();
        m.insert("manga_settings.ocr.detector_type".into(), Value::from("yolo"));
        m.insert("manga_settings.ocr.bubble_model_path".into(), Value::from("models/comic-text-segmenter.pt"));
        cfg.patch(&m).unwrap();
        let s = MangaSettings::load(&cfg);
        let view = options_view(tmp.path(), &cfg, &s);
        let yolo = view.detector_types.iter().find(|c| c.value == "yolo").unwrap();
        // no libtorch in a new data folder: disabled, saying what to download
        assert!(!yolo.available);
        let reason = yolo.reason.clone().unwrap();
        assert!(reason.contains("PyTorch"), "{reason}");
        let values: Vec<&str> = view.yolo_models.iter().map(|c| c.value.as_str()).collect();
        assert_eq!(values, YOLO_MODELS.iter().map(|m| m.0).collect::<Vec<_>>());
        assert_eq!(view.yolo_model, "ogkalu/comic-text-segmenter-yolov8m");
        for c in &view.yolo_models {
            assert!(c.available && c.download_bytes > 40_000_000, "{}", c.value);
            assert_eq!(c.models.len(), 1);
            assert!(is_torchscript_model(&c.models[0]));
        }
        assert_eq!(view.required_models, vec!["yolo_text", "anime_onnx"]);
    }

    #[test]
    fn image_edit_cleaning_and_cloud_ocr_need_only_the_detector() {
        let s = settings(&[
            ("manga_inpaint_method", Value::from("api")),
            ("manga_ocr_provider", Value::from("google")),
            ("manga_settings.ocr.rtdetr_onnx_variant", Value::from("detector-v4-s_int8.onnx")),
        ]);
        assert_eq!(required_models(&s), vec!["rtdetr_v4_s_int8"]);
        let s = settings(&[
            ("manga_inpaint_method", Value::from("api")),
            ("manga_ocr_provider", Value::from("azure")),
            ("manga_settings.ocr.bubble_detection_enabled", Value::Bool(false)),
        ]);
        assert!(required_models(&s).is_empty());
        assert!(!needs_runtime(&s));
    }

    #[test]
    fn the_old_local_custom_image_edit_pair_reads_as_api() {
        let s = settings(&[
            ("manga_inpaint_method", Value::from("local")),
            ("manga_local_inpaint_model", Value::from("custom-image-edit")),
        ]);
        assert_eq!(s.inpaint_method, "api");
        assert_eq!(inpaint_model(&s), None);
    }

    #[test]
    fn skipping_inpainting_or_replicate_needs_no_inpainter() {
        let s = settings(&[("manga_skip_inpainting", Value::Bool(true))]);
        assert_eq!(inpaint_model(&s), None);
        let s = settings(&[("manga_inpaint_method", Value::from("cloud"))]);
        assert_eq!(inpaint_model(&s), None);
        let s = settings(&[("manga_inpaint_method", Value::from("hybrid")), ("manga_local_inpaint_model", Value::from("aot"))]);
        assert_eq!(inpaint_model(&s), Some("aot_onnx"));
    }

    #[test]
    fn local_models_map_to_their_onnx_exports() {
        assert_eq!(inpaint_model_for("aot"), Some("aot_onnx"));
        assert_eq!(inpaint_model_for("lama"), Some("lama_onnx"));
        assert_eq!(inpaint_model_for("anime_onnx"), Some("anime_onnx"));
        assert_eq!(inpaint_model_for("mat"), None);
        assert_eq!(inpaint_model_for("sd_local"), None);
    }

    #[test]
    fn ocr_providers_select_their_models() {
        let s = settings(&[("manga_ocr_provider", Value::from("hayai-ocr")), ("manga_inpaint_method", Value::from("api"))]);
        assert_eq!(required_models(&s), vec!["rtdetr", "hayai_ocr"]);
        let s = settings(&[("manga_ocr_provider", Value::from("manga-ocr"))]);
        assert!(required_models(&s).contains(&"manga_ocr_onnx"));
        // Qota-OCR / PP-OCRv5 Korean: the PP-OCRv6 detector (shared with the RT-DETR crops) + one reader
        let s = settings(&[("manga_ocr_provider", Value::from("qota-ocr")), ("manga_inpaint_method", Value::from("api"))]);
        assert_eq!(required_models(&s), vec!["rtdetr", "ppocr_manga_det", "qota_ocr"]);
        let s = settings(&[("manga_ocr_provider", Value::from("ppocrv5-korean")), ("manga_inpaint_method", Value::from("api"))]);
        assert_eq!(required_models(&s), vec!["rtdetr", "ppocr_manga_det", "ppocr_korean_rec"]);
        // PaddleOCR-VL: GGUF only; ONNX Runtime only for the detector
        let s = settings(&[("manga_ocr_provider", Value::from("paddleocr-vl")), ("manga_inpaint_method", Value::from("api"))]);
        assert_eq!(required_models(&s), vec!["rtdetr", "paddleocr_vl"]);
        assert!(uses_paddleocr_vl(&s) && needs_runtime(&s) && !is_onnx_model("paddleocr_vl"));
        let s = settings(&[
            ("manga_ocr_provider", Value::from("paddleocr-vl")),
            ("manga_inpaint_method", Value::from("api")),
            ("manga_settings.ocr.bubble_detection_enabled", Value::Bool(false)),
        ]);
        assert!(!needs_runtime(&s));
        let s = settings(&[("manga_ocr_provider", Value::from("rapidocr")), ("rapidocr_language", Value::from("korean"))]);
        assert_eq!(ocr_models(&s), vec!["ppocr_manga_det", "ppocr_korean_rec"]);
        // default hints ja / ko / zh: manga + korean readers
        let s = settings(&[("manga_ocr_provider", Value::from("rapidocr"))]);
        assert_eq!(ocr_models(&s), vec!["ppocr_manga_det", "ppocr_manga_rec", "ppocr_korean_rec"]);
    }

    #[test]
    fn rapidocr_sets_follow_pyside6() {
        let h = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(rapidocr_sets("auto", &h(&["ko"])), vec!["korean"]);
        assert_eq!(rapidocr_sets("auto", &h(&["ja", "zh"])), vec!["manga"]);
        assert_eq!(rapidocr_sets("auto", &h(&["ja", "ko"])), vec!["manga", "korean"]);
        assert_eq!(rapidocr_sets("auto", &h(&[])), vec!["manga"]);
        assert_eq!(rapidocr_sets("manga", &h(&["ko"])), vec!["manga"]);
        assert!(rapidocr_sets("builtin", &h(&["ko"])).is_empty());
    }

    #[test]
    fn builtin_rapidocr_and_doctr_use_their_own_models() {
        let s = settings(&[("manga_ocr_provider", Value::from("rapidocr")), ("rapidocr_language", Value::from("builtin"))]);
        assert_eq!(ocr_models(&s), vec!["ppocr_builtin"]);
        let s = settings(&[("manga_ocr_provider", Value::from("doctr")), ("manga_inpaint_method", Value::from("api"))]);
        assert_eq!(required_models(&s), vec!["rtdetr", "doctr_onnx"]);
    }

    #[test]
    fn mat_ollama_and_sd_local_run_the_picked_model_file() {
        for method in USER_FILE_INPAINT_METHODS {
            let key = user_inpaint_path_key(method);
            let s = settings(&[
                ("manga_local_inpaint_model", Value::from(*method)),
                ("manga_settings.ocr.bubble_detection_enabled", Value::Bool(false)),
                ("manga_ocr_provider", Value::from("google")),
            ]);
            assert_eq!(user_inpaint_model(&s), None, "{method} has no file yet");
            assert!(!needs_runtime(&s));
            let s = settings(&[
                ("manga_local_inpaint_model", Value::from(*method)),
                (key.as_str(), Value::from("C:/models/inpaint.onnx")),
                ("manga_settings.ocr.bubble_detection_enabled", Value::Bool(false)),
                ("manga_ocr_provider", Value::from("google")),
            ]);
            assert_eq!(user_inpaint_model(&s), Some("C:/models/inpaint.onnx"));
            assert!(needs_runtime(&s), "{method} needs ONNX Runtime for the file");
            assert!(required_models(&s).is_empty(), "nothing to download for {method}");
        }
        // PySide6's older key without the manga_ prefix
        let s = settings(&[("manga_local_inpaint_model", Value::from("sd_local")), ("sd_local_model_path", Value::from("/m/sd.onnx"))]);
        assert_eq!(user_inpaint_model(&s), Some("/m/sd.onnx"));
        // a built-in model ignores the path keys
        let s = settings(&[("manga_local_inpaint_model", Value::from("aot")), ("manga_aot_model_path", Value::from("/m/x.onnx"))]);
        assert_eq!(user_inpaint_model(&s), None);
    }

    #[test]
    fn every_required_model_is_in_the_catalog_and_options_list_all_quants() {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        let cfg = ConfigStore::new(db);
        let s = MangaSettings::load(&cfg);
        let view = options_view(tmp.path(), &cfg, &s);
        let variants: Vec<&str> = view.rtdetr_variants.iter().map(|c| c.value.as_str()).collect();
        assert_eq!(variants, vec!["detector.onnx", "detector_int8.onnx", "detector-v4-s_int8.onnx"]);
        for c in view
            .detector_types
            .iter()
            .chain(&view.rtdetr_variants)
            .chain(&view.yolo_models)
            .chain(&view.ocr_providers)
            .chain(&view.inpaint_methods)
            .chain(&view.local_inpaint_models)
            .chain(&view.rapidocr_languages)
        {
            for m in &c.models {
                assert!(model_spec(m).is_some(), "{} needs unknown model {m}", c.value);
            }
            assert_eq!(c.available, c.reason.is_none(), "{}", c.value);
        }
        assert!(view.ocr_providers.iter().any(|c| c.value == "hayai-ocr" && c.available));
        // the three Korean-capable crop readers follow Hayai OCR, with their exact labels
        let pos = |v: &str| view.ocr_providers.iter().position(|c| c.value == v).unwrap();
        let labels: Vec<(&str, &str)> = view.ocr_providers[pos("hayai-ocr") + 1..=pos("hayai-ocr") + 3]
            .iter()
            .map(|c| (c.value.as_str(), c.label.as_str()))
            .collect();
        assert_eq!(
            labels,
            vec![
                ("qota-ocr", "Qota-OCR (Korean + CJK, about 27 MB)"),
                ("ppocrv5-korean", "PP-OCRv5 Korean (about 13 MB)"),
                ("paddleocr-vl", "PaddleOCR-VL 1.8 (most capable, about 1.8 GB, slow without a GPU)"),
            ]
        );
        let qota = &view.ocr_providers[pos("qota-ocr")];
        assert!(qota.available);
        assert_eq!(qota.download_bytes, 1_816_958 + 26_743_431 + 333_099);
        let kor = &view.ocr_providers[pos("ppocrv5-korean")];
        assert_eq!(kor.models, vec!["ppocr_manga_det", "ppocr_korean_rec"]);
        assert_eq!(kor.download_bytes, 1_816_958 + 13_418_787 + 96_039);
        let vl = &view.ocr_providers[pos("paddleocr-vl")];
        assert_eq!(vl.available, crate::manga_ocr_vl::unsupported_reason().is_none());
        if vl.available {
            let llama = crate::manga_ocr_vl::current_llama_asset().unwrap().size;
            assert_eq!(vl.download_bytes, 935_768_736 + 881_770_560 + llama);
        }
        assert!(view.ocr_providers.iter().any(|c| c.value == "doctr" && c.available));
        assert!(view.rapidocr_languages.iter().any(|c| c.value == "builtin" && c.available));
        for m in USER_FILE_INPAINT_METHODS {
            assert!(view.local_inpaint_models.iter().any(|c| c.value == *m && c.available), "{m}");
            assert_eq!(view.values[&user_inpaint_path_key(m)], Value::from(""));
        }
        assert!(view.local_model_file.is_none(), "the default anime model has no file row");
        assert!(view.download_bytes > 0);
        assert_eq!(view.values["manga_inpaint_method"], Value::from("local"));
    }

    #[test]
    fn paddleocr_vl_is_disabled_where_llama_cpp_has_no_build() {
        let tmp = tempfile::tempdir().unwrap();
        let reason = crate::manga_ocr_vl::unsupported_reason_for("macos", "x86_64");
        let c = paddleocr_vl_choice_for(tmp.path(), reason);
        assert!(!c.available && c.models.is_empty() && c.download_bytes == 0);
        assert_eq!(c.label, PADDLEOCR_VL_LABEL);
        assert_eq!(
            c.reason.as_deref(),
            Some("PaddleOCR-VL needs llama.cpp, which has no CPU build for this machine (Intel Macs). Choose Qota-OCR or PP-OCRv5 Korean instead.")
        );
        let c = paddleocr_vl_choice_for(tmp.path(), None);
        assert!(c.available && c.reason.is_none());
        assert_eq!(c.models, vec!["paddleocr_vl"]);
    }

    #[test]
    fn secrets_are_masked() {
        assert_eq!(mask_secret("abcdef123456"), "••••3456");
        assert_eq!(mask_secret(""), "");
    }
}
