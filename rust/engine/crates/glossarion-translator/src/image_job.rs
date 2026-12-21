//! Single image and video files as input (PySide6 `image_job.ImageJobMixin._process_image_file` and
//! the media branch of `translation_pipeline`): each picture or clip goes to the translation model as
//! an attachment with the active profile's system prompt (and the glossary), and the answer becomes
//! `response_NNN_<name>.html` in the book's output folder (or the generated picture / clip, saved as
//! `response_NNN_<name>.<ext>`).
//!
//! One file is a book of one chapter (output folder `<name>/`); several picked together are one book
//! whose chapters are the files (output folder named after their folder, with an `images/` subfolder
//! for the covers and skipped pictures), as PySide6 runs them into one combined folder.
//!
//! Progress is also kept the way PySide6 keeps it, in `translation_progress.json` of the output folder
//! (`{"images": {sha256: {...}}, "content_hashes": {...}, "version": "1.0"}`), so a finished file is not
//! sent again and the two apps read each other's folders.
//!
//! A video goes as the attachment too (MIME from its first bytes, as PySide6's `send_image`). For a
//! NanoGPT video model its path, length and size are passed on (`NANOGPT_SOURCE_VIDEO_PATH`): the
//! length and size come from the downloaded ffmpeg when it is installed, else from the MP4 boxes.

use crate::dispatch::{build_context_rotators, dispatch_completion, DispatchContext};
use crate::events::EventBus;
use crate::tsettings::Settings as TSettings;
use anyhow::Result;
use base64::Engine as _;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::BookRecord;
use glossarion_core::glossary::GlossaryStore;
use glossarion_core::progress::{ChapterProgress, ProgressStore};
use glossarion_providers::{ChatMessage, CompletionRequest, ImageAttachment, KeyContext, ProviderRegistry};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

/// `IMAGE_ATTACHMENT_EXTENSIONS` (the pictures `translation_pipeline` runs through the image job).
pub const IMAGE_EXTENSIONS: [&str; 14] =
    ["png", "jpg", "jpeg", "gif", "bmp", "webp", "tif", "tiff", "svg", "ico", "heic", "heif", "avif", "jxl"];
/// The videos it runs the same way.
pub const VIDEO_EXTENSIONS: [&str; 5] = ["mp4", "mov", "avi", "mkv", "webm"];

const PROGRESS_FILE: &str = "translation_progress.json";

fn ext_of(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

pub fn is_video_path(path: &Path) -> bool {
    VIDEO_EXTENSIONS.contains(&ext_of(path).as_str())
}

/// A picture or video file the image job takes.
pub fn is_media_path(path: &Path) -> bool {
    let ext = ext_of(path);
    IMAGE_EXTENSIONS.contains(&ext.as_str()) || VIDEO_EXTENSIONS.contains(&ext.as_str())
}

/// A book imported from picture / video files: every chapter's source is one.
pub fn is_media_book(rows: &[ChapterProgress]) -> bool {
    !rows.is_empty() && rows.iter().all(|r| is_media_path(Path::new(&r.source_href)))
}

/// `response_{index:03}_{base}.html`: the chapter file of the `index`-th (1-based) picked file.
pub fn response_html_name(index: usize, base_name: &str) -> String {
    format!("response_{index:03}_{base_name}.html")
}

/// The file name without its extension (`os.path.splitext(name)[0]`).
pub fn base_name(path: &Path) -> String {
    path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// `send_image`'s MIME type, from the first bytes (videos included).
pub fn sniff_mime(bytes: &[u8]) -> &'static str {
    let at = |a: usize, b: usize| bytes.get(a..b).unwrap_or(&[]);
    if at(0, 4) == [0, 0, 0, 0x18] || at(0, 4) == [0, 0, 0, 0x1c] || at(4, 8) == b"ftyp" {
        "video/mp4"
    } else if at(0, 4) == [0x1a, 0x45, 0xdf, 0xa3] {
        "video/webm"
    } else if at(0, 4) == b"RIFF" && at(8, 12) == b"AVI " {
        "video/x-msvideo"
    } else if at(0, 4) == [0x89, b'P', b'N', b'G'] {
        "image/png"
    } else if at(0, 4) == b"GIF8" {
        "image/gif"
    } else if at(0, 4) == b"RIFF" && at(8, 12) == b"WEBP" {
        "image/webp"
    } else {
        "image/jpeg"
    }
}

/// PySide6's HTML page of a translated picture (the exact template of `_process_image_file`).
pub fn response_html(title: &str, content: &str) -> String {
    format!(
        "<!DOCTYPE html>\n    <html>\n    <head>\n        <meta charset=\"utf-8\"/>\n        <title>{title}</title>\n        <style>\n            body {{ \n                font-family: Arial, sans-serif; \n                line-height: 1.6; \n                margin: 40px;\n                max-width: 800px;\n            }}\n            h1 {{\n                color: #333;\n                border-bottom: 2px solid #0066cc;\n                padding-bottom: 10px;\n            }}\n        </style>\n    </head>\n    <body>\n        <h1>{title}</h1>\n        {content}\n    </body>\n    </html>"
    )
}

// ---------------------------------------------------------------------------------------------
// translation_progress.json (ImageProgressManager)
// ---------------------------------------------------------------------------------------------

/// What `check_image_status` says about a file.
#[derive(Debug, Clone, PartialEq)]
pub enum ImageStatus {
    /// Send it.
    Translate,
    /// Leave it; the reason is logged. `done` = it has a finished output.
    Skip { reason: String, done: bool },
}

/// PySide6's `ImageProgressManager`.
pub struct ImageProgress {
    pub output_dir: PathBuf,
    pub prog: Value,
}

fn now_secs() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

impl ImageProgress {
    pub fn load(output_dir: &Path) -> Self {
        let empty = json!({"images": {}, "content_hashes": {}, "version": "1.0"});
        let prog = std::fs::read_to_string(output_dir.join(PROGRESS_FILE))
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .filter(|v| v.is_object())
            .unwrap_or(empty);
        let mut me = Self { output_dir: output_dir.to_path_buf(), prog };
        for key in ["images", "content_hashes"] {
            if !me.prog.get(key).is_some_and(Value::is_object) {
                me.prog[key] = json!({});
            }
        }
        me
    }

    pub fn save(&self) -> Result<()> {
        std::fs::create_dir_all(&self.output_dir)?;
        let path = self.output_dir.join(PROGRESS_FILE);
        let tmp = self.output_dir.join(format!("{PROGRESS_FILE}.{:08x}.tmp", rand::random::<u32>()));
        std::fs::write(&tmp, serde_json::to_string_pretty(&self.prog)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    /// `get_content_hash`: SHA-256 of the file.
    pub fn content_hash(path: &Path) -> Result<String> {
        let bytes = std::fs::read(path)?;
        Ok(Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect())
    }

    /// `check_image_status`.
    pub fn check(&mut self, image_path: &Path, content_hash: &str) -> ImageStatus {
        let name = image_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if self.prog.get(format!("skip_{name}")).and_then(|s| s.get("status")).and_then(Value::as_str) == Some("skipped") {
            return ImageStatus::Skip { reason: "Image marked as skipped".into(), done: false };
        }
        if self.output_dir.join("images").join(&name).exists() {
            return ImageStatus::Skip { reason: "Image in skipped folder".into(), done: false };
        }
        let Some(info) = self.prog["images"].get_mut(content_hash) else { return ImageStatus::Translate };
        let status = info.get("status").and_then(Value::as_str).unwrap_or("").to_string();
        let output = info.get("output_file").and_then(Value::as_str).unwrap_or("").to_string();
        if status == "completed" && !output.is_empty() {
            if Path::new(&output).exists() {
                return ImageStatus::Skip { reason: format!("Image already translated: {output}"), done: true };
            }
            info["status"] = json!("file_deleted");
            info["deletion_detected"] = json!(now_secs());
            let _ = self.save();
            return ImageStatus::Translate;
        }
        if status == "skipped_cover" {
            return ImageStatus::Skip { reason: "Cover image - skipped".into(), done: false };
        }
        ImageStatus::Translate
    }

    /// `update`.
    pub fn update(&mut self, image_path: &Path, content_hash: &str, output_file: Option<&Path>, status: &str, error: Option<&str>) {
        let name = image_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let mut info = json!({
            "name": name,
            "path": image_path.to_string_lossy(),
            "content_hash": content_hash,
            "status": status,
            "last_updated": now_secs(),
        });
        if let Some(out) = output_file {
            info["output_file"] = json!(out.to_string_lossy());
        }
        if let Some(e) = error {
            info["error"] = json!(e);
        }
        self.prog["images"][content_hash] = info;
        if status == "completed" {
            if let Some(out) = output_file {
                self.prog["content_hashes"][content_hash] = json!({"original_name": name, "output_file": out.to_string_lossy()});
            }
        }
        let _ = self.save();
    }
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

/// Everything a media book's run needs from the job engine.
pub struct MediaEnv<'a> {
    pub config: &'a ConfigStore,
    pub providers: &'a Arc<Mutex<ProviderRegistry>>,
    pub bus: &'a EventBus,
    pub glossary: &'a GlossaryStore,
    pub progress: &'a ProgressStore,
    pub book: &'a BookRecord,
    pub job_id: &'a str,
    pub cancel: &'a CancellationToken,
    /// Graceful stop: the request in flight is saved, then the run ends.
    pub soft_stop: &'a AtomicBool,
    pub data_dir: &'a Path,
}

#[derive(Debug, Default, Clone)]
pub struct MediaRunResult {
    pub completed: usize,
    pub skipped: usize,
    pub failed: usize,
    pub stopped: bool,
}

impl MediaEnv<'_> {
    fn log(&self, level: &str, text: impl Into<String>) {
        self.bus.log_stage(self.job_id, &self.book.id, "translate", level, "image_job", text, None);
    }

    fn mark(&self, row: &ChapterProgress, status: &str, model: &str, output_file: Option<&str>) {
        let mut r = row.clone();
        r.status = status.to_string();
        r.model = model.to_string();
        if let Some(out) = output_file {
            r.output_file = out.to_string();
        }
        let _ = self.progress.upsert_chapter(&r);
        self.bus.emit_chapter_updated(self.job_id, &self.book.id, &row.key, status, "", false, model, 1);
    }

    fn stopped_hard(&self) -> bool {
        self.cancel.is_cancelled()
    }
}

/// The translation system prompt of the image job: the active profile with the split-marker
/// placeholder filled (only with request merging on), then the glossary (Append Glossary, not in No
/// Glossary mode) behind the Glossary Append Prompt.
pub fn system_prompt(cfg: &ConfigStore, glossary: &GlossaryStore, book_id: &str) -> String {
    let s = TSettings::new(cfg);
    let split = if s.boolean("request_merging_enabled", false) {
        glossarion_core::profiles::split_marker_instruction()
    } else {
        ""
    };
    let mut system =
        glossarion_core::profiles::apply_split_marker_instruction(&glossarion_core::profiles::active_system_prompt(cfg), split);
    let mode = glossarion_core::glossary_rules::auto_glossary_mode(cfg).unwrap_or_default();
    if s.boolean("append_glossary", true) && !mode.trim().eq_ignore_ascii_case("no_glossary") {
        let block = glossary
            .format_glossary_prompt(book_id, "", None, 12_000, true)
            .map(|g| g.prompt_block)
            .unwrap_or_default();
        let append_prompt = s.prompt_allow_blank("append_glossary_prompt", "");
        let block = crate::tsettings::apply_append_glossary_prompt(&block, &append_prompt);
        if !block.is_empty() {
            if system.is_empty() {
                system = block.trim_start_matches('\n').to_string();
            } else {
                system.push_str(&block);
            }
        }
    }
    system
}

/// The picture title request: `(system, user)`. `book_title_system_prompt` (blank = the translation
/// system prompt) and `book_title_prompt` with the name (blank = the name alone), `{target_lang}`
/// filled with the output language.
pub fn title_request(cfg: &ConfigStore, system_prompt: &str, base_name: &str) -> (String, String) {
    let s = TSettings::new(cfg);
    let lang = s.string("output_language", "English");
    let lang = if lang.trim().is_empty() { "English".to_string() } else { lang };
    let mut title_system = s.prompt_allow_blank("book_title_system_prompt", "");
    if title_system.is_empty() {
        title_system = system_prompt.to_string();
    }
    let title_prompt = s.prompt_allow_blank("book_title_prompt", "");
    let user = if title_prompt.is_empty() {
        base_name.to_string()
    } else {
        format!("{}\n\n{base_name}", title_prompt.replace("{target_lang}", &lang))
    };
    (title_system.replace("{target_lang}", &lang), user)
}

/// `skip_image_title_translation` (default on): the page title is the file name.
pub fn skip_title_translation(cfg: &ConfigStore) -> bool {
    TSettings::new(cfg).boolean("skip_image_title_translation", true)
}

/// Run a media book: each chapter's picture / video, in book order (`forced`: the chapters were picked
/// to translate again, so a finished one is sent anyway). `on_progress(done, total, failed)`.
pub async fn run_book(
    env: &MediaEnv<'_>,
    rows: Vec<ChapterProgress>,
    combined: bool,
    forced: bool,
    mut on_progress: impl FnMut(usize, usize, usize),
) -> Result<MediaRunResult> {
    let mut result = MediaRunResult::default();
    let output_dir = PathBuf::from(&env.book.output_folder);
    std::fs::create_dir_all(&output_dir)?;
    let mut progress = ImageProgress::load(&output_dir);
    env.log("info", format!("📊 Progress tracking in: {}", output_dir.join(PROGRESS_FILE).display()));
    let model = TSettings::new(env.config).string("model", glossarion_core::taxonomy::DEFAULT_MODEL).trim().to_string();
    let rotators = build_context_rotators(env.config, env.providers, KeyContext::Translation, &model);
    let ffmpeg = crate::ffmpeg_deps::ffmpeg_path(env.data_dir);
    let total = rows.len();
    let mut rows = rows;
    rows.sort_by_key(|r| r.spine_index);
    for (i, row) in rows.iter().enumerate() {
        if env.stopped_hard() || env.soft_stop.load(Ordering::SeqCst) {
            env.log("info", "⏹️ Image translation cancelled by user");
            result.stopped = true;
            break;
        }
        let path = PathBuf::from(&row.source_href);
        let index = row.spine_index.max(0) as usize + 1;
        let status = process_file(env, &mut progress, row, &path, index, combined, forced, &output_dir, &model, &rotators, ffmpeg.as_deref()).await;
        match status {
            FileOutcome::Done => result.completed += 1,
            FileOutcome::Skipped => result.skipped += 1,
            FileOutcome::Failed => result.failed += 1,
            FileOutcome::Stopped => {
                result.stopped = true;
                on_progress(i, total, result.failed);
                break;
            }
        }
        on_progress(i + 1, total, result.failed);
    }
    Ok(result)
}

enum FileOutcome {
    Done,
    Skipped,
    Failed,
    Stopped,
}

#[allow(clippy::too_many_arguments)]
async fn process_file(
    env: &MediaEnv<'_>,
    progress: &mut ImageProgress,
    row: &ChapterProgress,
    path: &Path,
    file_index: usize,
    combined: bool,
    forced: bool,
    output_dir: &Path,
    model: &str,
    rotators: &crate::dispatch::ContextRotators,
    ffmpeg: Option<&Path>,
) -> FileOutcome {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let base = base_name(path);
    let copy_to_images = |what: &str| {
        let images = output_dir.join("images");
        let dest = images.join(&name);
        if !dest.exists() && std::fs::create_dir_all(&images).is_ok() && std::fs::copy(path, &dest).is_ok() {
            env.log("info", format!("📁 Copied {what} to: {}", dest.display()));
        }
    };
    let hash = ImageProgress::content_hash(path).unwrap_or_else(|e| {
        env.log("warn", format!("⚠️ Could not generate content hash: {e}"));
        Sha256::digest(path.to_string_lossy().as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
    });
    // chapters picked to translate again are sent whatever the progress file says
    let status = if forced { ImageStatus::Translate } else { progress.check(path, &hash) };
    match status {
        ImageStatus::Translate => {}
        ImageStatus::Skip { reason, done } => {
            env.log("info", format!("⏭️ {reason}"));
            if reason.contains("marked as skipped") && combined {
                copy_to_images("skipped image");
            }
            let output = progress.prog["images"][&hash]["output_file"].as_str().map(str::to_string);
            env.mark(row, if done { "completed" } else { "skipped" }, &row.model, if done { output.as_deref() } else { None });
            return FileOutcome::Skipped;
        }
    }
    progress.update(path, &hash, None, "in_progress", None);
    env.mark(row, "in_progress", model, None);
    if name.to_lowercase().contains("cover") {
        env.log("info", format!("⏭️ Skipping cover image: {name}"));
        progress.update(path, &hash, None, "skipped_cover", None);
        if combined {
            copy_to_images("cover");
        }
        env.mark(row, "skipped", "", None);
        return FileOutcome::Skipped;
    }
    let fail = |progress: &mut ImageProgress, error: &str| {
        progress.update(path, &hash, None, "error", Some(error));
        env.mark(row, "failed", model, None);
        FileOutcome::Failed
    };
    if model.is_empty() {
        env.log("error", "❌ Error: Please select a model.");
        return fail(progress, "No model selected");
    }
    env.log("info", format!("🖼️ Processing image: {name}"));
    env.log("info", format!("🤖 Using model: {model}"));
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            env.log("error", format!("❌ Failed to read image: {e}"));
            return fail(progress, &format!("Failed to read image: {e}"));
        }
    };
    env.log("info", format!("📊 Image size: {:.2} MB", bytes.len() as f64 / (1024.0 * 1024.0)));

    let system = system_prompt(env.config, env.glossary, &env.book.id);
    let s = TSettings::new(env.config);
    let temperature = env.config.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32;
    let max_tokens = s.int("max_output_tokens", 128_000).clamp(1, u32::MAX as i64) as u32;
    let mut settings: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    settings.insert("media_output_dir".into(), output_dir.to_string_lossy().into_owned());
    if is_video_path(path) {
        // NANOGPT_SOURCE_VIDEO_PATH: a NanoGPT video model gets the clip's length and size
        settings.insert("nanogpt_source_video_path".into(), path.to_string_lossy().into_owned());
        if let Some(bin) = ffmpeg {
            let (b, p) = (bin.to_path_buf(), path.to_path_buf());
            if let Ok(Ok(info)) = tokio::task::spawn_blocking(move || crate::ffmpeg_deps::probe(&b, &p, None)).await {
                let meta = crate::ffmpeg_deps::video_metadata(&info);
                if !meta.is_empty() {
                    settings.insert("nanogpt_source_video_meta".into(), Value::Object(meta).to_string());
                }
            }
        }
    }
    env.log("info", "🌐 Sending image to vision API...");
    env.log("info", format!("   System prompt length: {} chars", system.chars().count()));
    env.log("info", format!("   Temperature: {temperature}"));
    env.log("info", format!("   Max tokens: {max_tokens}"));
    let req = CompletionRequest {
        model: model.to_string(),
        system_prompt: system.clone(),
        messages: vec![ChatMessage { role: "user".into(), content: String::new() }],
        temperature: Some(temperature),
        max_tokens: Some(max_tokens),
        images: vec![ImageAttachment {
            mime: sniff_mime(&bytes).to_string(),
            data_b64: base64::engine::general_purpose::STANDARD.encode(&bytes),
        }],
        provider_settings: settings,
        ..Default::default()
    };
    let call = |req: &CompletionRequest, tag: String| {
        let req = req.clone();
        async move {
            dispatch_completion(DispatchContext {
                config: env.config,
                providers: env.providers,
                rotators,
                default_model_spec: model,
                base_req: &req,
                max_retries: 3,
                cancel: env.cancel,
                soft_stop: None,
                bus: Some(env.bus),
                job_id: env.job_id,
                book_id: &env.book.id,
                stage: "translate",
                tag: &tag,
                chapter_key: &tag,
                allow_streaming: false,
                check_refusals: false,
                retry_truncated: false,
            })
            .await
            .map(|r| r.response.text)
        }
    };
    let response = match call(&req, row.key.clone()).await {
        Ok(text) => text,
        Err(e) => {
            if env.stopped_hard() {
                env.log("info", "⏹️ Image translation interrupted");
                progress.update(path, &hash, None, "cancelled", None);
                env.mark(row, "pending", "", None);
                return FileOutcome::Stopped;
            }
            env.log("error", format!("❌ API call failed: {e}"));
            return fail(progress, &format!("API call failed: {e}"));
        }
    };
    if env.stopped_hard() {
        env.log("info", "⏹️ Image translation stopped after API call");
        progress.update(path, &hash, None, "cancelled", None);
        env.mark(row, "pending", "", None);
        return FileOutcome::Stopped;
    }
    if response.trim().is_empty() || response.trim() == "[IMAGE TRANSLATION FAILED]" {
        env.log("error", "❌ Image translation failed - no text extracted from image");
        return fail(progress, "No text extracted");
    }
    env.log("info", "✅ Received translation from API");

    // a generated picture as a data URL (gpt-image models)
    if let Some(rest) = response.strip_prefix("data:image/") {
        if let Some((header, data)) = rest.split_once(',') {
            let ext = header.split(';').next().unwrap_or("png").to_ascii_lowercase();
            let ext = if ext == "jpeg" { "jpg".to_string() } else { ext };
            if let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(data.trim()) {
                let target = output_dir.join(format!("{base}_generated.{ext}"));
                if std::fs::write(&target, decoded).is_ok() {
                    env.log("info", format!("✅ Generated image decoded and saved: {}", target.file_name().unwrap_or_default().to_string_lossy()));
                    progress.update(path, &hash, Some(&target), "completed", None);
                    env.mark(row, "completed", model, Some(&target.to_string_lossy()));
                    env.log("info", format!("💾 Image saved to: {}", target.display()));
                    return FileOutcome::Done;
                }
            }
            env.log("warn", "⚠️ Failed to decode base64 image — saving as text");
        }
    }
    // a generated picture / clip the provider saved
    if let Some(generated) = glossarion_providers::media_output::generated_media_path(&response) {
        if generated.exists() {
            let ext = generated.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
            let target = output_dir.join(format!("response_{file_index:03}_{base}{ext}"));
            let moved = std::fs::rename(&generated, &target)
                .or_else(|_| std::fs::copy(&generated, &target).map(|_| { let _ = std::fs::remove_file(&generated); }));
            if moved.is_ok() {
                env.log("info", format!("✅ Generated media saved directly as: {}", target.file_name().unwrap_or_default().to_string_lossy()));
                progress.update(path, &hash, Some(&target), "completed", None);
                env.mark(row, "completed", model, Some(&target.to_string_lossy()));
                env.log("info", format!("💾 Image saved to: {}", target.display()));
                return FileOutcome::Done;
            }
        }
    }

    if !combined && !output_dir.join(&name).exists() {
        let _ = std::fs::copy(path, output_dir.join(&name));
    }
    let title = if skip_title_translation(env.config) {
        env.log("info", "⏭️ Skipping image title translation (setting enabled)");
        base.clone()
    } else if env.soft_stop.load(Ordering::SeqCst) {
        env.log("info", "⏹️ Graceful stop: saving the received translation without translating the title");
        base.clone()
    } else {
        env.log("info", "📝 Translating image title...");
        let (title_system, user) = title_request(env.config, &system, &base);
        let title_req = CompletionRequest {
            model: model.to_string(),
            system_prompt: title_system,
            messages: vec![ChatMessage { role: "user".into(), content: user }],
            temperature: Some(temperature),
            max_tokens: Some(max_tokens),
            ..Default::default()
        };
        match call(&title_req, format!("{}:title", row.key)).await {
            Ok(t) if !t.trim().is_empty() => t.trim().to_string(),
            Ok(_) => base.clone(),
            Err(_) if env.stopped_hard() => {
                env.log("info", "⏹️ Image title translation cancelled");
                base.clone()
            }
            Err(e) => {
                env.log("warn", format!("⚠️ Title translation failed: {e}"));
                base.clone()
            }
        }
    };
    let html_file = output_dir.join(response_html_name(file_index, &base));
    if let Err(e) = std::fs::write(&html_file, response_html(&title, &response)) {
        env.log("error", format!("❌ Error processing image: {e}"));
        return fail(progress, &e.to_string());
    }
    progress.update(path, &hash, Some(&html_file), "completed", None);
    env.mark(row, "completed", model, Some(&html_file.to_string_lossy()));
    let preview: String = response.chars().take(200).collect();
    env.log("info", "📝 Translation preview:");
    env.log("info", if response.chars().count() > 200 { format!("{preview}...") } else { preview });
    env.log("info", format!("✅ Translation saved to: {}", html_file.display()));
    env.log("info", format!("📁 Output directory: {}", output_dir.display()));
    FileOutcome::Done
}

/// One book an import of media files creates.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaImport {
    pub title: String,
    /// The book's source path (the library key): the first file.
    pub source: PathBuf,
    /// The path the output folder is named after (its stem): the file itself, or for several files
    /// `<folder>/<folder name>.media`, so the combined folder is named after the first file's folder as
    /// in PySide6 (beside the files, or under the Output Directory).
    pub folder_basis: PathBuf,
    pub files: Vec<PathBuf>,
}

/// Plan an import of media files: one file = a book of its own; several = one book named after
/// their folder.
pub fn plan_import(files: &[PathBuf]) -> Option<MediaImport> {
    let first = files.first()?.clone();
    if files.len() == 1 {
        return Some(MediaImport { title: base_name(&first), source: first.clone(), folder_basis: first, files: files.to_vec() });
    }
    let parent = first.parent().map(Path::to_path_buf).unwrap_or_default();
    let title = parent.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| base_name(&first));
    let folder_basis = parent.join(format!("{title}.media"));
    Some(MediaImport { title, source: first, folder_basis, files: files.to_vec() })
}

/// The chapter rows of a media book: one per file, `subtitle` = the file name, `source_href` = its
/// path, `output_file` = the HTML page PySide6 writes for it.
pub fn chapter_rows(book_id: &str, files: &[PathBuf]) -> Vec<ChapterProgress> {
    files
        .iter()
        .enumerate()
        .map(|(i, f)| ChapterProgress {
            book_id: book_id.to_string(),
            key: (i + 1).to_string(),
            spine_index: i as i64,
            title: base_name(f),
            subtitle: f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            source_href: f.to_string_lossy().into_owned(),
            output_file: response_html_name(i + 1, &base_name(f)),
            status: "pending".into(),
            previous_status: String::new(),
            model: String::new(),
            key_identifier: String::new(),
            chunks: 1,
            qa_failed: false,
            qa_issues: Vec::new(),
            qa_issue_previews: Vec::new(),
            content_hash: String::new(),
            refinement_status: String::new(),
            refinement_model: String::new(),
            refined_at: None,
            refinement_error: String::new(),
            unrefined_backup_file: String::new(),
            qa_ignored: false,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;

    fn store(pairs: &[(&str, Value)]) -> (tempfile::TempDir, ConfigStore) {
        let dir = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::new(Db::open(&dir.path().join("t.db")).unwrap());
        let mut m = serde_json::Map::new();
        for (k, v) in pairs {
            m.insert((*k).to_string(), v.clone());
        }
        cfg.patch(&m).unwrap();
        (dir, cfg)
    }

    #[test]
    fn media_files_are_recognised() {
        for f in ["a.PNG", "b.jpeg", "c.webp", "d.gif", "e.mp4", "f.MOV", "g.mkv", "h.webm", "i.avi", "j.jxl"] {
            assert!(is_media_path(Path::new(f)), "{f}");
        }
        assert!(!is_media_path(Path::new("a.epub")) && !is_media_path(Path::new("a.html")));
        assert!(is_video_path(Path::new("x.Mp4")) && !is_video_path(Path::new("x.png")));
        assert_eq!(sniff_mime(b"\x89PNG\r\n\x1a\n"), "image/png");
        assert_eq!(sniff_mime(b"\0\0\0\x20ftypisom"), "video/mp4");
        assert_eq!(sniff_mime(b"\0\0\0\x18ftypmp42"), "video/mp4");
        assert_eq!(sniff_mime(&[0x1a, 0x45, 0xdf, 0xa3, 1]), "video/webm");
        assert_eq!(sniff_mime(b"RIFF\0\0\0\0AVI LIST"), "video/x-msvideo");
        assert_eq!(sniff_mime(b"RIFF\0\0\0\0WEBPVP8 "), "image/webp");
        assert_eq!(sniff_mime(b"GIF89a"), "image/gif");
        assert_eq!(sniff_mime(b"\xff\xd8\xff"), "image/jpeg");
    }

    #[test]
    fn html_page_is_pyside6s_template() {
        let html = response_html("Page 1", "<p>Hello</p>");
        let expected = "<!DOCTYPE html>\n    <html>\n    <head>\n        <meta charset=\"utf-8\"/>\n        <title>Page 1</title>\n        <style>\n            body { \n                font-family: Arial, sans-serif; \n                line-height: 1.6; \n                margin: 40px;\n                max-width: 800px;\n            }\n            h1 {\n                color: #333;\n                border-bottom: 2px solid #0066cc;\n                padding-bottom: 10px;\n            }\n        </style>\n    </head>\n    <body>\n        <h1>Page 1</h1>\n        <p>Hello</p>\n    </body>\n    </html>";
        assert_eq!(html, expected);
        assert_eq!(response_html_name(3, "scan 01"), "response_003_scan 01.html");
    }

    #[test]
    fn progress_file_skips_finished_and_retries_deleted_outputs() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        let img = tmp.path().join("page.png");
        std::fs::write(&img, b"\x89PNG data").unwrap();
        let hash = ImageProgress::content_hash(&img).unwrap();
        assert_eq!(hash.len(), 64);
        let mut p = ImageProgress::load(&out);
        assert_eq!(p.check(&img, &hash), ImageStatus::Translate);
        let html = out.join("response_001_page.html");
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(&html, "x").unwrap();
        p.update(&img, &hash, Some(&html), "completed", None);
        // a new manager reads the same file
        let mut p = ImageProgress::load(&out);
        assert_eq!(p.prog["version"], "1.0");
        assert_eq!(p.prog["content_hashes"][&hash]["original_name"], "page.png");
        assert!(matches!(p.check(&img, &hash), ImageStatus::Skip { done: true, .. }));
        std::fs::remove_file(&html).unwrap();
        assert_eq!(p.check(&img, &hash), ImageStatus::Translate);
        assert_eq!(p.prog["images"][&hash]["status"], "file_deleted");
        p.update(&img, &hash, None, "skipped_cover", None);
        assert!(matches!(p.check(&img, &hash), ImageStatus::Skip { done: false, .. }));
        p.update(&img, &hash, None, "error", Some("boom"));
        assert_eq!(p.check(&img, &hash), ImageStatus::Translate);
        // "Mark as Skipped" and the images/ folder
        p.prog["skip_page.png"] = json!({"status": "skipped"});
        assert!(matches!(p.check(&img, &hash), ImageStatus::Skip { .. }));
        p.prog.as_object_mut().unwrap().remove("skip_page.png");
        std::fs::create_dir_all(out.join("images")).unwrap();
        std::fs::write(out.join("images").join("page.png"), b"x").unwrap();
        assert_eq!(p.check(&img, &hash), ImageStatus::Skip { reason: "Image in skipped folder".into(), done: false });
    }

    #[test]
    fn title_requests_and_the_skip_setting() {
        let (_d, cfg) = store(&[]);
        assert!(skip_title_translation(&cfg), "PySide6 default: skip");
        let (system, user) = title_request(&cfg, "SYS", "표지");
        assert_eq!(
            system,
            "Translate this book title to English while retaining any acronyms. Do not output anything other than the translated text."
        );
        assert_eq!(user, "표지");
        let (_d2, cfg2) = store(&[
            ("skip_image_title_translation", json!(false)),
            ("book_title_system_prompt", json!("")),
            ("book_title_prompt", json!("Title in {target_lang}:")),
            ("output_language", json!("French")),
        ]);
        assert!(!skip_title_translation(&cfg2));
        let (system, user) = title_request(&cfg2, "SYS", "표지");
        assert_eq!(system, "SYS", "a blank title system prompt is the translation system prompt");
        assert_eq!(user, "Title in French:\n\n표지");
    }

    #[test]
    fn imports_group_several_files_into_one_book() {
        assert!(plan_import(&[]).is_none());
        let one = vec![PathBuf::from("/in/scan.png")];
        let plan = plan_import(&one).unwrap();
        assert_eq!(plan.title, "scan");
        assert_eq!((plan.source.clone(), plan.folder_basis.clone()), (one[0].clone(), one[0].clone()));
        let many = vec![PathBuf::from("/in/My Comic/01.png"), PathBuf::from("/in/My Comic/02.mp4")];
        let plan = plan_import(&many).unwrap();
        assert_eq!(plan.title, "My Comic");
        assert_eq!((plan.source.clone(), plan.folder_basis.clone()), (many[0].clone(), PathBuf::from("/in/My Comic/My Comic.media")));
        assert_eq!(plan.files.len(), 2);
        let rows = chapter_rows("b1", &many);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].key, "2");
        assert_eq!(rows[1].subtitle, "02.mp4");
        assert_eq!(rows[1].output_file, "response_002_02.html");
        assert!(is_media_book(&rows));
        let mut mixed = rows.clone();
        mixed[0].source_href = "/in/a.html".into();
        assert!(!is_media_book(&mixed) && !is_media_book(&[]));
    }
}
