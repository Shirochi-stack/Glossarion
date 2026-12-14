//! Translation of the images inside EPUB chapters (`src/image_translator.py`, the image part of
//! `TransateKRtoEN.py`) and vision OCR of image-only books (`vision_ocr_source_epub.py`).
//!
//! Each `<img>` of a chapter goes to a vision model through the shared dispatcher. Tall images are
//! cut into overlapping chunks. In "vision" output mode the chunks are read first (OCR prompts) and the
//! text is then translated; otherwise the model reads and translates in one request. Every prompt is a
//! setting whose default is Python's wording.

use crate::manga_pipeline::{attachment, PageEnv};
use crate::manga_vision::slice_ranges;
use anyhow::{anyhow, Result};
use glossarion_core::config::ConfigStore;
use regex::Regex;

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
        }
    }
}

/// `[start, end)` rows of each chunk of an image `height` pixels tall.
pub fn chunk_ranges(height: u32, s: &ImageSettings) -> Vec<(u32, u32)> {
    if s.chunk_height == 0 || height <= s.chunk_height {
        return vec![(0, height)];
    }
    let pct = (s.chunk_height as f32 * s.overlap_percent / 100.0).round() as u32;
    slice_ranges(height, s.chunk_height, pct.max(s.min_overlap_px))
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

/// Read and translate one image's bytes; `None` when the image has no story text.
pub async fn translate_image_bytes(env: &PageEnv<'_>, s: &ImageSettings, bytes: &[u8], tag: &str) -> Result<Option<String>> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| anyhow!("cannot decode image {tag}: {e}"))?
        .to_rgb8();
    let (w, h) = img.dimensions();
    let ranges = chunk_ranges(h, s);
    let total = ranges.len();
    let max_tokens = Some(env.settings.output_token_limit(env.config).unwrap_or(8192));
    let language = env.settings.target_language.clone();
    let main_prompt = crate::manga_pipeline::apply_language(
        &glossarion_core::profiles::apply_split_marker_instruction(
            &glossarion_core::profiles::active_system_prompt(env.config),
            "",
        ),
        &language,
    );
    let glossary = env
        .glossary
        .format_glossary_prompt(env.book_id, "", None, 12_000, true)
        .map(|g| g.prompt_block)
        .unwrap_or_default();
    let system = format!("{main_prompt}{glossary}");
    let format = "png";

    let mut pieces: Vec<String> = Vec::new();
    for (i, (y0, y1)) in ranges.iter().enumerate() {
        if env.cancel.is_cancelled() {
            return Err(anyhow!("stopped"));
        }
        let chunk = image::imageops::crop_imm(&img, 0, *y0, w, y1 - y0).to_image();
        let att = attachment(&chunk, format, env.settings)?;
        let chunk_tag = format!("{tag}#{}", i + 1);
        let pairs = [
            ("chunk_idx", (i + 1).to_string()),
            ("total_chunks", total.to_string()),
            ("context", String::new()),
        ];
        if s.vision_mode {
            let user = fill(&s.ocr_user_prompt, &[("context", String::new())]);
            let raw = env
                .call("image_translate", &chunk_tag, &s.ocr_prompt, &user, vec![att], max_tokens)
                .await?;
            let ocr = glossarion_providers::adapter::strip_thinking_tags(&raw).trim().to_string();
            if !is_ocr_no(&ocr) {
                pieces.push(ocr);
            }
        } else {
            let user = fill(&s.chunk_prompt, &pairs);
            let raw = env
                .call("image_translate", &chunk_tag, &system, &user, vec![att], max_tokens)
                .await?;
            let text = glossarion_providers::adapter::strip_thinking_tags(&raw).trim().to_string();
            if !text.is_empty() {
                pieces.push(text);
            }
        }
    }
    if pieces.is_empty() {
        return Ok(None);
    }
    let joined = pieces.join("\n\n");
    if !s.vision_mode || s.skip_translation {
        return Ok(Some(joined));
    }
    let context = if total > 1 {
        fill(
            &s.combined_context_prompt,
            &[
                ("chunk_count", total.to_string()),
                ("ocr_overlap_instruction", DEFAULT_VISION_OCR_OVERLAP_INSTRUCTION.to_string()),
            ],
        )
    } else {
        String::new()
    };
    let user = fill(&s.translation_user_prompt, &[("context", context), ("ocr_text", joined)]);
    let raw = env
        .call("image_translate", &format!("{tag}#translate"), &system, &user, Vec::new(), max_tokens)
        .await?;
    let text = glossarion_providers::adapter::strip_thinking_tags(&raw).trim().to_string();
    Ok(if text.is_empty() { None } else { Some(text) })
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

/// Translate every `<img>` of a chapter. `read_image` turns the `src` into the image's bytes.
/// Returns the new HTML and how many images got a translation.
pub async fn translate_chapter_images<F>(
    env: &PageEnv<'_>,
    s: &ImageSettings,
    html: &str,
    chapter: &str,
    read_image: F,
) -> Result<(String, usize)>
where
    F: Fn(&str) -> Option<Vec<u8>>,
{
    let img_re = Regex::new(r#"(?is)<img\b[^>]*>"#).map_err(|e| anyhow!("{e}"))?;
    let src_re = Regex::new(r#"(?is)\bsrc\s*=\s*["']([^"']+)["']"#).map_err(|e| anyhow!("{e}"))?;
    let keep_image = env.config.get_bool_any(&["vision_ocr_keep_images"], !s.vision_mode);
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
        match translate_image_bytes(env, s, &bytes, &format!("{chapter}:{src}")).await {
            Ok(Some(text)) => {
                out.push_str(&translation_html(tag, &text, keep_image));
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

    #[test]
    fn fills_placeholders() {
        assert_eq!(fill("a {x} b {y}", &[("x", "1".into()), ("y", "2".into())]), "a 1 b 2");
    }
}
