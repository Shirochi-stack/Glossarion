use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileChapter {
    pub id: String,
    pub title: String,
    pub html: String,
    /// The chapter's untranslated title (TOC deduplication compares these unless
    /// `deduplicate_toc_use_translated` is on). Empty means `title`.
    #[serde(default)]
    pub source_title: String,
}

/// How the EPUB is built (the `epub_*`, navigation, cover, gallery and repair settings; defaults are
/// Glossarion's).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EpubBuildOptions {
    /// `force_ncx_only`: navigation from `toc.ncx` only, no `nav.xhtml` (the package stays EPUB 3.0,
    /// as PySide6's ebooklib writer always writes it).
    pub force_ncx_only: bool,
    /// `epub_layout_mode`: `auto`, `epub2` (chapters in `OEBPS/Text/`) or `epub3` (flat `OEBPS/`).
    pub layout_mode: String,
    /// `attach_css_to_chapters`: the loaded CSS file (`epub_css_override_path`) is only used when on.
    pub attach_css_to_chapters: bool,
    /// `epub_use_html_method`: void tags are written as `<br>` instead of `<br/>`.
    pub use_html_method: bool,
    /// `disable_epub_gallery`.
    pub disable_gallery: bool,
    /// `disable_automatic_cover_creation`.
    pub disable_automatic_cover: bool,
    /// `skip_unreferenced_epub_images`.
    pub skip_unreferenced_images: bool,
    /// `fix_empty_attr_tags_epub`.
    pub fix_empty_attr_tags: bool,
    /// `fix_stray_p_gt_epub`.
    pub fix_stray_p_gt: bool,
    /// `deduplicate_toc`.
    pub deduplicate_toc: bool,
    /// `deduplicate_toc_use_translated`: deduplicate on the translated titles instead of the source ones.
    pub deduplicate_toc_use_translated: bool,
    /// `Interactive_Images/glossarion_interactive.css` of the book when `interactive_css_enabled` is on.
    pub interactive_css: Option<PathBuf>,
    /// `enable_image_compression`: the book's images become WebP (`_compress_images` of
    /// `epub_converter.py`).
    pub compress_images: bool,
    /// `image_compression_quality`: WebP quality of the compressed images.
    pub compression_quality: u8,
    /// `exclude_cover_compression`: the cover keeps its format.
    pub exclude_cover_compression: bool,
    /// `exclude_gif_compression`: GIF images are left out of the compression.
    pub exclude_gif_compression: bool,
    /// Worker threads that prepare the chapter pages (`enable_parallel_extraction` /
    /// `extraction_workers`; 1 = one after another).
    pub workers: usize,
}

impl Default for EpubBuildOptions {
    fn default() -> Self {
        Self {
            force_ncx_only: true,
            layout_mode: "auto".into(),
            attach_css_to_chapters: false,
            use_html_method: false,
            disable_gallery: true,
            disable_automatic_cover: true,
            skip_unreferenced_images: false,
            fix_empty_attr_tags: false,
            fix_stray_p_gt: false,
            deduplicate_toc: false,
            deduplicate_toc_use_translated: false,
            interactive_css: None,
            compress_images: false,
            compression_quality: 80,
            exclude_cover_compression: true,
            exclude_gif_compression: true,
            workers: 1,
        }
    }
}

/// Glossarion's extraction worker count: `extraction_workers` (default half the CPU cores,
/// 2..8) when Enable Parallel Processing (`enable_parallel_extraction`) is on, else 1.
pub fn extraction_workers(cfg: &crate::config::ConfigStore) -> usize {
    if !cfg.get_bool_any(&["enable_parallel_extraction"], true) {
        return 1;
    }
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let default = (cpus / 2).clamp(2, 8) as u64;
    cfg.get_u64_any(&["extraction_workers"], default).clamp(1, 64) as usize
}

/// Run `f` over `items` on up to `workers` threads; results keep the input order.
fn parallel_map<T: Sync, R: Send>(items: &[T], workers: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let workers = workers.clamp(1, items.len().max(1));
    if workers == 1 {
        return items.iter().map(&f).collect();
    }
    let size = items.len().div_ceil(workers);
    let f = &f;
    std::thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(size)
            .map(|chunk| s.spawn(move || chunk.iter().map(f).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("chapter worker panicked"))
            .collect()
    })
}

impl EpubBuildOptions {
    /// Read the settings of a book. `output_dir` is the book's output folder (it holds
    /// `Interactive_Images/`).
    pub fn from_config(cfg: &crate::config::ConfigStore, output_dir: &Path) -> Self {
        let d = Self::default();
        let interactive_enabled = cfg.get_bool_any(&["interactive_css_enabled"], false);
        let css = output_dir
            .join("Interactive_Images")
            .join("glossarion_interactive.css");
        Self {
            force_ncx_only: cfg.get_bool_any(&["force_ncx_only"], d.force_ncx_only),
            layout_mode: cfg
                .get_str("epub_layout_mode")
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| matches!(s.as_str(), "auto" | "epub2" | "epub3"))
                .unwrap_or(d.layout_mode),
            attach_css_to_chapters: cfg
                .get_bool_any(&["attach_css_to_chapters"], d.attach_css_to_chapters),
            use_html_method: cfg.get_bool_any(&["epub_use_html_method"], d.use_html_method),
            disable_gallery: cfg.get_bool_any(&["disable_epub_gallery"], d.disable_gallery),
            disable_automatic_cover: cfg
                .get_bool_any(&["disable_automatic_cover_creation"], d.disable_automatic_cover),
            skip_unreferenced_images: cfg
                .get_bool_any(&["skip_unreferenced_epub_images"], d.skip_unreferenced_images),
            fix_empty_attr_tags: cfg
                .get_bool_any(&["fix_empty_attr_tags_epub"], d.fix_empty_attr_tags),
            fix_stray_p_gt: cfg.get_bool_any(&["fix_stray_p_gt_epub"], d.fix_stray_p_gt),
            deduplicate_toc: cfg.get_bool_any(&["deduplicate_toc"], d.deduplicate_toc),
            deduplicate_toc_use_translated: cfg.get_bool_any(
                &["deduplicate_toc_use_translated"],
                d.deduplicate_toc_use_translated,
            ),
            interactive_css: (interactive_enabled && css.is_file()).then_some(css),
            compress_images: cfg.get_bool_any(&["enable_image_compression"], d.compress_images),
            compression_quality: cfg
                .get_u64_any(&["image_compression_quality"], d.compression_quality as u64)
                .clamp(1, 100) as u8,
            exclude_cover_compression: cfg
                .get_bool_any(&["exclude_cover_compression"], d.exclude_cover_compression),
            exclude_gif_compression: cfg
                .get_bool_any(&["exclude_gif_compression"], d.exclude_gif_compression),
            workers: extraction_workers(cfg),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompileEpubRequest {
    pub title: String,
    pub author: String,
    pub language: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub subjects: Vec<String>,
    #[serde(default)]
    pub publisher: String,
    pub cover_path: Option<PathBuf>,
    #[serde(default)]
    pub source_epub: Option<PathBuf>,
    #[serde(default)]
    pub custom_css_path: Option<PathBuf>,
    pub chapters: Vec<CompileChapter>,
    pub output_path: PathBuf,
    /// Extra images written to `assets/` (remote images downloaded to `<output>/images`).
    #[serde(default)]
    pub extra_assets: Vec<PathBuf>,
    #[serde(default)]
    pub options: EpubBuildOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpubValidationResult {
    pub valid: bool,
    pub results: Vec<String>,
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn strip_illegal_xml_chars(s: &str) -> String {
    s.chars()
        .filter(|&c| {
            let cp = c as u32;
            cp == 0x09
                || cp == 0x0A
                || cp == 0x0D
                || (0x20..=0xD7FF).contains(&cp)
                || (0xE000..=0xFFFD).contains(&cp)
                || (0x10000..=0x10FFFF).contains(&cp)
        })
        .collect()
}

const BOOK_WRAPPER_OPEN: &str = "<div class=\"glx-book\" data-glx=\"book\">";

/// `wrap_book_body` of Interactive Images: the body content goes inside the `glx-book` wrapper.
fn wrap_book_body(body: &str) -> String {
    if body.contains(BOOK_WRAPPER_OPEN) {
        body.to_string()
    } else {
        format!("{BOOK_WRAPPER_OPEN}{body}</div>")
    }
}

/// `<img src>` / `<image href>` of the source book point into `assets/` of the compiled book.
fn rewrite_asset_attr(re_src: &str, attrs: &str, prefix: &str) -> String {
    match regex::Regex::new(re_src) {
        Ok(src_re) => src_re
            .replace(attrs, |sc: &regex::Captures| {
                let url = &sc[2];
                if url.starts_with("http://") || url.starts_with("https://") || url.starts_with("data:") {
                    sc[0].to_string()
                } else {
                    let base = Path::new(url)
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| url.to_string());
                    format!("{}{prefix}assets/{}{}", &sc[1], base, &sc[3])
                }
            })
            .into_owned(),
        Err(_) => attrs.to_string(),
    }
}

/// Normalize HTML into strict EPUB 3 XHTML: strip illegal XML control chars,
/// escape bare `&`, self-close void tags (`<br/>`, `<hr/>`, `<img/>`), and rewrite `<img src>` to `assets/`.
/// `up` is `../` when the chapter lives in `Text/`; `html_method` keeps void tags unclosed.
fn normalize_xhtml(raw: &str, rewrite_assets: bool, up: &str, html_method: bool) -> String {
    let mut s = strip_illegal_xml_chars(raw);
    // Extract inner body if full HTML document was passed
    if let Some(re) = regex::Regex::new(r"(?is)<body\b[^>]*>(.*)</body>").ok() {
        if let Some(cap) = re.captures(&s) {
            s = cap[1].to_string();
        }
    }
    // Escape bare `&` not followed by an entity or numeric ref
    if let Ok(re) = regex::Regex::new(r"&(?:[a-zA-Z][a-zA-Z0-9]+|#[0-9]+|#x[0-9a-fA-F]+);") {
        let mut out = String::with_capacity(s.len() + 32);
        let mut last = 0usize;
        for (idx, _) in s.match_indices('&') {
            out.push_str(&s[last..idx]);
            if re.find(&s[idx..]).map(|m| m.start() == 0).unwrap_or(false) {
                out.push('&');
            } else {
                out.push_str("&amp;");
            }
            last = idx + 1;
        }
        out.push_str(&s[last..]);
        s = out;
    }
    // Self-close void tags (<br>, <hr>, <img ...>); the HTML method leaves them as they are
    if !html_method {
        if let Ok(re) = regex::Regex::new(r"(?i)<(br|hr)(\s[^>]*)?>") {
            s = re
                .replace_all(&s, |c: &regex::Captures| {
                    let attrs = c.get(2).map(|m| m.as_str()).unwrap_or("");
                    if attrs.trim_end().ends_with('/') {
                        c[0].to_string()
                    } else {
                        format!("<{}{attrs}/>", &c[1])
                    }
                })
                .into_owned();
        }
    }
    if let Ok(re) = regex::Regex::new(r#"(?is)<img\b([^>]*)>"#) {
        s = re
            .replace_all(&s, |c: &regex::Captures| {
                let mut attrs = c[1].to_string();
                if rewrite_assets {
                    attrs = rewrite_asset_attr(r#"(?i)(\bsrc\s*=\s*["'])([^"']+)(["'])"#, &attrs, up);
                }
                if html_method || attrs.trim_end().ends_with('/') {
                    format!("<img{attrs}>")
                } else {
                    format!("<img{attrs}/>")
                }
            })
            .into_owned();
    }
    if let Ok(re) = regex::Regex::new(r#"(?is)<image\b([^>]*)>"#) {
        s = re
            .replace_all(&s, |c: &regex::Captures| {
                let mut attrs = c[1].to_string();
                if rewrite_assets {
                    attrs = rewrite_asset_attr(
                        r#"(?i)(\b(?:xlink:)?href\s*=\s*["'])([^"']+)(["'])"#,
                        &attrs,
                        up,
                    );
                }
                if attrs.trim_end().ends_with('/') {
                    format!("<image{attrs}>")
                } else {
                    format!("<image{attrs}/>")
                }
            })
            .into_owned();
    }
    s
}

struct WrapOptions<'a> {
    rewrite_assets: bool,
    /// `""` or `"../"`: the way from the chapter file to the book's root folder.
    up: &'a str,
    html_method: bool,
    interactive: bool,
    lang: &'a str,
}

fn wrap_xhtml(title: &str, body_or_html: &str, o: &WrapOptions) -> String {
    let mut body = normalize_xhtml(body_or_html, o.rewrite_assets, o.up, o.html_method);
    if o.interactive {
        body = wrap_book_body(body.trim());
    }
    let interactive_link = if o.interactive {
        format!(
            "\n  <link rel=\"stylesheet\" type=\"text/css\" href=\"{}glossarion_interactive.css\"/>",
            o.up
        )
    } else {
        String::new()
    };
    let lang = xml_escape(if o.lang.trim().is_empty() { "en" } else { o.lang.trim() });
    format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" lang="{lang}" xml:lang="{lang}">
<head>
  <meta charset="utf-8"/>
  <title>{}</title>
  <link rel="stylesheet" type="text/css" href="{}style.css"/>{interactive_link}
</head>
<body>
{}
</body>
</html>
"#,
        xml_escape(title),
        o.up,
        body.trim()
    )
}

/// The Interactive Images pictures a chapter shows (`src="Interactive_Images/NAME"`, files in
/// `picture_dir`): the chapter with those sources pointed at `{up}assets/NAME`, and the names. A
/// source whose file is missing stays as it is.
pub fn embed_interactive_pictures(html: &str, picture_dir: &Path, up: &str) -> (String, Vec<String>) {
    let Ok(re) = regex::Regex::new(r#"(?i)(\bsrc\s*=\s*["'])Interactive_Images/([^"'/\\]+)(["'])"#) else {
        return (html.to_string(), Vec::new());
    };
    let mut names: Vec<String> = Vec::new();
    let out = re.replace_all(html, |c: &regex::Captures| {
        let name = c[2].to_string();
        let lc = name.to_ascii_lowercase();
        if asset_media_type(&lc).map_or(true, |m| !m.starts_with("image/")) || !picture_dir.join(&name).is_file() {
            return c[0].to_string();
        }
        if !names.contains(&name) {
            names.push(name.clone());
        }
        format!("{}{up}assets/{name}{}", &c[1], &c[3])
    });
    (out.into_owned(), names)
}

/// The media type of an Interactive Images narration file (PySide6 `AUDIO_MEDIA_TYPES`).
pub fn audio_media_type(lc_name: &str) -> Option<&'static str> {
    let ext = lc_name.rsplit_once('.').map(|(_, e)| e)?;
    Some(match ext {
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "ogg" => "audio/ogg",
        "m4a" => "audio/mp4",
        "opus" => "audio/ogg",
        "flac" => "audio/flac",
        "aac" => "audio/aac",
        _ => return None,
    })
}

/// The narration files a chapter plays (`src="Interactive_Images/audio/NAME"`, files in
/// `audio_dir`): the chapter with those sources pointed at `{up}Interactive_Images/audio/NAME` (where
/// the book keeps them, as PySide6's compile does), and the names. A missing file stays as it is.
pub fn embed_interactive_audio(html: &str, audio_dir: &Path, up: &str) -> (String, Vec<String>) {
    let Ok(re) = regex::Regex::new(r#"(?i)(\bsrc\s*=\s*["'])Interactive_Images/audio/([^"'/\\]+)(["'])"#) else {
        return (html.to_string(), Vec::new());
    };
    let mut names: Vec<String> = Vec::new();
    let out = re.replace_all(html, |c: &regex::Captures| {
        let name = c[2].to_string();
        if audio_media_type(&name.to_ascii_lowercase()).is_none() || !audio_dir.join(&name).is_file() {
            return c[0].to_string();
        }
        if !names.contains(&name) {
            names.push(name.clone());
        }
        format!("{}{up}Interactive_Images/audio/{name}{}", &c[1], &c[3])
    });
    (out.into_owned(), names)
}

/// `_compress_single_image` of `epub_converter.py`: a raster image becomes WebP at the compression
/// quality (transparency kept). `None` keeps the image as it is: compression off for it (the cover
/// or a GIF when those are excluded), an SVG, or an image that cannot be decoded. A GIF that is not
/// excluded keeps its bytes (Python only re-saves it in place with `optimize=True`).
fn compress_epub_image(bytes: &[u8], base: &str, opts: &EpubBuildOptions, is_cover: bool) -> Option<(Vec<u8>, String)> {
    let lc = base.to_ascii_lowercase();
    if !opts.compress_images || (is_cover && opts.exclude_cover_compression) {
        return None;
    }
    if lc.ends_with(".gif") || lc.ends_with(".svg") || asset_media_type(&lc).map(|m| !m.starts_with("image/")).unwrap_or(true) {
        return None;
    }
    let img = image::load_from_memory(bytes).ok()?;
    let keep_alpha = crate::image_codec::has_alpha(&img);
    let out = crate::image_codec::encode_webp(&img, Some(opts.compression_quality as f32), keep_alpha).ok()?;
    let stem = base.rsplit_once('.').map(|(s, _)| s).unwrap_or(base);
    Some((out, format!("{stem}.webp")))
}

/// Point the `assets/` references of a chapter at the renamed (compressed) images.
fn rename_asset_refs(xhtml: &str, renamed: &[(String, String)]) -> String {
    let mut out = xhtml.to_string();
    for (old, new) in renamed {
        out = out.replace(&format!("assets/{old}"), &format!("assets/{new}"));
    }
    out
}

fn asset_media_type(lc_name: &str) -> Option<&'static str> {
    if lc_name.ends_with(".jpg") || lc_name.ends_with(".jpeg") {
        Some("image/jpeg")
    } else if lc_name.ends_with(".png") {
        Some("image/png")
    } else if lc_name.ends_with(".webp") {
        Some("image/webp")
    } else if lc_name.ends_with(".gif") {
        Some("image/gif")
    } else if lc_name.ends_with(".svg") {
        Some("image/svg+xml")
    } else if lc_name.ends_with(".woff2") {
        Some("font/woff2")
    } else if lc_name.ends_with(".woff") {
        Some("font/woff")
    } else if lc_name.ends_with(".ttf") {
        Some("font/ttf")
    } else if lc_name.ends_with(".otf") {
        Some("font/otf")
    } else {
        None
    }
}

/// `epub2` puts chapters in `OEBPS/Text/`; `auto` follows the source EPUB.
fn use_text_folder(layout_mode: &str, source_epub: Option<&Path>) -> bool {
    match layout_mode {
        "epub2" => true,
        "epub3" => false,
        _ => source_epub
            .and_then(|p| crate::epub::inspect_epub(p).ok())
            .map(|m| {
                m.spine.iter().any(|c| {
                    let h = c.href.replace('\\', "/");
                    h.starts_with("Text/") || h.starts_with("text/")
                })
            })
            .unwrap_or(false),
    }
}

const DEFAULT_CSS: &[u8] = b"body { font-family: Georgia, serif; line-height: 1.65; margin: 1.2em; }\nh1, h2 { font-family: sans-serif; }\np { margin: 0 0 0.9em 0; }\n";

/// Compile chapters (and optional cover) into an EPUB 3.0 archive. Like PySide6 (ebooklib always writes
/// `<package version="3.0">` with `dcterms:modified`), the layout mode and `force_ncx_only` only choose
/// the folder layout and whether `nav.xhtml` is written; `toc.ncx` is always there.
pub fn compile_epub(req: &CompileEpubRequest) -> Result<PathBuf> {
    let opts = &req.options;
    if let Some(parent) = req.output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(&req.output_path)
        .with_context(|| format!("Creating EPUB {}", req.output_path.display()))?;
    let mut zip = ZipWriter::new(file);

    // 1. mimetype MUST be first and Stored (uncompressed) per EPUB spec.
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    zip.start_file("mimetype", stored)?;
    zip.write_all(b"application/epub+zip")?;

    let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

    // 2. META-INF/container.xml
    zip.start_file("META-INF/container.xml", deflated)?;
    zip.write_all(
        br#"<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"#,
    )?;

    let source_epub = req.source_epub.as_deref().filter(|p| p.is_file());
    let text_folder = use_text_folder(&opts.layout_mode, source_epub);
    let (dir_prefix, up) = if text_folder { ("Text/", "../") } else { ("", "") };
    let ncx_only = opts.force_ncx_only || text_folder;

    // 3. Stylesheet: the loaded CSS replaces the default only with "Attach CSS to Chapters" on
    let css_bytes = req
        .custom_css_path
        .as_deref()
        .filter(|p| opts.attach_css_to_chapters && p.is_file())
        .and_then(|p| std::fs::read(p).ok())
        .unwrap_or_else(|| DEFAULT_CSS.to_vec());
    zip.start_file("OEBPS/style.css", deflated)?;
    zip.write_all(&css_bytes)?;
    let interactive_css = opts
        .interactive_css
        .as_deref()
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(p).ok());
    if let Some(bytes) = &interactive_css {
        zip.start_file("OEBPS/glossarion_interactive.css", deflated)?;
        zip.write_all(bytes)?;
    }

    // Text the images are looked up in when unreferenced images are skipped
    let referenced_text: String = if opts.skip_unreferenced_images {
        let mut t = String::from_utf8_lossy(&css_bytes).to_ascii_lowercase();
        for ch in &req.chapters {
            t.push_str(&ch.html.to_ascii_lowercase());
        }
        t
    } else {
        String::new()
    };

    // 3b. Carry over original EPUB images/fonts from source_epub if provided
    let mut asset_manifest = String::new();
    let mut asset_names: Vec<String> = Vec::new();
    let mut seen_assets = std::collections::HashSet::new();
    // Compressed images renamed to .webp: (old base name, new base name)
    let mut renamed_assets: Vec<(String, String)> = Vec::new();
    let source_cover_base: Option<String> = if opts.compress_images {
        source_epub
            .and_then(|p| crate::epub::inspect_epub(p).ok())
            .and_then(|m| m.cover_path)
            .and_then(|cp| Path::new(&cp).file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
    } else {
        None
    };
    if let Some(src_epub) = source_epub {
        if let Ok(src_file) = File::open(src_epub) {
            if let Ok(mut src_zip) = ZipArchive::new(src_file) {
                let mut asset_idx = 0usize;
                for i in 0..src_zip.len() {
                    if let Ok(mut entry) = src_zip.by_index(i) {
                        if entry.is_dir() {
                            continue;
                        }
                        let Ok(raw_name) = entry.name().map(|n| n.into_owned()) else {
                            continue;
                        };
                        let lc = raw_name.to_ascii_lowercase();
                        if let Some(mt) = asset_media_type(&lc) {
                            let base = Path::new(&raw_name)
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| format!("asset_{asset_idx}"));
                            if opts.skip_unreferenced_images
                                && !referenced_text.contains(&base.to_ascii_lowercase())
                            {
                                continue;
                            }
                            if !seen_assets.insert(base.to_ascii_lowercase()) {
                                continue;
                            }
                            let mut buf = Vec::new();
                            if std::io::Read::read_to_end(&mut entry, &mut buf).is_ok() {
                                let mut base = base;
                                let mut mt = mt;
                                if opts.compress_images {
                                    let is_cover = source_cover_base.as_deref() == Some(base.to_ascii_lowercase().as_str());
                                    if let Some((bytes, new_base)) = compress_epub_image(&buf, &base, opts, is_cover) {
                                        if new_base == base || seen_assets.insert(new_base.to_ascii_lowercase()) {
                                            if new_base != base {
                                                renamed_assets.push((base.clone(), new_base.clone()));
                                            }
                                            buf = bytes;
                                            base = new_base;
                                            mt = "image/webp";
                                        }
                                    }
                                }
                                let rel_href = format!("assets/{base}");
                                if zip
                                    .start_file(format!("OEBPS/{rel_href}"), deflated)
                                    .is_ok()
                                {
                                    let _ = zip.write_all(&buf);
                                    asset_idx += 1;
                                    asset_manifest.push_str(&format!(
                                        "    <item id=\"asset_{asset_idx}\" href=\"{}\" media-type=\"{mt}\"/>\n",
                                        xml_escape(&rel_href)
                                    ));
                                    if mt.starts_with("image/") {
                                        asset_names.push(base);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3c. Extra images (downloaded remote images)
    for path in &req.extra_assets {
        let Some(base) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        let Some(mt) = asset_media_type(&base.to_ascii_lowercase()) else {
            continue;
        };
        if !seen_assets.insert(base.to_ascii_lowercase()) {
            continue;
        }
        if let Ok(buf) = std::fs::read(path) {
            let rel_href = format!("assets/{base}");
            zip.start_file(format!("OEBPS/{rel_href}"), deflated)?;
            zip.write_all(&buf)?;
            asset_manifest.push_str(&format!(
                "    <item id=\"extra_asset_{}\" href=\"{}\" media-type=\"{mt}\"/>\n",
                asset_names.len() + seen_assets.len(),
                xml_escape(&rel_href)
            ));
            asset_names.push(base);
        }
    }

    // 4. Optional cover image (explicit path OR auto-extracted from source_epub)
    let mut cover_manifest = String::new();
    let mut cover_meta = String::new();
    let mut cover_file_name: Option<String> = None;
    let cover_bytes_ext: Option<(Vec<u8>, String)> = if let Some(cover) = &req.cover_path {
        if cover.is_file() {
            let ext = cover
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("jpg")
                .to_ascii_lowercase();
            std::fs::read(cover).ok().map(|b| (b, ext))
        } else {
            None
        }
    } else if let Some(src_epub) = source_epub {
        crate::epub::inspect_epub(src_epub)
            .ok()
            .and_then(|m| m.cover_path)
            .and_then(|cp| {
                let ext = Path::new(&cp)
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("jpg")
                    .to_ascii_lowercase();
                crate::epub::read_epub_entry_bytes(src_epub, &cp)
                    .ok()
                    .map(|b| (b, ext))
            })
    } else {
        None
    };

    let cover_bytes_ext = cover_bytes_ext.map(|(bytes, ext)| {
        match compress_epub_image(&bytes, &format!("cover.{ext}"), opts, true) {
            Some((webp, _)) => (webp, "webp".to_string()),
            None => (bytes, ext),
        }
    });
    if let Some((bytes, ext)) = cover_bytes_ext {
        let mime = match ext.as_str() {
            "png" => "image/png",
            "webp" => "image/webp",
            "gif" => "image/gif",
            _ => "image/jpeg",
        };
        let cover_name = format!("cover.{ext}");
        zip.start_file(format!("OEBPS/{cover_name}"), deflated)?;
        zip.write_all(&bytes)?;
        // PySide6 `_set_cover_image_metadata`: the cover-image property and the `cover` meta both
        cover_manifest = format!(
            "    <item id=\"cover-image\" href=\"{cover_name}\" media-type=\"{mime}\" properties=\"cover-image\"/>\n"
        );
        cover_meta = "    <meta name=\"cover\" content=\"cover-image\"/>\n".into();
        cover_file_name = Some(cover_name);
    }

    // 5. Chapters + manifest/spine/nav/ncx entries
    let rewrite_assets = source_epub.is_some() || !req.extra_assets.is_empty();
    let wrap_opts = WrapOptions {
        rewrite_assets,
        up,
        html_method: opts.use_html_method,
        interactive: interactive_css.is_some(),
        lang: &req.language,
    };
    let mut manifest_items = String::new();
    let mut spine_items = String::new();
    let mut nav_links = String::new();
    let mut ncx_points = String::new();
    let mut seen_titles = std::collections::HashSet::new();
    let mut nav_count = 0usize;
    // `dedup_key` is the source title unless `deduplicate_toc_use_translated` (exact match, as Glossarion)
    let mut add_nav = |href: &str, title: &str, dedup_key: &str, nav_links: &mut String, ncx_points: &mut String| {
        if opts.deduplicate_toc && !seen_titles.insert(dedup_key.trim().to_string()) {
            return;
        }
        nav_count += 1;
        let esc_title = xml_escape(title);
        nav_links.push_str(&format!("      <li><a href=\"{href}\">{esc_title}</a></li>\n"));
        ncx_points.push_str(&format!(
            "    <navPoint id=\"nav_{nav_count}\" playOrder=\"{nav_count}\"><navLabel><text>{esc_title}</text></navLabel><content src=\"{href}\"/></navPoint>\n"
        ));
    };

    // optional synthetic cover page, first in the reading order and not in the table of contents
    if !opts.disable_automatic_cover {
        if let Some(cover_name) = &cover_file_name {
            let page = format!(
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<!DOCTYPE html>\n<html xmlns=\"http://www.w3.org/1999/xhtml\">\n<head><meta charset=\"utf-8\"/><title>Cover</title></head>\n<body style=\"margin:0;text-align:center\"><img src=\"{up}{cover_name}\" alt=\"Cover\" style=\"max-width:100%;height:auto\"/></body>\n</html>\n"
            );
            zip.start_file(format!("OEBPS/{dir_prefix}cover.xhtml"), deflated)?;
            zip.write_all(page.as_bytes())?;
            manifest_items.push_str(&format!(
                "    <item id=\"cover-page\" href=\"{dir_prefix}cover.xhtml\" media-type=\"application/xhtml+xml\"/>\n"
            ));
            spine_items.push_str("    <itemref idref=\"cover-page\"/>\n");
        }
    }

    let picture_dir = req
        .output_path
        .parent()
        .map(|p| p.join("Interactive_Images"))
        .filter(|p| p.is_dir());
    let mut picture_idx = 0usize;
    // The chapter pages are prepared on the extraction workers, then written in order.
    let pages = parallel_map(&req.chapters, opts.workers, |ch| {
        let mut html = ch.html.clone();
        if opts.fix_empty_attr_tags {
            html = crate::text_fixes::fix_empty_attr_tags(&html);
        }
        if opts.fix_stray_p_gt {
            html = crate::text_fixes::fix_stray_p_gt_artifacts(&html);
        }
        // Interactive Images pictures of the output folder go into the book (the files are
        // written below, in chapter order)
        let mut pictures = Vec::new();
        let mut narrations = Vec::new();
        if let Some(dir) = &picture_dir {
            let (rewritten, names) = embed_interactive_pictures(&html, dir, up);
            html = rewritten;
            pictures = names;
            let (rewritten, names) = embed_interactive_audio(&html, &dir.join("audio"), up);
            html = rewritten;
            narrations = names;
        }
        (rename_asset_refs(&wrap_xhtml(&ch.title, &html, &wrap_opts), &renamed_assets), pictures, narrations)
    });
    for (idx, (ch, (xhtml, pictures, narrations))) in req.chapters.iter().zip(pages).enumerate() {
        if let Some(dir) = &picture_dir {
            // the chapter's narration (Interactive Images "Enable TTS")
            for name in narrations {
                if !seen_assets.insert(format!("audio/{}", name.to_ascii_lowercase())) {
                    continue;
                }
                let Ok(bytes) = std::fs::read(dir.join("audio").join(&name)) else { continue };
                let mt = audio_media_type(&name.to_ascii_lowercase()).unwrap_or("audio/mpeg");
                let rel_href = format!("Interactive_Images/audio/{name}");
                zip.start_file(format!("OEBPS/{rel_href}"), stored)?;
                zip.write_all(&bytes)?;
                picture_idx += 1;
                asset_manifest.push_str(&format!(
                    "    <item id=\"glx_audio_{picture_idx}\" href=\"{}\" media-type=\"{mt}\"/>\n",
                    xml_escape(&rel_href)
                ));
            }
            for name in pictures {
                if !seen_assets.insert(name.to_ascii_lowercase()) {
                    continue;
                }
                let Ok(bytes) = std::fs::read(dir.join(&name)) else { continue };
                let mt = asset_media_type(&name.to_ascii_lowercase()).unwrap_or("image/png");
                let rel_href = format!("assets/{name}");
                zip.start_file(format!("OEBPS/{rel_href}"), deflated)?;
                zip.write_all(&bytes)?;
                picture_idx += 1;
                asset_manifest.push_str(&format!(
                    "    <item id=\"glx_img_{picture_idx}\" href=\"{}\" media-type=\"{mt}\"/>\n",
                    xml_escape(&rel_href)
                ));
            }
        }
        let num = idx + 1;
        let filename = format!("chapter_{num:04}.xhtml");
        let href = format!("{dir_prefix}{filename}");
        let item_id = format!("ch_{num:04}");
        zip.start_file(format!("OEBPS/{href}"), deflated)?;
        zip.write_all(xhtml.as_bytes())?;

        manifest_items.push_str(&format!(
            "    <item id=\"{item_id}\" href=\"{href}\" media-type=\"application/xhtml+xml\"/>\n"
        ));
        spine_items.push_str(&format!("    <itemref idref=\"{item_id}\"/>\n"));
        let dedup_key = if opts.deduplicate_toc_use_translated || ch.source_title.trim().is_empty() {
            ch.title.as_str()
        } else {
            ch.source_title.as_str()
        };
        add_nav(&href, &ch.title, dedup_key, &mut nav_links, &mut ncx_points);
    }

    // optional gallery page of the book's images
    if !opts.disable_gallery && !asset_names.is_empty() {
        let mut body = String::new();
        for name in &asset_names {
            body.push_str(&format!(
                "<div style=\"text-align:center\"><img src=\"{up}assets/{}\" alt=\"\" style=\"max-width:100%;height:auto\"/></div>\n",
                xml_escape(name)
            ));
        }
        let page = format!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<!DOCTYPE html>\n<html xmlns=\"http://www.w3.org/1999/xhtml\">\n<head><meta charset=\"utf-8\"/><title>Gallery</title></head>\n<body>\n<h1>Gallery</h1>\n{body}</body>\n</html>\n"
        );
        let href = format!("{dir_prefix}gallery.xhtml");
        zip.start_file(format!("OEBPS/{href}"), deflated)?;
        zip.write_all(page.as_bytes())?;
        manifest_items.push_str(&format!(
            "    <item id=\"gallery\" href=\"{href}\" media-type=\"application/xhtml+xml\"/>\n"
        ));
        spine_items.push_str("    <itemref idref=\"gallery\"/>\n");
        add_nav(&href, "Gallery", "Gallery", &mut nav_links, &mut ncx_points);
    }

    // 6. OEBPS/nav.xhtml (EPUB 3 navigation)
    if !ncx_only {
        let nav_xhtml = format!(
            r#"<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><meta charset="utf-8"/><title>Table of Contents</title></head>
<body>
  <nav epub:type="toc" id="toc">
    <h1>Table of Contents</h1>
    <ol>
{nav_links}    </ol>
  </nav>
</body>
</html>
"#
        );
        zip.start_file("OEBPS/nav.xhtml", deflated)?;
        zip.write_all(nav_xhtml.as_bytes())?;
    }

    // 7. OEBPS/toc.ncx (EPUB 2 compatibility)
    let uid = uuid::Uuid::new_v4().to_string();
    let toc_ncx = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head>
    <meta name="dtb:uid" content="urn:uuid:{uid}"/>
  </head>
  <docTitle><text>{}</text></docTitle>
  <navMap>
{ncx_points}  </navMap>
</ncx>
"#,
        xml_escape(&req.title)
    );
    zip.start_file("OEBPS/toc.ncx", deflated)?;
    zip.write_all(toc_ncx.as_bytes())?;

    // 8. OEBPS/content.opf
    let lang = if req.language.trim().is_empty() {
        "en"
    } else {
        req.language.trim()
    };
    let modified = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string();
    let mut extra_meta = String::new();
    if !req.description.trim().is_empty() {
        extra_meta.push_str(&format!(
            "    <dc:description>{}</dc:description>\n",
            xml_escape(req.description.trim())
        ));
    }
    if !req.publisher.trim().is_empty() {
        extra_meta.push_str(&format!(
            "    <dc:publisher>{}</dc:publisher>\n",
            xml_escape(req.publisher.trim())
        ));
    }
    for subj in &req.subjects {
        let s = subj.trim();
        if !s.is_empty() {
            extra_meta.push_str(&format!("    <dc:subject>{}</dc:subject>\n", xml_escape(s)));
        }
    }
    // Always an EPUB 3.0 package with dcterms:modified, as PySide6's ebooklib writer; NCX-only
    // navigation only leaves out nav.xhtml.
    let modified_meta = format!("    <meta property=\"dcterms:modified\">{modified}</meta>\n");
    let nav_item = if ncx_only {
        ""
    } else {
        "    <item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>\n"
    };
    let interactive_item = if interactive_css.is_some() {
        "    <item id=\"css_glossarion_interactive\" href=\"glossarion_interactive.css\" media-type=\"text/css\"/>\n"
    } else {
        ""
    };
    let opf = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="pub-id">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="pub-id">urn:uuid:{uid}</dc:identifier>
    <dc:title>{}</dc:title>
    <dc:creator>{}</dc:creator>
    <dc:language>{}</dc:language>
{extra_meta}{modified_meta}{cover_meta}  </metadata>
  <manifest>
{nav_item}    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="css" href="style.css" media-type="text/css"/>
{interactive_item}{cover_manifest}{asset_manifest}{manifest_items}  </manifest>
  <spine toc="ncx">
{spine_items}  </spine>
</package>
"#,
        xml_escape(&req.title),
        xml_escape(&req.author),
        xml_escape(lang),
    );
    zip.start_file("OEBPS/content.opf", deflated)?;
    zip.write_all(opf.as_bytes())?;

    zip.finish()?;
    Ok(req.output_path.clone())
}

/// Validate an EPUB archive or translated output directory for structural soundness.
pub fn validate_epub_path(path: &Path) -> EpubValidationResult {
    let mut results = Vec::new();
    let mut valid = true;

    if path.is_dir() {
        let mut html_count = 0usize;
        if let Ok(rd) = std::fs::read_dir(path) {
            for e in rd.flatten() {
                let p = e.path();
                if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    if matches!(ext.to_ascii_lowercase().as_str(), "html" | "xhtml" | "htm") {
                        html_count += 1;
                    }
                }
            }
        }
        if html_count == 0 {
            valid = false;
            results.push("No translated HTML/XHTML chapters found in output folder.".into());
        } else {
            results.push(format!(
                "Found {html_count} translated HTML chapters ready to compile."
            ));
        }
        return EpubValidationResult { valid, results };
    }

    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            return EpubValidationResult {
                valid: false,
                results: vec![format!("Cannot open EPUB: {e}")],
            }
        }
    };
    let mut archive = match ZipArchive::new(file) {
        Ok(a) => a,
        Err(e) => {
            return EpubValidationResult {
                valid: false,
                results: vec![format!("Invalid ZIP container: {e}")],
            }
        }
    };

    if archive.by_name("mimetype").is_err() {
        valid = false;
        results.push("Missing required `mimetype` entry.".into());
    } else {
        results.push("Found `mimetype` entry.".into());
    }
    if archive.by_name("META-INF/container.xml").is_err() {
        valid = false;
        results.push("Missing `META-INF/container.xml`.".into());
    } else {
        results.push("Found `META-INF/container.xml`.".into());
    }

    match crate::epub::inspect_epub(path) {
        Ok(meta) => {
            results.push(format!(
                "Parsed OPF spine: {} chapters (title: \"{}\").",
                meta.spine.len(),
                meta.title
            ));
            if meta.spine.is_empty() {
                valid = false;
                results.push("OPF spine has 0 readable chapters.".into());
            }
        }
        Err(e) => {
            valid = false;
            results.push(format!("OPF parse error: {e}"));
        }
    }

    EpubValidationResult { valid, results }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_and_validates_epub() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("compiled.epub");
        let req = CompileEpubRequest {
            title: "Test Compiled Novel".into(),
            author: "Glossarion".into(),
            language: "en".into(),
            cover_path: None,
            source_epub: None,
            custom_css_path: None,
            chapters: vec![
                CompileChapter {
                    id: "ch1".into(),
                    title: "Chapter 1".into(),
                    html: "<p>Hello world.</p>".into(),
                    source_title: String::new(),
                },
                CompileChapter {
                    id: "ch2".into(),
                    title: "Chapter 2".into(),
                    html: "<p>Second chapter.</p>".into(),
                    source_title: String::new(),
                },
            ],
            output_path: out.clone(),
            ..Default::default()
        };
        compile_epub(&req).unwrap();
        let val = validate_epub_path(&out);
        assert!(val.valid, "validation failed: {:?}", val.results);
        let parsed = crate::epub::inspect_epub(&out).unwrap();
        assert_eq!(parsed.title, "Test Compiled Novel");
        assert_eq!(parsed.spine.len(), 2);
    }

    fn sample_request(out: PathBuf, options: EpubBuildOptions) -> CompileEpubRequest {
        CompileEpubRequest {
            title: "Book".into(),
            author: "A".into(),
            language: "en".into(),
            chapters: vec![
                CompileChapter {
                    id: "1".into(),
                    title: "Same".into(),
                    html: "<p>One<br>two</p>".into(),
                    source_title: String::new(),
                },
                CompileChapter {
                    id: "2".into(),
                    title: "Same".into(),
                    html: "<p>Two</p>".into(),
                    source_title: String::new(),
                },
            ],
            output_path: out,
            options,
            ..Default::default()
        }
    }

    fn read_entry(path: &Path, name: &str) -> Option<String> {
        crate::epub::read_epub_entry_bytes(path, name)
            .ok()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
    }

    #[test]
    fn interactive_images_pictures_are_packaged() {
        let tmp = tempfile::tempdir().unwrap();
        let pictures = tmp.path().join("Interactive_Images");
        std::fs::create_dir_all(&pictures).unwrap();
        std::fs::write(pictures.join("Glossarion_ch001_1.png"), b"\x89PNGdata").unwrap();
        let out = tmp.path().join("book.epub");
        let mut req = sample_request(out.clone(), EpubBuildOptions::default());
        req.chapters[0].html = "<p>One</p><figure class=\"glx-figure\" data-glx=\"img\"><img class=\"glx-illustration\" src=\"Interactive_Images/Glossarion_ch001_1.png\" alt=\"\"/></figure><img src=\"Interactive_Images/missing.png\"/>".into();
        compile_epub(&req).unwrap();
        let ch = read_entry(&out, "OEBPS/chapter_0001.xhtml").unwrap();
        assert!(ch.contains("src=\"assets/Glossarion_ch001_1.png\""), "{ch}");
        assert!(ch.contains("src=\"Interactive_Images/missing.png\""));
        let bytes = crate::epub::read_epub_entry_bytes(&out, "OEBPS/assets/Glossarion_ch001_1.png").unwrap();
        assert_eq!(bytes, b"\x89PNGdata");
        let opf = read_entry(&out, "OEBPS/content.opf").unwrap();
        assert!(opf.contains("href=\"assets/Glossarion_ch001_1.png\" media-type=\"image/png\""));
        let (html, names) = embed_interactive_pictures(
            "<img src='Interactive_Images/Glossarion_ch001_1.png'/>",
            &pictures,
            "../",
        );
        assert_eq!(html, "<img src='../assets/Glossarion_ch001_1.png'/>");
        assert_eq!(names, vec!["Glossarion_ch001_1.png"]);
    }

    #[test]
    fn interactive_images_narration_is_packaged() {
        let tmp = tempfile::tempdir().unwrap();
        let audio = tmp.path().join("Interactive_Images").join("audio");
        std::fs::create_dir_all(&audio).unwrap();
        std::fs::write(audio.join("Glossarion_ch001.mp3"), b"ID3audio").unwrap();
        let out = tmp.path().join("book.epub");
        let mut req = sample_request(out.clone(), EpubBuildOptions::default());
        req.chapters[0].html = "<audio class=\"glx-audio\" data-glx=\"audio\" controls=\"controls\" preload=\"none\" src=\"Interactive_Images/audio/Glossarion_ch001.mp3\"></audio><p>One</p>".into();
        compile_epub(&req).unwrap();
        let ch = read_entry(&out, "OEBPS/chapter_0001.xhtml").unwrap();
        assert!(ch.contains("src=\"Interactive_Images/audio/Glossarion_ch001.mp3\""), "{ch}");
        let bytes = crate::epub::read_epub_entry_bytes(&out, "OEBPS/Interactive_Images/audio/Glossarion_ch001.mp3").unwrap();
        assert_eq!(bytes, b"ID3audio");
        let opf = read_entry(&out, "OEBPS/content.opf").unwrap();
        assert!(opf.contains("href=\"Interactive_Images/audio/Glossarion_ch001.mp3\" media-type=\"audio/mpeg\""), "{opf}");
        let (html, names) = embed_interactive_audio("<audio src='Interactive_Images/audio/Glossarion_ch001.mp3'></audio><audio src=\"Interactive_Images/audio/gone.mp3\"></audio>", &audio, "../");
        assert_eq!(html, "<audio src='../Interactive_Images/audio/Glossarion_ch001.mp3'></audio><audio src=\"Interactive_Images/audio/gone.mp3\"></audio>");
        assert_eq!(names, vec!["Glossarion_ch001.mp3"]);
        assert_eq!(audio_media_type("x.opus"), Some("audio/ogg"));
    }

    #[test]
    fn ncx_only_and_epub3_navigation() {
        let tmp = tempfile::tempdir().unwrap();
        let ncx = tmp.path().join("ncx.epub");
        compile_epub(&sample_request(ncx.clone(), EpubBuildOptions::default())).unwrap();
        let archive = zip::ZipArchive::new(File::open(&ncx).unwrap()).unwrap();
        assert!(archive.file_names().all(|n| n.unwrap() != "OEBPS/nav.xhtml"));
        assert!(read_entry(&ncx, "OEBPS/content.opf").unwrap().contains("version=\"3.0\""));

        let v3 = tmp.path().join("v3.epub");
        let opts = EpubBuildOptions {
            force_ncx_only: false,
            layout_mode: "epub3".into(),
            ..Default::default()
        };
        compile_epub(&sample_request(v3.clone(), opts)).unwrap();
        assert!(read_entry(&v3, "OEBPS/nav.xhtml").is_some());
        assert!(read_entry(&v3, "OEBPS/content.opf").unwrap().contains("version=\"3.0\""));
        assert!(validate_epub_path(&v3).valid);
    }

    /// A two-chapter source EPUB: EPUB 2 (`version="2.0"`, `Text/` chapters, `toc.ncx`) or EPUB 3
    /// (`version="3.0"`, flat chapters, `nav.xhtml`).
    fn source_epub(path: &Path, epub3: bool) {
        let mut z = ZipWriter::new(File::create(path).unwrap());
        let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        z.start_file("mimetype", stored).unwrap();
        z.write_all(b"application/epub+zip").unwrap();
        z.start_file("META-INF/container.xml", stored).unwrap();
        z.write_all(br#"<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#).unwrap();
        let (version, dir, nav) = if epub3 {
            ("3.0", "", "<item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>")
        } else {
            ("2.0", "Text/", "<item id=\"ncx\" href=\"toc.ncx\" media-type=\"application/x-dtbncx+xml\"/>")
        };
        let opf = format!(
            r#"<?xml version="1.0" encoding="utf-8"?><package xmlns="http://www.idpf.org/2007/opf" version="{version}" unique-identifier="uid"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Book</dc:title><dc:language>zh</dc:language><dc:identifier id="uid">x</dc:identifier></metadata><manifest>{nav}<item id="c1" href="{dir}chapter1.xhtml" media-type="application/xhtml+xml"/><item id="c2" href="{dir}chapter2.xhtml" media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c1"/><itemref idref="c2"/></spine></package>"#
        );
        z.start_file("OEBPS/content.opf", stored).unwrap();
        z.write_all(opf.as_bytes()).unwrap();
        for i in 1..=2 {
            z.start_file(format!("OEBPS/{dir}chapter{i}.xhtml"), stored).unwrap();
            z.write_all(format!("<html xmlns=\"http://www.w3.org/1999/xhtml\"><head><title>C{i}</title></head><body><p>{i}</p></body></html>").as_bytes()).unwrap();
        }
        z.finish().unwrap();
    }

    /// The same matrix as PySide6's compile (`EPUB_LAYOUT_MODE` × `FORCE_NCX_ONLY` on an EPUB 2 and an
    /// EPUB 3 source): the package is always EPUB 3.0 with `dcterms:modified` and `toc.ncx`; the
    /// layout mode only picks the `Text/` folder (auto: the source's `Text/` chapters), and
    /// `nav.xhtml` is written unless navigation is NCX-only (forced, or the `Text/` layout).
    #[test]
    fn package_is_epub3_for_every_layout_like_pyside() {
        let tmp = tempfile::tempdir().unwrap();
        for src_epub3 in [false, true] {
            let src = tmp.path().join(format!("src{}.epub", if src_epub3 { 3 } else { 2 }));
            source_epub(&src, src_epub3);
            for mode in ["auto", "epub2", "epub3"] {
                for force_ncx in [true, false] {
                    let out = tmp.path().join(format!("o_{src_epub3}_{mode}_{force_ncx}.epub"));
                    let mut req = sample_request(
                        out.clone(),
                        EpubBuildOptions { layout_mode: mode.into(), force_ncx_only: force_ncx, ..Default::default() },
                    );
                    req.source_epub = Some(src.clone());
                    compile_epub(&req).unwrap();
                    let case = format!("source EPUB {} / {mode} / force_ncx_only {force_ncx}", if src_epub3 { 3 } else { 2 });
                    let opf = read_entry(&out, "OEBPS/content.opf").unwrap();
                    assert!(opf.contains("<package xmlns=\"http://www.idpf.org/2007/opf\" version=\"3.0\""), "{case}: {opf}");
                    assert!(opf.contains("<meta property=\"dcterms:modified\">"), "{case}");
                    assert!(read_entry(&out, "OEBPS/toc.ncx").is_some(), "{case}");
                    let text_dir = mode == "epub2" || (mode == "auto" && !src_epub3);
                    assert_eq!(read_entry(&out, "OEBPS/Text/chapter_0001.xhtml").is_some(), text_dir, "{case}");
                    let nav = !(force_ncx || text_dir);
                    assert_eq!(read_entry(&out, "OEBPS/nav.xhtml").is_some(), nav, "{case}");
                    assert_eq!(opf.contains("properties=\"nav\""), nav, "{case}");
                    assert!(validate_epub_path(&out).valid, "{case}");
                }
            }
        }
    }

    #[test]
    fn extraction_workers_prepare_pages_in_order() {
        let items: Vec<usize> = (0..23).collect();
        assert_eq!(parallel_map(&items, 4, |i| i * 2), items.iter().map(|i| i * 2).collect::<Vec<_>>());
        let tmp = tempfile::tempdir().unwrap();
        let cfg = crate::config::ConfigStore::new(crate::db::Db::open(&tmp.path().join("c.db")).unwrap());
        assert!((2..=8).contains(&extraction_workers(&cfg)));
        let mut up = serde_json::Map::new();
        up.insert("extraction_workers".into(), serde_json::json!(5));
        cfg.patch(&up).unwrap();
        assert_eq!(extraction_workers(&cfg), 5);
        up.insert("enable_parallel_extraction".into(), serde_json::json!(false));
        cfg.patch(&up).unwrap();
        assert_eq!(extraction_workers(&cfg), 1);
        let one = tmp.path().join("one.epub");
        let many = tmp.path().join("many.epub");
        compile_epub(&sample_request(one.clone(), EpubBuildOptions::default())).unwrap();
        compile_epub(&sample_request(many.clone(), EpubBuildOptions { workers: 4, ..Default::default() })).unwrap();
        assert!(read_entry(&many, "OEBPS/chapter_0001.xhtml").is_some());
        assert_eq!(
            read_entry(&one, "OEBPS/chapter_0001.xhtml"),
            read_entry(&many, "OEBPS/chapter_0001.xhtml")
        );
    }

    #[test]
    fn text_layout_html_method_dedupe_and_cover_page() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("t.epub");
        let cover = tmp.path().join("c.png");
        std::fs::write(&cover, [1u8, 2, 3]).unwrap();
        let mut req = sample_request(
            out.clone(),
            EpubBuildOptions {
                layout_mode: "epub2".into(),
                use_html_method: true,
                deduplicate_toc: true,
                disable_automatic_cover: false,
                ..Default::default()
            },
        );
        req.cover_path = Some(cover);
        compile_epub(&req).unwrap();
        let ch = read_entry(&out, "OEBPS/Text/chapter_0001.xhtml").unwrap();
        assert!(ch.contains("href=\"../style.css\""));
        assert!(ch.contains("<br>"), "{ch}");
        let ncx = read_entry(&out, "OEBPS/toc.ncx").unwrap();
        assert_eq!(ncx.matches("<navPoint").count(), 1);
        assert!(read_entry(&out, "OEBPS/Text/cover.xhtml").unwrap().contains("../cover.png"));
        // NCX-only navigation keeps the EPUB 3 cover-image property (PySide6 `_set_cover_image_metadata`)
        assert!(read_entry(&out, "OEBPS/content.opf").unwrap().contains("properties=\"cover-image\""));
        assert_eq!(crate::epub::inspect_epub(&out).unwrap().spine.len(), 3);
    }

    #[test]
    fn loaded_css_needs_attach_css_and_fixes_apply() {
        let tmp = tempfile::tempdir().unwrap();
        let css = tmp.path().join("my.css");
        std::fs::write(&css, "body { color: red; }").unwrap();
        let mut req = sample_request(tmp.path().join("a.epub"), EpubBuildOptions::default());
        req.custom_css_path = Some(css.clone());
        req.chapters[0].html = "<p>Hi.p&gt;<unique ability=\"\"></unique></p>".into();
        req.options.fix_stray_p_gt = true;
        req.options.fix_empty_attr_tags = true;
        compile_epub(&req).unwrap();
        let out = req.output_path.clone();
        assert!(read_entry(&out, "OEBPS/style.css").unwrap().contains("Georgia"));
        let ch = read_entry(&out, "OEBPS/chapter_0001.xhtml").unwrap();
        assert!(ch.contains("&lt;unique ability&gt;"), "{ch}");
        assert!(!ch.contains("p&gt;<"), "{ch}");
        req.options.attach_css_to_chapters = true;
        compile_epub(&req).unwrap();
        assert!(read_entry(&out, "OEBPS/style.css").unwrap().contains("color: red"));
    }

    fn png_bytes() -> Vec<u8> {
        let img = image::RgbImage::from_fn(16, 16, |x, y| image::Rgb([(x * 16) as u8, (y * 16) as u8, 7]));
        crate::image_codec::encode_png(&image::DynamicImage::ImageRgb8(img), 6).unwrap()
    }

    #[test]
    fn image_compression_makes_webp_and_honours_exclusions() {
        let mut opts = EpubBuildOptions::default();
        assert!(compress_epub_image(&png_bytes(), "a.png", &opts, false).is_none());
        opts.compress_images = true;
        let (webp, name) = compress_epub_image(&png_bytes(), "a.png", &opts, false).unwrap();
        assert_eq!(name, "a.webp");
        assert_eq!(crate::image_codec::sniff_format(&webp), Some("webp"));
        // the cover and GIFs are excluded by default
        assert!(compress_epub_image(&png_bytes(), "cover.png", &opts, true).is_none());
        assert!(compress_epub_image(b"GIF89a", "x.gif", &opts, false).is_none());
        opts.exclude_cover_compression = false;
        assert!(compress_epub_image(&png_bytes(), "cover.png", &opts, true).is_some());
        let renamed = vec![("a.png".to_string(), "a.webp".to_string())];
        assert_eq!(
            rename_asset_refs("<img src=\"assets/a.png\"/><img src=\"assets/ba.png\"/>", &renamed),
            "<img src=\"assets/a.webp\"/><img src=\"assets/ba.png\"/>"
        );
    }

    #[test]
    fn compressed_cover_is_written_as_webp() {
        let tmp = tempfile::tempdir().unwrap();
        let cover = tmp.path().join("c.png");
        std::fs::write(&cover, png_bytes()).unwrap();
        let out = tmp.path().join("c.epub");
        let mut req = sample_request(
            out.clone(),
            EpubBuildOptions { compress_images: true, exclude_cover_compression: false, ..Default::default() },
        );
        req.cover_path = Some(cover.clone());
        compile_epub(&req).unwrap();
        assert!(crate::epub::read_epub_entry_bytes(&out, "OEBPS/cover.webp").is_ok());
        assert!(read_entry(&out, "OEBPS/content.opf").unwrap().contains("image/webp"));
        req.options.exclude_cover_compression = true;
        compile_epub(&req).unwrap();
        assert!(crate::epub::read_epub_entry_bytes(&out, "OEBPS/cover.png").is_ok());
    }

    #[test]
    fn toc_dedup_uses_source_titles_unless_translated_is_chosen() {
        let tmp = tempfile::tempdir().unwrap();
        let mut req = sample_request(
            tmp.path().join("d.epub"),
            EpubBuildOptions { deduplicate_toc: true, ..Default::default() },
        );
        // same translated title, different source titles: both stay unless the translated ones are compared
        req.chapters[0].source_title = "제1화".into();
        req.chapters[1].source_title = "제2화".into();
        compile_epub(&req).unwrap();
        let ncx = read_entry(&req.output_path, "OEBPS/toc.ncx").unwrap();
        assert_eq!(ncx.matches("<navPoint").count(), 2);
        req.options.deduplicate_toc_use_translated = true;
        compile_epub(&req).unwrap();
        let ncx = read_entry(&req.output_path, "OEBPS/toc.ncx").unwrap();
        assert_eq!(ncx.matches("<navPoint").count(), 1);
    }

    #[test]
    fn extra_assets_are_packed_and_referenced() {
        let tmp = tempfile::tempdir().unwrap();
        let img = tmp.path().join("remote_0123456789abcdef0123.png");
        std::fs::write(&img, b"\x89PNG\r\n\x1a\n").unwrap();
        let mut req = sample_request(tmp.path().join("e.epub"), EpubBuildOptions::default());
        req.chapters[0].html = "<p><img src=\"images/remote_0123456789abcdef0123.png\"/></p>".into();
        req.extra_assets = vec![img];
        compile_epub(&req).unwrap();
        assert!(read_entry(&req.output_path, "OEBPS/assets/remote_0123456789abcdef0123.png").is_some());
        let ch = read_entry(&req.output_path, "OEBPS/chapter_0001.xhtml").unwrap();
        assert!(ch.contains("src=\"assets/remote_0123456789abcdef0123.png\""), "{ch}");
        assert!(read_entry(&req.output_path, "OEBPS/content.opf").unwrap().contains("assets/remote_0123456789abcdef0123.png"));
    }
}
