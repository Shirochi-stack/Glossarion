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
    /// `force_ncx_only`: EPUB 2 style navigation (`toc.ncx` only, no `nav.xhtml`).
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
        }
    }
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

/// Compile chapters (and optional cover) into an EPUB archive (EPUB 3, or EPUB 2 style navigation
/// with `force_ncx_only`).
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
        let props = if ncx_only { "" } else { " properties=\"cover-image\"" };
        cover_manifest = format!(
            "    <item id=\"cover-image\" href=\"{cover_name}\" media-type=\"{mime}\"{props}/>\n"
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

    for (idx, ch) in req.chapters.iter().enumerate() {
        let num = idx + 1;
        let filename = format!("chapter_{num:04}.xhtml");
        let href = format!("{dir_prefix}{filename}");
        let item_id = format!("ch_{num:04}");
        let mut html = ch.html.clone();
        if opts.fix_empty_attr_tags {
            html = crate::text_fixes::fix_empty_attr_tags(&html);
        }
        if opts.fix_stray_p_gt {
            html = crate::text_fixes::fix_stray_p_gt_artifacts(&html);
        }
        let xhtml = wrap_xhtml(&ch.title, &html, &wrap_opts);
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
    let (version, modified_meta, nav_item) = if ncx_only {
        ("2.0", String::new(), "")
    } else {
        (
            "3.0",
            format!("    <meta property=\"dcterms:modified\">{modified}</meta>\n"),
            "    <item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>\n",
        )
    };
    let interactive_item = if interactive_css.is_some() {
        "    <item id=\"css_glossarion_interactive\" href=\"glossarion_interactive.css\" media-type=\"text/css\"/>\n"
    } else {
        ""
    };
    let opf = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="{version}" unique-identifier="pub-id">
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
    fn ncx_only_and_epub3_navigation() {
        let tmp = tempfile::tempdir().unwrap();
        let ncx = tmp.path().join("ncx.epub");
        compile_epub(&sample_request(ncx.clone(), EpubBuildOptions::default())).unwrap();
        let archive = zip::ZipArchive::new(File::open(&ncx).unwrap()).unwrap();
        assert!(archive.file_names().all(|n| n.unwrap() != "OEBPS/nav.xhtml"));
        assert!(read_entry(&ncx, "OEBPS/content.opf").unwrap().contains("version=\"2.0\""));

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
