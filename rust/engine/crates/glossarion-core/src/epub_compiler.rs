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
    /// NCX Compatibility (`force_ncx_only`): navigation through `toc.ncx` only, with no EPUB 3
    /// `nav.xhtml` document, for older readers (Glossarion's `FORCE_NCX_ONLY`).
    #[serde(default)]
    pub ncx_only: bool,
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

/// Normalize HTML into strict EPUB 3 XHTML: strip illegal XML control chars,
/// escape bare `&`, self-close void tags (`<br/>`, `<hr/>`, `<img/>`), and rewrite `<img src>` to `assets/`.
fn normalize_xhtml(raw: &str, rewrite_assets: bool) -> String {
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
    // Self-close void tags (<br>, <hr>, <img ...>)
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
    if let Ok(re) = regex::Regex::new(r#"(?is)<img\b([^>]*)>"#) {
        s = re
            .replace_all(&s, |c: &regex::Captures| {
                let mut attrs = c[1].to_string();
                if rewrite_assets {
                    if let Ok(src_re) = regex::Regex::new(r#"(?i)(\bsrc\s*=\s*["'])([^"']+)(["'])"#)
                    {
                        attrs = src_re
                            .replace(&attrs, |sc: &regex::Captures| {
                                let url = &sc[2];
                                if url.starts_with("http://")
                                    || url.starts_with("https://")
                                    || url.starts_with("data:")
                                {
                                    sc[0].to_string()
                                } else {
                                    let base = Path::new(url)
                                        .file_name()
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| url.to_string());
                                    format!("{}assets/{}{}", &sc[1], base, &sc[3])
                                }
                            })
                            .into_owned();
                    }
                }
                if attrs.trim_end().ends_with('/') {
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
                    if let Ok(href_re) =
                        regex::Regex::new(r#"(?i)(\b(?:xlink:)?href\s*=\s*["'])([^"']+)(["'])"#)
                    {
                        attrs = href_re
                            .replace(&attrs, |sc: &regex::Captures| {
                                let url = &sc[2];
                                if url.starts_with("http://")
                                    || url.starts_with("https://")
                                    || url.starts_with("data:")
                                {
                                    sc[0].to_string()
                                } else {
                                    let base = Path::new(url)
                                        .file_name()
                                        .map(|n| n.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| url.to_string());
                                    format!("{}assets/{}{}", &sc[1], base, &sc[3])
                                }
                            })
                            .into_owned();
                    }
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

fn wrap_xhtml(title: &str, body_or_html: &str, rewrite_assets: bool) -> String {
    let body = normalize_xhtml(body_or_html, rewrite_assets);
    format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{}</title>
  <link rel="stylesheet" type="text/css" href="style.css"/>
</head>
<body>
{}
</body>
</html>
"#,
        xml_escape(title),
        body.trim()
    )
}

/// Compile chapters (and optional cover) into a standards-compliant EPUB 3 archive.
pub fn compile_epub(req: &CompileEpubRequest) -> Result<PathBuf> {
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

    // 3. Stylesheet (custom override if provided, else clean reading CSS)
    let css_bytes = req
        .custom_css_path
        .as_deref()
        .filter(|p| p.is_file())
        .and_then(|p| std::fs::read(p).ok())
        .unwrap_or_else(|| {
            b"body { font-family: Georgia, serif; line-height: 1.65; margin: 1.2em; }\nh1, h2 { font-family: sans-serif; }\np { margin: 0 0 0.9em 0; }\n".to_vec()
        });
    zip.start_file("OEBPS/style.css", deflated)?;
    zip.write_all(&css_bytes)?;

    // 3b. Carry over original EPUB images/fonts from source_epub if provided
    let mut asset_manifest = String::new();
    let mut seen_assets = std::collections::HashSet::new();
    if let Some(src_epub) = req.source_epub.as_deref().filter(|p| p.is_file()) {
        if let Ok(src_file) = File::open(src_epub) {
            if let Ok(mut src_zip) = ZipArchive::new(src_file) {
                let mut asset_idx = 0usize;
                for i in 0..src_zip.len() {
                    if let Ok(mut entry) = src_zip.by_index(i) {
                        if entry.is_dir() {
                            continue;
                        }
                        let raw_name = entry.name().to_string();
                        let lc = raw_name.to_ascii_lowercase();
                        let mime = if lc.ends_with(".jpg") || lc.ends_with(".jpeg") {
                            Some("image/jpeg")
                        } else if lc.ends_with(".png") {
                            Some("image/png")
                        } else if lc.ends_with(".webp") {
                            Some("image/webp")
                        } else if lc.ends_with(".gif") {
                            Some("image/gif")
                        } else if lc.ends_with(".svg") {
                            Some("image/svg+xml")
                        } else if lc.ends_with(".woff2") {
                            Some("font/woff2")
                        } else if lc.ends_with(".woff") {
                            Some("font/woff")
                        } else if lc.ends_with(".ttf") {
                            Some("font/ttf")
                        } else if lc.ends_with(".otf") {
                            Some("font/otf")
                        } else {
                            None
                        };
                        if let Some(mt) = mime {
                            let base = Path::new(&raw_name)
                                .file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_else(|| format!("asset_{asset_idx}"));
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
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Optional cover image (explicit path OR auto-extracted from source_epub)
    let mut cover_manifest = String::new();
    let mut cover_meta = String::new();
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
    } else if let Some(src_epub) = req.source_epub.as_deref().filter(|p| p.is_file()) {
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
        cover_manifest = format!(
            "    <item id=\"cover-image\" href=\"{cover_name}\" media-type=\"{mime}\" properties=\"cover-image\"/>\n"
        );
        cover_meta = "    <meta name=\"cover\" content=\"cover-image\"/>\n".into();
    }

    // 5. Chapters + manifest/spine/nav/ncx entries
    let rewrite_assets = req
        .source_epub
        .as_deref()
        .map(|p| p.is_file())
        .unwrap_or(false);
    let mut manifest_items = String::new();
    let mut spine_items = String::new();
    let mut nav_links = String::new();
    let mut ncx_points = String::new();

    for (idx, ch) in req.chapters.iter().enumerate() {
        let num = idx + 1;
        let filename = format!("chapter_{num:04}.xhtml");
        let item_id = format!("ch_{num:04}");
        let xhtml = wrap_xhtml(&ch.title, &ch.html, rewrite_assets);
        zip.start_file(format!("OEBPS/{filename}"), deflated)?;
        zip.write_all(xhtml.as_bytes())?;

        manifest_items.push_str(&format!(
            "    <item id=\"{item_id}\" href=\"{filename}\" media-type=\"application/xhtml+xml\"/>\n"
        ));
        spine_items.push_str(&format!("    <itemref idref=\"{item_id}\"/>\n"));
        let esc_title = xml_escape(&ch.title);
        nav_links.push_str(&format!(
            "      <li><a href=\"{filename}\">{esc_title}</a></li>\n"
        ));
        ncx_points.push_str(&format!(
            "    <navPoint id=\"nav_{num}\" playOrder=\"{num}\"><navLabel><text>{esc_title}</text></navLabel><content src=\"{filename}\"/></navPoint>\n"
        ));
    }

    // 6. OEBPS/nav.xhtml (EPUB 3 navigation)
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
    if !req.ncx_only {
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
    let nav_manifest = if req.ncx_only {
        ""
    } else {
        "    <item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>\n"
    };
    let opf = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="pub-id">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="pub-id">urn:uuid:{uid}</dc:identifier>
    <dc:title>{}</dc:title>
    <dc:creator>{}</dc:creator>
    <dc:language>{}</dc:language>
{extra_meta}    <meta property="dcterms:modified">{modified}</meta>
{cover_meta}  </metadata>
  <manifest>
{nav_manifest}    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="css" href="style.css" media-type="text/css"/>
{cover_manifest}{asset_manifest}{manifest_items}  </manifest>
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
                },
                CompileChapter {
                    id: "ch2".into(),
                    title: "Chapter 2".into(),
                    html: "<p>Second chapter.</p>".into(),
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

    fn archive_names(path: &Path) -> Vec<String> {
        let mut zip = ZipArchive::new(File::open(path).unwrap()).unwrap();
        (0..zip.len())
            .map(|i| zip.by_index(i).unwrap().name().to_string())
            .collect()
    }

    fn read_entry(path: &Path, name: &str) -> String {
        use std::io::Read;
        let mut zip = ZipArchive::new(File::open(path).unwrap()).unwrap();
        let mut s = String::new();
        zip.by_name(name).unwrap().read_to_string(&mut s).unwrap();
        s
    }

    #[test]
    fn ncx_only_leaves_out_the_epub3_nav_document() {
        let tmp = tempfile::tempdir().unwrap();
        let chapters = vec![CompileChapter {
            id: "ch1".into(),
            title: "Chapter 1".into(),
            html: "<p>Hello world.</p>".into(),
        }];
        let with_nav = tmp.path().join("nav.epub");
        compile_epub(&CompileEpubRequest {
            title: "T".into(),
            author: "A".into(),
            language: "en".into(),
            chapters: chapters.clone(),
            output_path: with_nav.clone(),
            ..Default::default()
        })
        .unwrap();
        assert!(archive_names(&with_nav).iter().any(|n| n == "OEBPS/nav.xhtml"));
        assert!(read_entry(&with_nav, "OEBPS/content.opf").contains("properties=\"nav\""));

        let ncx = tmp.path().join("ncx.epub");
        compile_epub(&CompileEpubRequest {
            title: "T".into(),
            author: "A".into(),
            language: "en".into(),
            chapters,
            output_path: ncx.clone(),
            ncx_only: true,
            ..Default::default()
        })
        .unwrap();
        assert!(!archive_names(&ncx).iter().any(|n| n == "OEBPS/nav.xhtml"));
        assert!(archive_names(&ncx).iter().any(|n| n == "OEBPS/toc.ncx"));
        let opf = read_entry(&ncx, "OEBPS/content.opf");
        assert!(!opf.contains("nav.xhtml"));
        assert!(opf.contains("toc.ncx"));
        assert!(validate_epub_path(&ncx).valid);
    }
}
