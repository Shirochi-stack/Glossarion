//! A small EPUB 3 writer for books that are built from files (HTML chapters, image archives).
//! The chapters and resources keep their own paths below `OEBPS/`; the package only adds the
//! container, the OPF, a navigation document and an NCX.

use anyhow::{Context, Result};
use std::cmp::Ordering;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

pub struct PkgItem {
    /// Path inside `OEBPS/` (forward slashes).
    pub name: String,
    pub data: Vec<u8>,
    pub media_type: String,
}

pub struct PkgSpine {
    /// The `name` of the chapter's item.
    pub name: String,
    pub title: String,
}

pub fn media_type_for_ext(ext: &str) -> Option<&'static str> {
    Some(match ext.to_ascii_lowercase().trim_start_matches('.') {
        "css" => "text/css",
        "jpg" | "jpeg" => "image/jpeg",
        "png" => "image/png",
        "gif" => "image/gif",
        "svg" => "image/svg+xml",
        "webp" => "image/webp",
        "avif" => "image/avif",
        "bmp" => "image/bmp",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "js" => "text/javascript",
        "mp3" => "audio/mpeg",
        "m4a" => "audio/mp4",
        "mp4" => "video/mp4",
        "ogg" => "audio/ogg",
        "ncx" => "application/x-dtbncx+xml",
        "html" | "htm" | "xhtml" => "application/xhtml+xml",
        _ => return None,
    })
}

pub fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Percent-encode a relative path for use in an `href`.
pub fn encode_href(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Natural ordering: digit runs compare as numbers, the rest case-insensitively.
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    fn parts(s: &str) -> Vec<(bool, u128, String)> {
        let mut out = Vec::new();
        let mut chars = s.chars().peekable();
        while let Some(&c) = chars.peek() {
            if c.is_ascii_digit() {
                let mut n = String::new();
                while let Some(&d) = chars.peek() {
                    if d.is_ascii_digit() {
                        n.push(d);
                        chars.next();
                    } else {
                        break;
                    }
                }
                out.push((true, n.parse::<u128>().unwrap_or(u128::MAX), String::new()));
            } else {
                let mut t = String::new();
                while let Some(&d) = chars.peek() {
                    if !d.is_ascii_digit() {
                        t.extend(d.to_lowercase());
                        chars.next();
                    } else {
                        break;
                    }
                }
                out.push((false, 0, t));
            }
        }
        out
    }
    let (pa, pb) = (parts(&a.replace('\\', "/")), parts(&b.replace('\\', "/")));
    for (x, y) in pa.iter().zip(pb.iter()) {
        let ord = match (x.0, y.0) {
            (true, true) => x.1.cmp(&y.1),
            (false, false) => x.2.cmp(&y.2),
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    pa.len().cmp(&pb.len())
}

/// Write the EPUB atomically (temporary file, then rename).
pub fn write_epub(
    out_path: &Path,
    title: &str,
    language: &str,
    items: &[PkgItem],
    spine: &[PkgSpine],
    cover_name: Option<&str>,
) -> Result<()> {
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = out_path.with_extension("epub.tmp");
    {
        let file = File::create(&tmp).with_context(|| format!("Creating {}", tmp.display()))?;
        let mut zip = ZipWriter::new(file);
        let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        let deflated = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
        zip.start_file("mimetype", stored)?;
        zip.write_all(b"application/epub+zip")?;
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

        let uid = uuid::Uuid::new_v4().to_string();
        let mut manifest = String::new();
        let mut id_of = std::collections::HashMap::new();
        for (i, it) in items.iter().enumerate() {
            let id = format!("item-{}", i + 1);
            let props = if cover_name == Some(it.name.as_str()) {
                " properties=\"cover-image\""
            } else {
                ""
            };
            manifest.push_str(&format!(
                "    <item id=\"{id}\" href=\"{}\" media-type=\"{}\"{props}/>\n",
                xml_escape(&encode_href(&it.name)),
                xml_escape(&it.media_type)
            ));
            id_of.insert(it.name.clone(), id);
            zip.start_file(format!("OEBPS/{}", it.name), deflated)?;
            zip.write_all(&it.data)?;
        }
        manifest.push_str("    <item id=\"glossarion-nav\" href=\"_glossarion_nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>\n");
        manifest.push_str("    <item id=\"glossarion-ncx\" href=\"_glossarion_toc.ncx\" media-type=\"application/x-dtbncx+xml\"/>\n");

        let mut spine_xml = String::new();
        let mut nav_links = String::new();
        let mut ncx_points = String::new();
        let mut n = 0usize;
        for s in spine {
            let Some(id) = id_of.get(&s.name) else {
                continue;
            };
            n += 1;
            let href = xml_escape(&encode_href(&s.name));
            let t = xml_escape(&s.title);
            spine_xml.push_str(&format!("    <itemref idref=\"{id}\"/>\n"));
            nav_links.push_str(&format!("      <li><a href=\"{href}\">{t}</a></li>\n"));
            ncx_points.push_str(&format!(
                "    <navPoint id=\"chapter-{n}\" playOrder=\"{n}\"><navLabel><text>{t}</text></navLabel><content src=\"{href}\"/></navPoint>\n"
            ));
        }
        let title_x = xml_escape(title);
        let cover_meta = cover_name
            .and_then(|c| id_of.get(c))
            .map(|id| format!("    <meta name=\"cover\" content=\"{id}\"/>\n"))
            .unwrap_or_default();
        let modified = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ");
        let lang = if language.trim().is_empty() {
            "und"
        } else {
            language.trim()
        };
        let opf = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="book-id">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="book-id">urn:uuid:{uid}</dc:identifier>
    <dc:title>{title_x}</dc:title>
    <dc:language>{}</dc:language>
    <meta property="dcterms:modified">{modified}</meta>
{cover_meta}  </metadata>
  <manifest>
{manifest}  </manifest>
  <spine toc="glossarion-ncx">
{spine_xml}  </spine>
</package>
"#,
            xml_escape(lang)
        );
        zip.start_file("OEBPS/content.opf", deflated)?;
        zip.write_all(opf.as_bytes())?;
        let nav = format!(
            r#"<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><meta charset="utf-8"/><title>{title_x}</title></head>
<body>
  <nav epub:type="toc" id="toc">
    <ol>
{nav_links}    </ol>
  </nav>
</body>
</html>
"#
        );
        zip.start_file("OEBPS/_glossarion_nav.xhtml", deflated)?;
        zip.write_all(nav.as_bytes())?;
        let ncx = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="urn:uuid:{uid}"/></head>
  <docTitle><text>{title_x}</text></docTitle>
  <navMap>
{ncx_points}  </navMap>
</ncx>
"#
        );
        zip.start_file("OEBPS/_glossarion_toc.ncx", deflated)?;
        zip.write_all(ncx.as_bytes())?;
        zip.finish()?;
    }
    if out_path.exists() {
        let _ = std::fs::remove_file(out_path);
    }
    std::fs::rename(&tmp, out_path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_order_and_href() {
        let mut v = vec!["p10.png", "p2.png", "P1.png"];
        v.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(v, vec!["P1.png", "p2.png", "p10.png"]);
        assert_eq!(encode_href("a b/ü.png"), "a%20b/%C3%BC.png");
    }

    #[test]
    fn writes_a_readable_epub() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("b.epub");
        let items = vec![PkgItem {
            name: "ch1.xhtml".into(),
            data: b"<html xmlns=\"http://www.w3.org/1999/xhtml\"><head><title>One</title></head><body><p>Hi</p></body></html>".to_vec(),
            media_type: "application/xhtml+xml".into(),
        }];
        let spine = vec![PkgSpine {
            name: "ch1.xhtml".into(),
            title: "One".into(),
        }];
        write_epub(&out, "Book", "en", &items, &spine, None).unwrap();
        let meta = crate::epub::inspect_epub(&out).unwrap();
        assert_eq!(meta.title, "Book");
        assert_eq!(meta.spine.len(), 1);
    }
}
