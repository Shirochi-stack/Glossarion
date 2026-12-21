use anyhow::{anyhow, Context, Result};
use quick_xml::events::Event;
use quick_xml::Reader;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use zip::ZipArchive;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpineChapter {
    pub spine_index: usize,
    pub idref: String,
    pub href: String,
    pub full_path: String,
    pub title: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpubMetadata {
    pub title: String,
    pub author: String,
    pub language: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub subjects: Vec<String>,
    #[serde(default)]
    pub publisher: String,
    pub cover_path: Option<String>,
    pub opf_path: String,
    pub spine: Vec<SpineChapter>,
    pub illustrations: Vec<String>,
}

const IMAGE_EXTS: &[&str] = &[".jpg", ".jpeg", ".png", ".webp", ".gif", ".svg", ".avif"];

fn decode_basic_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&#160;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
}

/// Returns true if `title` looks like a generic filename stem (`chapter0004`, `ch01`,
/// `text_0009`, `Chapter 4`) or matches the raw href stem/key rather than a real chapter title.
pub fn is_generic_chapter_stem(title: &str, href: &str, key: &str) -> bool {
    static STEM_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let t = title.trim();
    if t.is_empty() {
        return true;
    }
    if !key.is_empty() && t.eq_ignore_ascii_case(key.trim()) {
        return true;
    }
    if let Some(stem) = Path::new(href).file_stem().and_then(|s| s.to_str()) {
        if !stem.is_empty() && t.eq_ignore_ascii_case(stem) {
            return true;
        }
    }
    let re = STEM_RE.get_or_init(|| {
        regex::Regex::new(r"(?i)^(?:chapter|chap|ch|section|sec|part|text|item|file|index|split|xhtml|html|p|c)[_\-\s]*\d+(?:[_\-\.]\d+)*$").unwrap()
    });
    re.is_match(t)
}

fn clean_heading_candidate(raw: &str) -> Option<String> {
    static TAG_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let tag_re = TAG_RE.get_or_init(|| regex::Regex::new(r"(?is)<[^>]+>").unwrap());
    let stripped = tag_re.replace_all(raw, " ");
    let decoded = decode_basic_entities(&stripped);
    let cleaned = decoded.split_whitespace().collect::<Vec<_>>().join(" ");
    let lc = cleaned.to_ascii_lowercase();
    if !cleaned.is_empty()
        && cleaned.chars().count() <= 140
        && lc != "untitled"
        && lc != "unknown"
        && cleaned != "未知"
    {
        Some(cleaned)
    } else {
        None
    }
}

/// Extract the best chapter heading from HTML/XHTML.
/// Prefers body headings (`<h1>`/`<h2>`/`<h3>`) over `<title>` because many EPUBs put raw
/// filenames like `chapter0004` inside `<head><title>` while placing the real title in `<h1>`.
pub fn extract_html_heading(html: &str) -> Option<String> {
    static BODY_HEADING_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static TITLE_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let body_re = BODY_HEADING_RE.get_or_init(|| {
        regex::Regex::new(r"(?is)<(?:h1|h2|h3)\b[^>]*>(.*?)</(?:h1|h2|h3)>").unwrap()
    });
    let title_re = TITLE_RE.get_or_init(|| regex::Regex::new(r"(?is)<title\b[^>]*>(.*?)</title>").unwrap());

    for cap in body_re.captures_iter(html) {
        if let Some(cleaned) = clean_heading_candidate(&cap[1]) {
            if !is_generic_chapter_stem(&cleaned, "", "") {
                return Some(cleaned);
            }
        }
    }
    for cap in title_re.captures_iter(html) {
        if let Some(cleaned) = clean_heading_candidate(&cap[1]) {
            if !is_generic_chapter_stem(&cleaned, "", "") {
                return Some(cleaned);
            }
        }
    }
    None
}

/// Parse NCX (`toc.ncx`) or EPUB3 navigation (`nav`) labels keyed by normalized archive path.
fn parse_toc_titles<R: Read + std::io::Seek>(
    archive: &mut ZipArchive<R>,
    opf_dir: &str,
    manifest: &HashMap<String, (String, String)>,
) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut ncx_paths = Vec::new();
    for (href, props) in manifest.values() {
        let lc = href.to_ascii_lowercase();
        if lc.ends_with(".ncx") || props.split_whitespace().any(|p| p == "nav") {
            ncx_paths.push(join_zip_path(opf_dir, href));
        }
    }
    for toc_path in ncx_paths {
        let Ok(mut f) = archive.by_name(&toc_path) else {
            continue;
        };
        let mut raw = Vec::new();
        if f.read_to_end(&mut raw).is_err() {
            continue;
        }
        let xml = String::from_utf8_lossy(&raw);
        let toc_dir = Path::new(&toc_path)
            .parent()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();

        if toc_path.to_ascii_lowercase().ends_with(".ncx") {
            static NAVPOINT_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
            let re = NAVPOINT_RE.get_or_init(|| {
                regex::Regex::new(
                    r#"(?is)<navLabel\b[^>]*>.*?<text\b[^>]*>(.*?)</text>.*?</navLabel>\s*<content\b[^>]*\bsrc\s*=\s*["']([^"']+)["']"#,
                )
                .unwrap()
            });
            for cap in re.captures_iter(&xml) {
                if let Some(label) = clean_heading_candidate(&cap[1]) {
                    if !is_generic_chapter_stem(&label, "", "") {
                        let target = join_zip_path(&toc_dir, &cap[2]);
                        map.entry(target).or_insert(label);
                    }
                }
            }
        } else {
            static NAV_A_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
            let re = NAV_A_RE.get_or_init(|| {
                regex::Regex::new(r#"(?is)<a\b[^>]*\bhref\s*=\s*["']([^"']+)["'][^>]*>(.*?)</a>"#)
                    .unwrap()
            });
            for cap in re.captures_iter(&xml) {
                if let Some(label) = clean_heading_candidate(&cap[2]) {
                    if !is_generic_chapter_stem(&label, "", "") {
                        let target = join_zip_path(&toc_dir, &cap[1]);
                        map.entry(target).or_insert(label);
                    }
                }
            }
        }
    }
    map
}

fn friendly_special_label(href: &str) -> Option<&'static str> {
    let base = Path::new(href)
        .file_stem()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match base.as_str() {
        "cover" | "coverpage" | "cover_page" => Some("Cover"),
        "toc" | "nav" | "contents" | "tableofcontents" => Some("Table of Contents"),
        "copyright" | "colophon" | "imprint" => Some("Copyright"),
        "titlepage" | "title_page" | "metadata" => Some("Title Page"),
        _ => None,
    }
}

fn percent_decode(input: &str) -> String {
    let clean = input.split('#').next().unwrap_or(input);
    let clean = clean.split('?').next().unwrap_or(clean);
    let bytes = clean.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(crate) fn join_zip_path(dir: &str, href: &str) -> String {
    let decoded = percent_decode(href);
    let combined = if dir.is_empty() {
        decoded
    } else {
        format!(
            "{}/{}",
            dir.trim_end_matches('/'),
            decoded.trim_start_matches('/')
        )
    };
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

pub(crate) fn find_opf_path<R: Read + std::io::Seek>(archive: &mut ZipArchive<R>) -> Result<String> {
    if let Ok(mut container) = archive.by_name("META-INF/container.xml") {
        let mut xml = String::new();
        container.read_to_string(&mut xml)?;
        let mut reader = Reader::from_str(&xml);
        let mut buf = Vec::new();
        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Empty(e)) | Ok(Event::Start(e))
                    if e.local_name().as_ref() == b"rootfile" =>
                {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == b"full-path" {
                            let val = attr.unescape_value()?.to_string();
                            if !val.is_empty() {
                                return Ok(val);
                            }
                        }
                    }
                }
                Ok(Event::Eof) => break,
                Err(_) => break,
                _ => {}
            }
            buf.clear();
        }
    }
    for i in 0..archive.len() {
        if let Ok(name) = archive.by_index(i).and_then(|f| f.name().map(|n| n.into_owned())) {
            if name.to_ascii_lowercase().ends_with(".opf") {
                return Ok(name);
            }
        }
    }
    Err(anyhow!("No OPF package document found in EPUB"))
}

/// Fast native Rust EPUB inspector: parses OPF metadata, exact spine order, cover, and illustrations.
pub fn inspect_epub(path: &Path) -> Result<EpubMetadata> {
    let file = File::open(path).with_context(|| format!("Opening EPUB {}", path.display()))?;
    let mut archive = ZipArchive::new(file)?;
    let opf_path = find_opf_path(&mut archive)?;
    let opf_dir = Path::new(&opf_path)
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();

    let mut opf_xml = String::new();
    archive.by_name(&opf_path)?.read_to_string(&mut opf_xml)?;

    let mut title = String::new();
    let mut author = String::new();
    let mut language = String::new();
    let mut description = String::new();
    let mut subjects: Vec<String> = Vec::new();
    let mut publisher = String::new();
    let mut cover_id: Option<String> = None;
    let mut manifest: HashMap<String, (String, String)> = HashMap::new(); // id -> (href, properties)
    let mut spine_ids: Vec<String> = Vec::new();

    let mut reader = Reader::from_str(&opf_xml);
    let mut buf = Vec::new();
    let mut current_tag = String::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let name = String::from_utf8_lossy(e.local_name().as_ref()).to_ascii_lowercase();
                current_tag = name.clone();
                if name == "meta" {
                    let mut m_name = String::new();
                    let mut m_content = String::new();
                    for attr in e.attributes().flatten() {
                        match attr.key.as_ref() {
                            b"name" => {
                                m_name = attr.unescape_value().unwrap_or_default().to_string()
                            }
                            b"content" => {
                                m_content = attr.unescape_value().unwrap_or_default().to_string()
                            }
                            _ => {}
                        }
                    }
                    if m_name.eq_ignore_ascii_case("cover") && !m_content.is_empty() {
                        cover_id = Some(m_content);
                    }
                } else if name == "item" {
                    parse_manifest_item(&e, &mut manifest, &mut cover_id);
                } else if name == "itemref" {
                    parse_spine_itemref(&e, &mut spine_ids);
                }
            }
            Ok(Event::Empty(e)) => {
                let name = String::from_utf8_lossy(e.local_name().as_ref()).to_ascii_lowercase();
                if name == "meta" {
                    let mut m_name = String::new();
                    let mut m_content = String::new();
                    for attr in e.attributes().flatten() {
                        match attr.key.as_ref() {
                            b"name" => {
                                m_name = attr.unescape_value().unwrap_or_default().to_string()
                            }
                            b"content" => {
                                m_content = attr.unescape_value().unwrap_or_default().to_string()
                            }
                            _ => {}
                        }
                    }
                    if m_name.eq_ignore_ascii_case("cover") && !m_content.is_empty() {
                        cover_id = Some(m_content);
                    }
                } else if name == "item" {
                    parse_manifest_item(&e, &mut manifest, &mut cover_id);
                } else if name == "itemref" {
                    parse_spine_itemref(&e, &mut spine_ids);
                }
            }
            Ok(Event::Text(t)) => {
                let txt = t.unescape().unwrap_or_default().trim().to_string();
                if !txt.is_empty() {
                    if current_tag == "title" && title.is_empty() {
                        title = txt;
                    } else if current_tag == "creator" && author.is_empty() {
                        author = txt;
                    } else if current_tag == "language" && language.is_empty() {
                        language = txt;
                    } else if current_tag == "description" {
                        if !description.is_empty() {
                            description.push('\n');
                        }
                        description.push_str(&txt);
                    } else if current_tag == "subject" {
                        if !subjects.contains(&txt) {
                            subjects.push(txt);
                        }
                    } else if current_tag == "publisher" && publisher.is_empty() {
                        publisher = txt;
                    }
                }
            }
            Ok(Event::End(_)) => current_tag.clear(),
            Ok(Event::Eof) => break,
            Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    if title.is_empty() {
        title = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "Untitled Book".to_string());
    }

    let cover_path = cover_id
        .as_ref()
        .and_then(|cid| manifest.get(cid))
        .map(|(href, _)| join_zip_path(&opf_dir, href));

    let toc_titles = parse_toc_titles(&mut archive, &opf_dir, &manifest);

    let mut spine = Vec::with_capacity(spine_ids.len());
    for (idx, idref) in spine_ids.into_iter().enumerate() {
        if let Some((href, _)) = manifest.get(&idref) {
            let full_path = join_zip_path(&opf_dir, href);
            let stem = Path::new(href)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| format!("Chapter {}", idx + 1));
            let extracted_title = if let Some(special) = friendly_special_label(href) {
                special.to_string()
            } else {
                // Read raw bytes so cutting at 8 KiB never fails on a split multi-byte UTF-8 CJK char!
                let html_heading = archive.by_name(&full_path).ok().and_then(|mut entry| {
                    let mut raw = Vec::with_capacity(8192);
                    let _ = entry.by_ref().take(8192).read_to_end(&mut raw);
                    let snippet = String::from_utf8_lossy(&raw);
                    extract_html_heading(&snippet)
                });
                html_heading
                    .or_else(|| toc_titles.get(&full_path).cloned())
                    .unwrap_or(stem)
            };
            spine.push(SpineChapter {
                spine_index: idx,
                idref,
                href: href.clone(),
                full_path,
                title: extracted_title,
            });
        }
    }

    let mut illustrations = Vec::new();
    for i in 0..archive.len() {
        if let Ok(name) = archive.by_index(i).and_then(|f| f.name().map(|n| n.into_owned())) {
            let lc = name.to_ascii_lowercase();
            if IMAGE_EXTS.iter().any(|ext| lc.ends_with(ext)) {
                illustrations.push(name);
            }
        }
    }
    illustrations.sort();

    Ok(EpubMetadata {
        title,
        author,
        language,
        description,
        subjects,
        publisher,
        cover_path,
        opf_path,
        spine,
        illustrations,
    })
}

fn parse_manifest_item(
    e: &quick_xml::events::BytesStart<'_>,
    manifest: &mut HashMap<String, (String, String)>,
    cover_id: &mut Option<String>,
) {
    let mut id = String::new();
    let mut href = String::new();
    let mut props = String::new();
    for attr in e.attributes().flatten() {
        match attr.key.as_ref() {
            b"id" => id = attr.unescape_value().unwrap_or_default().to_string(),
            b"href" => href = attr.unescape_value().unwrap_or_default().to_string(),
            b"properties" => props = attr.unescape_value().unwrap_or_default().to_string(),
            _ => {}
        }
    }
    if !id.is_empty() && !href.is_empty() {
        if props.split_whitespace().any(|p| p == "cover-image") {
            *cover_id = Some(id.clone());
        }
        manifest.insert(id, (href, props));
    }
}

fn parse_spine_itemref(e: &quick_xml::events::BytesStart<'_>, spine_ids: &mut Vec<String>) {
    for attr in e.attributes().flatten() {
        if attr.key.as_ref() == b"idref" {
            let val = attr.unescape_value().unwrap_or_default().to_string();
            if !val.is_empty() {
                spine_ids.push(val);
            }
        }
    }
}

/// Read a raw entry (HTML chapter or image bytes) out of an EPUB archive.
/// Falls back to case-insensitive suffix / basename matching if the exact path isn't found.
pub fn read_epub_entry_bytes(epub_path: &Path, entry_path: &str) -> Result<Vec<u8>> {
    let file = File::open(epub_path)?;
    let mut archive = ZipArchive::new(file)?;
    if let Ok(mut entry) = archive.by_name(entry_path) {
        let mut out = Vec::new();
        entry.read_to_end(&mut out)?;
        return Ok(out);
    }
    let needle = entry_path.trim_start_matches('/').to_ascii_lowercase();
    let needle_suffix = format!("/{needle}");
    let mut matched_idx = None;
    for i in 0..archive.len() {
        if let Ok(name) = archive.by_index(i).and_then(|f| f.name().map(|n| n.into_owned())) {
            let name_lc = name.to_ascii_lowercase();
            if name_lc == needle || name_lc.ends_with(&needle_suffix) {
                matched_idx = Some(i);
                break;
            }
        }
    }
    if let Some(i) = matched_idx {
        let mut entry = archive.by_index(i)?;
        let mut out = Vec::new();
        entry.read_to_end(&mut out)?;
        return Ok(out);
    }
    Err(anyhow::anyhow!(
        "Entry '{entry_path}' not found in {}",
        epub_path.display()
    ))
}

/// Read several chapters out of one EPUB, opening the archive once (same path matching as
/// [`read_epub_entry_bytes`]); `None` for an entry that is not found.
pub fn read_epub_chapters_html(epub_path: &Path, entry_paths: &[&str]) -> Vec<Option<String>> {
    let Ok(file) = File::open(epub_path) else {
        return vec![None; entry_paths.len()];
    };
    let Ok(mut archive) = ZipArchive::new(file) else {
        return vec![None; entry_paths.len()];
    };
    let names: Vec<String> = (0..archive.len())
        .filter_map(|i| archive.by_index(i).ok().and_then(|f| f.name().ok().map(|n| n.into_owned())))
        .collect();
    let lower: Vec<String> = names.iter().map(|n| n.to_ascii_lowercase()).collect();
    entry_paths
        .iter()
        .map(|entry_path| {
            let needle = entry_path.trim_start_matches('/').to_ascii_lowercase();
            if needle.is_empty() {
                return None;
            }
            let needle_suffix = format!("/{needle}");
            let idx = names.iter().position(|n| n == entry_path).or_else(|| {
                lower.iter().position(|n| *n == needle || n.ends_with(&needle_suffix))
            })?;
            let mut entry = archive.by_index(idx).ok()?;
            let mut out = Vec::new();
            entry.read_to_end(&mut out).ok()?;
            Some(String::from_utf8_lossy(&out).to_string())
        })
        .collect()
}

pub fn read_epub_chapter_html(epub_path: &Path, entry_path: &str) -> Result<String> {
    let bytes = read_epub_entry_bytes(epub_path, entry_path)?;
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

pub fn default_output_folder_for(source_path: &Path) -> PathBuf {
    let stem = source_path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "book".to_string());
    source_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(stem)
}

/// Produce a guaranteed-unique, filesystem-safe chapter output filename (`response_0001_slug.html`)
/// so unsanitized headings with `/`, `\`, `:`, `*`, `?`, `"`, `<`, `>`, `|` or duplicate headings
/// never fail or overwrite earlier chapters.
pub fn sanitize_chapter_filename(spine_index: usize, title_or_href: &str) -> String {
    let slug: String = title_or_href
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim_matches('_')
        .chars()
        .take(48)
        .collect();
    if slug.is_empty() {
        format!("response_{:04}.html", spine_index + 1)
    } else {
        format!("response_{:04}_{slug}.html", spine_index + 1)
    }
}

/// `retain_source_extension`: the chapter's output keeps its source file name (no `response_` prefix,
/// its own extension), as Glossarion's `should_retain_source_extension` names it. `None` when the name
/// is unusable or an earlier chapter already took it (that chapter then gets the usual name).
/// `decimal_chapters` ("Enable Decimal Chapter Detection", `create_chapter_filename`): a decimal chapter
/// name (`Chapter_1.5.xhtml`) keeps its number with the dots of the name as underscores (`Chapter_1_5.xhtml`).
pub fn retained_chapter_filename(
    href: &str,
    used: &mut std::collections::HashSet<String>,
    decimal_chapters: bool,
) -> Option<String> {
    let mut name = Path::new(&href.replace('\\', "/"))
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())?;
    if decimal_chapters {
        // `(\d+)\.(\d+)`: a dot between two digits
        let has_decimal = name.as_bytes().windows(3).any(|w| w[0].is_ascii_digit() && w[1] == b'.' && w[2].is_ascii_digit());
        if has_decimal {
            if let Some(dot) = name.rfind('.').filter(|&d| d > 0) {
                name = format!("{}{}", name[..dot].replace('.', "_"), &name[dot..]);
            }
        }
    }
    let bad = |c: char| matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|');
    if name.trim().is_empty() || name.contains(bad) || !used.insert(name.to_lowercase()) {
        return None;
    }
    Some(name)
}

/// Compute a stable SHA-256 hex digest for chapter content identity.
pub fn compute_content_hash(content: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(content.as_bytes());
    format!("{:x}", h.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn retained_names_keep_the_source_file_name_once() {
        let mut used = std::collections::HashSet::new();
        assert_eq!(retained_chapter_filename("Text/Section0001.xhtml", &mut used, true).as_deref(), Some("Section0001.xhtml"));
        assert_eq!(retained_chapter_filename("Other/section0001.XHTML", &mut used, true), None);
        assert_eq!(retained_chapter_filename("", &mut used, true), None);
        // decimal chapters: the name's dots become underscores, unless the setting is off
        assert_eq!(retained_chapter_filename("Text/Chapter_1.5.xhtml", &mut used, true).as_deref(), Some("Chapter_1_5.xhtml"));
        assert_eq!(retained_chapter_filename("Text/Chapter_2.5.xhtml", &mut used, false).as_deref(), Some("Chapter_2.5.xhtml"));
    }
    #[test]
    fn reads_several_chapters_with_one_open() {
        let dir = tempfile::tempdir().unwrap();
        let epub = dir.path().join("many.epub");
        {
            let mut zw = zip::ZipWriter::new(File::create(&epub).unwrap());
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("OEBPS/Text/Ch1.xhtml", opts).unwrap();
            zw.write_all("<p>一</p>".as_bytes()).unwrap();
            zw.start_file("OEBPS/Text/ch2.xhtml", opts).unwrap();
            zw.write_all(b"<p>two</p>").unwrap();
            zw.finish().unwrap();
        }
        let got = read_epub_chapters_html(&epub, &["OEBPS/Text/Ch1.xhtml", "text/ch2.xhtml", "missing.xhtml", ""]);
        assert_eq!(got, vec![Some("<p>一</p>".to_string()), Some("<p>two</p>".to_string()), None, None]);
        assert_eq!(read_epub_chapters_html(&dir.path().join("none.epub"), &["a"]), vec![None]);
    }

    #[test]
    fn parses_epub_metadata_and_spine_order() {
        let dir = tempfile::tempdir().unwrap();
        let epub = dir.path().join("sample.epub");
        {
            let f = File::create(&epub).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("META-INF/container.xml", opts).unwrap();
            zw.write_all(br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#).unwrap();
            zw.start_file("OEBPS/content.opf", opts).unwrap();
            zw.write_all(
                br#"<package>
                <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
                    <dc:title>Test Novel</dc:title>
                    <dc:creator>Author A</dc:creator>
                    <meta name="cover" content="cov"/>
                </metadata>
                <manifest>
                    <item id="cov" href="images/cover.jpg"/>
                    <item id="c2" href="Text/ch2.xhtml"/>
                    <item id="c1" href="Text/ch1.xhtml"/>
                </manifest>
                <spine>
                    <itemref idref="c1"/>
                    <itemref idref="c2"/>
                </spine>
            </package>"#,
            )
            .unwrap();
            zw.start_file("OEBPS/Text/ch1.xhtml", opts).unwrap();
            zw.write_all(b"<html><body><p>Hello Chapter 1</p></body></html>")
                .unwrap();
            zw.start_file("OEBPS/images/cover.jpg", opts).unwrap();
            zw.write_all(b"\xff\xd8\xff").unwrap();
            zw.finish().unwrap();
        }
        let meta = inspect_epub(&epub).unwrap();
        assert_eq!(meta.title, "Test Novel");
        assert_eq!(meta.author, "Author A");
        assert_eq!(meta.cover_path.as_deref(), Some("OEBPS/images/cover.jpg"));
        assert_eq!(meta.spine.len(), 2);
        assert_eq!(meta.spine[0].full_path, "OEBPS/Text/ch1.xhtml");
        assert_eq!(meta.spine[1].full_path, "OEBPS/Text/ch2.xhtml");
        assert_eq!(meta.illustrations, vec!["OEBPS/images/cover.jpg"]);
    }

    #[test]
    fn extracts_cjk_heading_even_when_byte_limit_splits_utf8_and_title_tag_is_filename() {
        let dir = tempfile::tempdir().unwrap();
        let epub = dir.path().join("cjk.epub");
        {
            let f = File::create(&epub).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("META-INF/container.xml", opts).unwrap();
            zw.write_all(br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#).unwrap();
            zw.start_file("OEBPS/content.opf", opts).unwrap();
            zw.write_all(
                r#"<package>
                <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
                    <dc:title>山河志异</dc:title>
                </metadata>
                <manifest>
                    <item id="c4" href="Text/chapter0004.xhtml"/>
                    <item id="c9" href="Text/chapter0009.xhtml"/>
                </manifest>
                <spine>
                    <itemref idref="c4"/>
                    <itemref idref="c9"/>
                </spine>
            </package>"#
                    .as_bytes(),
            )
            .unwrap();
            // Chapter 4: > 8192 bytes of 3-byte Chinese text so take(8192) cuts mid-UTF-8 char
            let mut body4 = String::from(
                "<html><head><title>chapter0004</title></head><body><h1>甲卷 蓼花繁 第四节 奇遇</h1><p>",
            );
            for _ in 0..3200 {
                body4.push('山');
            }
            body4.push_str("</p></body></html>");
            zw.start_file("OEBPS/Text/chapter0004.xhtml", opts).unwrap();
            zw.write_all(body4.as_bytes()).unwrap();

            // Chapter 9: generic <title>chapter0009</title> with real heading in <h2>
            let body9 = "<html><head><title>chapter0009</title></head><body><h2>甲卷 蓼花繁 第九节 迷雾</h2><p>正文内容</p></body></html>";
            zw.start_file("OEBPS/Text/chapter0009.xhtml", opts).unwrap();
            zw.write_all(body9.as_bytes()).unwrap();
            zw.finish().unwrap();
        }
        let meta = inspect_epub(&epub).unwrap();
        assert_eq!(meta.spine[0].title, "甲卷 蓼花繁 第四节 奇遇");
        assert_eq!(meta.spine[1].title, "甲卷 蓼花繁 第九节 迷雾");
        assert!(is_generic_chapter_stem("chapter0004", "Text/chapter0004.xhtml", ""));
        assert!(!is_generic_chapter_stem("甲卷 蓼花繁 第四节 奇遇", "Text/chapter0004.xhtml", ""));
    }
}
