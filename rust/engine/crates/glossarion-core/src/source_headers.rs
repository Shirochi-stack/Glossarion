//! The source EPUB's chapter headers as PySide6 numbers them for `translated_headers.txt`
//! (`translate_headers_standalone.extract_source_chapters_with_opf_mapping` and
//! `numbered_source_headers`): the documents of the OPF spine (navigation, TOC, contents and cover
//! files without a digit in their name left out), each one's first `<h1>` (else `<h2>` ... `<h6>`)
//! text, and the documents that have one numbered in spine order from 1. Both apps writing the same
//! numbers keeps a file written by either one readable by the other.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

/// `get_basename_without_ext`: the file name without its `.html` / `.xhtml` / `.htm` / `.xml`
/// extensions (all of them, so `a.htm.xhtml` is `a`).
pub fn basename_without_ext(name: &str) -> String {
    let base = name.replace('\\', "/");
    let mut stem = base.rsplit('/').next().unwrap_or("").to_string();
    loop {
        let lower = stem.to_ascii_lowercase();
        match [".html", ".xhtml", ".htm", ".xml"].iter().find(|ext| lower.ends_with(*ext)) {
            Some(ext) if stem.len() > ext.len() => stem.truncate(stem.len() - ext.len()),
            _ => break,
        }
    }
    stem
}

/// PySide6 skips spine documents named like navigation unless the name has a digit (`nav01`).
fn is_skipped_nav_name(basename: &str) -> bool {
    let lc = basename.to_lowercase();
    !lc.chars().any(|c| c.is_ascii_digit()) && ["nav", "toc", "contents", "cover"].iter().any(|k| lc.contains(k))
}

/// The value of attribute `name` of a start tag (XML: character references decoded).
fn attr(tag: &str, name: &str) -> Option<String> {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE.get_or_init(|| regex::Regex::new(r#"(?s)\s([A-Za-z_][\w:.-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')"#).unwrap());
    re.captures_iter(tag)
        .find(|c| c[1].eq_ignore_ascii_case(name))
        .and_then(|c| c.get(2).or_else(|| c.get(3)).map(|m| decode_entities(m.as_str())))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() && b[i + 1].is_ascii_hexdigit() && b[i + 2].is_ascii_hexdigit() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// HTML character references in heading text (what BeautifulSoup's `get_text` decodes).
fn decode_entities(s: &str) -> String {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE.get_or_init(|| regex::Regex::new(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);").unwrap());
    re.replace_all(s, |c: &regex::Captures| {
        let body = &c[1];
        let ch = if let Some(hex) = body.strip_prefix("#x").or_else(|| body.strip_prefix("#X")) {
            u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
        } else if let Some(dec) = body.strip_prefix('#') {
            dec.parse::<u32>().ok().and_then(char::from_u32)
        } else {
            match body {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                "mdash" => Some('\u{2014}'),
                "ndash" => Some('\u{2013}'),
                "hellip" => Some('\u{2026}'),
                "lsquo" => Some('\u{2018}'),
                "rsquo" => Some('\u{2019}'),
                "ldquo" => Some('\u{201c}'),
                "rdquo" => Some('\u{201d}'),
                "middot" => Some('\u{b7}'),
                "laquo" => Some('\u{ab}'),
                "raquo" => Some('\u{bb}'),
                "copy" => Some('\u{a9}'),
                _ => None,
            }
        };
        ch.map(|c| c.to_string()).unwrap_or_else(|| c[0].to_string())
    })
    .into_owned()
}

/// The first heading of a chapter: the first `<h1>`'s text, else the first `<h2>`'s, ... `<h6>`
/// (tags dropped, character references decoded, XML control characters removed, trimmed).
pub fn first_heading_text(html: &str) -> Option<String> {
    static COMMENT: OnceLock<regex::Regex> = OnceLock::new();
    static TAG: OnceLock<regex::Regex> = OnceLock::new();
    static CONTROL: OnceLock<regex::Regex> = OnceLock::new();
    let comment = COMMENT.get_or_init(|| regex::Regex::new(r"(?s)<!--.*?-->").unwrap());
    let tag = TAG.get_or_init(|| regex::Regex::new(r"(?s)<[^>]*>").unwrap());
    let control = CONTROL.get_or_init(|| regex::Regex::new(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]").unwrap());
    for level in 1..=6 {
        let re = regex::Regex::new(&format!(r"(?i)<h{level}\b[^>]*>([\s\S]*?)</h{level}\s*>")).ok()?;
        let Some(c) = re.captures(html) else { continue };
        let inner = comment.replace_all(&c[1], "");
        let text = decode_entities(&tag.replace_all(&inner, ""));
        let text = control.replace_all(&text, "").trim().to_string();
        if !text.is_empty() {
            return Some(text);
        }
    }
    None
}

/// `extract_source_chapters_with_opf_mapping`: the spine documents in order (archive paths) and
/// each one's first heading by [`basename_without_ext`] (documents without a heading left out).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SourceHeaderMapping {
    pub spine: Vec<String>,
    pub headers: HashMap<String, String>,
}

fn read_mapping(epub: &Path) -> Option<SourceHeaderMapping> {
    let mut zip = zip::ZipArchive::new(std::fs::File::open(epub).ok()?).ok()?;
    let mut spine = Vec::new();
    if let Ok(opf_path) = crate::epub::find_opf_path(&mut zip) {
        let mut opf = String::new();
        if zip.by_name(&opf_path).ok().map(|mut e| e.read_to_string(&mut opf).is_ok()).unwrap_or(false) {
            let opf_dir = Path::new(&opf_path).parent().map(|p| p.to_string_lossy().replace('\\', "/")).unwrap_or_default();
            static ITEM: OnceLock<regex::Regex> = OnceLock::new();
            static ITEMREF: OnceLock<regex::Regex> = OnceLock::new();
            let item_re = ITEM.get_or_init(|| regex::Regex::new(r"(?is)<(?:[A-Za-z_][\w.-]*:)?item\b[^>]*>").unwrap());
            let itemref_re = ITEMREF.get_or_init(|| regex::Regex::new(r"(?is)<(?:[A-Za-z_][\w.-]*:)?itemref\b[^>]*>").unwrap());
            let mut manifest: HashMap<String, String> = HashMap::new();
            for m in item_re.find_iter(&opf) {
                let tag = m.as_str();
                let (Some(id), Some(href)) = (attr(tag, "id"), attr(tag, "href")) else { continue };
                let href = percent_decode(&href);
                let media = attr(tag, "media-type").unwrap_or_default().to_lowercase();
                let lc = href.to_lowercase();
                if !id.is_empty()
                    && !href.is_empty()
                    && (media.contains("html") || lc.ends_with(".html") || lc.ends_with(".xhtml") || lc.ends_with(".htm"))
                {
                    manifest.insert(id, crate::epub::join_zip_path(&opf_dir, &href));
                }
            }
            for m in itemref_re.find_iter(&opf) {
                let Some(path) = attr(m.as_str(), "idref").and_then(|id| manifest.get(&id).cloned()) else { continue };
                let base = path.rsplit('/').next().unwrap_or(&path).to_string();
                if !is_skipped_nav_name(&base) {
                    spine.push(path);
                }
            }
        }
    }
    let files: Vec<String> = if spine.is_empty() {
        // no OPF spine: the content files in alphabetical order
        let mut names: Vec<String> = zip
            .file_names()
            .filter_map(|n| n.ok().map(|c| c.into_owned()))
            .filter(|n| (n.ends_with(".html") || n.ends_with(".xhtml") || n.ends_with(".htm")) && !n.starts_with("__MACOSX"))
            .filter(|n| !is_skipped_nav_name(n.rsplit('/').next().unwrap_or(n)))
            .collect();
        names.sort();
        names
    } else {
        spine.clone()
    };
    let mut headers = HashMap::new();
    for file in &files {
        let Ok(mut entry) = zip.by_name(file) else { continue };
        let mut raw = Vec::new();
        if entry.read_to_end(&mut raw).is_err() || raw.is_empty() {
            continue;
        }
        if let Some(title) = first_heading_text(&String::from_utf8_lossy(&raw)) {
            headers.insert(basename_without_ext(file), title);
        }
    }
    Some(SourceHeaderMapping { spine, headers })
}

/// [`SourceHeaderMapping`] of `epub`, read once per file version (path, modification time, size).
pub fn source_header_mapping(epub: &Path) -> SourceHeaderMapping {
    type Key = (PathBuf, Option<SystemTime>, u64);
    static CACHE: Mutex<Option<(Key, SourceHeaderMapping)>> = Mutex::new(None);
    let Ok(meta) = std::fs::metadata(epub) else { return SourceHeaderMapping::default() };
    let abs = std::fs::canonicalize(epub).unwrap_or_else(|_| epub.to_path_buf());
    let key: Key = (abs, meta.modified().ok(), meta.len());
    if let Ok(guard) = CACHE.lock() {
        if let Some((k, m)) = guard.as_ref() {
            if *k == key {
                return m.clone();
            }
        }
    }
    let mapping = read_mapping(epub).unwrap_or_default();
    if let Ok(mut guard) = CACHE.lock() {
        *guard = Some((key, mapping.clone()));
    }
    mapping
}

/// `numbered_source_headers`: `(source basename, header)` of the spine documents that have a header,
/// in spine order; the chapter number is the position + 1.
pub fn numbered_source_headers(mapping: &SourceHeaderMapping) -> Vec<(String, String)> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for file in &mapping.spine {
        let basename = basename_without_ext(file);
        if let Some(title) = mapping.headers.get(&basename) {
            if seen.insert(basename.clone()) {
                out.push((basename, title.clone()));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn numbers_only_spine_documents_with_a_header() {
        let tmp = tempfile::tempdir().unwrap();
        let epub = tmp.path().join("b.epub");
        let mut zw = zip::ZipWriter::new(std::fs::File::create(&epub).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        zw.start_file("META-INF/container.xml", o).unwrap();
        zw.write_all(br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#).unwrap();
        zw.start_file("OEBPS/content.opf", o).unwrap();
        zw.write_all(
            br#"<package xmlns="http://www.idpf.org/2007/opf"><manifest>
            <item id="cov" href="Text/cover.xhtml" media-type="application/xhtml+xml"/>
            <item id="a" href="Text/intro.xhtml" media-type="application/xhtml+xml"/>
            <item id="b" href="Text/ch%201.xhtml" media-type="application/xhtml+xml"/>
            <item id="c" href="Text/ch2.xhtml" media-type="application/xhtml+xml"/>
            <item id="img" href="Images/a.jpg" media-type="image/jpeg"/>
            </manifest><spine><itemref idref="cov"/><itemref idref="a"/><itemref idref="b"/><itemref idref="c"/></spine></package>"#,
        )
        .unwrap();
        for (name, body) in [
            ("OEBPS/Text/cover.xhtml", "<h1>Cover</h1>"),
            ("OEBPS/Text/intro.xhtml", "<p>no heading</p>"),
            ("OEBPS/Text/ch 1.xhtml", "<h2>Second level</h2><h1> One &amp; <b>Only</b>\x1b </h1>"),
            ("OEBPS/Text/ch2.xhtml", "<h1></h1><h3>Two</h3>"),
        ] {
            zw.start_file(name, o).unwrap();
            zw.write_all(body.as_bytes()).unwrap();
        }
        zw.finish().unwrap();
        let mapping = source_header_mapping(&epub);
        assert_eq!(mapping.spine.len(), 3, "the cover is left out");
        assert_eq!(
            numbered_source_headers(&mapping),
            vec![("ch 1".to_string(), "One & Only".to_string()), ("ch2".to_string(), "Two".to_string())]
        );
        assert_eq!(basename_without_ext("Text/a.htm.xhtml"), "a");
    }
}
