//! HTML / HTM / XHTML chapters and chapter ZIPs as EPUB books (port of `src/html_archive_epub.py`).
//! The sources are not changed: well-formed XHTML is kept byte for byte, loose HTML is normalized
//! to XHTML, and every other file keeps its path.

use anyhow::{anyhow, bail, Context, Result};
use quick_xml::events::Event;
use quick_xml::Reader;
use regex::Regex;
use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use crate::epub_package::{media_type_for_ext, natural_cmp, write_epub, PkgItem, PkgSpine};
use crate::subtitle_formats::decode_subtitle;

pub const HTML_EXTENSIONS: [&str; 3] = ["html", "htm", "xhtml"];

/// Largest total size read from one archive (a guard against ZIP bombs).
const MAX_ARCHIVE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

pub fn is_html_ext(ext: &str) -> bool {
    HTML_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

fn ext_of(name: &str) -> String {
    Path::new(name)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

/// A member path that cannot leave the archive, or `None` for unsafe and junk entries.
pub fn safe_member_name(raw: &str) -> Result<Option<String>> {
    let name = raw.replace('\\', "/");
    if name.ends_with('/') {
        return Ok(None);
    }
    if name.starts_with('/') {
        bail!("Unsafe archive path: {raw}");
    }
    let mut parts: Vec<&str> = Vec::new();
    for (i, p) in name.split('/').enumerate() {
        if p == ".." || (i == 0 && p.contains(':')) {
            bail!("Unsafe archive path: {raw}");
        }
        if p.is_empty() || p == "." {
            continue;
        }
        parts.push(p);
    }
    let Some(last) = parts.last() else {
        return Ok(None);
    };
    let lc = last.to_ascii_lowercase();
    if parts[0].eq_ignore_ascii_case("__MACOSX")
        || last.starts_with("._")
        || matches!(lc.as_str(), ".ds_store" | "thumbs.db" | "desktop.ini")
    {
        return Ok(None);
    }
    Ok(Some(parts.join("/")))
}

/// All members of a ZIP (name -> bytes), refusing unsafe paths, duplicates and oversized archives.
pub fn read_zip_members(path: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    let file = std::fs::File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut total = 0u64;
    let mut seen = HashSet::new();
    let mut out = BTreeMap::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(name) = safe_member_name(&entry.name()?)? else {
            continue;
        };
        if !seen.insert(name.to_ascii_lowercase()) {
            bail!("Duplicate archive path: {name}");
        }
        total = total.saturating_add(entry.size());
        if total > MAX_ARCHIVE_BYTES {
            bail!("Archive is too large to import");
        }
        let mut buf = Vec::with_capacity(entry.size().min(64 * 1024 * 1024) as usize);
        (&mut entry).take(MAX_ARCHIVE_BYTES).read_to_end(&mut buf)?;
        out.insert(name, buf);
    }
    Ok(out)
}

/// A ZIP that already is an EPUB (it has a package and a container).
pub fn is_epub_zip(path: &Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(mut zip) = zip::ZipArchive::new(file) else {
        return false;
    };
    let mut has_container = false;
    let mut has_opf = false;
    for i in 0..zip.len() {
        if let Ok(n) = zip.by_index_raw(i).and_then(|e| e.name().map(|n| n.to_ascii_lowercase())) {
            if n == "meta-inf/container.xml" {
                has_container = true;
            }
            if n.ends_with(".opf") {
                has_opf = true;
            }
        }
    }
    has_container && has_opf
}

/// A ZIP with HTML chapters and only book resources (images, styles, fonts, media).
pub fn is_html_archive(path: &Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(mut zip) = zip::ZipArchive::new(file) else {
        return false;
    };
    let mut html = 0usize;
    for i in 0..zip.len() {
        let Ok(e) = zip.by_index_raw(i) else {
            return false;
        };
        let Ok(raw) = e.name() else {
            return false;
        };
        let Ok(Some(name)) = safe_member_name(&raw) else {
            if e.is_dir() {
                continue;
            }
            // junk entries are fine, unsafe ones are not
            if safe_member_name(&raw).is_err() {
                return false;
            }
            continue;
        };
        let ext = ext_of(&name);
        if is_html_ext(&ext) {
            html += 1;
        } else if media_type_for_ext(&ext).is_none() {
            return false;
        }
    }
    html > 0
}

fn decode_basic_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

fn strip_tags(s: &str) -> String {
    static TAG: OnceLock<Regex> = OnceLock::new();
    let tag = TAG.get_or_init(|| Regex::new(r"(?s)<[^>]+>").unwrap());
    decode_basic_entities(&tag.replace_all(s, ""))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// `<title>` first, then the first non-empty `<h1>`/`<h2>`, then the file name.
pub fn html_title(text: &str, fallback: &str) -> String {
    static TITLE: OnceLock<Regex> = OnceLock::new();
    static HEAD: OnceLock<Regex> = OnceLock::new();
    let title = TITLE.get_or_init(|| Regex::new(r"(?is)<title\b[^>]*>(.*?)</title>").unwrap());
    let head = HEAD.get_or_init(|| Regex::new(r"(?is)<h[12]\b[^>]*>(.*?)</h[12]>").unwrap());
    for re in [title, head] {
        for c in re.captures_iter(text) {
            let t = strip_tags(&c[1]);
            if !t.is_empty() {
                return t;
            }
        }
    }
    fallback.to_string()
}

fn html_lang(text: &str) -> String {
    static LANG: OnceLock<Regex> = OnceLock::new();
    let re = LANG.get_or_init(|| {
        Regex::new(r#"(?is)<html\b[^>]*?\b(?:xml:)?lang\s*=\s*["']([^"']+)["']"#).unwrap()
    });
    re.captures(text)
        .map(|c| c[1].trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "und".into())
}

fn is_wellformed_xhtml(text: &str) -> bool {
    if !text.contains("http://www.w3.org/1999/xhtml") {
        return false;
    }
    let mut reader = Reader::from_str(text);
    let mut buf = Vec::new();
    let mut root: Option<String> = None;
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => {
                if root.is_none() {
                    root = Some(String::from_utf8_lossy(e.local_name().as_ref()).to_string());
                }
            }
            Ok(Event::Eof) => break,
            Err(_) => return false,
            _ => {}
        }
        buf.clear();
    }
    root.as_deref() == Some("html")
}

const VOID: [&str; 14] = [
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];

fn escape_text(s: &str) -> String {
    static ENT: OnceLock<Regex> = OnceLock::new();
    let ent = ENT.get_or_init(|| {
        Regex::new(r"^&(?:[A-Za-z][A-Za-z0-9]*|#[0-9]+|#[xX][0-9a-fA-F]+);").unwrap()
    });
    let mut out = String::with_capacity(s.len() + 16);
    for (i, ch) in s.char_indices() {
        match ch {
            '&' => {
                if ent.is_match(&s[i..]) {
                    out.push('&');
                } else {
                    out.push_str("&amp;");
                }
            }
            '<' => out.push_str("&lt;"),
            c if is_xml_char(c) => out.push(c),
            _ => {}
        }
    }
    out
}

fn is_xml_char(c: char) -> bool {
    let cp = c as u32;
    cp == 0x09
        || cp == 0x0A
        || cp == 0x0D
        || (0x20..=0xD7FF).contains(&cp)
        || (0xE000..=0xFFFD).contains(&cp)
        || (0x10000..=0x10FFFF).contains(&cp)
}

/// Named HTML entities that are not predefined in XML, as numeric references.
fn numeric_entities(s: &str) -> String {
    static NAMED: OnceLock<Regex> = OnceLock::new();
    let re = NAMED.get_or_init(|| Regex::new(r"&([A-Za-z][A-Za-z0-9]*);").unwrap());
    re.replace_all(s, |c: &regex::Captures| {
        let cp: Option<u32> = match &c[1] {
            "amp" | "lt" | "gt" | "quot" | "apos" => return c[0].to_string(),
            "nbsp" => Some(0xA0),
            "copy" => Some(0xA9),
            "reg" => Some(0xAE),
            "hellip" => Some(0x2026),
            "mdash" => Some(0x2014),
            "ndash" => Some(0x2013),
            "lsquo" => Some(0x2018),
            "rsquo" => Some(0x2019),
            "ldquo" => Some(0x201C),
            "rdquo" => Some(0x201D),
            "laquo" => Some(0xAB),
            "raquo" => Some(0xBB),
            "bull" => Some(0x2022),
            "middot" => Some(0xB7),
            "times" => Some(0xD7),
            "deg" => Some(0xB0),
            "trade" => Some(0x2122),
            "euro" => Some(0x20AC),
            "pound" => Some(0xA3),
            "yen" => Some(0xA5),
            "sect" => Some(0xA7),
            "para" => Some(0xB6),
            "shy" => Some(0xAD),
            "ensp" => Some(0x2002),
            "emsp" => Some(0x2003),
            "thinsp" => Some(0x2009),
            "zwnj" => Some(0x200C),
            "zwj" => Some(0x200D),
            "lrm" => Some(0x200E),
            "rlm" => Some(0x200F),
            _ => None,
        };
        match cp {
            Some(v) => format!("&#{v};"),
            None => c[0].to_string(),
        }
    })
    .into_owned()
}

fn normalize_attrs(attrs: &str) -> String {
    static ATTR: OnceLock<Regex> = OnceLock::new();
    let re = ATTR.get_or_init(|| {
        Regex::new(r#"([^\s=/"'<>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?"#).unwrap()
    });
    let mut seen = HashSet::new();
    let mut out = String::new();
    for c in re.captures_iter(attrs) {
        let name = &c[1];
        if !name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | ':' | '.'))
            || name.starts_with(|ch: char| ch.is_ascii_digit() || ch == '-')
        {
            continue;
        }
        if !seen.insert(name.to_ascii_lowercase()) {
            continue;
        }
        let value = c
            .get(2)
            .or_else(|| c.get(3))
            .or_else(|| c.get(4))
            .map(|m| m.as_str().to_string())
            .unwrap_or_else(|| name.to_string());
        let value = escape_text(&numeric_entities(&value)).replace('"', "&quot;");
        out.push_str(&format!(" {name}=\"{value}\""));
    }
    out
}

fn implied_close(top: &str, new: &str) -> bool {
    match top {
        "p" => matches!(
            new,
            "p" | "div" | "ul" | "ol" | "table" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6"
                | "blockquote" | "pre" | "dl" | "hr" | "form" | "section" | "article"
        ),
        "li" => new == "li",
        "dt" | "dd" => matches!(new, "dt" | "dd"),
        "td" | "th" => matches!(new, "td" | "th" | "tr"),
        "tr" => new == "tr",
        "option" => new == "option",
        _ => false,
    }
}

/// Loose HTML fragment to well-formed XHTML: escapes text, quotes attributes, self-closes void tags and
/// balances the open elements.
pub fn fragment_to_xhtml(src: &str) -> String {
    static TAG: OnceLock<Regex> = OnceLock::new();
    let tag = TAG.get_or_init(|| {
        Regex::new(r#"<(/?)([A-Za-z][A-Za-z0-9:_.-]*)((?:"[^"]*"|'[^']*'|[^>"'])*)>"#).unwrap()
    });
    let src = numeric_entities(src);
    let mut out = String::with_capacity(src.len() + 64);
    let mut stack: Vec<String> = Vec::new();
    let mut last = 0usize;
    for m in tag.captures_iter(&src) {
        let whole = m.get(0).unwrap();
        out.push_str(&escape_text(&src[last..whole.start()]));
        last = whole.end();
        let closing = &m[1] == "/";
        let raw_name = &m[2];
        let name = if raw_name.contains(':') {
            raw_name.to_string()
        } else {
            raw_name.to_ascii_lowercase()
        };
        let attrs_raw = &m[3];
        if closing {
            if VOID.contains(&name.as_str()) {
                continue;
            }
            if let Some(pos) = stack.iter().rposition(|n| *n == name) {
                while stack.len() > pos {
                    let n = stack.pop().unwrap();
                    out.push_str(&format!("</{n}>"));
                }
            }
            continue;
        }
        let self_closed = attrs_raw.trim_end().ends_with('/');
        let attrs = normalize_attrs(attrs_raw.trim_end().trim_end_matches('/'));
        if VOID.contains(&name.as_str()) || self_closed {
            out.push_str(&format!("<{name}{attrs}/>"));
            continue;
        }
        while let Some(top) = stack.last() {
            if implied_close(top, &name) {
                let n = stack.pop().unwrap();
                out.push_str(&format!("</{n}>"));
            } else {
                break;
            }
        }
        out.push_str(&format!("<{name}{attrs}>"));
        stack.push(name);
    }
    out.push_str(&escape_text(&src[last..]));
    while let Some(n) = stack.pop() {
        out.push_str(&format!("</{n}>"));
    }
    out
}

/// One chapter as XHTML bytes plus its title and language.
pub fn to_xhtml(data: &[u8], fallback_title: &str) -> (Vec<u8>, String, String) {
    let (text, _) = decode_subtitle(data);
    let title = html_title(&text, fallback_title);
    let lang = html_lang(&text);
    if is_wellformed_xhtml(&text) {
        return (data.to_vec(), title, lang);
    }
    static DECL: OnceLock<Regex> = OnceLock::new();
    static DOCTYPE: OnceLock<Regex> = OnceLock::new();
    static COMMENT: OnceLock<Regex> = OnceLock::new();
    static SCRIPT: OnceLock<Regex> = OnceLock::new();
    static HEAD: OnceLock<Regex> = OnceLock::new();
    static BODY: OnceLock<Regex> = OnceLock::new();
    static HEAD_ITEM: OnceLock<Regex> = OnceLock::new();
    static WRAP: OnceLock<Regex> = OnceLock::new();
    let decl = DECL.get_or_init(|| Regex::new(r"(?s)^\s*<\?xml\b.*?\?>").unwrap());
    let doctype = DOCTYPE.get_or_init(|| Regex::new(r"(?is)<!DOCTYPE[^>]*>").unwrap());
    let comment = COMMENT.get_or_init(|| Regex::new(r"(?s)<!--.*?-->").unwrap());
    let script = SCRIPT.get_or_init(|| Regex::new(r"(?is)<script\b.*?</script\s*>").unwrap());
    let head = HEAD.get_or_init(|| Regex::new(r"(?is)<head\b[^>]*>(.*?)</head\s*>").unwrap());
    let body = BODY.get_or_init(|| Regex::new(r"(?is)<body\b[^>]*>(.*?)(?:</body\s*>|$)").unwrap());
    let head_item = HEAD_ITEM
        .get_or_init(|| Regex::new(r"(?is)<link\b[^>]*>|<style\b.*?</style\s*>").unwrap());
    let wrap = WRAP.get_or_init(|| Regex::new(r"(?is)</?(?:html|body|head)\b[^>]*>").unwrap());

    let mut t = decl.replace(&text, "").into_owned();
    t = doctype.replace_all(&t, "").into_owned();
    t = comment.replace_all(&t, "").into_owned();
    t = script.replace_all(&t, "").into_owned();
    let head_extras: String = head
        .captures(&t)
        .map(|c| {
            head_item
                .find_iter(&c[1])
                .map(|m| fragment_to_xhtml(m.as_str()))
                .collect::<String>()
        })
        .unwrap_or_default();
    let body_html = match body.captures(&t) {
        Some(c) => c[1].to_string(),
        None => {
            let no_head = head.replace_all(&t, "").into_owned();
            wrap.replace_all(&no_head, "").into_owned()
        }
    };
    let body_x = fragment_to_xhtml(&body_html);
    let lang_x = crate::epub_package::xml_escape(&lang);
    let xhtml = format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<!DOCTYPE html>\n<html xmlns=\"http://www.w3.org/1999/xhtml\" lang=\"{lang_x}\" xml:lang=\"{lang_x}\">\n<head><meta charset=\"utf-8\"/><title>{}</title>{head_extras}</head>\n<body>\n{body_x}\n</body>\n</html>\n",
        crate::epub_package::xml_escape(&title)
    );
    (xhtml.into_bytes(), title, lang)
}

/// Build the EPUB from archive members (name -> bytes); returns the chapter count.
fn build_epub(members: &BTreeMap<String, Vec<u8>>, title: &str, out: &Path) -> Result<usize> {
    let mut names: Vec<&String> = members.keys().collect();
    names.sort_by(|a, b| natural_cmp(a, b));
    let mut items = Vec::new();
    let mut spine = Vec::new();
    let mut language = String::new();
    for name in names {
        let data = &members[name];
        let ext = ext_of(name);
        if is_html_ext(&ext) {
            let leaf = Path::new(name)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| name.clone());
            let (bytes, ch_title, lang) = to_xhtml(data, &leaf);
            if language.is_empty() {
                language = lang;
            }
            items.push(PkgItem {
                name: name.clone(),
                data: bytes,
                media_type: "application/xhtml+xml".into(),
            });
            spine.push(PkgSpine {
                name: name.clone(),
                title: ch_title,
            });
        } else if let Some(mt) = media_type_for_ext(&ext) {
            items.push(PkgItem {
                name: name.clone(),
                data: data.clone(),
                media_type: mt.to_string(),
            });
        }
    }
    if spine.is_empty() {
        bail!("ZIP contains no HTML chapter files.");
    }
    write_epub(out, title, &language, &items, &spine, None)?;
    Ok(spine.len())
}

pub fn convert_html_archive_to_epub(
    archive: &Path,
    epub_out: &Path,
    title: Option<&str>,
) -> Result<usize> {
    if archive == epub_out {
        bail!("EPUB output must differ from the source ZIP.");
    }
    let members = read_zip_members(archive)?;
    for name in members.keys() {
        let ext = ext_of(name);
        if !is_html_ext(&ext) && media_type_for_ext(&ext).is_none() && ext != "opf" && ext != "xml" {
            bail!("Unsupported member in HTML archive: {name}");
        }
    }
    let default_title = archive
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Book".into());
    build_epub(&members, title.unwrap_or(&default_title), epub_out)
}

fn css_urls(css: &str) -> Vec<String> {
    static COMMENT: OnceLock<Regex> = OnceLock::new();
    static URL: OnceLock<Regex> = OnceLock::new();
    static IMPORT: OnceLock<Regex> = OnceLock::new();
    let comment = COMMENT.get_or_init(|| Regex::new(r"(?s)/\*.*?\*/").unwrap());
    let url = URL.get_or_init(|| {
        Regex::new(r#"(?i)url\(\s*(?:"([^"]*)"|'([^']*)'|([^)]*?))\s*\)"#).unwrap()
    });
    let import = IMPORT.get_or_init(|| Regex::new(r#"(?i)@import\s+["']([^"']+)["']"#).unwrap());
    let css = comment.replace_all(css, "");
    let mut out: Vec<String> = url
        .captures_iter(&css)
        .filter_map(|c| c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3)))
        .map(|m| m.as_str().trim().to_string())
        .collect();
    out.extend(import.captures_iter(&css).map(|c| c[1].to_string()));
    out
}

fn document_urls(text: &str, ext: &str) -> Vec<String> {
    if ext == "css" {
        return css_urls(text);
    }
    static ELEM: OnceLock<Regex> = OnceLock::new();
    static ATTR: OnceLock<Regex> = OnceLock::new();
    static STYLE: OnceLock<Regex> = OnceLock::new();
    let elem = ELEM.get_or_init(|| {
        Regex::new(
            r"(?is)<(?:img|source|audio|video|script|input|track|embed|object|link|image|use)\b[^>]*>",
        )
        .unwrap()
    });
    let attr = ATTR.get_or_init(|| {
        Regex::new(
            r#"(?is)\b(?:src|poster|data|href|xlink:href|srcset)\s*=\s*(?:"([^"]*)"|'([^']*)')"#,
        )
        .unwrap()
    });
    let style = STYLE.get_or_init(|| Regex::new(r"(?is)<style\b[^>]*>(.*?)</style\s*>").unwrap());
    let mut out = Vec::new();
    for e in elem.find_iter(text) {
        for a in attr.captures_iter(e.as_str()) {
            let v = a.get(1).or_else(|| a.get(2)).map(|m| m.as_str()).unwrap_or("");
            // srcset lists "url descriptor" pairs
            for part in v.split(',') {
                if let Some(first) = part.trim().split_whitespace().next() {
                    out.push(first.to_string());
                }
            }
        }
    }
    for s in style.captures_iter(text) {
        out.extend(css_urls(&s[1]));
    }
    // inline style="...url(...)"
    static INLINE: OnceLock<Regex> = OnceLock::new();
    let inline = INLINE.get_or_init(|| Regex::new(r#"(?is)\bstyle\s*=\s*"([^"]*)""#).unwrap());
    for s in inline.captures_iter(text) {
        out.extend(css_urls(&s[1]));
    }
    out
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            ) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The local resources (images, styles, fonts, media) one HTML file refers to, inside the folder
/// above the file. Remote URLs and links to other chapters are not followed.
fn collect_html_file_resources(html_path: &Path) -> Result<Vec<PathBuf>> {
    let html_path = std::fs::canonicalize(html_path)?;
    let html_dir = html_path.parent().map(Path::to_path_buf).unwrap_or_default();
    let boundary = html_dir.parent().map(Path::to_path_buf).unwrap_or_else(|| html_dir.clone());
    let mut found: Vec<PathBuf> = vec![html_path.clone()];
    let mut seen: HashSet<PathBuf> = HashSet::new();
    seen.insert(html_path.clone());
    let mut pending = vec![html_path];
    while let Some(path) = pending.pop() {
        if found.len() > 5000 {
            break;
        }
        let data = std::fs::read(&path)?;
        let (text, _) = decode_subtitle(&data);
        let ext = ext_of(&path.to_string_lossy());
        for reference in document_urls(&text, &ext) {
            let reference = reference.trim();
            let before_hash = reference.split('#').next().unwrap_or("");
            let before_query = before_hash.split('?').next().unwrap_or("");
            if before_query.is_empty() || before_query.contains("://") || before_query.starts_with("//") {
                continue;
            }
            if before_query.starts_with("data:") || before_query.starts_with("mailto:") {
                continue;
            }
            let rel = percent_decode(before_query).replace('\\', "/");
            if rel.starts_with('/') || rel.contains(':') {
                continue;
            }
            let Some(dir) = path.parent() else { continue };
            let Ok(resolved) = std::fs::canonicalize(dir.join(&rel)) else {
                continue;
            };
            let r_ext = ext_of(&resolved.to_string_lossy());
            if media_type_for_ext(&r_ext).is_none()
                || !resolved.is_file()
                || !resolved.starts_with(&boundary)
                || !seen.insert(resolved.clone())
            {
                continue;
            }
            found.push(resolved.clone());
            if r_ext == "css" || r_ext == "svg" {
                pending.push(resolved);
            }
        }
    }
    Ok(found)
}

fn common_root(paths: &[PathBuf]) -> PathBuf {
    let mut root: Vec<Component> = paths[0]
        .parent()
        .map(|p| p.components().collect())
        .unwrap_or_default();
    for p in &paths[1..] {
        let comps: Vec<Component> = p.parent().map(|x| x.components().collect()).unwrap_or_default();
        let n = root.iter().zip(comps.iter()).take_while(|(a, b)| a == b).count();
        root.truncate(n);
    }
    root.iter().collect()
}

/// Package one HTML chapter and the local resources it refers to as an EPUB. Returns the chapter count (1).
pub fn convert_html_file_to_epub(html_path: &Path, epub_out: &Path) -> Result<usize> {
    let ext = ext_of(&html_path.to_string_lossy());
    if !is_html_ext(&ext) {
        bail!("Standalone chapter input must be HTML, HTM, or XHTML.");
    }
    let canonical = std::fs::canonicalize(html_path)?;
    let paths = collect_html_file_resources(html_path)?;
    let root = common_root(&paths);
    let mut members: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for p in &paths {
        let rel = p
            .strip_prefix(&root)
            .map_err(|_| anyhow!("Resource outside the book folder: {}", p.display()))?;
        let name = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        if *p != canonical && is_html_ext(&ext_of(&name)) {
            continue;
        }
        members.insert(name, std::fs::read(p)?);
    }
    let title = html_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Chapter".into());
    build_epub(&members, &title, epub_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loose_html_becomes_xhtml() {
        let html = b"<html><head><title>Ch &amp; One</title></head><body><p>Hello<br>world &copy; 1 & 2<p>Second <img src=a.png></body></html>";
        let (bytes, title, lang) = to_xhtml(html, "x.html");
        let s = String::from_utf8(bytes).unwrap();
        assert_eq!(title, "Ch & One");
        assert_eq!(lang, "und");
        assert!(s.contains("<p>Hello<br/>world &#169; 1 &amp; 2</p><p>Second <img src=\"a.png\"/></p>"));
        assert!(is_wellformed_xhtml(&s));
    }

    #[test]
    fn wellformed_xhtml_is_kept() {
        let x = "<?xml version=\"1.0\"?><html xmlns=\"http://www.w3.org/1999/xhtml\" lang=\"ja\"><head><title>T</title></head><body><p>x</p></body></html>";
        let (bytes, _, lang) = to_xhtml(x.as_bytes(), "f");
        assert_eq!(bytes, x.as_bytes());
        assert_eq!(lang, "ja");
    }

    #[test]
    fn unsafe_member_names_are_refused() {
        assert!(safe_member_name("../x.html").is_err());
        assert!(safe_member_name("/etc/x.html").is_err());
        assert!(safe_member_name("c:/x.html").is_err());
        assert_eq!(safe_member_name("__MACOSX/a.html").unwrap(), None);
        assert_eq!(safe_member_name("a\\b.html").unwrap(), Some("a/b.html".into()));
    }

    #[test]
    fn archive_and_file_become_epubs() {
        let tmp = tempfile::tempdir().unwrap();
        let zip_path = tmp.path().join("book.zip");
        {
            use std::io::Write;
            let f = std::fs::File::create(&zip_path).unwrap();
            let mut z = zip::ZipWriter::new(f);
            let o = zip::write::SimpleFileOptions::default();
            z.start_file("ch2.html", o).unwrap();
            z.write_all(b"<html><body><h1>Two</h1><p>b</p></body></html>").unwrap();
            z.start_file("ch10.html", o).unwrap();
            z.write_all(b"<html><body><h1>Ten</h1><p>c</p></body></html>").unwrap();
            z.start_file("img/a.png", o).unwrap();
            z.write_all(&[1, 2, 3]).unwrap();
            z.finish().unwrap();
        }
        assert!(is_html_archive(&zip_path));
        assert!(!is_epub_zip(&zip_path));
        let epub = tmp.path().join("out.epub");
        assert_eq!(convert_html_archive_to_epub(&zip_path, &epub, None).unwrap(), 2);
        let meta = crate::epub::inspect_epub(&epub).unwrap();
        assert_eq!(meta.spine.len(), 2);

        let dir = tmp.path().join("site");
        std::fs::create_dir_all(dir.join("img")).unwrap();
        std::fs::write(dir.join("img/pic.png"), [9, 9]).unwrap();
        std::fs::write(dir.join("page.html"), "<html><body><p>x</p><img src=\"img/pic.png\"></body></html>").unwrap();
        let epub2 = tmp.path().join("one.epub");
        assert_eq!(convert_html_file_to_epub(&dir.join("page.html"), &epub2).unwrap(), 1);
        assert!(crate::epub::read_epub_entry_bytes(&epub2, "OEBPS/img/pic.png").is_ok());
    }
}
