//! What Glossarion does to a chapter before it is sent for translation, and to the `<title>` tag.
//!
//! Ports of `src/TransateKRtoEN.py` (the `use_title_tag` / `ignore_header_tags` /
//! `remove_duplicate_h1_p` filters applied to `chapter["body"]`), `src/html_duplicate_cleanup.py`
//! (`remove_duplicate_heading_paragraph_pairs`) and `src/title_tag_translation.py`.
use glossarion_core::config::ConfigStore;
use regex::Regex;
use std::sync::OnceLock;

/// `title_tag_translation.should_translate_title_tags`: `skip_title_tag_translation` decides (default
/// on, so title tags stay untranslated); `use_title` is only read when that setting was never saved.
pub fn should_translate_title_tags(cfg: &ConfigStore) -> bool {
    if cfg.get("skip_title_tag_translation").ok().flatten().is_some() {
        return !cfg.get_bool_any(&["skip_title_tag_translation"], true);
    }
    if cfg.get("use_title").ok().flatten().is_some() {
        return cfg.get_bool_any(&["use_title"], false);
    }
    false
}

/// The filters the chapter body gets before it is sent (`TransateKRtoEN.py`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChapterFilters {
    /// `ignore_header`, only while batch header translation is on: h1-h3 are removed.
    pub ignore_headers: bool,
    /// `remove_duplicate_h1_p`.
    pub remove_duplicate_h1_p: bool,
}

impl ChapterFilters {
    pub fn from_config(cfg: &ConfigStore) -> Self {
        let s = crate::tsettings::Settings::new(cfg);
        let batch_translate_active = s.boolean("batch_translate_headers", true);
        Self {
            ignore_headers: s.boolean("ignore_header", false) && batch_translate_active,
            remove_duplicate_h1_p: s.boolean("remove_duplicate_h1_p", false),
        }
    }

    /// The chapter HTML as it is sent to the model.
    pub fn apply(&self, html: &str) -> String {
        let mut out = html.to_string();
        if self.ignore_headers {
            out = remove_h1_h3(&out);
        }
        if self.remove_duplicate_h1_p {
            out = remove_duplicate_heading_paragraph_pairs(&out);
        }
        out
    }
}

fn heading_1_3_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<h[1-3]\b[^>]*>.*?</h[1-3]\s*>").unwrap())
}

/// `for header_tag in body_soup.find_all(['h1', 'h2', 'h3']): header_tag.decompose()`.
pub fn remove_h1_h3(html: &str) -> String {
    heading_1_3_re().replace_all(html, "").into_owned()
}

fn decode_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&#160;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

fn tag_text(inner: &str) -> String {
    let stripped = crate::chunker::strip_tags(inner);
    decode_entities(&stripped).replace('\u{a0}', " ").trim().to_string()
}

/// `_comparison_text`: NFKC (full-width ASCII and the ideographic space folded), whitespace
/// collapsed, case folded.
fn comparison_text(inner: &str) -> String {
    let folded: String = tag_text(inner)
        .chars()
        .map(|c| match c as u32 {
            0xFF01..=0xFF5E => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            0x3000 => ' ',
            _ => c,
        })
        .collect();
    folded.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

const MEANINGFUL_EMPTY_TAGS: &[&str] = &[
    "audio", "canvas", "embed", "hr", "iframe", "img", "input", "math", "object", "picture",
    "select", "svg", "textarea", "video",
];

fn tag_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<!--.*?-->|<(/?)([A-Za-z][A-Za-z0-9]*)\b[^>]*?(/?)>").unwrap())
}

/// Whether the markup between a heading and a paragraph holds only what
/// `_first_non_empty_sibling` steps over: whitespace, comments and empty elements, all closed again
/// inside the gap (so the two are siblings).
fn gap_is_ignorable(gap: &str) -> bool {
    let mut stack: Vec<String> = Vec::new();
    let mut last = 0usize;
    let mut text = String::new();
    for m in tag_token_re().captures_iter(gap) {
        let whole = m.get(0).unwrap();
        text.push_str(&gap[last..whole.start()]);
        last = whole.end();
        let Some(name) = m.get(2) else {
            continue; // comment
        };
        let name = name.as_str().to_ascii_lowercase();
        if MEANINGFUL_EMPTY_TAGS.contains(&name.as_str()) {
            return false;
        }
        let closing = !m[1].is_empty();
        let self_closing = !m[3].is_empty() || matches!(name.as_str(), "br" | "wbr");
        if closing {
            if stack.pop().as_deref() != Some(name.as_str()) {
                return false;
            }
        } else if !self_closing {
            stack.push(name);
        }
    }
    text.push_str(&gap[last..]);
    stack.is_empty() && decode_entities(&text).replace('\u{a0}', " ").trim().is_empty()
}

fn heading_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<h[1-6]\b([^>]*)>(.*?)</h[1-6]\s*>").unwrap())
}

fn paragraph_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<p\b[^>]*>(.*?)</p\s*>").unwrap())
}

fn split_id_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"(?i)\bid\s*=\s*["']split-"#).unwrap())
}

/// `remove_duplicate_heading_paragraph_pairs`: a `<p>` right after (or else right before) an h1-h6
/// with the same text is removed; empty tags between them are ignored.
pub fn remove_duplicate_heading_paragraph_pairs(html: &str) -> String {
    let paragraphs: Vec<(usize, usize, String)> = paragraph_re()
        .captures_iter(html)
        .map(|c| {
            let m = c.get(0).unwrap();
            (m.start(), m.end(), comparison_text(&c[1]))
        })
        .collect();
    let mut removed: Vec<(usize, usize)> = Vec::new();
    for cap in heading_re().captures_iter(html) {
        let whole = cap.get(0).unwrap();
        if split_id_re().is_match(&cap[1]) {
            continue;
        }
        let text = tag_text(&cap[2]);
        if text.is_empty() || text.contains("SPLIT MARKER") {
            continue;
        }
        let key = comparison_text(&cap[2]);
        // the first non-empty sibling after the heading, when it is a paragraph
        let next = paragraphs
            .iter()
            .filter(|(s, _, _)| *s >= whole.end())
            .take_while(|(s, _, _)| gap_is_ignorable(&html[whole.end()..*s]))
            .find(|(s, e, _)| !gap_is_ignorable(&html[*s..*e]));
        if let Some((s, e, t)) = next {
            if *t == key && !removed.iter().any(|&(a, _)| a == *s) {
                removed.push((*s, *e));
                continue;
            }
        }
        // else the first non-empty sibling before it
        let prev = paragraphs
            .iter()
            .rev()
            .filter(|(_, e, _)| *e <= whole.start())
            .take_while(|(_, e, _)| gap_is_ignorable(&html[*e..whole.start()]))
            .find(|(s, e, _)| !gap_is_ignorable(&html[*s..*e]));
        if let Some((s, e, t)) = prev {
            if *t == key && !removed.iter().any(|&(a, _)| a == *s) {
                removed.push((*s, *e));
            }
        }
    }
    if removed.is_empty() {
        return html.to_string();
    }
    removed.sort();
    let mut out = String::with_capacity(html.len());
    let mut last = 0usize;
    for (s, e) in removed {
        if s < last {
            continue;
        }
        out.push_str(&html[last..s]);
        last = e;
    }
    out.push_str(&html[last..]);
    out
}

fn title_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)(<title\b[^>]*>)(.*?)(</title\s*>)").unwrap())
}

/// `title_tag_translation_payload`: the non-empty `<title>` tags of `markup`, one per line.
pub fn title_tag_payload(markup: &str) -> String {
    title_tag_re()
        .captures_iter(markup)
        .filter(|c| !tag_text(&c[2]).is_empty())
        .map(|c| c[0].to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Removes every `<title>` tag from translated text and returns the first one's text.
pub fn take_translated_title(text: &str) -> (Option<String>, String) {
    let first = title_tag_re()
        .captures(text)
        .map(|c| tag_text(&c[2]))
        .filter(|t| !t.is_empty());
    (first, title_tag_re().replace_all(text, "").into_owned())
}

fn escape_text(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Puts the translated title into the `<head>` of a chapter document (or wraps a fragment in one).
pub fn set_document_title(doc: &str, title: &str) -> String {
    let tag = format!("<title>{}</title>", escape_text(title.trim()));
    if title_tag_re().is_match(doc) {
        return title_tag_re()
            .replace(doc, |c: &regex::Captures| format!("{}{}{}", &c[1], escape_text(title.trim()), &c[3]))
            .into_owned();
    }
    if let Some(pos) = doc.to_ascii_lowercase().find("</head>") {
        return format!("{}{tag}{}", &doc[..pos], &doc[pos..]);
    }
    format!(
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"/>{tag}</head><body>\n{}\n</body></html>\n",
        doc.trim()
    )
}

/// `restore_translated_title_tags`: the translated title text goes back into the untouched source
/// document, only inside its `<title>` elements. `None` means the response is unusable.
pub fn restore_translated_title_tags(original: &str, translated: &str) -> Option<String> {
    let originals: Vec<_> = title_tag_re().captures_iter(original).collect();
    if originals.is_empty() {
        return None;
    }
    static FENCE_OPEN: OnceLock<Regex> = OnceLock::new();
    static FENCE_CLOSE: OnceLock<Regex> = OnceLock::new();
    static ANY_TAG: OnceLock<Regex> = OnceLock::new();
    let open = FENCE_OPEN.get_or_init(|| Regex::new(r"(?i)^```(?:x?html)?\s*(?:\r?\n)?").unwrap());
    let close = FENCE_CLOSE.get_or_init(|| Regex::new(r"(?:\r?\n)?```\s*$").unwrap());
    let any_tag = ANY_TAG.get_or_init(|| Regex::new(r"<[A-Za-z!/][^>]*>").unwrap());
    let value = translated.trim();
    let value = open.replace(value, "");
    let value = close.replace(&value, "").trim().to_string();

    let mut titles: Vec<String> = title_tag_re()
        .captures_iter(&value)
        .map(|c| tag_text(&c[2]))
        .filter(|t| !t.is_empty())
        .collect();
    if titles.is_empty() && originals.len() == 1 && !value.is_empty() && !any_tag.is_match(&value) {
        let plain = tag_text(&value);
        if !plain.is_empty() {
            titles.push(plain);
        }
    }
    if titles.len() != originals.len() {
        return None;
    }
    let mut it = titles.into_iter();
    Some(
        title_tag_re()
            .replace_all(original, |c: &regex::Captures| {
                format!("{}{}{}", &c[1], escape_text(&it.next().unwrap_or_default()), &c[3])
            })
            .into_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_duplicate_paragraph_after_or_before_heading() {
        let html = "<h1>Chapter 1</h1><p> </p><p>chapter  1</p><p>Body</p>";
        assert_eq!(remove_duplicate_heading_paragraph_pairs(html), "<h1>Chapter 1</h1><p> </p><p>Body</p>");
        let before = "<p>Ｔｉｔｌｅ</p>\n<h2>Title</h2><p>Text</p>";
        assert_eq!(remove_duplicate_heading_paragraph_pairs(before), "\n<h2>Title</h2><p>Text</p>");
        // an image between them keeps both; a split marker heading is left alone
        let img = "<h1>T</h1><p><img src=\"a.png\"/></p><p>T</p>";
        assert_eq!(remove_duplicate_heading_paragraph_pairs(img), img);
        let split = "<h1 id=\"split-1\">T</h1><p>T</p>";
        assert_eq!(remove_duplicate_heading_paragraph_pairs(split), split);
        // not siblings: the paragraph sits in another container
        let other = "<div><h1>T</h1></div><div><p>T</p></div>";
        assert_eq!(remove_duplicate_heading_paragraph_pairs(other), other);
    }

    #[test]
    fn filters_follow_the_settings() {
        let f = ChapterFilters { ignore_headers: true, remove_duplicate_h1_p: false };
        assert_eq!(f.apply("<h1>A</h1><h4>B</h4><p>C</p>"), "<h4>B</h4><p>C</p>");
        assert_eq!(ChapterFilters::default().apply("<h1>A</h1><p>A</p>"), "<h1>A</h1><p>A</p>");
    }

    #[test]
    fn title_tags_are_taken_and_restored() {
        assert_eq!(title_tag_payload("<head><title> </title><title>제목</title></head>"), "<title>제목</title>");
        let (t, rest) = take_translated_title("<title>Title</title>\n<p>Body</p>");
        assert_eq!(t.as_deref(), Some("Title"));
        assert_eq!(rest.trim(), "<p>Body</p>");
        let doc = "<html><head><meta charset=\"utf-8\"/></head><body><p>x</p></body></html>";
        assert!(set_document_title(doc, "A & B").contains("<title>A &amp; B</title></head>"));
        assert!(set_document_title("<p>x</p>", "T").contains("<head><meta charset=\"utf-8\"/><title>T</title></head>"));

        let src = "<html><head><title id=\"t\">표지</title></head><body><img src=\"a.png\"/></body></html>";
        let out = restore_translated_title_tags(src, "```html\n<title id=\"t\">Cover</title>\n```").unwrap();
        assert_eq!(out, src.replace("표지", "Cover"));
        assert_eq!(restore_translated_title_tags(src, "Cover").unwrap(), src.replace("표지", "Cover"));
        assert!(restore_translated_title_tags(src, "<p>Cover</p>").is_none());
    }
}
