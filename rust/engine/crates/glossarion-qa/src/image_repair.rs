//! "Auto Link / Image Tag Repair" (`qa_scanner_settings.auto_repair_image_links`), ported from
//! `scan_html_folder._auto_repair_flagged_pages` and `image_reference_map`.
//!
//! Before a scan, the pages the scan would flag for a missing, extra or changed image reference (or,
//! with the link target check on, a lost or changed link target) get their image links repaired
//! and their pictures put back inside the links that wrap them in the source page.
//!
//! PySide6 repairs an image reference by the identity of the extracted image file it came from
//! (its `images/` folder and the rename journal). The Rust app keeps no extracted image folder: a
//! translated page links the images by the source EPUB's own paths, which the book build reads from
//! the EPUB. So a changed reference is repaired back to the source page's reference, picture by
//! picture in document order, when the page has as many pictures as its source.

use regex::Regex;
use std::sync::OnceLock;

use crate::checks::{link_target_issues, QaCheckSettings};
use crate::file_checks::image_issues;

/// The page would be flagged by the image check, or (`check_link_targets`) by the link target check.
pub fn page_needs_repair(source_html: &str, translated_html: &str, check_link_targets: bool) -> bool {
    if !image_issues(source_html, translated_html).is_empty() {
        return true;
    }
    if !check_link_targets {
        return false;
    }
    let s = QaCheckSettings { check_missing_images: true, check_link_targets: true, ..QaCheckSettings::default() };
    link_target_issues(translated_html, Some(source_html), &s).iter().any(|i| {
        i.text.starts_with("missing_link_targets_") || i.text.starts_with("changed_link_targets_")
    })
}

fn tag_re() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    C.get_or_init(|| Regex::new(r"(?s)<(/?)([A-Za-z][\w:.-]*)\b[^>]*?(/?)>").expect("valid pattern"))
}

fn attr_re(name: &str) -> Regex {
    Regex::new(&format!(r#"(?is)\s{}\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))"#, regex::escape(name))).expect("valid pattern")
}

/// Value span (byte range inside `tag`) and value of attribute `name`.
fn attr_span(tag: &str, name: &str) -> Option<(usize, usize, String)> {
    let c = attr_re(name).captures(tag)?;
    let m = c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3))?;
    Some((m.start(), m.end(), m.as_str().to_string()))
}

/// `_basename`: the file name of a local reference ("" for a URL with a scheme, a data URL or none).
fn local_basename(url: &str) -> String {
    let u = crate::checks::unescape_entities(url).replace('\\', "/");
    static SCHEME: OnceLock<Regex> = OnceLock::new();
    let scheme = SCHEME.get_or_init(|| Regex::new(r"^(?i:[a-z][a-z0-9+.-]*:|//)").expect("valid pattern"));
    if scheme.is_match(u.trim()) {
        return String::new();
    }
    let path = u.split(['?', '#']).next().unwrap_or("");
    path.rsplit('/').next().unwrap_or("").to_string()
}

/// `is_interactive_image_src`: Glossarion's own Interactive Images are never repaired.
fn interactive(url: &str) -> bool {
    let value = url.split(['?', '#']).next().unwrap_or("").replace('\\', "/");
    let parts: Vec<&str> = value.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if parts.len() > 1 && parts[..parts.len() - 1].iter().any(|p| p.eq_ignore_ascii_case("Interactive_Images")) {
        return true;
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?i)^Glossarion_ch\d+_\d+\.(png|jpe?g|webp|gif)$").expect("valid pattern"));
    parts.last().is_some_and(|p| re.is_match(p))
}

/// One `<img>` of a page: the tag's byte span and the href of the `<a>` around it, if any.
#[derive(Debug, Clone)]
struct Picture {
    start: usize,
    end: usize,
    link: Option<String>,
}

fn pictures(html: &str) -> Vec<Picture> {
    let mut out = Vec::new();
    let mut links: Vec<Option<String>> = Vec::new();
    for m in tag_re().captures_iter(html) {
        let whole = m.get(0).expect("match");
        let name = m[2].to_ascii_lowercase();
        let closing = !m[1].is_empty();
        if name == "a" {
            if closing {
                links.pop();
            } else if m[3].is_empty() {
                links.push(attr_span(whole.as_str(), "href").map(|(_, _, v)| v));
            }
        } else if name == "img" && !closing {
            let link = links.iter().rev().find_map(|l| l.clone()).filter(|h| !h.is_empty());
            out.push(Picture { start: whole.start(), end: whole.end(), link });
        }
    }
    out
}

/// Repair the output page's `<img>` references that differ from the source page's, by position
/// when both have the same number of pictures (Interactive Images left alone). Returns the page and
/// `(old name, new name)` of each change.
pub fn repair_image_references(translated_html: &str, source_html: &str) -> (String, Vec<(String, String)>) {
    let src: Vec<String> = pictures(source_html)
        .iter()
        .filter_map(|p| attr_span(&source_html[p.start..p.end], "src").map(|(_, _, v)| v))
        .collect();
    let out_pics: Vec<Picture> = pictures(translated_html)
        .into_iter()
        .filter(|p| attr_span(&translated_html[p.start..p.end], "src").map(|(_, _, v)| !interactive(&v)).unwrap_or(true))
        .collect();
    if src.is_empty() || src.len() != out_pics.len() {
        return (translated_html.to_string(), Vec::new());
    }
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut changes = Vec::new();
    for (pic, want) in out_pics.iter().zip(&src) {
        let tag = &translated_html[pic.start..pic.end];
        let want_name = local_basename(want);
        if want_name.is_empty() {
            continue;
        }
        match attr_span(tag, "src") {
            Some((s, e, have)) => {
                if have == *want {
                    continue;
                }
                let have_name = local_basename(&have);
                if !have.is_empty() && have_name.is_empty() {
                    continue; // a remote / data image the translation put there: not this repair's
                }
                edits.push((pic.start + s, pic.start + e, want.clone()));
                changes.push((have_name, want_name));
            }
            None => {
                // <img> without src: give it the source's
                let insert = pic.start + "<img".len();
                edits.push((insert, insert, format!(" src=\"{want}\"")));
                changes.push((String::new(), want_name));
            }
        }
    }
    (splice(translated_html, edits), changes)
}

fn splice(html: &str, mut edits: Vec<(usize, usize, String)>) -> String {
    edits.sort_by_key(|e| std::cmp::Reverse(e.0));
    let mut out = html.to_string();
    for (s, e, text) in edits {
        out.replace_range(s..e, &text);
    }
    out
}

/// `relink_source_pictures`: put each picture back inside the link that wraps it in the source.
/// Pictures are paired by position, so nothing is done unless source and output have the same
/// number of pictures. The empty link an older build left right after the picture is removed.
pub fn relink_source_pictures(translated_html: &str, source_html: &str) -> (String, usize) {
    let src = pictures(source_html);
    let out = pictures(translated_html);
    if src.len() != out.len() {
        return (translated_html.to_string(), 0);
    }
    static EMPTY_LINK: OnceLock<Regex> = OnceLock::new();
    let empty_link = EMPTY_LINK.get_or_init(|| Regex::new(r"(?is)^<a\b[^>]*>\s*</a\s*>").expect("valid pattern"));
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for (s, o) in src.iter().zip(&out) {
        let Some(href) = s.link.as_ref() else { continue };
        if o.link.is_some() {
            continue;
        }
        let mut end = o.end;
        if let Some(m) = empty_link.find(&translated_html[o.end..]) {
            end = o.end + m.end();
        }
        let img = &translated_html[o.start..o.end];
        edits.push((o.start, end, format!("<a href=\"{href}\">{img}</a>")));
    }
    let n = edits.len();
    if n == 0 {
        return (translated_html.to_string(), 0);
    }
    (splice(translated_html, edits), n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_pages_with_changed_images_or_links() {
        let src = r##"<p><img src="../Images/a.jpg"/></p><a href="#n1">1</a>"##;
        assert!(!page_needs_repair(src, r##"<p><img src="../Images/a.jpg"/></p><a href="#n1">1</a>"##, true));
        assert!(page_needs_repair(src, r##"<p><img src="images/b.jpg"/></p><a href="#n1">1</a>"##, false));
        let lost_link = r#"<p><img src="../Images/a.jpg"/></p>1"#;
        assert!(page_needs_repair(src, lost_link, true));
        assert!(!page_needs_repair(src, lost_link, false));
    }

    #[test]
    fn repairs_references_by_position() {
        let src = r#"<img src="../Images/a.jpg"/><p>x</p><img src="../Images/b.png"/>"#;
        let out = r#"<img alt="A" src="a_translated.jpg"/><p>y</p><img src="../Images/b.png"/>"#;
        let (fixed, changes) = repair_image_references(out, src);
        assert_eq!(fixed, r#"<img alt="A" src="../Images/a.jpg"/><p>y</p><img src="../Images/b.png"/>"#);
        assert_eq!(changes, vec![("a_translated.jpg".to_string(), "a.jpg".to_string())]);
        // a different count: left alone
        let (same, none) = repair_image_references(r#"<img src="x.jpg"/>"#, src);
        assert_eq!((same.as_str(), none.len()), (r#"<img src="x.jpg"/>"#, 0));
        // Interactive Images are not counted or touched
        let with_interactive = format!(r#"{out}<img src="Interactive_Images/Glossarion_ch1_1.png"/>"#);
        let (fixed, changes) = repair_image_references(&with_interactive, src);
        assert_eq!(changes.len(), 1);
        assert!(fixed.ends_with(r#"<img src="Interactive_Images/Glossarion_ch1_1.png"/>"#));
    }

    #[test]
    fn puts_pictures_back_in_their_links() {
        let src = r#"<p><a href="big.html"><img src="a.jpg"/></a></p><p><img src="b.jpg"/></p>"#;
        let out = r#"<p><img src="a.jpg"/><a href="big.html"></a></p><p><img src="b.jpg"/></p>"#;
        let (fixed, n) = relink_source_pictures(out, src);
        assert_eq!(n, 1);
        assert_eq!(fixed, r#"<p><a href="big.html"><img src="a.jpg"/></a></p><p><img src="b.jpg"/></p>"#);
        // already linked: nothing to do
        assert_eq!(relink_source_pictures(&fixed, src).1, 0);
    }
}
