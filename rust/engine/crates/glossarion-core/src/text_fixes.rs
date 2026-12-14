//! Two repairs for model output that the EPUB build can apply (settings `fix_empty_attr_tags_epub` and
//! `fix_stray_p_gt_epub`). Ports of `fix_empty_attr_tags` (`src/_empty_attr_fix.py`) and
//! `fix_stray_p_gt_artifacts` (`src/html_tag_entities.py`).

use regex::Regex;
use std::sync::OnceLock;

const TAG_NAME: &str = r"[A-Za-z][A-Za-z0-9_:\-.]*";
const EMPTY_ATTR: &str = r#"[^\s=>/]+\s*=\s*(?:""|'')"#;

const STANDARD_TAGS: &[&str] = &[
    "html", "head", "body", "title", "meta", "link", "style", "script", "noscript", "p", "div",
    "span", "br", "hr", "img", "a", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li", "dl",
    "dt", "dd", "pre", "code", "em", "strong", "b", "i", "u", "s", "strike", "del", "ins", "mark",
    "small", "sub", "sup", "table", "thead", "tbody", "tr", "td", "th", "caption", "col",
    "colgroup", "blockquote", "q", "cite", "section", "article", "header", "footer", "nav",
    "main", "aside", "details", "summary", "figure", "figcaption", "form", "input", "button",
    "select", "option", "textarea", "label", "fieldset", "legend", "iframe", "canvas", "svg",
    "math", "video", "audio", "source", "track", "embed", "object", "param", "map", "area",
    "center", "font", "base",
];

fn should_rewrite(tag: &str, names: &[String]) -> bool {
    names.len() >= 2 || !STANDARD_TAGS.contains(&tag.to_ascii_lowercase().as_str())
}

fn attr_names(block: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r#"\s+([^\s=>/]+)\s*=\s*(?:""|'')"#).unwrap());
    re.captures_iter(block).map(|c| c[1].to_string()).collect()
}

/// `<p attr="" attr="">` and friends (tags whose attributes are all empty) become visible `&lt;tag attr&gt;`
/// text; `<br <="" p=""/>` becomes `<br></p>`.
pub fn fix_empty_attr_tags(text: &str) -> String {
    static MANGLED: OnceLock<Regex> = OnceLock::new();
    static OPEN: OnceLock<Regex> = OnceLock::new();
    static SELF_CLOSED: OnceLock<Regex> = OnceLock::new();
    let mangled = MANGLED.get_or_init(|| {
        Regex::new(&format!(
            r#"(?is)<({TAG_NAME})([^>]*?)\s+<=\s*(?:""|'')\s+({TAG_NAME})\s*=\s*(?:""|'')\s*/?>"#
        ))
        .unwrap()
    });
    let open = OPEN.get_or_init(|| {
        Regex::new(&format!(r"(?s)<({TAG_NAME})((?:\s+{EMPTY_ATTR})+)\s*>")).unwrap()
    });
    let self_closed = SELF_CLOSED.get_or_init(|| {
        Regex::new(&format!(r"(?s)<({TAG_NAME})((?:\s+{EMPTY_ATTR})+)\s*/>")).unwrap()
    });
    if text.is_empty() {
        return String::new();
    }
    let mut cur = mangled
        .replace_all(text, |c: &regex::Captures| {
            let real = c[2].trim();
            let opener = if real.is_empty() {
                format!("<{}>", &c[1])
            } else {
                format!("<{} {real}>", &c[1])
            };
            format!("{opener}</{}>", &c[3])
        })
        .into_owned();
    for _ in 0..20 {
        let mut out = String::with_capacity(cur.len());
        let mut last = 0usize;
        let mut changed = false;
        for m in open.captures_iter(&cur) {
            let whole = m.get(0).unwrap();
            if whole.start() < last {
                continue;
            }
            let tag = &m[1];
            let names = attr_names(&m[2]);
            if !should_rewrite(tag, &names) {
                continue;
            }
            // find the matching `</tag>` (the closing tag is matched case-sensitively, like a backreference)
            let needle = format!("</{tag}");
            let mut search_from = whole.end();
            let mut close: Option<(usize, usize)> = None;
            while let Some(pos) = cur[search_from..].find(&needle) {
                let start = search_from + pos;
                let after = &cur[start + needle.len()..];
                let trimmed = after.trim_start();
                if trimmed.starts_with('>') {
                    let end = start + needle.len() + (after.len() - trimmed.len()) + 1;
                    close = Some((start, end));
                    break;
                }
                search_from = start + needle.len();
            }
            let Some((cs, ce)) = close else { continue };
            out.push_str(&cur[last..whole.start()]);
            out.push_str(&format!("&lt;{tag} {}&gt;", names.join(" ")));
            out.push_str(&cur[whole.end()..cs]);
            last = ce;
            changed = true;
        }
        out.push_str(&cur[last..]);
        cur = out;
        if !changed {
            break;
        }
    }
    self_closed
        .replace_all(&cur, |c: &regex::Captures| {
            let names = attr_names(&c[2]);
            if should_rewrite(&c[1], &names) {
                format!("&lt;{} {}/&gt;", &c[1], names.join(" "))
            } else {
                c[0].to_string()
            }
        })
        .into_owned()
}

/// Remove stray paragraph-tag crumbs like `p&gt;` written as visible text after punctuation.
pub fn fix_stray_p_gt_artifacts(text: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(
            "(?i)([.,#!$%\\^&\\*;:{}=\\-_`~()?\"'\u{2019}\u{201c}\u{201d}\u{00bb}\u{00ab}\\]]|<p>)[\u{200b}\\s]*p(?:&gt;|>)[\\r\\n]*",
        )
        .unwrap()
    });
    re.replace_all(text, "$1").into_owned()
}

/// Every tag `fix_empty_attr_tags` would rewrite (2+ empty attributes, or one on a non-standard
/// tag), as literal matches. Port of `_iter_rewritable` (`src/_empty_attr_fix.py`).
fn rewritable_empty_attr_tags(text: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(&format!(r"(?s)<({TAG_NAME})((?:\s+{EMPTY_ATTR})+)\s*/?>")).unwrap()
    });
    re.captures_iter(text)
        .filter(|c| should_rewrite(&c[1], &attr_names(&c[2])))
        .map(|c| c[0].to_string())
        .collect()
}

/// `count_empty_attr_tags` of `src/_empty_attr_fix.py`: how many empty-attribute tags the fix
/// would rewrite (the QA scanner's "LLM token issue" count).
pub fn count_empty_attr_tags(text: &str) -> usize {
    rewritable_empty_attr_tags(text).len()
}

/// `find_empty_attr_tags`: up to `limit` of the tags counted by [`count_empty_attr_tags`].
pub fn find_empty_attr_tags(text: &str, limit: usize) -> Vec<String> {
    rewritable_empty_attr_tags(text).into_iter().take(limit).collect()
}

fn missing_bracket_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    // `<p"Hello"</p>`: an opening tag whose `>` was dropped right before a quote.
    RE.get_or_init(|| {
        Regex::new("(?i)<(?:p|h[1-6]|li|div|blockquote)[\"'\u{201c}\u{2018}\u{300c}\u{300e}]").unwrap()
    })
}

/// `count_missing_tag_brackets` of `src/_empty_attr_fix.py`.
pub fn count_missing_tag_brackets(text: &str) -> usize {
    missing_bracket_re().find_iter(text).count()
}

/// `find_missing_tag_brackets`: previews from the broken tag to the next `>` / `&gt;` (or 80 chars).
pub fn find_missing_tag_brackets(text: &str, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    for m in missing_bracket_re().find_iter(text) {
        // the match ends after the quote; Python's lookahead ends before it
        let quote_len = text[m.start()..m.end()].chars().last().map(|c| c.len_utf8()).unwrap_or(0);
        let name_end = m.end() - quote_len;
        let rest = &text[name_end..];
        // the earliest `>` or `&gt;` (start, end)
        let close = [rest.find('>').map(|i| (i, i + 1)), rest.find("&gt;").map(|i| (i, i + 4))]
            .into_iter()
            .flatten()
            .min_by_key(|(start, _)| *start);
        let end = match close {
            Some((_, e)) => name_end + e,
            None => {
                let mut e = name_end;
                for (n, (i, ch)) in rest.char_indices().enumerate() {
                    if n == 80 {
                        break;
                    }
                    e = name_end + i + ch.len_utf8();
                }
                e
            }
        };
        out.push(text[m.start()..end].to_string());
        if out.len() >= limit {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_rewritable_empty_attr_tags_and_missing_brackets() {
        let t = "<p class=\"\">ok</p><status effects=\"\" high=\"\"></status><x a=\"\"/>";
        assert_eq!(count_empty_attr_tags(t), 2);
        assert_eq!(find_empty_attr_tags(t, 1), vec!["<status effects=\"\" high=\"\">".to_string()]);
        let b = "<p\"Well, it's just a part.\"</p><p>fine</p><h2\u{201c}Hi\u{201d}&gt; x";
        assert_eq!(count_missing_tag_brackets(b), 2);
        let found = find_missing_tag_brackets(b, 10);
        assert_eq!(found[0], "<p\"Well, it's just a part.\"</p>");
        assert_eq!(found[1], "<h2\u{201c}Hi\u{201d}&gt;");
    }

    #[test]
    fn rewrites_empty_attribute_tags() {
        let t = "<p>He said <unique ability=\"\"></unique> and <status effects=\"\" high=\"\"></status> <p class=\"\">kept</p></p>";
        let out = fix_empty_attr_tags(t);
        assert!(out.contains("&lt;unique ability&gt;"), "{out}");
        assert!(out.contains("&lt;status effects high&gt;"), "{out}");
        assert!(out.contains("<p class=\"\">kept</p>"), "{out}");
        assert_eq!(fix_empty_attr_tags("<br <=\"\" p=\"\"/>"), "<br></p>");
        assert_eq!(fix_empty_attr_tags("<x a=\"\" b=\"\"/>"), "&lt;x a b/&gt;");
    }

    #[test]
    fn removes_stray_p_gt() {
        assert_eq!(fix_stray_p_gt_artifacts("Hello.p&gt;\nWorld"), "Hello.World");
        assert_eq!(fix_stray_p_gt_artifacts("A <p>p></p>"), "A <p></p>");
    }
}
