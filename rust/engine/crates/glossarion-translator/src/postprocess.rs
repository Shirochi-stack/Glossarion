use regex::Regex;
use std::sync::OnceLock;

/// Remove AI Artifacts (`REMOVE_AI_ARTIFACTS`: off / low / medium / high; the older `light` and
/// `strong` names are low and high), exactly as Glossarion's `clean_ai_artifacts`
/// (see `output_cleanup.rs`).
pub fn strip_ai_artifacts(html: &str, level: &str) -> String {
    let lvl = match level.trim().to_ascii_lowercase().as_str() {
        "light" | "low" => "low",
        "medium" | "true" => "medium",
        "strong" | "high" => "high",
        _ => "off",
    };
    crate::output_cleanup::clean_ai_artifacts(html, lvl)
}

const VALID_HTML_TAGS: &[&str] = &[
    "html",
    "head",
    "meta",
    "title",
    "link",
    "style",
    "body",
    "div",
    "span",
    "p",
    "br",
    "hr",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "em",
    "i",
    "strong",
    "b",
    "u",
    "s",
    "del",
    "ins",
    "sub",
    "sup",
    "small",
    "mark",
    "blockquote",
    "pre",
    "code",
    "ul",
    "ol",
    "li",
    "dl",
    "dt",
    "dd",
    "table",
    "thead",
    "tbody",
    "tfoot",
    "tr",
    "th",
    "td",
    "caption",
    "figure",
    "figcaption",
    "img",
    "image",
    "svg",
    "a",
    "section",
    "article",
    "header",
    "footer",
    "nav",
    "aside",
    "main",
    "ruby",
    "rt",
    "rp",
    "center",
    "font",
    "cite",
    "q",
    "abbr",
];

fn is_valid_html_tag(name: &str) -> bool {
    let lc = name.to_ascii_lowercase();
    VALID_HTML_TAGS.iter().any(|&t| t == lc)
}

fn escaped_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"&lt;(/?)([a-zA-Z][a-zA-Z0-9]*)(\s[^&]*?)?(/?)&gt;").unwrap())
}

fn raw_angle_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<(/?)([a-zA-Z][a-zA-Z0-9_-]*)([^<>]*)>").unwrap())
}

fn img_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?is)<img\b[^>]*\bsrc\s*=\s*["']([^"']+)["'][^>]*/?>"#).unwrap()
    })
}

fn body_extract_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<body\b[^>]*>(.*)</body>").unwrap())
}

fn preamble_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:here\s+is\s+the\s+translation:?|here's\s+the\s+translation:?|translation:?|html)\s*\n+").unwrap()
    })
}

/// Unescape `&lt;p&gt;` / `&lt;em&gt;` / `&lt;img ...&gt;` back to real tags ONLY for known HTML tags.
pub fn unescape_valid_html_tag_entities(input: &str) -> String {
    escaped_tag_re()
        .replace_all(input, |caps: &regex::Captures| {
            let slash = &caps[1];
            let name = &caps[2];
            let attrs = caps.get(3).map(|m| m.as_str()).unwrap_or("");
            let self_close = &caps[4];
            if is_valid_html_tag(name) {
                let unescaped_attrs = attrs
                    .replace("&quot;", "\"")
                    .replace("&#39;", "'")
                    .replace("&apos;", "'");
                format!("<{slash}{name}{unescaped_attrs}{self_close}>")
            } else {
                caps[0].to_string()
            }
        })
        .into_owned()
}

/// Escape unknown angle-bracket prose like `<Status>`, `<Fireball>`, `<System Window>`
/// so browsers and EPUB readers display them as literal text instead of swallowing them.
pub fn escape_invalid_html_tags(input: &str) -> String {
    raw_angle_re()
        .replace_all(input, |caps: &regex::Captures| {
            let name = &caps[2];
            if is_valid_html_tag(name) {
                caps[0].to_string()
            } else {
                format!("&lt;{}{}{}&gt;", &caps[1], name, &caps[3])
            }
        })
        .into_owned()
}

/// Put back the images the model dropped, each between the same paragraphs it is between in the source
/// (the same place as `ImageTranslationPlan.place` in TransateKRtoEN.py).
pub fn restore_missing_images(source_html: &str, translated_html: &str) -> String {
    let name_of = |src: &str| {
        let clean = src.split(['?', '#']).next().unwrap_or(src);
        clean.rsplit(['/', '\\']).next().unwrap_or(clean).to_ascii_lowercase()
    };
    // (name, tag, place) of every source image
    let source: Vec<(String, String, usize)> = img_tag_re()
        .captures_iter(source_html)
        .map(|c| (name_of(&c[1]), c[0].to_string(), c.get(0).map(|m| m.start()).unwrap_or(0)))
        .collect();
    let mut present: Vec<(String, usize, usize)> = img_tag_re()
        .captures_iter(translated_html)
        .map(|c| {
            let whole = c.get(0).map(|m| (m.start(), m.end())).unwrap_or((0, 0));
            (name_of(&c[1]), whole.0, whole.1)
        })
        .collect();
    // where each source image is in the translation; a picture used twice is matched twice
    let located: Vec<Option<(usize, usize)>> = source
        .iter()
        .map(|(name, _, _)| {
            let i = present.iter().position(|(n, _, _)| n == name)?;
            let (_, start, end) = present.remove(i);
            Some((start, end))
        })
        .collect();
    if located.iter().all(Option::is_some) {
        return translated_html.to_string();
    }

    let source_ends = text_block_ends(source_html);
    let blocks = text_block_ends(translated_html);
    let lower = translated_html.to_ascii_lowercase();
    let body_start = lower.find("<body").and_then(|b| lower[b..].find('>').map(|e| b + e + 1)).unwrap_or(0);
    let body_end = lower.rfind("</body>").unwrap_or(translated_html.len());
    let before: Vec<usize> = source.iter().map(|(_, _, at)| source_ends.iter().filter(|(_, end)| end <= at).count()).collect();

    let mut inserts: Vec<(usize, String)> = Vec::new();
    for (i, (_, tag, _)) in source.iter().enumerate() {
        if located[i].is_some() {
            continue;
        }
        let count = before[i];
        // beside an image of the same gap that is still there
        let previous = (0..i).rev().take_while(|j| before[*j] == count).find_map(|j| located[j]);
        let following = (i + 1..source.len()).take_while(|j| before[*j] == count).find_map(|j| located[j]);
        let at = if let Some((_, end)) = previous {
            after_closing_tag(translated_html, end)
        } else if let Some((start, _)) = following {
            before_opening_tag(translated_html, start)
        } else if blocks.is_empty() {
            if count == 0 && !source_ends.is_empty() { body_start } else { body_end }
        } else if count == 0 {
            blocks[0].0
        } else {
            let (n, m) = (source_ends.len(), blocks.len());
            let index = if n == m {
                count
            } else if count >= n {
                m
            } else {
                ((count as f64 * m as f64 / n as f64).round() as usize).clamp(1, m)
            };
            blocks[index - 1].1
        };
        inserts.push((at, format!("\n<p>{tag}</p>\n")));
    }
    inserts.sort_by_key(|(at, _)| *at); // stable: images of one gap keep their order
    let mut out = String::with_capacity(translated_html.len() + 64 * inserts.len());
    let mut last = 0;
    for (at, text) in inserts {
        out.push_str(&translated_html[last..at]);
        out.push_str(&text);
        last = at;
    }
    out.push_str(&translated_html[last..]);
    out
}

/// Start and end of every `<p>` and heading that holds text.
fn text_block_ends(html: &str) -> Vec<(usize, usize)> {
    static BLOCK: OnceLock<Regex> = OnceLock::new();
    static TAG: OnceLock<Regex> = OnceLock::new();
    let block = BLOCK.get_or_init(|| Regex::new(r"(?is)<(?:p|h[1-6])(?:\s[^>]*)?>(.*?)</(?:p|h[1-6])\s*>").unwrap());
    let tag = TAG.get_or_init(|| Regex::new(r"(?s)<[^>]*>").unwrap());
    block
        .captures_iter(html)
        .filter(|c| !tag.replace_all(&c[1], "").trim().is_empty())
        .filter_map(|c| c.get(0).map(|m| (m.start(), m.end())))
        .collect()
}

/// Past the `</p>` / `</div>` that closes right after `at`, so a new paragraph is not put inside it.
fn after_closing_tag(html: &str, at: usize) -> usize {
    let rest = &html[at..];
    let trimmed = rest.trim_start();
    let lower: String = trimmed.chars().take(6).collect::<String>().to_ascii_lowercase();
    for close in ["</p>", "</div>"] {
        if lower.starts_with(close) {
            return at + (rest.len() - trimmed.len()) + close.len();
        }
    }
    at
}

/// Before the `<p ...>` / `<div ...>` that opens right before `at`.
fn before_opening_tag(html: &str, at: usize) -> usize {
    static OPEN: OnceLock<Regex> = OnceLock::new();
    OPEN.get_or_init(|| Regex::new(r"(?i)<(?:p|div)(?:\s[^<>]*)?>\s*$").unwrap())
        .find(&html[..at])
        .map(|m| m.start())
        .unwrap_or(at)
}

/// Extract inner body if LLM returned a full `<html><body>...</body></html>` wrapper.
pub fn extract_body_inner(html: &str) -> String {
    if let Some(cap) = body_extract_re().captures(html) {
        return cap[1].trim().to_string();
    }
    html.trim().to_string()
}

/// Full post-processing pipeline applied to translated chapter HTML before saving to disk.
pub fn sanitize_translated_html(source_html: &str, raw_translated: &str) -> String {
    sanitize_translated_html_opts(source_html, raw_translated, true)
}

/// [`sanitize_translated_html`] with the missing-image restore switchable: the translation run
/// restores dropped images only with "Emergency Image Restoration" (`emergency_image_restore`), as
/// Glossarion does.
pub fn sanitize_translated_html_opts(source_html: &str, raw_translated: &str, restore_images: bool) -> String {
    let mut s = preamble_re()
        .replace(raw_translated.trim(), "")
        .into_owned();
    s = extract_body_inner(&s);
    s = unescape_valid_html_tag_entities(&s);
    s = escape_invalid_html_tags(&s);
    if restore_images {
        s = restore_missing_images(source_html, &s);
    }

    // If the output has no block tags at all, wrap lines in <p>...</p>
    let lc = s.to_ascii_lowercase();
    if !lc.contains("<p") && !lc.contains("<div") && !lc.contains("<h1") && !lc.contains("<h2") {
        let mut wrapped = String::new();
        for line in s.lines() {
            let t = line.trim();
            if !t.is_empty() {
                wrapped.push_str("<p>");
                wrapped.push_str(t);
                wrapped.push_str("</p>\n");
            }
        }
        s = wrapped;
    }

    format!(
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"/></head><body>\n{}\n</body></html>\n",
        s.trim()
    )
}

/// Apply user-configured custom pre- or post-translation find/replace rules (literal or regex).
/// Supports arrays of `{ pattern/find, replacement/replace, is_regex?, enabled?, stage? }` objects
/// or `"find => replace"` strings stored under `pre_translation_replacements`, `post_translation_replacements`,
/// `custom_regex_replacements`, or `regex_replacements`.
pub fn apply_custom_replacements(
    config: &glossarion_core::config::ConfigStore,
    input: &str,
    stage: &str, // "pre" or "post"
) -> String {
    let keys: &[&str] = if stage == "pre" {
        &[
            "pre_translation_replacements",
            "custom_regex_replacements",
            "regex_replacements",
        ]
    } else {
        &[
            "post_translation_replacements",
            "custom_regex_replacements",
            "regex_replacements",
        ]
    };

    let mut text = input.to_string();
    for key in keys {
        let Ok(Some(val)) = config.get(key) else {
            continue;
        };
        let items: Vec<serde_json::Value> = match val {
            serde_json::Value::Array(arr) => arr,
            serde_json::Value::String(s) if !s.trim().is_empty() => {
                if let Ok(serde_json::Value::Array(arr)) = serde_json::from_str(&s) {
                    arr
                } else {
                    s.lines()
                        .map(|l| serde_json::Value::String(l.to_string()))
                        .collect()
                }
            }
            _ => continue,
        };

        for item in items {
            match item {
                serde_json::Value::Object(obj) => {
                    let enabled = obj.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
                    if !enabled {
                        continue;
                    }
                    if let Some(rule_stage) = obj.get("stage").and_then(|v| v.as_str()) {
                        let rs = rule_stage.trim().to_ascii_lowercase();
                        if !rs.is_empty() && rs != "both" && rs != stage {
                            continue;
                        }
                    } else if *key == "custom_regex_replacements" || *key == "regex_replacements" {
                        // Unscoped general rules default to post-translation so they don't run twice
                        if stage != "post" {
                            continue;
                        }
                    }
                    let pat = obj
                        .get("pattern")
                        .or_else(|| obj.get("find"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if pat.is_empty() {
                        continue;
                    }
                    let rep = obj
                        .get("replacement")
                        .or_else(|| obj.get("replace"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let is_regex = obj
                        .get("is_regex")
                        .or_else(|| obj.get("regex"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    if is_regex {
                        if let Ok(re) = Regex::new(pat) {
                            text = re.replace_all(&text, rep).into_owned();
                        }
                    } else {
                        text = text.replace(pat, rep);
                    }
                }
                serde_json::Value::String(line) => {
                    if (*key == "custom_regex_replacements" || *key == "regex_replacements")
                        && stage != "post"
                    {
                        continue;
                    }
                    if let Some((pat, rep)) = line.split_once("=>") {
                        let p = pat.trim();
                        if !p.is_empty() {
                            if let Ok(re) = Regex::new(p) {
                                text = re.replace_all(&text, rep.trim()).into_owned();
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protects_litrpg_angle_brackets_and_unescapes_html() {
        let raw = "Here is the translation:\n&lt;p&gt;He activated <Fireball> and opened <Status Window>.&lt;/p&gt;";
        let clean = sanitize_translated_html("", raw);
        assert!(clean
            .contains("<p>He activated &lt;Fireball&gt; and opened &lt;Status Window&gt;.</p>"));
        assert!(!clean.contains("Here is the translation"));
    }

    #[test]
    fn restores_dropped_images_from_source() {
        let src = r#"<p>Hello</p><p><img src="../Images/ch01_art.jpg" alt="art"/></p>"#;
        let tr = "<p>Hello world</p>";
        let clean = sanitize_translated_html(src, tr);
        assert!(clean.contains("ch01_art.jpg"));
    }

    #[test]
    fn dropped_images_go_back_between_their_paragraphs() {
        let src = r#"<html><body><h1>T</h1><p>One</p><p><img src="a.png"/></p><p>Two</p><p><img src="b.png"/></p><p><img src="c.png"/></p><p>Three</p></body></html>"#;
        let order = |html: &str| {
            let at: Vec<usize> = ["ONE", "a.png", "TWO", "b.png", "c.png", "THREE"].iter().map(|n| html.find(n).unwrap()).collect();
            assert!(at.windows(2).all(|w| w[0] < w[1]), "{html}");
            assert_eq!(html.matches("<img").count(), 3, "{html}");
        };
        let none = "<html><body><h1>T</h1><p>ONE</p><p>TWO</p><p>THREE</p></body></html>";
        order(&restore_missing_images(src, none));
        let only_b = r#"<html><body><h1>T</h1><p>ONE</p><p>TWO</p><p><img src="b.png"/></p><p>THREE</p></body></html>"#;
        order(&restore_missing_images(src, only_b));
        let only_c = r#"<html><body><h1>T</h1><p>ONE</p><p>TWO</p><p><img src="c.png"/></p><p>THREE</p></body></html>"#;
        order(&restore_missing_images(src, only_c));
        // the model merged nothing but split a paragraph: still after the first story paragraph
        let split = "<h1>T</h1><p>ONE</p><p>one more</p><p>TWO</p><p>two more</p><p>THREE</p>";
        order(&restore_missing_images(src, split));
        assert_eq!(restore_missing_images(src, src), src);
    }

    #[test]
    fn applies_custom_regex_replacements() {
        let db = glossarion_core::db::Db::open_in_memory().unwrap();
        let cfg = glossarion_core::config::ConfigStore::new(db);
        let mut map = serde_json::Map::new();
        map.insert(
            "post_translation_replacements".into(),
            serde_json::json!([
                { "pattern": r"Mr\.\s+Gu", "replacement": "Master Gu", "is_regex": true, "enabled": true },
                { "pattern": "disabled_word", "replacement": "NOPE", "enabled": false }
            ]),
        );
        cfg.patch(&map).unwrap();

        let out = apply_custom_replacements(&cfg, "<p>Mr. Gu said disabled_word.</p>", "post");
        assert_eq!(out, "<p>Master Gu said disabled_word.</p>");
    }
}
