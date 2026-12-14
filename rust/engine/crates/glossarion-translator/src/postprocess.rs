use regex::Regex;
use std::collections::HashSet;
use std::sync::OnceLock;

/// Strip common AI preamble/epilogue artifacts (`"Here is the translation:"`, `"Note: ..."`, etc.)
/// according to the `remove_ai_artifacts` setting (`off | light | medium | strong`).
pub fn strip_ai_artifacts(html: &str, level: &str) -> String {
    let lvl = level.trim().to_ascii_lowercase();
    if lvl.is_empty() || lvl == "off" || lvl == "none" || lvl == "false" {
        return html.to_string();
    }
    let prefixes = [
        "here is the translation",
        "here's the translation",
        "sure, here is",
        "certainly! here is",
        "translation:",
        "translated text:",
    ];
    let suffixes = [
        "note: i have translated",
        "translator's note:",
        "let me know if you",
        "hope this helps",
    ];
    let mut lines: Vec<&str> = html.lines().collect();
    while let Some(first) = lines.first() {
        let lc = first.trim().to_ascii_lowercase();
        let plain = lc.trim_start_matches("<p>").trim_end_matches("</p>").trim();
        if prefixes.iter().any(|p| plain.starts_with(p)) && plain.len() < 120 {
            lines.remove(0);
        } else {
            break;
        }
    }
    if lvl == "medium" || lvl == "strong" || lvl == "high" {
        while let Some(last) = lines.last() {
            let lc = last.trim().to_ascii_lowercase();
            let plain = lc.trim_start_matches("<p>").trim_end_matches("</p>").trim();
            if suffixes.iter().any(|p| plain.starts_with(p)) && plain.len() < 180 {
                lines.pop();
            } else {
                break;
            }
        }
    }
    lines.join("\n")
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

/// Restore any `<img>` tags present in `source_html` that were dropped by the LLM during translation.
pub fn restore_missing_images(source_html: &str, translated_html: &str) -> String {
    let src_imgs: Vec<(String, String)> = img_tag_re()
        .captures_iter(source_html)
        .map(|c| (c[1].to_string(), c[0].to_string()))
        .collect();
    if src_imgs.is_empty() {
        return translated_html.to_string();
    }
    let present: HashSet<String> = img_tag_re()
        .captures_iter(translated_html)
        .map(|c| {
            std::path::Path::new(&c[1])
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_else(|| c[1].to_ascii_lowercase())
        })
        .collect();

    let mut missing = Vec::new();
    for (src, full_tag) in src_imgs {
        let key = std::path::Path::new(&src)
            .file_name()
            .map(|n| n.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_else(|| src.to_ascii_lowercase());
        if !present.contains(&key) {
            missing.push(full_tag);
        }
    }
    if missing.is_empty() {
        return translated_html.to_string();
    }
    let mut out = translated_html.to_string();
    out.push('\n');
    for tag in missing {
        out.push_str("<p>");
        out.push_str(&tag);
        out.push_str("</p>\n");
    }
    out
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

/// Build a confident Character Gender & Relations context block from matched glossary terms
/// when `include_gender_context`, `enable_gender_nuance`, or `glossary_enable_relations_tracker`
/// is enabled (and respects `glossary_skip_gender_tracking` & `unified_glossary_exclude_gender_entries`).
pub fn build_gender_and_relations_context(
    config: &glossarion_core::config::ConfigStore,
    matched_terms: &[glossarion_core::glossary::GlossaryTerm],
) -> String {
    let skip_gender = config.get_bool_any(
        &[
            "glossary_skip_gender_tracking",
            "unified_glossary_exclude_gender_entries",
        ],
        false,
    );
    let include_gender = !skip_gender
        && config.get_bool_any(&["include_gender_context", "enable_gender_nuance"], true);
    let include_relations = config.get_bool_any(
        &[
            "glossary_enable_relations_tracker",
            "glossary_minimal_include_relations",
        ],
        false,
    );
    if !include_gender && !include_relations {
        return String::new();
    }

    let mut lines = Vec::new();
    for t in matched_terms {
        let is_char = t.category.eq_ignore_ascii_case("character");
        let g = t.gender.trim();
        let note = t.note.trim();
        let has_confident_gender = include_gender
            && is_char
            && !g.is_empty()
            && !matches!(
                g.to_ascii_lowercase().as_str(),
                "unknown" | "n/a" | "none" | "?"
            );
        let has_relation_note = include_relations && !note.is_empty();
        if has_confident_gender || has_relation_note {
            let mut line = format!("- {} ({})", t.translation, t.source);
            if has_confident_gender {
                line.push_str(&format!(" [Gender: {g}]"));
            }
            if has_relation_note {
                line.push_str(&format!(" — {note}"));
            }
            lines.push(line);
        }
    }
    if lines.is_empty() {
        return String::new();
    }
    // Glossarion sends gender/relations as glossary entry fields, with no instruction text of its own.
    format!("\n\n{}\n", lines.join("\n"))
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
    fn applies_custom_regex_and_gender_relations_context() {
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
        map.insert("include_gender_context".into(), serde_json::json!(true));
        map.insert(
            "glossary_enable_relations_tracker".into(),
            serde_json::json!(true),
        );
        cfg.patch(&map).unwrap();

        let out = apply_custom_replacements(&cfg, "<p>Mr. Gu said disabled_word.</p>", "post");
        assert_eq!(out, "<p>Master Gu said disabled_word.</p>");

        let terms = vec![glossarion_core::glossary::GlossaryTerm {
            id: 1,
            book_id: "b1".into(),
            source: "顾旭".into(),
            translation: "Gu Xu".into(),
            category: "Character".into(),
            gender: "Male".into(),
            aliases: vec![],
            note: "Protagonist, clerk of Exorcism Bureau".into(),
            auto_inject: true,
            occurrences: 5,
            first_chapter: "1".into(),
        }];
        let gr = build_gender_and_relations_context(&cfg, &terms);
        assert!(!gr.contains("CHARACTER GENDER"));
        assert!(gr.contains("Gu Xu"));
        assert!(gr.contains("[Gender: Male]"));
        assert!(gr.contains("Exorcism Bureau"));
    }
}
