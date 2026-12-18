//! Interactive styles for translated chapters (PySide6 `interactive_css_presets.py`): the built-in
//! CSS presets, scoping (every rule under a `.glx-` class, no remote loads or scripts), the user's
//! own presets (`interactive_css_user_presets`) and the book stylesheet
//! `<output>/Interactive_Images/glossarion_interactive.css` the EPUB compile links.
//!
//! The built-in stylesheets, the class vocabulary and the CSS generation prompt come from the
//! Python sources through `rust/scripts/sync_interactive_css_presets.py`
//! (`interactive_css_presets.json`); the tests compare every result with PySide6's own
//! (`interactive_css_vectors.json`).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{anyhow, Result};
use regex::Regex;
use serde::Deserialize;
use serde_json::{Map, Value};

pub const INTERACTIVE_FOLDER: &str = "Interactive_Images";
pub const STYLESHEET_FILENAME: &str = "glossarion_interactive.css";
pub const USER_PRESETS_KEY: &str = "interactive_css_user_presets";
pub const PRESET_KEY: &str = "interactive_css_preset";
pub const ENABLED_KEY: &str = "interactive_css_enabled";
/// The compact styles dropdown's first entry: no interactive style in use.
pub const NO_STYLE: &str = "None";

const PRESETS_JSON: &str = include_str!("interactive_css_presets.json");

#[derive(Debug, Deserialize)]
struct PresetEntry {
    name: String,
    css: String,
}

#[derive(Debug, Deserialize)]
struct PresetData {
    default_preset: String,
    class_vocabulary: Vec<String>,
    structural_classes: Vec<String>,
    css_prompt: String,
    presets: Vec<PresetEntry>,
}

fn data() -> &'static PresetData {
    static DATA: OnceLock<PresetData> = OnceLock::new();
    DATA.get_or_init(|| serde_json::from_str(PRESETS_JSON).expect("interactive_css_presets.json is valid"))
}

/// `DEFAULT_PRESET` ("Classic Book").
pub fn default_preset() -> &'static str {
    &data().default_preset
}

/// `CLASS_VOCABULARY`: the classes the presets style and the planner may assign.
pub fn class_vocabulary() -> Vec<String> {
    data().class_vocabulary.clone()
}

/// `STRUCTURAL_CLASSES`: the classes Glossarion places itself (never offered to the planner).
pub fn is_structural(class: &str) -> bool {
    data().structural_classes.iter().any(|c| c == class)
}

/// `DEFAULT_INTERACTIVE_IMAGES_CSS_PROMPT` (PySide6 `prompt_defaults.py`, verbatim).
pub fn default_css_prompt() -> &'static str {
    &data().css_prompt
}

/// `BUILTIN_PRESET_NAMES`, in PySide6's order.
pub fn builtin_names() -> Vec<String> {
    data().presets.iter().map(|p| p.name.clone()).collect()
}

pub fn builtin_css(name: &str) -> Option<&'static str> {
    data().presets.iter().find(|p| p.name == name).map(|p| p.css.as_str())
}

pub fn is_builtin(name: &str) -> bool {
    builtin_css(name).is_some()
}

fn rx(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("valid regex"))
}

fn comment_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(&CELL, r"(?s)/\*.*?\*/")
}

fn strip_comments(css: &str) -> String {
    comment_re().replace_all(css, "").into_owned()
}

/// Python's `' '.join(text.split())`.
fn squash(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Python's `text[:n]` (characters).
fn head(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

/// `text.split(None, 1)`: the first word and the rest (trimmed), when there is a rest.
fn split_first_word(text: &str) -> (String, Option<String>) {
    let t = text.trim_start();
    match t.find(char::is_whitespace) {
        Some(i) => {
            let rest = t[i..].trim();
            (t[..i].to_string(), (!rest.is_empty()).then(|| rest.to_string()))
        }
        None => (t.trim_end().to_string(), None),
    }
}

/// `_split_top`: split on `sep` outside parentheses / brackets / quotes.
fn split_top(text: &str, sep: char) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut start = 0usize;
    for (i, &ch) in chars.iter().enumerate() {
        if let Some(q) = quote {
            if ch == q && (i == 0 || chars[i - 1] != '\\') {
                quote = None;
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
        } else if ch == '(' || ch == '[' {
            depth += 1;
        } else if ch == ')' || ch == ']' {
            depth = depth.saturating_sub(1);
        } else if ch == sep && depth == 0 {
            parts.push(chars[start..i].iter().collect());
            start = i + 1;
        }
    }
    parts.push(chars[start..].iter().collect());
    parts
}

/// `_parse_blocks`: `[(prelude, body)]` of the top level; `body` is None for a statement.
fn parse_blocks(css: &str) -> Vec<(String, Option<String>)> {
    let chars: Vec<char> = css.chars().collect();
    let n = chars.len();
    let mut items = Vec::new();
    let mut i = 0usize;
    while i < n {
        while i < n && matches!(chars[i], ' ' | '\t' | '\r' | '\n' | ';') {
            i += 1;
        }
        if i >= n {
            break;
        }
        let mut j = i;
        let mut quote: Option<char> = None;
        while j < n {
            let ch = chars[j];
            if let Some(q) = quote {
                if ch == q {
                    quote = None;
                }
            } else if ch == '"' || ch == '\'' {
                quote = Some(ch);
            } else if ch == '{' || ch == ';' {
                break;
            }
            j += 1;
        }
        let prelude: String = chars[i..j].iter().collect::<String>().trim().to_string();
        if j >= n {
            if !prelude.is_empty() {
                items.push((prelude, None));
            }
            break;
        }
        if chars[j] == ';' {
            items.push((prelude, None));
            i = j + 1;
            continue;
        }
        let mut depth = 1usize;
        let mut k = j + 1;
        while k < n && depth > 0 {
            if chars[k] == '{' {
                depth += 1;
            } else if chars[k] == '}' {
                depth -= 1;
            }
            k += 1;
        }
        let body_end = if depth == 0 { k - 1 } else { k.saturating_sub(1).max(j + 1) };
        let body: String = if depth == 0 {
            chars[j + 1..body_end].iter().collect()
        } else {
            // Python `css[j + 1:k - 1]` with k == n: the last character is cut
            chars[j + 1..n.saturating_sub(1).max(j + 1)].iter().collect()
        };
        items.push((prelude, Some(body)));
        i = k;
    }
    items
}

fn unsafe_value_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(
        &CELL,
        r#"(?i)url\(\s*['"]?\s*(?:https?:|//|javascript:|data:text)|expression\s*\(|javascript:|-moz-binding"#,
    )
}

fn unsafe_property(prop: &str) -> bool {
    let p = prop.trim().to_ascii_lowercase();
    p == "behavior" || p == "-moz-binding"
}

fn clean_declarations(body: &str, warnings: &mut Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    for decl in split_top(body, ';') {
        let decl = decl.trim();
        if decl.is_empty() {
            continue;
        }
        let prop = decl.split(':').next().unwrap_or("");
        if unsafe_property(prop) || unsafe_value_re().is_match(decl) {
            warnings.push(format!("Removed unsafe declaration: {}", head(decl, 60)));
            continue;
        }
        out.push(decl.to_string());
    }
    out
}

fn is_scoped_selector(sel: &str) -> bool {
    let mut c = sel.chars();
    sel.starts_with(".glx-")
        && c.nth(5).is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

fn scope_selector(selector: &str, warnings: &mut Vec<String>) -> String {
    let sel = squash(selector);
    if sel.is_empty() {
        return String::new();
    }
    if is_scoped_selector(&sel) {
        return sel;
    }
    let low = sel.to_lowercase();
    for root in ["html body", "body", "html", ":root"] {
        if low == root {
            warnings.push(format!("Scoped '{sel}' as '.glx-book'"));
            return ".glx-book".into();
        }
        if low.starts_with(&format!("{root} ")) || low.starts_with(&format!("{root}>")) {
            let rest: String = sel.chars().skip(root.chars().count()).collect();
            let rest = rest.trim_start_matches([' ', '>']);
            warnings.push(format!("Scoped '{sel}' under .glx-book"));
            return format!(".glx-book {rest}");
        }
    }
    warnings.push(format!("Scoped '{sel}' under .glx-book"));
    format!(".glx-book {sel}")
}

/// `_keyframe_names`, in first-use order.
fn keyframe_names(css: &str) -> Vec<String> {
    static CELL: OnceLock<Regex> = OnceLock::new();
    let mut out: Vec<String> = Vec::new();
    for c in rx(&CELL, r"@(?:-webkit-)?keyframes\s+([A-Za-z0-9_-]+)").captures_iter(css) {
        let name = c[1].to_string();
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// `old` replaced by `new` where it is a whole name (`(?<![A-Za-z0-9_-])old(?![A-Za-z0-9_-])`).
fn replace_name(text: &str, old: &str, new: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while let Some(p) = text[i..].find(old) {
        let at = i + p;
        let end = at + old.len();
        let before_ok = text[..at].chars().next_back().map_or(true, |c| !is_name_char(c));
        let after_ok = text[end..].chars().next().map_or(true, |c| !is_name_char(c));
        out.push_str(&text[i..at]);
        if before_ok && after_ok {
            out.push_str(new);
        } else {
            out.push_str(old);
        }
        i = end;
    }
    out.push_str(&text[i..]);
    out
}

fn rename_animation_refs(decls: Vec<String>, renames: &[(String, String)]) -> Vec<String> {
    if renames.is_empty() {
        return decls;
    }
    decls
        .into_iter()
        .map(|decl| {
            // Python's `decl.partition(':')`
            let (prop, value) = decl.split_once(':').unwrap_or((decl.as_str(), ""));
            let p = prop.trim().to_lowercase();
            if matches!(p.as_str(), "animation" | "animation-name" | "-webkit-animation" | "-webkit-animation-name") {
                let mut value = value.to_string();
                for (old, new) in renames {
                    value = replace_name(&value, old, new);
                }
                format!("{prop}:{value}")
            } else {
                decl
            }
        })
        .collect()
}

fn format_rule(selectors: &[String], decls: &[String], indent: &str) -> String {
    let inner: String = decls.iter().map(|d| format!("{indent}  {d};\n")).collect();
    format!("{indent}{} {{\n{inner}{indent}}}\n", selectors.join(", "))
}

fn is_glx_property(name: &str) -> bool {
    name.strip_prefix("--glx-")
        .is_some_and(|rest| !rest.is_empty() && rest.chars().all(is_name_char))
}

fn scope_items(items: &[(String, Option<String>)], warnings: &mut Vec<String>, renames: &[(String, String)], indent: &str) -> String {
    let mut out = String::new();
    for (prelude, body) in items {
        let low = prelude.to_lowercase();
        if low.starts_with('@') {
            let word = split_first_word(&low).0.trim_end_matches('{').to_string();
            let Some(body) = body else {
                warnings.push(format!("Removed '{}'", head(prelude, 60)));
                continue;
            };
            let rest = if prelude.contains(' ') { split_first_word(prelude).1.unwrap_or_default() } else { String::new() };
            if word == "@keyframes" || word == "@-webkit-keyframes" {
                let new_name = renames.iter().find(|(o, _)| *o == rest).map(|(_, n)| n.clone()).unwrap_or(rest);
                let mut frames = String::new();
                for (frame_sel, frame_body) in parse_blocks(body) {
                    let Some(frame_body) = frame_body else { continue };
                    let decls = clean_declarations(&frame_body, warnings);
                    frames.push_str(&format_rule(&[squash(&frame_sel)], &decls, &format!("{indent}  ")));
                }
                out.push_str(&format!("{indent}@keyframes {new_name} {{\n{frames}{indent}}}\n"));
            } else if word == "@media" || word == "@supports" {
                let inner = scope_items(&parse_blocks(body), warnings, renames, &format!("{indent}  "));
                out.push_str(&format!("{indent}{} {{\n{inner}{indent}}}\n", squash(prelude)));
            } else if word == "@property" && is_glx_property(&rest) {
                let decls = clean_declarations(body, warnings);
                out.push_str(&format_rule(&[format!("@property {rest}")], &decls, indent));
            } else {
                warnings.push(format!("Removed '{word}' block"));
            }
            continue;
        }
        let Some(body) = body else { continue };
        let selectors: Vec<String> = split_top(prelude, ',')
            .iter()
            .map(|part| scope_selector(part, warnings))
            .filter(|s| !s.is_empty())
            .collect();
        let decls = rename_animation_refs(clean_declarations(body, warnings), renames);
        if !selectors.is_empty() && !decls.is_empty() {
            out.push_str(&format_rule(&selectors, &decls, indent));
        }
    }
    out
}

/// `scope_css`: `(css, warnings)` with every selector under `.glx-book` / a `.glx-` class, keyframe
/// names starting `glx-`, and no `@import`, remote `url(...)`, `expression(`, `behavior:` or
/// `javascript:`. A stylesheet that already follows the rules comes back with no warnings.
pub fn scope_css(css: &str) -> (String, Vec<String>) {
    let mut warnings = Vec::new();
    let text = strip_comments(css);
    let mut renames = Vec::new();
    for name in keyframe_names(&text) {
        if !name.starts_with("glx-") {
            warnings.push(format!("Renamed keyframes '{name}' to 'glx-{name}'"));
            renames.push((name.clone(), format!("glx-{name}")));
        }
    }
    let out = scope_items(&parse_blocks(&text), &mut warnings, &renames, "");
    (out, warnings)
}

/// `defined_classes`: the `glx-` classes a stylesheet styles, in first-use order.
pub fn defined_classes(css: &str) -> Vec<String> {
    static CELL: OnceLock<Regex> = OnceLock::new();
    let mut seen: Vec<String> = Vec::new();
    for c in rx(&CELL, r"\.(glx-[A-Za-z0-9_-]+)").captures_iter(&strip_comments(css)) {
        let name = c[1].to_string();
        if !seen.contains(&name) {
            seen.push(name);
        }
    }
    seen
}

/// `assignable_classes`: the classes the planner may put on paragraphs (those `css` defines, minus
/// the structural ones).
pub fn assignable_classes(css: &str) -> Vec<String> {
    defined_classes(css).into_iter().filter(|c| !is_structural(c)).collect()
}

/// `extract_css_block`: the first ```css (or bare ```) code block of a model reply, else the reply.
pub fn extract_css_block(reply: &str) -> String {
    static CSS: OnceLock<Regex> = OnceLock::new();
    static BARE: OnceLock<Regex> = OnceLock::new();
    let found = rx(&CSS, r"(?si)```\s*css\s*\n(.*?)```")
        .captures(reply)
        .or_else(|| rx(&BARE, r"(?s)```\s*\n(.*?)```").captures(reply))
        .map(|c| c[1].to_string());
    found.unwrap_or_else(|| reply.to_string()).trim().to_string()
}

// ---------------------------------------------------------------------------------------------
// Page colours and the rules Glossarion adds (page rule, dark-reader copies)
// ---------------------------------------------------------------------------------------------

fn page_color_token(value: &str) -> bool {
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(&CELL, r"^(?:#[0-9A-Fa-f]{3,8}|(?:rgb|rgba|hsl|hsla)\([^()]*\)|[A-Za-z]+)$").is_match(value)
}

fn plain_rules(css: &str) -> Vec<(Vec<String>, String)> {
    parse_blocks(&strip_comments(css))
        .into_iter()
        .filter_map(|(prelude, body)| {
            let body = body?;
            if prelude.starts_with('@') {
                return None;
            }
            Some((split_top(&prelude, ',').iter().map(|p| squash(p)).collect(), body))
        })
        .collect()
}

/// `css_variables`: `{--name: value}` of the custom properties the `.glx-book` rules declare.
pub fn css_variables(css: &str) -> Vec<(String, String)> {
    let mut found: Vec<(String, String)> = Vec::new();
    for (selectors, body) in plain_rules(css) {
        if !selectors.iter().any(|s| s == ".glx-book") {
            continue;
        }
        for decl in split_top(&body, ';') {
            let Some((prop, value)) = decl.split_once(':') else { continue };
            let prop = prop.trim();
            let value = value.replace("!important", "").trim().to_string();
            if prop.starts_with("--") && !value.is_empty() {
                match found.iter_mut().find(|(k, _)| k == prop) {
                    Some(slot) => slot.1 = value,
                    None => found.push((prop.to_string(), value)),
                }
            }
        }
    }
    found
}

/// `resolve_variables`: `var(--name[, fallback])` replaced by the variable's value.
pub fn resolve_variables(value: &str, variables: &[(String, String)]) -> String {
    static CELL: OnceLock<Regex> = OnceLock::new();
    let re = rx(&CELL, r"var\(\s*(--[\w-]+)\s*(?:,\s*([^()]*(?:\([^()]*\)[^()]*)*))?\)");
    let mut text = value.to_string();
    for _ in 0..8 {
        let replaced = re
            .replace_all(&text, |c: &regex::Captures| {
                if let Some((_, v)) = variables.iter().find(|(k, _)| k == &c[1]) {
                    if !v.is_empty() {
                        return v.clone();
                    }
                }
                let fallback = c.get(2).map(|m| m.as_str().trim()).unwrap_or("");
                if fallback.is_empty() {
                    c[0].to_string()
                } else {
                    fallback.to_string()
                }
            })
            .into_owned();
        if replaced == text {
            break;
        }
        text = replaced;
    }
    text
}

/// `page_colours`: `(background color, text color)` of the `.glx-book` rule (the last that sets each).
pub fn page_colours(css: &str) -> (Option<String>, Option<String>) {
    let variables = css_variables(css);
    let (mut background, mut color) = (None, None);
    for (selectors, body) in plain_rules(css) {
        if !selectors.iter().any(|s| s == ".glx-book") {
            continue;
        }
        for decl in split_top(&body, ';') {
            let Some((prop, value)) = decl.split_once(':') else { continue };
            let prop = prop.trim().to_lowercase();
            let value = resolve_variables(value.replace("!important", "").trim(), &variables);
            if value.is_empty() {
                continue;
            }
            if prop == "background-color" || (prop == "background" && page_color_token(&value)) {
                background = Some(value);
            } else if prop == "color" {
                color = Some(value);
            }
        }
    }
    (background, color)
}

/// `page_rule`: `html, body` with the `.glx-book` background and text colors ('' when it sets neither).
pub fn page_rule(css: &str) -> String {
    let (background, color) = page_colours(css);
    let mut decls = Vec::new();
    if let Some(b) = background {
        decls.push(format!("background-color: {b}"));
    }
    if let Some(c) = color {
        decls.push(format!("color: {c}"));
    }
    if decls.is_empty() {
        String::new()
    } else {
        format_rule(&["html".into(), "body".into()], &decls, "")
    }
}

/// The prefix of the dark-theme copies (`DARK_READER_ROOT`).
pub const DARK_READER_ROOT: &str = "html:root body";

const BACKGROUND_LAYOUT_PROPS: [&str; 6] = [
    "background-size",
    "background-position",
    "background-repeat",
    "background-attachment",
    "background-origin",
    "background-clip",
];

/// `dark_reader_rules`: copies of the stylesheet's colors that survive a reader's dark theme.
pub fn dark_reader_rules(css: &str) -> String {
    let variables = css_variables(css);
    let (mut page_bg, mut page_fg): (Option<String>, Option<String>) = (None, None);
    let mut rules = String::new();
    for (selectors, body) in plain_rules(css) {
        let selectors: Vec<String> = selectors.into_iter().filter(|s| !s.is_empty()).collect();
        if selectors.is_empty() || !selectors.iter().all(|s| s.starts_with(".glx-")) {
            continue;
        }
        let (mut color, mut background, mut image) = (None::<String>, None::<String>, None::<String>);
        let mut own_layout = false;
        for decl in split_top(&body, ';') {
            let Some((prop, value)) = decl.split_once(':') else { continue };
            let prop = prop.trim().to_lowercase();
            let value = resolve_variables(value.replace("!important", "").trim(), &variables);
            if value.is_empty() {
                continue;
            }
            match prop.as_str() {
                "color" => color = Some(value),
                "background-color" => background = Some(value),
                "background" => {
                    if page_color_token(&value) {
                        background = Some(value);
                    }
                }
                "background-image" => image = Some(value),
                p if BACKGROUND_LAYOUT_PROPS.contains(&p) => own_layout = true,
                _ => {}
            }
        }
        if selectors.iter().any(|s| s == ".glx-book") {
            if background.is_some() {
                page_bg = background.clone();
            }
            if color.is_some() {
                page_fg = color.clone();
            }
        }
        let mut decls = Vec::new();
        if let Some(c) = &color {
            decls.push(format!("color: {c} !important"));
            decls.push(format!("-webkit-text-fill-color: {c}"));
        }
        if let Some(b) = &background {
            decls.push(format!("background-color: {b} !important"));
        }
        match (&image, &background) {
            (Some(i), _) if i.to_lowercase() != "none" => decls.push(format!("background-image: {i} !important")),
            (_, Some(b)) if !own_layout => decls.push(format!("background-image: linear-gradient({b}, {b}) !important")),
            _ => {}
        }
        if !decls.is_empty() {
            let sels: Vec<String> = selectors.iter().map(|s| format!("{DARK_READER_ROOT} {s}")).collect();
            rules.push_str(&format_rule(&sels, &decls, ""));
        }
    }
    let mut page = Vec::new();
    if let Some(b) = &page_bg {
        page.push(format!("background-color: {b} !important"));
        page.push(format!("background-image: linear-gradient({b}, {b}) !important"));
    }
    if let Some(c) = &page_fg {
        page.push(format!("color: {c} !important"));
        page.push(format!("-webkit-text-fill-color: {c}"));
    }
    if page.is_empty() && rules.is_empty() {
        return String::new();
    }
    let links = format_rule(&[format!("{DARK_READER_ROOT} a")], &["-webkit-text-fill-color: currentColor".into()], "");
    let page_rule = if page.is_empty() { String::new() } else { format_rule(&[DARK_READER_ROOT.into()], &page, "") };
    format!("{page_rule}{rules}{links}")
}

/// `stylesheet_text`: `(text, warnings)`: what a book's stylesheet holds for `css` (the scoped
/// stylesheet, then the page rule and the dark-theme copies).
pub fn stylesheet_text(css: &str) -> (String, Vec<String>) {
    let (scoped, warnings) = scope_css(css);
    let extra = format!("{}{}", page_rule(&scoped), dark_reader_rules(&scoped));
    (format!("{scoped}{extra}"), warnings)
}

// ---------------------------------------------------------------------------------------------
// Presets: built-in + the user's own
// ---------------------------------------------------------------------------------------------

fn switch_on(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => matches!(s.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        _ => false,
    }
}

/// `user_presets`: the user's own styles (`interactive_css_user_presets`), sorted case-insensitively.
pub fn user_presets(config: &Map<String, Value>) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = match config.get(USER_PRESETS_KEY) {
        Some(Value::Object(m)) => m
            .iter()
            .filter(|(k, v)| !k.trim().is_empty() && v.is_string())
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
            .collect(),
        _ => Vec::new(),
    };
    out.sort_by_key(|(k, _)| k.to_lowercase());
    out
}

/// `preset_names`: built-ins first, then the user's presets.
pub fn preset_names(config: &Map<String, Value>) -> Vec<String> {
    let mut names = builtin_names();
    names.extend(user_presets(config).into_iter().map(|(k, _)| k).filter(|k| !is_builtin(k)));
    names
}

/// `preset_css`: the stylesheet of preset `name`.
pub fn preset_css(config: &Map<String, Value>, name: &str) -> Option<String> {
    if let Some(css) = builtin_css(name) {
        return Some(css.to_string());
    }
    user_presets(config).into_iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

/// `active_preset_name`: the chosen preset, or the default when it is unknown.
pub fn active_preset_name(config: &Map<String, Value>) -> String {
    let name = match config.get(PRESET_KEY) {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => default_preset().to_string(),
    };
    if preset_css(config, &name).is_some() {
        name
    } else {
        default_preset().to_string()
    }
}

/// `styles_on`: interactive styles are switched on.
pub fn styles_on(config: &Map<String, Value>) -> bool {
    switch_on(config.get(ENABLED_KEY))
}

/// `chosen_style`: `(name, css)` of the style in force while interactive styles are on.
pub fn chosen_style(config: &Map<String, Value>) -> (String, String) {
    let name = active_preset_name(config);
    let css = preset_css(config, &name).unwrap_or_else(|| builtin_css(default_preset()).unwrap_or_default().to_string());
    (name, css)
}

/// `unique_preset_name`.
pub fn unique_preset_name(config: &Map<String, Value>, base: &str) -> String {
    let names: Vec<String> = preset_names(config).iter().map(|n| n.to_lowercase()).collect();
    let base = base.trim();
    let base = if base.is_empty() { "My style" } else { base };
    if !names.contains(&base.to_lowercase()) {
        return base.to_string();
    }
    let mut k = 2;
    while names.contains(&format!("{base} {k}").to_lowercase()) {
        k += 1;
    }
    format!("{base} {k}")
}

/// `duplicate_name`.
pub fn duplicate_name(config: &Map<String, Value>, name: &str) -> String {
    unique_preset_name(config, &format!("{name} copy"))
}

fn title_case(text: &str) -> String {
    // Python's str.title(): a letter after a non-letter is raised, the others lowered
    let mut out = String::new();
    let mut prev_letter = false;
    for c in text.chars() {
        if c.is_alphabetic() {
            if prev_letter {
                out.extend(c.to_lowercase());
            } else {
                out.extend(c.to_uppercase());
            }
            prev_letter = true;
        } else {
            out.push(c);
            prev_letter = false;
        }
    }
    out
}

/// `preset_name_for_request`: a new user preset's name from the first four words of the request.
pub fn preset_name_for_request(config: &Map<String, Value>, request: &str) -> String {
    let words: Vec<&str> = request.split_whitespace().take(4).collect();
    let words = if words.is_empty() { "My style".to_string() } else { words.join(" ") };
    unique_preset_name(config, &title_case(&words))
}

/// `save_user_preset`: the new value of `interactive_css_user_presets` with `name` stored (scoped
/// first), and the scoping warnings. Built-in names are refused.
pub fn save_user_preset(config: &Map<String, Value>, name: &str, css: &str) -> Result<(Value, Vec<String>)> {
    let name = name.trim();
    if name.is_empty() {
        return Err(anyhow!("A style needs a name"));
    }
    if is_builtin(name) {
        return Err(anyhow!("'{name}' is a built-in style; duplicate it to edit a copy"));
    }
    let (scoped, warnings) = scope_css(css);
    let mut presets = Map::new();
    for (k, v) in user_presets(config) {
        presets.insert(k, Value::String(v));
    }
    presets.insert(name.to_string(), Value::String(scoped));
    Ok((Value::Object(presets), warnings))
}

/// `delete_user_preset`: the config writes of deleting `name` (None when it is no user preset).
pub fn delete_user_preset(config: &Map<String, Value>, name: &str) -> Option<Map<String, Value>> {
    let mut presets = Map::new();
    let mut found = false;
    for (k, v) in user_presets(config) {
        if k == name {
            found = true;
        } else {
            presets.insert(k, Value::String(v));
        }
    }
    if !found {
        return None;
    }
    let mut updates = Map::new();
    updates.insert(USER_PRESETS_KEY.into(), Value::Object(presets));
    if config.get(PRESET_KEY).and_then(Value::as_str) == Some(name) {
        updates.insert(PRESET_KEY.into(), Value::String(default_preset().to_string()));
    }
    Some(updates)
}

/// `import_css_file`: a `.css` file as a new user preset named after the file.
pub fn import_css_text(config: &Map<String, Value>, file_name: &str, css: &str) -> Result<(String, Value, Vec<String>)> {
    if css.trim().is_empty() {
        return Err(anyhow!("{file_name} is empty"));
    }
    let stem = Path::new(file_name)
        .file_stem()
        .map(|s| s.to_string_lossy().replace('_', " ").trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "My style".into());
    let name = unique_preset_name(config, &stem);
    let (value, warnings) = save_user_preset(config, &name, css.trim_start_matches('\u{feff}'))?;
    Ok((name, value, warnings))
}

// ---------------------------------------------------------------------------------------------
// The book stylesheet
// ---------------------------------------------------------------------------------------------

pub fn book_stylesheet_path(output_dir: &Path) -> PathBuf {
    output_dir.join(INTERACTIVE_FOLDER).join(STYLESHEET_FILENAME)
}

/// `write_book_stylesheet`: write `stylesheet_text(css)` atomically. Returns the warnings.
pub fn write_book_stylesheet(output_dir: &Path, css: &str) -> Result<Vec<String>> {
    let (text, warnings) = stylesheet_text(css);
    let path = book_stylesheet_path(output_dir);
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder)?;
    }
    let tmp = path.with_extension("css.tmp");
    std::fs::write(&tmp, text.as_bytes())?;
    std::fs::rename(&tmp, &path)?;
    Ok(warnings)
}

pub fn remove_book_stylesheet(output_dir: &Path) -> bool {
    std::fs::remove_file(book_stylesheet_path(output_dir)).is_ok()
}

pub fn read_book_stylesheet(output_dir: &Path) -> String {
    std::fs::read_to_string(book_stylesheet_path(output_dir)).unwrap_or_default()
}

/// `sync_book_stylesheet`: while interactive styles are on, the chosen style is the book's
/// stylesheet (an unchanged file is not rewritten). Returns the style's name and the warnings.
pub fn sync_book_stylesheet(config: &Map<String, Value>, output_dir: &Path) -> Result<Option<(String, Vec<String>)>> {
    if !styles_on(config) {
        return Ok(None);
    }
    let (name, css) = chosen_style(config);
    let (text, warnings) = stylesheet_text(&css);
    if read_book_stylesheet(output_dir) != text {
        write_book_stylesheet(output_dir, &css)?;
    }
    Ok(Some((name, warnings)))
}

/// A sample chapter that uses every class (`SAMPLE_CHAPTER_HTML` is PySide6's preview page; the
/// desktop builds its own preview from these class names).
pub fn preview_classes() -> Vec<String> {
    class_vocabulary()
}

/// The preview's placeholder picture (PySide6 `_PLACEHOLDER_SVG`).
const PLACEHOLDER_SVG: &str = concat!(
    "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"480\" height=\"270\" viewBox=\"0 0 480 270\">",
    "<rect width=\"480\" height=\"270\" fill=\"#8795a8\"/>",
    "<path d=\"M0 270 L150 120 L250 210 L330 150 L480 270 Z\" fill=\"#5f6d82\"/>",
    "<circle cx=\"380\" cy=\"70\" r=\"30\" fill=\"#c9d3df\"/>",
    "<text x=\"240\" y=\"150\" font-family=\"Arial\" font-size=\"22\" fill=\"#ffffff\" text-anchor=\"middle\">",
    "Illustration</text></svg>"
);

/// PySide6 `SAMPLE_CHAPTER_HTML` (original placeholder text, no real-book quotes); `{IMAGE}` is
/// the placeholder picture's data URI.
const SAMPLE_CHAPTER_HTML: &str = r#"<body class="glx-book">
<h1>Chapter 7: The Lantern Gate</h1>
<p>Rain had followed Mira all the way from the river market, and it showed no sign of stopping when she reached the old gate.</p>
<p class="glx-dialogue">"You're late," said Tomas, without looking up from the map spread across the stone bench.</p>
<p class="glx-dialogue">"The bridge was closed. I had to go around." She shook the water from her hood.</p>
<p class="glx-thought">He's worried, she thought. He only studies maps that closely when he's worried.</p>
<p class="glx-system-message">[System] A new quest has been unlocked: The Lantern Gate.</p>
<p class="glx-system-message glx-glow">[Level Up!] Mira has reached level 13. All stats increased.</p>
<table class="glx-status-window">
<tr><th>Status</th><th>Mira</th></tr>
<tr><td>Level</td><td>12</td></tr>
<tr><td>Class</td><td>Lantern Keeper</td></tr>
<tr><td>Health</td><td>340 / 340</td></tr>
<tr><td>Mana</td><td>95 / 120</td></tr>
<tr><td>Strength</td><td>18</td></tr>
<tr><td>Skill</td><td>Steady Flame (Lv. 3)</td></tr>
</table>
<h2>What they carried</h2>
<ul>
<li>A brass lantern with a cracked glass panel</li>
<li>Two days of bread and dried apples</li>
<li>A letter neither of them had opened</li>
</ul>
<blockquote>Every gate remembers the last hand that opened it.</blockquote>
<p class="glx-reveal">The lantern flickered once, then burned a steady, impossible blue.</p>
<p class="glx-sfx">Clang!</p>
<figure class="glx-figure"><img class="glx-illustration" src="{IMAGE}" alt=""/></figure>
<details><summary>Notes on the gate</summary><p>The carvings on the left pillar are older than the town itself.</p></details>
<p class="glx-scene-break">* * *</p>
<p class="glx-flashback">Years ago, their grandmother had stood in the same place and told them never to knock.</p>
<p class="glx-letter">Dear Mira, if you are reading this, the gate has already chosen you. Be kind to it. - G.</p>
<p class="glx-glow">The gate opened.</p>
</body>"#;

/// `preview_document`: a complete HTML page of the sample chapter styled by `css` (no scripts):
/// the styles editor's preview.
pub fn preview_document(css: &str) -> String {
    use base64::Engine as _;
    let (styled, _warnings) = stylesheet_text(css);
    let image = format!("data:image/svg+xml;base64,{}", base64::engine::general_purpose::STANDARD.encode(PLACEHOLDER_SVG));
    // the raw string keeps this file's line ends; the page uses \n like PySide6's
    let body = SAMPLE_CHAPTER_HTML.replace("\r\n", "\n").replace("{IMAGE}", &image);
    format!(
        "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"/><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/><title>Style preview</title><style>html, body {{ margin: 0; padding: 0; }} body.glx-book {{ padding: 18px 22px; }}</style><style>\n{styled}</style></head>\n{body}\n</html>"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(Deserialize)]
    struct Builtin {
        name: String,
        stylesheet: String,
        warnings: Vec<String>,
        assignable: Vec<String>,
    }

    #[derive(Deserialize)]
    struct Scoping {
        css: String,
        scoped: String,
        warnings: Vec<String>,
        stylesheet: String,
        defined: Vec<String>,
        assignable: Vec<String>,
        extracted: String,
    }

    #[derive(Deserialize)]
    struct Vectors {
        builtins: Vec<Builtin>,
        scoping: Vec<Scoping>,
    }

    fn vectors() -> Vectors {
        serde_json::from_str(include_str!("interactive_css_vectors.json")).unwrap()
    }

    #[test]
    fn builtin_stylesheets_match_pyside6() {
        let v = vectors();
        assert_eq!(v.builtins.len(), builtin_names().len());
        for b in v.builtins {
            let css = builtin_css(&b.name).unwrap();
            let (text, warnings) = stylesheet_text(css);
            assert_eq!(text, b.stylesheet, "stylesheet of {}", b.name);
            assert_eq!(warnings, b.warnings, "warnings of {}", b.name);
            assert_eq!(assignable_classes(css), b.assignable, "classes of {}", b.name);
        }
    }

    #[test]
    fn scoping_matches_pyside6() {
        for s in vectors().scoping {
            let (scoped, warnings) = scope_css(&s.css);
            assert_eq!(scoped, s.scoped, "scope_css of {:?}", s.css);
            assert_eq!(warnings, s.warnings, "warnings of {:?}", s.css);
            assert_eq!(stylesheet_text(&s.css).0, s.stylesheet, "stylesheet_text of {:?}", s.css);
            assert_eq!(defined_classes(&s.css), s.defined, "defined_classes of {:?}", s.css);
            assert_eq!(assignable_classes(&s.css), s.assignable);
            assert_eq!(extract_css_block(&format!("Here:\n```css\n{}\n```\nDone.", s.css)), s.extracted);
        }
    }

    #[test]
    fn presets_follow_the_config() {
        let mut cfg = Map::new();
        assert_eq!(active_preset_name(&cfg), "Classic Book");
        assert!(!styles_on(&cfg));
        cfg.insert(PRESET_KEY.into(), json!("Unknown"));
        assert_eq!(active_preset_name(&cfg), "Classic Book");
        let (value, warnings) = save_user_preset(&cfg, "Mine", "p { color: red }").unwrap();
        assert_eq!(warnings, vec!["Scoped 'p' under .glx-book".to_string()]);
        cfg.insert(USER_PRESETS_KEY.into(), value);
        cfg.insert(PRESET_KEY.into(), json!("Mine"));
        cfg.insert(ENABLED_KEY.into(), json!("on"));
        assert!(styles_on(&cfg));
        assert_eq!(chosen_style(&cfg), ("Mine".into(), ".glx-book p {\n  color: red;\n}\n".into()));
        assert_eq!(preset_names(&cfg).last().unwrap(), "Mine");
        assert!(save_user_preset(&cfg, "Classic Book", "").is_err());
        assert_eq!(unique_preset_name(&cfg, "mine"), "mine 2");
        assert_eq!(duplicate_name(&cfg, "Classic Book"), "Classic Book copy");
        assert_eq!(preset_name_for_request(&cfg, "dark  gothic castle mood please"), "Dark Gothic Castle Mood");
        let updates = delete_user_preset(&cfg, "Mine").unwrap();
        assert_eq!(updates[PRESET_KEY], "Classic Book");
        assert!(delete_user_preset(&cfg, "Nope").is_none());
        let (name, _, _) = import_css_text(&cfg, "night_sky.css", ".glx-book { color: #fff }").unwrap();
        assert_eq!(name, "night sky");
    }

    #[test]
    fn book_stylesheet_is_written_and_synced() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Map::new();
        assert!(sync_book_stylesheet(&cfg, tmp.path()).unwrap().is_none());
        cfg.insert(ENABLED_KEY.into(), json!(true));
        let (name, _) = sync_book_stylesheet(&cfg, tmp.path()).unwrap().unwrap();
        assert_eq!(name, "Classic Book");
        assert_eq!(read_book_stylesheet(tmp.path()), stylesheet_text(builtin_css("Classic Book").unwrap()).0);
        assert!(remove_book_stylesheet(tmp.path()));
        assert_eq!(read_book_stylesheet(tmp.path()), "");
    }

    #[test]
    fn the_preview_is_the_sample_chapter_under_the_style() {
        let page = preview_document(".glx-dialogue { color: red; }\np { margin: 0 }");
        assert!(page.starts_with("<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"/>"));
        assert!(page.contains(&stylesheet_text(".glx-dialogue { color: red; }\np { margin: 0 }").0));
        assert!(page.contains("<p class=\"glx-dialogue\">\"You're late,\" said Tomas"));
        assert!(page.contains("src=\"data:image/svg+xml;base64,") && !page.contains("{IMAGE}") && !page.contains('\r'));
        assert!(!page.contains("<script"));
        assert!(page.trim_end().ends_with("</body>\n</html>"));
    }
}
