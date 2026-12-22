//! Partial / Partial.b / Partial.b2 refinement targets, as PySide6 builds and applies them
//! (`TransateKRtoEN.py` `_collect_partial_refinement_tag_groups`, `_apply_partial_refinement_response`,
//! `_partial_refinement_placeholder_response_map`, `_partial_refinement_json_response_map`, and
//! `translation_artifacts.py` for metadata.json / TOC.txt / translated_headers.txt).
//!
//! A target is the nearest valid HTML tag around a text node with foreign characters (block tags
//! first), adjacent sibling tags grouped into one target; a document with no such tag falls back to
//! its lines. Replies are spliced back into the original markup by byte range, so everything outside
//! the refined tags' contents stays byte-for-byte as it was.

use anyhow::{anyhow, bail, Result};
use glossarion_qa::file_checks::ForeignFilter;
use glossarion_qa::glossary_name_check::OrderedJson;
use regex::Regex;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------------------------
// A small HTML tree (byte spans into the source; nothing is re-serialized)
// ---------------------------------------------------------------------------------------------

const VOID_TAGS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];
const RAW_TEXT_TAGS: &[&str] = &["script", "style", "textarea", "title"];

/// `_PARTIAL_REFINEMENT_BLOCK_TAGS`
const BLOCK_TAGS: &[&str] = &[
    "p", "li", "blockquote", "figcaption", "caption", "td", "th", "dt", "dd", "h1", "h2", "h3",
    "h4", "h5", "h6", "pre",
];
/// `_PARTIAL_REFINEMENT_SKIP_TAGS`
const SKIP_TAGS: &[&str] = &[
    "html", "head", "body", "script", "style", "meta", "link", "title", "svg", "math", "noscript",
    "template",
];
/// `html_tag_entities.VALID_ENTITY_TAGS`
const VALID_TAGS: &[&str] = &[
    "html", "head", "body", "title", "meta", "link", "style", "noscript", "p", "div", "span", "br",
    "hr", "img", "a", "h1", "h2", "h3", "h4", "h5", "h6", "ul", "ol", "li", "dl", "dt", "dd", "pre",
    "code", "em", "strong", "b", "i", "u", "s", "strike", "del", "ins", "mark", "small", "sub",
    "sup", "table", "thead", "tbody", "tr", "td", "th", "caption", "col", "colgroup", "blockquote",
    "q", "cite", "section", "article", "header", "footer", "nav", "main", "aside", "details",
    "summary", "figure", "figcaption", "form", "input", "button", "select", "option", "textarea",
    "label", "fieldset", "legend", "iframe", "canvas", "svg", "image", "math", "video", "audio",
    "source", "track", "embed", "object", "param", "map", "area", "ruby", "rt", "rp", "rb", "rtc",
    "center", "font", "base",
];
const RUBY_TAGS: &[&str] = &["ruby", "rb", "rt", "rp", "rtc"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Child {
    Elem(usize),
    /// A text run `start..end` of the source.
    Text(usize, usize),
    /// A comment, doctype or processing instruction (never whitespace, so it breaks adjacency).
    Other,
}

#[derive(Debug, Clone)]
struct Elem {
    /// Lower-case tag name as written (with any namespace prefix).
    raw_name: String,
    start: usize,
    open_end: usize,
    /// `</name>` start and end, when the source closes the element itself.
    close: Option<(usize, usize)>,
    parent: Option<usize>,
    children: Vec<Child>,
    attrs_src: String,
}

impl Elem {
    /// `_partial_refinement_tag_name`: lower-case, namespace prefix dropped.
    fn name(&self) -> &str {
        self.raw_name.rsplit(':').next().unwrap_or("")
    }
}

#[derive(Debug, Clone)]
struct Tree {
    elems: Vec<Elem>,
    /// Top-level children (the document node's).
    root: Vec<Child>,
    len: usize,
}

fn parse_tree(src: &str) -> Tree {
    let bytes = src.as_bytes();
    let mut elems: Vec<Elem> = Vec::new();
    let mut root: Vec<Child> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut i = 0usize;
    let mut text_start = 0usize;

    fn push(elems: &mut [Elem], root: &mut Vec<Child>, stack: &[usize], c: Child) {
        match stack.last() {
            Some(&p) => elems[p].children.push(c),
            None => root.push(c),
        }
    }
    let flush_text = |elems: &mut Vec<Elem>, root: &mut Vec<Child>, stack: &[usize], s: usize, e: usize| {
        if e > s {
            push(elems, root, stack, Child::Text(s, e));
        }
    };

    while i < bytes.len() {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        let rest = &src[i..];
        if rest.starts_with("<!--") {
            flush_text(&mut elems, &mut root, &stack, text_start, i);
            let end = rest.find("-->").map(|e| i + e + 3).unwrap_or(bytes.len());
            push(&mut elems, &mut root, &stack, Child::Other);
            i = end;
            text_start = i;
            continue;
        }
        if rest.starts_with("<!") || rest.starts_with("<?") {
            flush_text(&mut elems, &mut root, &stack, text_start, i);
            let end = rest.find('>').map(|e| i + e + 1).unwrap_or(bytes.len());
            push(&mut elems, &mut root, &stack, Child::Other);
            i = end;
            text_start = i;
            continue;
        }
        let closing = rest.starts_with("</");
        let name_from = i + if closing { 2 } else { 1 };
        let name_len = src[name_from..]
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b':' | b'_' | b'-' | b'.'))
            .count();
        if name_len == 0 || !src.as_bytes()[name_from].is_ascii_alphabetic() {
            i += 1; // a literal '<'
            continue;
        }
        let name = src[name_from..name_from + name_len].to_ascii_lowercase();
        // the tag's end, skipping quoted attribute values
        let mut j = name_from + name_len;
        let mut quote: Option<u8> = None;
        while j < bytes.len() {
            let b = bytes[j];
            match quote {
                Some(q) if b == q => quote = None,
                Some(_) => {}
                None if b == b'"' || b == b'\'' => {
                    // quotes only delimit a value after '='
                    let prev = src[..j].trim_end();
                    if prev.ends_with('=') {
                        quote = Some(b);
                    }
                }
                None if b == b'>' => break,
                None => {}
            }
            j += 1;
        }
        let tag_end = (j + 1).min(bytes.len());
        flush_text(&mut elems, &mut root, &stack, text_start, i);
        if closing {
            if let Some(pos) = stack.iter().rposition(|&e| elems[e].raw_name == name) {
                let idx = stack[pos];
                elems[idx].close = Some((i, tag_end));
                // elements opened inside it and never closed stay unclosed
                stack.truncate(pos);
            }
            i = tag_end;
            text_start = i;
            continue;
        }
        let self_closing = src[..tag_end.saturating_sub(1)].trim_end().ends_with('/');
        let idx = elems.len();
        elems.push(Elem {
            raw_name: name.clone(),
            start: i,
            open_end: tag_end,
            close: None,
            parent: stack.last().copied(),
            children: Vec::new(),
            attrs_src: src[name_from + name_len..tag_end.saturating_sub(1).max(name_from + name_len)].to_string(),
        });
        push(&mut elems, &mut root, &stack, Child::Elem(idx));
        i = tag_end;
        text_start = i;
        let short = name.rsplit(':').next().unwrap_or("").to_string();
        if self_closing || VOID_TAGS.contains(&short.as_str()) {
            elems[idx].close = Some((tag_end, tag_end));
            continue;
        }
        if RAW_TEXT_TAGS.contains(&short.as_str()) {
            let lower_rest = src[tag_end..].to_ascii_lowercase();
            let needle = format!("</{name}");
            match lower_rest.find(&needle) {
                Some(off) => {
                    let cs = tag_end + off;
                    if cs > tag_end {
                        elems[idx].children.push(Child::Text(tag_end, cs));
                    }
                    let ce = src[cs..].find('>').map(|e| cs + e + 1).unwrap_or(bytes.len());
                    elems[idx].close = Some((cs, ce));
                    i = ce;
                }
                None => {
                    if bytes.len() > tag_end {
                        elems[idx].children.push(Child::Text(tag_end, bytes.len()));
                    }
                    i = bytes.len();
                }
            }
            text_start = i;
            continue;
        }
        stack.push(idx);
    }
    flush_text(&mut elems, &mut root, &stack, text_start, bytes.len());
    Tree { elems, root, len: src.len() }
}

impl Tree {
    /// The contents of an element (`decode_contents`), up to the document's end when unclosed.
    fn inner<'a>(&self, src: &'a str, e: usize) -> &'a str {
        let el = &self.elems[e];
        let end = el.close.map(|c| c.0).unwrap_or(self.len);
        &src[el.open_end..end.max(el.open_end)]
    }

    fn outer<'a>(&self, src: &'a str, e: usize) -> &'a str {
        let el = &self.elems[e];
        let end = el.close.map(|c| c.1).unwrap_or(self.len);
        &src[el.start..end]
    }

    fn ancestors(&self, e: usize) -> impl Iterator<Item = usize> + '_ {
        let mut cur = self.elems[e].parent;
        std::iter::from_fn(move || {
            let c = cur?;
            cur = self.elems[c].parent;
            Some(c)
        })
    }

    /// The top-level nodes of a fragment, `body`'s when the fragment has one, whitespace text left out.
    fn top_level(&self, src: &str) -> Vec<Child> {
        let body = self.elems.iter().position(|e| e.name() == "body");
        let nodes = match body {
            Some(b) => &self.elems[b].children,
            None => &self.root,
        };
        nodes
            .iter()
            .copied()
            .filter(|c| !matches!(c, Child::Text(s, e) if src[*s..*e].trim().is_empty()))
            .collect()
    }
}

fn is_valid_tag(name: &str) -> bool {
    !name.is_empty() && VALID_TAGS.contains(&name) && !SKIP_TAGS.contains(&name)
}

// ---------------------------------------------------------------------------------------------
// Foreign-character detection (`detect_non_english_content` with foreign_char_threshold 0)
// ---------------------------------------------------------------------------------------------

/// How the partial targets are detected: the QA scanner's foreign-character filter and its
/// "exclude ruby tags" setting.
pub struct PartialDetector {
    pub filter: ForeignFilter,
    pub exclude_ruby: bool,
}

impl PartialDetector {
    pub fn new(qa: &glossarion_qa::file_checks::QaCheckSettings) -> Self {
        Self { filter: ForeignFilter::new(qa), exclude_ruby: qa.exclude_ruby_tags }
    }

    /// `_partial_refinement_detection_text`: ruby annotations removed (when excluded) from text with markup.
    fn detection_text(&self, text: &str) -> String {
        let mut text = text.to_string();
        if text.contains('<') && self.exclude_ruby {
            static RES: OnceLock<Vec<Regex>> = OnceLock::new();
            let res = RES.get_or_init(|| {
                RUBY_TAGS
                    .iter()
                    .map(|t| Regex::new(&format!(r"(?is)<{t}\b[^>]*>.*?</{t}\s*>")).unwrap())
                    .collect()
            });
            for _ in 0..3 {
                // one `re.sub` pass of `<(ruby|rb|rt|rp|rtc)\b[^>]*>.*?</\1\s*>`: leftmost match first
                let mut out = String::new();
                let mut rest: &str = &text;
                loop {
                    let first = res.iter().filter_map(|re| re.find(rest).map(|m| (m.start(), m.end()))).min();
                    match first {
                        Some((s, e)) => {
                            out.push_str(&rest[..s]);
                            rest = &rest[e..];
                        }
                        None => {
                            out.push_str(rest);
                            break;
                        }
                    }
                }
                if out == text {
                    break;
                }
                text = out;
            }
        }
        text
    }

    /// `_foreign_character_qa_issues_for_partial_refinement_text`
    pub fn issues(&self, text: &str) -> Vec<String> {
        if text.trim().is_empty() {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        for issue in self.filter.foreign_script_issues(&self.detection_text(text), 0) {
            for t in foreign_issue_prompt_texts(&issue) {
                if !t.is_empty() && !matches!(t.to_lowercase().as_str(), "true" | "false" | "none" | "null") && !out.contains(&t) {
                    out.push(t);
                }
            }
        }
        out
    }

    /// `_text_has_foreign_characters_for_partial_refinement`
    pub fn has_foreign(&self, text: &str) -> bool {
        if text.trim().is_empty() {
            return false;
        }
        self.filter
            .foreign_script_issues(&self.detection_text(text), 0)
            .iter()
            .any(|i| is_foreign_character_qa_issue(i))
    }
}

/// `_is_foreign_character_qa_issue`, plus the Rust QA scan's own label for the same finding
/// ("Untranslated text", paragraph foreign-character check).
pub fn is_foreign_character_qa_issue(issue: &str) -> bool {
    let text = issue.trim();
    if text.is_empty() {
        return false;
    }
    let normalized = text.to_lowercase().replace(['-', ' '], "_");
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?:^|[^a-z])(?:korean|japanese|chinese|hebrew|arabic|syriac|thai|cyrillic)_text_found_\d+_chars_").unwrap()
    });
    re.is_match(&normalized)
        || (normalized.contains("_text_found_") && normalized.contains("_chars_"))
        || normalized.contains("untranslated_text")
}

/// `_foreign_character_qa_issue_prompt_texts`
pub fn foreign_issue_prompt_texts(issue: &str) -> Vec<String> {
    let text = issue.trim();
    if text.is_empty() {
        return Vec::new();
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?i)\b[A-Za-z]+_text_found_\d+_chars_(?:\[[^\]]*\]|[^\s,;|)]+)?").unwrap());
    let found: Vec<String> = re
        .find_iter(text)
        .map(|m| m.as_str().trim_matches(|c| c == ' ' || c == ',' || c == ';').to_string())
        .collect();
    if !found.is_empty() {
        return found;
    }
    if is_foreign_character_qa_issue(text) {
        return vec![text.to_string()];
    }
    Vec::new()
}

/// `_qa_issues_for_refinement_prompt` on a row's QA issues: its foreign-character issues, "; "-joined.
pub fn qa_issues_for_prompt(issues: &[String]) -> String {
    let mut out: Vec<String> = Vec::new();
    for issue in issues {
        for t in foreign_issue_prompt_texts(issue) {
            if t.is_empty() || matches!(t.to_lowercase().as_str(), "true" | "false" | "none" | "null") {
                continue;
            }
            if !out.contains(&t) {
                out.push(t);
            }
        }
    }
    out.join("; ")
}

/// `_partial_refinement_qa_prompt_text`
pub fn qa_prompt_text(issues_text: &str) -> String {
    if issues_text.is_empty() {
        String::new()
    } else {
        format!("QA issue(s) to address: {issues_text}")
    }
}

// ---------------------------------------------------------------------------------------------
// Targets
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum Target {
    /// Adjacent sibling tags (element indices into the document's tree).
    Tags(Vec<usize>),
    /// One line of a document with no foreign-character tag.
    Line(usize),
    /// A translated value of metadata.json (its JSON path).
    ArtifactJson(Vec<PathPart>),
    /// The `Translated:` value of a TOC.txt / translated_headers.txt line.
    ArtifactLine { index: usize, prefix: String, ending: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathPart {
    Key(String),
    Index(usize),
}

#[derive(Debug, Clone)]
enum DocKind {
    Html(Tree),
    Lines(Vec<String>),
    Json { data: OrderedJson, trailing_newline: bool },
}

/// A document being refined: the original text and the replacements applied so far.
#[derive(Debug, Clone)]
pub struct PartialDocument {
    src: String,
    kind: DocKind,
    /// HTML: `(start, end, new contents)` of each refined tag.
    replacements: Vec<(usize, usize, String)>,
}

fn split_lines_keepends(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    let b = text.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'\n' || b[i] == b'\r' {
            let end = if b[i] == b'\r' && i + 1 < b.len() && b[i + 1] == b'\n' { i + 2 } else { i + 1 };
            lines.push(text[start..end].to_string());
            start = end;
            i = end;
            continue;
        }
        i += 1;
    }
    if start < text.len() {
        lines.push(text[start..].to_string());
    }
    lines
}

fn split_line_ending(line: &str) -> (&str, &str) {
    for ending in ["\r\n", "\n", "\r"] {
        if let Some(t) = line.strip_suffix(ending) {
            return (t, ending);
        }
    }
    (line, "")
}

/// `_collect_partial_refinement_tag_groups` (with its line fallback).
pub fn collect_html_targets(html: &str, det: &PartialDetector) -> (PartialDocument, Vec<Target>) {
    let tree = parse_tree(html);
    let mut selected: Vec<usize> = Vec::new();
    let mut selected_set: HashSet<usize> = HashSet::new();

    // every text node, in document order
    let mut texts: Vec<(usize, usize, usize)> = Vec::new(); // (parent elem, start, end)
    fn walk(tree: &Tree, children: &[Child], parent: Option<usize>, out: &mut Vec<(usize, usize, usize)>) {
        for c in children {
            match *c {
                Child::Elem(e) => walk(tree, &tree.elems[e].children, Some(e), out),
                Child::Text(s, t) => {
                    if let Some(p) = parent {
                        out.push((p, s, t));
                    }
                }
                Child::Other => {}
            }
        }
    }
    walk(&tree, &tree.root, None, &mut texts);

    for (parent, s, e) in texts {
        let parent_name = tree.elems[parent].raw_name.as_str();
        if SKIP_TAGS.contains(&parent_name) {
            continue;
        }
        if det.exclude_ruby
            && std::iter::once(parent).chain(tree.ancestors(parent)).any(|a| RUBY_TAGS.contains(&tree.elems[a].name()))
        {
            continue;
        }
        let text = glossarion_qa::html_unescape(&html[s..e]);
        if !det.has_foreign(&text) {
            continue;
        }
        // `_nearest_partial_refinement_tag`: a valid block tag, else the nearest valid tag; an
        // element the source never closes cannot be spliced and is passed over.
        let mut fallback = None;
        let mut found = None;
        for a in std::iter::once(parent).chain(tree.ancestors(parent)) {
            let el = &tree.elems[a];
            let name = el.name();
            if SKIP_TAGS.contains(&el.raw_name.as_str()) || SKIP_TAGS.contains(&name) {
                continue;
            }
            if el.close.is_none() || !is_valid_tag(name) {
                continue;
            }
            if BLOCK_TAGS.contains(&name) {
                found = Some(a);
                break;
            }
            if fallback.is_none() {
                fallback = Some(a);
            }
        }
        let Some(tag) = found.or(fallback) else { continue };
        if selected_set.insert(tag) {
            selected.push(tag);
        }
    }

    let pruned: Vec<usize> = selected
        .iter()
        .copied()
        .filter(|&t| !tree.ancestors(t).any(|a| selected_set.contains(&a)))
        .collect();

    let adjacent = |left: usize, right: usize| -> bool {
        let (lp, rp) = (tree.elems[left].parent, tree.elems[right].parent);
        if lp != rp {
            return false;
        }
        let siblings = match lp {
            Some(p) => &tree.elems[p].children,
            None => &tree.root,
        };
        let mut seen_left = false;
        for c in siblings {
            if *c == Child::Elem(left) {
                seen_left = true;
                continue;
            }
            if !seen_left {
                continue;
            }
            if *c == Child::Elem(right) {
                return true;
            }
            if let Child::Text(s, e) = *c {
                if html[s..e].trim().is_empty() {
                    continue;
                }
            }
            return false;
        }
        false
    };

    let mut groups: Vec<Vec<usize>> = Vec::new();
    for t in pruned {
        if let Some(last) = groups.last_mut() {
            if adjacent(*last.last().unwrap(), t) {
                last.push(t);
                continue;
            }
        }
        groups.push(vec![t]);
    }
    if !groups.is_empty() {
        let doc = PartialDocument { src: html.to_string(), kind: DocKind::Html(tree), replacements: Vec::new() };
        return (doc, groups.into_iter().map(Target::Tags).collect());
    }

    // `_collect_partial_refinement_line_targets`
    let mut lines = split_lines_keepends(html);
    if lines.is_empty() && !html.is_empty() {
        lines = vec![html.to_string()];
    }
    let targets = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| det.has_foreign(split_line_ending(l).0))
        .map(|(i, _)| Target::Line(i))
        .collect();
    (PartialDocument { src: html.to_string(), kind: DocKind::Lines(lines), replacements: Vec::new() }, targets)
}

/// `_partial_refinement_target_count`
pub fn target_count(targets: &[Target]) -> usize {
    targets
        .iter()
        .map(|t| match t {
            Target::Tags(tags) => tags.len(),
            _ => 1,
        })
        .sum()
}

fn html_escape_text(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

impl PartialDocument {
    /// `_partial_refinement_target_fragment`
    pub fn fragment(&self, target: &Target) -> String {
        match (target, &self.kind) {
            (Target::Tags(tags), DocKind::Html(tree)) => {
                tags.iter().map(|&t| tree.outer(&self.src, t).to_string()).collect::<Vec<_>>().join("\n")
            }
            (Target::Line(i), DocKind::Lines(lines)) => lines.get(*i).cloned().unwrap_or_default(),
            (Target::ArtifactJson(path), DocKind::Json { data, .. }) => {
                html_escape_text(&get_path(data, path).map(value_text).unwrap_or_default())
            }
            (Target::ArtifactLine { index, .. }, DocKind::Lines(lines)) => {
                let line = lines.get(*index).map(String::as_str).unwrap_or("");
                html_escape_text(&translated_line_re().captures(line).map(|c| c["value"].to_string()).unwrap_or_default())
            }
            _ => String::new(),
        }
    }

    /// Byte offsets of a target in the original text (for the chunk it lives in).
    pub fn target_offsets(&self, target: &Target) -> Vec<usize> {
        match (target, &self.kind) {
            (Target::Tags(tags), DocKind::Html(tree)) => tags.iter().map(|&t| tree.elems[t].start).collect(),
            (Target::Line(i), DocKind::Lines(lines)) => vec![lines[..*i].iter().map(String::len).sum()],
            _ => Vec::new(),
        }
    }

    /// `_apply_partial_refinement_response`: checks the reply and records its replacement. Errors
    /// leave the document unchanged.
    pub fn apply(&mut self, target: &Target, refined: &str) -> Result<()> {
        match target {
            Target::Tags(tags) => {
                let DocKind::Html(tree) = &self.kind else { bail!("not an HTML document") };
                let parts = response_parts(refined, tree, tags)?;
                let mut reps = Vec::new();
                for (&t, part) in tags.iter().zip(parts) {
                    let el = &tree.elems[t];
                    let inner = strip_matching_outer_tag(&part, el.name());
                    let end = el.close.map(|c| c.0).unwrap_or(self.src.len());
                    reps.push((el.open_end, end, inner));
                }
                self.replacements.extend(reps);
                Ok(())
            }
            Target::Line(i) => {
                let DocKind::Lines(lines) = &mut self.kind else { bail!("not a line document") };
                let mut refined = strip_code_fence(refined);
                if let Some(line) = lines.get(*i) {
                    let (_, ending) = split_line_ending(line);
                    if !ending.is_empty() && !(refined.ends_with('\n') || refined.ends_with('\r')) {
                        refined.push_str(ending);
                    }
                }
                if *i < lines.len() {
                    lines[*i] = refined;
                }
                Ok(())
            }
            Target::ArtifactJson(path) => {
                let cleaned = glossarion_qa::html_unescape(&strip_code_fence(refined)).trim().to_string();
                if cleaned.is_empty() {
                    bail!("Artifact refinement returned an empty translated value");
                }
                let DocKind::Json { data, .. } = &mut self.kind else { bail!("not a JSON document") };
                set_path(data, path, OrderedJson::Scalar(Value::String(cleaned)))
            }
            Target::ArtifactLine { index, prefix, ending } => {
                let cleaned = glossarion_qa::html_unescape(&strip_code_fence(refined)).trim().to_string();
                if cleaned.is_empty() {
                    bail!("Artifact refinement returned an empty translated value");
                }
                if cleaned.contains('\n') || cleaned.contains('\r') {
                    bail!("Artifact refinement returned multiple lines for one cache value");
                }
                let DocKind::Lines(lines) = &mut self.kind else { bail!("not a line document") };
                lines[*index] = format!("{prefix}{cleaned}{ending}");
                // a repaired value drops its "translation failed" status (keeping the line break)
                static STATUS: OnceLock<Regex> = OnceLock::new();
                static BOUNDARY: OnceLock<Regex> = OnceLock::new();
                static FAILED: OnceLock<Regex> = OnceLock::new();
                let status = STATUS.get_or_init(|| Regex::new(r"(?i)^\s*Status:\s*(?P<value>.*?)(?P<ending>\r\n|\n|\r)?$").unwrap());
                let boundary = BOUNDARY.get_or_init(|| Regex::new(r"^(?:\s*-{3,}\s*|\s*Chapter\s+\d+\s*:)").unwrap());
                let failed = FAILED.get_or_init(|| Regex::new(r"(?i)\btranslation\s+failed\b").unwrap());
                for si in index + 1..lines.len() {
                    if boundary.is_match(&lines[si]) {
                        break;
                    }
                    let Some(c) = status.captures(&lines[si]) else { continue };
                    if failed.is_match(&c["value"]) {
                        let end = c.name("ending").map(|m| m.as_str().to_string()).unwrap_or_default();
                        lines[si] = end;
                    }
                    break;
                }
                Ok(())
            }
        }
    }

    /// `_render_partial_refinement_document`
    pub fn render(&self) -> String {
        match &self.kind {
            DocKind::Html(_) => {
                let mut out = self.src.clone();
                let mut reps = self.replacements.clone();
                reps.sort_by(|a, b| b.0.cmp(&a.0));
                for (s, e, new) in reps {
                    if s <= e && e <= out.len() {
                        out.replace_range(s..e, &new);
                    }
                }
                out
            }
            DocKind::Lines(lines) => lines.concat(),
            DocKind::Json { data, trailing_newline } => {
                let mut s = serde_json::to_string_pretty(data).unwrap_or_default();
                if *trailing_newline {
                    s.push('\n');
                }
                s
            }
        }
    }
}

/// `_strip_refinement_code_fence`
pub fn strip_code_fence(text: &str) -> String {
    static OPEN: OnceLock<Regex> = OnceLock::new();
    static CLOSE: OnceLock<Regex> = OnceLock::new();
    let open = OPEN.get_or_init(|| Regex::new(r"(?im)^```(?:[A-Za-z0-9_-]+)?\s*\n?").unwrap());
    let close = CLOSE.get_or_init(|| Regex::new(r"(?m)\n?```\s*$").unwrap());
    let cleaned = text.trim();
    let cleaned = open.replacen(cleaned, 1, "");
    let cleaned = close.replacen(&cleaned, 1, "");
    cleaned.trim().to_string()
}

/// `_partial_refinement_response_parts`: the reply must hold the same tags, in order.
fn response_parts(refined: &str, orig: &Tree, tags: &[usize]) -> Result<Vec<String>> {
    let cleaned = strip_code_fence(refined);
    let tree = parse_tree(&cleaned);
    let nodes = tree.top_level(&cleaned);
    let expected: Vec<&str> = tags.iter().map(|&t| orig.elems[t].name()).collect();
    let actual: Vec<&str> = nodes
        .iter()
        .filter_map(|c| match c {
            Child::Elem(e) => Some(tree.elems[*e].name()),
            _ => None,
        })
        .collect();
    if nodes.len() != tags.len() || actual != expected {
        let exp = expected.iter().map(|n| format!("<{n}>")).collect::<Vec<_>>().join(", ");
        let act = if actual.is_empty() {
            "none".to_string()
        } else {
            actual.iter().map(|n| format!("<{n}>")).collect::<Vec<_>>().join(", ")
        };
        bail!("Partial refinement response did not preserve adjacent HTML tags (expected {exp}; got {act})");
    }
    Ok(nodes
        .iter()
        .map(|c| match c {
            Child::Elem(e) => tree.inner(&cleaned, *e).to_string(),
            _ => String::new(),
        })
        .collect())
}

/// `_strip_matching_partial_outer_tag`
fn strip_matching_outer_tag(inner: &str, tag_name: &str) -> String {
    let cleaned = strip_code_fence(inner);
    let tree = parse_tree(&cleaned);
    let nodes = tree.top_level(&cleaned);
    if nodes.len() == 1 {
        if let Child::Elem(e) = nodes[0] {
            if tree.elems[e].name() == tag_name {
                return tree.inner(&cleaned, e).to_string();
            }
        }
    }
    cleaned
}

// ---------------------------------------------------------------------------------------------
// Request ids, placeholders and the Partial.b / Partial.b2 reply maps
// ---------------------------------------------------------------------------------------------

/// `_partial_refinement_spine_request_id`
pub fn spine_request_id(spine_pos: usize, target_index: usize) -> String {
    format!("spine-{:05}-{:04}", spine_pos.max(1), target_index)
}

/// `_wrap_partial_refinement_placeholder`
pub fn wrap_placeholder(fragment: &str, request_id: &str) -> String {
    let id = request_id.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#x27;");
    format!("<glossarion id=\"{id}\">{fragment}</glossarion>")
}

fn attr_value(attrs: &str, name: &str) -> Option<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r#"(?is)(?:^|\s)([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?"#).unwrap()
    });
    for c in re.captures_iter(attrs) {
        if c[1].eq_ignore_ascii_case(name) {
            let v = c.get(2).or(c.get(3)).or(c.get(4)).map(|m| m.as_str()).unwrap_or("");
            return Some(glossarion_qa::html_unescape(v));
        }
    }
    None
}

/// `_partial_refinement_placeholder_response_map`: every expected id, exactly once.
pub fn placeholder_response_map(refined: &str, expected_ids: &[String]) -> Result<HashMap<String, String>> {
    let cleaned = strip_code_fence(refined);
    let tree = parse_tree(&cleaned);
    let mut found: HashMap<String, String> = HashMap::new();
    let mut duplicates: Vec<String> = Vec::new();
    for (i, el) in tree.elems.iter().enumerate() {
        if el.name() != "glossarion" {
            continue;
        }
        let id = attr_value(&el.attrs_src, "id").unwrap_or_default().trim().to_string();
        if id.is_empty() {
            continue;
        }
        if found.contains_key(&id) {
            if !duplicates.contains(&id) {
                duplicates.push(id);
            }
            continue;
        }
        found.insert(id, tree.inner(&cleaned, i).to_string());
    }
    let missing: Vec<&str> = expected_ids.iter().filter(|id| !found.contains_key(*id)).map(String::as_str).collect();
    if !missing.is_empty() {
        bail!("Partial batch refinement response missing placeholder HTML tag(s): {}", missing.join(", "));
    }
    if !duplicates.is_empty() {
        duplicates.sort();
        bail!("Partial batch refinement response duplicated placeholder HTML tag(s): {}", duplicates.join(", "));
    }
    Ok(expected_ids.iter().map(|id| (id.clone(), found.remove(id).unwrap_or_default())).collect())
}

fn json_value_str(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// `_partial_refinement_json_response_map`: the reply's `requests` must answer every expected id.
pub fn json_response_map(refined: &str, expected_ids: &[String]) -> Result<HashMap<String, String>> {
    let cleaned = strip_code_fence(refined);
    let parsed: Value = serde_json::from_str(&cleaned)
        .map_err(|e| anyhow!("Partial.b2 refinement response was not valid JSON: {e}"))?;
    let Value::Object(obj) = parsed else {
        bail!("Partial.b2 refinement response must be a JSON object");
    };
    let Some(Value::Array(requests)) = obj.get("requests") else {
        bail!("Partial.b2 refinement response missing JSON requests array");
    };
    let mut found: HashMap<String, String> = HashMap::new();
    let mut duplicates: Vec<String> = Vec::new();
    for item in requests {
        let Value::Object(item) = item else {
            bail!("Partial.b2 refinement response contains a non-object request");
        };
        let id = item.get("id").map(json_value_str).unwrap_or_default().trim().to_string();
        if id.is_empty() {
            bail!("Partial.b2 refinement response contains a request without an id");
        }
        if found.contains_key(&id) {
            duplicates.push(id);
            continue;
        }
        if !item.contains_key("qa_issue_prompt") {
            bail!("Partial.b2 refinement response request {id} is missing qa_issue_prompt");
        }
        if !item.contains_key("html") {
            bail!("Partial.b2 refinement response request {id} is missing html");
        }
        found.insert(id, item.get("html").map(json_value_str).unwrap_or_default());
    }
    let missing: Vec<&str> = expected_ids.iter().filter(|id| !found.contains_key(*id)).map(String::as_str).collect();
    if !missing.is_empty() {
        bail!("Partial.b2 refinement response missing JSON request(s): {}", missing.join(", "));
    }
    if !duplicates.is_empty() {
        duplicates.sort();
        duplicates.dedup();
        bail!("Partial.b2 refinement response duplicated JSON request id(s): {}", duplicates.join(", "));
    }
    let mut out = HashMap::new();
    for id in expected_ids {
        let one = placeholder_response_map(&found[id], std::slice::from_ref(id))?;
        out.extend(one);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Translation artifacts (metadata.json, TOC.txt, translated_headers.txt)
// ---------------------------------------------------------------------------------------------

fn translated_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?P<prefix>\s*Translated:\s*)(?P<value>.*?)(?P<ending>\r\n|\n|\r)?$").unwrap())
}

fn value_text(v: &OrderedJson) -> String {
    match v {
        OrderedJson::Scalar(Value::String(s)) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn get_path<'a>(data: &'a OrderedJson, path: &[PathPart]) -> Option<&'a OrderedJson> {
    let mut cur = data;
    for p in path {
        cur = match (p, cur) {
            (PathPart::Key(k), OrderedJson::Object(entries)) => &entries.iter().find(|(key, _)| key == k)?.1,
            (PathPart::Index(i), OrderedJson::Array(items)) => items.get(*i)?,
            _ => return None,
        };
    }
    Some(cur)
}

fn set_path(data: &mut OrderedJson, path: &[PathPart], value: OrderedJson) -> Result<()> {
    let mut cur = data;
    for p in path {
        cur = match (p, cur) {
            (PathPart::Key(k), OrderedJson::Object(entries)) => {
                &mut entries.iter_mut().find(|(key, _)| key == k).ok_or_else(|| anyhow!("missing key {k}"))?.1
            }
            (PathPart::Index(i), OrderedJson::Array(items)) => items.get_mut(*i).ok_or_else(|| anyhow!("missing index {i}"))?,
            _ => bail!("bad metadata path"),
        };
    }
    *cur = value;
    Ok(())
}

fn string_values(v: &OrderedJson, path: Vec<PathPart>, out: &mut Vec<(Vec<PathPart>, String)>) {
    match v {
        OrderedJson::Scalar(Value::String(s)) if !s.trim().is_empty() => out.push((path, s.clone())),
        OrderedJson::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                let mut p = path.clone();
                p.push(PathPart::Index(i));
                string_values(item, p, out);
            }
        }
        OrderedJson::Object(entries) => {
            for (k, item) in entries {
                let mut p = path.clone();
                p.push(PathPart::Key(k.clone()));
                string_values(item, p, out);
            }
        }
        _ => {}
    }
}

/// `metadata_translated_string_values`: translated values only (a field whose `<field>_translated`,
/// or `title_translated` for the title, is true), never the stored source fields.
fn metadata_translated_values(metadata: &OrderedJson) -> Vec<(Vec<PathPart>, String)> {
    let OrderedJson::Object(entries) = metadata else { return Vec::new() };
    let mut out = Vec::new();
    for (field, value) in entries {
        if field.starts_with("original_") || field.ends_with("_translated") {
            continue;
        }
        let flag = if field == "title" { "title_translated".to_string() } else { format!("{field}_translated") };
        let on = entries.iter().any(|(k, v)| *k == flag && *v == OrderedJson::Scalar(Value::Bool(true)));
        if !on {
            continue;
        }
        string_values(value, vec![PathPart::Key(field.clone())], &mut out);
    }
    out
}
/// `translation_artifact_qa_text`: the translated text of an artifact file, what the QA scanner checks.
pub fn artifact_qa_text(filename: &str, content: &str) -> String {
    match filename.to_lowercase().as_str() {
        "metadata.json" => match serde_json::from_str::<OrderedJson>(content) {
            Ok(meta) => metadata_translated_values(&meta).into_iter().map(|(_, v)| v).collect::<Vec<_>>().join("\n"),
            Err(_) => String::new(),
        },
        "toc.txt" | "translated_headers.txt" => content
            .lines()
            .filter_map(|l| translated_line_re().captures(l).map(|c| c["value"].trim().to_string()))
            .filter(|v| !v.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// `collect_translation_artifact_partial_targets`
pub fn collect_artifact_targets(filename: &str, content: &str, det: &PartialDetector) -> (PartialDocument, Vec<Target>) {
    match filename.to_lowercase().as_str() {
        "metadata.json" => {
            let Ok(meta) = serde_json::from_str::<OrderedJson>(content) else {
                return (
                    PartialDocument { src: content.into(), kind: DocKind::Json { data: OrderedJson::Object(Vec::new()), trailing_newline: false }, replacements: Vec::new() },
                    Vec::new(),
                );
            };
            let targets = metadata_translated_values(&meta)
                .into_iter()
                .filter(|(_, v)| det.has_foreign(v))
                .map(|(p, _)| Target::ArtifactJson(p))
                .collect();
            let trailing_newline = content.ends_with('\n') || content.ends_with('\r');
            (PartialDocument { src: content.into(), kind: DocKind::Json { data: meta, trailing_newline }, replacements: Vec::new() }, targets)
        }
        "toc.txt" | "translated_headers.txt" => {
            let mut lines = split_lines_keepends(content);
            if lines.is_empty() && !content.is_empty() {
                lines = vec![content.to_string()];
            }
            let mut targets = Vec::new();
            for (i, line) in lines.iter().enumerate() {
                let Some(c) = translated_line_re().captures(line) else { continue };
                let value = &c["value"];
                if !value.trim().is_empty() && det.has_foreign(value) {
                    targets.push(Target::ArtifactLine {
                        index: i,
                        prefix: c["prefix"].to_string(),
                        ending: c.name("ending").map(|m| m.as_str().to_string()).unwrap_or_default(),
                    });
                }
            }
            (PartialDocument { src: content.into(), kind: DocKind::Lines(lines), replacements: Vec::new() }, targets)
        }
        _ => (PartialDocument { src: content.into(), kind: DocKind::Lines(vec![content.to_string()]), replacements: Vec::new() }, Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_qa::file_checks::QaCheckSettings;

    fn det() -> PartialDetector {
        PartialDetector::new(&QaCheckSettings::default())
    }

    #[test]
    fn targets_any_valid_tag_and_every_foreign_script() {
        // Thai in a <td>, Cyrillic in a <span> (the nearest valid tag when no block tag holds it):
        // Rust used to see only CJK in p/h/li/blockquote
        let html = "<html><body><table><tr><td>สวัสดี friend</td></tr></table>\
<div>Clean <span>Привет</span> text</div><p>All English.</p></body></html>";
        let (doc, targets) = collect_html_targets(html, &det());
        let frags: Vec<String> = targets.iter().map(|t| doc.fragment(t)).collect();
        assert_eq!(frags, vec!["<td>สวัสดี friend</td>".to_string(), "<span>Привет</span>".to_string()]);
    }

    #[test]
    fn groups_adjacent_tags_and_never_cuts_nested_or_unbalanced_markup() {
        let html = "<body><p>韓 one</p>\n<p>two 二</p><hr/><p>three 三 <em>x</em></p><div><p>a <b>四</b></p></div></body>";
        let (doc, targets) = collect_html_targets(html, &det());
        let frags: Vec<String> = targets.iter().map(|t| doc.fragment(t)).collect();
        assert_eq!(
            frags,
            vec![
                "<p>韓 one</p>\n<p>two 二</p>".to_string(),
                "<p>three 三 <em>x</em></p>".to_string(),
                "<p>a <b>四</b></p>".to_string(),
            ]
        );
        // an unclosed <p> is never a target: no unbalanced fragment
        let (doc, targets) = collect_html_targets("<div><p>未 closed<p>ok</div>", &det());
        assert_eq!(targets.len(), 1);
        assert_eq!(doc.fragment(&targets[0]), "<div><p>未 closed<p>ok</div>");
    }

    #[test]
    fn ruby_annotations_are_left_out_when_excluded() {
        let mut qa = QaCheckSettings::default();
        qa.exclude_ruby_tags = true;
        let d = PartialDetector::new(&qa);
        let (_doc, targets) = collect_html_targets("<p>The <ruby>Sword<rt>剣</rt></ruby> fell.</p>", &d);
        assert!(targets.is_empty());
        let (_doc, targets) = collect_html_targets("<p>The <ruby>Sword<rt>剣</rt></ruby> fell.</p>", &det());
        assert_eq!(targets.len(), 1);
    }

    #[test]
    fn falls_back_to_lines_without_a_tag() {
        let (mut doc, targets) = collect_html_targets("Line one\n残り line\nlast", &det());
        assert_eq!(targets.len(), 1);
        assert_eq!(doc.fragment(&targets[0]), "残り line\n");
        doc.apply(&targets[0], "```\nRest line\n```").unwrap();
        assert_eq!(doc.render(), "Line one\nRest line\nlast");
    }

    #[test]
    fn splice_strips_fences_keeps_the_outer_tag_and_replaces_contents() {
        let html = "<body>\n<p class=\"x\">未翻訳 text</p>\n<p>Keep</p>\n</body>";
        let (mut doc, targets) = collect_html_targets(html, &det());
        assert_eq!(targets.len(), 1);
        // fenced reply with its own (different) attributes: only the contents change
        doc.apply(&targets[0], "```html\n<p class=\"y\">Untranslated text</p>\n```").unwrap();
        assert_eq!(doc.render(), "<body>\n<p class=\"x\">Untranslated text</p>\n<p>Keep</p>\n</body>");
        // a reply that dropped the tag is refused and leaves the document alone
        let (mut doc, targets) = collect_html_targets(html, &det());
        let err = doc.apply(&targets[0], "Untranslated text").unwrap_err().to_string();
        assert!(err.contains("expected <p>; got none"), "{err}");
        assert_eq!(doc.render(), html);
        // a grouped target needs both tags back, in order
        let (mut doc, targets) = collect_html_targets("<p>一</p><p>二</p>", &det());
        assert!(doc.apply(&targets[0], "<p>One</p>").is_err());
        doc.apply(&targets[0], "<p>One</p>\n<p>Two</p>").unwrap();
        assert_eq!(doc.render(), "<p>One</p><p>Two</p>");
    }

    #[test]
    fn placeholder_and_json_maps_require_every_id() {
        let ids = vec!["spine-00001-0001".to_string(), "spine-00001-0002".to_string()];
        let ok = "```html\n<glossarion id=\"spine-00001-0001\"><p>A</p></glossarion>\n<glossarion id=\"spine-00001-0002\"><p>B</p></glossarion>\n```";
        let m = placeholder_response_map(ok, &ids).unwrap();
        assert_eq!(m["spine-00001-0002"], "<p>B</p>");
        assert!(placeholder_response_map("<glossarion id=\"spine-00001-0001\">A</glossarion>", &ids).is_err());

        let json = r#"{"requests": [
 {"id": "spine-00001-0001", "output_file": "a.html", "qa_issue_prompt": "", "html": "<glossarion id=\"spine-00001-0001\"><p>A</p></glossarion>"},
 {"id": "spine-00001-0002", "output_file": "a.html", "qa_issue_prompt": "", "html": "<glossarion id=\"spine-00001-0002\"><p>B</p></glossarion>"}]}"#;
        assert_eq!(json_response_map(json, &ids).unwrap()["spine-00001-0001"], "<p>A</p>");
        // a flat map or a missing id is refused, as PySide6 refuses it
        assert!(json_response_map(r#"{"spine-00001-0001": "<p>A</p>"}"#, &ids).is_err());
        let one = r#"{"requests": [{"id": "spine-00001-0001", "qa_issue_prompt": "", "html": "<glossarion id=\"spine-00001-0001\">A</glossarion>"}]}"#;
        assert!(json_response_map(one, &ids).unwrap_err().to_string().contains("missing JSON request(s): spine-00001-0002"));
    }

    #[test]
    fn foreign_issue_texts_match_the_qa_scanner() {
        let d = det();
        assert_eq!(d.issues("<p>한국 text 中</p>"), vec!["Korean_text_found_2_chars_[한국]".to_string(), "Chinese_text_found_1_chars_[中]".to_string()]);
        assert!(is_foreign_character_qa_issue("¶3: Untranslated text (漢)"));
        assert!(!is_foreign_character_qa_issue("¶3: Glossary mismatch (a → b)"));
        assert_eq!(
            qa_issues_for_prompt(&["korean_text_found_3_chars_[가나다]".into(), "word count".into()]),
            "korean_text_found_3_chars_[가나다]"
        );
    }

    #[test]
    fn artifacts_refine_only_translated_values() {
        let meta = "{\n  \"title\": \"검 Sword\",\n  \"title_translated\": true,\n  \"original_title\": \"검\",\n  \"author\": \"작가\"\n}\n";
        let (mut doc, targets) = collect_artifact_targets("metadata.json", meta, &det());
        assert_eq!(targets.len(), 1);
        assert_eq!(doc.fragment(&targets[0]), "검 Sword");
        doc.apply(&targets[0], "The Sword").unwrap();
        assert_eq!(
            doc.render(),
            "{\n  \"title\": \"The Sword\",\n  \"title_translated\": true,\n  \"original_title\": \"검\",\n  \"author\": \"작가\"\n}\n"
        );
        let toc = "Chapter 1:\n  Original: 시작\n  Translated: 시작 Begin\n  Status: translation failed\n---\n";
        let (mut doc, targets) = collect_artifact_targets("TOC.txt", toc, &det());
        assert_eq!(targets.len(), 1);
        doc.apply(&targets[0], "The Beginning").unwrap();
        assert_eq!(doc.render(), "Chapter 1:\n  Original: 시작\n  Translated: The Beginning\n\n---\n");
    }
}
