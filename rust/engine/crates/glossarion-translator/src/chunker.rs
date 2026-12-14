//! Chapter chunking: a port of Glossarion's `chapter_splitter.py`.
//!
//! The splitter walks the HTML tree instead of cutting at regex matches:
//! top-level elements (and the children of wrapper `div`/`section`/`article`/`main` elements that
//! alone exceed the budget) are the split units, balanced chunk by chunk with the same token
//! arithmetic as Glossarion. A single oversized element is split on sentence boundaries inside
//! its own tag, so every chunk keeps its tags balanced and no cut falls inside a tag.
use regex::Regex;
use std::sync::OnceLock;

fn data_uri_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+").unwrap())
}

/// Count exact BPE tokens (o200k_base), stripping base64 data URIs so embedded images don't explode budgets.
/// The o200k_base table downloads on first use (runtime_data.rs); until it is there this returns the
/// character estimate.
pub fn count_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let stripped;
    let text = if text.contains("data:image/") {
        stripped = data_uri_re().replace_all(text, "data:image/stripped");
        &*stripped
    } else {
        text
    };
    match crate::runtime_data::o200k() {
        Some(bpe) => bpe.encode_with_special_tokens(text).len(),
        None => crate::runtime_data::estimate_tokens(text),
    }
}

/// Generic wrapper tags the splitter may descend into when one of them alone exceeds the budget
/// (`ChapterSplitter._CONTAINER_TAGS`).
const CONTAINER_TAGS: [&str; 4] = ["div", "section", "article", "main"];

const VOID_TAGS: [&str; 14] = [
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];

/// One node of a parsed HTML fragment: an element (with its whole markup), a comment/doctype or text.
/// The `raw` strings of a node list always concatenate back to the exact input.
#[derive(Debug, Clone)]
pub struct HtmlNode {
    pub raw: String,
    /// Lower-case tag name for elements, `None` for text, comments and declarations.
    pub name: Option<String>,
    open_len: usize,
    close_len: usize,
}

impl HtmlNode {
    fn text(raw: &str) -> Self {
        Self {
            raw: raw.to_string(),
            name: None,
            open_len: raw.len(),
            close_len: 0,
        }
    }

    /// Markup between the opening and closing tag (empty for void or unclosed elements).
    pub fn inner(&self) -> &str {
        if self.close_len == 0 || self.open_len + self.close_len > self.raw.len() {
            return "";
        }
        &self.raw[self.open_len..self.raw.len() - self.close_len]
    }

    fn open_tag(&self) -> &str {
        &self.raw[..self.open_len.min(self.raw.len())]
    }

    fn close_tag(&self) -> &str {
        if self.close_len == 0 || self.close_len > self.raw.len() {
            return "";
        }
        &self.raw[self.raw.len() - self.close_len..]
    }

    pub fn is_blank_text(&self) -> bool {
        self.name.is_none() && self.raw.trim().is_empty()
    }

    fn is_container(&self) -> bool {
        self.name
            .as_deref()
            .map(|n| CONTAINER_TAGS.contains(&n))
            .unwrap_or(false)
    }
}

/// Index of the `>` that closes the tag opening at `start` (quotes inside attributes are honoured).
fn find_tag_end(b: &[u8], start: usize) -> Option<usize> {
    let mut i = start + 1;
    let mut quote = 0u8;
    while i < b.len() {
        let c = b[i];
        if quote != 0 {
            if c == quote {
                quote = 0;
            }
        } else if c == b'"' || c == b'\'' {
            quote = c;
        } else if c == b'>' {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn is_name_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'-' || c == b':' || c == b'_'
}

/// Find the end of the element that opened just before `from`: returns `(close_tag_start, close_tag_end)`.
/// `lower` is the ASCII-lower-cased copy of the markup (same byte offsets).
fn find_matching_close(lower: &str, from: usize, name: &str) -> Option<(usize, usize)> {
    let b = lower.as_bytes();
    let close_pat = format!("</{name}");
    let open_pat = format!("<{name}");
    if name == "script" || name == "style" {
        let pos = lower[from..].find(&close_pat)? + from;
        let end = find_tag_end(b, pos)?;
        return Some((pos, end + 1));
    }
    let mut depth = 1usize;
    let mut i = from;
    while i < b.len() {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        if lower[i..].starts_with("<!--") {
            match lower[i + 4..].find("-->") {
                Some(p) => {
                    i = i + 4 + p + 3;
                    continue;
                }
                None => return None,
            }
        }
        if lower[i..].starts_with(&close_pat) {
            let after = i + close_pat.len();
            if after >= b.len() || !is_name_byte(b[after]) {
                let end = find_tag_end(b, i)?;
                depth -= 1;
                if depth == 0 {
                    return Some((i, end + 1));
                }
                i = end + 1;
                continue;
            }
        } else if lower[i..].starts_with(&open_pat) {
            let after = i + open_pat.len();
            if after < b.len() && !is_name_byte(b[after]) {
                if let Some(end) = find_tag_end(b, i) {
                    if b[end - 1] != b'/' {
                        depth += 1;
                    }
                    i = end + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    None
}

/// Parse an HTML fragment into top-level nodes. Never fails: anything unrecognised is kept as text.
pub fn parse_nodes(html: &str) -> Vec<HtmlNode> {
    let b = html.as_bytes();
    let lower = html.to_ascii_lowercase();
    let mut out: Vec<HtmlNode> = Vec::new();
    let mut text_start = 0usize;
    let mut i = 0usize;

    while i < b.len() {
        if b[i] != b'<' || i + 1 >= b.len() {
            i += 1;
            continue;
        }
        let n = b[i + 1];
        if html[i..].starts_with("<!--") {
            let end = match html[i + 4..].find("-->") {
                Some(p) => i + 4 + p + 3,
                None => html.len(),
            };
            if text_start < i {
                out.push(HtmlNode::text(&html[text_start..i]));
            }
            out.push(HtmlNode::text(&html[i..end]));
            i = end;
            text_start = i;
            continue;
        }
        if n == b'!' || n == b'?' {
            let end = match find_tag_end(b, i) {
                Some(e) => e + 1,
                None => {
                    i += 1;
                    continue;
                }
            };
            if text_start < i {
                out.push(HtmlNode::text(&html[text_start..i]));
            }
            out.push(HtmlNode::text(&html[i..end]));
            i = end;
            text_start = i;
            continue;
        }
        if !n.is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let tag_end = match find_tag_end(b, i) {
            Some(e) => e,
            None => {
                i += 1;
                continue;
            }
        };
        let name_len = b[i + 1..]
            .iter()
            .take_while(|c| is_name_byte(**c))
            .count();
        let name = lower[i + 1..i + 1 + name_len].to_string();
        if text_start < i {
            out.push(HtmlNode::text(&html[text_start..i]));
        }
        let self_closing = b[tag_end - 1] == b'/';
        if self_closing || VOID_TAGS.contains(&name.as_str()) {
            out.push(HtmlNode {
                raw: html[i..=tag_end].to_string(),
                name: Some(name),
                open_len: tag_end + 1 - i,
                close_len: 0,
            });
            i = tag_end + 1;
        } else if let Some((close_start, close_end)) = find_matching_close(&lower, tag_end + 1, &name)
        {
            out.push(HtmlNode {
                raw: html[i..close_end].to_string(),
                name: Some(name),
                open_len: tag_end + 1 - i,
                close_len: close_end - close_start,
            });
            i = close_end;
        } else {
            // Never closed: keep the opening tag as a unit of its own.
            out.push(HtmlNode {
                raw: html[i..=tag_end].to_string(),
                name: Some(name),
                open_len: tag_end + 1 - i,
                close_len: 0,
            });
            i = tag_end + 1;
        }
        text_start = i;
    }
    if text_start < html.len() {
        out.push(HtmlNode::text(&html[text_start..]));
    }
    out
}

fn non_blank(nodes: Vec<HtmlNode>) -> Vec<HtmlNode> {
    nodes.into_iter().filter(|n| !n.is_blank_text()).collect()
}

/// Text of `raw` with every tag and comment removed (entities are left as written).
pub fn strip_tags(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for node in parse_flat(raw) {
        out.push_str(&node);
    }
    out
}

/// Flat text pieces of a fragment: recurses through elements, dropping their tags and comments.
fn parse_flat(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for node in parse_nodes(raw) {
        match node.name {
            None => {
                if !(node.raw.starts_with("<!") || node.raw.starts_with("<?")) {
                    out.push(node.raw);
                }
            }
            Some(ref name) => {
                if name == "script" || name == "style" {
                    continue;
                }
                if node.close_len > 0 {
                    out.extend(parse_flat(node.inner()));
                }
            }
        }
    }
    out
}

/// The visible top-level nodes of a chapter body (wrapper `div`/`section` elements that hold the
/// whole chapter are unwrapped, as Glossarion's splitter does). Used for the previous-chunk context.
pub fn top_level_nodes(html: &str) -> Vec<HtmlNode> {
    let mut nodes = non_blank(parse_nodes(html));
    let mut guard = 0;
    while guard < 8 && nodes.len() == 1 && nodes[0].is_container() {
        let inner = non_blank(parse_nodes(nodes[0].inner()));
        if inner.is_empty() {
            break;
        }
        nodes = inner;
        guard += 1;
    }
    nodes
}

fn is_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '…')
}

/// Split text after each western or CJK sentence terminator; trailing whitespace stays with the sentence.
fn split_sentences(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        cur.push(c);
        if is_terminator(c) {
            while let Some(&n) = chars.peek() {
                if n.is_whitespace() {
                    cur.push(n);
                    chars.next();
                } else {
                    break;
                }
            }
            parts.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

/// `ChapterSplitter._split_text_into_chunks`: pack sentences into chunks under ~80% of `max_tokens`;
/// a sentence that alone exceeds the budget is halved by character midpoint until it fits.
pub fn split_text_into_chunks(text: &str, max_tokens: usize) -> Vec<String> {
    let budget = ((max_tokens * 8) / 10).max(1);

    fn slice(seg: &str, budget: usize, out: &mut Vec<String>) {
        let n = seg.chars().count();
        if n < 2 || count_tokens(seg) <= budget {
            out.push(seg.to_string());
            return;
        }
        let mid = n / 2;
        let left: String = seg.chars().take(mid).collect();
        let right: String = seg.chars().skip(mid).collect();
        slice(&left, budget, out);
        slice(&right, budget, out);
    }

    let mut sized: Vec<String> = Vec::new();
    for part in split_sentences(text) {
        slice(&part, budget, &mut sized);
    }
    if sized.is_empty() {
        sized.push(text.to_string());
    }

    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_tok = 0usize;
    for seg in sized {
        let t = count_tokens(&seg);
        if !cur.is_empty() && cur_tok + t > budget {
            chunks.push(std::mem::take(&mut cur));
            cur_tok = 0;
        }
        cur.push_str(&seg);
        cur_tok += t;
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

/// `ChapterSplitter._split_large_element`: split one oversized element without breaking its tags.
fn split_large_element(node: &HtmlNode, max_tokens: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let name = node.name.clone().unwrap_or_default();
    if name == "p" || node.close_len == 0 {
        let text = strip_tags(&node.raw);
        for piece in split_text_into_chunks(&text, max_tokens) {
            chunks.push(format!("<p>{piece}</p>"));
        }
        return chunks;
    }

    let open = node.open_tag().to_string();
    let close = node.close_tag().to_string();
    let limit = (max_tokens * 8) / 10;
    let mut current: Vec<String> = Vec::new();
    let mut current_tokens = 0usize;

    let flush = |current: &mut Vec<String>, chunks: &mut Vec<String>| {
        if current.is_empty() {
            return;
        }
        chunks.push(format!("{open}{}{close}", current.concat()));
        current.clear();
    };

    for child in parse_nodes(node.inner()) {
        let child_tokens = count_tokens(&child.raw);
        if child_tokens > limit {
            flush(&mut current, &mut chunks);
            current_tokens = 0;
            if child.name.is_some() && child.close_len > 0 {
                chunks.extend(split_large_element(&child, max_tokens));
            } else {
                let text = strip_tags(&child.raw);
                for piece in split_text_into_chunks(&text, max_tokens) {
                    chunks.push(format!("<p>{piece}</p>"));
                }
            }
            continue;
        }
        if current_tokens + child_tokens > limit && !current.is_empty() {
            flush(&mut current, &mut chunks);
            current.push(child.raw);
            current_tokens = child_tokens;
        } else {
            current.push(child.raw);
            current_tokens += child_tokens;
        }
    }
    flush(&mut current, &mut chunks);
    chunks
}

/// Pieces of one over-long line of plain text (line mode), kept inside the budget.
fn split_oversized_line(line: &str, max_tokens: usize) -> Vec<String> {
    if !line.contains('<') {
        return split_text_into_chunks(line, max_tokens);
    }
    let nodes = non_blank(parse_nodes(line));
    if nodes.len() == 1 && nodes[0].name.is_some() {
        let pieces = split_large_element(&nodes[0], max_tokens);
        if pieces.len() > 1 {
            return pieces;
        }
    }
    let text = strip_tags(line);
    split_text_into_chunks(&text, max_tokens)
        .into_iter()
        .map(|p| format!("<p>{p}</p>"))
        .collect()
}

/// Options for [`split_html_chunks_with`].
#[derive(Debug, Clone, Default)]
pub struct SplitOptions {
    /// `break_split_count`: also cap every chunk at this many elements (or lines).
    pub max_elements: Option<usize>,
}

/// Split chapter HTML/text into balanced chunks. Same token budget semantics as Glossarion.
pub fn split_html_chunks(content: &str, max_tokens: usize) -> Vec<String> {
    split_html_chunks_with(content, max_tokens, &SplitOptions::default())
}

/// `ChapterSplitter.split_chapter`.
pub fn split_html_chunks_with(
    content: &str,
    max_tokens: usize,
    opts: &SplitOptions,
) -> Vec<String> {
    let inner = crate::postprocess::extract_body_inner(content);
    let max_elements = opts.max_elements.filter(|n| *n > 0);
    let total_tokens = count_tokens(&inner);
    if max_tokens == 0 || (total_tokens <= max_tokens && max_elements.is_none()) {
        return vec![inner];
    }

    let nodes = top_level_nodes(&inner);
    let has_tags = nodes.iter().any(|n| n.name.is_some());
    if !has_tags || nodes.len() <= 1 {
        return split_by_lines(&inner, max_tokens, max_elements);
    }

    // Collect split units; a container that alone exceeds the budget is flattened into its children.
    let mut units: Vec<(String, usize, Option<HtmlNode>)> = Vec::new();
    for node in &nodes {
        collect_unit(node, 0, max_tokens, &mut units);
    }
    if units.is_empty() {
        return vec![inner];
    }

    let total_unit_tokens: usize = units.iter().map(|u| u.1).sum();
    let mut num_chunks = match max_elements {
        Some(m) => units.len().div_ceil(m),
        None => total_unit_tokens.div_ceil(max_tokens),
    };
    num_chunks = num_chunks.max(1);
    if num_chunks == 1 {
        return vec![inner];
    }

    let target = total_unit_tokens as f64 / num_chunks as f64;
    let mut chunks: Vec<String> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut current_tokens = 0usize;
    let n_units = units.len();

    for (i, (html, tokens, node)) in units.into_iter().enumerate() {
        if tokens > max_tokens {
            if !current.is_empty() {
                chunks.push(current.join("\n"));
                current.clear();
                current_tokens = 0;
            }
            let subs: Vec<String> = match node {
                Some(ref n) if n.name.is_some() => split_large_element(n, max_tokens)
                    .into_iter()
                    .filter(|s| !s.trim().is_empty())
                    .collect(),
                _ => split_oversized_line(&html, max_tokens),
            };
            if subs.len() > 1 {
                chunks.extend(subs);
            } else {
                chunks.push(html);
            }
            continue;
        }

        current.push(html);
        current_tokens += tokens;

        let is_last = i == n_units - 1;
        let chunks_remaining = num_chunks.saturating_sub(chunks.len());
        let units_remaining = n_units - i - 1;
        let mut should_split = false;
        if (current_tokens as f64) >= target
            && chunks_remaining > 1
            && units_remaining >= chunks_remaining - 1
        {
            should_split = true;
        }
        if current_tokens > max_tokens {
            should_split = true;
        }
        if let Some(m) = max_elements {
            if current.len() >= m {
                should_split = true;
            }
        }
        if is_last {
            should_split = true;
        }
        if should_split {
            chunks.push(current.join("\n"));
            current.clear();
            current_tokens = 0;
        }
    }
    if !current.is_empty() {
        chunks.push(current.join("\n"));
    }
    if chunks.is_empty() {
        chunks.push(inner);
    }
    chunks
}

fn collect_unit(
    node: &HtmlNode,
    depth: usize,
    max_tokens: usize,
    out: &mut Vec<(String, usize, Option<HtmlNode>)>,
) {
    if node.is_blank_text() {
        return;
    }
    let tokens = count_tokens(&node.raw);
    if node.name.is_some() && tokens > max_tokens && depth < 8 && node.is_container() {
        let children = non_blank(parse_nodes(node.inner()));
        if !children.is_empty() {
            for child in &children {
                collect_unit(child, depth + 1, max_tokens, out);
            }
            return;
        }
    }
    out.push((node.raw.clone(), tokens, Some(node.clone())));
}

/// Plain-text mode: balanced split by line count or token budget (`split_chapter`'s line branch).
pub(crate) fn split_by_lines(text: &str, max_tokens: usize, max_elements: Option<usize>) -> Vec<String> {
    // A line that alone exceeds the budget is cut into pieces first (never inside a tag).
    let mut lines: Vec<String> = Vec::new();
    for line in text.split('\n') {
        if count_tokens(line) > max_tokens {
            lines.extend(split_oversized_line(line, max_tokens));
        } else {
            lines.push(line.to_string());
        }
    }
    let line_tokens: Vec<usize> = lines.iter().map(|l| count_tokens(l)).collect();
    let total = line_tokens.iter().sum::<usize>().max(1);
    let num_chunks = match max_elements {
        Some(m) => lines.len().div_ceil(m),
        None => total.div_ceil(max_tokens),
    }
    .max(1);
    if num_chunks == 1 {
        return vec![text.to_string()];
    }

    let target = total as f64 / num_chunks as f64;
    let n = lines.len();
    let mut chunks: Vec<String> = Vec::new();
    let mut chunk_start = 0usize;
    let mut current_tokens = 0usize;
    for i in 0..n {
        current_tokens += line_tokens[i];
        let is_last = i == n - 1;
        let chunks_remaining = num_chunks.saturating_sub(chunks.len());
        let lines_remaining = n - i - 1;
        let by_count = max_elements
            .map(|m| i + 1 - chunk_start >= m)
            .unwrap_or(false);
        let should_split = if (current_tokens as f64) >= target && chunks_remaining > 1 {
            lines_remaining >= chunks_remaining - 1 || by_count
        } else if current_tokens > max_tokens || by_count {
            true
        } else {
            is_last
        };
        if should_split {
            chunks.push(lines[chunk_start..=i].join("\n"));
            chunk_start = i + 1;
            current_tokens = 0;
        }
    }
    if chunk_start < n {
        chunks.push(lines[chunk_start..].join("\n"));
    }
    if chunks.is_empty() {
        chunks.push(text.to_string());
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags_balanced(html: &str) -> bool {
        // Every opening `<p>`/`<div>` has a matching close, and no `<` or `>` is cut off.
        let opens = html.matches("<p>").count() + html.matches("<p ").count();
        let closes = html.matches("</p>").count();
        let lt = html.matches('<').count();
        let gt = html.matches('>').count();
        opens == closes && lt == gt
    }

    #[test]
    fn counts_cjk_and_english_tokens_and_strips_base64() {
        let en = count_tokens("Hello world, this is a test.");
        let zh = count_tokens("你好，世界。这是一个测试章节。");
        assert!(en > 4 && en < 20);
        assert!(zh > 4 && zh < 30);

        let huge_b64 = format!(
            "<img src=\"data:image/png;base64,{}\"/>",
            "A".repeat(20_000)
        );
        assert!(
            count_tokens(&huge_b64) < 50,
            "base64 data URI must not explode token count"
        );
    }

    #[test]
    fn parses_nodes_losslessly() {
        let html = "<h1 class=\"a\">T</h1>\ntext <b>bold</b><br/><!-- c --><p>one <p>two</p></p>tail";
        let nodes = parse_nodes(html);
        let joined: String = nodes.iter().map(|n| n.raw.as_str()).collect();
        assert_eq!(joined, html);
        assert_eq!(nodes[0].name.as_deref(), Some("h1"));
        assert_eq!(nodes[0].inner(), "T");
    }

    #[test]
    fn splits_paragraph_chapters_on_element_boundaries() {
        let mut html = String::new();
        for i in 0..40 {
            html.push_str(&format!(
                "<p>Paragraph number {i} has a fair amount of words in it so that tokens add up quickly.</p>\n"
            ));
        }
        let chunks = split_html_chunks(&html, 120);
        assert!(chunks.len() >= 3, "got {} chunks", chunks.len());
        for c in &chunks {
            assert!(tags_balanced(c), "unbalanced chunk: {c}");
            assert!(c.trim_start().starts_with("<p>"));
            assert!(c.trim_end().ends_with("</p>"));
        }
        let rejoined = chunks.join("\n");
        assert_eq!(rejoined.matches("</p>").count(), 40);
    }

    #[test]
    fn descends_into_a_wrapper_div_that_holds_the_chapter() {
        let mut inner = String::new();
        for i in 0..30 {
            inner.push_str(&format!("<p class=\"line\">Line {i} of the scraped chapter text goes here.</p>"));
        }
        let html = format!("<h1>Title</h1><div id=\"linewrap\">{inner}</div>");
        let chunks = split_html_chunks(&html, 100);
        assert!(chunks.len() >= 3);
        for c in &chunks {
            assert!(tags_balanced(c), "unbalanced chunk: {c}");
        }
        assert!(chunks[0].contains("<h1>Title</h1>"));
    }

    #[test]
    fn splits_one_oversized_paragraph_inside_its_own_tag() {
        let giant = format!("<p>{}</p><p>short</p>", "这是一句非常长的话。".repeat(60));
        let chunks = split_html_chunks(&giant, 80);
        assert!(chunks.len() >= 3);
        for c in &chunks {
            assert!(tags_balanced(c), "unbalanced chunk: {c}");
        }
    }

    #[test]
    fn splits_br_only_and_oversized_plain_text_cleanly() {
        let br_html = "First line with plenty of text.\nSecond line with plenty of text.\nThird line with plenty of text.";
        let chunks = split_html_chunks(br_html, 8);
        assert!(chunks.len() >= 2);

        let giant = "这是一句非常长的话。".repeat(25);
        let giant_chunks = split_html_chunks(&giant, 40);
        assert!(giant_chunks.len() >= 3);
        assert_eq!(giant_chunks.concat().replace('\n', ""), giant);
    }

    #[test]
    fn break_split_count_caps_elements_per_chunk() {
        let html = "<p>a</p><p>b</p><p>c</p><p>d</p><p>e</p>";
        let opts = SplitOptions {
            max_elements: Some(2),
        };
        let chunks = split_html_chunks_with(html, 10_000, &opts);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], "<p>a</p>\n<p>b</p>");
    }

    #[test]
    fn small_chapters_are_returned_whole() {
        let chunks = split_html_chunks("<p>short</p>", 1000);
        assert_eq!(chunks, vec!["<p>short</p>".to_string()]);
    }
}
