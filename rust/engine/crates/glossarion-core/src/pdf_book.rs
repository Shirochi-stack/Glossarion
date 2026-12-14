//! PDF files as books (port of the text path of `src/pdf_extractor.py`): the text of every page is
//! extracted, and pages are grouped into chapters by the PDF's bookmarks (outline) or kept one per page.

use anyhow::{anyhow, bail, Result};
use lopdf::{Dictionary, Document, Object, ObjectId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutlineEntry {
    pub level: u32,
    pub title: String,
    /// 1-based page number.
    pub page: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfSection {
    pub title: String,
    pub level: u32,
    pub start_page: usize,
    pub end_page: usize,
}

pub struct PdfBook {
    /// Text of every page (index 0 = page 1).
    pub pages: Vec<String>,
    pub outline: Vec<OutlineEntry>,
}

/// One chapter of the imported book.
pub struct PdfChapterHtml {
    pub title: String,
    pub html: String,
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    (0x2E80..=0xA4CF).contains(&cp) || (0xF900..=0xFAFF).contains(&cp) || (0xFF00..=0xFFEF).contains(&cp)
}

/// Join the lines of one paragraph: a space between words, nothing between CJK characters, and a
/// hyphen at the end of a line is dropped when a lowercase letter follows.
fn join_lines(lines: &[&str]) -> String {
    let mut out = String::new();
    for line in lines {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if out.is_empty() {
            out.push_str(l);
            continue;
        }
        let prev = out.chars().last().unwrap();
        let next = l.chars().next().unwrap();
        if prev == '-' && next.is_lowercase() && out.chars().rev().nth(1).map(|c| c.is_alphabetic()).unwrap_or(false) {
            out.pop();
        } else if !(is_cjk(prev) && is_cjk(next)) {
            out.push(' ');
        }
        out.push_str(l);
    }
    out
}

/// Page text to paragraphs: blank lines separate paragraphs; a line that ends a sentence and is clearly
/// shorter than the page's longest line ends its paragraph too.
pub fn page_paragraphs(text: &str) -> Vec<String> {
    let norm = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut paragraphs: Vec<String> = Vec::new();
    for block in norm.split("\n\n") {
        let lines: Vec<&str> = block.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.is_empty() {
            continue;
        }
        let longest = lines.iter().map(|l| l.trim().chars().count()).max().unwrap_or(0);
        let mut group: Vec<&str> = Vec::new();
        for (i, l) in lines.iter().enumerate() {
            group.push(l);
            let t = l.trim();
            let ends_sentence = t
                .chars()
                .last()
                .map(|c| matches!(c, '.' | '!' | '?' | '\u{3002}' | '\u{FF01}' | '\u{FF1F}' | '"' | '\u{201D}' | '\u{300D}' | '\u{300F}' | '\u{2026}'))
                .unwrap_or(false);
            let short = t.chars().count() * 10 < longest * 8;
            if i + 1 == lines.len() || (ends_sentence && short) {
                let p = join_lines(&group);
                if !p.is_empty() {
                    paragraphs.push(p);
                }
                group.clear();
            }
        }
    }
    paragraphs
}

/// Port of `build_pdf_toc_section_plan`: non-overlapping page ranges from the outline entries. Several
/// bookmarks on one page keep the deepest one; pages before the first bookmark become "Front Matter".
pub fn build_section_plan(entries: &[OutlineEntry], total_pages: usize) -> Vec<PdfSection> {
    if total_pages == 0 || entries.is_empty() {
        return Vec::new();
    }
    let mut by_page: BTreeMap<usize, PdfSection> = BTreeMap::new();
    for e in entries {
        let title = e.title.split_whitespace().collect::<Vec<_>>().join(" ");
        if title.is_empty() || e.page < 1 || e.page > total_pages {
            continue;
        }
        let level = e.level.max(1);
        let replace = by_page.get(&e.page).map(|x| level > x.level).unwrap_or(true);
        if replace {
            by_page.insert(
                e.page,
                PdfSection {
                    title,
                    level,
                    start_page: e.page,
                    end_page: e.page,
                },
            );
        }
    }
    let ordered: Vec<PdfSection> = by_page.into_values().collect();
    if ordered.is_empty() {
        return Vec::new();
    }
    let mut plan = Vec::new();
    if ordered[0].start_page > 1 {
        plan.push(PdfSection {
            title: "Front Matter".into(),
            level: 0,
            start_page: 1,
            end_page: ordered[0].start_page - 1,
        });
    }
    for (i, s) in ordered.iter().enumerate() {
        let end = ordered
            .get(i + 1)
            .map(|n| n.start_page - 1)
            .unwrap_or(total_pages);
        if end < s.start_page {
            continue;
        }
        plan.push(PdfSection {
            end_page: end,
            ..s.clone()
        });
    }
    plan
}

/// Chapters of the book: bookmark sections when `use_toc_sections` and the PDF has an outline,
/// otherwise one chapter per page. Pages without text are left out.
pub fn book_to_chapters(book: &PdfBook, use_toc_sections: bool) -> Vec<PdfChapterHtml> {
    let total = book.pages.len();
    let mut plan = if use_toc_sections {
        build_section_plan(&book.outline, total)
    } else {
        Vec::new()
    };
    if plan.is_empty() {
        plan = (1..=total)
            .map(|n| PdfSection {
                title: format!("Page {n}"),
                level: 1,
                start_page: n,
                end_page: n,
            })
            .collect();
    }
    let mut out = Vec::new();
    for s in plan {
        let mut html = format!("<h1>{}</h1>\n", html_escape(&s.title));
        let mut any = false;
        for n in s.start_page..=s.end_page.min(total) {
            for p in page_paragraphs(&book.pages[n - 1]) {
                any = true;
                html.push_str("<p>");
                html.push_str(&html_escape(&p));
                html.push_str("</p>\n");
            }
        }
        if any {
            out.push(PdfChapterHtml {
                title: s.title,
                html,
            });
        }
    }
    out
}

fn decode_pdf_string(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xFE, 0xFF]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else if bytes.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        String::from_utf8_lossy(&bytes[3..]).into_owned()
    } else {
        bytes.iter().map(|&b| b as char).collect()
    }
}

fn deref<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Object> {
    doc.dereference(obj).ok().map(|(_, o)| o)
}

fn dict_of<'a>(doc: &'a Document, obj: &'a Object) -> Option<&'a Dictionary> {
    deref(doc, obj)?.as_dict().ok()
}

/// The page a destination (array, name or string) points to.
fn dest_page(
    doc: &Document,
    dest: &Object,
    page_of: &HashMap<ObjectId, usize>,
    named: &HashMap<Vec<u8>, Object>,
    depth: usize,
) -> Option<usize> {
    if depth > 4 {
        return None;
    }
    let target = deref(doc, dest)?;
    match target {
        Object::Array(a) => {
            let first = a.first()?;
            if let Ok(id) = first.as_reference() {
                return page_of.get(&id).copied();
            }
            // some writers give a 0-based page index
            if let Object::Integer(n) = first {
                return usize::try_from(*n).ok().map(|n| n + 1);
            }
            None
        }
        Object::Name(n) => dest_page(doc, named.get(n)?, page_of, named, depth + 1),
        Object::String(s, _) => dest_page(doc, named.get(s)?, page_of, named, depth + 1),
        Object::Dictionary(d) => dest_page(doc, d.get(b"D").ok()?, page_of, named, depth + 1),
        _ => None,
    }
}

fn collect_name_tree(doc: &Document, node: &Object, out: &mut HashMap<Vec<u8>, Object>, depth: usize) {
    if depth > 8 || out.len() > 20000 {
        return;
    }
    let Some(d) = dict_of(doc, node) else { return };
    if let Ok(names) = d.get(b"Names").and_then(|o| o.as_array()) {
        for pair in names.chunks(2) {
            if let [k, v] = pair {
                if let Ok(key) = k.as_str() {
                    out.insert(key.to_vec(), v.clone());
                }
            }
        }
    }
    if let Ok(Object::Array(kids)) = d.get(b"Kids") {
        for k in kids {
            collect_name_tree(doc, k, out, depth + 1);
        }
    }
}

fn read_outline(doc: &Document) -> Vec<OutlineEntry> {
    let page_of: HashMap<ObjectId, usize> = doc
        .get_pages()
        .into_iter()
        .map(|(n, id)| (id, n as usize))
        .collect();
    let Ok(root_ref) = doc.trailer.get(b"Root") else {
        return Vec::new();
    };
    let Some(catalog) = dict_of(doc, root_ref) else {
        return Vec::new();
    };
    let mut named: HashMap<Vec<u8>, Object> = HashMap::new();
    if let Ok(dests) = catalog.get(b"Dests") {
        if let Some(d) = dict_of(doc, dests) {
            for (k, v) in d.iter() {
                named.insert(k.to_vec(), v.clone());
            }
        }
    }
    if let Ok(names) = catalog.get(b"Names") {
        if let Some(nd) = dict_of(doc, names) {
            if let Ok(tree) = nd.get(b"Dests") {
                collect_name_tree(doc, tree, &mut named, 0);
            }
        }
    }
    let Ok(outlines) = catalog.get(b"Outlines") else {
        return Vec::new();
    };
    let Some(outline_dict) = dict_of(doc, outlines) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut visited: HashSet<ObjectId> = HashSet::new();
    // iterative walk: (item object, level)
    let mut stack: Vec<(Object, u32)> = Vec::new();
    if let Ok(first) = outline_dict.get(b"First") {
        stack.push((first.clone(), 1));
    }
    // a work list in document order: push siblings after children by using a manual order
    while let Some((item_obj, level)) = stack.pop() {
        let mut current = item_obj;
        let mut guard = 0usize;
        // walk the siblings of this level
        let mut siblings: Vec<(Object, u32)> = Vec::new();
        loop {
            guard += 1;
            if guard > 5000 || out.len() > 5000 {
                break;
            }
            if let Ok(id) = current.as_reference() {
                if !visited.insert(id) {
                    break;
                }
            }
            let Some(d) = dict_of(doc, &current) else { break };
            let title = d
                .get(b"Title")
                .ok()
                .and_then(|t| deref(doc, t))
                .and_then(|t| t.as_str().ok())
                .map(decode_pdf_string)
                .unwrap_or_default();
            let dest = d.get(b"Dest").ok().cloned().or_else(|| {
                d.get(b"A")
                    .ok()
                    .and_then(|a| dict_of(doc, a))
                    .and_then(|a| a.get(b"D").ok().cloned())
            });
            let page = dest.and_then(|dst| dest_page(doc, &dst, &page_of, &named, 0));
            if let Some(page) = page {
                out.push((out.len(), level, title, page));
            }
            if let Ok(child) = d.get(b"First") {
                siblings.push((child.clone(), level + 1));
            }
            let next = d.get(b"Next").ok().cloned();
            match next {
                Some(n) => current = n,
                None => break,
            }
        }
        // children found while walking are handled after (their relative order is by page anyway)
        for s in siblings.into_iter().rev() {
            stack.push(s);
        }
    }
    out.sort_by_key(|(i, _, _, p)| (*p, *i));
    out.into_iter()
        .map(|(_, level, title, page)| OutlineEntry { level, title, page })
        .collect()
}

/// Run one step of the PDF parsers and turn a panic inside it into an error.
///
/// pdf-extract (and, more rarely, lopdf) panic on malformed files instead of returning an error. This
/// only helps where panics unwind (tests, the standalone engine): the desktop app's release profile
/// aborts on a panic (smaller binary), so there the parsers run in a worker process instead
/// ([`read_pdf`], [`run_pdf_worker_if_requested`]) and a panic only ends that process.
fn guarded<T>(what: &str, f: impl FnOnce() -> T) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|payload| {
        let detail = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "internal error".into());
        anyhow!("{what} failed on this file ({detail})")
    })
}

fn extract_pages(bytes: &[u8], doc: Option<&Document>) -> Result<Vec<String>> {
    let first_error = match guarded("The PDF text extractor", || pdf_extract::extract_text_from_mem_by_pages(bytes)) {
        Ok(Ok(pages)) if pages.iter().any(|p| !p.trim().is_empty()) => return Ok(pages),
        Ok(Ok(_)) => None,
        Ok(Err(e)) => Some(e.to_string()),
        Err(e) => Some(e.to_string()),
    };
    // fall back to lopdf's own extraction
    let Some(doc) = doc else {
        match first_error {
            Some(e) => bail!("Could not extract text from the PDF: {e}"),
            None => bail!("Could not extract text from the PDF"),
        }
    };
    guarded("Reading the PDF pages", || {
        let numbers: Vec<u32> = doc.get_pages().keys().copied().collect();
        numbers.into_iter().map(|n| doc.extract_text(&[n]).unwrap_or_default()).collect::<Vec<String>>()
    })
}

fn read_pdf_bytes(bytes: &[u8]) -> Result<PdfBook> {
    let doc = guarded("Reading the PDF structure", || Document::load_mem(bytes)).ok().and_then(|r| r.ok());
    if let Some(d) = &doc {
        if d.is_encrypted() {
            bail!("The PDF is encrypted");
        }
    }
    let pages = extract_pages(bytes, doc.as_ref())?;
    // Bookmarks are optional: a broken outline only loses the chapter grouping.
    let outline = doc
        .as_ref()
        .map(|d| guarded("Reading the PDF bookmarks", || read_outline(d)).unwrap_or_default())
        .unwrap_or_default();
    Ok(PdfBook { pages, outline })
}

/// Stack of the thread that parses a PDF: pdf-extract and lopdf recurse into nested objects, and a
/// stack overflow aborts the process whatever the panic strategy.
const PDF_THREAD_STACK: usize = 64 * 1024 * 1024;

/// Parse PDF bytes on a thread with a large stack; panics become errors where they unwind.
fn read_on_thread(bytes: Vec<u8>) -> Result<PdfBook> {
    let worker = std::thread::Builder::new()
        .name("pdf-import".into())
        .stack_size(PDF_THREAD_STACK)
        .spawn(move || read_pdf_bytes(&bytes))?;
    worker
        .join()
        .map_err(|_| anyhow!("the PDF reader stopped unexpectedly"))
        .and_then(|r| r)
}

/// The argument that makes the app's own executable a one-shot PDF reader:
/// `<exe> --glossarion-pdf-worker <file>` prints the book as JSON on stdout and exits.
pub const PDF_WORKER_ARG: &str = "--glossarion-pdf-worker";

/// Set by [`run_pdf_worker_if_requested`]: PDF imports go through a worker process.
static USE_WORKER: AtomicBool = AtomicBool::new(false);

/// Call first thing in `main` of a binary whose panics abort (the desktop app; also used by the
/// standalone engine). Started as a PDF worker, it reads the file, prints the result and exits the
/// process; otherwise it turns on worker imports for this process and returns.
///
/// Why: pdf-extract panics on malformed files, and with `panic = "abort"` (the desktop release
/// profile, which keeps the Windows exe about 11 MB smaller than unwinding) a panic cannot be caught.
/// In a worker the panic, or even a stack overflow, ends only the worker, and the import fails with
/// a message while the app keeps running.
pub fn run_pdf_worker_if_requested() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if args.len() == 3 && args[1] == PDF_WORKER_ARG {
        let path = PathBuf::from(&args[2]);
        let result = std::fs::read(&path).map_err(anyhow::Error::from).and_then(read_on_thread);
        let out = worker_output(result);
        let mut stdout = std::io::stdout().lock();
        let _ = stdout.write_all(out.as_bytes());
        let _ = stdout.flush();
        std::process::exit(0);
    }
    USE_WORKER.store(true, Ordering::SeqCst);
}

#[derive(Serialize, Deserialize)]
struct WorkerReply {
    #[serde(default)]
    pages: Vec<String>,
    #[serde(default)]
    outline: Vec<OutlineEntry>,
    #[serde(default)]
    error: Option<String>,
}

/// What a worker prints for a result.
fn worker_output(result: Result<PdfBook>) -> String {
    let reply = match result {
        Ok(book) => WorkerReply { pages: book.pages, outline: book.outline, error: None },
        Err(e) => WorkerReply { pages: Vec::new(), outline: Vec::new(), error: Some(e.to_string()) },
    };
    serde_json::to_string(&reply).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"))
}

/// The book from a worker's exit status and stdout.
fn parse_worker_reply(success: bool, status: &str, stdout: &[u8]) -> Result<PdfBook> {
    if !success {
        bail!("the PDF reader stopped on this file ({status})");
    }
    let reply: WorkerReply =
        serde_json::from_slice(stdout).map_err(|e| anyhow!("the PDF reader returned no result ({e})"))?;
    if let Some(e) = reply.error {
        bail!("{e}");
    }
    Ok(PdfBook { pages: reply.pages, outline: reply.outline })
}

fn read_in_worker(path: &Path) -> Result<PdfBook> {
    let exe = std::env::current_exe()?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg(PDF_WORKER_ARG)
        .arg(path)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let out = cmd.output().map_err(|e| anyhow!("the PDF reader could not start ({e})"))?;
    if !out.status.success() {
        let tail = String::from_utf8_lossy(&out.stderr);
        let last = tail.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
        tracing::warn!("PDF worker for {} exited with {}: {last}", path.display(), out.status);
    }
    parse_worker_reply(out.status.success(), &out.status.to_string(), &out.stdout)
}

/// Read the text and the bookmarks of a PDF file. A malformed file returns an error and never takes
/// the app down: in the desktop app the parsers run in a worker process (see
/// [`run_pdf_worker_if_requested`]); elsewhere on their own thread, where their panics become errors.
pub fn read_pdf(path: &Path) -> Result<PdfBook> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let result = if USE_WORKER.load(Ordering::SeqCst) {
        read_in_worker(path)
    } else {
        std::fs::read(path).map_err(anyhow::Error::from).and_then(read_on_thread)
    };
    result.map_err(|e| anyhow!("Could not import {name}: {e}. The file may be damaged or not a text PDF."))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(level: u32, title: &str, page: usize) -> OutlineEntry {
        OutlineEntry {
            level,
            title: title.into(),
            page,
        }
    }

    #[test]
    fn section_plan_matches_python() {
        let plan = build_section_plan(
            &[e(1, "Part", 3), e(2, "Chapter 1", 3), e(2, "Chapter 2", 6), e(1, "Out of range", 99)],
            9,
        );
        assert_eq!(plan.len(), 3);
        assert_eq!(plan[0].title, "Front Matter");
        assert_eq!((plan[0].start_page, plan[0].end_page), (1, 2));
        assert_eq!(plan[1].title, "Chapter 1");
        assert_eq!((plan[1].start_page, plan[1].end_page), (3, 5));
        assert_eq!((plan[2].start_page, plan[2].end_page), (6, 9));
    }

    #[test]
    fn paragraphs_join_lines() {
        let p = page_paragraphs("The quick brown fox jumps over the lazy-\ndog and keeps running far away.\nShort end.\n\nNext block\nof text");
        assert_eq!(p[0], "The quick brown fox jumps over the lazydog and keeps running far away.");
        assert_eq!(p[1], "Short end.");
        assert_eq!(p[2], "Next block of text");
    }

    #[test]
    fn a_panic_in_a_parser_step_becomes_an_error() {
        let err = guarded("The PDF text extractor", || -> u32 { panic!("missing font F9") }).unwrap_err();
        assert!(err.to_string().contains("The PDF text extractor failed on this file (missing font F9)"), "{err}");
        assert_eq!(guarded("x", || 7).unwrap(), 7);
    }

    /// A one-page PDF whose text uses a font its page never defines (pdf-extract panics on such
    /// files instead of returning an error).
    fn pdf_with_an_undefined_font() -> Vec<u8> {
        use lopdf::content::{Content, Operation};
        use lopdf::{dictionary, Stream};
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let content = Content {
            operations: vec![
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F9".into(), 12.into()]),
                Operation::new("Td", vec![72.into(), 700.into()]),
                Operation::new("Tj", vec![Object::string_literal("Hello")]),
                Operation::new("ET", vec![]),
            ],
        };
        let content_id = doc.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Contents" => content_id,
            "Resources" => dictionary! {},
        });
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => vec![Object::Reference(page_id)],
                "Count" => 1,
                "MediaBox" => vec![Object::Integer(0), Object::Integer(0), Object::Integer(595), Object::Integer(842)],
            }),
        );
        let catalog_id = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog_id);
        let mut out = Vec::new();
        doc.save_to(&mut out).unwrap();
        out
    }

    #[test]
    fn a_malformed_pdf_fails_only_the_import() {
        let tmp = tempfile::tempdir().unwrap();
        // not a PDF behind the header, a PDF cut off half way, and an empty file: an error each
        let whole = pdf_with_an_undefined_font();
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("garbage.pdf", b"%PDF-1.7\n1 0 obj << /Type /Catalog /Pages 9 0 R >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF".to_vec()),
            ("cut.pdf", whole[..whole.len() / 3].to_vec()),
            ("empty.pdf", Vec::new()),
        ];
        for (name, bytes) in cases {
            let p = tmp.path().join(name);
            std::fs::write(&p, bytes).unwrap();
            let err = read_pdf(&p).err().unwrap_or_else(|| panic!("{name} imported"));
            let msg = err.to_string();
            assert!(msg.starts_with(&format!("Could not import {name}:")), "{msg}");
            assert!(msg.contains("damaged"), "{msg}");
        }
        // a structurally valid PDF that makes pdf-extract panic: the import returns (lopdf's text or
        // an error), the process keeps running
        let p = tmp.path().join("undefined-font.pdf");
        std::fs::write(&p, &whole).unwrap();
        match read_pdf(&p) {
            Ok(book) => assert_eq!(book.pages.len(), 1),
            Err(e) => assert!(e.to_string().starts_with("Could not import undefined-font.pdf:"), "{e}"),
        }
    }

    #[test]
    fn a_worker_reply_round_trips_and_a_dead_worker_is_an_error() {
        let book = PdfBook { pages: vec!["Hello".into(), "".into()], outline: vec![e(1, "Part", 2)] };
        let out = worker_output(Ok(book));
        let back = parse_worker_reply(true, "exit code: 0", out.as_bytes()).unwrap();
        assert_eq!(back.pages, vec!["Hello".to_string(), String::new()]);
        assert_eq!(back.outline, vec![e(1, "Part", 2)]);

        let out = worker_output(Err(anyhow!("The PDF is encrypted")));
        assert_eq!(parse_worker_reply(true, "exit code: 0", out.as_bytes()).err().unwrap().to_string(), "The PDF is encrypted");

        // a panic (abort) or a stack overflow in the worker: the import fails, nothing else
        let err = parse_worker_reply(false, "exit code: 0xc0000409", b"").err().unwrap().to_string();
        assert!(err.contains("the PDF reader stopped on this file (exit code: 0xc0000409)"), "{err}");
        assert!(parse_worker_reply(true, "exit code: 0", b"thread panicked").is_err());
    }

    /// `catch_unwind` cannot catch a panic where panics abort (the desktop release profile), so the
    /// desktop app and the standalone engine must start PDF imports in a worker process.
    #[test]
    fn aborting_binaries_read_pdfs_in_a_worker_process() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        for main in ["desktop/src-tauri/src/main.rs", "engine/crates/glossarion-server/src/main.rs"] {
            let text = std::fs::read_to_string(root.join(main)).unwrap();
            let hook = text.find("run_pdf_worker_if_requested()").unwrap_or_else(|| panic!("{main} does not start the PDF worker hook"));
            assert!(hook < text.find("tracing_subscriber::fmt()").unwrap_or(usize::MAX), "{main}: the hook must run before logging starts");
        }
        assert!(PDF_WORKER_ARG.starts_with("--"));
    }

    #[test]
    fn chapters_are_one_per_page_without_an_outline() {
        let book = PdfBook {
            pages: vec!["Hello there.".into(), "   ".into(), "Third page.".into()],
            outline: vec![],
        };
        let ch = book_to_chapters(&book, true);
        assert_eq!(ch.len(), 2);
        assert_eq!(ch[0].title, "Page 1");
        assert!(ch[1].html.contains("<p>Third page.</p>"));
    }
}
