//! PDF output: renders the chapters of an EPUB (or any list of XHTML chapters) into a PDF file.
//!
//! No system library is used. Text is set in the standard Times fonts (WinAnsi text) and, when the book
//! has characters outside WinAnsi, in a TrueType font found on the system (embedded whole). Headings,
//! paragraphs, lists, line breaks, JPEG images and 8-bit PNG images are drawn; the page layout follows the
//! `pdf_*` settings (page numbers and their alignment, table of contents, alignments, justification).

use anyhow::{bail, Result};
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
    Justify,
}

#[derive(Debug, Clone)]
pub struct PdfOptions {
    pub page_numbers: bool,
    /// `left`, `center` or `right`.
    pub page_number_alignment: String,
    pub generate_toc: bool,
    pub toc_page_numbers: bool,
    /// `source`, `left`, `center` or `right`.
    pub header_alignment: String,
    pub paragraph_alignment: String,
    /// `source`, `justify` or `none`.
    pub paragraph_justification: String,
    pub rtl: bool,
    pub author: String,
    pub font_size: f32,
    /// "Fast Rendering" (`pdf_fast_rendering`, `_pdf_worker.py`): with image compression on, every image
    /// goes in as JPEG at the compression quality (transparency flattened on white); otherwise, and with
    /// it off, images the writer cannot embed as they are (WebP...) go in as lossless PNG.
    pub fast_rendering: bool,
    /// "Enable Image Compression" (`enable_image_compression`).
    pub compress_images: bool,
    /// "Image Compression Quality" (`image_compression_quality`): the JPEG quality of Fast Rendering.
    pub jpeg_quality: u8,
    /// "Use Rapid Workspace Compiler" (`pdf_use_rapid_workspace_compiler`, `pdf_workspace_compiler.py`):
    /// the chapters are split into contiguous shards of about the same HTML size, laid out on parallel
    /// threads and merged in order; off, one batch after another.
    pub rapid_compiler: bool,
    /// "Render Batch Size" (`pdf_render_batch_size`): chapters laid out per batch by the standard
    /// (sequential) compiler.
    pub render_batch_size: usize,
    /// "Extraction Workers" (`pdf_extraction_workers`): shards the rapid compiler lays out at once.
    pub workers: usize,
}

/// `resolve_pdf_extraction_workers`: `auto` is half of the logical CPUs; a number is kept to the
/// CPUs there are.
pub fn resolve_pdf_workers(raw: &str, cpus: usize) -> usize {
    let cpus = cpus.max(1);
    let automatic = (cpus / 2).max(1);
    let requested = match raw.trim().to_ascii_lowercase().as_str() {
        "" | "auto" | "automatic" | "default" | "0" => automatic,
        s => s.parse::<usize>().unwrap_or(automatic),
    };
    requested.clamp(1, cpus)
}

fn cpu_count() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// `build_balanced_bookmark_render_jobs`: contiguous ranges of chapters, one per worker (at most one
/// per chapter), each ending where the running HTML size is nearest its share of the total.
pub fn balanced_jobs(lengths: &[usize], workers: usize) -> Vec<std::ops::Range<usize>> {
    let n = lengths.len();
    if n == 0 {
        return Vec::new();
    }
    let jobs = workers.max(1).min(n);
    if jobs == 1 {
        return vec![0..n];
    }
    let mut prefix = vec![0usize; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + lengths[i].max(1);
    }
    let total = prefix[n];
    let mut out = Vec::with_capacity(jobs);
    let mut start = 0usize;
    for k in 0..jobs {
        let left = jobs - k;
        let end = if left == 1 {
            n
        } else {
            let target = total * (k + 1) / jobs;
            let (lo, hi) = (start + 1, n - (left - 1));
            (lo..=hi).min_by_key(|&e| prefix[e].abs_diff(target)).unwrap_or(lo)
        };
        out.push(start..end);
        start = end;
    }
    out
}

impl Default for PdfOptions {
    fn default() -> Self {
        Self {
            page_numbers: true,
            page_number_alignment: "center".into(),
            generate_toc: false,
            toc_page_numbers: true,
            header_alignment: "source".into(),
            paragraph_alignment: "source".into(),
            paragraph_justification: "source".into(),
            rtl: false,
            author: String::new(),
            font_size: 11.0,
            fast_rendering: true,
            compress_images: false,
            jpeg_quality: 80,
            rapid_compiler: true,
            render_batch_size: 50,
            workers: resolve_pdf_workers("auto", cpu_count()),
        }
    }
}

impl PdfOptions {
    /// Read the `pdf_*` settings (defaults as in Glossarion).
    pub fn from_config(cfg: &crate::config::ConfigStore, author: &str) -> Self {
        let d = Self::default();
        let choice = |key: &str, allowed: &[&str], fallback: &str| -> String {
            cfg.get_str(key)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| allowed.contains(&s.as_str()))
                .unwrap_or_else(|| fallback.to_string())
        };
        Self {
            page_numbers: cfg.get_bool_any(&["pdf_page_numbers"], d.page_numbers),
            page_number_alignment: choice(
                "pdf_page_number_alignment",
                &["left", "center", "right"],
                &d.page_number_alignment,
            ),
            generate_toc: cfg.get_bool_any(&["pdf_generate_toc"], d.generate_toc),
            toc_page_numbers: cfg.get_bool_any(&["pdf_toc_page_numbers"], d.toc_page_numbers),
            header_alignment: choice(
                "pdf_header_alignment",
                &["source", "left", "center", "right"],
                &d.header_alignment,
            ),
            paragraph_alignment: choice(
                "pdf_paragraph_alignment",
                &["source", "left", "center", "right"],
                &d.paragraph_alignment,
            ),
            paragraph_justification: choice(
                "pdf_paragraph_justification",
                &["source", "justify", "none"],
                &d.paragraph_justification,
            ),
            rtl: cfg.get_bool_any(&["pdf_rtl_paragraph_layout"], d.rtl),
            author: author.to_string(),
            font_size: d.font_size,
            fast_rendering: cfg.get_bool_any(&["pdf_fast_rendering"], d.fast_rendering),
            compress_images: cfg.get_bool_any(&["enable_image_compression"], d.compress_images),
            jpeg_quality: cfg
                .get_u64_any(&["image_compression_quality"], d.jpeg_quality as u64)
                .clamp(1, 100) as u8,
            rapid_compiler: cfg.get_bool_any(&["pdf_use_rapid_workspace_compiler"], d.rapid_compiler),
            render_batch_size: cfg
                .get_u64_any(&["pdf_render_batch_size"], d.render_batch_size as u64)
                .clamp(1, 1000) as usize,
            workers: resolve_pdf_workers(
                &cfg.get("pdf_extraction_workers")
                    .ok()
                    .flatten()
                    .map(|v| v.as_str().map(String::from).unwrap_or_else(|| v.to_string()))
                    .unwrap_or_default(),
                cpu_count(),
            ),
        }
    }
}

/// An image decoded and re-encoded: JPEG at the given quality (Fast Rendering with compression;
/// transparency flattened on white, as Glossarion does), lossless PNG otherwise (the images the writer
/// cannot embed as they are: WebP, GIF, BMP, 16-bit or palette PNG...).
fn convert_image(bytes: &[u8], jpeg_quality: Option<u8>) -> Option<PdfImage> {
    let decoded = image::load_from_memory(bytes).ok()?;
    let mut out = std::io::Cursor::new(Vec::new());
    if let Some(quality) = jpeg_quality {
        let rgba = decoded.to_rgba8();
        let mut rgb = image::RgbImage::new(rgba.width(), rgba.height());
        for (x, y, p) in rgba.enumerate_pixels() {
            let a = p[3] as u32;
            let blend = |c: u8| ((c as u32 * a + 255 * (255 - a)) / 255) as u8;
            rgb.put_pixel(x, y, image::Rgb([blend(p[0]), blend(p[1]), blend(p[2])]));
        }
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
            .encode_image(&rgb)
            .ok()?;
        jpeg_image(out.get_ref())
    } else {
        let rgb = decoded.to_rgb8();
        rgb.write_to(&mut out, image::ImageFormat::Png).ok()?;
        png_image(out.get_ref())
    }
}

#[derive(Debug, Clone)]
pub struct PdfChapter {
    pub title: String,
    pub html: String,
    /// Directory of the chapter inside the archive (used to resolve image paths), e.g. `OEBPS`.
    pub base_dir: String,
}

// ---------------------------------------------------------------------------------------------
// HTML -> blocks
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    Heading {
        level: u8,
        text: String,
        align: Option<Align>,
    },
    Para {
        text: String,
        align: Option<Align>,
    },
    Image {
        src: String,
    },
    /// A table: its rows of cells (text, header cell).
    Table {
        rows: Vec<Vec<(String, bool)>>,
    },
    Rule,
}

fn cell_text(cur: &str) -> String {
    cur.split('\n')
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// End the open table cell (if any): its text goes to the last row.
fn close_cell(cur: &mut String, cell: &mut Option<bool>, rows: &mut Vec<Vec<(String, bool)>>) {
    if let Some(header) = cell.take() {
        if rows.is_empty() {
            rows.push(Vec::new());
        }
        let text = cell_text(cur);
        if let Some(row) = rows.last_mut() {
            row.push((text, header));
        }
    }
    cur.clear();
}

fn decode_entities(s: &str) -> String {
    static NAMED: OnceLock<Regex> = OnceLock::new();
    let re = NAMED.get_or_init(|| Regex::new(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);").unwrap());
    re.replace_all(s, |c: &regex::Captures| {
        let e = &c[1];
        let ch: Option<char> = if let Some(hex) = e.strip_prefix("#x").or_else(|| e.strip_prefix("#X")) {
            u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
        } else if let Some(dec) = e.strip_prefix('#') {
            dec.parse::<u32>().ok().and_then(char::from_u32)
        } else {
            match e {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                "copy" => Some('\u{A9}'),
                "reg" => Some('\u{AE}'),
                "hellip" => Some('\u{2026}'),
                "mdash" => Some('\u{2014}'),
                "ndash" => Some('\u{2013}'),
                "lsquo" => Some('\u{2018}'),
                "rsquo" => Some('\u{2019}'),
                "ldquo" => Some('\u{201C}'),
                "rdquo" => Some('\u{201D}'),
                "bull" => Some('\u{2022}'),
                "middot" => Some('\u{B7}'),
                "laquo" => Some('\u{AB}'),
                "raquo" => Some('\u{BB}'),
                "times" => Some('\u{D7}'),
                "deg" => Some('\u{B0}'),
                "trade" => Some('\u{2122}'),
                _ => None,
            }
        };
        ch.map(|c| c.to_string()).unwrap_or_else(|| c[0].to_string())
    })
    .into_owned()
}

fn align_of(attrs: &str) -> Option<Align> {
    static STYLE: OnceLock<Regex> = OnceLock::new();
    static ATTR: OnceLock<Regex> = OnceLock::new();
    let style = STYLE.get_or_init(|| {
        Regex::new(r"(?i)text-align\s*:\s*(left|right|center|justify)").unwrap()
    });
    let attr = ATTR
        .get_or_init(|| Regex::new(r#"(?i)\balign\s*=\s*["']?(left|right|center|justify)"#).unwrap());
    let word = style
        .captures(attrs)
        .or_else(|| attr.captures(attrs))
        .map(|c| c[1].to_ascii_lowercase())?;
    Some(match word.as_str() {
        "left" => Align::Left,
        "right" => Align::Right,
        "center" => Align::Center,
        _ => Align::Justify,
    })
}

fn attr_value(attrs: &str, names: &[&str]) -> Option<String> {
    for n in names {
        let re = Regex::new(&format!(r#"(?is)\b{}\s*=\s*(?:"([^"]*)"|'([^']*)')"#, regex::escape(n))).ok()?;
        if let Some(c) = re.captures(attrs) {
            return Some(decode_entities(c.get(1).or_else(|| c.get(2)).map(|m| m.as_str()).unwrap_or("")));
        }
    }
    None
}

/// Split XHTML into headings, paragraphs, tables and images.
pub fn html_to_blocks(html: &str) -> Vec<Block> {
    static TOKEN: OnceLock<Regex> = OnceLock::new();
    let token = TOKEN.get_or_init(|| {
        Regex::new(r"(?is)<!--.*?-->|<(/?)([a-zA-Z][a-zA-Z0-9:]*)((?:\x22[^\x22]*\x22|'[^']*'|[^>\x22'])*)>").unwrap()
    });
    let mut blocks: Vec<Block> = Vec::new();
    let mut cur = String::new();
    let mut heading: Option<u8> = None;
    let mut align: Option<Align> = None;
    let mut skip_until: Option<String> = None;
    let mut pre = false;
    // the table being read: its nesting depth, rows, the open cell (header or not) and its images
    let mut table_depth = 0usize;
    let mut rows: Vec<Vec<(String, bool)>> = Vec::new();
    let mut cell: Option<bool> = None;
    let mut table_images: Vec<String> = Vec::new();
    let flush = |cur: &mut String,
                 heading: &mut Option<u8>,
                 align: &mut Option<Align>,
                 blocks: &mut Vec<Block>| {
        let lines: Vec<String> = cur
            .split('\n')
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|l| !l.is_empty())
            .collect();
        let text = lines.join("\n");
        if !text.is_empty() {
            match heading {
                Some(level) => blocks.push(Block::Heading {
                    level: *level,
                    text: text.replace('\n', " "),
                    align: *align,
                }),
                None => blocks.push(Block::Para {
                    text,
                    align: *align,
                }),
            }
        }
        cur.clear();
        *heading = None;
        *align = None;
    };
    let mut last = 0usize;
    for m in token.captures_iter(html) {
        let whole = m.get(0).unwrap();
        let between = &html[last..whole.start()];
        last = whole.end();
        if skip_until.is_none() && !between.is_empty() {
            let t = decode_entities(between);
            if pre {
                cur.push_str(&t);
            } else {
                cur.push_str(&t.replace(['\n', '\r', '\t'], " "));
            }
        }
        let Some(name_m) = m.get(2) else { continue };
        let closing = &m[1] == "/";
        let name = name_m.as_str().to_ascii_lowercase();
        let attrs = m.get(3).map(|a| a.as_str()).unwrap_or("");
        if let Some(until) = &skip_until {
            if closing && &name == until {
                skip_until = None;
            }
            continue;
        }
        if table_depth > 0 {
            match name.as_str() {
                "head" | "style" | "script" | "title" if !closing => {
                    if !attrs.trim_end().ends_with('/') {
                        skip_until = Some(name.clone());
                    }
                }
                "table" if !closing => table_depth += 1,
                "table" => {
                    table_depth -= 1;
                    if table_depth == 0 {
                        close_cell(&mut cur, &mut cell, &mut rows);
                        let finished: Vec<Vec<(String, bool)>> =
                            rows.drain(..).filter(|r| r.iter().any(|(t, _)| !t.is_empty())).collect();
                        if !finished.is_empty() {
                            blocks.push(Block::Table { rows: finished });
                        }
                        for src in table_images.drain(..) {
                            blocks.push(Block::Image { src });
                        }
                    }
                }
                "tr" if table_depth == 1 => {
                    close_cell(&mut cur, &mut cell, &mut rows);
                    if !closing {
                        rows.push(Vec::new());
                    }
                }
                "td" | "th" if table_depth == 1 => {
                    close_cell(&mut cur, &mut cell, &mut rows);
                    if !closing {
                        cell = Some(name == "th");
                    }
                }
                "img" | "image" => {
                    if let Some(src) = attr_value(attrs, &["src", "xlink:href", "href"]) {
                        table_images.push(src);
                    }
                }
                "br" | "p" | "div" | "li" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "tr" | "td" | "th" => {
                    if cell.is_some() {
                        cur.push('\n');
                    }
                }
                _ => {}
            }
            continue;
        }
        match name.as_str() {
            "table" if !closing => {
                flush(&mut cur, &mut heading, &mut align, &mut blocks);
                table_depth = 1;
                rows.clear();
                cell = None;
            }
            "head" | "style" | "script" | "title" if !closing => {
                if !attrs.trim_end().ends_with('/') {
                    skip_until = Some(name.clone());
                }
            }
            "pre" => {
                flush(&mut cur, &mut heading, &mut align, &mut blocks);
                pre = !closing;
            }
            "br" => cur.push('\n'),
            "hr" => {
                flush(&mut cur, &mut heading, &mut align, &mut blocks);
                blocks.push(Block::Rule);
            }
            "img" | "image" => {
                flush(&mut cur, &mut heading, &mut align, &mut blocks);
                if let Some(src) = attr_value(attrs, &["src", "xlink:href", "href"]) {
                    blocks.push(Block::Image { src });
                }
            }
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                flush(&mut cur, &mut heading, &mut align, &mut blocks);
                if !closing {
                    heading = Some(name.as_bytes()[1] - b'0');
                    align = align_of(attrs);
                }
            }
            "p" | "div" | "li" | "blockquote" | "section" | "article" | "tr" | "td" | "th"
            | "ul" | "ol" | "dt" | "dd" | "figure" | "figcaption" | "table" | "header"
            | "footer" => {
                flush(&mut cur, &mut heading, &mut align, &mut blocks);
                if !closing {
                    align = align_of(attrs);
                    if name == "li" {
                        cur.push_str("\u{2022} ");
                    }
                }
            }
            _ => {}
        }
    }
    if table_depth > 0 {
        // a table left open at the end of the document
        close_cell(&mut cur, &mut cell, &mut rows);
        let finished: Vec<Vec<(String, bool)>> = rows.drain(..).filter(|r| !r.is_empty()).collect();
        if !finished.is_empty() {
            blocks.push(Block::Table { rows: finished });
        }
        for src in table_images.drain(..) {
            blocks.push(Block::Image { src });
        }
    }
    if skip_until.is_none() {
        let t = decode_entities(&html[last..]);
        // a fragment without tags (or the tail after the last tag)
        if !t.trim().is_empty() && !t.contains('<') {
            cur.push_str(&t);
        }
    }
    flush(&mut cur, &mut heading, &mut align, &mut blocks);
    blocks
}

// ---------------------------------------------------------------------------------------------
// Fonts
// ---------------------------------------------------------------------------------------------

const TIMES_ROMAN: [u16; 95] = [
    250, 333, 408, 500, 500, 833, 778, 180, 333, 333, 500, 564, 250, 333, 250, 278, 500, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 278, 278, 564, 564, 564, 444, 921, 722, 667, 667, 722, 611,
    556, 722, 722, 333, 389, 722, 611, 889, 722, 722, 556, 722, 667, 556, 611, 722, 722, 944, 722,
    722, 611, 333, 278, 333, 469, 500, 333, 444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500,
    278, 778, 500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500, 444, 480, 200, 480, 541,
];

const TIMES_BOLD: [u16; 95] = [
    250, 333, 555, 500, 500, 1000, 833, 278, 333, 333, 500, 570, 250, 333, 250, 278, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 500, 333, 333, 570, 570, 570, 500, 930, 722, 667, 722, 722,
    667, 611, 778, 778, 389, 500, 778, 667, 944, 722, 778, 611, 778, 722, 556, 667, 722, 722, 1000,
    722, 722, 667, 333, 278, 333, 581, 500, 333, 500, 556, 444, 556, 444, 333, 500, 556, 278, 333,
    556, 278, 833, 556, 500, 556, 556, 444, 389, 333, 556, 500, 722, 500, 500, 444, 394, 220, 394,
    520,
];

/// The WinAnsi (Windows-1252) byte of a character, if it has one.
pub fn winansi_byte(c: char) -> Option<u8> {
    let cp = c as u32;
    match cp {
        0x20..=0x7E => Some(cp as u8),
        0xA0 => Some(b' '),
        0xA1..=0xFF => Some(cp as u8),
        0x20AC => Some(0x80),
        0x201A => Some(0x82),
        0x0192 => Some(0x83),
        0x201E => Some(0x84),
        0x2026 => Some(0x85),
        0x2020 => Some(0x86),
        0x2021 => Some(0x87),
        0x02C6 => Some(0x88),
        0x2030 => Some(0x89),
        0x0160 => Some(0x8A),
        0x2039 => Some(0x8B),
        0x0152 => Some(0x8C),
        0x017D => Some(0x8E),
        0x2018 => Some(0x91),
        0x2019 => Some(0x92),
        0x201C => Some(0x93),
        0x201D => Some(0x94),
        0x2022 => Some(0x95),
        0x2013 => Some(0x96),
        0x2014 => Some(0x97),
        0x02DC => Some(0x98),
        0x2122 => Some(0x99),
        0x0161 => Some(0x9A),
        0x203A => Some(0x9B),
        0x0153 => Some(0x9C),
        0x017E => Some(0x9E),
        0x0178 => Some(0x9F),
        _ => None,
    }
}

/// Plain replacements for characters WinAnsi lacks (so a book without a Unicode font still reads).
fn transliterate(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{2212}' => "-",
        '\u{3000}' | '\u{2002}' | '\u{2003}' | '\u{2009}' | '\u{202F}' => " ",
        '\u{200B}'..='\u{200F}' | '\u{FEFF}' | '\u{2060}' => "",
        '\u{3002}' | '\u{FF0E}' => ".",
        '\u{3001}' | '\u{FF0C}' => ",",
        '\u{FF01}' => "!",
        '\u{FF1F}' => "?",
        '\u{FF1A}' => ":",
        '\u{FF1B}' => ";",
        '\u{FF08}' => "(",
        '\u{FF09}' => ")",
        '\u{300C}' | '\u{300E}' | '\u{300A}' => "\"",
        '\u{300D}' | '\u{300F}' | '\u{300B}' => "\"",
        '\u{2190}' => "<-",
        '\u{2192}' => "->",
        '\u{2605}' | '\u{2606}' => "*",
        _ => return None,
    })
}

fn std_width(c: char, bold: bool) -> f32 {
    let table = if bold { &TIMES_BOLD } else { &TIMES_ROMAN };
    let cp = c as u32;
    let w = if (0x20..=0x7E).contains(&cp) {
        table[(cp - 0x20) as usize]
    } else {
        match c {
            '\u{2014}' => 1000,
            '\u{2013}' => 500,
            '\u{2022}' => 350,
            '\u{2026}' => 1000,
            '\u{2018}' | '\u{2019}' => 333,
            '\u{201C}' | '\u{201D}' => {
                if bold {
                    500
                } else {
                    444
                }
            }
            _ => {
                if bold {
                    556
                } else {
                    500
                }
            }
        }
    };
    w as f32
}

struct CidFont {
    data: Vec<u8>,
    /// char -> (glyph id, advance in 1/1000 em)
    glyphs: BTreeMap<char, (u16, u16)>,
    ascent: i16,
    descent: i16,
    bbox: [i16; 4],
}

fn font_candidates() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("GLOSSARION_PDF_FONT") {
        if !p.trim().is_empty() {
            v.push(PathBuf::from(p));
        }
    }
    for p in [
        r"C:\Windows\Fonts\arialuni.ttf",
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ] {
        v.push(PathBuf::from(p));
    }
    v
}

impl CidFont {
    fn load(path: &Path, chars: &BTreeSet<char>) -> Option<(CidFont, usize)> {
        let data = std::fs::read(path).ok()?;
        // TrueType outlines only (FontFile2); no collections, no CFF
        if !(data.starts_with(&[0, 1, 0, 0]) || data.starts_with(b"true")) {
            return None;
        }
        let face = ttf_parser::Face::parse(&data, 0).ok()?;
        let upm = face.units_per_em().max(1) as f32;
        let mut glyphs = BTreeMap::new();
        let mut covered = 0usize;
        for &c in chars {
            if let Some(gid) = face.glyph_index(c) {
                let adv = face.glyph_hor_advance(gid).unwrap_or(0) as f32;
                glyphs.insert(c, (gid.0, (adv * 1000.0 / upm).round() as u16));
                covered += 1;
            }
        }
        let bb = face.global_bounding_box();
        let font = CidFont {
            ascent: (face.ascender() as f32 * 1000.0 / upm) as i16,
            descent: (face.descender() as f32 * 1000.0 / upm) as i16,
            bbox: [
                (bb.x_min as f32 * 1000.0 / upm) as i16,
                (bb.y_min as f32 * 1000.0 / upm) as i16,
                (bb.x_max as f32 * 1000.0 / upm) as i16,
                (bb.y_max as f32 * 1000.0 / upm) as i16,
            ],
            glyphs,
            data,
        };
        Some((font, covered))
    }

    fn best_for(chars: &BTreeSet<char>) -> Option<CidFont> {
        let mut best: Option<(CidFont, usize)> = None;
        for path in font_candidates() {
            if !path.is_file() {
                continue;
            }
            if let Some((f, covered)) = CidFont::load(&path, chars) {
                if covered == chars.len() {
                    return Some(f);
                }
                if best.as_ref().map(|b| covered > b.1).unwrap_or(true) {
                    best = Some((f, covered));
                }
            }
        }
        best.map(|b| b.0)
    }
}

enum FontMode {
    Std,
    Cid(Box<CidFont>),
}

impl FontMode {
    fn width(&self, c: char, bold: bool) -> f32 {
        match self {
            FontMode::Std => match winansi_byte(c) {
                Some(_) => std_width(c, bold),
                None => transliterate(c)
                    .map(|s| s.chars().map(|x| std_width(x, bold)).sum::<f32>())
                    .unwrap_or(500.0),
            },
            FontMode::Cid(f) => f
                .glyphs
                .get(&c)
                .map(|g| g.1 as f32)
                .or_else(|| f.glyphs.get(&'?').map(|g| g.1 as f32))
                .unwrap_or(500.0),
        }
    }

    /// The string operand for `Tj`.
    fn encode(&self, text: &str) -> Vec<u8> {
        match self {
            FontMode::Std => {
                let mut out = vec![b'('];
                let push = |b: u8, out: &mut Vec<u8>| match b {
                    b'(' | b')' | b'\\' => {
                        out.push(b'\\');
                        out.push(b);
                    }
                    0x20..=0x7E => out.push(b),
                    _ => out.extend_from_slice(format!("\\{b:03o}").as_bytes()),
                };
                for c in text.chars() {
                    if let Some(b) = winansi_byte(c) {
                        push(b, &mut out);
                    } else if let Some(s) = transliterate(c) {
                        for x in s.bytes() {
                            push(x, &mut out);
                        }
                    } else if !c.is_control() {
                        push(b'?', &mut out);
                    }
                }
                out.push(b')');
                out
            }
            FontMode::Cid(f) => {
                let mut out = vec![b'<'];
                for c in text.chars() {
                    if c.is_control() {
                        continue;
                    }
                    let gid = f
                        .glyphs
                        .get(&c)
                        .or_else(|| f.glyphs.get(&'?'))
                        .map(|g| g.0)
                        .unwrap_or(0);
                    out.extend_from_slice(format!("{gid:04X}").as_bytes());
                }
                out.push(b'>');
                out
            }
        }
    }
}

fn is_cjk(c: char) -> bool {
    let cp = c as u32;
    (0x2E80..=0xA4CF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFF00..=0xFFEF).contains(&cp)
        || (0x20000..=0x2FA1F).contains(&cp)
}

// ---------------------------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------------------------

struct PdfImage {
    width: u32,
    height: u32,
    /// Everything after `/Width /Height` that describes the stream (colour space, filter, ...).
    dict: String,
    data: Vec<u8>,
    /// Extra object (the palette of an indexed PNG) written before the image: bytes of the stream.
    palette: Option<Vec<u8>>,
}

fn jpeg_image(data: &[u8]) -> Option<PdfImage> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 9 < data.len() {
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        let marker = data[i + 1];
        if marker == 0xFF {
            i += 1;
            continue;
        }
        if (0xD0..=0xD9).contains(&marker) || marker == 0x01 {
            i += 2;
            continue;
        }
        let len = ((data[i + 2] as usize) << 8) | data[i + 3] as usize;
        if matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF) {
            let height = ((data[i + 5] as u32) << 8) | data[i + 6] as u32;
            let width = ((data[i + 7] as u32) << 8) | data[i + 8] as u32;
            let comps = data[i + 9];
            let cs = match comps {
                1 => "/DeviceGray",
                3 => "/DeviceRGB",
                4 => "/DeviceCMYK /Decode [1 0 1 0 1 0 1 0]",
                _ => return None,
            };
            if width == 0 || height == 0 {
                return None;
            }
            return Some(PdfImage {
                width,
                height,
                dict: format!("/ColorSpace {cs} /BitsPerComponent 8 /Filter /DCTDecode"),
                data: data.to_vec(),
                palette: None,
            });
        }
        i += 2 + len;
    }
    None
}

fn png_image(data: &[u8]) -> Option<PdfImage> {
    if data.len() < 33 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return None;
    }
    let mut pos = 8usize;
    let (mut width, mut height, mut depth, mut color, mut interlace) = (0u32, 0u32, 0u8, 0u8, 0u8);
    let mut idat: Vec<u8> = Vec::new();
    let mut plte: Option<Vec<u8>> = None;
    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = &data[pos + 4..pos + 8];
        let body_start = pos + 8;
        let body_end = body_start.checked_add(len)?;
        if body_end + 4 > data.len() {
            return None;
        }
        let body = &data[body_start..body_end];
        match kind {
            b"IHDR" if len >= 13 => {
                width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                depth = body[8];
                color = body[9];
                interlace = body[12];
            }
            b"PLTE" => plte = Some(body.to_vec()),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos = body_end + 4;
    }
    if width == 0 || height == 0 || depth != 8 || interlace != 0 || idat.is_empty() {
        return None;
    }
    let (cs, colors, palette) = match color {
        0 => ("/DeviceGray".to_string(), 1, None),
        2 => ("/DeviceRGB".to_string(), 3, None),
        3 => {
            let p = plte?;
            (String::new(), 1, Some(p))
        }
        _ => return None, // alpha channels need decoding
    };
    let parms = format!("/DecodeParms << /Predictor 15 /Colors {colors} /BitsPerComponent 8 /Columns {width} >>");
    Some(PdfImage {
        width,
        height,
        dict: format!("{cs} /BitsPerComponent 8 /Filter /FlateDecode {parms}"),
        data: idat,
        palette,
    })
}

// ---------------------------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------------------------

const PAGE_W: f32 = 595.28;
const PAGE_H: f32 = 841.89;
const MARGIN_X: f32 = 62.0;
const MARGIN_TOP: f32 = 64.0;
const MARGIN_BOTTOM: f32 = 66.0;

#[derive(Default)]
struct Page {
    content: Vec<u8>,
    images: Vec<usize>,
}

struct Token {
    text: String,
    space_before: bool,
}

struct Layout<'a> {
    mode: &'a FontMode,
    opts: &'a PdfOptions,
    pages: Vec<Page>,
    y: f32,
    images: Vec<PdfImage>,
}

impl<'a> Layout<'a> {
    fn new(mode: &'a FontMode, opts: &'a PdfOptions) -> Self {
        Layout {
            mode,
            opts,
            pages: vec![Page::default()],
            y: PAGE_H - MARGIN_TOP,
            images: Vec::new(),
        }
    }

    fn text_width(&self, s: &str, bold: bool, size: f32) -> f32 {
        s.chars().map(|c| self.mode.width(c, bold)).sum::<f32>() * size / 1000.0
    }

    fn new_page(&mut self) {
        self.pages.push(Page::default());
        self.y = PAGE_H - MARGIN_TOP;
    }

    fn ensure(&mut self, need: f32) {
        if self.y - need < MARGIN_BOTTOM && self.y < PAGE_H - MARGIN_TOP - 1.0 {
            self.new_page();
        }
    }

    fn show(&mut self, text: &str, x: f32, y: f32, size: f32, bold: bool, tw: f32) {
        let font = if bold { "F2" } else { "F1" };
        let enc = self.mode.encode(text);
        let page = self.pages.last_mut().unwrap();
        let mut op = format!("BT /{font} {size:.2} Tf {x:.2} {y:.2} Td ").into_bytes();
        if tw.abs() > 0.001 {
            op.extend_from_slice(format!("{tw:.3} Tw ").as_bytes());
        }
        op.extend_from_slice(&enc);
        op.extend_from_slice(b" Tj ET\n");
        page.content.extend_from_slice(&op);
    }

    fn tokens(text: &str) -> Vec<Token> {
        let mut out: Vec<Token> = Vec::new();
        let mut cur = String::new();
        let mut space = false;
        for c in text.chars() {
            if c.is_whitespace() {
                if !cur.is_empty() {
                    out.push(Token {
                        text: std::mem::take(&mut cur),
                        space_before: space,
                    });
                    space = false;
                }
                space = true;
            } else if is_cjk(c) {
                if !cur.is_empty() {
                    out.push(Token {
                        text: std::mem::take(&mut cur),
                        space_before: space,
                    });
                    space = false;
                }
                out.push(Token {
                    text: c.to_string(),
                    space_before: space,
                });
                space = false;
            } else {
                cur.push(c);
            }
        }
        if !cur.is_empty() {
            out.push(Token {
                text: cur,
                space_before: space,
            });
        }
        out
    }

    /// Wrap and draw a paragraph. Returns nothing; `self.y` moves down.
    fn paragraph(&mut self, text: &str, size: f32, bold: bool, align: Align) {
        let leading = size * 1.42;
        let width = PAGE_W - 2.0 * MARGIN_X;
        let space_w = self.mode.width(' ', bold) * size / 1000.0;
        for hard_line in text.split('\n') {
            let tokens = Self::tokens(hard_line);
            if tokens.is_empty() {
                continue;
            }
            let mut line: Vec<&Token> = Vec::new();
            let mut line_w = 0f32;
            let mut lines: Vec<Vec<&Token>> = Vec::new();
            for t in &tokens {
                let w = self.text_width(&t.text, bold, size);
                let add = if line.is_empty() || !t.space_before { 0.0 } else { space_w };
                if !line.is_empty() && line_w + add + w > width {
                    lines.push(std::mem::take(&mut line));
                    line_w = 0.0;
                }
                let add = if line.is_empty() || !t.space_before { 0.0 } else { space_w };
                line_w += add + w;
                line.push(t);
            }
            if !line.is_empty() {
                lines.push(line);
            }
            let count = lines.len();
            for (li, ln) in lines.into_iter().enumerate() {
                if self.y - leading < MARGIN_BOTTOM {
                    self.new_page();
                }
                self.y -= leading;
                let mut s = String::new();
                let mut spaces = 0usize;
                for (i, t) in ln.iter().enumerate() {
                    if i > 0 && t.space_before {
                        s.push(' ');
                        spaces += 1;
                    }
                    s.push_str(&t.text);
                }
                let w = self.text_width(&s, bold, size);
                let last = li + 1 == count;
                let mut tw = 0f32;
                let x = match align {
                    Align::Left => MARGIN_X,
                    Align::Center => MARGIN_X + (width - w).max(0.0) / 2.0,
                    Align::Right => MARGIN_X + (width - w).max(0.0),
                    Align::Justify => {
                        if !last && spaces > 0 && matches!(self.mode, FontMode::Std) && w < width {
                            tw = (width - w) / spaces as f32;
                        }
                        MARGIN_X
                    }
                };
                let y = self.y;
                self.show(&s, x, y, size, bold, tw);
            }
        }
    }

    fn image(&mut self, img: PdfImage) {
        let max_w = PAGE_W - 2.0 * MARGIN_X;
        let max_h = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM;
        let mut w = img.width as f32;
        let mut h = img.height as f32;
        let scale = (max_w / w).min(max_h / h).min(1.0);
        w *= scale;
        h *= scale;
        if self.y - h < MARGIN_BOTTOM {
            self.new_page();
        }
        self.y -= h;
        let idx = self.images.len();
        self.images.push(img);
        let x = MARGIN_X + (max_w - w) / 2.0;
        let y = self.y;
        let page = self.pages.last_mut().unwrap();
        // named by its place on the page, so pages laid out on other threads merge unchanged
        page.images.push(idx);
        let name = page.images.len();
        page.content.extend_from_slice(format!("q {w:.2} 0 0 {h:.2} {x:.2} {y:.2} cm /Im{name} Do Q\n").as_bytes());
        self.y -= 8.0;
    }

    /// Greedy line wrapping of one line of text to `width` points.
    fn wrap_lines(&self, text: &str, size: f32, bold: bool, width: f32) -> Vec<String> {
        let space_w = self.mode.width(' ', bold) * size / 1000.0;
        let mut out = Vec::new();
        let mut line = String::new();
        let mut w = 0f32;
        for t in Self::tokens(text) {
            let tw = self.text_width(&t.text, bold, size);
            let add = if line.is_empty() || !t.space_before { 0.0 } else { space_w };
            if !line.is_empty() && w + add + tw > width {
                out.push(std::mem::take(&mut line));
                w = 0.0;
            }
            if !line.is_empty() && t.space_before {
                line.push(' ');
                w += space_w;
            }
            line.push_str(&t.text);
            w += tw;
        }
        if !line.is_empty() {
            out.push(line);
        }
        out
    }

    /// A table as a grid: equal columns, each cell's text wrapped in it, header cells bold; a row that
    /// does not fit goes to the next page.
    fn table(&mut self, rows: &[Vec<(String, bool)>], size: f32) {
        let cols = rows.iter().map(|r| r.len()).max().unwrap_or(0);
        if cols == 0 {
            return;
        }
        let width = PAGE_W - 2.0 * MARGIN_X;
        let col_w = width / cols as f32;
        let pad = 3.0f32;
        let leading = size * 1.3;
        let max_h = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM;
        self.y -= 4.0;
        for row in rows {
            let cells: Vec<(Vec<String>, bool)> = (0..cols)
                .map(|c| match row.get(c) {
                    Some((text, header)) => (
                        text.split('\n').flat_map(|l| self.wrap_lines(l, size, *header, col_w - 2.0 * pad)).collect(),
                        *header,
                    ),
                    None => (Vec::new(), false),
                })
                .collect();
            let lines = cells.iter().map(|(l, _)| l.len()).max().unwrap_or(0).max(1);
            let row_h = (lines as f32 * leading + 2.0 * pad).min(max_h);
            if self.y - row_h < MARGIN_BOTTOM {
                self.new_page();
            }
            let top = self.y;
            let mut grid = String::from("q 0.5 w 0.55 G\n");
            for c in 0..cols {
                let x = MARGIN_X + c as f32 * col_w;
                grid.push_str(&format!("{x:.2} {:.2} {col_w:.2} {row_h:.2} re S\n", top - row_h));
            }
            grid.push_str("Q\n");
            self.pages.last_mut().unwrap().content.extend_from_slice(grid.as_bytes());
            for (c, (lines, bold)) in cells.iter().enumerate() {
                for (li, line) in lines.iter().enumerate() {
                    let y = top - pad - (li as f32 + 1.0) * leading + size * 0.3;
                    if y < top - row_h {
                        break;
                    }
                    self.show(line, MARGIN_X + c as f32 * col_w + pad, y, size, *bold, 0.0);
                }
            }
            self.y = top - row_h;
        }
        self.y -= 8.0;
    }
}

fn resolve_path(base_dir: &str, src: &str) -> String {
    let src = src.split(['#', '?']).next().unwrap_or("").replace('\\', "/");
    let mut parts: Vec<&str> = if src.starts_with('/') {
        Vec::new()
    } else {
        base_dir.split('/').filter(|p| !p.is_empty()).collect()
    };
    for p in src.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

// ---------------------------------------------------------------------------------------------
// PDF file
// ---------------------------------------------------------------------------------------------

fn pdf_text_string(s: &str) -> String {
    if s.chars().all(|c| (' '..='~').contains(&c)) {
        let esc = s.replace('\\', "\\\\").replace('(', "\\(").replace(')', "\\)");
        format!("({esc})")
    } else {
        let mut out = String::from("<FEFF");
        for u in s.encode_utf16() {
            out.push_str(&format!("{u:04X}"));
        }
        out.push('>');
        out
    }
}

fn deflate(data: &[u8]) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    let _ = enc.write_all(data);
    enc.finish().unwrap_or_default()
}

struct Objects {
    objs: Vec<Vec<u8>>,
}

impl Objects {
    fn reserve(&mut self) -> usize {
        self.objs.push(Vec::new());
        self.objs.len()
    }
    fn set(&mut self, num: usize, body: Vec<u8>) {
        self.objs[num - 1] = body;
    }
    fn add(&mut self, body: Vec<u8>) -> usize {
        self.objs.push(body);
        self.objs.len()
    }
    fn stream(&mut self, dict: &str, data: &[u8]) -> usize {
        let mut body = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
        body.extend_from_slice(data);
        body.extend_from_slice(b"\nendstream");
        self.add(body)
    }
}

fn collect_chars(chapters: &[PdfChapter], title: &str, author: &str) -> BTreeSet<char> {
    let mut set: BTreeSet<char> = BTreeSet::new();
    let mut add = |s: &str| {
        for c in s.chars() {
            if !c.is_control() {
                set.insert(c);
            }
        }
    };
    add(title);
    add(author);
    add("Contents Chapter 0123456789 \u{2022}");
    for ch in chapters {
        add(&ch.title);
        for b in html_to_blocks(&ch.html) {
            match b {
                Block::Heading { text, .. } | Block::Para { text, .. } => add(&text),
                Block::Table { rows } => {
                    for row in &rows {
                        for (text, _) in row {
                            add(text);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    set.insert('?');
    set.insert(' ');
    set
}

/// The alignment of a block: the heading / paragraph settings first, then the block's own.
fn resolve_align(opts: &PdfOptions, block_align: Option<Align>, is_heading: bool, level: u8) -> Align {
    let default = if opts.rtl { Align::Right } else { Align::Left };
    if is_heading {
        let setting = match opts.header_alignment.as_str() {
            "left" => Some(Align::Left),
            "center" => Some(Align::Center),
            "right" => Some(Align::Right),
            _ => None,
        };
        return setting.or(block_align).unwrap_or(if level == 1 && !opts.rtl { Align::Center } else { default });
    }
    let base = match opts.paragraph_alignment.as_str() {
        "left" => Some(Align::Left),
        "center" => Some(Align::Center),
        "right" => Some(Align::Right),
        _ => None,
    };
    let resolved = base.or(block_align).unwrap_or(default);
    match opts.paragraph_justification.as_str() {
        "justify" if resolved == Align::Left => Align::Justify,
        "none" if resolved == Align::Justify => Align::Left,
        _ => resolved,
    }
}

/// The pages of a run of chapters, laid out on their own (every chapter starts a page, so runs laid
/// out apart merge into the same pages as one layout).
struct Shard {
    pages: Vec<Page>,
    images: Vec<PdfImage>,
    /// The page (in `pages`) each chapter starts on.
    starts: Vec<usize>,
}

type ImageLoader<'a> = &'a (dyn Fn(&str, &str) -> Option<Vec<u8>> + Sync);

fn layout_chapters(chapters: &[PdfChapter], mode: &FontMode, opts: &PdfOptions, load_image: ImageLoader<'_>) -> Shard {
    let base_size = opts.font_size.clamp(7.0, 20.0);
    let mut layout = Layout::new(mode, opts);
    let mut starts: Vec<usize> = Vec::new();
    for (ci, ch) in chapters.iter().enumerate() {
        if ci > 0 || layout.pages.last().map(|p| !p.content.is_empty()).unwrap_or(false) {
            layout.new_page();
        }
        starts.push(layout.pages.len() - 1);
        let blocks = html_to_blocks(&ch.html);
        let has_heading = blocks
            .iter()
            .any(|b| matches!(b, Block::Heading { level: 1..=2, .. }));
        if !has_heading && !ch.title.trim().is_empty() {
            layout.y -= 6.0;
            let a = resolve_align(opts, None, true, 1);
            layout.paragraph(ch.title.trim(), base_size * 1.8, true, a);
            layout.y -= 10.0;
        }
        for b in blocks {
            match b {
                Block::Heading { level, text, align } => {
                    let size = match level {
                        1 => base_size * 1.8,
                        2 => base_size * 1.5,
                        3 => base_size * 1.3,
                        _ => base_size * 1.15,
                    };
                    layout.ensure(size * 3.0);
                    layout.y -= size * 0.5;
                    let a = resolve_align(opts, align, true, level);
                    layout.paragraph(&text, size, true, a);
                    layout.y -= size * 0.4;
                }
                Block::Para { text, align } => {
                    let a = resolve_align(opts, align, false, 0);
                    layout.paragraph(&text, base_size, false, a);
                    layout.y -= base_size * 0.55;
                }
                Block::Table { rows } => {
                    layout.ensure(base_size * 3.0);
                    layout.table(&rows, base_size * 0.9);
                }
                Block::Rule => {
                    layout.y -= 6.0;
                    let y = layout.y;
                    let page = layout.pages.last_mut().unwrap();
                    page.content.extend_from_slice(
                        format!("0.6 G 0.5 w {MARGIN_X:.2} {y:.2} m {:.2} {y:.2} l S 0 G\n", PAGE_W - MARGIN_X)
                            .as_bytes(),
                    );
                    layout.y -= 8.0;
                }
                Block::Image { src } => {
                    if let Some(bytes) = load_image(&ch.base_dir, &src) {
                        // Fast Rendering with compression: every image as JPEG at the compression quality
                        let as_jpeg = (opts.fast_rendering && opts.compress_images)
                            .then(|| convert_image(&bytes, Some(opts.jpeg_quality)))
                            .flatten();
                        if let Some(img) = as_jpeg
                            .or_else(|| jpeg_image(&bytes))
                            .or_else(|| png_image(&bytes))
                            .or_else(|| convert_image(&bytes, None))
                        {
                            layout.image(img);
                        }
                    }
                }
            }
        }
    }
    Shard { pages: std::mem::take(&mut layout.pages), images: std::mem::take(&mut layout.images), starts }
}

/// Render the chapters to a PDF file. `load_image(base_dir, src)` returns the bytes of an image the
/// chapter refers to. Returns the page count.
///
/// The rapid compiler (`pdf_use_rapid_workspace_compiler`, `pdf_workspace_compiler.py`) lays out
/// balanced shards of chapters on `workers` threads and merges them in order; the standard compiler
/// lays out `render_batch_size` chapters at a time. Both give the same pages.
pub fn render_pdf(
    out_path: &Path,
    title: &str,
    chapters: &[PdfChapter],
    opts: &PdfOptions,
    load_image: ImageLoader<'_>,
) -> Result<usize> {
    if chapters.is_empty() {
        bail!("No chapters to render");
    }
    let chars = collect_chars(chapters, title, &opts.author);
    let needs_unicode = chars
        .iter()
        .any(|&c| winansi_byte(c).is_none() && transliterate(c).is_none());
    let mode = if needs_unicode {
        match CidFont::best_for(&chars) {
            Some(f) => FontMode::Cid(Box::new(f)),
            None => FontMode::Std,
        }
    } else {
        FontMode::Std
    };
    let base_size = opts.font_size.clamp(7.0, 20.0);

    // body pages (chapters) first, so the table of contents knows the page numbers
    let shards: Vec<Shard> = if opts.rapid_compiler && chapters.len() > 1 && opts.workers > 1 {
        let lengths: Vec<usize> = chapters.iter().map(|c| c.html.len()).collect();
        let jobs = balanced_jobs(&lengths, opts.workers);
        let mode_ref = &mode;
        std::thread::scope(|s| {
            let handles: Vec<_> = jobs
                .iter()
                .map(|r| {
                    let part = &chapters[r.clone()];
                    s.spawn(move || layout_chapters(part, mode_ref, opts, load_image))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        })
    } else {
        chapters
            .chunks(opts.render_batch_size.max(1))
            .map(|part| layout_chapters(part, &mode, opts, load_image))
            .collect()
    };
    let mut body_pages: Vec<Page> = Vec::new();
    let mut images: Vec<PdfImage> = Vec::new();
    let mut chapter_starts: Vec<usize> = Vec::with_capacity(chapters.len());
    for shard in shards {
        let (page_offset, image_offset) = (body_pages.len(), images.len());
        chapter_starts.extend(shard.starts.iter().map(|s| s + page_offset));
        for mut page in shard.pages {
            for ix in page.images.iter_mut() {
                *ix += image_offset;
            }
            body_pages.push(page);
        }
        images.extend(shard.images);
    }

    // front matter: title page, then the optional table of contents
    let toc_entries_per_page = 38usize;
    let toc_pages = if opts.generate_toc {
        chapters.len().div_ceil(toc_entries_per_page)
    } else {
        0
    };
    let front_pages = 1 + toc_pages;

    let mut front = Layout::new(&mode, opts);
    front.y = PAGE_H * 0.62;
    front.paragraph(title, base_size * 2.4, true, Align::Center);
    if !opts.author.trim().is_empty() {
        front.y -= 14.0;
        front.paragraph(opts.author.trim(), base_size * 1.3, false, Align::Center);
    }
    if opts.generate_toc {
        for tp in 0..toc_pages {
            front.new_page();
            if tp == 0 {
                front.paragraph("Contents", base_size * 1.8, true, Align::Left);
                front.y -= 10.0;
            }
            let from = tp * toc_entries_per_page;
            let to = ((tp + 1) * toc_entries_per_page).min(chapters.len());
            for ci in from..to {
                let label = chapters[ci].title.trim();
                let label: String = if label.is_empty() {
                    format!("Chapter {}", ci + 1)
                } else {
                    label.chars().take(90).collect()
                };
                front.y -= base_size * 1.55;
                let y = front.y;
                front.show(&label, MARGIN_X, y, base_size, false, 0.0);
                if opts.toc_page_numbers {
                    let n = (front_pages + chapter_starts[ci] + 1).to_string();
                    let w = front.text_width(&n, false, base_size);
                    front.show(&n, PAGE_W - MARGIN_X - w, y, base_size, false, 0.0);
                }
            }
        }
    }
    let front_pages_vec = std::mem::take(&mut front.pages);
    // image indexes of the body pages follow the front pages' (which have none)
    let mut all_pages: Vec<Page> = front_pages_vec;
    all_pages.extend(body_pages);
    let total_pages = all_pages.len();

    // ---- write the file
    let mut o = Objects { objs: Vec::new() };
    let catalog = o.reserve();
    let pages_root = o.reserve();
    let info = o.reserve();
    let f_regular;
    let f_bold;
    match &mode {
        FontMode::Std => {
            f_regular = o.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>".to_vec());
            f_bold = o.add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>".to_vec());
        }
        FontMode::Cid(f) => {
            let file = deflate(&f.data);
            let file_obj = o.stream(&format!("/Length1 {} /Filter /FlateDecode", f.data.len()), &file);
            let desc = o.add(
                format!(
                    "<< /Type /FontDescriptor /FontName /GlossarionPdfFont /Flags 4 /FontBBox [{} {} {} {}] /ItalicAngle 0 /Ascent {} /Descent {} /CapHeight 700 /StemV 80 /FontFile2 {file_obj} 0 R >>",
                    f.bbox[0], f.bbox[1], f.bbox[2], f.bbox[3], f.ascent, f.descent
                )
                .into_bytes(),
            );
            let mut by_gid: BTreeMap<u16, u16> = BTreeMap::new();
            for (gid, w) in f.glyphs.values() {
                by_gid.insert(*gid, *w);
            }
            let mut widths = String::from("[");
            for (gid, w) in &by_gid {
                widths.push_str(&format!("{gid} [{w}] "));
            }
            widths.push(']');
            let cid = o.add(
                format!(
                    "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /GlossarionPdfFont /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /FontDescriptor {desc} 0 R /CIDToGIDMap /Identity /DW 1000 /W {widths} >>"
                )
                .into_bytes(),
            );
            // ToUnicode map so the text can be searched and copied
            let mut cmap = String::from("/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def /CMapName /Adobe-Identity-UCS def /CMapType 2 def 1 begincodespacerange <0000> <FFFF> endcodespacerange\n");
            let entries: Vec<(u16, char)> = f.glyphs.iter().map(|(c, g)| (g.0, *c)).collect();
            for chunk in entries.chunks(100) {
                cmap.push_str(&format!("{} beginbfchar\n", chunk.len()));
                for (gid, c) in chunk {
                    let mut buf = [0u16; 2];
                    let units = c.encode_utf16(&mut buf);
                    let hex: String = units.iter().map(|u| format!("{u:04X}")).collect();
                    cmap.push_str(&format!("<{gid:04X}> <{hex}>\n"));
                }
                cmap.push_str("endbfchar\n");
            }
            cmap.push_str("endcmap CMapName currentdict /CMap defineresource pop end end\n");
            let tounicode = o.stream("/Filter /FlateDecode", &deflate(cmap.as_bytes()));
            let t0 = o.add(
                format!(
                    "<< /Type /Font /Subtype /Type0 /BaseFont /GlossarionPdfFont /Encoding /Identity-H /DescendantFonts [{cid} 0 R] /ToUnicode {tounicode} 0 R >>"
                )
                .into_bytes(),
            );
            f_regular = t0;
            f_bold = t0;
        }
    }

    let mut image_objs: Vec<usize> = Vec::new();
    for img in &images {
        let mut dict = format!("/Type /XObject /Subtype /Image /Width {} /Height {} ", img.width, img.height);
        if let Some(p) = &img.palette {
            let hival = (p.len() / 3).saturating_sub(1);
            let pal = o.stream("/Filter /FlateDecode", &deflate(p));
            dict.push_str(&format!("/ColorSpace [/Indexed /DeviceRGB {hival} {pal} 0 R] "));
        }
        dict.push_str(&img.dict);
        image_objs.push(o.stream(&dict, &img.data));
    }

    let mut page_nums: Vec<usize> = Vec::new();
    for (pi, page) in all_pages.iter().enumerate() {
        let mut content = page.content.clone();
        if opts.page_numbers {
            let n = (pi + 1).to_string();
            let w = n.chars().count() as f32 * 9.0 * 0.5;
            let x = match opts.page_number_alignment.as_str() {
                "left" => MARGIN_X,
                "right" => PAGE_W - MARGIN_X - w,
                _ => (PAGE_W - w) / 2.0,
            };
            content.extend_from_slice(format!("0.4 g BT /F1 9 Tf {x:.2} 34 Td ").as_bytes());
            content.extend_from_slice(&mode.encode(&n));
            content.extend_from_slice(b" Tj ET 0 g\n");
        }
        let c = o.stream("/Filter /FlateDecode", &deflate(&content));
        let mut xobjects = String::new();
        for (k, &ix) in page.images.iter().enumerate() {
            xobjects.push_str(&format!("/Im{} {} 0 R ", k + 1, image_objs[ix]));
        }
        let res = format!(
            "<< /Font << /F1 {f_regular} 0 R /F2 {f_bold} 0 R >> /XObject << {xobjects}>> >>"
        );
        let p = o.add(
            format!(
                "<< /Type /Page /Parent {pages_root} 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] /Resources {res} /Contents {c} 0 R >>"
            )
            .into_bytes(),
        );
        page_nums.push(p);
    }

    // bookmarks: one per chapter
    let mut outline_root = 0usize;
    if !chapters.is_empty() {
        outline_root = o.reserve();
        let item_nums: Vec<usize> = chapters.iter().map(|_| o.reserve()).collect();
        for (ci, ch) in chapters.iter().enumerate() {
            let page_obj = page_nums[front_pages + chapter_starts[ci]];
            let t = if ch.title.trim().is_empty() {
                format!("Chapter {}", ci + 1)
            } else {
                ch.title.trim().to_string()
            };
            let mut d = format!(
                "<< /Title {} /Parent {outline_root} 0 R /Dest [{page_obj} 0 R /Fit] ",
                pdf_text_string(&t)
            );
            if ci > 0 {
                d.push_str(&format!("/Prev {} 0 R ", item_nums[ci - 1]));
            }
            if ci + 1 < item_nums.len() {
                d.push_str(&format!("/Next {} 0 R ", item_nums[ci + 1]));
            }
            d.push_str(">>");
            o.set(item_nums[ci], d.into_bytes());
        }
        o.set(
            outline_root,
            format!(
                "<< /Type /Outlines /First {} 0 R /Last {} 0 R /Count {} >>",
                item_nums[0],
                item_nums[item_nums.len() - 1],
                item_nums.len()
            )
            .into_bytes(),
        );
    }

    let kids: String = page_nums.iter().map(|n| format!("{n} 0 R ")).collect();
    o.set(
        pages_root,
        format!("<< /Type /Pages /Kids [{kids}] /Count {} >>", page_nums.len()).into_bytes(),
    );
    let outlines = if outline_root > 0 {
        format!(" /Outlines {outline_root} 0 R /PageMode /UseOutlines")
    } else {
        String::new()
    };
    o.set(
        catalog,
        format!("<< /Type /Catalog /Pages {pages_root} 0 R{outlines} >>").into_bytes(),
    );
    let author = if opts.author.trim().is_empty() {
        String::new()
    } else {
        format!(" /Author {}", pdf_text_string(opts.author.trim()))
    };
    o.set(
        info,
        format!("<< /Title {}{author} /Producer (Glossarion Rust) >>", pdf_text_string(title)).into_bytes(),
    );

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file: Vec<u8> = b"%PDF-1.5\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::with_capacity(o.objs.len());
    for (i, body) in o.objs.iter().enumerate() {
        offsets.push(file.len());
        file.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        file.extend_from_slice(body);
        file.extend_from_slice(b"\nendobj\n");
    }
    let xref_pos = file.len();
    file.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", o.objs.len() + 1).as_bytes());
    for off in offsets {
        file.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    file.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root {catalog} 0 R /Info {info} 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n",
            o.objs.len() + 1
        )
        .as_bytes(),
    );
    let tmp = out_path.with_extension("pdf.tmp");
    std::fs::write(&tmp, &file)?;
    if out_path.exists() {
        let _ = std::fs::remove_file(out_path);
    }
    std::fs::rename(&tmp, out_path)?;
    Ok(total_pages)
}

/// Render the chapters of an EPUB file (its spine, with the images it holds) to a PDF.
pub fn epub_to_pdf(epub_path: &Path, out_path: &Path, opts: &PdfOptions) -> Result<usize> {
    let meta = crate::epub::inspect_epub(epub_path)?;
    let file = std::fs::File::open(epub_path)?;
    let mut zip = zip::ZipArchive::new(file)?;
    let mut by_lower: HashMap<String, usize> = HashMap::new();
    for i in 0..zip.len() {
        if let Ok(n) = zip.by_index_raw(i).and_then(|e| e.name().map(|n| n.to_ascii_lowercase())) {
            by_lower.insert(n, i);
        }
    }
    let mut read = |name: &str| -> Option<Vec<u8>> {
        let idx = *by_lower.get(&name.to_ascii_lowercase())?;
        let mut entry = zip.by_index(idx).ok()?;
        let mut buf = Vec::new();
        std::io::Read::read_to_end(&mut entry, &mut buf).ok()?;
        Some(buf)
    };
    let mut chapters = Vec::new();
    for ch in &meta.spine {
        let Some(bytes) = read(&ch.full_path) else {
            continue;
        };
        let base_dir = ch
            .full_path
            .rsplit_once('/')
            .map(|(d, _)| d.to_string())
            .unwrap_or_default();
        chapters.push(PdfChapter {
            title: ch.title.clone(),
            html: String::from_utf8_lossy(&bytes).into_owned(),
            base_dir,
        });
    }
    // images are read lazily by the renderer, which needs the archive again
    let mut opts = opts.clone();
    if opts.author.trim().is_empty() {
        opts.author = meta.author.clone();
    }
    let mut cache: HashMap<String, Option<Vec<u8>>> = HashMap::new();
    // collect the image paths up front so the closure below can stay immutable
    for ch in &chapters {
        for b in html_to_blocks(&ch.html) {
            if let Block::Image { src } = b {
                let path = resolve_path(&ch.base_dir, &src);
                if !cache.contains_key(&path) && !path.is_empty() {
                    let bytes = read(&path);
                    cache.insert(path, bytes);
                }
            }
        }
    }
    let loader = |base: &str, src: &str| -> Option<Vec<u8>> {
        cache.get(&resolve_path(base, src)).cloned().flatten()
    };
    render_pdf(out_path, &meta.title, &chapters, &opts, &loader)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_from_html() {
        let html = "<html><head><title>x</title><style>p{}</style></head><body><h1 style=\"text-align:center\">Title</h1><p>One <b>two</b><br/>three &amp; four</p><ul><li>a</li></ul><img src=\"../img/a.jpg\"/></body></html>";
        let b = html_to_blocks(html);
        assert_eq!(
            b[0],
            Block::Heading {
                level: 1,
                text: "Title".into(),
                align: Some(Align::Center)
            }
        );
        assert_eq!(
            b[1],
            Block::Para {
                text: "One two\nthree & four".into(),
                align: None
            }
        );
        assert_eq!(
            b[2],
            Block::Para {
                text: "\u{2022} a".into(),
                align: None
            }
        );
        assert_eq!(b[3], Block::Image { src: "../img/a.jpg".into() });
        assert_eq!(resolve_path("OEBPS/text", "../img/a.jpg"), "OEBPS/img/a.jpg");
    }

    #[test]
    fn unsupported_images_are_converted_by_the_fast_rendering_setting() {
        let mut img = image::RgbaImage::new(3, 2);
        img.put_pixel(0, 0, image::Rgba([255, 0, 0, 0]));
        let mut bmp = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(img).write_to(&mut bmp, image::ImageFormat::Bmp).unwrap();
        let bmp = bmp.into_inner();
        assert!(jpeg_image(&bmp).is_none() && png_image(&bmp).is_none());
        assert!(convert_image(&bmp, Some(80)).is_some());
        assert!(convert_image(&bmp, None).is_some());
        assert!(convert_image(b"not an image", Some(80)).is_none());
        // the compression quality sets the JPEG size
        let mut photo = image::RgbImage::new(64, 64);
        for (x, y, p) in photo.enumerate_pixels_mut() {
            *p = image::Rgb([(x * 4) as u8, (y * 4) as u8, ((x ^ y) * 4) as u8]);
        }
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(photo).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let png = png.into_inner();
        let low = convert_image(&png, Some(10)).unwrap();
        let high = convert_image(&png, Some(95)).unwrap();
        assert!(low.data.len() < high.data.len());
        // the options follow enable_image_compression and image_compression_quality
        let cfg = crate::config::ConfigStore::new(crate::db::Db::open_in_memory().unwrap());
        let mut m = serde_json::Map::new();
        m.insert("enable_image_compression".into(), serde_json::json!(true));
        m.insert("image_compression_quality".into(), serde_json::json!(55));
        cfg.patch(&m).unwrap();
        let o = PdfOptions::from_config(&cfg, "");
        assert!(o.fast_rendering && o.compress_images && o.jpeg_quality == 55);
    }

    #[test]
    fn rapid_compiler_lays_out_the_same_pdf_as_the_standard_one() {
        let png = {
            let mut c = std::io::Cursor::new(Vec::new());
            image::RgbImage::from_pixel(4, 4, image::Rgb([9, 9, 9])).write_to(&mut c, image::ImageFormat::Png).unwrap();
            c.into_inner()
        };
        let chapters: Vec<PdfChapter> = (0..9)
            .map(|i| PdfChapter {
                title: format!("C{i}"),
                html: format!("<body><h1>C{i}</h1><p>{}</p><img src=\"a.png\"/></body>", "text ".repeat(40 * (i + 1))),
                base_dir: String::new(),
            })
            .collect();
        let tmp = tempfile::tempdir().unwrap();
        let loader = |_: &str, _: &str| Some(png.clone());
        let mut pdfs = Vec::new();
        for (rapid, workers, batch) in [(false, 1, 50), (false, 1, 2), (true, 4, 50), (true, 3, 50)] {
            let opts = PdfOptions { rapid_compiler: rapid, workers, render_batch_size: batch, generate_toc: true, ..Default::default() };
            let out = tmp.path().join(format!("{rapid}{workers}{batch}.pdf"));
            render_pdf(&out, "Book", &chapters, &opts, &loader).unwrap();
            pdfs.push(std::fs::read(&out).unwrap());
        }
        assert!(pdfs.iter().all(|p| *p == pdfs[0]));
    }

    #[test]
    fn balanced_jobs_split_by_size_and_keep_order() {
        assert_eq!(balanced_jobs(&[10, 10, 10, 10], 2), vec![0..2, 2..4]);
        assert_eq!(balanced_jobs(&[100, 1, 1, 1], 2), vec![0..1, 1..4]);
        assert_eq!(balanced_jobs(&[5, 5], 8), vec![0..1, 1..2]);
        assert_eq!(balanced_jobs(&[5, 5, 5], 1), vec![0..3]);
        assert!(balanced_jobs(&[], 4).is_empty());
        assert_eq!(resolve_pdf_workers("auto", 8), 4);
        assert_eq!(resolve_pdf_workers("3", 8), 3);
        assert_eq!(resolve_pdf_workers("64", 8), 8);
        assert_eq!(resolve_pdf_workers("x", 1), 1);
    }

    #[test]
    fn tables_are_read_as_rows_of_cells_and_drawn_as_a_grid() {
        let html = "<p>before</p><table><tr><th>Name</th><th>Role</th></tr><tr><td>Ari</td><td>Knight<br/>of the <b>east</b></td></tr><tr><td><img src=\"x.png\"/></td></tr></table><p>after</p>";
        let blocks = html_to_blocks(html);
        assert_eq!(blocks[0], Block::Para { text: "before".into(), align: None });
        assert_eq!(
            blocks[1],
            Block::Table {
                rows: vec![
                    vec![("Name".into(), true), ("Role".into(), true)],
                    vec![("Ari".into(), false), ("Knight\nof the east".into(), false)],
                ]
            }
        );
        assert_eq!(blocks[2], Block::Image { src: "x.png".into() });
        assert_eq!(blocks[3], Block::Para { text: "after".into(), align: None });
        let Block::Table { rows } = &blocks[1] else { unreachable!() };
        let (mode, opts) = (FontMode::Std, PdfOptions::default());
        let mut layout = Layout::new(&mode, &opts);
        layout.table(rows, 10.0);
        let content = String::from_utf8_lossy(&layout.pages[0].content).into_owned();
        assert_eq!(content.matches(" re S").count(), 4, "{content}");
        assert!(content.contains("(Name) Tj") && content.contains("(of the east) Tj"), "{content}");
        let tmp = tempfile::tempdir().unwrap();
        let chapters = vec![PdfChapter { title: "T".into(), html: html.into(), base_dir: String::new() }];
        assert!(render_pdf(&tmp.path().join("t.pdf"), "T", &chapters, &opts, &|_, _| None).unwrap() >= 2);
    }

    #[test]
    fn writes_a_pdf_with_toc_and_page_numbers() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("b.pdf");
        let long = "word ".repeat(1500);
        let chapters = vec![
            PdfChapter {
                title: "One".into(),
                html: format!("<body><h1>One</h1><p>{long}</p></body>"),
                base_dir: String::new(),
            },
            PdfChapter {
                title: "Two (caf\u{e9})".into(),
                html: "<body><p>\u{201C}Hello\u{201D} \u{2014} world</p></body>".into(),
                base_dir: String::new(),
            },
        ];
        let opts = PdfOptions {
            generate_toc: true,
            paragraph_justification: "justify".into(),
            author: "A. Author".into(),
            ..Default::default()
        };
        let pages = render_pdf(&out, "My Book", &chapters, &opts, &|_, _| None).unwrap();
        assert!(pages >= 4, "pages = {pages}");
        let bytes = std::fs::read(&out).unwrap();
        assert!(bytes.starts_with(b"%PDF-1.5"));
        assert!(bytes.ends_with(b"%%EOF\n"));
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("/Type /Catalog"));
        assert!(text.contains("/Outlines"));
        assert!(text.contains(&format!("/Count {pages}")));
    }

    #[test]
    fn png_and_jpeg_headers_are_read() {
        // 1x1 gray PNG
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let ihdr = [0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0];
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&ihdr);
        png.extend_from_slice(&[0, 0, 0, 0]);
        let idat = deflate(&[0, 128]);
        png.extend_from_slice(&(idat.len() as u32).to_be_bytes());
        png.extend_from_slice(b"IDAT");
        png.extend_from_slice(&idat);
        png.extend_from_slice(&[0, 0, 0, 0]);
        png.extend_from_slice(&0u32.to_be_bytes());
        png.extend_from_slice(b"IEND");
        png.extend_from_slice(&[0, 0, 0, 0]);
        let img = png_image(&png).unwrap();
        assert_eq!((img.width, img.height), (1, 1));
        // JPEG header with a SOF0 marker: 3x2, 3 components
        let jpg = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x02, 0x00, 0x03, 0x03, 0x01, 0x22,
            0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF, 0xD9,
        ];
        let j = jpeg_image(&jpg).unwrap();
        assert_eq!((j.width, j.height), (3, 2));
    }
}
