//! ASS / SSA / SBV / LRC subtitle support (port of `src/subtitle_processor.py`).
//!
//! Like the Python app, the translatable dialogue is found as *spans* of the source text. Everything
//! outside the spans (timings, styles, metadata) is never sent to the model and is kept byte for byte.
//! Markup inside a span (`{\an8}`, `<i>`, `\N`, `[br]`, entities) is masked as `[[SUB_TAG_ssssss_nnnn]]`
//! placeholders before translation and put back afterwards.

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

use crate::srt::{SubtitleBatch, SubtitleCue, SubtitleDocument};

/// Every extension the subtitle pipeline takes (same list as `SUBTITLE_EXTENSIONS` in Python).
pub const SUBTITLE_EXTENSIONS: [&str; 6] = ["srt", "ass", "ssa", "vtt", "sbv", "lrc"];

/// The span-based formats handled in this module (`srt` and `vtt` keep the cue based path in `srt.rs`).
pub fn is_span_format(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "ass" | "ssa" | "sbv" | "lrc"
    )
}

pub fn is_subtitle_ext(ext: &str) -> bool {
    SUBTITLE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

/// A byte range of the decoded source text that holds dialogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawSpan {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanSegment {
    pub start: usize,
    pub end: usize,
    /// The span text with markup replaced by placeholders (this is what gets translated).
    pub masked: String,
    /// (placeholder, original markup) in order.
    pub tokens: Vec<(String, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanDocument {
    pub ext: String,
    pub source: String,
    /// The source started with a byte order mark (kept when the file is written back).
    pub bom: bool,
    pub segments: Vec<SpanSegment>,
}

/// Decode subtitle bytes like `_decode_subtitle` does: BOM aware, UTF-8, then Windows-1252.
pub fn decode_subtitle(data: &[u8]) -> (String, bool) {
    if data.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return (String::from_utf8_lossy(&data[3..]).into_owned(), true);
    }
    if data.starts_with(&[0xFF, 0xFE]) || data.starts_with(&[0xFE, 0xFF]) {
        let le = data[0] == 0xFF;
        let units: Vec<u16> = data[2..]
            .chunks_exact(2)
            .map(|c| {
                if le {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                }
            })
            .collect();
        return (String::from_utf16_lossy(&units), true);
    }
    match std::str::from_utf8(data) {
        Ok(s) => (s.to_string(), false),
        Err(_) => (data.iter().map(|&b| cp1252_char(b)).collect(), false),
    }
}

/// The name of a font file (.ttf, .otf, the first of a .ttc) in a subtitle style; None when it is no font.
pub fn font_family(data: &[u8]) -> Option<String> {
    let face = ttf_parser::Face::parse(data, 0).ok()?;
    let names = || face.names().into_iter().filter(|n| n.name_id == ttf_parser::name_id::FAMILY);
    let latin = |n: ttf_parser::name::Name| n.name.iter().map(|b| *b as char).collect::<String>();
    names()
        .find(|n| n.is_unicode() && n.language_id == 0x0409) // English
        .or_else(|| names().find(|n| n.is_unicode()))
        .and_then(|n| n.to_string())
        .or_else(|| names().next().map(latin))
        .filter(|name| !name.trim().is_empty())
}

fn cp1252_char(b: u8) -> char {
    const HIGH: [u16; 32] = [
        0x20AC, 0x81, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160,
        0x2039, 0x0152, 0x8D, 0x017D, 0x8F, 0x90, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013,
        0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x9D, 0x017E, 0x0178,
    ];
    if (0x80..0xA0).contains(&b) {
        char::from_u32(HIGH[(b - 0x80) as usize] as u32).unwrap_or('?')
    } else {
        b as char
    }
}

struct Line {
    start: usize,
    content_end: usize,
}

fn line_records(text: &str) -> Vec<Line> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let mut i = pos;
        while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
            i += 1;
        }
        let content_end = i;
        if i < bytes.len() {
            if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 2;
            } else {
                i += 1;
            }
        }
        out.push(Line {
            start: pos,
            content_end,
        });
        pos = i;
    }
    out
}

fn vtt_timing_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:\d+:)?\d{1,2}:\d{2}[,.]\d{1,3}\s*-->\s*(?:\d+:)?\d{1,2}:\d{2}[,.]\d{1,3}(?:\s+.*)?$",
        )
        .unwrap()
    })
}

fn sbv_timing_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*\d{1,3}:\d{2}:\d{2}\.\d{1,3}\s*,\s*\d{1,3}:\d{2}:\d{2}\.\d{1,3}\s*$")
            .unwrap()
    })
}

fn lrc_leading_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(?:\x{FEFF}?\s*)(?:\[(?:\d{1,3}:)?\d{1,3}:\d{2}(?:[.,]\d{1,3})?\])+").unwrap()
    })
}

fn only_digits(s: &str) -> bool {
    let t = s.trim();
    !t.is_empty() && t.chars().all(|c| c.is_ascii_digit())
}

/// WebVTT and SBV: a cue is the lines after its timing up to the first blank line.
fn extract_blank_ended_spans(text: &str, timing: &Regex) -> Vec<RawSpan> {
    let lines = line_records(text);
    let line_text = |i: usize| &text[lines[i].start..lines[i].content_end];
    let mut spans = Vec::new();
    for index in 0..lines.len() {
        if !timing.is_match(line_text(index)) {
            continue;
        }
        let mut cue_end = index + 1;
        while cue_end < lines.len()
            && !line_text(cue_end).trim().is_empty()
            && !timing.is_match(line_text(cue_end))
        {
            cue_end += 1;
        }
        if cue_end < lines.len()
            && cue_end > index + 1
            && timing.is_match(line_text(cue_end))
            && only_digits(line_text(cue_end - 1))
        {
            cue_end -= 1;
        }
        if cue_end == index + 1 {
            continue;
        }
        let start = lines[index + 1].start;
        let end = lines[cue_end - 1].content_end;
        if end > start {
            spans.push(RawSpan { start, end });
        }
    }
    spans
}

fn ass_text_offset(payload: &str, field_count: usize) -> Option<usize> {
    if field_count <= 1 {
        return Some(0);
    }
    let mut cursor = 0usize;
    for _ in 0..field_count - 1 {
        let comma = payload[cursor..].find(',')?;
        cursor += comma + 1;
    }
    Some(cursor)
}

fn extract_ass_spans(text: &str) -> Vec<RawSpan> {
    static SECTION: OnceLock<Regex> = OnceLock::new();
    static FORMAT: OnceLock<Regex> = OnceLock::new();
    static DIALOGUE: OnceLock<Regex> = OnceLock::new();
    let section = SECTION.get_or_init(|| Regex::new(r"^\s*\[([^\]]+)\]\s*$").unwrap());
    let format = FORMAT.get_or_init(|| Regex::new(r"(?i)^\s*Format\s*:\s*(.*)$").unwrap());
    let dialogue =
        DIALOGUE.get_or_init(|| Regex::new(r"(?i)^(\s*Dialogue\s*:\s*)(.*)$").unwrap());

    let mut spans = Vec::new();
    let mut in_events = false;
    let mut event_format: Option<Vec<String>> = None;
    for line in line_records(text) {
        let line_text = &text[line.start..line.content_end];
        if let Some(c) = section.captures(line_text) {
            in_events = c[1].trim().to_lowercase() == "events";
            event_format = None;
            continue;
        }
        if !in_events {
            continue;
        }
        if let Some(c) = format.captures(line_text) {
            event_format = Some(c[1].split(',').map(|f| f.trim().to_lowercase()).collect());
            continue;
        }
        let Some(d) = dialogue.captures(line_text) else {
            continue;
        };
        let fields: Vec<String> = event_format.clone().unwrap_or_else(|| {
            [
                "layer", "start", "end", "style", "name", "marginl", "marginr", "marginv",
                "effect", "text",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect()
        });
        let Some(text_index) = fields.iter().position(|f| f == "text") else {
            continue;
        };
        if text_index != fields.len() - 1 {
            continue;
        }
        let payload_match = d.get(2).unwrap();
        let Some(offset) = ass_text_offset(payload_match.as_str(), fields.len()) else {
            continue;
        };
        let start = line.start + payload_match.start() + offset;
        let end = line.content_end;
        if end > start {
            spans.push(RawSpan { start, end });
        }
    }
    spans
}

fn extract_lrc_spans(text: &str) -> Vec<RawSpan> {
    let mut spans = Vec::new();
    for line in line_records(text) {
        let line_text = &text[line.start..line.content_end];
        let Some(m) = lrc_leading_re().find(line_text) else {
            continue;
        };
        if line_text[m.end()..].trim().is_empty() {
            continue;
        }
        let start = line.start + m.end();
        if line.content_end > start {
            spans.push(RawSpan {
                start,
                end: line.content_end,
            });
        }
    }
    spans
}

/// The translatable spans of a subtitle source for `ext` (`ass`, `ssa`, `sbv`, `lrc`, also `vtt`).
pub fn extract_spans(text: &str, ext: &str) -> Vec<RawSpan> {
    match ext.to_ascii_lowercase().as_str() {
        "ass" | "ssa" => extract_ass_spans(text),
        "vtt" => extract_blank_ended_spans(text, vtt_timing_re()),
        "sbv" => extract_blank_ended_spans(text, sbv_timing_re()),
        "lrc" => extract_lrc_spans(text),
        _ => Vec::new(),
    }
}

fn protected_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)<[^>\r\n]+>|\{[^{}\r\n]*\}|\\[Nnh]|\[br\]|&(?:amp|lt|gt|nbsp|lrm|rlm);")
            .unwrap()
    })
}

fn drawing_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\\p(\d+)").unwrap())
}

fn placeholder_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\[\[SUB_TAG_\d{6}_\d{4}\]\]").unwrap())
}

fn next_placeholder(segment_index: usize, counter: usize) -> String {
    format!("[[SUB_TAG_{segment_index:06}_{counter:04}]]")
}

/// Mask markup, ASS override blocks, escapes and drawing commands (Python `_protect_subtitle_text`).
pub fn protect_text(text: &str, segment_index: usize) -> (String, Vec<(String, String)>) {
    let mut tokens: Vec<(String, String)> = Vec::new();
    let mut out = String::new();
    let mut cursor = 0usize;
    let mut drawing_mode = 0u32;
    let add = |value: &str, out: &mut String, tokens: &mut Vec<(String, String)>| {
        let ph = next_placeholder(segment_index, tokens.len());
        tokens.push((ph.clone(), value.to_string()));
        out.push_str(&ph);
    };
    for m in protected_re().find_iter(text) {
        let between = &text[cursor..m.start()];
        if !between.is_empty() {
            if drawing_mode != 0 {
                add(between, &mut out, &mut tokens);
            } else {
                out.push_str(between);
            }
        }
        let value = m.as_str();
        add(value, &mut out, &mut tokens);
        if value.starts_with('{') {
            if let Some(last) = drawing_re().captures_iter(value).last() {
                drawing_mode = last[1].parse().unwrap_or(0);
            }
        }
        cursor = m.end();
    }
    let tail = &text[cursor..];
    if !tail.is_empty() {
        if drawing_mode != 0 {
            add(tail, &mut out, &mut tokens);
        } else {
            out.push_str(tail);
        }
    }
    (out, tokens)
}

fn has_translatable_text(masked: &str) -> bool {
    !placeholder_re().replace_all(masked, "").trim().is_empty()
}

/// Build the segment list for a decoded subtitle source.
pub fn parse_span_document(data: &[u8], ext: &str) -> SpanDocument {
    let (source, bom) = decode_subtitle(data);
    let mut segments = Vec::new();
    for sp in extract_spans(&source, ext) {
        let original = &source[sp.start..sp.end];
        let (masked, tokens) = protect_text(original, segments.len() + 1);
        if !has_translatable_text(&masked) {
            continue;
        }
        segments.push(SpanSegment {
            start: sp.start,
            end: sp.end,
            masked,
            tokens,
        });
    }
    SpanDocument {
        ext: ext.to_ascii_lowercase(),
        source,
        bom,
        segments,
    }
}

/// Put the original markup back into a translated segment. `None` when the model dropped a placeholder
/// (then the original dialogue is kept, as Python does).
pub fn restore_placeholders(translated: &str, seg: &SpanSegment) -> Option<String> {
    let mut out = translated.to_string();
    for (ph, value) in &seg.tokens {
        if !out.contains(ph.as_str()) {
            return None;
        }
        out = out.replacen(ph.as_str(), value, 1);
    }
    // a placeholder repeated by the model has no source markup behind it
    if placeholder_re().is_match(&out) {
        return None;
    }
    Some(out)
}

fn clean_translation(text: &str, ext: &str) -> String {
    let t = text.replace('\r', "");
    match ext {
        "ass" | "ssa" => t.trim().replace('\n', "\\N"),
        "lrc" => t.trim().replace('\n', " "),
        _ => t.trim().to_string(),
    }
}

/// Splice the translations (one per segment, in order) into the source. Empty translations and those
/// that lost a placeholder keep the original text. Returns the new text and how many were replaced.
pub fn rebuild_span_document(doc: &SpanDocument, translated: &[String]) -> (String, usize) {
    let mut replacements: Vec<(usize, usize, String)> = Vec::new();
    for (i, seg) in doc.segments.iter().enumerate() {
        let Some(t) = translated.get(i) else { continue };
        if t.trim().is_empty() {
            continue;
        }
        if let Some(restored) = restore_placeholders(&clean_translation(t, &doc.ext), seg) {
            replacements.push((seg.start, seg.end, restored));
        }
    }
    let count = replacements.len();
    let mut out = doc.source.clone();
    replacements.sort_by(|a, b| b.0.cmp(&a.0));
    for (start, end, text) in replacements {
        out.replace_range(start..end, &text);
    }
    (out, count)
}

/// Bytes to write for a rebuilt subtitle (UTF-8, with a BOM when the source had one).
pub fn encode_subtitle(text: &str, bom: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if bom {
        out.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
    }
    out.extend_from_slice(text.as_bytes());
    out
}

/// A span document seen as a cue document (so the SRT batching and the cue editor can be reused).
pub fn span_document_to_cues(doc: &SpanDocument) -> SubtitleDocument {
    SubtitleDocument {
        is_vtt: false,
        header: String::new(),
        cues: doc
            .segments
            .iter()
            .enumerate()
            .map(|(i, s)| SubtitleCue {
                index: (i + 1).to_string(),
                timing: String::new(),
                text: s.masked.clone(),
            })
            .collect(),
    }
}

/// HTML batches (`<p data-cue="i">`) for the standard translation pipeline.
pub fn span_document_to_batches(doc: &SpanDocument, per_batch: usize) -> Vec<SubtitleBatch> {
    crate::srt::cues_to_html_batches(&span_document_to_cues(doc), per_batch)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASS: &str = "[Script Info]\nTitle: x\n\n[V4+ Styles]\nFormat: Name, Fontname\nStyle: Default,Arial\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\an8}你好，世界\\N第二行\nDialogue: 0,0:00:04.00,0:00:05.00,Default,,0,0,0,,{\\p1}m 0 0 l 10 10{\\p0}\nComment: 0,0:00:06.00,0:00:07.00,Default,,0,0,0,,note\n";

    #[test]
    fn ass_spans_keep_commas_in_text_and_skip_drawings() {
        let doc = parse_span_document(ASS.as_bytes(), "ass");
        assert_eq!(doc.segments.len(), 1);
        let seg = &doc.segments[0];
        assert!(seg.masked.contains("你好，世界"));
        assert!(seg.masked.contains("[[SUB_TAG_000001_0000]]"));
        assert_eq!(seg.tokens[0].1, "{\\an8}");
        let (out, n) = rebuild_span_document(
            &doc,
            &["[[SUB_TAG_000001_0000]]Hello, world[[SUB_TAG_000001_0001]]Second line".into()],
        );
        assert_eq!(n, 1);
        assert!(out.contains(",,{\\an8}Hello, world\\NSecond line\n"));
        assert!(out.contains("Dialogue: 0,0:00:04.00"));
        assert!(out.contains("Comment: 0,0:00:06.00"));
    }

    #[test]
    fn lost_placeholder_keeps_the_original() {
        let doc = parse_span_document(ASS.as_bytes(), "ass");
        let (out, n) = rebuild_span_document(&doc, &["Hello".into()]);
        assert_eq!(n, 0);
        assert_eq!(out, ASS);
    }

    #[test]
    fn sbv_and_lrc() {
        let sbv = "0:00:01.000,0:00:03.000\n你好[br]世界\n\n0:00:04.000,0:00:05.000\n再见\n";
        let d = parse_span_document(sbv.as_bytes(), "sbv");
        assert_eq!(d.segments.len(), 2);
        let (out, n) = rebuild_span_document(
            &d,
            &["Hi[[SUB_TAG_000001_0000]]there".into(), "Bye".into()],
        );
        assert_eq!(n, 2);
        assert!(out.contains("0:00:01.000,0:00:03.000\nHi[br]there\n"));
        assert!(out.contains("0:00:04.000,0:00:05.000\nBye\n"));

        let lrc = "[ar:Someone]\n[00:01.00]你好\n[00:02.50][00:09.00]再见\n[00:03.00]\n";
        let d = parse_span_document(lrc.as_bytes(), "lrc");
        assert_eq!(d.segments.len(), 2);
        let (out, _) = rebuild_span_document(&d, &["Hello".into(), "Bye".into()]);
        assert!(out.contains("[ar:Someone]\n[00:01.00]Hello\n[00:02.50][00:09.00]Bye\n"));
    }

    #[test]
    fn decodes_utf16_and_cp1252() {
        let mut data = vec![0xFF, 0xFE];
        for u in "ab".encode_utf16() {
            data.extend_from_slice(&u.to_le_bytes());
        }
        assert_eq!(decode_subtitle(&data), ("ab".to_string(), true));
        let (s, bom) = decode_subtitle(&[0x93, b'x', 0x94]);
        assert_eq!(s, "\u{201C}x\u{201D}");
        assert!(!bom);
    }
}
