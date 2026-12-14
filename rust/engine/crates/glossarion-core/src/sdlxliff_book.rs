//! SDLXLIFF / XLIFF files as books: the source segments are translated like subtitle cues and the
//! translations are written into the `<target>` elements of the original file (the rest of the file,
//! its states, notes and tool data, stays as it was).

use anyhow::Result;
use regex::Regex;
use std::path::Path;
use std::sync::OnceLock;

use crate::sdlxliff::SdlxliffSegment;
use crate::srt::{SubtitleBatch, SubtitleCue, SubtitleDocument};

/// Segments with source text (the ones that get translated), as indexes into the file's trans-units.
pub struct SdlxliffBook {
    pub segments: Vec<SdlxliffSegment>,
    pub eligible: Vec<usize>,
}

fn decode_entities(s: &str) -> String {
    static NUM: OnceLock<Regex> = OnceLock::new();
    let num = NUM.get_or_init(|| Regex::new(r"&#(x[0-9a-fA-F]+|[0-9]+);").unwrap());
    let replaced = num.replace_all(s, |c: &regex::Captures| {
        let v = &c[1];
        let cp = if let Some(hex) = v.strip_prefix('x') {
            u32::from_str_radix(hex, 16).ok()
        } else {
            v.parse::<u32>().ok()
        };
        cp.and_then(char::from_u32)
            .map(|ch| ch.to_string())
            .unwrap_or_else(|| c[0].to_string())
    });
    replaced
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// The trans-units of an XLIFF text in file order. Only the `<source>` text counts (the segmented
/// copy in `<seg-source>` repeats it); inline tags are dropped.
pub fn parse_units(xml: &str) -> Vec<SdlxliffSegment> {
    static SRC: OnceLock<Regex> = OnceLock::new();
    static TAG: OnceLock<Regex> = OnceLock::new();
    static ID: OnceLock<Regex> = OnceLock::new();
    let src = SRC.get_or_init(|| Regex::new(r"(?s)<source\b[^>]*>(.*?)</source>").unwrap());
    let tag = TAG.get_or_init(|| Regex::new(r"(?s)<[^>]+>").unwrap());
    let id = ID.get_or_init(|| Regex::new(r#"^<trans-unit\b[^>]*?\bid\s*=\s*"([^"]*)""#).unwrap());
    unit_re()
        .find_iter(xml)
        .enumerate()
        .map(|(i, m)| {
            let block = m.as_str();
            let source = src
                .captures(block)
                .map(|c| decode_entities(&tag.replace_all(&c[1], "")))
                .unwrap_or_default();
            SdlxliffSegment {
                id: id
                    .captures(block)
                    .map(|c| c[1].to_string())
                    .unwrap_or_else(|| (i + 1).to_string()),
                source: source.trim().to_string(),
                target: String::new(),
            }
        })
        .collect()
}

pub fn load_book(path: &Path) -> Result<SdlxliffBook> {
    let bytes = std::fs::read(path)?;
    let (xml, _) = crate::subtitle_formats::decode_subtitle(&bytes);
    let segments = parse_units(&xml);
    let eligible = segments
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.source.trim().is_empty())
        .map(|(i, _)| i)
        .collect();
    Ok(SdlxliffBook { segments, eligible })
}

/// HTML batches of the source segments for the standard translation pipeline.
pub fn book_to_batches(book: &SdlxliffBook, per_batch: usize) -> Vec<SubtitleBatch> {
    let doc = SubtitleDocument {
        is_vtt: false,
        header: String::new(),
        cues: book
            .eligible
            .iter()
            .map(|&i| SubtitleCue {
                index: book.segments[i].id.clone(),
                timing: String::new(),
                text: book.segments[i].source.clone(),
            })
            .collect(),
    };
    crate::srt::cues_to_html_batches(&doc, per_batch)
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn unit_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<trans-unit\b.*?</trans-unit>").unwrap())
}

fn target_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?s)<target\b([^>]*?)(?:/>|>.*?</target>)").unwrap())
}

fn mrk_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"<mrk\b[^>]*\bmtype\s*=\s*"seg"[^>]*\bmid\s*=\s*"([^"]*)""#).unwrap()
    })
}

fn set_target(unit: &str, text: &str) -> String {
    let seg_source = unit
        .find("<seg-source")
        .and_then(|s| unit[s..].find("</seg-source>").map(|e| &unit[s..s + e]))
        .unwrap_or("");
    let mids: Vec<String> = mrk_re()
        .captures_iter(seg_source)
        .map(|c| c[1].to_string())
        .collect();
    let escaped = xml_escape(text);
    let inner = if mids.len() == 1 {
        format!("<mrk mtype=\"seg\" mid=\"{}\">{escaped}</mrk>", mids[0])
    } else {
        escaped
    };
    if let Some(m) = target_re().captures(unit) {
        let attrs = m[1].trim_end_matches('/').to_string();
        let whole = m.get(0).unwrap();
        let mut out = String::with_capacity(unit.len() + inner.len());
        out.push_str(&unit[..whole.start()]);
        out.push_str(&format!("<target{attrs}>{inner}</target>"));
        out.push_str(&unit[whole.end()..]);
        return out;
    }
    let anchor = ["</seg-source>", "</source>"]
        .iter()
        .find_map(|tag| unit.rfind(tag).map(|p| p + tag.len()));
    match anchor {
        Some(pos) => format!(
            "{}<target>{inner}</target>{}",
            &unit[..pos],
            &unit[pos..]
        ),
        None => unit.to_string(),
    }
}

/// Write `translations[k]` (for `book.eligible[k]`) into the targets of `original_xml`. An empty
/// translation leaves that unit as it is.
pub fn write_targets(original_xml: &str, book: &SdlxliffBook, translations: &[String]) -> (String, usize) {
    let mut by_unit: std::collections::HashMap<usize, &str> = std::collections::HashMap::new();
    for (k, &unit_idx) in book.eligible.iter().enumerate() {
        if let Some(t) = translations.get(k) {
            if !t.trim().is_empty() {
                by_unit.insert(unit_idx, t.trim());
            }
        }
    }
    let mut out = String::with_capacity(original_xml.len() + 1024);
    let mut last = 0usize;
    let mut written = 0usize;
    for (i, m) in unit_re().find_iter(original_xml).enumerate() {
        out.push_str(&original_xml[last..m.start()]);
        match by_unit.get(&i) {
            Some(t) => {
                out.push_str(&set_target(m.as_str(), t));
                written += 1;
            }
            None => out.push_str(m.as_str()),
        }
        last = m.end();
    }
    out.push_str(&original_xml[last..]);
    (out, written)
}

#[cfg(test)]
mod tests {
    use super::*;

    const XML: &str = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<xliff version=\"1.2\" xmlns=\"urn:oasis:names:tc:xliff:document:1.2\"><file original=\"a\"><body>\n<trans-unit id=\"1\"><source>你好</source><seg-source><mrk mtype=\"seg\" mid=\"1\">你好</mrk></seg-source><target><mrk mtype=\"seg\" mid=\"1\"></mrk></target></trans-unit>\n<trans-unit id=\"2\"><source></source></trans-unit>\n<trans-unit id=\"3\"><source>再见 &amp; 谢谢</source></trans-unit>\n</body></file></xliff>";

    #[test]
    fn fills_targets_and_keeps_the_rest() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("a.sdlxliff");
        std::fs::write(&p, XML).unwrap();
        let book = load_book(&p).unwrap();
        assert_eq!(book.eligible, vec![0, 2]);
        let batches = book_to_batches(&book, 40);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].cue_count, 2);
        let (out, n) = write_targets(XML, &book, &["Hello".into(), "Bye & thanks".into()]);
        assert_eq!(n, 2);
        assert!(out.contains("<target><mrk mtype=\"seg\" mid=\"1\">Hello</mrk></target>"));
        assert!(out.contains("<source>再见 &amp; 谢谢</source><target>Bye &amp; thanks</target>"));
        assert!(out.contains("<trans-unit id=\"2\"><source></source></trans-unit>"));
    }
}
