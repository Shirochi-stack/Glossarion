//! Lightweight `.srt` / `.vtt` subtitle parser & timing-preserving rebuilder.
//! Translates only cue text while keeping every cue number, timestamp, and header intact.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleCue {
    pub index: String,
    pub timing: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubtitleDocument {
    pub is_vtt: bool,
    pub header: String,
    pub cues: Vec<SubtitleCue>,
}

/// Parse an `.srt` or `.vtt` file into structured cues with preserved timestamps.
pub fn parse_subtitles(raw: &str) -> SubtitleDocument {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let trimmed = normalized.trim_start_matches('\u{feff}');
    let is_vtt = trimmed.starts_with("WEBVTT");
    let mut header = String::new();
    let mut cues = Vec::new();

    for (block_idx, block) in trimmed.split("\n\n").enumerate() {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        if block_idx == 0 && is_vtt && lines[0].starts_with("WEBVTT") {
            header = lines.join("\n");
            continue;
        }
        // Locate the timing line containing `-->`
        let Some(t_pos) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let index = if t_pos > 0 {
            lines[0].trim().to_string()
        } else {
            (cues.len() + 1).to_string()
        };
        let timing = lines[t_pos].trim().to_string();
        let text = lines[t_pos + 1..].join("\n");
        cues.push(SubtitleCue {
            index,
            timing,
            text,
        });
    }

    SubtitleDocument {
        is_vtt,
        header,
        cues,
    }
}

/// Rebuild a valid `.srt` or `.vtt` file using translated cue texts while preserving all timings.
pub fn rebuild_subtitles(doc: &SubtitleDocument, translated_texts: &[String]) -> String {
    let mut out = String::new();
    if doc.is_vtt {
        if doc.header.is_empty() {
            out.push_str("WEBVTT\n\n");
        } else {
            out.push_str(&doc.header);
            out.push_str("\n\n");
        }
    }
    for (i, cue) in doc.cues.iter().enumerate() {
        let text = translated_texts
            .get(i)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or(&cue.text);
        if !doc.is_vtt || !cue.index.is_empty() {
            out.push_str(&cue.index);
            out.push('\n');
        }
        out.push_str(&cue.timing);
        out.push('\n');
        out.push_str(text);
        out.push_str("\n\n");
    }
    out
}

#[derive(Debug, Clone)]
pub struct SubtitleBatch {
    pub index: usize,
    pub title: String,
    pub html: String,
    pub cue_count: usize,
}

/// Group subtitle cues into HTML batches (`<p data-cue="i">...</p>`) so the standard translation
/// pipeline translates only cue text while preserving exact cue alignment.
pub fn cues_to_html_batches(doc: &SubtitleDocument, cues_per_batch: usize) -> Vec<SubtitleBatch> {
    let batch_size = cues_per_batch.max(1);
    let mut out = Vec::new();
    for (b_idx, chunk) in doc.cues.chunks(batch_size).enumerate() {
        let start_num = b_idx * batch_size + 1;
        let end_num = start_num + chunk.len().saturating_sub(1);
        let mut html =
            String::from("<!DOCTYPE html><html><head><meta charset=\"utf-8\"/></head><body>\n");
        for (offset, cue) in chunk.iter().enumerate() {
            let cue_idx = b_idx * batch_size + offset;
            let escaped = cue
                .text
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('\n', "<br/>");
            html.push_str(&format!("<p data-cue=\"{cue_idx}\">{escaped}</p>\n"));
        }
        html.push_str("</body></html>\n");
        out.push(SubtitleBatch {
            index: b_idx,
            title: format!("Subtitles {start_num}-{end_num}"),
            html,
            cue_count: chunk.len(),
        });
    }
    out
}

/// Extract translated cue lines back from translated batch HTML (matching `<p>` tags in order).
pub fn extract_translated_cues_from_html(html: &str) -> Vec<String> {
    static P_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static BR_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static TAG_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let p_re = P_RE.get_or_init(|| regex::Regex::new(r"(?is)<p\b[^>]*>(.*?)</p>").unwrap());
    let br_re = BR_RE.get_or_init(|| regex::Regex::new(r"(?is)<br\s*/?>").unwrap());
    let tag_re = TAG_RE.get_or_init(|| regex::Regex::new(r"(?is)<[^>]+>").unwrap());

    let mut out = Vec::new();
    for cap in p_re.captures_iter(html) {
        let with_nl = br_re.replace_all(&cap[1], "\n");
        let plain = tag_re.replace_all(&with_nl, "");
        let decoded = plain
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .trim()
            .to_string();
        out.push(decoded);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_srt_preserving_all_timestamps() {
        let src = "1\n00:00:01,000 --> 00:00:03,500\n你好，世界。\n第二行。\n\n2\n00:00:04,000 --> 00:00:06,250\n再见！\n";
        let doc = parse_subtitles(src);
        assert!(!doc.is_vtt);
        assert_eq!(doc.cues.len(), 2);
        assert_eq!(doc.cues[0].timing, "00:00:01,000 --> 00:00:03,500");
        assert_eq!(doc.cues[0].text, "你好，世界。\n第二行。");

        let rebuilt = rebuild_subtitles(
            &doc,
            &["Hello, world.\nLine two.".into(), "Goodbye!".into()],
        );
        assert!(rebuilt.contains("00:00:01,000 --> 00:00:03,500\nHello, world.\nLine two."));
        assert!(rebuilt.contains("00:00:04,000 --> 00:00:06,250\nGoodbye!"));
    }
}
