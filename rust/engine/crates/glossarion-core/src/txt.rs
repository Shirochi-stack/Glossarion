use anyhow::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextChapter {
    pub index: usize,
    pub title: String,
    pub html: String,
}

fn chapter_heading_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?m)^\s*(?:第[0-9一二三四五六七八九十百千万零〇两]+[章节回卷部话集].*|Chapter\s+\d+.*|CHAPTER\s+\d+.*|Prologue.*|Epilogue.*|序章.*|终章.*|#{1,3}\s+.+)\s*$").unwrap()
    })
}

fn text_to_html(title: &str, body: &str) -> String {
    let mut html = format!("<h1>{}</h1>\n", html_escape(title));
    for line in body.lines() {
        let t = line.trim();
        if !t.is_empty() {
            html.push_str("<p>");
            html.push_str(&html_escape(t));
            html.push_str("</p>\n");
        }
    }
    html
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Split a plain-text or Markdown novel into structured HTML chapters.
pub fn split_text_file(path: &Path) -> Result<Vec<TextChapter>> {
    let raw = std::fs::read_to_string(path)?;
    let matches: Vec<(usize, usize, String)> = chapter_heading_re()
        .find_iter(&raw)
        .map(|m| {
            (
                m.start(),
                m.end(),
                m.as_str().trim().trim_start_matches('#').trim().to_string(),
            )
        })
        .collect();

    let mut chapters = Vec::new();
    if matches.is_empty() {
        // Fallback: split into ~6,000-char sections on blank lines
        let mut buf = String::new();
        let mut idx = 0usize;
        for para in raw.split("\n\n") {
            let t = para.trim();
            if t.is_empty() {
                continue;
            }
            if !buf.is_empty() && buf.len() + t.len() > 6000 {
                idx += 1;
                let title = format!("Section {idx}");
                chapters.push(TextChapter {
                    index: idx - 1,
                    html: text_to_html(&title, &buf),
                    title,
                });
                buf.clear();
            }
            buf.push_str(t);
            buf.push('\n');
        }
        if !buf.trim().is_empty() {
            idx += 1;
            let title = format!("Section {idx}");
            chapters.push(TextChapter {
                index: idx - 1,
                html: text_to_html(&title, &buf),
                title,
            });
        }
        return Ok(chapters);
    }

    // Optional preamble before first heading
    let first_start = matches[0].0;
    let preamble = raw[..first_start].trim();
    if preamble.chars().count() >= 40 {
        chapters.push(TextChapter {
            index: 0,
            title: "Prologue".into(),
            html: text_to_html("Prologue", preamble),
        });
    }

    for i in 0..matches.len() {
        let (_, end, ref heading) = matches[i];
        let next_start = matches.get(i + 1).map(|m| m.0).unwrap_or(raw.len());
        let body = raw[end..next_start].trim();
        let idx = chapters.len();
        chapters.push(TextChapter {
            index: idx,
            title: heading.clone(),
            html: text_to_html(heading, body),
        });
    }

    Ok(chapters)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_chinese_and_english_text_chapters() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("novel.txt");
        std::fs::write(
            &p,
            "第一章 开始\n这是第一段。\n这是第二段。\n\n第二章 继续\n故事继续发展。\n",
        )
        .unwrap();
        let chs = split_text_file(&p).unwrap();
        assert_eq!(chs.len(), 2);
        assert_eq!(chs[0].title, "第一章 开始");
        assert!(chs[0].html.contains("<p>这是第一段。</p>"));
        assert_eq!(chs[1].title, "第二章 继续");
    }
}
