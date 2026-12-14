//! Markdown / plain text sidecars of the translated chapters (port of `src/md_txt_sidecar_writer.py`).
//! With `output_md` / `output_txt` on, every translated chapter `X.html` also gets `MD/X.md` and
//! `TXT/X.txt`. Both files hold the same text (html2text style Markdown without the backslash escapes).

use anyhow::Result;
use regex::Regex;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

fn decode_entities(s: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);").unwrap());
    re.replace_all(s, |c: &regex::Captures| {
        let e = &c[1];
        let ch = if let Some(hex) = e.strip_prefix("#x").or_else(|| e.strip_prefix("#X")) {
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
                "hellip" => Some('\u{2026}'),
                "mdash" => Some('\u{2014}'),
                "ndash" => Some('\u{2013}'),
                "lsquo" => Some('\u{2018}'),
                "rsquo" => Some('\u{2019}'),
                "ldquo" => Some('\u{201C}'),
                "rdquo" => Some('\u{201D}'),
                _ => None,
            }
        };
        ch.map(|c| c.to_string()).unwrap_or_else(|| c[0].to_string())
    })
    .into_owned()
}

fn attr(attrs: &str, name: &str) -> Option<String> {
    let re = Regex::new(&format!(r#"(?is)\b{name}\s*=\s*(?:"([^"]*)"|'([^']*)')"#)).ok()?;
    re.captures(attrs)
        .map(|c| decode_entities(c.get(1).or_else(|| c.get(2)).map(|m| m.as_str()).unwrap_or("")))
}

/// Translated chapter HTML to Markdown text.
pub fn html_to_markdown(html: &str) -> String {
    static TOKEN: OnceLock<Regex> = OnceLock::new();
    let token = TOKEN.get_or_init(|| {
        Regex::new(r"(?is)<!--.*?-->|<(/?)([a-zA-Z][a-zA-Z0-9:]*)((?:\x22[^\x22]*\x22|'[^']*'|[^>\x22'])*)>").unwrap()
    });
    let mut out = String::new();
    let mut skip: Option<String> = None;
    let mut link: Option<String> = None;
    let mut last = 0usize;
    let block_break = |out: &mut String| {
        let t = out.trim_end_matches([' ', '\t']);
        let len = t.len();
        out.truncate(len);
        if !out.is_empty() && !out.ends_with("\n\n") {
            if out.ends_with('\n') {
                out.push('\n');
            } else {
                out.push_str("\n\n");
            }
        }
    };
    for m in token.captures_iter(html) {
        let whole = m.get(0).unwrap();
        let between = &html[last..whole.start()];
        last = whole.end();
        if skip.is_none() && !between.is_empty() {
            let t = decode_entities(between).replace(['\n', '\r', '\t'], " ");
            let collapsed: String = {
                let mut s = String::with_capacity(t.len());
                let mut prev_space = out.ends_with(' ') || out.ends_with('\n') || out.is_empty();
                for c in t.chars() {
                    if c == ' ' {
                        if !prev_space {
                            s.push(' ');
                        }
                        prev_space = true;
                    } else {
                        s.push(c);
                        prev_space = false;
                    }
                }
                s
            };
            out.push_str(&collapsed);
        }
        let Some(name_m) = m.get(2) else { continue };
        let closing = &m[1] == "/";
        let name = name_m.as_str().to_ascii_lowercase();
        let attrs = m.get(3).map(|a| a.as_str()).unwrap_or("");
        if let Some(until) = &skip {
            if closing && &name == until {
                skip = None;
            }
            continue;
        }
        match name.as_str() {
            "head" | "script" | "style" if !closing => skip = Some(name.clone()),
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                block_break(&mut out);
                if !closing {
                    let n = (name.as_bytes()[1] - b'0') as usize;
                    out.push_str(&"#".repeat(n));
                    out.push(' ');
                }
            }
            "p" | "div" | "blockquote" | "section" | "article" | "ul" | "ol" | "table" | "tr"
            | "figure" | "pre" => block_break(&mut out),
            "li" => {
                if !closing {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push('\n');
                    }
                    out.push_str("  * ");
                }
            }
            "br" => {
                out.push('\n');
            }
            "hr" => {
                block_break(&mut out);
                out.push_str("* * *");
                block_break(&mut out);
            }
            "b" | "strong" => out.push_str("**"),
            "i" | "em" => out.push('_'),
            "img" => {
                let src = attr(attrs, "src").unwrap_or_default();
                let alt = attr(attrs, "alt").unwrap_or_default();
                if !src.is_empty() {
                    out.push_str(&format!("![{alt}]({src})"));
                }
            }
            "a" => {
                if !closing {
                    link = attr(attrs, "href").filter(|h| !h.is_empty() && !h.starts_with('#'));
                    if link.is_some() {
                        out.push('[');
                    }
                } else if let Some(h) = link.take() {
                    out.push_str(&format!("]({h})"));
                }
            }
            _ => {}
        }
    }
    out.push_str(&decode_entities(&html[last..]).replace(['\n', '\r'], " ").trim_matches(|c| c == '<').to_string());
    // trailing spaces before line breaks and runs of blank lines
    static TRAIL: OnceLock<Regex> = OnceLock::new();
    static BLANKS: OnceLock<Regex> = OnceLock::new();
    let trail = TRAIL.get_or_init(|| Regex::new(r"[ \t]+\n").unwrap());
    let blanks = BLANKS.get_or_init(|| Regex::new(r"\n{3,}").unwrap());
    let cleaned = trail.replace_all(&out, "\n");
    let cleaned = blanks.replace_all(&cleaned, "\n\n");
    strip_markdown_escapes(cleaned.trim())
}

/// html2text escapes Markdown characters with a backslash; a plain export has no use for those.
pub fn strip_markdown_escapes(text: &str) -> String {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"\\([\\`*_{}\[\]()#+.!>~|-])").unwrap());
    re.replace_all(text, "$1").into_owned()
}

fn html_stem(output_filename: &str) -> Option<String> {
    let name = output_filename.replace('\\', "/");
    let leaf = name.rsplit('/').next()?;
    let (stem, ext) = leaf.rsplit_once('.')?;
    matches!(ext.to_ascii_lowercase().as_str(), "html" | "htm" | "xhtml").then(|| stem.to_string())
}

/// Write `MD/<stem>.md` and/or `TXT/<stem>.txt` for one translated chapter. Returns the files written.
pub fn write_sidecars(
    output_dir: &Path,
    output_filename: &str,
    html: &str,
    do_md: bool,
    do_txt: bool,
) -> Result<Vec<PathBuf>> {
    let mut written = Vec::new();
    if !(do_md || do_txt) {
        return Ok(written);
    }
    let Some(stem) = html_stem(output_filename) else {
        return Ok(written);
    };
    let text = html_to_markdown(html);
    if do_md {
        let dir = output_dir.join("MD");
        std::fs::create_dir_all(&dir)?;
        let p = dir.join(format!("{stem}.md"));
        std::fs::write(&p, &text)?;
        written.push(p);
    }
    if do_txt {
        let dir = output_dir.join("TXT");
        std::fs::create_dir_all(&dir)?;
        let p = dir.join(format!("{stem}.txt"));
        std::fs::write(&p, &text)?;
        written.push(p);
    }
    Ok(written)
}

/// (Re)generate the sidecars of every HTML file at the root of an output folder.
/// Returns (ok, failed, total).
pub fn generate_for_output_dir(output_dir: &Path, do_md: bool, do_txt: bool) -> (usize, usize, usize) {
    let mut files: Vec<PathBuf> = match std::fs::read_dir(output_dir) {
        Ok(rd) => rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && html_stem(&p.to_string_lossy()).is_some())
            .collect(),
        Err(_) => return (0, 0, 0),
    };
    files.sort();
    let total = files.len();
    let (mut ok, mut failed) = (0, 0);
    for p in files {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let res = std::fs::read_to_string(&p)
            .map_err(anyhow::Error::from)
            .and_then(|h| write_sidecars(output_dir, &name, &h, do_md, do_txt));
        if res.is_ok() {
            ok += 1;
        } else {
            failed += 1;
        }
    }
    (ok, failed, total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_html_to_markdown() {
        let html = "<html><head><title>x</title></head><body><h1>Chapter 1</h1><p>Hello <b>big</b> <i>world</i>.<br/>Next &amp; last</p><ul><li>one</li><li>two</li></ul><p>\\- not a list</p></body></html>";
        let md = html_to_markdown(html);
        assert_eq!(
            md,
            "# Chapter 1\n\nHello **big** _world_.\nNext & last\n\n  * one\n  * two\n\n- not a list"
        );
    }

    #[test]
    fn writes_sidecars_next_to_the_output() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("response_0001.html"), "<p>Hi</p>").unwrap();
        let (ok, failed, total) = generate_for_output_dir(tmp.path(), true, true);
        assert_eq!((ok, failed, total), (1, 0, 1));
        assert_eq!(std::fs::read_to_string(tmp.path().join("MD/response_0001.md")).unwrap(), "Hi");
        assert_eq!(std::fs::read_to_string(tmp.path().join("TXT/response_0001.txt")).unwrap(), "Hi");
    }
}
