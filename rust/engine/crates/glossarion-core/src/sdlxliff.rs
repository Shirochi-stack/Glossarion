use anyhow::Result;
use quick_xml::events::Event;
use quick_xml::Reader;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdlxliffSegment {
    pub id: String,
    pub source: String,
    pub target: String,
}

/// Read `<trans-unit>` `<source>` and `<target>` segments from an SDLXLIFF / XLIFF file.
pub fn read_sdlxliff(path: &Path) -> Result<Vec<SdlxliffSegment>> {
    let xml = std::fs::read_to_string(path)?;
    let mut reader = Reader::from_str(&xml);
    reader.config_mut().trim_text(false);

    let mut segments = Vec::new();
    let mut buf = Vec::new();
    let mut cur_id = String::new();
    let mut cur_source = String::new();
    let mut cur_target = String::new();
    let mut in_unit = false;
    let mut in_source = false;
    let mut in_target = false;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let local = String::from_utf8_lossy(e.local_name().as_ref()).to_string();
                if local == "trans-unit" {
                    in_unit = true;
                    cur_id.clear();
                    cur_source.clear();
                    cur_target.clear();
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == b"id" {
                            cur_id = String::from_utf8_lossy(&attr.value).to_string();
                        }
                    }
                } else if in_unit && (local == "seg-source" || local == "source") {
                    in_source = true;
                } else if in_unit && local == "target" {
                    in_target = true;
                }
            }
            Ok(Event::End(e)) => {
                let local = String::from_utf8_lossy(e.local_name().as_ref()).to_string();
                if local == "trans-unit" && in_unit {
                    segments.push(SdlxliffSegment {
                        id: if cur_id.is_empty() {
                            (segments.len() + 1).to_string()
                        } else {
                            cur_id.clone()
                        },
                        source: cur_source.trim().to_string(),
                        target: cur_target.trim().to_string(),
                    });
                    in_unit = false;
                    in_source = false;
                    in_target = false;
                } else if local == "seg-source" || local == "source" {
                    in_source = false;
                } else if local == "target" {
                    in_target = false;
                }
            }
            Ok(Event::Text(t)) => {
                if let Ok(txt) = t.unescape() {
                    if in_source {
                        cur_source.push_str(&txt);
                    } else if in_target {
                        cur_target.push_str(&txt);
                    }
                }
            }
            Ok(Event::CData(t)) => {
                let txt = String::from_utf8_lossy(t.as_ref());
                if in_source {
                    cur_source.push_str(&txt);
                } else if in_target {
                    cur_target.push_str(&txt);
                }
            }
            Ok(Event::Eof) => break,
            Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    Ok(segments)
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Write segments back to a clean SDLXLIFF 1.2 file.
pub fn write_sdlxliff(path: &Path, segments: &[SdlxliffSegment]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut out = String::from(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<xliff version=\"1.2\" xmlns=\"urn:oasis:names:tc:xliff:document:1.2\">\n  <file original=\"glossarion\" source-language=\"auto\" target-language=\"en\" datatype=\"html\">\n    <body>\n",
    );
    for (i, seg) in segments.iter().enumerate() {
        let id = if seg.id.is_empty() {
            (i + 1).to_string()
        } else {
            seg.id.clone()
        };
        out.push_str(&format!(
            "      <trans-unit id=\"{}\">\n        <source>{}</source>\n        <target>{}</target>\n      </trans-unit>\n",
            xml_escape(&id),
            xml_escape(&seg.source),
            xml_escape(&seg.target),
        ));
    }
    out.push_str("    </body>\n  </file>\n</xliff>\n");
    std::fs::write(path, out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_sdlxliff_segments() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("ch1.sdlxliff");
        let segs = vec![
            SdlxliffSegment {
                id: "1".into(),
                source: "第一章 开始".into(),
                target: "Chapter 1: Beginning".into(),
            },
            SdlxliffSegment {
                id: "2".into(),
                source: "你好，世界。".into(),
                target: "Hello, world.".into(),
            },
        ];
        write_sdlxliff(&path, &segs).unwrap();
        let loaded = read_sdlxliff(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].target, "Chapter 1: Beginning");
        assert_eq!(loaded[1].source, "你好，世界。");
    }
}
