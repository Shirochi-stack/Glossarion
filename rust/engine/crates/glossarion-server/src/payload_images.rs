//! Payloads > "Decode Images" (`payload_summary_decode_images`): the payload summary shows the images
//! each request sent, decoded into `details/images` (port of `write_images` / `_message_images` in
//! `src/payload_summary.py`).

use base64::Engine as _;
use serde_json::Value;
use std::path::Path;

fn image_ext(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/bmp" => "bmp",
        _ => "png",
    }
}

/// An image a request carried: inline (`mime`, base64 text) or a remote URL.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PayloadImage {
    Data { mime: String, b64: String },
    Url(String),
}

/// The images of one message, in order: OpenAI `image_url` data URLs, Anthropic base64 sources,
/// Gemini `inline_data`, or a plain image URL.
pub(crate) fn message_images(content: &Value) -> Vec<PayloadImage> {
    let mut found = Vec::new();
    for part in content.as_array().into_iter().flatten() {
        let url = part
            .get("image_url")
            .map(|u| u.get("url").unwrap_or(u))
            .and_then(|u| u.as_str());
        let source = part.get("source").filter(|s| s.is_object());
        let inline = part.get("inline_data").or_else(|| part.get("inlineData"));
        if let Some(url) = url {
            if let Some((head, payload)) = url.strip_prefix("data:").and_then(|u| u.split_once(";base64,")) {
                found.push(PayloadImage::Data { mime: head.to_ascii_lowercase(), b64: payload.to_string() });
                continue;
            }
            if url.starts_with("http://") || url.starts_with("https://") {
                found.push(PayloadImage::Url(url.to_string()));
                continue;
            }
        }
        if let Some(src) = source {
            if src.get("type").and_then(|t| t.as_str()) == Some("base64") {
                if let Some(data) = src.get("data").and_then(|d| d.as_str()).filter(|d| !d.is_empty()) {
                    let mime = src.get("media_type").and_then(|m| m.as_str()).unwrap_or("image/png");
                    found.push(PayloadImage::Data { mime: mime.to_ascii_lowercase(), b64: data.to_string() });
                    continue;
                }
            }
        }
        if let Some(inline) = inline.filter(|i| i.is_object()) {
            if let Some(data) = inline.get("data").and_then(|d| d.as_str()).filter(|d| !d.is_empty()) {
                let mime = inline
                    .get("mime_type")
                    .or_else(|| inline.get("mimeType"))
                    .and_then(|m| m.as_str())
                    .unwrap_or("image/png");
                found.push(PayloadImage::Data { mime: mime.to_ascii_lowercase(), b64: data.to_string() });
            }
        }
    }
    found
}

/// Every image of a saved request by message number (1-based): the messages' own image parts, and
/// the `images` the engine records for the last user message.
pub(crate) fn payload_images(data: &Value) -> Vec<(usize, Vec<PayloadImage>)> {
    let messages = data.get("messages").and_then(|m| m.as_array()).cloned().unwrap_or_default();
    let mut out: Vec<(usize, Vec<PayloadImage>)> = Vec::new();
    for (i, message) in messages.iter().enumerate() {
        let found = message.get("content").map(message_images).unwrap_or_default();
        if !found.is_empty() {
            out.push((i + 1, found));
        }
    }
    let attached: Vec<PayloadImage> = data
        .get("images")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter_map(|img| {
            let b64 = img.get("data_b64").and_then(|d| d.as_str()).filter(|d| !d.is_empty())?;
            let mime = img.get("mime").and_then(|m| m.as_str()).unwrap_or("image/png");
            Some(PayloadImage::Data { mime: mime.to_ascii_lowercase(), b64: b64.to_string() })
        })
        .collect();
    if !attached.is_empty() {
        let index = messages
            .iter()
            .rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
            .map(|i| i + 1)
            .unwrap_or(messages.len().max(1));
        match out.iter_mut().find(|(i, _)| *i == index) {
            Some((_, list)) => list.extend(attached),
            None => out.push((index, attached)),
        }
    }
    out
}

/// `write_images`: decode the request's inline images into `images_dir`; the image sources to show,
/// relative to the summary page (remote URLs as they are). An image that cannot be decoded or written
/// is left out.
pub(crate) fn write_images(data: &Value, images_dir: &Path, number: usize, rel_dir: &str) -> Vec<String> {
    let mut shown = Vec::new();
    for (index, images) in payload_images(data) {
        for (k, image) in images.into_iter().enumerate() {
            match image {
                PayloadImage::Url(url) => shown.push(url),
                PayloadImage::Data { mime, b64 } => {
                    let name = format!("{number:05}_{index}_{}.{}", k + 1, image_ext(&mime));
                    let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
                    let Ok(blob) = base64::engine::general_purpose::STANDARD.decode(cleaned.as_bytes()) else {
                        continue;
                    };
                    if std::fs::create_dir_all(images_dir).is_err()
                        || std::fs::write(images_dir.join(&name), blob).is_err()
                    {
                        continue;
                    }
                    shown.push(format!("{rel_dir}/{name}"));
                }
            }
        }
    }
    shown
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn finds_images_in_every_payload_shape() {
        let data = json!({
            "messages": [
                { "role": "system", "content": "s" },
                { "role": "user", "content": [
                    { "type": "image_url", "image_url": { "url": "data:image/JPEG;base64,AAEC" } },
                    { "type": "image", "source": { "type": "base64", "media_type": "image/webp", "data": "AQID" } },
                    { "inline_data": { "mime_type": "image/gif", "data": "AgME" } },
                    { "type": "image_url", "image_url": "https://example.com/a.png" }
                ] }
            ],
            "images": [ { "mime": "image/png", "data_b64": "iVBO" } ]
        });
        let found = payload_images(&data);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 2);
        assert_eq!(found[0].1.len(), 5);
        assert_eq!(found[0].1[0], PayloadImage::Data { mime: "image/jpeg".into(), b64: "AAEC".into() });
        assert_eq!(found[0].1[3], PayloadImage::Url("https://example.com/a.png".into()));
    }

    #[test]
    fn writes_decoded_images_with_glossarion_names() {
        let dir = tempfile::tempdir().unwrap();
        let images = dir.path().join("images");
        let data = json!({
            "messages": [ { "role": "user", "content": "text" } ],
            "images": [ { "mime": "image/png", "data_b64": "aGVsbG8=" }, { "mime": "image/png", "data_b64": "!!" } ]
        });
        let shown = write_images(&data, &images, 7, "details/images");
        assert_eq!(shown, vec!["details/images/00007_1_1.png".to_string()]);
        assert_eq!(std::fs::read(images.join("00007_1_1.png")).unwrap(), b"hello");
    }
}
