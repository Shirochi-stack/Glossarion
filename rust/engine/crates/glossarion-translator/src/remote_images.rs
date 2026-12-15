//! "Download Remote Image URLs": HTTP/HTTPS images referenced by the chapters become local PNG
//! files in `<output>/images/`, so the compiled EPUB carries them.
//!
//! Port of `_localize_remote_images` / `_download_remote_image_as_png` / `_RemoteImageStartThrottle`
//! (`src/Chapter_Extractor.py`): the same file names (`remote_<sha256[:20]>.png`), the same request
//! headers, `remote_image_download_workers` transfers at once and `remote_image_download_interval`
//! seconds between request starts. Glossarion does this while extracting the book; here it runs on the
//! translated chapter files right before the EPUB is built.
use anyhow::{anyhow, Result};
use glossarion_core::config::ConfigStore;
use regex::Regex;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio::sync::{Mutex, Semaphore};
use tokio::time::Instant;

/// The three settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemoteImageSettings {
    pub enabled: bool,
    pub workers: usize,
    pub interval_secs: f64,
}

impl RemoteImageSettings {
    pub fn from_config(cfg: &ConfigStore) -> Self {
        let s = crate::tsettings::Settings::new(cfg);
        Self {
            enabled: s.boolean("download_remote_image_urls", false),
            workers: s.int("remote_image_download_workers", 4).clamp(1, 32) as usize,
            interval_secs: s.float("remote_image_download_interval", 0.5).clamp(0.0, 60.0),
        }
    }
}

fn is_remote(url: &str) -> bool {
    let lc = url.trim().to_ascii_lowercase();
    lc.starts_with("http://") || lc.starts_with("https://")
}

fn attr_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?is)<(img|image|object|video)\b[^>]*?\s(src|href|xlink:href|data|poster)\s*=\s*["']([^"']+)["']"#,
        )
        .unwrap()
    })
}

fn style_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"url\(["']?([^"')\s]+)["']?\)"#).unwrap())
}

/// The remote image references of the chapters, first occurrence order, no duplicates
/// (`<img src>`, `<image href>`, `<object data>`, `<video poster>`, `url(...)` in styles).
pub fn collect_remote_urls<'a>(htmls: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for html in htmls {
        let mut found: Vec<String> = attr_re()
            .captures_iter(html)
            .filter(|c| {
                let (tag, attr) = (c[1].to_ascii_lowercase(), c[2].to_ascii_lowercase());
                match tag.as_str() {
                    "img" => attr == "src",
                    "image" => attr == "href" || attr == "xlink:href",
                    "object" => attr == "data",
                    _ => attr == "poster",
                }
            })
            .map(|c| c[3].trim().to_string())
            .collect();
        found.extend(style_url_re().captures_iter(html).map(|c| c[1].trim().to_string()));
        for url in found {
            if is_remote(&url) && !out.contains(&url) {
                out.push(url);
            }
        }
    }
    out
}

/// `remote_<first 20 hex digits of sha256(url)>.png`.
pub fn remote_filename(url: &str) -> String {
    let mut h = Sha256::new();
    h.update(url.as_bytes());
    let hex = format!("{:x}", h.finalize());
    format!("remote_{}.png", &hex[..20])
}

/// Rewrites the downloaded references (`replacements`: remote URL -> local path).
pub fn replace_remote_refs(html: &str, replacements: &HashMap<String, String>) -> String {
    if replacements.is_empty() {
        return html.to_string();
    }
    let mut out = html.to_string();
    for (url, local) in replacements {
        for quote in ['"', '\''] {
            out = out.replace(&format!("{quote}{url}{quote}"), &format!("{quote}{local}{quote}"));
        }
        out = out.replace(&format!("url({url})"), &format!("url({local})"));
    }
    out
}

/// `_convert_remote_image_to_png`: real PNG bytes (transparency kept as RGBA, other modes as RGB).
pub fn convert_to_png(bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.is_empty() {
        return Err(anyhow!("Remote image response was empty"));
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]).to_ascii_lowercase();
    let trimmed = head.trim_start();
    if trimmed.starts_with("<svg") || (trimmed.starts_with("<?xml") && head.contains("<svg")) {
        return Err(anyhow!("Remote SVG images cannot be converted to PNG"));
    }
    let img = image::load_from_memory(bytes)?;
    let img = if img.color().has_alpha() {
        image::DynamicImage::ImageRgba8(img.to_rgba8())
    } else {
        match img {
            image::DynamicImage::ImageRgb8(_) | image::DynamicImage::ImageLuma8(_) => img,
            other => image::DynamicImage::ImageRgb8(other.to_rgb8()),
        }
    };
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)?;
    Ok(out)
}

fn is_png_file(path: &Path) -> bool {
    std::fs::read(path)
        .map(|b| b.starts_with(b"\x89PNG\r\n\x1a\n"))
        .unwrap_or(false)
}

async fn download_png(client: &reqwest::Client, url: &str) -> Result<Vec<u8>> {
    let request_url = url.split('#').next().unwrap_or(url);
    let parsed = reqwest::Url::parse(request_url)?;
    let origin = format!("{}://{}/", parsed.scheme(), parsed.host_str().unwrap_or_default());
    let resp = client
        .get(request_url)
        .header(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
        )
        .header("Accept", "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8")
        .header("Referer", origin)
        .send()
        .await?
        .error_for_status()?;
    let bytes = resp.bytes().await?;
    convert_to_png(&bytes)
}

/// The outcome of one localisation run.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LocalizeOutcome {
    /// remote URL -> `images/<file>.png`
    pub replacements: HashMap<String, String>,
    pub downloaded: usize,
    pub reused: usize,
    pub failed: Vec<String>,
}

/// Downloads every URL (reusing PNGs already in `<out_dir>/images`) with the configured workers and
/// pacing. Returns the references that can be rewritten.
pub async fn localize(out_dir: &Path, urls: &[String], settings: RemoteImageSettings) -> LocalizeOutcome {
    let mut outcome = LocalizeOutcome::default();
    if urls.is_empty() {
        return outcome;
    }
    let images_dir = out_dir.join("images");
    let _ = std::fs::create_dir_all(&images_dir);
    let client = match reqwest::Client::builder().timeout(Duration::from_secs(60)).build() {
        Ok(c) => c,
        Err(e) => {
            outcome.failed = urls.iter().map(|u| format!("{u}: {e}")).collect();
            return outcome;
        }
    };
    let sem = Arc::new(Semaphore::new(settings.workers.min(urls.len()).max(1)));
    let next_start = Arc::new(Mutex::new(Instant::now()));
    let interval = Duration::from_secs_f64(settings.interval_secs);
    let mut tasks = Vec::new();
    for url in urls {
        let filename = remote_filename(url);
        let dest: PathBuf = images_dir.join(&filename);
        let local = format!("images/{filename}");
        if is_png_file(&dest) {
            outcome.reused += 1;
            outcome.replacements.insert(url.clone(), local);
            continue;
        }
        let (sem, next_start, client, url) = (sem.clone(), next_start.clone(), client.clone(), url.clone());
        tasks.push(async move {
            let _permit = sem.acquire_owned().await;
            if !interval.is_zero() {
                // serialise request starts: wait for the reserved slot, then reserve the next one
                let mut slot = next_start.lock().await;
                let now = Instant::now();
                if *slot > now {
                    tokio::time::sleep(*slot - now).await;
                }
                *slot = Instant::now().max(*slot) + interval;
            }
            let result = match download_png(&client, &url).await {
                Ok(png) => {
                    let tmp = dest.with_extension("png.tmp");
                    std::fs::write(&tmp, &png)
                        .and_then(|_| std::fs::rename(&tmp, &dest))
                        .map_err(|e| anyhow!(e))
                }
                Err(e) => Err(e),
            };
            (url, local, result)
        });
    }
    for (url, local, result) in futures::future::join_all(tasks).await {
        match result {
            Ok(()) => {
                outcome.downloaded += 1;
                outcome.replacements.insert(url, local);
            }
            Err(e) => outcome.failed.push(format!("{url}: {e}")),
        }
    }
    outcome
}

/// The `images/remote_*.png` files the chapters refer to, for the EPUB's assets.
pub fn referenced_remote_pngs<'a>(out_dir: &Path, htmls: impl IntoIterator<Item = &'a str>) -> Vec<PathBuf> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"images/(remote_[0-9a-f]{20}\.png)").unwrap());
    let mut names: Vec<String> = Vec::new();
    for html in htmls {
        for c in re.captures_iter(html) {
            if !names.contains(&c[1].to_string()) {
                names.push(c[1].to_string());
            }
        }
    }
    names
        .into_iter()
        .map(|n| out_dir.join("images").join(n))
        .filter(|p| p.is_file())
        .collect()
}

/// The files of the output's `images/` folder the chapters refer to as `images/<name>` (a PDF's page
/// images, saved there by the import), for the compiled EPUB to carry.
pub fn referenced_output_images<'a>(out_dir: &Path, htmls: impl IntoIterator<Item = &'a str>) -> Vec<PathBuf> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r#"(?i)["'/]images/([A-Za-z0-9_.\-]+\.(?:png|jpe?g|gif|webp|bmp))"#).unwrap());
    let mut names: Vec<String> = Vec::new();
    for html in htmls {
        for c in re.captures_iter(html) {
            if !names.contains(&c[1].to_string()) {
                names.push(c[1].to_string());
            }
        }
    }
    names
        .into_iter()
        .map(|n| out_dir.join("images").join(n))
        .filter(|p| p.is_file())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdf_page_images_go_into_the_compiled_book() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(tmp.path().join("images")).unwrap();
        std::fs::write(tmp.path().join("images").join("page_2_img_1.jpg"), b"x").unwrap();
        let html = r#"<figure class="pdf-image"><img src="images/page_2_img_1.jpg" alt="PDF graphic"/></figure><img src="images/gone.png"/>"#;
        assert_eq!(referenced_output_images(tmp.path(), [html]), vec![tmp.path().join("images").join("page_2_img_1.jpg")]);
    }

    #[test]
    fn collects_and_rewrites_remote_references() {
        let html = r#"<p><img alt="a" src="https://x.test/a.jpg"/><img src="local.png"/></p>
<svg><image xlink:href="http://x.test/b.png"/></svg><div style="background: url('https://x.test/c.gif')"></div>
<img src="https://x.test/a.jpg"/>"#;
        let urls = collect_remote_urls([html]);
        assert_eq!(urls, vec!["https://x.test/a.jpg", "http://x.test/b.png", "https://x.test/c.gif"]);
        let mut rep = HashMap::new();
        rep.insert("https://x.test/a.jpg".to_string(), "images/remote_a.png".to_string());
        let out = replace_remote_refs(html, &rep);
        assert_eq!(out.matches("images/remote_a.png").count(), 2);
        assert!(out.contains("http://x.test/b.png"));
    }

    #[test]
    fn file_names_match_glossarion() {
        let name = remote_filename("https://example.com/a.png");
        assert!(name.starts_with("remote_") && name.ends_with(".png"));
        assert_eq!(name.len(), "remote_".len() + 20 + ".png".len());
    }

    #[test]
    fn converts_to_png_and_refuses_svg() {
        let img = image::RgbImage::from_pixel(2, 2, image::Rgb([10, 20, 30]));
        let mut jpeg = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut jpeg), image::ImageFormat::Jpeg)
            .unwrap();
        let png = convert_to_png(&jpeg).unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(convert_to_png(b"<svg xmlns='http://www.w3.org/2000/svg'/>").is_err());
        assert!(convert_to_png(b"").is_err());
    }

    #[tokio::test]
    async fn cached_pngs_are_reused_without_requests() {
        let dir = tempfile::tempdir().unwrap();
        let url = "https://unreachable.invalid/a.png".to_string();
        std::fs::create_dir_all(dir.path().join("images")).unwrap();
        let png = convert_to_png(&{
            let mut b = Vec::new();
            image::DynamicImage::ImageRgb8(image::RgbImage::new(1, 1))
                .write_to(&mut std::io::Cursor::new(&mut b), image::ImageFormat::Png)
                .unwrap();
            b
        })
        .unwrap();
        std::fs::write(dir.path().join("images").join(remote_filename(&url)), png).unwrap();
        let s = RemoteImageSettings { enabled: true, workers: 2, interval_secs: 0.0 };
        let out = localize(dir.path(), &[url.clone()], s).await;
        assert_eq!(out.reused, 1);
        assert_eq!(out.replacements.get(&url).unwrap(), &format!("images/{}", remote_filename(&url)));
        let html = format!("<img src=\"{}\"/>", out.replacements[&url]);
        assert_eq!(referenced_remote_pngs(dir.path(), [html.as_str()]).len(), 1);
    }
}
