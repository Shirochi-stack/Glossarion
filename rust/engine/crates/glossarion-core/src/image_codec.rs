//! Image encoders and the Pillow filters Glossarion's image code uses (`src/image_translator.py`,
//! `src/epub_converter.py`), shared by the translator and the EPUB compiler.
//!
//! - WebP is lossy with a quality (libwebp, as Pillow's `WEBP` writer) or lossless;
//! - JPEG takes a quality, progressive encoding and optimized Huffman tables (Pillow's
//!   `optimize=True`);
//! - PNG takes Pillow's 0-9 `compress_level`;
//! - the enhancements are Pillow's `ImageEnhance.Contrast / Sharpness / Brightness` and the
//!   `ImageFilter.SHARPEN` kernel, pixel for pixel.

use anyhow::{anyhow, Result};
use image::{DynamicImage, ImageEncoder, Rgb, RgbImage, Rgba, RgbaImage};

/// True when the image has an alpha channel (Pillow modes RGBA / LA / P with transparency).
pub fn has_alpha(img: &DynamicImage) -> bool {
    img.color().has_alpha()
}

/// The image on a white background (Pillow's `Image.new('RGB', size, white).paste(img, mask=alpha)`).
pub fn flatten_white(img: &DynamicImage) -> RgbImage {
    if !has_alpha(img) {
        return img.to_rgb8();
    }
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for (x, y, p) in rgba.enumerate_pixels() {
        let a = p[3] as u32;
        let mix = |c: u8| ((c as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
        out.put_pixel(x, y, Rgb([mix(p[0]), mix(p[1]), mix(p[2])]));
    }
    out
}

/// WebP bytes. `quality` `None` is lossless; with `keep_alpha` the alpha channel is kept, else the
/// image is flattened on white first.
pub fn encode_webp(img: &DynamicImage, quality: Option<f32>, keep_alpha: bool) -> Result<Vec<u8>> {
    if keep_alpha && has_alpha(img) {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        webp_bytes(&webp::Encoder::from_rgba(rgba.as_raw(), w, h), quality)
    } else {
        let rgb = flatten_white(img);
        let (w, h) = rgb.dimensions();
        webp_bytes(&webp::Encoder::from_rgb(rgb.as_raw(), w, h), quality)
    }
}

fn webp_bytes(enc: &webp::Encoder, quality: Option<f32>) -> Result<Vec<u8>> {
    let mem = match quality {
        Some(q) => enc.encode_simple(false, q.clamp(0.0, 100.0)),
        None => enc.encode_simple(true, 75.0),
    }
    .map_err(|_| anyhow!("WebP encoding failed"))?;
    Ok(mem.to_vec())
}

/// JPEG bytes (alpha is flattened on white, as Pillow's JPEG path does).
pub fn encode_jpeg(img: &DynamicImage, quality: u8, progressive: bool) -> Result<Vec<u8>> {
    let rgb = flatten_white(img);
    let (w, h) = rgb.dimensions();
    if w > u16::MAX as u32 || h > u16::MAX as u32 {
        return Err(anyhow!("JPEG cannot hold an image of {w}x{h} pixels"));
    }
    let mut buf = Vec::new();
    let mut enc = jpeg_encoder::Encoder::new(&mut buf, quality.clamp(1, 100));
    enc.set_progressive(progressive);
    enc.set_optimized_huffman_tables(true);
    enc.encode(rgb.as_raw(), w as u16, h as u16, jpeg_encoder::ColorType::Rgb)
        .map_err(|e| anyhow!("JPEG encoding failed: {e}"))?;
    Ok(buf)
}

/// PNG bytes with Pillow's `compress_level` (0 fastest .. 9 smallest). Alpha is kept.
pub fn encode_png(img: &DynamicImage, level: u8) -> Result<Vec<u8>> {
    let kind = match level {
        0..=3 => image::codecs::png::CompressionType::Fast,
        4..=7 => image::codecs::png::CompressionType::Default,
        _ => image::codecs::png::CompressionType::Best,
    };
    let mut buf = Vec::new();
    let enc = image::codecs::png::PngEncoder::new_with_quality(&mut buf, kind, image::codecs::png::FilterType::Adaptive);
    if has_alpha(img) {
        let rgba = img.to_rgba8();
        enc.write_image(rgba.as_raw(), rgba.width(), rgba.height(), image::ExtendedColorType::Rgba8)?;
    } else {
        let rgb = img.to_rgb8();
        enc.write_image(rgb.as_raw(), rgb.width(), rgb.height(), image::ExtendedColorType::Rgb8)?;
    }
    Ok(buf)
}

/// GIF bytes (256-colour palette, as Pillow's `quantize(256)` + GIF writer).
pub fn encode_gif(img: &DynamicImage) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    {
        let mut enc = image::codecs::gif::GifEncoder::new(&mut buf);
        let rgba = img.to_rgba8();
        enc.encode_frame(image::Frame::new(rgba)).map_err(|e| anyhow!("GIF encoding failed: {e}"))?;
    }
    Ok(buf)
}

/// MIME type of a format name (`webp`, `jpeg`/`jpg`, `gif`, `bmp`, else PNG).
pub fn mime_for(format: &str) -> &'static str {
    match format.to_ascii_lowercase().as_str() {
        "webp" => "image/webp",
        "jpeg" | "jpg" => "image/jpeg",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        _ => "image/png",
    }
}

/// Lower-case format name of encoded image bytes (`png`, `jpeg`, `gif`, `webp`, `bmp`), if known.
pub fn sniff_format(bytes: &[u8]) -> Option<&'static str> {
    Some(match image::guess_format(bytes).ok()? {
        image::ImageFormat::Png => "png",
        image::ImageFormat::Jpeg => "jpeg",
        image::ImageFormat::Gif => "gif",
        image::ImageFormat::WebP => "webp",
        image::ImageFormat::Bmp => "bmp",
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------
// Pillow's ImageEnhance and filters. They work on RGBA; the alpha channel is never changed.
// ---------------------------------------------------------------------------------------------

fn as_rgba(img: &DynamicImage) -> (RgbaImage, bool) {
    (img.to_rgba8(), has_alpha(img))
}

fn back(rgba: RgbaImage, alpha: bool) -> DynamicImage {
    if alpha {
        DynamicImage::ImageRgba8(rgba)
    } else {
        DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(rgba).to_rgb8())
    }
}

/// Pillow's `Image.blend(degenerate, image, factor)` for one channel value.
fn blend(degenerate: f32, value: f32, factor: f32) -> u8 {
    let v = degenerate + factor * (value - degenerate);
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        v as u8
    }
}

/// Pillow's `L` conversion of one pixel (ITU-R 601-2 luma, rounded).
fn luma(p: &Rgba<u8>) -> u32 {
    (p[0] as u32 * 19595 + p[1] as u32 * 38470 + p[2] as u32 * 7471 + 0x8000) >> 16
}

/// `ImageEnhance.Contrast(img).enhance(factor)`: blend with a flat image of the mean grey level.
pub fn contrast(img: &DynamicImage, factor: f32) -> DynamicImage {
    let (mut rgba, alpha) = as_rgba(img);
    let n = (rgba.width() as u64 * rgba.height() as u64).max(1);
    let sum: u64 = rgba.pixels().map(|p| luma(p) as u64).sum();
    let mean = ((sum as f64 / n as f64) + 0.5).floor() as f32;
    for p in rgba.pixels_mut() {
        for c in 0..3 {
            p[c] = blend(mean, p[c] as f32, factor);
        }
    }
    back(rgba, alpha)
}

/// `ImageEnhance.Brightness(img).enhance(factor)`: blend with black.
pub fn brightness(img: &DynamicImage, factor: f32) -> DynamicImage {
    let (mut rgba, alpha) = as_rgba(img);
    for p in rgba.pixels_mut() {
        for c in 0..3 {
            p[c] = blend(0.0, p[c] as f32, factor);
        }
    }
    back(rgba, alpha)
}

/// A 3x3 Pillow filter (`ImageFilter.Kernel`): the one-pixel border is copied unchanged.
fn filter3x3(rgba: &RgbaImage, kernel: [f32; 9], scale: f32) -> RgbaImage {
    let (w, h) = rgba.dimensions();
    let mut out = rgba.clone();
    if w < 3 || h < 3 {
        return out;
    }
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let mut acc = [0f32; 3];
            for ky in 0..3u32 {
                for kx in 0..3u32 {
                    let p = rgba.get_pixel(x + kx - 1, y + ky - 1);
                    let k = kernel[(ky * 3 + kx) as usize];
                    for c in 0..3 {
                        acc[c] += p[c] as f32 * k;
                    }
                }
            }
            let o = out.get_pixel_mut(x, y);
            for c in 0..3 {
                let v = acc[c] / scale;
                o[c] = if v <= 0.0 { 0 } else if v >= 255.0 { 255 } else { (v + 0.5) as u8 };
            }
        }
    }
    out
}

/// `ImageEnhance.Sharpness(img).enhance(factor)`: blend with the `SMOOTH` filtered image.
pub fn sharpness(img: &DynamicImage, factor: f32) -> DynamicImage {
    let (mut rgba, alpha) = as_rgba(img);
    let smooth = filter3x3(&rgba, [1.0, 1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0], 13.0);
    for (p, d) in rgba.pixels_mut().zip(smooth.pixels()) {
        for c in 0..3 {
            p[c] = blend(d[c] as f32, p[c] as f32, factor);
        }
    }
    back(rgba, alpha)
}

/// `img.filter(ImageFilter.SHARPEN)`.
pub fn sharpen_filter(img: &DynamicImage) -> DynamicImage {
    let (rgba, alpha) = as_rgba(img);
    back(filter3x3(&rgba, [-2.0, -2.0, -2.0, -2.0, 32.0, -2.0, -2.0, -2.0, -2.0], 16.0), alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(alpha: bool) -> DynamicImage {
        let mut img = RgbaImage::new(40, 30);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = Rgba([(x * 6) as u8, (y * 8) as u8, 128, if alpha { (x * 6) as u8 } else { 255 }]);
        }
        if alpha {
            DynamicImage::ImageRgba8(img)
        } else {
            DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(img).to_rgb8())
        }
    }

    #[test]
    fn encoders_produce_their_formats() {
        let img = sample(false);
        assert_eq!(sniff_format(&encode_webp(&img, Some(85.0), false).unwrap()), Some("webp"));
        assert_eq!(sniff_format(&encode_webp(&img, None, false).unwrap()), Some("webp"));
        assert_eq!(sniff_format(&encode_jpeg(&img, 85, true).unwrap()), Some("jpeg"));
        assert_eq!(sniff_format(&encode_png(&img, 6).unwrap()), Some("png"));
        assert_eq!(sniff_format(&encode_gif(&img).unwrap()), Some("gif"));
    }

    #[test]
    fn lower_quality_gives_smaller_files() {
        let img = sample(false);
        let hi = encode_jpeg(&img, 95, false).unwrap().len();
        let lo = encode_jpeg(&img, 20, false).unwrap().len();
        assert!(lo < hi);
        let hi = encode_webp(&img, Some(95.0), false).unwrap().len();
        let lo = encode_webp(&img, Some(10.0), false).unwrap().len();
        assert!(lo < hi);
    }

    #[test]
    fn progressive_jpeg_differs_from_baseline() {
        let img = sample(false);
        assert_ne!(encode_jpeg(&img, 85, true).unwrap(), encode_jpeg(&img, 85, false).unwrap());
    }

    #[test]
    fn transparency_is_kept_only_when_asked() {
        let img = sample(true);
        let kept = image::load_from_memory(&encode_webp(&img, Some(90.0), true).unwrap()).unwrap();
        assert!(has_alpha(&kept));
        let flat = image::load_from_memory(&encode_webp(&img, Some(90.0), false).unwrap()).unwrap();
        assert!(!has_alpha(&flat));
        // a fully transparent pixel becomes white
        assert_eq!(flatten_white(&img).get_pixel(0, 0), &Rgb([255, 255, 255]));
    }

    #[test]
    fn enhancements_follow_pillow() {
        let mut flat = RgbImage::new(4, 4);
        for p in flat.pixels_mut() {
            *p = Rgb([100, 100, 100]);
        }
        flat.put_pixel(0, 0, Rgb([200, 200, 200]));
        let img = DynamicImage::ImageRgb8(flat);
        // mean is round(1700/16) = 106: 200 -> 106 + 1.2 * 94 = 218.8 -> 218
        assert_eq!(contrast(&img, 1.2).to_rgb8().get_pixel(0, 0)[0], 218);
        assert_eq!(brightness(&img, 1.1).to_rgb8().get_pixel(1, 1)[0], 110);
        // factor 1.0 keeps the image
        assert_eq!(sharpness(&img, 1.0).to_rgb8(), img.to_rgb8());
        // SHARPEN keeps a flat area and the border
        let s = sharpen_filter(&img).to_rgb8();
        assert_eq!(s.get_pixel(2, 2)[0], 100);
        assert_eq!(s.get_pixel(0, 0)[0], 200);
    }
}
