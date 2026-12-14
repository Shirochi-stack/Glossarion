//! What Glossarion's image translator does to an image before a vision model sees it
//! (`src/image_translator.py`): compression (`compress_image`, `_image_to_bytes_with_compression`),
//! watermark preprocessing (`preprocess_image_for_watermarks`), tall-image chunk planning
//! (`ImageChunkPlanner`, with Smart Line-boundary Chunking) and the merge of OCR chunk texts
//! (`_combine_ocr_chunks`, with Fuzzy OCR Chunk Dedupe).

use anyhow::{anyhow, Result};
use glossarion_core::config::ConfigStore;
use glossarion_core::image_codec as codec;
use image::DynamicImage;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------------------

/// The image compression settings (Settings > EPUB & PDF Output > Compression and Images & Vision),
/// with PySide6's defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct CompressionSettings {
    /// `enable_image_compression`
    pub enabled: bool,
    /// `image_compression_format`: auto / webp / jpeg / png / gif
    pub format: String,
    /// `max_image_dimension`
    pub max_dimension: u32,
    /// `max_image_size_mb`
    pub max_size_mb: f64,
    /// `webp_quality`
    pub webp_quality: u8,
    /// `jpeg_quality`
    pub jpeg_quality: u8,
    /// `png_compression` (also the PNG level when compression is off)
    pub png_compression: u8,
    /// `auto_compress_enabled`
    pub auto_compress: bool,
    /// `preserve_transparency`
    pub preserve_transparency: bool,
    /// `preserve_original_format`
    pub preserve_original_format: bool,
    /// `optimize_for_ocr`
    pub optimize_for_ocr: bool,
    /// `progressive_encoding`
    pub progressive: bool,
    /// `save_compressed_images`
    pub save_compressed: bool,
}

impl CompressionSettings {
    pub fn load(cfg: &ConfigStore) -> Self {
        let mut format = cfg
            .get_str("image_compression_format")
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "auto".into());
        if format == "jpg" {
            format = "jpeg".into();
        }
        Self {
            enabled: cfg.get_bool_any(&["enable_image_compression"], false),
            format,
            max_dimension: cfg.get_u64_any(&["max_image_dimension"], 2048).max(1) as u32,
            max_size_mb: cfg.get_f64_any(&["max_image_size_mb"], 10.0),
            webp_quality: cfg.get_u64_any(&["webp_quality"], 85).clamp(1, 100) as u8,
            jpeg_quality: cfg.get_u64_any(&["jpeg_quality"], 85).clamp(1, 100) as u8,
            png_compression: cfg.get_u64_any(&["png_compression"], 6).min(9) as u8,
            auto_compress: cfg.get_bool_any(&["auto_compress_enabled"], true),
            preserve_transparency: cfg.get_bool_any(&["preserve_transparency"], false),
            preserve_original_format: cfg.get_bool_any(&["preserve_original_format"], false),
            optimize_for_ocr: cfg.get_bool_any(&["optimize_for_ocr"], true),
            progressive: cfg.get_bool_any(&["progressive_encoding"], true),
            save_compressed: cfg.get_bool_any(&["save_compressed_images"], false),
        }
    }
}

/// Watermark preprocessing settings.
#[derive(Debug, Clone, PartialEq)]
pub struct WatermarkSettings {
    /// `enable_watermark_removal`
    pub enabled: bool,
    /// `advanced_watermark_removal`
    pub advanced: bool,
    /// `save_cleaned_images`
    pub save_cleaned: bool,
}

impl WatermarkSettings {
    pub fn load(cfg: &ConfigStore) -> Self {
        Self {
            enabled: cfg.get_bool_any(&["enable_watermark_removal"], true),
            advanced: cfg.get_bool_any(&["advanced_watermark_removal"], false),
            save_cleaned: cfg.get_bool_any(&["save_cleaned_images"], false),
        }
    }
}

fn file_stem_ext(name: &str) -> (String, String) {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let base = base.split(['?', '#']).next().unwrap_or(base);
    match base.rfind('.') {
        Some(i) if i > 0 => (base[..i].to_string(), base[i..].to_ascii_lowercase()),
        _ => (base.to_string(), String::new()),
    }
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Compression
// ---------------------------------------------------------------------------------------------

/// `ImageEnhance.Contrast(1.2)` then `Sharpness(1.1)` (1.2 for GIF sources: Python's second
/// `enhancer.enhance(1.2)` reuses the sharpness enhancer of the contrast-enhanced image).
pub fn ocr_enhance(img: &DynamicImage, from_gif: bool) -> DynamicImage {
    let c = codec::contrast(img, 1.2);
    codec::sharpness(&c, if from_gif { 1.2 } else { 1.1 })
}

/// A compressed image: its bytes, format and what was saved to disk.
#[derive(Debug, Clone)]
pub struct Compressed {
    pub bytes: Vec<u8>,
    pub format: String,
    pub saved_to: Option<PathBuf>,
}

/// The format `compress_image` picks for `auto`.
pub fn auto_format(
    s: &CompressionSettings,
    original_format: &str,
    has_transparency: bool,
    pixels: u64,
    original_size_mb: f64,
) -> String {
    if s.preserve_original_format {
        return if original_format == "bmp" { "png".into() } else { original_format.to_string() };
    }
    let is_gif = original_format == "gif";
    if is_gif {
        if has_transparency && s.preserve_transparency { "png" } else { "webp" }.into()
    } else if has_transparency && s.preserve_transparency {
        "webp".into()
    } else if s.optimize_for_ocr && pixels > 1_000_000 {
        "webp".into()
    } else if original_size_mb > 5.0 {
        "webp".into()
    } else {
        "jpeg".into()
    }
}

/// The new size of an image larger than `max_dimension`: a tall image that will be cut into chunks
/// (taller than `chunk_height`) only has its width limited.
pub fn compressed_size(w: u32, h: u32, max_dim: u32, chunk_height: u32) -> Option<(u32, u32)> {
    if w <= max_dim && h <= max_dim {
        return None;
    }
    if h > chunk_height {
        if w > max_dim {
            let ratio = max_dim as f64 / w as f64;
            return Some((max_dim, ((h as f64 * ratio) as u32).max(1)));
        }
        return None;
    }
    let ratio = (max_dim as f64 / w as f64).min(max_dim as f64 / h as f64);
    Some((((w as f64 * ratio) as u32).max(1), ((h as f64 * ratio) as u32).max(1)))
}

/// Port of `ImageTranslator.compress_image`. `None` means the original image is used (compression
/// off, or no quality met the size target, as Python then returns the original path).
pub fn compress_image(
    bytes: &[u8],
    file_name: &str,
    chunk_height: u32,
    s: &CompressionSettings,
    output_dir: Option<&Path>,
) -> Result<Option<Compressed>> {
    if !s.enabled {
        return Ok(None);
    }
    let original_format = codec::sniff_format(bytes).unwrap_or("png");
    let mut img = image::load_from_memory(bytes).map_err(|e| anyhow!("cannot decode {file_name}: {e}"))?;
    let has_transparency = codec::has_alpha(&img);
    let is_gif = original_format == "gif";
    let original_size_mb = bytes.len() as f64 / (1024.0 * 1024.0);

    if let Some((nw, nh)) = compressed_size(img.width(), img.height(), s.max_dimension, chunk_height) {
        img = img.resize_exact(nw, nh, image::imageops::FilterType::Lanczos3);
    }

    let target = if s.format == "auto" {
        auto_format(s, original_format, has_transparency, img.width() as u64 * img.height() as u64, original_size_mb)
    } else {
        s.format.clone()
    };
    if s.optimize_for_ocr {
        img = ocr_enhance(&img, is_gif);
    }
    let keep_alpha = has_transparency && s.preserve_transparency;
    let mut max_mb = s.max_size_mb;
    if s.auto_compress {
        let lname = file_name.to_ascii_lowercase();
        let cap = if is_gif || lname.contains("chapter") { 3.0 } else { 2.0 };
        max_mb = max_mb.min(cap);
    }
    let encode = |q: u8| -> Result<Vec<u8>> {
        match target.as_str() {
            "webp" => codec::encode_webp(&img, Some(q as f32), keep_alpha),
            "jpeg" => codec::encode_jpeg(&img, q, s.progressive),
            "gif" => codec::encode_gif(&img),
            _ => {
                if keep_alpha {
                    codec::encode_png(&img, s.png_compression)
                } else {
                    codec::encode_png(&DynamicImage::ImageRgb8(codec::flatten_white(&img)), s.png_compression)
                }
            }
        }
    };
    let has_quality = matches!(target.as_str(), "webp" | "jpeg");
    let mut quality: i32 = match target.as_str() {
        "webp" => s.webp_quality as i32,
        "jpeg" => s.jpeg_quality as i32,
        _ => 85,
    };
    let limit = (max_mb * 1024.0 * 1024.0) as usize;
    while quality > 10 {
        let out = encode(quality as u8)?;
        if out.len() <= limit {
            let saved_to = if s.save_compressed {
                output_dir.map(|dir| {
                    let (stem, _) = file_stem_ext(file_name);
                    let stem = if is_gif && target != "gif" { format!("{stem}_from_gif") } else { stem };
                    dir.join("OCR").join("compressed").join(format!("{stem}_compressed.{target}"))
                })
            } else {
                None
            };
            if let Some(p) = &saved_to {
                write_file(p, &out)?;
            }
            return Ok(Some(Compressed { bytes: out, format: target.clone(), saved_to }));
        }
        if !has_quality {
            // the same bytes come out at every "quality": Python's loop ends with the original
            break;
        }
        quality -= 5;
    }
    Ok(None)
}

/// Port of `_image_to_bytes_with_compression` (and `_image_to_bytes` PNG when compression is off).
/// `original_format` is only known in the one-request chunk mode with Preserve Original Format.
/// Returns the bytes and the format name.
pub fn chunk_bytes(img: &DynamicImage, s: &CompressionSettings, original_format: Option<&str>) -> Result<(Vec<u8>, String)> {
    if !s.enabled {
        return Ok((codec::encode_png(img, s.png_compression)?, "png".into()));
    }
    let img = if s.optimize_for_ocr { ocr_enhance(img, false) } else { img.clone() };
    let mut format = s.format.clone();
    if format == "auto" {
        format = match original_format.filter(|f| s.preserve_original_format && !f.is_empty()) {
            Some("gif") => "gif".into(),
            Some(f @ ("png" | "jpeg" | "jpg" | "webp")) => f.replace("jpg", "jpeg"),
            Some(_) => "png".into(),
            None => {
                if codec::has_alpha(&img) && s.preserve_transparency {
                    "png".into()
                } else {
                    "webp".into()
                }
            }
        };
    }
    let bytes = match format.as_str() {
        "webp" => codec::encode_webp(&img, Some(s.webp_quality as f32), s.preserve_transparency)?,
        "jpeg" => codec::encode_jpeg(&img, s.jpeg_quality, s.progressive)?,
        "gif" => codec::encode_gif(&img)?,
        "png" => codec::encode_png(&img, s.png_compression)?,
        _ => return Ok((codec::encode_png(&img, s.png_compression)?, "png".into())),
    };
    Ok((bytes, format))
}

// ---------------------------------------------------------------------------------------------
// Watermark preprocessing
// ---------------------------------------------------------------------------------------------

/// Pillow re-saves the cleaned image under the source's extension and the translator reads that
/// file back, so a JPEG source goes through JPEG quality 75 (Pillow's default) again.
fn resave_like(img: &DynamicImage, ext: &str) -> Result<Option<Vec<u8>>> {
    Ok(Some(match ext {
        ".jpg" | ".jpeg" => {
            if codec::has_alpha(img) {
                // Pillow cannot write RGBA as JPEG: preprocessing fails and the original is used
                return Ok(None);
            }
            codec::encode_jpeg(img, 75, false)?
        }
        ".webp" => codec::encode_webp(img, Some(80.0), true)?,
        ".gif" => codec::encode_gif(img)?,
        _ => codec::encode_png(img, 6)?,
    }))
}

/// Port of `preprocess_image_for_watermarks`: contrast 1.5, brightness 1.1 and Pillow's SHARPEN
/// filter (after the advanced OpenCV steps when those are on). Returns the image to translate and
/// where the cleaned copy was saved.
pub fn preprocess_for_watermarks(
    img: &DynamicImage,
    file_name: &str,
    s: &WatermarkSettings,
    output_dir: Option<&Path>,
) -> Result<(DynamicImage, Option<PathBuf>)> {
    if !s.enabled {
        return Ok((img.clone(), None));
    }
    let mut work = if codec::has_alpha(img) {
        DynamicImage::ImageRgba8(img.to_rgba8())
    } else {
        DynamicImage::ImageRgb8(img.to_rgb8())
    };
    if s.advanced {
        work = crate::watermark::advanced_watermark_removal(&work);
    }
    work = codec::contrast(&work, 1.5);
    work = codec::brightness(&work, 1.1);
    work = codec::sharpen_filter(&work);
    let (stem, ext) = file_stem_ext(file_name);
    let Some(bytes) = resave_like(&work, &ext)? else {
        return Ok((img.clone(), None));
    };
    let mut saved = None;
    if s.save_cleaned {
        if let Some(dir) = output_dir {
            let path = dir.join("OCR").join("cleaned").join(format!("{stem}_cleaned{ext}"));
            write_file(&path, &bytes)?;
            saved = Some(path);
        }
    }
    let back = image::load_from_memory(&bytes).map_err(|e| anyhow!("cannot read the cleaned image: {e}"))?;
    Ok((back, saved))
}

// ---------------------------------------------------------------------------------------------
// Chunk planning
// ---------------------------------------------------------------------------------------------

/// Python's `IMAGE_SMART_CHUNK_*` defaults (environment-only settings there).
const SMART_MIN_CHUNK_HEIGHT: u32 = 600;
const SMART_MAX_FOREGROUND_RATIO: f64 = 0.01;
const SMART_MIN_GAP_ROWS: u32 = 12;
const SMART_CUT_PADDING_ROWS: u32 = 4;

/// `_image_chunk_overlap_pixels`.
pub fn overlap_pixels(chunk_height: u32, overlap_percent: f32, min_overlap: u32) -> u32 {
    let chunk = chunk_height.max(1);
    let mut overlap = ((chunk as f64) * (overlap_percent.max(0.0) as f64 / 100.0)) as u32;
    if min_overlap > 0 {
        overlap = overlap.max(min_overlap);
    }
    overlap.min(chunk - 1)
}

/// The plain overlapping ranges of `_image_chunk_ranges`.
pub fn overlap_ranges(height: u32, chunk_height: u32, overlap: u32) -> Vec<(u32, u32)> {
    let chunk = chunk_height.max(1);
    let overlap = overlap.min(chunk.saturating_sub(1));
    let mut out = Vec::new();
    let mut start = 0u32;
    while start < height {
        let end = (start + chunk).min(height);
        out.push((start, end));
        if end >= height {
            break;
        }
        let mut next = if overlap > 0 { end - overlap } else { end };
        if next <= start {
            next = end;
        }
        start = next;
    }
    out
}

/// numpy's linear-interpolation percentile of a 256-bin histogram with `n` samples.
fn percentile(hist: &[u64; 256], n: u64, q: f64) -> f64 {
    let pos = q / 100.0 * (n.saturating_sub(1)) as f64;
    let lo = pos.floor() as u64;
    let hi = pos.ceil() as u64;
    let kth = |k: u64| -> f64 {
        let mut seen = 0u64;
        for (v, c) in hist.iter().enumerate() {
            seen += c;
            if seen > k {
                return v as f64;
            }
        }
        255.0
    };
    let a = kth(lo);
    let b = kth(hi);
    a + (b - a) * (pos - lo as f64)
}

/// `_smart_row_foreground_counts`: likely text pixels per row (visible pixels for transparent images).
pub fn row_foreground_counts(img: &DynamicImage) -> Vec<u32> {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    if codec::has_alpha(img) {
        let (mut amin, mut amax) = (255u8, 0u8);
        for p in rgba.pixels() {
            amin = amin.min(p[3]);
            amax = amax.max(p[3]);
        }
        if amax > amin {
            let counts: Vec<u32> = rgba.rows().map(|r| r.filter(|p| p[3] > 16).count() as u32).collect();
            if counts.iter().any(|c| *c > 0) {
                return counts;
            }
        }
    }
    let gray: Vec<u8> = rgba
        .pixels()
        .map(|p| ((p[0] as u32 * 19595 + p[1] as u32 * 38470 + p[2] as u32 * 7471 + 0x8000) >> 16) as u8)
        .collect();
    let mut hist = [0u64; 256];
    for g in &gray {
        hist[*g as usize] += 1;
    }
    let n = gray.len() as u64;
    if n == 0 {
        return Vec::new();
    }
    let low = percentile(&hist, n, 5.0);
    let high = percentile(&hist, n, 95.0);
    let median = percentile(&hist, n, 50.0);
    let contrast = high - low;
    if contrast < 18.0 {
        return vec![w; h as usize];
    }
    let light = median >= 128.0;
    let threshold = if light {
        (low + 25f64.max(contrast * 0.35)).min(245.0)
    } else {
        (high - 25f64.max(contrast * 0.35)).max(10.0)
    };
    gray.chunks(w.max(1) as usize)
        .map(|row| {
            row.iter()
                .filter(|g| if light { (**g as f64) <= threshold } else { (**g as f64) >= threshold })
                .count() as u32
        })
        .collect()
}

/// `_smart_image_chunk_ranges`: cuts in whitespace gaps near every `chunk_height` rows; empty when
/// the page has no usable gaps (the overlap splitter is used then).
pub fn smart_ranges(counts: &[u32], width: u32, height: u32, chunk_height: u32) -> Vec<(u32, u32)> {
    let target_height = chunk_height.max(1);
    let min_chunk = SMART_MIN_CHUNK_HEIGHT.min(target_height);
    let height = height.min(counts.len() as u32);
    if height <= target_height {
        return vec![(0, height)];
    }
    let fg = &counts[..height as usize];
    let max_fg = (width as f64 * SMART_MAX_FOREGROUND_RATIO) as u32;
    let mut candidates = Vec::new();
    let mut in_gap = false;
    let mut gap_start = 0u32;
    for (y, c) in fg.iter().enumerate() {
        let y = y as u32;
        if *c <= max_fg {
            if !in_gap {
                in_gap = true;
                gap_start = y;
            }
        } else if in_gap {
            if y - gap_start >= SMART_MIN_GAP_ROWS {
                candidates.push((gap_start + y) / 2);
            }
            in_gap = false;
        }
    }
    if in_gap && height - gap_start >= SMART_MIN_GAP_ROWS {
        candidates.push((gap_start + height) / 2);
    }
    let pad = SMART_CUT_PADDING_ROWS;
    let window_max = |c: u32| -> u32 {
        let a = c.saturating_sub(pad) as usize;
        let b = ((c + pad + 1).min(height)) as usize;
        if a >= b {
            width
        } else {
            fg[a..b].iter().copied().max().unwrap_or(width)
        }
    };
    let mut cuts = Vec::new();
    let mut last = 0u32;
    while last + target_height < height {
        let target = last + target_height;
        let min_next = last + min_chunk;
        let mut best: Option<(u32, (u32, u32))> = None;
        for &c in candidates.iter().filter(|c| **c > min_next) {
            let key = ((c as i64 - target as i64).unsigned_abs() as u32, window_max(c));
            if best.map(|(_, k)| key < k).unwrap_or(true) {
                best = Some((c, key));
            }
        }
        let Some((b, _)) = best else { break };
        if b >= height {
            break;
        }
        cuts.push(b);
        last = b;
    }
    if cuts.is_empty() {
        return Vec::new();
    }
    for &cut in &cuts {
        let a = cut.saturating_sub(pad) as usize;
        let b = ((cut + pad + 1).min(height)) as usize;
        if fg[a..b].iter().any(|c| *c > max_fg) {
            return Vec::new();
        }
    }
    let mut ranges = Vec::new();
    let mut prev = 0u32;
    for &c in &cuts {
        ranges.push((prev, c));
        prev = c;
    }
    ranges.push((prev, height));
    let max_reasonable = (target_height * 2).max(target_height + min_chunk);
    if ranges.iter().any(|(a, b)| b - a > max_reasonable) {
        return Vec::new();
    }
    ranges
}

/// `_image_chunk_ranges`: smart whitespace cuts when Smart Line-boundary Chunking is on and the page
/// allows them, else overlapping slices.
pub fn plan_chunks(
    img: Option<&DynamicImage>,
    height: u32,
    chunk_height: u32,
    overlap_percent: f32,
    min_overlap: u32,
    smart: bool,
) -> Vec<(u32, u32)> {
    if height == 0 {
        return Vec::new();
    }
    let chunk = chunk_height.max(1);
    if let (Some(img), true) = (img, smart) {
        let counts = row_foreground_counts(img);
        let ranges = smart_ranges(&counts, img.width(), height, chunk);
        if !ranges.is_empty() {
            return ranges;
        }
    }
    overlap_ranges(height, chunk, overlap_pixels(chunk, overlap_percent, min_overlap))
}

// ---------------------------------------------------------------------------------------------
// OCR chunk merge
// ---------------------------------------------------------------------------------------------

/// Python's `VISION_OCR_FUZZY_CHUNK_DEDUPE_THRESHOLD` / `_MIN_LENGTH` defaults.
const FUZZY_THRESHOLD: f64 = 0.85;
const FUZZY_MIN_LENGTH: usize = 30;

/// `difflib.SequenceMatcher(None, a, b).ratio()` on characters (with difflib's autojunk rule).
pub fn sequence_ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    let mut b2j: std::collections::HashMap<char, Vec<usize>> = std::collections::HashMap::new();
    for (j, c) in b.iter().enumerate() {
        b2j.entry(*c).or_default().push(j);
    }
    if b.len() >= 200 {
        let ntest = b.len() / 100 + 1;
        b2j.retain(|_, v| v.len() <= ntest);
    }
    let longest = |alo: usize, ahi: usize, blo: usize, bhi: usize| -> (usize, usize, usize) {
        let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0usize);
        let mut j2len: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for i in alo..ahi {
            let mut newj2len = std::collections::HashMap::new();
            if let Some(js) = b2j.get(&a[i]) {
                for &j in js {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = j.checked_sub(1).and_then(|p| j2len.get(&p)).copied().unwrap_or(0) + 1;
                    newj2len.insert(j, k);
                    if k > bestsize {
                        besti = i + 1 - k;
                        bestj = j + 1 - k;
                        bestsize = k;
                    }
                }
            }
            j2len = newj2len;
        }
        while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
            besti -= 1;
            bestj -= 1;
            bestsize += 1;
        }
        while besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize] {
            bestsize += 1;
        }
        (besti, bestj, bestsize)
    };
    let mut matches = 0usize;
    let mut queue = vec![(0usize, a.len(), 0usize, b.len())];
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = longest(alo, ahi, blo, bhi);
        if k > 0 {
            matches += k;
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    2.0 * matches as f64 / total as f64
}

fn is_structural_markdown_line(line: &str) -> bool {
    let s = line.trim();
    if s.is_empty() || s.starts_with('>') || s.starts_with('|') || s.starts_with("```") {
        return true;
    }
    static RE1: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static RE2: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let r1 = RE1.get_or_init(|| regex::Regex::new(r"^(#{1,6}\s+|[-*+]\s+|\d+[\.)]\s+)").unwrap());
    let r2 = RE2.get_or_init(|| regex::Regex::new(r"^\|?[\s:=-]{3,}\|").unwrap());
    r1.is_match(s) || r2.is_match(s)
}

fn is_compact_list_line(line: &str) -> bool {
    let s = line.trim();
    if s.is_empty() {
        return false;
    }
    static RES: std::sync::OnceLock<Vec<regex::Regex>> = std::sync::OnceLock::new();
    let res = RES.get_or_init(|| {
        [
            r"^[\u{2460}-\u{2473}\u{3251}-\u{325f}\u{2776}-\u{277f}]\s*",
            r"^[-*+]\s+\S",
            r"^(?:\d+|[A-Za-z])[.)]\s+\S",
            r"^[\[\(（【<《].+[\]\)）】>》]\s*$",
        ]
        .iter()
        .map(|p| regex::Regex::new(p).unwrap())
        .collect()
    });
    res.iter().any(|r| r.is_match(s))
}

fn should_merge_chunk_boundary(previous: &str, current: &str) -> bool {
    let prev = previous.trim_end();
    let cur = current.trim_start();
    if prev.is_empty() || cur.is_empty() {
        return false;
    }
    if is_structural_markdown_line(prev) || is_structural_markdown_line(cur) {
        return false;
    }
    let terminal = ".!?。！？…;；:：)]}”’\"'";
    !prev.chars().last().map(|c| terminal.contains(c)).unwrap_or(false)
}

fn join_boundary(previous: &str, current: &str) -> String {
    let prev = previous.trim_end();
    let cur = current.trim_start();
    if prev.is_empty() {
        return cur.to_string();
    }
    if let Some(p) = prev.strip_suffix('-') {
        return format!("{p}{cur}");
    }
    format!("{prev} {cur}")
}

/// Port of `_combine_ocr_chunks`: joins the chunk texts, drops lines repeated by the chunk overlap and
/// rejoins sentences cut at a chunk edge. With `fuzzy` (Fuzzy OCR Chunk Dedupe) a long line that is
/// 85% similar to one of the last five kept lines is dropped too.
pub fn combine_ocr_chunks(chunks: &[String], fuzzy: bool) -> String {
    let mut combined: Vec<String> = Vec::new();
    for chunk in chunks {
        let mut lines: Vec<String> = chunk.lines().map(|l| l.trim_end().to_string()).collect();
        while lines.first().map(|l| l.trim().is_empty()).unwrap_or(false) {
            lines.remove(0);
        }
        while lines.last().map(|l| l.trim().is_empty()).unwrap_or(false) {
            lines.pop();
        }
        if lines.is_empty() {
            continue;
        }
        let max_overlap = 20.min(combined.len()).min(lines.len());
        let mut overlap = 0;
        for n in (1..=max_overlap).rev() {
            if combined[combined.len() - n..] == lines[..n] {
                overlap = n;
                break;
            }
        }
        let lines = &lines[overlap..];
        let mut merged_boundary = false;
        for (idx, line) in lines.iter().enumerate() {
            if line.trim().is_empty() {
                let next_line = lines[idx + 1..].iter().find(|l| !l.trim().is_empty()).cloned().unwrap_or_default();
                let previous = combined.last().cloned().unwrap_or_default();
                let keep = !previous.trim().is_empty()
                    && (next_line.trim().is_empty() || !(is_compact_list_line(&previous) && is_compact_list_line(&next_line)));
                if !combined.is_empty() && keep {
                    combined.push(String::new());
                }
                continue;
            }
            if !merged_boundary {
                if let Some(last) = combined.last() {
                    if !last.trim().is_empty() && should_merge_chunk_boundary(last, line) {
                        let joined = join_boundary(last, line);
                        *combined.last_mut().unwrap() = joined;
                        merged_boundary = true;
                        continue;
                    }
                }
            }
            merged_boundary = true;
            if combined.last().map(|l| l.trim() == line.trim()).unwrap_or(false) {
                continue;
            }
            let norm = line.trim();
            if fuzzy && norm.chars().count() >= FUZZY_MIN_LENGTH {
                let start = combined.len().saturating_sub(5);
                let dup = combined[start..].iter().any(|prev| {
                    let p = prev.trim();
                    let (lp, ln) = (p.chars().count(), norm.chars().count());
                    if lp < FUZZY_MIN_LENGTH {
                        return false;
                    }
                    if (ln as f64 - lp as f64).abs() / (ln.max(lp).max(1) as f64) > 0.5 {
                        return false;
                    }
                    sequence_ratio(norm, p) >= FUZZY_THRESHOLD
                });
                if dup {
                    continue;
                }
            }
            combined.push(line.clone());
        }
    }
    combined.join("\n").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    fn cfg() -> (tempfile::TempDir, ConfigStore) {
        let tmp = tempfile::tempdir().unwrap();
        let db = glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap();
        (tmp, ConfigStore::new(db))
    }

    #[test]
    fn defaults_are_pyside6s() {
        let (_t, c) = cfg();
        let s = CompressionSettings::load(&c);
        assert!(!s.enabled);
        assert_eq!(s.format, "auto");
        assert_eq!((s.max_dimension, s.webp_quality, s.jpeg_quality, s.png_compression), (2048, 85, 85, 6));
        assert!(s.auto_compress && s.optimize_for_ocr && s.progressive);
        assert!(!s.preserve_transparency && !s.preserve_original_format && !s.save_compressed);
        assert_eq!(s.max_size_mb, 10.0);
        let w = WatermarkSettings::load(&c);
        assert!(w.enabled && !w.advanced && !w.save_cleaned);
    }

    #[test]
    fn auto_format_follows_compress_image() {
        let (_t, c) = cfg();
        let mut s = CompressionSettings::load(&c);
        assert_eq!(auto_format(&s, "png", false, 500_000, 1.0), "jpeg");
        assert_eq!(auto_format(&s, "png", false, 2_000_000, 1.0), "webp");
        assert_eq!(auto_format(&s, "png", false, 500_000, 6.0), "webp");
        assert_eq!(auto_format(&s, "gif", false, 10, 0.1), "webp");
        s.preserve_transparency = true;
        assert_eq!(auto_format(&s, "gif", true, 10, 0.1), "png");
        assert_eq!(auto_format(&s, "png", true, 10, 0.1), "webp");
        s.optimize_for_ocr = false;
        s.preserve_transparency = false;
        assert_eq!(auto_format(&s, "png", false, 2_000_000, 1.0), "jpeg");
        s.preserve_original_format = true;
        assert_eq!(auto_format(&s, "bmp", false, 10, 0.1), "png");
        assert_eq!(auto_format(&s, "gif", false, 10, 0.1), "gif");
    }

    #[test]
    fn tall_images_keep_their_height() {
        assert_eq!(compressed_size(1000, 1000, 2048, 2000), None);
        assert_eq!(compressed_size(4096, 1000, 2048, 2000), Some((2048, 500)));
        // tall (chunked) image: only the width is limited
        assert_eq!(compressed_size(3000, 9000, 2048, 2000), Some((2048, 6144)));
        assert_eq!(compressed_size(800, 9000, 2048, 2000), None);
    }

    fn photo(w: u32, h: u32) -> Vec<u8> {
        let mut img = RgbImage::new(w, h);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = Rgb([((x * 7 + y * 3) % 256) as u8, ((x * y) % 251) as u8, ((x ^ y) % 256) as u8]);
        }
        codec::encode_png(&DynamicImage::ImageRgb8(img), 6).unwrap()
    }

    #[test]
    fn compression_resizes_encodes_and_saves() {
        let (t, c) = cfg();
        let mut s = CompressionSettings::load(&c);
        let src = photo(300, 200);
        assert!(compress_image(&src, "a.png", 2000, &s, None).unwrap().is_none());
        s.enabled = true;
        s.max_dimension = 100;
        let out = compress_image(&src, "a.png", 2000, &s, None).unwrap().unwrap();
        assert_eq!(out.format, "jpeg");
        let back = image::load_from_memory(&out.bytes).unwrap();
        assert_eq!((back.width(), back.height()), (100, 66));
        s.format = "webp".into();
        s.save_compressed = true;
        let out = compress_image(&src, "dir/pic.png", 2000, &s, Some(t.path())).unwrap().unwrap();
        let saved = out.saved_to.unwrap();
        assert!(saved.ends_with("OCR/compressed/pic_compressed.webp"));
        assert!(saved.is_file());
    }

    #[test]
    fn a_size_target_that_cannot_be_met_keeps_the_original() {
        let (_t, c) = cfg();
        let mut s = CompressionSettings::load(&c);
        s.enabled = true;
        s.format = "png".into();
        s.max_size_mb = 0.000_01;
        s.auto_compress = false;
        assert!(compress_image(&photo(64, 64), "a.png", 2000, &s, None).unwrap().is_none());
    }

    #[test]
    fn chunk_bytes_pick_the_compression_format() {
        let (_t, c) = cfg();
        let mut s = CompressionSettings::load(&c);
        let img = image::load_from_memory(&photo(40, 40)).unwrap();
        assert_eq!(chunk_bytes(&img, &s, None).unwrap().1, "png");
        s.enabled = true;
        assert_eq!(chunk_bytes(&img, &s, None).unwrap().1, "webp");
        s.preserve_original_format = true;
        assert_eq!(chunk_bytes(&img, &s, Some("jpg")).unwrap().1, "jpeg");
        assert_eq!(chunk_bytes(&img, &s, Some("gif")).unwrap().1, "gif");
        s.format = "jpeg".into();
        let (b, f) = chunk_bytes(&img, &s, None).unwrap();
        assert_eq!((codec::sniff_format(&b), f.as_str()), (Some("jpeg"), "jpeg"));
    }

    #[test]
    fn watermark_preprocessing_changes_pixels_and_saves() {
        let (t, c) = cfg();
        let mut s = WatermarkSettings::load(&c);
        let img = image::load_from_memory(&photo(30, 30)).unwrap();
        let (out, saved) = preprocess_for_watermarks(&img, "x.png", &s, Some(t.path())).unwrap();
        assert!(saved.is_none());
        assert_ne!(out.to_rgb8(), img.to_rgb8());
        s.save_cleaned = true;
        let (_, saved) = preprocess_for_watermarks(&img, "x.png", &s, Some(t.path())).unwrap();
        assert!(saved.unwrap().ends_with("OCR/cleaned/x_cleaned.png"));
        s.enabled = false;
        let (same, _) = preprocess_for_watermarks(&img, "x.png", &s, None).unwrap();
        assert_eq!(same.to_rgb8(), img.to_rgb8());
    }

    #[test]
    fn overlap_ranges_match_python() {
        assert_eq!(overlap_pixels(2000, 3.0, 80), 80);
        assert_eq!(overlap_pixels(2000, 10.0, 80), 200);
        let r = overlap_ranges(5000, 2000, 80);
        assert_eq!(r, vec![(0, 2000), (1920, 3920), (3840, 5000)]);
        assert_eq!(overlap_ranges(1500, 2000, 80), vec![(0, 1500)]);
    }

    #[test]
    fn smart_chunks_cut_in_whitespace() {
        // a 100 px wide page of 30-row text lines separated by 20-row gaps
        let mut counts = Vec::new();
        for _ in 0..100 {
            counts.extend(std::iter::repeat(50u32).take(30));
            counts.extend(std::iter::repeat(0u32).take(20));
        }
        let r = smart_ranges(&counts, 100, counts.len() as u32, 1000);
        assert!(r.len() >= 5);
        assert_eq!(r.first().unwrap().0, 0);
        assert_eq!(r.last().unwrap().1, 5000);
        for (a, b) in r.windows(2).map(|w| (w[0], w[1])) {
            assert_eq!(a.1, b.0);
            // every cut lies inside a gap
            assert_eq!(counts[a.1 as usize], 0);
        }
        // no gaps at all: the overlap splitter is used
        assert!(smart_ranges(&vec![80u32; 5000], 100, 5000, 1000).is_empty());
    }

    #[test]
    fn plan_chunks_falls_back_to_overlap() {
        let mut img = RgbImage::new(50, 3000);
        for (_, y, p) in img.enumerate_pixels_mut() {
            *p = if y % 2 == 0 { Rgb([0, 0, 0]) } else { Rgb([255, 255, 255]) };
        }
        let d = DynamicImage::ImageRgb8(img);
        let r = plan_chunks(Some(&d), 3000, 1000, 3.0, 80, true);
        assert_eq!(r, overlap_ranges(3000, 1000, 80));
    }

    #[test]
    fn ratio_matches_difflib() {
        assert_eq!(sequence_ratio("abcd", "bcde"), 0.75);
        assert_eq!(sequence_ratio("", ""), 1.0);
        assert!((sequence_ratio("The quick brown fox", "The quick brown fax") - 0.947).abs() < 0.01);
    }

    #[test]
    fn combines_chunks_like_python() {
        let chunks = vec!["Line one.\nThe sentence is cut".to_string(), "The sentence is cut\nacross chunks.\n\nNext.".to_string()];
        // the repeated overlap line is dropped and the cut sentence is joined again
        assert_eq!(combine_ocr_chunks(&chunks, false), "Line one.\nThe sentence is cut across chunks.\n\nNext.");
        let chunks = vec!["First part of a sentence".to_string(), "that goes on.".to_string()];
        assert_eq!(combine_ocr_chunks(&chunks, false), "First part of a sentence that goes on.");
        let a = "This is a fairly long OCR line that repeats at the edge.";
        let b = "This is a fairly long OCR line that repeats at the edqe.";
        let chunks = vec![format!("{a}"), format!("{b}\nMore text.")];
        // the near-duplicate stays without fuzzy dedupe and is dropped with it
        assert!(combine_ocr_chunks(&chunks, false).contains(b));
        assert!(!combine_ocr_chunks(&chunks, true).contains(b));
    }
}
