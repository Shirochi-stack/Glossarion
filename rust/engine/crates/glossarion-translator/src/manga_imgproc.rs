//! Image steps of PySide6's manga pipeline that the Rust pipeline shares:
//!
//! - OCR preprocessing (`MangaTranslator._preprocess_image`, `_detect_quality_issues`, the ROI
//!   enhancements of `_prepare_ocr_rois_from_bubbles`): Pillow's `ImageEnhance` Contrast, Sharpness and
//!   Brightness, ported pixel for pixel, with the auto-detect contrast / blur test.
//! - The page color test of `create_text_mask`'s Auto Iterations (black-and-white vs color).
//! - Local inpainting as `LocalInpainter.inpaint` dispatches it: the HD strategy (resize / crop /
//!   original), then tiling (`manga_settings.tiling.*`, `_inpaint_tiled` with its seam blending and
//!   no-op retry), then the model.

use crate::manga_settings::MangaSettings;
use anyhow::Result;
use image::imageops::FilterType;
use image::{GrayImage, Luma, Rgb, RgbImage};

// ---------------------------------------------------------------------------------------------
// Pillow helpers
// ---------------------------------------------------------------------------------------------

/// Pillow's `convert('L')`: ITU-R 601-2 luma in 16-bit fixed point.
pub fn pil_luma(p: &Rgb<u8>) -> u8 {
    ((p[0] as u32 * 19595 + p[1] as u32 * 38470 + p[2] as u32 * 7471 + 0x8000) >> 16).min(255) as u8
}

pub fn to_gray(img: &RgbImage) -> GrayImage {
    let (w, h) = img.dimensions();
    let mut out = GrayImage::new(w, h);
    for (x, y, p) in img.enumerate_pixels() {
        out.put_pixel(x, y, Luma([pil_luma(p)]));
    }
    out
}

/// `Image.blend(degenerate, image, factor)` for 8-bit RGB: `d + f * (i - d)`, clipped, truncated.
fn blend(degenerate: &RgbImage, img: &RgbImage, factor: f32) -> RgbImage {
    let mut out = img.clone();
    for (o, (d, i)) in out.pixels_mut().zip(degenerate.pixels().zip(img.pixels())) {
        for c in 0..3 {
            let v = d[c] as f32 + factor * (i[c] as f32 - d[c] as f32);
            o[c] = v.clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// `ImageEnhance.Contrast(img).enhance(factor)`: blend with a flat image of the mean gray.
pub fn enhance_contrast(img: &RgbImage, factor: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return img.clone();
    }
    let sum: u64 = img.pixels().map(|p| pil_luma(p) as u64).sum();
    let mean = (sum as f64 / (w as u64 * h as u64) as f64 + 0.5) as u8;
    let degenerate = RgbImage::from_pixel(w, h, Rgb([mean, mean, mean]));
    blend(&degenerate, img, factor)
}

/// `ImageEnhance.Sharpness(img).enhance(factor)`: blend with `ImageFilter.SMOOTH` (3x3, center 5,
/// scale 13; Pillow keeps the border pixels as they are).
pub fn enhance_sharpness(img: &RgbImage, factor: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    let mut smooth = img.clone();
    if w >= 3 && h >= 3 {
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let mut acc = [0f32; 3];
                for dy in 0..3u32 {
                    for dx in 0..3u32 {
                        let k = if dx == 1 && dy == 1 { 5.0 } else { 1.0 };
                        let p = img.get_pixel(x + dx - 1, y + dy - 1);
                        for c in 0..3 {
                            acc[c] += p[c] as f32 * k;
                        }
                    }
                }
                let px = Rgb([
                    (acc[0] / 13.0 + 0.5).clamp(0.0, 255.0) as u8,
                    (acc[1] / 13.0 + 0.5).clamp(0.0, 255.0) as u8,
                    (acc[2] / 13.0 + 0.5).clamp(0.0, 255.0) as u8,
                ]);
                smooth.put_pixel(x, y, px);
            }
        }
    }
    blend(&smooth, img, factor)
}

/// `ImageEnhance.Brightness(img).enhance(factor)`: blend with black.
pub fn enhance_brightness(img: &RgbImage, factor: f32) -> RgbImage {
    let (w, h) = img.dimensions();
    blend(&RgbImage::new(w, h), img, factor)
}

// ---------------------------------------------------------------------------------------------
// OCR preprocessing
// ---------------------------------------------------------------------------------------------

/// Why `_detect_quality_issues` asks for enhancement, if it does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualityIssue {
    LowContrast,
    Blur,
}

/// `_detect_quality_issues`: low contrast when the gray standard deviation is below
/// `contrast_threshold * 100`, blur when the variance of the 3x3 Laplacian (`cv2.Laplacian`,
/// reflect-101 border) is below `sharpness_threshold * 100`.
pub fn detect_quality_issues(img: &RgbImage, contrast_threshold: f32, sharpness_threshold: f32) -> Option<QualityIssue> {
    let gray = to_gray(img);
    let (w, h) = gray.dimensions();
    let n = (w as u64 * h as u64) as f64;
    if n == 0.0 {
        return None;
    }
    let mean = gray.pixels().map(|p| p[0] as f64).sum::<f64>() / n;
    let var = gray.pixels().map(|p| (p[0] as f64 - mean).powi(2)).sum::<f64>() / n;
    if var.sqrt() < contrast_threshold as f64 * 100.0 {
        return Some(QualityIssue::LowContrast);
    }
    let refl = |i: i64, n: u32| -> u32 {
        let n = n as i64;
        if n == 1 {
            return 0;
        }
        let mut i = i;
        if i < 0 {
            i = -i;
        }
        if i >= n {
            i = 2 * (n - 1) - i;
        }
        i.clamp(0, n - 1) as u32
    };
    let mut lap: Vec<f64> = Vec::with_capacity(n as usize);
    for y in 0..h {
        for x in 0..w {
            let g = |dx: i64, dy: i64| gray.get_pixel(refl(x as i64 + dx, w), refl(y as i64 + dy, h))[0] as f64;
            lap.push(g(0, -1) + g(-1, 0) + g(1, 0) + g(0, 1) - 4.0 * g(0, 0));
        }
    }
    let lm = lap.iter().sum::<f64>() / n;
    let lv = lap.iter().map(|v| (v - lm).powi(2)).sum::<f64>() / n;
    if lv < sharpness_threshold as f64 * 100.0 {
        return Some(QualityIssue::Blur);
    }
    None
}

/// The contrast -> sharpness -> brightness enhancement chain of `_preprocess_image`.
pub fn enhance_for_ocr(img: &RgbImage, s: &MangaSettings) -> RgbImage {
    let mut out = enhance_contrast(img, 1.0 + s.contrast_threshold);
    out = enhance_sharpness(&out, 1.0 + s.sharpness_threshold);
    if (s.enhancement_strength - 1.0).abs() > f32::EPSILON {
        out = enhance_brightness(&out, s.enhancement_strength);
    }
    out
}

/// What `_preprocess_image` did to a page before full-page OCR.
pub struct Preprocessed {
    pub image: RgbImage,
    /// original pixels per preprocessed pixel (1.0 when the page was not resized)
    pub scale: f32,
    /// the auto-detect result when it ran (`None` when auto-detect is off or found nothing)
    pub issue: Option<QualityIssue>,
    pub enhanced: bool,
}

/// `_preprocess_image` (Preprocessing enabled): with auto-detect on, enhance only pages with a
/// quality issue; then shrink to `max_image_dimension` (Lanczos). Without preprocessing the page is
/// sent as it is.
pub fn preprocess_page(img: &RgbImage, s: &MangaSettings) -> Preprocessed {
    if !s.preprocessing_enabled {
        return Preprocessed { image: img.clone(), scale: 1.0, issue: None, enhanced: false };
    }
    let (issue, needs) = if s.auto_detect_quality {
        let issue = detect_quality_issues(img, s.contrast_threshold, s.sharpness_threshold);
        (issue, issue.is_some())
    } else {
        (None, true)
    };
    let mut out = if needs { enhance_for_ocr(img, s) } else { img.clone() };
    let (w, h) = out.dimensions();
    let md = s.max_image_dimension.max(1);
    let mut scale = 1.0;
    if w > md || h > md {
        let ratio = (md as f32 / w as f32).min(md as f32 / h as f32);
        let (nw, nh) = (((w as f32 * ratio) as u32).max(1), ((h as f32 * ratio) as u32).max(1));
        out = image::imageops::resize(&out, nw, nh, FilterType::Lanczos3);
        scale = w as f32 / nw as f32;
    }
    Preprocessed { image: out, scale, issue, enhanced: needs }
}

/// The ROI enhancement of `_prepare_ocr_rois_from_bubbles` (only with Preprocessing enabled):
/// contrast / sharpness when non-zero, brightness when not 1, then the ROI max side.
pub fn enhance_roi(crop: &RgbImage, s: &MangaSettings) -> RgbImage {
    if !s.preprocessing_enabled {
        return crop.clone();
    }
    let mut out = crop.clone();
    if s.contrast_threshold != 0.0 {
        out = enhance_contrast(&out, 1.0 + s.contrast_threshold);
    }
    if s.sharpness_threshold != 0.0 {
        out = enhance_sharpness(&out, 1.0 + s.sharpness_threshold);
    }
    if s.enhancement_strength != 0.0 && (s.enhancement_strength - 1.0).abs() > f32::EPSILON {
        out = enhance_brightness(&out, s.enhancement_strength);
    }
    let max_side = s.roi_max_side;
    let (w, h) = out.dimensions();
    if max_side > 0 && (w > max_side || h > max_side) {
        let ratio = (max_side as f32 / w as f32).min(max_side as f32 / h as f32);
        out = image::imageops::resize(
            &out,
            ((w as f32 * ratio) as u32).max(1),
            ((h as f32 * ratio) as u32).max(1),
            FilterType::Lanczos3,
        );
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Auto Iterations
// ---------------------------------------------------------------------------------------------

/// `create_text_mask`'s B&W test: the mean absolute difference between every pair of color channels
/// is below 2.
pub fn is_black_and_white(img: &RgbImage) -> bool {
    let n = img.pixels().len().max(1) as f64;
    let (mut d01, mut d12, mut d02) = (0f64, 0f64, 0f64);
    for p in img.pixels() {
        let (a, b, c) = (p[0] as f64, p[1] as f64, p[2] as f64);
        d01 += (a - b).abs();
        d12 += (b - c).abs();
        d02 += (a - c).abs();
    }
    (d01 / n).max(d12 / n).max(d02 / n) < 2.0
}

/// The mask growth of one region class, as `create_text_mask` picks it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskGrowth {
    /// pixels the base dilation adds on each side (the ellipse kernel size / 2 in auto mode,
    /// `mask_dilation` otherwise)
    pub base: u32,
    pub iterations: u32,
    pub kernel: u32,
}

/// `create_text_mask` with Auto Iterations: the base dilation follows the OCR provider and RT-DETR
/// guidance (Google / Azure guided: bubbles 0, free text 15; unguided Azure 5, Google 15; other
/// providers 0), the iterations follow the page (B&W: text bubbles 2, empty bubbles 2, free text 0;
/// color: 4 each; MAT: 0), the kernel is 5x5. Without it the configured values are used.
/// `class_id`: 0 empty bubble, 1 text bubble, 2 free text.
pub fn mask_growth(s: &MangaSettings, class_id: u8, page_bw: bool) -> MaskGrowth {
    if !s.auto_iterations {
        return MaskGrowth {
            base: s.mask_dilation,
            iterations: s.dilation_iterations_for(class_id),
            kernel: s.dilation_kernel_size,
        };
    }
    let provider = s.ocr_provider.to_ascii_lowercase();
    let kernel_px: u32 = match provider.as_str() {
        "azure" | "google" => {
            if s.bubble_detection_enabled && s.use_rtdetr_for_ocr_regions {
                if class_id == 2 { 15 } else { 0 }
            } else if provider == "azure" {
                5
            } else {
                15
            }
        }
        _ => 0,
    };
    let mat = matches!(s.inpaint_method.as_str(), "local" | "hybrid") && s.local_inpaint_method == "mat";
    let iterations = if mat {
        0
    } else if page_bw {
        if class_id == 2 { 0 } else { 2 }
    } else {
        4
    };
    MaskGrowth { base: kernel_px / 2, iterations, kernel: 5 }
}

/// Inpainter passes: one with Auto Iterations (PySide6 sets `_current_inpainter_iterations` to 1),
/// else the configured passes.
pub fn inpainter_passes(s: &MangaSettings) -> u32 {
    if s.auto_iterations {
        1
    } else {
        s.inpaint_passes.clamp(1, 4)
    }
}

// ---------------------------------------------------------------------------------------------
// Local inpainting dispatch (HD strategy + tiling)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HdStrategy {
    Resize,
    Crop,
    Original,
}

/// How `LocalInpainter.inpaint` treats a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InpaintPlan {
    pub strategy: HdStrategy,
    pub resize_limit: u32,
    pub crop_margin: u32,
    pub crop_trigger: u32,
    /// `(tile_size, tile_overlap)` when `manga_settings.tiling.enabled`
    pub tiling: Option<(u32, u32)>,
    /// Disable Performance Mode: no HD step and no tiling.
    pub whole_page: bool,
}

impl InpaintPlan {
    pub fn from_settings(s: &MangaSettings) -> Self {
        let strategy = match s.hd_strategy.as_str() {
            "crop" => HdStrategy::Crop,
            "original" => HdStrategy::Original,
            _ => HdStrategy::Resize,
        };
        InpaintPlan {
            strategy,
            resize_limit: s.hd_strategy_resize_limit.max(16),
            crop_margin: s.hd_strategy_crop_margin,
            crop_trigger: s.hd_strategy_crop_trigger_size.max(16),
            tiling: s.tiling_enabled.then_some((s.tile_size.max(64), s.tile_overlap)),
            whole_page: s.disable_inpaint_performance_mode,
        }
    }
}

/// Bounding boxes `(x, y, w, h)` of the 8-connected white (`> 127`) areas of a mask (the external
/// contours `cv2.findContours` gives the crop strategy).
pub fn mask_components(mask: &GrayImage) -> Vec<(u32, u32, u32, u32)> {
    let (w, h) = mask.dimensions();
    let mut seen = vec![false; (w * h) as usize];
    let mut out = Vec::new();
    let mut stack: Vec<(u32, u32)> = Vec::new();
    for y0 in 0..h {
        for x0 in 0..w {
            let i0 = (y0 * w + x0) as usize;
            if seen[i0] || mask.get_pixel(x0, y0)[0] <= 127 {
                continue;
            }
            seen[i0] = true;
            stack.push((x0, y0));
            let (mut x1, mut y1, mut x2, mut y2) = (x0, y0, x0, y0);
            while let Some((x, y)) = stack.pop() {
                x1 = x1.min(x);
                y1 = y1.min(y);
                x2 = x2.max(x);
                y2 = y2.max(y);
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                        if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                            continue;
                        }
                        let ni = (ny as u32 * w + nx as u32) as usize;
                        if !seen[ni] && mask.get_pixel(nx as u32, ny as u32)[0] > 127 {
                            seen[ni] = true;
                            stack.push((nx as u32, ny as u32));
                        }
                    }
                }
            }
            out.push((x1, y1, x2 - x1 + 1, y2 - y1 + 1));
        }
    }
    out
}

/// `_is_noop`: the mean gray difference inside the mask is below 0.75.
fn is_noop(original: &RgbImage, result: &RgbImage, mask: &GrayImage) -> bool {
    if original.dimensions() != result.dimensions() {
        return false;
    }
    let (mut sum, mut n) = (0f64, 0u64);
    for (x, y, m) in mask.enumerate_pixels() {
        if m[0] > 0 {
            let a = original.get_pixel(x, y);
            let b = result.get_pixel(x, y);
            let d = Rgb([a[0].abs_diff(b[0]), a[1].abs_diff(b[1]), a[2].abs_diff(b[2])]);
            sum += pil_luma(&d) as f64;
            n += 1;
        }
    }
    if n == 0 {
        return false;
    }
    sum / (n as f64) < 0.75
}

/// `cv2.dilate` with a 3x3 square kernel, once.
fn dilate3(mask: &GrayImage) -> GrayImage {
    let (w, h) = mask.dimensions();
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let mut v = 0u8;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx >= 0 && ny >= 0 && nx < w as i64 && ny < h as i64 {
                        v = v.max(mask.get_pixel(nx as u32, ny as u32)[0]);
                    }
                }
            }
            out.put_pixel(x, y, Luma([v]));
        }
    }
    out
}

/// `_blend_tile`: a linear ramp over the first `overlap` columns (and rows) of the new tile.
fn blend_tile(existing: &RgbImage, new_tile: &RgbImage, blend_x: bool, blend_y: bool, overlap: u32) -> RgbImage {
    let (w, h) = new_tile.dimensions();
    let mut result = new_tile.clone();
    if !blend_x && !blend_y {
        return result;
    }
    let mix = |e: &Rgb<u8>, n: &Rgb<u8>, a: f32| -> Rgb<u8> {
        Rgb([
            (e[0] as f32 * (1.0 - a) + n[0] as f32 * a) as u8,
            (e[1] as f32 * (1.0 - a) + n[1] as f32 * a) as u8,
            (e[2] as f32 * (1.0 - a) + n[2] as f32 * a) as u8,
        ])
    };
    if blend_x && overlap > 0 && w > overlap {
        for i in 0..overlap {
            let a = i as f32 / overlap as f32;
            for y in 0..h {
                let px = mix(existing.get_pixel(i, y), new_tile.get_pixel(i, y), a);
                result.put_pixel(i, y, px);
            }
        }
    }
    if blend_y && overlap > 0 && h > overlap {
        for i in 0..overlap {
            let a = i as f32 / overlap as f32;
            for x in 0..w {
                let px = mix(existing.get_pixel(x, i), new_tile.get_pixel(x, i), a);
                result.put_pixel(x, i, px);
            }
        }
    }
    result
}

/// The tile origins of `_inpaint_tiled` for one axis: steps of `tile - overlap`, a short last tile
/// moved back to a full tile.
pub fn tile_starts(len: u32, tile: u32, overlap: u32) -> Vec<u32> {
    let tile = tile.max(1);
    let step = tile.saturating_sub(overlap.min(tile - 1)).max(1);
    let mut out = Vec::new();
    let mut s = 0u32;
    while s < len {
        let end = (s + tile).min(len);
        let start = if end - s < tile && s > 0 { end.saturating_sub(tile) } else { s };
        out.push(start);
        s += step;
    }
    out
}

/// `_inpaint_tiled`: inpaint tile by tile (skipping tiles without mask), retry a tile that did not
/// change with its mask grown by 3x3, blend each tile into the result over the overlap.
pub fn inpaint_tiled<F>(img: &RgbImage, mask: &GrayImage, tile: u32, overlap: u32, core: &F) -> Result<RgbImage>
where
    F: Fn(&RgbImage, &GrayImage) -> Result<RgbImage>,
{
    let (w, h) = img.dimensions();
    let overlap = overlap.min(tile.saturating_sub(1));
    let mut result = img.clone();
    for y in tile_starts(h, tile, overlap) {
        let y_end = (y + tile).min(h);
        for x in tile_starts(w, tile, overlap) {
            let x_end = (x + tile).min(w);
            let (tw, th) = (x_end - x, y_end - y);
            let tile_mask = image::imageops::crop_imm(mask, x, y, tw, th).to_image();
            if !tile_mask.pixels().any(|p| p[0] > 0) {
                continue;
            }
            let tile_img = image::imageops::crop_imm(img, x, y, tw, th).to_image();
            let mut processed = core(&tile_img, &tile_mask)?;
            if is_noop(&tile_img, &processed, &tile_mask) {
                processed = core(&tile_img, &dilate3(&tile_mask))?;
            }
            if processed.dimensions() != (tw, th) {
                continue;
            }
            let placed = if overlap > 0 && (x > 0 || y > 0) {
                let existing = image::imageops::crop_imm(&result, x, y, tw, th).to_image();
                blend_tile(&existing, &processed, x > 0, y > 0, overlap)
            } else {
                processed
            };
            image::imageops::replace(&mut result, &placed, x as i64, y as i64);
        }
    }
    Ok(result)
}

/// `LocalInpainter.inpaint` for a whole page and its text mask: Disable Performance Mode runs the model
/// on the page as it is; else the HD strategy (resize to the limit and paste the masked pixels back /
/// crop around each masked area with the margin) when the page is above its trigger, else tiling
/// when enabled and the page is larger than a tile, else the model on the page. `core` runs the
/// model (all its passes) on one image.
pub fn local_inpaint<F>(img: &RgbImage, mask: &GrayImage, plan: &InpaintPlan, core: &F) -> Result<RgbImage>
where
    F: Fn(&RgbImage, &GrayImage) -> Result<RgbImage>,
{
    let (w, h) = img.dimensions();
    if plan.whole_page {
        return core(img, mask);
    }
    let longest = w.max(h);
    match plan.strategy {
        HdStrategy::Resize if longest > plan.resize_limit => {
            let ratio = plan.resize_limit as f32 / longest as f32;
            let nw = ((w as f32 * ratio + 0.5) as u32).max(1);
            let nh = ((h as f32 * ratio + 0.5) as u32).max(1);
            let small = image::imageops::resize(img, nw, nh, FilterType::Lanczos3);
            let small_mask = image::imageops::resize(mask, nw, nh, FilterType::Nearest);
            let done_small = core(&small, &small_mask)?;
            let full = image::imageops::resize(&done_small, w, h, FilterType::Lanczos3);
            let full_mask = image::imageops::resize(&small_mask, w, h, FilterType::Nearest);
            let mut out = img.clone();
            for (x, y, m) in full_mask.enumerate_pixels() {
                if m[0] > 0 {
                    out.put_pixel(x, y, *full.get_pixel(x, y));
                }
            }
            return Ok(out);
        }
        HdStrategy::Crop if longest > plan.crop_trigger => {
            let mut out = img.clone();
            let margin = plan.crop_margin;
            for (x, y, cw, ch) in mask_components(mask) {
                let l = x.saturating_sub(margin);
                let t = y.saturating_sub(margin);
                let r = (x + cw + margin).min(w);
                let b = (y + ch + margin).min(h);
                if r <= l || b <= t {
                    continue;
                }
                let crop = image::imageops::crop_imm(img, l, t, r - l, b - t).to_image();
                let crop_mask = image::imageops::crop_imm(mask, l, t, r - l, b - t).to_image();
                let patch = core(&crop, &crop_mask)?;
                if patch.dimensions() == crop.dimensions() {
                    image::imageops::replace(&mut out, &patch, l as i64, t as i64);
                }
            }
            return Ok(out);
        }
        _ => {}
    }
    if let Some((tile, overlap)) = plan.tiling {
        if h > tile || w > tile {
            return inpaint_tiled(img, mask, tile, overlap, core);
        }
    }
    core(img, mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::config::ConfigStore;

    fn settings(values: &[(&str, serde_json::Value)]) -> MangaSettings {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::new(glossarion_core::db::Db::open(&tmp.path().join("c.db")).unwrap());
        let mut m = serde_json::Map::new();
        for (k, v) in values {
            m.insert(k.to_string(), v.clone());
        }
        cfg.patch(&m).unwrap();
        MangaSettings::load(&cfg)
    }

    #[test]
    fn pillow_enhancers_match_their_formulas() {
        let mut img = RgbImage::from_pixel(4, 4, Rgb([100, 100, 100]));
        img.put_pixel(0, 0, Rgb([200, 200, 200]));
        // brightness 1.5: x1.5, truncated
        assert_eq!(enhance_brightness(&img, 1.5).get_pixel(1, 1)[0], 150);
        assert_eq!(enhance_brightness(&img, 1.5).get_pixel(0, 0)[0], 255);
        // contrast: mean gray 106.25 -> 106; 100 -> 106 + 1.4 * (100 - 106) = 97.6 -> 97
        let c = enhance_contrast(&img, 1.4);
        assert_eq!(c.get_pixel(1, 1)[0], 97);
        // sharpness 1.0 is the image itself
        assert_eq!(enhance_sharpness(&img, 1.0), img);
        // a flat image has nothing to sharpen
        let flat = RgbImage::from_pixel(5, 5, Rgb([80, 90, 100]));
        assert_eq!(enhance_sharpness(&flat, 2.0), flat);
    }

    #[test]
    fn quality_check_finds_flat_and_blurred_pages() {
        let flat = RgbImage::from_pixel(10, 10, Rgb([128, 128, 128]));
        assert_eq!(detect_quality_issues(&flat, 0.4, 0.3), Some(QualityIssue::LowContrast));
        let mut checker = RgbImage::new(10, 10);
        for (x, y, p) in checker.enumerate_pixels_mut() {
            *p = if (x + y) % 2 == 0 { Rgb([0, 0, 0]) } else { Rgb([255, 255, 255]) };
        }
        assert_eq!(detect_quality_issues(&checker, 0.4, 0.3), None);
        // a smooth left-to-right gradient has contrast but no edges
        let mut grad = RgbImage::new(200, 4);
        for (x, _, p) in grad.enumerate_pixels_mut() {
            let v = (x as f32 * 255.0 / 199.0) as u8;
            *p = Rgb([v, v, v]);
        }
        assert_eq!(detect_quality_issues(&grad, 0.4, 0.3), Some(QualityIssue::Blur));
    }

    #[test]
    fn preprocessing_follows_auto_detect_and_resizes() {
        let checker = {
            let mut i = RgbImage::new(40, 20);
            for (x, y, p) in i.enumerate_pixels_mut() {
                *p = if (x + y) % 2 == 0 { Rgb([10, 10, 10]) } else { Rgb([240, 240, 240]) };
            }
            i
        };
        let off = settings(&[]);
        let p = preprocess_page(&checker, &off);
        assert!(!p.enhanced && p.image == checker);
        let auto = settings(&[
            ("manga_settings.preprocessing.enabled", serde_json::json!(true)),
            ("manga_settings.preprocessing.max_image_dimension", serde_json::json!(20)),
        ]);
        let p = preprocess_page(&checker, &auto);
        assert!(!p.enhanced, "a sharp, contrasty page is left as it is");
        assert_eq!(p.image.dimensions(), (20, 10));
        assert!((p.scale - 2.0).abs() < 1e-6);
        let forced = settings(&[
            ("manga_settings.preprocessing.enabled", serde_json::json!(true)),
            ("manga_settings.preprocessing.auto_detect_quality", serde_json::json!(false)),
        ]);
        assert!(preprocess_page(&checker, &forced).enhanced);
    }

    #[test]
    fn auto_iterations_follow_provider_and_colors() {
        let s = settings(&[("manga_ocr_provider", serde_json::json!("google"))]);
        assert!(s.auto_iterations);
        assert_eq!(mask_growth(&s, 1, true), MaskGrowth { base: 0, iterations: 2, kernel: 5 });
        assert_eq!(mask_growth(&s, 2, true), MaskGrowth { base: 7, iterations: 0, kernel: 5 });
        assert_eq!(mask_growth(&s, 0, false).iterations, 4);
        let azure = settings(&[
            ("manga_ocr_provider", serde_json::json!("azure")),
            ("manga_settings.ocr.use_rtdetr_for_ocr_regions", serde_json::json!(false)),
        ]);
        assert_eq!(mask_growth(&azure, 1, true).base, 2);
        let manual = settings(&[
            ("manga_settings.auto_iterations", serde_json::json!(false)),
            ("manga_settings.use_all_iterations", serde_json::json!(false)),
            ("manga_settings.bubble_dilation_iterations", serde_json::json!(6)),
        ]);
        // text_bubble_dilation_iterations unset: the older bubble_dilation_iterations
        assert_eq!(mask_growth(&manual, 1, true).iterations, 6);
        assert_eq!(inpainter_passes(&s), 1);
        let mut bw = RgbImage::from_pixel(4, 4, Rgb([50, 50, 50]));
        assert!(is_black_and_white(&bw));
        bw.put_pixel(0, 0, Rgb([255, 0, 0]));
        assert!(!is_black_and_white(&bw));
    }

    #[test]
    fn tiles_cover_the_page_and_end_on_a_full_tile() {
        assert_eq!(tile_starts(1000, 512, 64), vec![0, 448, 488]);
        assert_eq!(tile_starts(300, 512, 64), vec![0]);
        assert_eq!(tile_starts(512, 512, 0), vec![0]);
    }

    #[test]
    fn dispatch_resizes_crops_or_tiles_like_local_inpainter() {
        use std::cell::RefCell;
        let img = RgbImage::from_pixel(800, 600, Rgb([255, 255, 255]));
        let mut mask = GrayImage::new(800, 600);
        for y in 100..120 {
            for x in 100..140 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let sizes = RefCell::new(Vec::new());
        let core = |i: &RgbImage, _m: &GrayImage| -> Result<RgbImage> {
            sizes.borrow_mut().push(i.dimensions());
            Ok(RgbImage::from_pixel(i.width(), i.height(), Rgb([0, 0, 0])))
        };
        let mut plan = InpaintPlan {
            strategy: HdStrategy::Resize,
            resize_limit: 400,
            crop_margin: 16,
            crop_trigger: 1024,
            tiling: Some((256, 32)),
            whole_page: false,
        };
        let out = local_inpaint(&img, &mask, &plan, &core).unwrap();
        assert_eq!(sizes.borrow().as_slice(), &[(400, 300)]);
        assert_eq!(out.get_pixel(110, 110)[0], 0);
        assert_eq!(out.get_pixel(10, 10)[0], 255);
        sizes.borrow_mut().clear();
        plan.strategy = HdStrategy::Crop;
        plan.crop_trigger = 500;
        local_inpaint(&img, &mask, &plan, &core).unwrap();
        assert_eq!(sizes.borrow().as_slice(), &[(72, 52)]);
        sizes.borrow_mut().clear();
        plan.strategy = HdStrategy::Original;
        local_inpaint(&img, &mask, &plan, &core).unwrap();
        // only the tile holding the mask runs, at full tile size
        assert_eq!(sizes.borrow().as_slice(), &[(256, 256)]);
        sizes.borrow_mut().clear();
        plan.whole_page = true;
        local_inpaint(&img, &mask, &plan, &core).unwrap();
        assert_eq!(sizes.borrow().as_slice(), &[(800, 600)]);
    }

    #[test]
    fn components_are_boxed_separately() {
        let mut m = GrayImage::new(20, 20);
        m.put_pixel(1, 1, Luma([255]));
        m.put_pixel(2, 2, Luma([255]));
        m.put_pixel(15, 15, Luma([255]));
        let mut c = mask_components(&m);
        c.sort();
        assert_eq!(c, vec![(1, 1, 2, 2), (15, 15, 1, 1)]);
    }
}
