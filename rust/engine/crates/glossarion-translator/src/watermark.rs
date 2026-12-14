//! Advanced Watermark Removal (`advanced_watermark_removal`): the OpenCV steps of
//! `preprocess_image_for_watermarks` in `src/image_translator.py`, without OpenCV.
//!
//! 1. `_detect_watermark_pattern` / `_remove_periodic_watermark`: peaks of the log FFT magnitude
//!    above mean + 2 std (the 20x20 centre excluded) are notched out of every channel when there are
//!    more than 10 of them;
//! 2. `_adaptive_histogram_equalization`: CLAHE (clip 3.0, 8x8 tiles) on the L channel of Lab;
//! 3. `_bilateral_filter`: d = 9, sigmaColor = sigmaSpace = 75;
//! 4. `_enhance_text_regions`: Sobel gradient, 5x5 close, Otsu threshold, two 5x5 dilations, and
//!    the pixels in that mask brightened by 20%.
//!
//! Steps 2-4 need a 3-channel image in OpenCV; on an RGBA image they fail there and Python keeps
//! the image as it was, so only step 1 runs on transparent images here too.

use image::{DynamicImage, GrayImage, RgbImage};
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;

/// Python's `WATERMARK_PATTERN_THRESHOLD` default.
const PATTERN_THRESHOLD: usize = 10;
/// Python's `WATERMARK_CLAHE_LIMIT` default.
const CLAHE_LIMIT: f32 = 3.0;

pub fn advanced_watermark_removal(img: &DynamicImage) -> DynamicImage {
    if img.color().has_alpha() {
        let mut rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let gray = rgb_gray_from(w, h, |x, y| {
            let p = rgba.get_pixel(x, y);
            [p[0], p[1], p[2]]
        });
        if let Some(mask) = detect_pattern(&gray) {
            for c in 0..4 {
                let chan: Vec<u8> = rgba.pixels().map(|p| p[c]).collect();
                let out = notch(&chan, w as usize, h as usize, &mask);
                for (p, v) in rgba.pixels_mut().zip(out) {
                    p[c] = v;
                }
            }
        }
        return DynamicImage::ImageRgba8(rgba);
    }
    let mut rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let gray = rgb_gray_from(w, h, |x, y| rgb.get_pixel(x, y).0);
    if let Some(mask) = detect_pattern(&gray) {
        for c in 0..3 {
            let chan: Vec<u8> = rgb.pixels().map(|p| p[c]).collect();
            let out = notch(&chan, w as usize, h as usize, &mask);
            for (p, v) in rgb.pixels_mut().zip(out) {
                p[c] = v;
            }
        }
    }
    let rgb = clahe_lab(&rgb, CLAHE_LIMIT);
    let rgb = bilateral(&rgb, 9, 75.0, 75.0);
    DynamicImage::ImageRgb8(enhance_text_regions(&rgb))
}

/// OpenCV's RGB2GRAY (0.299 R + 0.587 G + 0.114 B, rounded).
fn rgb_gray_from(w: u32, h: u32, px: impl Fn(u32, u32) -> [u8; 3]) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        let p = px(x, y);
        image::Luma([((p[0] as u32 * 4899 + p[1] as u32 * 9617 + p[2] as u32 * 1868 + 8192) >> 14) as u8])
    })
}

// ------------------------------------------------------------------------------------------ FFT

/// 2-D FFT in place (rows, then columns).
fn fft2(data: &mut [Complex32], w: usize, h: usize, inverse: bool) {
    let mut planner = FftPlanner::<f32>::new();
    let row = if inverse { planner.plan_fft_inverse(w) } else { planner.plan_fft_forward(w) };
    for r in data.chunks_mut(w) {
        row.process(r);
    }
    let col = if inverse { planner.plan_fft_inverse(h) } else { planner.plan_fft_forward(h) };
    let mut buf = vec![Complex32::new(0.0, 0.0); h];
    for x in 0..w {
        for y in 0..h {
            buf[y] = data[y * w + x];
        }
        col.process(&mut buf);
        for y in 0..h {
            data[y * w + x] = buf[y];
        }
    }
    if inverse {
        let n = (w * h) as f32;
        for v in data.iter_mut() {
            *v /= n;
        }
    }
}

/// `fftshift` position of the unshifted index `(x, y)`.
fn shifted(x: usize, y: usize, w: usize, h: usize) -> (usize, usize) {
    ((x + w / 2) % w, (y + h / 2) % h)
}

/// The notch mask in unshifted FFT order, when the image has a repeating pattern.
fn detect_pattern(gray: &GrayImage) -> Option<Vec<bool>> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    if w == 0 || h == 0 {
        return None;
    }
    let mut data: Vec<Complex32> = gray.as_raw().iter().map(|v| Complex32::new(*v as f32, 0.0)).collect();
    fft2(&mut data, w, h, false);
    let mag: Vec<f64> = data.iter().map(|c| ((c.norm() as f64) + 1.0).ln()).collect();
    let n = mag.len() as f64;
    let mean = mag.iter().sum::<f64>() / n;
    let std = (mag.iter().map(|m| (m - mean) * (m - mean)).sum::<f64>() / n).sqrt();
    let threshold = mean + 2.0 * std;
    let (cx, cy) = (w / 2, h / 2);
    let mut mask = vec![false; w * h];
    let mut peaks = 0usize;
    for y in 0..h {
        for x in 0..w {
            if mag[y * w + x] <= threshold {
                continue;
            }
            let (sx, sy) = shifted(x, y, w, h);
            // numpy's [cy-10:cy+10, cx-10:cx+10] (a negative start wraps to an empty slice)
            let in_y = cy >= 10 && sy >= cy - 10 && sy < cy + 10;
            let in_x = cx >= 10 && sx >= cx - 10 && sx < cx + 10;
            if in_y && in_x {
                continue;
            }
            mask[y * w + x] = true;
            peaks += 1;
        }
    }
    (peaks > PATTERN_THRESHOLD).then_some(mask)
}

fn notch(chan: &[u8], w: usize, h: usize, mask: &[bool]) -> Vec<u8> {
    let mut data: Vec<Complex32> = chan.iter().map(|v| Complex32::new(*v as f32, 0.0)).collect();
    fft2(&mut data, w, h, false);
    for (v, m) in data.iter_mut().zip(mask) {
        if *m {
            *v = Complex32::new(0.0, 0.0);
        }
    }
    fft2(&mut data, w, h, true);
    // numpy clip then astype(uint8): truncation
    data.iter().map(|c| c.re.clamp(0.0, 255.0) as u8).collect()
}

// ------------------------------------------------------------------------------------- Lab CLAHE

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(v: f32) -> f32 {
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

const XN: f32 = 0.950456;
const ZN: f32 = 1.088754;

fn lab_f(t: f32) -> f32 {
    if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 }
}

fn lab_finv(t: f32) -> f32 {
    if t > 0.206893 { t * t * t } else { (t - 16.0 / 116.0) / 7.787 }
}

/// OpenCV's 8-bit RGB2Lab: L scaled to 0..255, a and b offset by 128.
fn rgb_to_lab8(p: [u8; 3]) -> [f32; 3] {
    let r = srgb_to_linear(p[0] as f32 / 255.0);
    let g = srgb_to_linear(p[1] as f32 / 255.0);
    let b = srgb_to_linear(p[2] as f32 / 255.0);
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / XN;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / ZN;
    let l = if y > 0.008856 { 116.0 * y.cbrt() - 16.0 } else { 903.3 * y };
    let a = 500.0 * (lab_f(x) - lab_f(y)) + 128.0;
    let bb = 200.0 * (lab_f(y) - lab_f(z)) + 128.0;
    [l * 255.0 / 100.0, a, bb]
}

fn lab8_to_rgb(l8: f32, a8: f32, b8: f32) -> [u8; 3] {
    let l = l8 * 100.0 / 255.0;
    let a = a8 - 128.0;
    let b = b8 - 128.0;
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    let y = if l > 8.0 { fy * fy * fy } else { l / 903.3 };
    let x = lab_finv(fx) * XN;
    let z = lab_finv(fz) * ZN;
    let r = 3.240479 * x - 1.53715 * y - 0.498535 * z;
    let g = -0.969256 * x + 1.875991 * y + 0.041556 * z;
    let bl = 0.055648 * x - 0.204043 * y + 1.057311 * z;
    let to8 = |v: f32| (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round().clamp(0.0, 255.0) as u8;
    [to8(r), to8(g), to8(bl)]
}

/// BORDER_REFLECT_101 index.
fn reflect101(i: i64, n: i64) -> usize {
    if n == 1 {
        return 0;
    }
    let mut i = i;
    while i < 0 || i >= n {
        if i < 0 {
            i = -i;
        }
        if i >= n {
            i = 2 * (n - 1) - i;
        }
    }
    i as usize
}

/// OpenCV's CLAHE on an 8-bit plane (8x8 tiles, the plane padded to whole tiles by reflection).
pub fn clahe(plane: &[u8], w: usize, h: usize, clip: f32) -> Vec<u8> {
    const TILES: usize = 8;
    if w == 0 || h == 0 {
        return plane.to_vec();
    }
    let tw = w.div_ceil(TILES);
    let th = h.div_ceil(TILES);
    let at = |x: usize, y: usize| plane[reflect101(y as i64, h as i64) * w + reflect101(x as i64, w as i64)];
    let area = (tw * th) as f32;
    let clip_limit = if clip > 0.0 { ((clip * area / 256.0) as usize).max(1) } else { usize::MAX };
    let lut_scale = 255.0 / area;
    let mut luts = vec![[0u8; 256]; TILES * TILES];
    for ty in 0..TILES {
        for tx in 0..TILES {
            let mut hist = [0usize; 256];
            for y in ty * th..(ty + 1) * th {
                for x in tx * tw..(tx + 1) * tw {
                    hist[at(x, y) as usize] += 1;
                }
            }
            if clip_limit != usize::MAX {
                let mut clipped = 0usize;
                for v in hist.iter_mut() {
                    if *v > clip_limit {
                        clipped += *v - clip_limit;
                        *v = clip_limit;
                    }
                }
                let redist = clipped / 256;
                let mut residual = clipped - redist * 256;
                for v in hist.iter_mut() {
                    *v += redist;
                }
                if residual > 0 {
                    let step = (256 / residual).max(1);
                    let mut i = 0;
                    while i < 256 && residual > 0 {
                        hist[i] += 1;
                        residual -= 1;
                        i += step;
                    }
                }
            }
            let lut = &mut luts[ty * TILES + tx];
            let mut sum = 0usize;
            for i in 0..256 {
                sum += hist[i];
                lut[i] = ((sum as f32 * lut_scale).round()).clamp(0.0, 255.0) as u8;
            }
        }
    }
    let mut out = vec![0u8; w * h];
    let inv_tw = 1.0 / tw as f32;
    let inv_th = 1.0 / th as f32;
    for y in 0..h {
        let tyf = y as f32 * inv_th - 0.5;
        let ty1 = tyf.floor() as i64;
        let ty2 = ty1 + 1;
        let ya = tyf - ty1 as f32;
        let ty1 = ty1.max(0) as usize;
        let ty2 = (ty2 as usize).min(TILES - 1);
        for x in 0..w {
            let txf = x as f32 * inv_tw - 0.5;
            let tx1 = txf.floor() as i64;
            let tx2 = tx1 + 1;
            let xa = txf - tx1 as f32;
            let tx1 = tx1.max(0) as usize;
            let tx2 = (tx2 as usize).min(TILES - 1);
            let v = plane[y * w + x] as usize;
            let l = |ty: usize, tx: usize| luts[ty * TILES + tx][v] as f32;
            let top = l(ty1, tx1) * (1.0 - xa) + l(ty1, tx2) * xa;
            let bot = l(ty2, tx1) * (1.0 - xa) + l(ty2, tx2) * xa;
            out[y * w + x] = (top * (1.0 - ya) + bot * ya).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn clahe_lab(rgb: &RgbImage, clip: f32) -> RgbImage {
    let (w, h) = rgb.dimensions();
    let lab: Vec<[f32; 3]> = rgb.pixels().map(|p| rgb_to_lab8(p.0)).collect();
    let l: Vec<u8> = lab.iter().map(|v| v[0].round().clamp(0.0, 255.0) as u8).collect();
    let l2 = clahe(&l, w as usize, h as usize, clip);
    let mut out = RgbImage::new(w, h);
    for (i, p) in out.pixels_mut().enumerate() {
        let a = lab[i][1].round().clamp(0.0, 255.0);
        let b = lab[i][2].round().clamp(0.0, 255.0);
        p.0 = lab8_to_rgb(l2[i] as f32, a, b);
    }
    out
}

// -------------------------------------------------------------------------------------- bilateral

/// `cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace)` on a 3-channel image.
pub fn bilateral(rgb: &RgbImage, d: i64, sigma_color: f32, sigma_space: f32) -> RgbImage {
    let (w, h) = rgb.dimensions();
    let radius = d / 2;
    let gauss_color = -0.5 / (sigma_color * sigma_color);
    let gauss_space = -0.5 / (sigma_space * sigma_space);
    let mut offsets = Vec::new();
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let r = ((dx * dx + dy * dy) as f32).sqrt();
            if r > radius as f32 {
                continue;
            }
            offsets.push((dx, dy, (r * r * gauss_space).exp()));
        }
    }
    let color_w: Vec<f32> = (0..256 * 3).map(|i| ((i * i) as f32 * gauss_color).exp()).collect();
    let mut out = RgbImage::new(w, h);
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let c = rgb.get_pixel(x as u32, y as u32);
            let mut sum = [0f32; 3];
            let mut wsum = 0f32;
            for (dx, dy, sw) in &offsets {
                let nx = reflect101(x + dx, w as i64) as u32;
                let ny = reflect101(y + dy, h as i64) as u32;
                let p = rgb.get_pixel(nx, ny);
                let diff = (p[0] as i32 - c[0] as i32).unsigned_abs()
                    + (p[1] as i32 - c[1] as i32).unsigned_abs()
                    + (p[2] as i32 - c[2] as i32).unsigned_abs();
                let wt = sw * color_w[diff as usize];
                for k in 0..3 {
                    sum[k] += p[k] as f32 * wt;
                }
                wsum += wt;
            }
            let o = out.get_pixel_mut(x as u32, y as u32);
            for k in 0..3 {
                o[k] = (sum[k] / wsum).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------- text regions

fn morph(plane: &[u8], w: usize, h: usize, dilate: bool) -> Vec<u8> {
    // 5x5 rectangle, border values never win (OpenCV's default morphology border)
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = if dilate { 0u8 } else { 255u8 };
            for yy in y.saturating_sub(2)..(y + 3).min(h) {
                for xx in x.saturating_sub(2)..(x + 3).min(w) {
                    let p = plane[yy * w + xx];
                    v = if dilate { v.max(p) } else { v.min(p) };
                }
            }
            out[y * w + x] = v;
        }
    }
    out
}

/// Otsu threshold of an 8-bit plane.
pub fn otsu(plane: &[u8]) -> u8 {
    let mut hist = [0f64; 256];
    for v in plane {
        hist[*v as usize] += 1.0;
    }
    let n = plane.len().max(1) as f64;
    let mu: f64 = hist.iter().enumerate().map(|(i, c)| i as f64 * c).sum::<f64>() / n;
    let (mut q1, mut mu1, mut best, mut best_t) = (0f64, 0f64, -1f64, 0u8);
    for i in 0..256 {
        let p = hist[i] / n;
        let q_new = q1 + p;
        if q_new > 0.0 && q_new < 1.0 {
            mu1 = (mu1 * q1 + i as f64 * p) / q_new;
            let mu2 = (mu - q_new * mu1) / (1.0 - q_new);
            let s = q_new * (1.0 - q_new) * (mu1 - mu2) * (mu1 - mu2);
            if s > best {
                best = s;
                best_t = i as u8;
            }
        } else if q_new > 0.0 {
            mu1 = (mu1 * q1 + i as f64 * p) / q_new;
        }
        q1 = q_new;
    }
    best_t
}

fn enhance_text_regions(rgb: &RgbImage) -> RgbImage {
    let (w, h) = rgb.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    let gray = rgb_gray_from(w, h, |x, y| rgb.get_pixel(x, y).0);
    let g = |x: i64, y: i64| gray.as_raw()[reflect101(y, h as i64) * wu + reflect101(x, w as i64)] as f64;
    let mut mag = vec![0f64; wu * hu];
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let gx = (g(x + 1, y - 1) + 2.0 * g(x + 1, y) + g(x + 1, y + 1))
                - (g(x - 1, y - 1) + 2.0 * g(x - 1, y) + g(x - 1, y + 1));
            let gy = (g(x - 1, y + 1) + 2.0 * g(x, y + 1) + g(x + 1, y + 1))
                - (g(x - 1, y - 1) + 2.0 * g(x, y - 1) + g(x + 1, y - 1));
            mag[y as usize * wu + x as usize] = (gx * gx + gy * gy).sqrt();
        }
    }
    let max = mag.iter().cloned().fold(0.0, f64::max);
    if max <= 0.0 {
        // numpy divides by zero here and the step fails: Python keeps the image
        return rgb.clone();
    }
    let grad: Vec<u8> = mag.iter().map(|m| (m / max * 255.0) as u8).collect();
    let closed = morph(&morph(&grad, wu, hu, true), wu, hu, false);
    let t = otsu(&closed);
    let mut mask: Vec<u8> = closed.iter().map(|v| if *v > t { 255 } else { 0 }).collect();
    mask = morph(&morph(&mask, wu, hu, true), wu, hu, true);
    let mut out = rgb.clone();
    for (p, m) in out.pixels_mut().zip(mask) {
        if m == 255 {
            for k in 0..3 {
                p[k] = (p[k] as f32 * 1.2).clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, Rgba, RgbaImage};

    #[test]
    fn lab_round_trip_is_close() {
        for p in [[0u8, 0, 0], [255, 255, 255], [200, 30, 90], [12, 140, 220]] {
            let lab = rgb_to_lab8(p);
            let back = lab8_to_rgb(lab[0], lab[1], lab[2]);
            for k in 0..3 {
                assert!((back[k] as i32 - p[k] as i32).abs() <= 2, "{p:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn clahe_spreads_a_narrow_histogram() {
        let w = 64;
        let plane: Vec<u8> = (0..w * w).map(|i| 100 + (i % 20) as u8).collect();
        let out = clahe(&plane, w, w, 3.0);
        let (lo, hi) = (out.iter().min().unwrap(), out.iter().max().unwrap());
        assert!(hi - lo > 19);
    }

    #[test]
    fn otsu_splits_two_levels() {
        let plane: Vec<u8> = (0..100).map(|i| if i < 50 { 20 } else { 200 }).collect();
        let t = otsu(&plane);
        assert!((20..200).contains(&t));
    }

    #[test]
    fn bilateral_keeps_flat_areas_and_edges() {
        let img = RgbImage::from_fn(20, 20, |x, _| if x < 10 { Rgb([0, 0, 0]) } else { Rgb([255, 255, 255]) });
        let out = bilateral(&img, 9, 75.0, 75.0);
        assert_eq!(out.get_pixel(2, 2)[0], 0);
        assert_eq!(out.get_pixel(17, 2)[0], 255);
        assert!(out.get_pixel(9, 5)[0] < 40);
    }

    #[test]
    fn periodic_pattern_is_found_and_damped() {
        // a page with a faint repeating grid watermark
        let img = RgbImage::from_fn(64, 64, |x, y| {
            let v = if x % 8 < 2 || y % 8 < 2 { 200 } else { 240 };
            Rgb([v, v, v])
        });
        let gray = rgb_gray_from(64, 64, |x, y| img.get_pixel(x, y).0);
        assert!(detect_pattern(&gray).is_some());
        let out = advanced_watermark_removal(&DynamicImage::ImageRgb8(img.clone()));
        assert_ne!(out.to_rgb8(), img);
        // transparent images only go through the FFT step and keep their alpha channel
        let rgba = RgbaImage::from_fn(32, 32, |x, _| Rgba([10, 10, 10, (x * 8) as u8]));
        let out = advanced_watermark_removal(&DynamicImage::ImageRgba8(rgba));
        assert!(out.color().has_alpha());
    }
}
