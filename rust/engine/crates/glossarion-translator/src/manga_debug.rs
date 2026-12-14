//! Manga Settings > Advanced > Save intermediate images: the files PySide6 writes under
//! `<output folder>/debug` (`_save_debug_image`, `_save_intermediate_image` and the mask dump of
//! `process_image`). The pictures are the same; OpenCV's text labels are left out.

use anyhow::Result;
use image::{GrayImage, Rgb, RgbImage};
use std::path::{Path, PathBuf};

/// One region as the debug pictures show it: `(x, y, w, h)`, OCR confidence and text.
pub struct DebugRegion<'a> {
    pub rect: (u32, u32, u32, u32),
    pub confidence: f32,
    pub text: &'a str,
}

pub fn debug_dir(out_dir: &Path) -> PathBuf {
    out_dir.join("debug")
}

fn stem(page: &Path) -> String {
    page.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "page".into())
}

fn save(img: &RgbImage, path: &Path) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    img.save_with_format(path, image::ImageFormat::Png)?;
    Ok(())
}

/// Green above 0.95, orange above 0.8, else red (`_save_debug_image`).
pub fn confidence_color(c: f32) -> Rgb<u8> {
    if c > 0.95 {
        Rgb([0, 255, 0])
    } else if c > 0.8 {
        Rgb([255, 165, 0])
    } else {
        Rgb([255, 0, 0])
    }
}

/// `cv2.rectangle` outline of thickness `t`.
pub fn draw_rect(img: &mut RgbImage, rect: (u32, u32, u32, u32), color: Rgb<u8>, t: u32) {
    let (w, h) = img.dimensions();
    let (x, y, rw, rh) = rect;
    let (x2, y2) = ((x + rw).min(w.saturating_sub(1)), (y + rh).min(h.saturating_sub(1)));
    for py in y..=y2 {
        for px in x..=x2 {
            let edge = px < x + t || px + t > x2 || py < y + t || py + t > y2;
            if edge && px < w && py < h {
                img.put_pixel(px, py, color);
            }
        }
    }
}

/// `cv2.COLORMAP_JET` for one 0..=255 value.
fn jet(v: u8) -> Rgb<u8> {
    let x = v as f32 / 255.0;
    let c = |o: f32| ((1.5 - (4.0 * x - o).abs()).clamp(0.0, 1.0) * 255.0) as u8;
    Rgb([c(3.0), c(2.0), c(1.0)])
}

/// `<page>_debug_regions.png`: boxes colored by confidence and the dark stats panel;
/// `<page>_mask_regions.png`: the text mask; `<page>_confidence_heatmap.png`; `regions/region_NNN_<text>.png`
/// for the first 10 regions.
pub fn save_region_images(page: &Path, out_dir: &Path, img: &RgbImage, regions: &[DebugRegion], mask: &GrayImage) -> Result<Vec<PathBuf>> {
    let dir = debug_dir(out_dir);
    let base = stem(page);
    let mut written = Vec::new();
    let (w, h) = img.dimensions();

    let mut overlay = img.clone();
    for r in regions {
        draw_rect(&mut overlay, r.rect, confidence_color(r.confidence), 2);
    }
    // stats panel: (10, 10)-(300, 90) black at 70%
    for py in 10..=90u32.min(h.saturating_sub(1)) {
        for px in 10..=300u32.min(w.saturating_sub(1)) {
            let p = overlay.get_pixel_mut(px, py);
            for c in 0..3 {
                p[c] = (p[c] as f32 * 0.3) as u8;
            }
        }
    }
    let p = dir.join(format!("{base}_debug_regions.png"));
    save(&overlay, &p)?;
    written.push(p);

    let mask_rgb = RgbImage::from_fn(w, h, |x, y| {
        let v = mask.get_pixel(x, y)[0];
        Rgb([v, v, v])
    });
    let p = dir.join(format!("{base}_mask_regions.png"));
    save(&mask_rgb, &p)?;
    written.push(p);

    let mut heat = GrayImage::new(w, h);
    for r in regions {
        let v = (r.confidence.clamp(0.0, 1.0) * 255.0) as u8;
        let (x, y, rw, rh) = r.rect;
        for py in y..(y + rh).min(h) {
            for px in x..(x + rw).min(w) {
                heat.put_pixel(px, py, image::Luma([v]));
            }
        }
    }
    let heatmap = RgbImage::from_fn(w, h, |x, y| {
        let a = img.get_pixel(x, y);
        let b = jet(heat.get_pixel(x, y)[0]);
        Rgb([
            (a[0] as f32 * 0.7 + b[0] as f32 * 0.3 + 0.5) as u8,
            (a[1] as f32 * 0.7 + b[1] as f32 * 0.3 + 0.5) as u8,
            (a[2] as f32 * 0.7 + b[2] as f32 * 0.3 + 0.5) as u8,
        ])
    });
    let p = dir.join(format!("{base}_confidence_heatmap.png"));
    save(&heatmap, &p)?;
    written.push(p);

    for (i, r) in regions.iter().take(10).enumerate() {
        let pad = 10;
        let (x, y, rw, rh) = r.rect;
        let x1 = x.saturating_sub(pad);
        let y1 = y.saturating_sub(pad);
        let x2 = (x + rw + pad).min(w);
        let y2 = (y + rh + pad).min(h);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        let mut crop = image::imageops::crop_imm(img, x1, y1, x2 - x1, y2 - y1).to_image();
        draw_rect(&mut crop, (x - x1, y - y1, rw, rh), Rgb([0, 255, 0]), 2);
        let safe: String = r.text.chars().take(20).collect::<String>().replace(['/', '\\'], "_").trim().to_string();
        let safe: String = safe.chars().filter(|c| !matches!(c, ':' | '*' | '?' | '"' | '<' | '>' | '|') && !c.is_control()).collect();
        let p = dir.join("regions").join(format!("region_{i:03}_{safe}.png"));
        save(&crop, &p)?;
        written.push(p);
    }
    Ok(written)
}

/// `<page>_<stage>.png` (`_save_intermediate_image`): `original`, `inpainted`.
pub fn save_stage(page: &Path, out_dir: &Path, img: &RgbImage, stage: &str) -> Result<PathBuf> {
    let p = debug_dir(out_dir).join(format!("{}_{stage}.png", stem(page)));
    save(img, &p)?;
    Ok(p)
}

/// `<page>_mask.png` and `<page>_mask_overlay.png` (masked pixels red); returns the mask coverage in %.
pub fn save_mask(page: &Path, out_dir: &Path, img: &RgbImage, mask: &GrayImage) -> Result<f32> {
    let dir = debug_dir(out_dir);
    let base = stem(page);
    let (w, h) = mask.dimensions();
    let gray = RgbImage::from_fn(w, h, |x, y| {
        let v = mask.get_pixel(x, y)[0];
        Rgb([v, v, v])
    });
    save(&gray, &dir.join(format!("{base}_mask.png")))?;
    let mut viz = img.clone();
    let mut on = 0u64;
    for (x, y, m) in mask.enumerate_pixels() {
        if m[0] > 0 && x < viz.width() && y < viz.height() {
            viz.put_pixel(x, y, Rgb([255, 0, 0]));
            on += 1;
        }
    }
    save(&viz, &dir.join(format!("{base}_mask_overlay.png")))?;
    Ok(on as f32 * 100.0 / (w as u64 * h as u64).max(1) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_the_pyside6_debug_files() {
        let tmp = tempfile::tempdir().unwrap();
        let img = RgbImage::from_pixel(400, 200, Rgb([255, 255, 255]));
        let mut mask = GrayImage::new(400, 200);
        mask.put_pixel(30, 110, image::Luma([255]));
        let regions = [DebugRegion { rect: (20, 100, 40, 30), confidence: 0.9, text: "a/b" }];
        let page = Path::new("p01.jpg");
        let files = save_region_images(page, tmp.path(), &img, &regions, &mask).unwrap();
        let names: Vec<String> = files
            .iter()
            .map(|p| p.strip_prefix(tmp.path()).unwrap().to_string_lossy().replace('\\', "/"))
            .collect();
        assert_eq!(
            names,
            vec![
                "debug/p01_debug_regions.png",
                "debug/p01_mask_regions.png",
                "debug/p01_confidence_heatmap.png",
                "debug/regions/region_000_a_b.png",
            ]
        );
        let overlay = image::open(&files[0]).unwrap().to_rgb8();
        assert_eq!(*overlay.get_pixel(20, 110), confidence_color(0.9));
        let pct = save_mask(page, tmp.path(), &img, &mask).unwrap();
        assert!(pct > 0.0 && pct < 1.0);
        assert!(tmp.path().join("debug/p01_mask_overlay.png").is_file());
        save_stage(page, tmp.path(), &img, "original").unwrap();
        assert!(tmp.path().join("debug/p01_original.png").is_file());
    }
}
