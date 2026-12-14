//! Typesetting: draws translated text back onto a cleaned manga page.
//!
//! Follows the Rendering settings of Glossarion's manga translator tab (font, size mode, color,
//! shadow, background, wrapping, caps lock) and `manga_settings.font_sizing.*` / `rendering.*`.

use crate::manga_settings::MangaSettings;
use ab_glyph::{point, Font, FontArc, PxScale, ScaleFont};
use image::{Rgb, RgbImage};
use std::path::{Path, PathBuf};

/// Where the user's own fonts go (`<data dir>/fonts`).
pub fn custom_fonts_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("fonts")
}

fn is_font_file(p: &Path) -> bool {
    p.extension()
        .and_then(|s| s.to_str())
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "ttf" | "otf" | "ttc"))
        .unwrap_or(false)
}

/// Candidate font files, in order: the font chosen in settings, the user's `fonts` folder, then the
/// usual system fonts of the platform.
pub fn font_candidates(settings: &MangaSettings, data_dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let chosen = settings.font_path.trim();
    if !chosen.is_empty() {
        out.push(PathBuf::from(chosen));
    }
    if let Ok(rd) = std::fs::read_dir(custom_fonts_dir(data_dir)) {
        let mut found: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| is_font_file(p)).collect();
        found.sort();
        out.extend(found);
    }
    let system: &[&str] = if cfg!(target_os = "windows") {
        &[
            "C:/Windows/Fonts/comic.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/malgun.ttf",
            "C:/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/meiryo.ttc",
        ]
    } else if cfg!(target_os = "macos") {
        &[
            "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ]
    } else {
        &[
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
        ]
    };
    out.extend(system.iter().map(PathBuf::from));
    out
}

/// The first candidate font that loads.
pub fn load_font(settings: &MangaSettings, data_dir: &Path) -> Option<FontArc> {
    for path in font_candidates(settings, data_dir) {
        if let Ok(bytes) = std::fs::read(&path) {
            if let Ok(font) = FontArc::try_from_vec(bytes) {
                return Some(font);
            }
        }
    }
    None
}

/// Width in pixels of `text` on one line at `size`.
pub fn measure(font: &FontArc, size: f32, text: &str) -> f32 {
    let scaled = font.as_scaled(PxScale::from(size));
    let mut w = 0.0f32;
    let mut prev = None;
    for ch in text.chars() {
        let id = scaled.glyph_id(ch);
        if let Some(p) = prev {
            w += scaled.kern(p, id);
        }
        w += scaled.h_advance(id);
        prev = Some(id);
    }
    w
}

/// Greedy word wrap to `max_w`. A word wider than a line is broken between characters when `break_long`
/// is set (always for text without spaces, such as CJK), else it stays on its own line.
pub fn wrap_text<F: Fn(&str) -> f32>(text: &str, max_w: f32, width_of: F, break_long: bool) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for paragraph in text.split('\n') {
        let words: Vec<&str> = paragraph.split_whitespace().collect();
        if words.is_empty() {
            lines.push(String::new());
            continue;
        }
        // Text with no spaces at all (CJK): wrap per character.
        let spaceless = words.len() == 1 && paragraph.chars().count() > 1;
        let mut current = String::new();
        let mut push_word = |word: &str, current: &mut String, lines: &mut Vec<String>| {
            let candidate = if current.is_empty() {
                word.to_string()
            } else {
                format!("{current} {word}")
            };
            if width_of(&candidate) <= max_w || current.is_empty() && !(break_long || spaceless) {
                *current = candidate;
                return;
            }
            if !current.is_empty() {
                lines.push(std::mem::take(current));
            }
            if width_of(word) <= max_w || !(break_long || spaceless) {
                *current = word.to_string();
                return;
            }
            // break the long word between characters
            let mut piece = String::new();
            for ch in word.chars() {
                let mut next = piece.clone();
                next.push(ch);
                if !piece.is_empty() && width_of(&next) > max_w {
                    lines.push(std::mem::take(&mut piece));
                }
                piece.push(ch);
            }
            *current = piece;
        };
        for word in words {
            push_word(word, &mut current, &mut lines);
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }
    lines
}

#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub lines: Vec<String>,
    pub size: f32,
    pub width: f32,
    pub height: f32,
    pub line_height: f32,
}

fn layout_at<F: Fn(&str, f32) -> f32>(text: &str, size: f32, box_w: f32, s: &MangaSettings, width_of: &F, break_long: bool) -> Layout {
    let lines = wrap_text(text, box_w, |t| width_of(t, size), break_long);
    let line_height = size * s.line_spacing;
    let width = lines.iter().map(|l| width_of(l, size)).fold(0.0f32, f32::max);
    Layout {
        height: line_height * lines.len() as f32,
        width,
        lines,
        size,
        line_height,
    }
}

/// Pick the font size and the line breaks for `text` inside a `box_w` x `box_h` area.
pub fn fit_layout<F: Fn(&str, f32) -> f32>(text: &str, box_w: f32, box_h: f32, s: &MangaSettings, width_of: F) -> Layout {
    let text = if s.force_caps { text.to_uppercase() } else { text.to_string() };
    let mult = s.font_size_multiplier;
    let explicit = if s.fixed_font_size > 0 { s.fixed_font_size } else { s.font_size };
    // Fixed size: the user's size (times the multiplier), no search.
    if s.font_size_mode == "fixed" && explicit > 0 {
        let size = (explicit as f32 * mult).max(4.0);
        return layout_at(&text, size, box_w, s, &width_of, !s.strict_wrapping);
    }
    let min = s.auto_min_size as f32;
    let mut max = (s.max_font_size.max(s.auto_min_size) as f32) * mult;
    if s.bubble_size_factor {
        max = max.min((box_h / 2.0).max(min));
    }
    max = max.max(min);
    let max_lines = s.max_lines as usize;
    let fits = |size: f32| -> Option<Layout> {
        let l = layout_at(&text, size, box_w, s, &width_of, false);
        let widest_ok = l.width <= box_w * 1.001;
        let lines_ok = l.lines.len() <= max_lines;
        (widest_ok && lines_ok && l.height <= box_h).then_some(l)
    };
    // Largest size that fits (binary search on whole pixels).
    let (mut lo, mut hi) = (min.floor() as i32, max.ceil() as i32);
    let mut best: Option<Layout> = None;
    while lo <= hi {
        let mid = (lo + hi) / 2;
        if let Some(l) = fits(mid as f32) {
            best = Some(l);
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    let mut layout = match best {
        Some(l) => l,
        // Nothing fits: smallest size, long words broken so the text stays inside the width.
        None => layout_at(&text, min, box_w, s, &width_of, true),
    };
    let scale = match s.font_algorithm.as_str() {
        "conservative" => 0.85,
        _ if !s.prefer_larger => 0.9,
        _ => 1.0,
    };
    if scale < 1.0 {
        let size = (layout.size * scale).max(min);
        layout = layout_at(&text, size, box_w, s, &width_of, !s.strict_wrapping);
    }
    layout
}

fn blend(img: &mut RgbImage, x: i32, y: i32, color: [u8; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 || alpha <= 0.0 {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let p = img.get_pixel_mut(x as u32, y as u32);
    for c in 0..3 {
        p[c] = (p[c] as f32 * (1.0 - a) + color[c] as f32 * a).round() as u8;
    }
}

/// Draw one line of text with its left edge at `x` and its baseline at `baseline`.
fn draw_line(img: &mut RgbImage, font: &FontArc, size: f32, text: &str, x: f32, baseline: f32, color: [u8; 3], alpha: f32) {
    let scaled = font.as_scaled(PxScale::from(size));
    let mut caret = x;
    let mut prev = None;
    for ch in text.chars() {
        let id = scaled.glyph_id(ch);
        if let Some(p) = prev {
            caret += scaled.kern(p, id);
        }
        let glyph = id.with_scale_and_position(PxScale::from(size), point(caret, baseline));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| {
                blend(img, bounds.min.x as i32 + gx as i32, bounds.min.y as i32 + gy as i32, color, cov * alpha);
            });
        }
        caret += scaled.h_advance(id);
        prev = Some(id);
    }
}

/// Fill an ellipse (`circle` style) or a rectangle with white at `alpha`.
pub fn fill_background(img: &mut RgbImage, rect: (i32, i32, i32, i32), style: &str, alpha: f32, shrink: f32) {
    let (x, y, w, h) = rect;
    let (cx, cy) = (x as f32 + w as f32 / 2.0, y as f32 + h as f32 / 2.0);
    let (rx, ry) = (w as f32 / 2.0 * shrink, h as f32 / 2.0 * shrink);
    if rx < 1.0 || ry < 1.0 {
        return;
    }
    let ellipse = style == "circle";
    for py in (cy - ry).floor() as i32..=(cy + ry).ceil() as i32 {
        for px in (cx - rx).floor() as i32..=(cx + rx).ceil() as i32 {
            if ellipse {
                let dx = (px as f32 - cx) / rx;
                let dy = (py as f32 - cy) / ry;
                if dx * dx + dy * dy > 1.0 {
                    continue;
                }
            }
            blend(img, px, py, [255, 255, 255], alpha);
        }
    }
}

/// Draw `layout` centered in `rect` = (x, y, w, h): optional background, shadow, then the text.
pub fn draw_layout(img: &mut RgbImage, font: &FontArc, layout: &Layout, rect: (i32, i32, i32, i32), s: &MangaSettings, is_free_text: bool) {
    let (x, y, w, h) = rect;
    let scaled = font.as_scaled(PxScale::from(layout.size));
    let ascent = scaled.ascent();
    let top = y as f32 + (h as f32 - layout.height) / 2.0;
    let draw_bg = s.bg_opacity > 0 && (!s.free_text_only_bg_opacity || is_free_text);
    if draw_bg {
        fill_background(img, rect, &s.bg_style, s.bg_opacity as f32 / 255.0, s.bg_reduction.min(1.0));
    }
    for (i, line) in layout.lines.iter().enumerate() {
        let lw = measure(font, layout.size, line);
        let lx = x as f32 + (w as f32 - lw) / 2.0;
        // center the glyph box inside the line height
        let baseline = top + i as f32 * layout.line_height + (layout.line_height - (ascent - scaled.descent())) / 2.0 + ascent;
        if s.shadow_enabled {
            let (dx, dy) = (s.shadow_offset_x as f32, s.shadow_offset_y as f32);
            if s.shadow_blur == 0 {
                draw_line(img, font, layout.size, line, lx + dx, baseline + dy, s.shadow_color, 1.0);
            } else {
                // soft shadow: several faint copies spread over the blur radius
                let r = s.shadow_blur as f32;
                for (ox, oy) in [(-r, 0.0), (r, 0.0), (0.0, -r), (0.0, r), (0.0, 0.0)] {
                    draw_line(img, font, layout.size, line, lx + dx + ox / 2.0, baseline + dy + oy / 2.0, s.shadow_color, 0.35);
                }
            }
        }
        draw_line(img, font, layout.size, line, lx, baseline, s.text_color, 1.0);
    }
}

/// Mean color of the page inside a rect, used to pick contrasting text where the user kept the default.
pub fn mean_luma(img: &RgbImage, rect: (i32, i32, i32, i32)) -> f32 {
    let (x, y, w, h) = rect;
    let mut sum = 0.0f64;
    let mut n = 0u64;
    for py in y.max(0)..(y + h).min(img.height() as i32) {
        for px in x.max(0)..(x + w).min(img.width() as i32) {
            let Rgb([r, g, b]) = *img.get_pixel(px as u32, py as u32);
            sum += 0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64;
            n += 1;
        }
    }
    if n == 0 {
        255.0
    } else {
        (sum / n as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::config::ConfigStore;
    use glossarion_core::db::Db;

    fn settings() -> MangaSettings {
        let db = Db::open_in_memory().expect("in-memory db");
        MangaSettings::load(&ConfigStore::new(db))
    }

    // 10 px per character, whatever the size
    fn mono(t: &str, size: f32) -> f32 {
        t.chars().count() as f32 * size * 0.5
    }

    #[test]
    fn wraps_words_greedily() {
        let lines = wrap_text("one two three four", 90.0, |t| t.chars().count() as f32 * 10.0, false);
        assert_eq!(lines, vec!["one two", "three", "four"]);
    }

    #[test]
    fn breaks_spaceless_text_by_character() {
        let lines = wrap_text("こんにちはこんにちは", 50.0, |t| t.chars().count() as f32 * 10.0, false);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines.concat(), "こんにちはこんにちは");
    }

    #[test]
    fn long_words_stay_whole_when_not_breaking() {
        let lines = wrap_text("a supercalifragilistic b", 60.0, |t| t.chars().count() as f32 * 10.0, false);
        assert_eq!(lines, vec!["a", "supercalifragilistic", "b"]);
        let broken = wrap_text("a supercalifragilistic b", 60.0, |t| t.chars().count() as f32 * 10.0, true);
        assert!(broken.iter().all(|l| l.chars().count() <= 6));
    }

    #[test]
    fn fit_picks_the_largest_size_that_fits() {
        let mut s = settings();
        s.font_size_mode = "auto".into();
        s.font_size = 0;
        s.fixed_font_size = 0;
        s.force_caps = false;
        s.bubble_size_factor = false;
        s.max_font_size = 40;
        s.auto_min_size = 8;
        s.font_size_multiplier = 1.0;
        let layout = fit_layout("hello world friends", 100.0, 60.0, &s, mono);
        assert!(layout.size >= 8.0 && layout.size <= 40.0);
        assert!(layout.height <= 60.0 + 0.01);
        assert!(layout.width <= 100.0 + 0.01);
        // one pixel bigger would not fit
        let bigger = layout_at("hello world friends", layout.size + 1.0, 100.0, &s, &mono, false);
        assert!(bigger.height > 60.0 || bigger.width > 100.0 || bigger.size > 40.0);
    }

    #[test]
    fn fixed_size_mode_uses_the_chosen_size() {
        let mut s = settings();
        s.font_size_mode = "fixed".into();
        s.fixed_font_size = 0;
        s.font_size = 20;
        s.font_size_multiplier = 1.5;
        s.force_caps = true;
        let layout = fit_layout("hi", 500.0, 500.0, &s, mono);
        assert_eq!(layout.size, 30.0);
        assert_eq!(layout.lines, vec!["HI"]);
    }

    #[test]
    fn draws_and_blends_pixels() {
        let mut img = RgbImage::from_pixel(10, 10, Rgb([255, 255, 255]));
        blend(&mut img, 2, 2, [0, 0, 0], 0.5);
        assert_eq!(img.get_pixel(2, 2).0, [128, 128, 128]);
        blend(&mut img, -1, 2, [0, 0, 0], 1.0);
        fill_background(&mut img, (0, 0, 10, 10), "box", 1.0, 1.0);
        assert_eq!(img.get_pixel(5, 5).0, [255, 255, 255]);
    }
}
