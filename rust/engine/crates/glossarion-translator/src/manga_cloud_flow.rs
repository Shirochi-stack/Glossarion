//! How PySide6's `MangaTranslator.detect_text_regions` reads a page with a cloud OCR provider
//! (Google Cloud Vision, Azure Computer Vision, Azure Document Intelligence), and the line grouping it
//! does afterwards:
//!
//! - RT-DETR guided Google: every detected block is read on its own, `ocr.rtdetr_max_concurrency`
//!   requests at a time.
//! - RT-DETR guided Azure: the whole page is read once, its lines are matched to the detected blocks
//!   (`match_ocr_to_rtdetr_blocks`); blocks left empty are read again on a crop when
//!   `ocr.enable_fallback_ocr` is on, else dropped.
//! - ROI locality (`ocr.roi_locality_enabled`, with bubble detection and OCR batching): every detected
//!   bubble is read as its own crop (Preprocessing enhancements applied), without RT-DETR guidance.
//! - Otherwise the whole (preprocessed) page is read, words / lines under `ocr.cloud_ocr_confidence`
//!   are dropped, and the lines are grouped: into the detected bubbles when bubble detection is on, else
//!   by proximity (`_merge_nearby_regions`, Azure with `merge_nearby_threshold *
//!   ocr.azure_merge_multiplier` after `_pregroup_azure_lines`).

use crate::manga_cloud::OcrLine;
use crate::manga_settings::MangaSettings;
use crate::manga_vision::Detection;

/// Which reading path a cloud OCR page takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudOcrPlan {
    /// Google, one request per detected block.
    GuidedRegions { concurrency: usize },
    /// Azure / Document Intelligence: the whole page, lines matched to the detected blocks.
    GuidedFullPage,
    /// One request per detected bubble crop.
    RoiLocality { concurrency: usize },
    /// The whole page, lines grouped afterwards.
    FullPage,
}

/// The path PySide6 takes for this provider and these settings. `blocks` is the number of detected
/// blocks (`None` without a detector).
pub fn cloud_ocr_plan(s: &MangaSettings, provider: &str, blocks: Option<usize>) -> CloudOcrPlan {
    let Some(n) = blocks.filter(|_| s.bubble_detection_enabled) else {
        return CloudOcrPlan::FullPage;
    };
    if s.use_rtdetr_for_ocr_regions && n > 0 {
        return if provider == "google" {
            CloudOcrPlan::GuidedRegions { concurrency: s.rtdetr_max_concurrency.min(n).max(1) }
        } else {
            CloudOcrPlan::GuidedFullPage
        };
    }
    // ROI locality: bubble detection on, OCR batching on (or a batch size above one); Azure also
    // needs RT-DETR regions turned on, which the guided path above already took
    if s.roi_locality_enabled && (s.ocr_batch_enabled || s.ocr_batch_size > 1) && n > 0 && provider == "google" {
        return CloudOcrPlan::RoiLocality { concurrency: s.ocr_max_concurrency.max(1) };
    }
    CloudOcrPlan::FullPage
}

type Rect = (f32, f32, f32, f32);

fn det_rect(d: &Detection) -> Rect {
    (d.x1, d.y1, d.width(), d.height())
}

fn line_rect(l: &OcrLine) -> Rect {
    (l.x, l.y, l.w, l.h)
}

/// `does_rectangle_fit`: `small` lies inside `big`.
fn fits(big: Rect, small: Rect) -> bool {
    big.0 <= small.0 && big.1 <= small.1 && big.0 + big.2 >= small.0 + small.2 && big.1 + big.3 >= small.1 + small.3
}

/// `is_mostly_contained`: at least `threshold` of `small`'s area lies inside `big`.
fn mostly_contained(big: Rect, small: Rect, threshold: f32) -> bool {
    let ix = (big.0 + big.2).min(small.0 + small.2) - big.0.max(small.0);
    let iy = (big.1 + big.3).min(small.1 + small.3) - big.1.max(small.1);
    if ix <= 0.0 || iy <= 0.0 {
        return false;
    }
    let area = small.2 * small.3;
    area > 0.0 && ix * iy / area >= threshold
}

/// The source language PySide6 reads from the first language hint (default `ja`).
pub fn source_lang(s: &MangaSettings) -> String {
    s.language_hints.first().cloned().unwrap_or_else(|| "ja".into())
}

/// `match_ocr_to_rtdetr_blocks`: for every block, the lines that fit in it or are at least 30% inside
/// it, in reading order (by line center: top to bottom, then right to left for ja / ar / he), joined
/// without spaces for ja / zh / ko.
pub fn match_lines_to_blocks(lines: &[OcrLine], blocks: &[Detection], lang: &str) -> Vec<String> {
    let rtl = matches!(lang, "ja" | "ar" | "he");
    let sep = if matches!(lang, "ja" | "zh" | "ko") { "" } else { " " };
    blocks
        .iter()
        .map(|b| {
            let br = det_rect(b);
            let mut matched: Vec<&OcrLine> = lines
                .iter()
                .filter(|l| fits(br, line_rect(l)) || mostly_contained(br, line_rect(l), 0.3))
                .collect();
            matched.sort_by(|a, b| {
                let ka = (a.y + a.h / 2.0, if rtl { -(a.x + a.w / 2.0) } else { a.x + a.w / 2.0 });
                let kb = (b.y + b.h / 2.0, if rtl { -(b.x + b.w / 2.0) } else { b.x + b.w / 2.0 });
                ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
            });
            matched.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(sep)
        })
        .collect()
}

/// The crop `_fallback_ocr` re-reads for an empty block: 20% padding (at least 50 px), clamped to
/// the page.
pub fn fallback_crop(d: &Detection, page_w: u32, page_h: u32) -> (u32, u32, u32, u32) {
    let pad_x = (d.width() * 0.2).max(50.0);
    let pad_y = (d.height() * 0.2).max(50.0);
    let x0 = (d.x1 - pad_x).max(0.0) as u32;
    let y0 = (d.y1 - pad_y).max(0.0) as u32;
    let x1 = ((d.x2 + pad_x) as u32).min(page_w);
    let y1 = ((d.y2 + pad_y) as u32).min(page_h);
    (x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0))
}

fn gaps(a: Rect, b: Rect) -> (f32, f32) {
    let hg = if a.0 + a.2 < b.0 {
        b.0 - (a.0 + a.2)
    } else if b.0 + b.2 < a.0 {
        a.0 - (b.0 + b.2)
    } else {
        0.0
    };
    let vg = if a.1 + a.3 < b.1 {
        b.1 - (a.1 + a.3)
    } else if b.1 + b.3 < a.1 {
        a.1 - (b.1 + b.3)
    } else {
        0.0
    };
    (hg, vg)
}

/// `_regions_are_nearby`.
fn nearby(a: Rect, b: Rect, t: f32) -> bool {
    let (hg, vg) = gaps(a, b);
    let hcd = ((a.0 + a.2 / 2.0) - (b.0 + b.2 / 2.0)).abs();
    let avg_w = (a.2 + b.2) / 2.0;
    if hg <= t && vg <= t {
        return true;
    }
    if hcd < avg_w * 0.8 && vg <= t * 1.5 {
        return true;
    }
    if (hg <= t * 0.5 && vg <= t * 1.5) || (vg <= t * 0.5 && hg <= t * 1.5) {
        return true;
    }
    (a.1 - b.1).abs() < 10.0 && hg <= t * 3.0
}

/// `_likely_different_bubbles`.
fn likely_different_bubbles(a: Rect, b: Rect) -> bool {
    let (hg, vg) = gaps(a, b);
    let hcd = ((a.0 + a.2 / 2.0) - (b.0 + b.2 / 2.0)).abs();
    let avg_w = (a.2 + b.2) / 2.0;
    let avg_h = (a.3 + b.3) / 2.0;
    if hg < 15.0 && vg < 15.0 {
        return false;
    }
    let v_overlap = (a.1 + a.3).min(b.1 + b.3) - a.1.max(b.1);
    let min_h = a.3.min(b.3);
    if hg > 40.0 && v_overlap < min_h * 0.8 {
        return true;
    }
    if hcd < avg_w * 0.35 {
        let ratio = if a.2.min(b.2) > 0.0 { a.2.max(b.2) / a.2.min(b.2) } else { 999.0 };
        if ratio < 2.0 && vg < avg_h * 1.5 {
            return false;
        }
    }
    if hg > 50.0 && v_overlap > min_h * 0.5 {
        return true;
    }
    if vg > 15.0 {
        let h_overlap = (a.0 + a.2).min(b.0 + b.2) - a.0.max(b.0);
        if h_overlap > a.2.min(b.2) * 0.5 {
            return true;
        }
    }
    if hg > 20.0 && vg > 20.0 {
        return true;
    }
    hg > avg_w * 0.6 || vg > avg_h * 0.6
}

/// `_estimate_font_size_for_region`.
fn estimated_font_size(l: &OcrLine, s: &MangaSettings) -> u32 {
    let max = s.max_font_size.max(1);
    let n = l.text.trim().chars().count();
    if n == 0 {
        return max / 2;
    }
    let per_char = l.w * l.h / n as f32;
    let f = if per_char > 800.0 {
        0.8
    } else if per_char > 400.0 {
        0.6
    } else if per_char > 200.0 {
        0.4
    } else if per_char > 100.0 {
        0.3
    } else {
        0.2
    };
    ((max as f32 * f) as u32).clamp(s.auto_min_size.min(max), max)
}

/// `_regions_should_merge`.
fn should_merge(r1: &OcrLine, r2: &OcrLine, t: f32, from_azure: bool, s: &MangaSettings) -> bool {
    let (a, b) = (line_rect(r1), line_rect(r2));
    if !nearby(a, b, t) {
        return false;
    }
    let hcd = ((a.0 + a.2 / 2.0) - (b.0 + b.2 / 2.0)).abs();
    let vcd = ((a.1 + a.3 / 2.0) - (b.1 + b.3 / 2.0)).abs();
    let avg_w = (a.2 + b.2) / 2.0;
    let avg_h = (a.3 + b.3) / 2.0;
    if from_azure && avg_h < 50.0 && hcd < avg_w * 0.7 {
        return true;
    }
    if a.2 * a.3 < 500.0 || b.2 * b.3 < 500.0 {
        return true;
    }
    let (hg, vg) = gaps(a, b);
    let horizontal = hg > vg || hcd < avg_w * 0.5;
    let vertical = vg > hg || vcd < avg_h * 0.5;
    let ox = ((a.0 + a.2).min(b.0 + b.2) - a.0.max(b.0)).max(0.0);
    let oy = ((a.1 + a.3).min(b.1 + b.3) - a.1.max(b.1)).max(0.0);
    if ox > 0.0 && oy > 0.0 {
        return true;
    }
    if hg < 10.0 && vg < 10.0 {
        return true;
    }
    if !(hg < 12.0 && vg < 12.0) && likely_different_bubbles(a, b) {
        return false;
    }
    if horizontal && vcd < avg_h * 0.4 && hg <= t && vg <= t * 0.5 {
        return true;
    }
    if vertical && hcd < avg_w * 0.4 && vg <= t && hg <= t * 0.5 {
        return true;
    }
    if hcd < avg_w * 0.5 && vg <= t {
        return true;
    }
    if horizontal {
        if vcd > avg_h * 0.6 {
            return false;
        }
    } else if vertical && hcd > avg_w * 0.6 {
        return false;
    }
    let (f1, f2) = (estimated_font_size(r1, s), estimated_font_size(r2, s));
    if f1.max(f2) as f32 / f1.min(f2).max(1) as f32 > 2.0 {
        return false;
    }
    let mw = (a.0 + a.2).max(b.0 + b.2) - a.0.min(b.0);
    let mh = (a.1 + a.3).max(b.1 + b.3) - a.1.min(b.1);
    if mw * mh > (a.2 * a.3 + b.2 * b.3) * 2.5 {
        return false;
    }
    hg <= t && vg <= t
}

fn union(lines: &[&OcrLine]) -> Rect {
    let x0 = lines.iter().map(|l| l.x).fold(f32::MAX, f32::min);
    let y0 = lines.iter().map(|l| l.y).fold(f32::MAX, f32::min);
    let x1 = lines.iter().map(|l| l.x + l.w).fold(f32::MIN, f32::max);
    let y1 = lines.iter().map(|l| l.y + l.h).fold(f32::MIN, f32::max);
    (x0, y0, x1 - x0, y1 - y0)
}

/// `_merge_nearby_regions`: largest first, each region takes the unused regions inside it, around it,
/// or that `_regions_should_merge` with it (always tested against the original region).
pub fn merge_nearby(lines: &[OcrLine], threshold: f32, from_azure: bool, s: &MangaSettings) -> Vec<OcrLine> {
    if lines.len() <= 1 {
        return lines.to_vec();
    }
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by(|&a, &b| (lines[b].w * lines[b].h).partial_cmp(&(lines[a].w * lines[a].h)).unwrap_or(std::cmp::Ordering::Equal));
    let mut used = vec![false; lines.len()];
    let mut out = Vec::new();
    for &i in &order {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut text = lines[i].text.clone();
        let mut members: Vec<&OcrLine> = vec![&lines[i]];
        let mut outer = line_rect(&lines[i]);
        for j in 0..lines.len() {
            if used[j] {
                continue;
            }
            let r2 = line_rect(&lines[j]);
            let take = fits(outer, r2) || fits(r2, outer) || should_merge(&lines[i], &lines[j], threshold, from_azure, s);
            if take {
                if fits(r2, outer) {
                    outer = r2;
                }
                text.push(' ');
                text.push_str(&lines[j].text);
                members.push(&lines[j]);
                used[j] = true;
            }
        }
        let (x, y, w, h) = union(&members);
        out.push(OcrLine { text, x, y, w, h, confidence: lines[i].confidence });
    }
    out
}

/// `_pregroup_azure_lines`: top-to-bottom runs of lines that follow each other closely (gap under half
/// a line) and are centered on each other become one block.
pub fn pregroup_azure_lines(lines: &[OcrLine]) -> Vec<OcrLine> {
    if lines.len() <= 1 {
        return lines.to_vec();
    }
    let mut sorted = lines.to_vec();
    sorted.sort_by(|a, b| (a.y, a.x).partial_cmp(&(b.y, b.x)).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::new();
    let mut i = 0;
    while i < sorted.len() {
        let mut group = vec![&sorted[i]];
        let mut bbox = line_rect(&sorted[i]);
        let mut j = i + 1;
        while j < sorted.len() {
            let (x1, y1, w1, h1) = bbox;
            let l = &sorted[j];
            let vgap = if l.y > y1 + h1 { l.y - (y1 + h1) } else { 0.0 };
            let off = ((x1 + w1 / 2.0) - (l.x + l.w / 2.0)).abs();
            if vgap < h1 * 0.5 && off < (w1 + l.w) / 2.0 * 0.5 {
                group.push(l);
                bbox = union(&group);
                j += 1;
            } else {
                break;
            }
        }
        if group.len() > 1 {
            let text = group.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" ");
            out.push(OcrLine { text, x: bbox.0, y: bbox.1, w: bbox.2, h: bbox.3, confidence: 0.95 });
        } else {
            out.push(sorted[i].clone());
        }
        i = if j > i + 1 { j } else { i + 1 };
    }
    out
}

/// Full-page lines grouped into the detected bubbles (a line belongs to the block holding its center),
/// in the order of `match_ocr_to_rtdetr_blocks`; lines outside every block are merged by proximity and
/// kept as free text.
pub fn group_lines_into_blocks(lines: &[OcrLine], blocks: &[Detection], lang: &str, threshold: f32, s: &MangaSettings) -> Vec<(Detection, String)> {
    let mut out = Vec::new();
    let mut taken = vec![false; lines.len()];
    for b in blocks {
        let mut inside = Vec::new();
        for (i, l) in lines.iter().enumerate() {
            let (cx, cy) = (l.x + l.w / 2.0, l.y + l.h / 2.0);
            if !taken[i] && cx >= b.x1 && cx <= b.x2 && cy >= b.y1 && cy <= b.y2 {
                taken[i] = true;
                inside.push(l.clone());
            }
        }
        if inside.is_empty() {
            continue;
        }
        let text = match_lines_to_blocks(&inside, std::slice::from_ref(b), lang).remove(0);
        let class_id = if b.class_id == 0 { 1 } else { b.class_id };
        out.push((Detection { class_id, ..*b }, text));
    }
    let rest: Vec<OcrLine> = lines.iter().zip(&taken).filter(|(_, t)| !**t).map(|(l, _)| l.clone()).collect();
    for l in merge_nearby(&rest, threshold, false, s) {
        out.push((line_detection(&l, 2), l.text));
    }
    out
}

/// A text line as a region of class `class_id`, its confidence as the score.
pub fn line_detection(l: &OcrLine, class_id: u8) -> Detection {
    Detection { class_id, score: l.confidence, x1: l.x, y1: l.y, x2: l.x + l.w, y2: l.y + l.h }
}

/// Lines of a preprocessed (downscaled) page back in page pixels.
pub fn scale_lines(lines: &mut [OcrLine], scale: f32) {
    if (scale - 1.0).abs() < f32::EPSILON {
        return;
    }
    for l in lines {
        l.x *= scale;
        l.y *= scale;
        l.w *= scale;
        l.h *= scale;
    }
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

    fn line(text: &str, x: f32, y: f32, w: f32, h: f32) -> OcrLine {
        OcrLine { text: text.into(), x, y, w, h, confidence: 0.95 }
    }

    fn block(x1: f32, y1: f32, x2: f32, y2: f32) -> Detection {
        Detection { class_id: 1, score: 0.9, x1, y1, x2, y2 }
    }

    #[test]
    fn plan_follows_guidance_locality_and_concurrency() {
        let s = settings(&[]);
        assert_eq!(cloud_ocr_plan(&s, "google", Some(30)), CloudOcrPlan::GuidedRegions { concurrency: 12 });
        assert_eq!(cloud_ocr_plan(&s, "google", Some(3)), CloudOcrPlan::GuidedRegions { concurrency: 3 });
        assert_eq!(cloud_ocr_plan(&s, "azure", Some(3)), CloudOcrPlan::GuidedFullPage);
        assert_eq!(cloud_ocr_plan(&s, "google", None), CloudOcrPlan::FullPage);
        let s = settings(&[
            ("manga_settings.ocr.use_rtdetr_for_ocr_regions", serde_json::json!(false)),
            ("manga_settings.ocr.roi_locality_enabled", serde_json::json!(true)),
            ("manga_settings.ocr.rtdetr_max_concurrency", serde_json::json!(4)),
        ]);
        assert_eq!(cloud_ocr_plan(&s, "google", Some(5)), CloudOcrPlan::RoiLocality { concurrency: 2 });
        assert_eq!(cloud_ocr_plan(&s, "azure", Some(5)), CloudOcrPlan::FullPage);
    }

    #[test]
    fn lines_match_blocks_in_reading_order() {
        let lines = vec![
            line("B", 10.0, 10.0, 10.0, 40.0),
            line("A", 30.0, 10.0, 10.0, 40.0),
            line("C", 300.0, 300.0, 20.0, 20.0),
        ];
        let blocks = vec![block(0.0, 0.0, 60.0, 60.0), block(500.0, 500.0, 600.0, 600.0)];
        assert_eq!(match_lines_to_blocks(&lines, &blocks, "ja"), vec!["AB".to_string(), String::new()]);
        assert_eq!(match_lines_to_blocks(&lines, &blocks, "en"), vec!["B A".to_string(), String::new()]);
    }

    #[test]
    fn nearby_lines_merge_and_far_ones_do_not() {
        let s = settings(&[]);
        let lines = vec![
            line("one", 100.0, 100.0, 120.0, 30.0),
            line("two", 105.0, 135.0, 110.0, 30.0),
            line("far", 700.0, 700.0, 120.0, 30.0),
        ];
        let merged = merge_nearby(&lines, 20.0, false, &s);
        assert_eq!(merged.len(), 2);
        assert!(merged.iter().any(|m| m.text == "one two" && m.h == 65.0));
        let grouped = pregroup_azure_lines(&lines);
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[0].text, "one two");
    }

    #[test]
    fn full_page_lines_group_into_bubbles() {
        let s = settings(&[]);
        let lines = vec![line("x", 10.0, 10.0, 20.0, 20.0), line("y", 400.0, 400.0, 20.0, 20.0)];
        let got = group_lines_into_blocks(&lines, &[block(0.0, 0.0, 100.0, 100.0)], "ja", 20.0, &s);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].1, "x");
        assert_eq!(got[1].0.class_id, 2);
    }

    #[test]
    fn fallback_crop_pads_at_least_fifty_pixels() {
        assert_eq!(fallback_crop(&block(100.0, 100.0, 150.0, 150.0), 1000, 1000), (50, 50, 150, 150));
        assert_eq!(fallback_crop(&block(0.0, 0.0, 500.0, 50.0), 400, 1000), (0, 0, 400, 100));
    }
}
