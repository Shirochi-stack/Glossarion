//! DocTR (`manga_ocr_provider` `doctr`) on ONNX Runtime: PySide6's `DocTROCRProvider` runs
//! `doctr.models.ocr_predictor(pretrained=True)` (FAST base detector, CRNN VGG16-BN reader) on
//! PyTorch; Glossarion Rust runs the same models' OnnxTR exports (`doctr_onnx` in the catalog)
//! with doctr 1.0's pre- and post-processing ported here.
//!
//! PySide6 reads each RT-DETR region with it and keeps the first word DocTR returns
//! (`result[0]` of the provider's word list: the first word of the first line), so
//! [`DocTr::recognize`] returns that word.

use anyhow::{anyhow, Result};
use image::{imageops::FilterType, RgbImage};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;
use std::sync::Mutex;

/// The detector's input size (`fast_base` cfg `input_shape` (3, 1024, 1024)).
const DET_SIZE: u32 = 1024;
const DET_MEAN: [f32; 3] = [0.798, 0.785, 0.772];
const DET_STD: [f32; 3] = [0.264, 0.2749, 0.287];
/// `FASTPostProcessor`: `bin_thresh` / `box_thresh` 0.1, `unclip_ratio` 1.0.
const BIN_THRESH: f32 = 0.1;
const BOX_THRESH: f64 = 0.1;
/// The reader's input (`crnn_vgg16_bn` cfg `input_shape` (3, 32, 128)).
const RECO_H: u32 = 32;
const RECO_W: u32 = 128;
const RECO_MEAN: [f32; 3] = [0.694, 0.695, 0.693];
const RECO_STD: [f32; 3] = [0.299, 0.296, 0.301];
/// `RecognitionPredictor`: crops wider than 8:1 are read in 6:1 pieces overlapping by half.
const CRITICAL_AR: f64 = 8.0;
const TARGET_AR: f64 = 6.0;
const SPLIT_OVERLAP: f64 = 0.5;
/// `DocumentBuilder.paragraph_break`.
const PARAGRAPH_BREAK: f64 = 0.035;

/// `VOCABS["french"]`, the vocabulary of `crnn_vgg16_bn` (the CTC blank is the index after it).
pub const VOCAB: &str = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\u{b0}\u{a3}\u{20ac}\u{a5}\u{a2}\u{e3f}\u{e0}\u{e2}\u{e9}\u{e8}\u{ea}\u{eb}\u{ee}\u{ef}\u{f4}\u{f9}\u{fb}\u{fc}\u{e7}\u{c0}\u{c2}\u{c9}\u{c8}\u{ca}\u{cb}\u{ce}\u{cf}\u{d4}\u{d9}\u{db}\u{dc}\u{c7}";

/// `Resize` with `preserve_aspect_ratio`: the size an image of `w` x `h` is scaled to inside
/// `out_w` x `out_h` (before padding).
fn keep_ratio_size(w: u32, h: u32, out_w: u32, out_h: u32) -> (u32, u32) {
    let target = out_h as f64 / out_w as f64;
    let actual = h as f64 / w.max(1) as f64;
    if target == actual {
        (out_w, out_h)
    } else if actual > target {
        (((out_h as f64 / actual) as u32).max(1), out_h)
    } else {
        (out_w, ((out_w as f64 * actual) as u32).max(1))
    }
}

/// NCHW input: `img` scaled into `out_w` x `out_h` keeping its ratio (bilinear, antialiased, on the
/// 8-bit image as torchvision does), placed at `(left, top)` on zeros, then `/ 255` and normalized
/// (the padding too).
fn normalized_input(img: &RgbImage, out_w: u32, out_h: u32, symmetric_pad: bool, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let (nw, nh) = keep_ratio_size(w, h, out_w, out_h);
    let resized = if (nw, nh) == (w, h) { img.clone() } else { image::imageops::resize(img, nw, nh, FilterType::Triangle) };
    let (left, top) = if symmetric_pad { ((out_w - nw).div_ceil(2), (out_h - nh).div_ceil(2)) } else { (0, 0) };
    let plane = (out_w * out_h) as usize;
    let mut data = vec![0f32; plane * 3];
    for c in 0..3 {
        let pad = (0.0 - mean[c]) / std[c];
        data[c * plane..(c + 1) * plane].fill(pad);
    }
    for (x, y, p) in resized.enumerate_pixels() {
        let i = ((y + top) * out_w + x + left) as usize;
        for c in 0..3 {
            data[c * plane + i] = (p[c] as f32 / 255.0 - mean[c]) / std[c];
        }
    }
    data
}

/// The FAST probability map: `sigmoid(max_pool2d(logits, 3, stride 1, padding 1))`, what the PyTorch
/// model returns as `out_map` (the OnnxTR export returns the raw logits).
fn fast_prob_map(logits: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut m = f32::NEG_INFINITY;
            for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    m = m.max(logits[yy * w + xx]);
                }
            }
            out[y * w + x] = 1.0 / (1.0 + (-m).exp());
        }
    }
    out
}

/// `cv2.morphologyEx(bitmap, MORPH_OPEN, ones(3, 3))`: erosion then dilation (pixels outside the
/// map do not count).
fn open_3x3(bitmap: &[bool], w: usize, h: usize) -> Vec<bool> {
    let pass = |src: &[bool], erode: bool| -> Vec<bool> {
        let mut out = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut v = erode;
                for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        if erode {
                            v &= src[yy * w + xx];
                        } else {
                            v |= src[yy * w + xx];
                        }
                    }
                }
                out[y * w + x] = v;
            }
        }
        out
    };
    pass(&pass(bitmap, true), false)
}

/// `FASTPostProcessor` on straight pages: `[xmin, ymin, xmax, ymax, score]` relative to the map.
/// Each outer contour of the opened `prob >= 0.1` map (here: an 8-connected component, in OpenCV's
/// bottom-up contour order) at least 2 pixels across, scored by the mean probability of its
/// bounding rectangle (plus one row and column, as `box_score` slices it), kept from 0.1, and grown
/// by `area / perimeter` on every side (the round pyclipper offset of a rectangle).
fn fast_boxes(prob: &[f32], w: usize, h: usize) -> Vec<[f64; 5]> {
    if w == 0 || h == 0 || prob.len() < w * h {
        return Vec::new();
    }
    let bitmap: Vec<bool> = prob[..w * h].iter().map(|&p| p >= BIN_THRESH).collect();
    let bitmap = open_3x3(&bitmap, w, h);
    let mut comps = crate::manga_ocr_local::connected_components(&bitmap, w, h);
    comps.reverse();
    let mut out = Vec::new();
    for c in comps {
        if c.x1 - c.x0 < 2 || c.y1 - c.y0 < 2 {
            continue;
        }
        let (bw, bh) = ((c.x1 - c.x0 + 1) as f64, (c.y1 - c.y0 + 1) as f64);
        let (xmax, ymax) = ((c.x1 + 1).min(w - 1), (c.y1 + 1).min(h - 1));
        let mut sum = 0f64;
        for y in c.y0..=ymax {
            for x in c.x0..=xmax {
                sum += prob[y * w + x] as f64;
            }
        }
        let score = sum / ((xmax - c.x0 + 1) * (ymax - c.y0 + 1)) as f64;
        if score < BOX_THRESH {
            continue;
        }
        let d = bw * bh / (2.0 * (bw + bh));
        let (x0, y0) = (c.x0 as f64, c.y0 as f64);
        let ex0 = (x0 - d).round();
        let ey0 = (y0 - d).round();
        let ex1 = (x0 + bw + d).round() + 1.0;
        let ey1 = (y0 + bh + d).round() + 1.0;
        let (fw, fh) = (w as f64, h as f64);
        out.push([
            (ex0 / fw).clamp(0.0, 1.0),
            (ey0 / fh).clamp(0.0, 1.0),
            (ex1 / fw).clamp(0.0, 1.0),
            (ey1 / fh).clamp(0.0, 1.0),
            score.clamp(0.0, 1.0),
        ]);
    }
    out
}

/// `_remove_padding` (aspect ratio kept, symmetric padding, straight boxes): map boxes of the padded
/// square back to the page of `w` x `h`.
fn remove_padding(boxes: &mut [[f64; 5]], w: u32, h: u32) {
    let (w, h) = (w as f64, h as f64);
    for b in boxes.iter_mut() {
        if h > w {
            for i in [0, 2] {
                b[i] = ((b[i] - 0.5) * h / w + 0.5).clamp(0.0, 1.0);
            }
        } else if w > h {
            for i in [1, 3] {
                b[i] = ((b[i] - 0.5) * w / h + 0.5).clamp(0.0, 1.0);
            }
        }
    }
}

/// Python's `round` (half to even).
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// `extract_crops`: the pixel rectangles `[x0, y0, x1, y1]` (exclusive ends, clamped to the page) of
/// relative boxes. doctr adds 1 to every coordinate of the third box onward (`_boxes[2:] += 1`).
fn crop_rects(boxes: &[[f64; 5]], w: u32, h: u32) -> Vec<[u32; 4]> {
    boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let extra = if i >= 2 { 1.0 } else { 0.0 };
            let px = |v: f64, size: u32| (round_half_even(v * size as f64) + extra).clamp(0.0, size as f64) as u32;
            [px(b[0], w), px(b[1], h), px(b[2], w), px(b[3], h)]
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// `DocumentBuilder` (`resolve_lines`, no blocks): the index of the first word of the first line.
/// Boxes are ordered by `xmin + 2 * ymax / median height`; the first line takes the following boxes
/// whose y-centre is within half the median height of the line's mean y-centre; its first sub-line
/// starts with the leftmost of them.
fn first_word(boxes: &[[f64; 5]]) -> Option<usize> {
    if boxes.is_empty() {
        return None;
    }
    let y_med = median(boxes.iter().map(|b| b[3] - b[1]).collect());
    let key = |b: &[f64; 5]| b[0] + 2.0 * b[3] / y_med;
    let mut idx: Vec<usize> = (0..boxes.len()).collect();
    idx.sort_by(|&a, &b| key(&boxes[a]).partial_cmp(&key(&boxes[b])).unwrap_or(std::cmp::Ordering::Equal));
    let center = |i: usize| (boxes[i][1] + boxes[i][3]) / 2.0;
    let mut line = vec![idx[0]];
    let mut sum = center(idx[0]);
    for &i in &idx[1..] {
        if (center(i) - sum / line.len() as f64).abs() < y_med / 2.0 {
            line.push(i);
            sum += center(i);
        } else {
            break;
        }
    }
    line.into_iter().min_by(|&a, &b| boxes[a][0].partial_cmp(&boxes[b][0]).unwrap_or(std::cmp::Ordering::Equal))
}

/// `_split_horizontally`: column ranges of the pieces of a crop `w` wide, and the last overlap ratio.
fn split_columns(w: u32, h: u32) -> (Vec<(u32, u32)>, f64) {
    let split = ((h as f64 * TARGET_AR).ceil() as u32).max(1);
    let overlap = (split as f64 * SPLIT_OVERLAP).floor() as u32;
    if w <= split {
        return (vec![(0, w)], 0.0);
    }
    let step = (split - overlap).max(1);
    let mut starts: Vec<u32> = (0..=w - split).step_by(step as usize).collect();
    if starts.last().is_some_and(|&s| s + split < w) {
        starts.push(w - split);
    }
    let last = if starts.len() > 1 { (starts[starts.len() - 2] + split) as f64 - starts[starts.len() - 1] as f64 } else { 0.0 };
    (starts.iter().map(|&s| (s, s + split)).collect(), last / split as f64)
}

/// `merge_strings`: two overlapping reads joined where they agree best.
fn merge_strings(a: &[char], b: &[char], overlap_ratio: f64) -> Vec<char> {
    let seq_len = a.len().min(b.len());
    if seq_len <= 1 {
        return [a, b].concat();
    }
    let (a_crop, b_crop) = (&a[..a.len() - 1], &b[1..]);
    let max_overlap = a_crop.len().min(b_crop.len());
    let scores: Vec<usize> = (1..=max_overlap)
        .map(|i| a_crop[a_crop.len() - i..].iter().zip(&b_crop[..i]).filter(|(x, y)| x != y).count())
        .collect();
    let zero: Vec<usize> = scores.iter().enumerate().filter(|&(_, s)| *s == 0).map(|(i, _)| i).collect();
    let expected = round_half_even(b.len() as f64 * overlap_ratio) as i64 - 3;
    let join = |i: usize| [a_crop, &b_crop[i + 1..]].concat();
    if zero.len() == 1 {
        return join(zero[0]);
    }
    if zero.len() > 1 {
        let best = *zero.iter().min_by_key(|&&i| (i as i64 - expected).abs()).unwrap_or(&zero[0]);
        return join(best);
    }
    if expected < -1 {
        return [a, b].concat();
    }
    if expected < 0 {
        return [a_crop, b_crop].concat();
    }
    let combined: Vec<i64> = scores.iter().enumerate().map(|(i, &s)| s as i64 + (i as i64 - expected).abs()).collect();
    let best = combined
        .iter()
        .enumerate()
        .min_by_key(|&(i, v)| (*v, i))
        .map(|(i, _)| i)
        .unwrap_or(0);
    join(best)
}

/// `merge_multi_strings`.
fn merge_multi_strings(parts: &[String], overlap_ratio: f64, last_overlap_ratio: f64) -> String {
    let Some(first) = parts.first() else { return String::new() };
    let mut result: Vec<char> = first.chars().collect();
    for (i, p) in parts.iter().enumerate().skip(1) {
        let ratio = if i == parts.len() - 1 { last_overlap_ratio } else { overlap_ratio };
        let b: Vec<char> = p.chars().collect();
        result = merge_strings(&result, &b, ratio);
    }
    result.into_iter().collect()
}

/// `CTCPostProcessor.ctc_best_path` of one `[steps, classes]` logit sequence: argmax per step,
/// repeats collapsed, the blank (index `VOCAB.len()`) dropped.
fn ctc_best_path(logits: &[f32], steps: usize, classes: usize, vocab: &[char]) -> String {
    let mut out = String::new();
    let mut prev = usize::MAX;
    for t in 0..steps {
        let row = &logits[t * classes..(t + 1) * classes];
        let best = row
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc })
            .0;
        if best != prev && best < vocab.len() {
            out.push(vocab[best]);
        }
        prev = best;
    }
    out
}

pub struct DocTr {
    det: Mutex<Session>,
    det_input: String,
    reco: Mutex<Session>,
    reco_input: String,
    vocab: Vec<char>,
}

fn first_input(s: &Session) -> String {
    s.inputs.first().map(|i| i.name.clone()).unwrap_or_else(|| "input".into())
}

impl DocTr {
    pub fn load(det: &Path, reco: &Path) -> Result<Self> {
        let det_session = crate::manga_deps::build_session(det)?;
        let reco_session = crate::manga_deps::build_session(reco)?;
        Ok(Self {
            det_input: first_input(&det_session),
            reco_input: first_input(&reco_session),
            det: Mutex::new(det_session),
            reco: Mutex::new(reco_session),
            vocab: VOCAB.chars().collect(),
        })
    }

    /// Word boxes of the page, relative to it (`[xmin, ymin, xmax, ymax, score]`).
    fn detect(&self, page: &RgbImage) -> Result<Vec<[f64; 5]>> {
        let data = normalized_input(page, DET_SIZE, DET_SIZE, true, DET_MEAN, DET_STD);
        let t = Tensor::from_array((vec![1i64, 3, DET_SIZE as i64, DET_SIZE as i64], data))
            .map_err(|e| anyhow!("DocTR detector input: {e}"))?;
        let key = self.det_input.as_str();
        let (dims, logits): (Vec<i64>, Vec<f32>) = {
            let mut session = self.det.lock().map_err(|_| anyhow!("DocTR detector poisoned"))?;
            let outputs = session.run(ort::inputs![key => t]).map_err(|e| anyhow!("DocTR detector failed: {e}"))?;
            let (shape, d) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("DocTR detector output: {e}"))?;
            (shape.iter().copied().collect(), d.to_vec())
        };
        if dims.len() < 2 {
            return Err(anyhow!("unexpected DocTR detector output shape {dims:?}"));
        }
        let mh = dims[dims.len() - 2].max(0) as usize;
        let mw = dims[dims.len() - 1].max(0) as usize;
        if mh == 0 || mw == 0 || logits.len() < mh * mw {
            return Err(anyhow!("unexpected DocTR detector output shape {dims:?}"));
        }
        let prob = fast_prob_map(&logits[..mh * mw], mw, mh);
        let mut boxes = fast_boxes(&prob, mw, mh);
        remove_padding(&mut boxes, page.width(), page.height());
        Ok(boxes)
    }

    /// The reads of word crops, wide crops read in overlapping pieces and merged back.
    fn read(&self, crop: &RgbImage) -> Result<String> {
        let (w, h) = crop.dimensions();
        let pieces: Vec<RgbImage>;
        let mut last_overlap = 0.0;
        if w as f64 / h.max(1) as f64 > CRITICAL_AR {
            let (cols, last) = split_columns(w, h);
            last_overlap = last;
            pieces = cols
                .iter()
                .filter(|(a, b)| b > a)
                .map(|&(a, b)| image::imageops::crop_imm(crop, a, 0, b - a, h).to_image())
                .collect();
        } else {
            pieces = vec![crop.clone()];
        }
        let n = pieces.len();
        let plane = (3 * RECO_H * RECO_W) as usize;
        let mut data = Vec::with_capacity(plane * n);
        for p in &pieces {
            data.extend(normalized_input(p, RECO_W, RECO_H, false, RECO_MEAN, RECO_STD));
        }
        let t = Tensor::from_array((vec![n as i64, 3, RECO_H as i64, RECO_W as i64], data))
            .map_err(|e| anyhow!("DocTR reader input: {e}"))?;
        let key = self.reco_input.as_str();
        let mut session = self.reco.lock().map_err(|_| anyhow!("DocTR reader poisoned"))?;
        let outputs = session.run(ort::inputs![key => t]).map_err(|e| anyhow!("DocTR reader failed: {e}"))?;
        let (shape, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("DocTR reader output: {e}"))?;
        let dims: Vec<i64> = shape.iter().copied().collect();
        if dims.len() != 3 || dims[0] as usize != n || dims[1] <= 0 || dims[2] <= 0 {
            return Err(anyhow!("unexpected DocTR reader output shape {dims:?}"));
        }
        let (steps, classes) = (dims[1] as usize, dims[2] as usize);
        let reads: Vec<String> = (0..n)
            .map(|i| ctc_best_path(&logits[i * steps * classes..(i + 1) * steps * classes], steps, classes, &self.vocab))
            .collect();
        Ok(if n > 1 { merge_multi_strings(&reads, SPLIT_OVERLAP, last_overlap) } else { reads.into_iter().next().unwrap_or_default() })
    }

    /// The first word DocTR reads in a region crop (what PySide6 keeps of it), empty when none.
    pub fn recognize(&self, crop: &RgbImage) -> Result<String> {
        let (w, h) = crop.dimensions();
        if w == 0 || h == 0 {
            return Ok(String::new());
        }
        let boxes = self.detect(crop)?;
        let rects = crop_rects(&boxes, w, h);
        // zero-sized crops are dropped before the reader and the builder see them
        let kept: Vec<usize> = (0..rects.len()).filter(|&i| rects[i][2] > rects[i][0] && rects[i][3] > rects[i][1]).collect();
        let kept_boxes: Vec<[f64; 5]> = kept.iter().map(|&i| boxes[i]).collect();
        let Some(first) = first_word(&kept_boxes) else { return Ok(String::new()) };
        let r = rects[kept[first]];
        let word = image::imageops::crop_imm(crop, r[0], r[1], r[2] - r[0], r[3] - r[1]).to_image();
        self.read(&word)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_is_doctrs_french_vocabulary() {
        assert_eq!(VOCAB.chars().count(), 126);
        assert!(VOCAB.starts_with("0123456789abc"));
        assert!(VOCAB.ends_with('\u{c7}'));
    }

    #[test]
    fn keep_ratio_size_matches_doctr_resize() {
        assert_eq!(keep_ratio_size(2048, 1024, 1024, 1024), (1024, 512));
        assert_eq!(keep_ratio_size(500, 1000, 1024, 1024), (512, 1024));
        assert_eq!(keep_ratio_size(300, 300, 1024, 1024), (1024, 1024));
        // reader: 32 x 128 target, a 10 x 100 word -> 12 rows would be too wide: 128 wide, 12 high
        assert_eq!(keep_ratio_size(100, 10, 128, 32), (128, 12));
        assert_eq!(keep_ratio_size(40, 40, 128, 32), (32, 32));
    }

    #[test]
    fn symmetric_padding_centres_the_page_and_pads_with_normalized_zero() {
        let img = RgbImage::from_pixel(4, 2, image::Rgb([255, 255, 255]));
        let data = normalized_input(&img, 4, 4, true, [0.5; 3], [0.5; 3]);
        // 4 x 2 fills the width, 2 rows pad: 1 above, 1 below
        assert_eq!(data[0], -1.0);
        assert_eq!(data[4], 1.0);
        assert_eq!(data[12], -1.0);
        let data = normalized_input(&img, 4, 4, false, [0.5; 3], [0.5; 3]);
        assert_eq!(data[0], 1.0);
        assert_eq!(data[8], -1.0);
    }

    #[test]
    fn fast_map_is_max_pooled_then_sigmoid() {
        let logits = vec![0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0];
        let p = fast_prob_map(&logits, 3, 3);
        assert!(p.iter().all(|&v| (v - 1.0 / (1.0 + (-4.0f32).exp())).abs() < 1e-6));
    }

    /// The map from doctr 1.0's FASTPostProcessor fixture (scratch script run against doctr):
    /// three words and a speck the opening removes.
    fn fixture() -> Vec<f32> {
        let (w, h) = (48usize, 32usize);
        let mut p = vec![0f32; w * h];
        let mut fill = |y0: usize, y1: usize, x0: usize, x1: usize, v: f32| {
            for y in y0..y1 {
                for x in x0..x1 {
                    p[y * w + x] = v;
                }
            }
        };
        fill(4, 10, 5, 20, 0.9);
        fill(5, 11, 24, 40, 0.6);
        fill(20, 27, 3, 30, 0.8);
        fill(14, 15, 40, 41, 0.9);
        fill(28, 30, 40, 46, 0.05);
        p
    }

    #[test]
    fn fast_boxes_match_doctr() {
        let boxes = fast_boxes(&fixture(), 48, 32);
        let want = [
            [0.0, 0.53125, 0.7083333333, 0.96875, 0.6750000715],
            [0.4583333333, 0.09375, 0.8958333333, 0.4375, 0.4840335548],
            [0.0625, 0.0625, 0.4791666667, 0.40625, 0.7232142091],
        ];
        assert_eq!(boxes.len(), 3);
        for (b, w) in boxes.iter().zip(want) {
            for i in 0..5 {
                assert!((b[i] - w[i]).abs() < 1e-6, "{b:?} != {w:?}");
            }
        }
        // the first line holds the two upper words; its first word is the leftmost
        assert_eq!(first_word(&boxes), Some(2));
        // extract_crops shapes (rows, columns) doctr gives: (14, 34), (11, 21), (11, 20)
        let rects = crop_rects(&boxes, 48, 32);
        let sizes: Vec<(u32, u32)> = rects.iter().map(|r| (r[3] - r[1], r[2] - r[0])).collect();
        assert_eq!(sizes, vec![(14, 34), (11, 21), (11, 20)]);
    }

    #[test]
    fn padding_is_removed_from_the_long_side() {
        let mut b = [[0.25, 0.25, 0.75, 0.75, 1.0]];
        remove_padding(&mut b, 100, 50);
        assert_eq!(b[0][0], 0.25);
        assert_eq!(b[0][1], 0.0);
        assert_eq!(b[0][3], 1.0);
    }

    #[test]
    fn wide_crops_split_like_doctr() {
        // 10 high: pieces 60 wide, step 30; the last one ends at the right edge
        let (cols, last) = split_columns(100, 10);
        assert_eq!(cols, vec![(0, 60), (30, 90), (40, 100)]);
        assert!((last - 50.0 / 60.0).abs() < 1e-9);
        assert_eq!(split_columns(50, 10), (vec![(0, 50)], 0.0));
    }

    #[test]
    fn merge_strings_matches_the_doctr_examples() {
        let c = |s: &str| s.chars().collect::<Vec<_>>();
        let s = |v: Vec<char>| v.into_iter().collect::<String>();
        // doctr 1.0 itself returns this (its docstring's "abcdefgh" predates the cropping of both ends)
        assert_eq!(s(merge_strings(&c("abcd"), &c("cdefgh"), 0.5)), "abcefgh");
        assert_eq!(s(merge_strings(&c("abcdi"), &c("cdefgh"), 0.5)), "abcdefgh");
        let parts: Vec<String> = ["abc", "bcdef", "difghi", "aijkl"].iter().map(|p| p.to_string()).collect();
        assert_eq!(merge_multi_strings(&parts, 0.5, 0.1), "abcdefghijkl");
    }

    #[test]
    fn ctc_drops_repeats_and_the_last_class_blank() {
        let vocab: Vec<char> = "ab".chars().collect();
        // classes a, b, blank
        let logits = [
            5.0, 0.0, 0.0, //
            5.0, 0.0, 0.0, //
            0.0, 0.0, 5.0, //
            5.0, 0.0, 0.0, //
            0.0, 5.0, 0.0,
        ];
        assert_eq!(ctc_best_path(&logits, 5, 3, &vocab), "aab");
    }
}
