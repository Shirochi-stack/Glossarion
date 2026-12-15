//! YOLOv8 bubble detectors (PySide6's `detector_type` 'yolo') on the TorchScript runner.
//!
//! PySide6 (`bubble_detector.py` `load_model` / `detect_bubbles`, `manga_translator.py`) runs the
//! ultralytics .pt chosen by `bubble_model_path` with `model(image, conf=bubble_confidence, iou=0.45,
//! max_det=min(bubble_max_detections, bubble_max_detections_yolo))`, moves it to CUDA when PyTorch sees
//! a GPU and halves it there when `quantize_models` is on, and hands every box back as a text bubble
//! (`x, y = int(x1), int(y1)`, `w = int(x2 - x1)`, `h = int(y2 - y1)`) whatever its class.
//!
//! Glossarion Rust runs the TorchScript export of the same weights (`manga.rs` `yolo_*`) and does what
//! ultralytics' predictor does for an exported model: letterbox to 640 x 640 (OpenCV bilinear resize,
//! gray 114 padding, centred, Python rounding), RGB / 255, then `non_max_suppression` (best class per
//! box, score > conf, class-aware NMS with IoU > 0.45 suppressing, at most `max_det`) and
//! `scale_boxes` back to the page. ultralytics letterboxes a .pt to the smallest stride-32 rectangle
//! instead of the square an export needs, so boxes can differ by a few pixels from PySide6's (the
//! export's own ultralytics predictions are the reference the end-to-end test checks).

use crate::manga_vision::Detection;
use crate::torch_runner::{self, TensorF32, TorchDevice, TorchDtype, TorchModule};
use anyhow::{anyhow, bail, Result};
use image::RgbImage;
use std::path::Path;

/// ultralytics' export size (`imgsz=640`).
pub const IMGSZ: u32 = 640;
/// PySide6's `BubbleDetector.default_iou_threshold`.
pub const IOU_THRESHOLD: f32 = 0.45;
/// PySide6's `BubbleDetector.default_confidence` (used when `bubble_confidence` is 0).
pub const DEFAULT_CONFIDENCE: f32 = 0.3;
/// ultralytics `non_max_suppression` defaults.
const MAX_NMS: usize = 30_000;
const MAX_WH: f32 = 7680.0;
/// The letterbox padding colour.
const PAD: u8 = 114;

/// `confidence or self.default_confidence`.
pub fn confidence(bubble_confidence: f32) -> f32 {
    if bubble_confidence > 0.0 {
        bubble_confidence
    } else {
        DEFAULT_CONFIDENCE
    }
}

/// `max_det=min(max_detections, max_det_yolo)` with `max_detections` = `bubble_max_detections`.
pub fn max_detections(bubble_max_detections: u32, bubble_max_detections_yolo: u32) -> usize {
    bubble_max_detections.min(bubble_max_detections_yolo).max(1) as usize
}

/// What an ultralytics export says about itself (`config.txt`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExportInfo {
    pub task: String,
    pub names: Vec<String>,
    /// `(height, width)`.
    pub imgsz: (u32, u32),
}

pub fn parse_export_info(config: &str) -> Option<ExportInfo> {
    let v: serde_json::Value = serde_json::from_str(config).ok()?;
    let names: Vec<String> = match v.get("names")? {
        serde_json::Value::Object(m) => {
            let mut pairs: Vec<(usize, String)> = m
                .iter()
                .filter_map(|(k, n)| Some((k.parse::<usize>().ok()?, n.as_str().unwrap_or_default().to_string())))
                .collect();
            pairs.sort();
            pairs.into_iter().map(|(_, n)| n).collect()
        }
        serde_json::Value::Array(a) => a.iter().map(|n| n.as_str().unwrap_or_default().to_string()).collect(),
        _ => return None,
    };
    let imgsz = match v.get("imgsz") {
        Some(serde_json::Value::Array(a)) if a.len() == 2 => (a[0].as_u64()? as u32, a[1].as_u64()? as u32),
        Some(serde_json::Value::Number(n)) => (n.as_u64()? as u32, n.as_u64()? as u32),
        _ => (IMGSZ, IMGSZ),
    };
    Some(ExportInfo { task: v.get("task").and_then(|t| t.as_str()).unwrap_or("detect").to_string(), names, imgsz })
}

/// Python's `round` (half to even).
fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// ultralytics `LetterBox` (auto=False, centred, scale up allowed) for an image of `w` x `h`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Letterbox {
    pub new_w: u32,
    pub new_h: u32,
    pub left: u32,
    pub top: u32,
    /// `new_w / w`, `new_h / h` (`scale_boxes`' per-axis gains).
    pub gain_x: f64,
    pub gain_y: f64,
}

pub fn letterbox_params(w: u32, h: u32, target_h: u32, target_w: u32) -> Letterbox {
    let r = (target_h as f64 / h as f64).min(target_w as f64 / w as f64);
    let new_w = py_round(w as f64 * r).max(1) as u32;
    let new_h = py_round(h as f64 * r).max(1) as u32;
    let dw = (target_w as f64 - new_w as f64) / 2.0;
    let dh = (target_h as f64 - new_h as f64) / 2.0;
    Letterbox {
        new_w,
        new_h,
        left: py_round(dw - 0.1).max(0) as u32,
        top: py_round(dh - 0.1).max(0) as u32,
        gain_x: new_w as f64 / w as f64,
        gain_y: new_h as f64 / h as f64,
    }
}

/// OpenCV's `INTER_LINEAR` resize (half-pixel centres, edge clamp, no anti-aliasing), the one the
/// letterbox uses.
pub fn resize_bilinear(img: &RgbImage, new_w: u32, new_h: u32) -> RgbImage {
    let (w, h) = img.dimensions();
    if (w, h) == (new_w, new_h) {
        return img.clone();
    }
    let taps = |dst: u32, src: u32| -> Vec<(u32, u32, f32)> {
        let scale = src as f64 / dst as f64;
        (0..dst)
            .map(|d| {
                let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
                let mut s = f.floor() as i64;
                let mut frac = f - s as f32;
                if s < 0 {
                    s = 0;
                    frac = 0.0;
                }
                if s >= src as i64 - 1 {
                    s = src as i64 - 1;
                    frac = 0.0;
                }
                let s0 = s as u32;
                (s0, (s0 + 1).min(src - 1), frac)
            })
            .collect()
    };
    let xs = taps(new_w, w);
    let ys = taps(new_h, h);
    let raw = img.as_raw();
    let stride = w as usize * 3;
    let mut out = RgbImage::new(new_w, new_h);
    let buf: &mut [u8] = &mut out;
    for (dy, &(y0, y1, fy)) in ys.iter().enumerate() {
        let (r0, r1) = (y0 as usize * stride, y1 as usize * stride);
        for (dx, &(x0, x1, fx)) in xs.iter().enumerate() {
            let (c0, c1) = (x0 as usize * 3, x1 as usize * 3);
            for c in 0..3 {
                let top = raw[r0 + c0 + c] as f32 * (1.0 - fx) + raw[r0 + c1 + c] as f32 * fx;
                let bottom = raw[r1 + c0 + c] as f32 * (1.0 - fx) + raw[r1 + c1 + c] as f32 * fx;
                let v = top * (1.0 - fy) + bottom * fy;
                buf[(dy * new_w as usize + dx) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Letterbox `img` into a `[1, 3, th, tw]` float tensor (RGB, 0..1) and the parameters to map boxes back.
pub fn preprocess(img: &RgbImage, target_h: u32, target_w: u32) -> (TensorF32, Letterbox) {
    let (w, h) = img.dimensions();
    let lb = letterbox_params(w, h, target_h, target_w);
    let resized = resize_bilinear(img, lb.new_w, lb.new_h);
    let plane = (target_h * target_w) as usize;
    let pad = PAD as f32 / 255.0;
    let mut data = vec![pad; plane * 3];
    for (x, y, p) in resized.enumerate_pixels() {
        let (tx, ty) = (x + lb.left, y + lb.top);
        if tx >= target_w || ty >= target_h {
            continue;
        }
        let i = (ty * target_w + tx) as usize;
        data[i] = p[0] as f32 / 255.0;
        data[plane + i] = p[1] as f32 / 255.0;
        data[2 * plane + i] = p[2] as f32 / 255.0;
    }
    (TensorF32 { shape: vec![1, 3, target_h as i64, target_w as i64], data }, lb)
}

/// One box in model-input pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub class: usize,
}

fn area(b: &RawBox) -> f32 {
    (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0)
}

fn box_iou(a: &RawBox, b: &RawBox, offset_a: f32, offset_b: f32) -> f32 {
    let (ax1, ay1, ax2, ay2) = (a.x1 + offset_a, a.y1 + offset_a, a.x2 + offset_a, a.y2 + offset_a);
    let (bx1, by1, bx2, by2) = (b.x1 + offset_b, b.y1 + offset_b, b.x2 + offset_b, b.y2 + offset_b);
    let iw = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
    let ih = (ay2.min(by2) - ay1.max(by1)).max(0.0);
    let inter = iw * ih;
    let union = area(a) + area(b) - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

/// ultralytics `non_max_suppression` (multi_label off, not agnostic) on a `[1, 4 + nc + extra, n]`
/// prediction: xywh boxes, class scores, then extra channels (a segmenter's mask coefficients).
pub fn non_max_suppression(pred: &[f32], channels: usize, n: usize, nc: usize, conf: f32, iou: f32, max_det: usize) -> Vec<RawBox> {
    if nc == 0 || channels < 4 + nc || pred.len() < channels * n {
        return Vec::new();
    }
    let mut cands: Vec<RawBox> = Vec::new();
    for a in 0..n {
        let (mut best, mut class) = (f32::NEG_INFINITY, 0usize);
        for k in 0..nc {
            let s = pred[(4 + k) * n + a];
            if s > best {
                best = s;
                class = k;
            }
        }
        if !(best > conf) {
            continue;
        }
        let (cx, cy, w, h) = (pred[a], pred[n + a], pred[2 * n + a], pred[3 * n + a]);
        cands.push(RawBox { x1: cx - w / 2.0, y1: cy - h / 2.0, x2: cx + w / 2.0, y2: cy + h / 2.0, score: best, class });
    }
    // descending score; a stable sort keeps anchor order among equal scores
    cands.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    cands.truncate(MAX_NMS);
    let mut keep: Vec<RawBox> = Vec::new();
    let mut suppressed = vec![false; cands.len()];
    for i in 0..cands.len() {
        if suppressed[i] {
            continue;
        }
        keep.push(cands[i]);
        if keep.len() >= max_det {
            break;
        }
        let oi = cands[i].class as f32 * MAX_WH;
        for j in (i + 1)..cands.len() {
            if !suppressed[j] && box_iou(&cands[i], &cands[j], oi, cands[j].class as f32 * MAX_WH) > iou {
                suppressed[j] = true;
            }
        }
    }
    keep
}

/// ultralytics `scale_boxes` (pad off, divide by the per-axis gain, clip to the page), then PySide6's
/// integer conversion: `x, y = int(x1), int(y1)`, `w, h = int(x2 - x1), int(y2 - y1)`. Every box is
/// a text bubble (class 1), as PySide6's YOLO path returns them.
pub fn to_page(boxes: &[RawBox], lb: &Letterbox, w: u32, h: u32) -> Vec<Detection> {
    boxes
        .iter()
        .map(|b| {
            let sx = |v: f32| ((v as f64 - lb.left as f64) / lb.gain_x).clamp(0.0, w as f64);
            let sy = |v: f32| ((v as f64 - lb.top as f64) / lb.gain_y).clamp(0.0, h as f64);
            let (x1, y1, x2, y2) = (sx(b.x1), sy(b.y1), sx(b.x2), sy(b.y2));
            let (x, y) = (x1.trunc(), y1.trunc());
            let (bw, bh) = ((x2 - x1).trunc(), (y2 - y1).trunc());
            Detection { class_id: 1, score: b.score, x1: x as f32, y1: y as f32, x2: (x + bw) as f32, y2: (y + bh) as f32 }
        })
        .collect()
}

/// A loaded YOLOv8 TorchScript export.
pub struct YoloDetector {
    module: TorchModule,
    info: Option<ExportInfo>,
    /// `min(bubble_max_detections, bubble_max_detections_yolo)`.
    pub max_det: usize,
}

impl YoloDetector {
    /// Load an export on the device PySide6 would use (CUDA when the GPU build of libtorch sees one),
    /// in float16 when `quantize_models` is on there (PySide6: `m.half()` with quantize on a GPU),
    /// else float32.
    pub fn load(data_dir: &Path, path: &Path, quantize_models: bool, max_det: usize) -> Result<Self> {
        let device = torch_runner::default_device(data_dir);
        let dtype = precision(quantize_models, device);
        let module = TorchModule::load(data_dir, path, device, dtype)?;
        let info = parse_export_info(&module.config);
        tracing::info!(
            "YOLOv8: {} on {} in {}",
            path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            if device.is_cuda() { "CUDA" } else { "the CPU" },
            if dtype == TorchDtype::F16 { "FP16" } else { "FP32" }
        );
        Ok(Self { module, info, max_det: max_det.max(1) })
    }

    pub fn device(&self) -> TorchDevice {
        self.module.device
    }

    pub fn dtype(&self) -> TorchDtype {
        self.module.dtype
    }

    pub fn info(&self) -> Option<&ExportInfo> {
        self.info.as_ref()
    }

    /// The boxes PySide6's `detect_bubbles` returns for `img`, as text bubbles in page pixels.
    pub fn detect(&self, img: &RgbImage, confidence: f32) -> Result<Vec<Detection>> {
        let (w, h) = img.dimensions();
        if w == 0 || h == 0 {
            return Ok(Vec::new());
        }
        let (th, tw) = self.info.as_ref().map(|i| i.imgsz).unwrap_or((IMGSZ, IMGSZ));
        let (input, lb) = preprocess(img, th, tw);
        let out = self.module.forward(&[input])?;
        let pred = out.first().ok_or_else(|| anyhow!("the YOLO module returned no tensor"))?;
        if pred.shape.len() != 3 || pred.shape[0] != 1 {
            bail!("unexpected YOLO output shape {:?}", pred.shape);
        }
        let (channels, n) = (pred.shape[1] as usize, pred.shape[2] as usize);
        let nc = match &self.info {
            Some(i) if !i.names.is_empty() => i.names.len(),
            // no metadata: a plain detector, every channel after the box is a class
            _ => channels.saturating_sub(4),
        };
        let boxes = non_max_suppression(&pred.data, channels, n, nc, confidence, IOU_THRESHOLD, self.max_det);
        Ok(to_page(&boxes, &lb, w, h))
    }
}

/// PySide6: FP16 only when quantize_models is on and the model is on a CUDA GPU.
pub fn precision(quantize_models: bool, device: TorchDevice) -> TorchDtype {
    if quantize_models && device.is_cuda() {
        TorchDtype::F16
    } else {
        TorchDtype::F32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyside6_thresholds() {
        assert_eq!(confidence(0.0), 0.3);
        assert_eq!(confidence(0.55), 0.55);
        assert_eq!(max_detections(100, 100), 100);
        // PySide6 caps at bubble_max_detections (100) even when the YOLO cap is higher
        assert_eq!(max_detections(100, 500), 100);
        assert_eq!(max_detections(100, 20), 20);
        assert_eq!(precision(true, TorchDevice::Cuda(0)), TorchDtype::F16);
        assert_eq!(precision(true, TorchDevice::Cpu), TorchDtype::F32);
        assert_eq!(precision(false, TorchDevice::Cuda(0)), TorchDtype::F32);
    }

    #[test]
    fn letterbox_matches_ultralytics() {
        // the 900 x 1273 test page: r = 640 / 1273, 452 x 640, 94 px padding left and right
        let lb = letterbox_params(900, 1273, 640, 640);
        assert_eq!((lb.new_w, lb.new_h, lb.left, lb.top), (452, 640, 94, 0));
        // odd padding: round(dw - 0.1) on the left, the rest on the right
        let lb = letterbox_params(1000, 501, 640, 640);
        assert_eq!((lb.new_w, lb.new_h), (640, 321));
        assert_eq!(lb.top, 159); // (640 - 321) / 2 = 159.5 -> round(159.4) = 159
        // Python rounds half to even
        assert_eq!(py_round(2.5), 2);
        assert_eq!(py_round(3.5), 4);
        assert_eq!(py_round(-0.5), 0);
        // tiny images scale up and keep at least one pixel
        let lb = letterbox_params(1, 3000, 640, 640);
        assert_eq!((lb.new_w, lb.new_h), (1, 640));
    }

    #[test]
    fn bilinear_resize_is_opencv_style() {
        let mut img = RgbImage::new(4, 1);
        for (x, v) in [0u8, 100, 200, 250].iter().enumerate() {
            img.put_pixel(x as u32, 0, image::Rgb([*v, *v, *v]));
        }
        // 4 -> 2: centres at 0.5 and 2.5 -> (0+100)/2, (200+250)/2
        let half = resize_bilinear(&img, 2, 1);
        assert_eq!(half.get_pixel(0, 0)[0], 50);
        assert_eq!(half.get_pixel(1, 0)[0], 225);
        // 4 -> 8: the edges clamp
        let up = resize_bilinear(&img, 8, 1);
        assert_eq!(up.get_pixel(0, 0)[0], 0);
        assert_eq!(up.get_pixel(7, 0)[0], 250);
        assert_eq!(up.get_pixel(1, 0)[0], 25);
    }

    #[test]
    fn preprocess_pads_with_114_gray() {
        let img = RgbImage::from_pixel(20, 10, image::Rgb([255, 0, 0]));
        let (t, lb) = preprocess(&img, 64, 64);
        assert_eq!(t.shape, vec![1, 3, 64, 64]);
        assert_eq!((lb.new_w, lb.new_h, lb.left, lb.top), (64, 32, 0, 16));
        let plane = 64 * 64;
        assert!((t.data[0] - 114.0 / 255.0).abs() < 1e-6); // top padding
        let mid = 32 * 64 + 10;
        assert_eq!((t.data[mid], t.data[plane + mid], t.data[2 * plane + mid]), (1.0, 0.0, 0.0));
    }

    /// A `[1, 4 + nc, n]` prediction from rows of (cx, cy, w, h, scores...).
    fn pred(rows: &[Vec<f32>]) -> (Vec<f32>, usize, usize) {
        let c = rows[0].len();
        let n = rows.len();
        let mut out = vec![0f32; c * n];
        for (a, r) in rows.iter().enumerate() {
            for (k, v) in r.iter().enumerate() {
                out[k * n + a] = *v;
            }
        }
        (out, c, n)
    }

    #[test]
    fn nms_is_class_aware_and_capped() {
        let (p, c, n) = pred(&[
            vec![100.0, 100.0, 50.0, 50.0, 0.9, 0.1],
            vec![102.0, 101.0, 50.0, 50.0, 0.8, 0.1], // same class, overlaps the first: suppressed
            vec![102.0, 101.0, 50.0, 50.0, 0.1, 0.7], // other class at the same place: kept
            vec![400.0, 400.0, 40.0, 40.0, 0.31, 0.0],
            vec![500.0, 500.0, 40.0, 40.0, 0.3, 0.0], // not above conf 0.3
        ]);
        let kept = non_max_suppression(&p, c, n, 2, 0.3, 0.45, 100);
        assert_eq!(kept.len(), 3);
        assert_eq!((kept[0].score, kept[0].class), (0.9, 0));
        assert_eq!((kept[1].score, kept[1].class), (0.7, 1));
        assert_eq!(kept[2].score, 0.31);
        assert_eq!((kept[0].x1, kept[0].y1, kept[0].x2, kept[0].y2), (75.0, 75.0, 125.0, 125.0));
        assert_eq!(non_max_suppression(&p, c, n, 2, 0.3, 0.45, 2).len(), 2);
        // segmenter: extra mask-coefficient channels after the classes are ignored
        let (p, c, n) = pred(&[vec![10.0, 10.0, 4.0, 4.0, 0.9, 5.0, 5.0], vec![50.0, 50.0, 4.0, 4.0, 0.2, 9.0, 9.0]]);
        let kept = non_max_suppression(&p, c, n, 1, 0.3, 0.45, 100);
        assert_eq!(kept.len(), 1);
        // IoU exactly at the threshold is kept (torchvision suppresses only above it)
        let a = RawBox { x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0, score: 1.0, class: 0 };
        let b = RawBox { x1: 0.0, y1: 0.0, x2: 10.0, y2: 4.5, score: 1.0, class: 0 };
        assert!((box_iou(&a, &b, 0.0, 0.0) - 0.45).abs() < 1e-6);
    }

    #[test]
    fn boxes_map_back_to_the_page_as_pyside6_ints() {
        let lb = letterbox_params(900, 1273, 640, 640);
        let b = RawBox { x1: 94.0 + 100.6, y1: 10.9, x2: 94.0 + 200.2, y2: 700.0, score: 0.8, class: 0 };
        let d = &to_page(&[b], &lb, 900, 1273)[0];
        let gx = 452.0 / 900.0;
        let gy = 640.0 / 1273.0;
        let x1 = (100.6f64 / gx).trunc();
        assert_eq!(d.x1 as f64, x1);
        assert_eq!(d.x2 as f64, x1 + ((200.2f64 - 100.6) / gx).trunc());
        let y1 = b.y1 as f64 / gy;
        assert_eq!(d.y1 as f64, y1.trunc());
        // y2 (700 / gy = 1392) is clipped to the page height before the width is taken
        assert_eq!(d.y2 as f64, y1.trunc() + (1273.0 - y1).trunc());
        assert_eq!(d.class_id, 1);
    }

    #[test]
    fn export_metadata_is_read() {
        let i = parse_export_info(r#"{"task":"segment","imgsz":[640,640],"names":{"1":"text_free","0":"text_bubble"},"stride":32}"#).unwrap();
        assert_eq!(i.task, "segment");
        assert_eq!(i.names, vec!["text_bubble", "text_free"]);
        assert_eq!(i.imgsz, (640, 640));
        assert_eq!(parse_export_info(r#"{"names":["a"],"imgsz":512}"#).unwrap().imgsz, (512, 512));
        assert!(parse_export_info("").is_none());
        assert!(parse_export_info("{}").is_none());
    }

    /// The pinned exports' ultralytics predictions on assets/site/shots/manga-before.webp (conf 0.3,
    /// iou 0.45, max_det 100; yolov8-torchscript-manifest.json of the torch-runner-v1 release in Shirochi-stack/Glossarion-models).
    const REFERENCE: &[(&str, &[[f32; 5]])] = &[
        (
            "yolo_speech",
            &[[555.3, 71.5, 848.35, 433.62, 0.9497], [48.27, 628.8, 296.99, 967.43, 0.9403], [620.19, 961.04, 860.49, 1251.52, 0.9379]],
        ),
        (
            "yolo_text",
            &[[601.19, 102.58, 795.09, 381.52, 0.9427], [653.17, 1003.81, 826.12, 1215.51, 0.9407], [90.39, 662.87, 256.07, 924.49, 0.9322]],
        ),
        (
            "yolo_manga",
            &[[633.34, 122.29, 768.7, 379.43, 0.9657], [677.69, 1021.27, 806.48, 1194.79, 0.9617], [126.46, 682.79, 216.55, 907.44, 0.9528]],
        ),
    ];

    /// End to end on the real downloads (CI: build-rust.yml test job, GLOSSARION_TORCH_E2E_DIR set):
    /// the PyTorch install of torch_deps (pinned libtorch CPU archive + the runner shim), each YOLOv8
    /// export through the manga model download, then detection on the test page compared with
    /// ultralytics' own predictions for the same export.
    #[tokio::test]
    #[ignore]
    async fn yolo_end_to_end_on_libtorch() {
        let Some(dir) = std::env::var_os("GLOSSARION_TORCH_E2E_DIR") else {
            eprintln!("GLOSSARION_TORCH_E2E_DIR is not set; skipped");
            return;
        };
        let data = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&data).unwrap();
        assert!(crate::torch_deps::start_install(&data, crate::compute::Device::Cpu).unwrap());
        let started = std::time::Instant::now();
        loop {
            let st = crate::torch_deps::status(&data);
            if !st.progress.running {
                assert_eq!(st.progress.error, None, "PyTorch install failed");
                break;
            }
            assert!(started.elapsed().as_secs() < 1800, "PyTorch install took too long");
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }
        assert!(torch_runner::runner_installed(&data));
        assert!(crate::torch_deps::status(&data).runner.installed);
        assert_eq!(torch_runner::default_device(&data), TorchDevice::Cpu);

        let page = image::open(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../../assets/site/shots/manga-before.webp"))
            .unwrap()
            .to_rgb8();
        for (id, expected) in REFERENCE {
            crate::manga::download_manga_model(&data, id).await.unwrap();
            let path = crate::manga::model_file_path(&data, id, 0).unwrap();
            let det = YoloDetector::load(&data, &path, true, 100).unwrap();
            // quantize_models only halves on CUDA
            assert_eq!(det.dtype(), TorchDtype::F32);
            let info = det.info().unwrap().clone();
            assert_eq!(info.imgsz, (640, 640), "{id}");
            let t = std::time::Instant::now();
            let found = det.detect(&page, 0.3).unwrap();
            eprintln!("{id} ({} classes, {}): {} boxes in {:?}: {found:?}", info.names.len(), info.task, found.len(), t.elapsed());
            assert_eq!(found.len(), expected.len(), "{id}: {found:?}");
            for e in expected.iter() {
                let want = Detection { class_id: 1, score: e[4], x1: e[0], y1: e[1], x2: e[2], y2: e[3] };
                let best = found.iter().map(|d| crate::manga_vision::iou(d, &want)).fold(0.0f32, f32::max);
                assert!(best > 0.95, "{id}: no box matches {e:?} (best IoU {best}): {found:?}");
                let close = found.iter().any(|d| crate::manga_vision::iou(d, &want) > 0.95 && (d.score - e[4]).abs() < 0.02);
                assert!(close, "{id}: score of {e:?} differs: {found:?}");
            }
            assert!(found.iter().all(|d| d.class_id == 1));
            // the Detector wrapper the pipeline uses gives the same boxes
            let wrapped = crate::manga_vision::Detector::from_yolo(det);
            assert_eq!(wrapped.detect(&page, 0.3).unwrap(), found);
            assert!(wrapped.is_yolo());
        }
        // a broken module fails with libtorch's message, not a crash
        let bad = data.join("bad.torchscript");
        std::fs::write(&bad, b"not a TorchScript file").unwrap();
        let e = TorchModule::load(&data, &bad, TorchDevice::Cpu, TorchDtype::F32).err().unwrap().to_string();
        assert!(e.contains("bad.torchscript did not load"), "{e}");
    }
}
