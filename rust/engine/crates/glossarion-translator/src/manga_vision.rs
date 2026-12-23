//! Local ONNX models of the manga pipeline, run with ONNX Runtime (`ort`):
//! the RT-DETR speech bubble / text detector, MangaOCR (encoder + decoder + vocabulary) and the LaMa
//! inpainter. They follow `src/bubble_detector.py`, the manga OCR provider and `src/local_inpainter.py`.

use anyhow::{anyhow, Result};
use image::{imageops::FilterType, GrayImage, Rgb, RgbImage};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;
use std::sync::Mutex;

/// What the RT-DETR detector found. Coordinates are pixels of the image given to [`Detector::detect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    /// `0` empty speech bubble, `1` bubble with text, `2` free text (no bubble).
    pub class_id: u8,
    pub score: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl Detection {
    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }
    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }
    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }
}

pub fn iou(a: &Detection, b: &Detection) -> f32 {
    let xl = a.x1.max(b.x1);
    let yt = a.y1.max(b.y1);
    let xr = a.x2.min(b.x2);
    let yb = a.y2.min(b.y2);
    if xr <= xl || yb <= yt {
        return 0.0;
    }
    let inter = (xr - xl) * (yb - yt);
    let union = a.area() + b.area() - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

/// Greedy non-maximum suppression per class (Python: `apply_nms`, IoU 0.45).
pub fn nms_per_class(mut dets: Vec<Detection>, iou_threshold: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<Detection> = Vec::new();
    for d in dets {
        if keep
            .iter()
            .any(|k| k.class_id == d.class_id && iou(k, &d) >= iou_threshold)
        {
            continue;
        }
        keep.push(d);
    }
    keep
}

/// Python's adaptive confidence: small boxes (under half the median area) use 60% of the threshold.
pub fn filter_adaptive(raw: &[Detection], confidence: f32) -> Vec<Detection> {
    let mut areas: Vec<f32> = raw.iter().map(|d| d.area()).collect();
    areas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = areas.get(areas.len() / 2).copied().unwrap_or(0.0);
    raw.iter()
        .filter(|d| {
            let thr = if d.area() < median * 0.5 {
                confidence * 0.6
            } else {
                confidence
            };
            d.score >= thr && d.class_id <= 2
        })
        .copied()
        .collect()
}

/// RGB image -> `[1, 3, h, w]` floats in `[0, 1]`.
fn to_chw_unit(img: &RgbImage) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let plane = (w * h) as usize;
    let mut out = vec![0f32; plane * 3];
    for (i, p) in img.pixels().enumerate() {
        out[i] = p[0] as f32 / 255.0;
        out[plane + i] = p[1] as f32 / 255.0;
        out[2 * plane + i] = p[2] as f32 / 255.0;
    }
    out
}

fn build_session(path: &Path) -> Result<Session> {
    // CPU, or the GPU provider the CPU / GPU choice asks for (falls back to the CPU with a log line).
    crate::manga_deps::build_session(path)
}

// ---------------------------------------------------------------------------------------------
// RT-DETR bubble / text detector
// ---------------------------------------------------------------------------------------------

/// The bubble detector of a run: the RT-DETR ONNX export (or a custom RT-DETR-compatible .onnx) on
/// ONNX Runtime, or a YOLOv8 TorchScript export on the TorchScript runner (`yolo.rs`).
pub struct Detector {
    backend: Backend,
}

enum Backend {
    Rtdetr(Mutex<Session>),
    Yolo(crate::yolo::YoloDetector),
}

impl Detector {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(Self {
            backend: Backend::Rtdetr(Mutex::new(build_session(path)?)),
        })
    }

    pub fn from_yolo(yolo: crate::yolo::YoloDetector) -> Self {
        Self { backend: Backend::Yolo(yolo) }
    }

    /// A YOLOv8 detector (PySide6's `yolo` detector type): every box is a text bubble.
    pub fn is_yolo(&self) -> bool {
        matches!(self.backend, Backend::Yolo(_))
    }

    /// One detector pass over `img`: RT-DETR resizes it to 640 x 640 as the Python detector does;
    /// YOLOv8 letterboxes it as ultralytics does (`yolo.rs`).
    pub fn detect(&self, img: &RgbImage, confidence: f32) -> Result<Vec<Detection>> {
        let session = match &self.backend {
            Backend::Rtdetr(s) => s,
            Backend::Yolo(y) => return y.detect(img, confidence),
        };
        let (w, h) = img.dimensions();
        if w == 0 || h == 0 {
            return Ok(Vec::new());
        }
        let resized = image::imageops::resize(img, 640, 640, FilterType::Triangle);
        let data = to_chw_unit(&resized);
        let images = Tensor::from_array((vec![1i64, 3, 640, 640], data))
            .map_err(|e| anyhow!("detector input: {e}"))?;
        let sizes = Tensor::from_array((vec![1i64, 2], vec![w as i64, h as i64]))
            .map_err(|e| anyhow!("detector size input: {e}"))?;
        let mut session = session.lock().map_err(|_| anyhow!("detector session poisoned"))?;
        let outputs = session
            .run(ort::inputs!["images" => images, "orig_target_sizes" => sizes])
            .map_err(|e| anyhow!("detector run failed: {e}"))?;
        let (_, labels) = outputs[0]
            .try_extract_tensor::<i64>()
            .map_err(|e| anyhow!("detector labels: {e}"))?;
        let (_, boxes) = outputs[1]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("detector boxes: {e}"))?;
        let (_, scores) = outputs[2]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("detector scores: {e}"))?;
        let n = labels.len().min(scores.len()).min(boxes.len() / 4);
        let mut raw = Vec::with_capacity(n);
        for i in 0..n {
            let lab = labels[i];
            if !(0..=2).contains(&lab) {
                continue;
            }
            let (x1, y1, x2, y2) = (boxes[i * 4], boxes[i * 4 + 1], boxes[i * 4 + 2], boxes[i * 4 + 3]);
            raw.push(Detection {
                class_id: lab as u8,
                score: scores[i],
                x1: x1.clamp(0.0, w as f32),
                y1: y1.clamp(0.0, h as f32),
                x2: x2.clamp(0.0, w as f32),
                y2: y2.clamp(0.0, h as f32),
            });
        }
        Ok(nms_per_class(filter_adaptive(&raw, confidence), 0.45))
    }

    /// Detect over a whole page. Pages taller than `chunk_height` (webtoon strips) are cut into
    /// overlapping slices, each detected on its own, then merged with NMS.
    pub fn detect_page(
        &self,
        img: &RgbImage,
        confidence: f32,
        chunk_height: u32,
        chunk_overlap: u32,
    ) -> Result<Vec<Detection>> {
        let h = img.height();
        if h <= chunk_height.saturating_add(chunk_height / 2) {
            return self.detect(img, confidence);
        }
        self.detect_slices(img, confidence, chunk_height, chunk_overlap)
    }

    /// Detect on `chunk_height`-row slices of the page (Webtoon Mode's chunked processing), with
    /// per-class NMS over the overlaps.
    pub fn detect_slices(
        &self,
        img: &RgbImage,
        confidence: f32,
        chunk_height: u32,
        chunk_overlap: u32,
    ) -> Result<Vec<Detection>> {
        let (w, h) = img.dimensions();
        let mut all = Vec::new();
        for (y0, y1) in slice_ranges(h, chunk_height, chunk_overlap) {
            let slice = image::imageops::crop_imm(img, 0, y0, w, y1 - y0).to_image();
            for mut d in self.detect(&slice, confidence)? {
                d.y1 += y0 as f32;
                d.y2 += y0 as f32;
                all.push(d);
            }
        }
        Ok(nms_per_class(all, 0.45))
    }
}

/// `[start, end)` row ranges that cover `height` in slices of `chunk` rows overlapping by `overlap`.
pub fn slice_ranges(height: u32, chunk: u32, overlap: u32) -> Vec<(u32, u32)> {
    let chunk = chunk.max(64);
    let step = chunk.saturating_sub(overlap.min(chunk / 2)).max(1);
    let mut out = Vec::new();
    let mut y = 0u32;
    loop {
        let end = (y + chunk).min(height);
        out.push((y, end));
        if end >= height {
            break;
        }
        y += step;
    }
    out
}

// ---------------------------------------------------------------------------------------------
// MangaOCR (Japanese): ViT encoder + BERT decoder, greedy decoding
// ---------------------------------------------------------------------------------------------

pub struct MangaOcr {
    encoder: Mutex<Session>,
    decoder: Mutex<Session>,
    vocab: Vec<String>,
    ids_name: String,
    hidden_name: String,
    mask_name: Option<String>,
}

const OCR_CLS: i64 = 2;
const OCR_SEP: i64 = 3;
const OCR_MAX_TOKENS: usize = 300;

impl MangaOcr {
    pub fn load(encoder: &Path, decoder: &Path, vocab_path: &Path) -> Result<Self> {
        let enc = build_session(encoder)?;
        let dec = build_session(decoder)?;
        let vocab_text = std::fs::read_to_string(vocab_path)
            .map_err(|e| anyhow!("cannot read {}: {e}", vocab_path.display()))?;
        let vocab: Vec<String> = vocab_text.lines().map(|l| l.trim_end_matches('\r').to_string()).collect();
        if vocab.len() < 10 {
            return Err(anyhow!("MangaOCR vocabulary file {} is too small", vocab_path.display()));
        }
        let mut ids_name = String::from("input_ids");
        let mut hidden_name = String::from("encoder_hidden_states");
        let mut mask_name = None;
        for input in &dec.inputs {
            let n = input.name.clone();
            let lc = n.to_ascii_lowercase();
            if lc.contains("encoder_hidden") {
                hidden_name = n;
            } else if lc.contains("encoder_attention_mask") || lc == "attention_mask" {
                mask_name = Some(n);
            } else if lc.contains("input_ids") {
                ids_name = n;
            }
        }
        Ok(Self {
            encoder: Mutex::new(enc),
            decoder: Mutex::new(dec),
            vocab,
            ids_name,
            hidden_name,
            mask_name,
        })
    }

    /// Read the text of one cropped region.
    pub fn recognize(&self, crop: &RgbImage) -> Result<String> {
        // manga-ocr: grayscale -> RGB, 224 x 224, (x / 255 - 0.5) / 0.5
        let gray = image::imageops::grayscale(crop);
        let small = image::imageops::resize(&gray, 224, 224, FilterType::Triangle);
        let plane = 224 * 224;
        let mut data = vec![0f32; plane * 3];
        for (i, p) in small.pixels().enumerate() {
            let v = (p[0] as f32 / 255.0 - 0.5) / 0.5;
            data[i] = v;
            data[plane + i] = v;
            data[2 * plane + i] = v;
        }
        let pixel = Tensor::from_array((vec![1i64, 3, 224, 224], data))
            .map_err(|e| anyhow!("OCR input: {e}"))?;
        let (hidden_shape, hidden): (Vec<i64>, Vec<f32>) = {
            let mut enc = self.encoder.lock().map_err(|_| anyhow!("OCR encoder poisoned"))?;
            let out = enc
                .run(ort::inputs!["pixel_values" => pixel])
                .map_err(|e| anyhow!("OCR encoder failed: {e}"))?;
            let (shape, d) = out[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("OCR encoder output: {e}"))?;
            (shape.iter().copied().collect(), d.to_vec())
        };
        let seq = if hidden_shape.len() >= 2 { hidden_shape[1] } else { 1 };

        let mut ids: Vec<i64> = vec![OCR_CLS];
        let mut dec = self.decoder.lock().map_err(|_| anyhow!("OCR decoder poisoned"))?;
        for _ in 0..OCR_MAX_TOKENS {
            let ids_t = Tensor::from_array((vec![1i64, ids.len() as i64], ids.clone()))
                .map_err(|e| anyhow!("OCR ids: {e}"))?;
            let hid_t = Tensor::from_array((hidden_shape.clone(), hidden.clone()))
                .map_err(|e| anyhow!("OCR hidden: {e}"))?;
            let ids_key = self.ids_name.as_str();
            let hid_key = self.hidden_name.as_str();
            let logits_last: Vec<f32> = if let Some(mask_key) = self.mask_name.as_deref() {
                let mask_t = Tensor::from_array((vec![1i64, seq], vec![1i64; seq.max(1) as usize]))
                    .map_err(|e| anyhow!("OCR mask: {e}"))?;
                let out = dec
                    .run(ort::inputs![ids_key => ids_t, hid_key => hid_t, mask_key => mask_t])
                    .map_err(|e| anyhow!("OCR decoder failed: {e}"))?;
                last_logits(&out[0])?
            } else {
                let out = dec
                    .run(ort::inputs![ids_key => ids_t, hid_key => hid_t])
                    .map_err(|e| anyhow!("OCR decoder failed: {e}"))?;
                last_logits(&out[0])?
            };
            let mut best = 0usize;
            let mut best_v = f32::MIN;
            for (i, v) in logits_last.iter().enumerate() {
                if *v > best_v {
                    best_v = *v;
                    best = i;
                }
            }
            let tok = best as i64;
            if tok == OCR_SEP {
                break;
            }
            ids.push(tok);
        }
        Ok(decode_tokens(&self.vocab, &ids[1..]))
    }
}

/// Logits of the last position of a `[1, n, vocab]` tensor.
fn last_logits(v: &ort::value::DynValue) -> Result<Vec<f32>> {
    let (shape, data) = v
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("OCR logits: {e}"))?;
    let dims: Vec<i64> = shape.iter().copied().collect();
    if dims.len() != 3 || dims[2] <= 0 {
        return Err(anyhow!("unexpected OCR logits shape {dims:?}"));
    }
    let vocab = dims[2] as usize;
    let n = dims[1] as usize;
    if n == 0 || data.len() < n * vocab {
        return Err(anyhow!("empty OCR logits"));
    }
    Ok(data[(n - 1) * vocab..n * vocab].to_vec())
}

/// Token ids -> text: special tokens (ids below 5) dropped, `##` word pieces joined, spaces removed,
/// the way manga-ocr post-processes its output.
pub fn decode_tokens(vocab: &[String], ids: &[i64]) -> String {
    let mut out = String::new();
    for &id in ids {
        if id < 5 || id as usize >= vocab.len() {
            continue;
        }
        let tok = &vocab[id as usize];
        out.push_str(tok.strip_prefix("##").unwrap_or(tok));
    }
    out.replace(' ', "").replace('…', "...")
}

// ---------------------------------------------------------------------------------------------
// LaMa inpainter
// ---------------------------------------------------------------------------------------------

pub struct Inpainter {
    session: Mutex<Session>,
    /// Carve's LaMa takes a fixed 512 x 512 input and returns values already in 0..255.
    fixed_512: bool,
    image_input: String,
    mask_input: String,
    /// The anime / manga LaMa expects the masked area blanked in the input image.
    mask_input_image: bool,
    /// AOT (`aot.onnx`): image in -1..1 with the masked area blanked, output in -1..1.
    aot: bool,
    /// The output is already 0..255 (Carve's LaMa); else 0..1 outputs are scaled up.
    output_0_255: bool,
}

/// True for an ONNX file: the `.onnx` extension, or a protobuf ModelProto that starts with its
/// `ir_version` field (byte 0x08), the test `LocalInpainter.load_model` makes for files of any name.
pub fn is_onnx_file(path: &Path) -> bool {
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if ext == "onnx" {
        return true;
    }
    use std::io::Read;
    let mut first = [0u8; 1];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut first)).is_ok() && first[0] == 0x08
}

fn fixed_512_name(name: &str) -> bool {
    name.contains("lama_fp32") || name.contains("carve")
}

impl Inpainter {
    pub fn load(path: &Path) -> Result<Self> {
        let session = build_session(path)?;
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let fixed_512 = fixed_512_name(&name);
        let aot = name.contains("aot");
        let mut names = session.inputs.iter().map(|i| i.name.clone());
        let image_input = names.next().unwrap_or_else(|| "image".into());
        let mask_input = names.next().unwrap_or_else(|| "mask".into());
        Ok(Self {
            session: Mutex::new(session),
            fixed_512,
            image_input,
            mask_input,
            mask_input_image: !fixed_512,
            aot,
            output_0_255: fixed_512,
        })
    }

    /// The model file picked for mat / ollama / sd_local (`manga_{method}_model_path`), run the way
    /// PySide6's `LocalInpainter` runs a loaded ONNX model of a method with no ONNX recipe of its own:
    /// LaMa normalisation (image 0..1, mask 0 / 1, the masked area not blanked), a fixed 512 x 512
    /// input when the model's first input is 512 x 512 (or a Carve LaMa file name), else padded to a
    /// multiple of 8; 0..1 outputs scaled to 0..255. Files that are not ONNX need PyTorch.
    pub fn load_user_model(path: &Path) -> Result<Self> {
        if !path.is_file() {
            return Err(anyhow!("the model file {} does not exist", path.display()));
        }
        if !is_onnx_file(path) {
            return Err(anyhow!(
                "{} is not an ONNX model; PySide6 runs .pt / .ckpt / .safetensors files on PyTorch, which Glossarion Rust does not have",
                path.display()
            ));
        }
        let session = build_session(path)?;
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let shape_512 = session
            .inputs
            .first()
            .and_then(|i| i.input_type.tensor_shape())
            .is_some_and(|s| s.len() == 4 && s[2] == 512 && s[3] == 512);
        let fixed_512 = shape_512 || fixed_512_name(&name);
        let mut names = session.inputs.iter().map(|i| i.name.clone());
        let image_input = names.next().unwrap_or_else(|| "image".into());
        let mask_input = names.next().unwrap_or_else(|| "mask".into());
        Ok(Self {
            session: Mutex::new(session),
            fixed_512,
            image_input,
            mask_input,
            mask_input_image: false,
            aot: false,
            output_0_255: false,
        })
    }

    /// Fill the white (`> 127`) pixels of `mask` in `img`; everything else is returned unchanged.
    pub fn inpaint(&self, img: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
        let (w, h) = img.dimensions();
        if w == 0 || h == 0 || mask.dimensions() != (w, h) {
            return Err(anyhow!("inpaint: image and mask sizes differ"));
        }
        if !mask.pixels().any(|p| p[0] > 127) {
            return Ok(img.clone());
        }
        let (work_img, work_mask, pad_w, pad_h) = if self.fixed_512 {
            (
                image::imageops::resize(img, 512, 512, FilterType::Lanczos3),
                image::imageops::resize(mask, 512, 512, FilterType::Nearest),
                512,
                512,
            )
        } else {
            let pw = w.div_ceil(8) * 8;
            let ph = h.div_ceil(8) * 8;
            (pad_edge(img, pw, ph), pad_edge_gray(mask, pw, ph), pw, ph)
        };
        let plane = (pad_w * pad_h) as usize;
        let mut img_data = vec![0f32; plane * 3];
        let mut mask_data = vec![0f32; plane];
        for (i, (p, m)) in work_img.pixels().zip(work_mask.pixels()).enumerate() {
            let mv = if m[0] > 127 { 1.0 } else { 0.0 };
            mask_data[i] = mv;
            let keep = if self.mask_input_image { 1.0 - mv } else { 1.0 };
            let aot = self.aot;
            let norm = |v: u8| if aot { v as f32 / 127.5 - 1.0 } else { v as f32 / 255.0 };
            img_data[i] = norm(p[0]) * keep;
            img_data[plane + i] = norm(p[1]) * keep;
            img_data[2 * plane + i] = norm(p[2]) * keep;
        }
        let img_t = Tensor::from_array((vec![1i64, 3, pad_h as i64, pad_w as i64], img_data))
            .map_err(|e| anyhow!("inpaint image: {e}"))?;
        let mask_t = Tensor::from_array((vec![1i64, 1, pad_h as i64, pad_w as i64], mask_data))
            .map_err(|e| anyhow!("inpaint mask: {e}"))?;
        let ik = self.image_input.as_str();
        let mk = self.mask_input.as_str();
        let mut session = self.session.lock().map_err(|_| anyhow!("inpainter poisoned"))?;
        let outputs = session
            .run(ort::inputs![ik => img_t, mk => mask_t])
            .map_err(|e| anyhow!("inpaint run failed: {e}"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("inpaint output: {e}"))?;
        let dims: Vec<i64> = shape.iter().copied().collect();
        if dims.len() != 4 || dims[1] != 3 || (dims[2] * dims[3]) as usize * 3 > data.len() {
            return Err(anyhow!("unexpected inpaint output shape {dims:?}"));
        }
        let (oh, ow) = (dims[2] as u32, dims[3] as u32);
        let oplane = (oh * ow) as usize;
        let max_v = data.iter().cloned().fold(f32::MIN, f32::max);
        let scale = if self.output_0_255 || max_v > 2.0 { 1.0 } else { 255.0 };
        let mut raw = RgbImage::new(ow, oh);
        for y in 0..oh {
            for x in 0..ow {
                let i = (y * ow + x) as usize;
                let aot = self.aot;
                let c = |plane_i: usize| {
                    let v = data[plane_i * oplane + i];
                    let v = if aot { (v + 1.0) * 127.5 } else { v * scale };
                    v.round().clamp(0.0, 255.0) as u8
                };
                raw.put_pixel(x, y, Rgb([c(0), c(1), c(2)]));
            }
        }
        // Back to the original size, then keep the original pixels outside the mask.
        let restored = if self.fixed_512 {
            image::imageops::resize(&raw, w, h, FilterType::Lanczos3)
        } else {
            image::imageops::crop_imm(&raw, 0, 0, w.min(ow), h.min(oh)).to_image()
        };
        let mut out = img.clone();
        for y in 0..h {
            for x in 0..w {
                if mask.get_pixel(x, y)[0] > 127 && x < restored.width() && y < restored.height() {
                    out.put_pixel(x, y, *restored.get_pixel(x, y));
                }
            }
        }
        Ok(out)
    }
}

fn pad_edge(img: &RgbImage, pw: u32, ph: u32) -> RgbImage {
    let (w, h) = img.dimensions();
    let mut out = RgbImage::new(pw, ph);
    for y in 0..ph {
        for x in 0..pw {
            out.put_pixel(x, y, *img.get_pixel(x.min(w - 1), y.min(h - 1)));
        }
    }
    out
}

fn pad_edge_gray(img: &GrayImage, pw: u32, ph: u32) -> GrayImage {
    let (w, h) = img.dimensions();
    let mut out = GrayImage::new(pw, ph);
    for y in 0..ph {
        for x in 0..pw {
            // Padding is never part of the mask.
            let v = if x < w && y < h { img.get_pixel(x, y)[0] } else { 0 };
            out.put_pixel(x, y, image::Luma([v]));
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Model set
// ---------------------------------------------------------------------------------------------

/// The local models a manga run can use; each is `None` when its files are not downloaded or fail to load.
#[derive(Default, Clone)]
pub struct MangaModels {
    pub detector: Option<std::sync::Arc<Detector>>,
    pub ocr: Option<std::sync::Arc<MangaOcr>>,
    pub inpainter: Option<std::sync::Arc<Inpainter>>,
    /// Hayai OCR (`hayai-ocr` provider).
    pub hayai: Option<std::sync::Arc<crate::manga_ocr_local::HayaiOcr>>,
    /// RapidOCR with the PP-OCR manga / Korean models (`rapidocr` provider).
    pub rapid: Option<std::sync::Arc<crate::manga_ocr_local::RapidOcr>>,
    /// Qota-OCR / PP-OCRv5 Korean (`qota-ocr`, `ppocrv5-korean` providers).
    pub line_ocr: Option<std::sync::Arc<crate::manga_ocr_local::LineOcr>>,
    /// PaddleOCR-VL on its llama.cpp server (`paddleocr-vl` provider).
    pub paddle_vl: Option<std::sync::Arc<crate::manga_ocr_vl::PaddleOcrVl>>,
    /// DocTR through its OnnxTR exports (`doctr` provider).
    pub doctr: Option<std::sync::Arc<crate::manga_ocr_doctr::DocTr>>,
    /// Why a model that was wanted could not be loaded (shown in the job log).
    pub notes: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(c: u8, s: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> Detection {
        Detection {
            class_id: c,
            score: s,
            x1,
            y1,
            x2,
            y2,
        }
    }

    #[test]
    fn nms_drops_overlaps_of_the_same_class_only() {
        let kept = nms_per_class(
            vec![
                det(1, 0.9, 0.0, 0.0, 100.0, 100.0),
                det(1, 0.8, 5.0, 5.0, 100.0, 100.0),
                det(2, 0.7, 5.0, 5.0, 100.0, 100.0),
                det(1, 0.6, 300.0, 300.0, 400.0, 400.0),
            ],
            0.45,
        );
        assert_eq!(kept.len(), 3);
        assert!(kept.iter().any(|d| d.class_id == 2));
    }

    #[test]
    fn adaptive_threshold_lets_small_boxes_through() {
        let big = det(1, 0.35, 0.0, 0.0, 100.0, 100.0);
        let big2 = det(1, 0.35, 0.0, 200.0, 100.0, 300.0);
        let small = det(2, 0.2, 0.0, 0.0, 10.0, 10.0);
        let low = det(2, 0.1, 0.0, 0.0, 10.0, 10.0);
        let kept = filter_adaptive(&[big, big2, small, low], 0.3);
        // 0.3 * 0.6 = 0.18: the small 0.2 box passes, the 0.1 one does not
        assert_eq!(kept.len(), 3);
    }

    #[test]
    fn slices_cover_the_page_with_overlap() {
        let r = slice_ranges(5000, 2000, 100);
        assert_eq!(r.first(), Some(&(0, 2000)));
        assert_eq!(r.last().map(|x| x.1), Some(5000));
        for pair in r.windows(2) {
            assert!(pair[1].0 < pair[0].1, "slices overlap");
        }
        assert_eq!(slice_ranges(100, 2000, 100), vec![(0, 100)]);
    }

    #[test]
    fn decodes_wordpieces_and_drops_special_tokens() {
        let vocab: Vec<String> = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "こ", "ん", "##に", "ち", "は"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(decode_tokens(&vocab, &[2, 5, 6, 7, 8, 9, 3]), "こんにちは");
    }
}
