//! Manga OCR models that run on ONNX Runtime alone (no PyTorch), ported from the PySide6 providers:
//!
//! * [`HayaiOcr`]: Hayai OCR v2.5 Nova (`hayai-ocr`, `src/hayai_ocr.py` + `HayaiOCRProvider`): a
//!   SigLIP2 NaFlex vision encoder and a causal decoder with a KV cache that read one region crop.
//! * [`RapidOcr`]: RapidOCR with the PP-OCR manga / Korean models (`rapidocr`, `RapidOCRProvider`):
//!   DB text detection, line crops and CTC recognition of every line of a region crop.
//! * [`LineOcr`]: Qota-OCR (`qota-ocr`) and PP-OCRv5 Korean (`ppocrv5-korean`): RapidOCR's detector
//!   and one recognizer, the lines joined by [`join_lines`].

use anyhow::{anyhow, Result};
use image::{imageops::FilterType, RgbImage};
use ort::session::Session;
use ort::value::Tensor;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

fn build_session(path: &Path) -> Result<Session> {
    // CPU, or the GPU provider the CPU / GPU choice asks for (falls back to the CPU with a log line).
    crate::manga_deps::build_session(path)
}

/// A float tensor with a zero-sized dimension (`Tensor::from_array` rejects dimensions below 1).
fn empty_tensor(shape: Vec<i64>) -> Result<Tensor<f32>> {
    Tensor::<f32>::new(&ort::memory::Allocator::default(), shape)
        .map_err(|e| anyhow!("empty tensor: {e}"))
}

/// Python's `round()` / `np.round` (halves to even).
fn round_half_even(x: f64) -> f64 {
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        x.round()
    }
}

// =============================================================================================
// Hayai OCR v2.5 Nova
// =============================================================================================

const PATCH_SIZE: usize = 16;
const PATCH_DIM: usize = PATCH_SIZE * PATCH_SIZE * 3;
const ROPE_AXIS: usize = 32;
const ROPE_THETA: f64 = 10000.0;
const N_KV: i64 = 24;
const KV_HEADS: i64 = 2;
const D_HEAD: i64 = 64;
const DEFAULT_MAX_PATCHES: usize = 384;
const DEFAULT_MAX_NEW_TOKENS: usize = 128;
const BOS_ID: i64 = 16001;
const EOS_ID: i64 = 16002;
const PAD_ID: i64 = 16000;
const NEG: f32 = -1e9;
/// `HayaiOCRProvider.LOW_CONFIDENCE`: a read less sure than this is tried again turned 180 degrees.
const HAYAI_LOW_CONFIDENCE: f64 = 0.5;
/// `HayaiOCRProvider.ROTATED_MARGIN`: the turned read must be this much surer to replace the first.
const HAYAI_ROTATED_MARGIN: f64 = 0.2;

/// GPT-2's byte -> printable character table (what the ByteLevel pre-tokenizer encodes with).
fn bytes_to_unicode() -> Vec<(u8, char)> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1u32..=0xAC)
        .chain(0xAEu32..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.iter()
        .zip(cs.iter())
        .map(|(&b, &c)| (b as u8, char::from_u32(c).unwrap_or('?')))
        .collect()
}

/// Decodes token ids of a Hugging Face byte-level BPE `tokenizer.json`; special (added) tokens are
/// skipped like `decode(..., skip_special_tokens=True)`.
struct ByteLevelDecoder {
    id_to_token: HashMap<i64, String>,
    special: HashSet<i64>,
    byte_of: HashMap<char, u8>,
}

impl ByteLevelDecoder {
    fn new(vocab: HashMap<String, i64>, special: &[i64]) -> Self {
        let mut id_to_token = HashMap::with_capacity(vocab.len());
        for (tok, id) in vocab {
            id_to_token.insert(id, tok);
        }
        Self {
            id_to_token,
            special: special.iter().copied().collect(),
            byte_of: bytes_to_unicode().into_iter().map(|(b, c)| (c, b)).collect(),
        }
    }

    fn from_json_str(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let mut vocab: HashMap<String, i64> = HashMap::new();
        if let Some(obj) = v.get("model").and_then(|m| m.get("vocab")).and_then(|x| x.as_object()) {
            for (k, id) in obj {
                if let Some(i) = id.as_i64() {
                    vocab.insert(k.clone(), i);
                }
            }
        }
        let mut special: Vec<i64> = Vec::new();
        if let Some(arr) = v.get("added_tokens").and_then(|a| a.as_array()) {
            for added in arr {
                let id = match added.get("id").and_then(|i| i.as_i64()) {
                    Some(id) => id,
                    None => continue,
                };
                let content = added
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string();
                vocab.entry(content).or_insert(id);
                if added.get("special").and_then(|s| s.as_bool()).unwrap_or(true) {
                    special.push(id);
                }
            }
        }
        if vocab.is_empty() {
            return Err(anyhow!("tokenizer.json has no model.vocab"));
        }
        Ok(Self::new(vocab, &special))
    }

    fn decode(&self, ids: &[i64]) -> String {
        let mut out: Vec<u8> = Vec::new();
        for id in ids {
            if self.special.contains(id) {
                continue;
            }
            let tok = match self.id_to_token.get(id) {
                Some(t) => t,
                None => continue,
            };
            for ch in tok.chars() {
                match self.byte_of.get(&ch) {
                    Some(&b) => out.push(b),
                    None => {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

/// The `(height, width)` a crop is resized to: aspect ratio kept, both sides multiples of 16, at most
/// `max_patches` patches (the binary search of Siglip2ImageProcessor, same arithmetic as Python).
fn naflex_size(height: usize, width: usize, max_patches: usize) -> (usize, usize) {
    let patch = PATCH_SIZE as f64;
    let eps = 1e-5f64;
    let scaled = |scale: f64, size: usize| -> usize {
        let v = (size as f64 * scale / patch).ceil() * patch;
        v.max(patch) as usize
    };
    let mut lo = eps / 10.0;
    let mut hi = 100.0f64;
    while hi - lo >= eps {
        let mid = (lo + hi) / 2.0;
        if (scaled(mid, height) / PATCH_SIZE) * (scaled(mid, width) / PATCH_SIZE) <= max_patches {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (scaled(lo, height), scaled(lo, width))
}

/// NaFlex resize + `v * 2/255 - 1` + 16x16 patches: `(pixel_values [N * 768], rows, cols)`, features
/// ordered (dy, dx, channel), patches row-major.
fn patchify(rgb: &RgbImage, max_patches: usize) -> (Vec<f32>, usize, usize) {
    let (w, h) = rgb.dimensions();
    let (th, tw) = naflex_size(h as usize, w as usize, max_patches);
    let resized;
    let img: &RgbImage = if (th, tw) != (h as usize, w as usize) {
        resized = image::imageops::resize(rgb, tw as u32, th as u32, FilterType::Triangle);
        &resized
    } else {
        rgb
    };
    let rows = th / PATCH_SIZE;
    let cols = tw / PATCH_SIZE;
    let scale = 2.0f32 / 255.0;
    let mut out = vec![0f32; rows * cols * PATCH_DIM];
    for r in 0..rows {
        for c in 0..cols {
            let base = (r * cols + c) * PATCH_DIM;
            for dy in 0..PATCH_SIZE {
                for dx in 0..PATCH_SIZE {
                    let p = img.get_pixel((c * PATCH_SIZE + dx) as u32, (r * PATCH_SIZE + dy) as u32);
                    for ch in 0..3 {
                        out[base + (dy * PATCH_SIZE + dx) * 3 + ch] = p[ch] as f32 * scale - 1.0;
                    }
                }
            }
        }
    }
    (out, rows, cols)
}

/// Edge-replicate pad to even sides + 2x2 pixel unshuffle: `[rows*cols, d]` ->
/// `([M, 4d], rows', cols')` with channel `c * 4 + dy * 2 + dx`.
fn pixel_unshuffle(features: &[f32], rows: usize, cols: usize, d: usize) -> (Vec<f32>, usize, usize) {
    let out_rows = (rows + 1) / 2;
    let out_cols = (cols + 1) / 2;
    let mut out = vec![0f32; out_rows * out_cols * d * 4];
    for oy in 0..out_rows {
        for ox in 0..out_cols {
            let base = (oy * out_cols + ox) * d * 4;
            for dy in 0..2 {
                for dx in 0..2 {
                    let y = (oy * 2 + dy).min(rows - 1);
                    let x = (ox * 2 + dx).min(cols - 1);
                    let src = (y * cols + x) * d;
                    for c in 0..d {
                        out[base + c * 4 + dy * 2 + dx] = features[src + c];
                    }
                }
            }
        }
    }
    (out, out_rows, out_cols)
}

fn inv_freq() -> Vec<f32> {
    (0..ROPE_AXIS)
        .step_by(2)
        .map(|i| (1.0f64 / ROPE_THETA.powf(i as f64 / ROPE_AXIS as f64)) as f32)
        .collect()
}

/// cos, sin `[rows*cols + n_text, 32]` (flattened): vision token (y, x) uses `[y*f, x*f]`, text
/// position t uses `[t*f, t*f]`.
fn rope_tables(rows: usize, cols: usize, n_text: usize, text_start: usize) -> (Vec<f32>, Vec<f32>) {
    let freqs = inv_freq();
    let half = freqs.len();
    let n = rows * cols + n_text;
    let mut cos = Vec::with_capacity(n * ROPE_AXIS);
    let mut sin = Vec::with_capacity(n * ROPE_AXIS);
    let mut push = |a: f32, b: f32| {
        for k in 0..half {
            let ang = a * freqs[k];
            cos.push(ang.cos());
            sin.push(ang.sin());
        }
        for k in 0..half {
            let ang = b * freqs[k];
            cos.push(ang.cos());
            sin.push(ang.sin());
        }
    };
    for y in 0..rows {
        for x in 0..cols {
            push(y as f32, x as f32);
        }
    }
    for t in text_start..text_start + n_text {
        push(t as f32, t as f32);
    }
    (cos, sin)
}

/// The additive prefill mask `[M+1, M+1]` (flattened): vision tokens do not see BOS.
fn prefill_mask(m: usize) -> Vec<f32> {
    let n = m + 1;
    let mut mask = vec![0f32; n * n];
    for r in 0..m {
        mask[r * n + m] = NEG;
    }
    mask
}

/// Index of the largest value (first on ties) and its log softmax.
fn argmax_log_prob(row: &[f32]) -> (usize, f64) {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    let sum: f64 = row.iter().map(|&v| (v as f64 - best_v as f64).exp()).sum();
    (best, -sum.ln())
}

pub struct HayaiOcr {
    vision: Mutex<Session>,
    decoder: Mutex<Session>,
    tokenizer: ByteLevelDecoder,
    max_patches: usize,
    max_new_tokens: usize,
}

/// One decoder run: `(logits of the last position, present shape, present data)`.
#[allow(clippy::too_many_arguments)]
fn run_decoder(
    dec: &mut Session,
    vision: Tensor<f32>,
    token: i64,
    n_rope: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
    mask_shape: Vec<i64>,
    mask: Vec<f32>,
    past: Tensor<f32>,
) -> Result<(Vec<f32>, Vec<i64>, Vec<f32>)> {
    let tokens = Tensor::from_array((vec![1i64, 1], vec![token]))
        .map_err(|e| anyhow!("Hayai tokens: {e}"))?;
    let cos_t = Tensor::from_array((vec![1i64, n_rope as i64, ROPE_AXIS as i64], cos))
        .map_err(|e| anyhow!("Hayai cos: {e}"))?;
    let sin_t = Tensor::from_array((vec![1i64, n_rope as i64, ROPE_AXIS as i64], sin))
        .map_err(|e| anyhow!("Hayai sin: {e}"))?;
    let mask_t = Tensor::from_array((mask_shape, mask)).map_err(|e| anyhow!("Hayai mask: {e}"))?;
    let outputs = dec
        .run(ort::inputs![
            "vision" => vision,
            "tokens" => tokens,
            "cos" => cos_t,
            "sin" => sin_t,
            "mask" => mask_t,
            "past" => past
        ])
        .map_err(|e| anyhow!("Hayai decoder failed: {e}"))?;
    let (lshape, ldata) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("Hayai logits: {e}"))?;
    let ldims: Vec<i64> = lshape.iter().copied().collect();
    let vocab = ldims.last().copied().unwrap_or(0).max(0) as usize;
    let logits = if vocab > 0 && vocab <= ldata.len() {
        ldata[ldata.len() - vocab..].to_vec()
    } else {
        ldata.to_vec()
    };
    let (pshape, pdata) = outputs[1]
        .try_extract_tensor::<f32>()
        .map_err(|e| anyhow!("Hayai present: {e}"))?;
    let pdims: Vec<i64> = pshape.iter().copied().collect();
    if pdims.len() != 5 {
        return Err(anyhow!("unexpected Hayai present shape {pdims:?}"));
    }
    Ok((logits, pdims, pdata.to_vec()))
}

impl HayaiOcr {
    pub fn load(vision: &Path, decoder: &Path, tokenizer: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(tokenizer)
            .map_err(|e| anyhow!("cannot read {}: {e}", tokenizer.display()))?;
        let tokenizer = ByteLevelDecoder::from_json_str(&text)
            .map_err(|e| anyhow!("bad Hayai tokenizer {}: {e}", tokenizer.display()))?;
        Ok(Self {
            vision: Mutex::new(build_session(vision)?),
            decoder: Mutex::new(build_session(decoder)?),
            tokenizer,
            max_patches: DEFAULT_MAX_PATCHES,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
        })
    }

    /// Vision features of a crop, pixel-unshuffled: `([M * dim], rows', cols', dim)`.
    fn encode(&self, rgb: &RgbImage) -> Result<(Vec<f32>, usize, usize, usize)> {
        let (pixels, rows, cols) = patchify(rgb, self.max_patches);
        let n = rows * cols;
        let grid = Tensor::from_array((vec![2i64], vec![rows as i64, cols as i64]))
            .map_err(|e| anyhow!("Hayai p_grid: {e}"))?;
        let pv = Tensor::from_array((vec![1i64, n as i64, PATCH_DIM as i64], pixels))
            .map_err(|e| anyhow!("Hayai pixel_values: {e}"))?;
        let (dims, feats): (Vec<i64>, Vec<f32>) = {
            let mut session = self
                .vision
                .lock()
                .map_err(|_| anyhow!("Hayai vision session poisoned"))?;
            let outputs = session
                .run(ort::inputs!["p_grid" => grid, "pixel_values" => pv])
                .map_err(|e| anyhow!("Hayai vision failed: {e}"))?;
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("Hayai vision output: {e}"))?;
            (shape.iter().copied().collect(), data.to_vec())
        };
        let d = dims.last().copied().unwrap_or(0).max(0) as usize;
        if d == 0 || feats.len() < n * d {
            return Err(anyhow!("unexpected Hayai vision output shape {dims:?}"));
        }
        let (tokens, out_rows, out_cols) = pixel_unshuffle(&feats[..n * d], rows, cols, d);
        Ok((tokens, out_rows, out_cols, d * 4))
    }

    /// Greedy token ids (without BOS / EOS) and the geometric mean probability of every chosen token.
    fn generate_scored(&self, rgb: &RgbImage) -> Result<(Vec<i64>, f64)> {
        let (vision, rows, cols, dim) = self.encode(rgb)?;
        let m = rows * cols;
        let (cos, sin) = rope_tables(rows, cols, 1, 0);
        let vision_t = Tensor::from_array((vec![1i64, m as i64, dim as i64], vision))
            .map_err(|e| anyhow!("Hayai vision tokens: {e}"))?;
        let past0 = empty_tensor(vec![N_KV, 1, KV_HEADS, 0, D_HEAD])?;
        let mut dec = self
            .decoder
            .lock()
            .map_err(|_| anyhow!("Hayai decoder session poisoned"))?;
        let mask_n = (m + 1) as i64;
        let (mut logits, mut past_shape, mut past) = run_decoder(
            &mut dec,
            vision_t,
            BOS_ID,
            m + 1,
            cos,
            sin,
            vec![1, 1, mask_n, mask_n],
            prefill_mask(m),
            past0,
        )?;
        let mut out: Vec<i64> = Vec::new();
        let mut log_probs: Vec<f64> = Vec::new();
        for step in 1..=self.max_new_tokens {
            let (best, lp) = argmax_log_prob(&logits);
            log_probs.push(lp);
            let token = best as i64;
            if token == EOS_ID || token == PAD_ID {
                break;
            }
            out.push(token);
            if step == self.max_new_tokens {
                break;
            }
            let (cos, sin) = rope_tables(0, 0, 1, step);
            let length = past_shape[3];
            let past_t = Tensor::from_array((past_shape.clone(), past))
                .map_err(|e| anyhow!("Hayai past: {e}"))?;
            let empty = empty_tensor(vec![1, 0, dim as i64])?;
            let (l, ps, p) = run_decoder(
                &mut dec,
                empty,
                token,
                1,
                cos,
                sin,
                vec![1, 1, 1, length + 1],
                vec![0f32; (length + 1) as usize],
                past_t,
            )?;
            logits = l;
            past_shape = ps;
            past = p;
        }
        let confidence = if log_probs.is_empty() {
            0.0
        } else {
            (log_probs.iter().sum::<f64>() / log_probs.len() as f64).exp()
        };
        Ok((out, confidence))
    }

    /// Text of one region crop, trimmed. Like `HayaiOCRProvider`, a read the model is unsure of
    /// (below 0.5) is tried again with the crop turned 180 degrees and replaced when that read is
    /// sure and at least 0.2 surer.
    pub fn recognize(&self, crop: &image::RgbImage) -> Result<String> {
        if crop.width() == 0 || crop.height() == 0 {
            return Ok(String::new());
        }
        let (ids, confidence) = self.generate_scored(crop)?;
        let mut text = self.tokenizer.decode(&ids).trim().to_string();
        if confidence < HAYAI_LOW_CONFIDENCE {
            let turned = image::imageops::rotate180(crop);
            let (tids, tconf) = self.generate_scored(&turned)?;
            let ttext = self.tokenizer.decode(&tids).trim().to_string();
            if !ttext.is_empty()
                && tconf >= HAYAI_LOW_CONFIDENCE
                && tconf >= confidence + HAYAI_ROTATED_MARGIN
            {
                text = ttext;
            }
        }
        Ok(text)
    }
}

// =============================================================================================
// RapidOCR (PP-OCR manga detector + manga / Korean recognizers)
// =============================================================================================

const DET_LIMIT_SIDE: f64 = 960.0;
const DET_THRESH: f32 = 0.15;
const DET_BOX_THRESH: f32 = 0.25;
const DET_UNCLIP_RATIO: f32 = 1.4;
const DET_MIN_SIZE: f32 = 3.0;
const DET_MAX_CANDIDATES: usize = 1000;
const DET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const DET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const REC_HEIGHT: usize = 48;
const REC_MIN_WIDTH: usize = 320;
/// `_RAPIDOCR_MIN_SCORE`: lines read less surely are dropped.
const RAPID_MIN_SCORE: f32 = 0.5;
/// `_RAPIDOCR_REREAD_SCORE`: with two readers, lines the first reads below this are read again.
const RAPID_REREAD_SCORE: f32 = 0.9;

/// How a RapidOCR engine detects lines and feeds its models.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RapidParams {
    /// `det_limit_side_len` and whether it is a minimum (`limit_type` min) or a maximum.
    limit_side: f64,
    limit_min: bool,
    mean: [f32; 3],
    std: [f32; 3],
    thresh: f32,
    box_thresh: f32,
    unclip_ratio: f32,
    /// `use_dilation`: the binary map dilated with a 2 x 2 kernel.
    dilation: bool,
    /// Channels in B, G, R order (the PP-OCR models get PySide6's BGR image); else as R, G, B.
    bgr: bool,
    /// rapidocr's own page handling (max side 2000, min side 30, letterbox, top-to-bottom line order).
    builtin: bool,
}

/// `ppocr_engine.ENGINE_KWARGS`: the PP-OCR detectors, on the BGR image.
const PPOCR_PARAMS: RapidParams = RapidParams {
    limit_side: DET_LIMIT_SIDE,
    limit_min: false,
    mean: DET_MEAN,
    std: DET_STD,
    thresh: DET_THRESH,
    box_thresh: DET_BOX_THRESH,
    unclip_ratio: DET_UNCLIP_RATIO,
    dilation: false,
    bgr: true,
    builtin: false,
};

/// `RapidOCR()` with rapidocr_onnxruntime 1.4's config.yaml. PySide6 hands it the RGB image
/// (`cv2.cvtColor(image, cv2.COLOR_BGR2RGB)`), so the models see R, G, B in that order.
const BUILTIN_PARAMS: RapidParams = RapidParams {
    limit_side: 736.0,
    limit_min: true,
    mean: [0.5, 0.5, 0.5],
    std: [0.5, 0.5, 0.5],
    thresh: 0.3,
    box_thresh: 0.5,
    unclip_ratio: 1.6,
    dilation: true,
    bgr: false,
    builtin: true,
};
/// config.yaml Global: `max_side_len`, `min_side_len`, `min_height`, `width_height_ratio`.
const BUILTIN_MAX_SIDE: u32 = 2000;
const BUILTIN_MIN_SIDE: u32 = 30;
const BUILTIN_MIN_HEIGHT: u32 = 30;
const BUILTIN_WIDTH_HEIGHT_RATIO: u32 = 8;
/// Cls: `cls_image_shape` [3, 48, 192], `cls_thresh` 0.9, labels ['0', '180'].
const CLS_HEIGHT: usize = 48;
const CLS_WIDTH: usize = 192;
const CLS_THRESH: f32 = 0.9;

/// One connected component of the binary map: inclusive pixel bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Component {
    pub(crate) x0: usize,
    pub(crate) y0: usize,
    pub(crate) x1: usize,
    pub(crate) y1: usize,
}

/// 8-neighbour connected components of `binary` (`w * h`, row-major), in scan order.
pub(crate) fn connected_components(binary: &[bool], w: usize, h: usize) -> Vec<Component> {
    let mut seen = vec![false; w * h];
    let mut out = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..w * h {
        if !binary[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut comp = Component {
            x0: start % w,
            y0: start / w,
            x1: start % w,
            y1: start / w,
        };
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            comp.x0 = comp.x0.min(x);
            comp.x1 = comp.x1.max(x);
            comp.y0 = comp.y0.min(y);
            comp.y1 = comp.y1.max(y);
            let ylo = y.saturating_sub(1);
            let yhi = (y + 1).min(h - 1);
            let xlo = x.saturating_sub(1);
            let xhi = (x + 1).min(w - 1);
            for ny in ylo..=yhi {
                for nx in xlo..=xhi {
                    let j = ny * w + nx;
                    if binary[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        out.push(comp);
    }
    out
}

/// The DB unclip of an axis-aligned box (`[x0, y0, x1, y1]`): every side moves out by
/// `area * ratio / perimeter` (what the round-joined polygon offset gives a rectangle).
fn unclip_box(b: [f32; 4], ratio: f32) -> Option<[f32; 4]> {
    let w = b[2] - b[0];
    let h = b[3] - b[1];
    let area = w * h;
    let perimeter = 2.0 * (w + h);
    if area <= 0.0 || perimeter <= 0.0 {
        return None;
    }
    let d = area * ratio / perimeter;
    Some([b[0] - d, b[1] - d, b[2] + d, b[3] + d])
}

/// DB post-processing of a probability map (`w * h`): boxes `[x0, y0, x1, y1]` in map pixels.
#[cfg(test)]
fn db_boxes(prob: &[f32], w: usize, h: usize, thresh: f32, box_thresh: f32, unclip_ratio: f32) -> Vec<[f32; 4]> {
    db_boxes_with(prob, w, h, thresh, box_thresh, unclip_ratio, false)
}

/// `cv2.dilate` with a 2 x 2 kernel (anchor at its centre, (1, 1)): a pixel is set when it or its
/// left, upper or upper-left neighbour is.
fn dilate_2x2(binary: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let at = |xx: usize, yy: usize| binary[yy * w + xx];
            out[y * w + x] = at(x, y)
                || (x > 0 && at(x - 1, y))
                || (y > 0 && at(x, y - 1))
                || (x > 0 && y > 0 && at(x - 1, y - 1));
        }
    }
    out
}

/// [`db_boxes`] with rapidocr's optional dilation of the binary map.
fn db_boxes_with(prob: &[f32], w: usize, h: usize, thresh: f32, box_thresh: f32, unclip_ratio: f32, dilation: bool) -> Vec<[f32; 4]> {
    let binary: Vec<bool> = prob.iter().map(|&p| p > thresh).collect();
    let binary = if dilation { dilate_2x2(&binary, w, h) } else { binary };
    let mut out = Vec::new();
    for comp in connected_components(&binary, w, h).into_iter().take(DET_MAX_CANDIDATES) {
        let bw = (comp.x1 - comp.x0) as f32;
        let bh = (comp.y1 - comp.y0) as f32;
        if bw.min(bh) < DET_MIN_SIZE {
            continue;
        }
        // rapidocr's "fast" box score: the mean probability inside the box
        let mut sum = 0f64;
        let mut count = 0usize;
        for y in comp.y0..=comp.y1 {
            for x in comp.x0..=comp.x1 {
                sum += prob[y * w + x] as f64;
                count += 1;
            }
        }
        let score = if count > 0 { (sum / count as f64) as f32 } else { 0.0 };
        if score < box_thresh {
            continue;
        }
        let raw = [comp.x0 as f32, comp.y0 as f32, comp.x1 as f32, comp.y1 as f32];
        let b = match unclip_box(raw, unclip_ratio) {
            Some(b) => b,
            None => continue,
        };
        if (b[2] - b[0]).min(b[3] - b[1]) < DET_MIN_SIZE + 2.0 {
            continue;
        }
        out.push(b);
    }
    out
}

/// Reading order of boxes `[x0, y0, x1, y1]`: when most are taller than wide the crop is vertical
/// Japanese (columns right to left, each top to bottom), else lines top to bottom, each left to right.
fn reading_order(boxes: &[[f32; 4]]) -> Vec<usize> {
    let n = boxes.len();
    if n == 0 {
        return Vec::new();
    }
    let vertical = boxes.iter().filter(|b| b[3] - b[1] > b[2] - b[0]).count() * 2 > n;
    // band axis: x for columns, y for lines; the other axis orders boxes inside a band
    let (lo, hi, inner) = if vertical { (0, 2, 1) } else { (1, 3, 0) };
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| {
        let ca = boxes[a][lo] + boxes[a][hi];
        let cb = boxes[b][lo] + boxes[b][hi];
        let ord = ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal);
        if vertical {
            ord.reverse()
        } else {
            ord
        }
    });
    let mut groups: Vec<(f32, f32, Vec<usize>)> = Vec::new();
    for i in idx {
        let (a0, a1) = (boxes[i][lo], boxes[i][hi]);
        let mut placed = false;
        if let Some(g) = groups.last_mut() {
            let overlap = a1.min(g.1) - a0.max(g.0);
            let narrow = (a1 - a0).min(g.1 - g.0).max(1e-3);
            if overlap >= 0.5 * narrow {
                g.0 = g.0.min(a0);
                g.1 = g.1.max(a1);
                g.2.push(i);
                placed = true;
            }
        }
        if !placed {
            groups.push((a0, a1, vec![i]));
        }
    }
    let mut out = Vec::with_capacity(n);
    for (_, _, mut members) in groups {
        members.sort_by(|&a, &b| {
            boxes[a][inner]
                .partial_cmp(&boxes[b][inner])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out.extend(members);
    }
    out
}

/// rapidocr's detector resize (`limit_type` max, 960): sides multiples of 32, at least 32.
#[cfg(test)]
fn det_size(w: u32, h: u32) -> (u32, u32) {
    det_size_for(w, h, DET_LIMIT_SIDE, false)
}

/// `DetPreProcess.resize`: scaled so the longest side is at most `limit` (`limit_type` max) or the
/// shortest at least `limit` (min), then each side rounded to a multiple of 32 (at least 32).
fn det_size_for(w: u32, h: u32, limit: f64, limit_min: bool) -> (u32, u32) {
    let ratio = if limit_min {
        let min_side = w.min(h).max(1) as f64;
        if min_side < limit { limit / min_side } else { 1.0 }
    } else {
        let max_side = w.max(h) as f64;
        if max_side > limit { limit / max_side } else { 1.0 }
    };
    let rh = (h as f64 * ratio).trunc();
    let rw = (w as f64 * ratio).trunc();
    let rh = (round_half_even(rh / 32.0) * 32.0).max(32.0) as u32;
    let rw = (round_half_even(rw / 32.0) * 32.0).max(32.0) as u32;
    (rw, rh)
}

/// CTC greedy decode of `[steps, classes]` probabilities over `labels` (blank at 0): blanks and
/// repeats dropped; the score is the mean probability of the kept characters (0 when none).
fn ctc_decode(probs: &[f32], steps: usize, classes: usize, labels: &[String]) -> (String, f32) {
    if classes == 0 || probs.len() < steps * classes {
        return (String::new(), 0.0);
    }
    // The PP-OCR exports end in a softmax; logits are normalised here just in case.
    let needs_softmax = probs[..steps * classes].iter().any(|&v| !(-1e-3..=1.0 + 1e-3).contains(&v));
    let mut text = String::new();
    let mut scores: Vec<f32> = Vec::new();
    let mut prev = usize::MAX;
    for t in 0..steps {
        let row = &probs[t * classes..(t + 1) * classes];
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        let p = if needs_softmax {
            let sum: f32 = row.iter().map(|&v| (v - best_v).exp()).sum();
            1.0 / sum
        } else {
            best_v
        };
        if best != 0 && best != prev {
            if let Some(s) = labels.get(best) {
                text.push_str(s);
                scores.push(p);
            }
        }
        prev = best;
    }
    let score = if scores.is_empty() {
        0.0
    } else {
        scores.iter().sum::<f32>() / scores.len() as f32
    };
    (text, score)
}

/// One YAML scalar of a block list item (`- value`): single-quoted, double-quoted or plain.
fn yaml_scalar(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        return s[1..s.len() - 1].replace("''", "'");
    }
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let inner = &s[1..s.len() - 1];
        let mut out = String::new();
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c != '\\' {
                out.push(c);
                continue;
            }
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('0') => out.push('\0'),
                Some(' ') => out.push(' '),
                Some('_') => out.push('\u{a0}'),
                Some(e @ ('x' | 'u' | 'U')) => {
                    let len = match e {
                        'x' => 2,
                        'u' => 4,
                        _ => 8,
                    };
                    let hex: String = chars.by_ref().take(len).collect();
                    if let Some(ch) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                        out.push(ch);
                    }
                }
                Some(other) => out.push(other),
                None => out.push('\\'),
            }
        }
        return out;
    }
    s.to_string()
}

/// `PostProcess.character_dict` of a PaddleX `inference.yml` (a block list, one item per line).
fn parse_yml_character_dict(text: &str) -> Result<Vec<String>> {
    let mut lines = text.lines();
    let mut found = false;
    for line in lines.by_ref() {
        let t = line.trim();
        if t == "character_dict:" {
            found = true;
            break;
        }
        if t.starts_with("character_dict:") {
            return Err(anyhow!("inline character_dict lists are not supported"));
        }
    }
    if !found {
        return Err(anyhow!("no PostProcess.character_dict in the yml file"));
    }
    let mut out = Vec::new();
    for line in lines {
        let line = line.trim_end_matches('\r');
        let t = line.trim_start();
        if t.is_empty() {
            continue;
        }
        if t == "-" {
            out.push(String::new());
        } else if let Some(rest) = t.strip_prefix("- ") {
            out.push(yaml_scalar(rest));
        } else {
            break;
        }
    }
    if out.is_empty() {
        return Err(anyhow!("empty character_dict in the yml file"));
    }
    Ok(out)
}

/// A recognizer's characters: PaddleX yml, a `preprocessor_config.json` (`character_list`, with the CTC blank first and
/// the space last: both are added by [`ctc_labels`]) or a plain dict file (one per line).
fn load_characters(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).map_err(|e| anyhow!("cannot read {}: {e}", path.display()))?;
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".yml") || lower.ends_with(".yaml") {
        parse_yml_character_dict(&text)
    } else if lower.ends_with(".json") {
        let config: serde_json::Value = serde_json::from_str(&text)?;
        let listed = config["character_list"].as_array().ok_or_else(|| anyhow!("no character_list in {}", path.display()))?;
        let mut listed: Vec<String> = listed.iter().skip(1).map(|c| c.as_str().unwrap_or("").to_string()).collect();
        if listed.last().is_some_and(|c| c == " ") {
            listed.pop();
        }
        Ok(listed)
    } else {
        Ok(text.lines().map(|l| l.trim_end_matches('\r').to_string()).collect())
    }
}

/// rapidocr's recognizer input: BGR, height 48, width by aspect ratio (at least 320, padded with 0),
/// `(x / 255 - 0.5) / 0.5`. Returns `(data [3 * 48 * W], W)`.
#[cfg(test)]
fn rec_input(img: &RgbImage) -> (Vec<f32>, usize) {
    rec_input_order(img, true)
}

/// [`rec_input`] with the channel order chosen (`bgr` false: R, G, B as given).
fn rec_input_order(img: &RgbImage, bgr: bool) -> (Vec<f32>, usize) {
    let (w, h) = img.dimensions();
    let ratio = w as f64 / h.max(1) as f64;
    let max_wh = (REC_MIN_WIDTH as f64 / REC_HEIGHT as f64).max(ratio);
    let img_w = ((REC_HEIGHT as f64 * max_wh) as usize).max(1);
    let want = (REC_HEIGHT as f64 * ratio).ceil() as usize;
    let resized_w = want.clamp(1, img_w);
    let resized = image::imageops::resize(img, resized_w as u32, REC_HEIGHT as u32, FilterType::Triangle);
    let plane = REC_HEIGHT * img_w;
    let mut data = vec![0f32; plane * 3];
    for (x, y, p) in resized.enumerate_pixels() {
        let i = y as usize * img_w + x as usize;
        // BGR: the PaddleOCR convention the models were trained with
        let (c0, c2) = if bgr { (p[2], p[0]) } else { (p[0], p[2]) };
        data[i] = (c0 as f32 / 255.0 - 0.5) / 0.5;
        data[plane + i] = (p[1] as f32 / 255.0 - 0.5) / 0.5;
        data[2 * plane + i] = (c2 as f32 / 255.0 - 0.5) / 0.5;
    }
    (data, img_w)
}

/// The line classifier's input (`TextClassifier.resize_norm_img`, [3, 48, 192]): height 48, width
/// `ceil(48 * w / h)` capped at 192, `(x / 255 - 0.5) / 0.5`, zero padded on the right. Channels
/// as given (PySide6 hands the built-in engine an RGB image).
fn cls_input(img: &RgbImage) -> Vec<f32> {
    let (w, h) = img.dimensions();
    let ratio = w as f64 / h.max(1) as f64;
    let want = (CLS_HEIGHT as f64 * ratio).ceil() as usize;
    let resized_w = want.clamp(1, CLS_WIDTH);
    let resized = image::imageops::resize(img, resized_w as u32, CLS_HEIGHT as u32, FilterType::Triangle);
    let plane = CLS_HEIGHT * CLS_WIDTH;
    let mut data = vec![0f32; plane * 3];
    for (x, y, p) in resized.enumerate_pixels() {
        let i = y as usize * CLS_WIDTH + x as usize;
        for c in 0..3 {
            data[c * plane + i] = (p[c] as f32 / 255.0 - 0.5) / 0.5;
        }
    }
    data
}

/// rapidocr's `sorted_boxes` on boxes `[x0, y0, x1, y1]`: by top, then left; a box less than 10
/// pixels lower than the one before and to its left moves in front of it (one line, left to right).
fn sorted_boxes(boxes: &[[u32; 4]]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..boxes.len()).collect();
    idx.sort_by_key(|&i| (boxes[i][1], boxes[i][0]));
    for i in 0..idx.len().saturating_sub(1) {
        let mut j = i as isize;
        while j >= 0 {
            let (a, b) = (boxes[idx[j as usize]], boxes[idx[j as usize + 1]]);
            if (b[1] as i64 - a[1] as i64).abs() < 10 && b[0] < a[0] {
                idx.swap(j as usize, j as usize + 1);
                j -= 1;
            } else {
                break;
            }
        }
    }
    idx
}

/// rapidocr's `reduce_max_side` / `increase_min_side`: the size scaled so the longest side is at
/// most 2000 and the shortest at least 30, each side rounded to a multiple of 32.
fn builtin_page_size(w: u32, h: u32) -> (u32, u32) {
    let round32 = |v: f64| (round_half_even(v.trunc() / 32.0) * 32.0).max(32.0) as u32;
    let (mut w2, mut h2) = (w, h);
    if w2.max(h2) > BUILTIN_MAX_SIDE {
        let ratio = BUILTIN_MAX_SIDE as f64 / w2.max(h2) as f64;
        (w2, h2) = (round32(w2 as f64 * ratio), round32(h2 as f64 * ratio));
    }
    if w2.min(h2) < BUILTIN_MIN_SIDE {
        let ratio = BUILTIN_MIN_SIDE as f64 / w2.min(h2).max(1) as f64;
        (w2, h2) = (round32(w2 as f64 * ratio), round32(h2 as f64 * ratio));
    }
    (w2, h2)
}

/// `maybe_add_letterbox`: rows of black added above and below a line that is low (30 pixels or
/// less) or more than 8 times as wide as high. Returns the rows added on each side.
fn builtin_letterbox(w: u32, h: u32) -> u32 {
    if h > BUILTIN_MIN_HEIGHT && w as f64 / h.max(1) as f64 <= BUILTIN_WIDTH_HEIGHT_RATIO as f64 {
        return 0;
    }
    let new_h = (w / BUILTIN_WIDTH_HEIGHT_RATIO).max(BUILTIN_MIN_HEIGHT) * 2;
    (new_h as i64 - h as i64).unsigned_abs() as u32 / 2
}

fn is_hangul(c: char) -> bool {
    ('가'..='힣').contains(&c) || ('ᄀ'..='ᇿ').contains(&c) || ('㄰'..='㆏').contains(&c)
}

/// `_reread`'s test: a Korean read replaces the first one when it is mostly Hangul and surer.
fn korean_read_wins(text: &str, score: f32, first_score: f32) -> bool {
    let hangul = text.chars().filter(|&c| is_hangul(c)).count();
    let letters = text.chars().filter(|c| c.is_alphanumeric()).count();
    hangul > 0 && hangul * 2 >= letters && score > first_score
}

struct Recognizer {
    session: Mutex<Session>,
    input: String,
    /// blank + dict characters + space
    labels: Vec<String>,
    bgr: bool,
}

fn first_input(session: &Session) -> String {
    session
        .inputs
        .first()
        .map(|i| i.name.clone())
        .unwrap_or_else(|| "x".into())
}

/// blank + `characters` + space (`CTCLabelDecode.get_character`).
fn ctc_labels(characters: Vec<String>, source: &str) -> Result<Vec<String>> {
    let mut labels = vec![String::from("blank")];
    labels.extend(characters);
    labels.push(String::from(" "));
    if labels.len() < 10 {
        return Err(anyhow!("RapidOCR character list of {source} is too small"));
    }
    Ok(labels)
}

impl Recognizer {
    fn load(model: &Path, dict: &Path) -> Result<Self> {
        let session = build_session(model)?;
        let input = first_input(&session);
        let labels = ctc_labels(load_characters(dict)?, &dict.display().to_string())?;
        Ok(Self {
            session: Mutex::new(session),
            input,
            labels,
            bgr: true,
        })
    }

    /// A recognizer whose CTC classes are given whole (index 0 the blank), e.g. Qota-OCR's
    /// `character_list`.
    fn load_with_labels(model: &Path, labels: Vec<String>) -> Result<Self> {
        let session = build_session(model)?;
        let input = first_input(&session);
        Ok(Self {
            session: Mutex::new(session),
            input,
            labels,
            bgr: true,
        })
    }

    /// A recognizer whose characters are in the model's metadata (`character`, one per line), as
    /// rapidocr reads them for its own models (`OrtInferSession.get_character_list`).
    fn load_with_metadata(model: &Path, bgr: bool) -> Result<Self> {
        let session = build_session(model)?;
        let input = first_input(&session);
        let characters: Vec<String> = {
            let meta = session.metadata().map_err(|e| anyhow!("RapidOCR recognizer metadata: {e}"))?;
            let text = meta
                .custom("character")
                .map_err(|e| anyhow!("RapidOCR recognizer metadata: {e}"))?
                .ok_or_else(|| anyhow!("{} has no character list in its metadata", model.display()))?;
            text.lines().map(String::from).collect()
        };
        let labels = ctc_labels(characters, &model.display().to_string())?;
        Ok(Self {
            session: Mutex::new(session),
            input,
            labels,
            bgr,
        })
    }

    fn read(&self, img: &RgbImage) -> Result<(String, f32)> {
        let (data, w) = rec_input_order(img, self.bgr);
        let t = Tensor::from_array((vec![1i64, 3, REC_HEIGHT as i64, w as i64], data))
            .map_err(|e| anyhow!("RapidOCR recognizer input: {e}"))?;
        let key = self.input.as_str();
        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow!("RapidOCR recognizer poisoned"))?;
        let outputs = session
            .run(ort::inputs![key => t])
            .map_err(|e| anyhow!("RapidOCR recognizer failed: {e}"))?;
        let (shape, probs) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("RapidOCR recognizer output: {e}"))?;
        let dims: Vec<i64> = shape.iter().copied().collect();
        if dims.len() != 3 || dims[1] <= 0 || dims[2] <= 0 {
            return Err(anyhow!("unexpected RapidOCR recognizer output shape {dims:?}"));
        }
        Ok(ctc_decode(probs, dims[1] as usize, dims[2] as usize, &self.labels))
    }
}

/// rapidocr's 180-degree line classifier (`TextClassifier`).
struct Classifier {
    session: Mutex<Session>,
    input: String,
}

impl Classifier {
    fn load(model: &Path) -> Result<Self> {
        let session = build_session(model)?;
        let input = first_input(&session);
        Ok(Self { session: Mutex::new(session), input })
    }

    /// The line turned 180 degrees when the classifier says '180' with a score over 0.9.
    fn upright(&self, img: RgbImage) -> Result<RgbImage> {
        let t = Tensor::from_array((vec![1i64, 3, CLS_HEIGHT as i64, CLS_WIDTH as i64], cls_input(&img)))
            .map_err(|e| anyhow!("RapidOCR classifier input: {e}"))?;
        let key = self.input.as_str();
        let probs: Vec<f32> = {
            let mut session = self.session.lock().map_err(|_| anyhow!("RapidOCR classifier poisoned"))?;
            let outputs = session
                .run(ort::inputs![key => t])
                .map_err(|e| anyhow!("RapidOCR classifier failed: {e}"))?;
            let (_, d) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("RapidOCR classifier output: {e}"))?;
            d.to_vec()
        };
        Ok(if cls_turns(&probs) { image::imageops::rotate180(&img) } else { img })
    }
}

/// `ClsPostProcess` + the turn test: argmax over ['0', '180'], turned when '180' scores over 0.9.
fn cls_turns(probs: &[f32]) -> bool {
    probs.len() >= 2 && probs[1] > probs[0] && probs[1] > CLS_THRESH
}

pub struct RapidOcr {
    det: Mutex<Session>,
    det_input: String,
    recognizers: Vec<Recognizer>,
    params: RapidParams,
    classifier: Option<Classifier>,
}

impl RapidOcr {
    /// rapidocr_language `builtin`: the package's own PP-OCRv4 detector, reader (characters in its
    /// metadata) and 180-degree classifier, run as `RapidOCR()` runs them on PySide6's RGB image.
    pub fn load_builtin(det: &Path, rec: &Path, cls: &Path) -> Result<Self> {
        let det_session = build_session(det)?;
        let det_input = first_input(&det_session);
        Ok(Self {
            det: Mutex::new(det_session),
            det_input,
            recognizers: vec![Recognizer::load_with_metadata(rec, BUILTIN_PARAMS.bgr)?],
            params: BUILTIN_PARAMS,
            classifier: Some(Classifier::load(cls)?),
        })
    }

    /// `recognizers`: one or two (rec model, dict file) pairs; a dict ending in .yml/.yaml is read as
    /// PaddleX yml. With two (manga + korean, PySide6's "auto" with ja/zh + ko hints) the first reads
    /// every line; when some lines score below 0.9 those are read again with the second, and a mostly
    /// Hangul read with a higher score replaces the first (all lines are re-read once any was replaced).
    pub fn load(det: &Path, recognizers: &[(PathBuf, PathBuf)]) -> Result<Self> {
        if recognizers.is_empty() {
            return Err(anyhow!("RapidOCR needs a recognizer model"));
        }
        let det_session = build_session(det)?;
        let det_input = det_session
            .inputs
            .first()
            .map(|i| i.name.clone())
            .unwrap_or_else(|| "x".into());
        let mut recs = Vec::with_capacity(recognizers.len());
        for (model, dict) in recognizers.iter().take(2) {
            recs.push(Recognizer::load(model, dict)?);
        }
        Ok(Self {
            det: Mutex::new(det_session),
            det_input,
            recognizers: recs,
            params: PPOCR_PARAMS,
            classifier: None,
        })
    }

    /// Text line boxes `[x0, y0, x1, y1]` (crop pixels) in reading order (rapidocr's top-to-bottom
    /// order for the built-in engine).
    pub(crate) fn detect_lines(&self, crop: &RgbImage) -> Result<Vec<[u32; 4]>> {
        let p = self.params;
        let (w, h) = crop.dimensions();
        let (rw, rh) = det_size_for(w, h, p.limit_side, p.limit_min);
        let resized = image::imageops::resize(crop, rw, rh, FilterType::Triangle);
        let plane = (rw * rh) as usize;
        let mut data = vec![0f32; plane * 3];
        for (i, px) in resized.pixels().enumerate() {
            // BGR with the mean / std in that order for the PP-OCR models (rapidocr's DB preprocessing)
            let ch = if p.bgr { [px[2], px[1], px[0]] } else { [px[0], px[1], px[2]] };
            for c in 0..3 {
                data[c * plane + i] = (ch[c] as f32 / 255.0 - p.mean[c]) / p.std[c];
            }
        }
        let t = Tensor::from_array((vec![1i64, 3, rh as i64, rw as i64], data))
            .map_err(|e| anyhow!("RapidOCR detector input: {e}"))?;
        let key = self.det_input.as_str();
        let (dims, prob): (Vec<i64>, Vec<f32>) = {
            let mut session = self.det.lock().map_err(|_| anyhow!("RapidOCR detector poisoned"))?;
            let outputs = session
                .run(ort::inputs![key => t])
                .map_err(|e| anyhow!("RapidOCR detector failed: {e}"))?;
            let (shape, d) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("RapidOCR detector output: {e}"))?;
            (shape.iter().copied().collect(), d.to_vec())
        };
        if dims.len() < 2 {
            return Err(anyhow!("unexpected RapidOCR detector output shape {dims:?}"));
        }
        let mh = dims[dims.len() - 2].max(0) as usize;
        let mw = dims[dims.len() - 1].max(0) as usize;
        if mh == 0 || mw == 0 || prob.len() < mh * mw {
            return Err(anyhow!("unexpected RapidOCR detector output shape {dims:?}"));
        }
        let boxes = db_boxes_with(&prob[..mh * mw], mw, mh, p.thresh, p.box_thresh, p.unclip_ratio, p.dilation);
        let scale = |v: f32, map: usize, dest: u32| -> u32 {
            round_half_even(v as f64 / map as f64 * dest as f64).clamp(0.0, dest as f64) as u32
        };
        let mut scaled: Vec<[u32; 4]> = Vec::new();
        for b in boxes {
            let s = [scale(b[0], mw, w), scale(b[1], mh, h), scale(b[2], mw, w), scale(b[3], mh, h)];
            // rapidocr's filter_tag_det_res: drop boxes 3 pixels or less wide / high
            if s[2].saturating_sub(s[0]) <= 3 || s[3].saturating_sub(s[1]) <= 3 {
                continue;
            }
            scaled.push(s);
        }
        if p.builtin {
            return Ok(sorted_boxes(&scaled).into_iter().map(|i| scaled[i]).collect());
        }
        let as_f: Vec<[f32; 4]> = scaled
            .iter()
            .map(|b| [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32])
            .collect();
        Ok(reading_order(&as_f).into_iter().map(|i| scaled[i]).collect())
    }

    /// One line's text and its mean character score, with the first recognizer.
    pub(crate) fn read_line(&self, line: &RgbImage) -> Result<(String, f32)> {
        self.recognizers[0].read(line)
    }

    /// The built-in engine's page: resized to rapidocr's side limits, then letterboxed with black
    /// rows when it is a single low or very wide line (`RapidOCR.__call__`).
    fn builtin_page(crop: &RgbImage) -> RgbImage {
        let (w, h) = crop.dimensions();
        let (pw, ph) = builtin_page_size(w, h);
        let page = if (pw, ph) == (w, h) { crop.clone() } else { image::imageops::resize(crop, pw, ph, FilterType::Triangle) };
        let pad = builtin_letterbox(pw, ph);
        if pad == 0 {
            return page;
        }
        let mut out = RgbImage::new(pw, ph + 2 * pad);
        image::imageops::replace(&mut out, &page, 0, pad as i64);
        out
    }

    /// The image of one detected line as the recognizer reads it: a vertical line (at least 1.5 times
    /// as high as wide) turned 90 degrees counter-clockwise, as rapidocr does, then put upright by the
    /// classifier when the engine has one.
    fn line_image(&self, crop: &RgbImage, b: [u32; 4]) -> Result<RgbImage> {
        let line = image::imageops::crop_imm(crop, b[0], b[1], b[2] - b[0], b[3] - b[1]).to_image();
        let line = if line.height() as f32 / line.width().max(1) as f32 >= 1.5 {
            image::imageops::rotate270(&line)
        } else {
            line
        };
        match &self.classifier {
            Some(cls) => cls.upright(line),
            None => Ok(line),
        }
    }

    /// Every detected line of a crop with its box and the first recognizer's read (text, score).
    fn read_lines(&self, crop: &RgbImage) -> Result<Vec<([u32; 4], String, f32)>> {
        let mut out = Vec::new();
        if crop.width() == 0 || crop.height() == 0 {
            return Ok(out);
        }
        for b in self.detect_lines(crop)? {
            let (text, score) = self.recognizers[0].read(&self.line_image(crop, b)?)?;
            out.push((b, text, score));
        }
        Ok(out)
    }

    /// The text of one region crop: its lines read, those under 0.5 dropped, joined with no separator
    /// (what PySide6 does for ja / zh / ko when it joins the lines of an RT-DETR block).
    pub fn recognize(&self, crop: &image::RgbImage) -> Result<String> {
        if crop.width() == 0 || crop.height() == 0 {
            return Ok(String::new());
        }
        let page;
        let crop = if self.params.builtin {
            page = Self::builtin_page(crop);
            &page
        } else {
            crop
        };
        let mut images: Vec<RgbImage> = Vec::new();
        for b in self.detect_lines(crop)? {
            images.push(self.line_image(crop, b)?);
        }
        let first = &self.recognizers[0];
        let mut reads: Vec<(String, f32)> = Vec::with_capacity(images.len());
        for img in &images {
            reads.push(first.read(img)?);
        }
        if let Some(korean) = self.recognizers.get(1) {
            let low: Vec<usize> = (0..reads.len()).filter(|&i| reads[i].1 < RAPID_REREAD_SCORE).collect();
            let rest: Vec<usize> = (0..reads.len()).filter(|&i| reads[i].1 >= RAPID_REREAD_SCORE).collect();
            if !low.is_empty() {
                let mut replaced = 0usize;
                for &i in &low {
                    let (text, score) = korean.read(&images[i])?;
                    if korean_read_wins(&text, score, reads[i].1) {
                        reads[i] = (text, score);
                        replaced += 1;
                    }
                }
                // a Korean page: the first reader is sure of some Korean lines too
                if replaced > 0 {
                    for &i in &rest {
                        let (text, score) = korean.read(&images[i])?;
                        if korean_read_wins(&text, score, reads[i].1) {
                            reads[i] = (text, score);
                        }
                    }
                }
            }
        }
        let mut out = String::new();
        for (text, score) in reads {
            let t = text.trim();
            if score >= RAPID_MIN_SCORE && !t.is_empty() {
                out.push_str(t);
            }
        }
        Ok(out.trim().to_string())
    }
}

// =============================================================================================
// Qota-OCR / PP-OCRv5 Korean: one recognizer on the PP-OCRv6 manga detector's lines, joined
// =============================================================================================

/// Lines read less surely than this are dropped before joining (the Python side's threshold too).
const LINE_JOIN_MIN_SCORE: f32 = 0.5;

/// The CTC classes of Qota-OCR's `preprocessor_config.json`: its `character_list` as it is (index
/// 0 the blank, the last entry the space).
pub(crate) fn parse_qota_character_list(text: &str) -> Result<Vec<String>> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| anyhow!("bad Qota-OCR preprocessor_config.json: {e}"))?;
    let list = v
        .get("character_list")
        .and_then(|l| l.as_array())
        .ok_or_else(|| anyhow!("Qota-OCR preprocessor_config.json has no character_list"))?;
    let labels: Vec<String> = list
        .iter()
        .map(|c| c.as_str().map(String::from).ok_or_else(|| anyhow!("Qota-OCR character_list holds a non-string")))
        .collect::<Result<_>>()?;
    if labels.len() < 10 {
        return Err(anyhow!("Qota-OCR character_list is too small ({} entries)", labels.len()));
    }
    if labels.last().map(String::as_str) != Some(" ") {
        return Err(anyhow!("Qota-OCR character_list does not end with the space"));
    }
    Ok(labels)
}

/// True for ASCII letters / digits and Hangul syllables: the characters a line join puts a space
/// next to.
fn joins_with_space(c: char) -> bool {
    c.is_ascii_alphanumeric() || ('\u{AC00}'..='\u{D7A3}').contains(&c)
}

/// Horizontal lines in reading order (the Python side's `_reading_rows`): walked by top, a box joins
/// the first row whose vertical span overlaps it by at least half the shorter of the two heights (the
/// row's span grows to take it in), else starts a new row; rows stay in the order they were made (top
/// to bottom) and the boxes of a row go left to right. A detector can split one line into boxes a few
/// pixels apart, which a plain (top, left) sort would put on different lines.
fn reading_rows<T>(mut kept: Vec<([u32; 4], T, f32)>) -> Vec<([u32; 4], T, f32)> {
    kept.sort_by_key(|(b, _, _)| b[1]);
    let mut rows: Vec<(f64, f64, Vec<([u32; 4], T, f32)>)> = Vec::new();
    for item in kept {
        let (top, bottom) = (item.0[1] as f64, item.0[3] as f64);
        let row = rows.iter_mut().find(|(r0, r1, _)| {
            let overlap = r1.min(bottom) - r0.max(top);
            overlap >= 0.5 * (*r1 - *r0).min(bottom - top)
        });
        match row {
            Some((r0, r1, items)) => {
                *r0 = r0.min(top);
                *r1 = r1.max(bottom);
                items.push(item);
            }
            None => rows.push((top, bottom, vec![item])),
        }
    }
    rows.into_iter()
        .flat_map(|(_, _, mut items)| {
            items.sort_by_key(|(b, _, _)| b[0]);
            items
        })
        .collect()
}

/// The margin [`LineOcr`] adds on every side of a region crop before finding its lines (the Python
/// side's `LineOCRProvider.detect_text`): `max(8, round(0.15 * min(h, w)))` pixels, Python's round.
fn line_crop_pad(w: u32, h: u32) -> u32 {
    (round_half_even(0.15 * w.min(h) as f64) as u32).max(8)
}

/// `crop` with `pad` pixels on every side copied from its nearest edge pixel (cv2 BORDER_REPLICATE).
fn replicate_pad(crop: &RgbImage, pad: u32) -> RgbImage {
    let (w, h) = crop.dimensions();
    if w == 0 || h == 0 || pad == 0 {
        return crop.clone();
    }
    RgbImage::from_fn(w + 2 * pad, h + 2 * pad, |x, y| {
        let sx = (x as i64 - pad as i64).clamp(0, w as i64 - 1) as u32;
        let sy = (y as i64 - pad as i64).clamp(0, h as i64 - 1) as u32;
        *crop.get_pixel(sx, sy)
    })
}

/// One region's text from its read lines (`box [x0, y0, x1, y1]`, text, score), the rules the
/// Python side uses too:
/// 1. lines scoring under 0.5 or with no text are dropped;
/// 2. vertical when more than half the kept lines are at least 1.5 times as high as wide: ordered by
///    the box's right edge, right to left; otherwise in rows ([`reading_rows`]), top to bottom, each
///    row left to right;
/// 3. neighbours are joined with one space when the end of the first or the start of the second is an
///    ASCII letter / digit or a Hangul syllable, else with nothing;
/// 4. confidence is the mean score of the kept lines. No kept line: `None`.
pub(crate) fn join_lines(lines: &[([u32; 4], String, f32)]) -> Option<(String, f64)> {
    let mut kept: Vec<([u32; 4], &str, f32)> = lines
        .iter()
        .map(|(b, t, s)| (*b, t.trim(), *s))
        .filter(|(_, t, s)| *s >= LINE_JOIN_MIN_SCORE && !t.is_empty())
        .collect();
    if kept.is_empty() {
        return None;
    }
    let tall = kept
        .iter()
        .filter(|(b, _, _)| (b[3].saturating_sub(b[1])) as f64 >= 1.5 * (b[2].saturating_sub(b[0])) as f64)
        .count();
    if tall * 2 > kept.len() {
        kept.sort_by(|a, b| b.0[2].cmp(&a.0[2]));
    } else {
        kept = reading_rows(kept);
    }
    let mut text = String::new();
    for (_, t, _) in &kept {
        if let (Some(prev), Some(next)) = (text.chars().last(), t.chars().next()) {
            if joins_with_space(prev) || joins_with_space(next) {
                text.push(' ');
            }
        }
        text.push_str(t);
    }
    let confidence = kept.iter().map(|(_, _, s)| *s as f64).sum::<f64>() / kept.len() as f64;
    Some((text, confidence))
}

/// Qota-OCR (`qota-ocr`) and PP-OCRv5 Korean (`ppocrv5-korean`): the PP-OCRv6 manga detector finds the
/// lines of a region crop (RapidOCR's detector and settings), one PP-OCR recognizer reads each and
/// [`join_lines`] makes the region's text.
pub struct LineOcr {
    rapid: RapidOcr,
}

impl LineOcr {
    /// PP-OCRv5 Korean: the registered Korean reader (`inference.onnx` + its `inference.yml`).
    pub fn load_ppocrv5_korean(det: &Path, rec: &Path, yml: &Path) -> Result<Self> {
        Ok(Self { rapid: RapidOcr::load(det, &[(rec.to_path_buf(), yml.to_path_buf())])? })
    }

    /// Qota-OCR: its `model.onnx` with the classes of its `preprocessor_config.json`.
    pub fn load_qota(det: &Path, model: &Path, config: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(config).map_err(|e| anyhow!("cannot read {}: {e}", config.display()))?;
        let labels = parse_qota_character_list(&text)?;
        let det_session = build_session(det)?;
        let det_input = first_input(&det_session);
        Ok(Self {
            rapid: RapidOcr {
                det: Mutex::new(det_session),
                det_input,
                recognizers: vec![Recognizer::load_with_labels(model, labels)?],
                params: PPOCR_PARAMS,
                classifier: None,
            },
        })
    }

    /// The region's text and confidence, `None` when no line was read surely enough. The crop gets a
    /// replicated margin first ([`line_crop_pad`]): on a tight detector box the line detector misses a
    /// glyph touching the edge.
    pub fn recognize_scored(&self, crop: &RgbImage) -> Result<Option<(String, f64)>> {
        if crop.width() == 0 || crop.height() == 0 {
            return Ok(None);
        }
        let padded = replicate_pad(crop, line_crop_pad(crop.width(), crop.height()));
        Ok(join_lines(&self.rapid.read_lines(&padded)?))
    }

    pub fn recognize(&self, crop: &RgbImage) -> Result<String> {
        Ok(self.recognize_scored(crop)?.map(|(t, _)| t).unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real Hayai OCR v2.5 files on a real crop (`tests/fixtures/hayai_crop.png`, 768x128, so
    /// NaFlex keeps its size and no resize filter is involved), with the decoder's first step fed the
    /// empty `[24, 1, 2, 0, 64]` past-key-value tensor. PySide6's `hayai_ocr.HayaiOCR.generate_scored`
    /// on the same image and files gives the ids `[6158, 10088, 261, 2673]` ("こんにちは世界") with
    /// confidence 0.98768. CI's "Hayai OCR on a real crop" step downloads ONNX Runtime and the
    /// pinned model files (size + SHA-256 checked) for this test only; nothing is packaged.
    #[test]
    #[ignore = "needs GLOSSARION_TEST_ORT_LIB and GLOSSARION_TEST_MANGA_MODELS (CI downloads them)"]
    fn hayai_reads_a_real_crop_like_pyside6() {
        let lib = std::env::var("GLOSSARION_TEST_ORT_LIB").expect("GLOSSARION_TEST_ORT_LIB");
        let models = PathBuf::from(std::env::var("GLOSSARION_TEST_MANGA_MODELS").expect("GLOSSARION_TEST_MANGA_MODELS"));
        crate::manga_deps::load_ort_library_for_tests(Path::new(&lib)).unwrap();
        let spec = crate::manga::model_spec("hayai_ocr").unwrap();
        let file = |i: usize| models.join(spec.files[i].filename);
        let ocr = HayaiOcr::load(&file(0), &file(1), &file(2)).unwrap();
        let crop = image::load_from_memory(include_bytes!("../tests/fixtures/hayai_crop.png"))
            .unwrap()
            .to_rgb8();
        assert_eq!(naflex_size(crop.height() as usize, crop.width() as usize, DEFAULT_MAX_PATCHES), (128, 768));
        let (ids, confidence) = ocr.generate_scored(&crop).unwrap();
        assert_eq!(ids, vec![6158, 10088, 261, 2673]);
        assert!((confidence - 0.98768).abs() < 0.005, "confidence {confidence}");
        assert_eq!(ocr.tokenizer.decode(&ids).trim(), "こんにちは世界");
        assert_eq!(ocr.recognize(&crop).unwrap(), "こんにちは世界");
    }

    #[test]
    fn naflex_size_matches_python() {
        // expected values from src/hayai_ocr.py's naflex_size (max_patches 384)
        assert_eq!(naflex_size(100, 100, 384), (304, 304));
        assert_eq!(naflex_size(64, 300, 384), (144, 672));
        assert_eq!(naflex_size(500, 120, 384), (608, 160));
        assert_eq!(naflex_size(1000, 1000, 384), (304, 304));
        assert_eq!(naflex_size(17, 33, 384), (224, 432));
        assert_eq!(naflex_size(40, 2000, 384), (48, 2048));
        assert_eq!(naflex_size(3, 3, 384), (304, 304));
    }

    #[test]
    fn patchify_orders_dy_dx_channel() {
        // 304x304 stays the same size: 19x19 patches
        let mut img = RgbImage::new(304, 304);
        img.put_pixel(17, 1, image::Rgb([255, 0, 0]));
        let (pv, rows, cols) = patchify(&img, 384);
        assert_eq!((rows, cols), (19, 19));
        // patch (0, 1), dy 1, dx 1, channel 0
        let i = PATCH_DIM + (16 + 1) * 3;
        assert!((pv[i] - 1.0).abs() < 1e-6);
        assert!((pv[i + 1] + 1.0).abs() < 1e-6);
        assert!((pv[0] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn pixel_unshuffle_pads_and_orders_channels() {
        let feats: Vec<f32> = (0..9).map(|v| v as f32).collect();
        let (out, r, c) = pixel_unshuffle(&feats, 3, 3, 1);
        assert_eq!((r, c), (2, 2));
        assert_eq!(out, vec![0., 1., 3., 4., 2., 2., 5., 5., 6., 7., 6., 7., 8., 8., 8., 8.]);
        // two channels: channel c * 4 + dy * 2 + dx
        let (out, r, c) = pixel_unshuffle(&[1., 2., 3., 4.], 1, 2, 2);
        assert_eq!((r, c), (1, 1));
        assert_eq!(out, vec![1., 3., 1., 3., 2., 4., 2., 4.]);
    }

    #[test]
    fn rope_tables_for_a_one_by_two_grid() {
        let (cos, sin) = rope_tables(1, 2, 1, 0);
        assert_eq!(cos.len(), 3 * 32);
        let f = inv_freq();
        assert_eq!(f.len(), 16);
        assert!((f[0] - 1.0).abs() < 1e-7);
        assert!((f[1] - (1.0 / 10000f64.powf(2.0 / 32.0)) as f32).abs() < 1e-7);
        // token 0: (y 0, x 0) and BOS (t 0): all angles zero
        assert!(cos[..32].iter().all(|&v| (v - 1.0).abs() < 1e-7));
        assert!(cos[64..].iter().all(|&v| (v - 1.0).abs() < 1e-7));
        // token 1: (y 0, x 1): the y half is zero, the x half is the frequencies
        assert!(cos[32..48].iter().all(|&v| (v - 1.0).abs() < 1e-7));
        assert!((cos[48] - 1f32.cos()).abs() < 1e-6);
        assert!((sin[48] - 1f32.sin()).abs() < 1e-6);
        assert!((sin[49] - f[1].sin()).abs() < 1e-6);
        // a decode step at text position 3
        let (cos, _) = rope_tables(0, 0, 1, 3);
        assert_eq!(cos.len(), 32);
        assert!((cos[0] - 3f32.cos()).abs() < 1e-6);
        assert!((cos[16] - 3f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn prefill_mask_hides_bos_from_vision() {
        let m = prefill_mask(2);
        assert_eq!(m, vec![0., 0., NEG, 0., 0., NEG, 0., 0., 0.]);
    }

    fn token_of(bytes: &[u8]) -> String {
        let table: HashMap<u8, char> = bytes_to_unicode().into_iter().collect();
        bytes.iter().map(|b| table[b]).collect()
    }

    #[test]
    fn byte_level_decode_joins_split_utf8_and_skips_specials() {
        assert_eq!(token_of(b" "), "\u{120}");
        let a = "\u{3042}".as_bytes(); // E3 81 82
        let mut vocab = HashMap::new();
        vocab.insert("Hi".to_string(), 5);
        vocab.insert(format!("{}there", token_of(b" ")), 6);
        vocab.insert(token_of(&a[..2]), 7);
        vocab.insert(token_of(&a[2..]), 8);
        vocab.insert("<s>".to_string(), 9);
        let dec = ByteLevelDecoder::new(vocab, &[9]);
        assert_eq!(dec.decode(&[9, 5, 6, 7, 8, 9, 42]), "Hi there\u{3042}");

        // "!" is its own byte-level character
        assert_eq!(token_of(b"!"), "!");
        let json = r#"{"added_tokens": [{"id": 3, "content": "<pad>", "special": true}],
                       "model": {"vocab": {"Hi": 1, "!": 2}}}"#;
        let dec = ByteLevelDecoder::from_json_str(&json).unwrap();
        assert_eq!(dec.decode(&[1, 3, 2]), "Hi!");
    }

    #[test]
    fn argmax_log_prob_is_log_softmax() {
        let (i, lp) = argmax_log_prob(&[0.0, 2.0, 0.0]);
        assert_eq!(i, 1);
        let expected = -(1.0 + 2.0 * (-2.0f64).exp()).ln();
        assert!((lp - expected).abs() < 1e-9);
    }

    #[test]
    fn ctc_decode_drops_blanks_and_repeats() {
        let labels: Vec<String> = ["blank", "a", "b", " "].iter().map(|s| s.to_string()).collect();
        // steps: a a blank a b b
        let rows = [
            [0.1, 0.8, 0.1, 0.0],
            [0.1, 0.6, 0.3, 0.0],
            [0.9, 0.05, 0.05, 0.0],
            [0.1, 0.7, 0.2, 0.0],
            [0.0, 0.1, 0.9, 0.0],
            [0.0, 0.2, 0.8, 0.0],
        ];
        let probs: Vec<f32> = rows.iter().flatten().copied().collect();
        let (text, score) = ctc_decode(&probs, 6, 4, &labels);
        assert_eq!(text, "aab");
        assert!((score - (0.8 + 0.7 + 0.9) / 3.0).abs() < 1e-6);
        let (empty, s) = ctc_decode(&[1.0, 0.0, 0.0, 0.0], 1, 4, &labels);
        assert_eq!((empty.as_str(), s), ("", 0.0));
    }

    #[test]
    fn yml_character_dict_reader() {
        let text = "PreProcess:\n  - KeepKeys:\n      keep_keys:\n      - image\nPostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - \u{1100}\n  - ''''\n  - '#'\n  - :\n  - \\\n  - \"\\\"\"\n  - \"\\u3000\"\r\n  - ω\n";
        let chars = parse_yml_character_dict(text).unwrap();
        assert_eq!(chars, vec!["\u{1100}", "'", "#", ":", "\\", "\"", "\u{3000}", "ω"]);
        let text2 = "PostProcess:\n  character_dict:\n  - a\n  - b\nGlobal:\n  - c\n";
        assert_eq!(parse_yml_character_dict(text2).unwrap(), vec!["a", "b"]);
        assert!(parse_yml_character_dict("PostProcess:\n  name: x\n").is_err());
    }

    #[test]
    fn unclip_expands_every_side() {
        let b = unclip_box([0.0, 0.0, 10.0, 4.0], 1.4).unwrap();
        // area 40 * 1.4 / perimeter 28 = 2
        assert_eq!(b, [-2.0, -2.0, 12.0, 6.0]);
        assert!(unclip_box([1.0, 1.0, 1.0, 5.0], 1.4).is_none());
    }

    #[test]
    fn connected_components_use_eight_neighbours() {
        let map = [
            1, 1, 0, 0, 0,
            0, 0, 1, 0, 0,
            0, 0, 0, 0, 1,
            0, 0, 0, 0, 1,
        ];
        let binary: Vec<bool> = map.iter().map(|&v| v == 1).collect();
        let comps = connected_components(&binary, 5, 4);
        assert_eq!(
            comps,
            vec![
                Component { x0: 0, y0: 0, x1: 2, y1: 1 },
                Component { x0: 4, y0: 2, x1: 4, y1: 3 },
            ]
        );
    }

    #[test]
    fn db_boxes_threshold_score_and_unclip() {
        let (w, h) = (20usize, 12usize);
        let mut prob = vec![0f32; w * h];
        for y in 2..=8 {
            for x in 3..=15 {
                prob[y * w + x] = 0.9;
            }
        }
        let boxes = db_boxes(&prob, w, h, DET_THRESH, DET_BOX_THRESH, DET_UNCLIP_RATIO);
        assert_eq!(boxes.len(), 1);
        // 12 x 6 box: d = 72 * 1.4 / 36 = 2.8
        let b = boxes[0];
        assert!((b[0] - 0.2).abs() < 1e-4 && (b[3] - 10.8).abs() < 1e-4);
    }

    #[test]
    fn reading_order_vertical_columns_right_to_left() {
        // three tall columns; the right one is split into two boxes
        let boxes = [
            [10.0, 0.0, 20.0, 80.0],
            [60.0, 50.0, 70.0, 90.0],
            [35.0, 0.0, 45.0, 90.0],
            [60.0, 0.0, 70.0, 45.0],
        ];
        assert_eq!(reading_order(&boxes), vec![3, 1, 2, 0]);
    }

    #[test]
    fn reading_order_horizontal_lines_top_to_bottom() {
        let boxes = [
            [0.0, 40.0, 100.0, 55.0],
            [60.0, 0.0, 100.0, 15.0],
            [0.0, 20.0, 100.0, 35.0],
            [0.0, 2.0, 50.0, 14.0],
        ];
        assert_eq!(reading_order(&boxes), vec![3, 1, 2, 0]);
    }

    #[test]
    fn det_size_rounds_to_multiples_of_32() {
        // 80 / 32 = 2.5 rounds to even (2), 100 / 32 = 3.1 to 3
        assert_eq!(det_size(100, 80), (96, 64));
        assert_eq!(det_size(10, 10), (32, 32));
        assert_eq!(det_size(1920, 960), (960, 480));
        // 48 / 32 = 1.5 rounds to even (2)
        assert_eq!(det_size(48, 80), (64, 64));
    }

    #[test]
    fn builtin_detector_size_uses_the_736_minimum_side() {
        assert_eq!(det_size_for(100, 50, 736.0, true), (1472, 736));
        assert_eq!(det_size_for(1000, 800, 736.0, true), (992, 800));
        assert_eq!(det_size_for(100, 80, DET_LIMIT_SIDE, false), det_size(100, 80));
    }

    #[test]
    fn builtin_page_size_and_letterbox_follow_rapidocr() {
        // reduce_max_side: 2000 x 500 -> 62.5 rounds to even (62), 15.6 to 16
        assert_eq!(builtin_page_size(4000, 1000), (1984, 512));
        // increase_min_side: 150 x 30 -> 160 x 32
        assert_eq!(builtin_page_size(100, 20), (160, 32));
        assert_eq!(builtin_page_size(300, 200), (300, 200));
        assert_eq!(builtin_letterbox(160, 32), 0);
        // wider than 8:1 -> max(400 / 8, 30) * 2 = 100 rows, (100 - 40) / 2 on each side
        assert_eq!(builtin_letterbox(400, 40), 30);
        // 30 rows or less -> max(12, 30) * 2 = 60, (60 - 30) / 2
        assert_eq!(builtin_letterbox(100, 30), 15);
    }

    #[test]
    fn sorted_boxes_reads_one_line_left_to_right() {
        let boxes = [[50, 0, 90, 20], [0, 5, 40, 25], [0, 100, 40, 120]];
        assert_eq!(sorted_boxes(&boxes), vec![1, 0, 2]);
        assert!(sorted_boxes(&[]).is_empty());
    }

    #[test]
    fn dilation_grows_right_and_down() {
        let mut b = vec![false; 9];
        b[4] = true;
        let d = dilate_2x2(&b, 3, 3);
        let set: Vec<usize> = (0..9).filter(|&i| d[i]).collect();
        assert_eq!(set, vec![4, 5, 7, 8]);
    }

    #[test]
    fn classifier_turns_only_sure_180_lines() {
        assert!(cls_turns(&[0.05, 0.95]));
        assert!(!cls_turns(&[0.15, 0.85]));
        assert!(!cls_turns(&[0.9, 0.1]));
        let img = RgbImage::from_pixel(96, 24, image::Rgb([255, 0, 0]));
        let data = cls_input(&img);
        assert_eq!(data.len(), 3 * 48 * 192);
        // RGB as given: plane 0 is red (255 -> 1); 96 x 24 becomes 192 wide, no padding left
        assert!((data[0] - 1.0).abs() < 1e-6);
        assert!((data[48 * 192 + 191] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn rec_input_can_keep_rgb_order() {
        let img = RgbImage::from_pixel(20, 10, image::Rgb([255, 0, 0]));
        let (data, _) = rec_input_order(&img, false);
        assert!((data[0] - 1.0).abs() < 1e-6);
        assert!((data[2 * 48 * 320] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn rec_input_pads_to_the_minimum_width() {
        let img = RgbImage::from_pixel(20, 10, image::Rgb([255, 0, 0]));
        let (data, w) = rec_input(&img);
        assert_eq!(w, 320);
        assert_eq!(data.len(), 3 * 48 * 320);
        // BGR: plane 0 is blue (0 -> -1), plane 2 red (255 -> 1); padding stays 0
        assert!((data[0] + 1.0).abs() < 1e-6);
        assert!((data[2 * 48 * 320] - 1.0).abs() < 1e-6);
        assert_eq!(data[319], 0.0);
    }

    #[test]
    fn korean_reread_needs_mostly_hangul_and_a_higher_score() {
        assert!(korean_read_wins("안녕", 0.95, 0.6));
        assert!(!korean_read_wins("?", 0.99, 0.6));
        assert!(!korean_read_wins("안녕", 0.5, 0.6));
        assert!(!korean_read_wins("안abc", 0.95, 0.6));
    }

    fn line(b: [u32; 4], t: &str, s: f32) -> ([u32; 4], String, f32) {
        (b, t.to_string(), s)
    }

    #[test]
    fn join_lines_horizontal_top_then_left_with_hangul_spaces() {
        // given out of order: second row first, then the two halves of the first row
        let lines = vec![
            line([10, 50, 200, 80], "반가워요", 0.9),
            line([120, 10, 200, 40], "세요", 0.8),
            line([10, 10, 100, 40], "안녕하", 0.7),
        ];
        let (text, conf) = join_lines(&lines).unwrap();
        assert_eq!(text, "안녕하 세요 반가워요");
        assert!((conf - 0.8).abs() < 1e-6, "{conf}");
    }

    #[test]
    fn join_lines_keeps_a_box_split_a_few_pixels_lower_on_its_row() {
        // the detector's quads [[38,13],[69,10],[70,28],[39,32]] and [[60,8],[290,6],[290,32],[60,34]]:
        // "용" starts lower than "한 오후" but overlaps it, so it reads first on the same row
        let lines = vec![line([38, 10, 70, 32], "용", 0.99), line([60, 6, 290, 34], "한 오후", 0.97)];
        let (text, _) = join_lines(&lines).unwrap();
        assert_eq!(text, "용 한 오후");
        // a box under half-overlapping the row starts a new one below it
        let lines = vec![line([0, 25, 40, 50], "아래", 0.9), line([60, 6, 290, 34], "위", 0.9)];
        assert_eq!(join_lines(&lines).unwrap().0, "위 아래");
    }

    #[test]
    fn line_crops_get_a_replicated_margin() {
        assert_eq!(line_crop_pad(40, 20), 8);
        assert_eq!(line_crop_pad(300, 100), 15);
        assert_eq!(line_crop_pad(330, 170), 26); // 25.5 rounds to even, as Python's round
        assert_eq!(line_crop_pad(500, 250), 38); // 37.5 -> 38
        let mut crop = RgbImage::from_pixel(4, 3, image::Rgb([255, 255, 255]));
        crop.put_pixel(0, 0, image::Rgb([1, 2, 3]));
        crop.put_pixel(3, 2, image::Rgb([9, 8, 7]));
        let padded = replicate_pad(&crop, 8);
        assert_eq!(padded.dimensions(), (20, 19));
        assert_eq!(*padded.get_pixel(0, 0), image::Rgb([1, 2, 3]));
        assert_eq!(*padded.get_pixel(8, 3), image::Rgb([1, 2, 3]));
        assert_eq!(*padded.get_pixel(19, 18), image::Rgb([9, 8, 7]));
        assert_eq!(*padded.get_pixel(11, 10), image::Rgb([9, 8, 7]));
        assert_eq!(*padded.get_pixel(9, 8), image::Rgb([255, 255, 255]));
    }

    #[test]
    fn join_lines_vertical_right_to_left_without_spaces_for_kana() {
        // three tall columns (height >= 1.5 x width) and one short line: vertical
        let lines = vec![
            line([10, 0, 30, 100], "です", 0.9),
            line([70, 0, 90, 100], "こんにちは", 0.9),
            line([40, 0, 60, 100], "世界", 0.9),
            line([0, 110, 90, 130], "。", 0.9),
        ];
        let (text, _) = join_lines(&lines).unwrap();
        // ordered by right edge, descending: 90, 90 (stable: detection order), 60, 30
        assert_eq!(text, "こんにちは。世界です");
    }

    #[test]
    fn join_lines_spaces_around_ascii_and_drops_weak_or_empty_lines() {
        let lines = vec![
            line([0, 0, 50, 20], "OK", 0.95),
            line([0, 30, 50, 50], "！", 0.9),
            line([0, 60, 50, 80], "noise", 0.49),
            line([0, 90, 50, 110], "   ", 0.99),
            line([0, 120, 50, 140], "你好", 0.85),
            line([0, 150, 50, 170], "吗", 0.8),
        ];
        let (text, conf) = join_lines(&lines).unwrap();
        // "OK" + "！": space (ASCII letter before); "！" + "你好": nothing; "你好" + "吗": nothing
        assert_eq!(text, "OK ！你好吗");
        assert!((conf - (0.95 + 0.9 + 0.85 + 0.8) / 4.0).abs() < 1e-6);
        // a digit after a CJK line also gets a space
        let (text, _) = join_lines(&[line([0, 0, 50, 20], "第", 0.9), line([0, 30, 50, 50], "3", 0.9)]).unwrap();
        assert_eq!(text, "第 3");
        assert_eq!(join_lines(&[line([0, 0, 9, 9], "x", 0.2)]), None);
        assert_eq!(join_lines(&[]), None);
    }

    #[test]
    fn join_lines_needs_more_than_half_tall_for_vertical() {
        // two tall, two wide: not more than half, so top-then-left
        let lines = vec![
            line([100, 0, 110, 50], "B", 0.9),
            line([0, 0, 10, 50], "A", 0.9),
            line([0, 60, 50, 70], "C", 0.9),
            line([0, 80, 50, 90], "D", 0.9),
        ];
        assert_eq!(join_lines(&lines).unwrap().0, "A B C D");
    }

    #[test]
    fn qota_character_list_is_the_ctc_classes() {
        let mut chars = vec!["blank".to_string()];
        chars.extend(["가", "나", "다", "a", "b", "c", "1", "2", "あ"].iter().map(|s| s.to_string()));
        chars.push(" ".into());
        let json = serde_json::json!({"character_list": chars, "rec_image_shape": [3, 48, 320]}).to_string();
        let labels = parse_qota_character_list(&json).unwrap();
        assert_eq!(labels, chars);
        assert_eq!(labels[0], "blank");
        assert_eq!(labels.last().unwrap(), " ");
        // decoding uses the list as it is: index 1 is the first character
        let probs = [0.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            .iter()
            .chain([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8].iter())
            .copied()
            .collect::<Vec<f32>>();
        assert_eq!(ctc_decode(&probs, 2, 11, &labels).0, "가 ");
        assert!(parse_qota_character_list(r#"{"character_list": ["blank", "a"]}"#).is_err());
        assert!(parse_qota_character_list(r#"{"other": []}"#).is_err());
        let no_space = serde_json::json!({"character_list": ["b","1","2","3","4","5","6","7","8","9","x"]}).to_string();
        assert!(parse_qota_character_list(&no_space).is_err());
    }

    /// The real Qota-OCR files on a crop: set GLOSSARION_TEST_ORT_LIB, GLOSSARION_TEST_MANGA_MODELS
    /// (a folder holding the catalog files of ppocr_manga_det and qota_ocr under their catalog names)
    /// and GLOSSARION_TEST_QOTA_IMAGE.
    #[test]
    #[ignore = "needs GLOSSARION_TEST_ORT_LIB, GLOSSARION_TEST_MANGA_MODELS and GLOSSARION_TEST_QOTA_IMAGE"]
    fn qota_reads_a_real_crop() {
        let lib = std::env::var("GLOSSARION_TEST_ORT_LIB").expect("GLOSSARION_TEST_ORT_LIB");
        let models = PathBuf::from(std::env::var("GLOSSARION_TEST_MANGA_MODELS").expect("GLOSSARION_TEST_MANGA_MODELS"));
        crate::manga_deps::load_ort_library_for_tests(Path::new(&lib)).unwrap();
        let f = |id: &str, i: usize| models.join(crate::manga::model_spec(id).unwrap().files[i].filename);
        let img = image::open(std::env::var("GLOSSARION_TEST_QOTA_IMAGE").unwrap()).unwrap().to_rgb8();
        let qota = LineOcr::load_qota(&f("ppocr_manga_det", 0), &f("qota_ocr", 0), &f("qota_ocr", 1)).unwrap();
        let read = qota.recognize_scored(&img).unwrap();
        println!("Qota-OCR read: {read:?}");
        if let Ok(()) = std::env::var("GLOSSARION_TEST_KOR_TOO").map(|_| ()) {
            let kor = LineOcr::load_ppocrv5_korean(&f("ppocr_manga_det", 0), &f("ppocr_korean_rec", 0), &f("ppocr_korean_rec", 1)).unwrap();
            println!("PP-OCRv5 Korean read: {:?}", kor.recognize_scored(&img).unwrap());
        }
        assert!(read.is_some());
    }
}
