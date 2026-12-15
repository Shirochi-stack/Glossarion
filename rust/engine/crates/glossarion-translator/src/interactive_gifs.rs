//! Interactive Images GIF mode (PySide6 `interactive_images_media.py` and the GIF parts of
//! `interactive_images_core.py` / `interactive_images_runner.py`): the Media setting, the GIF skip
//! range, the clip length / resolution GIF mode uses, and the clip -> animated GIF step.
//!
//! PySide6 reads a clip's frames with OpenCV and writes the GIF with Pillow. Glossarion Rust reads
//! the frames with the downloaded ffmpeg (`ffmpeg_deps`, Settings > Optional downloads) and writes
//! the GIF with the `image` crate; without ffmpeg a GIF run stops before any paid request, as
//! PySide6's does without OpenCV.

use crate::ffmpeg_deps;
use anyhow::{anyhow, Result};
use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, RgbaImage};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use tokio_util::sync::CancellationToken;

/// The shared resolution choices of the Video output mode and of Interactive Images.
pub const VIDEO_RESOLUTIONS: [&str; 8] = ["240p", "360p", "480p", "540p", "720p", "1080p", "1440p", "2160p"];
pub const GIF_DEFAULT_DURATION: &str = "5";
pub const GIF_DEFAULT_RESOLUTION: &str = "480p";
/// resolution height -> (frames per second, widest GIF in pixels).
const GIF_PROFILES: [(u32, (f64, u32)); 8] = [
    (240, (10.0, 320)),
    (360, (10.0, 400)),
    (480, (10.0, 480)),
    (540, (9.0, 520)),
    (720, (8.0, 560)),
    (1080, (8.0, 640)),
    (1440, (6.0, 640)),
    (2160, (6.0, 640)),
];
/// A GIF over this many bytes is redone with fewer frames / pixels (down to [`MIN_WIDTH`]).
pub const GIF_TARGET_BYTES: u64 = 8 * 1024 * 1024;
pub const MIN_WIDTH: u32 = 160;
pub const VIDEO_EXTENSIONS: [&str; 6] = ["mp4", "webm", "mov", "mkv", "m4v", "avi"];

/// The Media setting (`interactive_images_media`).
pub const MEDIA_IMAGES: &str = "images";
pub const MEDIA_GIFS: &str = "gifs";
pub const MEDIA_MIXED: &str = "mixed";
const MEDIA_LABELS: [(&str, &str); 3] = [(MEDIA_IMAGES, "Images"), (MEDIA_GIFS, "GIFs"), (MEDIA_MIXED, "Mixed")];

pub const VIDEO_DURATION_KEY: &str = "nanogpt_video_duration";
pub const VIDEO_RESOLUTION_KEY: &str = "nanogpt_video_resolution";
pub const VIDEO_CHOSEN_KEY: &str = "interactive_images_video_chosen";
pub const SKIP_RANGE_KEY: &str = "interactive_images_skip_range";
pub const GIF_SKIP_RANGE_KEY: &str = "interactive_images_gif_skip_range";

/// The run's message when GIF chapters have no video model.
pub const NO_VIDEO_MODEL_MESSAGE: &str =
    "GIF mode needs a video model (set the Video model, or use a video model as the main model)";

/// `resolution_height`: `'720p'` -> 720, `'4K'` -> 2160; `default` when it is no resolution.
pub fn resolution_height(value: &str, default: u32) -> u32 {
    let text = value.trim().to_lowercase();
    if text == "4k" || text == "uhd" {
        return 2160;
    }
    if text == "2k" || text == "qhd" {
        return 1440;
    }
    let digits: String = text.chars().filter(|c| c.is_ascii_digit()).collect();
    digits.parse().unwrap_or(default)
}

/// `coerce_resolution`: one of [`VIDEO_RESOLUTIONS`] (the nearest one for another height).
pub fn coerce_resolution(value: &str, default: &str) -> String {
    let text = value.trim().to_lowercase();
    if VIDEO_RESOLUTIONS.contains(&text.as_str()) {
        return text;
    }
    let height = resolution_height(&text, resolution_height(default, 480)) as i64;
    VIDEO_RESOLUTIONS
        .iter()
        .min_by_key(|r| {
            let h: i64 = r.trim_end_matches('p').parse().unwrap_or(0);
            ((h - height).abs(), h)
        })
        .map(|r| r.to_string())
        .unwrap_or_else(|| default.to_string())
}

/// `coerce_duration`: whole seconds as text ('5', '10s', 5.0 ...); `default` for anything else.
pub fn coerce_duration(value: &str, default: &str) -> String {
    let cleaned: String = value.chars().filter(|c| c.is_ascii_digit() || *c == '.').collect();
    let digits = cleaned.split('.').next().unwrap_or("");
    match digits.parse::<u64>() {
        Ok(n) if n > 0 => digits.to_string(),
        _ => default.to_string(),
    }
}

/// `gif_profile`: `(fps, max_width)` of the GIF for a clip resolution (the nearest height).
pub fn gif_profile(resolution: &str) -> (f64, u32) {
    let height = resolution_height(resolution, 480) as i64;
    GIF_PROFILES
        .iter()
        .min_by_key(|(h, _)| (*h as i64 - height).abs())
        .map(|(_, p)| *p)
        .unwrap_or((10.0, 480))
}

/// `video_aspect`: the video route's aspect ratio for a picture ratio ('3:4' -> '9:16'); '' = the
/// route's default.
pub fn video_aspect(ratio: &str) -> String {
    let parts: Vec<&str> = ratio.trim().splitn(2, [':', '/', 'x']).map(str::trim).collect();
    let (Some(w), Some(h)) = (parts.first().and_then(|w| w.parse::<f64>().ok()), parts.get(1).and_then(|h| h.parse::<f64>().ok()))
    else {
        return String::new();
    };
    if h <= 0.0 {
        return String::new();
    }
    let value = w / h;
    [("16:9", 16.0 / 9.0), ("1:1", 1.0), ("9:16", 9.0 / 16.0)]
        .iter()
        .min_by(|a, b| (a.1 - value).abs().partial_cmp(&(b.1 - value).abs()).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(r, _)| r.to_string())
        .unwrap_or_default()
}

/// `normalize_media`: 'images' / 'gifs' / 'mixed' from a stored value or a label.
pub fn normalize_media(value: &str) -> &'static str {
    let text = value.trim().to_lowercase();
    for (mode, label) in MEDIA_LABELS {
        if text == mode || text.starts_with(&label.to_lowercase()) {
            return mode;
        }
    }
    MEDIA_IMAGES
}

pub fn makes_gifs(media: &str) -> bool {
    matches!(normalize_media(media), MEDIA_GIFS | MEDIA_MIXED)
}

/// The label of a Media value ("Images" / "GIFs" / "Mixed").
pub fn media_label(media: &str) -> &'static str {
    let m = normalize_media(media);
    MEDIA_LABELS.iter().find(|(v, _)| *v == m).map(|(_, l)| *l).unwrap_or("Images")
}

fn value_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// `video_value`: the clip length / resolution GIF mode uses: the shared key's value when someone
/// chose it (listed under `interactive_images_video_chosen`, or not the Video mode's own default
/// 60 / 720p), else the GIF default (5 s, 480p).
pub fn video_value(cfg: &Map<String, Value>, key: &str) -> String {
    let (gif_default, mode_default) = if key == VIDEO_DURATION_KEY { ("5", "60") } else { ("480p", "720p") };
    let coerce = |v: &str| {
        if key == VIDEO_DURATION_KEY {
            coerce_duration(v, GIF_DEFAULT_DURATION)
        } else {
            coerce_resolution(v, GIF_DEFAULT_RESOLUTION)
        }
    };
    let raw = cfg.get(key).map(value_text).unwrap_or_default();
    if raw.is_empty() {
        return coerce(gif_default);
    }
    let chosen: Vec<String> = match cfg.get(VIDEO_CHOSEN_KEY) {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(value_text).collect(),
        _ => Vec::new(),
    };
    if !chosen.iter().any(|c| c == key) && raw.trim().to_lowercase() == mode_default {
        return coerce(gif_default);
    }
    coerce(&raw)
}

fn range_number(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(_) => None,
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
    .filter(|n| n.is_finite() && *n >= 0.0)
}

/// `skip_range`: the `(min, max)` chapter gap of a skip range key (`key` = min, `key_max` = max; a
/// text range "3-7" in `key` sets both). `(1, 1)` = every chapter: blank, 0, 1 or no number.
pub fn skip_range(cfg: &Map<String, Value>, key: &str) -> (u64, u64) {
    let raw = cfg.get(key).filter(|v| !v.is_null());
    let max_raw = cfg.get(&format!("{key}_max")).and_then(range_number);
    let (low, text_high) = match raw {
        None => (1.0, None),
        Some(Value::String(s)) if s.contains('-') => match crate::dispatch::parse_delay_range_text(s) {
            Some((lo, hi)) => (lo, Some(hi)),
            None => (1.0, None),
        },
        Some(v) => (range_number(v).unwrap_or(1.0), None),
    };
    let high = match (max_raw, text_high) {
        (Some(h), _) if h > low => h,
        (_, Some(h)) if h > low => h,
        _ => low,
    };
    let low = (low.trunc() as u64).max(1);
    (low, (high.trunc() as u64).max(low))
}

/// `skip_range_is_set`: the range field holds anything (in Mixed, a blank GIF range = no GIFs).
pub fn skip_range_is_set(cfg: &Map<String, Value>, key: &str) -> bool {
    cfg.get(key).map(|v| !value_text(v).is_empty()).unwrap_or(false)
}

/// `skip_range_seed`: the stable seed of a book's random skip range (its output folder's name).
pub fn skip_range_seed(output_dir: &Path, gif: bool) -> u64 {
    let abs = std::path::absolute(output_dir).unwrap_or_else(|_| output_dir.to_path_buf());
    let name = abs
        .components()
        .filter(|c| !matches!(c, std::path::Component::CurDir))
        .next_back()
        .and_then(|c| match c {
            std::path::Component::Normal(n) => Some(n.to_string_lossy().into_owned()),
            _ => None,
        })
        .unwrap_or_default();
    let label = if gif { "gif-skip-range" } else { "skip-range" };
    let digest = Sha256::digest(format!("{label}:{name}").as_bytes());
    u64::from_be_bytes(digest[..8].try_into().expect("8 bytes"))
}

/// Python's `random.Random` (MT19937, seeded from an int) for `randint`, so a skip range picks the
/// same chapters as PySide6.
pub struct PyRandom {
    mt: [u32; 624],
    index: usize,
}

impl PyRandom {
    pub fn new(seed: u64) -> Self {
        let lo = seed as u32;
        let hi = (seed >> 32) as u32;
        let key: Vec<u32> = if hi == 0 { vec![lo] } else { vec![lo, hi] };
        let mut r = Self { mt: [0; 624], index: 624 };
        r.init_genrand(19_650_218);
        let (mut i, mut j) = (1usize, 0usize);
        for _ in 0..624.max(key.len()) {
            let prev = r.mt[i - 1] ^ (r.mt[i - 1] >> 30);
            r.mt[i] = (r.mt[i] ^ prev.wrapping_mul(1_664_525)).wrapping_add(key[j]).wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                r.mt[0] = r.mt[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            let prev = r.mt[i - 1] ^ (r.mt[i - 1] >> 30);
            r.mt[i] = (r.mt[i] ^ prev.wrapping_mul(1_566_083_941)).wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                r.mt[0] = r.mt[623];
                i = 1;
            }
        }
        r.mt[0] = 0x8000_0000;
        r
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..624 {
            let prev = self.mt[i - 1] ^ (self.mt[i - 1] >> 30);
            self.mt[i] = 1_812_433_253u32.wrapping_mul(prev).wrapping_add(i as u32);
        }
        self.index = 624;
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for k in 0..624 {
                let y = (self.mt[k] & 0x8000_0000) | (self.mt[(k + 1) % 624] & 0x7fff_ffff);
                let mut v = self.mt[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.mt[k] = v;
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `randint(a, b)` for a range under 2^32 (`_randbelow` with `getrandbits`).
    pub fn randint(&mut self, a: u64, b: u64) -> u64 {
        let n = b - a + 1;
        let k = 64 - n.leading_zeros();
        loop {
            let r = (self.next_u32() >> (32 - k.min(32))) as u64;
            if r < n {
                return a + r;
            }
        }
    }
}

/// `skip_range_picks`: the positions (0-based, book order) of `count` chapters that get media under
/// a skip range `(low, high)`: the first, then every `low`-th or a gap drawn in `[low, high]`.
pub fn skip_range_picks(count: usize, low: u64, high: u64, seed: u64) -> HashSet<usize> {
    let low = low.max(1);
    let high = high.max(low);
    if high <= 1 {
        return (0..count).collect();
    }
    let mut rng = PyRandom::new(seed);
    let mut picked = HashSet::new();
    let mut index = 0usize;
    while index < count {
        picked.insert(index);
        index += if high == low { low } else { rng.randint(low, high) } as usize;
    }
    picked
}

/// What a chapter gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChapterMedia {
    Image,
    Gif,
    /// Left out by a skip range.
    None,
}

/// `plan_media`: `key -> media` for the chapters `keys` (book order).
pub fn plan_media(
    keys: &[String],
    media: &str,
    image_range: (u64, u64),
    gif_range: (u64, u64),
    gif_range_set: bool,
    output_dir: &Path,
) -> HashMap<String, ChapterMedia> {
    let media = normalize_media(media);
    let images = skip_range_picks(keys.len(), image_range.0, image_range.1, skip_range_seed(output_dir, false));
    let gifs = skip_range_picks(keys.len(), gif_range.0, gif_range.1, skip_range_seed(output_dir, true));
    let image_or_none = |i: usize| if images.contains(&i) { ChapterMedia::Image } else { ChapterMedia::None };
    keys.iter()
        .enumerate()
        .map(|(i, key)| {
            let kind = match media {
                MEDIA_GIFS => {
                    if gifs.contains(&i) {
                        ChapterMedia::Gif
                    } else {
                        ChapterMedia::None
                    }
                }
                MEDIA_MIXED if gif_range_set && gifs.contains(&i) => ChapterMedia::Gif,
                _ => image_or_none(i),
            };
            (key.clone(), kind)
        })
        .collect()
}

/// `videos_dir`: `Interactive_Images/videos`.
pub fn videos_dir(output_dir: &Path) -> PathBuf {
    crate::interactive_images::interactive_dir(output_dir).join("videos")
}

/// `video_relpath`: `videos/<file>`.
pub fn video_relpath(name: &str) -> String {
    format!("videos/{name}")
}

fn is_video_name(name: &str) -> bool {
    name.rsplit_once('.').is_some_and(|(_, e)| VIDEO_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// `chapter_videos_on_disk`: the kept clips of a chapter (`Glossarion_ch<num>_<k>.<ext>`, by k).
pub fn chapter_videos_on_disk(output_dir: &Path, position: usize) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(videos_dir(output_dir)) else { return Vec::new() };
    let mut found: Vec<(u64, String)> = rd
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let rest = name.strip_prefix("Glossarion_ch")?;
            let (num, rest) = rest.split_once('_')?;
            let (k, ext) = rest.split_once('.')?;
            let ok = !num.is_empty()
                && num.bytes().all(|b| b.is_ascii_digit())
                && !k.is_empty()
                && k.bytes().all(|b| b.is_ascii_digit())
                && !ext.is_empty()
                && ext.bytes().all(|b| b.is_ascii_alphanumeric());
            let k: u64 = k.parse().unwrap_or(0);
            let hit = ok && num.parse::<usize>().ok()? == position;
            hit.then_some((k, name.clone()))
        })
        .collect();
    found.sort();
    found.into_iter().map(|(_, n)| n).collect()
}

/// `_kept_clip`: the clip `videos/<stem>.<ext>` of an earlier run when that slot has no GIF, so a
/// retry converts it instead of paying for a new one.
pub fn kept_clip(output_dir: &Path, stem: &str, gif_path: &Path) -> Option<PathBuf> {
    if gif_path.is_file() {
        return None;
    }
    let mut names: Vec<String> = std::fs::read_dir(videos_dir(output_dir))
        .ok()?
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names.into_iter().find_map(|name| {
        let (base, _) = name.rsplit_once('.')?;
        let full = videos_dir(output_dir).join(&name);
        (base == stem && is_video_name(&name) && std::fs::metadata(&full).map(|m| m.len() > 0).unwrap_or(false))
            .then_some(full)
    })
}

/// `_write_gif`: the frames as a looping GIF (frame time `max(20, round(1000 / fps))` ms), written
/// through a temporary file. Returns its size.
pub fn write_gif(frames: &[RgbaImage], gif_path: &Path, fps: f64) -> Result<u64> {
    let duration = ((1000.0 / fps.max(1.0)).round() as u32).max(20);
    let tmp = PathBuf::from(format!("{}.tmp", gif_path.display()));
    {
        let file = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        let mut enc = GifEncoder::new_with_speed(file, 10);
        enc.set_repeat(Repeat::Infinite).map_err(|e| anyhow!("GIF: {e}"))?;
        for f in frames {
            enc.encode_frame(Frame::from_parts(f.clone(), 0, 0, Delay::from_numer_denom_ms(duration, 1)))
                .map_err(|e| anyhow!("GIF: {e}"))?;
        }
    }
    std::fs::rename(&tmp, gif_path)?;
    Ok(std::fs::metadata(gif_path)?.len())
}

/// What [`video_to_gif`] made.
#[derive(Debug, Clone, PartialEq)]
pub struct GifInfo {
    pub frames: usize,
    pub fps: f64,
    pub width: u32,
    pub bytes: u64,
}

/// `video_to_gif`: the clip at `video` as the looping GIF `gif_path`, frame rate and width from the
/// resolution's profile; a GIF over [`GIF_TARGET_BYTES`] is redone with fewer frames, then fewer
/// pixels. `log` gets PySide6's lines.
pub fn video_to_gif(
    ffmpeg: &Path,
    video: &Path,
    gif_path: &Path,
    resolution: &str,
    cancel: Option<&CancellationToken>,
    log: &dyn Fn(String),
) -> Result<GifInfo> {
    let (mut fps, mut width) = gif_profile(resolution);
    let work = gif_path.parent().unwrap_or(Path::new("."));
    let mut attempt = 0;
    loop {
        let (frames, real_fps) = ffmpeg_deps::extract_frames(ffmpeg, video, fps, width, 0, work, cancel)?;
        let size = write_gif(&frames, gif_path, real_fps)?;
        let info = GifInfo {
            frames: frames.len(),
            fps: (real_fps * 100.0).round() / 100.0,
            width: frames[0].width(),
            bytes: size,
        };
        if size <= GIF_TARGET_BYTES || (width <= MIN_WIDTH && fps <= 4.0) || attempt >= 6 {
            if size > GIF_TARGET_BYTES {
                log(format!(
                    "⚠️ the GIF is {} KB, over the {} KB target, and cannot shrink more",
                    size / 1024,
                    GIF_TARGET_BYTES / 1024
                ));
            }
            return Ok(info);
        }
        attempt += 1;
        if attempt % 2 == 1 {
            fps = (fps * 0.75).max(4.0);
        } else {
            width = ((width as f64 * 0.8) as u32).max(MIN_WIDTH);
        }
        log(format!("ℹ️ the GIF is {} KB; trying {:.0} fps at {width}px wide", size / 1024, fps));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn map(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn python_random_matches_cpython() {
        // values from CPython 3.12: random.Random(seed).randint(...)
        let mut r = PyRandom::new(12345);
        let got: Vec<u64> = (0..12).map(|_| r.randint(3, 7)).collect();
        assert_eq!(got, vec![6, 3, 5, 5, 4, 5, 7, 6, 4, 5, 3, 6]);
        let mut r = PyRandom::new(0);
        let got: Vec<u64> = (0..8).map(|_| r.randint(1, 10)).collect();
        assert_eq!(got, vec![7, 7, 1, 5, 9, 8, 7, 5]);
        let mut r = PyRandom::new((1u64 << 40) + 7);
        let got: Vec<u64> = (0..8).map(|_| r.randint(2, 9)).collect();
        assert_eq!(got, vec![9, 6, 4, 8, 7, 8, 9, 9]);
    }

    #[test]
    fn skip_ranges_pick_the_pyside6_chapters() {
        let dir = Path::new("/books/My Book");
        assert_eq!(skip_range_seed(dir, true), 8_066_791_230_310_112_972);
        assert_eq!(skip_range_seed(dir, false), 6_198_772_465_565_927_126);
        let mut gif: Vec<usize> = skip_range_picks(40, 3, 7, skip_range_seed(dir, true)).into_iter().collect();
        gif.sort();
        assert_eq!(gif, vec![0, 7, 13, 16, 22, 29, 35]);
        let mut img: Vec<usize> = skip_range_picks(40, 2, 4, skip_range_seed(dir, false)).into_iter().collect();
        img.sort();
        assert_eq!(img, vec![0, 3, 7, 9, 11, 13, 15, 19, 21, 25, 29, 33, 36]);
        assert_eq!(skip_range_picks(5, 1, 1, 0).len(), 5);
        let mut fixed: Vec<usize> = skip_range_picks(10, 3, 3, 0).into_iter().collect();
        fixed.sort();
        assert_eq!(fixed, vec![0, 3, 6, 9]);
    }

    #[test]
    fn skip_range_settings_read_like_pyside6() {
        assert_eq!(skip_range(&map(json!({})), GIF_SKIP_RANGE_KEY), (1, 1));
        assert_eq!(skip_range(&map(json!({GIF_SKIP_RANGE_KEY: ""})), GIF_SKIP_RANGE_KEY), (1, 1));
        assert_eq!(skip_range(&map(json!({GIF_SKIP_RANGE_KEY: "10"})), GIF_SKIP_RANGE_KEY), (10, 10));
        assert_eq!(skip_range(&map(json!({GIF_SKIP_RANGE_KEY: 3, "interactive_images_gif_skip_range_max": 7})), GIF_SKIP_RANGE_KEY), (3, 7));
        assert_eq!(skip_range(&map(json!({GIF_SKIP_RANGE_KEY: "8-12"})), GIF_SKIP_RANGE_KEY), (8, 12));
        assert!(!skip_range_is_set(&map(json!({GIF_SKIP_RANGE_KEY: ""})), GIF_SKIP_RANGE_KEY));
        assert!(skip_range_is_set(&map(json!({GIF_SKIP_RANGE_KEY: "10"})), GIF_SKIP_RANGE_KEY));
    }

    #[test]
    fn media_plans_follow_the_three_modes() {
        let keys: Vec<String> = (0..6).map(|i| format!("c{i}")).collect();
        let dir = Path::new("/books/x");
        let all = |m: &HashMap<String, ChapterMedia>, kind| keys.iter().filter(|k| m[*k] == kind).count();
        let p = plan_media(&keys, "images", (1, 1), (1, 1), false, dir);
        assert_eq!(all(&p, ChapterMedia::Image), 6);
        let p = plan_media(&keys, "GIFs (experimental, expensive)", (1, 1), (1, 1), false, dir);
        assert_eq!(all(&p, ChapterMedia::Gif), 6);
        let p = plan_media(&keys, "gifs", (1, 1), (3, 3), true, dir);
        assert_eq!((all(&p, ChapterMedia::Gif), all(&p, ChapterMedia::None)), (2, 4));
        // Mixed: a blank GIF range = no GIFs; a set one swaps the image of the chapters it picks
        let p = plan_media(&keys, "mixed", (1, 1), (1, 1), false, dir);
        assert_eq!(all(&p, ChapterMedia::Image), 6);
        let p = plan_media(&keys, "mixed", (1, 1), (3, 3), true, dir);
        assert_eq!((p["c0"], p["c1"], p["c3"]), (ChapterMedia::Gif, ChapterMedia::Image, ChapterMedia::Gif));
        assert!(makes_gifs("mixed") && !makes_gifs("images") && !makes_gifs("whatever"));
        assert_eq!(media_label("gifs"), "GIFs");
    }

    #[test]
    fn clip_settings_and_profiles() {
        // the Video mode's own defaults (60 s, 720p) mean "not chosen": the GIF defaults apply
        let cfg = map(json!({VIDEO_DURATION_KEY: "60", VIDEO_RESOLUTION_KEY: "720p"}));
        assert_eq!(video_value(&cfg, VIDEO_DURATION_KEY), "5");
        assert_eq!(video_value(&cfg, VIDEO_RESOLUTION_KEY), "480p");
        let cfg = map(json!({VIDEO_DURATION_KEY: "60", VIDEO_RESOLUTION_KEY: "720p", VIDEO_CHOSEN_KEY: [VIDEO_DURATION_KEY]}));
        assert_eq!(video_value(&cfg, VIDEO_DURATION_KEY), "60");
        assert_eq!(video_value(&cfg, VIDEO_RESOLUTION_KEY), "480p");
        let cfg = map(json!({VIDEO_DURATION_KEY: "10s", VIDEO_RESOLUTION_KEY: "4K"}));
        assert_eq!(video_value(&cfg, VIDEO_DURATION_KEY), "10");
        assert_eq!(video_value(&cfg, VIDEO_RESOLUTION_KEY), "2160p");
        assert_eq!(video_value(&map(json!({})), VIDEO_DURATION_KEY), "5");
        assert_eq!(coerce_resolution("600p", "480p"), "540p");
        assert_eq!(gif_profile("480p"), (10.0, 480));
        assert_eq!(gif_profile("1080p"), (8.0, 640));
        assert_eq!(gif_profile("600p"), (9.0, 520));
        assert_eq!(video_aspect("3:4"), "9:16");
        assert_eq!(video_aspect("16:9"), "16:9");
        assert_eq!(video_aspect("4:3"), "1:1");
        assert_eq!(video_aspect("auto"), "");
    }

    #[test]
    fn gifs_loop_and_clips_are_found() {
        let tmp = tempfile::tempdir().unwrap();
        let frames: Vec<RgbaImage> = (0..3u8).map(|i| RgbaImage::from_pixel(8, 6, image::Rgba([i * 80, 10, 200, 255]))).collect();
        let gif = tmp.path().join("a.gif");
        let size = write_gif(&frames, &gif, 10.0).unwrap();
        assert!(size > 0);
        let bytes = std::fs::read(&gif).unwrap();
        assert!(bytes.starts_with(b"GIF89a"));
        assert!(bytes.windows(11).any(|w| w == b"NETSCAPE2.0"), "a looping GIF");
        let decoded = image::codecs::gif::GifDecoder::new(std::io::Cursor::new(bytes)).unwrap();
        use image::AnimationDecoder;
        let out: Vec<_> = decoded.into_frames().collect::<std::result::Result<_, _>>().unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].delay().numer_denom_ms(), (100, 1));

        let videos = videos_dir(tmp.path());
        std::fs::create_dir_all(&videos).unwrap();
        std::fs::write(videos.join("Glossarion_ch003_1.mp4"), b"clip").unwrap();
        std::fs::write(videos.join("Glossarion_ch003_2.webm"), b"").unwrap();
        std::fs::write(videos.join("Glossarion_ch004_1.mp4"), b"clip").unwrap();
        assert_eq!(chapter_videos_on_disk(tmp.path(), 3), vec!["Glossarion_ch003_1.mp4", "Glossarion_ch003_2.webm"]);
        let gif_path = tmp.path().join("Glossarion_ch003_1.gif");
        assert_eq!(kept_clip(tmp.path(), "Glossarion_ch003_1", &gif_path), Some(videos.join("Glossarion_ch003_1.mp4")));
        assert_eq!(kept_clip(tmp.path(), "Glossarion_ch003_2", &gif_path), None, "an empty clip is no clip");
        std::fs::write(&gif_path, b"gif").unwrap();
        assert_eq!(kept_clip(tmp.path(), "Glossarion_ch003_1", &gif_path), None, "a slot with its GIF gets a new clip");
    }

    /// The clip -> GIF step on a real ffmpeg (CI, `GLOSSARION_FFMPEG_E2E=1`).
    #[tokio::test]
    async fn real_clip_becomes_a_looping_gif() {
        if std::env::var("GLOSSARION_FFMPEG_E2E").ok().as_deref() != Some("1") {
            return;
        }
        let asset = ffmpeg_deps::current_asset().expect("an ffmpeg build for the CI runner");
        let tmp = tempfile::tempdir().unwrap();
        let cancel = CancellationToken::new();
        let bin = ffmpeg_deps::install_asset(tmp.path(), asset, &asset.url(), &cancel, &mut |_| {}, &|_| {})
            .await
            .unwrap();
        let clip = tmp.path().join("clip.mp4");
        let args: Vec<String> = [
            "-hide_banner", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=3:size=854x480:rate=24",
            "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-y",
        ]
        .iter()
        .map(|s| s.to_string())
        .chain([clip.to_string_lossy().into_owned()])
        .collect();
        let (ok, err) = ffmpeg_deps::run(&bin, &args, None).unwrap();
        assert!(ok, "{err}");
        let gif = tmp.path().join("Glossarion_ch001_1.gif");
        let lines = std::sync::Mutex::new(Vec::new());
        let info = video_to_gif(&bin, &clip, &gif, "480p", None, &|l| lines.lock().unwrap().push(l)).unwrap();
        assert_eq!(info.width, 480);
        // 24 fps -> every 2.4th frame of 72: 30 frames at 10 fps
        assert!((info.fps - 10.0).abs() < 0.01, "{info:?}");
        assert_eq!(info.frames, 30, "{info:?}");
        assert!(lines.lock().unwrap().is_empty(), "a small GIF needs no second try");
        assert!(info.bytes > 0 && info.bytes <= GIF_TARGET_BYTES);
        let bytes = std::fs::read(&gif).unwrap();
        assert!(bytes.starts_with(b"GIF89a"));
    }
}
