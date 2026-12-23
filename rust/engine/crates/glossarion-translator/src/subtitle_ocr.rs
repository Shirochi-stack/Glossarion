//! Picture subtitles (PGS, VobSub, DVB) read into text: which model reads, its settings, its answer cleaned up.
//! Port of `src/subtitle_ocr.py`; `tests/fixtures/subtitle_ocr_cases.json` checks both.
//!
//! `video_media.rs` takes the pictures out of the file and `video_job.rs` runs the reading.
//!
//! * **On this computer (default).** The PP-OCR and Qota-OCR models of the owner's ocrrr project (the `subtitle_ocr`
//!   models of `manga.rs`), run by the RapidOCR code of the manga pages (`manga_ocr_local.rs`), or a recognizer of the
//!   user's own from Hugging Face. Each is downloaded on first use.
//! * **Vision Keys.** The pool `qa_scan_keys` / `use_qa_scan_keys` ("QA Scan Pool"); the main model while it is off.
//!   Its entries whose model can't read pictures (`vision_models.rs`) are skipped. The two prompts are the user's
//!   editable ones and nothing is added to them.

use crate::dispatch::{self, ContextRotators, DispatchContext};
use crate::events::EventBus;
use crate::manga::{self, ModelSpec};
use crate::manga_deps;
use crate::manga_ocr_local::RapidOcr;
use crate::video_media::{self, language_code};
use anyhow::{anyhow, bail, Result};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use glossarion_core::config::ConfigStore;
use glossarion_core::vision_models::{vision_entries, vision_refusal};
use glossarion_providers::{
    ChatMessage, CompletionRequest, ImageAttachment, KeyContext, KeyPoolEntry, KeyRotator, PoolPick, ProviderRegistry,
};
use image::{GrayImage, ImageFormat, Luma, RgbImage, Rgba, RgbaImage};
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

pub const KEYS: &str = "qa_scan_keys";
pub const TOGGLE: &str = "use_qa_scan_keys";
const POOL: &str = "pool";
const CUSTOM_PREFIX: &str = "hf:";
const DETECTOR: &str = "subocr_detector";
const ROLE: &str = "subtitle_ocr";

/// The two prompts sent with a picture to a vision model, from ocrrr, unchanged. Editable in every GUI.
pub const DEFAULT_SYSTEM_PROMPT: &str =
    "Extract only the readable text that is physically present in the image, in natural reading order. The output \
     language and script must match the visible source text exactly. If the visible text is Chinese, output Chinese \
     only except for short visible terms such as HP, LV, names, numbers, symbols, or UI labels. Return only the base \
     source text. Preserve paragraph breaks and intentional textual layout when they affect meaning, but do not \
     reproduce every visual wrap from the image; merge wrapped lines that belong to the same sentence or paragraph. \
     Preserve visible textual styling and marks when possible, including brackets, parentheses, quote marks, \
     emphasis, strikethrough/deleted text, symbols, and emotes/emoticons. For Chinese/Japanese/Korean text with \
     small pronunciation guides above or beside the main characters, OCR only the main/base characters and ignore \
     the pronunciation guides. For pinyin-over-Chinese images, output the Chinese characters only; do not output the \
     pinyin unless the pinyin is standalone text with no matching Chinese base text. Do not translate, summarize, \
     explain, annotate, transliterate, romanize, or add pronunciation guides. Do not output duplicate reading lines \
     such as pinyin, romaji, furigana, Jyutping, or Latin readings when they are attached to the same base text. \
     Never invent filler, examples, schedules, notices, continuation text, or unrelated content that is not visible \
     in the image.";
pub const DEFAULT_USER_PROMPT: &str =
    "OCR this image/chunk. Return only the main/base source text. Keep the original visible language/script. Ignore \
     pinyin/romaji/furigana/Jyutping pronunciation guides attached to base characters. Do not translate or add any \
     unrelated text.";

const AUTO_LABEL: &str = "Automatic (by language, on this computer)";
const POOL_LABEL: &str = "Vision Keys (every entry)";

/// `video_ocr_language`.
pub const LANGUAGES: &[(&str, &str)] = &[
    ("auto", "Auto-detect"),
    ("korean", "Korean"),
    ("japanese", "Japanese"),
    ("chinese-simplified", "Chinese (Simplified)"),
    ("chinese-traditional", "Chinese (Traditional)"),
    ("english", "English"),
    ("latin", "Latin: French, German, Spanish..."),
    ("cyrillic", "Cyrillic: Russian, Ukrainian..."),
    ("arabic", "Arabic"),
    ("greek", "Greek"),
    ("thai", "Thai"),
    ("devanagari", "Devanagari: Hindi, Marathi..."),
    ("tamil", "Tamil"),
    ("telugu", "Telugu"),
];
/// The model the automatic choice uses (ocrrr's `auto_model_key`).
const AUTO_MODELS: &[(&str, &str)] = &[
    ("korean", "qota"),
    ("japanese", "qota"),
    ("chinese-simplified", "ppocrv5-chinese"),
    ("chinese-traditional", "ppocrv5-chinese"),
    ("english", "ppocrv5-english"),
    ("latin", "ppocrv5-latin"),
    ("cyrillic", "ppocrv5-cyrillic"),
    ("arabic", "ppocrv5-arabic"),
    ("greek", "ppocrv5-greek"),
    ("thai", "ppocrv5-thai"),
    ("devanagari", "ppocrv5-devanagari"),
    ("tamil", "ppocrv5-tamil"),
    ("telugu", "ppocrv5-telugu"),
];

const ERR_RUNTIME: &str =
    "Reading picture subtitles on this computer needs \"Manga translation\" under Packages in Settings. Install it, or \
     choose Vision Keys under Settings > Subtitles.";
const ERR_CUSTOM_ID: &str = "A model from Hugging Face is written owner/name or owner/name/folder.";
pub const ERR_NO_KEYS: &str =
    "Vision Keys is on but has no enabled entry that can read pictures. Add a vision model (for example \
     ollamapull/qwen2.5vl), or turn Vision Keys off to read them with the main model.";
const ERR_NO_KEY_FOR: &str = "Vision Keys has no enabled entry with the model {model}.";
const ERR_KEYS_OFF: &str =
    "Vision Keys is off. Turn it on to read picture subtitles with {model}, or choose something else under \
     Settings > Subtitles.";
const SKIPPED: &str = "⏭️ Vision Keys: {model} is skipped for picture subtitles, it can't read pictures";
const KEYS_READ: &str = "👁️ Vision Keys: {count} entries read the pictures";
const MAIN_MODEL_READS: &str = "👁️ Vision Keys is off: the main model reads the pictures ({model})";
const MAIN_KEYS_READ: &str = "👁️ Vision Keys is off: the main API keys read the pictures";

fn rx(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("a valid pattern"))
}

fn auto_model(language: &str) -> &'static str {
    AUTO_MODELS.iter().find(|(name, _)| *name == language).map_or("qota", |(_, model)| model)
}

// ---- the settings ----------------------------------------------------------------------------------------

/// `model`: `auto` | a built-in model | `hf:owner/name[/folder]` | `pool` (every entry of Vision Keys) |
/// `pool:<model>` (the entries with that model).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct OcrSettings {
    pub model: String,
    pub language: String,
    pub use_detector: bool,
    pub skip_pinyin: bool,
    pub skip_romanization: bool,
    pub flatten: bool,
    pub system_prompt: String,
    pub user_prompt: String,
    pub workers: usize,
    pub api_delay: f64,
}

impl OcrSettings {
    pub fn load(cfg: &ConfigStore) -> Self {
        let word = |key: &str| cfg.get_str(key).unwrap_or_default().trim().to_string();
        let on = |key: &str| cfg.get_bool_any(&[key], true);
        let prompt = |key: &str, default: &str| match cfg.get(key).ok().flatten() {
            None | Some(Value::Null) => default.to_string(),
            Some(Value::String(text)) => text,
            Some(other) => other.to_string(),
        };
        let language = word("video_ocr_language").to_lowercase();
        let model = word("video_ocr_model");
        OcrSettings {
            model: if model.is_empty() { "auto".into() } else { model },
            language: if LANGUAGES.iter().any(|(value, _)| *value == language) { language } else { "auto".into() },
            use_detector: on("video_ocr_use_detector"),
            skip_pinyin: on("video_ocr_skip_pinyin_lines"),
            skip_romanization: on("video_ocr_skip_romanization_lines"),
            flatten: on("video_ocr_flatten_to_white"),
            system_prompt: prompt("video_ocr_system_prompt", DEFAULT_SYSTEM_PROMPT),
            user_prompt: prompt("video_ocr_user_prompt", DEFAULT_USER_PROMPT),
            workers: cfg.get_f64_any(&["video_ocr_workers"], 4.0).clamp(1.0, 64.0) as usize,
            api_delay: cfg.get_f64_any(&["video_ocr_api_delay"], 0.0).max(0.0),
        }
    }

    pub fn uses_keys(&self) -> bool {
        self.model == POOL || self.key_model().is_some()
    }

    /// The model of `pool:<model>`; None for every entry.
    fn key_model(&self) -> Option<&str> {
        self.model.strip_prefix("pool:")
    }

    /// What decides the text that comes out: pictures read with other settings are read again. `asked_language`: the
    /// video's language in the settings, for a track that doesn't say its own.
    pub fn fingerprint(&self, asked_language: &str) -> String {
        let mut parts = vec![json!(self.model), json!(self.flatten), json!(self.skip_pinyin), json!(self.skip_romanization)];
        if self.uses_keys() {
            parts.extend([json!(self.system_prompt), json!(self.user_prompt)]);
        } else {
            parts.extend([json!(self.language), json!(self.use_detector), json!(asked_language)]);
        }
        let digest = Sha256::digest(Value::Array(parts).to_string());
        digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
    }

    pub fn clean(&self, text: &str) -> String {
        clean_text(text, self.skip_pinyin, self.skip_romanization)
    }
}

/// The built-in models, in their order.
fn local_models() -> impl Iterator<Item = &'static ModelSpec> {
    manga::MANGA_MODEL_CATALOG.iter().filter(|spec| spec.role == ROLE && spec.id != DETECTOR)
}

/// `[video_ocr_model value, label]` for Settings: automatic, the local models, Vision Keys and each of its vision
/// models, and the user's own choice when it is none of them.
pub fn model_choices(cfg: &ConfigStore) -> Vec<(String, String)> {
    let mut rows: Vec<(String, String)> = vec![("auto".into(), AUTO_LABEL.into())];
    rows.extend(local_models().map(|s| (s.variant.into(), format!("{} ({:.0} MB)", s.name, s.files[0].size as f64 / 1e6))));
    rows.push((POOL.into(), POOL_LABEL.into()));
    let keys = cfg.get(KEYS).ok().flatten().unwrap_or_default();
    for entry in keys.as_array().into_iter().flatten() {
        let name = entry["model"].as_str().unwrap_or("").trim();
        let value = format!("{POOL}:{name}");
        if !name.is_empty() && vision_refusal(name).is_empty() && rows.iter().all(|(v, _)| *v != value) {
            rows.push((value, format!("Vision Keys: {name}")));
        }
    }
    let chosen = OcrSettings::load(cfg);
    if rows.iter().all(|(value, _)| *value != chosen.model) {
        let label = match (chosen.model.strip_prefix(CUSTOM_PREFIX), chosen.key_model()) {
            (Some(id), _) => format!("Hugging Face: {id}"),
            (_, Some(name)) => format!("Vision Keys: {name} (no entry)"),
            _ => chosen.model.clone(),
        };
        rows.push((chosen.model, label));
    }
    rows
}

/// The `video_ocr_model` value for a Hugging Face model the user typed.
pub fn custom_choice(text: &str) -> Result<String> {
    let (repo, folder) = parse_custom(text)?;
    Ok(if folder.is_empty() { format!("{CUSTOM_PREFIX}{repo}") } else { format!("{CUSTOM_PREFIX}{repo}/{folder}") })
}

// ---- the answer ------------------------------------------------------------------------------------------

/// A model saw the picture and did not finish: cut off, or refused.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
struct Unfinished(&'static str);

/// The model says that it ended by itself. An empty answer is then "no text in this picture" (a logo, a note).
pub(crate) fn finished(reason: Option<&str>) -> bool {
    let reason = reason.unwrap_or("").trim().to_lowercase();
    matches!(reason.as_str(), "stop" | "end_turn" | "stop_sequence" | "completed" | "complete" | "eos")
}

/// A model's answer, "" for a picture without text; an error when it did not read the whole picture.
fn answer(text: &str, given: Option<&str>) -> Result<String> {
    let (text, reason) = (text.trim(), given.filter(|r| !r.is_empty()).unwrap_or("stop").to_lowercase());
    if dispatch::is_truncated_finish_reason(Some(&reason)) {
        bail!(Unfinished("the answer was cut off"));
    }
    if ["filter", "safety", "prohibited", "refusal"].iter().any(|word| reason.contains(word)) {
        bail!(Unfinished("the service refused the picture"));
    }
    let failed = matches!(reason.as_str(), "error" | "other_error" | "cancelled" | "timeout");
    if failed || (text.is_empty() && !finished(given)) {
        bail!("the model sent no text");
    }
    Ok(text.to_string())
}

const TONES: &str = "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜüĀÁǍÀĒÉĚÈĪÍǏÌŌÓǑÒŪÚǓÙǕǗǙǛÜ";
const PINYIN: &str = "
    a ai an ang ao ba bai ban bang bao bei ben beng bi bian biao bie bin bing bo bu ca cai can cang cao ce cen
    ceng cha chai chan chang chao che chen cheng chi chong chou chu chuai chuan chuang chui chun chuo ci cong
    cou cu cuan cui cun cuo da dai dan dang dao de dei den deng di dia dian diao die ding diu dong dou du duan
    dui dun duo e ei en eng er fa fan fang fei fen feng fo fou fu ga gai gan gang gao ge gei gen geng gong gou
    gu gua guai guan guang gui gun guo ha hai han hang hao he hei hen heng hong hou hu hua huai huan huang hui
    hun huo ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun ka kai kan kang kao ke ken keng kong
    kou ku kua kuai kuan kuang kui kun kuo la lai lan lang lao le lei leng li lia lian liang liao lie lin ling
    liu lo long lou lu luan lue lun luo lv lü ma mai man mang mao me mei men meng mi mian miao mie min ming miu
    mo mou mu na nai nan nang nao ne nei nen neng ni nian niang niao nie nin ning niu nong nou nu nuan nue nuo
    nv nü o ou pa pai pan pang pao pei pen peng pi pian piao pie pin ping po pou pu qi qia qian qiang qiao qie
    qin qing qiong qiu qu quan que qun ran rang rao re ren reng ri rong rou ru ruan rui run ruo sa sai san sang
    sao se sen seng sha shai shan shang shao she shen sheng shi shou shu shua shuai shuan shuang shui shun shuo
    si song sou su suan sui sun suo ta tai tan tang tao te teng ti tian tiao tie ting tong tou tu tuan tui tun
    tuo wa wai wan wang wei wen weng wo wu xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun ya yan
    yang yao ye yi yin ying yo yong you yu yuan yue yun za zai zan zang zao ze zei zen zeng zha zhai zhan zhang
    zhao zhe zhen zheng zhi zhong zhou zhu zhua zhuai zhuan zhuang zhui zhun zhuo zi zong zou zu zuan zui zun
    zuo
";

fn is_cjk(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}' | '\u{ac00}'..='\u{d7a3}' | '\u{f900}'..='\u{faff}')
}

fn is_reading(line: &str) -> bool {
    !line.chars().any(|c| is_cjk(c) || c.is_numeric())
}

/// A pinyin reading: no Chinese and no digits, with tone marks or mostly valid syllables.
fn is_pinyin_line(line: &str) -> bool {
    static SYLLABLES: OnceLock<HashSet<&'static str>> = OnceLock::new();
    static TOKEN: OnceLock<Regex> = OnceLock::new();
    if !is_reading(line) {
        return false;
    }
    let plain = line.to_lowercase().replace("u:", "ü").replace('v', "ü");
    let tokens: Vec<&str> = rx(&TOKEN, "[a-zü]+").find_iter(&plain).map(|m| m.as_str()).collect();
    let syllables = SYLLABLES.get_or_init(|| PINYIN.split_whitespace().collect());
    let known = tokens.iter().filter(|t| syllables.contains(*t)).count();
    !tokens.is_empty() && (line.chars().any(|c| TONES.contains(c)) || known as f64 / tokens.len() as f64 >= 0.75)
}

/// A Latin reading (romaji...): two or more words of mostly plain letters.
fn is_romanization_line(line: &str) -> bool {
    let letters = line.chars().filter(char::is_ascii_alphabetic).count();
    if !is_reading(line) || letters < 3 {
        return false;
    }
    let meaningful = line.chars().filter(|c| !c.is_whitespace() && !r#",.;:'"!?()[]{}<>/\|_~`^+-"#.contains(*c)).count();
    let words = line.split(|c: char| !c.is_ascii_alphabetic() && !TONES.contains(c)).filter(|w| !w.is_empty()).count();
    letters as f64 / meaningful.max(1) as f64 >= 0.75 && words >= 2
}

/// The subtitle's lines without empty ones, code fences and, beside Chinese, Japanese or Korean text, its readings. A
/// bare "no" (a vision model's word for a picture without text) is nothing.
fn clean_text(text: &str, skip_pinyin: bool, skip_romanization: bool) -> String {
    let breaks = |c: char| matches!(c, '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}'..='\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}');
    let mut lines: Vec<String> = text
        .split(breaks)
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty() && !line.starts_with("```"))
        .collect();
    if lines.len() == 1 && lines[0].eq_ignore_ascii_case("no") {
        return String::new();
    }
    if lines.iter().any(|line| line.chars().any(is_cjk)) {
        lines.retain(|line| !(skip_pinyin && is_pinyin_line(line)) && !(skip_romanization && is_romanization_line(line)));
    }
    lines.join("\n")
}

// ---- the picture -----------------------------------------------------------------------------------------

const MARGIN: u32 = 24;

/// The picture a model can read: dark text on white, or (`flatten` off) on black as a player shows it.
fn load_picture(path: &Path, flatten: bool) -> Result<RgbImage> {
    let source = image::open(path).map_err(|e| anyhow!("{}: {e}", path.display()))?.into_rgba8();
    let mut picture = RgbaImage::from_pixel(source.width() + 2 * MARGIN, source.height() + 2 * MARGIN, Rgba([0; 4]));
    image::imageops::replace(&mut picture, &source, MARGIN as i64, MARGIN as i64);
    let (width, height) = picture.dimensions();
    if !flatten {
        let on_black = |c: u8, a: u8| ((c as u32 * a as u32 + 127) / 255) as u8;
        return Ok(RgbImage::from_fn(width, height, |x, y| {
            let Rgba([r, g, b, a]) = *picture.get_pixel(x, y);
            image::Rgb([on_black(r, a), on_black(g, a), on_black(b, a)])
        }));
    }
    let light = GrayImage::from_fn(width, height, |x, y| {
        let Rgba([r, g, b, _]) = *picture.get_pixel(x, y);
        Luma([((r as u32 * 19595 + g as u32 * 38470 + b as u32 * 7471 + 0x8000) >> 16) as u8])
    });
    let opaque = |x: u32, y: u32| picture.get_pixel(x, y)[3] >= 128;
    let (mut all, mut bright, mut edges, mut edge_light) = (0u64, 0u64, 0u64, 0u64);
    // the margin is see-through: every drawn pixel has eight neighbours
    for (x, y, level) in light.enumerate_pixels().filter(|(x, y, _)| opaque(*x, *y)) {
        all += 1;
        bright += (level[0] >= 128) as u64;
        if !(y - 1..=y + 1).all(|v| (x - 1..=x + 1).all(|u| opaque(u, v))) {
            edges += 1;
            edge_light += level[0] as u64;
        }
    }
    let share = bright as f64 / all.max(1) as f64;
    // the letters' outline: it must disappear into the background, or the letters look hollow
    let dark_edge = edges == 0 || (edge_light as f64) / (edges as f64) < 128.0;
    let light_letters = share > 0.95 || (share >= 0.05 && dark_edge); // on black, then turned around
    Ok(RgbImage::from_fn(width, height, |x, y| {
        let (level, alpha) = (light.get_pixel(x, y)[0] as u32, picture.get_pixel(x, y)[3] as u32);
        let level = if light_letters { level } else { 255 - level };
        image::Rgb([255 - (level * alpha / 255) as u8; 3])
    }))
}

/// The PNG sent to a vision model (`flatten` off: the picture as it is in the video).
fn picture_bytes(path: &Path, flatten: bool) -> Result<Vec<u8>> {
    if !flatten {
        return Ok(std::fs::read(path)?);
    }
    let mut out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(load_picture(path, true)?).into_luma8().write_to(&mut out, ImageFormat::Png)?;
    Ok(out.into_inner())
}

// ---- reading on this computer ----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
struct Area {
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
}

impl Area {
    fn height(&self) -> f64 {
        self.bottom - self.top
    }
    fn tall(&self) -> bool {
        self.height() > 1.5 * (self.right - self.left)
    }
}

/// Lines read with a lower mean character score are not text (RapidOCR's own limit).
const MIN_SCORE: f64 = 0.5;
/// The detector overlooked something (a short word) when more than this share of the ink is outside its boxes.
const MISSED: f64 = 0.03;

/// The boxes to read, in reading order, from the detector's: those side by side are one line (a recognizer reads a
/// whole line better than its words), except across a wide gap. Columns of vertical text go from the right to the left.
fn line_boxes(mut boxes: Vec<Area>) -> Vec<Area> {
    let tall = boxes.iter().filter(|b| b.tall()).count();
    if tall * 2 > boxes.len() && boxes.iter().any(|b| b.height() >= 60.0) {
        boxes.sort_by(|a, b| b.right.total_cmp(&a.right));
        return boxes;
    }
    boxes.sort_by(|a, b| (a.top + a.bottom).total_cmp(&(b.top + b.bottom)));
    let mut rows: Vec<Vec<Area>> = Vec::new();
    for area in boxes {
        if let Some(row) = rows.last_mut() {
            let top = row.iter().map(|b| b.top).fold(f64::INFINITY, f64::min);
            let bottom = row.iter().map(|b| b.bottom).fold(f64::NEG_INFINITY, f64::max);
            if bottom.min(area.bottom) - top.max(area.top) >= 0.5 * (bottom - top).min(area.height()) {
                row.push(area);
                continue;
            }
        }
        rows.push(vec![area]);
    }
    let mut lines: Vec<Area> = Vec::new();
    for mut row in rows {
        row.sort_by(|a, b| a.left.total_cmp(&b.left));
        let height = row.iter().map(|b| b.bottom).fold(f64::NEG_INFINITY, f64::max)
            - row.iter().map(|b| b.top).fold(f64::INFINITY, f64::min);
        let first = lines.len();
        for area in row {
            match lines[first..].last_mut() {
                Some(last) if area.left - last.right <= 2.0 * height => {
                    last.top = last.top.min(area.top);
                    last.right = last.right.max(area.right);
                    last.bottom = last.bottom.max(area.bottom);
                }
                _ => lines.push(area),
            }
        }
    }
    lines
}

/// `(top, bottom)` of the text lines from the number of dark pixels in each row; a thin band (dots, accents, furigana)
/// belongs to its nearest line.
fn text_bands(ink: &[u64]) -> Vec<(usize, usize)> {
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut start = None;
    for (number, count) in ink.iter().chain([&0]).enumerate() {
        match start {
            None if *count > 0 => start = Some(number),
            Some(from) if *count == 0 => {
                bands.push((from, number));
                start = None;
            }
            _ => {}
        }
    }
    while bands.len() > 1 {
        let tallest = bands.iter().map(|(top, bottom)| bottom - top).max().unwrap_or(0) as f64;
        let Some(thin) = bands.iter().position(|(top, bottom)| ((bottom - top) as f64) < 0.45 * tallest) else { break };
        let above = (thin > 0).then(|| bands[thin].0 - bands[thin - 1].1);
        let below = bands.get(thin + 1).map(|next| next.0 - bands[thin].1);
        let other = match (above, below) {
            (Some(_), None) => thin - 1,
            (Some(above), Some(below)) if above < below => thin - 1,
            _ => thin,
        };
        bands[other].1 = bands[other + 1].1;
        bands.remove(other + 1);
    }
    bands
}

/// `(text, mean character score)` of a picture's lines.
type Lines = Vec<(String, f64)>;

/// One PP-OCR recognizer with the detector. Without it, and where it overlooked a part, the picture is cut into lines at
/// its empty rows.
pub struct LocalReader {
    engine: RapidOcr,
    use_detector: bool,
    flatten: bool,
}

impl LocalReader {
    fn load(detector: &Path, model: &Path, characters: &Path, use_detector: bool, flatten: bool) -> Result<Self> {
        let engine = RapidOcr::load(detector, &[(model.to_path_buf(), characters.to_path_buf())])?;
        Ok(LocalReader { engine, use_detector, flatten })
    }

    fn areas(&self, picture: &RgbImage) -> Result<Vec<Area>> {
        let (width, height) = picture.dimensions();
        let dark = |x: u32, y: u32| {
            let level = picture.get_pixel(x, y).0.into_iter().max().unwrap_or(0);
            if self.flatten { level < 160 } else { level > 95 }
        };
        if self.use_detector {
            let found: Vec<Area> = self
                .engine
                .detect_lines(picture)?
                .into_iter()
                .map(|[left, top, right, bottom]| Area {
                    left: left as f64,
                    top: top as f64,
                    right: right as f64,
                    bottom: bottom as f64,
                })
                .collect();
            let near = |x: u32, y: u32| {
                let (x, y) = (x as f64, y as f64);
                found.iter().any(|b| x >= b.left - 6.0 && x < b.right + 7.0 && y >= b.top - 6.0 && y < b.bottom + 7.0)
            };
            let (mut ink, mut left) = (0u64, 0u64);
            for (x, y, _) in picture.enumerate_pixels().filter(|(x, y, _)| dark(*x, *y)) {
                ink += 1;
                left += !near(x, y) as u64;
            }
            if !found.is_empty() && left as f64 <= MISSED * ink as f64 {
                return Ok(line_boxes(found));
            }
        }
        let ink: Vec<u64> = (0..height).map(|y| (0..width).filter(|x| dark(*x, y)).count() as u64).collect();
        let area = |(top, bottom): (usize, usize)| {
            let mut columns = (0..width).filter(|x| (top..bottom).any(|y| dark(*x, y as u32)));
            let first = columns.next()?;
            Some(Area {
                left: first as f64 - 8.0,
                top: top as f64 - 4.0,
                right: columns.last().unwrap_or(first) as f64 + 9.0,
                bottom: bottom as f64 + 4.0,
            })
        };
        Ok(text_bands(&ink).into_iter().filter_map(area).collect())
    }

    fn lines(&self, path: &Path) -> Result<Lines> {
        let picture = load_picture(path, self.flatten)?;
        let (width, height) = picture.dimensions();
        let mut lines = Vec::new();
        for area in self.areas(&picture)? {
            let (left, top) = (area.left.max(0.0) as u32, area.top.max(0.0) as u32);
            let (right, bottom) = ((area.right as u32 + 1).min(width), (area.bottom as u32 + 1).min(height));
            let mut line =
                image::imageops::crop_imm(&picture, left, top, right.saturating_sub(left), bottom.saturating_sub(top)).to_image();
            if area.tall() && area.height() >= 60.0 {
                line = image::imageops::rotate270(&line);
            }
            let (text, score) = self.engine.read_line(&line)?;
            lines.push((text.trim().to_string(), score as f64));
        }
        Ok(lines)
    }

    pub fn read(&self, path: &Path) -> Result<String> {
        let lines = self.lines(path)?.into_iter().filter(|(text, score)| !text.is_empty() && *score >= MIN_SCORE);
        Ok(lines.map(|(text, _)| text).collect::<Vec<_>>().join("\n"))
    }
}

// ---- which model reads -----------------------------------------------------------------------------------

/// The value of [`LANGUAGES`] for a track's language: "auto" when it doesn't say, an error when no local model reads it.
/// Left out: languages without a model (Hebrew, Bengali...) and those with letters their script's model doesn't know
/// (Vietnamese, Romanian, Serbian, Kazakh...).
fn track_language(language: &str) -> Result<&'static str> {
    #[rustfmt::skip]
    let value = match language_code(language) {
        "" => "auto",
        "ko" => "korean",
        "ja" => "japanese",
        "zh" => "chinese-simplified",
        "en" => "english",
        "el" => "greek",
        "th" => "thai",
        "ta" => "tamil",
        "te" => "telugu",
        "ru" | "uk" | "bg" => "cyrillic",
        "ar" | "fa" | "ur" => "arabic",
        "hi" | "mr" | "ne" => "devanagari",
        "es" | "fr" | "de" | "it" | "pt" | "tr" | "uz" | "id" | "ms" | "fil" | "nl" | "pl" | "sv" | "cs" | "ca" | "hr" | "sk" | "sl" | "hu" | "da" | "fi" | "no" | "sw" | "af" | "zu" | "is" | "et" | "lt" | "sq" | "bs" | "ga" | "cy" | "eu" | "gl" | "la" => "latin",
        code => {
            let name = video_media::LANGUAGES.iter().find(|row| row.0 == code).map_or(language, |row| row.2);
            bail!(
                "No model on this computer reads {name} well. Under Settings > Subtitles choose Vision Keys, or a \
                 subtitle language to try anyway."
            )
        }
    };
    Ok(value)
}

/// The subtitle language (`ja`) of a value of [`LANGUAGES`]; "" when it stands for several.
fn language_of(value: &str) -> &'static str {
    match value {
        "korean" => "ko",
        "japanese" => "ja",
        "chinese-simplified" | "chinese-traditional" => "zh",
        "english" => "en",
        "arabic" => "ar",
        "greek" => "el",
        "thai" => "th",
        "tamil" => "ta",
        "telugu" => "te",
        _ => "",
    }
}

/// A probe that reads with this mean score or a higher one knows the script.
const CONFIDENT: f64 = 0.9;

/// The language of [`LANGUAGES`] a text's letters belong to; "" without letters. Latin letters are English until one has
/// an accent; a tenth of kana among Chinese characters is Japanese. One Chinese, Japanese or Korean character counts as
/// three letters: a line of those often has a Latin name in it.
fn script_language(text: &str) -> &'static str {
    const NAMES: [&str; 10] = [
        "korean", "japanese", "chinese-simplified", "cyrillic", "arabic", "greek", "thai", "devanagari", "tamil", "telugu",
    ];
    let mut counts = [0usize; NAMES.len()];
    let (mut latin, mut accents) = (0usize, false);
    for c in text.chars() {
        let script = match c {
            '\u{ac00}'..='\u{d7a3}' => 0,
            '\u{3040}'..='\u{30ff}' => 1,
            '\u{3400}'..='\u{9fff}' => 2,
            '\u{0400}'..='\u{04ff}' => 3,
            '\u{0600}'..='\u{06ff}' => 4,
            '\u{0370}'..='\u{03ff}' => 5,
            '\u{0e00}'..='\u{0e7f}' => 6,
            '\u{0900}'..='\u{097f}' => 7,
            '\u{0b80}'..='\u{0bff}' => 8,
            '\u{0c00}'..='\u{0c7f}' => 9,
            _ => {
                let accent = matches!(c, '\u{c0}'..='\u{24f}' | '\u{1e00}'..='\u{1eff}');
                accents |= accent;
                latin += (accent || c.is_ascii_alphabetic()) as usize;
                continue;
            }
        };
        counts[script] += 1;
    }
    if counts[1] > 0 && counts[1] * 9 >= counts[2] {
        counts[1] += std::mem::take(&mut counts[2]);
    }
    counts[..3].iter_mut().for_each(|count| *count *= 3);
    let best = (0..NAMES.len()).rev().max_by_key(|n| counts[*n]).unwrap_or(0); // of equals the first
    match (latin > counts[best], accents) {
        (true, true) => "latin",
        (true, false) => "english",
        _ if counts[best] > 0 => NAMES[best],
        _ => "",
    }
}

/// The language of the sampled pictures. `read(model) -> lines` reads them all with one model. Qota-OCR (Korean,
/// Japanese, Chinese, English) and the Latin model are tried first. They also "read" Russian and Greek as look-alike
/// Latin letters, so those two have a say in Latin text; the other scripts only when nothing is certain.
fn detect_language(mut read: impl FnMut(&str) -> Result<Lines>) -> Result<&'static str> {
    let mut probe = |model: &str| -> Result<(f64, String)> {
        let lines: Lines = read(model)?.into_iter().filter(|(text, _)| !text.trim().is_empty()).collect();
        let weight: usize = lines.iter().map(|(text, _)| text.chars().count()).sum();
        let sum: f64 = lines.iter().map(|(text, score)| score * text.chars().count() as f64).sum();
        let text = lines.into_iter().map(|(text, _)| text).collect::<Vec<_>>().join("\n");
        Ok((if weight > 0 { sum / weight as f64 } else { 0.0 }, text))
    };
    let (first, second) = (probe("qota")?, probe("ppocrv5-latin")?);
    let (mut score, text) = if second.0 > first.0 { second } else { first };
    let mut language = script_language(&text);
    if matches!(language, "" | "english" | "latin") {
        let mut others = vec!["cyrillic", "greek"];
        if score < CONFIDENT {
            others.extend(["arabic", "thai", "devanagari", "tamil", "telugu"]);
        }
        for name in others {
            let (found, words) = probe(auto_model(name))?;
            if found > score && script_language(&words) == name {
                (score, language) = (found, name);
            }
        }
    }
    Ok(if language.is_empty() { "english" } else { language })
}

/// `count` pictures spread evenly over the video.
fn sample<T: Clone>(paths: &[T], count: usize) -> Vec<T> {
    if paths.len() <= count {
        return paths.to_vec();
    }
    (0..count).map(|n| paths[((n as f64 + 0.5) * paths.len() as f64 / count as f64) as usize].clone()).collect()
}

// ---- a recognizer from Hugging Face ----------------------------------------------------------------------

/// `(owner/name, folder)` of an id or a huggingface.co address.
fn parse_custom(text: &str) -> Result<(String, String)> {
    static ADDRESS: OnceLock<Regex> = OnceLock::new();
    static NAME: OnceLock<Regex> = OnceLock::new();
    let text = rx(&ADDRESS, r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/").replace(text.trim(), "").into_owned();
    let text = text.strip_prefix(CUSTOM_PREFIX).unwrap_or(&text).trim_matches('/');
    let mut parts: Vec<&str> = text.split('/').collect();
    if parts.len() >= 4 && matches!(parts[2], "tree" | "blob" | "resolve") {
        parts.drain(2..4);
    }
    if parts.len() < 2
        || parts.iter().any(|part| matches!(*part, "" | "." | ".."))
        || !parts[..2].iter().all(|part| rx(&NAME, r"^[A-Za-z0-9._-]+$").is_match(part))
        || text.contains('\\')
    {
        bail!(ERR_CUSTOM_ID);
    }
    Ok((parts[..2].join("/"), parts[2..].join("/")))
}

fn parent_of(name: &str) -> &str {
    name.rsplit_once('/').map_or("", |(folder, _)| folder)
}

fn base_of(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

/// `(recognizer, characters)` among a repository's files: the .onnx in `folder` whose name says "rec" (never a detector
/// or classifier), then the shortest path; the characters nearest to it.
fn pick_custom_files(names: &[String], folder: &str) -> Option<(String, String)> {
    static OTHER: OnceLock<Regex> = OnceLock::new();
    let inside = |name: &str| folder.is_empty() || name == folder || name.starts_with(&format!("{folder}/"));
    let mut models: Vec<&String> = names
        .iter()
        .filter(|name| {
            let lower = name.to_lowercase();
            inside(name) && lower.ends_with(".onnx") && !rx(&OTHER, r"(?:^|[/_.-])(?:det|cls)(?:[/_.-]|$)").is_match(&lower)
        })
        .collect();
    models.sort_by_key(|n| (!n.to_lowercase().contains("rec"), n.matches('/').count(), n.chars().count(), n.to_string()));
    let is_characters = |name: &str| {
        let base = base_of(name).to_lowercase();
        matches!(base.as_str(), "preprocessor_config.json" | "inference.yml" | "inference.yaml")
            || (base.ends_with(".txt") && ["dict", "keys", "char"].iter().any(|word| base.contains(word)))
    };
    for model in models {
        let mut at = parent_of(model);
        loop {
            let near = names.iter().filter(|n| parent_of(n) == at && is_characters(n));
            if let Some(found) = near.min_by_key(|n| (!n.to_lowercase().ends_with(".txt"), n.chars().count(), n.to_string())) {
                return Some((model.clone(), found.clone()));
            }
            if at.is_empty() {
                break;
            }
            at = parent_of(at);
        }
    }
    None
}

type Log<'a> = &'a (dyn Fn(&str, String) + Send + Sync);

/// The files of a recognizer from Hugging Face: checked against the listing (SHA-256 of the model, the size of a small
/// file) and kept; no network when they are here.
async fn download_custom(data_dir: &Path, repo: &str, folder: &str, log: Log<'_>, cancel: &CancellationToken) -> Result<(PathBuf, PathBuf)> {
    static UNSAFE: OnceLock<Regex> = OnceLock::new();
    let name = format!("{repo}/{folder}");
    let name = rx(&UNSAFE, r"[^A-Za-z0-9._-]+").replace_all(name.trim_matches('/'), "_").into_owned();
    let place = manga::manga_models_dir(data_dir).join("subtitle_ocr").join(format!("custom-{name}"));
    let listed = place.join("files.json");
    let known: Vec<String> = std::fs::read(&listed).ok().and_then(|data| serde_json::from_slice(&data).ok()).unwrap_or_default();
    if let [model, characters] = known.iter().map(|n| place.join(base_of(n))).collect::<Vec<_>>().as_slice() {
        if model.is_file() && characters.is_file() {
            return Ok((model.clone(), characters.clone()));
        }
    }
    let client = manga_deps::download_client();
    let ask = client.get(format!("https://huggingface.co/api/models/{repo}?blobs=true")).timeout(Duration::from_secs(60));
    let info: Value = ask.send().await?.error_for_status()?.json().await?;
    let files: HashMap<String, &Value> = info["siblings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| Some((row["rfilename"].as_str()?.to_string(), row)))
        .collect();
    let mut names: Vec<String> = files.keys().cloned().collect();
    names.sort();
    let Some((model, characters)) = pick_custom_files(&names, folder) else {
        bail!(
            "{repo} has no PP-OCR text recognizer: an .onnx file with a dict .txt, an inference.yml or a \
             preprocessor_config.json beside it."
        );
    };
    let revision = info["sha"].as_str().unwrap_or("main");
    let targets = [(&characters, base_of(&characters).to_string()), (&model, "rec.onnx".to_string())];
    for (name, target) in &targets {
        let row = files[name.as_str()];
        let (size, sha256) = (row["size"].as_u64(), row["lfs"]["sha256"].as_str());
        if sha256.is_some() {
            log("info", format!("📥 Downloading {repo}/{name} ({:.0} MB)...", size.unwrap_or(0) as f64 / 1e6));
        } else if size.unwrap_or(0) > 5_000_000 {
            bail!("{repo}/{name} is too large for a list of characters.");
        }
        let mut url = reqwest::Url::parse("https://huggingface.co")?;
        url.path_segments_mut().map_err(|_| anyhow!("no path"))?.extend(repo.split('/')).push("resolve").push(revision).extend(name.split('/'));
        manga_deps::download_verified(&client, url.as_str(), &place.join(target), size, sha256, cancel, &mut |_| {}).await?;
    }
    std::fs::write(&listed, json!(["rec.onnx", targets[0].1]).to_string())?;
    Ok((place.join("rec.onnx"), place.join(&targets[0].1)))
}

// ---- a reader for a run ----------------------------------------------------------------------------------

/// A built-in model's files, downloaded when they are not here yet.
async fn registered(data_dir: &Path, spec: &ModelSpec, log: Log<'_>, cancel: &CancellationToken) -> Result<Vec<PathBuf>> {
    if !manga::model_installed(data_dir, spec.id) {
        log("info", format!("📥 Downloading {} ({:.0} MB)...", spec.name, spec.files[0].size as f64 / 1e6));
        let client = manga_deps::download_client();
        manga::download_manga_model_with(&client, data_dir, spec.id, cancel, &mut |_| {}).await.map_err(|e| {
            if cancel.is_cancelled() { anyhow!("Cancelled") } else { anyhow!("{} could not be downloaded: {e}", spec.name) }
        })?;
    }
    Ok(spec.files.iter().map(|f| manga::manga_models_dir(data_dir).join(f.filename)).collect())
}

/// `(reader, the subtitles' language)` for a run that reads on this computer. `language`: what the track says;
/// `pictures`: the files, for finding it out. Runs on a blocking thread of the runtime.
pub fn open_local(
    data_dir: &Path,
    settings: &OcrSettings,
    language: &str,
    pictures: &[PathBuf],
    log: Log,
    cancel: &CancellationToken,
) -> Result<(Arc<LocalReader>, String)> {
    manga_deps::ensure_ort(data_dir).map_err(|e| match e.to_string() {
        text if text == manga_deps::NOT_INSTALLED => anyhow!(ERR_RUNTIME),
        text => anyhow!(text),
    })?;
    let wait = tokio::runtime::Handle::current();
    let spec = manga::model_spec(DETECTOR).ok_or_else(|| anyhow!("no detector"))?;
    let detector = wait.block_on(registered(data_dir, spec, log, cancel))?.remove(0);
    let mut readers: HashMap<String, Arc<LocalReader>> = HashMap::new();
    let mut reader = |model: &str| -> Result<Arc<LocalReader>> {
        if let Some(reader) = readers.get(model) {
            return Ok(reader.clone());
        }
        let (recognizer, characters) = if model.starts_with(CUSTOM_PREFIX) {
            let (repo, folder) = parse_custom(model)?;
            wait.block_on(download_custom(data_dir, &repo, &folder, log, cancel)).map_err(|e| match e.downcast_ref::<reqwest::Error>() {
                Some(_) => anyhow!("{repo} could not be downloaded from Hugging Face: {e}"),
                None => e,
            })?
        } else {
            let spec = local_models()
                .find(|s| s.variant == model)
                .ok_or_else(|| anyhow!("{model} is not a subtitle OCR model. Choose one under Settings > Subtitles."))?;
            let mut files = wait.block_on(registered(data_dir, spec, log, cancel))?;
            (files.remove(0), files.remove(0))
        };
        let made = LocalReader::load(&detector, &recognizer, &characters, settings.use_detector, settings.flatten)?;
        readers.insert(model.to_string(), Arc::new(made));
        Ok(readers[model].clone())
    };
    let mut found = language_code(language);
    if settings.model != "auto" {
        return Ok((reader(&settings.model)?, found.into()));
    }
    let mut chosen = if settings.language == "auto" { track_language(language)? } else { &settings.language };
    if chosen == "auto" {
        let some = sample(pictures, 6);
        log("info", "🔎 The track doesn't say its language; looking at a few pictures...".into());
        chosen = detect_language(|model| {
            let reader = reader(model)?;
            let mut lines = Vec::new();
            for path in &some {
                if cancel.is_cancelled() {
                    bail!("Cancelled");
                }
                lines.extend(reader.lines(path)?);
            }
            Ok(lines)
        })?;
        let name = LANGUAGES.iter().find(|(value, _)| *value == chosen).map_or(chosen, |(_, name)| name);
        log("info", format!("🔎 Language of the pictures: {name}"));
    }
    if found.is_empty() {
        found = language_of(chosen);
    }
    Ok((reader(auto_model(chosen))?, found.into()))
}

const CONTEXT: KeyContext = KeyContext::SubtitleOcr;

/// The models of the enabled entries that can't read pictures.
fn unread_models(keys: &[Value]) -> Vec<&str> {
    let mut models = Vec::new();
    for key in keys {
        let model = key["model"].as_str().unwrap_or("").trim();
        let off = key["disabled_contexts"].as_array().is_some_and(|list| list.contains(&json!(CONTEXT.as_str())));
        if key["enabled"].as_bool().unwrap_or(true) && !off && !vision_refusal(model).is_empty() && !models.contains(&model) {
            models.push(model);
        }
    }
    models
}

/// Reads pictures with the vision models of Vision Keys, narrowed to the chosen model. As for every image OCR, the pool's
/// switch decides: on without an entry that can read is an error, off leaves the pictures to the main multi-key pool when
/// it is on, else to the main key and model. A model chosen by name needs the pool on.
pub struct VisionReader {
    config: ConfigStore,
    providers: Arc<Mutex<ProviderRegistry>>,
    rotators: ContextRotators,
    model: String,
    settings: OcrSettings,
    retries: usize,
    bus: EventBus,
    job_id: String,
    book_id: String,
}

impl VisionReader {
    /// An error when nothing in the pool, or not the main model, can read pictures.
    pub fn new(
        cfg: &ConfigStore,
        providers: &Arc<Mutex<ProviderRegistry>>,
        settings: &OcrSettings,
        bus: &EventBus,
        job_id: &str,
        book_id: &str,
    ) -> Result<Self> {
        let use_pool = cfg.get_bool_any(&[TOGGLE], false);
        if let (false, Some(model)) = (use_pool, settings.key_model()) {
            bail!(ERR_KEYS_OFF.replace("{model}", model));
        }
        let all = cfg.get(KEYS).ok().flatten().unwrap_or_default();
        let all = all.as_array().map(Vec::as_slice).unwrap_or_default();
        let keys = vision_entries(all, settings.key_model().unwrap_or(""));
        let mut values = Map::new();
        for (key, value) in [
            (KEYS, json!(keys)),
            ("delay", json!(settings.api_delay)),
            ("delay_max", json!(settings.api_delay)),
        ] {
            values.insert(key.into(), value);
        }
        let config = cfg.with_values(values);
        let model = config.get_str("model").unwrap_or_default();
        let rotators = dispatch::build_context_rotators(&config, providers, CONTEXT, &model);
        let skipped: Vec<&str> = if use_pool && settings.key_model().is_none() { unread_models(all) } else { vec![] };
        for model in skipped {
            bus.log_stage(job_id, book_id, "subtitle_ocr", "info", "subtitle_ocr", SKIPPED.replace("{model}", model), None);
        }
        if use_pool && rotators.primary_pool_name != "qa_scan" {
            match settings.key_model() {
                Some(model) => bail!(ERR_NO_KEY_FOR.replace("{model}", model)),
                None => bail!(ERR_NO_KEYS),
            }
        }
        if rotators.primary_pool_name == "main" && !vision_refusal(&model).is_empty() {
            bail!(vision_refusal(&model));
        }
        let reader = VisionReader {
            retries: config.get_u64_any(&["max_retries"], 7).clamp(1, 10) as usize,
            config,
            providers: providers.clone(),
            rotators,
            model,
            settings: settings.clone(),
            bus: bus.clone(),
            job_id: job_id.into(),
            book_id: book_id.into(),
        };
        match reader.rotators.primary_pool_name.as_str() {
            "qa_scan" => reader.log("info", KEYS_READ.replace("{count}", &reader.rotators.primary.len().to_string())),
            "main" => reader.log("info", MAIN_MODEL_READS.replace("{model}", &reader.model)),
            _ => reader.log("info", MAIN_KEYS_READ.into()),
        }
        Ok(reader)
    }

    fn log(&self, level: &str, text: String) {
        self.bus.log_stage(&self.job_id, &self.book_id, "subtitle_ocr", level, "subtitle_ocr", text, None);
    }

    /// The text in one picture, "" when every key that answered saw none. A key that fails is out for this picture and
    /// the next one reads it; a rate-limited one rests once first.
    pub async fn read(&self, path: &Path, cancel: &CancellationToken) -> Result<String> {
        let (file, flatten) = (path.to_path_buf(), self.settings.flatten);
        let png = tokio::task::spawn_blocking(move || picture_bytes(&file, flatten)).await??;
        let request = CompletionRequest {
            system_prompt: if self.settings.system_prompt.trim().is_empty() { String::new() } else { self.settings.system_prompt.clone() },
            messages: vec![ChatMessage { role: "user".into(), content: self.settings.user_prompt.clone() }],
            images: vec![ImageAttachment { mime: "image/png".into(), data_b64: STANDARD.encode(png) }],
            temperature: Some(self.config.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32),
            ..Default::default()
        };
        let keys = &self.rotators.primary;
        let (mut failed, mut rested): (HashSet<i64>, HashSet<i64>) = Default::default();
        let mut last: Option<anyhow::Error> = None;
        let (mut no_text, mut unfinished) = (false, false);
        loop {
            let entry = match keys.pick_for(Some(CONTEXT), &failed) {
                PoolPick::Ready(entry) => entry,
                PoolPick::AllCoolingDown { wait_secs, .. } => {
                    self.log("warn", format!("⏳ Vision Keys: every key is resting, waiting {wait_secs}s"));
                    tokio::select! {
                        _ = cancel.cancelled() => bail!("Cancelled"),
                        _ = tokio::time::sleep(Duration::from_secs(wait_secs)) => continue,
                    }
                }
                PoolPick::Empty if no_text && !unfinished => return Ok(String::new()),
                PoolPick::Empty => return Err(last.unwrap_or_else(|| anyhow!(ERR_NO_KEYS))),
            };
            let mut tried = failed.clone();
            tried.insert(entry.id);
            let others = keys.has_ready(Some(CONTEXT), &tried);
            let error = match self.send(&entry, &request, path, others, cancel).await {
                Ok(text) => {
                    keys.record_success(entry.id);
                    if !text.is_empty() {
                        return Ok(text);
                    }
                    no_text = true; // the next key looks at the picture too
                    failed.insert(entry.id);
                    continue;
                }
                Err(_) if cancel.is_cancelled() => bail!("Cancelled"),
                Err(error) => error,
            };
            unfinished |= error.is::<Unfinished>() || error.is::<dispatch::BlockedResponse>();
            keys.record_error(entry.id, &error.to_string());
            if others && dispatch::is_rate_limit_error(&error.to_string()) && rested.insert(entry.id) {
                keys.mark_cooldown(entry.id, entry.cooldown_secs.max(1) as i64);
            } else {
                failed.insert(entry.id);
            }
            if others {
                self.log("warn", format!("⚠️ Vision Keys: {} failed: {error}", entry.name));
            }
            last = Some(error);
        }
    }

    /// One request with one key; retried only when no other key could take over.
    async fn send(
        &self,
        entry: &KeyPoolEntry,
        request: &CompletionRequest,
        path: &Path,
        others: bool,
        cancel: &CancellationToken,
    ) -> Result<String> {
        let refusal = vision_refusal(if entry.model.trim().is_empty() { &self.model } else { &entry.model });
        if !refusal.is_empty() {
            bail!(refusal);
        }
        let rotators = ContextRotators {
            primary: KeyRotator::new(vec![entry.clone()]),
            fallback: KeyRotator::new(vec![]),
            truncation: KeyRotator::new(vec![]),
            ..self.rotators.clone()
        };
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let result = dispatch::dispatch_completion(DispatchContext {
            config: &self.config,
            providers: &self.providers,
            rotators: &rotators,
            default_model_spec: &self.model,
            base_req: &CompletionRequest { model: self.model.clone(), ..request.clone() },
            max_retries: if others { 1 } else { self.retries },
            cancel,
            soft_stop: None,
            bus: Some(&self.bus),
            job_id: &self.job_id,
            book_id: &self.book_id,
            stage: "subtitle_ocr",
            tag: &name,
            chapter_key: &name,
            allow_streaming: false,
            check_refusals: false,
            retry_truncated: false,
        })
        .await?;
        answer(&result.response.text, result.response.finish_reason.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;

    fn cases() -> Value {
        serde_json::from_str(include_str!("../../../../../tests/fixtures/subtitle_ocr_cases.json")).unwrap()
    }

    fn list(value: &Value) -> &Vec<Value> {
        value.as_array().unwrap()
    }

    fn s(value: &Value) -> &str {
        value.as_str().unwrap()
    }

    fn config(values: &Value) -> ConfigStore {
        ConfigStore::new(Db::open_in_memory().unwrap()).with_values(values.as_object().unwrap().clone())
    }

    /// A result as the cases write it: the value, or `{"error": text}`.
    fn shown<T: serde::Serialize>(result: Result<T>) -> Value {
        result.map_or_else(|e| json!({"error": e.to_string()}), |v| json!(v))
    }

    fn lines(value: &Value) -> Lines {
        list(value).iter().map(|l| (s(&l[0]).to_string(), l[1].as_f64().unwrap())).collect()
    }

    #[test]
    fn the_tables_match_python() {
        let c = cases();
        assert_eq!((json!(DEFAULT_SYSTEM_PROMPT), json!(DEFAULT_USER_PROMPT)), (c["prompts"]["system"].clone(), c["prompts"]["user"].clone()));
        for (name, text) in [
            ("MAIN_MODEL_READS", MAIN_MODEL_READS), ("MAIN_KEYS_READ", MAIN_KEYS_READ), ("KEYS_READ", KEYS_READ), ("SKIPPED", SKIPPED),
            ("ERR_NO_KEYS", ERR_NO_KEYS), ("ERR_NO_KEY_FOR", ERR_NO_KEY_FOR), ("ERR_KEYS_OFF", ERR_KEYS_OFF),
        ] {
            assert_eq!(text, s(&c["texts"][name]), "{name}");
        }
        assert_eq!(json!(LANGUAGES), c["languages"]);
        assert_eq!(json!(AUTO_MODELS.iter().copied().collect::<HashMap<_, _>>()), c["auto_models"]);
        let file = |f: &manga::ModelFile, row: &Value| {
            let url = format!("https://huggingface.co/{}/resolve/{}/{}", s(&row[0]), s(&row[1]), s(&row[2]));
            assert_eq!((f.url, f.sha256, f.size), (url.as_str(), s(&row[3]), row[4].as_u64().unwrap()));
        };
        for (spec, row) in local_models().zip(list(&c["models"])) {
            assert_eq!((spec.variant, spec.files.len()), (s(&row["value"]), 2));
            file(&spec.files[0], &row["model"]);
            file(&spec.files[1], &row["characters"]);
        }
        assert_eq!(local_models().count(), list(&c["models"]).len());
        file(&manga::model_spec(DETECTOR).unwrap().files[0], &c["detector"]);
    }

    #[test]
    fn settings_and_choices_match_python() {
        let c = cases();
        for case in list(&c["settings"]) {
            let loaded = OcrSettings::load(&config(&case["config"]));
            let values = json!(loaded);
            for (key, value) in case["settings"].as_object().unwrap() {
                assert_eq!(&values[key], value, "{key} of {}", case["config"]);
            }
            assert_eq!(json!(loaded.system_prompt == DEFAULT_SYSTEM_PROMPT), case["system_is_default"]);
            assert_eq!(json!(loaded.user_prompt), case["user"]);
            assert_eq!(json!(loaded.uses_keys()), case["uses_keys"]);
            assert_eq!(json!(loaded.key_model().unwrap_or("")), case["key_model"]);
            assert_eq!(json!(loaded.fingerprint("ja")), case["fingerprint"], "{}", case["config"]);
        }
        for case in list(&c["choices"]) {
            assert_eq!(json!(model_choices(&config(&case["config"]))), case["rows"]);
        }
    }

    #[test]
    fn texts_and_boxes_match_python() {
        let c = cases();
        for case in list(&c["answers"]) {
            assert_eq!(shown(answer(case[0].as_str().unwrap_or(""), case[1].as_str())), case[2], "{case}");
        }
        for case in list(&c["clean"]) {
            assert_eq!(clean_text(s(&case[0]), case[1] == true, case[2] == true), s(&case[3]), "{case}");
        }
        for (name, check) in [("pinyin", is_pinyin_line as fn(&str) -> bool), ("romanization", is_romanization_line)] {
            for case in list(&c[name]) {
                assert_eq!(json!(check(s(&case[0]))), case[1], "{name} {case}");
            }
        }
        for case in list(&c["bands"]) {
            let ink: Vec<u64> = list(&case[0]).iter().map(|n| n.as_u64().unwrap()).collect();
            assert_eq!(json!(text_bands(&ink)), case[1], "{case}");
        }
        for case in list(&c["line_boxes"]) {
            let boxes = list(&case["boxes"]).iter().map(|b| {
                let n = |i: usize| b[i].as_f64().unwrap();
                Area { left: n(0), top: n(1), right: n(2), bottom: n(3) }
            });
            let made: Vec<_> = line_boxes(boxes.collect()).iter().map(|b| [b.left as i64, b.top as i64, b.right as i64, b.bottom as i64]).collect();
            assert_eq!(json!(made), case["lines"]);
        }
        for case in list(&c["scripts"]) {
            assert_eq!(script_language(s(&case[0])), s(&case[1]), "{case}");
        }
    }

    #[test]
    fn the_choice_of_a_model_matches_python() {
        let c = cases();
        for case in list(&c["track_languages"]) {
            assert_eq!(shown(track_language(s(&case[0]))), case[1]);
        }
        for case in list(&c["language_of"]) {
            assert_eq!(language_of(s(&case[0])), s(&case[1]));
        }
        for case in list(&c["detect"]) {
            let found = detect_language(|model| Ok(case["reads"].get(model).map(lines).unwrap_or_default()));
            assert_eq!(found.unwrap(), s(&case["language"]), "{case}");
        }
        for case in list(&c["sample"]) {
            let all: Vec<String> = (0..case[0].as_u64().unwrap()).map(|n| n.to_string()).collect();
            assert_eq!(json!(sample(&all, 6)), case[1]);
        }
        for case in list(&c["custom_ids"]) {
            assert_eq!(shown(custom_choice(s(&case[0]))), case[1]);
        }
        for case in list(&c["custom_files"]) {
            let names: Vec<String> = list(&case[0]).iter().map(|n| s(n).to_string()).collect();
            let (model, characters) = pick_custom_files(&names, s(&case[1])).unwrap_or_default();
            assert_eq!(json!([model, characters]), case[2]);
        }
    }

    /// White letters with a black outline, black letters with a white one, and plain yellow ones: all dark on white.
    #[test]
    fn subtitles_become_dark_text_on_white() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("a.png");
        let draw = |ink: [u8; 3], edge: [u8; 3]| {
            let mut picture = RgbaImage::from_pixel(60, 30, Rgba([0; 4]));
            for y in 5..25 {
                for x in 10..50 {
                    let c = if (7..23).contains(&y) && (12..48).contains(&x) { ink } else { edge };
                    picture.put_pixel(x, y, Rgba([c[0], c[1], c[2], 255]));
                }
            }
            picture.save(&path).unwrap();
        };
        for (ink, edge) in [([255; 3], [0; 3]), ([0; 3], [255; 3]), ([255, 255, 0], [255, 255, 0])] {
            draw(ink, edge);
            let flat = load_picture(&path, true).unwrap();
            assert_eq!(flat.dimensions(), (108, 78));
            assert_eq!(flat.get_pixel(0, 0)[0], 255);
            assert!(flat.get_pixel(54, 39)[0] < 60, "{ink:?}");
            if ink != edge {
                assert_eq!(flat.get_pixel(35, 30)[0], 255, "the outline is gone");
            }
        }
        assert_eq!(load_picture(&path, false).unwrap().get_pixel(54, 39).0, [255, 255, 0]);
        assert_eq!(picture_bytes(&path, false).unwrap(), std::fs::read(&path).unwrap());
        assert_eq!(image::load_from_memory(&picture_bytes(&path, true).unwrap()).unwrap().color(), image::ColorType::L8);
    }

    #[test]
    fn only_vision_models_read() {
        let tmp = tempfile::tempdir().unwrap();
        let providers = Arc::new(Mutex::new(ProviderRegistry::load(tmp.path().join("providers")).unwrap()));
        let open = |values: Value| {
            let cfg = config(&values);
            VisionReader::new(&cfg, &providers, &OcrSettings::load(&cfg), &EventBus::new(8), "job", "book").map(|r| r.rotators.primary.len())
        };
        let keys = json!([
            {"provider": "ollamapull", "model": "qwen2.5vl"}, {"provider": "openai", "model": "gpt-4o", "api_key": "k"},
            {"provider": "deepseek", "model": "deepseek-chat", "api_key": "k"}, {"provider": "openai", "model": "gpt-5", "enabled": false},
        ]);
        let pool = |model: &str| json!({"video_ocr_model": model, "use_qa_scan_keys": true, "qa_scan_keys": keys});
        assert_eq!(open(pool("pool")).unwrap(), 2);
        assert_eq!(open(pool("pool:gpt-4o")).unwrap(), 1);
        // off is off, as for every image OCR: the main model reads, when it can
        let off = |ocr: &str| open(json!({"video_ocr_model": ocr, "use_qa_scan_keys": false, "qa_scan_keys": keys, "model": "gemini-2.5-flash", "use_multi_api_keys": false}));
        assert_eq!(off("pool").unwrap(), 1);
        assert_eq!(off("pool:gpt-4o").err().unwrap().to_string(), ERR_KEYS_OFF.replace("{model}", "gpt-4o"));
        assert_eq!(open(pool("pool:gpt-5")).err().unwrap().to_string(), "Vision Keys has no enabled entry with the model gpt-5.");
        let empty = json!({"video_ocr_model": "pool", "use_qa_scan_keys": true, "qa_scan_keys": []});
        assert_eq!(open(empty).err().unwrap().to_string(), ERR_NO_KEYS);
        let main = |model: &str| json!({"video_ocr_model": "pool", "use_qa_scan_keys": false, "model": model, "use_multi_api_keys": false});
        assert_eq!(open(main("gemini-2.5-flash")).unwrap(), 1);
        assert!(open(main("deepseek-chat")).err().unwrap().to_string().contains("can't read pictures"));
    }

    /// The pictures of real videos read with the real models (downloaded, ~60 MB). `GLOSSARION_OCR_E2E`: a data folder to
    /// keep them in, `GLOSSARION_ORT_LIB`: the ONNX Runtime library, `GLOSSARION_FFMPEG_DIR`: ffmpeg and ffprobe,
    /// `GLOSSARION_OCR_VIDEOS`: videos with a picture track, separated by ";".
    #[tokio::test]
    async fn real_pictures_are_read_with_real_models() {
        let var = |name: &str| std::env::var(name).unwrap_or_default();
        if var("GLOSSARION_OCR_E2E").is_empty() {
            return;
        }
        manga_deps::load_ort_library_for_tests(Path::new(&var("GLOSSARION_ORT_LIB"))).unwrap();
        let folder = PathBuf::from(var("GLOSSARION_FFMPEG_DIR"));
        let exe = std::env::consts::EXE_SUFFIX;
        let tools = video_media::FfmpegTools { ffmpeg: folder.join(format!("ffmpeg{exe}")), ffprobe: folder.join(format!("ffprobe{exe}")) };
        for video in var("GLOSSARION_OCR_VIDEOS").split(';') {
            let tmp = tempfile::tempdir().unwrap();
            let info = tools.probe(Path::new(video), None).unwrap();
            let stream = info.streams.iter().find(|s| s.can_ocr()).unwrap();
            let pictures = tools.extract_pictures(&info, stream, &tmp.path().join("pictures"), None, &|_, line| println!("{line}")).unwrap();
            let files: Vec<PathBuf> = pictures.iter().map(|p| p.path.clone()).collect();
            let data = PathBuf::from(var("GLOSSARION_OCR_E2E"));
            let read = tokio::task::spawn_blocking(move || {
                let settings = OcrSettings::load(&config(&json!({})));
                let (reader, language) =
                    open_local(&data, &settings, "", &files, &|_, text| println!("{text}"), &CancellationToken::new()).unwrap();
                (language, files.iter().map(|f| settings.clean(&reader.read(f).unwrap())).collect::<Vec<_>>())
            });
            let (language, texts) = read.await.unwrap();
            println!("{video}: {language}");
            for (picture, text) in pictures.iter().zip(&texts) {
                println!("  {} - {}: {text:?}", picture.start, picture.end);
            }
            assert!(texts.iter().any(|t| !t.is_empty()));
        }
    }
}
