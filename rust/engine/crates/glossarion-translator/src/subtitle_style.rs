//! The look of translated subtitles: the style of `video_subtitle_style` (an ASS `Style` line), reading styles from
//! `.ass` / `.ssa` files, and writing a subtitle file as ASS, SRT or VTT with that style. Port of
//! `src/subtitle_style.py`, whose comments say what each format keeps; the style editor's half is in
//! `rust/desktop/src/lib/subtitleStyle.ts`. `tests/fixtures/subtitle_style_cases.json` checks all three.

use anyhow::{anyhow, bail, Result};
use glossarion_core::subtitle_formats::{decode_subtitle, font_family};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

pub const FORMATS: &[(&str, &str)] = &[("same", "Same as the subtitles"), ("srt", "SRT"), ("ass", "ASS"), ("vtt", "VTT")];
pub const STYLE_MODES: &[(&str, &str)] = &[("keep", "Keep the subtitles' own look"), ("custom", "Use my style")];

const PLAY_X: u32 = 1920;
/// The picture height the sizes of a style are meant for.
const PLAY_Y: u32 = 1080;
#[rustfmt::skip]
const FIELDS: [&str; 23] = [
    "Name", "Fontname", "Fontsize", "PrimaryColour", "SecondaryColour", "OutlineColour", "BackColour", "Bold",
    "Italic", "Underline", "StrikeOut", "ScaleX", "ScaleY", "Spacing", "Angle", "BorderStyle", "Outline", "Shadow",
    "Alignment", "MarginL", "MarginR", "MarginV", "Encoding",
];
const DEFAULT_STYLE: &str =
    "Default,Arial,60,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,60,60,50,1";
const COLOR_FIELDS: [&str; 4] = ["PrimaryColour", "SecondaryColour", "OutlineColour", "BackColour"];

type Style = BTreeMap<&'static str, String>;

macro_rules! pattern {
    ($text:expr) => {{
        static RE: OnceLock<fancy_regex::Regex> = OnceLock::new();
        RE.get_or_init(|| fancy_regex::Regex::new($text).expect("a valid pattern"))
    }};
}

type Found<'t> = fancy_regex::Captures<'t>;

fn matched<'t>(re: &fancy_regex::Regex, text: &'t str) -> Option<Found<'t>> {
    re.captures(text).ok().flatten()
}

fn group<'t>(found: &Found<'t>, n: usize) -> &'t str {
    found.get(n).map_or("", |m| m.as_str())
}

fn has(found: &Found, n: usize) -> bool {
    found.get(n).is_some()
}

// ---- the style line ---------------------------------------------------------------------------------------------

fn half_up(value: f64) -> i64 {
    (value + 0.5).floor() as i64
}

fn number(value: &str, default: f64) -> f64 {
    value.trim().parse::<f64>().ok().filter(|n| n.is_finite()).unwrap_or(default)
}

fn number_text(value: f64) -> String {
    (half_up(value * 10.0) as f64 / 10.0).to_string()
}

fn on(value: &str) -> bool {
    number(value, 0.0) != 0.0
}

/// `(alpha, "#RRGGBB")` of an ASS colour (`&HAABBGGRR`, `&HBBGGRR&` or a number); alpha 0 is opaque.
fn parse_color(value: &str) -> (u8, String) {
    let text = value.trim().to_uppercase();
    let text = text.trim_matches('&');
    let number = match text.strip_prefix('H') {
        Some(hex) => i128::from_str_radix(hex, 16).unwrap_or(0),
        None => text.parse::<i128>().unwrap_or(0),
    };
    let [alpha, blue, green, red] = ((number & 0xFFFF_FFFF) as u32).to_be_bytes();
    (alpha, format!("#{red:02X}{green:02X}{blue:02X}"))
}

fn ass_color(alpha: u8, color: &str) -> String {
    let text = color.trim().trim_start_matches('#');
    let text = if text.len() == 6 && text.bytes().all(|b| b.is_ascii_hexdigit()) { text } else { "FFFFFF" };
    format!("&H{alpha:02X}{}{}{}", &text[4..6], &text[2..4], &text[0..2]).to_uppercase()
}

/// The fields of an ASS Style line; what is missing comes from [`DEFAULT_STYLE`].
fn parse_style(line: &str) -> Style {
    let mut style: Style = FIELDS.into_iter().zip(DEFAULT_STYLE.split(',').map(String::from)).collect();
    let text = pattern!(r"(?i)^\s*Style:\s*").replace(line, "");
    for (field, value) in FIELDS.into_iter().zip(text.split(',')) {
        if !value.trim().is_empty() {
            style.insert(field, value.trim().to_string());
        }
    }
    style
}

fn style_line(style: &Style) -> String {
    format!("Style: {}", FIELDS.map(|f| style[f].replace(',', " ")).join(","))
}

/// What the style editor shows (`editor_values`).
#[derive(PartialEq)]
struct Look {
    font: String,
    size: f64,
    bold: bool,
    italic: bool,
    underline: bool,
    boxed: bool,
    /// text, outline (or box) and shadow: `(colour, opacity in percent)`
    colors: [(String, i64); 3],
    outline: f64,
    shadow: f64,
    /// alignment, left, right and vertical margin
    place: [i64; 4],
}

impl Look {
    fn of(style: &Style) -> Look {
        let color = |field: &str| {
            let (alpha, color) = parse_color(&style[field]);
            (color, half_up(100.0 - alpha as f64 * 100.0 / 255.0))
        };
        let whole = |field: &str, default: f64| number(&style[field], default) as i64;
        Look {
            font: style["Fontname"].clone(),
            size: number(&style["Fontsize"], 60.0),
            bold: on(&style["Bold"]),
            italic: on(&style["Italic"]),
            underline: on(&style["Underline"]),
            boxed: number(&style["BorderStyle"], 1.0) == 3.0,
            colors: [color("PrimaryColour"), color("OutlineColour"), color("BackColour")],
            outline: number(&style["Outline"], 0.0),
            shadow: number(&style["Shadow"], 0.0),
            place: [whole("Alignment", 2.0), whole("MarginL", 0.0), whole("MarginR", 0.0), whole("MarginV", 0.0)],
        }
    }
}

/// The style changes nothing that could be seen.
fn is_plain(line: &str) -> bool {
    let (style, plain) = (parse_style(line), parse_style(""));
    Look::of(&style) == Look::of(&plain)
        && ["StrikeOut", "ScaleX", "ScaleY", "Spacing", "Angle"].iter().all(|f| style[f] == plain[f])
}

/// The style line to use; "" when the subtitles keep their own look. The plain style counts only with
/// `override_styles` ("Override styles"), where it replaces the styles of an ASS file.
pub fn active_style(mode: &str, line: &str, override_styles: bool) -> String {
    if mode != "custom" || (is_plain(line) && !override_styles) { String::new() } else { style_line(&parse_style(line)) }
}

// ---- styles of .ass / .ssa files --------------------------------------------------------------------------------

/// `(section in lower case, line)` of every line of an ASS file.
fn sections(text: &str) -> Vec<(String, String)> {
    let mut section = String::new();
    text.trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .split('\n')
        .map(|line| {
            if let Some(m) = matched(pattern!(r"^\s*\[(.+?)\]\s*$"), line) {
                section = group(&m, 1).to_lowercase();
            }
            (section.clone(), line.to_string())
        })
        .collect()
}

/// The picture height the file's sizes are meant for (libass: 288 when the file says nothing).
fn play_height(rows: &[(String, String)]) -> f64 {
    let (mut wide, mut high) = (None, None);
    for (_, line) in rows {
        if let Some(m) = matched(pattern!(r"(?i)^\s*PlayRes([XY]):\s*(\d+)"), line) {
            let size = number(group(&m, 2), 0.0);
            if size > 0.0 {
                *(if group(&m, 1).eq_ignore_ascii_case("x") { &mut wide } else { &mut high }) = Some(size);
            }
        }
    }
    high.or(wide.map(|w: f64| w * 3.0 / 4.0)).unwrap_or(288.0)
}

fn scaled(mut style: Style, factor: f64) -> Style {
    if factor != 1.0 {
        for field in ["Fontsize", "Spacing", "Outline", "Shadow", "MarginL", "MarginR", "MarginV"] {
            let size = number(&style[field], 0.0) * factor;
            style.insert(field, if field.starts_with("Margin") { half_up(size).to_string() } else { number_text(size) });
        }
    }
    style
}

fn is_style_section(section: &str) -> bool {
    matches!(section, "v4+ styles" | "v4 styles" | "v4 styles+")
}

/// The styles of a file as V4+ fields, in the file's own sizes.
fn file_styles(rows: &[(String, String)]) -> Vec<Style> {
    let (mut styles, mut columns) = (Vec::new(), Vec::new());
    for (section, line) in rows.iter().filter(|(s, _)| is_style_section(s)) {
        let Some((head, rest)) = line.split_once(':') else { continue };
        match head.trim().to_lowercase().as_str() {
            "format" => columns = rest.split(',').map(|name| name.trim().to_string()).collect(),
            "style" if !columns.is_empty() => {
                let mut style = parse_style("");
                for (column, value) in columns.iter().zip(rest.split(',').map(str::trim)) {
                    if let Some(field) = FIELDS.iter().find(|f| *f == column).filter(|_| !value.is_empty()) {
                        style.insert(field, value.to_string());
                    }
                }
                for field in COLOR_FIELDS {
                    let (alpha, color) = parse_color(&style[field]);
                    style.insert(field, ass_color(alpha, &color));
                }
                if section == "v4 styles" {
                    // SSA: one colour for the outline and the shadow, and its own numbers for the position
                    style.insert("OutlineColour", style["BackColour"].clone());
                    style.insert("BackColour", "&H80000000".into());
                    let place = number(&style["Alignment"], 2.0) as i64;
                    let across = if place & 3 == 0 { 2 } else { place & 3 };
                    let up = if place & 4 != 0 { 6 } else if place & 8 != 0 { 3 } else { 0 };
                    style.insert("Alignment", (across + up).to_string());
                }
                styles.push(style);
            }
            _ => {}
        }
    }
    styles
}

/// `(name, style line)` of the styles in the text of an .ass or .ssa file, sized for [`PLAY_Y`] lines.
fn styles_of(text: &str) -> Vec<(String, String)> {
    let rows = sections(text);
    let factor = PLAY_Y as f64 / play_height(&rows);
    file_styles(&rows).into_iter().map(|s| (s["Name"].clone(), style_line(&scaled(s, factor)))).collect()
}

fn name_of(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The styles of a file ("Load ASS style"). The error is the text to show.
pub fn load_styles(path: &Path) -> Result<Vec<(String, String)>> {
    let found = styles_of(&decode_subtitle(&std::fs::read(path)?).0);
    if found.is_empty() {
        bail!("{} has no styles.", name_of(path));
    }
    Ok(found)
}

/// The name a font file has in a style. The error is the text to show.
pub fn font_name(path: &Path) -> Result<String> {
    std::fs::read(path)
        .ok()
        .and_then(|data| font_family(&data))
        .ok_or_else(|| anyhow!("{} is not a font file that can be read.", name_of(path)))
}

// ---- the lines of a subtitle file -------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Text(String),
    /// `b`, `i`, `u` or `s`, on or off
    Switch(char, bool),
    /// a colour ("#RRGGBB", "" is the style's)
    Color(String),
    Place(String),
    /// back to the style
    Reset,
    /// a drawing starts or ends (only [`ass_line`] sees it)
    Drawing(bool),
}

struct Line {
    start: i64,
    end: i64,
    tokens: Vec<Token>,
}

impl Line {
    fn words(&self) -> String {
        self.tokens.iter().filter_map(|t| if let Token::Text(words) = t { Some(words.as_str()) } else { None }).collect()
    }
}

const COLORS: &[(&str, &str)] = &[
    ("white", "#FFFFFF"),
    ("lime", "#00FF00"),
    ("cyan", "#00FFFF"),
    ("red", "#FF0000"),
    ("yellow", "#FFFF00"),
    ("magenta", "#FF00FF"),
    ("blue", "#0000FF"),
    ("black", "#000000"),
    ("green", "#008000"),
    ("gray", "#808080"),
    ("silver", "#C0C0C0"),
    ("orange", "#FFA500"),
    ("purple", "#800080"),
];
/// The first ones are the classes a VTT player knows.
const VTT_COLORS: usize = 8;

fn color_named(name: &str) -> Option<&'static str> {
    COLORS.iter().find(|(known, _)| *known == name).map(|(_, value)| *value)
}

macro_rules! stamp {
    () => {
        r"(?:(\d+):)?(\d+):(\d+)(?:[,.](\d+))?"
    };
}

/// The time in the four groups from `at` on.
fn milliseconds(found: &Found, at: usize) -> i64 {
    let n = |s: &str| s.parse::<i64>().unwrap_or(0);
    let thousandths: String = format!("{:0<3}", group(found, at + 3)).chars().take(3).collect();
    ((n(group(found, at)) * 60 + n(group(found, at + 1))) * 60 + n(group(found, at + 2))) * 1000 + n(&thousandths)
}

fn ass_tags(block: &str) -> Vec<Token> {
    let tag = pattern!(
        r"\\(?:(an)(\d)|(1?c)(&?H?[0-9A-Fa-f]*&?)(?![A-Za-z(])|([bius])(\d*)(?![A-Za-z(])|(p)(\d+)|(r))"
    );
    let set = |value: &str| !value.trim_matches('0').is_empty();
    tag.captures_iter(block)
        .flatten()
        .map(|m| {
            if has(&m, 1) {
                Token::Place(group(&m, 2).into())
            } else if has(&m, 3) {
                let value = group(&m, 4);
                let given = value.trim_start_matches(['&', 'H', 'h']).contains(|c: char| c.is_ascii_hexdigit());
                Token::Color(if given { parse_color(value).1 } else { String::new() })
            } else if has(&m, 5) {
                Token::Switch(first_letter(group(&m, 5)), set(group(&m, 6)))
            } else if has(&m, 7) {
                Token::Drawing(set(group(&m, 8)))
            } else {
                Token::Reset
            }
        })
        .collect()
}

fn first_letter(tag: &str) -> char {
    tag.chars().next().unwrap_or('b').to_ascii_lowercase()
}

/// `text` as tokens: what `tag` finds goes through `tokens`, the rest through `words`.
fn tagged_text(
    text: &str,
    tag: &fancy_regex::Regex,
    words: impl Fn(&str) -> String,
    tokens: impl Fn(&Found) -> Vec<Token>,
) -> Vec<Token> {
    let (mut out, mut at) = (Vec::new(), 0);
    for found in tag.captures_iter(text).flatten() {
        let Some(whole) = found.get(0) else { continue };
        out.push(Token::Text(words(&text[at..whole.start()])));
        at = whole.end();
        out.extend(tokens(&found));
    }
    out.push(Token::Text(words(&text[at..])));
    out.retain(|t| *t != Token::Text(String::new()));
    out
}

fn srt_line(text: &str) -> Vec<Token> {
    let tag = pattern!(r"(?i)\{(\\[^{}]*)\}|<(/?)(b|i|u|s|font)((?:\s[^<>]*)?)>");
    tagged_text(text, tag, str::to_string, |m| {
        if has(m, 1) {
            return ass_tags(group(m, 1)).into_iter().filter(|t| !matches!(t, Token::Drawing(_))).collect();
        }
        let closing = !group(m, 2).is_empty();
        if !group(m, 3).eq_ignore_ascii_case("font") {
            return vec![Token::Switch(first_letter(group(m, 3)), !closing)];
        }
        if closing {
            return vec![Token::Color(String::new())];
        }
        let color = matched(pattern!(r#"(?i)color\s*=\s*["']?\s*(#?\w+)"#), group(m, 4));
        let value = color.map(|c| group(&c, 1).to_string()).unwrap_or_default();
        let value = color_named(&value.to_lowercase())
            .map_or_else(|| format!("#{}", value.trim_start_matches('#').to_uppercase()), String::from);
        let known = value.len() == 7 && value[1..].bytes().all(|b| b.is_ascii_hexdigit());
        if known { vec![Token::Color(value)] } else { Vec::new() }
    })
}

fn vtt_line(text: &str) -> Vec<Token> {
    let words = |text: &str| {
        glossarion_qa::checks::unescape_entities(&text.replace("&lrm;", "\u{200e}").replace("&rlm;", "\u{200f}"))
    };
    tagged_text(text, pattern!(r"<(/?)([^<>\s.]*)([^<>]*)>"), words, |m| {
        let closing = !group(m, 1).is_empty();
        match group(m, 2) {
            tag @ ("b" | "i" | "u") => vec![Token::Switch(first_letter(tag), !closing)],
            "c" => match group(m, 3).split('.').find_map(color_named) {
                Some(color) => vec![Token::Color(color.into())],
                None if closing => vec![Token::Color(String::new())],
                None => Vec::new(),
            },
            _ => Vec::new(),
        }
    })
}

fn ass_line(text: &str) -> Vec<Token> {
    let (mut out, mut drawing) = (Vec::new(), false);
    for token in tagged_text(text, pattern!(r"\{([^}]*)\}"), str::to_string, |m| ass_tags(group(m, 1))) {
        match token {
            Token::Drawing(on) => drawing = on,
            Token::Text(_) if drawing => {}
            Token::Text(t) => {
                out.push(Token::Text(t.replace("\\N", "\n").replace("\\n", " ").replace("\\h", "\u{a0}")))
            }
            other => out.push(other),
        }
    }
    out
}

fn text_lines(text: &str, vtt: bool) -> Vec<Line> {
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n").replace('\r', "\n");
    let rows: Vec<&str> = text.split('\n').collect();
    let timing = pattern!(concat!(r"^\s*", stamp!(), r"\s*-->\s*", stamp!()));
    let times: Vec<(usize, Found)> =
        rows.iter().enumerate().filter_map(|(n, row)| Some((n, matched(timing, row)?))).collect();
    let mut lines = Vec::new();
    for (number, (at, found)) in times.iter().enumerate() {
        let next = times.get(number + 1).map(|t| t.0);
        let mut block = &rows[at + 1..next.unwrap_or(rows.len())];
        if vtt {
            block = &block[..block.iter().position(|row| row.trim().is_empty()).unwrap_or(block.len())];
        } else if let (Some(_), Some((last, before))) = (next, block.split_last()) {
            let digits = !last.trim().is_empty() && last.trim().bytes().all(|b| b.is_ascii_digit());
            if digits && before.last().map_or(true, |row| row.trim().is_empty()) {
                block = before; // without the next line's number
            }
        }
        let words = block.join("\n");
        let words = words.trim_matches('\n');
        if !words.trim().is_empty() {
            let mut tokens = if vtt { vtt_line(words) } else { srt_line(words) };
            // the cue setting: 0% is the top of the picture
            let settings = found.get(0).map_or("", |m| &rows[*at][m.end()..]);
            let height = matched(pattern!(r"\sline:(\d+(?:\.\d+)?)%"), settings).filter(|_| vtt);
            if height.is_some_and(|m| self::number(group(&m, 1), 100.0) < 50.0) {
                tokens.insert(0, Token::Place("8".into()));
            }
            lines.push(Line { start: milliseconds(found, 1), end: milliseconds(found, 5), tokens });
        }
    }
    lines
}

fn ass_lines(text: &str) -> Vec<Line> {
    let (mut lines, mut columns) = (Vec::<Line>::new(), Vec::<String>::new());
    for (section, line) in sections(text) {
        let Some((head, rest)) = line.split_once(':').filter(|_| section == "events") else { continue };
        match head.trim().to_lowercase().as_str() {
            "format" => columns = rest.split(',').map(|name| name.trim().to_lowercase()).collect(),
            "dialogue" if !columns.is_empty() => {
                let values: Vec<&str> = rest.splitn(columns.len(), ',').collect();
                let value =
                    |name: &str| columns.iter().rposition(|c| c == name).and_then(|n| values.get(n)).copied().unwrap_or("");
                let time = |name: &str| {
                    matched(pattern!(concat!(r"^\s*", stamp!())), value(name)).map(|m| milliseconds(&m, 1))
                };
                if let (Some(start), Some(end)) = (time("start"), time("end")) {
                    let line = Line { start, end, tokens: ass_line(value("text").trim_end()) };
                    if !line.words().trim().is_empty() {
                        lines.push(line);
                    }
                }
            }
            _ => {}
        }
    }
    lines.sort_by_key(|line| (line.start, line.end));
    // the same words on two layers are one line
    let mut last: Option<(i64, i64, String)> = None;
    lines.retain(|line| {
        let now = Some((line.start, line.end, line.words()));
        let new = now != last;
        last = now;
        new
    });
    lines
}

// ---- writing ----------------------------------------------------------------------------------------------------

fn clock(milliseconds: i64, comma: char) -> String {
    let ms = milliseconds.max(0);
    let s = ms / 1000;
    format!("{:02}:{:02}:{:02}{comma}{:03}", s / 3600, s / 60 % 60, s % 60, ms % 1000)
}

fn ass_clock(milliseconds: i64) -> String {
    let h = half_up(milliseconds.max(0) as f64 / 10.0);
    format!("{}:{:02}:{:02}.{:02}", h / 360_000, h / 6000 % 60, h / 100 % 60, h % 100)
}

/// The tags that are open while a line is written: `(kind, opening, closing)`.
#[derive(Default)]
struct Opened(Vec<(char, String, String)>);

impl Opened {
    /// `kind` ends, and starts again when there are `tags`; the ones opened after it stay.
    fn switch(&mut self, out: &mut String, kind: char, tags: Option<(String, String)>) {
        if let Some(at) = self.0.iter().position(|row| row.0 == kind) {
            self.0[at..].iter().rev().for_each(|row| out.push_str(&row.2));
            self.0.remove(at);
            self.0[at..].iter().for_each(|row| out.push_str(&row.1));
        }
        if let Some((open, close)) = tags {
            out.push_str(&open);
            self.0.push((kind, open, close));
        }
    }

    fn close(&mut self, out: &mut String) {
        self.0.drain(..).rev().for_each(|row| out.push_str(&row.2));
    }
}

/// The line with `<b>`-like tags for `kinds`, always closed and never crossing. `color` gives a colour's
/// `(opening, closing)` tags, None when the format has no such colour.
fn tagged(
    tokens: &[Token],
    kinds: &str,
    escape: impl Fn(&str) -> String,
    color: impl Fn(&str) -> Option<(String, String)>,
) -> String {
    let (mut out, mut opened) = (String::new(), Opened::default());
    for token in tokens {
        match token {
            Token::Text(words) => out.push_str(&escape(words)),
            Token::Reset => opened.close(&mut out),
            Token::Color(value) => opened.switch(&mut out, 'c', if value.is_empty() { None } else { color(value) }),
            Token::Switch(kind, on) if kinds.contains(*kind) => {
                opened.switch(&mut out, *kind, on.then(|| (format!("<{kind}>"), format!("</{kind}>"))))
            }
            _ => {}
        }
    }
    opened.close(&mut out);
    out
}

/// A blank line would end the entry.
fn no_blank_lines(text: &str) -> String {
    pattern!(r"\n\s*\n").replace_all(text, "\n").into_owned()
}

fn font_tag(color: &str) -> (String, String) {
    (format!("<font color=\"{color}\">"), "</font>".into())
}

fn to_srt(lines: &[Line], style: &str) -> String {
    let look = Look::of(&parse_style(style));
    let (mut before, mut after) = (String::new(), String::new());
    for (tag, on) in [('b', look.bold), ('i', look.italic), ('u', look.underline)] {
        if on {
            before += &format!("<{tag}>");
            after = format!("</{tag}>{after}");
        }
    }
    if look.colors[0].0 != "#FFFFFF" {
        let (open, close) = font_tag(&look.colors[0].0);
        (before, after) = (before + &open, close + &after);
    }
    let entries: Vec<String> = lines
        .iter()
        .enumerate()
        .map(|(n, line)| {
            let place = line.tokens.iter().find_map(|t| match t {
                Token::Place(place) if place != "2" => Some(format!("{{\\an{place}}}")),
                _ => None,
            });
            let words = no_blank_lines(&tagged(&line.tokens, "bius", str::to_string, |c| Some(font_tag(c))));
            let (start, end) = (clock(line.start, ','), clock(line.end, ','));
            format!("{}\n{start} --> {end}\n{}{before}{words}{after}\n", n + 1, place.unwrap_or_default())
        })
        .collect();
    entries.join("\n")
}

/// The style as VTT CSS.
fn cue_block(style: &str) -> String {
    let look = Look::of(&parse_style(style));
    let rgba = |(color, opacity): &(String, i64)| {
        if *opacity >= 100 {
            return color.clone();
        }
        let part = |at: usize| u8::from_str_radix(&color[at..at + 2], 16).unwrap_or(0);
        format!("rgba({}, {}, {}, {})", part(1), part(3), part(5), *opacity as f64 / 100.0)
    };
    let font: String = look.font.chars().filter(|c| !"\"\\<>{};".contains(*c)).collect();
    let mut rules = vec![format!("font-family: \"{font}\""), format!("color: {}", rgba(&look.colors[0]))];
    if look.boxed {
        rules.push(format!("background-color: {}", rgba(&look.colors[1])));
    }
    let faces = [
        (look.bold, "font-weight: bold"),
        (look.italic, "font-style: italic"),
        (look.underline, "text-decoration: underline"),
    ];
    rules.extend(faces.iter().filter(|(on, _)| *on).map(|(_, rule)| rule.to_string()));
    let rules: String = rules.iter().map(|rule| format!("  {rule};\n")).collect();
    format!("STYLE\n::cue {{\n{rules}}}\n")
}

fn to_vtt(lines: &[Line], style: &str) -> String {
    let color = |value: &str| {
        let name = COLORS[..VTT_COLORS].iter().find(|(_, known)| *known == value)?.0;
        Some((format!("<c.{name}>"), "</c>".to_string()))
    };
    let escape = |text: &str| text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
    let mut out = vec!["WEBVTT\n".to_string()];
    if !style.is_empty() {
        out.push(cue_block(style));
    }
    for line in lines {
        let top = line.tokens.iter().any(|t| matches!(t, Token::Place(p) if matches!(p.as_str(), "7" | "8" | "9")));
        let words = no_blank_lines(&tagged(&line.tokens, "biu", escape, color));
        let place = if top { " line:5%" } else { "" };
        out.push(format!("{} --> {}{place}\n{words}\n", clock(line.start, '.'), clock(line.end, '.')));
    }
    out.join("\n")
}

fn to_ass(lines: &[Line], style: &str) -> String {
    let mut look = parse_style(style);
    look.insert("Name", "Default".into());
    let usual = |kind: char| {
        let field = match kind {
            'b' => "Bold",
            'i' => "Italic",
            'u' => "Underline",
            _ => "StrikeOut",
        };
        on(&look[field])
    };
    let mut out = format!(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: {PLAY_X}\nPlayResY: {PLAY_Y}\nWrapStyle: 0\n\
         ScaledBorderAndShadow: yes\n\n[V4+ Styles]\nFormat: {}\n{}\n\n[Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        FIELDS.join(", "),
        style_line(&look)
    );
    for line in lines {
        out += &format!("Dialogue: 0,{},{},Default,,0,0,0,,", ass_clock(line.start), ass_clock(line.end));
        for token in &line.tokens {
            out += &match token {
                Token::Text(words) => words.replace('{', "\\{").replace('\n', "\\N"),
                Token::Color(value) if value.is_empty() => "{\\c}".into(),
                Token::Color(value) => format!("{{\\c&H{}&}}", &ass_color(0, value)[4..]),
                Token::Reset => "{\\r}".into(),
                Token::Place(place) => format!("{{\\an{place}}}"),
                Token::Switch(kind, on) => format!("{{\\{kind}{}}}", (*on || usual(*kind)) as u8),
                Token::Drawing(_) => String::new(),
            };
        }
        out.push('\n');
    }
    out
}

/// The text of a VTT file with a style as the ASS track of a video, with the parts of the style VTT keeps (ffmpeg leaves
/// the file's STYLE block out).
pub fn video_track(text: &str, style: &str) -> String {
    let (look, mut kept) = (parse_style(style), parse_style(""));
    for field in ["Fontname", "PrimaryColour", "OutlineColour", "Bold", "Italic", "Underline", "BorderStyle"] {
        kept.insert(field, look[field].clone());
    }
    to_ass(&text_lines(text, true), &style_line(&kept))
}

/// "Override styles": every style of an ASS or SSA file gets the look of `style`; the names, the lines and the tags
/// inside them stay. An SSA file becomes ASS.
fn restyle_ass(text: &str, style: &str) -> String {
    let rows = sections(text);
    let look = scaled(parse_style(style), play_height(&rows) / PLAY_Y as f64);
    let mut names: Vec<String> = file_styles(&rows).into_iter().map(|s| s["Name"].clone()).collect();
    if names.is_empty() {
        names.push("Default".into());
    }
    let mut out: Vec<String> = Vec::new();
    let mut written = false;
    for (section, line) in rows {
        let head = line.split(':').next().unwrap_or("").trim().to_lowercase();
        if is_style_section(&section) {
            if !std::mem::replace(&mut written, true) {
                out.extend(["[V4+ Styles]".into(), format!("Format: {}", FIELDS.join(", "))]);
                out.extend(names.iter().map(|name| {
                    let mut named = look.clone();
                    named.insert("Name", name.clone());
                    style_line(&named)
                }));
                out.push(String::new());
            }
            continue;
        }
        out.push(match (section.as_str(), head.as_str()) {
            (_, "scripttype") => "ScriptType: v4.00+".into(),
            ("events", "format") => pattern!(r"\bMarked\b").replace(&line, "Layer").into_owned(),
            ("events", _) => pattern!(r"^(\s*\w+:\s*)Marked=\d+").replace(&line, "${1}0").into_owned(),
            _ => line,
        });
    }
    out.join(if text.contains("\r\n") { "\r\n" } else { "\n" })
}

/// `(text, extension)` of a finished subtitle file (`.srt .vtt .ass .ssa`) in the wanted format and look. `style` is
/// [`active_style`]. Unchanged when it already is what is wanted.
pub fn convert(text: &str, extension: &str, output_format: &str, style: &str, override_styles: bool) -> (String, String) {
    let unchanged = || (text.to_string(), extension.to_string());
    let ass = matches!(extension, ".ass" | ".ssa");
    let mut target = if output_format == "same" { extension.to_string() } else { format!(".{output_format}") };
    if ass && matches!(target.as_str(), ".ass" | ".ssa") {
        return if style.is_empty() || !override_styles { unchanged() } else { (restyle_ass(text, style), ".ass".into()) };
    }
    let style = if is_plain(style) { "" } else { style };
    if output_format == "same" && !style.is_empty() {
        target = ".ass".into();
    }
    if target == extension && style.is_empty() {
        return unchanged();
    }
    if target == extension && extension == ".vtt" {
        // the cue positions stay
        return match text.replace("\r\n", "\n").split_once("\n\n") {
            Some((head, rest)) => (format!("{head}\n\n{}\n{rest}", cue_block(style)), target),
            None => unchanged(),
        };
    }
    let lines = if ass { ass_lines(text) } else { text_lines(text, extension == ".vtt") };
    let made = match target.as_str() {
        ".ass" => to_ass(&lines, style),
        ".vtt" => to_vtt(&lines, style),
        _ => to_srt(&lines, style),
    };
    (made, target)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn cases() -> Value {
        serde_json::from_str(include_str!("../../../../../tests/fixtures/subtitle_style_cases.json")).unwrap()
    }

    fn s<'a>(case: &'a Value, key: &str) -> &'a str {
        case[key].as_str().unwrap()
    }

    #[test]
    fn styles_match_python() {
        let c = cases();
        for case in c["editor"].as_array().unwrap() {
            assert_eq!(active_style("custom", s(case, "result"), false), s(case, "active"));
            assert_eq!(active_style("custom", s(case, "result"), true), s(case, "result"));
            assert_eq!(active_style("keep", s(case, "result"), true), "");
        }
        for case in c["styles"].as_array().unwrap() {
            assert_eq!(json!(styles_of(s(case, "text"))), case["styles"]);
        }
    }

    #[test]
    fn conversions_match_python() {
        let c = cases();
        for case in c["conversions"].as_array().unwrap() {
            let text = s(&c["texts"], s(case, "source"));
            let override_styles = case["override"].as_bool().unwrap();
            let style = active_style("custom", s(case, "style"), override_styles);
            let (made, extension) = convert(text, s(case, "extension"), s(case, "format"), &style, override_styles);
            let want = if case["unchanged"] == true { text } else { s(case, "text") };
            assert_eq!((made.as_str(), extension.as_str()), (want, s(case, "to")), "{} to {}", case["source"], case["format"]);
        }
        for case in c["video_tracks"].as_array().unwrap() {
            assert_eq!(video_track(s(case, "source"), s(case, "style")), s(case, "text"));
        }
    }

    #[test]
    fn a_file_without_styles_and_one_that_is_no_font() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("mine.ass");
        std::fs::write(&path, "no styles").unwrap();
        assert_eq!(load_styles(&path).unwrap_err().to_string(), "mine.ass has no styles.");
        assert_eq!(font_name(&path).unwrap_err().to_string(), "mine.ass is not a font file that can be read.");
    }
}
