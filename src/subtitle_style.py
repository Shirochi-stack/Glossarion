"""The look of translated subtitles: the style of ``video_subtitle_style`` (an ASS ``Style`` line), reading styles from
``.ass`` / ``.ssa`` files, and writing a subtitle file as ASS, SRT or VTT with that style.

GUI-free, shared by PySide6 and Flet. Rust has the conversion in ``glossarion-translator/src/subtitle_style.rs`` and the
editor's half in ``rust/desktop/src/lib/subtitleStyle.ts``; all three pass ``tests/fixtures/subtitle_style_cases.json``.

* **ASS** keeps every part of the style. Sizes are meant for a picture 1080 lines high (:data:`PLAY_Y`); a style taken
  from a file made for another height is scaled.
* **SRT** has only ``<b> <i> <u>`` and ``<font color>``, **VTT** a ``STYLE ::cue`` block (font, colours, box), which
  ffmpeg leaves out of a video: there the styled track is ASS (:func:`video_track`).
* The format "Same as the subtitles" gives ASS when SRT or VTT text gets a style of its own, the only format that holds
  it. ASS subtitles keep their own styles unless "Override styles" is on.
"""
from __future__ import annotations

import html
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

FORMAT_KEY = "video_subtitle_output_format"
MODE_KEY = "video_subtitle_style_mode"
STYLE_KEY = "video_subtitle_style"
OVERRIDE_KEY = "video_subtitle_override_styles"
FONT_FILE_KEY = "video_subtitle_font_file"

FORMATS = (("same", "Same as the subtitles"), ("srt", "SRT"), ("ass", "ASS"), ("vtt", "VTT"))
STYLE_MODES = (("keep", "Keep the subtitles' own look"), ("custom", "Use my style"))

# ---- what the editor says -----------------------------------------------------------------------------------------

EDITOR_TITLE = "Subtitle style"
STYLE_LABEL = "Style:"
CHANGE_BUTTON = "Change…"
LOAD_BUTTON = "📂 Load ASS style…"
LOAD_TITLE = "Choose a style"
LOAD_TEXT = "{name} has {count} styles. Which one should be used?"
RESET_BUTTON = "↺ Plain style"
FONT_FILE_BUTTON = "Font file…"
FONT_FILE_TIP = ("A .ttf, .otf or .ttc file. It is added to MKV videos, so the subtitles look the same on every player.\n"
                 "Without one, the font must be installed where the video is played.")
OVERRIDE_LABEL = "Override styles"
OVERRIDE_TIP = ("ASS subtitles: every style of the file gets this look. Positions and effects written in the lines\n"
                "stay. Off: ASS subtitles keep their own styles.")
PREVIEW_TEXT = "Subtitles look like this."
NOTES = {
    "same": "SRT and VTT subtitles become ASS files when they get a style: ASS is the only format that keeps all of it.",
    "ass": "ASS keeps every part of the style.",
    "srt": "SRT keeps bold, italic, underline and the text colour, if the player supports them. The rest is ignored.",
    "vtt": "VTT keeps the font, bold, italic, underline, the text colour and the box, if the player supports them. "
           "The rest is ignored. An MKV video gets them as an ASS track, because a VTT track loses them.",
}
KEEP_SUMMARY = "the subtitles' own look"
PLAIN_SUMMARY = "plain"

ERR_NO_STYLES = "{name} has no styles."
ERR_FONT = "{name} is not a font file that can be read."

#: the editor's fields: ``(key, label, kind)``; ``percent`` belongs to the colour before it
EDITOR_FIELDS = (
    ("font", "Font", "font"), ("size", "Size", "number"),
    ("bold", "Bold", "bool"), ("italic", "Italic", "bool"), ("underline", "Underline", "bool"),
    ("color", "Text colour", "color"), ("color_opacity", "Opacity %", "percent"),
    ("outline_color", "Outline / box colour", "color"), ("outline_opacity", "Opacity %", "percent"),
    ("shadow_color", "Shadow colour", "color"), ("shadow_opacity", "Opacity %", "percent"),
    ("outline", "Outline width", "number"), ("shadow", "Shadow distance", "number"),
    ("box", "Box behind the text", "bool"), ("alignment", "Position", "alignment"),
    ("margin_left", "Left margin", "number"), ("margin_right", "Right margin", "number"),
    ("margin_vertical", "Top / bottom margin", "number"),
)
ALIGNMENTS = ((1, "Bottom left"), (2, "Bottom centre"), (3, "Bottom right"), (4, "Middle left"), (5, "Middle centre"),
              (6, "Middle right"), (7, "Top left"), (8, "Top centre"), (9, "Top right"))
_SRT_FIELDS = {"bold", "italic", "underline", "color"}
_VTT_FIELDS = _SRT_FIELDS | {"font", "color_opacity", "box", "outline_color", "outline_opacity"}
_VTT_LOOK = ("Fontname", "PrimaryColour", "OutlineColour", "Bold", "Italic", "Underline", "BorderStyle")   # the same in ASS


def applies(field: str, output_format: str) -> bool:
    """Whether a part of the style is kept in an output format."""
    kept = {"srt": _SRT_FIELDS, "vtt": _VTT_FIELDS}.get(output_format)
    return kept is None or field in kept


# ---- the style line -----------------------------------------------------------------------------------------------

PLAY_X, PLAY_Y = 1920, 1080
FIELDS = ("Name", "Fontname", "Fontsize", "PrimaryColour", "SecondaryColour", "OutlineColour", "BackColour", "Bold",
          "Italic", "Underline", "StrikeOut", "ScaleX", "ScaleY", "Spacing", "Angle", "BorderStyle", "Outline", "Shadow",
          "Alignment", "MarginL", "MarginR", "MarginV", "Encoding")
DEFAULT_STYLE = ("Style: Default,Arial,60,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,60,60,"
                 "50,1")
_SIZES = ("Fontsize", "Spacing", "Outline", "Shadow", "MarginL", "MarginR", "MarginV")

Style = Dict[str, str]


def _half_up(value: float) -> int:
    return math.floor(value + 0.5)


def _number(value: Any, default: float = 0.0) -> float:
    try:
        number = float(str(value).strip())
    except ValueError:
        return default
    return number if math.isfinite(number) else default


def _text(number: float) -> str:
    number = _half_up(number * 10) / 10
    return str(int(number)) if number == int(number) else str(number)


def _on(value: Any) -> bool:
    return _number(value) != 0


def parse_color(value: Any) -> Tuple[int, str]:
    """``(alpha, "#RRGGBB")`` of an ASS colour (``&HAABBGGRR``, ``&HBBGGRR&`` or a number); alpha 0 is opaque."""
    text = str(value or "").strip().upper().strip("&")
    try:
        number = int(text[1:], 16) if text.startswith("H") else int(text or "0")
    except ValueError:
        number = 0
    number &= 0xFFFFFFFF
    return number >> 24, f"#{number & 0xFF:02X}{number >> 8 & 0xFF:02X}{number >> 16 & 0xFF:02X}"


def ass_color(alpha: int, color: Any) -> str:
    text = str(color or "").strip().lstrip("#")
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", text):
        text = "FFFFFF"
    return f"&H{alpha:02X}{text[4:6]}{text[2:4]}{text[0:2]}".upper()


def parse_style(line: Any) -> Style:
    """The fields of an ASS Style line; what is missing comes from :data:`DEFAULT_STYLE`."""
    default = dict(zip(FIELDS, DEFAULT_STYLE[len("Style: "):].split(",")))
    text = re.sub(r"^\s*Style:\s*", "", str(line or ""), flags=re.IGNORECASE)
    values = [value.strip() for value in text.split(",")] if text.strip() else []
    return {**default, **{field: value for field, value in zip(FIELDS, values) if value}}


def style_line(style: Style) -> str:
    return "Style: " + ",".join(str(style[field]).replace(",", " ") for field in FIELDS)


def is_plain(line: Any) -> bool:
    """The style changes nothing that could be seen."""
    style, plain = parse_style(line), parse_style("")
    return editor_values(line) == editor_values("") \
        and all(style[field] == plain[field] for field in ("StrikeOut", "ScaleX", "ScaleY", "Spacing", "Angle"))


def editor_values(line: Any) -> Dict[str, Any]:
    """The style line as the editor shows it (:data:`EDITOR_FIELDS`)."""
    style = parse_style(line)
    values: Dict[str, Any] = {
        "font": style["Fontname"], "size": _number(style["Fontsize"], 60), "bold": _on(style["Bold"]),
        "italic": _on(style["Italic"]), "underline": _on(style["Underline"]), "outline": _number(style["Outline"]),
        "shadow": _number(style["Shadow"]), "box": _number(style["BorderStyle"], 1) == 3,
        "alignment": int(_number(style["Alignment"], 2)), "margin_left": int(_number(style["MarginL"])),
        "margin_right": int(_number(style["MarginR"])), "margin_vertical": int(_number(style["MarginV"])),
    }
    for name, field in (("color", "PrimaryColour"), ("outline_color", "OutlineColour"), ("shadow_color", "BackColour")):
        alpha, color = parse_color(style[field])
        values[name] = color
        values[name.replace("_color", "") + "_opacity"] = _half_up(100 - alpha * 100 / 255)
    return values


def with_values(line: Any, values: Dict[str, Any]) -> str:
    """``line`` with what the editor shows; the parts the editor doesn't show stay."""
    style, shown = parse_style(line), {**editor_values(line), **values}
    for field, name in (("Bold", "bold"), ("Italic", "italic"), ("Underline", "underline")):
        style[field] = "-1" if shown[name] else "0"
    for field, name in (("Outline", "outline"), ("Shadow", "shadow"), ("MarginL", "margin_left"),
                        ("MarginR", "margin_right"), ("MarginV", "margin_vertical")):
        style[field] = _text(max(0.0, _number(shown[name])))
    for field, name in (("PrimaryColour", "color"), ("OutlineColour", "outline_color"), ("BackColour", "shadow_color")):
        opacity = min(100.0, max(0.0, _number(shown[name.replace("_color", "") + "_opacity"], 100)))
        style[field] = ass_color(_half_up((100 - opacity) * 255 / 100), shown[name])
    alignment = int(_number(shown["alignment"], 2))
    style.update(Fontsize=_text(max(1.0, _number(shown["size"], 60))),
                 Fontname=" ".join(str(shown["font"] or "").replace(",", " ").split()) or "Arial",
                 BorderStyle="3" if shown["box"] else "1", Alignment=str(alignment if 1 <= alignment <= 9 else 2))
    return style_line(style)


def summary(mode: Any, line: Any) -> str:
    """The style in a few words, for the button beside it."""
    if mode != "custom":
        return KEEP_SUMMARY
    if is_plain(line):
        return PLAIN_SUMMARY
    values = editor_values(line)
    parts = [f"{values['font']} {_text(values['size'])}"]
    parts += [name for name in ("bold", "italic", "underline") if values[name]] + [values["color"]]
    parts.append(f"box {values['outline_color']}" if values["box"] else f"outline {_text(values['outline'])}")
    return ", ".join(parts)


def active_style(mode: Any, line: Any, override: bool = False) -> str:
    """The style line to use; "" when the subtitles keep their own look. The plain style counts only with ``override``
    ("Override styles"), where it replaces the styles of an ASS file."""
    return "" if mode != "custom" or (is_plain(line) and not override) else style_line(parse_style(line))


# ---- styles of .ass / .ssa files ----------------------------------------------------------------------------------

def _sections(text: str) -> List[Tuple[str, str]]:
    """``(section in lower case, line)`` of every line of an ASS file."""
    rows, section = [], ""
    for line in text.lstrip("\ufeff").replace("\r\n", "\n").split("\n"):
        match = re.match(r"^\s*\[(.+?)\]\s*$", line)
        section = match.group(1).lower() if match else section
        rows.append((section, line))
    return rows


def _play_height(rows: Sequence[Tuple[str, str]]) -> float:
    """The picture height the file's sizes are meant for (libass: 288 when the file says nothing)."""
    found = {}
    for _section, line in rows:
        match = re.match(r"^\s*PlayRes([XY]):\s*(\d+)", line, re.IGNORECASE)
        if match and int(match.group(2)) > 0:
            found[match.group(1).upper()] = float(match.group(2))
    return found.get("Y") or (found["X"] * 3 / 4 if "X" in found else 288.0)


def _scaled(style: Style, factor: float) -> Style:
    if factor == 1:
        return style
    sizes = {field: _number(style[field]) * factor for field in _SIZES}
    return {**style, **{field: str(_half_up(size)) if field.startswith("Margin") else _text(size)
                        for field, size in sizes.items()}}


def _file_styles(rows: Sequence[Tuple[str, str]]) -> List[Style]:
    """The styles of a file as V4+ fields, in the file's own sizes."""
    styles, columns = [], None
    for section, line in rows:
        if section not in ("v4+ styles", "v4 styles", "v4 styles+"):
            continue
        old = section == "v4 styles"
        head, _colon, rest = line.partition(":")
        head = head.strip().lower()
        if head == "format":
            columns = [name.strip() for name in rest.split(",")]
        elif head == "style" and columns:
            values = dict(zip(columns, (value.strip() for value in rest.split(","))))
            style = parse_style("")
            style.update({field: value for field, value in values.items() if field in style and value})
            for field in ("PrimaryColour", "SecondaryColour", "OutlineColour", "BackColour"):
                style[field] = ass_color(*parse_color(style[field]))
            if old:   # SSA: one colour for the outline and the shadow, and its own numbers for the position
                style["OutlineColour"], style["BackColour"] = style["BackColour"], "&H80000000"
                place = int(_number(style["Alignment"], 2))
                style["Alignment"] = str((place & 3 or 2) + (6 if place & 4 else 3 if place & 8 else 0))
            styles.append(style)
    return styles


def styles_of(text: str) -> List[Tuple[str, str]]:
    """``(name, style line)`` of the styles in the text of an .ass or .ssa file, sized for :data:`PLAY_Y` lines."""
    rows = _sections(text)
    factor = PLAY_Y / _play_height(rows)
    return [(style["Name"], style_line(_scaled(style, factor))) for style in _file_styles(rows)]


def load_styles(path: str, name: str = "") -> List[Tuple[str, str]]:
    """The styles of a file ("Load ASS style"); raises ``ValueError`` with the text to show when it has none."""
    import os
    from subtitle_processor import _decode_subtitle
    found = styles_of(_decode_subtitle(path)[0])
    if not found:
        raise ValueError(ERR_NO_STYLES.format(name=name or os.path.basename(path)))
    return found


def font_family(path: str, name: str = "") -> str:
    """The name a font file has in a style; raises ``ValueError`` with the text to show when it is no font."""
    import os
    try:
        from PIL import ImageFont
        family = ImageFont.truetype(path, 20).getname()[0]
    except (OSError, ValueError, ImportError):
        family = ""
    if not family:
        raise ValueError(ERR_FONT.format(name=name or os.path.basename(path)))
    return family


# ---- the lines of a subtitle file ---------------------------------------------------------------------------------
#
# A line is a list of ``(kind, value)``: "t" text · "b" "i" "u" "s" switched on ("1") or off ("") · "c" a colour
# ("#RRGGBB", "" the style's) · "an" the position · "r" back to the style. The other ASS tags (exact positions, animation) are left out.

Token = Tuple[str, str]
Line = Tuple[int, int, List[Token]]

_COLORS = {"white": "#FFFFFF", "lime": "#00FF00", "cyan": "#00FFFF", "red": "#FF0000", "yellow": "#FFFF00",
           "magenta": "#FF00FF", "blue": "#0000FF", "black": "#000000", "green": "#008000", "gray": "#808080",
           "silver": "#C0C0C0", "orange": "#FFA500", "purple": "#800080"}
_VTT_COLORS = ("white", "lime", "cyan", "red", "yellow", "magenta", "blue", "black")   # the classes players know
_STAMP = r"(?:(\d+):)?(\d+):(\d+)(?:[,.](\d+))?"
_TIMING = re.compile(rf"^\s*{_STAMP}\s*-->\s*{_STAMP}")
_ASS_TAG = re.compile(r"\\(?:(an)(\d)|(1?c)(&?H?[0-9A-Fa-f]*&?)(?![A-Za-z(])|([bius])(\d*)(?![A-Za-z(])|(p)(\d+)|(r))")
_SRT_TAG = re.compile(r"\{(\\[^{}]*)\}|<(/?)(b|i|u|s|font)((?:\s[^<>]*)?)>", re.IGNORECASE)
_VTT_TAG = re.compile(r"<(/?)([^<>\s.]*)([^<>]*)>")
_VTT_HEIGHT = re.compile(r"\sline:(\d+(?:\.\d+)?)%")   # the cue setting: 0% is the top of the picture


def _milliseconds(hours: Any, minutes: Any, seconds: Any, fraction: Any) -> int:
    return ((int(hours or 0) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(str(fraction or "0").ljust(3, "0")[:3])


def _ass_tags(block: str) -> List[Token]:
    """The tags inside one ``{...}``; "p" (a drawing starts or ends) is only for :func:`_ass_line`."""
    tokens: List[Token] = []
    for match in _ASS_TAG.finditer(block):
        an, place, color, value, switch, on, drawing, scale, reset = match.groups()
        if an:
            tokens.append(("an", place))
        elif color:
            tokens.append(("c", parse_color(value)[1] if re.search(r"[0-9A-Fa-f]", value.lstrip("&Hh")) else ""))
        elif switch:
            tokens.append((switch, "1" if on.strip("0") else ""))
        elif drawing:
            tokens.append(("p", "1" if scale.strip("0") else ""))
        elif reset:
            tokens.append(("r", ""))
    return tokens


def _srt_line(text: str) -> List[Token]:
    tokens, at = [], 0
    for match in _SRT_TAG.finditer(text):
        tokens.append(("t", text[at:match.start()]))
        at = match.end()
        block, closing, tag, rest = match.groups()
        if block:
            tokens += [token for token in _ass_tags(block) if token[0] != "p"]
        elif tag.lower() != "font":
            tokens.append((tag.lower(), "" if closing else "1"))
        elif closing:
            tokens.append(("c", ""))
        else:
            color = re.search(r"color\s*=\s*[\"']?\s*(#?\w+)", rest, re.IGNORECASE)
            value = color.group(1) if color else ""
            value = _COLORS.get(value.lower(), "#" + value.lstrip("#").upper())
            if re.fullmatch(r"#[0-9A-F]{6}", value):
                tokens.append(("c", value))
    return [token for token in tokens + [("t", text[at:])] if token != ("t", "")]


def _vtt_line(text: str) -> List[Token]:
    tokens, at = [], 0
    for match in _VTT_TAG.finditer(text):
        tokens.append(("t", html.unescape(text[at:match.start()])))
        at = match.end()
        closing, tag, rest = match.groups()
        if tag in ("b", "i", "u"):
            tokens.append((tag, "" if closing else "1"))
        elif tag == "c":
            color = next((_COLORS[name] for name in rest.split(".") if name in _COLORS), "")
            if closing or color:
                tokens.append(("c", color))
    return [token for token in tokens + [("t", html.unescape(text[at:]))] if token != ("t", "")]


def _ass_line(text: str) -> List[Token]:
    tokens, drawing = [], False
    for part in re.split(r"(\{[^}]*\})", text):
        if part.startswith("{") and part.endswith("}"):
            for token in _ass_tags(part[1:-1]):
                if token[0] == "p":
                    drawing = token[1] == "1"
                else:
                    tokens.append(token)
        elif part and not drawing:
            tokens.append(("t", part.replace("\\N", "\n").replace("\\n", " ").replace("\\h", "\u00a0")))
    return tokens


def _text_lines(text: str, vtt: bool) -> List[Line]:
    rows = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    times = [(n, match) for n, match in ((n, _TIMING.match(row)) for n, row in enumerate(rows)) if match]
    lines = []
    for number, (at, match) in enumerate(times):
        block = rows[at + 1:times[number + 1][0] if number + 1 < len(times) else len(rows)]
        if vtt:
            block = block[:next((n for n, row in enumerate(block) if not row.strip()), len(block))]
        elif number + 1 < len(times) and block and block[-1].strip().isdigit() \
                and (len(block) == 1 or not block[-2].strip()):
            block.pop()   # the next line's number
        words = "\n".join(block).strip("\n")
        if words.strip():
            height = _VTT_HEIGHT.search(rows[at], match.end()) if vtt else None
            lines.append((_milliseconds(*match.groups()[:4]), _milliseconds(*match.groups()[4:]),
                          ([("an", "8")] if height and float(height.group(1)) < 50 else [])
                          + (_vtt_line if vtt else _srt_line)(words)))
    return lines


def _ass_lines(text: str) -> List[Line]:
    lines: List[Line] = []
    columns: List[str] = []
    for section, line in _sections(text):
        if section != "events":
            continue
        head, _colon, rest = line.partition(":")
        head = head.strip().lower()
        if head == "format":
            columns = [name.strip().lower() for name in rest.split(",")]
        elif head == "dialogue" and columns:
            values = dict(zip(columns, rest.split(",", len(columns) - 1)))
            start, end = (re.match(rf"^\s*{_STAMP}", values.get(name) or "") for name in ("start", "end"))
            tokens = _ass_line((values.get("text") or "").rstrip())
            if start and end and any(kind == "t" and value.strip() for kind, value in tokens):
                lines.append((_milliseconds(*start.groups()), _milliseconds(*end.groups()), tokens))
    lines.sort(key=lambda row: row[:2])
    return [row for n, row in enumerate(lines)   # the same words on two layers are one line
            if n == 0 or row[:2] != lines[n - 1][:2] or _words(row[2]) != _words(lines[n - 1][2])]


def _words(tokens: Sequence[Token]) -> str:
    return "".join(value for kind, value in tokens if kind == "t")


# ---- writing ------------------------------------------------------------------------------------------------------

def _clock(milliseconds: int, comma: str) -> str:
    seconds, rest = divmod(max(0, milliseconds), 1000)
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}{comma}{rest:03d}"


def _ass_clock(milliseconds: int) -> str:
    hundredths = _half_up(max(0, milliseconds) / 10)
    return f"{hundredths // 360000}:{hundredths // 6000 % 60:02d}:{hundredths // 100 % 60:02d}.{hundredths % 100:02d}"


def _tagged(tokens: Sequence[Token], kinds: str, escape: Any, color: Any) -> str:
    """The line with ``<b>``-like tags for ``kinds``, always closed and never crossing. ``color(value)`` gives a
    colour's ``(opening, closing)`` tags, None when the format has no such colour."""
    out: List[str] = []
    opened: List[Tuple[str, str, str]] = []

    def switch(kind: str, tags: Optional[Tuple[str, str]]) -> None:
        at = next((n for n, row in enumerate(opened) if row[0] == kind), None)
        if at is not None:
            above = opened[at + 1:]
            out.extend(row[2] for row in reversed(opened[at:]))
            opened[at:] = above
            out.extend(row[1] for row in above)
        if tags:
            opened.append((kind, *tags))
            out.append(tags[0])

    for kind, value in tokens:
        if kind == "t":
            out.append(escape(value))
        elif kind == "r":
            while opened:
                out.append(opened.pop()[2])
        elif kind == "c":
            switch("c", color(value) if value else None)
        elif kind in kinds:
            switch(kind, (f"<{kind}>", f"</{kind}>") if value else None)
    out.extend(row[2] for row in reversed(opened))
    return "".join(out)


def _no_blank_lines(text: str) -> str:
    """A blank line would end the entry."""
    return re.sub(r"\n\s*\n", "\n", text)


def _to_srt(lines: Sequence[Line], style: str) -> str:
    values = editor_values(style)
    tags = [kind for kind, name in (("b", "bold"), ("i", "italic"), ("u", "underline")) if values[name]]
    before, after = "".join(f"<{tag}>" for tag in tags), "".join(f"</{tag}>" for tag in reversed(tags))
    if values["color"] != "#FFFFFF":
        before, after = before + f'<font color="{values["color"]}">', "</font>" + after
    out = []
    for number, (start, end, tokens) in enumerate(lines, 1):
        place = next((value for kind, value in tokens if kind == "an" and value != "2"), "")
        words = _no_blank_lines(_tagged(tokens, "bius", str, lambda color: (f'<font color="{color}">', "</font>")))
        out.append(f"{number}\n{_clock(start, ',')} --> {_clock(end, ',')}\n"
                   + (f"{{\\an{place}}}" if place else "") + before + words + after + "\n")
    return "\n".join(out)


def _cue_block(style: str) -> str:
    """The style as VTT CSS."""
    values = editor_values(style)

    def rgba(color: str, opacity: int) -> str:
        if opacity >= 100:
            return color
        red, green, blue = (int(color[n:n + 2], 16) for n in (1, 3, 5))
        part = f"{opacity / 100:.2f}".rstrip("0").rstrip(".")
        return f"rgba({red}, {green}, {blue}, {part})"

    font = re.sub(r"[\"\\<>{};]", "", values["font"])
    rules = [f'font-family: "{font}"', f"color: {rgba(values['color'], values['color_opacity'])}"]
    if values["box"]:
        rules.append(f"background-color: {rgba(values['outline_color'], values['outline_opacity'])}")
    rules += [rule for name, rule in (("bold", "font-weight: bold"), ("italic", "font-style: italic"),
                                      ("underline", "text-decoration: underline")) if values[name]]
    return "STYLE\n::cue {\n" + "".join(f"  {rule};\n" for rule in rules) + "}\n"


def _to_vtt(lines: Sequence[Line], style: str) -> str:
    def color(value: str) -> Optional[Tuple[str, str]]:
        name = next((name for name in _VTT_COLORS if _COLORS[name] == value), "")
        return (f"<c.{name}>", "</c>") if name else None

    def escape(text: str) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    out = ["WEBVTT\n"] + ([_cue_block(style)] if style else [])
    for start, end, tokens in lines:
        top = any(kind == "an" and value in ("7", "8", "9") for kind, value in tokens)
        out.append(f"{_clock(start, '.')} --> {_clock(end, '.')}{' line:5%' if top else ''}\n"
                   + _no_blank_lines(_tagged(tokens, "biu", escape, color)) + "\n")
    return "\n".join(out)


def _to_ass(lines: Sequence[Line], style: str) -> str:
    look = parse_style(style)
    look["Name"] = "Default"
    usual = {"b": "1" if _on(look["Bold"]) else "0", "i": "1" if _on(look["Italic"]) else "0",
             "u": "1" if _on(look["Underline"]) else "0", "s": "1" if _on(look["StrikeOut"]) else "0"}
    out = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {PLAY_X}", f"PlayResY: {PLAY_Y}", "WrapStyle: 0",
           "ScaledBorderAndShadow: yes", "", "[V4+ Styles]", "Format: " + ", ".join(FIELDS), style_line(look), "",
           "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for start, end, tokens in lines:
        words = ""
        for kind, value in tokens:
            if kind == "t":
                words += value.replace("{", "\\{").replace("\n", "\\N")
            elif kind == "c":
                words += f"{{\\c{ass_color(0, value).replace('&H00', '&H')}&}}" if value else "{\\c}"
            elif kind == "r":
                words += "{\\r}"
            else:
                words += f"{{\\{kind}{value or usual[kind]}}}"
        out.append(f"Dialogue: 0,{_ass_clock(start)},{_ass_clock(end)},Default,,0,0,0,,{words}")
    return "\n".join(out) + "\n"


def video_track(text: str, style: str) -> str:
    """The text of a VTT file with a style as the ASS track of a video, with the parts of the style VTT keeps."""
    look = parse_style(style)
    return _to_ass(_text_lines(text, True), style_line({**parse_style(""), **{field: look[field] for field in _VTT_LOOK}}))


def restyle_ass(text: str, style: str) -> str:
    """"Override styles": every style of an ASS or SSA file gets the look of ``style``; the names, the lines and the
    tags inside them stay. An SSA file becomes ASS."""
    rows = _sections(text)
    look = _scaled(parse_style(style), _play_height(rows) / PLAY_Y)
    names = [found["Name"] for found in _file_styles(rows)] or ["Default"]
    out: List[str] = []
    written = False
    for section, line in rows:
        head = line.partition(":")[0].strip().lower()
        if section in ("v4+ styles", "v4 styles", "v4 styles+"):
            if not written:
                written = True
                out += ["[V4+ Styles]", "Format: " + ", ".join(FIELDS)]
                out += [style_line({**look, "Name": name}) for name in names] + [""]
            continue
        if head == "scripttype":
            line = "ScriptType: v4.00+"
        elif section == "events" and head == "format":
            line = re.sub(r"\bMarked\b", "Layer", line)
        elif section == "events":
            line = re.sub(r"^(\s*\w+:\s*)Marked=\d+", r"\g<1>0", line)
        out.append(line)
    return ("\r\n" if "\r\n" in text else "\n").join(out)


def convert(text: str, extension: str, output_format: str, style: str, override: bool) -> Tuple[str, str]:
    """``(text, extension)`` of a finished subtitle file (``.srt .vtt .ass .ssa``) in the wanted format and look.
    ``style`` is :func:`active_style`. Unchanged when it already is what is wanted."""
    ass = extension in (".ass", ".ssa")
    target = extension if output_format == "same" else "." + output_format
    if ass and target in (".ass", ".ssa"):
        return (restyle_ass(text, style), ".ass") if style and override else (text, extension)
    style = "" if is_plain(style) else style
    if output_format == "same" and style:
        target = ".ass"
    if target == extension and not style:
        return text, extension
    if target == extension == ".vtt":   # the cue positions stay
        head, blank, rest = text.replace("\r\n", "\n").partition("\n\n")
        return f"{head}\n\n{_cue_block(style)}\n{rest}" if blank else text, extension
    lines = _ass_lines(text) if ass else _text_lines(text, extension == ".vtt")
    return {".ass": _to_ass, ".srt": _to_srt, ".vtt": _to_vtt}[target](lines, style), target
