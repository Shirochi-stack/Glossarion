// The style of translated subtitles (`video_subtitle_style`, an ASS `Style` line) as its editor shows it. Port of the
// editor's half of src/subtitle_style.py; tests/fixtures/subtitle_style_cases.json checks both. The engine
// (subtitle_style.rs) writes the subtitles with it.

export const FORMAT_KEY = "video_subtitle_output_format";
export const MODE_KEY = "video_subtitle_style_mode";
export const STYLE_KEY = "video_subtitle_style";
export const OVERRIDE_KEY = "video_subtitle_override_styles";
export const FONT_FILE_KEY = "video_subtitle_font_file";

/** The settings the style editor changes together. */
export interface StyleSettings {
  [MODE_KEY]: string;
  [STYLE_KEY]: string;
  [OVERRIDE_KEY]: boolean;
  [FONT_FILE_KEY]: string;
}

export const styleSettings = (config: Record<string, unknown>): StyleSettings => ({
  [MODE_KEY]: config[MODE_KEY] === "custom" ? "custom" : "keep",
  [STYLE_KEY]: String(config[STYLE_KEY] ?? ""),
  [OVERRIDE_KEY]: Boolean(config[OVERRIDE_KEY] ?? false),
  [FONT_FILE_KEY]: String(config[FONT_FILE_KEY] ?? ""),
});

export const STYLE_MODES: Array<[string, string]> = [
  ["keep", "Keep the subtitles' own look"],
  ["custom", "Use my style"],
];
export const PREVIEW_TEXT = "Subtitles look like this.";
export const NOTES: Record<string, string> = {
  same: "SRT and VTT subtitles become ASS files when they get a style: ASS is the only format that keeps all of it.",
  ass: "ASS keeps every part of the style.",
  srt: "SRT keeps bold, italic, underline and the text colour, if the player supports them. The rest is ignored.",
  vtt: "VTT keeps the font, bold, italic, underline, the text colour and the box, if the player supports them. The rest is ignored. An MKV video gets them as an ASS track, because a VTT track loses them.",
};
export const ALIGNMENTS: Array<[string, string]> = [
  ["1", "Bottom left"], ["2", "Bottom centre"], ["3", "Bottom right"], ["4", "Middle left"], ["5", "Middle centre"],
  ["6", "Middle right"], ["7", "Top left"], ["8", "Top centre"], ["9", "Top right"],
];

export interface StyleValues {
  font: string;
  size: number;
  bold: boolean;
  italic: boolean;
  underline: boolean;
  color: string;
  color_opacity: number;
  outline_color: string;
  outline_opacity: number;
  shadow_color: string;
  shadow_opacity: number;
  outline: number;
  shadow: number;
  box: boolean;
  alignment: number;
  margin_left: number;
  margin_right: number;
  margin_vertical: number;
}

const SRT_FIELDS: Array<keyof StyleValues> = ["bold", "italic", "underline", "color"];
const VTT_FIELDS: Array<keyof StyleValues> = [...SRT_FIELDS, "font", "color_opacity", "box", "outline_color", "outline_opacity"];

/** Whether a part of the style is kept in an output format. */
export function applies(field: keyof StyleValues, format: string): boolean {
  const kept = { srt: SRT_FIELDS, vtt: VTT_FIELDS }[format];
  return !kept || kept.includes(field);
}

const FIELDS = [
  "Name", "Fontname", "Fontsize", "PrimaryColour", "SecondaryColour", "OutlineColour", "BackColour", "Bold", "Italic",
  "Underline", "StrikeOut", "ScaleX", "ScaleY", "Spacing", "Angle", "BorderStyle", "Outline", "Shadow", "Alignment",
  "MarginL", "MarginR", "MarginV", "Encoding",
];
const DEFAULT_STYLE =
  "Default,Arial,60,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,3,1,2,60,60,50,1";

const halfUp = (value: number) => Math.floor(value + 0.5);
const numberText = (value: number) => String(halfUp(value * 10) / 10);
const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

function number(value: unknown, fallback = 0): number {
  const text = String(value).trim();
  const parsed = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(text) ? Number(text) : NaN;
  return Number.isFinite(parsed) ? parsed : fallback;
}

/** `[alpha, "#RRGGBB"]` of an ASS colour (`&HAABBGGRR`, `&HBBGGRR&` or a number); alpha 0 is opaque. */
function parseColor(value: string): [number, string] {
  const text = value.trim().toUpperCase().replace(/^&+|&+$/g, "");
  const hex = /^H([0-9A-F]+)$/.exec(text)?.[1];
  const all = hex ? BigInt(`0x${hex}`) : /^[+-]?\d+$/.test(text) ? BigInt(text.replace(/^\+/, "")) : 0n;
  const [alpha, blue, green, red] = [24n, 16n, 8n, 0n].map((shift) => Number((all >> shift) & 0xffn));
  const two = (n: number) => n.toString(16).padStart(2, "0").toUpperCase();
  return [alpha, `#${two(red)}${two(green)}${two(blue)}`];
}

function assColor(alpha: number, color: string): string {
  const bare = color.trim().replace(/^#+/, "");
  const text = /^[0-9A-Fa-f]{6}$/.test(bare) ? bare : "FFFFFF";
  const start = alpha.toString(16).padStart(2, "0");
  return `&H${start}${text.slice(4, 6)}${text.slice(2, 4)}${text.slice(0, 2)}`.toUpperCase();
}

/** The fields of an ASS Style line; what is missing comes from the plain style. */
function parseStyle(line: string): Record<string, string> {
  const values = line.replace(/^\s*Style:\s*/i, "").split(",").map((v) => v.trim());
  const plain = DEFAULT_STYLE.split(",");
  return Object.fromEntries(FIELDS.map((field, n) => [field, values[n] || plain[n]]));
}

const styleLine = (style: Record<string, string>) => `Style: ${FIELDS.map((f) => style[f].replaceAll(",", " ")).join(",")}`;

export function editorValues(line: string): StyleValues {
  const style = parseStyle(line);
  const on = (field: string) => number(style[field]) !== 0;
  const color = (field: string): [string, number] => {
    const [alpha, value] = parseColor(style[field]);
    return [value, halfUp(100 - (alpha * 100) / 255)];
  };
  const [text, outline, shadow] = [color("PrimaryColour"), color("OutlineColour"), color("BackColour")];
  return {
    font: style.Fontname,
    size: number(style.Fontsize, 60),
    bold: on("Bold"),
    italic: on("Italic"),
    underline: on("Underline"),
    color: text[0],
    color_opacity: text[1],
    outline_color: outline[0],
    outline_opacity: outline[1],
    shadow_color: shadow[0],
    shadow_opacity: shadow[1],
    outline: number(style.Outline),
    shadow: number(style.Shadow),
    box: number(style.BorderStyle, 1) === 3,
    alignment: Math.trunc(number(style.Alignment, 2)),
    margin_left: Math.trunc(number(style.MarginL)),
    margin_right: Math.trunc(number(style.MarginR)),
    margin_vertical: Math.trunc(number(style.MarginV)),
  };
}

/** `line` with what the editor shows; the parts the editor doesn't show stay. */
export function withValues(line: string, values: Partial<StyleValues>): string {
  const shown = { ...editorValues(line), ...values };
  const size = (value: number) => numberText(Math.max(0, number(value)));
  const color = (value: string, opacity: number) =>
    assColor(halfUp(((100 - clamp(number(opacity, 100), 0, 100)) * 255) / 100), value);
  const alignment = Math.trunc(number(shown.alignment, 2));
  return styleLine({
    ...parseStyle(line),
    Bold: shown.bold ? "-1" : "0",
    Italic: shown.italic ? "-1" : "0",
    Underline: shown.underline ? "-1" : "0",
    Outline: size(shown.outline),
    Shadow: size(shown.shadow),
    MarginL: size(shown.margin_left),
    MarginR: size(shown.margin_right),
    MarginV: size(shown.margin_vertical),
    PrimaryColour: color(shown.color, shown.color_opacity),
    OutlineColour: color(shown.outline_color, shown.outline_opacity),
    BackColour: color(shown.shadow_color, shown.shadow_opacity),
    Fontsize: numberText(Math.max(1, number(shown.size, 60))),
    Fontname: shown.font.replaceAll(",", " ").split(/\s+/).filter(Boolean).join(" ") || "Arial",
    BorderStyle: shown.box ? "3" : "1",
    Alignment: String(alignment >= 1 && alignment <= 9 ? alignment : 2),
  });
}

/** The style changes nothing that could be seen. */
export function isPlain(line: string): boolean {
  const [style, plain] = [parseStyle(line), parseStyle("")];
  return (
    JSON.stringify(editorValues(line)) === JSON.stringify(editorValues("")) &&
    ["StrikeOut", "ScaleX", "ScaleY", "Spacing", "Angle"].every((field) => style[field] === plain[field])
  );
}

/** The style in a few words, for the button beside it. */
export function styleSummary(mode: string, line: string): string {
  if (mode !== "custom") return "the subtitles' own look";
  if (isPlain(line)) return "plain";
  const v = editorValues(line);
  return [
    `${v.font} ${numberText(v.size)}`,
    ...(["bold", "italic", "underline"] as const).filter((name) => v[name]),
    v.color,
    v.box ? `box ${v.outline_color}` : `outline ${numberText(v.outline)}`,
  ].join(", ");
}
