// The EPUB reader's look, kept in Settings like Glossarion's reader (epub_library.py):
// epub_reader_font_size (pt), epub_reader_line_spacing, epub_reader_theme (index into the six
// colour themes), epub_reader_layout and epub_reader_native_toc. The engine sends the same values
// with every preview (`reader` in /api/epub/preview); a value saved in Settings wins.

export interface ReaderTheme {
  name: string;
  bg: string;
  fg: string;
  heading: string;
  link: string;
}

/** `_READER_THEMES` of Glossarion's reader, in its order. */
export const READER_THEMES: ReaderTheme[] = [
  { name: "Dark", bg: "#1e1e1e", fg: "#d4d4d4", heading: "#c8c8f0", link: "#6c9bd2" },
  { name: "Light", bg: "#faf9f6", fg: "#2c2c2c", heading: "#333333", link: "#1a73e8" },
  { name: "Sepia", bg: "#f4ecd8", fg: "#5b4636", heading: "#3e2c1c", link: "#8b5e3c" },
  { name: "Midnight", bg: "#0d1117", fg: "#c9d1d9", heading: "#58a6ff", link: "#58a6ff" },
  { name: "Forest", bg: "#1a2e1a", fg: "#c8d8c8", heading: "#7ec87e", link: "#5dbd5d" },
  { name: "Rose", bg: "#2e1a2e", fg: "#e0c8e0", heading: "#d89ad8", link: "#c074c0" },
];

export type ReaderLayout = "single_page" | "scroll" | "all_scroll" | "double_page";

export const READER_LAYOUTS: Array<{ value: ReaderLayout; label: string }> = [
  { value: "single_page", label: "Single page" },
  { value: "double_page", label: "Two pages" },
  { value: "scroll", label: "Scroll (one chapter)" },
  { value: "all_scroll", label: "Scroll (all chapters)" },
];

export interface ReaderPrefs {
  fontSizePt: number;
  lineSpacing: number;
  themeIndex: number;
  layout: ReaderLayout;
  nativeToc: boolean;
}

/** What the engine sent with the preview (`reader`). */
export interface EngineReaderPrefs {
  font_size_pt?: number;
  line_spacing?: number;
  theme?: { index?: number };
  layout?: string;
  native_toc?: boolean;
}

const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n));

function num(v: unknown): number | undefined {
  const n = typeof v === "string" ? Number(v) : v;
  return typeof n === "number" && Number.isFinite(n) ? n : undefined;
}

/** The reader settings from Settings, then the engine's copy, then the Settings screen defaults. */
export function readerPrefs(config: Record<string, unknown>, engine?: EngineReaderPrefs | null): ReaderPrefs {
  const size = num(config.epub_reader_font_size) ?? num(engine?.font_size_pt) ?? 12;
  const spacing = num(config.epub_reader_line_spacing) ?? num(engine?.line_spacing) ?? 1.6;
  const theme = num(config.epub_reader_theme) ?? num(engine?.theme?.index) ?? 0;
  const layoutRaw = String(config.epub_reader_layout ?? engine?.layout ?? "single_page");
  const layout = (READER_LAYOUTS.some((l) => l.value === layoutRaw) ? layoutRaw : "single_page") as ReaderLayout;
  const nativeRaw = config.epub_reader_native_toc ?? engine?.native_toc ?? false;
  return {
    fontSizePt: clamp(Math.round(size), 8, 32),
    lineSpacing: clamp(spacing, 1.0, 3.0),
    themeIndex: Number.isInteger(theme) && theme >= 0 && theme < READER_THEMES.length ? theme : 0,
    layout,
    nativeToc: nativeRaw === true || nativeRaw === "true",
  };
}

/** CSS pixels for a size in points (the reader's sizes are points, as in Glossarion). */
export const ptToPx = (pt: number) => Math.round((pt * 96) / 72);
