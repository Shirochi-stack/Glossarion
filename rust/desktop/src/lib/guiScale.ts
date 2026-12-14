// GUI scale like Glossarion's dpi_setup.py: "GUI Scale Factor" (gui_scale_factor), "Auto DPI Scale"
// (auto_dpi_scale) and "GUI Font Scale" (gui_font_scale).
//
// Glossarion treats the scale factor as the *total* scale on the screen's physical pixels (it divides
// the system DPI scale out of QT_SCALE_FACTOR; on macOS it multiplies the Retina factor). A webview's
// CSS pixel already includes the system scale, so the page zoom here is factor / devicePixelRatio
// (macOS: the factor itself). The font scale multiplies every CSS font size: vite.config.ts rewrites
// `font-size: N` to `calc(N * var(--gui-font-scale, 1))`, the way dpi_setup scales stylesheet font sizes.

export const DEFAULT_SCALE_FACTOR = 1.0;
export const DEFAULT_FONT_SCALE = 1.0;
export const FONT_SCALE_VAR = "--gui-font-scale";

/** dpi_setup._get_default_scale_for_resolution: the primary screen's width in physical pixels. */
export function defaultScaleForResolution(width: number): number {
  if (!(width > 0)) return DEFAULT_SCALE_FACTOR;
  if (width >= 1600 && width < 1920) return 0.85;
  if (width >= 1366 && width < 1600) return 0.7;
  if (width >= 3840) return 1.7; // 4K
  if (width >= 2560) return 1.15; // 1440p
  if (width >= 1920) return 1.0; // 1080p
  if (width >= 900) return 0.85;
  return 0.62; // 720p or lower
}

/** Python truthiness of a config value (`cfg.get(key, default)` in an `if`). */
function truthy(value: unknown): boolean {
  if (Array.isArray(value)) return value.length > 0;
  if (value && typeof value === "object") return Object.keys(value).length > 0;
  return Boolean(value);
}

/** dpi_setup._read_scale_factor: the total scale Glossarion would use for this config and screen. */
export function readScaleFactor(config: Record<string, unknown>, screenWidthPx: number): number {
  const auto = "auto_dpi_scale" in config ? truthy(config.auto_dpi_scale) : true;
  if (auto) return defaultScaleForResolution(screenWidthPx);
  const raw = config.gui_scale_factor;
  if (raw === null || raw === undefined) return defaultScaleForResolution(screenWidthPx);
  const factor = typeof raw === "number" ? raw : Number(String(raw).trim());
  if (!Number.isFinite(factor) || (typeof raw === "string" && raw.trim() === "")) {
    return defaultScaleForResolution(screenWidthPx);
  }
  return Math.min(3.0, Math.max(0.5, factor));
}

/** dpi_setup._read_font_scale: 0.5-1.5, 1.0 when unset or unreadable. */
export function readFontScale(config: Record<string, unknown>): number {
  const raw = config.gui_font_scale ?? DEFAULT_FONT_SCALE;
  const factor = typeof raw === "number" ? raw : Number(String(raw).trim());
  if (!Number.isFinite(factor) || (typeof raw === "string" && raw.trim() === "")) return DEFAULT_FONT_SCALE;
  return Math.min(1.5, Math.max(0.5, factor));
}

/** The webview zoom that gives `factor` on the physical pixels: Qt's QT_SCALE_FACTOR (0.25-4.0). */
export function webviewZoom(factor: number, baseDevicePixelRatio: number, mac: boolean): number {
  const system = baseDevicePixelRatio > 0.5 ? baseDevicePixelRatio : 1;
  const zoom = mac ? factor : factor / system;
  return Math.round(Math.min(4.0, Math.max(0.25, zoom)) * 10000) / 10000;
}

const FONT_SIZE_VALUE = /^(\d+(?:\.\d+)?|\.\d+)(px|pt|rem)$/i;

/** One `font-size` value scaled by the font scale variable (lengths only; keywords, %, em and var() stay). */
export function scaleFontSizeValue(value: string): string {
  const v = value.trim();
  const important = /\s*!important$/i.test(v);
  const bare = v.replace(/\s*!important$/i, "");
  if (!FONT_SIZE_VALUE.test(bare)) return value;
  return `calc(${bare} * var(${FONT_SCALE_VAR}, 1))${important ? " !important" : ""}`;
}

// ---------------------------------------------------------------------------------------------
// Applying it to the window
// ---------------------------------------------------------------------------------------------

let appliedZoom = 1;
let baseDpr: number | null = null;

/** The screen's own scale (devicePixelRatio without the page zoom this module set). */
function baseDevicePixelRatio(): number {
  if (baseDpr === null) baseDpr = (window.devicePixelRatio || 1) / appliedZoom;
  return baseDpr;
}

async function setZoom(zoom: number, tauri: boolean): Promise<void> {
  if (tauri) {
    try {
      const { getCurrentWebview } = await import("@tauri-apps/api/webview");
      await getCurrentWebview().setZoom(zoom);
      return;
    } catch {
      /* fall back to CSS zoom */
    }
  }
  (document.documentElement.style as CSSStyleDeclaration & { zoom: string }).zoom = zoom === 1 ? "" : String(zoom);
}

/** Apply the scale and font scale of `config` to this window. Returns the zoom and font scale used. */
export async function applyGuiScale(
  config: Record<string, unknown>,
  opts: { tauri: boolean; mac: boolean },
): Promise<{ zoom: number; fontScale: number }> {
  const fontScale = readFontScale(config);
  document.documentElement.style.setProperty(FONT_SCALE_VAR, String(fontScale));
  const dpr = baseDevicePixelRatio();
  // screen.width is in CSS pixels: times devicePixelRatio it is the physical width (zoom cancels out).
  const physicalWidth = Math.round((window.screen?.width || 0) * (window.devicePixelRatio || 1));
  const zoom = webviewZoom(readScaleFactor(config, physicalWidth), dpr, opts.mac);
  if (zoom !== appliedZoom) {
    await setZoom(zoom, opts.tauri);
    appliedZoom = zoom;
  }
  return { zoom, fontScale };
}

/** Test hook: forget the remembered zoom and screen scale. */
export function resetGuiScaleState(): void {
  appliedZoom = 1;
  baseDpr = null;
}
