import { describe, expect, it } from "vitest";
import {
  defaultScaleForResolution, readFontScale, readScaleFactor, scaleFontSizeValue, webviewZoom,
} from "./guiScale";
import {
  adjustedTreeFontSize, boundedTreeHeight, treeFontRatio, treeFontSize, treeHeights, treeIdForPool, withTreeHeight,
} from "./keyTreeView";
import { initialReviewView, twoColumnLayoutEnabled } from "./reviewLayout";
import { isWheelLocked, wheelStepValue } from "../components/controls";
import { checkedRecently, lastUpdateCheckSecs } from "../features/updates/UpdatePanel";

describe("GUI scale (dpi_setup.py)", () => {
  it("picks the resolution default like _get_default_scale_for_resolution", () => {
    expect(defaultScaleForResolution(3840)).toBe(1.7);
    expect(defaultScaleForResolution(2560)).toBe(1.15);
    expect(defaultScaleForResolution(1920)).toBe(1.0);
    expect(defaultScaleForResolution(1680)).toBe(0.85);
    expect(defaultScaleForResolution(1440)).toBe(0.7);
    expect(defaultScaleForResolution(1280)).toBe(0.85);
    expect(defaultScaleForResolution(800)).toBe(0.62);
    expect(defaultScaleForResolution(0)).toBe(1.0);
  });

  it("uses the resolution default while Auto DPI Scale is on (the default)", () => {
    expect(readScaleFactor({ gui_scale_factor: 2 }, 3840)).toBe(1.7);
    expect(readScaleFactor({ auto_dpi_scale: true, gui_scale_factor: 2 }, 1920)).toBe(1.0);
  });

  it("uses GUI Scale Factor, clamped to 0.5-3.0, when Auto DPI Scale is off", () => {
    expect(readScaleFactor({ auto_dpi_scale: false, gui_scale_factor: 1.25 }, 1920)).toBe(1.25);
    expect(readScaleFactor({ auto_dpi_scale: false, gui_scale_factor: 9 }, 1920)).toBe(3.0);
    expect(readScaleFactor({ auto_dpi_scale: false, gui_scale_factor: 0.1 }, 1920)).toBe(0.5);
    expect(readScaleFactor({ auto_dpi_scale: false }, 2560)).toBe(1.15);
    expect(readScaleFactor({ auto_dpi_scale: false, gui_scale_factor: "abc" }, 2560)).toBe(1.15);
  });

  it("clamps GUI Font Scale to 0.5-1.5", () => {
    expect(readFontScale({})).toBe(1.0);
    expect(readFontScale({ gui_font_scale: 1.2 })).toBe(1.2);
    expect(readFontScale({ gui_font_scale: 4 })).toBe(1.5);
    expect(readFontScale({ gui_font_scale: 0.1 })).toBe(0.5);
    expect(readFontScale({ gui_font_scale: "x" })).toBe(1.0);
  });

  it("divides the system scale out of the zoom except on macOS", () => {
    expect(webviewZoom(1.5, 1.5, false)).toBe(1);
    expect(webviewZoom(1.7, 1.5, false)).toBeCloseTo(1.1333, 4);
    expect(webviewZoom(1.15, 2, true)).toBe(1.15);
    expect(webviewZoom(1.0, 0.25, false)).toBe(1.0);
  });

  it("scales CSS font sizes through the font scale variable", () => {
    expect(scaleFontSizeValue("13px")).toBe("calc(13px * var(--gui-font-scale, 1))");
    expect(scaleFontSizeValue("0.75rem")).toBe("calc(0.75rem * var(--gui-font-scale, 1))");
    expect(scaleFontSizeValue("10pt !important")).toBe("calc(10pt * var(--gui-font-scale, 1)) !important");
    expect(scaleFontSizeValue("1.4em")).toBe("1.4em");
    expect(scaleFontSizeValue("inherit")).toBe("inherit");
    expect(scaleFontSizeValue("var(--text-sm)")).toBe("var(--text-sm)");
  });
});

describe("Lock Mouse Wheel (model / profile)", () => {
  it("is locked unless turned off", () => {
    expect(isWheelLocked({}, "model_mousewheel_locked")).toBe(true);
    expect(isWheelLocked({ model_mousewheel_locked: false }, "model_mousewheel_locked")).toBe(false);
    expect(isWheelLocked({ profile_mousewheel_locked: true }, "profile_mousewheel_locked")).toBe(true);
  });

  it("steps like QComboBox: down = next, up = previous, no wrap-around", () => {
    const v = ["a", "b", "c"];
    expect(wheelStepValue(v, "a", 1)).toBe("b");
    expect(wheelStepValue(v, "b", -1)).toBe("a");
    expect(wheelStepValue(v, "c", 1)).toBeNull();
    expect(wheelStepValue(v, "a", -1)).toBeNull();
    expect(wheelStepValue(v, "zzz", 1)).toBe("a");
    expect(wheelStepValue(v, "a", 0)).toBeNull();
  });
});

describe("API-key list zoom and heights (multi_api_key_manager.py)", () => {
  it("bounds the font size to 8-32 points and steps from 10", () => {
    expect(treeFontSize({})).toBe(0);
    expect(treeFontSize({ multi_api_key_tree_font_size: 40 })).toBe(32);
    expect(treeFontSize({ multi_api_key_tree_font_size: 3 })).toBe(8);
    expect(treeFontRatio({})).toBe(1);
    expect(treeFontRatio({ multi_api_key_tree_font_size: 15 })).toBe(1.5);
    expect(adjustedTreeFontSize({}, 1)).toBe(11);
    expect(adjustedTreeFontSize({ multi_api_key_tree_font_size: 8 }, -1)).toBe(8);
  });

  it("keeps one bounded height per list, keyed like PySide6's trees", () => {
    expect(treeIdForPool("multi")).toBe("translation");
    expect(treeIdForPool("fallback")).toBe("fallback");
    expect(treeIdForPool("refinement")).toBe("dedicated:refinement");
    expect(boundedTreeHeight(50)).toBe(150);
    expect(boundedTreeHeight(5000)).toBe(1200);
    const cfg = { multi_api_key_tree_heights: { translation: 300, glossary: "x", fallback: 9999 } };
    expect(treeHeights(cfg)).toEqual({ translation: 300, fallback: 1200 });
    expect(withTreeHeight(cfg, "glossary", 200)).toEqual({ translation: 300, fallback: 1200, glossary: 200 });
    expect(withTreeHeight(cfg, "translation", null)).toEqual({ fallback: 1200 });
  });
});

describe("SDLXLIFF reviewer layout", () => {
  it("is Compact unless turned off, with the legacy keys as fallbacks", () => {
    expect(twoColumnLayoutEnabled({})).toBe(true);
    expect(initialReviewView({})).toBe("compact");
    expect(initialReviewView({ sdlxliff_two_column_layout: false })).toBe("notepad");
    expect(twoColumnLayoutEnabled({ sdlxliff_one_column_layout: "off" })).toBe(false);
    expect(twoColumnLayoutEnabled({ sdlxliff_one_row_layout: "yes" })).toBe(true);
    expect(twoColumnLayoutEnabled({ sdlxliff_two_column_layout: true, sdlxliff_one_column_layout: false })).toBe(true);
  });
});

describe("Update check throttle (last_update_check_time)", () => {
  it("skips an automatic check within 30 minutes of the last one", () => {
    const now = 1_800_000_000_000;
    expect(checkedRecently({ last_update_check_time: now / 1000 - 60 }, 0, now)).toBe(true);
    expect(checkedRecently({ last_update_check_time: now / 1000 - 1801 }, 0, now)).toBe(false);
    expect(checkedRecently({}, now - 1000, now)).toBe(true);
    expect(checkedRecently({}, 0, now)).toBe(false);
    expect(lastUpdateCheckSecs({ last_update_check_time: 5 }, 9000)).toBe(9);
  });
});
