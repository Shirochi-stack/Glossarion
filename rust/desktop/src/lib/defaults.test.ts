import { describe, expect, it } from "vitest";
import { configModel, DEFAULT_MODEL, postQaScanEnabled } from "./defaults";
import { formatDelayRange } from "../features/translate/TranslateWorkspace";

describe("PySide6 defaults", () => {
  it("uses PySide6's model when none is saved", () => {
    expect(DEFAULT_MODEL).toBe("authgpt/gpt-6-luna");
    expect(configModel({})).toBe("authgpt/gpt-6-luna");
    expect(configModel({ model: "  " })).toBe("authgpt/gpt-6-luna");
    expect(configModel({ model: "gemini-2.5-pro" })).toBe("gemini-2.5-pro");
  });

  it("runs the post-translation scan by default", () => {
    expect(postQaScanEnabled({})).toBe(true);
    expect(postQaScanEnabled({ scan_phase_enabled: false })).toBe(false);
    expect(postQaScanEnabled({ post_qa_scan: false, scan_phase_enabled: true })).toBe(false);
  });

  it("shows a new user's API delay as 3-7, a saved delay as stored", () => {
    expect(formatDelayRange(undefined, undefined)).toBe("3-7");
    expect(formatDelayRange(undefined, 9)).toBe("3-9");
    expect(formatDelayRange(5, undefined)).toBe("5");
    expect(formatDelayRange(5, "")).toBe("5");
    expect(formatDelayRange(2, 4)).toBe("2-4");
  });
});
