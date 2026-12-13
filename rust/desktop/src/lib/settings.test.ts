import { describe, expect, it } from "vitest";
import { filterSettings, getPath, groupSettings, relativeTime, setPath, type FlatSetting } from "./settings";

const mk = (key: string, label: string, extra: Partial<FlatSetting> = {}): FlatSetting => ({
  key, label, tooltip: "", type: "bool", default: false, choices: null, min: null, max: null,
  category: "models", subtab: "Reasoning", section: "", group: "", hidden: false, readonly: "", secret: false,
  categoryTitle: "Models & Thinking", ...extra,
});

describe("settings helpers", () => {
  it("reads and writes nested dotted paths immutably", () => {
    const base = { qa: { a: 1 } };
    const next = setPath(base, "qa.b.c", 2);
    expect(getPath(next, "qa.b.c")).toBe(2);
    expect(getPath(next, "qa.a")).toBe(1);
    expect(base).toEqual({ qa: { a: 1 } });
    expect(getPath({}, "x.y")).toBeUndefined();
  });

  it("reads and updates flat SQLite dotted keys without losing them on reload", () => {
    const flatFromDb = { "qa_scanner_settings.foreign_char_threshold": 5 };
    expect(getPath(flatFromDb, "qa_scanner_settings.foreign_char_threshold")).toBe(5);
    const updated = setPath(flatFromDb, "qa_scanner_settings.foreign_char_threshold", 9);
    expect(getPath(updated, "qa_scanner_settings.foreign_char_threshold")).toBe(9);
    expect(updated["qa_scanner_settings.foreign_char_threshold"]).toBe(9);
    expect((updated.qa_scanner_settings as Record<string, unknown>).foreign_char_threshold).toBe(9);
  });

  it("ranks label matches above tooltip matches and requires every word", () => {
    const all = [
      mk("a", "Gemini thinking budget"),
      mk("b", "Other", { tooltip: "controls thinking" }),
      mk("c", "Unrelated"),
    ];
    expect(filterSettings(all, "thinking").map((s) => s.key)).toEqual(["a", "b"]);
    expect(filterSettings(all, "thinking budget").map((s) => s.key)).toEqual(["a"]);
    expect(filterSettings(all, "   ")).toEqual([]);
  });

  it("finds settings by raw key with underscores", () => {
    expect(filterSettings([mk("logit_bias_enabled", "Enable it")], "logit bias")).toHaveLength(1);
  });

  it("formats relative times", () => {
    const now = 1_000_000_000_000;
    expect(relativeTime(now / 1000 - 5, now)).toBe("just now");
    expect(relativeTime(now / 1000 - 125, now)).toBe("2m ago");
    expect(relativeTime(now / 1000 - 7300, now)).toBe("2h ago");
    expect(relativeTime(null)).toBe("never");
  });

  it("groups by desktop group box with ungrouped last", () => {
    const g = groupSettings([mk("a", "A", { group: "" }), mk("b", "B", { group: "Box" })]);
    expect(g.map((x) => x.title)).toEqual(["Box", "Other"]);
  });
});
