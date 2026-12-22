import { describe, expect, it } from "vitest";
import cases from "../../../../tests/fixtures/subtitle_style_cases.json";
import { applies, editorValues, styleSummary, withValues, type StyleValues } from "./subtitleStyle";

describe("subtitle style", () => {
  it("shows and writes a style line like the Python apps", () => {
    expect(cases.editor.length).toBeGreaterThan(3);
    for (const row of cases.editor) {
      expect(editorValues(row.line)).toEqual(row.values);
      const line = withValues(row.line, row.change as Partial<StyleValues>);
      expect(line).toBe(row.result);
      expect(styleSummary("custom", line)).toBe(row.summary);
      expect(styleSummary("keep", line)).toBe("the subtitles' own look");
    }
  });

  it("knows what each format keeps", () => {
    expect(applies("size", "ass") && applies("size", "same") && !applies("size", "vtt")).toBe(true);
    expect(applies("box", "vtt") && !applies("box", "srt") && applies("color", "srt")).toBe(true);
  });
});
