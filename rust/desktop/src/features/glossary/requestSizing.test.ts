import { describe, expect, it } from "vitest";
import { glossaryMaxOutputTokens, manualContextLimit } from "./requestSizing";

describe("glossary request sizing fields", () => {
  it("keeps -1 (the main output limit) as the glossary output default", () => {
    expect(glossaryMaxOutputTokens(undefined)).toBe(-1);
    expect(glossaryMaxOutputTokens("")).toBe(-1);
    expect(glossaryMaxOutputTokens("-1")).toBe(-1);
    expect(glossaryMaxOutputTokens(0)).toBe(-1);
    expect(glossaryMaxOutputTokens(-50)).toBe(-1);
    expect(glossaryMaxOutputTokens("8192")).toBe(8192);
  });

  it("stores the context limit as a count of exchanges", () => {
    expect(manualContextLimit(undefined)).toBe(5);
    expect(manualContextLimit("")).toBe(5);
    expect(manualContextLimit("0")).toBe(0);
    expect(manualContextLimit(3)).toBe(3);
    expect(manualContextLimit(-2)).toBe(0);
    expect(manualContextLimit("12000")).toBe(12000);
  });
});
