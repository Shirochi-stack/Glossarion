import { describe, expect, it } from "vitest";
import { qaAutoSearchOutput, qaScanInputs, qaScanReady } from "./scanTarget";

describe("QA Auto-search Output", () => {
  it("defaults on and reads booleans and strings", () => {
    expect(qaAutoSearchOutput({})).toBe(true);
    expect(qaAutoSearchOutput({ qa_auto_search_output: false })).toBe(false);
    expect(qaAutoSearchOutput({ qa_auto_search_output: "false" })).toBe(false);
    expect(qaAutoSearchOutput({ qa_auto_search_output: true })).toBe(true);
  });

  it("scans the active book when on and the picked folder when off", () => {
    expect(qaScanInputs(true, "C:/out/Book")).toBeUndefined();
    expect(qaScanInputs(false, "C:/out/Book")).toEqual(["C:/out/Book"]);
    expect(qaScanReady(true, "C:/books/a.epub", "")).toBe(true);
    expect(qaScanReady(false, "C:/books/a.epub", "")).toBe(false);
    expect(qaScanReady(false, "", "C:/out/Book")).toBe(true);
  });
});
