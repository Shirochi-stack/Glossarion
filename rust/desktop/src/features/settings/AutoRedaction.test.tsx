import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Api } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { AutoRedactionButton, addLines, addedMessage, blockLines, markStyle, mergeWordLines, readingRanges, redactedParts, redactionPattern, storedWords, wordFileLines } from "./AutoRedaction";

function mount(config: Record<string, unknown>) {
  const api = { patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })) };
  useSettings.setState({ api: api as unknown as Api, config, saveStatus: "idle" });
  render(<AutoRedactionButton />);
  return api;
}

afterEach(cleanup);

describe("Auto Redaction management", () => {
  it("is off by default", () => {
    mount({});
    expect(screen.getByRole("button", { name: /Auto Redaction management \(Disabled\)/ })).toBeTruthy();
  });

  it("adds, edits and deletes words, and stores nothing before Save", async () => {
    const api = mount({ auto_redaction_words: ["Seoul", "John Smith"] });
    fireEvent.click(screen.getByRole("button", { name: /Auto Redaction management/ }));
    const add = (text: string) => {
      fireEvent.change(screen.getByLabelText("New word or phrase"), { target: { value: text } });
      fireEvent.click(screen.getByRole("button", { name: "Add Word" }));
    };
    add("  김철수 ");
    add("SEOUL");
    expect(screen.getByRole("status").textContent).toContain("already listed");
    fireEvent.click(screen.getByLabelText("Edit the word John Smith"));
    const edit = screen.getByLabelText("Edit John Smith");
    fireEvent.change(edit, { target: { value: "Jane Smith" } });
    fireEvent.keyDown(edit, { key: "Enter" });
    fireEvent.click(screen.getByLabelText("Select Seoul"));
    fireEvent.click(screen.getByRole("button", { name: "Delete Selected" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    fireEvent.click(screen.getByRole("switch", { name: "Enable Auto Redaction" }));
    expect(useSettings.getState().config.auto_redaction_words).toEqual(["Seoul", "John Smith"]);
    fireEvent.click(screen.getByRole("button", { name: /Save/ }));
    await waitFor(() => expect(api.patch).toHaveBeenCalled());
    expect(useSettings.getState().config).toMatchObject({ auto_redaction_words: ["김철수", "Jane Smith"], auto_redaction_enabled: true });
  });

  it("loads a text file, one word or phrase per line", async () => {
    mount({ auto_redaction_words: ["a"] });
    fireEvent.click(screen.getByRole("button", { name: /Auto Redaction management/ }));
    const file = new File(["A\r\n#tag\r\n\r\ntwo  words\r\n"], "words.txt", { type: "text/plain" });
    file.arrayBuffer = async () => new TextEncoder().encode("A\r\n#tag\r\n\r\ntwo  words\r\n").buffer as ArrayBuffer;
    fireEvent.change(screen.getByLabelText("Word list file"), { target: { files: [file] } });
    expect(await screen.findByText("two words")).toBeTruthy();
    expect(screen.getByText("#tag")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toContain("Loaded 2 new, 1 skipped");
  });

  it("adds whole lines of a book from the reader", () => {
    expect(addLines(["Seoul"], ["  김철수가  말했다. ", "seoul", ""])).toEqual({ words: ["김철수가 말했다.", "Seoul"], added: 1 });
    expect(addedMessage(["가 나"], 1, true)).toBe("Added to auto redaction: 가 나");
    expect(addedMessage(["가 나"], 1, false)).toContain("(Auto Redaction is off in Settings)");
    expect(addedMessage(["가 나"], 0, true)).toBe("Already in the redaction list: 가 나");
    expect(addedMessage(["a", "b"], 2, true)).toBe("Added 2 lines to auto redaction");
    const p = document.createElement("p");
    p.innerHTML = "<ruby>漢字<rt>かんじ</rt></ruby>を<b>読む</b><br/>둘째 줄";
    expect(blockLines(p)).toEqual([{ text: "漢字を読む", end: 8 }, { text: "둘째 줄", end: 12 }]);
  });

  it("finds the words a reader marks, in the inverse of the page's colour", () => {
    expect(markStyle("#1e1e1e")).toEqual({ backgroundColor: "#e1e1e1", color: "#1e1e1e" });
    expect(markStyle("#f4ecd8").backgroundColor).toBe("#0b1327");
    expect(markStyle("#808080").backgroundColor).toBe("#000000"); // its own inverse would not show
    const words = { auto_redaction_words: ["Ann", "Ann Lee", "이서연", "漢字を読む", "A+B (x)"] };
    expect(redactionPattern(words)).toBeNull(); // off: the words are sent, nothing is marked
    const pattern = redactionPattern({ ...words, auto_redaction_enabled: true });
    const hidden = (text: string, readings?: [number, number][]) => {
      const parts = redactedParts(text, pattern, readings);
      expect(parts.map((p) => p.text).join("")).toBe(text);
      return parts.filter((p) => p.hidden).map((p) => p.text);
    };
    expect(hidden("ann  lee met Annual Ann. 이서연은 A+B (x)")).toEqual(["ann  lee", "Ann", "이서연", "A+B (x)"]);
    const p = document.createElement("p");
    p.innerHTML = "<ruby>漢字<rt>かんじ</rt></ruby>を<b>読む</b>。";
    expect(readingRanges(p)).toEqual([[2, 5]]);
    expect(hidden(p.textContent ?? "", readingRanges(p))).toEqual(["漢字かんじを読む"]);
  });

  it("reads lists the way the engine does", () => {
    expect(storedWords(["Ann", "ann", " ", 3, "B  C"])).toEqual(["Ann", "B C"]);
    expect(storedWords(null)).toEqual([]);
    expect(mergeWordLines(["x"], ["X", "y"])).toEqual({ words: ["x", "y"], added: 1, skipped: 1 });
    expect(wordFileLines(new Uint8Array([0xff, 0xfe, 0x41, 0, 0x0a, 0, 0x42, 0]))).toEqual(["A", "B"]);
  });
});
