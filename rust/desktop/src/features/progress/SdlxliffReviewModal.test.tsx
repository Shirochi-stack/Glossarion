import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Api, SdlxliffPieceDetail, SdlxliffPieceSummary } from "../../lib/api";
import { htmlCounterLabel } from "../../lib/reviewHtmlCounter";
import { SdlxliffReviewModal } from "./SdlxliffReviewModal";

const LEAKED =
  'Wait, em dash rule: no em dash unless genuine interruption. Better use comma. Let me redo: "Taking one day off, normal updates resume tomorrow!!!!" Actually I must output only the translated text. Let me give the final version with comma.';

/** Chapter 386 "请假条" as the engine reviews it: h2 and p pair with their source units, the leaked
 * reasoning sits outside any tag, and the model's repeat of the h2 + p are output-only rows. */
const SUMMARY: SdlxliffPieceSummary = {
  index: 0,
  label: "386 请假条",
  header: "386 请假条",
  output_name: "response_386.html",
  progress_key: "386",
  status_color: "red",
  red_count: 3,
  yellow_count: 0,
  purple_count: 0,
  source_count: 2,
  target_count: 5,
  sidebar_label: "[001] Ch.386 | 2 -> 5",
  completed: true,
} as SdlxliffPieceSummary;

const OTHER: SdlxliffPieceSummary = {
  ...SUMMARY,
  index: 1,
  label: "387 第三百八十七章",
  header: "387 第三百八十七章",
  progress_key: "387",
  status_color: "green",
  red_count: 0,
  source_count: 12,
  target_count: 12,
  sidebar_label: "[002] Ch.387 | 12 -> 12",
} as SdlxliffPieceSummary;

function row(
  row_index: number,
  source_tag_label: string,
  target_tag_label: string,
  source: string,
  target: string,
  status: string,
  reason: string,
  issues: { id: string; category: string; label: string; token: string; expected: string }[] = [],
) {
  return {
    row_index,
    tag_label: `¶${row_index + 1}`,
    source_tag_label,
    target_tag_label,
    untagged: target_tag_label.startsWith("text"),
    source,
    target,
    target_original: target,
    status,
    reason,
    issues,
    mt_preview: "",
    mt_error: "",
  };
}

const PIECE: SdlxliffPieceDetail = {
  ...SUMMARY,
  output_path: "C:/out/response_386.html",
  notepad_html: "",
  notepad_text: `Leave Note\n\nTaking one day off — normal updates resume tomorrow!!!!\n\n${LEAKED}\n\nLeave Note\n\nTaking one day off, normal updates resume tomorrow!!!!`,
  rows: [
    row(0, "h2", "h2", "请假条", "Leave Note", "green", ""),
    row(1, "p", "p", "请假一天，明天恢复正常更新！！！！", "Taking one day off — normal updates resume tomorrow!!!!", "green", ""),
    row(2, "", "text", "", LEAKED, "red", "untagged text", [
      { id: "untagged-1", category: "untagged_text", label: "untagged text", token: "", expected: "" },
    ]),
    row(3, "", "h2(2)", "", "Leave Note", "red", "repeated output: ¶1; multiple_headers_2_found", [
      { id: "repeat-2", category: "repeated_output", label: "repeated output", token: "¶1", expected: "" },
      { id: "file-3", category: "headers", label: "multiple_headers_2_found", token: "", expected: "" },
    ]),
    row(4, "", "p(2)", "", "Taking one day off, normal updates resume tomorrow!!!!", "red", "repeated output: ¶2", [
      { id: "repeat-4", category: "repeated_output", label: "repeated output", token: "¶2", expected: "" },
    ]),
  ],
} as SdlxliffPieceDetail;

function fakeApi() {
  return {
    sdlxliffOpen: vi.fn(async () => ({ status: "ok", pieces: [SUMMARY, OTHER], active_index: 0, piece: PIECE })),
    sdlxliffPiece: vi.fn(async () => ({ status: "ok", piece: PIECE })),
    sdlxliffMtSettings: vi.fn(),
  } as unknown as Api;
}

afterEach(cleanup);

async function openIn(mode: "Cards" | "Compact" | "Notepad") {
  render(<SdlxliffReviewModal api={fakeApi()} folder="C:/out" onClose={() => {}} />);
  fireEvent.click(await screen.findByRole("tab", { name: mode }));
}

describe("htmlCounterLabel", () => {
  it("words the counter like PySide6's _tag_label_text", () => {
    expect(htmlCounterLabel({ source_tag_label: "p(3)", target_tag_label: "p(3)" })).toBe("p(3)");
    expect(htmlCounterLabel({ source_tag_label: "p", target_tag_label: "h2(2)" })).toBe("p -> h2(2)");
    expect(htmlCounterLabel({ source_tag_label: "p(4)", target_tag_label: "" })).toBe("Empty p(4)");
    expect(htmlCounterLabel({ source_tag_label: "", target_tag_label: "p(5)" })).toBe("Added p(5)");
    expect(htmlCounterLabel({ source_tag_label: "", target_tag_label: "text(2)", untagged: true })).toBe("text(2)");
    expect(htmlCounterLabel({})).toBe("-");
  });
});

describe("SdlxliffReviewModal untagged text and HTML counter", () => {
  for (const mode of ["Cards", "Compact"] as const) {
    it(`${mode}: shows the untagged text as its own entry, in order, with a counter per entry`, async () => {
      await openIn(mode);
      const boxes = (await screen.findAllByRole("textbox")).filter((el) => el.tagName === "TEXTAREA");
      expect(boxes.map((b) => (b as HTMLTextAreaElement).value)).toEqual(PIECE.rows.map((r) => r.target));
      expect(screen.getByText("untagged text")).toBeTruthy();
      expect(screen.getByText(/this output text sits outside any tag/)).toBeTruthy();
      const counters = screen.getAllByTestId("sdl-html-counter").map((el) => el.textContent);
      expect(counters).toEqual(["h2", "p", "text", "Added h2(2)", "Added p(2)"]);
    });
  }

  it("Notepad: lists the untagged text above the plain text and selects it", async () => {
    await openIn("Notepad");
    const notice = await screen.findByTestId("sdl-notepad-untagged");
    expect(within(notice).getByText("untagged text")).toBeTruthy();
    expect(within(notice).getByText("¶3 text")).toBeTruthy();
    const pad = screen.getAllByRole("textbox").find((el) => el.tagName === "TEXTAREA") as HTMLTextAreaElement;
    expect(pad.value).toContain(LEAKED);
    fireEvent.click(within(notice).getByText(LEAKED));
    expect(pad.value.slice(pad.selectionStart, pad.selectionEnd)).toBe(LEAKED);
  });
});

describe("SdlxliffReviewModal chapter list", () => {
  it("shows only PySide6's one-line [NNN] Ch.N | S -> T counter on every entry, in the entry's status colour", async () => {
    await openIn("Compact");
    const entries = await screen.findAllByTestId("sdl-chapter-entry");
    expect(entries.map((e) => within(e).getByTestId("sdl-chapter-counter").textContent)).toEqual([
      "[001] Ch.386 | 2 -> 5",
      "[002] Ch.387 | 12 -> 12",
    ]);
    // one line per entry, like PySide6: no title line under the counter
    expect(entries.map((e) => e.textContent)).toEqual(["[001] Ch.386 | 2 -> 5", "[002] Ch.387 | 12 -> 12"]);
    expect(within(entries[0]).queryByText("386 请假条")).toBeNull();
    expect(entries[0].className).toContain("text-rose-500");
  });

  it("flags the row holding the extra header, not the chapter's first row", async () => {
    await openIn("Compact");
    await screen.findAllByTestId("sdl-html-counter");
    const tags = screen.getAllByText("multiple_headers_2_found");
    expect(tags.length).toBeGreaterThan(0);
    // the tag is on the repeated h2 row (¶4), which is flagged, and not on ¶1
    const counters = screen.getAllByTestId("sdl-html-counter");
    const rowOf = (el: Element) => el.closest("[data-row-index]")!;
    expect(tags.every((tag) => rowOf(tag).contains(counters[3]))).toBe(true);
    expect(rowOf(counters[0]).textContent).not.toContain("multiple_headers");
    expect(rowOf(counters[3]).textContent).toContain("repeated output");
    expect(screen.getByText(/Flagged/).parentElement!.textContent).toContain("3");
  });
});
