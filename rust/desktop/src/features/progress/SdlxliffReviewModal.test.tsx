import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Api, SdlxliffPieceDetail, SdlxliffPieceSummary } from "../../lib/api";
import { htmlCounterLabel } from "../../lib/reviewHtmlCounter";
import { SdlxliffReviewModal } from "./SdlxliffReviewModal";

const LEAKED =
  'Wait, em dash rule: no em dash unless genuine interruption. Better use comma. Let me redo: "Taking one day off, normal updates resume tomorrow!!!!" Actually I must output only the translated text. Let me give the final version with comma.';

/** Chapter 386 "请假条" as the engine reviews it: the leaked reasoning sits outside any tag. */
const SUMMARY: SdlxliffPieceSummary = {
  index: 0,
  label: "386 请假条",
  header: "386 请假条",
  output_name: "response_386.html",
  progress_key: "386",
  status_color: "red",
  red_count: 2,
  yellow_count: 0,
  purple_count: 0,
  source_count: 3,
  target_count: 3,
  completed: true,
} as SdlxliffPieceSummary;

const PIECE: SdlxliffPieceDetail = {
  ...SUMMARY,
  output_path: "C:/out/response_386.html",
  notepad_html: "",
  notepad_text: `Leave Note\nTaking one day off — normal updates resume tomorrow!!!!\n\n${LEAKED}\n\nLeave Note\nTaking one day off, normal updates resume tomorrow!!!!`,
  rows: [
    {
      row_index: 0,
      tag_label: "¶1",
      source_tag_label: "h2",
      target_tag_label: "h2",
      untagged: false,
      source: "请假条",
      target: "Leave Note\nTaking one day off — normal updates resume tomorrow!!!!",
      target_original: "Leave Note\nTaking one day off — normal updates resume tomorrow!!!!",
      status: "red",
      reason: "multiple_headers_2_found",
      issues: [{ id: "file-2", category: "headers", label: "multiple_headers_2_found", token: "", expected: "" }],
      mt_preview: "",
      mt_error: "",
    },
    {
      row_index: 1,
      tag_label: "¶2",
      source_tag_label: "",
      target_tag_label: "text",
      untagged: true,
      source: "",
      target: LEAKED,
      target_original: LEAKED,
      status: "red",
      reason: "untagged text",
      issues: [{ id: "untagged-1", category: "untagged_text", label: "untagged text", token: "", expected: "" }],
      mt_preview: "",
      mt_error: "",
    },
    {
      row_index: 2,
      tag_label: "¶3",
      source_tag_label: "p",
      target_tag_label: "h2(2)",
      untagged: false,
      source: "请假一天，明天恢复正常更新！！！！",
      target: "Leave Note\nTaking one day off, normal updates resume tomorrow!!!!",
      target_original: "Leave Note\nTaking one day off, normal updates resume tomorrow!!!!",
      status: "green",
      reason: "",
      issues: [],
      mt_preview: "",
      mt_error: "",
    },
  ],
} as SdlxliffPieceDetail;

function fakeApi() {
  return {
    sdlxliffOpen: vi.fn(async () => ({ status: "ok", pieces: [SUMMARY], active_index: 0, piece: PIECE })),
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
    expect(htmlCounterLabel({ source_tag_label: "p(4)", target_tag_label: "" })).toBe("Empty(4)");
    expect(htmlCounterLabel({ source_tag_label: "", target_tag_label: "p(5)" })).toBe("Added(5)");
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
      expect(counters).toEqual(["h2", "text", "p -> h2(2)"]);
    });
  }

  it("Notepad: lists the untagged text above the plain text and selects it", async () => {
    await openIn("Notepad");
    const notice = await screen.findByTestId("sdl-notepad-untagged");
    expect(within(notice).getByText("untagged text")).toBeTruthy();
    expect(within(notice).getByText("¶2 text")).toBeTruthy();
    const pad = screen.getAllByRole("textbox").find((el) => el.tagName === "TEXTAREA") as HTMLTextAreaElement;
    expect(pad.value).toContain(LEAKED);
    fireEvent.click(within(notice).getByText(LEAKED));
    expect(pad.value.slice(pad.selectionStart, pad.selectionEnd)).toBe(LEAKED);
  });
});
