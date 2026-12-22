import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Api, GlossaryNameReview, NerStatus } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";
import {
  DIALOG_HINT,
  GlossaryNamesDialog,
  NerInstallPrompt,
  NerStatusLine,
  REVIEW_INTRO,
  STOPPED_EARLY,
  STOPPED_NO_MATCH,
  nerInstallMessage,
  useNerStatus,
} from "./GlossaryNameCheck";

const MB = 1024 * 1024;

export function nerStatusFixture(state: NerStatus["state"], running = false, done = 0): NerStatus {
  const texts: Record<NerStatus["state"], string> = {
    ready: "NER installed",
    no_model: "NER model not installed",
    no_runtime: "NER not installed: ONNX Runtime missing",
    unsupported: "NER not available in this build",
  };
  const runtime = state === "ready" || state === "no_model";
  const model = state === "ready";
  const items = [
    { id: "onnxruntime", name: "ONNX Runtime 1.22.0", description: "", installed: runtime, download_bytes: runtime ? 0 : 12 * MB },
    { id: "ner_model", name: "Named-entity model (NER)", description: "", installed: model, download_bytes: model ? 0 : 104 * MB },
  ];
  return {
    state,
    text: texts[state],
    items,
    download_bytes: items.reduce((n, i) => n + i.download_bytes, 0),
    progress: { running, item: "", phase: "", done_bytes: done, total_bytes: running ? 116 * MB : 0, error: null, cancelled: false },
  };
}

export const reviewFixture: GlossaryNameReview = {
  book_id: "b1",
  folder: "/books/out",
  mode: "review",
  problem: "",
  report: "/books/out/glossary_name_check/report.html",
  stopped: false,
  files: [
    {
      file: "response_001.html",
      findings: [
        {
          raw: "발터 아르겐트", expected: "Valter Argent", variants: ["Walter Argent"], occurrences: 3,
          entry_type: "character", origin: "Book glossary", kind: "variant", fixable: true, status: "to review",
          snippets: [["…the gate opened and ", "Walter Argent", " drew the blade…"]],
        },
        {
          raw: "검성", expected: "Sword Saint", variants: ["Sword Sant"], occurrences: 1,
          entry_type: "term", origin: "Book glossary", kind: "variant", fixable: false, status: "to review",
          snippets: [["They called him the ", "Sword Sant", "."]],
        },
      ],
    },
    {
      file: "translated_headers.txt",
      findings: [
        {
          raw: "린", expected: "Rin", variants: ["Lin"], occurrences: 1, entry_type: "character", origin: "Book glossary",
          kind: "variant", fixable: true, status: "fixed", snippets: [["Chapter 3: ", "Lin", "'s Oath"]],
        },
      ],
    },
  ],
};

function Line() {
  const ner = useNerStatus();
  return <NerStatusLine ner={ner} />;
}

function Prompt({ on }: { on: boolean }) {
  const ner = useNerStatus();
  return <NerInstallPrompt ner={ner} on={on} />;
}

describe("Glossary Name Check NER", () => {
  it("lists what NER needs, never PyTorch", () => {
    expect(nerInstallMessage(nerStatusFixture("no_runtime"))).toBe(
      "The glossary name check finds names with a named-entity model (NER). It needs: ONNX Runtime 1.22.0 (12 MB), Named-entity model (NER) (104 MB). PyTorch is not needed.",
    );
  });

  it("shows Install while NER is missing and the progress with Cancel while it installs", async () => {
    let st = nerStatusFixture("no_runtime");
    const installNer = vi.fn(async () => (st = nerStatusFixture("no_runtime", true, 46 * MB)));
    const cancelNer = vi.fn(async () => (st = nerStatusFixture("no_runtime")));
    const api = { nerStatus: vi.fn(async () => st), installNer, cancelNer } as unknown as Api;
    useWorkspace.setState({ api });
    render(<Line />);
    await waitFor(() => expect(screen.getByText("NER not installed: ONNX Runtime missing")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /Install/ }));
    await waitFor(() => expect(screen.getByText("Installing NER… 39%")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(cancelNer).toHaveBeenCalled());
  });

  it("has no Install where NER cannot run, and says when it is installed", async () => {
    let st = nerStatusFixture("unsupported");
    useWorkspace.setState({ api: { nerStatus: vi.fn(async () => st) } as unknown as Api });
    const { unmount } = render(<Line />);
    await waitFor(() => expect(screen.getByText("NER not available in this build")).toBeTruthy());
    expect(screen.queryByRole("button", { name: /Install/ })).toBeNull();
    unmount();
    st = nerStatusFixture("ready");
    render(<Line />);
    await waitFor(() => expect(screen.getByText("NER installed")).toBeTruthy());
    expect(screen.queryByRole("button", { name: /Install/ })).toBeNull();
  });

  it("asks to install when a toggle is turned on while NER is missing", async () => {
    const installNer = vi.fn(async () => nerStatusFixture("no_model", true));
    useWorkspace.setState({ api: { nerStatus: vi.fn(async () => nerStatusFixture("no_model")), installNer } as unknown as Api });
    const { rerender } = render(<Prompt on={false} />);
    expect(screen.queryByText("Install NER?")).toBeNull();
    rerender(<Prompt on />);
    await waitFor(() => expect(screen.getByText("Install NER?")).toBeTruthy());
    expect(screen.getByText(/It needs: Named-entity model \(NER\) \(104 MB\)\. PyTorch is not needed\./)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Install" }));
    await waitFor(() => expect(installNer).toHaveBeenCalled());
    expect(screen.queryByText("Install NER?")).toBeNull();
  });

  it("Not now closes the prompt and installs nothing", async () => {
    const installNer = vi.fn();
    useWorkspace.setState({ api: { nerStatus: vi.fn(async () => nerStatusFixture("no_runtime")), installNer } as unknown as Api });
    const { rerender } = render(<Prompt on={false} />);
    rerender(<Prompt on />);
    await waitFor(() => expect(screen.getByText("Install NER?")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Not now" }));
    expect(screen.queryByText("Install NER?")).toBeNull();
    expect(installNer).not.toHaveBeenCalled();
  });
});

describe("Check glossary names in existing output", () => {
  it("runs the check as a job, lists the names and applies the checked ones", async () => {
    const submitJob = vi.fn(async () => ({ id: "j1", kind: "glossary_names", state: "running", progress: { completed: 0, total: 2 } }));
    let jobState = "running";
    const jobs = vi.fn(async () => ({
      current: null,
      queue: [],
      history: [{ id: "j1", kind: "glossary_names", state: jobState, progress: { completed: 2, total: 2 } }],
    }));
    let review: GlossaryNameReview | null = null;
    const glossaryNameReview = vi.fn(async () => ({ review }));
    const applyGlossaryNames = vi.fn(async () => ({ changed: [{ file: "response_001.html", replaced: 3 }], report: "" }));
    const stopJob = vi.fn(async () => ({}));
    const glossaryNamePreview = vi.fn(async () => ({
      file: "response_001.html",
      translation: [["They called him the ", "Sword Sant", "."]],
      source: [],
    }));
    const api = { submitJob, jobs, glossaryNameReview, applyGlossaryNames, stopJob, glossaryNamePreview } as unknown as Api;
    useWorkspace.setState({
      api,
      books: [{ id: "b1", title: "The Book", name: "book.epub", path: "/books/book.epub", output_folder: "/books/out" }] as never,
      activeBookPath: "/books/book.epub",
    });
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      render(<GlossaryNamesDialog initialBookId={null} onClose={() => undefined} />);
      await waitFor(() => expect(screen.getByText(DIALOG_HINT)).toBeTruthy());
      expect(screen.getByRole("dialog", { name: "Check Glossary Names" })).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: "Check glossary names" }));
      await waitFor(() => expect(submitJob).toHaveBeenCalledWith("glossary_names", ["b1"]));
      expect(screen.getByRole("button", { name: /Stop/ })).toBeTruthy();
      review = reviewFixture;
      jobState = "done";
      await act(async () => { vi.advanceTimersByTime(800); });
      await waitFor(() => expect(screen.getByText("Walter Argent")).toBeTruthy());
      expect(screen.queryByText(STOPPED_EARLY)).toBeNull(); // the whole folder was checked
      // fixable rows to review start checked; the reviewed-fixed title row cannot be checked
      const walter = screen.getByLabelText("Fix Walter Argent in response_001.html") as HTMLInputElement;
      const sant = screen.getByLabelText("Fix Sword Sant in response_001.html") as HTMLInputElement;
      const lin = screen.getByLabelText("Fix Lin in translated_headers.txt") as HTMLInputElement;
      expect([walter.checked, sant.checked, lin.disabled]).toEqual([true, false, true]);
      // PySide6's words: the summary (names still to review) and Check all / Uncheck all
      expect(screen.getByText("2 name(s) in 1 file(s) differ from glossary.csv.")).toBeTruthy();
      expect(screen.getByText(REVIEW_INTRO)).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: "Check all" }));
      expect([walter.checked, sant.checked, lin.checked]).toEqual([true, true, false]);
      fireEvent.click(screen.getByRole("button", { name: "Uncheck all" }));
      expect([walter.checked, sant.checked]).toEqual([false, false]);
      expect((screen.getByRole("button", { name: "Apply checked" }) as HTMLButtonElement).disabled).toBe(true);
      fireEvent.click(walter);
      // Preview: the translation and the raw source chapter, the name highlighted
      fireEvent.click(screen.getByRole("button", { name: "Preview Sword Sant in response_001.html" }));
      await waitFor(() => expect(screen.getByLabelText("In the raw source chapter")).toBeTruthy());
      expect(glossaryNamePreview).toHaveBeenCalledWith("b1", expect.objectContaining({ file: "response_001.html", raw: "검성" }));
      expect(screen.getByLabelText("In the translation").textContent).toBe("In the translationThey called him the Sword Sant.");
      expect(screen.getByLabelText("In the raw source chapter").textContent).toBe("In the raw source chapterNo matching text found.");
      expect(screen.getByText("Sword Sant", { selector: "mark" })).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: "Apply checked" }));
      // asks first, like PySide6 and Flet
      expect(screen.getByText(/^Replace the checked names in 1 file\(s\)\?/)).toBeTruthy();
      expect(applyGlossaryNames).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole("button", { name: "Yes" }));
      await waitFor(() => expect(applyGlossaryNames).toHaveBeenCalled());
      const [book, items] = applyGlossaryNames.mock.calls[0] as unknown as [string, Array<{ file: string; variants: string[] }>];
      expect(book).toBe("b1");
      expect(items.map((i) => [i.file, i.variants[0]])).toEqual([["response_001.html", "Walter Argent"]]);
      await waitFor(() => expect(screen.getByText(/Replaced 3 name\(s\) in 1 file\(s\)\./)).toBeTruthy());
    } finally {
      vi.useRealTimers();
    }
  });

  it("says when the check was stopped early, with or without names found", async () => {
    // the words of PySide6 and Flet (glossary_name_check.py)
    expect(STOPPED_EARLY).toBe("The check was stopped early, so not everything in this folder was checked. Run it again for the full list.");
    expect(STOPPED_NO_MATCH).toBe("No names that differ from the glossary were found before the stop.");
    let review: GlossaryNameReview = { ...reviewFixture, stopped: true };
    useWorkspace.setState({ api: { glossaryNameReview: vi.fn(async () => ({ review })) } as unknown as Api, books: [], activeBookPath: "" });
    const { unmount } = render(<GlossaryNamesDialog initialBookId="b1" onClose={() => undefined} />);
    await waitFor(() => expect(screen.getByText(STOPPED_EARLY)).toBeTruthy());
    expect(screen.getByText("Walter Argent")).toBeTruthy(); // what was found can still be applied
    expect((screen.getByRole("button", { name: "Apply checked" }) as HTMLButtonElement).disabled).toBe(false);
    unmount();
    review = { ...reviewFixture, stopped: true, files: [] };
    render(<GlossaryNamesDialog initialBookId="b1" onClose={() => undefined} />);
    await waitFor(() => expect(screen.getByText(STOPPED_NO_MATCH)).toBeTruthy());
    expect(screen.getByText(STOPPED_EARLY)).toBeTruthy();
    expect(screen.queryByText(/Every glossary name in this folder matches/)).toBeNull();
  });

  it("says why nothing was checked", async () => {
    const NO_NER = "No names were checked: the named-entity model (NER) cannot run here (NER not available in this build).";
    const api = {
      glossaryNameReview: vi.fn(async () => ({ review: { ...reviewFixture, files: [], problem: NO_NER } })),
    } as unknown as Api;
    useWorkspace.setState({ api, books: [], activeBookPath: "" });
    render(<GlossaryNamesDialog initialBookId="b1" onClose={() => undefined} />);
    await waitFor(() => expect(screen.getByText(NO_NER)).toBeTruthy());
  });
});
