import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, ProgressChapter, ProgressView } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { ProgressWorkspace, isQaFailedNotIgnored, isQaIgnored } from "./ProgressWorkspace";

function chapter(key: string, status: string, extra: Partial<ProgressChapter> = {}): ProgressChapter {
  return {
    key,
    title: `Chapter ${key}`,
    status,
    qa_failed: status === "qa_failed",
    qa_issues: status === "qa_failed" ? [`raw_foreign_text_${key}`] : [],
    model: "gpt-test",
    chunks: 1,
    output_file: `chapter_000${key}.html`,
    ...extra,
  };
}

function view(ignored: string[]): ProgressView {
  const chapters = [
    chapter("1", "qa_failed", { qa_ignored: ignored.includes("1") }),
    chapter("2", "qa_failed", { qa_ignored: ignored.includes("2") }),
    chapter("3", "completed"),
  ];
  const ignoredCount = chapters.filter(isQaIgnored).length;
  return {
    folder: "/tmp/out",
    summary: {
      total: 3,
      completed: 1 + ignoredCount,
      failed: 0,
      in_progress: 0,
      pending: 0,
      qa_failed: 2 - ignoredCount,
      qa_ignored: ignoredCount,
      refined: 0,
      glossary_extracted: 0,
    },
    chapters,
  };
}

describe("Progress Manager: ignore QA failure", () => {
  beforeEach(() => {
    useSettings.setState({ config: {}, state: {} });
  });

  it("classifies ignored rows only while they are QA failed", () => {
    expect(isQaIgnored(chapter("1", "qa_failed", { qa_ignored: true }))).toBe(true);
    // A stale flag on a completed row is not an ignored QA failure.
    expect(isQaIgnored(chapter("1", "completed", { qa_ignored: true }))).toBe(false);
    expect(isQaFailedNotIgnored(chapter("1", "qa_failed", { qa_ignored: true }))).toBe(false);
    expect(isQaFailedNotIgnored(chapter("1", "qa_failed"))).toBe(true);
  });

  it("shows ignored rows pink with their QA message and ignores / unignores only qualifying rows", async () => {
    let current = view(["1"]);
    const progress = vi.fn(async () => current);
    const setProgressQaIgnored = vi.fn(async (_folder: string, keys: string[], ignored: boolean) => {
      current = view(ignored ? ["1", ...keys] : []);
      return { folder: "/tmp/out", ignored, changed: keys.length };
    });
    const api = { progress, setProgressQaIgnored } as unknown as Api;
    useWorkspace.setState({
      api,
      books: [{ path: "/tmp/book.epub", source_path: "/tmp/book.epub", output_folder: "/tmp/out" }] as never,
      progressBookPath: "/tmp/book.epub",
      activeBookPath: "/tmp/book.epub",
    });

    const { container, unmount } = render(<ProgressWorkspace />);
    // the EPUB Studio opens at the row's chapter, also one that failed
    fireEvent.click(await screen.findByRole("button", { name: "Open Chapter 2 in EPUB Studio" }));
    expect(useWorkspace.getState()).toMatchObject({ workspace: "epub", epubBookPath: "/tmp/out", epubChapterKey: "2" });
    await waitFor(() => expect(screen.getByText("Chapter 1")).toBeTruthy());

    // Ignored row: pink "QA failed (ignored)" with the QA message kept in the notes and tooltip
    const badge = screen.getByText("QA failed (ignored)");
    expect(badge.closest("span")?.getAttribute("title")).toContain("raw_foreign_text_1");
    expect(screen.getByText("raw_foreign_text_1")).toBeTruthy();
    expect(container.querySelectorAll('[data-qa-ignored="true"]').length).toBe(1);
    // The other QA-failed row stays a plain QA failure
    expect(screen.getByText("QA Failed")).toBeTruthy();
    expect(screen.getByText(/1 flagged · 1 QA ignored/)).toBeTruthy();
    expect(screen.getByRole("tab", { name: "QA ignored (1)" })).toBeTruthy();

    // Nothing selected: both actions are hidden
    const ignoreBtn = () => screen.getByRole("button", { name: /Ignore QA failure/ }) as HTMLButtonElement;
    const unignoreBtn = () => screen.getByRole("button", { name: /Unignore/ }) as HTMLButtonElement;
    expect(screen.queryByRole("button", { name: /Ignore QA failure/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /Unignore/ })).toBeNull();

    // Multi-selection of an ignored, a QA-failed and a completed row
    fireEvent.click(screen.getByText("Chapter 1"));
    fireEvent.click(screen.getByText("Chapter 2"));
    fireEvent.click(screen.getByText("Chapter 3"));
    expect(ignoreBtn().textContent).toContain("(1)");
    expect(unignoreBtn().textContent).toContain("(1)");

    fireEvent.click(ignoreBtn());
    await waitFor(() => expect(setProgressQaIgnored).toHaveBeenCalledWith("/tmp/out", ["2"], true));
    await waitFor(() => expect(container.querySelectorAll('[data-qa-ignored="true"]').length).toBe(2));
    expect(screen.queryByRole("button", { name: /Ignore QA failure/ })).toBeNull();
    expect(unignoreBtn().textContent).toContain("(2)");

    fireEvent.click(unignoreBtn());
    await waitFor(() => expect(setProgressQaIgnored).toHaveBeenLastCalledWith("/tmp/out", ["1", "2"], false));
    await waitFor(() => expect(container.querySelectorAll('[data-qa-ignored="true"]').length).toBe(0));
    expect(screen.getAllByText("QA Failed").length).toBe(2);
    unmount();
  });
});

describe("Progress Manager: an RPG Maker game", () => {
  beforeEach(() => {
    useSettings.setState({ config: {}, state: {} });
  });

  const chunk = (number: number, status: string) => ({
    key: `Map001.json::chunk_${number}`,
    number,
    total: 3,
    status,
    model: status === "completed" ? "gpt-test" : "",
  });
  const file = (key: string, status: string, extra: Partial<ProgressChapter> = {}) =>
    chapter(key, status, { title: key, output_file: key, ...extra });

  it("lists the data files with their chunk rows and retranslates the selected ones", async () => {
    const game: ProgressView = {
      folder: "/games/one/translated_data",
      game: true,
      summary: { total: 2, completed: 1, failed: 1, in_progress: 0, pending: 0, qa_failed: 0 },
      chapters: [
        file("js/plugins.js", "completed"),
        file("Map001.json", "failed", {
          chunks: 3,
          chunk_rows: [chunk(1, "completed"), chunk(2, "in_progress"), chunk(3, "failed")],
        }),
      ],
    };
    const resetProgress = vi.fn(async () => game);
    const getProgressFile = vi.fn(async () => ({ content: "var $plugins = [];", segments: [] }));
    useWorkspace.setState({
      api: { progress: vi.fn(async () => game), resetProgress, getProgressFile } as unknown as Api,
      books: [
        { path: "/games/one/Game.exe", source_path: "/games/one/Game.exe", output_folder: "/games/one/translated_data" },
      ] as never,
      progressBookPath: "/games/one/Game.exe",
      activeBookPath: "/games/one/Game.exe",
    });

    const { unmount } = render(<ProgressWorkspace />);
    await waitFor(() => expect(screen.getAllByText("Map001.json").length).toBeGreaterThan(0));
    expect(screen.getByText("1 / 2 game files completed (50%) · 1 failed")).toBeTruthy();
    const row = (n: number) => screen.getByText(`Chunk ${n}/3`).closest("label")!.parentElement!;
    expect(row(1).textContent).toContain("Done");
    expect(row(2).textContent).toContain("In Progress");
    expect(row(3).textContent).toContain("Failed");
    // what works on a book's HTML output is not offered
    for (const name of [/Refine Selected/, /SDLXLIFF/, /Find & Replace/]) {
      expect(screen.queryByRole("button", { name })).toBeNull();
    }

    fireEvent.click(row(3));
    fireEvent.click(screen.getByLabelText("Chunk 1/3"));
    fireEvent.click(screen.getByLabelText("Chunk 1/3"));
    fireEvent.click(screen.getByRole("button", { name: "Retranslate Selected (1)" }));
    await waitFor(() =>
      expect(resetProgress).toHaveBeenCalledWith("/games/one/translated_data", ["Map001.json::chunk_3"], true),
    );
    // a game file opens as it is, js/plugins.js too: it has no pages to review
    fireEvent.click(screen.getAllByTitle("Open the translated file")[0]);
    await waitFor(() => expect(getProgressFile).toHaveBeenCalledWith("/games/one/translated_data", "js/plugins.js"));
    unmount();
  });
});
