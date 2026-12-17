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
