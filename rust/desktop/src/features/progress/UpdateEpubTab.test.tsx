import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  type Api,
  type BookCard,
  type ProgressView,
  type SourceUpdateComparison,
  type SourceUpdatePlan,
} from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { ProgressWorkspace } from "./ProgressWorkspace";
import { STATUS_COLOURS } from "./UpdateEpubTab";

const pickPaths = vi.fn(async (_opts: unknown): Promise<string[]> => ["C:/books/Novel 1-5.epub"]);
vi.mock("../../lib/platform", async (importOriginal) => {
  const mod = await importOriginal<typeof import("../../lib/platform")>();
  return { ...mod, pickPaths: (opts: unknown) => pickPaths(opts) };
});

const BOOK: BookCard = {
  id: "C:/books/Novel 1-3.epub",
  name: "Novel 1-3.epub",
  title: "Novel",
  path: "C:/books/Novel 1-3.epub",
  source_path: "C:/books/Novel 1-3.epub",
  output_folder: "C:/out/Novel 1-3",
  format: "epub",
  status: "translating",
  is_in_progress: false,
  total_chapters: 3,
  completed_chapters: 3,
  failed_chapters: 0,
  pending_chapters: 0,
  percent: 100,
  size: 1024,
  mtime: 1,
  target_lang: "EN",
  cover_url: null,
  accent: "#5B6AF0",
};

const PLAN: SourceUpdatePlan = {
  source_path: BOOK.source_path!,
  new_path: "C:/books/Novel 1-5.epub",
  output_dir: BOOK.output_folder,
  backup_path: "C:/books/Novel 1-3.epub.bak",
  old_chapters: 3,
  new_chapters: 4,
  kept: 2,
  new: 2,
  missing: 1,
  missing_files: ["c3.xhtml"],
  old_name: "Novel 1-3.epub",
  new_name: "Novel 1-5.epub",
  backup_name: "Novel 1-3.epub.bak",
  text: "Update the source EPUB of this book?",
};

const CURRENT_ONLY: SourceUpdateComparison = {
  source_path: BOOK.source_path!,
  new_path: "",
  output_dir: BOOK.output_folder,
  current: [
    { name: "c1.xhtml", status: "", counterpart: "", translation: "completed", position: 0 },
    { name: "c2.xhtml", status: "", counterpart: "", translation: "completed", position: 1 },
    { name: "c3.xhtml", status: "", counterpart: "", translation: "", position: 2 },
  ],
  after: [],
  plan: null,
  new: 0,
  overwritten: 0,
  deleted: 0,
  unchanged: 0,
  overwritten_translated: 0,
  counts_text: "",
  warning_text: "",
  confirm_text: "",
};

const COMPARED: SourceUpdateComparison = {
  ...CURRENT_ONLY,
  new_path: PLAN.new_path,
  current: [
    { name: "c1.xhtml", status: "unchanged", counterpart: "c1.xhtml", translation: "completed", position: 0 },
    { name: "c2.xhtml", status: "overwritten", counterpart: "c2.xhtml", translation: "completed", position: 1 },
    { name: "c3.xhtml", status: "deleted", counterpart: "", translation: "", position: 2 },
  ],
  after: [
    { name: "c1.xhtml", status: "unchanged", counterpart: "c1.xhtml", translation: "completed", position: 0 },
    { name: "c2.xhtml", status: "overwritten", counterpart: "c2.xhtml", translation: "completed", position: 1 },
    { name: "c4.xhtml", status: "new", counterpart: "", translation: "", position: 2 },
    { name: "c5.xhtml", status: "new", counterpart: "", translation: "", position: 3 },
  ],
  plan: PLAN,
  new: 2,
  overwritten: 1,
  deleted: 1,
  unchanged: 1,
  overwritten_translated: 1,
  counts_text: "2 new · 1 overwritten · 1 deleted · 1 unchanged",
  warning_text: "Warning: 1 current HTML file(s) will be overwritten with different content (1 translated).",
  confirm_text:
    "2 new · 1 overwritten · 1 deleted · 1 unchanged\nWarning: 1 current HTML file(s) will be overwritten with different content (1 translated).\n\nUpdate the source EPUB of this book?",
};

const VIEW: ProgressView = {
  folder: BOOK.output_folder,
  summary: { total: 0, completed: 0, failed: 0, in_progress: 0, pending: 0, qa_failed: 0, qa_ignored: 0, refined: 0, glossary_extracted: 0 },
  chapters: [],
};

function fakeApi(opts: { refuseCompare?: string; refusePlan?: string } = {}) {
  let release: (() => void) | null = null;
  const firstLoad = new Promise<void>((r) => (release = r));
  const compareSourceUpdate = vi.fn(async (_book: string, newPath?: string) => {
    if (!newPath) {
      if (compareSourceUpdate.mock.calls.length === 1) await firstLoad;
      return { ok: true, comparison: CURRENT_ONLY };
    }
    if (opts.refuseCompare) throw new ApiError(409, opts.refuseCompare);
    return { ok: true, comparison: COMPARED };
  });
  const applySourceUpdate = vi.fn(async (_book: string, _newPath: string) => ({
    ok: true,
    result: { plan: PLAN, backup_path: PLAN.backup_path, rows: { kept: 2, added: 2, removed: 1, chunks_cleared: 0 }, message: "Updated." },
    books: [{ ...BOOK, total_chapters: 4 }],
    library_dir: "C:/lib",
  }));
  const planSourceUpdate = vi.fn(async (_book: string, _newPath?: string) => {
    if (opts.refusePlan) throw new ApiError(409, opts.refusePlan);
    return { ok: true, plan: null };
  });
  const api = {
    progress: vi.fn(async () => VIEW),
    planSourceUpdate,
    compareSourceUpdate,
    applySourceUpdate,
  } as unknown as Api;
  return { api, compareSourceUpdate, applySourceUpdate, release: () => release?.() };
}

function setup(api: Api, book: BookCard = BOOK) {
  useSettings.setState({ config: {}, state: {} });
  useWorkspace.setState({
    api,
    books: [book],
    progressBookPath: book.path,
    activeBookPath: book.path,
    currentJob: null,
    progressVersion: 0,
  });
}

describe("Progress Manager: + Update EPUB tab (Rust desktop)", () => {
  beforeEach(() => pickPaths.mockClear());
  afterEach(() => cleanup());

  it("builds on first open behind the Halgakos loading bar, then shows the Current panel", async () => {
    const { api, compareSourceUpdate, release } = fakeApi();
    setup(api);
    render(<ProgressWorkspace />);
    const tab = screen.getByRole("tab", { name: "+ Update EPUB" });
    expect(tab.querySelector('img[src="/halgakos.png"]')).toBeTruthy();
    expect(compareSourceUpdate).not.toHaveBeenCalled();

    fireEvent.click(tab);
    const loading = await screen.findByTestId("update-epub-loading");
    expect(within(loading).getByRole("progressbar", { name: "Reading the EPUB files…" })).toBeTruthy();
    expect(loading.querySelector('img[src="/halgakos.png"]')).toBeTruthy();
    expect(compareSourceUpdate).toHaveBeenCalledWith(BOOK.id);

    await act(async () => release());
    const current = await screen.findByRole("region", { name: "Current" });
    expect(within(current).getByText("c1.xhtml")).toBeTruthy();
    expect(within(current).getAllByText("Done").length).toBe(2);
    expect(screen.queryByTestId("update-epub-loading")).toBeNull();
    expect((screen.getByRole("button", { name: "Update" }) as HTMLButtonElement).disabled).toBe(true);

    // Back to Translation and again: the tab is not rebuilt
    fireEvent.click(screen.getByRole("tab", { name: "📖 Translation" }));
    fireEvent.click(screen.getByRole("tab", { name: "+ Update EPUB" }));
    expect(compareSourceUpdate).toHaveBeenCalledTimes(1);
  });

  it("Pick new EPUB… fills both panels with green / orange / red rows, the counts and the warning; Update confirms once and applies", async () => {
    const { api, compareSourceUpdate, applySourceUpdate, release } = fakeApi();
    release();
    setup(api);
    const { container } = render(<ProgressWorkspace />);
    fireEvent.click(screen.getByRole("tab", { name: "+ Update EPUB" }));
    await screen.findByRole("region", { name: "Current" });

    fireEvent.click(screen.getByRole("button", { name: /Pick new EPUB…/ }));
    await waitFor(() => expect(compareSourceUpdate).toHaveBeenCalledWith(BOOK.id, "C:/books/Novel 1-5.epub"));
    expect(pickPaths).toHaveBeenCalledWith(
      expect.objectContaining({ defaultPath: "C:/books", filters: [{ name: "EPUB", extensions: ["epub"] }] }),
    );
    expect((await screen.findByTestId("update-epub-counts")).textContent).toBe("2 new · 1 overwritten · 1 deleted · 1 unchanged");
    expect(screen.getByRole("alert").textContent).toContain("(1 translated).");

    const after = screen.getByRole("region", { name: "After update" });
    expect(after.querySelectorAll('[data-status="new"]').length).toBe(2);
    const colour = (el: Element | null) => (el as HTMLElement | null)?.style.color;
    const rgb = (hex: string) => {
      const n = parseInt(hex.slice(1), 16);
      return `rgb(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255})`;
    };
    expect(colour(after.querySelector('[data-status="new"]'))).toBe(rgb(STATUS_COLOURS.new));
    expect(colour(container.querySelector('[data-status="overwritten"]'))).toBe(rgb(STATUS_COLOURS.overwritten));
    expect(colour(container.querySelector('[data-status="deleted"]'))).toBe(rgb(STATUS_COLOURS.deleted));
    expect(colour(container.querySelector('[data-status="unchanged"]'))).toBe("");

    fireEvent.click(screen.getByRole("button", { name: "Update" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog.textContent).toContain("2 new · 1 overwritten · 1 deleted · 1 unchanged");
    expect(dialog.textContent).toContain("Update the source EPUB of this book?");
    expect(applySourceUpdate).not.toHaveBeenCalled();
    await act(async () => {
      fireEvent.click(within(dialog).getByRole("button", { name: "Update" }));
    });
    await waitFor(() => expect(applySourceUpdate).toHaveBeenCalledWith(BOOK.id, PLAN.new_path));
    expect(useWorkspace.getState().progressVersion).toBeGreaterThan(0);
    // The tab reloads the Current panel of the updated book
    await waitFor(() => expect(compareSourceUpdate).toHaveBeenLastCalledWith(BOOK.id));
  });

  it("a refusal from the compare route is shown and the panels stay", async () => {
    const refuse = "A translation or glossary job is running. Stop it or wait for it to finish, then update the EPUB.";
    const { api, compareSourceUpdate, release } = fakeApi({ refuseCompare: refuse });
    release();
    setup(api);
    render(<ProgressWorkspace />);
    fireEvent.click(screen.getByRole("tab", { name: "+ Update EPUB" }));
    await screen.findByRole("region", { name: "Current" });
    fireEvent.click(screen.getByRole("button", { name: /Pick new EPUB…/ }));
    expect((await screen.findByTestId("update-epub-notice")).textContent).toBe(refuse);
    // back to the Current panel alone: no earlier plan left to apply
    await waitFor(() => expect(compareSourceUpdate).toHaveBeenLastCalledWith(BOOK.id));
    expect(await screen.findByRole("region", { name: "Current" })).toBeTruthy();
    expect((screen.getByRole("button", { name: "Update" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("a refusal before the picker (a running job) is shown and no picker opens", async () => {
    const refuse = "A translation or glossary job is running. Stop it or wait for it to finish, then update the EPUB.";
    const { api, compareSourceUpdate, release } = fakeApi({ refusePlan: refuse });
    release();
    setup(api);
    render(<ProgressWorkspace />);
    fireEvent.click(screen.getByRole("tab", { name: "+ Update EPUB" }));
    await screen.findByRole("region", { name: "Current" });
    fireEvent.click(screen.getByRole("button", { name: /Pick new EPUB…/ }));
    expect((await screen.findByTestId("update-epub-notice")).textContent).toBe(refuse);
    expect(pickPaths).not.toHaveBeenCalled();
    expect(compareSourceUpdate).toHaveBeenCalledTimes(1);
  });

  it("no tab for a non-EPUB book", () => {
    const { api } = fakeApi();
    const txt = { ...BOOK, id: "C:/books/n.txt", path: "C:/books/n.txt", source_path: "C:/books/n.txt", format: "txt" };
    setup(api, txt);
    render(<ProgressWorkspace />);
    expect(screen.queryByRole("tab", { name: "+ Update EPUB" })).toBeNull();
  });
});
