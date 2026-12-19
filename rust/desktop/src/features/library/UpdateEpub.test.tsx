import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, type Api, type BookCard, type SourceUpdatePlan } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { LibraryWorkspace } from "./LibraryWorkspace";
import { TranslateWorkspace } from "../translate/TranslateWorkspace";
import { UPDATE_EPUB_TOOLTIP } from "./UpdateEpub";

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
  is_in_progress: true,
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
  new_chapters: 5,
  kept: 2,
  new: 3,
  missing: 1,
  missing_files: ["c2.xhtml"],
  old_name: "Novel 1-3.epub",
  new_name: "Novel 1-5.epub",
  backup_name: "Novel 1-3.epub.bak",
  text: "Update the source EPUB of this book?\n\nCurrent file: Novel 1-3.epub (3 chapters)\nNew file: Novel 1-5.epub (5 chapters)",
};

function fakeApi(opts: { refuse?: string } = {}) {
  const planSourceUpdate = vi.fn(async (_book: string, newPath?: string) => {
    if (opts.refuse) throw new ApiError(409, opts.refuse);
    return newPath ? { ok: true, plan: PLAN } : { ok: true, source_path: BOOK.source_path };
  });
  const applySourceUpdate = vi.fn(async (_book: string, _newPath: string) => ({
    ok: true,
    result: {
      plan: PLAN,
      backup_path: PLAN.backup_path,
      rows: { kept: 2, added: 3, removed: 1, chunks_cleared: 0 },
      message: "Updated Novel 1-3.epub from Novel 1-5.epub.\nThe old file is kept as Novel 1-3.epub.bak.",
    },
    books: [{ ...BOOK, total_chapters: 5, pending_chapters: 3 }],
    library_dir: "C:/lib",
  }));
  const api = {
    conn: { baseUrl: "http://127.0.0.1:8765", token: "dev" },
    assetUrl: () => null,
    config: async () => ({ config: {}, state: {}, path: "config.json" }),
    planSourceUpdate,
    applySourceUpdate,
  } as unknown as Api;
  return { api, planSourceUpdate, applySourceUpdate };
}

function setup(api: Api) {
  useSettings.setState({ loading: false, error: null, taxonomy: null, config: {}, state: {} });
  useWorkspace.setState({
    api,
    books: [BOOK],
    activeBookPath: BOOK.path,
    currentJob: null,
    logs: [],
    progressVersion: 0,
  });
}

async function openLibraryMenuItem() {
  render(<LibraryWorkspace />);
  fireEvent.click(screen.getAllByLabelText("More options for Novel")[0]);
  const item = await screen.findByRole("menuitem", { name: /Update Existing EPUB/ });
  expect(item.getAttribute("title")).toBe(UPDATE_EPUB_TOOLTIP);
  fireEvent.click(item);
}

describe("Update EPUB (Rust desktop)", () => {
  beforeEach(() => pickPaths.mockClear());
  afterEach(() => cleanup());

  it("library card menu: summary, then Update applies it and refreshes the book", async () => {
    const { api, planSourceUpdate, applySourceUpdate } = fakeApi();
    setup(api);
    await openLibraryMenuItem();

    const dialog = await screen.findByRole("dialog");
    expect(dialog.textContent).toContain("New file: Novel 1-5.epub (5 chapters)");
    expect(planSourceUpdate).toHaveBeenNthCalledWith(1, BOOK.id);
    expect(planSourceUpdate).toHaveBeenNthCalledWith(2, BOOK.id, "C:/books/Novel 1-5.epub");
    expect(pickPaths).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Pick the new EPUB for this book", defaultPath: "C:/books", filters: [{ name: "EPUB", extensions: ["epub"] }] }),
    );
    expect(applySourceUpdate).not.toHaveBeenCalled();

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Update" }));
    });
    await waitFor(() => expect(applySourceUpdate).toHaveBeenCalledWith(BOOK.id, "C:/books/Novel 1-5.epub"));
    const notice = await screen.findByTestId("update-epub-notice");
    expect(notice.textContent).toContain("The old file is kept as Novel 1-3.epub.bak.");
    expect(useWorkspace.getState().books[0].total_chapters).toBe(5);
    expect(useWorkspace.getState().progressVersion).toBe(1);
  });

  it("Cancel changes nothing", async () => {
    const { api, applySourceUpdate } = fakeApi();
    setup(api);
    await openLibraryMenuItem();
    await screen.findByRole("dialog");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(applySourceUpdate).not.toHaveBeenCalled();
  });

  it("a cancelled file picker does nothing", async () => {
    const { api, planSourceUpdate } = fakeApi();
    setup(api);
    pickPaths.mockResolvedValueOnce([]);
    await openLibraryMenuItem();
    await waitFor(() => expect(pickPaths).toHaveBeenCalled());
    expect(planSourceUpdate).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("a refusal (a job runs) is shown and no file is picked", async () => {
    const refuse = "A translation or glossary job is running. Stop it or wait for it to finish, then update the EPUB.";
    const { api } = fakeApi({ refuse });
    setup(api);
    await openLibraryMenuItem();
    expect((await screen.findByTestId("update-epub-notice")).textContent).toBe(refuse);
    expect(pickPaths).not.toHaveBeenCalled();
  });

  it("Translate tab: the book row has the button and opens the same flow", async () => {
    const { api, applySourceUpdate } = fakeApi();
    setup(api);
    render(<TranslateWorkspace />);
    const button = screen.getByRole("button", { name: /Update Existing EPUB/ });
    expect(button.getAttribute("title")).toBe(UPDATE_EPUB_TOOLTIP);
    fireEvent.click(button);
    expect((await screen.findByRole("dialog")).textContent).toContain("Current file: Novel 1-3.epub (3 chapters)");
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Update" }));
    });
    await waitFor(() => expect(applySourceUpdate).toHaveBeenCalled());
  });

  it("no button for a book that is not an EPUB", () => {
    const { api } = fakeApi();
    setup(api);
    useWorkspace.setState({ books: [{ ...BOOK, format: "txt", path: "C:/books/a.txt", source_path: "C:/books/a.txt" }], activeBookPath: "C:/books/a.txt" });
    render(<TranslateWorkspace />);
    expect(screen.queryByRole("button", { name: /Update Existing EPUB/ })).toBeNull();
  });
});
