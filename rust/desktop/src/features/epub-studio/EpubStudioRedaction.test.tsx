import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Api } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { EpubStudioWorkspace } from "./EpubStudioWorkspace";

function setup(translated: boolean) {
  const chapters = ["a", "b"].map((key, index) => ({ index, key, name: `${key}.xhtml`, title: `Chapter ${key}`, translated }));
  const epubPreview = vi.fn(async (chapter = 0) => ({
    folder: "/out",
    title: "Book",
    chapters,
    illustrations: [],
    html: `<p>page ${chapter}</p><p>Ann opened the door.</p>`,
    source_mode: translated ? "translated" : "original",
    has_translation: translated,
    valid: true,
  }));
  const api = {
    epubPreview,
    assetUrl: () => "",
    patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
  };
  useSettings.setState({ api: api as unknown as Api, config: { auto_redaction_enabled: true, epub_reader_layout: "scroll" } });
  useWorkspace.setState({ api: api as unknown as Api, books: [], activeBookPath: "/out", epubBookPath: "/out", epubChapterKey: "" });
  return epubPreview;
}

afterEach(cleanup);

describe("EPUB Studio: Auto Redaction and the Progress Manager's chapter", () => {
  it("adds a line of the translated view, says so and marks it", async () => {
    setup(true);
    const { container } = render(<EpubStudioWorkspace />);
    fireEvent.contextMenu(await screen.findByText("Ann opened the door."));
    fireEvent.click(await screen.findByText(/Add to auto redaction/));
    await waitFor(() => expect(container.querySelector("[data-redacted]")?.textContent).toBe("Ann opened the door."));
    expect(screen.getByText("Added to auto redaction: Ann opened the door.")).toBeTruthy();
    expect(useSettings.getState().config.auto_redaction_words).toEqual(["Ann opened the door."]);
    // the drop cap is drawn on its own, so it carries the same colours
    const paragraph = container.querySelector<HTMLElement>("[data-redacted]")!.closest("p")!;
    expect(paragraph.style.getPropertyValue("--cap-bg")).not.toBe("");
    // the entry below opens the list; clearing it there takes the marks away
    fireEvent.contextMenu(screen.getByText("Ann opened the door."));
    fireEvent.click(await screen.findByText(/Open auto redaction menu/));
    expect(await screen.findByRole("switch", { name: "Enable Auto Redaction" })).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Select Ann opened the door."));
    fireEvent.click(screen.getByRole("button", { name: "Delete Selected" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    fireEvent.click(screen.getByRole("button", { name: /Save/ }));
    await waitFor(() => expect(container.querySelector("[data-redacted]")).toBeNull());
  });

  it("opens the chapter the Progress Manager named, on its original page without a translation", async () => {
    const preview = setup(false);
    useWorkspace.setState({ epubChapterKey: "b" });
    render(<EpubStudioWorkspace />);
    expect(await screen.findByText("page 1")).toBeTruthy();
    expect(preview.mock.calls.at(-1)?.[0]).toBe(1);
    expect(useWorkspace.getState().epubChapterKey).toBe("");
  });
});
