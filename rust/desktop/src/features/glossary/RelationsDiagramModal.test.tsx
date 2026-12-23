import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Api, RelationsGraph, RelationsHistory } from "../../lib/api";
import { RelationsDiagramModal } from "./RelationsDiagramModal";

const name = (id: string, label: string, listed = true) => ({ id, raw_name: id, label, listed });
const NAMES = [name("하린", "Harin"), name("도윤", "Doyun"), name("서연", "Seoyeon")];

const graph: RelationsGraph = {
  found: true,
  message: "",
  nodes: NAMES.slice(0, 2).map((n) => ({ ...n, gender: "female", degree: 1, gender_only: false })),
  edges: [{ a: "하린", b: "도윤", text: "Rival", lines: ["Doyun is Harin's Rival"], changed: true, same_character: false, main: null }],
  arrange: { nodes: NAMES.map(({ id, label }) => ({ id, label })), edges: [{ a: "하린", b: "도윤", text: "Rival" }] },
  chapters: [1, 8],
  view: { hidden: [], show_relations: true, show_gender: true },
  names: NAMES,
  known_names: NAMES,
  stamp: "1",
  undo: null,
};

const history: RelationsHistory = {
  gender_text: "Female",
  gender: { current: "female", source: "tracker" },
  written: { chapter_num: 4, chapter_file: "c4.txt", text: "A swordswoman." },
  earlier: [{ chapter_num: 1, chapter_file: "c1.txt", text: "A student." }],
  source: "chapter",
  descriptions: [{ chapter_num: 1, text: "A student." }, { chapter_num: 4, text: "A swordswoman." }],
  same_character: { is_main: true, others: ["서연"] },
  relations: [{
    target_key: "도윤", target_raw: "도윤", target_translated: "Doyun", current: "Rival",
    timeline: [{ label: "Friend", from_chapter: 1, to_chapter: 3 }, { label: "Rival", from_chapter: 4, to_chapter: 4 }],
    blips: [{ label: "Father", chapter_num: 2, chapter_file: "c2.txt", flip: true }],
  }],
};

function mount(over: Partial<RelationsGraph> = {}) {
  const api = {
    relationsGraph: vi.fn(async () => ({ ...graph, ...over })),
    relationsHistory: vi.fn(async () => history),
    relationsLabels: vi.fn(async () => ({ ab: "Rival", ba: "" })),
    relationsStamp: vi.fn(async () => ({ stamp: "1" })),
    relationsEdit: vi.fn(async () => ({ changed: true })),
    relationsUndo: vi.fn(async () => ({ undone: true, message: "Undone: hide 1 name(s)" })),
  };
  render(<RelationsDiagramModal api={api as unknown as Api} bookRef="book" onClose={() => undefined} />);
  return api;
}
const node = (id: string) => document.querySelector(`[data-node="${id}"]`)!;
const lastEdit = (api: ReturnType<typeof mount>) => (api.relationsEdit.mock.calls as unknown[][]).at(-1)?.[0];

afterEach(cleanup);

describe("Relations & Gender Tracker window", () => {
  it("says why nothing is shown", async () => {
    mount({ found: false, message: "No relations recorded yet." });
    expect(await screen.findByText("No relations recorded yet.")).toBeTruthy();
  });

  it("asks for the chapter of the slider; its end follows the book", async () => {
    const api = mount();
    const slider = await screen.findByRole("slider", { name: "Chapter slider" });
    expect(api.relationsGraph).toHaveBeenLastCalledWith(expect.objectContaining({ folder: "book", chapter: null, show_unlisted: false }));
    fireEvent.change(slider, { target: { value: "3" } });
    await waitFor(() => expect(api.relationsGraph).toHaveBeenLastCalledWith(expect.objectContaining({ chapter: 3 })));
    fireEvent.change(slider, { target: { value: "8" } });
    await waitFor(() => expect(api.relationsGraph).toHaveBeenLastCalledWith(expect.objectContaining({ chapter: null })));
  });

  it("shows a clicked name's gender, descriptions, other names and relations", async () => {
    mount();
    await screen.findByText(/^2 characters, 1 relations ·/);
    fireEvent.click(node("하린"));
    const panel = within(screen.getByRole("complementary"));
    expect(await panel.findByText("Harin (하린)")).toBeTruthy();
    expect(await panel.findByText("Description written at chapter 4")).toBeTruthy();
    expect(panel.getByText("Other names: Seoyeon")).toBeTruthy();
    expect(panel.getByText("(Ch. 1–3)")).toBeTruthy();
    expect(panel.getByText(/ignored reversed: Father \(Ch\. 2\)/)).toBeTruthy();
    expect(panel.queryByText(/A student\./)).toBeNull();
    fireEvent.click(panel.getByRole("button", { name: "show" }));
    expect(panel.getByText(/Ch\. 1: A student\./)).toBeTruthy();
  });

  it("adds a relation from a name's menu", async () => {
    const api = mount();
    await screen.findByText(/^2 characters/);
    fireEvent.contextMenu(node("하린"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Add relation…" }));
    const dialog = within(screen.getByRole("dialog", { name: "Add relation" }));
    expect((dialog.getByLabelText("From chapter:") as HTMLInputElement).value).toBe("8");
    fireEvent.change(dialog.getByLabelText("Other character:"), { target: { value: "Seoyeon (서연)" } });
    fireEvent.change(dialog.getByLabelText("What they are to Harin:"), { target: { value: "Older Sister" } });
    fireEvent.click(dialog.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(lastEdit(api)).toMatchObject({
      op: "add_relation", what: "add relation Harin – Seoyeon", raw_name: "하린", translated: "Harin",
      other: "서연", other_translated: "Seoyeon", label: "Older Sister", reverse: "", chapter: 8, folder: "book",
    }));
  });

  it("asks before a cleared side of a relation is deleted, and leaves the other side out", async () => {
    const api = mount();
    await screen.findByText(/^2 characters/);
    fireEvent.doubleClick(document.querySelector("[data-edge]")!);
    const dialog = within(await screen.findByRole("dialog", { name: "Edit relation" }));
    fireEvent.change(dialog.getByLabelText("What Doyun is to Harin:"), { target: { value: "" } });
    fireEvent.click(dialog.getByRole("button", { name: "Save" }));
    expect(api.relationsEdit).not.toHaveBeenCalled();
    expect(screen.getByText(/Delete what Doyun is to Harin\?/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(lastEdit(api)).toMatchObject({ op: "edit_relation", label: "", old_label: "Rival" }));
    expect(lastEdit(api)).not.toHaveProperty("reverse");
  });

  it("links two names as one character, with the main name picked in the menu", async () => {
    const api = mount();
    await screen.findByText(/^2 characters/);
    fireEvent.contextMenu(document.querySelector("[data-edge]")!);
    fireEvent.click(screen.getByRole("menuitem", { name: "Mark as same character (main name: Doyun)" }));
    await waitFor(() => expect(lastEdit(api)).toMatchObject({ op: "same_character", raw_name: "도윤", other: "하린", linked: true }));
  });

  it("sets a gender for one chapter or for all", async () => {
    const api = mount();
    await screen.findByText(/^2 characters/);
    fireEvent.contextMenu(node("하린"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Set gender…" }));
    const dialog = within(await screen.findByRole("dialog", { name: "Set gender" }));
    expect(dialog.getByText("Now: Female.")).toBeTruthy();
    fireEvent.click(dialog.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(lastEdit(api)).toMatchObject({ op: "set_gender", gender: "female", chapter: 8 }));
  });

  it("hides a name and takes it back with Ctrl+Z", async () => {
    const api = mount({ undo: "hide 1 name(s)" });
    await screen.findByText(/^2 characters/);
    fireEvent.contextMenu(node("도윤"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Hide from view" }));
    await waitFor(() => expect(lastEdit(api)).toMatchObject({ op: "set_view", what: "hide 1 name(s)", hidden: ["도윤"] }));
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    expect(await screen.findByText("Undone: hide 1 name(s)")).toBeTruthy();
  });
});
