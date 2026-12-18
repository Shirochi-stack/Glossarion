import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, InteractiveReferences, InteractiveStyles } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { InteractiveImagesPanel, promptIsCustom } from "./InteractiveImagesPanel";

const refs: InteractiveReferences = {
  pick: {
    pool: [
      { name: "Mira", kind: "character", ticked: true },
      { name: "Kael", kind: "character", ticked: false },
      { name: "Castle Dorn", kind: "place", ticked: false },
    ],
    picked: false,
    state: "None picked: all 2",
  },
  characters: [
    { name: "Mira", profile: "Silver hair.", profile_source: "generated", profile_updated: "2026-12-01", user_images: ["references/mira_1.png"], drawn_images: [] },
  ],
  style: [],
  book_images: [],
  style_book: null,
  style_reference: "halgakos_human",
  style_reference_label: "Halgakos (human)",
  style_reference_options: [
    { value: "none", label: "None" },
    { value: "halgakos_human", label: "Halgakos (human)" },
  ],
  style_reference_hint: "Attached as the art style.",
};

const styles: InteractiveStyles = {
  enabled: false,
  active: "Classic Book",
  default: "Classic Book",
  class_vocabulary: [],
  presets: [
    { name: "Classic Book", builtin: true, css: ".glx-book { color: #222; }", classes: ["glx-letter"] },
    { name: "Mine", builtin: false, css: ".glx-book { color: red; }", classes: [] },
  ],
};

function makeApi() {
  return {
    interactiveReferences: vi.fn(async () => refs),
    editInteractiveReferences: vi.fn(async () => refs),
    interactivePictureUrl: vi.fn((_f: string, rel: string) => `http://x/${rel}`),
    builtinStylePictureUrl: vi.fn((v: string) => `http://x/builtin/${v}`),
    interactivePrompts: vi.fn(async () => ({
      prompts: [{ key: "interactive_images_planner_prompt", label: "Planner prompt", default: "Pick {images_per_chapter}", value: "Pick {images_per_chapter}", placeholders: ["images_per_chapter"] }],
    })),
    interactiveStyles: vi.fn(async () => styles),
    saveInteractiveStyle: vi.fn(async () => ({ ...styles, active: "Mine" })),
    deleteInteractiveStyle: vi.fn(async () => styles),
    patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
  };
}

afterEach(cleanup);

describe("InteractiveImagesPanel", () => {
  beforeEach(() => {
    useSettings.setState({ config: {}, state: {} });
  });

  it("knows when a prompt was customised", () => {
    const p = { key: "k", label: "K", default: "a", value: "a", placeholders: [] };
    expect(promptIsCustom(p, undefined)).toBe(false);
    expect(promptIsCustom(p, "b")).toBe(true);
  });

  it("edits profiles, characters, styles and prompts", async () => {
    const api = makeApi();
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);

    const profile = (await screen.findByLabelText("Profile of Mira")) as HTMLTextAreaElement;
    expect(profile.value).toBe("Silver hair.");
    fireEvent.change(profile, { target: { value: "Silver hair, blue eyes." } });
    fireEvent.click(screen.getByRole("button", { name: "Save profile" }));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "set_profile", name: "Mira", text: "Silver hair, blue eyes." }),
    );

    fireEvent.click(screen.getByRole("button", { name: "Remove references/mira_1.png" }));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "remove_image", rel: "references/mira_1.png" }),
    );

    fireEvent.change(screen.getByLabelText("New character"), { target: { value: "Kael" } });
    fireEvent.click(screen.getByRole("button", { name: "Add character" }));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "add_character", name: "Kael" }),
    );

    // Narration toggle writes interactive_images_tts
    fireEvent.click(screen.getByRole("switch", { name: "Narrate chapters (TTS)" }));
    expect(useSettings.getState().config.interactive_images_tts).toBe(true);

    // Built-in styles cannot be deleted; saving a copy makes it yours
    await screen.findByLabelText("Style CSS");
    expect((screen.getByRole("button", { name: "Delete" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(screen.getByLabelText("Style name"), { target: { value: "Mine" } });
    fireEvent.click(screen.getByRole("button", { name: "Save as my style" }));
    await waitFor(() => expect(api.saveInteractiveStyle).toHaveBeenCalledWith("Mine", ".glx-book { color: #222; }"));

    // Prompts: edit then reset to the built-in text
    const planner = (await screen.findByLabelText("Planner prompt")) as HTMLTextAreaElement;
    fireEvent.change(planner, { target: { value: "Custom" } });
    expect(useSettings.getState().config.interactive_images_planner_prompt).toBe("Custom");
    fireEvent.click(screen.getByRole("button", { name: "Reset" }));
    expect(useSettings.getState().config.interactive_images_planner_prompt).toBe("Pick {images_per_chapter}");
  });

  it("picks characters of any entry type with a search box and a type dropdown", async () => {
    const api = makeApi();
    api.editInteractiveReferences.mockImplementation(async () => ({
      ...refs,
      pick: { ...refs.pick, picked: true, state: "Picked by you: 2 of 3 glossary entries (Max characters is not used)" },
    }));
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);

    expect((await screen.findByTestId("pick-state")).textContent).toBe("None picked: all 2");
    expect(screen.queryByRole("button", { name: "↺ Use Max characters again" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "☑ Pick characters…" }));
    const box = (name: string) => screen.queryByRole("checkbox", { name }) as HTMLInputElement | null;
    expect(box("Mira")?.checked).toBe(true);
    expect(box("Castle Dorn place")).not.toBeNull();

    // the search narrows the list; Select all ticks only what is shown
    fireEvent.change(screen.getByLabelText("Search names"), { target: { value: "ka" } });
    expect(box("Mira")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Select all" }));
    expect(box("Kael")?.checked).toBe(true);
    fireEvent.change(screen.getByLabelText("Search names"), { target: { value: "zzz" } });
    expect(screen.getByText("No matches")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Search names"), { target: { value: "" } });

    // the type dropdown: All types, then each type with its count
    fireEvent.click(screen.getByRole("button", { name: "Entry type" }));
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual(["All types (3)", "Character (2)", "Place (1)"]);
    fireEvent.click(screen.getByRole("option", { name: "Place (1)" }));
    expect(box("Mira")).toBeNull();
    fireEvent.click(screen.getByRole("checkbox", { name: "Castle Dorn" }));

    fireEvent.click(screen.getByRole("button", { name: "💾 Save" }));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "set_pick", names: ["Mira", "Kael", "Castle Dorn"] }),
    );
    await waitFor(() => expect(screen.getByTestId("pick-state").textContent).toContain("Picked by you"));
    fireEvent.click(screen.getByRole("button", { name: "↺ Use Max characters again" }));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "clear_pick" }),
    );
  });

  it("marks one character as the narrator and unticking clears it", async () => {
    const api = makeApi();
    const two: InteractiveReferences = {
      ...refs,
      characters: [
        { ...refs.characters[0], narrator: false },
        { name: "Kael", profile: "", profile_source: "", profile_updated: "", user_images: [], drawn_images: [], narrator: false },
      ],
    };
    const withNarrator = (name: string | null): InteractiveReferences => ({
      ...two,
      narrator: name,
      characters: two.characters.map((c) => ({ ...c, narrator: c.name === name })),
    });
    api.interactiveReferences.mockImplementation(async () => two);
    api.editInteractiveReferences.mockImplementation(async () => withNarrator("Mira"));
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);

    const box = (name: string) => screen.getByRole("checkbox", { name: `Narrator of ${name}` }) as HTMLInputElement;
    await screen.findByLabelText("Profile of Kael");
    expect(box("Mira").checked).toBe(false);
    expect(box("Mira").closest("label")?.textContent).toBe('Narrator ("I")');
    expect(box("Mira").closest("label")?.getAttribute("title")).toContain("One narrator per book.");
    fireEvent.click(box("Mira"));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "set_narrator", name: "Mira" }),
    );
    await waitFor(() => expect(box("Mira").checked).toBe(true));
    expect(box("Kael").checked).toBe(false);

    // ticking another one moves it (the server keeps one narrator)
    api.editInteractiveReferences.mockImplementation(async () => withNarrator("Kael"));
    fireEvent.click(box("Kael"));
    await waitFor(() => expect(box("Kael").checked).toBe(true));
    expect(box("Mira").checked).toBe(false);

    // unticking clears it
    api.editInteractiveReferences.mockImplementation(async () => withNarrator(null));
    fireEvent.click(box("Kael"));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenLastCalledWith({ folder: "/books/a.epub", action: "set_narrator" }),
    );
    await waitFor(() => expect(box("Kael").checked).toBe(false));
  });

  it("notes a profile that gives no appearance on its card", async () => {
    const api = makeApi();
    api.interactiveReferences.mockImplementation(async () => ({
      ...refs,
      characters: [
        { ...refs.characters[0], appearance_unspecified: true },
        { name: "Kael", profile: "Tall.", profile_source: "auto", profile_updated: "", user_images: [], drawn_images: [], appearance_unspecified: false },
      ],
    }));
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    await screen.findByLabelText("Profile of Kael");
    expect(screen.getByTestId("profile-state-Mira").textContent).toBe("Profile: generated · 2026-12-01 · no appearance given");
    expect(screen.getByTestId("profile-state-Kael").textContent).toBe("Profile: auto");
  });

  it("cuts a long glossary text to two lines behind Read more", async () => {
    const api = makeApi();
    const long = ["Mira: A lantern keeper", "Lamp Girl: her nickname", "The Keeper: her title", "Brass: a callsign"].join("\n");
    api.interactiveReferences.mockImplementation(async () => ({
      ...refs,
      characters: [
        { ...refs.characters[0], entry: long },
        { name: "Kael", profile: "Tall.", profile_source: "auto", profile_updated: "", user_images: [], drawn_images: [], entry: "Kael: a guard" },
      ],
    }));
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    await screen.findByLabelText("Profile of Kael");
    expect(screen.getByTestId("entry-Mira").textContent).toBe("Mira: A lantern keeper\nLamp Girl: her nickname…");
    expect(screen.getByTestId("entry-Kael").textContent).toBe("Kael: a guard");
    expect(screen.getAllByRole("button", { name: "Read more" })).toHaveLength(1);   // Kael's fits
    fireEvent.click(screen.getByRole("button", { name: "Read more" }));
    expect(screen.getByTestId("entry-Mira").textContent).toBe(long);
    fireEvent.click(screen.getByRole("button", { name: "Show less" }));
    expect(screen.getByTestId("entry-Mira").textContent).toContain("…");
  });

  it("edits the placeholder texts and stores them where PySide6 does", async () => {
    const api = makeApi();
    const item = (name: string, def: string, text = def) => ({
      name, default: def, text, stored: text !== def, note: `${name} note`, tokens: ["name"],
      conditions: [], saved_conditions: [], default_conditions: [], locked: [], options: [], status: [], refinement_only: false,
    });
    const items = [
      item("gender_male", "male"),
      item("reference_line", "Image {n}: {name}"),
      item("narrator_line", '{name} tells the story: "I" and "my" in the passages are {name}.'),
    ];
    const withPlaceholders = { ...api, interactivePlaceholders: vi.fn(async () => ({ items })) };
    useSettings.setState({ api: withPlaceholders as unknown as Api, config: { interactive_images_placeholder_texts: { gender_male: "man", bogus: "x" } } });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);

    fireEvent.click(await screen.findByRole("button", { name: "Edit placeholder text…" }));
    expect((await screen.findByTestId("placeholder-note")).textContent).toBe("gender_male note");
    expect(screen.queryByText(/Active when all of these hold/)).toBeNull();
    expect(screen.getByTestId("placeholder-status").textContent).toBe("Default text");

    // pick {narrator_line}, edit, Save: the override joins the stored ones (unknown names dropped)
    fireEvent.click(screen.getByRole("button", { name: "Placeholder" }));
    fireEvent.click(screen.getByRole("option", { name: "{narrator_line}" }));
    const editor = screen.getByLabelText("Placeholder text") as HTMLTextAreaElement;
    fireEvent.change(editor, { target: { value: "{name} is I." } });
    expect(screen.getByTestId("placeholder-status").textContent).toBe("Default text (unsaved changes)");
    fireEvent.click(screen.getByRole("button", { name: /^Saved?!?$/ }));
    await waitFor(() =>
      expect(useSettings.getState().config.interactive_images_placeholder_texts).toEqual({ gender_male: "man", narrator_line: "{name} is I." }),
    );

    // Reset to Default only puts the built-in text back in the editor
    fireEvent.click(screen.getByRole("button", { name: "Reset to Default" }));
    expect(editor.value).toBe('{name} tells the story: "I" and "my" in the passages are {name}.');

    // reference_line keeps its own key
    fireEvent.click(screen.getByRole("button", { name: "Placeholder" }));
    fireEvent.click(screen.getByRole("option", { name: "{reference_line}" }));
    fireEvent.change(screen.getByLabelText("Placeholder text"), { target: { value: "Ref {n}" } });
    fireEvent.click(screen.getByRole("button", { name: /^Saved?!?$/ }));
    await waitFor(() => expect(useSettings.getState().config.interactive_images_reference_line).toBe("Ref {n}"));

    // Reset All to Defaults asks first, then clears the overrides
    fireEvent.click(screen.getByRole("button", { name: "Reset All to Defaults" }));
    expect(await screen.findByText("Reset every placeholder text to its default?")).toBeTruthy();
    const confirmButtons = screen.getAllByRole("button", { name: "Reset All to Defaults" });
    fireEvent.click(confirmButtons[confirmButtons.length - 1]);
    await waitFor(() => expect(useSettings.getState().config.interactive_images_placeholder_texts).toEqual({}));
    expect(useSettings.getState().config.interactive_images_reference_line).toBe("Image {n}: {name}");
  });
});
