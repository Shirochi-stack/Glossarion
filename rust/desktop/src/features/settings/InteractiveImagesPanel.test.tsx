import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, CropBox, InteractiveExpandedReference, InteractiveExpandedReferences, InteractiveGallery, InteractiveGalleryItem, InteractivePicture, InteractiveReferences, InteractiveStylePicture, InteractiveStyles, JobInfo, JobsSnapshot } from "../../lib/api";
import { moveCrop, resizeCrop } from "./InteractiveCropImage";
import { galleryCountText, galleryFilter } from "./InteractiveGallery";
import { CARD_SHEET_LABEL } from "./interactiveQuestions";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { isTauri, pickPaths, pickSavePath } from "../../lib/platform";
import { ADD_CHARACTER_LABEL, characterMatches, CharacterSearch, InteractiveImagesPanel, MAX_REGENERATE_VERSIONS, NEXT_VERSION_LABEL, PREVIOUS_VERSION_LABEL, REPLACE_ART_LABEL, USE_VERSION_LABEL,
  REGENERATE_IMAGE_LABEL, REGENERATE_IMAGE_TIP, REGENERATE_IMAGE_WORKING, STYLE_GENERATED_CHOOSE, STYLE_GENERATED_NONE, STYLE_GENERATED_PICKER_TITLE,
  VIEW_VERSIONS_LABEL, replaceArtPickerTitle, versionsToDraw, NOT_VISIBLE_CLEAR_LABEL, NOT_VISIBLE_LABEL, PRIORITY_TOOLTIP, PROFILE_TYPE_TOOLTIP, batchButtonText, editedProfileNames, rangeSelection, selectionInOrder, shareRefs, STYLE_WRITING_TEXT, pickGenderOptions, pickLabel, promptIsCustom } from "./InteractiveImagesPanel";

vi.mock("../../lib/platform", async (original) => {
  const real = await original<typeof import("../../lib/platform")>();
  return { ...real, isTauri: vi.fn(real.isTauri), pickPaths: vi.fn(real.pickPaths), pickSavePath: vi.fn(real.pickSavePath) };
});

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

/** Delete in the one question asked before pictures are deleted. */
function confirmDelete() {
  const dialog = screen.getByRole("dialog", { name: /^Delete (sheet|image|pictures)$/ });
  fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }));
}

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
    interactiveStylePreview: vi.fn(async (css: string) => ({ html: `<html><style>${css}</style></html>` })),
    generateInteractiveStyle: vi.fn(async (_request: string) => ({ name: "Dark Neon", css: ".glx-book { color: cyan; }", warnings: [] as string[] })),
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

    fireEvent.click(await screen.findByRole("button", { name: "Unfold Mira" }));
    const profile = (await screen.findByLabelText("Profile of Mira")) as HTMLTextAreaElement;
    expect(profile.value).toBe("Silver hair.");
    fireEvent.change(profile, { target: { value: "Silver hair, blue eyes." } });
    expect(screen.getByTestId("profile-state-Mira").textContent).toBe("profile: unsaved changes");
    // no Save button: the box saves itself a moment after the typing stops
    expect(screen.queryByRole("button", { name: /Save profile/ })).toBeNull();
    expect(api.editInteractiveReferences).not.toHaveBeenCalled();
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "set_profile", name: "Mira", text: "Silver hair, blue eyes." }),
    { timeout: 3000 });

    // a picture's ✕ asks once, then deletes it (a new version: ◀ Previous brings it back)
    fireEvent.click(screen.getByRole("button", { name: "Delete references/mira_1.png…" }));
    expect(screen.getByText(/◀ Previous on Mira's card brings it back\./)).toBeTruthy();
    confirmDelete();
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "delete_picture", name: "Mira", rel: "references/mira_1.png" }),
    );

    fireEvent.click(screen.getByRole("button", { name: ADD_CHARACTER_LABEL }));
    fireEvent.change(screen.getByLabelText("Character name"), { target: { value: "Kael" } });
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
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
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Select all" }));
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
    await screen.findByLabelText("Narrator of Kael");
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
    await screen.findByTestId("profile-state-Kael");
    expect(screen.getByTestId("profile-state-Mira").textContent).toBe("Profile: generated · 2026-12-01 · no appearance given");
    expect(screen.getByTestId("profile-state-Kael").textContent).toBe("Profile: auto");
  });

  it("shows Not a visible thing on an entry's card with Ask again, which clears the mark", async () => {
    const api = makeApi();
    const marked: InteractiveReferences = {
      ...refs,
      not_visible_label: "Not a visible thing",
      not_visible_clear_label: "Ask again",
      not_visible_tooltip: "The profile reply said this is not something that can be seen. Ask again clears the mark.",
      characters: [
        refs.characters[0],
        { name: "Lantern", profile: "", profile_source: "", profile_updated: "", user_images: [], drawn_images: [], not_visible: true, not_visible_comment: "The name of a clan." },
      ],
    };
    const cleared: InteractiveReferences = { ...marked, characters: [marked.characters[0], { ...marked.characters[1], not_visible: false, not_visible_comment: "" }] };
    api.interactiveReferences.mockImplementation(async () => marked);
    api.editInteractiveReferences.mockImplementation(async () => cleared);
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    const mark = await screen.findByTestId("not-visible-Lantern");
    expect(mark.textContent).toBe("Not a visible thing");
    expect(mark.getAttribute("title")).toContain("Ask again clears the mark.");
    // the profile reply's comment shows next to the mark and in its tooltip
    expect(screen.getByTestId("not-visible-comment-Lantern").textContent).toBe("The name of a clan.");
    expect(mark.getAttribute("title")).toContain("The name of a clan.");
    // only the marked entry has it
    expect(screen.queryByTestId("not-visible-Mira")).toBeNull();
    fireEvent.click(screen.getByTestId("ask-again-Lantern"));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "clear_not_visible", name: "Lantern" }),
    );
    await waitFor(() => expect(screen.queryByTestId("not-visible-Lantern")).toBeNull());
    expect(screen.queryByTestId("ask-again-Lantern")).toBeNull();
    expect(screen.queryByTestId("not-visible-comment-Lantern")).toBeNull();
    // the words are the engine's when it sends none (an older engine): the same ones
    expect(NOT_VISIBLE_LABEL).toBe("Not a visible thing");
    expect(NOT_VISIBLE_CLEAR_LABEL).toBe("Ask again");
  });

  it("shows the profile's type on the card: Character, Object, and Other as the Not a visible thing mark", async () => {
    const api = makeApi();
    const typed: InteractiveReferences = {
      ...refs,
      characters: [
        { ...refs.characters[0], profile_type: "Character" },
        { name: "Silver Key", profile: "{}", profile_source: "auto", profile_updated: "", user_images: [], drawn_images: [], profile_type: "Object" },
        { name: "Lantern", profile: "", profile_source: "", profile_updated: "", user_images: [], drawn_images: [], profile_type: "Other", not_visible: true },
        { name: "Old Mill", profile: "", profile_source: "", profile_updated: "", user_images: [], drawn_images: [], profile_type: "" },
      ],
    };
    api.interactiveReferences.mockImplementation(async () => typed);
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    const name = typed.characters[0].name;
    expect((await screen.findByTestId(`profile-type-${name}`)).textContent).toBe("Character");
    expect(screen.getByTestId("profile-type-Silver Key").textContent).toBe("Object");
    expect(screen.getByTestId("profile-type-Silver Key").getAttribute("title")).toBe(PROFILE_TYPE_TOOLTIP);
    // Other shows as the mark, not as a type; an object not asked yet shows none
    expect(screen.queryByTestId("profile-type-Lantern")).toBeNull();
    expect(screen.getByTestId("not-visible-Lantern").textContent).toBe("Not a visible thing");
    expect(screen.queryByTestId("profile-type-Old Mill")).toBeNull();
  });

  it("lists the Object profile and Object art prompts next to the character ones", async () => {
    const api = makeApi();
    api.interactivePrompts.mockImplementation(async () => ({
      prompts: [
        { key: "interactive_images_profile_prompt", label: "Character profile prompt", default: "a", value: "a", placeholders: ["character_name"] },
        { key: "interactive_images_object_profile_prompt", label: "Object profile", default: "Describe {character_name}", value: "Describe {character_name}", placeholders: ["character_name", "glossary_entry", "passages"] },
        { key: "interactive_images_object_reference_prompt", label: "Object art", default: "Draw {character_name}", value: "Draw {character_name}", placeholders: ["art_style", "character_name", "glossary_entry", "character_profile", "reference_list"] },
      ],
    }));
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    expect(await screen.findByLabelText("Object profile")).toBeTruthy();
    expect(screen.getByLabelText("Object art")).toBeTruthy();
    expect(screen.getByLabelText("Character profile prompt")).toBeTruthy();
    expect((screen.getByLabelText("Object profile") as HTMLTextAreaElement).value).toBe("Describe {character_name}");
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
    await screen.findByTestId("entry-Kael");
    expect(screen.getByTestId("entry-Mira").textContent).toBe("Mira: A lantern keeper\nLamp Girl: her nickname…");
    expect(screen.getByTestId("entry-Kael").textContent).toBe("Kael: a guard");
    expect(screen.getAllByRole("button", { name: "Read more" })).toHaveLength(1);   // Kael's fits
    fireEvent.click(screen.getByRole("button", { name: "Read more" }));
    expect(screen.getByTestId("entry-Mira").textContent).toBe(long);
    fireEvent.click(screen.getByRole("button", { name: "Show less" }));
    expect(screen.getByTestId("entry-Mira").textContent).toContain("…");
  });

  it("keeps Read more open when it is clicked as soon as the card shows", async () => {
    const api = makeApi();
    const long = ["Mira: A lantern keeper", "Lamp Girl: her nickname", "The Keeper: her title"].join("\n");
    api.interactiveReferences.mockImplementation(async () => ({ ...refs, characters: [{ ...refs.characters[0], entry: long }] }));
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    // the click comes with the DOM change, before the effects of that render have run
    const clicked = new Promise<void>((resolve) => {
      const watch = new MutationObserver(() => {
        const more = screen.queryByRole("button", { name: "Read more" });
        if (!more) return;
        watch.disconnect();
        more.click();
        resolve();
      });
      watch.observe(document.body, { childList: true, subtree: true });
    });
    render(<InteractiveImagesPanel />);
    await clicked;
    expect(await screen.findByRole("button", { name: "Show less" })).toBeTruthy();
    expect(screen.getByTestId("entry-Mira").textContent).toBe(long);
  });

  it("folds every card into one row and keeps the open ones across a new list", async () => {
    const api = makeApi();
    const card = (name: string, extra: Partial<InteractiveReferences["characters"][number]> = {}) => ({
      name, profile: "", profile_source: "", profile_updated: "", user_images: [] as string[], drawn_images: [] as string[], ...extra,
    });
    const three: InteractiveReferences = {
      ...refs,
      characters: [
        card("Mira", { gender: "Female", thumb: "references/mira_1.png", thumb_version: "12-34", user_images: ["references/mira_1.png"],
          drawn_images: ["references/mira_d1.png", "references/mira_d2.png", "references/mira_d3.png"] }),
        card("Tomas", { gender: "Male" }),
        card("Hana"),
      ],
    };
    api.interactiveReferences.mockImplementation(async () => three);
    api.editInteractiveReferences.mockImplementation(async () => three);
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);

    // folded: name, gender, first picture (versioned URL), no profile editor
    const chevron = await screen.findByRole("button", { name: "Unfold Mira" });
    expect(chevron.getAttribute("title")).toBe("Show the profile, the pictures and the other buttons");
    expect(screen.queryByLabelText("Profile of Mira")).toBeNull();
    expect(screen.getByTestId("gender-Mira").textContent).toBe("Female");
    expect(screen.queryByTestId("gender-Hana")).toBeNull();
    expect(api.interactivePictureUrl).toHaveBeenCalledWith("/books/a.epub", "references/mira_1.png", false, "12-34", 256);
    const thumb = screen.getByTestId("card-row-Mira").querySelector("img")!;
    // a 16:9 box; the picture shows whole
    expect(thumb.parentElement?.className).toContain("aspect-video");
    expect(thumb.className).toContain("object-contain");
    expect(thumb.getAttribute("loading")).toBe("lazy");
    expect(thumb.parentElement?.getAttribute("title")).toBe("4 pictures: unfold the card to see them all");
    expect(screen.getByTestId("card-row-Mira").textContent).toContain("…");
    fireEvent.load(thumb);
    expect(screen.getByTestId("card-row-Mira").textContent).not.toContain("…");
    expect(screen.getByTestId("card-row-Tomas").textContent).toContain("No art");

    // a click on the row unfolds it; a click on the Narrator box does not
    fireEvent.click(screen.getByLabelText("Narrator of Tomas"));
    expect(screen.queryByLabelText("Profile of Tomas")).toBeNull();
    fireEvent.click(screen.getByTestId("card-row-Mira"));
    expect(screen.getByLabelText("Profile of Mira")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Fold Mira" }).getAttribute("title")).toBe("Fold this character");
    // every picture shows (no "+N")
    expect(screen.getAllByRole("button", { name: /^Delete references\/mira/ })).toHaveLength(4);
    expect(screen.queryByRole("button", { name: "+1" })).toBeNull();
    // several open at once
    fireEvent.click(screen.getByRole("button", { name: "Unfold Hana" }));
    expect(screen.getByLabelText("Profile of Hana")).toBeTruthy();

    // a pick that drops Tomas keeps the other cards and which ones are open
    const miraCard = screen.getByTestId("card-Mira");
    api.editInteractiveReferences.mockImplementation(async () => ({ ...three, characters: [three.characters[0], three.characters[2]] }));
    fireEvent.click(screen.getByRole("button", { name: "☑ Pick characters…" }));
    fireEvent.click(screen.getByRole("button", { name: "💾 Save" }));
    await waitFor(() => expect(screen.queryByTestId("card-Tomas")).toBeNull());
    expect(screen.getByTestId("card-Mira")).toBe(miraCard);
    expect(screen.getByLabelText("Profile of Mira")).toBeTruthy();
    expect(screen.getByLabelText("Profile of Hana")).toBeTruthy();

    // folding again
    fireEvent.click(screen.getByRole("button", { name: "Fold Hana" }));
    expect(screen.queryByLabelText("Profile of Hana")).toBeNull();

    // another book forgets which cards were open
    useWorkspace.setState({ activeBookPath: "/books/b.epub" });
    await waitFor(() => expect(api.interactiveReferences).toHaveBeenCalledWith("/books/b.epub"));
    await waitFor(() => expect(screen.queryByLabelText("Profile of Mira")).toBeNull());
  });

  it("lists the names of one character together in blue, ticked as one", async () => {
    const api = makeApi();
    api.interactiveReferences.mockImplementation(async () => ({
      ...refs,
      pick: {
        ...refs.pick,
        pool: [
          { name: "Tomas", kind: "character", ticked: false, gender: "" },
          { name: "Dr. Geum", kind: "character", ticked: false, gender: "" },
          { name: "Blue Rose-13", kind: "term", ticked: false, gender: "", main: "Dr. Geum" },
        ],
      },
    }));
    const frequency = vi.fn(async () => ({ counts: { "Dr. Geum": 9, Tomas: 1 }, order: ["Dr. Geum", "Tomas"], kind: "source" }));
    Object.assign(api, { interactivePickFrequency: frequency });
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/linked.epub" });
    render(<InteractiveImagesPanel />);
    await screen.findByTestId("characters-cards-column");
    fireEvent.click(screen.getByRole("button", { name: "☑ Pick characters…" }));
    const list = await screen.findByTestId("pick-list");
    const labels = () => [...list.querySelectorAll("label")].map((l) => l.textContent);
    await waitFor(() => expect(labels()).toEqual(["Dr. Geum · 9", "↳ Blue Rose-13term", "Tomas · 1"]));
    const blue = [...list.querySelectorAll("label")].map((l) => l.querySelector("span")!.className.includes("#5aa9ff"));
    expect(blue).toEqual([true, true, false]);
    expect([...list.querySelectorAll("label")].map((l) => l.className.includes("pl-7"))).toEqual([false, true, false]);   // indented
    expect(list.querySelectorAll("label")[1].title)
      .toBe("The same character as Dr. Geum (linked in the relations diagram): ticked together, one reference sheet.");
    // one tick for all, and a search for either name shows both
    const boxes = () => [...list.querySelectorAll("input")].map((b) => (b as HTMLInputElement).checked);
    fireEvent.click(list.querySelectorAll("input")[1]);
    expect(boxes()).toEqual([true, true, false]);
    fireEvent.change(screen.getByLabelText("Search names"), { target: { value: "blue rose" } });
    expect(labels()).toHaveLength(2);
    fireEvent.click(screen.getByRole("button", { name: "💾 Save" }));
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalled());
    expect(JSON.stringify(api.editInteractiveReferences.mock.calls.at(-1))).toContain('"names":["Dr. Geum"]');
  });

  it("shows the glossary gender in Pick characters and filters by it", async () => {
    const api = makeApi();
    api.interactiveReferences.mockImplementation(async () => ({
      ...refs,
      pick: {
        ...refs.pick,
        pool: [
          { name: "Mira", kind: "character", ticked: true, gender: "Female" },
          { name: "Tomas", kind: "character", ticked: false, gender: "Male" },
          { name: "Hana", kind: "character", ticked: false, gender: "Female" },
        ],
      },
    }));
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    await screen.findByTestId("characters-cards-column");
    fireEvent.click(screen.getByRole("button", { name: "☑ Pick characters…" }));
    const list = await screen.findByTestId("pick-list");
    const labels = () => [...list.querySelectorAll("label")].map((l) => l.textContent);
    expect(labels()).toEqual(["Mira (Female)", "Tomas (Male)", "Hana (Female)"]);

    fireEvent.click(screen.getByRole("button", { name: "Gender" }));
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual(["All genders (3)", "Female (2)", "Male (1)"]);
    fireEvent.click(screen.getByRole("option", { name: "Male (1)" }));
    expect(labels()).toEqual(["Tomas (Male)"]);
    // Select all changes the shown rows only; Save keeps the hidden ticks
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Select all" }));
    fireEvent.click(screen.getByRole("button", { name: "Gender" }));
    fireEvent.click(screen.getByRole("option", { name: "All genders (3)" }));
    // the search reads the name, never the gender after it
    fireEvent.change(screen.getByLabelText("Search names"), { target: { value: "male" } });
    expect(screen.getByText("No matches")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Search names"), { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: "💾 Save" }));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "set_pick", names: ["Mira", "Tomas"] }),
    );
  });

  it("sorts Pick characters by how often the book mentions each entry once the engine has counted", async () => {
    const api = makeApi();
    const three: InteractiveReferences = {
      ...refs,
      pick: {
        ...refs.pick,
        pool: [
          { name: "Mira", kind: "character", ticked: true, gender: "Female" },
          { name: "Tomas", kind: "character", ticked: false, gender: "Male" },
          { name: "Hana", kind: "character", ticked: false, gender: "Female" },
        ],
      },
    };
    api.interactiveReferences.mockImplementation(async () => three);
    api.editInteractiveReferences.mockImplementation(async () => three);
    let answer: (v: { counts: Record<string, number>; order: string[]; kind: string }) => void = () => undefined;
    const frequency = vi.fn(() => new Promise<{ counts: Record<string, number>; order: string[]; kind: string }>((r) => { answer = r; }));
    Object.assign(api, { interactivePickFrequency: frequency });
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/freq.epub" });
    render(<InteractiveImagesPanel />);
    await screen.findByTestId("characters-cards-column");
    fireEvent.click(screen.getByRole("button", { name: "☑ Pick characters…" }));
    const list = await screen.findByTestId("pick-list");
    const labels = () => [...list.querySelectorAll("label")].map((l) => l.textContent);
    // while the engine counts: glossary order and "Counting names…"
    expect(frequency).toHaveBeenCalledWith("/books/freq.epub");
    expect(screen.getByTestId("pick-counting").textContent).toBe("Counting names…");
    expect(screen.getByRole("button", { name: "Sort" }).textContent).toContain("Most frequent");
    expect(labels()).toEqual(["Mira (Female)", "Tomas (Male)", "Hana (Female)"]);
    fireEvent.click(within(list).getByText("Hana (Female)"));      // ticked before the re-sort
    await act(async () => answer({ counts: { Mira: 1, Tomas: 2, Hana: 1412 }, order: ["Hana", "Tomas", "Mira"], kind: "source" }));
    expect(screen.queryByTestId("pick-counting")).toBeNull();
    expect(labels()).toEqual(["Hana (Female) · 1,412", "Tomas (Male) · 2", "Mira (Female) · 1"]);
    // Glossary order switches back
    fireEvent.click(screen.getByRole("button", { name: "Sort" }));
    fireEvent.click(screen.getByRole("option", { name: "Glossary order" }));
    expect(labels()).toEqual(["Mira (Female) · 1", "Tomas (Male) · 2", "Hana (Female) · 1,412"]);
    fireEvent.click(screen.getByRole("button", { name: "Sort" }));
    fireEvent.click(screen.getByRole("option", { name: "Most frequent" }));
    // the gender filter and the search keep working on the sorted list (the search reads the name, not the count)
    fireEvent.click(screen.getByRole("button", { name: "Gender" }));
    fireEvent.click(screen.getByRole("option", { name: "Female (2)" }));
    expect(labels()).toEqual(["Hana (Female) · 1,412", "Mira (Female) · 1"]);
    fireEvent.change(screen.getByLabelText("Search names"), { target: { value: "1412" } });
    expect(screen.getByText("No matches")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Search names"), { target: { value: "" } });
    // the ticks survived the re-sort; Save sends them in glossary order
    fireEvent.click(screen.getByRole("button", { name: "💾 Save" }));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/freq.epub", action: "set_pick", names: ["Mira", "Hana"] }),
    );
    // opened again: the counts of the last opening at once, no "Counting names…"
    fireEvent.click(await screen.findByRole("button", { name: "☑ Pick characters…" }));
    expect(screen.queryByTestId("pick-counting")).toBeNull();
    expect([...(await screen.findByTestId("pick-list")).querySelectorAll("label")].map((l) => l.textContent)[0]).toBe("Hana (Female) · 1,412");
  });

  it("lists Unknown last in the gender dropdown", () => {
    const opts = pickGenderOptions([
      { name: "A", kind: "character", ticked: false, gender: "Male" },
      { name: "B", kind: "character", ticked: false, gender: "Female" },
      { name: "C", kind: "character", ticked: false, gender: "" },
      { name: "D", kind: "character", ticked: false },
    ]);
    expect(opts.map((o) => o.label)).toEqual(["All genders (4)", "Female (1)", "Male (1)", "Unknown (2)"]);
    expect(pickLabel({ name: "D", kind: "character", ticked: false })).toBe("D");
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
  it("saves the priority from the card's slider", async () => {
    const api = makeApi();
    api.interactiveReferences.mockImplementation(async () => ({ ...refs, characters: [{ ...refs.characters[0], priority: 2 }] }));
    api.editInteractiveReferences.mockImplementation(async () => ({ ...refs, characters: [{ ...refs.characters[0], priority: 4 }] }));
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    const slider = (await screen.findByLabelText("Priority of Mira")) as HTMLInputElement;
    expect(slider.value).toBe("2");
    expect(slider.max).toBe("5");
    expect(slider.closest("label")?.getAttribute("title")).toBe(PRIORITY_TOOLTIP);
    expect(screen.getByTestId("priority-Mira").textContent).toBe("2");
    fireEvent.change(slider, { target: { value: "4" } });
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "set_priority", name: "Mira", value: 4 }),
    );
    await waitFor(() => expect(screen.getByTestId("priority-Mira").textContent).toBe("4"));
    // the slider does not unfold the card
    expect(screen.queryByLabelText("Profile of Mira")).toBeNull();
  });

  it("saves a typed profile when the card folds and deletes a character with its 🗑 Delete button after asking", async () => {
    const api = makeApi();
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Mira" }));
    fireEvent.change(screen.getByLabelText("Profile of Mira"), { target: { value: "Green eyes." } });
    fireEvent.click(screen.getByRole("button", { name: "Fold Mira" }));
    // saved at once, not after the pause
    expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "set_profile", name: "Mira", text: "Green eyes." });
    await waitFor(() => expect(screen.getByTestId("profile-state-Mira").textContent).toBe("Profile: generated · 2026-12-01"));

    // typing back to the stored text leaves nothing to save
    fireEvent.click(screen.getByRole("button", { name: "Unfold Mira" }));
    api.editInteractiveReferences.mockClear();
    fireEvent.change(screen.getByLabelText("Profile of Mira"), { target: { value: "Silver hair!" } });
    fireEvent.change(screen.getByLabelText("Profile of Mira"), { target: { value: "Silver hair." } });
    fireEvent.click(screen.getByRole("button", { name: "Fold Mira" }));
    expect(api.editInteractiveReferences).not.toHaveBeenCalled();

    // 🗑 Delete asks first; there is no ⋯ menu
    fireEvent.click(screen.getByRole("button", { name: "Unfold Mira" }));
    expect(screen.queryByRole("button", { name: /^Remove$/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /More actions/ })).toBeNull();
    const remove = screen.getByRole("button", { name: "Delete Mira" });
    expect(remove.textContent).toBe("🗑 Delete");
    expect(remove.title).toBe("Remove this character's reference images and profile");
    fireEvent.click(remove);
    expect(screen.getByText("Remove Mira's reference images and profile from this book?")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(api.editInteractiveReferences).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Delete Mira" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    await waitFor(() =>
      expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "remove_character", name: "Mira" }),
    );
  });

  it("names the reference sheet of each drawn picture when there are several", async () => {
    const api = makeApi();
    api.interactiveReferences.mockImplementation(async () => ({
      ...refs,
      characters: [{
        ...refs.characters[0], user_images: [],
        drawn_images: ["references/mira_1.png", "references/mira_2.png"],
        drawn_sheets: ["school uniform", "school uniform + red headband"],
      }, {
        name: "Kael", profile: "", profile_source: "", profile_updated: "", user_images: [],
        drawn_images: ["references/kael_1.png"], drawn_sheets: ["armour"],
      }],
    }));
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Mira" }));
    fireEvent.click(screen.getByRole("button", { name: "Unfold Kael" }));
    const titles = [...screen.getByTestId("card-Mira").querySelectorAll("img[title]")].map((i) => i.getAttribute("title"));
    expect(titles).toEqual([
      "Reference sheet: school uniform\nreferences/mira_1.png (drawn)",
      "Reference sheet: school uniform + red headband\nreferences/mira_2.png (drawn)",
    ]);
    // one drawn picture: no sheet name
    expect(screen.getByTestId("card-Kael").querySelector("img[title]")?.getAttribute("title")).toBe("references/kael_1.png (drawn)");
  });

  it("writes a new style from a prompt, shows it in the preview and keeps the CSS box", async () => {
    const api = makeApi();
    const written = { ...styles, active: "Dark Neon", presets: [...styles.presets, { name: "Dark Neon", builtin: false, css: ".glx-book { color: cyan; }", classes: [] }] };
    api.saveInteractiveStyle.mockImplementation(async () => written);
    useSettings.setState({ api: api as unknown as Api });
    useWorkspace.setState({ activeBookPath: "/books/a.epub" });
    render(<InteractiveImagesPanel />);
    const css = (await screen.findByLabelText("Style CSS")) as HTMLTextAreaElement;
    const preview = await screen.findByTitle("Style preview");
    expect(preview.getAttribute("srcdoc")).toContain(".glx-book { color: #222; }");
    expect(preview.getAttribute("sandbox")).toBe("");

    fireEvent.click(screen.getByRole("button", { name: "✨ New from prompt…" }));
    fireEvent.change(screen.getByLabelText("Describe the style"), { target: { value: "  dark neon  " } });
    let reply: (v: { name: string; css: string; warnings: string[] }) => void = () => {};
    api.generateInteractiveStyle.mockImplementation(() => new Promise((r) => { reply = r; }));
    fireEvent.click(screen.getByRole("button", { name: "Write the style" }));
    expect(api.generateInteractiveStyle).toHaveBeenCalledWith("dark neon");
    expect(screen.getByTestId("style-writing").textContent).toContain(STYLE_WRITING_TEXT);
    expect((screen.getByRole("button", { name: "✨ New from prompt…" }) as HTMLButtonElement).disabled).toBe(true);
    reply({ name: "Dark Neon", css: ".glx-book { color: cyan; }", warnings: [] });
    await waitFor(() => expect(api.saveInteractiveStyle).toHaveBeenCalledWith("Dark Neon", ".glx-book { color: cyan; }"));
    expect(useSettings.getState().config.interactive_css_preset).toBe("Dark Neon");
    await waitFor(() => expect(screen.getByTitle("Style preview").getAttribute("srcdoc")).toContain("color: cyan"));
    expect(css.value).toBe(".glx-book { color: #222; }");   // the CSS box stays as it was
    expect(screen.queryByTestId("style-writing")).toBeNull();

    // Cancel drops the reply: nothing is stored
    api.saveInteractiveStyle.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "✨ New from prompt…" }));
    fireEvent.change(screen.getByLabelText("Describe the style"), { target: { value: "pastel" } });
    fireEvent.click(screen.getByRole("button", { name: "Write the style" }));
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByTestId("style-writing")).toBeNull();
    reply({ name: "Pastel", css: ".glx-book { color: pink; }", warnings: [] });
    await new Promise((r) => setTimeout(r, 20));
    expect(api.saveInteractiveStyle).not.toHaveBeenCalled();
  });
});

describe("Add additional art", () => {
  // Mira: sheet 1 drawn, her profile plans 4 sheets (index = Reference sheets per character - 1);
  // Kael: no drawn art (Generate art's job: no button); Tomas: an old drawn picture and no profile
  const extraRefs: InteractiveReferences = {
    ...refs,
    characters: [
      { name: "Mira", profile: "{\"outfits\": []}", profile_source: "auto", profile_updated: "", user_images: [],
        drawn_images: ["references/mira_g1.png"], has_drawn_art: true, additional_sheets: [0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3] },
      { name: "Kael", profile: "Tall.", profile_source: "auto", profile_updated: "", user_images: ["references/kael.png"],
        drawn_images: [], has_drawn_art: false, additional_sheets: Array(12).fill(0) },
      { name: "Tomas", profile: "", profile_source: "", profile_updated: "", user_images: [],
        drawn_images: ["references/tomas_g1.png"], has_drawn_art: true, additional_sheets: Array(12).fill(0) },
    ],
  };
  const job = (state: JobInfo["state"]): JobInfo => ({ id: "j1", kind: "interactive_images_additional_art", inputs: [], state, phase: "",
    error: null, outputs: [], progress: {}, created: 0, started: 0, finished: null, question: null });

  function setup() {
    const api = {
      ...makeApi(),
      interactiveReferences: vi.fn(async () => extraRefs),
      interactiveAdditionalArt: vi.fn(async () => job("running")),
      stopJob: vi.fn(async () => job("stopping")),
      jobs: vi.fn(async (): Promise<JobsSnapshot> => ({ current: job("running"), queue: [], history: [] })),
    };
    useSettings.setState({ api: api as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    return api;
  }
  const button = (name: string) => screen.queryByTestId(`additional-art-${name}`) as HTMLButtonElement | null;

  it("shows with a picture, follows Reference sheets per character and draws one more once they are all there", async () => {
    setup();
    const mira = (await screen.findByTestId("additional-art-Mira")) as HTMLButtonElement;
    expect(mira.textContent).toBe("Add additional art");
    expect(mira.disabled).toBe(false);
    expect(mira.title).toBe("Draw the 3 more reference sheets this profile plans (outfits and accessories), from the first sheet.");
    // your own picture only: one more sheet, drawn from it
    expect(button("Kael")!.disabled).toBe(false);
    expect(button("Kael")!.title).toBe("Draw one more reference sheet of this character and add it; the pictures on the card stay.");
    expect(button("Tomas")!.disabled).toBe(false);
    expect(button("Tomas")!.title).toBe("Draw one more reference sheet of this character and add it; the pictures on the card stay.");
    act(() => useSettings.setState({ config: { interactive_images_reference_sheets: 2 } }));
    expect(button("Mira")!.title).toBe("Draw the 1 more reference sheet this profile plans (outfits and accessories), from the first sheet.");
    act(() => useSettings.setState({ config: { interactive_images_reference_sheets: 1 } }));
    expect(button("Mira")!.disabled).toBe(false);
    expect(button("Mira")!.title).toBe("Draw one more reference sheet of this character and add it; the pictures on the card stay.");
    // another job (a translation) keeps it off
    act(() => useSettings.setState({ config: {} }));
    expect(button("Mira")!.disabled).toBe(false);
    act(() => useWorkspace.setState({ currentJob: { ...job("running"), id: "other", kind: "translate" } }));
    expect(button("Mira")!.disabled).toBe(true);
  });

  it("runs as the card's job: working…, Stop, then the refreshed card", async () => {
    const api = setup();
    fireEvent.click((await screen.findByTestId("additional-art-Mira")) as HTMLButtonElement);
    await waitFor(() => expect(api.interactiveAdditionalArt).toHaveBeenCalledWith("/books/a.epub", "Mira"));
    expect(screen.getByTestId("card-status-Mira").textContent).toBe("working…");
    await waitFor(() => expect(button("Mira")!.disabled).toBe(true));
    const stop = screen.getByTestId("stop-Mira") as HTMLButtonElement;
    fireEvent.click(stop);
    expect(api.stopJob).toHaveBeenCalledWith("j1", true);
    await waitFor(() => expect((screen.getByTestId("stop-Mira") as HTMLButtonElement).disabled).toBe(true));
    const loads = api.interactiveReferences.mock.calls.length;
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [job("stopped")] });
    await waitFor(() => expect(screen.getByTestId("card-status-Mira").textContent).toBe("stopped"), { timeout: 3000 });
    expect(screen.queryByTestId("stop-Mira")).toBeNull();
    expect(api.interactiveReferences.mock.calls.length).toBeGreaterThan(loads);
    expect(button("Mira")!.disabled).toBe(false);
  });

  it("a finished job says done", async () => {
    const api = setup();
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [job("done")] });
    fireEvent.click((await screen.findByTestId("additional-art-Mira")) as HTMLButtonElement);
    await waitFor(() => expect(screen.getByTestId("card-status-Mira").textContent).toBe("done"), { timeout: 3000 });
  });

  it("keeps the scroll position: card buttons park the focus, the visible card stays when heights above change", async () => {
    // a fake layout: the cards list scrolls itself (300 px tall), cards stacked by their heights
    const heights: Record<string, number> = { Mira: 300, Kael: 200, Tomas: 200 };
    let scrollTop = 0;
    const rect = (top: number, height: number) => ({ top, bottom: top + height, left: 0, right: 400, width: 400, height, x: 0, y: top, toJSON: () => ({}) }) as DOMRect;
    const spy = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      if (this.dataset.testid === "character-cards") return rect(0, 300);
      const name = this.dataset.card;
      if (!name) return rect(0, 0);
      let top = -scrollTop;
      for (const n of ["Mira", "Kael", "Tomas"]) {
        if (n === name) break;
        top += heights[n];
      }
      return rect(top, heights[name]);
    });
    try {
      const api = setup();
      await screen.findByTestId("additional-art-Mira");
      const list = screen.getByTestId("character-cards");
      list.style.overflowY = "auto";
      Object.defineProperty(list, "scrollHeight", { configurable: true, get: () => 2000 });
      Object.defineProperty(list, "clientHeight", { configurable: true, get: () => 300 });
      Object.defineProperty(list, "scrollTop", { configurable: true, get: () => scrollTop, set: (v: number) => { scrollTop = v; } });

      // Mira under the pointer: clicking her button keeps everything where it is and parks the focus on the list
      scrollTop = 100;
      fireEvent.scroll(list);
      fireEvent.mouseMove(screen.getByTestId("card-row-Mira"), { clientX: 50, clientY: 150 });
      const mira = button("Mira")!;
      mira.focus();
      heights.Mira = 320; // her status line appears under her head
      fireEvent.click(mira);
      expect(document.activeElement).toBe(list);
      await waitFor(() => expect(mira.disabled).toBe(true));
      expect(api.interactiveAdditionalArt).toHaveBeenCalled();
      expect(scrollTop).toBe(100);

      // no pointer: Tomas (the first card whose top shows) stays put when Mira, above the view, grows by 100
      fireEvent.mouseLeave(list);
      scrollTop = 350;
      fireEvent.scroll(list);
      expect(screen.getByTestId("card-Tomas").getBoundingClientRect().top).toBe(170);
      heights.Mira = 420;
      act(() => useSettings.setState({ config: { interactive_images_reference_sheets: 2 } }));
      expect(scrollTop).toBe(450);
      expect(screen.getByTestId("card-Tomas").getBoundingClientRect().top).toBe(170);
    } finally {
      spy.mockRestore();
    }
  });
});

describe("Sheet tools", () => {
  const sheetPic = (rel: string, label: string, i: number, extra: Partial<InteractivePicture> = {}): InteractivePicture => ({
    rel, drawn: true, label, name: "", title: `Mira — ${label} (${i + 1} / 3)`, first_sheet: i === 0, parent: null,
    parent_choices: [], can_left: i > 0, can_right: i < 2, ...extra,
  });
  const toolRefs: InteractiveReferences = {
    ...refs,
    characters: [{
      ...refs.characters[0], user_images: [], drawn_images: ["references/m1.png", "references/m2.png", "references/m3.png"],
      has_drawn_art: true, version_text: "v2 / 3", version_index: 1, version_count: 3,
      previous_version_tip: "Show v1 (Generate art, 3 sheets from 09:00)", next_version_tip: "Show v3 (Regenerate art (1 of 2), 3 sheets from 10:00)",
      pictures: [
        sheetPic("references/m1.png", "school uniform", 0),
        sheetPic("references/m2.png", "Red coat", 1, {
          name: "Red coat", parent: "references/m1.png",
          parent_choices: [{ rel: "references/m1.png", label: "school uniform" }, { rel: "references/m3.png", label: "armour" }],
        }),
        sheetPic("references/m3.png", "armour", 2),
      ],
    }, {
      name: "Kael", profile: "", profile_source: "", profile_updated: "", user_images: ["references/kael.png"], drawn_images: [],
      version_text: "v1 / 1", version_index: 0, version_count: 1,
      pictures: [{ rel: "references/kael.png", drawn: false, label: "your image", name: "", title: "Kael — your image (1 / 1)",
        first_sheet: false, parent: null, parent_choices: [], can_left: false, can_right: false }],
    }],
  };
  const gallery: InteractiveGallery = {
    items: [
      { id: "c1", key: "1", chapter: 1, index: 0, file: "images/ch1.png", characters: ["Mira"], prompt: "", kind: "image", label: "", caption: "Ch. 1 · Mira" },
      { id: "s1", key: "__reference_sheets__", chapter: 0, index: 0, file: "references/m1.png", characters: ["Mira"], prompt: "", kind: "sheet", label: "school uniform", caption: "Mira (school uniform)" },
      { id: "s2", key: "__reference_sheets__", chapter: 0, index: 1, file: "references/m2.png", characters: ["Mira"], prompt: "", kind: "sheet", label: "Red coat", caption: "Mira (Red coat)" },
      { id: "s3", key: "__reference_sheets__", chapter: 0, index: 0, file: "references/kael.png", characters: ["Kael"], prompt: "", kind: "sheet", label: "your image", caption: "Kael (your image)" },
    ],
    chapters: [{ key: "1", label: "Ch. 1" }],
    characters: ["Kael", "Mira"],
    sheets_key: "__reference_sheets__",
    sheets_label: "Reference sheets",
  };
  const versions: InteractiveGallery = {
    items: [
      { id: "__versions__|Mira|0|references/m0.png", key: "__versions__|Mira", chapter: 0, index: 1, file: "references/m0.png", characters: ["Mira"], prompt: "", kind: "version", label: "school uniform", caption: "Mira v1 (school uniform)", version: 0, current: false, made: "Generate art" },
      { id: "__versions__|Mira|1|references/m1.png", key: "__versions__|Mira", chapter: 0, index: 1, file: "references/m1.png", characters: ["Mira"], prompt: "", kind: "version", label: "school uniform", caption: "Mira v2 ✔ (school uniform)", version: 1, current: true, made: "Regenerate art" },
      { id: "__versions__|Mira|2|references/m9.png", key: "__versions__|Mira", chapter: 0, index: 1, file: "references/m9.png", characters: ["Mira"], prompt: "", kind: "version", label: "school uniform", caption: "Mira v3 (school uniform)", version: 2, current: false, made: "Regenerate art (1 of 2)" },
    ],
    chapters: [{ key: "__versions__|Mira", label: "Mira: art versions" }],
    characters: ["Mira"],
    sheets_key: "__reference_sheets__",
    sheets_label: "Reference sheets",
    versions_of: "Mira",
    versions_key: "__versions__|Mira",
    version_index: 1,
    version_count: 3,
    use_version_label: "✔ Use this version",
  };
  const job: JobInfo = { id: "j2", kind: "interactive_images_regenerate_sheet", inputs: [], state: "running", phase: "",
    error: null, outputs: [], progress: {}, created: 0, started: 0, finished: null, question: null };
  function setup() {
    const api = {
      ...makeApi(),
      interactiveReferences: vi.fn(async () => toolRefs),
      editInteractiveReferences: vi.fn(async () => toolRefs),
      interactiveRegenerateSheet: vi.fn(async () => job),
      interactiveGallery: vi.fn(async (_f: string, versionsOf?: string) => (versionsOf ? versions : gallery)),
      interactiveVersionPictureUrl: vi.fn((_f: string, name: string, rel: string) => `http://x/v/${name}/${rel}`),
      interactiveGenerate: vi.fn(async () => job),
      stopJob: vi.fn(async () => job),
      jobs: vi.fn(async (): Promise<JobsSnapshot> => ({ current: job, queue: [], history: [] })),
    };
    useSettings.setState({ api: api as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    return api;
  }
  const img = (rel: string) => screen.getAllByRole("img").find((i) => i.getAttribute("src") === `http://x/${rel}`)!;

  it("steps through the card's art versions, with the version in the tooltip and v2 / 3 beside them", async () => {
    const api = setup();
    const previous = (await screen.findByTestId("previous-version-Mira")) as HTMLButtonElement;
    expect(previous.textContent).toBe(PREVIOUS_VERSION_LABEL);
    expect(previous.title).toBe("Show v1 (Generate art, 3 sheets from 09:00)");
    expect(previous.disabled).toBe(false);
    const next = screen.getByTestId("next-version-Mira") as HTMLButtonElement;
    expect(next.textContent).toBe(NEXT_VERSION_LABEL);
    expect(next.disabled).toBe(false);
    expect(screen.getByTestId("version-Mira").textContent).toBe("v2 / 3");
    // one version only: neither steps; the old undo / redo buttons are gone
    expect((screen.getByTestId("previous-version-Kael") as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByTestId("next-version-Kael") as HTMLButtonElement).disabled).toBe(true);
    expect(screen.queryByTestId("undo-art-Mira")).toBeNull();
    fireEvent.click(previous);
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "previous_version", name: "Mira" }));
    fireEvent.click(next);
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "next_version", name: "Mira" }));
  });

  it("Regenerate art ▾ draws the number of versions typed, the button alone one as before", async () => {
    const api = setup();
    fireEvent.click(await screen.findByTestId("generate-art-Mira"));
    await waitFor(() => expect(api.interactiveGenerate).toHaveBeenCalledWith("/books/a.epub", ["Mira"], "art"));
    await waitFor(() => expect(screen.getByTestId("card-status-Mira").textContent).toBe("working…"));
    cleanup();
    const api2 = setup();
    fireEvent.click(await screen.findByTestId("regenerate-menu-Mira"));
    const menu = screen.getByRole("menu", { name: "Regenerate art" });
    expect(menu.textContent).toContain("Versions to draw");
    fireEvent.change(within(menu).getByLabelText("Versions to draw"), { target: { value: "4" } });
    fireEvent.click(within(menu).getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(api2.interactiveGenerate).toHaveBeenCalledWith("/books/a.epub", ["Mira"], "art", 4));
    expect(versionsToDraw("0")).toBe(1);
    expect(versionsToDraw("abc")).toBe(1);
    expect(versionsToDraw(1000)).toBe(MAX_REGENERATE_VERSIONS);
    // a card with no art keeps the plain Generate art button
    expect(screen.queryByTestId("regenerate-menu-Kael")).toBeNull();
  });

  it("View versions opens the gallery on the character's versions; Use this version picks one there and in the viewer", async () => {
    const api = setup();
    fireEvent.click(await screen.findByTestId("view-versions-Mira"));
    expect(screen.getByTestId("view-versions-Mira").textContent).toBe(VIEW_VERSIONS_LABEL);
    await waitFor(() => expect(api.interactiveGallery).toHaveBeenCalledWith("/books/a.epub", "Mira"));
    await waitFor(() => expect(screen.getByTestId("gallery-count").textContent).toBe("3 of 3 images"));
    expect(screen.getByTestId("gallery-versions").textContent).toBe("3 versions · v2 is the card's art");
    // the current version has no Use button; the picture comes from the versions route
    expect(screen.queryByTestId("use-version-__versions__|Mira|1|references/m1.png")).toBeNull();
    expect(screen.getAllByRole("img").some((i) => i.getAttribute("src") === "http://x/v/Mira/references/m9.png")).toBe(true);
    const use = screen.getByTestId("use-version-__versions__|Mira|2|references/m9.png");
    expect(use.textContent).toBe(USE_VERSION_LABEL);
    fireEvent.click(use);
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "use_version", name: "Mira", index: 2 }));
    // the viewer offers it too (off on the card's own version)
    fireEvent.click(screen.getAllByRole("img").find((i) => i.getAttribute("src") === "http://x/v/Mira/references/m0.png")!);
    expect(screen.getByTestId("viewer-title").textContent).toBe("Mira v1 (school uniform) (1 / 3)");
    const viewer = () => screen.getByRole("dialog", { name: /^Mira v/ });
    fireEvent.click(within(viewer()).getByRole("button", { name: USE_VERSION_LABEL }));
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "use_version", name: "Mira", index: 0 }));
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect((within(viewer()).getByRole("button", { name: USE_VERSION_LABEL }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("offers the sheet tools on a right-click: regenerate (from), rename, move, delete", async () => {
    const api = setup();
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Mira" }));
    // the first sheet has no Regenerate sheet from…, and cannot move left
    fireEvent.contextMenu(img("references/m1.png").parentElement!);
    let menu = screen.getByRole("menu", { name: "Picture menu" });
    expect(menu.textContent).not.toContain("Regenerate sheet from…");
    expect((screen.getByRole("menuitem", { name: "◀ Move left" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("menuitem", { name: "Move right ▶" }));
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "move_picture", name: "Mira", rel: "references/m1.png", delta: 1 }));

    // sheet 2: Regenerate sheet from… lists the other sheets; the pick runs as the card's job
    fireEvent.contextMenu(img("references/m2.png").parentElement!);
    menu = screen.getByRole("menu", { name: "Picture menu" });
    fireEvent.click(screen.getByRole("menuitem", { name: "Regenerate sheet from… ▸" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "armour" }));
    await waitFor(() => expect(api.interactiveRegenerateSheet).toHaveBeenCalledWith("/books/a.epub", "Mira", "references/m2.png", "references/m3.png"));
    expect(screen.getByTestId("card-status-Mira").textContent).toBe("working…");

    // Rename sheet…: the typed name is stored
    fireEvent.contextMenu(img("references/m3.png").parentElement!);
    fireEvent.click(screen.getByRole("menuitem", { name: "✏ Rename sheet…" }));
    fireEvent.change(screen.getByLabelText("Picture name"), { target: { value: "  Plate armour " } });
    fireEvent.click(screen.getByRole("button", { name: "Rename" }));
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "rename_picture", name: "Mira", rel: "references/m3.png", text: "Plate armour" }));

    // drag m3 onto m1: it takes the first place
    fireEvent.dragStart(img("references/m3.png").parentElement!);
    fireEvent.drop(img("references/m1.png").parentElement!);
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({
      folder: "/books/a.epub", action: "set_picture_order", name: "Mira", rels: ["references/m3.png", "references/m1.png", "references/m2.png"],
    }));
  });

  it("creates a reference sheet from the card's own picture: menu, question, crop, the card's job", async () => {
    const api = Object.assign(setup(), { interactiveCardSheet: vi.fn(async () => job) });
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Kael" }));
    const open = () => {
      fireEvent.contextMenu(img("references/kael.png").parentElement!);
      fireEvent.click(screen.getByRole("menuitem", { name: CARD_SHEET_LABEL }));
    };
    // the only picture moves nowhere: both entries are off, greyed and without a highlight
    fireEvent.contextMenu(img("references/kael.png").parentElement!);
    for (const name of ["◀ Move left", "Move right ▶"]) {
      const entry = screen.getByRole("menuitem", { name }) as HTMLButtonElement;
      expect(entry.disabled).toBe(true);
      expect(entry.className).toContain("disabled:text-muted");
      expect(entry.className).not.toMatch(/(^| )hover:/);
    }
    fireEvent.mouseDown(screen.getByRole("menu", { name: "Picture menu" }).parentElement!);
    open();
    const question = screen.getByRole("dialog", { name: "Create reference sheet" });
    expect(question.textContent).toContain("Create a reference sheet from this picture of Kael?\n\nThis sends 1 image request to your image model. The sheet replaces the picture; ◀ Previous brings it back.");
    // No, or Cancel in the crop window: nothing is sent
    fireEvent.click(within(question).getByRole("button", { name: "No" }));
    open();
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    let crop = screen.getByRole("dialog", { name: "Crop the picture" });
    expect(crop.textContent).toContain("Crop the picture first, or keep all of it.");
    fireEvent.click(within(crop).getByRole("button", { name: "Cancel" }));
    expect(screen.queryByTestId("crop-frame")).toBeNull();
    expect(api.interactiveCardSheet).not.toHaveBeenCalled();
    // OK with the whole picture = no crop
    open();
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    crop = screen.getByRole("dialog", { name: "Crop the picture" });
    fireEvent.click(within(crop).getByRole("button", { name: "OK" }));
    await waitFor(() => expect(api.interactiveCardSheet).toHaveBeenCalledWith("/books/a.epub", "Kael", [{ rel: "references/kael.png", box: null }]));
    await waitFor(() => expect(screen.getByTestId("card-status-Kael").textContent).toBe("working…"));
    expect(screen.queryByTestId("crop-frame")).toBeNull();
    // a job runs: off here and in the viewer; a sheet Glossarion drew does not offer it
    fireEvent.click(img("references/kael.png"));
    const button = screen.getByRole("button", { name: CARD_SHEET_LABEL }) as HTMLButtonElement;
    expect([button.disabled, button.title]).toEqual([true, "A job is running"]);
    fireEvent.keyDown(window, { key: "ArrowUp" });
    expect(screen.queryByRole("button", { name: CARD_SHEET_LABEL })).toBeNull();
    fireEvent.keyDown(window, { key: "Escape" });
    // it fails: the card and the page say so
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [{ ...job, state: "failed", error: "The reference sheet was not created: HTTP 500. The picture is unchanged." }] });
    await waitFor(() => expect(screen.getByTestId("card-status-Kael").textContent).toBe("The reference sheet was not created: HTTP 500. The picture is unchanged."), { timeout: 3000 });
    expect(screen.getByText("Create reference sheet: The reference sheet was not created: HTTP 500. The picture is unchanged.")).toBeTruthy();
    // it ends well: the card shows the engine's line
    open();
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Crop the picture" })).getByRole("button", { name: "OK" }));
    await waitFor(() => expect(screen.getByTestId("card-status-Kael").textContent).toBe("working…"));
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [{ ...job, state: "done", phase: "✅ 1 reference sheet(s) created; ◀ Previous brings the old art back." }] });
    await waitFor(() => expect(screen.getByTestId("card-status-Kael").textContent).toBe("✅ 1 reference sheet(s) created; ◀ Previous brings the old art back."), { timeout: 3000 });
  });

  it("opens the viewer with the title, steps with the keys and moves or deletes the shown sheet", async () => {
    const api = setup();
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Mira" }));
    fireEvent.click(img("references/m2.png"));
    expect(screen.getByTestId("viewer-title").textContent).toBe("Mira — Red coat (2 / 3)");
    expect(screen.getByTestId("viewer-hint").title).toContain("Esc closes");
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(screen.getByTestId("viewer-title").textContent).toBe("Mira — armour (3 / 3)");
    fireEvent.keyDown(window, { key: "ArrowLeft", altKey: true });
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "move_picture", name: "Mira", rel: "references/m3.png", delta: -1 }));
    // ↓ goes to the next character's pictures
    fireEvent.keyDown(window, { key: "ArrowDown" });
    expect(screen.getByTestId("viewer-title").textContent).toBe("Kael — your image (1 / 1)");
    fireEvent.keyDown(window, { key: "ArrowUp" });
    expect(screen.getByTestId("viewer-title").textContent).toBe("Mira — school uniform (1 / 3)");
    // zoom keys: + zooms in, 0 fits again
    const zoom = screen.getByTestId("viewer-zoom").textContent;
    fireEvent.keyDown(window, { key: "+" });
    expect(screen.getByTestId("viewer-zoom").textContent).not.toBe(zoom);
    fireEvent.keyDown(window, { key: "0" });
    expect(screen.getByTestId("viewer-zoom").textContent).toBe(zoom);
    // Delete asks once
    fireEvent.keyDown(window, { key: "Delete" });
    expect(screen.getByText(/Delete Mira's picture "school uniform"\?/)).toBeTruthy();
    confirmDelete();
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "delete_picture", name: "Mira", rel: "references/m1.png" }));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("viewer-title")).toBeNull();
  });

  it("stays on a moved picture's place when a sheet replaces that picture", async () => {
    const api = setup();
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Mira" }));
    fireEvent.click(img("references/m3.png"));
    expect(screen.getByTestId("viewer-title").textContent).toBe("Mira — armour (3 / 3)");
    const [m1, m2] = toolRefs.characters[0].pictures!;
    const withLast = (rel: string, label: string) => ({ ...toolRefs, characters: [{ ...toolRefs.characters[0],
      pictures: [m1, sheetPic(rel, label, 1), { ...m2, title: "Mira — Red coat (3 / 3)" }] }, toolRefs.characters[1]] });
    api.editInteractiveReferences.mockImplementation(async () => withLast("references/m3.png", "armour"));
    fireEvent.keyDown(window, { key: "ArrowLeft", altKey: true });
    await waitFor(() => expect(screen.getByTestId("viewer-title").textContent).toBe("Mira — armour (2 / 3)"));
    // a job ends: the list is read again
    api.interactiveReferences.mockImplementation(async () => withLast("references/m8.png", "Reference sheet"));
    act(() => useWorkspace.setState({ currentJob: { ...job, id: "other", kind: "translate" } }));
    act(() => useWorkspace.setState({ currentJob: null }));
    await waitFor(() => expect(screen.getByTestId("viewer-title").textContent).toBe("Mira — Reference sheet (2 / 3)"));
  });

  it("draws a chapter picture again from the gallery viewer and steps through its versions", async () => {
    const api = setup();
    const withVersions: InteractiveGallery = {
      ...gallery,
      items: [{ ...gallery.items[0], picture_version: 1, picture_versions: 2 }, { ...gallery.items[0], id: "g1", file: "ch2.gif", caption: "Ch. 2 · Mira" }],
      chapters: [{ key: "1", label: "Ch. 1" }],
    };
    api.interactiveGallery.mockImplementation(async () => withVersions);
    const regenerate = vi.fn(async () => ({ ...job, id: "j3", kind: "interactive_images_regenerate_image" }));
    const pictureVersion = vi.fn(async () => ({ version: 0, versions: 2 }));
    Object.assign(api, { interactiveRegenerateImage: regenerate, interactivePictureVersion: pictureVersion });
    api.jobs.mockImplementation(async () => ({ current: { ...job, id: "j3" }, queue: [], history: [] }));
    fireEvent.click(await screen.findByRole("button", { name: "🖼 Gallery…" }));
    const tile = await screen.findByTestId("gallery-tile-c1");
    fireEvent.click(within(tile).getByRole("img"));
    // the viewer's own buttons (the cards have version buttons too)
    const v = () => within(screen.getByTestId("viewer-hint").closest<HTMLElement>(".modal-panel")!);
    const button = v().getByRole("button", { name: REGENERATE_IMAGE_LABEL }) as HTMLButtonElement;
    expect(button.title).toBe(REGENERATE_IMAGE_TIP);
    // two versions: ◀ Previous, v2 / 2, Next ▶ (the last one is shown)
    expect(screen.getByTestId("viewer-action-text").textContent).toBe("v2 / 2");
    expect((v().getByRole("button", { name: NEXT_VERSION_LABEL }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(v().getByRole("button", { name: PREVIOUS_VERSION_LABEL }));
    await waitFor(() => expect(pictureVersion).toHaveBeenCalledWith("/books/a.epub", "images/ch1.png", 0));
    // Regenerate image: a job; the viewer says it is drawing and offers Stop
    fireEvent.click(button);
    await waitFor(() => expect(regenerate).toHaveBeenCalledWith("/books/a.epub", "images/ch1.png"));
    expect((await screen.findByTestId("viewer-status")).textContent).toBe(REGENERATE_IMAGE_WORKING);
    expect(v().getByRole("button", { name: "⏹ Stop" })).toBeTruthy();
    expect((v().getByRole("button", { name: REGENERATE_IMAGE_LABEL }) as HTMLButtonElement).disabled).toBe(true);
    // a GIF cannot be drawn again; one version shows no version buttons
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(screen.queryByTestId("viewer-action-text")).toBeNull();
    expect((v().getByRole("button", { name: REGENERATE_IMAGE_LABEL }) as HTMLButtonElement).title).toContain("a GIF is made by the video model");
  });

  it("offers Go to chapter, Fix this image…, Regenerate image and Delete on a chapter picture, in PySide6's order", async () => {
    const api = setup();
    const two: InteractiveGallery = {
      ...gallery,
      items: [
        { ...gallery.items[0], key: "response_001.html", file: "ch1_img1.png", chapter_path: "/out/response_001.html" },
        { ...gallery.items[0], id: "c2", key: "response_001.html", file: "ch1_img2.png", caption: "Ch. 1 · Mira (2)" },
      ],
      chapters: [{ key: "response_001.html", label: "Ch. 1" }],
    };
    api.interactiveGallery.mockImplementation(async () => two);
    const presets = {
      presets: [
        { name: "Find and fix mistakes", text: "Find and fix any drawing mistakes.", builtin: true, default: "Find and fix any drawing mistakes.", edited: false },
        { name: "Hands and fingers", text: "Fix the hands.", builtin: true, default: "Fix the hands.", edited: false },
        { name: "mine", text: "Fix the sword.", builtin: false, default: null, edited: false },
      ],
      last: "Hands and fingers",
      reset_label: "Reset to default",
    };
    const edited = (text: string) => ({
      ...presets, presets: presets.presets.map((p) => (p.name === "Hands and fingers" ? { ...p, text, edited: text !== p.default } : p)),
    });
    const setText = vi.fn(async (_name: string, text: string) => edited(text));
    const resetPreset = vi.fn(async () => edited("Fix the hands."));
    const fix = vi.fn(async () => ({ ...job, id: "j4", kind: "interactive_images_fix_image" }));
    const fixPresets = vi.fn(async () => presets);
    const savePreset = vi.fn(async (name: string, text: string) => ({
      presets: [...presets.presets, { name, text, builtin: false }], last: presets.last, saved: name,
    }));
    const deleteImages = vi.fn(async () => ({ deleted: 1, chapters: 1, skipped: [] }));
    Object.assign(api, {
      interactiveFixImage: fix, interactiveFixPresets: fixPresets, interactiveSaveFixPreset: savePreset,
      interactiveDeleteFixPreset: vi.fn(async () => presets), interactiveDeleteImages: deleteImages,
      interactiveSetFixPresetText: setText, interactiveResetFixPreset: resetPreset,
    });
    api.jobs.mockImplementation(async () => ({ current: { ...job, id: "j4" }, queue: [], history: [] }));
    fireEvent.click(await screen.findByRole("button", { name: "🖼 Gallery…" }));
    fireEvent.click(within(await screen.findByTestId("gallery-tile-c1")).getByRole("img"));
    const v = () => within(screen.getByTestId("viewer-hint").closest<HTMLElement>(".modal-panel")!);
    const labels = v().getAllByRole("button").map((b) => b.textContent);
    const order = ["📄 Go to chapter", "🛠 Fix this image…", REGENERATE_IMAGE_LABEL, "🗑 Delete", "Close"].map((l) => labels.indexOf(l));
    expect(order.every((i) => i >= 0)).toBe(true);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
    // Fix this image…: the window opens on the last preset used, its text editable; Save as preset keeps yours
    fireEvent.click(v().getByRole("button", { name: "🛠 Fix this image…" }));
    const box = await screen.findByLabelText("Fix text") as HTMLTextAreaElement;
    await waitFor(() => expect(box.value).toBe("Fix the hands."));
    expect((screen.getByRole("button", { name: "Delete this preset of yours" }) as HTMLButtonElement).disabled).toBe(true);
    // a built-in is editable in place: Reset to default turns on once the text differs, 💾 Save keeps it
    const reset = () => screen.getByRole("button", { name: "Reset to default" }) as HTMLButtonElement;
    expect(reset().disabled).toBe(true);
    fireEvent.change(box, { target: { value: "Five fingers on each hand." } });
    expect(reset().disabled).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "💾 Save" }));
    await waitFor(() => expect(setText).toHaveBeenCalledWith("Hands and fingers", "Five fingers on each hand."));
    await waitFor(() => expect(reset().disabled).toBe(false));
    expect(box.value).toBe("Five fingers on each hand.");
    fireEvent.click(reset());
    await waitFor(() => expect(resetPreset).toHaveBeenCalledWith("Hands and fingers"));
    await waitFor(() => expect(box.value).toBe("Fix the hands."));
    expect(reset().disabled).toBe(true);
    // one of yours has no Reset to default
    fireEvent.change(box, { target: { value: "Fix the left hand." } });
    fireEvent.click(screen.getByRole("button", { name: "💾 Save as preset…" }));
    fireEvent.change(screen.getByLabelText("Preset name"), { target: { value: "left hand" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(savePreset).toHaveBeenCalledWith("left hand", "Fix the left hand."));
    fireEvent.click(screen.getByRole("button", { name: "🛠 Fix" }));
    await waitFor(() => expect(fix).toHaveBeenCalledWith("/books/a.epub", "ch1_img1.png", "Fix the left hand.", "left hand"));
    // the job: the viewer says it is fixing and offers Stop; Delete waits for it
    expect((await screen.findByTestId("viewer-status")).textContent).toBe("Fixing this picture…");
    expect(v().getByRole("button", { name: "⏹ Stop" })).toBeTruthy();
    expect((v().getByRole("button", { name: "🗑 Delete" }) as HTMLButtonElement).disabled).toBe(true);
    // Delete on the other picture: asked once, then its figure, file, record and versions go
    fireEvent.keyDown(window, { key: "ArrowRight" });
    fireEvent.keyDown(window, { key: "Delete" });
    const dialog = screen.getByRole("dialog", { name: "Delete Images" });
    expect(dialog.textContent).toContain("Delete 1 image(s)?");
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(deleteImages).toHaveBeenCalledWith("/books/a.epub", [{ key: "response_001.html", file: "ch1_img2.png" }]));
    await waitFor(() => expect(screen.getByTestId("viewer-title").textContent).toContain("(1 / 1)"));
  });

  it("lists the reference sheets in the gallery under their own chapter choice and deletes the ticked ones", async () => {
    const api = setup();
    fireEvent.click(await screen.findByRole("button", { name: "🖼 Gallery…" }));
    await waitFor(() => expect(screen.getByTestId("gallery-count").textContent).toBe("1 of 4 images"));
    // All chapters: the chapter pictures only
    expect(screen.queryByTestId("gallery-tile-s1")).toBeNull();
    expect(galleryFilter(gallery.items, "", "__reference_sheets__", "__reference_sheets__").map((i) => i.id)).toEqual(["s1", "s2", "s3"]);
    expect(galleryFilter(gallery.items, "kael", "__reference_sheets__", "__reference_sheets__").map((i) => i.id)).toEqual(["s3"]);
    expect(galleryFilter(gallery.items, "Mira", "", "__reference_sheets__").map((i) => i.id)).toEqual(["c1"]);
    expect(galleryCountText(1, 1)).toBe("1 of 1 image");
    fireEvent.click(screen.getByRole("button", { name: /Chapter/ }));
    fireEvent.click(screen.getByRole("option", { name: "Reference sheets" }));
    await waitFor(() => expect(screen.getByTestId("gallery-count").textContent).toBe("3 of 4 images"));
    expect(screen.getByTestId("gallery-tile-s2").textContent).toContain("Mira (Red coat)");
    // a tile's right-click menu saves the picture's file (the whole one, not the tile's reduced copy)
    const save = vi.fn(async (_src: string, target: string) => ({ path: target }));
    Object.assign(api, { interactiveSavePicture: save });
    vi.mocked(isTauri).mockReturnValue(true);
    vi.mocked(pickSavePath).mockResolvedValueOnce("/desk/k.png");
    fireEvent.contextMenu(screen.getByTestId("gallery-tile-s3"));
    fireEvent.click(screen.getByRole("menuitem", { name: "💾 Save image…" }));
    expect((await screen.findByTestId("gallery-saved")).textContent).toBe("Saved as /desk/k.png");
    vi.mocked(isTauri).mockReturnValue(false);
    expect(api.interactivePictureUrl).toHaveBeenCalledWith("/books/a.epub", "references/kael.png", false, "", 0);
    expect(save).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByLabelText("Select Mira (school uniform)"));
    fireEvent.click(screen.getByLabelText("Select Kael (your image)"));
    fireEvent.click(screen.getByRole("button", { name: /Delete selected/ }));
    expect(screen.getByText(/Delete 2 character pictures\?/)).toBeTruthy();
    confirmDelete();
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({
      folder: "/books/a.epub", action: "delete_picture",
      pictures: [{ name: "Mira", rel: "references/m1.png" }, { name: "Kael", rel: "references/kael.png" }],
    }));
  });
});

describe("The gallery's ticked pictures and its refresh", () => {
  const item = (n: number, over: Partial<InteractiveGalleryItem> = {}): InteractiveGalleryItem => ({
    id: `p${n}`, key: `ch${n}`, chapter: n, index: 0, file: `ch${n}.png`, characters: [], caption: `Ch. ${n}`, kind: "image",
    label: "", prompt: "", stamp: "1", width: 600, height: 800, ...over,
  });
  const listOf = (items: InteractiveGalleryItem[]): InteractiveGallery => ({
    items, chapters: items.map((i) => ({ key: i.key, label: i.caption })), characters: [], sheets_key: "__reference_sheets__", sheets_label: "Reference sheets",
  } as unknown as InteractiveGallery);
  const running = (over: Partial<JobInfo> = {}): JobInfo => ({
    id: "j9", kind: "interactive_images_regenerate_images", inputs: [], state: "running", phase: "", error: null, outputs: [],
    progress: { total: 3, completed: 1 }, created: 0, started: 0, finished: null, question: null, ...over,
  });

  function setup(items: InteractiveGalleryItem[]) {
    const state = { items };
    const api = {
      ...makeApi(),
      interactivePictureUrl: vi.fn((_f: string, rel: string, _b?: boolean, v = "") => `http://x/${rel}?${v}`),
      interactiveGallery: vi.fn(async () => listOf(state.items)),
      interactiveRedrawImages: vi.fn(async () => running()),
      interactiveFixPresets: vi.fn(async () => ({ presets: [{ name: "Hands", text: "Fix the hands.", builtin: true }], last: "Hands" })),
      interactiveDeleteImages: vi.fn(async () => ({ deleted: 2, chapters: 2, skipped: [] })),
      stopJob: vi.fn(async () => running({ state: "stopping" })),
      jobs: vi.fn(async (): Promise<JobsSnapshot> => ({ current: running(), queue: [], history: [] })),
    };
    useSettings.setState({ api: api as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    return { api, state };
  }
  const open = async () => {
    fireEvent.click(await screen.findByRole("button", { name: "🖼 Gallery…" }));
    await screen.findByTestId("gallery-tile-p1");
  };
  const tile = (n: number) => within(screen.getByTestId(`gallery-tile-p${n}`)).getByRole("img") as HTMLImageElement;

  it("regenerates the ticked pictures as one job after one question, leaving GIFs out, and names what failed", async () => {
    const { api, state } = setup([item(1), item(2), item(3), item(4, { file: "ch4.gif" })]);
    await open();
    expect((screen.getByRole("button", { name: "🔄 Regenerate selected" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Select all" }));
    expect(screen.getByTestId("gallery-left-out").textContent).toContain("1 of the 4 ticked is left out");
    fireEvent.click(screen.getByRole("button", { name: "🔄 Regenerate selected (3)" }));
    expect(api.interactiveRedrawImages).not.toHaveBeenCalled();
    fireEvent.click(within(screen.getByRole("dialog", { name: "Regenerate images" })).getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(api.interactiveRedrawImages).toHaveBeenCalledWith("/books/a.epub", ["ch1.png", "ch2.png", "ch3.png"]));
    await waitFor(() => expect(screen.getByTestId("gallery-job").textContent).toContain("1 of 3 done"), { timeout: 3000 });
    // each tile shows its new picture as soon as its own file changes, the others still work
    expect(screen.getByTestId("gallery-working-p2")).toBeTruthy();
    state.items = [item(1), item(2, { stamp: "2", picture_version: 1, picture_versions: 2 }), item(3), item(4, { file: "ch4.gif" })];
    act(() => useWorkspace.setState({ currentJob: running({ progress: { total: 3, completed: 2 } }) }));
    await waitFor(() => expect(tile(2).src).toBe("http://x/ch2.png?2"), { timeout: 3000 });
    expect(screen.getByTestId("gallery-version-p2").textContent).toBe("v2 / 2");
    expect(screen.queryByTestId("gallery-working-p2")).toBeNull();
    expect(screen.getByTestId("gallery-working-p1")).toBeTruthy();
    expect(screen.getByTestId("gallery-job").textContent).toContain("2 of 3 done");
    fireEvent.click(screen.getByRole("button", { name: "⏹ Stop" }));
    expect(api.stopJob).toHaveBeenCalledWith("j9", true);
    // the last event is ahead of the polling: the count never goes back
    act(() => useWorkspace.setState({ currentJob: null }));
    expect(screen.getByTestId("gallery-job").textContent).toContain("2 of 3 done");
    const failed = running({ state: "failed", error: "2 of 3 pictures regenerated, 1 failed (ch3.png: refused)" });
    api.jobs.mockImplementation(async () => ({ current: null, queue: [], history: [failed] }));
    act(() => useWorkspace.setState({ currentJob: null }));
    await waitFor(() => expect(screen.getByTestId("gallery-notice").textContent).toContain("ch3.png: refused"), { timeout: 3000 });
    expect(screen.queryByTestId("gallery-job")).toBeNull();
  });

  it("fixes the ticked pictures with the one text of the Fix window and deletes them after asking", async () => {
    const { api } = setup([item(1), item(2)]);
    await open();
    fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Select all" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete selected" }));
    const dialog = screen.getByRole("dialog", { name: "Delete Images" });
    expect(dialog.textContent).toContain("Delete 2 image(s)?");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    fireEvent.click(screen.getByRole("button", { name: "🛠 Fix selected (2)…" }));
    expect(screen.getByRole("dialog", { name: "Fix 2 images" })).toBeTruthy();
    const text = await screen.findByLabelText("Fix text") as HTMLTextAreaElement;
    await waitFor(() => expect(text.value).toBe("Fix the hands."));
    fireEvent.click(screen.getByRole("button", { name: "🛠 Fix" }));
    await waitFor(() => expect(api.interactiveRedrawImages).toHaveBeenCalledWith("/books/a.epub", ["ch1.png", "ch2.png"], { prompt: "Fix the hands.", preset: "Hands" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Fix 2 images" })).toBeNull());
  });

  it("shows a picture redrawn by a job that was not started here, in the tile and in the open viewer", async () => {
    const { state } = setup([item(1), item(2)]);
    act(() => useWorkspace.setState({ currentJob: running({ id: "else", kind: "translate", progress: {} }) }));
    await open();
    fireEvent.click(tile(1));
    expect((screen.getByTestId("viewer-picture") as HTMLImageElement).src).toBe("http://x/ch1.png?1");
    state.items = [item(1, { stamp: "2" }), item(2)];
    act(() => useWorkspace.setState({ currentJob: null }));
    await waitFor(() => expect((screen.getByTestId("viewer-picture") as HTMLImageElement).src).toBe("http://x/ch1.png?2"), { timeout: 3000 });
    expect(tile(1).src).toBe("http://x/ch1.png?2");
    expect(tile(2).src).toBe("http://x/ch2.png?1");
  });

  it("takes over a picture job of this book that already runs when the page opens, not another book's", async () => {
    setup([item(1)]);
    const books = [{ id: "a", path: "/books/a.epub", output_folder: "/out/a" }] as unknown as ReturnType<typeof useWorkspace.getState>["books"];
    act(() => useWorkspace.setState({ books, currentJob: running({ id: "other", inputs: ["/out/b"] }) }));
    await open();
    expect(screen.queryByTestId("gallery-job")).toBeNull();
    act(() => useWorkspace.setState({ currentJob: running({ inputs: ["/out/a"] }) }));
    expect(screen.getByTestId("gallery-job").textContent).toContain("Regenerating the pictures: 1 of 3 done");
    // which pictures it draws is not known here: none can be deleted under it
    fireEvent.click(tile(1));
    const dialogs = screen.getAllByRole("dialog");
    expect((within(dialogs[dialogs.length - 1]).getByRole("button", { name: "🗑 Delete" }) as HTMLButtonElement).disabled).toBe(true);
    act(() => useWorkspace.setState({ books: [] }));
  });

  it("does not put back the list from before an edit when a slower reading answers after it", async () => {
    const { api } = setup([item(1)]);
    await screen.findByTestId("card-Mira");
    let answer: (r: InteractiveReferences) => void = () => undefined;
    api.interactiveReferences.mockImplementationOnce(() => new Promise((r) => { answer = r; }));
    act(() => useWorkspace.setState({ currentJob: running({ id: "run", kind: "translate" }) }));
    act(() => useWorkspace.setState({ currentJob: null }));   // the run ended: the cards are read again
    const added = { ...refs, characters: [...refs.characters, { ...refs.characters[0], name: "Newcomer" }] };
    api.editInteractiveReferences.mockImplementation(async () => added);
    api.interactiveReferences.mockImplementation(async () => added);
    fireEvent.click(screen.getByRole("button", { name: ADD_CHARACTER_LABEL }));
    fireEvent.change(screen.getByLabelText("Character name"), { target: { value: "Newcomer" } });
    fireEvent.click(screen.getByRole("button", { name: "Add" }));
    await screen.findByTestId("card-Newcomer");
    await act(async () => answer(refs));
    expect(screen.getByTestId("card-Newcomer")).toBeTruthy();
  });
});

describe("Loading and the art style crop", () => {
  it("shows the loading display at once and opens Pick characters without a Save until the list is there", async () => {
    const api = makeApi();
    let answer: (r: InteractiveReferences) => void = () => undefined;
    api.interactiveReferences.mockImplementation(() => new Promise((r) => { answer = r; }));
    useSettings.setState({ api: api as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    expect(screen.getByTestId("interactive-loading").textContent).toContain("Loading characters…");
    fireEvent.click(screen.getByRole("button", { name: "☑ Pick characters…" }));
    const save = () => screen.getByRole("button", { name: "💾 Save" }) as HTMLButtonElement;
    expect(save().disabled).toBe(true);
    expect(screen.getByTestId("pick-loading").textContent).toContain("Loading characters…");
    fireEvent.change(screen.getByLabelText("Search names"), { target: { value: "ka" } });
    await act(async () => answer({ ...refs, glossary_note: "Characters from: glossary.csv" }));
    expect(save().disabled).toBe(false);
    expect([...screen.getByTestId("pick-list").querySelectorAll("label")].map((l) => l.textContent)).toEqual(["Kael"]);
    expect(screen.queryByTestId("interactive-loading")).toBeNull();
    expect(screen.getByTestId("glossary-note").textContent).toBe("Characters from: glossary.csv");
    fireEvent.click(save());
    // the ticks of the names the search hides are kept
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "set_pick", names: ["Mira"] }));
  });

  it("builds every card of a long list, a slice at a time", async () => {
    const api = makeApi();
    const many = Array.from({ length: 35 }, (_, i) => ({ ...refs.characters[0], name: `C${i}` }));
    api.interactiveReferences.mockImplementation(async () => ({ ...refs, characters: many }));
    useSettings.setState({ api: api as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    await screen.findByTestId("card-C0");
    await screen.findByTestId("card-C34");
    expect(shareRefs(refs, { ...refs, characters: [{ ...refs.characters[0] }] }).characters[0]).toBe(refs.characters[0]);
  });

  it("crops the art style picture and shows the cropped part", async () => {
    const found: InteractiveStylePicture = { available: true, name: "halgakos.png", key: "builtin:halgakos.png", box: null, stamp: "7", width: 800, height: 1000 };
    const crop = vi.fn(async (_f: string, _c: string, box: CropBox | null) => ({ ...found, box }));
    const api = {
      ...makeApi(),
      interactiveStylePicture: vi.fn(async () => found),
      interactiveStyleCrop: crop,
      interactiveStylePictureUrl: vi.fn((_f: string, choice: string, cropped: boolean, v: string) => `http://x/style/${choice}/${cropped ? "crop" : "whole"}/${v}`),
    };
    useSettings.setState({ api: api as unknown as Api, config: { interactive_images_style_reference: "halgakos_human" }, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    const button = await screen.findByRole("button", { name: "✂ Crop…" }) as HTMLButtonElement;
    await waitFor(() => expect(button.disabled).toBe(false));
    fireEvent.click(button);
    if (!window.PointerEvent) vi.stubGlobal("PointerEvent", MouseEvent);   // jsdom has none
    const frame = screen.getByTestId("crop-frame");
    frame.getBoundingClientRect = () => ({ left: 0, top: 0, right: 400, bottom: 500, width: 400, height: 500, x: 0, y: 0, toJSON: () => "" });
    expect((within(frame).getByRole("img") as HTMLImageElement).src).toBe("http://x/style/halgakos_human/whole/7");
    fireEvent.pointerDown(screen.getByTestId("crop-handle-se"), { button: 0, clientX: 400, clientY: 500 });
    fireEvent.pointerMove(window, { clientX: 200, clientY: 250 });
    fireEvent.pointerUp(window);
    fireEvent.pointerDown(screen.getByTestId("crop-selection"), { button: 0, clientX: 10, clientY: 10 });
    fireEvent.pointerMove(window, { clientX: 110, clientY: 10 });
    fireEvent.pointerUp(window);
    expect(screen.getByTestId("crop-size").textContent).toBe("400 × 500 px");
    fireEvent.click(screen.getByRole("button", { name: "💾 Save" }));
    await waitFor(() => expect(crop).toHaveBeenCalledWith("/books/a.epub", "halgakos_human", [0.25, 0, 0.75, 0.5]));
    expect((await screen.findByTestId("style-cropped")).textContent).toBe("Cropped");
    expect(document.querySelector('img[src^="http://x/style/halgakos_human/crop/7"]')).toBeTruthy();
    // Reset selects the whole picture: no crop is stored
    fireEvent.click(button);
    fireEvent.click(within(screen.getByRole("dialog", { name: "Crop the art style picture" })).getByRole("button", { name: "Reset" }));
    fireEvent.click(screen.getByRole("button", { name: "💾 Save" }));
    await waitFor(() => expect(crop).toHaveBeenLastCalledWith("/books/a.epub", "halgakos_human", null));
  });

  it("keeps the crop inside the picture", () => {
    expect(moveCrop([0.5, 0.5, 1, 1], 0.3, -0.9)).toEqual([0.5, 0, 1, 0.5]);
    expect(resizeCrop([0.2, 0.2, 0.8, 0.8], "nw", -1, 0.1).map((v) => Math.round(v * 100))).toEqual([0, 30, 80, 80]);
    expect(resizeCrop([0.2, 0.2, 0.8, 0.8], "e", -1, 0)[2]).toBeCloseTo(0.23);
  });
});

describe("Replace art and the art style viewer", () => {
  const replaceRefs = (hasBook: boolean, hasGenerated: boolean): InteractiveReferences => ({
    ...refs,
    style: ["references/style_1.png"],
    book_images: hasBook ? ["images/cover.png", "images/scene.png"] : [],
    replace_art: {
      choices: [
        { value: "own", label: "Your own image…", tip: "Pick a picture file of your own" },
        { value: "book", label: "From the book's images…", tip: "book" },
        { value: "generated", label: "From generated images…", tip: "generated" },
      ],
      has_book: hasBook,
      has_generated: hasGenerated,
      note: [hasBook ? "" : "This book has no pictures of its own", hasGenerated ? "" : "No generated images yet"].filter(Boolean).join("\n"),
      generated: hasGenerated ? [{ rel: "Glossarion_0003_1.png", caption: "Ch. 3 · Mira" }, { rel: "references/mira_2.png", caption: "Mira (uniform)" }] : [],
    },
  });
  function setupReplace(r: InteractiveReferences) {
    const api = { ...makeApi(), interactiveReferences: vi.fn(async () => r), editInteractiveReferences: vi.fn(async () => r) };
    useSettings.setState({ api: api as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    return api;
  }

  it("greys out a choice with no pictures and says why", async () => {
    setupReplace(replaceRefs(false, false));
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Mira" }));
    expect(screen.getByTestId("replace-art-Mira").textContent).toBe(REPLACE_ART_LABEL);
    fireEvent.click(screen.getByTestId("replace-art-menu-Mira"));
    expect((screen.getByRole("menuitem", { name: "Your own image…" }) as HTMLButtonElement).disabled).toBe(false);
    expect((screen.getByRole("menuitem", { name: "From the book's images…" }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("menuitem", { name: "From generated images…" }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByTestId("replace-art-note-Mira").textContent).toBe("This book has no pictures of its own\nNo generated images yet");
  });

  it("replaces the art with your own image, the book's or generated ones through one picker", async () => {
    const api = setupReplace(replaceRefs(true, true));
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Mira" }));
    // your own image: the typed path
    fireEvent.change(screen.getByLabelText("Picture path Mira"), { target: { value: "C:/pics/mira.png" } });
    fireEvent.click(screen.getByTestId("replace-art-Mira"));
    fireEvent.click(screen.getByRole("menuitem", { name: "Your own image…" }));
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({
      folder: "/books/a.epub", action: "replace_art", name: "Mira", source: "own", paths: ["C:/pics/mira.png"],
    }));
    // the book's images: the shared picker, two ticked
    fireEvent.click(screen.getByTestId("replace-art-menu-Mira"));
    fireEvent.click(screen.getByRole("menuitem", { name: "From the book's images…" }));
    expect(screen.getByRole("dialog", { name: replaceArtPickerTitle("book", "Mira") })).toBeTruthy();
    expect(replaceArtPickerTitle("book", "Mira")).toBe("Replace Mira's art: the book's images");
    fireEvent.click(screen.getByTestId("replace-pick-images/cover.png"));
    fireEvent.click(screen.getByTestId("replace-pick-images/scene.png"));
    fireEvent.click(screen.getByTestId("replace-art-use"));
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({
      folder: "/books/a.epub", action: "replace_art", name: "Mira", source: "book", rels: ["images/cover.png", "images/scene.png"],
    }));
    // generated images: the same picker; a double-click uses that one at once
    fireEvent.click(screen.getByTestId("replace-art-menu-Mira"));
    fireEvent.click(screen.getByRole("menuitem", { name: "From generated images…" }));
    expect(screen.getByRole("dialog", { name: "Replace Mira's art: generated images" })).toBeTruthy();
    fireEvent.doubleClick(screen.getByTestId("replace-pick-references/mira_2.png"));
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({
      folder: "/books/a.epub", action: "replace_art", name: "Mira", source: "generated", rels: ["references/mira_2.png"],
    }));
    expect(screen.queryByTestId("replace-art-picker")).toBeNull();
  });

  it("asks for reference sheets after Replace art, and crops the added pictures one after another", async () => {
    const r = replaceRefs(true, true);
    const api = Object.assign(setupReplace(r), { interactiveCardSheet: vi.fn(async () => { throw new Error("A job is running"); }) });
    api.editInteractiveReferences.mockImplementation(async () => ({ ...r, added: ["references/mira_3.png", "references/mira_4.png"] }));
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Mira" }));
    const replace = () => {
      fireEvent.change(screen.getByLabelText("Picture path Mira"), { target: { value: "C:/pics/mira.png" } });
      fireEvent.click(screen.getByTestId("replace-art-Mira"));
      fireEvent.click(screen.getByRole("menuitem", { name: "Your own image…" }));
    };
    replace();
    const question = await screen.findByRole("dialog", { name: "Create reference sheet" });
    expect(question.textContent).toContain("Create a reference sheet from each of these 2 pictures of Mira?\n\nThis sends 2 image requests to your image model. The sheets replace the pictures; ◀ Previous brings them back.");
    fireEvent.click(within(question).getByRole("button", { name: "Yes" }));
    const crop = () => screen.getByRole("dialog", { name: "Crop the picture" });
    expect(crop().textContent).toContain("(1 / 2)");
    // the first one: its left half
    const frame = screen.getByTestId("crop-frame");
    vi.spyOn(frame, "getBoundingClientRect").mockReturnValue({ width: 100, height: 100 } as DOMRect);
    fireEvent.pointerDown(screen.getByTestId("crop-handle-e"), { button: 0, clientX: 100, clientY: 50 });
    fireEvent.pointerMove(window, { clientX: 50, clientY: 50 });
    fireEvent.pointerUp(window);
    fireEvent.click(within(crop()).getByRole("button", { name: "OK" }));
    await waitFor(() => expect(crop().textContent).toContain("(2 / 2)"));
    expect(within(crop()).getByRole("img").getAttribute("src")).toBe("http://x/references/mira_4.png");
    fireEvent.click(within(crop()).getByRole("button", { name: "OK" }));
    await waitFor(() => expect(api.interactiveCardSheet).toHaveBeenCalledWith("/books/a.epub", "Mira",
      [{ rel: "references/mira_3.png", box: [0, 0, 0.5, 1] }, { rel: "references/mira_4.png", box: null }]));
    expect(screen.queryByTestId("crop-frame")).toBeNull();
    // No: the pictures stay the art
    replace();
    fireEvent.click(within(await screen.findByRole("dialog", { name: "Create reference sheet" })).getByRole("button", { name: "No" }));
    expect(screen.queryByTestId("crop-frame")).toBeNull();
    expect(api.interactiveCardSheet).toHaveBeenCalledTimes(1);
  });

  it("opens the art style pictures in the in-app viewer", async () => {
    setupReplace(replaceRefs(true, true));
    // the built-in picture
    const builtin = await screen.findByAltText("Halgakos (human)");
    expect(builtin.getAttribute("title")).toBe("Halgakos (human)\nClick to open");
    fireEvent.click(builtin);
    expect(screen.getByTestId("viewer-title").textContent).toBe("Halgakos (human)");
    expect(screen.getByTestId("viewer-picture").getAttribute("src")).toBe("http://x/builtin/halgakos_human");
    fireEvent.keyDown(window, { key: "Escape" });
    // your art-style pictures
    fireEvent.click(screen.getByAltText("references/style_1.png"));
    expect(screen.getByTestId("viewer-title").textContent).toBe("references/style_1.png");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("viewer-title")).toBeNull();
  });

  it("opens the book's chosen picture in the viewer; another book picture is chosen", async () => {
    const r = { ...replaceRefs(true, true), style_book: "images/cover.png" };
    useSettings.setState({ config: { interactive_images_style_reference: "book" } });
    const api = { ...makeApi(), interactiveReferences: vi.fn(async () => r), editInteractiveReferences: vi.fn(async () => r) };
    useSettings.setState({ api: api as unknown as Api, config: { interactive_images_style_reference: "book" }, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    const scene = await screen.findByAltText("images/scene.png");
    expect(scene.getAttribute("title")).toBe("images/scene.png\nClick to use this picture");
    fireEvent.click(scene);
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "set_style_book", rel: "images/scene.png" }));
    expect(screen.getByAltText("images/cover.png").getAttribute("title")).toBe("images/cover.png\nClick to open");
    fireEvent.click(screen.getByAltText("images/cover.png"));
    expect(screen.getByTestId("viewer-title").textContent).toBe("images/cover.png");
  });

  it("uses a generated picture as the art style, picked through the shared picker", async () => {
    const r = { ...replaceRefs(true, true), style_generated: "references/mira_2.png" };
    const api = { ...makeApi(), interactiveReferences: vi.fn(async () => r), editInteractiveReferences: vi.fn(async () => r) };
    useSettings.setState({ api: api as unknown as Api, config: { interactive_images_style_reference: "generated" }, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    // its thumbnail opens the viewer on the generated pictures
    const thumb = await screen.findByAltText("Mira (uniform)");
    expect(thumb.getAttribute("title")).toBe("Mira (uniform)\nreferences/mira_2.png\nClick to open");
    fireEvent.click(thumb);
    expect(screen.getByTestId("viewer-title").textContent).toBe("Mira (uniform)");
    fireEvent.keyDown(window, { key: "Escape" });
    // 🖼 Choose picture…: the shared picker, one picture, the current one ticked
    fireEvent.click(screen.getByTestId("style-generated-choose"));
    expect(screen.getByTestId("style-generated-choose").textContent).toBe(STYLE_GENERATED_CHOOSE);
    expect(screen.getByRole("dialog", { name: STYLE_GENERATED_PICKER_TITLE })).toBeTruthy();
    expect(screen.getByTestId("replace-pick-references/mira_2.png").getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(screen.getByTestId("replace-pick-Glossarion_0003_1.png"));
    expect(screen.getByTestId("replace-pick-references/mira_2.png").getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(screen.getByTestId("replace-art-use"));
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenCalledWith({
      folder: "/books/a.epub", action: "set_style_generated", rel: "Glossarion_0003_1.png",
    }));
  });

  it("says when the book has no generated pictures for the art style", async () => {
    const r = { ...replaceRefs(true, false), style_generated: null };
    const api = { ...makeApi(), interactiveReferences: vi.fn(async () => r), editInteractiveReferences: vi.fn(async () => r) };
    useSettings.setState({ api: api as unknown as Api, config: { interactive_images_style_reference: "generated" }, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    expect((await screen.findByTestId("style-generated-none")).textContent).toBe(STYLE_GENERATED_NONE);
    expect(screen.queryByTestId("style-generated-choose")).toBeNull();
  });
});

describe("Characters layout", () => {
  it("puts Which Characters, Pick characters and the art style left, the cards, their search and Add character right", async () => {
    useSettings.setState({ api: makeApi() as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel whichCharacters={{ title: "Which Characters", rows: <div data-testid="which-row">Max Characters</div> }} />);
    const cards = await screen.findByTestId("characters-cards-column");
    const settings = screen.getByTestId("characters-settings-column");
    const which = screen.getByTestId("which-characters");
    expect(settings.contains(which)).toBe(true);
    expect(which.textContent).toContain("Which Characters");
    expect(which.contains(screen.getByTestId("which-row"))).toBe(true);
    expect(which.contains(screen.getByRole("button", { name: "☑ Pick characters…" }))).toBe(true);
    expect(which.contains(screen.getByTestId("pick-state"))).toBe(true);
    expect(settings.contains(screen.getByLabelText("Art style reference"))).toBe(true);
    expect(cards.contains(screen.getByTestId("card-Mira"))).toBe(true);
    expect(cards.contains(screen.getByLabelText("Search characters"))).toBe(true);
    expect(cards.contains(screen.getByRole("button", { name: ADD_CHARACTER_LABEL }))).toBe(true);
    expect(settings.contains(screen.getByTestId("card-Mira"))).toBe(false);
  });

  it("shows the Which Characters settings before a book is open", () => {
    useSettings.setState({ api: makeApi() as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "", currentJob: null });
    render(<InteractiveImagesPanel whichCharacters={{ title: "Which Characters", rows: <div data-testid="which-row">Max Characters</div> }} />);
    expect(screen.getByTestId("which-row")).toBeTruthy();
    expect(screen.getByText("Open a book in the library first.")).toBeTruthy();
  });
});

describe("Selecting several cards", () => {
  const ch = (name: string, source = "generated", drawn = false) => ({ name, profile: "Tall.", profile_source: source, profile_updated: "", user_images: [] as string[],
    drawn_images: drawn ? [`references/${name}.png`] : [] as string[], has_drawn_art: drawn, additional_sheets: [] as number[] });
  const multiRefs: InteractiveReferences = { ...refs, characters: [ch("Mira"), ch("Kael", "edited"), ch("Tomas", "generated", true)] };
  const job = (state: JobInfo["state"]): JobInfo => ({ id: "j9", kind: "interactive_images_references", inputs: [], state, phase: "",
    error: null, outputs: [], progress: {}, created: 0, started: 0, finished: null, question: null });

  it("orders, ranges and labels like PySide6", () => {
    expect(selectionInOrder(["Mira", "Kael", "Tomas"], ["tomas", "Mira", "Gone"])).toEqual(["Mira", "Tomas"]);
    expect(rangeSelection(["a", "b", "c", "d"], "d", "b")).toEqual(["b", "c", "d"]);
    expect(rangeSelection(["a", "b"], "zz", "b")).toEqual(["b"]);
    expect(rangeSelection(["a", "b"], "a", "zz")).toEqual([]);
    expect(editedProfileNames(multiRefs.characters, ["Mira", "Kael"])).toEqual(["Kael"]);
    expect(batchButtonText("Generate art", 1)).toBe("Generate art");
    expect(batchButtonText("Generate art", 3)).toBe("Generate art (3)");
  });

  function setup() {
    const api = {
      ...makeApi(),
      interactiveReferences: vi.fn(async () => multiRefs),
      interactiveGenerate: vi.fn(async () => job("running")),
      interactiveGenerateMissing: vi.fn(async () => job("running")),
      stopJob: vi.fn(async () => job("stopping")),
      jobs: vi.fn(async (): Promise<JobsSnapshot> => ({ current: job("running"), queue: [], history: [] })),
    };
    useSettings.setState({ api: api as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    return api;
  }

  it("Ctrl click and Shift click select, the buttons count them and Generate art runs all at once", async () => {
    const api = setup();
    const row = async (n: string) => await screen.findByTestId(`card-row-${n}`);
    fireEvent.click(await row("Mira"), { ctrlKey: true });
    expect(screen.getByTestId("selection-text").textContent).toContain("1 selected");
    fireEvent.click(await row("Tomas"), { shiftKey: true });
    expect(screen.getByTestId("selection-text").textContent).toContain("3 selected");
    expect(screen.getByTestId("generate-art-Mira").textContent).toBe("Generate art (3)");
    expect(screen.getByTestId("generate-profile-Kael").textContent).toBe("Regenerate profile (3)");
    expect(screen.getByTestId("generate-art-Tomas").textContent).toBe("Regenerate art (3)");
    fireEvent.click(screen.getByTestId("generate-art-Kael"));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Regenerate art" })).getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(api.interactiveGenerate).toHaveBeenCalledWith("/books/a.epub", ["Mira", "Kael", "Tomas"], "art"));
    expect(screen.getByTestId("card-status-Tomas").textContent).toBe("working…");
  });

  it("the bar ticks all or none and asks once for one job over the ticked characters; the ticks stay", async () => {
    const api = setup();
    const bar = await screen.findByTestId("selection-bar");
    const button = (name: string) => within(bar).getByRole("button", { name }) as HTMLButtonElement;
    expect(screen.getByTestId("selection-text").textContent).toBe("0 selected");
    expect(button("Regenerate profiles (0)").disabled && button("Regenerate art (0)").disabled && button("Regenerate both (0)").disabled).toBe(true);
    // Select all reaches the folded cards; the Narrator box is another one
    fireEvent.click(button("Select all"));
    expect(screen.getByTestId("selection-text").textContent).toBe("3 selected");
    expect((screen.getByLabelText("Narrator of Mira") as HTMLInputElement).checked).toBe(false);
    fireEvent.click(button("Regenerate both (3)"));
    const dialog = screen.getByRole("dialog", { name: "Regenerate profiles and art" });
    expect(dialog.textContent).toContain("the 3 selected characters");
    expect(dialog.textContent).toContain("1 of these profiles is your own text and will be replaced: Kael");
    // No has the focus, and Escape is No
    expect(document.activeElement).toBe(within(dialog).getByRole("button", { name: "No" }));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(api.interactiveGenerate).not.toHaveBeenCalled();
    fireEvent.click(button("Regenerate both (3)"));
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(api.interactiveGenerate).toHaveBeenCalledWith("/books/a.epub", ["Mira", "Kael", "Tomas"], "both"));
    expect(api.interactiveGenerate).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(button("Regenerate art (3)").disabled).toBe(true));
    // each finished character reads the cards again; the ticks survive it
    const loads = api.interactiveReferences.mock.calls.length;
    api.jobs.mockResolvedValue({ current: { ...job("running"), progress: { completed: 1, total: 3 } }, queue: [], history: [] });
    await waitFor(() => expect(api.interactiveReferences.mock.calls.length).toBe(loads + 1), { timeout: 3000 });
    expect(screen.getByTestId("cards-job").textContent).toBe("Working on 3 selected characters… 1 of 3 done");
    expect(screen.getByTestId("selection-text").textContent).toBe("3 selected");
    // two more finish, and the older answer comes last: the newer one stays
    let late: (r: InteractiveReferences) => void = () => undefined;
    const drawn = (n: number) => ({ ...multiRefs, characters: multiRefs.characters.map((c, i) => (i < n ? { ...c, version_count: 2, version_text: `v2 / 2 of ${n}` } : c)) });
    api.interactiveReferences.mockImplementationOnce(() => new Promise((r) => { late = r; })).mockImplementationOnce(async () => drawn(3));
    act(() => useWorkspace.setState({ currentJob: { ...job("running"), progress: { completed: 2, total: 3 } } }));
    act(() => useWorkspace.setState({ currentJob: { ...job("running"), progress: { completed: 3, total: 3 } } }));
    await waitFor(() => expect(screen.getByTestId("version-Tomas").textContent).toBe("v2 / 2 of 3"));
    await act(async () => late(drawn(2)));
    expect(screen.getByTestId("version-Tomas").textContent).toBe("v2 / 2 of 3");
    act(() => useWorkspace.setState({ currentJob: null }));
    fireEvent.click(screen.getByTestId("references-stop"));
    expect(api.stopJob).toHaveBeenCalledWith("j9", true);
    // stopped: the character whose new art is there says done, the others stopped
    api.interactiveReferences.mockResolvedValue({ ...multiRefs, characters: multiRefs.characters.map((c) => (c.name === "Mira" ? { ...c, version_count: 2 } : c)) });
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [job("stopped")] });
    await waitFor(() => expect(screen.getByTestId("card-status-Kael").textContent).toBe("stopped"), { timeout: 3000 });
    await waitFor(() => expect(screen.getByTestId("card-status-Mira").textContent).toBe("done"));
  });

  it("Generate all missing asks its question for what is chosen, and is Stop while it runs", async () => {
    const api = setup();
    fireEvent.click(await screen.findByRole("button", { name: "Choose what to generate" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Profiles only (review first)" }));
    expect(screen.getByRole("dialog", { name: "Generate references" }).textContent).toContain("text requests to your text model");
    fireEvent.click(screen.getByRole("button", { name: "No" }));
    fireEvent.click(screen.getByTestId("generate-references"));
    expect(screen.getByRole("dialog", { name: "Generate references" }).textContent).toContain("Your own art and written profiles are kept.");
    expect(api.interactiveGenerateMissing).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(api.interactiveGenerateMissing).toHaveBeenCalledWith("/books/a.epub", "both"));
    expect((await screen.findByTestId("references-stop")).textContent).toBe("⏹ Stop generating");
  });

  it("asks once before replacing profiles that are your own text, and Select none empties it", async () => {
    const api = setup();
    fireEvent.click(await screen.findByTestId("select-Mira"));
    fireEvent.click(screen.getByTestId("select-Kael"));
    fireEvent.click(screen.getByTestId("generate-profile-Mira"));
    const dialog = await screen.findByRole("dialog", { name: "Regenerate profiles" });
    expect(api.interactiveGenerate).not.toHaveBeenCalled();
    fireEvent.click(within(dialog).getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(api.interactiveGenerate).toHaveBeenCalledWith("/books/a.epub", ["Mira", "Kael"], "profile"));
    fireEvent.click(screen.getByRole("button", { name: "Select none" }));
    expect(screen.getByTestId("selection-text").textContent).toBe("0 selected");
    expect(screen.getByTestId("generate-art-Mira").textContent).toBe("Generate art");
  });

  it("a lone Generate runs just that card", async () => {
    const api = setup();
    fireEvent.click(await screen.findByTestId("generate-art-Mira"));
    await waitFor(() => expect(api.interactiveGenerate).toHaveBeenCalledWith("/books/a.epub", ["Mira"], "art"));
    expect(screen.getByTestId("selection-text").textContent).toBe("0 selected");
  });
});

describe("Character search", () => {
  const ch = (name: string, raw_name = "") => ({ name, raw_name, profile: "Tall.", profile_source: "generated", profile_updated: "", user_images: [] as string[], drawn_images: [] as string[] });
  const cast = { ...refs, characters: [ch("Mira Vale", "미라"), ch("Kael"), ch("Tomas Vale"), ch("Hana", "하나"), ch("Old Tomas")] };
  function setup(shown: InteractiveReferences = cast) {
    const api = { ...makeApi(), interactiveReferences: vi.fn(async () => shown), interactiveGenerate: vi.fn(() => new Promise<JobInfo>(() => undefined)) };
    useSettings.setState({ api: api as unknown as Api, config: {}, state: {} });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob: null });
    render(<InteractiveImagesPanel />);
    return api;
  }
  const field = () => screen.getByLabelText("Search characters") as HTMLInputElement;
  const visible = () => screen.getAllByTestId(/^card-(?!row|art|status|version)/).filter((el) => el.dataset.card && !el.hidden).map((el) => el.dataset.card);
  const type = async (text: string, shown: string[]) => {
    fireEvent.change(field(), { target: { value: text } });
    await waitFor(() => expect(visible()).toEqual(shown));
  };

  it("matches every word, in any order, in the name and the original name only", () => {
    const c = { ...ch("Tomas Vale", "토마스"), profile: "A knight." };
    expect(["vale TOMAS", "tom", "토마", "vale 토마스"].map((q) => characterMatches(c, q))).toEqual([true, true, true, true]);
    expect(["knight", "tomas mira"].map((q) => characterMatches(c, q))).toEqual([false, false]);
  });

  it("keeps what is typed while the cards still follow the last search", async () => {
    const onSearch = vi.fn();
    const view = render(<CharacterSearch value="" onSearch={onSearch} />);
    fireEvent.change(field(), { target: { value: "ab" } });
    await waitFor(() => expect(onSearch).toHaveBeenLastCalledWith("ab"));
    // hundreds of cards are being filtered for "ab" when the next letter comes
    fireEvent.change(field(), { target: { value: "abc" } });
    view.rerender(<CharacterSearch value="ab" onSearch={onSearch} />);
    expect(field().value).toBe("abc");
    await waitFor(() => expect(onSearch).toHaveBeenLastCalledWith("abc"));
    view.rerender(<CharacterSearch value="abc" onSearch={onSearch} />);
    view.rerender(<CharacterSearch value="" onSearch={onSearch} />);
    expect(field().value).toBe("");
    expect(onSearch).toHaveBeenCalledTimes(2);
  });

  it("keeps watching the size of the cards it hides", async () => {
    let watched: string[] = [];
    vi.stubGlobal("ResizeObserver", class {
      observe(el: HTMLElement) { if (el.dataset.card) watched.push(el.dataset.card); }
      unobserve() {}
      disconnect() { watched = []; }
    });
    try {
      const api = setup();
      await screen.findByTestId("card-Old Tomas");
      await type("hana", ["Hana"]);
      // a list read again under the search brings a new card
      api.editInteractiveReferences.mockResolvedValue({ ...cast, characters: [...cast.characters, ch("Hana Two")] });
      fireEvent.click(screen.getByLabelText("Narrator of Hana"));
      await waitFor(() => expect(watched).toContain("Hana Two"));
      expect(watched).toContain("Kael");
    } finally {
      cleanup();
      vi.unstubAllGlobals();
    }
  });

  it("filters while typing, keeps the cards and their drafts, and says when nothing matches", async () => {
    setup();
    fireEvent.click(await screen.findByRole("button", { name: "Unfold Kael" }));
    fireEvent.change(await screen.findByLabelText("Profile of Kael"), { target: { value: "Short." } });
    const kael = screen.getByTestId("card-Kael");
    const list = screen.getByTestId("character-cards");
    list.scrollTop = 40;
    await type("vale", ["Mira Vale", "Tomas Vale"]);
    expect(list.scrollTop).toBe(0);
    expect(screen.getByTestId("search-count").textContent).toBe("2 of 5");
    await type("하나", ["Hana"]);
    fireEvent.change(field(), { target: { value: "zzz" } });
    expect((await screen.findByTestId("search-none")).textContent).toContain('No character matches "zzz"');
    expect(screen.queryByTestId("search-count")!.textContent).toBe("0 of 5");
    fireEvent.click(screen.getByRole("button", { name: "Clear search" }));
    await waitFor(() => expect(visible().length).toBe(5));
    expect(field().value).toBe("");
    expect(screen.queryByTestId("search-count")).toBeNull();
    expect(screen.getByTestId("card-Kael")).toBe(kael);
    expect((screen.getByLabelText("Profile of Kael") as HTMLTextAreaElement).value).toBe("Short.");
  });

  it("Ctrl+F focuses it before the settings' own search, Esc and ✕ clear it", async () => {
    setup();
    await screen.findByTestId("card-Kael");
    const settingsSearch = vi.fn();
    window.addEventListener("keydown", settingsSearch);
    try {
      fireEvent.keyDown(document.body, { key: "f", ctrlKey: true });
      expect(document.activeElement).toBe(field());
      expect(settingsSearch).not.toHaveBeenCalled();
      fireEvent.keyDown(field(), { key: "f", ctrlKey: true });
      expect(settingsSearch).toHaveBeenCalledTimes(1);
    } finally {
      window.removeEventListener("keydown", settingsSearch);
    }
    await type("hana", ["Hana"]);
    fireEvent.keyDown(field(), { key: "Escape" });
    expect([field().value, visible().length]).toEqual(["", 5]);
    await type("hana ", ["Hana"]);
    expect(field().value).toBe("hana ");
    fireEvent.click(screen.getByRole("button", { name: "Clear the character search" }));
    expect([field().value, visible().length]).toEqual(["", 5]);
  });

  it("ticks survive it: Select all and Shift ranges take the shown cards, the jobs all ticked ones", async () => {
    const api = setup();
    fireEvent.click(await screen.findByTestId("select-Kael"));
    await type("tomas", ["Tomas Vale", "Old Tomas"]);
    const count = () => screen.getByTestId("selection-text").textContent;
    expect(count()).toBe("1 selected (1 hidden)");
    // Kael, the last ticked card, is hidden: the range starts at the clicked one
    fireEvent.click(screen.getByTestId("select-Tomas Vale"), { shiftKey: true });
    fireEvent.click(screen.getByTestId("select-Old Tomas"), { shiftKey: true });
    expect(count()).toBe("3 selected (1 hidden)");   // Hana, between them, is hidden and stays unticked
    fireEvent.click(screen.getByRole("button", { name: "Select none" }));
    expect(count()).toBe("0 selected");
    fireEvent.click(screen.getByRole("button", { name: "Select all" }));
    expect(count()).toBe("2 selected");
    await type("hana", ["Hana"]);
    fireEvent.click(screen.getByRole("button", { name: "Select all" }));
    expect(count()).toBe("3 selected (2 hidden)");
    fireEvent.click(screen.getByTestId("selected-art"));
    const question = screen.getByRole("dialog", { name: "Regenerate art" });
    expect(question.textContent).toContain("the 3 selected characters");
    fireEvent.click(within(question).getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(api.interactiveGenerate).toHaveBeenCalledWith("/books/a.epub", ["Tomas Vale", "Hana", "Old Tomas"], "art"));
    await type("", ["Mira Vale", "Kael", "Tomas Vale", "Hana", "Old Tomas"]);
    expect(count()).toBe("3 selected");
  });

  it("+ Add character… goes to a card that is there, and shows a new one; both clear a search that hides them", async () => {
    const api = setup();
    await screen.findByTestId("card-Kael");
    const add = (name: string) => {
      fireEvent.click(screen.getByRole("button", { name: ADD_CHARACTER_LABEL }));
      expect((screen.getByRole("button", { name: "Add" }) as HTMLButtonElement).disabled).toBe(true);
      const input = screen.getByLabelText("Character name");
      fireEvent.change(input, { target: { value: name } });
      fireEvent.keyDown(input, { key: "Enter" });
      expect(screen.queryByRole("dialog", { name: "Add character" })).toBeNull();
    };
    await type("vale", ["Mira Vale", "Tomas Vale"]);
    add("  tomas  vale ");
    expect(visible()).toEqual(["Mira Vale", "Tomas Vale"]);
    add("KAEL");
    await waitFor(() => expect(visible().length).toBe(5));
    expect(api.editInteractiveReferences).not.toHaveBeenCalled();
    await type("vale", ["Mira Vale", "Tomas Vale"]);
    api.editInteractiveReferences.mockResolvedValue({ ...cast, characters: [...cast.characters, ch("Newcomer")], character: "Newcomer" });
    add("Newcomer");
    await waitFor(() => expect(visible()).toContain("Newcomer"));
    expect(field().value).toBe("");
    expect(api.editInteractiveReferences).toHaveBeenCalledWith({ folder: "/books/a.epub", action: "add_character", name: "Newcomer" });
    // the original name or an alias: the engine answers with its character, whose card is there
    api.editInteractiveReferences.mockResolvedValue({ ...cast, character: "Kael" });
    await type("kael", ["Kael"]);
    add("카엘");
    await waitFor(() => expect(api.editInteractiveReferences).toHaveBeenLastCalledWith({ folder: "/books/a.epub", action: "add_character", name: "카엘" }));
    await act(async () => {});
    expect([field().value, visible()]).toEqual(["kael", ["Kael"]]);
    await type("vale", ["Mira Vale", "Tomas Vale"]);
    add("The Smith");
    await waitFor(() => expect(visible().length).toBe(5));
    expect(field().value).toBe("");
    // the Enter that ends a Korean or Japanese syllable is not the one that saves
    fireEvent.click(screen.getByRole("button", { name: ADD_CHARACTER_LABEL }));
    const input = screen.getByLabelText("Character name");
    fireEvent.change(input, { target: { value: "하" } });
    fireEvent.keyDown(input, { key: "Enter", isComposing: true });
    expect(screen.getByRole("dialog", { name: "Add character" })).toBeTruthy();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(screen.queryByRole("dialog", { name: "Add character" })).toBeNull();
  });

  it("finds a card that is not built yet among hundreds at once", async () => {
    setup({ ...refs, characters: Array.from({ length: 600 }, (_, i) => ch(`Person ${i}`)) });
    await screen.findByTestId("card-Person 0");
    fireEvent.change(field(), { target: { value: "598" } });
    await waitFor(() => expect(visible()).toEqual(["Person 598"]));
  }, 20000);
});

describe("Expand Art style reference", () => {
  const job = (state: JobInfo["state"], more: Partial<JobInfo> = {}): JobInfo => ({ id: "x1", kind: "interactive_images_expand_style", inputs: ["/books/a.epub"], state,
    phase: "", error: null, outputs: [], progress: {}, created: 0, started: 0, finished: null, question: null, ...more });
  type Row = Pick<InteractiveExpandedReference, "path" | "on" | "kind">;
  const inTheApp = () => vi.mocked(isTauri).mockReturnValue(true);
  afterEach(() => { vi.mocked(isTauri).mockReturnValue(false); });
  function setup(currentJob: JobInfo | null = null, stored: Row[] = []) {
    const api = {
      ...makeApi(),
      interactiveStylePicture: vi.fn(async (_f: string, choice: string): Promise<InteractiveStylePicture> => ({ available: true, name: `${choice}.png`, stamp: "1", width: 90, height: 50 })),
      interactiveStylePictureUrl: vi.fn((_f: string, choice: string) => `http://x/style/${choice}`),
      interactiveExpandStyle: vi.fn(async () => job("running")),
      interactiveCreateSheet: vi.fn(async () => job("running", { kind: "interactive_images_create_sheet" })),
      // the engine's gallery: what each call stores
      stored: [] as Row[],
      interactiveExpandedReferences: vi.fn(async (change: { action?: string; paths?: string[]; on?: boolean } = {}): Promise<InteractiveExpandedReferences> => {
        const of = (r: Row) => !!change.paths?.includes(r.path);
        if (change.action === "add") api.stored = [...api.stored, ...change.paths!.map((path): Row => ({ path, on: true, kind: "own" }))];
        if (change.action === "set_on") api.stored = api.stored.map((r) => (of(r) ? { ...r, on: !!change.on } : r));
        if (change.action === "remove") api.stored = api.stored.filter((r) => !of(r));
        return {
          items: api.stored.map((r) => ({ ...r, label: r.kind, available: true, name: r.path.split("/").pop(), key: r.path, stamp: "1", box: null, width: 160, height: 90 })),
          settings: { interactive_images_style_reference_expanded: api.stored, interactive_images_style_reference_expanded_path: api.stored.find((r) => r.on)?.path ?? "" },
        };
      }),
      interactiveStyleCrop: vi.fn(async (): Promise<InteractiveStylePicture> => ({ available: true })),
      interactiveSavePicture: vi.fn(async (_src: string, target: string) => ({ path: target })),
      stopJob: vi.fn(async () => job("stopping")),
      jobs: vi.fn(async (): Promise<JobsSnapshot> => ({ current: job("running"), queue: [], history: [] })),
    };
    api.stored = stored;
    useSettings.setState({ api: api as unknown as Api, state: {},
      config: { interactive_images_style_reference: stored.length ? "expanded" : "halgakos_human", interactive_images_style_reference_expanded: stored } });
    useWorkspace.setState({ activeBookPath: "/books/a.epub", currentJob, books: [] });
    render(<InteractiveImagesPanel />);
    return api;
  }

  it("asks, runs as a job, and the new picture is selected, listed and shown", async () => {
    const api = setup();
    const button = (await screen.findByTestId("style-expand")) as HTMLButtonElement;
    await waitFor(() => expect(button.disabled).toBe(false));
    fireEvent.click(button);
    expect(screen.getByRole("dialog", { name: "Expand Art style reference" }).textContent).toContain("Each picture is 1 image request to your image model. The new pictures are added to your expanded references, which take turns as the art style.");
    expect(api.interactiveExpandStyle).not.toHaveBeenCalled();
    const count = screen.getByLabelText("Pictures to draw:") as HTMLInputElement;
    expect(count.value).toBe("1");
    fireEvent.change(count, { target: { value: "3" } });
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(api.interactiveExpandStyle).toHaveBeenCalledWith("/books/a.epub", 3));
    expect((await screen.findByTestId("style-expand-note")).textContent).toContain("Drawing the expanded art style reference");
    api.stored = [{ path: "/out/art_style_expanded_1.png", on: true, kind: "expanded" }];
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [job("done", { outputs: ["/out/art_style_expanded_1.png"] })] });
    await waitFor(() => expect(useSettings.getState().config).toMatchObject({
      interactive_images_style_reference: "expanded", interactive_images_style_reference_expanded_path: "/out/art_style_expanded_1.png",
    }), { timeout: 3000 });
    expect(screen.getByLabelText("Art style reference").textContent).toContain("Expanded reference");
    await waitFor(() => expect(document.querySelector('img[src="http://x/style/expanded"]')).toBeTruthy());
    expect((await screen.findByTestId("expanded-summary")).textContent).toBe("1 picture, 1 in rotation");
  });

  it("creates a reference sheet of your picture: asked, Stop on its button, in the gallery and the choice stays", async () => {
    const api = setup();
    inTheApp();
    vi.mocked(pickPaths).mockResolvedValueOnce(["C:\\art\\hero.png"]);
    const button = (await screen.findByTestId("style-sheet")) as HTMLButtonElement;
    expect(button.textContent).toBe("📋 Create Reference sheet");
    expect(button.nextElementSibling).toBe(screen.getByTestId("style-expand"));
    fireEvent.click(button);
    const dialog = await screen.findByRole("dialog", { name: "Create Reference sheet" });
    expect(dialog.textContent).toContain("Create a reference sheet of the character in this picture?\n\nhero.png\n\nThis sends 1 image request");
    api.jobs.mockResolvedValue({ current: job("running", { kind: "interactive_images_create_sheet" }), queue: [], history: [] });
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(api.interactiveCreateSheet).toHaveBeenCalledWith("/books/a.epub", "C:\\art\\hero.png"));
    expect((await screen.findByTestId("style-sheet-stop")).textContent).toBe("⏹ Stop");
    expect((screen.getByTestId("style-expand") as HTMLButtonElement).disabled).toBe(true);
    api.stored = [{ path: "/out/a.png", on: true, kind: "expanded" }, { path: "/out/reference_sheet_1.png", on: false, kind: "sheet" }];
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [job("done", { kind: "interactive_images_create_sheet", outputs: ["/out/reference_sheet_1.png"] })] });
    await waitFor(() => expect(screen.getByTestId("style-expand-note").textContent).toContain("Tick it there to use it in the rotation"), { timeout: 3000 });
    expect(useSettings.getState().config.interactive_images_style_reference).toBe("halgakos_human");
    // the gallery is reached from any choice, and from the note; Escape closes it
    expect((await screen.findByTestId("expanded-summary")).textContent).toBe("2 pictures, 1 in rotation");
    fireEvent.click(screen.getByRole("button", { name: "Open the gallery" }));
    expect(screen.getByRole("dialog", { name: "Expanded references" })).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "Expanded references" })).toBeNull();
  });

  it("a Stop that came after the picture still shows it, and a failure says what was not done", async () => {
    const api = setup();
    const button = (await screen.findByTestId("style-expand")) as HTMLButtonElement;
    await waitFor(() => expect(button.disabled).toBe(false));
    fireEvent.click(button);
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    await screen.findByTestId("style-expand-stop");
    api.stored = [{ path: "/out/art_style_expanded_1.png", on: true, kind: "expanded" }];
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [job("stopped", { outputs: ["/out/art_style_expanded_1.png"] })] });
    await waitFor(() => expect(screen.getByTestId("style-expand-note").textContent).toContain("in your expanded references"), { timeout: 3000 });
    expect(useSettings.getState().config).toMatchObject({ interactive_images_style_reference: "expanded", interactive_images_style_reference_expanded: api.stored });
    api.interactiveExpandStyle.mockResolvedValueOnce(job("running", { id: "second" }));
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [job("failed", { id: "second", error: "no model" })] });
    await waitFor(() => expect((screen.getByTestId("style-expand") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByTestId("style-expand"));
    fireEvent.click(screen.getByRole("button", { name: "Yes" }));
    await waitFor(() => expect(screen.getByTestId("style-expand-note").textContent).toBe("The art style reference was not expanded: no model"), { timeout: 3000 });
    expect(screen.queryByRole("button", { name: "Open the gallery" })).toBeNull();
  });

  it("the gallery ticks, adds, crops, removes and opens the pictures; the viewer saves the original", async () => {
    const api = setup(null, [{ path: "/out/a.png", on: true, kind: "expanded" }, { path: "/out/s.png", on: false, kind: "sheet" }]);
    inTheApp();
    const open = await screen.findByTestId("expanded-open");
    expect(open.textContent).toBe("🖼 Expanded references…");
    fireEvent.click(open);
    const gallery = screen.getByRole("dialog", { name: "Expanded references" });
    expect(within(gallery).getByTestId("expanded-count").textContent).toBe("2 pictures, 1 in rotation");
    const tile = (name: string) => within(gallery).getByTestId(`expanded-tile-${name}`);
    fireEvent.click(within(tile("s.png")).getByRole("checkbox", { name: "Use in rotation" }));
    await waitFor(() => expect(within(gallery).getByTestId("expanded-count").textContent).toBe("2 pictures, 2 in rotation"));
    expect((within(gallery).getByRole("button", { name: "Select all" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(within(gallery).getByRole("button", { name: "Select none" }));
    await waitFor(() => expect(api.interactiveExpandedReferences).toHaveBeenCalledWith({ action: "set_on", paths: ["/out/a.png", "/out/s.png"], on: false }));
    vi.mocked(pickPaths).mockResolvedValueOnce(["/mine/x.png"]);
    fireEvent.click(within(gallery).getByRole("button", { name: "📁 Add pictures…" }));
    await waitFor(() => expect(tile("x.png")).toBeTruthy());
    fireEvent.click(within(tile("a.png")).getByRole("button", { name: "Remove" }));
    await waitFor(() => expect(within(gallery).getByTestId("expanded-note").textContent).toBe("Removed from the list. The file stays in the book's folder."));
    expect(within(gallery).queryByTestId("expanded-tile-a.png")).toBeNull();
    expect(useSettings.getState().config.interactive_images_style_reference_expanded).toEqual(api.stored);
    fireEvent.click(within(tile("x.png")).getByRole("button", { name: "✂ Crop…" }));
    fireEvent.click(within(screen.getByRole("dialog", { name: "Crop the art style picture" })).getByRole("button", { name: "💾 Save" }));
    await waitFor(() => expect(api.interactiveStyleCrop).toHaveBeenCalledWith("/books/a.epub", "expanded:/mine/x.png", null));

    fireEvent.click(within(tile("s.png")).getByRole("img"));
    expect(screen.getByTestId("viewer-title").textContent).toBe("s.png (1 / 2)");
    vi.mocked(pickSavePath).mockResolvedValueOnce("/desk/s.png");
    fireEvent.click(screen.getByRole("button", { name: "💾 Save image…" }));
    await waitFor(() => expect(screen.getByTestId("viewer-saved").textContent).toBe("Saved as /desk/s.png"));
    expect(vi.mocked(pickSavePath).mock.lastCall?.[0]).toMatchObject({ defaultPath: "s.png" });
    expect(api.interactiveSavePicture).toHaveBeenCalledWith("http://x/style/expanded:/out/s.png", "/desk/s.png");
    // the next picture: Ctrl+S, cancelled = nothing, a failure is said
    fireEvent.keyDown(window, { key: "ArrowRight" });
    await waitFor(() => expect(screen.queryByTestId("viewer-saved")).toBeNull());
    vi.mocked(pickSavePath).mockResolvedValueOnce(null);
    fireEvent.keyDown(window, { key: "s", ctrlKey: true });
    await waitFor(() => expect(vi.mocked(pickSavePath).mock.lastCall?.[0]).toMatchObject({ defaultPath: "x.png" }));
    expect(api.interactiveSavePicture).toHaveBeenCalledTimes(1);
    vi.mocked(pickSavePath).mockResolvedValueOnce("/desk/x.png");
    api.interactiveSavePicture.mockRejectedValueOnce(new Error("disk full"));
    fireEvent.keyDown(window, { key: "s", ctrlKey: true });
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("The picture was not saved: disk full"));
  });

  it("takes over a running one, Stop ends it, and a failure says why and changes nothing", async () => {
    const api = setup(job("running"));
    fireEvent.click(await screen.findByTestId("style-expand-stop"));
    expect(api.stopJob).toHaveBeenCalledWith("x1", true);
    api.jobs.mockResolvedValue({ current: null, queue: [], history: [job("failed", { error: "no image-capable model found" })] });
    act(() => useWorkspace.setState({ currentJob: null }));
    await waitFor(() => expect(screen.getByTestId("style-expand-note").textContent).toBe("The art style reference was not expanded: no image-capable model found"), { timeout: 3000 });
    expect(useSettings.getState().config.interactive_images_style_reference).toBe("halgakos_human");
  });
});
