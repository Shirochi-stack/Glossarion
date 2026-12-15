import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, InteractiveReferences, InteractiveStyles } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { InteractiveImagesPanel, promptIsCustom } from "./InteractiveImagesPanel";

const refs: InteractiveReferences = {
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
});
