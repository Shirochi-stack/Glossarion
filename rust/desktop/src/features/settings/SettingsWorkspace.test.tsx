import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "../../components/AppShell";
import type { Api, SettingMeta, Taxonomy } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";

const meta = (o: Partial<SettingMeta> & { key: string; label: string }): SettingMeta => ({
  tooltip: "", type: "bool", default: false, choices: null, min: null, max: null, category: "models",
  subtab: "Reasoning", section: "", group: "", hidden: false, readonly: "", secret: false, ...o,
});

/** Over the line limit; "zebra" is only in this full text, not in the short version. */
const LONG = "Lets Gemini 2.5 and 3 models think before they answer, which takes longer and costs more tokens (zebra).";

const taxonomy: Taxonomy = {
  total: 4,
  hidden: [],
  categories: [
    { id: "general", title: "General", icon: "settings", subtabs: [{ title: "Appearance", settings: [
      meta({ key: "gui_font_scale", label: "Font scale", type: "float", default: 1, category: "general", subtab: "Appearance" }),
    ] }] },
    { id: "models", title: "Models & Thinking", icon: "sparkles", subtabs: [
      { title: "Streaming", settings: [meta({ key: "enable_streaming", label: "Enable streaming", default: true, subtab: "Streaming" })] },
      { title: "Reasoning", settings: [
        meta({ key: "enable_gemini_thinking", label: "Gemini Thinking Mode", tooltip: LONG }),
        meta({ key: "gpt_effort", label: "Effort", type: "choice", choices: ["low", "medium", "high"], default: "medium", tooltip: "How long it thinks" }),
        meta({ key: "api_key", label: "API key", type: "secret", secret: true, default: "" }),
      ] },
    ] },
  ],
};

function fakeApi() {
  const patch = vi.fn(async (values: Record<string, unknown>) => ({
    applied: values, state: { gpt_effort: { locked: "Needs a Gemini model", visible: true } }, backup: { name: "b", mtime: Date.now() / 1000, size: 1 },
  }));
  const api = {
    taxonomy: async () => taxonomy,
    config: async () => ({ config: { enable_gemini_thinking: true, api_key: "••••1234" }, state: { gpt_effort: { locked: "Needs a Gemini model", visible: true } }, path: "x" }),
    backups: async () => ({ backups: [] }),
    patch,
    resetCategory: vi.fn(async () => ({ reset: 1, state: {} })),
    restore: vi.fn(),
  } as unknown as Api;
  return { api, patch };
}

async function mount() {
  const { api, patch } = fakeApi();
  useWorkspace.setState({ workspace: "settings", lastWorkspace: "translate" });
  await useSettings.getState().init(api);
  render(<AppShell />);
  return { patch };
}

describe("Settings workspace", () => {
  beforeEach(() => {
    vi.useRealTimers();
    useSettings.setState({ loading: true, taxonomy: null, config: {}, state: {}, query: "" });
  });

  it("renders categories, switches sub-tabs and shows locked reason", async () => {
    await mount();
    const nav = screen.getByRole("navigation", { name: "Settings categories" });
    fireEvent.click(within(nav).getByText("Models & Thinking"));
    expect(screen.getByRole("heading", { name: "Models & Thinking" })).toBeTruthy();
    fireEvent.click(screen.getByRole("tab", { name: "Reasoning" }));
    expect(screen.getByText("Needs a Gemini model")).toBeTruthy();
    expect(screen.getByRole("switch", { name: "Gemini Thinking Mode" }).getAttribute("aria-checked")).toBe("true");
    fireEvent.click(screen.getByRole("tab", { name: "Streaming" }));
    expect(screen.getByRole("switch", { name: "Enable streaming" }).getAttribute("aria-checked")).toBe("true");
  });

  it("lets a row's text take the card's width and puts its control at the right edge", async () => {
    await mount();
    fireEvent.click(within(screen.getByRole("navigation", { name: "Settings categories" })).getByText("Models & Thinking"));
    fireEvent.click(screen.getByRole("tab", { name: "Reasoning" }));
    const row = document.querySelector<HTMLElement>('[data-setting="enable_gemini_thinking"]')!;
    // the label takes the free width (no 420 px cap); the control sits after it on the same line
    const control = within(row).getByRole("group");
    expect(control.contains(within(row).getByRole("switch"))).toBe(true);
    expect((control.previousElementSibling as HTMLElement).className).toContain("grow");
    expect(row.innerHTML).not.toContain("420px");
    expect(screen.getByTestId("settings-card-grid").getAttribute("data-columns")).toBe("1");
  });

  it("prints the short version, keeps the full description in the tooltip, and shows why a row is locked", async () => {
    await mount();
    fireEvent.click(within(screen.getByRole("navigation", { name: "Settings categories" })).getByText("Models & Thinking"));
    fireEvent.click(screen.getByRole("tab", { name: "Reasoning" }));
    expect(screen.queryByText(LONG)).toBeNull();
    fireEvent.focus(screen.getByRole("button", { name: "About Gemini Thinking Mode" }));
    expect(screen.getByRole("tooltip").textContent).toBe(LONG);
    // the lock reason is printed; the description it replaces is in the tooltip
    expect(screen.getByText("Needs a Gemini model")).toBeTruthy();
    fireEvent.focus(screen.getByRole("button", { name: "About Effort" }));
    expect(screen.getByRole("tooltip").textContent).toBe("How long it thinks");
  });

  it("finds a setting by a word that is only in its full description", async () => {
    await mount();
    fireEvent.change(screen.getByLabelText("Search settings"), { target: { value: "zebra" } });
    expect(screen.getByText("Gemini Thinking Mode")).toBeTruthy();
    expect(screen.queryByText("Enable streaming")).toBeNull();
  });

  it("auto-saves a toggle through a debounced PATCH and disables locked controls", async () => {
    const { patch } = await mount();
    fireEvent.click(within(screen.getByRole("navigation", { name: "Settings categories" })).getByText("Models & Thinking"));
    fireEvent.click(screen.getByRole("tab", { name: "Reasoning" }));
    fireEvent.click(screen.getByRole("switch", { name: "Gemini Thinking Mode" }));
    expect(screen.getByRole("status").textContent).toContain("Saving");
    await waitFor(() => expect(patch).toHaveBeenCalledWith({ enable_gemini_thinking: false }));
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain("Auto-saved"));
    expect((screen.getByRole("tab", { name: "High" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("searches across categories and jumps to the setting", async () => {
    await mount();
    fireEvent.change(screen.getByLabelText("Search settings"), { target: { value: "streaming" } });
    expect(screen.getByRole("heading", { name: "Search results" })).toBeTruthy();
    fireEvent.click(screen.getByText("Enable streaming"));
    expect(screen.getByRole("heading", { name: "Models & Thinking" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Streaming" }).getAttribute("aria-selected")).toBe("true");
  });

  it("never sends a masked secret unless the user edits it", async () => {
    const { patch } = await mount();
    fireEvent.click(within(screen.getByRole("navigation", { name: "Settings categories" })).getByText("Models & Thinking"));
    fireEvent.click(screen.getByRole("tab", { name: "Reasoning" }));
    const field = screen.getByLabelText("API key") as HTMLInputElement;
    expect(field.type).toBe("password");
    fireEvent.blur(field);
    await new Promise((r) => setTimeout(r, 450));
    expect(patch).not.toHaveBeenCalled();
    fireEvent.change(field, { target: { value: "sk-new" } });
    fireEvent.blur(field);
    await waitFor(() => expect(patch).toHaveBeenCalledWith({ api_key: "sk-new" }));
  });

  it("toggles the theme", async () => {
    await mount();
    const before = document.documentElement.dataset.theme;
    fireEvent.click(screen.getByRole("button", { name: /Switch to/ }));
    expect(document.documentElement.dataset.theme).not.toBe(before);
  });

  it("Enhanced refinement prompts: edited as text boxes, emptied stays empty, Reset to default restores the default", async () => {
    const defaults: Record<string, string> = {
      refinement_enhanced_system_prompt: "Default system.", refinement_enhanced_user_prefix: "Default prefix.\n\n",
    };
    const row = (key: string, label: string) =>
      meta({ key, label, type: "str", widget: "str", default: defaults[key], subtab: "Multipass & Refinement", group: "Enhanced (html2text) Prompts" });
    const refinement: Taxonomy = {
      total: 2,
      hidden: [],
      categories: [{ id: "models", title: "Models & Thinking", icon: "sparkles", subtabs: [{ title: "Multipass & Refinement", settings: [
        row("refinement_enhanced_system_prompt", "Enhanced (html2text) System Prompt"),
        row("refinement_enhanced_user_prefix", "Enhanced (html2text) User Prefix"),
      ] }] }],
    };
    const patch = vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null }));
    const api = {
      taxonomy: async () => refinement,
      config: async () => ({ config: {}, state: {}, path: "x" }),
      backups: async () => ({ backups: [] }),
      patch,
    } as unknown as Api;
    useWorkspace.setState({ workspace: "settings", lastWorkspace: "translate", activeBookPath: "" });
    await useSettings.getState().init(api);
    useSettings.getState().setCategory("models", "Multipass & Refinement");
    render(<AppShell />);
    for (const [key, label] of [["refinement_enhanced_system_prompt", "Enhanced (html2text) System Prompt"],
      ["refinement_enhanced_user_prefix", "Enhanced (html2text) User Prefix"]]) {
      const box = () => screen.getByLabelText(label) as HTMLTextAreaElement;
      expect(box().value).toBe(defaults[key]);
      fireEvent.change(box(), { target: { value: "" } });
      fireEvent.blur(box());
      await waitFor(() => expect(patch).toHaveBeenLastCalledWith({ [key]: "" }));
      expect(box().tagName).toBe("TEXTAREA");
      const rowEl = document.querySelector(`[data-setting="${key}"]`) as HTMLElement;
      fireEvent.click(within(rowEl).getByRole("button", { name: "Reset to default" }));
      await waitFor(() => expect(patch).toHaveBeenLastCalledWith({ [key]: defaults[key] }));
      expect(box().value).toBe(defaults[key]);
    }
  });

  it("Auto Expand Profiles: Characters by default, the types greyed while it is off, the custom types only for Custom", async () => {
    const row = (o: Partial<SettingMeta> & { key: string; label: string }) =>
      meta({ category: "output", subtab: "Interactive Images", group: "Which Characters", ...o });
    const interactive: Taxonomy = {
      total: 3,
      hidden: [],
      categories: [{ id: "output", title: "Output", icon: "settings", subtabs: [{ title: "Interactive Images", settings: [
        row({ key: "interactive_images_auto_expand", label: "Auto Expand Profiles", default: true }),
        row({ key: "interactive_images_auto_expand_mode", label: "Auto Expand Profiles Entry Types", type: "choice", default: "characters",
          choices: [["characters", "Characters"], ["all", "All"], ["custom", "Custom"]] }),
        row({ key: "interactive_images_auto_expand_custom_types", label: "Custom Auto Expand Profiles Entry Types", type: "list", widget: "tags", default: [] }),
      ] }] }],
    };
    const api = {
      taxonomy: async () => interactive,
      config: async () => ({ config: {}, state: {}, path: "x" }),
      backups: async () => ({ backups: [] }),
      patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
      interactiveStyles: vi.fn(async () => ({ enabled: false, active: "", default: "", class_vocabulary: [], presets: [] })),
      interactivePrompts: vi.fn(async () => ({ prompts: [] })),
    } as unknown as Api;
    useWorkspace.setState({ workspace: "settings", lastWorkspace: "translate", activeBookPath: "" });
    await useSettings.getState().init(api);
    useSettings.getState().setCategory("output", "Interactive Images");
    render(<AppShell />);
    const rowOf = (key: string) => document.querySelector(`[data-setting="${key}"]`) as HTMLElement | null;
    const tab = (name: string) => within(rowOf("interactive_images_auto_expand_mode")!).getByRole("tab", { name }) as HTMLButtonElement;
    await waitFor(() => expect(rowOf("interactive_images_auto_expand_mode")).toBeTruthy());
    // the default is Characters (every type with a gender field), not All
    expect(tab("Characters").getAttribute("aria-selected")).toBe("true");
    expect(tab("All").getAttribute("aria-selected")).toBe("false");
    // the custom types show only for Custom
    expect(rowOf("interactive_images_auto_expand_custom_types")).toBeNull();
    fireEvent.click(tab("Custom"));
    await waitFor(() => expect(rowOf("interactive_images_auto_expand_custom_types")).toBeTruthy());
    expect(tab("Custom").disabled).toBe(false);
    expect(rowOf("interactive_images_auto_expand_mode")!.getAttribute("aria-disabled")).toBeNull();
    // toggle off: the dropdown and the custom types are greyed and cannot be changed
    fireEvent.click(screen.getByRole("switch", { name: "Auto Expand Profiles" }));
    await waitFor(() => expect(rowOf("interactive_images_auto_expand_mode")!.getAttribute("aria-disabled")).toBe("true"));
    expect(rowOf("interactive_images_auto_expand_custom_types")!.getAttribute("aria-disabled")).toBe("true");
    expect(tab("All").disabled).toBe(true);
    // back on: usable again
    fireEvent.click(screen.getByRole("switch", { name: "Auto Expand Profiles" }));
    await waitFor(() => expect(rowOf("interactive_images_auto_expand_mode")!.getAttribute("aria-disabled")).toBeNull());
    expect(tab("All").disabled).toBe(false);
  });

  it("Description tracker: off and Characters by default, the types greyed while it is off, the custom types only for Custom", async () => {
    const row = (o: Partial<SettingMeta> & { key: string; label: string }) =>
      meta({ category: "extraction", subtab: "Glossary", section: "glossary.refinement", ...o });
    const glossary: Taxonomy = {
      total: 3,
      hidden: [],
      categories: [{ id: "extraction", title: "Extraction", icon: "settings", subtabs: [{ title: "Glossary", settings: [
        row({ key: "glossary_description_tracker", label: "Description tracker", default: false }),
        row({ key: "glossary_description_tracker_mode", label: "Description tracker entry types", type: "choice", default: "characters",
          choices: [["characters", "Characters"], ["all", "All"], ["custom", "Custom"]] }),
        row({ key: "glossary_description_tracker_custom_types", label: "Custom Description tracker entry types", type: "list", widget: "tags", default: [] }),
        row({ key: "glossary_description_tracker_max", label: "Max previous descriptions", type: "int", widget: "int", default: 3, min: -1, max: 99 }),
      ] }] }],
    };
    const api = {
      taxonomy: async () => glossary,
      config: async () => ({ config: {}, state: {}, path: "x" }),
      backups: async () => ({ backups: [] }),
      patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
    } as unknown as Api;
    useWorkspace.setState({ workspace: "settings", lastWorkspace: "translate", activeBookPath: "" });
    await useSettings.getState().init(api);
    useSettings.getState().setCategory("extraction", "Glossary");
    render(<AppShell />);
    const rowOf = (key: string) => document.querySelector(`[data-setting="${key}"]`) as HTMLElement | null;
    const tab = (name: string) => within(rowOf("glossary_description_tracker_mode")!).getByRole("tab", { name }) as HTMLButtonElement;
    await waitFor(() => expect(rowOf("glossary_description_tracker_mode")).toBeTruthy());
    expect(tab("Characters").getAttribute("aria-selected")).toBe("true");
    // off by default: the dropdown is greyed and the custom types hidden
    expect(rowOf("glossary_description_tracker_mode")!.getAttribute("aria-disabled")).toBe("true");
    expect(rowOf("glossary_description_tracker_custom_types")).toBeNull();
    // Max previous descriptions: right under the dropdown, greyed with it
    const order = () => Array.from(document.querySelectorAll("[data-setting]")).map((el) => el.getAttribute("data-setting"));
    expect(order().indexOf("glossary_description_tracker_max")).toBe(order().indexOf("glossary_description_tracker_mode") + 1);
    expect(rowOf("glossary_description_tracker_max")!.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(screen.getByRole("switch", { name: "Description tracker" }));
    await waitFor(() => expect(rowOf("glossary_description_tracker_mode")!.getAttribute("aria-disabled")).toBeNull());
    expect(rowOf("glossary_description_tracker_max")!.getAttribute("aria-disabled")).toBeNull();
    fireEvent.click(tab("Custom"));
    await waitFor(() => expect(rowOf("glossary_description_tracker_custom_types")).toBeTruthy());
    expect(rowOf("glossary_description_tracker_custom_types")!.getAttribute("aria-disabled")).toBeNull();
    expect(order().indexOf("glossary_description_tracker_max")).toBe(order().indexOf("glossary_description_tracker_custom_types") + 1);
  });

  it("a minimum length setting is PySide6's slider: spelled out, saved once when let go", async () => {
    const min: Taxonomy = {
      total: 1,
      hidden: [],
      categories: [{ id: "extraction", title: "Extraction", icon: "settings", subtabs: [{ title: "Glossary", settings: [
        meta({ key: "glossary_name_check_min_chars", label: "Name check minimum raw entry length", type: "int", widget: "slider",
          unit: "characters", default: 2, min: 0, max: 10, category: "extraction", subtab: "Glossary" }),
        meta({ key: "glossary_gender_noise_threshold", label: "Ignore Rare Gender Flips", type: "int", widget: "slider",
          unit: "%", default: 10, min: 0, max: 100, category: "extraction", subtab: "Glossary" }),
      ] }] }],
    };
    const patch = vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null }));
    const api = {
      taxonomy: async () => min,
      config: async () => ({ config: {}, state: {}, path: "x" }),
      backups: async () => ({ backups: [] }),
      patch,
    } as unknown as Api;
    useWorkspace.setState({ workspace: "settings", lastWorkspace: "translate", activeBookPath: "" });
    await useSettings.getState().init(api);
    useSettings.getState().setCategory("extraction", "Glossary");
    render(<AppShell />);
    const slider = (await screen.findByRole("slider", { name: "Name check minimum raw entry length" })) as HTMLInputElement;
    expect([slider.min, slider.max, slider.value]).toEqual(["0", "10", "2"]);
    expect(screen.getByText("2 characters")).toBeTruthy();
    fireEvent.change(slider, { target: { value: "5" } });
    fireEvent.change(slider, { target: { value: "0" } });
    expect(screen.getByText("0 (no minimum)")).toBeTruthy();
    expect(useSettings.getState().config.glossary_name_check_min_chars).toBeUndefined();
    fireEvent.pointerUp(slider);
    await waitFor(() => expect(patch).toHaveBeenCalledTimes(1));
    expect(patch.mock.calls[0][0]).toMatchObject({ glossary_name_check_min_chars: 0 });
    const flips = screen.getByRole("slider", { name: "Ignore Rare Gender Flips" }) as HTMLInputElement;
    expect([flips.min, flips.max, flips.value]).toEqual(["0", "100", "10"]);
    expect(screen.getByText("10%")).toBeTruthy();
    fireEvent.change(flips, { target: { value: "0" } });
    expect(screen.getByText("0%")).toBeTruthy();
  });
});
