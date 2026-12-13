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
        meta({ key: "enable_gemini_thinking", label: "Gemini Thinking Mode", tooltip: "Gemini reasoning" }),
        meta({ key: "gpt_effort", label: "Effort", type: "choice", choices: ["low", "medium", "high"], default: "medium" }),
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
});
