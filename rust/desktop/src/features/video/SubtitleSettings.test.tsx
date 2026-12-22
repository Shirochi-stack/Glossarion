import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "../../components/AppShell";
import type { Api, SettingMeta, Taxonomy } from "../../lib/api";
import { pickPaths } from "../../lib/platform";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";

vi.mock("../../lib/platform", async (original) => ({ ...(await original<object>()), pickPaths: vi.fn(async () => []) }));

const meta = (o: Partial<SettingMeta> & { key: string; label: string }): SettingMeta => ({
  tooltip: "", type: "choice", default: "same", choices: null, min: null, max: null, category: "output",
  subtab: "Subtitles", section: "other.subtitles", group: "", hidden: false, readonly: "", secret: false, ...o,
});

const taxonomy: Taxonomy = {
  total: 6,
  hidden: [],
  categories: [{ id: "output", title: "EPUB & PDF Output", icon: "file", subtabs: [{ title: "Subtitles", settings: [
    meta({ key: "video_output_mode", label: "Output", default: "mux", choices: [["mux", "Video"], ["files", "Files"]] }),
    meta({ key: "video_output_container", label: "Output container", choices: [["same", "Same as input"], ["mkv", "MKV"]] }),
    meta({ key: "video_output_languages", label: "Translate into", type: "list", widget: "tags", default: [],
      choices: [["English", "English"], ["French", "French"], ["Korean", "Korean"]] }),
    meta({ key: "video_subtitle_output_format", label: "Subtitle format", choices: [["same", "Same as the subtitles"], ["srt", "SRT"]] }),
    meta({ key: "video_subtitle_style", label: "Style", type: "str", default: "" }),
    meta({ key: "video_subtitle_style_mode", label: "Subtitle look", default: "keep", managed_by: "subtitle_style" }),
  ] }] }],
};

const LINE = "Style: Sign,Impact,45,&H000000FF,&H00000000,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,8,0,0,0,1";

async function mount(config: Record<string, unknown> = {}) {
  const api = {
    taxonomy: async () => taxonomy,
    config: async () => ({ config: { output_language: "English", ...config }, state: {}, path: "x" }),
    backups: async () => ({ backups: [] }),
    patch: vi.fn(async (values: Record<string, unknown>) => ({ applied: values, state: {}, backup: null })),
    subtitleStyles: vi.fn(async () => ({ styles: [["Default", LINE.replace("Impact", "Arial")], ["Sign", LINE]] })),
    subtitleFont: vi.fn(async () => { throw new Error("x.ttf is not a font file that can be read."); }),
  };
  useWorkspace.setState({ workspace: "settings", lastWorkspace: "translate", activeBookPath: "", api: api as unknown as Api });
  await useSettings.getState().init(api as unknown as Api);
  useSettings.getState().setCategory("output", "Subtitles");
  render(<AppShell />);
  const row = (key: string) => within(document.querySelector<HTMLElement>(`[data-setting="${key}"]`)!);
  await waitFor(() => expect(row("video_output_mode")).toBeTruthy());
  return { api, row, config: () => useSettings.getState().config };
}

describe("Settings > Subtitles", () => {
  beforeEach(() => {
    useSettings.setState({ loading: true, taxonomy: null, config: {}, state: {}, query: "" });
    vi.mocked(pickPaths).mockReset();
  });

  it("warns that MP4 and WebM files drop the style while the container is the input's", async () => {
    const { row } = await mount();
    const warning = () => screen.queryByText(/MP4 and WebM keep plain text only/);
    expect(warning()).toBeTruthy();
    expect(document.querySelector('[data-setting="video_subtitle_style_mode"]')).toBeNull();
    fireEvent.click(row("video_output_container").getByRole("button", { name: "Output container" }));
    fireEvent.click(screen.getByRole("option", { name: "MKV" }));
    expect(warning()).toBeNull();
  });

  it("picks the languages; only the output language is saved as following it", async () => {
    const { row, config } = await mount();
    const languages = row("video_output_languages");
    expect(languages.getByText("the output language (English)")).toBeTruthy();
    fireEvent.click(languages.getByRole("button", { name: "Choose…" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Korean" }));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(config().video_output_languages).toEqual(["English", "Korean"]);
    expect(languages.getByText("English, Korean")).toBeTruthy();
    fireEvent.click(languages.getByRole("button", { name: "Choose…" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Korean" }));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(config().video_output_languages).toEqual([]);
  });

  it("loads a style of an ASS file; a file that is no font says so", async () => {
    const { api, row, config } = await mount();
    fireEvent.click(row("video_subtitle_style").getByRole("button", { name: "Change…" }));
    const editor = within(screen.getByRole("dialog", { name: "Subtitle style" }));
    vi.mocked(pickPaths).mockResolvedValue(["C:\\subs\\mine.ass"]);
    fireEvent.click(editor.getByRole("button", { name: "Load ASS style…" }));
    expect(await editor.findByText("mine.ass has 2 styles. Which one should be used?")).toBeTruthy();
    expect(api.subtitleStyles).toHaveBeenCalledWith("C:\\subs\\mine.ass");
    fireEvent.click(editor.getByRole("button", { name: "Sign" }));
    expect((editor.getByLabelText("Font") as HTMLInputElement).value).toBe("Impact");
    fireEvent.click(editor.getByRole("button", { name: "Font file…" }));
    expect(await editor.findByText("x.ttf is not a font file that can be read.")).toBeTruthy();
    fireEvent.click(editor.getByRole("button", { name: "Save" }));
    expect(config()).toMatchObject({
      video_subtitle_style_mode: "custom", video_subtitle_style: LINE, video_subtitle_override_styles: false, video_subtitle_font_file: "",
    });
    expect(row("video_subtitle_style").getByText("Impact 45, bold, #FF0000, outline 0")).toBeTruthy();
  });

  it("greys what the output format drops", async () => {
    const { row } = await mount({ video_subtitle_output_format: "srt", video_subtitle_style_mode: "custom" });
    fireEvent.click(row("video_subtitle_style").getByRole("button", { name: "Change…" }));
    const editor = within(screen.getByRole("dialog", { name: "Subtitle style" }));
    const off = (name: string) => (editor.getByLabelText(name) as HTMLInputElement).disabled;
    expect([off("Bold"), off("Text colour"), off("Size"), off("Override styles"), off("Box behind the text")]).toEqual([false, false, true, true, true]);
    expect(editor.getByText(/SRT keeps bold/)).toBeTruthy();
  });
});
