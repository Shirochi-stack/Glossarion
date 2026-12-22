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
  total: 13,
  hidden: [],
  categories: [{ id: "output", title: "EPUB & PDF Output", icon: "file", subtabs: [{ title: "Subtitles", settings: [
    meta({ key: "video_output_mode", label: "Output", default: "mux", choices: [["mux", "Video"], ["files", "Files"]] }),
    meta({ key: "video_output_container", label: "Output container", choices: [["same", "Same as input"], ["mkv", "MKV"]] }),
    meta({ key: "video_output_languages", label: "Translate into", type: "list", widget: "tags", default: [],
      choices: [["English", "English"], ["French", "French"], ["Korean", "Korean"]] }),
    meta({ key: "video_subtitle_output_format", label: "Subtitle format", choices: [["same", "Same as the subtitles"], ["srt", "SRT"]] }),
    meta({ key: "video_subtitle_style", label: "Style", type: "str", default: "" }),
    meta({ key: "video_subtitle_style_mode", label: "Subtitle look", default: "keep", managed_by: "subtitle_style" }),
    meta({ key: "video_ocr_model", label: "Read with", type: "str", default: "auto" }),
    meta({ key: "video_ocr_language", label: "Subtitle language", default: "auto", choices: [["auto", "Auto-detect"]] }),
    meta({ key: "video_ocr_use_detector", label: "Find the text lines first", type: "bool", default: true }),
    meta({ key: "video_ocr_skip_pinyin_lines", label: "Leave out pinyin lines", type: "bool", default: true }),
    meta({ key: "video_ocr_user_prompt", label: "User prompt (Vision OCR Keys)", type: "str", default: "OCR this." }),
    meta({ key: "video_ocr_workers", label: "Pictures at once", type: "int", default: 4 }),
  ] }] }, { id: "network", title: "Network & Keys", icon: "key", subtabs: [{ title: "Keys & Endpoints", settings: [
    meta({ key: "vision_ocr_keys", label: "Vision OCR Keys", type: "list", default: [], managed_by: "keys", category: "network", subtab: "Keys & Endpoints" }),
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
    videoOcrModels: vi.fn(async () => ({ models: [["auto", "Automatic"], ["qota", "Qota (17 MB)"], ["pool", "Vision OCR Keys (every entry)"]] })),
    videoOcrCustom: vi.fn(async (id: string) => {
      if (!id.includes("/")) throw new Error("A model from Hugging Face is written owner/name or owner/name/folder.");
      return { model: `hf:${id}` };
    }),
    keyPools: vi.fn(async () => ({ pools: ["multi", "vision_ocr"].map((id) => ({
      id, title: id === "multi" ? "Multi-Key Pool" : "Vision OCR Pool", description: "", config_key: id === "multi" ? "multi_api_keys" : "vision_ocr_keys",
      toggle_key: "", enabled: false, entries: [],
    })) })),
    providers: vi.fn(async () => ({ providers: [] })),
    addPoolKey: vi.fn(async () => { throw new Error("qwen3 can't read pictures."); }),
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

  it("picks what reads picture subtitles; its settings follow the choice", async () => {
    const { row, config } = await mount();
    const shown = () => ["language", "use_detector", "skip_pinyin_lines", "user_prompt", "workers"]
      .filter((name) => document.querySelector(`[data-setting="video_ocr_${name}"]`));
    expect(shown()).toEqual(["language", "use_detector", "skip_pinyin_lines"]);
    const pick = async (name: string) => {
      fireEvent.click(row("video_ocr_model").getByRole("button", { name: "Read with" }));
      fireEvent.click(await screen.findByRole("option", { name }));
    };
    await pick("Model from Hugging Face…");
    const typed = () => row("video_ocr_model").queryByLabelText("Model from Hugging Face") as HTMLInputElement;
    fireEvent.change(typed(), { target: { value: "nobody" } });
    fireEvent.blur(typed());
    expect(await screen.findByText(/is written owner\/name/)).toBeTruthy();
    expect(config().video_ocr_model).toBeUndefined();
    fireEvent.change(typed(), { target: { value: "me/ocr" } });
    fireEvent.blur(typed());
    await waitFor(() => expect(config().video_ocr_model).toBe("hf:me/ocr"));
    expect(row("video_ocr_model").getByText("Hugging Face: me/ocr")).toBeTruthy();
    expect(shown()).toEqual(["use_detector", "skip_pinyin_lines"]);
    await pick("Vision OCR Keys (every entry)");
    expect(shown()).toEqual(["skip_pinyin_lines", "user_prompt", "workers"]);
    // the prompt is the user's own; its built-in text comes back with the button
    const reset = () => row("video_ocr_user_prompt").getByRole("button", { name: "Reset to default" }) as HTMLButtonElement;
    expect(reset().disabled).toBe(true);
    const box = row("video_ocr_user_prompt").getByLabelText("User prompt (Vision OCR Keys)");
    fireEvent.change(box, { target: { value: "Read it." } });
    fireEvent.blur(box);
    expect(config().video_ocr_user_prompt).toBe("Read it.");
    fireEvent.click(reset());
    expect(config().video_ocr_user_prompt).toBe("OCR this.");
  });

  it("opens the Vision OCR pool, which says why it takes no other model", async () => {
    await mount();
    fireEvent.click(screen.getByRole("button", { name: "🔑 Vision OCR Keys" }));
    fireEvent.click(await screen.findByRole("button", { name: "Add Key" }));
    expect(screen.getByText("Add Key to Vision OCR Pool")).toBeTruthy();
    fireEvent.change(screen.getByPlaceholderText("Model ID"), { target: { value: "ollamapull/qwen3" } });
    fireEvent.change(document.querySelector('input[type="password"]')!, { target: { value: "k" } });
    fireEvent.submit(document.querySelector("form")!);
    expect(await screen.findByText("qwen3 can't read pictures.")).toBeTruthy();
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
