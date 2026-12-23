import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, MangaDepsStatus, MangaOptionChoice, MangaOptionsView, MangaPagesData } from "../../lib/api";
import { registerDropTarget, routeNativeDrop } from "../../lib/dropTargets";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { MangaWorkspace } from "./MangaWorkspace";
import { appendUnique, moveSelected, moveTo } from "./imageList";
import { experimentalToolsOn, strokePath } from "./MangaStrokes";

const pickPaths = vi.fn<(opts: unknown) => Promise<string[]>>(async () => []);
vi.mock("../../lib/platform", async (orig) => ({
  ...(await orig<typeof import("../../lib/platform")>()),
  pickPaths: (opts: unknown) => pickPaths(opts),
}));

const MB = 1024 * 1024;

function choice(value: string, label: string, extra: Partial<MangaOptionChoice> = {}): MangaOptionChoice {
  return { value, label, available: true, models: [], download_bytes: 0, ...extra };
}

function depsStatus(installed: boolean, items = [
  { id: "onnxruntime", name: "ONNX Runtime 1.22.0", description: "", installed: false, download_bytes: 72 * MB },
  { id: "rtdetr_int8", name: "RT-DETR INT8", description: "", installed: false, download_bytes: 44 * MB },
]): MangaDepsStatus {
  const list = installed ? [] : items;
  return {
    installed,
    supported: true,
    platform: "windows x86_64",
    ort_version: "1.22.0",
    deps_dir: "/data/deps",
    models_dir: "/data/models/manga",
    items: list,
    download_bytes: list.reduce((n, i) => n + i.download_bytes, 0),
    progress: { running: false, item: "", phase: "", done_bytes: 0, total_bytes: 0, error: null, cancelled: false },
  };
}

function makeApi(opts: { list?: string[]; installed?: boolean } = {}) {
  const config: Record<string, unknown> = { manga_image_list: opts.list ?? [] };
  const values: Record<string, unknown> = {
    "manga_settings.ocr.bubble_detection_enabled": true,
    "manga_settings.ocr.detector_type": "rtdetr_onnx",
    "manga_settings.ocr.rtdetr_onnx_variant": "detector.onnx",
    manga_ocr_provider: "custom-api",
    rapidocr_language: "auto",
    manga_skip_inpainting: false,
    manga_inpaint_method: "local",
    manga_local_inpaint_model: "aot_onnx",
    use_custom_image_edit_endpoint: false,
    "manga_settings.cloud_inpaint_model": "ideogram-v2",
  };
  let installed = opts.installed ?? true;
  const options = (): MangaOptionsView => ({
    detector_types: [
      choice("rtdetr_onnx", "RT-DETR (ONNX)"),
      choice("rtdetr", "RT-DETR (PyTorch)", { available: false, reason: "Needs PyTorch; no ONNX export" }),
      choice("yolo", "YOLOv8 (speech / text / manga)", { download_bytes: 0 }),
      choice("custom", "Custom model"),
    ],
    rtdetr_variants: [
      choice("detector.onnx", "Full (detector.onnx, 168 MB)", { download_bytes: 168 * MB }),
      choice("detector_int8.onnx", "INT8 (detector_int8.onnx, 43.8 MB)"),
      choice("detector-v4-s_int8.onnx", "V4 Small INT8 (detector-v4-s_int8.onnx, 11.1 MB)", { download_bytes: 11.1 * MB }),
    ],
    yolo_models: [
      choice("ogkalu/comic-speech-bubble-detector-yolov8m", "YOLOv8 Speech (99 MB)", { download_bytes: 99 * MB }),
      choice("ogkalu/comic-text-segmenter-yolov8m", "YOLOv8 Text (104 MB)", { download_bytes: 104 * MB }),
      choice("ogkalu/manga-text-detector-yolov8s", "YOLOv8 Manga (42.9 MB)", { download_bytes: 42.9 * MB }),
    ],
    yolo_model: String(values["manga_settings.ocr.bubble_model_path"] || "ogkalu/comic-speech-bubble-detector-yolov8m"),
    ocr_providers: [
      choice("custom-api", "Custom API (vision model)"),
      choice("google", "Google Cloud Vision"),
      choice("azure", "Azure Computer Vision"),
      choice("azure-document-intelligence", "Azure Document Intelligence"),
      choice("rapidocr", "RapidOCR"),
      choice("manga-ocr", "manga-ocr", { download_bytes: 444 * MB }),
      choice("hayai-ocr", "Hayai OCR"),
      choice("qota-ocr", "Qota-OCR (Korean + CJK, about 27 MB)", { download_bytes: 27 * MB }),
      choice("ppocrv5-korean", "PP-OCRv5 Korean (about 13 MB)", { download_bytes: 13 * MB }),
      choice("paddleocr-vl", "PaddleOCR-VL 1.8 (most capable, about 1.8 GB, slow without a GPU)", {
        available: false,
        reason: "PaddleOCR-VL needs llama.cpp, which has no CPU build for this machine (Intel Macs). Choose Qota-OCR or PP-OCRv5 Korean instead.",
      }),
      choice("Qwen2-VL", "Qwen2-VL", { available: false, reason: "Needs PyTorch; no ONNX export" }),
      choice("easyocr", "EasyOCR", { available: false, reason: "Needs PyTorch" }),
      choice("doctr", "DocTR", { download_bytes: 101 * MB }),
    ],
    rapidocr_languages: [choice("auto", "Auto"), choice("manga", "Manga"), choice("korean", "Korean"), choice("builtin", "Built-in")],
    inpaint_methods: [
      choice("local", "Local"),
      choice("api", "API (image edit model, recommended)"),
      choice("cloud", "Replicate (cloud)"),
      choice("hybrid", "Hybrid"),
    ],
    local_inpaint_models: [
      choice("aot_onnx", "AOT (ONNX)"),
      choice("lama_onnx", "LaMa (ONNX)", { download_bytes: 197 * MB }),
      choice("mat", "mat"),
    ],
    cloud_inpaint_models: [choice("ideogram-v2", "Ideogram V2"), choice("custom", "Custom")],
    local_model_file: ["mat", "ollama", "sd_local"].includes(String(values.manga_local_inpaint_model))
      ? { key: `manga_${String(values.manga_local_inpaint_model)}_model_path`, note: "MAT's own checkpoint needs PyTorch" }
      : null,
    values: { ...values },
    required_models: [],
    download_bytes: installed ? 0 : 116 * MB,
  });

  const bookPages: MangaPagesData = {
    folder: "/books/vol01.cbz",
    pages: [{ name: "b1.png", path: "/books/vol01_pages/b1.png" }],
  };
  const api = {
    conn: { baseUrl: "http://127.0.0.1:8765", token: "dev" },
    assetUrl: (p: string) => `http://localhost${p}`,
    config: vi.fn(async () => ({ config: { ...config }, state: {}, path: "config.json" })),
    patch: vi.fn(async (v: Record<string, unknown>) => {
      for (const [k, val] of Object.entries(v)) {
        if (k in values || k.startsWith("manga") || k.includes("_")) values[k] = val;
        config[k] = val;
      }
      // Picking API cleaning means nothing local is left to download.
      if (v.manga_inpaint_method === "api") installed = true;
      return { applied: v, state: {}, backup: null };
    }),
    mangaDeps: vi.fn(async () => depsStatus(installed)),
    downloadMangaDeps: vi.fn(async () => depsStatus(installed)),
    cancelMangaDeps: vi.fn(async () => depsStatus(installed)),
    mangaOptions: vi.fn(async () => options()),
    mangaModels: vi.fn(async () => ({
      models_dir: "/data/models/manga",
      installed_mb: 0,
      models: [{
        id: "rtdetr_int8", name: "RT-DETR INT8", role: "detector", description: "Bubble detector", filename: "detector_int8.onnx",
        approx_mb: 44, url: "", installed: false, size_bytes: 0, path: "", variant: "detector_int8.onnx",
      }, {
        id: "subocr_qota", name: "Qota", role: "subtitle_ocr", description: "Korean and Japanese", filename: "rec.onnx",
        approx_mb: 17, url: "", installed: false, size_bytes: 0, path: "", variant: "qota",
      }],
    })),
    mangaPages: vi.fn(async (folder?: string) => {
      if (folder === "/drop/folder") {
        return { folder, pages: [{ name: "f2.webp", path: "/drop/folder/f2.webp" }, { name: "f10.png", path: "/drop/folder/f10.png" }] };
      }
      if (folder && folder !== "/books/vol01.cbz") return { folder, pages: [] };
      return bookPages;
    }),
    mangaPagesForFiles: vi.fn(async (files: string[]) => ({
      folder: "",
      pages: files.map((p) => ({ name: p.split("/").pop()!, path: p })),
    })),
    saveMangaTranslation: vi.fn(),
    translateMangaPage: vi.fn(),
    submitJob: vi.fn(async (kind: string, inputs: string[]) => ({
      id: "j1", kind, inputs, state: "running", phase: "", error: null, outputs: [], progress: { total: 0, completed: 0 },
      created: 1, started: 1, finished: null, question: null,
    })),
  };
  return { api, values };
}

function mount(api: unknown) {
  useWorkspace.setState({
    api: api as Api,
    books: [],
    activeBookPath: "/books/vol01.cbz",
    currentJob: null,
    workspace: "manga",
  });
  return render(<MangaWorkspace />);
}

const lastListPatch = (api: ReturnType<typeof makeApi>["api"]) => {
  const calls = api.patch.mock.calls.filter(([v]) => "manga_image_list" in v);
  return calls.length ? (calls[calls.length - 1][0] as { manga_image_list: string[] }).manga_image_list : undefined;
};

describe("Manga Studio", () => {
  beforeEach(() => {
    pickPaths.mockReset();
    pickPaths.mockResolvedValue([]);
    useSettings.setState({ loading: false, error: null, taxonomy: null, config: {}, state: {} });
    try { localStorage.clear(); } catch { /* ignore */ }
  });

  it("closes the On-Demand Models panel on an outside click and on Escape, not on a click inside", async () => {
    const { api } = makeApi();
    mount(api);
    const toggle = await screen.findByRole("button", { name: /On-Demand Models/ });

    fireEvent.click(toggle);
    const panel = await screen.findByRole("region", { name: "On-Demand Models" });
    // The card shows the setting value the model is selected by.
    expect(await within(panel).findByText("detector_int8.onnx")).toBeTruthy();

    expect(within(panel).getByText("Picture subtitles")).toBeTruthy();
    fireEvent.mouseDown(within(panel).getByText("RT-DETR INT8"));
    expect(screen.queryByRole("region", { name: "On-Demand Models" })).not.toBeNull();

    fireEvent.mouseDown(document.body);
    expect(screen.queryByRole("region", { name: "On-Demand Models" })).toBeNull();

    fireEvent.click(toggle);
    expect(screen.getByRole("region", { name: "On-Demand Models" })).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("region", { name: "On-Demand Models" })).toBeNull();
  });

  it("closes the Manga Options popover on an outside click and on Escape, not on a click inside", async () => {
    const { api } = makeApi();
    mount(api);
    fireEvent.click(await screen.findByRole("button", { name: "Manga Options" }));
    const dialog = await screen.findByRole("dialog", { name: "Manga Options" });
    await within(dialog).findByText("Full (detector.onnx, 168 MB)");

    fireEvent.mouseDown(within(dialog).getByText("Bubble detection"));
    expect(screen.queryByRole("dialog", { name: "Manga Options" })).not.toBeNull();

    // Choosing from a dropdown inside the popover (its menu is portaled) keeps the popover open.
    fireEvent.click(within(dialog).getByRole("button", { name: "OCR provider" }));
    const opt = await screen.findByRole("option", { name: /RapidOCR/ });
    fireEvent.mouseDown(opt);
    fireEvent.click(opt);
    expect(screen.queryByRole("dialog", { name: "Manga Options" })).not.toBeNull();

    fireEvent.mouseDown(document.body);
    expect(screen.queryByRole("dialog", { name: "Manga Options" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Manga Options" }));
    expect(screen.getByRole("dialog", { name: "Manga Options" })).toBeTruthy();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "Manga Options" })).toBeNull();
  });

  it("adds picked image files in natural order, skipping types PySide6 does not accept, and stores the list", async () => {
    const { api } = makeApi();
    pickPaths.mockResolvedValue(["/a/p10.png", "/a/p2.jpg", "/a/notes.txt", "/a/scan.tiff", "/a/p3.gif"]);
    mount(api);
    // Empty list: the panel shows the active book's pages.
    await screen.findByRole("option", { name: "b1.png" });

    fireEvent.click(screen.getByRole("button", { name: "Add Files" }));
    await waitFor(() => expect(lastListPatch(api)).toEqual(["/a/p2.jpg", "/a/p3.gif", "/a/p10.png"]));
    await waitFor(() => expect(api.mangaPagesForFiles).toHaveBeenLastCalledWith(["/a/p2.jpg", "/a/p3.gif", "/a/p10.png"]));
    expect(await screen.findByText("3 images")).toBeTruthy();
    expect(screen.queryByRole("option", { name: "b1.png" })).toBeNull();
    // Thumbnails come from the engine's image endpoint, lazy-loaded.
    const thumb = screen.getByRole("option", { name: "p2.jpg" }).querySelector("img")!;
    expect(thumb.getAttribute("src")).toContain("/api/manga/image?path=%2Fa%2Fp2.jpg");
    expect(thumb.getAttribute("loading")).toBe("lazy");
  });

  it("adds a folder through the engine's page discovery", async () => {
    const { api } = makeApi();
    pickPaths.mockResolvedValue(["/drop/folder"]);
    mount(api);
    fireEvent.click(await screen.findByRole("button", { name: "Add Folder" }));
    await waitFor(() => expect(lastListPatch(api)).toEqual(["/drop/folder/f2.webp", "/drop/folder/f10.png"]));
    expect(pickPaths).toHaveBeenCalledWith(expect.objectContaining({ directory: true, multiple: true }));
  });

  it("takes dropped images and folders onto the panel", async () => {
    const { api } = makeApi({ list: ["/x/1.png"] });
    mount(api);
    const panel = await screen.findByRole("complementary", { name: "Manga images" });
    const file = (path: string) => Object.assign(new File(["x"], path.split("/").pop()!), { path });
    fireEvent.drop(panel, {
      dataTransfer: { types: ["Files"], files: [file("/drop/a.bmp"), file("/drop/readme.txt"), file("/drop/folder"), file("/x/1.png")] },
    });
    await waitFor(() =>
      expect(lastListPatch(api)).toEqual(["/x/1.png", "/drop/a.bmp", "/drop/folder/f2.webp", "/drop/folder/f10.png"]),
    );
  });

  it("routes a native (Tauri) drop to the panel under the pointer", () => {
    const el = document.createElement("div");
    document.body.appendChild(el);
    el.getBoundingClientRect = () => ({ left: 0, top: 100, right: 200, bottom: 400, width: 200, height: 300, x: 0, y: 100, toJSON: () => ({}) });
    const handler = vi.fn();
    const off = registerDropTarget(el, handler);
    expect(routeNativeDrop(["/a.png"], { x: 50, y: 150 })).toBe(true);
    expect(handler).toHaveBeenCalledWith(["/a.png"]);
    expect(routeNativeDrop(["/b.png"], { x: 500, y: 150 })).toBe(false);
    off();
    expect(routeNativeDrop(["/a.png"], { x: 50, y: 150 })).toBe(false);
    el.remove();
  });

  it("reorders with the buttons and by dragging, removes the selection, and clears the list", async () => {
    const { api } = makeApi({ list: ["/x/1.png", "/x/2.png", "/x/3.png"] });
    mount(api);
    await screen.findByText("3 images");

    fireEvent.click(screen.getByRole("option", { name: "3.png" }));
    fireEvent.click(screen.getByRole("button", { name: "Move up" }));
    await waitFor(() => expect(lastListPatch(api)).toEqual(["/x/1.png", "/x/3.png", "/x/2.png"]));

    fireEvent.click(screen.getByRole("button", { name: "Move down" }));
    await waitFor(() => expect(lastListPatch(api)).toEqual(["/x/1.png", "/x/2.png", "/x/3.png"]));

    // Drag 1.png onto 3.png's row.
    fireEvent.mouseDown(screen.getByLabelText("Drag 1.png"));
    fireEvent.mouseEnter(screen.getByRole("option", { name: "3.png" }));
    act(() => { window.dispatchEvent(new MouseEvent("mouseup")); });
    await waitFor(() => expect(lastListPatch(api)).toEqual(["/x/2.png", "/x/3.png", "/x/1.png"]));

    // Ctrl-click two rows, remove them.
    fireEvent.click(screen.getByRole("option", { name: "2.png" }));
    fireEvent.click(screen.getByRole("option", { name: "1.png" }), { ctrlKey: true });
    fireEvent.click(screen.getByRole("button", { name: "Remove Selected" }));
    await waitFor(() => expect(lastListPatch(api)).toEqual(["/x/3.png"]));

    fireEvent.click(screen.getByRole("button", { name: "Clear All" }));
    await waitFor(() => expect(lastListPatch(api)).toEqual([]));
    // Back to the book's pages.
    expect(await screen.findByRole("option", { name: "b1.png" })).toBeTruthy();
  });

  it("translates the stored list, in list order, with Translate All Pages", async () => {
    const { api } = makeApi({ list: ["/x/2.png", "/x/1.png"] });
    mount(api);
    await screen.findByText("2 images");
    await waitFor(() => expect(api.mangaPagesForFiles).toHaveBeenCalledWith(["/x/2.png", "/x/1.png"]));
    fireEvent.click(screen.getByRole("button", { name: /Translate All Pages/ }));
    await waitFor(() => expect(api.submitJob).toHaveBeenCalledWith("manga", ["/x/2.png", "/x/1.png"], {}));
  });

  it("picks a YOLOv8 model for the yolo detector (written to bubble_model_path)", async () => {
    const { api } = makeApi();
    mount(api);
    fireEvent.click(await screen.findByRole("button", { name: "Manga Options" }));
    const dialog = await screen.findByRole("dialog", { name: "Manga Options" });
    // the RT-DETR exports show for rtdetr_onnx; the YOLOv8 list only for yolo
    expect(within(dialog).queryByRole("radiogroup", { name: "YOLOv8 model" })).toBeNull();
    fireEvent.click(within(dialog).getByRole("radio", { name: "YOLOv8 (speech / text / manga)" }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ "manga_settings.ocr.detector_type": "yolo" }));
    const list = await within(dialog).findByRole("radiogroup", { name: "YOLOv8 model" });
    expect(within(dialog).queryByRole("radiogroup", { name: "RT-DETR ONNX export" })).toBeNull();
    // the model PySide6's dialog selects for yolo is checked; each export shows its download
    expect((within(list).getByRole("radio", { name: "YOLOv8 Speech (99 MB)" }) as HTMLInputElement).checked).toBe(true);
    expect(within(list).getByText("43 MB download")).toBeTruthy();
    fireEvent.click(within(list).getByRole("radio", { name: "YOLOv8 Manga (42.9 MB)" }));
    await waitFor(() =>
      expect(api.patch).toHaveBeenCalledWith({ "manga_settings.ocr.bubble_model_path": "ogkalu/manga-text-detector-yolov8s" }),
    );
    await waitFor(() =>
      expect((within(dialog).getByRole("radio", { name: "YOLOv8 Manga (42.9 MB)" }) as HTMLInputElement).checked).toBe(true),
    );
  });

  it("renders the options: RT-DETR quants, unavailable choices with reasons, and writes values", async () => {
    const { api } = makeApi();
    mount(api);
    fireEvent.click(await screen.findByRole("button", { name: "Manga Options" }));
    const dialog = await screen.findByRole("dialog", { name: "Manga Options" });

    for (const label of [
      "Full (detector.onnx, 168 MB)",
      "INT8 (detector_int8.onnx, 43.8 MB)",
      "V4 Small INT8 (detector-v4-s_int8.onnx, 11.1 MB)",
    ]) {
      expect(within(dialog).getByRole("radio", { name: label })).toBeTruthy();
    }
    // Not-installed choices show their download size.
    expect(within(dialog).getByText("11 MB download")).toBeTruthy();
    // Unavailable detector types are disabled, with the reason.
    expect((within(dialog).getByRole("radio", { name: "RT-DETR (PyTorch)" }) as HTMLInputElement).disabled).toBe(true);
    expect(within(dialog).getByText("Needs PyTorch; no ONNX export")).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("radio", { name: "INT8 (detector_int8.onnx, 43.8 MB)" }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ "manga_settings.ocr.rtdetr_onnx_variant": "detector_int8.onnx" }));

    // OCR providers: unavailable ones are disabled in the dropdown with their reason.
    fireEvent.click(within(dialog).getByRole("button", { name: "OCR provider" }));
    const qwen = await screen.findByRole("option", { name: /Qwen2-VL/ });
    expect((qwen as HTMLButtonElement).disabled).toBe(true);
    expect(qwen.textContent).toContain("Needs PyTorch; no ONNX export");
    expect(screen.getByRole("option", { name: /manga-ocr/ }).textContent).toContain("444 MB download");
    fireEvent.click(screen.getByRole("option", { name: /Google Cloud Vision/ }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ manga_ocr_provider: "google" }));
    expect(await within(dialog).findByLabelText("Google Cloud Vision credentials")).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("button", { name: "OCR provider" }));
    fireEvent.click(await screen.findByRole("option", { name: /^Azure Computer Vision/ }));
    expect(await within(dialog).findByLabelText("Azure Computer Vision key")).toBeTruthy();
    expect((within(dialog).getByLabelText("Azure Computer Vision key") as HTMLInputElement).type).toBe("password");
    expect(within(dialog).getByLabelText("Azure Computer Vision endpoint")).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("button", { name: "OCR provider" }));
    fireEvent.click(await screen.findByRole("option", { name: /Azure Document Intelligence/ }));
    expect(await within(dialog).findByLabelText("Azure Document Intelligence key")).toBeTruthy();
    expect(within(dialog).getByLabelText("Azure Document Intelligence endpoint")).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("button", { name: "OCR provider" }));
    fireEvent.click(await screen.findByRole("option", { name: /RapidOCR/ }));
    expect(await within(dialog).findByRole("radiogroup", { name: "RapidOCR language" })).toBeTruthy();
    fireEvent.click(within(dialog).getByRole("radio", { name: "Korean" }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ rapidocr_language: "korean" }));

    // mat / ollama / sd_local run the picked .onnx file: a Model file row with Browse.
    expect(within(dialog).queryByLabelText("Inpainting model file")).toBeNull();
    fireEvent.click(within(dialog).getByRole("button", { name: "Local inpainting model" }));
    fireEvent.click(await screen.findByRole("option", { name: /^mat/ }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ manga_local_inpaint_model: "mat" }));
    expect(await within(dialog).findByLabelText("Inpainting model file")).toBeTruthy();
    expect(within(dialog).getByText("MAT's own checkpoint needs PyTorch")).toBeTruthy();
    pickPaths.mockResolvedValue(["/m/inpaint.onnx"]);
    fireEvent.click(within(dialog).getByRole("button", { name: "Browse for an inpainting model" }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ manga_mat_model_path: "/m/inpaint.onnx" }));
    expect(pickPaths).toHaveBeenLastCalledWith({ filters: [{ name: "ONNX inpainting models", extensions: ["onnx"] }] });

    // API cleaning shows the image-edit fields.
    fireEvent.click(within(dialog).getByRole("radio", { name: "API (image edit model, recommended)" }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ manga_inpaint_method: "api" }));
    const prompt = await within(dialog).findByLabelText("Image edit system prompt");
    expect(prompt.getAttribute("placeholder")).toMatch(/^Remove the written text from this image\./);
    fireEvent.click(within(dialog).getByRole("switch", { name: "Use a custom image edit endpoint" }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ use_custom_image_edit_endpoint: true }));
    const endpoint = await within(dialog).findByLabelText("Image edit endpoint URL");
    fireEvent.change(endpoint, { target: { value: "https://edit.example/v1" } });
    fireEvent.blur(endpoint);
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ custom_image_edit_endpoint: "https://edit.example/v1" }));
    expect(within(dialog).getByLabelText("Image edit model")).toBeTruthy();

    // Replicate shows its key, model and prompt.
    fireEvent.click(within(dialog).getByRole("radio", { name: "Replicate (cloud)" }));
    expect(await within(dialog).findByLabelText("Replicate API key")).toBeTruthy();
    expect(within(dialog).getByRole("button", { name: "Cloud inpainting model" })).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("switch", { name: "Skip inpainting" }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ manga_skip_inpainting: true }));
  });

  it("lists the Korean crop readers after Hayai OCR, PaddleOCR-VL disabled with its reason", async () => {
    const { api } = makeApi();
    mount(api);
    fireEvent.click(await screen.findByRole("button", { name: "Manga Options" }));
    const dialog = await screen.findByRole("dialog", { name: "Manga Options" });
    fireEvent.click(within(dialog).getByRole("button", { name: "OCR provider" }));
    await screen.findByRole("option", { name: /Hayai OCR/ });
    const names = screen.getAllByRole("option").map((o) => o.textContent ?? "");
    const at = names.findIndex((n) => n.startsWith("Hayai OCR"));
    expect(names[at + 1]).toContain("Qota-OCR (Korean + CJK, about 27 MB)");
    expect(names[at + 2]).toContain("PP-OCRv5 Korean (about 13 MB)");
    expect(names[at + 3]).toContain("PaddleOCR-VL 1.8 (most capable, about 1.8 GB, slow without a GPU)");
    const vl = screen.getByRole("option", { name: /PaddleOCR-VL/ }) as HTMLButtonElement;
    expect(vl.disabled).toBe(true);
    expect(vl.textContent).toContain("no CPU build for this machine (Intel Macs)");
    fireEvent.click(screen.getByRole("option", { name: /^Qota-OCR/ }));
    await waitFor(() => expect(api.patch).toHaveBeenCalledWith({ manga_ocr_provider: "qota-ocr" }));
  });

  it("the dependency screen lists only the returned items and opens the studio once the options need nothing local", async () => {
    const { api } = makeApi({ installed: false });
    mount(api);
    const list = await screen.findByRole("list", { name: "Needed downloads" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(2);
    expect(within(list).getByText("ONNX Runtime 1.22.0")).toBeTruthy();
    expect(within(list).getByText("RT-DETR INT8")).toBeTruthy();
    expect(screen.queryByText(/LaMa/)).toBeNull();
    expect(screen.queryByText(/two local models/)).toBeNull();
    expect(api.downloadMangaDeps).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Manga Options" }));
    const dialog = await screen.findByRole("dialog", { name: "Manga Options" });
    expect(within(dialog).getByText(/Local downloads needed for these settings: 116 MB/)).toBeTruthy();
    fireEvent.click(within(dialog).getByRole("radio", { name: "API (image edit model, recommended)" }));

    await waitFor(() => expect(screen.getByRole("button", { name: /Translate All Pages/ })).toBeTruthy());
    expect(api.downloadMangaDeps).not.toHaveBeenCalled();
  });
});

describe("image list helpers", () => {
  it("appends without duplicates and moves entries", () => {
    expect(appendUnique(["C:\\a\\1.png"], ["c:/a/1.png", "C:\\a\\2.png"])).toEqual(["C:\\a\\1.png", "C:\\a\\2.png"]);
    expect(moveSelected(["a", "b", "c", "d"], new Set(["c", "d"]), -1)).toEqual(["a", "c", "d", "b"]);
    expect(moveSelected(["a", "b", "c"], new Set(["a"]), -1)).toEqual(["a", "b", "c"]);
    expect(moveSelected(["a", "b", "c"], new Set(["a", "b"]), 1)).toEqual(["c", "a", "b"]);
    expect(moveTo(["a", "b", "c"], 0, 2)).toEqual(["b", "c", "a"]);
  });
});

describe("experimental editing tools", () => {
  it("follow experimental_translate_all and draw strokes over the page until cleared", async () => {
    expect(experimentalToolsOn({ experimental_translate_all: true })).toBe(true);
    expect(experimentalToolsOn({})).toBe(false);
    expect(strokePath([[1, 2]])).toBe("M 1 2 L 1 2");
    expect(strokePath([[1, 2], [3, 4]])).toBe("M 1 2 L 3 4");

    const off = makeApi();
    const first = mount(off.api);
    await screen.findByAltText("b1.png");
    expect(screen.queryByTitle("Brush [EXPERIMENTAL]")).toBeNull();
    first.unmount();

    const { api } = makeApi();
    api.config.mockResolvedValue({ config: { manga_image_list: [], experimental_translate_all: true }, state: {}, path: "config.json" });
    const { container } = mount(api);
    const img = (await screen.findByAltText("b1.png")) as HTMLImageElement;
    Object.defineProperty(img, "naturalWidth", { value: 800 });
    Object.defineProperty(img, "naturalHeight", { value: 1200 });
    fireEvent.load(img);
    const layer = await screen.findByTestId("stroke-layer");
    expect(layer.getAttribute("viewBox")).toBe("0 0 800 1200");

    fireEvent.click(await screen.findByTitle("Brush [EXPERIMENTAL]"));
    fireEvent.change(screen.getByRole("slider", { name: "Brush size" }), { target: { value: "35" } });
    fireEvent.pointerDown(layer, { clientX: 10, clientY: 10, pointerId: 1 });
    fireEvent.pointerMove(layer, { clientX: 20, clientY: 20, pointerId: 1 });
    fireEvent.pointerUp(layer, { pointerId: 1 });
    const paths = container.querySelectorAll('[data-testid="stroke-layer"] path');
    expect(paths.length).toBe(1);
    expect(paths[0].getAttribute("stroke-width")).toBe("35");
    expect(paths[0].getAttribute("stroke")).toBe("rgba(255, 0, 0, 0.706)");

    fireEvent.click(screen.getByTitle("Clear Strokes [EXPERIMENTAL]"));
    expect(container.querySelectorAll('[data-testid="stroke-layer"] path').length).toBe(0);
  });
});