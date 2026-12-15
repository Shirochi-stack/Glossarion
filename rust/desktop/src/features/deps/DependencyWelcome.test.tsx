import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, FfmpegStatus, MangaDepsStatus, RuntimeDepsStatus, TorchStatus } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";
import { DependencyWelcome, useDepsWelcome } from "./DependencyWelcome";

const idle = { running: false, item: "", phase: "", done_bytes: 0, total_bytes: 0, error: null, cancelled: false };

function torchStatus(): TorchStatus {
  return {
    version: "2.14.1", supported: true, platform: "windows x86_64", gpu_kind: "cuda",
    variants: [
      { device: "cpu", label: "CPU", archive: "libtorch-win-shared-with-deps-2.14.1+cpu.zip", url: "", size: 201_165_149, unpacked_bytes: 308_892_939, installed: false },
      { device: "gpu", label: "GPU (CUDA 12.6, NVIDIA)", archive: "libtorch-win-shared-with-deps-2.14.1+cu126.zip", url: "", size: 5_158_600_319, unpacked_bytes: 4_022_519_501, installed: false },
    ],
    device: "cpu", installed: null, nvidia_gpus: 1, check: null, note: "libtorch 2.14.1", progress: idle,
  };
}

function ffmpegStatus(): FfmpegStatus {
  return {
    version: "6.1.1", supported: true, platform: "windows x86_64", installed: false, path: null,
    archive: "ffmpeg-win32-x64.gz", url: "", size: 30_408_843, unpacked_bytes: 82_391_552,
    note: "ffmpeg 6.1.1, a static build downloaded at runtime.", progress: idle,
  };
}

function runtime(done: boolean): RuntimeDepsStatus {
  const item = (id: string, size: number, group = "tokenizer") => ({
    id, group, name: `Data file ${id}`, description: "", fallback: "", version: "v",
    file: `${id}.bin`, url: "", size, sha256: "", installed: false, path: "",
    progress: { running: false, done_bytes: 0, error: null },
  });
  return {
    items: [
      item("o200k_base", 3_613_922), item("cl100k_base", 1_681_126),
      item("minilm_onnx", 90_405_214, "qa_embedding"), item("minilm_vocab", 231_508, "qa_embedding"),
    ],
    welcome: { done, choice: done ? { tokenizer: true, manga: false } : null },
    deps_dir: "/data/deps",
    compute: { device: "cpu", gpu_kind: "cuda" },
    torch: torchStatus(),
    ffmpeg: ffmpegStatus(),
    pdfium: {
      build: "chromium/8206", supported: true, platform: "windows x86_64", archive: "pdfium-win-x64.tgz", url: "",
      size: 4_136_978, installed: false, note: "Draws PDF pages as images", progress: idle,
    },
  };
}

const manga: MangaDepsStatus = {
  installed: false, supported: true, platform: "windows x86_64", ort_version: "1.22.0",
  deps_dir: "/data/deps", models_dir: "/data/models/manga", items: [], download_bytes: 250 * 1024 * 1024,
  progress: idle,
};

function fakeApi(done: boolean) {
  const calls: string[] = [];
  const api = {
    runtimeDeps: vi.fn(async () => runtime(done)),
    mangaDeps: vi.fn(async () => manga),
    downloadRuntimeDeps: vi.fn(async () => runtime(true)),
    downloadMangaDeps: vi.fn(async () => { calls.push("manga"); return manga; }),
    cancelRuntimeDeps: vi.fn(async () => runtime(true)),
    cancelMangaDeps: vi.fn(async () => manga),
    saveDepsWelcome: vi.fn(async () => runtime(true)),
    setComputeDevice: vi.fn(async (device: string) => { calls.push(`compute:${device}`); return runtime(true); }),
    downloadTorch: vi.fn(async (device: string) => { calls.push(`torch:${device}`); return runtime(true); }),
    cancelTorch: vi.fn(async () => runtime(true)),
    checkTorch: vi.fn(async () => runtime(true)),
    downloadFfmpeg: vi.fn(async () => { calls.push("ffmpeg"); return runtime(true); }),
    cancelFfmpeg: vi.fn(async () => runtime(true)),
    downloadPdfium: vi.fn(async () => { calls.push("pdfium"); return runtime(true); }),
    cancelPdfium: vi.fn(async () => runtime(true)),
  };
  useWorkspace.setState({ api: api as unknown as Api });
  return { api, calls };
}

describe("DependencyWelcome", () => {
  beforeEach(() => {
    act(() => useDepsWelcome.setState({ open: false }));
  });

  it("shows on first run", async () => {
    fakeApi(false);
    render(<DependencyWelcome />);
    expect(await screen.findByRole("dialog", { name: "Optional downloads" })).toBeTruthy();
  });

  it("stays away once answered", async () => {
    const { api } = fakeApi(true);
    render(<DependencyWelcome />);
    await waitFor(() => expect(api.runtimeDeps).toHaveBeenCalled());
    await act(async () => { await Promise.resolve(); });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("has manga and PyTorch off and the tokenizer tables on by default", async () => {
    fakeApi(false);
    render(<DependencyWelcome />);
    const mangaSwitch = await screen.findByRole("switch", { name: "Manga (ONNX Runtime + models)" });
    const tokSwitch = screen.getByRole("switch", { name: "Tokenizer tables" });
    const torchSwitch = screen.getByRole("switch", { name: "PyTorch" });
    expect(mangaSwitch.getAttribute("aria-checked")).toBe("false");
    expect(tokSwitch.getAttribute("aria-checked")).toBe("true");
    expect(torchSwitch.getAttribute("aria-checked")).toBe("false");
    expect(screen.getByText("250 MB")).toBeTruthy();
  });

  it("the PyTorch row offers CPU and GPU with the size of each, CPU selected", async () => {
    fakeApi(false);
    render(<DependencyWelcome />);
    const cpu = await screen.findByRole("tab", { name: "CPU" });
    const gpu = screen.getByRole("tab", { name: "GPU (CUDA)" });
    expect(cpu.getAttribute("aria-selected")).toBe("true");
    expect(gpu.getAttribute("aria-selected")).toBe("false");
    expect(screen.getByText(/CPU: 192 MB download, 295 MB on disk/)).toBeTruthy();
    expect(screen.getByText(/GPU \(CUDA 12\.6, NVIDIA\): 4\.80 GB download, 3\.75 GB on disk/)).toBeTruthy();
    // the row's own size follows the choice
    expect(screen.getByText("192 MB")).toBeTruthy();
    fireEvent.click(gpu);
    expect(screen.getByText("4.80 GB")).toBeTruthy();
  });

  it("Continue downloads only what is on", async () => {
    const { api } = fakeApi(false);
    render(<DependencyWelcome />);
    await screen.findByRole("dialog");
    await waitFor(() => expect((screen.getByText("Continue") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("Continue"));
    await waitFor(() => expect(api.downloadRuntimeDeps).toHaveBeenCalledWith(["o200k_base", "cl100k_base"]));
    expect(api.downloadMangaDeps).not.toHaveBeenCalled();
    expect(api.downloadTorch).not.toHaveBeenCalled();
    expect(api.setComputeDevice).not.toHaveBeenCalled();
    expect(api.saveDepsWelcome).toHaveBeenCalledWith({ tokenizer: true, embedding: false, manga: false, torch: false, ffmpeg: false, pdfium: false, device: "cpu" });
  });

  it("Continue follows the toggles", async () => {
    const { api } = fakeApi(false);
    render(<DependencyWelcome />);
    fireEvent.click(await screen.findByRole("switch", { name: "Manga (ONNX Runtime + models)" }));
    fireEvent.click(screen.getByRole("switch", { name: "Tokenizer tables" }));
    await waitFor(() => expect((screen.getByText("Continue") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("Continue"));
    await waitFor(() => expect(api.downloadMangaDeps).toHaveBeenCalledTimes(1));
    expect(api.downloadRuntimeDeps).not.toHaveBeenCalled();
    expect(api.saveDepsWelcome).toHaveBeenCalledWith({ tokenizer: false, embedding: false, manga: true, torch: false, ffmpeg: false, pdfium: false, device: "cpu" });
  });

  it("the QA sentence embeddings row is off by default and downloads only when turned on", async () => {
    const { api } = fakeApi(false);
    render(<DependencyWelcome />);
    const embSwitch = await screen.findByRole("switch", { name: "QA sentence embeddings" });
    expect(embSwitch.getAttribute("aria-checked")).toBe("false");
    expect(screen.getByText("86 MB")).toBeTruthy();
    fireEvent.click(embSwitch);
    fireEvent.click(screen.getByRole("switch", { name: "Tokenizer tables" }));
    await waitFor(() => expect((screen.getByText("Continue") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("Continue"));
    await waitFor(() => expect(api.downloadRuntimeDeps).toHaveBeenCalledWith(["minilm_onnx", "minilm_vocab"]));
    expect(api.downloadRuntimeDeps).toHaveBeenCalledTimes(1);
    expect(api.saveDepsWelcome).toHaveBeenCalledWith({ tokenizer: false, embedding: true, manga: false, torch: false, ffmpeg: false, pdfium: false, device: "cpu" });
  });

  it("PyTorch on downloads the CPU build by default", async () => {
    const { api } = fakeApi(false);
    render(<DependencyWelcome />);
    fireEvent.click(await screen.findByRole("switch", { name: "PyTorch" }));
    await waitFor(() => expect((screen.getByText("Continue") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("Continue"));
    await waitFor(() => expect(api.downloadTorch).toHaveBeenCalledWith("cpu"));
    expect(api.setComputeDevice).not.toHaveBeenCalled();
  });

  it("the GPU choice goes to the PyTorch download and picks the ONNX Runtime build first", async () => {
    const { api, calls } = fakeApi(false);
    render(<DependencyWelcome />);
    fireEvent.click(await screen.findByRole("switch", { name: "PyTorch" }));
    fireEvent.click(screen.getByRole("switch", { name: "Manga (ONNX Runtime + models)" }));
    fireEvent.click(screen.getByRole("tab", { name: "GPU (CUDA)" }));
    await waitFor(() => expect((screen.getByText("Continue") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("Continue"));
    await waitFor(() => expect(api.downloadMangaDeps).toHaveBeenCalledTimes(1));
    expect(api.downloadTorch).toHaveBeenCalledWith("gpu");
    expect(api.setComputeDevice).toHaveBeenCalledWith("gpu");
    expect(calls.indexOf("compute:gpu")).toBeLessThan(calls.indexOf("manga"));
    expect(api.saveDepsWelcome).toHaveBeenCalledWith({ tokenizer: true, embedding: false, manga: true, torch: true, ffmpeg: false, pdfium: false, device: "gpu" });
  });

  it("Skip downloads nothing and remembers the answer", async () => {
    const { api } = fakeApi(false);
    render(<DependencyWelcome />);
    await screen.findByRole("dialog");
    fireEvent.click(screen.getByText("Skip"));
    await waitFor(() => expect(api.saveDepsWelcome).toHaveBeenCalled());
    expect(api.downloadRuntimeDeps).not.toHaveBeenCalled();
    expect(api.downloadMangaDeps).not.toHaveBeenCalled();
    expect(api.downloadTorch).not.toHaveBeenCalled();
    expect(api.downloadFfmpeg).not.toHaveBeenCalled();
    expect(api.downloadPdfium).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(api.saveDepsWelcome).toHaveBeenCalledWith({ tokenizer: false, embedding: false, manga: false, torch: false, ffmpeg: false, pdfium: false, skipped: true });
  });

  it("ffmpeg is off by default, shows its size and downloads only when turned on", async () => {
    const { api } = fakeApi(false);
    render(<DependencyWelcome />);
    const sw = await screen.findByRole("switch", { name: "ffmpeg" });
    expect(sw.getAttribute("aria-checked")).toBe("false");
    expect(screen.getByText("29 MB download, 79 MB on disk")).toBeTruthy();
    fireEvent.click(sw);
    await waitFor(() => expect((screen.getByText("Continue") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("Continue"));
    await waitFor(() => expect(api.downloadFfmpeg).toHaveBeenCalledTimes(1));
    expect(api.saveDepsWelcome).toHaveBeenCalledWith({ tokenizer: true, embedding: false, manga: false, torch: false, ffmpeg: true, pdfium: false, device: "cpu" });
  });

  it("ffmpeg without a build for this system is shown disabled with the reason", async () => {
    const { api } = fakeApi(false);
    const unsupported = { ...runtime(false), ffmpeg: { ...ffmpegStatus(), supported: false, size: 0, unpacked_bytes: 0, note: "No ffmpeg build is offered for windows aarch64." } };
    api.runtimeDeps.mockImplementation(async () => unsupported);
    render(<DependencyWelcome />);
    const sw = await screen.findByRole("switch", { name: "ffmpeg" });
    await waitFor(() => expect(sw.hasAttribute("disabled") || sw.getAttribute("aria-disabled") === "true").toBe(true));
    expect(screen.getByText("No ffmpeg build is offered for windows aarch64.")).toBeTruthy();
  });

  it("offers the PDF page renderer off by default and downloads it when turned on", async () => {
    const { api } = fakeApi(false);
    render(<DependencyWelcome />);
    const pdfSwitch = await screen.findByRole("switch", { name: "PDF page renderer" });
    expect(pdfSwitch.getAttribute("aria-checked")).toBe("false");
    expect(screen.getByText("3.9 MB")).toBeTruthy();
    fireEvent.click(pdfSwitch);
    await waitFor(() => expect((screen.getByText("Continue") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("Continue"));
    await waitFor(() => expect(api.downloadPdfium).toHaveBeenCalledTimes(1));
    expect(api.downloadTorch).not.toHaveBeenCalled();
    expect(api.saveDepsWelcome).toHaveBeenCalledWith({ tokenizer: true, embedding: false, manga: false, torch: false, ffmpeg: false, pdfium: true, device: "cpu" });
  });
});
