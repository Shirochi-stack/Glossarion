import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Api, PackageStatus, PackagesStatus } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";
import { ERR_CANCELLED, PackagesPanel, formatPackageSize, progressText } from "./PackagesPanel";

const idle = { running: false, item: "", phase: "", done_bytes: 0, total_bytes: 0, error: null, cancelled: false };

function pkg(id: string, title: string, group: string, state: PackageStatus["state"], extra: Partial<PackageStatus> = {}): PackageStatus {
  const labels = { built_in: "Built in", installed: "Installed", missing: "Not installed", unavailable: "Not available here" };
  return {
    id, title, purpose: `${title} purpose.`, group, state, label: labels[state], size: 0, size_text: "", items: [],
    installable: state === "missing", removable: state === "installed", locked: id === "app", included_in: null,
    restart_required: false, reason: null, progress: idle, ...extra,
  };
}

function list(over: Record<string, Partial<PackageStatus>> = {}, busy: string | null = null): PackagesStatus {
  const rows = [
    pkg("app", "Glossarion", "mandatory", "built_in", { installable: false }),
    pkg("manga", "Manga translation", "recommended", "missing", {
      size: 450_000_000, size_text: "429 MB",
      items: [
        { name: "ONNX Runtime 1.22.0", installed: false, size: 72_368_545 },
        { name: "RT-DETR", installed: true, size: 0 },
      ],
    }),
    pkg("gpu", "PyTorch (GPU)", "recommended", "missing", { size: 5_471_341_025, size_text: "5.1 GB", variant_of: "pytorch" }),
    pkg("pytorch", "PyTorch (CPU)", "recommended", "installed"),
    pkg("huggingface", "Hugging Face models", "optional", "unavailable", { installable: false, reason: "Glossarion Rust runs RT-DETR in Manga translation and has no Qwen-Image-Edit cleaning." }),
    pkg("qa_truncation", "QA truncation check", "optional", "missing", { size_text: "86 MB" }),
    pkg("argos", "Offline translator", "optional", "unavailable", { installable: false, reason: "Glossarion Rust has no Argos Translate." }),
    pkg("ffmpeg", "Video subtitles (ffmpeg)", "optional", "missing", { size_text: "56 MB" }),
  ].map((p) => ({ ...p, ...(over[p.id] ?? {}) }));
  return {
    packages: rows,
    groups: [["mandatory", "Mandatory"], ["recommended", "Recommended"], ["optional", "Optional"]],
    nvidia_gpu: true, gpu_name: "NVIDIA GeForce RTX 4090", busy, folder: "/data/deps", restart_note: "Restart Glossarion to finish.",
  };
}

function fakeApi(initial: PackagesStatus) {
  let current = initial;
  const api = {
    packages: vi.fn(async () => current),
    installPackage: vi.fn(async (id: string) => {
      current = list({ [id]: { progress: { ...idle, running: true, item: "ONNX Runtime 1.22.0", phase: "downloading", done_bytes: 45 * 1024 * 1024, total_bytes: 97 * 1024 * 1024 } } }, id);
      return current;
    }),
    cancelPackage: vi.fn(async (id: string) => {
      current = list({ [id]: { progress: { ...idle, cancelled: true, phase: "cancelled" } } });
      return current;
    }),
    removePackage: vi.fn(async (id: string) => {
      current = list({ [id]: { state: "missing", label: "Not installed", removable: false, installable: false, restart_required: true, reason: "Restart Glossarion to finish." } });
      return current;
    }),
  };
  useWorkspace.setState({ api: api as unknown as Api });
  return api;
}

describe("PackagesPanel", () => {
  afterEach(() => vi.useRealTimers());

  it("formats sizes and progress like the Python apps", () => {
    expect(formatPackageSize(0)).toBe("0 B");
    expect(formatPackageSize(512 * 1024)).toBe("512 KB");
    expect(formatPackageSize(72_368_545)).toBe("69 MB");
    expect(formatPackageSize(5.5 * 1024 * 1024)).toBe("5.5 MB");
    expect(formatPackageSize(5_158_600_319)).toBe("4.8 GB");
    expect(progressText("Manga translation", { ...idle, running: true, done_bytes: 43 * 1024 * 1024, total_bytes: 97 * 1024 * 1024 }))
      .toBe("Manga translation: 43 MB of 97 MB (44%)");
  });

  it("lists the packages in the Mandatory, Recommended and Optional groups", async () => {
    fakeApi(list());
    render(<PackagesPanel />);
    const mandatory = await screen.findByRole("list", { name: "Mandatory" });
    expect(within(mandatory).getByText("Glossarion")).toBeTruthy();
    expect(within(mandatory).getByText("Built in")).toBeTruthy();
    expect(within(mandatory).queryByRole("button")).toBeNull();
    const recommended = screen.getByRole("list", { name: "Recommended" });
    expect(within(recommended).getByText("Manga translation")).toBeTruthy();
    expect(within(recommended).getByText("429 MB")).toBeTruthy();
    // PyTorch: one entry with a CPU / GPU choice, on the build that is here (CPU)
    const torch = within(recommended).getByRole("listitem", { name: "PyTorch" });
    expect(within(recommended).queryByRole("listitem", { name: "PyTorch (GPU)" })).toBeNull();
    expect((within(torch).getByRole("radio", { name: "PyTorch (CPU)" }) as HTMLInputElement).checked).toBe(true);
    expect(within(torch).getByText("NVIDIA GeForce RTX 4090 found")).toBeTruthy();
    expect(within(torch).getByText("Installed")).toBeTruthy();
    // choosing GPU shows its size and Install
    fireEvent.click(within(torch).getByRole("radio", { name: "PyTorch (GPU)" }));
    expect(within(torch).getByText("5.1 GB")).toBeTruthy();
    expect(within(torch).getByRole("button", { name: "Install" })).toBeTruthy();
    const items = screen.getByRole("list", { name: "Manga translation downloads" });
    expect(within(items).getByText("69 MB")).toBeTruthy();
    expect(within(items).getByText("Installed")).toBeTruthy();
    const optional = screen.getByRole("list", { name: "Optional" });
    expect(within(optional).getAllByText("Not available here")).toHaveLength(2);
    expect(within(optional).getByText("Glossarion Rust has no Argos Translate.")).toBeTruthy();
    const argos = within(optional).getByRole("listitem", { name: "Offline translator" });
    expect(within(argos).queryByRole("button")).toBeNull();
    const ffmpeg = within(optional).getByRole("listitem", { name: "Video subtitles (ffmpeg)" });
    expect(within(ffmpeg).getByText("56 MB")).toBeTruthy();
    expect(within(ffmpeg).getByRole("button", { name: /Install/ })).toBeTruthy();
    expect(screen.getByText("Saved in /data/deps")).toBeTruthy();
  });

  it("None offers the Remove of the build that is here, behind the same question", async () => {
    const api = fakeApi(list());
    render(<PackagesPanel />);
    const torch = await screen.findByRole("listitem", { name: "PyTorch" });
    const radios = within(torch).getAllByRole("radio").map((r) => r.getAttribute("aria-label"));
    expect(radios).toEqual(["None", "PyTorch (CPU)", "PyTorch (GPU)"]);
    const none = within(torch).getByRole("radio", { name: "None" }) as HTMLInputElement;
    fireEvent.click(none);
    expect(none.checked).toBe(true);
    // the radio itself removes nothing
    expect(api.removePackage).not.toHaveBeenCalled();
    expect(within(torch).queryByRole("button", { name: "Install" })).toBeNull();
    fireEvent.click(within(torch).getByRole("button", { name: "Remove" }));
    expect(within(torch).getByText("Remove PyTorch (CPU)?")).toBeTruthy();
    await act(async () => {
      fireEvent.click(within(torch).getByRole("button", { name: "Remove" }));
    });
    expect(api.removePackage).toHaveBeenCalledWith("pytorch");
    // nothing is here now: None shows no buttons, only the restart note
    await waitFor(() => expect(within(torch).queryByRole("button")).toBeNull());
    expect((within(torch).getByRole("radio", { name: "None" }) as HTMLInputElement).checked).toBe(true);
  });

  it("starts on CPU when no build is here, and None then has no buttons", async () => {
    fakeApi(list({ pytorch: { state: "missing", label: "Not installed", removable: false, installable: true, size_text: "120 MB" } }));
    render(<PackagesPanel />);
    const torch = await screen.findByRole("listitem", { name: "PyTorch" });
    expect((within(torch).getByRole("radio", { name: "PyTorch (CPU)" }) as HTMLInputElement).checked).toBe(true);
    expect(within(torch).getByRole("button", { name: "Install" })).toBeTruthy();
    fireEvent.click(within(torch).getByRole("radio", { name: "None" }));
    expect(within(torch).queryByRole("button")).toBeNull();
    expect(within(torch).queryByText("120 MB")).toBeNull();
  });

  it("installs with progress and cancels", async () => {
    const api = fakeApi(list());
    render(<PackagesPanel />);
    const manga = await screen.findByRole("listitem", { name: "Manga translation" });
    fireEvent.click(within(manga).getByRole("button", { name: "Install" }));
    await waitFor(() => expect(api.installPackage).toHaveBeenCalledWith("manga"));
    expect(await screen.findByRole("progressbar", { name: "Manga translation download" })).toBeTruthy();
    expect(screen.getByText("Manga translation: 45 MB of 97 MB (46%)")).toBeTruthy();
    // other packages wait while one downloads
    const qa = screen.getByRole("listitem", { name: "QA truncation check" });
    expect((within(qa).getByRole("button", { name: "Install" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(within(screen.getByRole("listitem", { name: "Manga translation" })).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(api.cancelPackage).toHaveBeenCalledWith("manga"));
    expect(await screen.findByText(ERR_CANCELLED)).toBeTruthy();
  });

  it("asks before removing and says when a restart is needed", async () => {
    const api = fakeApi(list());
    render(<PackagesPanel />);
    const torch = await screen.findByRole("listitem", { name: "PyTorch" });
    fireEvent.click(within(torch).getByRole("button", { name: "Remove" }));
    expect(within(torch).getByText("Remove PyTorch (CPU)?")).toBeTruthy();
    fireEvent.click(within(torch).getByRole("button", { name: "Keep" }));
    expect(api.removePackage).not.toHaveBeenCalled();
    fireEvent.click(within(torch).getByRole("button", { name: "Remove" }));
    await act(async () => {
      fireEvent.click(within(torch).getByRole("button", { name: "Remove" }));
    });
    expect(api.removePackage).toHaveBeenCalledWith("pytorch");
    expect(await screen.findByRole("status")).toBeTruthy();
    expect(screen.getAllByText("Restart Glossarion to finish.").length).toBeGreaterThan(0);
  });

  it("shows the engine's refusal", async () => {
    const api = fakeApi(list());
    api.installPackage.mockRejectedValueOnce(new Error("Another package download is running."));
    render(<PackagesPanel />);
    const qa = await screen.findByRole("listitem", { name: "QA truncation check" });
    fireEvent.click(within(qa).getByRole("button", { name: "Install" }));
    expect(await screen.findByText("Another package download is running.")).toBeTruthy();
  });
});
