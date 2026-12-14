import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, MangaDepsStatus, RuntimeDepsStatus } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";
import { DependencyWelcome, useDepsWelcome } from "./DependencyWelcome";

function runtime(done: boolean): RuntimeDepsStatus {
  const item = (id: string, size: number) => ({
    id, group: "tokenizer", name: `Tokenizer table ${id}`, description: "", fallback: "", version: "v",
    file: `${id}.tiktoken`, url: "", size, sha256: "", installed: false, path: "",
    progress: { running: false, done_bytes: 0, error: null },
  });
  return {
    items: [item("o200k_base", 3_613_922), item("cl100k_base", 1_681_126)],
    welcome: { done, choice: done ? { tokenizer: true, manga: false } : null },
    deps_dir: "/data/deps",
  };
}

const manga: MangaDepsStatus = {
  installed: false, supported: true, platform: "windows x86_64", ort_version: "1.22.0",
  deps_dir: "/data/deps", models_dir: "/data/models/manga", items: [], download_bytes: 250 * 1024 * 1024,
  progress: { running: false, item: "", phase: "", done_bytes: 0, total_bytes: 0, error: null, cancelled: false },
};

function fakeApi(done: boolean) {
  const api = {
    runtimeDeps: vi.fn(async () => runtime(done)),
    mangaDeps: vi.fn(async () => manga),
    downloadRuntimeDeps: vi.fn(async () => runtime(true)),
    downloadMangaDeps: vi.fn(async () => manga),
    cancelRuntimeDeps: vi.fn(async () => runtime(true)),
    cancelMangaDeps: vi.fn(async () => manga),
    saveDepsWelcome: vi.fn(async () => runtime(true)),
  };
  useWorkspace.setState({ api: api as unknown as Api });
  return api;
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
    const api = fakeApi(true);
    render(<DependencyWelcome />);
    await waitFor(() => expect(api.runtimeDeps).toHaveBeenCalled());
    await act(async () => { await Promise.resolve(); });
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("has manga off and the tokenizer tables on by default", async () => {
    fakeApi(false);
    render(<DependencyWelcome />);
    const mangaSwitch = await screen.findByRole("switch", { name: "Manga (ONNX Runtime + models)" });
    const tokSwitch = screen.getByRole("switch", { name: "Tokenizer tables" });
    expect(mangaSwitch.getAttribute("aria-checked")).toBe("false");
    expect(tokSwitch.getAttribute("aria-checked")).toBe("true");
    expect(screen.getByText("250 MB")).toBeTruthy();
  });

  it("Continue downloads only what is on", async () => {
    const api = fakeApi(false);
    render(<DependencyWelcome />);
    await screen.findByRole("dialog");
    await waitFor(() => expect((screen.getByText("Continue") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("Continue"));
    await waitFor(() => expect(api.downloadRuntimeDeps).toHaveBeenCalledWith(["o200k_base", "cl100k_base"]));
    expect(api.downloadMangaDeps).not.toHaveBeenCalled();
    expect(api.saveDepsWelcome).toHaveBeenCalledWith({ tokenizer: true, manga: false });
  });

  it("Continue follows the toggles", async () => {
    const api = fakeApi(false);
    render(<DependencyWelcome />);
    fireEvent.click(await screen.findByRole("switch", { name: "Manga (ONNX Runtime + models)" }));
    fireEvent.click(screen.getByRole("switch", { name: "Tokenizer tables" }));
    await waitFor(() => expect((screen.getByText("Continue") as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByText("Continue"));
    await waitFor(() => expect(api.downloadMangaDeps).toHaveBeenCalledTimes(1));
    expect(api.downloadRuntimeDeps).not.toHaveBeenCalled();
    expect(api.saveDepsWelcome).toHaveBeenCalledWith({ tokenizer: false, manga: true });
  });

  it("Skip downloads nothing and remembers the answer", async () => {
    const api = fakeApi(false);
    render(<DependencyWelcome />);
    await screen.findByRole("dialog");
    fireEvent.click(screen.getByText("Skip"));
    await waitFor(() => expect(api.saveDepsWelcome).toHaveBeenCalled());
    expect(api.downloadRuntimeDeps).not.toHaveBeenCalled();
    expect(api.downloadMangaDeps).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });
});
