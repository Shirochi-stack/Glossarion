import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Api, DownloadQuestion } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { DownloadConfirm } from "./DownloadConfirm";

const question: DownloadQuestion = {
  id: 7,
  title: "KoboldCpp download",
  text: "Voice model koboldcpp/tts/x.gguf needs a one-time download of 2.7 GB:\n\n  • koboldcpp/tts/x.gguf: 2.5 GB (Hugging Face)\n\nInto: /data/koboldcpp\n\nDownload now?",
  items: [{ label: "koboldcpp/tts/x.gguf", size: 2_458_856_928, source: "Hugging Face" }],
  total: 2_458_856_928,
  folder: "/data/koboldcpp",
};

function fakeApi(questions: DownloadQuestion[]) {
  let left = [...questions];
  const api = {
    downloadQuestions: vi.fn(async () => ({ questions: left })),
    answerDownload: vi.fn(async (id: number) => {
      left = left.filter((q) => q.id !== id);
      return { ok: true };
    }),
    answerQuestion: vi.fn(async (id: number, choice: string, remember: boolean) => {
      left = left.filter((q) => q.id !== id);
      return { ok: true, saved: remember ? { transcription_local_device: choice } : {} };
    }),
  };
  useWorkspace.setState({ api: api as unknown as Api });
  return api;
}

describe("DownloadConfirm", () => {
  it("shows the engine's question with every file and sends Download", async () => {
    const api = fakeApi([question]);
    render(<DownloadConfirm />);
    expect(await screen.findByText("KoboldCpp download")).toBeTruthy();
    expect(screen.getByText(/2\.5 GB \(Hugging Face\)/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Download" }));
    await waitFor(() => expect(api.answerDownload).toHaveBeenCalledWith(7, true));
    await waitFor(() => expect(screen.queryByText("KoboldCpp download")).toBeNull());
  });

  it("answers No on Cancel", async () => {
    const api = fakeApi([question]);
    render(<DownloadConfirm />);
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(api.answerDownload).toHaveBeenCalledWith(7, false));
  });

  it("asks the GPU question with its own buttons and keeps a remembered answer", async () => {
    const gpu: DownloadQuestion = {
      id: 8,
      title: "Speed up transcription?",
      text: "GeForce RTX found. The GPU build of KoboldCpp transcribes several times faster.",
      items: [],
      total: 0,
      folder: "",
      choices: [
        { id: "gpu", label: "Use GPU (download about 692 MB)" },
        { id: "cpu", label: "Continue on CPU" },
        { id: "api", label: "Use an API key instead" },
      ],
      remember: "Don't ask again (change it in Transcription Keys)",
    };
    useSettings.setState({ config: { model: "m" } });
    const api = fakeApi([gpu]);
    const { unmount } = render(<DownloadConfirm />);
    expect(await screen.findByRole("button", { name: "Use GPU (download about 692 MB)" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Download" })).toBeNull();
    fireEvent.click(screen.getByLabelText(/Don't ask again/));
    fireEvent.click(screen.getByRole("button", { name: "Continue on CPU" }));
    await waitFor(() => expect(api.answerQuestion).toHaveBeenCalledWith(8, "cpu", true));
    await waitFor(() => expect(useSettings.getState().config).toEqual({ model: "m", transcription_local_device: "cpu" }));
    unmount();

    const closed = fakeApi([gpu]);
    render(<DownloadConfirm />);
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(closed.answerQuestion).toHaveBeenCalledWith(8, "", false));
  });

  it("shows nothing when nothing waits", async () => {
    const api = fakeApi([]);
    render(<DownloadConfirm />);
    await waitFor(() => expect(api.downloadQuestions).toHaveBeenCalled());
    expect(screen.queryByRole("button", { name: "Download" })).toBeNull();
  });
});
