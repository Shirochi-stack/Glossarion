import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Api, DownloadQuestion } from "../../lib/api";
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

  it("shows nothing when nothing waits", async () => {
    const api = fakeApi([]);
    render(<DownloadConfirm />);
    await waitFor(() => expect(api.downloadQuestions).toHaveBeenCalled());
    expect(screen.queryByRole("button", { name: "Download" })).toBeNull();
  });
});
