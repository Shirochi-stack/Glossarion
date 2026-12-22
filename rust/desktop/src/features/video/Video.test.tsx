import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, JobInfo, VideoOptionsQuestion, VideoProgress, VideoSourceQuestion } from "../../lib/api";
import { isVideoOrAudio } from "../../lib/platform";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { ProgressWorkspace } from "../progress/ProgressWorkspace";
import { VideoQuestions } from "./VideoQuestions";

const source: VideoSourceQuestion = {
  kind: "video_source",
  title: "Subtitles found",
  text: "ep01.mkv already has subtitles. What should Glossarion translate?",
  rows: [
    { label: "Track 2 · English · ASS", choice: { kind: "track", index: 2, path: "" } },
    { label: "Track 3 · Japanese · SRT", choice: { kind: "track", index: 3, path: "" } },
    { label: "Track 4 · Japanese · PGS (picture subtitles, can't be read as text)", choice: null },
  ],
  transcribe: "Transcribe the audio instead",
  selected: { kind: "track", index: 3, path: "" },
  others: true,
  others_before: "For the other videos: use the subtitle track in",
  others_after: "when there is one, otherwise transcribe.",
  other_languages: [["auto", "any language"], ["ja", "Japanese"]],
  other_language: "ja",
  dont_ask: "Don't ask again (change it in Transcription Keys)",
};

const options: VideoOptionsQuestion = {
  kind: "video_options",
  title: "Video translation",
  transcribe: true,
  backend_text: "How should the audio be transcribed?",
  backends: [["local", "On this computer"], ["api", "With an API key (Transcription Keys): no API entry yet"]],
  backend: "local",
  keys: "🔑 Transcription Keys",
  audio_language_text: "Audio language:",
  audio_languages: [["auto", "Auto-detect"], ["ja", "Japanese"]],
  audio_language: "auto",
  output_text: "What should Glossarion make?",
  output_modes: [["mux", "Video with translated subtitles added (no re-encode)"], ["files", "Subtitle files only"]],
  output_mode: "mux",
  languages_text: "Translate into:",
  languages_tip: "Drag to change the order. The first one is the default track.",
  no_language: "Tick at least one language.",
  languages: [["English", true], ["Korean", false], ["French", false]],
  dont_ask: "Don't ask again (change it in Transcription Keys)",
};

const waiting = (question: object) => ({ id: "j1", kind: "translate", state: "waiting", question }) as unknown as JobInfo;

function ask(question: object) {
  const answerJob = vi.fn(async (_id: string, _answer: unknown) => ({ ok: true }));
  const videoBackends = vi.fn(async () => ({ backends: [["local", "On this computer"], ["api", "With an API key: groq/whisper"]] }));
  const keyPools = vi.fn(async () => ({ pools: [] }));
  const providers = vi.fn(async () => ({ providers: [] }));
  useWorkspace.setState({ api: { answerJob, videoBackends, keyPools, providers } as unknown as Api, currentJob: waiting(question) });
  render(<VideoQuestions />);
  return answerJob;
}

describe("Video questions", () => {
  beforeEach(() => {
    useSettings.setState({ api: null, config: {}, state: {} });
  });

  it("asks which subtitles to translate; picture subtitles can't be picked", async () => {
    const answerJob = ask(source);
    const radio = (name: RegExp) => screen.getByRole("radio", { name }) as HTMLInputElement;
    expect(radio(/Track 3/).checked).toBe(true);
    expect(radio(/PGS/).disabled).toBe(true);
    expect(screen.getByText("when there is one, otherwise transcribe.")).toBeTruthy();
    fireEvent.click(radio(/Transcribe the audio instead/));
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    expect(answerJob).toHaveBeenCalledWith("j1", {
      choice: { kind: "transcribe", index: -1, path: "" }, other_language: "ja", dont_ask: true,
    });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    // the same question of the next run is a new one
    useWorkspace.setState({ currentJob: null });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    useWorkspace.setState({ currentJob: waiting(source) });
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));
    expect(answerJob).toHaveBeenLastCalledWith("j1", null);
  });

  it("asks for the service, the output and the languages in order", async () => {
    const answerJob = ask(options);
    const list = screen.getByRole("list", { name: "Translate into:" });
    const start = screen.getByRole("button", { name: "Start" }) as HTMLButtonElement;
    fireEvent.click(within(list).getByRole("checkbox", { name: "English" }));
    expect(screen.getByText("Tick at least one language.")).toBeTruthy();
    expect(start.disabled).toBe(true);
    fireEvent.click(within(list).getByRole("checkbox", { name: "English" }));
    fireEvent.click(within(list).getByRole("checkbox", { name: "French" }));
    const rows = () => within(list).getAllByRole("listitem");
    fireEvent.dragStart(rows()[2]);
    fireEvent.dragOver(rows()[0]);
    fireEvent.dragEnd(rows()[0]);
    expect(rows().map((r) => r.textContent)).toEqual(["French", "English", "Korean"]);
    fireEvent.click(screen.getByRole("radio", { name: "Subtitle files only" }));
    fireEvent.click(screen.getByRole("radio", { name: /With an API key/ }));
    fireEvent.click(start);
    expect(answerJob).toHaveBeenCalledWith("j1", {
      backend: "api", audio_language: "auto", output_mode: "files", languages: ["French", "English"], dont_ask: false,
    });
  });

  it("opens Transcription Keys over the question and shows the entry added there", async () => {
    ask(options);
    fireEvent.click(screen.getByRole("button", { name: "🔑 Transcription Keys" }));
    fireEvent.click(await screen.findByRole("button", { name: "Back" }));
    expect(await screen.findByRole("radio", { name: "With an API key: groq/whisper" })).toBeTruthy();
    expect(screen.getByRole("dialog", { name: "Video translation" })).toBeTruthy();
  });

  it("leaves the glossary review to its own banner", () => {
    ask({ type: "glossary_review", path: "/g.csv" });
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("Progress Manager: a video", () => {
  const video: VideoProgress = {
    book_id: "v",
    title: "ep01",
    folder: "/out/ep01",
    stages: [
      { kind: "source", key: "source", label: "Subtitles (Japanese)", status: "transcribed", text: "Transcribed", detail: "ep01.srt", path: "/out/ep01/source/ep01.srt" },
      { kind: "part", key: 0, label: "Audio part 1 · 0:00 to 11:41", status: "done", text: "Done", detail: "90 lines" },
      { kind: "part", key: 1, label: "Audio part 2 · 11:41 to 23:40", status: "failed", text: "Failed", detail: "Timeout" },
      { kind: "language", key: "en", label: "English", status: "done", text: "Done", detail: "ep01.en.srt", book_id: "v::en" },
      { kind: "language", key: "ko", label: "Korean", status: "pending", text: "Pending", detail: "" },
      { kind: "output", key: "output", label: "Output: Video", status: "pending", text: "Pending", detail: "" },
    ],
  };

  it("shows its steps, does them again, and opens a language's batches", async () => {
    const api = {
      videoProgress: vi.fn(async () => video),
      retranscribeVideo: vi.fn(async () => ({ ok: true })),
      retranslateVideo: vi.fn(async () => ({ ok: true })),
      videoOutput: vi.fn(async () => ({})),
      progress: vi.fn(async () => ({
        folder: "/out/ep01/en",
        summary: { total: 1, completed: 1, failed: 0, in_progress: 0, pending: 0, qa_failed: 0 },
        chapters: [{ key: "1", title: "Cues 1-40", status: "completed", qa_failed: false, qa_issues: [], model: "m", chunks: 1, output_file: "sub_0001.html" }],
      })),
    };
    useSettings.setState({ config: {}, state: {} });
    useWorkspace.setState({
      api: api as unknown as Api,
      currentJob: null,
      books: [{ path: "/in/ep01.mkv", source_path: "/in/ep01.mkv", output_folder: "/out/ep01" }] as never,
      progressBookPath: "/in/ep01.mkv",
      activeBookPath: "/in/ep01.mkv",
    });
    render(<ProgressWorkspace />);
    expect(await screen.findByText("Audio part 2 · 11:41 to 23:40")).toBeTruthy();
    const button = (name: RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement;
    expect(button(/Transcribe Again/).disabled).toBe(true);
    fireEvent.click(screen.getByRole("checkbox", { name: /Audio part 2/ }));
    fireEvent.click(button(/Transcribe Again \(1\)/));
    await waitFor(() => expect(api.retranscribeVideo).toHaveBeenCalledWith("/in/ep01.mkv", [1]));
    await waitFor(() => expect(button(/Make the Output Again/).disabled).toBe(false));
    fireEvent.click(screen.getByRole("checkbox", { name: "Korean" }));
    fireEvent.click(button(/Retranslate Language \(1\)/));
    await waitFor(() => expect(api.retranslateVideo).toHaveBeenCalledWith("/in/ep01.mkv", "ko"));
    await waitFor(() => expect(button(/Make the Output Again/).disabled).toBe(false));
    fireEvent.click(button(/Make the Output Again/));
    await waitFor(() => expect(api.videoOutput).toHaveBeenCalledWith("/in/ep01.mkv"));
    expect(api.progress).not.toHaveBeenCalled();

    expect(screen.queryByRole("tab", { name: "Korean" })).toBeNull();
    fireEvent.click(screen.getByRole("tab", { name: "English" }));
    expect(await screen.findByText("Cues 1-40")).toBeTruthy();
    expect(api.progress).toHaveBeenCalledWith("v::en");
    expect(screen.queryByText("Audio part 2 · 11:41 to 23:40")).toBeNull();
  });

  it("knows video and audio files by their extension", () => {
    expect(["/a/b.MKV", "c.mp3", "d.webm"].every(isVideoOrAudio)).toBe(true);
    expect(["/a/b.epub", "/x.mkv/y", "srt"].some(isVideoOrAudio)).toBe(false);
  });
});
