import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Api, JobInfo, VideoOptionsQuestion, VideoProgress, VideoSourceQuestion } from "../../lib/api";
import { isVideoOrAudio } from "../../lib/platform";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { ProgressWorkspace } from "../progress/ProgressWorkspace";
import { TranslateWorkspace } from "../translate/TranslateWorkspace";
import { VideoPage } from "./VideoPage";
import { VideoQuestions } from "./VideoQuestions";

const source: VideoSourceQuestion = {
  kind: "video_source",
  title: "Subtitles found",
  text: "ep01.mkv already has subtitles. What should Glossarion translate?",
  rows: [
    { label: "Track 2 · English · ASS", choice: { kind: "track", index: 2, path: "" } },
    { label: "Track 3 · Japanese · SRT", choice: { kind: "track", index: 3, path: "" } },
    { label: "Track 4 · Japanese · PGS · Read with OCR (picture subtitles)", choice: { kind: "ocr", index: 4, path: "" } },
    { label: "Track 5 · Japanese · XSUB (picture subtitles, can't be read as text)", choice: null },
  ],
  transcribe: "Transcribe the audio instead",
  selected: { kind: "track", index: 3, path: "" },
  others: true,
  others_before: "For the other videos: use the subtitle track in",
  others_after: "when there is one, otherwise transcribe.",
  other_languages: [["auto", "any language"], ["ja", "Japanese"]],
  other_language: "ja",
  dont_ask: "Don't ask again (change it in Settings > Subtitles)",
};

const options: VideoOptionsQuestion = {
  kind: "video_options",
  title: "Video translation",
  transcribe: true,
  backend_text: "How should the audio be transcribed?",
  backends: [["local", "On this computer"], ["api", "With an API key (Transcription Keys): no API entry yet"]],
  backend: "local",
  api_entry: "",
  no_api_entry: "Transcription Keys has no enabled API entry.",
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
  style: { video_subtitle_style_mode: "keep", video_subtitle_style: "", video_subtitle_override_styles: false, video_subtitle_font_file: "" },
  output_format: "same",
  dont_ask: "Don't ask again (change it in Settings > Subtitles)",
};

const waiting = (question: object) => ({ id: "j1", kind: "translate", state: "waiting", question }) as unknown as JobInfo;

function ask(question: object) {
  const answerJob = vi.fn(async (_id: string, _answer: unknown) => ({ ok: true }));
  const videoBackends = vi.fn(async () => ({ backends: [["local", "On this computer"], ["api", "With an API key: groq/whisper"]], api_entry: "groq/whisper" }));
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

  it("asks which subtitles to translate; picture subtitles are read with OCR when they can be", async () => {
    const answerJob = ask(source);
    const radio = (name: RegExp) => screen.getByRole("radio", { name }) as HTMLInputElement;
    expect(radio(/Track 3/).checked).toBe(true);
    expect([radio(/XSUB/).disabled, radio(/PGS/).disabled]).toEqual([true, false]);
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
    act(() => useWorkspace.setState({ currentJob: null }));
    act(() => useWorkspace.setState({ currentJob: waiting(source) }));
    fireEvent.click(await screen.findByRole("radio", { name: /PGS/ }));
    fireEvent.click(screen.getByRole("button", { name: "Continue" }));
    expect(answerJob).toHaveBeenLastCalledWith("j1", {
      choice: { kind: "ocr", index: 4, path: "" }, other_language: "ja", dont_ask: false,
    });
  });

  it("asks for the service, the output and the languages in order", async () => {
    const answerJob = ask(options);
    const list = screen.getByRole("list", { name: "Translate into:" });
    const start = screen.getByRole("button", { name: "Continue" }) as HTMLButtonElement;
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
    // no API entry yet: said here, not after the start
    fireEvent.click(screen.getByRole("radio", { name: /With an API key/ }));
    expect(screen.getByText("Transcription Keys has no enabled API entry.")).toBeTruthy();
    expect(start.disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "🔑 Transcription Keys" }));
    fireEvent.click(await screen.findByRole("button", { name: "Back" }));
    await waitFor(() => expect(start.disabled).toBe(false));
    expect(screen.queryByText("Transcription Keys has no enabled API entry.")).toBeNull();
    // the style of the subtitles, for this run and in the settings
    expect(screen.getByText("the subtitles' own look")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Change…" }));
    const editor = within(screen.getByRole("dialog", { name: "Subtitle style" }));
    expect((editor.getByLabelText("Bold") as HTMLInputElement).disabled).toBe(true);
    fireEvent.click(editor.getByRole("button", { name: "Style" }));
    fireEvent.click(screen.getByRole("option", { name: "Use my style" }));
    fireEvent.click(editor.getByLabelText("Bold"));
    fireEvent.change(editor.getByLabelText("Size"), { target: { value: "72" } });
    fireEvent.change(editor.getByLabelText("Font"), { target: { value: "Noto " } });
    fireEvent.change(editor.getByLabelText("Font"), { target: { value: "Noto Sans" } });
    // Escape closes what is on top: the menu, then the editor, not the question of the run
    fireEvent.click(editor.getByRole("button", { name: "Position" }));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("option")).toBeNull();
    fireEvent.click(editor.getByRole("button", { name: "Save" }));
    fireEvent.click(screen.getByRole("button", { name: "Change…" }));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: "Subtitle style" })).toBeNull();
    expect(answerJob).not.toHaveBeenCalled();
    expect(screen.getByText("Noto Sans 72, bold, #FFFFFF, outline 3")).toBeTruthy();
    fireEvent.click(start);
    expect(answerJob).toHaveBeenCalledWith("j1", {
      backend: "api", audio_language: "auto", output_mode: "files", languages: ["French", "English"], dont_ask: false,
      style: {
        video_subtitle_style_mode: "custom",
        video_subtitle_style:
          "Style: Default,Noto Sans,72,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,60,60,50,1",
        video_subtitle_override_styles: false,
        video_subtitle_font_file: "",
      },
    });
  });

  it("opens Transcription Keys over the question and shows the entry added there", async () => {
    ask(options);
    fireEvent.click(screen.getByRole("button", { name: "🔑 Transcription Keys" }));
    fireEvent.click(await screen.findByRole("button", { name: "Back" }));
    expect(await screen.findByRole("radio", { name: "With an API key: groq/whisper" })).toBeTruthy();
    expect(screen.getByRole("dialog", { name: "Video translation" })).toBeTruthy();
  });

});

describe("A waiting run's question from the engine", () => {
  afterEach(() => vi.unstubAllGlobals());

  /** The store on a fake socket with a running job; delivers the frames the engine sends for a question. */
  async function connected() {
    let socket: { onmessage?: (event: { data: string }) => void } = {};
    const told: string[] = [];
    class FakeSocket {
      constructor() {
        socket = this as typeof socket;
      }
      close() {}
    }
    class FakeNotification {
      static permission = "granted";
      constructor(title: string) {
        told.push(title);
      }
    }
    vi.stubGlobal("WebSocket", FakeSocket);
    vi.stubGlobal("Notification", FakeNotification);
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new Error("offline"))));
    await useWorkspace.getState().initWorkspace();
    const answerJob = vi.fn(async (_id: string, _answer: unknown) => ({ ok: true }));
    useWorkspace.setState({ api: { answerJob } as unknown as Api, currentJob: { ...waiting({}), state: "running", question: null } });
    const send = (question: object) => {
      const job = { ...waiting(question), inputs: [], outputs: [], progress: {} };
      for (const [kind, data] of [["state", { state: "waiting", job }], ["question", { ...question, book_id: "b" }]]) {
        act(() => socket.onmessage?.({ data: JSON.stringify({ kind, data }) }));
      }
    };
    return { answerJob, send, told };
  }

  it("shows the glossary review's buttons on the Translate page", async () => {
    const { answerJob, send, told } = await connected();
    render(<TranslateWorkspace />);
    render(<VideoQuestions />);
    // runner.rs, the glossary review gate
    send({ kind: "glossary_review", book_id: "b", terms: 2, path: "/out/glossary.csv", message: "Extracted 2 glossary terms." });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.getByText("/out/glossary.csv")).toBeTruthy();
    expect(told).toEqual(["Glossarion — Review Required"]);
    fireEvent.click(screen.getByRole("button", { name: "Approve & Continue" }));
    expect(answerJob).toHaveBeenCalledWith("j1", true);
  });

  it("shows a video question as a dialog, without the glossary review's buttons", async () => {
    const { send, told } = await connected();
    render(<TranslateWorkspace />);
    render(<VideoQuestions />);
    send(options);
    expect(screen.getByRole("dialog", { name: "Video translation" })).toBeTruthy();
    expect(screen.queryByText("Glossary extraction ready for review")).toBeNull();
    expect(told).toEqual(["Glossarion — Video translation"]);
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

  it("shows picture subtitles and reads them again", async () => {
    const pictures = { ...video, stages: [
      { ...video.stages[0], status: "read", text: "Read with OCR" },
      { kind: "pictures", key: "pictures", label: "Subtitle pictures", status: "failed", text: "Failed", detail: "411 of 412 read, 1 failed: Timeout" },
      ...video.stages.slice(3),
    ] } as VideoProgress;
    const api = { videoProgress: vi.fn(async () => pictures), rereadVideo: vi.fn(async () => ({ ok: true })) };
    useWorkspace.setState({ api: api as unknown as Api, currentJob: null });
    render(<VideoPage book="v" video={pictures} onChanged={() => {}} />);
    expect(screen.getByText("411 of 412 read, 1 failed: Timeout")).toBeTruthy();
    expect(screen.queryByRole("checkbox", { name: "Subtitle pictures" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Read the Pictures Again" }));
    expect(await screen.findByText("Subtitle pictures: waiting for the next run.")).toBeTruthy();
    expect(api.rereadVideo).toHaveBeenCalledWith("v");
  });

  it("knows video and audio files by their extension", () => {
    expect(["/a/b.MKV", "c.mp3", "d.webm"].every(isVideoOrAudio)).toBe(true);
    expect(["/a/b.epub", "/x.mkv/y", "srt"].some(isVideoOrAudio)).toBe(false);
  });
});
