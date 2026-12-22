// The two questions a run asks about its videos (engine video_job.rs; PySide6 video_subtitle_dialogs.py): what to
// translate of a video that has subtitles, and how to transcribe, what to make and into which languages. The run
// waits for the answer; closing a question stops it.
import { useEffect, useRef, useState } from "react";
import { GripVertical } from "lucide-react";
import { SelectDropdown } from "../../components/controls";
import { Modal } from "../../components/Modal";
import type { VideoOptionsQuestion, VideoSourceQuestion } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { KeyPoolsPanel } from "../tools/KeyPoolsPanel";

const panel = "rounded-[12px] border border-[var(--hairline-strong)] bg-popover shadow-[var(--shadow)]";
const options = (pairs: Array<[string, string]>) => pairs.map(([value, label]) => ({ value, label }));

export function VideoQuestions() {
  const job = useWorkspace((s) => s.currentJob);
  const answerQuestion = useWorkspace((s) => s.answerQuestion);
  const [answered, setAnswered] = useState<unknown>(null);
  const question = job?.state === "waiting" ? job.question : null;

  // the engine keeps the answers: the settings pages show them
  useEffect(() => {
    const { api } = useSettings.getState();
    if (!answered || question) return;
    setAnswered(null);
    if (!api) return;
    void api
      .config()
      .then((view) => useSettings.setState({ config: view.config, state: view.state }))
      .catch(() => {});
  }, [answered, question]);

  if (!question?.kind || JSON.stringify(question) === answered) return null;
  const answer = (value: unknown) => {
    setAnswered(JSON.stringify(question));
    void answerQuestion(value).catch(() => setAnswered(null));
  };
  if (question.kind === "video_source") {
    return <SourceDialog question={question as unknown as VideoSourceQuestion} onAnswer={answer} />;
  }
  if (question.kind === "video_options") {
    return <OptionsDialog question={question as unknown as VideoOptionsQuestion} onAnswer={answer} />;
  }
  return null;
}

function Dialog({ title, text, dontAsk, onOk, onClose, error, children }: {
  title: string; text?: string; dontAsk: string; error?: string;
  onOk: (dontAsk: boolean) => void; onClose: () => void; children: React.ReactNode;
}) {
  const [remember, setRemember] = useState(false);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    // a click beside it would stop the run: only Cancel, Escape and an answer close it
    <Modal onClose={() => {}} label={title} maxWidth={560} className={panel}>
      <div className="px-5 pt-5">
        <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">{title}</h3>
        {text && <p className="mt-1.5 text-[13px] leading-relaxed text-muted">{text}</p>}
      </div>
      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-3 text-[13px] text-fg">{children}</div>
      <div className="flex flex-wrap items-center justify-end gap-2 border-t border-hairline px-5 py-3.5">
        <label className="mr-auto flex cursor-pointer items-center gap-2 text-[12.5px] text-fg">
          <input
            type="checkbox"
            checked={remember}
            onChange={(e) => setRemember(e.target.checked)}
            className="h-3.5 w-3.5 accent-[var(--accent)]"
          />
          {dontAsk}
        </label>
        {error && <span className="text-[12.5px] text-danger">{error}</span>}
        <button
          type="button"
          onClick={onClose}
          className="rounded-[7px] border border-hairline bg-card px-3.5 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
        >
          Cancel
        </button>
        <button
          type="button"
          disabled={Boolean(error)}
          onClick={() => onOk(remember)}
          className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40"
        >
          Continue
        </button>
      </div>
    </Modal>
  );
}

function Radio({ name, checked, onChange, disabled, children }: {
  name: string; checked: boolean; onChange: () => void; disabled?: boolean; children: React.ReactNode;
}) {
  return (
    <label className={`flex items-start gap-2 py-1 leading-snug ${disabled ? "text-muted opacity-60" : "cursor-pointer"}`}>
      <input
        type="radio"
        name={name}
        checked={checked}
        disabled={disabled}
        onChange={onChange}
        className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-[var(--accent)]"
      />
      <span className="min-w-0 break-words">{children}</span>
    </label>
  );
}

/** "Subtitles found". */
function SourceDialog({ question, onAnswer }: { question: VideoSourceQuestion; onAnswer: (value: unknown) => void }) {
  const rows = question.rows;
  const [picked, setPicked] = useState(() => {
    const { kind, index, path } = question.selected;
    return rows.findIndex((r) => r.choice?.kind === kind && r.choice.index === index && r.choice.path === path);
  });
  const [language, setLanguage] = useState(question.other_language);
  const choice = rows[picked]?.choice ?? { kind: "transcribe", index: -1, path: "" };
  return (
    <Dialog
      title={question.title}
      text={question.text}
      dontAsk={question.dont_ask}
      onClose={() => onAnswer(null)}
      onOk={(dont_ask) => onAnswer({ choice, other_language: language, dont_ask })}
    >
      <div role="radiogroup" aria-label={question.title}>
        {rows.map((row, i) => (
          <Radio key={row.label} name="video-source" checked={picked === i} disabled={!row.choice} onChange={() => setPicked(i)}>
            {row.label}
          </Radio>
        ))}
        <Radio name="video-source" checked={picked < 0} onChange={() => setPicked(-1)}>
          {question.transcribe}
        </Radio>
      </div>
      {question.others && (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 text-muted">
          <span>{question.others_before}</span>
          <SelectDropdown
            label={question.others_before}
            value={language}
            onChange={setLanguage}
            options={options(question.other_languages)}
            className="w-44"
          />
          <span>{question.others_after}</span>
        </div>
      )}
    </Dialog>
  );
}

/** "Video translation". */
function OptionsDialog({ question, onAnswer }: { question: VideoOptionsQuestion; onAnswer: (value: unknown) => void }) {
  const api = useWorkspace((s) => s.api);
  const [backends, setBackends] = useState(question.backends);
  const [apiEntry, setApiEntry] = useState(question.api_entry);
  const [backend, setBackend] = useState(question.backend);
  const [audio, setAudio] = useState(question.audio_language);
  const [mode, setMode] = useState(question.output_mode);
  const [languages, setLanguages] = useState(question.languages);
  const [keysOpen, setKeysOpen] = useState(false);
  const dragged = useRef("");
  const picked = languages.filter(([, on]) => on).map(([name]) => name);
  const noEntry = question.transcribe && backend === "api" && !apiEntry;

  // `name` takes the place of `other` (drag events can come faster than the list is drawn again)
  const move = (name: string, other: string | undefined) =>
    setLanguages((rows) => {
      const from = rows.findIndex((r) => r[0] === name);
      const to = rows.findIndex((r) => r[0] === other);
      if (from < 0 || to < 0 || from === to) return rows;
      const next = [...rows];
      next.splice(to, 0, ...next.splice(from, 1));
      return next;
    });
  const closeKeys = async () => {
    setKeysOpen(false);
    await useSettings.getState().flushNow();
    void api
      ?.videoBackends()
      .then((r) => {
        setBackends(r.backends);
        setApiEntry(r.api_entry);
      })
      .catch(() => {});
  };

  return (
    <>
      <Dialog
        title={question.title}
        dontAsk={question.dont_ask}
        error={!picked.length ? question.no_language : noEntry ? question.no_api_entry : ""}
        onClose={() => (keysOpen ? void closeKeys() : onAnswer(null))}
        onOk={(dont_ask) => onAnswer({ backend, audio_language: audio, output_mode: mode, languages: picked, dont_ask })}
      >
        {question.transcribe && (
          <section>
            <div className="mb-1 font-medium">{question.backend_text}</div>
            {backends.map(([id, label]) => (
              <Radio key={id} name="video-backend" checked={backend === id} onChange={() => setBackend(id)}>
                {label}
              </Radio>
            ))}
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <span className="text-muted">{question.audio_language_text}</span>
              <SelectDropdown
                label={question.audio_language_text}
                value={audio}
                onChange={setAudio}
                options={options(question.audio_languages)}
                className="w-44"
              />
              <button
                type="button"
                onClick={() => setKeysOpen(true)}
                className="ml-auto rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
              >
                {question.keys}
              </button>
            </div>
          </section>
        )}
        <section>
          <div className="mb-1 font-medium">{question.output_text}</div>
          {question.output_modes.map(([id, label]) => (
            <Radio key={id} name="video-output" checked={mode === id} onChange={() => setMode(id)}>
              {label}
            </Radio>
          ))}
        </section>
        <section>
          <div className="mb-1 font-medium">{question.languages_text}</div>
          <ul aria-label={question.languages_text} className="max-h-56 overflow-y-auto rounded-[8px] border border-hairline bg-field py-1">
            {languages.map(([name, on], i) => (
              <li
                key={name}
                draggable
                title={question.languages_tip}
                onDragStart={(e) => {
                  dragged.current = name;
                  if (e.dataTransfer) e.dataTransfer.effectAllowed = "move";
                }}
                onDragOver={(e) => {
                  e.preventDefault();
                  move(dragged.current, name);
                }}
                onDragEnd={() => (dragged.current = "")}
                onKeyDown={(e) => {
                  if (!e.altKey || (e.key !== "ArrowUp" && e.key !== "ArrowDown")) return;
                  e.preventDefault();
                  move(name, languages[i + (e.key === "ArrowUp" ? -1 : 1)]?.[0]);
                }}
                className="flex items-center gap-2 px-2.5 py-1 hover:bg-card-hover"
              >
                <GripVertical size={13} className="shrink-0 cursor-grab text-muted" />
                <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={on}
                    onChange={() => setLanguages(languages.map((row, n) => (n === i ? [row[0], !row[1]] : row)))}
                    className="h-3.5 w-3.5 accent-[var(--accent)]"
                  />
                  <span className="truncate">{name}</span>
                </label>
              </li>
            ))}
          </ul>
        </section>
      </Dialog>
      {keysOpen && (
        <Modal onClose={() => void closeKeys()} label={question.keys} maxWidth={980} maxHeight={720} fill className={panel}>
          <div className="min-h-0 flex-1 overflow-y-auto p-5">
            <KeyPoolsPanel initialPool="transcription" />
          </div>
          <div className="flex justify-end border-t border-hairline px-5 py-3.5">
            <button
              type="button"
              onClick={() => void closeKeys()}
              className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95"
            >
              Back
            </button>
          </div>
        </Modal>
      )}
    </>
  );
}
