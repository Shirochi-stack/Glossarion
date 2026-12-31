// Settings > EPUB & PDF Output > Subtitles (PySide6 other_settings._create_subtitles_section): the controls that are
// more than a switch or a list. The questions of a run change the same settings.
import { useEffect, useState, type ComponentType } from "react";
import { createPortal } from "react-dom";
import { SelectDropdown } from "../../components/controls";
import { HelpText } from "../../components/HelpTip";
import { Modal, useEscape } from "../../components/Modal";
import type { SettingMeta } from "../../lib/api";
import { SHORT_DESCRIPTIONS, SHORT_HINTS } from "../../lib/shortDescriptions";
import { FORMAT_KEY, styleSettings } from "../../lib/subtitleStyle";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { LanguageList, type LanguageRow } from "./LanguageList";
import { PANEL, SMALL_BUTTON, StyleRow } from "./SubtitleStyle";

type ControlProps = { meta: SettingMeta; value: unknown; locked: boolean; onChange: (value: unknown) => void };

const names = (value: unknown) => (Array.isArray(value) ? value.map((n) => String(n ?? "").trim()).filter(Boolean) : []);
const mainLanguage = (config: Record<string, unknown>) => String(config.output_language ?? "").trim() || "English";

/** The languages a video is translated into. */
function OutputLanguages({ meta, value, locked, onChange }: ControlProps) {
  const main = useSettings((s) => mainLanguage(s.config));
  const [rows, setRows] = useState<LanguageRow[] | null>(null);
  useEscape(meta.label, () => setRows(null), rows !== null);
  const chosen = names(value);
  const picked = rows?.filter(([, on]) => on).map(([name]) => name) ?? [];
  const open = () => {
    const ticked = chosen.length ? chosen : [main];
    const all = (meta.choices ?? []).map((c) => String(Array.isArray(c) ? c[0] : c));
    setRows([...ticked.map((n): LanguageRow => [n, true]), ...all.filter((n) => !ticked.includes(n)).map((n): LanguageRow => [n, false])]);
  };
  const save = () => {
    setRows(null);
    // only the output language: a video follows it when it changes
    onChange(picked.length === 1 && picked[0] === main ? [] : picked);
  };
  return (
    <div className="flex flex-wrap items-center justify-end gap-2 text-[12.5px]">
      <span className="text-accent">{chosen.join(", ") || `the output language (${main})`}</span>
      <button type="button" className={SMALL_BUTTON} disabled={locked} onClick={open}>Choose…</button>
      {/* a setting's row (.row-cv) would hold the dialog inside itself */}
      {rows && createPortal(
        <Modal onClose={() => setRows(null)} label={meta.label} maxWidth={420} className={PANEL}>
          <h3 className="px-5 pt-5 text-[15px] font-semibold tracking-[-0.015em] text-fg">{meta.label}</h3>
          <div className="min-h-0 flex-1 overflow-y-auto px-5 py-3 text-[13px] text-fg">
            <LanguageList
              label={meta.label}
              tip="Drag to change the order. The first one is the default track."
              rows={rows}
              onChange={(change) => setRows((now) => now && change(now))}
              className="max-h-[50vh]"
            />
          </div>
          <div className="flex items-center justify-end gap-2 border-t border-hairline px-5 py-3.5">
            {!picked.length && <span className="mr-auto text-[12.5px] text-danger">Tick at least one language.</span>}
            <button type="button" className={SMALL_BUTTON} onClick={() => setRows(null)}>Cancel</button>
            <button
              type="button"
              disabled={!picked.length}
              onClick={save}
              className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40"
            >
              Save
            </button>
          </div>
        </Modal>,
        document.body,
      )}
    </div>
  );
}

/** The style editor's four settings. */
function SubtitleStyleControl({ locked }: ControlProps) {
  const config = useSettings((s) => s.config);
  const setValue = useSettings((s) => s.setValue);
  return (
    <StyleRow
      label={false}
      disabled={locked}
      settings={styleSettings(config)}
      format={String(config[FORMAT_KEY] ?? "same")}
      onChange={(next) => Object.entries(next).forEach(([key, value]) => setValue(key, value))}
    />
  );
}

const CUSTOM = "custom";

/** What reads picture subtitles; the last choice asks for a model from Hugging Face. */
function OcrModel({ meta, value, locked, onChange }: ControlProps) {
  const api = useWorkspace((s) => s.api);
  const [models, setModels] = useState<Array<[string, string]>>([]);
  const [typed, setTyped] = useState<string | null>(null);
  const [error, setError] = useState("");
  const chosen = String(value ?? "").trim() || "auto";
  useEffect(() => {
    void api?.videoOcrModels().then((r) => setModels(r.models)).catch(() => {});
  }, [api]);
  const known = models.some(([id]) => id === chosen);
  const label = chosen.startsWith("hf:") ? `Hugging Face: ${chosen.slice(3)}` : chosen;
  const pick = (id: string) => {
    setError("");
    if (id === CUSTOM) return setTyped(chosen.startsWith("hf:") ? chosen.slice(3) : "");
    setTyped(null);
    onChange(id);
  };
  const use = async () => {
    if (!typed?.trim()) return setTyped(null);
    try {
      onChange((await api!.videoOcrCustom(typed)).model);
      setTyped(null);
      setError("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  return (
    <div className="flex w-90 max-w-full flex-col gap-1.5">
      <SelectDropdown
        label={meta.label}
        value={typed === null ? chosen : CUSTOM}
        disabled={locked}
        onChange={pick}
        className="w-full"
        options={[
          ...models.map(([id, text]) => ({ value: id, label: text })),
          ...(known ? [] : [{ value: chosen, label }]),
          { value: CUSTOM, label: "Model from Hugging Face…" },
        ]}
      />
      {typed !== null && (
        <input
          autoFocus
          aria-label="Model from Hugging Face"
          placeholder="owner/name or owner/name/folder (a PP-OCR text recognizer as ONNX)"
          value={typed}
          onMouseDown={(e) => e.stopPropagation()}
          onChange={(e) => setTyped(e.target.value)}
          onBlur={() => void use()}
          onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
          className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 text-[12.5px] text-fg outline-none focus:border-accent"
        />
      )}
      {error && <div className="text-[12.5px] text-danger">{error}</div>}
    </div>
  );
}

const SYSTEM_PROMPT = "video_ocr_system_prompt";
const USER_PROMPT = "video_ocr_user_prompt";

/** The system and the user prompt of a vision model, in one window. */
function OcrPrompts({ meta, locked }: ControlProps) {
  const config = useSettings((s) => s.config);
  const flat = useSettings((s) => s.flat);
  const setValue = useSettings((s) => s.setValue);
  const [texts, setTexts] = useState<Record<string, string> | null>(null);
  useEscape(meta.label, () => setTexts(null), texts !== null);
  const builtIn = (key: string) => String(flat.find((m) => m.key === key)?.default ?? "");
  const save = () => {
    Object.entries(texts!).forEach(([key, text]) => setValue(key, text));
    setTexts(null);
  };
  const field = (key: string, label: string, rows: number) => (
    <label className="flex flex-col gap-1.5 text-[12.5px] font-medium text-fg">
      {label}
      <textarea
        rows={rows}
        value={texts![key]}
        onChange={(e) => setTexts({ ...texts!, [key]: e.target.value })}
        className="w-full resize-y rounded-[6px] border border-hairline bg-field px-2.5 py-2 font-mono text-[12px] leading-relaxed text-fg outline-none focus:border-accent"
      />
    </label>
  );
  return (
    <div className="flex justify-end">
      <button
        type="button"
        className={SMALL_BUTTON}
        disabled={locked}
        onClick={() => setTexts(Object.fromEntries([SYSTEM_PROMPT, USER_PROMPT].map((key) => [key, String(config[key] ?? builtIn(key))])))}
      >
        📝 Prompts
      </button>
      {texts && createPortal(
        <Modal onClose={() => setTexts(null)} label={meta.label} maxWidth={760} className={PANEL}>
          <div className="px-5 pt-5">
            <HelpText label={meta.label} full={meta.tooltip} short={SHORT_DESCRIPTIONS[meta.key]} labelClass="text-[15px] font-semibold tracking-[-0.015em] text-fg" />
          </div>
          <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-5 py-3">
            {field(SYSTEM_PROMPT, "System prompt", 12)}
            {field(USER_PROMPT, "User prompt", 5)}
          </div>
          <div className="flex items-center justify-end gap-2 border-t border-hairline px-5 py-3.5">
            <button
              type="button"
              className={`${SMALL_BUTTON} mr-auto`}
              onClick={() => setTexts({ [SYSTEM_PROMPT]: builtIn(SYSTEM_PROMPT), [USER_PROMPT]: builtIn(USER_PROMPT) })}
            >
              Reset to default
            </button>
            <button type="button" className={SMALL_BUTTON} onClick={() => setTexts(null)}>Cancel</button>
            <button type="button" onClick={save} className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95">
              Save
            </button>
          </div>
        </Modal>,
        document.body,
      )}
    </div>
  );
}

/** Whether a setting is used with the model that reads the pictures (`settings_rules._subtitle_ocr_rule`). */
export function ocrRowShown(key: string, config: Record<string, unknown>): boolean {
  const model = String(config.video_ocr_model ?? "").trim() || "auto";
  const keys = model === "pool" || model.startsWith("pool:");
  if (key === "video_ocr_language") return model === "auto";
  return key !== "video_ocr_use_detector" || !keys;
}

/** Settings drawn with a control of their own. */
export const SUBTITLE_CONTROLS: Record<string, ComponentType<ControlProps>> = {
  video_ocr_model: OcrModel,
  [SYSTEM_PROMPT]: OcrPrompts,
  video_output_languages: OutputLanguages,
  video_subtitle_style: SubtitleStyleControl,
};

/** MP4 and WebM files drop the style (engine `video_media::style_warning`). */
function ContainerWarning() {
  const shown = useSettings((s) => (s.config.video_output_container ?? "same") === "same" && s.config.video_output_mode !== "files");
  if (!shown) return null;
  return (
    <div className="mt-1 text-[12.5px] leading-relaxed text-warn">
      ⚠️ MP4 and WebM keep plain text only: fonts, colours, outlines and positions from the style are ignored. Choose MKV to keep them.
    </div>
  );
}

export const SUBTITLE_NOTES: Record<string, ComponentType> = {
  video_output_container: ContainerWarning,
};

/** The top of the page. */
export function SubtitlesIntro() {
  const goTo = useSettings((s) => s.goTo);
  return (
    <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
      <div className="min-w-0 flex-1">
        <HelpText label="Video and audio files" short={SHORT_HINTS.subtitles} labelClass="text-[13.5px] font-medium text-fg"
          full="Video and audio files: what is translated, who transcribes, what is made, how the subtitles look and what reads picture subtitles. The questions of a run change these too." />
      </div>
      <button type="button" className={SMALL_BUTTON} onClick={() => goTo("video_transcribe_backend")}>🔑 Transcription Keys</button>
      <button type="button" className={SMALL_BUTTON} onClick={() => goTo("qa_scan_keys")}>🔑 Vision Keys</button>
    </div>
  );
}
