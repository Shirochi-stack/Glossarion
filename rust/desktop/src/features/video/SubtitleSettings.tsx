// Settings > EPUB & PDF Output > Subtitles (PySide6 other_settings._create_subtitles_section): the controls that are
// more than a switch or a list. The questions of a run change the same settings.
import { useState, type ComponentType } from "react";
import { createPortal } from "react-dom";
import { Modal, useEscape } from "../../components/Modal";
import type { SettingMeta } from "../../lib/api";
import { FORMAT_KEY, styleSettings } from "../../lib/subtitleStyle";
import { useSettings } from "../../state/settings";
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

/** Settings drawn with a control of their own. */
export const SUBTITLE_CONTROLS: Record<string, ComponentType<ControlProps>> = {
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

export const SUBTITLE_NOTES: Record<string, ComponentType> = { video_output_container: ContainerWarning };

/** The top of the page. */
export function SubtitlesIntro() {
  const goTo = useSettings((s) => s.goTo);
  return (
    <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
      <p className="min-w-0 flex-1 text-[12.5px] leading-relaxed text-muted">
        Video and audio files: what is translated, who transcribes, what is made and how the subtitles look. The questions of a run
        change these too.
      </p>
      <button type="button" className={SMALL_BUTTON} onClick={() => goTo("video_transcribe_backend")}>🔑 Transcription Keys</button>
    </div>
  );
}
