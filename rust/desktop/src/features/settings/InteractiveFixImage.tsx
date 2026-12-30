import { useEffect, useState } from "react";
import { Modal } from "../../components/Modal";
import { ConfirmModal, SelectDropdown } from "../../components/controls";
import type { Api, InteractiveFixPreset, InteractiveFixPresets } from "../../lib/api";

/**
 * **🛠 Fix this image…** (PySide6 FixImageDialog): a preset dropdown (the built-in fixes, then your own), the editable
 * text it fills in, and Fix / Cancel / 💾 Save as preset…. The text in the box is the whole request; the picture goes
 * with it and is replaced by the result (a job with Stop, paced like every picture request).
 */

/** PySide6 FIX_MENU_ACTION / FIX_TOOLTIP / FIX_SAVE_TOOLTIP (verbatim). */
export const FIX_MENU_ACTION = "Fix this image…";
export const FIX_LABEL = `🛠 ${FIX_MENU_ACTION}`;
export const FIX_TOOLTIP =
  "Send this picture back to the image model with a fix text (hands, faces, anatomy…) and replace it with the result";
export const FIX_SAVE_TOOLTIP = "Save the text below as one of your presets";
export const FIX_KEEP_TOOLTIP =
  "Keep the text below as this preset's text (a built-in one keeps your text until Reset to default)";
/** PySide6 core FIX_RESET_LABEL / FIX_RESET_TOOLTIP (the server sends them too). */
export const FIX_RESET_LABEL = "Reset to default";
export const FIX_RESET_TOOLTIP = "Put this built-in preset's own text back";
export const FIX_INFO =
  "The text below is the whole request; the picture is sent with it and replaced by the result. {reference_list} also sends the character references the picture was drawn with.";
/** The viewer while Fix this image runs on its picture. */
export const FIX_WORKING = "Fixing this picture…";
/** A GIF cannot be fixed with the image model (the engine's reason, verbatim). */
export const FIX_GIF = "a GIF is made by the video model and cannot be fixed with the image model; rebuild its chapter";

/** The text a preset fills in ('' when it is unknown). */
export function fixPresetText(presets: InteractiveFixPreset[], name: string): string {
  return presets.find((p) => p.name === name)?.text ?? "";
}

const BTN =
  "rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

export function FixImageModal({ api, file, caption, thumb, count = 1, onFix, onClose }: {
  api: Api;
  file: string;
  /** Fix selected: how many pictures get the text (`caption` lists them, `thumb` is the first one). */
  count?: number;
  caption: string;
  thumb: string;
  /** Start the fix job with the text as it is and the preset chosen; resolves to an error message ('' = started). */
  onFix: (text: string, preset: string) => Promise<string>;
  onClose: () => void;
}) {
  const [data, setData] = useState<InteractiveFixPresets | null>(null);
  const [preset, setPreset] = useState("");
  const [text, setText] = useState("");
  const [note, setNote] = useState("");
  const [naming, setNaming] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const [kept, setKept] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [starting, setStarting] = useState(false);

  const show = (d: InteractiveFixPresets, name: string) => {
    setData(d);
    const chosen = d.presets.some((p) => p.name === name) ? name : d.last;
    setPreset(chosen);
    setText(fixPresetText(d.presets, chosen));
    setNote("");
  };
  useEffect(() => {
    api.interactiveFixPresets().then((d) => show(d, d.last)).catch((e) => setNote(e instanceof Error ? e.message : String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api]);

  const title = count > 1 ? `Fix ${count} images` : `Fix this image - ${file}`;
  const current = data?.presets.find((p) => p.name === preset);
  const save = async (name: string) => {
    try {
      const d = await api.interactiveSaveFixPreset(name, text);
      setNaming(null);
      show(d, d.saved ?? name);
      setSaved(true);
      setTimeout(() => setSaved(false), 1500);
    } catch (e) {
      setNote(e instanceof Error ? e.message : String(e));
    }
  };
  // Reset to default: a built-in whose text (stored, or in the box) is not its own
  const canReset = !!current?.builtin && (text !== (current.default ?? current.text) || !!current.edited);
  /** 💾 Save: the box's text becomes the preset's text (a built-in keeps it as your edit). */
  const keep = async () => {
    try {
      const d = await api.interactiveSetFixPresetText(preset, text);
      show(d, preset);
      setKept(true);
      setTimeout(() => setKept(false), 1500);
    } catch (e) {
      setNote(e instanceof Error ? e.message : String(e));
    }
  };
  /** Reset to default: the built-in's own text back, stored and in the box. */
  const reset = async () => {
    try {
      show(await api.interactiveResetFixPreset(preset), preset);
    } catch (e) {
      setNote(e instanceof Error ? e.message : String(e));
    }
  };
  const remove = async () => {
    setConfirmDelete(false);
    try {
      const d = await api.interactiveDeleteFixPreset(preset);
      show(d, d.last);
    } catch (e) {
      setNote(e instanceof Error ? e.message : String(e));
    }
  };
  const fix = async () => {
    if (!text.trim()) {
      setNote("Write what to fix first.");
      return;
    }
    setStarting(true);
    const error = await onFix(text, preset);
    setStarting(false);
    if (error) setNote(error);
    else onClose();
  };

  return (
    <Modal onClose={onClose} label={title} maxWidth={640} scroll
      className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]">
      <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">{title}</h3>
      <div className="mt-3 flex gap-3">
        <div className="flex h-[132px] w-[132px] shrink-0 items-center justify-center overflow-hidden rounded-[4px]">
          {thumb && <img src={thumb} alt="" className="max-h-[128px] max-w-[128px] object-contain" />}
        </div>
        <div className="min-w-0 flex-1 space-y-2">
          <div className="text-[13px] text-fg"><b>{count > 1 ? `${count} pictures` : file}</b>{caption ? ` · ${caption}` : ""}</div>
          <div className="flex items-center gap-2">
            <span className="text-[12.5px] text-fg">Preset:</span>
            <SelectDropdown label="Fix preset" className="min-w-[200px] flex-1" value={preset}
              options={(data?.presets ?? []).map((p) => ({ value: p.name, label: p.name }))}
              onChange={(name) => { setPreset(name); setText(fixPresetText(data?.presets ?? [], name)); setNote(""); }} />
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" className={`${BTN} whitespace-nowrap`} title={FIX_KEEP_TOOLTIP} disabled={!current}
              onClick={() => void keep()}>
              {kept ? "✓ Saved" : "💾 Save"}
            </button>
            <button type="button" className={`${BTN} whitespace-nowrap`} title={FIX_SAVE_TOOLTIP}
              onClick={() => setNaming(current && !current.builtin ? current.name : "")}>
              {saved ? "✓ Saved" : "💾 Save as preset…"}
            </button>
            {current?.builtin && (
              <button type="button" className={`${BTN} whitespace-nowrap`} title={data?.reset_tip ?? FIX_RESET_TOOLTIP}
                disabled={!canReset} onClick={() => void reset()}>
                {data?.reset_label ?? FIX_RESET_LABEL}
              </button>
            )}
            <button type="button" className={`${BTN} text-danger`} title="Delete this preset of yours" aria-label="Delete this preset of yours"
              disabled={!current || current.builtin} onClick={() => setConfirmDelete(true)}>🗑</button>
          </div>
          {naming !== null && (
            <div className="flex items-center gap-2">
              <input autoFocus aria-label="Preset name" placeholder="Preset name" value={naming}
                onChange={(e) => setNaming(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") void save(naming); if (e.key === "Escape") { e.stopPropagation(); setNaming(null); } }}
                className="flex-1 rounded-[7px] border border-hairline bg-card px-2.5 py-1 text-[12.5px] text-fg" />
              <button type="button" className={BTN} onClick={() => void save(naming)}>Save</button>
              <button type="button" className={BTN} onClick={() => setNaming(null)}>Cancel</button>
            </div>
          )}
          <p className="text-[11.5px] text-muted">{FIX_INFO}</p>
        </div>
      </div>
      <textarea aria-label="Fix text" value={text} onChange={(e) => setText(e.target.value)} rows={8}
        className="mt-3 w-full rounded-[7px] border border-hairline bg-card px-2.5 py-1.5 font-mono text-[12.5px] text-fg" />
      {note && <p className="mt-1.5 text-[12px] text-warn" role="alert">{note}</p>}
      <div className="mt-4 flex justify-end gap-2">
        <button type="button" disabled={starting} title={count > 1 ? "Send each picture with this text and replace it with its result" : "Send the picture with this text and replace it with the result"}
          onClick={() => void fix()}
          className="rounded-[7px] bg-ok px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40">
          🛠 Fix
        </button>
        <button type="button" className={BTN} onClick={onClose}>Cancel</button>
      </div>
      <ConfirmModal open={confirmDelete} danger title="Delete Fix Preset" confirmLabel="Delete"
        message={`Delete the preset '${preset}'?`} onCancel={() => setConfirmDelete(false)} onConfirm={() => void remove()} />
    </Modal>
  );
}
