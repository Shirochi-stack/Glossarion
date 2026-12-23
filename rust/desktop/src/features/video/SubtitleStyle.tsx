// The style editor of translated subtitles and the row that opens it (PySide6 subtitle_style_dialog.py): one for
// Settings and for the question of a run.
import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { FolderOpen, RotateCcw, X } from "lucide-react";
import { SelectDropdown } from "../../components/controls";
import { Modal, useEscape } from "../../components/Modal";
import { pickPaths } from "../../lib/platform";
import {
  ALIGNMENTS, FONT_FILE_KEY, MODE_KEY, NOTES, OVERRIDE_KEY, PREVIEW_TEXT, STYLE_KEY, STYLE_MODES, applies, editorValues,
  isPlain, styleSummary, withValues, type StyleSettings, type StyleValues,
} from "../../lib/subtitleStyle";
import { useWorkspace } from "../../state/workspace";

export const PANEL = "rounded-[12px] border border-[var(--hairline-strong)] bg-popover shadow-[var(--shadow)]";
export const SMALL_BUTTON =
  "inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
const PRIMARY = "rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40";
const FIELD = "h-8 rounded-[6px] border border-hairline bg-field px-2 text-[12.5px] text-fg outline-none focus:border-accent disabled:opacity-40";
/** The preview shows a part of the screen: about 400 of its 1080 lines. */
const SCALE = 0.42;

const options = (pairs: Array<[string, string]>) => pairs.map(([value, label]) => ({ value, label }));
const fileName = (path: string) => path.split(/[\\/]/).pop() ?? path;

function withOpacity(color: string, percent: number): string {
  const alpha = Math.round((percent * 255) / 100);
  return `${color}${alpha.toString(16).padStart(2, "0")}`;
}

function StylePreview({ line }: { line: string }) {
  const v = editorValues(line);
  const [column, row] = [(v.alignment - 1) % 3, Math.floor((v.alignment - 1) / 3)];
  const outline = v.outline * SCALE;
  const shadow = v.shadow * SCALE;
  const layer = (color: string, edge: string): React.CSSProperties => ({
    color,
    WebkitTextStroke: v.box || !outline ? undefined : `${outline * 2}px ${edge}`,
    paintOrder: "stroke fill",
    strokeLinejoin: "round",
  });
  const [text, edge, back] = [
    withOpacity(v.color, v.color_opacity), withOpacity(v.outline_color, v.outline_opacity),
    withOpacity(v.shadow_color, v.shadow_opacity),
  ];
  return (
    <div
      data-testid="style-preview"
      className="flex h-[150px] overflow-hidden rounded-[8px]"
      style={{
        background: "linear-gradient(135deg, #3b5d7d, #8aa6b8 55%, #d8cdb4)",
        padding: `${v.margin_vertical * SCALE}px ${v.margin_right * SCALE}px ${v.margin_vertical * SCALE}px ${v.margin_left * SCALE}px`,
        justifyContent: ["flex-start", "center", "flex-end"][column],
        alignItems: ["flex-end", "center", "flex-start"][row],
      }}
    >
      <span
        className="relative whitespace-nowrap leading-tight"
        style={{
          fontFamily: `"${v.font.replace(/["\\]/g, "")}", Arial, sans-serif`,
          fontSize: Math.max(1, v.size * SCALE * 0.8), // libass measures ascent + descent
          fontWeight: v.bold ? 700 : 400,
          fontStyle: v.italic ? "italic" : "normal",
          textDecoration: v.underline ? "underline" : "none",
          ...(v.box && {
            background: edge,
            boxShadow: `0 0 0 ${outline}px ${edge}${shadow ? `, ${shadow}px ${shadow}px 0 ${outline}px ${back}` : ""}`,
          }),
        }}
      >
        {!v.box && shadow > 0 && (
          <span aria-hidden className="absolute" style={{ left: shadow, top: shadow, ...layer(back, back) }}>{PREVIEW_TEXT}</span>
        )}
        <span className="relative" style={layer(text, edge)}>{PREVIEW_TEXT}</span>
      </span>
    </div>
  );
}

/** A number that changes the style while it is typed. */
function NumberInput({ label, value, low, high, step, disabled, onChange }: {
  label: string; value: number; low: number; high: number; step: number; disabled: boolean; onChange: (value: number) => void;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText((now) => (now.trim() && Number(now) === value ? now : String(value))), [value]);
  return (
    <input
      type="number"
      aria-label={label}
      min={low}
      max={high}
      step={step}
      disabled={disabled}
      value={text}
      onChange={(e) => {
        const typed = e.target.value;
        setText(typed);
        if (typed.trim() && Number.isFinite(Number(typed))) onChange(Math.min(high, Math.max(low, Number(typed))));
      }}
      onBlur={() => setText(String(value))}
      className={`w-20 ${FIELD}`}
    />
  );
}

/** A font file the preview can draw with. */
function addFont(name: string, data: string) {
  if (typeof FontFace === "undefined") return;
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  void new FontFace(name, bytes).load().then((face) => document.fonts.add(face)).catch(() => {});
}

export function StyleEditor({ settings, format, onSave, onClose }: {
  settings: StyleSettings; format: string; onSave: (settings: StyleSettings) => void; onClose: () => void;
}) {
  const api = useWorkspace((s) => s.api);
  const [mode, setMode] = useState(settings[MODE_KEY]);
  const [line, setLine] = useState(settings[STYLE_KEY]);
  const [override, setOverride] = useState(settings[OVERRIDE_KEY]);
  const [fontFile, setFontFile] = useState(settings[FONT_FILE_KEY]);
  const [error, setError] = useState("");
  const [loaded, setLoaded] = useState<{ name: string; styles: Array<[string, string]> } | null>(null);
  const v = editorValues(line);
  const [fontText, setFontText] = useState(v.font);
  const custom = mode === "custom";
  useEscape("Subtitle style", onClose);
  const change = (values: Partial<StyleValues>) => setLine((now) => withValues(now, values));

  const readFont = async (path: string, use: boolean) => {
    if (!api) return;
    try {
      const { font, data } = await api.subtitleFont(path);
      addFont(font, data);
      if (!use) return;
      setFontFile(path);
      change({ font });
      setError("");
    } catch (e) {
      if (use) setError(e instanceof Error ? e.message : String(e));
    }
  };
  // the saved font file: the preview draws with it
  const first = useRef(settings[FONT_FILE_KEY]);
  useEffect(() => {
    if (first.current) void readFont(first.current, false);
    first.current = "";
  }, [api]);

  const chooseFont = async () => {
    const [path] = await pickPaths({ title: "Font file", filters: [{ name: "Fonts", extensions: ["ttf", "otf", "ttc"] }] });
    if (path) await readFont(path, true);
  };
  const useStyle = (style: string) => {
    setMode("custom");
    setLine(withValues(style, {}));
    setLoaded(null);
  };
  const loadStyle = async () => {
    const [path] = await pickPaths({ title: "Load ASS style", filters: [{ name: "ASS styles", extensions: ["ass", "ssa"] }] });
    if (!path || !api) return;
    try {
      const { styles } = await api.subtitleStyles(path);
      setError("");
      if (styles.length === 1) useStyle(styles[0][1]);
      else setLoaded({ name: fileName(path), styles });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const on = (field: keyof StyleValues) => custom && applies(field, format);
  const wholeStyle = format === "same" || format === "ass";
  const label = (field: keyof StyleValues, text: string) => (
    <span className={on(field) ? "text-muted" : "text-muted opacity-50"}>{text}</span>
  );
  const numeric = (field: keyof StyleValues, text: string, low: number, high: number, step = 1) => (
    <label className="flex items-center justify-between gap-2">
      {label(field, text)}
      <NumberInput
        label={text} low={low} high={high} step={step} disabled={!on(field)}
        value={v[field] as number} onChange={(value) => change({ [field]: value })}
      />
    </label>
  );
  const check = (field: "bold" | "italic" | "underline" | "box", text: string) => (
    <label className={`flex items-center gap-2 ${on(field) ? "cursor-pointer" : "opacity-50"}`}>
      <input
        type="checkbox"
        checked={v[field]}
        disabled={!on(field)}
        onChange={(e) => change({ [field]: e.target.checked })}
        className="h-3.5 w-3.5 accent-[var(--accent)]"
      />
      {text}
    </label>
  );
  const color = (field: "color" | "outline_color" | "shadow_color", text: string) => {
    const opacity = field === "color" ? "color_opacity" : field === "outline_color" ? "outline_opacity" : "shadow_opacity";
    return (
      <>
        <label className="flex items-center justify-between gap-2">
          {label(field, text)}
          <input
            type="color"
            aria-label={text}
            disabled={!on(field)}
            value={v[field].toLowerCase()}
            onChange={(e) => change({ [field]: e.target.value.toUpperCase() })}
            className="h-8 w-20 rounded-[6px] border border-hairline bg-field p-1 disabled:opacity-40"
          />
        </label>
        <label className="flex items-center justify-between gap-2">
          {label(opacity, "Opacity %")}
          <NumberInput
            label={`${text}: Opacity %`} low={0} high={100} step={1} disabled={!on(opacity)}
            value={v[opacity]} onChange={(value) => change({ [opacity]: value })}
          />
        </label>
      </>
    );
  };

  const save = () =>
    onSave({ [MODE_KEY]: mode, [STYLE_KEY]: isPlain(line) ? "" : line, [OVERRIDE_KEY]: override, [FONT_FILE_KEY]: fontFile });

  return (
    <Modal onClose={() => {}} label="Subtitle style" maxWidth={640} className={PANEL}>
      <h3 className="px-5 pt-5 text-[15px] font-semibold tracking-[-0.015em] text-fg">Subtitle style</h3>
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-5 py-3 text-[12.5px] text-fg">
        <div className="flex flex-wrap items-center gap-2">
          <SelectDropdown label="Style" value={mode} onChange={setMode} options={options(STYLE_MODES)} className="w-60" />
          <button type="button" className={`ml-auto ${SMALL_BUTTON}`} onClick={() => void loadStyle()}>
            <FolderOpen size={13} /> Load ASS style…
          </button>
          <button type="button" className={SMALL_BUTTON} disabled={!custom} onClick={() => setLine("")}>
            <RotateCcw size={13} /> Plain style
          </button>
        </div>
        {loaded && (
          <div className="rounded-[8px] border border-hairline bg-field px-3 py-2.5">
            <div className="mb-2 text-muted">{loaded.name} has {loaded.styles.length} styles. Which one should be used?</div>
            <div className="flex max-h-28 flex-wrap gap-1.5 overflow-y-auto">
              {loaded.styles.map(([name, style], n) => (
                <button key={n} type="button" className={SMALL_BUTTON} onClick={() => useStyle(style)}>{name}</button>
              ))}
            </div>
          </div>
        )}
        {error && <div className="text-danger">{error}</div>}
        <StylePreview line={custom ? line : ""} />
        <div className="flex flex-wrap items-center gap-2">
          {label("font", "Font")}
          <input
            aria-label="Font"
            disabled={!on("font")}
            // what is typed, while it means the style's font (a space at the end, an emptied field)
            value={editorValues(withValues("", { font: fontText })).font === v.font ? fontText : v.font}
            onChange={(e) => {
              setFontText(e.target.value);
              change({ font: e.target.value });
            }}
            className={`w-56 ${FIELD}`}
          />
          <button
            type="button"
            className={SMALL_BUTTON}
            disabled={!custom || !wholeStyle}
            title={"A .ttf, .otf or .ttc file. It is added to MKV videos, so the subtitles look the same on every player.\nWithout one, the font must be installed where the video is played."}
            onClick={() => void chooseFont()}
          >
            Font file…
          </button>
          {fontFile && (
            <span className="flex min-w-0 items-center gap-1 text-muted" title={fontFile}>
              <span className="truncate">{fileName(fontFile)}</span>
              <button type="button" aria-label="Remove the font file" onClick={() => setFontFile("")} className="text-danger">
                <X size={13} />
              </button>
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
          {check("bold", "Bold")}
          {check("italic", "Italic")}
          {check("underline", "Underline")}
          {check("box", "Box behind the text")}
        </div>
        <div className="grid grid-cols-[repeat(auto-fit,minmax(170px,1fr))] gap-x-6 gap-y-2 min-[620px]:grid-cols-3">
          {color("color", "Text colour")}
          {numeric("size", "Size", 1, 400, 0.5)}
          {color("outline_color", "Outline / box colour")}
          {numeric("outline", "Outline width", 0, 100, 0.5)}
          {color("shadow_color", "Shadow colour")}
          {numeric("shadow", "Shadow distance", 0, 100, 0.5)}
          {numeric("margin_left", "Left margin", 0, 1000)}
          {numeric("margin_right", "Right margin", 0, 1000)}
          {numeric("margin_vertical", "Top / bottom margin", 0, 1000)}
        </div>
        <div className="flex items-center gap-2">
          {label("alignment", "Position")}
          <SelectDropdown
            label="Position"
            value={String(v.alignment)}
            onChange={(value) => change({ alignment: Number(value) })}
            options={options(ALIGNMENTS)}
            disabled={!on("alignment")}
            className="w-44"
          />
        </div>
        <label
          className={`flex items-center gap-2 ${custom && wholeStyle ? "cursor-pointer" : "opacity-50"}`}
          title={"ASS subtitles: every style of the file gets this look. Positions and effects written in the lines\nstay. Off: ASS subtitles keep their own styles."}
        >
          <input
            type="checkbox"
            checked={override}
            disabled={!custom || !wholeStyle}
            onChange={(e) => setOverride(e.target.checked)}
            className="h-3.5 w-3.5 accent-[var(--accent)]"
          />
          Override styles
        </label>
        <p className="text-muted">{NOTES[format] ?? NOTES.same}</p>
      </div>
      <div className="flex justify-end gap-2 border-t border-hairline px-5 py-3.5">
        <button type="button" onClick={onClose} className={SMALL_BUTTON}>Cancel</button>
        <button type="button" onClick={save} className={PRIMARY}>Save</button>
      </div>
    </Modal>
  );
}

/** `Style: <summary> [Change…]`; `label` false where the setting's own label is beside it. */
export function StyleRow({ settings, format, onChange, label = true, disabled = false }: {
  settings: StyleSettings; format: string; onChange: (settings: StyleSettings) => void; label?: boolean; disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  return (
    <div className="flex flex-wrap items-center gap-2 text-[12.5px]">
      {label && <span className="text-muted">Style:</span>}
      <span className="text-accent">{styleSummary(settings[MODE_KEY], settings[STYLE_KEY])}</span>
      <button type="button" className={SMALL_BUTTON} disabled={disabled} onClick={() => setOpen(true)}>Change…</button>
      {/* a setting's row (.row-cv) would hold the dialog inside itself */}
      {open && createPortal(
        <StyleEditor
          settings={settings}
          format={format}
          onClose={() => setOpen(false)}
          onSave={(next) => {
            setOpen(false);
            onChange(next);
          }}
        />,
        document.body,
      )}
    </div>
  );
}
