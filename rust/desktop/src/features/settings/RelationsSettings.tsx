// The Relations Tracker's pieces of the settings pages (PySide6's GlossaryManager_GUI): "View Diagram" and the
// warning under the toggle, the question that resets prompts without the relations line, and its column in
// Custom Glossary Fields. The engine keeps that column in the list while the tracker is on.
import { useEffect, useRef, useState } from "react";
import { Copy, Network, X } from "lucide-react";
import { ConfirmModal, TagListField } from "../../components/controls";
import type { RelationsPromptCheck } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { RelationsDiagramModal } from "../glossary/RelationsDiagramModal";

export const RELATIONS_TOGGLE = "glossary_enable_relations_tracker";
export const CUSTOM_FIELDS_KEY = "custom_glossary_fields";
const MINIMAL_TOGGLE = "glossary_minimal_include_relations";
const FIELD_KEY = "glossary_relations_field_name";
const DEFAULT_FIELD = "relations";
/** The glossary's own columns (relations_tracking.RESERVED_FIELD_NAMES). */
const RESERVED = ["type", "raw_name", "translated_name", "gender", "description"];
const buttonClass =
  "inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

const fold = (name: string) => name.trim().toLowerCase();

/** Why `name` cannot be the relations column's name, or "" (relations_tracking.field_name_problem). */
export function fieldNameProblem(name: string, others: string[]): string {
  if (!name.trim()) return "The relations field needs a name.";
  if (RESERVED.includes(fold(name))) return `'${name.trim()}' is a built-in glossary column.`;
  if (others.some((o) => fold(o) === fold(name))) return `'${name.trim()}' is already a custom field.`;
  return "";
}

const trackerOn = (config: Record<string, unknown>) => Boolean(config[RELATIONS_TOGGLE]);

/** Under the Enable Relations Tracker row: View Diagram, and the line a glossary prompt still needs. */
export function RelationsTrackerExtras() {
  const { api, config, saveStatus } = useSettings();
  const bookRef = useWorkspace((s) => s.activeBookPath);
  const on = trackerOn(config);
  const [open, setOpen] = useState(false);
  const [check, setCheck] = useState<RelationsPromptCheck | null>(null);
  useEffect(() => {
    if (!api || !on || typeof api.relationsPrompts !== "function") return setCheck(null);
    if (saveStatus === "saving") return;
    let live = true;
    api.relationsPrompts().then((c) => live && setCheck(c)).catch(() => live && setCheck(null));
    return () => {
      live = false;
    };
  }, [api, on, saveStatus]);
  return (
    <div className="flex flex-col gap-2.5 px-5 pb-3.5">
      <div>
        <button
          type="button"
          disabled={!on || !bookRef}
          title={bookRef
            ? "Show the relationship diagram for the book being worked on, with a chapter slider."
            : "Select a book in the Library first."}
          onClick={() => setOpen(true)}
          className={buttonClass}
        >
          <Network size={13} /> View Diagram
        </button>
      </div>
      {check?.warning && (
        <div role="status" className="flex flex-wrap items-center gap-2 text-[12.5px] text-warn">
          <span>{check.warning}</span>
          <input
            readOnly
            aria-label="Relations line"
            title="Paste this line into the glossary prompt (for example under the subject tracking line)."
            value={check.line}
            onFocus={(e) => e.target.select()}
            className="w-[220px] rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 font-mono text-[12px] text-fg outline-none"
          />
          <button
            type="button"
            className={buttonClass}
            onClick={() => void navigator.clipboard.writeText(check.line).catch(() => undefined)}
          >
            <Copy size={13} /> Copy
          </button>
        </div>
      )}
      {open && api && bookRef && <RelationsDiagramModal api={api} bookRef={bookRef} onClose={() => setOpen(false)} />}
    </div>
  );
}

/**
 * Turning the tracker on (or Minimal's Include Relations Column while it is on) offers, in one question, to
 * reset the glossary prompts that have no relations line.
 */
export function RelationsPromptQuestion() {
  const { api, config, flushNow } = useSettings();
  const [question, setQuestion] = useState("");
  const on = trackerOn(config);
  const minimal = Boolean(config[MINIMAL_TOGGLE]);
  const before = useRef({ on, minimal });
  useEffect(() => {
    const was = before.current;
    before.current = { on, minimal };
    const turnedOn = on && (!was.on || (minimal && !was.minimal));
    if (!api || !turnedOn || typeof api.relationsPrompts !== "function") return;
    void flushNow()
      .then(() => api.relationsPrompts())
      .then((c) => setQuestion(c.question))
      .catch(() => undefined);
  }, [api, flushNow, on, minimal]);
  const reset = async () => {
    setQuestion("");
    if (!api) return;
    try {
      await api.relationsPrompts(true);
      // the prompt boxes and the warning row show the new text
      const view = await api.config();
      useSettings.setState({ config: view.config, state: view.state, saveStatus: "saved" });
    } catch (e) {
      useSettings.setState({ saveStatus: "error", saveError: e instanceof Error ? e.message : String(e) });
    }
  };
  return (
    <ConfirmModal
      open={question !== ""}
      title="Relations Tracker"
      message={question}
      confirmLabel="Yes"
      cancelLabel="No"
      onConfirm={() => void reset()}
      onCancel={() => setQuestion("")}
    />
  );
}

/** Custom Glossary Fields: the relations column is marked, stays while the tracker is on, and is renamed in place. */
export function CustomGlossaryFields({ label, value, onChange, disabled }: {
  label: string;
  value: unknown;
  onChange: (v: string[]) => void;
  disabled: boolean;
}) {
  const { config, setValue } = useSettings();
  const [status, setStatus] = useState("");
  const [renaming, setRenaming] = useState<string | null>(null);
  const saved = String(config[FIELD_KEY] ?? "").trim();
  const column = saved && !RESERVED.includes(fold(saved)) ? saved : DEFAULT_FIELD;
  const on = trackerOn(config);
  const isColumn = (field: string) => on && fold(field) === fold(column);
  const fields = Array.isArray(value) ? value.map(String) : [];

  const rename = () => {
    const name = renaming?.trim();
    setRenaming(null);
    if (name === undefined || name === column) return;
    const problem = fieldNameProblem(name, fields.filter((f) => !isColumn(f)));
    if (problem) return setStatus(problem);
    setValue(FIELD_KEY, name);
    onChange(fields.map((f) => (isColumn(f) ? name : f)));
    setStatus(`Relations field renamed to '${name}'.`);
  };
  const columnChip = (field: string) => {
    if (!isColumn(field)) return null;
    if (renaming !== null) {
      return (
        <input
          key="relations"
          autoFocus
          aria-label="Relations field name"
          value={renaming}
          onChange={(e) => setRenaming(e.target.value)}
          onBlur={rename}
          onKeyDown={(e) => {
            if (e.key === "Enter") rename();
            if (e.key === "Escape") setRenaming(null);
          }}
          className="w-[160px] rounded-[6px] border border-warn bg-field px-2.5 py-1 text-[12px] text-fg outline-none"
        />
      );
    }
    return (
      <span
        key="relations"
        title="Relations Tracker column. The AI fills it during extraction; it is never saved in the glossary file. Double-click to rename. Turn off Enable Relations Tracker to remove it."
        onDoubleClick={() => !disabled && setRenaming(field)}
        className="inline-flex cursor-text items-center gap-1.5 rounded-[6px] border border-warn/50 bg-warn/20 px-2.5 py-1 text-[12px] font-semibold text-warn"
      >
        {field}
        <button
          type="button"
          aria-label={`Remove ${field}`}
          disabled={disabled}
          onClick={() => setStatus("The relations field stays while Enable Relations Tracker is on (General Settings).")}
        >
          <X size={11} />
        </button>
      </span>
    );
  };
  return (
    <div className="space-y-2">
      <TagListField
        label={label}
        value={value}
        disabled={disabled}
        renderItem={columnChip}
        onChange={(next) => {
          setStatus("");
          onChange(next);
        }}
        refuse={(field) => {
          if (!isColumn(field)) return false;
          setStatus(`'${field}' is the Relations Tracker field and is already in the list.`);
          return true;
        }}
      />
      {status && <p role="status" className="text-[12px] italic text-warn">{status}</p>}
    </div>
  );
}
