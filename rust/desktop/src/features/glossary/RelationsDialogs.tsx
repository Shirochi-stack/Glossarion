import { useId, useRef, useState } from "react";
import { SelectDropdown, useDismiss } from "../../components/controls";
import { Modal } from "../../components/Modal";
import type { Point } from "./relationsLayout";

export const buttonClass =
  "rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
export const fieldClass =
  "rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12.5px] text-fg outline-none focus:border-accent disabled:opacity-50";

export type Field = {
  name: string;
  label: string;
  value?: string;
  placeholder?: string;
  kind?: "text" | "area" | "number";
  options?: { value: string; label: string }[];
  /** A picker that also takes a name typed in. */
  suggestions?: string[];
  disabled?: boolean;
};

/** The tracker window's edit dialogs: labelled fields, a note, Save. */
export function EditDialog({ title, intro, fields, note, onSave, onClose }: {
  title: string;
  intro: string;
  fields: Field[];
  note?: string;
  onSave: (values: Record<string, string>) => void;
  onClose: () => void;
}) {
  const [values, setValues] = useState(() => Object.fromEntries(fields.map((f) => [f.name, f.value ?? ""])));
  const listId = useId();
  const input = (f: Field, first: boolean) => {
    const set = (value: string) => setValues((v) => ({ ...v, [f.name]: value }));
    if (f.options) return <SelectDropdown label={f.label} options={f.options} value={values[f.name]} onChange={set} />;
    const common = {
      "aria-label": f.label,
      value: values[f.name],
      placeholder: f.placeholder,
      disabled: f.disabled,
      autoFocus: first,
      className: `${fieldClass} w-full`,
      onChange: (e: { target: { value: string } }) => set(e.target.value),
    };
    if (f.kind === "area") return <textarea rows={5} {...common} />;
    return (
      <>
        <input type={f.kind === "number" ? "number" : "text"} min={0} list={f.suggestions && listId} {...common} />
        {f.suggestions && <datalist id={listId}>{f.suggestions.map((s) => <option key={s} value={s} />)}</datalist>}
      </>
    );
  };
  return (
    <Modal onClose={onClose} label={title} maxWidth={440} scroll
      className="rounded-[12px] border border-hairline-strong bg-popover p-5 shadow-[var(--shadow)]">
      <form
        className="space-y-3"
        onKeyDown={(e) => e.key === "Escape" && onClose()}
        onSubmit={(e) => {
          e.preventDefault();
          onClose();
          onSave(Object.fromEntries(Object.entries(values).map(([name, value]) => [name, value.trim()])));
        }}
      >
        <div>
          <h3 className="text-[15px] font-semibold text-fg">{title}</h3>
          <p className="mt-0.5 text-[12.5px] text-muted">{intro}</p>
        </div>
        {fields.map((f, i) => (
          <div key={f.name} className="space-y-1 text-[12.5px] text-fg">
            <div>{f.label}</div>
            {input(f, i === 0)}
          </div>
        ))}
        {note && <p className="text-[12px] text-muted">{note}</p>}
        <div className="flex justify-end gap-2 pt-1">
          <button type="button" className={buttonClass} onClick={onClose}>Cancel</button>
          <button type="submit" className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-[var(--accent-fg)]">
            Save
          </button>
        </div>
      </form>
    </Modal>
  );
}

/** null: a line between two groups. */
export type MenuItem = { text: string; run: () => void } | null;

export function ContextMenu({ at, items, onClose }: { at: Point; items: MenuItem[]; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  useDismiss(true, onClose, [box]);
  // the mouse is in window pixels, a style in the page's own: they differ when the GUI scale is a CSS zoom
  const zoom = Number(document.documentElement.style.getPropertyValue("zoom")) || 1;
  return (
    <div
      ref={box}
      role="menu"
      style={{ left: Math.min(at.x / zoom, window.innerWidth / zoom - 300), top: Math.min(at.y / zoom, window.innerHeight / zoom - 230) }}
      className="fixed z-[90] min-w-[200px] rounded-[9px] border border-hairline-strong bg-popover p-1 shadow-[var(--shadow)]"
    >
      {items.map((item, i) =>
        item === null ? (
          <div key={i} className="my-1 border-t border-hairline" />
        ) : (
          <button
            key={item.text}
            type="button"
            role="menuitem"
            className="block w-full rounded-[6px] px-2.5 py-1.5 text-left text-[12.5px] text-fg hover:bg-[var(--hairline)]"
            onClick={() => {
              onClose();
              item.run();
            }}
          >
            {item.text}
          </button>
        ),
      )}
    </div>
  );
}

/** The "Hide…" button and its list: a checked name is left out of the diagram. */
export function HideNames({ names, hidden, open, onOpen, onChange }: {
  names: { id: string; text: string }[];
  hidden: string[];
  open: boolean;
  onOpen: (open: boolean) => void;
  onChange: (hidden: string[]) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [query, setQuery] = useState("");
  useDismiss(open, () => onOpen(false), [box]);
  const wanted = query.trim().toLowerCase();
  return (
    <div ref={box} className="relative">
      <button
        type="button"
        className={buttonClass}
        aria-expanded={open}
        title="Pick names to leave out of the diagram (remembered for this book)"
        onClick={() => onOpen(!open)}
      >
        {hidden.length ? `Hide (${hidden.length})…` : "Hide…"}
      </button>
      {open && (
        <div className="absolute left-0 top-full z-20 mt-1 w-[280px] rounded-[9px] border border-hairline-strong bg-popover p-2 shadow-[var(--shadow)]">
          <input
            autoFocus
            aria-label="Search names"
            placeholder="Search names…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className={`${fieldClass} w-full`}
          />
          <div className="my-2 max-h-[280px] overflow-y-auto">
            {names.filter((n) => n.text.toLowerCase().includes(wanted)).map((n) => (
              <Check
                key={n.id}
                label={n.text}
                checked={hidden.includes(n.id)}
                onChange={(on) => onChange(on ? [...hidden, n.id] : hidden.filter((id) => id !== n.id))}
              />
            ))}
          </div>
          <div className="flex items-center justify-between text-[12px] text-muted">
            Checked names are hidden
            <button type="button" className={buttonClass} disabled={!hidden.length} onClick={() => onChange([])}>
              Show all
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export function Check({ label, tip, checked, onChange }: {
  label: string;
  tip?: string;
  checked: boolean;
  onChange: (on: boolean) => void;
}) {
  return (
    <label className="flex cursor-pointer items-center gap-1.5 py-0.5 text-[12.5px] text-fg" title={tip}>
      <input type="checkbox" className="accent-[var(--accent)]" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="truncate">{label}</span>
    </label>
  );
}
