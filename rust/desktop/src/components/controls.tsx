import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react";
import { createPortal } from "react-dom";
import { Check, ChevronDown, Eye, EyeOff, Plus, Search, X } from "lucide-react";
import type { SettingMeta } from "../lib/api";
import { Modal } from "./Modal";

/** A field's height: a settings row sets --field-h to a lower one. */
const fieldHeight = "h-[var(--field-h,34px)]";
const fieldLook =
  "rounded-[7px] border border-hairline bg-field px-3 text-[13px] text-fg outline-none transition-colors " +
  "focus:border-accent disabled:opacity-45";
const fieldBase = `${fieldHeight} ${fieldLook}`;

const ACRONYM_MAP: Record<string, string> = {
  ai: "AI", api: "API", apis: "APIs", aws: "AWS", b2: "B2", cjk: "CJK", cli: "CLI",
  cpu: "CPU", css: "CSS", csv: "CSV", dpi: "DPI", epub: "EPUB", gcp: "GCP", gif: "GIF",
  glm: "GLM", gpt: "GPT", gpu: "GPU", gui: "GUI", html: "HTML", http: "HTTP", https: "HTTPS",
  id: "ID", ids: "IDs", jpeg: "JPEG", jpg: "JPG", json: "JSON", llm: "LLM", ltr: "LTR",
  md: "MD", mt: "MT", ncx: "NCX", nim: "NIM", ocr: "OCR", opf: "OPF", pdf: "PDF", png: "PNG",
  qa: "QA", ram: "RAM", rs: "RS", rtl: "RTL", sdk: "SDK", sdlxliff: "SDLXLIFF", sse: "SSE",
  ssl: "SSL", svg: "SVG", tls: "TLS", toc: "TOC", tor: "TOR", tts: "TTS", txt: "TXT",
  ui: "UI", url: "URL", urls: "URLs", utf8: "UTF-8", webp: "WebP", xhtml: "XHTML",
  xml: "XML", zip: "ZIP",
};

const ACRONYM_RE = new RegExp(
  `\\b(${Object.keys(ACRONYM_MAP).sort((a, b) => b.length - a.length).join("|")})\\b`,
  "gi",
);

/** Standardize raw lowercase / snake_case / dotted / bad-acronym option values into crisp labels. */
export function formatChoiceLabel(raw: string): string {
  let s = raw.trim();
  if (!s) return "—";
  if (s.toLowerCase() === "xhigh") return "Extra High";
  s = s.replace(/\bpartial\.(b2?)\b/gi, (_, suffix: string) => `Partial ${suffix.toUpperCase()}`);
  if (s === s.toLowerCase() || s.includes("_")) {
    s = s
      .replace(/[_-]+/g, " ")
      .split(/\s+/)
      .map((word) => {
        const lower = word.toLowerCase();
        if (lower in ACRONYM_MAP) return ACRONYM_MAP[lower];
        return lower.charAt(0).toUpperCase() + lower.slice(1);
      })
      .join(" ");
  }
  return s.replace(ACRONYM_RE, (m) => ACRONYM_MAP[m.toLowerCase()] ?? m);
}

export function Toggle({ checked, onChange, disabled, label }: {
  checked: boolean; onChange: (v: boolean) => void; disabled?: boolean; label: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative h-[22px] w-[40px] shrink-0 rounded-full transition-colors duration-150 disabled:opacity-45 ${
        checked ? "bg-accent" : "bg-[var(--hairline-strong)]"
      }`}
    >
      <span
        className={`absolute top-[2px] left-[2px] h-[18px] w-[18px] rounded-full bg-white shadow-sm transition-transform duration-150 ease-[var(--ease-spring)] ${
          checked ? "translate-x-[18px]" : ""
        }`}
      />
    </button>
  );
}

export function Segmented<T extends string>({ options, value, onChange, disabled, label }: {
  options: Array<{ value: T; label: string }>; value: T; onChange: (v: T) => void; disabled?: boolean; label?: string;
}) {
  return (
    <div role="tablist" aria-label={label} className="inline-flex flex-wrap gap-0.5 rounded-[8px] border border-hairline bg-field p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          role="tab"
          aria-selected={o.value === value}
          disabled={disabled}
          onClick={() => onChange(o.value)}
          className={`whitespace-nowrap rounded-[6px] px-3 py-[var(--segment-py,4px)] text-[12.5px] font-medium transition-all duration-150 disabled:opacity-45 ${
            o.value === value
              ? "bg-card text-fg shadow-[0_1px_3px_rgba(0,0,0,0.3)]"
              : "text-muted hover:text-fg"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/**
 * Close a popover or panel on a mousedown outside `refs`, or on Escape, while `open`. A mousedown inside a
 * portaled SelectDropdown menu (data-gl-portal-menu) counts as inside, so picking from a dropdown that sits in
 * the popover does not close the popover.
 */
export function useDismiss(open: boolean, onClose: () => void, refs: ReadonlyArray<RefObject<HTMLElement | null>>) {
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  const refsRef = useRef(refs);
  refsRef.current = refs;
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (refsRef.current.some((r) => r.current?.contains(target))) return;
      if (target instanceof Element && target.closest("[data-gl-portal-menu]")) return;
      closeRef.current();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeRef.current();
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);
}

export interface SelectOption {
  value: string;
  label: string;
  /** Shown greyed out and not selectable. */
  disabled?: boolean;
  /** Second line under the label (e.g. why it is disabled, or a download size). */
  detail?: string;
  /** The hover text when it says more than `detail`. */
  title?: string;
}

/** Custom portaled dropdown — never clipped by overflow-hidden or content-visibility! */
/**
 * The value a combo box's mouse wheel selects (QComboBox::wheelEvent): wheel down the next choice, up the
 * previous one, disabled choices skipped, no wrap-around. Null when it stays.
 */
export function wheelStepValue(values: ReadonlyArray<string>, current: string, direction: number): string | null {
  if (!direction || !values.length) return null;
  const at = values.indexOf(current);
  if (at < 0) return values[0] ?? null;
  const next = at + (direction > 0 ? 1 : -1);
  if (next < 0 || next >= values.length) return null;
  return values[next];
}

/** `bool(config.get(key, True))`: a "Lock Mouse Wheel" setting, on unless the user turned it off. */
export function isWheelLocked(config: Record<string, unknown>, key: string): boolean {
  const v = config[key];
  return v === undefined ? true : Boolean(v);
}

/** Pixels of wheel travel per step (a mouse notch is ~100). */
const WHEEL_STEP_PX = 50;

/**
 * Mouse-wheel selection on a closed combo box, as PySide6's main model and profile boxes do when their
 * "Lock Mouse Wheel" setting is off (`model_mousewheel_locked`, `profile_mousewheel_locked`; on by default,
 * when the wheel scrolls the page instead). `values` are the selectable choices in list order.
 */
export function useWheelSelect<T extends HTMLElement>(
  ref: RefObject<T | null>,
  enabled: boolean,
  values: ReadonlyArray<string>,
  value: string,
  onChange: (v: string) => void,
  blocked = false,
) {
  const state = useRef({ values, value, onChange, blocked, travel: 0 });
  state.current.values = values;
  state.current.value = value;
  state.current.onChange = onChange;
  state.current.blocked = blocked;
  useEffect(() => {
    const el = ref.current;
    if (!el || !enabled) return;
    const onWheel = (e: WheelEvent) => {
      const s = state.current;
      if (s.blocked || !e.deltaY) return;
      e.preventDefault();
      let direction = 0;
      if (e.deltaMode !== 0) {
        direction = Math.sign(e.deltaY);
      } else {
        s.travel += e.deltaY;
        if (Math.abs(s.travel) < WHEEL_STEP_PX) return;
        direction = Math.sign(s.travel);
        s.travel = 0;
      }
      const next = wheelStepValue(s.values, s.value, direction);
      if (next !== null && next !== s.value) {
        s.value = next;
        s.onChange(next);
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [ref, enabled]);
}

export function SelectDropdown({ options, value, onChange, disabled, label, className = "", wheelSelect = false }: {
  options: SelectOption[];
  value: string;
  onChange: (v: string) => void;
  disabled?: boolean;
  label: string;
  className?: string;
  /** The wheel over the closed box changes the choice (an unlocked "Lock Mouse Wheel"). */
  wheelSelect?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [pos, setPos] = useState<{ left: number; top: number; width: number; flip: boolean } | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const wheelValues = useMemo(() => options.filter((o) => !o.disabled).map((o) => o.value), [options]);
  useWheelSelect(triggerRef, wheelSelect, wheelValues, value, onChange, open || Boolean(disabled));

  const updatePosition = () => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const menuWidth = Math.max(rect.width, 220);
    const spaceBelow = window.innerHeight - rect.bottom;
    const flip = spaceBelow < 260 && rect.top > spaceBelow;
    const left = Math.min(Math.max(8, rect.right - menuWidth), window.innerWidth - menuWidth - 8);
    setPos({
      left,
      top: flip ? rect.top - 6 : rect.bottom + 6,
      width: menuWidth,
      flip,
    });
  };

  useLayoutEffect(() => {
    if (open) updatePosition();
  }, [open]);

  useDismiss(open, () => setOpen(false), [triggerRef, menuRef]);

  useEffect(() => {
    if (!open) return;
    const onReposition = () => updatePosition();
    window.addEventListener("resize", onReposition);
    window.addEventListener("scroll", onReposition, true);
    return () => {
      window.removeEventListener("resize", onReposition);
      window.removeEventListener("scroll", onReposition, true);
    };
  }, [open]);

  const currentOpt = options.find((o) => o.value === value);
  const currentLabel = currentOpt ? currentOpt.label : value ? formatChoiceLabel(value) : "Select…";
  const filtered = useMemo(() => {
    const t = q.trim().toLowerCase();
    return t ? options.filter((o) => o.label.toLowerCase().includes(t) || o.value.toLowerCase().includes(t)) : options;
  }, [options, q]);

  return (
    <div className={`relative ${className}`}>
      <button
        ref={triggerRef}
        type="button"
        aria-label={label}
        aria-expanded={open}
        disabled={disabled}
        onClick={() => { setOpen(!open); setQ(""); }}
        className={`${fieldBase} flex w-full min-w-[180px] items-center justify-between gap-3 text-left hover:border-[var(--hairline-strong)]`}
      >
        <span className="truncate">{currentLabel}</span>
        <ChevronDown size={14} className={`shrink-0 text-muted transition-transform ${open ? "rotate-180" : ""}`} />
      </button>
      {open && pos && createPortal(
        <div
          ref={menuRef}
          role="listbox"
          data-gl-portal-menu="true"
          style={{
            position: "fixed",
            left: pos.left,
            top: pos.top,
            width: pos.width,
            transform: pos.flip ? "translateY(-100%)" : undefined,
          }}
          className="z-[100] overflow-hidden rounded-[10px] border border-[var(--hairline-strong)] bg-popover p-1.5 shadow-[var(--shadow)]"
        >
          {options.length > 8 && (
            <div className="relative mb-1.5">
              <Search size={12} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
              <input
                autoFocus
                placeholder="Filter…"
                value={q}
                onChange={(e) => setQ(e.target.value)}
                className="h-7.5 w-full rounded-[6px] border border-hairline bg-field pl-7 pr-2 text-[12px] text-fg outline-none focus:border-accent"
              />
            </div>
          )}
          <div className="max-h-60 space-y-0.5 overflow-y-auto">
            {filtered.map((o) => (
              <button
                key={o.value}
                type="button"
                role="option"
                aria-selected={o.value === value}
                aria-disabled={o.disabled || undefined}
                disabled={o.disabled}
                title={o.title || o.detail}
                onClick={() => { onChange(o.value); setOpen(false); }}
                className={`flex w-full items-center justify-between gap-2 rounded-[6px] px-2.5 py-1.5 text-left text-[12.5px] transition-colors disabled:cursor-not-allowed disabled:opacity-45 ${
                  o.value === value ? "bg-accent-soft font-medium text-fg" : "text-fg/85 hover:bg-[var(--hairline)]"
                }`}
              >
                {o.detail ? (
                  <span className="min-w-0">
                    <span className="block truncate">{o.label}</span>
                    <span className="block truncate text-[11px] text-muted">{o.detail}</span>
                  </span>
                ) : (
                  <span className="truncate">{o.label}</span>
                )}
                {o.value === value && <Check size={13} className="shrink-0 text-accent" />}
              </button>
            ))}
            {filtered.length === 0 && (
              <div className="px-2.5 py-3 text-center text-[12px] text-muted">No matches</div>
            )}
          </div>
        </div>,
        document.body,
      )}
    </div>
  );
}

/** Interactive tag-chip editor for list settings (eliminates raw JSON `[]` brackets!). */
export function TagListField({ label, value, onChange, disabled, renderItem, refuse }: {
  label: string; value: unknown; onChange: (v: string[]) => void; disabled: boolean;
  /** Another chip for an item; null: the usual one. */
  renderItem?: (item: string) => ReactNode;
  /** True: the typed item is not added. */
  refuse?: (item: string) => boolean;
}) {
  const items = Array.isArray(value) ? value.map((x) => String(x)) : [];
  const [draft, setDraft] = useState("");
  const add = () => {
    const clean = draft.trim();
    if (!clean) return;
    if (refuse?.(clean)) return setDraft("");
    if (items.includes(clean)) return;
    onChange([...items, clean]);
    setDraft("");
  };
  return (
    <div className="w-full space-y-2">
      {items.length > 0 ? (
        <div className="flex flex-wrap gap-1.5">
          {items.map((item, idx) => renderItem?.(item) ?? (
            <span
              key={`${item}-${idx}`}
              className="inline-flex items-center gap-1.5 rounded-[6px] border border-hairline bg-field px-2.5 py-1 text-[12px] text-fg"
            >
              <span className="max-w-[260px] truncate">{item}</span>
              {!disabled && (
                <button
                  type="button"
                  aria-label={`Remove ${item}`}
                  onClick={() => onChange(items.filter((_, i) => i !== idx))}
                  className="text-muted hover:text-danger"
                >
                  <X size={11} />
                </button>
              )}
            </span>
          ))}
        </div>
      ) : (
        <div className="text-[12px] text-muted">No items configured.</div>
      )}
      {!disabled && (
        <div className="flex items-center gap-2">
          <input
            aria-label={`Add item to ${label}`}
            placeholder="Type an item and press Enter…"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); add(); } }}
            className={`${fieldBase} flex-1`}
          />
          <button
            type="button"
            onClick={add}
            disabled={!draft.trim()}
            className={`flex ${fieldHeight} items-center gap-1 rounded-[7px] border border-hairline bg-card px-3 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40`}
          >
            <Plus size={13} /> Add
          </button>
        </div>
      )}
    </div>
  );
}

/** Structured key-value editor for dict settings (eliminates raw JSON `{}` brackets!). */
export function KeyValueField({ value, onChange, disabled }: {
  value: unknown; onChange: (v: Record<string, unknown>) => void; disabled: boolean;
}) {
  const obj: Record<string, unknown> = value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
  const entries = Object.entries(obj);
  const [newKey, setNewKey] = useState("");
  const [newVal, setNewVal] = useState("");

  // Detect nested boolean-flag maps (e.g. custom_entry_types: { character: { enabled: true, has_gender: true } })
  const isBoolMap =
    entries.length > 0 &&
    entries.every(
      ([, v]) =>
        v !== null &&
        typeof v === "object" &&
        !Array.isArray(v) &&
        Object.keys(v as Record<string, unknown>).length > 0 &&
        Object.values(v as Record<string, unknown>).every((fv) => typeof fv === "boolean"),
    );

  if (isBoolMap) {
    const flagCols = Array.from(
      new Set(entries.flatMap(([, v]) => Object.keys(v as Record<string, boolean>))),
    );
    const addTyped = () => {
      const k = newKey.trim().toLowerCase();
      if (!k) return;
      const defaults: Record<string, boolean> = {};
      for (const col of flagCols) defaults[col] = col === "enabled";
      onChange({ ...obj, [k]: defaults });
      setNewKey("");
    };
    return (
      <div className="w-full space-y-2">
        <div className="divide-y divide-[var(--hairline)] overflow-hidden rounded-[8px] border border-hairline bg-field">
          <div className="flex items-center gap-3 bg-card/60 px-3.5 py-2 text-[11px] font-semibold uppercase tracking-wider text-muted">
            <span className="flex-1">Entry Type</span>
            {flagCols.map((col) => (
              <span key={col} className="w-24 text-center">{formatChoiceLabel(col)}</span>
            ))}
            {!disabled && <span className="w-6" />}
          </div>
          {entries.map(([k, v]) => {
            const flags = v as Record<string, boolean>;
            return (
              <div key={k} className="flex items-center gap-3 px-3.5 py-2.5 text-[13px]">
                <span className="flex-1 truncate font-medium text-fg" title={k}>{formatChoiceLabel(k)}</span>
                {flagCols.map((col) => (
                  <div key={col} className="flex w-24 justify-center">
                    <Toggle
                      checked={Boolean(flags[col])}
                      disabled={disabled}
                      label={`${formatChoiceLabel(k)} ${formatChoiceLabel(col)}`}
                      onChange={(checked) =>
                        onChange({ ...obj, [k]: { ...flags, [col]: checked } })
                      }
                    />
                  </div>
                ))}
                {!disabled && (
                  <button
                    type="button"
                    aria-label={`Delete ${k}`}
                    onClick={() => {
                      const copy = { ...obj };
                      delete copy[k];
                      onChange(copy);
                    }}
                    className="w-6 p-1 text-muted hover:text-danger"
                  >
                    <X size={13} />
                  </button>
                )}
              </div>
            );
          })}
        </div>
        {!disabled && (
          <div className="flex items-center gap-2">
            <input
              placeholder="New entry type (e.g. skills, factions)…"
              value={newKey}
              onChange={(e) => setNewKey(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); addTyped(); } }}
              className={`${fieldBase} flex-1`}
            />
            <button
              type="button"
              onClick={addTyped}
              disabled={!newKey.trim()}
              className={`flex ${fieldHeight} items-center gap-1 rounded-[7px] border border-hairline bg-card px-3 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40`}
            >
              <Plus size={13} /> Add
            </button>
          </div>
        )}
      </div>
    );
  }

  const add = () => {
    const k = newKey.trim();
    if (!k) return;
    onChange({ ...obj, [k]: newVal });
    setNewKey("");
    setNewVal("");
  };

  return (
    <div className="w-full space-y-2">
      {entries.length > 0 ? (
        <div className="divide-y divide-[var(--hairline)] overflow-hidden rounded-[8px] border border-hairline bg-field">
          {entries.map(([k, v]) => (
            <div key={k} className="flex items-center gap-2 px-3 py-2 text-[12.5px]">
              <span className="w-40 shrink-0 truncate font-medium text-fg" title={k}>{k}</span>
              <input
                disabled={disabled}
                defaultValue={typeof v === "string" ? v : JSON.stringify(v)}
                onBlur={(e) => {
                  const next = e.target.value;
                  if (next !== String(v)) onChange({ ...obj, [k]: next });
                }}
                className="h-7 flex-1 rounded-[5px] border border-hairline bg-card px-2 text-[12px] text-fg outline-none focus:border-accent"
              />
              {!disabled && (
                <button
                  type="button"
                  aria-label={`Delete ${k}`}
                  onClick={() => {
                    const copy = { ...obj };
                    delete copy[k];
                    onChange(copy);
                  }}
                  className="p-1 text-muted hover:text-danger"
                >
                  <X size={13} />
                </button>
              )}
            </div>
          ))}
        </div>
      ) : (
        <div className="text-[12px] text-muted">No entries configured.</div>
      )}
      {!disabled && (
        <div className="flex items-center gap-2">
          <input
            placeholder="Key"
            value={newKey}
            onChange={(e) => setNewKey(e.target.value)}
            className={`${fieldBase} w-40`}
          />
          <input
            placeholder="Value"
            value={newVal}
            onChange={(e) => setNewVal(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); add(); } }}
            className={`${fieldBase} flex-1`}
          />
          <button
            type="button"
            onClick={add}
            disabled={!newKey.trim()}
            className={`flex ${fieldHeight} items-center gap-1 rounded-[7px] border border-hairline bg-card px-3 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40`}
          >
            <Plus size={13} /> Add
          </button>
        </div>
      )}
    </div>
  );
}

/** The width of the answer buttons that sit in the middle of a question. */
export const ANSWER_BUTTON = "min-w-[140px]";

/** In-app modal replacing broken `window.confirm()` on Linux WebKitGTK. */
export function ConfirmModal({ open, title, message, confirmLabel = "Confirm", cancelLabel = "Cancel", danger = false, onConfirm, onCancel, choices, onChoice, centered = false, defaultCancel = false, children }: {
  open: boolean; title: string; message: string; confirmLabel?: string; cancelLabel?: string; danger?: boolean;
  onConfirm: () => void; onCancel: () => void;
  /** Several answers instead of one Confirm button, one under the other; the first is the suggested one. */
  choices?: Array<{ id: string; label: string }>;
  onChoice?: (id: string) => void;
  /** The buttons in the middle and equally wide ({@link ANSWER_BUTTON}). */
  centered?: boolean;
  /** The Cancel button has the focus: Enter answers No. */
  defaultCancel?: boolean;
  /** More controls between the message and the buttons. */
  children?: ReactNode;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onCancel();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onCancel]);
  if (!open) return null;
  return (
    <Modal onClose={onCancel} label={title} maxWidth={400} scroll className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]">
      <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">{title}</h3>
      <p className={`mt-1.5 whitespace-pre-line text-[13px] leading-relaxed text-muted${/[◀▶]/.test(message) ? " [font-variant-emoji:text]" : ""}`}>{message}</p>
      {choices?.length ? (
        <div className="mt-4 flex flex-col gap-1.5">
          {choices.map((c, i) => (
            <button
              key={c.id}
              type="button"
              onClick={() => onChoice?.(c.id)}
              className={`rounded-[7px] px-3.5 py-1.5 text-[12.5px] ${
                i === 0
                  ? "bg-accent font-semibold text-white hover:opacity-95"
                  : "border border-hairline bg-card font-medium text-fg hover:bg-card-hover"
              }`}
            >
              {c.label}
            </button>
          ))}
        </div>
      ) : null}
      {children}
      <div className={`mt-5 flex ${centered ? "justify-center gap-3.5" : "justify-end gap-2"}`}>
        <button
          type="button"
          autoFocus={defaultCancel}
          onClick={onCancel}
          className={`rounded-[7px] border border-hairline bg-card px-3.5 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover ${centered ? ANSWER_BUTTON : ""}`}
        >
          {cancelLabel}
        </button>
        {!choices?.length && (
          <button
            type="button"
            onClick={onConfirm}
            className={`rounded-[7px] px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 ${
              danger ? "bg-danger" : "bg-accent"
            } ${centered ? ANSWER_BUTTON : ""}`}
          >
            {confirmLabel}
          </button>
        )}
      </div>
    </Modal>
  );
}

/** A question before paid requests: Yes / No in the middle, No unless you pick Yes. */
/** `count`: a number field (1 to `max`) under the text; its number goes to `onYes`. */
export interface Question { title: string; message: string; count?: { label: string; max: number }; onYes: (count: number) => void }

export function QuestionModal({ question, onClose }: { question: Question | null; onClose: () => void }) {
  const [text, setText] = useState("1");
  useEffect(() => setText("1"), [question]);
  const field = question?.count;
  const count = Math.min(field?.max ?? 1, Math.max(1, Math.floor(Number(text)) || 1));
  return (
    <ConfirmModal open={!!question} title={question?.title ?? ""} message={question?.message ?? ""} centered defaultCancel
      confirmLabel="Yes" cancelLabel="No" onCancel={onClose} onConfirm={() => { onClose(); question?.onYes(count); }}>
      {field && (
        <label className="mt-3 flex items-center justify-center gap-2 text-[12.5px] text-fg">
          {field.label}
          <input type="number" min={1} max={field.max} value={text} className={`${fieldBase} h-8 w-20 px-2 text-center`}
            onChange={(e) => setText(e.target.value)} onBlur={() => setText(String(count))} />
        </label>
      )}
    </ConfirmModal>
  );
}

function choicePairs(choices: unknown[]): Array<{ value: string; label: string }> {
  return choices.map((c) =>
    Array.isArray(c)
      ? { value: String(c[0]), label: formatChoiceLabel(String(c[1])) }
      : { value: String(c), label: formatChoiceLabel(String(c)) },
  );
}

function NumberField({ meta, value, onChange, disabled }: {
  meta: SettingMeta; value: unknown; onChange: (v: unknown) => void; disabled: boolean;
}) {
  const [text, setText] = useState(value == null ? "" : String(value));
  useEffect(() => setText(value == null ? "" : String(value)), [value]);
  return (
    <input
      aria-label={meta.label}
      type="number"
      inputMode="decimal"
      className={`${fieldBase} w-28 px-3.5 text-right font-mono text-[13px] tabular-nums`}
      value={text}
      min={meta.min ?? undefined}
      max={meta.max ?? undefined}
      step={meta.type === "int" ? 1 : "any"}
      disabled={disabled}
      onChange={(e) => setText(e.target.value)}
      onBlur={() => {
        if (text.trim() === "") return setText(value == null ? "" : String(value));
        const n = meta.type === "int" ? parseInt(text, 10) : parseFloat(text);
        if (Number.isFinite(n) && n !== value) onChange(n);
        else setText(value == null ? "" : String(value));
      }}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
    />
  );
}

/** PySide6's "minimum length" slider (`glossary_min_chars_slider_row`) and its percentage slider ("Ignore rare
 * gender flips"): whole numbers with the value spelled out beside it. The value is saved when the handle is let go, not at every step of a drag. */
function SliderField({ meta, value, onChange, disabled }: {
  meta: SettingMeta; value: unknown; onChange: (v: unknown) => void; disabled: boolean;
}) {
  const min = meta.min ?? 0;
  const max = meta.max ?? 10;
  const n = Number(value ?? meta.default);
  const saved = Math.min(max, Math.max(min, Number.isFinite(n) ? n : min));
  const [current, setCurrent] = useState(saved);
  useEffect(() => setCurrent(saved), [saved]);
  const commit = () => {
    if (current !== saved) onChange(current);
  };
  const text = meta.unit === "%" ? `${current}%` : current === 0 ? "0 (no minimum)" : `${current} ${meta.unit ?? ""}`.trim();
  return (
    <span className="inline-flex items-center gap-3">
      <input
        aria-label={meta.label}
        aria-valuetext={text}
        type="range"
        className="gl-range w-[180px]"
        value={current}
        min={min}
        max={max}
        step={1}
        disabled={disabled}
        onChange={(e) => setCurrent(Number(e.target.value))}
        onPointerUp={commit}
        onKeyUp={commit}
        onBlur={commit}
      />
      <span className="w-[110px] text-[12.5px] text-muted tabular-nums">{text}</span>
    </span>
  );
}

/** A text whose default has line breaks stays a multi-line box when it is emptied. */
export function isMultilineDefault(meta: SettingMeta): boolean {
  return typeof meta.default === "string" && meta.default.includes("\n");
}

function StringField({ meta, value, onChange, disabled, placeholder }: {
  meta: SettingMeta; value: unknown; onChange: (v: unknown) => void; disabled: boolean; placeholder?: string;
}) {
  const str = value == null ? "" : String(value);
  const isMaskedSecret = Boolean(meta.secret && str.startsWith("••••"));
  const [text, setText] = useState(isMaskedSecret ? "" : str);
  const [reveal, setReveal] = useState(false);
  useEffect(() => setText(isMaskedSecret ? "" : str), [str, isMaskedSecret]);
  const commit = () => {
    if (isMaskedSecret && text.trim() === "") return;
    if (text !== str) onChange(text);
  };
  const long = /prompt|pattern|template|css|sequences/i.test(meta.key) || str.length > 72 || str.includes("\n") || isMultilineDefault(meta);
  if (long && !meta.secret) {
    return (
      <textarea
        aria-label={meta.label}
        spellCheck={false}
        rows={Math.min(8, Math.max(3, str.split("\n").length))}
        className={`${fieldLook} block w-full resize-y py-2 font-mono text-[12.5px] leading-relaxed`}
        value={text}
        placeholder={placeholder}
        disabled={disabled}
        onMouseDown={(e) => e.stopPropagation()}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
      />
    );
  }
  return (
    <span className="relative inline-flex w-full min-w-[240px] max-w-[340px]">
      <input
        aria-label={meta.label}
        type={meta.secret && !reveal ? "password" : "text"}
        spellCheck={false}
        autoComplete="off"
        placeholder={isMaskedSecret ? `${str} (saved — paste new key to replace)` : placeholder}
        className={`${fieldBase} w-full ${meta.secret ? "pr-9 font-mono" : ""}`}
        value={text}
        disabled={disabled}
        onMouseDown={(e) => e.stopPropagation()}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
      />
      {meta.secret && (
        <button type="button" aria-label={reveal ? "Hide value" : "Show value"} onClick={() => setReveal(!reveal)}
          className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted hover:text-fg">
          {reveal ? <EyeOff size={14} /> : <Eye size={14} />}
        </button>
      )}
    </span>
  );
}

/** Schema-driven control for one setting — zero raw JSON bracket textareas! */
export function SettingControl({ meta, value, onChange, locked, placeholder }: {
  meta: SettingMeta; value: unknown; onChange: (v: unknown) => void; locked: boolean;
  /** Placeholder for text settings (shown while the value is empty). */
  placeholder?: string;
}): ReactNode {
  const disabled = locked || !!meta.readonly;
  if (meta.widget === "tags" || meta.type === "list") {
    return <TagListField label={meta.label} value={value} onChange={onChange} disabled={disabled} />;
  }
  if (meta.widget === "kv" || meta.type === "dict" || meta.type === "json") {
    return <KeyValueField value={value} onChange={onChange} disabled={disabled} />;
  }
  switch (meta.type) {
    case "bool":
      return <Toggle checked={Boolean(value)} onChange={onChange} disabled={disabled} label={meta.label} />;
    case "int":
    case "float":
      if (meta.widget === "slider") return <SliderField meta={meta} value={value} onChange={onChange} disabled={disabled} />;
      return <NumberField meta={meta} value={value} onChange={onChange} disabled={disabled} />;
    case "choice": {
      const opts = choicePairs(meta.choices ?? []);
      const current = value == null ? "" : String(value);
      if (opts.length > 0 && opts.length <= 3 && opts.every((o) => o.label.length <= 12)) {
        return <Segmented label={meta.label} options={opts} value={current} onChange={onChange} disabled={disabled} />;
      }
      return (
        <SelectDropdown
          label={meta.label}
          options={opts.some((o) => o.value === current) ? opts : [{ value: current, label: formatChoiceLabel(current) }, ...opts]}
          value={current}
          onChange={onChange}
          disabled={disabled}
        />
      );
    }
    default:
      return <StringField meta={meta} value={value} onChange={onChange} disabled={disabled} placeholder={placeholder} />;
  }
}
