import { memo, useCallback, useEffect, useMemo, useState } from "react";
import { ImagePlus, RotateCcw, Search, Trash2, X } from "lucide-react";
import { Modal } from "../../components/Modal";
import { SelectDropdown, Toggle } from "../../components/controls";
import type { Api, InteractiveCharacter, InteractivePick, InteractivePrompt, InteractiveReferences, InteractiveStyles } from "../../lib/api";
import { isTauri, pickPaths } from "../../lib/platform";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { PlaceholderTextModal } from "../glossary/PlaceholderTextModal";

const BTN =
  "flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
const FIELD = "w-full rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12.5px] text-fg";
/** The character card's Narrator box tooltip (PySide6 interactive_images_gui.py, verbatim). */
const NARRATOR_TIP =
  "Tick when this character tells the story in the first person: its profile also reads the paragraphs " +
  "where \"I\" describes their own looks or clothes (\"I threw on my lab coat\"). One narrator per book.";
/** PySide6 interactive_images_gui.PLACEHOLDER_TEXT_MENU_ACTION (verbatim). */
const PLACEHOLDER_TEXT_MENU_ACTION = "Edit placeholder text…";
/** The card's profile line suffix (PySide6 interactive_images_core.profile_state_text, verbatim). */
export const NO_APPEARANCE_NOTE = " · no appearance given";

/** PySide6 interactive_images_core.entry_preview: the first 2 lines, at most 240 characters, "…" when cut. */
export function entryPreview(text: string, lines = 2, chars = 240): [string, boolean] {
  let short = text.split("\n").slice(0, lines).join("\n");
  if (short.length > chars) short = short.slice(0, chars).trimEnd();
  if (short === text) return [text, false];
  return [`${short.trimEnd()}…`, true];
}

/** A card's glossary text, cut to a couple of lines behind Read more (a merged character has a line per name). */
function CardEntry({ name, text }: { name: string; text: string }) {
  const [open, setOpen] = useState(false);
  useEffect(() => setOpen(false), [text]);
  if (!text || text === name) return null;
  const [short, cut] = entryPreview(text);
  return (
    <div className="mt-0.5 text-[11.5px] leading-snug text-muted">
      <p className="whitespace-pre-wrap" data-testid={`entry-${name}`}>{open ? text : short}</p>
      {cut && (
        <button type="button" className="text-[11.5px] text-accent hover:underline" onClick={() => setOpen((o) => !o)}>
          {open ? "Show less" : "Read more"}
        </button>
      )}
    </div>
  );
}
const IMAGE_FILTERS =[{ name: "Images", extensions: ["png", "jpg", "jpeg", "webp"] }];

/** A prompt is customised when its saved text differs from the built-in one. */
export function promptIsCustom(p: InteractivePrompt, saved: unknown): boolean {
  const text = typeof saved === "string" ? saved : p.value;
  return text !== p.default;
}

/** The book to edit: the active book of the library (same reference the glossary views use). */
function useBookRef(): string {
  return useWorkspace((s) => s.activeBookPath);
}

function Section({ title, children, hint }: { title: string; hint?: string; children: React.ReactNode }) {
  return (
    <section className="surface-card mb-5 rounded-[12px] p-5">
      <div className="text-[13.5px] font-medium tracking-[-0.01em] text-fg">{title}</div>
      {hint && <div className="mt-0.5 text-[12.5px] leading-relaxed text-muted">{hint}</div>}
      <div className="mt-3 space-y-3">{children}</div>
    </section>
  );
}

function Thumb({ src, label, onRemove, active, onClick }: {
  src: string; label: string; onRemove?: () => void; active?: boolean; onClick?: () => void;
}) {
  return (
    <div className={`relative h-24 w-20 overflow-hidden rounded-[7px] border ${active ? "border-accent" : "border-hairline"}`}>
      <img src={src} alt={label} title={label} className={`h-full w-full object-cover ${onClick ? "cursor-pointer" : ""}`} onClick={onClick} />
      {onRemove && (
        <button type="button" aria-label={`Remove ${label}`} onClick={onRemove}
          className="absolute top-1 right-1 rounded-full bg-black/60 p-0.5 text-white hover:text-danger">
          <X size={12} />
        </button>
      )}
    </div>
  );
}

/** Editable prompt texts (verbatim built-ins; "Reset" puts the built-in text back). */
export function InteractivePromptsEditor({ api }: { api: Api }) {
  const { config, setValue } = useSettings();
  const [prompts, setPrompts] = useState<InteractivePrompt[]>([]);
  const [placeholdersOpen, setPlaceholdersOpen] = useState(false);
  useEffect(() => {
    api.interactivePrompts().then((r) => setPrompts(r.prompts)).catch(() => setPrompts([]));
  }, [api]);
  return (
    <Section title="Prompts" hint="The texts sent to the planner, the image model and the profile writer. The {placeholders} are filled in for each request.">
      <div>
        <button type="button" className={BTN} onClick={() => setPlaceholdersOpen(true)}>{PLACEHOLDER_TEXT_MENU_ACTION}</button>
      </div>
      {placeholdersOpen && <PlaceholderTextModal api={api} kind="interactive" onClose={() => setPlaceholdersOpen(false)} />}
      {prompts.map((p) => {
        const saved = config[p.key];
        const text = typeof saved === "string" ? saved : p.value;
        return (
          <div key={p.key}>
            <div className="mb-1 flex items-center justify-between gap-2">
              <label htmlFor={`prompt-${p.key}`} className="text-[12.5px] font-medium text-fg">{p.label}</label>
              <button type="button" className={BTN} disabled={!promptIsCustom(p, saved)} onClick={() => setValue(p.key, p.default)}>
                <RotateCcw size={12} /> Reset
              </button>
            </div>
            <textarea id={`prompt-${p.key}`} className={`${FIELD} min-h-[110px] font-mono`} value={text}
              onChange={(e) => setValue(p.key, e.target.value)} />
            {p.placeholders.length > 0 && (
              <div className="mt-0.5 text-[11.5px] text-muted">Placeholders: {p.placeholders.map((x) => `{${x}}`).join(" ")}</div>
            )}
          </div>
        );
      })}
    </Section>
  );
}

/** The interactive styles (CSS presets): pick, view, save as your own, delete your own. */
export function InteractiveStylesEditor({ api }: { api: Api }) {
  const { setValue } = useSettings();
  const [styles, setStyles] = useState<InteractiveStyles | null>(null);
  const [draft, setDraft] = useState("");
  const [name, setName] = useState("");
  const [msg, setMsg] = useState("");
  const show = useCallback((s: InteractiveStyles) => {
    setStyles(s);
    const active = s.presets.find((p) => p.name === s.active);
    setDraft(active?.css ?? "");
    setName(active && !active.builtin ? active.name : "");
  }, []);
  useEffect(() => {
    api.interactiveStyles().then(show).catch((e) => setMsg(String(e)));
  }, [api, show]);
  if (!styles) return null;
  const active = styles.presets.find((p) => p.name === styles.active);
  const pick = (v: string) => {
    setValue("interactive_css_preset", v);
    show({ ...styles, active: v });
  };
  const save = async () => {
    try {
      const s = await api.saveInteractiveStyle(name.trim(), draft);
      setValue("interactive_css_preset", name.trim());
      show(s);
      setMsg(s.warnings?.length ? s.warnings.join("\n") : `Saved "${name.trim()}".`);
    } catch (e) {
      setMsg(e instanceof Error ? e.message : String(e));
    }
  };
  const remove = async () => {
    if (!active || active.builtin) return;
    try {
      show(await api.deleteInteractiveStyle(active.name));
      setMsg(`Deleted "${active.name}".`);
    } catch (e) {
      setMsg(e instanceof Error ? e.message : String(e));
    }
  };
  return (
    <Section title="Interactive styles" hint="CSS only: every rule is scoped under a .glx- class. The planner may give paragraphs the classes the chosen style defines.">
      <div className="flex flex-wrap items-center gap-2">
        <SelectDropdown label="Style preset" value={styles.active} onChange={pick} className="w-60"
          options={styles.presets.map((p) => ({ value: p.name, label: p.builtin ? p.name : `${p.name} (yours)` }))} />
        <button type="button" className={BTN} disabled={!active || active.builtin} onClick={() => void remove()}>
          <Trash2 size={12} /> Delete
        </button>
      </div>
      {active && active.classes.length > 0 && (
        <div className="text-[11.5px] text-muted">Classes: {active.classes.join(", ")}</div>
      )}
      <textarea aria-label="Style CSS" className={`${FIELD} min-h-[160px] font-mono`} value={draft} onChange={(e) => setDraft(e.target.value)} />
      <div className="flex flex-wrap items-center gap-2">
        <input aria-label="Style name" className={`${FIELD} w-60`} placeholder="Name for your style" value={name} onChange={(e) => setName(e.target.value)} />
        <button type="button" className={BTN} disabled={!name.trim() || !draft.trim()} onClick={() => void save()}>Save as my style</button>
      </div>
      {msg && <div className="whitespace-pre-line text-[12px] text-muted">{msg}</div>}
    </Section>
  );
}

type PoolEntry = InteractivePick["pool"][number];
/** The gender dropdown's first and last items (PySide6 interactive_images_gui.PICK_GENDER_TEXTS). */
export const PICK_GENDER_TEXTS = ["All genders", "Unknown"] as const;
const UNKNOWN_GENDER = "\u0000unknown";
const genderValue = (g?: string) => g || UNKNOWN_GENDER;

/** A Pick characters row: "Name (Gender)" when the glossary gives one, else the name. */
export function pickLabel(p: PoolEntry): string {
  return p.gender ? `${p.name} (${p.gender})` : p.name;
}

/** The gender dropdown: all, each gender with its count (most used first, ties A-Z), then Unknown when some have none. */
export function pickGenderOptions(pool: PoolEntry[]): Array<{ value: string; label: string }> {
  const counts = new Map<string, number>();
  let unknown = 0;
  for (const p of pool) {
    if (p.gender) counts.set(p.gender, (counts.get(p.gender) ?? 0) + 1);
    else unknown += 1;
  }
  const genders = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  return [
    { value: "", label: `${PICK_GENDER_TEXTS[0]} (${pool.length})` },
    ...genders.map(([g, n]) => ({ value: g, label: `${g} (${n})` })),
    ...(unknown ? [{ value: UNKNOWN_GENDER, label: `${PICK_GENDER_TEXTS[1]} (${unknown})` }] : []),
  ];
}

/**
 * ☑ Pick characters… (PySide6 / Flet): every glossary entry of any type, with a search box, an entry-type and a gender
 * dropdown above the list. Select all / Select none change only the entries shown; ticks on hidden ones are kept.
 */
export function PickCharactersModal({ pool, onSave, onClose }: {
  pool: InteractivePick["pool"];
  onSave: (names: string[]) => void;
  onClose: () => void;
}) {
  const [ticked, setTicked] = useState<Set<string>>(() => new Set(pool.filter((p) => p.ticked).map((p) => p.name)));
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState("");
  const [gender, setGender] = useState("");
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  const counts = new Map<string, number>();
  for (const p of pool) counts.set(p.kind, (counts.get(p.kind) ?? 0) + 1);
  const kindOptions = [
    { value: "", label: `All types (${pool.length})` },
    ...[...counts].map(([k, n]) => ({ value: k, label: `${k.charAt(0).toUpperCase()}${k.slice(1)} (${n})` })),
  ];
  const genderOptions = useMemo(() => pickGenderOptions(pool), [pool]);
  const q = query.trim().toLowerCase();
  // the search reads the name only, never the "(Female)" after it
  const shown = pool.filter((p) => (!kind || p.kind === kind) && (!gender || genderValue(p.gender) === gender)
    && (!q || p.name.toLowerCase().includes(q)));
  const setShown = (on: boolean) =>
    setTicked((t) => {
      const n = new Set(t);
      for (const p of shown) (on ? n.add(p.name) : n.delete(p.name));
      return n;
    });
  return (
    <Modal onClose={onClose} label="Pick characters" maxWidth={520} maxHeight={680} fill
      className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]">
      <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">Pick characters</h3>
      <p className="mt-1.5 text-[12.5px] leading-relaxed text-muted">
        Tick the glossary entries that get a profile and a reference picture in this book ({pool.length} entries of every type).
      </p>
      <div className="mt-3 flex items-center gap-2">
        <div className="relative flex-1">
          <Search size={13} className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-muted" />
          <input aria-label="Search names" className={`${FIELD} pl-7`} placeholder="Search names…" value={query}
            onChange={(e) => setQuery(e.target.value)} />
        </div>
        <SelectDropdown label="Entry type" value={kind} onChange={setKind} options={kindOptions} className="w-40" />
        <SelectDropdown label="Gender" value={gender} onChange={setGender} options={genderOptions} className="w-40" />
      </div>
      <div className="mt-2 min-h-0 flex-1 overflow-y-auto rounded-[8px] border border-hairline p-2" data-testid="pick-list">
        {shown.length === 0 && <p className="px-1 py-1 text-[12.5px] text-muted">{pool.length ? "No matches" : "No glossary entries: this book has no glossary in use."}</p>}
        {shown.map((p) => (
          <label key={p.name} className="flex cursor-pointer items-center gap-2 rounded-[6px] px-1.5 py-1 text-[13px] text-fg hover:bg-card-hover">
            <input type="checkbox" className="accent-[var(--accent)]" checked={ticked.has(p.name)}
              onChange={(e) => setTicked((t) => { const n = new Set(t); if (e.target.checked) n.add(p.name); else n.delete(p.name); return n; })} />
            <span className="flex-1">{pickLabel(p)}</span>
            {!kind && p.kind !== "character" && <span className="text-[11px] text-muted">{p.kind}</span>}
          </label>
        ))}
      </div>
      <p className="mt-2 text-[11.5px] leading-relaxed text-muted">
        Characters added with Add character are always included. Unticking a character keeps the profile and pictures it already has.
      </p>
      <div className="mt-3 flex items-center gap-2">
        <button type="button" className={BTN} onClick={() => setShown(true)}>Select all</button>
        <button type="button" className={BTN} onClick={() => setShown(false)}>Select none</button>
        <div className="flex-1" />
        <button type="button" className={BTN} onClick={onClose}>Cancel</button>
        <button type="button" className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95"
          onClick={() => onSave(pool.filter((p) => ticked.has(p.name)).map((p) => p.name))}>
          💾 Save
        </button>
      </div>
    </Modal>
  );
}

const CHEVRON_TIPS = { folded: "Show the profile, the pictures and the other buttons", open: "Fold this character" };
/** How many pictures an unfolded card shows before "+N". */
const CARD_PICTURES = 3;

/** The card's profile line (PySide6 core.profile_state_text, or "profile: unsaved changes"). */
export function profileStateText(c: InteractiveCharacter, draft?: string): string {
  if (draft !== undefined && draft !== c.profile) return "profile: unsaved changes";
  const base = c.profile_source ? `Profile: ${c.profile_source}${c.profile_updated ? ` · ${c.profile_updated}` : ""}` : "No profile yet";
  return `${base}${c.appearance_unspecified ? NO_APPEARANCE_NOTE : ""}`;
}

/** The folded card's one 48x64 picture; the webview loads and decodes it off the page's thread. */
function CardPicture({ src, count }: { src: string; count: number }) {
  // a new picture remounts this (key = src), so the state starts over without an effect racing onLoad
  const [state, setState] = useState<"loading" | "shown" | "missing">("loading");
  const box = "flex h-16 w-12 shrink-0 items-center justify-center overflow-hidden rounded-[6px] text-[10.5px] text-muted";
  if (!src) {
    return <div className={`${box} border border-dashed border-hairline`} title="Add your own image, or let a run draw one">No art</div>;
  }
  return (
    <div className={`${box} relative border border-hairline`} title={`${count} picture${count === 1 ? "" : "s"}: unfold the card to see them all`}>
      {state !== "shown" && <span className="absolute">{state === "missing" ? "missing" : "…"}</span>}
      {state !== "missing" && (
        <img src={src} alt="" loading="lazy" decoding="async" className={`h-full w-full object-cover ${state === "shown" ? "" : "opacity-0"}`}
          onLoad={() => setState("shown")} onError={() => setState("missing")} />
      )}
    </div>
  );
}

interface CardProps {
  c: InteractiveCharacter;
  open: boolean;
  draft: string | undefined;
  bookRef: string;
  onToggle: (name: string) => void;
  onDraft: (name: string, text: string | undefined) => void;
  edit: (body: Parameters<Api["editInteractiveReferences"]>[0]) => Promise<void>;
  addPicture: (name: string, path: string) => Promise<void>;
  pic: (rel: string, version?: string) => string;
  onView: (src: string, label: string) => void;
}

/**
 * One character (PySide6 CharacterCard): a folded row with the first picture, the name, the glossary gender and
 * text, the profile state and the Narrator box. A click on the row unfolds it: every picture, the profile, 💾 Save,
 * Add own image and Remove. The unfolded part is only built while it is open.
 */
const CharacterCard = memo(function CharacterCard({ c, open, draft, bookRef, onToggle, onDraft, edit, addPicture, pic, onView }: CardProps) {
  const pictures = [...c.user_images.map((rel) => ({ rel, label: rel })), ...c.drawn_images.map((rel) => ({ rel, label: `${rel} (drawn)` }))];
  const thumbSrc = c.thumb ? pic(c.thumb, c.thumb_version ?? "") : "";
  const toggle = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).closest("button, input, label, a, textarea")) return;
    onToggle(c.name);
  };
  return (
    <div className="rounded-[8px] border border-hairline px-2.5 py-2" data-testid={`card-${c.name}`}>
      <div className="flex cursor-pointer items-start gap-2" onClick={toggle} data-testid={`card-row-${c.name}`}>
        <button type="button" className="mt-0.5 w-4 shrink-0 text-[12px] text-muted hover:text-fg" aria-expanded={open}
          aria-label={`${open ? "Fold" : "Unfold"} ${c.name}`} title={open ? CHEVRON_TIPS.open : CHEVRON_TIPS.folded}
          onClick={() => onToggle(c.name)}>
          {open ? "▾" : "▸"}
        </button>
        <CardPicture key={thumbSrc} src={thumbSrc} count={pictures.length} />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <span className="text-[13px] font-semibold text-fg">{c.name}</span>
            {c.gender && <span className="text-[12px] text-muted" data-testid={`gender-${c.name}`}>{c.gender}</span>}
            <span className="flex-1" />
            <span className="text-[11.5px] text-muted" data-testid={`profile-state-${c.name}`}>{profileStateText(c, draft)}</span>
            <label className="flex cursor-pointer items-center gap-1.5 text-[12px] text-fg" title={NARRATOR_TIP}>
              <input type="checkbox" className="accent-[var(--accent)]" aria-label={`Narrator of ${c.name}`} checked={!!c.narrator}
                onChange={(e) => void edit(e.target.checked
                  ? { folder: bookRef, action: "set_narrator", name: c.name }
                  : { folder: bookRef, action: "set_narrator" })} />
              Narrator (&quot;I&quot;)
            </label>
          </div>
          <CardEntry name={c.name} text={c.entry ?? ""} />
        </div>
      </div>
      {open && <CardDetails c={c} draft={draft} bookRef={bookRef} pictures={pictures} onDraft={onDraft} edit={edit}
        addPicture={addPicture} pic={pic} onView={onView} />}
    </div>
  );
}, (a, b) =>
  a.open === b.open && a.draft === b.draft && a.bookRef === b.bookRef && a.edit === b.edit && a.addPicture === b.addPicture
  && a.pic === b.pic && a.onToggle === b.onToggle && a.onDraft === b.onDraft && a.onView === b.onView
  && JSON.stringify(a.c) === JSON.stringify(b.c));

/** The unfolded part of a card: the pictures, the profile with 💾 Save, Add own image and Remove. */
function CardDetails({ c, draft, bookRef, pictures, onDraft, edit, addPicture, pic, onView }: Omit<CardProps, "open" | "onToggle"> & {
  pictures: Array<{ rel: string; label: string }>;
}) {
  const [all, setAll] = useState(false);
  const [path, setPath] = useState("");
  const shown = all ? pictures : pictures.slice(0, CARD_PICTURES);
  const text = draft ?? c.profile;
  return (
    <div className="mt-2 space-y-2 pl-6">
      <div className="flex flex-wrap items-center gap-2">
        {pictures.length === 0 && (
          <div className="flex h-24 w-20 items-center justify-center rounded-[7px] border border-dashed border-hairline text-center text-[11px] text-muted">
            No art yet
          </div>
        )}
        {shown.map(({ rel, label }) => (
          <Thumb key={rel} src={pic(rel)} label={label} onClick={() => onView(pic(rel), label)}
            onRemove={() => void edit({ folder: bookRef, action: "remove_image", rel })} />
        ))}
        {!all && pictures.length > CARD_PICTURES && (
          <button type="button" className={BTN} onClick={() => setAll(true)}>+{pictures.length - CARD_PICTURES}</button>
        )}
      </div>
      <div className="flex items-start gap-2">
        <textarea aria-label={`Profile of ${c.name}`} className={`${FIELD} min-h-[64px] flex-1`} value={text}
          placeholder="No profile yet: a run writes one from the translated chapters, or type your own"
          onChange={(e) => onDraft(c.name, e.target.value)} />
        <button type="button" className={BTN} aria-label={`Save profile of ${c.name}`} disabled={draft === undefined || draft === c.profile}
          onClick={() => {
            onDraft(c.name, undefined);
            void edit({ folder: bookRef, action: "set_profile", name: c.name, text: draft ?? "" });
          }}>💾 Save</button>
      </div>
      <div className="flex items-center gap-2">
        <input aria-label={`Picture path ${c.name}`} className={`${FIELD} flex-1`} placeholder={isTauri() ? "Browse… or paste a file path" : "Paste a file path"}
          value={path} onChange={(e) => setPath(e.target.value)} />
        <button type="button" className={BTN} onClick={() => { const p = path; setPath(""); void addPicture(c.name, p); }}>
          <ImagePlus size={12} /> Add own image…
        </button>
        <span className="flex-1" />
        <button type="button" className={BTN} onClick={() => void edit({ folder: bookRef, action: "remove_character", name: c.name })}>
          <Trash2 size={12} /> Remove
        </button>
      </div>
    </div>
  );
}

/** Character references of the active book: profiles, the user's own pictures, drawn sheets, the book's art-style picture. */
export function InteractiveReferencesEditor({ api, bookRef }: { api: Api; bookRef: string }) {
  const { config, setValue } = useSettings();
  const [refs, setRefs] = useState<InteractiveReferences | null>(null);
  const [error, setError] = useState("");
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [newName, setNewName] = useState("");
  const [pathInput, setPathInput] = useState<Record<string, string>>({});
  const [picking, setPicking] = useState(false);
  // the unfolded cards, by name: kept while the book stays, forgotten when it changes
  const [expanded, setExpanded] = useState<Set<string>>(() => new Set());
  const [viewing, setViewing] = useState<{ src: string; label: string } | null>(null);

  useEffect(() => {
    if (!bookRef) return;
    setError("");
    setExpanded(new Set());
    setDrafts({});
    api.interactiveReferences(bookRef).then(setRefs).catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [api, bookRef]);

  const edit = useCallback(async (body: Parameters<Api["editInteractiveReferences"]>[0]) => {
    try {
      setRefs(await api.editInteractiveReferences(body));
      setError("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [api]);
  const addPicture = useCallback(async (name: string, typed: string) => {
    let path = typed.trim();
    if (!path && isTauri()) path = (await pickPaths({ title: "Add a reference picture", filters: IMAGE_FILTERS }))[0] ?? "";
    if (!path) return;
    await edit({ folder: bookRef, action: "add_image", name: name || undefined, path });
  }, [bookRef, edit]);
  const toggleCard = useCallback((name: string) => setExpanded((s) => {
    const n = new Set(s);
    if (!n.delete(name)) n.add(name);
    return n;
  }), []);
  const setDraft = useCallback((name: string, text: string | undefined) => setDrafts((d) => {
    const n = { ...d };
    if (text === undefined) delete n[name];
    else n[name] = text;
    return n;
  }), []);
  const cardPic = useCallback((rel: string, version = "") => api.interactivePictureUrl(bookRef, rel, false, version), [api, bookRef]);
  const view = useCallback((src: string, label: string) => setViewing({ src, label }), []);

  if (!bookRef) return <Section title="Character references"><p className="text-[12.5px] text-muted">Open a book in the library first.</p></Section>;
  if (error && !refs) return <Section title="Character references"><p className="text-[12.5px] text-danger">{error}</p></Section>;
  if (!refs) return null;
  const choice = typeof config.interactive_images_style_reference === "string" ? config.interactive_images_style_reference : refs.style_reference;
  const pic = (rel: string) => api.interactivePictureUrl(bookRef, rel);
  const pictureRow = (key: string) => (
    <div className="flex items-center gap-2">
      <input aria-label={`Picture path ${key || "art style"}`} className={`${FIELD} flex-1`} placeholder={isTauri() ? "Browse… or paste a file path" : "Paste a file path"}
        value={pathInput[key] ?? ""} onChange={(e) => setPathInput((m) => ({ ...m, [key]: e.target.value }))} />
      <button type="button" className={BTN}
        onClick={() => { const typed = pathInput[key] ?? ""; setPathInput((m) => ({ ...m, [key]: "" })); void addPicture(key, typed); }}>
        <ImagePlus size={12} /> Add picture
      </button>
    </div>
  );
  return (
    <>
      <Section title="Art style" hint={refs.style_reference_hint}>
        <div className="flex flex-wrap items-center gap-3">
          <SelectDropdown label="Art style reference" value={choice} className="w-64"
            options={refs.style_reference_options} onChange={(v) => setValue("interactive_images_style_reference", v)} />
          {!["none", "book", "custom"].includes(choice) && <Thumb src={api.builtinStylePictureUrl(choice)} label={choice} />}
        </div>
        {choice === "custom" && (
          <input aria-label="Art style picture path" className={FIELD} placeholder="Path to your art-style picture"
            value={typeof config.interactive_images_style_reference_path === "string" ? config.interactive_images_style_reference_path : ""}
            onChange={(e) => setValue("interactive_images_style_reference_path", e.target.value)} />
        )}
        {choice === "book" && (
          refs.book_images.length === 0
            ? <p className="text-[12.5px] text-muted">This book has no pictures of its own.</p>
            : <div className="flex flex-wrap gap-2">
                {refs.book_images.map((rel) => (
                  <Thumb key={rel} src={api.interactivePictureUrl(bookRef, rel, true)} label={rel} active={refs.style_book === rel}
                    onClick={() => void edit({ folder: bookRef, action: "set_style_book", rel })} />
                ))}
              </div>
        )}
        <div>
          <div className="mb-1 text-[12.5px] font-medium text-fg">Your art-style pictures</div>
          <div className="mb-2 flex flex-wrap gap-2">
            {refs.style.map((rel) => (
              <Thumb key={rel} src={pic(rel)} label={rel} onRemove={() => void edit({ folder: bookRef, action: "remove_image", rel })} />
            ))}
          </div>
          {pictureRow("")}
        </div>
      </Section>
      <Section title="Character references" hint="Profiles and pictures the image model gets for each character. Drawn reference sheets are kept here too.">
        {error && <p className="text-[12.5px] text-danger">{error}</p>}
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className={BTN} onClick={() => setPicking(true)}>☑ Pick characters…</button>
          {refs.pick.picked && (
            <button type="button" className={BTN} onClick={() => void edit({ folder: bookRef, action: "clear_pick" })}>
              ↺ Use Max characters again
            </button>
          )}
          <span className="text-[12px] text-muted" data-testid="pick-state">{refs.pick.state}</span>
        </div>
        {picking && (
          <PickCharactersModal pool={refs.pick.pool} onClose={() => setPicking(false)}
            onSave={(names) => { setPicking(false); void edit({ folder: bookRef, action: "set_pick", names }); }} />
        )}
        <div className="space-y-1.5" data-testid="character-cards">
          {refs.characters.map((c) => (
            <CharacterCard key={c.name} c={c} open={expanded.has(c.name)} draft={drafts[c.name]} bookRef={bookRef}
              onToggle={toggleCard} onDraft={setDraft} edit={edit} addPicture={addPicture} pic={cardPic} onView={view} />
          ))}
        </div>
        {viewing && (
          <Modal onClose={() => setViewing(null)} label={viewing.label} maxWidth={900} maxHeight={900}
            className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-3 shadow-[var(--shadow)]">
            <img src={viewing.src} alt={viewing.label} className="max-h-[80vh] w-full object-contain" />
            <div className="mt-2 flex justify-end"><button type="button" className={BTN} onClick={() => setViewing(null)}>Close</button></div>
          </Modal>
        )}
        <div className="flex items-center gap-2">
          <input aria-label="New character" className={`${FIELD} w-60`} placeholder="Character name" value={newName} onChange={(e) => setNewName(e.target.value)} />
          <button type="button" className={BTN} disabled={!newName.trim()}
            onClick={() => { const n = newName.trim(); setNewName(""); void edit({ folder: bookRef, action: "add_character", name: n }); }}>
            Add character
          </button>
        </div>
      </Section>
    </>
  );
}

/** The Interactive Images editors (PySide6 interactive_images_dialogs.py) for the settings sub-section. */
export function InteractiveImagesPanel() {
  const api = useSettings((s) => s.api);
  const { config, setValue } = useSettings();
  const bookRef = useBookRef();
  if (!api) return null;
  return (
    <div data-testid="interactive-images-panel">
      <Section title="Narration" hint="Reads each finished chapter aloud with the Text-to-Speech settings and adds a player to the chapter (and to the compiled EPUB).">
        <div className="flex items-center justify-between gap-3">
          <span className="text-[12.5px] text-fg">Narrate chapters (TTS)</span>
          <Toggle label="Narrate chapters (TTS)" checked={config.interactive_images_tts === true}
            onChange={(v) => setValue("interactive_images_tts", v)} />
        </div>
      </Section>
      <InteractiveReferencesEditor api={api} bookRef={bookRef} />
      <InteractiveStylesEditor api={api} />
      <InteractivePromptsEditor api={api} />
    </div>
  );
}
