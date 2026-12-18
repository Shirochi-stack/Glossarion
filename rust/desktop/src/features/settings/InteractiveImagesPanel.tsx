import { useCallback, useEffect, useState } from "react";
import { ImagePlus, RotateCcw, Search, Trash2, X } from "lucide-react";
import { Modal } from "../../components/Modal";
import { SelectDropdown, Toggle } from "../../components/controls";
import type { Api, InteractivePick, InteractivePrompt, InteractiveReferences, InteractiveStyles } from "../../lib/api";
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
    <div className="mb-2 text-[12px] text-muted">
      <p className="whitespace-pre-wrap" data-testid={`entry-${name}`}>{open ? text : short}</p>
      {cut && (
        <button type="button" className="text-[12px] text-accent hover:underline" onClick={() => setOpen((o) => !o)}>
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

/**
 * ☑ Pick characters… (PySide6 / Flet): every glossary entry of any type, with a search box and an entry-type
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
  const q = query.trim().toLowerCase();
  const shown = pool.filter((p) => (!kind || p.kind === kind) && (!q || p.name.toLowerCase().includes(q)));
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
        <SelectDropdown label="Entry type" value={kind} onChange={setKind} options={kindOptions} className="w-44" />
      </div>
      <div className="mt-2 min-h-0 flex-1 overflow-y-auto rounded-[8px] border border-hairline p-2" data-testid="pick-list">
        {shown.length === 0 && <p className="px-1 py-1 text-[12.5px] text-muted">{pool.length ? "No matches" : "No glossary entries: this book has no glossary in use."}</p>}
        {shown.map((p) => (
          <label key={p.name} className="flex cursor-pointer items-center gap-2 rounded-[6px] px-1.5 py-1 text-[13px] text-fg hover:bg-card-hover">
            <input type="checkbox" className="accent-[var(--accent)]" checked={ticked.has(p.name)}
              onChange={(e) => setTicked((t) => { const n = new Set(t); if (e.target.checked) n.add(p.name); else n.delete(p.name); return n; })} />
            <span className="flex-1">{p.name}</span>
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

/** Character references of the active book: profiles, the user's own pictures, drawn sheets, the book's art-style picture. */
export function InteractiveReferencesEditor({ api, bookRef }: { api: Api; bookRef: string }) {
  const { config, setValue } = useSettings();
  const [refs, setRefs] = useState<InteractiveReferences | null>(null);
  const [error, setError] = useState("");
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [newName, setNewName] = useState("");
  const [pathInput, setPathInput] = useState<Record<string, string>>({});
  const [picking, setPicking] = useState(false);

  useEffect(() => {
    if (!bookRef) return;
    setError("");
    api.interactiveReferences(bookRef).then(setRefs).catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [api, bookRef]);

  const edit = async (body: Parameters<Api["editInteractiveReferences"]>[0]) => {
    try {
      setRefs(await api.editInteractiveReferences(body));
      setError("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  const addPicture = async (name: string) => {
    let path = (pathInput[name] ?? "").trim();
    if (!path && isTauri()) path = (await pickPaths({ title: "Add a reference picture", filters: IMAGE_FILTERS }))[0] ?? "";
    if (!path) return;
    setPathInput((m) => ({ ...m, [name]: "" }));
    await edit({ folder: bookRef, action: "add_image", name: name || undefined, path });
  };

  if (!bookRef) return <Section title="Character references"><p className="text-[12.5px] text-muted">Open a book in the library first.</p></Section>;
  if (error && !refs) return <Section title="Character references"><p className="text-[12.5px] text-danger">{error}</p></Section>;
  if (!refs) return null;
  const choice = typeof config.interactive_images_style_reference === "string" ? config.interactive_images_style_reference : refs.style_reference;
  const pic = (rel: string) => api.interactivePictureUrl(bookRef, rel);
  const pictureRow = (key: string) => (
    <div className="flex items-center gap-2">
      <input aria-label={`Picture path ${key || "art style"}`} className={`${FIELD} flex-1`} placeholder={isTauri() ? "Browse… or paste a file path" : "Paste a file path"}
        value={pathInput[key] ?? ""} onChange={(e) => setPathInput((m) => ({ ...m, [key]: e.target.value }))} />
      <button type="button" className={BTN} onClick={() => void addPicture(key)}><ImagePlus size={12} /> Add picture</button>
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
        {refs.characters.map((c) => (
          <div key={c.name} className="rounded-[8px] border border-hairline p-3">
            <div className="mb-2 flex items-center justify-between gap-2">
              <span className="flex-1 text-[13px] font-semibold text-fg">{c.name}</span>
              <label className="flex cursor-pointer items-center gap-1.5 text-[12.5px] text-fg" title={NARRATOR_TIP}>
                <input type="checkbox" className="accent-[var(--accent)]" aria-label={`Narrator of ${c.name}`} checked={!!c.narrator}
                  onChange={(e) => void edit(e.target.checked
                    ? { folder: bookRef, action: "set_narrator", name: c.name }
                    : { folder: bookRef, action: "set_narrator" })} />
                Narrator (&quot;I&quot;)
              </label>
              <button type="button" className={BTN} onClick={() => void edit({ folder: bookRef, action: "remove_character", name: c.name })}>
                <Trash2 size={12} /> Remove
              </button>
            </div>
            <CardEntry name={c.name} text={c.entry ?? ""} />
            <textarea aria-label={`Profile of ${c.name}`} className={`${FIELD} min-h-[80px]`} value={drafts[c.name] ?? c.profile}
              onChange={(e) => setDrafts((d) => ({ ...d, [c.name]: e.target.value }))} />
            <div className="mt-1 flex items-center justify-between gap-2 text-[11.5px] text-muted">
              <span data-testid={`profile-state-${c.name}`}>
                {c.profile_source ? `Profile: ${c.profile_source}${c.profile_updated ? ` · ${c.profile_updated}` : ""}` : "No profile yet"}
                {c.appearance_unspecified ? NO_APPEARANCE_NOTE : ""}
              </span>
              <button type="button" className={BTN} disabled={drafts[c.name] === undefined || drafts[c.name] === c.profile}
                onClick={() => {
                  const text = drafts[c.name] ?? "";
                  setDrafts((d) => { const n = { ...d }; delete n[c.name]; return n; });
                  void edit({ folder: bookRef, action: "set_profile", name: c.name, text });
                }}>Save profile</button>
            </div>
            <div className="mt-2 flex flex-wrap gap-2">
              {c.user_images.map((rel) => (
                <Thumb key={rel} src={pic(rel)} label={rel} onRemove={() => void edit({ folder: bookRef, action: "remove_image", rel })} />
              ))}
              {c.drawn_images.map((rel) => (
                <Thumb key={rel} src={pic(rel)} label={`${rel} (drawn)`} onRemove={() => void edit({ folder: bookRef, action: "remove_image", rel })} />
              ))}
            </div>
            <div className="mt-2">{pictureRow(c.name)}</div>
          </div>
        ))}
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
