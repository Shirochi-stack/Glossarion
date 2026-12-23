import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Network, Undo2, X } from "lucide-react";
import { ConfirmModal, SelectDropdown } from "../../components/controls";
import type { Api, RelationsEdge, RelationsEdit, RelationsGraph, RelationsHistory, TrackedDescription } from "../../lib/api";
import { RelationsCanvas, type RelationsCanvasHandle } from "./RelationsCanvas";
import { buttonClass, Check, ContextMenu, EditDialog, fieldClass, HideNames, type Field, type MenuItem } from "./RelationsDialogs";
import { MAX_LABELLED_EDGES, type Point } from "./relationsLayout";
import { RelationsPanel, type HistoryEntry } from "./RelationsPanel";

const POLL_MS = 1000;
const NOTICE_MS = 8000;

type Character = { id: string; raw_name: string; label: string; translated: string };

const withRaw = (n: { label: string; raw_name: string }) =>
  n.raw_name && n.raw_name !== n.label ? `${n.label} (${n.raw_name})` : n.label;
const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** The Relations & Gender Tracker (PySide6 `relations_diagram_dialog.py`): who is what to whom, by chapter. */
export function RelationsDiagramModal({ api, bookRef, onClose }: { api: Api; bookRef: string; onClose: () => void }) {
  /** The server keeps one Undo list for each open window. */
  const windowId = useMemo(() => `${Date.now()}-${Math.random()}`, []);
  const [graph, setGraph] = useState<RelationsGraph | null>(null);
  const [error, setError] = useState("");
  /** null: the last chapter, also when the book grows. */
  const [chapter, setChapter] = useState<number | null>(null);
  const [focus, setFocus] = useState<string | null>(null);
  const [showFormer, setShowFormer] = useState(false);
  const [showUnlisted, setShowUnlisted] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [history, setHistory] = useState<RelationsHistory | null>(null);
  const [earlierOpen, setEarlierOpen] = useState(false);
  const [hideOpen, setHideOpen] = useState(false);
  const [menu, setMenu] = useState<{ at: Point; items: MenuItem[] } | null>(null);
  const [dialog, setDialog] = useState<ReactNode>(null);
  const [notice, setNotice] = useState("");
  const canvas = useRef<RelationsCanvasHandle>(null);

  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(""), NOTICE_MS);
    return () => clearTimeout(timer);
  }, [notice]);

  // the newest request wins: the slider asks faster than a big book answers
  const asked = useRef(0);
  const loadedUnlisted = useRef(false);
  const load = useCallback(async (): Promise<RelationsGraph | null> => {
    const mine = (asked.current += 1);
    try {
      const next = await api.relationsGraph({
        folder: bookRef, window: windowId, chapter, show_unlisted: showUnlisted, show_former: showFormer,
      });
      if (mine !== asked.current) return null;
      loadedUnlisted.current = showUnlisted;
      setGraph(next);
      setError("");
      return next;
    } catch (e) {
      if (mine === asked.current) setError(errorText(e));
      return null;
    }
  }, [api, bookRef, windowId, chapter, showUnlisted, showFormer]);
  useEffect(() => void load(), [load]);

  // another program, or an extraction, changed a tracker file
  const stamp = graph?.stamp;
  const busy = dialog !== null || menu !== null || hideOpen;
  useEffect(() => {
    if (busy || stamp === undefined) return;
    const timer = setInterval(() => {
      api.relationsStamp(bookRef).then((r) => void (r.stamp !== stamp && load())).catch(() => undefined);
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [api, bookRef, stamp, busy, load]);

  const names = useMemo(() => new Map((graph?.names ?? []).map((n) => [n.id, n])), [graph]);
  const character = (id: string): Character => {
    const known = names.get(id) ?? graph?.known_names.find((n) => n.id === id);
    const raw_name = known?.raw_name || id;
    const label = known?.label || raw_name;
    return { id, raw_name, label, translated: label !== raw_name ? label : "" };
  };

  const selectedRaw = selected === null ? null : character(selected).raw_name;
  useEffect(() => {
    if (selectedRaw === null) return setHistory(null);
    let live = true;
    api.relationsHistory({ folder: bookRef, raw_name: selectedRaw, chapter })
      .then((h) => live && setHistory(h))
      .catch((e) => live && setNotice(errorText(e)));
    return () => {
      live = false;
    };
  }, [api, bookRef, selectedRaw, chapter, stamp]);

  /** The chapter a hand edit goes to by default: the slider's. */
  const editChapter = chapter ?? graph?.chapters?.[1] ?? null;
  const pickChapter = (value: number) => {
    if (!graph?.chapters || !Number.isFinite(value)) return;
    const [low, high] = graph.chapters;
    setChapter(value >= high ? null : Math.max(low, Math.round(value)));
  };

  const select = (id: string | null) => {
    if (id !== selected) setHistory(null);
    setSelected(id);
  };

  // ── edits ──
  /** The picture after the edit; null when it changed nothing. */
  const edit = async (body: RelationsEdit): Promise<RelationsGraph | null> => {
    try {
      const { changed } = await api.relationsEdit({ ...body, folder: bookRef, window: windowId });
      if (!changed) setNotice("Nothing changed.");
      const next = await load();
      return changed ? next : null;
    } catch (e) {
      setNotice(`Could not save: ${errorText(e)}`);
      return null;
    }
  };
  const undo = async () => {
    try {
      const { message } = await api.relationsUndo(bookRef, windowId);
      if (message) setNotice(message);
    } catch (e) {
      setNotice(errorText(e));
    }
    await load();
  };
  const closeDialog = () => setDialog(null);
  const ask = (title: string, intro: string, fields: Field[], note: string, onSave: (values: Record<string, string>) => void) =>
    setDialog(<EditDialog title={title} intro={intro} fields={fields} note={note} onSave={onSave} onClose={closeDialog} />);
  const confirm = (title: string, text: string, run: () => void) =>
    setDialog(
      <ConfirmModal
        open
        danger
        title={title}
        message={text}
        confirmLabel="Yes"
        cancelLabel="No"
        onCancel={closeDialog}
        onConfirm={() => {
          closeDialog();
          run();
        }}
      />,
    );

  const pickable = (id: string) => (graph?.known_names ?? []).filter((n) => n.id !== id);
  const nameField = (label: string, id: string): Field => ({
    name: "other", label, suggestions: pickable(id).map(withRaw), placeholder: "Pick a name, or type a new one",
  });
  /** The name picked in a dialog of `id`; one that is not listed is new. */
  const picked = (typed: string, id: string) => {
    const wanted = typed.toLowerCase();
    const known =
      pickable(id).find((n) => withRaw(n) === typed) ??
      pickable(id).find((n) => [withRaw(n), n.label, n.raw_name].some((s) => s.toLowerCase() === wanted));
    if (!known) return { raw: typed, translated: "", shown: typed };
    return { raw: known.raw_name, translated: known.label !== known.raw_name ? known.label : "", shown: known.label };
  };
  const about = (me: Character, other?: Character) => ({
    raw_name: me.raw_name,
    translated: me.translated,
    ...(other && { other: other.raw_name, other_translated: other.translated }),
  });

  const addRelation = (id: string) => {
    const me = character(id);
    ask("Add relation", `New relation for ${me.label}`, [
      nameField("Other character:", id),
      { name: "label", label: `What they are to ${me.label}:`, placeholder: "e.g. Older Brother" },
      { name: "reverse", label: `What ${me.label} is to them:`, placeholder: "e.g. Younger Sister" },
      { name: "chapter", label: "From chapter:", kind: "number", value: String(editChapter ?? 1) },
    ], "Fill one or both labels.", async (v) => {
      const other = picked(v.other, id);
      if (!other.raw || !(v.label || v.reverse)) return setNotice("Nothing added: pick a name and write at least one label.");
      const next = await edit({
        op: "add_relation", what: `add relation ${me.label} – ${other.shown}`, ...about(me),
        other: other.raw, other_translated: other.translated, label: v.label, reverse: v.reverse, chapter: Number(v.chapter),
      });
      if (!showUnlisted && next?.names.some((n) => n.raw_name === other.raw && n.listed === false)) {
        setNotice(`${other.shown} is not in the glossary: turn on “Show unlisted names” to see it.`);
      }
    });
  };
  const editRelation = async (a: string, b: string) => {
    const [na, nb] = [character(a), character(b)];
    let old: { ab: string; ba: string };
    try {
      old = await api.relationsLabels({ folder: bookRef, a: na.raw_name, b: nb.raw_name, chapter });
    } catch (e) {
      return setNotice(errorText(e));
    }
    ask("Edit relation", `${na.label} and ${nb.label}`, [
      { name: "ab", label: `What ${nb.label} is to ${na.label}:`, value: old.ab },
      { name: "ba", label: `What ${na.label} is to ${nb.label}:`, value: old.ba },
      { name: "chapter", label: "Chapter (for a new side):", kind: "number", value: String(editChapter ?? 1) },
    ], "A changed label also replaces the AI's wording in later extractions. Clear a box to delete that side.", (v) => {
      if (v.ab === old.ab && v.ba === old.ba) return;
      const save = () => void edit({
        op: "edit_relation", what: `edit relation ${na.label} – ${nb.label}`, ...about(na, nb), chapter: Number(v.chapter),
        ...(v.ab !== old.ab && { label: v.ab, old_label: old.ab }),
        ...(v.ba !== old.ba && { reverse: v.ba, old_reverse: old.ba }),
      });
      const cleared = [
        old.ab && !v.ab ? `what ${nb.label} is to ${na.label}` : "",
        old.ba && !v.ba ? `what ${na.label} is to ${nb.label}` : "",
      ].filter(Boolean);
      if (!cleared.length) return save();
      confirm("Delete relation side", `Delete ${cleared.join(" and ")}?\n\nLater extractions will not add that label back.`, save);
    });
  };
  const deleteRelation = (a: string, b: string) => {
    const [na, nb] = [character(a), character(b)];
    confirm(
      "Delete relation",
      `Delete the relation between ${na.label} and ${nb.label}?\n\nBoth directions and their history are deleted, and later extractions will not add it back.`,
      () => void edit({ op: "delete_relation", what: `delete relation ${na.label} – ${nb.label}`, ...about(na, nb) }),
    );
  };
  const sameCharacterAs = (id: string) => {
    const me = character(id);
    ask("Same character", `${me.label} is another name of…`, [nameField("Main name:", id)],
      `${me.label} becomes another name of the name picked here (the main name). Interactive Images makes one profile and one reference sheet for them.`,
      (v) => {
        const main = picked(v.other, id);
        if (!main.raw) return setNotice("Nothing linked: pick the main name.");
        void edit({
          op: "same_character", what: `same character: ${me.label} → ${main.shown}`,
          raw_name: main.raw, translated: main.translated, other: me.raw_name, other_translated: me.translated, linked: true,
        });
      });
  };
  const linkNames = (main: string, alias: string, linked: boolean) => {
    const [nm, na] = [character(main), character(alias)];
    void edit({
      op: "same_character", what: `${linked ? "same character" : "not the same character"}: ${na.label} – ${nm.label}`,
      ...about(nm, na), linked,
    });
  };
  const renameLabel = (id: string, target: string, label: string) => {
    const [me, other] = [character(id), character(target)];
    ask("Edit relation label", `What ${other.label} is to ${me.label}`, [{ name: "label", label: "Label:", value: label }],
      "Every record of this label becomes the new one, also in later extractions. Clear it to delete the label.", (v) => {
        if (v.label === label) return;
        const save = () => void edit({
          op: "rename_label", what: `rename ${label} → ${v.label || "(deleted)"}`, ...about(me, other), label: v.label, old_label: label,
        });
        if (v.label) return save();
        confirm("Delete label", `Delete “${label}” (what ${other.label} is to ${me.label})?\n\nLater extractions will not add it back.`, save);
      });
  };
  const deleteEntry = (id: string, target: string, entry: HistoryEntry) => {
    const [me, other] = [character(id), character(target)];
    const { label, from_chapter: from, to_chapter: to, chapter_file } = entry;
    const span = from === to ? `chapter ${from}` : `chapters ${from}–${to}`;
    confirm(
      "Delete history entry",
      `Delete “${label}” (${span}) from what ${other.label} is to ${me.label}?\n\nRe-extracting those chapters will not add it back.`,
      () => void edit({
        op: "delete_entry", what: `delete ${label} (${span})`, ...about(me, other), label, from_chapter: from, to_chapter: to, chapter_file,
      }),
    );
  };
  const deleteDescription = (id: string, { chapter_num: at, chapter_file }: Omit<TrackedDescription, "text">) => {
    const me = character(id);
    confirm(
      "Delete description",
      `Delete the description of ${me.label} written at chapter ${at}?\n\nRe-extracting that chapter will not add it back.`,
      () => void edit({
        op: "delete_description", what: `delete description of ${me.label} (Ch. ${at})`, ...about(me), chapter: at, chapter_file,
      }),
    );
  };
  /** What the side panel shows of a name, also of one that is not selected. */
  const historyOf = async (id: string) =>
    id === selected && history
      ? history
      : api.relationsHistory({ folder: bookRef, raw_name: character(id).raw_name, chapter }).catch(() => null);
  const editDescription = async (id: string, at?: TrackedDescription) => {
    const me = character(id);
    const known = await historyOf(id);
    const number = at?.chapter_num ?? editChapter;
    const current = known?.descriptions.filter((d) => d.chapter_num === number).pop()?.text ?? "";
    ask("Edit description", `Description of ${me.label}`, [
      { name: "chapter", label: "Chapter:", kind: "number", value: String(number ?? 1), disabled: at !== undefined },
      { name: "text", label: "Description:", kind: "area", value: current },
    ], "A description written here is kept when that chapter is extracted again. Clear it to delete it.", (v) => {
      const text = v.text.replace(/\s+/g, " ");
      const target = { chapter_num: Number(v.chapter), chapter_file: at?.chapter_file };
      if (!text) return current ? deleteDescription(id, target) : undefined;
      void edit({
        op: "set_description", what: `description of ${me.label} (Ch. ${target.chapter_num})`, ...about(me), text,
        chapter: target.chapter_num, chapter_file: target.chapter_file,
      });
    });
  };
  const setGender = async (id: string) => {
    const me = character(id);
    const known = await historyOf(id);
    const genders = [
      { value: "male", label: "Male" }, { value: "female", label: "Female" }, { value: "auto", label: "Unknown / automatic" },
    ];
    const scopes = [{ value: "all", label: "All chapters" }];
    if (editChapter !== null) scopes.unshift({ value: "chapter", label: `Chapter ${editChapter} only` });
    ask("Set gender", `Gender of ${me.label}`, [
      { name: "gender", label: "Gender:", options: genders, value: genders.find((g) => g.value === known?.gender.current)?.value ?? "auto" },
      { name: "scope", label: "For:", options: scopes, value: known?.gender.source === "decision" ? "all" : scopes[0].value },
    ], known?.gender_text ? `Now: ${known.gender_text}.` : "No gender known yet.", (v) => {
      const at = v.scope === "chapter" ? editChapter : null;
      const save = () => void edit({
        op: "set_gender", what: `gender of ${me.label} (${at === null ? "all chapters" : `Ch. ${at}`})`, ...about(me), gender: v.gender, chapter: at,
      });
      if (v.gender !== "auto" || at === null) return save();
      confirm("Clear gender", `Delete the gender recorded for ${me.label} at chapter ${at}?`, save);
    });
  };
  const removeCharacter = (id: string) => {
    const me = character(id);
    confirm(
      "Remove from tracker",
      `Remove ${me.label} from the relations tracker?\n\nIts entry and every relation that points at it are deleted, and later extractions will not add the name again.`,
      () => {
        if (selected === id) select(null);
        void edit({ op: "remove_character", what: `remove ${me.label}`, ...about(me) });
      },
    );
  };
  const hidden = graph?.view.hidden ?? [];
  const setHidden = (ids: string[]) => {
    if (selected !== null && ids.includes(selected)) select(null);
    void edit({ op: "set_view", what: ids.length ? `hide ${ids.length} name(s)` : "show all names", hidden: ids });
  };
  const hide = (id: string) => {
    if (!hidden.includes(id)) setHidden([...hidden, id]);
  };
  const showPart = (part: "relations" | "gender", on: boolean) =>
    void edit({ op: "set_view", what: `${on ? "show" : "hide"} ${part}`, [`show_${part}`]: on });

  const nodeMenu = (id: string, at: Point) => setMenu({
    at,
    items: [
      { text: "Add relation…", run: () => addRelation(id) },
      { text: "Same character as…", run: () => sameCharacterAs(id) },
      { text: "Edit description…", run: () => void editDescription(id) },
      { text: "Set gender…", run: () => void setGender(id) },
      null,
      { text: "Hide from view", run: () => hide(id) },
      null,
      { text: "Remove from tracker…", run: () => removeCharacter(id) },
    ],
  });
  const edgeMenu = ({ a, b, main }: RelationsEdge, at: Point) => {
    const mark = (own: string, other: string) => ({
      text: `Mark as same character (main name: ${character(own).label})`,
      run: () => linkNames(own, other, true),
    });
    setMenu({
      at,
      items: [
        { text: "Edit relation…", run: () => void editRelation(a, b) },
        { text: "Delete relation", run: () => deleteRelation(a, b) },
        null,
        ...(main === null
          ? [mark(a, b), mark(b, a)]
          : [{ text: "Not the same character", run: () => linkNames(main, main === a ? b : a, false) }]),
      ],
    });
  };

  // ── keys: Ctrl+Z takes back the last edit, Escape closes ──
  const onKey = useRef<(e: KeyboardEvent) => void>(() => undefined);
  onKey.current = (e) => {
    if (busy) return;
    const typing = e.target instanceof HTMLInputElement && e.target.type === "number";
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z" && !typing) {
      e.preventDefault();
      if (graph?.undo) void undo();
    } else if (e.key === "Escape") {
      onClose();
    }
  };
  useEffect(() => {
    const listener = (e: KeyboardEvent) => onKey.current(e);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  const hideNames = [...names.values()].map((n) => ({ id: n.id, text: withRaw(n) }));
  hideNames.push(...hidden.filter((id) => !names.has(id)).map((id) => ({ id, text: id })));
  const manyEdges = (graph?.arrange.edges.length ?? 0) > MAX_LABELLED_EDGES;
  const status = graph && [
    `${graph.nodes.length} characters, ${graph.edges.length} relations`
      + (hidden.length ? `, ${hidden.length} hidden` : "")
      + (manyEdges ? ` (labels shown for the Focus character only above ${MAX_LABELLED_EDGES})` : ""),
    "amber = changed", "dashed = same character", "click a name to show only its relations", "right-click to edit",
    "scroll to zoom, drag to pan",
  ].join(" · ");

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-3 backdrop-blur-sm"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Relations & Gender Tracker"
        className="flex h-[92vh] w-[96vw] max-w-[1500px] flex-col overflow-hidden rounded-[14px] border border-hairline-strong bg-canvas shadow-[var(--shadow-lg)]"
      >
        <header className="flex items-center justify-between border-b border-hairline bg-card px-5 py-3">
          <div className="flex items-center gap-2">
            <Network size={16} className="text-accent" />
            <h2 className="text-[15.5px] font-semibold tracking-[-0.015em] text-fg">Relations &amp; Gender Tracker</h2>
          </div>
          <button type="button" aria-label="Close" onClick={onClose} className="rounded-[6px] p-1.5 text-muted hover:bg-card-hover hover:text-fg">
            <X size={16} />
          </button>
        </header>

        {error && <p className="m-auto max-w-lg p-6 text-center text-[13px] text-danger">{error}</p>}
        {!error && !graph && <p className="m-auto text-[13px] text-muted">Loading the tracker…</p>}
        {!error && graph && !graph.found && (
          <p className="m-auto max-w-lg whitespace-pre-line p-6 text-center text-[13.5px] text-muted">{graph.message}</p>
        )}
        {!error && graph?.found && (
          <>
            <div className="space-y-2 border-b border-hairline bg-card px-5 py-2.5 text-[12.5px] text-fg">
              <div className="flex flex-wrap items-center gap-3">
                <span>{graph.chapters ? "Up to chapter" : "All chapters"}</span>
                {graph.chapters && (
                  <>
                    <input
                      key={editChapter}
                      type="number"
                      aria-label="Up to chapter"
                      title="Show only what was known up to this chapter (type a number or use the slider)"
                      defaultValue={editChapter ?? undefined}
                      min={graph.chapters[0]}
                      max={graph.chapters[1]}
                      className={`${fieldClass} w-24`}
                      onBlur={(e) => pickChapter(e.target.valueAsNumber)}
                      onKeyDown={(e) => e.key === "Enter" && pickChapter(e.currentTarget.valueAsNumber)}
                    />
                    <input
                      type="range"
                      aria-label="Chapter slider"
                      title="Show only what was known up to this chapter"
                      min={graph.chapters[0]}
                      max={graph.chapters[1]}
                      value={editChapter ?? 0}
                      className="min-w-[220px] flex-1 accent-[var(--accent)]"
                      onChange={(e) => pickChapter(Number(e.target.value))}
                    />
                  </>
                )}
                <span className="flex items-center gap-2" title="Type to search; pick a character to rebuild the diagram round them.">
                  Focus:
                  <SelectDropdown
                    label="Focus"
                    className="w-[240px]"
                    value={focus ?? ""}
                    onChange={(id) => setFocus(id || null)}
                    options={[{ value: "", label: "All characters" }, ...graph.names.map((n) => ({ value: n.id, label: withRaw(n) }))]}
                  />
                </span>
                <button
                  type="button"
                  className={`${buttonClass} flex items-center gap-1.5`}
                  disabled={!graph.undo}
                  title={graph.undo ? `Undo: ${graph.undo} (Ctrl+Z)` : "Nothing to undo"}
                  onClick={() => void undo()}
                >
                  <Undo2 size={13} /> Undo
                </button>
              </div>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
                <Check label="Show former relations" tip="Add earlier labels in brackets, e.g. Enemy [Best Friend]"
                  checked={showFormer} onChange={setShowFormer} />
                <Check label="Show unlisted names" tip="Also show names that are not (or no longer) in the glossary"
                  checked={showUnlisted} onChange={setShowUnlisted} />
                <Check label="Relations" tip="Draw the relation lines and labels and list the relation history"
                  checked={graph.view.show_relations} onChange={(on) => showPart("relations", on)} />
                <Check label="Gender" checked={graph.view.show_gender} onChange={(on) => showPart("gender", on)}
                  tip="Tint names by gender at the slider's chapter, show the gender history and the names tracked for gender only" />
                <HideNames names={hideNames} hidden={hidden} open={hideOpen} onOpen={setHideOpen} onChange={setHidden} />
                <span role="status" className="ml-auto text-warn">{notice}</span>
              </div>
            </div>

            <div className="flex min-h-0 flex-1">
              <div className="min-w-0 flex-1">
                <RelationsCanvas
                  ref={canvas}
                  api={api}
                  graph={graph}
                  unlisted={loadedUnlisted.current}
                  focus={focus}
                  selected={selected}
                  onSelect={select}
                  onNodeMenu={nodeMenu}
                  onEdgeMenu={edgeMenu}
                  onEdgeOpen={(e) => void editRelation(e.a, e.b)}
                  onError={(e) => setNotice(errorText(e))}
                />
              </div>
              <aside className="w-[340px] shrink-0 overflow-y-auto border-l border-hairline bg-card p-4 text-[12.5px] leading-relaxed text-fg">
                <h3 className="mb-2 text-[13.5px] font-semibold text-accent">
                  {selected === null ? "Click a character to see their relation history." : withRaw(character(selected))}
                </h3>
                {selected !== null && history && (
                  <RelationsPanel
                    id={selected}
                    history={history}
                    view={graph.view}
                    chapter={chapter}
                    knownNames={names}
                    earlierOpen={earlierOpen}
                    onToggleEarlier={() => setEarlierOpen(!earlierOpen)}
                    labelOf={(id) => character(id).label}
                    onSelect={(id) => {
                      select(id);
                      canvas.current?.jumpTo(id);
                    }}
                    actions={{
                      addRelation, hide, removeCharacter, deleteDescription, deleteRelation, renameLabel, deleteEntry,
                      editDescription: (id, at) => void editDescription(id, at),
                      setGender: (id) => void setGender(id),
                      editRelation: (a, b) => void editRelation(a, b),
                    }}
                  />
                )}
              </aside>
            </div>
            <footer className="border-t border-hairline bg-card px-5 py-2 text-[11.5px] text-muted">{status}</footer>
          </>
        )}
      </div>
      {menu && <ContextMenu {...menu} onClose={() => setMenu(null)} />}
      {dialog}
    </div>
  );
}
