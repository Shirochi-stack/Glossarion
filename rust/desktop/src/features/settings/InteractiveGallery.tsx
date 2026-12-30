import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Trash2, X } from "lucide-react";
import { Modal } from "../../components/Modal";
import { SelectDropdown } from "../../components/controls";
import type { Api, InteractiveGallery, InteractiveGalleryItem } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";
import { HalgakosLoading } from "../progress/UpdateEpubTab";
import { SAVE_IMAGE_LABEL, savePicture, type SaveResult } from "./InteractivePictureViewer";

/**
 * The Interactive Images gallery (PySide6 InteractiveImagesGalleryDialog): the book's chapter pictures, and under the
 * Chapter filter's "Reference sheets" the characters' pictures (each card's, in card order). The Character filter
 * applies to both; a sheet tile reads "<character> (<sheet label>)". The ticked pictures are fixed, regenerated or
 * deleted together: chapter pictures with their figures, sheets off their card
 * (◀ Previous on each card brings them back). A click opens the shared picture viewer on the shown list.
 * With `versionsOf` (a card's 🖼 View versions) it lists that character's art versions instead, each picture of each
 * version, the current one marked ✔, and ✔ Use this version on the others.
 */

/** PySide6 GALLERY_SHEETS_LABEL (verbatim; the server sends it too). */
export const GALLERY_SHEETS_LABEL = "Reference sheets";

/** PySide6 core.picture_delete_confirmation (verbatim): the one question before pictures are deleted. */
export function pictureDeleteConfirmation(pictures: Array<[string, string]>): string {
  if (pictures.length === 1) {
    const [name, label] = pictures[0];
    return `Delete ${name}'s picture "${label}"?\n◀ Previous on ${name}'s card brings it back.`;
  }
  return `Delete ${pictures.length} character pictures?\n◀ Previous on each character's card brings them back.`;
}

/** PySide6 gallery_delete_confirmation (verbatim; the server sends it too): the question before chapter pictures go. */
export function galleryDeleteConfirmation(count: number): string {
  return `Delete ${count} image(s)?\nThe image files are deleted and their figures are removed from the chapter files (the text stays as it is).`;
}

/** PySide6 core USE_VERSION_LABEL (verbatim). */
export const GALLERY_USE_VERSION_LABEL = "✔ Use this version";
/** PySide6 core GALLERY_VERSIONS_PREFIX: the Chapter filter key of one character's versions. */
export const GALLERY_VERSIONS_PREFIX = "__versions__|";

const fold = (s: string) => s.split(/\s+/).filter(Boolean).join(" ").toLowerCase();

/**
 * PySide6 gallery_filter: the pictures with `character` in them ('' = any) in chapter `chapterKey`; '' = every
 * chapter picture, `sheetsKey` = only the characters' pictures (no other choice lists them).
 */
export function galleryFilter(items: InteractiveGalleryItem[], character: string, chapterKey: string, sheetsKey: string): InteractiveGalleryItem[] {
  const wanted = fold(character);
  // a character's versions show only under their own key
  if (chapterKey.startsWith(GALLERY_VERSIONS_PREFIX)) return items.filter((item) => item.kind === "version" && item.key === chapterKey);
  return items.filter((item) => item.kind !== "version" && (item.kind === "sheet") === (chapterKey === sheetsKey)
    && (!chapterKey || item.key === chapterKey)
    && (!wanted || item.characters.some((n) => fold(n) === wanted)));
}

/** "n of m images" (the listed sheets count too). */
export function galleryCountText(shown: number, total: number): string {
  return `${shown} of ${total} image${total === 1 ? "" : "s"}`;
}

const BTN =
  "flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2.5 py-1 text-[12px] font-medium whitespace-nowrap text-fg hover:bg-card-hover disabled:opacity-40";

export const FIX_SELECTED_LABEL = "🛠 Fix selected";
export const REGENERATE_SELECTED_LABEL = "🔄 Regenerate selected";
/** The question before several pictures are drawn again. */
export function regenerateSelectedQuestion(count: number): string {
  return `Regenerate ${count} images?\nEach one is a new request to the image model; the old pictures are kept as versions.`;
}

/** The ticked pictures the image model can redraw: chapter pictures that are not GIFs. */
export function redrawable(items: InteractiveGalleryItem[]): InteractiveGalleryItem[] {
  return items.filter((i) => i.kind === "image" && !i.file.toLowerCase().endsWith(".gif"));
}

/** The least height of a row of pictures, in px (a row grows until it fills the width). */
const ROW_HEIGHT = 210;
/** The pictures' reduced copies: sharp at the tile's size on a 2x screen. */
export const TILE_THUMB = 480;
/** How often the list is read again while a job runs, and the least time between two readings. */
const RELOAD_MS = 2000;
const RELOAD_GAP_MS = 400;

/** What the gallery shows of the job that works on its pictures. */
export interface GalleryJob {
  text: string;
  stopping: boolean;
  /** Each picture being drawn, with its stamp from before: it is working until the stamp changes. */
  files: Record<string, string>;
  onStop: () => void;
}

/** A tile's shape: the picture's own, kept between a tall strip and a wide banner. */
export function tileRatio(item: InteractiveGalleryItem): number {
  const r = item.width && item.height ? item.width / item.height : 0.75;
  return Math.min(2.4, Math.max(0.45, r));
}

const GalleryTile = memo(function GalleryTile({ item, src, selected, working, tickable, useLabel, useVersionDisabled, onOpen, onSelect, onMenu, onUseVersion }: {
  item: InteractiveGalleryItem; src: string; selected: boolean; working: boolean; tickable: boolean; useLabel: string; useVersionDisabled: boolean;
  onOpen: (id: string) => void;
  onSelect: (id: string, on: boolean) => void;
  onMenu: (item: InteractiveGalleryItem, x: number, y: number) => void;
  onUseVersion?: (item: InteractiveGalleryItem) => void;
}) {
  const ratio = tileRatio(item);
  return (
    <div data-testid={`gallery-tile-${item.id}`} data-stamp={item.stamp ?? ""} style={{ flex: `${ratio} 1 ${Math.round(ratio * ROW_HEIGHT)}px` }}
      onContextMenu={(e) => { e.preventDefault(); onMenu(item, e.clientX, e.clientY); }}>
      <div className={`relative overflow-hidden rounded-[7px] bg-card ${selected ? "ring-2 ring-accent" : ""}`} style={{ aspectRatio: `${ratio}` }}>
        <img key={src} src={src} alt={item.caption} title={item.caption} loading="lazy" decoding="async"
          className="h-full w-full cursor-pointer object-cover" onClick={() => onOpen(item.id)} />
        {working && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-black/45" data-testid={`gallery-working-${item.id}`}>
            <span className="h-6 w-6 animate-spin rounded-full border-2 border-white border-t-transparent" aria-hidden />
          </div>
        )}
      </div>
      <div className="mt-1 flex items-center gap-1.5 px-0.5">
        {tickable && (
          <input type="checkbox" className="accent-[var(--accent)]" aria-label={`Select ${item.caption}`} checked={selected}
            onChange={(e) => onSelect(item.id, e.target.checked)} />
        )}
        <span className="w-0 flex-1 truncate text-[11.5px] text-fg" title={item.made ? `${item.caption}\n${item.made}` : item.caption}>
          {item.caption}
        </span>
        {(item.picture_versions ?? 1) > 1 && (
          <span className="text-[11px] text-muted tabular-nums" data-testid={`gallery-version-${item.id}`} title="The version shown, of all the versions kept">
            {`v${(item.picture_version ?? 0) + 1} / ${item.picture_versions}`}
          </span>
        )}
      </div>
      {item.kind === "version" && !item.current && onUseVersion && (
        <button type="button" className={`${BTN} mt-1 w-full justify-center px-1.5 py-0.5 text-[11.5px]`} disabled={useVersionDisabled}
          title={`Make v${(item.version ?? 0) + 1} the card's art (no version is removed)`}
          data-testid={`use-version-${item.id}`} onClick={() => onUseVersion(item)}>
          {useLabel}
        </button>
      )}
    </div>
  );
});

export function InteractiveGalleryModal({ api, bookRef, refresh, onItems, onOpen, onDelete, onRename, onClose, versionsOf = "", onUseVersion,
  busy = false, job = null, notice = "", onFix, onRegenerate }: {
  api: Api;
  bookRef: string;
  /** View versions: the character whose art versions are listed ('' = the whole gallery). */
  versionsOf?: string;
  /** ✔ Use this version on a version's tile. */
  onUseVersion?: (item: InteractiveGalleryItem) => void;
  /** A job runs: nothing else can be started. */
  busy?: boolean;
  /** The job redrawing pictures: "3 of 8 done" and Stop. */
  job?: GalleryJob | null;
  /** What went wrong, or how the last job ended. */
  notice?: string;
  /** Changes whenever the references change (a card edit, a finished job): the list is read again. */
  refresh: unknown;
  /** The list was read again (an open viewer takes the new pictures from it). */
  onItems?: (items: InteractiveGalleryItem[]) => void;
  /** Open the viewer on the shown list at `index`. */
  onOpen: (items: InteractiveGalleryItem[], index: number) => void;
  /** Delete selected: asks first, then deletes. */
  onDelete: (items: InteractiveGalleryItem[]) => void;
  /** 🛠 Fix selected… / 🔄 Regenerate selected, on chapter pictures. */
  onFix?: (items: InteractiveGalleryItem[]) => void;
  onRegenerate?: (items: InteractiveGalleryItem[]) => void;
  /** A sheet tile's Rename sheet… */
  onRename: (item: InteractiveGalleryItem) => void;
  onClose: () => void;
}) {
  const [gallery, setGallery] = useState<InteractiveGallery | null>(null);
  const [error, setError] = useState("");
  const [chapter, setChapter] = useState("");
  const [character, setCharacter] = useState("");
  const [selected, setSelected] = useState<Set<string>>(() => new Set());
  const [menu, setMenu] = useState<{ item: InteractiveGalleryItem; x: number; y: number } | null>(null);
  const [saved, setSaved] = useState<SaveResult>(null);
  const itemsRef = useRef(onItems);
  itemsRef.current = onItems;
  // one reading at a time, the last asked for wins, and an unchanged list changes nothing on screen
  const seen = useRef("");
  const reading = useRef({ id: 0, busy: false, again: false, at: 0 });
  const load = useCallback(() => {
    const r = reading.current;
    if (r.busy) { r.again = true; return; }
    const id = r.id;
    r.busy = true;
    r.again = false;
    r.at = Date.now();
    (versionsOf ? api.interactiveGallery(bookRef, versionsOf) : api.interactiveGallery(bookRef))
      .then((g) => {
        if (id !== reading.current.id) return;
        setError("");
        const text = JSON.stringify(g);
        if (text === seen.current) return;
        const first = !seen.current;
        seen.current = text;
        setGallery((old) => {
          const known = new Map((old?.items ?? []).map((i) => [i.id, i]));
          return { ...g, items: g.items.map((i) => { const k = known.get(i.id); return k && JSON.stringify(k) === JSON.stringify(i) ? k : i; }) };
        });
        if (first && versionsOf) setChapter(g.versions_key ?? `${GALLERY_VERSIONS_PREFIX}${versionsOf}`);
        itemsRef.current?.(g.items);
      })
      .catch((e) => { if (id === reading.current.id) setError(e instanceof Error ? e.message : String(e)); })
      .finally(() => {
        if (id !== reading.current.id) return;
        reading.current.busy = false;
        if (reading.current.again) load();
      });
  }, [api, bookRef, versionsOf]);
  // another book (or closed): an answer still on its way is dropped
  useEffect(() => {
    reading.current = { id: reading.current.id + 1, busy: false, again: false, at: 0 };
    seen.current = "";
    return () => { reading.current = { ...reading.current, id: reading.current.id + 1, busy: false }; };
  }, [load]);
  useEffect(load, [load, refresh]);
  // any job may write this book's pictures, also one started before the gallery was opened or in another place:
  // the list is read when that job moves, every RELOAD_MS while it runs, and when the window gets the focus back
  const running = useWorkspace((s) => s.currentJob);
  const step = running ? `${running.id}|${running.state}|${running.progress?.completed ?? 0}|${running.progress?.failed ?? 0}` : "";
  const active = !!running || !!job;
  const moved = `${step}#${job?.text ?? ""}`;
  const lastMove = useRef(moved);
  useEffect(() => {
    if (lastMove.current === moved) return;
    lastMove.current = moved;
    const wait = Math.max(0, RELOAD_GAP_MS - (Date.now() - reading.current.at));
    const timer = setTimeout(load, wait);
    return () => clearTimeout(timer);
  }, [load, moved]);
  useEffect(() => {
    if (!active) return;
    const timer = setInterval(load, RELOAD_MS);
    return () => clearInterval(timer);
  }, [load, active]);
  useEffect(() => {
    window.addEventListener("focus", load);
    return () => window.removeEventListener("focus", load);
  }, [load]);
  const shown = useMemo(() => gallery ? galleryFilter(gallery.items, character, chapter, gallery.sheets_key) : [], [gallery, character, chapter]);
  // a selection hidden by the filters, or gone from the list, is dropped
  useEffect(() => {
    setSelected((s) => {
      const ids = new Set(shown.map((i) => i.id));
      const kept = [...s].filter((id) => ids.has(id));
      return kept.length === s.size ? s : new Set(kept);
    });
  }, [shown]);
  const sheetsKey = gallery?.sheets_key ?? "";
  const chapterOptions = versionsOf
    ? (gallery?.chapters ?? []).map((c) => ({ value: c.key, label: c.label }))
    : [
      { value: "", label: "All chapters" },
      ...(gallery?.chapters ?? []).map((c) => ({ value: c.key, label: c.label })),
      { value: sheetsKey, label: gallery?.sheets_label ?? GALLERY_SHEETS_LABEL },
    ];
  const characterOptions = [{ value: "", label: "All characters" }, ...(gallery?.characters ?? []).map((n) => ({ value: n, label: n }))];
  const picked = shown.filter((i) => selected.has(i.id));
  const redraw = redrawable(picked);
  const leftOut = picked.length - redraw.length;
  const pic = (item: InteractiveGalleryItem, thumb = TILE_THUMB) => (item.kind === "version"
    ? api.interactiveVersionPictureUrl(bookRef, versionsOf || item.characters[0], item.file, item.stamp ?? "", thumb)
    : api.interactivePictureUrl(bookRef, item.file, false, item.stamp ?? "", thumb));
  const useLabel = gallery?.use_version_label ?? GALLERY_USE_VERSION_LABEL;
  const versionCount = versionsOf && gallery ? (gallery.version_count ?? 1) : 0;
  const latest = useRef({ shown, onOpen, onUseVersion });
  latest.current = { shown, onOpen, onUseVersion };
  const openTile = useCallback((id: string) => {
    const l = latest.current;
    l.onOpen(l.shown, Math.max(0, l.shown.findIndex((s) => s.id === id)));
  }, []);
  const selectTile = useCallback((id: string, on: boolean) => setSelected((s) => {
    const n = new Set(s);
    if (on) n.add(id); else n.delete(id);
    return n;
  }), []);
  const openMenu = useCallback((item: InteractiveGalleryItem, x: number, y: number) => setMenu({ item, x, y }), []);
  const pickVersion = useCallback((item: InteractiveGalleryItem) => latest.current.onUseVersion?.(item), []);
  const all = shown.length > 0 && picked.length === shown.length;
  const jobTip = busy ? "A job is running" : redraw.length ? "" : "Tick chapter pictures first (reference sheets and GIFs are left out)";
  return (
    <Modal onClose={onClose} label="Gallery" maxWidth={1240} maxHeight={1100}
      // the whole height for a full gallery, else as high as its rows (of the overlay: 100vh is wrong under the GUI scale's zoom)
      className={`max-h-full! ${!gallery || shown.length > 8 ? "h-[min(1100px,100%)]! " : ""}rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-4 shadow-[var(--shadow)]`}>
      <div className="flex items-center gap-2">
        <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">Gallery</h3>
        <span className="flex-1 text-[12px] text-muted" data-testid="gallery-count">
          {gallery ? galleryCountText(shown.length, gallery.items.length) : ""}
        </span>
        {versionCount > 0 && (
          <span className="text-[12px] text-muted" data-testid="gallery-versions">
            {`${versionCount} version${versionCount === 1 ? "" : "s"} · v${(gallery?.version_index ?? 0) + 1} is the card's art`}
          </span>
        )}
        <button type="button" className={BTN} aria-label="Close the gallery" onClick={onClose}><X size={13} /></button>
      </div>
      <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
        <SelectDropdown label="Chapter" value={chapter} onChange={setChapter} options={chapterOptions} className="w-44" />
        {!versionsOf && (
          <SelectDropdown label="Character" value={character} onChange={setCharacter} options={characterOptions} className="w-44" />
        )}
        {!versionsOf && (
          <>
            <span className="flex-1" />
            <button type="button" className={BTN} disabled={shown.length === 0} title={all ? "Untick every picture" : "Tick every picture shown"}
              onClick={() => setSelected(all ? new Set() : new Set(shown.map((i) => i.id)))}>
              {all ? "Select none" : "Select all"}
            </button>
            {onFix && (
              <button type="button" className={BTN} disabled={busy || redraw.length === 0} title={jobTip || "Send the ticked pictures back to the image model with one fix text, several at once"}
                onClick={() => onFix(redraw)}>
                {redraw.length ? `${FIX_SELECTED_LABEL} (${redraw.length})…` : `${FIX_SELECTED_LABEL}…`}
              </button>
            )}
            {onRegenerate && (
              <button type="button" className={BTN} disabled={busy || redraw.length === 0} title={jobTip || "Draw the ticked pictures again from their own prompts, several at once; the old ones are kept as versions"}
                onClick={() => onRegenerate(redraw)}>
                {redraw.length ? `${REGENERATE_SELECTED_LABEL} (${redraw.length})` : REGENERATE_SELECTED_LABEL}
              </button>
            )}
            <button type="button" className={`${BTN} ${picked.length ? "text-danger" : ""}`} disabled={picked.length === 0 || (busy && picked.some((i) => i.kind === "image"))}
              title={picked.length ? "Delete the ticked pictures (asks first)" : "Tick pictures to delete them"}
              onClick={() => onDelete(picked)}>
              <Trash2 size={12} /> Delete selected
            </button>
          </>
        )}
      </div>
      {leftOut > 0 && (
        <p className="mt-1.5 text-[11.5px] text-muted" data-testid="gallery-left-out">
          {`${leftOut} of the ${picked.length} ticked ${leftOut === 1 ? "is" : "are"} left out of Fix and Regenerate (reference sheets and GIFs).`}
        </p>
      )}
      {job && (
        <div className="mt-2 flex items-center gap-2 text-[12px] font-medium text-accent" role="status" data-testid="gallery-job">
          <span className="h-3 w-3 animate-spin rounded-full border-2 border-current border-t-transparent" aria-hidden />
          <span>{job.text}</span>
          <button type="button" className={BTN} disabled={job.stopping} onClick={job.onStop}>⏹ Stop</button>
        </div>
      )}
      {(error || notice) && <p className="mt-1.5 text-[12px] whitespace-pre-line text-danger" role="alert" data-testid="gallery-notice">{error || notice}</p>}
      {saved && <p className={`mt-1.5 truncate text-[12px] ${saved.ok ? "text-muted" : "text-danger"}`} title={saved.text} role={saved.ok ? "status" : "alert"} data-testid="gallery-saved">{saved.text}</p>}
      <div className="mt-2.5 min-h-0 flex-1 overflow-y-auto pr-1" data-testid="gallery-tiles">
        {!gallery && !error && <HalgakosLoading text="Loading pictures…" />}
        {gallery && shown.length === 0 && <p className="text-[12.5px] text-muted">No pictures here.</p>}
        {/* rows of one height, each picture in its own shape */}
        <div className="flex flex-wrap gap-x-2 gap-y-2.5 p-0.5">
          {shown.map((item) => (
            <GalleryTile key={item.id} item={item} src={pic(item)} selected={selected.has(item.id)} tickable={!versionsOf && item.kind !== "version"}
              working={!!job && job.files[item.file] !== undefined && item.kind === "image" && job.files[item.file] === (item.stamp ?? "")}
              useLabel={useLabel} useVersionDisabled={busy} onOpen={openTile} onSelect={selectTile} onMenu={openMenu}
              onUseVersion={onUseVersion && pickVersion} />
          ))}
          <span className="h-0" style={{ flex: "1000 1 0px" }} aria-hidden />
        </div>
      </div>
      {menu && (
        <div className="fixed inset-0 z-40" onMouseDown={() => setMenu(null)}>
          <div role="menu" className="absolute w-48 rounded-[10px] border border-[var(--hairline-strong)] bg-popover p-1.5 shadow-[var(--shadow)]"
            style={{ left: menu.x, top: menu.y }} onMouseDown={(e) => e.stopPropagation()}>
            <button type="button" role="menuitem" className="block w-full rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] text-fg hover:bg-card-hover"
              onClick={() => { const i = shown.findIndex((s) => s.id === menu.item.id); setMenu(null); onOpen(shown, Math.max(0, i)); }}>
              🔍 Open
            </button>
            <button type="button" role="menuitem" className="block w-full rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] text-fg hover:bg-card-hover"
              onClick={() => { const it = menu.item; setMenu(null); setSaved(null); void savePicture(api, { src: pic(it, 0) }).then(setSaved); }}>
              {SAVE_IMAGE_LABEL}
            </button>
            {menu.item.kind === "sheet" && (
              <button type="button" role="menuitem" className="block w-full rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] text-fg hover:bg-card-hover"
                onClick={() => { const it = menu.item; setMenu(null); onRename(it); }}>
                ✏ Rename sheet…
              </button>
            )}
          </div>
        </div>
      )}
    </Modal>
  );
}
