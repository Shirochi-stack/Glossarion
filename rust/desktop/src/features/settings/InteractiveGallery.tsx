import { useCallback, useEffect, useMemo, useState } from "react";
import { Trash2, X } from "lucide-react";
import { Modal } from "../../components/Modal";
import { SelectDropdown } from "../../components/controls";
import type { Api, InteractiveGallery, InteractiveGalleryItem } from "../../lib/api";

/**
 * The Interactive Images gallery (PySide6 InteractiveImagesGalleryDialog): the book's chapter pictures, and under the
 * Chapter filter's "Reference sheets" the characters' pictures (each card's, in card order). The Character filter
 * applies to both; a sheet tile reads "<character> (<sheet label>)" and Delete selected takes sheets off their card
 * (◀ Previous version on each card brings them back). A click opens the shared picture viewer on the shown list.
 * With `versionsOf` (a card's 🖼 View versions) it lists that character's art versions instead, each picture of each
 * version, the current one marked ✔, and ✔ Use this version on the others.
 */

/** PySide6 GALLERY_SHEETS_LABEL (verbatim; the server sends it too). */
export const GALLERY_SHEETS_LABEL = "Reference sheets";

/** PySide6 core.picture_delete_confirmation (verbatim): the one question before pictures are deleted. */
export function pictureDeleteConfirmation(pictures: Array<[string, string]>): string {
  if (pictures.length === 1) {
    const [name, label] = pictures[0];
    return `Delete ${name}'s picture "${label}"?\n◀ Previous version on ${name}'s card brings it back.`;
  }
  return `Delete ${pictures.length} character pictures?\n◀ Previous version on each character's card brings them back.`;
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
  "flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

export function InteractiveGalleryModal({ api, bookRef, refresh, onOpen, onDelete, onRename, onClose, versionsOf = "", onUseVersion,
  useVersionDisabled = false, pictureStamp }: {
  api: Api;
  bookRef: string;
  /** A chapter picture's stamp since it last changed (Regenerate image, a version picked): a new URL, so no old copy shows. */
  pictureStamp?: (file: string) => string;
  /** View versions: the character whose art versions are listed ('' = the whole gallery). */
  versionsOf?: string;
  /** ✔ Use this version on a version's tile. */
  onUseVersion?: (item: InteractiveGalleryItem) => void;
  /** A job runs: Use this version is off. */
  useVersionDisabled?: boolean;
  /** Changes whenever the references change (a card edit, a finished job): the list is read again. */
  refresh: unknown;
  /** Open the viewer on the shown list at `index`. */
  onOpen: (items: InteractiveGalleryItem[], index: number) => void;
  /** Delete selected (sheets only): asks first, then deletes; resolves when done. */
  onDelete: (items: InteractiveGalleryItem[]) => void;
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
  const load = useCallback(() => {
    (versionsOf ? api.interactiveGallery(bookRef, versionsOf) : api.interactiveGallery(bookRef))
      .then((g) => {
        setGallery(g);
        setError("");
        if (versionsOf) setChapter(g.versions_key ?? `${GALLERY_VERSIONS_PREFIX}${versionsOf}`);
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [api, bookRef, versionsOf]);
  useEffect(load, [load, refresh]);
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
  const pic = (item: InteractiveGalleryItem) => (item.kind === "version"
    ? api.interactiveVersionPictureUrl(bookRef, versionsOf || item.characters[0], item.file)
    : api.interactivePictureUrl(bookRef, item.file, false, item.kind === "image" ? pictureStamp?.(item.file) ?? "" : ""));
  const useLabel = gallery?.use_version_label ?? GALLERY_USE_VERSION_LABEL;
  const versionCount = versionsOf && gallery ? (gallery.version_count ?? 1) : 0;
  return (
    <Modal onClose={onClose} label="Gallery" maxWidth={1100} maxHeight={900} fill
      className="rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]">
      <div className="flex items-center gap-2">
        <h3 className="flex-1 text-[15px] font-semibold tracking-[-0.015em] text-fg">Gallery</h3>
        {versionCount > 0 && (
          <span className="text-[12px] text-muted" data-testid="gallery-versions">
            {`${versionCount} version${versionCount === 1 ? "" : "s"} · v${(gallery?.version_index ?? 0) + 1} is the card's art`}
          </span>
        )}
        <button type="button" className={BTN} aria-label="Close the gallery" onClick={onClose}><X size={13} /></button>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <SelectDropdown label="Chapter" value={chapter} onChange={setChapter} options={chapterOptions} className="w-52" />
        {!versionsOf && (
          <SelectDropdown label="Character" value={character} onChange={setCharacter} options={characterOptions} className="w-52" />
        )}
        <span className="flex-1 text-[12px] text-muted" data-testid="gallery-count">
          {gallery ? galleryCountText(shown.length, gallery.items.length) : ""}
        </span>
        {!versionsOf && (
          <button type="button" className={BTN} disabled={picked.length === 0}
            title={picked.length ? "Take the selected pictures off their cards (◀ Previous version on each card brings them back)" : "Tick reference sheets to delete them"}
            onClick={() => onDelete(picked)}>
            <Trash2 size={12} /> Delete selected
          </button>
        )}
      </div>
      {error && <p className="mt-2 text-[12.5px] text-danger">{error}</p>}
      <div className="mt-3 min-h-0 flex-1 overflow-y-auto" data-testid="gallery-tiles">
        {gallery && shown.length === 0 && <p className="text-[12.5px] text-muted">No pictures here.</p>}
        <div className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-3">
          {shown.map((item, index) => (
            <div key={item.id} className="relative rounded-[8px] border border-hairline p-1.5" data-testid={`gallery-tile-${item.id}`}
              onContextMenu={(e) => { if (item.kind !== "sheet") return; e.preventDefault(); setMenu({ item, x: e.clientX, y: e.clientY }); }}>
              <img src={pic(item)} alt={item.caption} title={item.caption} loading="lazy" decoding="async"
                className="h-40 w-full cursor-pointer rounded-[6px] object-contain" onClick={() => onOpen(shown, index)} />
              <div className="mt-1 flex items-center gap-1.5">
                {item.kind === "sheet" && (
                  <input type="checkbox" className="accent-[var(--accent)]" aria-label={`Select ${item.caption}`} checked={selected.has(item.id)}
                    onChange={(e) => setSelected((s) => { const n = new Set(s); if (e.target.checked) n.add(item.id); else n.delete(item.id); return n; })} />
                )}
                <span className="min-w-0 flex-1 truncate text-[11.5px] text-fg" title={item.made ? `${item.caption}\n${item.made}` : item.caption}>
                  {item.caption}
                </span>
              </div>
              {item.kind === "version" && !item.current && onUseVersion && (
                <button type="button" className={`${BTN} mt-1 w-full justify-center px-2 py-1 text-[11.5px]`} disabled={useVersionDisabled}
                  title={`Make v${(item.version ?? 0) + 1} the card's art (no version is removed)`}
                  data-testid={`use-version-${item.id}`} onClick={() => onUseVersion(item)}>
                  {useLabel}
                </button>
              )}
            </div>
          ))}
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
              onClick={() => { const it = menu.item; setMenu(null); onRename(it); }}>
              ✏ Rename sheet…
            </button>
          </div>
        </div>
      )}
    </Modal>
  );
}
