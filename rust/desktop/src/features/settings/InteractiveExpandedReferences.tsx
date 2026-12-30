import { X } from "lucide-react";
import { Modal, useEscape } from "../../components/Modal";
import type { InteractiveExpandedReference } from "../../lib/api";
import { CROP_LABEL, CROP_TIP } from "./InteractiveCropImage";

/**
 * The **Expanded references** gallery: the pictures Expand Art style reference and Create Reference sheet drew and your
 * own ones. The ticked ones take turns as the art style, one per character. Every change is saved at once.
 */

export const EXPANDED_GALLERY_LABEL = "🖼 Expanded references…";
export const EXPANDED_GALLERY_TITLE = "Expanded references";
export const EXPANDED_GALLERY_HINT = "The ticked pictures take turns, one per character, so the drawings do not copy a single character.";
export const ADD_PICTURES_LABEL = "📁 Add pictures…";

/** "3 pictures, 2 in rotation". */
export function expandedCountText(items: InteractiveExpandedReference[]): string {
  if (!items.length) return "No pictures";
  return `${items.length} picture${items.length === 1 ? "" : "s"}, ${items.filter((i) => i.on).length} in rotation`;
}

/** Remove takes a picture off the list only. */
export function removedText(item: InteractiveExpandedReference): string {
  return `Removed from the list. ${item.kind === "own" ? "Your file stays where it is" : "The file stays in the book's folder"}.`;
}

const BTN =
  "flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2.5 py-1 text-[12px] font-medium whitespace-nowrap text-fg hover:bg-card-hover disabled:opacity-40";

export function ExpandedReferencesModal({ items, src, note, onOpen, onTick, onCrop, onRemove, onAdd, onClose }: {
  items: InteractiveExpandedReference[];
  /** A picture's reduced copy (its crop, when it has one). */
  src: (item: InteractiveExpandedReference) => string;
  /** What the last change did, or why it was not done. */
  note: string;
  onOpen: (item: InteractiveExpandedReference) => void;
  onTick: (items: InteractiveExpandedReference[], on: boolean) => void;
  onCrop: (item: InteractiveExpandedReference) => void;
  onRemove: (item: InteractiveExpandedReference) => void;
  onAdd: () => void;
  onClose: () => void;
}) {
  useEscape(EXPANDED_GALLERY_TITLE, onClose);
  return (
    <Modal onClose={onClose} label={EXPANDED_GALLERY_TITLE} maxWidth={980} maxHeight={820}
      className="max-h-full! rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-4 shadow-[var(--shadow)]">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">{EXPANDED_GALLERY_TITLE}</h3>
        <span className="flex-1 text-[12px] whitespace-nowrap text-muted" data-testid="expanded-count">{expandedCountText(items)}</span>
        <button type="button" className={BTN} title="Add picture files of your own to the rotation" onClick={onAdd}>{ADD_PICTURES_LABEL}</button>
        <button type="button" className={BTN} disabled={items.every((i) => i.on)} onClick={() => onTick(items, true)}>Select all</button>
        <button type="button" className={BTN} disabled={!items.some((i) => i.on)} onClick={() => onTick(items, false)}>Select none</button>
        <button type="button" className={BTN} aria-label="Close the expanded references" onClick={onClose}><X size={13} /></button>
      </div>
      <p className="mt-1 text-[12px] text-muted">{EXPANDED_GALLERY_HINT}</p>
      {note && <p className="mt-1.5 text-[12px] text-accent" role="status" data-testid="expanded-note">{note}</p>}
      <div className="mt-3 min-h-0 flex-1 overflow-y-auto pr-1">
        {items.length === 0 && <p className="text-[12.5px] text-muted">No pictures here.</p>}
        <div className="grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-3">
          {items.map((item) => (
            <div key={item.path} data-testid={`expanded-tile-${item.name}`} className={`rounded-[8px] border p-1.5 ${item.on ? "border-accent" : "border-hairline"}`}>
              <div className="flex aspect-video items-center justify-center overflow-hidden rounded-[6px] bg-card text-[12px] text-muted">
                {item.available
                  ? <img src={src(item)} alt={item.name} title={`${item.path}\nClick to open`} loading="lazy" decoding="async"
                      className="h-full w-full cursor-pointer object-contain" onClick={() => onOpen(item)} />
                  : <span title={item.path}>The file is missing</span>}
              </div>
              <div className="mt-1.5 flex items-center gap-2 px-0.5 text-[11.5px]">
                <span className="w-0 flex-1 truncate text-fg" title={item.path}>{item.name}</span>
                <span className="whitespace-nowrap text-muted">{item.label}</span>
              </div>
              <div className="mt-1 flex items-center gap-1.5 px-0.5">
                <label className="flex flex-1 cursor-pointer items-center gap-1.5 text-[12px] whitespace-nowrap text-fg">
                  <input type="checkbox" className="accent-[var(--accent)]" checked={item.on} onChange={(e) => onTick([item], e.target.checked)} />
                  Use in rotation
                </label>
                <button type="button" className={BTN} disabled={!item.available} title={item.box ? `${CROP_TIP}\nCropped` : CROP_TIP} onClick={() => onCrop(item)}>{CROP_LABEL}</button>
                <button type="button" className={BTN} title="Take this picture off the list (the file is not deleted)" onClick={() => onRemove(item)}>Remove</button>
              </div>
            </div>
          ))}
        </div>
      </div>
      <div className="mt-3 flex justify-end">
        <button type="button" className={BTN} onClick={onClose}>Close</button>
      </div>
    </Modal>
  );
}
