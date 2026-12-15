// "Volume File Order" (review_dialog.py VolumeOrderDialog): drag and drop, Move to Top/Up/Down/Bottom,
// 1→9 Numerical, A→Z Alphabetical and Newest Date sorts; Apply Order sets the Volume Mode order.
// Rows are dragged with pointer events: the app window takes native drag-and-drop for dropped files.
import { useState } from "react";
import { Modal } from "../../components/Modal";
import { alphabeticalCompare, baseName, dropVolume, moveVolume, orderVolumes } from "./reviewSelection";

export interface OrderItem {
  id: string;
  path: string;
  /** Modification time (s), for Newest Date Sort. */
  mtime: number;
}

export function VolumeOrderModal({
  items,
  onApply,
  onClose,
}: {
  items: OrderItem[];
  onApply: (ids: string[]) => void;
  onClose: () => void;
}) {
  const [order, setOrder] = useState<OrderItem[]>(items);
  const [current, setCurrent] = useState(items.length ? 0 : -1);
  const [dragOver, setDragOver] = useState<number | null>(null);

  const move = (to: "up" | "down" | "top" | "bottom") => {
    if (current < 0) return;
    const next = moveVolume(order, current, to);
    const id = order[current].id;
    setOrder(next);
    setCurrent(next.findIndex((x) => x.id === id));
  };
  const resort = (next: OrderItem[]) => {
    const id = order[current]?.id;
    setOrder(next);
    setCurrent(id ? next.findIndex((x) => x.id === id) : -1);
  };

  const rowAt = (x: number, y: number): number | null => {
    const el = document.elementFromPoint(x, y)?.closest("[data-order-index]");
    const v = el?.getAttribute("data-order-index");
    return v == null ? null : Number(v);
  };

  const btn = "w-[180px] rounded-[3px] border border-hairline bg-card px-2.5 py-[7px] text-left text-[12.5px] text-fg hover:border-accent hover:bg-card-hover disabled:opacity-40";

  return (
    <Modal
      label="Volume File Order"
      onClose={onClose}
      maxWidth={760}
      maxHeight={620}
      fill
      className="relative flex flex-col gap-3 rounded-[14px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]"
    >
      <h2 className="text-[15px] font-semibold text-fg">Volume File Order</h2>
      <p className="text-[12px] text-muted">
        Drag files, or use the buttons, to set the order the combined review reads them in.
      </p>
      <div className="flex min-h-0 flex-1 gap-3">
        <div role="listbox" aria-label="File order" className="min-h-0 flex-1 overflow-y-auto rounded-[10px] border border-hairline p-1">
          {order.map((item, i) => (
            <div
              key={item.id}
              role="option"
              aria-selected={i === current}
              data-order-index={i}
              title={item.path}
              onPointerDown={(e) => {
                if (e.button !== 0) return;
                setCurrent(i);
                const from = i;
                const row = e.currentTarget;
                row.setPointerCapture?.(e.pointerId);
                let target = from;
                const pmove = (ev: PointerEvent) => {
                  const at = rowAt(ev.clientX, ev.clientY);
                  if (at != null) {
                    target = at;
                    setDragOver(at);
                  }
                };
                const up = () => {
                  row.removeEventListener("pointermove", pmove);
                  row.removeEventListener("pointerup", up);
                  row.removeEventListener("pointercancel", up);
                  setDragOver(null);
                  if (target !== from) {
                    setOrder((cur) => dropVolume(cur, from, target));
                    setCurrent(target);
                  }
                };
                row.addEventListener("pointermove", pmove);
                row.addEventListener("pointerup", up);
                row.addEventListener("pointercancel", up);
              }}
              className={`flex cursor-grab select-none items-center gap-2 rounded-[6px] px-2 py-1.5 text-[12.5px] ${
                i === current ? "bg-accent-soft text-fg" : "text-fg hover:bg-card-hover"
              } ${dragOver === i ? "outline outline-1 outline-accent" : ""}`}
            >
              <span className="w-7 shrink-0 text-right text-muted">{i + 1}.</span>
              <span className="truncate">{baseName(item.path)}</span>
            </div>
          ))}
        </div>
        <div className="flex flex-col gap-2">
          <button type="button" className={btn} disabled={current <= 0} onClick={() => move("top")}>⇈ Move to Top</button>
          <button type="button" className={btn} disabled={current <= 0} onClick={() => move("up")}>▲ Move Up</button>
          <button type="button" className={btn} disabled={current < 0 || current >= order.length - 1} onClick={() => move("down")}>▼ Move Down</button>
          <button type="button" className={btn} disabled={current < 0 || current >= order.length - 1} onClick={() => move("bottom")}>⇊ Move to Bottom</button>
          <button type="button" className={btn} onClick={() => resort(orderVolumes(order))}>1→9 Numerical Sort</button>
          <button type="button" className={btn} onClick={() => resort([...order].sort((a, b) => alphabeticalCompare(a.path, b.path)))}>A→Z Alphabetical Sort</button>
          <button
            type="button"
            className={btn}
            title="Sort by file modification date, newest first"
            onClick={() => resort([...order].sort((a, b) => b.mtime - a.mtime || alphabeticalCompare(a.path, b.path)))}
          >
            Newest Date Sort
          </button>
        </div>
      </div>
      <div className="flex justify-end gap-2">
        <button type="button" className="rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] text-fg hover:bg-card-hover" onClick={onClose}>
          Cancel
        </button>
        <button
          type="button"
          className="rounded-[7px] bg-accent px-4 py-1.5 text-[12.5px] font-semibold text-white"
          onClick={() => {
            onApply(order.map((x) => x.id));
            onClose();
          }}
        >
          Apply Order
        </button>
      </div>
    </Modal>
  );
}
