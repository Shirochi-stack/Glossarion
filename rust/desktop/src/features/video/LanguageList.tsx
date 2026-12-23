import { useRef } from "react";
import { GripVertical } from "lucide-react";

/** `[name, ticked]` */
export type LanguageRow = [string, boolean];

/** The languages a video is translated into: ticked, and dragged (or Alt+Up / Alt+Down) into their order. */
export function LanguageList({ label, tip, rows, onChange, className = "max-h-56" }: {
  label: string;
  tip: string;
  rows: LanguageRow[];
  onChange: (change: (rows: LanguageRow[]) => LanguageRow[]) => void;
  className?: string;
}) {
  const dragged = useRef("");
  // `name` takes the place of `other` (drag events can come faster than the list is drawn again)
  const move = (name: string, other: string | undefined) =>
    onChange((list) => {
      const from = list.findIndex((r) => r[0] === name);
      const to = list.findIndex((r) => r[0] === other);
      if (from < 0 || to < 0 || from === to) return list;
      const next = [...list];
      next.splice(to, 0, ...next.splice(from, 1));
      return next;
    });
  return (
    <ul aria-label={label} className={`${className} overflow-y-auto rounded-[8px] border border-hairline bg-field py-1`}>
      {rows.map(([name, on], i) => (
        <li
          key={name}
          draggable
          title={tip}
          onDragStart={(e) => {
            dragged.current = name;
            if (e.dataTransfer) e.dataTransfer.effectAllowed = "move";
          }}
          onDragOver={(e) => {
            e.preventDefault();
            move(dragged.current, name);
          }}
          onDragEnd={() => (dragged.current = "")}
          onKeyDown={(e) => {
            if (!e.altKey || (e.key !== "ArrowUp" && e.key !== "ArrowDown")) return;
            e.preventDefault();
            move(name, rows[i + (e.key === "ArrowUp" ? -1 : 1)]?.[0]);
          }}
          className="flex items-center gap-2 px-2.5 py-1 hover:bg-card-hover"
        >
          <GripVertical size={13} className="shrink-0 cursor-grab text-muted" />
          <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2">
            <input
              type="checkbox"
              checked={on}
              onChange={() => onChange((list) => list.map((row) => (row[0] === name ? [row[0], !row[1]] : row)))}
              className="h-3.5 w-3.5 accent-[var(--accent)]"
            />
            <span className="truncate">{name}</span>
          </label>
        </li>
      ))}
    </ul>
  );
}
