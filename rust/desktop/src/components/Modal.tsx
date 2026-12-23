import { useEffect, useRef, type CSSProperties, type ReactNode } from "react";

/** Escape closes the dialog called `label`: only the one on top, and an open dropdown menu first. */
export function useEscape(label: string, onClose: () => void, open = true) {
  const close = useRef(onClose);
  close.current = onClose;
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || document.querySelector("[data-gl-portal-menu]")) return;
      if ([...document.querySelectorAll(".modal-panel")].at(-1)?.getAttribute("aria-label") === label) close.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [label, open]);
}

/**
 * A dialog that fits the window at any size (styles: .modal-overlay / .modal-panel in tokens.css).
 *
 * The panel is at most `maxWidth` px wide and never wider or taller than the window minus a margin. It is a
 * flex column: give the part that should scroll `min-h-0 flex-1 overflow-y-auto` and the header and footer
 * stay visible. `scroll` makes the whole panel scroll instead (short dialogs). `fill` gives the panel a fixed
 * height (`maxHeight` px, capped by the window) so a list inside can take all the free space.
 */
export function Modal({
  onClose,
  label,
  maxWidth = 640,
  maxHeight,
  fill = false,
  scroll = false,
  overlayClassName = "bg-black/55 backdrop-blur-sm",
  className = "",
  children,
}: {
  onClose: () => void;
  label?: string;
  maxWidth?: number;
  maxHeight?: number;
  fill?: boolean;
  scroll?: boolean;
  overlayClassName?: string;
  className?: string;
  children: ReactNode;
}) {
  const style = { "--modal-max-w": `${maxWidth}px` } as CSSProperties & Record<string, string>;
  if (maxHeight) style["--modal-max-h"] = `${maxHeight}px`;
  return (
    <div
      className={`modal-overlay ${overlayClassName}`}
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={label}
        data-testid="modal-panel"
        className={`modal-panel${fill ? " modal-fill" : ""}${scroll ? " modal-scroll" : ""} ${className}`}
        style={style}
      >
        {children}
      </div>
    </div>
  );
}
