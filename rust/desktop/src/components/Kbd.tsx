import type { ReactNode } from "react";
import {
  ArrowBigUp,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Command,
  CornerDownLeft,
  Option,
} from "lucide-react";

export type KeyToken =
  | "mod"
  | "ctrl"
  | "shift"
  | "alt"
  | "enter"
  | "esc"
  | "up"
  | "down"
  | "left"
  | "right"
  | (string & {});

function renderKeyToken(token: KeyToken, size: "xs" | "sm"): ReactNode {
  const iconSize = size === "xs" ? 10 : 11;
  switch (token) {
    case "mod":
      return <Command size={iconSize} strokeWidth={2.1} aria-hidden="true" />;
    case "ctrl":
      return <span>Ctrl</span>;
    case "shift":
      return <ArrowBigUp size={iconSize + 1} strokeWidth={2} aria-hidden="true" />;
    case "alt":
      return <Option size={iconSize} strokeWidth={2} aria-hidden="true" />;
    case "enter":
      return <CornerDownLeft size={iconSize} strokeWidth={2.1} aria-hidden="true" />;
    case "esc":
      return <span>Esc</span>;
    case "up":
      return <ArrowUp size={iconSize} strokeWidth={2.1} aria-hidden="true" />;
    case "down":
      return <ArrowDown size={iconSize} strokeWidth={2.1} aria-hidden="true" />;
    case "left":
      return <ArrowLeft size={iconSize} strokeWidth={2.1} aria-hidden="true" />;
    case "right":
      return <ArrowRight size={iconSize} strokeWidth={2.1} aria-hidden="true" />;
    default:
      return <span>{token}</span>;
  }
}

/** Single recessed keycap badge modeled after Logseq's clean tactile keycaps. */
export function Kbd({
  token,
  children,
  size = "sm",
  variant = "default",
  className = "",
}: {
  token?: KeyToken;
  children?: ReactNode;
  size?: "xs" | "sm";
  variant?: "default" | "onAccent";
  className?: string;
}) {
  return (
    <kbd
      className={`gl-kbd ${size === "xs" ? "gl-kbd-xs" : ""} ${
        variant === "onAccent" ? "gl-kbd-accent" : ""
      } ${className}`}
    >
      {token !== undefined ? renderKeyToken(token, size) : children}
    </kbd>
  );
}

/** Grouped multi-key shortcut pill (e.g. `Ctrl K`, `Ctrl ↵`, `Shift Ctrl Q`) in Logseq style. */
export function KeyCombo({
  keys,
  size = "sm",
  variant = "default",
  className = "",
}: {
  keys: KeyToken[];
  size?: "xs" | "sm";
  variant?: "default" | "onAccent";
  className?: string;
}) {
  if (keys.length === 1) {
    return <Kbd token={keys[0]} size={size} variant={variant} className={className} />;
  }
  return (
    <kbd
      className={`gl-kbd-group ${size === "xs" ? "gl-kbd-group-xs" : ""} ${
        variant === "onAccent" ? "gl-kbd-group-accent" : ""
      } ${className}`}
    >
      {keys.map((k, idx) => (
        <span key={`${k}-${idx}`} className="inline-flex items-center justify-center px-[1px]">
          {renderKeyToken(k, size)}
        </span>
      ))}
    </kbd>
  );
}

/** Logseq-style footer trigger pill: label + recessed inner keycap (e.g. `Trigger [↵]`). */
export function ActionHint({
  label,
  keys,
  onClick,
}: {
  label: string;
  keys: KeyToken[];
  onClick?: () => void;
}) {
  const inner = (
    <>
      <span>{label}</span>
      <span className="inline-flex items-center gap-1">
        {keys.map((k, idx) => (
          <Kbd key={`${k}-${idx}`} token={k} size="xs" />
        ))}
      </span>
    </>
  );
  if (onClick) {
    return (
      <button
        type="button"
        onClick={onClick}
        className="gl-kbd-pill transition-colors hover:border-accent/40 hover:text-fg"
      >
        {inner}
      </button>
    );
  }
  return <span className="gl-kbd-pill">{inner}</span>;
}

/** Subtle square icon badge matching Logseq's command-row symbol alignment. */
export function IconChip({
  children,
  className = "",
}: {
  children: ReactNode;
  className?: string;
}) {
  return <span className={`gl-icon-chip ${className}`}>{children}</span>;
}
