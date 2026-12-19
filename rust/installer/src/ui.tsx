// Small shared pieces of the screens, in the desktop app's button and card styles
// (rust/desktop/src/features/updates/PackagesPanel.tsx BUTTON / PRIMARY_BUTTON).
import type { ReactNode } from "react";
import { formatSize } from "./api";

export const BUTTON =
  "inline-flex items-center gap-1.5 rounded-[8px] border border-hairline bg-field px-4 py-2 text-[13px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
export const PRIMARY_BUTTON =
  "inline-flex items-center gap-1.5 rounded-[8px] bg-accent px-4 py-2 text-[13px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40";
export const DANGER_BUTTON =
  "inline-flex items-center gap-1.5 rounded-[8px] bg-danger px-4 py-2 text-[13px] font-medium text-white hover:opacity-95 disabled:opacity-40";

export function Page({ title, lead, children, footer }: { title: string; lead?: string; children: ReactNode; footer: ReactNode }) {
  return (
    <div className="mx-auto flex min-h-full w-full max-w-[860px] flex-col px-6 pt-6">
      <h1 className="text-[22px] font-semibold tracking-tight">{title}</h1>
      {lead && <p className="mt-1 text-[13.5px] text-muted">{lead}</p>}
      <div className="mt-5 flex-1">{children}</div>
      <footer className="sticky bottom-0 mt-6 flex items-center justify-end gap-2 border-t border-hairline bg-canvas py-4">{footer}</footer>
    </div>
  );
}

export function ProgressBar({ done, total, label }: { done: number; total: number; label: string }) {
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={total > 0 ? pct : undefined}
      className="h-2.5 w-full overflow-hidden rounded-full bg-field"
    >
      <div
        className="h-full rounded-full transition-[width] duration-200"
        style={{ width: total > 0 ? `${pct}%` : "35%", background: "var(--progress-grad)", opacity: total > 0 ? 1 : 0.5 }}
      />
    </div>
  );
}

/** "11.4 MB/s" */
export function speedText(bytesPerSecond: number): string {
  return bytesPerSecond > 0 ? `${formatSize(bytesPerSecond)}/s` : "";
}
