// Small shared pieces of the screens, in the desktop app's button and card styles
// (rust/desktop/src/features/updates/PackagesPanel.tsx BUTTON / PRIMARY_BUTTON).
import { useEffect, useRef, type ReactNode } from "react";
import { formatSize } from "./api";

export const BUTTON =
  "inline-flex items-center gap-1.5 rounded-[8px] border border-hairline bg-field px-5 py-2.5 text-[14px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
export const PRIMARY_BUTTON =
  "inline-flex items-center gap-1.5 rounded-[8px] bg-accent px-5 py-2.5 text-[14px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40";
export const DANGER_BUTTON =
  "inline-flex items-center gap-1.5 rounded-[8px] bg-danger px-5 py-2.5 text-[14px] font-medium text-white hover:opacity-95 disabled:opacity-40";

/** One screen: title and lead (with a Halgakos pose beside them when `art` is given), the body, the sticky button row. */
export function Page({
  title,
  lead,
  art,
  hero,
  keepFocus,
  children,
  footer,
}: {
  title: string;
  lead?: string;
  /** a small Halgakos pose beside the title */
  art?: string;
  /** a big Halgakos pose on the left, the whole page beside it (the last screen) */
  hero?: string;
  /** do not move the focus to the main button (Cancel is not a button to press by accident) */
  keepFocus?: boolean;
  children: ReactNode;
  footer: ReactNode;
}) {
  const footerRef = useRef<HTMLElement>(null);
  // Keyboard: the main button (the last one) has the focus when a screen opens, so Enter goes on.
  // Also when the main button turns on (a list finished loading), unless the person already went elsewhere.
  const wasEnabled = useRef(false);
  useEffect(() => {
    const all = footerRef.current?.querySelectorAll<HTMLButtonElement>("button");
    const main = all?.[all.length - 1];
    const enabled = !!main && !main.disabled;
    const active = document.activeElement;
    const idle = !active || active === document.body || !!footerRef.current?.contains(active);
    if (!keepFocus && enabled && !wasEnabled.current && idle) main?.focus();
    wasEnabled.current = enabled;
  });
  const heading = (
    <>
      <h1 className={`${hero ? "text-[32px] leading-tight" : "text-[26px]"} font-semibold tracking-tight`}>{title}</h1>
      {lead && <p className="mt-1.5 max-w-[560px] text-[14px] leading-relaxed text-muted">{lead}</p>}
    </>
  );
  return (
    <div className="mx-auto flex min-h-full w-full max-w-[900px] flex-col px-8 pt-6">
      {hero ? (
        <div className="flex flex-1 items-center gap-10">
          <img src={hero} alt="Halgakos cheering" className="h-[330px] w-auto shrink-0 select-none object-contain" draggable={false} />
          <div className="min-w-0 flex-1">
            {heading}
            <div className="mt-5">{children}</div>
          </div>
        </div>
      ) : (
        <>
          <div className="flex items-end justify-between gap-6">
            <div className="min-w-0">{heading}</div>
            {art && <img src={art} alt="" className="-mb-1 h-[104px] w-auto shrink-0 select-none object-contain" draggable={false} />}
          </div>
          <div className="mt-5 flex-1">{children}</div>
        </>
      )}
      <footer ref={footerRef} className="sticky bottom-0 mt-6 flex items-center justify-end gap-2.5 border-t border-hairline bg-canvas py-4">
        {footer}
      </footer>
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
