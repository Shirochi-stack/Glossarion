import { useEffect, useRef, useState } from "react";
import { Check } from "lucide-react";
import { formatSize, type Api, type Finished, type Progress } from "../api";
import type { Wizard } from "../state";
import { HALGAKOS } from "../art";
import { Page, BUTTON, ProgressBar, speedText } from "../ui";

const STAGES: { id: Progress["stage"]; label: string }[] = [
  { id: "release", label: "Look up the release" },
  { id: "download", label: "Download Glossarion" },
  { id: "extract", label: "Unpack" },
  { id: "packages", label: "Install packages" },
  { id: "shortcuts", label: "Make shortcuts" },
];

/** Screen 5: one bar for the file being downloaded (size, speed), the steps, Cancel. Starts the install. */
export function ProgressScreen({ api, wiz, onFinished }: { api: Api; wiz: Wizard; onFinished: (f: Finished) => void }) {
  const [p, setP] = useState<Progress | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [startError, setStartError] = useState("");
  const started = useRef(false);
  const seen = useRef<Set<string>>(new Set());
  const [, bump] = useState(0);

  useEffect(() => {
    let off: (() => void) | undefined;
    let offDone: (() => void) | undefined;
    let alive = true;
    void api.onProgress((x) => {
      seen.current.add(x.stage);
      setP(x);
      bump((n) => n + 1);
    }).then((u) => (alive ? (off = u) : u()));
    void api.onFinished((f) => onFinished(f)).then((u) => (alive ? (offDone = u) : u()));
    return () => {
      alive = false;
      off?.();
      offDone?.();
    };
  }, [api, onFinished]);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    api
      .startInstall({
        app: wiz.app,
        folder: wiz.folder,
        packages: wiz.packages,
        desktop_shortcut: wiz.desktopShortcut,
        start_menu_shortcut: wiz.startMenuShortcut,
        packages_only: wiz.packagesOnly,
      })
      .catch((e) => setStartError(String(e)));
  }, [api, wiz]);

  const stages = STAGES.filter((s) => !(wiz.packagesOnly && ["download", "extract", "shortcuts"].includes(s.id)) && !(s.id === "packages" && wiz.packages.length === 0 && !wiz.packagesOnly));
  const activeIndex = p ? stages.findIndex((s) => s.id === (p.stage === "verify" ? "download" : p.stage)) : -1;

  return (
    <Page
      title={wiz.packagesOnly ? "Changing packages" : "Installing Glossarion"}
      lead={p ? `Step ${Math.min(p.step, p.steps)} of ${p.steps}` : "Starting..."}
      art={HALGAKOS.working}
      keepFocus
      footer={
        <button
          className={BUTTON}
          disabled={cancelling || !!startError}
          onClick={() => {
            setCancelling(true);
            void api.cancelInstall();
          }}
        >
          {cancelling ? "Cancelling..." : "Cancel"}
        </button>
      }
    >
      {startError && <p role="alert" className="mb-4 text-[13px] text-danger">{startError}</p>}
      <ol className="mb-6 space-y-1.5">
        {stages.map((s, i) => {
          const done = activeIndex > i || p?.stage === "done";
          const active = activeIndex === i;
          return (
            <li key={s.id} className={`flex items-center gap-2 text-[13px] ${active ? "font-medium text-fg" : done ? "text-fg/80" : "text-muted"}`}>
              <span className={`flex h-4 w-4 items-center justify-center rounded-full text-[10px] ${done ? "bg-ok text-white" : active ? "bg-accent text-[var(--accent-fg)]" : "bg-field"}`}>
                {done ? <Check size={10} /> : ""}
              </span>
              {s.label}
            </li>
          );
        })}
      </ol>
      {p && p.stage !== "done" && (
        <div className="rounded-[11px] border border-hairline bg-card p-4" aria-live="polite">
          <div className="flex items-baseline justify-between gap-3 text-[13px]">
            <span className="text-[14px] font-medium">{p.title}</span>
            <span className="tabular-nums text-muted">{speedText(p.speed)}</span>
          </div>
          {p.file && <p className="mt-0.5 truncate text-[11.5px] text-muted">{p.file}</p>}
          <div className="mt-3">
            <ProgressBar done={p.done} total={p.total} label={p.title} />
          </div>
          <div className="mt-1.5 flex justify-between text-[11.5px] tabular-nums text-muted">
            <span>{p.total > 0 && ["download", "packages", "verify"].includes(p.stage) ? `${formatSize(p.done)} of ${formatSize(p.total)}` : p.note}</span>
            <span>{p.total > 0 ? `${Math.min(100, Math.round((p.done / p.total) * 100))}%` : ""}</span>
          </div>
          {p.retrying && <p className="mt-2 text-[12px] text-warn">The connection dropped. Trying again where it stopped.</p>}
        </div>
      )}
    </Page>
  );
}
