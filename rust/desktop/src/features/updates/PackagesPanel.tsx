// Settings > About & Updates > Packages: the optional parts Glossarion Rust downloads at runtime, in the
// same catalog, groups (Mandatory / Recommended / Optional) and words as the PySide6 and Flet apps
// (src/runtime_packages.py). Engine: glossarion-translator/src/packages.rs over the existing download
// code (manga_deps.rs, torch_deps.rs, runtime_data.rs); routes /api/packages* (runtime_deps.rs).
// "Manga translation" is the same background download as the Manga tab's "Download dependencies"
// screen (MangaDepsGate), so either one shows its progress.
import { useCallback, useEffect, useState } from "react";
import { Download, Lock, Trash2, X } from "lucide-react";
import type { PackageStatus, PackagesStatus } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";

export const BUTTON =
  "inline-flex items-center gap-1.5 rounded-[8px] border border-hairline bg-field px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
export const PRIMARY_BUTTON =
  "inline-flex items-center gap-1.5 rounded-[8px] bg-accent px-3 py-1.5 text-[12.5px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40";

/** Shown after a cancelled download (runtime_packages.ERR_CANCELLED). */
export const ERR_CANCELLED = "Download cancelled. Starting it again resumes where it stopped.";

/** verified_download.format_size / packages::format_size: "512 KB", "9.5 MB", "95 MB", "1.2 GB". */
export function formatPackageSize(bytes: number): string {
  const value = Math.max(0, bytes || 0);
  for (const [unit, step] of [["GB", 1024 ** 3], ["MB", 1024 ** 2], ["KB", 1024]] as const) {
    if (value >= step) {
      const scaled = value / step;
      return scaled < 10 ? `${scaled.toFixed(1)} ${unit}` : `${Math.round(scaled)} ${unit}`;
    }
  }
  return `${Math.round(value)} B`;
}

/** InstallProgress.text: "Manga translation: 43 MB of 97 MB (44%)". */
export function progressText(title: string, p: PackageStatus["progress"]): string {
  if (p.total_bytes <= 0) return `${title}: starting`;
  const pct = Math.min(100, Math.round((p.done_bytes / p.total_bytes) * 100));
  return `${title}: ${formatPackageSize(p.done_bytes)} of ${formatPackageSize(p.total_bytes)} (${pct}%)`;
}

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function PackageRow({ pkg, busy, onInstall, onCancel, onRemove }: {
  pkg: PackageStatus;
  busy: boolean;
  onInstall: () => void;
  onCancel: () => void;
  onRemove: () => void;
}) {
  const [confirm, setConfirm] = useState(false);
  const p = pkg.progress;
  const running = p.running;
  const pct = p.total_bytes > 0 ? Math.min(100, Math.round((p.done_bytes / p.total_bytes) * 100)) : 0;
  const failed = !running && pkg.state === "missing" && !!p.error;
  const stopped = !running && pkg.state === "missing" && p.cancelled;
  const badge = pkg.state === "installed" || pkg.state === "built_in" ? "text-ok" : pkg.state === "unavailable" ? "text-muted" : "text-fg/80";

  return (
    <li className="py-3" aria-label={pkg.title}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-baseline gap-2 text-[13px]">
            <span className="font-medium text-fg">{pkg.title}</span>
            <span className={`text-[11.5px] font-medium ${badge}`} data-testid={`state-${pkg.id}`}>
              {pkg.locked && <Lock size={11} className="mr-1 inline align-[-1px]" />}
              {pkg.label}
            </span>
            {pkg.size_text && <span className="tabular-nums text-[11.5px] text-muted">{pkg.size_text}</span>}
          </div>
          <p className="mt-0.5 text-[11.5px] leading-snug text-muted">{pkg.purpose}</p>
          {pkg.state === "missing" && pkg.items.length > 0 && (
            <ul className="mt-1 space-y-0.5" aria-label={`${pkg.title} downloads`}>
              {pkg.items.map((i) => (
                <li key={i.name} className="flex justify-between gap-3 text-[11.5px]">
                  <span className="min-w-0 truncate text-fg/80">{i.name}</span>
                  <span className="shrink-0 tabular-nums text-muted">{i.installed ? "Installed" : formatPackageSize(i.size)}</span>
                </li>
              ))}
            </ul>
          )}
          {pkg.reason && <p className="mt-1 text-[11.5px] text-fg/80">{pkg.reason}</p>}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {running ? (
            <button type="button" className={BUTTON} onClick={onCancel}>
              <X size={13} /> Cancel
            </button>
          ) : confirm ? (
            <>
              <span className="text-[12px] text-fg">Remove {pkg.title}?</span>
              <button type="button" className={BUTTON} onClick={() => { setConfirm(false); onRemove(); }}>
                <Trash2 size={13} /> Remove
              </button>
              <button type="button" className={BUTTON} onClick={() => setConfirm(false)}>Keep</button>
            </>
          ) : (
            <>
              {pkg.removable && (
                <button type="button" className={BUTTON} disabled={busy} onClick={() => setConfirm(true)}>
                  <Trash2 size={13} /> Remove
                </button>
              )}
              {pkg.installable && (
                <button type="button" className={PRIMARY_BUTTON} disabled={busy} onClick={onInstall}>
                  <Download size={13} /> Install
                </button>
              )}
            </>
          )}
        </div>
      </div>
      {running && (
        <div className="mt-2" aria-live="polite">
          <div className="mb-1 flex justify-between gap-3 text-[11.5px] text-muted">
            <span className="truncate">{progressText(pkg.title, p)}</span>
            {p.item && <span className="truncate">{p.phase === "unpacking" ? "Unpacking" : p.phase === "checking" ? "Checking" : "Downloading"} {p.item}</span>}
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--hairline)]" role="progressbar" aria-label={`${pkg.title} download`} aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
            <div className="h-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
          </div>
        </div>
      )}
      {failed && <div className="mt-2 rounded-[7px] bg-danger/10 px-3 py-1.5 text-[12px] text-danger">{p.error}</div>}
      {stopped && <div className="mt-2 rounded-[7px] bg-accent-soft px-3 py-1.5 text-[12px] text-fg">{ERR_CANCELLED}</div>}
    </li>
  );
}

export function PackagesPanel() {
  const api = useWorkspace((s) => s.api);
  const [data, setData] = useState<PackagesStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!api) return;
    try {
      setData(await api.packages());
      setError(null);
    } catch (e) {
      setError(errText(e));
    }
  }, [api]);

  useEffect(() => { void load(); }, [load]);

  // While a download runs, poll its progress.
  const running = !!data && (!!data.busy || data.packages.some((p) => p.progress.running));
  useEffect(() => {
    if (!api || !running) return;
    const t = setInterval(() => { void api.packages().then(setData).catch(() => undefined); }, 700);
    return () => clearInterval(t);
  }, [api, running]);

  const act = (call: () => Promise<PackagesStatus>) => async () => {
    setError(null);
    try {
      setData(await call());
    } catch (e) {
      setError(errText(e));
    }
  };

  const restart = !!data?.packages.some((p) => p.restart_required);

  return (
    <section className="surface-card rounded-[12px] px-5 py-4" aria-label="Packages">
      <div className="text-[13.5px] font-medium text-fg">Packages</div>
      <div className="mt-0.5 text-[12.5px] text-muted">
        Parts of Glossarion you can add or remove. Install only what you use.
      </div>
      {!data && !error && <p className="mt-3 text-[12.5px] text-muted">Checking what is installed…</p>}
      {restart && data && (
        <div className="mt-3 rounded-[7px] bg-accent-soft px-3 py-1.5 text-[12px] font-medium text-fg" role="status">
          {data.restart_note}
        </div>
      )}
      {data?.groups.map(([group, title]) => {
        const rows = data.packages.filter((p) => p.group === group);
        if (rows.length === 0) return null;
        return (
          <div key={group} className="mt-3">
            <div className="text-[11px] font-semibold uppercase tracking-[0.06em] text-muted">{title}</div>
            <ul className="divide-y divide-[var(--hairline)]" aria-label={title}>
              {rows.map((pkg) => (
                <PackageRow
                  key={pkg.id}
                  pkg={pkg}
                  busy={!!data.busy && data.busy !== pkg.id}
                  onInstall={act(() => api!.installPackage(pkg.id))}
                  onCancel={act(() => api!.cancelPackage(pkg.id))}
                  onRemove={act(() => api!.removePackage(pkg.id))}
                />
              ))}
            </ul>
          </div>
        );
      })}
      {data && <p className="mt-2 break-all text-[11px] text-muted">Saved in {data.folder}</p>}
      {error && <div className="mt-3 rounded-[7px] bg-danger/10 px-3 py-2 text-[12px] text-danger">{error}</div>}
    </section>
  );
}
