// Settings > About & Updates > Packages: the optional parts Glossarion Rust downloads at runtime, in the
// same catalog, groups (Mandatory / Recommended / Optional) and words as the PySide6 and Flet apps
// (src/runtime_packages.py). Engine: glossarion-translator/src/packages.rs over the existing download
// code (manga_deps.rs, torch_deps.rs, runtime_data.rs); routes /api/packages* (runtime_deps.rs).
// "Manga translation" is the same background download as the Manga tab's "Download dependencies"
// screen (MangaDepsGate), so either one shows its progress. PyTorch (CPU) and its GPU build (`gpu`,
// variant_of "pytorch") are one "PyTorch" entry with the choice None / CPU / GPU, CPU chosen unless GPU is
// here; None shows the Remove of the build that is here (behind the same question).
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Download, Lock, Trash2, X } from "lucide-react";
import { HelpText } from "../../components/HelpTip";
import type { PackageStatus, PackagesStatus } from "../../lib/api";
import { SHORT_PACKAGES } from "../../lib/shortDescriptions";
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

/** The title of the entry that holds a package and its other builds (runtime_packages.CHOICE_TITLES). */
export const CHOICE_TITLES: Record<string, string> = { pytorch: "PyTorch" };

/** runtime_packages.NONE_CHOICE / NONE_LABEL: the first choice of an entry, none of its builds. */
export const NONE_CHOICE = "none";
export const NONE_LABEL = "None";

/** runtime_packages.choice_entries: a variant goes inside its base package's entry; one that is not available here is left out. */
export function choiceEntries(packages: PackageStatus[]): Array<{ base: PackageStatus; options: PackageStatus[] }> {
  const ids = new Set(packages.map((p) => p.id));
  return packages
    .filter((p) => !(p.variant_of && ids.has(p.variant_of)))
    .map((base) => ({ base, options: [base, ...packages.filter((v) => v.variant_of === base.id && v.state !== "unavailable")] }));
}

/** runtime_packages.chosen_variant: the build that is downloading or here, else the base package (CPU). */
export function chosenVariant(options: PackageStatus[]): string {
  const running = options.find((o) => o.progress.running);
  if (running) return running.id;
  return presentVariant(options) || options[0].id;
}

/** runtime_packages.present_variant: the build that is here (not only inside another build), else "". */
export function presentVariant(options: PackageStatus[]): string {
  return options.find((o) => (o.state === "installed" || o.state === "built_in") && !o.included_in)?.id ?? "";
}

function PackageRow({ pkg, busy, onInstall, onCancel, onRemove, title, choice, none }: {
  pkg: PackageStatus;
  busy: boolean;
  onInstall: () => void;
  onCancel: () => void;
  onRemove: () => void;
  /** The entry's title when it holds a choice ("PyTorch"). */
  title?: string;
  /** The None / CPU / GPU radio buttons. */
  choice?: ReactNode;
  /** None is chosen: only the Remove of the build that is here (pkg), or nothing when no build is here. */
  none?: boolean;
}) {
  const [confirm, setConfirm] = useState(false);
  const p = pkg.progress;
  const running = p.running;
  const pct = p.total_bytes > 0 ? Math.min(100, Math.round((p.done_bytes / p.total_bytes) * 100)) : 0;
  const failed = !running && pkg.state === "missing" && !!p.error;
  const stopped = !running && pkg.state === "missing" && p.cancelled;
  // None with no build here: the entry is just its title and the choice
  const bare = !!none && !pkg.removable && !running;
  const badge = pkg.state === "installed" || pkg.state === "built_in" ? "text-ok" : pkg.state === "unavailable" ? "text-muted" : "text-fg/80";

  return (
    <li className="py-3" aria-label={title ?? pkg.title}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <HelpText label={title ?? pkg.title} full={bare ? "" : pkg.purpose} short={SHORT_PACKAGES[pkg.id]}
            labelClass="flex-wrap text-[13px] font-medium text-fg" lineClass="mt-0.5">
            {!bare && (
              <span className={`ml-1 text-[11.5px] font-medium ${badge}`} data-testid={`state-${pkg.id}`}>
                {pkg.locked && <Lock size={11} className="mr-1 inline align-[-1px]" />}
                {pkg.label}
              </span>
            )}
            {pkg.size_text && !none && <span className="ml-1 tabular-nums text-[11.5px] font-normal text-muted">{pkg.size_text}</span>}
          </HelpText>
          {choice}
          {!none && pkg.state === "missing" && pkg.items.length > 0 && (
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
              {pkg.installable && !none && (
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
  // the None / CPU / GPU choice the user made (base id -> chosen id)
  const [picked, setPicked] = useState<Record<string, string>>({});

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
        const entries = choiceEntries(data.packages).filter((e) => e.base.group === group);
        if (entries.length === 0) return null;
        return (
          <div key={group} className="mt-3">
            <div className="text-[11px] font-semibold uppercase tracking-[0.06em] text-muted">{title}</div>
            <ul className="divide-y divide-[var(--hairline)]" aria-label={title}>
              {entries.map(({ base, options }) => {
                const runningId = options.find((o) => o.progress.running)?.id;
                const isChoice = options.length > 1;
                const chosen = runningId ?? picked[base.id] ?? chosenVariant(options);
                const none = isChoice && chosen === NONE_CHOICE;
                // None: the build that is here, for its Remove
                const pkg = options.find((o) => o.id === (none ? presentVariant(options) : chosen)) ?? base;
                const entryTitle = isChoice ? CHOICE_TITLES[base.id] ?? base.title : undefined;
                const choices = [{ id: NONE_CHOICE, title: NONE_LABEL }, ...options.map((o) => ({ id: o.id, title: o.title }))];
                const choice = isChoice ? (
                  <div className="mt-1.5">
                    <div role="radiogroup" aria-label={`${entryTitle} build`} className="flex flex-wrap gap-x-4 gap-y-1">
                      {choices.map((o) => (
                        <label key={o.id} className="flex cursor-pointer items-center gap-1.5 text-[12px] text-fg">
                          <input
                            type="radio"
                            name={`choice-${base.id}`}
                            value={o.id}
                            checked={o.id === chosen}
                            disabled={!!runningId}
                            onChange={() => setPicked((p) => ({ ...p, [base.id]: o.id }))}
                            className="accent-[var(--accent)]"
                            aria-label={o.title}
                          />
                          {o.title}
                        </label>
                      ))}
                    </div>
                    {data.gpu_name && options.some((o) => o.variant_of) && (
                      <p className="mt-0.5 text-[11px] text-muted">{data.gpu_name} found</p>
                    )}
                  </div>
                ) : undefined;
                return (
                  <PackageRow
                    key={base.id}
                    pkg={pkg}
                    title={entryTitle}
                    choice={choice}
                    none={none}
                    busy={!!data.busy && data.busy !== pkg.id}
                    onInstall={act(() => api!.installPackage(pkg.id))}
                    onCancel={act(() => api!.cancelPackage(pkg.id))}
                    onRemove={act(() => api!.removePackage(pkg.id))}
                  />
                );
              })}
            </ul>
          </div>
        );
      })}
      {data && <p className="mt-2 break-all text-[11px] text-muted">Saved in {data.folder}</p>}
      {error && <div className="mt-3 rounded-[7px] bg-danger/10 px-3 py-2 text-[12px] text-danger">{error}</div>}
    </section>
  );
}
