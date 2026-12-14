// Dependency welcome screen: every optional download the app can fetch at runtime, with its size and a
// toggle. Shown once on first run (the answer is kept in the engine's data folder, deps/welcome.json)
// and from Settings > Optional downloads later. Continue downloads what is on, in the background; Skip
// downloads nothing. Engine: runtime_deps.rs (data files) and the Manga tab's own /api/manga/deps.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { create } from "zustand";
import { HardDrive, X } from "lucide-react";
import { Toggle } from "../../components/controls";
import type { MangaDepsStatus, RuntimeDepsStatus } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";

export const useDepsWelcome = create<{ open: boolean; setOpen: (open: boolean) => void }>((set) => ({
  open: false,
  setOpen: (open) => set({ open }),
}));

export function formatSize(bytes: number): string {
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb >= 10 ? Math.round(mb) : mb.toFixed(1)} MB`;
}

type Choice = { tokenizer: boolean; manga: boolean };
const DEFAULTS: Choice = { tokenizer: true, manga: false };

function Row({ title, size, note, checked, onChange, disabled, status, pct }: {
  title: string; size: string; note: string; checked: boolean; onChange: (v: boolean) => void;
  disabled?: boolean; status?: string; pct?: number | null;
}) {
  return (
    <li className="flex items-start gap-3 py-2.5">
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2 text-[13px]">
          <span className="font-medium text-fg">{title}</span>
          <span className="tabular-nums text-[11.5px] text-muted">{size}</span>
        </div>
        <p className="mt-0.5 text-[11.5px] leading-snug text-muted">{note}</p>
        {pct != null && (
          <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-hairline" role="progressbar" aria-label={`${title} download`} aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
            <div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
          </div>
        )}
        {status && <p className="mt-1 text-[11.5px] text-fg/80">{status}</p>}
      </div>
      <Toggle checked={checked} onChange={onChange} disabled={disabled} label={title} />
    </li>
  );
}

export function DependencyWelcome() {
  const api = useWorkspace((s) => s.api);
  const { open, setOpen } = useDepsWelcome();
  const [data, setData] = useState<RuntimeDepsStatus | null>(null);
  const [manga, setManga] = useState<MangaDepsStatus | null>(null);
  const [choice, setChoice] = useState<Choice>(DEFAULTS);
  const [started, setStarted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const checked = useRef(false);

  const load = useCallback(async () => {
    if (!api) return null;
    const [d, m] = await Promise.all([
      api.runtimeDeps(),
      api.mangaDeps().catch(() => null),
    ]);
    setData(d);
    setManga(m);
    return d;
  }, [api]);

  // First run: the engine has no remembered answer yet.
  useEffect(() => {
    if (!api || checked.current) return;
    checked.current = true;
    void load()
      .then((d) => { if (d && !d.welcome.done) setOpen(true); })
      .catch(() => undefined);
  }, [api, load, setOpen]);

  // Opened again (from Settings): fresh sizes, default toggles.
  useEffect(() => {
    if (!open) return;
    setChoice(DEFAULTS);
    setStarted(false);
    setError(null);
    void load().catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [open, load]);

  const tokenizers = useMemo(() => (data?.items ?? []).filter((i) => i.group === "tokenizer"), [data]);
  const tokMissing = tokenizers.filter((i) => !i.installed);
  const tokInstalled = tokenizers.length > 0 && tokMissing.length === 0;
  const tokBytes = tokenizers.reduce((n, i) => n + i.size, 0);
  const tokRunning = tokenizers.some((i) => i.progress.running);
  const tokDone = tokenizers.reduce((n, i) => n + (i.installed ? i.size : i.progress.done_bytes), 0);
  const tokError = tokenizers.find((i) => !i.installed && !i.progress.running && i.progress.error)?.progress.error;

  const mangaInstalled = !!manga?.installed;
  const mangaSupported = manga ? manga.supported : true;
  const mangaBytes = manga ? (manga.installed ? 0 : manga.download_bytes) : 0;
  const mp = manga?.progress;
  const mangaRunning = !!mp?.running;

  const running = tokRunning || mangaRunning;
  useEffect(() => {
    if (!open || !started || !running) return;
    const t = setInterval(() => { void load().catch(() => undefined); }, 700);
    return () => clearInterval(t);
  }, [open, started, running, load]);

  if (!open) return null;

  const close = () => setOpen(false);

  const persist = async (c: Record<string, boolean>) => {
    if (!api) return;
    try {
      await api.saveDepsWelcome(c);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const skip = async () => {
    await persist({ tokenizer: false, manga: false, skipped: true });
    close();
  };

  const proceed = async () => {
    if (!api) return;
    setError(null);
    await persist({ ...choice });
    let any = false;
    try {
      if (choice.tokenizer && tokMissing.length > 0) {
        setData(await api.downloadRuntimeDeps(tokMissing.map((i) => i.id)));
        any = true;
      }
      if (choice.manga && !mangaInstalled && mangaSupported) {
        setManga(await api.downloadMangaDeps());
        any = true;
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return;
    }
    if (any) setStarted(true);
    else close();
  };

  const tokPct = started && (tokRunning || tokDone > 0) && !tokInstalled && tokBytes > 0
    ? Math.min(100, Math.round((tokDone / tokBytes) * 100)) : null;
  const mangaPct = started && mp && (mp.running || mp.done_bytes > 0) && !mangaInstalled && mp.total_bytes > 0
    ? Math.min(100, Math.round((mp.done_bytes / mp.total_bytes) * 100)) : null;

  const tokStatus = tokInstalled ? "Installed" : started && tokError ? `Failed: ${tokError}` : undefined;
  const mangaStatus = !mangaSupported
    ? `No ONNX Runtime build for ${manga?.platform ?? "this system"}.`
    : mangaInstalled ? "Installed"
    : started && mp && !mp.running && mp.error ? `Failed: ${mp.error}` : undefined;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 backdrop-blur-sm">
      <section
        role="dialog"
        aria-modal="true"
        aria-label="Optional downloads"
        className="w-full max-w-[480px] rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]"
      >
        <div className="flex items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-[15px] font-semibold tracking-[-0.015em] text-fg">
            <HardDrive size={16} className="text-accent" />
            Optional downloads
          </h2>
          {started && (
            <button type="button" onClick={close} aria-label="Close" className="rounded-[6px] p-1 text-muted hover:bg-[var(--hairline)] hover:text-fg">
              <X size={14} />
            </button>
          )}
        </div>
        <p className="mt-1.5 text-[12.5px] leading-relaxed text-muted">
          These are not part of the app download. Pick what to fetch now; you can open this again from Settings &gt; Optional downloads.
        </p>

        <ul className="mt-2 divide-y divide-[var(--hairline)]">
          <Row
            title="Tokenizer tables"
            size={tokInstalled ? "" : formatSize(tokMissing.reduce((n, i) => n + i.size, 0))}
            note="Exact token counts and the OpenAI script ban. Otherwise downloads automatically the first time it is needed."
            checked={tokInstalled || choice.tokenizer}
            disabled={tokInstalled || started}
            onChange={(v) => setChoice((c) => ({ ...c, tokenizer: v }))}
            status={tokStatus}
            pct={tokPct}
          />
          <Row
            title="Manga (ONNX Runtime + models)"
            size={mangaInstalled || !manga ? "" : formatSize(mangaBytes)}
            note="Bubble detection and text cleaning on this computer. Needed only for the Manga tab."
            checked={mangaInstalled || choice.manga}
            disabled={mangaInstalled || !mangaSupported || started}
            onChange={(v) => setChoice((c) => ({ ...c, manga: v }))}
            status={mangaStatus}
            pct={mangaPct}
          />
        </ul>

        {data && <p className="mt-1 break-all text-[11px] text-muted">Saved in {data.deps_dir}</p>}
        {error && <div className="mt-3 rounded-[7px] bg-danger/10 px-3 py-2 text-[12px] text-danger">{error}</div>}

        <div className="mt-4 flex justify-end gap-2">
          {started ? (
            <>
              {running && (
                <button
                  type="button"
                  onClick={() => { if (!api) return; void api.cancelRuntimeDeps(); if (mangaRunning) void api.cancelMangaDeps(); }}
                  className="rounded-[7px] border border-hairline bg-card px-3.5 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
                >
                  Cancel downloads
                </button>
              )}
              <button
                type="button"
                onClick={close}
                className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95"
              >
                {running ? "Continue in background" : "Done"}
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                onClick={() => void skip()}
                className="rounded-[7px] border border-hairline bg-card px-3.5 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
              >
                Skip
              </button>
              <button
                type="button"
                onClick={() => void proceed()}
                disabled={!data}
                className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-50"
              >
                Continue
              </button>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
