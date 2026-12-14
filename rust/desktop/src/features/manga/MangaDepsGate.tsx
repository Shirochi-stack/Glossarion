// The Manga tab's runtime dependencies: ONNX Runtime and the local models the current manga settings use
// (the engine works them out from the settings: manga_deps.rs). They are not in the release bundles: until
// they are installed, the whole Manga workspace is replaced by this screen, and nothing downloads before
// the user clicks "Download dependencies". Manga Options is reachable here, so a user can switch to
// image-edit cleaning or a cloud OCR first; when the chosen settings need nothing local, the studio opens.
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { Download, HardDrive, RefreshCw, X } from "lucide-react";
import type { MangaDepsStatus } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";
import { formatMb } from "./format";
import { MangaOptionsButton } from "./MangaOptions";

export { formatMb };

/** Lets the studio re-check the dependencies after its options change. */
export const MangaDepsContext = createContext<{ reload: () => Promise<void> }>({ reload: async () => undefined });
export const useMangaDeps = () => useContext(MangaDepsContext);

export function MangaDepsGate({ children }: { children: ReactNode }) {
  const api = useWorkspace((s) => s.api);
  const [deps, setDeps] = useState<MangaDepsStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!api) return;
    try {
      setDeps(await api.mangaDeps());
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [api]);

  useEffect(() => { void load(); }, [load]);

  // While the engine downloads, poll its progress.
  const running = !!deps?.progress.running;
  useEffect(() => {
    if (!api || !running) return;
    const t = setInterval(() => { void api.mangaDeps().then(setDeps).catch(() => undefined); }, 700);
    return () => clearInterval(t);
  }, [api, running]);

  if (deps?.installed) {
    return <MangaDepsContext.Provider value={{ reload: load }}>{children}</MangaDepsContext.Provider>;
  }

  const start = async () => {
    if (!api) return;
    setError(null);
    try {
      setDeps(await api.downloadMangaDeps());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  const cancel = async () => {
    if (!api) return;
    try {
      setDeps(await api.cancelMangaDeps());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const p = deps?.progress;
  const pct = p && p.total_bytes > 0 ? Math.min(100, Math.round((p.done_bytes / p.total_bytes) * 100)) : 0;
  const failed = !!p && !p.running && !!p.error;
  const stopped = !!p && !p.running && p.cancelled;

  return (
    <div className="flex h-full flex-col bg-canvas">
      <header className="flex items-center justify-between gap-3 border-b border-hairline px-6 py-3.5">
        <h1 className="text-[16px] font-semibold tracking-[-0.02em] text-fg">Manga Studio</h1>
        {(deps || error) && !p?.running && <MangaOptionsButton onChanged={() => void load()} />}
      </header>
      <div className="flex flex-1 items-start justify-center overflow-auto px-6 py-10">
        <section className="surface-card w-full max-w-[560px] rounded-[12px] p-6" aria-label="Manga dependencies">
          <h2 className="flex items-center gap-2 text-[15px] font-semibold text-fg">
            <HardDrive size={16} className="text-accent" />
            Manga needs a few downloads first
          </h2>
          {!deps && !error && <p className="mt-2 text-[12.5px] text-muted">Checking what is installed…</p>}
          {deps && !deps.supported && (
            <p className="mt-2 text-[12.5px] text-danger">
              ONNX Runtime has no official build for {deps.platform}, so local manga models cannot run on this system.
              Use Manga Options to pick cloud OCR and image-edit cleaning instead.
            </p>
          )}
          {deps && deps.supported && (
            <>
              <p className="mt-2 text-[12.5px] leading-relaxed text-muted">
                Your current manga settings run these on this computer. They are not part of the app download.
                About <span className="font-semibold text-fg">{formatMb(deps.download_bytes)}</span> will be downloaded
                into the app's data folder; nothing is downloaded until you click the button.
              </p>
              <ul className="mt-3 space-y-1.5" aria-label="Needed downloads">
                {deps.items.map((i) => (
                  <li key={i.id} className="flex items-start justify-between gap-3 text-[12.5px]">
                    <span className="min-w-0">
                      <span className="font-medium text-fg">{i.name}</span>
                      {i.description && <span className="block text-[11.5px] text-muted">{i.description}</span>}
                    </span>
                    <span className="shrink-0 tabular-nums text-muted">
                      {i.installed ? "Installed" : `~${formatMb(i.download_bytes)}`}
                    </span>
                  </li>
                ))}
              </ul>
              <p className="mt-3 text-[11.5px] leading-relaxed text-muted">
                To download less (or nothing), open <span className="font-medium text-fg">Manga Options</span> and
                choose image-edit (API) cleaning, a cloud OCR, or a smaller detector.
              </p>
              <p className="mt-2 break-all text-[11px] text-muted">
                Runtime: {deps.deps_dir} · Models: {deps.models_dir}
              </p>

              {p?.running ? (
                <div className="mt-4" aria-live="polite">
                  <div className="mb-1 flex items-center justify-between text-[12px] text-fg">
                    <span className="truncate">
                      {p.phase === "unpacking" ? "Unpacking" : "Downloading"} {p.item}
                    </span>
                    <span className="tabular-nums text-muted">
                      {formatMb(p.done_bytes)} / {formatMb(p.total_bytes)} ({pct}%)
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-hairline" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
                    <div className="h-full rounded-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
                  </div>
                  <button
                    type="button"
                    onClick={() => void cancel()}
                    className="mt-3 inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
                  >
                    <X size={13} /> Cancel
                  </button>
                </div>
              ) : (
                <div className="mt-4">
                  {failed && (
                    <div className="mb-2 rounded-[7px] bg-danger/10 px-3 py-2 text-[12px] text-danger">
                      {p?.error} Finished files are kept; the download resumes where it stopped.
                    </div>
                  )}
                  {stopped && (
                    <div className="mb-2 rounded-[7px] bg-accent-soft px-3 py-2 text-[12px] text-fg">
                      Download cancelled. Finished files are kept; the download resumes where it stopped.
                    </div>
                  )}
                  <button
                    type="button"
                    onClick={() => void start()}
                    className="inline-flex items-center gap-1.5 rounded-[8px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95"
                  >
                    {failed || stopped ? <RefreshCw size={13} /> : <Download size={13} />}
                    Download dependencies
                  </button>
                </div>
              )}
            </>
          )}
          {error && <div className="mt-3 rounded-[7px] bg-danger/10 px-3 py-2 text-[12px] text-danger">{error}</div>}
        </section>
      </div>
    </div>
  );
}
