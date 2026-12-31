// Dependency welcome screen: every optional download the app can fetch at runtime, with its size and a
// toggle. Shown once on first run (the answer is kept in the engine's data folder, deps/welcome.json)
// and from Settings > Optional downloads later. Continue downloads what is on, in the background; Skip
// downloads nothing. Engine: runtime_deps.rs (data files, PyTorch, the PDF page renderer, the CPU / GPU
// choice) and the Manga tab's own /api/manga/deps.
//
// The QA sentence embeddings row (off by default) is the silent truncation check's all-MiniLM-L6-v2
// model (runtime_data.rs group "qa_embedding"); it is only ever downloaded from here.
//
// The PyTorch row (off by default) carries the CPU / GPU choice. The same choice picks the ONNX Runtime
// build the Manga row downloads (CPU, CUDA on Windows / Linux x64, CoreML on macOS), so it is saved
// (engine deps/compute.json) before the Manga download starts.
//
// The ffmpeg row (off by default): the pinned static ffmpeg and ffprobe builds (engine ffmpeg_deps.rs), used
// for the subtitles of video and audio files and the Interactive Images GIF mode. The same download as the
// "Video subtitles (ffmpeg)" package; never part of the app download.
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { create } from "zustand";
import { HardDrive, X } from "lucide-react";
import { Segmented, Toggle } from "../../components/controls";
import { HelpText } from "../../components/HelpTip";
import type { ComputeDevice, MangaDepsStatus, RuntimeDepsStatus, TorchVariant } from "../../lib/api";
import { SHORT_PACKAGES } from "../../lib/shortDescriptions";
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

type Choice = { tokenizer: boolean; embedding: boolean; manga: boolean; torch: boolean; ffmpeg: boolean; pdfium: boolean };
const DEFAULTS: Choice = { tokenizer: true, embedding: false, manga: false, torch: false, ffmpeg: false, pdfium: false };

function Row({ title, size, note, short, checked, onChange, disabled, status, pct, children }: {
  title: string; size: string; note: string; short: string; checked: boolean; onChange: (v: boolean) => void;
  disabled?: boolean; status?: string; pct?: number | null; children?: ReactNode;
}) {
  return (
    <li className="flex items-start gap-3 py-2">
      <div className="min-w-0 flex-1">
        <HelpText label={title} full={note} short={short} labelClass="text-[13px] font-medium text-fg">
          <span className="ml-1 tabular-nums text-[11.5px] font-normal text-muted">{size}</span>
        </HelpText>
        {children}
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

type DataItem = RuntimeDepsStatus["items"][number];

/// One welcome row made of the runtime data files of `group`.
export function dataGroup(items: DataItem[], group: string, started: boolean) {
  const list = items.filter((i) => i.group === group);
  const missing = list.filter((i) => !i.installed);
  const installed = list.length > 0 && missing.length === 0;
  const bytes = list.reduce((n, i) => n + i.size, 0);
  const missingBytes = missing.reduce((n, i) => n + i.size, 0);
  const running = list.some((i) => i.progress.running);
  const done = list.reduce((n, i) => n + (i.installed ? i.size : i.progress.done_bytes), 0);
  const error = list.find((i) => !i.installed && !i.progress.running && i.progress.error)?.progress.error;
  const pct = started && (running || done > 0) && !installed && bytes > 0 ? Math.min(100, Math.round((done / bytes) * 100)) : null;
  const status = installed ? "Installed" : started && error ? `Failed: ${error}` : undefined;
  return { list, missing, installed, missingBytes, running, pct, status };
}

function progressPct(p: { running: boolean; done_bytes: number; total_bytes: number } | undefined, started: boolean, installed: boolean) {
  if (!started || !p || installed || p.total_bytes <= 0 || !(p.running || p.done_bytes > 0)) return null;
  return Math.min(100, Math.round((p.done_bytes / p.total_bytes) * 100));
}

export function DependencyWelcome() {
  const api = useWorkspace((s) => s.api);
  const { open, setOpen } = useDepsWelcome();
  const [data, setData] = useState<RuntimeDepsStatus | null>(null);
  const [manga, setManga] = useState<MangaDepsStatus | null>(null);
  const [choice, setChoice] = useState<Choice>(DEFAULTS);
  const [device, setDevice] = useState<ComputeDevice>("cpu");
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

  // Opened again (from Settings): fresh sizes, default toggles, the saved CPU / GPU choice.
  useEffect(() => {
    if (!open) return;
    setChoice(DEFAULTS);
    setStarted(false);
    setError(null);
    void load()
      .then((d) => setDevice(d?.compute?.device ?? "cpu"))
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [open, load]);

  const tok = useMemo(() => dataGroup(data?.items ?? [], "tokenizer", started), [data, started]);
  const emb = useMemo(() => dataGroup(data?.items ?? [], "qa_embedding", started), [data, started]);
  const tokMissing = tok.missing;
  const tokInstalled = tok.installed;
  const tokRunning = tok.running;

  // Manga: the models the settings use plus the ONNX Runtime build of the chosen device.
  const mangaSupported = manga ? manga.supported : true;
  const ortItem = manga?.items.find((i) => i.id === "onnxruntime");
  const ortVariant = manga?.ort_variants?.find((v) => v.device === device);
  const ortMissing = !!ortItem && (ortVariant ? !ortVariant.installed : !ortItem.installed);
  const mangaBytes = !manga ? 0
    : manga.ort_variants
      ? manga.items.filter((i) => i.id !== "onnxruntime").reduce((n, i) => n + i.download_bytes, 0) + (ortMissing ? (ortVariant?.size ?? ortItem?.download_bytes ?? 0) : 0)
      : manga.installed ? 0 : manga.download_bytes;
  const mangaInstalled = !!manga?.installed && !ortMissing;
  const mp = manga?.progress;
  const mangaRunning = !!mp?.running;

  // PyTorch: the build of the chosen device (macOS: the CPU build whatever the choice).
  const torch = data?.torch;
  const gpuKind = torch?.gpu_kind ?? data?.compute?.gpu_kind ?? null;
  const torchFor = (d: ComputeDevice): TorchVariant | undefined =>
    torch?.variants.find((v) => v.device === d) ?? (d === "gpu" && gpuKind === "coreml" ? torch?.variants.find((v) => v.device === "cpu") : undefined);
  const torchVariant = torchFor(device);
  const torchSupported = !!torch?.supported && !!torchVariant;
  const torchInstalled = !!torchVariant?.installed;
  const tp = torch?.progress;
  const torchRunning = !!tp?.running;

  // ffmpeg: one pinned build per platform (none for some, e.g. Windows on Arm)
  const ffmpeg = data?.ffmpeg;
  const ffmpegSupported = !!ffmpeg?.supported;
  const ffmpegInstalled = !!ffmpeg?.installed;
  const fp = ffmpeg?.progress;
  const ffmpegRunning = !!fp?.running;

  // The PDF page renderer (PDFium): scanned PDFs and the "Page Images" PDF render mode.
  const pdfium = data?.pdfium;
  const pdfiumSupported = !!pdfium?.supported;
  const pdfiumInstalled = !!pdfium?.installed;
  const pp = pdfium?.progress;
  const pdfiumRunning = !!pp?.running;


  const running = tokRunning || emb.running || mangaRunning || torchRunning || ffmpegRunning || pdfiumRunning;
  useEffect(() => {
    if (!open || !started || !running) return;
    const t = setInterval(() => { void load().catch(() => undefined); }, 700);
    return () => clearInterval(t);
  }, [open, started, running, load]);

  if (!open) return null;

  const close = () => setOpen(false);

  const persist = async (c: Record<string, boolean | string>) => {
    if (!api) return;
    try {
      await api.saveDepsWelcome(c);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const skip = async () => {
    await persist({ tokenizer: false, embedding: false, manga: false, torch: false, ffmpeg: false, pdfium: false, skipped: true });
    close();
  };

  const proceed = async () => {
    if (!api) return;
    setError(null);
    await persist({ ...choice, device });
    let any = false;
    try {
      // The choice picks the ONNX Runtime build too: save it before the Manga download asks for it.
      if (device !== (data?.compute?.device ?? "cpu")) setData(await api.setComputeDevice(device));
      if (choice.tokenizer && tokMissing.length > 0) {
        setData(await api.downloadRuntimeDeps(tokMissing.map((i) => i.id)));
        any = true;
      }
      if (choice.embedding && emb.missing.length > 0) {
        setData(await api.downloadRuntimeDeps(emb.missing.map((i) => i.id)));
        any = true;
      }
      if (choice.torch && torchSupported && !torchInstalled) {
        setData(await api.downloadTorch(device));
        any = true;
      }
      if (choice.ffmpeg && ffmpegSupported && !ffmpegInstalled) {
        setData(await api.downloadFfmpeg());
        any = true;
      }
      if (choice.pdfium && pdfiumSupported && !pdfiumInstalled) {
        setData(await api.downloadPdfium());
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

  const tokPct = tok.pct;
  const mangaPct = progressPct(mp, started, mangaInstalled);
  const torchPct = progressPct(tp, started, torchInstalled);
  const ffmpegPct = progressPct(fp, started, ffmpegInstalled);
  const ffmpegStatus = ffmpeg && !ffmpeg.supported
    ? ffmpeg.note
    : ffmpegInstalled ? `Installed (ffmpeg ${ffmpeg?.version})`
    : started && fp && !fp.running && fp.error ? `Failed: ${fp.error}`
    : started && fp?.running && fp.phase && fp.phase !== "downloading" ? `${fp.phase[0].toUpperCase()}${fp.phase.slice(1)}...`
    : undefined;
  const pdfiumPct = progressPct(pp, started, pdfiumInstalled);

  const tokStatus = tok.status;
  const mangaStatus = !mangaSupported
    ? `No ONNX Runtime build for ${manga?.platform ?? "this system"}.`
    : mangaInstalled ? "Installed"
    : started && mp && !mp.running && mp.error ? `Failed: ${mp.error}` : undefined;
  const torchCheck = torch?.check;
  const torchStatus = torch && !torch.supported
    ? torch.note
    : torchInstalled
      ? torchCheck && !torchCheck.ok ? `Installed, but it did not load: ${torchCheck.error ?? "unknown error"}`
        : `Installed${torchCheck?.ok ? ` (libtorch ${torchCheck.build}${torchCheck.cuda_loaded ? ", CUDA loaded" : ""})` : ""}`
      : started && tp && !tp.running && tp.error ? `Failed: ${tp.error}`
      : started && tp?.running && tp.phase && tp.phase !== "downloading" ? `${tp.phase[0].toUpperCase()}${tp.phase.slice(1)}...`
      : undefined;

  const pdfiumStatus = pdfium && !pdfium.supported
    ? pdfium.note
    : pdfiumInstalled ? "Installed"
    : started && pp && !pp.running && pp.error ? `Failed: ${pp.error}`
    : started && pp?.running && pp.phase && pp.phase !== "downloading" ? `${pp.phase[0].toUpperCase()}${pp.phase.slice(1)}...`
    : undefined;

  const deviceOptions: Array<{ value: ComputeDevice; label: string }> = [{ value: "cpu", label: "CPU" }];
  if (gpuKind === "cuda") deviceOptions.push({ value: "gpu", label: "GPU (CUDA)" });
  else if (gpuKind === "coreml") deviceOptions.push({ value: "gpu", label: "GPU (CoreML)" });
  const sizeLine = (torch?.variants ?? [])
    .map((v) => `${v.label}: ${formatSize(v.size)} download, ${formatSize(v.unpacked_bytes)} on disk`)
    .join(" · ");
  const noNvidia = device === "gpu" && gpuKind === "cuda" && torch != null && !torch.nvidia_gpus;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 backdrop-blur-sm">
      <section
        role="dialog"
        aria-modal="true"
        aria-label="Optional downloads"
        className="max-h-[92vh] w-full max-w-[520px] overflow-y-auto rounded-[12px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]"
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
            short={SHORT_PACKAGES.tokenizer}
            size={tokInstalled ? "" : formatSize(tokMissing.reduce((n, i) => n + i.size, 0))}
            note="Exact token counts and the OpenAI script ban. Otherwise downloads automatically the first time it is needed."
            checked={tokInstalled || choice.tokenizer}
            disabled={tokInstalled || started}
            onChange={(v) => setChoice((c) => ({ ...c, tokenizer: v }))}
            status={tokStatus}
            pct={tokPct}
          />
          {emb.list.length > 0 && (
            <Row
              title="QA sentence embeddings"
              short={SHORT_PACKAGES.embedding}
              size={emb.installed ? "" : formatSize(emb.missingBytes)}
              note="The QA Scanner's silent truncation check compares borderline chapter endings with this model (all-MiniLM-L6-v2), as Glossarion does with sentence-transformers. Without it they are judged by the quick score alone. Uses ONNX Runtime (the Manga row's), fetched the first time the check needs it if it is not there yet."
              checked={emb.installed || choice.embedding}
              disabled={emb.installed || started}
              onChange={(v) => setChoice((c) => ({ ...c, embedding: v }))}
              status={emb.status}
              pct={emb.pct}
            />
          )}
          <Row
            title="Manga (ONNX Runtime + models)"
            short={SHORT_PACKAGES.manga_models}
            size={mangaInstalled || !manga ? "" : formatSize(mangaBytes)}
            note={`Bubble detection and text cleaning on this computer. Needed only for the Manga tab.${device === "gpu" && gpuKind ? ` Runs on the GPU (${gpuKind === "cuda" ? "CUDA" : "CoreML"}) when it can, else the CPU.` : ""}`}
            checked={mangaInstalled || choice.manga}
            disabled={mangaInstalled || !mangaSupported || started}
            onChange={(v) => setChoice((c) => ({ ...c, manga: v }))}
            status={mangaStatus}
            pct={mangaPct}
          />
          <Row
            title="PyTorch"
            short={SHORT_PACKAGES.torch}
            size={torchInstalled || !torchVariant ? "" : formatSize(torchVariant.size)}
            note={torch?.note ?? "PyTorch's C++ runtime (libtorch), loaded at runtime from the data folder."}
            checked={torchInstalled || choice.torch}
            disabled={torchInstalled || !torchSupported || started}
            onChange={(v) => setChoice((c) => ({ ...c, torch: v }))}
            status={torchStatus}
            pct={torchPct}
          >
            {deviceOptions.length > 1 && (
              <div className="mt-2 flex flex-wrap items-center gap-2">
                <Segmented<ComputeDevice> label="CPU or GPU" options={deviceOptions} value={device} onChange={setDevice} disabled={started} />
                <span className="text-[11px] text-muted">Also picks the ONNX Runtime build for Manga.</span>
              </div>
            )}
            {sizeLine && <p className="mt-1 text-[11px] text-muted">{sizeLine}</p>}
            {noNvidia && <p className="mt-1 text-[11px] text-fg/80">No NVIDIA driver found: GPU builds will fall back to the CPU here.</p>}
          </Row>
          <Row
            title="ffmpeg"
            short={SHORT_PACKAGES.ffmpeg}
            size={ffmpegInstalled || !ffmpeg?.supported ? "" : `${formatSize(ffmpeg.size)} download, ${formatSize(ffmpeg.unpacked_bytes)} on disk`}
            note={ffmpeg?.supported ? ffmpeg.note : "Video tools for subtitles in videos and Interactive Images GIFs."}
            checked={ffmpegInstalled || choice.ffmpeg}
            disabled={ffmpegInstalled || !ffmpegSupported || started}
            onChange={(v) => setChoice((c) => ({ ...c, ffmpeg: v }))}
            status={ffmpegStatus}
            pct={ffmpegPct}
          />
          <Row
            title="PDF page renderer"
            short={SHORT_PACKAGES.pdfium}
            size={pdfiumInstalled || !pdfium?.supported ? "" : formatSize(pdfium.size)}
            note={pdfium?.note ?? "Draws PDF pages as images (PDFium): scanned PDFs and the Page Images PDF render mode."}
            checked={pdfiumInstalled || choice.pdfium}
            disabled={pdfiumInstalled || !pdfiumSupported || started}
            onChange={(v) => setChoice((c) => ({ ...c, pdfium: v }))}
            status={pdfiumStatus}
            pct={pdfiumPct}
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
                  onClick={() => {
                    if (!api) return;
                    void api.cancelRuntimeDeps();
                    if (mangaRunning) void api.cancelMangaDeps();
                    if (torchRunning) void api.cancelTorch();
                    if (ffmpegRunning) void api.cancelFfmpeg();
                    if (pdfiumRunning) void api.cancelPdfium();
                  }}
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
