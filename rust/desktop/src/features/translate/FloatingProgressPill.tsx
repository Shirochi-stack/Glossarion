import { Maximize2, Pause, Play, Square, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useWorkspace } from "../../state/workspace";

export function FloatingProgressPill({ standalone = false, onClose }: { standalone?: boolean; onClose?: () => void }) {
  const { books, activeBookPath, currentJob, stopJob, setWorkspace, setPillVisible } = useWorkspace(
    useShallow((s) => ({
      books: s.books,
      activeBookPath: s.activeBookPath,
      currentJob: s.currentJob,
      stopJob: s.stopJob,
      setWorkspace: s.setWorkspace,
      setPillVisible: s.setPillVisible,
    })),
  );
  const book = books.find((b) => b.path === activeBookPath || b.output_folder === activeBookPath) ?? books[0];
  const total = currentJob?.progress?.total || book?.total_chapters || 0;
  const done = currentJob?.progress?.completed ?? book?.completed_chapters ?? 0;
  const pct = total > 0 ? Math.min(100, Math.round((done / total) * 1000) / 10) : 0;
  const isRunning = !!currentJob && ["queued", "running", "waiting", "stopping"].includes(currentJob.state);

  return (
    <div
      data-tauri-drag-region={standalone ? true : undefined}
      className={`flex items-center gap-3 rounded-full border border-hairline-strong bg-sidebar px-3.5 py-2 shadow-[var(--shadow)] backdrop-blur-2xl ${
        standalone ? "h-full w-full" : "fixed bottom-4 left-1/2 z-50 -translate-x-1/2"
      }`}
    >
      <img src="/favicon.png" alt="" width={22} height={22} className="shrink-0 rounded" draggable={false} />
      <div className="min-w-[160px] text-[12.5px] font-medium text-fg tabular-nums">
        {total > 0 ? `Chapter ${done} / ${total} · ${pct}%` : book?.title || "Glossarion Idle"}
      </div>
      {isRunning ? (
        <button
          aria-label="Stop translation"
          onClick={() => void stopJob(false)}
          className="rounded-full bg-[var(--hairline)] p-1.5 text-fg hover:bg-danger hover:text-white"
        >
          {currentJob?.state === "stopping" ? <Square size={12} /> : <Pause size={12} />}
        </button>
      ) : (
        <button
          aria-label="Open Translate"
          onClick={() => setWorkspace("translate")}
          className="rounded-full bg-[var(--hairline)] p-1.5 text-fg hover:bg-ok hover:text-white"
        >
          <Play size={12} />
        </button>
      )}
      {!standalone && (
        <>
          <button
            aria-label="Expand workspace"
            onClick={() => setWorkspace("translate")}
            className="rounded-full p-1 text-muted hover:text-fg"
          >
            <Maximize2 size={13} />
          </button>
          <button
            aria-label="Hide progress pill"
            onClick={() => (onClose ? onClose() : setPillVisible(false))}
            className="rounded-full p-1 text-muted hover:text-fg"
          >
            <X size={13} />
          </button>
        </>
      )}
    </div>
  );
}
