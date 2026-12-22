// A video's page of the Progress Manager (PySide6 VideoPage): its subtitles, the audio parts, the languages and the
// output, with what can be done again. The batches of a language are that language's own progress page.
import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Clapperboard, Clock, FolderOpen, Mic, RotateCcw, ScanText } from "lucide-react";
import type { VideoProgress, VideoStage } from "../../lib/api";
import { openFile, revealPath } from "../../lib/platform";
import { useWorkspace } from "../../state/workspace";

const idOf = (row: VideoStage) => `${row.kind}:${row.key}`;
const columns = "grid grid-cols-[36px_minmax(0,1.6fr)_150px_minmax(0,1.4fr)] px-4";
const button =
  "flex items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

function StatusChip({ row }: { row: VideoStage }) {
  const waits = row.status === "pending" || row.status === "in progress";
  const tone = row.status === "failed" ? "bg-danger/15 text-danger" : waits ? "bg-warn/15 text-warn" : "bg-ok/15 text-ok";
  const Icon = row.status === "failed" ? AlertCircle : waits ? Clock : CheckCircle2;
  return (
    <span className={`inline-flex items-center gap-1 whitespace-nowrap rounded-full px-2.5 py-0.5 text-[11.5px] font-medium ${tone}`}>
      <Icon size={11} /> {row.text}
    </span>
  );
}

export function VideoPage({ book, video, onChanged }: { book: string; video: VideoProgress | null; onChanged: () => void }) {
  const api = useWorkspace((s) => s.api);
  const running = useWorkspace((s) => Boolean(s.currentJob));
  const [selected, setSelected] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const rows = video?.stages ?? [];
  useEffect(() => {
    setSelected([]);
    setNotice("");
  }, [book]);

  const picked = (kind: string) => rows.filter((r) => r.kind === kind && selected.includes(idOf(r)));
  const run = async (work: () => Promise<unknown>, done: string) => {
    setBusy(true);
    try {
      await work();
      setNotice(done);
    } catch (e) {
      setNotice(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      onChanged();
    }
  };
  const parts = picked("part");
  const languages = picked("language");
  const idle = Boolean(api) && !busy && !running;

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-7 py-4">
        <div className="min-w-0">
          <h1 className="text-[22px] font-semibold tracking-[-0.025em] text-fg">Progress Manager</h1>
          <div className="mt-0.5 truncate text-[12.5px] text-muted">{book}</div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {video?.folder && (
            <button type="button" onClick={() => void revealPath(video.folder)} className={button}>
              <FolderOpen size={14} /> Open Folder
            </button>
          )}
          <button
            type="button"
            disabled={!idle || parts.length === 0}
            title="The next run sends the selected audio parts again and translates the batches they cover."
            onClick={() =>
              void run(
                () => api!.retranscribeVideo(book, parts.map((r) => Number(r.key))),
                `${parts.map((r) => r.label).join(", ")}: waiting for the next run.`,
              )
            }
            className={button}
          >
            <Mic size={13} /> Transcribe Again ({parts.length})
          </button>
          {rows.some((r) => r.kind === "pictures") && (
            <button
              type="button"
              disabled={!idle}
              title="The next run reads the subtitle pictures again, with the OCR settings of now, and translates the lines that changed."
              onClick={() => void run(() => api!.rereadVideo(book), "Subtitle pictures: waiting for the next run.")}
              className={button}
            >
              <ScanText size={13} /> Read the Pictures Again
            </button>
          )}
          <button
            type="button"
            disabled={!idle || languages.length === 0}
            title="The next run translates the selected languages again from the first line."
            onClick={() =>
              void run(async () => {
                for (const row of languages) await api!.retranslateVideo(book, String(row.key));
              }, `${languages.map((r) => r.label).join(", ")}: waiting for the next run.`)
            }
            className={button}
          >
            <RotateCcw size={13} /> Retranslate Language ({languages.length})
          </button>
          <button
            type="button"
            disabled={!idle || !rows.some((r) => r.kind === "language" && r.status === "done")}
            title="Adds the finished languages to a new copy of the video now, without translating."
            onClick={() => void run(() => api!.videoOutput(book), "")}
            className={button}
          >
            <Clapperboard size={13} /> Make the Output Again
          </button>
        </div>
      </header>
      {notice && (
        <div className="border-b border-accent/25 bg-accent-soft px-7 py-2 text-[12.5px] font-medium text-accent">{notice}</div>
      )}
      <div className="flex-1 overflow-y-auto px-7 py-4">
        {rows.length === 0 ? (
          <div className="flex h-full items-center justify-center text-[14px] font-medium text-fg">
            {video && "This video has not been translated yet."}
          </div>
        ) : (
          <div className="surface-card w-full overflow-hidden rounded-[12px]">
            <div className={`${columns} border-b border-hairline bg-field py-2 text-[11px] font-semibold uppercase tracking-wider text-muted`}>
              <span />
              <span>Step</span>
              <span>Status</span>
              <span>Details</span>
            </div>
            <div className="divide-y divide-[var(--hairline)]">
              {rows.map((row) => {
                const id = idOf(row);
                const on = selected.includes(id);
                const selectable = row.kind === "part" || row.kind === "language";
                const toggle = () =>
                  selectable && setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]));
                return (
                  <div
                    key={id}
                    onClick={toggle}
                    className={`${columns} items-center py-3 text-[13px] ${on ? "bg-accent-soft" : "hover:bg-card-hover"}`}
                  >
                    {selectable ? (
                      <input
                        type="checkbox"
                        aria-label={row.label}
                        checked={on}
                        onChange={toggle}
                        onClick={(e) => e.stopPropagation()}
                        className="h-4 w-4 accent-[var(--accent)]"
                      />
                    ) : (
                      <span />
                    )}
                    <span className={`truncate pr-3 font-medium text-fg ${row.kind === "part" || row.kind === "pictures" ? "pl-5" : ""}`}>{row.label}</span>
                    <span>
                      <StatusChip row={row} />
                    </span>
                    {row.path ? (
                      <button
                        type="button"
                        title={`Open ${row.detail}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          void openFile(row.path!);
                        }}
                        className="truncate text-left text-[12px] text-accent hover:underline"
                      >
                        {row.detail}
                      </button>
                    ) : (
                      <span className="break-words text-[12px] text-muted">{row.detail}</span>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
