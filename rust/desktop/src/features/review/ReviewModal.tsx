// "Generate Review" (review_dialog.py): pick the books, the review options and the prompts, run the
// "review" job and save, delete or restore the review file.
import { useCallback, useEffect, useMemo, useState } from "react";
import { ConfirmModal, Toggle } from "../../components/controls";
import { Modal } from "../../components/Modal";
import type { ReviewState } from "../../lib/api";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import {
  activePrompt, baseName, orderVolumes, promptToStore, showReviewAll, startLabel, tokensLabel,
} from "./reviewSelection";

const flag = (v: unknown, fallback: boolean) => (typeof v === "boolean" ? v : fallback);

type Confirm = { title: string; message: string; label: string; run: () => void } | null;

export function ReviewModal({ onClose }: { onClose: () => void }) {
  const api = useWorkspace((s) => s.api);
  const books = useWorkspace((s) => s.books);
  const activeBookPath = useWorkspace((s) => s.activeBookPath);
  const runJob = useWorkspace((s) => s.runJob);
  const currentJob = useWorkspace((s) => s.currentJob);
  const config = useSettings((s) => s.config);
  const setValue = useSettings((s) => s.setValue);

  const [selected, setSelected] = useState<string[]>(() => {
    const active = books.find((b) => b.path === activeBookPath || b.source_path === activeBookPath);
    return active ? [active.id] : books.length ? [books[0].id] : [];
  });
  const [state, setState] = useState<ReviewState | null>(null);
  const [draft, setDraft] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [finalOpen, setFinalOpen] = useState(false);
  const [confirm, setConfirm] = useState<Confirm>(null);

  const spoiler = flag(config.review_spoiler_mode, false);
  const chunkMode = flag(config.review_chunk_mode, false);
  const wrap = flag(config.review_chunk_wrap, true);
  const volumeMode = flag(config.review_volume_mode, false);

  const ordered = useMemo(
    () => orderVolumes(books.filter((b) => selected.includes(b.id)).map((b) => ({ ...b, path: b.source_path || b.path }))),
    [books, selected],
  );
  const inputs = useMemo(() => ordered.map((b) => b.id), [ordered]);
  const inputsKey = inputs.join("\n");
  const running = !!currentJob && ["queued", "running", "waiting", "stopping"].includes(currentJob.state);
  const reviewRunning = running && currentJob?.kind === "review";

  const apply = useCallback((s: ReviewState) => {
    setState((prev) => ({ ...s, tokens: s.tokens ?? prev?.tokens ?? null }));
    setDraft(s.text ?? "");
  }, []);

  const load = useCallback(async () => {
    if (!api || !inputs.length) {
      setState(null);
      setDraft("");
      return;
    }
    setError("");
    try {
      apply(await api.reviewState(inputs, true));
    } catch (e) {
      setError(String((e as Error)?.message ?? e));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, inputsKey, volumeMode, apply]);

  useEffect(() => {
    void load();
  }, [load]);

  // A finished review run shows the new review.
  const jobState = currentJob?.kind === "review" ? currentJob.state : "";
  useEffect(() => {
    if (jobState === "done" || jobState === "stopped" || jobState === "failed") void load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobState]);

  const flash = (text: string) => {
    setNotice(text);
    window.setTimeout(() => setNotice(""), 1500);
  };

  const start = (all: boolean) => {
    const go = () => void runJob("review", inputs, { all });
    if (all && showReviewAll(inputs.length, volumeMode)) {
      setConfirm({
        title: "Generate All Reviews",
        message: `Generate reviews for all ${inputs.length} EPUBs?\n\nThis will process each EPUB and save the review automatically.`,
        label: "Yes",
        run: go,
      });
    } else if (state?.text != null) {
      setConfirm({
        title: "Overwrite Review?",
        message: "A review is already displayed in the output.\nStarting a new review will replace it.\n\nContinue?",
        label: "Yes",
        run: go,
      });
    } else {
      go();
    }
  };

  const save = async () => {
    if (!api) return;
    try {
      apply(await api.reviewSave(inputs, draft));
      flash("✅ Saved!");
    } catch (e) {
      setError(String((e as Error)?.message ?? e));
    }
  };

  const del = async () => {
    if (!api) return;
    if (state?.text == null) {
      flash("📭 No Review");
      return;
    }
    try {
      apply(await api.reviewDelete(inputs));
    } catch (e) {
      setError(String((e as Error)?.message ?? e));
    }
  };

  const restore = () => {
    if (!api || !state?.latest_backup) return;
    const go = async () => {
      try {
        apply(await api.reviewRestore(inputs));
      } catch (e) {
        setError(String((e as Error)?.message ?? e));
      }
    };
    if (state.text != null) {
      setConfirm({
        title: "Restore Backup",
        message: `Your current review will be overwritten.\n\nRestoring will replace it with the previous backup:\n${state.latest_backup}\n\nAre you sure you want to restore?`,
        label: "Restore",
        run: () => void go(),
      });
    } else {
      void go();
    }
  };

  const systemDefault = state?.default_system_prompt ?? "";
  const finalDefault = state?.default_final_prompt ?? "";
  const systemPrompt = activePrompt(config.review_system_prompt, systemDefault);
  const finalPrompt = activePrompt(config.review_final_prompt, finalDefault);

  const toggleBook = (id: string) =>
    setSelected((cur) => (cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]));

  const title = volumeMode && ordered.length > 1
    ? `Generate Review — Volume Mode (${ordered.length} files)`
    : `Generate Review — ${ordered[0] ? baseName(ordered[0].path) : ""}`;

  const btn = "rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-45";

  return (
    <Modal
      label="Generate Review"
      onClose={onClose}
      maxWidth={980}
      maxHeight={860}
      fill
      className="relative flex flex-col gap-3 rounded-[14px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]"
    >
      <div className="flex items-center justify-between gap-3">
        <h2 className="truncate text-[15px] font-semibold text-fg" data-testid="review-title">{title}</h2>
        <button type="button" className={btn} onClick={onClose}>Close</button>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-[230px_1fr] gap-3">
        <div className="flex min-h-0 flex-col gap-1 overflow-y-auto rounded-[10px] border border-hairline p-2" aria-label="Books">
          {books.map((b) => (
            <label key={b.id} className="flex cursor-pointer items-center gap-2 rounded-[6px] px-1.5 py-1 text-[12.5px] hover:bg-card-hover" title={b.source_path || b.path}>
              <input type="checkbox" checked={selected.includes(b.id)} onChange={() => toggleBook(b.id)} />
              <span className="truncate">{b.title || baseName(b.source_path || b.path)}</span>
            </label>
          ))}
          {volumeMode && ordered.length > 1 && (
            <div className="mt-2 border-t border-hairline pt-2 text-[11.5px] text-muted">
              {ordered.map((b, i) => <div key={b.id} className="truncate">{i + 1}. {baseName(b.path)}</div>)}
            </div>
          )}
        </div>

        <div className="flex min-h-0 flex-col gap-2">
          <textarea
            aria-label="Review prompt"
            className="h-28 shrink-0 resize-y rounded-[10px] border border-hairline bg-card p-2.5 font-mono text-[12px] text-fg"
            placeholder="Enter the system prompt for the review..."
            value={systemPrompt}
            onChange={(e) => setValue("review_system_prompt", promptToStore(e.target.value, systemDefault))}
          />
          <textarea
            aria-label="Review output"
            className="min-h-0 flex-1 resize-none rounded-[10px] border border-hairline bg-card p-2.5 text-[13px] text-fg"
            placeholder="Generated review will appear here..."
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[12.5px]">
        <span className="flex items-center gap-2" title={"When enabled, includes both the first and last chapters (50/50 split) for a comprehensive review.\nWhen disabled, only sends chapters from the beginning."}>
          <Toggle label="50/50 Split Mode" checked={spoiler} onChange={(v) => setValue("review_spoiler_mode", v)} />50/50 Split Mode
        </span>
        <span className="flex items-center gap-2" title={"When enabled, splits the book into multiple chunks and reviews each\nseparately, then sends a Final Review prompt to synthesize all chunk\nreviews into one comprehensive review.\n\nThis allows reviewing the ENTIRE book regardless of token limits.\nWorks with Spoiler Mode enabled (spoiler logic applies per-chunk)."}>
          <Toggle label="Full Review Mode" checked={chunkMode} onChange={(v) => setValue("review_chunk_mode", v)} />Full Review Mode
        </span>
        <span className="flex items-center gap-2" title={"Treat all selected files as one continuous book and generate one review.\nFiles start in numerical filename order (for example, Volume 2 before Volume 10).\nThe combined review is saved in every volume under review/combined_review/."}>
          <Toggle label="Volume Mode" checked={volumeMode} onChange={(v) => setValue("review_volume_mode", v)} />Volume Mode
        </span>
        {chunkMode && (
          <>
            <span className="flex items-center gap-2" title={"When enabled, each chunk review is wrapped with header/footer markers\nindicating the chapter range (e.g. === CHUNK REVIEW: ch1 → ch5 ===).\nDisable to send raw chunk reviews without markers."}>
              <Toggle label="Wrap Chunks" checked={wrap} onChange={(v) => setValue("review_chunk_wrap", v)} />Wrap Chunks
            </span>
            <button type="button" className={btn} title="Edit the Final Review synthesis prompt used in Chunk Mode" onClick={() => setFinalOpen((o) => !o)}>
              📝 Final Prompt
            </button>
          </>
        )}
        <span className="text-muted" data-testid="review-tokens">{inputs.length ? tokensLabel(state?.tokens) : ""}</span>
      </div>

      {chunkMode && finalOpen && (
        <div className="flex flex-col gap-1.5">
          <textarea
            aria-label="Final review prompt"
            className="h-36 resize-y rounded-[10px] border border-hairline bg-card p-2.5 font-mono text-[12px] text-fg"
            placeholder="Enter the final review synthesis prompt..."
            value={finalPrompt}
            onChange={(e) => setValue("review_final_prompt", promptToStore(e.target.value, finalDefault))}
          />
          <div>
            <button type="button" className={btn} onClick={() => setValue("review_final_prompt", "")}>↺ Reset to Default</button>
          </div>
        </div>
      )}

      {error && <div className="text-[12px] text-danger">{error}</div>}

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={!inputs.length || running}
          onClick={() => start(false)}
          className="rounded-[7px] bg-accent px-4 py-1.5 text-[12.5px] font-semibold text-white disabled:opacity-45"
        >
          {startLabel(volumeMode && inputs.length > 1)}
        </button>
        {showReviewAll(inputs.length, volumeMode) && (
          <button
            type="button"
            disabled={running}
            onClick={() => start(true)}
            title="Generate reviews for all selected EPUBs"
            className="rounded-[7px] bg-[#6f42c1] px-4 py-1.5 text-[12.5px] font-semibold text-white disabled:opacity-45"
          >
            📚 Review all Files
          </button>
        )}
        {reviewRunning && <span className="text-[12px] text-muted">{currentJob?.phase}…</span>}
        <div className="flex-1" />
        {notice && <span className="text-[12px] text-muted">{notice}</span>}
        <button type="button" className={btn} disabled={!inputs.length} onClick={() => void save()}>💾 Save</button>
        <button type="button" className={btn} disabled={!inputs.length} onClick={() => void del()}>🗑️ Delete</button>
        {state?.latest_backup && (
          <button type="button" className={btn} onClick={restore}>↩️ Restore</button>
        )}
      </div>

      <ConfirmModal
        open={!!confirm}
        title={confirm?.title ?? ""}
        message={confirm?.message ?? ""}
        confirmLabel={confirm?.label ?? "Yes"}
        onConfirm={() => {
          const c = confirm;
          setConfirm(null);
          c?.run();
        }}
        onCancel={() => setConfirm(null)}
      />
    </Modal>
  );
}
