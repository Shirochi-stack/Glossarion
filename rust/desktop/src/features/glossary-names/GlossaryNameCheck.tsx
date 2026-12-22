// The Glossary Name Check's NER pieces (engine name_check.rs) and "Check glossary names in existing output…"
// (PySide6 QA_Scanner_GUI.open_glossary_name_fix_dialog, Flet GlossaryNamesScreen + GlossaryNameFixSheet):
// - the status line under the two toggles (Install / Installing NER… N% + Cancel), and the "Install NER?" prompt
//   when a toggle is turned on while NER is missing (the toggle stays on either way);
// - one review dialog, opened from the Glossary Tools menu, the book menu and the QA Scanner settings.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { create } from "zustand";
import { Download, FileText, Square, X } from "lucide-react";
import { ConfirmModal } from "../../components/controls";
import { Modal } from "../../components/Modal";
import type { GlossaryNameFinding, GlossaryNamePreview, GlossaryNameReview, JobInfo, NerStatus } from "../../lib/api";
import { useWorkspace } from "../../state/workspace";
import { formatMb } from "../manga/format";

/** The two toggles that need NER: the run's check and the QA Scanner's check (they share the settings). */
export const NER_TOGGLE_KEYS = new Set(["glossary_name_check", "qa_scanner_settings.check_glossary_names"]);
export const QA_NAME_CHECK_KEY = "qa_scanner_settings.check_glossary_names";
export const CHECK_EXISTING_LABEL = "Check glossary names in existing output…";
/** The dialog's words are PySide6's (tests/test_glossary_name_check.py keeps them equal): DIALOG_TITLE / DIALOG_HINT. */
export const DIALOG_TITLE = "Check Glossary Names";
export const DIALOG_HINT = "Review every name that differs from the glossary and replace the ones you keep checked. Changed files are backed up first.";
export const REVIEW_INTRO = "Checked rows are replaced with the glossary name. Rows are pre-checked when one close spelling of a character name was found; review the others before checking them. Each changed file is backed up to glossary_name_check_backup first.";
/** After a Stop (glossary_name_check.STOPPED_EARLY / STOPPED_NO_MATCH: PySide6 and Flet say the same). */
export const STOPPED_EARLY = "The check was stopped early, so not everything in this folder was checked. Run it again for the full list.";
export const STOPPED_NO_MATCH = "No names that differ from the glossary were found before the stop.";

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** NER's status; polled while its install runs. */
export function useNerStatus() {
  const api = useWorkspace((s) => s.api);
  const [status, setStatus] = useState<NerStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const call = useCallback(
    async (fn: () => Promise<NerStatus>) => {
      try {
        const st = await fn();
        setStatus(st);
        setError(null);
        return st;
      } catch (e) {
        setError(errText(e));
        return null;
      }
    },
    [],
  );
  const reload = useCallback(() => (api ? call(api.nerStatus) : Promise.resolve(null)), [api, call]);
  const install = useCallback(() => (api ? call(api.installNer) : Promise.resolve(null)), [api, call]);
  const cancel = useCallback(() => (api ? call(api.cancelNer) : Promise.resolve(null)), [api, call]);
  useEffect(() => { void reload(); }, [reload]);
  const running = !!status?.progress.running;
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => { void reload(); }, 700);
    return () => clearInterval(t);
  }, [running, reload]);
  return { status, error, reload, install, cancel };
}

const needsInstall = (st: NerStatus | null) => !!st && (st.state === "no_model" || st.state === "no_runtime");

function installPercent(st: NerStatus): number {
  const { done_bytes, total_bytes } = st.progress;
  return total_bytes > 0 ? Math.min(100, Math.floor((done_bytes / total_bytes) * 100)) : 0;
}

/** "The glossary name check finds names … It needs: ONNX Runtime 1.22.0 (12 MB), NER model (104 MB). PyTorch is not needed." */
export function nerInstallMessage(st: NerStatus): string {
  const items = st.items.filter((i) => !i.installed).map((i) => `${i.name} (${formatMb(i.download_bytes)})`);
  return `The glossary name check finds names with a named-entity model (NER). It needs: ${items.join(", ")}. PyTorch is not needed.`;
}

/** The status line under a NER toggle's label: what is installed, Install, or the install's progress and Cancel. */
export function NerStatusLine({ ner }: { ner: ReturnType<typeof useNerStatus> }) {
  const { status: st, error } = ner;
  if (!st) return error ? <div className="mt-1 text-[12px] text-danger">{error}</div> : null;
  const running = st.progress.running;
  const failed = !running && st.progress.error && !st.progress.cancelled ? st.progress.error : null;
  return (
    <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[12px]" data-ner-status={st.state}>
      {running ? (
        <>
          <span className="font-medium text-fg">Installing NER… {installPercent(st)}%</span>
          <button
            type="button"
            onClick={() => void ner.cancel()}
            className="flex items-center gap-1 rounded-[6px] border border-hairline bg-card px-2 py-0.5 text-[11.5px] font-medium text-fg hover:bg-card-hover"
          >
            <X size={11} /> Cancel
          </button>
        </>
      ) : (
        <>
          <span className={st.state === "ready" ? "text-ok" : "text-muted"}>{st.text}</span>
          {st.state !== "ready" && st.state !== "unsupported" && (
            <button
              type="button"
              onClick={() => void ner.install()}
              className="flex items-center gap-1 rounded-[6px] border border-hairline bg-card px-2 py-0.5 text-[11.5px] font-medium text-fg hover:bg-card-hover"
            >
              <Download size={11} /> Install ({formatMb(st.download_bytes)})
            </button>
          )}
        </>
      )}
      {(failed || error) && <span className="basis-full text-danger">{failed || error}</span>}
    </div>
  );
}

/** "Install NER?" when a NER toggle is turned on while NER is missing; the toggle stays on either way. */
export function NerInstallPrompt({ ner, on }: { ner: ReturnType<typeof useNerStatus>; on: boolean }) {
  const [ask, setAsk] = useState<NerStatus | null>(null);
  const prev = useRef(on);
  const { reload, install } = ner;
  useEffect(() => {
    const was = prev.current;
    prev.current = on;
    if (was || !on) return;
    void reload().then((st) => { if (needsInstall(st)) setAsk(st); });
  }, [on, reload]);
  // portalled: a setting row clips fixed children (content-visibility)
  return createPortal(
    <ConfirmModal
      open={!!ask}
      title="Install NER?"
      message={ask ? nerInstallMessage(ask) : ""}
      confirmLabel="Install"
      cancelLabel="Not now"
      onConfirm={() => { setAsk(null); void install(); }}
      onCancel={() => setAsk(null)}
    />,
    document.body,
  );
}

/** A NER toggle's status line and install prompt (under its label in the setting row). */
export function NerToggleExtras({ on }: { on: boolean }) {
  const ner = useNerStatus();
  return (
    <>
      <NerStatusLine ner={ner} />
      <NerInstallPrompt ner={ner} on={on} />
    </>
  );
}

/** The button row right under the QA Scanner's "Check glossary names with NER" row. */
export function CheckExistingOutputRow() {
  const show = useGlossaryNamesDialog((s) => s.show);
  return (
    <div className="px-5 pb-3.5" data-setting-extra="check-existing-output">
      <button
        type="button"
        onClick={() => show()}
        className="rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
      >
        {CHECK_EXISTING_LABEL}
      </button>
    </div>
  );
}

// -----------------------------------------------------------------------------------------------
// The review dialog
// -----------------------------------------------------------------------------------------------

export const useGlossaryNamesDialog = create<{ open: boolean; bookId: string | null; show: (bookId?: string) => void; close: () => void }>(
  (set) => ({
    open: false,
    bookId: null,
    show: (bookId) => set({ open: true, bookId: bookId ?? null }),
    close: () => set({ open: false }),
  }),
);

/** Mounted once (AppShell): the dialog for whichever entry opened it. */
export function GlossaryNamesDialogHost() {
  const { open, bookId, close } = useGlossaryNamesDialog();
  if (!open) return null;
  return <GlossaryNamesDialog initialBookId={bookId} onClose={close} />;
}

const rowKey = (file: string, f: GlossaryNameFinding) => `${file}\u0000${f.raw}\u0000${f.variants.join("|")}`;
const toReview = (f: GlossaryNameFinding) => f.status === "to review" && f.variants.length > 0;
const DONE_STATES = new Set(["done", "failed", "stopped"]);

function findJob(snap: { current: JobInfo | null; queue: JobInfo[]; history: JobInfo[] }, id: string): JobInfo | undefined {
  return [snap.current, ...snap.queue, ...snap.history].find((j) => j?.id === id) ?? undefined;
}

export function GlossaryNamesDialog({ initialBookId, onClose }: { initialBookId: string | null; onClose: () => void }) {
  const api = useWorkspace((s) => s.api);
  const books = useWorkspace((s) => s.books);
  const activeBookPath = useWorkspace((s) => s.activeBookPath);
  const activeBook = books.find((b) => b.path === activeBookPath || b.source_path === activeBookPath || b.output_folder === activeBookPath);
  const [bookId, setBookId] = useState<string>(initialBookId || activeBook?.id || books[0]?.id || "");
  const [review, setReview] = useState<GlossaryNameReview | null>(null);
  const [checked, setChecked] = useState<Set<string>>(new Set());
  const [selected, setSelected] = useState<string | null>(null);
  const [preview, setPreview] = useState<{ file: string; finding: GlossaryNameFinding; data: GlossaryNamePreview | null; error: string | null } | null>(null);
  const [job, setJob] = useState<JobInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [report, setReport] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const running = !!job && !DONE_STATES.has(job.state);

  const load = useCallback(async () => {
    if (!api || !bookId) return;
    try {
      const { review: r } = await api.glossaryNameReview(bookId);
      setReview(r);
      const next = new Set<string>();
      for (const file of r?.files ?? []) for (const f of file.findings) if (toReview(f) && f.fixable) next.add(rowKey(file.file, f));
      setChecked(next);
      setError(null);
    } catch (e) {
      setError(errText(e));
    }
  }, [api, bookId]);
  useEffect(() => { setReview(null); setSelected(null); setPreview(null); void load(); }, [load]);

  useEffect(() => {
    if (!api || !job || !running) return;
    const t = setInterval(() => {
      void api.jobs().then((snap) => {
        const j = findJob(snap, job.id);
        if (!j) return;
        setJob(j);
        if (DONE_STATES.has(j.state)) {
          if (j.state === "failed" && j.error) setError(j.error);
          void load();
        }
      }).catch(() => undefined);
    }, 700);
    return () => clearInterval(t);
  }, [api, job, running, load]);

  const start = async () => {
    if (!api || !bookId) return;
    setError(null);
    setNotice(null);
    setReport(null);
    try {
      setJob(await api.submitJob("glossary_names", [bookId]));
    } catch (e) {
      setError(errText(e));
    }
  };
  const stop = async () => {
    if (!api || !job) return;
    try { await api.stopJob(job.id); } catch (e) { setError(errText(e)); }
  };
  const items = (review?.files ?? []).flatMap((file) =>
    file.findings.filter((f) => checked.has(rowKey(file.file, f)) && toReview(f)).map((f) => ({ ...f, file: file.file })),
  );
  const setAll = (on: boolean) =>
    setChecked(new Set(on ? (review?.files ?? []).flatMap((file) => file.findings.filter(toReview).map((f) => rowKey(file.file, f))) : []));
  const apply = async () => {
    setConfirming(false);
    if (!api || !items.length) return;
    try {
      const done = await api.applyGlossaryNames(bookId, items);
      const names = done.changed.reduce((n, c) => n + c.replaced, 0);
      setNotice(`Replaced ${names} name(s) in ${done.changed.length} file(s).\nRun a QA scan again to clear these chapters' QA issues.`);
      await load();
    } catch (e) {
      setError(errText(e));
    }
  };
  const openPreview = async (file: string, finding: GlossaryNameFinding) => {
    if (!api) return;
    setSelected(rowKey(file, finding));
    setPreview({ file, finding, data: null, error: null });
    try {
      const data = await api.glossaryNamePreview(bookId, { ...finding, file });
      setPreview((p) => (p && p.file === file && p.finding === finding ? { ...p, data } : p));
    } catch (e) {
      setPreview((p) => (p && p.file === file && p.finding === finding ? { ...p, error: errText(e) } : p));
    }
  };
  const openReport = async () => {
    if (!api) return;
    try { setReport((await api.glossaryNameReport(bookId)).html); } catch (e) { setError(errText(e)); }
  };

  const rows = review?.files ?? [];
  const toFix = useMemo(() => rows.map((file) => file.findings.filter(toReview).length).filter((n) => n > 0), [rows]);
  const nToFix = toFix.reduce((n, count) => n + count, 0);
  const total = job?.progress?.total ?? 0;
  const pct = job?.progress?.total ? Math.round(((job.progress.completed ?? 0) / job.progress.total) * 100) : 0;
  const btn = "rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";

  return (
    <>
    <Modal onClose={onClose} label={DIALOG_TITLE} maxWidth={760} className="flex max-h-[82vh] flex-col rounded-[12px] border border-[var(--hairline-strong)] bg-popover shadow-[var(--shadow)]">
      <div className="border-b border-hairline px-5 py-4">
        <h3 className="text-[15px] font-semibold tracking-[-0.015em] text-fg">{DIALOG_TITLE}</h3>
        <div className="mt-2 flex flex-wrap items-center gap-2">
          <select
            aria-label="Book"
            value={bookId}
            disabled={running}
            onChange={(e) => setBookId(e.target.value)}
            className="h-8 min-w-0 max-w-[360px] flex-1 rounded-[7px] border border-hairline bg-card px-2 text-[12.5px] text-fg"
          >
            {!books.some((b) => b.id === bookId) && bookId && <option value={bookId}>{bookId}</option>}
            {books.map((b) => (
              <option key={b.id} value={b.id}>{b.title || b.name}</option>
            ))}
          </select>
          {running ? (
            <button type="button" onClick={() => void stop()} className={`${btn} flex items-center gap-1`}>
              <Square size={11} /> Stop
            </button>
          ) : (
            <button type="button" disabled={!bookId} onClick={() => void start()} className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40">
              Check glossary names
            </button>
          )}
        </div>
        {review?.stopped && !running && report === null && (
          <div role="status" className="mt-1.5 text-[12px] font-medium text-warn">{STOPPED_EARLY}</div>
        )}
        {nToFix > 0 && !running && report === null && (
          <div className="mt-1.5 text-[12px] text-muted">
            <div className="text-fg">{`${nToFix} name(s) in ${toFix.length} file(s) differ from glossary.csv.`}</div>
            {REVIEW_INTRO}
          </div>
        )}
        {running && (
          <div className="mt-2.5" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
            <div className="mb-1 text-[12px] text-muted">
              {total ? `Checking chapter ${Math.min((job?.progress?.completed ?? 0) + 1, total)} of ${total}...` : "Checking glossary names..."}
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-[var(--hairline-strong)]">
              <div className="h-full bg-accent transition-[width]" style={{ width: `${pct}%` }} />
            </div>
          </div>
        )}
        {error && <div className="mt-2 text-[12px] text-danger">{error}</div>}
        {notice && <div className="mt-2 whitespace-pre-line text-[12px] text-ok">{notice}</div>}
      </div>

      <div className="min-h-[200px] flex-1 overflow-auto px-5 py-3">
        {report !== null ? (
          <iframe title="Glossary name check report" srcDoc={report} sandbox="" className="h-[52vh] w-full rounded-[8px] border border-hairline bg-[#1e1e1e]" />
        ) : !review ? (
          <div className="py-8 text-center text-[12.5px] text-muted">{running ? "" : DIALOG_HINT}</div>
        ) : review.problem ? (
          <div className="py-8 text-center text-[12.5px] text-muted">{review.problem}</div>
        ) : rows.length === 0 ? (
          <div className="py-8 text-center text-[12.5px] text-muted">
            {review.stopped ? STOPPED_NO_MATCH : "Every glossary name in this folder matches the glossary."}
          </div>
        ) : (
          <div className="flex flex-col gap-3">
            {rows.map((file) => (
              <div key={file.file}>
                <div className="mb-1 text-[11.5px] font-semibold text-muted">{file.file}</div>
                {file.findings.map((f) => {
                  const k = rowKey(file.file, f);
                  const can = toReview(f);
                  return (
                    <div
                      key={k}
                      className={`flex items-start gap-2.5 rounded-[7px] px-2 py-1.5 ${selected === k ? "bg-card-hover" : "hover:bg-card-hover"}`}
                    >
                      <input
                        type="checkbox"
                        aria-label={`Fix ${f.variants.join(" / ")} in ${file.file}`}
                        disabled={!can || running}
                        checked={can && checked.has(k)}
                        onChange={(e) => {
                          const next = new Set(checked);
                          if (e.target.checked) next.add(k); else next.delete(k);
                          setChecked(next);
                        }}
                        className="mt-0.5"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="text-[13px] text-fg">
                          <b>{f.variants.join(" / ")}</b> → <b>{f.expected}</b>
                        </div>
                        <div className="text-[11.5px] text-muted">
                          {f.raw} · {f.entry_type} · ×{f.occurrences}{f.fixable ? "" : " · check before fixing"}
                        </div>
                      </div>
                      <button
                        type="button"
                        title="Preview"
                        aria-label={`Preview ${f.variants.join(" / ")} in ${file.file}`}
                        onClick={() => void openPreview(file.file, f)}
                        className="rounded-[6px] px-1.5 py-0.5 text-[13px] hover:bg-[var(--hairline)]"
                      >
                        👁
                      </button>
                      <span className={`whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] ${f.status === "to review" ? "bg-[#5a3d12] text-[#ffd28a]" : "bg-[#1f4d2b] text-[#9be3ae]"}`}>
                        {f.status}
                      </span>
                    </div>
                  );
                })}
              </div>
            ))}
          </div>
        )}
      </div>

      {report === null && preview && <PreviewPanel preview={preview} onClose={() => { setPreview(null); setSelected(null); }} />}

      <div className="flex items-center justify-end gap-2 border-t border-hairline px-5 py-3">
        {report !== null ? (
          <button type="button" onClick={() => setReport(null)} className={btn}>Back to the names</button>
        ) : (
          <>
            <button type="button" disabled={!nToFix || running} onClick={() => setAll(true)} className={btn}>Check all</button>
            <button type="button" disabled={!nToFix || running} onClick={() => setAll(false)} className={`${btn} mr-auto`}>Uncheck all</button>
            <button type="button" disabled={!items.length || running} onClick={() => setConfirming(true)} className="rounded-[7px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40">
              Apply checked
            </button>
            <button type="button" disabled={!review?.report || running} onClick={() => void openReport()} className={`${btn} flex items-center gap-1`}>
              <FileText size={12} /> Open report
            </button>
          </>
        )}
        <button type="button" onClick={onClose} className={btn}>Close</button>
      </div>
    </Modal>
    <ConfirmModal
      open={confirming}
      title={DIALOG_TITLE}
      message={`Replace the checked names in ${new Set(items.map((i) => i.file)).size} file(s)?\nThe original files are backed up to glossary_name_check_backup.`}
      confirmLabel="Yes"
      cancelLabel="No"
      onConfirm={() => void apply()}
      onCancel={() => setConfirming(false)}
    />
    </>
  );
}

function Snippets({ label, snippets }: { label: string; snippets: [string, string, string][] }) {
  return (
    <section aria-label={label} className="mb-2.5">
      <div className="mb-1 text-[11px] font-semibold uppercase tracking-wider text-muted">{label}</div>
      {snippets.length === 0 ? (
        <div className="text-[12.5px] text-muted">No matching text found.</div>
      ) : (
        snippets.map((s, i) => (
          <div key={i} className="mb-1 text-[12.5px] leading-relaxed text-fg/85">
            {s[0]}<mark className="rounded-[3px] bg-[#6b4e16] px-0.5 font-semibold text-white">{s[1]}</mark>{s[2]}
          </div>
        ))
      )}
    </section>
  );
}

/** A finding's Preview (PySide6 / Flet): where the variants are in the translation and the raw name in the source chapter. */
function PreviewPanel({ preview, onClose }: {
  preview: { file: string; finding: GlossaryNameFinding; data: GlossaryNamePreview | null; error: string | null };
  onClose: () => void;
}) {
  const { file, finding: f, data, error } = preview;
  return (
    <div className="max-h-[34vh] overflow-auto border-t border-hairline px-5 py-3" aria-label="Preview">
      <div className="mb-2 flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="text-[13px] font-semibold text-fg">Preview — {file}</div>
          <div className="text-[12.5px] text-fg">{f.variants.join(" / ")} → {f.expected}</div>
          <div className="text-[11.5px] text-muted">{f.raw} · {f.entry_type} · {f.origin || "Book glossary"}</div>
        </div>
        <button type="button" aria-label="Close preview" onClick={onClose} className="rounded-[6px] border border-hairline bg-card px-2 py-0.5 text-[11.5px] text-fg hover:bg-card-hover">
          Close
        </button>
      </div>
      {error ? (
        <div className="text-[12px] text-danger">Could not open the preview: {error}</div>
      ) : !data ? (
        <div className="text-[12px] text-muted">Loading…</div>
      ) : (
        <>
          <Snippets label="In the translation" snippets={data.translation} />
          {data.source && <Snippets label="In the raw source chapter" snippets={data.source} />}
        </>
      )}
    </div>
  );
}