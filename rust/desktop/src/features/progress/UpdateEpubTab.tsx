import { memo, useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, FilePlus2, RefreshCw } from "lucide-react";
import type { Api, BookCard, SourceUpdateComparison, SourceUpdateFileRow } from "../../lib/api";
import { errorText, pickNewEpub, useUpdateEpub } from "../library/UpdateEpub";

/** The "+ Update EPUB" Progress Manager tab (PySide6 / Flet: src/source_update.py, same words). */
export const UPDATE_TAB_TITLE = "+ Update EPUB";
export const UPDATE_TAB_PICK = "Pick new EPUB…";
export const UPDATE_TAB_CURRENT = "Current";
export const UPDATE_TAB_AFTER = "After update";
export const UPDATE_TAB_LOADING = "Reading the EPUB files…";
/** The Halgakos icon (src/halgakos.ico as a PNG in public/). */
export const HALGAKOS_ICON = "/halgakos.png";

/** Row colours: green new, orange overwritten (warning), red deleted; anything else the default. */
export const STATUS_COLOURS: Record<string, string> = {
  new: "#2e9e44",
  overwritten: "#e8890c",
  deleted: "#d93a3a",
};

/** The loading bar shown until the comparison answers: the Halgakos icon over an indeterminate bar. */
export function HalgakosLoading({ text = UPDATE_TAB_LOADING }: { text?: string }) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-3 py-10" data-testid="update-epub-loading">
      <img src={HALGAKOS_ICON} alt="" aria-hidden="true" className="h-20 w-auto animate-[spin_2.4s_linear_infinite] select-none" draggable={false} />
      <div
        role="progressbar"
        aria-label={text}
        className="h-1.5 w-56 overflow-hidden rounded-full bg-[var(--hairline)]"
      >
        <div className="h-full w-full animate-pulse rounded-full bg-accent" />
      </div>
      <div className="text-[12.5px] text-muted">{text}</div>
    </div>
  );
}

const FileRowView = memo(function FileRowView({
  row,
  statusLabel,
}: {
  row: SourceUpdateFileRow;
  statusLabel: (raw?: string) => string;
}) {
  const colour = STATUS_COLOURS[row.status];
  const tip = [row.name, row.counterpart && row.counterpart !== row.name ? `↔ ${row.counterpart}` : "", row.status]
    .filter(Boolean)
    .join("\n");
  return (
    <div
      data-status={row.status || undefined}
      title={tip}
      className="grid grid-cols-[44px_1fr_auto] items-center gap-2 px-3 py-1.5 text-[12.5px]"
      style={colour ? { color: colour, backgroundColor: `${colour}14` } : undefined}
    >
      <span className="font-mono text-[11px] tabular-nums opacity-70">{row.position + 1}</span>
      <span className={`truncate font-mono ${colour ? "font-medium" : "text-fg"}`}>{row.name}</span>
      <span className="flex items-center gap-1.5 whitespace-nowrap text-[11px]">
        {row.translation && <span className={colour ? "" : "text-muted"}>{statusLabel(row.translation)}</span>}
        {colour && (
          <span className="rounded-full px-1.5 py-px font-semibold" style={{ backgroundColor: `${colour}26` }}>
            {row.status}
          </span>
        )}
      </span>
    </div>
  );
});

function Panel({
  title,
  rows,
  empty,
  statusLabel,
}: {
  title: string;
  rows: SourceUpdateFileRow[];
  empty: string;
  statusLabel: (raw?: string) => string;
}) {
  return (
    <section aria-label={title} className="surface-card flex min-h-0 flex-col overflow-hidden rounded-[12px]">
      <div className="flex items-center justify-between border-b border-hairline bg-field px-3 py-2 text-[11px] font-semibold uppercase tracking-wider text-muted">
        <span>{title}</span>
        <span className="font-mono tabular-nums">{rows.length}</span>
      </div>
      <div className="min-h-0 flex-1 divide-y divide-[var(--hairline)] overflow-y-auto">
        {rows.length === 0 ? (
          <div className="px-3 py-6 text-center text-[12.5px] text-muted">{empty}</div>
        ) : (
          rows.map((r) => <FileRowView key={`${r.position}:${r.name}`} row={r} statusLabel={statusLabel} />)
        )}
      </div>
    </section>
  );
}

/**
 * Two panels: the current source EPUB's HTML files and, after "Pick new EPUB…", the new one's, coloured
 * new / overwritten / deleted. The engine reads the EPUBs (`/api/library/update-source/compare`), so the
 * UI only waits behind the Halgakos loading bar. Update applies it through the shared Update EPUB flow.
 */
export function UpdateEpubTab({
  api,
  book,
  statusLabel,
}: {
  api: Api;
  book: BookCard;
  statusLabel: (raw?: string) => string;
}) {
  const [comparison, setComparison] = useState<SourceUpdateComparison | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const seqRef = useRef(0);

  const loadCurrent = useCallback(() => {
    const seq = ++seqRef.current;
    setLoading(true);
    setError("");
    api
      .compareSourceUpdate(book.id)
      .then((res) => {
        if (seq === seqRef.current) setComparison(res.comparison);
      })
      .catch((e) => {
        if (seq !== seqRef.current) return;
        setComparison(null);
        setError(errorText(e));
      })
      .finally(() => {
        if (seq === seqRef.current) setLoading(false);
      });
  }, [api, book.id]);

  const flow = useUpdateEpub(api, loadCurrent);

  useEffect(() => {
    loadCurrent();
  }, [loadCurrent]);

  const pick = useCallback(() => {
    void (async () => {
      // The refusals before the picker (a running job, a missing source), as the Update EPUB flow.
      try {
        await api.planSourceUpdate(book.id);
      } catch (e) {
        flow.warn(errorText(e));
        return;
      }
      const newPath = await pickNewEpub(book);
      if (!newPath) return;
      const seq = ++seqRef.current;
      setLoading(true);
      let failed = false;
      try {
        const res = await api.compareSourceUpdate(book.id, newPath);
        if (seq === seqRef.current) setComparison(res.comparison);
      } catch (e) {
        if (seq === seqRef.current) {
          failed = true;
          flow.warn(errorText(e));
        }
      } finally {
        if (seq === seqRef.current) setLoading(false);
      }
      // a refused pick goes back to the Current panel (no earlier pick's plan left to apply)
      if (failed) loadCurrent();
    })();
  }, [api, book, flow.warn, loadCurrent]);

  const plan = comparison?.plan ?? null;
  const update = () => {
    if (comparison && plan) flow.confirm(book, plan, comparison.confirm_text);
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 px-7 py-4">
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={loading || flow.busy}
          onClick={pick}
          className="flex items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
        >
          <FilePlus2 size={13} /> {UPDATE_TAB_PICK}
        </button>
        <button
          type="button"
          disabled={loading || flow.busy || !plan}
          onClick={update}
          className="flex items-center gap-1.5 rounded-[8px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
        >
          <RefreshCw size={13} className={flow.busy ? "animate-spin" : ""} /> Update
        </button>
        {comparison?.counts_text && (
          <span className="ml-1 text-[12.5px] tabular-nums text-muted" data-testid="update-epub-counts">
            {comparison.counts_text}
          </span>
        )}
      </div>
      {comparison?.warning_text && (
        <div
          role="alert"
          className="flex items-center gap-1.5 rounded-[8px] px-3 py-2 text-[12.5px] font-medium"
          style={{ color: STATUS_COLOURS.overwritten, backgroundColor: `${STATUS_COLOURS.overwritten}1f` }}
        >
          <AlertTriangle size={14} /> {comparison.warning_text}
        </div>
      )}
      {loading ? (
        <HalgakosLoading />
      ) : error ? (
        <div className="flex flex-1 items-center justify-center whitespace-pre-line text-center text-[13px] text-danger">{error}</div>
      ) : (
        <div className="grid min-h-0 flex-1 grid-cols-2 gap-3">
          <Panel title={UPDATE_TAB_CURRENT} rows={comparison?.current ?? []} empty="—" statusLabel={statusLabel} />
          <Panel title={UPDATE_TAB_AFTER} rows={comparison?.after ?? []} empty={UPDATE_TAB_PICK} statusLabel={statusLabel} />
        </div>
      )}
      {flow.dialogs}
    </div>
  );
}
