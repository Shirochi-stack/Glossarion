import { useEffect, useState } from "react";
import { Segmented } from "../../components/controls";
import type { Api, GenderResolution, GenderStatus } from "../../lib/api";

/** PySide6's "Decision" radios (`GlossaryManager_GUI` Resolve Tracked Gender). */
export const GENDER_DECISIONS: Array<{ value: string; label: string }> = [
  { value: "auto", label: "Auto" },
  { value: "male", label: "Male" },
  { value: "female", label: "Female" },
  { value: "exclude", label: "Exclude Gender Column" },
];

/**
 * The gender the inspector's field holds for a row: its own, else the one the tracker gives it, so that
 * it can be emptied. A conflict's "Male / Female" is not a gender: "Resolve Gender…" settles it.
 */
export function shownGender(stored: string | undefined, status: GenderStatus | undefined): string {
  if (stored?.trim()) return stored;
  return status && !status.conflict ? status.label : "";
}

/** The overview line of the dialog: "Calculated Auto result: X · Editor display: Y". */
export function overviewLines(r: GenderResolution): [string, string] {
  return [
    `Calculated Auto result: ${r.calculated_auto_label ?? ""} · Editor display: ${r.editor_label ?? ""}`,
    `Ignore rare flips: ${r.threshold_percent ?? ""}% · Bias: ${r.bias_label ?? ""}`,
  ];
}

/**
 * The Relations & Gender Tracker decision for one name (PySide6 "Resolve Tracked Gender"): the
 * tracking history, then Auto / Male / Female / Exclude Gender Column. Apply stores the decision in
 * the book's gender tracker and gives the glossary rows of that name the resolved gender.
 */
export function GenderDecisionPanel({
  api,
  bookRef,
  rawName,
  onApplied,
  onCancel,
}: {
  api: Api;
  bookRef: string;
  rawName: string;
  onApplied?: (decision: string, updatedRows: number) => void;
  onCancel?: () => void;
}) {
  const [data, setData] = useState<GenderResolution | null>(null);
  const [error, setError] = useState("");
  const [choice, setChoice] = useState("auto");
  const [busy, setBusy] = useState(false);
  const [done, setDone] = useState("");

  useEffect(() => {
    let live = true;
    setData(null);
    setError("");
    setDone("");
    api
      .genderResolution(bookRef, rawName)
      .then((r) => {
        if (!live) return;
        setData(r);
        setChoice(r.current_decision ?? "auto");
      })
      .catch((e) => live && setError(e instanceof Error ? e.message : String(e)));
    return () => {
      live = false;
    };
  }, [api, bookRef, rawName]);

  if (error) return <p className="text-[12px] text-danger">{error}</p>;
  if (!data) return <p className="text-[12px] text-fg-muted">Loading the gender tracker…</p>;
  if (!data.found) return <p className="text-[12px] text-fg-muted">{data.message}</p>;

  const apply = async () => {
    setBusy(true);
    setError("");
    try {
      const res = await api.setGenderDecision(bookRef, rawName, choice);
      setDone(
        res.updated_rows > 0
          ? `Saved. ${res.updated_rows} glossary row(s) now show the resolved gender.`
          : "Saved.",
      );
      onApplied?.(res.decision, res.updated_rows);
      const fresh = await api.genderResolution(bookRef, rawName);
      setData(fresh);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const [overview, settings] = overviewLines(data);
  const decisions = data.decisions?.length ? data.decisions : GENDER_DECISIONS;
  return (
    <div className="space-y-3 text-[12.5px]" data-testid="gender-decision">
      <div>
        <span className="font-semibold text-fg">{data.translated_name || data.raw_name}</span>
        {data.translated_name && data.raw_name && <span className="text-fg-muted"> ({data.raw_name})</span>}
      </div>
      <div className="text-fg-muted">
        <div>{overview}</div>
        <div>{settings}</div>
      </div>
      <div className="rounded-[8px] border border-hairline p-2.5">
        <div className="mb-1 font-medium text-fg">Tracking history</div>
        {(data.history_lines ?? []).map((line) => (
          <div key={line} className="text-fg-muted">
            {line}
          </div>
        ))}
        <div className="text-fg-muted">Gender flips: {data.flip_count ?? 0}</div>
        {(data.flip_lines ?? []).length > 0 && (
          <div className="mt-1 whitespace-pre-line text-fg-muted">{["Latest flips:", ...(data.flip_lines ?? [])].join("\n")}</div>
        )}
        {data.note && <div className="mt-1 italic text-fg-subtle">{data.note}</div>}
      </div>
      <div>
        <div className="mb-1 font-medium text-fg">Decision</div>
        <Segmented label="Gender decision" options={decisions} value={choice} onChange={setChoice} disabled={busy} />
      </div>
      <div className="flex items-center justify-end gap-2">
        {done && <span className="mr-auto text-fg-muted">{done}</span>}
        {onCancel && (
          <button type="button" className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40" onClick={onCancel} disabled={busy}>
            Cancel
          </button>
        )}
        <button type="button" className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40" onClick={() => void apply()} disabled={busy}>
          Apply
        </button>
      </div>
    </div>
  );
}
