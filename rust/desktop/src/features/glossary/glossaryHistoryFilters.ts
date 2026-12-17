import type { GlossaryHistoryVersion } from "../../lib/api";

/**
 * The version list filters of the Glossary Diff History, PySide6's `OPERATION_FILTERS`,
 * `in_filter` and `what_matches`: a kind filter, a live case-insensitive "Filter What…" text and
 * "hide versions without entry changes", all combined.
 */

/** The runs that deduplicate entries or can be stopped (PySide6's `RUN_SOURCES`). */
export const RUN_SOURCES: Array<[suffix: string, source: string]> = [
  ["extraction", "Extraction"],
  ["refinement", "Refinement"],
  ["minimal", "Minimal pass"],
  ["auto_glossary", "Auto-glossary"],
  ["single_pass", "Single Pass"],
  ["image_glossary", "Image glossary"],
  ["vision_ocr", "Vision OCR"],
  ["manga", "Manga"],
  ["editor", "Editor"],
  ["unified", "Unified"],
];

export const DEDUP_OPERATIONS = RUN_SOURCES.map(([suffix]) => `dedup_${suffix}`);
export const STOP_OPERATIONS = RUN_SOURCES.filter(([suffix]) => suffix !== "editor").map(([suffix]) => `stop_${suffix}`);
const FILE_OPERATIONS = [
  "baseline",
  "editor_save",
  "outside",
  "restore_version",
  "opened",
  "extraction",
  "refinement",
  "minimal_pass",
  "unified",
];

interface KindFilter {
  value: string;
  label: string;
  /** The operations kept (none: every operation). */
  operations?: string[];
  /** Also keep only (true) or drop (false) chunk versions. */
  chunk?: boolean;
}

/** PySide6's `OPERATION_FILTERS`, in its order and with its names. */
export const KIND_FILTERS: KindFilter[] = [
  { value: "all", label: "All changes" },
  { value: "file", label: "File versions only", operations: FILE_OPERATIONS },
  { value: "op:editor_save", label: "Editor saves", operations: ["editor_save"] },
  { value: "op:extraction", label: "Extractions", operations: ["extraction"] },
  { value: "op:refinement", label: "Glossary refinement", operations: ["refinement"] },
  { value: "op:minimal_pass", label: "Minimal glossary pass", operations: ["minimal_pass"] },
  { value: "op:outside", label: "Outside changes", operations: ["outside", "opened"] },
  { value: "op:restore_version", label: "Restores", operations: ["restore_version"] },
  { value: "unified", label: "Unified: all", operations: ["unified", "dedup_unified", "stop_unified"] },
  { value: "dedup", label: "Dedup: all", operations: DEDUP_OPERATIONS },
  { value: "dedup:chunks", label: "Dedup: chunks only", operations: DEDUP_OPERATIONS, chunk: true },
  { value: "no-chunks", label: "Hide chunk versions", chunk: false },
  ...RUN_SOURCES.map(([suffix, source]) => ({
    value: `dedup_${suffix}`,
    label: `Dedup: ${source}`,
    operations: [`dedup_${suffix}`],
  })),
  { value: "stop", label: "Stops: all", operations: STOP_OPERATIONS },
  ...RUN_SOURCES.filter(([suffix]) => suffix !== "editor").map(([suffix, source]) => ({
    value: `stop_${suffix}`,
    label: `Stop: ${source}`,
    operations: [`stop_${suffix}`],
  })),
];

/** A deduplication pass or stop version: not a saved file (no Restore, not in the file chain). */
export function isPassVersion(v: Pick<GlossaryHistoryVersion, "kind"> | undefined | null): boolean {
  return Boolean(v) && (v!.kind === "dedup" || v!.kind === "stop");
}

/** Whether the kind filter `value` keeps `v` (PySide6's `in_filter`). */
export function matchesKind(v: GlossaryHistoryVersion, value: string): boolean {
  const filter = KIND_FILTERS.find((f) => f.value === value);
  if (!filter) return true;
  if (filter.operations && !filter.operations.includes(v.operation)) return false;
  if (filter.chunk !== undefined && Boolean(v.chunk) !== filter.chunk) return false;
  return true;
}

/** The "Filter What…" text (PySide6's `what_matches`): every word, in any case, is in the
 * version's title or its full context. */
export function matchesWhat(v: GlossaryHistoryVersion, query: string): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return true;
  const hay = [v.label, v.full_label ?? "", v.context ?? "", v.note ?? ""].join(" ").toLowerCase();
  return words.every((w) => hay.includes(w));
}

export function filterVersions(
  versions: GlossaryHistoryVersion[],
  opts: { kind: string; what: string; hideEmpty: boolean },
): GlossaryHistoryVersion[] {
  return versions.filter(
    (v) =>
      matchesKind(v, opts.kind) &&
      matchesWhat(v, opts.what) &&
      !(opts.hideEmpty && v.added === 0 && v.removed === 0 && v.modified === 0),
  );
}

/** The detail header of the selected version compared with what came before it (PySide6's
 * `comparison_title`, with each version's full description). */
export function comparisonTitle(
  newer: GlossaryHistoryVersion | undefined,
  older: GlossaryHistoryVersion | undefined,
  result: { dedup_before?: boolean; pass_kind?: string | null; older: string | null } | null,
): string {
  if (!newer) return "";
  const full = newer.full_label || newer.label;
  if (result?.dedup_before) {
    if (result.pass_kind === "stop") return `The glossary when the run started → at the stop ${full}`;
    return `Before → after the deduplication pass ${full}`;
  }
  if (!result?.older) return `${full}: the first version`;
  return `${older?.full_label || older?.label || result.older} → ${full}`;
}
