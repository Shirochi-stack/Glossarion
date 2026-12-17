import type { GlossaryHistoryVersion } from "../../lib/api";

/**
 * The version list filters of the Glossary Diff History (PySide6's `OPERATION_FILTERS` plus the
 * pass kinds): a kind filter, a live case-insensitive "Filter What…" text and "hide versions
 * without entry changes", all combined.
 */

/** Deduplication sources: PySide6's dedup operations (a PySide6-written history filters too). */
export const DEDUP_SOURCES: Array<[operation: string, label: string]> = [
  ["dedup_extraction", "glossary extraction"],
  ["dedup_minimal", "minimal glossary pass"],
  ["dedup_auto_glossary", "translation auto-glossary"],
  ["dedup_single_pass", "Single Pass glossary"],
  ["dedup_refinement", "glossary refinement"],
  ["dedup_editor", "Glossary Editor"],
  ["dedup_unified", "unified glossary"],
  ["dedup_image_glossary", "image glossary"],
  ["dedup_vision_ocr", "Vision OCR auto glossary"],
  ["dedup_manga", "manga glossary"],
];

export const KIND_FILTERS: Array<{ value: string; label: string }> = [
  { value: "all", label: "All changes" },
  { value: "file", label: "File versions only" },
  { value: "op:editor_save", label: "Editor saves" },
  { value: "op:extraction", label: "Extractions" },
  { value: "op:refinement", label: "Refinements" },
  { value: "op:minimal_pass", label: "Minimal glossary pass" },
  { value: "op:outside", label: "Outside changes" },
  { value: "op:restore_version", label: "Restores" },
  { value: "dedup", label: "Dedup: all" },
  { value: "dedup:chunks", label: "Dedup: chunks only" },
  ...DEDUP_SOURCES.map(([op, label]) => ({ value: `dedup:${op}`, label: `Dedup: ${label}` })),
  { value: "stop", label: "Stops: all" },
  { value: "unified", label: "Unified: all" },
];

/** A deduplication pass or stop version: not a saved file (no Restore, not in the file chain). */
export function isPassVersion(v: Pick<GlossaryHistoryVersion, "kind"> | undefined | null): boolean {
  return Boolean(v) && (v!.kind === "dedup" || v!.kind === "stop");
}

export function matchesKind(v: GlossaryHistoryVersion, filter: string): boolean {
  switch (filter) {
    case "all":
      return true;
    case "file":
      return !isPassVersion(v);
    case "dedup":
      return v.kind === "dedup";
    case "dedup:chunks":
      return v.kind === "dedup" && v.chunk != null;
    case "stop":
      return v.kind === "stop";
    case "unified":
      return v.operation.startsWith("unified_") || v.operation === "dedup_unified";
    case "op:outside":
      return !isPassVersion(v) && (v.operation === "outside" || v.operation === "opened");
    default:
      if (filter.startsWith("dedup:")) return v.kind === "dedup" && v.operation === filter.slice(6);
      if (filter.startsWith("op:")) return !isPassVersion(v) && v.operation === filter.slice(3);
      return true;
  }
}

/** The "Filter What…" text: case-insensitive, over the What title, the context and the operation. */
export function matchesWhat(v: GlossaryHistoryVersion, query: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  const hay = [v.label, v.context ?? "", v.operation_label ?? "", v.operation, v.note ?? ""]
    .join(" ")
    .toLowerCase();
  return hay.includes(q);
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

/** The detail header of the selected version compared with what came before it. */
export function comparisonTitle(
  newer: GlossaryHistoryVersion | undefined,
  older: GlossaryHistoryVersion | undefined,
  result: { dedup_before?: boolean; older: string | null } | null,
): string {
  if (!newer) return "";
  const full = newer.tooltip?.split("\n")[0] || newer.label;
  if (result?.dedup_before) return `Before → after: ${full}`;
  if (!result?.older) return `${full}: the first version`;
  return `${older?.label ?? result.older} → ${full}`;
}
