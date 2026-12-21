import type { SdlxliffReviewRow } from "./api";

/**
 * The per-entry HTML counter of the Output Review's side column, worded like PySide6's
 * `_tag_label_text`: the tag with its ordinal (`p`, `p(2)`, `h2(2)`), `h1 -> p(2)` when the two
 * sides differ, `Empty p(3)` when only the source has the entry, `Added h2(2)` when only the output
 * has it (the tag with its counter). Untagged output text keeps its own counter (`text`, `text(2)`).
 */
export function htmlCounterLabel(row: Pick<SdlxliffReviewRow, "source_tag_label" | "target_tag_label" | "untagged">): string {
  const source = (row.source_tag_label ?? "").trim();
  const target = (row.target_tag_label ?? "").trim();
  if (row.untagged && target) return target;
  if (source && target) return source === target ? source : `${source} -> ${target}`;
  if (source) return `Empty ${source}`;
  if (target) return `Added ${target}`;
  return "-";
}

/** Split a counter label into text and `(N)` ordinal parts (PySide6 draws the ordinal smaller). */
export function htmlCounterParts(label: string): Array<{ text: string; ordinal: boolean }> {
  return label
    .split(/(\(\d+\))/)
    .filter(Boolean)
    .map((text) => ({ text, ordinal: /^\(\d+\)$/.test(text) }));
}
