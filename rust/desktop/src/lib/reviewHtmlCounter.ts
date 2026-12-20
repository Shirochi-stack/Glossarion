import type { SdlxliffReviewRow } from "./api";

/**
 * The per-entry HTML counter of the Output Review's side column, worded like PySide6's
 * `_tag_label_text`: the tag with its ordinal (`p`, `p(2)`, `h2(2)`), `h1 -> p(2)` when the two
 * sides differ, `Empty(N)` when only the source has the entry, `Added(N)` when only the output has
 * it. Untagged output text keeps its own counter (`text`, `text(2)`).
 */
export function htmlCounterLabel(row: Pick<SdlxliffReviewRow, "source_tag_label" | "target_tag_label" | "untagged">): string {
  const source = (row.source_tag_label ?? "").trim();
  const target = (row.target_tag_label ?? "").trim();
  if (row.untagged && target) return target;
  const ordinal = (label: string) => /\((\d+)\)/.exec(label)?.[1];
  if (source && target) return source === target ? source : `${source} -> ${target}`;
  if (source) {
    const n = ordinal(source);
    return n ? `Empty(${n})` : "Empty";
  }
  if (target) {
    const n = ordinal(target);
    return n ? `Added(${n})` : `+ ${target}`;
  }
  return "-";
}

/** Split a counter label into text and `(N)` ordinal parts (PySide6 draws the ordinal smaller). */
export function htmlCounterParts(label: string): Array<{ text: string; ordinal: boolean }> {
  return label
    .split(/(\(\d+\))/)
    .filter(Boolean)
    .map((text) => ({ text, ordinal: /^\(\d+\)$/.test(text) }));
}
