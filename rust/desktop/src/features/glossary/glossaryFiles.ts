/**
 * The pure parts of the Glossary Files panel, as PySide6 has them:
 * - the Glossary Mode locks of Auto-Mapping and Fuzzy Auto-Mapping (`settings_rules.glossary_mode_toggle_steps`);
 * - the Parallel EPUB pair dialog's mapping offset, status line, unpaired-files warning and checks
 *   (`parallel_epub_core.offset_parallel_epub_mapping`, `parallel_epub_mapping_status`,
 *   `unpaired_warning_text`, `validate_parallel_epub_pair`).
 */

/** Modes that force Auto-Mapping (Auto-Fill) on / off. */
const AUTOMAP_ON_MODES = ["off", "off_fuzzy_automap", "balanced", "full", "single_pass"];
const AUTOMAP_OFF_MODES = ["off_no_automap", "minimal", "no_glossary"];

export interface ModeLock {
  locked: boolean;
  /** The value the mode forces while locked. */
  value?: boolean;
}

/** `glossary_mode_locks`: what the Glossary Mode does to the three auto-mapping settings. */
export function glossaryModeLocks(modeRaw: unknown): {
  append_glossary_auto_load: ModeLock;
  fuzzy_auto_mapping: ModeLock;
  fuzzy_auto_mapping_threshold: ModeLock;
} {
  const mode = String(modeRaw ?? "").trim().toLowerCase();
  let autoLoad: ModeLock = { locked: false };
  if (AUTOMAP_ON_MODES.includes(mode)) autoLoad = { locked: true, value: true };
  else if (AUTOMAP_OFF_MODES.includes(mode)) autoLoad = { locked: true, value: false };
  const fuzzy: ModeLock = mode === "off_fuzzy_automap" ? { locked: true, value: true } : { locked: true, value: false };
  return {
    append_glossary_auto_load: autoLoad,
    fuzzy_auto_mapping: fuzzy,
    fuzzy_auto_mapping_threshold: { locked: fuzzy.value === false },
  };
}

/** A setting's value as the mode leaves it. */
export function effectiveToggle(lock: ModeLock, saved: unknown, fallback: boolean): boolean {
  if (lock.locked && typeof lock.value === "boolean") return lock.value;
  return typeof saved === "boolean" ? saved : fallback;
}

export interface AutoMapping {
  raw_index: number;
  translated_index: number | null;
  strategy: string;
  auto_offset: number;
}

const signed = (n: number) => (n > 0 ? `+${n}` : `${n}`);

/**
 * `offset_parallel_epub_mapping`: each raw row's `[translated index or -1, match text]` with the
 * automatic assignments shifted by `offset` (+1 moves them one raw row down).
 */
export function offsetMapping(
  auto: AutoMapping[],
  offset: number,
  translatedSpecial: boolean[],
): Array<[number, string]> {
  const count = translatedSpecial.length;
  return auto.map((a) => {
    let index: number;
    let strategy: string;
    const shifted = a.translated_index === null ? null : a.translated_index - offset;
    if (shifted === null || shifted < 0 || shifted >= count) {
      index = -1;
      strategy = `Offset ${signed(offset)} (unmapped)`;
    } else if (translatedSpecial[shifted]) {
      index = -1;
      strategy = "Special file — Unmapped";
    } else {
      index = shifted;
      strategy = `Offset ${signed(offset)}`;
    }
    if (!offset) strategy = a.strategy || "Unmatched";
    return [index, strategy];
  });
}

/** `[raw index, translated index]` of the mapped rows (`selected_parallel_epub_mapping`). */
export function selectedMapping(rows: number[]): Array<[number, number]> {
  const out: Array<[number, number]> = [];
  rows.forEach((t, r) => {
    if (Number.isInteger(t) && t >= 0) out.push([r, t]);
  });
  return out;
}

export function unpairedCounts(mapping: Array<[number, number]>, rawCount: number, translatedCount: number) {
  const used = new Set(mapping.map(([, t]) => t));
  return { unmatchedRaw: rawCount - mapping.length, unusedTranslated: translatedCount - used.size };
}

/** `unpaired_warning_text`. */
export function unpairedWarningText(mapping: Array<[number, number]>, rawCount: number, translatedCount: number): string {
  const { unmatchedRaw, unusedTranslated } = unpairedCounts(mapping, rawCount, translatedCount);
  return (
    `${unmatchedRaw + unusedTranslated} HTML file(s) are not part of a mapped pair and will be skipped.\n\n` +
    `Mapped raw/translated pairs: ${mapping.length}\n` +
    `Unmatched raw HTML files: ${unmatchedRaw}\n` +
    `Unused translated HTML files: ${unusedTranslated}\n\n` +
    "Unused translated files are the extra files that overflow beyond the available raw rows, or files that no raw row currently selects.\n\n" +
    "Continue with only the mapped pairs?"
  );
}

/** `parallel_epub_mapping_status`: the status line and the duplicate assignment count. */
export function mappingStatus(
  mapping: Array<[number, number]>,
  offset: number,
  auto: AutoMapping[],
  rawCount: number,
  translatedCount: number,
): { text: string; duplicates: number } {
  const used = mapping.map(([, t]) => t);
  const duplicates = used.length - new Set(used).size;
  const { unmatchedRaw, unusedTranslated } = unpairedCounts(mapping, rawCount, translatedCount);
  const parts = [`${mapping.length} mapped`];
  if (offset) parts.push(`offset ${signed(offset)}`);
  else {
    const offsets = [...new Set(auto.map((a) => a.auto_offset || 0).filter((n) => n))].sort((a, b) => a - b);
    if (offsets.length === 1) parts.push(`auto offset ${signed(offsets[0])}`);
    else if (offsets.length) parts.push("automatic numbering offsets");
  }
  if (unmatchedRaw) parts.push(`${unmatchedRaw} raw unmatched`);
  if (unusedTranslated) parts.push(`${unusedTranslated} translated unused`);
  if (duplicates) parts.push(`${duplicates} duplicate assignment(s)`);
  return { text: parts.join(" • "), duplicates };
}

/** `validate_parallel_epub_pair`: `[title, text]` of the first check that fails, or null. */
export function validatePair(opts: {
  loading: boolean;
  rawPath: string;
  translatedPath: string;
  rawCount: number;
  translatedCount: number;
  wrapperPrompt: string;
  systemPrompt: string;
  mapping: Array<[number, number]>;
}): [string, string] | null {
  if (opts.loading) return ["EPUB Still Loading", "Wait for both EPUBs to finish loading before using the mapped pair."];
  if (!opts.rawCount || !opts.translatedCount) return ["EPUBs Required", "Load both the raw and translated EPUB."];
  const norm = (p: string) => p.trim().replace(/\\/g, "/").toLowerCase();
  if (norm(opts.rawPath) === norm(opts.translatedPath)) {
    return ["Two EPUBs Required", "Choose the source EPUB on the left and its translated edition on the right."];
  }
  if (!opts.wrapperPrompt.includes("{raw_text}") || !opts.wrapperPrompt.includes("{translated_text}")) {
    return ["Wrapper Placeholders Required", "The wrapper prompt must contain both {raw_text} and {translated_text}."];
  }
  if (!opts.systemPrompt.trim()) return ["System Prompt Required", "The system prompt cannot be empty."];
  if (!opts.mapping.length) return ["Mapping Required", "Map at least one HTML file pair."];
  const used = opts.mapping.map(([, t]) => t);
  if (used.length !== new Set(used).size) {
    return ["Duplicate Mapping", "Each translated HTML file can only be assigned once."];
  }
  return null;
}

/** A backup's size for the restore list. */
export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}
