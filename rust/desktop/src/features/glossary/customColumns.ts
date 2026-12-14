// The glossary's custom columns (Custom Glossary Fields) in the editor: description is the entry's
// note (the Description field), the other columns are edited one field each.

/** The custom columns shown as their own fields: the configured ones but description, once each. */
export function customColumnNames(fields: readonly string[] | null | undefined): string[] {
  const out: string[] = [];
  for (const raw of fields ?? []) {
    const name = String(raw ?? "").trim();
    if (!name || name.toLowerCase() === "description") continue;
    if (!out.includes(name)) out.push(name);
  }
  return out;
}

/** The editor's values of `columns` for an entry's stored values. */
export function extraDraft(columns: readonly string[], extra: Record<string, string> | null | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  for (const c of columns) out[c] = extra?.[c] ?? "";
  return out;
}

/** Whether the editor's values differ from the stored ones. */
export function extraDirty(draft: Record<string, string>, extra: Record<string, string> | null | undefined): boolean {
  return Object.entries(draft).some(([k, v]) => v.trim() !== (extra?.[k] ?? "").trim());
}

/** The whole map to save: the stored values (also of columns no longer configured) with the edits. */
export function extraToSave(draft: Record<string, string>, extra: Record<string, string> | null | undefined): Record<string, string> {
  const out: Record<string, string> = { ...(extra ?? {}) };
  for (const [k, v] of Object.entries(draft)) {
    if (v.trim()) out[k] = v.trim();
    else delete out[k];
  }
  return out;
}
