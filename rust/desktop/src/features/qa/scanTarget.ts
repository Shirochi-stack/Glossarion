// QA scanner "Auto-search Output" (`qa_auto_search_output`, default on), as in PySide6: on, a
// scan finds the output folder of the selected book itself; off, the user picks the output
// folder to scan.

export function qaAutoSearchOutput(config: Record<string, unknown>): boolean {
  const v = config.qa_auto_search_output;
  if (v === undefined || v === null) return true;
  if (typeof v === "string") return !["0", "false", "no", "off"].includes(v.trim().toLowerCase());
  return Boolean(v);
}

/** The inputs of the QA scan job: `undefined` = the active book (auto-search), else the folder. */
export function qaScanInputs(autoSearch: boolean, manualFolder: string): string[] | undefined {
  if (autoSearch) return undefined;
  return manualFolder ? [manualFolder] : [];
}

/** Whether the Start QA Scan button can run. */
export function qaScanReady(autoSearch: boolean, activeBookPath: string, manualFolder: string): boolean {
  return autoSearch ? Boolean(activeBookPath) : Boolean(manualFolder);
}
