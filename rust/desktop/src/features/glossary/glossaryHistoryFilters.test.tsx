import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Api, GlossaryCompareResult, GlossaryHistoryVersion, GlossaryHistoryView } from "../../lib/api";
import { GlossaryHistoryModal } from "./GlossaryHistoryModal";
import { KIND_FILTERS, comparisonTitle, filterVersions, isPassVersion, matchesKind } from "./glossaryHistoryFilters";

function v(partial: Partial<GlossaryHistoryVersion> & { id: string }): GlossaryHistoryVersion {
  return { time: 1, operation: "editor_save", label: "Saved in the Glossary Editor", entries: 3, added: 0, removed: 0, modified: 0, ...partial };
}

const ROWS: GlossaryHistoryVersion[] = [
  v({ id: "stop", operation: "stop_extraction", kind: "stop", label: "Stop · Extraction after batch 3/10 (graceful)",
      context: "Extraction after batch 3/10 (graceful)", entries_before: 10, entries: 30, added: 20,
      tooltip: "Stopped: glossary extraction — Extraction after batch 3/10 (graceful)" }),
  v({ id: "chunk2", operation: "dedup_extraction", kind: "dedup", chunk: 2, chunks: 3,
      label: "Dedup · Extraction batch 3/10 part 2/3 (4 chapters, parallel)",
      context: "Extraction batch 3/10 part 2/3 (4 chapters, parallel)", entries_before: 31, entries: 30, removed: 1,
      operation_label: "Deduplication: glossary extraction" }),
  v({ id: "batch2", operation: "dedup_extraction", kind: "dedup", label: "Dedup · Extraction batch 2/10 (4 chapters, parallel)",
      context: "Extraction batch 2/10 (4 chapters, parallel)", entries_before: 22, entries: 20, removed: 2 }),
  v({ id: "refine", operation: "dedup_refinement", kind: "dedup", label: "Dedup · Refinement: final merge (character)",
      context: "Refinement: final merge (character)", entries_before: 20, entries: 20 }),
  v({ id: "unified", operation: "unified_book_merge", label: "Unified · merge from Moonlit Sword",
      context: "merge from Moonlit Sword", added: 4 }),
  v({ id: "unified_dedup", operation: "dedup_unified", kind: "dedup", label: "Dedup · Unified [korean-english]: merge from Moonlit Sword" }),
  v({ id: "save", operation: "editor_save", label: "Saved in the Glossary Editor", modified: 1 }),
  v({ id: "opened", operation: "opened", label: "Found when the history was opened", added: 2 }),
];

const ids = (rows: GlossaryHistoryVersion[]) => rows.map((r) => r.id);

afterEach(cleanup);

describe("glossary history filters", () => {
  it("knows passes from file versions", () => {
    expect(isPassVersion(ROWS[0])).toBe(true);
    expect(isPassVersion(ROWS[1])).toBe(true);
    expect(isPassVersion(ROWS[4])).toBe(false);
    expect(isPassVersion(undefined)).toBe(false);
  });

  it("filters by kind: dedup sources, chunks, stops, unified and file versions", () => {
    const by = (kind: string) => ids(ROWS.filter((r) => matchesKind(r, kind)));
    expect(by("all")).toHaveLength(ROWS.length);
    expect(by("dedup")).toEqual(["chunk2", "batch2", "refine", "unified_dedup"]);
    expect(by("dedup:dedup_extraction")).toEqual(["chunk2", "batch2"]);
    expect(by("dedup:dedup_refinement")).toEqual(["refine"]);
    expect(by("dedup:chunks")).toEqual(["chunk2"]);
    expect(by("stop")).toEqual(["stop"]);
    expect(by("unified")).toEqual(["unified", "unified_dedup"]);
    expect(by("file")).toEqual(["unified", "save", "opened"]);
    expect(by("op:outside")).toEqual(["opened"]);
    expect(by("op:editor_save")).toEqual(["save"]);
    // every filter offered is understood
    for (const f of KIND_FILTERS) expect(() => by(f.value)).not.toThrow();
    expect(KIND_FILTERS.map((f) => f.label)).toEqual(
      expect.arrayContaining(["Dedup: all", "Dedup: chunks only", "Stops: all", "Unified: all", "File versions only"]),
    );
  });

  it("combines the case-insensitive What text with the kind filter and hide-empty", () => {
    expect(ids(filterVersions(ROWS, { kind: "all", what: "MOONLIT", hideEmpty: false }))).toEqual(["unified", "unified_dedup"]);
    expect(ids(filterVersions(ROWS, { kind: "dedup", what: "batch", hideEmpty: false }))).toEqual(["chunk2", "batch2"]);
    expect(ids(filterVersions(ROWS, { kind: "all", what: "3/10", hideEmpty: false }))).toEqual(["stop", "chunk2"]);
    expect(ids(filterVersions(ROWS, { kind: "dedup", what: "", hideEmpty: true }))).toEqual(["chunk2", "batch2"]);
    // the operation's full name is searched too
    expect(ids(filterVersions(ROWS, { kind: "all", what: "deduplication: glossary", hideEmpty: false }))).toEqual(["chunk2"]);
  });

  it("titles a pass's diff as before -> after", () => {
    expect(comparisonTitle(ROWS[0], undefined, { dedup_before: true, older: null })).toBe(
      "Before → after: Stopped: glossary extraction — Extraction after batch 3/10 (graceful)",
    );
    expect(comparisonTitle(ROWS[6], ROWS[7], { older: "opened" })).toBe(
      "Found when the history was opened → Saved in the Glossary Editor",
    );
    expect(comparisonTitle(ROWS[7], undefined, { older: null })).toBe("Found when the history was opened: the first version");
  });
});

describe("GlossaryHistoryModal", () => {
  const view: GlossaryHistoryView = {
    book_id: "b1",
    name: "Moonlit Sword",
    glossary_path: "/books/moonlit/glossary.csv",
    history_dir: "/books/moonlit/Backups/History/glossary.csv",
    enabled: true,
    max_versions: 500,
    text_wrap: true,
    versions: ROWS,
  };
  const compare: GlossaryCompareResult = {
    changes: [],
    lines: [],
    newer: "stop",
    older: null,
    counts: { added: 0, removed: 0, modified: 0 },
    entry_types: [],
    changed_fields: [],
    dedup_before: true,
  };

  it("filters the What column live and disables Restore for a pass", async () => {
    const api = {
      glossaryHistory: vi.fn(async () => view),
      compareGlossaryHistory: vi.fn(async () => compare),
    } as unknown as Api;
    render(<GlossaryHistoryModal api={api} bookRef="b1" onClose={() => {}} />);
    await waitFor(() => expect(screen.getByText(/Versions \(8\)/)).toBeTruthy());
    // the newest version (a stop) is selected: not a saved file
    const restore = screen.getByRole("button", { name: /Restore this version/ });
    await waitFor(() => expect(screen.getByText(/Before → after: Stopped/)).toBeTruthy());
    expect((restore as HTMLButtonElement).disabled).toBe(true);

    fireEvent.change(screen.getByLabelText("Filter What"), { target: { value: "moonlit" } });
    await waitFor(() => expect(screen.getByText(/Versions \(2 of 8\)/)).toBeTruthy());
    expect(screen.getByText("merge from Moonlit Sword")).toBeTruthy();
    expect(screen.queryByText(/batch 2\/10/)).toBeNull();

    // a file version can be restored
    fireEvent.click(screen.getByText("merge from Moonlit Sword"));
    await waitFor(() => expect((restore as HTMLButtonElement).disabled).toBe(false));
  });
});
