import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  Copy,
  Download,
  FolderOpen,
  History,
  RefreshCw,
  RotateCcw,
  Search,
  Settings2,
  Trash2,
  WrapText,
  X,
} from "lucide-react";
import { ConfirmModal, SelectDropdown, Toggle } from "../../components/controls";
import type {
  Api,
  GlossaryCompareResult,
  GlossaryData,
  GlossaryEntryChange,
  GlossaryHistoryVersion,
  GlossaryHistoryView,
} from "../../lib/api";
import { revealPath } from "../../lib/platform";
import { KIND_FILTERS, comparisonTitle, filterVersions, isPassVersion } from "./glossaryHistoryFilters";

type DiffTab = "entries" | "file";
type ChangeKind = "added" | "removed" | "modified";

/** The colour of a version's kind tag (Dedup / Stop / Unified) in the list. */
function kindTagClass(v: GlossaryHistoryVersion): string {
  if (v.kind === "dedup") return "bg-sky-500/15 text-sky-400";
  if (v.kind === "stop") return "bg-rose-500/15 text-rose-400";
  if (v.operation.startsWith("unified_")) return "bg-violet-500/15 text-violet-400";
  return "";
}

function formatTimestamp(ts: number): string {
  if (!ts) return "—";
  const d = new Date(ts * 1000);
  return d.toLocaleString(undefined, {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

function formatChangesAsText(changes: GlossaryEntryChange[]): string {
  const marks: Record<ChangeKind, string> = { added: "+", removed: "-", modified: "~" };
  const out: string[] = [];
  for (const item of changes) {
    let head = `${marks[item.kind]} [${item.type || "-"}] ${item.raw}`;
    if (item.kind === "modified" && item.old_translated !== item.translated) {
      head += `: ${item.old_translated} -> ${item.translated}`;
    } else if (item.translated || item.old_translated) {
      head += `: ${item.translated || item.old_translated}`;
    }
    out.push(head);
    if (item.kind === "modified") {
      for (const f of item.fields) {
        if (f.field !== "translated_name") {
          out.push(`    ${f.field}: ${f.old} -> ${f.new}`);
        }
      }
    }
  }
  return out.join("\n");
}

function formatLinesAsText(result: GlossaryCompareResult | null): string {
  if (!result) return "";
  const marks: Record<string, string> = { hunk: "", context: " ", added: "+", removed: "-" };
  return result.lines.map((l) => `${marks[l.kind] ?? ""}${l.text}`).join("\n");
}

export function GlossaryHistoryModal({
  api,
  bookRef,
  onClose,
  onRestored,
  onTrackingChanged,
}: {
  api: Api;
  bookRef?: string;
  onClose: () => void;
  onRestored?: (glossary: GlossaryData) => void;
  onTrackingChanged?: (enabled: boolean) => void;
}) {
  const [view, setView] = useState<GlossaryHistoryView | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState("");

  // Version list filters
  const [opFilter, setOpFilter] = useState<string>("all");
  const [hideEmpty, setHideEmpty] = useState(false);
  const [versionQuery, setVersionQuery] = useState("");

  // Selected versions to compare
  const [selectedNewer, setSelectedNewer] = useState<string>("");
  const [compareAgainst, setCompareAgainst] = useState<string>("__prev__");

  // Diff result + memoized cache per window
  const compareCacheRef = useRef<Map<string, GlossaryCompareResult>>(new Map());
  const [diffResult, setDiffResult] = useState<GlossaryCompareResult | null>(null);
  const [diffLoading, setDiffLoading] = useState(false);

  // Diff tab & filters
  const [tab, setTab] = useState<DiffTab>("entries");
  const [activeKinds, setActiveKinds] = useState<Set<ChangeKind>>(
    () => new Set<ChangeKind>(["added", "removed", "modified"]),
  );
  const [typeFilter, setTypeFilter] = useState<string>("all");
  const [fieldFilter, setFieldFilter] = useState<string>("all");
  const [searchDraft, setSearchDraft] = useState("");
  const [debouncedSearch, setDebouncedSearch] = useState("");
  const [textWrap, setTextWrap] = useState(true);

  // Settings popover
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [maxVersionsDraft, setMaxVersionsDraft] = useState("500");
  const [savingSettings, setSavingSettings] = useState(false);

  // Confirmations & copy state
  const [confirmRestore, setConfirmRestore] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [restoring, setRestoring] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const t = window.setTimeout(() => setDebouncedSearch(searchDraft.trim().toLowerCase()), 200);
    return () => window.clearTimeout(t);
  }, [searchDraft]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const loadHistory = useCallback(
    async (catchUp = true) => {
      setLoading(true);
      setError(null);
      try {
        compareCacheRef.current.clear();
        const res = await api.glossaryHistory(bookRef, catchUp);
        setView(res);
        setMaxVersionsDraft(String(res.max_versions ?? 500));
        setTextWrap(res.text_wrap ?? true);
        if (res.versions.length > 0) {
          setSelectedNewer((prev) =>
            prev && res.versions.some((v) => v.id === prev) ? prev : res.versions[0].id,
          );
        } else {
          setSelectedNewer("");
          setDiffResult(null);
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to load glossary diff history.");
      } finally {
        setLoading(false);
      }
    },
    [api, bookRef],
  );

  useEffect(() => {
    void loadHistory(true);
  }, [loadHistory]);

  // Fetch diff whenever selectedNewer or compareAgainst changes
  useEffect(() => {
    if (!selectedNewer) {
      setDiffResult(null);
      return;
    }
    const olderArg = compareAgainst === "__prev__" ? null : compareAgainst;
    const cacheKey = `${selectedNewer}::${olderArg ?? "__prev__"}`;
    const cached = compareCacheRef.current.get(cacheKey);
    if (cached) {
      setDiffResult(cached);
      return;
    }
    let cancelled = false;
    setDiffLoading(true);
    void api
      .compareGlossaryHistory({
        book: bookRef,
        newer_id: selectedNewer,
        older_id: olderArg,
        context: 3,
      })
      .then((res) => {
        if (cancelled) return;
        compareCacheRef.current.set(cacheKey, res);
        setDiffResult(res);
        setTypeFilter("all");
        setFieldFilter("all");
      })
      .catch((e) => {
        if (!cancelled) setError(e instanceof Error ? e.message : "Compare failed.");
      })
      .finally(() => {
        if (!cancelled) setDiffLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [api, bookRef, selectedNewer, compareAgainst]);

  // the kind filter, the live "Filter What…" text and "hide empty", combined
  const filteredVersions = useMemo(
    () => filterVersions(view?.versions ?? [], { kind: opFilter, what: versionQuery, hideEmpty }),
    [view?.versions, opFilter, hideEmpty, versionQuery],
  );

  const filteredChanges = useMemo(() => {
    const all = diffResult?.changes ?? [];
    return all.filter((c) => {
      if (!activeKinds.has(c.kind)) return false;
      if (typeFilter !== "all" && c.type.toLowerCase() !== typeFilter.toLowerCase()) return false;
      if (fieldFilter !== "all" && !c.fields.some((f) => f.field === fieldFilter)) return false;
      if (debouncedSearch) {
        const hay = [
          c.raw,
          c.translated,
          c.old_translated,
          c.type,
          ...c.fields.flatMap((f) => [f.field, f.old, f.new]),
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(debouncedSearch)) return false;
      }
      return true;
    });
  }, [diffResult, activeKinds, typeFilter, fieldFilter, debouncedSearch]);

  const toggleKind = (kind: ChangeKind) => {
    setActiveKinds((prev) => {
      const next = new Set(prev);
      if (next.has(kind)) next.delete(kind);
      else next.add(kind);
      return next;
    });
  };

  const handleToggleTracking = async (next: boolean) => {
    const res = await api.toggleGlossaryHistory(next, bookRef);
    compareCacheRef.current.clear();
    setView(res);
    onTrackingChanged?.(res.enabled);
    if (res.versions.length > 0 && !selectedNewer) {
      setSelectedNewer(res.versions[0].id);
    }
    setNotice(res.enabled ? "Diff tracking enabled — baseline recorded." : "Diff tracking paused (existing history kept).");
    setTimeout(() => setNotice(""), 3500);
  };

  const handleSaveSettings = async () => {
    setSavingSettings(true);
    try {
      const parsed = Math.max(0, Number.parseInt(maxVersionsDraft, 10) || 0);
      const res = await api.saveGlossaryHistorySettings({
        max_versions: parsed,
        text_wrap: textWrap,
        book: bookRef,
      });
      setView(res);
      setSettingsOpen(false);
      setNotice(`Retention updated (${parsed === 0 ? "unlimited" : `${parsed} versions`}).`);
      setTimeout(() => setNotice(""), 3000);
    } finally {
      setSavingSettings(false);
    }
  };

  const handleToggleWrap = (next: boolean) => {
    setTextWrap(next);
    void api.saveGlossaryHistorySettings({ text_wrap: next, book: bookRef }).catch(() => {});
  };

  const handleRestore = async () => {
    if (!selectedNewer || selectedNewer === "current") return;
    setConfirmRestore(false);
    setRestoring(true);
    try {
      const res = await api.restoreGlossaryHistory(selectedNewer, bookRef);
      compareCacheRef.current.clear();
      setView(res.history);
      if (res.history.versions.length > 0) {
        setSelectedNewer(res.history.versions[0].id);
        setCompareAgainst("__prev__");
      }
      if (res.glossary) onRestored?.(res.glossary);
      setNotice(`Restored version ${selectedNewer} (previous state safely snapshotted first).`);
      setTimeout(() => setNotice(""), 4500);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Restore failed.");
    } finally {
      setRestoring(false);
    }
  };

  const handleClear = async () => {
    setConfirmClear(false);
    const res = await api.clearGlossaryHistory(bookRef);
    compareCacheRef.current.clear();
    setView(res);
    setSelectedNewer("");
    setDiffResult(null);
    setNotice("Cleared glossary diff history.");
    setTimeout(() => setNotice(""), 3000);
  };

  const handleCopyDiff = () => {
    const text = tab === "file" ? formatLinesAsText(diffResult) : formatChangesAsText(filteredChanges);
    if (!text) return;
    void navigator.clipboard?.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  const handleExportDiff = () => {
    const text = tab === "file" ? formatLinesAsText(diffResult) : formatChangesAsText(filteredChanges);
    if (!text) return;
    const ext = tab === "file" ? "patch" : "txt";
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `glossary_diff_${selectedNewer || "latest"}.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const selectedVersionObj: GlossaryHistoryVersion | undefined = view?.versions.find((v) => v.id === selectedNewer);
  // a deduplication pass or stop is not a saved file: nothing to restore
  const selectedIsPass = isPassVersion(selectedVersionObj);
  const diffTitle = useMemo(() => {
    if (!diffResult || !selectedVersionObj) return "";
    if (diffResult.older === "current") return `Current glossary → ${selectedVersionObj.label}`;
    const older = view?.versions.find((v) => v.id === diffResult.older);
    return comparisonTitle(selectedVersionObj, older, diffResult);
  }, [diffResult, selectedVersionObj, view?.versions]);

  const compareOptions = useMemo(() => {
    const opts: Array<{ value: string; label: string }> = [
      { value: "__prev__", label: selectedIsPass ? "Before this pass" : "Previous version" },
      { value: "current", label: "Current glossary" },
      { value: "", label: "Empty glossary" },
    ];
    for (const v of view?.versions ?? []) {
      if (v.id === selectedNewer) continue;
      opts.push({
        value: v.id,
        label: `${formatTimestamp(v.time)} · ${v.label}`,
      });
    }
    return opts;
  }, [view?.versions, selectedNewer, selectedIsPass]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-3 backdrop-blur-sm"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div className="flex h-[90vh] w-[95vw] max-w-[1440px] flex-col overflow-hidden rounded-[14px] border border-hairline-strong bg-canvas shadow-[var(--shadow-lg)]">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline bg-card px-5 py-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <History size={16} className="text-accent" />
              <h2 className="text-[15.5px] font-semibold tracking-[-0.015em] text-fg">
                Glossary Diff History
              </h2>
              {view?.name && (
                <span className="rounded bg-field px-2 py-0.5 text-[11.5px] text-muted">{view.name}</span>
              )}
              {view && (
                <span
                  className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                    view.enabled ? "bg-ok/15 text-ok" : "bg-[var(--hairline)] text-muted"
                  }`}
                >
                  {view.enabled ? "Tracking On" : "Tracking Off"}
                </span>
              )}
            </div>
            {view?.history_dir && (
              <div className="mt-0.5 truncate font-mono text-[11px] text-muted" title={view.history_dir}>
                {view.history_dir}
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex items-center gap-2 rounded-[7px] border border-hairline bg-field px-2.5 py-1 text-[12px] font-medium text-fg">
              <span>Track changes</span>
              <Toggle
                checked={Boolean(view?.enabled)}
                label="Track glossary changes"
                onChange={(v) => void handleToggleTracking(v)}
              />
            </label>
            <button
              type="button"
              onClick={() => setSettingsOpen((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-[7px] border px-2.5 py-1.5 text-[12px] font-medium transition-colors ${
                settingsOpen
                  ? "border-accent bg-accent-soft text-accent"
                  : "border-hairline bg-field text-fg hover:bg-card-hover"
              }`}
            >
              <Settings2 size={13} /> Retention
            </button>
            <button
              type="button"
              onClick={() => void loadHistory(true)}
              className="inline-flex items-center gap-1 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
            >
              <RefreshCw size={12} className={loading ? "animate-spin" : ""} /> Refresh
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close diff history"
              className="rounded-[7px] border border-hairline bg-field p-1.5 text-muted hover:bg-card-hover hover:text-fg"
            >
              <X size={14} />
            </button>
          </div>
        </header>

        {settingsOpen && (
          <div className="flex flex-wrap items-center gap-3 border-b border-hairline bg-card/70 px-5 py-2.5 text-[12px]">
            <label className="flex items-center gap-2 text-muted">
              <span>Versions to keep:</span>
              <input
                type="number"
                min={0}
                max={99999}
                value={maxVersionsDraft}
                onChange={(e) => setMaxVersionsDraft(e.target.value)}
                className="h-7.5 w-24 rounded-[6px] border border-hairline bg-field px-2 font-mono text-[12px] text-fg outline-none focus:border-accent"
              />
              <span className="text-[11px]">(0 = unlimited; oldest pruned first)</span>
            </label>
            <button
              type="button"
              disabled={savingSettings}
              onClick={() => void handleSaveSettings()}
              className="rounded-[6px] bg-accent px-3 py-1 text-[12px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
            >
              {savingSettings ? "Saving…" : "Save"}
            </button>
          </div>
        )}

        {notice && (
          <div className="border-b border-accent/25 bg-accent-soft px-5 py-1.5 text-[12px] font-medium text-accent">
            {notice}
          </div>
        )}
        {error && (
          <div className="border-b border-danger/30 bg-danger/10 px-5 py-1.5 text-[12px] font-medium text-danger">
            {error}
          </div>
        )}

        {/* Split Body: Left Versions List + Right Diff Viewer */}
        <div className="flex min-h-0 flex-1">
          {/* Left Versions Pane */}
          {/* half the window: the What titles carry each pass's source and phase */}
          <aside className="flex w-1/2 min-w-[360px] shrink-0 flex-col border-r border-hairline bg-sidebar">
            <div className="space-y-2 border-b border-hairline p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11.5px] font-semibold uppercase tracking-wider text-muted">
                  Versions ({filteredVersions.length}
                  {filteredVersions.length !== (view?.versions.length ?? 0) ? ` of ${view?.versions.length ?? 0}` : ""})
                </span>
                <SelectDropdown
                  label="Kind filter"
                  value={opFilter}
                  onChange={setOpFilter}
                  options={KIND_FILTERS}
                  className="w-56"
                />
              </div>
              <div className="relative">
                <Search size={12} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
                <input
                  value={versionQuery}
                  onChange={(e) => setVersionQuery(e.target.value)}
                  placeholder="Filter What…"
                  aria-label="Filter What"
                  className="h-7.5 w-full rounded-[6px] border border-hairline bg-field pl-7 pr-2 text-[12px] text-fg outline-none focus:border-accent"
                />
              </div>
              <label className="inline-flex items-center gap-1.5 text-[11.5px] text-muted">
                <input
                  type="checkbox"
                  checked={hideEmpty}
                  onChange={(e) => setHideEmpty(e.target.checked)}
                  className="accent-[var(--accent)]"
                />
                Hide versions without entry changes
              </label>
            </div>

            <div className="flex-1 overflow-y-auto p-1.5 space-y-1">
              {loading && !view ? (
                <div className="py-12 text-center text-[12.5px] text-muted">Loading history…</div>
              ) : filteredVersions.length === 0 ? (
                <div className="px-4 py-12 text-center text-[12.5px] text-muted">
                  {view?.enabled
                    ? "No versions recorded yet. Save, extract, or refine glossary terms to capture history."
                    : "Diff tracking is off. Toggle Track changes above to start recording every version."}
                </div>
              ) : (
                filteredVersions.map((v) => {
                  const active = v.id === selectedNewer;
                  return (
                    <button
                      key={v.id}
                      type="button"
                      onClick={() => {
                        setSelectedNewer(v.id);
                        setCompareAgainst("__prev__");
                      }}
                      className={`w-full rounded-[8px] border px-3 py-2 text-left transition-colors ${
                        active
                          ? "border-accent/50 bg-accent-soft"
                          : "border-transparent hover:bg-card-hover"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <span className="min-w-0 break-words text-[12.5px] font-medium text-fg" title={v.tooltip || v.label}>
                          {kindTagClass(v) && (
                            <span className={`mr-1.5 rounded px-1 py-px text-[10.5px] font-semibold ${kindTagClass(v)}`}>
                              {v.label.split(" · ")[0]}
                            </span>
                          )}
                          <span>{kindTagClass(v) ? v.label.split(" · ").slice(1).join(" · ") : v.label}</span>
                        </span>
                        <span className="shrink-0 font-mono text-[10.5px] text-muted tabular-nums">
                          {isPassVersion(v) && v.entries_before != null
                            ? `${v.entries_before} → ${v.entries} terms`
                            : `${v.entries} terms`}
                        </span>
                      </div>
                      <div className="mt-1 flex items-center justify-between gap-2 text-[11px] tabular-nums">
                        <span className="font-mono text-muted">{formatTimestamp(v.time)}</span>
                        <span className="flex items-center gap-1.5 font-mono font-semibold">
                          {v.added > 0 && <span className="text-emerald-400">+{v.added}</span>}
                          {v.removed > 0 && <span className="text-rose-400">−{v.removed}</span>}
                          {v.modified > 0 && <span className="text-amber-400">~{v.modified}</span>}
                          {v.added === 0 && v.removed === 0 && v.modified === 0 && (
                            <span className="text-muted">no diff</span>
                          )}
                        </span>
                      </div>
                      {v.note && (
                        <div className="mt-0.5 truncate font-mono text-[10.5px] text-muted">
                          Note: {v.note}
                        </div>
                      )}
                    </button>
                  );
                })
              )}
            </div>
          </aside>

          {/* Right Diff Viewer Pane */}
          <div className="flex min-w-0 flex-1 flex-col">
            {diffTitle && (
              <div
                className="truncate border-b border-hairline bg-card px-4 py-1.5 text-[12px] font-medium text-fg"
                title={selectedVersionObj?.tooltip || diffTitle}
              >
                {diffTitle}
              </div>
            )}
            {/* Compare Bar + Tabs */}
            <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-hairline bg-card/60 px-4 py-2.5">
              <div className="flex flex-wrap items-center gap-2 text-[12px]">
                <div role="tablist" className="inline-flex rounded-[7px] border border-hairline bg-field p-0.5">
                  {([
                    ["entries", `Entries (${diffResult?.changes.length ?? 0})`],
                    ["file", `File Diff (${diffResult?.lines.length ?? 0})`],
                  ] as Array<[DiffTab, string]>).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      role="tab"
                      aria-selected={tab === id}
                      onClick={() => setTab(id)}
                      className={`rounded-[5px] px-2.5 py-1 text-[11.5px] font-medium tabular-nums transition-colors ${
                        tab === id ? "bg-card text-fg shadow-sm" : "text-muted hover:text-fg"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {selectedNewer && (
                  <div className="flex items-center gap-1.5">
                    <span className="text-muted">Compare against:</span>
                    <SelectDropdown
                      label="Compare against version"
                      value={compareAgainst}
                      onChange={setCompareAgainst}
                      options={compareOptions}
                      className="w-52"
                    />
                  </div>
                )}
              </div>

              {diffResult && (
                <div className="flex items-center gap-2 font-mono text-[11.5px] tabular-nums">
                  <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-semibold text-emerald-400">
                    +{diffResult.counts.added ?? 0} added
                  </span>
                  <span className="rounded-full bg-rose-500/15 px-2 py-0.5 font-semibold text-rose-400">
                    −{diffResult.counts.removed ?? 0} removed
                  </span>
                  <span className="rounded-full bg-amber-500/15 px-2 py-0.5 font-semibold text-amber-400">
                    ~{diffResult.counts.modified ?? 0} modified
                  </span>
                </div>
              )}
            </div>

            {/* Entry Filters Row (shown in Entry Diff tab) */}
            {tab === "entries" && diffResult && (
              <div className="flex flex-wrap items-center gap-2 border-b border-hairline bg-card/35 px-4 py-2 text-[12px]">
                <div className="flex items-center gap-1">
                  {([
                    ["added", "+ Added", "border-emerald-500/40 bg-emerald-500/15 text-emerald-400"],
                    ["removed", "− Removed", "border-rose-500/40 bg-rose-500/15 text-rose-400"],
                    ["modified", "~ Modified", "border-amber-500/40 bg-amber-500/15 text-amber-400"],
                  ] as Array<[ChangeKind, string, string]>).map(([k, lbl, activeCls]) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => toggleKind(k)}
                      className={`rounded-[6px] border px-2 py-0.5 text-[11.5px] font-medium transition-colors ${
                        activeKinds.has(k)
                          ? activeCls
                          : "border-hairline bg-field text-muted opacity-60 hover:opacity-100"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>

                {diffResult.entry_types.length > 0 && (
                  <SelectDropdown
                    label="Filter entry type"
                    value={typeFilter}
                    onChange={setTypeFilter}
                    className="w-36"
                    options={[
                      { value: "all", label: "All types" },
                      ...diffResult.entry_types.map((t) => ({ value: t, label: t })),
                    ]}
                  />
                )}

                {diffResult.changed_fields.length > 0 && (
                  <SelectDropdown
                    label="Filter changed field"
                    value={fieldFilter}
                    onChange={setFieldFilter}
                    className="w-36"
                    options={[
                      { value: "all", label: "All fields" },
                      ...diffResult.changed_fields.map((f) => ({ value: f, label: f })),
                    ]}
                  />
                )}

                <div className="relative flex-1 min-w-[160px]">
                  <Search size={12} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
                  <input
                    value={searchDraft}
                    onChange={(e) => setSearchDraft(e.target.value)}
                    placeholder="Filter changed terms…"
                    className="h-7.5 w-full rounded-[6px] border border-hairline bg-field pl-7 pr-2 text-[12px] text-fg outline-none focus:border-accent"
                  />
                </div>

                <button
                  type="button"
                  onClick={() => handleToggleWrap(!textWrap)}
                  title="Toggle text wrapping"
                  className={`inline-flex items-center gap-1 rounded-[6px] border px-2 py-1 text-[11.5px] font-medium ${
                    textWrap
                      ? "border-accent/40 bg-accent-soft text-accent"
                      : "border-hairline bg-field text-muted hover:text-fg"
                  }`}
                >
                  <WrapText size={12} /> Wrap
                </button>
              </div>
            )}

            {/* Main Diff Content */}
            <div className="min-h-0 flex-1 overflow-y-auto p-4">
              {diffLoading ? (
                <div className="flex h-full items-center justify-center gap-2 text-[13px] text-muted">
                  <RefreshCw size={15} className="animate-spin text-accent" /> Computing diff…
                </div>
              ) : !selectedNewer || !diffResult ? (
                <div className="flex h-full items-center justify-center text-[13px] text-muted">
                  Select a version on the left to inspect GitHub-style entry and file diffs.
                </div>
              ) : tab === "entries" ? (
                filteredChanges.length === 0 ? (
                  <div className="py-16 text-center text-[13px] text-muted">
                    No entry changes match the active filters.
                  </div>
                ) : (
                  <div className="space-y-2">
                    {filteredChanges.map((item) => {
                      const borderCls =
                        item.kind === "added"
                          ? "border-l-emerald-500 bg-emerald-500/[0.04]"
                          : item.kind === "removed"
                            ? "border-l-rose-500 bg-rose-500/[0.04]"
                            : "border-l-amber-500 bg-amber-500/[0.04]";
                      const badgeCls =
                        item.kind === "added"
                          ? "bg-emerald-500/15 text-emerald-400"
                          : item.kind === "removed"
                            ? "bg-rose-500/15 text-rose-400"
                            : "bg-amber-500/15 text-amber-400";
                      const mark = item.kind === "added" ? "+" : item.kind === "removed" ? "−" : "~";
                      return (
                        <div
                          key={`${item.kind}:${item.key}`}
                          className={`rounded-[8px] border border-hairline border-l-[3px] px-3.5 py-2.5 ${borderCls}`}
                        >
                          <div className="flex flex-wrap items-center gap-2">
                            <span className={`inline-flex h-5 w-5 items-center justify-center rounded font-mono text-[12px] font-bold ${badgeCls}`}>
                              {mark}
                            </span>
                            {item.type && (
                              <span className="rounded bg-field px-1.5 py-0.5 text-[10.5px] font-medium text-muted">
                                {item.type}
                              </span>
                            )}
                            <span className="font-semibold text-fg select-text">{item.raw}</span>
                            {item.kind === "modified" && item.old_translated !== item.translated ? (
                              <span className={`text-[12.5px] select-text ${textWrap ? "break-words" : "truncate"}`}>
                                <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-rose-300 line-through">
                                  {item.old_translated || "(empty)"}
                                </span>
                                <span className="mx-1.5 text-muted">→</span>
                                <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300">
                                  {item.translated || "(empty)"}
                                </span>
                              </span>
                            ) : (
                              <span className={`text-[12.5px] text-fg/90 select-text ${textWrap ? "break-words" : "truncate"}`}>
                                {item.translated || item.old_translated}
                              </span>
                            )}
                          </div>
                          {item.fields.filter((f) => f.field !== "raw_name" && f.field !== "translated_name").length > 0 && (
                            <div className="mt-2 space-y-1 border-t border-hairline/70 pt-1.5 text-[11.5px]">
                              {item.fields
                                .filter((f) => f.field !== "raw_name" && f.field !== "translated_name")
                                .map((f) => (
                                  <div
                                    key={f.field}
                                    className={`flex gap-2 font-mono ${textWrap ? "flex-wrap break-words" : "truncate"}`}
                                  >
                                    <span className="w-24 shrink-0 text-muted">{f.field}:</span>
                                    {f.old && (
                                      <span className="rounded bg-rose-500/15 px-1 text-rose-300">
                                        − {f.old}
                                      </span>
                                    )}
                                    {f.new && (
                                      <span className="rounded bg-emerald-500/15 px-1 text-emerald-300">
                                        + {f.new}
                                      </span>
                                    )}
                                  </div>
                                ))}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )
              ) : diffResult.lines.length === 0 ? (
                <div className="py-16 text-center text-[13px] text-muted">
                  No file line differences between these versions.
                </div>
              ) : (
                <div className="overflow-x-auto rounded-[9px] border border-hairline bg-[#0d1117] font-mono text-[12px] leading-[1.6] select-text">
                  {diffResult.lines.map((row, idx) => {
                    const rowCls =
                      row.kind === "hunk"
                        ? "bg-[#1c2b41] text-[#79c0ff] font-semibold"
                        : row.kind === "added"
                          ? "bg-[#12361f] text-[#aff5b4]"
                          : row.kind === "removed"
                            ? "bg-[#4a1d1f] text-[#ffdcd7]"
                            : "text-[#c9d1d9]";
                    const sign =
                      row.kind === "added" ? "+" : row.kind === "removed" ? "-" : row.kind === "context" ? " " : "";
                    return (
                      <div key={idx} className={`flex ${rowCls}`}>
                        <span className="w-11 shrink-0 select-none border-r border-white/10 px-2 text-right text-[11px] opacity-55 tabular-nums">
                          {row.old ?? ""}
                        </span>
                        <span className="w-11 shrink-0 select-none border-r border-white/10 px-2 text-right text-[11px] opacity-55 tabular-nums">
                          {row.new ?? ""}
                        </span>
                        <span className="w-5 shrink-0 select-none text-center font-bold opacity-80">{sign}</span>
                        <span className={`min-w-0 flex-1 pr-3 ${textWrap ? "whitespace-pre-wrap break-words" : "whitespace-pre"}`}>
                          {row.text}
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Bottom Actions Bar */}
            <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline bg-card px-4 py-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={!selectedVersionObj || selectedIsPass || restoring}
                  title={
                    selectedIsPass
                      ? "A deduplication pass or stop is not a saved file: restore a file version instead."
                      : undefined
                  }
                  onClick={() => setConfirmRestore(true)}
                  className="inline-flex items-center gap-1.5 rounded-[7px] bg-accent px-3 py-1.5 text-[12px] font-semibold text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
                >
                  <RotateCcw size={12} />
                  {restoring ? "Restoring…" : "Restore this version"}
                </button>
                <button
                  type="button"
                  disabled={!diffResult}
                  onClick={handleCopyDiff}
                  className="inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
                >
                  {copied ? <Check size={12} className="text-ok" /> : <Copy size={12} />}
                  {copied ? "Copied" : "Copy diff"}
                </button>
                <button
                  type="button"
                  disabled={!diffResult}
                  onClick={handleExportDiff}
                  className="inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
                >
                  <Download size={12} /> Export diff
                </button>
                {view?.history_dir && (
                  <button
                    type="button"
                    onClick={() => void revealPath(view.history_dir)}
                    className="inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
                  >
                    <FolderOpen size={12} /> History folder
                  </button>
                )}
              </div>

              <button
                type="button"
                disabled={(view?.versions.length ?? 0) === 0}
                onClick={() => setConfirmClear(true)}
                className="inline-flex items-center gap-1.5 rounded-[7px] border border-danger/35 bg-danger/10 px-2.5 py-1.5 text-[12px] font-medium text-danger hover:bg-danger/15 disabled:opacity-40"
              >
                <Trash2 size={12} /> Clear history
              </button>
            </footer>
          </div>
        </div>
      </div>

      <ConfirmModal
        open={confirmRestore}
        title="Restore Glossary Version?"
        message={`Restore the glossary to "${selectedVersionObj?.label ?? selectedNewer}" (${selectedVersionObj?.entries ?? 0} terms)? Your current glossary will be saved as a version first so nothing is lost.`}
        confirmLabel="Restore Version"
        onCancel={() => setConfirmRestore(false)}
        onConfirm={() => void handleRestore()}
      />

      <ConfirmModal
        open={confirmClear}
        title="Clear Diff History?"
        message="This permanently deletes all recorded glossary snapshots for this book. Your current glossary file is not modified."
        confirmLabel="Clear History"
        danger
        onCancel={() => setConfirmClear(false)}
        onConfirm={() => void handleClear()}
      />
    </div>
  );
}
