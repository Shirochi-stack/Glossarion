import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  AlertTriangle, CheckCircle2, ChevronLeft, ChevronRight, FileEdit, FileText,
  Pencil, Play, Plus, RefreshCw, RotateCcw, Save, Search, SlidersHorizontal, Sparkles, X, Zap,
} from "lucide-react";
import type { QaChapter, QaDiffData, QaIssue } from "../../lib/api";
import { openFile } from "../../lib/platform";
import { Modal } from "../../components/Modal";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { SdlxliffReviewModal } from "../progress/SdlxliffReviewModal";
import { qaAutoSearchOutput, qaScanInputs, qaScanReady } from "./scanTarget";

const SCAN_MODES = [
  {
    id: "quick-scan",
    title: "Quick Scan",
    badge: "Fast",
    desc: "Fast structural, foreign-character, AI artifact, and lightweight duplicate checks.",
  },
  {
    id: "ai-hunter",
    title: "AI Hunter",
    badge: "Semantic",
    desc: "Multi-method semantic + MinHash duplicate and anomaly detection across chapters.",
  },
  {
    id: "deep",
    title: "Deep Scan",
    badge: "Thorough",
    desc: "Comprehensive full-text and cross-chapter comparison for maximum accuracy.",
  },
  {
    id: "custom",
    title: "Custom Mode",
    badge: "Configured",
    desc: "Uses your custom similarity, semantic, and structural thresholds from Settings.",
  },
] as const;

const CLASS_LABEL: Record<string, string> = {
  glossary: "Glossary Suggestions",
  Glossary: "Glossary Suggestions",
  untranslated: "Foreign Text",
  "Foreign Text": "Foreign Text",
  ai_artifact: "AI Artifacts",
  "AI Artifacts": "AI Artifacts",
  tags: "Tags & HTML",
  "Tags & HTML": "Tags & HTML",
  truncation: "Truncation",
  Truncation: "Truncation",
  duplicate: "Duplicates",
  Duplicates: "Duplicates",
  missing_image: "Missing Images",
  repetition: "Repetition",
};

function formatIssueClass(cls: string): string {
  return CLASS_LABEL[cls] ?? CLASS_LABEL[cls.toLowerCase()] ?? cls;
}

const CLASS_BADGE: Record<string, string> = {
  Duplicates: "bg-amber-500/15 text-amber-500",
  duplicate: "bg-amber-500/15 text-amber-500",
  "Foreign Text": "bg-rose-500/15 text-rose-500",
  untranslated: "bg-rose-500/15 text-rose-500",
  Truncation: "bg-orange-500/15 text-orange-500",
  truncation: "bg-orange-500/15 text-orange-500",
  "AI Artifacts": "bg-violet-500/15 text-violet-400",
  ai_artifact: "bg-violet-500/15 text-violet-400",
  Glossary: "bg-accent-soft text-accent",
  glossary: "bg-accent-soft text-accent",
  "Tags & HTML": "bg-sky-500/15 text-sky-400",
  tags: "bg-sky-500/15 text-sky-400",
  missing_image: "bg-sky-500/15 text-sky-400",
  repetition: "bg-amber-500/15 text-amber-500",
  Other: "bg-[var(--hairline)] text-muted",
};

function renderHighlighted(text: string, token?: string, markCls = "rounded bg-accent/25 px-1 font-semibold text-fg ring-1 ring-accent/45") {
  if (!text) return "—";
  if (!token) return text;
  const parts = text.split(token);
  if (parts.length === 1) return text;
  return parts.map((part, idx) => (
    <span key={idx}>
      {part}
      {idx < parts.length - 1 && <mark className={markCls}>{token}</mark>}
    </span>
  ));
}

export function QAWorkspace() {
  const { api, books, activeBookPath, currentJob, runJob, setWorkspace } = useWorkspace(
    useShallow((s) => ({
      api: s.api,
      books: s.books,
      activeBookPath: s.activeBookPath,
      currentJob: s.currentJob,
      runJob: s.runJob,
      setWorkspace: s.setWorkspace,
    })),
  );
  const { config, setValue, goTo } = useSettings();
  const [folder, setFolder] = useState("");
  const [chapters, setChapters] = useState<QaChapter[]>([]);
  const [latestReport, setLatestReport] = useState("");
  const [issueCounts, setIssueCounts] = useState<Record<string, number>>({});
  const [classFilter, setClassFilter] = useState<string>("All");
  const [flaggedOnly, setFlaggedOnly] = useState(true);
  const [selectedId, setSelectedId] = useState<string>("");
  const [diff, setDiff] = useState<QaDiffData | null>(null);
  const [loadingDiff, setLoadingDiff] = useState(false);
  const [inlineFilter, setInlineFilter] = useState<"All" | "Glossary" | "Tags">("All");
  const [strictTerms, setStrictTerms] = useState(false);
  const [activeIssue, setActiveIssue] = useState<QaIssue | null>(null);
  const [ignored, setIgnored] = useState<Set<string>>(() => new Set());
  const [editingRow, setEditingRow] = useState<number | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const [savingEdit, setSavingEdit] = useState(false);
  const [aliasIssueId, setAliasIssueId] = useState<string | null>(null);
  const [aliasDraft, setAliasDraft] = useState("");
  const [savingAlias, setSavingAlias] = useState(false);
  const [scanModalOpen, setScanModalOpen] = useState(false);
  const [selectedScanMode, setSelectedScanMode] = useState<string>("quick-scan");
  const [manualScanFolder, setManualScanFolder] = useState("");
  const [sdlReviewKey, setSdlReviewKey] = useState<string | null>(null);
  const [retransNotice, setRetransNotice] = useState("");
  const rowRefs = useRef<Record<number, HTMLDivElement | null>>({});
  const detailPaneRef = useRef<HTMLDivElement | null>(null);
  const lastChapterIdRef = useRef<string>("");

  const activeFolder = useMemo(
    () =>
      books.find(
        (b) => b.path === activeBookPath || b.source_path === activeBookPath || b.output_folder === activeBookPath,
      )?.output_folder,
    [books, activeBookPath],
  );

  const isScanning =
    !!currentJob &&
    currentJob.kind === "qa" &&
    ["queued", "running", "waiting", "stopping"].includes(currentJob.state);

  const loadChapters = useCallback(async () => {
    if (!api) return;
    try {
      const res = await api.qaChapters(activeFolder);
      setFolder(res.folder || activeFolder || "");
      setChapters(res.chapters);
      setLatestReport(res.latest_report || "");
      setIssueCounts(res.issue_counts || {});
      const hasFlagged = res.chapters.some((c) => c.qa_failed || c.issue_count > 0);
      setFlaggedOnly(hasFlagged);
      setSelectedId((prev) => {
        if (prev && res.chapters.some((c) => c.id === prev)) return prev;
        const firstFlagged = res.chapters.find((c) => c.qa_failed || c.issue_count > 0);
        return firstFlagged?.id ?? res.chapters[0]?.id ?? "";
      });
    } catch { /* ignore */ }
  }, [api, activeFolder]);

  useEffect(() => {
    void loadChapters();
  }, [loadChapters]);

  // Refresh automatically when a QA scan or Partial.b/b2 refinement job finishes
  useEffect(() => {
    if ((currentJob?.kind === "qa" || currentJob?.kind === "refine") && currentJob.state === "done") {
      void loadChapters();
    }
  }, [currentJob?.kind, currentJob?.state, loadChapters]);

  const issueClassTabs = useMemo(() => {
    const entries = Object.entries(issueCounts).filter(([, n]) => n > 0);
    entries.sort((a, b) => b[1] - a[1]);
    return entries;
  }, [issueCounts]);

  const filteredChapters = useMemo(() => {
    return chapters.filter((c) => {
      if (flaggedOnly && !c.qa_failed && c.issue_count === 0) return false;
      if (classFilter !== "All") {
        const classes = c.issue_classes ?? [];
        if (!classes.includes(classFilter)) return false;
      }
      return true;
    });
  }, [chapters, flaggedOnly, classFilter]);

  const currentChapter = useMemo(
    () =>
      filteredChapters.find((c) => c.id === selectedId) ??
      chapters.find((c) => c.id === selectedId) ??
      filteredChapters[0] ??
      chapters[0] ??
      null,
    [filteredChapters, chapters, selectedId],
  );

  const currentIdx = useMemo(
    () => (currentChapter ? filteredChapters.findIndex((c) => c.id === currentChapter.id) : -1),
    [filteredChapters, currentChapter],
  );

  useEffect(() => {
    if (!api || !currentChapter) {
      setDiff(null);
      setActiveIssue(null);
      setLoadingDiff(false);
      return;
    }
    let cancelled = false;
    const chapterChanged = lastChapterIdRef.current !== currentChapter.id;
    lastChapterIdRef.current = currentChapter.id;
    if (chapterChanged) {
      setDiff(null);
      if (detailPaneRef.current) {
        detailPaneRef.current.scrollTop = 0;
      }
    }
    setLoadingDiff(true);
    setActiveIssue(null);
    setIgnored(new Set());
    setEditingRow(null);
    setAliasIssueId(null);
    void api
      .qaDiff(currentChapter.id, folder || activeFolder, strictTerms)
      .then((d) => {
        if (cancelled) return;
        setDiff(d);
        setActiveIssue(d.issues[0] ?? null);
      })
      .finally(() => {
        if (!cancelled) setLoadingDiff(false);
      });
    return () => {
      cancelled = true;
    };
  }, [api, currentChapter?.id, folder, activeFolder, strictTerms]);

  const visibleInlineIssues = useMemo(() => {
    const all = (diff?.issues ?? []).filter((i) => !ignored.has(i.id));
    if (inlineFilter === "All") return all;
    const target = inlineFilter.toLowerCase();
    return all.filter((i) => i.category.toLowerCase() === target);
  }, [diff, inlineFilter, ignored]);

  const saveInlineEdit = async (p: QaDiffData["paragraphs"][number]) => {
    if (!api || !currentChapter) return;
    const targetStart = p.tr_index && p.tr_index > 0 ? p.tr_index : p.index;
    const targetEnd = p.tr_end && p.tr_end >= targetStart ? p.tr_end : targetStart;
    setSavingEdit(true);
    try {
      const updated = await api.qaFix(
        currentChapter.id,
        targetStart,
        editDraft,
        folder || activeFolder,
        targetEnd,
        strictTerms,
      );
      setDiff(updated);
      setActiveIssue(updated.issues[0] ?? null);
      setEditingRow(null);
    } finally {
      setSavingEdit(false);
    }
  };

  const saveAllowedAlias = async (issue: QaIssue) => {
    if (!api || !currentChapter || !aliasDraft.trim()) return;
    setSavingAlias(true);
    try {
      const updated = await api.qaAllowAlias(
        currentChapter.id,
        issue.token,
        aliasDraft.trim(),
        folder || activeFolder,
        strictTerms,
      );
      setDiff(updated);
      setActiveIssue(updated.issues[0] ?? null);
      setAliasIssueId(null);
      setAliasDraft("");
      setRetransNotice(`Saved alias "${aliasDraft.trim()}" for ${issue.token}.`);
      setTimeout(() => setRetransNotice(""), 3500);
    } finally {
      setSavingAlias(false);
    }
  };

  const autoFixSafe = async () => {
    if (!api || !currentChapter || !diff) return;
    for (const issue of visibleInlineIssues.filter((i) => i.category.toLowerCase() === "tags" && i.token)) {
      const p = diff.paragraphs.find((x) => x.index === issue.paragraph);
      if (p) {
        const targetStart = p.tr_index && p.tr_index > 0 ? p.tr_index : p.index;
        const targetEnd = p.tr_end && p.tr_end >= targetStart ? p.tr_end : targetStart;
        await api.qaFix(
          currentChapter.id,
          targetStart,
          p.translation.replace(issue.token, "").trim(),
          folder || activeFolder,
          targetEnd,
          strictTerms,
        );
      }
    }
    const updated = await api.qaDiff(currentChapter.id, folder || activeFolder, strictTerms);
    setDiff(updated);
  };

  const markChapterPending = async (ch: QaChapter) => {
    if (!api || !folder) return;
    await api.resetProgress(folder, [ch.id]);
    setRetransNotice(`Marked ${ch.title} as Pending for retranslation.`);
    setTimeout(() => setRetransNotice(""), 3500);
    await loadChapters();
  };

  const flaggedChapters = useMemo(
    () => chapters.filter((c) => c.qa_failed || c.issue_count > 0),
    [chapters],
  );
  const flaggedTotal = flaggedChapters.length;
  const isResolving =
    currentJob?.kind === "refine" &&
    ["queued", "running", "waiting", "stopping"].includes(currentJob.state);

  const resolveQaWithPartial = async (mode: "partial.b" | "partial.b2", chapterIds: string[]) => {
    const target = folder || activeFolder || activeBookPath;
    if (!target || chapterIds.length === 0) return;
    setRetransNotice(
      `Started ${mode === "partial.b" ? "Partial B" : "Partial B2"} QA fix for ${chapterIds.length} chapter${chapterIds.length === 1 ? "" : "s"}…`,
    );
    setTimeout(() => setRetransNotice(""), 4500);
    await runJob("refine", [target], {
      mode,
      chapter_keys: chapterIds,
      force: true,
    });
  };

  const autoSearchOutput = qaAutoSearchOutput(config as Record<string, unknown>);

  const quickSampleSize = Number(
    (config.qa_scanner_settings as Record<string, unknown> | undefined)?.quick_scan_sample_size ?? 1000,
  );

  return (
    <div className="flex h-full flex-col bg-canvas">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-6 py-3.5">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 rounded-[8px] border border-hairline bg-card px-2 py-1">
            <button
              aria-label="Previous chapter"
              disabled={currentIdx <= 0}
              onClick={() => currentIdx > 0 && setSelectedId(filteredChapters[currentIdx - 1].id)}
              className="rounded p-1 text-muted hover:text-fg disabled:opacity-30"
            >
              <ChevronLeft size={14} />
            </button>
            <span className="min-w-[160px] truncate text-center text-[13px] font-medium text-fg">
              {currentChapter ? currentChapter.title : "No chapter loaded"}
            </span>
            <button
              aria-label="Next chapter"
              disabled={currentIdx < 0 || currentIdx >= filteredChapters.length - 1}
              onClick={() => currentIdx >= 0 && currentIdx < filteredChapters.length - 1 && setSelectedId(filteredChapters[currentIdx + 1].id)}
              className="rounded p-1 text-muted hover:text-fg disabled:opacity-30"
            >
              <ChevronRight size={14} />
            </button>
          </div>

          {/* Issue Class Filter Bar */}
          <div role="tablist" className="inline-flex flex-wrap items-center gap-1 rounded-[8px] bg-[var(--hairline)] p-0.5">
            <button
              role="tab"
              aria-selected={classFilter === "All"}
              onClick={() => setClassFilter("All")}
              className={`rounded-[6px] px-2.5 py-1 text-[12px] font-medium ${
                classFilter === "All" ? "bg-[var(--hairline-strong)] text-fg" : "text-muted hover:text-fg"
              }`}
            >
              All ({flaggedTotal})
            </button>
            {issueClassTabs.map(([cls, cnt]) => (
              <button
                key={cls}
                role="tab"
                aria-selected={classFilter === cls}
                onClick={() => {
                  setClassFilter(cls);
                  setFlaggedOnly(true);
                }}
                className={`rounded-[6px] px-2.5 py-1 text-[12px] font-medium ${
                  classFilter === cls ? "bg-[var(--hairline-strong)] text-fg" : "text-muted hover:text-fg"
                }`}
              >
                {formatIssueClass(cls)} ({cnt})
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          {latestReport && (
            <button
              type="button"
              onClick={() => void openFile(latestReport)}
              className="flex items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-3 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
            >
              <FileText size={13} /> Open QA Report
            </button>
          )}
          {flaggedTotal > 0 && (
            <button
              type="button"
              disabled={isScanning || isResolving}
              onClick={() => void resolveQaWithPartial("partial.b2", flaggedChapters.map((c) => c.id))}
              title="Batch-repair all QA-flagged fragments across chapters using Partial B2"
              className="flex items-center gap-1.5 rounded-[8px] border border-accent/40 bg-accent-soft px-3 py-1.5 text-[12px] font-medium text-accent hover:opacity-90 disabled:opacity-40"
            >
              <Zap size={13} />
              {isResolving ? "Fixing QA…" : `Fix All QA (${flaggedTotal}) · Partial B2`}
            </button>
          )}
          <button
            type="button"
            disabled={!visibleInlineIssues.length}
            onClick={() => void autoFixSafe()}
            className="flex items-center gap-1.5 rounded-[8px] bg-ok px-3 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95 disabled:opacity-40"
          >
            <Sparkles size={13} /> Auto-Fix Safe
          </button>
          <button
            type="button"
            disabled={!activeBookPath || isScanning}
            onClick={() => setScanModalOpen(true)}
            className="flex items-center gap-1.5 rounded-[8px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
          >
            {isScanning ? <RefreshCw size={13} className="animate-spin" /> : <Search size={13} />}
            {isScanning ? "Scanning…" : "Run QA Scan"}
          </button>
        </div>
      </header>

      {retransNotice && (
        <div className="border-b border-accent/25 bg-accent-soft px-6 py-2 text-[12.5px] font-medium text-accent">
          {retransNotice}
        </div>
      )}

      {/* Main Split: Left Flagged Chapters Sidebar + Right Inspector & Bilingual Diff */}
      <div className="flex min-h-0 flex-1">
        {/* Left Sidebar */}
        <aside className="flex w-[270px] shrink-0 flex-col border-r border-hairline bg-sidebar">
          <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-muted">
              {flaggedOnly ? `Flagged (${filteredChapters.length})` : `All Chapters (${filteredChapters.length})`}
            </span>
            <button
              type="button"
              onClick={() => setFlaggedOnly((v) => !v)}
              className="text-[11.5px] font-medium text-accent hover:underline"
            >
              {flaggedOnly ? "Show all" : "Flagged only"}
            </button>
          </div>
          <div className="flex-1 overflow-y-auto p-1.5 space-y-1">
            {filteredChapters.length === 0 ? (
              <div className="px-3 py-8 text-center text-[12px] text-muted">
                {flaggedOnly ? "No QA-flagged chapters 🎉" : "No translated chapters yet."}
              </div>
            ) : (
              filteredChapters.map((ch) => {
                const sel = ch.id === currentChapter?.id;
                return (
                  <button
                    key={ch.id}
                    type="button"
                    onClick={() => setSelectedId(ch.id)}
                    className={`w-full rounded-[8px] px-3 py-2 text-left transition-colors ${
                      sel ? "bg-accent-soft ring-1 ring-accent/35" : "hover:bg-card-hover"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-[12.5px] font-medium text-fg">{ch.title}</span>
                      {ch.qa_failed || ch.issue_count > 0 ? (
                        <span className="shrink-0 rounded-full bg-danger/15 px-1.5 py-0.5 font-mono text-[10.5px] font-semibold text-danger tabular-nums">
                          {ch.issue_count || 1}
                        </span>
                      ) : (
                        <CheckCircle2 size={13} className="shrink-0 text-ok/70" />
                      )}
                    </div>
                    {(ch.issue_classes?.length ?? 0) > 0 && (
                      <div className="mt-1 flex flex-wrap gap-1">
                        {ch.issue_classes!.slice(0, 3).map((cls) => (
                          <span
                            key={cls}
                            className={`rounded-full px-1.5 py-0.2 text-[10px] font-medium ${CLASS_BADGE[cls] ?? CLASS_BADGE.Other}`}
                          >
                            {formatIssueClass(cls)}
                          </span>
                        ))}
                      </div>
                    )}
                  </button>
                );
              })
            )}
          </div>
        </aside>

        {/* Right Column: Pinned Issue Bubbles Bar + Block-Scrolling Diff Pane */}
        <div className="flex min-w-0 flex-1 flex-col">
          {/* Pinned Inline Issue Bubbles & Strictness Sub-bar (always visible while scrolling) */}
          {diff && diff.paragraphs.length > 0 && (
            <div className="shrink-0 border-b border-hairline bg-card/75 px-6 py-2.5">
              <div className="flex w-full flex-wrap items-center justify-between gap-2">
                <div className="flex max-h-20 flex-1 flex-wrap items-center gap-1.5 overflow-y-auto pr-1">
                  {visibleInlineIssues.length === 0 ? (
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-ok/30 bg-ok/10 px-3 py-1 text-[12px] font-medium text-ok">
                      <CheckCircle2 size={12} /> No inline issues detected
                      {!strictTerms && <span className="font-normal text-muted">· Names & structure verified</span>}
                    </span>
                  ) : (
                    visibleInlineIssues.slice(0, 30).map((issue) => {
                      const isGlossary = issue.category.toLowerCase() === "glossary";
                      const isAdvisory = issue.severity === "advisory";
                      return (
                        <button
                          key={issue.id}
                          type="button"
                          onClick={() => {
                            setActiveIssue(issue);
                            requestAnimationFrame(() => {
                              rowRefs.current[issue.paragraph]?.scrollIntoView({ block: "center", behavior: "smooth" });
                            });
                          }}
                          className={`flex items-center gap-1.5 rounded-full border px-3 py-1 text-[12px] font-medium transition-colors ${
                            activeIssue?.id === issue.id
                              ? "border-accent bg-accent-soft text-fg"
                              : "border-hairline bg-card text-fg/85 hover:bg-card-hover"
                          }`}
                        >
                          <span
                            className={`h-2 w-2 rounded-full ${
                              isAdvisory ? "bg-warn" : isGlossary ? "bg-accent" : "bg-warn"
                            }`}
                          />
                          <span>{isGlossary ? "Glossary Suggestion" : issue.label}</span>
                          {isGlossary && issue.token && (
                            <span className="font-mono text-[11px] text-muted">({issue.token})</span>
                          )}
                          <span className="font-mono text-[10.5px] text-muted tabular-nums">· ¶{issue.paragraph}</span>
                        </button>
                      );
                    })
                  )}
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  {ignored.size > 0 && (
                    <button
                      type="button"
                      onClick={() => {
                        const firstRestored = (diff?.issues ?? []).find((x) => ignored.has(x.id)) ?? diff?.issues[0] ?? null;
                        setIgnored(new Set());
                        if (firstRestored) {
                          setActiveIssue(firstRestored);
                        }
                      }}
                      title="Restore ignored suggestions on this chapter"
                      className="inline-flex items-center gap-1 rounded-[7px] border border-hairline bg-card px-2 py-1 text-[11.5px] font-medium text-muted hover:bg-card-hover hover:text-fg"
                    >
                      <RotateCcw size={11} />
                      <span>{ignored.size} ignored · Restore</span>
                    </button>
                  )}
                  {visibleInlineIssues.length > 0 && (
                    <div className="inline-flex items-center gap-0.5 rounded-[7px] border border-hairline bg-card px-1 py-0.5 text-[11px] text-muted tabular-nums">
                      <button
                        type="button"
                        aria-label="Previous issue"
                        onClick={() => {
                          const idx = visibleInlineIssues.findIndex((i) => i.id === activeIssue?.id);
                          const next = visibleInlineIssues[(idx <= 0 ? visibleInlineIssues.length : idx) - 1];
                          if (next) {
                            setActiveIssue(next);
                            requestAnimationFrame(() => {
                              rowRefs.current[next.paragraph]?.scrollIntoView({ block: "center", behavior: "smooth" });
                            });
                          }
                        }}
                        className="rounded p-0.5 hover:bg-card-hover hover:text-fg"
                      >
                        <ChevronLeft size={12} />
                      </button>
                      <span className="px-1">
                        {Math.max(1, visibleInlineIssues.findIndex((i) => i.id === activeIssue?.id) + 1)}/{visibleInlineIssues.length}
                      </span>
                      <button
                        type="button"
                        aria-label="Next issue"
                        onClick={() => {
                          const idx = visibleInlineIssues.findIndex((i) => i.id === activeIssue?.id);
                          const next = visibleInlineIssues[(idx + 1) % visibleInlineIssues.length];
                          if (next) {
                            setActiveIssue(next);
                            requestAnimationFrame(() => {
                              rowRefs.current[next.paragraph]?.scrollIntoView({ block: "center", behavior: "smooth" });
                            });
                          }
                        }}
                        className="rounded p-0.5 hover:bg-card-hover hover:text-fg"
                      >
                        <ChevronRight size={12} />
                      </button>
                    </div>
                  )}
                  <button
                    type="button"
                    role="switch"
                    aria-checked={strictTerms}
                    onClick={() => setStrictTerms((v) => !v)}
                    title="Include soft concepts, cultivation terms, skills, and items in glossary audit"
                    className={`inline-flex items-center gap-1.5 rounded-[7px] border px-2.5 py-1 text-[11.5px] font-medium transition-colors ${
                      strictTerms
                        ? "border-accent/40 bg-accent-soft text-accent"
                        : "border-hairline bg-card text-muted hover:text-fg"
                    }`}
                  >
                    <SlidersHorizontal size={11} />
                    Strict Terms
                  </button>
                  <div role="tablist" className="inline-flex shrink-0 rounded-[7px] bg-[var(--hairline)] p-0.5">
                    {(["All", "Glossary", "Tags"] as const).map((f) => (
                      <button
                        key={f}
                        role="tab"
                        aria-selected={inlineFilter === f}
                        onClick={() => setInlineFilter(f)}
                        className={`rounded-[5px] px-2 py-0.5 text-[11.5px] font-medium ${
                          inlineFilter === f ? "bg-card text-fg" : "text-muted hover:text-fg"
                        }`}
                      >
                        {f}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Right Detail Pane (pure block scroll container so cards never flex-shrink) */}
          <div ref={detailPaneRef} className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-6 py-4">
          {/* Scanner Findings Card for Selected Chapter */}
          {currentChapter && (currentChapter.qa_failed || currentChapter.issues.length > 0) && (
            <section className="mb-4 w-full rounded-[12px] border border-danger/30 bg-card p-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="flex items-center gap-2">
                  <AlertTriangle size={16} className="shrink-0 text-danger" />
                  <div>
                    <div className="text-[13.5px] font-semibold text-fg">
                      QA Findings — {currentChapter.title}
                    </div>
                    <div className="text-[11.5px] text-muted">{currentChapter.output_file}</div>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={isResolving || isScanning}
                    onClick={() => void resolveQaWithPartial("partial.b", [currentChapter.id])}
                    title="Repair only the QA-flagged paragraphs in this chapter in 1 batched request (Partial B)"
                    className="flex items-center gap-1.5 rounded-[7px] bg-ok px-2.5 py-1 text-[12px] font-semibold text-white hover:opacity-95 disabled:opacity-40"
                  >
                    <Zap size={12} /> Fix Chapter (Partial B)
                  </button>
                  {folder && (
                    <button
                      type="button"
                      onClick={() => setSdlReviewKey(currentChapter.id)}
                      className="flex items-center gap-1.5 rounded-[7px] border border-accent/40 bg-accent-soft px-2.5 py-1 text-[12px] font-medium text-accent hover:opacity-90"
                    >
                      <FileEdit size={12} /> Edit in SDLXLIFF
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => void markChapterPending(currentChapter)}
                    className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-2.5 py-1 text-[12px] font-medium text-fg hover:bg-card-hover"
                  >
                    <RotateCcw size={12} /> Mark for Retranslation
                  </button>
                </div>
              </div>
              <ul className="mt-3 space-y-1.5 text-[12.5px] text-fg/90">
                {(currentChapter.issues.length > 0 ? currentChapter.issues : ["Flagged by QA Scanner"]).map((iss, idx) => (
                  <li key={idx} className="flex items-start gap-2 rounded-[7px] bg-field px-3 py-1.5">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-danger" />
                    <span>{iss}</span>
                  </li>
                ))}
              </ul>
              {(currentChapter.issue_previews?.length ?? 0) > 0 && (
                <div className="mt-2.5 space-y-1 border-t border-hairline pt-2.5 text-[11.5px] text-muted">
                  {currentChapter.issue_previews!.map((pv, i) => (
                    <div key={i} className="truncate font-mono">{pv}</div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* Synchronized Bilingual Diff Viewer */}
          {loadingDiff && (!diff || diff.paragraphs.length === 0) ? (
            <div className="flex min-h-[60vh] flex-col items-center justify-center gap-2 text-muted">
              <RefreshCw size={18} className="animate-spin text-accent" />
              <div className="text-[13px] font-medium text-fg">Loading chapter alignment…</div>
            </div>
          ) : !diff || diff.paragraphs.length === 0 ? (
            <div className="flex min-h-[60vh] flex-col items-center justify-center gap-2 text-muted">
              <div className="text-[14px] font-medium text-fg">No paragraph diff available for this chapter</div>
              <div className="text-[12.5px]">Run a QA scan or select a translated chapter to inspect paragraph alignment.</div>
            </div>
          ) : (
            <div className="w-full rounded-[12px] border border-hairline bg-card">
              <div className="grid grid-cols-2 rounded-t-[11px] border-b border-hairline bg-field px-5 py-2 text-[11px] font-semibold uppercase tracking-wider text-muted">
                <span>Source</span>
                <span>Translation</span>
              </div>
              <div className="divide-y divide-[var(--hairline)]">
                {diff.paragraphs.map((p) => {
                  const pIssue = p.issues.find((i) => i.id === activeIssue?.id) ?? p.issues[0];
                  const isActiveRow = !!activeIssue && activeIssue.paragraph === p.index;
                  const isGlossary = pIssue?.category.toLowerCase() === "glossary";
                  const isEditing = editingRow === p.index;
                  const srcBadge = p.source_label && p.source_label.length > 0 ? p.source_label : String(p.index);
                  const trBadge =
                    p.tr_index && p.tr_index > 0
                      ? p.tr_end && p.tr_end > p.tr_index
                        ? `${p.tr_index}–${p.tr_end}`
                        : String(p.tr_index)
                      : "—";
                  const isMerged = srcBadge.includes("–") || trBadge.includes("–");
                  return (
                    <div
                      key={p.index}
                      ref={(el) => { rowRefs.current[p.index] = el; }}
                      className={`grid grid-cols-2 divide-x divide-[var(--hairline)] transition-colors ${
                        isActiveRow ? "bg-accent-soft/50 ring-1 ring-inset ring-accent/50" : ""
                      }`}
                    >
                      <div className="flex gap-3 px-5 py-3.5 text-[13.5px] leading-relaxed text-fg/85">
                        <div className="flex shrink-0 flex-col items-start gap-1">
                          <span className="font-mono text-[11.5px] text-muted tabular-nums">¶{srcBadge}</span>
                          {isMerged && (
                            <span className="rounded bg-[var(--hairline)] px-1 py-0.5 text-[9.5px] font-medium uppercase tracking-wide text-muted">
                              aligned
                            </span>
                          )}
                        </div>
                        <p className="m-0 whitespace-pre-line break-words">
                          {renderHighlighted(
                            p.source,
                            pIssue && isGlossary ? pIssue.token : undefined,
                          )}
                        </p>
                      </div>
                      <div className="relative px-5 py-3.5 text-[13.5px] leading-relaxed text-fg">
                        <div className="flex items-start gap-2.5">
                          <span className="mt-0.5 shrink-0 font-mono text-[11px] text-muted/80 tabular-nums">
                            ¶{trBadge}
                          </span>
                          <div className="min-w-0 flex-1">
                            {isEditing ? (
                              <div className="space-y-2">
                                <textarea
                                  rows={Math.max(3, Math.ceil(editDraft.length / 80))}
                                  value={editDraft}
                                  onChange={(e) => setEditDraft(e.target.value)}
                                  className="w-full rounded-[8px] border border-accent/60 bg-field p-2.5 text-[13px] leading-relaxed text-fg outline-none"
                                />
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="flex flex-wrap items-center gap-1.5">
                                    {pIssue?.expected && (
                                      <button
                                        type="button"
                                        onClick={() => setEditDraft((d) => `${d}${d.endsWith(" ") ? "" : " "}${pIssue.expected}`)}
                                        className="rounded-[6px] border border-hairline bg-card px-2 py-0.5 text-[11px] font-medium text-accent hover:bg-accent-soft"
                                      >
                                        + Insert “{pIssue.expected}”
                                      </button>
                                    )}
                                  </div>
                                  <div className="flex items-center gap-1.5">
                                    <button
                                      type="button"
                                      onClick={() => setEditingRow(null)}
                                      className="rounded-[6px] border border-hairline px-2.5 py-1 text-[11.5px] text-muted hover:text-fg"
                                    >
                                      Cancel
                                    </button>
                                    <button
                                      type="button"
                                      disabled={savingEdit}
                                      onClick={() => void saveInlineEdit(p)}
                                      className="inline-flex items-center gap-1 rounded-[6px] bg-accent px-2.5 py-1 text-[11.5px] font-medium text-white hover:opacity-95 disabled:opacity-40"
                                    >
                                      <Save size={11} /> {savingEdit ? "Saving…" : "Save"}
                                    </button>
                                  </div>
                                </div>
                              </div>
                            ) : (
                              <p className="m-0 whitespace-pre-line break-words">
                                {renderHighlighted(
                                  p.translation,
                                  pIssue && !isGlossary ? pIssue.token : undefined,
                                  "rounded bg-warn/25 px-1 font-semibold text-fg ring-1 ring-warn/50",
                                )}
                              </p>
                            )}

                            {!isEditing && pIssue && !ignored.has(pIssue.id) && pIssue.id === activeIssue?.id && (
                              <div className="mt-2.5 rounded-[9px] border border-hairline-strong bg-field px-3 py-2.5 text-[12px] shadow-[var(--shadow)]">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <div className="min-w-0">
                                    <div className="text-muted">
                                      {pIssue.expected ? `Glossary (${pIssue.token}) expects:` : "Detected issue:"}
                                    </div>
                                    <div className="font-semibold text-fg">{pIssue.expected || pIssue.token}</div>
                                    {pIssue.reason && (
                                      <div className="mt-0.5 text-[11px] text-muted">{pIssue.reason}</div>
                                    )}
                                  </div>
                                  <div className="flex flex-wrap items-center gap-1.5">
                                    <button
                                      type="button"
                                      onClick={() => {
                                        setEditingRow(p.index);
                                        setEditDraft(p.translation);
                                        setAliasIssueId(null);
                                      }}
                                      className="inline-flex items-center gap-1 rounded-[6px] bg-accent px-2.5 py-1 text-[11.5px] font-medium text-white hover:opacity-95"
                                    >
                                      <Pencil size={11} /> Edit
                                    </button>
                                    {currentChapter && (
                                      <button
                                        type="button"
                                        disabled={isResolving || isScanning}
                                        onClick={() => void resolveQaWithPartial("partial.b", [currentChapter.id])}
                                        title="Let the LLM rewrite flagged paragraphs in this chapter grammatically"
                                        className="inline-flex items-center gap-1 rounded-[6px] bg-ok px-2.5 py-1 text-[11.5px] font-medium text-white hover:opacity-95 disabled:opacity-40"
                                      >
                                        <Zap size={11} /> Partial B
                                      </button>
                                    )}
                                    {isGlossary && pIssue.token && (
                                      <button
                                        type="button"
                                        onClick={() => {
                                          setAliasIssueId(aliasIssueId === pIssue.id ? null : pIssue.id);
                                          setAliasDraft("");
                                        }}
                                        title="Save a legitimate alternate phrasing as a glossary alias"
                                        className="inline-flex items-center gap-1 rounded-[6px] border border-hairline bg-card px-2.5 py-1 text-[11.5px] font-medium text-fg hover:bg-card-hover"
                                      >
                                        <Plus size={11} /> Allow Alias
                                      </button>
                                    )}
                                    <button
                                      type="button"
                                      onClick={() => {
                                        const nextIgnored = new Set(ignored);
                                        nextIgnored.add(pIssue.id);
                                        setIgnored(nextIgnored);
                                        const nextActive = (diff?.issues ?? []).find((x) => !nextIgnored.has(x.id)) ?? null;
                                        setActiveIssue(nextActive);
                                      }}
                                      className="rounded-[6px] bg-[var(--hairline)] px-2.5 py-1 text-[11.5px] text-fg/85 hover:bg-card-hover"
                                    >
                                      Ignore
                                    </button>
                                  </div>
                                </div>

                                {aliasIssueId === pIssue.id && (
                                  <div className="mt-2 flex items-center gap-1.5 border-t border-hairline pt-2">
                                    <input
                                      type="text"
                                      value={aliasDraft}
                                      onChange={(e) => setAliasDraft(e.target.value)}
                                      placeholder={`Accepted variant in text (e.g. phrasing used for ${pIssue.token})…`}
                                      onKeyDown={(e) => {
                                        if (e.key === "Enter") void saveAllowedAlias(pIssue);
                                      }}
                                      className="h-7 flex-1 rounded-[6px] border border-hairline bg-card px-2 text-[11.5px] text-fg outline-none focus:border-accent"
                                    />
                                    <button
                                      type="button"
                                      disabled={savingAlias || !aliasDraft.trim()}
                                      onClick={() => void saveAllowedAlias(pIssue)}
                                      className="rounded-[6px] bg-accent px-2.5 py-1 text-[11.5px] font-medium text-white disabled:opacity-40"
                                    >
                                      {savingAlias ? "Saving…" : "Save Alias"}
                                    </button>
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
          </div>
        </div>
      </div>

      {/* Footer */}
      <footer className="flex items-center justify-between border-t border-hairline px-6 py-2.5 text-[12.5px] text-muted tabular-nums">
        <span>
          {flaggedTotal} flagged chapter{flaggedTotal === 1 ? "" : "s"} · {visibleInlineIssues.length} inline issue{visibleInlineIssues.length === 1 ? "" : "s"}
        </span>
        <button
          disabled={!activeBookPath || isScanning}
          onClick={() => setScanModalOpen(true)}
          className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
        >
          <RotateCcw size={12} /> Run QA Scan ⌘R
        </button>
      </footer>

      {/* QA Scan Mode Selection Modal (matches legacy QA Scanner mode picker) */}
      {scanModalOpen && (
        <Modal onClose={() => setScanModalOpen(false)} maxWidth={540} scroll className="rounded-[14px] border border-hairline-strong bg-card p-5 shadow-[var(--shadow-lg)]">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Zap size={16} className="text-accent" />
              <h2 className="text-[15.5px] font-semibold tracking-[-0.015em] text-fg">Run Post-Translation QA Scan</h2>
            </div>
            <button
              type="button"
              aria-label="Close QA scan dialog"
              onClick={() => setScanModalOpen(false)}
              className="rounded-[6px] p-1 text-muted hover:bg-card-hover hover:text-fg"
            >
              <X size={15} />
            </button>
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            {SCAN_MODES.map((m) => {
              const active = selectedScanMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedScanMode(m.id)}
                  className={`flex flex-col rounded-[10px] border p-3 text-left transition-colors ${
                    active
                      ? "border-accent bg-accent-soft"
                      : "border-hairline bg-field hover:border-hairline-strong hover:bg-card-hover"
                  }`}
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className="text-[13px] font-semibold text-fg">{m.title}</span>
                    <span className="rounded-full bg-[var(--hairline)] px-2 py-0.5 text-[10px] font-medium text-muted">
                      {m.badge}
                    </span>
                  </div>
                  <p className="mt-1.5 text-[11.5px] leading-snug text-muted">{m.desc}</p>
                </button>
              );
            })}
          </div>

          <div className="mt-4 flex items-center justify-between gap-3 rounded-[9px] border border-hairline bg-field px-3.5 py-2.5">
            <div>
              <div className="text-[12.5px] font-medium text-fg">Duplicate Check Sample Size (chars)</div>
              <div className="text-[11px] text-muted">-1 = all text · 0 = disable duplicate check</div>
            </div>
            <input
              type="number"
              min={-1}
              step={500}
              value={Number.isFinite(quickSampleSize) ? quickSampleSize : 1000}
              onChange={(e) => {
                const val = parseInt(e.target.value, 10);
                if (Number.isFinite(val)) {
                  setValue("qa_scanner_settings.quick_scan_sample_size", val);
                }
              }}
              className="h-8 w-24 rounded-[7px] border border-hairline bg-card px-2.5 text-right font-mono text-[12.5px] text-fg outline-none focus:border-accent"
            />
          </div>

          {!autoSearchOutput && (
            <label className="mt-4 flex items-center justify-between gap-3 rounded-[9px] border border-hairline bg-field px-3.5 py-2.5">
              <div>
                <div className="text-[12.5px] font-medium text-fg">Output folder to scan</div>
                <div className="text-[11px] text-muted">Auto-search Output is off: pick the folder</div>
              </div>
              <select
                aria-label="Output folder to scan"
                value={manualScanFolder}
                onChange={(e) => setManualScanFolder(e.target.value)}
                className="h-8 max-w-[260px] rounded-[7px] border border-hairline bg-card px-2 text-[12.5px] text-fg outline-none focus:border-accent"
              >
                <option value="">Choose a folder...</option>
                {books
                  .filter((b) => b.output_folder)
                  .map((b) => (
                    <option key={b.output_folder} value={b.output_folder}>
                      {b.output_folder}
                    </option>
                  ))}
              </select>
            </label>
          )}

          <div className="mt-4 flex items-center justify-between gap-2 border-t border-hairline pt-4">
            <button
              type="button"
              onClick={() => {
                setScanModalOpen(false);
                setWorkspace("settings");
                goTo("qa_scanner_settings.quick_scan_sample_size");
              }}
              className="flex items-center gap-1.5 text-[12px] font-medium text-muted hover:text-accent"
            >
              <SlidersHorizontal size={13} /> Advanced QA Settings →
            </button>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setScanModalOpen(false)}
                className="rounded-[8px] border border-hairline px-3 py-1.5 text-[12.5px] font-medium text-muted hover:text-fg"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={!qaScanReady(autoSearchOutput, activeBookPath, manualScanFolder) || isScanning}
                onClick={() => {
                  setScanModalOpen(false);
                  void useSettings.getState().flushNow().then(() =>
                    runJob("qa", qaScanInputs(autoSearchOutput, manualScanFolder), { mode: selectedScanMode }),
                  );
                }}
                className="flex items-center gap-1.5 rounded-[8px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
              >
                <Play size={12} fill="currentColor" /> Start QA Scan
              </button>
            </div>
          </div>
        </Modal>
      )}

      {/* SDLXLIFF Review Modal launched directly from a QA-flagged chapter */}
      {sdlReviewKey !== null && api && folder && (
        <SdlxliffReviewModal
          api={api}
          folder={folder}
          initialChapterKey={sdlReviewKey}
          onClose={() => {
            setSdlReviewKey(null);
            void loadChapters();
          }}
        />
      )}
    </div>
  );
}
