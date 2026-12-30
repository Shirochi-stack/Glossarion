import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { createPortal } from "react-dom";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useShallow } from "zustand/react/shallow";
import { Archive, Check, ChevronDown, History, MoreHorizontal, Network, Plus, RefreshCw, Replace, RotateCcw, Save, Search, Settings2, Sparkles, SpellCheck, Trash2, Upload, Wand2, X } from "lucide-react";
import { ConfirmModal, SelectDropdown, SettingControl, Toggle } from "../../components/controls";
import { HelpText } from "../../components/HelpTip";
import { Modal } from "../../components/Modal";
import type { GenderStatus, GlossaryData, GlossaryRow } from "../../lib/api";
import { isTauri, pickGlossaryFile } from "../../lib/platform";
import { DEFAULT_GLOSSARY_TEMPERATURE } from "../../lib/defaults";
import { SHORT_DESCRIPTIONS } from "../../lib/shortDescriptions";
import { useSettings } from "../../state/settings";
import { glossaryRowHeight, glossaryTreeFontPx, zoomGlossaryTreeFont } from "./treeFont";
import { glossaryMaxOutputTokens, manualContextLimit } from "./requestSizing";
import { useWorkspace } from "../../state/workspace";
import { customColumnNames, extraDirty, extraDraft, extraToSave } from "./customColumns";
import { GlossaryHistoryModal } from "./GlossaryHistoryModal";
import { GlossaryFilesModal } from "./GlossaryFilesModal";
import { RelationsDiagramModal } from "./RelationsDiagramModal";
import { PlaceholderTextModal } from "./PlaceholderTextModal";
import { GenderDecisionPanel, shownGender } from "./GenderDecisionPanel";
import { CHECK_EXISTING_LABEL, useGlossaryNamesDialog } from "../glossary-names/GlossaryNameCheck";
import { gridTemplate, resized } from "./columnWidths";

const CATEGORY_PALETTE = [
  "bg-emerald-500/15 text-emerald-500",
  "bg-amber-500/15 text-amber-500",
  "bg-sky-500/15 text-sky-500",
  "bg-violet-500/15 text-violet-500",
  "bg-rose-500/15 text-rose-500",
  "bg-teal-500/15 text-teal-500",
  "bg-indigo-500/15 text-indigo-500",
  "bg-orange-500/15 text-orange-500",
  "bg-cyan-500/15 text-cyan-500",
  "bg-fuchsia-500/15 text-fuchsia-500",
];

const BADGE_COLOR: Record<string, string> = {
  character: "bg-accent-soft text-accent",
  faction: CATEGORY_PALETTE[0],
  realm: CATEGORY_PALETTE[1],
  technique: CATEGORY_PALETTE[2],
  item: CATEGORY_PALETTE[3],
  location: CATEGORY_PALETTE[5],
  place: CATEGORY_PALETTE[5],
  title: CATEGORY_PALETTE[7],
  skill: CATEGORY_PALETTE[8],
  organization: CATEGORY_PALETTE[6],
};

function badgeClass(category: string): string {
  const key = (category || "term").trim().toLowerCase();
  if (BADGE_COLOR[key]) return BADGE_COLOR[key];
  let hash = 0;
  for (let i = 0; i < key.length; i += 1) {
    hash = (hash * 31 + key.charCodeAt(i)) >>> 0;
  }
  return CATEGORY_PALETTE[hash % CATEGORY_PALETTE.length];
}

export function GlossaryWorkspace() {
  const {
    api, activeBookPath, books, currentJob, glossaryVersion,
    glossaryProfiles, glossaryProfileItems, glossaryBucket, activeGlossaryProfile, glossaryPromptText,
    switchGlossaryProfile, saveGlossaryProfile, deleteGlossaryProfile,
    runJob, importPathsDirect, importDroppedFiles, setWorkspace,
  } = useWorkspace(
    useShallow((s) => ({
      api: s.api,
      activeBookPath: s.activeBookPath,
      books: s.books,
      currentJob: s.currentJob,
      glossaryVersion: s.glossaryVersion,
      glossaryProfiles: s.glossaryProfiles,
      glossaryProfileItems: s.glossaryProfileItems,
      glossaryBucket: s.glossaryBucket,
      activeGlossaryProfile: s.activeGlossaryProfile,
      glossaryPromptText: s.glossaryPromptText,
      switchGlossaryProfile: s.switchGlossaryProfile,
      saveGlossaryProfile: s.saveGlossaryProfile,
      deleteGlossaryProfile: s.deleteGlossaryProfile,
      runJob: s.runJob,
      importPathsDirect: s.importPathsDirect,
      importDroppedFiles: s.importDroppedFiles,
      setWorkspace: s.setWorkspace,
    })),
  );
  const { config, setValue, goTo, flat } = useSettings();
  // the taxonomy row of the Description tracker's Custom types (its Settings control, reused in Glossary Refinement)
  const descriptionTypesMeta = useMemo(
    () => (flat ?? []).find((m) => m.key === "glossary_description_tracker_custom_types"),
    [flat],
  );
  // ... and its Max previous descriptions (the same number control as Settings › Glossary)
  const descriptionMaxMeta = useMemo(
    () => (flat ?? []).find((m) => m.key === "glossary_description_tracker_max"),
    [flat],
  );
  const [columnWidths, setColumnWidths] = useState<(number | null)[]>([null, null, null]);
  const columnsTemplate = gridTemplate(columnWidths);
  const startColumnResize = (index: number, e: ReactPointerEvent<HTMLSpanElement>) => {
    e.preventDefault();
    const cell = e.currentTarget.parentElement as HTMLElement;
    const startPx = cell.getBoundingClientRect().width;
    const startX = e.clientX;
    const move = (ev: PointerEvent) => setColumnWidths((w) => resized(w, index, startPx, ev.clientX - startX));
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };
  const [refineOpen, setRefineOpen] = useState(false);
  const [forceRefine, setForceRefine] = useState(false);
  const [profilesOpen, setProfilesOpen] = useState(false);
  const [placeholdersOpen, setPlaceholdersOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [filesOpen, setFilesOpen] = useState(false);
  const activeBook = books.find((b) => b.path === activeBookPath || b.id === activeBookPath);
  const activeBookSource = activeBook?.source_path || activeBook?.path || undefined;
  const [relationsOpen, setRelationsOpen] = useState(false);
  // Relations & Gender Tracker status per row of a tracked name: its label stands for the gender, "Resolve Gender…" where can_resolve.
  const [genderStatuses, setGenderStatuses] = useState<Record<string, GenderStatus>>({});
  const [resolveFor, setResolveFor] = useState<string | null>(null);
  const genderBookRef = activeBookPath;
  const [toolsMenuOpen, setToolsMenuOpen] = useState(false);
  const showGlossaryNames = useGlossaryNamesDialog((s) => s.show);
  const toolsBtnRef = useRef<HTMLButtonElement>(null);
  const toolsMenuRef = useRef<HTMLDivElement>(null);
  const [toolsMenuPos, setToolsMenuPos] = useState<{ left: number; top: number } | null>(null);
  const diffTrackingEnabled = Boolean(config.glossary_diff_tracking ?? false);
  const [gPromptDraft, setGPromptDraft] = useState("");
  const [savingGProfile, setSavingGProfile] = useState(false);
  const [creatingGProfile, setCreatingGProfile] = useState(false);
  const [newGProfileName, setNewGProfileName] = useState("");
  const [gProfileSavedFlash, setGProfileSavedFlash] = useState(false);
  const [data, setData] = useState<GlossaryData | null>(null);
  useEffect(() => {
    if (!api || !genderBookRef || typeof api.genderStatuses !== "function") {
      setGenderStatuses({});
      return;
    }
    let live = true;
    api
      .genderStatuses(genderBookRef)
      .then((r) => live && setGenderStatuses(r.statuses ?? {}))
      .catch(() => live && setGenderStatuses({}));
    return () => {
      live = false;
    };
  }, [api, genderBookRef, relationsOpen, resolveFor, data]);
  const [query, setQuery] = useState("");
  const [catFilter, setCatFilter] = useState("All");
  const [selectedRef, setSelectedRef] = useState<string | number | null>(null);
  const [aliasDraft, setAliasDraft] = useState("");
  const [draftTranslation, setDraftTranslation] = useState("");
  const [draftCategory, setDraftCategory] = useState("");
  const [draftNote, setDraftNote] = useState("");
  const [draftGender, setDraftGender] = useState("");
  const [draftExtra, setDraftExtra] = useState<Record<string, string>>({});
  const [savingDraft, setSavingDraft] = useState(false);
  const [savedFlash, setSavedFlash] = useState(false);
  const [copiedField, setCopiedField] = useState<string | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  const copyToClipboard = useCallback((text: string, fieldKey: string) => {
    const val = text.trim();
    if (!val) return;
    const finish = () => {
      setCopiedField(fieldKey);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopiedField(null), 1500);
    };
    if (navigator.clipboard?.writeText) {
      void navigator.clipboard.writeText(val).then(finish).catch(() => {
        try {
          const ta = document.createElement("textarea");
          ta.value = val;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
          finish();
        } catch { /* ignore */ }
      });
    } else {
      try {
        const ta = document.createElement("textarea");
        ta.value = val;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        finish();
      } catch { /* ignore */ }
    }
  }, []);
  const [adding, setAdding] = useState(false);
  const [newSrc, setNewSrc] = useState("");
  const [newTrans, setNewTrans] = useState("");
  const [newCat, setNewCat] = useState("Character");
  const [confirmResetOpen, setConfirmResetOpen] = useState(false);
  const [replaceOpen, setReplaceOpen] = useState(false);
  const [findText, setFindText] = useState("");
  const [replaceText, setReplaceText] = useState("");
  const [replaceField, setReplaceField] = useState<"translation" | "source" | "category" | "note" | "all">("translation");
  const [replaceRegex, setReplaceRegex] = useState(false);
  const [replaceCase, setReplaceCase] = useState(false);
  const [replaceBusy, setReplaceBusy] = useState(false);
  const [replaceNotice, setReplaceNotice] = useState("");
  const parentRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const isExtracting =
    !!currentJob &&
    currentJob.kind === "glossary" &&
    ["queued", "running", "waiting", "stopping"].includes(currentJob.state);

  const loadGlossary = useCallback(async () => {
    if (!api) return;
    try {
      const res = await api.glossary(undefined, activeBookPath || undefined);
      setData(res);
      setSelectedRef((prev) => (prev !== null ? prev : res.rows[0]?.ref ?? null));
    } catch { /* ignore transient reads during atomic write */ }
  }, [api, activeBookPath]);

  useEffect(() => {
    void loadGlossary();
  }, [loadGlossary, glossaryVersion]);

  useEffect(() => {
    if (!isExtracting) return;
    const t = setInterval(() => {
      if (!document.hidden) void loadGlossary();
    }, 2500);
    return () => clearInterval(t);
  }, [isExtracting, loadGlossary]);

  const handleUploadGlossary = async () => {
    if (isTauri()) {
      const picked = await pickGlossaryFile();
      if (picked) {
        await importPathsDirect([picked]);
        await loadGlossary();
      }
      return;
    }
    fileInputRef.current?.click();
  };

  useEffect(() => {
    if (!toolsMenuOpen) return;
    const updatePos = () => {
      const el = toolsBtnRef.current;
      if (!el) return;
      const r = el.getBoundingClientRect();
      const width = 244;
      setToolsMenuPos({
        left: Math.max(8, Math.min(r.right - width, window.innerWidth - width - 8)),
        top: r.bottom + 6,
      });
    };
    updatePos();
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node;
      if (toolsBtnRef.current?.contains(t) || toolsMenuRef.current?.contains(t)) return;
      setToolsMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setToolsMenuOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", updatePos);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", updatePos);
    };
  }, [toolsMenuOpen]);

  const handleToggleDiffTracking = async (next: boolean) => {
    setValue("glossary_diff_tracking", next);
    if (api && typeof api.toggleGlossaryHistory === "function") {
      try {
        await api.toggleGlossaryHistory(next, activeBookPath || undefined);
      } catch { /* ignore */ }
    }
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "f") {
        e.preventDefault();
        searchRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const rows = useMemo(() => {
    const all = data?.rows ?? [];
    const q = query.trim().toLowerCase();
    return all.filter((r) => {
      if (catFilter !== "All" && r.category.toLowerCase() !== catFilter.toLowerCase()) return false;
      if (!q) return true;
      return (
        r.source.toLowerCase().includes(q) ||
        r.translation.toLowerCase().includes(q) ||
        r.category.toLowerCase().includes(q)
      );
    });
  }, [data, query, catFilter]);

  const selected = useMemo(
    () => rows.find((r) => r.ref === selectedRef) ?? data?.rows.find((r) => r.ref === selectedRef) ?? null,
    [rows, data, selectedRef],
  );

  // Custom Glossary Fields besides description, one field each in the inspector.
  const customColumns = useMemo(() => customColumnNames(data?.custom_fields), [data?.custom_fields]);
  const selectedExtraKey = JSON.stringify(selected?.extra ?? {});
  const genderStatus = selected ? genderStatuses[String(selected.ref)] : undefined;
  const savedGender = shownGender(selected?.gender, genderStatus);

  useEffect(() => {
    if (!selected) return;
    setDraftTranslation(selected.translation ?? "");
    setDraftCategory(selected.category ?? "");
    setDraftNote(selected.note ?? "");
    setDraftExtra(extraDraft(customColumns, selected.extra));
    setSavedFlash(false);
  }, [selected?.ref, selected?.translation, selected?.category, selected?.note, selectedExtraKey, customColumns]);

  // on its own: the tracker's status arrives after the row, and must not take back other typed fields
  useEffect(() => setDraftGender(savedGender), [selected?.ref, savedGender]);

  const draftDirty =
    !!selected &&
    (draftTranslation !== (selected.translation ?? "") ||
      draftCategory !== (selected.category ?? "") ||
      draftNote !== (selected.note ?? "") ||
      draftGender !== savedGender ||
      extraDirty(draftExtra, selected.extra));

  const treeFontPx = glossaryTreeFontPx(config.glossary_editor_tree_font_size);
  const rowHeight = glossaryRowHeight(treeFontPx);
  const rowVirtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => parentRef.current,
    estimateSize: () => rowHeight,
    overscan: 12,
  });
  useEffect(() => {
    rowVirtualizer.measure();
  }, [rowHeight, rowVirtualizer]);
  const zoomTreeFont = (e: React.KeyboardEvent) => {
    if (!(e.ctrlKey || e.metaKey)) return;
    const delta = e.key === "+" || e.key === "=" ? 1 : e.key === "-" ? -1 : 0;
    if (!delta) return;
    e.preventDefault();
    setValue("glossary_editor_tree_font_size", zoomGlossaryTreeFont(config.glossary_editor_tree_font_size, delta));
  };

  const patch = async (ref: string | number, fields: Record<string, unknown>) => {
    if (!api) return;
    const next = await api.patchGlossaryEntry(ref, fields, data?.path);
    setData(next);
  };

  const handleSaveDraft = async () => {
    if (!selected || !draftDirty) return;
    setSavingDraft(true);
    try {
      await patch(selected.ref, {
        translation: draftTranslation,
        category: draftCategory,
        note: draftNote,
        // only when typed: a gender written here is kept by the tracker as the user's decision
        ...(draftGender !== savedGender ? { gender: draftGender.trim() } : {}),
        ...(customColumns.length || Object.keys(selected.extra ?? {}).length
          ? { extra: extraToSave(draftExtra, selected.extra) }
          : {}),
      });
      setSavedFlash(true);
      setTimeout(() => setSavedFlash(false), 1800);
    } finally {
      setSavingDraft(false);
    }
  };

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!api || !newSrc.trim()) return;
    const next = await api.addGlossaryEntry({ source: newSrc.trim(), translation: newTrans.trim(), category: newCat }, data?.path);
    setData(next);
    setNewSrc("");
    setNewTrans("");
    setAdding(false);
  };

  const handleDelete = async (row: GlossaryRow) => {
    if (!api) return;
    const next = await api.deleteGlossaryEntries([row.ref], data?.path);
    setData(next);
    setSelectedRef(next.rows[0]?.ref ?? null);
  };

  const handleDeduplicate = async () => {
    if (!api) return;
    const next = await api.deduplicateGlossary(data?.path);
    setData(next);
  };

  const handleResetGlossary = async () => {
    if (!api || typeof api.resetGlossary !== "function") return;
    const next = await api.resetGlossary(data?.path || activeBookPath || undefined, false);
    setData(next);
    setSelectedRef(null);
    setConfirmResetOpen(false);
  };

  const replaceMatchCount = useMemo(() => {
    const f = findText;
    if (!f || !data?.rows?.length) return 0;
    let re: RegExp | null = null;
    if (replaceRegex) {
      try {
        re = new RegExp(f, replaceCase ? "g" : "gi");
      } catch {
        return -1;
      }
    }
    const testVal = (s: string) => {
      if (re) {
        re.lastIndex = 0;
        return re.test(s);
      }
      return replaceCase ? s.includes(f) : s.toLowerCase().includes(f.toLowerCase());
    };
    return data.rows.filter((r) => {
      if (replaceField === "source") return testVal(r.source);
      if (replaceField === "category") return testVal(r.category);
      if (replaceField === "note") return testVal(r.note);
      if (replaceField === "all") return testVal(r.source) || testVal(r.translation) || testVal(r.category) || testVal(r.note);
      return testVal(r.translation);
    }).length;
  }, [data?.rows, findText, replaceField, replaceRegex, replaceCase]);

  const handleBulkReplace = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!api || !findText || replaceMatchCount <= 0 || typeof api.replaceGlossary !== "function") return;
    setReplaceBusy(true);
    setReplaceNotice("");
    try {
      const next = await api.replaceGlossary({
        path: data?.path || activeBookPath || undefined,
        find: findText,
        replace: replaceText,
        field: replaceField,
        is_regex: replaceRegex,
        case_sensitive: replaceCase,
      });
      setData(next);
      setReplaceNotice(`Updated ${next.replaced ?? 0} entr${next.replaced === 1 ? "y" : "ies"} and saved.`);
      setTimeout(() => setReplaceNotice(""), 3500);
    } catch (err) {
      setReplaceNotice(err instanceof Error ? err.message : "Replace failed");
    } finally {
      setReplaceBusy(false);
    }
  };

  useEffect(() => {
    setGPromptDraft(glossaryPromptText || "");
  }, [glossaryPromptText, activeGlossaryProfile, glossaryBucket]);

  const activeGProfileItem = useMemo(
    () => glossaryProfileItems.find((p) => p.name === activeGlossaryProfile) ?? null,
    [glossaryProfileItems, activeGlossaryProfile],
  );
  const gPromptDirty = gPromptDraft !== (glossaryPromptText || "");

  const { categories, categoryCounts, visibleCategories, overflowCategories } = useMemo(() => {
    const counts = new Map<string, { label: string; count: number }>();
    for (const r of data?.rows ?? []) {
      const clean = (r.category || "").trim();
      if (!clean) continue;
      const key = clean.toLowerCase();
      const prev = counts.get(key);
      if (prev) prev.count += 1;
      else counts.set(key, { label: clean, count: 1 });
    }
    for (const raw of data?.categories ?? []) {
      const clean = raw.trim();
      if (!clean) continue;
      const key = clean.toLowerCase();
      if (key === "all" || counts.has(key)) continue;
      counts.set(key, { label: clean, count: 0 });
    }
    // Sort by frequency desc, then alphabetically so the most-used categories are always 1-click pills
    const sorted = Array.from(counts.values())
      .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label))
      .map((x) => x.label);
    const MAX_INLINE = 5;
    const vis = sorted.length <= MAX_INLINE + 1 ? sorted : sorted.slice(0, MAX_INLINE);
    const over = sorted.length <= MAX_INLINE + 1 ? [] : sorted.slice(MAX_INLINE);
    return {
      categories: ["All", ...sorted],
      categoryCounts: counts,
      visibleCategories: ["All", ...vis],
      overflowCategories: over,
    };
  }, [data?.rows, data?.categories]);

  const [moreCatOpen, setMoreCatOpen] = useState(false);
  const [moreCatPos, setMoreCatPos] = useState<{ left: number; top: number } | null>(null);
  const moreCatBtnRef = useRef<HTMLButtonElement>(null);
  const moreCatMenuRef = useRef<HTMLDivElement>(null);

  const activeOverflowCat = useMemo(
    () => overflowCategories.find((c) => c.toLowerCase() === catFilter.toLowerCase()) ?? null,
    [overflowCategories, catFilter],
  );

  const updateMoreCatPos = () => {
    const el = moreCatBtnRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const width = 200;
    const left = Math.max(8, Math.min(rect.left, window.innerWidth - width - 8));
    setMoreCatPos({ left, top: rect.bottom + 6 });
  };

  useLayoutEffect(() => {
    if (moreCatOpen) updateMoreCatPos();
  }, [moreCatOpen]);

  useEffect(() => {
    if (!moreCatOpen) return;
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node;
      if (moreCatBtnRef.current?.contains(t) || moreCatMenuRef.current?.contains(t)) return;
      setMoreCatOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMoreCatOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", updateMoreCatPos);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", updateMoreCatPos);
    };
  }, [moreCatOpen]);

  void categories;

  return (
    <div className="flex h-full flex-col bg-canvas">
      {/* Top Toolbar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-6 py-3.5">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative w-64">
            <Search size={14} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
            <input
              ref={searchRef}
              aria-label="Filter terms"
              placeholder={`Filter ${(data?.rows.length ?? 0).toLocaleString()} terms…`}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="h-8 w-full rounded-[8px] border border-hairline bg-field pl-8 pr-10 text-[12.5px] outline-none focus:border-accent"
            />
            <kbd className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[11px] text-muted">⌘F</kbd>
          </div>
          <div role="tablist" className="inline-flex items-center gap-0.5 rounded-[8px] bg-[var(--hairline)] p-0.5">
            {visibleCategories.map((c) => (
              <button
                key={c}
                role="tab"
                aria-selected={catFilter.toLowerCase() === c.toLowerCase()}
                onClick={() => setCatFilter(c)}
                className={`whitespace-nowrap rounded-[6px] px-2.5 py-1 text-[12px] font-medium transition-colors ${
                  catFilter.toLowerCase() === c.toLowerCase()
                    ? "bg-[var(--hairline-strong)] text-fg"
                    : "text-muted hover:text-fg"
                }`}
              >
                {c}
              </button>
            ))}
            {overflowCategories.length > 0 && (
              <button
                ref={moreCatBtnRef}
                type="button"
                aria-expanded={moreCatOpen}
                aria-haspopup="listbox"
                onClick={() => setMoreCatOpen((v) => !v)}
                className={`inline-flex items-center gap-1 whitespace-nowrap rounded-[6px] px-2.5 py-1 text-[12px] font-medium transition-colors ${
                  activeOverflowCat
                    ? "bg-[var(--hairline-strong)] text-fg"
                    : "text-muted hover:text-fg"
                }`}
              >
                <span>{activeOverflowCat ?? `+${overflowCategories.length} more`}</span>
                <ChevronDown size={12} className={`transition-transform ${moreCatOpen ? "rotate-180" : ""}`} />
              </button>
            )}
          </div>
          {moreCatOpen && moreCatPos && overflowCategories.length > 0 && createPortal(
            <div
              ref={moreCatMenuRef}
              role="listbox"
              data-gl-portal-menu="true"
              style={{ position: "fixed", left: moreCatPos.left, top: moreCatPos.top, width: 200 }}
              className="z-[100] overflow-hidden rounded-[10px] border border-[var(--hairline-strong)] bg-popover p-1 shadow-[var(--shadow)]"
            >
              <div className="max-h-64 space-y-0.5 overflow-y-auto">
                {overflowCategories.map((c) => {
                  const isActive = catFilter.toLowerCase() === c.toLowerCase();
                  const count = categoryCounts.get(c.toLowerCase())?.count ?? 0;
                  return (
                    <button
                      key={c}
                      type="button"
                      role="option"
                      aria-selected={isActive}
                      onClick={() => {
                        setCatFilter(c);
                        setMoreCatOpen(false);
                      }}
                      className={`flex w-full items-center justify-between gap-2 rounded-[6px] px-2.5 py-1.5 text-left text-[12px] transition-colors ${
                        isActive ? "bg-accent-soft font-medium text-fg" : "text-fg/90 hover:bg-[var(--hairline)]"
                      }`}
                    >
                      <span className="truncate">{c}</span>
                      <span className="flex items-center gap-1.5 shrink-0">
                        <span className="font-mono text-[10.5px] text-muted tabular-nums">{count}</span>
                        {isActive && <Check size={12} className="text-accent" />}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>,
            document.body,
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.json"
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.length) {
                void importDroppedFiles(e.target.files).then(() => loadGlossary());
                e.target.value = "";
              }
            }}
          />
          <button
            type="button"
            disabled={!activeBookPath || isExtracting}
            onClick={() => void runJob("glossary")}
            className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
          >
            {isExtracting ? <RefreshCw size={13} className="animate-spin text-accent" /> : <Sparkles size={13} />}
            {isExtracting ? "Extracting…" : "Extract"}
          </button>
          <button
            type="button"
            onClick={() => setRefineOpen(true)}
            className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
          >
            <Wand2 size={13} className="text-accent" /> Refine
          </button>
          <button
            ref={toolsBtnRef}
            type="button"
            onClick={() => setToolsMenuOpen((v) => !v)}
            className={`flex items-center gap-1.5 rounded-[7px] border px-3 py-1.5 text-[12.5px] font-medium transition-colors ${
              toolsMenuOpen || replaceOpen
                ? "border-accent bg-accent-soft text-accent"
                : "border-hairline bg-card text-fg hover:bg-card-hover"
            }`}
          >
            <MoreHorizontal size={14} />
            <span>Tools</span>
            {diffTrackingEnabled && <span className="h-1.5 w-1.5 rounded-full bg-ok" title="Diff tracking enabled" />}
            <ChevronDown size={12} className={`transition-transform ${toolsMenuOpen ? "rotate-180" : ""}`} />
          </button>
          {toolsMenuOpen && toolsMenuPos && createPortal(
            <div
              ref={toolsMenuRef}
              data-gl-portal-menu="true"
              style={{ position: "fixed", left: toolsMenuPos.left, top: toolsMenuPos.top, width: 244 }}
              className="z-[100] rounded-[10px] border border-[var(--hairline-strong)] bg-popover p-1.5 shadow-[var(--shadow)]"
            >
              <div className="px-2.5 py-1 text-[10.5px] font-semibold uppercase tracking-wider text-muted">
                Glossary Tools
              </div>
              <button
                type="button"
                onClick={() => {
                  setToolsMenuOpen(false);
                  void handleUploadGlossary();
                }}
                className="flex w-full items-center gap-2 rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
              >
                <Upload size={13} className="text-muted" />
                <span>Upload Glossary…</span>
              </button>
              <button
                type="button"
                disabled={(data?.rows.length ?? 0) === 0}
                onClick={() => {
                  setToolsMenuOpen(false);
                  setReplaceOpen((v) => !v);
                }}
                className="flex w-full items-center justify-between gap-2 rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
              >
                <span className="flex items-center gap-2">
                  <Replace size={13} className="text-muted" />
                  <span>Find &amp; Replace</span>
                </span>
                {replaceOpen && <span className="text-[10.5px] text-accent">Open</span>}
              </button>
              <button
                type="button"
                onClick={() => {
                  setToolsMenuOpen(false);
                  setProfilesOpen(true);
                }}
                className="flex w-full items-center justify-between gap-2 rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
              >
                <span className="flex items-center gap-2">
                  <Settings2 size={13} className="text-accent" />
                  <span>Profiles &amp; Prompts</span>
                </span>
                <span className="truncate max-w-[82px] text-[11px] text-muted">{activeGlossaryProfile || "Default"}</span>
              </button>
              <div className="my-1.5 border-t border-hairline" />
              <div className="flex items-center justify-between gap-2 rounded-[7px] px-2.5 py-1.5 text-[12.5px] font-medium text-fg">
                <span className="flex items-center gap-2">
                  <History size={13} className={diffTrackingEnabled ? "text-ok" : "text-muted"} />
                  <span>Track Changes</span>
                </span>
                <Toggle
                  checked={diffTrackingEnabled}
                  label="Track glossary changes"
                  onChange={(v) => void handleToggleDiffTracking(v)}
                />
              </div>
              <button
                type="button"
                onClick={() => {
                  setToolsMenuOpen(false);
                  setHistoryOpen(true);
                }}
                className="flex w-full items-center justify-between gap-2 rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
              >
                <span className="flex items-center gap-2">
                  <History size={13} className="text-accent" />
                  <span>Diff History…</span>
                </span>
                <span className={`text-[10.5px] ${diffTrackingEnabled ? "text-ok" : "text-muted"}`}>
                  {diffTrackingEnabled ? "On" : "Off"}
                </span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setToolsMenuOpen(false);
                  setFilesOpen(true);
                }}
                className="flex w-full items-center gap-2 rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
              >
                <Archive size={13} className="text-accent" />
                <span>Glossary Files…</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setToolsMenuOpen(false);
                  showGlossaryNames();
                }}
                className="flex w-full items-center gap-2 rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
              >
                <SpellCheck size={13} className="text-accent" />
                <span>{CHECK_EXISTING_LABEL}</span>
              </button>
            </div>,
            document.body,
          )}
          <button
            type="button"
            disabled={!data?.path && !activeBookPath}
            onClick={() => setAdding(!adding)}
            className="flex items-center gap-1.5 rounded-[7px] bg-accent px-3 py-1.5 text-[12.5px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
          >
            <Plus size={14} /> Add Term
          </button>
        </div>
      </header>

      {replaceOpen && (
        <form onSubmit={(e) => void handleBulkReplace(e)} className="flex flex-wrap items-center gap-2 border-b border-hairline bg-card px-6 py-2.5">
          <input
            placeholder="Find text or regex…"
            value={findText}
            onChange={(e) => setFindText(e.target.value)}
            className="h-8 w-48 rounded-[6px] border border-hairline bg-field px-2.5 text-[12.5px] text-fg outline-none focus:border-accent"
          />
          <input
            placeholder="Replace with…"
            value={replaceText}
            onChange={(e) => setReplaceText(e.target.value)}
            className="h-8 w-48 rounded-[6px] border border-hairline bg-field px-2.5 text-[12.5px] text-fg outline-none focus:border-accent"
          />
          <SelectDropdown
            label="Replace target field"
            value={replaceField}
            onChange={(value) => setReplaceField(value as typeof replaceField)}
            className="w-auto"
            options={[
              { value: "translation", label: "Translation" },
              { value: "source", label: "Source" },
              { value: "category", label: "Category" },
              { value: "note", label: "Description" },
              { value: "all", label: "All Fields" },
            ]}
          />
          <label className="inline-flex items-center gap-1.5 text-[12px] text-muted">
            <input type="checkbox" checked={replaceRegex} onChange={(e) => setReplaceRegex(e.target.checked)} className="accent-[var(--accent)]" />
            Regex
          </label>
          <label className="inline-flex items-center gap-1.5 text-[12px] text-muted">
            <input type="checkbox" checked={replaceCase} onChange={(e) => setReplaceCase(e.target.checked)} className="accent-[var(--accent)]" />
            Match case
          </label>
          <span className="font-mono text-[11.5px] text-muted tabular-nums">
            {replaceMatchCount < 0
              ? "Invalid regex"
              : findText
                ? `${replaceMatchCount} match${replaceMatchCount === 1 ? "" : "es"}`
                : ""}
          </span>
          <button
            type="submit"
            disabled={replaceBusy || !findText || replaceMatchCount <= 0}
            className="h-8 rounded-[6px] bg-accent px-3 text-[12.5px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
          >
            {replaceBusy ? "Replacing…" : "Replace & Save"}
          </button>
          {replaceNotice && <span className="text-[12px] font-medium text-ok">{replaceNotice}</span>}
          <button type="button" onClick={() => setReplaceOpen(false)} className="ml-auto h-8 rounded-[6px] px-2 text-[12px] text-muted hover:text-fg">
            Close
          </button>
        </form>
      )}

      {adding && (
        <form onSubmit={(e) => void handleAdd(e)} className="flex flex-wrap items-center gap-2 border-b border-hairline bg-card px-6 py-2.5">
          <input
            placeholder="Source term"
            value={newSrc}
            onChange={(e) => setNewSrc(e.target.value)}
            className="h-8 rounded-[6px] border border-hairline bg-field px-2.5 text-[12.5px] outline-none focus:border-accent"
          />
          <input
            placeholder="Translation"
            value={newTrans}
            onChange={(e) => setNewTrans(e.target.value)}
            className="h-8 rounded-[6px] border border-hairline bg-field px-2.5 text-[12.5px] outline-none focus:border-accent"
          />
          <input
            placeholder="Category"
            value={newCat}
            onChange={(e) => setNewCat(e.target.value)}
            className="h-8 w-32 rounded-[6px] border border-hairline bg-field px-2.5 text-[12.5px] outline-none focus:border-accent"
          />
          <button type="submit" className="h-8 rounded-[6px] bg-ok px-3 text-[12.5px] font-medium text-white">Add Entry</button>
          <button type="button" onClick={() => setAdding(false)} className="h-8 rounded-[6px] px-2 text-[12.5px] text-muted hover:text-fg">Cancel</button>
        </form>
      )}

      {/* Master-Detail Split */}
      <div className="flex min-h-0 flex-1">
        {/* Virtualized Table */}
        <div className="flex min-w-0 flex-1 flex-col">
          <div
            style={{ gridTemplateColumns: columnsTemplate }}
            className="grid border-b border-hairline px-6 py-2 text-[11.5px] font-semibold uppercase tracking-wider text-muted"
          >
            {["Source", "Translation", "Category"].map((label, i) => (
              <span key={label} className="relative min-w-0 truncate pr-3">
                {label}
                {i < 2 && (
                  <span
                    role="separator"
                    aria-orientation="vertical"
                    aria-label={`Resize ${label} column`}
                    title="Drag to resize"
                    onPointerDown={(e) => startColumnResize(i, e)}
                    className="absolute -right-1 top-[-8px] bottom-[-8px] w-2 cursor-col-resize hover:bg-accent/40"
                  />
                )}
              </span>
            ))}
          </div>

          <div ref={parentRef} onKeyDown={zoomTreeFont} className="flex-1 overflow-y-auto">
            {rows.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 text-muted">
                <div className="text-[14px] font-medium text-fg">
                  {data?.path ? "No terms match your filter" : "No glossary loaded"}
                </div>
                <div className="text-[12.5px]">
                  Drop a glossary CSV/JSON in Library or click Extract Glossary on a book.
                </div>
              </div>
            ) : (
              <div style={{ height: `${rowVirtualizer.getTotalSize()}px`, position: "relative", width: "100%" }}>
                {rowVirtualizer.getVirtualItems().map((vRow) => {
                  const row = rows[vRow.index];
                  const isSel = row.ref === selected?.ref;
                  return (
                    <button
                      key={String(row.ref)}
                      onClick={() => setSelectedRef(row.ref)}
                      style={{
                        position: "absolute",
                        top: 0,
                        left: 0,
                        width: "100%",
                        height: `${vRow.size}px`,
                        transform: `translateY(${vRow.start}px)`,
                        gridTemplateColumns: columnsTemplate,
                        ...(treeFontPx !== null ? { fontSize: `${treeFontPx}px` } : {}),
                      }}
                      className={`grid items-center border-b border-hairline px-6 text-left text-[13px] transition-colors ${
                        isSel ? "bg-accent-soft text-fg" : "hover:bg-card-hover"
                      }`}
                    >
                      <span
                        title="Double-click to copy raw entry"
                        onDoubleClick={(e) => {
                          e.stopPropagation();
                          copyToClipboard(row.source, `row-src:${row.ref}`);
                        }}
                        className="truncate pr-3 font-medium"
                      >
                        {row.source}
                      </span>
                      <span
                        title="Double-click to copy translation"
                        onDoubleClick={(e) => {
                          e.stopPropagation();
                          copyToClipboard(row.translation, `row-tr:${row.ref}`);
                        }}
                        className="truncate pr-3 text-fg/90"
                      >
                        {row.translation}
                      </span>
                      <span>
                        <span className={`inline-block rounded-full px-2.5 py-0.5 text-[11px] font-medium ${badgeClass(row.category)}`}>
                          {row.category}
                        </span>
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Non-Blocking Right Inspector Drawer */}
        {selected && (
          <aside className="flex w-[310px] shrink-0 flex-col gap-4 border-l border-hairline bg-card p-5 overflow-y-auto">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <h2
                    title="Double-click to copy raw entry"
                    onDoubleClick={() => copyToClipboard(selected.source, "inspector-source")}
                    className="cursor-copy truncate select-text text-[17px] font-semibold tracking-[-0.02em] text-fg hover:text-accent transition-colors"
                  >
                    {selected.source}
                  </h2>
                  {copiedField === "inspector-source" && (
                    <span className="inline-flex shrink-0 items-center gap-0.5 rounded-full bg-ok/15 px-1.5 py-0.5 text-[10.5px] font-medium text-ok">
                      <Check size={10} /> Copied
                    </span>
                  )}
                </div>
                {(genderStatus ? genderStatus.label : selected.gender) && (
                  <div className="text-[11.5px] text-muted">Gender: {genderStatus ? genderStatus.label : selected.gender}</div>
                )}
                {genderStatus?.can_resolve && resolveFor !== selected.source && (
                  <button
                    type="button"
                    onClick={() => setResolveFor(selected.source)}
                    className="mt-1 inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2.5 py-1 text-[12px] font-medium text-fg hover:bg-card-hover"
                  >
                    Resolve Gender…
                  </button>
                )}
                {api && resolveFor === selected.source && (
                  <div className="mt-2">
                    <GenderDecisionPanel
                      api={api}
                      bookRef={genderBookRef}
                      rawName={selected.source}
                      onApplied={() => void useWorkspace.getState().syncGlossaryForActiveBook()}
                      onCancel={() => setResolveFor(null)}
                    />
                  </div>
                )}
              </div>
              <button
                type="button"
                aria-label="Delete term"
                onClick={() => void handleDelete(selected)}
                className="rounded-[6px] p-1.5 text-muted hover:bg-danger/15 hover:text-danger"
              >
                <Trash2 size={14} />
              </button>
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                void handleSaveDraft();
              }}
              className="flex flex-col gap-4"
            >
              <label className="block text-[12px] font-medium text-muted">
                <span className="flex items-center justify-between gap-2">
                  <span>Translation</span>
                  {copiedField === "inspector-translation" && (
                    <span className="inline-flex items-center gap-0.5 rounded-full bg-ok/15 px-1.5 py-0.5 text-[10.5px] font-medium text-ok">
                      <Check size={10} /> Copied
                    </span>
                  )}
                </span>
                <input
                  value={draftTranslation}
                  title="Double-click to copy translation"
                  onDoubleClick={() => copyToClipboard(draftTranslation || selected.translation, "inspector-translation")}
                  onChange={(e) => setDraftTranslation(e.target.value)}
                  className="mt-1.5 h-8 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-[13px] text-fg outline-none focus:border-accent"
                />
              </label>

              <label className="block text-[12px] font-medium text-muted">
                Category
                <input
                  value={draftCategory}
                  onChange={(e) => setDraftCategory(e.target.value)}
                  className="mt-1.5 h-8 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-[13px] text-fg outline-none focus:border-accent"
                />
              </label>

              <label className="block text-[12px] font-medium text-muted">
                Description
                <textarea
                  rows={3}
                  value={draftNote}
                  onChange={(e) => setDraftNote(e.target.value)}
                  placeholder="Optional role, context, or translation guidance…"
                  className="mt-1.5 w-full resize-y rounded-[7px] border border-hairline bg-field p-2.5 text-[12.5px] text-fg outline-none focus:border-accent"
                />
              </label>

              {(selected.gender || genderStatus) && (
                <label className="block text-[12px] font-medium text-muted">
                  Gender
                  <input
                    value={draftGender}
                    onChange={(e) => setDraftGender(e.target.value)}
                    className="mt-1.5 h-8 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-[13px] text-fg outline-none focus:border-accent"
                  />
                </label>
              )}

              {customColumns.map((column) => (
                <label key={column} className="block text-[12px] font-medium text-muted">
                  {column}
                  <input
                    value={draftExtra[column] ?? ""}
                    onChange={(e) => {
                      const value = e.target.value;
                      setDraftExtra((prev) => ({ ...prev, [column]: value }));
                    }}
                    className="mt-1.5 h-8 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-[13px] text-fg outline-none focus:border-accent"
                  />
                </label>
              ))}

              <div className="flex items-center gap-2">
                <button
                  type="submit"
                  disabled={!draftDirty || savingDraft}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded-[7px] bg-accent px-3 py-1.5 text-[12.5px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
                >
                  {savedFlash && !draftDirty ? <Check size={13} /> : <Save size={13} />}
                  {savingDraft ? "Saving…" : savedFlash && !draftDirty ? "Saved" : "Save Changes"}
                </button>
                {draftDirty && (
                  <button
                    type="button"
                    onClick={() => {
                      setDraftTranslation(selected.translation ?? "");
                      setDraftCategory(selected.category ?? "");
                      setDraftNote(selected.note ?? "");
                      setDraftGender(savedGender);
                      setDraftExtra(extraDraft(customColumns, selected.extra));
                    }}
                    className="rounded-[7px] border border-hairline px-2.5 py-1.5 text-[12px] text-muted hover:text-fg"
                  >
                    Reset
                  </button>
                )}
              </div>
            </form>

            <div>
              <div className="mb-1.5 text-[12px] font-medium text-muted">Aliases</div>
              <div className="flex flex-wrap gap-1.5">
                {selected.aliases.map((a) => (
                  <span key={a} className="inline-flex items-center gap-1 rounded-[6px] bg-[var(--hairline)] px-2 py-0.5 text-[11.5px] text-fg">
                    {a}
                    <button
                      type="button"
                      onClick={() => void patch(selected.ref, { aliases: selected.aliases.filter((x) => x !== a) })}
                      className="text-muted hover:text-fg"
                    >
                      <X size={11} />
                    </button>
                  </span>
                ))}
              </div>
              <input
                placeholder="+ Add alias & press Enter"
                value={aliasDraft}
                onChange={(e) => setAliasDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && aliasDraft.trim()) {
                    e.preventDefault();
                    void patch(selected.ref, { aliases: [...selected.aliases, aliasDraft.trim()] });
                    setAliasDraft("");
                  }
                }}
                className="mt-2 h-7 w-full rounded-[6px] border border-hairline bg-field px-2 text-[12px] text-fg outline-none focus:border-accent"
              />
            </div>

            <div className="mt-auto border-t border-hairline pt-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[12.5px] font-medium text-fg">Auto-inject in Prompt</span>
                <Toggle
                  checked={selected.auto_inject}
                  label="Auto-inject in Prompt"
                  onChange={(v) => void patch(selected.ref, { auto_inject: v })}
                />
              </div>
              <p className="mt-1 text-[11px] leading-snug text-muted">
                Include this term in translation prompts automatically when it appears in a chapter.
              </p>
            </div>
          </aside>
        )}
      </div>

      {/* Footer */}
      <footer className="flex items-center justify-between border-t border-hairline px-6 py-2.5 text-[12.5px] text-muted tabular-nums">
        <span className="flex items-center gap-2">
          {isExtracting && (
            <span className="inline-flex items-center gap-1 rounded-full bg-ok/15 px-2 py-0.5 text-[11px] font-medium text-ok">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-ok" /> Live Sync
            </span>
          )}
          {copiedField && copiedField.startsWith("row-") && (
            <span className="inline-flex items-center gap-1 rounded-full bg-ok/15 px-2 py-0.5 text-[11px] font-medium text-ok">
              <Check size={10} /> Copied to clipboard
            </span>
          )}
          <span>
            {data?.name ? `${data.name} · ` : ""}
            {(data?.rows.length ?? 0).toLocaleString()} terms
            {typeof data?.extracted_chapters === "number" && data.extracted_chapters > 0
              ? ` · ${data.extracted_chapters.toLocaleString()} ch extracted`
              : ""}
            {` · ${data?.duplicates ?? 0} duplicates`}
          </span>
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setHistoryOpen(true)}
            title="Inspect every saved version of this glossary with GitHub-style diffs"
            className="inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1 text-[12px] font-medium text-fg hover:bg-card-hover"
          >
            <History size={12} className="text-accent" />
            <span>Diff History</span>
            {diffTrackingEnabled && <span className="h-1.5 w-1.5 rounded-full bg-ok" />}
          </button>
          <button
            type="button"
            disabled={!activeBookPath && !data?.path}
            onClick={() => setRelationsOpen(true)}
            title="View the character relations and gender tracked during glossary extraction"
            className="inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
          >
            <Network size={12} className="text-accent" /> Relations
          </button>
          <button
            type="button"
            disabled={isExtracting || ((data?.rows.length ?? 0) === 0 && (data?.extracted_chapters ?? 0) === 0)}
            onClick={() => setConfirmResetOpen(true)}
            title="Clear all glossary entries, delete glossary.csv/json, and reset chapter extraction progress to restart from Chapter 1"
            className="inline-flex items-center gap-1.5 rounded-[7px] border border-danger/35 bg-danger/10 px-3 py-1 text-[12px] font-medium text-danger hover:bg-danger/15 disabled:opacity-40"
          >
            <RotateCcw size={12} /> Reset Glossary
          </button>
          <button
            disabled={!data?.rows.length}
            onClick={() => void handleDeduplicate()}
            className="rounded-[7px] border border-hairline bg-card px-3 py-1 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
          >
            Deduplicate
          </button>
        </div>
      </footer>

      {relationsOpen && api && (
        <RelationsDiagramModal
          api={api}
          bookRef={activeBookPath || data?.path || ""}
          onClose={() => setRelationsOpen(false)}
        />
      )}

      {filesOpen && api && (
        <GlossaryFilesModal
          api={api}
          bookRef={activeBookPath || data?.path || undefined}
          bookSource={activeBookSource}
          onClose={() => setFilesOpen(false)}
          onGlossaryChanged={(next) => (next ? setData(next) : void loadGlossary())}
        />
      )}

      {historyOpen && api && (
        <GlossaryHistoryModal
          api={api}
          bookRef={activeBookPath || data?.path || undefined}
          onClose={() => setHistoryOpen(false)}
          onRestored={(nextGlossary) => setData(nextGlossary)}
          onTrackingChanged={(on) => setValue("glossary_diff_tracking", on)}
        />
      )}

      <ConfirmModal
        open={confirmResetOpen}
        title="Reset Glossary & Extraction Progress?"
        message="This deletes all glossary entries for this book, removes glossary.csv / glossary.json from the output folder, and clears chapter extraction checkpoints so extraction restarts cleanly from Chapter 1."
        confirmLabel="Reset Glossary"
        danger
        onCancel={() => setConfirmResetOpen(false)}
        onConfirm={() => void handleResetGlossary()}
      />

      {/* Glossary Profiles, Prompt & Extraction Settings Modal */}
      {profilesOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-[2px]"
          onClick={() => setProfilesOpen(false)}
        >
          <div
            className="surface-card flex max-h-[88vh] w-full max-w-[640px] flex-col overflow-y-auto rounded-[14px] p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Settings2 size={16} className="text-accent" />
                <h2 className="text-[15.5px] font-semibold tracking-[-0.015em] text-fg">
                  Glossary Profiles &amp; Extraction
                </h2>
              </div>
              <button
                type="button"
                aria-label="Close glossary profiles dialog"
                onClick={() => setProfilesOpen(false)}
                className="rounded-[6px] p-1 text-muted hover:bg-card-hover hover:text-fg"
              >
                <X size={15} />
              </button>
            </div>

            <div className="space-y-4">
              {/* Bucket Toggle + Profile Selector + CRUD */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="inline-flex rounded-[8px] bg-[var(--hairline)] p-0.5 text-[12px] font-medium">
                  {(["balanced_full", "minimal"] as const).map((b) => (
                    <button
                      key={b}
                      type="button"
                      onClick={() => void switchGlossaryProfile("Default", b)}
                      className={`rounded-[6px] px-2.5 py-1 transition-colors ${
                        glossaryBucket === b
                          ? "bg-[var(--hairline-strong)] text-fg"
                          : "text-muted hover:text-fg"
                      }`}
                    >
                      {b === "balanced_full" ? "Balanced / Full" : "Minimal"}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <SelectDropdown
                    label="Glossary Profile"
                    value={activeGlossaryProfile || "Default"}
                    onChange={(v) => void switchGlossaryProfile(v, glossaryBucket)}
                    options={(glossaryProfiles.length ? glossaryProfiles : ["Default"]).map((p) => ({
                      value: p,
                      label: p,
                    }))}
                    className="w-48"
                  />
                  <button
                    type="button"
                    disabled={!gPromptDirty || savingGProfile}
                    onClick={async () => {
                      setSavingGProfile(true);
                      try {
                        await saveGlossaryProfile(activeGlossaryProfile || "Default", gPromptDraft, glossaryBucket);
                        setGProfileSavedFlash(true);
                        setTimeout(() => setGProfileSavedFlash(false), 1800);
                      } finally {
                        setSavingGProfile(false);
                      }
                    }}
                    className="flex items-center gap-1 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
                  >
                    {gProfileSavedFlash ? <Check size={12} className="text-ok" /> : <Save size={12} />}
                    {gProfileSavedFlash ? "Saved" : "Save"}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setCreatingGProfile(!creatingGProfile);
                      setNewGProfileName("");
                    }}
                    className="flex items-center gap-1 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
                  >
                    <Plus size={12} /> New
                  </button>
                  {activeGProfileItem && activeGProfileItem.protected && (
                    // Default and On-device are PySide6's built-ins: "Delete" resets them to the built-in text.
                    <button
                      type="button"
                      aria-label="Reset glossary profile to built-in text"
                      title={activeGProfileItem.modified ? "Reset to the built-in text" : "Built-in text (unchanged)"}
                      disabled={activeGProfileItem.modified === false}
                      onClick={() => void deleteGlossaryProfile(activeGlossaryProfile, glossaryBucket)}
                      className="flex items-center gap-1 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40 disabled:hover:bg-field"
                    >
                      <RotateCcw size={12} /> Reset
                    </button>
                  )}
                  {activeGProfileItem && !activeGProfileItem.protected && (
                    <button
                      type="button"
                      aria-label="Delete glossary profile"
                      onClick={() => void deleteGlossaryProfile(activeGlossaryProfile, glossaryBucket)}
                      className="rounded-[7px] border border-hairline bg-field p-1.5 text-muted hover:bg-danger/15 hover:text-danger"
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
              </div>

              {creatingGProfile && (
                <form
                  onSubmit={async (e) => {
                    e.preventDefault();
                    if (!newGProfileName.trim()) return;
                    setSavingGProfile(true);
                    try {
                      await saveGlossaryProfile(newGProfileName.trim(), gPromptDraft, glossaryBucket);
                      setCreatingGProfile(false);
                      setNewGProfileName("");
                    } finally {
                      setSavingGProfile(false);
                    }
                  }}
                  className="flex items-center gap-2"
                >
                  <input
                    autoFocus
                    placeholder="New glossary profile name (e.g. Murim / LitRPG)…"
                    value={newGProfileName}
                    onChange={(e) => setNewGProfileName(e.target.value)}
                    className="h-8 flex-1 rounded-[7px] border border-hairline bg-field px-3 text-[12.5px] outline-none focus:border-accent"
                  />
                  <button
                    type="submit"
                    disabled={!newGProfileName.trim() || savingGProfile}
                    className="h-8 rounded-[7px] bg-accent px-3 text-[12px] font-medium text-[var(--accent-fg)] disabled:opacity-40"
                  >
                    Create &amp; Save
                  </button>
                  <button
                    type="button"
                    onClick={() => setCreatingGProfile(false)}
                    className="h-8 rounded-[7px] px-2.5 text-[12px] text-muted hover:text-fg"
                  >
                    Cancel
                  </button>
                </form>
              )}

              {/* Assigned Prompt Editor */}
              <div>
                <div className="mb-1.5 flex items-center justify-between text-[12px]">
                  <span className="font-medium text-fg">
                    Extraction Prompt for <span className="text-accent">{activeGlossaryProfile || "Default"}</span>
                  </span>
                  <span className="text-[11px] text-muted">
                    {gPromptDirty ? "Unsaved changes" : "Synced to profile"}
                  </span>
                </div>
                <textarea
                  aria-label="Glossary extraction prompt"
                  rows={7}
                  spellCheck={false}
                  value={gPromptDraft}
                  onChange={(e) => setGPromptDraft(e.target.value)}
                  placeholder="Instructions for extracting proper nouns, characters, factions, and terms..."
                  className="w-full resize-y rounded-[8px] border border-hairline bg-field px-3.5 py-2.5 font-mono text-[12px] leading-relaxed text-fg outline-none focus:border-accent"
                />
                {/* PySide6: right-click an "Available placeholders" line > "Edit placeholder text…" */}
                <button
                  type="button"
                  disabled={!api}
                  onClick={() => setPlaceholdersOpen(true)}
                  title="Edit the texts of the prompt's placeholders ({description_mandatory}, {gender_instruction}, {relations_instruction}, …) and when each is sent"
                  className="mt-1.5 text-[11.5px] font-medium text-accent hover:underline disabled:opacity-40"
                >
                  Edit placeholder text…
                </button>
              </div>

              {/* Core Extraction Parameters */}
              <div className="rounded-[10px] border border-hairline bg-field/40 p-3.5">
                <div className="mb-2.5 text-[11.5px] font-semibold uppercase tracking-wider text-muted">
                  Core Extraction Parameters
                </div>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <label className="block text-[11.5px] text-muted">
                    Temperature
                    <input
                      type="number"
                      min={0}
                      max={2}
                      step={0.05}
                      value={Number(config.manual_glossary_temperature ?? DEFAULT_GLOSSARY_TEMPERATURE)}
                      onChange={(e) => setValue("manual_glossary_temperature", Number(e.target.value))}
                      className="mt-1 h-8 w-full rounded-[6px] border border-hairline bg-field px-2 font-mono text-[12.5px] text-fg tabular-nums outline-none focus:border-accent"
                    />
                  </label>
                  <label className="block text-[11.5px] text-muted">
                    Max Output Tokens
                    <input
                      type="number"
                      min={-1}
                      step={512}
                      title="-1 uses the main Max Output Tokens"
                      value={glossaryMaxOutputTokens(config.glossary_max_output_tokens)}
                      onChange={(e) => setValue("glossary_max_output_tokens", glossaryMaxOutputTokens(e.target.value))}
                      className="mt-1 h-8 w-full rounded-[6px] border border-hairline bg-field px-2 font-mono text-[12.5px] text-fg tabular-nums outline-none focus:border-accent"
                    />
                  </label>
                  <label className="block text-[11.5px] text-muted">
                    Merge Ch / Req
                    <input
                      type="number"
                      min={1}
                      max={20}
                      step={1}
                      value={Number(config.glossary_request_merge_count ?? 1)}
                      onChange={(e) => setValue("glossary_request_merge_count", Math.max(1, Math.min(20, Number(e.target.value) || 1)))}
                      className="mt-1 h-8 w-full rounded-[6px] border border-hairline bg-field px-2 font-mono text-[12.5px] text-fg tabular-nums outline-none focus:border-accent"
                    />
                  </label>
                  <label className="block text-[11.5px] text-muted">
                    Context Limit
                    <input
                      type="number"
                      min={0}
                      step={1}
                      title="Earlier extraction exchanges a request remembers (with Disable Glossary History off and Contextual Translation on)"
                      value={manualContextLimit(config.manual_context_limit)}
                      onChange={(e) => setValue("manual_context_limit", manualContextLimit(e.target.value))}
                      className="mt-1 h-8 w-full rounded-[6px] border border-hairline bg-field px-2 font-mono text-[12.5px] text-fg tabular-nums outline-none focus:border-accent"
                    />
                  </label>
                </div>
              </div>

              <button
                type="button"
                onClick={() => {
                  setProfilesOpen(false);
                  setWorkspace("settings");
                  goTo("manual_glossary_temperature");
                }}
                className="flex w-full items-center justify-center gap-1.5 rounded-[8px] border border-hairline bg-field px-3 py-2 text-[12.5px] font-medium text-fg hover:bg-card-hover"
              >
                <Settings2 size={13} /> Open All Glossary Settings →
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Above the profiles dialog it is opened from */}
      {placeholdersOpen && api && <PlaceholderTextModal api={api} onClose={() => setPlaceholdersOpen(false)} />}

      {/* Glossary Refinement Modal */}
      {refineOpen && (
        <Modal onClose={() => setRefineOpen(false)} maxWidth={480} scroll className="rounded-[14px] border border-hairline-strong bg-card p-5 shadow-[var(--shadow-lg)]">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Wand2 size={16} className="text-accent" />
              <h2 className="text-[15.5px] font-semibold tracking-[-0.015em] text-fg">Glossary Refinement</h2>
            </div>
            <button
              type="button"
              aria-label="Close refinement dialog"
              onClick={() => setRefineOpen(false)}
              className="rounded-[6px] p-1 text-muted hover:bg-card-hover hover:text-fg"
            >
              <X size={15} />
            </button>
          </div>

          <div className="space-y-4">
            {glossaryProfiles.length > 0 && (
              <div className="space-y-1.5">
                <div className="text-[12px] font-medium text-muted">Glossary Prompt Profile</div>
                <SelectDropdown
                  label="Glossary Prompt Profile"
                  value={activeGlossaryProfile || "Default"}
                  onChange={(v) => void switchGlossaryProfile(v)}
                  options={glossaryProfiles.map((p) => ({ value: p, label: p }))}
                />
              </div>
            )}
            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-[13px] font-medium text-fg">Enable Automatic Refinement</div>
                <div className="text-[11.5px] text-muted">Clean duplicates, resolve surnames, and prune noise after extraction.</div>
              </div>
              <Toggle
                checked={!!config.glossary_refinement_enabled}
                label="Enable Automatic Refinement"
                onChange={(v) => setValue("glossary_refinement_enabled", v)}
              />
            </div>

            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-[13px] font-medium text-fg">Wait for Full Extraction</div>
                <div className="text-[11.5px] text-muted">Run refinement only once all chapters finish extracting.</div>
              </div>
              <Toggle
                checked={!!config.glossary_refinement_wait_for_completion}
                label="Wait for Full Extraction"
                onChange={(v) => setValue("glossary_refinement_wait_for_completion", v)}
              />
            </div>

            <div className="flex items-center justify-between gap-3">
              <div>
                <HelpText label="Description tracker" short={SHORT_DESCRIPTIONS.glossary_description_tracker} labelClass="text-[13px] font-medium text-fg"
                  full="Keep the descriptions dedup, merges and refinement replaced; refinement and Generate profile get them. Uses more tokens." />
              </div>
              <Toggle
                checked={!!config.glossary_description_tracker}
                label="Description tracker"
                onChange={(v) => setValue("glossary_description_tracker", v)}
              />
            </div>
            <div className={`space-y-1.5 ${config.glossary_description_tracker ? "" : "pointer-events-none opacity-50"}`}
              aria-disabled={config.glossary_description_tracker ? undefined : true} data-testid="description-tracker-types">
              <div className="text-[12px] font-medium text-muted">Description tracker entry types</div>
              <SelectDropdown
                label="Description tracker entry types"
                value={String(config.glossary_description_tracker_mode || "characters")}
                onChange={(v) => setValue("glossary_description_tracker_mode", v)}
                options={[
                  { value: "characters", label: "Characters" },
                  { value: "all", label: "All" },
                  { value: "custom", label: "Custom" },
                ]}
              />
              {/* the Custom types: the same control Settings › Glossary gives this key (taxonomy "tags") */}
              {config.glossary_description_tracker_mode === "custom" && descriptionTypesMeta && (
                <SettingControl
                  meta={descriptionTypesMeta}
                  value={config.glossary_description_tracker_custom_types}
                  onChange={(v) => setValue("glossary_description_tracker_custom_types", v)}
                  locked={!config.glossary_description_tracker}
                />
              )}
              {/* how many of the kept descriptions refinement and Generate profile get (the newest; -1 = all) */}
              {descriptionMaxMeta && (
                <div className="flex items-center justify-between gap-3" data-testid="description-tracker-max"
                  title={descriptionMaxMeta.tooltip}>
                  <div className="text-[12px] font-medium text-muted">{descriptionMaxMeta.label}</div>
                  <SettingControl
                    meta={descriptionMaxMeta}
                    value={config.glossary_description_tracker_max ?? descriptionMaxMeta.default ?? 3}
                    onChange={(v) => setValue("glossary_description_tracker_max", v)}
                    locked={!config.glossary_description_tracker}
                  />
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="space-y-1.5">
                <div className="text-[12px] font-medium text-muted">Entry Types</div>
                <SelectDropdown
                  label="Refinement Entry Types"
                  value={String(config.glossary_refinement_type_mode || "all")}
                  onChange={(v) => setValue("glossary_refinement_type_mode", v)}
                  options={[
                    { value: "all", label: "All Types" },
                    { value: "selected", label: "Selected Types" },
                  ]}
                />
              </div>
              <div className="space-y-1.5">
                <div className="text-[12px] font-medium text-muted">Chunking Mode</div>
                <SelectDropdown
                  label="Refinement Chunking Mode"
                  value={String(config.glossary_refinement_chunking_mode || "all")}
                  onChange={(v) => setValue("glossary_refinement_chunking_mode", v)}
                  options={[
                    { value: "all", label: "All Together" },
                    { value: "by_type", label: "By Entry Type" },
                    { value: "chunked", label: "Chunked Batches" },
                  ]}
                />
              </div>
            </div>

            {(data?.refinement_progress?.length ?? 0) > 0 && (
              <div className="rounded-[9px] border border-hairline bg-field/50 p-3">
                <div className="mb-2 flex items-center justify-between text-[11.5px] font-medium text-muted">
                  <span>Refinement Progress by Type</span>
                  <span className="tabular-nums">
                    {data!.refinement_progress!.filter((p) => p.status === "completed").length} /{" "}
                    {data!.refinement_progress!.length} done
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {data!.refinement_progress!.map((rp) => {
                    const cls =
                      rp.status === "completed"
                        ? "bg-ok/15 text-ok"
                        : rp.status === "failed"
                          ? "bg-danger/15 text-danger"
                          : rp.status === "in_progress"
                            ? "bg-accent-soft text-accent"
                            : "bg-[var(--hairline)] text-muted";
                    const tip = [
                      `${rp.entry_type}: ${rp.status}`,
                      rp.model_name ? `Model: ${rp.model_name}` : "",
                      rp.entry_count_before > 0 ? `${rp.entry_count_before} → ${rp.entry_count_after} terms` : "",
                      rp.error ? `Error: ${rp.error}` : "",
                    ]
                      .filter(Boolean)
                      .join(" · ");
                    return (
                      <span
                        key={rp.type_key}
                        title={tip}
                        className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium tabular-nums ${cls}`}
                      >
                        <span>{rp.entry_type}</span>
                        {rp.status === "completed" && rp.entry_count_before > 0 && (
                          <span className="opacity-80">
                            {rp.entry_count_before}→{rp.entry_count_after}
                          </span>
                        )}
                      </span>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="flex items-center justify-between gap-3">
              <div>
                <div className="text-[13px] font-medium text-fg">Force Re-refine Completed Types</div>
                <div className="text-[11.5px] text-muted">Otherwise already-refined types are skipped unless new source terms are added.</div>
              </div>
              <Toggle
                checked={forceRefine}
                label="Force Re-refine Completed Types"
                onChange={setForceRefine}
              />
            </div>

            <button
              type="button"
              onClick={() => {
                setRefineOpen(false);
                setWorkspace("settings");
                goTo("glossary_refinement_system_prompt");
              }}
              className="flex w-full items-center justify-center gap-1.5 rounded-[8px] border border-hairline bg-field px-3 py-2 text-[12.5px] font-medium text-fg hover:bg-card-hover"
            >
              <Settings2 size={13} /> Edit Refinement Prompt &amp; Advanced Settings →
            </button>
          </div>

          <div className="mt-5 flex items-center justify-end gap-2 border-t border-hairline pt-4">
            <button
              type="button"
              onClick={() => setRefineOpen(false)}
              className="rounded-[8px] border border-hairline px-3 py-1.5 text-[12.5px] font-medium text-muted hover:text-fg"
            >
              Close
            </button>
            <button
              type="button"
              disabled={!activeBookPath || isExtracting}
              onClick={() => {
                setValue("glossary_refinement_enabled", true);
                setRefineOpen(false);
                void useSettings.getState().flushNow().then(() =>
                  runJob("glossary", undefined, { action: "refine", enable_refinement: true, force: forceRefine }),
                );
              }}
              className="flex items-center gap-1.5 rounded-[8px] bg-accent px-3.5 py-1.5 text-[12.5px] font-semibold text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
            >
              <Wand2 size={13} /> {forceRefine ? "Force Refine All" : "Run Refinement"}
            </button>
          </div>
        </Modal>
      )}
    </div>
  );
}
