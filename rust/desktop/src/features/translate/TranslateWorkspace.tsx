import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  AlertTriangle, ArrowRight, BarChart3, BookOpen, Brain, Check, CheckCircle2, ChevronDown, ChevronUp,
  Clock, Copy, Cpu, Download, FastForward, FileText, FolderOpen, Layers, MessageSquare, Minus,
  MoreHorizontal, OctagonX, Package, Play, Plug, Plus, RefreshCw, RotateCcw, Save, Search, Send, Settings,
  SlidersHorizontal, Sparkles, Square, Target, Thermometer, Trash2, Wrench, XCircle,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { isWheelLocked, type Question, QuestionModal, SelectDropdown, Toggle, useWheelSelect } from "../../components/controls";
import { HalgakosTrace } from "../../components/HalgakosTrace";
import { isVideoQuestion } from "../../lib/api";
import { pickGlossaryFile, revealPath } from "../../lib/platform";
import { useSettings } from "../../state/settings";
import { BUILD_PENDING_TITLE, buildPendingQuestion } from "../settings/interactiveQuestions";
import { configModel, DEFAULT_DELAY, DEFAULT_DELAY_MAX, DEFAULT_TEMPERATURE, postQaScanEnabled } from "../../lib/defaults";
import { useWorkspace } from "../../state/workspace";
import { ModelPickerPanel } from "../tools/ModelPickerPanel";
import { Modal } from "../../components/Modal";
import { ReviewModal } from "../review/ReviewModal";
import { CHECK_EXISTING_LABEL, useGlossaryNamesDialog } from "../glossary-names/GlossaryNameCheck";

type PillKey = "lang" | "chunk" | "context" | "glossary" | "temp" | "multipass" | "batch" | "run_menu" | "run_opts" | "log_menu" | null;

function formatModelBadge(fullModel: string): { providerTag: string; shortName: string; isFree: boolean } {
  const trimmed = (fullModel || "").trim();
  if (!trimmed) return { providerTag: "", shortName: "Select model…", isFree: false };
  const isFree = trimmed.endsWith(":free");
  const withoutFree = isFree ? trimmed.slice(0, -5) : trimmed;
  const slash = withoutFree.indexOf("/");
  if (slash > 0) {
    const rawProv = withoutFree.slice(0, slash).toLowerCase();
    const rest = withoutFree.slice(slash + 1);
    const map: Record<string, string> = {
      literouter: "LR",
      lr: "LR",
      openrouter: "OR",
      or: "OR",
      openai: "OAI",
      anthropic: "ANT",
      gemini: "GEM",
      deepseek: "DS",
      nvidia: "NIM",
      nim: "NIM",
      ollama: "LOC",
    };
    return {
      providerTag: map[rawProv] ?? rawProv.slice(0, 4).toUpperCase(),
      shortName: rest,
      isFree,
    };
  }
  return { providerTag: "", shortName: withoutFree, isFree };
}

const LOG_ICON_MAP: Array<[string, LucideIcon, string]> = [
  ["🔌", Plug, "text-sky-500"],
  ["🌐", Plug, "text-sky-500"],
  ["📤", Send, "text-sky-500"],
  ["📨", Send, "text-indigo-500"],
  ["📚", BookOpen, "text-indigo-500"],
  ["🔁", RefreshCw, "text-amber-500"],
  ["⚙️", Settings, "text-slate-500"],
  ["⚙", Settings, "text-slate-500"],
  ["📝", FileText, "text-indigo-500"],
  ["🔄", RefreshCw, "text-blue-500"],
  ["📖", BookOpen, "text-blue-500"],
  ["📊", BarChart3, "text-cyan-500"],
  ["🔍", Search, "text-teal-500"],
  ["🎯", Target, "text-rose-500"],
  ["🧠", Brain, "text-violet-500"],
  ["💬", MessageSquare, "text-indigo-500"],
  ["📡", Send, "text-sky-500"],
  ["⏳", Clock, "text-amber-500"],
  ["⏱️", Clock, "text-amber-500"],
  ["⏱", Clock, "text-amber-500"],
  ["🛠️", Wrench, "text-emerald-500"],
  ["🛠", Wrench, "text-emerald-500"],
  ["📥", Download, "text-emerald-500"],
  ["🧹", Sparkles, "text-teal-500"],
  ["✨", Sparkles, "text-violet-500"],
  ["💾", Save, "text-emerald-500"],
  ["✅", CheckCircle2, "text-emerald-500"],
  ["🏁", CheckCircle2, "text-emerald-500"],
  ["⏭️", FastForward, "text-slate-400"],
  ["⏭", FastForward, "text-slate-400"],
  ["♻️", RefreshCw, "text-teal-500"],
  ["♻", RefreshCw, "text-teal-500"],
  ["⚠️", AlertTriangle, "text-amber-500"],
  ["⚠", AlertTriangle, "text-amber-500"],
  ["❌", XCircle, "text-rose-500"],
  ["🛑", OctagonX, "text-rose-500"],
];

function parseLogIcon(text: string): { Icon: LucideIcon | null; cls: string; body: string } {
  const trimmed = text.trimStart();
  for (const [prefix, Icon, cls] of LOG_ICON_MAP) {
    if (trimmed.startsWith(prefix)) {
      return { Icon, cls, body: trimmed.slice(prefix.length).trimStart() };
    }
  }
  return { Icon: null, cls: "", body: text };
}

const GLOSSARY_MODE_OPTIONS = [
  { value: "off", label: "Off" },
  { value: "off_fuzzy_automap", label: "Off (Fuzzy Mapping)" },
  { value: "off_no_automap", label: "Manual Glossary Only" },
  { value: "no_glossary", label: "No Glossary" },
  { value: "minimal", label: "Minimal" },
  { value: "balanced", label: "Balanced" },
  { value: "full", label: "Full" },
  { value: "single_pass", label: "Single Pass" },
];

const GLOSSARY_MODE_SHORT: Record<string, string> = {
  off: "Auto: Off",
  off_fuzzy_automap: "Fuzzy Map",
  off_no_automap: "Manual Only",
  no_glossary: "No Glossary",
  minimal: "Auto: Minimal",
  balanced: "Auto: Balanced",
  full: "Auto: Full",
  single_pass: "Single Pass",
};

// Same list as src/language_options.py (TARGET_LANGUAGES) so the target-language menu offers what Glossarion does.
const TARGET_LANGUAGES = [
  "English", "Spanish", "French", "German", "Italian", "Portuguese", "Russian", "Arabic", "Hindi", "Bengali",
  "Urdu", "Marathi", "Punjabi", "Gujarati", "Tamil", "Telugu", "Kannada", "Malayalam", "Nepali", "Sinhala",
  "Chinese", "Chinese (Simplified)", "Chinese (Traditional)", "Japanese", "Korean", "Turkish", "Azerbaijani",
  "Kazakh", "Uzbek", "Vietnamese", "Bahasa Indonesia", "Malay", "Filipino", "Thai", "Burmese", "Khmer", "Lao",
  "Dutch", "Polish", "Ukrainian", "Persian", "Hebrew", "Greek", "Romanian", "Swedish", "Czech", "Catalan",
  "Bulgarian", "Croatian", "Serbian", "Slovak", "Slovenian", "Hungarian", "Danish", "Finnish", "Norwegian",
  "Swahili", "Afrikaans", "Amharic", "Hausa", "Yoruba", "Zulu",
];

const CHUNK_BUDGET_PRESETS = [4000, 8000, 12000, 16000, 32000];

const CONTEXT_MODES: Array<{ value: string; label: string; short: string }> = [
  { value: "off", label: "Off", short: "Off" },
  { value: "contextual_history", label: "Contextual History", short: "Contextual" },
  { value: "rolling_summary_replace", label: "Rolling Summary (Replace)", short: "Rolling (Replace)" },
  { value: "rolling_summary_append", label: "Rolling Summary (Append)", short: "Rolling (Append)" },
];

function deriveContextMode(config: Record<string, unknown>): string {
  const explicit = String(config.context_mode ?? "").trim().toLowerCase();
  if (CONTEXT_MODES.some((m) => m.value === explicit)) return explicit;
  if (Boolean(config.use_rolling_summary)) {
    return String(config.rolling_summary_mode ?? "replace").toLowerCase() === "append"
      ? "rolling_summary_append"
      : "rolling_summary_replace";
  }
  if (Boolean(config.contextual)) return "contextual_history";
  return "off";
}

const MULTIPASS_MODES: Array<{ value: string; label: string; promptKey: string }> = [
  { value: "full", label: "Full", promptKey: "refinement_system_prompt" },
  { value: "full_with_raw", label: "Full + Raw", promptKey: "refinement_full_with_raw_system_prompt" },
  { value: "failed", label: "Failed", promptKey: "refinement_failed_system_prompt" },
  { value: "partial", label: "Partial", promptKey: "refinement_partial_system_prompt" },
  { value: "partial.b", label: "Partial B", promptKey: "refinement_partial_b_system_prompt" },
  { value: "partial.b2", label: "Partial B2", promptKey: "refinement_partial_b2_system_prompt" },
];

/** "5" -> [5, 5], "5-7" -> [5, 7], "5-" -> [5, 5], "7-5" -> [7, 7]; null for blank or anything else (settings_rules.parse_delay_range). */
export function parseDelayRange(text: string): [number, number] | null {
  const m = /^\s*(\d+(?:\.\d*)?|\.\d+)\s*(?:[-–—]\s*(\d+(?:\.\d*)?|\.\d+)?\s*)?$/.exec(text);
  if (!m) return null;
  const lo = Number(m[1]);
  const hi = m[2] !== undefined ? Number(m[2]) : lo;
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
  return [lo, Math.max(lo, hi)];
}

/** What the delay field shows for the stored `delay` / `delay_max`: "5" or "5-7". A config without a
 * delay is a new user: PySide6's 3-7 range (settings_rules.delay_range_for). */
export function formatDelayRange(low: unknown, high: unknown): string {
  const n = Number(low ?? DEFAULT_DELAY);
  const lo = Number.isFinite(n) && n >= 0 ? n : DEFAULT_DELAY;
  const max = low == null ? (high ?? DEFAULT_DELAY_MAX) : high;
  const h = Number(max);
  const hi = max !== "" && max != null && Number.isFinite(h) && h > lo ? h : lo;
  return hi > lo ? `${lo}-${hi}` : String(lo);
}

function Popover({ open, onClose, align = "left", placement = "bottom", children }: {
  open: boolean; onClose: () => void; align?: "left" | "right"; placement?: "bottom" | "top"; children: React.ReactNode;
}) {
  const anchorRef = useRef<HTMLSpanElement>(null);
  const popRef = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<{ top: number; left: number; ready: boolean }>({ top: 0, left: 0, ready: false });

  useLayoutEffect(() => {
    if (!open) {
      setPos((p) => (p.ready ? { ...p, ready: false } : p));
      return;
    }
    const update = () => {
      const parent = anchorRef.current?.parentElement;
      if (!parent) return;
      const r = parent.getBoundingClientRect();
      const popW = 288; // w-72
      const popH = popRef.current?.offsetHeight || 220;
      const rawLeft = align === "right" ? r.right - popW : r.left;
      const left = Math.max(12, Math.min(rawLeft, window.innerWidth - popW - 12));
      let top = placement === "top" ? r.top - popH - 8 : r.bottom + 8;
      if (top + popH > window.innerHeight - 12) {
        top = Math.max(12, r.top - popH - 8);
      }
      if (top < 12) top = 12;
      setPos({ top, left, ready: true });
    };
    update();
    window.addEventListener("resize", update);
    window.addEventListener("scroll", update, true);
    return () => {
      window.removeEventListener("resize", update);
      window.removeEventListener("scroll", update, true);
    };
  }, [open, align, placement]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest?.("[data-gl-portal-menu]")) return;
      if (popRef.current?.contains(target)) return;
      if (anchorRef.current?.parentElement?.contains(target)) return;
      onClose();
    };
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [open, onClose]);

  if (!open) return null;
  return (
    <>
      <span ref={anchorRef} className="hidden" aria-hidden="true" />
      {createPortal(
        <div
          ref={popRef}
          style={{
            position: "fixed",
            top: pos.top,
            left: pos.left,
            opacity: pos.ready ? 1 : 0,
          }}
          className="z-[60] w-72 rounded-[11px] border border-[var(--hairline-strong)] bg-popover p-4 shadow-[var(--shadow-lg)]"
        >
          {children}
        </div>,
        document.body,
      )}
    </>
  );
}

export function TranslateWorkspace() {
  const { config, setValue, goTo, setCategory } = useSettings();
  const {
    api, books, activeBookPath, promptText, activeProfile, profiles, profileItems, glossary,
    routeReadiness, currentJob, logs, logsTotal, logsHasMore, loadingMoreLogs, liveStream,
    logsExpanded, etaText, apiState, setWorkspace, setLogsExpanded, loadEarlierLogs,
    updatePrompt, runJob, stopJob, answerQuestion, importPickedFiles, importPathsDirect,
    switchProfile, saveProfile, deleteProfile, syncGlossaryForActiveBook, attachManualGlossary,
  } = useWorkspace();

  const [openPill, setOpenPill] = useState<PillKey>(null);
  const [langDraft, setLangDraft] = useState("");
  const [delayDraft, setDelayDraft] = useState<string | null>(null);
  const [copiedLogs, setCopiedLogs] = useState(false);
  const clearLogs = useWorkspace((s) => s.clearLogs);
  const [logStageFilter, setLogStageFilter] = useState<string>("all");
  const [logSearch, setLogSearch] = useState("");
  const [expandedDetailSeqs, setExpandedDetailSeqs] = useState<Set<number>>(() => new Set());
  const [showThinkingStream, setShowThinkingStream] = useState(false);
  const [logIconStyle, setLogIconStyle] = useState<"svg" | "emoji">(() => {
    try {
      return localStorage.getItem("gl-log-icon-style") === "emoji" ? "emoji" : "svg";
    } catch {
      return "svg";
    }
  });
  const toggleLogIconStyle = () => {
    setLogIconStyle((prev) => {
      const next = prev === "svg" ? "emoji" : "svg";
      try { localStorage.setItem("gl-log-icon-style", next); } catch { /* ignore */ }
      return next;
    });
  };
  const [modelModalOpen, setModelModalOpen] = useState(false);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [question, setQuestion] = useState<Question | null>(null);
  /** Interactive Images of the open book: asks first when chapters or characters are missing (PySide6's Build pending). */
  const buildPending = async () => {
    const run = () => void runJob("interactive_images");
    let message = "";
    try {
      await useSettings.getState().flushNow();   // the count follows the settings as shown
      if (api && activeBookPath) {
        const { chapters, characters } = await api.interactivePending(activeBookPath);
        message = buildPendingQuestion(chapters, characters);
      }
    } catch { /* the run says what is wrong */ }
    if (message) setQuestion({ title: BUILD_PENDING_TITLE, message, onYes: run });
    else run();
  };
  const [savingAs, setSavingAs] = useState(false);
  const [newProfileName, setNewProfileName] = useState("");
  const logParentRef = useRef<HTMLDivElement>(null);
  const stickToBottomRef = useRef(true);
  const scrollingUpRef = useRef(false);
  const mountedLogSnapRef = useRef(false);
  const programmaticScrollRef = useRef(false);
  const [logReady, setLogReady] = useState(false);

  const showGlossaryNames = useGlossaryNamesDialog((s) => s.show);
  const activeBook = useMemo(() => {
    if (!activeBookPath) return undefined;
    const base = activeBookPath.split(/[\\/]/).pop()?.toLowerCase() ?? "";
    const stem = base.replace(/\.[^.]+$/, "");
    return books.find(
      (b) =>
        b.path === activeBookPath ||
        b.source_path === activeBookPath ||
        b.output_folder === activeBookPath ||
        (base && b.name.toLowerCase() === base) ||
        (stem && b.name.replace(/\.[^.]+$/, "").toLowerCase() === stem),
    );
  }, [books, activeBookPath]);
  const activeCoverUrl = api && activeBook?.cover_url ? api.assetUrl(activeBook.cover_url) : null;

  const model = configModel(config);
  // "Lock Mouse Wheel" off: the wheel over the Model cell steps through the model list (model_mousewheel_locked)
  const modelItems = useWorkspace((s) => s.modelItems);
  const modelIds = useMemo(() => modelItems.map((m) => m.id), [modelItems]);
  const modelButtonRef = useRef<HTMLButtonElement>(null);
  useWheelSelect(modelButtonRef, !isWheelLocked(config, "model_mousewheel_locked"), modelIds, model,
    (id) => setValue("model", id), modelModalOpen);
  const contextMode = deriveContextMode(config);
  const contextMeta = CONTEXT_MODES.find((m) => m.value === contextMode) ?? CONTEXT_MODES[0];
  const isRollingSummary = contextMode === "rolling_summary_replace" || contextMode === "rolling_summary_append";
  const glossaryMode = String(config.auto_glossary_mode ?? "off");
  const temp = Number(config.translation_temperature ?? DEFAULT_TEMPERATURE);
  const multipassEnabled = Boolean(config.multipass_mode ?? false);
  const multipassMode = String(config.multipass_refinement_mode ?? "full");
  const multipassMeta = MULTIPASS_MODES.find((m) => m.value === multipassMode) ?? MULTIPASS_MODES[0];
  const chunkBudget = Number(config.manual_chunk_size ?? 16134);
  const batchEnabled = Boolean(config.batch_translation ?? true);
  const batchSize = Math.max(1, Number(config.batch_size ?? 5) || 5);
  const targetLang = String(config.output_language ?? "English");
  const shortTarget = targetLang.slice(0, 2).toUpperCase();

  const isRunning = !!currentJob && ["queued", "running", "waiting", "stopping"].includes(currentJob.state);
  const isStopping = currentJob?.state === "stopping";
  const jobKind = currentJob?.kind ?? "translate";
  const isGlossaryRefineJob = jobKind === "glossary" && /refin/i.test(currentJob?.phase ?? "");
  const jobKindLabel =
    isGlossaryRefineJob
      ? "Glossary Refinement"
      : jobKind === "glossary"
        ? "Glossary Extraction"
        : jobKind === "refine"
          ? "Refining Chapters"
          : jobKind === "retranslate"
            ? "Retranslating Flagged"
            : jobKind === "metadata"
              ? "Translating Metadata"
              : jobKind === "review"
                ? "Generating Review"
              : jobKind === "qa"
                ? "QA Scanning"
                : jobKind === "compile"
                  ? "Compiling Output"
                  : jobKind === "interactive_images"
                    ? "Interactive Images"
                    : "Translating";
  const jobUnitLabel = isGlossaryRefineJob ? "Chunk" : jobKind === "metadata" ? "Step" : jobKind === "review" ? "Review" : "Chapter";

  const jobMatchesActive =
    !!currentJob &&
    (!activeBookPath ||
      (currentJob.inputs ?? []).some(
        (p) => p === activeBookPath || p === activeBook?.source_path || p === activeBook?.output_folder,
      ));
  const rawJobTotal = jobMatchesActive ? (currentJob?.progress?.total || 0) : 0;
  const bookTotal = activeBook?.total_chapters || 0;
  const totalChapters = jobKind === "translate" ? Math.max(rawJobTotal, bookTotal) : rawJobTotal;
  const doneChapters = jobMatchesActive
    ? (currentJob?.progress?.completed ?? (jobKind === "translate" ? activeBook?.completed_chapters ?? 0 : 0))
    : (activeBook?.completed_chapters ?? 0);
  const pct = totalChapters > 0 ? Math.min(100, Math.round((doneChapters / totalChapters) * 1000) / 10) : 0;
  const isIndeterminate = isRunning && totalChapters === 0;
  const displayEta = isRunning && jobMatchesActive && totalChapters > 0 && doneChapters < totalChapters ? etaText : "";

  const currentProfileItem = profileItems.find((p) => p.name === activeProfile);

  const filteredLogs = useMemo(() => {
    const q = logSearch.trim().toLowerCase();
    return logs.filter((line) => {
      if (logStageFilter === "errors") {
        const lvl = (line.level || "").toLowerCase();
        if (lvl !== "error" && lvl !== "warn" && !line.text.includes("❌") && !line.text.includes("⚠")) {
          return false;
        }
      } else if (logStageFilter !== "all") {
        const stg = (line.stage || "").toLowerCase();
        const cat = (line.category || "").toLowerCase();
        const combined = `${stg} ${cat} ${line.text.toLowerCase()}`;
        if (!stg.includes(logStageFilter) && !cat.includes(logStageFilter) && !combined.includes(logStageFilter)) {
          return false;
        }
      }
      if (!q) return true;
      const detailStr = line.detail ? JSON.stringify(line.detail).toLowerCase() : "";
      return line.text.toLowerCase().includes(q) || detailStr.includes(q) || (line.stage || "").toLowerCase().includes(q);
    });
  }, [logs, logStageFilter, logSearch]);

  const rowVirtualizer = useVirtualizer({
    count: filteredLogs.length,
    getScrollElement: () => logParentRef.current,
    estimateSize: () => 28,
    initialOffset: () => Math.max(0, filteredLogs.length * 28),
    overscan: 14,
  });

  // Prevent TanStack Virtual from jumping scrollTop backwards when user wheels up through
  // variable-height wrapped log rows, and let our stick-to-bottom effect own bottom anchoring.
  rowVirtualizer.shouldAdjustScrollPositionOnItemSizeChange = (item, _delta, instance) => {
    if (stickToBottomRef.current || scrollingUpRef.current) return false;
    return item.start < (instance.scrollOffset ?? 0);
  };

  const totalLogSize = rowVirtualizer.getTotalSize();
  const hasVisibleLogs = logsExpanded && filteredLogs.length > 0;

  // Reveal log list only once bottom-row dynamic measurements have completely stabilized
  // (scrollHeight unchanged between two consecutive frames, capped at 6 frames) so there is
  // zero vertical shudder or opacity flash on initial mount/hydration.
  useLayoutEffect(() => {
    if (!hasVisibleLogs) {
      mountedLogSnapRef.current = false;
      programmaticScrollRef.current = false;
      setLogReady(true);
      return;
    }
    const el = logParentRef.current;
    if (!el) return;

    setLogReady(false);
    mountedLogSnapRef.current = false;
    programmaticScrollRef.current = true;
    stickToBottomRef.current = true;
    scrollingUpRef.current = false;
    el.scrollTop = el.scrollHeight;

    let rafId = 0;
    let lastHeight = el.scrollHeight;
    let stableFrames = 0;
    let totalFrames = 0;

    const settle = () => {
      const node = logParentRef.current;
      if (!node) return;
      totalFrames += 1;
      const curHeight = node.scrollHeight;
      node.scrollTop = curHeight;
      if (curHeight === lastHeight) {
        stableFrames += 1;
      } else {
        lastHeight = curHeight;
        stableFrames = 0;
      }
      if (stableFrames >= 2 || totalFrames >= 8) {
        mountedLogSnapRef.current = true;
        programmaticScrollRef.current = false;
        setLogReady(true);
        return;
      }
      rafId = requestAnimationFrame(settle);
    };
    rafId = requestAnimationFrame(settle);

    return () => {
      cancelAnimationFrame(rafId);
    };
  }, [hasVisibleLogs]);

  // Keep anchored to the bottom as new live logs arrive or dynamic row heights measure.
  useLayoutEffect(() => {
    if (!hasVisibleLogs || !stickToBottomRef.current) return;
    const el = logParentRef.current;
    if (!el) return;
    programmaticScrollRef.current = true;
    el.scrollTop = el.scrollHeight;
    if (!mountedLogSnapRef.current) return;
    const raf = requestAnimationFrame(() => {
      programmaticScrollRef.current = false;
    });
    return () => cancelAnimationFrame(raf);
  }, [hasVisibleLogs, filteredLogs.length, totalLogSize]);

  useEffect(() => {
    if (!modelModalOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setModelModalOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [modelModalOpen]);

  const fileName = activeBook?.name || (activeBookPath ? activeBookPath.split(/[\\/]/).pop() : "");
  const titleText = activeBook?.title || (activeBookPath ? fileName : "No book selected");

  const cellBtnCls = (active: boolean) =>
    `flex h-full w-full flex-col justify-center gap-0.5 px-3.5 py-2.5 text-left transition-colors ${
      active ? "bg-accent-soft" : "hover:bg-card-hover"
    }`;

  const openKeysSettings = () => {
    setModelModalOpen(false);
    setWorkspace("settings");
    setCategory("network", "Keys & Endpoints");
  };

  const openSetting = (key: string) => {
    setWorkspace("settings");
    goTo(key);
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto bg-canvas px-7 py-6">
      <div className="flex w-full flex-1 flex-col gap-4">
        {/* Top Book Header */}
        <header className="surface-card flex items-center justify-between gap-5 rounded-[14px] px-6 py-5">
          <div className="flex min-w-0 items-center gap-4.5">
            {activeCoverUrl ? (
              <img
                src={activeCoverUrl}
                alt=""
                className="h-[78px] w-[58px] shrink-0 rounded-[8px] border border-hairline object-cover shadow-md"
              />
            ) : (
              <div className="flex h-[78px] w-[58px] shrink-0 items-center justify-center rounded-[8px] border border-hairline bg-field text-muted">
                <FileText size={24} strokeWidth={1.65} />
              </div>
            )}
            <div className="min-w-0">
              <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                <h1 className="truncate text-[20px] font-semibold tracking-[-0.025em] text-fg">{titleText}</h1>
                {activeBook?.author ? (
                  <span className="hidden truncate text-[13.5px] text-muted sm:inline">· {activeBook.author}</span>
                ) : fileName && fileName !== titleText ? (
                  <span className="hidden truncate font-mono text-[13px] text-muted sm:inline">· {fileName}</span>
                ) : null}
              </div>
              <div className="mt-2.5 flex flex-wrap items-center gap-2 text-[12px] text-muted tabular-nums">
                {bookTotal > 0 && (
                  <button
                    type="button"
                    onClick={() => setWorkspace("progress")}
                    title="Open Chapter Progress Manager"
                    className="rounded-[6px] bg-[var(--hairline)] px-2.5 py-1 font-medium text-fg/85 transition-colors hover:bg-[var(--hairline-strong)] hover:text-fg"
                  >
                    {bookTotal} Chapters
                  </button>
                )}
                <div className="relative inline-flex">
                  <button
                    type="button"
                    onClick={() => { setLangDraft(""); setOpenPill(openPill === "lang" ? null : "lang"); }}
                    title={`Target language: ${targetLang}`}
                    className="inline-flex items-center gap-1 rounded-[6px] bg-[var(--hairline)] px-2.5 py-1 font-mono font-medium text-fg/85 transition-colors hover:bg-[var(--hairline-strong)] hover:text-fg"
                  >
                    <span>AUTO</span>
                    <ArrowRight size={11} strokeWidth={2.25} className="text-muted" />
                    <span>{shortTarget}</span>
                    <ChevronDown size={11} className="opacity-75" />
                  </button>
                  <Popover open={openPill === "lang"} onClose={() => setOpenPill(null)}>
                    <div className="mb-2 text-[12.5px] font-semibold text-fg">Target Language</div>
                    <form
                      className="mb-2 flex items-center gap-1.5"
                      onSubmit={(e) => {
                        e.preventDefault();
                        const v = langDraft.trim();
                        if (v) setValue("output_language", v);
                        setOpenPill(null);
                      }}
                    >
                      <input
                        type="text"
                        aria-label="Target language"
                        placeholder={`Type any language (now: ${targetLang})`}
                        value={langDraft}
                        onChange={(e) => setLangDraft(e.target.value)}
                        autoFocus
                        className="h-8 min-w-0 flex-1 rounded-[7px] border border-hairline bg-field px-2.5 text-[12.5px] text-fg outline-none focus:border-accent"
                      />
                      <button
                        type="submit"
                        aria-label="Use this language"
                        className="flex h-8 w-8 shrink-0 items-center justify-center rounded-[7px] bg-accent text-[var(--accent-fg)] hover:opacity-95"
                      >
                        <Check size={13} />
                      </button>
                    </form>
                    <div className="max-h-56 space-y-0.5 overflow-y-auto">
                      {TARGET_LANGUAGES.filter((l) => l.toLowerCase().includes(langDraft.trim().toLowerCase())).map((l) => (
                        <button
                          key={l}
                          type="button"
                          onClick={() => { setValue("output_language", l); setOpenPill(null); }}
                          className={`flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium hover:bg-card-hover ${
                            l === targetLang ? "bg-accent-soft text-accent" : "text-fg"
                          }`}
                        >
                          <span>{l}</span>
                          {l === targetLang && <Check size={12} />}
                        </button>
                      ))}
                    </div>
                  </Popover>
                </div>
                <button
                  type="button"
                  onClick={() => void importPickedFiles()}
                  className="inline-flex items-center gap-1.5 rounded-[6px] border border-hairline bg-field px-2.5 py-1 font-medium text-fg/85 transition-colors hover:bg-card-hover"
                >
                  <FolderOpen size={12} /> {activeBookPath ? "Change File…" : "Select File…"}
                </button>
                {activeBook?.output_folder && (
                  <button
                    type="button"
                    onClick={() => void revealPath(activeBook.output_folder)}
                    title="Open output folder in file manager"
                    className="inline-flex items-center gap-1.5 rounded-[6px] border border-hairline bg-field px-2.5 py-1 font-medium text-muted transition-colors hover:bg-card-hover hover:text-fg"
                  >
                    <FolderOpen size={12} /> Output
                  </button>
                )}
                {activeBookPath && doneChapters > 0 && !isRunning && (
                  <button
                    type="button"
                    onClick={() => void runJob("compile")}
                    title="Compile translated chapters to EPUB 3"
                    className="inline-flex items-center gap-1.5 rounded-[6px] border border-hairline bg-field px-2.5 py-1 font-medium text-muted transition-colors hover:bg-card-hover hover:text-fg"
                  >
                    <Package size={12} /> Compile
                  </button>
                )}
              </div>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2">
            {!activeBookPath && (
              <button
                onClick={() => setWorkspace("library")}
                className="rounded-[8px] border border-hairline bg-field px-3.5 py-2 text-[13px] font-medium text-fg transition-colors hover:bg-card-hover"
              >
                Open Library
              </button>
            )}
            {isRunning ? (
              <button
                onClick={() => void stopJob(isStopping)}
                className="flex items-center gap-2 rounded-[8px] bg-danger px-4 py-2 text-[13px] font-semibold text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.18)] transition-opacity hover:opacity-90"
              >
                <Square size={13} fill="currentColor" />
                {isStopping ? "Force Stop" : "Stop"}
              </button>
            ) : (
              <div className="relative inline-flex rounded-[8px] bg-ok shadow-[inset_0_1px_0_rgba(255,255,255,0.2)]">
                <button
                  disabled={!activeBookPath}
                  onClick={() => void runJob("translate")}
                  className="flex items-center gap-2 rounded-l-[8px] px-3.5 py-2 text-[13px] font-semibold text-white transition-opacity hover:opacity-95 disabled:opacity-40"
                >
                  <Play size={13} fill="currentColor" />
                  <span>Run Translation</span>
                  <kbd className="rounded bg-black/20 px-1.5 py-0.5 font-sans text-[11px] font-medium">⌘↵</kbd>
                </button>
                <button
                  type="button"
                  disabled={!activeBookPath}
                  aria-label="More run options"
                  onClick={() => setOpenPill(openPill === "run_menu" ? null : "run_menu")}
                  className="flex items-center justify-center rounded-r-[8px] px-2 py-2 text-white transition-opacity hover:bg-black/10 disabled:opacity-40"
                >
                  <ChevronDown size={14} />
                </button>
                <Popover open={openPill === "run_menu"} onClose={() => setOpenPill(null)} align="right">
                  <div className="space-y-1">
                    <div className="px-2 pb-1 text-[11px] font-semibold uppercase tracking-wider text-muted">Pipeline &amp; Standalone Modes</div>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("translate", undefined, { mode: "auto" }); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Run Full Pipeline</span>
                      <span className="text-[11px] text-muted">Auto</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("translate", undefined, { mode: "translate_only" }); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Translate Only</span>
                      <span className="text-[11px] text-muted">Skip extract/refine</span>
                    </button>
                    <div className="my-1 border-t border-hairline" />
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("glossary", undefined, { action: "extract" }); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Extract Glossary Only</span>
                      <span className="text-[11px] text-muted">Live DB/CSV</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("glossary", undefined, { action: "refine", enable_refinement: true }); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Refine Glossary (LLM)</span>
                      <span className="text-[11px] text-muted">Dedup/Clean</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("refine", undefined, { mode: multipassMode }); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Multipass Refinement Only</span>
                      <span className="text-[11px] text-muted">{multipassMeta.label}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("retranslate"); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Retranslate Failed / QA</span>
                      <span className="text-[11px] text-muted">Flagged</span>
                    </button>
                    <div className="my-1 border-t border-hairline" />
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("metadata"); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Translate Title &amp; Metadata</span>
                      <span className="text-[11px] text-muted">1 req</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("translate_headers"); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Translate Chapter Headers</span>
                      <span className="text-[11px] text-muted">Batch TOC</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void buildPending(); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Interactive Images</span>
                      <span className="text-[11px] text-muted">Pictures</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); setReviewOpen(true); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Generate Review…</span>
                      <span className="text-[11px] text-muted">Book review</span>
                    </button>
                    <div className="my-1 border-t border-hairline" />
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("qa"); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Run QA Scan</span>
                      <span className="text-[11px] text-muted">HTML + JSON</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); showGlossaryNames(activeBook?.id); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>{CHECK_EXISTING_LABEL}</span>
                      <span className="text-[11px] text-muted">NER</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("async_batch"); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Async Batch API</span>
                      <span className="text-[11px] text-muted">OpenAI/Claude</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); void runJob("compile"); }}
                      className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] font-medium text-fg hover:bg-card-hover"
                    >
                      <span>Compile Output (EPUB/SRT/TXT)</span>
                      <span className="text-[11px] text-muted">⌘B</span>
                    </button>
                  </div>
                </Popover>
              </div>
            )}
          </div>
        </header>

        {/* Route Readiness Alert (if active model needs API key) */}
        {routeReadiness && routeReadiness.needs_api_key && !routeReadiness.has_key && (
          <div className="flex items-center justify-between gap-3 rounded-[10px] border border-warn/35 bg-warn/10 px-4 py-2.5 text-[12.5px]">
            <span className="flex items-center gap-2 text-fg">
              <AlertTriangle size={14} className="shrink-0 text-warn" />
              <span>
                No API key configured for <strong>{model}</strong> ({routeReadiness.provider || "provider"}).
              </span>
            </span>
            <button
              onClick={openKeysSettings}
              className="shrink-0 rounded-[6px] bg-warn/20 px-3 py-1 text-[12px] font-medium text-fg hover:bg-warn/30"
            >
              Configure Keys →
            </button>
          </div>
        )}

        {/* Glossary Review Gate Banner */}
        {currentJob?.state === "waiting" && !isVideoQuestion(currentJob.question) && (
          <div className="flex items-center justify-between gap-4 rounded-[10px] border border-warn/40 bg-warn/10 px-5 py-3">
            <div>
              <div className="text-[13.5px] font-semibold text-fg">Glossary extraction ready for review</div>
              <div className="text-[12px] text-muted">{currentJob.question?.path || "Review extracted terms before continuing translation."}</div>
            </div>
            <div className="flex gap-2">
              <button
                onClick={() => void answerQuestion(false)}
                className="rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
              >
                Cancel Run
              </button>
              <button
                onClick={() => void answerQuestion(true)}
                className="rounded-[7px] bg-ok px-3.5 py-1.5 text-[12.5px] font-semibold text-white hover:opacity-95"
              >
                Approve & Continue
              </button>
            </div>
          </div>
        )}

        {/* Proportional 5-Column Engine Bar (wide Model / Glossary / Context, compact Temp / Multipass) */}
        <section
          aria-label="Engine configuration"
          className="surface-card grid grid-cols-[2.2fr_1.35fr_1.45fr_0.75fr_0.95fr] divide-x divide-[var(--hairline)] rounded-[12px]"
        >
          {/* 1. Model (opens real Model Catalog + Provider Polling modal) */}
          <div className="min-w-0">
            {(() => {
              const mb = formatModelBadge(model);
              return (
                <button
                  ref={modelButtonRef}
                  onClick={() => setModelModalOpen(true)}
                  title={model || "Select model"}
                  className={`${cellBtnCls(modelModalOpen)} rounded-l-[11px]`}
                >
                  <span className="flex items-center gap-1.5 text-[11.5px] font-medium text-muted">
                    <Cpu size={12} /> Model
                  </span>
                  <span className="flex items-center justify-between gap-1.5 text-[13px] font-medium text-fg">
                    <span className="flex min-w-0 items-center gap-1.5">
                      {mb.providerTag && (
                        <span className="shrink-0 rounded bg-accent-soft px-1.5 py-0.5 font-mono text-[10px] font-semibold text-accent">
                          {mb.providerTag}
                        </span>
                      )}
                      <span className="truncate font-mono text-[12.5px]">{mb.shortName}</span>
                      {mb.isFree && (
                        <span className="shrink-0 rounded bg-ok/15 px-1.5 py-0.5 text-[10px] font-semibold text-ok">
                          free
                        </span>
                      )}
                    </span>
                    <ChevronDown size={13} className="shrink-0 text-muted" />
                  </span>
                </button>
              );
            })()}
          </div>

          {/* 2. Context */}
          <div className="relative min-w-0">
            <button onClick={() => setOpenPill(openPill === "context" ? null : "context")} className={cellBtnCls(openPill === "context")}>
              <span className="flex items-center gap-1.5 text-[11.5px] font-medium text-muted">
                <MessageSquare size={12} /> Context
              </span>
              <span className="flex items-center justify-between gap-1 text-[13px] font-medium text-fg">
                <span className="truncate">{contextMeta.short}</span>
                <ChevronDown size={13} className="shrink-0 text-muted" />
              </span>
            </button>
            <Popover open={openPill === "context"} onClose={() => setOpenPill(null)}>
              <div className="mb-3 flex items-center justify-between">
                <span className="text-[12.5px] font-semibold text-fg">Context & Memory</span>
                <button
                  type="button"
                  onClick={() => { setOpenPill(null); setWorkspace("settings"); setCategory("context", "Rolling Summary"); }}
                  className="text-[11.5px] font-medium text-accent"
                >
                  All settings →
                </button>
              </div>
              <div className="space-y-1.5">
                <div className="text-[12px] text-muted">Context Mode</div>
                <SelectDropdown
                  label="Context Mode"
                  value={contextMode}
                  onChange={(v) => setValue("context_mode", v)}
                  options={CONTEXT_MODES.map((m) => ({ value: m.value, label: m.label }))}
                />
              </div>
              {contextMode === "contextual_history" && (
                <label className="mt-3 block text-[12px] text-muted">
                  History Exchanges
                  <input
                    type="number"
                    min={0}
                    max={20}
                    value={Number(config.translation_history_limit ?? 2)}
                    onChange={(e) => setValue("translation_history_limit", Number(e.target.value))}
                    className="mt-1.5 h-8 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-fg tabular-nums outline-none focus:border-accent"
                  />
                </label>
              )}
              {isRollingSummary && (
                <div className="mt-3 grid grid-cols-2 gap-2">
                  <label className="block text-[12px] text-muted">
                    Summarize last
                    <input
                      type="number"
                      min={1}
                      max={50}
                      value={Number(config.rolling_summary_exchanges ?? 5)}
                      onChange={(e) => setValue("rolling_summary_exchanges", Number(e.target.value))}
                      className="mt-1.5 h-8 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-fg tabular-nums outline-none focus:border-accent"
                    />
                  </label>
                  <label className="block text-[12px] text-muted">
                    Retain entries
                    <input
                      type="number"
                      min={1}
                      max={50}
                      value={Number(config.rolling_summary_max_entries ?? 5)}
                      onChange={(e) => setValue("rolling_summary_max_entries", Number(e.target.value))}
                      className="mt-1.5 h-8 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-fg tabular-nums outline-none focus:border-accent"
                    />
                  </label>
                </div>
              )}
            </Popover>
          </div>

          {/* 3. Glossary */}
          <div className="relative min-w-0">
            <button onClick={() => setOpenPill(openPill === "glossary" ? null : "glossary")} className={cellBtnCls(openPill === "glossary")}>
              <span className="flex items-center gap-1.5 text-[11.5px] font-medium text-muted">
                <BookOpen size={12} /> Glossary
              </span>
              <span className="flex items-center justify-between gap-1 text-[13px] font-medium text-fg tabular-nums">
                <span className="truncate">
                  {glossaryMode === "no_glossary"
                    ? "Off"
                    : glossary?.name && glossary.terms > 0
                      ? `${glossary.name.split(/[/\\]/).pop()} · ${glossary.terms}`
                      : GLOSSARY_MODE_SHORT[glossaryMode] ?? `Auto: ${glossaryMode}`}
                </span>
                <ChevronDown size={13} className="shrink-0 text-muted" />
              </span>
            </button>
            <Popover open={openPill === "glossary"} onClose={() => setOpenPill(null)}>
              <div className="mb-3 flex items-center justify-between">
                <span className="text-[12.5px] font-semibold text-fg">Glossary Mode</span>
                <button
                  type="button"
                  onClick={() => { setOpenPill(null); void runJob("glossary"); }}
                  disabled={!activeBookPath}
                  className="text-[11.5px] font-medium text-accent disabled:opacity-40"
                >
                  Extract now
                </button>
              </div>
              <div className="space-y-1.5">
                <div className="text-[12px] text-muted">Auto / Manual Mode</div>
                <SelectDropdown
                  label="Auto-Glossary Mode"
                  value={glossaryMode}
                  onChange={(v) => {
                    setValue("auto_glossary_mode", v);
                    void useSettings.getState().flushNow().then(() => syncGlossaryForActiveBook());
                  }}
                  options={GLOSSARY_MODE_OPTIONS}
                />
              </div>
              <div className="mt-3.5 border-t border-hairline pt-3">
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="text-[12px] font-medium text-muted">Manual Glossary File</span>
                  {glossary?.path && (
                    <button
                      type="button"
                      onClick={() => {
                        void attachManualGlossary("");
                      }}
                      className="text-[11px] font-medium text-muted hover:text-danger"
                    >
                      Clear
                    </button>
                  )}
                </div>
                <div className="mb-2.5 truncate text-[12px] text-fg/85" title={glossary?.path || undefined}>
                  {glossary?.path && glossary?.name ? `${glossary.name.split(/[/\\]/).pop()} (${glossary.terms} terms)` : "None attached"}
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => {
                      void pickGlossaryFile().then((p) => {
                        if (p) void importPathsDirect([p]);
                      });
                    }}
                    className="flex-1 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg transition-colors hover:bg-card-hover"
                  >
                    Load Manual…
                  </button>
                  <button
                    type="button"
                    onClick={() => { setOpenPill(null); setWorkspace("glossary"); }}
                    className="rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-muted transition-colors hover:bg-card-hover hover:text-fg"
                  >
                    Studio →
                  </button>
                </div>
              </div>
            </Popover>
          </div>

          {/* 4. Temp */}
          <div className="relative min-w-0">
            <button onClick={() => setOpenPill(openPill === "temp" ? null : "temp")} className={cellBtnCls(openPill === "temp")}>
              <span className="flex items-center gap-1.5 text-[11.5px] font-medium text-muted">
                <Thermometer size={12} /> Temp
              </span>
              <span className="flex items-center justify-between gap-1 text-[13px] font-medium text-fg tabular-nums">
                <span>{temp.toFixed(1)}</span>
                <ChevronDown size={13} className="shrink-0 text-muted" />
              </span>
            </button>
            <Popover open={openPill === "temp"} onClose={() => setOpenPill(null)} align="right">
              <div className="mb-2.5 flex items-center justify-between text-[12.5px]">
                <span className="font-semibold text-fg">Temperature</span>
                <span className="font-mono font-semibold text-accent tabular-nums">{temp.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={temp}
                onChange={(e) => setValue("translation_temperature", Number(e.target.value))}
                className="gl-range w-full"
              />
              <div className="mt-1.5 flex justify-between text-[11px] text-muted">
                <span>Deterministic (0.0)</span>
                <span>Creative (2.0)</span>
              </div>
            </Popover>
          </div>

          {/* 5. Multipass */}
          <div className="relative min-w-0">
            <button onClick={() => setOpenPill(openPill === "multipass" ? null : "multipass")} className={`${cellBtnCls(openPill === "multipass")} rounded-r-[11px]`}>
              <span className="flex items-center gap-1.5 text-[11.5px] font-medium text-muted">
                <Layers size={12} /> Multipass
              </span>
              <span className="flex items-center justify-between gap-1 text-[13px] font-medium text-fg">
                <span className="truncate">{multipassEnabled ? multipassMeta.label : "Off"}</span>
                <ChevronDown size={13} className="shrink-0 text-muted" />
              </span>
            </button>
            <Popover open={openPill === "multipass"} onClose={() => setOpenPill(null)} align="right">
              <div className="mb-3 flex items-center justify-between">
                <span className="text-[12.5px] font-semibold text-fg">Multipass Refinement</span>
                <Toggle
                  checked={multipassEnabled}
                  label="Enable Multipass Refinement"
                  onChange={(v) => setValue("multipass_mode", v)}
                />
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {MULTIPASS_MODES.map((m) => {
                  const selected = multipassEnabled && multipassMode === m.value;
                  return (
                    <button
                      key={m.value}
                      type="button"
                      onClick={() => {
                        setValue("multipass_mode", true);
                        setValue("multipass_refinement_mode", m.value);
                      }}
                      className={`rounded-[6px] px-2.5 py-1.5 text-[12px] font-medium transition-colors ${
                        selected
                          ? "bg-accent text-[var(--accent-fg)]"
                          : "bg-[var(--hairline)] text-fg/85 hover:bg-[var(--hairline-strong)]"
                      }`}
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>
              <div className="mt-3 border-t border-hairline pt-2.5">
                <button
                  type="button"
                  onClick={() => {
                    setOpenPill(null);
                    openSetting(multipassMeta.promptKey);
                  }}
                  className="flex w-full items-center justify-between rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg transition-colors hover:bg-card-hover"
                >
                  <span>Edit Refinement Prompt</span>
                  <span className="text-accent">→</span>
                </button>
              </div>
            </Popover>
          </div>
        </section>

        {/* System Prompt Card with Full Profile Switch / Save / Save As / Delete */}
        <section className="surface-card rounded-[12px] p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <span className="text-[14px] font-semibold tracking-[-0.015em] text-fg">System Prompt</span>
              {profiles.length > 0 && (
                <SelectDropdown
                  label="Prompt Profile"
                  value={activeProfile}
                  onChange={(name) => void switchProfile(name)}
                  options={profiles.map((p) => ({ value: p, label: p }))}
                  wheelSelect={!isWheelLocked(config, "profile_mousewheel_locked")}
                  className="w-48"
                />
              )}
            </div>
            <div className="flex items-center gap-1.5">
              {activeProfile && (
                <button
                  type="button"
                  onClick={() => void saveProfile(activeProfile, promptText)}
                  className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
                >
                  <Save size={12} /> Save
                </button>
              )}
              <button
                type="button"
                onClick={() => { setSavingAs(!savingAs); setNewProfileName(""); }}
                className="flex items-center gap-1 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
              >
                <Plus size={12} /> New Profile
              </button>
              {activeProfile && currentProfileItem && currentProfileItem.protected && (
                // Built-in profiles can't be deleted: "Delete" resets them to the built-in text.
                <button
                  type="button"
                  aria-label="Reset profile to built-in text"
                  title={currentProfileItem.modified ? "Reset to the built-in text" : "Built-in text (unchanged)"}
                  disabled={currentProfileItem.modified === false}
                  onClick={() => void deleteProfile(activeProfile)}
                  className="flex items-center gap-1 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40 disabled:hover:bg-field"
                >
                  <RotateCcw size={12} /> Reset
                </button>
              )}
              {activeProfile && currentProfileItem && !currentProfileItem.protected && (
                <button
                  type="button"
                  aria-label="Delete profile"
                  onClick={() => void deleteProfile(activeProfile)}
                  className="rounded-[7px] border border-hairline bg-field p-1.5 text-muted hover:bg-danger/15 hover:text-danger"
                >
                  <Trash2 size={13} />
                </button>
              )}
            </div>
          </div>

          {savingAs && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (!newProfileName.trim()) return;
                void saveProfile(newProfileName.trim(), promptText).then(() => setSavingAs(false));
              }}
              className="mb-3 flex items-center gap-2"
            >
              <input
                autoFocus
                placeholder="New profile name (e.g. Xianxia_VN)…"
                value={newProfileName}
                onChange={(e) => setNewProfileName(e.target.value)}
                /* Profile name autofill: completes existing profile names while typing (on by default). */
                list={config.profile_name_autofill !== false ? "profile-name-autofill" : undefined}
                autoComplete="off"
                className="h-8 flex-1 rounded-[7px] border border-hairline bg-field px-3 text-[12.5px] outline-none focus:border-accent"
              />
              {config.profile_name_autofill !== false && (
                <datalist id="profile-name-autofill" data-testid="profile-name-autofill">
                  {profiles.map((p) => (
                    <option key={p} value={p} />
                  ))}
                </datalist>
              )}
              <button type="submit" disabled={!newProfileName.trim()} className="h-8 rounded-[7px] bg-accent px-3 text-[12px] font-medium text-white disabled:opacity-40">
                Create & Save
              </button>
              <button type="button" onClick={() => setSavingAs(false)} className="h-8 rounded-[7px] px-2.5 text-[12px] text-muted hover:text-fg">
                Cancel
              </button>
            </form>
          )}

          <textarea
            aria-label="System Prompt"
            rows={8}
            spellCheck={false}
            value={promptText}
            onChange={(e) => updatePrompt(e.target.value)}
            onBlur={() => setValue("system_prompt", promptText)}
            placeholder="You are an expert literary translator..."
            className="w-full resize-y rounded-[8px] border border-hairline bg-field px-4 py-3 font-mono text-[12.5px] leading-relaxed text-fg outline-none transition-colors focus:border-accent"
          />
        </section>

        {/* Live Activity Telemetry & Integrated Log Drawer */}
        <section
          className={`surface-card flex min-h-0 flex-col rounded-[12px] ${
            logsExpanded ? "min-h-[280px] flex-1" : "shrink-0"
          }`}
        >
          <div className="p-5 pb-4">
            <div className="mb-2.5 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Sparkles size={14} className={isRunning ? "text-ok" : "text-muted"} />
                <span className="text-[12.5px] font-medium text-muted">Live Activity</span>
                {currentJob?.phase && (
                  <span className="rounded-full bg-accent-soft px-2 py-0.5 text-[11px] font-medium text-accent">
                    {currentJob.phase}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                <div className="relative">
                  <button
                    type="button"
                    aria-label="Log options"
                    onClick={() => setOpenPill(openPill === "log_menu" ? null : "log_menu")}
                    className="flex h-7 w-7 items-center justify-center rounded-[6px] text-muted transition-colors hover:bg-card-hover hover:text-fg"
                  >
                    <MoreHorizontal size={15} />
                  </button>
                  <Popover open={openPill === "log_menu"} onClose={() => setOpenPill(null)} align="right">
                    <div className="space-y-1">
                      <div className="px-2 pb-1 text-[11px] font-semibold uppercase tracking-wider text-muted">Activity Options</div>
                      <button
                        type="button"
                        onClick={() => {
                          toggleLogIconStyle();
                          setOpenPill(null);
                        }}
                        className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12px] font-medium text-fg hover:bg-card-hover"
                      >
                        <span>Log Icons</span>
                        <span className="rounded bg-field px-1.5 py-0.5 text-[11px] text-muted">
                          {logIconStyle === "svg" ? "Vector SVG" : "System Emoji"}
                        </span>
                      </button>
                      <button
                        type="button"
                        disabled={logs.length === 0}
                        onClick={() => {
                          const text = logs.map((l) => `[${new Date(l.ts * 1000).toLocaleTimeString([], { hour12: false })}] ${l.text}`).join("\n");
                          void navigator.clipboard?.writeText(text);
                          setCopiedLogs(true);
                          setTimeout(() => setCopiedLogs(false), 1500);
                          setOpenPill(null);
                        }}
                        className="flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
                      >
                        <span className="inline-flex items-center gap-1.5">
                          {copiedLogs ? <Check size={12} className="text-ok" /> : <Copy size={12} />}
                          Copy Logs
                        </span>
                        <span className="text-[11px] text-muted tabular-nums">{logs.length}</span>
                      </button>
                      <button
                        type="button"
                        disabled={logs.length === 0}
                        onClick={() => { void clearLogs(); setOpenPill(null); }}
                        className="flex w-full items-center gap-1.5 rounded-[7px] px-2.5 py-1.5 text-left text-[12px] font-medium text-danger hover:bg-danger/10 disabled:opacity-40"
                      >
                        <Trash2 size={12} /> Clear Logs
                      </button>
                    </div>
                  </Popover>
                </div>
                <button
                  onClick={() => setLogsExpanded(!logsExpanded)}
                  className="flex items-center gap-1 text-[12px] font-medium text-muted transition-colors hover:text-fg"
                >
                  {logsExpanded ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
                  <span>{logsExpanded ? "Hide logs" : "Show logs"}</span>
                </button>
              </div>
            </div>

            <div className="mb-2.5 flex items-baseline justify-between gap-3 text-[15px] tabular-nums">
              <div className="flex flex-wrap items-baseline gap-2">
                <span className="font-semibold tracking-[-0.015em] text-fg">
                  {isRunning && jobKind !== "translate"
                    ? totalChapters > 0
                      ? `${jobKindLabel} · ${jobUnitLabel} ${doneChapters} / ${totalChapters} · ${pct}%`
                      : `${jobKindLabel}…`
                    : totalChapters > 0
                      ? `Chapter ${doneChapters} / ${totalChapters} · ${pct}%`
                      : "Idle"}
                </span>
                {displayEta && (
                  <span className="text-[12.5px] font-normal text-muted">
                    {displayEta}
                  </span>
                )}
              </div>
              {apiState.in_flight > 0 && (
                <span className="text-[12px] font-normal text-muted">{apiState.in_flight} active requests</span>
              )}
            </div>

            <div className="mb-3.5 h-2 w-full overflow-hidden rounded-full bg-[var(--hairline)]">
              <div
                className={`progress-gradient h-full rounded-full transition-all duration-300 ease-[var(--ease-spring)] ${
                  isIndeterminate ? "animate-pulse" : ""
                }`}
                style={{ width: isIndeterminate ? "100%" : `${pct}%` }}
              />
            </div>

            <div className="flex flex-wrap gap-2 text-[11.5px] font-medium tabular-nums">
              <div className="relative">
                <button
                  type="button"
                  onClick={() => setOpenPill(openPill === "chunk" ? null : "chunk")}
                  title="Edit chunk budget (source tokens per chunk)"
                  className="inline-flex items-center gap-1 rounded-full bg-accent-soft px-2.5 py-0.5 text-accent transition-all hover:ring-1 hover:ring-accent/45"
                >
                  <span>{(chunkBudget / 1000).toFixed(1)}k chunk budget</span>
                  <ChevronDown size={11} className="opacity-75" />
                </button>
                <Popover open={openPill === "chunk"} onClose={() => setOpenPill(null)} placement="top">
                  <div className="mb-2 text-[12.5px] font-semibold text-fg">Chunk Budget</div>
                  <div className="mb-2 text-[12px] text-muted">Maximum source tokens per translation chunk.</div>
                  <input
                    type="number"
                    aria-label="Chunk budget (tokens)"
                    min={0}
                    step={1000}
                    value={chunkBudget}
                    onChange={(e) => setValue("manual_chunk_size", Math.max(0, Math.round(Number(e.target.value) || 0)))}
                    className="h-8 w-full rounded-[7px] border border-hairline bg-field px-2.5 text-center font-mono text-[13px] font-medium text-fg tabular-nums outline-none focus:border-accent"
                  />
                  <div className="mt-2.5 grid grid-cols-5 gap-1">
                    {CHUNK_BUDGET_PRESETS.map((preset) => (
                      <button
                        key={preset}
                        type="button"
                        onClick={() => setValue("manual_chunk_size", preset)}
                        className={`rounded-[6px] py-1 font-mono text-[11.5px] font-medium tabular-nums transition-colors ${
                          chunkBudget === preset
                            ? "bg-accent text-[var(--accent-fg)]"
                            : "bg-[var(--hairline)] text-fg/80 hover:bg-[var(--hairline-strong)]"
                        }`}
                      >
                        {preset / 1000}k
                      </button>
                    ))}
                  </div>
                  <div className="mt-3 border-t border-hairline pt-2.5 text-right">
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); openSetting("manual_chunk_size"); }}
                      className="text-[11.5px] font-medium text-accent hover:underline"
                    >
                      All chunking settings →
                    </button>
                  </div>
                </Popover>
              </div>
              <div className="relative">
                <button
                  type="button"
                  onClick={() => setOpenPill(openPill === "batch" ? null : "batch")}
                  title="Configure Batch Translation & Batch Size"
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 transition-all ${
                    batchEnabled
                      ? "bg-ok/15 text-ok hover:ring-1 hover:ring-ok/45"
                      : "bg-[var(--hairline)] text-muted hover:text-fg"
                  }`}
                >
                  <span>{batchEnabled ? `Batch: ${batchSize}` : "Batch: Off"}</span>
                  <ChevronDown size={11} className="opacity-75" />
                </button>
                <Popover open={openPill === "batch"} onClose={() => setOpenPill(null)} placement="top">
                  <div className="mb-3 flex items-center justify-between">
                    <span className="text-[12.5px] font-semibold text-fg">Batch Translation</span>
                    <Toggle
                      checked={batchEnabled}
                      label="Enable Batch Translation"
                      onChange={(v) => setValue("batch_translation", v)}
                    />
                  </div>
                  <div className="mb-2 flex items-center justify-between text-[12px] text-muted">
                    <span>Batch Size (concurrent)</span>
                    <span className="font-mono font-semibold text-fg tabular-nums">{batchSize}</span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      aria-label="Decrease batch size"
                      disabled={batchSize <= 1}
                      onClick={() => {
                        setValue("batch_translation", true);
                        setValue("batch_size", Math.max(1, batchSize - 1));
                      }}
                      className="flex h-8 w-8 shrink-0 items-center justify-center rounded-[7px] border border-hairline bg-field text-fg transition-colors hover:bg-card-hover disabled:opacity-40"
                    >
                      <Minus size={13} />
                    </button>
                    <input
                      type="number"
                      aria-label="Batch size"
                      min={1}
                      max={100}
                      value={batchSize}
                      onChange={(e) => {
                        const n = Math.max(1, Math.min(100, Number(e.target.value) || 1));
                        setValue("batch_translation", true);
                        setValue("batch_size", n);
                      }}
                      className="h-8 flex-1 rounded-[7px] border border-hairline bg-field px-2.5 text-center font-mono text-[13px] font-medium text-fg tabular-nums outline-none focus:border-accent"
                    />
                    <button
                      type="button"
                      aria-label="Increase batch size"
                      disabled={batchSize >= 100}
                      onClick={() => {
                        setValue("batch_translation", true);
                        setValue("batch_size", Math.min(100, batchSize + 1));
                      }}
                      className="flex h-8 w-8 shrink-0 items-center justify-center rounded-[7px] border border-hairline bg-field text-fg transition-colors hover:bg-card-hover disabled:opacity-40"
                    >
                      <Plus size={13} />
                    </button>
                  </div>
                  <div className="mt-2.5 grid grid-cols-5 gap-1">
                    {[1, 3, 5, 10, 20].map((preset) => (
                      <button
                        key={preset}
                        type="button"
                        onClick={() => {
                          setValue("batch_translation", true);
                          setValue("batch_size", preset);
                        }}
                        className={`rounded-[6px] py-1 font-mono text-[11.5px] font-medium tabular-nums transition-colors ${
                          batchEnabled && batchSize === preset
                            ? "bg-accent text-[var(--accent-fg)]"
                            : "bg-[var(--hairline)] text-fg/80 hover:bg-[var(--hairline-strong)]"
                        }`}
                      >
                        {preset}
                      </button>
                    ))}
                  </div>
                  <div className="mt-3 border-t border-hairline pt-2.5 text-right">
                    <button
                      type="button"
                      onClick={() => { setOpenPill(null); openSetting("batch_size"); }}
                      className="text-[11.5px] font-medium text-accent hover:underline"
                    >
                      All batch settings →
                    </button>
                  </div>
                </Popover>
              </div>
              <div className="relative">
                <button
                  type="button"
                  onClick={() => setOpenPill(openPill === "run_opts" ? null : "run_opts")}
                  title="Quick pacing, chapter range, token limits & post-QA options"
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 transition-colors ${
                    String(config.chapter_range ?? "").trim() || postQaScanEnabled(config)
                      ? "bg-accent-soft text-accent hover:ring-1 hover:ring-accent/45"
                      : "bg-[var(--hairline)] text-muted hover:text-fg"
                  }`}
                >
                  <SlidersHorizontal size={11} />
                  <span>
                    {String(config.chapter_range ?? "").trim()
                      ? `Range: ${String(config.chapter_range).trim()}`
                      : postQaScanEnabled(config)
                        ? "Run Options · Auto QA"
                        : "Run Options"}
                  </span>
                  <ChevronDown size={11} className="opacity-75" />
                </button>
                <Popover open={openPill === "run_opts"} onClose={() => setOpenPill(null)} placement="top">
                  <div className="space-y-3">
                    <div className="text-[12.5px] font-semibold text-fg">Quick Run Options</div>
                    <label className="block text-[11.5px] text-muted">
                      Chapter Range <span className="opacity-70">(e.g. 1-20, 28-35)</span>
                      <input
                        type="text"
                        placeholder="All pending chapters"
                        value={String(config.chapter_range ?? "")}
                        onChange={(e) => setValue("chapter_range", e.target.value)}
                        className="mt-1 h-8 w-full rounded-[6px] border border-hairline bg-field px-2.5 font-mono text-[12px] text-fg outline-none focus:border-accent"
                      />
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      <label className="block text-[11.5px] text-muted">
                        Max Output Tokens
                        <input
                          type="number"
                          min={0}
                          step={1024}
                          placeholder="128000"
                          value={config.max_output_tokens ? String(config.max_output_tokens) : ""}
                          onChange={(e) => setValue("max_output_tokens", e.target.value ? Number(e.target.value) : 0)}
                          className="mt-1 h-8 w-full rounded-[6px] border border-hairline bg-field px-2 font-mono text-[12px] text-fg outline-none focus:border-accent"
                        />
                      </label>
                      <label className="block text-[11.5px] text-muted" title="Seconds between API calls, counted from when the previous call finished. A range like 5-7 waits a random time between the two.">
                        API Delay (s, or 5-7)
                        <input
                          type="text"
                          inputMode="decimal"
                          value={delayDraft ?? formatDelayRange(config.delay, config.delay_max)}
                          onChange={(e) => {
                            const text = e.target.value;
                            setDelayDraft(text);
                            const parsed = parseDelayRange(text);
                            if (parsed) {
                              setValue("delay", parsed[0]);
                              setValue("delay_max", parsed[1] > parsed[0] ? parsed[1] : "");
                            }
                          }}
                          onBlur={() => setDelayDraft(null)}
                          className="mt-1 h-8 w-full rounded-[6px] border border-hairline bg-field px-2 font-mono text-[12px] text-fg outline-none focus:border-accent"
                        />
                      </label>
                    </div>
                    <label className="flex items-center justify-between text-[12px] text-fg">
                      <span>Stream Tokens Live (SSE)</span>
                      <Toggle
                        checked={Boolean(config.enable_streaming ?? true)}
                        label="Enable live token streaming"
                        onChange={(v) => setValue("enable_streaming", v)}
                      />
                    </label>
                    <label className="flex items-center justify-between text-[12px] text-fg">
                      <span>Log Model Thinking</span>
                      <Toggle
                        checked={Boolean(config.stream_thinking_logs ?? true)}
                        label="Stream reasoning/thinking traces into logs"
                        onChange={(v) => setValue("stream_thinking_logs", v)}
                      />
                    </label>
                    <label className="flex items-center justify-between text-[12px] text-fg">
                      <span>Glossary Review Gate</span>
                      <Toggle
                        checked={Boolean(config.glossary_review_gate ?? false)}
                        label="Pause after glossary extraction for review"
                        onChange={(v) => setValue("glossary_review_gate", v)}
                      />
                    </label>
                    <label className="flex items-center justify-between text-[12px] text-fg">
                      <span>Post-Translation QA Scan</span>
                      <Toggle
                        checked={postQaScanEnabled(config)}
                        label="Auto-run QA scan after translation"
                        onChange={(v) => setValue("post_qa_scan", v)}
                      />
                    </label>
                    <label className="flex items-center justify-between text-[12px] text-fg">
                      <span>Auto-Compile Output</span>
                      <Toggle
                        checked={Boolean(config.auto_compile_output ?? true)}
                        label="Auto-compile EPUB/TXT/SRT when translation completes"
                        onChange={(v) => setValue("auto_compile_output", v)}
                      />
                    </label>
                    <label className="flex items-center justify-between text-[12px] text-fg">
                      <span>Write SDLXLIFF Sidecars</span>
                      <Toggle
                        checked={Boolean(config.write_sdlxliff ?? true)}
                        label="Write SDLXLIFF sidecars"
                        onChange={(v) => setValue("write_sdlxliff", v)}
                      />
                    </label>
                    <label className="flex items-center justify-between text-[12px] text-fg">
                      <span>Debug Payload Snapshots</span>
                      <Toggle
                        checked={Boolean(config.debug_payload_logging ?? false)}
                        label="Save full redacted request/response payload JSON"
                        onChange={(v) => setValue("debug_payload_logging", v)}
                      />
                    </label>
                  </div>
                </Popover>
              </div>
              {(currentJob?.progress?.failed ?? 0) > 0 && (
                <button
                  type="button"
                  onClick={() => setWorkspace("progress")}
                  className="rounded-full bg-danger/15 px-2.5 py-0.5 text-danger transition-all hover:ring-1 hover:ring-danger/45"
                >
                  {currentJob?.progress?.failed} failed
                </button>
              )}
              {apiState.waiting > 0 && (
                <button
                  type="button"
                  onClick={() => openSetting("delay")}
                  title="Configure API call delay in Settings"
                  className="rounded-full bg-warn/15 px-2.5 py-0.5 text-warn transition-all hover:ring-1 hover:ring-warn/45"
                >
                  {apiState.waiting} cooldown
                </button>
              )}
            </div>
          </div>

          {logsExpanded && (
            <div className="flex min-h-[260px] max-h-[520px] flex-1 flex-col overflow-hidden rounded-b-[11px] border-t border-hairline bg-field/60">
              {/* Live Streaming Output / Thinking Preview */}
              {(liveStream.active || liveStream.content || liveStream.thinking) && (
                <div className="border-b border-hairline bg-card/85 px-4 py-2.5 text-[12px]">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 font-medium text-fg">
                      <span className={`inline-block h-2 w-2 rounded-full ${liveStream.active ? "animate-pulse bg-ok" : "bg-muted"}`} />
                      <span>Live Stream{liveStream.chapterKey ? ` · ${liveStream.chapterKey}` : ""}</span>
                    </div>
                    {liveStream.thinking && (
                      <button
                        type="button"
                        onClick={() => setShowThinkingStream((v) => !v)}
                        className="inline-flex items-center gap-1 rounded-[6px] bg-violet-500/15 px-2 py-0.5 text-[11px] font-medium text-violet-400 hover:bg-violet-500/25"
                      >
                        <Brain size={11} />
                        {showThinkingStream ? "Hide Thinking" : `Show Thinking (${liveStream.thinking.length} chars)`}
                      </button>
                    )}
                  </div>
                  {showThinkingStream && liveStream.thinking && (
                    <pre className="mt-2 max-h-28 overflow-y-auto whitespace-pre-wrap break-words rounded-[6px] border border-violet-500/25 bg-field/90 p-2 font-mono text-[11px] text-muted">
                      {liveStream.thinking}
                    </pre>
                  )}
                  {liveStream.content && (
                    <pre className="mt-1.5 max-h-28 overflow-y-auto whitespace-pre-wrap break-words rounded-[6px] bg-field/70 p-2 font-mono text-[11.5px] text-fg">
                      {liveStream.content.slice(-2400)}
                    </pre>
                  )}
                </div>
              )}

              {/* Log Filter, Search, Load Earlier & Full Export Bar */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-card/60 px-4 py-2">
                <div role="tablist" aria-label="Log stage filter" className="flex flex-wrap items-center gap-1">
                  {[
                    ["all", "All"],
                    ["glossary", "Glossary"],
                    ["translate", "Translate"],
                    ["refine", "Refine"],
                    ["api", "API"],
                    ["qa", "QA"],
                    ["errors", "Errors"],
                  ].map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      role="tab"
                      aria-selected={logStageFilter === id}
                      onClick={() => setLogStageFilter(id)}
                      className={`rounded-[6px] px-2 py-0.5 text-[11px] font-medium transition-colors ${
                        logStageFilter === id
                          ? "bg-accent text-[var(--accent-fg)]"
                          : "bg-field text-muted hover:text-fg"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <div className="relative">
                    <Search size={11} className="absolute left-2 top-1/2 -translate-y-1/2 text-muted" />
                    <input
                      aria-label="Search logs"
                      placeholder="Search logs…"
                      value={logSearch}
                      onChange={(e) => setLogSearch(e.target.value)}
                      className="h-6.5 w-44 rounded-[6px] border border-hairline bg-field pl-6 pr-2 text-[11.5px] text-fg outline-none focus:border-accent"
                    />
                  </div>
                  <span className="font-mono text-[11px] text-muted tabular-nums">
                    {filteredLogs.length.toLocaleString()}
                    {logsTotal > logs.length ? ` / ${logsTotal.toLocaleString()}` : ""}
                  </span>
                  {logsHasMore && (
                    <button
                      type="button"
                      disabled={loadingMoreLogs}
                      onClick={() => void loadEarlierLogs()}
                      className="rounded-[6px] border border-hairline bg-field px-2 py-0.5 text-[11px] font-medium text-accent hover:bg-card-hover disabled:opacity-40"
                    >
                      {loadingMoreLogs ? "Loading…" : "Load Earlier"}
                    </button>
                  )}
                  {api && typeof api.exportLogsUrl === "function" && (
                    <a
                      href={api.exportLogsUrl({
                        stage: logStageFilter !== "all" && logStageFilter !== "errors" ? logStageFilter : undefined,
                        level: logStageFilter === "errors" ? "error" : undefined,
                        search: logSearch.trim() || undefined,
                      })}
                      download="glossarion_logs.log"
                      className="inline-flex items-center gap-1 rounded-[6px] border border-hairline bg-field px-2 py-0.5 text-[11px] font-medium text-fg hover:bg-card-hover"
                    >
                      <Download size={11} /> Export Log
                    </a>
                  )}
                </div>
              </div>

              <div className="relative flex min-h-0 flex-1 overflow-hidden">
                <HalgakosTrace align="right" size="compact" />
                <div
                  ref={logParentRef}
                  onWheel={(e) => {
                    if (e.deltaY < 0) {
                      scrollingUpRef.current = true;
                      stickToBottomRef.current = false;
                      programmaticScrollRef.current = false;
                    } else if (e.deltaY > 0) {
                      scrollingUpRef.current = false;
                    }
                  }}
                  onScroll={(e) => {
                    if (programmaticScrollRef.current) return;
                    const el = e.currentTarget;
                    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 36;
                    if (nearBottom && !scrollingUpRef.current) {
                      stickToBottomRef.current = true;
                    } else if (!nearBottom) {
                      stickToBottomRef.current = false;
                    }
                  }}
                  className={`relative z-10 min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 py-2.5 font-mono text-[12px] text-fg ${
                    filteredLogs.length > 0 && !logReady ? "invisible" : "visible"
                  }`}
                >
                  {filteredLogs.length === 0 ? (
                    <div className="flex h-full items-center justify-center text-muted">
                      {logs.length === 0
                        ? "No log output yet — run a translation to stream live output."
                        : "No logs match the current stage or search filter."}
                    </div>
                  ) : (
                    <div
                      style={{
                        height: `${totalLogSize}px`,
                        position: "relative",
                        width: "100%",
                        flexShrink: 0,
                      }}
                    >
                      {rowVirtualizer.getVirtualItems().map((vRow) => {
                        const line = filteredLogs[vRow.index];
                        const { Icon, cls, body } = parseLogIcon(line.text);
                        const lvl = (line.level || "").toLowerCase();
                        const levelCls =
                          lvl === "error"
                            ? "text-danger"
                            : lvl === "warn"
                              ? "text-warn"
                              : "text-fg";
                        const hasDetail = line.detail != null && line.detail !== "";
                        const detailOpen = hasDetail && expandedDetailSeqs.has(line.seq);
                        return (
                          <div
                            key={`${line.id ?? "live"}-${line.seq}-${vRow.index}`}
                            data-index={vRow.index}
                            ref={rowVirtualizer.measureElement}
                            style={{
                              position: "absolute",
                              top: 0,
                              left: 0,
                              width: "100%",
                              transform: `translateY(${vRow.start}px)`,
                            }}
                            className="py-0.5 tabular-nums"
                          >
                            <div className="flex items-start gap-2 leading-[20px]">
                              <span className="shrink-0 text-muted">
                                [{new Date(line.ts * 1000).toLocaleTimeString([], { hour12: false })}]
                              </span>
                              {line.stage && (
                                <span className="shrink-0 rounded bg-[var(--hairline)] px-1.5 py-0.2 text-[10px] uppercase text-muted">
                                  {line.stage}
                                </span>
                              )}
                              {logIconStyle === "svg" ? (
                                <>
                                  {Icon && <Icon size={13} strokeWidth={2.1} className={`mt-1 shrink-0 ${cls}`} />}
                                  <span className={`min-w-0 flex-1 whitespace-pre-wrap break-words ${levelCls}`}>{body}</span>
                                </>
                              ) : (
                                <span className={`min-w-0 flex-1 whitespace-pre-wrap break-words ${levelCls}`}>{line.text}</span>
                              )}
                              {hasDetail && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setExpandedDetailSeqs((prev) => {
                                      const next = new Set(prev);
                                      if (next.has(line.seq)) next.delete(line.seq);
                                      else next.add(line.seq);
                                      return next;
                                    });
                                  }}
                                  className="shrink-0 rounded bg-accent-soft px-1.5 py-0.5 text-[10px] font-medium text-accent hover:opacity-90"
                                >
                                  {detailOpen ? "Hide" : "JSON"}
                                </button>
                              )}
                            </div>
                            {detailOpen && (
                              <pre className="mt-1 ml-20 overflow-x-auto whitespace-pre-wrap break-words rounded-[6px] border border-hairline bg-card/90 p-2 text-[11px] text-muted">
                                {typeof line.detail === "string"
                                  ? line.detail
                                  : JSON.stringify(line.detail, null, 2)}
                              </pre>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>

        {!logsExpanded && (
          <div className="relative min-h-[220px] flex-1 overflow-hidden">
            <HalgakosTrace align="center" className="top-3 bottom-1" />
          </div>
        )}
      </div>

      <QuestionModal question={question} onClose={() => setQuestion(null)} />
      {reviewOpen && <ReviewModal onClose={() => setReviewOpen(false)} />}


      {/* Full Model Selector & Provider Polling Modal */}
      {modelModalOpen && (
        <Modal
          label="Provider, API Key & Model Setup"
          onClose={() => setModelModalOpen(false)}
          maxWidth={740}
          maxHeight={780}
          fill
          className="relative rounded-[14px] border border-[var(--hairline-strong)] bg-popover p-5 shadow-[var(--shadow)]"
        >
          <ModelPickerPanel compact fitParent onPicked={() => setModelModalOpen(false)} onOpenKeys={openKeysSettings} />
        </Modal>
      )}
    </div>
  );
}
