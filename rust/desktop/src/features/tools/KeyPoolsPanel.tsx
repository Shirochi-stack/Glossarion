import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useShallow } from "zustand/react/shallow";
import {
  ArrowDown,
  ArrowUp,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  KeyRound,
  Pencil,
  Plus,
  Trash2,
  Upload,
  XCircle,
  Zap,
} from "lucide-react";
import { SelectDropdown, Toggle } from "../../components/controls";
import type { KeyPoolsView, PoolKeyEntry, ProviderManifest } from "../../lib/api";
import { readFontScale } from "../../lib/guiScale";
import {
  adjustedTreeFontSize, TREE_FONT_SIZE_KEY, TREE_HEIGHTS_KEY, boundedTreeHeight, treeFontRatio, treeHeights,
  treeIdForPool, withTreeHeight,
} from "../../lib/keyTreeView";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";

const KEYLESS_PROVIDERS = new Set([
  "ollama",
  "authcd",
  "authgem",
  "authgpt",
  "authnd",
  "opera",
  "lmstudio",
  "local",
  "ollamapull",
  "koboldpull",
  "authds",
  "authchatgpt",
  "authgrok",
  "authnan",
  "authgem-vertex",
  "antigravity",
  "authza",
  "ocagy",
  "autharena",
  "search-gemini",
  "opencode",
  "ocz",
  "vertex",
  "google-translate",
  "google-translate-free",
]);

/** The Transcription pool's run settings: which entries transcribe and what a koboldpull/ one runs on
 * (`transcription_core.BACKENDS`, `DEVICES`). */
const TRANSCRIPTION_RUN = [
  {
    key: "video_transcribe_backend",
    label: "Transcribe with",
    tip:
      "Which entries of this list transcribe: the free koboldpull/ ones on this computer, or the API ones.\n" +
      "Ask me: asked when a video is transcribed.",
    options: [
      { value: "ask", label: "Ask me" },
      { value: "local", label: "On this computer" },
      { value: "api", label: "API keys" },
    ],
  },
  {
    key: "transcription_local_device",
    label: "koboldpull/ transcribes on",
    tip:
      "The NVIDIA GPU build of KoboldCpp is several times faster and a larger download.\n" +
      "Ask me: asked once per run, before the GPU build is downloaded.",
    options: [
      { value: "ask", label: "Ask me" },
      { value: "gpu", label: "NVIDIA GPU" },
      { value: "cpu", label: "CPU" },
    ],
  },
];

/** Pools whose keys the chat test cannot check (`key_pool_service.UNTESTABLE_POOLS`). */
const UNTESTABLE_POOLS = new Set(["tts", "transcription"]);

/** `authgpt2`, `authcd3` ...: numbered sign-ins never use a key string. */
export function isKeylessProviderId(provider: string): boolean {
  const id = provider.trim().toLowerCase();
  return KEYLESS_PROVIDERS.has(id) || /^(authgpt|authcd|authnd)[1-9]\d{0,3}$/.test(id);
}

/** Custom themed autocomplete combobox replacing native <datalist> (avoids dark OS popups on light theme). */
function ModelOverrideCombobox({
  value,
  onChange,
  placeholder,
  suggestions,
}: {
  value: string;
  onChange: (v: string) => void;
  placeholder: string;
  suggestions: string[];
}) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ left: number; top: number; width: number; flip: boolean } | null>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const filtered = useMemo(() => {
    const q = value.trim().toLowerCase();
    const list = q ? suggestions.filter((id) => id.toLowerCase().includes(q)) : suggestions;
    return list.slice(0, 80);
  }, [suggestions, value]);

  const updatePos = () => {
    const el = wrapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom;
    const flip = spaceBelow < 240 && rect.top > spaceBelow;
    setPos({
      left: Math.max(8, Math.min(rect.left, window.innerWidth - rect.width - 8)),
      top: flip ? rect.top - 4 : rect.bottom + 4,
      width: Math.max(rect.width, 260),
      flip,
    });
  };

  useLayoutEffect(() => {
    if (open) updatePos();
  }, [open, filtered.length]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node;
      if (wrapRef.current?.contains(t) || menuRef.current?.contains(t)) return;
      setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", updatePos);
    window.addEventListener("scroll", updatePos, true);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", updatePos);
      window.removeEventListener("scroll", updatePos, true);
    };
  }, [open]);

  return (
    <div ref={wrapRef} className="relative">
      <input
        aria-label="Model"
        placeholder={placeholder}
        value={value}
        onFocus={() => setOpen(true)}
        onMouseDown={(e) => e.stopPropagation()}
        onChange={(e) => {
          onChange(e.target.value);
          setOpen(true);
        }}
        className="h-8.5 w-full rounded-[6px] border border-hairline bg-field pl-2.5 pr-7 font-mono text-[12.5px] text-fg outline-none focus:border-accent"
      />
      {suggestions.length > 0 && (
        <button
          type="button"
          tabIndex={-1}
          aria-label="Toggle model suggestions"
          onClick={() => setOpen((v) => !v)}
          className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-muted hover:text-fg"
        >
          <ChevronDown size={13} className={`transition-transform ${open ? "rotate-180" : ""}`} />
        </button>
      )}
      {open && pos && filtered.length > 0 && createPortal(
        <div
          ref={menuRef}
          role="listbox"
          data-gl-portal-menu="true"
          style={{
            position: "fixed",
            left: pos.left,
            top: pos.top,
            width: pos.width,
            transform: pos.flip ? "translateY(-100%)" : undefined,
          }}
          className="z-[110] overflow-hidden rounded-[10px] border border-[var(--hairline-strong)] bg-popover p-1 shadow-[var(--shadow)]"
        >
          <div className="max-h-60 space-y-0.5 overflow-y-auto">
            {filtered.map((id) => {
              const active = id === value.trim();
              return (
                <button
                  key={id}
                  type="button"
                  role="option"
                  aria-selected={active}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    onChange(id);
                    setOpen(false);
                  }}
                  className={`flex w-full items-center justify-between gap-2 rounded-[6px] px-2.5 py-1.5 text-left font-mono text-[12px] transition-colors ${
                    active ? "bg-accent-soft font-medium text-fg" : "text-fg/90 hover:bg-[var(--hairline)]"
                  }`}
                >
                  <span className="truncate">{id}</span>
                  {active && <Check size={12} className="shrink-0 text-accent" />}
                </button>
              );
            })}
          </div>
        </div>,
        document.body,
      )}
    </div>
  );
}

/** The provider choice that stores no provider: the key's provider comes from its model, as in PySide6 and Flet. */
export const AUTO_PROVIDER = "";
export const AUTO_PROVIDER_LABEL = "Auto (from model)";
/** key_pool_service.missing_model_error */
export const MISSING_MODEL_ERROR = "Please enter a model name";

export function KeyPoolsPanel({ initialPool = "multi" }: { initialPool?: string }) {
  const { api, modelItems } = useWorkspace(
    useShallow((s) => ({ api: s.api, modelItems: s.modelItems })),
  );
  const { config, setValue } = useSettings();
  const [data, setData] = useState<KeyPoolsView | null>(null);
  const [providers, setProviders] = useState<ProviderManifest[]>([]);
  const [activePoolId, setActivePoolId] = useState(initialPool);
  const [formOpen, setFormOpen] = useState(false);
  const [editingIndex, setEditingIndex] = useState<number | null>(null);
  const importInputRef = useRef<HTMLInputElement>(null);

  // Add / Edit Key form fields
  const [provider, setProvider] = useState(AUTO_PROVIDER);
  const [name, setName] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [model, setModel] = useState("");
  const [temperature, setTemperature] = useState("");
  const [reasoningEffort, setReasoningEffort] = useState("");
  const [thinkingBudget, setThinkingBudget] = useState("");
  const [maxOutputTokens, setMaxOutputTokens] = useState("");
  const [cooldownSecs, setCooldownSecs] = useState("");
  const [apiCallDelayMs, setApiCallDelayMs] = useState("");
  const [useCustomEndpoint, setUseCustomEndpoint] = useState(false);
  const [endpoint, setEndpoint] = useState("");

  const [testing, setTesting] = useState<string | null>(null);
  const [mutating, setMutating] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [testResult, setTestResult] = useState<{ ok: boolean; message: string; latency_ms: number } | null>(null);
  const [notice, setNotice] = useState("");
  const mutQueueRef = useRef<Promise<void>>(Promise.resolve());

  // Key list zoom (multi_api_key_tree_font_size) and per-list height (multi_api_key_tree_heights)
  const [dragHeight, setDragHeight] = useState<number | null>(null);
  const listElRef = useRef<HTMLDivElement | null>(null);
  const listWheelCleanup = useRef<(() => void) | null>(null);
  const zoomListRef = useRef<(delta: number) => void>(() => {});
  zoomListRef.current = (delta) => setValue(TREE_FONT_SIZE_KEY, adjustedTreeFontSize(config, delta));
  const bindKeyList = useCallback((el: HTMLDivElement | null) => {
    listWheelCleanup.current?.();
    listWheelCleanup.current = null;
    listElRef.current = el;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey || !e.deltaY) return;
      e.preventDefault();
      zoomListRef.current(e.deltaY < 0 ? 1 : -1);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    listWheelCleanup.current = () => el.removeEventListener("wheel", onWheel);
  }, []);

  const runPoolMutation = (fn: () => Promise<KeyPoolsView>) => {
    mutQueueRef.current = mutQueueRef.current
      .then(async () => {
        setMutating(true);
        try {
          const next = await fn();
          setData(next);
        } catch (err) {
          setNotice(err instanceof Error ? err.message : "Failed to update key pool.");
          setTimeout(() => setNotice(""), 4000);
        } finally {
          setMutating(false);
        }
      });
    return mutQueueRef.current;
  };

  useEffect(() => {
    if (!api) return;
    void api.keyPools().then(setData);
    void api.providers().then((r) => setProviders(r.providers ?? [])).catch(() => {});
  }, [api]);

  const pool = data?.pools.find((p) => p.id === activePoolId) ?? data?.pools[0];
  const selectedProvider = providers.find((p) => p.id === provider);
  const isKeylessProvider =
    selectedProvider?.requires_api_key === false || isKeylessProviderId(provider);

  const resetForm = () => {
    setEditingIndex(null);
    setProvider(AUTO_PROVIDER);
    setName("");
    setApiKey("");
    setModel("");
    setTemperature("");
    setReasoningEffort("");
    setThinkingBudget("");
    setMaxOutputTokens("");
    setCooldownSecs("");
    setApiCallDelayMs("");
    setEndpoint("");
    setUseCustomEndpoint(false);
    setAdvancedOpen(false);
    setFormOpen(false);
  };

  const openEditForm = (entry: PoolKeyEntry) => {
    setEditingIndex(entry.index);
    setProvider(entry.provider || AUTO_PROVIDER);
    setName(entry.name || "");
    setApiKey("");
    setModel(entry.model || "");
    setTemperature(entry.temperature != null ? String(entry.temperature) : "");
    setReasoningEffort(entry.reasoning_effort || "");
    setThinkingBudget(entry.thinking_budget != null ? String(entry.thinking_budget) : "");
    setMaxOutputTokens(entry.max_output_tokens != null ? String(entry.max_output_tokens) : "");
    setCooldownSecs(entry.cooldown_secs != null && entry.cooldown_secs !== 60 ? String(entry.cooldown_secs) : "");
    setApiCallDelayMs(entry.api_call_delay_ms != null && entry.api_call_delay_ms > 0 ? String(entry.api_call_delay_ms) : "");
    setEndpoint(entry.custom_endpoint || "");
    const hasCustomEp = Boolean(entry.use_individual_endpoint || entry.custom_endpoint);
    setUseCustomEndpoint(hasCustomEp);
    const hasAdv =
      entry.temperature != null ||
      Boolean(entry.reasoning_effort) ||
      entry.thinking_budget != null ||
      entry.max_output_tokens != null ||
      (entry.cooldown_secs != null && entry.cooldown_secs !== 60) ||
      (entry.api_call_delay_ms != null && entry.api_call_delay_ms > 0) ||
      hasCustomEp;
    setAdvancedOpen(hasAdv);
    setFormOpen(true);
  };

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!api || !pool) return;
    const isEdit = editingIndex !== null;
    if (!isEdit && !isKeylessProvider && !apiKey.trim()) return;
    // PySide6 / Flet `missing_model_error`: every key needs its model (Auto finds the provider from it)
    if (!model.trim()) {
      setNotice(MISSING_MODEL_ERROR);
      setTimeout(() => setNotice(""), 4000);
      return;
    }
    const label =
      name.trim() ||
      (provider === AUTO_PROVIDER
        ? "Key"
        : `${selectedProvider?.name ?? (provider === "custom" ? "Custom" : provider)} Key`);
    const parsedTemp = temperature.trim() !== "" && Number.isFinite(Number(temperature)) ? Number(temperature) : null;
    const parsedBudget =
      thinkingBudget.trim() !== "" && Number.isFinite(Number(thinkingBudget))
        ? Math.round(Number(thinkingBudget))
        : null;
    const parsedMaxTok =
      maxOutputTokens.trim() !== "" && Number.isFinite(Number(maxOutputTokens))
        ? Math.round(Number(maxOutputTokens))
        : null;
    const parsedCooldown =
      cooldownSecs.trim() !== "" && Number.isFinite(Number(cooldownSecs)) ? Math.round(Number(cooldownSecs)) : null;
    const parsedDelay =
      apiCallDelayMs.trim() !== "" && Number.isFinite(Number(apiCallDelayMs))
        ? Math.round(Number(apiCallDelayMs))
        : null;

    const payload: Record<string, unknown> = {
      name: label,
      provider,
      model: model.trim(),
      temperature: parsedTemp,
      reasoning_effort: reasoningEffort,
      thinking_budget: parsedBudget,
      max_output_tokens: parsedMaxTok,
      cooldown_secs: parsedCooldown,
      api_call_delay_ms: parsedDelay,
      custom_endpoint: provider === "custom" || useCustomEndpoint ? endpoint.trim() : "",
      use_individual_endpoint: provider === "custom" || (useCustomEndpoint && Boolean(endpoint.trim())),
    };
    if (apiKey.trim()) {
      payload.api_key = apiKey.trim();
    } else if (!isEdit && isKeylessProvider) {
      payload.api_key = "";
    }

    const next = isEdit
      ? await api.updatePoolKey(pool.id, editingIndex, payload)
      : await api.addPoolKey(pool.id, payload);
    setData(next);
    resetForm();
  };

  const runTest = async (poolId: string, index?: number) => {
    if (!api) return;
    const tag = `${poolId}:${index ?? "main"}`;
    setTesting(tag);
    setTestResult(null);
    try {
      const res = await api.testApiKey(poolId, index);
      setTestResult(res);
      // Refresh pool list so persisted last_test_ok/last_test_message badges update immediately
      const refreshed = await api.keyPools().catch(() => null);
      if (refreshed) setData(refreshed);
    } finally {
      setTesting(null);
    }
  };

  const handleExport = async () => {
    if (!api || typeof api.exportKeyPools !== "function") return;
    // the real keys, as PySide6 and Flet export them: a masked file could not be imported anywhere
    const bundle = await api.exportKeyPools(false);
    const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "glossarion_key_pools.json";
    a.click();
    URL.revokeObjectURL(url);
    setNotice("Exported every key pool (the file holds your API keys; keep it private).");
    setTimeout(() => setNotice(""), 3000);
  };

  const handleImportFile = async (file: File) => {
    if (!api || typeof api.importKeyPools !== "function") return;
    try {
      const parsed = JSON.parse(await file.text()) as Record<string, unknown>;
      const next = await api.importKeyPools(parsed);
      setData(next);
      setNotice("Imported key pools successfully.");
      setTimeout(() => setNotice(""), 3500);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Failed to import key pools JSON.");
    }
  };

  if (!data || !pool) return null;

  const listTreeId = treeIdForPool(pool.id);
  const listHeight: number | undefined = dragHeight ?? treeHeights(config)[listTreeId];

  const forceRotation = Boolean(config.force_key_rotation ?? data.force_key_rotation);
  const rotationFreq = Math.max(1, Number(config.rotation_frequency ?? data.rotation_frequency ?? 1) || 1);

  const providerLabel = (id?: string) => {
    if (!id) return "Default";
    if (id === "custom") return "Custom Endpoint";
    return providers.find((p) => p.id === id)?.name ?? id;
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2 text-[14px] font-semibold text-fg">
            <KeyRound size={15} className="text-accent" />
            <span>Multi-API Key Pools &amp; Connection Testing</span>
          </div>
          <div className="mt-0.5 text-[12px] text-muted">
            Route keys across {data.pools.length} specialized pools with cross-provider fallback, per-key cooldowns, and live completion probes.
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <input
            ref={importInputRef}
            type="file"
            accept=".json"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleImportFile(f);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            onClick={() => void handleExport()}
            className="flex items-center gap-1 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
          >
            <Download size={12} /> Export
          </button>
          <button
            type="button"
            onClick={() => importInputRef.current?.click()}
            className="flex items-center gap-1 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover"
          >
            <Upload size={12} /> Import
          </button>
          <button
            type="button"
            disabled={testing !== null}
            onClick={() => void runTest("main")}
            className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-3 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-50"
          >
            <Zap size={13} className="text-ok" />
            {testing === "main:main" ? "Testing…" : "Test Main Key"}
          </button>
        </div>
      </div>

      {/* Rotation Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-[9px] border border-hairline bg-field/50 px-3.5 py-2.5 text-[12px]">
        <div className="flex items-center gap-2.5">
          <Toggle
            checked={forceRotation}
            label="Force Key Rotation"
            onChange={(v) => setValue("force_key_rotation", v)}
          />
          <div>
            <div className="font-medium text-fg">Force Key Rotation</div>
            <div className="text-[11px] text-muted">
              {forceRotation
                ? `Rotate to next healthy key every ${rotationFreq} request${rotationFreq === 1 ? "" : "s"}.`
                : "Sticky mode: stay on one key until rate-limited or errored (best for prompt caching)."}
            </div>
          </div>
        </div>
        <label className="flex items-center gap-2 text-muted">
          <span>Rotate every</span>
          <input
            type="number"
            min={1}
            max={100}
            disabled={!forceRotation}
            value={rotationFreq}
            onChange={(e) => setValue("rotation_frequency", Math.max(1, Number(e.target.value) || 1))}
            className="h-7 w-16 rounded-[6px] border border-hairline bg-field px-2 text-center font-mono text-[12px] text-fg tabular-nums outline-none focus:border-accent disabled:opacity-40"
          />
          <span>req</span>
        </label>
      </div>

      {notice && (
        <div className="rounded-[8px] border border-accent/35 bg-accent-soft px-3.5 py-2 text-[12px] font-medium text-accent">
          {notice}
        </div>
      )}

      {testResult && (
        <div className={`flex items-center gap-2 rounded-[8px] border px-3.5 py-2 text-[12.5px] ${
          testResult.ok ? "border-ok/35 bg-ok/10 text-ok" : "border-danger/35 bg-danger/10 text-danger"
        }`}>
          {testResult.ok ? <CheckCircle2 size={14} /> : <XCircle size={14} />}
          <span className="flex-1 break-words">{testResult.message}</span>
          <span className="font-mono text-[11.5px] opacity-80 tabular-nums">{testResult.latency_ms} ms</span>
        </div>
      )}

      {/* Pool Selector Pills */}
      <div className="flex flex-wrap gap-1.5">
        {data.pools.map((p) => (
          <button
            key={p.id}
            type="button"
            onClick={() => {
              setActivePoolId(p.id);
              resetForm();
              // the free local Whisper entry is added when the pool has none
              if (p.id === "transcription" && api) void runPoolMutation(() => api.ensureLocalTranscription());
            }}
            className={`inline-flex items-center gap-1.5 rounded-[7px] px-2.5 py-1 text-[12px] font-medium transition-colors ${
              p.id === pool.id ? "bg-accent text-white" : "bg-field text-muted hover:text-fg"
            }`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${p.enabled ? "bg-ok" : "bg-muted/40"}`} />
            <span>{p.title.replace(/ Keys.*$/, "")}</span>
            <span className="rounded bg-black/20 px-1.5 text-[10.5px] tabular-nums">{p.entries.length}</span>
          </button>
        ))}
      </div>

      {/* Active Pool Card */}
      <div className="rounded-[10px] border border-hairline bg-field/70 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-[13.5px] font-semibold text-fg">{pool.title}</div>
            {pool.description && <div className="text-[12px] text-muted">{pool.description}</div>}
          </div>
          <div className="flex items-center gap-3">
            <label className="flex items-center gap-2 text-[12.5px] text-muted">
              <span>Enable Pool</span>
              <Toggle
                checked={pool.enabled}
                label={`Enable ${pool.title}`}
                onChange={(v) => api && void api.toggleKeyPool(pool.id, v).then(setData)}
              />
            </label>
            <button
              type="button"
              onClick={() => {
                if (formOpen) resetForm();
                else {
                  setEditingIndex(null);
                  setFormOpen(true);
                }
              }}
              className="flex items-center gap-1 rounded-[7px] bg-accent px-2.5 py-1.5 text-[12px] font-medium text-white hover:opacity-95"
            >
              <Plus size={13} /> Add Key
            </button>
          </div>
        </div>

        {pool.id === "transcription" && (
          <div className="mb-3 flex flex-wrap items-center gap-x-6 gap-y-2 text-[12.5px] text-muted">
            {TRANSCRIPTION_RUN.map(({ key, label, tip, options }) => (
              <div key={key} className="flex items-center gap-2" title={tip}>
                <span>{label}:</span>
                <SelectDropdown
                  label={label}
                  value={options.find((o) => o.value === String(config[key] ?? "").trim().toLowerCase())?.value ?? "ask"}
                  onChange={(v) => setValue(key, v)}
                  options={options}
                  className="w-45"
                />
              </div>
            ))}
            <label
              className="flex w-full cursor-pointer items-center gap-2 text-fg"
              title={"Off: a video uses the last answers without asking (the choices beside this one, and the last\noutput and languages picked in the questions)."}
            >
              <input
                type="checkbox"
                checked={Boolean(config.video_subtitle_ask_again ?? true)}
                onChange={(e) => setValue("video_subtitle_ask_again", e.target.checked)}
                className="h-3.5 w-3.5 accent-[var(--accent)]"
              />
              Ask how to translate videos when a run starts
            </label>
          </div>
        )}

        {formOpen && (
          <form onSubmit={(e) => void handleSave(e)} className="mb-3 space-y-2.5 rounded-[8px] border border-hairline bg-card p-3.5">
            <div className="text-[12px] font-semibold text-fg">
              {editingIndex !== null ? `Edit Key #${editingIndex + 1}` : `Add Key to ${pool.title}`}
            </div>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <label className="space-y-1">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Provider</span>
                <SelectDropdown
                  label="Provider"
                  value={provider}
                  onChange={setProvider}
                  className="w-full"
                  options={[
                    { value: AUTO_PROVIDER, label: AUTO_PROVIDER_LABEL },
                    ...providers.map((p) => ({ value: p.id, label: `${p.name} (${p.id})` })),
                    { value: "custom", label: "Custom OpenAI-Compatible Endpoint…" },
                  ]}
                />
              </label>

              <label className="space-y-1">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Key Label</span>
                <input
                  placeholder={`e.g. ${selectedProvider?.name ?? (provider === "custom" ? "Custom" : "My")} Key #1`}
                  value={name}
                  onMouseDown={(e) => e.stopPropagation()}
                  onChange={(e) => setName(e.target.value)}
                  className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 text-[12.5px] text-fg outline-none focus:border-accent"
                />
              </label>

              <label className="space-y-1">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">
                  API Key {editingIndex !== null ? "(leave blank to keep)" : isKeylessProvider ? "(optional for local/OAuth)" : ""}
                </span>
                <input
                  placeholder={editingIndex !== null ? "•••••••• (unchanged)" : isKeylessProvider ? "Not required for this provider" : "Paste API key…"}
                  type="password"
                  value={apiKey}
                  onMouseDown={(e) => e.stopPropagation()}
                  onChange={(e) => setApiKey(e.target.value)}
                  className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 font-mono text-[12.5px] text-fg outline-none focus:border-accent"
                />
              </label>

              <div className="space-y-1">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Model</span>
                <ModelOverrideCombobox
                  value={model}
                  onChange={setModel}
                  placeholder={selectedProvider?.default_models?.[0] ? `e.g. ${selectedProvider.default_models[0]}` : "Model ID"}
                  suggestions={modelItems
                    .filter((m) => provider === AUTO_PROVIDER || provider === "custom" || m.provider === provider)
                    .map((m) => m.id)}
                />
              </div>
            </div>

            {provider === "custom" && (
              <label className="block space-y-1">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Custom Endpoint Base URL</span>
                <input
                  placeholder="https://your-proxy.example.com/v1"
                  value={endpoint}
                  onMouseDown={(e) => e.stopPropagation()}
                  onChange={(e) => setEndpoint(e.target.value)}
                  className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 font-mono text-[12.5px] text-fg outline-none focus:border-accent"
                />
              </label>
            )}

            <div className="rounded-[7px] border border-hairline bg-field/40">
              <button
                type="button"
                onClick={() => setAdvancedOpen((v) => !v)}
                className="flex w-full items-center justify-between px-3 py-2 text-[11.5px] font-semibold text-muted hover:text-fg"
              >
                <span className="flex items-center gap-1.5">
                  {advancedOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  Advanced Per-Key Overrides (Temperature, Reasoning, Pacing &amp; Endpoint)
                </span>
                {!advancedOpen && (temperature || reasoningEffort || thinkingBudget || maxOutputTokens || cooldownSecs || apiCallDelayMs || (provider !== "custom" && useCustomEndpoint)) && (
                  <span className="rounded-full bg-accent-soft px-2 py-0.5 text-[10px] font-medium text-accent">
                    Configured
                  </span>
                )}
              </button>
              {advancedOpen && (
                <div className="space-y-2.5 border-t border-hairline p-3">
                  <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                    <div className="grid grid-cols-2 gap-2">
                      <label className="space-y-1">
                        <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Temperature</span>
                        <input
                          type="number"
                          step="0.05"
                          min="0"
                          max="2"
                          placeholder="Inherit"
                          value={temperature}
                          onMouseDown={(e) => e.stopPropagation()}
                          onChange={(e) => setTemperature(e.target.value)}
                          className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 font-mono text-[12px] text-fg outline-none focus:border-accent"
                        />
                      </label>

                      <label className="space-y-1">
                        <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Max Output Tok</span>
                        <input
                          type="number"
                          min="0"
                          step="1024"
                          placeholder="Inherit"
                          value={maxOutputTokens}
                          onMouseDown={(e) => e.stopPropagation()}
                          onChange={(e) => setMaxOutputTokens(e.target.value)}
                          className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 font-mono text-[12px] text-fg outline-none focus:border-accent"
                        />
                      </label>
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      <label className="space-y-1">
                        <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Reasoning Effort</span>
                        <SelectDropdown
                          label="Reasoning Effort"
                          value={reasoningEffort}
                          onChange={setReasoningEffort}
                          className="w-full"
                          options={[
                            { value: "", label: "Inherit global" },
                            { value: "none", label: "Off / None" },
                            { value: "minimal", label: "Minimal" },
                            { value: "low", label: "Low" },
                            { value: "medium", label: "Medium" },
                            { value: "high", label: "High" },
                            { value: "xhigh", label: "Extra High" },
                            { value: "max", label: "Max" },
                          ]}
                        />
                      </label>

                      <label className="space-y-1">
                        <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Thinking Budget</span>
                        <input
                          type="number"
                          min="0"
                          step="1024"
                          placeholder="Auto / inherit"
                          value={thinkingBudget}
                          onMouseDown={(e) => e.stopPropagation()}
                          onChange={(e) => setThinkingBudget(e.target.value)}
                          className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 font-mono text-[12px] text-fg outline-none focus:border-accent"
                        />
                      </label>
                    </div>

                    <label className="space-y-1">
                      <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Cooldown on 429 (sec)</span>
                      <input
                        type="number"
                        min="1"
                        placeholder="Default (60s)"
                        value={cooldownSecs}
                        onMouseDown={(e) => e.stopPropagation()}
                        onChange={(e) => setCooldownSecs(e.target.value)}
                        className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 font-mono text-[12px] text-fg outline-none focus:border-accent"
                      />
                    </label>

                    <label className="space-y-1">
                      <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Per-Key Call Delay (ms)</span>
                      <input
                        type="number"
                        min="0"
                        step="250"
                        placeholder="Inherit global"
                        value={apiCallDelayMs}
                        onMouseDown={(e) => e.stopPropagation()}
                        onChange={(e) => setApiCallDelayMs(e.target.value)}
                        className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 font-mono text-[12px] text-fg outline-none focus:border-accent"
                      />
                    </label>
                  </div>

                  {provider !== "custom" && (
                    useCustomEndpoint ? (
                      <label className="block space-y-1">
                        <span className="text-[11px] font-semibold uppercase tracking-wide text-muted">Custom Endpoint Base URL</span>
                        <input
                          placeholder="https://your-proxy.example.com/v1"
                          value={endpoint}
                          onMouseDown={(e) => e.stopPropagation()}
                          onChange={(e) => setEndpoint(e.target.value)}
                          className="h-8.5 w-full rounded-[6px] border border-hairline bg-field px-2.5 font-mono text-[12.5px] text-fg outline-none focus:border-accent"
                        />
                      </label>
                    ) : (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-[6px] bg-field/70 px-2.5 py-1.5 text-[11.5px] text-muted">
                        <span className="truncate font-mono">
                          Endpoint: <strong className="text-fg">{selectedProvider?.base_url || "Default"}</strong>
                        </span>
                        <button
                          type="button"
                          onClick={() => setUseCustomEndpoint(true)}
                          className="shrink-0 font-medium text-accent hover:underline"
                        >
                          Use custom endpoint…
                        </button>
                      </div>
                    )
                  )}
                </div>
              )}
            </div>

            <div className="flex justify-end gap-2 pt-1">
              <button type="button" onClick={resetForm} className="rounded-[6px] px-3 py-1 text-[12px] text-muted hover:text-fg">
                Cancel
              </button>
              <button
                type="submit"
                disabled={
                  (editingIndex === null && !isKeylessProvider && !apiKey.trim()) ||
                  (provider === "custom" && !endpoint.trim())
                }
                className="rounded-[6px] bg-ok px-3 py-1 text-[12px] font-semibold text-white disabled:opacity-40"
              >
                {editingIndex !== null ? "Update Key" : "Save Key"}
              </button>
            </div>
          </form>
        )}

        {pool.entries.length === 0 ? (
          <div className="rounded-[8px] border border-dashed border-hairline py-6 text-center text-[12.5px] text-muted">
            No keys in {pool.title} yet. Click <strong>Add Key</strong> to configure rotation.
          </div>
        ) : (
          <>
          <div
            ref={bindKeyList}
            data-testid="key-list"
            tabIndex={-1}
            title="Ctrl+wheel or Ctrl +/- to zoom the key lists"
            onKeyDown={(e) => {
              if (!(e.ctrlKey || e.metaKey)) return;
              if (e.key === "+" || e.key === "=") { e.preventDefault(); zoomListRef.current(1); }
              else if (e.key === "-") { e.preventDefault(); zoomListRef.current(-1); }
            }}
            style={{
              ["--gui-font-scale" as string]: String(readFontScale(config) * treeFontRatio(config)),
              ...(listHeight !== undefined ? { height: listHeight, overflowY: "auto" } : {}),
            }}
            className={`divide-y divide-[var(--hairline)] rounded-[8px] border border-hairline bg-card outline-none ${
              listHeight !== undefined ? "" : "overflow-hidden"
            }`}
          >
            {pool.entries.map((entry, idx) => {
              const rowKey = entry.uid || `${pool.id}-${entry.name}-${entry.provider || ""}-${entry.api_key_masked}-${idx}`;
              const moveKey = (delta: number) => {
                if (!api) return;
                const target = idx + delta;
                if (target < 0 || target >= pool.entries.length) return;
                if (editingIndex !== null) setEditingIndex(null);
                void runPoolMutation(() => api.reorderPoolKey(pool.id, idx, target));
              };
              return (
                <div
                  key={rowKey}
                  className={`flex flex-wrap items-center justify-between gap-3 px-3.5 py-2.5 text-[12.5px] transition-opacity ${
                    entry.enabled ? "" : "bg-field/40 opacity-75"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-[11px] text-muted">#{idx + 1}</span>
                      <span className={`font-medium ${entry.enabled ? "text-fg" : "text-muted line-through decoration-muted/50"}`}>
                        {entry.name}
                      </span>
                      {!entry.enabled && (
                        <span className="rounded bg-warn/15 px-1.5 py-0.5 text-[10px] font-semibold text-warn">
                          Disabled
                        </span>
                      )}
                      <span className="rounded bg-accent-soft px-1.5 py-0.5 text-[10.5px] font-semibold text-accent">
                        {providerLabel(entry.provider)}
                      </span>
                      <span className="font-mono text-[11.5px] text-muted">
                        {entry.api_key_masked || (isKeylessProviderId(entry.provider || "") ? "Keyless" : "No key")}
                      </span>
                      {entry.last_test_ok != null && (
                        <span
                          title={entry.last_test_message || undefined}
                          className={`inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                            entry.last_test_ok ? "bg-ok/15 text-ok" : "bg-danger/15 text-danger"
                          }`}
                        >
                          {entry.last_test_ok ? <CheckCircle2 size={10} /> : <XCircle size={10} />}
                          {entry.last_test_ok ? "Verified" : "Failed"}
                        </span>
                      )}
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11.5px] text-muted">
                      <span>{entry.model || "Uses active model"}</span>
                      {entry.temperature != null && <span>· temp {entry.temperature}</span>}
                      {entry.reasoning_effort && <span>· effort: {entry.reasoning_effort}</span>}
                      {entry.thinking_budget != null && <span>· budget: {entry.thinking_budget} tok</span>}
                      {entry.max_output_tokens != null && <span>· max {entry.max_output_tokens} tok</span>}
                      {entry.cooldown_secs != null && entry.cooldown_secs !== 60 && <span>· cd {entry.cooldown_secs}s</span>}
                      {entry.api_call_delay_ms != null && entry.api_call_delay_ms > 0 && <span>· delay {entry.api_call_delay_ms}ms</span>}
                      {entry.custom_endpoint && <span className="truncate">· {entry.custom_endpoint}</span>}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      aria-label={`Move ${entry.name} up`}
                      disabled={idx === 0 || mutating}
                      onClick={() => moveKey(-1)}
                      className="rounded p-1 text-muted hover:bg-card-hover hover:text-fg disabled:opacity-30"
                    >
                      <ArrowUp size={13} />
                    </button>
                    <button
                      type="button"
                      aria-label={`Move ${entry.name} down`}
                      disabled={idx === pool.entries.length - 1 || mutating}
                      onClick={() => moveKey(1)}
                      className="rounded p-1 text-muted hover:bg-card-hover hover:text-fg disabled:opacity-30"
                    >
                      <ArrowDown size={13} />
                    </button>
                    <button
                      type="button"
                      aria-label={`Edit ${entry.name}`}
                      disabled={mutating}
                      onClick={() => openEditForm({ ...entry, index: idx })}
                      className="rounded p-1 text-muted hover:bg-card-hover hover:text-fg disabled:opacity-30"
                    >
                      <Pencil size={13} />
                    </button>
                    {!UNTESTABLE_POOLS.has(pool.id) && (
                      <button
                        type="button"
                        disabled={testing !== null || mutating}
                        onClick={() => void runTest(pool.id, idx)}
                        className="rounded-[6px] border border-hairline bg-field px-2 py-1 text-[11.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
                      >
                        {testing === `${pool.id}:${idx}` ? "…" : "Test"}
                      </button>
                    )}
                    <Toggle
                      checked={entry.enabled}
                      disabled={mutating}
                      label={`Enable ${entry.name}`}
                      onChange={(v) => api && void runPoolMutation(() => api.updatePoolKey(pool.id, idx, { enabled: v }))}
                    />
                    <button
                      type="button"
                      aria-label={`Delete ${entry.name}`}
                      disabled={mutating}
                      onClick={() => {
                        if (!api) return;
                        if (editingIndex === idx) resetForm();
                        void runPoolMutation(() => api.deletePoolKey(pool.id, idx));
                      }}
                      className="rounded p-1 text-muted hover:bg-danger/15 hover:text-danger disabled:opacity-30"
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
          <div
            role="separator"
            aria-orientation="horizontal"
            aria-label={`Resize ${listTreeId} API-key list height`}
            title={"Drag up or down to resize this API-key list\nDouble-click to reset its default height"}
            onPointerDown={(e) => {
              if (e.button !== 0 || !listElRef.current) return;
              e.preventDefault();
              const startY = e.clientY;
              const startHeight = listElRef.current.getBoundingClientRect().height;
              const handle = e.currentTarget;
              handle.setPointerCapture?.(e.pointerId);
              let latest = boundedTreeHeight(startHeight);
              const move = (ev: PointerEvent) => {
                latest = boundedTreeHeight(startHeight + ev.clientY - startY);
                setDragHeight(latest);
              };
              const up = () => {
                handle.removeEventListener("pointermove", move);
                handle.removeEventListener("pointerup", up);
                handle.removeEventListener("pointercancel", up);
                setValue(TREE_HEIGHTS_KEY, withTreeHeight(config, listTreeId, latest));
                setDragHeight(null);
              };
              handle.addEventListener("pointermove", move);
              handle.addEventListener("pointerup", up);
              handle.addEventListener("pointercancel", up);
            }}
            onDoubleClick={() => setValue(TREE_HEIGHTS_KEY, withTreeHeight(config, listTreeId, null))}
            className="mx-9 mt-1 h-[7px] cursor-row-resize rounded-[2px] border border-hairline bg-field hover:border-accent hover:bg-accent-soft"
          />
          </>
        )}
      </div>
    </div>
  );
}
