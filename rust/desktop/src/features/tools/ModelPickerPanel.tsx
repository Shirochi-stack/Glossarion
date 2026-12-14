import { useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { AlertTriangle, Check, Eye, EyeOff, KeyRound, Plus, RefreshCw, Search, Sparkles } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { configModel } from "../../lib/defaults";

export function ModelPickerPanel({ compact = false, fitParent = false, onPicked, onOpenKeys }: {
  compact?: boolean;
  /** Fill a fixed-height parent (the Model dialog): the provider chips and the model list share the free
   *  height and scroll on their own; the header and the manual model ID row stay visible. */
  fitParent?: boolean;
  onPicked?: () => void;
  onOpenKeys?: () => void;
}) {
  const { config, setValue } = useSettings();
  const {
    modelItems, providers, routeReadiness, polledTotal, lastPollTs, cacheTtlSecs, pollingModels, pollSummary,
    pollModels, addCustomModel, refreshModels,
  } = useWorkspace(
    useShallow((s) => ({
      modelItems: s.modelItems,
      providers: s.providers,
      routeReadiness: s.routeReadiness,
      polledTotal: s.polledTotal,
      lastPollTs: s.lastPollTs,
      cacheTtlSecs: s.cacheTtlSecs,
      pollingModels: s.pollingModels,
      pollSummary: s.pollSummary,
      pollModels: s.pollModels,
      addCustomModel: s.addCustomModel,
      refreshModels: s.refreshModels,
    })),
  );

  const cacheAgeLabel = useMemo(() => {
    if (!lastPollTs || polledTotal <= 0) return "";
    const ageSecs = Math.max(0, Math.round(Date.now() / 1000 - lastPollTs));
    const hrs = Math.floor(ageSecs / 3600);
    const mins = Math.floor((ageSecs % 3600) / 60);
    const ttlHrs = cacheTtlSecs > 0 ? Math.round(cacheTtlSecs / 3600) : 0;
    const ago = hrs > 0 ? `${hrs}h ${mins}m ago` : mins > 0 ? `${mins}m ago` : "just now";
    return ttlHrs > 0 ? `Cached ${ago} · ${ttlHrs}h TTL` : `Cached ${ago}`;
  }, [lastPollTs, polledTotal, cacheTtlSecs]);

  const [query, setQuery] = useState("");
  const [providerFilter, setProviderFilter] = useState<string>("all");
  const [inlineKey, setInlineKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [polledOnly, setPolledOnly] = useState(false);
  const [customDraft, setCustomDraft] = useState("");
  const listRef = useRef<HTMLDivElement>(null);

  const activeModel = configModel(config);
  const activeProvider = routeReadiness?.provider ?? "";

  const sortedProviders = useMemo(() => {
    return [...providers].sort((a, b) => {
      if (a.id === activeProvider) return -1;
      if (b.id === activeProvider) return 1;
      return b.polled - a.polled || b.total - a.total || a.label.localeCompare(b.label);
    });
  }, [providers, activeProvider]);

  const selectedProviderObj = useMemo(
    () => providers.find((p) => p.id === providerFilter) ?? null,
    [providers, providerFilter],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return modelItems.filter((m) => {
      if (polledOnly && !m.polled) return false;
      if (providerFilter !== "all" && m.provider !== providerFilter) return false;
      if (q && !m.id.toLowerCase().includes(q) && !m.provider.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [modelItems, query, providerFilter, polledOnly]);

  const virtualizer = useVirtualizer({
    count: filtered.length,
    getScrollElement: () => listRef.current,
    estimateSize: () => 36,
    overscan: 14,
  });

  const pickModel = (id: string) => {
    setValue("model", id);
    setTimeout(() => void refreshModels(), 350);
    onPicked?.();
  };

  const handlePollSelected = async () => {
    const target = providerFilter === "all" ? undefined : providerFilter;
    await pollModels(target, inlineKey.trim() || undefined);
    if (inlineKey.trim()) setInlineKey("");
  };

  const handleAddCustom = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!customDraft.trim()) return;
    await addCustomModel(customDraft.trim());
    setValue("model", customDraft.trim());
    setCustomDraft("");
    onPicked?.();
  };

  return (
    <div className={fitParent ? "flex min-h-0 flex-1 flex-col gap-3" : "space-y-4"} data-testid="model-picker">
      {/* Header */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex flex-wrap items-center gap-2 text-[14px] font-semibold text-fg">
            <span>Provider, API Key & Model Setup</span>
            <span className="rounded-full bg-[var(--hairline)] px-2 py-0.5 text-[11px] font-medium text-muted tabular-nums">
              {modelItems.length.toLocaleString()} models · {polledTotal.toLocaleString()} live
            </span>
            {cacheAgeLabel && (
              <span className="rounded-full bg-ok/12 px-2 py-0.5 text-[11px] font-medium text-ok tabular-nums">
                {cacheAgeLabel}
              </span>
            )}
          </div>
          {pollSummary && (
            <div className="mt-0.5 text-[12px] text-accent">{pollSummary}</div>
          )}
        </div>
        <button
          type="button"
          disabled={pollingModels}
          onClick={() => void pollModels()}
          className="flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-3 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-50"
        >
          <RefreshCw size={12} className={pollingModels ? "animate-spin" : ""} />
          {pollingModels ? "Polling…" : "Poll All Configured"}
        </button>
      </div>

      <div
        className={fitParent ? "flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto" : "space-y-4"}
        data-testid="model-picker-body"
      >
        {/* Step 1: Select Provider */}
        <div className={fitParent ? "flex min-h-0 shrink flex-col gap-1.5" : "space-y-1.5"}>
          <div className="text-[11.5px] font-semibold uppercase tracking-wide text-muted">
            1. Select Provider
          </div>
          <div
            className={`flex flex-wrap gap-1.5 ${fitParent ? "max-h-[24vh] min-h-[34px] overflow-y-auto" : ""}`}
            data-testid="provider-chips"
          >
            <button
              type="button"
              onClick={() => setProviderFilter("all")}
              className={`rounded-[7px] px-2.5 py-1.5 text-[12px] font-medium transition-colors ${
                providerFilter === "all" ? "bg-accent text-white" : "border border-hairline bg-field text-fg/80 hover:text-fg"
              }`}
            >
              All ({modelItems.length})
            </button>
            {sortedProviders.map((p) => {
              const active = providerFilter === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  title={p.status ? `${p.label}: ${p.status}` : p.label}
                  onClick={() => setProviderFilter(p.id)}
                  className={`inline-flex items-center gap-1.5 rounded-[7px] px-2.5 py-1.5 text-[12px] font-medium transition-colors ${
                    active ? "bg-accent text-white" : "border border-hairline bg-field text-fg/80 hover:text-fg"
                  }`}
                >
                  <span>{p.label}</span>
                  {p.total > 0 && <span className="opacity-70 tabular-nums">{p.total}</span>}
                  {p.polled > 0 && <span className="h-1.5 w-1.5 rounded-full bg-ok" title={`${p.polled} live`} />}
                </button>
              );
            })}
          </div>
        </div>

        {/* Step 2: Enter Key & Poll Models */}
        {providerFilter !== "all" && (() => {
          const needsKey = selectedProviderObj?.requires_api_key ?? (providerFilter !== "ollama");
          return (
            <div className="shrink-0 rounded-[9px] border border-hairline bg-canvas p-3">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="text-[11.5px] font-semibold uppercase tracking-wide text-muted">
                  2. {selectedProviderObj?.label ?? providerFilter} {needsKey ? "API Key & Live Poll" : "Connection & Live Poll"}
                </span>
                {selectedProviderObj?.status && (
                  <span className="rounded-full bg-[var(--hairline)] px-2 py-0.5 text-[11px] font-medium text-muted">
                    {selectedProviderObj.status}
                  </span>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-2 sm:flex-nowrap">
                {needsKey ? (
                  <div className="relative flex-1">
                    <KeyRound size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" />
                    <input
                      type={showKey ? "text" : "password"}
                      spellCheck={false}
                      autoComplete="off"
                      value={inlineKey}
                      onMouseDown={(e) => e.stopPropagation()}
                      onChange={(e) => setInlineKey(e.target.value)}
                      onKeyDown={(e) => e.key === "Enter" && void handlePollSelected()}
                      placeholder={`Paste ${selectedProviderObj?.label ?? providerFilter} API key (optional if already saved)…`}
                      className="h-8.5 w-full rounded-[7px] border border-hairline bg-field pl-8.5 pr-9 font-mono text-[12px] text-fg outline-none focus:border-accent"
                    />
                    <button
                      type="button"
                      onClick={() => setShowKey((v) => !v)}
                      className="absolute right-2.5 top-1/2 -translate-y-1/2 text-muted hover:text-fg"
                    >
                      {showKey ? <EyeOff size={13} /> : <Eye size={13} />}
                    </button>
                  </div>
                ) : (
                  <div className="flex-1 text-[12px] text-muted">
                    No API key required — manage sign-in or connection in Settings → Providers &amp; Remote.
                  </div>
                )}
                <button
                  type="button"
                  disabled={pollingModels}
                  onClick={() => void handlePollSelected()}
                  className="inline-flex h-8.5 shrink-0 items-center gap-1.5 rounded-[7px] bg-accent px-3.5 text-[12px] font-semibold text-white hover:opacity-95 disabled:opacity-50"
                >
                  <RefreshCw size={12} className={pollingModels ? "animate-spin" : ""} />
                  {needsKey && inlineKey.trim() ? "Save Key & Poll Models" : `Poll ${selectedProviderObj?.label ?? providerFilter}`}
                </button>
              </div>
            </div>
          );
        })()}

        {/* Route Readiness Banner */}
        {!activeModel ? (
          <div className="flex shrink-0 items-center justify-between gap-3 rounded-[8px] border border-hairline bg-canvas px-3.5 py-2 text-[12px] text-muted">
            <span>
              No model selected yet — pick a provider above, add its API key, then poll or enter a model ID below.
            </span>
          </div>
        ) : routeReadiness && routeReadiness.needs_api_key && !routeReadiness.has_key ? (
          <div className="flex shrink-0 items-center justify-between gap-3 rounded-[8px] border border-warn/35 bg-warn/10 px-3.5 py-2 text-[12px]">
            <span className="flex items-center gap-2 text-fg">
              <AlertTriangle size={14} className="shrink-0 text-warn" />
              <span>
                <strong>{activeModel}</strong> ({routeReadiness.provider}) needs an API key before running.
              </span>
            </span>
            {onOpenKeys && (
              <button
                type="button"
                onClick={onOpenKeys}
                className="shrink-0 rounded-[6px] bg-warn/20 px-2.5 py-1 font-medium text-fg hover:bg-warn/30"
              >
                Key Pools →
              </button>
            )}
          </div>
        ) : null}

        {/* Step 3: Pick Model or Enter Custom ID */}
        <div className={fitParent ? "flex min-h-[200px] flex-1 flex-col gap-2" : "space-y-2"}>
          <div className="text-[11.5px] font-semibold uppercase tracking-wide text-muted">
            {providerFilter !== "all" ? "3. Choose Model or Enter Manually" : "2. Choose Model or Enter Manually"}
          </div>

          <div className="flex shrink-0 items-center gap-2">
            <div className="relative flex-1">
              <Search size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted" />
              <input
                autoFocus={compact}
                aria-label="Search models"
                placeholder="Search models (e.g. deepseek, claude, gemini, gpt-4o)…"
                value={query}
                onMouseDown={(e) => e.stopPropagation()}
                onChange={(e) => setQuery(e.target.value)}
                className="h-8.5 w-full rounded-[8px] border border-hairline bg-field pl-8.5 pr-3 text-[12.5px] text-fg outline-none focus:border-accent"
              />
            </div>
            <button
              type="button"
              onClick={() => setPolledOnly(!polledOnly)}
              className={`flex h-8.5 shrink-0 items-center gap-1.5 rounded-[8px] border px-3 text-[12px] font-medium transition-colors ${
                polledOnly
                  ? "border-ok/40 bg-ok/15 text-ok"
                  : "border-hairline bg-field text-muted hover:text-fg"
              }`}
            >
              <Sparkles size={12} /> Polled only
            </button>
          </div>

          <div
            ref={listRef}
            data-testid="model-list"
            className={`overflow-y-auto rounded-[9px] border border-hairline bg-field/60 ${
              fitParent ? "min-h-[160px] flex-1" : "h-[240px]"
            }`}
          >
            {filtered.length === 0 ? (
              <div className="flex h-full items-center justify-center px-4 text-center text-[12.5px] text-muted">
                No models match. Select a provider above and click Poll, or enter a custom model ID below.
              </div>
            ) : (
              <div style={{ height: virtualizer.getTotalSize(), position: "relative" }}>
                {virtualizer.getVirtualItems().map((vi) => {
                  const m = filtered[vi.index];
                  const selected = m.id === activeModel;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => pickModel(m.id)}
                      style={{
                        position: "absolute",
                        top: 0,
                        left: 0,
                        width: "100%",
                        height: vi.size,
                        transform: `translateY(${vi.start}px)`,
                      }}
                      className={`flex items-center justify-between gap-2 px-3 text-left text-[12.5px] transition-colors ${
                        selected ? "bg-accent-soft font-medium text-fg" : "text-fg/85 hover:bg-card-hover"
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-2 truncate font-mono text-[12px]">
                        {selected ? <Check size={13} className="shrink-0 text-accent" /> : <span className="w-[13px] shrink-0" />}
                        <span className="truncate">{m.id}</span>
                        {m.polled && (
                          <span className="shrink-0 rounded bg-ok/15 px-1.5 py-0.2 text-[10px] font-sans font-medium text-ok">
                            live
                          </span>
                        )}
                      </span>
                      <span className="shrink-0 text-[11px] text-muted">{m.provider}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Manual custom model ID: outside the scrolling part, always visible */}
      <form onSubmit={(e) => void handleAddCustom(e)} className="flex shrink-0 items-center gap-2" data-testid="manual-model-row">
        <input
          aria-label="Custom model ID"
          placeholder="Manual model ID (e.g. lr/deepseek-v3.2:free, or/anthropic/claude-sonnet-4)…"
          value={customDraft}
          onMouseDown={(e) => e.stopPropagation()}
          onChange={(e) => setCustomDraft(e.target.value)}
          className="h-8.5 flex-1 rounded-[8px] border border-hairline bg-field px-3 font-mono text-[12px] text-fg outline-none focus:border-accent"
        />
        <button
          type="submit"
          disabled={!customDraft.trim()}
          className="inline-flex h-8.5 items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-3 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
        >
          <Plus size={13} /> Use Model
        </button>
      </form>
    </div>
  );
}
