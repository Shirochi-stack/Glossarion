import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { Archive, BookCopy, FolderOpen, Globe2, Lock, RefreshCw, RotateCcw, Save, X } from "lucide-react";
import { ConfirmModal, SelectDropdown, Toggle } from "../../components/controls";
import { HelpText } from "../../components/HelpTip";
import { Modal } from "../../components/Modal";
import {
  ApiError,
  type Api,
  type GlossaryBackupsView,
  type GlossaryData,
  type GlossaryMappingPreview,
  type ParallelEpubLoad,
  type ParallelEpubSettings,
  type UnifiedGlossaryStatus,
} from "../../lib/api";
import { pickGlossaryFile, pickPaths } from "../../lib/platform";
import { SHORT_HINTS } from "../../lib/shortDescriptions";
import { useSettings } from "../../state/settings";
import {
  effectiveToggle,
  formatBytes,
  glossaryModeLocks,
  mappingStatus,
  offsetMapping,
  selectedMapping,
  unpairedWarningText,
  validatePair,
} from "./glossaryFiles";

type Tab = "files" | "backups" | "unified" | "parallel";

/** PySide6's unified glossary source languages (`_UNIFIED_SOURCE_LANGUAGE_OPTIONS`), saved lower-cased. */
const UNIFIED_LANGUAGES = [
  "Auto", "Korean", "Japanese", "Chinese", "English", "Spanish", "French", "German", "Italian",
  "Portuguese", "Russian", "Arabic", "Hindi", "Turkish", "Hebrew", "Thai", "Other",
];

const btn =
  "inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-field px-2.5 py-1.5 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40";
const primaryBtn =
  "inline-flex items-center gap-1.5 rounded-[7px] bg-accent px-3 py-1.5 text-[12px] font-semibold text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40";
const inputCls = "rounded-[7px] border border-hairline bg-field px-2 py-1 text-[12.5px] text-fg";

/** `hint`: the description (`short`: its short version when it is long); `status`: what is set now, always shown. */
function Row({ label, hint, short, status, children, locked }: { label: string; hint?: string; short?: string; status?: string; children: ReactNode; locked?: string }) {
  return (
    <div className="flex items-center justify-between gap-4 border-b border-hairline py-1.5 last:border-b-0">
      <div className="min-w-0">
        <HelpText label={label} full={hint} short={short} line={locked || status} labelClass="text-[12.5px] font-medium text-fg" lineClass="[overflow-wrap:anywhere]">
          {locked && <Lock size={11} className="shrink-0 text-muted" aria-label="Locked" />}
        </HelpText>
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}

function asMap(v: unknown): Record<string, string> {
  if (v && typeof v === "object" && !Array.isArray(v)) return v as Record<string, string>;
  return {};
}

export function GlossaryFilesModal({
  api,
  bookRef,
  bookSource,
  onClose,
  onGlossaryChanged,
}: {
  api: Api;
  bookRef?: string;
  bookSource?: string;
  onClose: () => void;
  onGlossaryChanged?: (glossary: GlossaryData | null) => void;
}) {
  const { config, setValue } = useSettings();
  const [tab, setTab] = useState<Tab>("files");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const mode = String(config.auto_glossary_mode ?? "");
  const locks = glossaryModeLocks(mode);
  const lockText = (value?: boolean) =>
    `Glossary mode '${mode || "—"}' turns this ${value ? "on" : "off"}.`;

  // ── Files & Auto-Mapping ──────────────────────────────────────────────────────────────────────
  const [mapping, setMapping] = useState<GlossaryMappingPreview | null>(null);
  const refreshMapping = useCallback(async () => {
    try {
      setMapping(await api.glossaryMapping(bookRef));
    } catch (e) {
      setError(String((e as Error).message ?? e));
    }
  }, [api, bookRef]);
  useEffect(() => {
    if (tab === "files") void refreshMapping();
  }, [tab, refreshMapping, config.manual_glossary_map, config.manual_glossary_path, config.auto_glossary_mode]);

  const glossaryMap = asMap(config.manual_glossary_map);
  const mappedFile = bookSource ? glossaryMap[bookSource] : undefined;

  const loadForBook = async () => {
    const path = await pickGlossaryFile();
    if (!path || !bookRef) return;
    try {
      await api.attachBookGlossary(bookRef, path);
      // The server saved manual_glossary_map[source] = path; keep the local copy in step.
      if (bookSource) setValue("manual_glossary_map", { ...glossaryMap, [bookSource]: path });
      setNotice(`📑 Loaded glossary for this book: ${path}`);
      onGlossaryChanged?.(null);
    } catch (e) {
      setError(String((e as Error).message ?? e));
    }
  };

  // ── Backups ───────────────────────────────────────────────────────────────────────────────────
  const [backups, setBackups] = useState<GlossaryBackupsView | null>(null);
  const [restorePath, setRestorePath] = useState<string | null>(null);
  const refreshBackups = useCallback(async () => {
    try {
      setBackups(await api.glossaryBackups(bookRef));
    } catch (e) {
      setError(String((e as Error).message ?? e));
    }
  }, [api, bookRef]);
  useEffect(() => {
    if (tab === "backups") void refreshBackups();
  }, [tab, refreshBackups]);

  // ── Unified ───────────────────────────────────────────────────────────────────────────────────
  const [unified, setUnified] = useState<UnifiedGlossaryStatus | null>(null);
  const [rebuilding, setRebuilding] = useState(false);
  useEffect(() => {
    if (tab !== "unified") return;
    api.unifiedGlossary().then(setUnified).catch((e) => setError(String(e?.message ?? e)));
  }, [tab, api, config.unified_glossary_source_language, config.unified_glossary_combine_all_languages]);

  // ── Parallel EPUB ─────────────────────────────────────────────────────────────────────────────
  const [pSettings, setPSettings] = useState<ParallelEpubSettings | null>(null);
  const [rawPath, setRawPath] = useState("");
  const [trPath, setTrPath] = useState("");
  const [loaded, setLoaded] = useState<ParallelEpubLoad | null>(null);
  const [loading, setLoading] = useState(false);
  const [rows, setRows] = useState<number[]>([]);
  const [matchText, setMatchText] = useState<string[]>([]);
  const [offset, setOffset] = useState(0);
  const [profiles, setProfiles] = useState<Record<string, string>>({});
  const [profile, setProfile] = useState("");
  const [systemPrompt, setSystemPrompt] = useState("");
  const [wrapper, setWrapper] = useState("");
  const [confirmUnpaired, setConfirmUnpaired] = useState(false);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    if (tab !== "parallel" || pSettings) return;
    api
      .parallelEpubSettings()
      .then((s) => {
        setPSettings(s);
        setProfiles(s.profiles);
        setProfile(s.active_profile);
        setSystemPrompt(s.profiles[s.active_profile] ?? s.default_system_prompt);
        setWrapper(s.wrapper_prompt);
        setRawPath(s.last_raw_epub);
        setTrPath(s.last_translated_epub);
      })
      .catch((e) => setError(String(e?.message ?? e)));
  }, [tab, api, pSettings]);

  const pickEpub = async (set: (p: string) => void) => {
    const [p] = await pickPaths({ filters: [{ name: "EPUB", extensions: ["epub"] }] });
    if (p) set(p);
  };

  const loadPair = async () => {
    if (!rawPath || !trPath) return;
    setLoading(true);
    setError("");
    try {
      const res = await api.loadParallelEpub(rawPath, trPath);
      setLoaded(res);
      setOffset(0);
      if (res.saved && res.saved.pairs.length) {
        const r = res.raw.map(() => -1);
        const m = res.raw.map(() => "Saved — Unmapped");
        for (const [ri, ti] of res.saved.pairs) {
          r[ri] = ti;
          m[ri] = "Saved Mapping";
        }
        setRows(r);
        setMatchText(m);
        if (res.saved.wrapper_prompt) setWrapper(res.saved.wrapper_prompt);
        if (res.saved.system_prompt) setSystemPrompt(res.saved.system_prompt);
        if (res.saved.profile_name && profiles[res.saved.profile_name] !== undefined) setProfile(res.saved.profile_name);
        if (res.saved.skipped) setNotice(`${res.saved.skipped} saved mapping(s) no longer exist and were skipped.`);
      } else {
        setRows(res.auto_mapping.map((a) => (a.translated_index === null ? -1 : a.translated_index)));
        setMatchText(res.auto_mapping.map((a) => a.strategy));
      }
    } catch (e) {
      setError(String((e as Error).message ?? e));
    } finally {
      setLoading(false);
    }
  };

  const applyOffset = (next: number) => {
    if (!loaded) return;
    const shifted = offsetMapping(loaded.auto_mapping, next, loaded.translated.map((d) => d.special));
    setOffset(next);
    setRows(shifted.map(([t]) => t));
    setMatchText(shifted.map(([, s]) => s));
  };

  const pairMapping = useMemo(() => selectedMapping(rows), [rows]);
  const status = loaded
    ? mappingStatus(pairMapping, offset, loaded.auto_mapping, loaded.raw.length, loaded.translated.length)
    : null;

  const runPair = async (confirmed: boolean) => {
    if (!loaded) return;
    const problem = validatePair({
      loading,
      rawPath,
      translatedPath: trPath,
      rawCount: loaded.raw.length,
      translatedCount: loaded.translated.length,
      wrapperPrompt: wrapper,
      systemPrompt: systemPrompt.trim(),
      mapping: pairMapping,
    });
    if (problem) {
      setError(`${problem[0]}: ${problem[1]}`);
      return;
    }
    const unmatched = loaded.raw.length - pairMapping.length + loaded.translated.length - new Set(pairMapping.map(([, t]) => t)).size;
    if (unmatched > 0 && !confirmed) {
      setConfirmUnpaired(true);
      return;
    }
    setRunning(true);
    setError("");
    const payload = {
      raw_path: rawPath,
      translated_path: trPath,
      mapping: pairMapping,
      wrapper_prompt: wrapper,
      system_prompt: systemPrompt,
      profile_name: profile,
      profiles: { ...profiles, [profile]: systemPrompt },
    };
    try {
      try {
        await api.runParallelEpub(payload);
      } catch (e) {
        // The raw EPUB's glossary is its book's glossary: add it to the Library, then run.
        if (e instanceof ApiError && e.status === 422 && e.message.startsWith("Add the raw EPUB")) {
          await api.importPaths([rawPath]);
          await api.runParallelEpub(payload);
        } else {
          throw e;
        }
      }
      setProfiles(payload.profiles);
      setNotice(`📑 Parallel EPUB glossary started: ${pairMapping.length} mapped pair(s).`);
    } catch (e) {
      setError(String((e as Error).message ?? e));
    } finally {
      setRunning(false);
    }
  };

  const tabs: Array<{ id: Tab; label: string; icon: ReactNode }> = [
    { id: "files", label: "Files & Auto-Mapping", icon: <FolderOpen size={13} /> },
    { id: "backups", label: "Backups", icon: <Archive size={13} /> },
    { id: "unified", label: "Unified Glossary", icon: <Globe2 size={13} /> },
    { id: "parallel", label: "Parallel EPUB", icon: <BookCopy size={13} /> },
  ];

  return (
    <Modal onClose={onClose} label="Glossary Files" maxWidth={980} maxHeight={860} fill>
      <header className="flex items-center justify-between gap-3 border-b border-hairline bg-card px-5 py-3">
        <h2 className="text-[15.5px] font-semibold tracking-[-0.015em] text-fg">Glossary Files</h2>
        <button type="button" aria-label="Close" onClick={onClose} className="rounded p-1 text-muted hover:text-fg">
          <X size={16} />
        </button>
      </header>
      <nav className="flex flex-wrap gap-1 border-b border-hairline bg-card px-4 py-2" role="tablist">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            onClick={() => {
              setTab(t.id);
              setNotice("");
              setError("");
            }}
            className={`inline-flex items-center gap-1.5 rounded-[7px] px-3 py-1.5 text-[12.5px] font-medium ${
              tab === t.id ? "bg-accent-soft text-accent" : "text-muted hover:text-fg"
            }`}
          >
            {t.icon}
            {t.label}
          </button>
        ))}
      </nav>
      {(notice || error) && (
        <div className={`px-5 py-2 text-[12px] ${error ? "text-danger" : "text-ok"}`}>{error || notice}</div>
      )}
      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-3">
        {tab === "files" && (
          <div>
            <Row
              label="Auto-Mapping (Auto-Fill)"
              hint="Use a glossary named after the input file from a Glossary folder."
              locked={locks.append_glossary_auto_load.locked ? lockText(locks.append_glossary_auto_load.value) : undefined}
            >
              <Toggle
                label="Auto-Mapping"
                disabled={locks.append_glossary_auto_load.locked}
                checked={effectiveToggle(locks.append_glossary_auto_load, config.append_glossary_auto_load, true)}
                onChange={(v) => setValue("append_glossary_auto_load", v)}
              />
            </Row>
            <Row
              label="Fuzzy Auto-Mapping"
              short={SHORT_HINTS.glossary_fuzzy_mapping}
              hint="When no glossary name matches exactly, take the closest one at or above the threshold."
              locked={lockText(locks.fuzzy_auto_mapping.value)}
            >
              <Toggle
                label="Fuzzy Auto-Mapping"
                disabled
                checked={effectiveToggle(locks.fuzzy_auto_mapping, config.fuzzy_auto_mapping, false)}
                onChange={(v) => setValue("fuzzy_auto_mapping", v)}
              />
            </Row>
            <Row
              label="Fuzzy match threshold"
              hint="Similarity (%) a glossary name needs for a fuzzy match."
              locked={locks.fuzzy_auto_mapping_threshold.locked ? lockText(false) : undefined}
            >
              <input
                type="number"
                min={0}
                max={100}
                aria-label="Fuzzy match threshold"
                disabled={locks.fuzzy_auto_mapping_threshold.locked}
                value={Number(config.fuzzy_auto_mapping_threshold ?? 80)}
                onChange={(e) => setValue("fuzzy_auto_mapping_threshold", Math.max(0, Math.min(100, Number(e.target.value))))}
                className={`${inputCls} w-20`}
              />
            </Row>
            <Row label="Save Glossary Backup in Output" hint="Also copy the extracted glossary into the book's Glossary_Backup/ folder.">
              <Toggle
                label="Save Glossary Backup in Output"
                checked={Boolean(config.save_glossary_in_output ?? false)}
                onChange={(v) => setValue("save_glossary_in_output", v)}
              />
            </Row>
            <Row label="Manual Glossary Path" short={SHORT_HINTS.glossary_manual_path} hint="The glossary a run uses for an input without its own glossary or auto-mapped file.">
              <div className="flex items-center gap-1.5">
                <span className="max-w-[320px] truncate text-[11.5px] text-muted" title={String(config.manual_glossary_path ?? "")}>
                  {String(config.manual_glossary_path ?? "") || "—"}
                </span>
                <button
                  type="button"
                  className={btn}
                  onClick={async () => {
                    const p = await pickGlossaryFile();
                    if (p) setValue("manual_glossary_path", p);
                  }}
                >
                  Choose…
                </button>
                <button type="button" className={btn} disabled={!config.manual_glossary_path} onClick={() => setValue("manual_glossary_path", "")}>
                  Clear
                </button>
              </div>
            </Row>
            <Row label="This book's glossary file" status={bookSource || "Select a book on the Glossary page."}>
              <div className="flex items-center gap-1.5">
                <span className="max-w-[320px] truncate text-[11.5px] text-muted" title={mappedFile ?? ""}>
                  {mappedFile || "—"}
                </span>
                <button type="button" className={btn} disabled={!bookRef} onClick={() => void loadForBook()}>
                  Load Glossary…
                </button>
                <button
                  type="button"
                  className={btn}
                  disabled={!mappedFile || !bookSource}
                  onClick={() => {
                    const next = { ...glossaryMap };
                    if (bookSource) delete next[bookSource];
                    setValue("manual_glossary_map", next);
                  }}
                >
                  Unmap
                </button>
              </div>
            </Row>
            <div className="mt-3 rounded-[9px] border border-hairline bg-card px-3 py-2.5 text-[12px] text-fg">
              <div className="font-medium">Next run</div>
              {mapping?.glossary ? (
                <div className="mt-1 break-all text-muted">
                  📑 Using {mapping.origin} glossary{mapping.fuzzy_pct ? ` (fuzzy ${mapping.fuzzy_pct}%)` : ""}: {mapping.glossary}
                </div>
              ) : (
                <div className="mt-1 text-muted">No glossary file: the book keeps its own glossary.</div>
              )}
              {mapping && mapping.search_dirs.length > 0 && (
                <div className="mt-1 text-[11px] text-muted">Searched: {mapping.search_dirs.join(" • ")}</div>
              )}
            </div>
          </div>
        )}

        {tab === "backups" && (
          <div>
            <Row label="Maximum automatic backups" hint="Backups made before editor changes and after extractions (0 = unlimited).">
              <input
                type="number"
                min={0}
                aria-label="Maximum automatic backups"
                value={Number(config.glossary_max_backups ?? 50)}
                onChange={(e) => setValue("glossary_max_backups", Math.max(0, Math.round(Number(e.target.value))))}
                className={`${inputCls} w-20`}
              />
            </Row>
            <Row label="Maximum manual backups" hint="Backup Now backups (0 = unlimited).">
              <input
                type="number"
                min={0}
                aria-label="Maximum manual backups"
                value={Number(config.glossary_max_manual_backups ?? config.glossary_max_backups ?? 50)}
                onChange={(e) => setValue("glossary_max_manual_backups", Math.max(0, Math.round(Number(e.target.value))))}
                className={`${inputCls} w-20`}
              />
            </Row>
            <div className="my-3 flex flex-wrap items-center gap-2">
              <button
                type="button"
                className={primaryBtn}
                onClick={async () => {
                  try {
                    const v = await api.createGlossaryBackup(bookRef);
                    setBackups(v);
                    setNotice(`💾 Backup created: ${v.created ?? ""}`);
                  } catch (e) {
                    setError(String((e as Error).message ?? e));
                  }
                }}
              >
                <Save size={12} /> Backup Now
              </button>
              <button type="button" className={btn} onClick={() => void refreshBackups()}>
                <RefreshCw size={12} /> Refresh
              </button>
              {backups && (
                <span className="text-[11.5px] text-muted">
                  {backups.manual} manual • {backups.auto} automatic • {backups.backup_dir}
                </span>
              )}
            </div>
            <table className="w-full text-left text-[12px]">
              <thead className="text-[11px] uppercase tracking-wider text-muted">
                <tr>
                  <th className="py-1">When</th>
                  <th className="py-1">Operation</th>
                  <th className="py-1">Kind</th>
                  <th className="py-1">Size</th>
                  <th className="py-1" />
                </tr>
              </thead>
              <tbody>
                {(backups?.rows ?? []).map((r) => (
                  <tr key={r.path} className="border-t border-hairline">
                    <td className="py-1.5 tabular-nums">{new Date(r.time * 1000).toLocaleString()}</td>
                    <td className="py-1.5">{r.label || r.name}</td>
                    <td className="py-1.5 text-muted">{r.kind}</td>
                    <td className="py-1.5 text-muted">{formatBytes(r.size)}</td>
                    <td className="py-1.5 text-right">
                      <button type="button" className={btn} onClick={() => setRestorePath(r.path)}>
                        <RotateCcw size={12} /> Restore
                      </button>
                    </td>
                  </tr>
                ))}
                {backups && backups.rows.length === 0 && (
                  <tr>
                    <td colSpan={5} className="py-3 text-center text-muted">
                      No backups yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        {tab === "unified" && (
          <div>
            <Row label="Enable Unified Glossary" short={SHORT_HINTS.glossary_unified}
              hint="One deduplicated glossary shared by every novel, kept per source and target language. It is updated at the start and end of each glossary run and sent alongside the main glossary with the same compression settings.">
              <Toggle
                label="Enable Unified Glossary"
                checked={Boolean(config.enable_unified_glossary ?? false)}
                onChange={(v) => setValue("enable_unified_glossary", v)}
              />
            </Row>
            <Row label="Generate Unified Glossary" hint="Rebuild it from every book glossary at the start of each glossary run.">
              <Toggle
                label="Generate Unified Glossary"
                checked={Boolean(config.generate_unified_glossary ?? false)}
                onChange={(v) => setValue("generate_unified_glossary", v)}
              />
            </Row>
            <Row label="Source language" hint="(Auto reuses the source language detected during extraction)">
              <SelectDropdown
                label="Source language"
                options={UNIFIED_LANGUAGES.map((l) => ({ value: l.toLowerCase(), label: l }))}
                value={String(config.unified_glossary_source_language ?? "auto").toLowerCase()}
                onChange={(v) => setValue("unified_glossary_source_language", v)}
              />
            </Row>
            <Row label="Combine all languages" short={SHORT_HINTS.glossary_combine_languages} hint="(Workaround if auto-detection fails: one glossary_unified.csv for every source language)">
              <Toggle
                label="Combine all languages"
                checked={Boolean(config.unified_glossary_combine_all_languages ?? false)}
                onChange={(v) => setValue("unified_glossary_combine_all_languages", v)}
              />
            </Row>
            <Row label="Exclude gendered active entries" hint="(Recommended: the same name can be a different gender in another novel)">
              <Toggle
                label="Exclude gendered active entries"
                checked={Boolean(config.unified_glossary_exclude_gender_entries ?? true)}
                onChange={(v) => setValue("unified_glossary_exclude_gender_entries", v)}
              />
            </Row>
            <div className="my-3 flex flex-wrap items-center gap-2">
              <button
                type="button"
                className={primaryBtn}
                disabled={rebuilding}
                onClick={async () => {
                  setRebuilding(true);
                  try {
                    setUnified(await api.rebuildUnifiedGlossary());
                  } catch (e) {
                    setError(String((e as Error).message ?? e));
                  } finally {
                    setRebuilding(false);
                  }
                }}
              >
                <RefreshCw size={12} className={rebuilding ? "animate-spin" : ""} /> {rebuilding ? "Rebuilding…" : "🔄 Rebuild Now"}
              </button>
              {unified && <span className="text-[11.5px] text-muted">Location: {unified.location}</span>}
            </div>
            {unified && unified.folders.length > 0 && (
              <ul className="mb-2 text-[12px]">
                {unified.folders.map((f) => (
                  <li key={f.key} className="text-muted">
                    {f.key}: {f.entries} entries
                  </li>
                ))}
              </ul>
            )}
            {unified?.log && unified.log.length > 0 && (
              <pre className="max-h-48 overflow-auto rounded-[8px] bg-field p-2 text-[11px] text-muted">{unified.log.join("\n")}</pre>
            )}
          </div>
        )}

        {tab === "parallel" && (
          <div className="flex flex-col gap-3">
            <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
              {[
                { label: "Raw EPUB", value: rawPath, set: setRawPath },
                { label: "Translated EPUB", value: trPath, set: setTrPath },
              ].map((f) => (
                <label key={f.label} className="flex flex-col gap-1 text-[12px] text-muted">
                  {f.label}
                  <div className="flex gap-1.5">
                    <input className={`${inputCls} min-w-0 flex-1`} value={f.value} onChange={(e) => f.set(e.target.value)} />
                    <button type="button" className={btn} onClick={() => void pickEpub(f.set)}>
                      Browse…
                    </button>
                  </div>
                </label>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button type="button" className={primaryBtn} disabled={!rawPath || !trPath || loading} onClick={() => void loadPair()}>
                {loading ? "Loading…" : "Load EPUBs"}
              </button>
              <button type="button" className={btn} disabled={!loaded} onClick={() => applyOffset(offset - 1)}>
                Offset −1
              </button>
              <button type="button" className={btn} disabled={!loaded} onClick={() => applyOffset(offset + 1)}>
                Offset +1
              </button>
              <button type="button" className={btn} disabled={!loaded} onClick={() => applyOffset(0)}>
                Auto map
              </button>
              <button
                type="button"
                className={btn}
                onClick={async () => {
                  try {
                    setPSettings(await api.clearParallelEpub());
                    setLoaded(null);
                    setRawPath("");
                    setTrPath("");
                  } catch (e) {
                    setError(String((e as Error).message ?? e));
                  }
                }}
              >
                Clear Pair
              </button>
              {status && (
                <span className={`text-[11.5px] ${status.duplicates ? "text-danger" : "text-muted"}`}>{status.text}</span>
              )}
            </div>
            {loaded && (loaded.raw_error || loaded.translated_error) && (
              <div className="text-[12px] text-danger">{loaded.raw_error || loaded.translated_error}</div>
            )}
            {loaded && (
              <div className="max-h-[300px] overflow-auto rounded-[8px] border border-hairline">
                <table className="w-full text-left text-[12px]">
                  <thead className="sticky top-0 bg-card text-[11px] uppercase tracking-wider text-muted">
                    <tr>
                      <th className="px-2 py-1">Raw HTML</th>
                      <th className="px-2 py-1">Translated HTML</th>
                      <th className="px-2 py-1">Match</th>
                    </tr>
                  </thead>
                  <tbody>
                    {loaded.raw.map((d, i) => (
                      <tr key={`${d.filename}-${i}`} className="border-t border-hairline">
                        <td className="px-2 py-1" title={d.preview}>
                          {d.filename}
                        </td>
                        <td className="px-2 py-1">
                          <select
                            aria-label={`Translated HTML for ${d.filename}`}
                            className={`${inputCls} max-w-[280px]`}
                            value={rows[i] ?? -1}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              setRows((r) => r.map((x, j) => (j === i ? v : x)));
                              setMatchText((m) => m.map((x, j) => (j === i ? (v >= 0 ? "Manual" : "Unmapped") : x)));
                            }}
                          >
                            <option value={-1}>— Unmapped —</option>
                            {loaded.translated.map((t, j) => (
                              <option key={`${t.filename}-${j}`} value={j}>
                                {t.filename}
                              </option>
                            ))}
                          </select>
                        </td>
                        <td className="px-2 py-1 text-muted">{matchText[i]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[12px] text-muted">System prompt profile</span>
              <SelectDropdown
                label="System prompt profile"
                options={Object.keys(profiles).map((p) => ({ value: p, label: p }))}
                value={profile}
                onChange={(p) => {
                  setProfiles((all) => ({ ...all, [profile]: systemPrompt }));
                  setProfile(p);
                  setSystemPrompt(profiles[p] ?? pSettings?.default_system_prompt ?? "");
                }}
              />
              <button
                type="button"
                className={btn}
                onClick={() => setSystemPrompt(pSettings?.default_system_prompt ?? "")}
              >
                Reset to default
              </button>
            </div>
            <textarea
              aria-label="System prompt"
              className={`${inputCls} h-40 font-mono text-[11.5px]`}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
            />
            <div className="flex items-center justify-between">
              <span className="text-[12px] text-muted">Wrapper prompt ({"{raw_text}"}, {"{translated_text}"}, {"{raw_filename}"}, {"{translated_filename}"})</span>
              <button type="button" className={btn} onClick={() => setWrapper(pSettings?.default_wrapper_prompt ?? "")}>
                Reset to default
              </button>
            </div>
            <textarea
              aria-label="Wrapper prompt"
              className={`${inputCls} h-32 font-mono text-[11.5px]`}
              value={wrapper}
              onChange={(e) => setWrapper(e.target.value)}
            />
            <div>
              <button type="button" className={primaryBtn} disabled={!loaded || running} onClick={() => void runPair(false)}>
                {running ? "Starting…" : "Use Mapped Pair & Extract Glossary"}
              </button>
            </div>
          </div>
        )}
      </div>

      <ConfirmModal
        open={restorePath !== null}
        title="Restore Backup?"
        message="The current glossary is backed up first (Before Restore Backup), then replaced by this backup."
        confirmLabel="Restore"
        onCancel={() => setRestorePath(null)}
        onConfirm={async () => {
          const p = restorePath;
          setRestorePath(null);
          if (!p) return;
          try {
            const v = await api.restoreGlossaryBackup(p, bookRef);
            setBackups(v);
            setNotice(`Restored ${v.restored ?? 0} entries.`);
            onGlossaryChanged?.(v.glossary ?? null);
          } catch (e) {
            setError(String((e as Error).message ?? e));
          }
        }}
      />
      <ConfirmModal
        open={confirmUnpaired}
        title="Unpaired HTML Files"
        message={loaded ? unpairedWarningText(pairMapping, loaded.raw.length, loaded.translated.length) : ""}
        confirmLabel="Continue"
        onCancel={() => setConfirmUnpaired(false)}
        onConfirm={() => {
          setConfirmUnpaired(false);
          void runPair(true);
        }}
      />
    </Modal>
  );
}
