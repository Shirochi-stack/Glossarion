import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ChevronDown, ChevronRight, Download, FileText, FolderOpen, HardDrive, Info, Lock, Moon, RefreshCw, RotateCcw, Search, Sun, Upload, X } from "lucide-react";
import { ConfirmModal, isMultilineDefault, SelectDropdown, SettingControl, Segmented } from "../../components/controls";
import { HelpText } from "../../components/HelpTip";
import { CategoryIcon } from "../../components/icons";
import type { ConfigImportRequest, SettingMeta } from "../../lib/api";
import { isMacTauri, isTauri, openFile, pickPaths, revealPath } from "../../lib/platform";
import { describeImportResult, importRequestFor, withKeyFile } from "./configImport";
import { filterSettings, groupSettings, relativeTime, type FlatSetting } from "../../lib/settings";
import { SHORT_DESCRIPTIONS, SHORT_HINTS, plain, shortLine } from "../../lib/shortDescriptions";
import { useSettings } from "../../state/settings";
import { useWorkspace } from "../../state/workspace";
import { CloudSharingPanel } from "../tools/CloudSharingPanel";
import { KeyPoolsPanel } from "../tools/KeyPoolsPanel";
import { ModelPickerPanel } from "../tools/ModelPickerPanel";
import { ProvidersRemotePanel } from "../tools/ProvidersRemotePanel";
import { AboutPanel, useUpdates } from "../updates/UpdatePanel";
import { useDepsWelcome } from "../deps/DependencyWelcome";
import { ocrRowShown, SUBTITLE_CONTROLS, SUBTITLE_NOTES, SubtitlesIntro } from "../video/SubtitleSettings";
import { AUTO_REDACTION_WORDS_KEY, AutoRedactionButton } from "./AutoRedaction";
import { InteractiveImagesPanel } from "./InteractiveImagesPanel";
import { CheckExistingOutputRow, NER_TOGGLE_KEYS, NerToggleExtras, QA_NAME_CHECK_KEY } from "../glossary-names/GlossaryNameCheck";
import { CUSTOM_FIELDS_KEY, CustomGlossaryFields, RELATIONS_TOGGLE, RelationsPromptQuestion, RelationsTrackerExtras } from "./RelationsSettings";
import { CARD_GAP, cardGridLayout } from "./settingsGrid";

const WIDE_TYPES = new Set(["list", "dict", "json"]);

function isWide(meta: SettingMeta, value: unknown): boolean {
  if (meta.widget === "tags" || meta.widget === "kv" || WIDE_TYPES.has(meta.type)) return true;
  if (meta.type === "bool" || meta.type === "int" || meta.type === "float" || meta.type === "choice") return false;
  return /prompt|template|pattern/i.test(meta.key) || isMultilineDefault(meta) || (typeof value === "string" && (value.length > 72 || value.includes("\n")));
}

/**
 * A toggle with a Characters / All / Custom entry-type dropdown and its Custom types (the Glossary Compliance row):
 * the Custom types show only while the dropdown says Custom, and the dropdown and the types are greyed while the
 * toggle is off (PySide6 greys the types row). `defaultOn`: the toggle's default when the config has no value.
 * `extra`: more rows greyed with the toggle (the Description tracker's Max previous descriptions).
 */
const TOGGLED_TYPE_ROWS: { toggle: string; mode: string; custom: string; defaultOn: boolean; extra?: string[] }[] = [
  { toggle: "interactive_images_auto_expand", mode: "interactive_images_auto_expand_mode",
    custom: "interactive_images_auto_expand_custom_types", defaultOn: true },
  { toggle: "glossary_description_tracker", mode: "glossary_description_tracker_mode",
    custom: "glossary_description_tracker_custom_types", defaultOn: false,
    extra: ["glossary_description_tracker_max"] },
];

/** Prompt rows with a "Reset to default" button (PySide6's Refinement Prompt dialog, Enhanced tab). */
const RESET_ROWS = new Set(["refinement_enhanced_system_prompt", "refinement_enhanced_user_prefix"]);

/** False for the Custom types row of a [`TOGGLED_TYPE_ROWS`] entry whose dropdown is not Custom. */
function typeRowShown(key: string, config: Record<string, unknown>): boolean {
  const row = TOGGLED_TYPE_ROWS.find((r) => r.custom === key);
  return !row || config[row.mode] === "custom";
}

/** True for the dropdown, Custom types and `extra` rows of a [`TOGGLED_TYPE_ROWS`] entry whose toggle is off. */
function typeRowDimmed(key: string, config: Record<string, unknown>): boolean {
  if (key === "glossary_relations_history_mode") return !config[RELATIONS_TOGGLE];
  const row = TOGGLED_TYPE_ROWS.find((r) => r.mode === key || r.custom === key || !!r.extra?.includes(key));
  if (!row) return false;
  const value = config[row.toggle];
  return !(value === undefined || value === null ? row.defaultOn : Boolean(value));
}

/**
 * One setting: its label with the control at the right edge of the same line, and one short line of description
 * (the full one is the tooltip). A control that does not fit beside the label goes under it. In a narrow card the
 * short line takes the row's whole width, under the control.
 * `dimmed`: greyed and not editable (its toggle is off), without the lock icon of a setting another one locks.
 */
const SettingRow = memo(function SettingRow({ meta, dimmed = false }: { meta: SettingMeta; dimmed?: boolean }) {
  const value = useSettings((s) => s.valueOf(meta));
  const info = useSettings((s) => s.state[meta.key]);
  const focused = useSettings((s) => s.focusKey === meta.key);
  const setValue = useSettings((s) => s.setValue);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!focused) return;
    const id = requestAnimationFrame(() => {
      ref.current?.scrollIntoView({ block: "center", behavior: "smooth" });
    });
    return () => cancelAnimationFrame(id);
  }, [focused]);

  if (info && info.visible === false) return null;
  const locked = !!info?.locked;
  const Control = SUBTITLE_CONTROLS[meta.key] ?? SettingControl;
  const Note = SUBTITLE_NOTES[meta.key];
  const wide = meta.key !== AUTO_REDACTION_WORDS_KEY && Control === SettingControl && isWide(meta, value);
  // a switch or a number is no higher than the label and its line together, and leaves them enough width
  const beside = !wide && (meta.type === "bool" || ((meta.type === "int" || meta.type === "float") && meta.widget !== "slider"));
  const ner = NER_TOGGLE_KEYS.has(meta.key);
  const lineId = `setting-line-${meta.key}`;
  const row = (
    <div
      ref={ref}
      data-setting={meta.key}
      aria-disabled={dimmed || undefined}
      className={`@container ${focused ? "hl" : "row-cv"} px-5 [--field-h:28px] [--segment-py:2px] transition-colors ${wide ? "py-2" : "py-1"} ${dimmed ? "opacity-50" : ""}`}
    >
      <div className="flex min-h-7 flex-wrap items-center gap-x-3">
        <div className={wide ? "w-full" : beside ? "min-w-0 grow basis-36" : "contents @xl:block @xl:min-w-0 @xl:grow @xl:basis-36"}>
          <HelpText
            label={meta.label}
            full={meta.tooltip}
            short={SHORT_DESCRIPTIONS[meta.key]}
            line={(locked && info?.locked) || meta.readonly || undefined}
            lineId={lineId}
            labelClass="order-1 min-w-0 grow basis-36 text-[13px] font-medium leading-snug tracking-[-0.01em] text-fg"
            lineClass="order-3 basis-full"
          >
            {locked && <Lock size={12} className="shrink-0 text-warn" aria-label="Locked" />}
            {RESET_ROWS.has(meta.key) && (
              <button
                type="button"
                disabled={locked || dimmed}
                onClick={() => setValue(meta.key, meta.default)}
                className="ml-auto flex shrink-0 items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-2.5 py-1 text-[12px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
              >
                <RotateCcw size={12} /> Reset to default
              </button>
            )}
          </HelpText>
          {(Note || ner) && (
            <div className="order-4 basis-full">
              {Note && <Note />}
              {ner && <NerToggleExtras on={Boolean(value)} />}
            </div>
          )}
        </div>
        <div className={wide ? "mt-1 w-full" : "order-2 flex max-w-full"} role="group" aria-describedby={lineId}>
        {meta.key === AUTO_REDACTION_WORDS_KEY ? (
          <AutoRedactionButton />
        ) : meta.key === CUSTOM_FIELDS_KEY ? (
          <CustomGlossaryFields label={meta.label} value={value} disabled={locked || dimmed} onChange={(v) => setValue(meta.key, v)} />
        ) : (
          <Control meta={meta} value={value} locked={locked || dimmed} onChange={(v) => setValue(meta.key, v)} />
        )}
        </div>
      </div>
    </div>
  );
  if (meta.key === RELATIONS_TOGGLE) {
    return (
      <div>
        {row}
        <RelationsTrackerExtras />
      </div>
    );
  }
  if (meta.key !== QA_NAME_CHECK_KEY || !value) return row;
  return (
    <>
      {row}
      <CheckExistingOutputRow />
    </>
  );
});

function Card({
  title,
  count,
  collapsible = false,
  defaultOpen = true,
  forceOpen = false,
  inGrid = false,
  style,
  children,
}: {
  title?: string;
  count?: number;
  collapsible?: boolean;
  defaultOpen?: boolean;
  forceOpen?: boolean;
  /** In a [`SettingsCardGrid`]: the grid's gap spaces the cards, not a bottom margin. */
  inGrid?: boolean;
  style?: React.CSSProperties;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const isOpen = forceOpen || !collapsible || open;

  return (
    <section className={`surface-card ${inGrid ? "min-w-0" : "mb-4"} overflow-hidden rounded-[12px]`} style={style}>
      {title && (
        collapsible ? (
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            aria-expanded={isOpen}
            className={`flex w-full items-center justify-between gap-2 px-5 py-2.5 text-left text-[12.5px] font-semibold tracking-[-0.01em] text-fg/85 transition-colors hover:bg-card-hover ${
              isOpen ? "border-b border-hairline" : ""
            }`}
          >
            <span className="flex items-center gap-1.5">
              {isOpen ? <ChevronDown size={14} className="text-muted" /> : <ChevronRight size={14} className="text-muted" />}
              <span>{title}</span>
            </span>
            {typeof count === "number" && (
              <span className="rounded-full bg-[var(--hairline)] px-2 py-0.5 text-[11px] font-medium text-muted tabular-nums">
                {count}
              </span>
            )}
          </button>
        ) : (
          <h3 className="border-b border-hairline px-5 py-2.5 text-[12.5px] font-semibold tracking-[-0.01em] text-fg/85">
            {title}
          </h3>
        )
      )}
      {isOpen && <div className="divide-y divide-[var(--hairline)]">{children}</div>}
    </section>
  );
}

/**
 * The setting cards of a page, in reading order (left to right, then down), in as many columns as the width
 * fits; the last card spans what its row leaves, so no column sits empty. The column count follows the
 * container's width only, so it holds still while scrolling (rows' content-visibility heights don't matter).
 */
function SettingsCardGrid({ count, children }: { count: number; children: (lastSpan: number) => React.ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(el.clientWidth);
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const { columns, lastSpan } = cardGridLayout(width, count);
  return (
    <div
      ref={ref}
      data-testid="settings-card-grid"
      data-columns={columns}
      className="grid items-start"
      style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`, gap: CARD_GAP }}
    >
      {children(lastSpan)}
    </div>
  );
}

function SearchResults({ results }: { results: FlatSetting[] }) {
  const goTo = useSettings((s) => s.goTo);
  if (!results.length) return <div className="py-16 text-center text-[13.5px] text-muted">No settings match.</div>;
  return (
    <div className="space-y-2.5">
      <div className="px-1 text-[12px] font-medium text-muted tabular-nums">
        {results.length} result{results.length === 1 ? "" : "s"}
      </div>
      <Card>
        {results.map((m) => (
          <button key={m.key} onClick={() => goTo(m.key)} className="block w-full text-left transition-colors hover:bg-card-hover">
            <div className="px-5 py-1.5">
              <div className="text-[13px] font-medium tracking-[-0.01em] text-fg">{m.label}</div>
              <div className="mt-0.5 text-[11.5px] font-medium text-accent">{m.categoryTitle} › {m.subtab}</div>
              {m.tooltip && <div className="mt-0.5 line-clamp-1 text-[12px] text-muted">{shortLine(plain(m.tooltip), SHORT_DESCRIPTIONS[m.key])}</div>}
            </div>
          </button>
        ))}
      </Card>
    </div>
  );
}

function Footer() {
  const { api, init, saveStatus, saveError, backup, category, resetCategory, restoreBackup } = useSettings();
  const [now, setNow] = useState(Date.now());
  const [confirmKind, setConfirmKind] = useState<"restore" | "reset" | null>(null);
  const [transferMsg, setTransferMsg] = useState<string>("");
  const fileInputRef = useRef<HTMLInputElement>(null);
  const keyInputRef = useRef<HTMLInputElement>(null);
  // The last import that left ENC: keys out, to run again with Glossarion's key file.
  const [keyRetry, setKeyRetry] = useState<ConfigImportRequest | null>(null);

  useEffect(() => {
    const tick = () => { if (!document.hidden) setNow(Date.now()); };
    const t = setInterval(tick, 30_000);
    document.addEventListener("visibilitychange", tick);
    return () => {
      clearInterval(t);
      document.removeEventListener("visibilitychange", tick);
    };
  }, []);

  const handleExport = async () => {
    if (!api) return;
    try {
      const bundle = await api.exportConfig(false);
      const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `glossarion-rust-config-${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      setTransferMsg(`Exported ${bundle.count} settings, profiles & key pools`);
      setTimeout(() => setTransferMsg(""), 5000);
    } catch (err) {
      setTransferMsg(`Export failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const runImport = async (req: ConfigImportRequest) => {
    if (!api) return;
    try {
      const res = await api.importConfig({ import_request: req });
      await init(api);
      const { text, needsKey } = describeImportResult(res);
      setTransferMsg(text);
      setKeyRetry(needsKey ? req : null);
      setTimeout(() => setTransferMsg(""), needsKey ? 30000 : 6000);
    } catch (err) {
      setTransferMsg(`Import failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || !api) return;
    try {
      const parsed = JSON.parse(await file.text()) as Record<string, unknown>;
      await runImport(importRequestFor({ config: parsed }));
    } catch (err) {
      setTransferMsg(`Import failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  // The desktop app picks the file by path, so the engine finds Glossarion's key file beside it.
  const handleImportClick = async () => {
    if (!isTauri()) {
      fileInputRef.current?.click();
      return;
    }
    const [path] = await pickPaths({ title: "Import Config", filters: [{ name: "Config", extensions: ["json"] }] });
    if (path) await runImport(importRequestFor({ path }));
  };

  // Glossarion's key file has no extension (.glossarion_key), so the picker has no filter.
  const handleChooseKey = async () => {
    if (!keyRetry) return;
    if (!isTauri()) {
      keyInputRef.current?.click();
      return;
    }
    const [path] = await pickPaths({ title: "Choose Glossarion's encryption key file (.glossarion_key / glossarion_key.txt)" });
    if (path) await runImport(withKeyFile(keyRetry, { path }));
  };

  const handleKeyFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || !keyRetry) return;
    await runImport(withKeyFile(keyRetry, { text: await file.text() }));
  };

  const text =
    transferMsg ? transferMsg
    : saveStatus === "saving" ? "Saving…"
    : saveStatus === "error" ? `Save failed: ${saveError}`
    : `Auto-saved${backup ? ` · Backup created ${relativeTime(backup.mtime, now)}` : ""}`;
  const btn = "inline-flex items-center gap-1.5 rounded-[7px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg transition-colors hover:bg-card-hover disabled:opacity-40";

  return (
    <>
      <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline px-7 py-3">
        <span role="status" className={`text-[12.5px] ${saveStatus === "error" || transferMsg.startsWith("Import failed") || transferMsg.startsWith("Export failed") ? "text-danger" : transferMsg ? "text-ok" : "text-muted"}`}>{text}</span>
        <span className="flex flex-wrap gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            onChange={(e) => void handleImportFile(e)}
            className="hidden"
          />
          <input
            ref={keyInputRef}
            type="file"
            onChange={(e) => void handleKeyFile(e)}
            className="hidden"
          />
          <button type="button" className={btn} disabled={!api} onClick={() => void handleExport()} title="Export all settings, prompt profiles & key pools to JSON">
            <Download size={13} /> Export Config
          </button>
          <button type="button" className={btn} disabled={!api} onClick={() => void handleImportClick()} title="Import a Glossarion Rust config bundle or legacy config.json (auto-saves a safety backup first). Encrypted (ENC:) API keys are decrypted with Glossarion's key file when it is next to the config.json.">
            <Upload size={13} /> Import Config
          </button>
          {keyRetry && (
            <button type="button" className={btn} disabled={!api} onClick={() => void handleChooseKey()} title="Import the same config again, decrypting its ENC: API keys with Glossarion's key file (.glossarion_key, or glossarion_key.txt on macOS)">
              Choose Key File…
            </button>
          )}
          <button className={btn} disabled={!backup} onClick={() => setConfirmKind("restore")}>
            Restore Backup
          </button>
          <button className={btn} onClick={() => setConfirmKind("reset")}>
            Reset Category
          </button>
        </span>
      </footer>
      <ConfirmModal
        open={confirmKind === "restore"}
        title="Restore Config Backup?"
        message="This will replace your current settings with the most recent automatic backup. A safety backup of your current config will be saved first."
        confirmLabel="Restore Backup"
        onCancel={() => setConfirmKind(null)}
        onConfirm={() => { setConfirmKind(null); void restoreBackup(); }}
      />
      <ConfirmModal
        open={confirmKind === "reset"}
        title="Reset Category to Defaults?"
        message="Every setting in this category will return to its default value. You can restore your previous config from backups if needed."
        confirmLabel="Reset Category"
        danger
        onCancel={() => setConfirmKind(null)}
        onConfirm={() => { setConfirmKind(null); void resetCategory(category); }}
      />
    </>
  );
}

function PayloadsActionsPanel() {
  const api = useWorkspace((s) => s.api);
  const [info, setInfo] = useState<{
    payloads_dir: string;
    summary_path: string;
    summary_exists: boolean;
    file_count: number;
    total_mb: number;
  } | null>(null);
  const [building, setBuilding] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");

  const loadInfo = () => {
    if (!api || typeof api.payloadsInfo !== "function") return;
    void api.payloadsInfo().then(setInfo).catch(() => {});
  };

  useEffect(() => {
    loadInfo();
  }, [api]);

  const handleBuild = async () => {
    if (!api || typeof api.buildPayloadSummary !== "function") return;
    setBuilding(true);
    setStatusMsg("");
    try {
      const res = await api.buildPayloadSummary();
      loadInfo();
      if (res.ok && res.index_path) {
        setStatusMsg(`Built ${res.index_path}`);
        void openFile(res.index_path);
      } else {
        setStatusMsg("No saved payloads found to summarize.");
      }
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Failed to build payload summary.");
    } finally {
      setBuilding(false);
    }
  };

  return (
    <section className="surface-card mb-5 rounded-[12px] px-5 py-4">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="min-w-0 flex-1">
          <div className="text-[13.5px] font-medium tracking-[-0.01em] text-fg">API Payloads &amp; Readable Summary</div>
          <div className="mt-0.5 text-[12.5px] leading-relaxed text-muted">
            {info
              ? `${info.file_count.toLocaleString()} saved payload file${info.file_count === 1 ? "" : "s"} (${info.total_mb} MB) · ${info.payloads_dir}`
              : "Inspect saved API request payloads or build the searchable HTML summary (Payload Summary/logistics.html)."}
          </div>
          {statusMsg && <div className="mt-1 text-[12px] font-medium text-accent">{statusMsg}</div>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!info?.payloads_dir}
            onClick={() => info?.payloads_dir && void revealPath(info.payloads_dir)}
            className="flex items-center gap-1.5 rounded-[8px] border border-hairline bg-field px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover disabled:opacity-40"
          >
            <FolderOpen size={13} /> Open Payloads Folder
          </button>
          <button
            type="button"
            disabled={building}
            onClick={() => void handleBuild()}
            className="flex items-center gap-1.5 rounded-[8px] bg-accent px-3 py-1.5 text-[12.5px] font-medium text-[var(--accent-fg)] hover:opacity-95 disabled:opacity-40"
          >
            {building ? <RefreshCw size={13} className="animate-spin" /> : <FileText size={13} />}
            {building ? "Building Summary…" : "Create Readable Payload Summary"}
          </button>
          {info?.summary_exists && (
            <button
              type="button"
              onClick={() => void openFile(info.summary_path)}
              className="flex items-center gap-1.5 rounded-[8px] border border-hairline bg-card px-3 py-1.5 text-[12.5px] font-medium text-fg hover:bg-card-hover"
            >
              Open Summary
            </button>
          )}
        </div>
      </div>
    </section>
  );
}

export function SettingsWorkspace({ onBack, theme, onToggleTheme }: {
  onBack?: () => void;
  theme?: string;
  onToggleTheme?: () => void;
}) {
  const { taxonomy, config, category, subtab, query, flat, focusKey, setCategory, setSubtab, setQuery, setValue } = useSettings();
  const searchRef = useRef<HTMLInputElement>(null);
  const aboutOpen = useUpdates((s) => s.aboutOpen);
  const setAboutOpen = useUpdates((s) => s.setAboutOpen);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "f") {
        e.preventDefault();
        searchRef.current?.focus();
        searchRef.current?.select();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const cat = taxonomy?.categories.find((c) => c.id === category);
  const sub = cat?.subtabs.find((s) => s.title === subtab) ?? cat?.subtabs[0];
  const visibleFlat = useMemo(() => flat.filter((s) => !s.managed_by), [flat]);
  const results = useMemo(() => (query.trim() ? filterSettings(visibleFlat, query) : null), [visibleFlat, query]);
  const groups = useMemo(() => {
    if (!sub) return [];
    const cleanSettings = sub.settings.filter((s) => !s.managed_by);
    return groupSettings(cleanSettings);
  }, [sub]);

  if (!taxonomy || !cat) return null;
  const showAbout = aboutOpen && !results;

  const showModelPanel = !results && ((cat.id === "models" && sub?.title === "Model & Run") || (cat.id === "model" && sub?.title === "Model & API"));
  const showProvidersPanel = !results && (cat.id === "model" || cat.id === "models") && (sub?.title === "Model & API" || sub?.title === "Model & Run");
  const showKeyPoolsPanel = !results && ((cat.id === "network" && sub?.title === "Keys & Endpoints") || (cat.id === "model" && sub?.title === "Generation"));
  const showCloudPanel = !results && cat.id === "general" && sub?.title === "Library & Tools";
  const showPayloadsPanel = !results && ((cat.id === "network" && sub?.title === "Payloads & Debug") || (cat.id === "output" && sub?.title === "EPUB & Diagnostics"));
  const showContextModePanel = !results && cat.id === "context" && sub?.title === "Rolling Summary";
  const showSubtitlesIntro = !results && cat.id === "output" && sub?.title === "Subtitles";
  const showInteractivePanel = !results && cat.id === "output" && sub?.title === "Interactive Images";
  // Interactive Images: the Which Characters settings sit in the panel's settings column, left of the cards
  const whichCharacters = showInteractivePanel ? groups.find((g) => g.title === "Which Characters") : undefined;
  const shownGroups = whichCharacters ? groups.filter((g) => g !== whichCharacters) : groups;
  const currentContextMode =
    typeof config.context_mode === "string" && config.context_mode
      ? config.context_mode
      : config.use_rolling_summary
        ? config.rolling_summary_mode === "append"
          ? "rolling_summary_append"
          : "rolling_summary_replace"
        : config.contextual
          ? "contextual_history"
          : "off";

  return (
    <div className="flex h-full min-w-0">
      <nav
        aria-label="Settings categories"
        className={`flex w-[244px] shrink-0 flex-col border-r border-hairline bg-sidebar p-3.5 ${isMacTauri() ? "pt-9" : ""}`}
      >
        <div className="mb-3 flex items-center justify-between gap-1">
          {onBack ? (
            <button
              onClick={() => { setAboutOpen(false); onBack(); }}
              className="flex items-center gap-2 rounded-[8px] px-2 py-1.5 text-[13px] font-medium text-muted transition-colors hover:bg-[var(--hairline)] hover:text-fg"
            >
              <ArrowLeft size={14} strokeWidth={2} />
              <span>Back to Workspace</span>
            </button>
          ) : (
            <span />
          )}
          {onToggleTheme && (
            <button
              onClick={onToggleTheme}
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-[8px] text-muted transition-colors hover:bg-[var(--hairline)] hover:text-fg"
            >
              {theme === "dark" ? <Sun size={15} strokeWidth={1.75} /> : <Moon size={15} strokeWidth={1.75} />}
            </button>
          )}
        </div>
        <div className="relative mb-3">
          <Search size={14} className="absolute left-2.5 top-1/2 -translate-y-1/2 text-muted" />
          <input
            ref={searchRef}
            aria-label="Search settings"
            placeholder="Search settings…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Escape" && setQuery("")}
            className="h-8.5 w-full rounded-[8px] border border-hairline bg-field pl-8 pr-12 text-[13px] outline-none transition-colors focus:border-accent"
          />
          {query ? (
            <button aria-label="Clear search" onClick={() => setQuery("")} className="absolute right-2 top-1/2 -translate-y-1/2 text-muted hover:text-fg"><X size={14} /></button>
          ) : (
            <kbd className="absolute right-2.5 top-1/2 -translate-y-1/2 font-sans text-[11px] font-medium text-muted">⌘F</kbd>
          )}
        </div>
        <ul className="space-y-0.5">
          {taxonomy.categories.map((c) => (
            <li key={c.id}>
              <button
                onClick={() => { setAboutOpen(false); setCategory(c.id); }}
                aria-current={c.id === category && !results && !showAbout ? "page" : undefined}
                className={`flex w-full items-center gap-2.5 rounded-[8px] px-2.5 py-2 text-left text-[13.5px] font-medium tracking-[-0.01em] transition-colors ${
                  c.id === category && !results && !showAbout ? "bg-accent-soft text-fg" : "text-fg/80 hover:bg-[var(--hairline)] hover:text-fg"
                }`}
              >
                <CategoryIcon name={c.icon} size={16} className={c.id === category && !results && !showAbout ? "text-accent" : "text-muted"} />
                {c.title}
              </button>
            </li>
          ))}
        </ul>
        <div className="mt-auto border-t border-hairline pt-2.5">
          <button
            onClick={() => { setQuery(""); setAboutOpen(true); }}
            aria-current={showAbout ? "page" : undefined}
            className={`flex w-full items-center gap-2.5 rounded-[8px] px-2.5 py-2 text-left text-[13.5px] font-medium tracking-[-0.01em] transition-colors ${
              showAbout ? "bg-accent-soft text-fg" : "text-fg/80 hover:bg-[var(--hairline)] hover:text-fg"
            }`}
          >
            <Info size={16} className={showAbout ? "text-accent" : "text-muted"} />
            About &amp; Updates
          </button>          <button
            onClick={() => useDepsWelcome.getState().setOpen(true)}
            className="flex w-full items-center gap-2.5 rounded-[8px] px-2.5 py-2 text-left text-[13.5px] font-medium tracking-[-0.01em] text-fg/80 transition-colors hover:bg-[var(--hairline)] hover:text-fg"
          >
            <HardDrive size={16} className="text-muted" />
            Optional downloads
          </button>
        </div>
      </nav>

      <main className="flex min-w-0 flex-1 flex-col bg-canvas">
        <header className="px-7 pt-6">
          <div className="w-full">
            <h1 className="text-[24px] font-semibold tracking-[-0.025em] text-fg">
              {results ? "Search results" : showAbout ? "About & Updates" : cat.title}
            </h1>
            {!results && !showAbout && cat.subtabs.length > 1 && (
              <div className="mt-3.5 overflow-x-auto pb-1">
                <Segmented label="Sub-sections" value={sub?.title ?? ""} onChange={setSubtab}
                  options={cat.subtabs.map((s) => ({ value: s.title, label: s.title }))} />
              </div>
            )}
          </div>
        </header>
        <div className="flex-1 overflow-y-auto px-7 py-5 [scrollbar-gutter:stable]" data-testid="settings-scroll">
          <div className="w-full">
            {showAbout ? <AboutPanel /> : <>
            {showModelPanel && (
              <section className="surface-card mb-5 rounded-[12px] p-5">
                <ModelPickerPanel onOpenKeys={() => setCategory(cat.id === "model" ? "model" : "network", cat.id === "model" ? "Generation" : "Keys & Endpoints")} />
              </section>
            )}
            {showProvidersPanel && (
              <div className="mb-5">
                <ProvidersRemotePanel />
              </div>
            )}
            {showCloudPanel && <div className="mb-5"><CloudSharingPanel /></div>}
            {showKeyPoolsPanel && (
              <section className="surface-card mb-5 rounded-[12px] p-5">
                <KeyPoolsPanel />
              </section>
            )}
            {showPayloadsPanel && <PayloadsActionsPanel />}
            {showSubtitlesIntro && <SubtitlesIntro />}
            {showInteractivePanel && (
              <InteractiveImagesPanel whichCharacters={whichCharacters && {
                title: whichCharacters.title,
                // Auto Expand Profiles' entry types (TOGGLED_TYPE_ROWS)
                rows: whichCharacters.items
                  .filter((m) => typeRowShown(m.key, config))
                  .map((m) => <SettingRow key={m.key} meta={m} dimmed={typeRowDimmed(m.key, config)} />),
              }} />
            )}
            {showContextModePanel && (
              <section className="surface-card mb-4 rounded-[12px] px-5 py-2.5">
                <div className="flex flex-wrap items-center justify-between gap-4 sm:flex-nowrap">
                  <div className="min-w-0 flex-1">
                    <HelpText label="Context Mode" labelClass="text-[13.5px] font-medium tracking-[-0.01em] text-fg" short={SHORT_HINTS.context_mode}
                      full="Controls Contextual translation, Rolling summary, and summary update mode together. Default is Off." />
                  </div>
                  <div className="shrink-0">
                    <SelectDropdown
                      label="Context Mode"
                      value={currentContextMode}
                      onChange={(v) => setValue("context_mode", v)}
                      options={[
                        { value: "off", label: "Off" },
                        { value: "contextual_history", label: "Contextual History" },
                        { value: "rolling_summary_replace", label: "Rolling Summary (Replace)" },
                        { value: "rolling_summary_append", label: "Rolling Summary (Append)" },
                      ]}
                      className="w-56"
                    />
                  </div>
                </div>
              </section>
            )}
            {results ? (
              <SearchResults results={results} />
            ) : (
              <SettingsCardGrid count={shownGroups.length}>
              {(lastSpan) => shownGroups.map((g, idx) => {
                const hasFocused = !!focusKey && g.items.some((m) => m.key === focusKey);
                return (
                  <Card
                    key={`${category}:${sub?.title ?? ""}:${g.title || "_"}`}
                    title={shownGroups.length > 1 ? g.title : undefined}
                    count={g.items.length}
                    collapsible={shownGroups.length > 1 && Boolean(g.title)}
                    defaultOpen={idx < 2 || g.items.length <= 6}
                    forceOpen={hasFocused}
                    inGrid
                    style={idx === shownGroups.length - 1 && lastSpan > 1 ? { gridColumn: `span ${lastSpan}` } : undefined}
                  >
                    {/* the Description tracker's entry types (TOGGLED_TYPE_ROWS) */}
                    {g.items
                      .filter((m) => typeRowShown(m.key, config) && ocrRowShown(m.key, config))
                      .map((m) => <SettingRow key={m.key} meta={m} dimmed={typeRowDimmed(m.key, config)} />)}
                  </Card>
                );
              })}
              </SettingsCardGrid>
            )}
            </>}
          </div>
        </div>
        <RelationsPromptQuestion />
        {!showAbout && <Footer />}
      </main>
    </div>
  );
}
