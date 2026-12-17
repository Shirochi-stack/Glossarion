import { useCallback, useEffect, useMemo, useState } from "react";
import { Network, X } from "lucide-react";
import { SelectDropdown, Toggle } from "../../components/controls";
import type { Api, RelationsGraph, RelationsHistory, RelationsNode } from "../../lib/api";
import { GenderDecisionPanel } from "./GenderDecisionPanel";

const MODES = [
  { value: "previous", label: "Previous relation" },
  { value: "full", label: "Full history" },
  { value: "current", label: "Current only" },
];

const GENDER_FILL: Record<string, string> = {
  male: "#4f8fe6",
  female: "#e0679c",
};

function layout(nodes: RelationsNode[], size: number): Record<string, { x: number; y: number }> {
  const out: Record<string, { x: number; y: number }> = {};
  const r = size / 2 - 70;
  const c = size / 2;
  nodes.forEach((n, i) => {
    const a = (2 * Math.PI * i) / Math.max(nodes.length, 1) - Math.PI / 2;
    out[n.id] = { x: c + r * Math.cos(a), y: c + r * Math.sin(a) };
  });
  return out;
}

/** The Relations & Gender Tracker diagram (view of what the glossary extractor tracked). */
export function RelationsDiagramModal({
  api,
  bookRef,
  onClose,
}: {
  api: Api;
  bookRef: string;
  onClose: () => void;
}) {
  const [graph, setGraph] = useState<RelationsGraph | null>(null);
  const [error, setError] = useState("");
  const [chapter, setChapter] = useState<number | null>(null);
  const [mode, setMode] = useState("previous");
  const [showUnlisted, setShowUnlisted] = useState(false);
  const [showGender, setShowGender] = useState(true);
  const [selected, setSelected] = useState<RelationsNode | null>(null);
  const [history, setHistory] = useState<RelationsHistory | null>(null);

  const load = useCallback(async () => {
    try {
      const g = await api.relationsGraph({
        folder: bookRef,
        up_to_chapter: chapter,
        show_unlisted: showUnlisted,
        show_gender: showGender,
        mode: mode as "previous" | "full" | "current",
      });
      setGraph(g);
      setError("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [api, bookRef, chapter, mode, showUnlisted, showGender]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    if (!selected) {
      setHistory(null);
      return;
    }
    api
      .relationsHistory({ folder: bookRef, raw_name: selected.raw_name, up_to_chapter: chapter })
      .then(setHistory)
      .catch(() => setHistory(null));
  }, [api, bookRef, selected, chapter]);

  const size = 640;
  const nodes = graph?.nodes ?? [];
  const pos = useMemo(() => layout(nodes, size), [nodes]);
  const [low, high] = graph?.chapters ?? [null, null];

  // Same-character links: the selected name's group and the names it can be linked to
  const [linkTarget, setLinkTarget] = useState("");
  const [linkError, setLinkError] = useState("");
  const labelOf = (key: string) => nodes.find((n) => n.id === key)?.label ?? key;
  const group = useMemo(
    () =>
      selected
        ? (graph?.same_character_groups ?? []).find((g) => g.main === selected.id || g.aliases.includes(selected.id))
        : undefined,
    [graph, selected],
  );
  const linkOptions = useMemo(() => {
    if (!selected) return [];
    const inGroup = new Set(group ? [group.main, ...group.aliases] : [selected.id]);
    return nodes.filter((n) => !inGroup.has(n.id)).map((n) => ({ value: n.id, label: n.label }));
  }, [nodes, selected, group]);
  useEffect(() => {
    setLinkTarget("");
    setLinkError("");
  }, [selected]);
  const setLink = async (main: string, alias: string, linked: boolean) => {
    try {
      await api.setSameCharacter({ folder: bookRef, main, alias, linked });
      setLinkError("");
      setLinkTarget("");
      await load();
    } catch (e) {
      setLinkError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-3 backdrop-blur-sm"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div className="flex h-[90vh] w-[95vw] max-w-[1280px] flex-col overflow-hidden rounded-[14px] border border-hairline-strong bg-canvas shadow-[var(--shadow-lg)]">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline bg-card px-5 py-3">
          <div className="flex items-center gap-2">
            <Network size={16} className="text-accent" />
            <h2 className="text-[15.5px] font-semibold tracking-[-0.015em] text-fg">Relations Diagram</h2>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-[12px] text-fg-muted">
            <SelectDropdown label="History mode" options={MODES} value={mode} onChange={setMode} className="w-[170px]" />
            <label className="flex items-center gap-2">
              <Toggle label="Show unlisted names" checked={showUnlisted} onChange={setShowUnlisted} />
              Unlisted
            </label>
            <label className="flex items-center gap-2">
              <Toggle label="Show gender-only names" checked={showGender} onChange={setShowGender} />
              Gender
            </label>
            <button type="button" onClick={onClose} aria-label="Close" className="rounded-md p-1 hover:bg-card-hover">
              <X size={16} />
            </button>
          </div>
        </header>

        {low !== null && high !== null && high > low && (
          <div className="flex items-center gap-3 border-b border-hairline px-5 py-2 text-[12px] text-fg-muted">
            <span>Up to chapter</span>
            <input
              type="range"
              min={low}
              max={high}
              value={chapter ?? high}
              onChange={(e) => setChapter(Number(e.target.value) >= high ? null : Number(e.target.value))}
              className="flex-1"
            />
            <span className="w-16 text-right tabular-nums text-fg">{chapter ?? high}</span>
          </div>
        )}

        <div className="flex min-h-0 flex-1">
          <div className="flex min-w-0 flex-1 items-center justify-center overflow-auto p-3">
            {error && <p className="text-[13px] text-danger">{error}</p>}
            {!error && graph && !graph.found && (
              <p className="max-w-md text-center text-[13px] text-fg-muted">{graph.message}</p>
            )}
            {!error && graph?.found && nodes.length === 0 && (
              <p className="text-[13px] text-fg-muted">No relations up to this chapter.</p>
            )}
            {!error && graph?.found && nodes.length > 0 && (
              <svg viewBox={`0 0 ${size} ${size}`} className="h-full max-h-[760px] w-full">
                {graph.edges.map((e) => {
                  const p = pos[e.a];
                  const q = pos[e.b];
                  if (!p || !q) return null;
                  const mx = (p.x + q.x) / 2;
                  const my = (p.y + q.y) / 2;
                  // a same-character link: dashed, with a short label of its own
                  const text = e.same_character
                    ? "same"
                    : [e.label_ab, e.label_ba].filter(Boolean).join(" / ");
                  return (
                    <g key={`${e.a}|${e.b}`}>
                      <line
                        x1={p.x}
                        y1={p.y}
                        x2={q.x}
                        y2={q.y}
                        stroke={e.same_character ? "#9b7be0" : e.changed ? "#e0a030" : "currentColor"}
                        strokeOpacity={e.same_character || e.changed ? 0.9 : 0.35}
                        strokeWidth={e.same_character || e.changed ? 2 : 1.2}
                        strokeDasharray={e.same_character ? "6 4" : undefined}
                      />
                      <text x={mx} y={my} fontSize={10} textAnchor="middle" className="fill-current text-fg-muted">
                        {text}
                      </text>
                    </g>
                  );
                })}
                {nodes.map((n) => {
                  const p = pos[n.id];
                  return (
                    <g key={n.id} className="cursor-pointer" onClick={() => setSelected(n)}>
                      <circle
                        cx={p.x}
                        cy={p.y}
                        r={14 + Math.min(n.degree, 6) * 2}
                        fill={GENDER_FILL[n.gender] ?? "#8a8f98"}
                        fillOpacity={n.listed ? 0.9 : 0.45}
                        stroke={selected?.id === n.id ? "#fff" : "none"}
                        strokeWidth={2}
                      />
                      <text x={p.x} y={p.y + 30} fontSize={11} textAnchor="middle" className="fill-current text-fg">
                        {n.label}
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>

          <aside className="w-[320px] shrink-0 overflow-auto border-l border-hairline bg-card p-4 text-[12.5px]">
            {!selected && <p className="text-fg-muted">Select a character to see how their relations changed.</p>}
            {selected && (
              <div className="space-y-3">
                <div>
                  <div className="text-[14px] font-semibold text-fg">{selected.label}</div>
                  <div className="text-fg-muted">{selected.raw_name}</div>
                  {history?.gender && history.gender.current && (
                    <div className="mt-1 text-fg-muted">
                      Gender: <span className="text-fg">{history.gender.current}</span> ({history.gender.source})
                    </div>
                  )}
                </div>
                <div className="space-y-1.5 rounded-[8px] border border-hairline p-2">
                  <div className="font-medium text-fg">Same character</div>
                  {group && group.main !== selected.id && (
                    <div className="flex items-center justify-between gap-2 text-fg-muted">
                      <span>
                        Another name of <span className="text-fg">{labelOf(group.main)}</span>
                      </span>
                      <button
                        type="button"
                        onClick={() => void setLink(group.main, selected.id, false)}
                        className="rounded-md border border-hairline px-2 py-0.5 text-[11.5px] hover:bg-card-hover"
                      >
                        Unlink
                      </button>
                    </div>
                  )}
                  {group &&
                    group.main === selected.id &&
                    group.aliases.map((alias) => (
                      <div key={alias} className="flex items-center justify-between gap-2 text-fg-muted">
                        <span>
                          Also called <span className="text-fg">{labelOf(alias)}</span>
                        </span>
                        <button
                          type="button"
                          onClick={() => void setLink(selected.id, alias, false)}
                          className="rounded-md border border-hairline px-2 py-0.5 text-[11.5px] hover:bg-card-hover"
                        >
                          Unlink
                        </button>
                      </div>
                    ))}
                  {linkOptions.length > 0 && (
                    <div className="flex items-center gap-2">
                      <SelectDropdown
                        label="Same character as…"
                        options={[{ value: "", label: "Same character as…" }, ...linkOptions]}
                        value={linkTarget}
                        onChange={setLinkTarget}
                        className="min-w-0 flex-1"
                      />
                      <button
                        type="button"
                        disabled={!linkTarget}
                        onClick={() => void setLink(linkTarget, selected.id, true)}
                        className="rounded-md border border-hairline px-2 py-1 text-[11.5px] hover:bg-card-hover disabled:opacity-50"
                      >
                        Link
                      </button>
                    </div>
                  )}
                  {linkError && <p className="text-danger">{linkError}</p>}
                </div>
                {history?.gender?.timeline.map((t, i) => (
                  <div key={i} className="text-fg-muted">
                    {t.span}: {t.gender}
                  </div>
                ))}
                {graph?.has_gender_tracker !== false && (
                  <details className="rounded-[8px] border border-hairline p-2">
                    <summary className="cursor-pointer font-medium text-fg">Resolve gender…</summary>
                    <div className="mt-2">
                      <GenderDecisionPanel
                        api={api}
                        bookRef={bookRef}
                        rawName={selected.raw_name}
                        onApplied={() => void load()}
                      />
                    </div>
                  </details>
                )}
                {history?.relations.map((r) => (
                  <div key={r.target} className="rounded-[8px] border border-hairline p-2">
                    <div className="font-medium text-fg">{r.target_translated || r.target_raw || r.target}</div>
                    {r.runs.map((run, i) => (
                      <div key={i} className="text-fg-muted">
                        Ch. {run.from_chapter}
                        {run.to_chapter !== run.from_chapter ? `-${run.to_chapter}` : ""}: {run.label}
                      </div>
                    ))}
                  </div>
                ))}
                {history && history.descriptions.length > 0 && (
                  <div className="space-y-1">
                    <div className="font-medium text-fg">Descriptions</div>
                    {history.descriptions.map((d, i) => (
                      <p key={i} className="text-fg-muted">
                        <span className="text-fg">Ch. {d.chapter_num}:</span> {d.text}
                      </p>
                    ))}
                  </div>
                )}
              </div>
            )}
          </aside>
        </div>
      </div>
    </div>
  );
}
