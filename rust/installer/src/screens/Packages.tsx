import { useEffect, useMemo, useRef, useState } from "react";
import { Lock, Star } from "lucide-react";
import { Toggle } from "@desktop/components/controls";
import type { Api, PackageChoice, PackageList, Resolution } from "../api";
import type { Wizard } from "../state";
import { Page, BUTTON, PRIMARY_BUTTON } from "../ui";

const GROUP_HINT: Record<string, string> = {
  mandatory: "- always installed",
  recommended: "- ticked for you",
  optional: "- add what you need",
};

/** The title of the entry that holds a package and its other builds (runtime_packages.CHOICE_TITLES). */
const CHOICE_TITLES: Record<string, string> = { pytorch: "PyTorch" };

/** Screen 3: Mandatory (locked), Recommended (ticked), Optional, each with its plain line, its size and a running total. */
export function PackagesScreen({
  api,
  wiz,
  onChange,
  onBack,
  onNext,
  nextLabel,
}: {
  api: Api;
  wiz: Wizard;
  onChange: (packages: string[]) => void;
  onBack: () => void;
  onNext: () => void;
  nextLabel: string;
}) {
  const [list, setList] = useState<PackageList | null>(null);
  const [error, setError] = useState("");
  const [resolution, setResolution] = useState<Resolution | null>(null);
  // the CPU / GPU choice of an entry while it is unticked (base id -> chosen id)
  const [choice, setChoice] = useState<Record<string, string>>({});
  const defaulted = useRef(false);

  useEffect(() => {
    let alive = true;
    defaulted.current = false;
    setList(null);
    setError("");
    api
      .listPackages(wiz.app, wiz.packagesOnly ? wiz.installed : undefined)
      .then((l) => {
        if (!alive) return;
        setList(l);
        // the defaults: Recommended ticked (PyTorch as CPU); Change packages: what is installed
        if (!defaulted.current) {
          defaulted.current = true;
          onChange(l.packages.filter((p) => !p.locked && p.ticked).map((p) => p.id));
        }
      })
      .catch((e) => alive && setError(String(e)));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, wiz.app, wiz.packagesOnly]);

  const chosenKey = wiz.packages.join(",");
  useEffect(() => {
    if (!list) return;
    let alive = true;
    api.resolveSelection(wiz.app, wiz.packages, wiz.packagesOnly ? wiz.installed : undefined).then((r) => alive && setResolution(r)).catch(() => {});
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, list, chosenKey]);

  const grouped = useMemo(() => {
    const out: { id: string; title: string; items: PackageChoice[] }[] = [];
    for (const [id, title] of list?.groups ?? []) {
      // a variant (PyTorch (GPU)) is a choice inside its base package's entry, not a row of its own
      const all = list?.packages ?? [];
      const items = all.filter((p) => p.group === id && !(p.variant_of && all.some((b) => b.id === p.variant_of)));
      if (items.length) out.push({ id, title, items });
    }
    return out;
  }, [list]);

  const added = new Set((resolution?.ids ?? []).filter((i) => !wiz.packages.includes(i)));
  const optionsOf = (p: PackageChoice) => [p, ...(list?.packages ?? []).filter((v) => v.variant_of === p.id)];
  /** The build an entry shows: the ticked one, else the one added because something needs it, else the last choice. */
  const chosenOf = (p: PackageChoice) => {
    const opts = optionsOf(p);
    return opts.find((o) => wiz.packages.includes(o.id)) ?? opts.find((o) => added.has(o.id)) ?? opts.find((o) => o.id === choice[p.id]) ?? p;
  };
  const toggle = (p: PackageChoice, on: boolean) => {
    const ids = optionsOf(p).map((o) => o.id);
    const rest = wiz.packages.filter((i) => !ids.includes(i));
    onChange(on ? [...rest, chosenOf(p).id] : rest);
  };
  const pick = (p: PackageChoice, id: string) => {
    setChoice((c) => ({ ...c, [p.id]: id }));
    const ids = optionsOf(p).map((o) => o.id);
    onChange([...wiz.packages.filter((i) => !ids.includes(i)), id]);
  };

  return (
    <Page
      title={wiz.packagesOnly ? "Change packages" : "Choose what to add"}
      lead="The app is always installed. Packages add features and can be changed later."
      footer={
        <>
          <span className="mr-auto text-[14px] text-muted" aria-live="polite">
            {resolution ? <>Total download: <span className="text-[17px] font-semibold tabular-nums text-fg">{resolution.total_text}</span></> : ""}
          </span>
          <button className={BUTTON} onClick={onBack}>Back</button>
          <button className={PRIMARY_BUTTON} onClick={onNext} disabled={!list}>{nextLabel}</button>
        </>
      }
    >
      {error && <p role="alert" className="text-[13px] text-danger">{error}</p>}
      {!list && !error && <p className="text-muted">Reading the package list...</p>}
      {list?.note && <p className="mb-3 rounded-[11px] border border-hairline bg-card p-3 text-[13px] text-muted">{list.note}</p>}
      {grouped.map((g) => (
        <section key={g.id} className="mb-5" aria-label={g.title}>
          <h2 className="mb-1.5 flex items-center gap-2 text-[12px] font-semibold uppercase tracking-wide text-muted">
            {g.id === "mandatory" && <Lock size={12} aria-hidden />}
            {g.id === "recommended" && <Star size={12} aria-hidden />}
            {g.title}
            <span className="font-normal normal-case tracking-normal">{GROUP_HINT[g.id]}</span>
          </h2>
          <ul className="divide-y divide-[var(--hairline)] rounded-[12px] border border-hairline bg-card">
            {g.items.map((p) => {
              const opts = optionsOf(p);
              const shown = chosenOf(p);
              const title = opts.length > 1 ? CHOICE_TITLES[p.id] ?? p.title : p.title;
              const isAdded = opts.some((o) => added.has(o.id)) && !opts.some((o) => wiz.packages.includes(o.id));
              const on = p.locked || opts.some((o) => wiz.packages.includes(o.id)) || isAdded;
              const frozen = p.locked || isAdded;
              return (
                <li
                  key={p.id}
                  className={`flex items-start gap-3.5 px-4 py-3.5 ${frozen ? "" : "cursor-pointer hover:bg-card-hover"}`}
                  aria-label={title}
                  onClick={(e) => {
                    if (!frozen && !(e.target as HTMLElement).closest("button, input, label")) toggle(p, !on);
                  }}
                >
                  <div className="pt-0.5">
                    <Toggle
                      label={title}
                      checked={on}
                      disabled={frozen}
                      onChange={(v) => toggle(p, v)}
                    />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-baseline gap-2 text-[14px]">
                      <span className="font-medium">{title}</span>
                      {p.locked && <Lock size={12} className="self-center text-muted" aria-label="Always installed" />}
                      {shown.installed && <span className="text-[11.5px] font-medium text-ok">Installed</span>}
                      {opts.length === 1 && p.note && <span className="rounded-full bg-accent-soft px-2 py-0.5 text-[11px] text-fg">{p.note} found</span>}
                      {isAdded && <span className="text-[11.5px] text-muted">added, it is needed</span>}
                    </div>
                    <p className="mt-0.5 text-[12.5px] leading-snug text-muted">{shown.purpose}</p>
                    {opts.length > 1 && (
                      <div role="radiogroup" aria-label={`${title} build`} className="mt-2 flex flex-wrap gap-2">
                        {opts.map((o) => (
                          <label
                            key={o.id}
                            className={`flex cursor-pointer items-center gap-2 rounded-[8px] border px-2.5 py-1.5 text-[12.5px] ${
                              o.id === shown.id ? "border-accent/40 bg-accent-soft" : "border-hairline bg-field"
                            }`}
                          >
                            <input
                              type="radio"
                              name={`choice-${p.id}`}
                              value={o.id}
                              checked={o.id === shown.id}
                              onChange={() => pick(p, o.id)}
                              className="accent-[var(--accent)]"
                              aria-label={o.title}
                            />
                            <span className="text-fg">{o.title}</span>
                            {o.note && <span className="rounded-full bg-card px-2 py-0.5 text-[11px] text-fg">{o.note} found</span>}
                          </label>
                        ))}
                      </div>
                    )}
                  </div>
                  <span className="shrink-0 pt-0.5 text-[13px] font-medium tabular-nums text-fg/85">
                    {shown.installed ? "" : `${shown.approx ? "about " : ""}${shown.size_text}`}
                  </span>
                </li>
              );
            })}
          </ul>
        </section>
      ))}
      {(resolution?.notes ?? []).map((n) => (
        <p key={n} className="text-[12px] text-muted">{n}</p>
      ))}
    </Page>
  );
}
