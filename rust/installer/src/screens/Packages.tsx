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
        // the defaults: Recommended ticked (GPU too when an NVIDIA card was found); Change packages: what is installed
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
      const items = (list?.packages ?? []).filter((p) => p.group === id);
      if (items.length) out.push({ id, title, items });
    }
    return out;
  }, [list]);

  const toggle = (id: string, on: boolean) => onChange(on ? [...wiz.packages, id] : wiz.packages.filter((p) => p !== id));
  const added = new Set((resolution?.ids ?? []).filter((i) => !wiz.packages.includes(i)));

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
              const on = p.locked || wiz.packages.includes(p.id) || added.has(p.id);
              const frozen = p.locked || added.has(p.id);
              return (
                <li
                  key={p.id}
                  className={`flex items-start gap-3.5 px-4 py-3.5 ${frozen ? "" : "cursor-pointer hover:bg-card-hover"}`}
                  aria-label={p.title}
                  onClick={(e) => {
                    if (!frozen && !(e.target as HTMLElement).closest("button")) toggle(p.id, !on);
                  }}
                >
                  <div className="pt-0.5">
                    <Toggle
                      label={p.title}
                      checked={on}
                      disabled={frozen}
                      onChange={(v) => toggle(p.id, v)}
                    />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-baseline gap-2 text-[14px]">
                      <span className="font-medium">{p.title}</span>
                      {p.locked && <Lock size={12} className="self-center text-muted" aria-label="Always installed" />}
                      {p.installed && <span className="text-[11.5px] font-medium text-ok">Installed</span>}
                      {p.note && <span className="rounded-full bg-accent-soft px-2 py-0.5 text-[11px] text-fg">{p.note} found</span>}
                      {added.has(p.id) && <span className="text-[11.5px] text-muted">added, it is needed</span>}
                    </div>
                    <p className="mt-0.5 text-[12.5px] leading-snug text-muted">{p.purpose}</p>
                  </div>
                  <span className="shrink-0 pt-0.5 text-[13px] font-medium tabular-nums text-fg/85">
                    {p.approx ? "about " : ""}{p.size_text}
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
