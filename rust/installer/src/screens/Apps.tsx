import { useRef } from "react";
import { Check } from "lucide-react";
import type { AppChoice, AppId } from "../api";
import { HALGAKOS, PREVIEWS } from "../art";
import { Page, BUTTON, PRIMARY_BUTTON } from "../ui";

interface Card {
  id: AppId;
  tagline: string;
  bullets: string[];
  recommended?: boolean;
}

/** The three cards: plain words, what each one is best for. */
export const CARDS: Card[] = [
  {
    id: "pyside6",
    tagline: "The full Glossarion",
    bullets: ["Every feature and tool", "The most tested app", "Manga, QA scan, local voice and more"],
    recommended: true,
  },
  {
    id: "flet",
    tagline: "Light and simple",
    bullets: ["Same look as the phone app", "Good on small screens", "Everything is built in"],
  },
  {
    id: "rust",
    tagline: "New and experimental",
    bullets: ["Small download, quick to start", "A new engine, still growing", "Some features are missing"],
  },
];

/** Screen 2: three big cards with a real screenshot, a Recommended badge on PySide6 and the download size. */
export function AppsScreen({
  apps,
  error,
  selected,
  testSource,
  onRetry,
  onSelect,
  onBack,
  onNext,
}: {
  apps: AppChoice[] | null;
  error: string;
  selected: AppId;
  testSource: boolean;
  onRetry: () => void;
  onSelect: (app: AppId) => void;
  onBack: () => void;
  onNext: () => void;
}) {
  const chosen = apps?.find((a) => a.id === selected);
  const refs = useRef<Record<string, HTMLButtonElement | null>>({});

  // Arrow keys move between the cards (the chosen card is the one Tab stops on).
  const arrows = (e: React.KeyboardEvent) => {
    const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
    if (!step || !apps) return;
    e.preventDefault();
    const ids = CARDS.filter((c) => apps.find((a) => a.id === c.id)?.available).map((c) => c.id);
    const next = ids[(ids.indexOf(selected) + step + ids.length) % ids.length];
    if (next) {
      onSelect(next);
      refs.current[next]?.focus();
    }
  };

  return (
    <Page
      title="Pick your app"
      lead="All three read the same books. You can install another one later."
      art={HALGAKOS.picking}
      footer={
        <>
          <button className={BUTTON} onClick={onBack}>Back</button>
          <button className={PRIMARY_BUTTON} onClick={onNext} disabled={!chosen?.available}>Next</button>
        </>
      }
    >
      {error && (
        <div className="mb-4 rounded-[11px] border border-hairline bg-card p-4" role="alert">
          <p className="text-[13px] text-danger">{error}</p>
          <button className={`${BUTTON} mt-3`} onClick={onRetry}>Try again</button>
        </div>
      )}
      {!apps && !error && <p className="text-muted">Looking up the latest release...</p>}
      {testSource && apps && <p className="mb-3 text-[12px] text-warn">Test source: {apps[0]?.tag}</p>}
      {apps && (
        <div role="radiogroup" aria-label="App" className="grid grid-cols-3 gap-4" onKeyDown={arrows}>
          {CARDS.map((card) => {
            const app = apps.find((a) => a.id === card.id);
            const on = selected === card.id;
            const ok = app?.available ?? false;
            return (
              <button
                key={card.id}
                ref={(el) => {
                  refs.current[card.id] = el;
                }}
                type="button"
                role="radio"
                aria-checked={on}
                aria-label={app?.title ?? card.id}
                tabIndex={on ? 0 : -1}
                disabled={!ok}
                onClick={() => onSelect(card.id)}
                onDoubleClick={() => ok && onNext()}
                className={`relative flex flex-col rounded-[14px] border-2 p-3 text-left transition-colors disabled:opacity-50 ${on ? "border-accent bg-accent-soft" : "border-hairline bg-card hover:bg-card-hover"}`}
              >
                <div className="relative mb-3 overflow-hidden rounded-[9px] border border-hairline bg-field">
                  <img src={PREVIEWS[card.id]} alt={`${app?.title ?? card.id} window`} className="aspect-[3/2] w-full object-cover object-top" draggable={false} />
                </div>
                {on && (
                  <span className="absolute right-5 top-5 flex h-6 w-6 items-center justify-center rounded-full bg-accent text-[var(--accent-fg)] shadow" aria-hidden>
                    <Check size={14} strokeWidth={3} />
                  </span>
                )}
                <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                  <span className="text-[17px] font-semibold">{app?.title ?? card.id}</span>
                  {card.recommended && ok && <span className="rounded-full bg-accent px-2 py-0.5 text-[10.5px] font-medium text-[var(--accent-fg)]">Recommended</span>}
                </div>
                <p className="text-[12.5px] text-muted">{card.tagline}</p>
                <ul className="mt-3 list-disc space-y-1 pl-4 text-[12.5px] leading-snug text-fg/90">
                  {card.bullets.map((b) => <li key={b}>{b}</li>)}
                </ul>
                <p className="mt-auto pt-4 text-[12.5px] text-muted">
                  {ok ? <>Download: <span className="font-medium tabular-nums text-fg">{app?.size_text}</span></> : app?.reason || "Not in this release"}
                </p>
              </button>
            );
          })}
        </div>
      )}
    </Page>
  );
}
