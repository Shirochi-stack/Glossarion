import type { AppChoice, AppId } from "../api";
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
  return (
    <Page
      title="Pick your app"
      lead="All three read the same books. You can install another one later."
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
        <div role="radiogroup" aria-label="App" className="grid grid-cols-3 gap-4">
          {CARDS.map((card) => {
            const app = apps.find((a) => a.id === card.id);
            const on = selected === card.id;
            const ok = app?.available ?? false;
            return (
              <button
                key={card.id}
                type="button"
                role="radio"
                aria-checked={on}
                aria-label={app?.title ?? card.id}
                disabled={!ok}
                onClick={() => onSelect(card.id)}
                className={`flex flex-col rounded-[11px] border p-3 text-left transition-colors disabled:opacity-50 ${on ? "border-accent bg-accent-soft" : "border-hairline bg-card hover:bg-card-hover"}`}
              >
                <div className="relative mb-3 flex aspect-[16/10] items-center justify-center overflow-hidden rounded-[8px] bg-field text-[11px] text-muted">
                  <img
                    src={`/shots/${card.id}.png`}
                    alt=""
                    className="absolute inset-0 h-full w-full object-cover"
                    onError={(e) => ((e.currentTarget as HTMLImageElement).style.display = "none")}
                  />
                  <span>{app?.title ?? card.id}</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[15px] font-semibold">{app?.title ?? card.id}</span>
                  {card.recommended && <span className="rounded-full bg-accent px-2 py-0.5 text-[10.5px] font-medium text-[var(--accent-fg)]">Recommended</span>}
                </div>
                <p className="text-[12px] text-muted">{card.tagline}</p>
                <ul className="mt-2 list-disc space-y-0.5 pl-4 text-[12px] text-fg/85">
                  {card.bullets.map((b) => <li key={b}>{b}</li>)}
                </ul>
                <p className="mt-3 text-[12px] text-muted">
                  {ok ? <>Download: <span className="tabular-nums text-fg">{app?.size_text}</span></> : app?.reason || "Not in this release"}
                </p>
              </button>
            );
          })}
        </div>
      )}
    </Page>
  );
}
