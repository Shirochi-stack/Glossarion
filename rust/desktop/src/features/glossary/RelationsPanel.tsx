import type { RelationsGraph, RelationsHistory, TrackedDescription } from "../../lib/api";

export type PanelActions = {
  addRelation: (id: string) => void;
  editDescription: (id: string, at?: TrackedDescription) => void;
  hide: (id: string) => void;
  removeCharacter: (id: string) => void;
  setGender: (id: string) => void;
  deleteDescription: (id: string, at: TrackedDescription) => void;
  editRelation: (a: string, b: string) => void;
  deleteRelation: (a: string, b: string) => void;
  renameLabel: (id: string, target: string, label: string) => void;
  deleteEntry: (id: string, target: string, entry: HistoryEntry) => void;
};
export type HistoryEntry = { label: string; from_chapter: number | null; to_chapter: number | null; chapter_file?: string };

function Links({ items }: { items: [string, () => void][] }) {
  return (
    <span className="ml-2 text-[11.5px]">
      {items.map(([text, run], i) => (
        <span key={text}>
          {i > 0 && <span className="text-muted"> · </span>}
          <button type="button" className="text-accent hover:underline" onClick={run}>{text}</button>
        </span>
      ))}
    </span>
  );
}

/** The side panel: gender, descriptions and the relations of one name, up to the slider's chapter. */
export function RelationsPanel({ id, history, view, chapter, knownNames, labelOf, earlierOpen, onToggleEarlier, onSelect, actions: act }: {
  id: string;
  history: RelationsHistory;
  view: RelationsGraph["view"];
  chapter: number | null;
  /** The names that can be shown by a click. */
  knownNames: { has: (id: string) => boolean };
  labelOf: (id: string) => string;
  earlierOpen: boolean;
  onToggleEarlier: () => void;
  onSelect: (id: string) => void;
  actions: PanelActions;
}) {
  const { written, earlier, same_character: same } = history;
  const perChapter = history.source === "chapter";
  const descriptionLinks = (d: TrackedDescription) => (
    <Links items={[["edit", () => act.editDescription(id, d)], ["delete", () => act.deleteDescription(id, d)]]} />
  );
  return (
    <div className="space-y-2.5">
      <div className="-ml-2">
        <Links items={[
          ["add relation", () => act.addRelation(id)],
          ["add description", () => act.editDescription(id)],
          ["hide", () => act.hide(id)],
          ["remove from tracker", () => act.removeCharacter(id)],
        ]} />
      </div>
      {view.show_gender && (
        <p>
          <span className="text-muted">Gender:</span> {history.gender_text || "unknown"}
          <Links items={[["edit", () => act.setGender(id)]]} />
        </p>
      )}
      {!written && perChapter && <p className="text-muted">No description written{chapter === null ? "" : ` up to chapter ${chapter}`}.</p>}
      {written && (
        <div>
          <p className="text-muted">
            {perChapter
              ? `Description written at chapter ${written.chapter_num}`
              : "Description (from the glossary; not recorded per chapter for this book yet)"}
            {perChapter && descriptionLinks(written)}
          </p>
          <p>{written.text}</p>
        </div>
      )}
      {written && earlier.length > 0 && (
        <div className="text-muted">
          Earlier descriptions ({earlier.length})
          <Links items={[[earlierOpen ? "hide" : "show", onToggleEarlier]]} />
          {earlierOpen && (
            <ul className="ml-4 list-disc">
              {earlier.map((d, i) => <li key={i}>Ch. {d.chapter_num}: {d.text}{descriptionLinks(d)}</li>)}
            </ul>
          )}
        </div>
      )}
      {same && (
        <p className="text-teal-500">{same.is_main ? "Other names" : "Same character as"}: {same.others.map(labelOf).join(", ")}</p>
      )}
      {!view.show_relations && <p className="text-muted">Relations are switched off (the Relations box).</p>}
      {view.show_relations && !history.relations.length && (
        <p className="text-muted">
          No relations recorded from this character's side{chapter === null ? "" : ` up to chapter ${chapter}`}.
        </p>
      )}
      {view.show_relations && history.relations.map((r) => {
        const target = r.target_key;
        const name = r.target_translated || r.target_raw;
        return (
          <div key={target}>
            <p>
              {knownNames.has(target)
                ? <button type="button" className="font-semibold hover:underline" onClick={() => onSelect(target)}>{name}</button>
                : <b>{name}</b>}
              : <span className="text-warn">{r.current}</span>
              <Links items={[["edit", () => act.editRelation(id, target)], ["delete", () => act.deleteRelation(id, target)]]} />
            </p>
            <ul className="ml-4 list-disc">
              {r.timeline.map((run, i) => (
                <li key={i}>
                  {run.label}{" "}
                  <span className="text-muted">
                    (Ch. {run.from_chapter === run.to_chapter ? run.from_chapter : `${run.from_chapter}–${run.to_chapter}`})
                  </span>
                  <Links items={[
                    ["edit", () => act.renameLabel(id, target, run.label)],
                    ["delete", () => act.deleteEntry(id, target, run)],
                  ]} />
                </li>
              ))}
              {r.blips.map(({ label, chapter_num: at, chapter_file, flip }, i) => (
                <li key={`ignored${i}`} className="text-muted">
                  {flip ? "ignored reversed" : "ignored one-off"}: {label} (Ch. {at})
                  <Links items={[["delete", () => act.deleteEntry(id, target, { label, from_chapter: at, to_chapter: at, chapter_file })]]} />
                </li>
              ))}
            </ul>
          </div>
        );
      })}
    </div>
  );
}
