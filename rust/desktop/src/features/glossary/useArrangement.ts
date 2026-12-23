import { useEffect, useRef, useState } from "react";
import type { Api, RelationsGraph } from "../../lib/api";
import { arrangementOf, type Arrangement } from "./relationsLayout";

/** How long the names may take to be arranged before the diagram says so. */
const ARRANGING_DELAY_MS = 120;

type Shown = Arrangement & {
  /** The controls it was made for: "Show unlisted names" and the Focus. */
  key: string;
  focus: string | null;
};

/**
 * Where the names stand, by the graph of every chapter: they stay put while the chapter slider moves and
 * after an edit of a label or a gender. Another Focus, "Show unlisted names" or a name that came or went
 * arranges them again; the picture on screen stays meanwhile (PySide6 `_layout_for`, `_after_data_change`).
 */
export function useArrangement(
  api: Api,
  graph: RelationsGraph,
  unlisted: boolean,
  focus: string | null,
  onError: (e: unknown) => void,
) {
  const [shown, setShown] = useState<Shown | null>(null);
  const [arranging, setArranging] = useState(false);
  const cache = useRef({ stamp: graph.stamp, found: new Map<string, Shown>() });
  const key = JSON.stringify([unlisted, focus]);
  const source = JSON.stringify(graph.arrange);

  useEffect(() => {
    const arrange = JSON.parse(source) as RelationsGraph["arrange"];
    if (cache.current.stamp !== graph.stamp) {
      // those of the older data go; the one on screen stays for as long as it is kept on screen
      cache.current = { stamp: graph.stamp, found: new Map(shown ? [[shown.key, shown]] : []) };
    }
    const { found } = cache.current;
    const kept = shown?.key === key ? shown : found.get(key);
    const known = Object.keys(kept?.positions ?? {}).length;
    if (kept && known === arrange.nodes.length && arrange.nodes.every((n) => kept.positions[n.id])) return setShown(kept);

    let live = true;
    const slow = setTimeout(() => setArranging(true), ARRANGING_DELAY_MS);
    const done = () => {
      clearTimeout(slow);
      setArranging(false);
    };
    const { request, read } = arrangementOf(arrange, focus);
    api.relationsLayout(request).then(
      (answer) => {
        const next = { ...read(answer), key, focus };
        found.set(key, next); // also when the controls moved on: going back to it is instant
        if (live) setShown(next);
        if (live) done();
      },
      (e) => {
        if (live) done();
        if (live) onError(e);
      },
    );
    return () => {
      live = false;
      done();
    };
  }, [api, source, graph.stamp, key]);

  // while the names are arranged for other controls the whole picture stays as it was
  const last = useRef(graph);
  if (shown === null || shown.key === key) last.current = graph;
  return { shown, arranging, graph: last.current };
}
