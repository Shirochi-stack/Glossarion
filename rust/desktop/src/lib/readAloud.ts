// Read-aloud helpers: turn the reader's blocks into a queue of short clips for the engine's TTS route.

export interface ReadBlock {
  kind: "heading" | "para" | "img";
  text?: string;
}

export interface ReadItem {
  /** Index of the block in the reader (used to highlight what is being read). */
  block: number;
  text: string;
}

export const READ_SPEEDS = [0.75, 1, 1.25, 1.5, 2];
/** One request stays well under every provider's limit (Inworld takes about 2000 characters). */
export const MAX_CLIP_CHARS = 1500;

/** Split on sentence ends, packing whole sentences up to `max`; a sentence longer than `max` is cut at a space. */
export function splitClip(text: string, max = MAX_CLIP_CHARS): string[] {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return [];
  if (clean.length <= max) return [clean];
  const sentences = clean.match(/[^.!?。！？]+[.!?。！？”"')\]]*\s*/g) ?? [clean];
  const out: string[] = [];
  let cur = "";
  const push = () => { if (cur.trim()) out.push(cur.trim()); cur = ""; };
  for (const s of sentences) {
    if (s.length > max) {
      push();
      let rest = s;
      while (rest.length > max) {
        const cut = rest.lastIndexOf(" ", max);
        const at = cut > max / 2 ? cut : max;
        out.push(rest.slice(0, at).trim());
        rest = rest.slice(at);
      }
      cur = rest;
    } else if ((cur + s).length > max) {
      push();
      cur = s;
    } else {
      cur += s;
    }
  }
  push();
  return out.filter(Boolean);
}

/** The clips to read, in order, from the reader's blocks (images and empty blocks are skipped). */
export function buildQueue(blocks: ReadBlock[], startBlock = 0): ReadItem[] {
  const items: ReadItem[] = [];
  blocks.forEach((b, i) => {
    if (i < startBlock || b.kind === "img" || !b.text) return;
    for (const text of splitClip(b.text)) items.push({ block: i, text });
  });
  return items;
}
