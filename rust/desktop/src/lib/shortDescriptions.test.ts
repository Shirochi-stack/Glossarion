import { describe, expect, it } from "vitest";
import type { Taxonomy } from "./api";
import * as shorts from "./shortDescriptions";

// the engine's own file, outside this package (Vite serves no import from there; @types/node is not installed)
const { readFileSync } = (await import(/* @vite-ignore */ "node:fs" as string)) as { readFileSync: (path: string, enc: string) => string };
const taxonomyText = readFileSync("../engine/crates/glossarion-core/src/taxonomy.json", "utf8");
const { SHORT_MAX, SHORT_DESCRIPTIONS, fitsOneLine } = shorts;
const settings = (JSON.parse(taxonomyText) as Taxonomy).categories.flatMap((c) => c.subtabs.flatMap((t) => t.settings));
/** The settings the pages show; the ones another form manages have no row. */
const shown = settings.filter((s) => !s.managed_by);

describe("short descriptions", () => {
  it("every shown setting with a long description has a short version", () => {
    expect(shown.length).toBeGreaterThan(800);
    expect(shown.filter((s) => !fitsOneLine(s.tooltip) && !(s.key in SHORT_DESCRIPTIONS)).map((s) => s.key)).toEqual([]);
  });

  it("no short version belongs to an unknown setting, or to one whose description fits", () => {
    const long = new Set(shown.filter((s) => !fitsOneLine(s.tooltip)).map((s) => s.key));
    expect(Object.keys(SHORT_DESCRIPTIONS).filter((k) => !long.has(k))).toEqual([]);
  });

  it("no short version is over the limit", () => {
    const tables = Object.entries(shorts).filter(([name]) => name.startsWith("SHORT_") && name !== "SHORT_MAX") as [string, Record<string, string>][];
    expect(tables.length).toBeGreaterThan(4);
    for (const [name, table] of tables) {
      expect(Object.entries(table).filter(([, text]) => text.length > SHORT_MAX || /\n/.test(text)).map(([k]) => `${name}.${k}`)).toEqual([]);
    }
  });

  it("a long hint written in a form has a short version next to it", () => {
    const sources = import.meta.glob("../features/**/*.tsx", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
    const bad: string[] = [];
    let seen = 0;
    for (const [file, text] of Object.entries(sources)) {
      for (const m of text.matchAll(/\b(?:hint|full)="([^"]*)"/g)) {
        seen++;
        // from the form row the hint belongs to
        const start = Math.max(...["<HelpText", "<Row", "<ToggleRow", "<Section"].map((t) => text.lastIndexOf(t, m.index)));
        const tag = text.slice(start, m.index! + m[0].length);
        if (!fitsOneLine(m[1]) && !/\bshort=/.test(tag)) bad.push(`${file}: ${m[1].slice(0, 50)}`);
      }
    }
    expect(seen).toBeGreaterThan(10);
    expect(bad).toEqual([]);
  });
});
