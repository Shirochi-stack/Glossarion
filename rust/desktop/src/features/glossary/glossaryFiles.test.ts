import { describe, expect, it } from "vitest";
import {
  effectiveToggle,
  glossaryModeLocks,
  mappingStatus,
  offsetMapping,
  selectedMapping,
  unpairedWarningText,
  validatePair,
  type AutoMapping,
} from "./glossaryFiles";

describe("glossary mode locks", () => {
  it("forces auto-mapping by mode and fuzzy only in Off (Fuzzy Mapping)", () => {
    expect(glossaryModeLocks("balanced").append_glossary_auto_load).toEqual({ locked: true, value: true });
    expect(glossaryModeLocks("minimal").append_glossary_auto_load).toEqual({ locked: true, value: false });
    expect(glossaryModeLocks("legacy").append_glossary_auto_load).toEqual({ locked: false });
    expect(glossaryModeLocks("off_fuzzy_automap").fuzzy_auto_mapping).toEqual({ locked: true, value: true });
    expect(glossaryModeLocks("off_fuzzy_automap").fuzzy_auto_mapping_threshold.locked).toBe(false);
    expect(glossaryModeLocks("off").fuzzy_auto_mapping_threshold.locked).toBe(true);
    expect(effectiveToggle({ locked: false }, false, true)).toBe(false);
    expect(effectiveToggle({ locked: true, value: true }, false, false)).toBe(true);
  });
});

describe("parallel EPUB mapping", () => {
  const auto: AutoMapping[] = [
    { raw_index: 0, translated_index: null, strategy: "Unmatched", auto_offset: 0 },
    { raw_index: 1, translated_index: 0, strategy: "Auto offset +1", auto_offset: 1 },
    { raw_index: 2, translated_index: 1, strategy: "Auto offset +1", auto_offset: 1 },
  ];

  it("shifts the automatic rows by the offset", () => {
    expect(offsetMapping(auto, 0, [false, false])).toEqual([
      [-1, "Unmatched"],
      [0, "Auto offset +1"],
      [1, "Auto offset +1"],
    ]);
    expect(offsetMapping(auto, -1, [false, true])).toEqual([
      [-1, "Offset -1 (unmapped)"],
      [-1, "Special file — Unmapped"],
      [-1, "Offset -1 (unmapped)"],
    ]);
  });

  it("reports status, unpaired files and checks like the dialog", () => {
    const mapping = selectedMapping([-1, 0, 1]);
    expect(mapping).toEqual([[1, 0], [2, 1]]);
    expect(mappingStatus(mapping, 0, auto, 3, 3).text).toBe("2 mapped • auto offset +1 • 1 raw unmatched • 1 translated unused");
    expect(mappingStatus([[0, 1], [1, 1]], 2, auto, 2, 2)).toEqual({
      text: "2 mapped • offset +2 • 1 translated unused • 1 duplicate assignment(s)",
      duplicates: 1,
    });
    expect(unpairedWarningText(mapping, 3, 3)).toContain("2 HTML file(s) are not part of a mapped pair");
    const base = {
      loading: false,
      rawPath: "/a.epub",
      translatedPath: "/b.epub",
      rawCount: 3,
      translatedCount: 3,
      wrapperPrompt: "{raw_text}{translated_text}",
      systemPrompt: "x",
      mapping,
    };
    expect(validatePair(base)).toBeNull();
    expect(validatePair({ ...base, translatedPath: "/A.epub" })?.[0]).toBe("Two EPUBs Required");
    expect(validatePair({ ...base, wrapperPrompt: "{raw_text}" })?.[0]).toBe("Wrapper Placeholders Required");
    expect(validatePair({ ...base, mapping: [[0, 1], [1, 1]] })?.[0]).toBe("Duplicate Mapping");
  });
});
