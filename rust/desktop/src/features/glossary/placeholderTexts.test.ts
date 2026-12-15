import { describe, expect, it } from "vitest";
import { nextUnusedCondition, placeholderStatus, resetPlaceholder, savePlaceholder, storedConditions, storedTexts } from "./placeholderTexts";

const names = ["example", "relations_instruction", "gender_instruction"];
const example = { name: "example", default: "Example: x", default_conditions: ["!description"] };

describe("glossary_placeholder_texts as PySide6's Placeholder Text dialog stores it", () => {
  it("stores only texts and conditions that differ from the built-in ones", () => {
    expect(savePlaceholder({}, names, example, "Example: x", ["!description"])).toEqual({});
    expect(savePlaceholder({}, names, example, "Mine", ["!description"])).toEqual({ example: "Mine" });
    expect(savePlaceholder({}, names, example, "Example: x", [])).toEqual({ "@conditions": { example: [] } });
  });

  it("keeps the other placeholders and drops unknown condition names", () => {
    const stored = { gender_instruction: "G", "@conditions": { gender_instruction: ["gender_types", "relations"], bogus: ["x"] } };
    expect(savePlaceholder(stored, names, example, "Mine", ["!description", "gender_context"])).toEqual({
      gender_instruction: "G",
      example: "Mine",
      "@conditions": { gender_instruction: ["gender_types", "relations"], example: ["!description", "gender_context"] },
    });
    expect(resetPlaceholder(stored, names, "gender_instruction")).toEqual({});
  });

  it("reads a stored JSON string too", () => {
    const raw = JSON.stringify({ example: "E", "@conditions": { example: ["description"] } });
    expect(storedTexts(raw)).toEqual({ example: "E" });
    expect(storedConditions(raw, names)).toEqual({ example: ["description"] });
  });

  it("says what is edited and unsaved, and adds an unused condition", () => {
    expect(placeholderStatus({ stored: false, conditionsEdited: false, unsaved: false })).toBe("Default text");
    expect(placeholderStatus({ stored: true, conditionsEdited: true, unsaved: true })).toBe("Edited, edited conditions (unsaved changes)");
    expect(nextUnusedCondition(["description", "!description", "gender_types"], ["!description"])).toBe("gender_types");
    expect(nextUnusedCondition(["description", "!description"], ["description"])).toBeNull();
  });
});
