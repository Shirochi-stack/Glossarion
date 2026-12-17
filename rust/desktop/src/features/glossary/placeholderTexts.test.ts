import { describe, expect, it } from "vitest";
import {
  nextUnusedCondition,
  placeholderStatus,
  resetPlaceholder,
  savePlaceholder,
  setInteractivePlaceholderText,
  storedConditions,
  storedTexts,
} from "./placeholderTexts";

describe("interactive_images_placeholder_texts as PySide6's set_placeholder_text stores it", () => {
  const iiNames = ["gender_male", "reference_line", "narrator_line"];
  it("stores known names only and leaves out a text equal to the built-in one", () => {
    const male = { name: "gender_male", default: "male" };
    expect(setInteractivePlaceholderText({ narrator_line: "N", bogus: "x", gender_male: 3 }, iiNames, male, "man")).toEqual([
      "interactive_images_placeholder_texts",
      { narrator_line: "N", gender_male: "man" },
    ]);
    expect(setInteractivePlaceholderText({ gender_male: "man" }, iiNames, male, "male")).toEqual(["interactive_images_placeholder_texts", {}]);
    expect(setInteractivePlaceholderText(undefined, iiNames, male, "")).toEqual(["interactive_images_placeholder_texts", { gender_male: "" }]);
  });
  it("writes reference_line to its own key", () => {
    expect(setInteractivePlaceholderText({}, iiNames, { name: "reference_line", default: "d" }, "Ref {n}")).toEqual([
      "interactive_images_reference_line",
      "Ref {n}",
    ]);
  });
});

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
