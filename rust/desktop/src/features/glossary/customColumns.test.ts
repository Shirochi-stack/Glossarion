import { describe, expect, it } from "vitest";
import { customColumnNames, extraDirty, extraDraft, extraToSave } from "./customColumns";

describe("glossary custom columns", () => {
  it("shows every configured column but description, once", () => {
    expect(customColumnNames(["description", "power", " Rank ", "Description", "power", ""])).toEqual(["power", "Rank"]);
    expect(customColumnNames(undefined)).toEqual([]);
  });

  it("edits the configured columns and keeps the other stored values", () => {
    const stored = { power: "Fire", old: "kept" };
    const draft = extraDraft(["power", "rank"], stored);
    expect(draft).toEqual({ power: "Fire", rank: "" });
    expect(extraDirty(draft, stored)).toBe(false);
    draft.rank = " S ";
    draft.power = "";
    expect(extraDirty(draft, stored)).toBe(true);
    expect(extraToSave(draft, stored)).toEqual({ old: "kept", rank: "S" });
  });
});
