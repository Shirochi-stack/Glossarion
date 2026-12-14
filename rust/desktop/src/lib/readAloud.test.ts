import { describe, expect, it } from "vitest";
import { buildQueue, MAX_CLIP_CHARS, splitClip } from "./readAloud";

describe("splitClip", () => {
  it("keeps short text as one clip", () => {
    expect(splitClip("Hello  there.\n World.")).toEqual(["Hello there. World."]);
    expect(splitClip("   ")).toEqual([]);
  });

  it("packs whole sentences under the limit", () => {
    const text = "One two three. Four five six. Seven eight nine.";
    expect(splitClip(text, 20)).toEqual(["One two three.", "Four five six.", "Seven eight nine."]);
  });

  it("cuts a sentence longer than the limit at a space", () => {
    const long = Array.from({ length: 60 }, () => "word").join(" ");
    const clips = splitClip(long, 50);
    expect(clips.length).toBeGreaterThan(1);
    expect(clips.every((c) => c.length <= 50)).toBe(true);
    expect(clips.join(" ")).toBe(long);
  });

  it("never exceeds the default clip size", () => {
    const text = "Sentence number one is here. ".repeat(200);
    expect(splitClip(text).every((c) => c.length <= MAX_CLIP_CHARS)).toBe(true);
  });
});

describe("buildQueue", () => {
  it("skips images and empty blocks and remembers the block index", () => {
    const q = buildQueue([
      { kind: "heading", text: "Chapter 1" },
      { kind: "img" },
      { kind: "para", text: "First." },
      { kind: "para", text: "" },
      { kind: "para", text: "Second." },
    ]);
    expect(q).toEqual([
      { block: 0, text: "Chapter 1" },
      { block: 2, text: "First." },
      { block: 4, text: "Second." },
    ]);
  });

  it("can start from a later block", () => {
    const q = buildQueue([{ kind: "para", text: "A." }, { kind: "para", text: "B." }], 1);
    expect(q).toEqual([{ block: 1, text: "B." }]);
  });
});
