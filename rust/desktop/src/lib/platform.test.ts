import { describe, expect, it } from "vitest";
import { setShowCmd, showCmdEnabled } from "./platform";

describe("Show CMD", () => {
  it("is off unless the user turned it on, like Glossarion", () => {
    expect(showCmdEnabled({})).toBe(false);
    expect(showCmdEnabled({ show_cmd: null })).toBe(false);
    expect(showCmdEnabled({ show_cmd: false })).toBe(false);
    expect(showCmdEnabled({ show_cmd: true })).toBe(true);
  });

  it("does nothing outside the desktop app", async () => {
    await expect(setShowCmd(true)).resolves.toBeUndefined();
  });
});
