import { describe, expect, it } from "vitest";
import { shouldSkipStartupCheck } from "../updates/UpdatePanel";
import { formatExpiry } from "./CloudSharingPanel";

describe("cloud and sharing helpers", () => {
  it("formats the Send expiry choices", () => {
    expect(formatExpiry(300)).toBe("5 min");
    expect(formatExpiry(3600)).toBe("1 hour");
    expect(formatExpiry(86400)).toBe("1 day");
    expect(formatExpiry(3 * 86400)).toBe("3 days");
  });

  it("checks for updates on startup unless auto_update_check is turned off", () => {
    expect(shouldSkipStartupCheck({})).toBe(false);
    expect(shouldSkipStartupCheck({ auto_update_check: true })).toBe(false);
    expect(shouldSkipStartupCheck({ auto_update_check: false })).toBe(true);
  });
});
