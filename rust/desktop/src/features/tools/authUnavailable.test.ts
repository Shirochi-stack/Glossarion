import { describe, expect, it } from "vitest";
import { AUTHARENA_UNAVAILABLE, authUnavailableReason } from "./authUnavailable";

describe("authUnavailableReason", () => {
  it("disables autharena with its reason", () => {
    expect(authUnavailableReason("autharena")).toBe(AUTHARENA_UNAVAILABLE);
    expect(AUTHARENA_UNAVAILABLE).toContain("LMArenaBridge");
  });
  it("leaves working sign-in routes enabled", () => {
    for (const adapter of ["authgem", "antigravity", "authza", "ocagy", "search_gemini"]) {
      expect(authUnavailableReason(adapter)).toBeUndefined();
    }
  });
});