import { describe, expect, it } from "vitest";
import {
  deleteReviewProfile, loadReviewProfiles, newReviewProfile, resetReviewProfile, reviewProfilesConfig, saveReviewProfile,
  stageReviewTexts,
} from "./reviewProfiles";

const builtins = [
  { name: "Default", system: "D sys", final: "D fin" },
  { name: "On-device", system: "O sys", final: "O fin" },
];
const names = builtins.map((b) => b.name);

describe("review prompt profiles (review_generator.py)", () => {
  it("migrates the prompt mirrors once, like PySide6", () => {
    expect(loadReviewProfiles({}, builtins).active).toBe("Default");
    expect(loadReviewProfiles({ review_system_prompt: "O sys", review_final_prompt: "O fin" }, builtins).active).toBe("On-device");
    const mine = loadReviewProfiles({ review_system_prompt: "Mine" }, builtins);
    expect(mine.active).toBe("My review prompt");
    expect(mine.profiles["My review prompt"]).toEqual({ system: "Mine", final: "D fin" });
    expect(mine.order).toEqual(["Default", "On-device", "My review prompt"]);
  });

  it("keeps stored profiles and edited built-ins; an unknown active name is Default", () => {
    const s = loadReviewProfiles({
      review_prompt_profiles: { "On-device": { system: "edited" }, Mine: { system: "m", final: "f" }, default: { system: "x" } },
      active_review_prompt_profile: "Gone",
    }, builtins);
    expect(s.order).toEqual(["Default", "On-device", "Mine"]);
    expect(s.profiles["On-device"]).toEqual({ system: "edited", final: "O fin" });
    expect(s.active).toBe("Default");
  });

  it("writes the profiles, the active name and the stripped mirrors", () => {
    const s = stageReviewTexts(loadReviewProfiles({}, builtins), { system: " typed ", final: "D fin" });
    expect(reviewProfilesConfig(s)).toEqual({
      review_prompt_profiles: { Default: { system: " typed ", final: "D fin" }, "On-device": { system: "O sys", final: "O fin" } },
      active_review_prompt_profile: "Default",
      review_system_prompt: "typed",
      review_final_prompt: "D fin",
    });
  });

  it("New, Save (rename / copy a built-in / errors), Delete and Reset", () => {
    let s = newReviewProfile(loadReviewProfiles({}, builtins));
    expect(s.active).toBe("New Profile #1");
    expect(newReviewProfile(s).active).toBe("New Profile #2");

    const renamed = saveReviewProfile(s, "Short", { system: "a", final: "b" }, names);
    expect("state" in renamed && renamed.state.order).toEqual(["Default", "On-device", "Short"]);

    s = { ...s, active: "On-device" };
    const copy = saveReviewProfile(s, "Tiny", { system: "t", final: "u" }, names);
    expect("state" in copy && copy.state.profiles["On-device"]).toEqual({ system: "O sys", final: "O fin" });
    expect("state" in copy && copy.state.active).toBe("Tiny");

    expect(saveReviewProfile(s, "", { system: "", final: "" }, names)).toEqual({
      error: { title: "Profile Name Required", text: "Enter a profile name before saving." },
    });
    expect("error" in saveReviewProfile({ ...s, active: "New Profile #1" }, "default", { system: "", final: "" }, names)).toBe(true);
    expect("error" in deleteReviewProfile(s, "On-device", names)).toBe(true);

    const del = deleteReviewProfile(s, "New Profile #1", names);
    expect("state" in del && del.state.active).toBe("On-device");

    const edited = stageReviewTexts(s, { system: "changed", final: "x" });
    const reset = resetReviewProfile(edited, "On-device", builtins);
    expect("state" in reset && reset.state.profiles["On-device"]).toEqual({ system: "O sys", final: "O fin" });
    expect("error" in resetReviewProfile(s, "New Profile #1", builtins)).toBe(true);
  });
});
