// Review prompt profiles (review_generator.py `ReviewPromptProfiles` on prompt_profiles.PromptSetProfiles):
// each profile holds the review prompt ("system") and the Full Review Mode final prompt ("final").
// Config: review_prompt_profiles {name: {system, final}} (built-ins first), active_review_prompt_profile,
// and the mirrors review_system_prompt / review_final_prompt (the active profile's stripped texts).

export interface ReviewTexts {
  system: string;
  final: string;
}

export interface BuiltinReviewProfile extends ReviewTexts {
  name: string;
}

export interface ReviewProfilesState {
  /** Every profile in order: the built-ins (Default, On-device), then the user's. */
  profiles: Record<string, ReviewTexts>;
  order: string[];
  active: string;
}

export const DEFAULT_PROFILE = "Default";
export const MIGRATED_PROFILE = "My review prompt";
const NEW_PROFILE_PATTERN = (n: number) => `New Profile #${n}`;

const isDefault = (name: string) => name.trim().toLowerCase() === DEFAULT_PROFILE.toLowerCase();
const str = (v: unknown) => (typeof v === "string" ? v : "");

function textsOf(value: unknown, fallback: ReviewTexts): ReviewTexts {
  if (!value || typeof value !== "object" || Array.isArray(value)) return { system: fallback.system, final: fallback.final };
  const o = value as Record<string, unknown>;
  return {
    system: "system" in o ? str(o.system) : fallback.system,
    final: "final" in o ? str(o.final) : fallback.final,
  };
}

const same = (a: ReviewTexts, b: ReviewTexts) => a.system.trim() === b.system.trim() && a.final.trim() === b.final.trim();

/**
 * `ensure_review_prompt_profiles`: the stored profiles (built-ins always there, edited built-in texts kept)
 * and a valid active name. A config without profiles is migrated as PySide6 does it once: the mirrors'
 * texts select the built-in with the same texts, or become the user profile "My review prompt".
 */
export function loadReviewProfiles(config: Record<string, unknown>, builtins: BuiltinReviewProfile[]): ReviewProfilesState {
  const def = builtins.find((b) => b.name === DEFAULT_PROFILE) ?? { name: DEFAULT_PROFILE, system: "", final: "" };
  const stored = config.review_prompt_profiles;
  const storedObj = stored && typeof stored === "object" && !Array.isArray(stored) ? (stored as Record<string, unknown>) : null;
  const profiles: Record<string, ReviewTexts> = {};
  const order: string[] = [];
  for (const b of builtins) {
    profiles[b.name] = textsOf(storedObj?.[b.name], b);
    order.push(b.name);
  }
  for (const [name, texts] of Object.entries(storedObj ?? {})) {
    if (name.trim() && !(name in profiles) && !isDefault(name) && texts && typeof texts === "object" && !Array.isArray(texts)) {
      profiles[name] = textsOf(texts, def);
      order.push(name);
    }
  }
  let active = str(config.active_review_prompt_profile);
  if (!storedObj) {
    // review_profile_for_prompts: empty mirrors mean the Default texts
    const texts = {
      system: str(config.review_system_prompt).trim() || def.system,
      final: str(config.review_final_prompt).trim() || def.final,
    };
    const match = order.find((name) => {
      const shipped = builtins.find((b) => b.name === name);
      return (shipped && same(texts, shipped)) || same(texts, profiles[name]);
    });
    if (match) active = match;
    else {
      let name = MIGRATED_PROFILE;
      for (let n = 2; name in profiles; n++) name = `${MIGRATED_PROFILE} ${n}`;
      profiles[name] = texts;
      order.push(name);
      active = name;
    }
  }
  if (!(active in profiles)) active = DEFAULT_PROFILE;
  return { profiles, order, active };
}

/** What every profile action writes: the profiles, the active name and the mirrors. */
export function reviewProfilesConfig(state: ReviewProfilesState): Record<string, unknown> {
  const profiles: Record<string, ReviewTexts> = {};
  for (const name of state.order) profiles[name] = { ...state.profiles[name] };
  const active = state.profiles[state.active] ?? { system: "", final: "" };
  return {
    review_prompt_profiles: profiles,
    active_review_prompt_profile: state.active,
    review_system_prompt: active.system.trim(),
    review_final_prompt: active.final.trim(),
  };
}

const clean = (t: ReviewTexts): ReviewTexts => ({ system: t.system.trim(), final: t.final.trim() });

/** An edit in the review or final prompt editor goes into the selected profile (`stage`). The text is kept
 *  as typed (a trailing space must survive the next keystroke); the mirrors and every run use it stripped. */
export function stageReviewTexts(state: ReviewProfilesState, texts: ReviewTexts): ReviewProfilesState {
  return { ...state, profiles: { ...state.profiles, [state.active]: { ...texts } } };
}

export function selectReviewProfile(state: ReviewProfilesState, name: string): ReviewProfilesState | null {
  const n = isDefault(name) ? DEFAULT_PROFILE : name.trim();
  return n in state.profiles ? { ...state, active: n } : null;
}

/** + New: an empty "New Profile #n", selected. */
export function newReviewProfile(state: ReviewProfilesState): ReviewProfilesState {
  let n = 1;
  while (NEW_PROFILE_PATTERN(n) in state.profiles) n++;
  const name = NEW_PROFILE_PATTERN(n);
  return { profiles: { ...state.profiles, [name]: { system: "", final: "" } }, order: [...state.order, name], active: name };
}

export type ProfileOutcome = { state: ReviewProfilesState } | { error: { title: string; text: string } };

/** Save under the (edited) name: a new name renames a user profile and copies a built-in. */
export function saveReviewProfile(
  state: ReviewProfilesState,
  name: string,
  texts: ReviewTexts,
  builtinNames: string[],
): ProfileOutcome {
  const target = name.trim();
  const active = state.active;
  const text = clean(texts);
  const isBuiltin = (n: string) => builtinNames.includes(n) || isDefault(n);
  if (isBuiltin(active) && !isDefault(active) && target && target !== active && !isDefault(target) && !(target in state.profiles)) {
    // a built-in keeps its name: saving it under another name saves a copy
    return { state: { profiles: { ...state.profiles, [target]: text }, order: [...state.order, target], active: target } };
  }
  if (!target) return { error: { title: "Profile Name Required", text: "Enter a profile name before saving." } };
  if (isDefault(target) && !isDefault(active)) {
    return { error: { title: "Default Profile", text: "Default is reserved. Choose another profile name." } };
  }
  if (target in state.profiles && target !== active) {
    return { error: { title: "Profile Name Exists", text: "A profile with this name already exists. Choose another name." } };
  }
  if (isDefault(target)) {
    return { state: { ...state, profiles: { ...state.profiles, [DEFAULT_PROFILE]: text }, active: DEFAULT_PROFILE } };
  }
  if (target !== active && !isBuiltin(active)) {
    // rename in place, keeping the order
    const profiles: Record<string, ReviewTexts> = {};
    const order = state.order.map((n) => (n === active ? target : n));
    for (const n of state.order) profiles[n === active ? target : n] = n === active ? text : state.profiles[n];
    return { state: { profiles, order, active: target } };
  }
  const order = state.order.includes(target) ? state.order : [...state.order, target];
  return { state: { profiles: { ...state.profiles, [target]: text }, order, active: target } };
}

/** Delete a user profile: the first remaining user profile, else Default, is selected. */
export function deleteReviewProfile(state: ReviewProfilesState, name: string, builtinNames: string[]): ProfileOutcome {
  const n = name.trim();
  if (isDefault(n)) return { error: { title: "Default Profile", text: "The Default review prompt profile cannot be deleted." } };
  if (builtinNames.includes(n)) {
    return { error: { title: "Built-in Profile", text: `The built-in '${n}' review prompt profile cannot be deleted.` } };
  }
  if (!(n in state.profiles)) return { error: { title: "Profile Not Found", text: "Select an existing profile to delete." } };
  const profiles = { ...state.profiles };
  delete profiles[n];
  const order = state.order.filter((x) => x !== n);
  const next = order.find((x) => !isDefault(x)) ?? DEFAULT_PROFILE;
  return { state: { profiles, order, active: next } };
}

/** Reset a built-in profile (both prompts) to its shipped texts. */
export function resetReviewProfile(state: ReviewProfilesState, name: string, builtins: BuiltinReviewProfile[]): ProfileOutcome {
  const shipped = builtins.find((b) => b.name === (isDefault(name) ? DEFAULT_PROFILE : name.trim()));
  if (!shipped) return { error: { title: "Not a Built-in Profile", text: "Only built-in review prompt profiles can be reset." } };
  return { state: { ...state, profiles: { ...state.profiles, [shipped.name]: clean(shipped) } } };
}
