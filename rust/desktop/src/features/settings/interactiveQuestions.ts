/** The questions before Interactive Images' paid work (the texts of interactive_images_core.py, the same in every GUI). */
export const EXPAND_STYLE_LABEL = "✨ Expand Art style reference";
export const EXPAND_STYLE_TIP =
  "Draw new pictures, each with over 8 new characters, in the art style of the selected picture and add them to your expanded references";
export const EXPAND_STYLE_TITLE = "Expand Art style reference";
export const EXPAND_STYLE_QUESTION =
  "Draw new pictures, each with over 8 new characters, in the art style of the selected reference?\n\n"
  + "Each picture is 1 image request to your image model. The new pictures are added to your expanded references, which take turns as the art style.";
/** The question's number field: how many pictures (each its own request). */
export const EXPAND_STYLE_COUNT = { label: "Pictures to draw:", max: 20 };
export const expandStyleWorking = (count: number): string =>
  count > 1 ? `✨ Drawing ${count} expanded art style references…` : "✨ Drawing the expanded art style reference…";

export const CREATE_SHEET_LABEL = "📋 Create Reference sheet";
export const CREATE_SHEET_TIP = "Pick a picture of a character and draw a reference sheet of it for your expanded references";
export const CREATE_SHEET_TITLE = "Create Reference sheet";
export const createSheetQuestion = (file: string): string =>
  `Create a reference sheet of the character in this picture?\n\n${file}\n\n`
  + "This sends 1 image request to your image model. The sheet is added to your expanded references.";
export const CREATE_SHEET_WORKING = "📋 Drawing the reference sheet…";
/** `alone`: it is the only expanded reference, so it is ticked already. */
export const createSheetDone = (alone: boolean): string =>
  `The reference sheet is in your expanded references${alone ? ", in rotation." : ". Tick it there to use it in the rotation."}`;

/** 📋 Create reference sheet… of a card's own pictures (its menu, the viewer, after Replace art). */
export const CARD_SHEET_LABEL = "📋 Create reference sheet…";
export const CARD_SHEET_TIP = "Draw a reference sheet from this picture; it takes the picture's place (◀ Previous brings it back)";
export const CARD_SHEET_TITLE = "Create reference sheet";
export const cardSheetQuestion = (name: string, count: number): string => (count === 1
  ? `Create a reference sheet from this picture of ${name}?\n\n`
    + "This sends 1 image request to your image model. The sheet replaces the picture; ◀ Previous brings it back."
  : `Create a reference sheet from each of these ${count} pictures of ${name}?\n\n`
    + `This sends ${count} image requests to your image model. The sheets replace the pictures; ◀ Previous brings them back.`);
export const CARD_SHEET_CROP_TITLE = "Crop the picture";
export const CARD_SHEET_CROP_HINT = "Crop the picture first, or keep all of it.";

export const EXPAND_STYLE_DONE = "The new picture is in your expanded references, in rotation.";

export const GENERATE_REFERENCES_TITLE = "Generate references";
export type ReferenceChoice = "profile" | "art" | "both";
/** The ▾ of Generate all missing. */
export const REFERENCE_CHOICES: Array<{ id: ReferenceChoice; label: string; tip: string }> = [
  { id: "profile", label: "Profiles only (review first)",
    tip: "Write the missing profiles, then stop: read and edit them in the Characters tab before any picture is drawn" },
  { id: "art", label: "Art from profiles",
    tip: "Draw the missing reference pictures from the profiles (a profile is written first only for a character that has none)" },
  { id: "both", label: "Profiles + art", tip: "Write the missing profiles and draw the missing reference pictures" },
];

export function generateReferencesQuestion(choice: ReferenceChoice): string {
  if (choice === "profile") {
    return "Write the missing character profiles of this book?\n\nThis sends text requests to your text model. Written profiles are kept.";
  }
  if (choice === "art") {
    return "Draw the missing reference pictures of this book?\n\nThis sends image requests to your image model. Your own art is kept.";
  }
  return "Write the missing character profiles and draw the missing reference pictures of this book?\n\n"
    + "This sends text and image requests to your models. Your own art and written profiles are kept.";
}

export const BUILD_PENDING_TITLE = "Build pending";
/** `characters`: whose missing profile or reference picture the run makes first; "" when there is nothing to make. */
export function buildPendingQuestion(chapters: number, characters = 0): string {
  const who = `${characters} character${characters === 1 ? "" : "s"}`;
  let text: string;
  if (chapters > 0) {
    text = `Make the pictures of ${chapters} pending chapter${chapters === 1 ? "" : "s"}?`;
    if (characters > 0) text += `\n\nThe missing profiles and reference pictures of ${who} are made first.`;
  } else if (characters > 0) {
    text = `No chapter is pending. Make the missing profiles and reference pictures of ${who}?`;
  } else return "";
  return `${text}\n\nThis sends text and image requests to your models.`;
}

/** Title and question of the ticked characters' job; `edited`: those whose profile is your own text; `versions`: new versions of the art of each. */
export function regenerateSelectedCharactersQuestion(step: string, count: number, edited: string[] = [], versions = 1): { title: string; message: string } {
  const [profile, art] = [step !== "art", step !== "profile"];
  const who = count === 1 ? "the selected character" : `the ${count} selected characters`;
  const each = art && versions > 1 ? `, ${versions} versions each?` : "?";
  const lines = [
    profile && art ? `Write new profiles and draw new art for ${who}${each}` : profile ? `Write new profiles for ${who}?` : `Draw new art for ${who}${each}`,
    `This sends ${[profile && "text", art && "image"].filter(Boolean).join(" and ")} requests to your ${profile && art ? "models" : profile ? "text model" : "image model"}.`,
  ];
  if (profile && edited.length) {
    lines.push(`${edited.length} of these profiles ${edited.length === 1 ? "is" : "are"} your own text and will be replaced: `
      + `${edited.slice(0, 5).join(", ")}${edited.length > 5 ? "…" : ""}`);
  }
  if (art) lines.push("The art they have now stays available as a version; your own pictures are kept.");
  return { title: `Regenerate ${[profile && "profiles", art && "art"].filter(Boolean).join(" and ")}`, message: lines.join("\n\n") };
}
