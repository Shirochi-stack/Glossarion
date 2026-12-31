//! Interactive Images: pictures drawn into a translated book, as PySide6 does it
//! (`src/interactive_images_core.py`, `src/interactive_images_runner.py` and
//! `src/interactive_images_progress_core.py`).
//!
//! Per translated chapter: the text model plans where pictures go (the planner prompt with the
//! numbered paragraphs) -> the plan is placed with placeholder image sources -> the visible text is
//! checked -> the image model draws each picture (with the characters' reference images) -> the
//! figures of failed pictures are dropped -> the text is checked again -> the chapter file is
//! rewritten. A chapter file is only rewritten when its visible text is exactly the same as before;
//! a rerun first strips Glossarion's earlier insertions, and pictures keep fixed names
//! (`Interactive_Images/Glossarion_ch012_1.png`).
//!
//! Before the chapters, a run writes the profile and draws the reference picture of every selected
//! character that has none (`interactive_images_reference_auto`).
//!
//! Nothing is added to any request beyond what the prompts and their placeholders expand to.

use crate::dispatch::{
    build_context_rotators, dispatch_completion, resolve_api_key_for_provider, ContextRotators,
    DispatchContext,
};
use crate::events::EventBus;
use crate::manga_cloud::{find_image, multipart_body, FoundImage};
use anyhow::{anyhow, Result};
use base64::Engine as _;
use futures::StreamExt;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::BookRecord;
use glossarion_core::glossary::{GlossaryStore, GlossaryTerm};
use glossarion_core::glossary_output::EntryTypeConfig;
use glossarion_core::progress::ProgressStore;
use glossarion_providers::{
    media_output::chat_route_picture, AdapterKind, ChatMessage, CompletionRequest, ImageAttachment, KeyContext, ProviderManifest,
    ProviderRegistry,
};
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tokio_util::sync::CancellationToken;

// ---------------------------------------------------------------------------------------------
// Names and paths
// ---------------------------------------------------------------------------------------------

pub const INTERACTIVE_FOLDER: &str = "Interactive_Images";
pub const PROGRESS_FILENAME: &str = "interactive_images_progress.json";
pub const REFERENCES_FILENAME: &str = "references.json";
pub const REFERENCES_SUBFOLDER: &str = "references";
pub const IMAGE_PREFIX: &str = "Glossarion_";
pub const MAX_IMAGES_PER_CHAPTER: usize = 10;
pub const MAX_REFERENCES: i64 = 14;
pub const MAX_IMAGE_WORKERS: usize = 16;
pub const MAX_REFERENCE_CHARACTERS: i64 = 200;
pub const MAX_PROFILE_PASSAGES: i64 = 60;
/// Reference sheets per character / sheets sent per character: 1..12.
pub const MAX_REFERENCE_SHEETS: i64 = 12;
pub const RESOLUTIONS: [&str; 3] = ["1K", "2K", "4K"];
/// The ratios a picture can have; `auto` picks one of the ticked `interactive_images_aspect_choices`.
pub const ASPECT_CHOICES: [&str; 8] = ["1:1", "3:4", "4:3", "2:3", "3:2", "9:16", "16:9", "21:9"];
pub const DEFAULT_ASPECT_CHOICES: [&str; 4] = ["1:1", "3:4", "4:3", "16:9"];
pub const SUBJECTS: [&str; 3] = ["characters", "backgrounds", "both"];
pub const REFERENCE_MODES: [&str; 3] = ["characters", "all", "custom"];
pub const DEFAULT_ART_STYLE: &str = "Anime illustration";
/// The art style default before 9.15.33: "clean line art, cel shading" contradicted an attached
/// art-style picture (PySide6 `OLD_DEFAULT_ART_STYLE`).
pub const OLD_DEFAULT_ART_STYLE: &str = "Anime illustration, clean line art, cel shading";
pub const DEFAULT_REFERENCE_LINE: &str = "Image {n}: {name}";
/// The reference sheet of a character is landscape: front, side and back views and a face
/// close-up side by side (an API parameter, not text).
pub const REFERENCE_ASPECT: &str = "3:2";
pub const NO_GLOSSARY_SKIP_REASON: &str = "no glossary character in this chapter";
pub const NO_AUTO_IMAGE_SKIP_REASON: &str = "Auto found no character to draw in this chapter";
pub const NO_REFERENCE_WARNING: &str =
    "This image model takes no reference images; characters are described by name only";
const STOPPED: &str = "Interactive Images stopped";
const PENDING_SRC: &str = "glx-pending-";

pub fn interactive_dir(output_dir: &Path) -> PathBuf {
    output_dir.join(INTERACTIVE_FOLDER)
}

pub fn progress_path(output_dir: &Path) -> PathBuf {
    interactive_dir(output_dir).join(PROGRESS_FILENAME)
}

pub fn references_path(output_dir: &Path) -> PathBuf {
    interactive_dir(output_dir).join(REFERENCES_FILENAME)
}

/// `Glossarion_ch012_1.png`: fixed names, so a rerun replaces the earlier pictures.
pub fn image_filename(chapter_position: usize, k: usize, ext: &str) -> String {
    let mut ext = ext.trim_start_matches('.').to_ascii_lowercase();
    if ext.is_empty() {
        ext = "png".into();
    }
    if ext == "jpeg" {
        ext = "jpg".into();
    }
    format!("{IMAGE_PREFIX}ch{chapter_position:03}_{k}.{ext}")
}

/// The `src` a chapter file (in the output folder) uses for one of Glossarion's pictures.
pub fn image_src(filename: &str) -> String {
    format!("{INTERACTIVE_FOLDER}/{filename}")
}

fn rx(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("valid built-in regex"))
}

fn generated_image_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(&CELL, r"(?i)^Glossarion_ch(\d+)_(\d+)\.(png|jpe?g|webp|gif)$")
}

/// The picture files of one chapter (by its position in the book) in `Interactive_Images/`.
pub fn chapter_images_on_disk(output_dir: &Path, position: usize) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(interactive_dir(output_dir)) {
        for entry in rd.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(c) = generated_image_re().captures(&name) {
                if c[1].parse::<usize>().ok() == Some(position) && entry.path().is_file() {
                    out.push(name);
                }
            }
        }
    }
    out.sort();
    out
}

// ---------------------------------------------------------------------------------------------
// Built-in prompt texts (PySide6 `prompt_defaults.py`, verbatim)
// ---------------------------------------------------------------------------------------------

pub const DEFAULT_PLANNER_PROMPT: &str = concat!(
    "You choose where illustrations go in a translated novel chapter.\n",
    "The chapter is below as numbered paragraphs, one per line: [n] text.\n",
    "Pick up to {images_per_chapter} moments worth illustrating.\n",
    "Pick moments that are simple to draw: one or two characters, standing or sitting, hands at rest or out of view; no hand-holding, touching, kneeling or bent-knee poses.\n",
    "{image_subjects}\n",
    "Characters in this book:\n",
    "{character_names}\n",
    "{priority_characters}\n",
    "Style classes you may assign to paragraphs:\n",
    "{css_classes}\n",
    "Reply with JSON only, in this shape:\n",
    "{\"images\":[{\"after_paragraph\":n,\"quote\":\"first words of paragraph n\",\"characters\":[\"name\"],\"prompt\":\"what the picture shows\"}],\"classes\":[{\"paragraph\":n,\"quote\":\"first words of paragraph n\",\"class\":\"class name\"}]}\n",
    "Use names from the character list. Do not rewrite the chapter.\n",
    "\n",
    "Chapter: {chapter_title}\n",
    "{paragraphs}"
);

pub const DEFAULT_IMAGE_SYSTEM_PROMPT: &str = "";

/// GIF mode: the request the video model gets for each scene (PySide6
/// `DEFAULT_INTERACTIVE_IMAGES_GIF_PROMPT`, verbatim; `interactive_images_gif_prompt` replaces it).
pub const DEFAULT_GIF_PROMPT: &str = concat!(
    "Animate this scene as a {duration}-second clip.\n",
    "Art style: {art_style}\n",
    "{scene_prompt}\n",
    "Characters: {characters}\n",
    "{reference_list}\n",
    "Show action and scenery only: no voiceover, narration, dialogue, music, subtitles or on-screen text. Characters never look at or face the camera (no fourth-wall breaks)."
);

pub const DEFAULT_IMAGE_PROMPT: &str = concat!(
    "Art style: {art_style}\n",
    "{scene_prompt}\n",
    "Simple, natural poses: standing or sitting, legs straight, hands relaxed with five fingers each and little detail, or out of frame. No hand-holding.\n",
    "Characters: {characters}\n",
    "{glossary_entries}\n",
    "{character_profiles}\n",
    "{reference_list}"
);

pub const DEFAULT_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator.\n",
    "{glossary_entry}\n",
    "{gender}\n",
    "{narrator}\n",
    "Passages from the novel that mention {character_name}:\n",
    "{passages}\n",
    "Reply with only this JSON object, filled in:\n",
    "{\"appearance\": {\"age\": \"\", \"hair\": \"\", \"eyes\": \"\", \"face\": \"\", \"build\": \"\", \"other\": \"\"}, \"outfits\": [{\"name\": \"\", \"clothes\": \"\", \"shoes\": \"\", \"accessories\": [\"\"], \"when\": \"\"}], \"accessories\": [{\"item\": \"\", \"worn_on\": \"\", \"when\": \"\"}], \"comment\": \"\"}\n",
    "Keep to what the passages and the glossary say. Write \"unspecified\" for any appearance detail they do not give. List every outfit they are known to wear in \"outfits\" (only outfits whose clothes the passages describe), the one they wear most often first: \"clothes\" and \"shoes\" describe it in full (an outfit that differs only in its shoes is an entry of its own), \"accessories\" names the accessories they wear with it, \"when\" says when they wear it. List each accessory once in \"accessories\" (masks, goggles, glasses, headbands, hats, earrings, jewellery, gloves, bags), with \"worn_on\" the body part (head, face, ears, neck, wrist, hand). A full-face mask or helmet is an accessory unless they always wear it. \"other\" is any other visible feature that identifies them at a glance; \"comment\" is anything else about the character."
);

/// The outfits profile default of 2026-12-18 (1232 characters), before "(only outfits whose clothes the
/// passages describe)"; a stored copy of it becomes the current default (PySide6 `ANY_OUTFITS_PROFILE_PROMPT`).
pub const ANY_OUTFITS_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator.\n",
    "{glossary_entry}\n",
    "{gender}\n",
    "{narrator}\n",
    "Passages from the novel that mention {character_name}:\n",
    "{passages}\n",
    "Reply with only this JSON object, filled in:\n",
    "{\"appearance\": {\"age\": \"\", \"hair\": \"\", \"eyes\": \"\", \"face\": \"\", \"build\": \"\", \"other\": \"\"}, \"outfits\": [{\"name\": \"\", \"clothes\": \"\", \"shoes\": \"\", \"accessories\": [\"\"], \"when\": \"\"}], \"accessories\": [{\"item\": \"\", \"worn_on\": \"\", \"when\": \"\"}], \"comment\": \"\"}\n",
    "Keep to what the passages and the glossary say. Write \"unspecified\" for any appearance detail they do not give. List every outfit they are known to wear in \"outfits\", the one they wear most often first: \"clothes\" and \"shoes\" describe it in full (an outfit that differs only in its shoes is an entry of its own), \"accessories\" names the accessories they wear with it, \"when\" says when they wear it. List each accessory once in \"accessories\" (masks, goggles, glasses, headbands, hats, earrings, jewellery, gloves, bags), with \"worn_on\" the body part (head, face, ears, neck, wrist, hand). A full-face mask or helmet is an accessory unless they always wear it. \"other\" is any other visible feature that identifies them at a glance; \"comment\" is anything else about the character."
);

/// The outfit / accessory sheet default of 2026-12-18 (490 characters), before "even where the attached sheet
/// wears something else"; a stored copy of it becomes the current default (PySide6
/// `PRIOR_REFERENCE_VARIANT_PROMPT`).
pub const PRIOR_REFERENCE_VARIANT_PROMPT: &str = concat!(
    "Art style: the attached first reference sheet of {character_name}\n",
    "Another reference sheet of {character_name}: the same character as the attached sheet, with the same face, hair, eyes, build and proportions, drawn the same way: full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text.\n",
    "Arms relaxed at the sides, legs straight, simple hands with five fingers each.\n",
    "Change only what this sheet wears: {sheet_outfit}\n",
    "{reference_list}"
);

/// The JSON shape line and the rules line of the profile default before the outfit reference
/// sheets: a saved profile prompt that still holds them gets the current ones
/// ([`upgrade_profile_outfit_lines`]; PySide6 `PRE_SHEETS_PROFILE_*_LINE`).
pub const PRE_SHEETS_PROFILE_JSON_LINE: &str = "{\"appearance\": {\"age\": \"\", \"hair\": \"\", \"eyes\": \"\", \"face\": \"\", \"build\": \"\", \"usual_outfit\": \"\", \"other_outfits\": \"\", \"accessories\": \"\", \"other\": \"\"}, \"comment\": \"\"}";
pub const PRE_SHEETS_PROFILE_RULES_LINE: &str = "Keep to what the passages and the glossary say. Write \"unspecified\" for any appearance detail they do not give. \"usual_outfit\" is what they wear most often; \"other_outfits\" lists the others and when they wear them. A full-face mask or helmet goes in \"other_outfits\" unless they always wear it. \"other\" is any other visible feature that identifies them at a glance; \"comment\" is anything else about the character.";

/// The one-paragraph profile default before the JSON one (PySide6 `PROSE_DEFAULT_PROFILE_PROMPT`).
const PROSE_DEFAULT_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator.\n{glossary_entry}\n{gender}\n",
    "Passages from the novel that mention {character_name}:\n{passages}\n",
    "Write one short paragraph: apparent age, hair, eyes, face, build, usual clothes and accessories, and anything ",
    "else that identifies them at a glance. Keep to what the passages and the glossary say."
);

/// The JSON profile default with the outfits and the {narrator} line, before full-face masks went
/// to other_outfits (PySide6 `OUTFITS_DEFAULT_PROFILE_PROMPT`).
const OUTFITS_DEFAULT_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator.\n{glossary_entry}\n{gender}\n{narrator}\n",
    "Passages from the novel that mention {character_name}:\n{passages}\n",
    "Reply with only this JSON object, filled in:\n",
    "{\"appearance\": {\"age\": \"\", \"hair\": \"\", \"eyes\": \"\", \"face\": \"\", \"build\": \"\", \"usual_outfit\": \"\", ",
    "\"other_outfits\": \"\", \"accessories\": \"\", \"other\": \"\"}, \"comment\": \"\"}\n",
    "Keep to what the passages and the glossary say. Write \"unspecified\" for any appearance detail they do not give. ",
    "\"usual_outfit\" is what they wear most often; \"other_outfits\" lists the others and when they wear them. ",
    "\"other\" is any other visible feature that identifies them at a glance; \"comment\" is anything else about the ",
    "character."
);

/// The first JSON profile default: one "clothing" detail for every outfit, no {narrator} line
/// (PySide6 `JSON_V1_DEFAULT_PROFILE_PROMPT`).
const JSON_V1_DEFAULT_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator.\n{glossary_entry}\n{gender}\n",
    "Passages from the novel that mention {character_name}:\n{passages}\n",
    "Reply with only this JSON object, filled in:\n",
    "{\"appearance\": {\"age\": \"\", \"hair\": \"\", \"eyes\": \"\", \"face\": \"\", \"build\": \"\", \"clothing\": \"\", \"accessories\": \"\", ",
    "\"other\": \"\"}, \"comment\": \"\"}\n",
    "Keep to what the passages and the glossary say. Write \"unspecified\" for any appearance detail they do not give. ",
    "\"other\" is any other visible feature that identifies them at a glance; \"comment\" is anything else about the ",
    "character."
);

pub const DEFAULT_REFERENCE_PROMPT: &str = concat!(
    "Art style: {art_style}\n",
    "Character reference sheet of {character_name}: the same character drawn full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text. Every view shows the same character with the same details: the close-up adds nothing the other views do not show.\n",
    "Arms relaxed at the sides, legs straight, simple hands with five fingers each.\n",
    "Face visible: no full-face mask or helmet unless the profile says they always wear one. A woman or girl wears a short skirt rather than trousers, jeans or a long skirt, with bare legs (no socks, stockings or tights), unless the profile says otherwise.\n",
    "{glossary_entry}\n",
    "Appearance: {character_profile}\n",
    "This sheet: {sheet_outfit}\n",
    "{reference_list}"
);

/// The other reference sheets of a character (one per outfit / accessory variant): drawn from the
/// sheet named in `{reference_list}`, the only image attached (PySide6
/// `DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT`, verbatim).
pub const DEFAULT_REFERENCE_VARIANT_PROMPT: &str = concat!(
    "Art style: the attached first reference sheet of {character_name}\n",
    "Another reference sheet of {character_name}: the same character as the attached sheet, with the same face, hair, eyes, build and proportions, drawn the same way: full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text.\n",
    "Arms relaxed at the sides, legs straight, simple hands with five fingers each.\n",
    "Change only what this sheet wears, even where the attached sheet wears something else: {sheet_outfit}\n",
    "{reference_list}"
);

/// The reference sheet of a glossary entry that is not a character (an item, a place...): Auto Expand
/// Profiles and a card's Generate art draw it from the glossary description and its object profile
/// (`{character_profile}`; PySide6 `DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT`, the owner's 418
/// character text verbatim).
pub const DEFAULT_OBJECT_REFERENCE_PROMPT: &str = concat!(
    "Art style: {art_style}\n",
    "Object reference sheet of {character_name}: the same object drawn from the front, side and back, plus a close-up of its details, plain light background, no people, no text. Every view shows the same object with the same details. It is a thing, not a character: no face, eyes, arms or legs unless its description says it has them.\n",
    "{glossary_entry}\n",
    "Appearance: {character_profile}\n",
    "{reference_list}"
);

/// The object reference sheet default of the first Auto Expand Profiles pass (285 characters: no "thing, not a
/// character" sentence and no `{character_profile}` line); a stored copy of it becomes the current default
/// (PySide6 `OLD_OBJECT_REFERENCE_PROMPT`).
pub const OLD_OBJECT_REFERENCE_PROMPT: &str = concat!(
    "Art style: {art_style}\n",
    "Object reference sheet of {character_name}: the same object drawn from the front, side and back, plus a close-up of its details, plain light background, no people, no text. Every view shows the same object with the same details.\n",
    "{glossary_entry}\n",
    "{reference_list}"
);

/// The profile of a glossary entry that is not a character (its entry type has no gender field): what it looks
/// like, from the passages that mention it. Its "type" is Object, or Other for something that cannot be drawn:
/// Other marks the entry "Not a visible thing" and keeps its "comment" (PySide6
/// `DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT`, the owner's 726 character text of 2026-12-21 verbatim).
pub const DEFAULT_OBJECT_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n",
    "{glossary_entry}\n",
    "Passages from the novel that mention {character_name}:\n",
    "{passages}\n",
    "Reply with only this JSON object, filled in:\n",
    "{\"type\": \"Object\", \"appearance\": {\"shape\": \"\", \"size\": \"\", \"materials\": \"\", \"colours\": \"\", \"details\": \"\"}, \"comment\": \"\"}\n",
    "If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, reply instead with only {\"type\": \"Other\", \"comment\": \"\"}, the comment filled in.\n",
    "Keep to what the passages and the glossary say. Write \"unspecified\" for any detail they do not give. \"details\" is any visible feature that identifies it at a glance; \"comment\" is anything else about it."
);

/// The object profile default of 2026-12-20 (720 characters, before the profile's "type" field: the not-visible
/// reply was {"appearance": "unspecified", ...}); a stored copy of it becomes the current default (PySide6
/// `UNTYPED_OBJECT_PROFILE_PROMPT`).
pub const UNTYPED_OBJECT_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n",
    "{glossary_entry}\n",
    "Passages from the novel that mention {character_name}:\n",
    "{passages}\n",
    "Reply with only this JSON object, filled in:\n",
    "{\"appearance\": {\"shape\": \"\", \"size\": \"\", \"materials\": \"\", \"colours\": \"\", \"details\": \"\"}, \"comment\": \"\"}\n",
    "If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, reply instead with only {\"appearance\": \"unspecified\", \"comment\": \"\"}, the comment filled in.\n",
    "Keep to what the passages and the glossary say. Write \"unspecified\" for any detail they do not give. \"details\" is any visible feature that identifies it at a glance; \"comment\" is anything else about it."
);

/// A draft of the current default that never shipped (690 characters: "appearance": "unspecified" written into the
/// one JSON object); a stored copy of it becomes the current default too (PySide6 `DRAFT_OBJECT_PROFILE_PROMPT`).
pub const DRAFT_OBJECT_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n",
    "{glossary_entry}\n",
    "Passages from the novel that mention {character_name}:\n",
    "{passages}\n",
    "Reply with only this JSON object, filled in:\n",
    "{\"appearance\": {\"shape\": \"\", \"size\": \"\", \"materials\": \"\", \"colours\": \"\", \"details\": \"\"}, \"comment\": \"\"}\n",
    "If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, write \"appearance\": \"unspecified\" and still fill in \"comment\".\n",
    "Keep to what the passages and the glossary say. Write \"unspecified\" for any detail they do not give. \"details\" is any visible feature that identifies it at a glance; \"comment\" is anything else about it."
);

/// The object profile default of 9.15.35 (675 characters: a bare "unspecified" reply, which lost the comment); a
/// stored copy of it becomes the current default (PySide6 `PRIOR_OBJECT_PROFILE_PROMPT`).
pub const PRIOR_OBJECT_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n",
    "If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, reply with only the word unspecified.\n",
    "{glossary_entry}\n",
    "Passages from the novel that mention {character_name}:\n",
    "{passages}\n",
    "Otherwise reply with only this JSON object, filled in:\n",
    "{\"appearance\": {\"shape\": \"\", \"size\": \"\", \"materials\": \"\", \"colours\": \"\", \"details\": \"\"}, \"comment\": \"\"}\n",
    "Keep to what the passages and the glossary say. Write \"unspecified\" for any detail they do not give. \"details\" is any visible feature that identifies it at a glance; \"comment\" is anything else about it."
);

/// Earlier defaults: a stored prompt that is exactly one of these becomes the current default
/// (PySide6 `upgrade_old_*`); any text the user edited stays as it is.
const OLD_DEFAULT_IMAGE_PROMPT: &str = "{scene_prompt}\nCharacters: {characters}\n{reference_list}";
const PRIOR_DEFAULT_IMAGE_PROMPT: &str =
    "Art style: {art_style}\n{scene_prompt}\nCharacters: {characters}\n{reference_list}";
const PRIOR_DEFAULT_PROFILE_PROMPT: &str = concat!(
    "Describe how {character_name} looks, for an illustrator.\n{glossary_entry}\n{gender}\n",
    "Passages from the novel that mention {character_name}:\n{passages}\n",
    "Write one short paragraph: apparent age, hair, eyes, face, build, usual clothes and accessories, and anything ",
    "else that identifies them at a glance. Keep to what the passages and the glossary say; where they say nothing, ",
    "choose details that fit the character."
);
const PRIOR_DEFAULT_REFERENCE_PROMPT: &str = concat!(
    "Art style: {art_style}\nCharacter reference sheet of {character_name}: full body, front view, neutral pose, plain ",
    "light background, no text.\n{glossary_entry}\nAppearance: {character_profile}"
);
/// The reference-art default before the turnaround sheet and the face-visible / skirt line (a
/// gas mask hid the face; women got trousers) (PySide6 `POSE_DEFAULT_REFERENCE_PROMPT`).
const POSE_DEFAULT_REFERENCE_PROMPT: &str = concat!(
    "Art style: {art_style}\nCharacter reference sheet of {character_name}: full body, front view, neutral pose, ",
    "plain light background, no text.\nArms relaxed at the sides, legs straight, simple hands with five fingers ",
    "each.\n{glossary_entry}\nAppearance: {character_profile}\n{reference_list}"
);

/// A stored art style that is exactly the earlier default becomes the current one; an edited
/// style stays (PySide6 `upgrade_old_art_style`).
pub fn upgrade_old_art_style(text: String) -> String {
    if text == OLD_DEFAULT_ART_STYLE {
        DEFAULT_ART_STYLE.to_string()
    } else {
        text
    }
}

/// The editable placeholder texts and their defaults (PySide6 `placeholder_text_defs`).
const PLACEHOLDER_DEFAULTS: [(&str, &str); 18] = [
    ("character_gender", "{name} ({gender})"),
    ("gender_male", "male"),
    ("gender_female", "female"),
    ("image_subjects_characters", ""),
    (
        "image_subjects_backgrounds",
        "Illustrate scenery and places only, with no characters in the picture: leave the characters list empty.",
    ),
    (
        "image_subjects_both",
        "You may also pick scenery or establishing moments with no characters in them: leave the characters list empty for those.",
    ),
    ("style_reference", STYLE_REFERENCE_TEXT),
    (EXPAND_STYLE_PLACEHOLDER, EXPAND_STYLE_TEXT),
    (CREATE_SHEET_PLACEHOLDER, CREATE_SHEET_TEXT),
    (CREATE_CHARACTER_SHEET_PLACEHOLDER, CREATE_CHARACTER_SHEET_TEXT),
    ("reference_line", DEFAULT_REFERENCE_LINE),
    ("glossary_entry_line", "{name}: {description}"),
    ("gender_line", "Gender: {gender}"),
    ("character_profile_line", "{name}: {profile}"),
    ("narrator_line", "{name} tells the story: \"I\" and \"my\" in the passages are {name}."),
    // owner-approved wording (2026-12-18)
    ("priority_characters", "Show these characters in more of the pictures, most important first: {names}."),
    // owner-approved wording (2026-12-18; "in the attached pictures" 2026-12-21)
    ("sheet_outfit_bare", SHEET_OUTFIT_BARE_TEXT),
    ("sheet_outfit_with", "{outfit}, wearing {accessories}."),
];

/// The placeholder text that is the whole request of Expand Art style reference (PySide6 `_EXPAND_STYLE_TEXT`).
pub const EXPAND_STYLE_PLACEHOLDER: &str = "expand_style_reference";
pub const EXPAND_STYLE_TEXT: &str = "Create 1 image with over 8 unique characters in the same art style as the attached art style reference, excluding the characters seen in the reference. Show all the characters at the same size, spread evenly across the image, with no single character in the center.";
/// The `expand_style_reference` default before 2026-12-31 ([`EXPAND_STYLE_NO_CENTER_MIGRATION`] replaces a stored copy).
pub const OLD_EXPAND_STYLE_TEXT: &str = "Create 1 image with over 8 unique characters in the same art style as the attached art style reference, excluding the characters seen in the reference.";
/// The placeholder text that is the whole request of Create Reference sheet (PySide6 `_CREATE_SHEET_TEXT`).
pub const CREATE_SHEET_PLACEHOLDER: &str = "create_reference_sheet";
pub const CREATE_SHEET_TEXT: &str = "Create a character reference sheet of the character in the attached image, in the same art style.";
/// The placeholder text that is the whole request of Create reference sheet… on a character's picture (PySide6
/// `_CREATE_CHARACTER_SHEET_TEXT`, owner-approved 2026-12-31).
pub const CREATE_CHARACTER_SHEET_PLACEHOLDER: &str = "create_character_sheet";
pub const CREATE_CHARACTER_SHEET_TEXT: &str = "Create a character reference sheet of {character_name}, the character in the attached image, in the same art style. If the sheet shows a name, write it exactly as {character_name}.";
/// The `sheet_outfit_bare` default (PySide6 `_SHEET_OUTFIT_BARE_TEXT`, owner-approved 2026-12-18 and 2026-12-21).
pub const SHEET_OUTFIT_BARE_TEXT: &str = "{outfit}, with only the accessories this character wears in the attached pictures: no other mask, goggles, glasses, headband, hat or jewellery.";
/// The `sheet_outfit_bare` default of 2026-12-18 ([`SHEET_ATTACHED_PICTURES_MIGRATION`] replaces a stored copy).
pub const ART_STYLE_SHEET_OUTFIT_BARE_TEXT: &str = "{outfit}, with only the accessories this character wears in the attached art-style pictures: no other mask, goggles, glasses, headband, hat or jewellery.";
/// The `sheet_outfit_bare` default before 2026-12-18 ([`SHEET_ACCESSORIES_MIGRATION`] replaces a stored copy).
pub const OLD_SHEET_OUTFIT_BARE_TEXT: &str =
    "{outfit}, with no accessories: no mask, goggles, glasses, headband, hat or jewellery.";

/// The `style_reference` default (PySide6 `STYLE_REFERENCE_TEXT`, the owner's text): the art-style picture is
/// for the art style only, not for the character in it.
pub const STYLE_REFERENCE_TEXT: &str = "art style reference: use only its art style (line weight, eye style, shading and colours). Do not reuse any of its characters: draw the character as described";
/// The `style_reference` default of 2026-12-20 ([`STYLE_REFERENCE_NO_REUSE_MIGRATION`] replaces a stored copy).
pub const ART_ONLY_STYLE_REFERENCE_TEXT: &str = "art style reference: use only its art style (line weight, eye style, shading and colours), not its character: draw the character as described, like this picture's character only where the description matches";
/// The `style_reference` default before 2026-12-20 ([`STYLE_REFERENCE_ART_ONLY_MIGRATION`] replaces a stored copy).
pub const OLD_STYLE_REFERENCE_TEXT: &str = "art style reference: draw in exactly this picture's art style, with the same line weight, eye style, shading and colours";
/// The one-time placeholder-text migrations: `(migration id, placeholder, old default, new default)`, oldest
/// first (a text two defaults old goes through both).
const PLACEHOLDER_MIGRATIONS: [(&str, &str, &str, &str); 5] = [
    (SHEET_ACCESSORIES_MIGRATION, "sheet_outfit_bare", OLD_SHEET_OUTFIT_BARE_TEXT, ART_STYLE_SHEET_OUTFIT_BARE_TEXT),
    (SHEET_ATTACHED_PICTURES_MIGRATION, "sheet_outfit_bare", ART_STYLE_SHEET_OUTFIT_BARE_TEXT, SHEET_OUTFIT_BARE_TEXT),
    (STYLE_REFERENCE_ART_ONLY_MIGRATION, "style_reference", OLD_STYLE_REFERENCE_TEXT, ART_ONLY_STYLE_REFERENCE_TEXT),
    (STYLE_REFERENCE_NO_REUSE_MIGRATION, "style_reference", ART_ONLY_STYLE_REFERENCE_TEXT, STYLE_REFERENCE_TEXT),
    (EXPAND_STYLE_NO_CENTER_MIGRATION, EXPAND_STYLE_PLACEHOLDER, OLD_EXPAND_STYLE_TEXT, EXPAND_STYLE_TEXT),
];

/// The stored placeholder text overrides (`{name: text}`; `reference_line` keeps its own key).
pub const PLACEHOLDER_TEXTS_KEY: &str = "interactive_images_placeholder_texts";
/// `reference_line`'s own, older key.
pub const REFERENCE_LINE_KEY: &str = "interactive_images_reference_line";

/// One editable placeholder text: its name, built-in text, the note the editor shows and the
/// `{tokens}` it may contain (PySide6 `placeholder_text_defs` / `PLACEHOLDER_TEXT_TOKENS`).
pub struct PlaceholderTextDef {
    pub name: &'static str,
    pub default: &'static str,
    pub note: &'static str,
    pub tokens: &'static [&'static str],
}

/// The editable placeholder texts, in editor order (PySide6 `placeholder_text_defs`, verbatim).
pub fn placeholder_text_defs() -> Vec<PlaceholderTextDef> {
    let note = |name: &str| -> &'static str {
        match name {
            "character_gender" => concat!(
                "How a character is written in {character_names} (planner) and {characters} (image prompt) ",
                "when a gender is confidently known (Include gender on; the glossary and the Relations & ",
                "Gender Tracker agree). Tokens: {name}, {gender}. Any other character is just the name. ",
                "An empty text sends no gender."
            ),
            "gender_male" => "The word {gender} stands for when the character is male.",
            "gender_female" => "The word {gender} stands for when the character is female.",
            "image_subjects_characters" => concat!(
                "{image_subjects} in the planner prompt when Image subjects is Characters (the line is ",
                "removed when this text is empty)."
            ),
            "image_subjects_backgrounds" => "{image_subjects} in the planner prompt when Image subjects is Backgrounds.",
            "image_subjects_both" => "{image_subjects} in the planner prompt when Image subjects is Both.",
            "style_reference" => "{name} in a reference line for an art-style image (a character image uses the character's name).",
            EXPAND_STYLE_PLACEHOLDER => {
                "The whole request of Expand Art style reference, sent with the selected art style picture."
            }
            CREATE_SHEET_PLACEHOLDER => "The whole request of Create Reference sheet, sent with your picture.",
            CREATE_CHARACTER_SHEET_PLACEHOLDER => concat!(
                "The whole request of Create reference sheet… on a character's picture, sent with that picture. ",
                "Tokens: {character_name}."
            ),
            "reference_line" => concat!(
                "One line of {reference_list} in the image prompt per attached reference image. ",
                "Tokens: {n} (1, 2, ...), {name}."
            ),
            "glossary_entry_line" => concat!(
                "One line of {glossary_entries} in the image prompt per glossary entry relevant to the picture, ",
                "and the {glossary_entry} of the character profile and reference prompts. ",
                "Tokens: {name}, {description}. An entry without a description is just its name."
            ),
            "gender_line" => concat!(
                "{gender} in the character profile prompt when the character's gender is confidently known ",
                "(Include gender on; the glossary and the Relations & Gender Tracker agree); otherwise its ",
                "line is removed. Token: {gender} (the male or female text)."
            ),
            "character_profile_line" => concat!(
                "One line of {character_profiles} in the image prompt per pictured character that has a ",
                "profile. Tokens: {name}, {profile}."
            ),
            "narrator_line" => concat!(
                "{narrator} in the character profile prompt of the book's narrator (the Narrator box on its ",
                "card: the story is told in the first person and its \"I\" passages go with the profile); ",
                "otherwise its line is removed. Token: {name}."
            ),
            "priority_characters" => concat!(
                "{priority_characters} in the planner prompt: the characters with a priority above 0 (the slider ",
                "on their card), highest first. Token: {names}. With no priority set its line is removed."
            ),
            "sheet_outfit_bare" => concat!(
                "{sheet_outfit} in the character art prompts for a reference sheet without accessories. ",
                "Token: {outfit} (the outfit's clothes and shoes)."
            ),
            "sheet_outfit_with" => concat!(
                "{sheet_outfit} in the character art prompts for a reference sheet with accessories. ",
                "Tokens: {outfit}, {accessories} (the accessories worn on that sheet)."
            ),
            _ => "",
        }
    };
    let tokens = |name: &str| -> &'static [&'static str] {
        match name {
            "character_gender" => &["name", "gender"],
            "reference_line" => &["n", "name"],
            "glossary_entry_line" => &["name", "description"],
            "gender_line" => &["gender"],
            "character_profile_line" => &["name", "profile"],
            "narrator_line" => &["name"],
            "priority_characters" => &["names"],
            "sheet_outfit_bare" => &["outfit"],
            "sheet_outfit_with" => &["outfit", "accessories"],
            _ => &[],
        }
    };
    PLACEHOLDER_DEFAULTS
        .iter()
        .map(|(name, default)| PlaceholderTextDef { name, default, note: note(name), tokens: tokens(name) })
        .collect()
}

/// A placeholder's built-in text ('' for an unknown name).
pub fn placeholder_default(name: &str) -> &'static str {
    PLACEHOLDER_DEFAULTS.iter().find(|(n, _)| *n == name).map(|(_, d)| *d).unwrap_or("")
}

/// Placeholders whose template line is removed when they expand to nothing.
pub const LINE_DROP_PLACEHOLDERS: [&str; 11] = [
    "image_subjects",
    "characters",
    "glossary_entries",
    "character_profiles",
    "art_style",
    "glossary_entry",
    "gender",
    "character_profile",
    "narrator",
    "priority_characters",
    "sheet_outfit",
];

// ---------------------------------------------------------------------------------------------
// Python value coercion (how PySide6 reads a stored setting)
// ---------------------------------------------------------------------------------------------

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `_bool`: a string counts when it is 1 / true / yes / on.
fn py_bool(v: &Value) -> bool {
    match v {
        Value::String(s) => matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        other => truthy(other),
    }
}

/// `str(value)`.
fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        other => other.to_string(),
    }
}

/// `int(value)`.
fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        Value::Bool(b) => Some(*b as i64),
        _ => None,
    }
}

/// `int(str(value).strip())`.
fn py_int_str(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

pub fn norm_space(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(crate) fn fold(s: &str) -> String {
    s.to_lowercase()
}

// ---------------------------------------------------------------------------------------------
// Settings (PySide6 `settings_from_config`)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub text_model: String,
    pub image_model: String,
    /// Images per chapter (the Auto limit when `per_chapter_auto`).
    pub per_chapter: usize,
    pub per_chapter_auto: bool,
    pub auto_limit: usize,
    pub skip_without_glossary: bool,
    /// No reference picture of a character whose profile gives no appearance
    /// (`interactive_images_skip_unspecified_art`, on by default).
    pub skip_unspecified_art: bool,
    /// Parallel image requests; None = Auto (follows the translation's batch size).
    pub image_workers: Option<usize>,
    pub max_references: usize,
    pub resolution: String,
    pub aspect_ratio: String,
    pub planner_max_input_tokens: usize,
    pub reference_line: String,
    pub planner_prompt: String,
    pub image_system_prompt: String,
    pub image_prompt: String,
    pub profile_prompt: String,
    /// The character reference-art prompt (the first sheet).
    pub reference_prompt: String,
    /// The prompt of a character's other sheets (outfit / accessory variants,
    /// `interactive_images_reference_variant_prompt`).
    pub reference_variant_prompt: String,
    /// The prompt of the reference sheet of a glossary entry that is not a character
    /// (`interactive_images_object_reference_prompt`).
    pub object_reference_prompt: String,
    /// The prompt of the profile of a glossary entry that is not a character
    /// (`interactive_images_object_profile_prompt`; the object profile feeds `{character_profile}` of the sheet).
    pub object_profile_prompt: String,
    /// The glossary's entry types (`custom_entry_types`, the Glossary Manager's Entry Type Configuration; its
    /// defaults when the config has none): a glossary entry is a character when its type has "Include gender
    /// field" on, every other entry is an object ([`is_character_kind`]).
    pub entry_types: Vec<glossarion_core::glossary_output::EntryTypeConfig>,
    /// Reference sheets drawn per character (`interactive_images_reference_sheets`, 1..12; 1 = one sheet).
    pub reference_sheets: usize,
    /// At most this many of a character's sheets go with a chapter picture
    /// (`interactive_images_reference_sheets_sent`, 1..12).
    pub reference_sheets_sent: usize,
    pub auto_after_translation: bool,
    pub recompile_after: bool,
    pub css_enabled: bool,
    pub include_gender: bool,
    pub subjects: String,
    pub art_style: String,
    pub aspect_choices: Vec<String>,
    pub placeholder_texts: HashMap<String, String>,
    pub reference_mode: String,
    pub reference_custom_types: Vec<String>,
    pub reference_min_chars: usize,
    pub reference_max_characters: usize,
    pub reference_auto: bool,
    /// Auto Expand Profiles (`interactive_images_auto_expand`, on by default): a chapter picture first makes the
    /// missing profile and reference sheet of what it shows.
    pub auto_expand: bool,
    /// Which glossary entry types it expands: `characters` (default: every type with "Include gender field" on) /
    /// `all` / `custom` (`interactive_images_auto_expand_mode`, `..._custom_types`). A stored `all` stays.
    pub auto_expand_mode: String,
    pub auto_expand_custom_types: Vec<String>,
    pub profile_max_passages: usize,
    /// Media: `images` / `gifs` / `mixed` (`interactive_images_media`).
    pub media: String,
    /// GIF mode's request to the video model (`interactive_images_gif_prompt`).
    pub gif_prompt: String,
    /// `interactive_images_video_model` ('' = the main model when it is a video model).
    pub video_model: String,
    /// The clip length in seconds and its resolution (`interactive_gifs::video_value`).
    pub video_duration: String,
    pub video_resolution: String,
    /// The image and GIF skip ranges `(min, max)` chapter gaps; `gif_range_set`: the GIF field holds anything.
    pub image_skip_range: (u64, u64),
    pub gif_skip_range: (u64, u64),
    pub gif_range_set: bool,
    /// Enable TTS narration (`interactive_images_tts`): one narration file per chapter.
    pub tts: bool,
    /// The Art style reference choice (`STYLE_REFERENCE_OPTIONS` stored value).
    pub style_reference: String,
    /// The "Your own image" file.
    pub style_reference_path: String,
    /// The gallery of Expanded references ([`expanded_references`]).
    pub style_reference_expanded: Vec<ExpandedReference>,
    /// The ✂ Crop… of each art style picture ([`style_reference_crop`]).
    pub style_reference_crops: Map<String, Value>,
}

impl Default for Settings {
    fn default() -> Self {
        Self::from_map(&Map::new())
    }
}

/// The ticked ratios in `ASPECT_CHOICES` order (unknown values dropped; a value that is no list =
/// the default selection; an empty list stays empty: Auto then leaves the ratio to the model).
pub fn coerce_aspect_choices(v: Option<&Value>) -> Vec<String> {
    let items: Vec<String> = match v {
        None => return DEFAULT_ASPECT_CHOICES.iter().map(|s| s.to_string()).collect(),
        Some(Value::String(s)) => s
            .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect(),
        Some(Value::Array(a)) => a.iter().map(|x| py_str(x).trim().to_string()).collect(),
        Some(_) => return DEFAULT_ASPECT_CHOICES.iter().map(|s| s.to_string()).collect(),
    };
    ASPECT_CHOICES
        .iter()
        .filter(|r| items.iter().any(|i| i == *r))
        .map(|s| s.to_string())
        .collect()
}

/// Entry-type names (lower case, no blanks, no repeats) from a list or a comma / JSON string.
pub fn coerce_type_list(v: Option<&Value>) -> Vec<String> {
    let items: Vec<Value> = match v {
        Some(Value::String(s)) => {
            let t = s.trim();
            let parsed = if t.starts_with('[') {
                serde_json::from_str::<Value>(t).ok().and_then(|x| x.as_array().cloned())
            } else {
                None
            };
            parsed.unwrap_or_else(|| t.split(',').map(|p| Value::String(p.to_string())).collect())
        }
        Some(Value::Array(a)) => a.clone(),
        _ => Vec::new(),
    };
    let mut out: Vec<String> = Vec::new();
    for item in items {
        let s = if truthy(&item) { py_str(&item) } else { String::new() };
        let s = s.trim().to_lowercase();
        if !s.is_empty() && !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

/// True when `text` is [`PRIOR_OBJECT_PROFILE_PROMPT`], [`DRAFT_OBJECT_PROFILE_PROMPT`] or
/// [`UNTYPED_OBJECT_PROFILE_PROMPT`] with CRLF / trailing
/// whitespace differences only.
fn is_prior_object_profile_prompt(text: &str) -> bool {
    let norm = norm_prompt(text);
    norm == PRIOR_OBJECT_PROFILE_PROMPT || norm == DRAFT_OBJECT_PROFILE_PROMPT || norm == UNTYPED_OBJECT_PROFILE_PROMPT
}

/// `text` with CRLF line endings and trailing whitespace dropped, to compare with a default (PySide6
/// `_norm_prompt`).
fn norm_prompt(text: &str) -> String {
    let unix = text.replace("\r\n", "\n");
    let lines: Vec<&str> = unix.trim().split('\n').map(str::trim_end).collect();
    lines.join("\n")
}

pub fn upgrade_prompt(key: &str, text: String) -> String {
    match key {
        // the first Auto Expand Profiles pass's object sheet default becomes the current one (PySide6
        // `upgrade_old_object_reference_prompt`); an edited text stays
        "interactive_images_object_reference_prompt" if text == OLD_OBJECT_REFERENCE_PROMPT => {
            DEFAULT_OBJECT_REFERENCE_PROMPT.to_string()
        }
        // the 9.15.35 object profile default (a bare "unspecified" reply) becomes the current one, line endings and
        // trailing spaces ignored (PySide6 `upgrade_old_object_profile_prompt`); an edited text stays
        "interactive_images_object_profile_prompt" if is_prior_object_profile_prompt(&text) => {
            DEFAULT_OBJECT_PROFILE_PROMPT.to_string()
        }
        "interactive_images_planner_prompt" => {
            let legacy = DEFAULT_PLANNER_PROMPT.replacen("{image_subjects}\n", "", 1);
            if text == legacy {
                DEFAULT_PLANNER_PROMPT.to_string()
            } else {
                text
            }
        }
        "interactive_images_image_prompt"
            if text == OLD_DEFAULT_IMAGE_PROMPT || text == PRIOR_DEFAULT_IMAGE_PROMPT =>
        {
            DEFAULT_IMAGE_PROMPT.to_string()
        }
        "interactive_images_reference_prompt"
            if text == PRIOR_DEFAULT_REFERENCE_PROMPT || text == POSE_DEFAULT_REFERENCE_PROMPT =>
        {
            DEFAULT_REFERENCE_PROMPT.to_string()
        }
        "interactive_images_profile_prompt"
            if text == PRIOR_DEFAULT_PROFILE_PROMPT
                || text == PROSE_DEFAULT_PROFILE_PROMPT
                || text == JSON_V1_DEFAULT_PROFILE_PROMPT
                || text == OUTFITS_DEFAULT_PROFILE_PROMPT
                || norm_prompt(&text) == ANY_OUTFITS_PROFILE_PROMPT =>
        {
            DEFAULT_PROFILE_PROMPT.to_string()
        }
        "interactive_images_profile_prompt" => upgrade_profile_outfit_lines(&text),
        // the 2026-12-18 outfit sheet default becomes the current one, line endings ignored (PySide6
        // `upgrade_old_reference_variant_prompt`); an edited text stays
        "interactive_images_reference_variant_prompt" if norm_prompt(&text) == PRIOR_REFERENCE_VARIANT_PROMPT => {
            DEFAULT_REFERENCE_VARIANT_PROMPT.to_string()
        }
        _ => text,
    }
}

/// A profile prompt's JSON shape line and rules line that are still the defaults from before the
/// outfit reference sheets become the current ones; the rest of the prompt, edited or not, stays
/// (PySide6 `upgrade_profile_outfit_lines`).
pub fn upgrade_profile_outfit_lines(text: &str) -> String {
    if !text.contains(PRE_SHEETS_PROFILE_JSON_LINE) && !text.contains(PRE_SHEETS_PROFILE_RULES_LINE) {
        return text.to_string();
    }
    let current: Vec<&str> = DEFAULT_PROFILE_PROMPT.split('\n').collect();
    let new_json = current.iter().find(|l| l.starts_with("{\"appearance\"")).copied().unwrap_or_default();
    let new_rules = current.iter().find(|l| l.starts_with("Keep to what the passages")).copied().unwrap_or_default();
    text.split('\n')
        .map(|line| {
            let ending = if line.ends_with('\r') { "\r" } else { "" };
            let bare = line.trim_end_matches('\r').trim();
            if bare == PRE_SHEETS_PROFILE_JSON_LINE {
                format!("{new_json}{ending}")
            } else if bare == PRE_SHEETS_PROFILE_RULES_LINE {
                format!("{new_rules}{ending}")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `text` with `line` added after the first line holding one of `after`, else before the first
/// line starting with one of `before`, else at the end (CRLF text stays CRLF; PySide6 `_insert_line`).
fn insert_line(text: &str, line: &str, after: &[&str], before: &[&str]) -> String {
    let crlf = text.contains("\r\n");
    let flat = text.replace("\r\n", "\n");
    let mut lines: Vec<String> = flat.split('\n').map(String::from).collect();
    if let Some(i) = lines.iter().position(|l| after.iter().any(|t| l.contains(t))) {
        lines.insert(i + 1, line.to_string());
    } else if let Some(i) = lines.iter().position(|l| before.iter().any(|t| l.trim_start().starts_with(t))) {
        lines.insert(i, line.to_string());
    } else {
        while lines.last().is_some_and(|l| l.trim().is_empty()) {
            lines.pop();
        }
        lines.push(line.to_string());
    }
    let out = lines.join("\n");
    if crlf {
        out.replace('\n', "\r\n")
    } else {
        out
    }
}

/// A planner prompt without `{priority_characters}` gets a `{priority_characters}` line right after
/// the `{character_names}` line (else before "Reply with JSON only" / the chapter, else at the end).
/// Idempotent (PySide6 `migrate_planner_prompt`).
pub fn migrate_planner_prompt(text: &str) -> String {
    if text.contains("{priority_characters}") {
        return text.to_string();
    }
    insert_line(
        text,
        "{priority_characters}",
        &["{character_names}"],
        &["Reply with JSON only", "Chapter: {chapter_title}", "{paragraphs}"],
    )
}

/// A reference-art prompt without `{sheet_outfit}` gets a "This sheet: {sheet_outfit}" line right
/// above its `{reference_list}` line (else at the end). Idempotent (PySide6 `migrate_reference_prompt`).
pub fn migrate_reference_prompt(text: &str) -> String {
    if text.contains("{sheet_outfit}") {
        return text.to_string();
    }
    insert_line(text, "This sheet: {sheet_outfit}", &[], &["{reference_list}"])
}

/// Config key of the one-time prompt migrations done (a list of ids): a saved prompt is migrated
/// once, so a line the user removes afterwards stays removed (PySide6 `PROMPT_MIGRATIONS_KEY`).
pub const PROMPT_MIGRATIONS_KEY: &str = "interactive_images_prompt_migrations";
/// 2026-12: the `{priority_characters}` planner line and the "This sheet: {sheet_outfit}" reference line.
pub const SHEETS_PRIORITY_MIGRATION: &str = "sheets_priority";

/// 2026-12: the `sheet_outfit_bare` placeholder text's old default (no accessories at all) becomes the
/// new one (the accessories the character wears in the attached art-style pictures stay; PySide6
/// `SHEET_ACCESSORIES_MIGRATION`).
pub const SHEET_ACCESSORIES_MIGRATION: &str = "sheet_outfit_accessories";

/// 2026-12-21: the `sheet_outfit_bare` default of 2026-12-18 ("in the attached art-style pictures": an outfit
/// sheet's only attached picture is the first sheet) becomes "in the attached pictures" (PySide6
/// `SHEET_ATTACHED_PICTURES_MIGRATION`).
pub const SHEET_ATTACHED_PICTURES_MIGRATION: &str = "sheet_outfit_attached_pictures";

/// 2026-12: the `style_reference` placeholder text's old default (draw in exactly this picture's style) becomes
/// the one that uses the picture's art style only (PySide6 `STYLE_REFERENCE_ART_ONLY_MIGRATION`).
pub const STYLE_REFERENCE_ART_ONLY_MIGRATION: &str = "style_reference_art_only";

/// 2026-12-31: that default becomes the one that also keeps the picture's characters out of the drawing (PySide6
/// `STYLE_REFERENCE_NO_REUSE_MIGRATION`).
pub const STYLE_REFERENCE_NO_REUSE_MIGRATION: &str = "style_reference_no_reuse";

/// 2026-12-31: the `expand_style_reference` placeholder text's old default becomes the one that keeps any single
/// character out of the center (PySide6 `EXPAND_STYLE_NO_CENTER_MIGRATION`).
pub const EXPAND_STYLE_NO_CENTER_MIGRATION: &str = "expand_style_no_center";

pub fn prompt_migration_pending(cfg: &Map<String, Value>) -> bool {
    migration_pending(cfg, SHEETS_PRIORITY_MIGRATION)
}

/// Whether the one-time migration `id` is not marked done yet (PySide6 `prompt_migration_pending`).
pub fn migration_pending(cfg: &Map<String, Value>, id: &str) -> bool {
    !cfg.get(PROMPT_MIGRATIONS_KEY)
        .and_then(Value::as_array)
        .is_some_and(|done| done.iter().any(|v| v.as_str() == Some(id)))
}

/// A stored `sheet_outfit_bare` text that is exactly an old default becomes the new default; an
/// edited text stays (PySide6 `upgrade_sheet_outfit_bare`).
pub fn upgrade_sheet_outfit_bare(text: &str) -> String {
    if text == OLD_SHEET_OUTFIT_BARE_TEXT || text == ART_STYLE_SHEET_OUTFIT_BARE_TEXT {
        SHEET_OUTFIT_BARE_TEXT.to_string()
    } else {
        text.to_string()
    }
}

/// The config writes of the one-time prompt migration (PySide6 runs it on the stored prompt profiles,
/// then marks it done): the saved planner and reference prompts get their new line, a saved profile
/// prompt its new outfit lines, and the migration is marked done. Empty when there is nothing to do.
pub fn stored_prompt_migration(cfg: &Map<String, Value>) -> Map<String, Value> {
    let mut updates = Map::new();
    let pending = prompt_migration_pending(cfg);
    let stored = |k: &str| cfg.get(k).and_then(Value::as_str).map(String::from);
    if pending {
        for (key, migrate) in [
            ("interactive_images_planner_prompt", migrate_planner_prompt as fn(&str) -> String),
            ("interactive_images_reference_prompt", migrate_reference_prompt),
        ] {
            if let Some(text) = stored(key).filter(|t| !t.trim().is_empty()) {
                let new = migrate(&upgrade_prompt(key, text.clone()));
                if new != text {
                    updates.insert(key.into(), Value::String(new));
                }
            }
        }
    }
    // the placeholder texts' one-time migrations: a stored text equal to an old default becomes the new default
    let mut texts: Option<Map<String, Value>> = None;
    let mut text_ids: Vec<&str> = Vec::new();
    for (id, name, old, new) in PLACEHOLDER_MIGRATIONS {
        if !migration_pending(cfg, id) {
            continue;
        }
        text_ids.push(id);
        if let Some(Value::Object(stored)) = cfg.get(PLACEHOLDER_TEXTS_KEY) {
            let now = texts.as_ref().unwrap_or(stored);
            if now.get(name).and_then(Value::as_str) == Some(old) {
                texts.get_or_insert_with(|| stored.clone()).insert(name.into(), json!(new));
            }
        }
    }
    if let Some(texts) = texts {
        updates.insert(PLACEHOLDER_TEXTS_KEY.into(), Value::Object(texts));
    }
    if pending || !text_ids.is_empty() {
        let mut done: Vec<Value> = cfg.get(PROMPT_MIGRATIONS_KEY).and_then(Value::as_array).cloned().unwrap_or_default();
        if pending {
            done.push(Value::String(SHEETS_PRIORITY_MIGRATION.into()));
        }
        done.extend(text_ids.into_iter().map(|id| Value::String(id.into())));
        updates.insert(PROMPT_MIGRATIONS_KEY.into(), Value::Array(done));
    }
    for key in [
        "interactive_images_profile_prompt",
        "interactive_images_object_reference_prompt",
        "interactive_images_object_profile_prompt",
        "interactive_images_reference_variant_prompt",
    ] {
        if let Some(text) = stored(key) {
            let new = upgrade_prompt(key, text.clone());
            if new != text {
                updates.insert(key.into(), Value::String(new));
            }
        }
    }
    updates
}

impl Settings {
    /// The step's settings from the app settings, with PySide6's defaults and clamps.
    pub fn from_map(m: &Map<String, Value>) -> Self {
        let get = |k: &str| m.get(k).filter(|v| !v.is_null());
        let boolean = |k: &str, d: bool| get(k).map(py_bool).unwrap_or(d);
        // `str(_cfg(config, key) or fallback)`
        let text_or = |k: &str, d: &str, fallback: &str| {
            let v = match get(k) {
                Some(v) if truthy(v) => py_str(v),
                Some(_) => String::new(),
                None => d.to_string(),
            };
            if v.is_empty() {
                fallback.to_string()
            } else {
                v
            }
        };
        let clamped = |k: &str, d: i64, lo: i64, hi: i64| -> usize {
            get(k).map(|v| py_int(v).map(|n| n.clamp(lo, hi)).unwrap_or(d)).unwrap_or(d) as usize
        };
        // the one-time prompt migration, in memory until the stored prompts are migrated
        let migrate = prompt_migration_pending(m);
        let prompt = |k: &str, d: &str| match get(k) {
            Some(v) => {
                let text = upgrade_prompt(k, py_str(v));
                match k {
                    "interactive_images_planner_prompt" if migrate && !text.trim().is_empty() => {
                        migrate_planner_prompt(&text)
                    }
                    "interactive_images_reference_prompt" if migrate && !text.trim().is_empty() => {
                        migrate_reference_prompt(&text)
                    }
                    _ => text,
                }
            }
            None => d.to_string(),
        };
        let nonblank = |k: &str, d: &str| {
            let v = prompt(k, d);
            if v.trim().is_empty() {
                d.to_string()
            } else {
                v
            }
        };

        let auto_limit = get("interactive_images_auto_limit")
            .map(|v| py_int_str(v).unwrap_or(3))
            .unwrap_or(3)
            .clamp(1, MAX_IMAGES_PER_CHAPTER as i64) as usize;
        let per_chapter_raw = get("interactive_images_per_chapter").cloned().unwrap_or(Value::String("1".into()));
        let per_chapter_auto = py_str(&per_chapter_raw).trim().eq_ignore_ascii_case("auto");
        let per_chapter = if per_chapter_auto {
            auto_limit
        } else {
            py_int_str(&per_chapter_raw).unwrap_or(1).clamp(0, MAX_IMAGES_PER_CHAPTER as i64) as usize
        };
        let image_workers = get("interactive_images_image_workers")
            .and_then(py_int_str)
            .filter(|n| *n > 0)
            .map(|n| (n as usize).min(MAX_IMAGE_WORKERS));
        let budget = match get("interactive_images_planner_max_input_tokens") {
            Some(v) if truthy(v) => py_int(v).unwrap_or(0).max(0) as usize,
            _ => 0,
        };
        let subjects = get("interactive_images_subjects")
            .and_then(|v| v.as_str())
            .filter(|s| SUBJECTS.contains(s))
            .unwrap_or("characters")
            .to_string();
        let reference_mode = match get("interactive_images_reference_mode") {
            Some(v) if truthy(v) => py_str(v).trim().to_lowercase(),
            Some(_) => String::new(),
            None => "characters".into(),
        };
        let reference_mode = if REFERENCE_MODES.contains(&reference_mode.as_str()) {
            reference_mode
        } else {
            "characters".into()
        };
        let mut placeholder_texts = HashMap::new();
        if let Some(Value::Object(stored)) = get(PLACEHOLDER_TEXTS_KEY) {
            for (name, _) in PLACEHOLDER_DEFAULTS.iter() {
                if *name == "reference_line" {
                    continue;
                }
                if let Some(Value::String(text)) = stored.get(*name) {
                    // not migrated yet: an old default reads as the new one (oldest migration first)
                    let mut text = text.clone();
                    for mig in PLACEHOLDER_MIGRATIONS.iter() {
                        if mig.1 == *name && mig.2 == text.as_str() && migration_pending(m, mig.0) {
                            text = mig.3.to_string();
                        }
                    }
                    placeholder_texts.insert(name.to_string(), text);
                }
            }
        }
        let auto_expand_mode = match get("interactive_images_auto_expand_mode") {
            Some(v) if truthy(v) => py_str(v).trim().to_lowercase(),
            _ => "characters".into(),
        };
        let auto_expand_mode =
            if REFERENCE_MODES.contains(&auto_expand_mode.as_str()) { auto_expand_mode } else { "characters".into() };
        let art_style = upgrade_old_art_style(
            get("interactive_images_art_style")
                .map(py_str)
                .unwrap_or_else(|| DEFAULT_ART_STYLE.to_string())
                .trim()
                .to_string(),
        );

        Self {
            text_model: text_or("interactive_images_text_model", "", "").trim().to_string(),
            image_model: text_or("interactive_images_image_model", "", "").trim().to_string(),
            per_chapter,
            per_chapter_auto,
            auto_limit,
            skip_without_glossary: boolean("interactive_images_skip_without_glossary", true),
            skip_unspecified_art: boolean("interactive_images_skip_unspecified_art", true),
            image_workers,
            max_references: clamped("interactive_images_max_references", 5, 0, MAX_REFERENCES),
            resolution: text_or("interactive_images_resolution", "1K", "1K"),
            aspect_ratio: text_or("interactive_images_aspect_ratio", "3:4", "auto"),
            planner_max_input_tokens: budget,
            reference_line: text_or("interactive_images_reference_line", DEFAULT_REFERENCE_LINE, ""),
            planner_prompt: prompt("interactive_images_planner_prompt", DEFAULT_PLANNER_PROMPT),
            image_system_prompt: prompt("interactive_images_image_system_prompt", DEFAULT_IMAGE_SYSTEM_PROMPT),
            image_prompt: prompt("interactive_images_image_prompt", DEFAULT_IMAGE_PROMPT),
            profile_prompt: nonblank("interactive_images_profile_prompt", DEFAULT_PROFILE_PROMPT),
            reference_prompt: nonblank("interactive_images_reference_prompt", DEFAULT_REFERENCE_PROMPT),
            reference_variant_prompt: nonblank(
                "interactive_images_reference_variant_prompt",
                DEFAULT_REFERENCE_VARIANT_PROMPT,
            ),
            object_reference_prompt: nonblank("interactive_images_object_reference_prompt", DEFAULT_OBJECT_REFERENCE_PROMPT),
            object_profile_prompt: nonblank("interactive_images_object_profile_prompt", DEFAULT_OBJECT_PROFILE_PROMPT),
            entry_types: glossarion_core::glossary_output::entry_types_from_value(get("custom_entry_types")),
            reference_sheets: clamped("interactive_images_reference_sheets", 4, 1, MAX_REFERENCE_SHEETS),
            reference_sheets_sent: clamped("interactive_images_reference_sheets_sent", 2, 1, MAX_REFERENCE_SHEETS),
            auto_after_translation: boolean("interactive_images_auto_after_translation", false),
            recompile_after: boolean("interactive_images_recompile_after", true),
            css_enabled: boolean("interactive_css_enabled", false),
            include_gender: boolean("interactive_images_include_gender", true),
            subjects,
            art_style,
            aspect_choices: coerce_aspect_choices(get("interactive_images_aspect_choices")),
            placeholder_texts,
            reference_mode,
            reference_custom_types: coerce_type_list(get("interactive_images_reference_custom_types")),
            reference_min_chars: clamped("interactive_images_reference_min_chars", 3, 0, 10),
            reference_max_characters: clamped(
                "interactive_images_reference_max_characters",
                12,
                0,
                MAX_REFERENCE_CHARACTERS,
            ),
            reference_auto: boolean("interactive_images_reference_auto", true),
            auto_expand: boolean("interactive_images_auto_expand", true),
            auto_expand_mode,
            auto_expand_custom_types: coerce_type_list(get("interactive_images_auto_expand_custom_types")),
            profile_max_passages: clamped("interactive_images_profile_max_passages", 12, 1, MAX_PROFILE_PASSAGES),
            media: crate::interactive_gifs::normalize_media(&get("interactive_images_media").map(py_str).unwrap_or_default())
                .to_string(),
            gif_prompt: nonblank("interactive_images_gif_prompt", DEFAULT_GIF_PROMPT),
            video_model: text_or("interactive_images_video_model", "", "").trim().to_string(),
            video_duration: crate::interactive_gifs::video_value(m, crate::interactive_gifs::VIDEO_DURATION_KEY),
            video_resolution: crate::interactive_gifs::video_value(m, crate::interactive_gifs::VIDEO_RESOLUTION_KEY),
            image_skip_range: crate::interactive_gifs::skip_range(m, crate::interactive_gifs::SKIP_RANGE_KEY),
            gif_skip_range: crate::interactive_gifs::skip_range(m, crate::interactive_gifs::GIF_SKIP_RANGE_KEY),
            gif_range_set: crate::interactive_gifs::skip_range_is_set(m, crate::interactive_gifs::GIF_SKIP_RANGE_KEY),
            tts: boolean("interactive_images_tts", false),
            style_reference: coerce_style_reference(get("interactive_images_style_reference").map(py_str).as_deref().unwrap_or("")),
            style_reference_path: get("interactive_images_style_reference_path").map(py_str).unwrap_or_default().trim().to_string(),
            style_reference_expanded: expanded_references(m),
            style_reference_crops: get(STYLE_REFERENCE_CROPS_KEY).and_then(Value::as_object).cloned().unwrap_or_default(),
        }
    }

    pub fn from_config(cfg: &ConfigStore) -> Self {
        Self::from_map(&cfg.get_all().unwrap_or_default())
    }

    /// Whether a run asks the image model for pictures (Auto may give a chapter pictures).
    pub fn wants_images(&self) -> bool {
        self.per_chapter > 0 || self.per_chapter_auto
    }

    /// The text a placeholder expands to: the stored text, else the built-in default.
    pub fn placeholder_text(&self, name: &str) -> String {
        if name == "reference_line" {
            return self.reference_line.clone();
        }
        if let Some(t) = self.placeholder_texts.get(name) {
            return t.clone();
        }
        PLACEHOLDER_DEFAULTS
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, d)| d.to_string())
            .unwrap_or_default()
    }

    /// `{image_subjects}`: the editable text of the chosen Image subjects value.
    pub fn subjects_text(&self) -> String {
        self.placeholder_text(&format!("image_subjects_{}", self.subjects))
    }
}

/// `interactive_images_auto_after_translation` of the app settings.
pub fn auto_after_translation(cfg: &ConfigStore) -> bool {
    Settings::from_config(cfg).auto_after_translation
}

// ---------------------------------------------------------------------------------------------
// Placeholders (by name only; JSON braces in a prompt stay literal)
// ---------------------------------------------------------------------------------------------

/// `template` with each `{name}` that is a key of `values` replaced; every other brace stays. A
/// line holding a placeholder named in `drop_empty` whose value is empty is removed with its line
/// break.
pub fn fill_placeholders(template: &str, values: &[(&str, String)], drop_empty: &[&str]) -> String {
    let mut text = template.to_string();
    for name in drop_empty {
        let token = format!("{{{name}}}");
        if values.iter().any(|(k, v)| k == name && v.is_empty()) && text.contains(&token) {
            text = text.split('\n').filter(|line| !line.contains(&token)).collect::<Vec<_>>().join("\n");
        }
    }
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(&CELL, r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
        .replace_all(&text, |c: &regex::Captures| {
            values
                .iter()
                .find(|(k, _)| *k == &c[1])
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| c[0].to_string())
        })
        .into_owned()
}

// ---------------------------------------------------------------------------------------------
// Visible text
// ---------------------------------------------------------------------------------------------

pub(crate) fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let tail = &rest[pos..];
        if let Some(semi) = tail.as_bytes().iter().take(12).position(|&b| b == b';') {
            let name = &tail[1..semi];
            let rep: Option<String> = match name {
                "amp" => Some("&".into()),
                "lt" => Some("<".into()),
                "gt" => Some(">".into()),
                "quot" => Some("\"".into()),
                "apos" => Some("'".into()),
                "nbsp" => Some("\u{a0}".into()),
                _ if name.starts_with("#x") || name.starts_with("#X") => u32::from_str_radix(&name[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string()),
                _ if name.starts_with('#') => {
                    name[1..].parse::<u32>().ok().and_then(char::from_u32).map(|c| c.to_string())
                }
                _ => None,
            };
            if let Some(r) = rep {
                out.push_str(&r);
                rest = &tail[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = &tail[1..];
    }
    out.push_str(rest);
    out
}

/// The text of an HTML fragment: comments, scripts and styles removed, tags as spaces, entities
/// decoded, whitespace collapsed.
pub fn tag_text(fragment: &str) -> String {
    static COMMENT: OnceLock<Regex> = OnceLock::new();
    static SCRIPT: OnceLock<Regex> = OnceLock::new();
    static TAG: OnceLock<Regex> = OnceLock::new();
    let s = rx(&COMMENT, r"(?s)<!--.*?-->").replace_all(fragment, " ");
    let s = rx(&SCRIPT, r"(?is)<script\b.*?</script\s*>|<style\b.*?</style\s*>").replace_all(&s, " ");
    let s = rx(&TAG, r"<[^>]*>").replace_all(&s, " ");
    norm_space(&decode_entities(&s))
}

/// The chapter's visible text (scripts, styles, meta and link removed, whitespace collapsed).
pub fn visible_text(html: &str) -> String {
    tag_text(html)
}

pub fn visible_text_hash(html: &str) -> String {
    format!("{:x}", Sha256::digest(visible_text(html).as_bytes()))
}

/// `Ok` when the visible text of both is the same string; else the first 80 differing characters.
pub fn check_text_unchanged(original: &str, new_html: &str) -> std::result::Result<(), String> {
    let before: Vec<char> = visible_text(original).chars().collect();
    let after: Vec<char> = visible_text(new_html).chars().collect();
    if before == after {
        return Ok(());
    }
    let mut i = 0;
    while i < before.len().min(after.len()) && before[i] == after[i] {
        i += 1;
    }
    let a: String = before[i..].iter().take(80).collect();
    let b: String = after[i..].iter().take(80).collect();
    Err(format!("text differs at {i}: {a:?} -> {b:?}"))
}

// ---------------------------------------------------------------------------------------------
// Blocks: numbered paragraphs with their offsets in the original string
// ---------------------------------------------------------------------------------------------

const BLOCK_TAGS: [&str; 12] = ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre", "table", "div"];
const ATOMIC_TAGS: [&str; 2] = ["table", "pre"];
const LIST_TAGS: [&str; 3] = ["ul", "ol", "dl"];
const VOID_TAGS: [&str; 14] = [
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
];

#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    /// 1-based paragraph number.
    pub n: usize,
    pub tag: String,
    pub text: String,
    /// Offset of `<tag` in the chapter string.
    pub start: usize,
    /// Offset just after `</tag>`.
    pub end: usize,
    /// Where a figure after this block goes (after the enclosing list for an `<li>`).
    pub insert_at: usize,
    /// Offset just after the start tag's `>`.
    pub open_end: usize,
}

/// Offset just after the tag beginning at `start` (quotes respected).
fn start_tag_end(html: &str, start: usize) -> Option<usize> {
    let b = html.as_bytes();
    let mut i = start + 1;
    let mut quote = 0u8;
    while i < b.len() {
        let c = b[i];
        if quote != 0 {
            if c == quote {
                quote = 0;
            }
        } else if c == b'"' || c == b'\'' {
            quote = c;
        } else if c == b'>' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

/// `(whitespace before the name, value start, value end, end after the closing quote)` of a quoted
/// attribute in a start tag (`name` lower case).
fn attr_span(tag: &str, name: &str) -> Option<(usize, usize, usize, usize)> {
    let lower = tag.to_ascii_lowercase();
    let lb = lower.as_bytes();
    let mut from = 0;
    while let Some(p) = lower[from..].find(name) {
        let at = from + p;
        from = at + name.len();
        if at == 0 || !lb[at - 1].is_ascii_whitespace() {
            continue;
        }
        let mut k = at + name.len();
        while k < lb.len() && lb[k].is_ascii_whitespace() {
            k += 1;
        }
        if k >= lb.len() || lb[k] != b'=' {
            continue;
        }
        k += 1;
        while k < lb.len() && lb[k].is_ascii_whitespace() {
            k += 1;
        }
        if k >= lb.len() {
            return None;
        }
        let q = lb[k];
        if q != b'"' && q != b'\'' {
            continue;
        }
        let len = tag[k + 1..].find(q as char)?;
        return Some((at - 1, k + 1, k + 1 + len, k + 2 + len));
    }
    None
}

fn get_attr(tag: &str, name: &str) -> Option<String> {
    attr_span(tag, name).map(|(_, s, e, _)| tag[s..e].to_string())
}

/// The chapter's text blocks in document order, numbered 1..n: a `p` / `h1-h6` / `li` /
/// `blockquote` / `pre` / `table` / `div` with text that holds no other such block; tables and
/// `pre` are numbered whole. Glossarion's own figures are skipped.
pub fn number_blocks(html: &str) -> Vec<Block> {
    struct Open {
        id: usize,
        name: String,
        start: usize,
        open_end: usize,
        glx_img: bool,
        has_block_desc: bool,
    }
    struct Raw {
        tag: String,
        text: String,
        start: usize,
        end: usize,
        open_end: usize,
        list: Option<usize>,
    }
    let b = html.as_bytes();
    let mut stack: Vec<Open> = Vec::new();
    let mut raws: Vec<Raw> = Vec::new();
    let mut list_ends: HashMap<usize, usize> = HashMap::new();
    let mut next_id = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        let rest = &html[i..];
        if rest.starts_with("<!--") {
            match rest[4..].find("-->") {
                Some(p) => {
                    i += 4 + p + 3;
                    continue;
                }
                None => break,
            }
        }
        if rest.starts_with("<!") || rest.starts_with("<?") {
            match rest.find('>') {
                Some(p) => {
                    i += p + 1;
                    continue;
                }
                None => break,
            }
        }
        let closing = b.get(i + 1) == Some(&b'/');
        let name_start = if closing { i + 2 } else { i + 1 };
        let mut j = name_start;
        while j < b.len() && (b[j].is_ascii_alphanumeric() || matches!(b[j], b'-' | b':' | b'_')) {
            j += 1;
        }
        if j == name_start || !b[name_start].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let name = html[name_start..j].to_ascii_lowercase();
        let Some(tag_end) = start_tag_end(html, i) else {
            break;
        };
        if closing {
            if let Some(pos) = stack.iter().rposition(|e| e.name == name) {
                stack.truncate(pos + 1);
                if let Some(el) = stack.pop() {
                    if LIST_TAGS.contains(&name.as_str()) {
                        list_ends.insert(el.id, tag_end);
                    }
                    if BLOCK_TAGS.contains(&name.as_str()) {
                        let atomic_parent = stack.iter().any(|e| ATOMIC_TAGS.contains(&e.name.as_str()));
                        let in_figure = stack.iter().any(|e| e.glx_img);
                        let nested = !ATOMIC_TAGS.contains(&name.as_str()) && el.has_block_desc;
                        if !atomic_parent && !in_figure && !nested {
                            let text = tag_text(&html[el.open_end..i]);
                            if !text.is_empty() {
                                let list = if name == "li" {
                                    stack.iter().find(|e| LIST_TAGS.contains(&e.name.as_str())).map(|e| e.id)
                                } else {
                                    None
                                };
                                raws.push(Raw {
                                    tag: name.clone(),
                                    text,
                                    start: el.start,
                                    end: tag_end,
                                    open_end: el.open_end,
                                    list,
                                });
                            }
                        }
                    }
                }
            }
            i = tag_end;
            continue;
        }
        let tag_src = &html[i..tag_end];
        if BLOCK_TAGS.contains(&name.as_str()) {
            for e in stack.iter_mut() {
                e.has_block_desc = true;
            }
        }
        if VOID_TAGS.contains(&name.as_str()) || tag_src.ends_with("/>") {
            i = tag_end;
            continue;
        }
        if name == "script" || name == "style" {
            let close = format!("</{name}");
            match html[tag_end..].to_ascii_lowercase().find(&close) {
                Some(p) => {
                    i = start_tag_end(html, tag_end + p).unwrap_or(b.len());
                }
                None => break,
            }
            continue;
        }
        stack.push(Open {
            id: next_id,
            glx_img: get_attr(tag_src, "data-glx").as_deref() == Some("img"),
            name,
            start: i,
            open_end: tag_end,
            has_block_desc: false,
        });
        next_id += 1;
        i = tag_end;
    }
    raws.sort_by_key(|r| r.start);
    raws.into_iter()
        .enumerate()
        .map(|(n, r)| Block {
            n: n + 1,
            insert_at: r.list.and_then(|id| list_ends.get(&id).copied()).unwrap_or(r.end),
            tag: r.tag,
            text: r.text,
            start: r.start,
            end: r.end,
            open_end: r.open_end,
        })
        .collect()
}

/// `[n] text` lines (the `{paragraphs}` placeholder).
pub fn format_paragraphs(blocks: &[Block]) -> String {
    blocks.iter().map(|b| format!("[{}] {}", b.n, b.text)).collect::<Vec<_>>().join("\n")
}

pub fn chapter_title(html: &str, fallback: &str) -> String {
    static TITLE: OnceLock<Regex> = OnceLock::new();
    static HEADING: OnceLock<Regex> = OnceLock::new();
    let mut title = rx(&TITLE, r"(?is)<title[^>]*>(.*?)</title>")
        .captures(html)
        .map(|c| tag_text(&c[1]))
        .unwrap_or_default();
    if title.is_empty() {
        title = rx(&HEADING, r"(?is)<h[1-3][^>]*>(.*?)</h[1-3]>")
            .captures(html)
            .map(|c| tag_text(&c[1]))
            .unwrap_or_default();
    }
    if title.is_empty() {
        fallback.to_string()
    } else {
        title
    }
}

// ---------------------------------------------------------------------------------------------
// Injection and strip (string level)
// ---------------------------------------------------------------------------------------------

pub const BOOK_WRAPPER_OPEN: &str = "<div class=\"glx-book\" data-glx=\"book\">";
const BOOK_WRAPPER_CLOSE: &str = "</div>";

fn figure_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(&CELL, r#"(?is)<figure\b[^>]*\bdata-glx\s*=\s*["']img["'][^>]*>.*?</figure>"#)
}

fn audio_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(&CELL, r#"(?is)<audio\b[^>]*\bdata-glx\s*=\s*["']audio["'][^>]*>.*?</audio>"#)
}

fn body_close_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(&CELL, r"(?i)</body\s*>")
}

pub fn figure_html(src: &str) -> String {
    format!(
        "<figure class=\"glx-figure\" data-glx=\"img\"><img class=\"glx-illustration\" src=\"{}\" alt=\"\"/></figure>",
        src.replace('"', "%22")
    )
}

fn strip_book_wrapper(text: &str) -> String {
    let Some(start) = text.find(BOOK_WRAPPER_OPEN) else {
        return text.to_string();
    };
    let mut t = text.to_string();
    if let Some(last) = body_close_re().find_iter(&t[start..]).last() {
        let end = start + last.start();
        if end >= BOOK_WRAPPER_CLOSE.len() && t[..end].ends_with(BOOK_WRAPPER_CLOSE) {
            t.replace_range(end - BOOK_WRAPPER_CLOSE.len()..end, "");
        }
    }
    t.replace_range(start..start + BOOK_WRAPPER_OPEN.len(), "");
    t
}

fn strip_start_tag(tag: &str) -> String {
    let marked: Vec<String> = get_attr(tag, "data-glx-cls")
        .map(|v| v.split_whitespace().map(String::from).collect())
        .unwrap_or_default();
    let mut text = tag.to_string();
    if let Some((ws, _, _, end)) = attr_span(&text, "data-glx-cls") {
        text.replace_range(ws..end, "");
    }
    if marked.is_empty() {
        return text;
    }
    if let Some((ws, vs, ve, end)) = attr_span(&text, "class") {
        let kept: Vec<&str> = text[vs..ve].split_whitespace().filter(|c| !marked.iter().any(|m| m == c)).collect();
        if kept.is_empty() {
            text.replace_range(ws..end, "");
        } else {
            let joined = kept.join(" ");
            text.replace_range(vs..ve, &joined);
        }
    }
    text
}

/// `html` without anything Glossarion inserted: every `[data-glx="img"]` figure, the narration
/// player, the `glx-book` wrapper, and each class named in a `data-glx-cls` attribute.
pub fn strip_injections(html: &str) -> String {
    static MARKED: OnceLock<Regex> = OnceLock::new();
    let text = figure_re().replace_all(html, "");
    let text = audio_re().replace_all(&text, "");
    let text = strip_book_wrapper(&text);
    rx(&MARKED, r"(?s)<[A-Za-z][A-Za-z0-9]*\b[^>]*\sdata-glx-cls\s*=[^>]*>")
        .replace_all(&text, |c: &regex::Captures| strip_start_tag(&c[0]))
        .into_owned()
}

pub fn has_injections(html: &str) -> bool {
    figure_re().is_match(html) || audio_re().is_match(html) || html.contains("data-glx-cls") || html.contains(BOOK_WRAPPER_OPEN)
}

/// `html` with its body content inside the `glx-book` wrapper.
pub fn wrap_book_body(html: &str) -> String {
    if html.contains(BOOK_WRAPPER_OPEN) {
        return html.to_string();
    }
    static BODY: OnceLock<Regex> = OnceLock::new();
    let body = rx(&BODY, r"(?i)<body\b[^>]*>").find(html);
    let close = body_close_re().find_iter(html).last();
    match (body, close) {
        (Some(b), Some(c)) if c.start() >= b.end() => format!(
            "{}{BOOK_WRAPPER_OPEN}{}{BOOK_WRAPPER_CLOSE}{}",
            &html[..b.end()],
            &html[b.end()..c.start()],
            &html[c.start()..]
        ),
        _ => html.to_string(),
    }
}

/// `_add_classes_to_start_tag`: the start tag with `classes` added to `class` and listed in
/// `data-glx-cls` (so [`strip_injections`] can take them off again).
pub fn add_classes_to_start_tag(tag: &str, classes: &[String]) -> String {
    let existing = get_attr(tag, "class");
    let current: Vec<String> = existing.as_deref().unwrap_or("").split_whitespace().map(String::from).collect();
    let marked: Vec<String> = get_attr(tag, "data-glx-cls")
        .unwrap_or_default()
        .split_whitespace()
        .map(String::from)
        .collect();
    let mut new: Vec<String> = Vec::new();
    for c in classes {
        if !current.contains(c) {
            new.push(c.clone());
        }
    }
    if new.is_empty() {
        return tag.to_string();
    }
    let close = if tag.ends_with("/>") { "/>" } else { ">" };
    let mut head = tag[..tag.len() - close.len()].to_string();
    match attr_span(&head, "class") {
        None => head.push_str(&format!(" class=\"{}\"", new.join(" "))),
        Some((_, vs, ve, _)) => {
            let old = head[vs..ve].to_string();
            let value = if old.is_empty() { new.join(" ") } else { format!("{old} {}", new.join(" ")) };
            head.replace_range(vs..ve, &value);
        }
    }
    let all_marked: Vec<String> = marked.iter().cloned().chain(new.iter().cloned()).collect();
    match attr_span(&head, "data-glx-cls") {
        Some((_, vs, ve, _)) if !marked.is_empty() => head.replace_range(vs..ve, &all_marked.join(" ")),
        _ => head.push_str(&format!(" data-glx-cls=\"{}\"", new.join(" "))),
    }
    head + close
}

/// Insert the figures (`(offset, src)`, in order) and the style classes (`(block, class)`) into
/// `html` (already stripped).
pub fn apply_plan(html: &str, images: &[(usize, String)], classes: &[(Block, String)], book_class: bool) -> String {
    // (start, end, is_tag, payload): insertions at an offset, or start-tag rewrites
    let mut edits: Vec<(usize, usize, bool, Vec<String>)> = Vec::new();
    for (block, name) in classes {
        match edits.iter_mut().find(|e| e.2 && e.0 == block.start) {
            Some(e) => e.3.push(name.clone()),
            None => edits.push((block.start, block.open_end, true, vec![name.clone()])),
        }
    }
    for (offset, src) in images {
        match edits.iter_mut().find(|e| !e.2 && e.0 == *offset) {
            Some(e) => e.3[0].push_str(&figure_html(src)),
            None => edits.push((*offset, *offset, false, vec![figure_html(src)])),
        }
    }
    // Python: sorted by (offset, 0 if insert else 1), reversed
    edits.sort_by(|a, b| (b.0, b.2 as u8).cmp(&(a.0, a.2 as u8)));
    let mut out = html.to_string();
    for (start, end, is_tag, payload) in edits {
        let start = start.min(out.len());
        if is_tag {
            let end = end.min(out.len()).max(start);
            let tag = add_classes_to_start_tag(&out[start..end], &payload);
            out.replace_range(start..end, &tag);
        } else {
            out.insert_str(start, &payload[0]);
        }
    }
    if book_class {
        out = wrap_book_body(&out);
    }
    out
}

pub fn replace_image_src(html: &str, old_src: &str, new_src: &str) -> String {
    html.replace(&format!("src=\"{old_src}\""), &format!("src=\"{new_src}\""))
}

pub fn remove_figure(html: &str, src: &str) -> String {
    let pattern = format!(
        r#"(?is)<figure\b[^>]*\bdata-glx\s*=\s*["']img["'][^>]*>\s*<img\b[^>]*src="{}"[^>]*>\s*</figure>"#,
        regex::escape(src)
    );
    match Regex::new(&pattern) {
        Ok(re) => re.replacen(html, 1, "").into_owned(),
        Err(_) => html.to_string(),
    }
}

// ---------------------------------------------------------------------------------------------
// Enable TTS narration (PySide6 `_narrate_chapter` / `tts_core.chapter_audio`)
// ---------------------------------------------------------------------------------------------

/// The folder (inside Interactive_Images) of the narration files.
pub const AUDIO_SUBFOLDER: &str = "audio";
pub const AUDIO_EXTENSIONS: [&str; 7] = ["mp3", "wav", "ogg", "m4a", "opus", "flac", "aac"];
/// A chapter longer than this is narrated in pieces (`tts_core.CHAPTER_CHUNK_CHARS`).
pub const CHAPTER_CHUNK_CHARS: usize = 4000;
/// Formats whose parts can be joined into one file.
pub const JOINABLE_EXTENSIONS: [&str; 3] = ["mp3", "wav", "pcm"];
pub const TTS_NO_TTS: &str = "no_tts";
pub const TTS_IN_PROGRESS: &str = "in_progress";
pub const TTS_COMPLETED: &str = "tts_completed";
pub const TTS_FAILED: &str = "failed";

/// `Glossarion_ch012`: the file stem of a chapter's narration.
pub fn audio_stem(chapter_position: usize) -> String {
    format!("{IMAGE_PREFIX}ch{chapter_position:03}")
}

/// `Interactive_Images/audio/Glossarion_ch012.mp3`.
pub fn audio_src(filename: &str) -> String {
    format!("{INTERACTIVE_FOLDER}/{AUDIO_SUBFOLDER}/{filename}")
}

pub fn audio_dir(output_dir: &Path) -> PathBuf {
    interactive_dir(output_dir).join(AUDIO_SUBFOLDER)
}

/// The name of a chapter's non-empty narration file in the audio folder, or None.
pub fn chapter_audio_on_disk(output_dir: &Path, chapter_position: usize) -> Option<String> {
    let stem = audio_stem(chapter_position);
    AUDIO_EXTENSIONS.iter().map(|ext| format!("{stem}.{ext}")).find(|name| {
        std::fs::metadata(audio_dir(output_dir).join(name)).map(|m| m.is_file() && m.len() > 0).unwrap_or(false)
    })
}

pub fn audio_html(src: &str) -> String {
    format!(
        "<audio class=\"glx-audio\" data-glx=\"audio\" controls=\"controls\" preload=\"none\" src=\"{}\"></audio>",
        src.replace('"', "%22")
    )
}

/// `apply_audio`: `html` with the narration player as the first thing of the chapter body (inside
/// the `glx-book` wrapper when there is one). An earlier player is replaced.
pub fn apply_audio(html: &str, src: &str) -> String {
    let text = audio_re().replace_all(html, "").into_owned();
    let at = match text.find(BOOK_WRAPPER_OPEN) {
        Some(w) => w + BOOK_WRAPPER_OPEN.len(),
        None => {
            static BODY: OnceLock<Regex> = OnceLock::new();
            rx(&BODY, r"(?i)<body\b[^>]*>").find(&text).map(|b| b.end()).unwrap_or(0)
        }
    };
    format!("{}{}{}", &text[..at], audio_html(src), &text[at..])
}

pub fn has_audio(html: &str) -> bool {
    audio_re().is_match(html)
}

/// `sniff_audio`: "mp3" / "wav" / "" from the first bytes.
pub fn sniff_audio(data: &[u8]) -> &'static str {
    if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WAVE" {
        return "wav";
    }
    if data.starts_with(b"ID3") || (data.len() >= 2 && data[0] == 0xFF && (data[1] & 0xE0) == 0xE0) {
        return "mp3";
    }
    ""
}

/// `(format chunk, sample data)` of a WAV file.
fn wav_parts(data: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    if sniff_audio(data) != "wav" {
        return Err(anyhow!("not a WAV file"));
    }
    let (mut fmt, mut samples) = (None, None);
    let mut i = 12usize;
    while i + 8 <= data.len() {
        let id = &data[i..i + 4];
        let size = u32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]) as usize;
        let start = i + 8;
        let end = (start + size).min(data.len());
        if id == b"fmt " {
            fmt = Some(data[start..end].to_vec());
        } else if id == b"data" {
            samples = Some(data[start..end].to_vec());
        }
        i = start + size + (size & 1);
    }
    match (fmt, samples) {
        (Some(f), Some(s)) => Ok((f, s)),
        _ => Err(anyhow!("a WAV part has no format or data chunk")),
    }
}

/// `join_wav`: one WAV from several with the same sample format.
pub fn join_wav(parts: &[Vec<u8>]) -> Result<Vec<u8>> {
    let mut fmt: Option<Vec<u8>> = None;
    let mut samples = Vec::new();
    for part in parts.iter().filter(|p| !p.is_empty()) {
        let (f, s) = wav_parts(part)?;
        // channels, sample rate and bits per sample decide whether the parts can be joined
        let shape = |f: &[u8]| (f.get(2..8).map(<[u8]>::to_vec), f.get(14..16).map(<[u8]>::to_vec));
        match &fmt {
            None => fmt = Some(f),
            Some(first) if shape(first) != shape(&f) => {
                return Err(anyhow!("the WAV parts differ in format and cannot be joined"))
            }
            _ => {}
        }
        samples.extend_from_slice(&s);
    }
    let Some(fmt) = fmt else { return Ok(Vec::new()) };
    let mut out = Vec::with_capacity(samples.len() + fmt.len() + 28);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + 8 + fmt.len() + 8 + samples.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    out.extend_from_slice(&fmt);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    out.extend_from_slice(&samples);
    Ok(out)
}

/// `join_audio_parts`: `(data, ext)` from the parts of a chapter, by what the parts really are (a
/// part with no recognisable header counts as `expected`).
pub fn join_audio_parts(blobs: &[Vec<u8>], expected: &str) -> Result<(Vec<u8>, String)> {
    let blobs: Vec<Vec<u8>> = blobs.iter().filter(|b| !b.is_empty()).cloned().collect();
    if blobs.is_empty() {
        return Ok((Vec::new(), String::new()));
    }
    let mut kinds: Vec<String> = Vec::new();
    for b in &blobs {
        let k = match sniff_audio(b) {
            "" => expected.to_string(),
            k => k.to_string(),
        };
        if !kinds.contains(&k) {
            kinds.push(k);
        }
    }
    if blobs.len() == 1 {
        return Ok((blobs.into_iter().next().unwrap_or_default(), kinds.remove(0)));
    }
    match kinds.as_slice() {
        [k] if k == "mp3" => Ok((glossarion_extras::tts::join_mp3(&blobs), "mp3".into())),
        [k] if k == "wav" => Ok((join_wav(&blobs)?, "wav".into())),
        [k] if k == "pcm" => Ok((blobs.concat(), "pcm".into())),
        _ => Err(anyhow!(
            "the audio parts of this chapter are not all MP3 or all WAV and cannot be joined; set the TTS audio format to mp3"
        )),
    }
}

/// `tts_record`: a chapter's narration record (the Audio output mode's keys).
pub fn tts_record(status: &str, rel_path: &str, error: &str) -> Value {
    let at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let mut record = json!({"tts_status": status, "tts_at": at});
    if !rel_path.is_empty() {
        record["tts_file"] = json!(rel_path);
    }
    if !error.is_empty() {
        record["tts_error"] = json!(error);
    }
    record
}

/// `html` (rebuilt from the stripped original) with the original's narration player put back.
pub fn carry_audio(original: &str, html: &str) -> String {
    let Some(m) = audio_re().find(original) else {
        return html.to_string();
    };
    let tag = m.as_str().to_string();
    if get_attr(&tag, "src").is_none() {
        return html.to_string();
    }
    let text = audio_re().replace_all(html, "").into_owned();
    let at = match text.find(BOOK_WRAPPER_OPEN) {
        Some(w) => w + BOOK_WRAPPER_OPEN.len(),
        None => {
            static BODY: OnceLock<Regex> = OnceLock::new();
            rx(&BODY, r"(?i)<body\b[^>]*>").find(&text).map(|b| b.end()).unwrap_or(0)
        }
    };
    format!("{}{}{}", &text[..at], tag, &text[at..])
}

// ---------------------------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PlannedImage {
    pub after_paragraph: i64,
    pub quote: String,
    pub characters: Vec<String>,
    pub prompt: String,
    /// name in the plan -> glossary display name
    pub matched: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PlannedClass {
    pub paragraph: i64,
    pub quote: String,
    pub css_class: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Plan {
    pub images: Vec<PlannedImage>,
    pub classes: Vec<PlannedClass>,
    pub warnings: Vec<String>,
}

/// The first JSON object in a model reply (code fences and leading prose tolerated).
pub fn extract_json_object(text: &str) -> Result<Map<String, Value>> {
    static FENCE: OnceLock<Regex> = OnceLock::new();
    let mut candidates: Vec<&str> = Vec::new();
    if let Some(c) = rx(&FENCE, r"(?is)```(?:json)?\s*\n?(.*?)```").captures(text) {
        candidates.push(c.get(1).map(|m| m.as_str()).unwrap_or(""));
    }
    candidates.push(text);
    for candidate in candidates {
        let mut from = 0;
        while let Some(p) = candidate[from..].find('{') {
            let pos = from + p;
            let mut stream = serde_json::Deserializer::from_str(&candidate[pos..]).into_iter::<Value>();
            if let Some(Ok(Value::Object(m))) = stream.next() {
                return Ok(m);
            }
            from = pos + 1;
        }
    }
    Err(anyhow!("plan was not JSON"))
}

fn plan_int(v: Option<&Value>) -> Option<i64> {
    match v? {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.trim().trim_matches(|c: char| c == '[' || c == ']').parse::<i64>().ok(),
        _ => None,
    }
}

fn value_text(v: Option<&Value>) -> String {
    match v {
        Some(v) if truthy(v) => norm_space(&py_str(v)),
        _ => String::new(),
    }
}

/// The glossary name of a planned character: exact, then case-insensitive.
pub fn match_name(name: &str, glossary_names: &[(String, String)]) -> Option<String> {
    let name = norm_space(name);
    if name.is_empty() || glossary_names.is_empty() {
        return None;
    }
    if let Some((_, d)) = glossary_names.iter().find(|(k, _)| *k == name) {
        return Some(d.clone());
    }
    let folded = fold(&name);
    glossary_names.iter().find(|(k, _)| fold(k) == folded).map(|(_, d)| d.clone())
}

/// A planner reply as a [`Plan`]: images capped at `max_images`, entries without a prompt dropped.
/// Style classes keep only names in `allowed_classes` (the active style's assignable classes).
pub fn parse_plan(
    text: &str,
    allowed_classes: &[String],
    max_images: usize,
    glossary_names: &[(String, String)],
) -> Result<Plan> {
    let data = extract_json_object(text)?;
    let mut plan = Plan::default();
    if let Some(Value::Array(items)) = data.get("images") {
        for item in items {
            let Some(obj) = item.as_object() else { continue };
            let prompt = value_text(obj.get("prompt"));
            if prompt.is_empty() {
                plan.warnings.push("dropped an image without a prompt".into());
                continue;
            }
            let number = plan_int(obj.get("after_paragraph")).unwrap_or(0);
            let raw: Vec<String> = match obj.get("characters") {
                Some(Value::String(s)) => s.split(|c: char| c == ',' || c == ';').map(String::from).collect(),
                Some(Value::Array(a)) => a.iter().map(|x| if truthy(x) { py_str(x) } else { String::new() }).collect(),
                _ => Vec::new(),
            };
            let mut chars: Vec<String> = Vec::new();
            for name in raw {
                let name = norm_space(&name);
                if !name.is_empty() && !chars.contains(&name) {
                    chars.push(name);
                }
            }
            let matched = chars
                .iter()
                .filter_map(|n| match_name(n, glossary_names).map(|hit| (n.clone(), hit)))
                .collect();
            plan.images.push(PlannedImage {
                after_paragraph: number,
                quote: value_text(obj.get("quote")),
                characters: chars,
                prompt,
                matched,
            });
        }
    }
    if plan.images.len() > max_images {
        plan.warnings.push(format!("kept {max_images} of {} images", plan.images.len()));
        plan.images.truncate(max_images);
    }
    if let Some(Value::Array(items)) = data.get("classes") {
        for item in items {
            let Some(obj) = item.as_object() else { continue };
            let name = obj.get("class").map(py_str).unwrap_or_default();
            let name = name.trim().trim_start_matches('.').to_string();
            let Some(number) = plan_int(obj.get("paragraph")) else { continue };
            if name.is_empty() {
                continue;
            }
            if !allowed_classes.iter().any(|c| *c == name) {
                plan.warnings.push(format!("dropped unknown class '{name}'"));
                continue;
            }
            plan.classes.push(PlannedClass { paragraph: number, quote: value_text(obj.get("quote")), css_class: name });
        }
    }
    Ok(plan)
}

/// One plan from per-chunk plans: images and classes sorted by paragraph, images capped.
pub fn merge_plans(plans: Vec<Plan>, max_images: usize) -> Plan {
    let mut merged = Plan::default();
    for p in plans {
        merged.images.extend(p.images);
        merged.classes.extend(p.classes);
        merged.warnings.extend(p.warnings);
    }
    merged.images.sort_by_key(|i| i.after_paragraph);
    merged.classes.sort_by_key(|c| c.paragraph);
    merged.images.truncate(max_images);
    merged
}

/// Consecutive runs of blocks whose `[n] text` lines fit `budget` tokens (minus `overhead`); a
/// block is never split. `budget` 0 = one chunk.
pub fn chunk_blocks(blocks: &[Block], budget: usize, overhead: usize) -> Vec<Vec<Block>> {
    if blocks.is_empty() {
        return Vec::new();
    }
    if budget == 0 {
        return vec![blocks.to_vec()];
    }
    let room = budget.saturating_sub(overhead).max(1);
    let mut chunks = Vec::new();
    let mut current: Vec<Block> = Vec::new();
    let mut used = 0usize;
    for b in blocks {
        let cost = crate::chunker::count_tokens(&format!("[{}] {}\n", b.n, b.text)).max(1);
        if !current.is_empty() && used + cost > room {
            chunks.push(std::mem::take(&mut current));
            used = 0;
        }
        current.push(b.clone());
        used += cost;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// `{images_per_chapter}` of one chunk: its share of the chapter's images (rounded up).
pub fn chunk_image_share(max_images: usize, chunk_len: usize, total_len: usize) -> usize {
    if total_len == 0 || max_images == 0 {
        return 0;
    }
    max_images.min((max_images * chunk_len).div_ceil(total_len))
}

/// `[(prompt, chunk, images for the chunk)]`: the whole chapter when it fits `budget` tokens, else
/// block-aligned chunks (global paragraph numbers, each with its share of the pictures).
/// `priority`: `{priority_characters}` ([`priority_characters_text`]; '' removes its line).
#[allow(clippy::too_many_arguments)]
pub fn build_planner_prompts(
    s: &Settings,
    blocks: &[Block],
    title: &str,
    names: &[String],
    css_classes: &[String],
    budget: usize,
    per_chapter: usize,
    priority: &str,
) -> Vec<(String, Vec<Block>, usize)> {
    let fill = |count: usize, paragraphs: String| {
        fill_placeholders(
            &s.planner_prompt,
            &[
                ("images_per_chapter", count.to_string()),
                ("character_names", names.join("\n")),
                ("priority_characters", priority.to_string()),
                ("image_subjects", s.subjects_text()),
                ("css_classes", css_classes.join("\n")),
                ("chapter_title", title.to_string()),
                ("paragraphs", paragraphs),
            ],
            &LINE_DROP_PLACEHOLDERS,
        )
    };
    let overhead = crate::chunker::count_tokens(&fill(per_chapter, String::new()));
    let chunks = chunk_blocks(blocks, budget, overhead);
    let single = chunks.len() == 1;
    chunks
        .into_iter()
        .map(|chunk| {
            let share = if single {
                per_chapter
            } else {
                chunk_image_share(per_chapter, chunk.len(), blocks.len())
            };
            (fill(share, format_paragraphs(&chunk)), chunk, share)
        })
        .collect()
}

fn norm_match(text: &str) -> String {
    let mapped: String = text
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect();
    norm_space(&mapped)
}

/// Python `difflib.SequenceMatcher(None, a, b).ratio()`.
pub fn seq_ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    fn longest(a: &[char], b: &[char], alo: usize, ahi: usize, blo: usize, bhi: usize) -> (usize, usize, usize) {
        let (mut bi, mut bj, mut bk) = (alo, blo, 0usize);
        let mut prev = vec![0usize; bhi - blo + 1];
        for i in alo..ahi {
            let mut cur = vec![0usize; bhi - blo + 1];
            for j in blo..bhi {
                if a[i] == b[j] {
                    let k = prev[j - blo] + 1;
                    cur[j - blo + 1] = k;
                    if k > bk {
                        bi = i + 1 - k;
                        bj = j + 1 - k;
                        bk = k;
                    }
                }
            }
            prev = cur;
        }
        (bi, bj, bk)
    }
    let mut matches = 0usize;
    let mut queue = vec![(0usize, a.len(), 0usize, b.len())];
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        if alo >= ahi || blo >= bhi {
            continue;
        }
        let (i, j, k) = longest(&a, &b, alo, ahi, blo, bhi);
        if k == 0 {
            continue;
        }
        matches += k;
        queue.push((alo, i, blo, j));
        queue.push((i + k, ahi, j + k, bhi));
    }
    2.0 * matches as f64 / total as f64
}

/// The block a plan item means: block `number` when its text starts with `quote` (or nearly),
/// else the block whose start best matches `quote`; None if none reaches the threshold.
pub fn locate_block<'a>(blocks: &'a [Block], number: i64, quote: &str) -> Option<&'a Block> {
    const THRESHOLD: f64 = 0.8;
    let by_number = |n: i64| blocks.iter().find(|b| b.n as i64 == n);
    let wanted = norm_match(quote);
    if wanted.is_empty() {
        return by_number(number);
    }
    let wanted_len = wanted.chars().count();
    let score = |b: &Block| -> f64 {
        let text = norm_match(&b.text);
        if text.starts_with(&wanted) {
            return 1.0;
        }
        let head: String = text.chars().take(wanted_len).collect();
        let mut ratio = if head.is_empty() { 0.0 } else { seq_ratio(&head, &wanted) };
        if ratio < THRESHOLD && text.contains(&wanted) {
            ratio = ratio.max(THRESHOLD);
        }
        ratio
    };
    if let Some(b) = by_number(number) {
        if score(b) >= THRESHOLD {
            return Some(b);
        }
    }
    let mut best: Option<&Block> = None;
    let mut best_score = 0.0;
    for c in blocks {
        let v = score(c);
        let closer = best
            .map(|b| (c.n as i64 - number).abs() < (b.n as i64 - number).abs())
            .unwrap_or(false);
        if v > best_score || (v == best_score && closer) {
            best = Some(c);
            best_score = v;
        }
    }
    if best_score >= THRESHOLD {
        best
    } else {
        None
    }
}

// ---------------------------------------------------------------------------------------------
// Glossary characters
// ---------------------------------------------------------------------------------------------

/// A glossary row as Interactive Images reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GEntry {
    pub kind: String,
    pub translated: String,
    pub raw: String,
    pub aliases: Vec<String>,
    pub gender: String,
    pub description: String,
    /// The other names of this character (same-character links of the Relations Tracker, folded in
    /// by [`merge_linked_entries`]): `(display name, description)` of each linked row.
    pub linked: Vec<(String, String)>,
    /// The entry type of each row of `linked` ("" = none given).
    pub linked_kinds: Vec<String>,
    /// The earlier descriptions the Description tracker kept of this row (oldest first; [`attach_previous_descriptions`]).
    pub previous: Vec<String>,
    /// `(display name, earlier descriptions)` of each linked row that has any.
    pub linked_previous: Vec<(String, Vec<String>)>,
}

impl GEntry {
    pub fn from_term(t: &GlossaryTerm) -> Self {
        Self {
            kind: t.category.trim().to_lowercase(),
            translated: t.translation.clone(),
            raw: t.source.clone(),
            aliases: t.aliases.clone(),
            gender: t.gender.clone(),
            description: t.note.clone(),
            linked: Vec::new(),
            linked_kinds: Vec::new(),
            previous: Vec::new(),
            linked_previous: Vec::new(),
        }
    }

    fn display(&self) -> String {
        let t = norm_space(&self.translated);
        if t.is_empty() {
            norm_space(&self.raw)
        } else {
            t
        }
    }

    fn is_character_row(&self) -> bool {
        self.kind.is_empty() || self.kind.starts_with("char")
    }
}

/// The book's Relations Tracker (`relations_tracker.json` beside `glossary.csv`) while relations
/// tracking (`glossary_enable_relations_tracker`) is on; None otherwise.
/// With the Description tracker on (`cfg`), each entry the tracker beside the book's glossary kept earlier
/// descriptions of gets the newest "Max previous descriptions" of them in `previous` (oldest first, never its
/// current description). Returns how many got any
/// (PySide6 `attach_previous_descriptions`).
pub fn attach_previous_descriptions(entries: &mut [GEntry], cfg: &Map<String, Value>, out_dir: &Path) -> usize {
    use glossarion_core::description_tracker as dt;
    // "Max previous descriptions": the newest N (0 = none)
    let limit = dt::max_previous(cfg);
    if entries.is_empty() || !dt::TrackerSettings::from_map(cfg).enabled || limit == 0 {
        return 0;
    }
    let glossary = glossarion_core::relations_tracking::glossary_with_sidecar(
        &out_dir.join("glossary.csv"),
        &[dt::tracker_path_for_glossary],
    );
    let tracker = dt::load_tracker(&dt::tracker_path_for_glossary(&glossary));
    let mut count = 0;
    for e in entries.iter_mut() {
        let name = if e.raw.trim().is_empty() { &e.translated } else { &e.raw };
        e.previous = dt::newest(dt::previous_descriptions(&tracker, name, &e.description), limit);
        if !e.previous.is_empty() {
            count += 1;
        }
    }
    count
}

/// The name of the extra column the earlier descriptions go in (the column glossary refinement sends; PySide6
/// `PREVIOUS_DESCRIPTIONS_FIELD`).
pub const PREVIOUS_DESCRIPTIONS_FIELD: &str = "previous_descriptions";

/// `description` plus the extra `previous_descriptions` column when `previous` (the Description tracker's earlier
/// descriptions, oldest first) has any: `a young mage | previous_descriptions: a child | an orphan`. Data only, the
/// column's name and values (joined with ' | ', each once, never the current description); no added words (PySide6
/// `description_with_previous`).
pub fn description_with_previous(description: &str, previous: &[String]) -> String {
    let current = norm_space(description);
    let mut items: Vec<String> = Vec::new();
    for item in previous {
        let text = norm_space(item);
        if !text.is_empty() && fold(&text) != fold(&current) && items.iter().all(|i| fold(i) != fold(&text)) {
            items.push(text);
        }
    }
    if items.is_empty() {
        return current;
    }
    let column = format!("{PREVIOUS_DESCRIPTIONS_FIELD}: {}", items.join(" | "));
    if current.is_empty() { column } else { format!("{current} | {column}") }
}

/// `{glossary_entry}` of the profile prompts: the entry's glossary lines whose descriptions also carry the
/// `previous_descriptions` column of the rows the Description tracker kept earlier descriptions of (PySide6
/// `profile_entry_text`).
pub fn profile_entry_text_of(found: &[&GEntry], name: &str, s: &Settings) -> String {
    entry_text_with(found, name, s, true)
}

/// [`profile_entry_text_of`] of `name` in `entries`.
pub fn profile_entry_text(entries: &[GEntry], name: &str, s: &Settings) -> String {
    profile_entry_text_of(&character_entries(entries, name), name, s)
}

pub fn load_relations_tracker(cfg: &Map<String, Value>, out_dir: &Path) -> Option<Value> {
    use glossarion_core::relations_tracking as links;
    if !cfg.get(links::CONFIG_ENABLE).map(py_bool).unwrap_or(false) {
        return None;
    }
    // beside the book's glossary.csv, else beside its own glossary in the Glossary folder
    let glossary = links::glossary_with_sidecar(&out_dir.join("glossary.csv"), &[links::tracker_path_for_glossary]);
    links::load_for_glossary(&glossary)
}

/// One character under several glossary names: the rows of a same-character group (Relations
/// Tracker links) become ONE row, the main name's (the first row of another name of the group when
/// the main has none). Its aliases take every spelling of the other rows (so passages, mentions and
/// planned names of any of them resolve to the main) and `linked` keeps each other row's name and
/// description. No tracker, or no links: the rows are returned unchanged.
pub fn merge_linked_entries(entries: Vec<GEntry>, tracker: Option<&Value>) -> Vec<GEntry> {
    use glossarion_core::relations_tracking as links;
    let Some(tracker) = tracker else { return entries };
    let groups = links::character_groups(tracker);
    if groups.is_empty() {
        return entries;
    }
    let mut entries = entries;
    let keys: Vec<String> = entries.iter().map(|e| links::tracker_key(&e.raw)).collect();
    let mut removed = vec![false; entries.len()];
    let mut rows_of: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, k) in keys.iter().enumerate() {
        rows_of.entry(k.as_str()).or_default().push(i);
    }
    for g in &groups {
        let mut rows: Vec<usize> = Vec::new();
        for k in std::iter::once(&g.main).chain(g.aliases.iter()) {
            if k.is_empty() {
                continue;
            }
            rows.extend(rows_of.get(k.as_str()).into_iter().flatten().copied().filter(|&i| !removed[i]));
        }
        let Some(&host) = rows.first() else { continue };
        let host_key = keys[host].clone();
        for i in rows.into_iter().filter(|&i| keys[i] != host_key) {
            let other = entries[i].clone();
            let h = &mut entries[host];
            for spelling in std::iter::once(&other.translated).chain(std::iter::once(&other.raw)).chain(other.aliases.iter()) {
                let s = norm_space(spelling);
                if s.is_empty() {
                    continue;
                }
                let folded = fold(&s);
                let known = std::iter::once(&h.translated)
                    .chain(std::iter::once(&h.raw))
                    .chain(h.aliases.iter())
                    .any(|x| fold(&norm_space(x)) == folded);
                if !known {
                    h.aliases.push(s);
                }
            }
            let display = other.display();
            if !display.is_empty() {
                h.linked.push((display.clone(), other.description.clone()));
                h.linked_kinds.push(other.kind.clone());
                if !other.previous.is_empty() {
                    h.linked_previous.push((display, other.previous.clone()));
                }
            }
            h.linked.extend(other.linked.iter().cloned());
            h.linked_kinds.extend(other.linked_kinds.iter().cloned());
            h.linked_previous.extend(other.linked_previous.iter().cloned());
            removed[i] = true;
        }
    }
    entries.into_iter().zip(removed).filter(|(_, r)| !r).map(|(e, _)| e).collect()
}

fn type_names(types: &[String]) -> HashSet<String> {
    let mut names = HashSet::new();
    for t in types {
        let t = t.trim().to_lowercase();
        if t.is_empty() {
            continue;
        }
        names.insert(t.clone());
        names.insert(match t.strip_suffix('s') {
            Some(s) => s.to_string(),
            None => format!("{t}s"),
        });
    }
    names
}

/// The Emergency Glossary Compliance entry-type filter (Characters / All / Custom).
pub fn entry_type_allowed(kind: &str, mode: &str, custom_types: &[String]) -> bool {
    let kind = kind.trim().to_lowercase();
    match mode.trim().to_lowercase().as_str() {
        "all" => true,
        "custom" if !custom_types.is_empty() => type_names(custom_types).contains(&kind),
        _ => kind == "character",
    }
}

/// The number of letters in `text`.
pub fn entry_letters(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphabetic()).count()
}

/// An entry's translated name, raw name and aliases: single-spaced, case-folded, each once, no empty ones.
fn entry_spellings(e: &GEntry) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in std::iter::once(&e.translated).chain(std::iter::once(&e.raw)).chain(e.aliases.iter()) {
        let s = fold(&norm_space(s));
        if !s.is_empty() && !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

/// The glossary entries whose translated name, raw name or alias is `name` (case-insensitive). For
/// many names, ask a [`SpellingIndex`] instead: this reads the whole glossary each time.
pub fn character_entries<'a>(entries: &'a [GEntry], name: &str) -> Vec<&'a GEntry> {
    let folded = fold(&norm_space(name));
    if folded.is_empty() {
        return Vec::new();
    }
    entries.iter().filter(|e| entry_spellings(e).contains(&folded)).collect()
}

/// `{folded spelling: entries in glossary order}` of a glossary, built once (PySide6 `_spelling_index`).
/// Asking [`character_entries`] once per name re-read the whole glossary every time: a book with a
/// thousand entries and a few hundred picks froze Pick characters.
pub struct SpellingIndex<'a> {
    entries: &'a [GEntry],
    by_spelling: HashMap<String, Vec<usize>>,
    /// `{folded name part: entries}` for [`SpellingIndex::spellings`], built when first asked.
    parts: std::cell::OnceCell<HashMap<String, Vec<usize>>>,
}

impl<'a> SpellingIndex<'a> {
    pub fn new(entries: &'a [GEntry]) -> Self {
        let mut by_spelling: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, e) in entries.iter().enumerate() {
            for s in entry_spellings(e) {
                by_spelling.entry(s).or_default().push(i);
            }
        }
        Self { entries, by_spelling, parts: std::cell::OnceCell::new() }
    }

    fn indices(&self, name: &str) -> &[usize] {
        self.by_spelling.get(&fold(&norm_space(name))).map(Vec::as_slice).unwrap_or(&[])
    }

    /// [`character_entries`] of `name`.
    pub fn entries_of(&self, name: &str) -> Vec<&'a GEntry> {
        let entries = self.entries;
        self.indices(name).iter().map(|&i| &entries[i]).collect()
    }

    /// Every folded spelling of `name`'s glossary entries, its own included.
    fn name_spellings(&self, name: &str) -> HashSet<String> {
        let mut out: HashSet<String> = HashSet::from([fold(name)]);
        for e in self.entries_of(name) {
            out.extend(entry_spellings(e));
        }
        out
    }

    /// [`character_spellings`] of `name`.
    pub fn spellings(&self, name: &str) -> Vec<String> {
        let found = self.indices(name);
        let full = norm_space(name);
        let mut spellings = vec![full.clone()];
        for &i in found {
            for alias in &self.entries[i].aliases {
                let alias = norm_space(alias);
                if !alias.is_empty() && entry_letters(&alias) >= 1 && !spellings.contains(&alias) {
                    spellings.push(alias);
                }
            }
        }
        // a name part another entry shares is no spelling of this character
        let parts = self.parts.get_or_init(|| {
            let mut parts: HashMap<String, Vec<usize>> = HashMap::new();
            for (i, e) in self.entries.iter().enumerate() {
                for t in std::iter::once(&e.translated).chain(e.aliases.iter()) {
                    for p in name_parts(t) {
                        if entry_letters(&p) >= 3 {
                            let rows = parts.entry(fold(&p)).or_default();
                            if rows.last() != Some(&i) {
                                rows.push(i);
                            }
                        }
                    }
                }
            }
            parts
        });
        let taken = |p: &str| parts.get(&fold(p)).is_some_and(|rows| rows.iter().any(|i| !found.contains(i)));
        let parts_of_name = name_parts(&full);
        if parts_of_name.len() > 1 {
            for p in parts_of_name {
                if entry_letters(&p) >= 3 && !taken(&p) && !spellings.contains(&p) {
                    spellings.push(p);
                }
            }
        }
        spellings.into_iter().filter(|s| !s.is_empty()).collect()
    }

    /// [`character_entry_text`] of `name`.
    pub fn entry_text(&self, name: &str, s: &Settings) -> String {
        entry_text_of(&self.entries_of(name), name, s)
    }

    /// [`entry_gender`] of `name`.
    pub fn gender(&self, name: &str) -> String {
        gender_of(&self.entries_of(name))
    }

    /// The original (raw) name of the entry shown as `name` (several entries: each once, ", " between them), '' when it
    /// has none. An entry that only has `name` as an alias is another character.
    pub fn raw_name(&self, name: &str) -> String {
        let shown = fold(&norm_space(name));
        let mut raws: Vec<String> = Vec::new();
        for e in self.entries_of(name).into_iter().filter(|e| fold(&e.display()) == shown) {
            let raw = norm_space(&e.raw);
            if !raw.is_empty() && !raws.contains(&raw) {
                raws.push(raw);
            }
        }
        raws.join(", ")
    }
}

/// The words of a name (split at spaces and hyphens).
fn name_parts(t: &str) -> Vec<String> {
    norm_space(t).split(|c: char| c.is_whitespace() || c == '-').filter(|p| !p.is_empty()).map(String::from).collect()
}

/// The characters of `references.json` that the glossary does not have under any spelling.
pub fn hand_added_names(refs: &References, entries: &[GEntry]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if refs.characters.is_empty() {
        return out;
    }
    let index = SpellingIndex::new(entries);
    let mut seen: HashSet<String> = HashSet::new();
    for (name, _) in &refs.characters {
        let name = norm_space(name);
        if !name.is_empty() && index.indices(&name).is_empty() && seen.insert(fold(&name)) {
            out.push(name);
        }
    }
    out
}

/// `{spelling: display name}` (ordered): the translated name is the display name; the raw name and
/// aliases point at it. Character rows first; hand-added characters map to themselves.
pub fn glossary_name_map(entries: &[GEntry], refs: &References) -> Vec<(String, String)> {
    let mut names: Vec<(String, String)> = Vec::new();
    let mut known: HashSet<String> = HashSet::new();
    let mut add = |k: String, v: String, names: &mut Vec<(String, String)>| {
        if !k.is_empty() && known.insert(k.clone()) {
            names.push((k, v));
        }
    };
    for n in hand_added_names(refs, entries) {
        add(n.clone(), n, &mut names);
    }
    let mut ordered: Vec<&GEntry> = entries.iter().collect();
    ordered.sort_by_key(|e| if e.kind.starts_with("char") { 0 } else { 1 });
    for e in ordered {
        let display = e.display();
        if display.is_empty() {
            continue;
        }
        for spelling in std::iter::once(&e.translated).chain(std::iter::once(&e.raw)).chain(e.aliases.iter()) {
            add(norm_space(spelling), display.clone(), &mut names);
        }
    }
    names
}

/// The shown name of the glossary entry `typed` stands for (any case): its shown name, else its original (raw) name or an
/// alias, the character rows first. None: the glossary does not have it.
pub fn glossary_character(entries: &[GEntry], typed: &str) -> Option<String> {
    let folded = fold(&norm_space(typed));
    if folded.is_empty() {
        return None;
    }
    let mut ordered: Vec<&GEntry> = entries.iter().collect();
    ordered.sort_by_key(|e| if e.kind.starts_with("char") { 0 } else { 1 });
    ordered
        .iter()
        .find(|e| fold(&e.display()) == folded)
        .or_else(|| ordered.iter().find(|e| entry_spellings(e).contains(&folded)))
        .map(|e| e.display())
}

/// Display names of the glossary's characters (`{character_names}`), then the hand-added ones.
pub fn character_names(entries: &[GEntry], refs: &References) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for e in entries {
        if !e.is_character_row() {
            continue;
        }
        let n = e.display();
        if !n.is_empty() && seen.insert(n.clone()) {
            out.push(n);
        }
    }
    let folded: HashSet<String> = out.iter().map(|o| fold(o)).collect();
    for n in hand_added_names(refs, entries) {
        if !folded.contains(&fold(&n)) {
            out.push(n);
        }
    }
    out
}

/// The glossary entries the Which Characters filter selects (entry types, minimum letters), in
/// glossary order, each once, no cap.
pub fn filtered_glossary_characters(entries: &[GEntry], s: &Settings) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for e in entries {
        let kind = if e.kind.trim().is_empty() { "character".to_string() } else { e.kind.trim().to_lowercase() };
        if !entry_type_allowed(&kind, &s.reference_mode, &s.reference_custom_types) {
            continue;
        }
        let name = e.display();
        if name.is_empty() || seen.contains(&fold(&name)) || entry_letters(&name) < s.reference_min_chars {
            continue;
        }
        seen.insert(fold(&name));
        names.push(name);
    }
    names
}

/// `(display name, entry type)` the Pick characters list offers (PySide6 `pick_pool`): every glossary
/// entry of any type, in glossary order, each name once (an entry without a type is a character). A
/// pick bypasses the entry-type and minimum-letter filters: you chose it.
pub fn pick_pool(entries: &[GEntry]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for e in entries {
        let name = e.display();
        if name.is_empty() || !seen.insert(fold(&name)) {
            continue;
        }
        let kind = if e.kind.trim().is_empty() { "character".to_string() } else { e.kind.trim().to_lowercase() };
        out.push((name, kind));
    }
    out
}

/// `{main display name: [(display name, entry type)]}` of the rows linked as the same character
/// ([`merge_linked_entries`]): Pick characters lists them under the main name, in blue, and one tick is for all of
/// them (PySide6 `pick_links`).
pub fn pick_links(entries: &[GEntry]) -> HashMap<String, Vec<(String, String)>> {
    let mut taken: HashSet<String> = pick_pool_names(entries).iter().map(|n| fold(n)).collect();
    let mut out: HashMap<String, Vec<(String, String)>> = HashMap::new();
    for e in entries {
        for (i, (name, _)) in e.linked.iter().enumerate() {
            let name = norm_space(name);
            if name.is_empty() || !taken.insert(fold(&name)) {
                continue;
            }
            let kind = e.linked_kinds.get(i).map(|k| k.trim().to_lowercase()).filter(|k| !k.is_empty());
            out.entry(e.display()).or_default().push((name, kind.unwrap_or_else(|| "character".into())));
        }
    }
    out
}

fn pick_pool_names(entries: &[GEntry]) -> Vec<String> {
    pick_pool(entries).into_iter().map(|(n, _)| n).collect()
}

/// The ones of `names` (glossary display names) that `picked` names, by the display name or the raw
/// name or an alias of its entry (a pick survives a changed translated name), in the order of `names`.
pub fn picked_among(entries: &[GEntry], names: &[String], picked: &[String]) -> Vec<String> {
    let wanted: HashSet<String> = picked.iter().map(|n| fold(&norm_space(n))).filter(|n| !n.is_empty()).collect();
    if wanted.is_empty() {
        return Vec::new();
    }
    let index = SpellingIndex::new(entries);
    names.iter().filter(|name| index.name_spellings(name).iter().any(|s| wanted.contains(s))).cloned().collect()
}

/// Glossary gender cells that say nothing (no gender; the Pick characters filter calls them Unknown).
const NO_GENDER: [&str; 8] = ["", "unknown", "n/a", "na", "none", "null", "-", "?"];

/// A glossary `gender` cell as the lists show it ("Male", "Female", "Non-binary"…), '' when it says
/// nothing (PySide6 `gender_label`).
pub fn gender_label(value: &str) -> String {
    let text = norm_space(value);
    if NO_GENDER.contains(&fold(&text).as_str()) {
        return String::new();
    }
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars.as_str().to_lowercase().chars()).collect(),
        None => String::new(),
    }
}

fn gender_of(found: &[&GEntry]) -> String {
    let genders: HashSet<String> = found.iter().map(|e| gender_label(&e.gender)).filter(|g| !g.is_empty()).collect();
    if genders.len() == 1 {
        genders.into_iter().next().unwrap_or_default()
    } else {
        String::new()
    }
}

/// The gender the glossary gives `name` (the `gender` cells of its entries, [`gender_label`]); ''
/// when none gives one or they disagree (PySide6 `entry_gender`).
pub fn entry_gender(entries: &[GEntry], name: &str) -> String {
    gender_of(&character_entries(entries, name))
}

/// `{name: gender}` ([`entry_gender`], '' = unknown) of `names`, e.g. the Pick characters list.
pub fn entry_genders(entries: &[GEntry], names: &[String]) -> HashMap<String, String> {
    let index = SpellingIndex::new(entries);
    names.iter().map(|n| (n.clone(), index.gender(n))).collect()
}

/// The characters a chapter can mention: the filter's glossary characters, the picked entries the
/// filter leaves out (any type), then the hand-added ones.
pub fn selected_characters(entries: &[GEntry], s: &Settings, refs: &References) -> Vec<String> {
    let mut names = filtered_glossary_characters(entries, s);
    let mut folded: HashSet<String> = names.iter().map(|n| fold(n)).collect();
    if let Some(picked) = &refs.picked {
        for n in picked_among(entries, &pick_pool_names(entries), picked) {
            if folded.insert(fold(&n)) {
                names.push(n);
            }
        }
    }
    for n in hand_added_names(refs, entries) {
        if !folded.contains(&fold(&n)) {
            names.push(n);
        }
    }
    names
}

/// The characters that get a profile and a reference picture: at most
/// `interactive_images_reference_max_characters` of them (0 = no cap). When the book has a pick
/// (`references.json` `picked`), only the picked glossary entries of any type, in glossary order,
/// with no cap, then the hand-added ones.
pub fn selected_reference_characters(entries: &[GEntry], s: &Settings, refs: &References) -> Vec<String> {
    if let Some(picked) = &refs.picked {
        let mut names = picked_among(entries, &pick_pool_names(entries), picked);
        let folded: HashSet<String> = names.iter().map(|n| fold(n)).collect();
        names.extend(hand_added_names(refs, entries).into_iter().filter(|n| !folded.contains(&fold(n))));
        return names;
    }
    let mut names = selected_characters(entries, s, refs);
    if s.reference_max_characters > 0 {
        names.truncate(s.reference_max_characters);
    }
    names
}

/// The glossary part of [`selected_reference_characters`] (no hand-added names): what the Pick
/// characters list ticks when it opens.
pub fn selected_glossary_reference_characters(entries: &[GEntry], s: &Settings, refs: &References) -> Vec<String> {
    if let Some(picked) = &refs.picked {
        return picked_among(entries, &pick_pool_names(entries), picked);
    }
    let mut names = filtered_glossary_characters(entries, s);
    if s.reference_max_characters > 0 {
        names.truncate(s.reference_max_characters);
    }
    names
}

/// `picked` names as stored: single spaces, each once (case-insensitive), in the given order.
pub fn clean_picked_names(names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for n in names {
        let n = norm_space(n);
        if !n.is_empty() && seen.insert(fold(&n)) {
            out.push(n);
        }
    }
    out
}

/// The pick to store after the Pick characters list was saved with `ticked`: those names, plus the
/// earlier picks the list did not offer (no longer in the glossary under any spelling).
pub fn updated_pick(entries: &[GEntry], refs: &References, ticked: &[String]) -> Vec<String> {
    // every spelling the list offered: one pass, not one glossary pass per earlier pick
    let index = SpellingIndex::new(entries);
    let mut offered: HashSet<String> = HashSet::new();
    for name in pick_pool_names(entries) {
        offered.extend(index.name_spellings(&name));
    }
    let mut all: Vec<String> = ticked.to_vec();
    for n in refs.picked.iter().flatten() {
        let folded = fold(&norm_space(n));
        if folded.is_empty() || !offered.contains(&folded) {
            all.push(n.clone());
        }
    }
    clean_picked_names(&all)
}

/// The line beside Pick characters (PySide6 `pick_state_text`).
pub fn pick_state_text(entries: &[GEntry], s: &Settings, refs: &References) -> String {
    if let Some(picked) = &refs.picked {
        let every = pick_pool_names(entries);
        return format!(
            "Picked by you: {} of {} glossary entries (Max characters is not used)",
            picked_among(entries, &every, picked).len(),
            every.len()
        );
    }
    let pool = filtered_glossary_characters(entries, s);
    let cap = s.reference_max_characters;
    if cap > 0 && pool.len() > cap {
        format!("None picked: the first {cap} of {} in glossary order (Max characters)", pool.len())
    } else {
        format!("None picked: all {}", pool.len())
    }
}

// ---- Pick characters: how often each entry is mentioned --------------------------------------------------------

/// The Pick characters sort dropdown (PySide6 `PICK_SORT_TEXTS`): Most frequent (the default) / Glossary order.
pub const PICK_SORT_TEXTS: [&str; 2] = ["Most frequent", "Glossary order"];
/// The grey note beside the sort dropdown while the mentions are being counted (PySide6 `PICK_COUNTING_TEXT`).
pub const PICK_COUNTING_TEXT: &str = "counting…";
/// The sort dropdown's tooltip (PySide6 `PICK_SORT_TOOLTIP`).
pub const PICK_SORT_TOOLTIP: &str = "Most frequent: the entries the book's source text mentions most come first \
(every spelling and alias of an entry counts). Glossary order: the order of the glossary file.";

/// `{name: every folded spelling of its glossary entries}` of the Pick characters list, in its order (PySide6
/// `pick_spellings`: translated name, raw name, aliases, from the spelling index).
pub fn pick_spellings(entries: &[GEntry]) -> Vec<(String, Vec<String>)> {
    let index = SpellingIndex::new(entries);
    pick_pool_names(entries)
        .into_iter()
        .map(|name| {
            let mut spellings: Vec<String> = index.name_spellings(&name).into_iter().collect();
            spellings.sort();
            (name, spellings)
        })
        .collect()
}

fn has_latin(s: &str) -> bool {
    s.chars().any(|c| c.is_alphabetic() && (c as u32) < 0x250)
}

fn word_char(c: Option<char>) -> bool {
    c.is_some_and(|c| c.is_alphanumeric() || c == '_')
}

/// `{name: how many times the texts mention it}` (PySide6 `mention_counts`): one pass over the folded text with
/// every spelling at once (Aho-Corasick), the longest spelling winning where several start at the same place. A
/// spelling with Latin letters must be a whole word; one in another script counts anywhere. A one-character
/// spelling is not counted. A spelling several names share counts for each of them.
pub fn mention_counts<I, S>(texts: I, spellings_by_name: &[(String, Vec<String>)]) -> HashMap<String, usize>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut counts: HashMap<String, usize> = spellings_by_name.iter().map(|(n, _)| (n.clone(), 0)).collect();
    let mut owners: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, (_name, spellings)) in spellings_by_name.iter().enumerate() {
        for s in spellings {
            let s = fold(&norm_space(s));
            if s.chars().count() >= 2 {
                let rows = owners.entry(s).or_default();
                if !rows.contains(&i) {
                    rows.push(i);
                }
            }
        }
    }
    if owners.is_empty() {
        return counts;
    }
    let patterns: Vec<String> = owners.keys().cloned().collect();
    let latin: Vec<bool> = patterns.iter().map(|p| has_latin(p)).collect();
    let Ok(finder) = aho_corasick::AhoCorasick::builder()
        .match_kind(aho_corasick::MatchKind::LeftmostLongest)
        .build(&patterns)
    else {
        return counts;
    };
    let mut hits = vec![0usize; patterns.len()];
    for text in texts {
        let text = fold(&norm_space(&glossarion_qa::glossary_name_check::html_to_text(text.as_ref())));
        for m in finder.find_iter(&text) {
            let p = m.pattern().as_usize();
            if latin[p] && (word_char(text[..m.start()].chars().next_back()) || word_char(text[m.end()..].chars().next())) {
                continue;
            }
            hits[p] += 1;
        }
    }
    for (p, n) in hits.into_iter().enumerate() {
        if n == 0 {
            continue;
        }
        for &i in &owners[&patterns[p]] {
            *counts.entry(spellings_by_name[i].0.clone()).or_default() += n;
        }
    }
    counts
}

/// `names` with the most mentioned first (PySide6 `frequency_order`); ties keep their order.
pub fn frequency_order(names: &[String], counts: &HashMap<String, usize>) -> Vec<String> {
    let mut order = names.to_vec();
    order.sort_by_key(|n| std::cmp::Reverse(counts.get(n).copied().unwrap_or(0)));
    order
}

/// What Pick characters counts the mentions in (PySide6 `frequency_sources`): the book's source file (EPUB, PDF,
/// text), kind "source"; else the translated chapters, kind "translated"; else nothing ("").
fn frequency_texts(source: &Path, translated: &[PathBuf]) -> (&'static str, Vec<String>) {
    if source.is_file() {
        let rules = crate::review::SpecialFileRules::new(true, "", "");
        let texts: Vec<String> =
            crate::review::extract_chapter_texts(source, &rules, &mut |_| {}).into_iter().map(|(_, t)| t).collect();
        if !texts.is_empty() {
            return ("source", texts);
        }
    }
    let texts: Vec<String> = translated.iter().filter_map(|p| std::fs::read_to_string(p).ok()).collect();
    if texts.is_empty() {
        ("", Vec::new())
    } else {
        ("translated", texts)
    }
}

fn files_signature(files: &[&Path]) -> Vec<(PathBuf, u64, u128)> {
    files
        .iter()
        .map(|p| {
            let meta = std::fs::metadata(p).ok();
            let changed = meta
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (p.to_path_buf(), meta.map(|m| m.len()).unwrap_or(0), changed)
        })
        .collect()
}

type FrequencyCacheEntry = (Vec<(PathBuf, u64, u128)>, Vec<(String, Vec<String>)>, HashMap<String, usize>, &'static str);

fn frequency_cache() -> &'static Mutex<HashMap<PathBuf, FrequencyCacheEntry>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, FrequencyCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `({name: mentions}, kind)` for Pick characters' Most frequent order (PySide6 `pick_frequencies`): the book's
/// source text (else its translated chapters, `translated`) counted with [`mention_counts`]. Cached per output
/// folder while the files and the glossary's spellings stay the same. Slow on a long book: off the UI thread.
pub fn pick_frequencies(
    out: &Path,
    source: &Path,
    translated: &[PathBuf],
    spellings: &[(String, Vec<String>)],
) -> (HashMap<String, usize>, &'static str) {
    // the files of the text that is counted: the source file, or (none) the translated chapters
    let files: Vec<&Path> =
        if source.is_file() { vec![source] } else { translated.iter().map(PathBuf::as_path).collect() };
    let signature = files_signature(&files);
    if let Some((sig, sp, counts, kind)) = frequency_cache().lock().ok().and_then(|c| c.get(out).cloned()) {
        if sig == signature && sp == spellings {
            return (counts, kind);
        }
    }
    let (kind, texts) = frequency_texts(source, translated);
    let counts = mention_counts(&texts, spellings);
    if let Ok(mut cache) = frequency_cache().lock() {
        cache.insert(out.to_path_buf(), (signature, spellings.to_vec(), counts.clone(), kind));
    }
    (counts, kind)
}

/// How the translated text mentions `name`: its full name, the glossary's aliases, and each name
/// part of at least three letters that no other glossary entry shares.
/// For many names, ask one [`SpellingIndex`].
pub fn character_spellings(entries: &[GEntry], name: &str) -> Vec<String> {
    SpellingIndex::new(entries).spellings(name)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Finds any of a character's spellings in text, case-insensitively: a spelling with Latin letters
/// must be a whole word ("Mira" is not in "Mirage"); one in another script matches anywhere.
pub struct NamePattern {
    spellings: Vec<(Regex, bool)>,
}

impl NamePattern {
    pub fn new(spellings: &[String]) -> Option<Self> {
        let mut uniq: Vec<&String> = spellings.iter().filter(|s| !s.is_empty()).collect();
        uniq.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
        uniq.dedup();
        let list: Vec<(Regex, bool)> = uniq
            .into_iter()
            .filter_map(|s| {
                let latin = s.chars().any(|c| c.is_alphabetic() && (c as u32) < 0x250);
                Regex::new(&format!("(?i){}", regex::escape(s))).ok().map(|r| (r, latin))
            })
            .collect();
        (!list.is_empty()).then_some(Self { spellings: list })
    }

    pub fn is_match(&self, text: &str) -> bool {
        self.spellings.iter().any(|(re, whole)| {
            if !whole {
                return re.is_match(text);
            }
            let mut start = 0;
            while start <= text.len() {
                let Some(m) = re.find_at(text, start) else { return false };
                let before = text[..m.start()].chars().next_back().map_or(true, |c| !is_word_char(c));
                let after = text[m.end()..].chars().next().map_or(true, |c| !is_word_char(c));
                if before && after {
                    return true;
                }
                start = m.start() + text[m.start()..].chars().next().map_or(1, |c| c.len_utf8());
            }
            false
        })
    }
}

/// Which of a set of characters a text mentions.
pub struct MentionMatcher {
    names: Vec<String>,
    patterns: Vec<Option<NamePattern>>,
}

impl MentionMatcher {
    pub fn new(entries: &[GEntry], names: &[String]) -> Self {
        Self {
            names: names.to_vec(),
            patterns: {
                let index = SpellingIndex::new(entries);
                names.iter().map(|n| NamePattern::new(&index.spellings(n))).collect()
            },
        }
    }

    pub fn mentioned(&self, text: &str) -> Vec<String> {
        self.names
            .iter()
            .zip(self.patterns.iter())
            .filter(|(_, p)| p.as_ref().map(|p| p.is_match(text)).unwrap_or(false))
            .map(|(n, _)| n.clone())
            .collect()
    }
}

/// Auto pictures per chapter: the number of distinct characters mentioned, at most `limit`.
pub fn auto_image_count(mentioned: &[String], limit: usize) -> usize {
    mentioned.len().min(limit)
}

/// English words that describe how someone looks: a paragraph with more of them is a better
/// profile passage (PySide6 `APPEARANCE_WORDS`).
const APPEARANCE_ALTERNATIVES: &str = concat!(
    r"hair|haired|eyes?|eyed|eyebrows?|brows?|lashes|face|faced|features|skin|complexion|cheeks?|lips|nose|jaw|",
    r"chin|forehead|freckles|scars?|tattoos?|beard|mustache|moustache|stubble|bald|ponytail|braids?|bangs|curls?|curly|",
    r"tall|slender|slim|thin|petite|plump|stout|muscular|build|height|figure|shoulders|",
    r"wore|wearing|wears|dressed|clothes|clothing|outfit|coat|jacket|hoodie|shirt|blouse|skirt|shorts|pants|trousers|",
    r"jeans|dress|gown|robes?|cloak|suit|uniform|armor|armour|boots|shoes|gloves|hat|hood|mask|glasses|spectacles|",
    r"earrings?|necklace|choker|collar|scarf|necktie|apron|blond|blonde|brunette|black-haired|white-haired|",
    r"silver-haired|red-haired|graying|greying|pale|tanned|youthful|elderly|wrinkles?|wrinkled|",
    r"handsome|beautiful|appearance|looked like|looks like|resembled|",
    r"stockings|tights|heels|sneakers|sandals|slippers|pajamas|cardigan|sweater|vest|helmet|goggles|headband|",
    r"ribbon|hairpin|bracelet|",
    r"looks no older|looked no older|looks older|looked older|looks younger|looked younger"
);

/// The appearance words that name a fixed trait of the body (hair, build, skin, age look): what a
/// reference sheet needs most (PySide6 `TRAIT_WORDS`).
const TRAIT_WORDS: &[&str] = &[
    "hair", "haired", "eyed", "lashes", "complexion", "freckles", "scar", "scars", "tattoo", "tattoos", "beard",
    "mustache", "moustache", "stubble", "bald", "ponytail", "braid", "braids", "bangs", "curl", "curls", "curly",
    "tall", "slender", "slim", "petite", "plump", "stout", "muscular", "build", "height", "figure", "blond", "blonde",
    "brunette", "black-haired", "white-haired", "silver-haired", "red-haired", "graying", "greying", "pale", "tanned",
    "youthful", "elderly", "wrinkle", "wrinkles", "wrinkled", "handsome", "beautiful", "looks no older",
    "looked no older", "looks older", "looked older", "looks younger", "looked younger",
];

/// The appearance words that also name a gesture or a likeness ("narrowed her eyes", "a sour
/// face"): ranked after traits and what is worn (PySide6 `GESTURE_WORDS`).
const GESTURE_WORDS: &[&str] = &[
    "eye", "eyes", "eyebrow", "eyebrows", "brow", "brows", "face", "faced", "features", "cheek", "cheeks", "lips",
    "nose", "jaw", "chin", "forehead", "shoulders", "skin", "wore", "wearing", "wears", "dressed", "looked like",
    "looks like", "resembled",
];

/// Phrases that use an appearance word without describing looks ("wore a faint smile", "get
/// under my skin", "by the collar") (PySide6 `NOT_LOOKS_PHRASES`).
fn not_looks_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(
        &CELL,
        concat!(
            r"(?i)\bunder\s+(?:[\w'-]+\s+)?skin\b",
            r"|\b(?:wore|wearing|wears|wear)\s+(?:[\w'-]+\s+){0,3}?(?:smiles?|smirks?|grins?|frowns?|scowls?|expressions?|",
            r"looks?)\b",
            r"|\bby\s+the\s+collar\b|\bfigure\s+of\s+speech\b"
        ),
    )
}

/// How much a set of appearance words tells an illustrator, for ranking passages: (trait words,
/// words that are no gesture, all words) (PySide6 `passage_rank`).
fn passage_rank<'a, I: IntoIterator<Item = &'a String>>(words: I) -> (usize, usize, usize) {
    let (mut traits, mut worn, mut all) = (0, 0, 0);
    for w in words {
        all += 1;
        if TRAIT_WORDS.contains(&w.as_str()) {
            traits += 1;
        }
        if !GESTURE_WORDS.contains(&w.as_str()) {
            worn += 1;
        }
    }
    (traits, worn, all)
}

/// [`appearance_words`] of a paragraph without what the narration says the narrator ("my") owns
/// (quoted speech kept): the words of a passage picked for a character who is not the narrator
/// (PySide6 `others_appearance_words`).
pub fn others_appearance_words(text: &str) -> HashSet<String> {
    static QUOTED: OnceLock<Regex> = OnceLock::new();
    static MINE: OnceLock<Regex> = OnceLock::new();
    let quoted = rx(&QUOTED, "\u{201c}[^\u{201d}]*\u{201d}|\"[^\"]*\"|\u{300c}[^\u{300d}]*\u{300d}|\u{300e}[^\u{300f}]*\u{300f}");
    let mine = rx(&MINE, r"(?i)\bmy\b(?:\s+[\w'-]+){1,3}");
    let mut out = String::new();
    let mut last = 0;
    for q in quoted.find_iter(text) {
        out.push_str(&mine.replace_all(&text[last..q.start()], " "));
        out.push_str(q.as_str());
        last = q.end();
    }
    out.push_str(&mine.replace_all(&text[last..], " "));
    appearance_words(&out)
}

/// Words between "my" and the thing it owns that show it is not owned by "my" ("my office was
/// wearing") (PySide6 `_NOT_POSSESSED`).
const NOT_POSSESSED: &str =
    r"(?!(?:was|were|is|are|had|has|have|did|and|or|but|to|the|a|an|of|in|on|at|with|that|who|which)\b)";

/// What "my" can own that describes the narrator's looks: hair and what they wear (not "my eyes
/// widened", "I shrugged my shoulders": a body part in a gesture says nothing about looks)
/// (PySide6 `_NARRATOR_OWN`).
const NARRATOR_OWN: &str = concat!(
    r"hair|ponytail|braids?|bangs|complexion|skin|reflection|appearance|figure|",
    r"clothes|clothing|outfit|coat|jacket|hoodie|shirt|blouse|skirt|shorts|pants|trousers|jeans|dress|gown|robes?|",
    r"cloak|suit|uniform|armor|armour|boots|shoes|gloves|hat|hood|mask|glasses|spectacles|earrings?|necklace|",
    r"choker|collar|scarf|necktie|apron|sleeves?|helmet|gear|lab coat"
);

fn appearance_re() -> &'static Regex {
    static CELL: OnceLock<Regex> = OnceLock::new();
    CELL.get_or_init(|| Regex::new(&format!(r"(?i)\b(?:{APPEARANCE_ALTERNATIVES})\b")).expect("appearance words"))
}

/// First-person narration about the narrator's own looks: "my lab coat", "I threw on ...", a
/// mirror (PySide6 `NARRATOR_LOOKS`; lookarounds, so fancy-regex).
fn narrator_looks_re() -> &'static fancy_regex::Regex {
    static CELL: OnceLock<fancy_regex::Regex> = OnceLock::new();
    CELL.get_or_init(|| {
        fancy_regex::Regex::new(&format!(
            concat!(
                r"(?i)\b(?:my|myself)\b(?:\s+{np}[\w'-]+){{0,2}}?\s+(?:{own})\b",
                r"|\bI\b(?:\s+[\w'-]+){{0,2}}?\s+(?:wore|wear|was wearing|put on|threw on|pulled on|changed into|dressed|",
                r"took off|adjusted)\b",
                r"|\b(?:mirror|reflection)\b(?=.*\b(?:I|my|me)\b)|\b(?:I|my|me)\b(?=.*\b(?:mirror|reflection)\b)"
            ),
            np = NOT_POSSESSED,
            own = NARRATOR_OWN
        ))
        .expect("narrator looks")
    })
}

/// A paragraph without what its characters say aloud (quoted speech: "I" in a quote is the
/// speaker, not the narrator) (PySide6 `narration_text`).
pub fn narration_text(text: &str) -> String {
    static CELL: OnceLock<Regex> = OnceLock::new();
    rx(&CELL, "\u{201c}[^\u{201d}]*\u{201d}|\"[^\"]*\"|\u{300c}[^\u{300d}]*\u{300d}|\u{300e}[^\u{300f}]*\u{300f}")
        .replace_all(text, " ")
        .into_owned()
}

/// True when a paragraph's narration describes the first-person narrator's own looks or clothes
/// (PySide6 `narrator_looks`).
pub fn narrator_looks(text: &str) -> bool {
    narrator_looks_re().is_match(&narration_text(text)).unwrap_or(false)
}

/// The different appearance words of a paragraph, lower case (PySide6 `appearance_words`).
pub fn appearance_words(text: &str) -> HashSet<String> {
    // a word inside a phrase that does not describe looks is not counted
    let text = not_looks_re().replace_all(text, " ");
    appearance_re().find_iter(&text).map(|m| m.as_str().to_lowercase()).collect()
}

/// How many different appearance words a paragraph has (PySide6 `appearance_score`).
pub fn appearance_score(text: &str) -> usize {
    appearance_words(text).len()
}

/// `{name: [passage text]}`: for each character up to `max_passages` paragraphs that mention it,
/// in reading order (PySide6 `find_passages`). Every mention in the book is weighed: the first
/// one; then for half of the passages the ones with the most appearance words; then each time the
/// one that adds the most appearance words the picked ones do not have yet (ties: words that more
/// of its mentions share, then more appearance words, then earlier); then the others by
/// appearance words and reading order. A mention whose next paragraph describes looks without
/// naming anyone of the list carries that paragraph along. `narrator` (one of the names: the
/// character who tells the story as "I") is also mentioned by every paragraph whose narration
/// describes its own looks ([`narrator_looks`]). With a token `budget` a character takes no
/// passage that would pass the budget (it keeps at least one).
pub fn find_passages<I: IntoIterator<Item = String>>(
    chapter_htmls: I,
    spellings_by_name: &[(String, Vec<String>)],
    max_passages: usize,
    budget: usize,
    narrator: Option<&str>,
) -> HashMap<String, Vec<String>> {
    let patterns: Vec<(usize, NamePattern)> = spellings_by_name
        .iter()
        .enumerate()
        .filter_map(|(i, (_, sp))| NamePattern::new(sp).map(|p| (i, p)))
        .collect();
    let mut found: HashMap<String, Vec<String>> =
        spellings_by_name.iter().map(|(n, _)| (n.clone(), Vec::new())).collect();
    let wanted = narrator.map(|n| fold(&norm_space(n))).filter(|n| !n.is_empty());
    let narrator: Option<usize> = wanted
        .and_then(|w| spellings_by_name.iter().position(|(name, _)| fold(&norm_space(name)) == w));
    if patterns.is_empty() && narrator.is_none() {
        return found;
    }
    let limit = max_passages.max(1);
    let mut paragraphs: Vec<String> = Vec::new();
    for html in chapter_htmls {
        paragraphs.extend(number_blocks(&strip_injections(&html)).into_iter().map(|b| b.text));
    }
    let mut named: Vec<HashSet<usize>> = paragraphs
        .iter()
        .map(|text| patterns.iter().filter(|(_, p)| p.is_match(text)).map(|(i, _)| *i).collect())
        .collect();
    if let Some(n) = narrator {
        for (index, text) in paragraphs.iter().enumerate() {
            if !named[index].contains(&n) && narrator_looks(text) {
                named[index].insert(n);
            }
        }
    }
    let mut order_names: Vec<usize> = patterns.iter().map(|(i, _)| *i).collect();
    if let Some(n) = narrator {
        if !order_names.contains(&n) {
            order_names.push(n);
        }
    }
    // (score, index, passage)
    type Mention = (usize, usize, String);
    for who in order_names {
        // what the narration says the narrator owns ("my coat") tells nothing about another character's looks
        let looks: fn(&str) -> HashSet<String> =
            if Some(who) == narrator { appearance_words } else { others_appearance_words };
        let mut mentions: Vec<Mention> = Vec::new();
        for (index, text) in paragraphs.iter().enumerate() {
            if !named[index].contains(&who) {
                continue;
            }
            let mut passage = text.clone();
            if index + 1 < paragraphs.len() && named[index + 1].is_empty() && appearance_score(&paragraphs[index + 1]) > 0 {
                passage = format!("{text} {}", paragraphs[index + 1]);
            }
            mentions.push((looks(&passage).len(), index, passage));
        }
        if mentions.is_empty() {
            continue;
        }
        let mut rest: Vec<(Mention, HashSet<String>)> =
            mentions[1..].iter().map(|m| (m.clone(), looks(&m.2))).collect();
        let mut shared: HashMap<String, usize> = HashMap::new();
        for (_, words) in &rest {
            for w in words {
                *shared.entry(w.clone()).or_insert(0) += 1;
            }
        }
        let mut by_score: Vec<&(Mention, HashSet<String>)> = rest.iter().collect();
        by_score.sort_by(|a, b| passage_rank(&b.1).cmp(&passage_rank(&a.1)).then(a.0 .1.cmp(&b.0 .1)));
        let top_n = ((limit + 1) / 2).saturating_sub(1);
        let top: Vec<usize> = by_score.iter().take(top_n).filter(|r| r.0 .0 > 0).map(|r| r.0 .1).collect();
        let mut order: Vec<Mention> = vec![mentions[0].clone()];
        let mut covered = looks(&mentions[0].2);
        for t in &top {
            let r = rest.iter().find(|r| r.0 .1 == *t).expect("top mention");
            order.push(r.0.clone());
            covered.extend(r.1.iter().cloned());
        }
        rest.retain(|r| !top.contains(&r.0 .1));
        while !rest.is_empty() {
            let key = |r: &(Mention, HashSet<String>)| {
                let new: Vec<&String> = r.1.iter().filter(|w| !covered.contains(*w)).collect();
                let shared_sum: usize = new.iter().map(|w| shared.get(*w).copied().unwrap_or(0)).sum();
                let (traits, worn, all) = passage_rank(new.iter().copied());
                (traits, worn, all, shared_sum, r.0 .0, std::cmp::Reverse(r.0 .1))
            };
            let best = (0..rest.len()).max_by_key(|&i| key(&rest[i])).expect("rest");
            if key(&rest[best]).2 == 0 {
                break;
            }
            let (m, words) = rest.remove(best);
            order.push(m);
            covered.extend(words);
        }
        let mut tail: Vec<Mention> = rest.into_iter().map(|(m, _)| m).collect();
        tail.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        order.extend(tail);
        let mut picked: Vec<(usize, String)> = Vec::new();
        let mut used = 0usize;
        for (_, index, passage) in order {
            if picked.len() >= limit {
                break;
            }
            let cost = if budget > 0 { crate::chunker::count_tokens(&passage) } else { 0 };
            if !picked.is_empty() && budget > 0 && used + cost > budget {
                continue;
            }
            picked.push((index, passage));
            used += cost;
        }
        picked.sort_by_key(|(i, _)| *i);
        found.insert(spellings_by_name[who].0.clone(), picked.into_iter().map(|(_, p)| p).collect());
    }
    found
}

// ---------------------------------------------------------------------------------------------
// Gender (the glossary's gender column, only when it is confident)
// ---------------------------------------------------------------------------------------------

fn gender_class(value: &str) -> &'static str {
    let g = value.trim().to_lowercase();
    let g = match g.as_str() {
        "m" | "man" | "boy" | "masc" | "masculine" => "male",
        "f" | "woman" | "girl" | "fem" | "feminine" => "female",
        other => other,
    };
    match g {
        "" | "unknown" | "n/a" | "na" | "none" | "-" | "empty" => "",
        "male" => "male",
        "female" => "female",
        _ => "other",
    }
}

/// A gender change the tracker records counts as dated only when each side has this many
/// observations (`DATED_CHANGE_MIN_OBSERVATIONS`).
const DATED_CHANGE_MIN_OBSERVATIONS: usize = 2;

/// `_dated_gender`: the tracker's gender at `chapter` when the entry records ONE dated change
/// (male then female or the reverse, each side seen at least twice) and the chapter is clearly on
/// one side of it; '' otherwise.
fn dated_gender(entry: &Value, chapter: Option<f64>) -> &'static str {
    use glossarion_core::gender_tracking as gt;
    let Some(chapter) = chapter else { return "" };
    let mut occ = gt::normalized_occurrences(Some(entry));
    occ.sort_by_key(|(o, _)| gt::occurrence_sort_key(o));
    // (gender, count, first chapter, last chapter)
    let mut runs: Vec<(String, usize, f64, f64)> = Vec::new();
    for (o, g) in occ {
        let Some(n) = o.get("chapter_num").and_then(|v| match v {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => s.trim().parse().ok(),
            _ => None,
        }) else {
            return "";
        };
        match runs.last_mut() {
            Some(last) if last.0 == g => {
                last.1 += 1;
                last.3 = n;
            }
            _ => runs.push((g, 1, n, n)),
        }
    }
    if runs.len() != 2 || runs.iter().any(|r| r.1 < DATED_CHANGE_MIN_OBSERVATIONS) {
        return "";
    }
    let pick = if chapter >= runs[1].2 {
        &runs[1].0
    } else if chapter <= runs[0].3 {
        &runs[0].0
    } else {
        return "";
    };
    match pick.as_str() {
        "male" => "male",
        "female" => "female",
        _ => "",
    }
}

/// `tracker_gender`: `(gender, conflict)` of one gender-tracker entry: the decision when it is male /
/// female; the one gender seen when only one was; the dated gender at `chapter` when exactly one
/// dated change is recorded; otherwise `("", true)`. Nothing seen = `("", false)`.
fn tracker_gender(entry: &Value, chapter: Option<f64>) -> (&'static str, bool) {
    use glossarion_core::gender_tracking as gt;
    match gt::normalized_decision(Some(entry)).as_str() {
        "male" => return ("male", false),
        "female" => return ("female", false),
        // "Exclude Gender Column": several people, never one gender
        gt::EXCLUDE_DECISION => return ("", true),
        _ => {}
    }
    let counts = gt::gender_counts(Some(entry));
    let count = |g: &str| counts.iter().find(|(k, _)| k == g).map(|(_, n)| *n).unwrap_or(0);
    let (male, female) = (count("male"), count("female"));
    let other: usize = counts.iter().filter(|(g, _)| g != "male" && g != "female").map(|(_, n)| n).sum();
    if other > 0 && (male > 0 || female > 0) {
        return ("", true);
    }
    if male > 0 && female > 0 {
        let dated = dated_gender(entry, chapter);
        return if dated.is_empty() { ("", true) } else { (dated, false) };
    }
    if male > 0 {
        ("male", false)
    } else if female > 0 {
        ("female", false)
    } else {
        ("", false)
    }
}

/// `confident_gender`: male / female when ONE character's gender is confidently known: the
/// glossary cells agree on one binary gender (or say nothing), the tracker entries have no
/// conflict, and when both claim a gender they agree.
fn confident_gender(glossary_genders: &[&str], trackers: &[&Value], chapter: Option<f64>) -> &'static str {
    let classes: HashSet<&'static str> =
        glossary_genders.iter().map(|g| gender_class(g)).filter(|c| !c.is_empty()).collect();
    if classes.contains("other") || classes.len() > 1 {
        return "";
    }
    let glossary_claim = classes.into_iter().next().unwrap_or("");
    let mut claims: HashSet<&'static str> = HashSet::new();
    for t in trackers {
        let (claim, conflict) = tracker_gender(t, chapter);
        if conflict {
            return "";
        }
        if !claim.is_empty() {
            claims.insert(claim);
        }
    }
    if claims.len() > 1 {
        return "";
    }
    let tracker_claim = claims.into_iter().next().unwrap_or("");
    if !glossary_claim.is_empty() && !tracker_claim.is_empty() && glossary_claim != tracker_claim {
        return "";
    }
    if glossary_claim.is_empty() {
        tracker_claim
    } else {
        glossary_claim
    }
}

/// The book's gender tracker (`<glossary stem>_gender_tracker.json` beside `glossary.csv`), when
/// there is one (`load_gender_tracker`).
pub fn load_gender_tracker(out_dir: &Path) -> Option<Value> {
    let path = glossarion_core::gender_tracking::tracker_path_for_glossary(&out_dir.join("glossary.csv"));
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    v.is_object().then_some(v)
}

/// `{display name: male | female}` for the glossary's characters whose gender is confident
/// (`confident_gender` with the Relations & Gender Tracker at `chapter`): rows sharing a display
/// name are one character; a tracker entry is matched by the row's exact raw name.
pub fn character_genders(entries: &[GEntry], tracker: Option<&Value>, chapter: Option<f64>) -> HashMap<String, String> {
    let mut rows: Vec<(String, Vec<&str>, Vec<&Value>)> = Vec::new();
    let mut row_of: HashMap<String, usize> = HashMap::new();
    for e in entries {
        if !e.is_character_row() {
            continue;
        }
        let name = e.display();
        if name.is_empty() {
            continue;
        }
        let found = tracker.and_then(|t| glossarion_core::gender_tracking::tracker_entry(t, &e.raw));
        let idx = *row_of.entry(name.clone()).or_insert_with(|| {
            rows.push((name, Vec::new(), Vec::new()));
            rows.len() - 1
        });
        let row = &mut rows[idx];
        row.1.push(e.gender.as_str());
        if let Some(f) = found {
            if !row.2.iter().any(|o| std::ptr::eq(*o, f)) {
                row.2.push(f);
            }
        }
    }
    rows.into_iter()
        .filter_map(|(name, genders, trackers)| {
            let g = confident_gender(&genders, &trackers, chapter);
            (!g.is_empty()).then(|| (name, g.to_string()))
        })
        .collect()
}

/// The character as the planner / image prompt lists it: the `character_gender` placeholder text
/// when a gender is known and Include gender is on, else just the name.
pub fn format_character(name: &str, gender: Option<&String>, s: &Settings) -> String {
    let Some(gender) = gender.filter(|g| !g.is_empty()) else {
        return name.to_string();
    };
    if !s.include_gender {
        return name.to_string();
    }
    let fmt = s.placeholder_text("character_gender");
    let label = s.placeholder_text(&format!("gender_{gender}"));
    if fmt.trim().is_empty() || label.trim().is_empty() {
        return name.to_string();
    }
    fill_placeholders(&fmt, &[("name", name.to_string()), ("gender", label)], &[])
}

/// One glossary line: the `glossary_entry_line` text; an entry without a description is its name.
pub fn glossary_entry_line(name: &str, description: &str, s: &Settings) -> String {
    let template = s.placeholder_text("glossary_entry_line");
    if template.trim().is_empty() {
        return String::new();
    }
    let description = norm_space(description);
    if description.is_empty() {
        name.to_string()
    } else {
        fill_placeholders(&template, &[("name", name.to_string()), ("description", description)], &[])
    }
}

/// `{glossary_entries}`: one line per glossary entry this picture needs (a pictured character, or
/// a translated name that appears as a whole word in the scene prompt).
pub fn relevant_glossary_entries_text(entries: &[GEntry], scene: &[String], scene_prompt: &str, s: &Settings) -> String {
    if s.placeholder_text("glossary_entry_line").trim().is_empty() {
        return String::new();
    }
    let wanted: HashSet<String> = scene.iter().map(|n| fold(&norm_space(n))).filter(|n| !n.is_empty()).collect();
    let mut lines = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for e in entries {
        let translated = norm_space(&e.translated);
        let raw = norm_space(&e.raw);
        let display = if translated.is_empty() { raw.clone() } else { translated.clone() };
        if display.is_empty() || seen.contains(&fold(&display)) {
            continue;
        }
        let mut relevant = [&translated, &raw].iter().any(|x| !x.is_empty() && wanted.contains(&fold(x)));
        if !relevant && !translated.is_empty() {
            relevant = NamePattern { spellings: Regex::new(&format!("(?i){}", regex::escape(&translated)))
                .map(|r| vec![(r, true)])
                .unwrap_or_default() }
            .is_match(scene_prompt);
        }
        if !relevant {
            continue;
        }
        seen.insert(fold(&display));
        lines.push(glossary_entry_line(&display, &e.description, s));
        for (other, description) in &e.linked {
            if seen.insert(fold(other)) {
                lines.push(glossary_entry_line(other, description, s));
            }
        }
    }
    lines.join("\n")
}

/// `{glossary_entry}`: the character's glossary line (the entry with a description wins).
/// For many names, ask one [`SpellingIndex`] ([`SpellingIndex::entry_text`]).
pub fn character_entry_text(entries: &[GEntry], name: &str, s: &Settings) -> String {
    entry_text_of(&character_entries(entries, name), name, s)
}

fn entry_text_of(found: &[&GEntry], name: &str, s: &Settings) -> String {
    entry_text_with(found, name, s, false)
}

/// [`entry_text_of`]; `previous_column`: each line's description also carries the row's `previous_descriptions`
/// column ([`description_with_previous`]; the profile prompts).
fn entry_text_with(found: &[&GEntry], name: &str, s: &Settings, previous_column: bool) -> String {
    let Some(first) = found.first() else {
        return String::new();
    };
    let entry = found.iter().find(|e| !norm_space(&e.description).is_empty()).unwrap_or(first);
    let description = if previous_column {
        // the earlier descriptions of every row of that name go with the one line the name gets
        let previous: Vec<String> = found.iter().flat_map(|e| e.previous.iter().cloned()).collect();
        description_with_previous(&entry.description, &previous)
    } else {
        entry.description.clone()
    };
    let mut lines = vec![glossary_entry_line(name, &description, s)];
    // the character's other names (same-character links): their glossary lines too
    for e in found {
        for (other, description) in &e.linked {
            let description = if previous_column {
                let previous = e.linked_previous.iter().find(|(n, _)| n == other).map(|(_, p)| p.as_slice()).unwrap_or(&[]);
                description_with_previous(description, previous)
            } else {
                description.clone()
            };
            let line = glossary_entry_line(other, &description, s);
            if !lines.contains(&line) {
                lines.push(line);
            }
        }
    }
    lines.retain(|l| !l.is_empty());
    lines.join("\n")
}

// ---------------------------------------------------------------------------------------------
// Auto Expand Profiles: a chapter picture first makes the missing profile and reference sheet of what it shows
// ---------------------------------------------------------------------------------------------

/// The glossary's entry-type configuration `kind` names (case-insensitive; `terms` also matches the type `term` and
/// the other way round), or None.
fn entry_type_of<'a>(kind: &str, types: &'a [EntryTypeConfig]) -> Option<&'a EntryTypeConfig> {
    let kind = kind.trim().to_lowercase();
    let other = match kind.strip_suffix('s') {
        Some(stem) if !stem.is_empty() => stem.to_string(),
        _ => format!("{kind}s"),
    };
    [kind, other].iter().find_map(|k| types.iter().find(|t| t.name.trim().to_lowercase() == *k))
}

/// True when glossary entry type `kind` has "Include gender field" on in the glossary's entry-type configuration
/// (`types`: [`Settings::entry_types`], `custom_entry_types`; character, titles and nicknames by default, terms,
/// surnames and locations are not; a type you added counts as you set it). A type the configuration does not list
/// is a character only when it is `character`; no type at all is `character` (PySide6 `is_character_kind`).
pub fn is_character_kind(kind: &str, types: &[EntryTypeConfig]) -> bool {
    let kind = kind.trim().to_lowercase();
    let kind = if kind.is_empty() { "character".to_string() } else { kind };
    match entry_type_of(&kind, types) {
        Some(t) => t.has_gender,
        None => kind.trim_end_matches('s') == "character",
    }
}

/// The glossary type (lower case) of `name`'s entry; `character` when the glossary has no such entry (a character
/// added by hand) or the entry has no type.
pub fn entry_kind(entries: &[GEntry], name: &str) -> String {
    for e in character_entries(entries, name) {
        let kind = e.kind.trim().to_lowercase();
        if !kind.is_empty() {
            return kind;
        }
    }
    "character".into()
}

/// True when `name`'s glossary entry is an object: its type has "Include gender field" off (an item, a place, a
/// term...). Its profile uses the object profile prompt, its sheet the object reference sheet prompt. The one
/// character / object test ([`is_character_kind`]).
pub fn is_object_entry(entries: &[GEntry], name: &str, types: &[EntryTypeConfig]) -> bool {
    !is_character_kind(&entry_kind(entries, name), types)
}

/// True when Auto Expand Profiles is on and `kind` (a glossary type) is one of the selected types: Characters = every
/// type with "Include gender field" on, All = every type, Custom = the ticked ones (the Emergency Glossary
/// Compliance entry-type filter for the last two).
pub fn auto_expand_allows(s: &Settings, kind: &str) -> bool {
    if !s.auto_expand {
        return false;
    }
    if s.auto_expand_mode == "characters" {
        return is_character_kind(kind, &s.entry_types);
    }
    let kind = kind.trim().to_lowercase();
    entry_type_allowed(if kind.is_empty() { "character" } else { &kind }, &s.auto_expand_mode, &s.auto_expand_custom_types)
}

// "Not a visible thing": an object entry whose profile reply was just "unspecified" (a surname, a title, a concept):
// no sheet, no gallery picture, never asked again until you clear the mark. `references.json` key: a list of names.
pub const NOT_VISIBLE_KEY: &str = "not_visible";
/// The label of that mark on an entry's card, the same words in every GUI (PySide6 `NOT_VISIBLE_LABEL`).
pub const NOT_VISIBLE_LABEL: &str = "Not a visible thing";
/// The button that clears the mark (the entry can then be asked again).
pub const NOT_VISIBLE_CLEAR_LABEL: &str = "Ask again";
pub const NOT_VISIBLE_TOOLTIP: &str = "The profile reply said this is not something that can be seen, so Auto Expand Profiles makes no sheet for it and its glossary line stays text. Ask again clears the mark.";

/// `references.json` key of the comments of the "Not a visible thing" entries (`{name: comment}`): the `"comment"` of
/// a profile reply whose `"appearance"` was `"unspecified"` (PySide6 `NOT_VISIBLE_COMMENTS_KEY`).
pub const NOT_VISIBLE_COMMENTS_KEY: &str = "not_visible_comments";

/// `(not visible, comment)` of an object profile reply: a JSON object (code fences tolerated) whose `"appearance"` is
/// the string `unspecified` is not visible, with its `"comment"`; so is the bare word `unspecified` (the earlier
/// prompt's reply, no comment). A JSON profile whose fields say unspecified is visible (PySide6
/// `parse_not_visible_reply`).
pub fn parse_not_visible_reply(reply: &str) -> (bool, String) {
    if bare_unspecified(reply) {
        return (true, String::new());
    }
    let Ok(data) = extract_json_object(reply) else {
        // the prompt's own words without the braces: "appearance": "unspecified", "comment": "..."
        static APPEARANCE: OnceLock<Regex> = OnceLock::new();
        static COMMENT: OnceLock<Regex> = OnceLock::new();
        if !rx(&APPEARANCE, r#"(?i)"appearance"\s*:\s*"\s*unspecified\s*[.。]?\s*""#).is_match(reply) {
            return (false, String::new());
        }
        let comment = rx(&COMMENT, r#"(?is)"comment"\s*:\s*"((?:[^"\\]|\\.)*)""#)
            .captures(reply)
            .map(|c| {
                let raw = c.get(1).map(|m| m.as_str()).unwrap_or("");
                serde_json::from_str::<String>(&format!("\"{raw}\"")).unwrap_or_else(|_| raw.to_string())
            })
            .map(|c| norm_space(&c))
            .unwrap_or_default();
        return (true, comment);
    };
    match data.get("appearance") {
        Some(Value::String(appearance)) if bare_unspecified(appearance) => {
            let comment = data.get("comment").and_then(Value::as_str).map(norm_space).unwrap_or_default();
            (true, comment)
        }
        _ => (false, String::new()),
    }
}

/// True when an object profile reply says the entry is not something that can be seen ([`parse_not_visible_reply`];
/// PySide6 `object_profile_unspecified`).
pub fn object_profile_unspecified(reply: &str) -> bool {
    parse_object_type_reply(reply).0 == TYPE_OTHER
}

// The profile's own type (separate from the glossary entry's type column): "Character" (an entry whose glossary
// type has "Include gender field" on: set by Glossarion, the model is not asked), "Object" (a thing that can be
// drawn) or "Other" (cannot be drawn: the "Not a visible thing" mark) (PySide6 `PROFILE_TYPE_KEY` ...).
pub const PROFILE_TYPE_KEY: &str = "type";
pub const TYPE_CHARACTER: &str = "Character";
pub const TYPE_OBJECT: &str = "Object";
pub const TYPE_OTHER: &str = "Other";
pub const PROFILE_TYPES: [&str; 3] = [TYPE_CHARACTER, TYPE_OBJECT, TYPE_OTHER];

/// `Character` / `Object` / `Other` from a reply's `"type"` value (case and a final full stop ignored), '' for
/// anything else (PySide6 `coerce_profile_type`).
pub fn coerce_profile_type(value: &str) -> &'static str {
    let text = value.trim().trim_matches(|c| c == '"' || c == '\'');
    let text = text.trim_end_matches(['.', '\u{3002}']).trim().to_lowercase();
    PROFILE_TYPES.iter().copied().find(|k| k.to_lowercase() == text).unwrap_or("")
}

/// `(type, comment)` of an object profile reply: `Other` (not something that can be seen, with the reply's
/// `"comment"`) or `Object`. A reply with no type is read the way the earlier prompts asked (`"appearance":
/// "unspecified"`, the bare word `unspecified`: [`parse_not_visible_reply`]) (PySide6 `parse_object_type_reply`).
pub fn parse_object_type_reply(reply: &str) -> (&'static str, String) {
    if coerce_profile_type(reply) == TYPE_OTHER {
        return (TYPE_OTHER, String::new());
    }
    match extract_json_object(reply) {
        Ok(data) => {
            if let Some(value) = data.get(PROFILE_TYPE_KEY) {
                let kind = value.as_str().map(coerce_profile_type).unwrap_or("");
                if kind == TYPE_OTHER {
                    let comment = data.get("comment").and_then(Value::as_str).map(norm_space).unwrap_or_default();
                    return (TYPE_OTHER, comment);
                }
                if !kind.is_empty() {
                    return (TYPE_OBJECT, String::new());
                }
            }
        }
        Err(_) => {
            // the prompt's own words without the braces: "type": "Other", "comment": "..."
            static TYPE: OnceLock<Regex> = OnceLock::new();
            static COMMENT: OnceLock<Regex> = OnceLock::new();
            let found = rx(&TYPE, r#"(?i)"type"\s*:\s*"\s*([A-Za-z]+)\s*[.。]?\s*""#).captures(reply);
            if found.and_then(|c| c.get(1)).map(|m| coerce_profile_type(m.as_str())) == Some(TYPE_OTHER) {
                let comment = rx(&COMMENT, r#"(?is)"comment"\s*:\s*"((?:[^"\\]|\\.)*)""#)
                    .captures(reply)
                    .map(|c| {
                        let raw = c.get(1).map(|m| m.as_str()).unwrap_or("");
                        serde_json::from_str::<String>(&format!("\"{raw}\"")).unwrap_or_else(|_| raw.to_string())
                    })
                    .map(|c| norm_space(&c))
                    .unwrap_or_default();
                return (TYPE_OTHER, comment);
            }
        }
    }
    let (unseen, comment) = parse_not_visible_reply(reply);
    if unseen {
        (TYPE_OTHER, comment)
    } else {
        (TYPE_OBJECT, String::new())
    }
}

/// The `"type"` of a stored JSON profile, '' when it has none or is prose (PySide6 `profile_json_type`).
pub fn profile_json_type(text: &str) -> &'static str {
    match parse_profile_json(text).as_ref().and_then(|v| v.get(PROFILE_TYPE_KEY)) {
        Some(ProfileValue::Str(s)) => coerce_profile_type(s),
        _ => "",
    }
}

/// A JSON profile with `"type": kind` as its first key (indented like [`normalize_profile_reply`]); a prose
/// profile, or an unknown `kind`, as it is (PySide6 `with_profile_type`).
pub fn with_profile_type(text: &str, kind: &str) -> String {
    let kind = coerce_profile_type(kind);
    let (Some(ProfileValue::Object(items)), false) = (parse_profile_json(text), kind.is_empty()) else {
        return text.to_string();
    };
    let mut out = vec![(PROFILE_TYPE_KEY.to_string(), ProfileValue::Str(kind.to_string()))];
    out.extend(items.into_iter().filter(|(k, _)| k != PROFILE_TYPE_KEY));
    let mut s = String::new();
    ProfileValue::Object(out).write_indented(&mut s, 0);
    s
}

/// The type of `name`'s profile: `Other` for an entry marked "Not a visible thing", `Character` for an entry
/// whose glossary type has the gender field, else `Object`; '' for an object entry with no profile yet (PySide6
/// `profile_type`).
pub fn profile_type(refs: &References, entries: &[GEntry], name: &str, types: &[EntryTypeConfig]) -> &'static str {
    if refs.is_not_visible(name) {
        return TYPE_OTHER;
    }
    if !is_object_entry(entries, name, types) {
        return TYPE_CHARACTER;
    }
    let text = refs.profile_text(name);
    if text.is_empty() {
        return "";
    }
    if profile_json_type(&text) == TYPE_OTHER {
        TYPE_OTHER
    } else {
        TYPE_OBJECT
    }
}

/// Profiles saved before the `"type"` field get one: `Character` for an entry whose glossary type has the gender
/// field, `Object` for any other entry's profile, `Other` for a profile of an entry marked "Not a visible thing". A
/// prose profile and a profile that has a type stay. True when `refs` changed (PySide6 `migrate_profile_types`).
pub fn migrate_profile_types(refs: &mut References, entries: &[GEntry], types: &[EntryTypeConfig]) -> bool {
    let mut changed = false;
    for i in 0..refs.profiles.len() {
        let (name, text) = (refs.profiles[i].0.clone(), refs.profiles[i].1.text.clone());
        if text.trim().is_empty() || parse_profile_json(&text).is_none() || !profile_json_type(&text).is_empty() {
            continue;
        }
        let kind = if !is_object_entry(entries, &name, types) {
            TYPE_CHARACTER
        } else if refs.is_not_visible(&name) {
            TYPE_OTHER
        } else {
            TYPE_OBJECT
        };
        let new = with_profile_type(&text, kind);
        if new != text {
            refs.profiles[i].1.text = new;
            changed = true;
        }
    }
    changed
}

/// True when `reply` is just the word `unspecified`: case-insensitive, ignoring surrounding quotes, a final full stop
/// and whitespace.
fn bare_unspecified(reply: &str) -> bool {
    const QUOTES: &str = "\"'`\u{201c}\u{201d}\u{2018}\u{2019}\u{ab}\u{bb}";
    let mut text = reply.trim().to_string();
    loop {
        let cut = text.trim().trim_matches(|c: char| QUOTES.contains(c));
        let cut = cut.strip_suffix('.').or_else(|| cut.strip_suffix('\u{3002}')).unwrap_or(cut);
        if cut == text {
            break;
        }
        text = cut.to_string();
    }
    text.trim().to_lowercase() == "unspecified"
}

/// Display names of the glossary entries whose translated name appears as a whole word in `scene_prompt` (the match
/// [`relevant_glossary_entries_text`] uses), in glossary order, each once, with at least `min_letters` letters.
pub fn mentioned_entry_names(entries: &[GEntry], scene_prompt: &str, min_letters: usize) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    if scene_prompt.trim().is_empty() {
        return names;
    }
    for e in entries {
        let translated = norm_space(&e.translated);
        if translated.is_empty() || seen.contains(&fold(&translated)) || entry_letters(&translated) < min_letters {
            continue;
        }
        if NamePattern::new(std::slice::from_ref(&translated)).is_some_and(|p| p.is_match(scene_prompt)) {
            seen.insert(fold(&translated));
            names.push(translated);
        }
    }
    names
}

/// True when `name` has no picture at all: none of your own and no reference sheet Glossarion drew.
pub fn lacks_reference_picture(refs: &References, name: &str) -> bool {
    let (user, drawn) = refs.character_images(name);
    user.is_empty() && drawn.is_empty()
}

/// What Auto Expand Profiles does for one chapter picture: `(attach, missing)`.
///
/// `attach`: the names the picture's references are chosen from ([`select_references`]): the scene's characters,
/// then -- when the scene has a character -- every glossary entry of a selected type that the scene prompt mentions
/// (an object that sits next to the character), each once (an entry that is one of the scene's characters under
/// another spelling is not added again). `missing`: `(name, is_object)` of the first `max_refs` of `attach` (the
/// image model's reference limit) whose type is selected and that have no picture yet, in `attach` order, except an
/// entry marked "Not a visible thing" (never made again). Off, or with no reference slot (`max_refs` 0):
/// `(scene, [])`.
///
/// An object entry whose type is not selected (the default) is attached only when it already has a picture of its
/// own (yours, or a sheet Glossarion drew): it wins over a gallery picture ([`gallery_object_names`]).
pub fn auto_expand_plan(
    entries: &[GEntry],
    refs: &References,
    scene: &[String],
    scene_prompt: &str,
    s: &Settings,
    max_refs: usize,
) -> (Vec<String>, Vec<(String, bool)>) {
    let scene: Vec<String> = scene.iter().map(|n| norm_space(n)).filter(|n| !n.is_empty()).collect();
    if !s.auto_expand || max_refs == 0 {
        return (scene, Vec::new());
    }
    let index = SpellingIndex::new(entries);
    let mut attach: Vec<String> = Vec::new();
    let mut spellings: HashSet<String> = HashSet::new();
    for name in &scene {
        if spellings.contains(&fold(name)) {
            continue;
        }
        attach.push(name.clone());
        spellings.extend(index.name_spellings(name));
    }
    if !scene.is_empty() {
        // an object counts only next to a character
        for name in mentioned_entry_names(entries, scene_prompt, s.reference_min_chars) {
            if spellings.contains(&fold(&name)) {
                continue;
            }
            let selected = auto_expand_allows(s, &entry_kind(entries, &name));
            if selected || (is_object_entry(entries, &name, &s.entry_types) && !lacks_reference_picture(refs, &name)) {
                spellings.extend(index.name_spellings(&name));
                attach.push(name);
            }
        }
    }
    let missing = attach
        .iter()
        .take(max_refs)
        .filter(|n| {
            auto_expand_allows(s, &entry_kind(entries, n)) && lacks_reference_picture(refs, n) && !refs.is_not_visible(n)
        })
        .map(|n| (n.clone(), is_object_entry(entries, n, &s.entry_types)))
        .collect();
    (attach, missing)
}

/// The object entries a picture's scene prompt mentions (whole-word translated name, together with a scene
/// character) that get a gallery picture instead of a sheet: glossary order. An object of a selected type (it gets
/// its own sheet), one in `attach` (it has a picture of its own), one that already has a picture, one marked "Not a
/// visible thing" and a character are left out. Auto Expand off: none (PySide6 `gallery_object_names`).
pub fn gallery_object_names(
    entries: &[GEntry],
    refs: &References,
    scene: &[String],
    scene_prompt: &str,
    s: &Settings,
    attach: &[String],
) -> Vec<String> {
    let scene: Vec<String> = scene.iter().map(|n| norm_space(n)).filter(|n| !n.is_empty()).collect();
    if !s.auto_expand || scene.is_empty() {
        return Vec::new();
    }
    let index = SpellingIndex::new(entries);
    let mut taken: HashSet<String> = HashSet::new();
    for name in scene.iter().chain(attach.iter()) {
        taken.extend(index.name_spellings(name));
        taken.insert(fold(&norm_space(name)));
    }
    let mut names = Vec::new();
    for name in mentioned_entry_names(entries, scene_prompt, s.reference_min_chars) {
        if taken.contains(&fold(&name)) || auto_expand_allows(s, &entry_kind(entries, &name)) {
            continue;
        }
        if !is_object_entry(entries, &name, &s.entry_types) || refs.is_not_visible(&name) || !lacks_reference_picture(refs, &name) {
            continue;
        }
        taken.extend(index.name_spellings(&name));
        names.push(name);
    }
    names
}

/// The chapter picture that shows `name` (an object): the most recent one -- the highest chapter position, then the
/// highest picture number -- of the book's progress records (`progress`: the run's `interactive_images_progress`
/// data) whose stored scene prompt names `name` as a whole word (case-insensitive). The chapter may come before or
/// after the picture being drawn; `exclude` (file names) leaves that picture out. Only finished still pictures that
/// are on disk count. Returns the file name (relative to the interactive folder, like a reference picture) or None
/// (PySide6 `gallery_picture`).
pub fn gallery_picture(output_dir: &Path, progress: &Value, name: &str, exclude: &[String]) -> Option<String> {
    let name = norm_space(name);
    if name.is_empty() {
        return None;
    }
    let pattern = NamePattern::new(std::slice::from_ref(&name))?;
    let skip: HashSet<String> = exclude.iter().map(|f| fold(f.rsplit(['/', '\\']).next().unwrap_or(f))).collect();
    let folder = interactive_dir(output_dir);
    let mut best: Option<(String, (i64, usize))> = None;
    for entry in progress.get("chapters").and_then(Value::as_object).into_iter().flat_map(|c| c.values()) {
        let Some(entry) = entry.as_object() else { continue };
        let position = entry.get("chapter").and_then(py_int).unwrap_or(0);
        for (index, record) in entry.get("images").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let Some(record) = record.as_object() else { continue };
            if record.get("status").and_then(Value::as_str) != Some("completed") {
                continue;
            }
            let file = record.get("file").and_then(Value::as_str).unwrap_or("");
            let lower = file.to_lowercase();
            if !["png", "jpg", "jpeg", "webp"].iter().any(|ext| lower.ends_with(&format!(".{ext}")))
                || skip.contains(&fold(file.rsplit(['/', '\\']).next().unwrap_or(file)))
                || !pattern.is_match(record.get("prompt").and_then(Value::as_str).unwrap_or(""))
                || !folder.join(file).is_file()
            {
                continue;
            }
            let key = (position, index);
            if best.as_ref().is_none_or(|(_, b)| key > *b) {
                best = Some((file.to_string(), key));
            }
        }
    }
    best.map(|(file, _)| file)
}

/// `{gender}` of the profile prompt: the `gender_line` text for a confident gender, else ''.
pub fn gender_line_text(gender: Option<&String>, s: &Settings) -> String {
    let Some(gender) = gender.filter(|g| !g.is_empty()) else {
        return String::new();
    };
    if !s.include_gender {
        return String::new();
    }
    let template = s.placeholder_text("gender_line");
    let word = s.placeholder_text(&format!("gender_{gender}"));
    if template.trim().is_empty() || word.trim().is_empty() {
        return String::new();
    }
    fill_placeholders(&template, &[("gender", word)], &[])
}

/// `{priority_characters}`: the `priority_characters` placeholder text with `{names}` = the `names`
/// (the chapter's character list) whose priority is above 0, highest first, joined with ", "; ''
/// (its line removed) when none has one (PySide6 `priority_characters_text`).
pub fn priority_characters_text(s: &Settings, names: &[String], refs: &References) -> String {
    let shown = refs.priority_names(names);
    let template = s.placeholder_text("priority_characters");
    if shown.is_empty() || template.trim().is_empty() {
        return String::new();
    }
    fill_placeholders(&template, &[("names", shown.join(", "))], &[])
}

/// `{narrator}` of the profile prompt for the book's narrator: the `narrator_line` placeholder
/// text (PySide6 `narrator_line_text`).
pub fn narrator_line_text(s: &Settings, name: &str) -> String {
    let template = s.placeholder_text("narrator_line");
    if template.trim().is_empty() {
        return String::new();
    }
    fill_placeholders(&template, &[("name", norm_space(name))], &[])
}

/// The profile request: the profile prompt with `{character_name}`, `{glossary_entry}`,
/// `{gender}`, `{narrator}` ([`narrator_line_text`] for the book's narrator, else '') and
/// `{passages}` (one paragraph per line); a line whose glossary entry, gender or narrator text is
/// empty is removed.
pub fn profile_request_text(
    s: &Settings,
    name: &str,
    entry_text: &str,
    gender_text: &str,
    passages: &[String],
    narrator_text: &str,
) -> String {
    fill_placeholders(
        &s.profile_prompt,
        &[
            ("character_name", name.to_string()),
            ("glossary_entry", entry_text.to_string()),
            ("gender", gender_text.to_string()),
            ("narrator", narrator_text.to_string()),
            ("passages", passages.join("\n")),
        ],
        &LINE_DROP_PLACEHOLDERS,
    )
}

/// The profile request of an object entry (a glossary entry whose type has no gender field): the object profile
/// prompt with `{character_name}`, `{glossary_entry}` and `{passages}` (one paragraph per line); a line whose
/// glossary entry is empty is removed (PySide6 `object_profile_request_text`).
pub fn object_profile_request_text(s: &Settings, name: &str, entry_text: &str, passages: &[String]) -> String {
    fill_placeholders(
        &s.object_profile_prompt,
        &[
            ("character_name", name.to_string()),
            ("glossary_entry", entry_text.to_string()),
            ("passages", passages.join("\n")),
        ],
        &LINE_DROP_PLACEHOLDERS,
    )
}

// ---------------------------------------------------------------------------------------------
// JSON profiles (the default profile prompt asks for a JSON object)
// ---------------------------------------------------------------------------------------------

/// A JSON value with its object keys in the order the reply wrote them (serde_json's own map
/// sorts them; PySide6's dict keeps them).
#[derive(Debug, Clone, PartialEq)]
pub enum ProfileValue {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    Str(String),
    List(Vec<ProfileValue>),
    Object(Vec<(String, ProfileValue)>),
}

impl<'de> serde::Deserialize<'de> for ProfileValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = ProfileValue;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_unit<E>(self) -> std::result::Result<ProfileValue, E> {
                Ok(ProfileValue::Null)
            }
            fn visit_none<E>(self) -> std::result::Result<ProfileValue, E> {
                Ok(ProfileValue::Null)
            }
            fn visit_bool<E>(self, b: bool) -> std::result::Result<ProfileValue, E> {
                Ok(ProfileValue::Bool(b))
            }
            fn visit_i64<E>(self, n: i64) -> std::result::Result<ProfileValue, E> {
                Ok(ProfileValue::Number(n.into()))
            }
            fn visit_u64<E>(self, n: u64) -> std::result::Result<ProfileValue, E> {
                Ok(ProfileValue::Number(n.into()))
            }
            fn visit_f64<E>(self, n: f64) -> std::result::Result<ProfileValue, E> {
                Ok(serde_json::Number::from_f64(n).map(ProfileValue::Number).unwrap_or(ProfileValue::Null))
            }
            fn visit_str<E>(self, s: &str) -> std::result::Result<ProfileValue, E> {
                Ok(ProfileValue::Str(s.to_string()))
            }
            fn visit_string<E>(self, s: String) -> std::result::Result<ProfileValue, E> {
                Ok(ProfileValue::Str(s))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> std::result::Result<ProfileValue, A::Error> {
                let mut out = Vec::new();
                while let Some(v) = a.next_element()? {
                    out.push(v);
                }
                Ok(ProfileValue::List(out))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut a: A) -> std::result::Result<ProfileValue, A::Error> {
                let mut out: Vec<(String, ProfileValue)> = Vec::new();
                while let Some((k, v)) = a.next_entry::<String, ProfileValue>()? {
                    // a repeated key keeps its first place and its last value (a Python dict)
                    match out.iter().position(|(o, _)| *o == k) {
                        Some(i) => out[i].1 = v,
                        None => out.push((k, v)),
                    }
                }
                Ok(ProfileValue::Object(out))
            }
        }
        d.deserialize_any(V)
    }
}

impl ProfileValue {
    fn get(&self, key: &str) -> Option<&ProfileValue> {
        match self {
            ProfileValue::Object(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// `json.dumps(value, ensure_ascii=False, indent=2)`.
    fn write_indented(&self, out: &mut String, depth: usize) {
        let pad = |n: usize| "  ".repeat(n);
        match self {
            ProfileValue::Null => out.push_str("null"),
            ProfileValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            ProfileValue::Number(n) => out.push_str(&n.to_string()),
            ProfileValue::Str(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
            ProfileValue::List(items) if items.is_empty() => out.push_str("[]"),
            ProfileValue::Object(items) if items.is_empty() => out.push_str("{}"),
            ProfileValue::List(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    out.push_str(if i == 0 { "\n" } else { ",\n" });
                    out.push_str(&pad(depth + 1));
                    v.write_indented(out, depth + 1);
                }
                out.push('\n');
                out.push_str(&pad(depth));
                out.push(']');
            }
            ProfileValue::Object(items) => {
                out.push('{');
                for (i, (k, v)) in items.iter().enumerate() {
                    out.push_str(if i == 0 { "\n" } else { ",\n" });
                    out.push_str(&pad(depth + 1));
                    out.push_str(&serde_json::to_string(k).unwrap_or_default());
                    out.push_str(": ");
                    v.write_indented(out, depth + 1);
                }
                out.push('\n');
                out.push_str(&pad(depth));
                out.push('}');
            }
        }
    }
}

/// Answers small models give where the passages give no appearance detail (PySide6
/// `_UNSPECIFIED_WORDS`).
const UNSPECIFIED_WORDS: [&str; 10] = [
    "unspecified",
    "not specified",
    "unknown",
    "not mentioned",
    "not given",
    "not described",
    "undescribed",
    "n/a",
    "na",
    "",
];
/// Appearance details the reference picture does not draw (the outfits worn now and then).
const NOT_DRAWN: [&str; 1] = ["other_outfits"];
/// Appearance details that alone do not tell an illustrator how someone looks.
const NOT_LOOKS: [&str; 2] = ["age", "other_outfits"];

/// The `{"appearance": {...}, "comment": ...}` object of a JSON profile (a code fence and words
/// around the object are allowed), or None for a prose profile or broken JSON (PySide6
/// `parse_profile_json`).
pub fn parse_profile_json(text: &str) -> Option<ProfileValue> {
    let text = text.trim();
    let start = text.find('{')?;
    let end = text.rfind('}')?;
    if end <= start {
        return None;
    }
    let value: ProfileValue = serde_json::from_str(&text[start..=end]).ok()?;
    matches!(value.get("appearance"), Some(ProfileValue::Object(_))).then_some(value)
}

/// Python `str(value)` of a JSON scalar.
fn profile_scalar_text(v: &ProfileValue) -> String {
    match v {
        ProfileValue::Null => String::new(),
        ProfileValue::Bool(b) => if *b { "True" } else { "False" }.into(),
        ProfileValue::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => i.to_string(),
            (_, Some(u), _) => u.to_string(),
            (_, _, Some(f)) if f.fract() == 0.0 && f.abs() < 1e16 => format!("{f:.1}"),
            _ => n.to_string(),
        },
        ProfileValue::Str(s) => s.clone(),
        _ => String::new(),
    }
}

/// PySide6 `_detail_text`: a detail as text ('' when it is unspecified).
fn detail_text(v: &ProfileValue) -> String {
    match v {
        ProfileValue::List(items) => {
            items.iter().map(detail_text).filter(|t| !t.is_empty()).collect::<Vec<_>>().join(", ")
        }
        ProfileValue::Object(items) => items
            .iter()
            .map(|(k, v)| (k, detail_text(v)))
            .filter(|(_, t)| !t.is_empty())
            .map(|(k, t)| format!("{k}: {t}"))
            .collect::<Vec<_>>()
            .join("; "),
        scalar => {
            let text = norm_space(&profile_scalar_text(scalar));
            let bare = fold(text.trim_matches(|c| c == ' ' || c == '.'));
            if UNSPECIFIED_WORDS.contains(&bare.as_str()) {
                String::new()
            } else {
                text
            }
        }
    }
}

/// The profile to store from the text model's reply: a JSON reply indented (one detail per line
/// on the card), anything else as it came (PySide6 `normalize_profile_reply`).
pub fn normalize_profile_reply(reply: &str) -> String {
    match parse_profile_json(reply) {
        Some(value) => {
            let mut out = String::new();
            value.write_indented(&mut out, 0);
            out
        }
        None => reply.trim().to_string(),
    }
}

/// True for a JSON profile whose every appearance detail but the age is unspecified (the
/// passages describe no looks); a prose profile is never counted as one (PySide6
/// `appearance_unspecified`).
pub fn appearance_unspecified(text: &str) -> bool {
    let Some(ProfileValue::Object(appearance)) = parse_profile_json(text).and_then(|v| v.get("appearance").cloned())
    else {
        return false;
    };
    if appearance.iter().any(|(k, v)| !NOT_LOOKS.contains(&fold(k.trim()).as_str()) && !detail_text(v).is_empty()) {
        return false;
    }
    if profile_is_outfits_shape(text) {
        // the outfits shape: the usual outfit and the accessories are looks too ("unspecified" counts as nothing)
        let info = profile_outfits(text);
        return !(info.outfits.first().is_some_and(|o| !o.text().is_empty()) || !info.accessories.is_empty());
    }
    true
}

/// "No pictures of characters with no appearance" (`interactive_images_skip_unspecified_art`):
/// a run draws no reference picture of `name` when it is on and the profile gives no appearance
/// (PySide6 `_build_references` with no names given).
pub fn skips_unspecified_art(s: &Settings, refs: &References, name: &str) -> bool {
    s.skip_unspecified_art && appearance_unspecified(&refs.profile_text(name))
}

/// A profile as the image prompts get it: a JSON profile as "Hair: ...; Eyes: ..." without the
/// unspecified details and without `other_outfits` (a picture shows the usual outfit; the comment
/// is not for the image model); a prose profile as it is (PySide6 `profile_prompt_text`).
///
/// The outfits shape adds its usual outfit (`Outfits`: the first one) and the accessories worn with
/// it (`Accessories`). `outfits = false` leaves every outfit and accessory out (a reference sheet's
/// request: its `{sheet_outfit}` says what that sheet wears).
pub fn profile_prompt_text(text: &str, outfits: bool) -> String {
    let Some(value) = parse_profile_json(text) else {
        return text.trim().to_string();
    };
    let Some(ProfileValue::Object(appearance)) = value.get("appearance") else {
        return String::new();
    };
    let mut parts = Vec::new();
    for (key, detail) in appearance {
        let folded = fold(key.trim());
        if NOT_DRAWN.contains(&folded.as_str()) || (!outfits && OLD_OUTFIT_KEYS.contains(&folded.as_str())) {
            continue;
        }
        let detail = detail_text(detail);
        if detail.is_empty() {
            continue;
        }
        parts.push(format!("{}: {detail}", detail_label(key)));
    }
    if outfits && is_outfits_shape(&value) {
        let info = profile_outfits(text);
        if let Some(usual) = info.outfits.first() {
            if !usual.text().is_empty() {
                parts.push(format!("{}: {}", detail_label("outfits"), usual.text()));
            }
            let worn = info.outfit_accessories(0);
            if !worn.is_empty() {
                parts.push(format!("{}: {}", detail_label("accessories"), worn.join(", ")));
            }
        }
    }
    parts.join("; ")
}

/// Python `str(key).replace('_', ' ').strip().capitalize()`.
fn detail_label(key: &str) -> String {
    let label = key.replace('_', " ");
    let mut chars = label.trim().chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars.as_str().to_lowercase().chars()).collect(),
        None => String::new(),
    }
}

// ---------------------------------------------------------------------------------------------
// Outfits and reference sheets: one sheet per outfit / accessory variant of a character
// ---------------------------------------------------------------------------------------------

/// The appearance details of the older profile shape that describe clothes and accessories (a
/// reference sheet's request leaves them to `{sheet_outfit}`).
const OLD_OUTFIT_KEYS: [&str; 4] = ["usual_outfit", "clothing", "other_outfits", "accessories"];

/// One outfit of a profile ("unspecified" parts are '').
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Outfit {
    pub name: String,
    pub clothes: String,
    pub shoes: String,
    pub accessories: Vec<String>,
    pub when: String,
}

impl Outfit {
    /// `{outfit}`: the outfit's clothes and shoes ("<clothes>, <shoes>", the unspecified parts dropped).
    pub fn text(&self) -> String {
        [self.clothes.as_str(), self.shoes.as_str()].iter().filter(|p| !p.is_empty()).copied().collect::<Vec<_>>().join(", ")
    }
}

/// One accessory of a profile: the item, the body part it is worn on and when.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Accessory {
    pub item: String,
    pub worn_on: String,
    pub when: String,
}

/// The outfits and accessories of a profile (PySide6 `profile_outfits`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProfileOutfits {
    pub outfits: Vec<Outfit>,
    pub accessories: Vec<Accessory>,
}

impl ProfileOutfits {
    /// The accessories worn with outfit `index` (the usual one also gets the accessories no outfit names).
    pub fn outfit_accessories(&self, index: usize) -> Vec<String> {
        let mut items: Vec<String> = self.outfits.get(index).map(|o| o.accessories.clone()).unwrap_or_default();
        if index == 0 {
            let named: HashSet<String> =
                self.outfits.iter().flat_map(|o| o.accessories.iter().map(|i| norm_match(i))).collect();
            items.extend(self.accessories.iter().filter(|a| !named.contains(&norm_match(&a.item))).map(|a| a.item.clone()));
        }
        items
    }
}

fn is_outfits_shape(value: &ProfileValue) -> bool {
    matches!(value.get("outfits"), Some(ProfileValue::List(_))) || matches!(value.get("accessories"), Some(ProfileValue::List(_)))
}

fn profile_is_outfits_shape(text: &str) -> bool {
    parse_profile_json(text).is_some_and(|v| is_outfits_shape(&v))
}

/// A list of accessory names from a list or one value (each once, unspecified ones dropped).
fn accessory_items(value: Option<&ProfileValue>) -> Vec<String> {
    let values: Vec<&ProfileValue> = match value {
        Some(ProfileValue::List(items)) => items.iter().collect(),
        Some(v) => vec![v],
        None => vec![&ProfileValue::Null],
    };
    let mut out: Vec<String> = Vec::new();
    for item in values {
        let text = match item {
            ProfileValue::Object(_) => item.get("item").map(detail_text).unwrap_or_default(),
            other => detail_text(other),
        };
        if !text.is_empty() && out.iter().all(|o| norm_match(o) != norm_match(&text)) {
            out.push(text);
        }
    }
    out
}

/// The outfits and accessories of a profile ("unspecified" is nothing; an outfit with nothing given
/// is left out). The older shape (`usual_outfit` or `clothing`, `other_outfits` and `accessories`
/// strings) reads as one outfit with one accessory (its whole text) worn with it; a prose profile
/// has none (PySide6 `profile_outfits`).
pub fn profile_outfits(text: &str) -> ProfileOutfits {
    let mut out = ProfileOutfits::default();
    let Some(value) = parse_profile_json(text) else {
        return out;
    };
    let field = |v: &ProfileValue, k: &str| v.get(k).map(detail_text).unwrap_or_default();
    if is_outfits_shape(&value) {
        if let Some(ProfileValue::List(raw)) = value.get("accessories") {
            for item in raw {
                let (name, worn_on, when) = match item {
                    ProfileValue::Object(_) => (field(item, "item"), field(item, "worn_on"), field(item, "when")),
                    other => (detail_text(other), String::new(), String::new()),
                };
                if !name.is_empty() && out.accessories.iter().all(|a| norm_match(&a.item) != norm_match(&name)) {
                    out.accessories.push(Accessory { item: name, worn_on, when });
                }
            }
        }
        if let Some(ProfileValue::List(raw)) = value.get("outfits") {
            for item in raw {
                let outfit = match item {
                    ProfileValue::Object(_) => Outfit {
                        name: field(item, "name"),
                        clothes: field(item, "clothes"),
                        shoes: field(item, "shoes"),
                        accessories: match item.get("accessories") {
                            Some(v) if !matches!(v, ProfileValue::Null) && profile_truthy(v) => accessory_items(Some(v)),
                            _ => Vec::new(),
                        },
                        when: field(item, "when"),
                    },
                    other => Outfit { clothes: detail_text(other), ..Default::default() },
                };
                if !outfit.clothes.is_empty() || !outfit.shoes.is_empty() || !outfit.accessories.is_empty() {
                    out.outfits.push(outfit);
                }
            }
        }
        return out;
    }
    let Some(ProfileValue::Object(appearance)) = value.get("appearance") else {
        return out;
    };
    let get = |k: &str| appearance.iter().find(|(key, _)| fold(key.trim()) == k).map(|(_, v)| v);
    let clothes = get("usual_outfit").or_else(|| get("clothing")).map(detail_text).unwrap_or_default();
    let worn = accessory_items(get("accessories"));
    out.accessories = worn.iter().map(|i| Accessory { item: i.clone(), ..Default::default() }).collect();
    if !clothes.is_empty() || !worn.is_empty() {
        out.outfits.push(Outfit { clothes, accessories: worn, ..Default::default() });
    }
    out
}

/// Python truthiness of a JSON value (`raw.get('accessories') or []`).
fn profile_truthy(v: &ProfileValue) -> bool {
    match v {
        ProfileValue::Null => false,
        ProfileValue::Bool(b) => *b,
        ProfileValue::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        ProfileValue::Str(s) => !s.is_empty(),
        ProfileValue::List(l) => !l.is_empty(),
        ProfileValue::Object(o) => !o.is_empty(),
    }
}

/// `{accessories}`: the items joined with ", " and " and ".
pub fn join_items(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// One reference sheet of a character (PySide6 `sheet_plan` items).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sheet {
    pub id: String,
    pub outfit: Outfit,
    pub outfit_text: String,
    /// The accessories worn on this sheet.
    pub accessories: Vec<String>,
    /// The id of the sheet it is drawn from; None = the first sheet, drawn from the Art style reference.
    pub parent: Option<String>,
    pub label: String,
    /// The profile names any accessory at all.
    pub any_accessories: bool,
}

/// The reference sheets of a character's profile, in drawing order (PySide6 `sheet_plan`):
/// 1. the usual outfit (the first), no accessories; 2. the usual outfit with all its accessories
/// that do not clash (two clash when they are worn on the same body part) -- from sheet 1; 3. each
/// other outfit, no accessories -- from sheet 1; 4. the outfits that differ from an earlier one only
/// in the shoes -- from that outfit's sheet; 5. the other choices of clashing accessories, then the
/// other outfits with their accessories -- from that outfit's sheet. An outfit with no clothes and
/// no shoes given is the usual outfit (no sheet of its own). A sheet identical to an earlier
/// one is skipped; one outfit and no accessories (or a prose profile) is one sheet. `max_sheets`
/// cuts the list (the parents come first, so they stay).
pub fn sheet_plan(text: &str, max_sheets: Option<usize>) -> Vec<Sheet> {
    let info = profile_outfits(text);
    let outfits: Vec<Outfit> = if info.outfits.is_empty() { vec![Outfit::default()] } else { info.outfits.clone() };
    let worn_on: HashMap<String, String> =
        info.accessories.iter().map(|a| (norm_match(&a.item), norm_match(&a.worn_on))).collect();
    let any_accessories = !info.accessories.is_empty() || outfits.iter().any(|o| !o.accessories.is_empty());
    let mut sheets: Vec<Sheet> = Vec::new();
    let mut ids: Vec<((String, Vec<String>), String)> = Vec::new();

    let mut add = |sheets: &mut Vec<Sheet>, index: usize, items: &[String], parent: Option<String>| -> String {
        let outfit = &outfits[index];
        // an outfit whose clothes and shoes the profile does not give is the usual outfit: no sheet of
        // its own, its accessories are drawn on the usual outfit
        let own = outfit.text();
        let outfit_text = if own.is_empty() { outfits[0].text() } else { own };
        let mut parts: Vec<String> = items.iter().map(|i| norm_match(i)).collect();
        parts.sort();
        let key = (norm_match(&outfit_text), parts);
        if let Some((_, id)) = ids.iter().find(|(k, _)| *k == key) {
            return id.clone();
        }
        let head = if key.0.is_empty() { "-".to_string() } else { key.0.clone() };
        let id = head + &key.1.iter().map(|p| format!("+{p}")).collect::<String>();
        let title = if outfit.name.is_empty() { outfit_text.clone() } else { outfit.name.clone() };
        let label = [title, items.join(", ")].into_iter().filter(|p| !p.is_empty()).collect::<Vec<_>>().join(" + ");
        sheets.push(Sheet {
            id: id.clone(),
            outfit: outfit.clone(),
            outfit_text,
            accessories: items.to_vec(),
            parent,
            label,
            any_accessories,
        });
        ids.push((key, id.clone()));
        id
    };
    // (the items worn together: each body part once, in order; [(an item left out, the one it clashed with)])
    let choose = |items: Vec<String>| -> (Vec<String>, Vec<(String, String)>) {
        let mut chosen = Vec::new();
        let mut left = Vec::new();
        let mut taken: HashMap<String, String> = HashMap::new();
        for item in items {
            let part = worn_on.get(&norm_match(&item)).cloned().unwrap_or_default();
            if !part.is_empty() {
                if let Some(kept) = taken.get(&part) {
                    left.push((item, kept.clone()));
                    continue;
                }
                taken.insert(part, item.clone());
            }
            chosen.push(item);
        }
        (chosen, left)
    };
    let variants = |index: usize, bare: &str| -> Vec<(Vec<String>, String)> {
        let (chosen, left) = choose(info.outfit_accessories(index));
        let mut out = Vec::new();
        if !chosen.is_empty() {
            out.push((chosen.clone(), bare.to_string()));
        }
        for (item, clashed) in left {
            out.push((chosen.iter().map(|w| if *w == clashed { item.clone() } else { w.clone() }).collect(), bare.to_string()));
        }
        out
    };

    let mut bare: HashMap<usize, String> = HashMap::new();
    bare.insert(0, add(&mut sheets, 0, &[], None));
    let first = variants(0, &bare[&0]);
    if let Some((items, _)) = first.first() {
        add(&mut sheets, 0, items, Some(bare[&0].clone()));
    }
    let mut base: HashMap<usize, usize> = HashMap::new();
    for index in 1..outfits.len() {
        let clothes = norm_match(&outfits[index].clothes);
        for earlier in 0..index {
            if !clothes.is_empty()
                && norm_match(&outfits[earlier].clothes) == clothes
                && !base.contains_key(&earlier)
                && norm_match(&outfits[earlier].shoes) != norm_match(&outfits[index].shoes)
            {
                base.insert(index, earlier);
                break;
            }
        }
    }
    for index in 1..outfits.len() {
        if !base.contains_key(&index) {
            let id = if outfits[index].text().is_empty() {
                bare[&0].clone()
            } else {
                add(&mut sheets, index, &[], Some(bare[&0].clone()))
            };
            bare.insert(index, id);
        }
    }
    for index in 1..outfits.len() {
        if let Some(earlier) = base.get(&index) {
            let parent = bare[earlier].clone();
            let id = add(&mut sheets, index, &[], Some(parent));
            bare.insert(index, id);
        }
    }
    for (items, parent) in first.iter().skip(1) {
        add(&mut sheets, 0, items, Some(parent.clone()));
    }
    for index in 1..outfits.len() {
        for (items, parent) in variants(index, &bare[&index]) {
            add(&mut sheets, index, &items, Some(parent));
        }
    }
    if let Some(max) = max_sheets {
        sheets.truncate(max.max(1));
    }
    sheets
}

/// `{sheet_outfit}`: what one sheet wears, from the `sheet_outfit_bare` / `sheet_outfit_with`
/// placeholder texts (`{outfit}`, `{accessories}`); '' (its line removed) when the profile gives no
/// outfit and no accessory (a prose profile: the request it sent before; PySide6 `sheet_outfit_text`).
pub fn sheet_outfit_text(s: &Settings, sheet: &Sheet) -> String {
    if sheet.outfit_text.is_empty() && sheet.accessories.is_empty() && !sheet.any_accessories {
        return String::new();
    }
    let name = if sheet.accessories.is_empty() { "sheet_outfit_bare" } else { "sheet_outfit_with" };
    // the outfit's own closing full stop goes: the placeholder text goes on after it
    let outfit = sheet.outfit_text.trim_end_matches([' ', '.']).to_string();
    let text = fill_placeholders(
        &s.placeholder_text(name),
        &[("outfit", outfit.clone()), ("accessories", join_items(&sheet.accessories))],
        &[],
    );
    if outfit.is_empty() {
        text.trim().trim_start_matches(|c: char| ",;: ".contains(c)).trim().to_string()
    } else {
        text.trim().to_string()
    }
}

/// `{reference_list}`: one line per attached reference from the reference line text.
pub fn reference_list_text(picked: &[(Option<String>, String)], line_template: &str, style_label: &str) -> String {
    picked
        .iter()
        .enumerate()
        .map(|(i, (name, _))| {
            fill_placeholders(
                line_template,
                &[("n", (i + 1).to_string()), ("name", name.clone().unwrap_or_else(|| style_label.to_string()))],
                &[],
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The reference-art request of one sheet (`sheet`: an item of [`sheet_plan`]; None = the
/// profile's first sheet): the reference prompt (the first sheet) or the other-sheets prompt (a
/// sheet drawn from another one) with `{art_style}`, `{character_name}`, `{glossary_entry}`,
/// `{character_profile}`, `{sheet_outfit}` and `{reference_list}`; a line whose placeholder is empty
/// is removed. When `{sheet_outfit}` says what the sheet wears, `{character_profile}` leaves the
/// outfits out (PySide6 `reference_request_text`).
pub fn reference_request_text(
    s: &Settings,
    name: &str,
    entry_text: &str,
    profile: &str,
    picked: &[(Option<String>, String)],
    sheet: Option<&Sheet>,
) -> String {
    reference_request_text_for(s, name, entry_text, profile, picked, sheet, false)
}

/// [`reference_request_text`]; `object` (a glossary entry that is not a character, [`is_object_entry`]): the object
/// reference prompt (`{art_style}`, `{character_name}`, `{glossary_entry}`, `{character_profile}` = its object
/// profile, `{reference_list}`).
pub fn reference_request_text_for(
    s: &Settings,
    name: &str,
    entry_text: &str,
    profile: &str,
    picked: &[(Option<String>, String)],
    sheet: Option<&Sheet>,
    object: bool,
) -> String {
    let first;
    let sheet = match sheet {
        Some(sheet) => sheet,
        None => {
            first = sheet_plan(profile, Some(1)).remove(0);
            &first
        }
    };
    let outfit = sheet_outfit_text(s, sheet);
    let template = if object {
        &s.object_reference_prompt
    } else if sheet.parent.is_none() {
        &s.reference_prompt
    } else {
        &s.reference_variant_prompt
    };
    let mut drop: Vec<&str> = LINE_DROP_PLACEHOLDERS.to_vec();
    drop.push("reference_list");
    fill_placeholders(
        template,
        &[
            ("art_style", s.art_style.clone()),
            ("character_name", name.to_string()),
            ("glossary_entry", entry_text.to_string()),
            ("character_profile", profile_prompt_text(profile, outfit.is_empty())),
            ("sheet_outfit", outfit),
            (
                "reference_list",
                reference_list_text(picked, &s.reference_line, &s.placeholder_text("style_reference")),
            ),
        ],
        &drop,
    )
}

/// `{character_profiles}`: one line per pictured character that has a profile.
pub fn character_profiles_text(refs: &References, scene: &[String], s: &Settings) -> String {
    let template = s.placeholder_text("character_profile_line");
    if template.trim().is_empty() {
        return String::new();
    }
    let mut lines = Vec::new();
    let mut seen = HashSet::new();
    for name in scene {
        let key = fold(&norm_space(name));
        let text = profile_prompt_text(&refs.profile_text(name), true);
        if key.is_empty() || seen.contains(&key) || text.is_empty() {
            continue;
        }
        seen.insert(key);
        lines.push(fill_placeholders(&template, &[("name", norm_space(name)), ("profile", text)], &[]));
    }
    lines.join("\n")
}

/// The ratio of picture `index` (1-based) of the chapter at `position`: the fixed ratio, or with
/// Auto one of the ticked ratios picked from a hash of `position:index` ('' = send no ratio).
pub fn pick_aspect_ratio(s: &Settings, position: usize, index: usize) -> String {
    if s.aspect_ratio != "auto" {
        return if ASPECT_CHOICES.contains(&s.aspect_ratio.as_str()) { s.aspect_ratio.clone() } else { String::new() };
    }
    if s.aspect_choices.is_empty() {
        return String::new();
    }
    let digest = Sha256::digest(format!("{position}:{index}").as_bytes());
    let n = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]) as usize;
    s.aspect_choices[n % s.aspect_choices.len()].clone()
}

/// How many reference images `model` takes (None = no known limit).
pub fn reference_limit(model: &str) -> Option<usize> {
    let m = model.to_lowercase();
    static DALLE3: OnceLock<Regex> = OnceLock::new();
    static DALLE2: OnceLock<Regex> = OnceLock::new();
    static GEMINI: OnceLock<Regex> = OnceLock::new();
    if rx(&DALLE3, r"dall-?e-?3").is_match(&m) {
        Some(0)
    } else if rx(&DALLE2, r"dall-?e-?2").is_match(&m) || m.contains("gpt-image") {
        Some(1)
    } else if m.contains("imagen") {
        Some(0)
    } else if rx(&GEMINI, r"gemini.*image|nano-?banana").is_match(&m) {
        Some(14)
    } else {
        None
    }
}

pub fn effective_reference_count(model: &str, max_refs: usize) -> usize {
    match reference_limit(model) {
        Some(limit) => max_refs.min(limit),
        None => max_refs,
    }
}

/// `image` (the model draws pictures), `text_only` (a family known to answer in text only) or
/// `unknown` (the run tries it with one real picture request).
pub fn image_capability(model: &str) -> &'static str {
    let v = model.trim().to_lowercase();
    if v.is_empty() {
        return "unknown";
    }
    if v.contains("image") || v.contains("nano-banana") || v.starts_with("authgpt/") || v.starts_with("authgem/") {
        return "image";
    }
    static TEXT_ONLY: OnceLock<Regex> = OnceLock::new();
    if rx(&TEXT_ONLY, r"(?:^|[/:])(?:deepseek|claude|llama|mistral|mixtral|codestral|qwen|kimi|glm|command|sonar|yi-)")
        .is_match(&v)
    {
        return "text_only";
    }
    "unknown"
}

// ---------------------------------------------------------------------------------------------
// References (`Interactive_Images/references.json`)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Profile {
    pub text: String,
    pub source: String,
    pub updated: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct References {
    pub characters: Vec<(String, Vec<String>)>,
    pub style: Vec<String>,
    pub profiles: Vec<(String, Profile)>,
    pub generated: Vec<String>,
    pub style_book: Option<String>,
    /// "Generated image": the picked picture (`style_generated`, relative to the output folder, e.g.
    /// `Interactive_Images/Glossarion_ch001_1.png`); None = the book's first generated picture.
    pub style_generated: Option<String>,
    /// The glossary entries picked by hand (`picked`, PySide6 Pick characters); None = never picked
    /// (the filter and Max characters choose). An empty list is a pick too.
    pub picked: Option<Vec<String>>,
    /// The character who tells the story in the first person ("I"; PySide6 `narrator`); None = none.
    pub narrator: Option<String>,
    /// The characters' priority (`priority`: `{name: 1..5}`; absent = 0, no priority).
    pub priority: Vec<(String, i64)>,
    /// The object entries marked "Not a visible thing" (`not_visible`: a list of names): no sheet, no gallery picture,
    /// never asked again until the mark is cleared.
    pub not_visible: Vec<String>,
    /// The profile reply's comment of each of those entries (`not_visible_comments`: `{name: comment}`).
    pub not_visible_comments: Vec<(String, String)>,
    /// The reference sheets Glossarion drew (`sheets`: `{relative path: {id, label, order}}`).
    pub sheets: Vec<(String, SheetInfo)>,
    /// The names you gave pictures (`picture_names`: `{relative path: name}`; Rename sheet…).
    pub picture_names: Vec<(String, String)>,
    /// The card order you set (`picture_order`: `{character: [relative paths]}`; drag, Move left / right).
    pub picture_order: Vec<(String, Vec<String>)>,
    /// The parents chosen with Regenerate sheet from… (`sheet_parents`: `{character: {sheet id: parent id}}`).
    pub sheet_parents: Vec<(String, Vec<(String, String)>)>,
    /// Each character's art undo / redo steps (`art_history`).
    pub art_history: Vec<(String, crate::interactive_images_art::ArtHistory)>,
    /// Every other top-level key of the file (written by PySide6 / Flet), kept as it was so a save
    /// from here never drops it.
    pub extra: Map<String, Value>,
}

/// The stored entry of a drawn reference sheet: the sheet id of [`sheet_plan`], its label and its
/// place in the plan. A drawn picture without an entry is the first sheet.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SheetInfo {
    pub id: String,
    pub label: String,
    pub order: i64,
    /// The sheet id it was drawn from (None = the art style, or not recorded).
    pub parent: Option<String>,
}

/// `references.json` key of the characters' priority (PySide6 `PRIORITY_KEY`).
pub const PRIORITY_KEY: &str = "priority";
pub const MAX_PRIORITY: i64 = 5;
/// `references.json` key of the drawn reference sheets (PySide6 `SHEETS_KEY`).
pub const SHEETS_KEY: &str = "sheets";

/// Whether a run draws reference art of a character with these `(user images, drawn images)`
/// ([`References::character_images`]): only one without any art gets its sheets (the whole plan);
/// one with drawn art gets more only from **Add additional art**.
pub fn run_draws_art(user: &[String], drawn: &[String]) -> bool {
    user.is_empty() && drawn.is_empty()
}

/// The card button that draws [`References::additional_sheets`] (PySide6 `ADDITIONAL_ART_LABEL`).
pub const ADDITIONAL_ART_LABEL: &str = "Add additional art";

/// The ids of the sheets Add additional art draws once every planned sheet is there (PySide6 `EXTRA_SHEET`).
pub const EXTRA_SHEET: &str = "extra#";
/// The parent id of such a sheet drawn from your own image: this and its path (PySide6 `PICTURE_PARENT`).
pub const PICTURE_PARENT: &str = "picture:";

/// The **Add additional art** tooltip: `count` planned sheets to draw, else one more (PySide6
/// `additional_art_tooltip`).
pub fn additional_art_tooltip(count: usize) -> String {
    if count > 0 {
        let noun = if count == 1 { "sheet" } else { "sheets" };
        return format!("Draw the {count} more reference {noun} this profile plans (outfits and accessories), from the first sheet.");
    }
    "Draw one more reference sheet of this character and add it; the pictures on the card stay.".into()
}

/// A priority 0..[`MAX_PRIORITY`] (anything else = 0; PySide6 `coerce_priority`).
pub fn coerce_priority(v: &Value) -> i64 {
    py_int(v).map(|n| n.clamp(0, MAX_PRIORITY)).unwrap_or(0)
}

/// The `references.json` keys [`References`] reads itself; any other key goes to `extra`.
const REFERENCES_KEYS: [&str; 17] = [
    "version",
    "characters",
    "style",
    "profiles",
    "generated",
    "style_book",
    "style_generated",
    "picked",
    "narrator",
    PRIORITY_KEY,
    NOT_VISIBLE_KEY,
    NOT_VISIBLE_COMMENTS_KEY,
    SHEETS_KEY,
    crate::interactive_images_art::PICTURE_NAMES_KEY,
    crate::interactive_images_art::PICTURE_ORDER_KEY,
    crate::interactive_images_art::SHEET_PARENTS_KEY,
    crate::interactive_images_art::ART_HISTORY_KEY,
];

fn string_list(v: Option<&Value>) -> Vec<String> {
    v.and_then(|x| x.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default()
}

pub(crate) fn lookup<'a, T>(list: &'a [(String, T)], name: &str) -> Option<usize> {
    list.iter().position(|(k, _)| k == name).or_else(|| {
        let f = fold(name);
        list.iter().position(|(k, _)| fold(k) == f)
    })
}

/// Held while references.json is read, changed and written: a job's result and an edit made on the page meanwhile
/// both stay. Never held over an await.
pub fn references_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

impl References {
    pub fn load(output_dir: &Path) -> Self {
        Self::read(output_dir).unwrap_or_default()
    }

    /// Take over what the page stored since this copy was read (nothing when the file cannot be read).
    fn reload(&mut self, output_dir: &Path) {
        if let Some(stored) = Self::read(output_dir) {
            *self = stored;
        }
    }

    fn read(output_dir: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(references_path(output_dir)).ok()?;
        let Ok(Value::Object(data)) = serde_json::from_str::<Value>(&text) else {
            return None;
        };
        let mut refs = Self::default();
        if let Some(Value::Object(chars)) = data.get("characters") {
            for (k, v) in chars {
                if v.is_array() {
                    refs.characters.push((k.clone(), string_list(Some(v))));
                }
            }
        }
        refs.style = string_list(data.get("style"));
        refs.generated = string_list(data.get("generated"));
        if let Some(Value::Object(profiles)) = data.get("profiles") {
            for (k, v) in profiles {
                let (text, source, updated) = match v {
                    Value::String(s) => (s.clone(), String::new(), String::new()),
                    Value::Object(o) => match o.get("text").and_then(|t| t.as_str()) {
                        Some(t) => (
                            t.to_string(),
                            o.get("source").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                            o.get("updated").map(|x| if truthy(x) { py_str(x) } else { String::new() }).unwrap_or_default(),
                        ),
                        None => continue,
                    },
                    _ => continue,
                };
                let source = if source == "edited" { "edited" } else { "auto" }.to_string();
                refs.profiles.push((k.clone(), Profile { text, source, updated }));
            }
        }
        refs.style_book = data.get("style_book").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(String::from);
        refs.style_generated =
            data.get("style_generated").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(String::from);
        refs.picked = data.get("picked").filter(|v| v.is_array()).map(|v| clean_picked_names(&string_list(Some(v))));
        refs.narrator =
            data.get("narrator").and_then(|v| v.as_str()).map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        for item in data.get(NOT_VISIBLE_KEY).and_then(Value::as_array).into_iter().flatten() {
            // the object entries whose profile said they are not something that can be seen
            let name = item.as_str().map(norm_space).unwrap_or_default();
            if !name.is_empty() && !refs.not_visible.contains(&name) {
                refs.not_visible.push(name);
            }
        }
        if let Some(Value::Object(comments)) = data.get(NOT_VISIBLE_COMMENTS_KEY) {
            // the reply's "comment" of each of those entries (a comment without its mark is dropped)
            for (name, value) in comments {
                let (name, comment) = (norm_space(name), value.as_str().map(norm_space).unwrap_or_default());
                if !comment.is_empty() && refs.is_not_visible(&name) {
                    refs.not_visible_comments.push((name, comment));
                }
            }
        }
        if let Some(Value::Object(priority)) = data.get(PRIORITY_KEY) {
            // the characters' priority (1..5; absent = 0, no priority)
            for (name, value) in priority {
                let (name, level) = (norm_space(name), coerce_priority(value));
                if level > 0 && !name.is_empty() {
                    match refs.priority.iter().position(|(k, _)| *k == name) {
                        Some(i) => refs.priority[i].1 = level,
                        None => refs.priority.push((name, level)),
                    }
                }
            }
        }
        if let Some(Value::Object(sheets)) = data.get(SHEETS_KEY) {
            // the reference sheets Glossarion drew: {relative path: {id, label, order}}
            for (rel, value) in sheets {
                if let Some(id) = value.get("id").and_then(Value::as_str) {
                    let label = value.get("label").filter(|v| truthy(v)).map(py_str).unwrap_or_default();
                    let order = value.get("order").and_then(py_int).unwrap_or(0);
                    // the sheet it was drawn from (None = the art style)
                    let parent = value.get("parent").and_then(Value::as_str).map(String::from);
                    refs.sheets.push((rel.clone(), SheetInfo { id: id.to_string(), label, order, parent }));
                }
            }
        }
        crate::interactive_images_art::load_picture_tools(&data, &mut refs);
        refs.extra = data.into_iter().filter(|(k, _)| !REFERENCES_KEYS.contains(&k.as_str())).collect();
        Some(refs)
    }

    /// The book's narrator (the character "I" is in a first-person novel), or None (PySide6
    /// `narrator_name`).
    pub fn narrator_name(&self) -> Option<String> {
        self.narrator.as_deref().map(norm_space).filter(|s| !s.is_empty())
    }

    pub fn is_narrator(&self, name: &str) -> bool {
        self.narrator_name().is_some_and(|n| fold(&n) == fold(&norm_space(name)))
    }

    /// Make `name` the book's narrator (one at a time); None or a blank name clears it (PySide6
    /// `set_narrator`).
    pub fn set_narrator(&mut self, name: Option<&str>) {
        self.narrator = name.map(norm_space).filter(|s| !s.is_empty());
    }

    pub fn to_json(&self) -> Value {
        let mut chars = Map::new();
        for (k, v) in &self.characters {
            chars.insert(k.clone(), json!(v));
        }
        let mut profiles = Map::new();
        for (k, p) in &self.profiles {
            profiles.insert(k.clone(), json!({ "text": p.text, "source": p.source, "updated": p.updated }));
        }
        let mut out = Value::Object(self.extra.clone());
        out["version"] = json!(1);
        out["characters"] = json!(chars);
        out["style"] = json!(self.style);
        out["profiles"] = json!(profiles);
        out["generated"] = json!(self.generated);
        if let Some(n) = &self.narrator {
            out["narrator"] = json!(n);
        }
        if let Some(sb) = &self.style_book {
            out["style_book"] = json!(sb);
        }
        if let Some(sg) = &self.style_generated {
            out["style_generated"] = json!(sg);
        }
        if let Some(picked) = &self.picked {
            out["picked"] = json!(picked);
        }
        if !self.priority.is_empty() {
            let mut priority = Map::new();
            for (k, v) in &self.priority {
                priority.insert(k.clone(), json!(v));
            }
            out[PRIORITY_KEY] = Value::Object(priority);
        }
        if !self.not_visible.is_empty() {
            out[NOT_VISIBLE_KEY] = json!(self.not_visible);
        }
        if !self.not_visible_comments.is_empty() {
            let mut comments = Map::new();
            for (name, comment) in &self.not_visible_comments {
                comments.insert(name.clone(), json!(comment));
            }
            out[NOT_VISIBLE_COMMENTS_KEY] = Value::Object(comments);
        }
        if !self.sheets.is_empty() {
            let mut sheets = Map::new();
            for (rel, info) in &self.sheets {
                sheets.insert(rel.clone(), crate::interactive_images_art::sheet_info_json(info));
            }
            out[SHEETS_KEY] = Value::Object(sheets);
        }
        crate::interactive_images_art::save_picture_tools(self, &mut out);
        out
    }

    /// True when `name` is marked "Not a visible thing".
    pub fn is_not_visible(&self, name: &str) -> bool {
        let folded = fold(&norm_space(name));
        !folded.is_empty() && self.not_visible.iter().any(|n| fold(&norm_space(n)) == folded)
    }

    /// Mark (`flag`) or un-mark `name` as "Not a visible thing" (the caller saves). True when this changed it
    /// (PySide6 `set_not_visible`).
    pub fn set_not_visible(&mut self, name: &str, flag: bool) -> bool {
        let name = norm_space(name);
        let had = self.is_not_visible(&name);
        if flag && (had || name.is_empty()) {
            return false;
        }
        let folded = fold(&name);
        if !flag {
            self.not_visible_comments.retain(|(n, _)| fold(&norm_space(n)) != folded);
        }
        self.not_visible.retain(|n| fold(&norm_space(n)) != folded);
        if flag {
            self.not_visible.push(name);
        }
        flag != had
    }

    /// Mark `name` "Not a visible thing" with the profile reply's `comment` (an empty comment removes the stored one).
    /// True when this changed the references (PySide6 `set_not_visible(refs, name, True, comment)`).
    pub fn set_not_visible_with_comment(&mut self, name: &str, comment: &str) -> bool {
        let name = norm_space(name);
        if name.is_empty() {
            return false;
        }
        let marked = self.set_not_visible(&name, true);
        let comment = norm_space(comment);
        if self.not_visible_comment(&name) == comment {
            return marked;
        }
        let folded = fold(&name);
        self.not_visible_comments.retain(|(n, _)| fold(&norm_space(n)) != folded);
        if !comment.is_empty() {
            // under the name the mark has
            let marked_name = self.not_visible.iter().find(|n| fold(&norm_space(n)) == folded).cloned().unwrap_or(name);
            self.not_visible_comments.push((marked_name, comment));
        }
        true
    }

    /// The stored comment of "Not a visible thing" entry `name` ('' when none; PySide6 `not_visible_comment`).
    pub fn not_visible_comment(&self, name: &str) -> String {
        let folded = fold(&norm_space(name));
        self.not_visible_comments
            .iter()
            .find(|(n, _)| fold(&norm_space(n)) == folded)
            .map(|(_, c)| c.clone())
            .unwrap_or_default()
    }

    /// The priority of `name` in this book (0 = none; PySide6 `character_priority`).
    pub fn character_priority(&self, name: &str) -> i64 {
        lookup(&self.priority, &norm_space(name)).map(|i| self.priority[i].1.clamp(0, MAX_PRIORITY)).unwrap_or(0)
    }

    /// Store the priority of `name`; 0 removes it. Returns the stored value (PySide6 `set_character_priority`).
    pub fn set_character_priority(&mut self, name: &str, value: i64) -> i64 {
        let name = norm_space(name);
        let value = value.clamp(0, MAX_PRIORITY);
        if let Some(i) = lookup(&self.priority, &name) {
            self.priority.remove(i);
        }
        if !name.is_empty() && value > 0 {
            self.priority.push((name, value));
        }
        value
    }

    /// `names` highest priority first; names of one level keep their order (PySide6 `by_priority`).
    pub fn by_priority(&self, names: &[String]) -> Vec<String> {
        let mut out = names.to_vec();
        if !self.priority.is_empty() {
            // a stable sort: one level keeps the glossary order
            out.sort_by_key(|n| -self.character_priority(n));
        }
        out
    }

    /// The `names` with a priority above 0, highest first (`{priority_characters}`'s `{names}`).
    pub fn priority_names(&self, names: &[String]) -> Vec<String> {
        self.by_priority(names).into_iter().filter(|n| self.character_priority(n) > 0).collect()
    }

    /// The stored sheet entry of a drawn picture, or None.
    pub fn sheet_info(&self, rel: &str) -> Option<&SheetInfo> {
        self.sheets.iter().find(|(r, _)| r == rel).map(|(_, info)| info)
    }

    /// Remember that the drawn picture `rel` is `sheet` (its place in the plan: `order`).
    pub fn record_sheet(&mut self, rel: &str, sheet: &Sheet, order: usize) {
        self.record_sheet_from(rel, sheet, order, None);
    }

    /// [`References::record_sheet`] drawn from the sheet `parent` (an id; None = the plan's parent).
    pub fn record_sheet_from(&mut self, rel: &str, sheet: &Sheet, order: usize, parent: Option<String>) {
        let info = SheetInfo {
            id: sheet.id.clone(),
            label: sheet.label.clone(),
            order: order as i64,
            parent: parent.or_else(|| sheet.parent.clone()),
        };
        match self.sheets.iter().position(|(r, _)| r == rel) {
            Some(i) => self.sheets[i].1 = info,
            None => self.sheets.push((rel.to_string(), info)),
        }
    }

    /// `[(sheet id, relative path)]` of the sheets of `name` on hand; a drawn picture without a sheet
    /// entry is the plan's first sheet (`plan`, else the id ''; PySide6 `drawn_sheet_ids`).
    pub fn drawn_sheet_ids(&self, name: &str, plan: &[Sheet]) -> Vec<(String, String)> {
        let first = plan.first().map(|s| s.id.clone()).unwrap_or_default();
        let mut out: Vec<(String, String)> = Vec::new();
        for rel in self.character_images(name).1 {
            let id = self.sheet_info(&rel).map(|i| i.id.clone()).unwrap_or_else(|| first.clone());
            if !out.iter().any(|(k, _)| *k == id) {
                out.push((id, rel));
            }
        }
        out
    }

    /// Whether Glossarion drew a picture of `name` (any reference sheet, or a picture drawn before
    /// there were several sheets); the user's own images do not count (PySide6 `has_drawn_art`).
    pub fn has_drawn_art(&self, name: &str) -> bool {
        !self.character_images(name).1.is_empty()
    }

    /// [`References::drawn_sheet_ids`] of `plan`; when the plan's first sheet has no picture but the
    /// character has a drawn first sheet (its entry's order is 0, or it was drawn before there were
    /// several sheets), that picture is the first sheet, so a profile edited after the first sheet
    /// was drawn keeps it (PySide6 `planned_drawn_sheets`).
    pub fn planned_drawn_sheets(&self, name: &str, plan: &[Sheet]) -> Vec<(String, String)> {
        let mut have = self.drawn_sheet_ids(name, plan);
        if let Some(first) = plan.first() {
            if !have.iter().any(|(id, _)| *id == first.id) {
                let found = self
                    .character_images(name)
                    .1
                    .into_iter()
                    .find(|rel| self.sheet_info(rel).map(|i| i.order == 0).unwrap_or(true));
                if let Some(rel) = found {
                    have.push((first.id.clone(), rel));
                }
            }
        }
        have
    }

    /// The planned reference sheets of `name` (its profile, up to Reference sheets per character)
    /// that have no drawn picture yet, in drawing order (PySide6 `missing_sheets`).
    pub fn missing_sheets(&self, name: &str, s: &Settings) -> Vec<Sheet> {
        self.missing_sheets_upto(name, s.reference_sheets)
    }

    /// [`References::missing_sheets`] with Reference sheets per character `cap` (1..12).
    pub fn missing_sheets_upto(&self, name: &str, cap: usize) -> Vec<Sheet> {
        let plan = sheet_plan(&self.profile_text(name), Some(cap.clamp(1, MAX_REFERENCE_SHEETS as usize)));
        let have = self.planned_drawn_sheets(name, &plan);
        plan.into_iter().filter(|sheet| !have.iter().any(|(id, _)| *id == sheet.id)).collect()
    }

    /// The planned sheets of `name` not drawn yet when it has a drawn sheet of the plan, else none (PySide6
    /// `planned_additions`).
    pub fn planned_additions(&self, name: &str, cap: usize) -> Vec<Sheet> {
        let extra = |rel: &String| self.sheet_info(rel).is_some_and(|i| i.id.starts_with(EXTRA_SHEET));
        if self.character_images(name).1.iter().all(extra) {
            return Vec::new();
        }
        self.missing_sheets_upto(name, cap)
    }

    /// What **Add additional art** draws for `name`: the planned sheets not drawn yet, else one more (PySide6
    /// `additional_sheets`); none for a character without any picture. The run never adds sheets to a character with
    /// art.
    pub fn additional_sheets(&self, name: &str, cap: usize) -> Vec<Sheet> {
        let planned = self.planned_additions(name, cap);
        if planned.is_empty() {
            self.extra_sheet(name).map(|(sheet, _)| sheet).into_iter().collect()
        } else {
            planned
        }
    }

    /// One more reference sheet of `name` (no outfit text) and its place, drawn from the character's first drawn sheet,
    /// else its first picture; None without a picture (PySide6 `extra_sheet`).
    pub fn extra_sheet(&self, name: &str) -> Option<(Sheet, usize)> {
        let pictures = self.character_pictures(name);
        let first = pictures.first()?.0.clone();
        let drawn: Vec<&String> = pictures.iter().filter(|(_, drawn)| *drawn).map(|(rel, _)| rel).collect();
        let infos: Vec<Option<&SheetInfo>> = drawn.iter().map(|rel| self.sheet_info(rel)).collect();
        let plan = sheet_plan(&self.profile_text(name), None);
        let number = (1..).find(|n| !infos.iter().flatten().any(|i| i.id == format!("{EXTRA_SHEET}{n}")))?;
        let order = infos.iter().flatten().map(|i| i.order.max(0) as usize).chain([plan.len().saturating_sub(1)]).max()? + 1;
        let parent = match infos.first() {
            Some(Some(info)) => info.id.clone(),
            Some(None) => plan.first().map(|s| s.id.clone()).unwrap_or_default(),
            None => format!("{PICTURE_PARENT}{first}"),
        };
        Some((Sheet { id: format!("{EXTRA_SHEET}{number}"), parent: Some(parent), ..Default::default() }, order))
    }

    /// The reference sheets Create reference sheet… made of `name`'s own pictures: Regenerate art replaces them like
    /// the drawn ones (PySide6 `created_sheets`).
    pub fn created_sheets(&self, name: &str) -> Vec<String> {
        let created = crate::interactive_images_art::CREATED_SHEET_NAME;
        self.character_images(name).0.into_iter().filter(|rel| self.picture_name(rel) == created).collect()
    }

    /// Whether Regenerate art has something to replace: a drawn picture or a created sheet (PySide6 `has_sheets`).
    pub fn has_sheets(&self, name: &str) -> bool {
        self.has_drawn_art(name) || !self.created_sheets(name).is_empty()
    }

    pub fn save(&self, output_dir: &Path) -> Result<()> {
        write_json_atomic(&references_path(output_dir), &self.to_json())
    }

    /// How many characters took their turn with the Expanded references ([`STYLE_TURN_KEY`]).
    pub fn style_turn(&self) -> usize {
        self.extra.get(STYLE_TURN_KEY).and_then(Value::as_u64).unwrap_or(0) as usize
    }

    pub fn profile_text(&self, name: &str) -> String {
        lookup(&self.profiles, name).map(|i| self.profiles[i].1.text.trim().to_string()).unwrap_or_default()
    }

    pub fn set_profile(&mut self, name: &str, text: &str) {
        self.set_profile_from(name, text, "auto");
    }

    /// `set_profile` with its source: `auto` (the profile prompt's reply) or `edited` (the user;
    /// auto generation never overwrites it). An empty text removes the profile.
    pub fn set_profile_from(&mut self, name: &str, text: &str, source: &str) {
        let text = text.trim().to_string();
        let updated = chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string();
        let source = if source == "edited" { "edited" } else { "auto" };
        let profile = Profile { text: text.clone(), source: source.into(), updated };
        match lookup(&self.profiles, name) {
            Some(i) if text.is_empty() => {
                self.profiles.remove(i);
            }
            Some(i) => self.profiles[i].1 = profile,
            None if !text.is_empty() => self.profiles.push((name.to_string(), profile)),
            None => {}
        }
    }

    /// `(user images, drawn images)` of a character, each in the card's order
    /// ([`References::character_pictures`]: the order you set, else the drawn ones in their sheet order).
    pub fn character_images(&self, name: &str) -> (Vec<String>, Vec<String>) {
        let (drawn, user): (Vec<(String, bool)>, Vec<(String, bool)>) =
            self.character_pictures(name).into_iter().partition(|(_, d)| *d);
        (user.into_iter().map(|(p, _)| p).collect(), drawn.into_iter().map(|(p, _)| p).collect())
    }

    /// `[(relative path, drawn)]`: every picture of `name` in the order its card shows them -- the
    /// order you set (`picture_order`), else your own images then the drawn sheets in their plan order;
    /// a picture added after you set an order comes last (PySide6 `character_pictures`).
    pub fn character_pictures(&self, name: &str) -> Vec<(String, bool)> {
        let Some(i) = lookup(&self.characters, name) else {
            return Vec::new();
        };
        let (key, paths) = (&self.characters[i].0, &self.characters[i].1);
        let (mut drawn, user): (Vec<String>, Vec<String>) = paths.iter().cloned().partition(|p| self.generated.contains(p));
        if !self.sheets.is_empty() {
            drawn.sort_by_key(|rel| self.sheet_info(rel).map(|i| i.order).unwrap_or(0));
        }
        let mut ordered: Vec<String> = user.into_iter().chain(drawn).collect();
        if let Some(stored) = lookup(&self.picture_order, key).map(|j| &self.picture_order[j].1) {
            let mut listed: Vec<String> = Vec::new();
            for p in stored {
                if paths.contains(p) && !listed.contains(p) {
                    listed.push(p.clone());
                }
            }
            ordered.retain(|p| !listed.contains(p));
            listed.extend(ordered);
            ordered = listed;
        }
        ordered.into_iter().map(|p| {
            let drawn = self.generated.contains(&p);
            (p, drawn)
        }).collect()
    }

    /// The profile entry of a character (text, source, updated).
    pub fn profile(&self, name: &str) -> Option<&Profile> {
        lookup(&self.profiles, name).map(|i| &self.profiles[i].1)
    }

    /// `add_reference_image`: copy a picture into `Interactive_Images/references/` and list it under
    /// `character` (None = an art-style reference). Only PNG / JPEG / WebP pictures are taken.
    pub fn add_reference_image(&mut self, output_dir: &Path, source: &Path, character: Option<&str>) -> Result<String> {
        if !is_reference_image(source) {
            return Err(anyhow!("{} is not a PNG, JPEG or WebP picture", source.display()));
        }
        let folder = interactive_dir(output_dir).join(REFERENCES_SUBFOLDER);
        std::fs::create_dir_all(&folder)?;
        let ext = source
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
            .filter(|e| IMAGE_EXTENSIONS.contains(&e.as_str()))
            .unwrap_or_else(|| ".png".into());
        let stem = match character {
            Some(c) => safe_stem(c),
            None => "style".into(),
        };
        let file = free_picture_name(&folder, &stem, &ext);
        std::fs::copy(source, folder.join(&file))?;
        let rel = format!("{REFERENCES_SUBFOLDER}/{file}");
        match character {
            Some(c) => match lookup(&self.characters, c) {
                Some(i) => self.characters[i].1.push(rel.clone()),
                None => self.characters.push((c.to_string(), vec![rel.clone()])),
            },
            None => self.style.push(rel.clone()),
        }
        Ok(rel)
    }

    /// `remove_reference_image`: take `rel` off every list (and delete the file when it was listed).
    pub fn remove_reference_image(&mut self, output_dir: &Path, rel: &str) -> bool {
        let changed = self.unlist_picture(rel);
        if changed && !rel.contains("..") {
            let _ = std::fs::remove_file(interactive_dir(output_dir).join(rel));
        }
        changed
    }

    /// Take `rel` off every list (its sheet entry, name and place in an order go too); the file stays.
    /// Returns whether it was listed.
    pub fn unlist_picture(&mut self, rel: &str) -> bool {
        let mut changed = false;
        for (_, paths) in self.characters.iter_mut() {
            let before = paths.len();
            paths.retain(|p| p != rel);
            changed |= paths.len() != before;
        }
        let before = self.style.len();
        self.style.retain(|p| p != rel);
        changed |= self.style.len() != before;
        self.generated.retain(|p| p != rel);
        self.sheets.retain(|(r, _)| r != rel);
        self.picture_names.retain(|(r, _)| r != rel);
        for (_, rels) in self.picture_order.iter_mut() {
            rels.retain(|p| p != rel);
        }
        self.picture_order.retain(|(_, rels)| !rels.is_empty());
        changed
    }

    /// A character added by hand (no pictures or profile yet).
    pub fn add_character(&mut self, name: &str) -> bool {
        let name = name.trim();
        if name.is_empty() || lookup(&self.characters, name).is_some() {
            return false;
        }
        self.characters.push((name.to_string(), Vec::new()));
        true
    }

    /// The name of the card shown as `name` (any case): a character, a profile or a "Not a visible thing" mark.
    fn card_name(&self, name: &str) -> Option<String> {
        let folded = fold(name);
        let mut cards = self.characters.iter().map(|(n, _)| n).chain(self.profiles.iter().map(|(n, _)| n)).chain(&self.not_visible);
        cards.find(|n| fold(n) == folded).cloned()
    }

    /// **+ Add character…**: the card of `typed`, the one that is there (its shown name, or the original name or an alias of
    /// its glossary entry) or a new one. Its name ('' when `typed` is empty).
    pub fn add_typed_character(&mut self, entries: &[GEntry], typed: &str) -> String {
        let typed = norm_space(typed);
        if let Some(name) = self.card_name(&typed) {
            return name;
        }
        let name = glossary_character(entries, &typed).unwrap_or(typed);
        self.card_name(&name).unwrap_or_else(|| {
            self.add_character(&name);
            name
        })
    }

    /// Remove a character: its pictures (files too) and its profile.
    pub fn remove_character(&mut self, output_dir: &Path, name: &str) -> bool {
        let mut changed = false;
        if let Some(i) = lookup(&self.characters, name) {
            let (_, paths) = self.characters.remove(i);
            for rel in paths {
                self.generated.retain(|p| *p != rel);
                self.sheets.retain(|(r, _)| *r != rel);
                self.picture_names.retain(|(r, _)| *r != rel);
                if !rel.contains("..") {
                    let _ = std::fs::remove_file(interactive_dir(output_dir).join(&rel));
                }
            }
            changed = true;
        }
        // its art tools go too: the order, the chosen parents, the undo / redo steps and their kept files
        let folded = fold(name);
        self.picture_order.retain(|(k, _)| fold(k) != folded);
        self.sheet_parents.retain(|(k, _)| fold(k) != folded);
        self.art_history.retain(|(k, _)| fold(k) != folded);
        self.prune_art_history(output_dir);
        if let Some(i) = lookup(&self.profiles, name) {
            self.profiles.remove(i);
            changed = true;
        }
        if self.character_priority(name) > 0 {
            self.set_character_priority(name, 0);
            changed = true;
        }
        changed |= self.set_not_visible(name, false);
        changed
    }

    /// File a picture Glossarion drew as one of `character`'s reference images.
    pub fn add_generated_image(&mut self, output_dir: &Path, character: &str, data: &[u8], ext: &str) -> Result<String> {
        let rel = write_reference_picture(output_dir, character, data, ext)?;
        match lookup(&self.characters, character) {
            Some(i) => self.characters[i].1.push(rel.clone()),
            None => self.characters.push((character.to_string(), vec![rel.clone()])),
        }
        self.generated.push(rel.clone());
        Ok(rel)
    }
}

/// Write a picture of `character` into `references/` under a free name (not listed yet); its relative path.
fn write_reference_picture(output_dir: &Path, character: &str, data: &[u8], ext: &str) -> Result<String> {
    let folder = interactive_dir(output_dir).join(REFERENCES_SUBFOLDER);
    std::fs::create_dir_all(&folder)?;
    let ext = format!(".{}", ext.trim_start_matches('.').to_lowercase());
    let file = free_picture_name(&folder, &safe_stem(character), &ext);
    std::fs::write(folder.join(&file), data)?;
    Ok(format!("{REFERENCES_SUBFOLDER}/{file}"))
}

/// `<stem>_<k><ext>`: the first k whose file is neither in `folder` nor kept in its art history
/// (`history/<stem>/`; a name kept for undo is never used again).
fn free_picture_name(folder: &Path, stem: &str, ext: &str) -> String {
    let kept = folder.join(crate::interactive_images_art::HISTORY_SUBFOLDER).join(stem);
    let mut k = 1;
    while folder.join(format!("{stem}_{k}{ext}")).exists() || kept.join(format!("{stem}_{k}{ext}")).exists() {
        k += 1;
    }
    format!("{stem}_{k}{ext}")
}

pub(crate) fn safe_stem(text: &str) -> String {
    let mut out = String::new();
    let mut gap = false;
    for c in text.trim().to_lowercase().chars() {
        if c.is_alphanumeric() || c == '_' || c == '-' {
            if gap {
                out.push('_');
                gap = false;
            }
            out.push(c);
        } else {
            gap = true;
        }
    }
    if gap {
        out.push('_');
    }
    let stem: String = out.trim_matches('_').chars().take(40).collect();
    if stem.is_empty() {
        "ref".into()
    } else {
        stem
    }
}

/// `[(name, relative path)]` for one picture: the first image of each scene character, then each
/// one's second image, and so on up to `max_refs`; without any character picture the slots take the
/// style references. A character's picture shows the art style already, and a style picture beside it
/// could give the scene one of its own characters twice or not at all.
///
/// A character's images are in its card's order ([`References::character_pictures`]: the order you
/// set, else the user's own then the reference sheets Glossarion drew in their plan order), with at
/// most `sheets_sent` of the drawn sheets (None = all; the first ones in that order). When a character
/// has more than one drawn sheet, each sheet's name is "<name> (<sheet>)" for its reference line; a
/// picture you named is "<name> (<your name>)" (PySide6 `select_references`).
pub fn select_references(
    refs: &References,
    scene: &[String],
    max_refs: usize,
    sheets_sent: Option<usize>,
) -> Vec<(Option<String>, String)> {
    select_references_with(refs, scene, max_refs, sheets_sent, &[])
}

/// [`select_references`] with the `extra` pictures (`(name, path)`: the gallery pictures of objects,
/// [`gallery_picture`]) in the slots left after the characters' pictures, before the art-style fill
/// (an object's gallery picture is no character picture: the art style stays beside it).
pub fn select_references_with(
    refs: &References,
    scene: &[String],
    max_refs: usize,
    sheets_sent: Option<usize>,
    extra: &[(String, String)],
) -> Vec<(Option<String>, String)> {
    let mut lists: Vec<Vec<(String, String)>> = Vec::new();
    for name in scene {
        let Some(i) = lookup(&refs.characters, name) else {
            continue;
        };
        // the card's order (the order you set, else your own images then the sheets), with at most
        // `sheets_sent` of the drawn sheets (the first ones in that order)
        let pictures = refs.character_pictures(&refs.characters[i].0);
        let labelled = pictures.iter().filter(|(_, drawn)| *drawn).count() > 1;
        let mut entries: Vec<(String, String)> = Vec::new();
        let mut sent = 0;
        for (rel, drawn) in pictures {
            if drawn {
                if sheets_sent.is_some_and(|cap| sent >= cap) {
                    continue;
                }
                sent += 1;
            }
            // a picture you named is "<name> (<your name>)"
            let mut label = refs.picture_name(&rel).to_string();
            if label.is_empty() && drawn && labelled {
                label = refs.sheet_info(&rel).map(|i| i.label.clone()).unwrap_or_default();
            }
            entries.push((if label.is_empty() { name.clone() } else { format!("{name} ({label})") }, rel));
        }
        if !entries.is_empty() {
            lists.push(entries);
        }
    }
    let mut picked: Vec<(Option<String>, String)> = Vec::new();
    let mut depth = 0;
    while picked.len() < max_refs && lists.iter().any(|p| depth < p.len()) {
        for p in &lists {
            if depth < p.len() && picked.len() < max_refs {
                picked.push((Some(p[depth].0.clone()), p[depth].1.clone()));
            }
        }
        depth += 1;
    }
    let styles: &[String] = if picked.is_empty() { &refs.style } else { &[] };
    for (name, path) in extra {
        if picked.len() >= max_refs {
            break;
        }
        if !picked.iter().any(|(_, rel)| rel == path) {
            picked.push((Some(name.clone()), path.clone()));
        }
    }
    for p in styles {
        if picked.len() >= max_refs {
            break;
        }
        picked.push((None, p.clone()));
    }
    picked
}

/// One drawing level: `(ready, rest)` of the `pending` sheets (indexes into `plan`): a sheet is ready
/// when it is the first one or the sheet it is drawn from is on hand (`files`: sheet id -> picture).
pub fn ready_sheets(plan: &[Sheet], pending: &[usize], files: &[(String, String)]) -> (Vec<usize>, Vec<usize>) {
    pending.iter().partition(|i| match &plan[**i].parent {
        None => true,
        Some(parent) => files.iter().any(|(id, _)| id == parent),
    })
}

/// The images attached to the request of one reference sheet of `name`: the first sheet gets
/// [`own_art_references`] (the book's art-style images, else the Art style reference picture, then
/// the other characters' own images); every other sheet gets only the sheet it is drawn from
/// (`files`: sheet id -> its picture), named "<name> (<that sheet>)".
pub fn sheet_references(
    refs: &References,
    name: &str,
    plan: &[Sheet],
    sheet: &Sheet,
    files: &[(String, String)],
    max_refs: usize,
    style_reference: Option<&str>,
) -> Vec<(Option<String>, String)> {
    sheet_references_from(refs, name, plan, sheet.parent.as_deref(), files, max_refs, style_reference)
}

/// [`sheet_references`] of a sheet drawn from `parent` (a sheet id: the plan's parent, or the one
/// chosen with Regenerate sheet from…; None = the first sheet, drawn from the art style). The parent
/// is named as you named its picture, else by its outfit.
pub fn sheet_references_from(
    refs: &References,
    name: &str,
    plan: &[Sheet],
    parent: Option<&str>,
    files: &[(String, String)],
    max_refs: usize,
    style_reference: Option<&str>,
) -> Vec<(Option<String>, String)> {
    let Some(parent) = parent else {
        return own_art_references(refs, name, max_refs, style_reference);
    };
    let Some(rel) = files.iter().find(|(id, _)| id == parent).map(|(_, r)| r.clone()) else {
        return Vec::new();
    };
    let mut label = refs.picture_name(&rel).to_string();
    if label.is_empty() {
        label = plan
            .iter()
            .find(|s| s.id == parent)
            .map(|s| s.label.clone())
            .or_else(|| refs.sheet_info(&rel).map(|i| i.label.clone()))
            .unwrap_or_default();
    }
    let shown = if label.is_empty() { name.to_string() } else { format!("{name} ({label})") };
    vec![(Some(shown), rel)]
}

/// `[(name, relative path)]` attached to the reference-art request of `name`: the art-style images
/// first, then the user's own images of the other characters, up to `max_refs`. Pictures
/// Glossarion drew are never attached.
///
/// `style_reference` is the Art style reference setting's picture (an absolute path): it is the
/// art-style image when the book has none of its own, and takes one of the `max_refs` slots.
pub fn own_art_references(
    refs: &References,
    name: &str,
    max_refs: usize,
    style_reference: Option<&str>,
) -> Vec<(Option<String>, String)> {
    let own = lookup(&refs.characters, name).map(|i| refs.characters[i].0.clone());
    let mut styles = refs.style.clone();
    if styles.is_empty() {
        if let Some(path) = style_reference {
            styles.push(path.to_string());
        }
    }
    let mut picked: Vec<(Option<String>, String)> = styles.into_iter().take(max_refs).map(|p| (None, p)).collect();
    let lists: Vec<(String, Vec<String>)> = refs
        .characters
        .iter()
        .filter(|(other, _)| Some(other) != own.as_ref())
        .map(|(other, _)| (other.clone(), refs.character_images(other).0))
        .filter(|(_, user)| !user.is_empty())
        .collect();
    let mut depth = 0;
    while picked.len() < max_refs && lists.iter().any(|(_, p)| depth < p.len()) {
        for (n, p) in &lists {
            if depth < p.len() && picked.len() < max_refs {
                picked.push((Some(n.clone()), p[depth].clone()));
            }
        }
        depth += 1;
    }
    picked
}

// ---------------------------------------------------------------------------------------------
// Art style reference (PySide6 `STYLE_REFERENCE_*`, `book_images`, `style_reference_file`)
// ---------------------------------------------------------------------------------------------

pub const STYLE_REFERENCE_KEY: &str = "interactive_images_style_reference";
pub const STYLE_REFERENCE_PATH_KEY: &str = "interactive_images_style_reference_path";
pub const STYLE_REFERENCE_NONE: &str = "none";
pub const STYLE_REFERENCE_CUSTOM: &str = "custom";
pub const STYLE_REFERENCE_BOOK: &str = "book";
/// "Generated image": one of the pictures Interactive Images made for the book (per book, `style_generated`).
pub const STYLE_REFERENCE_GENERATED: &str = "generated";
/// The Expanded references that take turns ([`STYLE_REFERENCE_EXPANDED_KEY`]; listed once there is one).
pub const STYLE_REFERENCE_EXPANDED: &str = "expanded";
/// The gallery: `[{"path", "on" (in the rotation), "kind"}]`, the newest last.
pub const STYLE_REFERENCE_EXPANDED_KEY: &str = "interactive_images_style_reference_expanded";
/// The one picture of the versions without the gallery; written with every change of it.
pub const STYLE_REFERENCE_EXPANDED_PATH_KEY: &str = "interactive_images_style_reference_expanded_path";
/// The Generated image thumbnail's text when the book has none.
pub const STYLE_GENERATED_NONE: &str = "This book has no generated images";
pub const STYLE_REFERENCE_DEFAULT: &str = "halgakos_human";
/// `(stored value, label)`: the dropdown of every app.
pub const STYLE_REFERENCE_OPTIONS: [(&str, &str); 8] = [
    (STYLE_REFERENCE_NONE, "None"),
    ("halgakos_human", "Halgakos (human)"),
    ("halgakos_features", "Halgakos (full features)"),
    ("lilith", "Lilith"),
    (STYLE_REFERENCE_BOOK, "Book's own image"),
    (STYLE_REFERENCE_GENERATED, "Generated image"),
    (STYLE_REFERENCE_CUSTOM, "Your own image"),
    (STYLE_REFERENCE_EXPANDED, "Expanded reference"),
];

pub const EXPANDED_KIND_EXPANDED: &str = "expanded";
pub const EXPANDED_KIND_SHEET: &str = "sheet";
pub const EXPANDED_KIND_OWN: &str = "own";
/// `(stored kind, its label on a gallery tile)`.
pub const EXPANDED_KINDS: [(&str, &str); 3] =
    [(EXPANDED_KIND_EXPANDED, "Expanded"), (EXPANDED_KIND_SHEET, "Reference sheet"), (EXPANDED_KIND_OWN, "Your picture")];
/// `references.json` key: how many characters took their turn with the Expanded references so far.
pub const STYLE_TURN_KEY: &str = "style_turn";

/// One picture of the Expanded references gallery.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpandedReference {
    pub path: String,
    /// "Use in rotation".
    pub on: bool,
    /// One of [`EXPANDED_KINDS`].
    pub kind: &'static str,
}

impl ExpandedReference {
    pub fn new(path: &str, on: bool, kind: &str) -> Self {
        let kind = EXPANDED_KINDS.iter().map(|k| k.0).find(|k| *k == kind).unwrap_or(EXPANDED_KIND_EXPANDED);
        Self { path: path.trim().to_string(), on, kind }
    }

    /// Whether this is the picture at `path` (however the path is written).
    pub fn is(&self, path: &str) -> bool {
        let key = |p: &str| {
            let key = style_reference_crop_key(Path::new(p.trim()));
            if cfg!(windows) { key.to_lowercase() } else { key }
        };
        key(&self.path) == key(path)
    }
}

/// `expanded_references`: the gallery stored in the settings (rows that are no picture and repeated paths are left
/// out). Without one, the single picture of an earlier version.
pub fn expanded_references(cfg: &Map<String, Value>) -> Vec<ExpandedReference> {
    let mut list: Vec<ExpandedReference> = Vec::new();
    for row in cfg.get(STYLE_REFERENCE_EXPANDED_KEY).and_then(Value::as_array).into_iter().flatten() {
        let path = row.get("path").and_then(Value::as_str).unwrap_or("").trim();
        if !path.is_empty() && !list.iter().any(|e| e.is(path)) {
            let kind = row.get("kind").and_then(Value::as_str).unwrap_or("");
            list.push(ExpandedReference::new(path, row.get("on").map(py_bool).unwrap_or(true), kind));
        }
    }
    let old = cfg.get(STYLE_REFERENCE_EXPANDED_PATH_KEY).and_then(Value::as_str).unwrap_or("").trim();
    if list.is_empty() && !old.is_empty() {
        list.push(ExpandedReference::new(old, true, EXPANDED_KIND_EXPANDED));
    }
    list
}

/// The settings that store `list` (the earlier versions' picture is the first one in the rotation, else the first).
pub fn expanded_settings(list: &[ExpandedReference]) -> Map<String, Value> {
    let first = list.iter().rfind(|e| e.on).or(list.last()).map(|e| e.path.as_str()).unwrap_or("");
    let rows: Vec<Value> = list.iter().map(|e| json!({"path": e.path, "on": e.on, "kind": e.kind})).collect();
    let mut updates = Map::new();
    updates.insert(STYLE_REFERENCE_EXPANDED_KEY.into(), Value::Array(rows));
    updates.insert(STYLE_REFERENCE_EXPANDED_PATH_KEY.into(), json!(first));
    updates
}

/// Change the stored gallery (a finished job and an edit in the gallery one after the other); `choose`: Expanded
/// reference becomes the art style too. An emptied gallery cannot stay the art style: back to the default.
pub fn update_expanded_references(
    cfg: &ConfigStore,
    choose: bool,
    change: impl FnOnce(&mut Vec<ExpandedReference>),
) -> Result<Vec<ExpandedReference>> {
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let stored = cfg.get_all()?;
    let mut list = expanded_references(&stored);
    change(&mut list);
    let mut updates = expanded_settings(&list);
    if choose {
        updates.insert(STYLE_REFERENCE_KEY.into(), json!(STYLE_REFERENCE_EXPANDED));
    } else if list.is_empty() && Settings::from_map(&stored).style_reference == STYLE_REFERENCE_EXPANDED {
        updates.insert(STYLE_REFERENCE_KEY.into(), json!(STYLE_REFERENCE_DEFAULT));
    }
    cfg.patch(&updates)?;
    Ok(list)
}

/// 📁 Add pictures…: your own pictures join the gallery and the rotation; one that is listed keeps its place and is
/// ticked.
pub fn add_own_pictures(cfg: &ConfigStore, paths: &[&str]) -> Result<Vec<ExpandedReference>> {
    update_expanded_references(cfg, false, |list| {
        for path in paths {
            match list.iter_mut().find(|e| e.is(path)) {
                Some(listed) => listed.on = true,
                None => list.push(ExpandedReference::new(path, true, EXPANDED_KIND_OWN)),
            }
        }
    })
}

/// The picture Expand Art style reference drew joins the gallery and the rotation, and the art style is Expanded
/// reference (nothing is replaced).
pub fn add_expanded_picture(cfg: &ConfigStore, path: &str) -> Result<()> {
    update_expanded_references(cfg, true, |list| {
        list.retain(|e| !e.is(path));
        list.push(ExpandedReference::new(path, true, EXPANDED_KIND_EXPANDED));
    })
    .map(|_| ())
}

/// The sheet Create Reference sheet drew joins the gallery, out of the rotation (it shows one character only) unless it
/// is the only picture; the art style choice stays.
pub fn add_reference_sheet(cfg: &ConfigStore, path: &str) -> Result<()> {
    update_expanded_references(cfg, false, |list| {
        list.retain(|e| !e.is(path));
        let on = list.is_empty();
        list.push(ExpandedReference::new(path, on, EXPANDED_KIND_SHEET));
    })
    .map(|_| ())
}

/// The pictures whose turn it can be: the ticked ones that exist, else the newest one that exists.
fn expanded_pictures(list: &[ExpandedReference]) -> Vec<PathBuf> {
    let there: Vec<&ExpandedReference> = list.iter().filter(|e| is_reference_image(Path::new(&e.path))).collect();
    let ticked: Vec<PathBuf> = there.iter().filter(|e| e.on).map(|e| PathBuf::from(&e.path)).collect();
    if ticked.is_empty() { there.last().map(|e| PathBuf::from(&e.path)).into_iter().collect() } else { ticked }
}

/// `style_reference_options`: the dropdown's rows, Expanded reference only once there is one (or while it is chosen).
pub fn style_reference_options(s: &Settings) -> Vec<(&'static str, &'static str)> {
    STYLE_REFERENCE_OPTIONS
        .into_iter()
        .filter(|(value, _)| *value != STYLE_REFERENCE_EXPANDED || !s.style_reference_expanded.is_empty() || s.style_reference == *value)
        .collect()
}

pub const STYLE_REFERENCE_HINT: &str = "Attached as the art style to every character reference-sheet request, so the drawn characters follow its look. A book's own art-style images (below) take its place; it counts against the image model's reference limit.";
/// The output folder's subfolder where extraction saves the source book's pictures.
pub const BOOK_IMAGES_SUBFOLDER: &str = "images";
/// Where the source EPUB's pictures are copied when the output folder has none (inside Interactive_Images).
pub const BOOK_IMAGES_CACHE: &str = "book_images";
const IMAGE_EXTENSIONS: [&str; 4] = [".png", ".jpg", ".jpeg", ".webp"];

/// The built-in pictures (PySide6 `src/art_style_refs`), shipped inside the engine.
const STYLE_REFERENCE_BUILTINS: [(&str, &str, &[u8]); 3] = [
    ("halgakos_human", "halgakos_human.jpg", include_bytes!("../assets/art_style_refs/halgakos_human.jpg")),
    ("halgakos_features", "halgakos_features.jpg", include_bytes!("../assets/art_style_refs/halgakos_features.jpg")),
    ("lilith", "lilith.jpg", include_bytes!("../assets/art_style_refs/lilith.jpg")),
];

/// `coerce_style_reference`: a stored value (a dropdown label also works); unknown = the default.
pub fn coerce_style_reference(value: &str) -> String {
    let text = value.trim();
    for (stored, label) in STYLE_REFERENCE_OPTIONS {
        if text == stored || text.to_lowercase() == label.to_lowercase() {
            return stored.to_string();
        }
    }
    STYLE_REFERENCE_DEFAULT.to_string()
}

pub fn style_reference_label(value: &str) -> &'static str {
    let v = coerce_style_reference(value);
    STYLE_REFERENCE_OPTIONS.iter().find(|(s, _)| *s == v).map(|(_, l)| *l).unwrap_or("None")
}

/// The bytes of a built-in picture (None for None / Book's own image / Your own image).
pub fn builtin_style_reference(value: &str) -> Option<(&'static str, &'static [u8])> {
    let v = coerce_style_reference(value);
    STYLE_REFERENCE_BUILTINS.iter().find(|(s, _, _)| *s == v).map(|(_, f, b)| (*f, *b))
}

fn builtin_style_folder() -> PathBuf {
    std::env::temp_dir().join("glossarion_art_style_refs")
}

/// `builtin_style_reference_path`: the built-in picture as a file (written once into the system
/// temp folder: request code attaches pictures by path).
pub fn builtin_style_reference_path(value: &str) -> Option<PathBuf> {
    let (file, bytes) = builtin_style_reference(value)?;
    let folder = builtin_style_folder();
    let path = folder.join(file);
    let current = std::fs::metadata(&path).map(|m| m.len() == bytes.len() as u64).unwrap_or(false);
    if !current {
        std::fs::create_dir_all(&folder).ok()?;
        write_bytes_atomic(&path, bytes).ok()?;
    }
    Some(path)
}

fn has_image_extension(name: &str) -> bool {
    let lower = name.to_lowercase();
    IMAGE_EXTENSIONS.iter().any(|e| lower.ends_with(e))
}

/// `is_reference_image`: a PNG / JPEG / WebP file (by extension and by its first bytes).
pub fn is_reference_image(path: &Path) -> bool {
    if !has_image_extension(&path.to_string_lossy()) {
        return false;
    }
    let mut head = [0u8; 16];
    let Ok(mut f) = std::fs::File::open(path) else { return false };
    use std::io::Read;
    let n = f.read(&mut head).unwrap_or(0);
    sniff_ext(&head[..n]).is_ok()
}

fn book_image_sort_key(path: &Path) -> (u8, String) {
    let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    (if name.contains("cover") { 0 } else { 1 }, name)
}

fn listed_book_images(folder: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(folder) else { return Vec::new() };
    let mut paths: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            has_image_extension(&name) && !generated_image_re().is_match(&name) && p.is_file()
        })
        .collect();
    paths.sort_by_key(|p| book_image_sort_key(p));
    paths
}

fn is_interactive_member(name: &str) -> bool {
    let parts: Vec<&str> = name.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if parts.len() > 1 && parts[..parts.len() - 1].iter().any(|p| p.eq_ignore_ascii_case(INTERACTIVE_FOLDER)) {
        return true;
    }
    parts.last().is_some_and(|n| generated_image_re().is_match(n))
}

/// `book_images`: the pictures of the book's own source file (PNG / JPEG / WebP, the cover first):
/// the ones extraction saved in the output folder's `images` folder, else the source EPUB's
/// pictures copied into `Interactive_Images/book_images`. Glossarion's own pictures never count.
pub fn book_images(output_dir: &Path, source_epub: Option<&Path>) -> Vec<PathBuf> {
    let found = listed_book_images(&output_dir.join(BOOK_IMAGES_SUBFOLDER));
    if !found.is_empty() {
        return found;
    }
    let cache = interactive_dir(output_dir).join(BOOK_IMAGES_CACHE);
    let found = listed_book_images(&cache);
    if !found.is_empty() {
        return found;
    }
    let Some(source) = source_epub.filter(|p| p.is_file()) else { return Vec::new() };
    let copy = || -> Result<()> {
        let mut zip = zip::ZipArchive::new(std::fs::File::open(source)?)?;
        let members: Vec<String> = zip
            .file_names()
            .filter_map(|n| n.ok().map(|c| c.into_owned()))
            .filter(|n| has_image_extension(n) && !is_interactive_member(n))
            .collect();
        // zip order (Python's namelist order): file_names() is unordered, so sort by index
        let mut indexed: Vec<(usize, String)> =
            members.into_iter().filter_map(|n| zip.index_for_name(&n).map(|i| (i, n))).collect();
        indexed.sort();
        if indexed.is_empty() {
            return Ok(());
        }
        std::fs::create_dir_all(&cache)?;
        let mut used: HashSet<String> = HashSet::new();
        for (index, member) in indexed {
            let base = member.rsplit('/').next().filter(|b| !b.is_empty()).unwrap_or("image").to_string();
            let (stem, ext) = match base.rfind('.') {
                Some(i) if i > 0 => (base[..i].to_string(), base[i..].to_string()),
                _ => (base.clone(), String::new()),
            };
            let mut name = base.clone();
            let mut k = 1;
            while used.contains(&name.to_lowercase()) {
                k += 1;
                name = format!("{stem}_{k}{ext}");
            }
            used.insert(name.to_lowercase());
            let mut entry = zip.by_index(index)?;
            let mut out = std::fs::File::create(cache.join(&name))?;
            std::io::copy(&mut entry, &mut out)?;
        }
        Ok(())
    };
    if copy().is_err() {
        return Vec::new();
    }
    listed_book_images(&cache)
}

/// `book_style_image`: the picture "Book's own image" uses: the one picked (`style_book`) while it
/// exists, else the book's first picture (its cover when it has one).
pub fn book_style_image(output_dir: &Path, refs: &References, source_epub: Option<&Path>) -> Option<PathBuf> {
    if let Some(rel) = &refs.style_book {
        let path = output_dir.join(rel);
        if path.is_file() {
            return Some(path);
        }
    }
    book_images(output_dir, source_epub).into_iter().next()
}

/// `set_book_style_image`: remember `path` (one of [`book_images`]) as the book's art style picture.
pub fn set_book_style_image(output_dir: &Path, refs: &mut References, path: &Path) {
    let rel = path.strip_prefix(output_dir).unwrap_or(path);
    refs.style_book = Some(rel.to_string_lossy().replace('\\', "/"));
}

/// The pictures "Generated image" can use: the ones Replace art › From generated images… lists (the chapter pictures,
/// then the drawn sheets; still images only), as files.
pub fn generated_style_images(output_dir: &Path, refs: &References) -> Vec<PathBuf> {
    let folder = interactive_dir(output_dir);
    crate::interactive_images_art::generated_pictures(output_dir, refs).into_iter().map(|i| folder.join(i.file)).collect()
}

/// The picture "Generated image" uses: the one picked (`style_generated`) while it exists, else the book's first
/// generated picture; None when the book has none.
pub fn generated_style_image(output_dir: &Path, refs: &References) -> Option<PathBuf> {
    if let Some(rel) = &refs.style_generated {
        let path = output_dir.join(rel);
        if !rel.contains("..") && path.is_file() {
            return Some(path);
        }
    }
    generated_style_images(output_dir, refs).into_iter().next()
}

/// A generated picture's `style_generated` value: its path relative to the output folder, with forward slashes.
pub fn style_generated_rel(output_dir: &Path, path: &Path) -> String {
    path.strip_prefix(output_dir).unwrap_or(path).to_string_lossy().replace('\\', "/")
}

/// The crops of the Art style reference pictures: [`style_reference_crop_key`] -> `{"box": [l, t, r, b], "bytes": n}`.
pub const STYLE_REFERENCE_CROPS_KEY: &str = "interactive_images_style_reference_crops";
const MAX_STYLE_REFERENCE_CROPS: usize = 100;

/// `(left, top, right, bottom)` as fractions of the upright picture.
pub type CropBox = [f64; 4];

/// The name a crop of `path` is stored under: a built-in picture's file name, else the absolute path with forward
/// slashes.
pub fn style_reference_crop_key(path: &Path) -> String {
    let full = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    if full.parent() == Some(builtin_style_folder().as_path()) {
        return format!("builtin:{}", full.file_name().unwrap_or_default().to_string_lossy());
    }
    full.to_string_lossy().replace('\\', "/")
}

/// A crop box, or None when it is no crop (the whole picture, or not a usable box).
pub fn coerce_crop_box(value: &Value) -> Option<CropBox> {
    let numbers: Vec<f64> = value.as_array()?.iter().map(|v| v.as_f64().map(|f| f.clamp(0.0, 1.0))).collect::<Option<_>>()?;
    let [left, top, right, bottom] = <[f64; 4]>::try_from(numbers).ok()?;
    if !(right - left > 0.005 && bottom - top > 0.005) {
        return None;
    }
    if left <= 0.001 && top <= 0.001 && right >= 0.999 && bottom >= 0.999 {
        return None;
    }
    Some([left, top, right, bottom].map(|v| (v * 1e5).round() / 1e5))
}

/// The crop stored for the picture `path`; a replaced file (another size on disk) has none.
pub fn style_reference_crop(crops: &Map<String, Value>, path: &Path) -> Option<CropBox> {
    let entry = crops.get(&style_reference_crop_key(path))?;
    if entry.get("bytes").and_then(Value::as_u64)? != std::fs::metadata(path).ok()?.len() {
        return None;
    }
    coerce_crop_box(entry.get("box")?)
}

/// `crops` with `crop` stored for `path` (None or the whole picture: its crop is removed). Over the limit the crops of
/// files that are gone or were replaced go first.
pub fn with_style_reference_crop(crops: &Map<String, Value>, path: &Path, crop: Option<&Value>) -> Result<Map<String, Value>> {
    let mut crops = crops.clone();
    let key = style_reference_crop_key(path);
    crops.remove(&key);
    if let Some(found) = crop.and_then(coerce_crop_box) {
        let bytes = std::fs::metadata(path)?.len();
        let over = (crops.len() + 1).saturating_sub(MAX_STYLE_REFERENCE_CROPS);
        if over > 0 {
            let live = |k: &str| k.starts_with("builtin:") || style_reference_crop(&crops, Path::new(k)).is_some();
            let mut old: Vec<(bool, String)> = crops.keys().map(|k| (live(k), k.clone())).collect();
            old.sort();
            for (_, k) in old.into_iter().take(over) {
                crops.remove(&k);
            }
        }
        crops.insert(key, json!({"box": found, "bytes": bytes}));
    }
    Ok(crops)
}

/// The width and height of a picture as it shows (its EXIF orientation applied), from its header.
pub fn picture_dimensions(path: &Path) -> Option<(u32, u32)> {
    use image::{metadata::Orientation as O, ImageDecoder};
    let mut decoder = image::ImageReader::open(path).ok()?.with_guessed_format().ok()?.into_decoder().ok()?;
    let (width, height) = decoder.dimensions();
    let turned = matches!(decoder.orientation(), Ok(O::Rotate90 | O::Rotate270 | O::Rotate90FlipH | O::Rotate270FlipH));
    Some(if turned { (height, width) } else { (width, height) })
}

/// The picture at `path`, upright (its EXIF orientation applied).
pub fn open_upright(path: &Path) -> Result<image::DynamicImage> {
    use image::ImageDecoder;
    let mut decoder = image::ImageReader::open(path)?.with_guessed_format()?.into_decoder()?;
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut picture = image::DynamicImage::from_decoder(decoder)?;
    picture.apply_orientation(orientation);
    Ok(picture)
}

/// `path` cut to `crop`, upright.
pub fn crop_picture(path: &Path, crop: CropBox) -> Result<image::DynamicImage> {
    let picture = open_upright(path)?;
    let (width, height) = (picture.width(), picture.height());
    let at = |fraction: f64, size: u32| (fraction * f64::from(size)).round() as u32;
    let (left, top) = (at(crop[0], width).min(width - 1), at(crop[1], height).min(height - 1));
    let (right, bottom) = (at(crop[2], width).max(left + 1), at(crop[3], height).max(top + 1));
    Ok(picture.crop_imm(left, top, right - left, bottom - top))
}

/// The picture `path` cut to `crop` as a PNG in the temporary folder (the picture itself is never changed).
fn cropped_copy(path: &Path, crop: CropBox) -> Result<PathBuf> {
    let digest = Sha256::digest(format!("{}|{}|{crop:?}", path.display(), file_stamp(path)).as_bytes());
    let folder = std::env::temp_dir().join("glossarion_style_crops");
    let target = folder.join(format!("{}.png", &format!("{digest:x}")[..32]));
    if !target.is_file() {
        std::fs::create_dir_all(&folder)?;
        write_bytes_atomic(&target, &encode_picture(&crop_picture(path, crop)?, image::ImageFormat::Png)?)?;
    }
    Ok(target)
}

/// The file to send for the art style picture `path` cropped to `crop` ([`cropped_copy`]); `path` itself when it cannot
/// be made.
pub fn cropped_style_reference(path: &Path, crop: CropBox) -> PathBuf {
    cropped_copy(path, crop).unwrap_or_else(|e| {
        tracing::warn!("Interactive Images: the art style crop could not be made, the whole picture is used: {e}");
        path.to_path_buf()
    })
}

/// `<file size>-<change time>` of a file ('' when it cannot be read): one state of it.
pub fn file_stamp(path: &Path) -> String {
    let Ok(meta) = std::fs::metadata(path) else { return String::new() };
    let changed = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{}-{changed}", meta.len())
}

fn encode_picture(picture: &image::DynamicImage, format: image::ImageFormat) -> Result<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    picture.write_to(&mut out, format)?;
    Ok(out.into_inner())
}

/// A copy of the picture `path` at most `edge` pixels on its long side (JPEG, PNG with transparency), kept in the
/// temporary folder by path, size and change time; None when the picture is that small already or cannot be read.
pub fn picture_thumbnail(path: &Path, edge: u32) -> Option<PathBuf> {
    let digest = Sha256::digest(format!("{}|{}|{edge}", path.display(), file_stamp(path)).as_bytes());
    let folder = std::env::temp_dir().join(THUMBNAILS_FOLDER);
    let stem = format!("{digest:x}")[..32].to_string();
    let named = |ext: &str| folder.join(format!("{stem}.{ext}"));
    if let Some(done) = [named("jpg"), named("png")].into_iter().find(|p| p.is_file()) {
        return Some(done);
    }
    let (width, height) = picture_dimensions(path)?; // by its content: a JPEG may be named .png
    if width.max(height) <= edge {
        return None;
    }
    let small = open_upright(path).ok()?.thumbnail(edge, edge);
    let (target, data) = if small.color().has_alpha() && small.to_rgba8().pixels().any(|p| p[3] < 255) {
        (named("png"), encode_picture(&small, image::ImageFormat::Png).ok()?)
    } else {
        let rgb = small.to_rgb8();
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 86).encode_image(&rgb).ok()?;
        (named("jpg"), out)
    };
    std::fs::create_dir_all(&folder).ok()?;
    // two requests for one picture at once each write their own part file
    let part = folder.join(format!("{stem}.{}.part", uuid::Uuid::new_v4().simple()));
    std::fs::write(&part, data).ok()?;
    if std::fs::rename(&part, &target).is_err() {
        let _ = std::fs::remove_file(&part);
    }
    target.is_file().then_some(target)
}

const THUMBNAILS_FOLDER: &str = "glossarion_picture_thumbnails";

/// Removes the thumbnails not made again for 30 days (once per start).
pub fn prune_thumbnails() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let old = std::time::Duration::from_secs(30 * 24 * 3600);
        for entry in std::fs::read_dir(std::env::temp_dir().join(THUMBNAILS_FOLDER)).into_iter().flatten().flatten() {
            let age = entry.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
            if age.is_some_and(|a| a > old) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    });
}

/// `style_reference_file`: the Art style reference picture to attach (its cropped copy when it has a crop), or None
/// (None chosen, or the file is missing / not an image: a moved own image is skipped, never an error).
pub fn style_reference_file(
    s: &Settings,
    output_dir: Option<&Path>,
    refs: &References,
    source_epub: Option<&Path>,
) -> Option<PathBuf> {
    style_reference_original(s, output_dir, refs, source_epub).map(|path| style_reference_to_send(s, path))
}

/// The file sent for the art style picture `path`: its cropped copy when it has a crop.
fn style_reference_to_send(s: &Settings, path: PathBuf) -> PathBuf {
    match style_reference_crop(&s.style_reference_crops, &path) {
        Some(crop) => cropped_style_reference(&path, crop),
        None => path,
    }
}

/// The Art style reference picture itself, without its crop.
pub fn style_reference_original(
    s: &Settings,
    output_dir: Option<&Path>,
    refs: &References,
    source_epub: Option<&Path>,
) -> Option<PathBuf> {
    let path = match s.style_reference.as_str() {
        STYLE_REFERENCE_CUSTOM => {
            let own = s.style_reference_path.trim();
            (!own.is_empty()).then(|| PathBuf::from(own))
        }
        // the first of those that take turns
        // where one is needed: the newest in rotation
        STYLE_REFERENCE_EXPANDED => expanded_pictures(&s.style_reference_expanded).pop(),
        STYLE_REFERENCE_BOOK => output_dir.and_then(|o| book_style_image(o, refs, source_epub)),
        STYLE_REFERENCE_GENERATED => output_dir.and_then(|o| generated_style_image(o, refs)),
        other => builtin_style_reference_path(other),
    }?;
    (path.is_file() && is_reference_image(&path)).then_some(path)
}

// ---------------------------------------------------------------------------------------------
// Progress (`Interactive_Images/interactive_images_progress.json`)
// ---------------------------------------------------------------------------------------------

pub(crate) fn write_json_atomic(path: &Path, value: &Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(value)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn write_text_atomic(path: &Path, text: &str) -> Result<()> {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn read_progress(output_dir: &Path) -> Value {
    let data = std::fs::read_to_string(progress_path(output_dir))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .filter(|v| v.is_object());
    let mut data = data.unwrap_or_else(|| json!({ "version": 1, "profile": "", "stylesheet": {}, "chapters": {} }));
    if !data.get("chapters").map(|c| c.is_object()).unwrap_or(false) {
        data["chapters"] = json!({});
    }
    data
}

/// Whether a chapter needs a build: not built, stale (its text changed, or its pictures are gone),
/// failed, partial, rejected or pending. A stored skip is final, except the two whose reason can
/// stop being true (Skip chapters with no glossary, Auto with nothing to draw).
pub fn needs_build(entry: Option<&Value>, current_html: &str) -> bool {
    let Some(e) = entry.and_then(|v| v.as_object()) else {
        return true;
    };
    let status = match e.get("status") {
        Some(v) if truthy(v) => py_str(v),
        _ => "pending".into(),
    };
    let hash = e.get("source_hash").and_then(|v| v.as_str()).unwrap_or("");
    if matches!(status.as_str(), "completed" | "css_only" | "partial" | "qa_failed") && !hash.is_empty() {
        if visible_text_hash(current_html) != hash {
            return true;
        }
        let built = e
            .get("images")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().any(|i| i.get("status").and_then(|s| s.as_str()) == Some("completed")))
            .unwrap_or(false)
            || e.get("classes").map(truthy).unwrap_or(false);
        if built && !has_injections(current_html) {
            return true;
        }
    }
    match status.as_str() {
        "completed" | "css_only" => false,
        "skipped" => {
            let error = e.get("error").and_then(|v| v.as_str()).unwrap_or("");
            error == NO_GLOSSARY_SKIP_REASON || error == NO_AUTO_IMAGE_SKIP_REASON
        }
        _ => true,
    }
}

// ---------------------------------------------------------------------------------------------
// Image requests
// ---------------------------------------------------------------------------------------------

/// Where a picture request goes.
#[derive(Debug, Clone)]
pub enum ImageRoute {
    /// Gemini `models/{model}:generateContent` with image output.
    Gemini { base: String, api_key: String, model: String },
    /// OpenAI-compatible `/chat/completions` with image output.
    OpenAiChat { base: String, api_key: String, model: String },
    /// Official OpenAI image models (`/images/generations`, `/images/edits`).
    OpenAiImages { base: String, api_key: String, model: String },
    /// The Gemini app of the signed-in Google account (`authgem/`: it picks the size and shape
    /// itself) or the image tool of the ChatGPT account (`authgpt/`).
    ChatRoute { manifest: Box<ProviderManifest>, model: String, thinking: (Option<String>, Option<u32>) },
}

fn is_official_openai_base(base: &str) -> bool {
    let host = base
        .trim()
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .split(['/', ':'])
        .next()
        .unwrap_or("")
        .to_lowercase();
    host == "api.openai.com" || host.ends_with(".openai.azure.com") || host.ends_with(".cognitiveservices.azure.com")
}

/// The model that draws and why: 1) the Interactive Images image model, 2) the Image Gen / Edit
/// pool model, 3) the text model when it is not known to be text-only. `(model, source, probe)`:
/// `probe` = the text model of unknown capability draws, so its first picture request decides.
pub fn resolve_image_model(s: &Settings, pool_model: &str, text_model: &str) -> (String, &'static str, bool) {
    if !s.image_model.is_empty() {
        return (s.image_model.clone(), "the Interactive Images image model", false);
    }
    if !pool_model.trim().is_empty() {
        return (pool_model.trim().to_string(), "the Image Gen / Edit pool", false);
    }
    match image_capability(text_model) {
        "text_only" => (String::new(), "the text model", false),
        "unknown" => (text_model.to_string(), "the text model", true),
        _ => (text_model.to_string(), "the text model", false),
    }
}

fn pool_model(cfg: &ConfigStore, providers: &Arc<Mutex<ProviderRegistry>>, text_model: &str) -> String {
    let r = build_context_rotators(cfg, providers, KeyContext::Inpainter, text_model);
    if r.primary_pool_name != "inpainter" {
        return String::new();
    }
    r.primary.next_available().map(|e| e.model.trim().to_string()).unwrap_or_default()
}

/// The route of `model_spec`: the Image Gen / Edit pool key when that pool is on (as the image
/// request's key context), else the provider's own key.
fn resolve_image_route(cfg: &ConfigStore, providers: &Arc<Mutex<ProviderRegistry>>, model_spec: &str) -> Result<ImageRoute> {
    let rotators = build_context_rotators(cfg, providers, KeyContext::Inpainter, model_spec);
    let entry = if rotators.primary_pool_name == "inpainter" { rotators.primary.next_available() } else { None };
    let mut spec = model_spec.trim().to_string();
    if let Some(e) = &entry {
        if !e.provider.is_empty()
            && e.model.trim() == spec
            && !spec.to_ascii_lowercase().starts_with(&format!("{}/", e.provider.to_ascii_lowercase()))
        {
            spec = format!("{}/{}", e.provider, spec);
        }
    }
    let reg = providers.lock().map_err(|_| anyhow!("provider registry poisoned"))?;
    let (manifest, wire_model) = reg.resolve_model(&spec);
    let pool_entry = entry.filter(|e| e.provider.is_empty() || e.provider.eq_ignore_ascii_case(&manifest.id));
    let api_key = pool_entry
        .as_ref()
        .map(|e| e.api_key.clone())
        .filter(|k| !k.trim().is_empty())
        .unwrap_or_else(|| resolve_api_key_for_provider(cfg, &manifest.id));
    let base = pool_entry
        .as_ref()
        .map(|e| crate::manga_cloud::edit_base(&e.custom_endpoint))
        .filter(|b| !b.is_empty())
        .unwrap_or_else(|| manifest.effective_base_url().trim_end_matches('/').to_string());
    let model = manifest.wire_model(&wire_model);
    Ok(match manifest.adapter {
        AdapterKind::Gemini => ImageRoute::Gemini { base, api_key, model },
        AdapterKind::AuthGem | AdapterKind::AuthGpt => {
            let thinking = crate::dispatch::chat_route_thinking(cfg, &manifest.adapter);
            ImageRoute::ChatRoute { manifest: Box::new(manifest.clone()), model, thinking }
        }
        AdapterKind::OpenaiCompatible | AdapterKind::Xai | AdapterKind::Antigravity => {
            let lm = model.to_lowercase();
            if is_official_openai_base(&base) && (lm.contains("gpt-image") || lm.starts_with("dall-e")) {
                ImageRoute::OpenAiImages { base, api_key, model }
            } else {
                ImageRoute::OpenAiChat { base, api_key, model }
            }
        }
        other => {
            return Err(anyhow!(
                "the image model '{spec}' uses the {other:?} provider, which has no picture route here; choose a Gemini or OpenAI-compatible image model"
            ))
        }
    })
}

/// One picture request: the attached reference images as `(mime, bytes)`.
#[derive(Debug, Clone, Default)]
pub struct ImageJob {
    pub prompt: String,
    pub images: Vec<(String, Vec<u8>)>,
    pub aspect: String,
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn mime_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        _ => "image/png",
    }
}

/// The extension of the picture bytes a model returned.
pub fn sniff_ext(data: &[u8]) -> Result<&'static str> {
    if data.starts_with(b"\x89PNG") {
        Ok("png")
    } else if data.starts_with(b"\xff\xd8") {
        Ok("jpg")
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Ok("webp")
    } else {
        Err(anyhow!("the image model returned data that is not a PNG, JPEG or WebP image"))
    }
}

async fn reply_json(resp: reqwest::Response, what: &str) -> Result<Value> {
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(anyhow!("{what} error {status}: {}", text.chars().take(400).collect::<String>()));
    }
    serde_json::from_str(&text).map_err(|e| anyhow!("{what} reply is not JSON: {e}"))
}

async fn request_image(
    http: &reqwest::Client,
    route: &ImageRoute,
    system: &str,
    job: &ImageJob,
    resolution: &str,
    temperature: f32,
) -> Result<(Vec<u8>, &'static str)> {
    let resolution = if RESOLUTIONS.contains(&resolution) { resolution } else { "1K" };
    let v = match route {
        ImageRoute::ChatRoute { manifest, model, thinking } => {
            let images = job
                .images
                .iter()
                .map(|(mime, data)| ImageAttachment { mime: mime.clone(), data_b64: b64(data) })
                .collect();
            let bytes = chat_route_picture(manifest, model, system, &job.prompt, images, &job.aspect, thinking.clone()).await?;
            let ext = sniff_ext(&bytes)?;
            return Ok((bytes, ext));
        }
        ImageRoute::Gemini { base, api_key, model } => {
            let mut parts = vec![json!({ "text": job.prompt })];
            for (mime, data) in &job.images {
                parts.push(json!({ "inline_data": { "mime_type": mime, "data": b64(data) } }));
            }
            let mut image_config = json!({ "imageSize": resolution });
            if !job.aspect.is_empty() {
                image_config["aspectRatio"] = json!(job.aspect);
            }
            let mut body = json!({
                "contents": [{ "role": "user", "parts": parts }],
                "generationConfig": {
                    "temperature": temperature,
                    "responseModalities": ["IMAGE", "TEXT"],
                    "imageConfig": image_config,
                },
            });
            if !system.trim().is_empty() {
                body["systemInstruction"] = json!({ "parts": [{ "text": system }] });
            }
            let model = model.trim_start_matches("models/");
            let resp = http
                .post(format!("{base}/models/{model}:generateContent"))
                .header("x-goog-api-key", api_key)
                .json(&body)
                .send()
                .await
                .map_err(|e| anyhow!("image request failed: {e}"))?;
            reply_json(resp, "image request").await?
        }
        ImageRoute::OpenAiChat { base, api_key, model } => {
            let mut content = vec![json!({ "type": "text", "text": job.prompt })];
            for (mime, data) in &job.images {
                content.push(json!({ "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{}", b64(data)) } }));
            }
            let mut messages = Vec::new();
            if !system.trim().is_empty() {
                messages.push(json!({ "role": "system", "content": system }));
            }
            messages.push(json!({ "role": "user", "content": content }));
            let mut image_config = json!({ "image_size": resolution });
            if !job.aspect.is_empty() {
                image_config["aspect_ratio"] = json!(job.aspect);
            }
            let body = json!({
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "response_modalities": ["IMAGE", "TEXT"],
                "image_generation_config": image_config,
            });
            let mut req = http.post(format!("{base}/chat/completions")).json(&body);
            if !api_key.trim().is_empty() {
                req = req.bearer_auth(api_key);
            }
            let resp = req.send().await.map_err(|e| anyhow!("image request failed: {e}"))?;
            reply_json(resp, "image request").await?
        }
        ImageRoute::OpenAiImages { base, api_key, model } => {
            let resp = if job.images.is_empty() {
                let mut req = http
                    .post(format!("{base}/images/generations"))
                    .json(&json!({ "model": model, "prompt": job.prompt, "n": 1 }));
                if !api_key.trim().is_empty() {
                    req = req.bearer_auth(api_key);
                }
                req.send().await
            } else {
                let boundary = format!("glossarion{}", uuid::Uuid::new_v4().simple());
                let files: Vec<(&str, String, &[u8])> = job
                    .images
                    .iter()
                    .enumerate()
                    .map(|(i, (_, d))| ("image[]", format!("reference_{}.png", i + 1), d.as_slice()))
                    .collect();
                let file_refs: Vec<(&str, &str, &[u8])> = files.iter().map(|(n, f, d)| (*n, f.as_str(), *d)).collect();
                let body = multipart_body(
                    &boundary,
                    &[("model", model.as_str()), ("prompt", job.prompt.as_str()), ("n", "1")],
                    &file_refs,
                );
                let mut req = http
                    .post(format!("{base}/images/edits"))
                    .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
                    .body(body);
                if !api_key.trim().is_empty() {
                    req = req.bearer_auth(api_key);
                }
                req.send().await
            }
            .map_err(|e| anyhow!("image request failed: {e}"))?;
            reply_json(resp, "image request").await?
        }
    };
    let found = find_image(&v).ok_or_else(|| anyhow!("the image model returned no image"))?;
    let bytes = match found {
        FoundImage::Bytes(b) => b,
        FoundImage::Url(u) => http
            .get(&u)
            .send()
            .await
            .map_err(|e| anyhow!("downloading the picture failed: {e}"))?
            .bytes()
            .await
            .map_err(|e| anyhow!("downloading the picture failed: {e}"))?
            .to_vec(),
    };
    let ext = sniff_ext(&bytes)?;
    Ok((bytes, ext))
}

/// One picture from `model_spec` outside an Interactive Images run (an image edit of the AI image
/// review's redo, an RPG Maker game image): NanoGPT models go through the NanoGPT image API with
/// the Image output mode on (as PySide6's `_send_nanogpt_image`, with the request's key context),
/// the others through the picture routes of this module.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn generate_image(
    cfg: &ConfigStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    key_context: KeyContext,
    model_spec: &str,
    system: &str,
    job: &ImageJob,
    resolution: &str,
    temperature: f32,
    media_dir: &Path,
    cancel: &CancellationToken,
    bus: Option<&EventBus>,
    job_id: &str,
    tag: &str,
) -> Result<(Vec<u8>, &'static str)> {
    let provider = {
        let reg = providers.lock().map_err(|_| anyhow!("provider registry poisoned"))?;
        reg.resolve_model(model_spec).0.id.clone()
    };
    if provider == "nanogpt" || provider == "authnan" {
        let req = CompletionRequest {
            model: model_spec.to_string(),
            system_prompt: system.to_string(),
            messages: vec![ChatMessage { role: "user".into(), content: job.prompt.clone() }],
            images: job
                .images
                .iter()
                .map(|(mime, data)| ImageAttachment { mime: mime.clone(), data_b64: b64(data) })
                .collect(),
            temperature: Some(temperature),
            provider_settings: [
                ("image_output_mode".to_string(), "1".to_string()),
                ("video_output_mode".to_string(), "0".to_string()),
                ("media_output_dir".to_string(), media_dir.to_string_lossy().into_owned()),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        let rotators = build_context_rotators(cfg, providers, key_context, model_spec);
        let res = dispatch_completion(DispatchContext {
            config: cfg,
            providers,
            rotators: &rotators,
            default_model_spec: model_spec,
            base_req: &req,
            max_retries: 3,
            cancel,
            soft_stop: None,
            bus,
            job_id,
            book_id: "",
            stage: "image",
            tag,
            chapter_key: tag,
            allow_streaming: false,
            check_refusals: false,
            retry_truncated: false,
        })
        .await?;
        let path = glossarion_providers::media_output::generated_media_path(&res.response.text)
            .ok_or_else(|| anyhow!("no image returned from AI: {}", res.response.text.chars().take(200).collect::<String>()))?;
        let bytes = std::fs::read(&path)?;
        let ext = sniff_ext(&bytes)?;
        return Ok((bytes, ext));
    }
    let route = resolve_image_route(cfg, providers, model_spec)?;
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    tokio::select! {
        _ = cancel.cancelled() => Err(anyhow!("Cancelled")),
        r = request_image(&http, &route, system, job, resolution, temperature) => r,
    }
}

/// `aspect_ratio_for_size`: the ratio of [`ASPECT_CHOICES`] closest to `width` x `height`
/// ("" when the size is unknown).
pub fn aspect_ratio_for_size(width: u32, height: u32) -> String {
    if width == 0 || height == 0 {
        return String::new();
    }
    let target = (width as f64 / height as f64).ln();
    let distance = |r: &str| {
        let (w, h) = r.split_once(':').unwrap_or(("1", "1"));
        let w: f64 = w.parse().unwrap_or(1.0);
        let h: f64 = h.parse().unwrap_or(1.0);
        ((w / h).ln() - target).abs()
    };
    ASPECT_CHOICES
        .iter()
        .min_by(|a, b| distance(a).partial_cmp(&distance(b)).unwrap_or(std::cmp::Ordering::Equal))
        .map(|r| r.to_string())
        .unwrap_or_default()
}

/// `_image_record`: `(chapter key, record)` of the progress entry that names picture `name`.
pub fn image_record(output_dir: &Path, name: &str) -> (String, Value) {
    let data = read_progress(output_dir);
    let folded = fold(name);
    if let Some(chapters) = data.get("chapters").and_then(|c| c.as_object()) {
        for (key, entry) in chapters {
            for record in entry.get("images").and_then(|i| i.as_array()).into_iter().flatten() {
                let file = record.get("file").and_then(|f| f.as_str()).unwrap_or("");
                let base = file.rsplit(|c| c == '/' || c == '\\').next().unwrap_or(file);
                if !base.is_empty() && fold(base) == folded {
                    return (key.clone(), record.clone());
                }
            }
        }
    }
    (String::new(), json!({}))
}

/// `_fix_references`: the reference images the picture was drawn with (its record's `refs`) that
/// still exist, named after the character whose images hold them, else as the record's `ref_names` has
/// them (an object's gallery picture); None = an art-style image. Beside a character's picture the
/// unnamed ones are left out ([`select_references`]), also for a picture drawn before that rule and
/// for an art-style image the book no longer lists.
pub fn fix_references(output_dir: &Path, record: &Value, limit: usize) -> Vec<(Option<String>, String)> {
    let refs = References::load(output_dir);
    let folder = interactive_dir(output_dir);
    let mut owners: HashMap<String, String> = HashMap::new();
    for (name, paths) in &refs.characters {
        for rel in paths {
            owners.entry(rel.clone()).or_insert_with(|| name.clone());
        }
    }
    let mut picked = Vec::new();
    let used: Vec<String> = record.get("refs").and_then(|r| r.as_array()).into_iter().flatten().map(py_str).collect();
    let with_character = used.iter().any(|rel| owners.contains_key(rel) && folder.join(rel).is_file());
    for rel in used {
        if picked.len() >= limit {
            break;
        }
        let recorded = || record.get("ref_names")?.get(&rel)?.as_str().filter(|n| !n.is_empty()).map(String::from);
        let name = owners.get(&rel).cloned().or_else(recorded);
        if with_character && name.is_none() {
            continue;
        }
        if folder.join(&rel).is_file() {
            picked.push((name, rel));
        }
    }
    picked
}

// ---------------------------------------------------------------------------------------------
// "Fix this image" presets (PySide6 `interactive_images_core`): the built-in ones and your own
// (`interactive_images_fix_user_presets`); a built-in's text is editable in place: the edit is kept in
// `interactive_images_fix_builtin_overrides` (only the edited ones) and Reset to default drops it
// ---------------------------------------------------------------------------------------------

pub const FIX_USER_PRESETS_KEY: &str = "interactive_images_fix_user_presets";
pub const FIX_LAST_PRESET_KEY: &str = "interactive_images_fix_last_preset";
pub const FIX_BUILTIN_OVERRIDES_KEY: &str = "interactive_images_fix_builtin_overrides";
/// PySide6 core FIX_RESET_LABEL / FIX_RESET_TOOLTIP (verbatim).
pub const FIX_RESET_LABEL: &str = "Reset to default";
pub const FIX_RESET_TOOLTIP: &str = "Put this built-in preset's own text back";
/// The built-in fix presets (PySide6 `prompt_defaults.INTERACTIVE_IMAGES_FIX_PRESETS`, verbatim), in their order.
pub const FIX_PRESETS: [(&str, &str); 7] = [
    (
        "Find and fix mistakes",
        "Find and fix any drawing mistakes in this picture, such as wrong anatomy or objects that make no sense. Keep everything else the same.",
    ),
    ("Hands and fingers", "Fix the hands: each hand has five fingers and a natural shape. Keep everything else the same."),
    ("Arms, legs and pose", "Fix the anatomy: arms, legs and body in a natural, believable pose. Keep everything else the same."),
    (
        "Face and eyes",
        "Fix the faces: natural features, with both eyes matching in size, shape and direction. Keep everything else the same.",
    ),
    ("Extra or missing things", "Fix the people and objects: each appears once and is complete. Keep everything else the same."),
    (
        "Text in the picture",
        "Make the picture wordless: replace any lettering with plain surfaces that match their surroundings. Keep everything else the same.",
    ),
    (
        "Match the character references",
        "Redraw the characters in the last image so they look like their reference images:\n{reference_list}\nKeep the scene, pose and composition the same.",
    ),
];

pub fn is_builtin_fix_preset(name: &str) -> bool {
    FIX_PRESETS.iter().any(|(n, _)| *n == name)
}

/// Your own fix presets (`{name: text}`; a blank name or a non-text value is left out).
pub fn fix_user_presets(cfg: &Map<String, Value>) -> Vec<(String, String)> {
    cfg.get(FIX_USER_PRESETS_KEY)
        .and_then(Value::as_object)
        .map(|m| {
            m.iter()
                .filter(|(n, v)| !n.trim().is_empty() && v.is_string())
                .map(|(n, v)| (n.clone(), v.as_str().unwrap_or("").to_string()))
                .collect()
        })
        .unwrap_or_default()
}

/// Your own text for the built-in presets you edited (`{name: text}`; an unknown name or a non-text value is left out).
pub fn fix_builtin_overrides(cfg: &Map<String, Value>) -> Map<String, Value> {
    cfg.get(FIX_BUILTIN_OVERRIDES_KEY)
        .and_then(Value::as_object)
        .map(|m| m.iter().filter(|(n, v)| is_builtin_fix_preset(n) && v.is_string()).map(|(n, v)| (n.clone(), v.clone())).collect())
        .unwrap_or_default()
}

/// The built-in text of preset `name` (None for one of yours or an unknown name).
pub fn fix_preset_default(name: &str) -> Option<&'static str> {
    FIX_PRESETS.iter().find(|(n, _)| *n == name).map(|(_, t)| *t)
}

/// The `interactive_images_fix_builtin_overrides` value to store: Null once no built-in is edited (PySide6 drops the key).
fn overrides_value(map: Map<String, Value>) -> Value {
    if map.is_empty() {
        Value::Null
    } else {
        Value::Object(map)
    }
}

/// **💾 Save** (and Fix) in the Fix window: `text` becomes preset `name`'s text. A built-in keeps it as your edit in
/// `interactive_images_fix_builtin_overrides` (its own text again drops the edit, so a later version's new default
/// still reaches it); one of yours is updated. Answers the setting to store and its value. An unknown name or an empty
/// text is refused (PySide6's messages).
pub fn set_fix_preset_text(cfg: &Map<String, Value>, name: &str, text: &str) -> std::result::Result<(&'static str, Value), String> {
    if text.trim().is_empty() {
        return Err("The preset text is empty".into());
    }
    if let Some(default) = fix_preset_default(name) {
        let mut overrides = fix_builtin_overrides(cfg);
        if text == default {
            overrides.remove(name);
        } else {
            overrides.insert(name.to_string(), json!(text));
        }
        return Ok((FIX_BUILTIN_OVERRIDES_KEY, overrides_value(overrides)));
    }
    let mut stored: Map<String, Value> = fix_user_presets(cfg).into_iter().map(|(n, t)| (n, json!(t))).collect();
    if !stored.contains_key(name) {
        return Err(format!("'{name}' is not a preset"));
    }
    stored.insert(name.to_string(), json!(text));
    Ok((FIX_USER_PRESETS_KEY, Value::Object(stored)))
}

/// **Reset to default**: built-in preset `name` without your edit. Answers the overrides value to store and the
/// built-in text (None: not a built-in).
pub fn reset_fix_preset(cfg: &Map<String, Value>, name: &str) -> Option<(Value, &'static str)> {
    let default = fix_preset_default(name)?;
    let mut overrides = fix_builtin_overrides(cfg);
    overrides.remove(name);
    Some((overrides_value(overrides), default))
}

/// The presets the Fix window offers: the built-ins first (with your text where you edited one), then yours (sorted
/// case-insensitively).
pub fn fix_presets(cfg: &Map<String, Value>) -> Vec<(String, String, bool)> {
    let overrides = fix_builtin_overrides(cfg);
    let mut out: Vec<(String, String, bool)> = FIX_PRESETS
        .iter()
        .map(|(n, t)| (n.to_string(), overrides.get(*n).and_then(Value::as_str).unwrap_or(t).to_string(), true))
        .collect();
    let mut users: Vec<(String, String)> = fix_user_presets(cfg).into_iter().filter(|(n, _)| !is_builtin_fix_preset(n)).collect();
    users.sort_by_key(|(n, _)| n.to_lowercase());
    out.extend(users.into_iter().map(|(n, t)| (n, t, false)));
    out
}

/// The preset the Fix window opens with: the last one used, else the first built-in.
pub fn last_fix_preset(cfg: &Map<String, Value>) -> String {
    let name = cfg.get(FIX_LAST_PRESET_KEY).and_then(Value::as_str).unwrap_or("");
    if fix_presets(cfg).iter().any(|(n, _, _)| n == name) {
        name.to_string()
    } else {
        FIX_PRESETS[0].0.to_string()
    }
}

/// Your presets with `name` (single-spaced) set to `text`: the new `interactive_images_fix_user_presets` value and
/// the name. A blank name, a built-in name or an empty text is refused (PySide6's messages).
pub fn save_fix_preset(cfg: &Map<String, Value>, name: &str, text: &str) -> std::result::Result<(Value, String), String> {
    let name = norm_space(name);
    if name.is_empty() {
        return Err("A preset needs a name".into());
    }
    if is_builtin_fix_preset(&name) {
        return Err(format!("'{name}' is a built-in preset; save your text under another name"));
    }
    if text.trim().is_empty() {
        return Err("The preset text is empty".into());
    }
    let mut stored: Map<String, Value> = fix_user_presets(cfg).into_iter().map(|(n, t)| (n, json!(t))).collect();
    stored.insert(name.clone(), json!(text));
    Ok((Value::Object(stored), name))
}

/// Your presets without `name` (None when it is not one of yours).
pub fn delete_fix_preset(cfg: &Map<String, Value>, name: &str) -> Option<Value> {
    let mut stored: Map<String, Value> = fix_user_presets(cfg).into_iter().map(|(n, t)| (n, json!(t))).collect();
    stored.remove(name)?;
    Some(Value::Object(stored))
}

/// What [`fix_image`] did.
#[derive(Debug, Clone, Default)]
pub struct FixResult {
    pub file: String,
    pub ok: bool,
    pub stopped: bool,
    pub error: String,
    pub model: String,
    pub ratio: String,
    pub references: usize,
    pub chapter_key: String,
}

/// `fix_image`: send one of the book's pictures back to the image model with `prompt` (an image-edit
/// request) and replace the file with the picture that comes back. `prompt` is the whole request
/// text; when it holds `{reference_list}`, the reference images the picture was drawn with go first
/// and the picture last, else only the picture goes with it. The ratio asked for is the one closest
/// to the picture's size; the new picture keeps the file name (re-encoded when the model returns
/// another format). Never fails for a failed request: the result says what happened.
pub async fn fix_image(
    cfg: &ConfigStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    output_dir: &Path,
    image: &str,
    prompt: &str,
    cancel: &CancellationToken,
    log: &(dyn Fn(&str, String) + Sync),
) -> FixResult {
    fix_image_paced(cfg, providers, output_dir, image, prompt, cancel, log, None).await
}

/// [`fix_image`] whose request waits for its turn first (`pacing`: an image slot and the API call delay queue, as
/// every picture request of a run and Regenerate image); None sends it at once.
#[allow(clippy::too_many_arguments)]
async fn fix_image_paced(
    cfg: &ConfigStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    output_dir: &Path,
    image: &str,
    prompt: &str,
    cancel: &CancellationToken,
    log: &(dyn Fn(&str, String) + Sync),
    pacing: Option<&PicturePacing<'_>>,
) -> FixResult {
    let name = image.replace('\\', "/").rsplit('/').next().unwrap_or("").to_string();
    let folder = interactive_dir(output_dir);
    let path = folder.join(&name);
    let mut result = FixResult { file: name.clone(), ..Default::default() };
    let fail = |mut result: FixResult, message: String| {
        log("error", format!("❌ Interactive Images fix of {}: {message}", if name.is_empty() { "the picture" } else { name.as_str() }));
        result.error = message;
        result
    };
    if name.is_empty() || !path.is_file() {
        return fail(result, "the picture file is missing".into());
    }
    if name.to_ascii_lowercase().ends_with(".gif") {
        return fail(
            result,
            "a GIF is made by the video model and cannot be fixed with the image model; rebuild its chapter".into(),
        );
    }
    if prompt.trim().is_empty() {
        return fail(result, "the fix text is empty".into());
    }
    let cfg_map = cfg.get_all().unwrap_or_default();
    let s = Settings::from_map(&cfg_map);
    let text_model = if s.text_model.is_empty() { cfg.get_str("model").unwrap_or_default() } else { s.text_model.clone() };
    let (model, source, _) = resolve_image_model(&s, &pool_model(cfg, providers, &text_model), &text_model);
    if model.is_empty() {
        return fail(
            result,
            "no image-capable model found: set an Interactive Images image model or an Image Gen / Edit pool model".into(),
        );
    }
    result.model = model.clone();
    let (width, height) = match image::image_dimensions(&path) {
        Ok(d) => d,
        Err(e) => return fail(result, format!("the picture cannot be read ({e})")),
    };
    result.ratio = aspect_ratio_for_size(width, height);
    let (chapter_key, record) = image_record(output_dir, &name);
    result.chapter_key = chapter_key;

    let mut text = prompt.to_string();
    let mut picked = Vec::new();
    if text.contains("{reference_list}") {
        picked = fix_references(output_dir, &record, effective_reference_count(&model, s.max_references));
        text = fill_placeholders(
            &text,
            &[("reference_list", reference_list_text(&picked, &s.reference_line, &s.placeholder_text("style_reference")))],
            &["reference_list"],
        );
    }
    result.references = picked.len();
    let mut images = Vec::new();
    for (_, rel) in &picked {
        let p = folder.join(rel);
        match std::fs::read(&p) {
            Ok(d) => images.push((mime_for(&p).to_string(), d)),
            Err(e) => return fail(result, format!("a picture cannot be read ({e})")),
        }
    }
    match std::fs::read(&path) {
        Ok(d) => images.push((mime_for(&path).to_string(), d)),
        Err(e) => return fail(result, format!("a picture cannot be read ({e})")),
    }
    log(
        "info",
        format!(
            "🛠 Interactive Images: fixing {name} with {model} ({source}), ratio {}{}",
            if result.ratio.is_empty() { "any" } else { result.ratio.as_str() },
            if picked.is_empty() { String::new() } else { format!(", {} reference image(s)", picked.len()) }
        ),
    );
    let job = ImageJob { prompt: text, images, aspect: result.ratio.clone() };
    let temperature = cfg.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32;
    let request = generate_image(
        cfg,
        providers,
        KeyContext::Inpainter,
        &model,
        "",
        &job,
        &s.resolution,
        temperature,
        &folder,
        cancel,
        None,
        "",
        &name,
    );
    let generated = match pacing {
        Some(pacing) => pacing.run(request).await,
        None => request.await,
    };
    if cancel.is_cancelled() {
        result.stopped = true;
        log("info", format!("⏹ Interactive Images: the fix of {name} was stopped; the picture is unchanged"));
        return result;
    }
    let (data, ext) = match generated {
        Ok(v) => v,
        Err(e) => return fail(result, format!("{e}; the picture is unchanged")),
    };
    let data = match picture_in_own_format(data, ext, &path) {
        Ok(d) => d,
        Err(e) => return fail(result, format!("{e}; the picture is unchanged")),
    };
    if let Err(e) = write_bytes_atomic(&path, &data) {
        return fail(result, format!("{e}; the picture is unchanged"));
    }
    // a picture with versions: the current version's copy is the fixed picture too
    if let Err(e) = crate::interactive_images_art::sync_current_picture_version(output_dir, &name) {
        log("warn", format!("⚠️ Interactive Images: the current version of {name} could not be updated ({e})"));
    }
    log("info", format!("✅ Interactive Images: {name} fixed"));
    result.ok = true;
    result
}

/// **🛠 Fix this image…** (the gallery's viewer) as a job: [`fix_image`] of the chapter picture `image` with `prompt`
/// (the Fix window's text), the same fix the image review uses. The request is paced like Regenerate image's: an image
/// worker slot (Batch Translation off: one at a time; on: Batch Size, or the Image workers setting) and its turn in the
/// API call delay queue. A failure ends the job with its reason; Stop leaves the picture unchanged.
pub async fn fix_picture(
    env: &RunEnv<'_>,
    image: &str,
    prompt: &str,
    mut on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let out_dir = PathBuf::from(&env.book.output_folder);
    let log = |level: &str, text: String| {
        env.bus.log_stage(env.job_id, &env.book.id, "interactive_images", level, "interactive_images", text, None);
    };
    on_progress(0, 1, 0);
    let s = Settings::from_map(&env.config.get_all().unwrap_or_default());
    let batch_on = env.config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let batch_size = env.config.get_u64_any(&["batch_size"], 5) as usize;
    let slots = tokio::sync::Semaphore::new(image_workers(&s, batch_on, batch_size).max(1));
    let pacing = PicturePacing {
        delay: crate::dispatch::global_delay_range(env.config),
        slots: Some(&slots),
        cancel: env.cancel,
        bus: env.bus,
        job_id: env.job_id,
        book_id: &env.book.id,
    };
    let fixed = fix_image_paced(env.config, env.providers, &out_dir, image, prompt, env.cancel, &log, Some(&pacing)).await;
    let mut result = RunResult::default();
    if fixed.stopped {
        result.stopped = true;
        on_progress(0, 1, 0);
        return Ok(result);
    }
    if !fixed.ok {
        return Err(anyhow!(fixed.error));
    }
    result.images = 1;
    on_progress(1, 1, 0);
    Ok(result)
}

/// The ratio of the expanded art style picture (over 8 characters side by side) and of a reference sheet.
pub const EXPANDED_STYLE_RATIO: &str = "16:9";

/// What [`draw_style_picture`] draws, and its log lines.
struct StyleDraw {
    /// The picture sent with the request, or why there is none.
    picture: std::result::Result<PathBuf, String>,
    /// The placeholder text that is the whole request.
    placeholder: &'static str,
    /// Kept as `references/<stem>_<n>`.
    stem: &'static str,
    start: String,
    saved: &'static str,
    stopped: &'static str,
    failed: &'static str,
}

/// The most pictures of one Expand Art style reference job (PySide6 `EXPAND_STYLE_MAX`).
pub const EXPAND_STYLE_MAX: usize = 20;

/// The note after Expand Art style reference (PySide6 `expand_style_note`): `drawn` (at least 1) of `count` pictures.
fn expand_style_note(drawn: usize, count: usize, stopped: bool, error: &str) -> String {
    let note = if drawn == 1 {
        "The new picture is in your expanded references, in rotation.".to_string()
    } else {
        format!("{drawn} new pictures are in your expanded references, in rotation.")
    };
    match (drawn < count, stopped) {
        (false, _) => note,
        (true, true) => format!("{note} Stopped before the rest."),
        (true, false) => format!("{note} {} failed: {error}", count - drawn),
    }
}

/// **✨ Expand Art style reference** (PySide6 `expand_style_reference`): `count` requests, in parallel, each draw a new
/// picture (the [`EXPAND_STYLE_PLACEHOLDER`] text) in the style of the selected art style picture (its crop included),
/// kept as `references/art_style_expanded_<n>` of the book. Nothing is replaced and the settings are not changed: the
/// caller calls [`add_expanded_picture`] in `on_drawn`, once for each picture. A failed one does not end the others; the
/// job fails with the reason when none was drawn, else the result's `note` says how it went.
pub async fn expand_style_reference(
    env: &RunEnv<'_>,
    count: usize,
    on_drawn: impl FnMut(&str) -> Result<()>,
    on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let s = Settings::from_config(env.config);
    let out_dir = std::path::absolute(&env.book.output_folder)?;
    let picture = style_reference_file(&s, Some(&out_dir), &References::load(&out_dir), Some(Path::new(&env.book.source_path)));
    let draw = StyleDraw {
        picture: picture.ok_or_else(|| "the selected art style reference has no picture".to_string()),
        placeholder: EXPAND_STYLE_PLACEHOLDER,
        stem: "art_style_expanded",
        start: format!("✨ Interactive Images: expanding the art style reference {}", style_reference_label(&s.style_reference)),
        saved: "expanded art style reference",
        stopped: "Expand Art style reference",
        failed: "the art style reference was not expanded",
    };
    draw_style_picture(env, draw, count.clamp(1, EXPAND_STYLE_MAX), on_drawn, on_progress).await
}

/// **📋 Create Reference sheet** (PySide6 `create_reference_sheet`): one request draws a reference sheet (the
/// [`CREATE_SHEET_PLACEHOLDER`] text) of the character in the picture at `picture`, kept as
/// `references/reference_sheet_<n>` of the book; the caller calls [`add_reference_sheet`] in `on_drawn`.
pub async fn create_reference_sheet(
    env: &RunEnv<'_>,
    picture: &Path,
    on_drawn: impl FnMut(&str) -> Result<()>,
    on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let name = picture.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let draw = StyleDraw {
        picture: if is_reference_image(picture) {
            Ok(picture.to_path_buf())
        } else {
            Err(format!("{name} is not a PNG, JPEG or WebP picture"))
        },
        placeholder: CREATE_SHEET_PLACEHOLDER,
        stem: "reference_sheet",
        start: format!("📋 Interactive Images: creating a reference sheet from {name}"),
        saved: "reference sheet",
        stopped: "Create Reference sheet",
        failed: "the reference sheet was not created",
    };
    draw_style_picture(env, draw, 1, on_drawn, on_progress).await
}

/// The one request of Expand Art style reference and of every Create reference sheet: a placeholder text (the whole
/// prompt) and one picture, 16:9.
struct PictureRequest {
    s: Settings,
    placeholder: &'static str,
    prompt: String,
    model: String,
    folder: PathBuf,
}

impl PictureRequest {
    /// Or why there is none: an empty text, or no image model.
    fn new(env: &RunEnv<'_>, placeholder: &'static str) -> std::result::Result<Self, String> {
        let cfg_map = env.config.get_all().unwrap_or_default();
        let s = Settings::from_map(&cfg_map);
        let prompt = s.placeholder_text(placeholder).trim().to_string();
        if prompt.is_empty() {
            return Err(format!("the {placeholder} placeholder text is empty"));
        }
        let text_model = text_model_for(&cfg_map, &s);
        let model = resolve_image_model(&s, &pool_model(env.config, env.providers, &text_model), &text_model).0;
        if model.is_empty() {
            return Err("no image-capable model found: set an Interactive Images image model or an Image Gen / Edit pool model".into());
        }
        let folder = interactive_dir(&std::path::absolute(&env.book.output_folder).map_err(|e| e.to_string())?);
        Ok(Self { s, placeholder, prompt, model, folder })
    }

    async fn send(&self, env: &RunEnv<'_>, picture: &Path) -> Result<(Vec<u8>, &'static str)> {
        let job = ImageJob {
            prompt: self.prompt.clone(),
            images: vec![(mime_for(picture).to_string(), std::fs::read(picture)?)],
            aspect: EXPANDED_STYLE_RATIO.into(),
        };
        let temperature = env.config.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32;
        let pacing = PicturePacing {
            delay: crate::dispatch::global_delay_range(env.config),
            slots: None,
            cancel: env.cancel,
            bus: env.bus,
            job_id: env.job_id,
            book_id: &env.book.id,
        };
        pacing
            .run(generate_image(
                env.config, env.providers, KeyContext::Inpainter, &self.model, "", &job, &self.s.resolution, temperature,
                &self.folder, env.cancel, None, "", self.placeholder,
            ))
            .await
    }
}

/// Expand Art style reference (`count` pictures) and Create Reference sheet; the result's `expanded` is the last new
/// picture.
async fn draw_style_picture(
    env: &RunEnv<'_>,
    draw: StyleDraw,
    count: usize,
    mut on_drawn: impl FnMut(&str) -> Result<()>,
    mut on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let out_dir = std::path::absolute(&env.book.output_folder)?;
    let log = |level: &str, text: String| {
        env.bus.log_stage(env.job_id, &env.book.id, "interactive_images", level, "interactive_images", text, None);
    };
    let StyleDraw { picture, placeholder, stem, start, saved, stopped, failed } = draw;
    let ready = picture.and_then(|picture| Ok((picture, PictureRequest::new(env, placeholder)?)));
    let (picture, request) = match ready {
        Ok(ready) => ready,
        Err(error) => {
            log("error", format!("❌ Interactive Images: {error}"));
            return Err(anyhow!(error));
        }
    };
    let batch_on = env.config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let workers = if request.s.image_workers.is_none() && !batch_on {
        REDRAW_WORKERS
    } else {
        image_workers(&request.s, batch_on, env.config.get_u64_any(&["batch_size"], 5) as usize)
    };
    on_progress(0, count, 0);
    log("info", if count > 1 { format!("{start} ({count} pictures)") } else { start });
    let (request, picture) = (&request, &picture);
    let requests: Vec<_> = (0..count)
        .map(|_| async move {
            if env.cancel.is_cancelled() {
                return Err(anyhow!("stopped"));
            }
            request.send(env, picture).await
        })
        .collect();
    let mut running = futures::stream::iter(requests).buffer_unordered(workers.clamp(1, count));
    let references = interactive_dir(&out_dir).join(REFERENCES_SUBFOLDER);
    // one picture at a time: the next free number, then the caller's list
    let mut keep = |data: &[u8], ext: &str| -> Result<String> {
        std::fs::create_dir_all(&references)?;
        let used: HashSet<String> = std::fs::read_dir(&references)?
            .flatten()
            .filter_map(|f| f.path().file_stem().map(|n| n.to_string_lossy().to_lowercase()))
            .collect();
        let number = (1..).find(|n| !used.contains(&format!("{stem}_{n}"))).unwrap_or(1);
        let path = references.join(format!("{stem}_{number}.{ext}"));
        write_bytes_atomic(&path, data)?;
        let path = path.to_string_lossy().into_owned();
        on_drawn(&path)?;
        Ok(path)
    };
    let mut result = RunResult::default();
    let mut error = None;
    while let Some(drawn) = running.next().await {
        match drawn.and_then(|(data, ext)| keep(&data, ext)) {
            Ok(path) => {
                log("info", format!("✅ Interactive Images: {saved} saved as {path}"));
                result.expanded = path;
                result.images += 1;
            }
            // a request Stop cancelled is the stop, not a failure
            Err(_) if env.cancel.is_cancelled() => result.stopped = true,
            Err(e) => {
                log("error", format!("❌ Interactive Images: {failed}: {e}"));
                result.failed += 1;
                error.get_or_insert(e);
            }
        }
        on_progress(result.images + result.failed, count, result.failed);
    }
    if result.stopped {
        log("info", format!("⏹ Interactive Images: {stopped} was stopped"));
    }
    match error {
        Some(e) if result.images == 0 && !result.stopped => return Err(e),
        error if result.images > 0 && count > 1 => {
            result.note = expand_style_note(result.images, count, result.stopped, &error.map(|e| e.to_string()).unwrap_or_default());
        }
        _ => {}
    }
    Ok(result)
}

/// **📋 Create reference sheet…** of a character's own pictures (the card picture's menu, the viewer, Replace art): one
/// request for each of `pictures` (its relative path; the part of it to send, None = all of it), in parallel like any
/// card job. Each sheet takes the place of its picture as the character's own, all as one new art version
/// ([`References::replace_with_sheets`]). A failed or stopped one leaves its picture as it was. The result's `note` says
/// how it went. `on_progress(finished, total, failed)`.
pub async fn create_card_sheets(
    env: &RunEnv<'_>,
    name: &str,
    pictures: &[(String, Option<CropBox>)],
    mut on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let out_dir = std::path::absolute(&env.book.output_folder)?;
    let log = |level: &str, text: String| {
        env.bus.log_stage(env.job_id, &env.book.id, "interactive_images", level, "interactive_images", text, None);
    };
    let total = pictures.len();
    let request = match PictureRequest::new(env, CREATE_CHARACTER_SHEET_PLACEHOLDER) {
        Ok(mut request) => {
            request.prompt = fill_placeholders(&request.prompt, &[("character_name", name.to_string())], &[]);
            request
        }
        Err(error) => {
            log("error", format!("❌ Interactive Images: {error}"));
            let note = card_sheet_note(0, total, false, &error, 0);
            return Ok(RunResult { failed: total, redraw_failed: note.clone(), note, ..Default::default() });
        }
    };
    let batch_on = env.config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let workers = image_workers(&request.s, batch_on, env.config.get_u64_any(&["batch_size"], 5) as usize).clamp(1, total.max(1));
    on_progress(0, total, 0);
    log("info", format!("📋 Interactive Images: creating {total} reference sheet(s) from the pictures of {name}"));
    // collected first: a stream holding the closure is not Send for tokio::spawn
    let requests: Vec<_> = pictures
        .iter()
        .enumerate()
        .map(|(i, (rel, crop))| {
            let (request, out_dir) = (&request, &out_dir);
            async move {
                let draw = async {
                    if env.stopping() {
                        return Err(anyhow!(STOPPED));
                    }
                    let picture = interactive_dir(out_dir).join(rel);
                    if !is_reference_image(&picture) {
                        return Err(anyhow!("the picture is missing or not an image"));
                    }
                    let picture = if let Some(crop) = crop { cropped_copy(&picture, *crop)? } else { picture };
                    let (data, ext) = request.send(env, &picture).await?;
                    let _guard = references_lock();
                    write_reference_picture(out_dir, name, &data, ext)
                };
                (i, draw.await)
            }
        })
        .collect();
    let mut running = futures::stream::iter(requests).buffer_unordered(workers);
    let mut result = RunResult::default();
    let mut sheets: Vec<(usize, String)> = Vec::new();
    let mut failed: Vec<String> = Vec::new();
    while let Some((i, drawn)) = running.next().await {
        match drawn {
            Ok(sheet) => sheets.push((i, sheet)),
            Err(_) if env.stopping() => result.stopped = true,
            Err(e) => {
                log("warn", format!("⚠️ Interactive Images: the reference sheet from {} of {name} failed, the picture is unchanged: {e}", pictures[i].0));
                failed.push(format!("{name}: reference sheet: {e}"));
            }
        }
        on_progress(sheets.len() + failed.len(), total, failed.len());
    }
    drop(running);
    let mut as_version = 0;
    if !sheets.is_empty() {
        sheets.sort();
        let sheets: Vec<(String, String)> = sheets.iter().map(|(i, sheet)| (pictures[*i].0.clone(), sheet.clone())).collect();
        let _guard = references_lock();
        let mut refs = References::load(&out_dir);
        let placed = refs.replace_with_sheets(&out_dir, name, &sheets);
        refs.save(&out_dir)?;
        for ((rel, sheet), placed) in sheets.iter().zip(placed) {
            as_version += usize::from(!placed);
            let place = if placed { format!(" in place of {rel}") } else { format!("; {rel} is no longer on the card, so it is kept as another version") };
            log("info", format!("✅ Interactive Images: reference sheet of {name} saved as {sheet}{place}"));
        }
    }
    result.images = sheets.len();
    result.failed = failed.len();
    if result.stopped {
        log("info", format!("⏹ Interactive Images: creating the reference sheets was stopped{}", if sheets.is_empty() { "; the pictures are unchanged" } else { "" }));
    }
    result.note = card_sheet_note(result.images, result.failed, result.stopped, failed.first().map_or("", String::as_str), as_version);
    if !failed.is_empty() {
        result.redraw_failed = result.note.clone();
    }
    Ok(result)
}

/// The card's status line after [`create_card_sheets`] (PySide6 `picture_sheet_note`): `images` drawn, `as_version` of
/// them kept as another version, `error` the first failure.
fn card_sheet_note(images: usize, failed: usize, stopped: bool, error: &str, as_version: usize) -> String {
    let mut parts = Vec::new();
    if images > as_version {
        parts.push(format!("✅ {} reference sheet(s) created; ◀ Previous brings the old art back.", images - as_version));
    }
    if as_version > 0 {
        parts.push(format!("{as_version} reference sheet(s) kept as another version: the picture is no longer on the card."));
    }
    if failed > 0 {
        let reason = if error.is_empty() { String::new() } else { format!(": {}", error.trim_end_matches('.')) };
        parts.push(if failed > 1 {
            format!("{failed} reference sheets were not created{reason}. Their pictures are unchanged.")
        } else {
            format!("The reference sheet was not created{reason}. The picture is unchanged.")
        });
    } else if stopped {
        parts.push(if images > 0 { "Stopped; the pictures without a sheet are unchanged." } else { "Stopped; the picture is unchanged." }.into());
    }
    parts.join(" ")
}

/// Pictures redrawn at once when neither Batch Translation nor Parallel image requests asks for more.
pub const REDRAW_WORKERS: usize = 4;

/// How one picture of [`redraw_pictures`] ended.
enum Redrawn {
    Done,
    Failed(String),
    Stopped,
}

/// Gallery › **🛠 Fix selected** (`prompt`: the text used for every picture) / **🔄 Regenerate selected** (None): several
/// chapter pictures in one job, in parallel (PySide6 `redraw_images`). At once: the Parallel image requests setting,
/// else the batch size, else [`REDRAW_WORKERS`]. `on_progress(finished, total, failed)` after each picture, as soon as
/// it is written; a failed picture does not end the others. A graceful stop starts no further picture; a
/// force stop also drops the requests under way.
pub async fn redraw_pictures(
    env: &RunEnv<'_>,
    images: &[String],
    prompt: Option<&str>,
    mut on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let mut seen = HashSet::new();
    let names: Vec<String> = images
        .iter()
        .map(|i| i.replace('\\', "/").rsplit('/').next().unwrap_or("").to_string())
        .filter(|n| !n.is_empty() && seen.insert(n.clone()))
        .collect();
    if names.is_empty() {
        return Err(anyhow!("no picture is selected"));
    }
    let cfg_map = env.config.get_all().unwrap_or_default();
    let s = Settings::from_map(&cfg_map);
    let mut result = RunResult::default();
    let out_dir = PathBuf::from(&env.book.output_folder);
    let text_model = text_model_for(&cfg_map, &s);
    let Some((model, source, probe, route)) = card_image_route(env, &s, &text_model, &mut result) else {
        if result.no_image_model.is_empty() {
            return Err(anyhow!(result.errors.pop().unwrap_or_else(|| "no image model".into())));
        }
        return Ok(result);
    };
    let batch_on = env.config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let batch_size = env.config.get_u64_any(&["batch_size"], 5) as usize;
    let workers = if s.image_workers.is_some() || batch_on { image_workers(&s, batch_on, batch_size) } else { REDRAW_WORKERS };
    let workers = workers.clamp(1, names.len());
    let total = names.len();
    let log = |level: &str, text: String| {
        env.bus.log_stage(env.job_id, &env.book.id, "interactive_images", level, "interactive_images", text, None);
    };
    let (icon, doing, verb) = if prompt.is_some() { ("🛠", "fixing", "fixed") } else { ("🔄", "regenerating", "regenerated") };
    log("info", format!("{icon} Interactive Images: {doing} {total} picture(s), {workers} at a time"));
    on_progress(0, total, 0);
    let pacing = PicturePacing {
        delay: crate::dispatch::global_delay_range(env.config),
        slots: None,
        cancel: env.cancel,
        bus: env.bus,
        job_id: env.job_id,
        book_id: &env.book.id,
    };
    // collected first: a stream holding the closure is not Send for tokio::spawn
    let requests: Vec<_> = names
        .iter()
        .map(|name| {
            let (log, pacing, out_dir, s, text_model, model, route) = (&log, &pacing, &out_dir, &s, &text_model, &model, &route);
            async move {
                if env.stopping() {
                    return (name, Redrawn::Stopped);
                }
                let ended = match prompt {
                    Some(text) => {
                        let fixed = fix_image_paced(env.config, env.providers, out_dir, name, text, env.cancel, log, Some(pacing)).await;
                        match (fixed.stopped, fixed.ok) {
                            (true, _) => Redrawn::Stopped,
                            (_, true) => Redrawn::Done,
                            _ => Redrawn::Failed(fixed.error),
                        }
                    }
                    None => {
                        let refs = References::load(out_dir);
                        let mut ctx = card_ctx(env, s.clone(), refs, text_model.clone(), model.clone(), Some(route.clone()), probe);
                        match redraw_chapter_picture(&mut ctx, name, source, |_, _, _| {}).await {
                            Ok(r) if r.stopped => Redrawn::Stopped,
                            Ok(r) if !r.no_image_model.is_empty() => Redrawn::Failed(r.no_image_model),
                            Ok(_) => Redrawn::Done,
                            Err(e) => Redrawn::Failed(e.to_string()),
                        }
                    }
                };
                (name, ended)
            }
        })
        .collect();
    let mut running = futures::stream::iter(requests).buffer_unordered(workers);
    let mut failed: Vec<(String, String)> = Vec::new();
    while let Some((name, ended)) = running.next().await {
        match ended {
            Redrawn::Done => result.images += 1,
            Redrawn::Failed(error) => failed.push((name.clone(), error)),
            Redrawn::Stopped => result.stopped = true,
        }
        on_progress(result.images + failed.len(), total, failed.len());
    }
    drop(running);
    result.failed = failed.len();
    let mut parts = vec![format!("{} of {total} pictures {verb}", result.images)];
    if !failed.is_empty() {
        let list: Vec<String> = failed.iter().map(|(name, error)| format!("{name}: {error}")).collect();
        parts.push(format!("{} failed ({})", failed.len(), list.join("; ")));
    }
    let left = total - result.images - failed.len();
    if left > 0 {
        parts.push(format!("{left} stopped (unchanged)"));
    }
    let summary = parts.join(", ");
    let level = if failed.is_empty() { "info" } else { "warn" };
    let mark = if result.stopped { "⏹" } else if failed.is_empty() { "✅" } else { "⚠️" };
    log(level, format!("{mark} Interactive Images: {summary}"));
    if !failed.is_empty() {
        result.redraw_failed = summary;
    }
    result.recompile = result.images > 0 && s.recompile_after && !result.stopped && book_compiled(&out_dir);
    Ok(result)
}

/// `data` (a picture of type `ext`) in the format of the file at `path` (PNG / JPEG / WebP; anything else as it is):
/// a picture drawn again keeps its file name.
fn picture_in_own_format(data: Vec<u8>, ext: &str, path: &Path) -> Result<Vec<u8>> {
    let current = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let current = if current == "jpeg" { "jpg".to_string() } else { current };
    if !matches!(current.as_str(), "png" | "jpg" | "webp") || ext == current {
        return Ok(data);
    }
    let format = match current.as_str() {
        "jpg" => image::ImageFormat::Jpeg,
        "webp" => image::ImageFormat::WebP,
        _ => image::ImageFormat::Png,
    };
    let img = image::load_from_memory(&data)?;
    let img = if current == "jpg" { image::DynamicImage::ImageRgb8(img.to_rgb8()) } else { img };
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, format)?;
    Ok(out.into_inner())
}

/// **🔄 Regenerate image** (the gallery's picture viewer): one chapter picture drawn again from its own record, as the
/// chapter build draws it -- the image prompt with the record's `prompt` as the scene, its characters (`scene`, else
/// `characters`), the record's reference images that still exist (up to the model's reference count), its ratio
/// (`aspect_ratio`, else the one closest to the picture's size) and the image system prompt. The request keeps the
/// image workers and the API call delay. The new picture (in the file's own format) becomes the chapter's picture and a
/// new version of it; the old one is kept as a version ([`crate::interactive_images_art::add_picture_version`]). Stop:
/// the picture is unchanged. A GIF cannot be drawn again with the image model.
pub async fn regenerate_picture(
    env: &RunEnv<'_>,
    image: &str,
    on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let cfg_map = env.config.get_all().unwrap_or_default();
    let s = Settings::from_map(&cfg_map);
    let mut result = RunResult::default();
    let out_dir = PathBuf::from(&env.book.output_folder);
    let text_model = text_model_for(&cfg_map, &s);
    let Some((model, source, probe, route)) = card_image_route(env, &s, &text_model, &mut result) else {
        return Ok(result);
    };
    let mut ctx = card_ctx(env, s, References::load(&out_dir), text_model, model, Some(route), probe);
    redraw_chapter_picture(&mut ctx, image, source, on_progress).await
}

/// [`regenerate_picture`] with the context of its image model (`source`: where the model was found, for the log).
async fn redraw_chapter_picture(
    ctx: &mut Ctx<'_>,
    image: &str,
    source: &str,
    mut on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let env = ctx.env;
    let s = ctx.s.clone();
    let out_dir = ctx.out_dir.clone();
    let model = ctx.image_model.clone();
    let name = image.replace('\\', "/").rsplit('/').next().unwrap_or("").to_string();
    let log = |level: &str, text: String| {
        env.bus.log_stage(env.job_id, &env.book.id, "interactive_images", level, "interactive_images", text, None);
    };
    let fail = |text: String| -> Result<RunResult> {
        log("error", format!("❌ Interactive Images: {}: {text}", crate::interactive_images_art::REGENERATE_IMAGE_TITLE));
        Err(anyhow!(text))
    };
    if name.to_ascii_lowercase().ends_with(".gif") {
        return fail(crate::interactive_images_art::REGENERATE_IMAGE_GIF.into());
    }
    let path = interactive_dir(&out_dir).join(&name);
    if name.is_empty() || !path.is_file() {
        return fail("the picture file is missing".into());
    }
    let (chapter_key, record) = image_record(&out_dir, &name);
    if chapter_key.is_empty() {
        return fail(format!("{name} has no record in the Interactive Images progress file"));
    }
    let scene_prompt = record.get("prompt").map(py_str).unwrap_or_default();
    if scene_prompt.trim().is_empty() {
        return fail(format!("{name} has no prompt to draw it from"));
    }
    on_progress(0, 1, 0);
    let listed = |key: &str| -> Vec<String> {
        record.get(key).and_then(Value::as_array).into_iter().flatten().map(|v| norm_space(&py_str(v))).filter(|n| !n.is_empty()).collect()
    };
    let scene = Some(listed("scene")).filter(|s| !s.is_empty()).unwrap_or_else(|| listed("characters"));
    let picked = fix_references(&out_dir, &record, ctx.max_refs);
    let ratio = match record.get("aspect_ratio").map(py_str).map(|r| r.trim().to_string()).filter(|r| !r.is_empty()) {
        Some(r) => r,
        None => image::image_dimensions(&path).map(|(w, h)| aspect_ratio_for_size(w, h)).unwrap_or_default(),
    };
    let position = ctx.chapters.iter().find(|c| c.key == chapter_key).map(|c| c.position as f64);
    let genders = if s.include_gender { character_genders(&ctx.entries, ctx.tracker.as_ref(), position) } else { HashMap::new() };
    let prompt = ctx.picture_prompt(&scene, &scene_prompt, &picked, &genders, false);
    let job = ImageJob { prompt, images: ctx.read_images(&picked), aspect: ratio.clone() };
    log(
        "info",
        format!(
            "🔄 Interactive Images: drawing {name} again with {model} ({source}), ratio {}{}",
            if ratio.is_empty() { "any" } else { ratio.as_str() },
            if picked.is_empty() { String::new() } else { format!(", {} reference image(s)", picked.len()) }
        ),
    );
    let drawn = ctx.draw(std::slice::from_ref(&job)).await;
    let mut result = std::mem::take(&mut ctx.result);
    if ctx.stopped() || !result.no_image_model.is_empty() {
        result.stopped = ctx.stopped();
        if result.stopped {
            log("info", format!("⏹ Interactive Images: drawing {name} again was stopped; the picture is unchanged"));
        }
        on_progress(0, 1, 0);
        return Ok(result);
    }
    let (data, ext) = match drawn.map(|mut v| v.pop()) {
        Ok(Some(Ok(v))) => v,
        Ok(Some(Err(e))) | Err(e) => return fail(format!("{e}; the picture is unchanged")),
        Ok(None) => return fail("no image was returned; the picture is unchanged".into()),
    };
    let data = match picture_in_own_format(data, ext, &path) {
        Ok(d) => d,
        Err(e) => return fail(format!("{e}; the picture is unchanged")),
    };
    match crate::interactive_images_art::add_picture_version(&out_dir, &name, &data) {
        Ok(index) => log("info", format!("✅ Interactive Images: {name} drawn again (version {})", index + 1)),
        Err(e) => return fail(format!("{e}; the picture is unchanged")),
    }
    result.images = 1;
    on_progress(1, 1, 0);
    Ok(result)
}

// ---------------------------------------------------------------------------------------------
// A stylesheet from the user's request (becomes a user preset)
// ---------------------------------------------------------------------------------------------

/// The request of "New from prompt": the CSS prompt (the config's, else the default) with
/// `{user_request}` (trimmed) and `{css_classes}` (the class vocabulary, one per line).
pub fn css_request_text(config: &Map<String, Value>, user_request: &str) -> String {
    let template = config
        .get("interactive_images_css_prompt")
        .and_then(Value::as_str)
        .filter(|t| !t.trim().is_empty())
        .map(String::from)
        .unwrap_or_else(|| crate::interactive_css::default_css_prompt().to_string());
    fill_placeholders(
        &template,
        &[
            ("user_request", user_request.trim().to_string()),
            ("css_classes", crate::interactive_css::class_vocabulary().join("\n")),
        ],
        &[],
    )
}

/// `generate_stylesheet`: `(css, warnings)` from the CSS prompt sent to the text model (the
/// Interactive Images text model, else the main model); the first css code block, scoped. Nothing
/// is stored: the caller saves it as a user preset unless the user cancelled.
pub async fn generate_stylesheet(
    cfg: &ConfigStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    user_request: &str,
    cancel: &CancellationToken,
) -> Result<(String, Vec<String>)> {
    if user_request.trim().is_empty() {
        return Err(anyhow!("describe the style first"));
    }
    let cfg_map = cfg.get_all().unwrap_or_default();
    let s = Settings::from_map(&cfg_map);
    let model = if s.text_model.is_empty() { cfg.get_str("model").unwrap_or_default() } else { s.text_model.clone() };
    if model.is_empty() {
        return Err(anyhow!("no text model"));
    }
    let req = CompletionRequest {
        model: model.clone(),
        messages: vec![ChatMessage { role: "user".into(), content: css_request_text(&cfg_map, user_request) }],
        temperature: Some(cfg.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32),
        max_tokens: Some(crate::tsettings::Settings::new(cfg).int("max_output_tokens", 128_000).clamp(1, u32::MAX as i64) as u32),
        ..Default::default()
    };
    let rotators = build_context_rotators(cfg, providers, KeyContext::Translation, &model);
    let res = dispatch_completion(DispatchContext {
        config: cfg,
        providers,
        rotators: &rotators,
        default_model_spec: &model,
        base_req: &req,
        max_retries: 3,
        cancel,
        soft_stop: None,
        bus: None,
        job_id: "",
        book_id: "",
        stage: "interactive_images",
        tag: "css",
        chapter_key: "css",
        allow_streaming: false,
        check_refusals: false,
        retry_truncated: false,
    })
    .await?;
    let (css, warnings) = crate::interactive_css::scope_css(&crate::interactive_css::extract_css_block(&res.response.text));
    if css.trim().is_empty() {
        return Err(anyhow!("the text model returned no CSS"));
    }
    Ok((css, warnings))
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

/// Everything a run needs from the job engine.
pub struct RunEnv<'a> {
    pub config: &'a ConfigStore,
    pub providers: &'a Arc<Mutex<ProviderRegistry>>,
    pub bus: &'a EventBus,
    pub glossary: &'a GlossaryStore,
    pub progress: &'a ProgressStore,
    pub book: &'a BookRecord,
    pub job_id: &'a str,
    pub cancel: &'a CancellationToken,
    /// The graceful Stop: requests under way are finished and kept, no other is started.
    pub soft_stop: &'a std::sync::atomic::AtomicBool,
    /// The app's data folder (GIF mode finds the downloaded ffmpeg there).
    pub data_dir: &'a Path,
}

impl RunEnv<'_> {
    /// Stop was pressed (graceful or forced): nothing new is started.
    fn stopping(&self) -> bool {
        self.cancel.is_cancelled() || self.soft_stop.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[derive(Debug, Clone, Default)]
pub struct RunResult {
    pub processed: usize,
    pub completed: usize,
    pub failed: usize,
    pub rejected: usize,
    pub skipped: usize,
    pub images: usize,
    pub gifs: usize,
    pub stopped: bool,
    pub no_image_model: String,
    pub changed_files: Vec<String>,
    pub errors: Vec<String>,
    /// The picture Expand Art style reference or Create Reference sheet drew (an absolute path; '' = none).
    pub expanded: String,
    /// Enable TTS: chapters narrated / failed.
    pub tts_done: usize,
    pub tts_failed: usize,
    /// The book should be recompiled: something changed, `interactive_images_recompile_after` is
    /// on, the run was not stopped and the output folder has a compiled EPUB / PDF.
    pub recompile: bool,
    /// Fix / Regenerate selected: the end line when pictures failed ("6 of 8 pictures fixed, 2 failed (…)").
    pub redraw_failed: String,
    /// Create reference sheet of a card's pictures: the card's status line.
    pub note: String,
}

/// A translated chapter of the book.
#[derive(Debug, Clone)]
pub struct BookChapter {
    pub key: String,
    pub position: usize,
    pub path: PathBuf,
    pub status: String,
    pub title: String,
}

impl BookChapter {
    /// Its translation is done and written (what the profile passages and Pick characters' counts read).
    pub fn translation_completed(&self) -> bool {
        self.status.starts_with("completed")
            && !matches!(self.status.as_str(), "completed_image_only" | "completed_empty")
            && self.path.is_file()
    }
}

/// Whether the output folder has a compiled EPUB or PDF.
pub fn book_compiled(output_dir: &Path) -> bool {
    std::fs::read_dir(output_dir)
        .map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_lowercase();
                n.ends_with(".epub") || n.ends_with(".pdf")
            })
        })
        .unwrap_or(false)
}

/// Parallel picture requests: the setting, or with Auto the translation's batch size when Batch
/// Translation is on (else one at a time).
pub fn image_workers(s: &Settings, batch_on: bool, batch_size: usize) -> usize {
    match s.image_workers {
        Some(n) => n.clamp(1, MAX_IMAGE_WORKERS),
        None if batch_on => batch_size.clamp(1, MAX_IMAGE_WORKERS),
        None => 1,
    }
}

/// What [`Ctx::build_references_with`] does.
struct RefOptions {
    /// The entries to work on; None = the glossary characters the settings select (a run).
    names: Option<Vec<String>>,
    /// Write the profile / draw the sheets again, also when there is one.
    regenerate: bool,
    profile: bool,
    art: bool,
    /// Auto Expand Profiles: every entry only its first sheet.
    expand: bool,
}

impl RefOptions {
    /// A run's character step: what the selected characters lack.
    fn run() -> Self {
        Self { names: None, regenerate: false, profile: true, art: true, expand: false }
    }
}

/// The character step's work: `(name, profile, art)` for each entry, and the names whose art is left out because the
/// profile gives no appearance.
fn reference_plan(
    entries: &[GEntry],
    s: &Settings,
    refs: &References,
    draws: bool,
    o: &RefOptions,
) -> (Vec<(String, bool, bool)>, Vec<String>) {
    // a card's button names its entries and draws them whatever their profile says
    let named = o.names.is_some();
    let names: Vec<String> = match &o.names {
        None => selected_reference_characters(entries, s, refs),
        Some(given) => {
            let mut seen: HashSet<String> = HashSet::new();
            given.iter().map(|n| norm_space(n)).filter(|n| !n.is_empty() && seen.insert(fold(n))).collect()
        }
    };
    let mut plan: Vec<(String, bool, bool)> = Vec::new();
    let mut no_appearance = Vec::new();
    for name in names {
        let (user, drawn) = refs.character_images(&name);
        let mut need_profile = o.profile && (o.regenerate || refs.profile_text(&name).is_empty());
        // a character without art gets every reference sheet the profile plans (its outfits and
        // accessories, up to Reference sheets per character); one with any art (yours, or sheets
        // Glossarion drew) gets none: only Add additional art adds the sheets it has not got yet
        let mut need_art = o.art && draws && (o.regenerate || run_draws_art(&user, &drawn));
        // "Not a visible thing": a run never asks again (a card's own button asks anyway)
        if !named && refs.is_not_visible(&name) {
            need_profile = false;
            need_art = false;
        }
        // a run draws no picture of a character whose profile gives no appearance
        if need_art && !need_profile && !named && skips_unspecified_art(s, refs, &name) {
            need_art = false;
            no_appearance.push(name.clone());
        }
        if need_profile || need_art {
            plan.push((name, need_profile, need_art));
        }
    }
    (plan, no_appearance)
}

/// What [`Ctx::build_references_with`] made.
#[derive(Default, Clone)]
struct RefOutcome {
    /// The entries whose profile was written.
    profiles: Vec<String>,
    /// The object entries whose profile reply was just "unspecified": marked "Not a visible thing", no sheet.
    marked: Vec<String>,
}

/// How a picture request goes out: a shared slot first (when the context shares them), then its turn in
/// the API call delay queue (PySide6: every image request through the dispatcher's slot and
/// SEND_INTERVAL_SECONDS pacing); Stop ends the wait and the request.
struct PicturePacing<'p> {
    delay: (f64, f64),
    slots: Option<&'p tokio::sync::Semaphore>,
    cancel: &'p CancellationToken,
    bus: &'p EventBus,
    job_id: &'p str,
    book_id: &'p str,
}

impl PicturePacing<'_> {
    async fn run<T>(&self, request: impl std::future::Future<Output = Result<T>>) -> Result<T> {
        let _slot = match self.slots {
            Some(slots) => tokio::select! {
                _ = self.cancel.cancelled() => return Err(anyhow!(STOPPED)),
                permit = slots.acquire() => Some(permit.map_err(|_| anyhow!(STOPPED))?),
            },
            None => None,
        };
        let (_turn, wait) = crate::dispatch::reserve_api_call_turn("interactive_images", self.delay)?;
        if !wait.is_zero() {
            self.bus.log_stage(
                self.job_id,
                self.book_id,
                "interactive_images",
                "info",
                "pacing",
                format!("⏱️ Interactive Images: sending the picture request in {:.1}s (API call delay)…", wait.as_secs_f64()),
                None,
            );
            tokio::select! {
                _ = self.cancel.cancelled() => return Err(anyhow!(STOPPED)),
                _ = tokio::time::sleep(wait) => {}
            }
        }
        tokio::select! {
            _ = self.cancel.cancelled() => Err(anyhow!(STOPPED)),
            r = request => r,
        }
    }
}

struct Ctx<'a> {
    env: &'a RunEnv<'a>,
    s: Settings,
    out_dir: PathBuf,
    text_model: String,
    image_model: String,
    rotators: ContextRotators,
    temperature: f32,
    max_tokens: u32,
    http: reqwest::Client,
    route: Option<ImageRoute>,
    probe_pending: bool,
    workers: usize,
    entries: Vec<GEntry>,
    refs: References,
    names: Vec<String>,
    name_map: Vec<(String, String)>,
    /// The Relations & Gender Tracker (read for each chapter's confident genders).
    tracker: Option<Value>,
    matcher: MentionMatcher,
    skip_unmentioned: bool,
    max_refs: usize,
    budget: usize,
    /// The classes the planner may assign (the active style's, empty while styles are off).
    css_classes: Vec<String>,
    progress: Value,
    result: RunResult,
    /// GIF mode: what each chapter gets, the video model and its key pool, the downloaded ffmpeg.
    media_plan: HashMap<String, crate::interactive_gifs::ChapterMedia>,
    video_model: String,
    video_rotators: Option<ContextRotators>,
    ffmpeg: Option<PathBuf>,
    /// Auto Expand Profiles: the entries (folded names) already made or tried this run; a failed one is not tried
    /// again, the pictures that need it go on without it.
    expanded: HashSet<String>,
    /// The book's chapters (the passages a profile is written from).
    chapters: Vec<BookChapter>,
    /// false: `refs` is a copy (one of several art versions drawn at once): nothing is saved and no
    /// version recorded; the caller files the result.
    persist: bool,
    /// The picture request slots shared with other contexts drawing at once (the versions of Regenerate
    /// art ▾): every request takes one, so all of them together stay within the image workers (Batch
    /// Translation off: one at a time; on: Batch Size). None: this context's own `workers` limit only.
    image_slots: Option<Arc<tokio::sync::Semaphore>>,
    /// Called as each entry of a card job ends (true: it got what was asked), its result saved.
    on_entry: Option<&'a (dyn Fn(bool) + Sync)>,
    /// What the last profile step made (also when it was stopped).
    profile_step: RefOutcome,
}

impl Ctx<'_> {
    fn entry_ended(&self, ok: bool) {
        if let Some(on_entry) = self.on_entry {
            on_entry(ok);
        }
    }

    fn log(&self, level: &str, text: impl Into<String>) {
        self.env
            .bus
            .log_stage(self.env.job_id, &self.env.book.id, "interactive_images", level, "interactive_images", text, None);
    }

    fn save_progress(&self) {
        if let Err(e) = write_json_atomic(&progress_path(&self.out_dir), &self.progress) {
            self.log("warn", format!("⚠️ Interactive Images: could not save the progress file: {e}"));
        }
    }

    fn set_entry(&mut self, key: &str, entry: Value) {
        self.progress["chapters"][key] = entry;
        self.save_progress();
    }

    fn set_status(&mut self, key: &str, status: &str, error: &str) {
        let chapters = &mut self.progress["chapters"];
        if !chapters.get(key).map(|v| v.is_object()).unwrap_or(false) {
            chapters[key] = json!({});
        }
        chapters[key]["status"] = json!(status);
        chapters[key]["error"] = json!(error);
        self.save_progress();
    }

    fn entry(&self, ch: &BookChapter, status: &str, html: &str, images: Vec<Value>, classes: Vec<Value>, error: &str) -> Value {
        json!({
            "chapter": ch.position,
            "status": status,
            "source_hash": visible_text_hash(html),
            "built_at": chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
            "text_model": self.text_model,
            "image_model": self.image_model,
            "images": images,
            "classes": classes,
            "error": error,
        })
    }

    fn stopped(&self) -> bool {
        self.env.cancel.is_cancelled()
    }

    fn set_tts(&mut self, key: &str, record: Value) {
        if !self.progress.get("tts").map(Value::is_object).unwrap_or(false) {
            self.progress["tts"] = json!({});
        }
        self.progress["tts"][key] = record;
        self.save_progress();
    }

    /// A stopped narration: its `in_progress` record goes, so the next run picks the chapter up.
    fn clear_tts_in_progress(&mut self, key: &str) {
        let in_progress = self.progress["tts"].get(key).and_then(|r| r.get("tts_status")).and_then(Value::as_str)
            == Some(TTS_IN_PROGRESS);
        if in_progress {
            if let Some(m) = self.progress["tts"].as_object_mut() {
                m.remove(key);
            }
            self.save_progress();
        }
    }

    /// `_narrate_chapter`: one chapter's narration file and player. `Ok("done" / "failed" /
    /// "skipped")`; `Err` only for the stop. A failure is recorded and never touches the
    /// chapter's image status.
    async fn narrate_chapter(&mut self, ch: &BookChapter, turn: usize, http: &reqwest::Client, retries: u32) -> Result<&'static str> {
        match self.narrate_inner(ch, turn, http, retries).await {
            Ok(o) => Ok(o),
            Err(_) if self.stopped() => {
                self.clear_tts_in_progress(&ch.key);
                Err(anyhow!(STOPPED))
            }
            Err(e) => {
                self.log("warn", format!("⚠️ {}: TTS failed: {e}", ch.key));
                self.set_tts(&ch.key, tts_record(TTS_FAILED, "", &e.to_string()));
                Ok("failed")
            }
        }
    }

    async fn narrate_inner(&mut self, ch: &BookChapter, turn: usize, http: &reqwest::Client, retries: u32) -> Result<&'static str> {
        use glossarion_extras::tts;
        {
            let original = std::fs::read_to_string(&ch.path)?;
            let base = strip_injections(&original);
            let text = crate::audio_output::html_to_tts_text(&base);
            if text.trim().is_empty() {
                self.set_tts(&ch.key, tts_record(TTS_NO_TTS, "", ""));
                return Ok("skipped");
            }
            let stem = audio_stem(ch.position);
            let folder = audio_dir(&self.out_dir);
            let existing = chapter_audio_on_disk(&self.out_dir, ch.position);
            let resumed = existing.is_some();
            let name = match existing {
                Some(name) => name,
                None => {
                    self.set_tts(&ch.key, tts_record(TTS_IN_PROGRESS, "", ""));
                    if self.stopped() {
                        return Err(anyhow!(STOPPED));
                    }
                    let cfg = self.env.config.get_all().unwrap_or_default();
                    let setup = tts::resolve_setup(&cfg, turn).map_err(|e| anyhow!(e))?;
                    let ext = tts::preferred_extension(&setup);
                    let pieces = tts::split_tts_text(&text, CHAPTER_CHUNK_CHARS, false);
                    if pieces.len() > 1 && !JOINABLE_EXTENSIONS.contains(&ext) {
                        let error = format!(
                            "this chapter needs {} TTS requests and only MP3 or WAV parts can be joined; set the TTS audio format to mp3",
                            pieces.len()
                        );
                        self.set_tts(&ch.key, tts_record(TTS_FAILED, "", &error));
                        self.log("warn", format!("⚠️ {}: TTS failed: {error}", ch.key));
                        return Ok("failed");
                    }
                    let mut blobs = Vec::new();
                    let mut written_ext = String::new();
                    for piece in &pieces {
                        if self.stopped() {
                            return Err(anyhow!(STOPPED));
                        }
                        let audio = tokio::select! {
                            _ = self.env.cancel.cancelled() => return Err(anyhow!(STOPPED)),
                            r = tts::synthesize(http, &setup, piece, None, None, retries) => r?,
                        };
                        if written_ext.is_empty() {
                            written_ext = audio.ext.to_string();
                        }
                        blobs.push(audio.bytes);
                    }
                    let expected = if AUDIO_EXTENSIONS.contains(&written_ext.as_str()) { written_ext.clone() } else { ext.to_string() };
                    let (data, kind) = join_audio_parts(&blobs, &expected)?;
                    if data.is_empty() {
                        return Err(anyhow!("empty audio"));
                    }
                    let real_ext = if kind.is_empty() { expected } else { kind };
                    let name = format!("{stem}.{real_ext}");
                    std::fs::create_dir_all(&folder)?;
                    write_bytes_atomic(&folder.join(&name), &data)?;
                    name
                }
            };
            let latest = apply_audio(&original, &audio_src(&name));
            if let Err(hint) = check_text_unchanged(&original, &latest) {
                return Err(anyhow!("the narration player would change the text ({hint})"));
            }
            if latest != original {
                write_text_atomic(&ch.path, &latest)?;
            }
            let rel = format!("{AUDIO_SUBFOLDER}/{name}");
            self.set_tts(&ch.key, tts_record(TTS_COMPLETED, &rel, ""));
            self.log("info", format!("🔊 {}: narration {} as {name}", ch.key, if resumed { "reused" } else { "saved" }));
            Ok("done")
        }
    }

    /// `_tts_pass`: narrate the translated chapters (an existing narration file is reused).
    async fn tts_pass(&mut self, chapters: &[BookChapter]) {
        let cfg = self.env.config.get_all().unwrap_or_default();
        if let Err(e) = glossarion_extras::tts::resolve_setup(&cfg, 0) {
            self.log("warn", format!("⚠️ Interactive Images TTS: {e}"));
            self.result.errors.push("no TTS provider".into());
            return;
        }
        let todo: Vec<&BookChapter> = chapters.iter().filter(|c| c.translation_completed()).collect();
        if todo.is_empty() {
            return;
        }
        self.log("info", format!("🔊 Interactive Images TTS: {} chapter(s) through the Audio / TTS key pool", todo.len()));
        let retries = self.env.config.get_u64_any(&["max_retries"], 7).clamp(1, 10) as u32;
        let http = self.http.clone();
        for (turn, ch) in todo.into_iter().enumerate() {
            if self.env.stopping() {
                self.result.stopped = true;
                break;
            }
            match self.narrate_chapter(ch, turn, &http, retries).await {
                Ok("done") => {
                    self.result.tts_done += 1;
                    if !self.result.changed_files.contains(&ch.key) {
                        self.result.changed_files.push(ch.key.clone());
                    }
                }
                Ok("failed") => self.result.tts_failed += 1,
                Ok(_) => {}
                Err(_) => {
                    self.result.stopped = true;
                    break;
                }
            }
        }
        if self.stopped() {
            self.result.stopped = true;
        }
        self.log(
            "info",
            format!(
                "🔊 Interactive Images TTS done: {} narrated, {} failed",
                self.result.tts_done, self.result.tts_failed
            ),
        );
    }

    /// One text request through the shared dispatcher (every provider, key pool and retry).
    async fn ask(&self, prompt: &str, images: Vec<ImageAttachment>, tag: &str) -> Result<String> {
        let req = CompletionRequest {
            model: self.text_model.clone(),
            messages: vec![ChatMessage { role: "user".into(), content: prompt.to_string() }],
            temperature: Some(self.temperature),
            max_tokens: Some(self.max_tokens),
            images,
            ..Default::default()
        };
        let res = dispatch_completion(DispatchContext {
            config: self.env.config,
            providers: self.env.providers,
            rotators: &self.rotators,
            default_model_spec: &self.text_model,
            base_req: &req,
            max_retries: 3,
            cancel: self.env.cancel,
            soft_stop: None,
            bus: Some(self.env.bus),
            job_id: self.env.job_id,
            book_id: &self.env.book.id,
            stage: "interactive_images",
            tag,
            chapter_key: tag,
            allow_streaming: false,
            check_refusals: false,
            retry_truncated: false,
        })
        .await?;
        Ok(res.response.text)
    }

    /// GIF mode's video request (PySide6's video client: `_force_video_output_mode`, the clip length
    /// and resolution of GIF mode, the picture's ratio as the video aspect). The clip the model returns
    /// is moved into `Interactive_Images/videos/<stem>.<ext>`.
    async fn request_clip(&self, job: &ImageJob, stem: &str, tag: &str) -> Result<PathBuf> {
        let videos = crate::interactive_gifs::videos_dir(&self.out_dir);
        std::fs::create_dir_all(&videos)?;
        let mut settings: std::collections::BTreeMap<String, String> = [
            ("video_output_mode", "1".to_string()),
            ("image_output_mode", "0".to_string()),
            ("force_video_output_mode", "1".to_string()),
            ("nanogpt_video_duration", format!("{}s", self.s.video_duration)),
            ("nanogpt_video_resolution", self.s.video_resolution.clone()),
            ("media_output_dir", videos.to_string_lossy().into_owned()),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let aspect = crate::interactive_gifs::video_aspect(&job.aspect);
        if !aspect.is_empty() {
            settings.insert("nanogpt_video_aspect_ratio".into(), aspect);
        }
        let req = CompletionRequest {
            model: self.video_model.clone(),
            messages: vec![ChatMessage { role: "user".into(), content: job.prompt.clone() }],
            temperature: Some(self.temperature),
            max_tokens: Some(self.max_tokens),
            images: job
                .images
                .iter()
                .take(1)
                .map(|(mime, data)| ImageAttachment { mime: mime.clone(), data_b64: b64(data) })
                .collect(),
            provider_settings: settings,
            ..Default::default()
        };
        let rotators = self.video_rotators.as_ref().unwrap_or(&self.rotators);
        let res = dispatch_completion(DispatchContext {
            config: self.env.config,
            providers: self.env.providers,
            rotators,
            default_model_spec: &self.video_model,
            base_req: &req,
            max_retries: 3,
            cancel: self.env.cancel,
            soft_stop: None,
            bus: Some(self.env.bus),
            job_id: self.env.job_id,
            book_id: &self.env.book.id,
            stage: "interactive_images",
            tag,
            chapter_key: tag,
            allow_streaming: false,
            check_refusals: false,
            retry_truncated: false,
        })
        .await?;
        let source = glossarion_providers::media_output::generated_media_path(&res.response.text).ok_or_else(|| {
            anyhow!("the video model returned no video: {}", res.response.text.chars().take(200).collect::<String>())
        })?;
        let ext = source.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_else(|| "mp4".into());
        let target = videos.join(format!("{stem}.{ext}"));
        if source != target {
            let _ = std::fs::remove_file(&target);
            if std::fs::rename(&source, &target).is_err() {
                std::fs::copy(&source, &target)?;
                let _ = std::fs::remove_file(&source);
            }
        }
        Ok(target)
    }

    /// GIF mode's `make_clip`: the clip (a kept clip of an earlier run whose GIF could not be made,
    /// else a new video request), kept in `videos/`, converted to the GIF the chapter embeds. Fills
    /// `record` (`file` = the GIF, `video` = the kept clip, `media` = `gif`).
    async fn make_clip(&self, ch: &BookChapter, k: usize, job: &ImageJob, record: &mut Map<String, Value>) -> Result<String> {
        let stem = image_filename(ch.position, k, "gif").trim_end_matches(".gif").to_string();
        let folder = interactive_dir(&self.out_dir);
        let name = format!("{stem}.gif");
        let target = folder.join(&name);
        let video = match crate::interactive_gifs::kept_clip(&self.out_dir, &stem, &target) {
            Some(v) => {
                let rel = crate::interactive_gifs::video_relpath(&v.file_name().unwrap_or_default().to_string_lossy());
                self.log("info", format!("♻️ {}: reusing the kept clip {rel}", ch.key));
                v
            }
            None => self.request_clip(job, &stem, &ch.key).await?,
        };
        let video_rel = crate::interactive_gifs::video_relpath(&video.file_name().unwrap_or_default().to_string_lossy());
        record.insert("media".into(), json!("gif"));
        record.insert("video".into(), json!(video_rel));
        record.insert("duration".into(), json!(self.s.video_duration));
        record.insert("resolution".into(), json!(self.s.video_resolution));
        if self.stopped() {
            return Err(anyhow!(STOPPED));
        }
        let ffmpeg = self.ffmpeg.clone().ok_or_else(|| anyhow!(crate::ffmpeg_deps::NOT_INSTALLED))?;
        let (resolution, cancel) = (self.s.video_resolution.clone(), self.env.cancel.clone());
        let (v, t) = (video.clone(), target.clone());
        let converted = tokio::task::spawn_blocking(move || {
            let lines = Mutex::new(Vec::new());
            let r = crate::interactive_gifs::video_to_gif(&ffmpeg, &v, &t, &resolution, Some(&cancel), &|l| {
                if let Ok(mut g) = lines.lock() {
                    g.push(l);
                }
            });
            (r, lines.into_inner().unwrap_or_default())
        })
        .await
        .map_err(|e| anyhow!("the GIF conversion stopped: {e}"))?;
        let (result, lines) = converted;
        for line in lines {
            self.log("info", line);
        }
        let info = match result {
            Ok(info) => info,
            Err(e) => {
                if self.stopped() {
                    return Err(anyhow!(STOPPED));
                }
                self.log("warn", format!("⚠️ {}: the clip is kept as {video_rel} but the GIF could not be made ({e})", ch.key));
                return Err(e);
            }
        };
        for other in chapter_images_on_disk(&self.out_dir, ch.position) {
            if other != name && other.rsplit_once('.').map(|(s, _)| s) == Some(stem.as_str()) {
                let _ = std::fs::remove_file(folder.join(&other)); // an earlier still image of this slot
            }
        }
        record.insert("file".into(), json!(name));
        record.insert("status".into(), json!("completed"));
        self.log(
            "info",
            format!(
                "🎞 {}: GIF {k} saved as {name} ({} frames, {} KB); the video is kept as {video_rel}",
                ch.key,
                info.frames,
                info.bytes / 1024
            ),
        );
        Ok(name)
    }

    /// The picture requests of `jobs`, at most `workers` at once. `Err` = the run stops (Stop, or
    /// the text model tried for pictures returned none on its first request).
    async fn draw(&mut self, jobs: &[ImageJob]) -> Result<Vec<Result<(Vec<u8>, &'static str)>>> {
        let mut out: Vec<_> = jobs.iter().map(|_| Err(anyhow!("no image was returned"))).collect();
        self.draw_each(jobs, false, &mut |_, i, r| out[i] = r).await?;
        Ok(out)
    }

    /// [`Ctx::draw`] that hands over each picture as soon as it is there (`on_picture(self, index in jobs, picture)`),
    /// so what is finished is kept whatever ends the rest. `graceful`: the graceful Stop starts no further request
    /// (without it the pictures of a chapter are finished).
    async fn draw_each(
        &mut self,
        jobs: &[ImageJob],
        graceful: bool,
        on_picture: &mut (dyn FnMut(&Self, usize, Result<(Vec<u8>, &'static str)>) + Send),
    ) -> Result<()> {
        let Some(route) = self.route.clone() else {
            for i in 0..jobs.len() {
                on_picture(self, i, Err(anyhow!("no image model")));
            }
            return Ok(());
        };
        let env = self.env;
        let mut first_done = 0;
        // every picture request keeps the API call delay range (the dispatcher's queue) and, drawn with
        // other contexts at once, takes one of their shared slots
        let delay = crate::dispatch::global_delay_range(self.env.config);
        let slots = self.image_slots.clone();
        let pacing = PicturePacing { delay, slots: slots.as_deref(), cancel: self.env.cancel, bus: self.env.bus, job_id: self.env.job_id, book_id: &self.env.book.id };
        if self.probe_pending && !jobs.is_empty() && !(graceful && env.stopping()) {
            let first = pacing
                .run(request_image(&self.http, &route, &self.s.image_system_prompt, &jobs[0], &self.s.resolution, self.temperature))
                .await;
            if self.stopped() {
                return Err(anyhow!(STOPPED));
            }
            match first {
                Ok(v) => {
                    self.probe_pending = false;
                    self.log("info", format!("ℹ️ Interactive Images: {} returned a picture; it keeps drawing", self.image_model));
                    on_picture(self, 0, Ok(v));
                }
                Err(e) => {
                    let message = format!(
                        "the text model {} was tried for pictures (it is not known to draw them) and its first image request returned no image ({e}). Set an Image model (Interactive Images settings or the Image Gen / Edit pool), or set images per chapter to 0.",
                        self.image_model
                    );
                    self.log("error", format!("❌ Interactive Images: {message}"));
                    self.result.errors.push("no image model".into());
                    self.result.no_image_model = message;
                    return Err(anyhow!(STOPPED));
                }
            }
            first_done = 1;
        }
        let http = &self.http;
        let route = &route;
        let system = self.s.image_system_prompt.as_str();
        let resolution = self.s.resolution.as_str();
        let temperature = self.temperature;
        let pacing = &pacing;
        // the futures are collected first: a stream holding the closure is not Send for tokio::spawn
        let requests: Vec<_> = jobs
            .iter()
            .enumerate()
            .skip(first_done)
            .map(|(i, job)| async move {
                if graceful && env.stopping() {
                    return (i, Err(anyhow!(STOPPED)));
                }
                (i, pacing.run(request_image(http, route, system, job, resolution, temperature)).await)
            })
            .collect();
        let mut running = futures::stream::iter(requests).buffer_unordered(self.workers.max(1));
        while let Some((i, picture)) = running.next().await {
            on_picture(self, i, picture);
        }
        drop(running);
        if self.stopped() || (graceful && env.stopping()) {
            return Err(anyhow!(STOPPED));
        }
        Ok(())
    }

    /// A chapter picture's request text: the image prompt (GIF mode: the GIF prompt) with the scene, its characters
    /// (with their confident genders), the art style, the relevant glossary entries, the characters' profiles and the
    /// reference list of `picked`. The chapter build and Regenerate image both use it.
    fn picture_prompt(
        &self,
        scene: &[String],
        scene_prompt: &str,
        picked: &[(Option<String>, String)],
        genders: &HashMap<String, String>,
        gif_mode: bool,
    ) -> String {
        let characters = scene.iter().map(|n| format_character(n, genders.get(n), &self.s)).collect::<Vec<_>>().join(", ");
        let mut values: Vec<(&str, String)> = Vec::new();
        if gif_mode {
            values.push(("duration", self.s.video_duration.clone()));
        }
        values.extend([
            ("scene_prompt", scene_prompt.to_string()),
            ("characters", characters),
            ("art_style", self.s.art_style.clone()),
            ("glossary_entries", relevant_glossary_entries_text(&self.entries, scene, scene_prompt, &self.s)),
            ("character_profiles", character_profiles_text(&self.refs, scene, &self.s)),
            ("reference_list", reference_list_text(picked, &self.s.reference_line, &self.s.placeholder_text("style_reference"))),
        ]);
        let template = if gif_mode { &self.s.gif_prompt } else { &self.s.image_prompt };
        fill_placeholders(template, &values, &LINE_DROP_PLACEHOLDERS)
    }

    fn read_images(&self, picked: &[(Option<String>, String)]) -> Vec<(String, Vec<u8>)> {
        let folder = interactive_dir(&self.out_dir);
        picked
            .iter()
            .filter_map(|(_, rel)| {
                let full = folder.join(rel);
                std::fs::read(&full).ok().map(|b| (mime_for(&full).to_string(), b))
            })
            .collect()
    }

    /// The characters first: a selected character without a profile / reference picture gets them
    /// now, so this run's pictures already use them. A failure is that character's.
    async fn build_references(&mut self, chapters: &[BookChapter]) -> Result<()> {
        self.build_references_with(chapters, &RefOptions::run()).await.map(|_| ())
    }

    /// What [`Ctx::build_references_with`] does for `o`: `(name, its profile, its art)`, and the entries a run draws no
    /// picture of because their profile gives no appearance.
    fn reference_plan(&self, o: &RefOptions) -> (Vec<(String, bool, bool)>, Vec<String>) {
        reference_plan(&self.entries, &self.s, &self.refs, self.route.is_some(), o)
    }

    /// [`Ctx::build_references`] for the names and steps of `o`: a run (the selected characters, what they lack),
    /// a card's Generate profile / Generate art (named entries, made again), or Auto Expand Profiles (named
    /// entries without a picture; every entry only its first sheet). A glossary entry that is not a character gets
    /// the object profile prompt and the object sheet prompt; a profile reply of just "unspecified" marks it
    /// "Not a visible thing" (no sheet), and a run that names no entries never asks a marked entry again.
    async fn build_references_with(&mut self, chapters: &[BookChapter], o: &RefOptions) -> Result<RefOutcome> {
        let mut outcome = RefOutcome::default();
        // profiles saved before the "type" field get theirs (Character / Object / Other)
        let guard = references_lock();
        self.refs.reload(&self.out_dir);
        if migrate_profile_types(&mut self.refs, &self.entries, &self.s.entry_types) {
            if let Err(e) = self.refs.save(&self.out_dir) {
                self.log("warn", format!("⚠️ Interactive Images: could not save references.json: {e}"));
            }
        }
        drop(guard);
        let named = o.names.is_some();
        let (plan, no_appearance) = self.reference_plan(o);
        for name in no_appearance {
            self.log("info", format!("👤 Interactive Images: no reference image of {name}: the profile gives no appearance"));
        }
        if plan.is_empty() {
            return Ok(outcome);
        }
        self.log(
            "info",
            format!(
                "👤 Interactive Images: {} character(s) to do ({} profile(s), {} reference image(s))",
                plan.len(),
                plan.iter().filter(|p| p.1).count(),
                plan.iter().filter(|p| p.2).count()
            ),
        );
        let genders = if self.s.include_gender {
            character_genders(&self.entries, self.tracker.as_ref(), None)
        } else {
            HashMap::new()
        };

        // profiles: the text model writes each from the paragraphs that mention the character
        let wanted: Vec<String> = plan.iter().filter(|p| p.1).map(|p| p.0.clone()).collect();
        if !wanted.is_empty() {
            let index = SpellingIndex::new(&self.entries);
            let spellings: Vec<(String, Vec<String>)> = wanted.iter().map(|n| (n.clone(), index.spellings(n))).collect();
            let texts = chapters
                .iter()
                .filter(|c| c.translation_completed())
                .filter_map(|c| std::fs::read_to_string(&c.path).ok());
            let narrator = self.refs.narrator_name();
            let passages =
                find_passages(texts, &spellings, self.s.profile_max_passages, self.budget / 2, narrator.as_deref());
            let requests: Vec<(String, String, Vec<ImageAttachment>)> = wanted
                .iter()
                .map(|name| {
                    let entry_text = profile_entry_text_of(&index.entries_of(name), name, &self.s);
                    let narrator_text =
                        if self.refs.is_narrator(name) { narrator_line_text(&self.s, name) } else { String::new() };
                    let found = passages.get(name).map(|v| v.as_slice()).unwrap_or(&[]);
                    let prompt = if is_object_entry(&self.entries, name, &self.s.entry_types) {
                        // not a character: what the object looks like (a reply of "unspecified" = not a visible thing)
                        object_profile_request_text(&self.s, name, &entry_text, found)
                    } else {
                        profile_request_text(
                            &self.s,
                            name,
                            &entry_text,
                            &gender_line_text(genders.get(name), &self.s),
                            found,
                            &narrator_text,
                        )
                    };
                    // the user's own pictures of the character go with the same prompt
                    let (user, _) = self.refs.character_images(name);
                    let picked: Vec<(Option<String>, String)> =
                        user.into_iter().take(self.s.max_references).map(|p| (None, p)).collect();
                    let images = self
                        .read_images(&picked)
                        .into_iter()
                        .map(|(mime, b)| ImageAttachment { mime, data_b64: b64(&b) })
                        .collect();
                    (name.clone(), prompt, images)
                })
                .collect();
            // each reply is saved as it arrives, so a Stop keeps the finished ones (`refs` is out of `self` meanwhile)
            let mut refs = std::mem::take(&mut self.refs);
            let known = refs.profiles.len();
            let this = &*self;
            let futures: Vec<_> = requests.into_iter().map(
                |(name, prompt, images)| async move {
                    if this.env.stopping() {
                        return (name, Err(anyhow!(STOPPED)));
                    }
                    let tag = format!("profile:{name}");
                    let reply = if images.is_empty() {
                        this.ask(&prompt, Vec::new(), &tag).await
                    } else {
                        match this.ask(&prompt, images, &tag).await {
                            Ok(r) => Ok(r),
                            Err(_) if this.stopped() => Err(anyhow!(STOPPED)),
                            Err(e) => {
                                this.log("warn", format!("⚠️ Interactive Images: the text model did not take the pictures of {name} ({e}); asking for the profile without them"));
                                this.ask(&prompt, Vec::new(), &tag).await
                            }
                        }
                    };
                    (name, reply)
                },
            ).collect();
            let mut replies = futures::stream::iter(futures).buffer_unordered(self.workers.max(1));
            while let Some((name, reply)) = replies.next().await {
                if reply.as_ref().is_err_and(|e| this.stopped() || e.to_string() == STOPPED) {
                    continue;
                }
                let guard = references_lock();
                refs.reload(&this.out_dir);
                let object = is_object_entry(&this.entries, &name, &this.s.entry_types);
                // the profile's type: Character by the glossary type (the model is not asked), else the reply's
                // Object or Other
                let mut kind = TYPE_CHARACTER;
                let mut ok = false;
                if let Ok(r) = &reply {
                    let (k, comment) =
                        if object { parse_object_type_reply(r) } else { (TYPE_CHARACTER, String::new()) };
                    kind = k;
                    if kind == TYPE_OTHER {
                        // not something that can be seen (a surname, a title, a concept): no profile, no sheet,
                        // never asked again until the mark is cleared; its glossary line stays text, its comment kept
                        refs.set_not_visible_with_comment(&name, &comment);
                        outcome.marked.push(name.clone());
                        let note = if comment.is_empty() { String::new() } else { format!(" ({comment})") };
                        this.log("info", format!("👤 Interactive Images: {name} is not a visible thing: no profile and no reference image{note}"));
                        ok = true;
                    }
                }
                if kind != TYPE_OTHER {
                    match reply.map(|r| with_profile_type(&normalize_profile_reply(&r), kind)) {
                        Ok(text) if !text.is_empty() => {
                            refs.set_profile(&name, &text);
                            if object {
                                // it was asked again and is a thing after all
                                refs.set_not_visible(&name, false);
                            }
                            outcome.profiles.push(name.clone());
                            ok = true;
                            let n = passages.get(&name).map(|v| v.len()).unwrap_or(0);
                            this.log("info", format!("👤 Interactive Images: profile of {name} written ({n} passage(s))"));
                        }
                        Ok(_) => this.log("warn", format!("⚠️ Interactive Images: profile of {name} failed: the text model returned no profile")),
                        Err(e) => this.log("warn", format!("⚠️ Interactive Images: profile of {name} failed: {e}")),
                    }
                }
                if let Err(e) = refs.save(&this.out_dir) {
                    this.log("warn", format!("⚠️ Interactive Images: could not save references.json: {e}"));
                }
                drop(guard);
                if kind == TYPE_OTHER || plan.iter().any(|(n, _, art)| *n == name && !*art) {
                    this.entry_ended(ok);
                }
            }
            drop(replies);
            // the new ones in the order asked for, not the order the replies came in
            let place = |name: &String| wanted.iter().position(|w| fold(w) == fold(name));
            let guard = references_lock();
            refs.reload(&this.out_dir);
            if refs.profiles.len() > known {
                refs.profiles[known..].sort_by_key(|(n, _)| place(n));
            }
            self.refs = refs;
            if let Err(e) = self.refs.save(&self.out_dir) {
                self.log("warn", format!("⚠️ Interactive Images: could not save references.json: {e}"));
            }
            drop(guard);
            self.profile_step = outcome.clone();
            if self.env.stopping() {
                return Err(anyhow!(STOPPED));
            }
        }

        // reference pictures: the image model draws each from the reference prompt
        let mut art: Vec<String> = Vec::new();
        for (name, need_profile, need_art) in &plan {
            if !*need_art {
                continue;
            }
            // "Not a visible thing" (the profile reply just said so): no sheet
            if outcome.marked.contains(name) {
                continue;
            }
            // a profile written just now may give no appearance either
            if *need_profile && !named && skips_unspecified_art(&self.s, &self.refs, name) {
                self.log("info", format!("👤 Interactive Images: no reference image of {name}: the profile gives no appearance"));
                self.entry_ended(outcome.profiles.contains(name));
                continue;
            }
            art.push(name.clone());
        }
        if !art.is_empty() {
            let limit = effective_reference_count(&self.image_model, self.s.max_references);
            // a run draws only characters with no art at all: one Generate art step each
            let job = SheetJob::Fresh { regenerate: o.regenerate, expand: o.expand };
            self.draw_sheets(&art, limit, None, &job).await?;
        }
        Ok(outcome)
    }

    /// The art style picture of each drawing (`names`: its character; a name comes once per version of Regenerate art ▾),
    /// decided before anything is drawn (empty: the setting is None, its picture is missing, or the book has art-style
    /// images of its own). With Expanded reference the ticked pictures take turns, one per drawing; the turn goes on
    /// from the last job (kept in references.json).
    fn plan_styles(&mut self, names: &[String]) -> Vec<String> {
        let source = PathBuf::from(&self.env.book.source_path);
        if names.is_empty() || !self.refs.style.is_empty() {
            return Vec::new();
        }
        let rotate = self.s.style_reference == STYLE_REFERENCE_EXPANDED;
        let pictures: Vec<PathBuf> = if rotate {
            expanded_pictures(&self.s.style_reference_expanded)
        } else {
            style_reference_original(&self.s, Some(&self.out_dir), &self.refs, Some(&source)).into_iter().collect()
        };
        if pictures.is_empty() {
            return Vec::new();
        }
        if !rotate {
            self.log(
                "info",
                format!(
                    "🎨 Interactive Images: art style reference {} is attached to the reference images",
                    style_reference_label(&self.s.style_reference)
                ),
            );
        }
        let mut turn = 0;
        if rotate {
            let _guard = references_lock();
            self.refs.reload(&self.out_dir);
            turn = self.refs.style_turn();
            self.refs.extra.insert(STYLE_TURN_KEY.into(), json!(turn.wrapping_add(names.len())));
            if let Err(e) = self.refs.save(&self.out_dir) {
                self.log("warn", format!("⚠️ Interactive Images: could not save references.json: {e}"));
            }
        }
        let mut plan = Vec::with_capacity(names.len());
        for (i, name) in names.iter().enumerate() {
            let picture = &pictures[turn.wrapping_add(i) % pictures.len()];
            if rotate {
                let file = picture.file_name().unwrap_or_default().to_string_lossy();
                self.log("info", format!("🎨 Interactive Images: art style reference of {name}: {file}"));
            }
            plan.push(style_reference_to_send(&self.s, picture.clone()).to_string_lossy().into_owned());
        }
        plan
    }

    /// The reference sheets of `names` ([`sheet_plan`], up to Reference sheets per character): the
    /// first one of each from the art-style reference, then each sheet from the sheet it is drawn
    /// from (the plan's, or the one you chose with Regenerate sheet from…), a level at a time. The
    /// sheets of one level (of every character) are requested together through the image workers (in
    /// parallel with batch mode, else one at a time); a sheet already drawn is kept. With
    /// [`SheetJob::Regenerate`] only the named drawn sheets are drawn again, each keeping its name and
    /// place. Each character's drawing is one step of its art undo / redo, also when stopped; the
    /// pictures it replaced go to the art history folder (PySide6 runner `_draw_sheets`). `styles`: each character's art
    /// style picture when it is decided already (None: [`Ctx::plan_styles`] of the characters whose first sheet is drawn).
    async fn draw_sheets(&mut self, names: &[String], limit: usize, styles: Option<&StylePlan>, job: &SheetJob) -> Result<()> {
        let mut todo: Vec<SheetTodo> = {
            let texts: Vec<String> = {
                let index = SpellingIndex::new(&self.entries);
                names.iter().map(|name| index.entry_text(name, &self.s)).collect()
            };
            let mut todo = Vec::new();
            for (name, entry_text) in names.iter().zip(texts) {
                let item = match job {
                    SheetJob::Plan(label) => self.plan_todo(name, entry_text, label, false, false),
                    SheetJob::Fresh { regenerate, expand } => {
                        let had_art = self.refs.has_sheets(name);
                        let label = if *regenerate && had_art {
                            crate::interactive_images_art::ART_STEP_REGENERATE
                        } else {
                            crate::interactive_images_art::ART_STEP_GENERATE
                        };
                        self.plan_todo(name, entry_text, label, *regenerate, *expand)
                    }
                    SheetJob::Regenerate(targets) => self.regenerate_todo(name, entry_text, targets),
                };
                todo.push(item);
            }
            todo
        };
        if self.persist && todo.iter().any(|item| item.parents_changed) {
            let _guard = references_lock();
            if let Err(e) = self.refs.save(&self.out_dir) {
                self.log("warn", format!("⚠️ Interactive Images: could not save references.json: {e}"));
            }
        }
        let planned = match styles {
            Some(_) => StylePlan::new(),
            None if limit == 0 => StylePlan::new(),
            None => {
                let first: Vec<String> = todo.iter().filter(|item| item.draws_first()).map(|item| item.name.clone()).collect();
                let pictures = self.plan_styles(&first);
                first.into_iter().zip(pictures).collect()
            }
        };
        for item in &mut todo {
            item.style = styles.unwrap_or(&planned).get(&item.name).cloned();
        }
        let known = self.refs.characters.len();
        let outcome = self.draw_sheet_levels(&mut todo, limit).await;
        let guard = self.persist.then(references_lock);
        if guard.is_some() {
            self.refs.reload(&self.out_dir);
        }
        // new cards in the order asked for, not the order their pictures came in
        if self.refs.characters.len() > known {
            self.refs.characters[known..].sort_by_key(|(n, _)| names.iter().position(|w| fold(w) == fold(n)));
        }
        // what was drawn (also when stopped) is one step of each character's art undo / redo
        let out = self.out_dir.clone();
        let mut changed = self.refs.characters.len() > known;
        for item in todo.iter().filter(|item| !item.filed) {
            let drawn = item.drew || item.parents_changed;
            if self.persist && drawn {
                changed |= self.refs.push_art_step(&out, &item.name, &item.label, item.before.clone(), None);
            }
        }
        if changed && self.persist {
            if let Err(e) = self.refs.save(&self.out_dir) {
                self.log("warn", format!("⚠️ Interactive Images: could not save references.json: {e}"));
            }
        }
        drop(guard);
        for item in todo.iter().filter(|item| !item.filed && (item.drew || !self.env.stopping())) {
            self.entry_ended(item.drew);
        }
        outcome?;
        for item in &todo {
            if !item.pending.is_empty() {
                self.log(
                    "warn",
                    format!(
                        "⚠️ Interactive Images: {} reference sheet(s) of {} not drawn: the sheet they are drawn from failed",
                        item.pending.len(),
                        item.name
                    ),
                );
            }
        }
        Ok(())
    }

    /// The sheets a run (Generate art) or Add additional art draws for `name`: the planned ones (up to
    /// Reference sheets per character) not on hand yet.
    ///
    /// A glossary entry that is not a character ([`is_object_entry`]) has one sheet, drawn with the object reference
    /// prompt and its object profile; Auto Expand Profiles (`expand`) draws only a character's first sheet; `regenerate`
    /// (a card's Generate art) draws every planned sheet again (the pictures it replaces stay in the art history).
    fn plan_todo(&self, name: &str, entry_text: String, label: &str, regenerate: bool, expand: bool) -> SheetTodo {
        let object = is_object_entry(&self.entries, name, &self.s.entry_types);
        let profile = self.refs.profile_text(name);
        let plan = sheet_plan(&profile, Some(if object || expand { 1 } else { self.s.reference_sheets }));
        let files = if regenerate { Vec::new() } else { self.refs.planned_drawn_sheets(name, &plan) };
        let pending: Vec<usize> = (0..plan.len()).filter(|i| !files.iter().any(|(id, _)| *id == plan[*i].id)).collect();
        if label == crate::interactive_images_art::ART_STEP_ADDITIONAL
            && (pending.is_empty() || self.refs.planned_additions(name, self.s.reference_sheets).is_empty())
        {
            if let Some((sheet, order)) = self.refs.extra_sheet(name) {
                return self.extra_todo(name, entry_text, label, profile, object, sheet, order);
            }
        }
        SheetTodo {
            name: name.to_string(),
            entry_text,
            profile,
            object,
            order: plan.iter().enumerate().map(|(i, s)| (s.id.clone(), i)).collect(),
            first_id: plan.first().map(|s| s.id.clone()).unwrap_or_default(),
            by_id: plan.clone(),
            plan,
            files,
            pending,
            parents: self.refs.sheet_parents_of(name),
            targets: Vec::new(),
            label: label.to_string(),
            style: None,
            before: self.refs.art_state(name),
            parents_changed: false,
            replaces: regenerate,
            drew: false,
            filed: false,
        }
    }

    /// Add additional art once every planned sheet is there: one more `sheet`, drawn from a picture on the card.
    #[allow(clippy::too_many_arguments)]
    fn extra_todo(&self, name: &str, entry_text: String, label: &str, profile: String, object: bool, sheet: Sheet, order: usize) -> SheetTodo {
        let mut files: Vec<(String, String)> = Vec::new();
        for rel in self.refs.character_images(name).1 {
            if let Some(id) = self.refs.picture_sheet_id(name, &rel) {
                files.push((id, rel));
            }
        }
        files.extend(self.picture_parent(name, &sheet, None));
        SheetTodo {
            name: name.to_string(),
            entry_text,
            object,
            order: HashMap::from([(sheet.id.clone(), order)]),
            first_id: String::new(),
            by_id: sheet_plan(&profile, None),
            profile,
            plan: vec![sheet],
            files,
            pending: vec![0],
            parents: self.refs.sheet_parents_of(name),
            targets: Vec::new(),
            label: label.to_string(),
            style: None,
            before: self.refs.art_state(name),
            parents_changed: false,
            replaces: false,
            drew: false,
            filed: false,
        }
    }

    /// The picture of an additional sheet drawn from your own image ([`PICTURE_PARENT`]); when that image is gone,
    /// another one of the card (not `redrawn`).
    fn picture_parent(&self, name: &str, sheet: &Sheet, redrawn: Option<&str>) -> Option<(String, String)> {
        let parent = sheet.parent.as_ref()?;
        let source = parent.strip_prefix(PICTURE_PARENT)?;
        let others: Vec<String> =
            self.refs.character_pictures(name).into_iter().map(|(rel, _)| rel).filter(|rel| Some(rel.as_str()) != redrawn).collect();
        let picture = others.iter().find(|rel| *rel == source).or(others.first())?;
        Some((parent.clone(), picture.clone()))
    }

    /// **Regenerate sheet** (from…): the drawn sheets `targets` (`(picture, the picture to draw it from
    /// now or None)`) of `name`, each drawn again; a chosen parent is stored first (never a cycle).
    fn regenerate_todo(&mut self, name: &str, entry_text: String, targets: &[(String, Option<String>)]) -> SheetTodo {
        let before = self.refs.art_state(name);
        let object = is_object_entry(&self.entries, name, &self.s.entry_types);
        let profile = self.refs.profile_text(name);
        let drawn = self.refs.character_images(name).1;
        let mut plan: Vec<Sheet> = Vec::new();
        let mut order: HashMap<String, usize> = HashMap::new();
        let mut replaced: Vec<(String, String)> = Vec::new();
        let mut from_labels: Vec<String> = Vec::new();
        for (rel, parent_rel) in targets {
            if !drawn.contains(rel) {
                continue;
            }
            let Some((sheet, index)) = self.refs.sheet_for_picture(name, rel) else {
                continue;
            };
            if let Some(parent_rel) = parent_rel {
                // Regenerate sheet from…: the chosen sheet becomes its parent (kept)
                match self.refs.set_sheet_parent(name, rel, parent_rel) {
                    Ok(_) => from_labels.push(self.refs.picture_display_label(parent_rel)),
                    Err(e) => self.log("warn", format!("⚠️ Interactive Images: {e}; the sheet is drawn from its own parent")),
                }
            }
            replaced.push((sheet.id.clone(), rel.clone()));
            order.insert(sheet.id.clone(), index);
            plan.push(sheet);
        }
        let plan_all = sheet_plan(&profile, None);
        let is_target = |id: &str| replaced.iter().any(|(t, _)| t == id);
        let mut files: Vec<(String, String)> =
            self.refs.planned_drawn_sheets(name, &plan_all).into_iter().filter(|(id, _)| !is_target(id)).collect();
        for rel in &drawn {
            if let Some(id) = self.refs.picture_sheet_id(name, rel) {
                if !is_target(&id) && !files.iter().any(|(k, _)| *k == id) {
                    files.push((id, rel.clone()));
                }
            }
        }
        for sheet in &plan {
            let redrawn = replaced.iter().find(|(id, _)| *id == sheet.id).map(|(_, rel)| rel.as_str());
            files.extend(self.picture_parent(name, sheet, redrawn));
        }
        let mut by_id = plan_all.clone();
        by_id.extend(plan.iter().cloned());
        let label = if from_labels.is_empty() {
            crate::interactive_images_art::ART_STEP_SHEET.to_string()
        } else {
            format!("{} from {}", crate::interactive_images_art::ART_STEP_SHEET, from_labels.join(", "))
        };
        SheetTodo {
            name: name.to_string(),
            entry_text,
            profile,
            object,
            pending: (0..plan.len()).collect(),
            first_id: plan_all.first().map(|s| s.id.clone()).unwrap_or_default(),
            plan,
            by_id,
            order,
            files,
            parents: self.refs.sheet_parents_of(name),
            targets: replaced,
            label,
            style: None,
            parents_changed: before != self.refs.art_state(name),
            replaces: false,
            before,
            drew: false,
            filed: false,
        }
    }

    /// The drawing levels of [`Ctx::draw_sheets`]: every pending sheet whose parent is on hand, then
    /// the next level, until nothing is left or ready. Each picture is saved as it arrives.
    async fn draw_sheet_levels(&mut self, todo: &mut [SheetTodo], limit: usize) -> Result<()> {
        loop {
            // this level: every pending sheet whose parent is on hand
            let mut level: Vec<(usize, usize, Option<String>)> = Vec::new();
            let mut jobs: Vec<ImageJob> = Vec::new();
            for (t, item) in todo.iter_mut().enumerate() {
                let (ready, rest): (Vec<usize>, Vec<usize>) = item.pending.iter().partition(|i| {
                    match item.parent_of(&item.plan[**i]) {
                        None => true,
                        Some(parent) => item.files.iter().any(|(id, _)| *id == parent),
                    }
                });
                item.pending = rest;
                for i in ready {
                    let sheet = &item.plan[i];
                    let parent = item.parent_of(sheet);
                    let picked = sheet_references_from(
                        &self.refs,
                        &item.name,
                        &item.by_id,
                        parent.as_deref(),
                        &item.files,
                        limit,
                        item.style.as_deref(),
                    );
                    let prompt = reference_request_text_for(
                        &self.s,
                        &item.name,
                        &item.entry_text,
                        &item.profile,
                        &picked,
                        Some(sheet),
                        item.object,
                    );
                    jobs.push(ImageJob { prompt, images: self.read_images(&picked), aspect: REFERENCE_ASPECT.into() });
                    level.push((t, i, parent));
                }
            }
            if jobs.is_empty() {
                return Ok(());
            }
            let mut left = vec![0usize; todo.len()];
            for (t, ..) in &level {
                left[*t] += 1;
            }
            let mut refs = std::mem::take(&mut self.refs);
            let run = self.draw_each(&jobs, true, &mut |this, at, r| {
                let (t, i, parent) = level[at].clone();
                left[t] -= 1;
                let item = &mut todo[t];
                let sheet = item.plan[i].clone();
                let shown = if (item.plan.len() > 1 || !item.targets.is_empty()) && !sheet.label.is_empty() {
                    format!("{} ({})", item.name, sheet.label)
                } else {
                    item.name.clone()
                };
                let guard = this.persist.then(references_lock);
                if guard.is_some() {
                    refs.reload(&this.out_dir);
                    if !item.drew && !item.parents_changed {
                        // an edit of this card since the job started is its own step
                        item.before = refs.art_state(&item.name);
                    }
                }
                let saved = r.and_then(|(data, ext)| {
                    // the picture this sheet had before (a redraw replaces it)
                    let mut old: Vec<String> = refs
                        .character_images(&item.name)
                        .1
                        .into_iter()
                        .filter(|rel| {
                            refs.sheet_info(rel).map(|s| s.id.clone()).unwrap_or_else(|| item.first_id.clone()) == sheet.id
                        })
                        .collect();
                    if let Some((_, target)) = item.targets.iter().find(|(id, _)| *id == sheet.id) {
                        if !old.contains(target) {
                            old.insert(0, target.clone());
                        }
                    }
                    let key = lookup(&refs.characters, &item.name)
                        .map(|k| refs.characters[k].0.clone())
                        .unwrap_or_else(|| item.name.clone());
                    let rel = refs.add_generated_image(&this.out_dir, &key, &data, ext)?;
                    let order = item.order.get(&sheet.id).copied().unwrap_or(i);
                    refs.record_sheet_from(&rel, &sheet, order, parent.clone());
                    if let Some(first) = old.first() {
                        // the new picture takes the old one's place and name
                        refs.replace_picture(&key, first, &rel);
                    }
                    for other in old {
                        // kept in the art history (undo brings it back)
                        refs.retire_picture(&this.out_dir, &other, Some(&key));
                    }
                    Ok(rel)
                });
                match saved {
                    Ok(rel) => {
                        item.files.push((sheet.id.clone(), rel.clone()));
                        item.drew = true;
                        this.log("info", format!("🎨 Interactive Images: reference image of {shown} saved as {rel}"));
                    }
                    Err(e) if e.to_string() == STOPPED => return,
                    Err(e) => this.log("warn", format!("⚠️ Interactive Images: reference image of {shown} failed: {e}")),
                }
                // its last picture: the card is done, whatever the others still wait for
                let ended = left[t] == 0 && item.pending.is_empty();
                if ended && item.replaces && item.files.iter().any(|(id, _)| *id == item.first_id) {
                    // a redraw: what the profile no longer plans and the created sheets go (kept for undo)
                    let drawn = refs.character_images(&item.name).1;
                    let stale = drawn.into_iter().filter(|rel| !item.files.iter().any(|(_, kept)| kept == rel));
                    for rel in stale.chain(refs.created_sheets(&item.name)).collect::<Vec<_>>() {
                        refs.retire_picture(&this.out_dir, &rel, Some(&item.name));
                    }
                }
                if !this.persist {
                    return;
                }
                if ended && (item.drew || item.parents_changed) {
                    refs.push_art_step(&this.out_dir, &item.name, &item.label, item.before.clone(), None);
                }
                item.filed = ended;
                if let Err(e) = refs.save(&this.out_dir) {
                    this.log("warn", format!("⚠️ Interactive Images: could not save references.json: {e}"));
                }
                drop(guard);
                if ended {
                    this.entry_ended(item.drew);
                }
            })
            .await;
            self.refs = refs;
            run?;
        }
    }

    /// Auto Expand Profiles for one chapter's pictures (`(scene, scene prompt)` each): every scene character, and every
    /// glossary entry of a selected type its scene prompt mentions with a character, that has no picture yet first
    /// gets its profile (an object: its object profile) and its first reference sheet, made by the code of Generate profile /
    /// Generate art ([`Ctx::build_references_with`]) and recorded like a picked character's. Returns, for each
    /// picture, the names its references are chosen from.
    ///
    /// The pictures of a chapter are drawn together, so one entry that several of them need is made once, for all of
    /// them, before any is drawn (a picture never waits on another picture's request, and two never make the same
    /// entry); an entry already tried this run is not made again, whether it worked or not: a failure is logged once
    /// and the pictures go on without it. Stop ends the work like any request.
    async fn auto_expand(&mut self, pictures: &[(Vec<String>, &str)], limit: usize) -> Result<Vec<Vec<String>>> {
        let mut lists: Vec<Vec<String>> = Vec::with_capacity(pictures.len());
        let mut todo: Vec<String> = Vec::new();
        for (scene, prompt) in pictures {
            let (attach, missing) = auto_expand_plan(&self.entries, &self.refs, scene, prompt, &self.s, limit);
            for (name, _object) in missing {
                let key = fold(&name);
                if !self.expanded.contains(&key) && !todo.iter().any(|n| fold(n) == key) {
                    todo.push(name);
                }
            }
            lists.push(attach);
        }
        // with no image model there is nothing to draw: the profile alone would be no reference picture
        if todo.is_empty() || self.route.is_none() {
            return Ok(lists);
        }
        for name in &todo {
            self.expanded.insert(fold(name));
            self.log(
                "info",
                format!("✨ Interactive Images: Auto Expand Profiles: {name} has no picture, making its profile and reference sheet first"),
            );
        }
        let options = RefOptions {
            names: Some(todo.clone()),
            regenerate: false,
            profile: true,
            art: true,
            expand: true,
        };
        let chapters = self.chapters.clone();
        self.build_references_with(&chapters, &options).await?;
        for name in &todo {
            // a "Not a visible thing" has no sheet by design (its profile step said so)
            if lacks_reference_picture(&self.refs, name) && !self.refs.is_not_visible(name) {
                self.log(
                    "warn",
                    format!(
                        "⚠️ Interactive Images: Auto Expand Profiles: no reference sheet of {name} was made; the pictures that need it go on without it"
                    ),
                );
            }
        }
        Ok(lists)
    }

    /// `(name, picture)`: for each object the scene prompt mentions next to a character that gets no sheet of its own
    /// (its type is not selected) and has no picture of its own, the most recent gallery picture whose stored scene
    /// prompt names it ([`gallery_picture`]; `exclude`: the picture being drawn). An object no gallery picture shows
    /// stays text only (its glossary line).
    fn gallery(&self, scene: &[String], prompt: &str, attach: &[String], exclude: &[String], label: &str) -> Vec<(String, String)> {
        let mut found = Vec::new();
        for name in gallery_object_names(&self.entries, &self.refs, scene, prompt, &self.s, attach) {
            if let Some(rel) = gallery_picture(&self.out_dir, &self.progress, &name, exclude) {
                self.log("info", format!("🖼 Interactive Images: {label}{name} is shown by the gallery picture {rel}"));
                found.push((name, rel));
            }
        }
        found
    }

    /// One chapter, start to finish. Returns its status; `Err` = a failure of this chapter (or the
    /// stop, when the run was stopped).
    async fn run_chapter(&mut self, ch: &BookChapter) -> Result<String> {
        let original = std::fs::read_to_string(&ch.path)?;
        let base = strip_injections(&original);
        if let Err(hint) = check_text_unchanged(&original, &base) {
            return Err(anyhow!("could not remove the earlier insertions cleanly ({hint})"));
        }
        let blocks = number_blocks(&base);
        if blocks.is_empty() {
            self.set_status(&ch.key, "skipped", "no text paragraphs");
            return Ok("skipped".into());
        }
        let joined = blocks.iter().map(|b| b.text.as_str()).collect::<Vec<_>>().join("\n");
        // when the Auto limit cuts the mentioned characters, the higher priorities are kept
        let mentioned = self.refs.by_priority(&self.matcher.mentioned(&joined));
        if self.skip_unmentioned && mentioned.is_empty() {
            self.set_status(&ch.key, "skipped", NO_GLOSSARY_SKIP_REASON);
            self.log("info", format!("⏭️ Interactive Images {} skipped: {NO_GLOSSARY_SKIP_REASON}", ch.key));
            return Ok("skipped".into());
        }
        let mut per_chapter = self.s.per_chapter;
        if self.s.per_chapter_auto {
            per_chapter = auto_image_count(&mentioned, self.s.auto_limit);
            let shown = if mentioned.is_empty() {
                "no character mentioned".to_string()
            } else {
                mentioned.iter().take(self.s.auto_limit).cloned().collect::<Vec<_>>().join(", ")
            };
            self.log("info", format!("🖼 {}: auto: {per_chapter} image(s) ({shown})", ch.key));
            if per_chapter == 0 && !self.s.css_enabled {
                self.set_status(&ch.key, "skipped", NO_AUTO_IMAGE_SKIP_REASON);
                self.log("info", format!("⏭️ Interactive Images {} skipped: {NO_AUTO_IMAGE_SKIP_REASON}", ch.key));
                return Ok("skipped".into());
            }
        }
        self.set_status(&ch.key, "in_progress", "");

        // 1. plan
        // confident genders at this chapter (glossary + gender tracker)
        let genders = if self.s.include_gender {
            character_genders(&self.entries, self.tracker.as_ref(), Some(ch.position as f64))
        } else {
            HashMap::new()
        };
        // highest priority first (the card's slider; one level keeps the glossary order)
        let names = self.refs.by_priority(&self.names);
        let planner_names: Vec<String> = names.iter().map(|n| format_character(n, genders.get(n), &self.s)).collect();
        let priority = priority_characters_text(&self.s, &names, &self.refs);
        let title = chapter_title(&base, if ch.title.is_empty() { &ch.key } else { &ch.title });
        let mut plans = Vec::new();
        for (prompt, _chunk, share) in build_planner_prompts(
            &self.s,
            &blocks,
            &title,
            &planner_names,
            &self.css_classes,
            self.budget,
            per_chapter,
            &priority,
        ) {
            if self.stopped() {
                return Err(anyhow!(STOPPED));
            }
            let reply = self.ask(&prompt, Vec::new(), &ch.key).await?;
            plans.push(parse_plan(&reply, &self.css_classes, share, &self.name_map)?);
        }
        if self.s.subjects == "backgrounds" {
            for p in plans.iter_mut() {
                for item in p.images.iter_mut() {
                    item.characters.clear();
                    item.matched.clear();
                }
            }
        }
        let plan = merge_plans(plans, per_chapter);
        for w in &plan.warnings {
            self.log("info", format!("ℹ️ {}: {w}", ch.key));
        }

        // 2. place it (placeholder picture sources)
        let mut placed: Vec<(Block, PlannedImage)> = Vec::new();
        let mut unplaced: Vec<PlannedImage> = Vec::new();
        for item in plan.images.iter() {
            match locate_block(&blocks, item.after_paragraph, &item.quote) {
                Some(b) => {
                    let mut item = item.clone();
                    item.after_paragraph = b.n as i64;
                    placed.push((b.clone(), item));
                }
                None => unplaced.push(item.clone()),
            }
        }
        placed.sort_by_key(|(b, _)| b.n);
        let mut placed_classes: Vec<(Block, String)> = Vec::new();
        for item in &plan.classes {
            match locate_block(&blocks, item.paragraph, &item.quote) {
                Some(b) => placed_classes.push((b.clone(), item.css_class.clone())),
                None => self.log(
                    "info",
                    format!("ℹ️ {}: class '{}' could not be placed (paragraph {})", ch.key, item.css_class, item.paragraph),
                ),
            }
        }
        let pending: Vec<(usize, String)> =
            placed.iter().enumerate().map(|(k, (b, _))| (b.insert_at, format!("{PENDING_SRC}{}", k + 1))).collect();
        let draft = apply_plan(&base, &pending, &placed_classes, self.s.css_enabled);
        if let Err(hint) = check_text_unchanged(&original, &draft) {
            let entry =
                self.entry(ch, "rejected", &original, Vec::new(), Vec::new(), &format!("plan would change the text: {hint}"));
            self.set_entry(&ch.key, entry);
            self.log("warn", format!("🚫 {}: rejected, the plan would change the chapter text ({hint})", ch.key));
            return Ok("rejected".into());
        }

        // 3. pictures (GIF mode: video clips converted to GIFs)
        let gif_mode = self.media_plan.get(&ch.key) == Some(&crate::interactive_gifs::ChapterMedia::Gif);
        let mut jobs = Vec::new();
        let mut records: Vec<Map<String, Value>> = Vec::new();
        // a video route takes at most one image: the first reference goes along
        let limit = if gif_mode { 1 } else { self.max_refs };
        let scenes: Vec<Vec<String>> = placed.iter().map(|(_, item)| planned_scene(item)).collect();
        // Auto Expand Profiles: what the pictures show that has no picture yet is made first, once for all of the
        // chapter's pictures; then each picture's references are chosen with the others
        let attach = {
            let pictures: Vec<(Vec<String>, &str)> =
                scenes.iter().cloned().zip(placed.iter().map(|(_, item)| item.prompt.as_str())).collect();
            self.auto_expand(&pictures, limit).await?
        };
        for (k, (block, item)) in placed.iter().enumerate() {
            let scene = scenes[k].clone();
            let attach = &attach[k];
            let k = k + 1;
            // each character's own images, then up to "Sheets sent per character" of its sheets in plan order
            // an object of a type that is not selected: its most recent gallery picture, after the characters'; the
            // picture being drawn is left out
            let drawn_now: Vec<String> = ["png", "jpg", "webp"].iter().map(|ext| image_filename(ch.position, k, ext)).collect();
            let gallery = self.gallery(&scene, &item.prompt, attach, &drawn_now, &format!("{} image {k}: ", ch.key));
            let picked = select_references_with(&self.refs, attach, limit, Some(self.s.reference_sheets_sent), &gallery);
            let ratio = pick_aspect_ratio(&self.s, ch.position, k);
            let prompt = self.picture_prompt(&scene, &item.prompt, &picked, &genders, gif_mode);
            let mut record = Map::new();
            record.insert("file".into(), json!(""));
            record.insert("after_paragraph".into(), json!(block.n));
            record.insert("quote".into(), json!(item.quote));
            record.insert("characters".into(), json!(item.characters));
            record.insert("prompt".into(), json!(item.prompt));
            record.insert("refs".into(), json!(picked.iter().map(|(_, r)| r.clone()).collect::<Vec<_>>()));
            let names: Map<String, Value> =
                picked.iter().filter_map(|(name, rel)| name.as_ref().map(|n| (rel.clone(), json!(n)))).collect();
            record.insert("ref_names".into(), Value::Object(names));
            record.insert("status".into(), json!("failed"));
            record.insert("error".into(), json!(""));
            record.insert("scene".into(), json!(scene));
            record.insert("aspect_ratio".into(), json!(ratio));
            records.push(record);
            jobs.push(ImageJob { prompt, images: self.read_images(&picked), aspect: ratio });
        }
        let folder = interactive_dir(&self.out_dir);
        std::fs::create_dir_all(&folder)?;
        // each slot's file name, or why it has none
        let mut saved: Vec<Result<String>> = Vec::with_capacity(jobs.len());
        if gif_mode {
            for (idx, job) in jobs.iter().enumerate() {
                if self.stopped() {
                    return Err(anyhow!(STOPPED));
                }
                let mut record = std::mem::take(&mut records[idx]);
                let r = self.make_clip(ch, idx + 1, job, &mut record).await;
                records[idx] = record;
                if r.is_err() && self.stopped() {
                    return Err(anyhow!(STOPPED));
                }
                saved.push(r);
            }
        } else {
            let outcomes = self.draw(&jobs).await?;
            for (idx, outcome) in outcomes.into_iter().enumerate() {
                saved.push(outcome.and_then(|(data, ext)| {
                    let name = image_filename(ch.position, idx + 1, ext);
                    write_bytes_atomic(&folder.join(&name), &data).map(|_| name)
                }));
            }
        }
        let kind = if gif_mode { "GIF" } else { "image" };
        let mut final_html = draft;
        let mut kept: HashSet<String> = HashSet::new();
        for (idx, outcome) in saved.into_iter().enumerate() {
            let k = idx + 1;
            let placeholder = format!("{PENDING_SRC}{k}");
            match outcome {
                Ok(name) => {
                    if !gif_mode {
                        let stem = name.rsplit_once('.').map(|(s, _)| s.to_string()).unwrap_or_default();
                        for other in chapter_images_on_disk(&self.out_dir, ch.position) {
                            if other != name && other.rsplit_once('.').map(|(s, _)| s) == Some(stem.as_str()) {
                                let _ = std::fs::remove_file(folder.join(&other));
                            }
                        }
                        records[idx].insert("file".into(), json!(name));
                        records[idx].insert("status".into(), json!("completed"));
                        self.log("info", format!("🖼 {}: image {k} saved as {name}", ch.key));
                    }
                    final_html = replace_image_src(&final_html, &placeholder, &image_src(&name));
                    kept.insert(name);
                }
                Err(e) => {
                    records[idx].insert("error".into(), json!(e.to_string()));
                    final_html = remove_figure(&final_html, &placeholder);
                    self.log("warn", format!("⚠️ {}: {kind} {k} failed: {e}", ch.key));
                }
            }
        }
        let kept_videos: HashSet<String> = records
            .iter()
            .filter_map(|r| r.get("video").and_then(|v| v.as_str()))
            .map(|v| v.rsplit('/').next().unwrap_or(v).to_string())
            .collect();
        for item in &unplaced {
            let mut r = Map::new();
            r.insert("file".into(), json!(""));
            r.insert("after_paragraph".into(), json!(item.after_paragraph));
            r.insert("quote".into(), json!(item.quote));
            r.insert("characters".into(), json!(item.characters));
            r.insert("prompt".into(), json!(item.prompt));
            r.insert("refs".into(), json!([]));
            r.insert("status".into(), json!("unplaced"));
            r.insert("error".into(), json!("paragraph not found"));
            records.push(r);
        }
        let done = kept.len();
        let images: Vec<Value> = records.into_iter().map(Value::Object).collect();
        if !placed.is_empty() && done == 0 && placed_classes.is_empty() {
            // nothing to show: the chapter file and an earlier build stay as they were
            let error: String = images
                .iter()
                .filter_map(|r| r.get("error").and_then(|e| e.as_str()).filter(|e| !e.is_empty()))
                .collect::<Vec<_>>()
                .join("; ")
                .chars()
                .take(500)
                .collect();
            let error = if error.is_empty() { "no image was generated".to_string() } else { error };
            // the records of kept clips go into the entry (a retry converts them again)
            let clips: Vec<Value> = images.iter().filter(|r| r.get("video").is_some()).cloned().collect();
            if clips.is_empty() {
                self.set_status(&ch.key, "failed", &error);
            } else {
                let entry = self.entry(ch, "failed", &original, clips.clone(), Vec::new(), &error);
                self.set_entry(&ch.key, entry);
            }
            self.log("warn", format!("❌ {}: no image was generated; the chapter is unchanged", ch.key));
            for clip in &clips {
                let file = clip["video"].as_str().unwrap_or("");
                let path = crate::interactive_gifs::videos_dir(&self.out_dir).join(file.rsplit('/').next().unwrap_or(file));
                self.log("info", format!("ℹ️ {}: the clip {} was kept", ch.key, path.display()));
            }
            return Ok("failed".into());
        }
        // pictures of an earlier run that this run does not have any more (and the clips of GIFs that are gone)
        for other in chapter_images_on_disk(&self.out_dir, ch.position) {
            if !kept.contains(&other) {
                let _ = std::fs::remove_file(folder.join(&other));
            }
        }
        for other in crate::interactive_gifs::chapter_videos_on_disk(&self.out_dir, ch.position) {
            if !kept_videos.contains(&other) {
                let _ = std::fs::remove_file(crate::interactive_gifs::videos_dir(&self.out_dir).join(&other));
            }
        }
        let (status, error) = if !placed.is_empty() && done < placed.len() {
            ("partial", "")
        } else if placed.is_empty() && plan.images.is_empty() {
            ("css_only", "")
        } else if placed.is_empty() {
            ("partial", "no image could be placed")
        } else {
            ("completed", "")
        };
        let final_html = carry_audio(&original, &final_html);
        if let Err(hint) = check_text_unchanged(&original, &final_html) {
            for name in &kept {
                let _ = std::fs::remove_file(folder.join(name));
            }
            let entry = self.entry(ch, "rejected", &original, images, Vec::new(), &format!("text changed: {hint}"));
            self.set_entry(&ch.key, entry);
            self.log("warn", format!("🚫 {}: rejected ({hint})", ch.key));
            return Ok("rejected".into());
        }
        if final_html != original {
            write_text_atomic(&ch.path, &final_html)?;
        }
        let classes: Vec<Value> =
            placed_classes.iter().map(|(b, name)| json!({"paragraph": b.n, "class": name})).collect();
        let class_count = classes.len();
        let entry = self.entry(ch, status, &final_html, images, classes, error);
        self.set_entry(&ch.key, entry);
        if gif_mode {
            self.result.gifs += done;
        } else {
            self.result.images += done;
        }
        self.log("info", format!("✅ {}: {done} {kind}(s), {class_count} class(es) ({status})", ch.key));
        Ok(status.into())
    }
}

/// The characters a planned picture shows: the glossary names its characters matched (two names of one linked
/// character are one character), each once.
fn planned_scene(item: &PlannedImage) -> Vec<String> {
    let mut scene: Vec<String> = Vec::new();
    for n in &item.characters {
        let name = item.matched.iter().find(|(p, _)| p == n).map(|(_, g)| g.clone()).unwrap_or_else(|| n.clone());
        if !scene.iter().any(|x| fold(x) == fold(&name)) {
            scene.push(name);
        }
    }
    scene
}

pub(crate) fn write_bytes_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    std::fs::write(&tmp, data)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// `prepare_stylesheet`: write (or remove) the book's interactive stylesheet for this run; returns
/// its assignable classes and the style's name (None while interactive styles are off).
pub fn prepare_stylesheet(
    config: &Map<String, Value>,
    s: &Settings,
    output_dir: &Path,
    log: &dyn Fn(String),
) -> (Vec<String>, Option<String>) {
    use crate::interactive_css as css;
    if !s.css_enabled {
        css::remove_book_stylesheet(output_dir);
        return (Vec::new(), None);
    }
    let (name, text) = css::chosen_style(config);
    match css::write_book_stylesheet(output_dir, &text) {
        Ok(warnings) => {
            for w in warnings {
                log(format!("⚠️ Interactive styles '{name}': {w}"));
            }
        }
        Err(e) => log(format!("⚠️ Interactive styles '{name}': could not write the stylesheet: {e}")),
    }
    (css::assignable_classes(&text), Some(name))
}

/// The book's translated chapters in book order.
pub fn book_chapters(progress: &ProgressStore, book: &BookRecord) -> Result<Vec<BookChapter>> {
    let out_dir = Path::new(&book.output_folder);
    let (_, mut chapters) = progress.list_chapters(&book.id)?;
    chapters.sort_by_key(|c| c.spine_index);
    Ok(chapters
        .into_iter()
        .filter(|c| !c.output_file.trim().is_empty())
        .map(|c| {
            let p = PathBuf::from(&c.output_file);
            let path = if p.is_absolute() { p } else { out_dir.join(p) };
            let key = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| c.output_file.clone());
            BookChapter { key, position: c.spine_index.max(0) as usize + 1, path, status: c.status, title: c.title }
        })
        .collect())
}

/// `resolve_video_model`: the Video model setting, else the main model when it is a video model
/// (by name, as the API client routes them), else ''.
pub fn resolve_video_model(s: &Settings, cfg: &Map<String, Value>) -> String {
    if !s.video_model.is_empty() {
        return s.video_model.clone();
    }
    let main = cfg.get("model").and_then(|v| v.as_str()).map(str::trim).unwrap_or("");
    if !main.is_empty() && glossarion_providers::media_output::is_video_gen_model(main) {
        main.to_string()
    } else {
        String::new()
    }
}

/// What [`Ctx::draw_sheets`] draws: the planned sheets not on hand yet (a run's Generate art, Add
/// additional art; the undo step's label), or **Regenerate sheet**: the named drawn sheets again
/// (`(picture, the drawn sheet to draw it from now)`, Regenerate sheet from…).
pub enum SheetJob {
    Plan(&'static str),
    /// A card's Generate art (`regenerate`: every planned sheet again) or Auto Expand Profiles (`expand`: the first
    /// sheet only): the undo step is "Generate art" / "Regenerate art".
    Fresh { regenerate: bool, expand: bool },
    Regenerate(Vec<(String, Option<String>)>),
}

/// Character -> the art style picture its first sheet is drawn from.
type StylePlan = HashMap<String, String>;

/// One character's drawing of [`Ctx::draw_sheets`].
struct SheetTodo {
    name: String,
    entry_text: String,
    profile: String,
    /// a glossary entry that is not a character: the object reference prompt, its object profile
    object: bool,
    /// the sheets to draw (indexes in `pending`)
    plan: Vec<Sheet>,
    /// every sheet known (the parents' labels)
    by_id: Vec<Sheet>,
    /// sheet id -> its place in the profile's plan (the stored entry's order)
    order: HashMap<String, usize>,
    /// the id a drawn picture without a sheet entry has (the plan's first sheet)
    first_id: String,
    /// sheet id -> its picture (the ones on hand, then the ones drawn now)
    files: Vec<(String, String)>,
    pending: Vec<usize>,
    /// sheet id -> the sheet it is drawn from (the plan's, or the one you chose)
    parents: HashMap<String, Option<String>>,
    /// Regenerate sheet: sheet id -> the picture it replaces
    targets: Vec<(String, String)>,
    /// the art undo step's label and the art before the drawing
    label: String,
    /// the art style picture ([`StylePlan`])
    style: Option<String>,
    before: crate::interactive_images_art::ArtState,
    /// Regenerate sheet from…: a chosen parent was stored
    parents_changed: bool,
    /// Regenerate art: the drawn pictures that are not redrawn and the created sheets go when it is done
    replaces: bool,
    /// a picture was drawn
    drew: bool,
    /// its last picture is there: saved with its undo step
    filed: bool,
}

impl SheetTodo {
    /// Whether a sheet drawn from the art style (not from another sheet) is still to be drawn.
    fn draws_first(&self) -> bool {
        self.pending.iter().any(|i| self.parent_of(&self.plan[*i]).is_none())
    }

    /// The sheet `sheet` is drawn from: the one you chose when it is on hand (or drawn now), else the
    /// plan's; None for the first sheet (drawn from the art style).
    fn parent_of(&self, sheet: &Sheet) -> Option<String> {
        let own = sheet.parent.clone()?;
        let chosen = self.parents.get(&sheet.id).cloned().flatten().unwrap_or_else(|| own.clone());
        // on hand, or one of the sheets drawn now
        if self.files.iter().any(|(id, _)| *id == chosen) || self.plan.iter().any(|s| s.id == chosen) {
            Some(chosen)
        } else {
            Some(own)
        }
    }
}

/// **Add additional art** (a character card's button; PySide6 runner `build_additional_art`): draw
/// only the planned reference sheets ([`sheet_plan`], up to Reference sheets per character) that
/// `name`, a character with drawn art, has not got yet ([`References::additional_sheets`]), each from
/// its parent sheet (the first sheet is never redrawn), a level at a time through the image workers
/// (in parallel with batch mode). `on_progress(done, total, failed)`: sheets.
pub async fn build_additional_art(
    env: &RunEnv<'_>,
    name: &str,
    on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    build_character_sheets(env, name, None, on_progress).await
}

/// **Regenerate sheet** (a card picture's menu, the viewer; PySide6 runner `regenerate_sheet`): draw
/// the drawn sheet `rel` of `name` again from its parent (the first sheet from the art style, as
/// Generate art draws it); the new picture keeps its name and its place. `parent_rel` (**Regenerate
/// sheet from…**): another drawn sheet of `name` that becomes its parent first (kept for later
/// redraws; never one that would make a cycle). One art undo step.
pub async fn regenerate_sheet(
    env: &RunEnv<'_>,
    name: &str,
    rel: &str,
    parent_rel: Option<String>,
    on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    build_character_sheets(env, name, Some((rel.to_string(), parent_rel)), on_progress).await
}

/// [`build_additional_art`] (`sheet` None) or [`regenerate_sheet`].
async fn build_character_sheets(
    env: &RunEnv<'_>,
    name: &str,
    sheet: Option<(String, Option<String>)>,
    mut on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let cfg_map = env.config.get_all().unwrap_or_default();
    let s = Settings::from_map(&cfg_map);
    let mut result = RunResult::default();
    let log = |level: &str, text: String| {
        env.bus.log_stage(env.job_id, &env.book.id, "interactive_images", level, "interactive_images", text, None);
    };
    let out_dir = PathBuf::from(&env.book.output_folder);
    let refs = References::load(&out_dir);
    let name = lookup(&refs.characters, name)
        .map(|i| refs.characters[i].0.clone())
        .or_else(|| lookup(&refs.profiles, name).map(|i| refs.profiles[i].0.clone()))
        .unwrap_or_else(|| name.to_string());
    let total = match &sheet {
        Some((rel, _)) => {
            if !refs.character_images(&name).1.contains(rel) {
                log("info", format!("👤 Interactive Images: {rel} is not a reference sheet of {name}: nothing to redraw"));
                on_progress(0, 0, 0);
                return Ok(result);
            }
            1
        }
        None => {
            let sheets = refs.additional_sheets(&name, s.reference_sheets);
            if sheets.is_empty() {
                log("info", format!("👤 Interactive Images: no more reference sheets to draw for {name}"));
                on_progress(0, 0, 0);
                return Ok(result);
            }
            sheets.len()
        }
    };
    let text_model = text_model_for(&cfg_map, &s);
    let Some((image_model, source, probe, route)) = card_image_route(env, &s, &text_model, &mut result) else {
        return Ok(result);
    };
    match &sheet {
        Some((rel, _)) => log(
            "info",
            format!("👤 Interactive Images: redraw the reference sheet {rel} of {name}, image model {image_model} ({source})"),
        ),
        None => log(
            "info",
            format!("👤 Interactive Images: {total} more reference sheet(s) of {name}, image model {image_model} ({source})"),
        ),
    }
    draw_additional_art(env, &name, sheet, s, refs, text_model, image_model, route, probe, on_progress).await
}

/// [`build_character_sheets`] once the image model and its route are known.
#[allow(clippy::too_many_arguments)]
async fn draw_additional_art(
    env: &RunEnv<'_>,
    name: &str,
    sheet: Option<(String, Option<String>)>,
    s: Settings,
    refs: References,
    text_model: String,
    image_model: String,
    route: ImageRoute,
    probe: bool,
    mut on_progress: impl FnMut(usize, usize, usize),
) -> Result<RunResult> {
    let total = if sheet.is_some() { 1 } else { refs.additional_sheets(name, s.reference_sheets).len() };
    let name = name.to_string();
    let had = refs.character_images(&name).1;
    on_progress(0, total, 0);
    let mut ctx = card_ctx(env, s.clone(), refs, text_model, image_model, Some(route), probe);
    let max_refs = ctx.max_refs;
    let job = match &sheet {
        Some((rel, parent)) => SheetJob::Regenerate(vec![(rel.clone(), parent.clone())]),
        None => SheetJob::Plan(crate::interactive_images_art::ART_STEP_ADDITIONAL),
    };
    let drawn = ctx.draw_sheets(&[name.clone()], max_refs, None, &job).await;
    // a redrawn sheet's old picture is off the card once the new one is filed
    let left = match &sheet {
        Some((rel, _)) => usize::from(ctx.refs.character_images(&name).1.contains(rel)),
        None => total.saturating_sub(added_since(&ctx.refs, &name, &had)),
    };
    let mut result = std::mem::take(&mut ctx.result);
    result.images = total.saturating_sub(left);
    match drawn {
        Ok(()) => {}
        Err(_) if ctx.env.stopping() || !result.no_image_model.is_empty() => result.stopped = true,
        Err(e) => return Err(e),
    }
    result.failed = if result.stopped { 0 } else { left };
    on_progress(result.images, total, result.failed);
    let what = if sheet.is_some() { "redrawn reference sheet(s)" } else { "more reference sheet(s)" };
    ctx.log(
        "info",
        format!(
            "👤 Interactive Images: {} of {total} {what} of {name} drawn{}",
            result.images,
            if result.stopped { " (stopped)" } else { "" }
        ),
    );
    Ok(result)
}

/// How many drawn pictures `name` has that are not in `had` (what Add additional art added).
fn added_since(refs: &References, name: &str, had: &[String]) -> usize {
    refs.character_images(name).1.iter().filter(|rel| !had.contains(rel)).count()
}

/// The text model of a job: the Interactive Images text model, else the main model.
fn text_model_for(cfg_map: &Map<String, Value>, s: &Settings) -> String {
    let main_model = cfg_map
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or(glossarion_core::taxonomy::DEFAULT_MODEL)
        .to_string();
    if s.text_model.is_empty() { main_model } else { s.text_model.clone() }
}

/// The image model of a card's job, where it is reached, and whether its first request is the test of a text model
/// ([`resolve_image_model`]). None, logged and told to `result`, when there is none.
fn card_image_route(
    env: &RunEnv<'_>,
    s: &Settings,
    text_model: &str,
    result: &mut RunResult,
) -> Option<(String, &'static str, bool, ImageRoute)> {
    let log = |level: &str, text: String| {
        env.bus.log_stage(env.job_id, &env.book.id, "interactive_images", level, "interactive_images", text, None);
    };
    let (image_model, source, probe) = resolve_image_model(s, &pool_model(env.config, env.providers, text_model), text_model);
    if image_model.is_empty() {
        result.no_image_model = format!(
            "no image-capable model found: no Interactive Images image model, no Image Gen / Edit pool model, and the text model {text_model} is text-only"
        );
        log("error", format!("❌ Interactive Images: {}", result.no_image_model));
        result.errors.push("no image model".into());
        return None;
    }
    match resolve_image_route(env.config, env.providers, &image_model) {
        Ok(route) => Some((image_model, source, probe, route)),
        Err(e) => {
            log("error", format!("❌ Interactive Images: {e}"));
            result.errors.push(e.to_string());
            None
        }
    }
}

/// The book's glossary rows, also in the No glossary mode ([`crate::glossary_files::interactive_images_glossary`]).
fn book_glossary_entries(env: &RunEnv<'_>) -> Vec<GEntry> {
    crate::glossary_files::interactive_images_glossary(env.config, env.glossary, env.book).0.iter().map(GEntry::from_term).collect()
}

/// The [`Ctx`] of a card's own job (Add additional art, Regenerate sheet, Generate profile / art): the book's
/// glossary and references, the image route, no chapter work. `route` None = no image requests (profiles only).
fn card_ctx<'a>(
    env: &'a RunEnv<'a>,
    s: Settings,
    refs: References,
    text_model: String,
    image_model: String,
    route: Option<ImageRoute>,
    probe: bool,
) -> Ctx<'a> {
    let cfg_map = env.config.get_all().unwrap_or_default();
    let out_dir = PathBuf::from(&env.book.output_folder);
    let mut entries: Vec<GEntry> = book_glossary_entries(env);
    // the Description tracker's earlier descriptions go to Generate profile
    attach_previous_descriptions(&mut entries, &cfg_map, &out_dir);
    let entries = merge_linked_entries(entries, load_relations_tracker(&cfg_map, &out_dir).as_ref());
    let batch_on = env.config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let batch_size = env.config.get_u64_any(&["batch_size"], 5) as usize;
    let workers = image_workers(&s, batch_on, batch_size);
    let temperature = env.config.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32;
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let max_refs = effective_reference_count(&image_model, s.max_references);
    let tracker = if s.include_gender { load_gender_tracker(&out_dir) } else { None };
    let budget = if s.planner_max_input_tokens > 0 { s.planner_max_input_tokens } else { 0 };
    Ctx {
        env,
        out_dir,
        text_model: text_model.clone(),
        image_model,
        rotators: build_context_rotators(env.config, env.providers, KeyContext::Translation, &text_model),
        temperature,
        max_tokens: 0,
        http,
        route,
        probe_pending: probe,
        workers,
        matcher: MentionMatcher::new(&entries, &[]),
        entries,
        names: Vec::new(),
        name_map: Vec::new(),
        refs,
        tracker,
        skip_unmentioned: false,
        max_refs,
        budget,
        css_classes: Vec::new(),
        progress: json!({}),
        result: RunResult::default(),
        media_plan: HashMap::new(),
        video_model: String::new(),
        video_rotators: None,
        ffmpeg: None,
        expanded: HashSet::new(),
        chapters: book_chapters(env.progress, env.book).unwrap_or_default(),
        s,
        persist: true,
        image_slots: None,
        on_entry: None,
        profile_step: RefOutcome::default(),
    }
}

/// What a character card's Generate buttons do (PySide6 `ReferencesEditor.generate` / `generate_selected`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardStep {
    /// Generate profile: write (or rewrite) the profile.
    Profile,
    /// Generate art: draw (or redraw) the reference sheets; the pictures Glossarion drew are replaced, yours stay.
    Art,
    /// Both of them, the profile first.
    Both,
    /// Add additional art: only the planned sheets not drawn yet.
    Additional,
}

impl CardStep {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim() {
            "profile" => Some(Self::Profile),
            "art" => Some(Self::Art),
            "both" => Some(Self::Both),
            "additional" => Some(Self::Additional),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Profile => "Generate profile",
            Self::Art => "Generate art",
            Self::Both => "Generate profile and art",
            Self::Additional => ADDITIONAL_ART_LABEL,
        }
    }
}

/// **Generate profile / Generate art / Add additional art** of one or several character cards at once (PySide6
/// `generate` / `generate_selected`): one request per entry (per sheet), run in parallel through the image workers
/// (the text model's requests too, `workers` at a time) -- batch mode decides how many at a time -- and each result
/// saved as it arrives. A failure is that entry's: logged, the others go on. `on_progress(done, total, failed)`:
/// entries (sheets for Add additional art). A glossary entry that is not a character gets the object profile prompt
/// and is drawn with the object reference prompt, one sheet. `names` None: **Generate references**, what the characters
/// the settings select still lack (nothing is made again).
pub async fn build_card_references(
    env: &RunEnv<'_>,
    names: Option<&[String]>,
    step: CardStep,
    versions: usize,
    mut on_progress: impl FnMut(usize, usize, usize) + Send,
) -> Result<RunResult> {
    let cfg_map = env.config.get_all().unwrap_or_default();
    let s = Settings::from_map(&cfg_map);
    let mut result = RunResult::default();
    let log = |level: &str, text: String| {
        env.bus.log_stage(env.job_id, &env.book.id, "interactive_images", level, "interactive_images", text, None);
    };
    let out_dir = PathBuf::from(&env.book.output_folder);
    std::fs::create_dir_all(interactive_dir(&out_dir))?;
    let refs = References::load(&out_dir);
    let mut seen: HashSet<String> = HashSet::new();
    let given: Option<Vec<String>> =
        names.map(|list| list.iter().map(|n| norm_space(n)).filter(|n| !n.is_empty() && seen.insert(fold(n))).collect());
    if given.as_ref().is_some_and(Vec::is_empty) {
        on_progress(0, 0, 0);
        return Ok(result);
    }
    let text_model = text_model_for(&cfg_map, &s);
    let (image_model, route, probe) = if step == CardStep::Profile {
        (String::new(), None, false)
    } else {
        let Some((model, source, probe, route)) = card_image_route(env, &s, &text_model, &mut result) else {
            return Ok(result);
        };
        log("info", format!("👤 Interactive Images: {}, image model {model} ({source})", step.label()));
        (model, Some(route), probe)
    };
    let count = versions.clamp(1, crate::interactive_images_art::MAX_REGENERATE_VERSIONS);
    let shadow_models = (text_model.clone(), image_model.clone(), route.clone());
    let options = RefOptions {
        names: given,
        regenerate: names.is_some(),
        profile: matches!(step, CardStep::Profile | CardStep::Both),
        art: matches!(step, CardStep::Art | CardStep::Both),
        expand: false,
    };
    // (done, total, failed, the caller's): moved on as each entry ends
    let counts = Mutex::new((0usize, 0usize, 0usize, on_progress));
    let on_entry = |ok: bool| {
        let mut guard = counts.lock().unwrap();
        let (done, total, failed, on_progress) = &mut *guard;
        if ok { *done += 1 } else { *failed += 1 }
        on_progress(*done, *total, *failed);
    };
    let start = |total: usize| {
        let mut guard = counts.lock().unwrap();
        guard.1 = total;
        (guard.3)(0, total, 0);
    };
    let mut ctx = card_ctx(env, s.clone(), refs, text_model, image_model, route, probe);
    let plan = if step == CardStep::Additional { Vec::new() } else { ctx.reference_plan(&options).0 };
    let names: Vec<String> = match &options.names {
        Some(list) => list.clone(),
        None => plan.iter().map(|p| p.0.clone()).collect(),
    };
    if names.is_empty() {
        log("info", "👤 Interactive Images: no character is missing its profile or reference picture".into());
        start(0);
        return Ok(result);
    }
    let chapters = ctx.chapters.clone();
    let (drawn, done, total): (Result<()>, usize, usize) = match step {
        CardStep::Art if count > 1 => {
            let total = names.len() * count;
            start(total);
            let (text_model, image_model, route) = shadow_models;
            let (run, done) = draw_art_versions(env, &s, &mut ctx, &names, count, (text_model, image_model, route)).await;
            (run, done, total)
        }
        CardStep::Profile | CardStep::Art | CardStep::Both => {
            let before: Vec<_> = plan.iter().map(|(n, ..)| ctx.refs.art_state(n)).collect();
            start(plan.len());
            ctx.on_entry = Some(&on_entry);
            let run = ctx.build_references_with(&chapters, &options).await.map(|_| ());
            // an object whose profile reply said "unspecified" is marked "Not a visible thing": that is done too
            let done = plan
                .iter()
                .zip(&before)
                .filter(|((n, profile, art), old_art)| {
                    let marked = ctx.profile_step.marked.contains(n);
                    let no_art = options.names.is_none() && skips_unspecified_art(&s, &ctx.refs, n);
                    (!*profile || marked || ctx.profile_step.profiles.contains(n))
                        && (!*art || marked || no_art || ctx.refs.art_state(n) != **old_art)
                })
                .count();
            (run, done, plan.len())
        }
        CardStep::Additional => {
            let cap = s.reference_sheets;
            let targets: Vec<String> = names
                .iter()
                .filter(|n| !ctx.refs.additional_sheets(n, cap).is_empty())
                .cloned()
                .collect();
            let total: usize = targets.iter().map(|n| ctx.refs.additional_sheets(n, cap).len()).sum();
            if targets.is_empty() {
                log("info", "👤 Interactive Images: no more reference sheets to draw for the selected entries".into());
                start(0);
                return Ok(result);
            }
            start(total);
            let had: Vec<Vec<String>> = targets.iter().map(|n| ctx.refs.character_images(n).1).collect();
            let max_refs = ctx.max_refs;
            let run = ctx
                .draw_sheets(
                    &targets,
                    max_refs,
                    None,
                    &SheetJob::Plan(crate::interactive_images_art::ART_STEP_ADDITIONAL),
                )
                .await;
            let done: usize = targets.iter().zip(&had).map(|(n, had)| added_since(&ctx.refs, n, had)).sum();
            (run, done.min(total), total)
        }
    };
    let mut result = std::mem::take(&mut ctx.result);
    match drawn {
        Ok(()) => {}
        Err(_) if ctx.env.stopping() || !result.no_image_model.is_empty() => result.stopped = true,
        Err(e) => return Err(e),
    }
    result.images = done;
    result.failed = if result.stopped { 0 } else { total.saturating_sub(done) };
    (counts.lock().unwrap().3)(done, total, result.failed);
    ctx.log(
        "info",
        format!(
            "👤 Interactive Images: {}: {done} of {total} done{}",
            step.label(),
            if result.stopped { " (stopped)" } else { "" }
        ),
    );
    Ok(result)
}

/// **Regenerate art ▾** with several versions (PySide6 runner `_build_versions`): `count` new versions of each of
/// `names`' art, every version its own whole set of sheets drawn as Regenerate art draws it, all at once (each version
/// on its own copy of the references holding only the character's own pictures; the image requests run in parallel as
/// the image workers allow). Every finished version is filed at the end of the character's versions
/// ([`References::add_art_version`], "Regenerate art (2 of 3)"); the current art stays until you pick one. Stop ends
/// them all (what was drawn is still filed). Returns the run's outcome and the versions filed.
async fn draw_art_versions(
    env: &RunEnv<'_>,
    s: &Settings,
    ctx: &mut Ctx<'_>,
    names: &[String],
    count: usize,
    models: (String, String, Option<ImageRoute>),
) -> (Result<()>, usize) {
    let out_dir = ctx.out_dir.clone();
    let (text_model, image_model, route) = models;
    ctx.log("info", format!("🎨 Interactive Images: drawing {count} version(s) of the art of {}", names.join(", ")));
    let keys: Vec<String> = names
        .iter()
        .map(|name| lookup(&ctx.refs.characters, name).map(|k| ctx.refs.characters[k].0.clone()).unwrap_or_else(|| name.clone()))
        .collect();
    let limit = ctx.max_refs;
    // each version is a new drawing: the expanded references take turns over them too
    let drawings: Vec<String> = keys.iter().flat_map(|key| vec![key.clone(); count]).collect();
    let mut styles = if limit == 0 { Vec::new() } else { ctx.plan_styles(&drawings) }.into_iter();
    // the image workers (Batch Translation off: 1; on: Batch Size, or the Interactive Images setting) bound
    // the versions drawn at once and, through the shared slots, every picture request of all of them
    let workers = ctx.workers.max(1);
    let slots = Arc::new(tokio::sync::Semaphore::new(workers));
    // (name, number, the drawn pictures on the card, the version's art style picture, the copy drawing the version)
    let mut shadows: Vec<(String, usize, HashSet<String>, StylePlan, Ctx<'_>)> = Vec::new();
    for key in &keys {
        let drawn: HashSet<String> = ctx.refs.character_images(key).1.into_iter().collect();
        for number in 1..=count {
            // the copy starts with your own pictures only: nothing on the card is replaced or moved
            let mut copy = ctx.refs.clone();
            if let Some(i) = lookup(&copy.characters, key) {
                copy.characters[i].1.retain(|p| !drawn.contains(p));
            }
            copy.art_history.clear();
            let mut shadow = card_ctx(env, s.clone(), copy, text_model.clone(), image_model.clone(), route.clone(), false);
            shadow.persist = false;
            shadow.workers = workers;
            shadow.image_slots = Some(slots.clone());
            let style = styles.next().map(|picture| (key.clone(), picture)).into_iter().collect();
            shadows.push((key.clone(), number, drawn.clone(), style, shadow));
        }
    }
    let job = SheetJob::Fresh { regenerate: true, expand: false };
    // at most `workers` versions at once, the rest queued (in order); the futures are collected first: a
    // stream holding the closure is not Send for tokio::spawn
    let versions: Vec<_> = shadows
        .iter_mut()
        .map(|(key, _, _, style, shadow)| {
            let names = vec![key.clone()];
            let (style, job) = (&*style, &job);
            async move { shadow.draw_sheets(&names, limit, Some(style), job).await }
        })
        .collect();
    let runs: Vec<Result<()>> = futures::stream::iter(versions)
    .buffered(workers)
    .collect()
    .await;
    // file every version that drew anything (also when stopped); a card edit meanwhile is kept
    let guard = references_lock();
    let mut live = References::load(&out_dir);
    let mut filed = 0;
    let mut outcome: Result<()> = Ok(());
    for ((key, number, drawn, _, shadow), run) in shadows.into_iter().zip(runs) {
        if let Err(e) = run {
            if outcome.is_ok() {
                outcome = Err(e);
            }
        }
        if !shadow.result.no_image_model.is_empty() && ctx.result.no_image_model.is_empty() {
            ctx.result.no_image_model = shadow.result.no_image_model.clone();
        }
        let state = shadow.refs.art_state(&key);
        if !state.generated.iter().any(|p| !drawn.contains(p)) {
            continue;
        }
        let label = format!("{} ({number} of {count})", crate::interactive_images_art::ART_STEP_REGENERATE);
        let index = live.add_art_version(&out_dir, &key, state, &label);
        filed += 1;
        ctx.log("info", format!("🎨 Interactive Images: version {} of {key}'s art saved", index + 1));
    }
    if filed > 0 {
        if let Err(e) = live.save(&out_dir) {
            ctx.log("warn", format!("⚠️ Interactive Images: could not save references.json: {e}"));
        }
    }
    drop(guard);
    ctx.refs = live;
    if outcome.is_err() && env.stopping() {
        ctx.log("info", "⏹ Interactive Images: drawing the versions was stopped".to_string());
    }
    (outcome, filed)
}

/// The translated chapters a run builds, those a skip range leaves out, and what the Media setting and the skip ranges
/// give each chapter ("" = left out).
#[allow(clippy::type_complexity)]
fn pending_work(
    chapters: &[BookChapter],
    progress: &Value,
    s: &Settings,
    out_dir: &Path,
) -> (Vec<BookChapter>, Vec<BookChapter>, HashMap<String, crate::interactive_gifs::ChapterMedia>) {
    let keys: Vec<String> = chapters.iter().map(|c| c.key.clone()).collect();
    let media_plan = crate::interactive_gifs::plan_media(
        &keys,
        &s.media,
        s.image_skip_range,
        s.gif_skip_range,
        s.gif_range_set,
        out_dir,
    );
    let candidates: Vec<BookChapter> = chapters
        .iter()
        .filter(|c| c.translation_completed())
        .filter(|c| {
            let html = std::fs::read_to_string(&c.path).unwrap_or_default();
            needs_build(progress["chapters"].get(&c.key), &html)
        })
        .cloned()
        .collect();
    let (work, ranged): (Vec<BookChapter>, Vec<BookChapter>) = candidates
        .into_iter()
        .partition(|c| media_plan.get(&c.key) != Some(&crate::interactive_gifs::ChapterMedia::None));
    (work, ranged, media_plan)
}

/// How many characters a run makes a missing profile or reference picture for before its chapters (0 when *Make
/// missing profiles and pictures when a run starts* is off): the other number in **Build pending**'s question.
pub fn missing_reference_count(entries: &[GEntry], cfg: &Map<String, Value>, out_dir: &Path) -> usize {
    let s = Settings::from_map(cfg);
    if !s.reference_auto || !s.wants_images() {
        return 0;
    }
    reference_plan(entries, &s, &References::load(out_dir), true, &RefOptions::run()).0.len()
}

/// How many chapters **Build pending** would make pictures for (its question's number).
pub fn pending_chapter_count(chapters: &[BookChapter], cfg: &Map<String, Value>, out_dir: &Path) -> usize {
    pending_work(chapters, &read_progress(out_dir), &Settings::from_map(cfg), out_dir).0.len()
}

/// Run Interactive Images on one book's output folder (PySide6 `run_interactive_images`).
/// `on_progress(done, total, failed)` after each chapter.
pub async fn run_book(env: &RunEnv<'_>, mut on_progress: impl FnMut(usize, usize, usize)) -> Result<RunResult> {
    let cfg_map = env.config.get_all().unwrap_or_default();
    let s = Settings::from_map(&cfg_map);
    let mut result = RunResult::default();
    let log = |level: &str, text: String| {
        env.bus.log_stage(env.job_id, &env.book.id, "interactive_images", level, "interactive_images", text, None);
    };
    let text_model = text_model_for(&cfg_map, &s);
    if text_model.is_empty() {
        log("error", "❌ Interactive Images: no text model (set one, or the main translation model)".into());
        result.errors.push("no text model".into());
        return Ok(result);
    }
    let wants_images = s.wants_images();
    let (image_model, source, probe) = resolve_image_model(&s, &pool_model(env.config, env.providers, &text_model), &text_model);
    if wants_images && image_model.is_empty() {
        result.no_image_model = format!(
            "no image-capable model found: no Interactive Images image model, no Image Gen / Edit pool model, and the text model {text_model} is text-only. Set an image model, or set images per chapter to 0"
        );
        log("error", format!("❌ Interactive Images: {}", result.no_image_model));
        result.errors.push("no image model".into());
        return Ok(result);
    }
    let route = if wants_images {
        match resolve_image_route(env.config, env.providers, &image_model) {
            Ok(r) => Some(r),
            Err(e) => {
                log("error", format!("❌ Interactive Images: {e}"));
                result.errors.push(e.to_string());
                return Ok(result);
            }
        }
    } else {
        None
    };

    let out_dir = PathBuf::from(&env.book.output_folder);
    std::fs::create_dir_all(interactive_dir(&out_dir))?;
    let mut entries: Vec<GEntry> = book_glossary_entries(env);
    attach_previous_descriptions(&mut entries, &cfg_map, &out_dir);
    // the Relations Tracker's same-character links: one character, one profile and reference sheet
    let entries = merge_linked_entries(entries, load_relations_tracker(&cfg_map, &out_dir).as_ref());
    let refs = References::load(&out_dir);
    let name_map = glossary_name_map(&entries, &refs);
    let names = character_names(&entries, &refs);
    let tracker = if s.include_gender { load_gender_tracker(&out_dir) } else { None };
    let mention_names = selected_characters(&entries, &s, &refs);
    let matcher = MentionMatcher::new(&entries, &mention_names);
    let mut skip_unmentioned = s.skip_without_glossary;
    if skip_unmentioned && mention_names.is_empty() {
        log("info", "ℹ️ Skip chapters with no glossary: no characters to match, so no chapter is skipped".into());
        skip_unmentioned = false;
    }
    let max_refs = effective_reference_count(&image_model, s.max_references);
    if wants_images && reference_limit(&image_model) == Some(0) {
        log("info", format!("ℹ️ Interactive Images: {NO_REFERENCE_WARNING}"));
    }
    let budget = if s.planner_max_input_tokens > 0 {
        s.planner_max_input_tokens
    } else {
        ["max_input_tokens", "input_token_limit", "token_limit"]
            .iter()
            .filter_map(|k| cfg_map.get(*k).and_then(py_int))
            .find(|v| *v > 0)
            .unwrap_or(0) as usize
    };
    let batch_on = env.config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let batch_size = env.config.get_u64_any(&["batch_size"], 5) as usize;
    let workers = image_workers(&s, batch_on, batch_size);

    let chapters = book_chapters(env.progress, env.book)?;
    let (css_classes, preset_name) = prepare_stylesheet(&cfg_map, &s, &out_dir, &|t| log("warn", t));
    let mut progress = read_progress(&out_dir);
    let stylesheet = match &preset_name {
        Some(name) => {
            use md5::{Digest, Md5};
            let css_text = crate::interactive_css::read_book_stylesheet(&out_dir);
            let hash: String = Md5::digest(css_text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
            json!({"preset": name, "hash": hash})
        }
        None => json!({}),
    };
    if !progress.is_object() {
        progress = json!({});
    }
    progress["profile"] = json!(cfg_map
        .get("active_interactive_images_prompt_profile")
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty())
        .unwrap_or("Default"));
    progress["stylesheet"] = stylesheet;
    if let Err(e) = write_json_atomic(&progress_path(&out_dir), &progress) {
        log("warn", format!("⚠️ Interactive Images: could not save the progress file: {e}"));
    }
    let (work, ranged, media_plan) = pending_work(&chapters, &progress, &s, &out_dir);
    let makes_gifs = crate::interactive_gifs::makes_gifs(&s.media);
    let gif_count = work
        .iter()
        .filter(|c| media_plan.get(&c.key) == Some(&crate::interactive_gifs::ChapterMedia::Gif))
        .count();
    let video_model = if makes_gifs { resolve_video_model(&s, &cfg_map) } else { String::new() };
    let mut ffmpeg = crate::ffmpeg_deps::ffmpeg_path(env.data_dir);
    if wants_images && gif_count > 0 {
        // (Mixed with a blank GIF range has no GIF chapter: it needs no video model)
        if video_model.is_empty() {
            log("error", format!("❌ Interactive Images: {}", crate::interactive_gifs::NO_VIDEO_MODEL_MESSAGE));
            result.errors.push(crate::interactive_gifs::NO_VIDEO_MODEL_MESSAGE.into());
            return Ok(result);
        }
        let provider = env
            .providers
            .lock()
            .map(|reg| reg.resolve_model(&video_model).0.id.clone())
            .unwrap_or_default();
        if provider != "nanogpt" && provider != "authnan" {
            let message = format!(
                "GIF mode in Glossarion Rust makes clips through NanoGPT's video API only (a nanogpt/ or authnan/ video model); {video_model} is a {provider} model"
            );
            log("error", format!("❌ Interactive Images: {message}"));
            result.errors.push(message);
            return Ok(result);
        }
        if ffmpeg.is_none() {
            // without it every clip would be paid for and then fail to become a GIF
            if let Err(e) = crate::ffmpeg_deps::install_and_wait(env.data_dir, env.cancel, &|line| log("info", line)).await {
                if env.cancel.is_cancelled() {
                    result.stopped = true;
                    return Ok(result);
                }
                let message = format!("GIF mode needs ffmpeg to turn the clips into GIFs. {e}");
                log("error", format!("❌ Interactive Images: {message}"));
                result.errors.push(message);
                return Ok(result);
            }
            ffmpeg = crate::ffmpeg_deps::ffmpeg_path(env.data_dir);
        }
    }
    if !ranged.is_empty() {
        let mut parts = Vec::new();
        for (label, (low, high)) in [("image", s.image_skip_range), ("GIF", s.gif_skip_range)] {
            if high > 1 && (label == "image" || makes_gifs) {
                let shown = if high == low { low.to_string() } else { format!("{low}-{high}") };
                parts.push(if makes_gifs { format!("{label} {shown}") } else { shown });
            }
        }
        let parts = if parts.is_empty() { "set".to_string() } else { parts.join(", ") };
        log("info", format!("⏩ Interactive Images skip range {parts}: {} chapter(s) left out", ranged.len()));
    }
    let per_chapter_text = if s.per_chapter_auto {
        format!("Auto (one per character mentioned, up to {})", s.auto_limit)
    } else {
        s.per_chapter.to_string()
    };
    log(
        "info",
        format!(
            "🖼 Interactive Images: {} chapter(s), {per_chapter_text} image(s) per chapter, text model {text_model}{}",
            work.len(),
            if wants_images { format!(", image model {image_model} ({source})") } else { String::new() }
        ) + &if makes_gifs {
            format!(
                "; GIF mode ({}): {gif_count} chapter(s) get GIFs from {video_model}, {} s at {} (experimental, expensive)",
                crate::interactive_gifs::media_label(&s.media),
                s.video_duration,
                s.video_resolution
            )
        } else {
            String::new()
        },
    );
    if probe && wants_images {
        log("info", format!("ℹ️ Interactive Images: the text model {image_model} draws the pictures; it is not known whether it can, so its first image request is the test"));
    }
    if s.image_workers.is_some() && wants_images {
        log("info", format!("⚡ Interactive Images: up to {workers} image request(s) in parallel"));
    }

    let temperature = env.config.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32;
    // Glossarion's config always holds `max_output_tokens` (default 128000), so the runner's
    // `max_tokens` / 8192 fallbacks only apply to a config without it.
    let max_tokens = crate::tsettings::Settings::new(env.config)
        .int("max_output_tokens", 128_000)
        .clamp(1, u32::MAX as i64) as u32;
    let rotators = build_context_rotators(env.config, env.providers, KeyContext::Translation, &text_model);
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let mut ctx = Ctx {
        env,
        s: s.clone(),
        out_dir: out_dir.clone(),
        text_model: text_model.clone(),
        image_model: image_model.clone(),
        rotators,
        temperature,
        max_tokens,
        http,
        route,
        probe_pending: probe,
        workers,
        entries,
        refs,
        names,
        name_map,
        tracker,
        matcher,
        skip_unmentioned,
        max_refs,
        budget,
        css_classes,
        progress,
        result,
        media_plan,
        video_model: video_model.clone(),
        video_rotators: (!video_model.is_empty())
            .then(|| build_context_rotators(env.config, env.providers, KeyContext::Translation, &video_model)),
        ffmpeg,
        expanded: HashSet::new(),
        chapters: chapters.clone(),
        persist: true,
        image_slots: None,
        on_entry: None,
        profile_step: RefOutcome::default(),
    };

    // the characters first, so this run's pictures already use their profiles and pictures
    if wants_images && s.reference_auto && (!ctx.entries.is_empty() || !mention_names.is_empty()) && !env.stopping() {
        match ctx.build_references(&chapters).await {
            Ok(()) => {}
            Err(_) if env.stopping() || !ctx.result.no_image_model.is_empty() => ctx.result.stopped = true,
            Err(e) => ctx.log("warn", format!("⚠️ Interactive Images: the character step failed: {e}")),
        }
    }

    let total = work.len();
    for (i, ch) in work.iter().enumerate() {
        if ctx.result.stopped || env.stopping() {
            ctx.result.stopped = true;
            break;
        }
        ctx.result.processed += 1;
        match ctx.run_chapter(ch).await {
            Ok(status) => match status.as_str() {
                "completed" | "css_only" | "partial" => {
                    ctx.result.completed += 1;
                    ctx.result.changed_files.push(ch.key.clone());
                }
                "rejected" => ctx.result.rejected += 1,
                "skipped" => ctx.result.skipped += 1,
                _ => ctx.result.failed += 1,
            },
            Err(e) => {
                if ctx.stopped() || e.to_string() == STOPPED || !ctx.result.no_image_model.is_empty() {
                    ctx.set_status(&ch.key, "pending", "stopped");
                    ctx.result.stopped = true;
                    break;
                }
                ctx.log("error", format!("❌ Interactive Images {}: {e}", ch.key));
                ctx.set_status(&ch.key, "failed", &e.to_string());
                ctx.result.failed += 1;
                ctx.result.errors.push(format!("{}: {e}", ch.key));
            }
        }
        on_progress(i + 1, total, ctx.result.failed);
    }
    if s.tts && !ctx.result.stopped && !env.stopping() {
        // Enable TTS: after the image work, whatever it made of each chapter (a TTS failure never changes it)
        ctx.tts_pass(&chapters).await;
    }
    let mut result = ctx.result;
    log(
        "info",
        format!(
            "🖼 Interactive Images done: {} built, {} failed, {} rejected, {} skipped{}",
            result.completed,
            result.failed,
            result.rejected,
            result.skipped,
            if result.stopped { " (stopped)" } else { "" }
        ),
    );
    result.recompile = !result.changed_files.is_empty() && s.recompile_after && !result.stopped && book_compiled(&out_dir);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No graceful Stop.
    static RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    fn settings(pairs: Value) -> Settings {
        Settings::from_map(pairs.as_object().unwrap())
    }

    fn entry(kind: &str, translated: &str, raw: &str, gender: &str, description: &str) -> GEntry {
        GEntry {
            kind: kind.into(),
            translated: translated.into(),
            raw: raw.into(),
            aliases: Vec::new(),
            gender: gender.into(),
            description: description.into(),
            ..Default::default()
        }
    }

    fn pick_entries() -> Vec<GEntry> {
        let mut tomas = entry("character", "Tomas", "토마스", "male", "");
        tomas.aliases = vec!["Tom".into()];
        vec![
            entry("character", "Mira", "미라", "female", ""),
            tomas,
            entry("character", "Hana", "하나", "female", ""),
            entry("location", "Greyhaven", "그레이", "", ""),
        ]
    }

    fn counts_of(pairs: &[(&str, usize)]) -> HashMap<String, usize> {
        pairs.iter().map(|(n, c)| (n.to_string(), *c)).collect()
    }

    #[test]
    fn pick_mentions_count_every_spelling_in_any_case() {
        let spellings = pick_spellings(&pick_entries());
        assert_eq!(spellings[1], ("Tomas".to_string(), vec!["tom".to_string(), "tomas".into(), "토마스".into()]));
        let text = "<p>TOMAS met Mira.</p><p>\"Tom!\" Mira called. tomas waved.</p><p>Greyhaven slept.</p>";
        assert_eq!(
            mention_counts([text], &spellings),
            counts_of(&[("Mira", 2), ("Tomas", 3), ("Hana", 0), ("Greyhaven", 1)])
        );
    }

    #[test]
    fn pick_mentions_count_cjk_raw_names_anywhere() {
        let spellings = pick_spellings(&pick_entries());
        let chapters = ["<p>미라는 토마스를 보았다.</p>", "<p>토마스가 웃었다. 미라와 토마스는 그레이로 갔다.</p>"];
        assert_eq!(
            mention_counts(chapters, &spellings),
            counts_of(&[("Mira", 2), ("Tomas", 3), ("Hana", 0), ("Greyhaven", 1)])
        );
    }

    #[test]
    fn pick_mentions_are_whole_latin_words_and_the_longest_spelling_wins() {
        let entries = vec![
            entry("character", "Kim Cheolsu", "김철수", "", ""),
            entry("character", "Kim", "김", "", ""),
            entry("character", "Mira", "", "", ""),
        ];
        let text = "Kim Cheolsu nodded. Kim smiled. Mirage, Miranda and Mira. kim  cheolsu again. Kimchi.<br/>\
                    <!-- Mira --><script>Mira</script>김철수와 김";
        assert_eq!(
            mention_counts([text], &pick_spellings(&entries)),
            counts_of(&[("Kim Cheolsu", 3), ("Kim", 1), ("Mira", 1)])
        );
        // a spelling two entries share counts for both
        let mut lee = entry("character", "Lee", "", "", "");
        lee.aliases = vec!["Teacher".into()];
        let mut park = entry("character", "Park", "", "", "");
        park.aliases = vec!["Teacher".into()];
        assert_eq!(
            mention_counts(["Teacher Lee and the teacher."], &pick_spellings(&[lee, park])),
            counts_of(&[("Lee", 3), ("Park", 2)])
        );
    }

    #[test]
    fn pick_frequency_order_keeps_glossary_order_for_ties_and_caches() {
        let names: Vec<String> = ["Mira", "Tomas", "Hana", "Greyhaven"].iter().map(|s| s.to_string()).collect();
        let counts = counts_of(&[("Mira", 1), ("Tomas", 5), ("Hana", 1), ("Greyhaven", 0)]);
        assert_eq!(frequency_order(&names, &counts), vec!["Tomas", "Mira", "Hana", "Greyhaven"]);
        assert_eq!(PICK_SORT_TEXTS, ["Most frequent", "Glossary order"]);
        // no source file: the translated chapters; cached until a file changes
        let dir = tempfile::tempdir().unwrap();
        let chapter = dir.path().join("response_001.html");
        std::fs::write(&chapter, "<p>하나 하나 토마스</p>").unwrap();
        let spellings = pick_spellings(&pick_entries());
        let missing = dir.path().join("no-source.epub");
        let (counts, kind) = pick_frequencies(dir.path(), &missing, &[chapter.clone()], &spellings);
        assert_eq!((kind, counts["Hana"], counts["Tomas"]), ("translated", 2, 1));
        std::fs::write(&chapter, "<p>하나 하나 하나 하나 토마스</p>").unwrap();
        let (counts, _) = pick_frequencies(dir.path(), &missing, &[chapter.clone()], &spellings);
        assert_eq!(counts["Hana"], 4);
        // a source text file wins over the translation
        let source = dir.path().join("book.txt");
        std::fs::write(&source, "미라 미라 미라").unwrap();
        let (counts, kind) = pick_frequencies(dir.path(), &source, &[chapter], &spellings);
        assert_eq!((kind, counts["Mira"], counts["Hana"]), ("source", 3, 0));
    }

    fn geum_entries() -> Vec<GEntry> {
        vec![
            entry("character", "Dr. Geum", "금 박사", "female", "A scientist in a lab coat"),
            entry("character", "Geum Ba-ri", "금바리", "", "Her childhood name"),
            entry("character", "H-1124", "초상현상 H-1124", "", "Her anomaly designation"),
            entry("character", "Ha-rin", "하린", "female", "A student"),
        ]
    }

    fn geum_tracker() -> Value {
        json!({"entries": {
            "금 박사": {"raw_name": "금 박사", "relations": {
                "금바리": {"target_raw": "금바리", "occurrences": [], "same_character": true},
                "초상현상 h-1124": {"target_raw": "초상현상 H-1124", "occurrences": [], "same_character": true},
                "하린": {"target_raw": "하린", "occurrences": [{"label": "Teacher", "chapter_num": 1}]}
            }}
        }})
    }

    #[test]
    fn linked_names_merge_into_one_character() {
        let entries = merge_linked_entries(geum_entries(), Some(&geum_tracker()));
        assert_eq!(entries.len(), 2);
        let refs = References::default();
        let s = Settings::default();
        // the candidate list shows the main only
        assert_eq!(selected_characters(&entries, &s, &refs), vec!["Dr. Geum", "Ha-rin"]);
        assert_eq!(character_names(&entries, &refs), vec!["Dr. Geum", "Ha-rin"]);
        // Pick characters lists the other names under the main one
        let links = pick_links(&entries);
        let others: Vec<&str> = links["Dr. Geum"].iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!((links.len(), others), (1, vec!["Geum Ba-ri", "H-1124"]));
        // a planned alias resolves to the main (references and profiles are the main's)
        let map = glossary_name_map(&entries, &refs);
        assert_eq!(match_name("Geum Ba-ri", &map).as_deref(), Some("Dr. Geum"));
        assert_eq!(match_name("h-1124", &map).as_deref(), Some("Dr. Geum"));
        // passages of every name of the group
        let spellings = vec![("Dr. Geum".to_string(), character_spellings(&entries, "Dr. Geum"))];
        let htmls = vec!["<p>Geum Ba-ri ran home.</p><p>H-1124 stirred.</p><p>Ha-rin waited.</p>".to_string()];
        let found = find_passages(htmls, &spellings, 5, 0, None);
        assert_eq!(found["Dr. Geum"], vec!["Geum Ba-ri ran home.", "H-1124 stirred."]);
        // the glossary entry text of every name
        assert_eq!(
            character_entry_text(&entries, "Dr. Geum", &s),
            "Dr. Geum: A scientist in a lab coat\nGeum Ba-ri: Her childhood name\nH-1124: Her anomaly designation"
        );
        let m = MentionMatcher::new(&entries, &["Dr. Geum".to_string(), "Ha-rin".to_string()]);
        assert_eq!(m.mentioned("Geum Ba-ri smiled."), vec!["Dr. Geum"]);
        let scene = vec!["Dr. Geum".to_string()];
        let text = relevant_glossary_entries_text(&entries, &scene, "", &s);
        assert!(text.contains("Geum Ba-ri: Her childhood name"));
    }

    #[test]
    fn without_links_the_rows_are_unchanged() {
        assert_eq!(merge_linked_entries(geum_entries(), None), geum_entries());
        let unlinked = json!({"entries": {"금 박사": {"relations": {"금바리": {"occurrences": [{"label": "Nickname", "chapter_num": 1}]}}}}});
        assert_eq!(merge_linked_entries(geum_entries(), Some(&unlinked)), geum_entries());
        let s = Settings::default();
        assert_eq!(character_entry_text(&geum_entries(), "Dr. Geum", &s), "Dr. Geum: A scientist in a lab coat");
        // the tracker is read only while relations tracking is on
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("relations_tracker.json"), geum_tracker().to_string()).unwrap();
        let off = json!({}).as_object().unwrap().clone();
        assert!(load_relations_tracker(&off, tmp.path()).is_none());
        let on = json!({"glossary_enable_relations_tracker": true}).as_object().unwrap().clone();
        assert!(load_relations_tracker(&on, tmp.path()).is_some());
    }

    #[test]
    fn an_alias_hosts_the_group_when_the_main_has_no_row() {
        let rows = vec![
            entry("character", "Geum Ba-ri", "금바리", "", "Her childhood name"),
            entry("character", "H-1124", "초상현상 H-1124", "", ""),
        ];
        let merged = merge_linked_entries(rows, Some(&geum_tracker()));
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].translated, "Geum Ba-ri");
        assert!(merged[0].aliases.iter().any(|a| a == "H-1124"));
        assert_eq!(merged[0].linked, vec![("H-1124".to_string(), String::new())]);
    }

    #[test]
    fn gif_mode_settings_use_pyside6_defaults() {
        let s = Settings::default();
        assert_eq!(s.media, "images");
        assert_eq!(s.gif_prompt, DEFAULT_GIF_PROMPT);
        assert!(s.gif_prompt.starts_with("Animate this scene as a {duration}-second clip.\nArt style: {art_style}\n"));
        assert_eq!((s.video_duration.as_str(), s.video_resolution.as_str()), ("5", "480p"));
        assert_eq!((s.image_skip_range, s.gif_skip_range, s.gif_range_set), ((1, 1), (1, 1), false));
        assert_eq!(s.video_model, "");
        let s = settings(json!({
            "interactive_images_media": "Mixed (experimental, expensive)",
            "interactive_images_gif_prompt": "  ",
            "interactive_images_video_model": " nanogpt/kling-v2 ",
            "interactive_images_gif_skip_range": "10",
            "nanogpt_video_duration": "10",
        }));
        assert_eq!(s.media, "mixed");
        assert_eq!(s.gif_prompt, DEFAULT_GIF_PROMPT, "a blank GIF prompt is the default");
        assert_eq!(s.video_model, "nanogpt/kling-v2");
        assert_eq!((s.gif_skip_range, s.gif_range_set), ((10, 10), true));
        assert_eq!(s.video_duration, "10");
        let cfg = json!({"model": "nanogpt/seedance-lite"});
        assert_eq!(resolve_video_model(&Settings::default(), cfg.as_object().unwrap()), "nanogpt/seedance-lite");
        let cfg = json!({"model": "gpt-4o"});
        assert_eq!(resolve_video_model(&Settings::default(), cfg.as_object().unwrap()), "");
        let filled = fill_placeholders(
            DEFAULT_GIF_PROMPT,
            &[
                ("duration", "5".into()),
                ("scene_prompt", "A duel at dawn.".into()),
                ("characters", "Mira".into()),
                ("art_style", "".into()),
                ("reference_list", "".into()),
            ],
            &LINE_DROP_PLACEHOLDERS,
        );
        assert!(filled.starts_with("Animate this scene as a 5-second clip.\nA duel at dawn.\nCharacters: Mira\n"), "{filled}");
    }

    #[test]
    fn settings_use_pyside6_defaults_and_clamps() {
        let s = Settings::default();
        assert_eq!(s.text_model, "");
        assert_eq!(s.image_model, "");
        assert_eq!(s.max_references, 5);
        assert_eq!(s.resolution, "1K");
        assert_eq!(s.aspect_ratio, "3:4");
        assert_eq!(s.aspect_choices, vec!["1:1", "3:4", "4:3", "16:9"]);
        assert_eq!(s.subjects, "characters");
        assert!(s.include_gender && s.reference_auto && s.skip_without_glossary && s.recompile_after);
        assert!(!s.auto_after_translation);
        assert_eq!(s.reference_mode, "characters");
        assert!(s.reference_custom_types.is_empty());
        assert_eq!((s.reference_min_chars, s.reference_max_characters, s.profile_max_passages), (3, 12, 12));
        assert_eq!(s.image_workers, None);
        assert_eq!(s.per_chapter, 1);
        assert_eq!(s.planner_prompt, DEFAULT_PLANNER_PROMPT);

        let s = settings(json!({
            "interactive_images_max_references": 99,
            "interactive_images_reference_min_chars": "-4",
            "interactive_images_reference_max_characters": "500",
            "interactive_images_profile_max_passages": 0,
            "interactive_images_image_workers": "40",
            "interactive_images_subjects": "dragons",
            "interactive_images_reference_mode": " Custom ",
            "interactive_images_reference_custom_types": "Character, Place ,character",
            "interactive_images_aspect_choices": ["16:9", "nope", "1:1"],
            "interactive_images_auto_after_translation": "yes",
            "interactive_images_recompile_after": false,
            "interactive_images_include_gender": "off",
            "interactive_images_skip_without_glossary": 0,
            "interactive_images_reference_auto": "0",
            "interactive_images_resolution": "",
            "interactive_images_aspect_ratio": "",
            "interactive_images_text_model": "  gemini-2.5-flash ",
            "interactive_images_image_model": "gemini-3-pro-image-preview",
        }));
        assert_eq!(s.max_references, 14);
        assert_eq!(s.reference_min_chars, 0);
        assert_eq!(s.reference_max_characters, 200);
        assert_eq!(s.profile_max_passages, 1);
        assert_eq!(s.image_workers, Some(16));
        assert_eq!(s.subjects, "characters");
        assert_eq!(s.reference_mode, "custom");
        assert_eq!(s.reference_custom_types, vec!["character", "place"]);
        assert_eq!(s.aspect_choices, vec!["1:1", "16:9"]);
        assert!(s.auto_after_translation);
        assert!(!s.recompile_after && !s.include_gender && !s.skip_without_glossary && !s.reference_auto);
        assert_eq!(s.resolution, "1K");
        assert_eq!(s.aspect_ratio, "auto");
        assert_eq!(s.text_model, "gemini-2.5-flash");
        assert_eq!(s.image_model, "gemini-3-pro-image-preview");
        assert_eq!(settings(json!({"interactive_images_image_workers": "auto"})).image_workers, None);
        assert_eq!(settings(json!({"interactive_images_image_workers": 3})).image_workers, Some(3));
    }

    const FACE_SKIRT_LINE: &str = "Face visible: no full-face mask or helmet unless the profile says they always wear one. A woman or girl wears a short skirt rather than trousers, jeans or a long skirt, with bare legs (no socks, stockings or tights), unless the profile says otherwise.";

    #[test]
    fn the_reference_sheet_is_a_turnaround_with_the_face_and_skirt_line() {
        // PySide6 prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT: 749 characters
        assert_eq!(DEFAULT_REFERENCE_PROMPT.chars().count(), 749);
        assert!(DEFAULT_REFERENCE_PROMPT.ends_with("Appearance: {character_profile}\nThis sheet: {sheet_outfit}\n{reference_list}"));
        assert_eq!(REFERENCE_ASPECT, "3:2");
        let s = Settings::default();
        assert_eq!(s.art_style, "Anime illustration");
        assert_eq!(DEFAULT_ART_STYLE.len(), 18);
        assert_eq!(
            reference_request_text(&s, "Mira", "Mira: a young mage", "Tall, silver hair.", &[], None),
            format!(
                "Art style: Anime illustration\nCharacter reference sheet of Mira: the same character drawn full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text. Every view shows the same character with the same details: the close-up adds nothing the other views do not show.\nArms relaxed at the sides, legs straight, simple hands with five fingers each.\n{FACE_SKIRT_LINE}\nMira: a young mage\nAppearance: Tall, silver hair."
            )
        );
        assert_eq!(
            reference_request_text(&s, "Mira", "", "", &[], None),
            format!(
                "Art style: Anime illustration\nCharacter reference sheet of Mira: the same character drawn full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text. Every view shows the same character with the same details: the close-up adds nothing the other views do not show.\nArms relaxed at the sides, legs straight, simple hands with five fingers each.\n{FACE_SKIRT_LINE}"
            )
        );
        let picked = vec![(None, "references/style_1.png".to_string()), (Some("Hana".to_string()), "references/hana_1.png".to_string())];
        assert!(reference_request_text(&s, "Mira", "Mira: a young mage", "Tall.", &picked, None).ends_with(
            "Appearance: Tall.\nImage 1: art style reference: use only its art style (line weight, eye style, shading and colours). Do not reuse any of its characters: draw the character as described\nImage 2: Hana"
        ));
        assert_eq!(
            s.placeholder_text("style_reference"),
            "art style reference: use only its art style (line weight, eye style, shading and colours). Do not reuse any of its characters: draw the character as described"
        );
    }

    #[test]
    fn earlier_reference_defaults_become_the_new_one_but_an_edited_one_stays() {
        // the draft before {reference_list} and the simple-pose line (188 characters)
        let previous = POSE_DEFAULT_REFERENCE_PROMPT
            .replace("\n{reference_list}", "")
            .replace("Arms relaxed at the sides, legs straight, simple hands with five fingers each.\n", "");
        assert_eq!(previous, PRIOR_DEFAULT_REFERENCE_PROMPT);
        assert_eq!(previous.chars().count(), 188);
        for old in [PRIOR_DEFAULT_REFERENCE_PROMPT, POSE_DEFAULT_REFERENCE_PROMPT] {
            assert_eq!(settings(json!({"interactive_images_reference_prompt": old})).reference_prompt, DEFAULT_REFERENCE_PROMPT);
        }
        let edited = format!("{POSE_DEFAULT_REFERENCE_PROMPT}\nNo text.");
        let done = json!([SHEETS_PRIORITY_MIGRATION]);
        assert_eq!(
            settings(json!({"interactive_images_reference_prompt": edited, PROMPT_MIGRATIONS_KEY: done})).reference_prompt,
            edited
        );
        // before the one-time migration ran, the edited prompt gets its "This sheet" line in memory
        assert_eq!(
            settings(json!({"interactive_images_reference_prompt": edited})).reference_prompt,
            edited.replace("{reference_list}", "This sheet: {sheet_outfit}\n{reference_list}")
        );
    }

    #[test]
    fn the_old_default_art_style_becomes_the_new_one_but_an_edited_one_stays() {
        // "clean line art, cel shading" contradicted an attached art-style picture
        assert_eq!(settings(json!({"interactive_images_art_style": OLD_DEFAULT_ART_STYLE})).art_style, "Anime illustration");
        let edited = format!("{OLD_DEFAULT_ART_STYLE}, soft");
        assert_eq!(settings(json!({"interactive_images_art_style": edited})).art_style, edited);
        assert_eq!(upgrade_old_art_style("Watercolor".into()), "Watercolor");
        assert_eq!(settings(json!({"interactive_images_art_style": ""})).art_style, "");
    }

    #[test]
    fn image_workers_follow_the_setting_or_the_batch_size() {
        let auto = Settings::default();
        assert_eq!(image_workers(&auto, false, 8), 1);
        assert_eq!(image_workers(&auto, true, 8), 8);
        assert_eq!(image_workers(&auto, true, 99), 16);
        let three = settings(json!({"interactive_images_image_workers": "3"}));
        assert_eq!(image_workers(&three, false, 8), 3);
    }

    #[test]
    fn placeholders_fill_by_name_and_drop_empty_lines() {
        let out = fill_placeholders(
            "A {x}\n{gone}\n{\"json\": 1} {unknown}",
            &[("x", "1".into()), ("gone", String::new())],
            &["gone"],
        );
        assert_eq!(out, "A 1\n{\"json\": 1} {unknown}");
    }

    #[test]
    fn blocks_number_leaf_paragraphs_and_skip_figures() {
        let html = "<html><head><title>T</title></head><body><h1>Chapter 1</h1><div><p>One &amp; <b>two</b>.</p><p></p></div>\
<ul><li>Item a</li><li>Item b</li></ul><figure class=\"glx-figure\" data-glx=\"img\"><div>x</div></figure><table><tr><td><p>cell</p></td></tr></table></body></html>";
        let blocks = number_blocks(html);
        let texts: Vec<&str> = blocks.iter().map(|b| b.text.as_str()).collect();
        assert_eq!(texts, vec!["Chapter 1", "One & two .", "Item a", "Item b", "cell"]);
        let ul_end = html.find("</ul>").unwrap() + 5;
        assert_eq!(blocks[2].insert_at, ul_end);
        assert_eq!(blocks[3].insert_at, ul_end);
        assert_eq!(&html[blocks[1].start..blocks[1].start + 2], "<p");
        assert_eq!(blocks[1].n, 2);
    }

    #[test]
    fn apply_strip_and_text_check_round_trip() {
        let html = "<html><body><p>Hello.</p><p>World.</p></body></html>";
        let blocks = number_blocks(html);
        let placed = apply_plan(html, &[(blocks[0].insert_at, image_src("Glossarion_ch001_1.png"))], &[], true);
        assert!(placed.contains("<figure class=\"glx-figure\" data-glx=\"img\"><img class=\"glx-illustration\" src=\"Interactive_Images/Glossarion_ch001_1.png\" alt=\"\"/></figure><p>World.</p>"));
        assert!(placed.contains(BOOK_WRAPPER_OPEN));
        assert!(check_text_unchanged(html, &placed).is_ok());
        assert!(has_injections(&placed));
        assert_eq!(strip_injections(&placed), html);
        assert!(check_text_unchanged(html, "<p>Hello.</p><p>Changed.</p>").is_err());
        let removed = remove_figure(&placed, "Interactive_Images/Glossarion_ch001_1.png");
        assert!(!removed.contains("<figure"));
        let marked = "<p class=\"mine glx-x\" data-glx-cls=\"glx-x\">a</p>";
        assert_eq!(strip_injections(marked), "<p class=\"mine\">a</p>");
    }

    #[test]
    fn plans_parse_cap_and_match_glossary_names() {
        let reply = "Here you go:\n```json\n{\"images\":[{\"after_paragraph\":\"[2]\",\"quote\":\"World\",\"characters\":\"mira, Bob\",\"prompt\":\"Mira waves\"},{\"after_paragraph\":1,\"prompt\":\"\"},{\"after_paragraph\":1,\"prompt\":\"second\"}],\"classes\":[{\"paragraph\":1,\"class\":\"glx-x\"}]}\n```";
        let map = vec![("Mira".to_string(), "Mira Valen".to_string())];
        let plan = parse_plan(reply, &[], 1, &map).unwrap();
        assert_eq!(plan.images.len(), 1);
        assert_eq!(plan.images[0].after_paragraph, 2);
        assert_eq!(plan.images[0].characters, vec!["mira", "Bob"]);
        assert_eq!(plan.images[0].matched, vec![("mira".to_string(), "Mira Valen".to_string())]);
        assert!(plan.warnings.iter().any(|w| w == "kept 1 of 2 images"));
        assert!(plan.warnings.iter().any(|w| w.contains("dropped unknown class")));
        assert!(parse_plan("no json here", &[], 1, &map).is_err());
        // a class of the active style is kept (with its paragraph), any other dropped
        let allowed = vec!["glx-x".to_string()];
        let plan = parse_plan(reply, &allowed, 1, &map).unwrap();
        assert_eq!(plan.classes, vec![PlannedClass { paragraph: 1, quote: String::new(), css_class: "glx-x".into() }]);
        assert!(!plan.warnings.iter().any(|w| w.contains("dropped unknown class")));
        let a = Plan { classes: vec![PlannedClass { paragraph: 5, ..Default::default() }], ..Default::default() };
        let b = Plan { classes: vec![PlannedClass { paragraph: 2, ..Default::default() }], ..Default::default() };
        let merged = merge_plans(vec![a, b], 1);
        assert_eq!(merged.classes.iter().map(|c| c.paragraph).collect::<Vec<_>>(), vec![2, 5]);
    }

    #[test]
    fn blocks_are_located_by_number_or_quote() {
        let blocks = number_blocks("<p>The first paragraph.</p><p>Second one here.</p><p>Third and last.</p>");
        assert_eq!(locate_block(&blocks, 2, "Second one").unwrap().n, 2);
        assert_eq!(locate_block(&blocks, 1, "Third and").unwrap().n, 3);
        assert_eq!(locate_block(&blocks, 3, "").unwrap().n, 3);
        assert!(locate_block(&blocks, 1, "Completely different words").is_none());
        assert!((seq_ratio("abcd", "abcf") - 0.75).abs() < 1e-9);
    }

    #[test]
    fn a_pick_takes_any_entry_type_and_survives_a_save() {
        let entries = vec![
            entry("character", "Mira Valen", "미라", "female", "A knight"),
            entry("character", "Al", "알", "male", ""),
            entry("place", "Castle Dorn", "성", "", ""),
            entry("", "Mana", "마나", "", ""),
        ];
        assert_eq!(
            pick_pool(&entries),
            vec![
                ("Mira Valen".to_string(), "character".to_string()),
                ("Al".into(), "character".into()),
                ("Castle Dorn".into(), "place".into()),
                ("Mana".into(), "character".into()),
            ]
        );
        let s = settings(json!({"interactive_images_reference_max_characters": 1}));
        let mut refs = References::default();
        // no pick: the filter (characters with 3+ letters: Mira Valen, Mana) and the cap choose
        assert_eq!(pick_state_text(&entries, &s, &refs), "None picked: the first 1 of 2 in glossary order (Max characters)");
        assert_eq!(selected_glossary_reference_characters(&entries, &s, &refs), vec!["Mira Valen"]);
        // picked by raw name / any type, in glossary order, no cap, past the minimum letters
        refs.picked = Some(clean_picked_names(&["성".into(), " al ".into(), "AL".into(), "Ghost".into()]));
        assert_eq!(refs.picked.as_deref().unwrap(), ["성", "al", "Ghost"]);
        assert_eq!(selected_reference_characters(&entries, &s, &refs), vec!["Al", "Castle Dorn"]);
        assert_eq!(selected_glossary_reference_characters(&entries, &s, &refs), vec!["Al", "Castle Dorn"]);
        assert_eq!(selected_characters(&entries, &s, &refs), vec!["Mira Valen", "Mana", "Al", "Castle Dorn"]);
        assert_eq!(pick_state_text(&entries, &s, &refs), "Picked by you: 2 of 4 glossary entries (Max characters is not used)");
        // saving the list keeps Ghost (not in the glossary), drops what was unticked
        assert_eq!(updated_pick(&entries, &refs, &["Mana".into()]), vec!["Mana", "Ghost"]);
        // references.json keeps the pick (PySide6 reads the same key); no key = never picked
        let back = {
            let dir = tempfile::tempdir().unwrap();
            refs.save(dir.path()).unwrap();
            References::load(dir.path())
        };
        assert_eq!(back.picked, refs.picked);
        assert!(References::default().to_json().get("picked").is_none());
        refs.picked = Some(Vec::new());
        assert!(selected_reference_characters(&entries, &s, &refs).is_empty());
    }

    #[test]
    fn glossary_gender_cells_become_labels() {
        assert_eq!(gender_label(" female "), "Female");
        assert_eq!(gender_label("MALE"), "Male");
        assert_eq!(gender_label("non-binary"), "Non-binary");
        for blank in ["", "  ", "Unknown", "N/A", "na", "None", "null", "-", "?"] {
            assert_eq!(gender_label(blank), "", "{blank:?}");
        }
        let mut alias = entry("character", "Hana", "하나", "", "");
        alias.aliases = vec!["Mira".into()];
        let entries = vec![
            entry("character", "Mira", "미라", "female", ""),
            entry("character", "Tomas", "토마스", "Male", ""),
            entry("character", "Kael", "카엘", "unknown", ""),
            entry("character", "Rin", "린", "female", ""),
            entry("character", "Rin", "린2", "male", ""),
            alias,
        ];
        // Hana's alias "Mira" has no gender: Mira stays Female
        assert_eq!(entry_gender(&entries, "mira"), "Female");
        assert_eq!(entry_gender(&entries, "Kael"), "");
        assert_eq!(entry_gender(&entries, "Rin"), "", "the entries disagree");
        assert_eq!(entry_gender(&entries, "Nobody"), "");
        let names: Vec<String> = ["Mira", "Tomas", "Kael", "Rin"].iter().map(|s| s.to_string()).collect();
        let g = entry_genders(&entries, &names);
        assert_eq!(g["Mira"], "Female");
        assert_eq!(g["Tomas"], "Male");
        assert_eq!(g["Kael"], "");
        assert_eq!(g["Rin"], "");
    }

    #[test]
    fn a_typed_character_is_the_card_of_its_shown_original_or_other_name() {
        let mut mira = entry("character", "Mira Vale", "미라", "", "");
        mira.aliases = vec!["Lamp Girl".into(), "Hana".into()];
        let entries = vec![entry("place", "Lamp Girl", "성", "", ""), mira, entry("character", "Hana", "하나", "", ""), entry("character", "Rin", "린", "", "")];
        let mut refs = References::default();
        refs.add_character("Mira Vale");
        refs.set_profile("Hana", "Tall.");
        let count = |refs: &References| refs.characters.len();
        for typed in ["mira vale", " 미라 ", "Mira  Vale"] {
            assert_eq!(refs.add_typed_character(&entries, typed), "Mira Vale", "{typed}");
        }
        // a shown name before another entry's alias, also for a card that has a profile only
        assert_eq!(refs.add_typed_character(&entries, "hana"), "Hana");
        assert_eq!(count(&refs), 1);
        // no card yet: the glossary's name gets it, once; an unknown name is a new character
        assert_eq!((refs.add_typed_character(&entries, "린"), refs.add_typed_character(&entries, "rin")), ("Rin".into(), "Rin".into()));
        assert_eq!(count(&refs), 2);
        assert_eq!(refs.add_typed_character(&entries, " New  One "), "New One");
        assert_eq!((refs.add_typed_character(&entries, "  "), count(&refs)), (String::new(), 3));
        // the search's original name is the card's own entry's, not that of an entry with this alias
        let index = SpellingIndex::new(&entries);
        assert_eq!((index.raw_name("hana"), index.raw_name("Mira Vale"), index.raw_name("Nobody")), ("하나".into(), "미라".into(), String::new()));
    }

    #[test]
    fn the_spelling_index_finds_what_a_glossary_pass_finds() {
        let mut mira = entry("character", "Mira Valen", "미라", "female", "A knight");
        mira.aliases = vec!["Lamp  Girl".into()];
        let entries = vec![
            mira,
            entry("character", "Valen Dorn", "발렌", "male", ""),
            entry("place", "Castle Dorn", "성", "", ""),
            entry("character", "mira valen", "미라2", "", "Second row"),
        ];
        let index = SpellingIndex::new(&entries);
        for name in ["Mira Valen", "lamp girl", "성", "Nobody", "", "Valen Dorn"] {
            let linear: Vec<&GEntry> = entries
                .iter()
                .filter(|e| {
                    std::iter::once(&e.translated)
                        .chain(std::iter::once(&e.raw))
                        .chain(e.aliases.iter())
                        .any(|s| !norm_space(s).is_empty() && fold(&norm_space(s)) == fold(&norm_space(name)))
                })
                .collect();
            assert_eq!(index.entries_of(name), linear, "{name}");
            assert_eq!(character_entries(&entries, name), linear, "{name}");
        }
        // "Valen" is shared with Valen Dorn, so it is no spelling of Mira; "Mira" is hers alone
        assert_eq!(index.spellings("Mira Valen"), vec!["Mira Valen", "Lamp Girl", "Mira"]);
        let s = Settings::default();
        assert_eq!(index.entry_text("Mira Valen", &s), character_entry_text(&entries, "Mira Valen", &s));
    }

    #[test]
    fn a_big_glossary_pick_does_not_read_the_glossary_per_name() {
        // the owner's book: 1198 entries, 235 picked (Python took minutes before its index)
        let entries: Vec<GEntry> = (0..1198)
            .map(|i| {
                let mut e = entry(if i % 3 == 0 { "place" } else { "character" }, &format!("Name {i}"), &format!("이름{i}"), "female", "");
                e.aliases = vec![format!("Alias {i}"), format!("Other {i}")];
                e
            })
            .collect();
        let mut refs = References::default();
        refs.picked = Some((0..235).map(|i| format!("Name {}", i * 5)).collect());
        let s = Settings::default();
        let start = std::time::Instant::now();
        let ticked = selected_glossary_reference_characters(&entries, &s, &refs);
        let _ = pick_state_text(&entries, &s, &refs);
        let saved = updated_pick(&entries, &refs, &ticked[1..]);
        let pool: Vec<String> = pick_pool(&entries).into_iter().map(|(n, _)| n).collect();
        let genders = entry_genders(&entries, &pool);
        // before the index, updated_pick alone read the glossary 1198 times per earlier pick
        assert!(start.elapsed() < std::time::Duration::from_secs(5), "took {:?}", start.elapsed());
        assert_eq!(ticked.len(), 235);
        assert_eq!(saved.len(), 234);
        assert_eq!(genders.len(), 1198);
    }

    #[test]
    fn character_selection_follows_type_mode_letters_and_cap() {
        let entries = vec![
            entry("character", "Mira Valen", "미라", "female", "A knight"),
            entry("character", "Al", "알", "male", ""),
            entry("place", "Castle Dorn", "성", "", ""),
            entry("term", "Mana", "마나", "", ""),
        ];
        let refs = References::default();
        let s = Settings::default();
        assert_eq!(selected_characters(&entries, &s, &refs), vec!["Mira Valen"]);
        let s = settings(json!({"interactive_images_reference_min_chars": 0}));
        assert_eq!(selected_characters(&entries, &s, &refs), vec!["Mira Valen", "Al"]);
        let s = settings(json!({"interactive_images_reference_mode": "custom", "interactive_images_reference_custom_types": ["places"]}));
        assert_eq!(selected_characters(&entries, &s, &refs), vec!["Castle Dorn"]);
        let s = settings(json!({"interactive_images_reference_mode": "all", "interactive_images_reference_max_characters": 2}));
        assert_eq!(selected_reference_characters(&entries, &s, &refs), vec!["Mira Valen", "Castle Dorn"]);
        let s = settings(json!({"interactive_images_reference_mode": "all", "interactive_images_reference_max_characters": 0}));
        assert_eq!(selected_reference_characters(&entries, &s, &refs).len(), 3);
    }

    #[test]
    fn mentions_use_whole_words_and_unique_name_parts() {
        let entries = vec![entry("character", "Mira Valen", "미라", "", ""), entry("character", "Bob", "밥", "", "")];
        let m = MentionMatcher::new(&entries, &["Mira Valen".to_string(), "Bob".to_string()]);
        assert_eq!(m.mentioned("Then Mira smiled."), vec!["Mira Valen"]);
        assert!(m.mentioned("A Mirage and Bobby.").is_empty());
        assert_eq!(m.mentioned("bob left"), vec!["Bob"]);
    }

    #[test]
    fn passages_and_profile_request() {
        let entries = vec![entry("character", "Mira", "미라", "female", "A knight")];
        let htmls = vec![
            "<p>Mira drew her sword.</p><p>Nothing here.</p>".to_string(),
            "<p>Mira laughed.</p><p>Mira slept.</p>".to_string(),
        ];
        let spellings = vec![("Mira".to_string(), character_spellings(&entries, "Mira"))];
        let found = find_passages(htmls, &spellings, 2, 0, None);
        assert_eq!(found["Mira"], vec!["Mira drew her sword.", "Mira laughed."]);
        let s = Settings::default();
        let genders = character_genders(&entries, None, None);
        let text = profile_request_text(
            &s,
            "Mira",
            &character_entry_text(&entries, "Mira", &s),
            &gender_line_text(genders.get("Mira"), &s),
            &found["Mira"],
            "",
        );
        // no narrator: the {narrator} line is removed
        assert!(text.starts_with(
            "Describe how Mira looks, for an illustrator.\nMira: A knight\nGender: female\nPassages from the novel"
        ));
        let off = settings(json!({"interactive_images_include_gender": false}));
        let text = profile_request_text(&off, "Mira", "", &gender_line_text(genders.get("Mira"), &off), &[], "");
        assert!(!text.contains("Gender"));
        assert_eq!(format_character("Mira", genders.get("Mira"), &s), "Mira (female)");
        assert_eq!(format_character("Mira", genders.get("Mira"), &off), "Mira");
    }

    #[test]
    fn the_narrators_first_person_looks_are_its_passages() {
        // PySide6 test_the_narrators_first_person_looks_are_its_passages
        let chapter = concat!(
            "<html><body><p>Dr. Geum signed the form.</p><p>I nodded and walked away.</p>",
            "<p>I shrugged my shoulders and my eyes widened.</p>",
            "<p>I threw on my lab coat and got up from my seat.</p>",
            "<p>\"My hair is a mess,\" Kang said.</p>",
            "<p>I checked my face in the mirror. A pretty brown-haired girl stared back.</p>",
            "<p>Kang wore a gray suit.</p></body></html>"
        )
        .to_string();
        let spellings = vec![
            ("Dr. Geum".to_string(), vec!["Dr. Geum".to_string()]),
            ("Kang".to_string(), vec!["Kang".to_string()]),
        ];
        let found = find_passages(vec![chapter.clone()], &spellings, 5, 0, Some("dr. geum"));
        assert_eq!(
            found["Dr. Geum"],
            vec![
                "Dr. Geum signed the form.",
                "I threw on my lab coat and got up from my seat.",
                "I checked my face in the mirror. A pretty brown-haired girl stared back.",
            ]
        );
        // a gesture ("I shrugged my shoulders") says nothing about looks
        assert!(!narrator_looks("I shrugged my shoulders and my eyes widened."));
        assert!(!narrator_looks("The geologist who had come to my office was wearing work clothes."));
        assert_eq!(found["Kang"], vec!["\"My hair is a mess,\" Kang said.", "Kang wore a gray suit."]);
        // without a narrator only the named paragraph is hers
        assert_eq!(find_passages(vec![chapter], &spellings, 5, 0, None)["Dr. Geum"], vec!["Dr. Geum signed the form."]);
        // quoted speech is not narration
        assert!(!narrator_looks("\"I wore my best coat,\" she said."));
        assert!(narrator_looks("I pulled my lab coat tighter around myself."));
        // a narrator with no spelling of its own still gets its first-person passages
        let only = vec![("Me".to_string(), Vec::new())];
        let found = find_passages(vec!["<p>I adjusted my silver cloak.</p><p>Rain.</p>".to_string()], &only, 5, 0, Some("me"));
        assert_eq!(found["Me"], vec!["I adjusted my silver cloak."]);
    }

    #[test]
    fn passages_prefer_appearance_and_carry_the_next_description() {
        let spellings = vec![("Mira".to_string(), vec!["Mira".to_string()])];
        let html = concat!(
            "<p>Mira arrived.</p><p>Mira sat down.</p><p>Mira laughed.</p>",
            "<p>Mira tied her silver hair and wore a cloak.</p><p>Her eyes were pale.</p>"
        )
        .to_string();
        let found = find_passages(vec![html], &spellings, 2, 0, None);
        // the first mention, then the one with the most appearance words (with the unnamed
        // description after it), in reading order
        assert_eq!(
            found["Mira"],
            vec!["Mira arrived.", "Mira tied her silver hair and wore a cloak. Her eyes were pale."]
        );
    }

    #[test]
    fn the_narrators_profile_request_says_who_i_is() {
        let s = Settings::default();
        assert_eq!(narrator_line_text(&s, " Mira "), "Mira tells the story: \"I\" and \"my\" in the passages are Mira.");
        let passages = vec!["I adjusted my silver cloak.".to_string()];
        let text = profile_request_text(&s, "Mira", "", "", &passages, &narrator_line_text(&s, "Mira"));
        assert!(text.contains("Mira tells the story: \"I\" and \"my\" in the passages are Mira.\n"));
        assert!(text.contains("I adjusted my silver cloak."));
        let other = profile_request_text(&s, "Tomas", "", "", &[], "");
        assert!(!other.contains("tells the story"));
        // an emptied narrator_line text sends nothing
        let blank = settings(json!({"interactive_images_placeholder_texts": {"narrator_line": ""}}));
        assert_eq!(narrator_line_text(&blank, "Mira"), "");
    }

    #[test]
    fn the_profile_prompt_is_pyside6s_json_default_and_old_defaults_upgrade() {
        // PySide6 test_the_draft_prompts_and_placeholder_texts_have_the_owners_lengths
        // + "(only outfits whose clothes the passages describe)" (owner-approved 2026-12-21; was 1232)
        assert_eq!(DEFAULT_PROFILE_PROMPT.chars().count(), 1283);
        assert_eq!(ANY_OUTFITS_PROFILE_PROMPT.chars().count(), 1232);
        assert_eq!(
            DEFAULT_PROFILE_PROMPT,
            ANY_OUTFITS_PROFILE_PROMPT.replace(
                "List every outfit they are known to wear in \"outfits\",",
                "List every outfit they are known to wear in \"outfits\" (only outfits whose clothes the passages describe),"
            )
        );
        // a saved copy of the 1232 text (CRLF too) gets the new default; an edited one stays
        let crlf = ANY_OUTFITS_PROFILE_PROMPT.replace('\n', "\r\n");
        assert_eq!(settings(json!({"interactive_images_profile_prompt": crlf})).profile_prompt, DEFAULT_PROFILE_PROMPT);
        let mine = format!("{ANY_OUTFITS_PROFILE_PROMPT}\nMine.");
        assert_eq!(upgrade_prompt("interactive_images_profile_prompt", mine.clone()), mine);
        assert!(DEFAULT_PROFILE_PROMPT.contains("{gender}\n{narrator}\nPassages"));
        let new = DEFAULT_PROFILE_PROMPT;
        // the default before the outfit reference sheets: its JSON and rules lines are replaced
        let pre_sheets = new
            .split('\n')
            .map(|l| {
                if l.starts_with("{\"appearance\"") {
                    PRE_SHEETS_PROFILE_JSON_LINE
                } else if l.starts_with("Keep to what") {
                    PRE_SHEETS_PROFILE_RULES_LINE
                } else {
                    l
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        for old in [PRIOR_DEFAULT_PROFILE_PROMPT, PROSE_DEFAULT_PROFILE_PROMPT, JSON_V1_DEFAULT_PROFILE_PROMPT, OUTFITS_DEFAULT_PROFILE_PROMPT, &pre_sheets] {
            assert_eq!(settings(json!({"interactive_images_profile_prompt": old})).profile_prompt, new);
        }
        // an edited prompt keeps its own text; only the old lines change (CRLF kept)
        let edited = format!("Be brief.\r\n{}\r\nNo more.", pre_sheets.replace('\n', "\r\n"));
        let up = upgrade_profile_outfit_lines(&edited);
        assert_eq!(up, format!("Be brief.\r\n{}\r\nNo more.", new.replace('\n', "\r\n")));
        assert_eq!(upgrade_profile_outfit_lines(&up), up);
        let upgraded = JSON_V1_DEFAULT_PROFILE_PROMPT
            .replace("{gender}\n", "{gender}\n{narrator}\n")
            .replace("\"clothing\": \"\"", "\"usual_outfit\": \"\", \"other_outfits\": \"\"")
            .replace(
                "give. \"other\"",
                "give. \"usual_outfit\" is what they wear most often; \"other_outfits\" lists the others and when they wear them. A full-face mask or helmet goes in \"other_outfits\" unless they always wear it. \"other\"",
            );
        assert_eq!(upgraded, pre_sheets);
        let edited = format!("{JSON_V1_DEFAULT_PROFILE_PROMPT}\nBe brief.");
        assert_eq!(settings(json!({"interactive_images_profile_prompt": edited.clone()})).profile_prompt, edited);
    }

    #[test]
    fn only_the_usual_outfit_is_drawn_from_a_json_profile() {
        // PySide6 test_only_the_usual_outfit_is_drawn_and_the_first_json_prompt_is_upgraded
        let profile = concat!(
            "{\"appearance\": {\"age\": \"20s\", \"hair\": \"brown\", \"usual_outfit\": \"white lab coat\", ",
            "\"other_outfits\": \"a suit at meetings; MOPP gear in the field\"}, \"comment\": \"\"}"
        );
        assert_eq!(profile_prompt_text(profile, true), "Age: 20s; Hair: brown; Usual outfit: white lab coat");
        assert_eq!(profile_prompt_text(profile, false), "Age: 20s; Hair: brown");
        assert!(appearance_unspecified("{\"appearance\": {\"age\": \"20s\", \"other_outfits\": \"a suit\"}, \"comment\": \"\"}"));
        assert!(!appearance_unspecified("Tall, silver hair."));
        // the keys keep the reply's order, unspecified details are left out
        let reply = "```json\n{\"appearance\": {\"hair\": \"silver\", \"eyes\": \"Unspecified.\", \"age\": \"teen\"}, \"comment\": \"x\"}\n```";
        assert_eq!(profile_prompt_text(reply, true), "Hair: silver; Age: teen");
        assert_eq!(
            normalize_profile_reply(reply),
            "{\n  \"appearance\": {\n    \"hair\": \"silver\",\n    \"eyes\": \"Unspecified.\",\n    \"age\": \"teen\"\n  },\n  \"comment\": \"x\"\n}"
        );
        assert_eq!(normalize_profile_reply("  Tall.  "), "Tall.");
        assert_eq!(profile_prompt_text("  Tall, silver hair. ", true), "Tall, silver hair.");
    }

    #[test]
    fn a_run_draws_no_picture_of_a_character_with_no_appearance() {
        // PySide6 _build_references: skip_unspecified_art (on by default) with no names given
        assert!(Settings::default().skip_unspecified_art);
        let off = settings(json!({"interactive_images_skip_unspecified_art": false}));
        assert!(!off.skip_unspecified_art);
        let mut refs = References::default();
        refs.set_profile("Mira", "{\"appearance\": {\"age\": \"20s\", \"hair\": \"unspecified\"}, \"comment\": \"\"}");
        refs.set_profile("Tomas", "{\"appearance\": {\"hair\": \"black\"}, \"comment\": \"\"}");
        refs.set_profile("Kael", "No looks are described.");
        let on = Settings::default();
        assert!(skips_unspecified_art(&on, &refs, "Mira"));
        assert!(!skips_unspecified_art(&off, &refs, "Mira"));
        assert!(!skips_unspecified_art(&on, &refs, "Tomas"));
        // a prose (pre-JSON) profile is never "no appearance"; nor is a character with no profile
        assert!(!skips_unspecified_art(&on, &refs, "Kael"));
        assert!(!skips_unspecified_art(&on, &refs, "Nobody"));
    }

    #[test]
    fn a_not_visible_reply_keeps_its_comment() {
        assert_eq!(parse_not_visible_reply(" Unspecified. "), (true, String::new()));
        let reply = "```json\n{\"appearance\": \"unspecified\", \"comment\": \"The  family name of the clan.\"}\n```";
        assert_eq!(parse_not_visible_reply(reply), (true, "The family name of the clan.".to_string()));
        let thing = r#"{"appearance": {"shape": "unspecified", "size": "small"}, "comment": "old"}"#;
        assert_eq!(parse_not_visible_reply(thing), (false, String::new()));
        // the prompt's words without the braces
        let loose = "\"appearance\": \"unspecified\", \"comment\": \"A clan \\\"surname\\\".\"";
        assert_eq!(parse_not_visible_reply(loose), (true, "A clan \"surname\".".to_string()));
        assert_eq!(parse_not_visible_reply("\"appearance\": \"Unspecified.\""), (true, String::new()));
        assert_eq!(parse_not_visible_reply("\"appearance\": \"a brass lamp\", \"comment\": \"x\""), (false, String::new()));
        assert!(!object_profile_unspecified("a brass lamp") && object_profile_unspecified(reply));
        let mut refs = References::default();
        assert!(refs.set_not_visible_with_comment("Lantern", "A clan name."));
        assert!(!refs.set_not_visible_with_comment("lantern", "A clan name."));
        assert!(refs.set_not_visible_with_comment("lantern", "A surname."));
        assert_eq!(refs.not_visible_comment("LANTERN"), "A surname.");
        let tmp = tempfile::tempdir().unwrap();
        refs.save(tmp.path()).unwrap();
        let loaded = References::load(tmp.path());
        assert_eq!(loaded.not_visible_comment("Lantern"), "A surname.");
        assert_eq!(loaded.to_json()[NOT_VISIBLE_COMMENTS_KEY], json!({"Lantern": "A surname."}));
        let mut cleared = loaded.clone();
        assert!(cleared.set_not_visible("Lantern", false));
        assert!(cleared.not_visible_comment("Lantern").is_empty() && cleared.to_json().get(NOT_VISIBLE_COMMENTS_KEY).is_none());
    }

    #[test]
    fn the_object_reply_type_is_object_or_other() {
        let other = "```json\n{\"type\": \"other\", \"comment\": \"  A  family name.\"}\n```";
        assert_eq!(parse_object_type_reply(other), (TYPE_OTHER, "A family name.".to_string()));
        let thing = r#"{"type": "Object", "appearance": {"shape": "a key"}, "comment": "x"}"#;
        assert_eq!(parse_object_type_reply(thing), (TYPE_OBJECT, String::new()));
        // "Character" for a non-gender type still draws: an object sheet
        assert_eq!(parse_object_type_reply(r#"{"type": "Character", "appearance": {}}"#).0, TYPE_OBJECT);
        assert_eq!(parse_object_type_reply(" Other. "), (TYPE_OTHER, String::new()));
        assert_eq!(parse_object_type_reply("\"type\": \"Other\", \"comment\": \"A skill.\""), (TYPE_OTHER, "A skill.".to_string()));
        // the replies of the earlier prompts (no type) are still read
        assert_eq!(parse_object_type_reply("unspecified"), (TYPE_OTHER, String::new()));
        assert_eq!(parse_object_type_reply(r#"{"appearance": "unspecified", "comment": "A clan."}"#), (TYPE_OTHER, "A clan.".to_string()));
        assert_eq!(parse_object_type_reply(r#"{"appearance": {"shape": "round"}, "comment": ""}"#).0, TYPE_OBJECT);
        assert!(object_profile_unspecified(other) && !object_profile_unspecified(thing));
        assert_eq!((coerce_profile_type("OBJECT."), coerce_profile_type("thing")), (TYPE_OBJECT, ""));
    }

    #[test]
    fn the_profile_type_is_stored_first_and_migrated() {
        let typed = with_profile_type("{\"appearance\": {\"hair\": \"black\"}, \"type\": \"x\", \"comment\": \"\"}", "character");
        assert!(typed.starts_with("{\n  \"type\": \"Character\",\n  \"appearance\""), "{typed}");
        assert_eq!(profile_json_type(&typed), TYPE_CHARACTER);
        assert_eq!(with_profile_type("A tall woman.", TYPE_OBJECT), "A tall woman.");
        let entries = expand_entries();
        let types = Settings::default().entry_types;
        let mut refs = References::default();
        refs.set_profile("Mira", r#"{"appearance": {"hair": "red"}, "comment": ""}"#);
        refs.set_profile("Silver Key", r#"{"appearance": {"shape": "long"}, "comment": ""}"#);
        refs.set_profile("Old Mill", r#"{"appearance": "unspecified", "comment": ""}"#);
        refs.set_not_visible("Old Mill", true);
        refs.set_profile_from("Lantern", "My own words.", "edited");
        assert!(migrate_profile_types(&mut refs, &entries, &types));
        assert_eq!(profile_json_type(&refs.profile_text("Mira")), TYPE_CHARACTER);
        assert_eq!(profile_json_type(&refs.profile_text("Silver Key")), TYPE_OBJECT);
        assert_eq!(refs.profile_text("Lantern"), "My own words.");
        assert!(!migrate_profile_types(&mut refs, &entries, &types), "a typed profile stays");
        assert_eq!(profile_type(&refs, &entries, "Mira", &types), TYPE_CHARACTER);
        assert_eq!(profile_type(&refs, &entries, "Silver Key", &types), TYPE_OBJECT);
        assert_eq!(profile_type(&refs, &entries, "Old Mill", &types), TYPE_OTHER);
        assert_eq!(profile_type(&refs, &entries, "Hand-added", &types), TYPE_CHARACTER);
        refs.set_not_visible("Old Mill", false);
        refs.set_profile("Old Mill", "");
        assert_eq!(profile_type(&refs, &entries, "Old Mill", &types), "");
    }

    #[test]
    fn an_outfit_with_no_clothes_is_the_usual_one() {
        let text = r#"{"appearance": {"hair": "black"}, "outfits": [
            {"name": "Work", "clothes": "A lab coat and a necktie.", "shoes": "", "accessories": [], "when": "at work"},
            {"name": "Field", "clothes": "unspecified", "shoes": "unspecified", "accessories": ["Gas mask"], "when": "in combat"},
            {"name": "Test", "clothes": "unspecified", "shoes": "", "accessories": [], "when": "in a test"}],
            "accessories": [{"item": "Gas mask", "worn_on": "face", "when": ""}], "comment": ""}"#;
        let plan = sheet_plan(text, None);
        let labels: Vec<&str> = plan.iter().map(|s| s.label.as_str()).collect();
        assert_eq!(labels, vec!["Work", "Field + Gas mask"]);
        assert_eq!(plan[1].outfit_text, "A lab coat and a necktie.");
        assert_eq!(plan[1].parent.as_deref(), Some(plan[0].id.as_str()));
        let s = Settings::default();
        assert_eq!(sheet_outfit_text(&s, &plan[1]), "A lab coat and a necktie, wearing Gas mask.");
    }

    #[test]
    fn passages_prefer_body_traits_and_skip_the_narrators_things() {
        let mut paras = vec!["<p>Mira.</p>".to_string()];
        for i in 0..6 {
            paras.push(format!("<p>Mira narrowed her eyes and made a sour face, number {i}.</p>"));
        }
        paras.push("<p>I threw on my invisibility cloak while Mira waited.</p>".into());
        paras.push("<p>Mira wore a faint smile and got under my skin.</p>".into());
        paras.push("<p>A young woman with black hair stood there. Her tag said Mira.</p>".into());
        let html = format!("<html><body>{}</body></html>", paras.join(""));
        let found = find_passages(vec![html], &[("Mira".to_string(), vec!["Mira".to_string()])], 3, 0, None);
        let picked = &found["Mira"];
        assert_eq!(picked.len(), 3);
        assert!(picked.iter().any(|p| p.contains("black hair")), "{picked:?}");
        assert!(!picked.iter().any(|p| p.contains("cloak") || p.contains("faint smile")), "{picked:?}");
        assert!(appearance_words("She wore a faint smile.").is_empty());
        assert!(others_appearance_words("I threw on my long cloak.").is_empty());
        assert_eq!(appearance_words("I threw on my long cloak."), HashSet::from(["cloak".to_string()]));
    }

    #[test]
    fn the_prior_object_profile_default_upgrades_and_an_edited_one_stays() {
        let key = "interactive_images_object_profile_prompt";
        let crlf = format!("{}  \r\n", PRIOR_OBJECT_PROFILE_PROMPT.replace('\n', "\r\n"));
        assert_eq!(upgrade_prompt(key, crlf), DEFAULT_OBJECT_PROFILE_PROMPT);
        let edited = format!("{PRIOR_OBJECT_PROFILE_PROMPT}\nMine.");
        assert_eq!(upgrade_prompt(key, edited.clone()), edited);
        // the 690 character draft that never shipped upgrades too
        assert_eq!(upgrade_prompt(key, DRAFT_OBJECT_PROFILE_PROMPT.to_string()), DEFAULT_OBJECT_PROFILE_PROMPT);
        // the default before the "type" field upgrades too; an edited copy of it stays
        assert_eq!(upgrade_prompt(key, UNTYPED_OBJECT_PROFILE_PROMPT.replace('\n', "\r\n")), DEFAULT_OBJECT_PROFILE_PROMPT);
        let mine = format!("{UNTYPED_OBJECT_PROFILE_PROMPT}\nShort answers.");
        assert_eq!(upgrade_prompt(key, mine.clone()), mine);
        assert_eq!(upgrade_prompt(key, DEFAULT_OBJECT_PROFILE_PROMPT.to_string()), DEFAULT_OBJECT_PROFILE_PROMPT);
    }

    #[test]
    fn profile_entry_text_adds_the_earlier_descriptions() {
        let s = Settings::from_map(&Map::new());
        let mut mira = entry("character", "Mira", "m", "female", "a young mage");
        mira.previous = vec!["a child".into(), "an orphan".into()];
        let entries = vec![mira.clone()];
        assert_eq!(character_entry_text(&entries, "Mira", &s), "Mira: a young mage");
        assert_eq!(profile_entry_text(&entries, "Mira", &s), "Mira: a young mage | previous_descriptions: a child | an orphan");
        // a linked name's row carries its own column; an entry without a description gets just the column
        let mut lead = entry("character", "Mira", "m", "female", "");
        lead.previous = vec!["a child".into()];
        lead.linked = vec![("Mimi".into(), "a nickname".into())];
        lead.linked_previous = vec![("Mimi".into(), vec!["a pet name".into(), "a nickname".into()])];
        assert_eq!(
            profile_entry_text(&[lead], "Mira", &s),
            "Mira: previous_descriptions: a child\nMimi: a nickname | previous_descriptions: a pet name"
        );
        mira.previous.clear();
        assert_eq!(profile_entry_text(&[mira], "Mira", &s), "Mira: a young mage");
        // the tracker file feeds `previous` only while the toggle is on
        let tmp = tempfile::tempdir().unwrap();
        let g = tmp.path().join("glossary.csv");
        let row = glossarion_core::description_tracker::TrackedRow {
            raw_name: "m".into(), translated_name: "Mira".into(), kind: "character".into(), description: "a young mage".into(),
        };
        let before = vec![glossarion_core::description_tracker::TrackedRow { description: "a child".into(), ..row.clone() }];
        glossarion_core::description_tracker::record_replaced(&g, &before, &[row], "dedup", None, &|_k: &str| true, &[]).unwrap();
        let mut rows = vec![entry("character", "Mira", "m", "female", "a young mage")];
        assert_eq!(attach_previous_descriptions(&mut rows, &Map::new(), tmp.path()), 0);
        let on = json!({"glossary_description_tracker": true});
        assert_eq!(attach_previous_descriptions(&mut rows, on.as_object().unwrap(), tmp.path()), 1);
        assert_eq!(rows[0].previous, vec!["a child"]);
    }

    #[test]
    fn generate_profile_gets_the_newest_max_previous_descriptions() {
        // PySide6 test_max_previous_descriptions_limits_what_generate_profile_gets: 5 kept, -1 / 0 / 3 (unset = 3)
        use glossarion_core::description_tracker as dt;
        let tmp = tempfile::tempdir().unwrap();
        let g = tmp.path().join("glossary.csv");
        let row = dt::TrackedRow { raw_name: "m".into(), translated_name: "Mira".into(), kind: "character".into(), description: "a young mage".into() };
        let mut tracker = dt::empty_tracker();
        for text in ["one", "two", "three", "four", "five"] {
            dt::record_previous(&mut tracker, &row, text, "dedup", None);
        }
        dt::write_tracker(&dt::tracker_path_for_glossary(&g), &mut tracker).unwrap();
        let previous = |max: Option<i64>| -> Vec<String> {
            let mut cfg = json!({"glossary_description_tracker": true});
            if let Some(m) = max {
                cfg["glossary_description_tracker_max"] = json!(m);
            }
            let mut rows = vec![entry("character", "Mira", "m", "female", "a young mage")];
            attach_previous_descriptions(&mut rows, cfg.as_object().unwrap(), tmp.path());
            rows.remove(0).previous
        };
        assert_eq!(previous(None), vec!["three", "four", "five"]);
        assert_eq!(previous(Some(3)), vec!["three", "four", "five"]);
        assert_eq!(previous(Some(-1)), vec!["one", "two", "three", "four", "five"]);
        assert!(previous(Some(0)).is_empty());
        // the profile text carries just those; the tracker file keeps all five
        let s = Settings::from_map(&Map::new());
        let mut mira = entry("character", "Mira", "m", "female", "a young mage");
        mira.previous = previous(None);
        assert_eq!(profile_entry_text(&[mira], "Mira", &s), "Mira: a young mage | previous_descriptions: three | four | five");
        let kept = dt::load_tracker(&dt::tracker_path_for_glossary(&g));
        assert_eq!(dt::previous_descriptions(&kept, "m", "a young mage").len(), 5);
    }

    #[test]
    fn the_placeholder_text_defs_are_pyside6s() {
        let defs = placeholder_text_defs();
        let names: Vec<&str> = defs.iter().map(|d| d.name).collect();
        assert_eq!(
            names,
            [
                "character_gender", "gender_male", "gender_female", "image_subjects_characters",
                "image_subjects_backgrounds", "image_subjects_both", "style_reference", "expand_style_reference",
                "create_reference_sheet", "create_character_sheet", "reference_line",
                "glossary_entry_line", "gender_line", "character_profile_line", "narrator_line",
                "priority_characters", "sheet_outfit_bare", "sheet_outfit_with"
            ]
        );
        // owner-approved wording (2026-12-18)
        assert_eq!(
            placeholder_default("priority_characters"),
            "Show these characters in more of the pictures, most important first: {names}."
        );
        assert_eq!(
            placeholder_default("sheet_outfit_bare"),
            "{outfit}, with only the accessories this character wears in the attached pictures: no other mask, goggles, glasses, headband, hat or jewellery."
        );
        assert_eq!(placeholder_default("sheet_outfit_with"), "{outfit}, wearing {accessories}.");
        let tokens = |n: &str| defs.iter().find(|d| d.name == n).unwrap().tokens.to_vec();
        assert_eq!(tokens("priority_characters"), ["names"]);
        assert_eq!(tokens("sheet_outfit_bare"), ["outfit"]);
        assert_eq!(tokens("sheet_outfit_with"), ["outfit", "accessories"]);
        assert!(defs.iter().all(|d| !d.note.is_empty()));
        let narrator = defs.iter().find(|d| d.name == "narrator_line").unwrap();
        assert_eq!(narrator.tokens, ["name"]);
        assert!(narrator.note.ends_with("otherwise its line is removed. Token: {name}."));
        assert_eq!(placeholder_default("gender_line"), "Gender: {gender}");
        assert_eq!(placeholder_default("nope"), "");
        assert_eq!(defs.iter().find(|d| d.name == "reference_line").unwrap().tokens, ["n", "name"]);
    }

    #[test]
    fn references_keep_the_narrator_and_unknown_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let path = references_path(tmp.path());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            &path,
            r#"{"version": 1, "characters": {}, "style": [], "profiles": {}, "generated": [], "narrator": "  Mira ", "future_key": {"a": [1, 2]}, "note": "kept"}"#,
        )
        .unwrap();
        let mut refs = References::load(tmp.path());
        assert_eq!(refs.narrator.as_deref(), Some("Mira"));
        assert!(refs.is_narrator("mira") && !refs.is_narrator("Tomas"));
        refs.set_profile("Tomas", "Tall.");
        refs.save(tmp.path()).unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved["narrator"], "Mira");
        assert_eq!(saved["future_key"], json!({"a": [1, 2]}));
        assert_eq!(saved["note"], "kept");
        assert_eq!(saved["profiles"]["Tomas"]["text"], "Tall.");
        // one narrator at a time; a blank name clears it (the key is gone)
        let mut refs = References::load(tmp.path());
        refs.set_narrator(Some("  Mira "));
        refs.set_narrator(Some("Tomas"));
        assert_eq!(refs.narrator_name().as_deref(), Some("Tomas"));
        assert!(refs.is_narrator("tomas") && !refs.is_narrator("Mira"));
        refs.set_narrator(Some("  "));
        assert_eq!(refs.narrator_name(), None);
        refs.save(tmp.path()).unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(saved.get("narrator").is_none());
        assert_eq!(saved["note"], "kept");
        // a blank narrator in the file is none
        std::fs::write(&path, r#"{"narrator": "   "}"#).unwrap();
        assert_eq!(References::load(tmp.path()).narrator, None);
    }

    #[test]
    fn conflicting_or_unknown_genders_are_not_sent() {
        let entries = vec![
            entry("character", "A", "a", "male", ""),
            entry("character", "A", "a2", "female", ""),
            entry("character", "B", "b", "unknown", ""),
            entry("character", "C", "c", "girl", ""),
            entry("character", "D", "d", "nonbinary", ""),
        ];
        let g = character_genders(&entries, None, None);
        assert_eq!(g.len(), 1);
        assert_eq!(g["C"], "female");
    }

    #[test]
    fn the_gender_tracker_confirms_or_vetoes_a_gender() {
        let occ = |g: &str, n: i64| json!({"gender": g, "chapter_num": n, "chapter_file": format!("c{n}.xhtml")});
        let tracker = json!({"entries": {
            "미라": {"decision": "auto", "occurrences": [occ("female", 1)]},
            "보": {"decision": "auto", "occurrences": [occ("male", 1), occ("female", 2)]},
            "카이": {"decision": "auto", "occurrences": [occ("male", 1), occ("male", 2), occ("female", 5), occ("female", 6)]},
            "덴": {"decision": "male", "occurrences": [occ("female", 1)]},
            "경": {"decision": "exclude", "occurrences": [occ("male", 1)]},
        }});
        let entries = vec![
            entry("character", "Mira", "미라", "", ""),
            entry("character", "Bo", "보", "male", ""),
            entry("character", "Kai", "카이", "", ""),
            entry("character", "Den", "덴", "female", ""),
            entry("character", "Guard", "경", "male", ""),
        ];
        let g = character_genders(&entries, Some(&tracker), Some(6.0));
        // the tracker alone gives Mira a gender
        assert_eq!(g["Mira"], "female");
        // a flip-flop is a conflict whatever the glossary says
        assert!(!g.contains_key("Bo"));
        // one dated change: the chapter's side of it
        assert_eq!(g["Kai"], "female");
        assert_eq!(character_genders(&entries, Some(&tracker), Some(2.0))["Kai"], "male");
        assert!(!character_genders(&entries, Some(&tracker), Some(3.0)).contains_key("Kai"));
        // the decision disagrees with the glossary: no gender
        assert!(!g.contains_key("Den"));
        // "Exclude Gender Column": never a gender
        assert!(!g.contains_key("Guard"));
    }

    /// End to end: what translation's glossary extraction records in the Relations & Gender
    /// Tracker (and a decision the gender editor stores) is what the run reads for `confident_gender`.
    #[test]
    fn the_tracker_file_written_by_extraction_and_decisions_feeds_confident_gender() {
        use glossarion_core::gender_tracking as gt;
        let tmp = tempfile::tempdir().unwrap();
        let config = glossarion_core::config::ConfigStore::new(glossarion_core::db::Db::open_in_memory().unwrap());
        // the same glossary path translation and the gender editor use for the book
        let gpath = tmp.path().join("glossary.csv");
        let chapter = |n: i64| gt::ChapterRef { index: Some(n - 1), num: Some(n), file: format!("ch{n:03}.xhtml") };
        let seen = |raw: &'static str, gender: &'static str| gt::Observed {
            raw_name: raw,
            translated_name: "",
            gender,
            entry_type: "character",
        };
        assert!(load_gender_tracker(tmp.path()).is_none());
        gt::update_tracker_file(&config, &gpath, "book.epub", &[seen("미라", "female"), seen("보", "male")], &chapter(1)).unwrap();
        gt::update_tracker_file(&config, &gpath, "book.epub", &[seen("보", "female")], &chapter(2)).unwrap();
        let entries = vec![entry("character", "Mira", "미라", "", ""), entry("character", "Bo", "보", "", "")];

        let tracker = load_gender_tracker(tmp.path()).expect("the run finds the tracker translation wrote");
        let g = character_genders(&entries, Some(&tracker), Some(3.0));
        // the tracker alone gives Mira a gender; Bo flip-flops, so no gender is sent
        assert_eq!(g.get("Mira").map(String::as_str), Some("female"));
        assert!(!g.contains_key("Bo"));

        // the gender decision editor resolves Bo, and the next run sends it
        assert!(gt::set_decisions(&config, &gpath, &[("보".into(), "male".into())]).unwrap());
        let tracker = load_gender_tracker(tmp.path()).unwrap();
        assert_eq!(character_genders(&entries, Some(&tracker), Some(3.0)).get("Bo").map(String::as_str), Some("male"));
        // "Exclude Gender Column" takes the gender away again
        assert!(gt::set_decisions(&config, &gpath, &[("미라".into(), gt::EXCLUDE_DECISION.into())]).unwrap());
        let tracker = load_gender_tracker(tmp.path()).unwrap();
        assert!(!character_genders(&entries, Some(&tracker), Some(3.0)).contains_key("Mira"));
    }

    #[test]
    fn aspect_ratio_is_fixed_or_picked_from_the_ticked_ratios() {
        let fixed = settings(json!({"interactive_images_aspect_ratio": "16:9"}));
        assert_eq!(pick_aspect_ratio(&fixed, 3, 1), "16:9");
        let auto = settings(json!({"interactive_images_aspect_ratio": "auto", "interactive_images_aspect_choices": ["1:1", "21:9"]}));
        let a = pick_aspect_ratio(&auto, 3, 1);
        assert!(a == "1:1" || a == "21:9");
        assert_eq!(a, pick_aspect_ratio(&auto, 3, 1));
        let none = settings(json!({"interactive_images_aspect_ratio": "auto", "interactive_images_aspect_choices": []}));
        assert_eq!(pick_aspect_ratio(&none, 3, 1), "");
    }

    #[test]
    fn references_are_picked_round_robin_up_to_the_limit() {
        let refs = References {
            characters: vec![
                ("Mira".into(), vec!["references/mira_1.png".into(), "references/mira_2.png".into()]),
                ("Bob".into(), vec!["references/bob_1.png".into()]),
            ],
            style: vec!["references/style_1.png".into()],
            generated: vec!["references/bob_1.png".into()],
            ..Default::default()
        };
        let picked = select_references(&refs, &["Bob".into(), "mira".into()], 3, None);
        assert_eq!(
            picked,
            vec![
                (Some("Bob".into()), "references/bob_1.png".into()),
                (Some("mira".into()), "references/mira_1.png".into()),
                (Some("mira".into()), "references/mira_2.png".into()),
            ]
        );
        // slots are left, yet no art style beside a character's picture; without one it is sent
        assert_eq!(select_references(&refs, &["Bob".into(), "mira".into()], 5, None), picked);
        assert_eq!(select_references(&refs, &["Tomas".into()], 5, None), vec![(None, "references/style_1.png".to_string())]);
        assert!(select_references(&refs, &[], 0, None).is_empty());
        // a reference sheet's request keeps the art style beside the other characters' images
        let own = own_art_references(&refs, "Bob", 5, Some("/abs/style.jpg"));
        assert_eq!(own[0], (None, "references/style_1.png".to_string()));
        assert_eq!(own.len(), 3);
        assert!(own_art_references(&refs, "Mira", 5, None).iter().all(|(_, p)| p != "references/bob_1.png"));
        // the Art style reference picture stands in when the book has no art-style image of its own
        let no_style = References { style: Vec::new(), ..refs.clone() };
        let own = own_art_references(&no_style, "Bob", 5, Some("/abs/style.jpg"));
        assert_eq!(own[0], (None, "/abs/style.jpg".to_string()));
        assert_eq!(own_art_references(&no_style, "Bob", 0, Some("/abs/style.jpg")), Vec::new());
        assert_eq!(effective_reference_count("gpt-image-1", 5), 1);
        assert_eq!(effective_reference_count("dall-e-3", 5), 0);
        assert_eq!(effective_reference_count("gemini-3-pro-image-preview", 20), 20.min(14));
        assert_eq!(effective_reference_count("custom-model", 5), 5);
        let list = reference_list_text(&own, DEFAULT_REFERENCE_LINE, "art style");
        assert!(list.starts_with("Image 1: art style\nImage 2: "));
    }

    #[test]
    fn references_json_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let mut refs = References::default();
        refs.set_profile("Mira", "  Tall, silver hair.  ");
        let rel = refs.add_generated_image(tmp.path(), "Mira Valen!", b"\x89PNGdata", "png").unwrap();
        assert_eq!(rel, "references/mira_valen_1.png");
        refs.save(tmp.path()).unwrap();
        let back = References::load(tmp.path());
        assert_eq!(back.profile_text("mira"), "Tall, silver hair.");
        assert_eq!(back.character_images("Mira Valen!"), (Vec::new(), vec![rel.clone()]));

        // the references editor: an edited profile, the user's own pictures, removals
        let mut refs = back;
        refs.set_profile_from("Mira", "Edited.", "edited");
        assert_eq!(refs.profile("mira").map(|p| p.source.as_str()), Some("edited"));
        let own = tmp.path().join("own.png");
        std::fs::write(&own, b"\x89PNG\r\n\x1a\nrest").unwrap();
        let added = refs.add_reference_image(tmp.path(), &own, Some("Mira Valen!")).unwrap();
        assert_eq!(added, "references/mira_valen_2.png");
        assert_eq!(refs.character_images("Mira Valen!").0, vec![added.clone()]);
        let style = refs.add_reference_image(tmp.path(), &own, None).unwrap();
        assert_eq!(refs.style, vec![style.clone()]);
        let text = tmp.path().join("notes.txt");
        std::fs::write(&text, b"hello").unwrap();
        assert!(refs.add_reference_image(tmp.path(), &text, None).is_err());
        assert!(refs.remove_reference_image(tmp.path(), &style));
        assert!(!interactive_dir(tmp.path()).join(&style).exists());
        assert!(refs.add_character("Bo") && !refs.add_character("bo"));
        assert!(refs.remove_character(tmp.path(), "Mira Valen!"));
        assert!(!interactive_dir(tmp.path()).join(&rel).exists());
        assert!(refs.generated.is_empty());
    }

    #[test]
    fn image_model_resolution_order() {
        let s = settings(json!({"interactive_images_image_model": "gemini-3-pro-image-preview"}));
        assert_eq!(resolve_image_model(&s, "pool-model", "deepseek-chat").0, "gemini-3-pro-image-preview");
        let d = Settings::default();
        assert_eq!(resolve_image_model(&d, "pool-model", "deepseek-chat").0, "pool-model");
        assert_eq!(resolve_image_model(&d, "", "deepseek/deepseek-chat").0, "");
        let (m, _, probe) = resolve_image_model(&d, "", "some-new-model");
        assert_eq!(m, "some-new-model");
        assert!(probe);
        assert!(!resolve_image_model(&d, "", "gemini-2.5-flash-image").2);
    }

    #[test]
    fn builds_need_a_rebuild_when_stale_failed_or_rechecked() {
        let html = "<p>Hi.</p><figure data-glx=\"img\"><img src=\"x\"/></figure>";
        let done = json!({"status": "completed", "source_hash": visible_text_hash(html), "images": [{"status": "completed"}]});
        assert!(!needs_build(Some(&done), html));
        assert!(needs_build(Some(&done), "<p>Hi there.</p>"));
        assert!(needs_build(Some(&done), "<p>Hi.</p>"));
        assert!(needs_build(None, html));
        assert!(needs_build(Some(&json!({"status": "failed"})), html));
        assert!(needs_build(Some(&json!({"status": "skipped", "error": NO_GLOSSARY_SKIP_REASON})), html));
        assert!(!needs_build(Some(&json!({"status": "skipped", "error": "no text paragraphs"})), html));
    }

    #[test]
    fn planner_prompt_lists_characters_and_paragraphs() {
        let s = Settings::default();
        let blocks = number_blocks("<p>One.</p><p>Two.</p>");
        let prompts = build_planner_prompts(&s, &blocks, "Ch 1", &["Mira (female)".into()], &[], 0, 2, "");
        assert_eq!(prompts.len(), 1);
        let p = &prompts[0].0;
        assert!(p.contains("Pick up to 2 moments worth illustrating.\nPick moments"));
        assert!(p.contains("Characters in this book:\nMira (female)\n"));
        assert!(p.ends_with("Chapter: Ch 1\n[1] One.\n[2] Two."));
        let bg = settings(json!({"interactive_images_subjects": "backgrounds"}));
        let p = &build_planner_prompts(&bg, &blocks, "Ch 1", &[], &[], 0, 1, "")[0].0;
        assert!(p.contains("Illustrate scenery and places only"));
        assert_eq!(chunk_image_share(3, 1, 4), 1);
        assert_eq!(chunk_image_share(3, 3, 4), 3);
    }

    #[test]
    fn planner_lists_the_style_classes_and_they_land_on_paragraphs() {
        let s = Settings::default();
        let blocks = number_blocks("<p>One.</p><p>Two.</p>");
        let classes = vec!["glx-dialogue".to_string(), "glx-thought".to_string()];
        let p = &build_planner_prompts(&s, &blocks, "Ch 1", &[], &classes, 0, 1, "")[0].0;
        assert!(p.contains("glx-dialogue\nglx-thought"));
        let html = "<html><body><p class=\"mine\">Hello.</p><p>World.</p></body></html>";
        let blocks = number_blocks(html);
        let placed = apply_plan(
            html,
            &[(blocks[0].insert_at, image_src("Glossarion_ch001_1.png"))],
            &[(blocks[0].clone(), "glx-dialogue".into()), (blocks[1].clone(), "glx-thought".into())],
            true,
        );
        assert!(placed.contains("<p class=\"mine glx-dialogue\" data-glx-cls=\"glx-dialogue\">Hello.</p><figure"));
        assert!(placed.contains("<p class=\"glx-thought\" data-glx-cls=\"glx-thought\">World.</p>"));
        assert!(check_text_unchanged(html, &placed).is_ok());
        assert_eq!(strip_injections(&placed), html);
        // a class the tag already has is not added twice
        assert_eq!(add_classes_to_start_tag("<p class=\"glx-x\">", &["glx-x".into()]), "<p class=\"glx-x\">");
        assert_eq!(
            add_classes_to_start_tag("<p class=\"a glx-x\" data-glx-cls=\"glx-x\">", &["glx-y".into()]),
            "<p class=\"a glx-x glx-y\" data-glx-cls=\"glx-x glx-y\">"
        );
    }

    #[test]
    fn new_from_prompt_fills_the_css_prompt() {
        // PySide6 generate_stylesheet: {user_request} trimmed, {css_classes} the vocabulary
        let text = css_request_text(&Map::new(), "  dark sci-fi  ");
        assert!(text.starts_with("Write a CSS stylesheet for an EPUB novel: dark sci-fi\nStyle these classes: "));
        assert!(text.contains(&crate::interactive_css::class_vocabulary().join("\n")));
        let own = json!({"interactive_images_css_prompt": "Make {user_request}."});
        assert_eq!(css_request_text(own.as_object().unwrap(), "it pink"), "Make it pink.");
        let blank = json!({"interactive_images_css_prompt": "  "});
        assert_eq!(css_request_text(blank.as_object().unwrap(), "x"), css_request_text(&Map::new(), "x"));
    }

    #[test]
    fn the_stylesheet_is_prepared_only_while_styles_are_on() {
        let tmp = tempfile::tempdir().unwrap();
        let off = Map::new();
        let (classes, name) = prepare_stylesheet(&off, &Settings::from_map(&off), tmp.path(), &|_| {});
        assert!(classes.is_empty() && name.is_none());
        let on = json!({"interactive_css_enabled": true, "interactive_css_preset": "Halgakos Rose"});
        let on = on.as_object().unwrap();
        let (classes, name) = prepare_stylesheet(on, &Settings::from_map(on), tmp.path(), &|_| {});
        assert_eq!(name.as_deref(), Some("Halgakos Rose"));
        assert!(!classes.is_empty() && !classes.iter().any(|c| c == "glx-book"));
        assert!(crate::interactive_css::book_stylesheet_path(tmp.path()).exists());
        prepare_stylesheet(&off, &Settings::from_map(&off), tmp.path(), &|_| {});
        assert!(!crate::interactive_css::book_stylesheet_path(tmp.path()).exists());
    }

    #[test]
    fn art_style_reference_follows_the_choice() {
        assert_eq!(Settings::default().style_reference, "halgakos_human");
        assert_eq!(coerce_style_reference("Lilith"), "lilith");
        assert_eq!(coerce_style_reference("book's own image"), "book");
        assert_eq!(coerce_style_reference("nope"), "halgakos_human");
        assert_eq!(style_reference_label("custom"), "Your own image");
        let refs = References::default();
        // a built-in picture ships inside the engine
        let path = style_reference_file(&Settings::default(), None, &refs, None).unwrap();
        assert!(is_reference_image(&path));
        assert!(std::fs::read(&path).unwrap().starts_with(b"\xff\xd8\xff"));
        assert!(style_reference_file(&settings(json!({"interactive_images_style_reference": "none"})), None, &refs, None).is_none());
        // Your own image: a missing file is skipped
        let custom = settings(json!({"interactive_images_style_reference": "custom", "interactive_images_style_reference_path": "/no/such.png"}));
        assert!(style_reference_file(&custom, None, &refs, None).is_none());

        // Book's own image: the output folder's images, else the source EPUB's (cover first)
        let tmp = tempfile::tempdir().unwrap();
        let png = b"\x89PNG\r\n\x1a\n0000";
        let epub = tmp.path().join("book.epub");
        {
            use std::io::Write;
            let mut zw = zip::ZipWriter::new(std::fs::File::create(&epub).unwrap());
            let opts = zip::write::SimpleFileOptions::default();
            for name in ["OEBPS/images/a.png", "OEBPS/Interactive_Images/Glossarion_ch001_1.png", "OEBPS/images/cover.png"] {
                zw.start_file(name, opts).unwrap();
                zw.write_all(png).unwrap();
            }
            zw.finish().unwrap();
        }
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        let book = settings(json!({"interactive_images_style_reference": "book"}));
        assert!(style_reference_file(&book, Some(&out), &refs, None).is_none());
        let found = book_images(&out, Some(&epub));
        let names: Vec<String> = found.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, vec!["cover.png", "a.png"]);
        assert_eq!(style_reference_file(&book, Some(&out), &refs, Some(&epub)).unwrap(), found[0]);
        let mut picked = References::default();
        set_book_style_image(&out, &mut picked, &found[1]);
        assert_eq!(picked.style_book.as_deref(), Some("Interactive_Images/book_images/a.png"));
        assert_eq!(book_style_image(&out, &picked, None).unwrap(), out.join("Interactive_Images/book_images/a.png"));
    }

    #[test]
    fn generated_image_style_uses_the_picked_generated_picture_else_the_first() {
        let labels: Vec<&str> = style_reference_options(&Settings::default()).iter().map(|(_, l)| *l).collect();
        assert_eq!(
            labels,
            vec!["None", "Halgakos (human)", "Halgakos (full features)", "Lilith", "Book's own image", "Generated image", "Your own image"]
        );
        assert_eq!(coerce_style_reference("Generated image"), STYLE_REFERENCE_GENERATED);
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let generated = settings(json!({"interactive_images_style_reference": "generated"}));
        // a book with no generated pictures: None
        assert!(generated_style_image(out, &References::default()).is_none());
        assert!(style_reference_file(&generated, Some(out), &References::default(), None).is_none());
        let folder = interactive_dir(out);
        std::fs::create_dir_all(&folder).unwrap();
        let png = b"\x89PNG\r\n\x1a\n0000";
        for name in ["Glossarion_ch001_1.png", "Glossarion_ch002_1.png", "Glossarion_ch003_1.gif"] {
            std::fs::write(folder.join(name), png).unwrap();
        }
        let image = |key: &str, n: i64, file: &str| json!({key: {"chapter": n, "images": [{"file": file, "status": "completed"}]}});
        let mut chapters = image("ch1", 1, "Glossarion_ch001_1.png");
        chapters["ch2"] = image("ch2", 2, "Glossarion_ch002_1.png")["ch2"].clone();
        chapters["ch3"] = image("ch3", 3, "Glossarion_ch003_1.gif")["ch3"].clone();
        write_json_atomic(&progress_path(out), &json!({"chapters": chapters})).unwrap();
        let mut refs = References::default();
        // still images only (no GIF), chapter order; nothing picked: the first
        assert_eq!(generated_style_images(out, &refs), vec![folder.join("Glossarion_ch001_1.png"), folder.join("Glossarion_ch002_1.png")]);
        assert_eq!(style_reference_file(&generated, Some(out), &refs, None).unwrap(), folder.join("Glossarion_ch001_1.png"));
        // the picked one, stored relative to the output folder with forward slashes
        refs.style_generated = Some(style_generated_rel(out, &folder.join("Glossarion_ch002_1.png")));
        assert_eq!(refs.style_generated.as_deref(), Some("Interactive_Images/Glossarion_ch002_1.png"));
        assert_eq!(style_reference_file(&generated, Some(out), &refs, None).unwrap(), out.join("Interactive_Images/Glossarion_ch002_1.png"));
        refs.save(out).unwrap();
        assert_eq!(References::load(out).style_generated.as_deref(), Some("Interactive_Images/Glossarion_ch002_1.png"));
        // its file gone: the first again
        std::fs::remove_file(folder.join("Glossarion_ch002_1.png")).unwrap();
        assert_eq!(generated_style_image(out, &refs).unwrap(), folder.join("Glossarion_ch001_1.png"));
    }

    #[test]
    fn narration_player_files_and_joins() {
        assert_eq!(audio_stem(12), "Glossarion_ch012");
        assert_eq!(audio_src("Glossarion_ch012.mp3"), "Interactive_Images/audio/Glossarion_ch012.mp3");
        let html = "<html><body><p>Hello.</p></body></html>";
        let wrapped = wrap_book_body(html);
        let with = apply_audio(&wrapped, &audio_src("Glossarion_ch001.mp3"));
        assert!(with.contains(&format!("{BOOK_WRAPPER_OPEN}<audio class=\"glx-audio\" data-glx=\"audio\" controls=\"controls\" preload=\"none\" src=\"Interactive_Images/audio/Glossarion_ch001.mp3\"></audio><p>")));
        // a rerun replaces the player, and the chapter text never changes
        let again = apply_audio(&with, &audio_src("Glossarion_ch001.wav"));
        assert_eq!(again.matches("<audio").count(), 1);
        assert!(check_text_unchanged(html, &again).is_ok());
        assert_eq!(strip_injections(&again), html);
        assert!(apply_audio(html, "x.mp3").starts_with("<html><body><audio"));
        // an image rebuild keeps the player
        assert!(carry_audio(&again, &wrapped).contains("Glossarion_ch001.wav"));

        let tmp = tempfile::tempdir().unwrap();
        assert!(chapter_audio_on_disk(tmp.path(), 3).is_none());
        std::fs::create_dir_all(audio_dir(tmp.path())).unwrap();
        std::fs::write(audio_dir(tmp.path()).join("Glossarion_ch003.mp3"), b"").unwrap();
        assert!(chapter_audio_on_disk(tmp.path(), 3).is_none());
        std::fs::write(audio_dir(tmp.path()).join("Glossarion_ch003.wav"), b"RIFF").unwrap();
        assert_eq!(chapter_audio_on_disk(tmp.path(), 3).as_deref(), Some("Glossarion_ch003.wav"));

        let wav = |samples: &[u8]| glossarion_extras::tts::wav_from_pcm(samples, 24000);
        assert_eq!(sniff_audio(&wav(&[1, 2])), "wav");
        assert_eq!(sniff_audio(b"ID3\x04"), "mp3");
        assert_eq!(sniff_audio(b"\xff\xfb\x90"), "mp3");
        assert_eq!(sniff_audio(b"OggS"), "");
        let (joined, kind) = join_audio_parts(&[wav(&[1, 2]), wav(&[3, 4, 5, 6])], "mp3").unwrap();
        assert_eq!(kind, "wav");
        assert_eq!(joined, wav(&[1, 2, 3, 4, 5, 6]));
        let (one, kind) = join_audio_parts(&[b"rawpcm".to_vec()], "pcm").unwrap();
        assert_eq!((one.as_slice(), kind.as_str()), (&b"rawpcm"[..], "pcm"));
        assert!(join_audio_parts(&[wav(&[1, 2]), b"ID3xx".to_vec()], "mp3").is_err());
        let record = tts_record(TTS_COMPLETED, "audio/Glossarion_ch001.mp3", "");
        assert_eq!(record["tts_status"], "tts_completed");
        assert_eq!(record["tts_file"], "audio/Glossarion_ch001.mp3");
        assert!(record.get("tts_error").is_none());
        assert!(!Settings::default().tts);
        assert!(settings(json!({"interactive_images_tts": true})).tts);
    }

    #[test]
    fn image_filenames_and_sniffing() {
        assert_eq!(image_filename(12, 1, "jpeg"), "Glossarion_ch012_1.jpg");
        assert_eq!(sniff_ext(b"\x89PNG....").unwrap(), "png");
        assert_eq!(sniff_ext(b"\xff\xd8\xff").unwrap(), "jpg");
        assert_eq!(sniff_ext(b"RIFF\0\0\0\0WEBPVP8 ").unwrap(), "webp");
        assert!(sniff_ext(b"GIF89a").is_err());
    }

    // -----------------------------------------------------------------------------------------
    // Character priority, outfit reference sheets, the prompt migrations (PySide6
    // tests/test_interactive_images_priority_outfits.py)
    // -----------------------------------------------------------------------------------------

    fn outfits_profile() -> String {
        // a literal (json! would sort the keys; the reply's key order is kept)
        r#"{
  "appearance": {"age": "17", "hair": "silver", "eyes": "green", "face": "unspecified", "build": "slim", "other": ""},
  "outfits": [
    {"name": "school uniform", "clothes": "navy blazer, pleated skirt", "shoes": "loafers",
     "accessories": ["red headband", "gold earrings", "silver earrings"], "when": "at school"},
    {"name": "battle gear", "clothes": "black bodysuit", "shoes": "combat boots", "accessories": ["gas mask"],
     "when": "in a fight"},
    {"name": "gym day", "clothes": "navy blazer, pleated skirt", "shoes": "white sneakers", "accessories": [],
     "when": "PE"}
  ],
  "accessories": [
    {"item": "red headband", "worn_on": "head", "when": ""},
    {"item": "gold earrings", "worn_on": "ears", "when": ""},
    {"item": "silver earrings", "worn_on": "ears", "when": "at parties"},
    {"item": "gas mask", "worn_on": "face", "when": "in a fight"}
  ],
  "comment": "unspecified"
}"#
        .to_string()
    }

    const UNIFORM: &str = "navy blazer, pleated skirt, loafers";

    fn plan_rows(sheets: &[Sheet]) -> Vec<(String, String, Vec<String>, Option<String>)> {
        sheets
            .iter()
            .map(|s| {
                let parent = s.parent.as_ref().and_then(|p| sheets.iter().find(|x| x.id == *p)).map(|x| x.label.clone());
                (s.label.clone(), s.outfit_text.clone(), s.accessories.clone(), parent)
            })
            .collect()
    }

    fn row(label: &str, outfit: &str, items: &[&str], parent: Option<&str>) -> (String, String, Vec<String>, Option<String>) {
        (label.into(), outfit.into(), items.iter().map(|i| i.to_string()).collect(), parent.map(String::from))
    }

    #[test]
    fn the_owner_approved_texts_and_the_new_settings() {
        assert!(DEFAULT_PLANNER_PROMPT.contains("{character_names}\n{priority_characters}\nStyle classes"));
        assert_eq!(DEFAULT_PLANNER_PROMPT.chars().count(), 854);
        assert_eq!(placeholder_default("priority_characters").chars().count(), 77);
        assert!(DEFAULT_REFERENCE_PROMPT.contains("Appearance: {character_profile}\nThis sheet: {sheet_outfit}\n{reference_list}"));
        assert!(DEFAULT_REFERENCE_VARIANT_PROMPT.starts_with("Art style: the attached first reference sheet of {character_name}\n"));
        assert!(DEFAULT_REFERENCE_VARIANT_PROMPT.ends_with(
            "Change only what this sheet wears, even where the attached sheet wears something else: {sheet_outfit}\n{reference_list}"
        ));
        // owner-approved 2026-12-21 (was 490); a saved copy of the 490 text (CRLF too) gets it, an edited one stays
        assert_eq!(DEFAULT_REFERENCE_VARIANT_PROMPT.chars().count(), 542);
        assert_eq!(PRIOR_REFERENCE_VARIANT_PROMPT.chars().count(), 490);
        let key = "interactive_images_reference_variant_prompt";
        assert_eq!(upgrade_prompt(key, PRIOR_REFERENCE_VARIANT_PROMPT.replace('\n', "\r\n")), DEFAULT_REFERENCE_VARIANT_PROMPT);
        let mine = format!("{PRIOR_REFERENCE_VARIANT_PROMPT}\nMine.");
        assert_eq!(upgrade_prompt(key, mine.clone()), mine);
        assert_eq!(settings(json!({key: PRIOR_REFERENCE_VARIANT_PROMPT})).reference_variant_prompt, DEFAULT_REFERENCE_VARIANT_PROMPT);
        let stored = json!({key: PRIOR_REFERENCE_VARIANT_PROMPT, PROMPT_MIGRATIONS_KEY: []});
        assert_eq!(stored_prompt_migration(stored.as_object().unwrap())[key], DEFAULT_REFERENCE_VARIANT_PROMPT);
        let lines: Vec<&str> = DEFAULT_PROFILE_PROMPT.split('\n').collect();
        assert!(lines.contains(&"{\"appearance\": {\"age\": \"\", \"hair\": \"\", \"eyes\": \"\", \"face\": \"\", \"build\": \"\", \"other\": \"\"}, \"outfits\": [{\"name\": \"\", \"clothes\": \"\", \"shoes\": \"\", \"accessories\": [\"\"], \"when\": \"\"}], \"accessories\": [{\"item\": \"\", \"worn_on\": \"\", \"when\": \"\"}], \"comment\": \"\"}"));
        assert!(lines.iter().any(|l| l.starts_with("Keep to what the passages and the glossary say. Write \"unspecified\"")
            && l.ends_with("\"comment\" is anything else about the character.")));
        let s = Settings::default();
        assert_eq!((s.reference_sheets, s.reference_sheets_sent), (4, 2));
        assert_eq!(s.reference_variant_prompt, DEFAULT_REFERENCE_VARIANT_PROMPT);
        assert_eq!(settings(json!({"interactive_images_reference_sheets": 40})).reference_sheets, 12);
        assert_eq!(settings(json!({"interactive_images_reference_sheets_sent": 0})).reference_sheets_sent, 1);
        assert_eq!(settings(json!({"interactive_images_reference_sheets": "x"})).reference_sheets, 4);
        assert!(LINE_DROP_PLACEHOLDERS.contains(&"priority_characters") && LINE_DROP_PLACEHOLDERS.contains(&"sheet_outfit"));
    }

    #[test]
    fn priority_is_stored_per_book_and_orders_the_names() {
        let tmp = tempfile::tempdir().unwrap();
        let names: Vec<String> = ["Mira", "Tomas", "Hana"].map(String::from).to_vec();
        let mut refs = References::default();
        assert_eq!(refs.by_priority(&names), names);
        refs.set_character_priority("Tomas", 3);
        refs.set_character_priority("hana", 3); // one level keeps the glossary order
        refs.set_character_priority("Mira", 9); // clamped to 5
        refs.set_character_priority("Mira", 0); // 0 removes it
        assert_eq!(refs.priority, vec![("Tomas".to_string(), 3), ("hana".to_string(), 3)]);
        assert_eq!(refs.by_priority(&names), ["Tomas", "Hana", "Mira"]);
        refs.set_character_priority("Hana", 5);
        assert_eq!(refs.by_priority(&names), ["Hana", "Tomas", "Mira"]);
        assert_eq!(refs.priority_names(&names), ["Hana", "Tomas"]);
        refs.save(tmp.path()).unwrap();
        let loaded = References::load(tmp.path());
        assert_eq!(loaded.character_priority("hana"), 5);
        assert_eq!(loaded.character_priority("Tomas"), 3);
        // a bad stored value is dropped; removing the character removes its priority
        let path = references_path(tmp.path());
        let mut data: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        data[PRIORITY_KEY]["Bad"] = json!("high");
        std::fs::write(&path, data.to_string()).unwrap();
        let mut loaded = References::load(tmp.path());
        assert!(!loaded.priority.iter().any(|(n, _)| n == "Bad"));
        loaded.add_character("Tomas");
        loaded.remove_character(tmp.path(), "Tomas");
        assert_eq!(loaded.character_priority("Tomas"), 0);
        assert_eq!(loaded.to_json()[PRIORITY_KEY], json!({"Hana": 5}));
    }

    #[test]
    fn priority_characters_expands_or_removes_its_line() {
        let s = Settings::default();
        let mut refs = References::default();
        let blocks = number_blocks("<p>Hello there.</p>");
        let names: Vec<String> = ["Mira", "Tomas", "Hana"].map(String::from).to_vec();
        assert_eq!(priority_characters_text(&s, &names, &refs), "");
        let plain = build_planner_prompts(&s, &blocks, "Ch", &names, &[], 0, 1, "").remove(0).0;
        // without priorities the request is exactly the one sent before the line existed
        let before = DEFAULT_PLANNER_PROMPT.replace("{priority_characters}\n", "");
        let old = Settings { planner_prompt: before, ..s.clone() };
        assert_eq!(plain, build_planner_prompts(&old, &blocks, "Ch", &names, &[], 0, 1, "").remove(0).0);
        assert!(!plain.contains("{priority_characters}") && !plain.contains("more of the pictures"));
        refs.set_character_priority("Hana", 2);
        refs.set_character_priority("Tomas", 4);
        let text = priority_characters_text(&s, &names, &refs);
        assert_eq!(text, "Show these characters in more of the pictures, most important first: Tomas, Hana.");
        let prompt = build_planner_prompts(&s, &blocks, "Ch", &names, &[], 0, 1, &text).remove(0).0;
        assert!(prompt.contains(&format!("Mira\nTomas\nHana\n{text}\nStyle classes")));
        // an emptied placeholder text removes the line too
        let empty = settings(json!({PLACEHOLDER_TEXTS_KEY: {"priority_characters": ""}}));
        assert_eq!(priority_characters_text(&empty, &names, &refs), "");
    }

    #[test]
    fn one_outfit_without_accessories_is_one_sheet() {
        let profile = json!({"appearance": {"hair": "brown"}, "outfits": [
            {"name": "", "clothes": "white lab coat", "shoes": "unspecified", "accessories": [""], "when": ""}],
            "accessories": [{"item": "", "worn_on": "", "when": ""}], "comment": ""})
        .to_string();
        let plan = sheet_plan(&profile, Some(12));
        assert_eq!(plan.len(), 1);
        assert_eq!((plan[0].outfit_text.as_str(), plan[0].accessories.len(), plan[0].parent.is_none()), ("white lab coat", 0, true));
        let s = Settings::default();
        assert_eq!(
            sheet_outfit_text(&s, &plan[0]),
            "white lab coat, with only the accessories this character wears in the attached pictures: no other mask, goggles, glasses, headband, hat or jewellery."
        );
        // a prose profile: one sheet with no outfit, and its "This sheet" line is removed (the request sent before)
        let prose = sheet_plan("A tall mage with silver hair.", None);
        assert_eq!(prose.len(), 1);
        assert_eq!(sheet_outfit_text(&s, &prose[0]), "");
        let request = reference_request_text(&s, "Mira", "Mira", "A tall mage with silver hair.", &[], None);
        assert!(!request.contains("This sheet") && request.ends_with("Appearance: A tall mage with silver hair."));
    }

    #[test]
    fn the_sheet_plan_of_outfits_shoes_and_clashing_accessories() {
        let profile = outfits_profile();
        let sheets = sheet_plan(&profile, Some(12));
        assert_eq!(
            plan_rows(&sheets),
            vec![
                row("school uniform", UNIFORM, &[], None),
                row("school uniform + red headband, gold earrings", UNIFORM, &["red headband", "gold earrings"], Some("school uniform")),
                row("battle gear", "black bodysuit, combat boots", &[], Some("school uniform")),
                row("gym day", "navy blazer, pleated skirt, white sneakers", &[], Some("school uniform")),
                row("school uniform + red headband, silver earrings", UNIFORM, &["red headband", "silver earrings"], Some("school uniform")),
                row("battle gear + gas mask", "black bodysuit, combat boots", &["gas mask"], Some("battle gear")),
            ]
        );
        assert_eq!(sheets.iter().map(|s| s.id.as_str()).collect::<HashSet<_>>().len(), 6);
        assert_eq!(sheets[1].id, "navy blazer pleated skirt loafers+gold earrings+red headband");
        let four: Vec<String> = sheet_plan(&profile, Some(4)).into_iter().map(|s| s.label).collect();
        assert_eq!(four, sheets[..4].iter().map(|s| s.label.clone()).collect::<Vec<_>>());
        assert_eq!(sheet_plan(&profile, Some(1)).len(), 1);
        assert_eq!(sheet_plan(&profile, Some(0)).len(), 1);
        let s = Settings::default();
        assert_eq!(sheet_outfit_text(&s, &sheets[1]), "navy blazer, pleated skirt, loafers, wearing red headband and gold earrings.");
        assert_eq!(sheet_outfit_text(&s, &sheets[5]), "black bodysuit, combat boots, wearing gas mask.");
        assert_eq!(join_items(&["a".into(), "b".into(), "c".into()]), "a, b and c");
        // the image prompts get the appearance and the usual outfit; a sheet's request leaves the outfits to its line
        assert_eq!(
            profile_prompt_text(&profile, true),
            "Age: 17; Hair: silver; Eyes: green; Build: slim; Outfits: navy blazer, pleated skirt, loafers; Accessories: red headband, gold earrings, silver earrings"
        );
        assert_eq!(profile_prompt_text(&profile, false), "Age: 17; Hair: silver; Eyes: green; Build: slim");
        let first = reference_request_text(&s, "Mira", "Mira: a young mage", &profile, &[], Some(&sheets[0]));
        assert!(first.starts_with("Art style: Anime illustration\nCharacter reference sheet of Mira"));
        assert!(first.ends_with("Appearance: Age: 17; Hair: silver; Eyes: green; Build: slim\nThis sheet: navy blazer, pleated skirt, loafers, with only the accessories this character wears in the attached pictures: no other mask, goggles, glasses, headband, hat or jewellery."));
        let other = reference_request_text(
            &s,
            "Mira",
            "Mira: a young mage",
            &profile,
            &[(Some("Mira (school uniform)".into()), "x".into())],
            Some(&sheets[1]),
        );
        assert_eq!(
            other,
            DEFAULT_REFERENCE_VARIANT_PROMPT
                .replace("{character_name}", "Mira")
                .replace("{sheet_outfit}", "navy blazer, pleated skirt, loafers, wearing red headband and gold earrings.")
                .replace("{reference_list}", "Image 1: Mira (school uniform)")
        );
        // the outfits shape still says "no appearance" when everything is unspecified
        let nothing = json!({"appearance": {"age": "30", "hair": "unspecified"}, "outfits": [
            {"name": "", "clothes": "unspecified", "shoes": "unspecified", "accessories": [""], "when": ""}],
            "accessories": [{"item": "unspecified", "worn_on": "", "when": ""}], "comment": ""})
        .to_string();
        assert!(appearance_unspecified(&nothing) && !appearance_unspecified(&profile));
        assert_eq!(sheet_plan(&nothing, Some(12)).len(), 1);
    }

    #[test]
    fn an_old_shape_profile_still_works() {
        let old = r#"{"appearance": {"age": "20s", "hair": "brown", "usual_outfit": "white lab coat",
            "other_outfits": "a suit at meetings", "accessories": "round glasses", "other": ""}, "comment": ""}"#
            .to_string();
        let info = profile_outfits(&old);
        assert_eq!(
            info.outfits,
            vec![Outfit { clothes: "white lab coat".into(), accessories: vec!["round glasses".into()], ..Default::default() }]
        );
        assert_eq!(info.accessories, vec![Accessory { item: "round glasses".into(), ..Default::default() }]);
        assert_eq!(
            plan_rows(&sheet_plan(&old, Some(4))),
            vec![
                row("white lab coat", "white lab coat", &[], None),
                row("white lab coat + round glasses", "white lab coat", &["round glasses"], Some("white lab coat")),
            ]
        );
        assert_eq!(profile_prompt_text(&old, true), "Age: 20s; Hair: brown; Usual outfit: white lab coat; Accessories: round glasses");
        assert_eq!(profile_prompt_text(&old, false), "Age: 20s; Hair: brown");
        assert!(!appearance_unspecified(&old));
        assert!(appearance_unspecified("{\"appearance\": {\"age\": \"20s\", \"other_outfits\": \"a suit\"}, \"comment\": \"\"}"));
    }

    #[test]
    fn the_prompt_migrations_insert_the_new_lines_once() {
        let old_planner = DEFAULT_PLANNER_PROMPT.replace("{priority_characters}\n", "");
        let old_reference = DEFAULT_REFERENCE_PROMPT.replace("This sheet: {sheet_outfit}\n", "");
        assert_eq!(migrate_planner_prompt(&old_planner), DEFAULT_PLANNER_PROMPT);
        assert_eq!(migrate_planner_prompt(DEFAULT_PLANNER_PROMPT), DEFAULT_PLANNER_PROMPT);
        assert_eq!(
            migrate_planner_prompt("Plan it.\nReply with JSON only.\n{paragraphs}"),
            "Plan it.\n{priority_characters}\nReply with JSON only.\n{paragraphs}"
        );
        assert_eq!(migrate_planner_prompt("Plan it."), "Plan it.\n{priority_characters}");
        assert_eq!(
            migrate_planner_prompt("A\r\n{character_names}\r\nB"),
            "A\r\n{character_names}\r\n{priority_characters}\r\nB"
        );
        assert_eq!(migrate_reference_prompt(&old_reference), DEFAULT_REFERENCE_PROMPT);
        assert_eq!(migrate_reference_prompt("Draw {character_name}."), "Draw {character_name}.\nThis sheet: {sheet_outfit}");
        assert_eq!(migrate_reference_prompt(DEFAULT_REFERENCE_PROMPT), DEFAULT_REFERENCE_PROMPT);
        // the run's settings: migrated in memory until the migration is marked done
        let s = settings(json!({"interactive_images_planner_prompt": old_planner,
            "interactive_images_reference_prompt": old_reference}));
        assert_eq!(s.planner_prompt, DEFAULT_PLANNER_PROMPT);
        assert_eq!(s.reference_prompt, DEFAULT_REFERENCE_PROMPT);
        let done = settings(json!({PROMPT_MIGRATIONS_KEY: [SHEETS_PRIORITY_MIGRATION],
            "interactive_images_planner_prompt": old_planner}));
        assert_eq!(done.planner_prompt, old_planner);
        // the stored prompts: migrated once, then marked done; a line removed afterwards stays removed
        let cfg = json!({"interactive_images_planner_prompt": old_planner,
            "interactive_images_reference_prompt": old_reference,
            "interactive_images_profile_prompt": OUTFITS_DEFAULT_PROFILE_PROMPT,
            PROMPT_MIGRATIONS_KEY: ["earlier"]});
        let updates = stored_prompt_migration(cfg.as_object().unwrap());
        assert_eq!(updates["interactive_images_planner_prompt"], DEFAULT_PLANNER_PROMPT);
        assert_eq!(updates["interactive_images_reference_prompt"], DEFAULT_REFERENCE_PROMPT);
        assert_eq!(updates["interactive_images_profile_prompt"], DEFAULT_PROFILE_PROMPT);
        assert_eq!(
            updates[PROMPT_MIGRATIONS_KEY],
            json!(["earlier", SHEETS_PRIORITY_MIGRATION, SHEET_ACCESSORIES_MIGRATION, SHEET_ATTACHED_PICTURES_MIGRATION, STYLE_REFERENCE_ART_ONLY_MIGRATION,
                STYLE_REFERENCE_NO_REUSE_MIGRATION, EXPAND_STYLE_NO_CENTER_MIGRATION])
        );
        let mut after = cfg.as_object().unwrap().clone();
        after.extend(updates);
        after.insert("interactive_images_planner_prompt".into(), json!(old_planner));
        assert!(stored_prompt_migration(&after).is_empty());
        assert_eq!(Settings::from_map(&after).planner_prompt, old_planner);
        // a fresh config only gets the mark
        let fresh = stored_prompt_migration(&Map::new());
        assert_eq!(fresh.len(), 1);
        assert!(!prompt_migration_pending(&fresh));
        assert!(!migration_pending(&fresh, SHEET_ACCESSORIES_MIGRATION));
    }

    #[test]
    fn the_old_sheet_outfit_bare_default_is_migrated_once_and_an_edited_one_stays() {
        let old = json!({PLACEHOLDER_TEXTS_KEY: {"sheet_outfit_bare": OLD_SHEET_OUTFIT_BARE_TEXT, "narrator_line": "{name} is I."},
            PROMPT_MIGRATIONS_KEY: [SHEETS_PRIORITY_MIGRATION]});
        let cfg = old.as_object().unwrap();
        // the run reads the new default until the migration is stored
        assert_eq!(Settings::from_map(cfg).placeholder_text("sheet_outfit_bare"), SHEET_OUTFIT_BARE_TEXT);
        let updates = stored_prompt_migration(cfg);
        assert_eq!(updates[PLACEHOLDER_TEXTS_KEY]["sheet_outfit_bare"], SHEET_OUTFIT_BARE_TEXT);
        assert_eq!(updates[PLACEHOLDER_TEXTS_KEY]["narrator_line"], "{name} is I.");
        assert_eq!(
            updates[PROMPT_MIGRATIONS_KEY],
            json!([SHEETS_PRIORITY_MIGRATION, SHEET_ACCESSORIES_MIGRATION, SHEET_ATTACHED_PICTURES_MIGRATION, STYLE_REFERENCE_ART_ONLY_MIGRATION,
                STYLE_REFERENCE_NO_REUSE_MIGRATION, EXPAND_STYLE_NO_CENTER_MIGRATION])
        );
        let mut after = cfg.clone();
        after.extend(updates);
        assert!(stored_prompt_migration(&after).is_empty());
        // typed again after the migration: kept
        after.insert(PLACEHOLDER_TEXTS_KEY.into(), json!({"sheet_outfit_bare": OLD_SHEET_OUTFIT_BARE_TEXT}));
        assert!(stored_prompt_migration(&after).is_empty());
        assert_eq!(Settings::from_map(&after).placeholder_text("sheet_outfit_bare"), OLD_SHEET_OUTFIT_BARE_TEXT);
        // the 2026-12-18 text ("in the attached art-style pictures", 153 characters) migrates to the new one (143)
        assert_eq!(ART_STYLE_SHEET_OUTFIT_BARE_TEXT.chars().count(), 153);
        assert_eq!(SHEET_OUTFIT_BARE_TEXT.chars().count(), 143);
        let mid = json!({PLACEHOLDER_TEXTS_KEY: {"sheet_outfit_bare": ART_STYLE_SHEET_OUTFIT_BARE_TEXT},
            PROMPT_MIGRATIONS_KEY: [SHEETS_PRIORITY_MIGRATION, SHEET_ACCESSORIES_MIGRATION, STYLE_REFERENCE_ART_ONLY_MIGRATION]});
        let mid = mid.as_object().unwrap();
        assert_eq!(Settings::from_map(mid).placeholder_text("sheet_outfit_bare"), SHEET_OUTFIT_BARE_TEXT);
        let updates = stored_prompt_migration(mid);
        assert_eq!(updates[PLACEHOLDER_TEXTS_KEY]["sheet_outfit_bare"], SHEET_OUTFIT_BARE_TEXT);
        assert_eq!(upgrade_sheet_outfit_bare(ART_STYLE_SHEET_OUTFIT_BARE_TEXT), SHEET_OUTFIT_BARE_TEXT);
        // an edited text is never touched
        let edited = json!({PLACEHOLDER_TEXTS_KEY: {"sheet_outfit_bare": "{outfit}, bare."}});
        let updates = stored_prompt_migration(edited.as_object().unwrap());
        assert!(updates.get(PLACEHOLDER_TEXTS_KEY).is_none());
        assert_eq!(Settings::from_map(edited.as_object().unwrap()).placeholder_text("sheet_outfit_bare"), "{outfit}, bare.");
    }

    #[test]
    fn sheets_are_drawn_a_level_at_a_time_from_their_parent() {
        let tmp = tempfile::tempdir().unwrap();
        let profile = outfits_profile();
        let mut refs = References::default();
        refs.set_profile_from("Mira", &profile, "edited");
        refs.style.push("references/style_1.png".into());
        let s = Settings::default();
        let plan = sheet_plan(&profile, Some(s.reference_sheets));
        assert_eq!(refs.missing_sheets("Mira", &s).len(), 4);
        // sheet 1 first (the art-style reference), then the three drawn from it together
        let (level1, rest) = ready_sheets(&plan, &[0, 1, 2, 3], &[]);
        assert_eq!((level1.clone(), rest.clone()), (vec![0], vec![1, 2, 3]));
        assert_eq!(sheet_references(&refs, "Mira", &plan, &plan[0], &[], 5, None), vec![(None, "references/style_1.png".to_string())]);
        let rel = refs.add_generated_image(tmp.path(), "Mira", b"\x89PNG one", "png").unwrap();
        refs.record_sheet(&rel, &plan[0], 0);
        let files = refs.drawn_sheet_ids("Mira", &plan);
        assert_eq!(files, vec![(plan[0].id.clone(), rel.clone())]);
        let (level2, rest) = ready_sheets(&plan, &rest, &files);
        assert_eq!((level2, rest), (vec![1, 2, 3], vec![]));
        assert_eq!(
            sheet_references(&refs, "Mira", &plan, &plan[2], &files, 5, None),
            vec![(Some("Mira (school uniform)".to_string()), rel.clone())]
        );
        assert_eq!(refs.missing_sheets("Mira", &s).len(), 3);
        // a picture drawn before there were sheets counts as the first sheet
        let mut legacy = References::default();
        legacy.set_profile("Mira", &profile);
        let old = legacy.add_generated_image(tmp.path(), "Mira", b"\x89PNG old", "png").unwrap();
        assert_eq!(legacy.drawn_sheet_ids("Mira", &plan), vec![(plan[0].id.clone(), old)]);
        let two = settings(json!({"interactive_images_reference_sheets": 2}));
        assert_eq!(legacy.missing_sheets("Mira", &two).iter().map(|s| s.id.clone()).collect::<Vec<_>>(), vec![plan[1].id.clone()]);
        // a removed picture drops its sheet entry
        assert!(refs.remove_reference_image(tmp.path(), &rel));
        assert!(refs.sheets.is_empty());
    }

    #[test]
    fn chapter_pictures_attach_up_to_n_sheets_per_character_in_order() {
        let tmp = tempfile::tempdir().unwrap();
        let profile = outfits_profile();
        let mut refs = References::default();
        refs.set_profile("Mira", &profile);
        refs.set_profile("Tomas", "A tall man.");
        let plan = sheet_plan(&profile, Some(4));
        let mut by_order = HashMap::new();
        for order in [2usize, 0, 3, 1] {
            // filed out of order: the plan order counts
            let rel = refs.add_generated_image(tmp.path(), "Mira", format!("{order}").as_bytes(), "png").unwrap();
            refs.record_sheet(&rel, &plan[order], order);
            by_order.insert(order, rel);
        }
        let tomas = refs.add_generated_image(tmp.path(), "Tomas", b"t", "png").unwrap();
        refs.save(tmp.path()).unwrap();
        let refs = References::load(tmp.path());
        assert_eq!(refs.character_images("Mira").1, (0..4).map(|o| by_order[&o].clone()).collect::<Vec<_>>());
        let scene = vec!["Mira".to_string(), "Tomas".to_string()];
        let picked = select_references(&refs, &scene, 5, Some(2));
        assert_eq!(
            picked,
            vec![
                (Some("Mira (school uniform)".to_string()), by_order[&0].clone()),
                (Some("Tomas".to_string()), tomas.clone()),
                (Some("Mira (school uniform + red headband, gold earrings)".to_string()), by_order[&1].clone()),
            ]
        );
        assert_eq!(
            reference_list_text(&picked, DEFAULT_REFERENCE_LINE, "style"),
            "Image 1: Mira (school uniform)\nImage 2: Tomas\nImage 3: Mira (school uniform + red headband, gold earrings)"
        );
        let one = select_references(&refs, &scene, 5, Some(1));
        assert_eq!(one.iter().map(|(n, _)| n.clone().unwrap()).collect::<Vec<_>>(), ["Mira (school uniform)", "Tomas"]);
        // the image model's reference limit still wins
        let two = select_references(&refs, &scene, 2, Some(4));
        assert_eq!(two.iter().map(|(n, _)| n.clone().unwrap()).collect::<Vec<_>>(), ["Mira (school uniform)", "Tomas"]);
    }

    #[test]
    fn a_run_adds_no_sheets_to_drawn_art_and_add_additional_art_does() {
        let tmp = tempfile::tempdir().unwrap();
        let profile = outfits_profile();
        let plan = sheet_plan(&profile, Some(4));
        let ids = |sheets: Vec<Sheet>| sheets.into_iter().map(|s| s.id).collect::<Vec<_>>();
        // no art at all: a run draws the whole plan; Add additional art has nothing (Generate art's job)
        let mut fresh = References::default();
        fresh.set_profile("Mira", &profile);
        let (user, drawn) = fresh.character_images("Mira");
        assert!(run_draws_art(&user, &drawn));
        assert!(!fresh.has_drawn_art("Mira"));
        assert_eq!(fresh.missing_sheets_upto("Mira", 4).len(), 4);
        assert!(fresh.additional_sheets("Mira", 4).is_empty());
        // an old single picture (drawn before there were sheets): the run adds nothing; the button
        // draws the three others, never sheet 1
        let mut old = References::default();
        old.set_profile("Mira", &profile);
        old.add_generated_image(tmp.path(), "Mira", b"\x89PNG old", "png").unwrap();
        let (user, drawn) = old.character_images("Mira");
        assert!(!run_draws_art(&user, &drawn));
        assert!(old.has_drawn_art("Mira"));
        assert_eq!(ids(old.additional_sheets("Mira", 4)), ids(plan[1..].to_vec()));
        assert_eq!(ids(old.additional_sheets("Mira", 2)), vec![plan[1].id.clone()]);
        // every planned sheet is there: one more, from the first sheet, with no outfit
        assert!(old.planned_additions("Mira", 1).is_empty());
        let extra = old.additional_sheets("Mira", 1);
        assert_eq!((extra.len(), extra[0].id.as_str(), extra[0].parent.as_deref()), (1, "extra#1", Some(plan[0].id.as_str())));
        // sheet 1 only, then a profile edited so that sheet 1's recorded id is out of date: still kept
        let mut one = References::default();
        one.set_profile("Mira", &profile);
        let rel = one.add_generated_image(tmp.path(), "Mira", b"\x89PNG one", "png").unwrap();
        one.record_sheet(&rel, &plan[0], 0);
        let (user, drawn) = one.character_images("Mira");
        assert!(!run_draws_art(&user, &drawn));
        assert_eq!(one.additional_sheets("Mira", 4).len(), 3);
        let stale = Sheet { id: "stale-id".into(), ..plan[0].clone() };
        one.record_sheet(&rel, &stale, 0);
        assert_eq!(one.planned_drawn_sheets("Mira", &plan), vec![("stale-id".to_string(), rel.clone()), (plan[0].id.clone(), rel.clone())]);
        assert_eq!(ids(one.additional_sheets("Mira", 4)), ids(plan[1..].to_vec()));
        // the user's own images are not drawn art (the run draws none); the button draws one more sheet from the first
        let mut own = References::default();
        own.set_profile("Mira", &profile);
        let pic = tmp.path().join("mine.png");
        std::fs::write(&pic, b"\x89PNG mine").unwrap();
        let rel = own.add_reference_image(tmp.path(), &pic, Some("Mira")).unwrap();
        let (user, drawn) = own.character_images("Mira");
        assert!(!run_draws_art(&user, &drawn));
        assert!(!own.has_drawn_art("Mira") && own.planned_additions("Mira", 4).is_empty());
        let extra = own.additional_sheets("Mira", 4);
        assert_eq!((extra.len(), extra[0].parent.clone()), (1, Some(format!("{PICTURE_PARENT}{rel}"))));
    }

    #[test]
    fn the_add_additional_art_tooltips() {
        assert_eq!(ADDITIONAL_ART_LABEL, "Add additional art");
        assert_eq!(
            additional_art_tooltip(1),
            "Draw the 1 more reference sheet this profile plans (outfits and accessories), from the first sheet."
        );
        assert_eq!(
            additional_art_tooltip(3),
            "Draw the 3 more reference sheets this profile plans (outfits and accessories), from the first sheet."
        );
        assert_eq!(
            additional_art_tooltip(0),
            "Draw one more reference sheet of this character and add it; the pictures on the card stay."
        );
    }

    /// A fake OpenAI-compatible image endpoint: request `i` gets the picture `\x89PNG-<i>` after
    /// `delay` (None = never answers); it records each request's prompt and attached pictures and
    /// the most requests it had at once, and when each request arrived.
    struct FakeImages {
        base: String,
        seen: Arc<Mutex<Vec<(String, Vec<Vec<u8>>)>>>,
        peak: Arc<std::sync::atomic::AtomicUsize>,
        starts: Arc<Mutex<Vec<std::time::Instant>>>,
    }

    async fn fake_images(delay: Option<std::time::Duration>) -> FakeImages {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen: Arc<Mutex<Vec<(String, Vec<Vec<u8>>)>>> = Arc::default();
        let peak = Arc::new(AtomicUsize::new(0));
        let busy = Arc::new(AtomicUsize::new(0));
        let starts: Arc<Mutex<Vec<std::time::Instant>>> = Arc::default();
        let (seen2, peak2, starts2) = (seen.clone(), peak.clone(), starts.clone());
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                let (seen, peak, busy, starts) = (seen2.clone(), peak2.clone(), busy.clone(), starts2.clone());
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 65536];
                    let body = loop {
                        let n = sock.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                        let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();
                        let len: usize = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
                            .unwrap_or(0);
                        if buf.len() >= end + 4 + len {
                            break buf[end + 4..end + 4 + len].to_vec();
                        }
                    };
                    starts.lock().unwrap().push(std::time::Instant::now());
                    let now = busy.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    let v: Value = serde_json::from_slice(&body).unwrap_or_default();
                    let content = v["messages"].as_array().and_then(|m| m.last()).map(|m| m["content"].clone()).unwrap_or_default();
                    let prompt = content[0]["text"].as_str().unwrap_or("").to_string();
                    let images: Vec<Vec<u8>> = content
                        .as_array()
                        .map(|parts| {
                            parts
                                .iter()
                                .filter_map(|p| p["image_url"]["url"].as_str())
                                .filter_map(|u| u.split_once("base64,").map(|(_, d)| base64::engine::general_purpose::STANDARD.decode(d).unwrap()))
                                .collect()
                        })
                        .unwrap_or_default();
                    let index = {
                        let mut seen = seen.lock().unwrap();
                        seen.push((prompt, images));
                        seen.len() - 1
                    };
                    match delay {
                        Some(d) => tokio::time::sleep(d).await,
                        None => std::future::pending::<()>().await,
                    }
                    busy.fetch_sub(1, Ordering::SeqCst);
                    let picture = [b"\x89PNG-".as_slice(), index.to_string().as_bytes()].concat();
                    let text = json!({ "b64_json": b64(&picture) }).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                        text.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        FakeImages { base, seen, peak, starts }
    }

    /// A fake OpenAI-compatible text endpoint: request `i` gets `replies[min(i, last)]`; it records each prompt.
    struct FakeText {
        base: String,
        seen: Arc<Mutex<Vec<String>>>,
    }

    async fn fake_text(replies: Vec<&'static str>) -> FakeText {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let seen2 = seen.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                let (seen, replies) = (seen2.clone(), replies.clone());
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 65536];
                    let body = loop {
                        let n = sock.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                        let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();
                        let len: usize = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
                            .unwrap_or(0);
                        if buf.len() >= end + 4 + len {
                            break buf[end + 4..end + 4 + len].to_vec();
                        }
                    };
                    let v: Value = serde_json::from_slice(&body).unwrap_or_default();
                    let content = v["messages"].as_array().and_then(|m| m.last()).map(|m| m["content"].clone()).unwrap_or_default();
                    let prompt = match &content {
                        Value::String(s) => s.clone(),
                        other => other[0]["text"].as_str().unwrap_or("").to_string(),
                    };
                    let index = {
                        let mut seen = seen.lock().unwrap();
                        seen.push(prompt);
                        seen.len() - 1
                    };
                    let reply = replies[index.min(replies.len() - 1)];
                    let text = json!({
                        "id": "x", "object": "chat.completion", "model": "gpt-4o-mini",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                        text.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        FakeText { base, seen }
    }

    struct Stores {
        config: ConfigStore,
        providers: Arc<Mutex<ProviderRegistry>>,
        bus: EventBus,
        glossary: GlossaryStore,
        progress: ProgressStore,
        book: BookRecord,
        _providers_dir: tempfile::TempDir,
    }

    fn stores(output_folder: &Path) -> Stores {
        let db = glossarion_core::db::Db::open_in_memory().unwrap();
        let providers_dir = tempfile::tempdir().unwrap();
        let config = ConfigStore::new(db.clone());
        // no API call delay unless a test sets one (a new config waits 3-7 s per request)
        config.patch(json!({"delay": 0}).as_object().unwrap()).unwrap();
        Stores {
            config,
            providers: Arc::new(Mutex::new(ProviderRegistry::load(providers_dir.path()).unwrap())),
            bus: EventBus::new(256),
            glossary: GlossaryStore::new(db.clone()),
            progress: ProgressStore::new(db),
            book: BookRecord {
                id: "book".into(),
                title: "Book".into(),
                translated_title: None,
                author: String::new(),
                source_path: String::new(),
                output_folder: output_folder.to_string_lossy().into_owned(),
                cover_href: None,
                accent: String::new(),
                total_chapters: 0,
                completed_chapters: 0,
                status: String::new(),
                created_at: 0,
                updated_at: 0,
            },
            _providers_dir: providers_dir,
        }
    }

    fn mira_with_sheet_one(out: &Path) -> (References, String) {
        let mut refs = References::default();
        refs.set_profile_from("Mira", &outfits_profile(), "edited");
        let plan = sheet_plan(&outfits_profile(), Some(12));
        let rel = refs.add_generated_image(out, "Mira", b"\x89PNG-sheet-one", "png").unwrap();
        refs.record_sheet(&rel, &plan[0], 0);
        refs.save(out).unwrap();
        (refs, rel)
    }

    #[tokio::test]
    async fn add_additional_art_draws_only_the_missing_sheets_from_their_parents_in_parallel() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let (refs, first) = mira_with_sheet_one(out);
        let server = fake_images(Some(std::time::Duration::from_millis(150))).await;
        let st = stores(out);
        st.config.patch(json!({"interactive_images_reference_sheets": 12}).as_object().unwrap()).unwrap();
        let s = Settings::from_map(&st.config.get_all().unwrap());
        let plan = sheet_plan(&outfits_profile(), Some(12));
        let wanted = refs.additional_sheets("Mira", 12);
        assert_eq!(wanted.len(), plan.len() - 1);
        // some sheets are drawn from a sheet other than the first (a second level)
        assert!(wanted.iter().any(|w| w.parent.as_deref() != Some(plan[0].id.as_str())));
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut ticks = Vec::new();
        let result = draw_additional_art(&env, "Mira", None, s, refs, "text".into(), "fake-image".into(), route, false, |d, t, f| {
            ticks.push((d, t, f))
        })
        .await
        .unwrap();
        assert!(!result.stopped);
        assert_eq!((result.images, result.failed), (wanted.len(), 0));
        assert_eq!(ticks.first(), Some(&(0, wanted.len(), 0)));
        assert_eq!(ticks.last(), Some(&(wanted.len(), wanted.len(), 0)));
        // one request per missing sheet; sheet 1 kept as it was
        let seen = server.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), wanted.len());
        assert!(server.peak.load(std::sync::atomic::Ordering::SeqCst) >= 2, "batch mode requests a level together");
        let refs = References::load(out);
        let folder = interactive_dir(out);
        assert_eq!(std::fs::read(folder.join(&first)).unwrap(), b"\x89PNG-sheet-one");
        let files = refs.planned_drawn_sheets("Mira", &plan);
        assert_eq!(files.len(), plan.len());
        assert!(refs.planned_additions("Mira", 12).is_empty());
        // each sheet's request carried exactly the picture of its parent sheet, named after it
        for sheet in &wanted {
            let rel = &files.iter().find(|(id, _)| *id == sheet.id).unwrap().1;
            let bytes = std::fs::read(folder.join(rel)).unwrap();
            let index: usize = String::from_utf8_lossy(&bytes[b"\x89PNG-".len()..]).parse().unwrap();
            let parent_id = sheet.parent.clone().unwrap();
            let parent_rel = &files.iter().find(|(id, _)| *id == parent_id).unwrap().1;
            let parent_bytes = std::fs::read(folder.join(parent_rel)).unwrap();
            let (prompt, images) = &seen[index];
            assert_eq!(images, &vec![parent_bytes], "sheet {}", sheet.label);
            let parent_label = plan.iter().find(|p| p.id == parent_id).unwrap().label.clone();
            assert!(prompt.contains(&format!("Mira ({parent_label})")), "{prompt}");
        }
    }

    #[tokio::test]
    async fn regenerate_sheet_from_another_parent_keeps_its_name_and_place_and_can_be_undone() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let (mut refs, first) = mira_with_sheet_one(out);
        let plan = sheet_plan(&outfits_profile(), Some(12));
        for (i, sheet) in plan.iter().enumerate().skip(1) {
            let rel = refs.add_generated_image(out, "Mira", format!("PNG-old{i}").as_bytes(), "png").unwrap();
            refs.record_sheet(&rel, sheet, i);
        }
        let target = refs.character_images("Mira").1.last().unwrap().clone();
        let current = refs.sheet_parent_picture("Mira", &target).unwrap();
        let (parent, parent_label) =
            refs.sheet_parent_choices("Mira", &target).into_iter().find(|(r, _)| *r != current).unwrap();
        refs.rename_picture(&target, "Night");
        refs.set_picture_order("Mira", std::slice::from_ref(&target));
        refs.save(out).unwrap();
        let old_bytes = std::fs::read(interactive_dir(out).join(&target)).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(10))).await;
        let st = stores(out);
        let s = Settings::from_map(&st.config.get_all().unwrap());
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let job = Some((target.clone(), Some(parent.clone())));
        let result = draw_additional_art(&env, "Mira", job, s, refs, "text".into(), "fake-image".into(), route, false, |_, _, _| {})
            .await
            .unwrap();
        assert_eq!((result.images, result.failed), (1, 0));
        // one request, carrying only the chosen parent's picture, named after it
        let seen = server.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        let folder = interactive_dir(out);
        assert_eq!(seen[0].1, vec![std::fs::read(folder.join(&parent)).unwrap()]);
        assert!(seen[0].0.contains(&format!("Mira ({parent_label})")), "{}", seen[0].0);
        // the new picture keeps the name and the place; the chosen parent is stored; sheet 1 untouched
        let mut refs = References::load(out);
        let order: Vec<String> = refs.character_pictures("Mira").into_iter().map(|(r, _)| r).collect();
        let new = order[0].clone();
        assert_ne!(new, target);
        assert!(!order.contains(&target));
        assert_eq!(refs.picture_name(&new), "Night");
        assert_eq!(refs.sheet_parent_picture("Mira", &new), Some(parent.clone()));
        assert_eq!(std::fs::read(folder.join(&first)).unwrap(), b"\x89PNG-sheet-one");
        let tip = refs.art_undo_tooltip("Mira", None);
        assert!(tip.starts_with(&format!("Undo Regenerate sheet from {parent_label}: restore the ")), "{tip}");
        // undo: the old picture, its name, its place and its parent are back
        assert!(refs.undo_art(out, "Mira").is_some());
        assert_eq!(std::fs::read(folder.join(&target)).unwrap(), old_bytes);
        assert_eq!(refs.character_pictures("Mira")[0].0, target);
        assert_eq!(refs.picture_name(&target), "Night");
        assert_eq!(refs.sheet_parent_picture("Mira", &target), Some(current));
        assert!(!folder.join(&new).exists());
    }

    #[tokio::test]
    async fn stop_during_add_additional_art_keeps_the_sheets_as_they_were() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let (refs, first) = mira_with_sheet_one(out);
        let server = fake_images(None).await;
        let st = stores(out);
        let s = Settings::from_map(&st.config.get_all().unwrap());
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let stopper = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            stopper.cancel();
        });
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            draw_additional_art(&env, "Mira", None, s, refs, "text".into(), "fake-image".into(), route, false, |_, _, _| {}),
        )
        .await
        .expect("Stop ends the job")
        .unwrap();
        assert!(result.stopped);
        assert_eq!((result.images, result.failed), (0, 0));
        assert!(!server.seen.lock().unwrap().is_empty());
        let refs = References::load(out);
        assert_eq!(refs.character_images("Mira").1, vec![first]);
        assert_eq!(refs.additional_sheets("Mira", 4).len(), 3);
    }

    // ---- Auto Expand Profiles, the object sheet prompt, the art-style-only reference text ----

    #[test]
    fn the_owner_approved_object_prompts_and_style_reference_text_and_the_new_settings() {
        assert_eq!(DEFAULT_OBJECT_REFERENCE_PROMPT.chars().count(), 418);
        assert_eq!(
            DEFAULT_OBJECT_REFERENCE_PROMPT,
            "Art style: {art_style}\nObject reference sheet of {character_name}: the same object drawn from the front, side and back, plus a close-up of its details, plain light background, no people, no text. Every view shows the same object with the same details. It is a thing, not a character: no face, eyes, arms or legs unless its description says it has them.\n{glossary_entry}\nAppearance: {character_profile}\n{reference_list}"
        );
        assert_eq!(OLD_OBJECT_REFERENCE_PROMPT.chars().count(), 285);
        assert_eq!(DEFAULT_OBJECT_PROFILE_PROMPT.chars().count(), 726);
        assert_eq!(UNTYPED_OBJECT_PROFILE_PROMPT.chars().count(), 720);
        // the "type" draft: the JSON line asks for "type": "Object", the not-visible reply is "type": "Other"
        assert_eq!(
            DEFAULT_OBJECT_PROFILE_PROMPT,
            UNTYPED_OBJECT_PROFILE_PROMPT
                .replace("{\"appearance\": {\"shape\"", "{\"type\": \"Object\", \"appearance\": {\"shape\"")
                .replace("{\"appearance\": \"unspecified\", \"comment\": \"\"}", "{\"type\": \"Other\", \"comment\": \"\"}")
        );
        assert_eq!(DRAFT_OBJECT_PROFILE_PROMPT.chars().count(), 690);
        assert_eq!(PRIOR_OBJECT_PROFILE_PROMPT.chars().count(), 675);
        assert_eq!(
            UNTYPED_OBJECT_PROFILE_PROMPT,
            "Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n{glossary_entry}\nPassages from the novel that mention {character_name}:\n{passages}\nReply with only this JSON object, filled in:\n{\"appearance\": {\"shape\": \"\", \"size\": \"\", \"materials\": \"\", \"colours\": \"\", \"details\": \"\"}, \"comment\": \"\"}\nIf {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, reply instead with only {\"appearance\": \"unspecified\", \"comment\": \"\"}, the comment filled in.\nKeep to what the passages and the glossary say. Write \"unspecified\" for any detail they do not give. \"details\" is any visible feature that identifies it at a glance; \"comment\" is anything else about it."
        );
        let s = Settings::default();
        assert_eq!(s.object_reference_prompt, DEFAULT_OBJECT_REFERENCE_PROMPT);
        assert_eq!(s.object_profile_prompt, DEFAULT_OBJECT_PROFILE_PROMPT);
        assert!(s.auto_expand);
        // the dropdown's default is Characters (every type with a gender field); a stored All stays
        assert_eq!(s.auto_expand_mode, "characters");
        assert_eq!(settings(json!({"interactive_images_auto_expand_mode": "all"})).auto_expand_mode, "all");
        assert!(s.auto_expand_custom_types.is_empty());
        let s = settings(json!({
            "interactive_images_auto_expand": "0",
            "interactive_images_auto_expand_mode": " Custom ",
            "interactive_images_auto_expand_custom_types": "Item, Place ,item",
            "interactive_images_object_reference_prompt": "   ",
        }));
        assert!(!s.auto_expand);
        assert_eq!(s.auto_expand_mode, "custom");
        assert_eq!(s.auto_expand_custom_types, vec!["item", "place"]);
        // a blank object prompt is the built-in one; an unknown mode is All
        assert_eq!(s.object_reference_prompt, DEFAULT_OBJECT_REFERENCE_PROMPT);
        assert_eq!(settings(json!({"interactive_images_auto_expand_mode": "nope"})).auto_expand_mode, "characters");
        assert_eq!(
            Settings::default().placeholder_text("style_reference"),
            "art style reference: use only its art style (line weight, eye style, shading and colours). Do not reuse any of its characters: draw the character as described"
        );
        assert_eq!(STYLE_REFERENCE_TEXT, "art style reference: use only its art style (line weight, eye style, shading and colours). Do not reuse any of its characters: draw the character as described");
    }

    #[test]
    fn the_old_style_reference_default_is_migrated_once_and_an_edited_one_stays() {
        let old = json!({PLACEHOLDER_TEXTS_KEY: {"style_reference": OLD_STYLE_REFERENCE_TEXT, "narrator_line": "{name} is I."},
            PROMPT_MIGRATIONS_KEY: [SHEETS_PRIORITY_MIGRATION, SHEET_ACCESSORIES_MIGRATION]});
        let cfg = old.as_object().unwrap();
        // the run reads the new default until the migration is stored
        assert_eq!(Settings::from_map(cfg).placeholder_text("style_reference"), STYLE_REFERENCE_TEXT);
        let updates = stored_prompt_migration(cfg);
        assert_eq!(updates[PLACEHOLDER_TEXTS_KEY]["style_reference"], STYLE_REFERENCE_TEXT);
        assert_eq!(updates[PLACEHOLDER_TEXTS_KEY]["narrator_line"], "{name} is I.");
        assert_eq!(
            updates[PROMPT_MIGRATIONS_KEY],
            json!([SHEETS_PRIORITY_MIGRATION, SHEET_ACCESSORIES_MIGRATION, SHEET_ATTACHED_PICTURES_MIGRATION, STYLE_REFERENCE_ART_ONLY_MIGRATION,
                STYLE_REFERENCE_NO_REUSE_MIGRATION, EXPAND_STYLE_NO_CENTER_MIGRATION])
        );
        let mut after = cfg.clone();
        after.extend(updates);
        assert!(stored_prompt_migration(&after).is_empty());
        // typed again after the migration: kept
        after.insert(PLACEHOLDER_TEXTS_KEY.into(), json!({"style_reference": OLD_STYLE_REFERENCE_TEXT}));
        assert!(stored_prompt_migration(&after).is_empty());
        assert_eq!(Settings::from_map(&after).placeholder_text("style_reference"), OLD_STYLE_REFERENCE_TEXT);
        // an edited text is never touched
        let edited = json!({PLACEHOLDER_TEXTS_KEY: {"style_reference": "my style"},
            PROMPT_MIGRATIONS_KEY: [SHEETS_PRIORITY_MIGRATION, SHEET_ACCESSORIES_MIGRATION]});
        let updates = stored_prompt_migration(edited.as_object().unwrap());
        assert!(updates.get(PLACEHOLDER_TEXTS_KEY).is_none());
        assert_eq!(Settings::from_map(edited.as_object().unwrap()).placeholder_text("style_reference"), "my style");
        // the default of 2026-12-20, its own migration done already
        let art_only = json!({PLACEHOLDER_TEXTS_KEY: {"style_reference": ART_ONLY_STYLE_REFERENCE_TEXT},
            PROMPT_MIGRATIONS_KEY: [SHEETS_PRIORITY_MIGRATION, STYLE_REFERENCE_ART_ONLY_MIGRATION]});
        let art_only = art_only.as_object().unwrap();
        assert_eq!(Settings::from_map(art_only).placeholder_text("style_reference"), STYLE_REFERENCE_TEXT);
        assert_eq!(stored_prompt_migration(art_only)[PLACEHOLDER_TEXTS_KEY]["style_reference"], STYLE_REFERENCE_TEXT);
        // the other default texts are not touched
        assert_eq!(
            SHEET_OUTFIT_BARE_TEXT,
            "{outfit}, with only the accessories this character wears in the attached pictures: no other mask, goggles, glasses, headband, hat or jewellery."
        );
    }

    fn expand_entries() -> Vec<GEntry> {
        vec![
            entry("character", "Mira", "", "female", "Mira: a young mage"),
            entry("character", "Hana", "", "female", "Hana: a knight"),
            entry("item", "Silver Key", "", "", "Silver Key: a key made of silver, long and thin"),
            entry("place", "Old Mill", "", "", "Old Mill: a ruined mill"),
        ]
    }

    #[test]
    fn auto_expand_filters_by_the_selected_types() {
        let all = all_types();
        assert!(auto_expand_allows(&all, "character") && auto_expand_allows(&all, "item") && auto_expand_allows(&all, ""));
        // the default, Characters: every type with a gender field (character, titles, nicknames), no other
        let chars = Settings::default();
        assert!(auto_expand_allows(&chars, "character") && auto_expand_allows(&chars, ""));
        assert!(auto_expand_allows(&chars, "titles") && auto_expand_allows(&chars, "nicknames"));
        assert!(!auto_expand_allows(&chars, "item") && !auto_expand_allows(&chars, "terms") && !auto_expand_allows(&chars, "locations"));
        let custom = settings(json!({"interactive_images_auto_expand_mode": "custom", "interactive_images_auto_expand_custom_types": ["items"]}));
        assert!(auto_expand_allows(&custom, "item") && auto_expand_allows(&custom, "items"));
        assert!(!auto_expand_allows(&custom, "character") && !auto_expand_allows(&custom, "place"));
        let off = settings(json!({"interactive_images_auto_expand": false}));
        assert!(!auto_expand_allows(&off, "character"));
        let entries = expand_entries();
        let types = &Settings::default().entry_types;
        assert!(is_object_entry(&entries, "Silver Key", types) && is_object_entry(&entries, "old mill", types));
        assert!(!is_object_entry(&entries, "Mira", types) && !is_object_entry(&entries, "Unknown hand-added name", types));
        assert_eq!(entry_kind(&entries, "Silver Key"), "item");
        assert!(is_character_kind("Characters", types) && is_character_kind("", types) && !is_character_kind("item", types));
    }

    fn all_types() -> Settings {
        settings(json!({"interactive_images_auto_expand_mode": "all"}))
    }

    #[test]
    fn a_character_is_an_entry_whose_type_has_a_gender_field() {
        // a config without Entry Type Configuration: the Glossary Manager's defaults
        let defaults = Settings::default().entry_types;
        for kind in ["character", "Character", "characters", "titles", "title", "Nicknames", "nickname", ""] {
            assert!(is_character_kind(kind, &defaults), "{kind}");
        }
        for kind in ["terms", "term", "surnames", "locations", "location", "item", "place"] {
            assert!(!is_character_kind(kind, &defaults), "{kind}");
        }
        // the stored configuration decides: a custom type counts as the user set it, a default can be turned off
        let cfg = settings(json!({"custom_entry_types": {
            "character": {"enabled": true, "has_gender": true},
            "creature": {"enabled": true, "has_gender": true},
            "ability": {"enabled": true, "has_gender": false},
            "titles": {"enabled": true, "has_gender": false},
            "term": {"enabled": true, "has_gender": false},
        }}));
        let types = &cfg.entry_types;
        assert!(is_character_kind("creature", types) && is_character_kind("Creatures", types));
        assert!(!is_character_kind("ability", types) && !is_character_kind("titles", types));
        // the legacy `term` key and its plural read alike; a type the configuration does not list is a character only as `character`
        assert!(!is_character_kind("terms", types) && !is_character_kind("term", types));
        assert!(!is_character_kind("nicknames", types));
        // the one object test: an entry of a type without a gender field is an object
        let entries = vec![
            entry("creature", "Fenn", "", "", "Fenn: a fox spirit"),
            entry("ability", "Frostbite", "", "", "Frostbite: a spell"),
            entry("character", "Mira", "", "female", "Mira: a mage"),
        ];
        assert!(!is_object_entry(&entries, "Fenn", types) && is_object_entry(&entries, "Frostbite", types));
        assert!(!is_object_entry(&entries, "Mira", types));
        // Characters = every type with the gender field on, so a custom one with it on is expanded
        let chars = settings(json!({"custom_entry_types": {"creature": {"enabled": true, "has_gender": true}, "ability": {"enabled": true, "has_gender": false}}}));
        assert_eq!(chars.auto_expand_mode, "characters");
        assert!(auto_expand_allows(&chars, "creature") && !auto_expand_allows(&chars, "ability"));
        // Custom ticks types whatever their gender field says
        let custom = settings(json!({"interactive_images_auto_expand_mode": "custom", "interactive_images_auto_expand_custom_types": ["ability"],
            "custom_entry_types": {"creature": {"has_gender": true}, "ability": {"has_gender": false}}}));
        assert!(auto_expand_allows(&custom, "ability") && !auto_expand_allows(&custom, "creature"));
    }

    #[test]
    fn the_plan_attaches_mentioned_entries_next_to_a_character_and_respects_the_limit() {
        let entries = expand_entries();
        let refs = References::default();
        let s = all_types();
        let scene = vec!["Mira".to_string()];
        let (attach, missing) = auto_expand_plan(&entries, &refs, &scene, "Mira holds the silver key near the Old Mill.", &s, 5);
        assert_eq!(attach, vec!["Mira", "Silver Key", "Old Mill"]);
        assert_eq!(
            missing,
            vec![("Mira".to_string(), false), ("Silver Key".to_string(), true), ("Old Mill".to_string(), true)]
        );
        // the reference limit: only the first entries are made
        let (attach, missing) = auto_expand_plan(&entries, &refs, &scene, "Mira holds the silver key.", &s, 1);
        assert_eq!(attach, vec!["Mira", "Silver Key"]);
        assert_eq!(missing, vec![("Mira".to_string(), false)]);
        // no reference slot, or off: the scene as it is, nothing made
        assert_eq!(auto_expand_plan(&entries, &refs, &scene, "the silver key", &s, 0), (scene.clone(), vec![]));
        let off = settings(json!({"interactive_images_auto_expand": false}));
        assert_eq!(auto_expand_plan(&entries, &refs, &scene, "the silver key", &off, 5), (scene.clone(), vec![]));
        // an object counts only next to a character; a whole word only
        assert!(auto_expand_plan(&entries, &refs, &[], "the silver key", &s, 5).1.is_empty());
        assert_eq!(auto_expand_plan(&entries, &refs, &scene, "Mira and the silver keys", &s, 5).0, vec!["Mira"]);
        // the type filter: Characters (the default) expands no object (and attaches one only when it has a picture)
        let chars = Settings::default();
        let (attach, missing) = auto_expand_plan(&entries, &refs, &scene, "Mira holds the silver key.", &chars, 5);
        assert_eq!(attach, vec!["Mira"]);
        assert_eq!(missing, vec![("Mira".to_string(), false)]);
        let mut with_key = References::default();
        with_key.characters.push(("Silver Key".into(), vec!["references/key_1.png".into()]));
        let (attach, missing) = auto_expand_plan(&entries, &with_key, &scene, "Mira holds the silver key.", &chars, 5);
        assert_eq!(attach, vec!["Mira", "Silver Key"]);
        assert_eq!(missing, vec![("Mira".to_string(), false)]);
        // an entry marked "Not a visible thing" is never made again
        let mut marked = References::default();
        marked.set_not_visible("Silver Key", true);
        let (attach, missing) = auto_expand_plan(&entries, &marked, &scene, "Mira holds the silver key.", &s, 5);
        assert_eq!(attach, vec!["Mira", "Silver Key"]);
        assert_eq!(missing, vec![("Mira".to_string(), false)]);
        // one that has a picture is not made again; an entry known under another spelling is not added twice
        let mut refs = References::default();
        refs.characters.push(("Mira".into(), vec!["references/mira_1.png".into()]));
        let (_, missing) = auto_expand_plan(&entries, &refs, &scene, "Mira holds the silver key.", &s, 5);
        assert_eq!(missing, vec![("Silver Key".to_string(), true)]);
        let mut linked = expand_entries();
        linked[0].aliases = vec!["Mirabel".into()];
        let (attach, _) = auto_expand_plan(&linked, &References::default(), &scene, "Mirabel and Mira stand together", &s, 5);
        assert_eq!(attach, vec!["Mira"]);
    }

    #[test]
    fn an_object_sheet_uses_the_object_prompt_and_an_edited_one_stays() {
        let s = Settings::default();
        // with its object profile, {character_profile} is filled
        let profile = "{\"appearance\": {\"shape\": \"long and thin\", \"size\": \"unspecified\", \"materials\": \"silver\"}, \"comment\": \"\"}";
        let text = reference_request_text_for(&s, "Silver Key", "Silver Key: a key made of silver", profile, &[], None, true);
        assert!(text.contains("\nAppearance: Shape: long and thin; Materials: silver\n") || text.ends_with("\nAppearance: Shape: long and thin; Materials: silver"), "{text}");
        assert!(text.contains("It is a thing, not a character: no face, eyes, arms or legs unless its description says it has them."));
        let text = reference_request_text_for(
            &s,
            "Silver Key",
            "Silver Key: a key made of silver",
            "",
            &[(None, "references/style_1.png".to_string())],
            None,
            true,
        );
        assert_eq!(
            text,
            format!(
                "Art style: Anime illustration\nObject reference sheet of Silver Key: the same object drawn from the front, side and back, plus a close-up of its details, plain light background, no people, no text. Every view shows the same object with the same details. It is a thing, not a character: no face, eyes, arms or legs unless its description says it has them.\nSilver Key: a key made of silver\nImage 1: {STYLE_REFERENCE_TEXT}"
            )
        );
        // no object profile: its line is removed
        assert!(!text.contains("Character reference sheet") && !text.contains("Appearance:"));
        let edited = settings(json!({"interactive_images_object_reference_prompt": "Draw {character_name}: {glossary_entry}"}));
        assert_eq!(
            reference_request_text_for(&edited, "Silver Key", "a key", "", &[], None, true),
            "Draw Silver Key: a key"
        );
        // a character keeps the character prompt
        assert!(reference_request_text_for(&s, "Mira", "", "Tall.", &[], None, false).contains("Character reference sheet of Mira"));
        assert_eq!(CardStep::parse("profile"), Some(CardStep::Profile));
        assert_eq!(CardStep::parse(" art "), Some(CardStep::Art));
        assert_eq!(CardStep::parse("additional"), Some(CardStep::Additional));
        assert_eq!(CardStep::parse("x"), None);
    }

    /// The Ctx of an Auto Expand test: Mira and Hana have profiles (so no text model is asked), no pictures.
    fn expand_ctx<'a>(env: &'a RunEnv<'a>, out: &Path, route: ImageRoute, settings: Value) -> Ctx<'a> {
        env.config.patch(settings.as_object().unwrap()).unwrap();
        let s = Settings::from_map(&env.config.get_all().unwrap());
        let mut refs = References::default();
        refs.set_profile_from("Mira", &outfits_profile(), "edited");
        refs.set_profile_from("Hana", "Hana: a knight with short red hair.", "edited");
        refs.save(out).unwrap();
        let mut ctx = card_ctx(env, s, refs, "gpt-4o-mini".into(), "fake-image".into(), Some(route), false);
        ctx.entries = expand_entries();
        ctx
    }

    /// The config that sends the text model's requests (the object profile) to `text`.
    fn text_config(text: &FakeText) -> Value {
        json!({"use_custom_openai_endpoint": true, "openai_base_url": text.base, "api_key": "test-key", "model": "gpt-4o-mini",
            "interactive_images_text_model": "gpt-4o-mini"})
    }

    fn two_pictures() -> (Vec<(Vec<String>, &'static str)>, Vec<String>) {
        (
            vec![
                (vec!["Mira".to_string()], "Mira holds the silver key."),
                (vec!["Hana".to_string()], "Hana looks at the silver key on the table."),
            ],
            vec!["Mira".into(), "Hana".into(), "Silver Key".into()],
        )
    }

    #[tokio::test]
    async fn two_pictures_that_need_the_same_entry_make_it_once_and_both_attach_it() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(150))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        // object types selected (All): the key gets its object profile (text model), then its object sheet
        let text = fake_text(vec!["{\"appearance\": {\"shape\": \"long and thin\", \"size\": \"unspecified\", \"materials\": \"silver\", \"colours\": \"\", \"details\": \"\"}, \"comment\": \"\"}"]).await;
        let mut cfg = text_config(&text);
        cfg["interactive_images_reference_sheets"] = json!(4);
        cfg["interactive_images_auto_expand_mode"] = json!("all");
        let mut ctx = expand_ctx(&env, out, route, cfg);
        let (pictures, _) = two_pictures();
        let lists = ctx.auto_expand(&pictures, 5).await.unwrap();
        // the Silver Key is in both pictures' references; both characters have one sheet; one request each
        assert_eq!(lists, vec![vec!["Mira", "Silver Key"], vec!["Hana", "Silver Key"]]);
        let seen = server.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 3, "three entries, three requests: {:?}", seen.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>());
        assert_eq!(seen.iter().filter(|(p, _)| p.contains("Object reference sheet of Silver Key")).count(), 1);
        assert_eq!(seen.iter().filter(|(p, _)| p.contains("Character reference sheet of Mira")).count(), 1);
        assert_eq!(seen.iter().filter(|(p, _)| p.contains("Character reference sheet of Hana")).count(), 1);
        // the object profile was asked once, with the object profile prompt and the glossary line
        let asked = text.seen.lock().unwrap().clone();
        assert_eq!(asked.len(), 1, "{asked:?}");
        assert!(asked[0].starts_with("Describe how Silver Key looks, for an illustrator. It is an object, not a person.\n"), "{}", asked[0]);
        assert!(asked[0].contains("Silver Key: a key made of silver, long and thin"), "{}", asked[0]);
        // the object's sheet request has the glossary description and its object profile
        let key_request = seen.iter().find(|(p, _)| p.contains("Object reference sheet")).unwrap();
        assert!(key_request.0.contains("Silver Key: a key made of silver, long and thin"), "{}", key_request.0);
        assert!(key_request.0.contains("\nAppearance: Shape: long and thin; Materials: silver"), "{}", key_request.0);
        assert!(server.peak.load(std::sync::atomic::Ordering::SeqCst) >= 2, "the entries are made together");
        // each has exactly one drawn sheet (Mira's profile plans several: only the first is made), saved in the refs
        for name in ["Mira", "Hana", "Silver Key"] {
            let (user, drawn) = ctx.refs.character_images(name);
            assert!(user.is_empty() && drawn.len() == 1, "{name}: {drawn:?}");
            assert!(!lacks_reference_picture(&ctx.refs, name));
        }
        let saved = References::load(out);
        assert_eq!(saved.character_images("Silver Key").1.len(), 1);
        // the object has its object profile, and is not marked
        assert!(saved.profile_text("Silver Key").contains("long and thin") && !saved.is_not_visible("Silver Key"));
        // both pictures now pick the key's sheet
        for attach in &lists {
            let picked = select_references(&ctx.refs, attach, 5, Some(2));
            assert_eq!(picked.len(), 2);
            assert!(picked.iter().any(|(n, _)| n.as_deref() == Some("Silver Key")));
        }
        // asked again (the next chapter): nothing is made twice
        let again = ctx.auto_expand(&pictures, 5).await.unwrap();
        assert_eq!(again, lists);
        assert_eq!(server.seen.lock().unwrap().len(), 3);
        assert_eq!(text.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn an_object_type_that_is_not_selected_gets_no_sheet_and_no_profile() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(100))).await;
        let text = fake_text(vec!["unspecified"]).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        // the default, Characters: two pictures at once make Mira and Hana, never the key
        let mut ctx = expand_ctx(&env, out, route, text_config(&text));
        let (pictures, _) = two_pictures();
        let lists = ctx.auto_expand(&pictures, 5).await.unwrap();
        assert_eq!(lists, vec![vec!["Mira"], vec!["Hana"]]);
        let seen = server.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert!(seen.iter().all(|(p, _)| p.contains("Character reference sheet")));
        assert!(text.seen.lock().unwrap().is_empty());
        assert!(lacks_reference_picture(&ctx.refs, "Silver Key") && ctx.refs.profile_text("Silver Key").is_empty());
    }

    #[tokio::test]
    async fn an_object_profile_of_just_unspecified_is_a_not_a_visible_thing_and_asked_again_by_the_card() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(50))).await;
        // the first reply is the bare word in quotes with a full stop; the card asks again and gets a real profile
        let text = fake_text(vec!["\"Unspecified.\"", "{\"appearance\": {\"shape\": \"long and thin\", \"size\": \"unspecified\", \"materials\": \"silver\", \"colours\": \"\", \"details\": \"\"}, \"comment\": \"\"}"]).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut cfg = text_config(&text);
        cfg["interactive_images_auto_expand_mode"] = json!("all");
        let mut ctx = expand_ctx(&env, out, route, cfg);
        let pictures = vec![(vec!["Mira".to_string()], "Mira holds the silver key.")];
        let lists = ctx.auto_expand(&pictures, 5).await.unwrap();
        // the key is still attached (nothing of it to show), but it got no profile and no sheet, and is marked
        assert_eq!(lists, vec![vec!["Mira", "Silver Key"]]);
        assert_eq!(text.seen.lock().unwrap().len(), 1);
        let drawn = server.seen.lock().unwrap().clone();
        assert_eq!(drawn.len(), 1, "only Mira's sheet: {:?}", drawn.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>());
        assert!(ctx.refs.is_not_visible("Silver Key") && ctx.refs.profile_text("Silver Key").is_empty());
        assert!(lacks_reference_picture(&ctx.refs, "Silver Key"));
        // persisted with the other per-entry keys
        let saved = References::load(out);
        assert!(saved.is_not_visible("silver  key") && saved.to_json()[NOT_VISIBLE_KEY] == json!(["Silver Key"]));
        // never made again: the plan leaves it out; a run that names no entries never asks it again
        let (_, missing) = auto_expand_plan(&ctx.entries, &ctx.refs, &["Mira".to_string()], "Mira holds the silver key.", &ctx.s, 5);
        assert!(!missing.iter().any(|(n, _)| n == "Silver Key"));
        let run = RefOptions { names: None, regenerate: false, profile: true, art: true, expand: false };
        ctx.refs.picked = Some(vec!["Silver Key".to_string()]);
        ctx.refs.save(out).unwrap();
        // the number in Build pending's question
        let mut settings = Map::new();
        assert_eq!(missing_reference_count(&ctx.entries, &settings, out), 0, "never asked again");
        let mut asked_again = References::load(out);
        asked_again.set_not_visible("Silver Key", false);
        let other = tempfile::tempdir().unwrap();
        asked_again.save(other.path()).unwrap();
        assert_eq!(missing_reference_count(&ctx.entries, &settings, other.path()), 1);
        settings.insert("interactive_images_reference_auto".into(), json!(false));
        assert_eq!(missing_reference_count(&ctx.entries, &settings, other.path()), 0);
        let chapters = ctx.chapters.clone();
        ctx.build_references_with(&chapters, &run).await.unwrap();
        assert_eq!((text.seen.lock().unwrap().len(), server.seen.lock().unwrap().len()), (1, 1));
        // its card's own Generate profile asks anyway; a real profile clears the mark
        let card = RefOptions { names: Some(vec!["Silver Key".to_string()]), regenerate: true, profile: true, art: false, expand: false };
        let outcome = ctx.build_references_with(&chapters, &card).await.unwrap();
        assert_eq!(text.seen.lock().unwrap().len(), 2);
        assert_eq!(outcome.profiles, vec!["Silver Key"]);
        assert!(!ctx.refs.is_not_visible("Silver Key") && ctx.refs.profile_text("Silver Key").contains("long and thin"));
        assert!(References::load(out).not_visible.is_empty());
        // asked again after the mark is cleared by hand (Ask again): marked once more by the bare word
        ctx.refs.profiles.clear();
        ctx.refs.set_not_visible("Silver Key", true);
        assert!(ctx.refs.set_not_visible("silver key", false));
        assert!(ctx.refs.not_visible.is_empty());
    }

    #[test]
    fn unspecified_is_found_only_as_the_bare_word() {
        for reply in ["unspecified", "Unspecified", " UNSPECIFIED. ", "\"unspecified\"", "'Unspecified.'", "`unspecified`", "\u{201c}unspecified.\u{201d}", "unspecified.\n"] {
            assert!(object_profile_unspecified(reply), "{reply:?}");
        }
        for reply in [
            "",
            "unspecified shape",
            "It is unspecified.",
            "{\"appearance\": {\"shape\": \"unspecified\"}, \"comment\": \"\"}",
            "```json\n{\"appearance\": {\"shape\": \"unspecified\", \"size\": \"unspecified\"}, \"comment\": \"\"}\n```",
            "unspecified, unspecified",
        ] {
            assert!(!object_profile_unspecified(reply), "{reply:?}");
        }
    }

    #[test]
    fn the_not_a_visible_thing_mark_is_stored_listed_and_cleared() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        assert_eq!((NOT_VISIBLE_LABEL, NOT_VISIBLE_CLEAR_LABEL), ("Not a visible thing", "Ask again"));
        let mut refs = References::default();
        assert!(refs.set_not_visible("  Silver   Key ", true) && !refs.set_not_visible("silver key", true));
        assert!(!refs.set_not_visible("", true) && !refs.set_not_visible("Nobody", false));
        refs.set_not_visible("Old Mill", true);
        refs.extra.insert("future_key".into(), json!(1));
        refs.save(out).unwrap();
        let loaded = References::load(out);
        assert_eq!(loaded.not_visible, vec!["Silver Key", "Old Mill"]);
        assert!(loaded.is_not_visible("SILVER KEY") && !loaded.is_not_visible("Mira"));
        assert_eq!(loaded.extra.get("future_key"), Some(&json!(1)));
        // a file written by PySide6 (a list of names, odd items dropped)
        let text = r#"{"version": 1, "characters": {}, "style": [], "profiles": {}, "generated": [], "not_visible": ["Lantern", " ", 3, "Lantern"]}"#;
        std::fs::write(references_path(out), text).unwrap();
        assert_eq!(References::load(out).not_visible, vec!["Lantern"]);
        // Remove character clears the mark too; clearing the last one drops the key
        let mut refs = References::load(out);
        assert!(refs.remove_character(out, "lantern"));
        assert!(refs.not_visible.is_empty() && refs.to_json().get(NOT_VISIBLE_KEY).is_none());
    }

    #[test]
    fn gallery_picture_is_the_most_recent_one_that_names_the_object() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let folder = interactive_dir(out);
        std::fs::create_dir_all(&folder).unwrap();
        for f in ["a_1.png", "b_1.png", "b_2.png", "c_1.webp", "d_1.gif", "e_1.png", "gone.png"] {
            if f != "gone.png" {
                std::fs::write(folder.join(f), b"x").unwrap();
            }
        }
        let record = |file: &str, prompt: &str, status: &str| json!({"file": file, "prompt": prompt, "status": status});
        let progress = json!({"chapters": {
            "1": {"chapter": 1, "images": [record("a_1.png", "Mira lifts the Silver Key", "completed")]},
            "3": {"chapter": 3, "images": [
                record("b_1.png", "the silver key on a table", "completed"),
                record("b_2.png", "a quiet room", "completed")]},
            "7": {"chapter": 7, "images": [
                record("c_1.webp", "Silver Key, close up", "completed"),
                record("d_1.gif", "silver key animated", "completed"),
                record("gone.png", "silver key missing file", "completed"),
                record("e_1.png", "silver keys (a plural is another word)", "completed")]},
            "9": {"chapter": 9, "images": [record("e_1.png", "the silver key", "failed")]},
        }});
        let pick = |name: &str, exclude: &[&str]| {
            let exclude: Vec<String> = exclude.iter().map(|s| s.to_string()).collect();
            gallery_picture(out, &progress, name, &exclude)
        };
        // the highest chapter position wins (a gif, a missing file, a failed record and a longer word do not count)
        assert_eq!(pick("Silver Key", &[]).as_deref(), Some("c_1.webp"));
        // the picture being drawn is left out: the next most recent one
        assert_eq!(pick("silver key", &["c_1.png", "c_1.webp"]).as_deref(), Some("b_1.png"));
        assert_eq!(pick("silver key", &["C_1.WEBP", "b_1.png"]).as_deref(), Some("a_1.png"));
        assert_eq!(pick("Silver Key", &["c_1.webp", "b_1.png", "a_1.png"]), None);
        // a later chapter (after the picture being drawn) counts too; no picture names it: None
        assert_eq!(pick("Old Mill", &[]), None);
        assert_eq!(pick("", &[]), None);
        // in one chapter the higher picture number wins
        let two = json!({"chapters": {"4": {"chapter": 4, "images": [
            record("b_1.png", "the lantern glows", "completed"), record("b_2.png", "a lantern again", "completed")]}}});
        assert_eq!(gallery_picture(out, &two, "Lantern", &[]).as_deref(), Some("b_2.png"));
    }

    #[test]
    fn gallery_objects_need_a_scene_character_and_have_no_picture_of_their_own() {
        let entries = expand_entries();
        let s = Settings::default();
        let scene = vec!["Mira".to_string()];
        let prompt = "Mira holds the silver key near the Old Mill.";
        let names = |refs: &References, scene: &[String], s: &Settings, attach: &[String]| {
            gallery_object_names(&entries, refs, scene, prompt, s, attach)
        };
        let refs = References::default();
        assert_eq!(names(&refs, &scene, &s, &["Mira".into()]), vec!["Silver Key", "Old Mill"]);
        // an object counts only next to a character
        assert!(names(&refs, &[], &s, &[]).is_empty());
        // Auto Expand off: no gallery picture either
        let off = settings(json!({"interactive_images_auto_expand": false}));
        assert!(names(&refs, &scene, &off, &[]).is_empty());
        // your own image or a sheet wins: it is attached, never a gallery picture
        let mut own = References::default();
        own.characters.push(("Silver Key".into(), vec!["references/key.png".into()]));
        assert_eq!(names(&own, &scene, &s, &["Mira".into(), "Silver Key".into()]), vec!["Old Mill"]);
        assert_eq!(names(&own, &scene, &s, &["Mira".into()]), vec!["Old Mill"]);
        // a selected object type gets its own sheet, not a gallery picture
        let custom = settings(json!({"interactive_images_auto_expand_mode": "custom", "interactive_images_auto_expand_custom_types": ["item"]}));
        assert_eq!(names(&refs, &scene, &custom, &[]), vec!["Old Mill"]);
        assert!(names(&refs, &scene, &all_types(), &[]).is_empty());
        // "Not a visible thing": no gallery picture
        let mut marked = References::default();
        marked.set_not_visible("old mill", true);
        assert_eq!(names(&marked, &scene, &s, &[]), vec!["Silver Key"]);
        // a character is no object
        assert!(gallery_object_names(&entries, &refs, &scene, "Mira and Hana", &s, &[]).is_empty());
    }

    #[test]
    fn gallery_pictures_take_the_slots_after_the_characters_before_the_art_style() {
        let mut refs = References::default();
        refs.characters.push(("Mira".into(), vec!["references/mira_1.png".into(), "references/mira_2.png".into()]));
        refs.style = vec!["references/style_1.png".into()];
        let extra = vec![("Silver Key".to_string(), "Glossarion_ch003_1.png".to_string())];
        let scene = vec!["Mira".to_string()];
        let picked = select_references_with(&refs, &scene, 5, None, &extra);
        let files: Vec<&str> = picked.iter().map(|(_, f)| f.as_str()).collect();
        assert_eq!(files, vec!["references/mira_1.png", "references/mira_2.png", "Glossarion_ch003_1.png"]);
        assert_eq!(picked[2].0.as_deref(), Some("Silver Key"));
        // an object's picture is no character: the art style stays, after it
        let tomas = vec!["Tomas".to_string()];
        let picked = select_references_with(&refs, &tomas, 5, None, &extra);
        assert_eq!(
            picked,
            vec![
                (Some("Silver Key".to_string()), "Glossarion_ch003_1.png".to_string()),
                (None, "references/style_1.png".to_string())
            ]
        );
        assert_eq!(select_references_with(&refs, &tomas, 1, None, &extra), picked[..1]);
        // no slot left: the gallery picture is dropped, never a character's
        assert_eq!(select_references_with(&refs, &scene, 2, None, &extra).len(), 2);
        assert_eq!(select_references(&refs, &scene, 5, None).len(), 2);
    }

    #[test]
    fn a_picture_drawn_again_or_fixed_gets_the_art_style_only_without_a_character_picture() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = interactive_dir(tmp.path());
        std::fs::create_dir_all(folder.join(REFERENCES_SUBFOLDER)).unwrap();
        let (mira, style, key) = ("references/mira_1.png", "references/style_1.png", "Glossarion_ch003_1.png");
        for rel in [mira, style, key] {
            std::fs::write(folder.join(rel), b"x").unwrap();
        }
        let mut refs = References::default();
        refs.characters.push(("Mira".into(), vec![mira.into()]));
        refs.style = vec![style.into()];
        refs.save(tmp.path()).unwrap();
        let mira_picked = (Some("Mira".to_string()), mira.to_string());
        let (style_picked, key_unnamed) = ((None, style.to_string()), (None, key.to_string()));
        let key_picked = (Some("Silver Key".to_string()), key.to_string());
        // an art-style image the book no longer lists stays out too; the object keeps its name
        let gone = "references/old_style.png";
        std::fs::write(folder.join(gone), b"x").unwrap();
        let named = json!({"refs": [mira, key, style, gone], "ref_names": {mira: "Mira", key: "Silver Key"}});
        assert_eq!(fix_references(tmp.path(), &named, 5), vec![mira_picked.clone(), key_picked.clone()]);
        // a record from before the rule holds both: the art style stays out, wherever it is listed
        let old = json!({"refs": [style, mira, key]});
        assert_eq!(fix_references(tmp.path(), &old, 5), vec![mira_picked.clone()]);
        assert_eq!(fix_references(tmp.path(), &old, 1), vec![mira_picked]);
        // an object's gallery picture is no character
        let object = json!({"refs": [key, style], "ref_names": {key: "Silver Key"}});
        assert_eq!(fix_references(tmp.path(), &object, 5), vec![key_picked, style_picked.clone()]);
        // the character's picture is gone: the art style is sent again
        std::fs::remove_file(folder.join(mira)).unwrap();
        assert_eq!(fix_references(tmp.path(), &old, 5), vec![style_picked, key_unnamed]);
    }

    #[tokio::test]
    async fn the_gallery_attaches_the_most_recent_picture_of_an_object_without_a_sheet() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let folder = interactive_dir(out);
        std::fs::create_dir_all(&folder).unwrap();
        for f in ["Glossarion_ch002_1.png", "Glossarion_ch005_1.png", "Glossarion_ch005_2.png"] {
            std::fs::write(folder.join(f), b"x").unwrap();
        }
        let server = fake_images(Some(std::time::Duration::from_millis(10))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut ctx = expand_ctx(&env, out, route, json!({}));
        let record = |file: &str, prompt: &str| json!({"file": file, "prompt": prompt, "status": "completed"});
        ctx.progress = json!({"chapters": {
            "2": {"chapter": 2, "images": [record("Glossarion_ch002_1.png", "the silver key")]},
            "5": {"chapter": 5, "images": [record("Glossarion_ch005_1.png", "Mira and the Silver Key"), record("Glossarion_ch005_2.png", "Silver Key on a shelf")]},
        }});
        let scene = vec!["Mira".to_string()];
        let attach = vec!["Mira".to_string()];
        let found = ctx.gallery(&scene, "Mira holds the silver key.", &attach, &[], "ch 9 image 1: ");
        assert_eq!(found, vec![("Silver Key".to_string(), "Glossarion_ch005_2.png".to_string())]);
        // the picture being drawn is left out: the other picture of that chapter
        let found = ctx.gallery(&scene, "Mira holds the silver key.", &attach, &["Glossarion_ch005_2.png".to_string()], "");
        assert_eq!(found[0].1, "Glossarion_ch005_1.png");
        // no gallery picture names it: only the glossary text
        assert!(ctx.gallery(&scene, "Mira stands by the old mill.", &attach, &[], "").is_empty());
        // your own image of the object wins over a gallery picture
        ctx.refs.characters.push(("Silver Key".into(), vec!["references/key.png".into()]));
        assert!(ctx.gallery(&scene, "Mira holds the silver key.", &["Mira".into(), "Silver Key".into()], &[], "").is_empty());
    }

    #[test]
    fn the_first_pass_object_sheet_default_migrates_and_an_edited_one_stays() {
        let key = "interactive_images_object_reference_prompt";
        let old = json!({ key: OLD_OBJECT_REFERENCE_PROMPT });
        let cfg = old.as_object().unwrap();
        // read as the new default at once, written back by the stored migration
        assert_eq!(Settings::from_map(cfg).object_reference_prompt, DEFAULT_OBJECT_REFERENCE_PROMPT);
        let updates = stored_prompt_migration(cfg);
        assert_eq!(updates[key], DEFAULT_OBJECT_REFERENCE_PROMPT);
        let mut after = cfg.clone();
        after.extend(updates);
        assert!(stored_prompt_migration(&after).get(key).is_none());
        assert_eq!(upgrade_prompt(key, OLD_OBJECT_REFERENCE_PROMPT.to_string()), DEFAULT_OBJECT_REFERENCE_PROMPT);
        // an edited text is never touched, and the object profile prompt is new: its default on first load
        let edited = json!({ key: format!("{OLD_OBJECT_REFERENCE_PROMPT}\nMine.") });
        assert!(stored_prompt_migration(edited.as_object().unwrap()).get(key).is_none());
        assert_eq!(
            Settings::from_map(edited.as_object().unwrap()).object_reference_prompt,
            format!("{OLD_OBJECT_REFERENCE_PROMPT}\nMine.")
        );
        let old_config = json!({"interactive_images_profile_prompt": DEFAULT_PROFILE_PROMPT, "interactive_images_auto_expand_mode": "all"});
        let s = Settings::from_map(old_config.as_object().unwrap());
        assert_eq!(s.object_profile_prompt, DEFAULT_OBJECT_PROFILE_PROMPT);
        assert_eq!(s.auto_expand_mode, "all");
        let mine = settings(json!({"interactive_images_object_profile_prompt": "Look at {character_name}: {passages}"}));
        assert_eq!(object_profile_request_text(&mine, "Lantern", "", &["a".into(), "b".into()]), "Look at Lantern: a\nb");
    }

    #[test]
    fn the_object_profile_request_fills_its_placeholders_and_drops_an_empty_glossary_line() {
        let s = Settings::default();
        let text = object_profile_request_text(&s, "Silver Key", "Silver Key: a key", &["The silver key shone.".into(), "She took the key.".into()]);
        assert!(text.starts_with("Describe how Silver Key looks, for an illustrator. It is an object, not a person.\nSilver Key: a key\n"));
        assert!(text.contains("\nSilver Key: a key\nPassages from the novel that mention Silver Key:\nThe silver key shone.\nShe took the key.\nReply with only this JSON object"));
        // the not-visible line goes verbatim, its JSON braces kept as written (only known {names} are filled)
        assert!(text.contains(
            "\nIf Silver Key is not something that can be seen, such as a surname, title, concept, skill or term, reply instead with only {\"type\": \"Other\", \"comment\": \"\"}, the comment filled in.\n"
        ));
        assert!(text.contains("\n{\"type\": \"Object\", \"appearance\": {\"shape\": \"\", \"size\": \"\", \"materials\": \"\", \"colours\": \"\", \"details\": \"\"}, \"comment\": \"\"}\n"));
        let bare = object_profile_request_text(&s, "Silver Key", "", &[]);
        assert!(!bare.contains("Silver Key: a key") && bare.contains("not a person.\nPassages from the novel"));
    }

    #[tokio::test]
    async fn a_failed_entry_fails_once_and_the_pictures_go_on_without_it() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        // nothing listens here: every image request fails at once
        let route = ImageRoute::OpenAiChat { base: "http://127.0.0.1:1".into(), api_key: String::new(), model: "fake-image".into() };
        let mut ctx = expand_ctx(&env, out, route, json!({}));
        let (pictures, _) = two_pictures();
        let lists = ctx.auto_expand(&pictures, 5).await.unwrap();
        assert_eq!(lists, vec![vec!["Mira"], vec!["Hana"]]);
        for name in ["Mira", "Hana"] {
            assert!(lacks_reference_picture(&ctx.refs, name));
        }
        // the failure is in the log once per entry, and a second ask makes no request
        assert_eq!(ctx.expanded.len(), 2);
        let before = ctx.expanded.clone();
        let again = ctx.auto_expand(&pictures, 5).await.unwrap();
        assert_eq!(again, lists);
        assert_eq!(ctx.expanded, before);
        // the pictures are drawn with what they have: no references
        assert!(select_references(&ctx.refs, &lists[0], 5, Some(2)).is_empty());
    }

    #[tokio::test]
    async fn stop_ends_the_expansion_while_the_sheets_are_being_made() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let server = fake_images(None).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut ctx = expand_ctx(&env, out, route, json!({}));
        let stopper = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            stopper.cancel();
        });
        let (pictures, _) = two_pictures();
        let result = tokio::time::timeout(std::time::Duration::from_secs(20), ctx.auto_expand(&pictures, 5))
            .await
            .expect("Stop ends the wait");
        assert!(result.is_err() && ctx.stopped());
        assert!(!server.seen.lock().unwrap().is_empty());
        assert!(lacks_reference_picture(&ctx.refs, "Silver Key"));
    }

    #[tokio::test]
    async fn the_type_filter_leaves_other_entries_unmade() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(10))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let text = fake_text(vec!["{\"appearance\": {\"shape\": \"long and thin\", \"size\": \"unspecified\", \"materials\": \"silver\", \"colours\": \"\", \"details\": \"\"}, \"comment\": \"\"}"]).await;
        let mut cfg = text_config(&text);
        cfg["interactive_images_auto_expand_mode"] = json!("custom");
        cfg["interactive_images_auto_expand_custom_types"] = json!(["place"]);
        let mut ctx = expand_ctx(&env, out, route, cfg);
        let pictures = vec![(vec!["Mira".to_string()], "Mira holds the silver key in the old mill.")];
        let lists = ctx.auto_expand(&pictures, 5).await.unwrap();
        // the scene's own characters are always attached; only the Place is of a selected type, so only it is made
        assert_eq!(lists, vec![vec!["Mira", "Old Mill"]]);
        let seen = server.seen.lock().unwrap().clone();
        assert!(seen.is_empty() || seen.iter().all(|(p, _)| p.contains("Old Mill")), "{:?}", seen);
        // the Place got its object profile, then its object sheet; the key got neither (its type is not selected)
        let asked = text.seen.lock().unwrap().clone();
        assert_eq!(asked.len(), 1);
        assert!(asked[0].contains("Describe how Old Mill looks"), "{}", asked[0]);
        assert_eq!(seen.len(), 1);
        assert!(lacks_reference_picture(&ctx.refs, "Silver Key") && ctx.refs.profile_text("Silver Key").is_empty());
    }

    #[tokio::test]
    async fn generate_art_of_several_entries_runs_them_in_parallel_and_saves_each() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(200))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut ctx = expand_ctx(&env, out, route, json!({"interactive_images_reference_sheets": 1}));
        // Mira already has a drawn sheet: Generate art draws it again (the old picture goes to the art history)
        let plan = sheet_plan(&outfits_profile(), Some(1));
        let old = ctx.refs.add_generated_image(out, "Mira", b"\x89PNG-old", "png").unwrap();
        ctx.refs.record_sheet(&old, &plan[0], 0);
        ctx.refs.save(out).unwrap();
        let names = vec!["Mira".to_string(), "Hana".to_string(), "Silver Key".to_string()];
        let options = RefOptions { names: Some(names.clone()), regenerate: true, profile: false, art: true, expand: false };
        let chapters = ctx.chapters.clone();
        ctx.build_references_with(&chapters, &options).await.unwrap();
        assert_eq!(server.seen.lock().unwrap().len(), 3, "one request per entry");
        assert!(server.peak.load(std::sync::atomic::Ordering::SeqCst) >= 3, "all three at once");
        let saved = ctx.refs.clone();
        for name in &names {
            assert_eq!(saved.character_images(name).1.len(), 1, "{name}");
        }
        assert_ne!(saved.character_images("Mira").1[0], old);
        // an object is drawn with the object prompt, and the art step is one undo step each
        assert!(server.seen.lock().unwrap().iter().any(|(p, _)| p.contains("Object reference sheet of Silver Key")));
        assert!(saved.art_undo_tooltip("Mira", None).contains("Regenerate art"));
        // the first art of an entry with none is its only version (no empty version before it), as in PySide6
        assert_eq!(saved.art_versions("Hana").len(), 1);
        assert_eq!(saved.art_versions("Hana")[0].label, "First art");
    }

    #[tokio::test]
    async fn regenerate_art_with_several_versions_draws_them_within_the_batch_size_and_files_each() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(200))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut ctx = expand_ctx(&env, out, route.clone(), json!({"interactive_images_reference_sheets": 1}));
        let plan = sheet_plan(&outfits_profile(), Some(1));
        let old = ctx.refs.add_generated_image(out, "Mira", b"\x89PNG-old", "png").unwrap();
        ctx.refs.record_sheet(&old, &plan[0], 0);
        ctx.refs.save(out).unwrap();
        let s = ctx.s.clone();
        let models = (ctx.text_model.clone(), ctx.image_model.clone(), Some(route));
        let (run, filed) = draw_art_versions(&env, &s, &mut ctx, &["Mira".to_string()], 3, models).await;
        run.unwrap();
        assert_eq!(filed, 3);
        assert_eq!(server.peak.load(std::sync::atomic::Ordering::SeqCst), 3, "Batch Size 5 (default): all three versions at once");
        // the card keeps its art (v1, current); the three new versions follow, each with its own new picture
        let saved = References::load(out);
        assert_eq!(saved.character_images("Mira").1, vec![old.clone()]);
        let versions = saved.art_versions("Mira");
        assert_eq!(versions.len(), 4);
        assert!(versions[0].current);
        // (filed as each finishes: any order)
        let mut labels: Vec<&str> = versions[1..].iter().map(|v| v.label.as_str()).collect();
        labels.sort();
        assert_eq!(labels, vec!["Regenerate art (1 of 3)", "Regenerate art (2 of 3)", "Regenerate art (3 of 3)"]);
        let mut files: Vec<String> = versions[1..].iter().flat_map(|v| v.state.generated.clone()).collect();
        files.sort();
        files.dedup();
        assert_eq!(files.len(), 3, "every version its own picture");
        for f in &files {
            assert!(crate::interactive_images_art::version_picture_path(out, "Mira", f).is_file(), "{f}");
        }
        // picking one makes it the card's art; the others stay
        let mut refs = saved;
        assert!(refs.switch_art_version(out, "Mira", 2));
        assert_eq!(refs.art_versions("Mira").len(), 4);
        assert_ne!(refs.character_images("Mira").1, vec![old]);
    }

    /// `n` versions of Mira's art (one sheet each) drawn with the given config; (filed, the fake server).
    async fn draw_mira_versions(n: usize, server_delay_ms: u64, settings: Value) -> (usize, FakeImages) {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(server_delay_ms))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut cfg = json!({"interactive_images_reference_sheets": 1});
        for (k, v) in settings.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        let mut ctx = expand_ctx(&env, out, route.clone(), cfg);
        let plan = sheet_plan(&outfits_profile(), Some(1));
        let old = ctx.refs.add_generated_image(out, "Mira", b"\x89PNG-old", "png").unwrap();
        ctx.refs.record_sheet(&old, &plan[0], 0);
        ctx.refs.save(out).unwrap();
        let s = ctx.s.clone();
        let models = (ctx.text_model.clone(), ctx.image_model.clone(), Some(route));
        let (run, filed) = draw_art_versions(&env, &s, &mut ctx, &["Mira".to_string()], n, models).await;
        run.unwrap();
        let log: Vec<String> = st.bus.replay_since(0).iter().map(|f| format!("{:?}", f)).filter(|l| l.contains("warn") || l.contains("error")).collect();
        assert_eq!(filed, n, "every version drawn: {log:#?}");
        assert_eq!(References::load(out).art_versions("Mira").len(), filed + 1);
        (filed, server)
    }

    #[tokio::test]
    async fn versions_are_drawn_one_after_another_with_batch_translation_off() {
        let (filed, server) = draw_mira_versions(3, 100, json!({"batch_translation": false, "batch_size": 5})).await;
        assert_eq!(filed, 3);
        assert_eq!(server.seen.lock().unwrap().len(), 3);
        assert_eq!(server.peak.load(std::sync::atomic::Ordering::SeqCst), 1, "Batch Translation off: one version at a time");
    }

    #[tokio::test]
    async fn versions_beyond_the_batch_size_wait_their_turn() {
        let (filed, server) = draw_mira_versions(5, 200, json!({"batch_translation": true, "batch_size": 3})).await;
        assert_eq!(filed, 5, "the queued versions are drawn too");
        assert_eq!(server.seen.lock().unwrap().len(), 5);
        assert_eq!(server.peak.load(std::sync::atomic::Ordering::SeqCst), 3, "never more than Batch Size (3) at once");
    }

    #[tokio::test]
    async fn version_requests_keep_the_api_call_delay() {
        // Batch Size 3: the three versions may go at once, but each request waits its turn in the API call
        // delay queue (0.3 s), as every other API call does
        let (filed, server) = draw_mira_versions(3, 50, json!({"batch_translation": true, "batch_size": 3, "delay": 0.3})).await;
        assert_eq!(filed, 3);
        let mut starts = server.starts.lock().unwrap().clone();
        starts.sort();
        assert_eq!(starts.len(), 3);
        for pair in starts.windows(2) {
            let gap = pair[1].duration_since(pair[0]);
            assert!(gap >= std::time::Duration::from_millis(200), "requests {gap:?} apart; the delay is 0.3 s (less some send jitter)");
        }
    }

    /// A book with one chapter picture (`ch1_img1.png`, "old") and its record, and a context drawing with the fake server.
    fn chapter_picture_book(out: &Path) -> &'static str {
        let name = "ch1_img1.png";
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        std::fs::write(interactive_dir(out).join(name), b"\x89PNG-old").unwrap();
        write_json_atomic(
            &progress_path(out),
            &json!({"chapters": {"ch1": {"chapter": 1, "status": "completed", "images": [{
                "file": name, "status": "completed", "prompt": "Mira holds the silver key.", "scene": ["Mira"],
                "characters": ["Mira"], "refs": [], "aspect_ratio": "3:4"}]}}}),
        )
        .unwrap();
        name
    }

    fn picture_record(out: &Path, name: &str) -> Value {
        image_record(out, name).1
    }

    #[tokio::test]
    async fn regenerate_image_keeps_the_old_picture_as_a_version_and_appends_each_new_one() {
        use crate::interactive_images_art as art;
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let name = chapter_picture_book(out);
        let server = fake_images(Some(std::time::Duration::from_millis(20))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut ctx = expand_ctx(&env, out, route, json!({}));
        let folder = interactive_dir(out);
        // first time: the old picture becomes v1 ("First picture"), the new one v2 and the chapter's picture
        let r = redraw_chapter_picture(&mut ctx, name, "test", |_, _, _| {}).await.unwrap();
        assert_eq!(r.images, 1);
        let seen = server.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        assert!(seen[0].0.contains("Mira holds the silver key."), "drawn from the record's own prompt: {}", seen[0].0);
        let record = picture_record(out, name);
        let versions = record["versions"].as_array().unwrap().clone();
        assert_eq!(versions.len(), 2);
        assert_eq!(versions[0]["file"], "picture_versions/ch1_img1_v1.png");
        assert_eq!(versions[0]["made"], art::PICTURE_MADE_FIRST);
        assert_eq!(versions[1]["file"], "picture_versions/ch1_img1_v2.png");
        assert_eq!(versions[1]["made"], art::PICTURE_MADE_REGENERATE);
        assert!(!versions[1]["made_time"].as_str().unwrap().is_empty());
        assert_eq!(record["version"], 1);
        assert_eq!(std::fs::read(folder.join("picture_versions/ch1_img1_v1.png")).unwrap(), b"\x89PNG-old");
        assert_eq!(std::fs::read(folder.join("picture_versions/ch1_img1_v2.png")).unwrap(), b"\x89PNG-0");
        assert_eq!(std::fs::read(folder.join(name)).unwrap(), b"\x89PNG-0");
        // again: appended as v3, nothing removed
        redraw_chapter_picture(&mut ctx, name, "test", |_, _, _| {}).await.unwrap();
        let record = picture_record(out, name);
        assert_eq!(record["versions"].as_array().unwrap().len(), 3);
        assert_eq!(record["versions"][2]["file"], "picture_versions/ch1_img1_v3.png");
        assert_eq!(record["version"], 2);
        assert_eq!(std::fs::read(folder.join(name)).unwrap(), b"\x89PNG-1");
        let item = art::gallery_images(out).into_iter().find(|i| i.file == name).unwrap();
        assert_eq!((item.picture_version, item.versions), (2, 3));
        // switching: the version is copied over the chapter's picture
        art::switch_picture_version(out, name, 0).unwrap();
        assert_eq!(std::fs::read(folder.join(name)).unwrap(), b"\x89PNG-old");
        assert_eq!(art::picture_version_position(&picture_record(out, name)), (0, 3));
        assert!(art::switch_picture_version(out, name, 3).is_err());
        // Fix this image on a picture with versions: the current version's copy follows the fixed picture
        std::fs::write(folder.join(name), b"\x89PNG-fixed").unwrap();
        art::sync_current_picture_version(out, name).unwrap();
        assert_eq!(std::fs::read(folder.join("picture_versions/ch1_img1_v1.png")).unwrap(), b"\x89PNG-fixed");
        // deleting the picture removes every version file
        assert_eq!(art::delete_picture_versions(out, name), 3);
        assert!(std::fs::read_dir(folder.join(art::PICTURE_VERSIONS_FOLDER)).unwrap().next().is_none());
    }

    #[tokio::test]
    async fn stop_leaves_the_picture_unchanged_and_a_gif_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let name = chapter_picture_book(out);
        let server = fake_images(Some(std::time::Duration::from_millis(400))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut ctx = expand_ctx(&env, out, route, json!({}));
        let gif = redraw_chapter_picture(&mut ctx, "ch1_img2.gif", "test", |_, _, _| {}).await.unwrap_err();
        assert_eq!(gif.to_string(), crate::interactive_images_art::REGENERATE_IMAGE_GIF);
        let stopper = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            stopper.cancel();
        });
        let r = redraw_chapter_picture(&mut ctx, name, "test", |_, _, _| {}).await.unwrap();
        assert!(r.stopped);
        assert_eq!(server.seen.lock().unwrap().len(), 1, "the request had gone out");
        assert_eq!(std::fs::read(interactive_dir(out).join(name)).unwrap(), b"\x89PNG-old");
        assert!(picture_record(out, name).get("versions").is_none());
        assert!(!interactive_dir(out).join(crate::interactive_images_art::PICTURE_VERSIONS_FOLDER).exists());
    }

    #[tokio::test]
    async fn regenerate_image_requests_keep_the_api_call_delay() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let name = chapter_picture_book(out);
        let server = fake_images(Some(std::time::Duration::from_millis(20))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut ctx = expand_ctx(&env, out, route, json!({"delay": 0.3}));
        redraw_chapter_picture(&mut ctx, name, "test", |_, _, _| {}).await.unwrap();
        redraw_chapter_picture(&mut ctx, name, "test", |_, _, _| {}).await.unwrap();
        let starts = server.starts.lock().unwrap().clone();
        assert_eq!(starts.len(), 2);
        let gap = starts[1].duration_since(starts[0]);
        assert!(gap >= std::time::Duration::from_millis(200), "the second request went out {gap:?} after the first; the delay is 0.3 s");
    }

    #[tokio::test]
    async fn fix_this_image_keeps_the_api_call_delay_and_the_current_version_in_step() {
        use crate::interactive_images_art as art;
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let name = chapter_picture_book(out);
        let folder = interactive_dir(out);
        // a real picture (its size gives the ratio), with two versions; the current one is v2
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(30, 40).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let png = png.into_inner();
        std::fs::create_dir_all(folder.join(art::PICTURE_VERSIONS_FOLDER)).unwrap();
        for f in [name, "picture_versions/ch1_img1_v1.png", "picture_versions/ch1_img1_v2.png"] {
            std::fs::write(folder.join(f), &png).unwrap();
        }
        let mut progress: Value = serde_json::from_str(&std::fs::read_to_string(progress_path(out)).unwrap()).unwrap();
        progress["chapters"]["ch1"]["images"][0]["version"] = json!(1);
        progress["chapters"]["ch1"]["images"][0]["versions"] = json!([
            {"file": "picture_versions/ch1_img1_v1.png", "made": art::PICTURE_MADE_FIRST, "made_time": ""},
            {"file": "picture_versions/ch1_img1_v2.png", "made": art::PICTURE_MADE_REGENERATE, "made_time": ""}]);
        write_json_atomic(&progress_path(out), &progress).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(20))).await;
        let st = stores(out);
        st.config
            .patch(
                json!({"delay": 0.3, "interactive_images_image_model": "fake-image", "use_inpainter_keys": true,
                    "inpainter_keys": [{"provider": "openai", "model": "fake-image", "api_key": "k", "custom_endpoint": server.base}]})
                .as_object()
                .unwrap(),
            )
            .unwrap();
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let r = fix_picture(&env, name, "Fix the hands.", |_, _, _| {}).await.unwrap();
        assert_eq!(r.images, 1);
        assert_eq!(std::fs::read(folder.join("picture_versions/ch1_img1_v2.png")).unwrap(), b"\x89PNG-0");
        // (the fake model's answer is not a readable picture: a real one again for the second fix)
        std::fs::write(folder.join(name), &png).unwrap();
        fix_picture(&env, name, "Fix the eyes.", |_, _, _| {}).await.unwrap();
        let seen = server.seen.lock().unwrap().clone();
        assert_eq!(seen.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(), vec!["Fix the hands.", "Fix the eyes."]);
        assert_eq!(seen[0].1, vec![png.clone()], "the picture goes with the text");
        let starts = server.starts.lock().unwrap().clone();
        let gap = starts[1].duration_since(starts[0]);
        assert!(gap >= std::time::Duration::from_millis(200), "the second fix went out {gap:?} after the first; the delay is 0.3 s");
        // the fixed picture, and the current version's copy follows it; the other version is kept
        assert_eq!(std::fs::read(folder.join(name)).unwrap(), b"\x89PNG-1");
        assert_eq!(std::fs::read(folder.join("picture_versions/ch1_img1_v2.png")).unwrap(), b"\x89PNG-1");
        assert_eq!(std::fs::read(folder.join("picture_versions/ch1_img1_v1.png")).unwrap(), png);
        // an empty text or a GIF ends the job with the reason
        assert_eq!(fix_picture(&env, name, " ", |_, _, _| {}).await.unwrap_err().to_string(), "the fix text is empty");
        assert!(fix_picture(&env, "ch1_img2.gif", "x", |_, _, _| {}).await.is_err());
    }

    /// Fix selected / Regenerate selected: in parallel, one failed picture does not end the rest, the progress moves
    /// with every picture.
    #[tokio::test]
    async fn selected_pictures_are_redrawn_in_parallel_and_a_failed_one_is_named() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        chapter_picture_book(out);
        let folder = interactive_dir(out);
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(30, 40).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let names: Vec<String> = (1..=5).map(|i| format!("ch1_img{i}.png")).collect();
        let records: Vec<Value> = names
            .iter()
            .map(|n| json!({"file": n, "status": "completed", "prompt": "Mira waits.", "scene": ["Mira"], "refs": [], "aspect_ratio": "3:4"}))
            .collect();
        write_json_atomic(&progress_path(out), &json!({"chapters": {"ch1": {"chapter": 1, "status": "completed", "images": records}}})).unwrap();
        let reset = || {
            for n in &names[..4] {
                std::fs::write(folder.join(n), png.get_ref()).unwrap();
            }
        };
        reset(); // the fifth picture's file is missing
        let server = fake_images(Some(std::time::Duration::from_millis(120))).await;
        let st = stores(out);
        let patch = |v: Value| st.config.patch(v.as_object().unwrap()).unwrap();
        patch(json!({"delay": 0, "batch_translation": false, "interactive_images_image_model": "fake-image", "use_inpainter_keys": true,
            "inpainter_keys": [{"provider": "openai", "model": "fake-image", "api_key": "k", "custom_endpoint": server.base}]}));
        let cancel = CancellationToken::new();
        let soft = std::sync::atomic::AtomicBool::new(false);
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &soft,
            data_dir: out,
        };
        let mut steps = Vec::new();
        let r = redraw_pictures(&env, &names, None, |d, t, f| steps.push((d, t, f))).await.unwrap();
        assert_eq!((r.images, r.failed, r.stopped), (4, 1, false));
        assert!(r.redraw_failed.starts_with("4 of 5 pictures regenerated, 1 failed (ch1_img5.png: the picture file is missing"), "{}", r.redraw_failed);
        assert_eq!((steps.first(), steps.last(), steps.len()), (Some(&(0, 5, 0)), Some(&(5, 5, 1)), 6));
        assert!(server.peak.load(std::sync::atomic::Ordering::SeqCst) > 1, "Batch Translation off: still several at once");
        for n in &names[..4] {
            assert_eq!(picture_record(out, n)["versions"].as_array().unwrap().len(), 2, "every record keeps its versions");
        }
        // Fix selected: the one text for every picture, one at a time when the setting says so
        reset();
        patch(json!({"interactive_images_image_workers": 1}));
        server.peak.store(0, std::sync::atomic::Ordering::SeqCst);
        server.seen.lock().unwrap().clear();
        let twice = [names[0].clone(), names[1].clone(), names[0].clone()];
        let r = redraw_pictures(&env, &twice, Some("Fix the hands."), |_, _, _| {}).await.unwrap();
        assert_eq!((r.images, r.redraw_failed.as_str(), r.recompile), (2, "", false));
        assert_eq!(server.peak.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(server.seen.lock().unwrap().iter().all(|(text, images)| text == "Fix the hands." && images.len() == 1));
        // a compiled book is compiled again after the job; Stop leaves the pictures as they are
        std::fs::write(out.join("Book.epub"), "x").unwrap();
        reset();
        assert!(redraw_pictures(&env, &names[..1], Some("Fix."), |_, _, _| {}).await.unwrap().recompile);
        reset();
        // (a graceful stop: the picture under way, one at a time here, is finished and no other is started)
        let r = redraw_pictures(&env, &names[..3], Some("Fix."), |_, _, _| soft.store(true, std::sync::atomic::Ordering::SeqCst)).await.unwrap();
        assert!(r.stopped && !r.recompile && r.images == 0, "stopped before the first one");
        soft.store(false, std::sync::atomic::Ordering::SeqCst);
        let r = redraw_pictures(&env, &names[..3], Some("Fix."), |d, _, _| soft.store(d == 1, std::sync::atomic::Ordering::SeqCst)).await.unwrap();
        assert!(r.stopped && r.images == 1);
        reset();
        soft.store(false, std::sync::atomic::Ordering::SeqCst);
        cancel.cancel();
        let r = redraw_pictures(&env, &names[..2], Some("Fix."), |_, _, _| {}).await.unwrap();
        assert!(r.stopped && !r.recompile && r.images == 0);
        assert_eq!(&std::fs::read(folder.join(&names[0])).unwrap(), png.get_ref());
    }

    /// The settings of a card job whose text and image requests go to the fake servers.
    fn card_config(images: &FakeImages, text: &FakeText) -> Value {
        let mut cfg = text_config(text);
        for (k, v) in json!({"delay": 0, "interactive_images_reference_sheets": 1, "interactive_images_image_model": "fake-image",
            "use_inpainter_keys": true, "interactive_images_style_reference": "none",
            "inpainter_keys": [{"provider": "openai", "model": "fake-image", "api_key": "k", "custom_endpoint": images.base}]})
        .as_object()
        .unwrap()
        {
            cfg[k] = v.clone();
        }
        cfg
    }

    /// Regenerate profiles and art of the ticked cards: a finished card is saved (with its undo step) and told at once,
    /// Stop (forced or graceful) keeps it and starts no other.
    #[tokio::test]
    async fn a_stopped_card_job_keeps_the_finished_cards() {
        use std::sync::atomic::{AtomicBool, Ordering};
        for forced in [true, false] {
            let tmp = tempfile::tempdir().unwrap();
            let out = tmp.path();
            let server = fake_images(Some(std::time::Duration::from_millis(60))).await;
            let text = fake_text(vec!["{\"appearance\": {\"hair\": \"red\"}, \"outfits\": []}"]).await;
            let st = stores(out);
            let mut cfg = card_config(&server, &text);
            cfg["batch_translation"] = json!(false);   // one request at a time
            st.config.patch(cfg.as_object().unwrap()).unwrap();
            let mut refs = References::default();
            let old = refs.add_generated_image(out, "Mira", b"\x89PNG-old", "png").unwrap();
            refs.set_profile_from("Hana", "My own text.", "edited");
            refs.save(out).unwrap();
            let (cancel, soft) = (CancellationToken::new(), AtomicBool::new(false));
            let env = RunEnv {
                config: &st.config,
                providers: &st.providers,
                bus: &st.bus,
                glossary: &st.glossary,
                progress: &st.progress,
                book: &st.book,
                job_id: "job",
                cancel: &cancel,
                soft_stop: &soft,
                data_dir: out,
            };
            let names: Vec<String> = ["Mira", "Hana", "Tomas"].map(String::from).to_vec();
            let steps = Mutex::new(Vec::new());
            let stop = |done: usize, total: usize, failed: usize| {
                steps.lock().unwrap().push((done, total, failed));
                if done == 1 {
                    // what is told is already saved
                    assert!(References::load(out).profile_text("Mira").contains("red") || !References::load(out).character_images("Mira").1.contains(&old));
                    if forced { cancel.cancel() } else { soft.store(true, Ordering::SeqCst) }
                }
            };
            // the profiles: Mira's is kept, Hana's own text stays
            let r = build_card_references(&env, Some(&names), CardStep::Profile, 1, stop).await.unwrap();
            assert!(r.stopped && r.images == 1, "forced {forced}: {} done", r.images);
            assert_eq!(text.seen.lock().unwrap().len(), 1);
            let saved = References::load(out);
            assert!(saved.profile_text("Mira").contains("red"));
            assert_eq!(saved.profile_text("Hana"), "My own text.");
            assert_eq!(steps.lock().unwrap()[..2], [(0, 3, 0), (1, 3, 0)]);
            if forced {
                continue;
            }
            // the art: Mira's new sheet is a new version, the old one is kept
            soft.store(false, Ordering::SeqCst);
            let r = build_card_references(&env, Some(&names), CardStep::Art, 1, stop).await.unwrap();
            assert!(r.stopped && r.images == 1);
            assert_eq!(server.seen.lock().unwrap().len(), 1);
            let saved = References::load(out);
            assert_eq!(saved.art_versions("Mira").len(), 2);
            assert!(saved.character_images("Hana").1.is_empty());
            // both at once, not stopped: every card gets its profile, then its art
            soft.store(false, Ordering::SeqCst);
            st.config.patch(json!({"batch_translation": true, "batch_size": 5}).as_object().unwrap()).unwrap();
            let r = build_card_references(&env, Some(&names), CardStep::Both, 1, |_, _, _| {}).await.unwrap();
            assert_eq!((r.images, r.failed, r.stopped), (3, 0, false));
            assert!(server.peak.load(Ordering::SeqCst) > 1, "in parallel with batch mode");
            let saved = References::load(out);
            assert_eq!(saved.art_versions("Mira").len(), 3);
            assert!(saved.profile_text("Hana").contains("red") && !saved.character_images("Tomas").1.is_empty());
            // Generate references: nothing is missing now, nothing is asked
            let asked = (server.seen.lock().unwrap().len(), text.seen.lock().unwrap().len());
            let r = build_card_references(&env, None, CardStep::Both, 1, |_, total, _| assert_eq!(total, 0)).await.unwrap();
            assert_eq!((r.images, r.stopped), (0, false));
            assert_eq!(asked, (server.seen.lock().unwrap().len(), text.seen.lock().unwrap().len()));
        }
    }

    /// The page stays usable while a card job runs: what is edited meanwhile is not undone by the job's saves.
    #[tokio::test]
    async fn an_edit_made_while_a_card_job_runs_is_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let own = out.join("own.png");
        image::DynamicImage::new_rgb8(10, 10).save(&own).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(20))).await;
        let text = fake_text(vec!["{\"appearance\": {\"hair\": \"red\"}, \"outfits\": []}"]).await;
        let st = stores(out);
        let mut cfg = card_config(&server, &text);
        cfg["batch_translation"] = json!(false);
        st.config.patch(cfg.as_object().unwrap()).unwrap();
        let mut refs = References::default();
        refs.add_generated_image(out, "Mira", b"\x89PNG-old", "png").unwrap();
        refs.add_generated_image(out, "Hana", b"\x89PNG-old", "png").unwrap();
        refs.save(out).unwrap();
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let names: Vec<String> = ["Mira", "Hana", "Tomas"].map(String::from).to_vec();
        for step in [CardStep::Profile, CardStep::Art] {
            // Mira is done, Hana and Tomas are still to come
            let edit = |done: usize, total: usize, _: usize| {
                if (done, total) != (1, 3) {
                    return;
                }
                let _guard = references_lock();
                let mut refs = References::load(out);
                refs.set_character_priority("Tomas", 3);
                refs.set_profile_from("Mira", "My own text.", "edited");
                if step == CardStep::Art {
                    refs.art_change(out, "Hana", crate::interactive_images_art::ART_STEP_ADD_OWN, |r| {
                        r.add_reference_image(out, &own, Some("Hana")).unwrap()
                    });
                }
                refs.save(out).unwrap();
            };
            let r = build_card_references(&env, Some(&names), step, 1, edit).await.unwrap();
            assert_eq!((r.images, r.failed), (3, 0), "{step:?}");
            let saved = References::load(out);
            assert_eq!(saved.priority, [("Tomas".to_string(), 3)], "{step:?}");
            assert_eq!(saved.profile_text("Mira"), "My own text.");
            assert!(saved.profile_text("Hana").contains("red"));
        }
        let saved = References::load(out);
        let (own_pictures, drawn) = saved.character_images("Hana");
        assert_eq!((own_pictures.len(), drawn.len()), (1, 1));
        // the old sheet, that with the own picture, the new sheet
        assert_eq!(saved.art_versions("Hana").len(), 3);
    }

    #[tokio::test]
    async fn expand_draws_one_new_picture_from_the_cropped_reference_and_it_can_be_selected() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let own = out.join("own.png");
        image::DynamicImage::new_rgb8(100, 50).save(&own).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(20))).await;
        let text = fake_text(vec!["{}"]).await;
        let st = stores(out);
        let mut cfg = card_config(&server, &text);
        cfg["interactive_images_style_reference"] = json!("custom");
        cfg["interactive_images_style_reference_path"] = json!(own.to_string_lossy());
        cfg[STYLE_REFERENCE_CROPS_KEY] = Value::Object(with_style_reference_crop(&Map::new(), &own, Some(&json!([0.5, 0, 1, 1]))).unwrap());
        st.config.patch(cfg.as_object().unwrap()).unwrap();
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let mut drawn: Vec<String> = Vec::new();
        let r = expand_style_reference(&env, 2, |path| { drawn.push(path.into()); Ok(()) }, |_, _, _| {}).await.unwrap();
        assert_eq!(r.note, "2 new pictures are in your expanded references, in rotation.");
        let (first, second) = (drawn[0].clone(), drawn[1].clone());
        assert_eq!(r.expanded, second);
        assert!(first.ends_with("art_style_expanded_1.png") && second.ends_with("art_style_expanded_2.png"), "none replaced");
        assert!(Path::new(&second).is_absolute());
        let sent = server.seen.lock().unwrap()[0].clone();
        assert_eq!(sent.0, EXPAND_STYLE_TEXT);
        assert_eq!(sent.1.len(), 1);
        let crop = image::load_from_memory(&sent.1[0]).unwrap();
        assert_eq!((crop.width(), crop.height()), (50, 50));
        // stored: listed and used, the crop of the other picture and its path stay
        let read = || Settings::from_map(&st.config.get_all().unwrap());
        assert!(!style_reference_options(&read()).iter().any(|o| o.0 == STYLE_REFERENCE_EXPANDED));
        std::fs::copy(&own, &second).unwrap();
        add_expanded_picture(&st.config, &second).unwrap();
        let s = read();
        assert_eq!(style_reference_options(&s).last(), Some(&(STYLE_REFERENCE_EXPANDED, "Expanded reference")));
        assert_eq!(style_reference_file(&s, Some(out), &References::default(), None), Some(PathBuf::from(&second)));
        assert_eq!(s.style_reference_path, own.to_string_lossy());
        // no picture: the reason, and no request
        st.config.patch(json!({"interactive_images_style_reference": "none"}).as_object().unwrap()).unwrap();
        let error = expand_style_reference(&env, 1, |_| Ok(()), |_, _, _| {}).await.unwrap_err();
        assert_eq!(error.to_string(), "the selected art style reference has no picture");
        assert_eq!(server.seen.lock().unwrap().len(), 2);
        // Stop drops the request: no file, no error
        st.config.patch(json!({"interactive_images_style_reference": "expanded"}).as_object().unwrap()).unwrap();
        cancel.cancel();
        let r = expand_style_reference(&env, 1, |_| Ok(()), |_, _, _| {}).await.unwrap();
        assert!(r.stopped && r.expanded.is_empty());
        assert!(!Path::new(&second).with_file_name("art_style_expanded_3.png").exists());
        assert_eq!(expand_style_note(1, 3, false, "no quota"),
            "The new picture is in your expanded references, in rotation. 2 failed: no quota");
        assert_eq!(expand_style_note(2, 3, true, ""),
            "2 new pictures are in your expanded references, in rotation. Stopped before the rest.");
    }

    /// A `side` x `side` picture `name` in `folder` (its size tells it apart in a request).
    fn sized_picture(folder: &Path, name: &str, side: u32) -> String {
        let path = folder.join(name);
        image::DynamicImage::new_rgb8(side, side).save(&path).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn the_expanded_references_are_a_gallery_and_the_old_setting_follows() {
        let tmp = tempfile::tempdir().unwrap();
        let (a, b) = (sized_picture(tmp.path(), "a.png", 8), sized_picture(tmp.path(), "b.png", 9));
        let list = |v: Value| expanded_references(v.as_object().unwrap());
        // an earlier version's one picture; junk, repeated and unknown rows
        assert_eq!(list(json!({STYLE_REFERENCE_EXPANDED_PATH_KEY: a})), [ExpandedReference::new(&a, true, "expanded")]);
        assert!(list(json!({STYLE_REFERENCE_EXPANDED_KEY: "x"})).is_empty());
        let again = a.replace('\\', "/");
        let rows = json!([3, {"on": true}, {"path": " "}, {"path": a, "on": false, "kind": "sheet"}, {"path": again}, {"path": b, "kind": "?"}]);
        let found = list(json!({STYLE_REFERENCE_EXPANDED_KEY: rows, STYLE_REFERENCE_EXPANDED_PATH_KEY: "old.png"}));
        assert_eq!(found, [ExpandedReference::new(&a, false, "sheet"), ExpandedReference::new(&b, true, "expanded")]);
        // the older versions' picture: the first in the rotation, else the first, else none
        assert_eq!(expanded_settings(&found)[STYLE_REFERENCE_EXPANDED_PATH_KEY], json!(b));
        assert_eq!(expanded_settings(&found[..1])[STYLE_REFERENCE_EXPANDED_PATH_KEY], json!(a));
        assert_eq!(expanded_settings(&[])[STYLE_REFERENCE_EXPANDED_PATH_KEY], json!(""));
        // the ones that take turns: ticked and there, else the first that is there
        assert_eq!(expanded_pictures(&found), [PathBuf::from(&b)]);
        let gone = ExpandedReference::new("/no/such.png", true, "own");
        assert_eq!(expanded_pictures(&[gone.clone(), found[0].clone()]), [PathBuf::from(&a)]);
        assert!(expanded_pictures(&[gone]).is_empty());
        // a drawn picture joins (and is the choice); a sheet joins unticked and the choice stays
        let st = stores(tmp.path());
        add_reference_sheet(&st.config, &a).unwrap();
        let read = || Settings::from_config(&st.config);
        assert_eq!(read().style_reference_expanded, [ExpandedReference::new(&a, true, "sheet")], "the only picture is ticked");
        assert_eq!(read().style_reference, STYLE_REFERENCE_DEFAULT);
        add_expanded_picture(&st.config, &b).unwrap();
        let c = sized_picture(tmp.path(), "c.png", 10);
        add_reference_sheet(&st.config, &c).unwrap();
        let s = read();
        assert_eq!(s.style_reference, STYLE_REFERENCE_EXPANDED);
        assert_eq!(s.style_reference_expanded.iter().map(|e| (e.on, e.kind)).collect::<Vec<_>>(), [(true, "sheet"), (true, "expanded"), (false, "sheet")]);
    }

    #[test]
    fn the_old_expand_text_is_migrated_once_and_an_edited_one_stays() {
        assert_eq!(EXPAND_STYLE_TEXT, format!("{OLD_EXPAND_STYLE_TEXT} Show all the characters at the same size, spread evenly across the image, with no single character in the center."));
        assert_eq!(placeholder_default(CREATE_SHEET_PLACEHOLDER), "Create a character reference sheet of the character in the attached image, in the same art style.");
        let stored = |text: &str| json!({PLACEHOLDER_TEXTS_KEY: {EXPAND_STYLE_PLACEHOLDER: text}}).as_object().unwrap().clone();
        let mut cfg = stored(OLD_EXPAND_STYLE_TEXT);
        assert_eq!(Settings::from_map(&cfg).placeholder_text(EXPAND_STYLE_PLACEHOLDER), EXPAND_STYLE_TEXT);
        cfg.extend(stored_prompt_migration(&cfg));
        assert_eq!(cfg[PLACEHOLDER_TEXTS_KEY][EXPAND_STYLE_PLACEHOLDER], EXPAND_STYLE_TEXT);
        cfg.extend(stored(OLD_EXPAND_STYLE_TEXT));
        assert!(stored_prompt_migration(&cfg).is_empty(), "typed again after the migration: kept");
        assert!(stored_prompt_migration(&stored("mine")).get(PLACEHOLDER_TEXTS_KEY).is_none());
    }

    /// Expanded reference: the ticked pictures take turns, one per character, also in parallel; the turn goes on in the
    /// next job, and over the versions of one character.
    #[tokio::test]
    async fn the_expanded_references_take_turns_one_per_drawing() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let server = fake_images(Some(std::time::Duration::from_millis(30))).await;
        let text = fake_text(vec!["{\"appearance\": {\"hair\": \"red\"}, \"outfits\": []}"]).await;
        let st = stores(out);
        let mut cfg = card_config(&server, &text);
        let row = |path: String, on: bool| json!({"path": path, "on": on, "kind": "expanded"});
        cfg["interactive_images_style_reference"] = json!("expanded");
        let second = sized_picture(out, "two.png", 12);
        cfg[STYLE_REFERENCE_EXPANDED_KEY] = json!([row(sized_picture(out, "one.png", 11), true), row(sized_picture(out, "off.png", 13), false),
            row(out.join("gone.png").to_string_lossy().into_owned(), true), row(second.clone(), true)]);
        cfg[STYLE_REFERENCE_CROPS_KEY] = Value::Object(with_style_reference_crop(&Map::new(), Path::new(&second), Some(&json!([0, 0, 0.5, 1]))).unwrap());
        st.config.patch(cfg.as_object().unwrap()).unwrap();
        let mut refs = References::default();
        let names: Vec<String> = ["Mira", "Hana", "Tomas"].map(String::from).to_vec();
        for name in &names {
            refs.set_profile(name, "Hair: red.");
        }
        refs.save(out).unwrap();
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        // the width of the art style picture each request of a character got
        let sent = |name: &str| -> Vec<u32> {
            let seen = server.seen.lock().unwrap();
            let of = seen.iter().filter(|(prompt, _)| prompt.contains(name));
            of.map(|(_, images)| image::load_from_memory(&images[0]).unwrap().width()).collect()
        };
        let r = build_card_references(&env, Some(&names), CardStep::Art, 1, |_, _, _| {}).await.unwrap();
        assert_eq!((r.images, r.failed), (3, 0));
        // the unticked and the missing one are left out; the second goes cropped
        assert_eq!((sent("Mira"), sent("Hana"), sent("Tomas")), (vec![11], vec![6], vec![11]));
        assert_eq!(References::load(out).style_turn(), 3);
        // one character again: the next picture; its versions take turns too
        build_card_references(&env, Some(&names[..1]), CardStep::Art, 1, |_, _, _| {}).await.unwrap();
        assert_eq!(sent("Mira"), vec![11, 6]);
        build_card_references(&env, Some(&names[..1]), CardStep::Art, 2, |_, _, _| {}).await.unwrap();
        let mut versions = sent("Mira").split_off(2);   // drawn at once: their requests come in any order
        versions.sort();
        assert_eq!(versions, vec![6, 11]);
        assert_eq!(References::load(out).style_turn(), 6);
        let log: Vec<String> = st.bus.replay_since(0).iter().map(|f| format!("{f:?}")).filter(|l| l.contains("art style reference of")).collect();
        assert_eq!(log.len(), 6, "once per drawing: {log:#?}");
        assert!(log[1].contains("art style reference of Hana: two.png"));
        // the book's own art-style images come first, and take no turn
        let mut refs = References::load(out);
        refs.add_reference_image(out, Path::new(&sized_picture(out, "book.png", 14)), None).unwrap();
        refs.save(out).unwrap();
        build_card_references(&env, Some(&names[1..2]), CardStep::Art, 1, |_, _, _| {}).await.unwrap();
        assert_eq!(sent("Hana"), vec![6, 14]);
        assert_eq!(References::load(out).style_turn(), 6);
    }

    #[tokio::test]
    async fn create_reference_sheet_sends_your_picture_once() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let server = fake_images(Some(std::time::Duration::from_millis(20))).await;
        let text = fake_text(vec!["{}"]).await;
        let st = stores(out);
        st.config.patch(card_config(&server, &text).as_object().unwrap()).unwrap();   // no art style is selected
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let own = sized_picture(out, "hero.png", 21);
        let r = create_reference_sheet(&env, Path::new(&own), |_| Ok(()), |_, _, _| {}).await.unwrap();
        assert!(r.expanded.ends_with("reference_sheet_1.png") && Path::new(&r.expanded).is_absolute());
        let seen = server.seen.lock().unwrap().clone();
        assert_eq!((seen.len(), seen[0].0.as_str()), (1, CREATE_SHEET_TEXT));
        assert_eq!(seen[0].1, [std::fs::read(&own).unwrap()]);
        // not a picture: said, no request
        let error = create_reference_sheet(&env, &out.join("note.txt"), |_| Ok(()), |_, _, _| {}).await.unwrap_err();
        assert_eq!(error.to_string(), "note.txt is not a PNG, JPEG or WebP picture");
        cancel.cancel();
        let r = create_reference_sheet(&env, Path::new(&own), |_| Ok(()), |_, _, _| {}).await.unwrap();
        assert!(r.stopped && r.expanded.is_empty());
        assert_eq!(server.seen.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_reference_sheet_takes_the_place_of_the_cards_own_picture() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        let server = fake_images(Some(std::time::Duration::from_millis(60))).await;
        let text = fake_text(vec!["{}"]).await;
        let st = stores(out);
        st.config.patch(card_config(&server, &text).as_object().unwrap()).unwrap();
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let mut refs = References::default();
        let mut add = |name: &str, side: u32| refs.add_reference_image(out, Path::new(&sized_picture(out, name, side)), Some("Mira")).unwrap();
        let (a, b, c) = (add("a.png", 20), add("b.png", 21), add("c.png", 22));
        refs.save(out).unwrap();
        let original = std::fs::read(interactive_dir(out).join(&b)).unwrap();
        // the middle picture, half of it
        let r = create_card_sheets(&env, "Mira", &[(b.clone(), Some([0.0, 0.0, 0.5, 1.0]))], |_, _, _| {}).await.unwrap();
        assert_eq!((r.images, r.failed, r.stopped), (1, 0, false));
        assert_eq!(r.note, "✅ 1 reference sheet(s) created; ◀ Previous brings the old art back.");
        let seen = server.seen.lock().unwrap().clone();
        assert_eq!((seen.len(), seen[0].0.as_str(), seen[0].1.len()), (1, "Create a character reference sheet of Mira, the character in the attached image, in the same art style. If the sheet shows a name, write it exactly as Mira.", 1));
        let sent = image::load_from_memory(&seen[0].1[0]).unwrap();
        assert_eq!((sent.width(), sent.height()), (11, 21));
        let refs = References::load(out);
        let (own, drawn) = refs.character_images("Mira");
        assert!(drawn.is_empty(), "the character's own: a run never draws it again");
        assert_eq!((own.len(), &own[0], &own[2]), (3, &a, &c));
        assert!(own[1] != b && interactive_dir(out).join(&own[1]).is_file());
        assert_eq!(refs.picture_display_label(&own[1]), "Reference sheet");
        assert_eq!(refs.art_versions("Mira").last().unwrap().label, "Create reference sheet");
        // neither the expanded references nor the stored crops changed
        let cfg = st.config.get_all().unwrap();
        assert!(expanded_references(&cfg).is_empty() && !cfg.contains_key(STYLE_REFERENCE_CROPS_KEY));
        // ◀ Previous brings the picture back, unchanged
        let mut back = refs.clone();
        assert!(back.previous_art_version(out, "Mira"));
        assert_eq!(back.character_images("Mira").0, vec![a.clone(), b.clone(), c.clone()]);
        assert_eq!(std::fs::read(interactive_dir(out).join(&b)).unwrap(), original);

        // two at once: one new version; the one that cannot be read keeps its place and the job says so
        back.save(out).unwrap();
        std::fs::write(interactive_dir(out).join(&c), b"\x89PNG-broken").unwrap();
        let r = create_card_sheets(&env, "Mira", &[(a.clone(), None), (b.clone(), None), (c.clone(), Some([0.0, 0.0, 0.5, 1.0]))], |_, _, _| {}).await.unwrap();
        assert_eq!((r.images, r.failed), (2, 1));
        assert!(r.redraw_failed.starts_with("✅ 2 reference sheet(s) created; ◀ Previous brings the old art back. The reference sheet was not created: Mira: reference sheet: "), "{}", r.redraw_failed);
        assert!(r.redraw_failed.ends_with(". The picture is unchanged."), "{}", r.redraw_failed);
        assert_eq!(server.peak.load(std::sync::atomic::Ordering::SeqCst), 2, "in parallel, as the batch size allows");
        let refs = References::load(out);
        let own = refs.character_images("Mira").0;
        assert!(own.len() == 3 && own[2] == c && !own.contains(&a) && !own.contains(&b));
        assert_eq!(refs.art_versions("Mira").len(), 3);
        // a file that is no picture is not sent
        std::fs::write(interactive_dir(out).join(&c), b"<html>not a picture</html>").unwrap();
        let r = create_card_sheets(&env, "Mira", &[(c.clone(), None)], |_, _, _| {}).await.unwrap();
        assert_eq!((r.images, r.failed), (0, 1));
        assert!(r.redraw_failed.contains("the picture is missing or not an image"), "{}", r.redraw_failed);
        assert_eq!(References::load(out).character_images("Mira").0, own);
        assert_eq!(server.seen.lock().unwrap().len(), 3);

        // Stop: no request, nothing changed
        cancel.cancel();
        let r = create_card_sheets(&env, "Mira", &[(own[0].clone(), None)], |_, _, _| {}).await.unwrap();
        assert!(r.stopped && r.images == 0 && r.redraw_failed.is_empty());
        assert_eq!(r.note, "Stopped; the picture is unchanged.");
        assert_eq!(card_sheet_note(2, 0, true, "", 1), "✅ 1 reference sheet(s) created; ◀ Previous brings the old art back. \
            1 reference sheet(s) kept as another version: the picture is no longer on the card. Stopped; the pictures without a sheet are unchanged.");
        assert_eq!(card_sheet_note(0, 2, false, "no image model.", 0), "2 reference sheets were not created: no image model. Their pictures are unchanged.");
        assert_eq!(References::load(out).character_images("Mira").0, own);
        assert_eq!(server.seen.lock().unwrap().len(), 3);
    }

    #[test]
    fn the_art_style_picture_is_cropped_in_a_copy() {
        assert_eq!(coerce_crop_box(&json!([0, 0, 1, 1])), None);
        assert_eq!(coerce_crop_box(&json!([0.5, 0, 0.502, 1])), None);
        assert_eq!(coerce_crop_box(&json!([0.1, 0.2, 0.3])), None);
        assert_eq!(coerce_crop_box(&json!([-1, 0.123456, 0.5, 2])), Some([0.0, 0.12346, 0.5, 1.0]));
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("style.png");
        image::DynamicImage::new_rgb8(100, 200).save(&path).unwrap();
        let before = std::fs::read(&path).unwrap();
        let crops = with_style_reference_crop(&Map::new(), &path, Some(&json!([0.1, 0.25, 0.6, 0.75]))).unwrap();
        let key = path.to_string_lossy().replace('\\', "/");
        assert_eq!(crops[&key], json!({"box": [0.1, 0.25, 0.6, 0.75], "bytes": before.len()}));
        let s = settings(json!({"interactive_images_style_reference": "custom", "interactive_images_style_reference_path": path.to_string_lossy(),
            STYLE_REFERENCE_CROPS_KEY: crops}));
        let sent = style_reference_file(&s, None, &References::default(), None).unwrap();
        assert_ne!(sent, path);
        assert_eq!(image::image_dimensions(&sent).unwrap(), (50, 100));
        assert_eq!(std::fs::read(&path).unwrap(), before, "the picture itself is never changed");
        // another file under the same name has no crop; Reset removes it
        image::DynamicImage::new_rgb8(300, 200).save(&path).unwrap();
        assert_eq!(style_reference_file(&s, None, &References::default(), None).unwrap(), path);
        assert!(with_style_reference_crop(&crops, &path, None).unwrap().is_empty());
        // a built-in picture is stored by its name; the list keeps at most 100 (gone files leave first)
        let builtin = builtin_style_reference_path("lilith").unwrap();
        assert_eq!(style_reference_crop_key(&builtin), "builtin:lilith.jpg");
        let many: Map<String, Value> = (0..100).map(|i| (format!("C:/gone/{i}.png"), json!({"box": [0, 0, 0.5, 0.5], "bytes": 1}))).collect();
        let kept = with_style_reference_crop(&many, &builtin, Some(&json!([0, 0, 0.5, 0.5]))).unwrap();
        assert!(kept.len() == 100 && kept.contains_key("builtin:lilith.jpg"));
    }

    #[test]
    fn thumbnails_are_small_copies_made_once_per_state_of_the_file() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("p.png");
        image::DynamicImage::new_rgb8(600, 800).save(&path).unwrap();
        let small = picture_thumbnail(&path, 200).unwrap();
        assert_eq!(image::image_dimensions(&small).unwrap(), (150, 200));
        assert_eq!(picture_thumbnail(&path, 200).unwrap(), small);
        assert!(picture_thumbnail(&path, 900).is_none(), "already small: the picture itself is sent");
        // a JPEG named .png (some image models answer with one)
        let named = tmp.path().join("jpeg.png");
        image::DynamicImage::new_rgb8(400, 300).save_with_format(&named, image::ImageFormat::Jpeg).unwrap();
        let third = picture_thumbnail(&named, 200).unwrap();
        assert_eq!(image::image_dimensions(&third).unwrap(), (200, 150));
        // drawn again under the same name: another thumbnail
        image::DynamicImage::new_rgb8(800, 601).save(&path).unwrap();
        let again = picture_thumbnail(&path, 200).unwrap();
        assert_ne!(again, small);
        for f in [small, again, third] {
            let _ = std::fs::remove_file(f);
        }
    }

    #[tokio::test]
    async fn stop_ends_every_version_being_drawn() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        std::fs::create_dir_all(interactive_dir(out)).unwrap();
        let server = fake_images(Some(std::time::Duration::from_millis(400))).await;
        let st = stores(out);
        let cancel = CancellationToken::new();
        let env = RunEnv {
            config: &st.config,
            providers: &st.providers,
            bus: &st.bus,
            glossary: &st.glossary,
            progress: &st.progress,
            book: &st.book,
            job_id: "job",
            cancel: &cancel,
            soft_stop: &RUNNING,
            data_dir: out,
        };
        let route = ImageRoute::OpenAiChat { base: server.base.clone(), api_key: String::new(), model: "fake-image".into() };
        let mut ctx = expand_ctx(&env, out, route.clone(), json!({"interactive_images_reference_sheets": 1}));
        let plan = sheet_plan(&outfits_profile(), Some(1));
        let old = ctx.refs.add_generated_image(out, "Mira", b"\x89PNG-old", "png").unwrap();
        ctx.refs.record_sheet(&old, &plan[0], 0);
        ctx.refs.save(out).unwrap();
        let s = ctx.s.clone();
        let models = (ctx.text_model.clone(), ctx.image_model.clone(), Some(route));
        cancel.cancel();
        let (run, filed) = draw_art_versions(&env, &s, &mut ctx, &["Mira".to_string()], 3, models).await;
        assert!(run.is_err() && filed == 0);
        assert_eq!(References::load(out).art_versions("Mira").len(), 1);
    }
}
