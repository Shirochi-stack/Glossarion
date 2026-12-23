"""Built-in default prompt texts shared by desktop and mobile.

Moved verbatim from translator_gui.py: the ``default_*`` prompt attributes
assigned in ``TranslatorGUI.__init__`` (chunk / image-chunk / Vision OCR) and in
``_init_default_prompts`` (rolling summary, assistant prefill), plus the core of
``_sanitize_config_prompts``. translator_gui assigns these constants to the
same attributes at the same points, so attribute values are unchanged.

Still in translator_gui (source-checked by tests/test_sdlxliff_support.py and
tests/test_subtitle_processor.py): the ``default_prompts`` profile dict, the
protected-profile set and ``always_include_profiles``. The image-only title
tag prompt stays in title_tag_translation (DEFAULT_IMAGE_ONLY_TITLE_TAG_SYSTEM_PROMPT).

GUI-free; must stay importable on Python 3.10 without Qt.
"""

import re

# ---- TranslatorGUI.__init__ ("# Default prompts") ----
DEFAULT_TRANSLATION_CHUNK_PROMPT = "[This is part {chunk_idx}/{total_chunks}]. You must maintain the narrative flow with the previous chunks while following all system prompt guidelines previously mentioned."
DEFAULT_IMAGE_CHUNK_PROMPT = "This is part {chunk_idx} of {total_chunks} of a longer image. You must maintain the narrative flow with the previous chunks while following all system prompt guidelines previously mentioned. {context}"
DEFAULT_VISION_OCR_PROMPT = (
    "Extract all readable text that is physically present in the image, in natural reading order. Return Markdown only, not HTML. "
    "Output plain text by default. Use Markdown only to preserve visible source structure or styling when it is actually present in the image: paragraph breaks, meaningful line breaks, bullet lists, numbered lists, blockquotes, tables, bold, italic, strikethrough/deleted text, inline code/code blocks, or visibly printed Markdown characters. "
    "Do not invent Markdown formatting. "
    "If the image is primarily cover art, character art, scene illustration, splash art, decorative art, a poster, or a promotional image, reply exactly No when the only readable text is a logo, watermark, title/author/credit text, short decorative words, background writing, or other incidental non-story text. "
    "Do not OCR incidental text from illustrated covers or splash images. "
    "If the image is primarily a text page, title page, chapter title page, document/table/list page, speech-bubble comic page, or mostly blank page with readable non-decorative text, output the readable text. "
    "Reply exactly No only when there is no readable text, or when the image is illustration/decorative/cover art whose readable text is only incidental. "
    "Do not reproduce every visual wrap from the image; merge wrapped lines that belong to the same sentence or paragraph unless the line break is semantically intentional. "
    "Preserve visible textual marks when possible, including brackets, parentheses, quote marks, symbols, and emotes/emoticons. "
    "For Chinese/Japanese/Korean text with small pronunciation guides above or beside the main characters, OCR only the main/base characters and ignore the pronunciation guides. "
    "For pinyin-over-Chinese images, output the Chinese characters only; do not output the pinyin unless the pinyin is standalone text with no matching Chinese base text. "
    "Do not translate, summarize, explain, annotate, transliterate, romanize, or add pronunciation guides. "
    "Do not output duplicate reading lines such as pinyin, romaji, furigana, Jyutping, or Latin readings when they are attached to the same base text."
)
DEFAULT_VISION_OCR_USER_PROMPT = (
    "OCR this image/chunk. Return Markdown only with the literal main/base source text. "
    "If this is primarily cover/illustration/splash/decorative art and the readable text is only logo, watermark, title/author/credit text, short decorative words, or background writing, reply exactly No. "
    "If this is primarily a text/title/chapter/document/comic page with readable non-decorative text, output it. Reply exactly No only when there is no readable text or only incidental cover/illustration text. "
    "Ignore pinyin/romaji/furigana/Jyutping pronunciation guides attached to base characters. Do not translate."
    "\n\nContext:\n{context}"
)
DEFAULT_VISION_OCR_COMBINED_CONTEXT_PROMPT = (
    "The Markdown OCR text below was assembled from {chunk_count} tall-image chunk(s). "
    "Translate it as one continuous passage, preserving narrative flow and Markdown structure. {ocr_overlap_instruction}"
)
DEFAULT_VISION_OCR_TRANSLATION_USER_PROMPT = (
    "{context}\n\n"
    "Translate the following Markdown OCR text according to the system prompt. "
    "Return only the translated text. Preserve the Markdown paragraph, heading, list, table, blockquote, emphasis, and line-break structure.\n\n"
    "<OCR_TEXT>\n{ocr_text}\n</OCR_TEXT>"
)

# ---- TranslatorGUI._init_default_prompts ----
DEFAULT_ROLLING_SUMMARY_SYSTEM_PROMPT = """You are a context summarization assistant. Create concise, informative summaries that preserve key story elements for translation continuity."""

# Default assistant prompt (empty by default - user can optionally set this to prefill)
DEFAULT_ASSISTANT_PROMPT = ""

DEFAULT_ROLLING_SUMMARY_USER_PROMPT = """Analyze the recent translation exchanges and create a structured summary for context continuity.

Focus on extracting and preserving:
1. **Character Information**: Names (with original forms), relationships, roles, and important character developments
2. **Plot Points**: Key events, conflicts, and story progression
3. **Locations**: Important places and settings
4. **Terminology**: Special terms, abilities, items, or concepts (with original forms)
5. **Tone & Style**: Writing style, mood, and any notable patterns
6. **Unresolved Elements**: Questions, mysteries, or ongoing situations

Format the summary clearly with sections. Be concise but comprehensive.

Recent translations to summarize:
{translations}
        """


# ---- Interactive Images (interactive_images_core profiles; DRAFT wording, pending the owner's approval) ----
# The planner reply's JSON shape is part of the prompt (the user can edit it); Glossarion fills only the
# {placeholders} and adds nothing else to the request. {image_subjects} is a line of its own that is removed
# when its text is empty (the default Characters mode), so the default request reads as before.
DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT = """You choose where illustrations go in a translated novel chapter.
The chapter is below as numbered paragraphs, one per line: [n] text.
Pick up to {images_per_chapter} moments worth illustrating.
Pick moments that are simple to draw: one or two characters, standing or sitting, hands at rest or out of view; no hand-holding, touching, kneeling or bent-knee poses.
{image_subjects}
Characters in this book:
{character_names}
{priority_characters}
Style classes you may assign to paragraphs:
{css_classes}
Reply with JSON only, in this shape:
{"images":[{"after_paragraph":n,"quote":"first words of paragraph n","characters":["name"],"prompt":"what the picture shows"}],"classes":[{"paragraph":n,"quote":"first words of paragraph n","class":"class name"}]}
Use names from the character list. Do not rewrite the chapter.

Chapter: {chapter_title}
{paragraphs}"""

DEFAULT_INTERACTIVE_IMAGES_IMAGE_SYSTEM_PROMPT = ""

# GIF mode: the request the video model gets for each scene (wording approved by the owner).
DEFAULT_INTERACTIVE_IMAGES_GIF_PROMPT = """Animate this scene as a {duration}-second clip.
Art style: {art_style}
{scene_prompt}
Characters: {characters}
{reference_list}
Show action and scenery only: no voiceover, narration, dialogue, music, subtitles or on-screen text. Characters never look at or face the camera (no fourth-wall breaks)."""

DEFAULT_INTERACTIVE_IMAGES_IMAGE_PROMPT = """Art style: {art_style}
{scene_prompt}
Simple, natural poses: standing or sitting, legs straight, hands relaxed with five fingers each and little detail, or out of frame. No hand-holding.
Characters: {characters}
{glossary_entries}
{character_profiles}
{reference_list}"""

# Character profiles and reference art (the Characters menu). "(only outfits whose clothes the passages
# describe)" is the owner's wording of 2026-12-21.
# Each line that holds a placeholder is removed when the placeholder expands to nothing.
DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT = """Describe how {character_name} looks, for an illustrator.
{glossary_entry}
{gender}
{narrator}
Passages from the novel that mention {character_name}:
{passages}
Reply with only this JSON object, filled in:
{"appearance": {"age": "", "hair": "", "eyes": "", "face": "", "build": "", "other": ""}, "outfits": [{"name": "", "clothes": "", "shoes": "", "accessories": [""], "when": ""}], "accessories": [{"item": "", "worn_on": "", "when": ""}], "comment": ""}
Keep to what the passages and the glossary say. Write "unspecified" for any appearance detail they do not give. List every outfit they are known to wear in "outfits" (only outfits whose clothes the passages describe), the one they wear most often first: "clothes" and "shoes" describe it in full (an outfit that differs only in its shoes is an entry of its own), "accessories" names the accessories they wear with it, "when" says when they wear it. List each accessory once in "accessories" (masks, goggles, glasses, headbands, hats, earrings, jewellery, gloves, bags), with "worn_on" the body part (head, face, ears, neck, wrist, hand). A full-face mask or helmet is an accessory unless they always wear it. "other" is any other visible feature that identifies them at a glance; "comment" is anything else about the character."""

#: The JSON shape line and the rules line of the profile default before the outfit reference sheets (a saved
#: profile prompt that still holds them gets the current ones: interactive_images_core.upgrade_profile_outfit_lines)
PRE_SHEETS_PROFILE_JSON_LINE = '{"appearance": {"age": "", "hair": "", "eyes": "", "face": "", "build": "", "usual_outfit": "", "other_outfits": "", "accessories": "", "other": ""}, "comment": ""}'
PRE_SHEETS_PROFILE_RULES_LINE = 'Keep to what the passages and the glossary say. Write "unspecified" for any appearance detail they do not give. "usual_outfit" is what they wear most often; "other_outfits" lists the others and when they wear them. A full-face mask or helmet goes in "other_outfits" unless they always wear it. "other" is any other visible feature that identifies them at a glance; "comment" is anything else about the character.'

DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT = """Art style: {art_style}
Character reference sheet of {character_name}: the same character drawn full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text. Every view shows the same character with the same details: the close-up adds nothing the other views do not show.
Arms relaxed at the sides, legs straight, simple hands with five fingers each.
Face visible: no full-face mask or helmet unless the profile says they always wear one. A woman or girl wears a short skirt rather than trousers, jeans or a long skirt, with bare legs (no socks, stockings or tights), unless the profile says otherwise.
{glossary_entry}
Appearance: {character_profile}
This sheet: {sheet_outfit}
{reference_list}"""

# The other reference sheets of a character (one per outfit / accessory variant): drawn from the sheet named in
# {reference_list} (the first sheet, or the sheet of the outfit it varies), which is the only image attached.
# "even where the attached sheet wears something else" is the owner's wording of 2026-12-21.
DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT = """Art style: the attached first reference sheet of {character_name}
Another reference sheet of {character_name}: the same character as the attached sheet, with the same face, hair, eyes, build and proportions, drawn the same way: full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text.
Arms relaxed at the sides, legs straight, simple hands with five fingers each.
Change only what this sheet wears, even where the attached sheet wears something else: {sheet_outfit}
{reference_list}"""

# The reference sheet of a glossary entry that is not a character (an item, a place...: Auto Expand Profiles): the
# glossary description is its description, so there is no profile. The wording is the owner's proposal of 2026-12-20.
DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT = """Art style: {art_style}
Object reference sheet of {character_name}: the same object drawn from the front, side and back, plus a close-up of its details, plain light background, no people, no text. Every view shows the same object with the same details. It is a thing, not a character: no face, eyes, arms or legs unless its description says it has them.
{glossary_entry}
Appearance: {character_profile}
{reference_list}"""

# The profile of a glossary entry that is not a character (Auto Expand Profiles, Generate profile on an object): what
# it looks like, from the passages that mention it. Its "type" is Object, or Other for something that cannot be
# drawn: Other marks the entry "Not a visible thing" and keeps its "comment". The wording is the owner's,
# approved 2026-12-21 (the "type" field).
DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT = """Describe how {character_name} looks, for an illustrator. It is an object, not a person.
{glossary_entry}
Passages from the novel that mention {character_name}:
{passages}
Reply with only this JSON object, filled in:
{"type": "Object", "appearance": {"shape": "", "size": "", "materials": "", "colours": "", "details": ""}, "comment": ""}
If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, reply instead with only {"type": "Other", "comment": ""}, the comment filled in.
Keep to what the passages and the glossary say. Write "unspecified" for any detail they do not give. "details" is any visible feature that identifies it at a glance; "comment" is anything else about it."""

DEFAULT_INTERACTIVE_IMAGES_CSS_PROMPT = """Write a CSS stylesheet for an EPUB novel: {user_request}
Style these classes: {css_classes}
It is read page by page in e-book readers: keep boxes, tables and pictures on one page.
Set colors with color and background-color, not the background shorthand.
CSS only: no JavaScript, no @import, no external URLs.
Every selector starts with .glx-book or a .glx- class; @keyframes names start with glx-.
Reply with the stylesheet in one css code block."""

# AI image QA review (QA Scanner settings; qa_image_review_core). DRAFT wording, pending the owner's approval.
# One request per chapter: {pictures} is one "picture text" per picture of the chapter, the images follow the
# request (the reference images, then the pictures in the same order). A line that holds a placeholder is removed
# when the placeholder expands to nothing.
DEFAULT_QA_IMAGE_REVIEW_PROMPT = """Review the pictures drawn for the novel chapter "{chapter_title}".
Images attached: the character references first, then the pictures, in the order listed below.
{reference_list}
Flag a picture if a character does not match the profile and references (hair, eyes, clothes, build) unless the scene or text calls for it, or if the drawing is wrong: missing, extra or merged fingers, extra knees or toes, broken limbs.
{glossary_entries}
{character_profiles}
{pictures}
Reply with JSON only: {"results":[{"file":"file name","passed":true,"issues":["what is wrong"]}]}"""

DEFAULT_QA_IMAGE_REVIEW_PICTURE_PROMPT = """Picture {n}: {file}
Scene: {scene_prompt}
Characters: {characters}
Text around it:
{context}"""

DEFAULT_QA_IMAGE_REDO_PROMPT = """Redo this picture and fix these problems: {issues}
Keep everything else the same.
{reference_list}"""

# "Fix this image" presets (Gallery: right-click a picture > Fix this image): (name, text). The first one is the
# default. The chosen text, as the user leaves it in the dialog, is the whole text of the image-edit request (the
# current picture goes with it, last); nothing is added to it. {reference_list} lists the character reference
# images sent before the picture (the reference line text, one per image; the line is removed when there are none).
# Owner-approved wording (2026-11-30)
INTERACTIVE_IMAGES_FIX_PRESETS = (
    ("Find and fix mistakes",
     "Find and fix any drawing mistakes in this picture, such as wrong anatomy or objects that make no sense. "
     "Keep everything else the same."),
    ("Hands and fingers",
     "Fix the hands: each hand has five fingers and a natural shape. Keep everything else the same."),
    ("Arms, legs and pose",
     "Fix the anatomy: arms, legs and body in a natural, believable pose. Keep everything else the same."),
    ("Face and eyes",
     "Fix the faces: natural features, with both eyes matching in size, shape and direction. "
     "Keep everything else the same."),
    ("Extra or missing things",
     "Fix the people and objects: each appears once and is complete. Keep everything else the same."),
    ("Text in the picture",
     "Make the picture wordless: replace any lettering with plain surfaces that match their surroundings. "
     "Keep everything else the same."),
    ("Match the character references",
     "Redraw the characters in the last image so they look like their reference images:\n{reference_list}\n"
     "Keep the scene, pose and composition the same."),
)


# ---- {split_marker_instruction} (request merging) ----
SPLIT_MARKER_PLACEHOLDER = "{split_marker_instruction}"
SPLIT_MARKER_INSTRUCTION = "- CRITICAL Requirement: If you see any HTML tags containing 'SPLIT MARKER' (Example: <h1 id=\"split-1\">SPLIT MARKER: Do Not Remove This Tag</h1>), you MUST preserve them EXACTLY as they appear. Do not translate, modify, or remove these markers."


def apply_split_marker_instruction(prompt, instruction=""):
    """Fill ``{split_marker_instruction}`` where the user put it.

    A non-empty *instruction* replaces each placeholder in place. An empty one
    removes the placeholder: a line holding only the placeholder is dropped
    together with its line break, so the lines around it stay separate lines;
    an inline placeholder is removed and the words around it keep one space.
    """
    if not prompt or SPLIT_MARKER_PLACEHOLDER not in prompt:
        return prompt
    if instruction:
        return prompt.replace(SPLIT_MARKER_PLACEHOLDER, instruction)
    lines = prompt.splitlines(keepends=True)
    kept = []
    for line in lines:
        if line.strip() == SPLIT_MARKER_PLACEHOLDER:
            continue
        kept.append(re.sub(r'[ \t]*\{split_marker_instruction\}[ \t]*', _inline_gap, line))
    text = "".join(kept)
    if lines and lines[-1].strip() == SPLIT_MARKER_PLACEHOLDER and not prompt.endswith(("\n", "\r")):
        # the placeholder was the last line: drop the break that led to it
        text = text.rstrip("\r\n")
    return text


def _inline_gap(match):
    line = match.string
    before = line[:match.start()]
    after = line[match.end():]
    return " " if before.strip() and after.strip() else ""


def sanitize_prompt_profiles(config):
    """Auto-fix known issues in user prompts from older versions.

    Returns None when nothing ran (no ``prompt_profiles`` or already sanitized).
    Otherwise fixes the profiles in place, sets ``sanitization_korean_quotes_fixed``
    and returns whether any profile text changed; the caller then persists the
    config (desktop saves even when only the flag changed).
    """
    if 'prompt_profiles' not in config:
        return None

    # Check if already ran
    if config.get('sanitization_korean_quotes_fixed', False):
        # the quote fix ran once; an older built-in default may still need its current lines
        return True if migrate_legacy_default_profiles(config['prompt_profiles']) else None

    updates_made = False
    profiles = config['prompt_profiles']

    # The specific broken pattern (missing the double quote pair)
    # We look for the substring where " " is missing before the comma
    broken_fragment = "Korean quotation marks (, ' ', 「」, 『』)"
    fixed_fragment = "Korean quotation marks (\" \", ' ', 「」, 『』)"

    for profile_name, profile_data in profiles.items():
        # profile_data can be a string or a dict
        prompt_text = ""
        if isinstance(profile_data, str):
            prompt_text = profile_data
        elif isinstance(profile_data, dict):
            prompt_text = profile_data.get('prompt', '')

        if broken_fragment in prompt_text:
            fixed_text = prompt_text.replace(broken_fragment, fixed_fragment)

            if isinstance(profile_data, str):
                profiles[profile_name] = fixed_text
            elif isinstance(profile_data, dict):
                profiles[profile_name]['prompt'] = fixed_text

            updates_made = True
            print(f"[Sanitizer] Fixed malformed Korean quotes in profile: {profile_name}")

    # Always set flag to avoid re-running
    config['sanitization_korean_quotes_fixed'] = True
    config['prompt_profiles'] = profiles
    return bool(migrate_legacy_default_profiles(profiles)) or updates_made


#: Lines an older built-in profile default saved into config.json -> the current default lines.
#: 2026-11-06: Manga_KR keeps Korean honorifics and family address terms the way the Korean text
#: profiles ask (it said "Retain honorifics ... in Romaji"), and its quotation-mark line ends in real
#: line breaks (it ended in a literal backslash-n pair).
LEGACY_DEFAULT_PROFILE_LINES = {
    "Manga_KR": (
        (
            "- Retain honorifics and onomatopoeia in Romaji.\n"
            "- Keep original Korean quotation marks (\" \", ' ', 「」, 『』) as-is without converting to English quotes.\\n\\n",
            "- Retain Korean honorifics and respectful speech markers in romanized form, including but not limited to: -nim, -ssi, -yang, -gun, -isiyeo, -hasoseo. For archaic/classical Korean honorific forms (like 이시여/isiyeo, 하소서/hasoseo), preserve them as-is rather than converting to modern equivalents.\n"
            "- Retain Korean familial address terms in romanized form rather than translating them (examples: oppa, eonni, hyung, noona, omma, appa, halabeoji, halmeoni), preserving their nuance and relationship context instead of converting them to English equivalents like brother, sister, mom, or dad.\n"
            "- Retain onomatopoeia in Romaji.\n"
            "- Keep original Korean quotation marks (\" \", ' ', 「」, 『』) as-is without converting to English quotes.\n\n",
        ),
    ),
}


def migrate_legacy_default_profiles(profiles):
    """Update built-in profiles that still hold an older default's exact lines (LEGACY_DEFAULT_PROFILE_LINES).

    Only the built-in profile of that name, and only lines that are still the old default text:
    a profile the user edited there, or any profile of their own, is left alone. Returns the names
    of the profiles changed (in place)."""
    changed = []
    if not isinstance(profiles, dict):
        return changed
    for name, replacements in LEGACY_DEFAULT_PROFILE_LINES.items():
        data = profiles.get(name)
        text = data if isinstance(data, str) else data.get('prompt', '') if isinstance(data, dict) else ''
        new_text = text
        for old, new in replacements:
            if isinstance(new_text, str) and old in new_text:
                new_text = new_text.replace(old, new)
        if new_text != text:
            if isinstance(data, dict):
                data['prompt'] = new_text
            else:
                profiles[name] = new_text
            changed.append(name)
            print(f"[Sanitizer] Updated the built-in '{name}' profile to its current default rules")
    return changed


# ---- AI prompt placeholders shown like links (display only) ----
# The desktop marks them in its prompt editors and shows what each says on hover
# (qt_widget_helpers.link_placeholders); mobile marks them and shows it in a sheet
# (glossarion_mobile.ui.components.placeholder_links). Nothing here changes a prompt or a request.

#: One ``{name}`` token.
PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

#: The placeholders TransateKRtoEN replaces: in the translation system prompt (build_system_prompt, request
#: merging) and in the refinement prompts (_format_refinement_prompt; {html}/{content} in user prompts).
SYSTEM_PROMPT_PLACEHOLDERS = frozenset({'target_lang', 'split_marker_instruction'})
REFINEMENT_SYSTEM_PLACEHOLDERS = frozenset({'target_lang', 'QA_Issues', 'QA_ISSUES', 'qa_issues'})
REFINEMENT_USER_PLACEHOLDERS = REFINEMENT_SYSTEM_PLACEHOLDERS | {'html', 'content'}

#: The Chunk Prompt Template placeholders (TransateKRtoEN fills them for each chunk) and what they are.
TRANSLATION_CHUNK_PLACEHOLDER_NOTES = {
    'chunk_idx': "Current chunk number (1-based)",
    'total_chunks': "Total number of chunks",
}
#: The Image Chunk Prompt / Vision OCR prompt placeholders (image_translator fills them for each request).
IMAGE_CHUNK_PLACEHOLDER_NOTES = {
    'chunk_idx': "Current chunk number (1-based)",
    'total_chunks': "Total number of chunks",
    'context': "Additional context (e.g., chapter info)",
    'chunk_count': "Number of OCR chunks with text",
    'ocr_overlap_instruction': "Remove OCR-only duplicated text caused by the overlapping pixels between adjacent "
                               "image chunks.",
    'ocr_text': "Combined OCR text (translation prompt only)",
}
#: Placeholders filled with data of each request, by the prompt (config key) whose request replaces them:
#: what each is filled with.
PROMPT_INPUT_PLACEHOLDERS = {
    'rolling_summary_user_prompt': {
        'translations': "the translated text of the chapters being summarized, joined by \"---\" lines.",
    },
    'translation_chunk_prompt': dict(TRANSLATION_CHUNK_PLACEHOLDER_NOTES),
    'image_chunk_prompt': {name: IMAGE_CHUNK_PLACEHOLDER_NOTES[name]
                           for name in ('chunk_idx', 'total_chunks', 'context')},
    'vision_ocr_combined_context_prompt': {name: IMAGE_CHUNK_PLACEHOLDER_NOTES[name]
                                           for name in ('chunk_count', 'total_chunks', 'context',
                                                        'ocr_overlap_instruction')},
    'vision_ocr_translation_user_prompt': {name: IMAGE_CHUNK_PLACEHOLDER_NOTES[name]
                                           for name in ('context', 'ocr_text')},
    'vision_ocr_user_prompt': {
        'context': "the chapter/image context or alt text of the image being read (empty when none).",
    },
    'parallel_epub_glossary_wrapper_prompt': {
        'raw_text': "the raw chapter text of each mapped pair.",
        'translated_text': "the translated chapter text of each mapped pair.",
        'raw_filename': "the raw HTML file name of each mapped pair.",
        'translated_filename': "the translated HTML file name of each mapped pair.",
    },
    # the AI image QA review prompts (QA Scanner settings), by the settings key
    'qa_scanner_settings.ai_image_review_prompt': {
        'chapter_title': "the title of the chapter the pictures belong to.",
        'reference_list': "one line per attached character reference image (the Interactive Images reference "
                          "line text); removed when there are none.",
        'glossary_entries': "the glossary line of each character in the pictures (removed when there is none).",
        'character_profiles': "the profile of each character in the pictures (removed when there is none).",
        'pictures': "one picture text (the picture prompt) for each picture of the chapter, in the order of the "
                    "attached pictures.",
    },
    'qa_scanner_settings.ai_image_review_picture_prompt': {
        'n': "the number of the picture in the request (1, 2, ...).",
        'file': "the picture's file name; the reply names each picture by it.",
        'scene_prompt': "what the Interactive Images planner asked this picture to show.",
        'characters': "the characters in this picture.",
        'context': "the chapter paragraphs around the picture.",
    },
    'qa_scanner_settings.ai_image_redo_prompt': {
        'issues': "what the review found wrong with the picture.",
        'scene_prompt': "what the Interactive Images planner asked this picture to show.",
        'characters': "the characters in this picture.",
        'reference_list': "one line per character reference image sent before the picture (removed when there "
                          "are none).",
    },
    # Text to Speech Reasoning (tts_reasoning): the passage read aloud next / the chapter's paragraphs
    'tts_reasoning_paragraph_prompt': {
        'text': "the paragraph (the clip) about to be spoken.",
    },
    'tts_reasoning_chapter_prompt': {
        'paragraphs': "the chapter's paragraphs, numbered 1, 2, 3 ... with a blank line between them; the reply "
                      "maps each number to its direction as JSON.",
    },
}


def placeholder_names(names):
    """The names valid now: ``names`` is a callable (called now) or a collection."""
    try:
        value = names() if callable(names) else names
    except Exception:
        return frozenset()
    return value if isinstance(value, frozenset) else frozenset(value or ())


def placeholder_spans(text, names):
    """``[(start, end, name)]`` of each ``{name}`` in ``text`` whose name is valid (``names``)."""
    if not text or "{" not in text:
        return []
    valid = placeholder_names(names)
    if not valid:
        return []
    return [(m.start(), m.end(), m.group(1)) for m in PLACEHOLDER_RE.finditer(text) if m.group(1) in valid]


def described_placeholder_value(descriptions, name):
    """The value of a placeholder that holds data of each request (``descriptions``: name -> what it holds)."""
    return {'per_request': True, 'text': descriptions[name]}


def translation_placeholder_value(name, *, target_lang='', request_merging=False):
    """What a translation / refinement prompt placeholder says now (TransateKRtoEN replaces it), from the
    live ``target_lang`` and Request Merging state: a str or a value dict (see placeholder_value_parts)."""
    if name == 'target_lang':
        return str(target_lang or '')
    if name == 'split_marker_instruction':
        if not request_merging:
            return {'active': False,
                    'inactive': "Inactive right now: Request Merging is off, so its line is removed from the prompt."}
        return {'text': SPLIT_MARKER_INSTRUCTION,
                'extra': "Sent in requests that merge more than one chapter; removed from the others."}
    if name.lower() == 'qa_issues':
        return {'per_request': True,
                'text': "\"QA issue(s) to address: \" followed by the chapter's current character-found QA "
                        "issues; without QA issues its line is removed."}
    if name in ('html', 'content'):
        return {'per_request': True, 'text': "the translated HTML of the chapter being refined."}
    return ''


def assistant_placeholder_value(name, *, target_lang=''):
    """The Assistant Prompt's placeholders: only refinement requests replace them (_format_refinement_prompt
    without QA issues); translation requests send the prefill as written."""
    if name == 'target_lang':
        return {'text': str(target_lang or ''),
                'extra': "Replaced in refinement requests only; translation requests send {target_lang} as written."}
    return {'active': False,
            'inactive': "Inactive in refinement requests (no QA issues are given to the assistant prompt): its "
                        "line is removed. Translation requests send it as written."}


def placeholder_value_parts(value):
    """What one placeholder value shows (desktop hover tooltip, mobile value sheet): ``(text, notes)``.

    ``value`` is a str (its expansion) or a dict with ``text`` and the optional keys ``active`` (False: removed
    from the prompt now), ``inactive`` (what removed means there), ``per_request`` (``text`` describes data of
    each request), ``note`` (shown under an inactive value), ``extra`` (a short line under the value),
    ``error``. ``text`` is the expansion, verbatim ('' when the placeholder has none now); ``notes`` are the
    short lines shown muted.
    """
    if not isinstance(value, dict):
        text = str(value if value is not None else "")
        return text, ([] if text else ["(empty)"])
    text = str(value.get("text") or "")
    note = str(value.get("note") or "")
    if value.get("error"):
        return "", [f"The current value could not be read: {value['error']}"]
    if value.get("per_request"):
        return "", ["Filled in for each request: " + (text or note)]
    if value.get("active") is False:
        return "", [str(value.get("inactive") or "Inactive right now: removed from the prompt.")] + (
            [note] if note else [])
    extra = [str(value["extra"])] if value.get("extra") else []
    return text, (extra if text else ["(empty)"] + extra)
