"""Interactive Images: the GUI-free core (desktop and mobile).

A separate step after translation, never inside it. For each translated chapter a text model gets
the chapter as numbered paragraphs and returns a JSON plan (where images go, which ``glx-`` style
classes go on which paragraphs, which characters are in each scene, what each image shows); an image
model draws each planned image from its prompt plus reference images (it never sees HTML), and
Glossarion inserts the ``<figure>`` after the located paragraph.

This module holds the pieces that need no model: block numbering, plan parsing and validation,
re-locating a paragraph by its quote, injection and strip (string level, so the rest of the chapter
file stays byte for byte as it was), the visible-text check, file naming, reference images and
their slot selection, chunking, placeholder filling, the settings and the prompt profiles.
Python 3.10 compatible; no Qt / Flet imports.
"""

import copy
import difflib
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from interactive_css_presets import INTERACTIVE_FOLDER, STYLESHEET_FILENAME  # noqa: F401 (re-exported)

PROGRESS_FILENAME = 'interactive_images_progress.json'
REFERENCES_FILENAME = 'references.json'
REFERENCES_SUBFOLDER = 'references'
IMAGE_PREFIX = 'Glossarion_'
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp')
#: Glossarion's own image names: ``Glossarion_ch012_1.png`` (chapter 12, first image)
#: (a GIF-mode picture is ``.gif``; its video clip lives in the ``videos`` subfolder, which the book never packs)
GENERATED_IMAGE_RE = re.compile(r'^Glossarion_ch(\d+)_(\d+)\.(png|jpe?g|webp|gif)$', re.I)
#: the folder (inside Interactive_Images) that keeps the GIF mode's original video clips
VIDEOS_SUBFOLDER = 'videos'
#: the Enable TTS narration: one MP3 per chapter in this folder (inside Interactive_Images), embedded as ``<audio>``
AUDIO_SUBFOLDER = 'audio'
AUDIO_EXTENSIONS = ('.mp3', '.wav', '.ogg', '.m4a', '.opus', '.flac', '.aac')
#: the narration's shared TTS settings (the Audio output mode's model / format; env TTS_MODEL / TTS_AUDIO_FORMAT)
TTS_MODEL_KEY = 'tts_model'
TTS_FORMAT_KEY = 'tts_audio_format'
TTS_FORMATS = ('mp3', 'wav', 'opus', 'flac', 'aac')
AUDIO_MEDIA_TYPES = {'.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.ogg': 'audio/ogg', '.m4a': 'audio/mp4',
                     '.opus': 'audio/ogg', '.flac': 'audio/flac', '.aac': 'audio/aac'}

#: Block elements that get a paragraph number. ``table`` / ``pre`` are numbered whole.
BLOCK_TAGS = ('p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'blockquote', 'pre', 'table', 'div')
_ATOMIC_TAGS = ('table', 'pre')
_LIST_TAGS = ('ul', 'ol', 'dl')

MAX_IMAGES_PER_CHAPTER = 10
MAX_REFERENCES = 14


# ---------------------------------------------------------------------------------------------
# Names and paths
# ---------------------------------------------------------------------------------------------

def interactive_dir(output_dir):
    return os.path.join(output_dir, INTERACTIVE_FOLDER)


def progress_path(output_dir):
    return os.path.join(interactive_dir(output_dir), PROGRESS_FILENAME)


def references_path(output_dir):
    return os.path.join(interactive_dir(output_dir), REFERENCES_FILENAME)


def image_filename(chapter_num, k, ext='png'):
    """``Glossarion_ch012_1.png``: fixed names, so a rerun replaces the earlier images."""
    try:
        number = int(chapter_num)
    except (TypeError, ValueError):
        number = 0
    ext = str(ext or 'png').lower().lstrip('.')
    if ext == 'jpeg':
        ext = 'jpg'
    return f"{IMAGE_PREFIX}ch{number:03d}_{int(k)}.{ext}"


def image_src(filename):
    """The ``src`` a chapter file (in the output folder) uses for one of Glossarion's images."""
    return f"{INTERACTIVE_FOLDER}/{filename}"


def is_interactive_image_src(src):
    """Whether an ``<img src>`` names one of the Interactive Images (``Interactive_Images/`` folder or a
    ``Glossarion_chNNN_k`` file). Image maps, QA counts and the EPUB rename map leave these alone."""
    value = str(src or '').split('?', 1)[0].split('#', 1)[0].replace('\\', '/')
    if not value or value.startswith('data:'):
        return False
    parts = [part for part in value.split('/') if part and part != '.']
    if any(part.lower() == INTERACTIVE_FOLDER.lower() for part in parts[:-1]):
        return True
    return bool(parts) and bool(GENERATED_IMAGE_RE.match(parts[-1]))


def is_interactive_audio_src(src):
    """Whether an ``<audio src>`` names a narration file (``Interactive_Images/audio/``)."""
    value = str(src or '').split('?', 1)[0].split('#', 1)[0].replace('\\', '/')
    parts = [part.lower() for part in value.split('/') if part and part != '.']
    return len(parts) >= 3 and parts[-2] == AUDIO_SUBFOLDER and parts[-3] == INTERACTIVE_FOLDER.lower()


# ---------------------------------------------------------------------------------------------
# A source EPUB that already has pictures (the warning when Interactive Images is turned on or built)
# ---------------------------------------------------------------------------------------------

EXISTING_IMAGES_TITLE = "Book already has images"
#: ``(path, size, mtime) -> count`` (one zip read per file version)
_EXISTING_IMAGE_COUNTS: Dict[tuple, int] = {}
#: the sources the user already said Continue for (this run of the app): not asked again
_EXISTING_IMAGES_CONFIRMED: set = set()


def epub_existing_image_count(path):
    """How many images the EPUB at ``path`` already has, not counting its cover (found the way the Library finds
    covers, ``library_covers.find_epub_cover_member``) nor Glossarion's own Interactive Images. Reads the zip's
    file list (and, only when it has images, the OPF / cover page); nothing is extracted. 0 for anything that is
    not a readable EPUB."""
    path = str(path or '')
    if not path.lower().endswith('.epub') or not os.path.isfile(path):
        return 0
    try:
        stat = os.stat(path)
        key = (os.path.normcase(os.path.abspath(path)), stat.st_size, stat.st_mtime_ns)
    except OSError:
        return 0
    if key in _EXISTING_IMAGE_COUNTS:
        return _EXISTING_IMAGE_COUNTS[key]
    count = 0
    try:
        import zipfile
        from library_covers import epub_image_members, find_epub_cover_member

        with zipfile.ZipFile(path, 'r') as zf:
            images = [name for name in epub_image_members(zf) if not is_interactive_image_src(name)]
            if images:
                cover = find_epub_cover_member(zf)
                count = len([name for name in images if name != cover])
    except Exception:
        count = 0
    _EXISTING_IMAGE_COUNTS[key] = count
    return count


def _source_key(path):
    return os.path.normcase(os.path.abspath(str(path)))


def existing_images_warning(paths):
    """The Continue / Cancel question for the sources in ``paths`` whose EPUB already has images besides the cover
    ('' = nothing to ask: no such EPUB, or the user already said Continue for it)."""
    found = []
    for path in dict.fromkeys(str(p) for p in (paths or ()) if p):
        if _source_key(path) in _EXISTING_IMAGES_CONFIRMED:
            continue
        count = epub_existing_image_count(path)
        if count:
            found.append((os.path.splitext(os.path.basename(path))[0], count))
    if not found:
        return ''
    lines = [f"{name}: {count} image{'s' if count != 1 else ''} besides the cover" for name, count in found]
    return ("This EPUB already has pictures of its own:\n" if len(found) == 1 else
            "These EPUBs already have pictures of their own:\n") + '\n'.join(lines) + \
        "\n\nInteractive Images adds its pictures next to them. Continue?"


def confirm_existing_images(paths):
    """The user said Continue for ``paths``: not asked again for them in this run of the app."""
    for path in paths or ():
        if path:
            _EXISTING_IMAGES_CONFIRMED.add(_source_key(path))


def videos_dir(output_dir):
    return os.path.join(interactive_dir(output_dir), VIDEOS_SUBFOLDER)


def audio_dir(output_dir):
    return os.path.join(interactive_dir(output_dir), AUDIO_SUBFOLDER)


def audio_stem(chapter_num):
    """The file stem of a chapter's narration: ``Glossarion_ch012``."""
    try:
        number = int(chapter_num)
    except (TypeError, ValueError):
        number = 0
    return f"{IMAGE_PREFIX}ch{number:03d}"


def audio_filename(chapter_num, ext='mp3'):
    ext = str(ext or 'mp3').lower().lstrip('.')
    return f"{audio_stem(chapter_num)}.{ext}"


def audio_src(filename):
    """The ``src`` a chapter file uses for a narration file: ``Interactive_Images/audio/Glossarion_ch012.mp3``."""
    return f"{INTERACTIVE_FOLDER}/{AUDIO_SUBFOLDER}/{filename}"


def chapter_audio_on_disk(output_dir, chapter_num):
    """The name of a chapter's non-empty narration file in the audio folder, or ''."""
    stem = audio_stem(chapter_num)
    for ext in AUDIO_EXTENSIONS:
        full = os.path.join(audio_dir(output_dir), stem + ext)
        try:
            if os.path.isfile(full) and os.path.getsize(full) > 0:
                return stem + ext
        except OSError:
            continue
    return ''


def video_relpath(filename):
    """The progress record's ``video`` value for a clip file name: ``videos/Glossarion_ch012_1.mp4``."""
    return f"{VIDEOS_SUBFOLDER}/{filename}"


def chapter_videos_on_disk(output_dir, chapter_num):
    """The kept video clips of one chapter (``Glossarion_ch<num>_*`` in the ``videos`` folder, sorted by k)."""
    found = []
    try:
        names = os.listdir(videos_dir(output_dir))
    except OSError:
        return []
    for name in names:
        match = re.match(r'^Glossarion_ch(\d+)_(\d+)\.[A-Za-z0-9]+$', name)
        if match and int(match.group(1)) == int(chapter_num):
            found.append((int(match.group(2)), name))
    return [name for _k, name in sorted(found)]


def chapter_images_on_disk(output_dir, chapter_num):
    """``Glossarion_ch<num>_*`` files of one chapter (sorted by k)."""
    folder = interactive_dir(output_dir)
    found = []
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    for name in names:
        match = GENERATED_IMAGE_RE.match(name)
        if match and int(match.group(1)) == int(chapter_num):
            found.append((int(match.group(2)), name))
    return [name for _k, name in sorted(found)]


# ---------------------------------------------------------------------------------------------
# Visible text (the normalization of TransateKRtoEN.ContentProcessor.get_content_hash)
# ---------------------------------------------------------------------------------------------

def visible_text(html):
    """The chapter's visible text: scripts, styles, meta and link removed, whitespace collapsed (exactly
    ``ContentProcessor.get_content_hash``'s normalization)."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(str(html or ''), 'html.parser')
    for tag in soup(['script', 'style', 'meta', 'link']):
        tag.decompose()
    text = soup.get_text(separator=' ', strip=True)
    return ' '.join(text.split())


def visible_text_hash(html):
    """sha256 of :func:`visible_text` (equal to ``ContentProcessor.get_content_hash`` of the same HTML)."""
    return hashlib.sha256(visible_text(html).encode('utf-8')).hexdigest()


def check_text_unchanged(original_html, new_html):
    """``(ok, diff_hint)``: the visible text of both must be the same string. ``diff_hint`` shows the first
    80 differing characters of each side when it is not."""
    before = visible_text(original_html)
    after = visible_text(new_html)
    if before == after:
        return True, ''
    i = 0
    limit = min(len(before), len(after))
    while i < limit and before[i] == after[i]:
        i += 1
    return False, f"text differs at {i}: {before[i:i + 80]!r} -> {after[i:i + 80]!r}"


# ---------------------------------------------------------------------------------------------
# Blocks: numbered paragraphs with their offsets in the original string
# ---------------------------------------------------------------------------------------------

@dataclass
class Block:
    n: int                 # 1-based paragraph number
    tag: str
    text: str
    start: int             # offset of '<tag' in the chapter string
    end: int               # offset just after '</tag>'
    insert_at: int         # where a figure after this block goes (after the enclosing list for an <li>)
    open_end: int          # offset just after the start tag's '>'


def _line_starts(text):
    starts = [0]
    for match in re.finditer('\n', text):
        starts.append(match.end())
    return starts


def _tag_offset(starts, tag):
    line = getattr(tag, 'sourceline', None)
    pos = getattr(tag, 'sourcepos', None)
    if line is None or pos is None or line < 1 or line > len(starts):
        return None
    return starts[line - 1] + pos


def _start_tag_end(html, start):
    """Offset just after the start tag beginning at ``start`` (quotes respected)."""
    i, quote, n = start + 1, None, len(html)
    while i < n:
        ch = html[i]
        if quote:
            if ch == quote:
                quote = None
        elif ch in '"\'':
            quote = ch
        elif ch == '>':
            return i + 1
        i += 1
    return None


def _element_end(html, start, name):
    """Offset just after the matching ``</name>`` of the element starting at ``start`` (None if unclosed)."""
    open_end = _start_tag_end(html, start)
    if open_end is None:
        return None, None
    if html[open_end - 2:open_end] == '/>':
        return open_end, open_end
    pattern = re.compile(r'<(/?)' + re.escape(name) + r'(?=[\s/>])[^>]*>', re.I)
    depth, pos = 1, open_end
    while depth:
        match = pattern.search(html, pos)
        if not match:
            return open_end, None
        if match.group(1):
            depth -= 1
        elif not match.group(0).endswith('/>'):
            depth += 1
        pos = match.end()
    return open_end, pos


def _norm_space(text):
    return ' '.join(str(text or '').split())


def number_blocks(html):
    """The chapter's text blocks in document order, numbered 1..n.

    A block is a ``p`` / ``h1-h6`` / ``li`` / ``blockquote`` / ``pre`` / ``table`` / ``div`` with text that
    holds no other such block (a ``blockquote`` of paragraphs numbers its paragraphs); tables and ``pre`` are
    numbered whole. Glossarion's own figures are skipped, so the numbers stay the same across a strip and
    re-injection."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, 'html.parser')
    body = soup.body or soup
    starts = _line_starts(html)
    blocks = []

    def candidate(tag):
        return getattr(tag, 'name', None) in BLOCK_TAGS

    for tag in body.find_all(BLOCK_TAGS):
        if any(getattr(parent, 'name', None) in _ATOMIC_TAGS for parent in tag.parents):
            continue
        if any(parent.get('data-glx') == 'img' for parent in tag.parents if hasattr(parent, 'get')):
            continue
        if tag.name not in _ATOMIC_TAGS and tag.find(candidate):
            continue
        text = _norm_space(tag.get_text(' ', strip=True))
        if not text:
            continue
        start = _tag_offset(starts, tag)
        if start is None or html[start:start + len(tag.name) + 1].lower() != '<' + tag.name:
            continue
        open_end, end = _element_end(html, start, tag.name)
        if end is None:
            continue
        insert_at = end
        if tag.name == 'li':
            outer = None
            for parent in tag.parents:
                if getattr(parent, 'name', None) in _LIST_TAGS:
                    outer = parent
            if outer is not None:
                list_start = _tag_offset(starts, outer)
                if list_start is not None:
                    _o, list_end = _element_end(html, list_start, outer.name)
                    if list_end is not None:
                        insert_at = list_end
        blocks.append(Block(len(blocks) + 1, tag.name, text, start, end, insert_at, open_end))
    return blocks


def format_paragraphs(blocks):
    """``[n] text`` lines (the ``{paragraphs}`` placeholder)."""
    return '\n'.join(f"[{block.n}] {block.text}" for block in blocks)


def chapter_title(html, fallback=''):
    match = re.search(r'<title[^>]*>(.*?)</title>', html or '', re.S | re.I)
    title = _norm_space(re.sub(r'<[^>]+>', ' ', match.group(1))) if match else ''
    if not title:
        heading = re.search(r'<h[1-3][^>]*>(.*?)</h[1-3]>', html or '', re.S | re.I)
        title = _norm_space(re.sub(r'<[^>]+>', ' ', heading.group(1))) if heading else ''
    return title or str(fallback or '')


# ---------------------------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------------------------

class PlanError(ValueError):
    pass


@dataclass
class PlannedImage:
    after_paragraph: int
    quote: str
    characters: List[str]
    prompt: str
    matched: Dict[str, str] = field(default_factory=dict)   # name in plan -> glossary name
    status: str = 'planned'                                  # 'planned' | 'unplaced'


@dataclass
class PlannedClass:
    paragraph: int
    quote: str
    css_class: str


@dataclass
class Plan:
    images: List[PlannedImage] = field(default_factory=list)
    classes: List[PlannedClass] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def extract_json_object(text):
    """The first JSON object in a model reply (code fences and leading prose tolerated)."""
    value = str(text or '')
    fence = re.search(r'```(?:json)?\s*\n?(.*?)```', value, re.S | re.I)
    candidates = [fence.group(1)] if fence else []
    candidates.append(value)
    decoder = json.JSONDecoder()
    for candidate in candidates:
        pos = candidate.find('{')
        while pos >= 0:
            try:
                obj, _end = decoder.raw_decode(candidate, pos)
            except ValueError:
                pos = candidate.find('{', pos + 1)
                continue
            if isinstance(obj, dict):
                return obj
            pos = candidate.find('{', pos + 1)
    raise PlanError("plan was not JSON")


def _int(value):
    try:
        return int(str(value).strip().strip('[]'))
    except (TypeError, ValueError):
        return None


def _norm_match(text):
    return ' '.join(re.sub(r'[\W_]+', ' ', str(text or '').casefold()).split())


def match_name(name, glossary_names):
    """The glossary name for a planned character: exact, then case-insensitive, then a raw / alias name
    (``glossary_names`` maps every known spelling to the display name). None when nothing matches."""
    name = _norm_space(name)
    if not name or not glossary_names:
        return None
    if name in glossary_names:
        return glossary_names[name]
    folded = name.casefold()
    for key, display in glossary_names.items():
        if key.casefold() == folded:
            return display
    return None


def glossary_name_map(entries, refs=None):
    """``{spelling: display name}`` from glossary entries (``glossary_usage`` dicts): the translated name is the
    display name; the raw name and any aliases point at it. Character entries first. With ``refs`` the characters
    added by hand (:func:`hand_added_names`) map to themselves."""
    names = {}
    if refs:
        for name in hand_added_names(refs, entries):
            names.setdefault(name, name)
    ordered = sorted(entries or (), key=lambda e: 0 if str(e.get('type', '')).lower().startswith('char') else 1)
    for entry in ordered:
        display = _norm_space(entry.get('translated_name') or entry.get('raw_name'))
        if not display:
            continue
        for spelling in (entry.get('translated_name'), entry.get('raw_name'), *(entry.get('aliases') or ())):
            spelling = _norm_space(spelling)
            if spelling and spelling not in names:
                names[spelling] = display
    return names


def character_names(entries, refs=None):
    """Display names of the glossary's characters (``{character_names}``), in glossary order; with ``refs`` the
    characters added by hand (:func:`hand_added_names`) follow."""
    out = []
    for entry in entries or ():
        kind = str(entry.get('type', '') or '').lower()
        if kind and not kind.startswith('char'):
            continue
        name = _norm_space(entry.get('translated_name') or entry.get('raw_name'))
        if name and name not in out:
            out.append(name)
    if refs:
        folded = {name.casefold() for name in out}
        for name in hand_added_names(refs, entries):
            if name.casefold() not in folded:
                folded.add(name.casefold())
                out.append(name)
    return out


def hand_added_names(refs, entries):
    """The characters of ``refs['characters']`` (typed with "+ Add character…", or given images) that the glossary does
    not have under any spelling (translated name, raw name, alias), in the order ``refs`` lists them."""
    out, seen = [], set()
    for name in (refs or {}).get('characters') or ():
        name = _norm_space(name)
        if name and name.casefold() not in seen and not character_entries(entries, name):
            seen.add(name.casefold())
            out.append(name)
    return out


def locate_block(blocks, number, quote, threshold=0.8):
    """The block a plan item means: block ``number`` when its text starts with ``quote`` (or nearly, ratio >=
    ``threshold``), else the block whose start best matches ``quote`` anywhere in the chapter; None if none
    reaches ``threshold``."""
    if not blocks:
        return None
    by_number = {block.n: block for block in blocks}
    wanted = _norm_match(quote)
    if not wanted:
        return by_number.get(number)

    def score(block):
        text = _norm_match(block.text)
        if text.startswith(wanted):
            return 1.0
        head = text[:len(wanted)]
        ratio = difflib.SequenceMatcher(None, head, wanted).ratio() if head else 0.0
        if ratio < threshold and wanted in text:
            ratio = max(ratio, threshold)
        return ratio

    block = by_number.get(number)
    if block is not None and score(block) >= threshold:
        return block
    best, best_score = None, 0.0
    for candidate in blocks:
        value = score(candidate)
        distance = abs(candidate.n - (number or 0))
        if value > best_score or (value == best_score and best is not None
                                  and distance < abs(best.n - (number or 0))):
            best, best_score = candidate, value
    return best if best_score >= threshold else None


def parse_plan(text, n_blocks, allowed_classes, max_images, *, glossary_names=None):
    """Validate a planner reply into a :class:`Plan` (paragraph numbers checked later against the blocks).

    ``images`` is capped at ``max_images`` and entries without a prompt are dropped; ``classes`` keeps only
    names in ``allowed_classes``. Character names are matched against ``glossary_names``
    (:func:`glossary_name_map`); unmatched names stay for the prompt text but get no reference images."""
    data = extract_json_object(text)
    plan = Plan()
    allowed = set(allowed_classes or ())
    raw_images = data.get('images') or []
    if not isinstance(raw_images, list):
        raw_images = []
    for item in raw_images:
        if not isinstance(item, dict):
            continue
        prompt = _norm_space(item.get('prompt'))
        if not prompt:
            plan.warnings.append("dropped an image without a prompt")
            continue
        number = _int(item.get('after_paragraph'))
        raw_chars = item.get('characters') or []
        if isinstance(raw_chars, str):
            raw_chars = [part for part in re.split(r'[,;]', raw_chars)]
        chars = []
        for name in raw_chars if isinstance(raw_chars, list) else ():
            name = _norm_space(name)
            if name and name not in chars:
                chars.append(name)
        matched = {}
        for name in chars:
            hit = match_name(name, glossary_names)
            if hit:
                matched[name] = hit
        plan.images.append(PlannedImage(number if number is not None else 0, _norm_space(item.get('quote')),
                                        chars, prompt, matched))
    if max_images is not None and len(plan.images) > max(0, int(max_images)):
        plan.warnings.append(f"kept {max(0, int(max_images))} of {len(plan.images)} images")
        plan.images = plan.images[:max(0, int(max_images))]
    raw_classes = data.get('classes') or []
    for item in raw_classes if isinstance(raw_classes, list) else ():
        if not isinstance(item, dict):
            continue
        name = str(item.get('class') or '').strip().lstrip('.')
        number = _int(item.get('paragraph'))
        if not name or number is None:
            continue
        if name not in allowed:
            plan.warnings.append(f"dropped unknown class '{name}'")
            continue
        plan.classes.append(PlannedClass(number, _norm_space(item.get('quote')), name))
    return plan


def merge_plans(plans, max_images):
    """One plan from per-chunk plans: images and classes sorted by paragraph, images capped."""
    merged = Plan()
    for plan in plans:
        merged.images.extend(plan.images)
        merged.classes.extend(plan.classes)
        merged.warnings.extend(plan.warnings)
    merged.images.sort(key=lambda item: item.after_paragraph)
    merged.classes.sort(key=lambda item: item.paragraph)
    if len(merged.images) > max_images:
        merged.images = merged.images[:max_images]
    return merged


# ---------------------------------------------------------------------------------------------
# Chunking (whole chapter when it fits, else block-aligned chunks with global numbers)
# ---------------------------------------------------------------------------------------------

def chunk_blocks(blocks, budget_tokens, count_tokens, overhead_tokens=0):
    """Split ``blocks`` into consecutive runs whose ``[n] text`` lines fit ``budget_tokens`` (minus
    ``overhead_tokens``, the prompt without its paragraphs). Never splits inside a block; a block that alone is
    too large gets its own chunk. ``budget_tokens <= 0`` = one chunk."""
    if not blocks:
        return []
    if not budget_tokens or budget_tokens <= 0:
        return [list(blocks)]
    room = max(1, int(budget_tokens) - int(overhead_tokens or 0))
    chunks, current, used = [], [], 0
    for block in blocks:
        cost = max(1, int(count_tokens(f"[{block.n}] {block.text}\n") or 0))
        if current and used + cost > room:
            chunks.append(current)
            current, used = [], 0
        current.append(block)
        used += cost
    if current:
        chunks.append(current)
    return chunks


def chunk_image_share(max_images, chunk_len, total_len):
    """``{images_per_chapter}`` of one chunk: its share of the chapter's images (rounded up)."""
    if not total_len or max_images <= 0:
        return 0
    return min(max_images, int(math.ceil(max_images * chunk_len / float(total_len))))


# ---------------------------------------------------------------------------------------------
# Placeholders (by name only; JSON braces in a prompt stay literal)
# ---------------------------------------------------------------------------------------------

PLANNER_PLACEHOLDERS = ('images_per_chapter', 'character_names', 'priority_characters', 'image_subjects',
                        'css_classes', 'chapter_title', 'paragraphs')
IMAGE_PLACEHOLDERS = ('scene_prompt', 'characters', 'art_style', 'glossary_entries', 'character_profiles',
                      'reference_list')
#: The GIF prompt (the video model's request): the image prompt's placeholders plus the clip length.
GIF_PLACEHOLDERS = IMAGE_PLACEHOLDERS + ('duration',)
CSS_PLACEHOLDERS = ('user_request', 'css_classes')
#: The character profile prompt and the character reference (art) prompt: one character per request.
PROFILE_PLACEHOLDERS = ('character_name', 'glossary_entry', 'gender', 'passages')
REFERENCE_PLACEHOLDERS = ('art_style', 'character_name', 'glossary_entry', 'character_profile', 'sheet_outfit',
                          'reference_list')
#: The other reference sheets of a character (outfit / accessory variants, each drawn from an earlier sheet).
REFERENCE_VARIANT_PLACEHOLDERS = REFERENCE_PLACEHOLDERS
#: The reference sheet of an object entry (a glossary entry that is not a character; Auto Expand Profiles)
OBJECT_REFERENCE_PLACEHOLDERS = ('art_style', 'character_name', 'glossary_entry', 'character_profile',
                                 'reference_list')
#: The profile of an object entry (what it looks like, from the passages that mention it)
OBJECT_PROFILE_PLACEHOLDERS = ('character_name', 'glossary_entry', 'passages')
REFERENCE_LINE_PLACEHOLDERS = ('n', 'name')
#: Placeholders whose template line is removed when they expand to nothing (the glossary placeholders'
#: rule: an empty text removes the line), so the default "Characters" mode and a scene without characters
#: leave no empty label behind.
LINE_DROP_PLACEHOLDERS = ('image_subjects', 'characters', 'glossary_entries', 'character_profiles', 'art_style',
                          'glossary_entry', 'gender', 'character_profile', 'narrator', 'priority_characters',
                          'sheet_outfit')


def fill_placeholders(template, values, drop_empty=()):
    """``template`` with each ``{name}`` whose name is a key of ``values`` replaced by its value; every other
    brace (JSON in the prompt) is left as it is. Nothing is added outside the placeholders. A line holding a
    placeholder named in ``drop_empty`` whose value is empty is removed with its line break."""
    from prompt_defaults import PLACEHOLDER_RE

    text = str(template or '')
    for name in drop_empty or ():
        if name in values and str(values[name]) == '' and ('{' + name + '}') in text:
            lines = text.split('\n')
            kept = [line for line in lines if ('{' + name + '}') not in line]
            text = '\n'.join(kept)

    def replace(match):
        name = match.group(1)
        if name in values:
            return str(values[name])
        return match.group(0)

    return PLACEHOLDER_RE.sub(replace, text)


# ---------------------------------------------------------------------------------------------
# Injection and strip (string level)
# ---------------------------------------------------------------------------------------------

FIGURE_TEMPLATE = '<figure class="glx-figure" data-glx="img"><img class="glx-illustration" src="{src}" alt=""/></figure>'
_FIGURE_RE = re.compile(r'<figure\b[^>]*\bdata-glx\s*=\s*["\']img["\'][^>]*>.*?</figure>', re.S | re.I)
AUDIO_TEMPLATE = '<audio class="glx-audio" data-glx="audio" controls="controls" preload="none" src="{src}"></audio>'
_AUDIO_RE = re.compile(r'<audio\b[^>]*\bdata-glx\s*=\s*["\']audio["\'][^>]*>.*?</audio>', re.S | re.I)
_ATTR_RE_T = r'(\s{name}\s*=\s*)(["\'])(.*?)\2'


def figure_html(src):
    return FIGURE_TEMPLATE.format(src=str(src).replace('"', '%22'))


def _get_attr(tag_text, name):
    match = re.search(_ATTR_RE_T.format(name=re.escape(name)), tag_text, re.S | re.I)
    return match.group(3) if match else None


def _add_classes_to_start_tag(tag_text, classes):
    """The start tag with ``classes`` added to ``class`` and listed in ``data-glx-cls``."""
    existing = _get_attr(tag_text, 'class')
    current = (existing or '').split()
    marked = (_get_attr(tag_text, 'data-glx-cls') or '').split()
    new = [name for name in classes if name not in current]
    if not new:
        return tag_text
    close = '/>' if tag_text.endswith('/>') else '>'
    head = tag_text[:-len(close)]
    if existing is None:
        head += f' class="{" ".join(new)}"'
    else:
        head = re.sub(_ATTR_RE_T.format(name='class'),
                      lambda m: f"{m.group(1)}{m.group(2)}{(m.group(3) + ' ' if m.group(3) else '') + ' '.join(new)}{m.group(2)}",
                      head, count=1, flags=re.S | re.I)
    if marked:
        head = re.sub(_ATTR_RE_T.format(name='data-glx-cls'),
                      lambda m: f"{m.group(1)}{m.group(2)}{' '.join(marked + new)}{m.group(2)}",
                      head, count=1, flags=re.S | re.I)
    else:
        head += f' data-glx-cls="{" ".join(new)}"'
    return head + close


def _strip_start_tag(tag_text):
    marked = (_get_attr(tag_text, 'data-glx-cls') or '').split()
    text = re.sub(r'\sdata-glx-cls\s*=\s*(["\']).*?\1', '', tag_text, count=1, flags=re.S | re.I)
    if not marked:
        return text

    def fix(m):
        kept = [name for name in m.group(3).split() if name not in marked]
        if not kept:
            return ''
        return f"{m.group(1)}{m.group(2)}{' '.join(kept)}{m.group(2)}"

    return re.sub(_ATTR_RE_T.format(name='class'), fix, text, count=1, flags=re.S | re.I)


_MARKED_TAG_RE = re.compile(r'<[A-Za-z][A-Za-z0-9]*\b[^>]*\sdata-glx-cls\s*=[^>]*>', re.S)


#: The ``glx-book`` wrapper around the chapter body (EPUB builders rebuild ``<body>`` without its attributes,
#: so the book class sits on a wrapper div of its own).
BOOK_WRAPPER_OPEN = '<div class="glx-book" data-glx="book">'
BOOK_WRAPPER_CLOSE = '</div>'
_BODY_CLOSE_RE = re.compile(r'</body\s*>', re.I)


def _strip_book_wrapper(text):
    start = text.find(BOOK_WRAPPER_OPEN)
    if start < 0:
        return text
    closes = list(_BODY_CLOSE_RE.finditer(text, start))
    if closes:
        end = closes[-1].start()
        if text[end - len(BOOK_WRAPPER_CLOSE):end] == BOOK_WRAPPER_CLOSE:
            text = text[:end - len(BOOK_WRAPPER_CLOSE)] + text[end:]
    return text[:start] + text[start + len(BOOK_WRAPPER_OPEN):]


def strip_injections(html):
    """``html`` without anything Glossarion inserted: every ``[data-glx="img"]`` figure, the ``glx-book``
    wrapper, and each class named in a ``data-glx-cls`` attribute (plus the attribute). The user's own
    classes stay."""
    text = _FIGURE_RE.sub('', str(html or ''))
    text = _AUDIO_RE.sub('', text)
    text = _strip_book_wrapper(text)
    return _MARKED_TAG_RE.sub(lambda m: _strip_start_tag(m.group(0)), text)


def has_injections(html):
    value = str(html or '')
    return bool(_FIGURE_RE.search(value) or _AUDIO_RE.search(value) or 'data-glx-cls' in value
                or BOOK_WRAPPER_OPEN in value)


def audio_html(rel):
    return AUDIO_TEMPLATE.format(src=str(rel).replace('"', '%22'))


def apply_audio(html, rel):
    """``html`` with the narration player as the first thing of the chapter body (inside the ``glx-book``
    wrapper when there is one). An earlier player is replaced, so a rerun never doubles it."""
    text = _AUDIO_RE.sub('', str(html or ''))
    tag = audio_html(rel)
    wrapper = text.find(BOOK_WRAPPER_OPEN)
    if wrapper >= 0:
        at = wrapper + len(BOOK_WRAPPER_OPEN)
    else:
        body = re.search(r'<body\b[^>]*>', text, re.I)
        at = body.end() if body else 0
    return text[:at] + tag + text[at:]


def has_audio(html):
    return bool(_AUDIO_RE.search(str(html or '')))


def carry_audio(original, html):
    """``html`` (rebuilt from :func:`strip_injections` of ``original``) with ``original``'s narration player put back:
    an image rebuild or an image reset never drops a chapter's narration (only Reset TTS removes it)."""
    match = _AUDIO_RE.search(str(original or ''))
    if not match:
        return html
    src = _get_attr(match.group(0), 'src')
    return apply_audio(html, src) if src else html


def apply_plan(html, blocks, images, classes, *, book_class=False):
    """Insert figures and classes into ``html`` (already stripped). ``images``: ``[(block, src)]``;
    ``classes``: ``[(block, class)]``; ``book_class``: wrap the body content in the ``glx-book`` div."""
    edits = []  # (offset, kind, payload): insertions at an offset, or start-tag rewrites
    class_map = {}
    for block, name in classes:
        class_map.setdefault(block.start, (block, []))[1].append(name)
    for start, (block, names) in class_map.items():
        edits.append((start, block.open_end, 'tag', names))
    by_offset = {}
    for block, src in images:
        by_offset.setdefault(block.insert_at, []).append(figure_html(src))
    for offset, figures in by_offset.items():
        edits.append((offset, offset, 'insert', ''.join(figures)))
    out = html
    for start, end, kind, payload in sorted(edits, key=lambda e: (e[0], 0 if e[2] == 'insert' else 1), reverse=True):
        if kind == 'insert':
            out = out[:start] + payload + out[start:]
        else:
            out = out[:start] + _add_classes_to_start_tag(out[start:end], payload) + out[end:]
    if book_class:
        out = wrap_book_body(out)
    return out


def wrap_book_body(html):
    """``html`` with its body content inside the ``glx-book`` wrapper (unchanged when it has one or has no
    ``<body>``). The Interactive Images step marks chapters with it; the EPUB compile marks a chapter the step left
    unmarked, so the book's interactive style reaches every chapter."""
    if BOOK_WRAPPER_OPEN in html:
        return html
    body = re.search(r'<body\b[^>]*>', html, re.I)
    closes = list(_BODY_CLOSE_RE.finditer(html))
    if body and closes and closes[-1].start() >= body.end():
        end = closes[-1].start()
        html = html[:body.end()] + BOOK_WRAPPER_OPEN + html[body.end():end] + BOOK_WRAPPER_CLOSE + html[end:]
    return html


def replace_image_src(html, old_src, new_src):
    return html.replace(f'src="{old_src}"', f'src="{new_src}"')


def remove_figure(html, src):
    pattern = re.compile(r'<figure\b[^>]*\bdata-glx\s*=\s*["\']img["\'][^>]*>\s*<img\b[^>]*src="'
                         + re.escape(src) + r'"[^>]*>\s*</figure>', re.S | re.I)
    return pattern.sub('', html, count=1)


# ---------------------------------------------------------------------------------------------
# Reference images
# ---------------------------------------------------------------------------------------------

#: (pattern, max reference images) for image models; first match wins. None = no limit known.
REFERENCE_IMAGE_LIMITS = (
    (re.compile(r'dall-?e-?3', re.I), 0),
    (re.compile(r'dall-?e-?2', re.I), 1),
    (re.compile(r'gpt-image', re.I), 1),
    (re.compile(r'imagen', re.I), 0),
    (re.compile(r'gemini.*image|nano-?banana', re.I), 14),
    (re.compile(r'^(?:nan|nanogpt|authnan)/', re.I), None),
)


def reference_limit(model):
    """How many reference images ``model`` takes (None = no known limit). A model sent to a custom endpoint
    (a custom prefix route such as ``localimg/gpt-image-local``, or the custom OpenAI base URL) has no known
    limit: its name says nothing about what the server behind it takes."""
    value = str(model or '')
    try:
        from unified_api_client import UnifiedClient
        if UnifiedClient._model_uses_custom_image_endpoint(value):
            return None
    except Exception:
        pass
    for pattern, limit in REFERENCE_IMAGE_LIMITS:
        if pattern.search(value):
            return limit
    return None


def effective_reference_count(model, max_refs):
    limit = reference_limit(model)
    max_refs = max(0, int(max_refs or 0))
    return max_refs if limit is None else min(max_refs, limit)


NO_REFERENCE_WARNING = "This image model takes no reference images; characters are described by name only"

#: Chat routes whose models answer an image request with a picture when the request asks for image output
#: (``UnifiedClient._route_wants_image_output``: AuthGPT's image_generation tool, AuthGem).
IMAGE_OUTPUT_ROUTES = ('authgpt/', 'authgem/')
#: Model families known to answer in text only (checked after the image rules, so ``qwen-image`` stays an image
#: model). A model matching none of the rules is "unknown": the run probes it with one real image request.
TEXT_ONLY_MODELS = re.compile(
    r'(?:^|[/:])(?:deepseek|claude|llama|mistral|mixtral|codestral|qwen|kimi|glm|command|sonar|yi-)', re.I)


def image_capability(model):
    """``'image'`` (the model draws pictures: UnifiedClient's own image-model rule, or a route that returns images),
    ``'text_only'`` (a family known to answer in text only) or ``'unknown'`` (a custom prefix, a new model)."""
    value = str(model or '').strip()
    if not value:
        return 'unknown'
    try:
        from unified_api_client import UnifiedClient
        is_image = UnifiedClient._is_image_gen_model(value)
    except Exception:
        is_image = 'image' in value.lower() or 'nano-banana' in value.lower()
    if is_image or value.lower().startswith(IMAGE_OUTPUT_ROUTES):
        return 'image'
    if TEXT_ONLY_MODELS.search(value):
        return 'text_only'
    return 'unknown'


def reference_note(model):
    """``(level, text)`` the settings screens show next to the image model (desktop dialog and mobile):
    ``('warning', NO_REFERENCE_WARNING)`` for a model that takes none, ``('info', ...)`` with its limit,
    ``('', '')`` for an unknown or empty model."""
    model = str(model or '').strip()
    limit = reference_limit(model) if model else None
    if model and limit == 0:
        return 'warning', NO_REFERENCE_WARNING
    if model and limit is not None:
        return 'info', (f"This image model takes up to {limit} reference image"
                        f"{'s' if limit != 1 else ''}; more are not sent")
    return '', ''


def reference_rows(refs):
    """``[(name, [relative paths])]`` of the characters, sorted case-insensitively (the references editors)."""
    chars = (refs or {}).get('characters') or {}
    return sorted(((name, list(paths)) for name, paths in chars.items()), key=lambda kv: kv[0].casefold())


def reference_rows_with_glossary(refs, glossary_names):
    """``[(name, [paths], in_glossary)]``: the references editors' rows. Every character of the book's glossary
    is listed (with the images attached to it); a name that has images or was added by hand but is not in the
    glossary (any more) stays listed with ``in_glossary`` False, so its images are never lost."""
    names = {' '.join(str(n or '').split()) for n in glossary_names or ()} - {''}
    chars = (refs or {}).get('characters') or {}
    rows = [(name, list(chars.get(name, [])), name in names) for name in set(chars) | names]
    return sorted(rows, key=lambda row: row[0].casefold())


def add_reference_names(refs, names):
    """List ``names`` (typed or from the glossary) as characters without images; returns how many were new."""
    chars = refs.setdefault('characters', {})
    added = 0
    for name in names or ():
        name = ' '.join(str(name or '').split())
        if name and name not in chars:
            chars[name] = []
            added += 1
    return added


def clear_reference_character(output_dir, refs, name):
    """Delete a character's reference images, its profile and its row (with its art history: names, order, chosen
    parents, the undo / redo steps and their kept files)."""
    for rel in list((refs.get('characters') or {}).get(name, [])):
        remove_reference_image(output_dir, refs, rel)
    for tool in (PICTURE_ORDER_KEY, SHEET_PARENTS_KEY, ART_HISTORY_KEY):
        if name in (refs.get(tool) or {}):
            refs[tool].pop(name)
            if not refs[tool]:
                refs.pop(tool)
    prune_art_history(output_dir, refs)
    (refs.get('characters') or {}).pop(name, None)
    (refs.get('profiles') or {}).pop(name, None)
    if character_priority(refs, name):
        set_character_priority(refs, name, 0)
    set_not_visible(refs, name, False)


def empty_references():
    return {'version': 1, 'characters': {}, 'style': [], 'profiles': {}, 'generated': []}


def load_references(output_dir):
    """The book's ``references.json`` as ``{'version': 1, 'characters': {name: [relative paths]}, 'style':
    [paths], 'profiles': {name: {'text', 'source', 'updated'}}, 'generated': [paths Glossarion drew]}``. A file
    from before profiles existed (no ``profiles`` / ``generated``) loads with them empty; unknown keys and
    malformed entries are dropped."""
    try:
        with open(references_path(output_dir), 'r', encoding='utf-8') as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return empty_references()
    if not isinstance(data, dict):
        return empty_references()
    chars = data.get('characters') if isinstance(data.get('characters'), dict) else {}
    style = data.get('style') if isinstance(data.get('style'), list) else []
    profiles = data.get('profiles') if isinstance(data.get('profiles'), dict) else {}
    generated = data.get('generated') if isinstance(data.get('generated'), list) else []
    clean_profiles = {}
    for name, value in profiles.items():
        if isinstance(value, str):
            value = {'text': value}
        if not isinstance(value, dict) or not isinstance(value.get('text'), str):
            continue
        source = value.get('source')
        clean_profiles[str(name)] = {
            'text': value['text'],
            'source': source if source in PROFILE_SOURCES else 'auto',
            'updated': str(value.get('updated') or ''),
        }
    refs = {
        'version': 1,
        'characters': {str(k): [str(p) for p in v if isinstance(p, str)]
                       for k, v in chars.items() if isinstance(v, list)},
        'style': [str(p) for p in style if isinstance(p, str)],
        'profiles': clean_profiles,
        'generated': [str(p) for p in generated if isinstance(p, str)],
    }
    if isinstance(data.get(STYLE_BOOK_KEY), str) and data[STYLE_BOOK_KEY]:
        refs[STYLE_BOOK_KEY] = data[STYLE_BOOK_KEY]   # the "Book's own image" picture (absent = the book's first)
    if isinstance(data.get(STYLE_GENERATED_KEY), str) and data[STYLE_GENERATED_KEY]:
        refs[STYLE_GENERATED_KEY] = data[STYLE_GENERATED_KEY]   # the "Generated image" picture (absent = the first)
    if (_int(data.get(STYLE_TURN_KEY)) or 0) > 0:
        refs[STYLE_TURN_KEY] = _int(data[STYLE_TURN_KEY])   # whose turn it is of the expanded references
    if isinstance(data.get(NARRATOR_KEY), str) and data[NARRATOR_KEY].strip():
        refs[NARRATOR_KEY] = data[NARRATOR_KEY].strip()   # the character who tells the story ("I")
    if isinstance(data.get(PICKED_KEY), list):
        # the glossary characters picked by hand (absent = none picked: the filter and the cap choose)
        refs[PICKED_KEY] = clean_picked_names(data[PICKED_KEY])
    if isinstance(data.get(NOT_VISIBLE_KEY), list):
        # the object entries whose profile said they are not something that can be seen ("Not a visible thing")
        marked = []
        for item in data[NOT_VISIBLE_KEY]:
            if isinstance(item, str) and _norm_space(item) and _norm_space(item) not in marked:
                marked.append(_norm_space(item))
        if marked:
            refs[NOT_VISIBLE_KEY] = marked
            comments = data.get(NOT_VISIBLE_COMMENTS_KEY)
            if isinstance(comments, dict):
                # the reply's "comment" of each of those entries
                folded = {item.casefold() for item in marked}
                kept = {_norm_space(k): _norm_space(v) for k, v in comments.items()
                        if isinstance(k, str) and isinstance(v, str) and _norm_space(v)
                        and _norm_space(k).casefold() in folded}
                if kept:
                    refs[NOT_VISIBLE_COMMENTS_KEY] = kept
    if isinstance(data.get(PRIORITY_KEY), dict):
        # the characters' priority (1..5; absent = 0, no priority)
        priority = {}
        for name, value in data[PRIORITY_KEY].items():
            level = coerce_priority(value)
            if level and _norm_space(name):
                priority[_norm_space(name)] = level
        if priority:
            refs[PRIORITY_KEY] = priority
    if isinstance(data.get(SHEETS_KEY), dict):
        # the reference sheets Glossarion drew: {relative path: {'id', 'label', 'order'}}
        sheets = {}
        for rel, value in data[SHEETS_KEY].items():
            if isinstance(rel, str) and isinstance(value, dict) and isinstance(value.get('id'), str):
                sheets[rel] = {'id': value['id'], 'label': str(value.get('label') or ''),
                               'order': _int(value.get('order')) or 0}
                if 'parent' in value and (value['parent'] is None or isinstance(value['parent'], str)):
                    sheets[rel]['parent'] = value['parent']   # the sheet it was drawn from (None = the art style)
        if sheets:
            refs[SHEETS_KEY] = sheets
    _load_picture_tools(data, refs)
    return refs


def _load_picture_tools(data, refs):
    """The pictures' names, user order, chosen parents and art undo / redo history of ``references.json`` (see
    :data:`PICTURE_NAMES_KEY`); malformed entries are dropped."""
    names = data.get(PICTURE_NAMES_KEY)
    if isinstance(names, dict):
        clean = {str(rel): ' '.join(str(text).split()) for rel, text in names.items()
                 if isinstance(rel, str) and isinstance(text, str) and text.strip()}
        if clean:
            refs[PICTURE_NAMES_KEY] = clean
    order = data.get(PICTURE_ORDER_KEY)
    if isinstance(order, dict):
        clean = {str(name): [str(rel) for rel in rels if isinstance(rel, str)]
                 for name, rels in order.items() if isinstance(rels, list)}
        clean = {name: rels for name, rels in clean.items() if rels}
        if clean:
            refs[PICTURE_ORDER_KEY] = clean
    parents = data.get(SHEET_PARENTS_KEY)
    if isinstance(parents, dict):
        clean = {}
        for name, chosen in parents.items():
            if isinstance(chosen, dict):
                chosen = {str(k): str(v) for k, v in chosen.items() if isinstance(k, str) and isinstance(v, str)}
                if chosen:
                    clean[str(name)] = chosen
        if clean:
            refs[SHEET_PARENTS_KEY] = clean
    history = data.get(ART_HISTORY_KEY)
    if isinstance(history, dict):
        clean = {}
        for name, stacks in history.items():
            if not isinstance(stacks, dict):
                continue
            entry = {}
            for side in ('undo', 'redo'):
                steps = [step for step in stacks.get(side) or () if isinstance(step, dict)
                         and isinstance(step.get('state'), dict)]
                entry[side] = [{'label': str(step.get('label') or ''), 'time': str(step.get('time') or ''),
                                'state': _clean_art_state(step['state']),
                                'made': str(step.get('made') or ''), 'made_time': str(step.get('made_time') or '')}
                               for step in steps]
                if ART_HISTORY_LIMIT:
                    entry[side] = entry[side][-ART_HISTORY_LIMIT:]
            # the change that made the current version (its label in the versions list)
            for key in ('made', 'made_time'):
                if isinstance(stacks.get(key), str) and stacks.get(key):
                    entry[key] = stacks[key]
            if entry['undo'] or entry['redo']:
                clean[str(name)] = entry
        if clean:
            refs[ART_HISTORY_KEY] = clean


#: ``references.json`` key of the glossary characters picked by hand for a profile and reference art (a list of
#: display names; absent = nothing picked, so the filter's first ``interactive_images_reference_max_characters``)
PICKED_KEY = 'picked'


def clean_picked_names(names):
    """``names`` as stored: strings with single spaces, each once (case-insensitive), in the given order."""
    out, seen = [], set()
    for name in names or ():
        name = _norm_space(name) if isinstance(name, str) else ''
        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            out.append(name)
    return out


def picked_characters(refs):
    """The glossary characters picked by hand for this book (a list, maybe empty), or None when nothing was ever
    picked (the filter and the cap choose)."""
    value = (refs or {}).get(PICKED_KEY)
    return clean_picked_names(value) if isinstance(value, list) else None


def set_picked_characters(refs, names):
    """Keep ``names`` as the book's picked characters (``refs`` mutated); None forgets the pick, so the filter and
    the cap choose again. An empty list is a pick too: no glossary character."""
    if names is None:
        refs.pop(PICKED_KEY, None)
    else:
        refs[PICKED_KEY] = clean_picked_names(names)


#: ``references.json`` key of the character who tells the story in the first person (absent = none)
NARRATOR_KEY = 'narrator'


def narrator_name(refs):
    """The book's narrator (the character "I" is in a first-person novel), or None."""
    value = _norm_space((refs or {}).get(NARRATOR_KEY) or '')
    return value or None


def is_narrator(refs, name):
    narrator = narrator_name(refs)
    return bool(narrator) and narrator.casefold() == _norm_space(name).casefold()


def set_narrator(refs, name):
    """Make ``name`` the book's narrator (``refs`` mutated; one at a time); a falsy ``name`` clears it."""
    name = _norm_space(name or '')
    if name:
        refs[NARRATOR_KEY] = name
    else:
        refs.pop(NARRATOR_KEY, None)


#: ``references.json`` key of the characters' priority: ``{name: 1..5}`` (absent = 0, no priority). The planner
#: lists the characters highest priority first, Auto keeps the higher ones when its limit cuts the mentioned
#: characters, and ``{priority_characters}`` names the ones above 0.
PRIORITY_KEY = 'priority'
MAX_PRIORITY = 5


def coerce_priority(value):
    """A priority 0..MAX_PRIORITY (anything else = 0)."""
    try:
        return max(0, min(MAX_PRIORITY, int(value)))
    except (TypeError, ValueError):
        return 0


def character_priority(refs, name):
    """The priority of ``name`` in this book (0 = none)."""
    stored = (refs or {}).get(PRIORITY_KEY) or {}
    key = lookup_name(stored, _norm_space(name))
    return coerce_priority(stored.get(key)) if key is not None else 0


def set_character_priority(refs, name, value):
    """Store the priority of ``name`` (``refs`` mutated); 0 removes it. Returns the stored value."""
    name = _norm_space(name or '')
    value = coerce_priority(value)
    stored = dict(refs.get(PRIORITY_KEY) or {})
    key = lookup_name(stored, name)
    if key is not None:
        stored.pop(key)
    if name and value:
        stored[name] = value
    if stored:
        refs[PRIORITY_KEY] = stored
    else:
        refs.pop(PRIORITY_KEY, None)
    return value


def by_priority(names, refs):
    """``names`` highest priority first; names of one level keep their order (the glossary's)."""
    names = list(names or ())
    if not (refs or {}).get(PRIORITY_KEY):
        return names
    return [name for _k, name in sorted(enumerate(names), key=lambda pair: (-character_priority(refs, pair[1]),
                                                                              pair[0]))]


def priority_names(names, refs):
    """The ``names`` with a priority above 0, highest first (``{priority_characters}``'s ``{names}``)."""
    return [name for name in by_priority(names, refs) if character_priority(refs, name) > 0]


# ---------------------------------------------------------------------------------------------
# The book's own pictures (the source file's images): Replace art and the "Book's own image" art style
# ---------------------------------------------------------------------------------------------

#: the output folder's subfolder where extraction saves the source book's pictures
BOOK_IMAGES_SUBFOLDER = 'images'
#: where the source EPUB's pictures are copied when the output folder has none of its own (inside Interactive_Images)
BOOK_IMAGES_CACHE = 'book_images'
#: references.json: the picture the "Book's own image" art style uses (relative to the output folder)
STYLE_BOOK_KEY = 'style_book'


def _book_image_sort(path):
    name = os.path.basename(path).lower()
    return (0 if 'cover' in name else 1, name)


def book_images(output_dir):
    """The pictures of the book's own source file (PNG / JPEG / WebP, the cover first), as absolute paths: the ones
    extraction saved in the output folder's ``images`` folder, else the source EPUB's pictures copied into
    ``Interactive_Images/book_images``. Glossarion's own Interactive Images are never listed. [] when there are none."""
    if not output_dir:
        return []

    def listed(folder):
        try:
            names = os.listdir(folder)
        except OSError:
            return []
        paths = [os.path.join(folder, name) for name in names
                 if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS and not GENERATED_IMAGE_RE.match(name)
                 and os.path.isfile(os.path.join(folder, name))]
        return sorted(paths, key=_book_image_sort)

    found = listed(os.path.join(output_dir, BOOK_IMAGES_SUBFOLDER))
    if found:
        return found
    cache = os.path.join(interactive_dir(output_dir), BOOK_IMAGES_CACHE)
    found = listed(cache)
    if found:
        return found
    try:
        import zipfile
        from interactive_images_progress_core import book_source_epub
        from library_covers import epub_image_members

        source = book_source_epub(output_dir)
        if not source:
            return []
        with zipfile.ZipFile(source, 'r') as zf:
            members = [name for name in epub_image_members(zf) if not is_interactive_image_src(name)
                       and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS]
            if not members:
                return []
            os.makedirs(cache, exist_ok=True)
            used = set()
            for member in members:
                base = os.path.basename(member) or 'image'
                stem, ext = os.path.splitext(base)
                name, k = base, 1
                while name.lower() in used:
                    k += 1
                    name = f"{stem}_{k}{ext}"
                used.add(name.lower())
                with zf.open(member) as src, open(os.path.join(cache, name), 'wb') as dst:
                    shutil.copyfileobj(src, dst)
    except Exception:
        return []
    return listed(cache)


def book_style_image(output_dir, refs=None):
    """The picture the "Book's own image" art style uses for this book: the one picked (``references.json``
    ``style_book``) while it exists, else the book's first picture (its cover when it has one); None when the book
    has no pictures of its own."""
    if not output_dir:
        return None
    rel = (refs if refs is not None else load_references(output_dir)).get(STYLE_BOOK_KEY)
    if rel:
        path = os.path.normpath(os.path.join(output_dir, rel))
        if os.path.isfile(path):
            return path
    images = book_images(output_dir)
    return images[0] if images else None


def set_book_style_image(output_dir, refs, path):
    """Remember ``path`` (one of :func:`book_images`) as this book's "Book's own image" art style (``refs`` mutated)."""
    refs[STYLE_BOOK_KEY] = os.path.relpath(path, output_dir).replace('\\', '/')


#: references.json: the picture the "Generated image" art style uses (relative to the output folder)
STYLE_GENERATED_KEY = 'style_generated'
#: references.json: how many turns of the expanded references were given out (:func:`take_style_references`)
STYLE_TURN_KEY = 'style_turn'


def generated_style_images(output_dir, refs=None):
    """The pictures the "Generated image" art style can be: the ones Replace art › From generated images… lists
    (:func:`interactive_images_progress_core.generated_pictures`: chapter pictures, then drawn sheets), as gallery
    items; [] without a book."""
    if not output_dir:
        return []
    from interactive_images_progress_core import generated_pictures
    return generated_pictures(output_dir, refs)


def generated_style_image(output_dir, refs=None):
    """The picture the "Generated image" art style uses for this book: the one picked (``references.json``
    ``style_generated``) while it exists, else the book's first generated picture; None when it has none."""
    if not output_dir:
        return None
    refs = refs if refs is not None else load_references(output_dir)
    rel = refs.get(STYLE_GENERATED_KEY)
    if rel:
        path = os.path.normpath(os.path.join(output_dir, rel))
        if os.path.isfile(path):
            return path
    items = generated_style_images(output_dir, refs)
    return items[0].path if items else None


def set_generated_style_image(output_dir, refs, path):
    """Remember ``path`` (one of :func:`generated_style_images`) as this book's "Generated image" art style (``refs``
    mutated)."""
    refs[STYLE_GENERATED_KEY] = os.path.relpath(path, output_dir).replace('\\', '/')


#: Who wrote a profile: ``auto`` (the profile prompt's reply) or ``edited`` (the user; auto generation never
#: overwrites it).
PROFILE_SOURCES = ('auto', 'edited')


def lookup_name(mapping, name):
    """The key of ``mapping`` that is ``name`` (exact, then case-insensitive), else None."""
    if name in mapping:
        return name
    folded = str(name or '').casefold()
    for key in mapping:
        if key.casefold() == folded:
            return key
    return None


def get_profile(refs, name):
    """``{'text', 'source', 'updated'}`` of a character's profile, or None (no profile or an empty one)."""
    profiles = (refs or {}).get('profiles') or {}
    key = lookup_name(profiles, name)
    value = profiles.get(key) if key is not None else None
    return dict(value) if value and str(value.get('text', '')).strip() else None


def profile_text(refs, name):
    profile = get_profile(refs, name)
    return str(profile['text']).strip() if profile else ''


#: the word the default profile prompt asks for where the passages give no appearance detail
UNSPECIFIED = 'unspecified'
#: other answers small models give for the same thing
_UNSPECIFIED_WORDS = {UNSPECIFIED, 'not specified', 'unknown', 'not mentioned', 'not given', 'not described',
                      'undescribed', 'n/a', 'na', ''}
#: appearance details the reference picture does not draw (the outfits worn now and then)
_NOT_DRAWN = {'other_outfits'}
#: appearance details that alone do not tell an illustrator how someone looks
_NOT_LOOKS = {'age'} | _NOT_DRAWN


def parse_profile_json(text):
    """The ``{"appearance": {...}, "comment": ...}`` object of a JSON profile (a code fence and words around the
    object are allowed), or None for a prose profile or broken JSON."""
    text = str(text or '').strip()
    if '{' not in text:
        return None
    start, end = text.find('{'), text.rfind('}')
    if end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not isinstance(value, dict) or not isinstance(value.get('appearance'), dict):
        return None
    return value


def _detail_text(value):
    if isinstance(value, (list, tuple)):
        return ', '.join(t for t in (_detail_text(v) for v in value) if t)
    if isinstance(value, dict):
        return '; '.join(f"{k}: {t}" for k, t in ((k, _detail_text(v)) for k, v in value.items()) if t)
    text = _norm_space('' if value is None else str(value))
    return '' if text.strip(' .').casefold() in _UNSPECIFIED_WORDS else text


def normalize_profile_reply(reply):
    """The profile to store from the text model's reply: a JSON reply indented (one detail per line on the card),
    anything else as it came."""
    value = parse_profile_json(reply)
    if value is None:
        return str(reply or '').strip()
    return json.dumps(value, ensure_ascii=False, indent=2)


def appearance_unspecified(text):
    """True for a JSON profile whose every appearance detail but the age is unspecified (the passages describe no
    looks); a prose profile is never counted as one."""
    value = parse_profile_json(text)
    if value is None:
        return False
    if any(_detail_text(v) for k, v in value['appearance'].items() if str(k).strip().casefold() not in _NOT_LOOKS):
        return False
    if _is_outfits_shape(value):
        # the outfits shape: the usual outfit and the accessories are looks too ("unspecified" counts as nothing)
        info = profile_outfits(text)
        usual = info['outfits'][:1]
        return not (any(_outfit_text(outfit) for outfit in usual) or info['accessories'])
    return True


def _label(key):
    return str(key).replace('_', ' ').strip().capitalize()


def profile_prompt_text(text, outfits=True):
    """A profile as the image prompts get it: a JSON profile as "Hair: ...; Eyes: ..." without the unspecified
    details and without ``other_outfits`` (a picture shows one outfit: the usual one; the comment is for you, not
    the image model; '' when no detail is given); a prose profile as it is.

    The outfits shape adds its usual outfit (``Outfits``: the first one) and the accessories worn with it
    (``Accessories``). ``outfits=False`` leaves every outfit and accessory out (a reference sheet's request: its
    ``{sheet_outfit}`` says what that sheet wears)."""
    value = parse_profile_json(text)
    if value is None:
        return str(text or '').strip()
    parts = []
    for key, detail in value['appearance'].items():
        folded = str(key).strip().casefold()
        if folded in _NOT_DRAWN or (not outfits and folded in _OLD_OUTFIT_KEYS):
            continue
        detail = _detail_text(detail)
        if detail:
            parts.append(f"{_label(key)}: {detail}")
    if outfits and _is_outfits_shape(value):
        info = profile_outfits(text)
        if info['outfits']:
            usual = info['outfits'][0]
            if _outfit_text(usual):
                parts.append(f"{_label('outfits')}: {_outfit_text(usual)}")
            worn = _outfit_accessories(info, 0)
            if worn:
                parts.append(f"{_label('accessories')}: {', '.join(worn)}")
    return '; '.join(parts)


# ---------------------------------------------------------------------------------------------
# Outfits and reference sheets: one sheet per outfit / accessory variant of a character
# ---------------------------------------------------------------------------------------------

#: the appearance details of the older profile shape that describe clothes and accessories (a reference sheet's
#: request leaves them to ``{sheet_outfit}``)
_OLD_OUTFIT_KEYS = {'usual_outfit', 'clothing', 'other_outfits', 'accessories'}


def _is_outfits_shape(value):
    return isinstance(value, dict) and (isinstance(value.get('outfits'), list)
                                        or isinstance(value.get('accessories'), list))


def _items(value):
    """A list of accessory names from a list or one string (each once, unspecified ones dropped)."""
    values = value if isinstance(value, (list, tuple)) else [value]
    out = []
    for item in values:
        text = _detail_text(item.get('item') if isinstance(item, dict) else item)
        if text and all(_norm_match(text) != _norm_match(o) for o in out):
            out.append(text)
    return out


def profile_outfits(text):
    """The outfits and accessories of a profile: ``{'outfits': [{'name', 'clothes', 'shoes', 'accessories',
    'when'}], 'accessories': [{'item', 'worn_on', 'when'}]}`` ("unspecified" is nothing; an outfit with nothing
    given is left out). The older shape (``usual_outfit`` or ``clothing``, ``other_outfits`` and ``accessories``
    strings) reads as one outfit with one accessory (its whole text) worn with it; a prose profile has none."""
    value = parse_profile_json(text)
    out = {'outfits': [], 'accessories': []}
    if value is None:
        return out
    if _is_outfits_shape(value):
        for raw in value.get('accessories') or ():
            if isinstance(raw, dict):
                item = _detail_text(raw.get('item'))
                worn_on, when = _detail_text(raw.get('worn_on')), _detail_text(raw.get('when'))
            else:
                item, worn_on, when = _detail_text(raw), '', ''
            if item and all(_norm_match(item) != _norm_match(a['item']) for a in out['accessories']):
                out['accessories'].append({'item': item, 'worn_on': worn_on, 'when': when})
        for raw in value.get('outfits') or ():
            if not isinstance(raw, dict):
                raw = {'clothes': raw}
            outfit = {'name': _detail_text(raw.get('name')), 'clothes': _detail_text(raw.get('clothes')),
                      'shoes': _detail_text(raw.get('shoes')), 'accessories': _items(raw.get('accessories') or []),
                      'when': _detail_text(raw.get('when'))}
            if outfit['clothes'] or outfit['shoes'] or outfit['accessories']:
                out['outfits'].append(outfit)
        return out
    appearance = {str(k).strip().casefold(): v for k, v in value['appearance'].items()}
    clothes = _detail_text(appearance.get('usual_outfit', appearance.get('clothing')))
    worn = _items(appearance.get('accessories'))
    out['accessories'] = [{'item': item, 'worn_on': '', 'when': ''} for item in worn]
    if clothes or worn:
        out['outfits'].append({'name': '', 'clothes': clothes, 'shoes': '', 'accessories': list(worn), 'when': ''})
    return out


def _outfit_text(outfit):
    """``{outfit}``: the outfit's clothes and shoes ("<clothes>, <shoes>", the unspecified parts dropped)."""
    return ', '.join(part for part in ((outfit or {}).get('clothes'), (outfit or {}).get('shoes')) if part)


def _outfit_accessories(info, index):
    """The accessories worn with outfit ``index`` (the usual one also gets the accessories no outfit names)."""
    outfits = info['outfits']
    items = list(outfits[index]['accessories']) if index < len(outfits) else []
    if index == 0:
        named = {_norm_match(item) for outfit in outfits for item in outfit['accessories']}
        items += [acc['item'] for acc in info['accessories'] if _norm_match(acc['item']) not in named]
    return items


def _join_items(items):
    """``{accessories}``: the items joined with ", " and " and "."""
    items = list(items)
    if len(items) <= 1:
        return ''.join(items)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def sheet_plan(text, max_sheets=None):
    """The reference sheets of a character's profile, in drawing order: ``[{'id', 'outfit' (the outfit dict),
    'outfit_text', 'accessories' (the items worn), 'parent' (the id of the sheet it is drawn from; None = the
    first sheet, drawn from the Art style reference), 'label', 'any_accessories'}]``.

    1. the usual outfit (the first), no accessories; 2. the usual outfit with all its accessories that do not
    clash (two clash when they are worn on the same body part) -- from sheet 1; 3. each other outfit, no
    accessories -- from sheet 1; 4. the outfits that differ from an earlier one only in the shoes -- from that
    outfit's sheet; 5. the other choices of clashing accessories, then the other outfits with their accessories --
    from that outfit's sheet. An outfit with no clothes and no shoes given is the usual outfit (no sheet of its
    own; its accessories are drawn on the usual outfit). A sheet identical to an earlier one is skipped; a character with one outfit and no
    accessories (or no outfit at all: a prose profile) has one sheet. ``max_sheets`` cuts the list (the parents
    come first, so they stay)."""
    info = profile_outfits(text)
    outfits = info['outfits'] or [{'name': '', 'clothes': '', 'shoes': '', 'accessories': [], 'when': ''}]
    worn_on = {_norm_match(acc['item']): _norm_match(acc['worn_on']) for acc in info['accessories']}
    any_accessories = bool(info['accessories']) or any(outfit['accessories'] for outfit in outfits)
    sheets, ids = [], {}

    def add(index, items, parent):
        outfit = outfits[index]
        # an outfit whose clothes and shoes the profile does not give ("unspecified": it is known only by when it is
        # worn) has nothing of its own to draw: it is the usual outfit, so it adds no sheet of its own, and its
        # accessories are drawn on the usual outfit
        outfit_text = _outfit_text(outfit) or _outfit_text(outfits[0])
        key = (_norm_match(outfit_text), tuple(sorted(_norm_match(item) for item in items)))
        if key in ids:
            return ids[key]
        sheet_id = (key[0] or '-') + ''.join('+' + part for part in key[1])
        title = outfit['name'] or outfit_text
        label = ' + '.join(part for part in (title, ', '.join(items)) if part)
        sheets.append({'id': sheet_id, 'outfit': dict(outfit), 'outfit_text': outfit_text, 'accessories': list(items),
                       'parent': parent, 'label': label, 'any_accessories': any_accessories})
        ids[key] = sheet_id
        return sheet_id

    def choose(items):
        """(the items worn together: each body part once, in order; [(an item left out, the one it clashed with)])"""
        chosen, left, taken = [], [], {}
        for item in items:
            part = worn_on.get(_norm_match(item), '')
            if part and part in taken:
                left.append((item, taken[part]))
                continue
            if part:
                taken[part] = item
            chosen.append(item)
        return chosen, left

    def variants(index, bare):
        chosen, left = choose(_outfit_accessories(info, index))
        out = [(chosen, bare)] if chosen else []
        for item, clashed in left:
            out.append(([item if worn == clashed else worn for worn in chosen], bare))
        return out

    bare = {0: add(0, [], None)}
    first = variants(0, bare[0])
    if first:
        add(0, first[0][0], bare[0])
    base = {}
    for index in range(1, len(outfits)):
        clothes = _norm_match(outfits[index]['clothes'])
        for earlier in range(index):
            if clothes and _norm_match(outfits[earlier]['clothes']) == clothes and earlier not in base and \
                    _norm_match(outfits[earlier]['shoes']) != _norm_match(outfits[index]['shoes']):
                base[index] = earlier
                break
    for index in range(1, len(outfits)):
        if index not in base:
            bare[index] = add(index, [], bare[0]) if _outfit_text(outfits[index]) else bare[0]
    for index in range(1, len(outfits)):
        if index in base:
            bare[index] = add(index, [], bare[base[index]])
    for items, parent in first[1:]:
        add(0, items, parent)
    for index in range(1, len(outfits)):
        for items, parent in variants(index, bare[index]):
            add(index, items, parent)
    if max_sheets is not None:
        sheets = sheets[:max(1, int(max_sheets))]
    return sheets


def sheet_outfit_text(settings, sheet):
    """``{sheet_outfit}``: what one sheet wears, from the ``sheet_outfit_bare`` / ``sheet_outfit_with`` placeholder
    texts (``{outfit}``, ``{accessories}``); '' (its line removed) when the profile gives no outfit and no
    accessory (a prose profile: the request it sent before)."""
    if not sheet:
        return ''
    # the outfit's own closing full stop goes: the placeholder text goes on after it ("..., wearing a mask.")
    outfit, items = (sheet.get('outfit_text') or '').rstrip(' .'), list(sheet.get('accessories') or ())
    if not outfit and not items and not sheet.get('any_accessories'):
        return ''
    name = 'sheet_outfit_with' if items else 'sheet_outfit_bare'
    text = fill_placeholders(placeholder_text(settings, name), {'outfit': outfit, 'accessories': _join_items(items)})
    return text.strip() if outfit else text.strip().lstrip(',;: ').strip()


#: ``references.json`` key of the reference sheets Glossarion drew: ``{relative path: {'id', 'label', 'order'}}``
#: (``id``: the sheet of :func:`sheet_plan`; ``order``: its place in the plan). A drawn picture without an entry
#: (drawn before there were several sheets) is the first sheet.
SHEETS_KEY = 'sheets'


def sheet_info(refs, rel):
    """The stored sheet entry of a drawn picture, or None."""
    return ((refs or {}).get(SHEETS_KEY) or {}).get(rel)


def record_sheet(refs, rel, sheet, order, parent=None):
    """Remember that the drawn picture ``rel`` is ``sheet`` (``refs`` mutated), drawn from the sheet ``parent`` (an id;
    None = the plan's parent of ``sheet``)."""
    refs.setdefault(SHEETS_KEY, {})[rel] = {'id': sheet['id'], 'label': sheet.get('label') or '', 'order': int(order),
                                            'parent': parent if parent is not None else sheet.get('parent')}


def drawn_sheet_ids(refs, name, plan=None):
    """``{sheet id: relative path}`` of the sheets of ``name`` on hand; a drawn picture without a sheet entry is
    the plan's first sheet (``plan``, else the id '')."""
    _user, drawn = character_images(refs, name)
    first = plan[0]['id'] if plan else ''
    out = {}
    for rel in drawn:
        info = sheet_info(refs, rel)
        out.setdefault(info['id'] if info else first, rel)
    return out


def has_drawn_art(refs, name):
    """Whether Glossarion drew a picture of ``name`` (any reference sheet, or a picture drawn before there were
    several sheets). The user's own images do not count."""
    return bool(character_images(refs, name)[1])


def planned_drawn_sheets(refs, name, plan):
    """``{sheet id: relative path}`` of the sheets of ``plan`` on hand (:func:`drawn_sheet_ids`). When the plan's
    first sheet has no picture but the character has a drawn first sheet (its entry's order is 0, or it was drawn
    before there were several sheets), that picture is the first sheet: a profile edited after the first sheet was
    drawn keeps it (Add additional art never redraws it)."""
    have = drawn_sheet_ids(refs, name, plan)
    if plan and plan[0]['id'] not in have:
        _user, drawn = character_images(refs, name)
        for rel in drawn:
            info = sheet_info(refs, rel)
            if info is None or not info.get('order'):
                have[plan[0]['id']] = rel
                break
    return have


def _sheet_cap(settings):
    """Reference sheets per character from ``settings`` (an :class:`InteractiveImagesSettings` or the number)."""
    return coerce_setting('interactive_images_reference_sheets', getattr(settings, 'reference_sheets', settings))


def missing_sheets(refs, name, settings):
    """The reference sheets the profile of ``name`` plans (:func:`sheet_plan`, up to Reference sheets per character;
    ``settings``: the settings or that number) that have no drawn picture yet, in drawing order. A character
    without drawn art gets its whole plan."""
    plan = sheet_plan(profile_text(refs, name), _sheet_cap(settings))
    have = planned_drawn_sheets(refs, name, plan)
    return [sheet for sheet in plan if sheet['id'] not in have]


#: the ids of the sheets **Add additional art** draws once every planned sheet is there (``extra#1``, ``extra#2``, ...)
EXTRA_SHEET = 'extra#'
#: the parent id of such a sheet drawn from a picture that is not a drawn sheet (your own image): this + its path
PICTURE_PARENT = 'picture:'


def planned_additions(refs, name, settings):
    """The planned sheets of ``name`` not drawn yet (:func:`missing_sheets`) when it has a drawn sheet of the plan;
    empty otherwise (Generate art draws the whole plan then)."""
    drawn = character_images(refs, name)[1]
    if all(((sheet_info(refs, rel) or {}).get('id') or '').startswith(EXTRA_SHEET) for rel in drawn):
        return []
    return missing_sheets(refs, name, settings)


def additional_sheets(refs, name, settings):
    """What **Add additional art** draws for ``name``: the planned sheets not drawn yet (:func:`planned_additions`),
    else one more (:func:`extra_sheet`). Empty for a character without any picture (Generate art). The automatic paths
    (Auto at run start, Generate all missing, a run) never add sheets to a character with art."""
    return planned_additions(refs, name, settings) or extra_sheet(refs, name)


def extra_sheet(refs, name):
    """``[one more reference sheet of name]`` (no outfit text; ``'order'``: its place), drawn from the character's
    first drawn sheet, else its first picture; [] without a picture."""
    pictures = character_pictures(refs, name)
    if not pictures:
        return []
    drawn = [rel for rel, by_glossarion in pictures if by_glossarion]
    infos = [sheet_info(refs, rel) or {} for rel in drawn]
    ids = {info.get('id') for info in infos}
    number = next(n for n in range(1, len(ids) + 2) if f'{EXTRA_SHEET}{n}' not in ids)
    plan = sheet_plan(profile_text(refs, name))
    order = max([len(plan) - 1] + [int(info.get('order') or 0) for info in infos]) + 1
    parent = (infos[0].get('id') or plan[0]['id']) if drawn else PICTURE_PARENT + pictures[0][0]
    return [{'id': f'{EXTRA_SHEET}{number}', 'outfit': {}, 'outfit_text': '', 'accessories': [], 'parent': parent,
             'label': '', 'any_accessories': False, 'order': order}]


def created_sheets(refs, name):
    """The reference sheets **Create reference sheet…** made of ``name``'s own pictures (:data:`PICTURE_SHEET_NAME`):
    Regenerate art replaces them like the sheets Glossarion drew from the profile."""
    return [rel for rel in character_images(refs, name)[0] if picture_name(refs, rel) == PICTURE_SHEET_NAME]


def has_sheets(refs, name):
    """Whether **Regenerate art** has something to replace: a drawn picture or a created sheet."""
    return has_drawn_art(refs, name) or bool(created_sheets(refs, name))


#: the card button that draws :func:`additional_sheets`, and its ``build_character_references`` step
ADDITIONAL_ART_LABEL = "Add additional art"
ADDITIONAL_ART_STEP = 'additional_art'


def additional_art_tooltip(count):
    """The **Add additional art** tooltip: ``count`` planned sheets to draw (:func:`planned_additions`), else one
    more."""
    if count > 0:
        noun = "sheet" if count == 1 else "sheets"
        return (f"Draw the {count} more reference {noun} this profile plans (outfits and accessories), from the "
                f"first sheet.")
    return "Draw one more reference sheet of this character and add it; the pictures on the card stay."


def profile_state_text(profile):
    """The card's profile line: who wrote it, and whether it describes no appearance."""
    if not profile:
        return "no profile"
    text = "profile: edited by you" if profile.get('source') == 'edited' else "profile: written from the chapters"
    if appearance_unspecified(profile.get('text')):
        text += " · no appearance given"
    return text


def set_profile(refs, name, text, source='auto', now=None):
    """Store a character's profile in ``refs`` (mutated). An empty ``text`` removes it. Returns the entry."""
    profiles = refs.setdefault('profiles', {})
    key = lookup_name(profiles, name) or name
    text = str(text or '').strip()
    if not text:
        profiles.pop(key, None)
        return None
    import datetime
    entry = {'text': text, 'source': source if source in PROFILE_SOURCES else 'auto',
             'updated': now or datetime.datetime.now().isoformat(timespec='seconds')}
    profiles[key] = entry
    return dict(entry)


def character_pictures(refs, name):
    """``[(relative path, drawn)]``: every picture of ``name`` in the order its card shows them -- the order you set
    (:data:`PICTURE_ORDER_KEY`, by dragging or Move left / right), else your own images then the sheets Glossarion
    drew in their plan order; a picture added after you set an order comes last."""
    chars = (refs or {}).get('characters') or {}
    key = lookup_name(chars, name)
    paths = list(chars.get(key, [])) if key is not None else []
    drawn = set((refs or {}).get('generated') or ())
    mine = [p for p in paths if p in drawn]
    if (refs or {}).get(SHEETS_KEY):
        mine.sort(key=lambda rel: (sheet_info(refs, rel) or {}).get('order', 0))
    ordered = [p for p in paths if p not in drawn] + mine
    stored = ((refs or {}).get(PICTURE_ORDER_KEY) or {}).get(key) if key is not None else None
    if stored:
        listed = [p for p in dict.fromkeys(stored) if p in paths]
        ordered = listed + [p for p in ordered if p not in listed]
    return [(p, p in drawn) for p in ordered]


def character_images(refs, name):
    """``(user images, generated images)``: the character's reference images split into the ones the user
    added and the ones Glossarion drew (``refs['generated']``), each in the card's order (:func:`character_pictures`:
    the order you set, else the drawn ones in their sheet order)."""
    pictures = character_pictures(refs, name)
    return [p for p, drawn in pictures if not drawn], [p for p, drawn in pictures if drawn]


def remove_generated_images(output_dir, refs, name):
    """Take away the images Glossarion drew for ``name``, the sheets Create reference sheet made included
    (:func:`created_sheets`; the user's own stay; the files go to the art history folder, :func:`retire_picture`);
    returns how many."""
    _user, drawn = character_images(refs, name)
    drawn = drawn + created_sheets(refs, name)
    for rel in drawn:
        retire_picture(output_dir, refs, rel)
    return len(drawn)


def save_references(output_dir, refs):
    from interactive_images_progress_core import write_json_atomic

    os.makedirs(interactive_dir(output_dir), exist_ok=True)
    write_json_atomic(references_path(output_dir), refs)


def _safe_stem(text):
    stem = re.sub(r'[^\w-]+', '_', str(text or '').strip().lower(), flags=re.U).strip('_')
    return stem[:40] or 'ref'


def is_reference_image(path):
    """True when ``path`` decodes as a PNG / JPEG / WebP image (``safe_image.open_image``, the rule for
    images Glossarion did not make itself); the references editors refuse anything else."""
    if os.path.splitext(str(path or ''))[1].lower() not in IMAGE_EXTENSIONS:
        return False
    try:
        from safe_image import open_image
        with open_image(path) as image:
            return bool(image.size)
    except Exception:
        return False


def add_reference_image(output_dir, refs, source, character=None, *, data=None, ext=None):
    """Copy an image into ``Interactive_Images/references/`` and list it under ``character`` (None = an art
    style reference). ``data`` (bytes) replaces reading ``source`` (mobile content URIs). Returns the relative
    path stored in ``refs`` (mutated)."""
    folder = os.path.join(interactive_dir(output_dir), REFERENCES_SUBFOLDER)
    os.makedirs(folder, exist_ok=True)
    ext = (ext or os.path.splitext(str(source or ''))[1] or '.png').lower()
    if ext not in IMAGE_EXTENSIONS:
        ext = '.png'
    stem = _safe_stem(character) if character else 'style'
    kept = os.path.join(folder, HISTORY_SUBFOLDER, stem)   # a name in the art history is never used again
    k = 1
    while os.path.exists(os.path.join(folder, f"{stem}_{k}{ext}")) or os.path.exists(
            os.path.join(kept, f"{stem}_{k}{ext}")):
        k += 1
    target = os.path.join(folder, f"{stem}_{k}{ext}")
    if data is not None:
        with open(target, 'wb') as handle:
            handle.write(data)
    else:
        shutil.copyfile(source, target)
    rel = f"{REFERENCES_SUBFOLDER}/{os.path.basename(target)}"
    if character:
        refs.setdefault('characters', {}).setdefault(character, []).append(rel)
    else:
        refs.setdefault('style', []).append(rel)
    return rel


def add_generated_image(output_dir, refs, character, data, ext='png'):
    """File the picture Glossarion drew (``data`` bytes) as one of ``character``'s reference images, recorded in
    ``refs['generated']`` so it is told apart from the user's own. Returns the relative path."""
    rel = add_reference_image(output_dir, refs, None, character, data=data, ext='.' + str(ext).lstrip('.'))
    refs.setdefault('generated', []).append(rel)
    return rel


#: A character card's Replace art menu (every GUI): ``(choice, label, tooltip)``; the pictures of 'book' are
#: :func:`book_images`, those of 'generated' ``interactive_images_progress_core.generated_pictures``
REPLACE_ART_OWN, REPLACE_ART_BOOK, REPLACE_ART_GENERATED = 'own', 'book', 'generated'
REPLACE_ART_CHOICES = (
    (REPLACE_ART_OWN, "Your own image…", "Pick a picture file of your own"),
    (REPLACE_ART_BOOK, "From the book's images…", "Pick one of the pictures inside the book's own source file"),
    (REPLACE_ART_GENERATED, "From generated images…",
     "Pick one of the pictures Interactive Images already made for this book (the Gallery's chapter pictures and "
     "reference sheets)"),
)
#: why a Replace art choice is off (its menu's note line)
REPLACE_ART_EMPTY = {
    REPLACE_ART_BOOK: "This book has no pictures of its own",
    REPLACE_ART_GENERATED: "No generated images yet",
}
#: the picker's title of each choice ("{name}": the character)
REPLACE_ART_PICKER_TITLES = {
    REPLACE_ART_BOOK: "Replace {name}'s art: the book's images",
    REPLACE_ART_GENERATED: "Replace {name}'s art: generated images",
}


def replace_art_note(empty):
    """The Replace art menu's note: why each choice in ``empty`` (the choices with no pictures) is off, one line
    each in menu order ('' when every choice has pictures)."""
    return "\n".join(REPLACE_ART_EMPTY[choice] for choice, _l, _t in REPLACE_ART_CHOICES
                     if choice in set(empty or ()) and choice in REPLACE_ART_EMPTY)


def replace_art(output_dir, refs, name, paths, on_error=None):
    """**Replace art**: copy ``paths`` in as ``name``'s own pictures; when any was added, the pictures Glossarion drew
    for ``name`` go to the art history (↶ Undo art brings them back; a picked drawn sheet is copied first, so it can
    be one of them). ``on_error(path, exc)`` hears of a file that could not be copied. Returns the added relative
    paths (``refs`` mutated; the caller makes it one art undo step and saves)."""
    added = []
    for path in paths or ():
        try:
            added.append(add_reference_image(output_dir, refs, path, name))
        except OSError as exc:
            if on_error is None:
                raise
            on_error(path, exc)
    if added:
        remove_generated_images(output_dir, refs, name)
    return added


def remove_reference_image(output_dir, refs, rel, *, delete_file=True):
    changed = False
    for name in list(refs.get('characters', {})):
        paths = refs['characters'][name]
        if rel in paths:
            paths.remove(rel)
            changed = True
    if rel in refs.get('style', []):
        refs['style'].remove(rel)
        changed = True
    if rel in refs.get('generated', []):
        refs['generated'].remove(rel)
    if rel in (refs.get(SHEETS_KEY) or {}):
        refs[SHEETS_KEY].pop(rel)
        if not refs[SHEETS_KEY]:
            refs.pop(SHEETS_KEY)
    if rel in (refs.get(PICTURE_NAMES_KEY) or {}):
        refs[PICTURE_NAMES_KEY].pop(rel)
        if not refs[PICTURE_NAMES_KEY]:
            refs.pop(PICTURE_NAMES_KEY)
    for key, rels in list((refs.get(PICTURE_ORDER_KEY) or {}).items()):
        if rel in rels:
            rels[:] = [p for p in rels if p != rel]
            if not rels:
                refs[PICTURE_ORDER_KEY].pop(key)
    if PICTURE_ORDER_KEY in refs and not refs[PICTURE_ORDER_KEY]:
        refs.pop(PICTURE_ORDER_KEY)
    if delete_file and changed:
        try:
            os.remove(os.path.join(interactive_dir(output_dir), rel))
        except OSError:
            pass
    return changed


# ---------------------------------------------------------------------------------------------
# A character's pictures: names, order, sheet parents, delete, and the art undo / redo history
# ---------------------------------------------------------------------------------------------

#: ``references.json``: ``{relative path: the name you gave the picture}`` (Rename sheet…). It replaces the sheet's
#: generated label in the tooltips, the viewer, the gallery and the "Name (label)" reference lines; it stays with the
#: sheet when it is redrawn, and an empty name brings the generated label back
PICTURE_NAMES_KEY = 'picture_names'
#: ``{character: [relative paths]}``: the order you set (drag in the card's picture strip, Move left / right); absent
#: = your own images, then the drawn sheets in their plan order. Sheets sent per character takes the first ones
PICTURE_ORDER_KEY = 'picture_order'
#: ``{character: {sheet id: the sheet id it is drawn from}}``: the parent chosen with Regenerate sheet from… (every
#: later Regenerate sheet and Add additional art of that sheet draws it from there)
SHEET_PARENTS_KEY = 'sheet_parents'
#: ``{character: {'undo': [step], 'redo': [step]}}``; a step is ``{'label', 'time' (ISO), 'state'}``, ``state`` the
#: character's art before the change (:func:`art_state`). Read as the character's art **versions**
#: (:func:`art_versions`): the ``undo`` states (oldest first), the art on the card (the current version), then the
#: ``redo`` states (nearest first) -- ◀ Previous / Next ▶ walk them, a new change is added at the end
ART_HISTORY_KEY = 'art_history'
#: no limit: every version is kept, and the files of every version (owner 2026-12-21: "ensure the logic preserves
#: the versions")
ART_HISTORY_LIMIT = None
#: the art changes that edit the current version instead of making a new one (nothing is replaced or removed)
ART_IN_PLACE_STEPS = ("Rename sheet", "Reorder pictures")
#: ``Interactive_Images/references/history/<character>/``: the pictures an art change replaced or deleted
HISTORY_SUBFOLDER = 'history'

#: the ``steps`` item of a card's **Regenerate sheet** (one drawn sheet redrawn from its parent)
REGENERATE_SHEET_STEP = 'sheet'
REGENERATE_SHEET_LABEL = "Regenerate sheet"
REGENERATE_SHEET_FROM_LABEL = "Regenerate sheet from…"
RENAME_SHEET_LABEL = "Rename sheet…"
DELETE_SHEET_LABEL = "Delete sheet…"
MOVE_LEFT_LABEL = "Move left"
MOVE_RIGHT_LABEL = "Move right"
UNDO_ART_LABEL = "↶ Undo art"
REDO_ART_LABEL = "↷ Redo art"
#: the undo step names of the art changes (the card buttons' tooltips say which one they undo / redo)
ART_STEP_GENERATE = "Generate art"
ART_STEP_REGENERATE = "Regenerate art"
ART_STEP_ADDITIONAL = ADDITIONAL_ART_LABEL
ART_STEP_REPLACE = "Replace art"
ART_STEP_SHEET = "Regenerate sheet"
ART_STEP_DELETE = "Delete sheet"
ART_STEP_REORDER = "Reorder pictures"
ART_STEP_RENAME = "Rename sheet"
ART_STEP_ADD_OWN = "Add own image"
ART_STEP_CREATE_SHEET = "Create reference sheet"
#: **Create reference sheet…** on a character's own picture (its menu, the viewer, and after Replace art)
PICTURE_SHEET_LABEL = "📋 Create reference sheet…"
PICTURE_SHEET_TIP = "Draw a reference sheet from this picture; it takes the picture's place (◀ Previous brings it back)"
PICTURE_SHEET_TITLE = "Create reference sheet"
#: the crop dialog's hint after the question was answered with Yes
PICTURE_SHEET_CROP_HINT = "Crop the picture first, or keep all of it."
#: the picture name of a sheet made this way
PICTURE_SHEET_NAME = "Reference sheet"
#: the longest picture name kept
MAX_PICTURE_NAME = 120


def _char_key(refs, name):
    """The ``characters`` key of ``name`` (its spelling there), else the name as typed."""
    key = lookup_name((refs or {}).get('characters') or {}, name)
    return key if key is not None else _norm_space(name)


def picture_name(refs, rel):
    """The name you gave the picture ``rel`` ('' = none)."""
    return ((refs or {}).get(PICTURE_NAMES_KEY) or {}).get(rel, '')


def picture_label(refs, rel):
    """The picture's label: the name you gave it, else its sheet's generated label (outfit and accessories); ''
    for your own image or a picture drawn before there were sheets."""
    return picture_name(refs, rel) or (sheet_info(refs, rel) or {}).get('label') or ''


def picture_display_label(refs, rel):
    """:func:`picture_label`, else "reference sheet" (a drawn picture) or "your image" (the viewer and gallery)."""
    label = picture_label(refs, rel)
    if label:
        return label
    return "reference sheet" if rel in set((refs or {}).get('generated') or ()) else "your image"


def picture_caption(refs, name, rel):
    """A gallery tile: ``<character> (<label>)``."""
    return f"{name} ({picture_display_label(refs, rel)})"


def picture_title(refs, name, rel, index=None, count=None):
    """The viewer's title: ``<character> — <label> (n / m)``."""
    text = f"{name} — {picture_display_label(refs, rel)}"
    return text + (f" ({index} / {count})" if index is not None and count else '')


def rename_picture(refs, rel, text):
    """Give the picture ``rel`` your own name (``text``; spaces collapsed, at most :data:`MAX_PICTURE_NAME`
    characters); an empty text removes it (the generated label is back). Returns the label now shown."""
    text = ' '.join(str(text or '').split())[:MAX_PICTURE_NAME]
    names = refs.setdefault(PICTURE_NAMES_KEY, {})
    if text:
        names[rel] = text
    else:
        names.pop(rel, None)
    if not names:
        refs.pop(PICTURE_NAMES_KEY, None)
    return picture_label(refs, rel)


def set_picture_order(refs, name, rels):
    """Store the card order of ``name``'s pictures (``rels``; a picture left out keeps its place after them).
    Returns True when the order changed. Parents and sheet entries are untouched."""
    current = [rel for rel, _drawn in character_pictures(refs, name)]
    wanted = [rel for rel in dict.fromkeys(rels or ()) if rel in current]
    wanted += [rel for rel in current if rel not in wanted]
    if wanted == current:
        return False
    refs.setdefault(PICTURE_ORDER_KEY, {})[_char_key(refs, name)] = wanted
    return True


def replace_picture(refs, name, old, new):
    """The picture ``new`` (a redraw of ``old``) takes ``old``'s place in the order you set and its name."""
    key = _char_key(refs, name)
    order = (refs.get(PICTURE_ORDER_KEY) or {}).get(key)
    if order and old in order:
        order[:] = [p for p in order if p != new]
        order[order.index(old)] = new
    names = refs.get(PICTURE_NAMES_KEY) or {}
    if old in names:
        names[new] = names.pop(old)


def place_picture_sheets(output_dir, refs, name, sheets, now=None):
    """**Create reference sheet** on pictures of ``name``: each drawn sheet (``sheets``: ``[(picture, data, ext)]``)
    takes its picture's place on the card, all of them as one art version (◀ Previous brings the pictures back). A
    sheet is the character's own picture, named :data:`PICTURE_SHEET_NAME`; only Regenerate art replaces it. A
    picture that is no longer on the card (removed, or another version was picked): its sheet is filed as a version at
    the end, not the current one. Returns ``[(sheet's relative path, took the picture's place)]`` in order (``refs``
    mutated; the caller saves)."""
    key = _char_key(refs, name)
    placed = {}

    def place():
        for rel, data, ext in sheets:
            paths = (refs.get('characters') or {}).get(key) or []
            if rel not in paths or rel in placed:
                continue
            shown = [p for p, _drawn in character_pictures(refs, key)]
            index = paths.index(rel)
            new = add_reference_image(output_dir, refs, None, key, data=data, ext='.' + str(ext).lstrip('.'))
            paths.insert(index, paths.pop())
            retire_picture(output_dir, refs, rel, key)
            set_picture_order(refs, key, [new if p == rel else p for p in shown])
            rename_picture(refs, new, PICTURE_SHEET_NAME)
            placed[rel] = new
    art_change(output_dir, refs, key, ART_STEP_CREATE_SHEET, place, now)
    apart = {'characters': {}}
    out = []
    for rel, data, ext in sheets:
        if rel in placed:
            out.append((placed[rel], True))
            continue
        new = add_reference_image(output_dir, apart, None, key, data=data, ext='.' + str(ext).lstrip('.'))
        rename_picture(apart, new, PICTURE_SHEET_NAME)
        out.append((new, False))
    if apart['characters']:
        add_art_version(output_dir, refs, key, art_state(apart, key), ART_STEP_CREATE_SHEET, now)
    return out


def can_move_picture(refs, name, rel, delta):
    """Whether Move left (``delta`` -1) / Move right (+1) moves ``rel``."""
    order = [p for p, _drawn in character_pictures(refs, name)]
    if rel not in order:
        return False
    return 0 <= order.index(rel) + int(delta) < len(order)


def move_picture(refs, name, rel, delta):
    """Move ``rel`` ``delta`` places in its card's order (Move left -1 / right +1). Returns True when it moved."""
    order = [p for p, _drawn in character_pictures(refs, name)]
    if not can_move_picture(refs, name, rel, delta):
        return False
    index = order.index(rel)
    order.insert(index + int(delta), order.pop(index))
    return set_picture_order(refs, name, order)


def _sheet_graph(refs, name):
    """``(plan, {drawn picture: sheet id}, {sheet id: parent sheet id or None})``: the profile's whole plan
    (:func:`sheet_plan`, uncapped), the drawn sheets' ids (:func:`planned_drawn_sheets`; another drawn picture by its
    entry) and the parents -- the plan's, a drawn sheet's recorded one, then the ones you chose (never for the first
    sheet, the one drawn from the art style)."""
    plan = sheet_plan(profile_text(refs, name))
    ids = {rel: sheet_id for sheet_id, rel in planned_drawn_sheets(refs, name, plan).items()}
    first = plan[0]['id'] if plan else ''
    parents = {sheet['id']: sheet['parent'] for sheet in plan}
    for rel in character_images(refs, name)[1]:
        info = sheet_info(refs, rel)
        sheet_id = ids.setdefault(rel, info['id'] if info else first)
        if sheet_id not in parents:
            parents[sheet_id] = info.get('parent') if info else None
    chosen = ((refs or {}).get(SHEET_PARENTS_KEY) or {}).get(_char_key(refs, name)) or {}
    for sheet_id, parent in chosen.items():
        if parents.get(sheet_id) is not None and parent in parents and parent != sheet_id:
            parents[sheet_id] = parent
    return plan, ids, parents


def _reaches(parents, start, target):
    """Whether following the parents up from ``start`` reaches ``target`` (``start`` itself counts)."""
    seen, current = set(), start
    while current is not None and current not in seen:
        if current == target:
            return True
        seen.add(current)
        current = parents.get(current)
    return False


def picture_sheet_id(refs, name, rel):
    """The sheet id of a drawn picture of ``name`` (None for your own image)."""
    return _sheet_graph(refs, name)[1].get(rel)


def is_first_sheet(refs, name, rel):
    """Whether the drawn picture ``rel`` is the sheet drawn from the art style (it has no parent sheet)."""
    _plan, ids, parents = _sheet_graph(refs, name)
    return rel in ids and parents.get(ids[rel]) is None


def sheet_parent_picture(refs, name, rel):
    """The drawn picture ``rel`` is drawn from (its parent sheet's picture), or None (the first sheet, or the parent is
    not on hand)."""
    _plan, ids, parents = _sheet_graph(refs, name)
    parent = parents.get(ids.get(rel))
    if parent is None:
        return None
    return next((other for other, sheet_id in ids.items() if sheet_id == parent and other != rel), None)


def sheet_parent_choices(refs, name, rel):
    """``[(picture, label)]``: what **Regenerate sheet from…** offers for the drawn sheet ``rel`` -- the character's
    other drawn sheets in card order, without the ones drawn from ``rel`` (directly or further down: a cycle). Empty
    for the first sheet (drawn from the art style) and for your own image."""
    _plan, ids, parents = _sheet_graph(refs, name)
    sheet_id = ids.get(rel)
    if sheet_id is None or parents.get(sheet_id) is None:
        return []
    out = []
    for other, drawn in character_pictures(refs, name):
        other_id = ids.get(other)
        if not drawn or other == rel or other_id is None or other_id == sheet_id or _reaches(parents, other_id,
                                                                                           sheet_id):
            continue
        out.append((other, picture_display_label(refs, other)))
    return out


def set_sheet_parent(refs, name, rel, parent_rel):
    """Make the drawn sheet ``parent_rel`` the parent of the drawn sheet ``rel`` (stored, :data:`SHEET_PARENTS_KEY`).
    Raises ValueError when :func:`sheet_parent_choices` does not offer it (the first sheet, a cycle, not a drawn
    sheet of ``name``). Returns the parent's sheet id."""
    if parent_rel not in [other for other, _label in sheet_parent_choices(refs, name, rel)]:
        raise ValueError(f"{parent_rel} cannot be the sheet {rel} is drawn from")
    _plan, ids, _parents = _sheet_graph(refs, name)
    refs.setdefault(SHEET_PARENTS_KEY, {}).setdefault(_char_key(refs, name), {})[ids[rel]] = ids[parent_rel]
    info = sheet_info(refs, rel)
    if info is not None:
        info['parent'] = ids[parent_rel]
    return ids[parent_rel]


def sheet_parents(refs, name):
    """``{sheet id: parent sheet id or None}`` of ``name``'s sheets, the chosen parents applied (the runner)."""
    return _sheet_graph(refs, name)[2]


def sheet_for_picture(refs, name, rel):
    """``(sheet, order)`` of the drawn picture ``rel``: its sheet of the profile's whole plan (:func:`sheet_plan`) with
    its place there, else (a profile edited since) a sheet made from its entry (no outfit text: the request's
    ``{sheet_outfit}`` line is left out). None for your own image."""
    plan, ids, parents = _sheet_graph(refs, name)
    sheet_id = ids.get(rel)
    if sheet_id is None:
        return None
    for index, sheet in enumerate(plan):
        if sheet['id'] == sheet_id:
            return sheet, index
    info = sheet_info(refs, rel) or {}
    return ({'id': sheet_id, 'outfit': {}, 'outfit_text': '', 'accessories': [], 'parent': parents.get(sheet_id),
             'label': info.get('label') or '', 'any_accessories': False}, int(info.get('order') or 0))


def history_dir(output_dir, name):
    """The folder an art change of ``name`` keeps the replaced and deleted pictures in."""
    return os.path.join(interactive_dir(output_dir), REFERENCES_SUBFOLDER, HISTORY_SUBFOLDER, _safe_stem(name))


def _picture_owner(refs, rel):
    for key, paths in ((refs or {}).get('characters') or {}).items():
        if rel in paths:
            return key
    return None


def _move_file(source, folder):
    if not os.path.isfile(source):
        return
    os.makedirs(folder, exist_ok=True)
    try:
        os.replace(source, os.path.join(folder, os.path.basename(source)))
    except OSError:
        pass


def retire_picture(output_dir, refs, rel, name=None):
    """Take the picture ``rel`` off its character (``refs`` mutated, as :func:`remove_reference_image`) and move its
    file into the art history folder (:func:`history_dir`), where undo finds it. Returns whether it was listed."""
    owner = _picture_owner(refs, rel) or name
    changed = remove_reference_image(output_dir, refs, rel, delete_file=False)
    if changed and owner:
        _move_file(os.path.join(interactive_dir(output_dir), rel), history_dir(output_dir, owner))
    return changed


def art_state(refs, name):
    """What an art undo step restores of ``name``: ``{'pictures', 'generated', 'sheets', 'names', 'order',
    'parents'}`` -- the picture list, which of them Glossarion drew, their sheet entries and names, the order you
    set and the parents you chose. JSON-ready (kept in ``references.json``)."""
    refs = refs or {}
    key = _char_key(refs, name)
    paths = list((refs.get('characters') or {}).get(key) or [])
    generated = set(refs.get('generated') or ())
    sheets = refs.get(SHEETS_KEY) or {}
    names = refs.get(PICTURE_NAMES_KEY) or {}
    return {'pictures': paths, 'generated': [p for p in paths if p in generated],
            'sheets': {p: dict(sheets[p]) for p in paths if p in sheets},
            'names': {p: names[p] for p in paths if p in names},
            'order': list((refs.get(PICTURE_ORDER_KEY) or {}).get(key) or []),
            'parents': dict((refs.get(SHEET_PARENTS_KEY) or {}).get(key) or {})}


def _clean_art_state(state):
    def strings(value):
        return [str(v) for v in value if isinstance(v, str)] if isinstance(value, list) else []

    def mapping(value):
        return {str(k): v for k, v in value.items() if isinstance(k, str)} if isinstance(value, dict) else {}
    return {'pictures': strings(state.get('pictures')), 'generated': strings(state.get('generated')),
            'sheets': {k: dict(v) for k, v in mapping(state.get('sheets')).items() if isinstance(v, dict)},
            'names': {k: v for k, v in mapping(state.get('names')).items() if isinstance(v, str)},
            'order': strings(state.get('order')),
            'parents': {k: v for k, v in mapping(state.get('parents')).items() if isinstance(v, str)}}


def _set_or_drop(refs, key, name, value):
    if value:
        refs.setdefault(key, {})[name] = value
    else:
        (refs.get(key) or {}).pop(name, None)
        if key in refs and not refs[key]:
            refs.pop(key)


def _apply_art_state(output_dir, refs, name, state):
    """Make ``name``'s art ``state`` (:func:`art_state`): the pictures it no longer has go to the history folder,
    the ones it has again come back from there."""
    key = _char_key(refs, name)
    current = art_state(refs, key)
    folder = interactive_dir(output_dir)
    kept = history_dir(output_dir, key)
    wanted = set(state['pictures'])
    for rel in current['pictures']:
        if rel not in wanted:
            _move_file(os.path.join(folder, rel), kept)
    root = os.path.join(folder, REFERENCES_SUBFOLDER, HISTORY_SUBFOLDER)
    for rel in state['pictures']:
        target = os.path.join(folder, rel)
        if os.path.exists(target):
            continue
        base = os.path.basename(rel)
        found = os.path.join(kept, base)
        if not os.path.isfile(found) and os.path.isdir(root):
            found = next((os.path.join(root, sub, base) for sub in sorted(os.listdir(root))
                          if os.path.isfile(os.path.join(root, sub, base))), found)
        if os.path.isfile(found):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.replace(found, target)
    refs.setdefault('characters', {})[key] = list(state['pictures'])
    old = set(current['pictures'])
    refs['generated'] = [p for p in refs.get('generated') or () if p not in old] + list(state['generated'])
    for store, part in ((SHEETS_KEY, 'sheets'), (PICTURE_NAMES_KEY, 'names')):
        entries = {p: v for p, v in (refs.get(store) or {}).items() if p not in old}
        entries.update({p: (dict(v) if isinstance(v, dict) else v) for p, v in state[part].items()})
        if entries:
            refs[store] = entries
        else:
            refs.pop(store, None)
    _set_or_drop(refs, PICTURE_ORDER_KEY, key, list(state['order']))
    _set_or_drop(refs, SHEET_PARENTS_KEY, key, dict(state['parents']))


def _now_iso(now=None):
    import datetime
    return now or datetime.datetime.now().isoformat(timespec='seconds')


def _history(refs, name, create=False):
    key = _char_key(refs, name)
    if create:
        return refs.setdefault(ART_HISTORY_KEY, {}).setdefault(key, {'undo': [], 'redo': []})
    return ((refs or {}).get(ART_HISTORY_KEY) or {}).get(key)


def _drop_empty_history(refs, name):
    key = _char_key(refs, name)
    entry = (refs.get(ART_HISTORY_KEY) or {}).get(key)
    if entry is not None and not entry.get('undo') and not entry.get('redo'):
        refs[ART_HISTORY_KEY].pop(key)
        if not refs[ART_HISTORY_KEY]:
            refs.pop(ART_HISTORY_KEY)


def push_art_step(output_dir, refs, name, label, before, now=None):
    """Record an art change of ``name`` as a new version (``label``; ``before`` its :func:`art_state` before the
    change, which stays the version it was): the new art is added at the **end** of the versions and becomes the
    current one -- the later versions (``redo``) are kept, never dropped. A rename or a reorder
    (:data:`ART_IN_PLACE_STEPS`) edits the current version instead. Nothing is recorded when the art did not change.
    Returns True when a version was added."""
    if before == art_state(refs, name) or str(label or '') in ART_IN_PLACE_STEPS:
        return False
    history = _history(refs, name, create=True)
    # 'made' / 'made_time': the change that made a version (its label in the versions list)
    step = {'label': str(label or ''), 'time': _now_iso(now), 'state': before,
            'made': history.get('made', ''), 'made_time': history.get('made_time', '')}
    history['made'], history['made_time'] = str(label or ''), _now_iso(now)
    if before['pictures'] or history['undo'] or history['redo']:   # (no art before: no empty version)
        history['undo'].append(step)
    # the versions after the one that was current stay, in their order, before the new one
    history['undo'].extend(reversed(history['redo']))
    history['redo'] = []
    if ART_HISTORY_LIMIT:
        del history['undo'][:-ART_HISTORY_LIMIT]
    _drop_empty_history(refs, name)
    prune_art_history(output_dir, refs)
    return True


def art_change(output_dir, refs, name, label, change, now=None):
    """Run ``change()`` (it edits ``name``'s art in ``refs``) as one undo step (:func:`push_art_step`); returns what
    ``change`` returned."""
    before = art_state(refs, name)
    result = change()
    push_art_step(output_dir, refs, name, label, before, now)
    return result


def _step_back(output_dir, refs, name, take, give, now=None):
    history = _history(refs, name)
    if not history or not history.get(take):
        return None
    step = history[take].pop()
    current = art_state(refs, name)
    _apply_art_state(output_dir, refs, name, step['state'])
    history[give].append({'label': step['label'], 'time': _now_iso(now), 'state': current,
                          'made': history.get('made', ''), 'made_time': history.get('made_time', '')})
    history['made'], history['made_time'] = step.get('made', ''), step.get('made_time', '')
    if ART_HISTORY_LIMIT:
        del history[give][:-ART_HISTORY_LIMIT]
    _drop_empty_history(refs, name)
    prune_art_history(output_dir, refs)
    return step['label']


def undo_art(output_dir, refs, name, now=None):
    """**↶ Undo art**: put ``name``'s art back as it was before its last art change (pictures, names, order,
    parents); the change can be redone. Returns the step's label, or None when there is nothing to undo."""
    return _step_back(output_dir, refs, name, 'undo', 'redo', now)


def redo_art(output_dir, refs, name, now=None):
    """**↷ Redo art**: make the last undone art change of ``name`` again. Returns its label, or None."""
    return _step_back(output_dir, refs, name, 'redo', 'undo', now)


#: the card's version buttons (every GUI)
PREVIOUS_VERSION_LABEL = "◀ Previous"
NEXT_VERSION_LABEL = "Next ▶"
VIEW_VERSIONS_LABEL = "🖼 View versions"
VIEW_VERSIONS_TIP = "Open the Gallery on this character's art versions; pick one there with Use this version"
USE_VERSION_LABEL = "✔ Use this version"
#: Regenerate art's ▾ menu: how many versions to draw at once (each its own version; in parallel as the image
#: requests allow)
REGENERATE_VERSIONS_LABEL = "Versions to draw"
REGENERATE_VERSIONS_TIP = ("Draw this many new versions of the art at once (in parallel, as Batch mode and the image "
                           "key pool allow); each is kept as its own version, the current one stays until you pick")
#: an input guard only (not a design limit)
MAX_REGENERATE_VERSIONS = 99
#: the gallery's Chapter filter item of one character's versions: ``__versions__|<character>``
GALLERY_VERSIONS_PREFIX = '__versions__|'
#: Gallery › a chapter picture's Regenerate image (every GUI): it is drawn again from its own prompt, ratio and
#: reference images; the old picture is kept as a version (Interactive_Images/picture_versions)
REGENERATE_IMAGE_LABEL = "🔄 Regenerate image"
REGENERATE_IMAGE_TIP = ("Draw this picture again from its own prompt, ratio and reference images; the old picture is "
                        "kept as a version")


def art_versions(refs, name):
    """``name``'s art versions in order: ``[{'index', 'label' (the change that made it), 'time', 'state', 'current'}]``
    -- the ``undo`` states, the art on the card, then the ``redo`` states (an old undo / redo history reads the same
    way: nothing to migrate, no picture lost). One version (the card's art) when there is no history."""
    history = _history(refs, name) or {}
    undo, redo = list(history.get('undo') or ()), list(history.get('redo') or ())
    out = []
    for i, step in enumerate(undo):
        made = step.get('made') or (undo[i - 1]['label'] if i else '')
        out.append({'label': made, 'time': step.get('made_time') or '', 'state': step['state']})
    live_made = history.get('made') or (undo[-1]['label'] if undo else '')
    out.append({'label': live_made, 'time': history.get('made_time') or '', 'state': art_state(refs, name),
                'current': True})
    for step in reversed(redo):
        out.append({'label': step.get('made') or step['label'], 'time': step.get('made_time') or '',
                    'state': step['state']})
    for index, version in enumerate(out):
        version['index'] = index
        version['current'] = bool(version.get('current'))
        version['label'] = version['label'] or "First art"
    return out


def art_version_position(refs, name):
    """``(current index, count)`` of ``name``'s art versions."""
    history = _history(refs, name) or {}
    undo, redo = len(history.get('undo') or ()), len(history.get('redo') or ())
    return undo, undo + 1 + redo


def art_version_text(refs, name):
    """The card's version indicator ("v2 / 5"); '' while there is no art and no other version."""
    index, count = art_version_position(refs, name)
    if count < 2 and not art_state(refs, name)['pictures']:
        return ''
    return f"v{index + 1} / {count}"


def art_version_tooltip(refs, name, delta, today=None):
    """◀ Previous (``delta`` -1) / Next ▶ (+1): which version it shows ("Show v1 (Generate art, 4
    sheets from 21:15)"), or why there is none."""
    index, count = art_version_position(refs, name)
    target = index + int(delta)
    if not 0 <= target < count:
        return "This is the first version" if delta < 0 else "This is the last version"
    version = art_versions(refs, name)[target]
    state = version['state']
    pictures, drawn = len(state['pictures']), len(state['generated'])
    noun = ("sheet" if pictures == 1 else "sheets") if drawn == pictures else (
        "picture" if pictures == 1 else "pictures")
    when = f" from {_time_text(version['time'], today)}" if version['time'] else ''
    what = f"{pictures} {noun}" if pictures else "no pictures"
    return f"Show v{target + 1} ({version['label']}, {what}{when})"


def switch_art_version(output_dir, refs, name, index, now=None):
    """Make version ``index`` of ``name`` the current art (the card's pictures, what the chapter pictures use). No
    version is removed and no file deleted: the pictures of the version left go to the history folder and come back
    when it is picked again. Returns True when the current version changed."""
    current, count = art_version_position(refs, name)
    index = int(index)
    if not 0 <= index < count or index == current:
        return False
    while current != index:
        if _step_back(output_dir, refs, name, 'undo' if index < current else 'redo', 'redo' if index < current
                      else 'undo', now) is None:
            break
        current = art_version_position(refs, name)[0]
    return current == index


def previous_art_version(output_dir, refs, name, now=None):
    """**◀ Previous**. Returns True when it changed."""
    return switch_art_version(output_dir, refs, name, art_version_position(refs, name)[0] - 1, now)


def next_art_version(output_dir, refs, name, now=None):
    """**Next ▶**. Returns True when it changed."""
    return switch_art_version(output_dir, refs, name, art_version_position(refs, name)[0] + 1, now)


def add_art_version(output_dir, refs, name, state, label, now=None):
    """Add ``state`` (an :func:`art_state` whose pictures are on disk, made apart from the card: Regenerate art with
    several versions) as a new version at the end, **not** the current one: its pictures go to the history folder,
    where picking it finds them. Returns its index."""
    state = _clean_art_state(state)
    history = _history(refs, name, create=True)
    folder, kept = interactive_dir(output_dir), history_dir(output_dir, _char_key(refs, name))
    live = set(art_state(refs, name)['pictures'])
    for rel in state['pictures']:
        if rel not in live:
            _move_file(os.path.join(folder, rel), kept)
    when = _now_iso(now)
    history['redo'].insert(0, {'label': str(label or ''), 'time': when, 'state': state, 'made': str(label or ''),
                               'made_time': when})
    return art_version_position(refs, name)[1] - 1


def version_picture_path(output_dir, name, rel):
    """Where the picture ``rel`` of a version of ``name`` is on disk: the card's own file (a name is never used twice),
    else the history folder."""
    folder = interactive_dir(output_dir)
    live = os.path.join(folder, rel)
    if os.path.isfile(live):
        return live
    kept = os.path.join(history_dir(output_dir, name), os.path.basename(rel))
    if os.path.isfile(kept):
        return kept
    root = os.path.join(folder, REFERENCES_SUBFOLDER, HISTORY_SUBFOLDER)
    if os.path.isdir(root):
        for sub in sorted(os.listdir(root)):
            found = os.path.join(root, sub, os.path.basename(rel))
            if os.path.isfile(found):
                return found
    return live


def can_undo_art(refs, name):
    return bool((_history(refs, name) or {}).get('undo'))


def can_redo_art(refs, name):
    return bool((_history(refs, name) or {}).get('redo'))


def _time_text(iso, today=None):
    import datetime
    try:
        when = datetime.datetime.fromisoformat(str(iso))
    except ValueError:
        return str(iso or '')
    today = today or datetime.date.today()
    return when.strftime('%H:%M') if when.date() == today else when.strftime('%Y-%m-%d %H:%M')


def _art_step_tooltip(verb, step, today=None):
    state = step['state']
    count, drawn = len(state['pictures']), len(state['generated'])
    when = _time_text(step['time'], today)
    if not count:
        return f"{verb} {step['label']}: back to no pictures, as at {when}"
    noun = ("sheet" if count == 1 else "sheets") if drawn == count else ("picture" if count == 1 else "pictures")
    return f"{verb} {step['label']}: restore the {count} {noun} from {when}"


def art_undo_tooltip(refs, name, today=None):
    """**↶ Undo art**'s tooltip: which change it undoes and what it restores ("Undo Regenerate art: restore the 4
    sheets from 21:15")."""
    history = _history(refs, name) or {}
    if not history.get('undo'):
        return "Nothing to undo"
    return _art_step_tooltip("Undo", history['undo'][-1], today)


def art_redo_tooltip(refs, name, today=None):
    """**↷ Redo art**'s tooltip ("Redo Regenerate art: restore the 4 sheets from 21:20")."""
    history = _history(refs, name) or {}
    if not history.get('redo'):
        return "Nothing to redo"
    return _art_step_tooltip("Redo", history['redo'][-1], today)


def prune_art_history(output_dir, refs):
    """Delete the kept files (:func:`history_dir`) that no undo / redo step and no character refers to any more."""
    if not output_dir:
        return
    root = os.path.join(interactive_dir(output_dir), REFERENCES_SUBFOLDER, HISTORY_SUBFOLDER)
    if not os.path.isdir(root):
        return
    wanted = set()
    for stacks in ((refs or {}).get(ART_HISTORY_KEY) or {}).values():
        for side in ('undo', 'redo'):
            for step in stacks.get(side) or ():
                wanted.update(os.path.basename(rel) for rel in step['state']['pictures'])
    for sub in os.listdir(root):
        folder = os.path.join(root, sub)
        if not os.path.isdir(folder):
            continue
        for base in os.listdir(folder):
            if base not in wanted:
                try:
                    os.remove(os.path.join(folder, base))
                except OSError:
                    pass
        try:
            if not os.listdir(folder):
                os.rmdir(folder)
        except OSError:
            pass


def delete_picture(output_dir, refs, name, rel, now=None):
    """**Delete sheet…**: take one picture off ``name`` as an undo step (the file is kept for undo). A deleted
    drawn sheet counts as missing again (Add additional art may draw it). Returns True when it was deleted."""
    return art_change(output_dir, refs, name, ART_STEP_DELETE, lambda: retire_picture(output_dir, refs, rel, name), now)


def picture_delete_confirmation(pictures):
    """The one question before pictures are deleted (``pictures``: ``[(character, label)]``; the card, the viewer and
    the gallery)."""
    pictures = list(pictures or ())
    if len(pictures) == 1:
        name, label = pictures[0]
        return (f"Delete {name}'s picture \"{label}\"?\n"
                f"◀ Previous on {name}'s card brings it back.")
    return (f"Delete {len(pictures)} character pictures?\n"
            "◀ Previous on each character's card brings them back.")


#: why a picture cannot change now (a job draws, or a run works on the book)
PICTURE_BUSY_NOTE = "Wait for the job that is drawing to finish, or stop it."
FIRST_SHEET_NOTE = "The first sheet is drawn from the art style, not from another sheet"
NO_OTHER_SHEET_NOTE = "No other drawn sheet can be its parent (one drawn from it would make a loop)"
REGENERATE_FIRST_SHEET_TIP = ("Draw this sheet again from the art style (as Generate art draws it); it keeps its name "
                              "and place")
REGENERATE_SHEET_TIP = "Draw this sheet again from the sheet it is drawn from; it keeps its name and place"
REGENERATE_FROM_TIP = "Draw this sheet from another of its sheets (kept as the one it is drawn from)"
RENAME_PICTURE_TIP = ("Your name for it, used in tooltips, the viewer, the gallery and the reference lines sent with "
                      "the chapter pictures (empty = the generated label)")
DELETE_PICTURE_TIP = "Delete it (◀ Previous brings it back)"


def picture_state(refs, name, rel, busy=''):
    """What the picture ``rel`` of ``name`` offers (its menu and the viewer's buttons, every GUI): ``{'drawn',
    'first', 'choices' ([(picture, label)] for Regenerate sheet from…), 'can_left', 'can_right', 'label', 'name',
    'busy'}``; ``busy`` is why nothing can change now ('' = it can)."""
    drawn = rel in set((refs or {}).get('generated') or ())
    return {'drawn': drawn, 'first': drawn and is_first_sheet(refs, name, rel),
            'choices': sheet_parent_choices(refs, name, rel) if drawn else [],
            'can_left': can_move_picture(refs, name, rel, -1), 'can_right': can_move_picture(refs, name, rel, 1),
            'label': picture_display_label(refs, rel), 'name': picture_name(refs, rel), 'busy': busy or ''}


def picture_sheet_tooltip(state):
    """The **Create reference sheet…** tooltip of a :func:`picture_state` (offered for your own pictures: not
    ``state['drawn']``; off while ``state['busy']``)."""
    return state['busy'] or PICTURE_SHEET_TIP


def picture_sheet_question(name, count=1):
    """The question before ``count`` of ``name``'s pictures become reference sheets (:data:`PICTURE_SHEET_TITLE`)."""
    if count == 1:
        return (f"Create a reference sheet from this picture of {name}?\n\nThis sends 1 image request to your image "
                f"model. The sheet replaces the picture; {PREVIOUS_VERSION_LABEL} brings it back.")
    return (f"Create a reference sheet from each of these {count} pictures of {name}?\n\nThis sends {count} image "
            f"requests to your image model. The sheets replace the pictures; {PREVIOUS_VERSION_LABEL} brings them back.")


def picture_sheet_note(images, failed=0, stopped=False, error='', as_version=0):
    """The status line after the job (``interactive_images_runner.create_picture_sheets``; the numbers of its result,
    ``error``: why nothing was drawn or the first failure)."""
    parts = []
    if images - as_version > 0:
        parts.append(f"✅ {images - as_version} reference sheet(s) created; {PREVIOUS_VERSION_LABEL} brings the "
                     "old art back.")
    if as_version:
        parts.append(f"{as_version} reference sheet(s) kept as another version: the picture is no longer on the card.")
    if failed or (error and not stopped):
        reason = f": {error.rstrip('.')}" if error else ''
        parts.append(f"{failed} reference sheets were not created{reason}. Their pictures are unchanged." if failed > 1
                     else f"The reference sheet was not created{reason}. The picture is unchanged.")
    elif stopped:
        parts.append("Stopped; the pictures without a sheet are unchanged." if images else
                     "Stopped; the picture is unchanged.")
    return ' '.join(parts)


def picture_noun(state):
    """"sheet" for a drawn picture, "image" for your own (the menu texts: Rename sheet… / Rename image…)."""
    return "sheet" if state.get('drawn') else "image"


def regenerate_from_tooltip(state):
    """The Regenerate sheet from… tooltip of a :func:`picture_state`."""
    return state['busy'] or (FIRST_SHEET_NOTE if state['first'] else REGENERATE_FROM_TIP if state['choices']
                             else NO_OTHER_SHEET_NOTE)


def rename_prompt(refs, name, rel):
    """``(title, label)`` of the Rename sheet… / Rename image… text box."""
    noun = "sheet" if rel in set((refs or {}).get('generated') or ()) else "image"
    generated = ((refs or {}).get(SHEETS_KEY) or {}).get(rel, {}).get('label') or 'no name'
    return (f"Rename {noun}",
            f"Name of {name}'s {noun} (sent as \"{name} (name)\" with the chapter pictures; empty = {generated}):")


#: the picture viewer's zoom (every GUI): one step of + / −, and the limits (5 % to 800 %, or 4 steps above the fit
#: size when that is larger)
VIEWER_ZOOM_STEP = 1.25
VIEWER_MIN_ZOOM = 0.05
VIEWER_MAX_ZOOM = 8.0


def clamp_viewer_zoom(scale, fit_scale):
    """``scale`` (1.0 = the picture's own size) within the viewer's limits for a picture whose fit size is
    ``fit_scale``."""
    return max(VIEWER_MIN_ZOOM, min(max(VIEWER_MAX_ZOOM, float(fit_scale) * VIEWER_ZOOM_STEP ** 4), float(scale)))


def select_references(refs, scene_characters, max_refs, sheets_sent=None, extra=()):
    """``[(name, relative path)]`` for one image: the first image of each scene character (plan order), then
    each one's second image, and so on up to ``max_refs``; then the ``extra`` pictures (``[(name, path)]``: the
    gallery pictures of objects, :func:`gallery_picture`) in the slots left; without any character picture the
    remaining slots take the style references in order (name ``None``). A character's picture shows the art style
    already, and a style picture beside it could give the scene one of its own characters twice or not at all.

    A character's images are in its card's order (:func:`character_pictures`: the order you set, else your own
    images then the reference sheets Glossarion drew in their plan order), with at most ``sheets_sent`` of the drawn
    sheets (None = all; the first ones in that order). When a character has more than one drawn sheet, each sheet's
    name is "<name> (<sheet>)" (the sheet's outfit and accessories) for its reference line; a picture you named is
    "<name> (<your name>)"."""
    max_refs = max(0, int(max_refs or 0))
    chars = (refs or {}).get('characters') or {}
    lists = []
    for name in scene_characters or ():
        key = name if name in chars else lookup_name(chars, name)
        if key is None:
            continue
        pictures = character_pictures(refs, key)
        labelled = sum(1 for _rel, drawn in pictures if drawn) > 1
        cap = None if sheets_sent is None else max(0, int(sheets_sent))
        entries, sent = [], 0
        for rel, drawn in pictures:
            if drawn:
                if cap is not None and sent >= cap:
                    continue
                sent += 1
            label = picture_name(refs, rel) or (
                (sheet_info(refs, rel) or {}).get('label') if drawn and labelled else '')
            entries.append((f"{name} ({label})" if label else name, rel))
        if entries:
            lists.append((name, entries))
    picked = []
    depth = 0
    while len(picked) < max_refs and any(depth < len(paths) for _n, paths in lists):
        for _name, paths in lists:
            if depth < len(paths) and len(picked) < max_refs:
                picked.append(paths[depth])
        depth += 1
    styles = () if picked else (refs or {}).get('style') or ()
    for name, path in extra or ():
        if len(picked) >= max_refs:
            break
        if path not in [rel for _n, rel in picked]:
            picked.append((name, path))
    for path in styles:
        if len(picked) >= max_refs:
            break
        picked.append((None, path))
    return picked


def own_art_references(refs, name, max_refs, style_reference=None):
    """``[(name, relative path)]`` attached to the reference-art request of ``name``: the art-style images
    (name ``None``) first, then the user's own images of the OTHER characters (first image of each, then each
    one's second, ...), up to ``max_refs``. Pictures Glossarion drew are never attached.

    ``style_reference`` is the Art style reference setting's picture (an absolute path, see
    :func:`style_reference_file`): it is the art-style image when the book has none of its own (the book's own
    art-style images win), and it takes one of the ``max_refs`` slots like any other image."""
    max_refs = max(0, int(max_refs or 0))
    chars = (refs or {}).get('characters') or {}
    own = lookup_name(chars, name)
    styles = list((refs or {}).get('style') or ())
    if not styles and style_reference:
        styles = [style_reference]
    picked = [(None, path) for path in styles][:max_refs]
    lists = []
    for other in chars:
        if other == own:
            continue
        user, _drawn = character_images(refs, other)
        if user:
            lists.append((other, user))
    depth = 0
    while len(picked) < max_refs and any(depth < len(paths) for _n, paths in lists):
        for other, paths in lists:
            if depth < len(paths) and len(picked) < max_refs:
                picked.append((other, paths[depth]))
        depth += 1
    return picked


def has_own_art(refs):
    """True when the user added any image of their own: an art-style image, or one of a character."""
    if (refs or {}).get('style'):
        return True
    return any(character_images(refs, name)[0] for name in ((refs or {}).get('characters') or {}))


def characters_with_own_art(refs, names):
    """The ``names`` that have an image of the user's own (a drawn picture does not count)."""
    chars = (refs or {}).get('characters') or {}
    drawn = set((refs or {}).get('generated') or ())
    first = {}   # lookup_name's case-insensitive match: the first key of that spelling
    for key in chars:
        first.setdefault(key.casefold(), key)

    def own(name):
        key = name if name in chars else first.get(str(name or '').casefold())
        return key is not None and any(p not in drawn for p in chars.get(key) or ())
    return [name for name in names if own(name)]


def own_art_note(refs, names):
    """The line the generate-choice menus show: how many of ``names`` already have the user's art (those are not
    drawn); '' when none does."""
    names = list(names or ())
    have = len(characters_with_own_art(refs, names))
    return f"{have} of {len(names)} have your art — they are not drawn" if have else ''


def reference_list_text(picked, line_template, style_label=''):
    """``{reference_list}``: one line per attached reference from the editable line template
    (``{n}``, ``{name}``; ``{name}`` is the character, or ``style_label`` -- the editable ``style_reference``
    placeholder text -- for an art-style image). No fixed word is added here."""
    lines = []
    for index, (name, _path) in enumerate(picked, 1):
        lines.append(fill_placeholders(line_template, {'n': index, 'name': name or style_label}))
    return '\n'.join(lines)


# ---------------------------------------------------------------------------------------------
# Art style reference: one picture attached as the art style to every character reference-sheet request
# ---------------------------------------------------------------------------------------------

STYLE_REFERENCE_KEY = 'interactive_images_style_reference'
#: the "Your own image" file (desktop: the picked file; Flet: its copy in the app's data folder)
STYLE_REFERENCE_PATH_KEY = 'interactive_images_style_reference_path'
#: the crops of the Art style reference pictures: :func:`style_reference_crop_key` -> {'box': [l, t, r, b], 'bytes': n}
STYLE_REFERENCE_CROPS_KEY = 'interactive_images_style_reference_crops'
MAX_STYLE_REFERENCE_CROPS = 100
STYLE_REFERENCE_NONE = 'none'
STYLE_REFERENCE_CUSTOM = 'custom'
#: each book's own picture (its cover unless one was picked: :func:`book_style_image`)
STYLE_REFERENCE_BOOK = 'book'
#: one of the pictures Interactive Images made for the book (the Gallery's; the first unless one was picked:
#: :func:`generated_style_image`)
STYLE_REFERENCE_GENERATED = 'generated'
#: the pictures of the **Expanded references** gallery (:data:`STYLE_REFERENCE_EXPANDED_KEY`): the ticked ones take
#: turns, one per character (the dropdown lists the choice once there is a picture)
STYLE_REFERENCE_EXPANDED = 'expanded'
#: the gallery's pictures, ``[{'path', 'on' (in rotation), 'kind'}]``, newest last (:func:`expanded_references`)
STYLE_REFERENCE_EXPANDED_KEY = 'interactive_images_style_reference_expanded'
#: the one picture of versions without the gallery: the list when there is none, and kept as its first in rotation
STYLE_REFERENCE_EXPANDED_PATH_KEY = 'interactive_images_style_reference_expanded_path'
#: where a gallery picture comes from -> its label: Expand Art style reference, Create Reference sheet, your own file
EXPANDED_KIND = 'expanded'
EXPANDED_KIND_SHEET = 'sheet'
EXPANDED_KIND_OWN = 'own'
EXPANDED_KIND_LABELS = {EXPANDED_KIND: 'Expanded', EXPANDED_KIND_SHEET: 'Reference sheet',
                        EXPANDED_KIND_OWN: 'Your picture'}
STYLE_REFERENCE_DEFAULT = 'halgakos_human'
#: the folder beside this module that holds the built-in pictures (the PyInstaller specs and the Flet bundle's
#: ``[data].files`` ship it)
STYLE_REFERENCE_FOLDER = 'art_style_refs'
#: ``(stored value, label, file in STYLE_REFERENCE_FOLDER)`` of the built-in pictures
STYLE_REFERENCE_BUILTINS = (
    ('halgakos_human', 'Halgakos (human)', 'halgakos_human.jpg'),
    ('halgakos_features', 'Halgakos (full features)', 'halgakos_features.jpg'),
    ('lilith', 'Lilith', 'lilith.jpg'),
)
#: The dropdown of both apps: ``(stored value, label)``
STYLE_REFERENCE_OPTIONS = ((STYLE_REFERENCE_NONE, 'None'),) + tuple(
    (value, label) for value, label, _file in STYLE_REFERENCE_BUILTINS) + (
    (STYLE_REFERENCE_BOOK, "Book's own image"), (STYLE_REFERENCE_GENERATED, "Generated image"),
    (STYLE_REFERENCE_CUSTOM, 'Your own image'), (STYLE_REFERENCE_EXPANDED, 'Expanded reference'))
#: the thumbnail's text when the book has no picture for the choice
STYLE_REFERENCE_NO_BOOK_IMAGES = "This book has no pictures"
STYLE_REFERENCE_NO_GENERATED = "This book has no generated images"
#: the picker's title of the "Generated image" art style (the Replace art picker)
STYLE_REFERENCE_GENERATED_TITLE = "Art style: the book's generated images"
#: The hint both apps show under the dropdown
STYLE_REFERENCE_HINT = ("Attached as the art style to every character reference-sheet request, so the drawn characters "
                        "follow its look. A book's own art-style images (below) take its place; it counts against the "
                        "image model's reference limit.")
#: the name the "Your own image" copy gets in the Flet app's data folder (plus the picked file's extension)
STYLE_REFERENCE_COPY_STEM = 'art_style_reference'


def coerce_style_reference(value):
    """A stored Art style reference value (a dropdown label also works); unknown = the default."""
    text = str(value or '').strip()
    for stored, label in STYLE_REFERENCE_OPTIONS:
        if text == stored or text.casefold() == label.casefold():
            return stored
    return STYLE_REFERENCE_DEFAULT


def style_reference_label(value):
    return dict(STYLE_REFERENCE_OPTIONS)[coerce_style_reference(value)]


def builtin_style_reference_path(value):
    """The absolute path of a built-in picture (None for None / Your own image)."""
    value = coerce_style_reference(value)
    for stored, _label, filename in STYLE_REFERENCE_BUILTINS:
        if stored == value:
            return os.path.join(os.path.dirname(os.path.abspath(__file__)), STYLE_REFERENCE_FOLDER, filename)
    return None


def style_reference_options(config):
    """The dropdown's ``(stored value, label)`` rows for ``config``: Expanded reference only once there is one."""
    expanded = expanded_references(config)
    return tuple(row for row in STYLE_REFERENCE_OPTIONS if row[0] != STYLE_REFERENCE_EXPANDED or expanded)


#: the Yes / No questions of the buttons that send requests (all three apps)
EXPAND_STYLE_LABEL = "✨ Expand Art style reference"
EXPAND_STYLE_TIP = ("Draw new pictures, each with over 8 new characters, in the art style of the selected picture and "
                    "add them to your expanded references")
EXPAND_STYLE_TITLE = "Expand Art style reference"
EXPAND_STYLE_QUESTION = ("Draw new pictures, each with over 8 new characters, in the art style of the selected "
                         "reference?\n\nEach picture is 1 image request to your image model. The new pictures are added "
                         "to your expanded references, which take turns as the art style.")
#: the question's number field: how many pictures (each its own request)
EXPAND_STYLE_COUNT_LABEL = "Pictures to draw:"
EXPAND_STYLE_MAX = 20
CREATE_SHEET_LABEL = "📋 Create Reference sheet"
CREATE_SHEET_TIP = "Pick a picture of a character and draw a reference sheet of it for your expanded references"
CREATE_SHEET_TITLE = "Create Reference sheet"
CREATE_SHEET_DRAWING = "📋 Drawing the reference sheet…"
#: the Expanded references gallery
EXPANDED_GALLERY_TITLE = "Expanded references"
EXPANDED_GALLERY_LABEL = "🖼 Expanded references…"
EXPANDED_GALLERY_HINT = ("The ticked pictures take turns, one per character, so the drawings do not copy a single "
                         "character.")
EXPANDED_ROTATION_LABEL = "Use in rotation"
EXPANDED_ADD_LABEL = "📁 Add pictures…"
GENERATE_REFERENCES_TITLE = "Generate references"
GENERATE_REFERENCES_QUESTION = ("Write the missing character profiles and draw the missing reference pictures of this "
                                "book?\n\nThis sends text and image requests to your models. Your own art and written "
                                "profiles are kept.")
#: the same question when only the profiles or only the art is made (the ▾ of Generate all missing)
_GENERATE_REFERENCES_ONE_STEP = {
    'profile': ("Write the missing character profiles of this book?\n\nThis sends text requests to your text model. "
                "Written profiles are kept."),
    'art': ("Draw the missing reference pictures of this book?\n\nThis sends image requests to your image model. Your "
            "own art is kept."),
}
BUILD_PENDING_TITLE = "Build pending"


def expand_style_count(value):
    """The number of pictures of one **Expand Art style reference** job: 1 to :data:`EXPAND_STYLE_MAX`."""
    return max(1, min(EXPAND_STYLE_MAX, _int(value) or 1))


def expand_style_working(count=1):
    """The note while the pictures are drawn."""
    return ("✨ Drawing the expanded art style reference…" if count <= 1 else
            f"✨ Drawing {count} expanded art style references…")


def expand_style_note(drawn, count=1, stopped=False, error=''):
    """The note after the job: ``drawn`` of ``count`` pictures are in the gallery (each joins it once it is drawn)."""
    if not drawn:
        return ("Stopped; the art style reference is unchanged." if stopped else
                f"The art style reference was not expanded: {error or 'no picture was made'}")
    note = ("The new picture is in your expanded references, in rotation." if drawn == 1 else
            f"{drawn} new pictures are in your expanded references, in rotation.")
    if stopped:
        return note + " Stopped before the rest." if drawn < count else note
    return note + (f" {count - drawn} failed: {error}" if drawn < count else "")


def create_reference_sheet_question(path):
    """The **Create Reference sheet** question for the picked picture ``path``."""
    return ("Create a reference sheet of the character in this picture?\n\n"
            f"{os.path.basename(str(path))}\n\nThis sends 1 image request to your image model. The sheet is added to "
            "your expanded references.")


def expanded_removed_note(kind):
    """The note after **Remove** took a picture of ``kind`` off the gallery."""
    return ("Removed from the list. Your file stays where it is." if kind == EXPANDED_KIND_OWN else
            "Removed from the list. The file stays in the book's folder.")


def reference_sheet_added_note(config, path):
    """The note under the buttons once the new sheet ``path`` is in the gallery (:func:`add_reference_sheet`)."""
    key = _picture_key(path)
    if any(row['on'] for row in expanded_references(config) if _picture_key(row['path']) == key):
        return "The reference sheet is in your expanded references, in rotation."
    return "The reference sheet is in your expanded references. Tick it there to use it in the rotation."


def build_pending_question(chapters, characters=0):
    """The **Build pending** question: ``chapters`` to build and ``characters`` whose missing profile or reference
    picture the run makes first (counts; '' when both are 0: nothing is sent, nothing is asked)."""
    who = f"{characters} character{'' if characters == 1 else 's'}"
    if chapters:
        text = f"Make the pictures of {chapters} pending chapter{'' if chapters == 1 else 's'}?"
        if characters:
            text += f"\n\nThe missing profiles and reference pictures of {who} are made first."
    elif characters:
        text = f"No chapter is pending. Make the missing profiles and reference pictures of {who}?"
    else:
        return ''
    return text + "\n\nThis sends text and image requests to your models."


def generate_references_question(choice='both'):
    """The Generate references / Generate all missing question for ``choice`` ('profile' / 'art' / 'both')."""
    return _GENERATE_REFERENCES_ONE_STEP.get(choice, GENERATE_REFERENCES_QUESTION)


def regenerate_selected_question(steps, names, edited=(), versions=1):
    """``(title, question)`` for the ticked characters ``names``; ``steps``: 'profile' and / or 'art'; ``edited``:
    those whose profile is your own text; ``versions``: new versions of the art of each."""
    count = len(names)
    who = f"the {count} selected characters" if count != 1 else "the selected character"
    profile, art = 'profile' in steps, 'art' in steps
    title = "Regenerate " + ' and '.join(w for w, on in (('profiles', profile), ('art', art)) if on)
    what = (f"Write new profiles and draw new art for {who}?" if profile and art else
            f"Write new profiles for {who}?" if profile else f"Draw new art for {who}?")
    if art and versions > 1:
        what = f"{what[:-1]}, {versions} versions each?"
    lines = [what, "This sends " + ' and '.join(w for w, on in (('text', profile), ('image', art)) if on)
             + " requests to your " + ("models." if profile and art else "text model." if profile else "image model.")]
    if profile and edited:
        listed = ', '.join(edited[:5]) + ('…' if len(edited) > 5 else '')
        lines.append(f"{len(edited)} of these profiles {'is' if len(edited) == 1 else 'are'} your own text and will be "
                     f"replaced: {listed}")
    if art:
        lines.append("The art they have now stays available as a version; your own pictures are kept.")
    return title, '\n\n'.join(lines)


def _picture_key(path):
    return os.path.normcase(os.path.abspath(str(path)))


def coerce_expanded_references(value, old_path=''):
    """The gallery's rows ``[{'path', 'on', 'kind'}]`` of a stored list: rows without a path and repeats of a picture
    are dropped, a missing ``on`` is ticked, an unknown ``kind`` is Expanded. A missing or empty list is the one
    picture ``old_path`` of an earlier version, ticked."""
    rows, seen = [], set()
    for row in value if isinstance(value, (list, tuple)) else ():
        path = row.get('path') if isinstance(row, dict) else None
        path = path.strip() if isinstance(path, str) else ''
        if not path or _picture_key(path) in seen:
            continue
        seen.add(_picture_key(path))
        kind = row.get('kind')
        rows.append({'path': path, 'on': _bool(row.get('on', True)),
                     'kind': kind if isinstance(kind, str) and kind in EXPANDED_KIND_LABELS else EXPANDED_KIND})
    old_path = str(old_path or '').strip()
    if not rows and old_path:
        rows.append({'path': old_path, 'on': True, 'kind': EXPANDED_KIND})
    return rows


def expanded_references(source):
    """The Expanded references gallery's rows, in order (a copy; ``source``: an owner config or
    :class:`InteractiveImagesSettings`). The files may be missing."""
    if isinstance(source, InteractiveImagesSettings):
        return [dict(row) for row in source.style_reference_expanded]
    return coerce_expanded_references(_cfg(source, STYLE_REFERENCE_EXPANDED_KEY),
                                      _cfg(source, STYLE_REFERENCE_EXPANDED_PATH_KEY))


def store_expanded_references(config, rows):
    """Put the gallery's ``rows`` in ``config``, with the old one-picture key as its newest picture in rotation (else
    its newest). An empty gallery cannot stay the art style: the choice goes back to the default."""
    rows = coerce_expanded_references(rows)
    config[STYLE_REFERENCE_EXPANDED_KEY] = rows
    config[STYLE_REFERENCE_EXPANDED_PATH_KEY] = next((row['path'] for row in reversed(rows) if row['on']),
                                                     rows[-1]['path'] if rows else '')
    if not rows and coerce_style_reference(_cfg(config, STYLE_REFERENCE_KEY)) == STYLE_REFERENCE_EXPANDED:
        config[STYLE_REFERENCE_KEY] = STYLE_REFERENCE_DEFAULT
    return rows


def expanded_reference_values(config):
    """The settings a change of the gallery may have written in ``config``, to save them (an app whose store takes
    ``{key: value}``): the list, the old one-picture key and the dropdown's choice."""
    return {key: _cfg(config, key) for key in (STYLE_REFERENCE_EXPANDED_KEY, STYLE_REFERENCE_EXPANDED_PATH_KEY,
                                               STYLE_REFERENCE_KEY)}


def add_expanded_references(config, paths, kind=EXPANDED_KIND_OWN, on=True):
    """Append the pictures ``paths`` to the gallery; one that is listed already keeps its place (and is ticked when
    ``on``). Returns how many are new."""
    rows = expanded_references(config)
    known = {_picture_key(row['path']): row for row in rows}
    before = len(rows)
    for path in paths:
        row = known.get(_picture_key(path))
        if row is None:
            row = known[_picture_key(path)] = {'path': os.path.abspath(str(path)), 'on': bool(on), 'kind': kind}
            rows.append(row)
        elif on:
            row['on'] = True
    store_expanded_references(config, rows)
    return len(rows) - before


def set_expanded_reference_on(config, path, on):
    """Tick or untick **Use in rotation** of the picture ``path`` (None = Select all / none)."""
    rows = expanded_references(config)
    key = None if path is None else _picture_key(path)
    for row in rows:
        if key is None or _picture_key(row['path']) == key:
            row['on'] = bool(on)
    return store_expanded_references(config, rows)


def remove_expanded_reference(config, path):
    """Take the picture ``path`` off the gallery (its file stays). Returns True when it was listed."""
    rows = expanded_references(config)
    kept = [row for row in rows if _picture_key(row['path']) != _picture_key(path)]
    store_expanded_references(config, kept)
    return len(kept) < len(rows)


def expanded_references_count(source):
    """``'3 pictures, 2 in rotation'``."""
    rows = expanded_references(source)
    if not rows:
        return "No pictures"
    return f"{len(rows)} picture{'' if len(rows) == 1 else 's'}, {sum(row['on'] for row in rows)} in rotation"


def set_expanded_style_reference(config, path):
    """The picture **Expand Art style reference** drew joins the gallery, in rotation, and the expanded references
    become the art style (nothing is replaced)."""
    add_expanded_references(config, [path], EXPANDED_KIND)
    config[STYLE_REFERENCE_KEY] = STYLE_REFERENCE_EXPANDED


def add_reference_sheet(config, path):
    """The sheet **Create Reference sheet** drew joins the gallery; the dropdown's choice stays. It is not ticked (it
    shows one character only) unless it is the only picture."""
    add_expanded_references(config, [path], EXPANDED_KIND_SHEET, on=not expanded_references(config))


def expanded_rotation(source):
    """The gallery pictures that take turns, in order: the ticked ones whose file is there and is an image; when there
    is none, the newest picture that is; [] when no picture can be used."""
    rows = expanded_references(source)

    def usable(path):
        return os.path.isfile(path) and is_reference_image(path)
    ticked = [row['path'] for row in rows if row['on'] and usable(row['path'])]
    return ticked or [row['path'] for row in rows if usable(row['path'])][-1:]


def newest_expanded_reference(source):
    """The picture **Expanded reference** shows, and sends where one picture is needed (Expand Art style reference):
    the last one that joined the rotation ('' = none can be used)."""
    return next(reversed(expanded_rotation(source)), '')


def style_reference_choice_path(value, own_path='', output_dir=None, refs=None, expanded_path=''):
    """The picture a choice stands for (may not exist): the built-in file, ``own_path`` for Your own image, the
    book's picture for Book's own image (``output_dir``; None without a book), None for None."""
    value = coerce_style_reference(value)
    if value == STYLE_REFERENCE_CUSTOM:
        return str(own_path or '').strip() or None
    if value == STYLE_REFERENCE_EXPANDED:
        return str(expanded_path or '').strip() or None
    if value == STYLE_REFERENCE_BOOK:
        return book_style_image(output_dir, refs)
    if value == STYLE_REFERENCE_GENERATED:
        return generated_style_image(output_dir, refs)
    return builtin_style_reference_path(value)


def style_reference_crop_key(path):
    """The name a crop of ``path`` is stored under: a built-in picture's file name (its folder changes with every
    start of the packaged app), else the absolute path with forward slashes."""
    full = os.path.abspath(str(path))
    builtin = os.path.join(os.path.dirname(os.path.abspath(__file__)), STYLE_REFERENCE_FOLDER)
    if os.path.normcase(os.path.dirname(full)) == os.path.normcase(builtin):
        return 'builtin:' + os.path.basename(full)
    return full.replace('\\', '/')


def coerce_crop_box(box):
    """``(left, top, right, bottom)`` as fractions of the picture (0..1), or None when it is no crop (the whole
    picture, or not a usable box)."""
    try:
        left, top, right, bottom = (min(1.0, max(0.0, float(value))) for value in box)
    except (TypeError, ValueError):
        return None
    if not (right - left > 0.005 and bottom - top > 0.005):   # also false for NaN
        return None
    if left <= 0.001 and top <= 0.001 and right >= 0.999 and bottom >= 0.999:
        return None
    return round(left, 5), round(top, 5), round(right, 5), round(bottom, 5)


def style_reference_crop(crops, path):
    """The crop box stored for picture ``path`` in ``crops`` (the :data:`STYLE_REFERENCE_CROPS_KEY` setting), or
    None. A crop belongs to the very file it was made on: a replaced file (another size on disk) has none."""
    entry = crops.get(style_reference_crop_key(path)) if isinstance(crops, dict) and path else None
    if not isinstance(entry, dict):
        return None
    try:
        if int(entry.get('bytes', -1)) != os.path.getsize(path):
            return None
    except (OSError, TypeError, ValueError):
        return None
    return coerce_crop_box(entry.get('box'))


def with_style_reference_crop(crops, path, box):
    """A copy of ``crops`` with ``box`` stored for ``path`` (None or the whole picture: its crop is removed)."""
    crops = dict(crops) if isinstance(crops, dict) else {}
    key, box = style_reference_crop_key(path), coerce_crop_box(box) if box is not None else None
    crops.pop(key, None)
    if box is not None:
        crops[key] = {'box': list(box), 'bytes': os.path.getsize(path)}
        for old in list(crops)[:-MAX_STYLE_REFERENCE_CROPS]:
            del crops[old]
    return crops


def crop_picture(path, box):
    """The picture ``path`` cut to ``box`` (fractions), upright, as a PIL image."""
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        width, height = image.size
        left, top = min(width - 1, round(box[0] * width)), min(height - 1, round(box[1] * height))
        right, bottom = max(left + 1, round(box[2] * width)), max(top + 1, round(box[3] * height))
        return image.crop((left, top, right, bottom))


def cropped_style_reference(path, box):
    """The file to send for picture ``path`` cropped to ``box``: a PNG in the temporary folder (the picture itself is
    never changed). ``path`` itself when there is no crop or it cannot be made."""
    box = coerce_crop_box(box) if box else None
    if box is None:
        return path
    try:
        stat = os.stat(path)
        name = hashlib.sha256(repr((os.path.abspath(path), stat.st_size, stat.st_mtime_ns, box)).encode()).hexdigest()
        folder = os.path.join(tempfile.gettempdir(), 'glossarion_style_crops')
        target = os.path.join(folder, name[:32] + '.png')
        if not os.path.isfile(target):
            os.makedirs(folder, exist_ok=True)
            import threading   # here, not at load: the core stays loadable in a subinterpreter
            temp = f"{target}.{os.getpid()}.{threading.get_ident()}.part"
            image = crop_picture(path, box)
            (image if image.mode in ('RGB', 'RGBA', 'L') else image.convert('RGBA')).save(temp, 'PNG')
            os.replace(temp, target)
        return target
    except Exception as exc:
        print(f"⚠️ Interactive Images: the art style crop could not be made, the whole picture is used: {exc}")
        return path


def style_reference_file(source, output_dir=None, refs=None):
    """The Art style reference picture to attach (``source``: an owner config or :class:`InteractiveImagesSettings`),
    or None: None chosen, or the file is missing / not an image (a moved own image is skipped, never an error).
    Book's own image needs the book's ``output_dir`` (and its ``refs``, read from disk when not given). A cropped
    picture (:func:`style_reference_crop`) gives its cropped copy."""
    if isinstance(source, dict) or source is None:
        value = _cfg(source, STYLE_REFERENCE_KEY)
        own = _cfg(source, STYLE_REFERENCE_PATH_KEY)
    else:
        value = getattr(source, 'style_reference', STYLE_REFERENCE_DEFAULT)
        own = getattr(source, 'style_reference_path', '')
    if coerce_style_reference(value) == STYLE_REFERENCE_EXPANDED:   # where one is needed: the newest in rotation
        return _style_file(source, newest_expanded_reference(source))
    return _style_file(source, style_reference_choice_path(value, own, output_dir, refs))


def _style_file(source, path):
    """The file to attach for the art style picture ``path``: its cropped copy when it has a crop; None when it is
    missing or not an image."""
    crops = (_cfg(source, STYLE_REFERENCE_CROPS_KEY) if isinstance(source, dict) or source is None else
             getattr(source, 'style_reference_crops', None))
    # absolute: callers join it onto the Interactive_Images folder, and a relative book folder (the desktop app opens
    # books relative to its working folder) would point the join at a file that does not exist
    if not (path and os.path.isfile(path) and is_reference_image(path)):
        return None
    path = os.path.abspath(path)
    return cropped_style_reference(path, style_reference_crop(crops, path))


def take_style_references(source, output_dir, refs, count):
    """The art style pictures of the next ``count`` characters to draw: ``[(picture's file name, file to attach)]``
    (None: nothing to attach). With Expanded reference the pictures of :func:`expanded_rotation` take turns, and the
    turn goes on in ``refs`` (:data:`STYLE_TURN_KEY`, mutated; the caller saves it), so the next run starts with the
    next picture. Every other choice is the same picture for all. A book's own art-style images take the setting's
    place: None for all, and no turn is used."""
    if count <= 0 or refs.get('style'):
        return [None] * max(0, count)
    value = coerce_style_reference(source.style_reference if isinstance(source, InteractiveImagesSettings)
                                   else _cfg(source, STYLE_REFERENCE_KEY))
    if value != STYLE_REFERENCE_EXPANDED:
        path = style_reference_file(source, output_dir, refs)
        return [(os.path.basename(path), path) if path else None] * count
    pictures = expanded_rotation(source)
    if not pictures:
        return [None] * count
    turn = max(0, _int(refs.get(STYLE_TURN_KEY)) or 0)
    refs[STYLE_TURN_KEY] = turn + count
    files = {path: (os.path.basename(path), _style_file(source, path))
             for path in {pictures[(turn + i) % len(pictures)] for i in range(count)}}
    return [files[pictures[(turn + i) % len(pictures)]] for i in range(count)]


def store_style_reference_image(source, folder, *, data=None, ext=None):
    """Copy the picked "Your own image" into ``folder`` (the Flet app's data folder: a picked file's path may not
    last on a phone) as ``art_style_reference<ext>``, replacing the previous copy. ``data`` (bytes) replaces reading
    ``source``. Returns the new file's path."""
    ext = (ext or os.path.splitext(str(source or ''))[1] or '.png').lower()
    if not ext.startswith('.'):
        ext = '.' + ext
    if ext not in IMAGE_EXTENSIONS:
        ext = '.png'
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, STYLE_REFERENCE_COPY_STEM + ext)
    temp = target + '.part'
    if data is not None:
        with open(temp, 'wb') as handle:
            handle.write(data)
    else:
        shutil.copyfile(source, temp)
    os.replace(temp, target)
    for other in IMAGE_EXTENSIONS:   # an older copy under another extension
        stale = os.path.join(folder, STYLE_REFERENCE_COPY_STEM + other)
        if other != ext and os.path.exists(stale):
            try:
                os.remove(stale)
            except OSError:
                pass
    return target


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------

#: config key -> default (the step reads these from the owner's config in-process)
DEFAULTS = {
    'interactive_images_auto_after_translation': False,
    'interactive_images_recompile_after': True,
    'interactive_images_text_model': '',
    'interactive_images_image_model': '',
    'interactive_images_max_references': 5,
    'interactive_images_resolution': '1K',
    'interactive_images_aspect_ratio': '3:4',
    'interactive_images_planner_max_input_tokens': 0,
    'interactive_images_reference_line': 'Image {n}: {name}',
    'interactive_images_per_chapter': '1',   # a count 0..10, or 'auto' (see AUTO_PER_CHAPTER)
    'interactive_images_auto_limit': '3',    # Auto: at most this many images per chapter (1..10)
    'interactive_images_skip_without_glossary': True,   # a chapter with no character mentioned gets no request
    'interactive_images_image_workers': 'auto',   # parallel image requests: 'auto' (follows the batch size) or 1..16
    # images only every N chapters ("3"), or a random gap between two counts ("3-7"); '' (blank), 0 and 1 = every
    # chapter. Stored like the API call delay field: the min here, the range max under ``..._max`` ('' = fixed)
    'interactive_images_skip_range': '',
    'interactive_images_skip_range_max': '',
    # Media: 'images' (today), 'gifs' (video clips converted to GIFs; experimental, expensive) or 'mixed' (images,
    # with a GIF instead on the chapters the GIF skip range picks). The GIF skip range is stored like the image one
    'interactive_images_media': 'images',
    # Enable TTS (optional, off): each chapter also gets a narration file (the Audio / TTS key pool; the voice, model
    # and endpoint are the TTS settings' own)
    'interactive_images_tts': False,
    'interactive_images_gif_skip_range': '',
    'interactive_images_gif_skip_range_max': '',
    'interactive_images_video_model': '',
    'interactive_images_art_style': 'Anime illustration',
    'interactive_images_include_gender': True,
    'interactive_images_subjects': 'characters',
    'interactive_images_aspect_choices': ['1:1', '3:4', '4:3', '16:9'],   # in ASPECT_CHOICES order
    'interactive_images_placeholder_texts': {},
    # Characters: which glossary entries get a profile and reference art (the Emergency Glossary Compliance
    # entry-type filter: Characters / All / Custom, plus its minimum length, counted in the name's letters)
    'interactive_images_reference_mode': 'characters',
    'interactive_images_reference_custom_types': [],
    'interactive_images_reference_min_chars': 3,
    # at most this many characters (glossary order; 0 = no cap): each costs one text and one image request
    'interactive_images_reference_max_characters': 12,
    # a run first writes the profile / draws the reference art of a selected character that has none
    'interactive_images_reference_auto': True,
    # Auto Expand Profiles: a chapter picture first makes the profile and the first reference sheet of every scene
    # character and every glossary entry of the chosen types its scene prompt mentions with a character, when it has
    # no picture yet. Characters = every entry type with "Include gender field" on (the Glossary Manager's Entry Type
    # Configuration); All / Custom also make the profile and sheet of the other (object) types, the rest only get a
    # gallery picture. A config without a stored mode gets Characters (a stored "all" is never changed).
    'interactive_images_auto_expand': True,
    'interactive_images_auto_expand_mode': 'characters',
    'interactive_images_auto_expand_custom_types': [],
    # paragraphs that mention a character, handed to its profile prompt as {passages}
    'interactive_images_profile_max_passages': 12,
    # Generate all missing and a run draw no reference picture of a character whose profile describes no
    # appearance (every appearance detail but the age is "unspecified"); a card's own art button still draws one
    'interactive_images_skip_unspecified_art': True,
    # reference sheets drawn per character (its outfits and accessories; 1 = one sheet) and the most of them a
    # chapter picture attaches per character (within the image model's reference limit)
    'interactive_images_reference_sheets': 4,
    'interactive_images_reference_sheets_sent': 2,
    # Art style reference: the picture attached as the art style to character reference-sheet requests (None, a
    # built-in picture, or 'custom' = the file under ..._path); a book's own art-style images take its place
    'interactive_images_style_reference': 'halgakos_human',
    'interactive_images_style_reference_path': '',
    'interactive_images_style_reference_expanded': [],   # the Expanded references gallery (expanded_references)
    'interactive_images_style_reference_expanded_path': '',   # its first picture in rotation, for older versions
    'interactive_images_style_reference_crops': {},   # the ✂ Crop… of each picture
    'interactive_css_enabled': False,
    'interactive_css_preset': 'Classic Book',
}

RESOLUTIONS = ('1K', '2K', '4K')
#: The ratios an image can have; ``auto`` = pick one at random from the ticked ``ASPECT_CHOICES``.
ASPECT_CHOICES = ('1:1', '3:4', '4:3', '2:3', '3:2', '9:16', '16:9', '21:9')
ASPECT_RATIOS = ('auto',) + ASPECT_CHOICES
DEFAULT_ASPECT_CHOICES = tuple(DEFAULTS['interactive_images_aspect_choices'])
#: What the planner may illustrate: characters (the default), backgrounds / scenery, or both.
SUBJECTS = ('characters', 'backgrounds', 'both')
SUBJECT_LABELS = {'characters': 'Characters', 'backgrounds': 'Backgrounds', 'both': 'Both'}
#: The images-per-chapter dropdown (0 = styles only)
PER_CHAPTER_CHOICES = tuple(str(n) for n in range(0, MAX_IMAGES_PER_CHAPTER + 1))
#: The stored per-chapter value that means "one image per character the chapter mentions" (capped by the Auto limit)
AUTO_PER_CHAPTER = 'auto'
AUTO_PER_CHAPTER_LABEL = 'Auto'
#: The images-per-chapter dropdown of both apps: ``(stored value, label)``, Auto first
PER_CHAPTER_OPTIONS = ((AUTO_PER_CHAPTER, AUTO_PER_CHAPTER_LABEL),) + tuple((n, n) for n in PER_CHAPTER_CHOICES)
AUTO_LIMIT_CHOICES = tuple(str(n) for n in range(1, MAX_IMAGES_PER_CHAPTER + 1))
#: Parallel image requests: the stored value ``'auto'`` (image requests follow the translation's batch size; 0 and -1
#: also mean Auto) or a count 1..MAX_IMAGE_WORKERS (equal to the runner's MAX_BATCH_WORKERS, pinned by a test)
MAX_IMAGE_WORKERS = 16
IMAGE_WORKERS_AUTO = 'auto'
IMAGE_WORKERS_AUTO_LABEL = 'Auto'
#: The dropdown of both apps: ``(stored value, label)``, Auto first
IMAGE_WORKERS_OPTIONS = ((IMAGE_WORKERS_AUTO, IMAGE_WORKERS_AUTO_LABEL),) + tuple(
    (str(n), str(n)) for n in range(1, MAX_IMAGE_WORKERS + 1))


def settings_values(config):
    """The plain (non-prompt) settings as ``{config key: value}`` with their defaults (the settings screens'
    starting values; the same keys :func:`settings_from_config` reads)."""
    s = settings_from_config(config)
    return {
        'interactive_images_text_model': s.text_model,
        'interactive_images_image_model': s.image_model,
        'interactive_images_max_references': s.max_references,
        'interactive_images_resolution': s.resolution,
        'interactive_images_aspect_ratio': s.aspect_ratio,
        'interactive_images_auto_after_translation': s.auto_after_translation,
        'interactive_images_recompile_after': s.recompile_after,
        'interactive_images_include_gender': s.include_gender,
        'interactive_images_subjects': s.subjects,
        'interactive_images_aspect_choices': list(s.aspect_choices),
        'interactive_images_reference_mode': s.reference_mode,
        'interactive_images_reference_custom_types': list(s.reference_custom_types),
        'interactive_images_auto_expand': s.auto_expand,
        'interactive_images_auto_expand_mode': s.auto_expand_mode,
        'interactive_images_auto_expand_custom_types': list(s.auto_expand_custom_types),
        'interactive_images_reference_min_chars': s.reference_min_chars,
        'interactive_images_reference_max_characters': s.reference_max_characters,
        'interactive_images_reference_auto': s.reference_auto,
        'interactive_images_skip_unspecified_art': s.skip_unspecified_art,
        'interactive_images_profile_max_passages': s.profile_max_passages,
        'interactive_images_reference_sheets': s.reference_sheets,
        'interactive_images_reference_sheets_sent': s.reference_sheets_sent,
        'interactive_images_skip_without_glossary': s.skip_without_glossary,
        'interactive_images_image_workers': normalize_image_workers(s.image_workers),
        'interactive_images_media': s.media,
        'interactive_images_tts': s.tts,
        'interactive_images_video_model': s.video_model,
        STYLE_REFERENCE_KEY: s.style_reference,
        STYLE_REFERENCE_PATH_KEY: s.style_reference_path,
        STYLE_REFERENCE_EXPANDED_KEY: expanded_references(s),
        STYLE_REFERENCE_EXPANDED_PATH_KEY: s.style_reference_expanded_path,
        STYLE_REFERENCE_CROPS_KEY: dict(s.style_reference_crops),
    }


def coerce_aspect_choices(value):
    """The ticked ratios as a list in :data:`ASPECT_CHOICES` order (unknown values dropped; a bad value = the
    default selection; an empty list stays empty: Auto then leaves the ratio to the model)."""
    if isinstance(value, str):
        value = [part.strip() for part in re.split(r'[,;\s]+', value) if part.strip()]
    if not isinstance(value, (list, tuple, set)):
        return list(DEFAULT_ASPECT_CHOICES)
    wanted = {str(item).strip() for item in value}
    return [ratio for ratio in ASPECT_CHOICES if ratio in wanted]


#: The entry types a character list may use: the Emergency Glossary Compliance filter's modes.
REFERENCE_MODES = ('characters', 'all', 'custom')
MAX_REFERENCE_CHARACTERS = 200
MAX_PROFILE_PASSAGES = 60
#: Reference sheets per character / sheets sent per character: 1..12
MAX_REFERENCE_SHEETS = 12


def coerce_type_list(value):
    """A list of entry-type names (lower case, no blanks, no repeats) from a list or a comma / JSON string."""
    if isinstance(value, str):
        text = value.strip()
        try:
            parsed = json.loads(text) if text.startswith('[') else text.split(',')
        except ValueError:
            parsed = text.split(',')
        value = parsed
    if not isinstance(value, (list, tuple, set)):
        return []
    out = []
    for item in value:
        item = str(item or '').strip().lower()
        if item and item not in out:
            out.append(item)
    return out


def coerce_setting(key, value):
    """A settings screen's value for ``key`` as the step reads it (clamped / typed)."""
    if key == 'interactive_images_max_references':
        try:
            return max(0, min(MAX_REFERENCES, int(value)))
        except (TypeError, ValueError):
            return DEFAULTS[key]
    if key in ('interactive_images_auto_after_translation', 'interactive_images_recompile_after',
               'interactive_images_include_gender', 'interactive_css_enabled', 'interactive_images_reference_auto',
               'interactive_images_skip_without_glossary', 'interactive_images_tts',
               'interactive_images_skip_unspecified_art', 'interactive_images_auto_expand'):
        return _bool(value)
    if key == 'interactive_images_per_chapter':
        return normalize_per_chapter(value)
    if key == 'interactive_images_auto_limit':
        return str(parse_auto_limit(value))
    if key == 'interactive_images_image_workers':
        return normalize_image_workers(value)
    if key == 'interactive_images_media':
        return normalize_media(value)
    if key == VIDEO_DURATION_KEY:
        import interactive_images_media as iim
        return iim.coerce_duration(value)
    if key == VIDEO_RESOLUTION_KEY:
        import interactive_images_media as iim
        return iim.coerce_resolution(value)
    if key in ('interactive_images_reference_mode', 'interactive_images_auto_expand_mode'):
        value = str(value or '').strip().lower()
        return value if value in REFERENCE_MODES else DEFAULTS[key]
    if key in ('interactive_images_reference_custom_types', 'interactive_images_auto_expand_custom_types'):
        return coerce_type_list(value)
    if key == 'interactive_images_reference_min_chars':
        try:
            return max(0, min(10, int(value)))
        except (TypeError, ValueError):
            return DEFAULTS[key]
    if key == 'interactive_images_reference_max_characters':
        try:
            return max(0, min(MAX_REFERENCE_CHARACTERS, int(value)))
        except (TypeError, ValueError):
            return DEFAULTS[key]
    if key == 'interactive_images_profile_max_passages':
        try:
            return max(1, min(MAX_PROFILE_PASSAGES, int(value)))
        except (TypeError, ValueError):
            return DEFAULTS[key]
    if key in ('interactive_images_reference_sheets', 'interactive_images_reference_sheets_sent'):
        try:
            return max(1, min(MAX_REFERENCE_SHEETS, int(value)))
        except (TypeError, ValueError):
            return DEFAULTS[key]
    if key == 'interactive_images_resolution':
        return value if value in RESOLUTIONS else DEFAULTS[key]
    if key == 'interactive_images_aspect_ratio':
        return value if value in ASPECT_RATIOS else DEFAULTS[key]
    if key == 'interactive_images_subjects':
        return value if value in SUBJECTS else DEFAULTS[key]
    if key == 'interactive_images_aspect_choices':
        return coerce_aspect_choices(value)
    if key == STYLE_REFERENCE_KEY:
        return coerce_style_reference(value)
    if key == STYLE_REFERENCE_EXPANDED_KEY:
        return coerce_expanded_references(value)
    if key == STYLE_REFERENCE_CROPS_KEY:
        return dict(value) if isinstance(value, dict) else {}
    return str(value or '').strip()


def parse_per_chapter(value, default=1):
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        number = default
    return max(0, min(MAX_IMAGES_PER_CHAPTER, number))


def is_auto_per_chapter(value):
    """True for the stored value (or the dropdown's label) that means Auto."""
    return str(value if value is not None else '').strip().lower() == AUTO_PER_CHAPTER


def normalize_per_chapter(value, default=1):
    """The stored images-per-chapter value: ``'auto'`` or a count ``'0'``..``'10'`` as text."""
    return AUTO_PER_CHAPTER if is_auto_per_chapter(value) else str(parse_per_chapter(value, default))


def parse_auto_limit(value, default=3):
    """The Auto limit: 1..10 images per chapter at most."""
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        number = default
    return max(1, min(MAX_IMAGES_PER_CHAPTER, number))


def parse_image_workers(value):
    """The parallel image requests as a count 1..MAX_IMAGE_WORKERS, or None for Auto ('auto' / 'Auto', 0, -1 and
    anything that is not a number all mean Auto: image requests then follow the translation's batch size)."""
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return None if number <= 0 else min(MAX_IMAGE_WORKERS, number)


def normalize_image_workers(value):
    """The stored parallel-image-requests value: ``'auto'`` or a count ``'1'``..``'16'`` as text."""
    number = parse_image_workers(value)
    return IMAGE_WORKERS_AUTO if number is None else str(number)


#: The skip range fields (both apps): the text parses with the API call delay field's rules
#: (``settings_rules.parse_delay_range``, whole numbers) and is stored the same way (min + ``_max``).
#: ``SKIP_RANGE_KEY`` is the image range; the GIF range (GIFs and Mixed media) is stored the same way.
SKIP_RANGE_KEY = 'interactive_images_skip_range'
SKIP_RANGE_MAX_KEY = SKIP_RANGE_KEY + '_max'
GIF_SKIP_RANGE_KEY = 'interactive_images_gif_skip_range'
GIF_SKIP_RANGE_MAX_KEY = GIF_SKIP_RANGE_KEY + '_max'
SKIP_RANGE_KEYS = {'image': SKIP_RANGE_KEY, 'gif': GIF_SKIP_RANGE_KEY}
SKIP_RANGE_INVALID = "Enter a number of chapters (3) or a range (3-7)"

#: Media (the main settings' dropdown): what a chapter's pictures are
MEDIA_IMAGES, MEDIA_GIFS, MEDIA_MIXED = 'images', 'gifs', 'mixed'
MEDIA_MODES = (MEDIA_IMAGES, MEDIA_GIFS, MEDIA_MIXED)
MEDIA_LABELS = {MEDIA_IMAGES: "Images", MEDIA_GIFS: "GIFs", MEDIA_MIXED: "Mixed"}
#: The dropdown of both apps: ``(stored value, label)``; GIFs and Mixed are experimental and expensive
MEDIA_OPTIONS = ((MEDIA_IMAGES, "Images"), (MEDIA_GIFS, "GIFs (experimental, expensive)"),
                 (MEDIA_MIXED, "Mixed (experimental, expensive)"))
NO_OPENCV_SUFFIX = " (experimental; needs OpenCV, not in this build)"


def media_options():
    """:data:`MEDIA_OPTIONS` for this build: GIFs and Mixed say they need OpenCV when it cannot be imported (the Lite
    builds leave it out; the run refuses them before any paid request)."""
    import interactive_images_media as iim

    if iim.gif_conversion_available():
        return MEDIA_OPTIONS
    return tuple((value, label if value == MEDIA_IMAGES else MEDIA_LABELS[value] + NO_OPENCV_SUFFIX)
                 for value, label in MEDIA_OPTIONS)
#: The Video output mode's own keys: GIF mode shares them, so changing one screen changes the other
VIDEO_DURATION_KEY = 'nanogpt_video_duration'
VIDEO_RESOLUTION_KEY = 'nanogpt_video_resolution'
#: The Video output mode's own defaults (60 s, 720p). Desktop settings saves write them into the config whether or not
#: anyone chose them, so GIF mode cannot tell "never set" from "chose 60 s" by the key alone: a key counts as chosen
#: for GIFs when it is listed under VIDEO_CHOSEN_KEY (set by every change in either screen) or differs from these.
VIDEO_MODE_DEFAULTS = {VIDEO_DURATION_KEY: '60', VIDEO_RESOLUTION_KEY: '720p'}
VIDEO_GIF_DEFAULTS = {VIDEO_DURATION_KEY: '5', VIDEO_RESOLUTION_KEY: '480p'}
VIDEO_CHOSEN_KEY = 'interactive_images_video_chosen'


def video_value(config, key):
    """The clip length / resolution GIF mode uses: the shared key's value when someone chose it (changed it in
    Interactive Images or Other Settings, or it is not the Video mode's own default), else the GIF default
    (5 s, 480p). Always a valid choice."""
    config = config or {}
    raw = config.get(key)
    default = VIDEO_GIF_DEFAULTS[key]
    if raw in (None, ''):
        return coerce_setting(key, default)
    chosen = config.get(VIDEO_CHOSEN_KEY)
    if isinstance(chosen, str):
        chosen = [chosen]
    if key not in (chosen or ()) and str(raw).strip().lower() == VIDEO_MODE_DEFAULTS[key]:
        return coerce_setting(key, default)
    return coerce_setting(key, raw)


def mark_video_chosen(config, key):
    """Record that ``key`` (a shared video setting) was picked on purpose, so a value equal to the Video mode's
    default still counts for GIFs."""
    chosen = config.get(VIDEO_CHOSEN_KEY)
    chosen = [chosen] if isinstance(chosen, str) else list(chosen or ())
    if key not in chosen:
        chosen.append(key)
    config[VIDEO_CHOSEN_KEY] = chosen


def normalize_media(value):
    """``'images'`` / ``'gifs'`` / ``'mixed'`` from a stored value or a label (anything else = Images)."""
    text = str(value or '').strip().lower()
    for mode in MEDIA_MODES:
        if text == mode or text.startswith(MEDIA_LABELS[mode].lower()):
            return mode
    return MEDIA_IMAGES


def makes_gifs(media):
    return normalize_media(media) in (MEDIA_GIFS, MEDIA_MIXED)


def makes_images(media):
    return normalize_media(media) in (MEDIA_IMAGES, MEDIA_MIXED)


def _range_key(kind_or_key):
    return SKIP_RANGE_KEYS.get(kind_or_key, kind_or_key or SKIP_RANGE_KEY)


def skip_range_values(value, key=SKIP_RANGE_KEY):
    """``{key: min, key + '_max': max or ''}`` for the field's text (``key``: the image range by default, or
    :data:`GIF_SKIP_RANGE_KEY`); blank stores ``''`` in both (no skip). None when the text is no skip range (a
    fraction, a negative, words)."""
    key = _range_key(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        return {key: '', key + '_max': ''}
    from settings_rules import delay_range_values
    return delay_range_values(value, key, integers=True)


def skip_range_text(config, key=SKIP_RANGE_KEY):
    """What the skip range field shows: '' (blank, the default: no skip), '3' or '3-7'."""
    key = _range_key(key)
    config = config if isinstance(config, dict) else {}
    if config.get(key) in (None, ''):
        return ''
    from settings_rules import delay_range_text
    return delay_range_text(config, key, default=0, default_max=None)


def skip_range(config, key=SKIP_RANGE_KEY):
    """``(min, max)`` chapter gap of the skip range in ``config`` (``settings_rules.delay_range_for``, the API call
    delay field's reading); ``(1, 1)`` = every chapter: blank (the default), 0, 1 or anything that is no number."""
    from settings_rules import delay_range_for
    key = _range_key(key)
    config = config if isinstance(config, dict) else {}
    low, high = delay_range_for(config, key, default=1, default_max=None)
    low = max(1, int(low))
    return low, max(low, int(high))


def skip_range_is_set(config, key=SKIP_RANGE_KEY):
    """Whether the range field holds anything (blank = not set). Matters in Mixed media, where a blank GIF range
    means no GIFs, while in GIFs media it means every chapter."""
    return skip_range_text(config, key) != ''


def skip_range_seed(output_dir, kind='image'):
    """The stable seed of a book's random skip range: its output folder's name (the same on a resume, a retry and
    in the progress views). The GIF range has its own seed, so the two ranges do not move in lockstep; the image
    seed is the one books were already planned with."""
    name = os.path.basename(os.path.normpath(os.path.abspath(str(output_dir or ''))))
    label = 'gif-skip-range' if kind in ('gif', GIF_SKIP_RANGE_KEY) else 'skip-range'
    return int.from_bytes(hashlib.sha256(f"{label}:{name}".encode('utf-8')).digest()[:8], 'big')


def skip_range_picks(keys, low, high, seed=0):
    """The chapters (``keys``, in book order) that get images under a skip range ``(low, high)``: the first one,
    then every ``low``-th (fixed) or a gap drawn between ``low`` and ``high`` (inclusive) each time from a
    generator seeded with ``seed`` (:func:`skip_range_seed`). ``high <= 1`` = every chapter. The picks of a
    prefix never change when chapters are added after it."""
    import random
    keys = list(keys)
    low = max(1, int(low or 1))
    high = max(low, int(high or low))
    if high <= 1:
        return set(keys)
    rng = random.Random(seed)
    picked, index = set(), 0
    while index < len(keys):
        picked.add(keys[index])
        index += low if high == low else rng.randint(low, high)
    return picked


def plan_media(keys, media, image_range, gif_range, gif_range_set, output_dir):
    """``{key: 'image' | 'gif' | ''}`` for the chapters ``keys`` (book order): what each one gets; '' = left out by a
    skip range. One function for the runner, both progress views and the tests, built on :func:`skip_range_picks`
    for both ranges (different seeds, so they do not move in lockstep).

    * Images: the image range decides (blank = every chapter).
    * GIFs: the GIF range decides (blank = every chapter).
    * Mixed: a chapter the GIF range picks gets a GIF instead of the image (GIF wins where both pick it); the
      other chapters the image range picks get images. A blank GIF range means NO GIFs here (``gif_range_set``
      False), so image range blank + GIF range 10 = images everywhere except a GIF every 10th chapter."""
    keys = list(keys)
    media = normalize_media(media)
    image_picks = skip_range_picks(keys, image_range[0], image_range[1], skip_range_seed(output_dir, 'image'))
    gif_picks = skip_range_picks(keys, gif_range[0], gif_range[1], skip_range_seed(output_dir, 'gif'))
    plan = {}
    for key in keys:
        if media == MEDIA_GIFS:
            plan[key] = 'gif' if key in gif_picks else ''
        elif media == MEDIA_MIXED:
            if gif_range_set and key in gif_picks:
                plan[key] = 'gif'
            else:
                plan[key] = 'image' if key in image_picks else ''
        else:
            plan[key] = 'image' if key in image_picks else ''
    return plan


@dataclass
class InteractiveImagesSettings:
    text_model: str
    image_model: str
    per_chapter: int
    max_references: int
    resolution: str
    aspect_ratio: str
    planner_max_input_tokens: int
    reference_line: str
    planner_prompt: str
    image_system_prompt: str
    image_prompt: str
    css_prompt: str
    auto_after_translation: bool
    recompile_after: bool
    css_enabled: bool
    css_preset: str
    include_gender: bool = True
    subjects: str = 'characters'
    art_style: str = DEFAULTS['interactive_images_art_style']
    aspect_choices: tuple = DEFAULT_ASPECT_CHOICES
    placeholder_texts: dict = field(default_factory=dict)   # the stored expansion texts ({name: text})
    profile_prompt: str = ''       # the character profile prompt (set from the profile / default by settings_from_config)
    reference_prompt: str = ''     # the character reference-art prompt (the first sheet)
    reference_variant_prompt: str = ''   # the prompt of a character's other sheets (outfit / accessory variants)
    object_reference_prompt: str = ''    # the prompt of the reference sheet of an object entry (Auto Expand Profiles)
    object_profile_prompt: str = ''      # the prompt of the profile of an object entry (what it looks like)
    entry_types: dict = field(default_factory=dict)   # the glossary's entry types ({type: {'has_gender': bool, ...}})
    reference_sheets: int = DEFAULTS['interactive_images_reference_sheets']
    reference_sheets_sent: int = DEFAULTS['interactive_images_reference_sheets_sent']
    reference_mode: str = DEFAULTS['interactive_images_reference_mode']
    reference_custom_types: tuple = ()
    auto_expand: bool = DEFAULTS['interactive_images_auto_expand']
    auto_expand_mode: str = DEFAULTS['interactive_images_auto_expand_mode']
    auto_expand_custom_types: tuple = ()
    reference_min_chars: int = DEFAULTS['interactive_images_reference_min_chars']
    reference_max_characters: int = DEFAULTS['interactive_images_reference_max_characters']
    reference_auto: bool = DEFAULTS['interactive_images_reference_auto']
    skip_unspecified_art: bool = DEFAULTS['interactive_images_skip_unspecified_art']
    profile_max_passages: int = DEFAULTS['interactive_images_profile_max_passages']
    per_chapter_auto: bool = False   # Auto: ``per_chapter`` then holds the limit (the most a chapter can get)
    auto_limit: int = 3
    skip_without_glossary: bool = DEFAULTS['interactive_images_skip_without_glossary']
    image_workers: Optional[int] = None   # parallel image requests; None = Auto (follows the batch size)
    media: str = MEDIA_IMAGES        # 'images' / 'gifs' / 'mixed' (:data:`MEDIA_MODES`)
    tts: bool = False                # Enable TTS: a narration file per chapter (embedded as <audio>)
    gif_prompt: str = ''             # the video model's request (set from the profile / default by settings_from_config)
    video_model: str = ''            # the video model of GIF mode ('' = the main model when that is a video model)
    video_duration: str = '5'        # clip length in seconds (the Video output mode's key; 5 when it was never set)
    video_resolution: str = '480p'   # clip resolution (the Video output mode's key)
    style_reference: str = STYLE_REFERENCE_DEFAULT   # the Art style reference choice (STYLE_REFERENCE_OPTIONS)
    style_reference_path: str = ''   # the "Your own image" file
    style_reference_expanded: List[dict] = field(default_factory=list)   # the gallery (expanded_references)
    style_reference_expanded_path: str = ''   # its first picture in rotation (all an older version knows)
    style_reference_crops: Dict[str, dict] = field(default_factory=dict)   # the crops (style_reference_crop)


def _cfg(config, key):
    value = (config or {}).get(key)
    return DEFAULTS.get(key) if value is None else value


def _bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


def upgrade_draft_planner(text):
    """A stored planner prompt that is exactly the earlier draft default (before the ``{image_subjects}`` line was
    added) becomes the current default, so a config that already saved the draft gets the Image subjects
    setting; any text the user edited stays as it is."""
    import prompt_defaults as pd

    current = pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT
    legacy = current.replace('{image_subjects}\n', '', 1)
    return current if str(text) == legacy else text


#: The image prompt before ``{art_style}`` was added: a profile still holding exactly this gets the current default.
OLD_DEFAULT_IMAGE_PROMPT = "{scene_prompt}\nCharacters: {characters}\n{reference_list}"
#: The image prompt before the ``{glossary_entries}`` and ``{character_profiles}`` lines were added.
PRIOR_DEFAULT_IMAGE_PROMPT = "Art style: {art_style}\n{scene_prompt}\nCharacters: {characters}\n{reference_list}"


def upgrade_old_image_prompt(text):
    """A stored image prompt that is exactly the earlier default (before the ``Art style`` line) becomes the
    current default, so an unedited profile draws in the art style instead of photo-real people; any text the
    user edited stays as it is."""
    import prompt_defaults as pd

    return pd.DEFAULT_INTERACTIVE_IMAGES_IMAGE_PROMPT if str(text) in (
        OLD_DEFAULT_IMAGE_PROMPT, PRIOR_DEFAULT_IMAGE_PROMPT) else text


def upgrade_old_reference_prompt(text):
    """A stored reference-art prompt that is exactly the earlier default (before the ``{reference_list}`` line)
    becomes the current default, so an unedited prompt sends the user's own art along; any text the user edited
    stays as it is."""
    import prompt_defaults as pd

    current = pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    return current if str(text) in (PRIOR_DEFAULT_REFERENCE_PROMPT, POSE_DEFAULT_REFERENCE_PROMPT) else text


#: the reference-art default before the face-visible and skirt line (a gas mask hid the face; women got trousers)
POSE_DEFAULT_REFERENCE_PROMPT = (
    "Art style: {art_style}\nCharacter reference sheet of {character_name}: full body, front view, neutral pose, "
    "plain light background, no text.\nArms relaxed at the sides, legs straight, simple hands with five fingers "
    "each.\n{glossary_entry}\nAppearance: {character_profile}\n{reference_list}")


#: the character profile default that asked the model to invent looks the passages do not give (the source of the
#: generic brown-hair, brown-eyes characters)
PRIOR_DEFAULT_PROFILE_PROMPT = (
    "Describe how {character_name} looks, for an illustrator.\n{glossary_entry}\n{gender}\n"
    "Passages from the novel that mention {character_name}:\n{passages}\n"
    "Write one short paragraph: apparent age, hair, eyes, face, build, usual clothes and accessories, and anything "
    "else that identifies them at a glance. Keep to what the passages and the glossary say; where they say nothing, "
    "choose details that fit the character.")


#: the one-paragraph profile default before the JSON one (a prose profile cannot say "no appearance given")
PROSE_DEFAULT_PROFILE_PROMPT = (
    "Describe how {character_name} looks, for an illustrator.\n{glossary_entry}\n{gender}\n"
    "Passages from the novel that mention {character_name}:\n{passages}\n"
    "Write one short paragraph: apparent age, hair, eyes, face, build, usual clothes and accessories, and anything "
    "else that identifies them at a glance. Keep to what the passages and the glossary say.")


#: the JSON profile default with the outfits and the {narrator} line, before full-face masks went to other_outfits
OUTFITS_DEFAULT_PROFILE_PROMPT = (
    "Describe how {character_name} looks, for an illustrator.\n{glossary_entry}\n{gender}\n{narrator}\n"
    "Passages from the novel that mention {character_name}:\n{passages}\n"
    "Reply with only this JSON object, filled in:\n"
    '{"appearance": {"age": "", "hair": "", "eyes": "", "face": "", "build": "", "usual_outfit": "", '
    '"other_outfits": "", "accessories": "", "other": ""}, "comment": ""}\n'
    'Keep to what the passages and the glossary say. Write "unspecified" for any appearance detail they do not give. '
    '"usual_outfit" is what they wear most often; "other_outfits" lists the others and when they wear them. '
    '"other" is any other visible feature that identifies them at a glance; "comment" is anything else about the '
    'character.')


#: the first JSON profile default: one "clothing" detail for every outfit, no {narrator} line
JSON_V1_DEFAULT_PROFILE_PROMPT = (
    "Describe how {character_name} looks, for an illustrator.\n{glossary_entry}\n{gender}\n"
    "Passages from the novel that mention {character_name}:\n{passages}\n"
    "Reply with only this JSON object, filled in:\n"
    '{"appearance": {"age": "", "hair": "", "eyes": "", "face": "", "build": "", "clothing": "", "accessories": "", '
    '"other": ""}, "comment": ""}\n'
    'Keep to what the passages and the glossary say. Write "unspecified" for any appearance detail they do not give. '
    '"other" is any other visible feature that identifies them at a glance; "comment" is anything else about the '
    'character.')


#: the outfits profile default of 2026-12-18 (1232 characters), before "(only outfits whose clothes the passages
#: describe)": it listed outfits whose clothes no passage gave, and their sheets copied the first one
ANY_OUTFITS_PROFILE_PROMPT = (
    'Describe how {character_name} looks, for an illustrator.\n'
    '{glossary_entry}\n'
    '{gender}\n'
    '{narrator}\n'
    'Passages from the novel that mention {character_name}:\n'
    '{passages}\n'
    'Reply with only this JSON object, filled in:\n'
    '{"appearance": {"age": "", "hair": "", "eyes": "", "face": "", "build": "", "other": ""}, "outfits":'
    ' [{"name": "", "clothes": "", "shoes": "", "accessories": [""], "when": ""}], "accessories": '
    '[{"item": "", "worn_on": "", "when": ""}], "comment": ""}\n'
    'Keep to what the passages and the glossary say. Write "unspecified" for any appearance detail they '
    'do not give. List every outfit they are known to wear in "outfits", the one they wear most often '
    'first: "clothes" and "shoes" describe it in full (an outfit that differs only in its shoes is an '
    'entry of its own), "accessories" names the accessories they wear with it, "when" says when they wear'
    ' it. List each accessory once in "accessories" (masks, goggles, glasses, headbands, hats, earrings, '
    'jewellery, gloves, bags), with "worn_on" the body part (head, face, ears, neck, wrist, hand). A '
    'full-face mask or helmet is an accessory unless they always wear it. "other" is any other visible '
    'feature that identifies them at a glance; "comment" is anything else about the character.')


def _norm_prompt(text):
    """``text`` with CRLF line endings and trailing whitespace dropped (to compare with a default)."""
    return '\n'.join(line.rstrip() for line in str(text).replace('\r\n', '\n').strip().split('\n'))


def upgrade_old_profile_prompt(text):
    """A stored character profile prompt that is an earlier default (the one that invented hair and eye
    colours, the one-paragraph one, the first JSON one with a single clothing detail, or
    :data:`ANY_OUTFITS_PROFILE_PROMPT`, line endings ignored) becomes the current default; any text the user
    edited stays as it is."""
    import prompt_defaults as pd

    if str(text) in (PRIOR_DEFAULT_PROFILE_PROMPT, PROSE_DEFAULT_PROFILE_PROMPT, JSON_V1_DEFAULT_PROFILE_PROMPT,
                     OUTFITS_DEFAULT_PROFILE_PROMPT) or _norm_prompt(text) == ANY_OUTFITS_PROFILE_PROMPT:
        return pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    return upgrade_profile_outfit_lines(text)


#: the outfit / accessory sheet default of 2026-12-18 (490 characters), before "even where the attached sheet
#: wears something else"
PRIOR_REFERENCE_VARIANT_PROMPT = (
    'Art style: the attached first reference sheet of {character_name}\n'
    'Another reference sheet of {character_name}: the same character as the attached sheet, with the same'
    ' face, hair, eyes, build and proportions, drawn the same way: full body from the front, side and '
    'back, plus a close-up of the face, neutral pose, plain light background, no text.\n'
    'Arms relaxed at the sides, legs straight, simple hands with five fingers each.\n'
    'Change only what this sheet wears: {sheet_outfit}\n'
    '{reference_list}')


def upgrade_old_reference_variant_prompt(text):
    """A stored outfit / accessory sheet prompt that is :data:`PRIOR_REFERENCE_VARIANT_PROMPT` (line endings
    ignored) becomes the current default; any text the user edited stays as it is."""
    import prompt_defaults as pd

    return pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT if _norm_prompt(
        text) == PRIOR_REFERENCE_VARIANT_PROMPT else text


def upgrade_profile_outfit_lines(text):
    """A profile prompt's JSON shape line and rules line that are still the defaults from before the outfit
    reference sheets become the current ones (the rest of the prompt, edited or not, stays)."""
    import prompt_defaults as pd

    text = str(text)
    if pd.PRE_SHEETS_PROFILE_JSON_LINE not in text and pd.PRE_SHEETS_PROFILE_RULES_LINE not in text:
        return text
    current = pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT.split('\n')
    new_json = next(line for line in current if line.startswith('{"appearance"'))
    new_rules = next(line for line in current if line.startswith('Keep to what the passages'))
    lines = text.split('\n')
    for index, line in enumerate(lines):
        ending = '\r' if line.endswith('\r') else ''
        if line.rstrip('\r').strip() == pd.PRE_SHEETS_PROFILE_JSON_LINE:
            lines[index] = new_json + ending
        elif line.rstrip('\r').strip() == pd.PRE_SHEETS_PROFILE_RULES_LINE:
            lines[index] = new_rules + ending
    return '\n'.join(lines)


def _insert_line(text, line, after=(), before=()):
    """``text`` with ``line`` added after the first line holding one of ``after``, else before the first line
    starting with one of ``before``, else at the end."""
    text = str(text)
    crlf = '\r\n' in text
    lines = text.replace('\r\n', '\n').split('\n')
    for index, item in enumerate(lines):
        if any(token in item for token in after):
            lines.insert(index + 1, line)
            break
    else:
        for index, item in enumerate(lines):
            if any(item.lstrip().startswith(token) for token in before):
                lines.insert(index, line)
                break
        else:
            while lines and not lines[-1].strip():
                lines.pop()
            lines.append(line)
    out = '\n'.join(lines)
    return out.replace('\n', '\r\n') if crlf else out


def migrate_planner_prompt(text):
    """A planner prompt without ``{priority_characters}`` gets a ``{priority_characters}`` line right after the
    ``{character_names}`` line (else before "Reply with JSON only" / the chapter, else at the end). Idempotent."""
    text = str(text)
    if '{priority_characters}' in text:
        return text
    return _insert_line(text, '{priority_characters}', after=('{character_names}',),
                        before=('Reply with JSON only', 'Chapter: {chapter_title}', '{paragraphs}'))


def migrate_reference_prompt(text):
    """A reference-art prompt without ``{sheet_outfit}`` gets a "This sheet: {sheet_outfit}" line right above
    its ``{reference_list}`` line (else at the end). Idempotent."""
    text = str(text)
    if '{sheet_outfit}' in text:
        return text
    return _insert_line(text, 'This sheet: {sheet_outfit}', before=('{reference_list}',))


#: config key of the one-time prompt migrations done (a list of ids): a saved prompt is migrated once, so a line
#: the user removes afterwards stays removed
PROMPT_MIGRATIONS_KEY = 'interactive_images_prompt_migrations'
#: 2026-12: the {priority_characters} planner line and the "This sheet: {sheet_outfit}" reference line
SHEETS_PRIORITY_MIGRATION = 'sheets_priority'


#: 2026-12: the ``sheet_outfit_bare`` placeholder text's old default (no accessories at all) becomes the new one (the
#: accessories the character wears in the attached art-style pictures stay)
SHEET_ACCESSORIES_MIGRATION = 'sheet_outfit_accessories'
#: 2026-12-21: the ``sheet_outfit_bare`` default of 2026-12-18 ("in the attached art-style pictures": an outfit
#: sheet's only attached picture is the first sheet) becomes "in the attached pictures"
SHEET_ATTACHED_PICTURES_MIGRATION = 'sheet_outfit_attached_pictures'


def prompt_migration_pending(config, migration=SHEETS_PRIORITY_MIGRATION):
    done = (config or {}).get(PROMPT_MIGRATIONS_KEY)
    return not (isinstance(done, list) and migration in done)


def mark_prompt_migration_done(config, migration=SHEETS_PRIORITY_MIGRATION):
    done = config.get(PROMPT_MIGRATIONS_KEY)
    done = list(done) if isinstance(done, list) else []
    if migration not in done:
        done.append(migration)
    config[PROMPT_MIGRATIONS_KEY] = done


def upgrade_sheet_outfit_bare(text):
    """A stored ``sheet_outfit_bare`` text that is exactly an old default becomes the new default; an edited
    text stays."""
    return _SHEET_OUTFIT_BARE_TEXT if text in (OLD_SHEET_OUTFIT_BARE_TEXT, ART_STYLE_SHEET_OUTFIT_BARE_TEXT) else text


#: 2026-12-20: the ``style_reference`` placeholder text's old default (draw in exactly this picture's style, which
#: made the model copy the reference sheet's character) becomes the art-style-only one
STYLE_REFERENCE_ART_ONLY_MIGRATION = 'style_reference_art_only'
#: 2026-12-31: the art-style-only default ("like this picture's character only where the description matches") becomes
#: the one that reuses none of the picture's characters
STYLE_REFERENCE_NO_REUSE_MIGRATION = 'style_reference_no_reuse'


def upgrade_style_reference_text(text):
    """A stored ``style_reference`` text that is exactly an old default becomes the new default; an edited text
    stays."""
    return _STYLE_REFERENCE_TEXT if text in (OLD_STYLE_REFERENCE_TEXT, ART_ONLY_STYLE_REFERENCE_TEXT) else text


#: 2026-12-31: the ``expand_style_reference`` default that said nothing about the layout (the model framed one character
#: in the center) becomes the one with all characters at the same size
EXPAND_STYLE_NO_CENTER_MIGRATION = 'expand_style_no_center'


def _placeholder_text_migrations():
    """``[(migration id, placeholder text name, its old default, its new default)]``, oldest first."""
    return [(SHEET_ACCESSORIES_MIGRATION, 'sheet_outfit_bare', OLD_SHEET_OUTFIT_BARE_TEXT,
             ART_STYLE_SHEET_OUTFIT_BARE_TEXT),
            (SHEET_ATTACHED_PICTURES_MIGRATION, 'sheet_outfit_bare', ART_STYLE_SHEET_OUTFIT_BARE_TEXT,
             _SHEET_OUTFIT_BARE_TEXT),
            (STYLE_REFERENCE_ART_ONLY_MIGRATION, 'style_reference', OLD_STYLE_REFERENCE_TEXT,
             ART_ONLY_STYLE_REFERENCE_TEXT),
            (STYLE_REFERENCE_NO_REUSE_MIGRATION, 'style_reference', ART_ONLY_STYLE_REFERENCE_TEXT,
             _STYLE_REFERENCE_TEXT),
            (EXPAND_STYLE_NO_CENTER_MIGRATION, 'expand_style_reference', OLD_EXPAND_STYLE_TEXT, _EXPAND_STYLE_TEXT)]


def migrate_placeholder_texts(config):
    """The one-time placeholder text migrations (:data:`SHEET_ACCESSORIES_MIGRATION`,
    :data:`SHEET_ATTACHED_PICTURES_MIGRATION`, :data:`STYLE_REFERENCE_ART_ONLY_MIGRATION`,
    :data:`STYLE_REFERENCE_NO_REUSE_MIGRATION`, :data:`EXPAND_STYLE_NO_CENTER_MIGRATION`): a stored text equal to the
    old default is replaced by the new default, then the migration is marked done (a later copy of the old text, typed
    by you, stays). Idempotent.
    Returns True when a stored text changed."""
    if not isinstance(config, dict):
        return False
    changed = False
    for migration, name, old, new in _placeholder_text_migrations():
        if not prompt_migration_pending(config, migration):
            continue
        stored = config.get(PLACEHOLDER_TEXTS_KEY)
        if isinstance(stored, dict) and stored.get(name) == old:
            stored = dict(stored)
            stored[name] = new
            config[PLACEHOLDER_TEXTS_KEY] = stored
            changed = True
        mark_prompt_migration_done(config, migration)
    return changed


#: the art style default before 9.15.33: "clean line art, cel shading" contradicted an attached art-style picture
#: (the drawing kept less of the picture's own style)
OLD_DEFAULT_ART_STYLE = 'Anime illustration, clean line art, cel shading'


def upgrade_old_art_style(text):
    """A stored art style that is exactly the earlier default becomes the current one; an edited style stays."""
    return DEFAULTS['interactive_images_art_style'] if str(text) == OLD_DEFAULT_ART_STYLE else text


#: the object reference sheet default of the first Auto Expand Profiles pass (285 characters; no "thing, not a
#: character" sentence and no ``{character_profile}`` line, the object had no profile): a stored copy of it gets
#: the current default
OLD_OBJECT_REFERENCE_PROMPT = (
    "Art style: {art_style}\nObject reference sheet of {character_name}: the same object drawn from the front, "
    "side and back, plus a close-up of its details, plain light background, no people, no text. Every view shows "
    "the same object with the same details.\n{glossary_entry}\n{reference_list}")


def upgrade_old_object_reference_prompt(text):
    """A stored object reference sheet prompt that is exactly the first pass's default becomes the current default;
    any text the user edited stays as it is."""
    import prompt_defaults as pd

    return pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT if str(text) == OLD_OBJECT_REFERENCE_PROMPT else text


#: the object profile default of 9.15.35 (a bare "unspecified" reply for a thing that cannot be seen, which lost the
#: comment): a stored copy of it gets the current default
PRIOR_OBJECT_PROFILE_PROMPT = (
    'Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n'
    'If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, reply '
    'with only the word unspecified.\n'
    '{glossary_entry}\n'
    'Passages from the novel that mention {character_name}:\n'
    '{passages}\n'
    'Otherwise reply with only this JSON object, filled in:\n'
    '{"appearance": {"shape": "", "size": "", "materials": "", "colours": "", "details": ""}, "comment": ""}\n'
    'Keep to what the passages and the glossary say. Write "unspecified" for any detail they do not give. "details" '
    'is any visible feature that identifies it at a glance; "comment" is anything else about it.')

#: a draft of the current default that never shipped ("appearance": "unspecified" written into the one JSON object):
#: a stored copy of it gets the current default too
DRAFT_OBJECT_PROFILE_PROMPT = (
    'Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n'
    '{glossary_entry}\n'
    'Passages from the novel that mention {character_name}:\n'
    '{passages}\n'
    'Reply with only this JSON object, filled in:\n'
    '{"appearance": {"shape": "", "size": "", "materials": "", "colours": "", "details": ""}, "comment": ""}\n'
    'If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, write '
    '"appearance": "unspecified" and still fill in "comment".\n'
    'Keep to what the passages and the glossary say. Write "unspecified" for any detail they do not give. "details" '
    'is any visible feature that identifies it at a glance; "comment" is anything else about it.')


#: the object profile default of 2026-12-20 (the not-visible reply was {"appearance": "unspecified", ...}, before the
#: profile's "type" field): a stored copy of it gets the current default
UNTYPED_OBJECT_PROFILE_PROMPT = (
    'Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n'
    '{glossary_entry}\n'
    'Passages from the novel that mention {character_name}:\n'
    '{passages}\n'
    'Reply with only this JSON object, filled in:\n'
    '{"appearance": {"shape": "", "size": "", "materials": "", "colours": "", "details": ""}, "comment": ""}\n'
    'If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, reply '
    'instead with only {"appearance": "unspecified", "comment": ""}, the comment filled in.\n'
    'Keep to what the passages and the glossary say. Write "unspecified" for any detail they do not give. "details" '
    'is any visible feature that identifies it at a glance; "comment" is anything else about it.')


def upgrade_old_object_profile_prompt(text):
    """A stored object profile prompt that is an earlier default (:data:`PRIOR_OBJECT_PROFILE_PROMPT`,
    :data:`DRAFT_OBJECT_PROFILE_PROMPT` or :data:`UNTYPED_OBJECT_PROFILE_PROMPT`, line endings and trailing
    whitespace ignored) becomes the current default; any text the user edited stays as it is."""
    import prompt_defaults as pd

    if _norm_prompt(text) in (PRIOR_OBJECT_PROFILE_PROMPT, DRAFT_OBJECT_PROFILE_PROMPT, UNTYPED_OBJECT_PROFILE_PROMPT):
        return pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT
    return text


#: the reference-art default before the ``{reference_list}`` line
PRIOR_DEFAULT_REFERENCE_PROMPT = (
    "Art style: {art_style}\nCharacter reference sheet of {character_name}: full body, front view, neutral pose, plain "
    "light background, no text.\n{glossary_entry}\nAppearance: {character_profile}")


def settings_from_config(config):
    """The step's settings from an owner config (the active profile's prompts are its runtime keys)."""
    import prompt_defaults as pd

    migrate = prompt_migration_pending(config)

    def prompt(key, default):
        value = (config or {}).get(key)
        if value is not None and key == 'interactive_images_planner_prompt':
            value = upgrade_draft_planner(value)
            if migrate and str(value).strip():
                value = migrate_planner_prompt(value)
        if value is not None and key == 'interactive_images_image_prompt':
            value = upgrade_old_image_prompt(value)
        if value is not None and key == 'interactive_images_reference_prompt':
            value = upgrade_old_reference_prompt(value)
            if migrate and str(value).strip():
                value = migrate_reference_prompt(value)
        if value is not None and key == 'interactive_images_reference_variant_prompt':
            value = upgrade_old_reference_variant_prompt(value)
        if value is not None and key == 'interactive_images_profile_prompt':
            value = upgrade_old_profile_prompt(value)
        if value is not None and key == 'interactive_images_object_reference_prompt':
            value = upgrade_old_object_reference_prompt(value)
        if value is not None and key == 'interactive_images_object_profile_prompt':
            value = upgrade_old_object_profile_prompt(value)
        return default if value is None else str(value)

    def nonblank(key, default):
        value = prompt(key, default)
        return value if value.strip() else default

    try:
        max_refs = int(_cfg(config, 'interactive_images_max_references'))
    except (TypeError, ValueError):
        max_refs = 5
    try:
        budget = int(_cfg(config, 'interactive_images_planner_max_input_tokens') or 0)
    except (TypeError, ValueError):
        budget = 0
    auto_limit = parse_auto_limit(_cfg(config, 'interactive_images_auto_limit'))
    per_chapter_auto = is_auto_per_chapter(_cfg(config, 'interactive_images_per_chapter'))
    return InteractiveImagesSettings(
        text_model=str(_cfg(config, 'interactive_images_text_model') or '').strip(),
        image_model=str(_cfg(config, 'interactive_images_image_model') or '').strip(),
        per_chapter=auto_limit if per_chapter_auto else parse_per_chapter(_cfg(config, 'interactive_images_per_chapter')),
        per_chapter_auto=per_chapter_auto,
        auto_limit=auto_limit,
        skip_without_glossary=_bool(_cfg(config, 'interactive_images_skip_without_glossary')),
        image_workers=parse_image_workers(_cfg(config, 'interactive_images_image_workers')),
        max_references=max(0, min(MAX_REFERENCES, max_refs)),
        resolution=str(_cfg(config, 'interactive_images_resolution') or '1K'),
        aspect_ratio=str(_cfg(config, 'interactive_images_aspect_ratio') or 'auto'),
        planner_max_input_tokens=max(0, budget),
        reference_line=str(_cfg(config, 'interactive_images_reference_line') or ''),
        planner_prompt=prompt('interactive_images_planner_prompt', pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT),
        image_system_prompt=prompt('interactive_images_image_system_prompt',
                                   pd.DEFAULT_INTERACTIVE_IMAGES_IMAGE_SYSTEM_PROMPT),
        image_prompt=prompt('interactive_images_image_prompt', pd.DEFAULT_INTERACTIVE_IMAGES_IMAGE_PROMPT),
        css_prompt=prompt('interactive_images_css_prompt', pd.DEFAULT_INTERACTIVE_IMAGES_CSS_PROMPT),
        auto_after_translation=_bool(_cfg(config, 'interactive_images_auto_after_translation')),
        recompile_after=_bool(_cfg(config, 'interactive_images_recompile_after')),
        css_enabled=_bool(_cfg(config, 'interactive_css_enabled')),
        css_preset=str(_cfg(config, 'interactive_css_preset') or 'Classic Book'),
        include_gender=_bool(_cfg(config, 'interactive_images_include_gender')),
        subjects=coerce_setting('interactive_images_subjects', _cfg(config, 'interactive_images_subjects')),
        art_style=upgrade_old_art_style(str(_cfg(config, 'interactive_images_art_style')).strip()),
        aspect_choices=tuple(coerce_aspect_choices(_cfg(config, 'interactive_images_aspect_choices'))),
        placeholder_texts=stored_placeholder_texts(config),
        # a blank character prompt is never meant (a client that does not know these fields saves them empty)
        profile_prompt=nonblank('interactive_images_profile_prompt', pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT),
        reference_prompt=nonblank('interactive_images_reference_prompt',
                                  pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT),
        reference_variant_prompt=nonblank('interactive_images_reference_variant_prompt',
                                          pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT),
        object_reference_prompt=nonblank('interactive_images_object_reference_prompt',
                                         pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT),
        object_profile_prompt=nonblank('interactive_images_object_profile_prompt',
                                       pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT),
        entry_types=entry_types_from_config(config),
        reference_sheets=coerce_setting('interactive_images_reference_sheets',
                                        _cfg(config, 'interactive_images_reference_sheets')),
        reference_sheets_sent=coerce_setting('interactive_images_reference_sheets_sent',
                                             _cfg(config, 'interactive_images_reference_sheets_sent')),
        reference_mode=coerce_setting('interactive_images_reference_mode', _cfg(config, 'interactive_images_reference_mode')),
        reference_custom_types=tuple(coerce_setting('interactive_images_reference_custom_types',
                                                    _cfg(config, 'interactive_images_reference_custom_types'))),
        auto_expand=_bool(_cfg(config, 'interactive_images_auto_expand')),
        auto_expand_mode=coerce_setting('interactive_images_auto_expand_mode',
                                        _cfg(config, 'interactive_images_auto_expand_mode')),
        auto_expand_custom_types=tuple(coerce_setting('interactive_images_auto_expand_custom_types',
                                                      _cfg(config, 'interactive_images_auto_expand_custom_types'))),
        reference_min_chars=coerce_setting('interactive_images_reference_min_chars',
                                           _cfg(config, 'interactive_images_reference_min_chars')),
        reference_max_characters=coerce_setting('interactive_images_reference_max_characters',
                                                _cfg(config, 'interactive_images_reference_max_characters')),
        reference_auto=_bool(_cfg(config, 'interactive_images_reference_auto')),
        skip_unspecified_art=_bool(_cfg(config, 'interactive_images_skip_unspecified_art')),
        profile_max_passages=coerce_setting('interactive_images_profile_max_passages',
                                            _cfg(config, 'interactive_images_profile_max_passages')),
        media=normalize_media(_cfg(config, 'interactive_images_media')),
        tts=_bool(_cfg(config, 'interactive_images_tts')),
        gif_prompt=nonblank('interactive_images_gif_prompt', pd.DEFAULT_INTERACTIVE_IMAGES_GIF_PROMPT),
        video_model=str(_cfg(config, 'interactive_images_video_model') or '').strip(),
        # the Video output mode's keys, shared (its default clip is 60 s, a GIF's is 5: never set = 5)
        video_duration=video_value(config, VIDEO_DURATION_KEY),
        video_resolution=video_value(config, VIDEO_RESOLUTION_KEY),
        style_reference=coerce_style_reference(_cfg(config, STYLE_REFERENCE_KEY)),
        style_reference_path=str(_cfg(config, STYLE_REFERENCE_PATH_KEY) or '').strip(),
        style_reference_expanded=expanded_references(config),
        style_reference_expanded_path=str(_cfg(config, STYLE_REFERENCE_EXPANDED_PATH_KEY) or '').strip(),
        style_reference_crops=dict(_cfg(config, STYLE_REFERENCE_CROPS_KEY) or {})
        if isinstance(_cfg(config, STYLE_REFERENCE_CROPS_KEY), dict) else {},
    )


def resolve_video_model(config, settings):
    """The model GIF mode asks for clips: the Video model setting, else the main model when it is a video model
    (by name, as the API client routes them), else ''."""
    if settings.video_model:
        return settings.video_model
    main = str((config or {}).get('model') or '').strip()
    try:
        from unified_api_client import UnifiedClient
        return main if main and UnifiedClient._is_video_gen_model(main) else ''
    except Exception:
        return ''


# ---------------------------------------------------------------------------------------------
# Placeholder texts (the user-editable expansions of the placeholders the step fills)
# ---------------------------------------------------------------------------------------------
#
# Nothing the step sends to a model is written in code. Every sentence, label or word that reaches a request
# comes from (a) the profile's own prompts or (b) one of the texts below, each of which the user can edit
# (desktop: right-click a prompt editor > "Edit placeholder text...", mobile: Profile > Placeholder texts).
# The stored overrides are ``{name: text}`` in ``interactive_images_placeholder_texts``; ``reference_line``
# keeps its own older key. An empty text expands to nothing.

PLACEHOLDER_TEXTS_KEY = 'interactive_images_placeholder_texts'
REFERENCE_LINE_KEY = 'interactive_images_reference_line'

_CHARACTER_GENDER_TEXT = '{name} ({gender})'
_REFERENCE_LINE_TEXT = DEFAULTS[REFERENCE_LINE_KEY]
_GLOSSARY_ENTRY_LINE_TEXT = '{name}: {description}'
_GENDER_LINE_TEXT = 'Gender: {gender}'
_PROFILE_LINE_TEXT = '{name}: {profile}'
_NARRATOR_LINE_TEXT = '{name} tells the story: "I" and "my" in the passages are {name}.'
# owner-approved wording (2026-12-18)
_PRIORITY_CHARACTERS_TEXT = 'Show these characters in more of the pictures, most important first: {names}.'
# owner-approved wording (2026-12-18; "in the attached pictures" 2026-12-21): the accessories the character wears
# in the attached pictures stay
_SHEET_OUTFIT_BARE_TEXT = ('{outfit}, with only the accessories this character wears in the attached pictures: '
                           'no other mask, goggles, glasses, headband, hat or jewellery.')
#: the ``sheet_outfit_bare`` default of 2026-12-18 (:data:`SHEET_ATTACHED_PICTURES_MIGRATION` replaces a stored copy)
ART_STYLE_SHEET_OUTFIT_BARE_TEXT = ('{outfit}, with only the accessories this character wears in the attached '
                                    'art-style pictures: no other mask, goggles, glasses, headband, hat or jewellery.')
#: the ``sheet_outfit_bare`` default before 2026-12-18 (:data:`SHEET_ACCESSORIES_MIGRATION` replaces a stored copy)
OLD_SHEET_OUTFIT_BARE_TEXT = '{outfit}, with no accessories: no mask, goggles, glasses, headband, hat or jewellery.'
# owner-approved wording (2026-12-31): the art-style picture is for the style only; none of its characters is drawn again
_STYLE_REFERENCE_TEXT = ("art style reference: use only its art style (line weight, eye style, shading and colours). "
                         "Do not reuse any of its characters: draw the character as described")
#: the ``style_reference`` default before 2026-12-31 (:data:`STYLE_REFERENCE_NO_REUSE_MIGRATION` replaces a stored copy)
ART_ONLY_STYLE_REFERENCE_TEXT = ("art style reference: use only its art style (line weight, eye style, shading and "
                                 "colours), not its character: draw the character as described, like this picture's "
                                 "character only where the description matches")
# owner-approved wording (2026-12-31)
_EXPAND_STYLE_TEXT = ("Create 1 image with over 8 unique characters in the same art style as the attached art style "
                      "reference, excluding the characters seen in the reference. Show all the characters at the same "
                      "size, spread evenly across the image, with no single character in the center.")
#: the ``expand_style_reference`` default before 2026-12-31 (:data:`EXPAND_STYLE_NO_CENTER_MIGRATION` replaces a stored
#: copy)
OLD_EXPAND_STYLE_TEXT = ("Create 1 image with over 8 unique characters in the same art style as the attached art style "
                         "reference, excluding the characters seen in the reference.")
_CREATE_SHEET_TEXT = 'Create a character reference sheet of the character in the attached image, in the same art style.'
# owner-approved wording (2026-12-31): without the name the image model made one up for the sheet's title
_CREATE_CHARACTER_SHEET_TEXT = ('Create a character reference sheet of {character_name}, the character in the attached '
                                'image, in the same art style. If the sheet shows a name, write it exactly as '
                                '{character_name}.')
#: the ``style_reference`` default before 2026-12-20 (:data:`STYLE_REFERENCE_ART_ONLY_MIGRATION` replaces a stored copy)
OLD_STYLE_REFERENCE_TEXT = ("art style reference: draw in exactly this picture's art style, with the same line "
                            "weight, eye style, shading and colours")
_SHEET_OUTFIT_WITH_TEXT = '{outfit}, wearing {accessories}.'
_SUBJECT_TEXTS = {
    'characters': '',
    'backgrounds': ("Illustrate scenery and places only, with no characters in the picture: leave the "
                    "characters list empty."),
    'both': ("You may also pick scenery or establishing moments with no characters in them: leave the "
             "characters list empty for those."),
}


def placeholder_text_defs():
    """``[{'name', 'default', 'note'}]``: the editable placeholder texts, in editor order."""
    return [
        {'name': 'character_gender', 'default': _CHARACTER_GENDER_TEXT,
         'note': ("How a character is written in {character_names} (planner) and {characters} (image prompt) "
                  "when a gender is confidently known (Include gender on; the glossary and the Relations & "
                  "Gender Tracker agree). Tokens: {name}, {gender}. Any other character is just the name. "
                  "An empty text sends no gender.")},
        {'name': 'gender_male', 'default': 'male',
         'note': "The word {gender} stands for when the character is male."},
        {'name': 'gender_female', 'default': 'female',
         'note': "The word {gender} stands for when the character is female."},
        {'name': 'image_subjects_characters', 'default': _SUBJECT_TEXTS['characters'],
         'note': ("{image_subjects} in the planner prompt when Image subjects is Characters (the line is "
                  "removed when this text is empty).")},
        {'name': 'image_subjects_backgrounds', 'default': _SUBJECT_TEXTS['backgrounds'],
         'note': "{image_subjects} in the planner prompt when Image subjects is Backgrounds."},
        {'name': 'image_subjects_both', 'default': _SUBJECT_TEXTS['both'],
         'note': "{image_subjects} in the planner prompt when Image subjects is Both."},
        {'name': 'style_reference', 'default': _STYLE_REFERENCE_TEXT,
         'note': "{name} in a reference line for an art-style image (a character image uses the character's name)."},
        {'name': 'expand_style_reference', 'default': _EXPAND_STYLE_TEXT,
         'note': "The whole request of Expand Art style reference, sent with the selected art style picture."},
        {'name': 'create_reference_sheet', 'default': _CREATE_SHEET_TEXT,
         'note': "The whole request of Create Reference sheet, sent with your picture."},
        {'name': 'create_character_sheet', 'default': _CREATE_CHARACTER_SHEET_TEXT,
         'note': ("The whole request of Create reference sheet… on a character's picture, sent with that picture. "
                  "Tokens: {character_name}.")},
        {'name': 'reference_line', 'default': _REFERENCE_LINE_TEXT,
         'note': ("One line of {reference_list} in the image prompt per attached reference image. "
                  "Tokens: {n} (1, 2, ...), {name}.")},
        {'name': 'glossary_entry_line', 'default': _GLOSSARY_ENTRY_LINE_TEXT,
         'note': ("One line of {glossary_entries} in the image prompt per glossary entry relevant to the picture, "
                  "and the {glossary_entry} of the character profile and reference prompts. "
                  "Tokens: {name}, {description}. An entry without a description is just its name.")},
        {'name': 'gender_line', 'default': _GENDER_LINE_TEXT,
         'note': ("{gender} in the character profile prompt when the character's gender is confidently known "
                  "(Include gender on; the glossary and the Relations & Gender Tracker agree); otherwise its "
                  "line is removed. Token: {gender} (the male or female text).")},
        {'name': 'character_profile_line', 'default': _PROFILE_LINE_TEXT,
         'note': ("One line of {character_profiles} in the image prompt per pictured character that has a "
                  "profile. Tokens: {name}, {profile}.")},
        {'name': 'narrator_line', 'default': _NARRATOR_LINE_TEXT,
         'note': ("{narrator} in the character profile prompt of the book's narrator (the Narrator box on its "
                  "card: the story is told in the first person and its \"I\" passages go with the profile); "
                  "otherwise its line is removed. Token: {name}.")},
        {'name': 'priority_characters', 'default': _PRIORITY_CHARACTERS_TEXT,
         'note': ("{priority_characters} in the planner prompt: the characters with a priority above 0 (the slider "
                  "on their card), highest first. Token: {names}. With no priority set its line is removed.")},
        {'name': 'sheet_outfit_bare', 'default': _SHEET_OUTFIT_BARE_TEXT,
         'note': ("{sheet_outfit} in the character art prompts for a reference sheet without accessories. "
                  "Token: {outfit} (the outfit's clothes and shoes).")},
        {'name': 'sheet_outfit_with', 'default': _SHEET_OUTFIT_WITH_TEXT,
         'note': ("{sheet_outfit} in the character art prompts for a reference sheet with accessories. "
                  "Tokens: {outfit}, {accessories} (the accessories worn on that sheet).")},
    ]


#: The ``{tokens}`` a placeholder text may contain (the editors list them next to the text).
PLACEHOLDER_TEXT_TOKENS = {'character_gender': ('name', 'gender'), 'reference_line': ('n', 'name'),
                           'glossary_entry_line': ('name', 'description'), 'gender_line': ('gender',),
                           'character_profile_line': ('name', 'profile'), 'narrator_line': ('name',),
                           'priority_characters': ('names',), 'sheet_outfit_bare': ('outfit',),
                           'sheet_outfit_with': ('outfit', 'accessories')}


def placeholder_default(name):
    for item in placeholder_text_defs():
        if item['name'] == name:
            return item['default']
    return ''


def stored_placeholder_texts(config):
    """The stored ``{name: text}`` overrides of an owner config (known names only; ``reference_line`` excluded)."""
    stored = (config or {}).get(PLACEHOLDER_TEXTS_KEY)
    if not isinstance(stored, dict):
        return {}
    known = {item['name'] for item in placeholder_text_defs()} - {'reference_line'}
    texts = {str(k): v for k, v in stored.items() if str(k) in known and isinstance(v, str)}
    for migration, name, old, new in _placeholder_text_migrations():
        if texts.get(name) == old and prompt_migration_pending(config, migration):
            texts[name] = new   # not migrated yet
    return texts


def placeholder_text(source, name):
    """The text placeholder ``name`` expands to. ``source``: an :class:`InteractiveImagesSettings` or an owner
    config (the stored text, else the built-in default)."""
    settings = source if isinstance(source, InteractiveImagesSettings) else settings_from_config(source)
    if name == 'reference_line':
        return settings.reference_line
    stored = settings.placeholder_texts.get(name)
    return placeholder_default(name) if stored is None else stored


def set_placeholder_text(config, name, text):
    """Store ``text`` as placeholder ``name``'s text in ``config`` (a text equal to the default removes the
    override). Returns True when the config changed."""
    text = str(text if text is not None else '')
    default = placeholder_default(name)
    if name == 'reference_line':
        before = config.get(REFERENCE_LINE_KEY)
        config[REFERENCE_LINE_KEY] = text
        return before != text
    stored = dict(stored_placeholder_texts(config))
    before = dict(stored)
    if text == default:
        stored.pop(name, None)
    else:
        stored[name] = text
    config[PLACEHOLDER_TEXTS_KEY] = stored
    return before != stored


def subjects_text(settings):
    """``{image_subjects}``: the editable text of the chosen Image subjects value."""
    return placeholder_text(settings, 'image_subjects_' + settings.subjects)


def priority_characters_text(settings, names, refs):
    """``{priority_characters}``: the ``priority_characters`` placeholder text with ``{names}`` = the ``names``
    (the chapter's character list) whose priority is above 0, highest first, joined with ", "; '' (its line
    removed) when none has one."""
    shown = priority_names(names, refs)
    template = placeholder_text(settings, 'priority_characters')
    if not shown or not template.strip():
        return ''
    return fill_placeholders(template, {'names': ', '.join(shown)})


# ---------------------------------------------------------------------------------------------
# "Fix this image" presets: the built-in ones (prompt_defaults) + the user's own (config
# ``interactive_images_fix_user_presets``), the same store as the interactive style presets
# (interactive_css_presets.user_presets / save_user_preset). A built-in's text can be edited in place: the edit is
# kept in ``interactive_images_fix_builtin_overrides`` ({name: text}, only the edited ones, so a new default text in a
# later version still reaches the presets never edited) and Reset to default drops it
# ---------------------------------------------------------------------------------------------

FIX_USER_PRESETS_KEY = 'interactive_images_fix_user_presets'
FIX_LAST_PRESET_KEY = 'interactive_images_fix_last_preset'
FIX_BUILTIN_OVERRIDES_KEY = 'interactive_images_fix_builtin_overrides'
FIX_RESET_LABEL = "Reset to default"
FIX_RESET_TOOLTIP = "Put this built-in preset's own text back"
#: The placeholder a fix text may hold: the reference images sent with it (the reference line text, one per image).
FIX_PLACEHOLDERS = ('reference_list',)


def fix_builtin_presets():
    """``{name: text}`` of the built-in fix presets, in their order."""
    import prompt_defaults as pd
    return dict(pd.INTERACTIVE_IMAGES_FIX_PRESETS)


def fix_default_preset():
    import prompt_defaults as pd
    return pd.INTERACTIVE_IMAGES_FIX_PRESETS[0][0]


def is_builtin_fix_preset(name):
    return name in fix_builtin_presets()


def fix_user_presets(config):
    raw = (config or {}).get(FIX_USER_PRESETS_KEY) or {}
    if not isinstance(raw, dict):
        return {}
    return {str(name): str(text) for name, text in raw.items()
            if isinstance(name, str) and name.strip() and isinstance(text, str)}


def fix_builtin_overrides(config):
    """``{built-in name: your text}``: the built-in presets whose text you edited."""
    raw = (config or {}).get(FIX_BUILTIN_OVERRIDES_KEY) or {}
    if not isinstance(raw, dict):
        return {}
    builtins = fix_builtin_presets()
    return {name: text for name, text in raw.items() if name in builtins and isinstance(text, str)}


def fix_preset_default(name):
    """The built-in text of preset ``name`` (None for one of yours or an unknown name)."""
    return fix_builtin_presets().get(name)


def is_fix_preset_edited(config, name):
    """Whether built-in preset ``name`` has your own text (Reset to default puts its text back)."""
    default = fix_preset_default(name)
    return default is not None and fix_builtin_overrides(config).get(name, default) != default


def fix_preset_names(config=None):
    """Built-ins first, then the user's presets (sorted)."""
    builtins = fix_builtin_presets()
    users = [name for name in sorted(fix_user_presets(config), key=str.casefold) if name not in builtins]
    return list(builtins) + users


def fix_preset_text(config, name):
    """The text of fix preset ``name`` (None when unknown)."""
    builtins = fix_builtin_presets()
    if name in builtins:
        return fix_builtin_overrides(config).get(name, builtins[name])
    return fix_user_presets(config).get(name)


def last_fix_preset(config):
    """The preset the dialog opens with: the last one used, else the default."""
    name = str((config or {}).get(FIX_LAST_PRESET_KEY) or '')
    return name if fix_preset_text(config, name) is not None else fix_default_preset()


def save_fix_preset(config, name, text):
    """Store a user fix preset; returns its name. Built-in names and empty names / texts are refused."""
    name = ' '.join(str(name or '').split())
    if not name:
        raise ValueError("A preset needs a name")
    if is_builtin_fix_preset(name):
        raise ValueError(f"'{name}' is a built-in preset; save your text under another name")
    if not str(text or '').strip():
        raise ValueError("The preset text is empty")
    stored = fix_user_presets(config)
    stored[name] = str(text)
    config[FIX_USER_PRESETS_KEY] = stored
    return name


def set_fix_preset_text(config, name, text):
    """Keep ``text`` as preset ``name``'s text: a built-in keeps it as your edit (its own text again drops the edit),
    one of yours is updated. Returns whether the stored text changed; an unknown name or an empty text is refused."""
    text = str(text or '')
    if not text.strip():
        raise ValueError("The preset text is empty")
    default = fix_preset_default(name)
    if default is not None:
        overrides = fix_builtin_overrides(config)
        before = overrides.get(name, default)
        if text == default:
            overrides.pop(name, None)
        else:
            overrides[name] = text
        if overrides:
            config[FIX_BUILTIN_OVERRIDES_KEY] = overrides
        else:
            config.pop(FIX_BUILTIN_OVERRIDES_KEY, None)
        return before != text
    stored = fix_user_presets(config)
    if name not in stored:
        raise ValueError(f"'{name}' is not a preset")
    changed = stored[name] != text
    stored[name] = text
    config[FIX_USER_PRESETS_KEY] = stored
    return changed


def reset_fix_preset(config, name):
    """**Reset to default**: built-in preset ``name`` gets its own text back. Returns that text (None: not a
    built-in)."""
    default = fix_preset_default(name)
    if default is None:
        return None
    overrides = fix_builtin_overrides(config)
    overrides.pop(name, None)
    if overrides:
        config[FIX_BUILTIN_OVERRIDES_KEY] = overrides
    else:
        config.pop(FIX_BUILTIN_OVERRIDES_KEY, None)
    return default


def delete_fix_preset(config, name):
    stored = fix_user_presets(config)
    if name not in stored:
        return False
    del stored[name]
    config[FIX_USER_PRESETS_KEY] = stored
    if config.get(FIX_LAST_PRESET_KEY) == name:
        config.pop(FIX_LAST_PRESET_KEY, None)
    return True


def aspect_ratio_for_size(width, height):
    """The ratio of :data:`ASPECT_CHOICES` closest to ``width`` x ``height`` ('' when the size is unknown)."""
    import math
    try:
        width, height = float(width), float(height)
    except (TypeError, ValueError):
        return ''
    if width <= 0 or height <= 0:
        return ''
    target = math.log(width / height)

    def distance(ratio):
        w, h = ratio.split(':')
        return abs(math.log(float(w) / float(h)) - target)
    return min(ASPECT_CHOICES, key=distance)


#: The prompt editors of a profile: field -> the placeholders its request replaces.
PROMPT_FIELD_PLACEHOLDERS = {
    'planner': PLANNER_PLACEHOLDERS, 'image': IMAGE_PLACEHOLDERS, 'image_system': (), 'css': CSS_PLACEHOLDERS,
    'gif': GIF_PLACEHOLDERS,
    'profile': PROFILE_PLACEHOLDERS, 'reference': REFERENCE_PLACEHOLDERS,
    'reference_variant': REFERENCE_VARIANT_PLACEHOLDERS, 'object_reference': OBJECT_REFERENCE_PLACEHOLDERS,
    'object_profile': OBJECT_PROFILE_PLACEHOLDERS,
}
_CHARACTER_PREVIEW_LIMIT = 12


def prompt_placeholder_values(field, config, output_dir=None, owner=None):
    """``{name: value}`` of the placeholders of one prompt editor (``planner`` / ``image`` / ``image_system`` /
    ``css``), what each says now, for the placeholder tooltips (desktop hover, mobile value sheet). A value is a
    str or a ``prompt_defaults.placeholder_value_parts`` dict. UI only: nothing here is ever sent to a model.

    ``config``: the settings the editor shows now (a dict with the ``interactive_images_*`` keys);
    ``output_dir``: the selected book, for its characters (glossary + gender rule); None = describe only."""
    import interactive_css_presets as presets

    settings = settings_from_config(config)
    values = {}

    def per_request(text):
        return {'per_request': True, 'text': text}

    if field == 'planner':
        values['images_per_chapter'] = {
            'text': f"Auto (up to {settings.auto_limit})" if settings.per_chapter_auto else str(settings.per_chapter),
            'extra': ("The Images per chapter setting (Auto: one per character the chapter mentions, at most the "
                      "Auto limit; 0 = styles only).")}
        subject = subjects_text(settings)
        values['image_subjects'] = {
            'text': subject,
            'extra': f"Image subjects: {settings.subjects}. Edit it under Placeholder texts; empty removes its line."}
        if not settings.css_enabled:
            values['css_classes'] = {'active': False, 'inactive': "Inactive right now: interactive styles are off, "
                                                                  "so the list of style classes is empty."}
        else:
            name = presets.active_preset_name(config)
            css = presets.preset_css(config, name) or presets.BUILTIN_PRESETS[presets.DEFAULT_PRESET]
            values['css_classes'] = {
                'text': '\n'.join(presets.assignable_classes(css)),
                'extra': f"The classes of the active style ({name}) the planner may assign."}
        values['priority_characters'] = per_request(
            "the priority characters text naming the characters with a priority above 0 (the slider on their card), "
            "highest first; with none its line is removed.")
        values['chapter_title'] = per_request("the title of the chapter being planned.")
        values['paragraphs'] = per_request("the chapter's numbered paragraphs (several requests for a long chapter).")
        if not output_dir:
            values['character_names'] = per_request(
                "the book's glossary characters, each with a gender only when it is confident.")
        else:
            glossary = find_book_glossary(output_dir, owner)
            entries = load_glossary_entries(output_dir, glossary, config=config) if glossary else []
            refs = load_references(output_dir)
            names = by_priority(character_names(entries, refs), refs)
            priority = priority_characters_text(settings, names, refs)
            values['priority_characters'] = {
                'text': priority,
                'extra': ("The selected book's characters with a priority above 0, highest first." if priority else
                          "No character of the selected book has a priority: its line is removed.")}
            tracker = load_gender_tracker(output_dir, glossary) if settings.include_gender else {}
            genders = character_genders(entries, tracker) if settings.include_gender else {}
            lines = [format_character(name, genders.get(name), settings) for name in names]
            more = len(lines) - _CHARACTER_PREVIEW_LIMIT
            text = '\n'.join(lines[:_CHARACTER_PREVIEW_LIMIT]) + (f"\n... and {more} more" if more > 0 else '')
            values['character_names'] = {
                'text': text,
                'extra': ("The selected book's glossary characters (a gender only when confident)."
                          if lines else "The selected book's glossary has no characters.")}
    elif field in ('image', 'gif'):
        values['scene_prompt'] = per_request("the planned scene description of the image being drawn.")
        values['characters'] = per_request(
            "the characters of that scene (with a gender when confident); a scene without characters removes "
            "its line.")
        values['art_style'] = {
            'text': settings.art_style,
            'extra': "The Art style setting (per prompt profile); an empty text removes its line."}
        values['glossary_entries'] = per_request(
            "one line per glossary entry this picture needs (a character of the scene, or a term the scene "
            "prompt names), each written with the glossary entry line text; no relevant entry removes its line.")
        values['character_profiles'] = per_request(
            "one line per pictured character that has a profile, each written with the character profile line "
            "text; no profile removes its line.")
        values['reference_list'] = per_request(
            "one line per attached reference image: " + fill_placeholders(
                settings.reference_line, {'n': 1, 'name': placeholder_text(settings, 'style_reference')}))
        if field == 'gif':
            values['duration'] = {
                'text': settings.video_duration,
                'extra': "The clip length in seconds (Interactive Images and the Video output mode share it)."}
    elif field == 'profile':
        values['character_name'] = per_request("the character the profile is for (its glossary translated name).")
        values['glossary_entry'] = per_request(
            "the character's glossary line, written with the glossary entry line text.")
        values['gender'] = per_request(
            "the gender line text when the gender is confidently known; otherwise its line is removed.")
        values['passages'] = per_request(
            f"up to {settings.profile_max_passages} paragraphs of the translated chapters that mention the "
            "character, one per line.")
    elif field == 'object_reference':
        values['art_style'] = {
            'text': settings.art_style,
            'extra': "The Art style setting (per prompt profile); an empty text removes its line."}
        values['character_name'] = per_request("the glossary entry (the object) the picture is for.")
        values['glossary_entry'] = per_request(
            "the entry's glossary line, written with the glossary entry line text (its description).")
        values['character_profile'] = per_request(
            "the object's profile (generated from the translated chapters, or edited by you) as \"Shape: ...; "
            "Size: ...\"; no profile removes its line.")
        values['reference_list'] = per_request(
            "one line per attached image of your own (the art-style images, then the other characters' images "
            "you added): " + fill_placeholders(
                settings.reference_line, {'n': 1, 'name': placeholder_text(settings, 'style_reference')})
            + "; with none, its line is removed.")
    elif field == 'object_profile':
        values['character_name'] = per_request("the glossary entry (the object) the profile is for.")
        values['glossary_entry'] = per_request(
            "the entry's glossary line, written with the glossary entry line text.")
        values['passages'] = per_request(
            f"up to {settings.profile_max_passages} paragraphs of the translated chapters that mention the "
            "entry, one per line.")
    elif field in ('reference', 'reference_variant'):
        values['art_style'] = {
            'text': settings.art_style,
            'extra': "The Art style setting (per prompt profile); an empty text removes its line."}
        values['character_name'] = per_request("the character the picture is for.")
        values['glossary_entry'] = per_request(
            "the character's glossary line, written with the glossary entry line text.")
        values['character_profile'] = per_request(
            "the character's profile text (generated or edited), without its outfits when {sheet_outfit} says "
            "what the sheet wears; no profile removes its line.")
        values['sheet_outfit'] = per_request(
            "what this reference sheet wears: the sheet outfit text without or with accessories; a profile that "
            "gives no outfit removes its line.")
        if field == 'reference':
            values['reference_list'] = per_request(
                "one line per attached image of your own (the art-style images, then the other characters' images "
                "you added): " + fill_placeholders(
                    settings.reference_line, {'n': 1, 'name': placeholder_text(settings, 'style_reference')})
                + "; with none, its line is removed.")
        else:
            values['reference_list'] = per_request(
                "the line of the one attached image: the character's sheet this one is drawn from.")
    elif field == 'css':
        values['user_request'] = per_request("what you type in New from prompt.")
        values['css_classes'] = {'text': '\n'.join(presets.CLASS_VOCABULARY),
                                 'extra': "The class vocabulary every interactive style uses."}
    return values


#: What the ``{tokens}`` of a placeholder text stand for (the tooltip of a token in the editors).
PLACEHOLDER_TOKEN_DESCRIPTIONS = {
    'name': "the character's name (in a reference line: the character's name, or the art-style text for a style image).",
    'gender': "the gender word of the character: the male or female placeholder text.",
    'n': "the number of the reference image in the request: 1, 2, ...",
    'description': "the glossary entry's description (its custom description field).",
    'profile': "the character's profile text (generated from the translated chapters, or edited by you).",
    'names': "the characters with a priority above 0, highest first, joined with \", \".",
    'outfit': "the sheet's outfit: its clothes and shoes.",
    'accessories': "the accessories worn on the sheet, joined with \", \" and \" and \".",
}


def describe_placeholder(name, config, output_dir=None, field=None, owner=None):
    """What ``{name}`` says now, for any placeholder the step shows (a prompt placeholder of ``field`` or of any
    prompt, a token of a placeholder text, or an editable placeholder text such as ``character_gender``): a str or
    a ``placeholder_value_parts`` dict. UI only: never sent to a model."""
    for candidate in ([field] if field else ['planner', 'image', 'css']):
        values = prompt_placeholder_values(candidate, config, output_dir, owner)
        if name in values:
            return values[name]
    if name in PLACEHOLDER_TOKEN_DESCRIPTIONS:
        return {'per_request': True, 'text': PLACEHOLDER_TOKEN_DESCRIPTIONS[name]}
    if any(item['name'] == name for item in placeholder_text_defs()):
        return {'text': placeholder_text(config, name), 'extra': "An editable placeholder text."}
    return ''


# ---------------------------------------------------------------------------------------------
# Gender (glossary column + Relations & Gender Tracker), only when it is confident
# ---------------------------------------------------------------------------------------------

#: A gender change that the tracker records counts as dated only when each side has this many observations.
DATED_CHANGE_MIN_OBSERVATIONS = 2


def _gender_class(value):
    """``'male'`` / ``'female'`` for a binary value (aliases resolved), ``'other'`` for any other stated value
    (neutral, nonbinary, mixed, ...), ``''`` for blank / unknown."""
    import gender_tracking as gt

    gender = gt.normalize_gender(value)
    if gender in gt.UNKNOWN_GENDERS:
        return ''
    return gender if gender in gt.BINARY_GENDERS else 'other'


def _dated_gender(entry, chapter_number):
    """The tracker's gender at ``chapter_number`` when the entry records ONE dated change (``male`` then
    ``female`` or the reverse, each side seen at least :data:`DATED_CHANGE_MIN_OBSERVATIONS` times) and the
    chapter is clearly on one side of it; '' otherwise (a flip-flop, a lone outlier, a chapter in the gap or
    no chapter)."""
    import gender_tracking as gt

    try:
        chapter = float(chapter_number)
    except (TypeError, ValueError):
        return ''
    occurrences = sorted((pair for pair in gt.normalized_occurrences(entry)),
                         key=lambda pair: gt.tracker_occurrence_sort_key(pair[0]))
    runs = []   # [gender, count, first chapter number, last chapter number]
    for occurrence, gender in occurrences:
        try:
            number = float(occurrence.get('chapter_num'))
        except (TypeError, ValueError):
            return ''
        if runs and runs[-1][0] == gender:
            runs[-1][1] += 1
            runs[-1][3] = number
        else:
            runs.append([gender, 1, number, number])
    if len(runs) != 2 or any(run[1] < DATED_CHANGE_MIN_OBSERVATIONS for run in runs):
        return ''
    first, second = runs
    if chapter >= second[2]:
        return second[0]
    if chapter <= first[3]:
        return first[0]
    return ''


def tracker_gender(entry, chapter_number=None):
    """``(gender, conflict)`` of one gender-tracker entry: the user's decision when it is male / female; the
    one gender seen when only one was; the gender at ``chapter_number`` when exactly one dated change is
    recorded and the data is unambiguous; otherwise ``('', True)`` (both seen without a clear dated change,
    or a non-binary value mixed with a binary one, or the "Exclude Gender Column" decision). No entry /
    nothing seen = ``('', False)``."""
    import gender_tracking as gt

    if not isinstance(entry, dict):
        return '', False
    decision = gt.normalized_decision(entry)
    if decision in gt.BINARY_GENDERS:
        return decision, False
    if decision == gt.EXCLUDE_DECISION:
        return '', True  # "Exclude Gender Column": several people, never one gender
    counts = gt.gender_counts(entry)
    male, female = counts.get('male', 0), counts.get('female', 0)
    other = sum(count for gender, count in counts.items() if gender not in gt.BINARY_GENDERS)
    if other and (male or female):
        return '', True
    if male and female:
        dated = _dated_gender(entry, chapter_number)
        return (dated, False) if dated else ('', True)
    if male:
        return 'male', False
    if female:
        return 'female', False
    return '', False


def confident_gender(glossary_genders, tracker_entries=(), chapter_number=None):
    """``'male'`` / ``'female'`` when the gender of ONE character is confidently known, else ``''``.

    The rule (the point is to avoid a wrong gender: a missing one only costs a hint):

    * ``glossary_genders``: the gender cells of every glossary row of this character. A stated non-binary value
      (neutral, nonbinary, mixed ...) or rows that disagree = no gender. Blank / unknown = no claim.
    * ``tracker_entries``: the gender-tracker entries of the same character (matched by exact raw name only).
      A conflict (both genders seen without one clear dated change at ``chapter_number``, see
      :func:`tracker_gender`) = no gender, whatever the glossary says.
    * glossary and tracker both claim: they must agree, else no gender. One claims and the other has nothing
      against it: that claim. Neither: no gender.
    """
    classes = {_gender_class(value) for value in glossary_genders or ()} - {''}
    if 'other' in classes or len(classes) > 1:
        return ''
    glossary_claim = next(iter(classes)) if classes else ''
    claims = set()
    for entry in tracker_entries or ():
        claim, conflict = tracker_gender(entry, chapter_number)
        if conflict:
            return ''
        if claim:
            claims.add(claim)
    if len(claims) > 1:
        return ''
    tracker_claim = next(iter(claims)) if claims else ''
    if glossary_claim and tracker_claim and glossary_claim != tracker_claim:
        return ''
    return glossary_claim or tracker_claim


def load_gender_tracker(output_dir, glossary_path=None):
    """The book's gender tracker (``<glossary stem>_gender_tracker.json``; its entries are keyed by the raw
    name), ``{}`` when there is none."""
    path = glossary_path or find_book_glossary(output_dir)
    if not path:
        return {}
    try:
        import gender_tracking as gt

        data = gt.read_json_file(gt.tracker_path_for_glossary(path))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def character_genders(entries, tracker, chapter_number=None):
    """``{display name: 'male' | 'female'}`` for the glossary's characters whose gender is confident
    (:func:`confident_gender`). Rows sharing a display name are one character (their cells must agree); a
    tracker entry is matched by the row's raw name, never by a similar name."""
    import gender_tracking as gt

    rows = {}
    for entry in entries or ():
        kind = str(entry.get('type', '') or '').lower()
        if kind and not kind.startswith('char'):
            continue
        name = _norm_space(entry.get('translated_name') or entry.get('raw_name'))
        if not name:
            continue
        genders, trackers = rows.setdefault(name, ([], []))
        genders.append(entry.get('gender'))
        found = gt.tracker_entry_for_raw(tracker, entry.get('raw_name'))
        if found is not None and all(found is not other for other in trackers):
            trackers.append(found)
    out = {}
    for name, (genders, trackers) in rows.items():
        gender = confident_gender(genders, trackers, chapter_number)
        if gender:
            out[name] = gender
    return out


def format_character(name, gender, settings):
    """The character as the planner / image prompt lists it: the ``character_gender`` placeholder text with
    ``{name}`` and ``{gender}`` (the ``gender_male`` / ``gender_female`` text) when ``gender`` is known and
    Include gender is on, else just the name."""
    if not gender or not settings.include_gender:
        return name
    fmt = placeholder_text(settings, 'character_gender')
    label = placeholder_text(settings, 'gender_' + gender)
    if not fmt.strip() or not label.strip():
        return name
    return fill_placeholders(fmt, {'name': name, 'gender': label})


def relevant_glossary_entries_text(entries, scene, scene_prompt, settings):
    """``{glossary_entries}``: one line per glossary entry this picture needs, in glossary order, each once (by
    display name): an entry whose translated or raw name is one of the picture's characters (``scene``), or whose
    translated name appears as a whole word (case-insensitive) in ``scene_prompt``. Any entry type counts. A line is
    the ``glossary_entry_line`` placeholder text; an entry without a description is just its name."""
    wanted = {_norm_space(name).casefold() for name in scene or () if _norm_space(name)}
    prompt = str(scene_prompt or '')
    if not placeholder_text(settings, 'glossary_entry_line').strip():
        return ''
    lines, seen = [], set()
    for entry in entries or ():
        translated = _norm_space(entry.get('translated_name'))
        raw = _norm_space(entry.get('raw_name'))
        display = translated or raw
        if not display or display.casefold() in seen:
            continue
        relevant = bool({translated.casefold(), raw.casefold()} & wanted - {''})
        if not relevant and translated:
            relevant = re.search(r'(?<!\w)' + re.escape(translated) + r'(?!\w)', prompt, re.I) is not None
        if not relevant:
            continue
        seen.add(display.casefold())
        lines.append(glossary_entry_line(display, entry.get('description'), settings))
        lines += [line for line in folded_entry_lines([entry], settings) if line not in lines]  # its other names
    return '\n'.join(lines)


def glossary_entry_line(name, description, settings):
    """One glossary line: the ``glossary_entry_line`` placeholder text with ``{name}`` and ``{description}``; an
    entry without a description is just its name; an empty placeholder text gives no line ('')."""
    template = placeholder_text(settings, 'glossary_entry_line')
    if not template.strip():
        return ''
    description = _norm_space(description)
    return fill_placeholders(template, {'name': name, 'description': description}) if description else name


# ---------------------------------------------------------------------------------------------
# Characters: which glossary entries get a profile and reference art, and what their requests say
# ---------------------------------------------------------------------------------------------

def entry_letters(text):
    """The number of letters in ``text`` (digits, spaces, hyphens and marks do not count)."""
    return sum(1 for ch in str(text or '') if ch.isalpha())


def filtered_glossary_characters(entries, source):
    """Display names of the glossary entries the filter selects, in glossary order, each once, with no cap: the
    entry types of ``interactive_images_reference_mode`` (Characters / All / Custom types, the Emergency Glossary
    Compliance filter) and names with at least ``interactive_images_reference_min_chars`` letters. ``source``: an
    :class:`InteractiveImagesSettings` or an owner config. An entry without a type counts as a character."""
    from glossary_name_check import entry_type_allowed

    settings = source if isinstance(source, InteractiveImagesSettings) else settings_from_config(source)
    names, seen = [], set()
    for entry in entries or ():
        kind = str(entry.get('type', '') or '').strip().lower() or 'character'
        if not entry_type_allowed(kind, settings.reference_mode, settings.reference_custom_types):
            continue
        name = _norm_space(entry.get('translated_name') or entry.get('raw_name'))
        if not name or name.casefold() in seen or entry_letters(name) < settings.reference_min_chars:
            continue
        seen.add(name.casefold())
        names.append(name)
    return names


def pick_pool(entries):
    """``[(display name, entry type)]`` the Pick characters list offers: every glossary entry of any type, in
    glossary order, each name once (an entry without a type is a character). A pick bypasses the entry-type and
    minimum-letter filters: you chose it."""
    out, seen = [], set()
    for entry in entries or ():
        name = _norm_space(entry.get('translated_name') or entry.get('raw_name'))
        if not name or name.casefold() in seen:
            continue
        seen.add(name.casefold())
        out.append((name, str(entry.get('type', '') or '').strip().lower() or 'character'))
    return out


def pick_pool_names(entries):
    """The display names of :func:`pick_pool`."""
    return [name for name, _kind in pick_pool(entries)]


def pick_links(entries):
    """``{main display name: [(display name, entry type)]}`` of the glossary entries the Relations Tracker links as
    the same character (:func:`merge_same_character_entries`): Pick characters lists them under the main name, in
    blue, and one tick is for all of them (one profile, one reference sheet)."""
    taken = {name.casefold() for name in pick_pool_names(entries)}
    out = {}
    for entry in entries or ():
        main = _norm_space(entry.get('translated_name') or entry.get('raw_name'))
        for other in entry.get(SAME_CHARACTER_ENTRIES) or ():
            name = _norm_space(other.get('translated_name') or other.get('raw_name'))
            if main and name and name.casefold() not in taken:
                taken.add(name.casefold())
                out.setdefault(main, []).append(
                    (name, str(other.get('type', '') or '').strip().lower() or 'character'))
    return out


def pick_link_tooltip(main):
    """The tooltip of a blue Pick characters row."""
    return f"The same character as {main} (linked in the relations diagram): ticked together, one reference sheet."


#: Glossary gender cells that say nothing (shown as no gender; the Pick characters filter calls them Unknown).
_NO_GENDER = frozenset(('', 'unknown', 'n/a', 'na', 'none', 'null', '-', '?'))


def gender_label(value):
    """A glossary ``gender`` cell as the lists show it ("Male", "Female", "Non-binary"...), '' when it says nothing."""
    text = _norm_space(value)
    if text.casefold() in _NO_GENDER:
        return ''
    return text[:1].upper() + text[1:].lower()


def entry_gender(entries, name):
    """The gender the glossary gives ``name`` (the ``gender`` cells of its entries, :func:`gender_label`); '' when
    none gives one or they disagree."""
    found = {gender_label(entry.get('gender')) for entry in character_entries(entries, name)} - {''}
    return found.pop() if len(found) == 1 else ''


def entry_genders(entries, names):
    """``{name: gender}`` (:func:`entry_gender`, '' = unknown) of ``names``, e.g. :func:`pick_pool_names`."""
    return {name: entry_gender(entries, name) for name in names}


def selected_characters(entries, source, refs=None):
    """The characters a chapter can mention for Auto / Skip chapters with no glossary: the filter's glossary
    characters (:func:`filtered_glossary_characters`), the picked entries the filter leaves out (any type), then the
    hand-added ones (:func:`hand_added_names`; they bypass the entry-type and minimum-letter filters). No cap."""
    names = filtered_glossary_characters(entries, source)
    if refs:
        folded = {name.casefold() for name in names}
        picked = picked_characters(refs)
        if picked is not None:
            extra = [name for name in picked_among(entries, pick_pool_names(entries), picked)
                     if name.casefold() not in folded]
            names += extra
            folded.update(name.casefold() for name in extra)
        names += [name for name in hand_added_names(refs, entries) if name.casefold() not in folded]
    return names


def selected_reference_characters(entries, source, refs=None, *, hand_added=True):
    """Display names (translated names) of the characters that get a profile and reference art: the glossary
    entries the filter selects (:func:`filtered_glossary_characters`) in glossary order, each once, then -- with
    ``refs`` and ``hand_added`` -- the characters added by hand (they bypass the filter), at most
    ``interactive_images_reference_max_characters`` of them together (0 = no cap).

    When the book has characters picked by hand (``refs``, :func:`picked_characters`) only the picked glossary
    entries are taken -- of any entry type, in glossary order, with no cap (you chose them) -- then the hand-added
    ones."""
    settings = source if isinstance(source, InteractiveImagesSettings) else settings_from_config(source)
    picked = picked_characters(refs)
    if picked is None:
        names = selected_characters(entries, settings, refs if hand_added else None)
        cap = settings.reference_max_characters
        return names[:cap] if cap > 0 else names
    names = picked_among(entries, pick_pool_names(entries), picked)
    if hand_added:
        folded = {name.casefold() for name in names}
        names += [name for name in hand_added_names(refs, entries) if name.casefold() not in folded]
    return names


def picked_among(entries, names, picked):
    """The ones of ``names`` (glossary display names) that ``picked`` names: by the display name, or by the raw name
    or an alias of its glossary entry (a pick survives a translated name that changed), in the order of ``names``."""
    wanted = {_norm_space(name).casefold() for name in picked or ()} - {''}
    if not wanted:
        return []
    return [name for name in names if _name_spellings(entries, name) & wanted]


def _name_spellings(entries, name):
    """Every spelling of ``name``'s glossary entries (its own included), folded."""
    spellings = {name.casefold()}
    for entry in character_entries(entries, name):
        spellings.update(_entry_spellings(entry))
    return spellings


def reference_card_rows(entries, source, refs, selected):
    """``[(name, note)]`` of the Characters cards (desktop and mobile): the ``selected`` glossary characters
    (:func:`selected_reference_characters` without the hand-added ones), then the names the book keeps images or a
    profile for that are not selected, noted "(not picked)", "(outside the filter)", "(same character as …)" (another name
    of a linked character) or "(not in glossary)"."""
    settings = source if isinstance(source, InteractiveImagesSettings) else settings_from_config(source)
    refs = refs or {}
    names = glossary_name_map(entries)
    known = set(names.values())
    pool = ({name.casefold() for name in pick_pool_names(entries)}
            if picked_characters(refs) is not None else set())
    rows = [(name, '') for name in selected]
    chosen = {name.casefold() for name in selected}
    # (an entry marked "Not a visible thing" has no picture and no profile but keeps a card to clear the mark on)
    extra = {name for name in list(refs.get('characters') or {}) + list(refs.get('profiles') or {})
             + list(refs.get(NOT_VISIBLE_KEY) or [])
             if name.casefold() not in chosen}
    for name in sorted(extra, key=str.casefold):
        note = ("(not picked)" if name.casefold() in pool else
                "(outside the filter)" if name in known else
                f"(same character as {names[name]})" if name in names else "(not in glossary)")
        rows.append((name, note))
    return rows


def updated_pick(entries, source, refs, ticked):
    """The pick to store after the Pick characters list was saved with ``ticked``: those names, plus the earlier
    picks the list did not offer (no longer in the glossary under any spelling), so a glossary edit for a while
    does not lose them."""
    offered = set()   # every spelling the list offered: one pass, not one glossary pass per earlier pick
    for name in pick_pool_names(entries):
        offered |= _name_spellings(entries, name)
    kept = [name for name in picked_characters(refs) or ()
            if (_norm_space(name).casefold() or None) not in offered]
    return clean_picked_names([*ticked, *kept])


def pick_state_text(entries, source, refs):
    """The line beside Pick characters: how many glossary entries get a profile and art, and whether you picked
    them (out of every glossary entry) or the filter and cap did (out of the filter's characters)."""
    settings = source if isinstance(source, InteractiveImagesSettings) else settings_from_config(source)
    picked = picked_characters(refs)
    if picked is not None:
        every = pick_pool_names(entries)
        return (f"Picked by you: {len(picked_among(entries, every, picked))} of {len(every)} glossary entries "
                f"(Max characters is not used)")
    pool = filtered_glossary_characters(entries, settings)
    cap = settings.reference_max_characters
    if cap > 0 and len(pool) > cap:
        return f"None picked: the first {cap} of {len(pool)} in glossary order (Max characters)"
    return f"None picked: all {len(pool)}"


# ---- Pick characters: how often each entry is mentioned ---------------------------------------------------------
#: The Pick characters sort dropdown: by how often the book mentions each entry (the default), or glossary order.
PICK_SORT_TEXTS = ("Most frequent", "Glossary order")
PICK_SORT_FREQUENT, PICK_SORT_GLOSSARY = PICK_SORT_TEXTS
#: The grey note beside the sort dropdown while the mentions are being counted (the list is in glossary order then).
PICK_COUNTING_TEXT = "counting…"
#: The tooltip of the sort dropdown.
PICK_SORT_TOOLTIP = ("Most frequent: the entries the book's source text mentions most come first (every spelling and "
                     "alias of an entry counts). Glossary order: the order of the glossary file.")

_TAG_OR_COMMENT = re.compile(r'<!--.*?-->|<script\b.*?</script>|<style\b.*?</style>|<[^>]+>', re.S | re.I)


def plain_text(html):
    """``html`` as plain text for counting names: tags, comments, scripts and styles removed, entities read."""
    import html as _html
    text = str(html or '')
    if '<' in text:
        text = _TAG_OR_COMMENT.sub(' ', text)
    return _html.unescape(text) if '&' in text else text


def _has_latin(spelling):
    return any(ch.isalpha() and ord(ch) < 0x250 for ch in spelling)


def _trie_pattern(spellings):
    """One regex that finds any of ``spellings`` (already folded), the longest one where several start at a place:
    a trie (one branch per next character), so the whole book is read once however many entries there are."""
    trie = {}
    for spelling in spellings:
        node = trie
        for ch in spelling:
            node = node.setdefault(ch, {})
        node[''] = {}

    def build(node):
        branches = [re.escape(ch) + build(child) for ch, child in sorted(node.items()) if ch]
        if not branches:
            return ''
        body = branches[0] if len(branches) == 1 else '(?:' + '|'.join(branches) + ')'
        return '(?:' + body + ')?' if '' in node else body

    source = build(trie)
    return re.compile(source) if source else None


def mention_counts(texts, spellings_by_name):
    """``{name: how many times the texts mention it}``: ``spellings_by_name`` is ``{name: spellings}`` (any case);
    one pass over the folded text with every spelling at once, the longest spelling winning where several start at
    the same place (so "Kim Cheolsu" is one mention, not one of it and one of "Kim"). A spelling with Latin letters
    must be a whole word (not "Mira" in "Mirage"); one in another script counts anywhere (no spaces to bound it), as
    :func:`name_pattern` finds them. A one-character spelling is not counted (it is found inside other words). A
    spelling several names share counts for each of them."""
    owners = {}
    counts = {}
    for name, spellings in spellings_by_name.items():
        counts[name] = 0
        for spelling in {_norm_space(s).casefold() for s in spellings or ()}:
            if len(spelling) >= 2:
                owners.setdefault(spelling, []).append(name)
    pattern = _trie_pattern(owners)
    if pattern is None:
        return counts
    latin = {s for s in owners if _has_latin(s)}
    hits = {}
    for text in texts:
        text = _norm_space(plain_text(text)).casefold()
        if not text:
            continue
        size = len(text)
        for match in pattern.finditer(text):
            spelling = match.group()
            if spelling in latin:
                start, end = match.span()
                if (start and (text[start - 1].isalnum() or text[start - 1] == '_')) or (
                        end < size and (text[end].isalnum() or text[end] == '_')):
                    continue
            hits[spelling] = hits.get(spelling, 0) + 1
    for spelling, count in hits.items():
        for name in owners[spelling]:
            counts[name] += count
    return counts


def pick_spellings(entries, names=None):
    """``{name: every folded spelling of its glossary entries}`` (:func:`_name_spellings`: translated name, raw name,
    aliases) of ``names`` (default: :func:`pick_pool_names`), from the glossary's spelling index."""
    if names is None:
        names = pick_pool_names(entries)
    return {name: _name_spellings(entries, name) for name in names}


def pick_spellings_fingerprint(spellings_by_name):
    """A short key of ``{name: spellings}``: the count cache is used again only for the same names and spellings."""
    digest = hashlib.sha1()
    for name in spellings_by_name:
        digest.update(name.encode('utf-8', 'replace'))
        digest.update(b'\x00' + '\x01'.join(sorted(spellings_by_name[name])).encode('utf-8', 'replace') + b'\x02')
    return digest.hexdigest()


def frequency_order(names, counts):
    """``names`` with the most mentioned first (``counts``: :func:`mention_counts`); ties keep their order."""
    order = list(names)
    if not counts:
        return order
    return sorted(order, key=lambda name: -int(counts.get(name) or 0))


def pick_count_text(count):
    """The mention count after a Pick characters name ("412", "12,345")."""
    return f"{int(count or 0):,}"


def pick_row_label(name, gender='', count=None):
    """A Pick characters row: "Dr. Geum (Female) · 412" (no gender: no brackets; no count yet: no dot)."""
    text = f"{name} ({gender})" if gender else str(name)
    return text if count is None else f"{text} · {pick_count_text(count)}"


def name_pattern(spellings, exact=()):
    """A case-insensitive regex that finds any of ``spellings`` in text, or None: a spelling with Latin letters
    must be a whole word (not "Mira" in "Mirage"); one in another script matches anywhere (no spaces to bound it).
    A spelling also in ``exact`` (a name part, :func:`character_spellings`) must match with its own capitals, so
    "Kang" is not found in "kang" and "Section" not in "cesarean section"."""
    exact = {s for s in exact or () if s}
    latin, other = [], []
    for spelling in sorted({s for s in spellings if s}, key=len, reverse=True):
        has_latin = any(ch.isalpha() and ord(ch) < 0x250 for ch in spelling)
        escaped = re.escape(spelling)
        if spelling in exact:
            escaped = '(?-i:' + escaped + ')'
        (latin if has_latin else other).append(escaped)
    parts = []
    if latin:
        parts.append(r'(?<!\w)(?:' + '|'.join(latin) + r')(?!\w)')
    if other:
        parts.append('(?:' + '|'.join(other) + ')')
    return re.compile('|'.join(parts), re.I) if parts else None


def character_pattern(entries, name):
    """The regex that finds ``name`` in the translated text (:func:`character_spellings`, its name parts matched
    with their capitals), or None."""
    return name_pattern(character_spellings(entries, name), character_name_parts(entries, name))


class MentionMatcher:
    """Which of a set of characters a text mentions (their full name, glossary aliases and unique name parts,
    :func:`character_spellings`; a hand-added character has no entry, so its own name and parts)."""

    def __init__(self, entries, names):
        self.names = list(names)
        self._patterns = {}
        for name in self.names:
            pattern = character_pattern(entries, name)
            if pattern is not None:
                self._patterns[name] = pattern

    def mentioned(self, text):
        """The names mentioned in ``text``, each once, in the order of ``names``."""
        text = str(text or '')
        return [name for name in self.names if name in self._patterns and self._patterns[name].search(text)]


#: The progress reason of a chapter the Skip chapters with no glossary rule left out (a later run asks again).
NO_GLOSSARY_SKIP_REASON = "no glossary character in this chapter"
#: The reason of a chapter that Auto found nothing to draw in and that has no styles to add (also asked again).
NO_AUTO_IMAGE_SKIP_REASON = "Auto found no character to draw in this chapter"
RECHECK_SKIP_REASONS = (NO_GLOSSARY_SKIP_REASON, NO_AUTO_IMAGE_SKIP_REASON)


def auto_image_count(mentioned, limit):
    """Auto images per chapter: the number of distinct characters mentioned, at most ``limit``."""
    return min(len(mentioned), max(0, int(limit)))


def entry_types_of(entries):
    """The entry types a glossary uses, lower case, ``character`` first (the Custom types list)."""
    types = []
    for entry in entries or ():
        kind = str(entry.get('type', '') or '').strip().lower()
        if kind and kind not in types:
            types.append(kind)
    return sorted(types, key=lambda t: (0 if t.rstrip('s') == 'character' else 1, t))


def _entry_spellings(entry):
    """An entry's translated name, raw name and aliases, space-normalised and case-folded (no empty ones)."""
    out = []
    for s in (entry.get('translated_name'), entry.get('raw_name'), *(entry.get('aliases') or ())):
        s = _norm_space(s).casefold()
        if s and s not in out:
            out.append(s)
    return out


# The spelling index of the last few entry lists: a book with a thousand glossary entries asked character_entries
# once per name, and each call re-read the whole glossary (the Pick characters click froze the window for minutes).
_SPELLING_INDEX = []


def _spelling_index(entries):
    """``{folded spelling: [entries in glossary order]}`` of ``entries``, built once per list (and its length)."""
    for cached, size, index in _SPELLING_INDEX:
        if cached is entries and size == len(entries):
            return index
    index = {}
    for entry in entries:
        for s in _entry_spellings(entry):
            index.setdefault(s, []).append(entry)
    if isinstance(entries, list):   # a generator is read once; only a list can be asked again
        _SPELLING_INDEX.insert(0, (entries, len(entries), index))
        del _SPELLING_INDEX[4:]
    return index


def character_entries(entries, name):
    """The glossary entries whose translated name, raw name or alias is ``name`` (case-insensitive)."""
    folded = _norm_space(name).casefold()
    if not folded or not entries:
        return []
    if not isinstance(entries, list):
        entries = list(entries)
    return list(_spelling_index(entries).get(folded, ()))


def character_entry_text(entries, name, settings, previous_column=False):
    """``{glossary_entry}``: the character's glossary line (the entry with a description wins); '' when the
    glossary has no such entry (or the line text is empty). A character whose other names were folded into it
    (:func:`merge_same_character_entries`) gets one more line per other name's glossary entry. ``previous_column``:
    each line's description also carries the entry's ``previous_descriptions`` column
    (:func:`description_with_previous`; the profile prompts, :func:`profile_entry_text`)."""
    found = character_entries(entries, name)
    if not found:
        return ''
    entry = next((e for e in found if _norm_space(e.get('description'))), found[0])
    description = entry.get('description')
    if previous_column:
        # the earlier descriptions of every row of that name go with the one line the name gets
        description = description_with_previous(
            description, [item for e in found for item in (e.get(PREVIOUS_DESCRIPTIONS_KEY) or ())])
    line = glossary_entry_line(name, description, settings)
    if not line:
        return ''
    lines = [line]
    for other in folded_entry_lines(found, settings, previous_column):
        if other not in lines:
            lines.append(other)
    return '\n'.join(lines)


#: the key :func:`load_glossary_entries` gives an entry for the earlier descriptions the Description tracker kept
#: (a list, oldest first; the underscore keeps it out of glossary writes)
PREVIOUS_DESCRIPTIONS_KEY = '_previous_descriptions'
#: the name of the extra column the earlier descriptions go in (``description_tracking.FIELD``, the column glossary
#: refinement sends)
PREVIOUS_DESCRIPTIONS_FIELD = 'previous_descriptions'


def description_with_previous(description, previous):
    """``description`` plus the extra ``previous_descriptions`` column when ``previous`` (the Description tracker's
    earlier descriptions, oldest first) has any: ``a young mage | previous_descriptions: a child | an orphan``. Data
    only, the column's name and values (joined with ' | ', each once, never the current description); no added
    words."""
    current = _norm_space(description)
    items = []
    for item in previous or ():
        text = _norm_space(item)
        if text and text.casefold() != current.casefold() and all(text.casefold() != i.casefold() for i in items):
            items.append(text)
    if not items:
        return current
    column = PREVIOUS_DESCRIPTIONS_FIELD + ': ' + ' | '.join(items)
    return current + ' | ' + column if current else column


def profile_entry_text(entries, name, settings):
    """``{glossary_entry}`` of the profile prompts: :func:`character_entry_text` whose lines also carry the
    ``previous_descriptions`` column of the rows the Description tracker kept earlier descriptions of."""
    return character_entry_text(entries, name, settings, previous_column=True)


# ---------------------------------------------------------------------------------------------
# Auto Expand Profiles: a chapter picture first makes the missing profile and reference sheet of what it shows
# ---------------------------------------------------------------------------------------------

def entry_types_from_config(config):
    """The glossary's entry-type configuration of an owner config (``custom_entry_types``: ``{type: {'enabled',
    'has_gender'}}``, what the Glossary Manager's Entry Type Configuration saves; a config without it has the
    Glossary Manager's defaults). The legacy ``term`` key reads as ``terms``."""
    import glossary_document as gd

    stored = (config or {}).get('custom_entry_types')
    types = {str(k): dict(v) for k, v in stored.items() if isinstance(v, dict)} if isinstance(stored, dict) else {}
    if not types:
        types = {k: dict(v) for k, v in gd.DEFAULT_ENTRY_TYPES.items()}
    return gd.normalize_legacy_entry_types(types)


def _entry_type_key(kind, entry_types):
    """The key of ``entry_types`` that glossary type ``kind`` names (case-insensitive; ``terms`` also matches the
    entry type ``term`` and the other way round), or None (``glossary_document.entry_type_key``)."""
    import glossary_document as gd

    return gd.entry_type_key(kind, entry_types)


def is_character_kind(kind, entry_types=None):
    """True when glossary entry type ``kind`` has "Include gender field" on in the glossary's entry-type
    configuration (``entry_types``: :func:`entry_types_from_config`; None = the Glossary Manager's defaults:
    character, titles and nicknames; terms, surnames and locations are not; a type you added counts as you set
    it). A type the configuration does not list is a character only when it is ``character``; no type at all is
    ``character`` (``glossary_document.entry_type_has_gender``)."""
    import glossary_document as gd

    return gd.entry_type_has_gender(kind, entry_types)


def entry_kind(entries, name):
    """The glossary type (lower case) of ``name``'s entry; ``character`` when the glossary has no such entry (a
    character added by hand) or the entry has no type."""
    for entry in character_entries(entries, name):
        kind = str(entry.get('type', '') or '').strip().lower()
        if kind:
            return kind
    return 'character'


def is_object_entry(entries, name, entry_types=None):
    """True when ``name``'s glossary entry is an object: its type has "Include gender field" off (an item, a place,
    a term...; :func:`is_character_kind`). Its profile uses the object profile prompt, its sheet the object
    reference sheet prompt. ``entry_types``: :func:`entry_types_from_config` (None = the defaults)."""
    return not is_character_kind(entry_kind(entries, name), entry_types)


def auto_expand_allows(settings, kind):
    """True when Auto Expand Profiles is on and ``kind`` (a glossary type) is one of the selected types: Characters
    = every type with "Include gender field" on, All = every type, Custom = the ticked ones (the Emergency Glossary
    Compliance entry-type filter for the last two)."""
    from glossary_name_check import entry_type_allowed

    if not settings.auto_expand:
        return False
    if settings.auto_expand_mode == 'characters':
        return is_character_kind(kind, settings.entry_types or None)
    return entry_type_allowed(str(kind or '').strip().lower() or 'character', settings.auto_expand_mode,
                              settings.auto_expand_custom_types)


# "Not a visible thing": an object entry whose profile reply was just "unspecified" (a surname, a title, a concept):
# no sheet, no gallery picture, never asked again until you clear the mark. ``references.json`` key: a list of names.
NOT_VISIBLE_KEY = 'not_visible'
#: the label of that mark on an entry's card, the same words in every GUI
NOT_VISIBLE_LABEL = "Not a visible thing"
#: the button that clears the mark (the entry can then be asked again)
NOT_VISIBLE_CLEAR_LABEL = "Ask again"
NOT_VISIBLE_TOOLTIP = ("The profile reply said this is not something that can be seen, so Auto Expand Profiles makes no "
                       "sheet for it and its glossary line stays text. Ask again clears the mark.")


#: ``references.json`` key of the comments of the "Not a visible thing" entries (``{name: comment}``): the
#: ``"comment"`` of a profile reply whose ``"appearance"`` was ``"unspecified"``
NOT_VISIBLE_COMMENTS_KEY = 'not_visible_comments'


#: a reply with ``"appearance": "unspecified"`` that is no JSON object (the braces left out)
_APPEARANCE_UNSPECIFIED_RE = re.compile(r'"appearance"\s*:\s*"\s*unspecified\s*[.。]?\s*"', re.IGNORECASE)
#: the ``"comment"`` string of such a reply (JSON escapes kept for json.loads)
_COMMENT_RE = re.compile(r'"comment"\s*:\s*"((?:[^"\\]|\\.)*)"', re.IGNORECASE | re.DOTALL)


def _bare_unspecified(text):
    """True when ``text`` is just the word ``unspecified``: case-insensitive, ignoring surrounding quotes, a final
    full stop and whitespace."""
    text = str(text or '').strip()
    while True:
        cut = text.strip().strip('"\'`“”‘’«»')
        cut = cut[:-1] if cut.endswith(('.', '。')) else cut
        if cut == text:
            break
        text = cut
    return text.strip().casefold() == UNSPECIFIED


def parse_not_visible_reply(reply):
    """``(not visible, comment)`` of an object profile reply. A JSON object (code fences tolerated) whose
    ``"appearance"`` is the string ``unspecified`` is not visible, with its ``"comment"``; so is the bare word
    ``unspecified`` (the reply of the earlier prompt, no comment). A JSON profile whose fields say unspecified is
    visible (a thing with no details given): ``(False, '')``."""
    if _bare_unspecified(reply):
        return True, ''
    try:
        data = extract_json_object(reply)
    except PlanError:
        # the prompt's own words without the braces: "appearance": "unspecified", "comment": "..."
        text = str(reply or '')
        if not _APPEARANCE_UNSPECIFIED_RE.search(text):
            return False, ''
        found = _COMMENT_RE.search(text)
        if not found:
            return True, ''
        try:
            comment = json.loads('"' + found.group(1) + '"')
        except ValueError:
            comment = found.group(1)
        return True, _norm_space(comment)
    appearance = data.get('appearance')
    if isinstance(appearance, str) and _bare_unspecified(appearance):
        comment = data.get('comment')
        return True, _norm_space(comment) if isinstance(comment, str) else ''
    return False, ''


def object_profile_unspecified(reply):
    """True when an object profile reply says the entry is not something that can be seen
    (:func:`parse_object_type_reply`)."""
    return parse_object_type_reply(reply)[0] == TYPE_OTHER


# The profile's own type (separate from the glossary entry's type column): "Character" (an entry whose glossary
# type has "Include gender field" on: set by Glossarion, the model is not asked), "Object" (a thing that can be
# drawn) or "Other" (cannot be drawn: a concept, a skill, a surname... -- the "Not a visible thing" mark). The
# object profile reply decides between Object and Other.
PROFILE_TYPE_KEY = 'type'
TYPE_CHARACTER, TYPE_OBJECT, TYPE_OTHER = 'Character', 'Object', 'Other'
PROFILE_TYPES = (TYPE_CHARACTER, TYPE_OBJECT, TYPE_OTHER)
#: what an entry's card shows for each type ("Other" keeps the words of the "Not a visible thing" mark)
PROFILE_TYPE_LABELS = {TYPE_CHARACTER: TYPE_CHARACTER, TYPE_OBJECT: TYPE_OBJECT, TYPE_OTHER: NOT_VISIBLE_LABEL}
#: a ``"type"`` value that is no JSON object (the braces left out): ``"type": "Other"``
_TYPE_RE = re.compile(r'"type"\s*:\s*"\s*([A-Za-z]+)\s*[.。]?\s*"', re.IGNORECASE)


def coerce_profile_type(value):
    """``Character`` / ``Object`` / ``Other`` from a reply's ``"type"`` value (case and a final full stop
    ignored), '' for anything else."""
    text = str(value or '').strip().strip('"\'').rstrip('.。').strip().casefold()
    return next((kind for kind in PROFILE_TYPES if kind.casefold() == text), '')


def parse_object_type_reply(reply):
    """``(type, comment)`` of an object profile reply: ``Other`` (not something that can be seen, with the reply's
    ``"comment"``) or ``Object``. ``"type": "Other"`` (in a JSON object, or the prompt's own words without the
    braces, or the bare word Other) is Other; ``"type": "Object"`` (or ``Character``: it can be drawn) is Object.
    A reply with no type is read the way the earlier prompts asked: ``"appearance": "unspecified"`` or the bare
    word ``unspecified`` is Other (:func:`parse_not_visible_reply`), anything else Object."""
    if coerce_profile_type(reply) == TYPE_OTHER:
        return TYPE_OTHER, ''
    try:
        data = extract_json_object(reply)
    except PlanError:
        data = None
    if isinstance(data, dict) and PROFILE_TYPE_KEY in data:
        kind = coerce_profile_type(data.get(PROFILE_TYPE_KEY))
        if kind == TYPE_OTHER:
            comment = data.get('comment')
            return TYPE_OTHER, _norm_space(comment) if isinstance(comment, str) else ''
        if kind:
            return TYPE_OBJECT, ''
    elif data is None:
        found = _TYPE_RE.search(str(reply or ''))
        if found and coerce_profile_type(found.group(1)) == TYPE_OTHER:
            comment = _COMMENT_RE.search(str(reply or ''))
            if not comment:
                return TYPE_OTHER, ''
            try:
                text = json.loads('"' + comment.group(1) + '"')
            except ValueError:
                text = comment.group(1)
            return TYPE_OTHER, _norm_space(text)
    unseen, comment = parse_not_visible_reply(reply)
    return (TYPE_OTHER, comment) if unseen else (TYPE_OBJECT, '')


def profile_json_type(text):
    """The ``"type"`` of a stored JSON profile (:func:`coerce_profile_type`), '' when it has none or is prose."""
    value = parse_profile_json(text)
    return coerce_profile_type(value.get(PROFILE_TYPE_KEY)) if value is not None else ''


def with_profile_type(text, kind):
    """A JSON profile with ``"type": kind`` as its first key (indented like :func:`normalize_profile_reply`); a
    prose profile, or an unknown ``kind``, as it is."""
    kind = coerce_profile_type(kind)
    value = parse_profile_json(text)
    if value is None or not kind:
        return text
    out = {PROFILE_TYPE_KEY: kind}
    out.update((k, v) for k, v in value.items() if k != PROFILE_TYPE_KEY)
    return json.dumps(out, ensure_ascii=False, indent=2)


def profile_type(refs, entries, name, entry_types=None):
    """The type of ``name``'s profile: ``Other`` for an entry marked "Not a visible thing", ``Character`` for an
    entry whose glossary type has the gender field (and a character added by hand), else the stored profile's
    ``"type"`` (``Object`` when it has none); '' for an object entry with no profile yet (the reply decides)."""
    if is_not_visible(refs, name):
        return TYPE_OTHER
    if not is_object_entry(entries, name, entry_types):
        return TYPE_CHARACTER
    text = profile_text(refs, name)
    if not text:
        return ''
    kind = profile_json_type(text)
    return TYPE_OTHER if kind == TYPE_OTHER else TYPE_OBJECT


def profile_type_label(refs, entries, name, entry_types=None):
    """What an entry's card shows for its type (:data:`PROFILE_TYPE_LABELS`), '' when it is not known yet."""
    return PROFILE_TYPE_LABELS.get(profile_type(refs, entries, name, entry_types), '')


def migrate_profile_types(refs, entries, entry_types=None):
    """Profiles saved before the ``"type"`` field get one (``refs`` mutated; the caller saves): ``Character`` for an
    entry whose glossary type has the gender field, ``Object`` for the profile of any other entry (an object
    profile), ``Other`` for a profile of an entry marked "Not a visible thing" (the mark itself is how an Other
    entry is stored: it keeps no profile). A prose profile and a profile that has a type stay. Returns True when
    ``refs`` changed."""
    changed = False
    for key, value in list(((refs or {}).get('profiles') or {}).items()):
        if not isinstance(value, dict):
            continue
        text = str(value.get('text') or '')
        if not text.strip() or parse_profile_json(text) is None or profile_json_type(text):
            continue
        if not is_object_entry(entries, key, entry_types):
            kind = TYPE_CHARACTER
        else:
            kind = TYPE_OTHER if is_not_visible(refs, key) else TYPE_OBJECT
        new = with_profile_type(text, kind)
        if new != text:
            value['text'] = new
            changed = True
    return changed


def not_visible_comment(refs, name):
    """The stored comment of "Not a visible thing" entry ``name`` ('' when none)."""
    folded = _norm_space(name).casefold()
    for key, value in ((refs or {}).get(NOT_VISIBLE_COMMENTS_KEY) or {}).items():
        if _norm_space(key).casefold() == folded:
            return str(value or '')
    return ''


def is_not_visible(refs, name):
    """True when ``name`` is marked "Not a visible thing" in the book's references."""
    stored = (refs or {}).get(NOT_VISIBLE_KEY) or ()
    folded = _norm_space(name).casefold()
    return bool(folded) and any(_norm_space(item).casefold() == folded for item in stored)


def _set_not_visible_comment(refs, name, comment):
    """Store (non-empty ``comment``) or remove ``name``'s "Not a visible thing" comment. Returns True on a change."""
    stored = refs.get(NOT_VISIBLE_COMMENTS_KEY)
    stored = dict(stored) if isinstance(stored, dict) else {}
    before = dict(stored)
    for key in [k for k in stored if _norm_space(k).casefold() == name.casefold()]:
        stored.pop(key)
    comment = _norm_space(comment)
    if comment and name:
        stored[name] = comment
    if stored:
        refs[NOT_VISIBLE_COMMENTS_KEY] = stored
    else:
        refs.pop(NOT_VISIBLE_COMMENTS_KEY, None)
    return stored != before


def set_not_visible(refs, name, flag=True, comment=''):
    """Mark (``flag``, with the reply's ``comment``) or un-mark ``name`` as "Not a visible thing" in ``refs``
    (mutated; the caller saves). Un-marking also removes the comment. Returns True when ``refs`` changed."""
    name = _norm_space(name)
    had = is_not_visible(refs, name)
    if flag and not name:
        return False
    if flag and had:
        return _set_not_visible_comment(refs, name, comment)
    if not flag:
        _set_not_visible_comment(refs, name, '')
    else:
        _set_not_visible_comment(refs, name, comment)
    stored = [item for item in (refs.get(NOT_VISIBLE_KEY) or ()) if _norm_space(item).casefold() != name.casefold()]
    if flag:
        stored.append(name)
    if stored:
        refs[NOT_VISIBLE_KEY] = stored
    else:
        refs.pop(NOT_VISIBLE_KEY, None)
    return bool(flag) != had


def mentioned_entry_names(entries, scene_prompt, min_letters=0):
    """Display names of the glossary entries whose translated name appears as a whole word (case-insensitive) in
    ``scene_prompt`` (the match :func:`relevant_glossary_entries_text` uses), in glossary order, each once, with at
    least ``min_letters`` letters in the name."""
    prompt = str(scene_prompt or '')
    names, seen = [], set()
    if not prompt.strip():
        return names
    for entry in entries or ():
        translated = _norm_space(entry.get('translated_name'))
        if not translated or translated.casefold() in seen or entry_letters(translated) < min_letters:
            continue
        if re.search(r'(?<!\w)' + re.escape(translated) + r'(?!\w)', prompt, re.I) is not None:
            seen.add(translated.casefold())
            names.append(translated)
    return names


def lacks_reference_picture(refs, name):
    """True when ``name`` has no picture at all: none of your own and no reference sheet Glossarion drew."""
    user_images, drawn = character_images(refs, name)
    return not (user_images or drawn)


def auto_expand_plan(entries, refs, scene, scene_prompt, settings, max_refs):
    """What Auto Expand Profiles does for one chapter picture: ``(attach, missing)``.

    ``attach``: the names the picture's references are chosen from (:func:`select_references`): the scene's
    characters, then -- when the scene has a character -- every glossary entry of a selected type that the scene prompt
    mentions (an object that sits next to the character), each once (an entry that is one of the scene's characters
    under another spelling is not added again). ``missing``: ``[(name, is_object)]``, those of the first ``max_refs``
    of ``attach`` (the image model's reference limit) whose type is selected and that have no picture yet, in
    ``attach`` order, except an entry marked "Not a visible thing" (never made again). Off, or with no reference
    slot (``max_refs`` 0): ``(scene, [])``.

    An object entry whose type is not selected (the default) is attached only when it already has a picture of its
    own (yours, or a sheet Glossarion drew): it wins over a gallery picture (:func:`gallery_object_names`)."""
    scene = [_norm_space(name) for name in scene or () if _norm_space(name)]
    if not settings.auto_expand or max_refs <= 0:
        return scene, []
    attach, spellings = [], set()
    for name in scene:
        if name.casefold() in spellings:
            continue
        attach.append(name)
        spellings |= _name_spellings(entries, name)
    if scene:   # an object counts only next to a character
        for name in mentioned_entry_names(entries, scene_prompt, settings.reference_min_chars):
            if name.casefold() in spellings:
                continue
            kind = entry_kind(entries, name)
            if auto_expand_allows(settings, kind) or (
                    is_object_entry(entries, name, settings.entry_types or None)
                    and not lacks_reference_picture(refs, name)):
                attach.append(name)
                spellings |= _name_spellings(entries, name)
    missing = [(name, is_object_entry(entries, name, settings.entry_types or None)) for name in attach[:max_refs]
               if auto_expand_allows(settings, entry_kind(entries, name)) and lacks_reference_picture(refs, name)
               and not is_not_visible(refs, name)]
    return attach, missing


def gallery_object_names(entries, refs, scene, scene_prompt, settings, attach=()):
    """The object entries a picture's scene prompt mentions (whole-word translated name, together with a scene
    character) that get a gallery picture instead of a sheet: ``[name]`` in glossary order. An object of a selected
    type (it gets its own sheet), one in ``attach`` (it has a picture of its own), one marked "Not a visible
    thing" and a character are left out. Off: ``[]``."""
    scene = [_norm_space(name) for name in scene or () if _norm_space(name)]
    if not settings.auto_expand or not scene:
        return []
    taken = set()
    for name in list(scene) + list(attach or ()):
        taken |= _name_spellings(entries, name) | {_norm_space(name).casefold()}
    names = []
    for name in mentioned_entry_names(entries, scene_prompt, settings.reference_min_chars):
        if name.casefold() in taken or auto_expand_allows(settings, entry_kind(entries, name)):
            continue
        if not is_object_entry(entries, name, settings.entry_types or None) or is_not_visible(refs, name):
            continue
        if not lacks_reference_picture(refs, name):
            continue
        taken |= _name_spellings(entries, name)
        names.append(name)
    return names


_GALLERY_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp')


def gallery_picture(output_dir, name, exclude=()):
    """The chapter picture to show ``name`` (an object): the most recent one -- the highest chapter position, then
    the highest picture number -- of the book's progress records whose stored scene prompt names ``name`` as a
    whole word (case-insensitive). The chapter may come before or after the picture being drawn; ``exclude`` (file
    names) leaves that picture out. Only finished still pictures that are still on disk count. Returns the file
    name (relative to the interactive folder, like a reference picture) or None."""
    from interactive_images_progress_core import read_progress_file

    name = _norm_space(name)
    if not name:
        return None
    pattern = re.compile(r'(?<!\w)' + re.escape(name) + r'(?!\w)', re.I)
    skip = {os.path.basename(str(item)).casefold() for item in exclude or ()}
    folder = interactive_dir(output_dir)
    data = read_progress_file(progress_path(output_dir))
    best, best_key = None, None
    for entry in (data.get('chapters') or {}).values():
        if not isinstance(entry, dict):
            continue
        position = _int(entry.get('chapter')) or 0
        for index, record in enumerate(entry.get('images') or ()):
            if not isinstance(record, dict) or record.get('status') != 'completed':
                continue
            file = str(record.get('file') or '')
            if (not file or not file.lower().endswith(_GALLERY_EXTENSIONS) or os.path.basename(file).casefold() in skip
                    or pattern.search(str(record.get('prompt') or '')) is None):
                continue
            if not os.path.isfile(os.path.join(folder, file)):
                continue
            key = (position, index)
            if best_key is None or key > best_key:
                best, best_key = file, key
    return best


class EntryFlights:
    """One piece of work per glossary entry at a time, shared by every thread that needs it (Auto Expand Profiles:
    pictures are drawn in parallel and two of them may need the same missing profile and sheet).

    :meth:`run` starts the work for the first thread that asks for an entry; every other thread that asks for the
    same entry (the name is folded: case and spacing do not matter) waits for that work and gets its result. The
    result is kept for the life of this object: an entry whose work failed is not tried again (the pictures that
    waited go on without it)."""

    class _Flight:
        __slots__ = ('done', 'result', 'error')

        def __init__(self):
            import threading   # here, not at load: the core stays loadable in a subinterpreter
            self.done = threading.Event()
            self.result = False
            self.error = None

    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._flights = {}

    @staticmethod
    def key(name):
        return _norm_space(name).casefold()

    def started(self, name):
        """True when work for ``name`` was started (running or done)."""
        with self._lock:
            return self.key(name) in self._flights

    def run(self, name, work, check_stop=None, poll=0.05):
        """``(result, ran)``: ``work()``'s result and True when this thread ran it; False for a thread that waited
        for another's work (and False as the result when that work failed). ``work`` returns True / False (made /
        not made) and may raise to stop; the exception reaches the thread that ran it, and ``check_stop()`` (called
        every ``poll`` seconds and after the wait; raises when the job was stopped) ends the others' wait."""
        key = self.key(name)
        with self._lock:
            flight = self._flights.get(key)
            mine = flight is None
            if mine:
                flight = self._flights[key] = self._Flight()
        if mine:
            try:
                flight.result = bool(work())
            except BaseException as exc:
                flight.error = exc
                raise
            finally:
                flight.done.set()
            return flight.result, True
        while not flight.done.wait(poll):
            if check_stop is not None:
                check_stop()
        if check_stop is not None:
            check_stop()
        return flight.result, False


def selection_in_order(order, selected):
    """``selected`` (names) that are still in ``order`` (the cards' order), in that order, each once: the entries a
    multi-select Generate profile / Generate art works on."""
    wanted = {_norm_space(name).casefold() for name in selected or ()}
    out, seen = [], set()
    for name in order or ():
        folded = _norm_space(name).casefold()
        if folded in wanted and folded not in seen:
            seen.add(folded)
            out.append(name)
    return out


#: the Characters page's search field and its **+ Add character…** button (every GUI)
CHARACTER_SEARCH_HINT = "🔍 Search characters…"
CLEAR_SEARCH_LABEL = "Clear search"
ADD_CHARACTER_LABEL = "+ Add character…"
ADD_CHARACTER_TIP = "Add a character that is not in the glossary"
ADD_CHARACTER_TITLE = "Add character"


def characters_matching(entries, names, query):
    """The character search: the ``names`` (cards, in their order) that have every word of ``query``, in any order and
    case, in the shown name or the original (raw) name of their glossary entry. An empty ``query`` keeps them all."""
    words = str(query or '').casefold().split()
    if not words:
        return list(names or ())
    raws = {}
    for entry in entries or ():
        raw = _norm_space(entry.get('raw_name'))
        raws.setdefault((_norm_space(entry.get('translated_name')) or raw).casefold(), []).append(raw)
    out = []
    for name in names or ():
        text = '\n'.join([name, *raws.get(_norm_space(name).casefold(), ())]).casefold()
        if all(word in text for word in words):
            out.append(name)
    return out


def character_to_add(entries, names, typed):
    """**+ Add character…** with the name ``typed``: ``(name, its card)``. ``names`` are the cards; a shown name comes
    first, then an original (raw) name or alias of a glossary character stands for that character, in any case. The
    card is None when there is none yet: ``name`` is then the one to add."""
    names = names or ()
    there = lookup_name(names, typed)
    if there is None:
        spellings = glossary_name_map(entries)
        spelling = lookup_name(spellings, typed)
        typed = spellings[spelling] if spelling is not None else typed
        there = lookup_name(names, typed)
    return there or typed, there


def no_character_match_text(query):
    return f'No character matches "{query}"'


def selection_count_text(count, hidden=0):
    """"5 selected", with "(2 hidden)" for the ticked cards the search does not show."""
    return f"{count} selected" + (f" ({hidden} hidden)" if hidden else '')


def range_selection(order, anchor, target):
    """The names from ``anchor`` to ``target`` in ``order`` (both included, either direction): a Shift click. An
    unknown ``anchor`` selects just ``target``."""
    names = list(order or ())
    if target not in names:
        return []
    if anchor not in names:
        return [target]
    low, high = sorted((names.index(anchor), names.index(target)))
    return names[low:high + 1]


def edited_profile_names(refs, names):
    """The ``names`` whose profile is your own text (a Generate profile replaces it only after you agree)."""
    out = []
    for name in names or ():
        profile = get_profile(refs, name)
        if profile and profile.get('source') == 'edited':
            out.append(name)
    return out


def batch_button_text(base, count):
    """A card button's label while ``count`` entries are selected (``count`` 1 or less: its own label)."""
    return base if count <= 1 else f"{base} ({count})"


ENTRY_PREVIEW_LINES = 2
ENTRY_PREVIEW_CHARS = 240


def entry_preview(text, lines=ENTRY_PREVIEW_LINES, chars=ENTRY_PREVIEW_CHARS):
    """A character card's glossary text cut to its first ``lines`` lines and ``chars`` characters (with "…"), and
    whether anything was cut, for the card's **Read more**. A merged character's text has a line per other name
    and can run to dozens of lines."""
    text = text or ''
    short = '\n'.join(text.split('\n')[:lines])
    if len(short) > chars:
        short = short[:chars].rstrip()
    if short == text:
        return text, False
    return short.rstrip() + '…', True


# ---------------------------------------------------------------------------------------------
# One character under several glossary entries (the relations tracker's same-character links)
# ---------------------------------------------------------------------------------------------

#: The key a merged main entry keeps its other names' glossary entries under (never written to a file).
SAME_CHARACTER_ENTRIES = '_same_character_entries'


def same_character_tracker(glossary_path, config=None):
    """The relations tracker of ``glossary_path`` (beside it, else beside the book's own glossary in the Glossary
    folder when this is the output folder's copy) when the Relations Tracker is on (``config``: an owner config
    or settings snapshot; None reads the environment) and the tracker links names of one character; None
    otherwise (the glossary is then used as it is)."""
    if not glossary_path:
        return None
    try:
        import relations_tracking as rt
    except Exception:
        return None
    if not rt.tracking_enabled(dict(config) if hasattr(config, 'keys') else None):
        return None
    from glossary_paths import glossary_with_sidecar
    path = rt.tracker_path_for_glossary(glossary_with_sidecar(glossary_path, rt.tracker_path_for_glossary))
    if not path or not os.path.isfile(path):
        return None
    tracker = rt.read_tracker(path)
    return tracker if tracker and rt.same_character_pairs(tracker) else None


def merge_same_character_entries(entries, tracker):
    """``entries`` with each same-character group of the relations ``tracker`` folded into its main name's entry
    (``relations_tracking.same_character_groups``): the other names' entries leave the list, their translated
    names, raw names and aliases become aliases of the main entry, and the main entry keeps them under
    :data:`SAME_CHARACTER_ENTRIES` (their descriptions go into its profile request). An other name the glossary
    does not list adds the names the tracker knows. A group whose main name is not in the glossary is left as
    it is. Without a tracker (or links) the entries come back unchanged; the entries given are not changed."""
    entries = list(entries or ())
    if not tracker:
        return entries
    import relations_tracking as rt

    groups = rt.same_character_groups(tracker)
    if not groups:
        return entries
    index = {}
    for position, entry in enumerate(entries):
        key = rt.tracker_key(entry.get('raw_name'))
        if key:
            index.setdefault(key, position)
    known = tracker.get('entries') if isinstance(tracker.get('entries'), dict) else {}
    out = list(entries)
    dropped = set()
    for main, aliases in groups.items():
        position = index.get(main)
        if position is None:
            continue
        merged = dict(entries[position])
        own = {_norm_space(s).casefold() for s in (merged.get('translated_name'), merged.get('raw_name')) if s}
        names = [a for a in (merged.get('aliases') or ()) if _norm_space(a)]
        folded = list(merged.get(SAME_CHARACTER_ENTRIES) or ())

        def add(spelling):
            spelling = _norm_space(spelling)
            if spelling and spelling.casefold() not in own and all(spelling.casefold() != n.casefold() for n in names):
                names.append(spelling)

        for alias in aliases:
            spot = index.get(alias)
            if spot is not None and spot != position:
                other = entries[spot]
                for spelling in (other.get('translated_name'), other.get('raw_name'), *(other.get('aliases') or ())):
                    add(spelling)
                folded.append(other)
                dropped.add(spot)
            elif spot is None:
                item = known.get(alias) if isinstance(known.get(alias), dict) else {}
                for spelling in (item.get('translated_name'), item.get('raw_name')):
                    add(spelling)
        merged['aliases'] = names
        if folded:
            merged[SAME_CHARACTER_ENTRIES] = folded
        out[position] = merged
    return [entry for position, entry in enumerate(out) if position not in dropped]


def folded_entry_lines(found, settings, previous_column=False):
    """The glossary lines of the other names folded into the entries ``found`` (:data:`SAME_CHARACTER_ENTRIES`);
    ``previous_column``: with each one's ``previous_descriptions`` column (:func:`description_with_previous`)."""
    lines = []
    for entry in found or ():
        for other in entry.get(SAME_CHARACTER_ENTRIES) or ():
            name = _norm_space(other.get('translated_name') or other.get('raw_name'))
            description = other.get('description')
            if previous_column:
                description = description_with_previous(description, other.get(PREVIOUS_DESCRIPTIONS_KEY))
            line = glossary_entry_line(name, description, settings) if name else ''
            if line and line not in lines:
                lines.append(line)
    return lines


#: words of a name that are titles, ranks or descriptions, never a name part on their own ("Section Chief Kang"
#: is not mentioned by "Section"; "Fake Dr. Geum" not by "Fake")
TITLE_WORDS = frozenset((
    "mr mrs ms miss mister madam madame sir dame lady lord dr doctor prof professor section chief head department "
    "dept division director manager team leader captain commander general colonel major lieutenant sergeant officer "
    "agent researcher scientist senior junior assistant deputy vice president secretary minister king queen prince "
    "princess duke duchess count countess baron emperor empress saint st elder master young old little big fake real "
    "true false the of and grand great high grandma grandpa uncle aunt brother sister father mother").split())


def _name_parts(full):
    words = re.split(r'[\s\-]+', _norm_space(full))
    if len(words) < 2:
        return []
    # a lower-case Latin piece ("yun" of "Do-yun") is not a name on its own
    return [p for p in words if entry_letters(p) >= 3 and p.strip('.').casefold() not in TITLE_WORDS
            and not (p[:1].islower() and ord(p[0]) < 0x250)]


def character_name_parts(entries, name):
    """The name parts :func:`character_spellings` adds for ``name`` (matched with their own capitals)."""
    return _character_spellings(entries, name)[1]


def character_spellings(entries, name):
    """How the translated text mentions ``name``: its full name, the glossary's aliases for it (and the names its
    description gives: :func:`description_aliases`), and each name part of at least three letters that no other glossary entry shares and that is not a title ("Mira" for "Mira
    Valen"; never "Section" or "Chief" for "Section Chief Kang")."""
    names, parts = _character_spellings(entries, name)
    return names + parts


#: how a glossary description gives another name ("also addressed as Director Geum", "nicknamed Popo")
_ALIAS_PHRASE = re.compile(
    r"\b(?:also\s+)?(?:known|addressed|referred\s+to|called|titled)\s+as\s+|\b(?:nicknamed|also\s+called)\s+", re.I)
#: where such a name ends: a bracket or punctuation, a full stop (not the one of "Dr." or "Mr."), or the next
#: clause
_ALIAS_END = re.compile(
    r"[()\[\];:,!?]|(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bSt)(?<!\bJr)(?<!\bSr)(?<!\bMrs)(?<!\bProf)\.(?=\s|$)"
    r"|\s+(?:who|whose|which|that|after|when|by|in|for|because|from|since|while)\b")


def description_aliases(description):
    """The other names a glossary description gives ("... (also addressed as Director Geum), whose ..." gives
    "Director Geum"): each must start with a capital (or be in a script without capitals) and have at most four
    words."""
    text = _norm_space(description or '')
    found = []
    for match in _ALIAS_PHRASE.finditer(text):
        rest = text[match.end():]
        end = _ALIAS_END.search(rest)
        chunk = rest[:end.start()] if end else rest
        for piece in re.split(r"\s+or\s+|\s+and\s+|/", chunk):
            piece = piece.strip(' "\'\u201c\u201d\u2018\u2019')
            words = piece.split()
            if not words or len(words) > 4:
                continue
            first = words[0][0]
            if not (first.isupper() or (first.isalpha() and ord(first) >= 0x250 and not first.islower())):
                continue
            if piece not in found:
                found.append(piece)
    return found


def _character_spellings(entries, name):
    """``(full name and aliases, name parts)``: see :func:`character_spellings`."""
    found = character_entries(entries, name)
    spellings = [_norm_space(name)]
    for entry in found:
        for alias in list(entry.get('aliases') or ()) + description_aliases(entry.get('description')):
            alias = _norm_space(alias)
            if alias and entry_letters(alias) >= 1 and alias not in spellings:
                spellings.append(alias)

    def parts(text):
        return {p.casefold() for p in re.split(r'[\s\-]+', _norm_space(text)) if entry_letters(p) >= 3}

    taken = set()
    for entry in entries or ():
        if any(entry is f for f in found):
            continue
        for text in (entry.get('translated_name'), *(entry.get('aliases') or ())):
            taken |= parts(text)
    parts = []
    for part in _name_parts(name):
        if part.casefold() not in taken and part not in spellings and part not in parts:
            parts.append(part)
    return [s for s in spellings if s], parts


#: English words that describe how someone looks: a paragraph with more of them is a better profile passage
_APPEARANCE_ALTERNATIVES = (
    r"hair|haired|eyes?|eyed|eyebrows?|brows?|lashes|face|faced|features|skin|complexion|cheeks?|lips|nose|jaw|"
    r"chin|forehead|freckles|scars?|tattoos?|beard|mustache|moustache|stubble|bald|ponytail|braids?|bangs|curls?|curly|"
    r"tall|slender|slim|thin|petite|plump|stout|muscular|build|height|figure|shoulders|"
    r"wore|wearing|wears|dressed|clothes|clothing|outfit|coat|jacket|hoodie|shirt|blouse|skirt|shorts|pants|trousers|"
    r"jeans|dress|gown|robes?|cloak|suit|uniform|armor|armour|boots|shoes|gloves|hat|hood|mask|glasses|spectacles|"
    r"earrings?|necklace|choker|collar|scarf|necktie|apron|blond|blonde|brunette|black-haired|white-haired|"
    r"silver-haired|red-haired|graying|greying|pale|tanned|youthful|elderly|wrinkles?|wrinkled|"
    r"handsome|beautiful|appearance|looked like|looks like|resembled|"
    r"stockings|tights|heels|sneakers|sandals|slippers|pajamas|cardigan|sweater|vest|helmet|goggles|headband|"
    r"ribbon|hairpin|bracelet|"
    r"looks no older|looked no older|looks older|looked older|looks younger|looked younger")
APPEARANCE_WORDS = re.compile(r"\b(?:" + _APPEARANCE_ALTERNATIVES + r")\b", re.I)
#: the appearance words that name a fixed trait of the body (hair, build, skin, age look): what a reference sheet
#: needs most, so a mention with one goes before mentions that only name clothes or a gesture
TRAIT_WORDS = frozenset((
    "hair", "haired", "eyed", "lashes", "complexion", "freckles", "scar", "scars", "tattoo", "tattoos", "beard",
    "mustache", "moustache", "stubble", "bald", "ponytail", "braid", "braids", "bangs", "curl", "curls", "curly",
    "tall", "slender", "slim", "petite", "plump", "stout", "muscular", "build", "height", "figure", "blond", "blonde",
    "brunette", "black-haired", "white-haired", "silver-haired", "red-haired", "graying", "greying", "pale", "tanned",
    "youthful", "elderly", "wrinkle", "wrinkles", "wrinkled", "handsome", "beautiful", "looks no older",
    "looked no older", "looks older", "looked older", "looks younger", "looked younger"))
#: the appearance words that also name a gesture or a likeness ("narrowed her eyes", "a sour face", "resembled"):
#: a mention whose new words are only these goes after one that names a trait or something worn
GESTURE_WORDS = frozenset((
    "eye", "eyes", "eyebrow", "eyebrows", "brow", "brows", "face", "faced", "features", "cheek", "cheeks", "lips",
    "nose", "jaw", "chin", "forehead", "shoulders", "skin", "wore", "wearing", "wears", "dressed",
    "looked like", "looks like", "resembled"))
#: phrases that use an appearance word without describing looks ("wore a faint smile", "get under my skin",
#: "grabbed him by the collar"): they count no appearance word
NOT_LOOKS_PHRASES = re.compile(
    r"\bunder\s+(?:[\w'-]+\s+)?skin\b"
    r"|\b(?:wore|wearing|wears|wear)\s+(?:[\w'-]+\s+){0,3}?(?:smiles?|smirks?|grins?|frowns?|scowls?|expressions?|"
    r"looks?)\b"
    r"|\bby\s+the\s+collar\b|\bfigure\s+of\s+speech\b", re.I)
#: what a character says aloud ("I" in a quote is the speaker, not the narrator)
_QUOTED = re.compile(r'\u201c[^\u201d]*\u201d|"[^"]*"|\u300c[^\u300d]*\u300d|\u300e[^\u300f]*\u300f')
#: first-person narration about the narrator's own looks: "my lab coat", "I threw on ...", a mirror
#: words between "my" and the thing it owns that show it is not owned by "my" ("my office was wearing")
_NOT_POSSESSED = r"(?!(?:was|were|is|are|had|has|have|did|and|or|but|to|the|a|an|of|in|on|at|with|that|who|which)\b)"
#: what "my" can own that describes the narrator's looks: hair and what they wear (not "my eyes widened", "I
#: shrugged my shoulders", "a pistol in my face": a body part in a gesture says nothing about looks)
_NARRATOR_OWN = (
    r"hair|ponytail|braids?|bangs|complexion|skin|reflection|appearance|figure|"
    r"clothes|clothing|outfit|coat|jacket|hoodie|shirt|blouse|skirt|shorts|pants|trousers|jeans|dress|gown|robes?|"
    r"cloak|suit|uniform|armor|armour|boots|shoes|gloves|hat|hood|mask|glasses|spectacles|earrings?|necklace|"
    r"choker|collar|scarf|necktie|apron|sleeves?|helmet|gear|lab coat")
NARRATOR_LOOKS = re.compile(
    r"\b(?:my|myself)\b(?:\s+" + _NOT_POSSESSED + r"[\w'-]+){0,2}?\s+(?:" + _NARRATOR_OWN + r")\b"
    r"|\bI\b(?:\s+[\w'-]+){0,2}?\s+(?:wore|wear|was wearing|put on|threw on|pulled on|changed into|dressed|"
    r"took off|adjusted)\b"
    r"|\b(?:mirror|reflection)\b(?=.*\b(?:I|my|me)\b)|\b(?:I|my|me)\b(?=.*\b(?:mirror|reflection)\b)", re.I)


def narration_text(text):
    """A paragraph without what its characters say aloud (quoted speech)."""
    return _QUOTED.sub(' ', str(text or ''))


def narrator_looks(text):
    """True when a paragraph's narration describes the first-person narrator's own looks or clothes."""
    return bool(NARRATOR_LOOKS.search(narration_text(text)))


def appearance_words(text):
    """The different appearance words of a paragraph (:data:`APPEARANCE_WORDS`), lower case; a word inside a
    phrase that does not describe looks (:data:`NOT_LOOKS_PHRASES`) is not counted."""
    text = NOT_LOOKS_PHRASES.sub(' ', str(text or ''))
    return {m.group(0).casefold() for m in APPEARANCE_WORDS.finditer(text)}


#: "my" and the words it owns in narration ("threw on my invisibility cloak"): the narrator's things, not those of
#: the character a passage is picked for
_NARRATOR_MINE = re.compile(r"\bmy\b(?:\s+[\w'-]+){1,3}", re.I)


def others_appearance_words(text):
    """:func:`appearance_words` of a paragraph without what the narration says the narrator ("my") owns (quoted
    speech is kept: "my" there is the speaker's): the words of a passage picked for a character who is not the
    narrator."""
    text = str(text or '')
    out, last = [], 0
    for quote in _QUOTED.finditer(text):
        out.append(_NARRATOR_MINE.sub(' ', text[last:quote.start()]))
        out.append(quote.group(0))
        last = quote.end()
    out.append(_NARRATOR_MINE.sub(' ', text[last:]))
    return appearance_words(''.join(out))


def trait_words(words):
    """The trait words (:data:`TRAIT_WORDS`) of a set of appearance words."""
    return {word for word in words if word in TRAIT_WORDS}


def passage_rank(words):
    """How much a set of appearance words tells an illustrator, for ranking passages: (trait words, words that
    are no gesture -- traits and what is worn --, all words)."""
    return len(trait_words(words)), sum(1 for word in words if word not in GESTURE_WORDS), len(words)


def appearance_score(text):
    """How many different appearance words a paragraph has (:data:`APPEARANCE_WORDS`)."""
    return len(appearance_words(text))


def find_passages(chapter_texts, spellings_by_name, max_passages, *, count_tokens=None, budget=0, narrator=None):
    """``{name: [passage text]}``: for each character up to ``max_passages`` paragraphs that mention it (one of its
    spellings, or the regex given in their place: :func:`character_pattern`), in reading order. Every mention in
    the book is weighed: the first one; then for half of the passages the ones that tell the most
    (:func:`passage_rank`: trait words of the body such as hair or build, then words for what is worn, then all
    appearance words: :func:`appearance_score`); then each time the one that adds the most such words the picked
    ones do not
    have yet (:func:`appearance_words`; ties: words that more of its mentions share -- what it wears most --, then
    more appearance words, then earlier), so a lab coat worn all the time is not crowded out by a few paragraphs
    about combat gear; then the others by appearance words and reading order. A mention whose next paragraph describes looks without naming anyone of the list
    ("Her black hair was tied up neatly.") carries that paragraph along. ``narrator`` (one of the names: the
    character who tells the story as "I") is also mentioned by every paragraph whose narration describes its own
    looks (:func:`narrator_looks`: "I threw on my lab coat"). With ``count_tokens`` and a ``budget`` a character
    takes no passage that would pass the budget (it keeps at least one)."""
    patterns = {}
    for name, spellings in spellings_by_name.items():
        pattern = spellings if isinstance(spellings, re.Pattern) else name_pattern(spellings)
        if pattern is not None:
            patterns[name] = pattern
    found = {name: [] for name in spellings_by_name}
    narrator = next((name for name in spellings_by_name
                     if narrator and _norm_space(name).casefold() == _norm_space(narrator).casefold()), None)
    if not patterns and narrator is None:
        return found
    limit = max(1, int(max_passages or 1))
    paragraphs = []
    for html in chapter_texts:
        try:
            paragraphs.extend(block.text for block in number_blocks(strip_injections(html)))
        except Exception:
            continue
    named = [{name for name, pattern in patterns.items() if pattern.search(text)} for text in paragraphs]
    if narrator is not None:
        for index, text in enumerate(paragraphs):
            if narrator not in named[index] and narrator_looks(text):
                named[index].add(narrator)
    for name in list(patterns) + ([narrator] if narrator is not None and narrator not in patterns else []):
        # what the narration says the narrator owns ("my coat") tells nothing about another character's looks
        looks = appearance_words if name == narrator else others_appearance_words
        mentions = []   # (score, index, passage)
        for index, text in enumerate(paragraphs):
            if name not in named[index]:
                continue
            passage = text
            if index + 1 < len(paragraphs) and not named[index + 1]:
                extra = appearance_score(paragraphs[index + 1])
                if extra:
                    passage = text + ' ' + paragraphs[index + 1]
            mentions.append((len(looks(passage)), index, passage))
        if not mentions:
            continue
        rest = [(m, looks(m[2])) for m in mentions[1:]]
        shared = {}   # appearance word -> how many of this character's mentions have it
        for _m, words in rest:
            for word in words:
                shared[word] = shared.get(word, 0) + 1
        by_score = sorted(rest, key=lambda r: tuple(-n for n in passage_rank(r[1])) + (r[0][1],))
        top = [r for r in by_score[:max(0, (limit + 1) // 2 - 1)] if r[0][0] > 0]
        order, covered = [mentions[0]] + [m for m, _words in top], looks(mentions[0][2])
        for _m, words in top:
            covered |= words
        rest = [r for r in rest if not any(r is t for t in top)]
        while rest:
            best = max(rest, key=lambda r: passage_rank(r[1] - covered) + (
                sum(shared[w] for w in r[1] - covered), r[0][0], -r[0][1]))
            if not best[1] - covered:
                break
            order.append(best[0])
            covered |= best[1]
            rest.remove(best)
        order += sorted((m for m, _words in rest), key=lambda m: (-m[0], m[1]))
        picked, used = [], 0
        for score, index, passage in order:
            if len(picked) >= limit:
                break
            cost = count_tokens(passage) if (count_tokens and budget) else 0
            if picked and budget and used + cost > budget:
                continue
            picked.append((index, passage))
            used += cost
        found[name] = [passage for _index, passage in sorted(picked)]
    return found


def gender_line_text(gender, settings):
    """``{gender}`` of the profile prompt: the ``gender_line`` placeholder text with the male / female word, only
    for a confidently known gender with Include gender on; '' otherwise (its line is then removed)."""
    if not gender or not settings.include_gender:
        return ''
    template = placeholder_text(settings, 'gender_line')
    word = placeholder_text(settings, 'gender_' + gender)
    if not template.strip() or not word.strip():
        return ''
    return fill_placeholders(template, {'gender': word})


def narrator_line_text(settings, name):
    """``{narrator}`` of the profile prompt for the book's narrator: the ``narrator_line`` placeholder text."""
    template = placeholder_text(settings, 'narrator_line')
    return fill_placeholders(template, {'name': _norm_space(name)}) if template.strip() else ''


def profile_request_text(settings, name, entry_text, gender_text, passages, narrator_text=''):
    """The profile request: the profile prompt with ``{character_name}``, ``{glossary_entry}``, ``{gender}``,
    ``{narrator}`` (:func:`narrator_line_text` for the book's narrator, else '') and ``{passages}`` (one paragraph
    per line); a line whose glossary entry, gender or narrator text is empty is removed."""
    return fill_placeholders(settings.profile_prompt, {
        'character_name': name, 'glossary_entry': entry_text, 'gender': gender_text, 'narrator': narrator_text,
        'passages': '\n'.join(passages or ())}, LINE_DROP_PLACEHOLDERS)


def object_profile_request_text(settings, name, entry_text, passages):
    """The profile request of an object entry (a glossary entry whose type has no gender field): the object
    profile prompt with ``{character_name}``, ``{glossary_entry}`` and ``{passages}`` (one paragraph per line); a
    line whose glossary entry is empty is removed."""
    return fill_placeholders(settings.object_profile_prompt, {
        'character_name': name, 'glossary_entry': entry_text, 'passages': '\n'.join(passages or ())},
        LINE_DROP_PLACEHOLDERS)


def reference_request_text(settings, name, entry_text, profile, picked=(), sheet=None, obj=False):
    """The reference-art request of one sheet (``sheet``: an item of :func:`sheet_plan`; None = the profile's
    first sheet): the reference prompt (the first sheet) or the other-sheets prompt (a sheet drawn from another
    one) with ``{art_style}``, ``{character_name}``, ``{glossary_entry}``, ``{character_profile}``,
    ``{sheet_outfit}`` (:func:`sheet_outfit_text`) and ``{reference_list}`` (``picked``: :func:`own_art_references`,
    or the parent sheet, written like the chapter image request's list); a line whose placeholder is empty is
    removed. When ``{sheet_outfit}`` says what the sheet wears, ``{character_profile}`` leaves the outfits out.
    ``obj`` (a glossary entry that is not a character, :func:`is_object_entry`): the object reference prompt
    (``{art_style}``, ``{character_name}``, ``{glossary_entry}``, ``{reference_list}``)."""
    if sheet is None:
        sheet = sheet_plan(profile, 1)[0]
    outfit = sheet_outfit_text(settings, sheet)
    if obj:
        template = settings.object_reference_prompt
    else:
        template = settings.reference_prompt if sheet.get('parent') is None else settings.reference_variant_prompt
    return fill_placeholders(template, {
        'art_style': settings.art_style, 'character_name': name, 'glossary_entry': entry_text,
        'character_profile': profile_prompt_text(profile, outfits=not outfit), 'sheet_outfit': outfit,
        'reference_list': reference_list_text(picked, settings.reference_line,
                                              placeholder_text(settings, 'style_reference')),
    }, LINE_DROP_PLACEHOLDERS + ('reference_list',))


def character_profiles_text(refs, scene, settings):
    """``{character_profiles}``: one line per pictured character (``scene``, display names) that has a profile,
    from the ``character_profile_line`` placeholder text (``{name}``, ``{profile}``); '' when none does."""
    template = placeholder_text(settings, 'character_profile_line')
    if not template.strip():
        return ''
    lines, seen = [], set()
    for name in scene or ():
        key = _norm_space(name).casefold()
        text = profile_prompt_text(profile_text(refs, name))
        if not key or key in seen or not text:
            continue
        seen.add(key)
        lines.append(fill_placeholders(template, {'name': _norm_space(name), 'profile': text}))
    return '\n'.join(lines)


def pick_aspect_ratio(settings, chapter_number, index):
    """The ratio of image ``index`` (1-based) of chapter ``chapter_number`` (its position in the book): the fixed ratio, or -- with Auto --
    one of the ticked ratios chosen pseudo-randomly from a hash of ``chapter:index`` (stable across reruns of
    the same chapter, different between images). '' = send no ratio (Auto with nothing ticked)."""
    ratio = str(settings.aspect_ratio or '')
    if ratio != 'auto':
        return ratio if ratio in ASPECT_CHOICES else ''
    choices = list(settings.aspect_choices or ())
    if not choices:
        return ''
    try:
        chapter = int(chapter_number)
    except (TypeError, ValueError):
        chapter = 0
    digest = hashlib.sha256(f"{chapter}:{int(index)}".encode('ascii')).digest()
    return choices[int.from_bytes(digest[:4], 'big') % len(choices)]


# ---------------------------------------------------------------------------------------------
# Prompt profiles (the review / glossary refinement profile engine)
# ---------------------------------------------------------------------------------------------

def _profiles_base():
    from prompt_profiles import PromptSetProfiles
    return PromptSetProfiles


def builtin_profile_texts(per_chapter, auto_limit=None):
    import prompt_defaults as pd
    return {
        'auto_limit': str(auto_limit if auto_limit is not None else DEFAULTS['interactive_images_auto_limit']),
        'art_style': DEFAULTS['interactive_images_art_style'],
        'planner': pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT,
        'image_system': pd.DEFAULT_INTERACTIVE_IMAGES_IMAGE_SYSTEM_PROMPT,
        'image': pd.DEFAULT_INTERACTIVE_IMAGES_IMAGE_PROMPT,
        'css': pd.DEFAULT_INTERACTIVE_IMAGES_CSS_PROMPT,
        'per_chapter': str(per_chapter),
        'profile': pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT,
        'reference': pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT,
        'gif': pd.DEFAULT_INTERACTIVE_IMAGES_GIF_PROMPT,
        'reference_variant': pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT,
        'object_reference': pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT,
        'object_profile': pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT,
    }


class InteractiveImagesProfiles(_profiles_base()):
    """Interactive Images prompt profiles, without widgets: each holds the planner prompt, the image system
    prompt, the image prompt template, the CSS generation prompt and the images-per-chapter count (as text).

    Built-ins: Default (1 image per chapter), "Illustrated" (2) and "Styles only" (0: classes only, no image
    model needed). Every action writes the three profile keys and the active profile's runtime keys
    (``interactive_images_*_prompt``, ``interactive_images_per_chapter``) into ``owner.config``."""

    FIELDS = ('planner', 'image_system', 'image', 'css', 'per_chapter', 'art_style', 'profile', 'reference',
              'auto_limit', 'gif', 'reference_variant', 'object_reference', 'object_profile')
    PROFILES_KEY = 'interactive_images_prompt_profiles'
    DEFAULT_KEY = 'interactive_images_prompt_profile_default'
    ACTIVE_KEY = 'active_interactive_images_prompt_profile'
    RUNTIME_KEYS = (
        'interactive_images_planner_prompt',
        'interactive_images_image_system_prompt',
        'interactive_images_image_prompt',
        'interactive_images_css_prompt',
        'interactive_images_per_chapter',
        'interactive_images_art_style',
        'interactive_images_profile_prompt',
        'interactive_images_reference_prompt',
        'interactive_images_auto_limit',
        'interactive_images_gif_prompt',
        'interactive_images_reference_variant_prompt',
        'interactive_images_object_reference_prompt',
        'interactive_images_object_profile_prompt',
    )
    LABEL = 'interactive images prompt profile'
    DEFAULT_BUILTIN = builtin_profile_texts(1)
    BUILTINS = {
        'Illustrated': builtin_profile_texts(2),
        'Styles only': builtin_profile_texts(0),
    }

    def __init__(self, owner, *, persist=None, log=None, on_runtime=None):
        self.on_runtime = on_runtime
        # the one-time prompt migration (the {priority_characters} and {sheet_outfit} lines) runs on the stored
        # profiles while they are read, then is marked done in the config they are written back to
        self._migrate = prompt_migration_pending(getattr(owner, 'config', None))
        super().__init__(owner, dict(self.DEFAULT_BUILTIN), persist=persist, log=log)
        if self._migrate and isinstance(getattr(owner, 'config', None), dict):
            mark_prompt_migration_done(owner.config)
        self._migrate = False
        # the placeholder texts' one-time migration (the sheet_outfit_bare default), marked done in the same config
        migrate_placeholder_texts(getattr(owner, 'config', None))

    def _clean_set(self, value, fallback):
        cleaned = super()._clean_set(value, fallback)
        cleaned['planner'] = upgrade_draft_planner(cleaned.get('planner', ''))
        cleaned['image'] = upgrade_old_image_prompt(cleaned.get('image', ''))
        cleaned['reference'] = upgrade_old_reference_prompt(cleaned.get('reference', ''))
        if getattr(self, '_migrate', False):
            if cleaned['planner'].strip():
                cleaned['planner'] = migrate_planner_prompt(cleaned['planner'])
            if cleaned['reference'].strip():
                cleaned['reference'] = migrate_reference_prompt(cleaned['reference'])
        cleaned['profile'] = upgrade_old_profile_prompt(cleaned.get('profile', ''))
        cleaned['reference_variant'] = upgrade_old_reference_variant_prompt(cleaned.get('reference_variant', ''))
        cleaned['object_reference'] = upgrade_old_object_reference_prompt(cleaned.get('object_reference', ''))
        cleaned['object_profile'] = upgrade_old_object_profile_prompt(cleaned.get('object_profile', ''))
        cleaned['art_style'] = upgrade_old_art_style(cleaned.get('art_style', ''))
        return cleaned

    def _write_runtime(self, texts):
        values = dict(texts)
        values['per_chapter'] = normalize_per_chapter(values.get('per_chapter', '1'))
        values['auto_limit'] = str(parse_auto_limit(values.get('auto_limit', DEFAULTS['interactive_images_auto_limit'])))
        if self.on_runtime is not None:
            self.on_runtime(values)
            return
        config = self.owner.config
        for field_name, key in zip(self.FIELDS, self.RUNTIME_KEYS):
            config[key] = values.get(field_name, '')


def profile_texts_for_run(config):
    """The active profile's texts without building widgets (the runner; falls back to the runtime keys)."""
    settings = settings_from_config(config)
    return {
        'planner': settings.planner_prompt,
        'image_system': settings.image_system_prompt,
        'image': settings.image_prompt,
        'css': settings.css_prompt,
        'per_chapter': AUTO_PER_CHAPTER if settings.per_chapter_auto else str(settings.per_chapter),
        'art_style': settings.art_style,
        'profile': settings.profile_prompt,
        'reference': settings.reference_prompt,
        'auto_limit': str(settings.auto_limit),
        'gif': settings.gif_prompt,
        'reference_variant': settings.reference_variant_prompt,
        'object_reference': settings.object_reference_prompt,
        'object_profile': settings.object_profile_prompt,
    }


# ---------------------------------------------------------------------------------------------
# Glossary of a book
# ---------------------------------------------------------------------------------------------

def find_book_glossary(output_dir, owner=None):
    """The book's glossary file. With ``owner`` (the main window or a HeadlessOwner): exactly the glossary
    translation uses for this book now (``RunEnvMixin._resolve_book_glossary``: the one the Load Glossary
    button / auto-load put in effect, else the Glossary Mode's auto-glossary output). In the No glossary mode
    translation uses none, but the pictures still need the characters: the glossary the book has
    (:func:`set_aside_glossary`). None when the book has none.
    Without an owner: the translator's own lookup with no settings (else the output folder)."""
    if owner is not None and callable(getattr(owner, '_resolve_book_glossary', None)):
        try:
            return owner._resolve_book_glossary(output_dir) or set_aside_glossary(output_dir, owner)
        except Exception:
            return None
    try:
        from TransateKRtoEN import find_glossary_file
        found = find_glossary_file(output_dir, settings={})
        if found:
            return found
    except Exception:
        pass
    for name in ('glossary.csv', 'glossary.md', 'glossary.txt', 'glossary.json'):
        path = os.path.join(output_dir, name)
        if os.path.isfile(path):
            return path
    return None


def glossary_mode_off(owner):
    """Whether ``owner``'s Glossary Mode is No glossary (translation then uses no glossary)."""
    try:
        return owner._current_auto_glossary_mode() == 'no_glossary'
    except Exception:
        return False


def _set_aside_settings(owner, source_path, settings):
    """``settings`` of ``_book_glossary_inputs`` without the No glossary mode: the book's own files, and the
    glossary mapped to this book (not the one loaded for every book, which may be another book's)."""
    mapping = getattr(owner, 'manual_glossary_map', None)
    mapped = ''
    if isinstance(mapping, dict) and source_path:
        source = str(source_path)
        mapped = (mapping.get(source) or mapping.get(os.path.normpath(os.path.abspath(source)))
                  or mapping.get(os.path.normpath(source)) or '')
    return dict(settings, AUTO_GLOSSARY_MODE='', MANUAL_GLOSSARY=mapped)


def set_aside_glossary(output_dir, owner):
    """The glossary the book has while the Glossary Mode is No glossary: the mode only keeps it out of the
    translation requests, it does not mean that the book has no characters. None in the other modes."""
    if not glossary_mode_off(owner) or not callable(getattr(owner, '_book_glossary_inputs', None)):
        return None
    from TransateKRtoEN import find_glossary_file
    source_path, settings = owner._book_glossary_inputs(output_dir)
    return find_glossary_file(output_dir, source_path=source_path or None,
                              settings=_set_aside_settings(owner, source_path, settings))


def book_glossary_line(path, owner=None):
    """The Characters page's line about the glossary its characters come from."""
    if not path:
        return "This book has no glossary, so no characters are listed from one."
    if glossary_mode_off(owner):
        return f"Characters from this book's glossary (translation does not use it: Glossary Mode is No glossary): {path}"
    return f"Characters from the glossary translation uses for this book: {path}"


def book_glossary_lookup(output_dir, owner=None):
    """A zero-argument callable that returns :func:`find_book_glossary`'s answer. The owner's settings are read now
    (GUI thread); the folder scan runs when it is called, so a worker thread can do it (a click no longer waits for
    the glossary folder walk)."""
    inputs = getattr(owner, '_book_glossary_inputs', None) if owner is not None else None
    if callable(inputs) and callable(getattr(owner, '_resolve_book_glossary', None)):
        try:
            source_path, settings = inputs(output_dir)
            if glossary_mode_off(owner):
                settings = _set_aside_settings(owner, source_path, settings)
        except Exception:
            return lambda: None

        def lookup():
            try:
                from TransateKRtoEN import find_glossary_file
                return find_glossary_file(output_dir, source_path=source_path or None, settings=settings)
            except Exception:
                return None
        return lookup
    return lambda: find_book_glossary(output_dir, owner)


def glossary_resolver(config):
    """A side-effect-free owner for :func:`find_book_glossary` from a config snapshot (screens that have no
    owner of their own: the mobile app); None when ``run_env`` is not importable."""
    try:
        from run_env import GlossaryResolver
        return GlossaryResolver(config)
    except Exception:
        return None


def attach_previous_descriptions(entries, glossary_path, config=None):
    """With the Description tracker on (``config``, else the environment), each entry the tracker beside
    ``glossary_path`` kept earlier descriptions of gets them under :data:`PREVIOUS_DESCRIPTIONS_KEY` (the newest
    "Max previous descriptions" of them, oldest first, never its current description). ``entries`` are changed in
    place; returns how many got any."""
    if not glossary_path or not entries:
        return 0
    try:
        import description_tracking as dt
    except Exception:
        return 0
    settings = dict(config) if hasattr(config, 'keys') else None
    limit = dt.max_previous(settings)
    if not dt.tracking_enabled(settings) or limit == 0:
        return 0
    from glossary_paths import glossary_with_sidecar
    tracker = dt.load_tracker(dt.tracker_path_for_glossary(
        glossary_with_sidecar(glossary_path, dt.tracker_path_for_glossary)))
    count = 0
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        previous = dt.newest(dt.previous_descriptions(tracker, entry.get('raw_name') or entry.get('translated_name'),
                                                      entry.get('description') or ''), limit)
        if previous:
            entry[PREVIOUS_DESCRIPTIONS_KEY] = previous
            count += 1
    return count


def load_glossary_entries(output_dir, path=None, owner=None, config=None):
    """The entries of the book's glossary (``path``, else :func:`find_book_glossary`). With the Relations Tracker on
    (``config``, else the owner's config, else the environment) the names its tracker links as one character are
    folded into the main name's entry (:func:`merge_same_character_entries`): one character, one profile and one
    reference sheet."""
    path = path or find_book_glossary(output_dir, owner)
    if not path:
        return []
    try:
        from glossary_usage import parse_glossary_file
        entries = list(parse_glossary_file(path) or [])
    except Exception:
        return []
    if config is None and owner is not None:
        config = getattr(owner, 'config', None)
    attach_previous_descriptions(entries, path, config)
    try:
        return merge_same_character_entries(entries, same_character_tracker(path, config))
    except Exception:
        return entries


__all__ = [name for name in dir() if not name.startswith('_') and name not in (
    'copy', 'difflib', 'hashlib', 'json', 'math', 'os', 're', 'shutil', 'tempfile', 'threading', 'dataclass', 'field',
    'Dict', 'List', 'Optional', 'Tuple')]
