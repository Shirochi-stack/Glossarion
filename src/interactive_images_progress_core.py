"""Interactive Images progress: the per-book progress file, its rows, stats and actions (GUI-free).

``<output>/Interactive_Images/interactive_images_progress.json`` (inside the subfolder, so the
translation Progress Manager never lists it as a chapter). Mirrors ``glossary_progress_core``'s public
shape (find / open / reload / signature / rows / stats / actions) and reuses its locked, atomic
writer: every change goes through :func:`mutate` (cross-process lock + re-read + atomic replace).

Each chapter entry records the hash of the translated chapter's visible text it was built from; a
chapter whose text changed since (retranslated) shows as ``stale``.
"""

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional

import interactive_images_core as core

PROGRESS_VERSION = 1

#: Stored statuses; ``stale``, ``not_built`` and ``waiting`` (the translation is not done yet) are derived.
STORED_STATUSES = ('pending', 'in_progress', 'completed', 'css_only', 'partial', 'failed', 'rejected', 'skipped',
                   'qa_failed')

STATUS_ICONS = {
    'completed': '✅',
    'css_only': '🎨',
    'partial': '⚠️',
    'failed': '❌',
    'rejected': '🚫',
    'qa_failed': '🔍',
    'skipped': '⏭️',
    'in_progress': '🔄',
    'pending': '❓',
    'stale': '🕒',
    'not_built': '⬜',
    'waiting': '📝',
}
#: What a row's pictures are: ``image`` or ``gif`` (GIF mode; ``''`` = nothing planned, a skipped chapter).
MEDIA_ICONS = {'image': '🖼', 'gif': '🎞'}
MEDIA_NAMES = {'image': 'Image', 'gif': 'GIF'}
STATUS_LABELS = {
    'completed': 'Completed',
    'css_only': 'Styles only',
    'partial': 'Partial',
    'failed': 'Failed',
    'rejected': 'Rejected (text changed)',
    'qa_failed': 'QA failed',
    'skipped': 'Skipped',
    'in_progress': 'In Progress',
    'pending': 'Pending',
    'stale': 'Stale (chapter changed)',
    'not_built': 'Not built',
    'waiting': 'Waiting for translation',
}
#: Row colours (the Progress Manager vocabulary where the status exists there).
STATUS_COLORS = {
    'completed': 'green',
    'css_only': '#17a2b8',
    'partial': 'orange',
    'failed': 'red',
    'rejected': 'red',
    'qa_failed': '#e67e22',
    'skipped': '#9aa0a6',
    'in_progress': 'orange',
    'pending': 'white',
    'stale': '#d69e2e',
    'not_built': '#2b6cb0',
    'waiting': '#718096',
}
#: Legend groups (the clickable stats chips).
STATUS_GROUPS = {
    'built': ('completed', 'css_only'),
    'skipped': ('skipped',),
    'partial': ('partial',),
    'stale': ('stale',),
    'failed': ('failed',),
    'rejected': ('rejected',),
    'qa_failed': ('qa_failed',),
    'not_built': ('not_built', 'pending', 'in_progress'),
    'waiting': ('waiting',),
}
#: The stats chips, in order: (group, label, colour) (desktop tab and mobile Images tab).
STAT_CHIPS = (
    ('built', "✅ Built", '#27ae60'),
    ('skipped', "⏭️ Skipped", '#94a3b8'),
    ('partial', "⚠️ Partial", 'orange'),
    ('stale', "🕒 Stale", '#d69e2e'),
    ('failed', "❌ Failed", '#e74c3c'),
    ('rejected', "🚫 Rejected", '#e74c3c'),
    ('qa_failed', "🔍 QA failed", '#e67e22'),
    ('not_built', "⬜ Not built", '#5a9fd4'),
    ('waiting', "📝 Waiting", '#a0aec0'),
)
#: Statuses "Build pending" leaves alone (when not stale).
DONE_STATUSES = ('completed', 'css_only')

_HTML_EXTENSIONS = ('.html', '.htm', '.xhtml')
_RESPONSE_NUM_RE = re.compile(r'^response_(\d+)', re.I)


# ---------------------------------------------------------------------------------------------
# File I/O (glossary_progress_core's lock + atomic writer)
# ---------------------------------------------------------------------------------------------

def write_json_atomic(path, data):
    from glossary_progress_core import _write_glossary_progress_atomic
    _write_glossary_progress_atomic(path, data)


def empty_progress():
    return {'version': PROGRESS_VERSION, 'profile': '', 'stylesheet': {}, 'chapters': {}}


def read_progress_file(path):
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return empty_progress()
    if not isinstance(data, dict):
        return empty_progress()
    data.setdefault('version', PROGRESS_VERSION)
    if not isinstance(data.get('chapters'), dict):
        data['chapters'] = {}
    return data


def mutate(path, fn):
    """Apply ``fn(data)`` to the newest progress file under the cross-process lock and write it atomically.
    Returns ``fn``'s result."""
    from glossary_progress_core import _locked_glossary_progress_write

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _locked_glossary_progress_write(path):
        data = read_progress_file(path)
        result = fn(data)
        write_json_atomic(path, data)
        return result


def find_progress(output_dir):
    path = core.progress_path(output_dir)
    return path if os.path.isfile(path) else None


def progress_signature(path):
    """(mtime_ns, ctime_ns, size) of the progress file, None when missing."""
    try:
        stat = os.stat(path)
        return (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    except OSError:
        return None


def glossary_signature(path, config=None):
    """Changes when the characters :func:`core.load_glossary_entries` reads from the glossary ``path`` do: the file,
    and the relations / description trackers beside it with the settings that turn them on."""
    if not path:
        return None
    out = [progress_signature(path)]
    try:
        import description_tracking as dt
        import relations_tracking as rt
        settings = dict(config) if hasattr(config, 'keys') else None
        if rt.tracking_enabled(settings):
            out.append(('relations', progress_signature(rt.tracker_path_for_glossary(str(path)))))
        if dt.tracking_enabled(settings):
            out.append(('descriptions', dt.max_previous(settings),
                        progress_signature(dt.tracker_path_for_glossary(str(path)))))
    except Exception:
        pass
    return tuple(out)


def book_signature(output_dir):
    """Changes when the images progress file or the translation progress file changes (row staleness)."""
    return (progress_signature(core.progress_path(output_dir)),
            progress_signature(os.path.join(output_dir, 'translation_progress.json')))


# ---------------------------------------------------------------------------------------------
# Translated chapters of a book
# ---------------------------------------------------------------------------------------------

@dataclass
class TranslatedChapter:
    key: str                 # output file name (the progress key)
    number: int              # the chapter number (the gender tracker's key; not unique: every notice is 0)
    output_file: str
    path: str
    status: str              # translation status
    title: str = ''
    position: int = 0        # 1-based position in the book (OPF spine): unique, names the images
    source_name: str = ''    # the source file the chapter came from (``original_basename``)
    skip_reason: str = ''    # why glossary extraction would skip it too ('' = not skipped)


def _chapter_number(entry, output_file, fallback):
    match = _RESPONSE_NUM_RE.match(os.path.basename(output_file))
    if match:
        return int(match.group(1))
    value = entry.get('actual_num')
    try:
        number = float(value)
        if number.is_integer():
            return int(number)
    except (TypeError, ValueError):
        pass
    return fallback


def _stem(name):
    return os.path.splitext(os.path.basename(str(name or '')))[0].casefold()


def glossary_skip_rules(config=None, owner=None):
    """The glossary's skip rules as ``{'skip_title_header_only': bool, 'special': settings, 'image_skip_range':
    (min, max)}``: what glossary extraction skips, read from the user's settings the way the glossary run reads
    them, plus the Interactive Images skip ranges (:func:`interactive_images_core.skip_range`; (1, 1) = none) and the
    Media mode that decides which of them applies (``image_skip_range``, ``gif_skip_range``, ``gif_range_set``
    -- a blank GIF range means no GIFs in Mixed -- and ``media``).

    ``owner`` (the desktop window or a HeadlessOwner): its own run-environment values; otherwise the
    ``config`` keys (the mobile app's snapshot). Neither: the defaults (title/header-only skipped, special
    files skipped with the default keyword lists)."""
    from epub_special_files import glossary_special_file_settings, glossary_special_file_settings_for_owner

    config = config if isinstance(config, dict) else (getattr(owner, 'config', None) or {})
    skip_title = config.get('glossary_skip_title_header_only', True)
    value = getattr(owner, '_glossary_skip_title_header_only_env_value', None)
    if callable(value):
        try:
            skip_title = value() == '1'
        except Exception:
            pass
    if owner is not None and hasattr(owner, 'translate_special_files_var'):
        special = glossary_special_file_settings_for_owner(owner)
    else:
        special = glossary_special_file_settings({
            'TRANSLATE_SPECIAL_FILES': '1' if config.get('translate_special_files') else '0',
            'SPECIAL_FILE_KEYWORDS': str(config.get('special_file_keywords') or ''),
            'SPECIAL_FILE_EXACT': str(config.get('special_file_exact') or ''),
            'GLOSSARY_NEVER_CONSIDER_IN_BETWEEN_FILES_AS_SPECIAL': '1' if config.get(
                'never_consider_in_between_files_as_special', True) else '0',
        })
    if isinstance(skip_title, str):
        skip_title = skip_title.strip().lower() in ('1', 'true', 'yes', 'on')
    # the Interactive Images skip range rides along: every caller (runner, both progress views) already reads these
    # rules from the same settings, so they agree on which chapters it leaves out
    return {'skip_title_header_only': bool(skip_title), 'special': special,
            'image_skip_range': core.skip_range(config),
            'gif_skip_range': core.skip_range(config, core.GIF_SKIP_RANGE_KEY),
            'gif_range_set': core.skip_range_is_set(config, core.GIF_SKIP_RANGE_KEY),
            'media': core.normalize_media(config.get('interactive_images_media'))}


_SOURCE_CACHE = {}


def book_source_epub(output_dir):
    """The book's source EPUB, found from its output folder alone (``library_core.find_raw_source_for_folder``:
    the library registries, then the folder's ``source_epub.txt``; validated against the folder's chapters).
    '' when there is none or it is not an EPUB. Cached per folder while the file exists."""
    key = os.path.normcase(os.path.abspath(str(output_dir or '')))
    cached = _SOURCE_CACHE.get(key)
    if cached is not None:
        source, checked = cached
        if (source and os.path.isfile(source)) or (not source and time.monotonic() - checked < 30):
            return source   # (none found: looked up again after 30 s, not on every refresh)
    try:
        from library_core import find_raw_source_for_folder
        source = str(find_raw_source_for_folder(output_dir) or '')
    except Exception:
        source = ''
    if not (source.lower().endswith('.epub') and os.path.isfile(source)):
        source = ''
    _SOURCE_CACHE[key] = (source, time.monotonic())
    return source


def book_spine(output_dir):
    """The book's OPF spine (HTML file names in reading order); [] when the book has no OPF (text, PDF, ...).
    The translation's own spine reader (workspace ``content.opf``, then the run's ``EPUB_PATH``), else the spine of
    the book's source EPUB (:func:`book_source_epub`: what the Glossary tab reads, and the only one an app process
    that sets no ``EPUB_PATH`` has while the workspace holds no ``content.opf``)."""
    try:
        from TransateKRtoEN import _single_pass_spine_files
        spine = list(_single_pass_spine_files(output_dir) or [])
        if spine:
            return spine
        source = book_source_epub(output_dir)
        return list(_single_pass_spine_files('', source) or []) if source else []
    except Exception:
        return []


# ---- Pick characters: mention counts ----------------------------------------------------------------------------
#: ``{book key: (text signature, spellings fingerprint, counts, kind)}``: the counts of the last glossary of each book
_FREQUENCY_CACHE = {}
_HTML_NAME = re.compile(r'\.(?:x?html?|xml)$', re.I)


def frequency_sources(output_dir):
    """``(kind, files)`` Pick characters counts the mentions in: the book's source text -- the extraction cache
    (``chapters_full.json``) in the output folder, else the source EPUB (:func:`book_source_epub`) -- (kind
    ``'source'``), else the translated chapters (``'translated'``); ``('', [])`` when there is no text at all."""
    output_dir = str(output_dir or '')
    full = os.path.join(output_dir, 'chapters_full.json')
    if os.path.isfile(full):
        return 'source', [full]
    epub = book_source_epub(output_dir) if output_dir else ''
    if epub:
        return 'source', [epub]
    try:
        files = [c.path for c in translated_chapters(output_dir, completed_only=True)]
    except Exception:
        files = []
    return ('translated', files) if files else ('', [])


def _files_signature(files):
    out = []
    for path in files:
        try:
            stat = os.stat(path)
            out.append((os.path.normcase(os.path.abspath(path)), stat.st_mtime_ns, stat.st_size))
        except OSError:
            out.append((path, None, None))
    return tuple(out)


def _json_list_items(text):
    """The elements of a JSON list, one at a time: ``json.load`` of a whole book holds the interpreter (and so the
    window) until its last chapter is read. Any other JSON gives nothing; a broken list raises ``ValueError``."""
    decoder, space = json.JSONDecoder(), json.decoder.WHITESPACE
    at = space.match(text, 0).end()
    if text[at:at + 1] != '[':
        return
    at = space.match(text, at + 1).end()
    while text[at:at + 1] != ']':
        item, at = decoder.raw_decode(text, at)
        yield item
        at = space.match(text, at).end()
        if text[at:at + 1] == ',':
            at = space.match(text, at + 1).end()
        elif text[at:at + 1] != ']':
            raise ValueError("not a JSON list")


def _source_texts(files, stop=None):
    """The HTML / text of ``files`` (:func:`frequency_sources`): each chapter body of a ``chapters_full.json``, each
    HTML document of an EPUB, else the file itself."""
    import zipfile

    for path in files:
        if stop is not None and stop.is_set():
            return
        lower = path.lower()
        try:
            if lower.endswith('.json'):
                with open(path, 'r', encoding='utf-8') as handle:
                    text = handle.read()
                for chapter in _json_list_items(text):
                    if stop is not None and stop.is_set():
                        return
                    if isinstance(chapter, dict) and chapter.get('body'):
                        yield str(chapter['body'])
            elif lower.endswith('.epub'):
                with zipfile.ZipFile(path) as book:
                    for name in book.namelist():
                        if stop is not None and stop.is_set():
                            return
                        if _HTML_NAME.search(name) and not name.lower().endswith(('.opf', '.ncx', 'container.xml')):
                            yield book.read(name).decode('utf-8', 'replace')
            else:
                with open(path, 'r', encoding='utf-8', errors='replace') as handle:
                    yield handle.read()
        except (OSError, ValueError, zipfile.BadZipFile):
            continue


def _with_pauses(texts):
    """``texts``, with a short rest every few milliseconds of work on them: the window's thread gets its turn at once
    (on Windows it else waits about 15 ms each time it needs the interpreter, 16 times to paint one list)."""
    worked = time.perf_counter()
    for text in texts:
        yield text
        if time.perf_counter() - worked > 0.003:
            time.sleep(0.0005)
            worked = time.perf_counter()


def remembered_pick_frequencies(output_dir, spellings_by_name):
    """The counts last made for this book and these spellings (:func:`pick_frequencies`), or None; reads no file, so
    the Pick characters list can show them the moment it opens (the background count checks the text again)."""
    cached = _FREQUENCY_CACHE.get(os.path.normcase(os.path.abspath(str(output_dir or ''))))
    if cached and cached[1] == core.pick_spellings_fingerprint(spellings_by_name):
        return dict(cached[2])
    return None


def pick_frequencies(output_dir, spellings_by_name, stop=None):
    """``({name: mentions}, kind)`` for Pick characters' Most frequent order: :func:`core.mention_counts` of the
    book's text (:func:`frequency_sources`; ``kind`` 'source', 'translated' or '' when the book has none). Run it
    off the GUI thread: a long book takes a moment. Cached per book while its text files and the glossary's
    spellings stay the same. ``stop`` (an Event) ends it early: None is returned and nothing is cached."""
    key = os.path.normcase(os.path.abspath(str(output_dir or '')))
    fingerprint = core.pick_spellings_fingerprint(spellings_by_name)
    kind, files = frequency_sources(output_dir)
    signature = (kind, _files_signature(files))
    cached = _FREQUENCY_CACHE.get(key)
    if cached and cached[0] == signature and cached[1] == fingerprint:
        return dict(cached[2]), kind
    counts = core.mention_counts(_with_pauses(_source_texts(files, stop)), spellings_by_name)
    if stop is not None and stop.is_set():
        return None
    _FREQUENCY_CACHE[key] = (signature, fingerprint, dict(counts), kind)
    return counts, kind


_STRUCTURE_CACHE = {}

# Markup whose text the glossary's classification leaves out of a chapter's body text
_NON_BODY = re.compile(r'<!--.*?-->|<!\[CDATA\[.*?\]\]>|<!DOCTYPE[^>]*>|<\?.*?\?>'
                       r'|<(script|style|noscript|template|title|h[1-6])\b[^>]*>.*?</\1\s*>', re.I | re.S)
_TAG = re.compile(r'<[^>]*>')
_WORD = re.compile(r'\w{2}')


def _has_body_text(raw):
    """Whether a chapter has text outside its headings, title, scripts and comments -- then its structural kind is
    plainly '' (a normal chapter). A quick text check: no HTML parse, which took seconds over a long book and,
    on the Progress Manager's worker thread, starved the window. ``False`` only means "not sure"."""
    try:
        text = raw.decode('utf-8', errors='replace') if isinstance(raw, bytes) else str(raw)
    except Exception:
        return False
    body = _TAG.sub(' ', _NON_BODY.sub(' ', text))
    return bool(_WORD.search(re.sub(r'&[#\w]+;', ' ', body)))


def _structural_kind(path):
    """The glossary's structural kind of a chapter file (``image_only`` / ``title_header_only`` / ``empty`` / ''),
    cached per file signature."""
    sig = progress_signature(path)
    cached = _STRUCTURE_CACHE.get(path)
    if cached and cached[0] == sig:
        return cached[1]
    try:
        from epub_special_files import classify_glossary_html_document
        with open(path, 'rb') as handle:
            raw = handle.read()
        kind = '' if _has_body_text(raw) else classify_glossary_html_document(raw)['structural_kind']
    except Exception:
        kind = ''
    _STRUCTURE_CACHE[path] = (sig, kind)
    return kind


_SKIP_LABELS = {'image_only': 'image-only', 'empty': 'empty', 'title_header_only': 'title/header-only'}


def chapter_skip_reason(path, rules):
    """Why glossary extraction would skip the chapter at ``path`` for its structure ('' = it would not):
    the glossary's own classification (``epub_special_files.classify_glossary_html_document``) of the
    translated HTML; title/header-only only while the glossary's skip setting is on."""
    kind = _structural_kind(path)
    if kind == 'title_header_only' and not (rules or {}).get('skip_title_header_only', True):
        return ''
    return _SKIP_LABELS.get(kind, '')


def translated_chapters(output_dir, *, completed_only=False, rules=None, whole_book=False):
    """The book's chapter outputs (HTML) from ``translation_progress.json``, in the book's reading order (the OPF
    spine; chapters the spine does not name follow, by chapter number). ``status`` is the translation status;
    merged chapters (their parent's file) are left out. ``position`` is the unique 1-based place in the book;
    ``skip_reason`` says why the glossary skips a chapter (``rules``: :func:`glossary_skip_rules`).

    ``whole_book`` (the progress views and the runner's model): every chapter of the book, also the ones the
    translation has not finished yet -- an entry whose output file is not written yet, and a spine document with
    no entry at all (``status`` '', its key the ``response_<name>.html`` the translation writes). Those are
    "Waiting for translation" rows (:func:`awaiting_translation`): never built, never failed."""
    path = os.path.join(output_dir, 'translation_progress.json')
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            prog = json.load(handle)
    except (OSError, ValueError):
        prog = {}
    entries = (prog.get('chapters') or {}) if isinstance(prog, dict) else {}
    seen, out = set(), []
    for index, entry in enumerate(entries.values() if isinstance(entries, dict) else ()):
        if not isinstance(entry, dict):
            continue
        output_file = os.path.basename(str(entry.get('output_file') or ''))
        status = str(entry.get('status') or '')
        if not output_file or status == 'merged' or output_file in seen:
            continue
        if not output_file.lower().endswith(_HTML_EXTENSIONS):
            continue
        full = os.path.join(output_dir, output_file)
        if not os.path.isfile(full):
            if not whole_book or completed_only:
                continue
            if status.startswith('completed'):
                status = ''          # recorded as done, but the file is gone: translated again first
        if completed_only and not status.startswith('completed'):
            continue
        seen.add(output_file)
        out.append(TranslatedChapter(output_file, _chapter_number(entry, output_file, index + 1), output_file,
                                     full, status, str(entry.get('title') or ''),
                                     source_name=os.path.basename(str(entry.get('original_basename') or ''))))
    _place_in_book(out, output_dir, rules if rules is not None else glossary_skip_rules(),
                   whole_book=whole_book and not completed_only)
    return out


def _response_name(source_name):
    """The output file name the translation writes for a source document (``response_<stem>.html``)."""
    return f"response_{os.path.splitext(os.path.basename(str(source_name)))[0]}.html"


def _place_in_book(chapters, output_dir, rules, whole_book=False):
    """Order ``chapters`` by the OPF spine, set each one's ``position``, and mark the ones the glossary skips.
    ``whole_book``: add a not-yet-translated chapter (status '') for each spine document no entry names (only when
    every entry found its spine place)."""
    from epub_special_files import glossary_special_file_flags

    spine = book_spine(output_dir)
    index_of = {}
    for index, name in enumerate(spine):
        index_of.setdefault(_stem(name), index)
    flags = glossary_special_file_flags(spine, rules['special']) if spine else []
    order = {}
    for chapter in chapters:
        stem = _stem(chapter.source_name)
        hit = index_of.get(stem) if stem else None
        if hit is None:
            hit = index_of.get(re.sub(r'^response_', '', _stem(chapter.output_file)))
        if hit is not None:
            order[chapter.key] = hit
            chapter.source_name = os.path.basename(spine[hit])
    if whole_book and spine and len(order) == len(chapters):
        # every entry has its spine place: the spine documents no entry names yet are the rest of the book (an entry
        # without a place, e.g. old output names, could be any of them: then none is added rather than a duplicate)
        placed, keys = set(order.values()), {chapter.key for chapter in chapters}
        for index, name in enumerate(spine):
            key = _response_name(name)
            if index in placed or key in keys or index_of.get(_stem(name)) != index:
                continue
            keys.add(key)
            digits = re.findall(r'\d+', _stem(name))   # the number the translation gives it (chapter0007 -> 7)
            chapters.append(TranslatedChapter(key, int(digits[-1]) if digits else 0, key,
                                              os.path.join(output_dir, key), '',
                                              source_name=os.path.basename(str(name))))
            order[key] = index
    chapters.sort(key=lambda c: (order[c.key] if c.key in order else len(spine), c.number, c.key))
    unmatched = [c for c in chapters if c.key not in order]
    for chapter in chapters:
        if chapter.key in order:
            chapter.position = order[chapter.key] + 1
    if unmatched:
        # no spine place: keep the chapter number as the position when every number is distinct (the old
        # names), else count on after the spine so that no two chapters share a name
        numbers = [c.number for c in unmatched]
        distinct = not spine and len(set(numbers)) == len(numbers) and min(numbers) > 0
        for offset, chapter in enumerate(unmatched, 1):
            chapter.position = chapter.number if distinct else len(spine) + offset
    for chapter in chapters:
        if chapter.key in order and flags[order[chapter.key]]:
            chapter.skip_reason = 'special file'
        elif translation_completed(chapter):   # only chapters the step can build are classified
            chapter.skip_reason = chapter_skip_reason(chapter.path, rules)


def translation_completed(chapter):
    return str(chapter.status or '').startswith('completed')


#: Completed translations with nothing to illustrate: an image-only copy and an empty chapter.
UNLISTED_TRANSLATION_STATUSES = ('completed_image_only', 'completed_empty')


def chapter_listed(chapter):
    """Whether the Interactive Images list shows a chapter: its translation completed (the chapters the
    runner can build), is not an image-only or empty copy, and is not one the glossary skips
    (``skip_reason``: a special file, an image-only / empty / title-header-only document). A chapter listed
    without an images entry is a "Not built" row; skipped, failed, QA-failed and in-progress translations
    are not listed."""
    return (translation_completed(chapter) and str(chapter.status or '') not in UNLISTED_TRANSLATION_STATUSES
            and not chapter.skip_reason)


#: Row icon and label of each skip reason (the Glossary tab's icons for the same reasons).
#: A chapter the Interactive Images skip range leaves out ("3" = images in every 3rd chapter, "3-7" = a random gap).
SKIP_RANGE_REASON = 'skip range'
SKIP_ICONS = {'image-only': '📸', 'empty': '📄', 'title/header-only': '🏷️', 'special file': '⏭️',
              SKIP_RANGE_REASON: '⏩'}
SKIP_LABELS = {'image-only': 'Image Only (Skipped)', 'empty': 'Empty (Skipped)',
               'title/header-only': 'Title/Header Only (Skipped)', 'special file': 'Special File (Skipped)',
               SKIP_RANGE_REASON: 'Skip Range (Skipped)'}
#: The statuses a chapter the skip range leaves out shows as Skipped instead of: nothing kept from a build (a chapter
#: built before the range was set keeps its pictures and its status).
SKIP_RANGE_REPLACES = ('not_built', 'pending', 'failed', 'rejected', 'skipped')


def chapter_skip(chapter):
    """Why a chapter is a "Skipped" row ('' = not skipped): a special file (by its name and place in the book, as
    the glossary decides it, translated yet or not); for a completed translation also the glossary's structural
    skip reason, or an image-only / empty translated copy."""
    if chapter.skip_reason == 'special file':
        return chapter.skip_reason
    if not translation_completed(chapter):
        return ''
    if chapter.skip_reason:
        return chapter.skip_reason
    return {'completed_image_only': 'image-only', 'completed_empty': 'empty'}.get(str(chapter.status or ''), '')


def awaiting_translation(chapter):
    """A chapter whose translation is not done yet and that no skip rule leaves out: a "Waiting for translation"
    row, never built and never counted as failed (it becomes buildable once its translation completes)."""
    return not translation_completed(chapter) and not chapter_skip(chapter)


def book_rows_chapters(model):
    """The chapters the Images and TTS lists show, in book order: the buildable ones, the skipped ones and the
    ones still waiting for their translation -- the whole book."""
    return [chapter for chapter in model.chapters
            if chapter_listed(chapter) or chapter_skip(chapter) or awaiting_translation(chapter)]


# ---------------------------------------------------------------------------------------------
# Model, rows, stats
# ---------------------------------------------------------------------------------------------

@dataclass
class ImagesModel:
    output_dir: str
    path: str
    data: dict
    chapters: List[TranslatedChapter] = field(default_factory=list)
    _hash_cache: dict = field(default_factory=dict)
    rules: Any = None          # glossary_skip_rules(); None = the defaults

    def _read(self, chapter):
        """``(visible-text hash, has Glossarion markup)`` of a chapter file now (cached per file signature)."""
        sig = progress_signature(chapter.path)
        cached = self._hash_cache.get(chapter.path)
        if cached and cached[0] == sig:
            return cached[1], cached[2]
        try:
            with open(chapter.path, 'r', encoding='utf-8') as handle:
                html = handle.read()
            value, injected = core.visible_text_hash(html), core.has_injections(html)
        except OSError:
            value, injected = '', False
        self._hash_cache[chapter.path] = (sig, value, injected)
        return value, injected

    def current_hash(self, chapter):
        """Visible-text hash of a chapter file now (cached per file signature)."""
        return self._read(chapter)[0]

    def has_markup(self, chapter):
        """Whether the chapter file still holds Glossarion's figures / classes / book wrapper."""
        return self._read(chapter)[1]


def open_progress(output_dir, rules=None):
    """The book's images progress (an empty one when no file exists yet). ``rules``: the glossary's skip rules
    (:func:`glossary_skip_rules` of the user's settings; None = the defaults)."""
    path = core.progress_path(output_dir)
    rules = rules if rules is not None else glossary_skip_rules()
    return ImagesModel(output_dir, path, read_progress_file(path),
                       translated_chapters(output_dir, rules=rules, whole_book=True), rules=rules)


def follow_skip_range(model, config):
    """Give ``model`` the skip ranges and the Media mode ``config`` holds now (a view kept open while a setting
    changed); True when something changed, so the view redraws its rows."""
    config = config if isinstance(config, dict) else {}
    wanted = {
        'image_skip_range': core.skip_range(config),
        'gif_skip_range': core.skip_range(config, core.GIF_SKIP_RANGE_KEY),
        'gif_range_set': core.skip_range_is_set(config, core.GIF_SKIP_RANGE_KEY),
        'media': core.normalize_media(config.get('interactive_images_media')),
    }
    rules = dict(model.rules if model.rules is not None else glossary_skip_rules())
    current = {'image_skip_range': tuple(rules.get('image_skip_range') or (1, 1)),
               'gif_skip_range': tuple(rules.get('gif_skip_range') or (1, 1)),
               'gif_range_set': bool(rules.get('gif_range_set')),
               'media': core.normalize_media(rules.get('media'))}
    if current == wanted:
        return False
    rules.update(wanted)
    model.rules = rules
    return True


def reload_progress(model):
    model.data = read_progress_file(model.path)
    model.chapters = translated_chapters(model.output_dir, rules=model.rules, whole_book=True)
    return model.data


@dataclass
class ImagesRow:
    kind: str                  # 'chapter'
    key: str                   # output file name
    display: str
    status: str                # stored or derived status
    color: str
    icon: str
    chapter_index: Optional[int] = None
    filename: str = ''
    images: int = 0
    error: str = ''
    stale: bool = False
    stored_status: str = ''
    entry: Any = None
    media: str = ''            # 'image' | 'gif' | '' (skipped: nothing is planned)
    gifs: int = 0              # how many of ``images`` are GIFs (the rest are still images)


def entry_status(model, chapter, entry=None):
    """``(status, stale)`` of one chapter: the stored status, ``stale`` when the chapter's text changed since
    it was built, ``not_built`` without an entry."""
    entry = entry if entry is not None else (model.data.get('chapters') or {}).get(chapter.key)
    if not isinstance(entry, dict):
        return 'not_built', False
    status = str(entry.get('status') or 'pending')
    if status in ('completed', 'css_only', 'partial', 'qa_failed') and entry.get('source_hash'):
        if model.current_hash(chapter) != entry.get('source_hash'):
            return 'stale', True
        # rewritten with the same text (a retranslation that came out identical): the insertions are gone
        built = any(isinstance(image, dict) and image.get('status') == 'completed'
                    for image in entry.get('images') or ()) or bool(entry.get('classes'))
        if built and not model.has_markup(chapter):
            return 'stale', True
    return status, False


def chapter_media(model):
    """``{chapter key: 'image' | 'gif' | ''}`` for the listed chapters (:func:`chapter_listed`, book order): what the
    Media mode and the two skip ranges of ``model.rules`` give each one; '' = left out by a skip range.
    :func:`interactive_images_core.plan_media` (one function for the runner, both views and the tests), seeded
    with the book's folder name so every run, resume, retry and view picks the same chapters."""
    rules = model.rules or {}
    listed = [chapter.key for chapter in model.chapters if chapter_listed(chapter)]
    return core.plan_media(listed, rules.get('media'), rules.get('image_skip_range') or (1, 1),
                           rules.get('gif_skip_range') or (1, 1), bool(rules.get('gif_range_set')), model.output_dir)


def skip_range_left_out(model):
    """The listed chapters (book order) a skip range leaves out under the Media mode: those :func:`chapter_media`
    gives nothing. Empty without a skip range (Images and GIFs with both ranges blank; Mixed with a blank image
    range)."""
    return {key for key, media in chapter_media(model).items() if not media}


def entry_media(entry):
    """``('image' | 'gif' | '', gif count)`` of what a chapter entry built: a completed record with
    ``media: 'gif'`` is a GIF, any other completed record an image."""
    if not isinstance(entry, dict):
        return '', 0
    done = [image for image in entry.get('images') or () if isinstance(image, dict) and image.get('status') == 'completed']
    gifs = sum(1 for image in done if image.get('media') == 'gif')
    if gifs:
        return 'gif', gifs
    return ('image' if done else ''), 0


def media_text(media, count):
    """``'2 GIFs'`` / ``'1 image'`` / ``'no images'`` for the row text; ``media`` '' reads as images."""
    noun = 'GIF' if media == 'gif' else 'image'
    return f"{count} {noun}{'s' if count != 1 else ''}" if count else f"no {noun}s"


def row_display(chapter, status, images, skip='', media=''):
    count = media_text(media, images)
    if media:
        count = f"{MEDIA_ICONS[media]} {count}"
    label = SKIP_LABELS.get(skip, STATUS_LABELS['skipped']) if skip else STATUS_LABELS.get(status, status)
    icon = SKIP_ICONS.get(skip, STATUS_ICONS['skipped']) if skip else STATUS_ICONS.get(status, '⬜')
    return f"{icon} [{chapter.position:03d}] Ch.{chapter.number:>4} │ {chapter.key} │ {count} │ {label}"


def image_rows(model, chapters=None):
    """One row per listed chapter (:func:`chapter_listed`) and per skipped one (:func:`chapter_skip`, a
    "Skipped" row with its reason, like the Glossary tab), in book order; a listed chapter without an images
    entry is a "Not built" row. A chapter the skip range leaves out (:func:`skip_range_left_out`) with nothing
    built is a "Skip Range (Skipped)" row: never pending, failed or not built. A chapter whose translation is not
    done yet (:func:`awaiting_translation`) is a "Waiting for translation" row."""
    rows = []
    entries = model.data.get('chapters') or {}
    if chapters is None:
        chapters = book_rows_chapters(model)
    planned = chapter_media(model)
    for index, chapter in enumerate(chapters):
        entry = entries.get(chapter.key)
        skip = chapter_skip(chapter)
        if skip:
            status, stale = 'skipped', False
        elif awaiting_translation(chapter):
            status, stale = 'waiting', False
        else:
            status, stale = entry_status(model, chapter, entry)
        if not skip and chapter.key in planned and not planned[chapter.key] and status in SKIP_RANGE_REPLACES:
            skip, status, stale = SKIP_RANGE_REASON, 'skipped', False
        images = gifs = 0
        error = SKIP_LABELS.get(skip, '') if skip else ''
        built_media = ''
        if isinstance(entry, dict):
            images = sum(1 for image in entry.get('images') or () if image.get('status') == 'completed')
            built_media, gifs = entry_media(entry)
            error = error or str(entry.get('error') or '')
        # what the row is: what it built, else what the Media mode and ranges plan for it (a skipped row: nothing)
        # (a chapter waiting for its translation: nothing planned yet)
        media = '' if skip or (status == 'waiting' and not built_media) else (
            built_media or planned.get(chapter.key, '') or 'image')
        rows.append(ImagesRow('chapter', chapter.key, row_display(chapter, status, images, skip, media), status,
                              STATUS_COLORS.get(status, 'white'),
                              SKIP_ICONS.get(skip, STATUS_ICONS['skipped']) if skip else STATUS_ICONS.get(status, '⬜'),
                              index, chapter.key, images, error, stale,
                              str(entry.get('status') or '') if isinstance(entry, dict) else '', entry,
                              media, gifs))
    return rows


def image_stats(model, rows=None):
    """``{group: count}`` for :data:`STATUS_GROUPS` plus ``total``, ``images`` and ``gifs``. ``total`` counts the
    chapters that can be built; skipped rows are only in ``skipped``. ``images`` counts every picture built (stills
    and GIFs, so ``built`` and the tab count stay as they were), ``gifs`` the GIFs among them
    (``still_images`` = the difference); ``gif_chapters`` / ``image_chapters`` count the rows of each type that are
    not skipped."""
    rows = rows if rows is not None else image_rows(model)
    stats = {group: 0 for group in STATUS_GROUPS}
    for row in rows:
        for group, statuses in STATUS_GROUPS.items():
            if row.status in statuses:
                stats[group] += 1
    stats['total'] = len(rows) - stats['skipped']   # the whole book: waiting chapters count, skipped ones do not
    stats['images'] = sum(row.images for row in rows)
    stats['gifs'] = sum(row.gifs for row in rows)
    stats['still_images'] = stats['images'] - stats['gifs']
    live = [row for row in rows if row.status != 'skipped']
    stats['gif_chapters'] = sum(1 for row in live if row.media == 'gif')
    stats['image_chapters'] = sum(1 for row in live if row.media == 'image')
    return stats


def needs_build(row):
    """A chapter "Build pending" works on. A stored skip is final, except one the Skip chapters with no glossary
    rule (or Auto, with nothing to draw) wrote: its reason can stop being true, so a run asks again. A chapter
    waiting for its translation is never built."""
    if row.status in DONE_STATUSES or row.status == 'waiting':
        return False
    if row.status == 'skipped':
        return bool(row.stored_status == 'skipped' and row.error in core.RECHECK_SKIP_REASONS)
    return True


def skip_range_keys(model, rows=None):
    """The chapters shown as "Skip Range (Skipped)": the runner leaves them out like the views do."""
    rows = rows if rows is not None else image_rows(model)
    label = SKIP_LABELS[SKIP_RANGE_REASON]
    return [row.key for row in rows if row.status == 'skipped' and row.error == label]


def pending_keys(model):
    """Chapters "Build pending" works on: not built, stale, failed, partial, rejected, pending."""
    return [row.key for row in image_rows(model) if needs_build(row)]


def tab_count_text(stats):
    """The Progress Manager tab label count: ``built/total`` over the listed chapters (and ``k stale``).
    Built is the "Built" chip: completed and styles-only; stale, partial, failed and rejected are not."""
    text = f"{stats.get('built', 0)}/{stats.get('total', 0)}"
    if stats.get('stale'):
        text += f", {stats['stale']} stale"
    return text


# ---------------------------------------------------------------------------------------------
# Entry writes (the runner)
# ---------------------------------------------------------------------------------------------

def now_iso():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def set_entry(path, key, entry):
    def apply(data):
        data.setdefault('chapters', {})[key] = entry
    mutate(path, apply)


def set_status(path, key, status, error=''):
    def apply(data):
        entry = data.setdefault('chapters', {}).setdefault(key, {})
        entry['status'] = status
        entry['error'] = error
    mutate(path, apply)


def set_failed_with_clips(path, key, error, clip_records):
    """Mark a chapter failed (like :func:`set_status`) and keep the records of its paid clips (``video`` set, no GIF)
    in the entry's ``images``, after the earlier records of other files, so Export videos and the gallery still list
    the clips. An earlier record of the same clip is replaced."""
    clip_records = [dict(record) for record in clip_records or () if isinstance(record, dict) and record.get('video')]

    def apply(data):
        entry = data.setdefault('chapters', {}).setdefault(key, {})
        entry['status'] = 'failed'
        entry['error'] = error
        if clip_records:
            names = {os.path.basename(str(record['video'])) for record in clip_records}
            earlier = [record for record in entry.get('images') or () if isinstance(record, dict)
                       and os.path.basename(str(record.get('video') or '')) not in names]
            entry['images'] = earlier + clip_records
    mutate(path, apply)


# ---------------------------------------------------------------------------------------------
# TTS narration (Enable TTS): a per-chapter record kept under the progress file's own ``tts`` key, with the
# Audio output mode's status vocabulary (tts_status: no_tts / in_progress / tts_completed / failed; tts_file,
# tts_at, tts_error), so an image rebuild that replaces a chapter entry never loses it
# ---------------------------------------------------------------------------------------------

TTS_STATUS_LABELS = {'tts_completed': 'TTS done', 'failed': 'TTS failed', 'in_progress': 'TTS in progress',
                     'no_tts': 'No text', 'pending': STATUS_LABELS['not_built'], 'skipped': 'Skipped',
                     'waiting': STATUS_LABELS['waiting']}
TTS_STATUS_ICONS = {'tts_completed': '\u2705', 'failed': '\u274c', 'in_progress': '\U0001f504', 'no_tts': '\u2b1c',
                    'pending': STATUS_ICONS['not_built'], 'skipped': '\u23ed\ufe0f', 'waiting': STATUS_ICONS['waiting']}


def set_tts(path, key, record):
    """Store a chapter's TTS record (``tts_status`` / ``tts_file`` / ``tts_at`` / ``tts_error``)."""
    def apply(data):
        data.setdefault('tts', {})[key] = dict(record)
    mutate(path, apply)


def clear_tts_in_progress(path, key):
    """Drop a chapter's TTS record when it is still ``in_progress`` (a stopped narration: pending again)."""
    def apply(data):
        records = data.get('tts')
        record = records.get(key) if isinstance(records, dict) else None
        if isinstance(record, dict) and record.get('tts_status') == 'in_progress':
            records.pop(key, None)
    mutate(path, apply)


def tts_records(model):
    records = model.data.get('tts') if isinstance(getattr(model, 'data', None), dict) else None
    return records if isinstance(records, dict) else {}


@dataclass
class TtsRow:
    key: str
    display: str
    status: str                # pending / tts_completed / failed / in_progress / no_tts / skipped
    icon: str
    chapter_index: Optional[int] = None
    file: str = ''
    error: str = ''
    record: Any = None


def tts_rows(model, chapters=None):
    """One row per translated chapter: done / failed / pending, or skipped (a chapter glossary extraction
    skips, and a chapter without text, ``no_tts``), or waiting (its translation is not done yet: the whole book is
    listed, like the Images list)."""
    records = tts_records(model)
    if chapters is None:
        chapters = book_rows_chapters(model)
    rows = []
    for index, chapter in enumerate(chapters):
        record = records.get(chapter.key) if isinstance(records.get(chapter.key), dict) else None
        skip = chapter_skip(chapter)
        if skip:
            status = 'skipped'
        elif awaiting_translation(chapter):
            status = 'waiting'
        elif record:
            status = str(record.get('tts_status') or 'pending')
            if status == 'no_tts':
                status = 'skipped'
        else:
            status = 'pending'
        file = str(record.get('tts_file') or '') if record else ''
        if status == 'tts_completed' and file and not os.path.isfile(os.path.join(core.interactive_dir(model.output_dir), file)):
            status = 'pending'   # the audio file is gone: it is made again
        label = TTS_STATUS_LABELS.get(status, status)
        rows.append(TtsRow(chapter.key, f"{chapter.key} - {label}", status, TTS_STATUS_ICONS.get(status, '\u2b1c'),
                           index, file, str(record.get('tts_error') or '') if record else (SKIP_LABELS.get(skip, '') if skip else ''),
                           record))
    return rows


def tts_targets(rows):
    """The TTS rows a Generate / Redo / Reset works on: not skipped and not waiting for their translation."""
    return [row for row in rows or () if row is not None and row.status not in ('skipped', 'waiting')]


def tts_stats(model, rows=None):
    rows = rows if rows is not None else tts_rows(model)
    stats = {'done': 0, 'failed': 0, 'pending': 0, 'skipped': 0, 'in_progress': 0, 'waiting': 0}
    for row in rows:
        if row.status == 'tts_completed':
            stats['done'] += 1
        elif row.status == 'waiting':
            stats['waiting'] += 1
        elif row.status == 'failed':
            stats['failed'] += 1
        elif row.status == 'skipped':
            stats['skipped'] += 1
        elif row.status == 'in_progress':
            stats['in_progress'] += 1
        else:
            stats['pending'] += 1
    stats['total'] = len(rows) - stats['skipped']
    return stats


def reset_tts(output_dir, targets):
    """"Reset TTS Selected": forget the chapters' TTS records, delete their narration files and remove the
    ``<audio>`` player from the chapter file (text-checked). Returns the number of chapters reset."""
    keys = _keys(targets)
    if not keys:
        return 0
    path = core.progress_path(output_dir)
    chapters = {chapter.key: chapter for chapter in translated_chapters(output_dir)}
    data = read_progress_file(path) if os.path.isfile(path) else {}
    records = data.get('tts') or {}
    changed = 0
    for key in keys:
        chapter = chapters.get(key)
        record = records.get(key) or {}
        names = set()
        if record.get('tts_file'):
            names.add(os.path.basename(str(record['tts_file'])))
        if chapter is not None:
            on_disk = core.chapter_audio_on_disk(output_dir, chapter.position)
            if on_disk:
                names.add(on_disk)
            try:
                with open(chapter.path, 'r', encoding='utf-8') as handle:
                    html = handle.read()
                if core.has_audio(html):
                    stripped = core._AUDIO_RE.sub('', html)
                    ok, _hint = core.check_text_unchanged(html, stripped)
                    if ok:
                        write_text_atomic(chapter.path, stripped)
            except OSError:
                pass
        for name in names:
            try:
                os.remove(os.path.join(core.audio_dir(output_dir), name))
            except OSError:
                pass
        changed += 1

    def apply(latest):
        for key in keys:
            (latest.get('tts') or {}).pop(key, None)
    if os.path.isfile(path):
        mutate(path, apply)
    return changed


def set_book_info(path, profile, stylesheet):
    def apply(data):
        data['profile'] = profile
        data['stylesheet'] = stylesheet
    mutate(path, apply)


# ---------------------------------------------------------------------------------------------
# Actions (Progress Manager tab / mobile Images tab)
# ---------------------------------------------------------------------------------------------

def _keys(targets):
    out = []
    for target in targets or ():
        key = target.key if isinstance(target, ImagesRow) else str(target)
        if key and key not in out:
            out.append(key)
    return out


def mark_for_rerun(path, targets):
    """Set the chapters to ``pending`` (Build pending rebuilds them). Returns the count."""
    keys = _keys(targets)

    def apply(data):
        chapters = data.setdefault('chapters', {})
        for key in keys:
            entry = chapters.setdefault(key, {})
            entry['status'] = 'pending'
            entry['error'] = ''
        return len(keys)
    return mutate(path, apply) if keys else 0


def strip_chapter_file(chapter_path):
    """Remove Glossarion's insertions from a chapter file (text-checked). Returns True when it changed."""
    try:
        with open(chapter_path, 'r', encoding='utf-8') as handle:
            html = handle.read()
    except OSError:
        return False
    if not core.has_injections(html):
        return False
    # the images go; the narration player stays (Reset TTS removes it)
    stripped = core.carry_audio(html, core.strip_injections(html))
    if stripped == html:
        return False
    ok, _hint = core.check_text_unchanged(html, stripped)
    if not ok:
        return False
    write_text_atomic(chapter_path, stripped)
    return True


def replace_file(temp, path):
    """``os.replace``, retried briefly while something reads ``path`` (Windows: a gallery reading its thumbnail)."""
    for attempt in range(10):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1 * (attempt + 1))


def write_text_atomic(path, text):
    """Atomic text write (temp file + :func:`replace_file`)."""
    import tempfile

    folder = os.path.dirname(path) or '.'
    fd, temp = tempfile.mkstemp(prefix='.glx-', suffix='.tmp', dir=folder)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as handle:
            handle.write(text)
        replace_file(temp, path)
        temp = None
    finally:
        if temp and os.path.exists(temp):
            try:
                os.remove(temp)
            except OSError:
                pass


def delete_entries(output_dir, targets, strip_html=True):
    """Delete chapters' images: the image files, the injected markup (text-checked) and the entries.
    Returns the number of chapters changed."""
    keys = _keys(targets)
    if not keys:
        return 0
    chapters = {chapter.key: chapter for chapter in translated_chapters(output_dir)}
    path = core.progress_path(output_dir)
    data = read_progress_file(path)
    changed = 0
    for key in keys:
        chapter = chapters.get(key)
        entry = (data.get('chapters') or {}).get(key) or {}
        files = [image.get('file') for image in entry.get('images') or () if image.get('file')]
        videos = [os.path.basename(str(image.get('video') or '')) for image in entry.get('images') or ()
                  if image.get('video')]
        if chapter is not None:
            files.extend(core.chapter_images_on_disk(output_dir, chapter.position))
            videos.extend(core.chapter_videos_on_disk(output_dir, chapter.position))
            if strip_html:
                strip_chapter_file(chapter.path)
        for name in set(files):
            try:
                os.remove(os.path.join(core.interactive_dir(output_dir), os.path.basename(name)))
            except OSError:
                pass
        for name in set(videos):   # the GIF mode's kept clips
            try:
                os.remove(os.path.join(core.videos_dir(output_dir), name))
            except OSError:
                pass
        changed += 1

    def apply(latest):
        for key in keys:
            (latest.get('chapters') or {}).pop(key, None)
    if os.path.isfile(path):
        mutate(path, apply)
    return changed


# ---------------------------------------------------------------------------------------------
# Gallery: the book's AI images, one card each (desktop dialog and mobile sheet share this model)
# ---------------------------------------------------------------------------------------------

@dataclass
class GalleryImage:
    id: str                    # '<chapter key>|<file>': unique within a book
    key: str                   # the chapter's output file name
    chapter_number: int        # the chapter's position in the book (image names; shown as "Ch. n")
    chapter_title: str
    index: int                 # 1-based position among the chapter's images
    file: str                  # file name inside Interactive_Images/
    path: str                  # full path
    characters: List[str] = field(default_factory=list)   # the characters present in the scene
    prompt: str = ''
    aspect_ratio: str = ''
    media: str = 'image'       # 'image' | 'gif'
    video: str = ''            # the kept clip's full path (GIF mode; '' = none on disk)
    kind: str = 'image'        # 'image' (a chapter picture) | 'sheet' (a character's picture: GALLERY_SHEETS_KEY)
    #                            | 'picture' (any other picture the viewer shows: :func:`viewer_picture`)
    label: str = ''            # a sheet's label (the name you gave it, else its outfit; "your image" ...)
    version: int = -1          # 'version' (a picture of one of a character's art versions): its index
    current: bool = False      # 'version': the character's current version
    picture_versions: int = 1  # a chapter picture: how many versions it has (Regenerate image keeps the old ones)
    picture_version: int = 0   # a chapter picture: the index of the version the chapter shows

    @property
    def picture_version_text(self):
        """``v2 / 3`` for a chapter picture with more than one version, else ''."""
        return picture_version_text(self.picture_version, self.picture_versions) if self.kind == 'image' else ''

    @property
    def caption(self):
        """``Ch. 12 · A, B`` (the card text); a character's picture: ``<character> (<sheet label>)``; another
        picture: its label (else its file name)."""
        if self.kind == 'sheet':
            return f"{self.character} ({self.label})"
        if self.kind == 'picture':
            return self.label or self.file
        if self.kind == 'version':
            return f"{self.character} v{self.version + 1}{' ✔' if self.current else ''} ({self.label})"
        names = ', '.join(self.characters)
        return f"Ch. {self.chapter_number}" + (f" · {names}" if names else "")

    @property
    def is_sheet(self):
        return self.kind == 'sheet'

    @property
    def is_chapter_picture(self):
        """A chapter picture (Go to chapter, Fix this image, Delete); False for a sheet or another picture."""
        return self.kind == 'image'

    @property
    def is_version(self):
        return self.kind == 'version'

    @property
    def character(self):
        """A sheet's (or a version picture's) character ('' for a chapter picture)."""
        return self.characters[0] if self.kind in ('sheet', 'version') and self.characters else ''


#: the gallery's Chapter filter item of the characters' pictures (reference sheets and your own images); its
#: ``key`` on those items
GALLERY_SHEETS_KEY = '__reference_sheets__'
GALLERY_SHEETS_LABEL = "Reference sheets"
GALLERY_SHEET_NO_CHAPTER = "A reference sheet has no chapter"
GALLERY_SHEET_NO_FIX = "Use Regenerate sheet on the card for reference sheets"


def gallery_reference_sheets(output_dir, refs=None):
    """The characters' pictures (each card's, in card order: :func:`core.character_pictures`) as gallery items
    (``kind`` 'sheet', ``key`` :data:`GALLERY_SHEETS_KEY`, ``file`` the picture's relative path, ``index`` its place
    on the card), characters sorted case-insensitively; a missing file is left out."""
    refs = refs if refs is not None else core.load_references(output_dir)
    folder = core.interactive_dir(output_dir)
    out = []
    for name in sorted((refs.get('characters') or {}), key=str.casefold):
        for index, (rel, _drawn) in enumerate(core.character_pictures(refs, name), 1):
            full = os.path.join(folder, rel)
            if not os.path.isfile(full):
                continue
            out.append(GalleryImage(f"{GALLERY_SHEETS_KEY}|{rel}", GALLERY_SHEETS_KEY, 0, '', index, rel, full,
                                    [name], kind='sheet', label=core.picture_display_label(refs, rel)))
    return out


def gallery_images(model):
    """The completed images of the book (their file exists), in chapter then image order."""
    entries = model.data.get('chapters') or {}
    folder = core.interactive_dir(model.output_dir)
    out = []
    for chapter in model.chapters:
        entry = entries.get(chapter.key)
        if not isinstance(entry, dict):
            continue
        for index, image in enumerate(entry.get('images') or (), 1):
            if not isinstance(image, dict) or image.get('status') != 'completed' or not image.get('file'):
                continue
            name = os.path.basename(str(image['file']))
            full = os.path.join(folder, name)
            if not os.path.isfile(full):
                continue
            names = image.get('scene') or image.get('characters') or []
            clip = os.path.join(core.videos_dir(model.output_dir), os.path.basename(str(image.get('video') or '')))
            versions = picture_versions(image)
            out.append(GalleryImage(f"{chapter.key}|{name}", chapter.key, chapter.position, chapter.title, index, name,
                                    full, [str(n) for n in names if n], str(image.get('prompt') or ''),
                                    str(image.get('aspect_ratio') or ''),
                                    'gif' if image.get('media') == 'gif' else 'image',
                                    clip if image.get('video') and os.path.isfile(clip) else '',
                                    picture_versions=max(1, len(versions)),
                                    picture_version=picture_version_index(image)))
    out.sort(key=lambda item: (item.chapter_number, item.key, item.index))
    return out


def generated_pictures(output_dir, refs=None):
    """Replace art › From generated images…: the pictures Interactive Images made for the book, as the Gallery lists
    them -- the chapter pictures, then the characters' drawn reference sheets (your own images are not generated, so
    they are left out) -- and only the still images a reference can be (PNG / JPEG / WebP: a GIF is left out)."""
    if not output_dir:
        return []
    refs = refs if refs is not None else core.load_references(output_dir)
    drawn = set(refs.get('generated') or ())
    items = gallery_images(open_progress(output_dir)) + [
        item for item in gallery_reference_sheets(output_dir, refs) if item.file in drawn]
    return [item for item in items if os.path.splitext(item.path)[1].lower() in core.IMAGE_EXTENSIONS]


def gallery_versions_key(name):
    """The gallery's Chapter filter item of ``name``'s art versions."""
    return f"{core.GALLERY_VERSIONS_PREFIX}{name}"


def gallery_versions_label(name):
    return f"{name}: art versions"


def gallery_art_versions(output_dir, name, refs=None):
    """**View versions**: every picture of every art version of ``name`` (:func:`core.art_versions`, oldest first,
    each version's pictures in card order) as gallery items (``kind`` 'version', ``key``
    :func:`gallery_versions_key`, ``version`` its index, ``current`` for the card's); a missing file is left out."""
    refs = refs if refs is not None else core.load_references(output_dir)
    key = core.lookup_name((refs.get('characters') or {}), name) or name
    out = []
    for version in core.art_versions(refs, key):
        state = version['state']
        drawn = set(state['generated'])
        listed = [p for p in state['order'] if p in state['pictures']]
        pictures = listed + [p for p in state['pictures'] if p not in drawn and p not in listed] + [
            p for p in state['pictures'] if p in drawn and p not in listed]
        for index, rel in enumerate(pictures, 1):
            full = core.version_picture_path(output_dir, key, rel)
            if not os.path.isfile(full):
                continue
            label = state['names'].get(rel) or (state['sheets'].get(rel) or {}).get('label') or (
                "reference sheet" if rel in drawn else "your image")
            out.append(GalleryImage(f"{gallery_versions_key(key)}|{version['index']}|{rel}", gallery_versions_key(key),
                                    0, version['label'], index, rel, full, [key], kind='version', label=label,
                                    version=version['index'], current=version['current']))
    return out


def viewer_picture(path, label=''):
    """A picture that is neither a chapter picture nor a character's (the Art style reference ...) as an item the
    picture viewer shows: no chapter, no sheet actions, just the picture (``kind`` 'picture')."""
    path = str(path or '')
    return GalleryImage(f"picture|{path}", '', 0, '', 1, os.path.basename(path), path, kind='picture',
                        label=str(label or ''))


def gallery_characters(items, glossary_names=()):
    """The names the character filter offers: the glossary's characters plus any name an image has, sorted
    case-insensitively, each once."""
    seen, names = set(), []
    for name in list(glossary_names or ()) + [n for item in items or () for n in item.characters]:
        name = ' '.join(str(name or '').split())
        folded = name.casefold()
        if name and folded not in seen:
            seen.add(folded)
            names.append(name)
    return sorted(names, key=str.casefold)


def gallery_chapters(items):
    """``[(chapter key, label)]`` of the chapters that have images (the chapter filter)."""
    seen, out = set(), []
    for item in items or ():
        if getattr(item, 'kind', 'image') in ('sheet', 'version'):
            continue
        if item.key not in seen:
            seen.add(item.key)
            title = f" {item.chapter_title}" if item.chapter_title else ''
            out.append((item.key, f"Ch. {item.chapter_number}{title}"))
    return out


def gallery_filter(items, character='', chapter_key=''):
    """The images with ``character`` in the scene (case-insensitive; '' = any) in chapter ``chapter_key``
    ('' = any chapter picture; :data:`GALLERY_SHEETS_KEY` = only the characters' pictures, which no other choice
    lists)."""
    wanted = ' '.join(str(character or '').split()).casefold()
    out = []
    versions = str(chapter_key or '').startswith(core.GALLERY_VERSIONS_PREFIX)
    for item in items or ():
        kind = getattr(item, 'kind', 'image')
        if versions or kind == 'version':   # a character's versions: only under its own Chapter item
            if not (versions and kind == 'version' and item.key == chapter_key):
                continue
            out.append(item)
            continue
        if (kind == 'sheet') != (chapter_key == GALLERY_SHEETS_KEY):
            continue
        if chapter_key and item.key != chapter_key:
            continue
        if wanted and wanted not in {' '.join(n.split()).casefold() for n in item.characters}:
            continue
        out.append(item)
    return out


def gallery_thumbnail(path, size=256):
    """JPEG bytes of an image scaled to fit ``size`` x ``size`` (the mobile gallery's cards; ``safe_image`` decodes
    it); None when the file cannot be read."""
    try:
        from io import BytesIO

        from safe_image import open_image

        with open_image(path) as image:
            picture = image.convert('RGB')
        picture.thumbnail((int(size), int(size)))
        buffer = BytesIO()
        picture.save(buffer, format='JPEG', quality=82)
        return buffer.getvalue()
    except Exception:
        return None


def gallery_delete_confirmation(count):
    """The gallery's Delete question (desktop dialog and mobile)."""
    return (f"Delete {count} image(s)?\n"
            "The image files are deleted and their figures are removed from the chapter files "
            "(the text stays as it is).")


@dataclass
class GalleryDeleteResult:
    deleted: int = 0
    chapters: int = 0
    skipped: list = field(default_factory=list)    # [(GalleryImage, reason)]


def delete_gallery_images(output_dir, items):
    """Delete single images: per chapter the figures are removed from the chapter file (text-checked: a chapter
    whose text would change is left as it is and its images are kept), then the image files, then the
    image records of the progress file (an entry left with no image and no class is removed, so the chapter
    shows as not built). Returns a :class:`GalleryDeleteResult`."""
    result = GalleryDeleteResult()
    by_chapter = {}
    for item in items or ():
        by_chapter.setdefault(item.key, []).append(item)
    if not by_chapter:
        return result
    chapters = {chapter.key: chapter for chapter in translated_chapters(output_dir)}
    folder = core.interactive_dir(output_dir)
    removed = {}                                      # chapter key -> set of file names
    for key, group in by_chapter.items():
        chapter = chapters.get(key)
        if chapter is not None:
            try:
                with open(chapter.path, 'r', encoding='utf-8') as handle:
                    original = handle.read()
            except OSError as exc:
                result.skipped.extend((item, f"chapter not readable: {exc}") for item in group)
                continue
            html = original
            for item in group:
                html = core.remove_figure(html, core.image_src(item.file))
            if html != original:
                ok, hint = core.check_text_unchanged(original, html)
                if not ok:
                    result.skipped.extend((item, f"the chapter text would change ({hint})") for item in group)
                    continue
                write_text_atomic(chapter.path, html)
        for item in group:
            try:
                os.remove(os.path.join(folder, os.path.basename(item.file)))
            except FileNotFoundError:
                pass
            except OSError as exc:
                result.skipped.append((item, f"could not delete the file: {exc}"))
                continue
            if item.video:   # a GIF's kept clip goes with it
                try:
                    os.remove(item.video)
                except OSError:
                    pass
            removed.setdefault(key, set()).add(item.file)
            result.deleted += 1
        if key in removed:
            result.chapters += 1
    path = core.progress_path(output_dir)
    if removed and os.path.isfile(path):
        version_files = []   # the deleted pictures' versions (Regenerate image) go with them

        def apply(data):
            entries = data.get('chapters') or {}
            for key, names in removed.items():
                entry = entries.get(key)
                if not isinstance(entry, dict):
                    continue
                kept = []
                for image in entry.get('images') or ():
                    if isinstance(image, dict) and os.path.basename(str(image.get('file') or '')) in names:
                        version_files.extend(version['file'] for version in picture_versions(image))
                    else:
                        kept.append(image)
                entry['images'] = kept
                if not entry['images'] and not entry.get('classes'):
                    entries.pop(key, None)
        mutate(path, apply)
        for rel in version_files:
            try:
                os.remove(_version_path(folder, rel))
            except OSError:
                pass
    return result


# ---------------------------------------------------------------------------------------------
# A chapter picture's versions (Gallery › Regenerate image keeps the old picture)
# ---------------------------------------------------------------------------------------------

#: the versions of the chapter pictures, inside Interactive_Images/ (not in the book: an EPUB takes only the
#: top-level pictures a chapter names)
PICTURE_VERSIONS_FOLDER = 'picture_versions'
FIRST_PICTURE_LABEL = "First picture"
REGENERATED_PICTURE_LABEL = "Regenerate image"


def picture_versions(record):
    """A chapter picture record's versions, oldest first: ``[{'file' (relative to Interactive_Images/), 'made',
    'made_time'}]``; [] = the picture was never regenerated (it is its only version). Every version, the current one
    too, has its own file in :data:`PICTURE_VERSIONS_FOLDER`; the chapter's picture is a copy of the current one."""
    out = []
    for version in (record or {}).get('versions') or ():
        if isinstance(version, dict) and str(version.get('file') or '').strip():
            out.append({'file': str(version['file']).replace('\\', '/'), 'made': str(version.get('made') or ''),
                        'made_time': str(version.get('made_time') or '')})
    return out


def picture_version_index(record):
    """The index of the version the chapter shows (0 when it has no versions)."""
    versions = picture_versions(record)
    try:
        index = int((record or {}).get('version') or 0)
    except (TypeError, ValueError):
        index = 0
    return min(max(0, index), max(0, len(versions) - 1))


def picture_version_text(index, count):
    """``v2 / 3`` (more than one version), else ''."""
    return f"v{index + 1} / {count}" if count > 1 else ''


def _version_path(folder, rel):
    """The full path of a version file (``rel`` stays inside the versions folder)."""
    return os.path.join(folder, PICTURE_VERSIONS_FOLDER, os.path.basename(str(rel).replace('\\', '/')))


def _copy_atomic(source, target):
    import shutil

    tmp = target + '.tmp'
    shutil.copyfile(source, tmp)
    replace_file(tmp, target)


def _picture_record(data, file):
    """The image record of ``data`` (a progress file) that names picture ``file``, or None."""
    folded = os.path.basename(str(file)).casefold()
    for entry in (data.get('chapters') or {}).values():
        if not isinstance(entry, dict):
            continue
        for record in entry.get('images') or ():
            if isinstance(record, dict) and os.path.basename(str(record.get('file') or '')).casefold() == folded:
                return record
    return None


def add_picture_version(output_dir, file, data, made=REGENERATED_PICTURE_LABEL, now=None):
    """Keep ``data`` (the new picture, already in ``file``'s own format) as the newest version of chapter picture
    ``file`` and show it: the first time the old picture is kept as ``v1`` ("First picture"); the new one is added at
    the end and copied over the chapter's picture. Nothing is deleted. Returns ``(index, count)``; ValueError when
    no chapter record names the picture."""
    folder = core.interactive_dir(output_dir)
    name = os.path.basename(str(file))
    current = os.path.join(folder, name)
    stem, ext = os.path.splitext(name)
    store = os.path.join(folder, PICTURE_VERSIONS_FOLDER)
    when = now or now_iso()

    def apply(progress):
        record = _picture_record(progress, name)
        if record is None:
            raise ValueError(f"no chapter names the picture {name}")
        os.makedirs(store, exist_ok=True)
        versions = picture_versions(record)
        if not versions and os.path.isfile(current):
            first = f"{stem}_v1{ext}"
            _copy_atomic(current, os.path.join(store, first))
            versions.append({'file': f"{PICTURE_VERSIONS_FOLDER}/{first}", 'made': FIRST_PICTURE_LABEL,
                             'made_time': str(record.get('built_at') or when)})
        number = len(versions) + 1
        while os.path.exists(os.path.join(store, f"{stem}_v{number}{ext}")):
            number += 1
        rel = f"{stem}_v{number}{ext}"
        target = os.path.join(store, rel)
        with open(target + '.tmp', 'wb') as handle:
            handle.write(data)
        replace_file(target + '.tmp', target)
        _copy_atomic(target, current)
        versions.append({'file': f"{PICTURE_VERSIONS_FOLDER}/{rel}", 'made': made, 'made_time': when})
        record['versions'] = versions
        record['version'] = len(versions) - 1
        return len(versions) - 1, len(versions)
    return mutate(core.progress_path(output_dir), apply)


def switch_picture_version(output_dir, file, index):
    """Show version ``index`` of chapter picture ``file``: its copy goes over the chapter's picture. Returns
    ``(index, count)``, or None when there is no such version (or its file is gone)."""
    folder = core.interactive_dir(output_dir)
    name = os.path.basename(str(file))

    def apply(progress):
        record = _picture_record(progress, name)
        versions = picture_versions(record)
        if not 0 <= int(index) < len(versions):
            return None
        source = _version_path(folder, versions[int(index)]['file'])
        if not os.path.isfile(source):
            return None
        _copy_atomic(source, os.path.join(folder, name))
        record['version'] = int(index)
        return int(index), len(versions)
    return mutate(core.progress_path(output_dir), apply)


def step_picture_version(output_dir, file, delta):
    """◀ Previous / Next ▶ of chapter picture ``file`` (:func:`switch_picture_version`)."""
    data = read_progress_file(core.progress_path(output_dir))
    record = _picture_record(data, file)
    if record is None:
        return None
    return switch_picture_version(output_dir, file, picture_version_index(record) + int(delta))


def sync_picture_version(output_dir, file):
    """After Fix this image replaced chapter picture ``file``: its current version's copy is the fixed picture too
    (switching away and back keeps the fix). No versions: nothing to do."""
    folder = core.interactive_dir(output_dir)
    name = os.path.basename(str(file))
    data = read_progress_file(core.progress_path(output_dir))
    record = _picture_record(data, name)
    versions = picture_versions(record)
    if not versions or not os.path.isfile(os.path.join(folder, name)):
        return False
    _copy_atomic(os.path.join(folder, name), _version_path(folder, versions[picture_version_index(record)]['file']))
    return True


#: Statuses "Retry failed" rebuilds.
RETRY_STATUSES = ('failed', 'partial', 'rejected', 'qa_failed')

#: Row actions of the Progress Manager tab (desktop context menu) and the mobile Images tab (row sheet /
#: selection bar), in menu order: id -> label.
ROW_ACTIONS = (
    ('build', "🖼 Build / Rebuild"),
    ('retry', "🔁 Retry failed"),
    ('mark', "❓ Mark for rebuild"),
    ('delete', "🗑 Delete images"),
    ('open_images', "🖼 Open image(s)"),
    ('open_chapter', "📄 Open chapter"),
    ('show_plan', "📋 Show plan"),
    ('open_folder', "📂 Open folder"),
)


def retry_rows(rows):
    return [row for row in rows or () if row is not None and row.status in RETRY_STATUSES]


def deletable_rows(rows):
    """Rows with something to delete (a stored entry)."""
    return [row for row in rows or () if row is not None and row.stored_status]


def action_targets(action, rows):
    """The rows an action works on (``retry``: the failed ones; ``delete``: those with an entry)."""
    if action == 'retry':
        return retry_rows(rows)
    if action == 'delete':
        return deletable_rows(rows)
    if action in ('build', 'mark'):
        return [row for row in rows or () if row is not None and row.status not in ('skipped', 'waiting')]
    return [row for row in rows or () if row is not None]


def action_reason(action, rows, *, running=False):
    """Why an action is unavailable for ``rows`` (None = available); the same rules on desktop and mobile."""
    targets = action_targets(action, rows)
    if action in ('build', 'retry', 'delete') and running:
        return "Interactive Images is running"
    if action == 'retry' and not targets:
        return "No failed, partial or rejected chapter selected"
    if action == 'delete' and not targets:
        return "Nothing built for the selected chapters"
    if action in ('build', 'mark') and not targets and any(row is not None for row in rows or ()):
        if all(row.status == 'waiting' for row in rows if row is not None):
            return "The selected chapters are not translated yet"
        if all(row.error == SKIP_LABELS[SKIP_RANGE_REASON] for row in rows if row is not None):
            return "The skip range leaves out the selected chapters"
        return "Glossary extraction skips the selected chapters"
    if action == 'open_chapter' and targets and all(row.status == 'waiting' for row in targets):
        return "The chapter is not translated yet"
    if action == 'open_images' and not any(row.images for row in targets):
        return "No images yet"
    if action not in ('open_folder',) and not targets:
        return "No chapter selected"
    return None


def action_label(action, rows):
    label = dict(ROW_ACTIONS)[action]
    if action in ('build', 'retry', 'delete'):
        label += f" ({len(action_targets(action, rows))})"
    return label


def delete_confirmation(count):
    """The Delete images question (desktop dialog and mobile)."""
    return (f"Delete the interactive images of {count} chapter(s)?\n"
            "The image files are deleted and the figures and classes Glossarion inserted are removed "
            "from the chapter files (the text stays as it is).")


def open_targets(output_dir, row):
    """``{'images': [paths], 'chapter': path, 'folder': path}`` for a row's Open actions."""
    folder = core.interactive_dir(output_dir)
    entry = row.entry if isinstance(row, ImagesRow) and isinstance(row.entry, dict) else {}
    images = []
    for image in entry.get('images') or ():
        name = image.get('file')
        if name and image.get('status') == 'completed':
            full = os.path.join(folder, name)
            if os.path.isfile(full):
                images.append(full)
    key = row.key if isinstance(row, ImagesRow) else str(row)
    videos = []
    for image in entry.get('images') or ():
        name = os.path.basename(str(image.get('video') or ''))
        if name:   # a clip whose GIF conversion failed is kept too: it can still be exported
            full = os.path.join(core.videos_dir(output_dir), name)
            if os.path.isfile(full):
                videos.append(full)
    return {'images': images, 'chapter': os.path.join(output_dir, key), 'folder': folder, 'videos': videos}


def videos_for_rows(output_dir, rows):
    """The kept video clips (full paths, row then record order) of ``rows``: what an "Export videos" action hands
    to the share / save helpers. [] when none exist (the action is then disabled)."""
    seen, out = set(), []
    for row in rows or ():
        for path in open_targets(output_dir, row)['videos']:
            if path not in seen:
                seen.add(path)
                out.append(path)
    return out


def plan_text(row):
    """A readable summary of a chapter's plan (Show plan)."""
    entry = row.entry if isinstance(row, ImagesRow) and isinstance(row.entry, dict) else {}
    if not entry:
        if isinstance(row, ImagesRow) and row.error == SKIP_LABELS[SKIP_RANGE_REASON]:
            return "The skip range leaves this chapter out: no plan and no images."
        return "No plan yet for this chapter."
    lines = [f"Status: {STATUS_LABELS.get(row.status, row.status)}"]
    for key in ('text_model', 'image_model', 'built_at'):
        if entry.get(key):
            lines.append(f"{key.replace('_', ' ').capitalize()}: {entry[key]}")
    if entry.get('error'):
        lines.append(f"Error: {entry['error']}")
    for index, image in enumerate(entry.get('images') or (), 1):
        lines.append('')
        lines.append(f"Image {index} after paragraph {image.get('after_paragraph')} ({image.get('status')})")
        if image.get('file'):
            lines.append(f"  File: {image['file']}")
        if image.get('characters'):
            lines.append(f"  Characters: {', '.join(image['characters'])}")
        if image.get('refs'):
            lines.append(f"  References: {', '.join(image['refs'])}")
        if image.get('quote'):
            lines.append(f"  Quote: {image['quote']}")
        lines.append(f"  Prompt: {image.get('prompt', '')}")
        if image.get('error'):
            lines.append(f"  Error: {image['error']}")
    classes = entry.get('classes') or ()
    if classes:
        lines.append('')
        lines.append("Classes: " + ', '.join(f"{c.get('class')} (paragraph {c.get('paragraph')})" for c in classes))
    return '\n'.join(lines)


__all__ = [
    'DONE_STATUSES', 'ImagesModel', 'ImagesRow', 'RETRY_STATUSES', 'ROW_ACTIONS', 'action_label', 'action_reason',
    'action_targets', 'delete_confirmation', 'deletable_rows', 'retry_rows', 'STAT_CHIPS', 'STATUS_COLORS', 'STATUS_GROUPS', 'STATUS_ICONS', 'STATUS_LABELS',
    'STORED_STATUSES', 'TranslatedChapter', 'book_signature', 'delete_entries', 'empty_progress', 'entry_status',
    'chapter_listed', 'find_progress', 'image_rows', 'image_stats', 'mark_for_rerun', 'mutate', 'needs_build', 'now_iso',
    'open_progress', 'open_targets', 'pending_keys', 'plan_text', 'progress_signature', 'read_progress_file',
    'reload_progress', 'set_book_info', 'set_entry', 'set_status', 'strip_chapter_file', 'tab_count_text',
    'translated_chapters', 'translation_completed', 'write_json_atomic', 'write_text_atomic',
    'book_spine', 'chapter_skip_reason', 'glossary_skip_rules', 'chapter_skip', 'SKIP_ICONS', 'SKIP_LABELS',
    'awaiting_translation', 'book_rows_chapters', 'book_source_epub', 'tts_targets',
    'SKIP_RANGE_REASON', 'skip_range_left_out', 'skip_range_keys', 'follow_skip_range', 'chapter_media',
    'entry_media', 'media_text', 'videos_for_rows', 'MEDIA_ICONS', 'MEDIA_NAMES',
    'GalleryDeleteResult', 'GalleryImage', 'delete_gallery_images', 'gallery_chapters', 'gallery_characters',
    'gallery_delete_confirmation', 'gallery_filter', 'gallery_images', 'gallery_thumbnail',
]
