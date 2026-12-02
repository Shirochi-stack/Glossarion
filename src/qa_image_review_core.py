"""AI image QA review: an optional extra step of the QA Scanner for the Interactive Images pictures (GUI-free;
desktop and Glossarion Mobile share it).

Per chapter with pictures, one request goes to the AI truncation checker's model and keys (the QA Scanner's
"AI Truncation Detector" API settings, its key pool, the QA scan keys or the main GUI key; no second set of key
settings). The request carries the chapter's pictures and what led to them: the scene prompt of the planner (the
chapter's record in ``Interactive_Images/interactive_images_progress.json``), the chapter paragraphs around each
picture, the glossary line and the profile of each character in it, and the character reference images
(``references.json``). The model replies in JSON, one verdict per picture. A picture that fails is marked
``qa_failed`` in the Interactive Images progress (the issues are the error text the Progress Manager tab and the
mobile Images tab show) and is redone ONCE per scan with ``interactive_images_runner.fix_image`` (the "Fix this
image" image-edit request) and a redo prompt that names the issues; no loop.

Every word sent to the model comes from the three editable prompts of the QA Scanner settings
(``ai_image_review_prompt``, ``ai_image_review_picture_prompt``, ``ai_image_redo_prompt``) and the book.
"""
import json
import os
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field

import interactive_images_core as core
import interactive_images_progress_core as ipc
import interactive_images_runner as runner
import prompt_defaults as pd

#: ``qa_scanner_settings`` keys
ENABLED_KEY = 'check_ai_image_review'
PROMPT_KEY = 'ai_image_review_prompt'
PICTURE_PROMPT_KEY = 'ai_image_review_picture_prompt'
REDO_KEY = 'ai_image_review_redo'
REDO_PROMPT_KEY = 'ai_image_redo_prompt'

#: key -> built-in default text (an empty saved text means the default: never an empty request)
PROMPT_DEFAULTS = {
    PROMPT_KEY: pd.DEFAULT_QA_IMAGE_REVIEW_PROMPT,
    PICTURE_PROMPT_KEY: pd.DEFAULT_QA_IMAGE_REVIEW_PICTURE_PROMPT,
    REDO_PROMPT_KEY: pd.DEFAULT_QA_IMAGE_REDO_PROMPT,
}
#: The AI truncation checker's request context: the key pool / QA scan keys are routed by it
CONTEXT = 'qa_truncation'
#: paragraphs before and after the picture's paragraph that go with it
CONTEXT_PARAGRAPHS = 2
#: the status a picture's chapter gets in the Interactive Images progress, and the record's ``qa`` states
STATUS = 'qa_failed'
PASSED, FAILED, FIXED, REDO_FAILED = 'passed', 'failed', 'fixed', 'redo_failed'
ERROR_LIMIT = 500

_CHAPTER_DROP = core.LINE_DROP_PLACEHOLDERS + ('reference_list',)


# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------

@dataclass
class ReviewSettings:
    enabled: bool = False
    prompt: str = pd.DEFAULT_QA_IMAGE_REVIEW_PROMPT
    picture_prompt: str = pd.DEFAULT_QA_IMAGE_REVIEW_PICTURE_PROMPT
    redo: bool = True
    redo_prompt: str = pd.DEFAULT_QA_IMAGE_REDO_PROMPT


def review_settings(qa_settings):
    """:class:`ReviewSettings` of a ``qa_scanner_settings`` dict."""
    qa = qa_settings if isinstance(qa_settings, dict) else {}

    def text(key):
        value = qa.get(key)
        return value if isinstance(value, str) and value.strip() else PROMPT_DEFAULTS[key]

    redo = qa.get(REDO_KEY, True)
    return ReviewSettings(enabled=bool(qa.get(ENABLED_KEY, False)), prompt=text(PROMPT_KEY),
                          picture_prompt=text(PICTURE_PROMPT_KEY), redo=True if redo is None else bool(redo),
                          redo_prompt=text(REDO_PROMPT_KEY))


# ---------------------------------------------------------------------------------------------
# The reply: one verdict per picture
# ---------------------------------------------------------------------------------------------

@dataclass
class Verdict:
    file: str
    passed: bool
    issues: list = field(default_factory=list)


_FENCE_RE = re.compile(r'```[A-Za-z0-9_-]*\s*\n?(.*?)```', re.S)
_LIST_KEYS = ('results', 'pictures', 'verdicts', 'images', 'reviews')
_TRUE = ('true', 'yes', 'pass', 'passed', 'ok', '1')
_FALSE = ('false', 'no', 'fail', 'failed', '0')


def _json_values(text):
    """Every JSON object / array found in ``text``: the code blocks first, then bare JSON anywhere in it."""
    text = str(text or '')
    decoder = json.JSONDecoder()
    found = []
    sources = [block for block in _FENCE_RE.findall(text)] + [text]
    for source in sources:
        index = 0
        while index < len(source):
            if source[index] in '{[':
                try:
                    value, end = decoder.raw_decode(source, index)
                except ValueError:
                    index += 1
                    continue
                found.append(value)
                index = end
            else:
                index += 1
        if found:
            break
    return found


def _items(value):
    """The verdict dicts inside a parsed JSON value (a list, an object that holds one, or one verdict)."""
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        for key in _LIST_KEYS:
            if isinstance(value.get(key), list):
                return [item for item in value[key] if isinstance(item, dict)]
        if any(name in value for name in ('file', 'filename', 'picture', 'image', 'passed')):
            return [value]
    return []


def _passed(item):
    value = item.get('passed', item.get('pass', item.get('ok')))
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
    return None


def _issue_texts(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, dict):
        value = [value.get('issue') or value.get('description') or value.get('problem') or json.dumps(value)]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_issue_texts(item) if isinstance(item, (dict, list, tuple)) else _issue_texts(str(item)))
        return out
    return [str(value)]


def parse_verdicts(text, files):
    """``{file: Verdict}`` for the pictures ``files`` (their file names, in the order the request listed them)
    the reply gives a verdict for. The reply is JSON in a code block or bare, an object with a list
    (``results``) or a list; a picture is named by its file name (any case, with or without a folder) or its
    number. A verdict without ``passed`` fails when it lists issues.
    Pictures the reply does not name are left out."""
    files = [str(name) for name in files or ()]
    by_name = {os.path.basename(name).casefold(): name for name in files}
    verdicts = {}
    for value in _json_values(text):
        for item in _items(value):
            raw = item.get('file') or item.get('filename') or item.get('picture') or item.get('image') or ''
            name = by_name.get(os.path.basename(str(raw).replace('\\', '/')).casefold())
            if name is None:
                number = item.get('n', item.get('number', item.get('index', raw)))
                try:
                    number = int(str(number).strip().rstrip('.'))
                except (TypeError, ValueError):
                    number = 0
                name = files[number - 1] if 1 <= number <= len(files) else None
            if name is None or name in verdicts:
                continue
            issues = _issue_texts(item.get('issues', item.get('problems', item.get('issue'))))
            passed = _passed(item)
            if passed is None:
                passed = not issues
            # no note is added to a failed verdict without issues: its issues go into the redo request
            verdicts[name] = Verdict(name, bool(passed), [] if passed else issues)
    return verdicts


# ---------------------------------------------------------------------------------------------
# The request: the pictures and what led to them
# ---------------------------------------------------------------------------------------------

@dataclass
class Picture:
    chapter_key: str
    record: dict
    path: str

    @property
    def file(self):
        return str(self.record.get('file') or '')

    @property
    def scene(self):
        return [str(name) for name in (self.record.get('scene') or self.record.get('characters') or ())]


@dataclass
class ChapterRequest:
    chapter_key: str
    pictures: list
    messages: list
    references: int = 0


def _mtime(path):
    try:
        return int(os.stat(path).st_mtime_ns)
    except OSError:
        return 0


def _checked(record, path):
    """A picture that passed an earlier review and has not changed since (same file time): not asked again."""
    qa = record.get('qa')
    return isinstance(qa, dict) and qa.get('status') == PASSED and qa.get('mtime') == _mtime(path)


def pending_pictures(output_dir, force=False):
    """``[(chapter key, [Picture])]`` of the book's drawn pictures in the Interactive Images progress that the
    review still has to look at (not: a picture that passed and is unchanged)."""
    data = ipc.read_progress_file(core.progress_path(output_dir))
    folder = core.interactive_dir(output_dir)
    chapters = []
    for key, entry in (data.get('chapters') or {}).items():
        if not isinstance(entry, dict):
            continue
        pictures = []
        for record in entry.get('images') or ():
            if not isinstance(record, dict) or record.get('status') != 'completed' or not record.get('file'):
                continue
            path = os.path.join(folder, os.path.basename(str(record['file'])))
            if os.path.isfile(path) and (force or not _checked(record, path)):
                pictures.append(Picture(str(key), record, path))
        if pictures:
            chapters.append((str(key), pictures))
    return chapters


def paragraphs_around(blocks, record, window=CONTEXT_PARAGRAPHS):
    """The chapter text around a picture: ``window`` paragraphs before its paragraph, that one, and ``window``
    after it (one per line)."""
    block = core.locate_block(blocks, record.get('after_paragraph'), record.get('quote'))
    if block is None:
        return ''
    return '\n'.join(item.text for item in blocks if block.n - window <= item.n <= block.n + window)


def _chapter_blocks(output_dir, chapter_key):
    path = os.path.join(output_dir, os.path.basename(chapter_key))
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            html = handle.read()
    except OSError:
        return chapter_key, []
    base = core.strip_injections(html)
    return core.chapter_title(base, chapter_key), core.number_blocks(base)


def build_request(output_dir, config, settings, chapter_key, pictures):
    """The review request of one chapter: the filled chapter prompt, the reference images, then the pictures
    (the same order as the picture texts). ``config``: the owner config (Interactive Images settings)."""
    ii = core.settings_from_config(config)
    title, blocks = _chapter_blocks(output_dir, chapter_key)
    glossary = core.find_book_glossary(output_dir)
    entries = core.load_glossary_entries(output_dir, glossary) if glossary else []
    refs = core.load_references(output_dir)
    folder = core.interactive_dir(output_dir)

    scene, seen = [], set()
    for picture in pictures:
        for name in picture.scene:
            if name.casefold() not in seen:
                seen.add(name.casefold())
                scene.append(name)
    prompts = ' '.join(str(p.record.get('prompt') or '') for p in pictures)

    limit = max(0, min(int(ii.max_references or 0), core.MAX_REFERENCES))
    picked, taken = [], set()
    for picture in pictures:
        for name, rel in runner._fix_references(output_dir, picture.record, limit):
            if rel not in taken and len(picked) < limit:
                taken.add(rel)
                picked.append((name, rel))

    texts = []
    for number, picture in enumerate(pictures, 1):
        texts.append(core.fill_placeholders(settings.picture_prompt, {
            'n': number, 'file': picture.file,
            'scene_prompt': str(picture.record.get('prompt') or ''),
            'characters': ', '.join(picture.scene),
            'context': paragraphs_around(blocks, picture.record),
        }, ('context', 'characters', 'scene_prompt')))
    text = core.fill_placeholders(settings.prompt, {
        'chapter_title': title,
        'pictures': '\n'.join(texts),
        'glossary_entries': core.relevant_glossary_entries_text(entries, scene, prompts, ii),
        'character_profiles': core.character_profiles_text(refs, scene, ii),
        'reference_list': core.reference_list_text(picked, ii.reference_line,
                                                   core.placeholder_text(ii, 'style_reference')),
    }, _CHAPTER_DROP)

    content = [{'type': 'text', 'text': text}]
    sent = 0
    for _name, rel in picked:
        full = os.path.join(folder, rel)
        if os.path.isfile(full):
            content.append({'type': 'image_url', 'image_url': {'url': runner._data_url(full)}})
            sent += 1
    for picture in pictures:
        content.append({'type': 'image_url', 'image_url': {'url': runner._data_url(picture.path)}})
    return ChapterRequest(chapter_key, list(pictures), runner._messages('', content), sent)


def redo_text(settings, picture, issues):
    """The "Fix this image" text for a failed picture: the redo prompt with its issues (``{reference_list}``
    stays for ``fix_image`` to fill)."""
    return core.fill_placeholders(settings.redo_prompt, {
        'issues': '; '.join(issues), 'scene_prompt': str(picture.record.get('prompt') or ''),
        'characters': ', '.join(picture.scene)})


# ---------------------------------------------------------------------------------------------
# The progress: QA failed / passed / fixed
# ---------------------------------------------------------------------------------------------

def qa_error_text(entry):
    """The chapter's error text: each picture that still fails and what is wrong with it."""
    parts = []
    for record in entry.get('images') or ():
        qa = record.get('qa') if isinstance(record, dict) else None
        if isinstance(qa, dict) and qa.get('status') in (FAILED, REDO_FAILED):
            parts.append(f"{record.get('file')}: {'; '.join(qa.get('issues') or ())}")
    return ' | '.join(parts)[:ERROR_LIMIT]


def _refresh_chapter(entry):
    """A chapter with a picture that still fails is ``qa_failed`` (its earlier status is kept to come back to);
    when none fails any more it has that status again."""
    error = qa_error_text(entry)
    if error:
        if entry.get('status') != STATUS:
            entry['qa_previous_status'] = str(entry.get('status') or 'completed')
        entry['status'] = STATUS
        entry['error'] = error
    elif entry.get('status') == STATUS:
        entry['status'] = entry.pop('qa_previous_status', None) or 'completed'
        entry['error'] = ''


def record_results(output_dir, results):
    """Write the verdicts into the progress: ``results`` = ``[(Picture, qa dict)]`` (``status``, ``issues``,
    ``mtime`` are added), and refresh each chapter's status."""
    path = core.progress_path(output_dir)
    now = ipc.now_iso()

    def apply(data):
        chapters = data.setdefault('chapters', {})
        touched = set()
        for picture, qa in results:
            entry = chapters.get(picture.chapter_key)
            if not isinstance(entry, dict):
                continue
            for record in entry.get('images') or ():
                if isinstance(record, dict) and os.path.basename(str(record.get('file') or '')) == picture.file:
                    record['qa'] = dict(qa, at=now, mtime=_mtime(picture.path))
                    touched.add(picture.chapter_key)
        for key in touched:
            _refresh_chapter(chapters[key])

    ipc.mutate(path, apply)


# ---------------------------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------------------------

class CallbackStop:
    """The ``stop_event`` of ``fix_image`` over a ``should_stop()`` callable."""

    def __init__(self, should_stop=None):
        self._should_stop = should_stop
        self._event = threading.Event()

    def is_set(self):
        return self._event.is_set() or bool(self._should_stop is not None and self._should_stop())

    def set(self):
        self._event.set()


@dataclass
class ReviewResult:
    checked: int = 0
    passed: int = 0
    failed: int = 0
    redone: int = 0
    redo_failed: int = 0
    unanswered: int = 0
    errors: int = 0
    stopped: bool = False
    chapters: int = 0


def _no_env(**_kwargs):
    @contextmanager
    def nothing():
        yield
    return nothing()


def _send_params(qa_settings, config):
    """``(temperature, max_tokens)`` of the AI truncation checker's settings (-1 = the global ones)."""
    qa = qa_settings or {}
    try:
        temperature = float(qa.get('ai_truncation_temperature', 0.0))
    except (TypeError, ValueError):
        temperature = 0.0
    if temperature < 0:
        try:
            temperature = float(config.get('translation_temperature', 0.3))
        except (TypeError, ValueError):
            temperature = 0.3
    try:
        tokens = int(qa.get('ai_truncation_max_tokens', 2000))
    except (TypeError, ValueError):
        tokens = 2000
    if tokens < 0:
        try:
            tokens = int(config.get('max_output_tokens', 8192))
        except (TypeError, ValueError):
            tokens = 8192
    return temperature, max(tokens, 1000) if tokens else 2000


def review_book(output_dir, config, qa_settings, client, *, log=None, stop=None, fix_client_factory=None,
                request_env=None, force=False):
    """Review the book's Interactive Images pictures; redo each failed one once. Never raises for a failed
    request (it is logged and the chapter is left as it was). ``client``: the AI truncation checker's client;
    ``stop``: an object with ``is_set()``; ``request_env(**)``: a context manager the requests run in (the
    scanner's thinking / delay overrides); ``fix_client_factory``: ``fix_image``'s ``client_factory``.
    Returns a :class:`ReviewResult`."""
    log = log or print
    stop = stop or CallbackStop()
    settings = review_settings(qa_settings)
    request_env = request_env or _no_env
    result = ReviewResult()
    chapters = pending_pictures(output_dir, force=force)
    if not chapters:
        log("   ℹ️ AI image review: no pictures to review in this folder")
        return result
    temperature, max_tokens = _send_params(qa_settings, config)
    send_config = dict(config or {}, temperature=temperature)
    for key, pictures in chapters:
        if stop.is_set():
            result.stopped = True
            break
        result.chapters += 1
        try:
            request = build_request(output_dir, config, settings, key, pictures)
            log(f"   🖼 AI image review: {key} ({len(pictures)} picture(s), {request.references} reference image(s))")
            with request_env():
                reply = runner._send(client, request.messages, send_config, CONTEXT, max_tokens=max_tokens,
                                     stop_event=stop)
        except Exception as exc:
            if stop.is_set():
                result.stopped = True
                break
            result.errors += 1
            log(f"   ⚠️ AI image review of {key} failed: {exc}")
            continue
        verdicts = parse_verdicts(reply, [picture.file for picture in pictures])
        recorded = []
        failed = []
        for picture in pictures:
            verdict = verdicts.get(picture.file)
            if verdict is None:
                result.unanswered += 1
                log(f"   ⚠️ AI image review: no verdict for {picture.file}")
                continue
            result.checked += 1
            if verdict.passed:
                result.passed += 1
                recorded.append((picture, {'status': PASSED, 'issues': []}))
            else:
                result.failed += 1
                failed.append((picture, verdict.issues))
                recorded.append((picture, {'status': FAILED, 'issues': verdict.issues}))
                log(f"   ❌ {picture.file}: QA failed — {'; '.join(verdict.issues)}")
        if recorded:
            record_results(output_dir, recorded)
        if not failed or not settings.redo:
            continue
        outcomes = []
        for picture, issues in failed:
            if stop.is_set():
                result.stopped = True
                break
            fixed = runner.fix_image(config, output_dir, picture.file, redo_text(settings, picture, issues),
                                     stop_event=stop, log=log, client_factory=fix_client_factory)
            if getattr(fixed, 'stopped', False):
                # stopped: the picture is unchanged and keeps its QA failed verdict (not a failed redo)
                result.stopped = True
                break
            if fixed.ok:
                result.redone += 1
                outcomes.append((picture, {'status': FIXED, 'issues': issues}))
                log(f"   ✅ {picture.file}: redone")
            else:
                result.redo_failed += 1
                note = fixed.error or 'the redo was stopped'
                outcomes.append((picture, {'status': REDO_FAILED, 'issues': issues + [f"redo failed: {note}"]}))
        if outcomes:
            record_results(output_dir, outcomes)
        if result.stopped:
            break
    return result


# ---------------------------------------------------------------------------------------------
# The QA scan step: the AI truncation checker's client and keys
# ---------------------------------------------------------------------------------------------

def build_scan_client(qa_settings, folder_path, log, force_stopped=None, config_path=None):
    """``(client, config)``: the client the AI truncation checker would use (its dedicated key / model /
    endpoint, else the live main GUI key and model; its key pool or the QA scan keys when on) and the live
    config it was built from. The same settings and priority as the scanner's AI Truncation Detection."""
    import json as _json
    from extract_glossary_from_epub import create_client_with_multi_key_support
    from unified_api_client import UnifiedClient

    qa = qa_settings
    config = qa.get('_live_config', {})
    if not config and config_path and os.path.exists(config_path):
        try:
            from api_key_encryption import decrypt_config
            with open(config_path, 'r', encoding='utf-8') as handle:
                config = decrypt_config(_json.load(handle))
        except Exception:
            config = {}
    config = dict(config or {})
    dedicated_key = str(qa.get('ai_truncation_api_key', '') or '').strip()
    dedicated_model = str(qa.get('ai_truncation_model', '') or '').strip()
    dedicated_url = str(qa.get('ai_truncation_endpoint_url', '') or '').strip()

    pool_enabled = bool(config.get('use_ai_truncation_detection_keys', False))
    pool_keys = config.get('ai_truncation_detection_keys', [])
    if not isinstance(pool_keys, list):
        pool_keys = []
    from instance_plan import scope_keys
    scoped = scope_keys(pool_keys)
    if scoped is not pool_keys:
        pool_keys = scoped
        pool_enabled = pool_enabled and any(
            isinstance(key, dict) and key.get('enabled', True) and key.get('model') for key in pool_keys)
    usable = [key for key in pool_keys if isinstance(key, dict) and key.get('enabled', True) and key.get('model')]
    if pool_enabled:
        if not usable:
            raise RuntimeError("AI truncation detection key pool is enabled but has no usable enabled keys; "
                               "refusing to use the main GUI key")
        log(f"   🔑 AI image review: the AI truncation detection key pool ({len(usable)} usable key(s)); "
            "main GUI key will not be used")

    api_key = (dedicated_key or qa.get('_live_api_key', '') or config.get('api_key', '')
               or os.getenv('API_KEY', os.getenv('GEMINI_API_KEY', '')))
    model = (dedicated_model or qa.get('_live_model', '') or config.get('model', '')
             or os.getenv('MODEL', 'gemini-2.0-flash'))
    if pool_enabled:
        api_key = usable[0].get('api_key') or 'dummy-key-for-dedicated-endpoint'
        model = usable[0].get('model') or model
    os.environ['USE_AI_TRUNCATION_DETECTION_KEYS'] = '1' if pool_enabled else '0'
    os.environ['AI_TRUNCATION_DETECTION_API_KEYS'] = _json.dumps(pool_keys)
    if config.get('use_qa_scan_keys', False):
        os.environ['USE_QA_SCAN_KEYS'] = '1'
        qa_keys = config.get('qa_scan_keys', [])
        if qa_keys:
            os.environ['QA_SCAN_API_KEYS'] = _json.dumps(qa_keys)
            UnifiedClient.set_in_memory_qa_scan_keys(
                qa_keys, force_rotation=config.get('force_key_rotation', True),
                rotation_frequency=config.get('rotation_frequency', 1))
    else:
        os.environ['USE_QA_SCAN_KEYS'] = '0'
    client_config = dict(config)
    if dedicated_url:
        client_config['use_custom_openai_endpoint'] = True
        client_config['openai_base_url'] = dedicated_url
        log(f"   🔗 Using custom endpoint: {dedicated_url}")
    if pool_enabled:
        client_config['use_multi_api_keys'] = False
        client_config['multi_api_keys'] = []
    client = create_client_with_multi_key_support(api_key, model, folder_path, client_config)
    client.context = CONTEXT
    if force_stopped is not None:
        client._stop_callback = force_stopped
    return client, config


def run_scan_step(folder_path, qa_settings, log, should_stop=None, force_stopped=None, *, overrides_env=None,
                  config_path=None):
    """The QA scan's AI image review of the book in ``folder_path`` (a no-op when the setting is off or the book
    has no Interactive Images). Returns a :class:`ReviewResult` or None."""
    settings = review_settings(qa_settings)
    if not settings.enabled:
        return None
    if not os.path.isfile(core.progress_path(folder_path)):
        log("   ℹ️ AI image review: this folder has no Interactive Images; nothing to review")
        return None
    log("\n🖼 Running AI image review of the Interactive Images pictures...")
    try:
        client, config = build_scan_client(qa_settings, folder_path, log, force_stopped, config_path)
    except Exception as exc:
        log(f"   ⚠️ Could not create API client for AI image review: {exc}")
        return None
    stop = CallbackStop(should_stop)
    env = None
    if overrides_env is not None:
        def env():
            # the AI truncation checker's delay: its own range, or -1 = the global delay (left as it is)
            delay, delay_max = -1.0, None
            try:
                if float(qa_settings.get('ai_truncation_api_call_delay', -1.0)) >= 0:
                    from settings_rules import delay_range_for
                    delay, delay_max = delay_range_for(qa_settings, 'ai_truncation_api_call_delay',
                                                       default_max=None)
            except (TypeError, ValueError):
                pass
            return overrides_env(disable_thinking=qa_settings.get('ai_truncation_disable_thinking', False),
                                 delay_override=delay, delay_max_override=delay_max)
    result = review_book(folder_path, config, qa_settings, client, log=log, stop=stop, request_env=env)
    log(f"   {'⛔ AI image review stopped' if result.stopped else '✅ AI image review complete'}: "
        f"{result.checked} checked, {result.failed} QA failed, {result.redone} redone, "
        f"{result.redo_failed} redo failed")
    return result
