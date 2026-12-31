"""Interactive Images: the step itself (GUI-free; the desktop tab and the mobile job kind both call it).

``run_interactive_images(config, output_dir, keys=None, ...)`` works chapter by chapter on the
translated output of one book. It runs after translation as its own step: a chapter that fails or
is rejected leaves its file as it was; a chapter file is only rewritten when its visible text is
exactly the same as before. Rerunnable per chapter: a rerun first strips Glossarion's earlier
insertions, and images keep fixed names (``Glossarion_ch012_1.png``) so they are replaced.

Order per chapter (cheapest checks first): plan (text model) -> place the plan with placeholder
image sources -> text check -> generate the images (image model, with reference images) -> drop the
figures of failed images -> text check again -> atomic write -> progress entry.

GIF mode (the Media setting: GIFs, or Mixed on the chapters the GIF skip range picks): the plan, the placement and
the reference images (still drawn by the image model) are the same; the picture of a scene is a short clip from a
video model (the first reference image goes along where the route takes one), kept under ``Interactive_Images/videos``
and converted to the animated GIF that goes where the image would have gone.

The requests use ``unified_api_client.UnifiedClient`` like the custom image edit
(``local_inpainter``): the image request is forced into image output on its own client and uses the
Image Gen / Edit key pool (``context='image_generation'``) when that pool is on. Nothing is added to
any request beyond what the active profile's prompts and their placeholders expand to.
"""

import base64
import contextlib
import copy
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import interactive_css_presets as presets
import interactive_images_core as core
import interactive_images_media as iim
import interactive_images_progress_core as ipc

PLAN_CONTEXT = 'interactive_images_plan'
IMAGE_CONTEXT = 'image_generation'
#: GIF mode's video request: not the Image Gen / Edit pool's context (that pool is for stills), so it uses the
#: default pool like the Video output mode does
VIDEO_CONTEXT = 'interactive_images_video'
CSS_CONTEXT = 'interactive_images_css'

_PENDING_SRC = 'glx-pending-{k}'


@dataclass
class RunResult:
    processed: int = 0
    completed: int = 0
    failed: int = 0
    rejected: int = 0
    skipped: int = 0
    images: int = 0
    gifs: int = 0
    tts_done: int = 0
    tts_failed: int = 0
    stopped: bool = False
    no_image_model: str = ''
    changed_files: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class _Stop(Exception):
    pass


@dataclass
class ImageModelChoice:
    """The model that draws and why: ``source`` is ``'the Interactive Images image model'``, ``'the Image Gen / Edit
    pool'`` or ``'the text model'``; ``capability`` is ``image_capability`` of a text model used for pictures."""
    model: str = ''
    source: str = ''
    capability: str = ''

    @property
    def probe(self):
        """The first image request decides (the text model is of unknown capability)."""
        return self.source == 'the text model' and self.capability == 'unknown'


def resolve_image_model(config, settings, text_model):
    """1) the Interactive Images image model, 2) the Image Gen / Edit pool model, 3) the text model when it is not
    known to be text-only. ``model`` is '' when none can draw."""
    if settings.image_model:
        return ImageModelChoice(settings.image_model, 'the Interactive Images image model')
    pooled = image_pool_model(config)
    if pooled:
        return ImageModelChoice(pooled, 'the Image Gen / Edit pool')
    capability = core.image_capability(text_model)
    if capability == 'text_only':
        return ImageModelChoice('', 'the text model', capability)
    return ImageModelChoice(text_model, 'the text model', capability)


class _ImageProbe:
    """A text model of unknown capability draws the pictures: its first image request is the probe. Other image
    requests wait for the verdict; when no image comes back the run stops (no retries, no more planner requests)."""

    def __init__(self, model, stop_event, result, log):
        self.model = model
        self.stop_event = stop_event
        self.result = result
        self.log = log
        self.verdict = None
        self._lock = threading.Lock()

    def run(self, send):
        if self.verdict is None:
            with self._lock:
                if self.verdict is None:
                    try:
                        out = send()
                    except _Stop:
                        raise
                    except Exception as exc:
                        self.verdict = False
                        message = (f"the text model {self.model} was tried for pictures (it is not known to draw "
                                   f"them) and its first image request returned no image ({exc}). Set an Image "
                                   f"model (Interactive Images settings or the Image Gen / Edit pool), or set "
                                   f"images per chapter to 0.")
                        self.result.errors.append('no image model')
                        self.result.no_image_model = message
                        self.log(f"❌ Interactive Images: {message}")
                        self.stop_event.set()
                        raise _Stop() from None
                    self.verdict = True
                    self.log(f"ℹ️ Interactive Images: {self.model} returned a picture; it keeps drawing")
                    return out
        if self.verdict is False:
            raise _Stop()
        return send()


# ---------------------------------------------------------------------------------------------
# Batch mode (the translation's own settings: Batch Translation, batch size, threading delay, API call delay)
# ---------------------------------------------------------------------------------------------

#: The most chapters / requests in flight at once, whatever the batch size says.
MAX_BATCH_WORKERS = 16


@dataclass
class BatchSettings:
    """The translation's batch settings as this step reads them. ``enabled`` with ``size`` > 1 runs chapters (and a
    chapter's image requests) in parallel, at most ``workers`` requests in flight; otherwise the step is sequential
    exactly as before. The delay strings are the translation's env values (``SEND_INTERVAL_SECONDS`` and
    ``SEND_INTERVAL_MAX_SECONDS``, ``THREAD_SUBMISSION_DELAY_SECONDS``)."""
    enabled: bool = False
    size: int = 1
    send_interval: str = ''
    send_interval_max: str = ''
    thread_delay: str = ''

    @property
    def workers(self):
        if not self.enabled:
            return 1
        try:
            size = int(self.size)
        except (TypeError, ValueError):
            size = 1
        return max(1, min(size, MAX_BATCH_WORKERS))

    @property
    def parallel(self):
        return self.workers > 1

    def thread_delay_seconds(self):
        try:
            return max(0.0, float(self.thread_delay))
        except (TypeError, ValueError):
            return 0.0


def _truthy(value):
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


def sync_owner_model(owner):
    """Put the main window's model and API key fields, as they show now, into ``owner.config`` (what every
    Interactive Images job reads), as translation reads them. The config copy only changed on Save Config or a load,
    so a model picked after that ran on the old one (owner 2026-12-18: authgpt/gpt-6.3-astra picked, the job sent
    the stale ``authgpt``, which AuthGPT read as gpt-5.2). The key field is read on the GUI thread only."""
    config = getattr(owner, 'config', None)
    if not isinstance(config, dict):
        return
    model = getattr(owner, '_current_model_field_text', None)
    try:
        model = model() if callable(model) and _on_gui_thread() else getattr(owner, 'model_var', '')
    except Exception:
        model = getattr(owner, 'model_var', '')
    model = str(model or '').strip()
    if model:
        config['model'] = model
    entry = getattr(owner, 'api_key_entry', None)
    if entry is not None and _on_gui_thread():
        try:
            config['api_key'] = str(entry.text() or '').strip()
        except Exception:
            pass


def _on_gui_thread():
    try:
        from PySide6.QtCore import QCoreApplication, QThread
        app = QCoreApplication.instance()
        return app is not None and QThread.currentThread() == app.thread()
    except Exception:
        return False


def batch_settings_from_owner(owner):
    """The translation's batch settings of the app (desktop window or the mobile HeadlessOwner): the live
    ``batch_translation_var`` / ``batch_size_var`` / API call delay / threading delay fields, else the saved config."""
    config = getattr(owner, 'config', None)
    config = config if isinstance(config, dict) else {}
    # a real owner always has the var; without one (and no saved value) there is no batch setting to follow
    enabled = _truthy(getattr(owner, 'batch_translation_var', config.get('batch_translation', False)))
    raw_size = getattr(owner, 'batch_size_var', None)
    if raw_size in (None, ''):
        raw_size = config.get('batch_size')
    try:
        size = int(str(raw_size).strip())
    except (TypeError, ValueError):
        from settings_rules import default_batch_size
        size = default_batch_size(config.get('model'))
    try:
        from settings_rules import delay_env, delay_range_text, owner_delay_env
        if getattr(owner, 'delay_entry', None) is not None:
            interval, interval_max = owner_delay_env(owner, '2')
        else:
            interval, interval_max = delay_env(delay_range_text(config))
    except Exception:
        interval, interval_max = '2', ''
    widget = getattr(owner, 'thread_delay_entry', None)
    thread_delay = ''
    if widget is not None:
        try:
            thread_delay = str(widget.text()).strip()
        except Exception:
            thread_delay = ''
    if not thread_delay:
        thread_delay = str(config.get('thread_submission_delay', '0.0001')).strip()
    return BatchSettings(enabled=enabled, size=max(1, size), send_interval=str(interval),
                         send_interval_max=str(interval_max or ''), thread_delay=thread_delay or '0.0001')


@contextlib.contextmanager
def _batch_environment(batch):
    """The translation's env (``BATCH_TRANSLATION``, ``BATCH_SIZE``, the two delays) for a parallel run, put back after:
    ``UnifiedClient`` reads them (batch mode lets requests overlap and keeps one request's failure from cancelling its
    siblings; the API call delay staggers the request starts)."""
    values = {'BATCH_TRANSLATION': '1', 'BATCH_SIZE': str(batch.workers),
              'SEND_INTERVAL_SECONDS': batch.send_interval, 'SEND_INTERVAL_MAX_SECONDS': batch.send_interval_max,
              'THREAD_SUBMISSION_DELAY_SECONDS': batch.thread_delay}
    previous = {name: os.environ.get(name) for name in values}
    try:
        for name, value in values.items():
            if name in ('SEND_INTERVAL_SECONDS', 'THREAD_SUBMISSION_DELAY_SECONDS') and value == '':
                continue   # no value from the owner: whatever the process already has stays
            os.environ[name] = value
        yield
    finally:
        for name, old in previous.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old


class _Clients:
    """The step's clients. Sequential: one text client and one image client, made on first use, as before. Parallel:
    a client is checked out for one request at a time (the image aspect ratio and the forced-image flags live on the
    client, so two threads never share one); idle clients are reused, so at most ``workers`` exist per kind."""

    def __init__(self, factory, models, config, output_dir):
        self._factory = factory
        self._models = models
        self._config = config
        self._output_dir = output_dir
        self._idle = {'text': [], 'image': [], 'video': [], 'tts': []}
        self._made = {'text': 0, 'image': 0, 'video': 0, 'tts': 0}
        self._lock = threading.Lock()

    def model(self, kind):
        return self._models.get(kind, '')

    def warm(self, kind):
        """Make the first client of a kind now, so a client that cannot be made fails the chapter before any request
        (as it always has), not one image at a time."""
        with self._lock:
            if not self._made[kind]:
                self._idle[kind].append(self._factory(kind, self._models[kind], self._config, self._output_dir))
                self._made[kind] += 1

    @contextlib.contextmanager
    def checkout(self, kind):
        with self._lock:
            client = self._idle[kind].pop() if self._idle[kind] else None
        if client is None:
            client = self._factory(kind, self._models[kind], self._config, self._output_dir)
            with self._lock:
                self._made[kind] += 1
        try:
            yield client
        finally:
            with self._lock:
                self._idle[kind].append(client)


def split_batch(batch, image_workers=None):
    """``(sequential-or-parallel batch, batch for the env and the pacing)`` of a run. The first is ``batch`` when
    Batch Translation is on with a size above 1, else None (chapters and text requests one at a time). The second
    is the same, or, when only the parallel image requests setting asks for overlap, a batch of that many workers
    with the translation's delays: the env the clients read and the request spacing both need it."""
    parallel = batch if batch is not None and batch.parallel else None
    if image_workers and image_workers > 1:
        base = parallel if parallel is not None else (batch if batch is not None else BatchSettings())
        size = max(parallel.workers if parallel is not None else 1, image_workers)
        return parallel, BatchSettings(True, size, base.send_interval, base.send_interval_max, base.thread_delay)
    return parallel, parallel


class _Dispatcher:
    """Bounds and paces the requests of a parallel run: at most ``workers`` in flight, request starts at least the
    threading delay apart (the next-slot reservation ``UnifiedClient._apply_thread_submission_delay`` uses, shared by
    every client here). Sequential runs (``workers`` 1) pass straight through. Both waits end with ``_Stop``.

    ``image_workers`` (the Parallel image requests setting; None = Auto): image requests are bounded by that count on
    their own, whatever the batch size is (so with Batch Translation off, N > 1 still draws N pictures at once), and
    text requests (profile, planner, CSS) keep following ``batch``. Auto bounds image requests together with the
    text ones by ``batch.workers``, as before. ``pacing`` = the batch whose delay spaces request starts (default
    ``batch``)."""

    def __init__(self, batch, stop_event, image_workers=None, pacing=None):
        self.stop_event = stop_event
        self.workers = batch.workers if batch is not None else 1
        self.image_workers = image_workers if image_workers and image_workers > 0 else None
        #: the most image requests that can be in flight (what a pool of image requests needs to reach)
        self.image_limit = self.image_workers or self.workers
        pacing = pacing if pacing is not None else batch
        self.delay = pacing.thread_delay_seconds() if pacing is not None else 0.0
        limited = self.workers > 1 or self.image_limit > 1
        self._slots = threading.BoundedSemaphore(self.workers) if limited else None
        self._image_slots = (threading.BoundedSemaphore(self.image_workers)
                             if limited and self.image_workers else None)
        #: a video request is slow and costly: its own cap, never above the image cap and at most 3 at once
        self._video_slots = threading.BoundedSemaphore(max(1, min(self.image_limit, 3))) if limited else None
        self._lock = threading.Lock()
        self._next = 0.0

    @contextlib.contextmanager
    def request(self, kind='text'):
        slots = self._image_slots if kind == 'image' and self._image_slots is not None else self._slots
        if kind == 'video' and self._video_slots is not None:
            slots = self._video_slots
        if slots is None:
            yield
            return
        while not slots.acquire(timeout=0.1):
            _check_stop(self.stop_event)
        try:
            _check_stop(self.stop_event)
            self._space_start()
            yield
        finally:
            slots.release()

    def _space_start(self):
        if self.delay <= 0:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.delay
        while True:
            remaining = start - time.monotonic()
            if remaining <= 0:
                return
            _check_stop(self.stop_event)
            time.sleep(min(0.1, remaining))


# ---------------------------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------------------------

def _default_client_factory(kind, model, config, output_dir):
    from unified_api_client import UnifiedClient

    client = UnifiedClient(model=model, api_key=str(config.get('api_key', '') or ''), output_dir=output_dir)
    if kind == 'image':
        client._force_image_output_mode = True
        settings = core.settings_from_config(config)
        client._forced_image_output_resolution = settings.resolution
        # the aspect ratio is set per image (``_set_image_aspect``: the fixed ratio, or one picked by Auto)
        client._suppress_custom_image_edit_endpoint = True
    elif kind == 'tts':
        # Enable TTS: ``text_to_speech`` (no chat request); the Audio / TTS pool key decides the route and model
        pass
    elif kind == 'video':
        # GIF mode: a clip from a video model; its length and resolution are this client's own (shared with the
        # Video output mode's settings), never the process environment
        settings = core.settings_from_config(config)
        client._force_video_output_mode = True
        client._forced_video_duration = f"{settings.video_duration}s"
        client._forced_video_resolution = settings.video_resolution
        client._suppress_custom_image_edit_endpoint = True
    else:
        # a text request (planner, CSS): the main tab's Output mode (image / video) must not turn it into an
        # image request, which would also send it to the Image Gen / Edit key pool
        client._text_output_only = True
    return client


def _set_image_aspect(client, ratio):
    """The ratio the next image request asks for (the API parameter ``UnifiedClient`` reads as
    ``_forced_image_output_aspect_ratio``); '' = none, the model decides."""
    try:
        client._forced_image_output_aspect_ratio = ratio or None
    except Exception:
        pass


def configure_image_key_pool(config, log):
    """The Image Gen / Edit key pool from the config (``image_job``'s own setup). Art makes no
    audio: the Audio/TTS pool is set up only by the read-aloud paths (``configure_tts_key_pool``)."""
    try:
        from types import SimpleNamespace
        from image_job import ImageJobMixin

        shim = SimpleNamespace(config=config, append_log=log)
        ImageJobMixin._configure_image_key_pool(shim)
    except Exception as exc:
        log(f"⚠️ Interactive Images: could not set up the image key pool: {exc}")


def image_pool_model(config):
    """The model of the first Image Gen / Edit pool key when that pool is on (else '')."""
    if not config.get('use_inpainter_keys'):
        return ''
    for key in config.get('inpainter_keys') or ():
        if isinstance(key, dict) and key.get('model') and key.get('enabled', True):
            return str(key['model'])
    return ''


#: the aspect ratios the video routes take; the picture ratio setting maps to the nearest one
VIDEO_ASPECTS = (('16:9', 16 / 9.0), ('1:1', 1.0), ('9:16', 9 / 16.0))


def video_aspect(ratio):
    """The video route's aspect ratio for an image ratio (``'3:4'`` -> ``'9:16'``); '' = the route's default."""
    match = re.match(r'^\s*(\d+(?:\.\d+)?)\s*[:/x]\s*(\d+(?:\.\d+)?)\s*$', str(ratio or ''))
    if not match or float(match.group(2)) <= 0:
        return ''
    value = float(match.group(1)) / float(match.group(2))
    return min(VIDEO_ASPECTS, key=lambda item: abs(item[1] - value))[0]


def _set_video_aspect(client, ratio):
    try:
        client._forced_video_aspect_ratio = video_aspect(ratio) or None
    except Exception:
        pass


def _video_from_response(client, content, dest_dir, stem):
    """The path of the clip a request returned, moved into ``dest_dir`` as ``<stem>.<ext>`` (the client saves its own
    copy under the output folder / ``Generated_Media``: that copy is the one moved, so none is left behind).
    Reads the ``[GENERATED_VIDEO:path]`` marker, the client's thread-local path or bytes; raises when there is none."""
    import shutil

    text = str(content or '').strip()
    match = re.search(r'\[GENERATED_VIDEO:(.*?)\]', text)
    source = match.group(1).strip() if match else ''
    data = None
    try:
        tls = client._get_thread_local_client()
        path = getattr(tls, '_last_generated_video_path', None)
        raw = getattr(tls, '_last_generated_video_bytes', None)
        for name in ('_last_generated_video_path', '_last_generated_video_bytes'):
            try:
                setattr(tls, name, None)
            except Exception:
                pass
        if not source and path and os.path.isfile(str(path)):
            source = str(path)
        if not source and raw:
            data = bytes(raw)
    except Exception:
        pass
    os.makedirs(dest_dir, exist_ok=True)
    if source and os.path.isfile(source):
        ext = os.path.splitext(source)[1].lower()
        ext = ext if ext in iim.VIDEO_EXTENSIONS else '.mp4'
        target = os.path.join(dest_dir, stem + ext)
        shutil.move(source, target + '.tmp')
        os.replace(target + '.tmp', target)
        return target
    if data:
        target = os.path.join(dest_dir, stem + '.mp4')
        with open(target + '.tmp', 'wb') as handle:
            handle.write(data)
        os.replace(target + '.tmp', target)
        return target
    raise RuntimeError("the video model returned no video")


def _image_bytes_from_response(client, content):
    """``(bytes, ext)`` of the image a request returned (thread-local bytes / path, data URI or the
    ``[GENERATED_IMAGE:path]`` marker); raises when there is none.

    The client also saves its own copy of the reply (``image_generation_response_*.png`` in the book's
    output folder); the step keeps only its ``Glossarion_chNNN_k`` file, so that copy is removed."""
    text = str(content or '').strip()
    match = re.search(r'\[GENERATED_IMAGE:(.*?)\]', text)
    saved = {match.group(1).strip()} if match else set()
    found = None
    try:
        tls = client._get_thread_local_client()
        path = getattr(tls, '_last_generated_image_path', None)
        if path:
            saved.add(str(path))
            try:
                tls._last_generated_image_path = None
            except Exception:
                pass
        data = getattr(tls, '_last_generated_image_bytes', None)
        if data:
            try:
                tls._last_generated_image_bytes = None
            except Exception:
                pass
            found = bytes(data)
        elif path and os.path.isfile(path):
            with open(path, 'rb') as handle:
                found = handle.read()
    except Exception:
        pass
    if found is None and text.startswith('data:image/'):
        header, _, payload = text.partition(',')
        found = base64.b64decode(payload)
    if found is None and match and os.path.isfile(match.group(1).strip()):
        with open(match.group(1).strip(), 'rb') as handle:
            found = handle.read()
    if found is None:
        raise RuntimeError("the image model returned no image")
    ext = _sniff_ext(found)
    for path in saved:
        _remove(path)
    return found, ext


def _sniff_ext(data):
    head = bytes(data[:12])
    if head.startswith(b'\x89PNG'):
        return 'png'
    if head.startswith(b'\xff\xd8'):
        return 'jpg'
    if head[:4] == b'RIFF' and head[8:12] == b'WEBP':
        return 'webp'
    raise RuntimeError("the image model returned data that is not a PNG, JPEG or WebP image")


def _data_url(path):
    from safe_image import open_image
    from io import BytesIO

    with open_image(path) as image:
        if image.mode not in ('RGB', 'RGBA'):
            image = image.convert('RGBA')
        buffer = BytesIO()
        image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def _send(client, messages, config, context, max_tokens=None, stop_event=None):
    """One request. ``stop_event`` is bound as the client's request-local cancel check (the hook translation and
    glossary extraction use), so Stop also ends a request that is waiting or retrying inside the client."""
    temperature = config.get('temperature')
    if temperature is None or (isinstance(temperature, str) and not temperature.strip()):
        temperature = 0.3  # only a missing value falls back; an explicit 0 / 0.0 is sent as 0
    temperature = float(temperature)
    if max_tokens is None:
        max_tokens = int(config.get('max_output_tokens', config.get('max_tokens', 8192)) or 8192)
    tls, previous = None, None
    if stop_event is not None and hasattr(client, '_get_thread_local_client'):
        try:
            tls = client._get_thread_local_client()
            previous = (getattr(tls, 'local_cancel_check', None), getattr(tls, 'local_cancel_reason', None))
            tls.local_cancel_check = stop_event.is_set
            tls.local_cancel_reason = lambda: "Interactive Images stopped"
        except Exception:
            tls = None
    try:
        result = client.send(messages, temperature=temperature, max_tokens=max_tokens, context=context)
    finally:
        if tls is not None:
            try:
                tls.local_cancel_check, tls.local_cancel_reason = previous
            except Exception:
                pass
    if isinstance(result, tuple):
        return result[0]
    return result


def _messages(system_text, user_content):
    messages = []
    if str(system_text or '').strip():
        messages.append({'role': 'system', 'content': system_text})
    messages.append({'role': 'user', 'content': user_content})
    return messages


# ---------------------------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------------------------

def _token_counter(model):
    try:
        from direct_text_stream import count_tokens
        return lambda text: count_tokens(text, model)
    except Exception:
        return lambda text: max(1, len(str(text)) // 4)


def _planner_budget(config, settings):
    if settings.planner_max_input_tokens:
        return settings.planner_max_input_tokens
    for key in ('max_input_tokens', 'input_token_limit', 'token_limit'):
        try:
            value = int(config.get(key) or 0)
        except (TypeError, ValueError):
            value = 0
        if value > 0:
            return value
    return 0


def build_planner_prompts(settings, blocks, title, names, css_classes, *, budget=0, count_tokens=None,
                          per_chapter=None, priority=''):
    """``[(prompt, chunk_blocks, images_for_chunk)]``: the whole chapter when it fits ``budget`` tokens,
    else block-aligned chunks (global paragraph numbers, each with its share of the images).
    ``per_chapter``: this chapter's image count (Auto works it out per chapter); None = the setting.
    ``priority``: ``{priority_characters}`` (:func:`core.priority_characters_text`; '' removes its line)."""
    count_tokens = count_tokens or (lambda text: max(1, len(text) // 4))
    if per_chapter is None:
        per_chapter = settings.per_chapter
    values = {
        'images_per_chapter': per_chapter,
        'character_names': '\n'.join(names),
        'priority_characters': priority,
        'image_subjects': core.subjects_text(settings),
        'css_classes': '\n'.join(css_classes),
        'chapter_title': title,
    }
    drop = core.LINE_DROP_PLACEHOLDERS
    overhead = count_tokens(core.fill_placeholders(settings.planner_prompt, dict(values, paragraphs=''), drop))
    chunks = core.chunk_blocks(blocks, budget, count_tokens, overhead)
    out = []
    for chunk in chunks:
        share = per_chapter if len(chunks) == 1 else core.chunk_image_share(
            per_chapter, len(chunk), len(blocks))
        prompt = core.fill_placeholders(settings.planner_prompt, dict(
            values, images_per_chapter=share, paragraphs=core.format_paragraphs(chunk)), drop)
        out.append((prompt, chunk, share))
    return out


# ---------------------------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------
# Characters: the profile and the reference art of each selected glossary character
# ---------------------------------------------------------------------------------------------

PROFILE_CONTEXT = 'interactive_images_profile'
#: The reference sheet of a character is landscape: front, side and back views and a face close-up side by side
#: (an API parameter, not text).
REFERENCE_ASPECT = '3:2'


@dataclass
class ReferenceBuildResult:
    profiles: int = 0
    images: int = 0
    skipped: int = 0
    failed: int = 0
    stopped: bool = False
    no_image_model: str = ''
    errors: List[str] = field(default_factory=list)
    as_version: int = 0       # create_picture_sheets: sheets whose picture had left the card (kept as another version)


def _translated_chapter_texts(output_dir, rules):
    """The translated chapters' HTML in book order (what the profile passages are read from)."""
    model = ipc.open_progress(output_dir, rules)
    for chapter in model.chapters:
        if chapter.skip_reason or not ipc.translation_completed(chapter):
            continue
        try:
            with open(chapter.path, 'r', encoding='utf-8', errors='replace') as handle:
                yield handle.read()
        except OSError:
            continue


def _profile_image_parts(output_dir, refs, name, settings, log):
    """Image parts of the user's own pictures of ``name`` (up to the reference limit), in the form the chapter
    image request uses; unreadable files are skipped."""
    folder = core.interactive_dir(output_dir)
    parts = []
    for rel in core.character_images(refs, name)[0][:max(0, int(settings.max_references or 0))]:
        full = os.path.join(folder, rel)
        if not os.path.isfile(full):
            continue
        try:
            parts.append({'type': 'image_url', 'image_url': {'url': _data_url(full)}})
        except Exception as exc:
            log(f"⚠️ Interactive Images: could not read {rel}: {exc}")
    return parts


#: the ``steps`` item of **Add additional art**: only the planned reference sheets a character with drawn art has
#: not got yet (:func:`core.additional_sheets`), each from its parent sheet
ADDITIONAL_ART_STEP = core.ADDITIONAL_ART_STEP
#: the ``steps`` item of a card's **Regenerate sheet** (``sheets`` names the pictures): each named drawn sheet is
#: drawn again from its parent (the first sheet from the art style) and keeps its name and place
REGENERATE_SHEET_STEP = core.REGENERATE_SHEET_STEP
_ART_STEPS = ('art', ADDITIONAL_ART_STEP, REGENERATE_SHEET_STEP)


def _sheet_targets(refs, name, sheet_jobs):
    """``{drawn picture: the picture to draw it from now (None = its own parent)}`` of ``name`` in ``sheet_jobs``
    (``{character: {picture: parent picture or None}}``); pictures that are not ``name``'s drawn sheets are left
    out."""
    if not sheet_jobs:
        return {}
    key = name if name in sheet_jobs else core.lookup_name(sheet_jobs, name)
    wanted = sheet_jobs.get(key) if key is not None else None
    if not wanted:
        return {}
    if not isinstance(wanted, dict):
        wanted = dict.fromkeys(wanted)
    drawn = set(core.character_images(refs, name)[1])
    return {rel: parent for rel, parent in wanted.items() if rel in drawn}


def _reference_needs(refs, name, settings, steps, regenerate, implicit, sheet_jobs=None):
    """What the character step makes for ``name``: ``(profile, art, no_appearance)``; ``implicit``: no names were
    given (a run, Generate all missing); ``no_appearance``: its art is left out because the profile gives none."""
    user_images, drawn = core.character_images(refs, name)
    need_profile = 'profile' in steps and (regenerate or not core.profile_text(refs, name))
    # a character without art gets every reference sheet the profile plans (its outfits and accessories, up to
    # Reference sheets per character); one with any art (yours, or sheets Glossarion drew) gets none unless you
    # asked again: only Add additional art adds the sheets it has not got yet
    need_art = 'art' in steps and (regenerate or not (user_images or drawn))
    if implicit and core.is_not_visible(refs, name):
        need_profile = need_art = False   # "Not a visible thing": never asked again (a card's own button asks anyway)
    if ADDITIONAL_ART_STEP in steps and not regenerate and core.additional_sheets(refs, name, settings):
        need_art = True
    if REGENERATE_SHEET_STEP in steps and _sheet_targets(refs, name, sheet_jobs):
        need_art = True
    no_appearance = bool(need_art and not need_profile and implicit and settings.skip_unspecified_art
                         and core.appearance_unspecified(core.profile_text(refs, name)))
    return need_profile, need_art and not no_appearance, no_appearance


def missing_reference_count(config, output_dir, glossary_path=None):
    """How many characters a run makes a missing profile or reference picture for before its chapters (0 when **Make
    missing profiles and pictures when a run starts** is off): the number in **Build pending**'s question.
    ``glossary_path`` as in :func:`run_interactive_images`."""
    settings = core.settings_from_config(config)
    if not settings.reference_auto or not (settings.per_chapter > 0 or settings.per_chapter_auto):
        return 0
    glossary = core.find_book_glossary(output_dir) if glossary_path is None else (glossary_path or None)
    entries = core.load_glossary_entries(output_dir, glossary, config=config) if glossary else []
    refs = core.load_references(output_dir)
    return sum(any(_reference_needs(refs, name, settings, ('profile', 'art'), False, True)[:2])
               for name in core.selected_reference_characters(entries, settings, refs))


def _draws_first_sheet(refs, name, settings, steps, regenerate, sheet_jobs):
    """True when the art step of ``name`` draws a sheet from the art style picture (every other sheet is drawn from a
    sheet of the character)."""
    if REGENERATE_SHEET_STEP in steps and _sheet_targets(refs, name, sheet_jobs):
        found = (core.sheet_for_picture(refs, name, rel) for rel in _sheet_targets(refs, name, sheet_jobs))
        return any(item is not None and item[0]['parent'] is None for item in found)
    if ADDITIONAL_ART_STEP in steps and not regenerate:
        added = core.additional_sheets(refs, name, settings)
        return not added or any(sheet['parent'] is None for sheet in added)
    return True


def _build_references(config, settings, output_dir, names, regenerate, steps, entries, tracker, clients, dispatcher,
                      probe, stop_event, log, on_progress, result, batch, skip_rules, text_model, sheet_jobs=None,
                      refs=None, lock=None, expand=False, persist=True, styles=None):
    """The character step on shared clients (used by :func:`build_character_references` and by the run).

    For each name (None = the glossary characters the settings select): the profile when it has none (or
    ``regenerate``), then the reference image when it has no image at all (or ``regenerate``, which replaces only
    the pictures Glossarion drew). An edited profile and a character with images of its own are kept unless
    ``regenerate``. A failure is that character's: logged, counted, the next character goes on. ``_Stop`` ends the
    whole step.

    A glossary entry that is not a character (:func:`core.is_object_entry`: its entry type has no gender field) gets
    the object profile prompt and is drawn with the object reference sheet prompt, one sheet. Each stored profile
    carries its ``"type"`` (:func:`core.with_profile_type`): Character for a character entry (set here, the model is
    not asked); an object profile reply of type Other (or, from the earlier prompts, an "unspecified" appearance)
    marks the entry "Not a visible thing" (:data:`core.NOT_VISIBLE_KEY`, its comment
    kept under :data:`core.NOT_VISIBLE_COMMENTS_KEY`): no
    profile, no sheet, and a run that names no entries never asks again (a card's own button does). ``refs`` /
    ``lock``: the run's own references and the lock that guards them (Auto Expand Profiles makes entries while
    chapter pictures read them; None = load the book's own). ``expand``: Auto Expand Profiles' call: every entry
    gets its first sheet only. ``persist`` False: ``refs`` is a copy (one of several versions drawn at once,
    :func:`_build_versions`): nothing is saved and no version recorded; the caller files the result. ``styles``: the art
    style picture of each name (:func:`core.take_style_references`) when the caller has given out the turns."""
    if refs is None:
        refs = core.load_references(output_dir)
    lock = lock if lock is not None else threading.RLock()
    with lock:
        # profiles saved before the "type" field get theirs (Character / Object / Other)
        if core.migrate_profile_types(refs, entries, settings.entry_types or None):
            core.save_references(output_dir, refs)
    # Generate all missing and a run (no names given) draw no picture of a character whose profile gives no
    # appearance; a card's own button names its character and draws it anyway
    implicit = names is None
    if names is None:
        names = core.selected_reference_characters(entries, settings, refs)   # glossary ones, then hand-added
    else:
        names = [name for name in dict.fromkeys(core._norm_space(n) for n in names) if name]
    genders = core.character_genders(entries, tracker) if settings.include_gender else {}

    plan = []
    for name in names:
        with lock:
            need_profile, need_art, no_appearance = _reference_needs(refs, name, settings, steps, regenerate, implicit,
                                                                     sheet_jobs)
            if no_appearance:
                log(f"👤 Interactive Images: no reference image of {name}: the profile gives no appearance")
        if need_profile or need_art:
            plan.append((name, need_profile, need_art))
        else:
            with lock:
                result.skipped += 1
            _notify(on_progress, name, 'skip', None)
    if not plan:
        return result
    log(f"👤 Interactive Images: {len(plan)} character(s) to do "
        f"({sum(1 for p in plan if p[1])} profile(s), {sum(1 for p in plan if p[2])} reference image(s))")

    passages = {}
    if any(need_profile for _n, need_profile, _a in plan):
        spellings = {name: core.character_pattern(entries, name) or core.character_spellings(entries, name)
                     for name, need_profile, _a in plan if need_profile}
        rules = skip_rules if skip_rules is not None else ipc.glossary_skip_rules(config)
        budget = _planner_budget(config, settings)
        passages = core.find_passages(_translated_chapter_texts(output_dir, rules), spellings,
                                      settings.profile_max_passages, count_tokens=_token_counter(text_model),
                                      budget=budget // 2 if budget else 0, narrator=core.narrator_name(refs))

    def save():
        if persist:
            core.save_references(output_dir, refs)

    # the Art style reference picture of each character (None, or a missing own image: nothing is attached), settled
    # here: the expanded references take turns, and characters are drawn in parallel
    expanded = settings.style_reference == core.STYLE_REFERENCE_EXPANDED
    if styles is None:
        with lock:
            drawn_names = [name for name, _profile, art in plan
                           if art and _draws_first_sheet(refs, name, settings, steps, regenerate, sheet_jobs)]
            turn = refs.get(core.STYLE_TURN_KEY)
            styles = dict(zip(drawn_names, core.take_style_references(settings, output_dir, refs, len(drawn_names))))
            if refs.get(core.STYLE_TURN_KEY) != turn:
                save()
    if any(styles.values()) and not expanded:
        log(f"🎨 Interactive Images: art style reference {core.style_reference_label(settings.style_reference)} "
            f"is attached to the reference images")

    def do(item):
        name, need_profile, need_art = item
        _check_stop(stop_event)
        _notify(on_progress, name, 'start', None)
        entry_text = core.character_entry_text(entries, name, settings)
        done = False
        if need_profile:
            # the profile prompt's {glossary_entry} also carries the entry's earlier descriptions (Description tracker)
            profile_entry = core.profile_entry_text(entries, name, settings)
            try:
                if core.is_object_entry(entries, name, settings.entry_types or None):
                    # not a character: what the object looks like (a reply of "unspecified" = not a visible thing)
                    prompt = core.object_profile_request_text(settings, name, profile_entry, passages.get(name, []))
                else:
                    prompt = core.profile_request_text(
                        settings, name, profile_entry, core.gender_line_text(genders.get(name), settings),
                        passages.get(name, []),
                        core.narrator_line_text(settings, name) if core.is_narrator(refs, name) else '')
                # the user's own pictures of the character go with the same prompt (no added words); a model that
                # takes no images rejects the request and the profile is asked for again without them
                parts = _profile_image_parts(output_dir, refs, name, settings, log)

                def ask(content):
                    with dispatcher.request(), clients.checkout('text') as text_client:
                        return _send(text_client, _messages('', content), config, PROFILE_CONTEXT,
                                     stop_event=stop_event)

                if parts:
                    try:
                        reply = ask([{'type': 'text', 'text': prompt}] + parts)
                    except _Stop:
                        raise
                    except Exception as exc:
                        _check_stop(stop_event)
                        log(f"⚠️ Interactive Images: the text model did not take the pictures of {name} ({exc}); "
                            f"asking for the profile without them")
                        reply = ask(prompt)
                else:
                    reply = ask(prompt)
                is_object = core.is_object_entry(entries, name, settings.entry_types or None)
                # the profile's type: Character by the glossary type (the model is not asked), else the reply's
                # Object or Other
                kind, comment = core.parse_object_type_reply(reply) if is_object else (core.TYPE_CHARACTER, '')
                if kind == core.TYPE_OTHER:
                    # not something that can be seen (a surname, a title, a concept): no profile, no sheet, never
                    # asked again until the mark is cleared; its glossary line stays text
                    with lock:
                        core.set_not_visible(refs, name, True, comment)
                        save()
                        result.skipped += 1
                    log(f"👤 Interactive Images: {name} is not a visible thing: no profile and no reference image"
                        + (f" ({comment})" if comment else ""))
                    _notify(on_progress, name, 'skip', None)
                    return
                text = core.with_profile_type(core.normalize_profile_reply(reply), kind)
                if not text:
                    raise RuntimeError("the text model returned no profile")
                with lock:
                    core.set_profile(refs, core.lookup_name(refs.get('profiles', {}), name) or name, text, 'auto')
                    if is_object:
                        core.set_not_visible(refs, name, False)   # it was asked again and is a thing after all
                    save()
                    result.profiles += 1
                log(f"👤 Interactive Images: profile of {name} written ({len(passages.get(name, []))} passage(s))")
                done = True
            except _Stop:
                raise
            except Exception as exc:
                _check_stop(stop_event)   # a request Stop cancelled is the stop, not this character's failure
                with lock:
                    result.failed += 1
                    result.errors.append(f"{name}: profile: {exc}")
                log(f"⚠️ Interactive Images: profile of {name} failed: {exc}")
                _notify(on_progress, name, 'failed', None)
        if need_art and implicit and settings.skip_unspecified_art:
            with lock:
                unspecified = core.appearance_unspecified(core.profile_text(refs, name))
                if unspecified:
                    result.skipped += 1
            if unspecified:
                need_art = False
                log(f"👤 Interactive Images: no reference image of {name}: the profile gives no appearance")
                if not done:
                    _notify(on_progress, name, 'skip', None)
        if need_art:
            _check_stop(stop_event)
            drew, failed = _draw_sheets(name, entry_text)
            done = done or drew
            if failed:
                _notify(on_progress, name, 'failed', None)
        if done:
            _notify(on_progress, name, 'done', None)

    def _draw_sheets(name, entry_text):
        """The reference sheets of ``name`` (:func:`core.sheet_plan`): the first one from the art-style reference,
        then each sheet from the sheet it is drawn from, a level at a time; with batch mode (image requests in
        parallel) the sheets of one level are requested together. Returns (any drawn, any failed)."""
        targets = {}   # Regenerate sheet: sheet id -> the picture it replaces
        is_object = core.is_object_entry(entries, name, settings.entry_types or None)   # no gender field: object sheet
        with lock:
            profile = core.profile_text(refs, name)
            before = core.art_state(refs, name)   # the whole change is one art undo step
            had_art = core.has_sheets(refs, name)
            from_labels = []
            if REGENERATE_SHEET_STEP in steps and _sheet_targets(refs, name, sheet_jobs):
                sheets_plan = []
                order = {}
                for rel, parent_rel in _sheet_targets(refs, name, sheet_jobs).items():
                    found = core.sheet_for_picture(refs, name, rel)
                    if found is None:
                        continue
                    sheet, index = found
                    if parent_rel:   # Regenerate sheet from…: the chosen sheet becomes its parent (kept)
                        try:
                            core.set_sheet_parent(refs, name, rel, parent_rel)
                            from_labels.append(core.picture_display_label(refs, parent_rel))
                        except ValueError as exc:
                            log(f"⚠️ Interactive Images: {exc}; the sheet is drawn from its own parent")
                    targets[sheet['id']] = rel
                    sheets_plan.append(sheet)
                    order[sheet['id']] = index
                plan_all = core.sheet_plan(profile)
                have = {sheet_id: rel for sheet_id, rel in core.planned_drawn_sheets(refs, name, plan_all).items()
                        if sheet_id not in targets}
                for rel in core.character_images(refs, name)[1]:
                    sheet_id = core.picture_sheet_id(refs, name, rel)
                    if sheet_id is not None and sheet_id not in targets:
                        have.setdefault(sheet_id, rel)
                sheets = sheets_plan
                by_id = {sheet['id']: sheet for sheet in plan_all}
                by_id.update({sheet['id']: sheet for sheet in sheets_plan})
                label = core.ART_STEP_SHEET
            else:
                # an object has one sheet, and Auto Expand Profiles draws only a character's first one
                sheets = core.sheet_plan('' if is_object else profile,
                                         1 if (expand or is_object) else settings.reference_sheets)
                have = {} if regenerate else core.planned_drawn_sheets(refs, name, sheets)
                order = {sheet['id']: index for index, sheet in enumerate(sheets)}
                by_id = {sheet['id']: sheet for sheet in sheets}
                if ADDITIONAL_ART_STEP in steps and not regenerate and (
                        all(sheet['id'] in have for sheet in sheets)
                        or not core.planned_additions(refs, name, settings)):
                    sheets = core.extra_sheet(refs, name)   # every planned sheet is there: one more
                    order = {sheet['id']: sheet['order'] for sheet in sheets}
                    for rel in core.character_images(refs, name)[1]:
                        have.setdefault(core.picture_sheet_id(refs, name, rel), rel)
                label = (core.ART_STEP_ADDITIONAL if ADDITIONAL_ART_STEP in steps and not regenerate
                         else core.ART_STEP_REGENERATE if had_art else core.ART_STEP_GENERATE)
            for sheet in sheets:   # an additional sheet drawn from your own image (gone since: another picture)
                if str(sheet['parent'] or '').startswith(core.PICTURE_PARENT):
                    source, redrawn = sheet['parent'][len(core.PICTURE_PARENT):], targets.get(sheet['id'])
                    others = [rel for rel, _drawn in core.character_pictures(refs, name) if rel != redrawn]
                    if others:
                        have[sheet['parent']] = source if source in others else others[0]
            # the parents to draw from: the plan's, or the one you chose with Regenerate sheet from…
            parents = core.sheet_parents(refs, name)
            if from_labels:
                label = f"{core.ART_STEP_SHEET} from " + ', '.join(from_labels)
        if not sheets:
            return False, False
        files = dict(have)   # sheet id -> its picture (the ones on hand, then the ones drawn now)
        pending = [sheet for sheet in sheets if sheet['id'] not in have]
        pending_ids = {sheet['id'] for sheet in pending}
        outcome = {'drew': False, 'failed': False}
        folder = core.interactive_dir(output_dir)
        # the id of a drawn picture without a sheet entry
        first_id = '' if sheets[0]['id'].startswith(core.EXTRA_SHEET) else sheets[0]['id']

        def parent_of(sheet):
            """The sheet ``sheet`` is drawn from: the chosen one when it is on hand (or drawn now), else the plan's."""
            chosen = parents.get(sheet['id'], sheet['parent'])
            if sheet['parent'] is None:
                return None
            if chosen in files or chosen in pending_ids:
                return chosen
            return sheet['parent']

        def draw(sheet):
            _check_stop(stop_event)
            parent_id = parent_of(sheet)
            if parent_id is None:
                style_name, style_file = styles.get(name) or ('', None)
                # the user's own art goes with it, listed by {reference_list}: the book's art-style images (else
                # the Art style reference picture), then the other characters' images (never the pictures
                # Glossarion drew), up to the image model's limit
                with lock:
                    picked = core.own_art_references(
                        refs, name, core.effective_reference_count(clients.model('image'), settings.max_references),
                        style_file)
                if expanded and (None, style_file) in picked:
                    log(f"🎨 Interactive Images: art style reference of {name}: {style_name}")
            else:
                # only the sheet it is drawn from goes with it (named as you named it, else by its outfit)
                with lock:
                    parent_label = core.picture_name(refs, files[parent_id]) or (
                        by_id.get(parent_id) or core.sheet_info(refs, files[parent_id]) or {}).get('label') or ''
                picked = [(f"{name} ({parent_label})" if parent_label else name, files[parent_id])]
            prompt = core.reference_request_text(settings, name, entry_text, profile, picked, sheet, obj=is_object)
            content = [{'type': 'text', 'text': prompt}]
            for _other, rel in picked:
                full = os.path.join(folder, rel)
                if os.path.isfile(full):
                    content.append({'type': 'image_url', 'image_url': {'url': _data_url(full)}})
                else:
                    log(f"⚠️ Interactive Images: reference picture {full} of {name}'s request is missing; "
                        f"it is not attached")

            def request():
                with dispatcher.request('image'), clients.checkout('image') as image_client:
                    _set_image_aspect(image_client, REFERENCE_ASPECT)
                    reply = _send(image_client, _messages(settings.image_system_prompt, content), config,
                                  IMAGE_CONTEXT, stop_event=stop_event)
                    return _image_bytes_from_response(image_client, reply)

            shown = f"{name} ({sheet['label']})" if (len(sheets) > 1 or targets) and sheet['label'] else name
            try:
                data, ext = probe.run(request) if probe is not None else request()
                with lock:
                    _user, drawn = core.character_images(refs, name)
                    # the picture this sheet had before (a redraw replaces it)
                    old = [rel for rel in drawn if ((core.sheet_info(refs, rel) or {}).get('id') or first_id)
                           == sheet['id']]
                    if sheet['id'] in targets and targets[sheet['id']] not in old:
                        old.insert(0, targets[sheet['id']])
                    key = core.lookup_name(refs.setdefault('characters', {}), name) or name
                    rel = core.add_generated_image(output_dir, refs, key, data, ext)
                    core.record_sheet(refs, rel, sheet, order[sheet['id']], parent_id)
                    if old:   # the new picture takes the old one's place and name
                        core.replace_picture(refs, key, old[0], rel)
                    for other in old:   # kept in the art history (undo brings it back)
                        core.retire_picture(output_dir, refs, other, key)
                    files[sheet['id']] = rel
                    save()
                    result.images += 1
                    outcome['drew'] = True
                log(f"🎨 Interactive Images: reference image of {shown} saved as {rel}")
            except _Stop:
                raise
            except Exception as exc:
                _check_stop(stop_event)
                with lock:
                    result.failed += 1
                    result.errors.append(f"{name}: image: {exc}")
                    outcome['failed'] = True
                log(f"⚠️ Interactive Images: reference image of {shown} failed: {exc}")

        try:
            while pending:
                ready = [sheet for sheet in pending if parent_of(sheet) is None or parent_of(sheet) in files]
                if not ready:
                    log(f"⚠️ Interactive Images: {len(pending)} reference sheet(s) of {name} not drawn: the sheet "
                        f"they are drawn from failed")
                    break
                pending = [sheet for sheet in pending if sheet not in ready]
                if dispatcher.image_limit > 1 and len(ready) > 1:
                    with ThreadPoolExecutor(max_workers=min(len(ready), dispatcher.image_limit),
                                            thread_name_prefix='ii-sheet') as pool:
                        futures = [pool.submit(draw, sheet) for sheet in ready]
                        stopped = None
                        for future in futures:
                            try:
                                future.result()
                            except _Stop as stop:
                                stopped = stop
                        if stopped is not None:
                            raise stopped
                else:
                    for sheet in ready:
                        draw(sheet)
            if regenerate and first_id in files:
                # a redraw: the drawn pictures of sheets the profile no longer plans and the sheets made with Create
                # reference sheet go (kept for undo)
                with lock:
                    _user, drawn = core.character_images(refs, name)
                    kept = set(files.values())
                    stale = [rel for rel in drawn if rel not in kept] + core.created_sheets(refs, name)
                    for rel in stale:
                        core.retire_picture(output_dir, refs, rel, name)
                    if stale:
                        save()
        finally:
            with lock:   # what was drawn (also when stopped) is a new version of the character's art
                if persist and core.push_art_step(output_dir, refs, name, label, before):
                    save()
        return outcome['drew'], outcome['failed']

    try:
        # a character does a text request then an image request: the pool must reach whichever cap is larger
        pool_size = min(len(plan), max(dispatcher.workers, dispatcher.image_limit))
        if pool_size > 1:
            with ThreadPoolExecutor(max_workers=pool_size, thread_name_prefix='ii-char') as pool:
                for future in [pool.submit(do, item) for item in plan]:
                    future.result()
        else:
            for item in plan:
                do(item)
    except _Stop:
        result.stopped = True
        log("⏹ Interactive Images: the character step was stopped")
    return result


def _build_versions(config, settings, output_dir, names, count, entries, tracker, clients, dispatcher, probe,
                    stop_event, log, on_progress, result, batch, skip_rules, text_model):
    """Regenerate art ▾ with several versions: ``count`` new versions of each name's drawn art, every version its own
    whole set of sheets drawn as Regenerate art draws it, all at once (each version on its own copy of the
    references; the image requests run in parallel as Batch mode and the key pool allow). A finished version is filed
    at the end of the character's versions (:func:`core.add_art_version`); the current art stays until you pick
    one. Stop ends them all."""
    refs = core.load_references(output_dir)
    lock = threading.RLock()   # one lock: the copies' new file names never clash
    jobs = []
    # each version is a new drawing: the expanded references take turns over them too
    turn = refs.get(core.STYLE_TURN_KEY)
    styles = iter(core.take_style_references(settings, output_dir, refs, len(names) * count))
    if refs.get(core.STYLE_TURN_KEY) != turn:
        core.save_references(output_dir, refs)
    for name in names:
        for number in range(1, count + 1):
            jobs.append((name, number, next(styles)))
    log(f"🎨 Interactive Images: drawing {count} version(s) of the art of {', '.join(names)}")

    def one(job):
        name, number, style = job
        with lock:
            shadow = copy.deepcopy(refs)
            key = core.lookup_name(shadow.get('characters') or {}, name) or name
            # the copy starts with your own pictures only: nothing on the card is replaced or moved
            drawn = set(core.character_images(shadow, key)[1])
            shadow.setdefault('characters', {})[key] = [p for p in shadow['characters'].get(key, []) if p not in drawn]
            shadow.pop(core.ART_HISTORY_KEY, None)
        part = ReferenceBuildResult()
        _build_references(config, settings, output_dir, [name], True, ('art',), entries, tracker, clients, dispatcher,
                          probe, stop_event, log, on_progress, part, batch, skip_rules, text_model, refs=shadow,
                          lock=lock, persist=False, styles={name: style})
        index = None
        with lock:
            result.images += part.images
            result.failed += part.failed
            result.skipped += part.skipped
            result.errors.extend(part.errors)
            state = core.art_state(shadow, key)
            if set(state['generated']) - drawn:
                live = core.load_references(output_dir)   # (a card edit meanwhile is kept)
                refs.clear()
                refs.update(live)
                index = core.add_art_version(output_dir, refs, key, state,
                                             f"{core.ART_STEP_REGENERATE} ({number} of {count})")
                core.save_references(output_dir, refs)
        if index is not None:
            log(f"🎨 Interactive Images: version {index + 1} of {name}'s art saved")
        if part.stopped or stop_event.is_set():
            raise _Stop()

    try:
        # as many versions at once as the batch allows (Batch Translation off: one after another; on: up to Batch
        # Size, the rest wait), the same bound as a chapter's image requests; the dispatcher bounds and paces the
        # requests themselves and the batch env carries the API call delay
        if dispatcher.image_limit > 1 and len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=min(len(jobs), dispatcher.image_limit),
                                    thread_name_prefix='ii-version') as pool:
                stopped = None
                for future in [pool.submit(one, job) for job in jobs]:
                    try:
                        future.result()
                    except _Stop as stop:
                        stopped = stop
                if stopped is not None:
                    raise stopped
        else:
            for job in jobs:
                one(job)
    except _Stop:
        result.stopped = True
        log("⏹ Interactive Images: drawing the versions was stopped")
    return result


def build_character_references(config, output_dir, names=None, *, regenerate=False, steps=('profile', 'art'),
                               stop_event=None, log=None, on_progress: Optional[Callable] = None,
                               client_factory=None, glossary_path: Optional[str] = None,
                               batch: Optional[BatchSettings] = None, skip_rules: Optional[dict] = None,
                               sheets: Optional[dict] = None, versions: int = 1):
    """Write the profiles and draw the reference images of a book's characters (the Characters menu's buttons;
    a run does the same for the characters it is missing when ``interactive_images_reference_auto`` is on).

    ``names``: display names to do (None = the glossary characters the settings select: entry types, minimum
    letters, cap). ``steps``: ``'profile'`` (the text model writes the profile from the translated chapters'
    paragraphs that mention the character and its glossary entry) and / or ``'art'`` (the image model draws the
    reference image from the reference prompt) and / or ``'additional_art'`` (:data:`ADDITIONAL_ART_STEP`: the
    planned sheets a character with drawn art has not got yet, :func:`core.additional_sheets`; see
    :func:`build_additional_art`) and / or ``'sheet'`` (:data:`REGENERATE_SHEET_STEP`: redraw the drawn sheets
    ``sheets`` names, ``{character: {picture: parent picture or None}}``, see :func:`regenerate_sheet`). Every art
    change of a character is one step of its art undo / redo (``core.undo_art``); the pictures it replaced are kept
    in the art history folder. Without ``regenerate`` only what is missing is made: a character with a profile
    (edited or not) keeps it, a character with any reference image gets no new one ('art').
    ``regenerate`` rewrites the profile (an edited one too: you asked) and replaces the pictures Glossarion
    drew; your own images stay. ``versions`` above 1 with ``regenerate`` and 'art' (Regenerate art ▾): that many new
    versions of each named character's art, drawn at once and each kept as its own version (:func:`_build_versions`;
    the profile step, when asked too, runs first).

    ``glossary_path``: the glossary translation uses ('' = none; None = the plain lookup, see
    :func:`run_interactive_images`). ``on_progress(name, status)``: ``start`` / ``done`` / ``failed`` / ``skip``.
    Returns a :class:`ReferenceBuildResult`; never raises for a character's failure."""
    log = log or print
    stop_event = stop_event or threading.Event()
    client_factory = client_factory or _default_client_factory
    result = ReferenceBuildResult()
    settings = core.settings_from_config(config)
    steps = tuple(steps)
    text_model = settings.text_model or str(config.get('model') or '')
    if not text_model:
        log("❌ Interactive Images: no text model (set one, or the main translation model)")
        result.errors.append('no text model')
        return result
    image_model, probe = '', None
    if any(step in _ART_STEPS for step in steps):
        choice = resolve_image_model(config, settings, text_model)
        image_model = choice.model
        if not image_model:
            result.no_image_model = (f"no image-capable model found: no Interactive Images image model, no Image Gen / "
                                     f"Edit pool model, and the text model {text_model} is text-only")
            log(f"❌ Interactive Images: {result.no_image_model}")
            result.errors.append('no image model')
            steps = tuple(step for step in steps if step not in _ART_STEPS)
        else:
            configure_image_key_pool(config, log)
            if choice.probe:
                probe_result = RunResult()
                probe = _ImageProbe(image_model, stop_event, probe_result, log)
    if not steps:
        return result
    glossary = core.find_book_glossary(output_dir) if glossary_path is None else (glossary_path or None)
    entries = core.load_glossary_entries(output_dir, glossary, config=config) if glossary else []
    tracker = core.load_gender_tracker(output_dir, glossary) if settings.include_gender and glossary else {}
    batch, env_batch = split_batch(batch, settings.image_workers)
    clients = _Clients(client_factory, {'text': text_model, 'image': image_model}, config, output_dir)
    dispatcher = _Dispatcher(batch, stop_event, settings.image_workers, env_batch)
    try:
        with (_batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()):
            count = max(1, min(int(versions or 1), core.MAX_REGENERATE_VERSIONS))
            if count > 1 and regenerate and 'art' in steps and names:
                rest = tuple(step for step in steps if step != 'art')
                if rest:
                    _build_references(config, settings, output_dir, names, regenerate, rest, entries, tracker,
                                      clients, dispatcher, probe, stop_event, log, on_progress, result, batch,
                                      skip_rules, text_model, sheet_jobs=sheets)
                if not result.stopped:
                    _build_versions(config, settings, output_dir, [core._norm_space(n) for n in names if n], count,
                                    entries, tracker, clients, dispatcher, probe, stop_event, log, on_progress,
                                    result, batch, skip_rules, text_model)
            else:
                _build_references(config, settings, output_dir, names, regenerate, steps, entries, tracker, clients,
                                  dispatcher, probe, stop_event, log, on_progress, result, batch, skip_rules,
                                  text_model, sheet_jobs=sheets)
    except _Stop:
        result.stopped = True
    if probe is not None and probe_result.no_image_model:
        result.no_image_model = probe_result.no_image_model
    log(f"👤 Interactive Images characters done: {result.profiles} profile(s), {result.images} image(s), "
        f"{result.skipped} skipped, {result.failed} failed" + (" (stopped)" if result.stopped else ''))
    return result


def build_additional_art(config, output_dir, names, **kwargs):
    """**Add additional art** (a card button): draw only the planned reference sheets (:func:`core.sheet_plan`, up
    to Reference sheets per character) that the named characters with drawn art have not got yet
    (:func:`core.additional_sheets`), each from its parent sheet (the first sheet is never redrawn), in parallel
    with batch mode. ``kwargs``: :func:`build_character_references`' (``stop_event``, ``log``, ``on_progress``,
    ``batch``, ...). Returns its :class:`ReferenceBuildResult`."""
    return build_character_references(config, output_dir, names, regenerate=False, steps=(ADDITIONAL_ART_STEP,),
                                      **kwargs)


def regenerate_sheet(config, output_dir, name, rel, parent_rel=None, **kwargs):
    """**Regenerate sheet** (a card picture's menu, the viewer): draw the drawn sheet ``rel`` of ``name`` again from
    its parent (the first sheet from the art style, as Generate art draws it); the new picture keeps its name and its
    place. ``parent_rel`` (**Regenerate sheet from…**): another drawn sheet of ``name`` that becomes its parent first
    (kept for later redraws; never one that would make a cycle). One art undo step. ``kwargs``:
    :func:`build_character_references`'. Returns its :class:`ReferenceBuildResult`."""
    return build_character_references(config, output_dir, [name], regenerate=False, steps=(REGENERATE_SHEET_STEP,),
                                      sheets={name: {rel: parent_rel}}, **kwargs)


class _AutoExpander:
    """Auto Expand Profiles for one run: before a chapter picture is drawn, every scene character and every glossary
    entry of a selected type its scene prompt mentions with a character that has no picture yet first gets its profile
    (an object: the object profile) and its first reference sheet, made by the same code as Generate profile /
    Generate art (:func:`_build_references`), saved into the run's own ``refs`` like a picked character's. An object
    entry of a type that is not selected gets no sheet: the picture is shown a gallery picture of it (:meth:`gallery`).

    Pictures are drawn in parallel: the work of one entry is done once (:class:`core.EntryFlights`). The picture that
    asks first makes it; the others that need the same entry wait for that work and go on with its result. An entry
    whose sheet failed is not tried again: the pictures draw without it. A stop ends every wait."""

    def __init__(self, config, settings, output_dir, entries, tracker, refs, clients, dispatcher, probe, stop_event,
                 text_model, batch, skip_rules):
        self.config, self.settings, self.output_dir = config, settings, output_dir
        self.entries, self.tracker, self.refs = entries, tracker, refs
        self.clients, self.dispatcher, self.probe = clients, dispatcher, probe
        self.stop_event, self.text_model, self.batch, self.skip_rules = stop_event, text_model, batch, skip_rules
        self.lock = threading.RLock()   # guards ``refs`` (the chapter pictures read it while entries are made)
        self.flights = core.EntryFlights()

    def prepare(self, scene, scene_prompt, max_refs, log):
        """Make what the picture needs, wait for what another picture is making, and return the names the picture's
        references are chosen from (:func:`core.select_references`): ``scene`` and the mentioned entries."""
        with self.lock:
            attach, missing = core.auto_expand_plan(self.entries, self.refs, scene, scene_prompt, self.settings,
                                                    max_refs)
        if len(missing) > 1:
            with ThreadPoolExecutor(max_workers=len(missing), thread_name_prefix='ii-expand') as pool:
                futures = [pool.submit(self._ensure, name, is_object, log) for name, is_object in missing]
                stopped = None
                for future in futures:
                    try:
                        future.result()
                    except _Stop as stop:
                        stopped = stop
                if stopped is not None:
                    raise stopped
        else:
            for name, is_object in missing:
                self._ensure(name, is_object, log)
        return attach

    def gallery(self, scene, scene_prompt, attach, exclude, log, label=''):
        """``[(name, picture)]``: for each object the scene prompt mentions next to a character that gets no sheet of
        its own (its type is not selected) and has no picture of its own, the most recent earlier gallery picture
        whose scene prompt names it (:func:`core.gallery_picture`; ``exclude``: the picture being drawn). An object
        no gallery picture shows stays text only (its glossary line)."""
        with self.lock:
            names = core.gallery_object_names(self.entries, self.refs, scene, scene_prompt, self.settings, attach)
        found = []
        for name in names:
            rel = core.gallery_picture(self.output_dir, name, exclude)
            if rel:
                found.append((name, rel))
                log(f"🖼 Interactive Images: {label}{name} is shown by the gallery picture {rel}")
        return found

    def _ensure(self, name, is_object, log):
        _check_stop(self.stop_event)
        try:
            made, ran = self.flights.run(name, lambda: self._make(name, is_object, log),
                                         check_stop=lambda: _check_stop(self.stop_event))
        except _Stop:
            raise
        except Exception as exc:   # an unexpected failure is this entry's: the picture goes on without it
            _check_stop(self.stop_event)
            log(f"⚠️ Interactive Images: Auto Expand Profiles: {name} could not be made ({exc}); the picture goes on "
                f"without it")
            return False
        if not ran:
            with self.lock:
                unseen = core.is_not_visible(self.refs, name)
            log(f"⏳ Interactive Images: the picture waited for the profile and sheet of {name}, made by another "
                f"picture" + ("" if made else "; it is not a visible thing, the picture goes on without it" if unseen
                              else "; it failed, the picture goes on without it"))
        return made

    def _make(self, name, is_object, log):
        log(f"✨ Interactive Images: Auto Expand Profiles: {name} has no picture, making its "
            f"profile and reference sheet first")
        result = ReferenceBuildResult()
        _build_references(self.config, self.settings, self.output_dir, [name], False, ('profile', 'art'), self.entries,
                          self.tracker, self.clients, self.dispatcher, self.probe, self.stop_event, log, None, result,
                          self.batch, self.skip_rules, self.text_model, refs=self.refs, lock=self.lock, expand=True)
        _check_stop(self.stop_event)   # a stop ends the step quietly: end this picture's work too
        with self.lock:
            made = not core.lacks_reference_picture(self.refs, name)
            unseen = core.is_not_visible(self.refs, name)
        if not made and unseen:
            return False   # "Not a visible thing": logged by the profile step, no sheet by design
        if not made:
            log(f"⚠️ Interactive Images: Auto Expand Profiles: no reference sheet of {name} was made"
                + (f" ({result.errors[0]})" if result.errors else '') + "; the pictures that need it go on without it")
        return made


def _book_compiled(output_dir):
    try:
        return any(name.lower().endswith(('.epub', '.pdf')) for name in os.listdir(output_dir))
    except OSError:
        return False


def prepare_stylesheet(config, output_dir, log):
    """Write (or remove) the book's interactive stylesheet for this run; returns its assignable classes."""
    settings = core.settings_from_config(config)
    if not settings.css_enabled:
        presets.remove_book_stylesheet(output_dir)
        return [], None
    name, css = presets.chosen_style(config)
    _path, warnings = presets.write_book_stylesheet(output_dir, css)
    for warning in warnings:
        log(f"⚠️ Interactive styles '{name}': {warning}")
    return presets.assignable_classes(css), name


def run_interactive_images(config, output_dir, keys=None, *, log=None, stop_event=None,
                           on_progress: Optional[Callable] = None, client_factory=None, recompile=None,
                           batch: Optional[BatchSettings] = None, glossary_path: Optional[str] = None,
                           skip_rules: Optional[dict] = None):
    """Run the Interactive Images step on one book's output folder.

    ``glossary_path``: the glossary translation uses for this book (``core.find_book_glossary(output_dir,
    owner)``, resolved by the caller on its own thread); '' = translation uses none; None = the plain lookup.

    ``skip_rules``: the glossary's skip rules (:func:`interactive_images_progress_core.glossary_skip_rules` of the
    owner / settings; None = from ``config``): chapters glossary extraction skips (special files, image-only,
    empty and, when the glossary skips them, title/header-only chapters) are never planned or drawn.

    ``batch``: the translation's batch settings (:func:`batch_settings_from_owner`); None or Batch Translation off
    (or batch size 1) = one request at a time. On, up to ``batch.workers`` chapters run at once and a chapter's image
    requests overlap, with at most that many requests in flight.

    ``keys``: output file names to work on (default: every chapter that needs a build). ``stop_event``: a
    ``threading.Event`` checked between requests. ``on_progress(key, status)`` after each chapter step.
    ``client_factory(kind, model, config, output_dir)`` (tests) returns an object with ``send``.
    ``recompile(output_dir)`` is called at the end when the book had a compiled EPUB/PDF before, something
    changed and ``interactive_images_recompile_after`` is on. Returns a :class:`RunResult`."""
    log = log or print
    stop_event = stop_event or threading.Event()
    client_factory = client_factory or _default_client_factory
    result = RunResult()
    settings = core.settings_from_config(config)
    text_model = settings.text_model or str(config.get('model') or '')
    choice = resolve_image_model(config, settings, text_model) if text_model else ImageModelChoice()
    image_model = choice.model
    wants_images = settings.per_chapter > 0 or settings.per_chapter_auto   # Auto may give a chapter images
    video_model = core.resolve_video_model(config, settings) if core.makes_gifs(settings.media) else ''
    if not text_model:
        log("❌ Interactive Images: no text model (set one, or the main translation model)")
        result.errors.append('no text model')
        return result
    if wants_images and not image_model:
        result.no_image_model = (f"no image-capable model found: no Interactive Images image model, no Image Gen / Edit "
                                 f"pool model, and the text model {text_model} is text-only. Set an image model, or "
                                 f"set images per chapter to 0")
        log(f"❌ Interactive Images: {result.no_image_model}")
        result.errors.append('no image model')
        return result

    os.makedirs(core.interactive_dir(output_dir), exist_ok=True)
    path = core.progress_path(output_dir)
    css_classes, preset_name = prepare_stylesheet(config, output_dir, log)
    stylesheet = {}
    if preset_name:
        import hashlib
        css_text = presets.read_book_stylesheet(output_dir)
        stylesheet = {'preset': preset_name, 'hash': hashlib.md5(css_text.encode('utf-8')).hexdigest()}
    ipc.set_book_info(path, str(config.get('active_interactive_images_prompt_profile') or 'Default'), stylesheet)
    glossary = core.find_book_glossary(output_dir) if glossary_path is None else (glossary_path or None)
    entries = core.load_glossary_entries(output_dir, glossary, config=config) if glossary else []
    refs = core.load_references(output_dir)
    # the characters added by hand count like glossary characters: the planner may name them (and send their
    # references), a run makes their profile and art, and a chapter that mentions one is not skipped
    name_map = core.glossary_name_map(entries, refs)
    names = core.character_names(entries, refs)
    tracker = core.load_gender_tracker(output_dir, glossary) if settings.include_gender and glossary else {}
    mention_names = core.selected_characters(entries, settings, refs)
    mentions = core.MentionMatcher(entries, mention_names)
    skip_unmentioned = settings.skip_without_glossary
    if skip_unmentioned and not mention_names:
        log("ℹ️ Skip chapters with no glossary: no characters to match, so no chapter is skipped")
        skip_unmentioned = False
    max_refs = core.effective_reference_count(image_model, settings.max_references)
    if wants_images and core.reference_limit(image_model) == 0:
        log(f"ℹ️ Interactive Images: {core.NO_REFERENCE_WARNING}")
    if wants_images:
        configure_image_key_pool(config, log)
    count_tokens = _token_counter(text_model)
    budget = _planner_budget(config, settings)

    rules = skip_rules if skip_rules is not None else ipc.glossary_skip_rules(config)
    if skip_rules is not None:   # rules built before the Media setting existed: the config's own
        base_rules = ipc.glossary_skip_rules(config)
        rules = dict(rules)
        for name in ('media', 'gif_skip_range', 'gif_range_set'):
            rules.setdefault(name, base_rules[name])
    model = ipc.open_progress(output_dir, rules)
    chapters = model.chapters
    skipped_here = [chapter for chapter in chapters if chapter.skip_reason and ipc.translation_completed(chapter)
                    and (keys is None or chapter.key in {os.path.basename(str(key)) for key in keys})]
    rows = ipc.image_rows(model)
    if keys is None:
        wanted = {row.key for row in rows if ipc.needs_build(row)}
    else:
        wanted = {os.path.basename(str(key)) for key in keys}
    # a chapter whose translation is not done yet is listed as "Waiting for translation": never built, whoever asked
    wanted.difference_update(chapter.key for chapter in chapters if ipc.awaiting_translation(chapter))
    # the skip range ("3" / "3-7"): the chapters it leaves out get no request, whoever asked (the same rows the
    # progress views show as Skip Range (Skipped))
    ranged = [key for key in ipc.skip_range_keys(model, rows) if keys is None or key in wanted]
    wanted.difference_update(ranged)
    media_plan = ipc.chapter_media(model)   # chapter key -> 'image' | 'gif' (the same rows the views show)
    work = [chapter for chapter in chapters if chapter.key in wanted]
    if wants_images and not video_model and any(media_plan.get(chapter.key) == 'gif' for chapter in work):
        # (Mixed with a blank GIF range has no GIF chapter: it needs no video model)
        log("❌ Interactive Images: GIF mode needs a video model (set the Video model, or use a video model as the "
            "main model)")
        result.errors.append('no video model')
        return result
    if (wants_images and any(media_plan.get(chapter.key) == 'gif' for chapter in work)
            and not iim.gif_conversion_available()):
        # every clip would be paid for and then fail to become a GIF
        log(f"❌ Interactive Images: {iim.NO_GIF_CONVERSION_MESSAGE}")
        result.errors.append('no gif conversion')
        return result
    if keys is None:
        for chapter in skipped_here:
            log(f"⏭️ Interactive Images {chapter.key} skipped: {chapter.skip_reason}")
    if ranged:
        parts = []
        for label, name in (('image', 'image_skip_range'), ('GIF', 'gif_skip_range')):
            low, high = rules.get(name) or (1, 1)
            if high > 1 and (label == 'image' or core.makes_gifs(settings.media)):
                shown = f"{low}" if high == low else f"{low}-{high}"
                parts.append(f"{label} {shown}" if core.makes_gifs(settings.media) else shown)
        log(f"⏩ Interactive Images skip range {', '.join(parts) or 'set'}: {len(ranged)} chapter(s) left out")
    per_chapter_text = (f"Auto (one per character mentioned, up to {settings.auto_limit})"
                        if settings.per_chapter_auto else str(settings.per_chapter))
    gif_count = sum(1 for chapter in work if media_plan.get(chapter.key) == 'gif')
    log(f"🖼 Interactive Images: {len(work)} chapter(s), {per_chapter_text} image(s) per chapter, "
        f"text model {text_model}" + (f", image model {image_model} ({choice.source})" if wants_images else '')
        + (f"; GIF mode ({core.MEDIA_LABELS[core.normalize_media(settings.media)]}): {gif_count} chapter(s) get GIFs "
           f"from {video_model}, {settings.video_duration} s at {settings.video_resolution} (experimental, "
           f"expensive)" if core.makes_gifs(settings.media) else ''))

    # batch mode (the translation's settings): chapters and a chapter's image requests overlap; off = one at a time
    batch, env_batch = split_batch(batch, settings.image_workers)
    probe = _ImageProbe(image_model, stop_event, result, log) if wants_images and choice.probe else None
    if probe is not None:
        log(f"\u2139\ufe0f Interactive Images: the text model {image_model} draws the pictures; it is not known "
            f"whether it can, so its first image request is the test")
    clients = _Clients(client_factory, {'text': text_model, 'image': image_model, 'video': video_model}, config,
                       output_dir)
    dispatcher = _Dispatcher(batch, stop_event, settings.image_workers, env_batch)
    result_lock = threading.Lock()
    notify_lock = threading.Lock()

    # the characters first: a selected character without a profile / reference image gets them now, so this
    # run's pictures already use them (a failure here is logged per character and never stops the chapters)
    # (without a glossary the characters added by hand still get theirs)
    if wants_images and settings.reference_auto and (entries or mention_names) and not stop_event.is_set():
        try:
            with (_batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()):
                _build_references(config, settings, output_dir, None, False, ('profile', 'art'), entries, tracker,
                                  clients, dispatcher, probe, stop_event, log, None, ReferenceBuildResult(),
                                  batch, skip_rules, text_model)
            refs = core.load_references(output_dir)
        except _Stop:
            result.stopped = True
        except Exception as exc:
            log(f"⚠️ Interactive Images: the character step failed: {exc}")

    # Auto Expand Profiles: the pictures make the profile and first sheet of what they show that has none (one
    # piece of work per entry, however many pictures need it); it works on this run's own references
    expander = None
    if wants_images and settings.auto_expand and not stop_event.is_set():
        expander = _AutoExpander(config, settings, output_dir, entries, tracker, refs, clients, dispatcher, probe,
                                 stop_event, text_model, batch, skip_rules)
        types = ', '.join(settings.auto_expand_custom_types) if settings.auto_expand_mode == 'custom' else \
            settings.auto_expand_mode
        log(f"✨ Interactive Images: Auto Expand Profiles is on ({types or 'no type'})")

    def handle(chapter, chapter_log):
        """One chapter, start to finish; a failure stays this chapter's. True when the run was stopped."""
        with result_lock:
            result.processed += 1
        if chapter.skip_reason:
            # what glossary extraction skips: no planner request, no entry (the chapter is not listed)
            chapter_log(f"⏭️ Interactive Images {chapter.key} skipped: {chapter.skip_reason}")
            with result_lock:
                result.skipped += 1
            _notify(on_progress, chapter.key, 'skipped', notify_lock)
            return False
        if not ipc.translation_completed(chapter):
            ipc.set_status(path, chapter.key, 'skipped', f"translation status is {chapter.status or 'unknown'}")
            with result_lock:
                result.skipped += 1
            _notify(on_progress, chapter.key, 'skipped', notify_lock)
            return False
        try:
            clients.warm('text')
            chapter_media_kind = media_plan.get(chapter.key) or 'image'
            if wants_images:
                clients.warm('image')
                if chapter_media_kind == 'gif':
                    clients.warm('video')
            status = _run_chapter(config, settings, output_dir, path, chapter, clients, dispatcher,
                                  text_model, image_model, css_classes, (names, entries, tracker), name_map, refs,
                                  max_refs, count_tokens, budget, stop_event, chapter_log, on_progress, notify_lock,
                                  batch, probe, mentions=(mentions, skip_unmentioned), media=chapter_media_kind,
                                  video_model=video_model, expander=expander)
        except Exception as exc:
            if isinstance(exc, _Stop) or stop_event.is_set():   # also a request Stop cancelled: not a failure
                ipc.set_status(path, chapter.key, 'pending', 'stopped')
                with result_lock:
                    result.stopped = True
                _notify(on_progress, chapter.key, 'pending', notify_lock)
                return True
            chapter_log(f"❌ Interactive Images {chapter.key}: {exc}")
            if not isinstance(exc, (core.PlanError, RuntimeError)):
                chapter_log(traceback.format_exc())
            ipc.set_status(path, chapter.key, 'failed', str(exc))
            with result_lock:
                result.failed += 1
                result.errors.append(f"{chapter.key}: {exc}")
            _notify(on_progress, chapter.key, 'failed', notify_lock)
            return False
        with result_lock:
            if status in ('completed', 'css_only', 'partial'):
                result.completed += 1
                result.changed_files.append(chapter.key)
            elif status == 'rejected':
                result.rejected += 1
            elif status == 'skipped':
                result.skipped += 1
            else:
                result.failed += 1
        _notify(on_progress, chapter.key, status, notify_lock)
        return False

    if settings.image_workers and wants_images:
        log(f"⚡ Interactive Images: up to {settings.image_workers} image request(s) in parallel")
    if batch is None:
        with (_batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()):
            for chapter in work:
                if stop_event.is_set():
                    result.stopped = True
                    break
                if handle(chapter, log):
                    break
    else:
        log(f"⚡ Interactive Images batch mode: up to {batch.workers} requests in parallel")

        def worker(chapter):
            if stop_event.is_set():
                with result_lock:
                    result.stopped = True
                return
            tag = threading.current_thread().name   # every line of this chapter carries its worker's tag
            handle(chapter, lambda message: log(f"[{tag}] {message}"))

        with _batch_environment(env_batch), ThreadPoolExecutor(
                max_workers=batch.workers, thread_name_prefix='ii-worker') as pool:
            for future in [pool.submit(worker, chapter) for chapter in work]:
                future.result()
        order = {chapter.key: n for n, chapter in enumerate(work)}
        result.changed_files.sort(key=lambda key: order.get(key, 0))

    if settings.tts and not stop_event.is_set():
        # Enable TTS: after the image / GIF work, whatever it made of each chapter (a TTS failure never changes it)
        configure_tts_key_pool(config, log)
        with (_batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()), \
                _tts_environment(config):
            tts_clients = _Clients(client_factory, {'tts': tts_model_for(config)}, config, output_dir)
            keyset = None if keys is None else {os.path.basename(str(key)) for key in keys}
            _tts_pass(config, settings, output_dir, path,
                      [c for c in ipc.open_progress(output_dir, rules).chapters if keyset is None or c.key in keyset],
                      tts_clients, dispatcher, stop_event, log, on_progress, result, batch)
    try:
        stats = ipc.image_stats(ipc.open_progress(output_dir, rules))
        result.images, result.gifs = stats.get('images', 0), stats.get('gifs', 0)
    except Exception:
        pass
    log(f"🖼 Interactive Images done: {result.completed} built, {result.failed} failed, {result.rejected} rejected, "
        f"{result.skipped} skipped" + (" (stopped)" if result.stopped else ''))
    if (recompile is not None and result.changed_files and settings.recompile_after and not result.stopped
            and _book_compiled(output_dir)):
        try:
            log("📦 Interactive Images: recompiling the book")
            recompile(output_dir)
        except Exception as exc:
            log(f"⚠️ Interactive Images: recompile failed: {exc}")
    return result


# ---------------------------------------------------------------------------------------------
# Enable TTS: a narration file per chapter (the Audio output mode's text-to-speech through the Audio / TTS pool)
# ---------------------------------------------------------------------------------------------

def configure_tts_key_pool(config, log, only_if_changed=False):
    """The Audio / TTS key pool from the config (``image_job``'s own setup, shared with the Audio output mode); the
    Image Gen / Edit pool is not touched."""
    try:
        from image_job import configure_tts_key_pool as configure
    except Exception as exc:
        log(f"⚠️ Interactive Images: could not set up the TTS key pool: {exc}")
        return
    configure(config, log, only_if_changed=only_if_changed)


def tts_model_for(config):
    """The model a narration client is built with: the shared TTS model setting (``tts_model``, env TTS_MODEL like
    the Audio output mode), else the model of the first enabled Audio / TTS pool key, else ``gpt-4o-mini-tts``.
    Never the Interactive Images text (chat) model, which would route a speech request by a chat model's name.
    The pool key still decides the provider, voice and endpoint of each request (and its own model)."""
    model = str(config.get('tts_model') or '').strip()
    if model:
        return model
    if config.get('use_tts_keys'):
        for entry in config.get('tts_keys') or []:
            if isinstance(entry, dict) and entry.get('enabled', True) and str(entry.get('model') or '').strip():
                return str(entry['model']).strip()
    return 'gpt-4o-mini-tts'


_TTS_ENV_LOCK = threading.Lock()
_TTS_ENV_STATE = {'users': 0, 'set': []}


@contextlib.contextmanager
def _tts_environment(config):
    """The TTS settings the narration reads from the environment (voice, endpoint), set from the config when the
    process has none, and put back after (the desktop sets them from Other Settings; headless / mobile do not).

    Reference-counted: overlapping users (read-aloud's prefetch workers, batch narration threads) share one setup,
    and the values set here are removed only when the last of them leaves, so a request still waiting on the client
    lock never runs without them."""
    values = {'TTS_VOICE': str(config.get('tts_voice') or '').strip(),
              'OPENAI_TTS_ENDPOINT': str(config.get('openai_tts_endpoint') or '').strip(),
              'TTS_MODEL': str(config.get('tts_model') or '').strip(),
              'TTS_AUDIO_FORMAT': str(config.get('tts_audio_format') or '').strip().lower()}
    with _TTS_ENV_LOCK:
        for name, value in values.items():
            if value and not os.environ.get(name):
                os.environ[name] = value
                _TTS_ENV_STATE['set'].append(name)
        _TTS_ENV_STATE['users'] += 1
    try:
        yield
    finally:
        with _TTS_ENV_LOCK:
            _TTS_ENV_STATE['users'] -= 1
            if _TTS_ENV_STATE['users'] <= 0:
                for name in _TTS_ENV_STATE['set']:
                    os.environ.pop(name, None)
                _TTS_ENV_STATE['set'] = []
                _TTS_ENV_STATE['users'] = 0


def _narrate_chapter(config, output_dir, path, chapter, clients, dispatcher, stop_event, log, voice=None):
    """One chapter's narration. Returns ``'done'`` / ``'failed'`` / ``'skipped'``; never raises except ``_Stop``.
    A failure is logged and recorded (no ``<audio>``; readers then read the chapter live) and never touches the
    chapter's image status."""
    import tts_core

    folder = core.interactive_dir(output_dir)
    try:
        with open(chapter.path, 'r', encoding='utf-8') as handle:
            original = handle.read()
        base = core.strip_injections(original)
        if not tts_core.html_to_tts_text(base).strip():
            ipc.set_tts(path, chapter.key, tts_core.tts_record(tts_core.STATUS_NO_TTS))
            return 'skipped'
        stem = core.audio_stem(chapter.position)
        resumed = bool(core.chapter_audio_on_disk(output_dir, chapter.position))
        if not resumed:
            ipc.set_tts(path, chapter.key, tts_core.tts_record(tts_core.STATUS_IN_PROGRESS))
        _check_stop(stop_event)
        with dispatcher.request('tts'), clients.checkout('tts') as client:
            ext = tts_core.preferred_tts_audio_extension(config, client)
            status, rel, error = tts_core.chapter_audio(client, base, folder, stem, core.AUDIO_SUBFOLDER, ext, log,
                                                        voice=voice, should_stop=stop_event.is_set)
        _check_stop(stop_event)
        if status != tts_core.STATUS_COMPLETED:
            ipc.set_tts(path, chapter.key, tts_core.tts_record(status, '', error))
            if status == tts_core.STATUS_FAILED:
                log(f"\u26a0\ufe0f {chapter.key}: TTS failed: {error}")
                return 'failed'
            return 'skipped'
        src = core.audio_src(os.path.basename(rel))
        latest = core.apply_audio(original, src)
        ok, hint = core.check_text_unchanged(original, latest)
        if not ok:
            raise RuntimeError(f"the narration player would change the text ({hint})")
        if latest != original:
            ipc.write_text_atomic(chapter.path, latest)
        ipc.set_tts(path, chapter.key, tts_core.tts_record(status, rel))
        log(f"\U0001f50a {chapter.key}: narration {'reused' if resumed else 'saved'} as {os.path.basename(rel)}")
        return 'done'
    except _Stop:
        _clear_stopped_tts(path, chapter.key)
        raise
    except Exception as exc:
        if stop_event.is_set():
            _clear_stopped_tts(path, chapter.key)
            raise _Stop()
        log(f"\u26a0\ufe0f {chapter.key}: TTS failed: {exc}")
        try:
            ipc.set_tts(path, chapter.key, tts_core.tts_record(tts_core.STATUS_FAILED, '', str(exc)))
        except Exception:
            pass
        return 'failed'


def _clear_stopped_tts(path, key):
    """Stop during a chapter's narration: its ``in_progress`` record goes (the chapter is pending again, so the next
    Generate picks it up) instead of staying "TTS in progress" after the run."""
    try:
        ipc.clear_tts_in_progress(path, key)
    except Exception:
        pass


def _tts_pass(config, settings, output_dir, path, chapters, clients, dispatcher, stop_event, log, on_progress,
              result, batch=None, voice=None):
    """Narrate ``chapters`` (translated, not skipped; an existing narration file is reused). Counts into ``result``."""
    import tts_core

    setup = tts_core.resolve_tts_setup(config)
    if not setup['ok']:
        log(f"\u26a0\ufe0f Interactive Images TTS: {setup['error']}")
        result.errors.append('no TTS provider')
        return
    todo = [c for c in chapters if not c.skip_reason and ipc.translation_completed(c)]
    if not todo:
        return
    log(f"\U0001f50a Interactive Images TTS: {len(todo)} chapter(s) through the Audio / TTS key pool")
    voice = voice or str(config.get('tts_voice') or '').strip() or None
    progress_lock = threading.Lock()

    def one(chapter):
        if stop_event.is_set():
            return 'stopped'
        outcome = _narrate_chapter(config, output_dir, path, chapter, clients, dispatcher, stop_event, log, voice)
        _notify(on_progress, chapter.key, outcome, progress_lock)   # per chapter: the views refresh, the count moves
        return outcome

    outcomes = []
    try:
        if batch is not None and batch.workers > 1:
            with ThreadPoolExecutor(max_workers=batch.workers, thread_name_prefix='ii-tts') as pool:
                for future in [pool.submit(one, c) for c in todo]:
                    outcomes.append(future.result())
        else:
            for chapter in todo:
                outcomes.append(one(chapter))
    except _Stop:
        result.stopped = True
    result.tts_done += sum(1 for o in outcomes if o == 'done')
    result.tts_failed += sum(1 for o in outcomes if o == 'failed')
    if stop_event.is_set():
        result.stopped = True
    for chapter, outcome in zip(todo, outcomes):
        if outcome == 'done' and chapter.key not in result.changed_files:
            result.changed_files.append(chapter.key)
    log(f"\U0001f50a Interactive Images TTS done: {result.tts_done} narrated, {result.tts_failed} failed")


def run_tts_only(config, output_dir, keys=None, *, log=None, stop_event=None, on_progress=None,
                 client_factory=None, recompile=None, batch=None):
    """Narration only (the TTS tab's Generate / Retry): the chapters in ``keys`` (default: every translated chapter
    without a narration), no planning and no image work. Returns a :class:`RunResult`."""
    log = log or print
    stop_event = stop_event or threading.Event()
    client_factory = client_factory or _default_client_factory
    result = RunResult()
    settings = core.settings_from_config(config)
    os.makedirs(core.interactive_dir(output_dir), exist_ok=True)
    path = core.progress_path(output_dir)
    rules = ipc.glossary_skip_rules(config)
    model = ipc.open_progress(output_dir, rules)
    wanted = {os.path.basename(str(key)) for key in keys} if keys is not None else None
    chapters = [c for c in model.chapters if wanted is None or c.key in wanted]
    if wanted is None:
        done = {row.key for row in ipc.tts_rows(model) if row.status == 'tts_completed'}
        chapters = [c for c in chapters if c.key not in done]
    configure_tts_key_pool(config, log)
    batch, env_batch = split_batch(batch, None)
    clients = _Clients(client_factory, {'tts': tts_model_for(config)}, config, output_dir)
    dispatcher = _Dispatcher(batch, stop_event, None, env_batch)
    with (_batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()), _tts_environment(config):
        _tts_pass(config, settings, output_dir, path, chapters, clients, dispatcher, stop_event, log, on_progress,
                  result, batch)
    if (recompile is not None and result.changed_files and settings.recompile_after and not result.stopped
            and _book_compiled(output_dir)):
        try:
            log("\U0001f4e6 Interactive Images: recompiling the book")
            recompile(output_dir)
        except Exception as exc:
            log(f"\u26a0\ufe0f Interactive Images: recompile failed: {exc}")
    return result


def _notify(callback, key, status, lock=None):
    if callback is not None:
        try:
            if lock is None:
                callback(key, status)
            else:
                with lock:   # progress callbacks never run at the same time
                    callback(key, status)
        except Exception:
            pass


def _check_stop(stop_event):
    if stop_event.is_set():
        raise _Stop()


def _picture_content(settings, folder, refs, entries, genders, scene, scene_prompt, picked, gif_mode=False):
    """A chapter picture's request content (the build and Gallery › Regenerate image): the profile's image (GIF)
    prompt with its placeholders filled, then the reference images ``picked`` (``[(name, relative path)]``)."""
    values = {'duration': settings.video_duration} if gif_mode else {}
    user_text = core.fill_placeholders(settings.gif_prompt if gif_mode else settings.image_prompt, {
        **values,
        'scene_prompt': scene_prompt,
        'characters': ', '.join(core.format_character(name, genders.get(name), settings) for name in scene),
        'art_style': settings.art_style,
        'glossary_entries': core.relevant_glossary_entries_text(entries, scene, scene_prompt, settings),
        'character_profiles': core.character_profiles_text(refs, scene, settings),
        'reference_list': core.reference_list_text(picked, settings.reference_line,
                                                   core.placeholder_text(settings, 'style_reference')),
    }, core.LINE_DROP_PLACEHOLDERS)
    content = [{'type': 'text', 'text': user_text}]
    for _name, rel in picked:
        full = os.path.join(folder, rel)
        if os.path.isfile(full):
            content.append({'type': 'image_url', 'image_url': {'url': _data_url(full)}})
    return content


def _draw_picture(config, settings, clients, dispatcher, content, ratio, stop_event):
    """One chapter picture request, paced by the dispatcher (batch size, API call delay): ``(bytes, ext)``."""
    with dispatcher.request('image'), clients.checkout('image') as image_client:
        # a client serves one request at a time: its aspect ratio and the reply bytes are its own
        _set_image_aspect(image_client, ratio)
        reply = _send(image_client, _messages(settings.image_system_prompt, content), config,
                      IMAGE_CONTEXT, stop_event=stop_event)
        return _image_bytes_from_response(image_client, reply)


def _run_chapter(config, settings, output_dir, path, chapter, clients, dispatcher, text_model, image_model,
                 css_classes, characters, name_map, refs, max_refs, count_tokens, budget, stop_event, log,
                 on_progress, notify_lock=None, batch=None, probe=None, mentions=None, media='image',
                 video_model='', expander=None):
    """``mentions``: ``(MentionMatcher, skip_unmentioned)`` -- who the chapter text mentions, for Auto and for
    Skip chapters with no glossary; None = neither applies (``settings.per_chapter`` images, no skip).
    ``media``: ``'image'`` or ``'gif'`` (GIF mode: each picture is a video clip converted to a GIF, by
    ``video_model``). ``expander``: the run's :class:`_AutoExpander` (Auto Expand Profiles; None = off)."""
    gif_mode = media == "gif"

    names, entries, tracker = characters
    # highest priority first (the card's slider; one level keeps the glossary order)
    names = core.by_priority(names, refs)
    # confident genders at this chapter (glossary + gender tracker), written through the editable placeholder text
    genders = core.character_genders(entries, tracker, chapter.number) if settings.include_gender else {}
    planner_names = [core.format_character(name, genders.get(name), settings) for name in names]
    with open(chapter.path, 'r', encoding='utf-8') as handle:
        original = handle.read()
    base = core.strip_injections(original)
    ok, hint = core.check_text_unchanged(original, base)
    if not ok:
        raise RuntimeError(f"could not remove the earlier insertions cleanly ({hint})")
    blocks = core.number_blocks(base)
    if not blocks:
        ipc.set_status(path, chapter.key, 'skipped', 'no text paragraphs')
        return 'skipped'
    matcher, skip_unmentioned = mentions if mentions is not None else (None, False)
    mentioned = matcher.mentioned('\n'.join(block.text for block in blocks)) if matcher is not None else []
    # when the Auto limit cuts the mentioned characters, the higher priorities are kept
    mentioned = core.by_priority(mentioned, refs)
    if skip_unmentioned and not mentioned:
        ipc.set_status(path, chapter.key, 'skipped', core.NO_GLOSSARY_SKIP_REASON)
        log(f"⏭️ Interactive Images {chapter.key} skipped: {core.NO_GLOSSARY_SKIP_REASON}")
        return 'skipped'
    per_chapter = settings.per_chapter
    if settings.per_chapter_auto:
        per_chapter = core.auto_image_count(mentioned, settings.auto_limit)
        shown = ', '.join(mentioned[:settings.auto_limit]) if mentioned else 'no character mentioned'
        log(f"🖼 {chapter.key}: auto: {per_chapter} image(s) ({shown})")
        if per_chapter == 0 and not settings.css_enabled:
            # nothing to draw and no styles to add: no request (a later run asks again)
            ipc.set_status(path, chapter.key, 'skipped', core.NO_AUTO_IMAGE_SKIP_REASON)
            log(f"⏭️ Interactive Images {chapter.key} skipped: {core.NO_AUTO_IMAGE_SKIP_REASON}")
            return 'skipped'
    ipc.set_status(path, chapter.key, 'in_progress')
    _notify(on_progress, chapter.key, 'in_progress', notify_lock)

    # 1. plan
    title = core.chapter_title(base, chapter.title or chapter.key)
    plans = []
    for prompt, chunk, share in build_planner_prompts(settings, blocks, title, planner_names, css_classes,
                                                      budget=budget, count_tokens=count_tokens,
                                                      per_chapter=per_chapter,
                                                      priority=core.priority_characters_text(settings, names, refs)):
        _check_stop(stop_event)
        with dispatcher.request(), clients.checkout('text') as text_client:
            reply = _send(text_client, _messages('', prompt), config, PLAN_CONTEXT, stop_event=stop_event)
        plans.append(core.parse_plan(reply, len(blocks), css_classes, share, glossary_names=name_map))
    if settings.subjects == 'backgrounds':
        for plan in plans:   # Backgrounds only: a scene has no characters, whatever the model listed
            for item in plan.images:
                item.characters, item.matched = [], {}
    plan = core.merge_plans(plans, per_chapter)
    for warning in plan.warnings:
        log(f"ℹ️ {chapter.key}: {warning}")

    # 2. place it (placeholder image sources)
    placed_images, unplaced = [], []
    for item in plan.images:
        block = core.locate_block(blocks, item.after_paragraph, item.quote)
        if block is None:
            item.status = 'unplaced'
            unplaced.append(item)
            continue
        item.after_paragraph = block.n
        placed_images.append((block, item))
    placed_images.sort(key=lambda pair: pair[0].n)
    placed_classes = []
    for item in plan.classes:
        block = core.locate_block(blocks, item.paragraph, item.quote)
        if block is None:
            log(f"ℹ️ {chapter.key}: class '{item.css_class}' could not be placed (paragraph {item.paragraph})")
            continue
        placed_classes.append((block, item.css_class))
    pending = [(block, _PENDING_SRC.format(k=k)) for k, (block, _item) in enumerate(placed_images, 1)]
    draft = core.apply_plan(base, blocks, pending, placed_classes, book_class=settings.css_enabled)
    ok, hint = core.check_text_unchanged(original, draft)
    if not ok:
        ipc.set_entry(path, chapter.key, _entry(chapter, 'rejected', original, text_model, image_model, [], [],
                                                f"plan would change the text: {hint}"))
        log(f"🚫 {chapter.key}: rejected, the plan would change the chapter text ({hint})")
        return 'rejected'

    # 3. images
    records = []
    final = draft
    folder = core.interactive_dir(output_dir)
    kept_files = set()
    kept_videos = set()

    def make_clip(k, record, content, ratio):
        """GIF mode: the video request, the clip kept in ``videos/`` and its conversion to the GIF the book embeds.
        Fills ``record`` (``file`` = the GIF, ``video`` = the kept clip, ``media`` = ``gif``)."""
        stem = core.image_filename(chapter.position, k, 'gif').rsplit('.', 1)[0]

        def request():
            with dispatcher.request('video'), clients.checkout('video') as video_client:
                _set_video_aspect(video_client, ratio)
                try:
                    video_client._video_log = log   # the route's notes (clamped resolution ...) reach this log
                except Exception:
                    pass
                reply = _send(video_client, _messages('', content), config, VIDEO_CONTEXT, stop_event=stop_event)
                return _video_from_response(video_client, reply, core.videos_dir(output_dir), stem)

        video_path = _kept_clip(output_dir, stem, os.path.join(folder, stem + '.gif'))
        if video_path:
            # a paid clip of an earlier run whose GIF could not be made: convert it again, no new request
            log(f"♻️ {chapter.key}: reusing the kept clip {core.video_relpath(os.path.basename(video_path))}")
        else:
            video_path = request()
        record.update(media='gif', video=core.video_relpath(os.path.basename(video_path)),
                      duration=settings.video_duration, resolution=settings.video_resolution)
        kept_videos.add(os.path.basename(video_path))
        _check_stop(stop_event)
        name = stem + '.gif'
        target = os.path.join(folder, name)
        try:
            info = iim.video_to_gif(video_path, target, settings.video_resolution, log=log)
        except Exception as exc:
            # the paid clip stays (Export videos lists it): say where it is
            log(f"⚠️ {chapter.key}: the clip is kept as {record['video']} but the GIF could not be made ({exc})")
            raise RuntimeError(str(exc))
        for other in core.chapter_images_on_disk(output_dir, chapter.position):
            if other != name and other.rsplit('.', 1)[0] == stem:
                _remove(os.path.join(folder, other))   # an earlier still image of this slot
        record.update(file=name, status='completed')
        log(f"🎞 {chapter.key}: GIF {k} saved as {name} ({info['frames']} frames, {info['bytes'] // 1024} KB); "
            f"the video is kept as {record['video']}")
        return record

    def make_image(k, block, item):
        """One image: the request and its file. Returns the progress record (``file`` set when it succeeded)."""
        record = {'file': '', 'after_paragraph': block.n, 'quote': item.quote, 'characters': item.characters,
                  'prompt': item.prompt, 'refs': [], 'status': 'failed', 'error': ''}
        try:
            _check_stop(stop_event)
            # each once: two names of one character (same-character links) both mean its main name
            scene = list(dict.fromkeys(item.matched.get(name, name) for name in item.characters))
            record['scene'] = scene
            # a video route takes at most one image: the first reference goes along (the image model made it)
            # each character's own images, then up to "Sheets sent per character" of its sheets in plan order
            limit = 1 if gif_mode else max_refs
            if expander is not None:
                # Auto Expand Profiles: what the picture shows that has no picture yet is made first (or waited for,
                # when another picture is making it); then its references are chosen with the others
                shown = expander.prepare(scene, item.prompt, limit, log)
                # an object of a type that is not selected: its most recent gallery picture, after the characters'
                drawn_now = [core.image_filename(chapter.position, k, ext) for ext in ('png', 'jpg', 'webp')]
                gallery = expander.gallery(scene, item.prompt, shown, drawn_now, log, f"{chapter.key} image {k}: ")
                with expander.lock:
                    picked = core.select_references(refs, shown, limit, settings.reference_sheets_sent, extra=gallery)
            else:
                picked = core.select_references(refs, scene, limit, settings.reference_sheets_sent)
            record['refs'] = [rel for _name, rel in picked]
            record['ref_names'] = {rel: name for name, rel in picked if name}
            ratio = core.pick_aspect_ratio(settings, chapter.position, k)
            record['aspect_ratio'] = ratio
            content = _picture_content(settings, folder, refs, entries, genders, scene, item.prompt, picked,
                                       gif_mode)
            if gif_mode:
                return make_clip(k, record, content, ratio)

            def request():
                return _draw_picture(config, settings, clients, dispatcher, content, ratio, stop_event)

            data, ext = probe.run(request) if probe is not None else request()
            name = core.image_filename(chapter.position, k, ext)
            target = os.path.join(folder, name)
            tmp = target + '.tmp'
            with open(tmp, 'wb') as handle:
                handle.write(data)
            ipc.replace_file(tmp, target)
            for other in core.chapter_images_on_disk(output_dir, chapter.position):
                if other != name and other.rsplit('.', 1)[0] == name.rsplit('.', 1)[0]:
                    _remove(os.path.join(folder, other))  # same k, older extension
            record.update(file=name, status='completed')
            log(f"🖼 {chapter.key}: image {k} saved as {name}")
        except _Stop:
            raise
        except Exception as exc:
            _check_stop(stop_event)   # a request Stop cancelled
            record['error'] = str(exc)
            log(f"⚠️ {chapter.key}: {'GIF' if gif_mode else 'image'} {k} failed: {exc}")
        return record

    jobs = [(k, block, item) for k, (block, item) in enumerate(placed_images, 1)]
    if dispatcher.image_limit > 1 and len(jobs) > 1:
        # the chapter's images overlap; the dispatcher keeps the image requests of the whole run within the batch
        # size (Auto) or the Parallel image requests count
        outcomes = []
        with ThreadPoolExecutor(max_workers=min(len(jobs), dispatcher.image_limit),
                                thread_name_prefix='ii-image') as pool:
            futures = [pool.submit(make_image, *job) for job in jobs]
            for future in futures:
                try:
                    outcomes.append(future.result())
                except _Stop as stop:
                    outcomes.append(stop)
        if any(isinstance(outcome, _Stop) for outcome in outcomes):
            raise _Stop()
    else:
        outcomes = [make_image(*job) for job in jobs]
    for (k, _block, _item), record in zip(jobs, outcomes):
        placeholder = _PENDING_SRC.format(k=k)
        if record['file']:
            kept_files.add(record['file'])
            final = core.replace_image_src(final, placeholder, core.image_src(record['file']))
        else:
            final = core.remove_figure(final, placeholder)
        records.append(record)
    for item in unplaced:
        records.append({'file': '', 'after_paragraph': item.after_paragraph, 'quote': item.quote,
                        'characters': item.characters, 'prompt': item.prompt, 'refs': [], 'status': 'unplaced',
                        'error': 'paragraph not found'})
    done = sum(1 for record in records if record['status'] == 'completed')
    if placed_images and not done and not placed_classes:
        # nothing to show: the chapter file and an earlier build stay as they were
        error = '; '.join(record['error'] for record in records if record['error'])[:500]
        # the records of kept clips go into the entry (Export videos and the gallery list them; a retry reuses them)
        ipc.set_failed_with_clips(path, chapter.key, error or 'no image was generated',
                                  [record for record in records if record.get('video')])
        log(f"❌ {chapter.key}: no image was generated; the chapter is unchanged")
        for record in records:
            if record.get('video'):   # a paid clip whose GIF could not be made: it is still on disk
                clip = os.path.join(core.videos_dir(output_dir), os.path.basename(record['video']))
                log(f"ℹ️ {chapter.key}: the clip {clip} was kept")
        return 'failed'
    # images of an earlier run that this run does not have any more (and the clips of GIFs that are gone)
    for other in core.chapter_images_on_disk(output_dir, chapter.position):
        if other not in kept_files:
            _remove(os.path.join(folder, other))
    for other in core.chapter_videos_on_disk(output_dir, chapter.position):
        if other not in kept_videos:
            _remove(os.path.join(core.videos_dir(output_dir), other))
    if placed_images and done < len(placed_images):
        status, error = 'partial', ''
    elif not placed_images and not plan.images:
        status, error = 'css_only', ''
    elif not placed_images:
        status, error = 'partial', 'no image could be placed'
    else:
        status, error = 'completed', ''

    final = core.carry_audio(original, final)   # the chapter's narration player stays (its TTS record says done)
    ok, hint = core.check_text_unchanged(original, final)
    if not ok:
        for name in kept_files:
            _remove(os.path.join(folder, name))
        # the paid clips stay (their records below keep them listed for Export videos; a retry converts them again)
        ipc.set_entry(path, chapter.key, _entry(chapter, 'rejected', original, text_model, image_model, records,
                                                [], f"text changed: {hint}"))
        log(f"🚫 {chapter.key}: rejected ({hint})")
        return 'rejected'
    if final != original:
        ipc.write_text_atomic(chapter.path, final)
    classes = [{'paragraph': block.n, 'class': name} for block, name in placed_classes] if status != 'failed' else []
    ipc.set_entry(path, chapter.key, _entry(chapter, status, final, text_model, image_model, records, classes, error))
    log(f"✅ {chapter.key}: {done} {'GIF' if gif_mode else 'image'}(s), {len(classes)} class(es) ({status})")
    return status


def _entry(chapter, status, html, text_model, image_model, images, classes, error):
    return {
        'chapter': chapter.position,
        'status': status,
        'source_hash': core.visible_text_hash(html),
        'built_at': ipc.now_iso(),
        'text_model': text_model,
        'image_model': image_model,
        'images': images,
        'classes': classes,
        'error': error,
    }


def _kept_clip(output_dir, stem, gif_path):
    """The clip ``videos/<stem>.<ext>`` of an earlier run when that slot has no GIF (its conversion failed, or the
    text check rejected the chapter), so a retry converts it instead of paying for a new one; '' otherwise. A slot
    that has its GIF gets a new clip on a rebuild."""
    try:
        if os.path.isfile(gif_path):
            return ''
        folder = core.videos_dir(output_dir)
        for name in sorted(os.listdir(folder)):
            base, ext = os.path.splitext(name)
            full = os.path.join(folder, name)
            if base == stem and ext.lower() in iim.VIDEO_EXTENSIONS and os.path.getsize(full) > 0:
                return full
    except OSError:
        pass
    return ''


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------------------------
# Fix one picture (Gallery: right-click > Fix this image; desktop now, mobile later)
# ---------------------------------------------------------------------------------------------

@dataclass
class FixResult:
    file: str = ''            # the picture's file name in Interactive_Images/
    path: str = ''
    chapter_key: str = ''     # the chapter whose record names the picture ('' = none found)
    ratio: str = ''
    model: str = ''
    references: int = 0       # reference images sent with it ({reference_list})
    stopped: bool = False
    recompiled: bool = False
    error: str = ''
    paths: List[str] = field(default_factory=list)   # Expand Art style reference: every picture it drew
    wanted: int = 1                                   # ... of this many

    @property
    def ok(self):
        return not self.error and not self.stopped


def _image_record(output_dir, name):
    """``(chapter key, image record)`` of the progress entry that names picture ``name`` (``('', {})``: none)."""
    data = ipc.read_progress_file(core.progress_path(output_dir))
    folded = name.casefold()
    for key, entry in (data.get('chapters') or {}).items():
        if not isinstance(entry, dict):
            continue
        for record in entry.get('images') or ():
            if isinstance(record, dict) and os.path.basename(str(record.get('file') or '')).casefold() == folded:
                return key, record
    return '', {}


def _fix_references(output_dir, record, limit):
    """``[(name or None, relative path)]``: the reference images the picture was drawn with (its record's
    ``refs``) that still exist, named after the character whose images hold them, else as the record's ``ref_names`` has them (an
    object's gallery picture); None = an art-style image. Beside a character's picture the unnamed ones are left out
    (:func:`core.select_references`), also for a picture drawn before that rule and for an art-style image the book
    no longer lists."""
    refs = core.load_references(output_dir)
    folder = core.interactive_dir(output_dir)
    owners = {}
    for name, paths in (refs.get('characters') or {}).items():
        for rel in paths:
            owners.setdefault(rel, name)
    picked = []
    used = [str(rel) for rel in record.get('refs') or ()]
    named = record.get('ref_names')
    named = named if isinstance(named, dict) else {}
    with_character = any(rel in owners and os.path.isfile(os.path.join(folder, rel)) for rel in used)
    for rel in used:
        if len(picked) >= limit:
            break
        name = owners.get(rel) or named.get(rel) or None
        if with_character and not name:
            continue
        if os.path.isfile(os.path.join(folder, rel)):
            picked.append((name, rel))
    return picked


def _image_size(path):
    from safe_image import open_image

    with open_image(path) as image:
        return image.size


def _convert_image(data, ext):
    """``data`` re-encoded as ``ext`` (png / jpg / webp): the fixed picture keeps the file name the chapter uses."""
    from io import BytesIO

    from safe_image import open_image

    buffer = BytesIO()
    with open_image(BytesIO(data)) as image:
        picture = image
        if ext == 'jpg' and picture.mode not in ('RGB', 'L'):
            picture = picture.convert('RGB')
        picture.save(buffer, format={'png': 'PNG', 'jpg': 'JPEG', 'webp': 'WEBP'}[ext])
    return buffer.getvalue()


def fix_image(config, output_dir, image, prompt, *, stop_event=None, log=None, client_factory=None, recompile=None,
              _shared=None):
    """Send one of the book's pictures back to the image model with ``prompt`` (an image-edit request) and replace
    the file with the picture that comes back.

    ``image``: the file name (or a path / a gallery image with ``.file``) in the book's Interactive_Images folder.
    ``prompt`` is the whole request text, as the user left it: nothing is added. When it holds
    ``{reference_list}``, the reference images the picture was drawn with go first (listed there with the reference
    line text) and the picture last; otherwise only the picture goes with the text. The model is the one a run
    uses (:func:`resolve_image_model`); the ratio asked for is the one closest to the picture's own size. The new
    picture is written atomically under the same name (re-encoded when the model returns another format).
    ``recompile(output_dir)`` runs after a fix when the book had a compiled EPUB/PDF and
    ``interactive_images_recompile_after`` is on. ``_shared``: ``(clients, dispatcher)`` of :func:`redraw_images`.
    Returns a :class:`FixResult`; never raises for a failed request."""
    log = log or print
    stop_event = stop_event or threading.Event()
    client_factory = client_factory or _default_client_factory
    name = os.path.basename(str(getattr(image, 'file', image) or '').replace('\\', '/'))
    folder = core.interactive_dir(output_dir)
    path = os.path.join(folder, name)
    result = FixResult(file=name, path=path)

    def fail(message):
        result.error = message
        log(f"❌ Interactive Images fix of {name or 'the picture'}: {message}")
        return result

    if not name or not os.path.isfile(path):
        return fail("the picture file is missing")
    if name.lower().endswith('.gif'):
        return fail("a GIF is made by the video model and cannot be fixed with the image model; rebuild its chapter")
    if not str(prompt or '').strip():
        return fail("the fix text is empty")
    settings = core.settings_from_config(config)
    text_model = settings.text_model or str(config.get('model') or '')
    choice = resolve_image_model(config, settings, text_model)
    if not choice.model:
        return fail("no image-capable model found: set an Interactive Images image model or an Image Gen / Edit "
                    "pool model")
    result.model = choice.model
    try:
        width, height = _image_size(path)
    except Exception as exc:
        return fail(f"the picture cannot be read ({exc})")
    result.ratio = core.aspect_ratio_for_size(width, height)
    result.chapter_key, record = _image_record(output_dir, name)

    text = str(prompt)
    picked = []
    if '{reference_list}' in text:
        picked = _fix_references(output_dir, record, core.effective_reference_count(choice.model,
                                                                                    settings.max_references))
        text = core.fill_placeholders(text, {'reference_list': core.reference_list_text(
            picked, settings.reference_line, core.placeholder_text(settings, 'style_reference'))},
            ('reference_list',))
    result.references = len(picked)
    try:
        content = [{'type': 'text', 'text': text}]
        for _who, rel in picked:
            content.append({'type': 'image_url', 'image_url': {'url': _data_url(os.path.join(folder, rel))}})
        content.append({'type': 'image_url', 'image_url': {'url': _data_url(path)}})
    except Exception as exc:
        return fail(f"a picture cannot be read ({exc})")

    if _shared is None:
        configure_image_key_pool(config, log)
    log(f"🛠 Interactive Images: fixing {name} with {choice.model} ({choice.source}), ratio {result.ratio or 'any'}"
        + (f", {len(picked)} reference image(s)" if picked else ''))
    try:
        _check_stop(stop_event)
        with (_shared[1].request('image') if _shared else contextlib.nullcontext()), \
                (_shared[0].checkout('image') if _shared else contextlib.nullcontext()) as client:
            if client is None:
                client = client_factory('image', choice.model, config, output_dir)
            _set_image_aspect(client, result.ratio)
            reply = _send(client, _messages('', content), config, IMAGE_CONTEXT, stop_event=stop_event)
            _check_stop(stop_event)
            data, ext = _image_bytes_from_response(client, reply)
        _check_stop(stop_event)
        current = name.rsplit('.', 1)[-1].lower() if '.' in name else ''
        current = 'jpg' if current == 'jpeg' else current
        if current in ('png', 'jpg', 'webp') and ext != current:
            data = _convert_image(data, current)
        if not os.path.isfile(path):   # deleted in the gallery while it was drawn: it does not come back
            return fail("the picture was deleted meanwhile")
        tmp = path + '.tmp'
        with open(tmp, 'wb') as handle:
            handle.write(data)
        ipc.replace_file(tmp, path)
    except Exception as exc:
        _remove(path + '.tmp')
        if isinstance(exc, _Stop) or stop_event.is_set():
            result.stopped = True
            log(f"⏹ Interactive Images: the fix of {name} was stopped; the picture is unchanged")
            return result
        return fail(f"{exc}; the picture is unchanged")
    try:
        ipc.sync_picture_version(output_dir, name)   # a regenerated picture: its current version is the fixed one
    except Exception as exc:
        log(f"⚠️ Interactive Images: the fixed picture's version copy failed: {exc}")
    log(f"✅ Interactive Images: {name} fixed")
    if recompile is not None and settings.recompile_after and _book_compiled(output_dir):
        try:
            log("📦 Interactive Images: recompiling the book")
            recompile(output_dir)
            result.recompiled = True
        except Exception as exc:
            log(f"⚠️ Interactive Images: recompile failed: {exc}")
    return result


@dataclass
class RegenerateResult(FixResult):
    """:func:`regenerate_image`'s result: a :class:`FixResult` plus the version now shown."""
    version: int = -1         # the new version's index (-1: none was made)
    versions: int = 0         # how many versions the picture has now


def _picture_entry(output_dir, name):
    """``(chapter key, chapter entry, image record)`` of the progress entry that names picture ``name``."""
    data = ipc.read_progress_file(core.progress_path(output_dir))
    folded = name.casefold()
    for key, entry in (data.get('chapters') or {}).items():
        if not isinstance(entry, dict):
            continue
        for record in entry.get('images') or ():
            if isinstance(record, dict) and os.path.basename(str(record.get('file') or '')).casefold() == folded:
                return key, entry, record
    return '', {}, {}


def regenerate_image(config, output_dir, image, *, stop_event=None, log=None, client_factory=None, batch=None,
                     glossary_path=None, recompile=None, _shared=None):
    """Gallery › **Regenerate image**: draw one chapter picture again from its own record -- the scene prompt, the
    characters, the reference images it was drawn with (those still on disk), its aspect ratio -- through the
    chapter build's own request (:func:`_picture_content`, :func:`_draw_picture`; the profile's image prompt and
    system prompt), paced like every image request (``batch``: the translation's batch settings and API call delay).
    The old picture is kept: the new one is added as the picture's newest version and shown
    (:func:`interactive_images_progress_core.add_picture_version`). Stop leaves the picture unchanged.

    ``glossary_path``: as :func:`run_interactive_images`. Returns a :class:`RegenerateResult`; never raises for a
    failed request."""
    log = log or print
    stop_event = stop_event or threading.Event()
    client_factory = client_factory or _default_client_factory
    name = os.path.basename(str(getattr(image, 'file', image) or '').replace('\\', '/'))
    folder = core.interactive_dir(output_dir)
    path = os.path.join(folder, name)
    result = RegenerateResult(file=name, path=path)

    def fail(message):
        result.error = message
        log(f"❌ Interactive Images: {name or 'the picture'} was not regenerated: {message}")
        return result

    if not name or not os.path.isfile(path):
        return fail("the picture file is missing")
    if name.lower().endswith('.gif'):
        return fail("a GIF is made by the video model and cannot be redrawn with the image model; rebuild its chapter")
    result.chapter_key, entry, record = _picture_entry(output_dir, name)
    if not record:
        return fail("no chapter of the book names this picture")
    scene_prompt = str(record.get('prompt') or '').strip()
    if not scene_prompt:
        return fail("the picture has no saved prompt")
    settings = core.settings_from_config(config)
    text_model = settings.text_model or str(config.get('model') or '')
    choice = resolve_image_model(config, settings, text_model)
    if not choice.model:
        return fail("no image-capable model found: set an Interactive Images image model or an Image Gen / Edit "
                    "pool model")
    result.model = choice.model
    ratio = str(record.get('aspect_ratio') or '')
    if not ratio:
        try:
            ratio = core.aspect_ratio_for_size(*_image_size(path))
        except Exception:
            ratio = ''
    result.ratio = ratio
    glossary = core.find_book_glossary(output_dir) if glossary_path is None else (glossary_path or None)
    entries = core.load_glossary_entries(output_dir, glossary, config=config) if glossary else []
    refs = core.load_references(output_dir)
    tracker = core.load_gender_tracker(output_dir, glossary) if settings.include_gender and glossary else {}
    try:
        number = int(entry.get('chapter') or 0)
    except (TypeError, ValueError):
        number = 0
    genders = core.character_genders(entries, tracker, number) if settings.include_gender else {}
    scene = [str(n) for n in (record.get('scene') or record.get('characters') or []) if str(n or '').strip()]
    picked = _fix_references(output_dir, record, core.effective_reference_count(choice.model,
                                                                                settings.max_references))
    result.references = len(picked)
    try:
        content = _picture_content(settings, folder, refs, entries, genders, scene, scene_prompt, picked)
    except Exception as exc:
        return fail(f"a reference image cannot be read ({exc})")

    if _shared is not None:   # one of several: redraw_images set up the key pool, the clients and the batch env
        (clients, dispatcher), env_batch = _shared, None
    else:
        configure_image_key_pool(config, log)
        batch, env_batch = split_batch(batch, settings.image_workers)
        clients = _Clients(client_factory, {'image': choice.model}, config, output_dir)
        dispatcher = _Dispatcher(batch, stop_event, settings.image_workers, env_batch)
    log(f"🔄 Interactive Images: regenerating {name} with {choice.model} ({choice.source}), ratio {ratio or 'any'}"
        + (f", {len(picked)} reference image(s)" if picked else ''))
    try:
        _check_stop(stop_event)
        with (_batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()):
            data, ext = _draw_picture(config, settings, clients, dispatcher, content, ratio, stop_event)
        _check_stop(stop_event)
        current = name.rsplit('.', 1)[-1].lower() if '.' in name else ''
        current = 'jpg' if current == 'jpeg' else current
        if current in ('png', 'jpg', 'webp') and ext != current:
            data = _convert_image(data, current)   # the chapter keeps naming the same file
        _check_stop(stop_event)
        result.version, result.versions = ipc.add_picture_version(output_dir, name, data)
    except Exception as exc:
        if isinstance(exc, _Stop) or stop_event.is_set():
            result.stopped = True
            log(f"⏹ Interactive Images: the regeneration of {name} was stopped; the picture is unchanged")
            return result
        return fail(f"{exc}; the picture is unchanged")
    log(f"✅ Interactive Images: {name} regenerated (version {result.version + 1} of {result.versions}; the old "
        f"picture is kept)")
    if recompile is not None and settings.recompile_after and _book_compiled(output_dir):
        try:
            log("📦 Interactive Images: recompiling the book")
            recompile(output_dir)
            result.recompiled = True
        except Exception as exc:
            log(f"⚠️ Interactive Images: recompile failed: {exc}")
    return result


@dataclass
class RedrawResult:
    """:func:`redraw_images`' result: one :class:`FixResult` / :class:`RegenerateResult` per picture, in order."""
    results: List[FixResult] = field(default_factory=list)
    fix: bool = False         # the pictures were fixed (else regenerated)
    stopped: bool = False
    recompiled: bool = False
    error: str = ''           # why nothing could start ('' = the job ran; see each picture's own error)

    @property
    def done(self):
        return sum(1 for one in self.results if one.ok)

    @property
    def failed(self):
        return [one for one in self.results if one.error]

    @property
    def ok(self):
        return not self.error and not self.stopped and not self.failed

    def summary(self):
        """One line for the gallery's note."""
        verb = 'fixed' if self.fix else 'regenerated'
        parts = [f"{self.done} of {len(self.results)} pictures {verb}"]
        if self.failed:
            parts.append(f"{len(self.failed)} failed ({self.failed[0].file}: {self.failed[0].error})")
        left = len(self.results) - self.done - len(self.failed)
        if left:
            parts.append(f"{left} stopped (unchanged)")
        return self.error or ', '.join(parts)


#: the ratio of the expanded art style picture (over 8 characters side by side)
EXPANDED_STYLE_RATIO = '16:9'


def expand_style_reference(config, output_dir, *, count=1, on_path=None, stop_event=None, log=None,
                           client_factory=None, batch=None):
    """**Expand Art style reference**: ``count`` requests (at once like :func:`redraw_images`) each draw a new picture
    (``expand_style_reference`` text) in the style of the selected art style picture (its crop included), kept as
    ``references/art_style_expanded_<n>`` of the book. Nothing is replaced and ``config`` is not changed: the app calls
    :func:`core.set_expanded_style_reference` with each path, from ``on_path(path)`` (one call at a time) or the
    result's ``paths``. A failed picture does not end the others. Returns a :class:`FixResult`; never raises for a
    failed request."""
    settings = core.settings_from_config(config)
    return _draw_style_picture(
        config, settings, output_dir, core.style_reference_file(settings, output_dir), 'expand_style_reference',
        'art_style_expanded', "the selected art style reference has no picture",
        f"✨ Interactive Images: expanding the art style reference {core.style_reference_label(settings.style_reference)}",
        "expanded art style reference", core.EXPAND_STYLE_TITLE, stop_event, log, client_factory, batch,
        core.expand_style_count(count), on_path)


def create_reference_sheet(config, output_dir, picture_path, *, stop_event=None, log=None, client_factory=None,
                           batch=None):
    """**Create Reference sheet**: one request draws a reference sheet (``create_reference_sheet`` text) of the
    character in your picture ``picture_path``, kept as ``references/reference_sheet_<n>`` of the book. ``config`` is
    not changed: the app calls :func:`core.add_reference_sheet` with the result's ``path``. Returns a
    :class:`FixResult`; never raises for a failed request."""
    picture = str(picture_path or '')
    usable = os.path.isfile(picture) and core.is_reference_image(picture)
    return _draw_style_picture(
        config, core.settings_from_config(config), output_dir, picture if usable else None, 'create_reference_sheet',
        'reference_sheet', "the picked file is missing or not a picture (PNG, JPEG or WebP)",
        f"📋 Interactive Images: creating a reference sheet of {os.path.basename(picture)}",
        "reference sheet", core.CREATE_SHEET_TITLE, stop_event, log, client_factory, batch)


def create_picture_sheets(config, output_dir, name, pictures, *, stop_event=None, log=None, on_progress=None,
                          client_factory=None, batch=None):
    """**Create reference sheet** on pictures of the character ``name`` (a card picture's menu, the viewer, and after
    Replace art): each picture is sent with the ``create_character_sheet`` text (the name in it), and its sheet takes
    the picture's place (:func:`core.place_picture_sheets`: one art version for the whole job, never redrawn
    automatically). ``pictures``: relative paths, or ``(relative path, crop box or None)`` pairs; a crop is for this
    request only (:func:`core.cropped_style_reference`). A failed or stopped picture stays as it was; the sheets
    drawn before Stop are kept. Several pictures are drawn at once as the batch and Parallel image requests allow.
    ``on_progress(name, status)`` and the result are :func:`build_character_references`'."""
    log = log or print
    stop_event = stop_event or threading.Event()
    client_factory = client_factory or _default_client_factory
    result = ReferenceBuildResult()
    settings = core.settings_from_config(config)
    crops = dict((item, None) if isinstance(item, str) else (item[0], item[1]) for item in pictures or ())
    prompt = core.fill_placeholders(core.placeholder_text(settings, 'create_character_sheet'),
                                    {'character_name': name}).strip()
    choice = resolve_image_model(config, settings, settings.text_model or str(config.get('model') or ''))
    if not crops:
        return result
    if not choice.model:
        result.no_image_model = ("no image-capable model found: set an Interactive Images image model or an Image Gen "
                                 "/ Edit pool model")
        result.errors.append('no image model')
        log(f"❌ Interactive Images: {result.no_image_model}")
    elif not prompt:
        result.errors.append("the create_character_sheet placeholder text is empty")
        log(f"❌ Interactive Images: {result.errors[0]}")
    if result.errors:
        result.failed = len(crops)
        _notify(on_progress, name, 'failed', None)
        return result
    configure_image_key_pool(config, log)
    probe_result = RunResult()
    probe = _ImageProbe(choice.model, stop_event, probe_result, log) if choice.probe else None
    batch, env_batch = split_batch(batch, settings.image_workers)
    clients = _Clients(client_factory, {'image': choice.model}, config, output_dir)
    dispatcher = _Dispatcher(batch, stop_event, settings.image_workers, env_batch)
    lock = threading.Lock()
    drawn = {}   # picture -> (its sheet's bytes, extension)
    log(f"📋 Interactive Images: creating {len(crops)} reference sheet(s) from the pictures of {name}")
    _notify(on_progress, name, 'start', None)

    def failed(what, exc, count=1):
        with lock:
            result.failed += count
            result.errors.append(f"{name}: reference sheet: {exc}")
        log(f"⚠️ Interactive Images: the reference sheet from {what} of {name} failed, the picture is unchanged: {exc}")

    def draw(rel):
        _check_stop(stop_event)
        try:
            path = os.path.join(core.interactive_dir(output_dir), rel)
            if not core.is_reference_image(path):
                raise RuntimeError("the picture is missing or not an image")
            source = core.cropped_style_reference(path, crops[rel])

            def request():
                return _request_from_picture(config, clients, dispatcher, prompt, source, stop_event)
            drawing = probe.run(request) if probe is not None else request()
            with lock:
                drawn[rel] = drawing
        except _Stop:
            raise
        except Exception as exc:
            _check_stop(stop_event)   # a request Stop cancelled is the stop, not a failure
            failed(rel, exc)

    try:
        with (_batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()):
            with ThreadPoolExecutor(max_workers=max(1, min(len(crops), dispatcher.image_limit)),
                                    thread_name_prefix='ii-picture-sheet') as pool:
                for future in [pool.submit(draw, rel) for rel in crops]:
                    try:
                        future.result()
                    except _Stop:
                        result.stopped = True
    finally:
        sheets = [(rel, *drawn[rel]) for rel in crops if rel in drawn]
        if sheets:   # onto the references as they are now (a card edit meanwhile is kept)
            try:
                refs = core.load_references(output_dir)
                placed = core.place_picture_sheets(output_dir, refs, name, sheets)
                core.save_references(output_dir, refs)
                result.images = len(placed)
                result.as_version = sum(1 for _rel, in_place in placed if not in_place)
                for (rel, _data, _ext), (new, in_place) in zip(sheets, placed):
                    log(f"✅ Interactive Images: reference sheet of {name} saved as {new}" + (
                        f" in place of {rel}" if in_place else
                        f"; {rel} is no longer on the card, so it is kept as another version"))
            except Exception as exc:
                failed('the pictures', exc, len(sheets))
    result.no_image_model = probe_result.no_image_model
    if result.stopped:
        log("⏹ Interactive Images: creating the reference sheets was stopped"
            + ("" if result.images else "; the pictures are unchanged"))
    if result.failed:
        _notify(on_progress, name, 'failed', None)
    if result.images:
        _notify(on_progress, name, 'done', None)
    return result


def _request_from_picture(config, clients, dispatcher, prompt, source, stop_event):
    """One image request with the text ``prompt`` and the picture file ``source``, nothing else, in
    :data:`EXPANDED_STYLE_RATIO`. Returns ``(data, extension)``."""
    content = [{'type': 'text', 'text': prompt}, {'type': 'image_url', 'image_url': {'url': _data_url(source)}}]
    with dispatcher.request('image'), clients.checkout('image') as client:
        _set_image_aspect(client, EXPANDED_STYLE_RATIO)
        reply = _send(client, _messages('', content), config, IMAGE_CONTEXT, stop_event=stop_event)
        _check_stop(stop_event)
        data, ext = _image_bytes_from_response(client, reply)
    if not data:
        raise RuntimeError("the image model returned no image")
    return data, ext


def _draw_style_picture(config, settings, output_dir, source, placeholder, stem, no_source, starting, what, action,
                        stop_event, log, client_factory, batch, count=1, on_path=None):
    """``count`` requests with the text ``placeholder`` and the picture ``source`` (None: the error ``no_source``),
    their pictures kept as ``references/<stem>_<n>`` of the book. ``starting`` / ``what`` / ``action``: the log's
    words."""
    from concurrent.futures import ThreadPoolExecutor

    log = log or print
    stop_event = stop_event or threading.Event()
    client_factory = client_factory or _default_client_factory
    result = FixResult(ratio=EXPANDED_STYLE_RATIO, wanted=count)
    prompt = core.placeholder_text(settings, placeholder).strip()
    choice = resolve_image_model(config, settings, settings.text_model or str(config.get('model') or ''))
    if not source:
        result.error = no_source
    elif not prompt:
        result.error = f"the {placeholder} placeholder text is empty"
    elif not choice.model:
        result.error = ("no image-capable model found: set an Interactive Images image model or an Image Gen / Edit "
                        "pool model")
    if result.error:
        log(f"❌ Interactive Images: {result.error}")
        return result
    result.model, result.references = choice.model, 1
    configure_image_key_pool(config, log)
    workers = settings.image_workers
    if count > 1:
        workers = min(count, workers or (batch.workers if batch is not None and batch.parallel else REDRAW_WORKERS))
    batch, env_batch = split_batch(batch, workers)
    clients = _Clients(client_factory, {'image': choice.model}, config, output_dir)
    dispatcher = _Dispatcher(batch, stop_event, workers, env_batch)
    log(starting + (f" ({count} pictures)" if count > 1 else ''))
    folder = os.path.join(core.interactive_dir(output_dir), 'references')
    lock, errors = threading.Lock(), []

    def draw(_index):
        try:
            _check_stop(stop_event)
            data, ext = _request_from_picture(config, clients, dispatcher, prompt, source, stop_event)
            with lock:   # the next free number, and one picture at a time to the app
                os.makedirs(folder, exist_ok=True)
                used = {os.path.splitext(name)[0].lower() for name in os.listdir(folder)}
                number = next(n for n in range(1, len(used) + 2) if f'{stem}_{n}' not in used)
                path = os.path.abspath(os.path.join(folder, f"{stem}_{number}.{str(ext).lstrip('.')}"))
                with open(path + '.part', 'wb') as handle:
                    handle.write(data)
                os.replace(path + '.part', path)
                result.path, result.file = path, os.path.basename(path)
                result.paths.append(path)
                log(f"✅ Interactive Images: {what} saved as {path}")
                if on_path is not None:
                    on_path(path)
        except _Stop:
            result.stopped = True
        except Exception as exc:
            if stop_event.is_set():   # a request Stop cancelled is the stop, not a failure
                result.stopped = True
            else:
                errors.append(str(exc))
                log(f"❌ Interactive Images: {action} failed: {exc}")

    with (_batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()):
        if count == 1:
            draw(0)
        else:
            with ThreadPoolExecutor(max(1, min(workers, count)), thread_name_prefix='interactive-images-style') as pool:
                list(pool.map(draw, range(count)))
    if result.stopped:
        log(f"⏹ Interactive Images: {action} was stopped")
    result.error = errors[0] if errors else ''
    return result


#: pictures redrawn at once when neither Batch Translation nor Parallel image requests asks for more
REDRAW_WORKERS = 4


def redraw_images(config, output_dir, images, prompt=None, *, stop_event=None, log=None, client_factory=None,
                  batch=None, glossary_path=None, recompile=None, on_result=None):
    """Gallery › **Fix selected** / **Regenerate selected**: several chapter pictures in one job, in parallel.
    ``prompt``: the fix text for every picture (:func:`fix_image`); None = :func:`regenerate_image` on each.

    At once: the Parallel image requests setting, else the batch size, else (Batch Translation off, Auto)
    :data:`REDRAW_WORKERS`; the requests share one dispatcher, so the threading delay spaces them.
    ``on_result(result)`` (on a worker thread) after each picture, as soon as it is written. A failed picture does not
    end the others. The book is compiled again once, at the end. Returns a :class:`RedrawResult`."""
    from concurrent.futures import ThreadPoolExecutor

    log = log or print
    stop_event = stop_event or threading.Event()
    client_factory = client_factory or _default_client_factory
    out = RedrawResult(fix=prompt is not None)
    names = list(dict.fromkeys(os.path.basename(str(getattr(image, 'file', image) or '').replace('\\', '/'))
                               for image in images))
    if not names:
        out.error = "no picture is selected"
        return out
    settings = core.settings_from_config(config)
    choice = resolve_image_model(config, settings, settings.text_model or str(config.get('model') or ''))
    if not choice.model:
        out.error = "no image-capable model found: set an Interactive Images image model or an Image Gen / Edit pool model"
        log(f"❌ Interactive Images: {out.error}")
        return out
    workers = settings.image_workers or (batch.workers if batch is not None and batch.parallel else REDRAW_WORKERS)
    workers = max(1, min(workers, len(names)))
    configure_image_key_pool(config, log)
    batch, env_batch = split_batch(batch, workers)
    clients = _Clients(client_factory, {'image': choice.model}, config, output_dir)
    shared = clients, _Dispatcher(batch, stop_event, workers, env_batch)
    log(f"{'🛠' if out.fix else '🔄'} Interactive Images: {'fixing' if out.fix else 'regenerating'} {len(names)} "
        f"picture(s), {workers} at a time")
    kwargs = dict(stop_event=stop_event, log=log, client_factory=client_factory, _shared=shared)

    def one(name):
        kind = FixResult if out.fix else RegenerateResult
        if stop_event.is_set():
            result = kind(file=name, stopped=True)
        else:
            try:
                result = (fix_image(config, output_dir, name, prompt, **kwargs) if out.fix else
                          regenerate_image(config, output_dir, name, glossary_path=glossary_path, **kwargs))
            except Exception as exc:   # one picture never ends the others
                log(f"❌ Interactive Images: {name}: {exc}")
                result = kind(file=name, error=str(exc))
        if on_result is not None:
            try:
                on_result(result)
            except Exception:
                pass
        return result

    with (_batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()):
        with ThreadPoolExecutor(workers, thread_name_prefix='interactive-images-redraw') as pool:
            out.results = list(pool.map(one, names))
    out.stopped = any(result.stopped for result in out.results)
    log(f"{'⏹' if out.stopped else '✅' if out.ok else '⚠️'} Interactive Images: {out.summary()}")
    if out.done and recompile is not None and settings.recompile_after and _book_compiled(output_dir):
        try:
            log("📦 Interactive Images: recompiling the book")
            recompile(output_dir)
            out.recompiled = True
        except Exception as exc:
            log(f"⚠️ Interactive Images: recompile failed: {exc}")
    return out


# ---------------------------------------------------------------------------------------------
# After a translation run (translation_pipeline's post-run block; desktop and mobile)
# ---------------------------------------------------------------------------------------------

def owner_recompiler(owner):
    """``recompile(folder)`` over an owner's compile methods (``text_jobs``: desktop and the mobile
    HeadlessOwner): the EPUB when the folder has one, else the PDF; None when the owner has neither."""
    compile_epub = getattr(owner, '_run_epub_compile', None)
    compile_pdf = getattr(owner, '_run_pdf_compile', None)
    if not callable(compile_epub) and not callable(compile_pdf):
        return None

    def recompile(folder):
        try:
            names = os.listdir(folder)
        except OSError:
            names = []
        if any(n.lower().endswith('.epub') for n in names) and callable(compile_epub):
            compile_epub(folder)
        elif any(n.lower().endswith('.pdf') for n in names) and callable(compile_pdf):
            compile_pdf(folder)
    return recompile


def global_stop_requested():
    """True while a hard Stop is in force for the whole process: ``unified_api_client``'s stop flag (every Stop
    button sets it on an immediate stop) or ``TRANSLATION_CANCELLED``. Never imports the client (a run that has
    not loaded it has nothing to stop)."""
    if os.environ.get('TRANSLATION_CANCELLED') == '1':
        return True
    client = sys.modules.get('unified_api_client')
    return bool(client is not None and getattr(client, 'global_stop_flag', False))


class OwnerStop:
    """The stop of an Interactive Images job: its own event (its Stop button), the owner's Stop latch
    (``stop_requested``: Stop Translation, graceful or not) and the process-wide hard Stop flags."""

    def __init__(self, owner=None):
        self.owner = owner
        self._event = threading.Event()

    def is_set(self):
        return (self._event.is_set() or bool(getattr(self.owner, 'stop_requested', False))
                or global_stop_requested())

    def set(self):
        self._event.set()


def run_output_dir(owner, source):
    """The output folder the run just wrote for ``source``: the translation run's own resolver
    (``run_env._resolve_translation_output_dir``, desktop and the mobile HeadlessOwner), else the Progress
    Manager's (``progress_core.resolve_output_dir``)."""
    resolvers = [getattr(owner, '_resolve_translation_output_dir', None)]
    try:
        from progress_core import resolve_output_dir
        resolvers.append(lambda path: resolve_output_dir(owner, path))
    except Exception:
        pass
    for resolve in resolvers:
        if not callable(resolve):
            continue
        try:
            folder = resolve(source)
        except Exception:
            folder = None
        if folder and os.path.isdir(folder):
            return folder
    return None


def run_after_translation(owner, completed):
    """Run the step on the books of a translation run that ended normally, when
    ``interactive_images_auto_after_translation`` is on. Never raises: a failure is logged."""
    log = getattr(owner, 'append_log', None) or print
    try:
        sync_owner_model(owner)   # off the GUI thread: the model field only (the key field is a widget)
        config = getattr(owner, 'config', None) or {}
        if not completed or not core.settings_from_config(config).auto_after_translation:
            return []
        results = []
        seen = set()
        for source in list(getattr(owner, 'selected_files', None) or ()):
            if not str(source).lower().endswith(('.epub', '.txt', '.pdf', '.html', '.htm', '.docx', '.md')):
                continue
            folder = run_output_dir(owner, source)
            if not folder or not os.path.isfile(os.path.join(folder, 'translation_progress.json')):
                log(f"ℹ️ Interactive Images after translation: no translation output found for "
                    f"{os.path.basename(str(source))}")
                continue
            key = os.path.normcase(os.path.abspath(folder))
            if key in seen:
                continue
            seen.add(key)
            results.append(run_interactive_images(
                config, folder, log=log, stop_event=OwnerStop(owner), recompile=owner_recompiler(owner),
                batch=batch_settings_from_owner(owner), skip_rules=ipc.glossary_skip_rules(config, owner)))
        return results
    except Exception as exc:
        log(f"⚠️ Interactive Images after translation failed: {exc}")
        return []


# ---------------------------------------------------------------------------------------------
# A stylesheet from the user's request (becomes a user preset)
# ---------------------------------------------------------------------------------------------

def generate_stylesheet(config, user_request, *, client_factory=None, output_dir=None):
    """``(css, warnings)`` from the profile's CSS prompt with ``{user_request}`` and ``{css_classes}`` (the
    class vocabulary), sent to the text model; the first css code block, scoped."""
    settings = core.settings_from_config(config)
    model = settings.text_model or str(config.get('model') or '')
    if not model:
        raise RuntimeError("no text model")
    client_factory = client_factory or _default_client_factory
    prompt = core.fill_placeholders(settings.css_prompt, {
        'user_request': str(user_request or '').strip(),
        'css_classes': '\n'.join(presets.CLASS_VOCABULARY),
    })
    import tempfile
    client = client_factory('text', model, config, output_dir or tempfile.gettempdir())
    reply = _send(client, _messages('', prompt), config, CSS_CONTEXT)
    return presets.scope_css(presets.extract_css_block(reply))


__all__ = ['BatchSettings', 'FixResult', 'OwnerStop', 'RedrawResult', 'ReferenceBuildResult', 'RunResult', 'batch_settings_from_owner',
           'build_character_references', 'create_picture_sheets', 'create_reference_sheet', 'fix_image', 'global_stop_requested',
           'build_planner_prompts', 'configure_image_key_pool', 'generate_stylesheet',
           'image_pool_model', 'expand_style_reference', 'owner_recompiler',
           'prepare_stylesheet', 'redraw_images', 'run_after_translation',
           'run_interactive_images']
