"""Shared text-to-speech core (GUI-free; no Qt / Flet / subprocess).

Used by the translation pipeline's Audio output mode (text cleanup and the extension rule), by Interactive
Images (whole-chapter narration files), and by the readers' read-aloud (paragraph queue, prefetch, clip cache).

Everything goes through ``UnifiedClient.text_to_speech`` and therefore through the Audio / TTS key pool.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

try:
    from bs4 import BeautifulSoup
except Exception:  # pragma: no cover - bs4 is a hard dependency of the app
    BeautifulSoup = None

#: the status vocabulary of the Audio output mode's progress records (progress_core / progress_actions)
STATUS_NO_TTS = 'no_tts'
STATUS_IN_PROGRESS = 'in_progress'
STATUS_COMPLETED = 'tts_completed'
STATUS_FAILED = 'failed'

#: Inworld's non-streaming limit is 2,000 UTF-16 code units per request; stay well under it
INWORLD_CHUNK_UNITS = 1800
#: a whole chapter is sent in pieces of about this many characters (OpenAI's limit is 4,096)
CHAPTER_CHUNK_CHARS = 4000

AUDIO_EXTENSIONS = {'wav', 'mp3', 'pcm', 'm4a', 'aac', 'ogg', 'opus', 'flac'}

_TTS_PROVIDER_GOOGLE_CLOUD = ('google_cloud', 'google-cloud', 'cloud_tts', 'google_cloud_tts')
_TTS_PROVIDER_GEMINI = ('google', 'gemini', 'google_ai', 'google-ai', 'google_tts', 'gemini_tts')
TTS_PROVIDER_INWORLD = ('inworld', 'inworld_tts', 'inworld-tts')
TTS_PROVIDER_OPENAI = ('openai', 'local', 'generic', 'openai_compatible', 'openai-compatible', 'custom')
#: the local Halgakos voice (tts_voice_setup / halgakos_local_voice): Qwen3-TTS in this process, no API key
TTS_PROVIDER_HALGAKOS_LOCAL = ('halgakos_local', 'halgakos-local')

#: the provider choices a TTS key-pool entry offers ('' = decided by the model / key)
PROVIDER_CHOICES = ('', 'inworld', 'openai', 'gemini', 'google_cloud', 'halgakos_local')
INWORLD_MODELS = ('inworld-tts-2', 'inworld-tts-2-flash')
#: the local voice is slower than real time on a CPU: read-aloud gives it a long paragraph in clips of about this
#: many characters (whole sentences), so the first words play after one sentence instead of the whole paragraph
LOCAL_CLIP_CHARS = 150


# ---------------------------------------------------------------------------------------------
# Text and the output extension (moved verbatim from TransateKRtoEN; that module keeps aliases)
# ---------------------------------------------------------------------------------------------

def html_to_tts_text(html_content: str) -> str:
    try:
        soup = BeautifulSoup(html_content or "", "html.parser")
        for tag in soup(["script", "style", "nav"]):
            tag.decompose()
        return soup.get_text("\n", strip=True)
    except Exception:
        return re.sub(r"<[^>]+>", " ", html_content or "").strip()


def _first_pool_entry(config):
    """The first enabled Audio / TTS pool entry when that pool is on (``use_tts_keys`` + ``tts_keys``), else None."""
    if not isinstance(config, dict) or not config.get('use_tts_keys'):
        return None
    for entry in config.get('tts_keys') or ():
        if isinstance(entry, dict) and entry.get('enabled', True):
            return entry
    return None


def preferred_tts_audio_extension(config, client) -> str:
    """Pick an on-disk extension that matches the TTS route we will use.

    With the Audio / TTS pool on, the pool entry decides (its provider, then its own key and model), the way
    ``UnifiedClient._dispatch_tts_request_inner`` routes a pool request: the process' Google keys and TTS_MODEL /
    TTS_PROVIDER do not count then. A mixed pool may still write another format per entry: the callers name the
    file by what was really written (:func:`join_audio_parts`)."""
    audio_format = str(os.getenv("TTS_AUDIO_FORMAT", "mp3") or "mp3").lower().strip().lstrip(".")
    entry = _first_pool_entry(config)
    if entry is not None:
        provider = str(entry.get('tts_provider') or os.getenv("TTS_PROVIDER", "") or '').lower().strip()
        model = str(entry.get('model') or getattr(client, "model", "") or '').lower().strip()
        key = str(entry.get('api_key') or '')
        if provider in TTS_PROVIDER_HALGAKOS_LOCAL or model.startswith("koboldpull/"):
            return "wav"
        if provider in TTS_PROVIDER_INWORLD or model.startswith("inworld-"):
            return "mp3"
        if provider in _TTS_PROVIDER_GOOGLE_CLOUD or model.startswith(("google-tts", "google/cloud-tts")):
            return audio_format or "mp3"
        if provider in TTS_PROVIDER_OPENAI:
            return audio_format or "mp3"
        if provider in _TTS_PROVIDER_GEMINI or model.startswith(("gemini-", "models/gemini-")):
            return "wav"
        explicit_openai_endpoint = bool(str(os.getenv("OPENAI_TTS_ENDPOINT", "") or "").strip())
        custom = os.getenv("USE_CUSTOM_OPENAI_ENDPOINT", "0") == "1" and bool(str(os.getenv("OPENAI_CUSTOM_BASE_URL", "") or "").strip())
        if key.startswith("AIza") and not explicit_openai_endpoint and not custom:
            return "wav"
        return audio_format or "mp3"
    provider = str(os.getenv("TTS_PROVIDER", "") or "").lower().strip()
    model = str(os.getenv("TTS_MODEL", "") or getattr(client, "model", "") or "").lower().strip()
    if model.startswith("koboldpull/"):   # KoboldCpp voices (koboldpull.speech) always write WAV
        return "wav"
    if provider in TTS_PROVIDER_INWORLD or model.startswith("inworld-"):
        return "mp3"
    explicit_openai_endpoint = bool(str(os.getenv("OPENAI_TTS_ENDPOINT", "") or "").strip())
    custom_base_url = str(os.getenv("OPENAI_CUSTOM_BASE_URL", "") or "").strip()
    use_custom_endpoint = os.getenv("USE_CUSTOM_OPENAI_ENDPOINT", "0") == "1"
    google_key = (
        os.getenv("GOOGLE_TTS_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or (getattr(client, "api_key", "") if str(getattr(client, "api_key", "") or "").startswith("AIza") else "")
    )
    google_cloud_requested = provider in _TTS_PROVIDER_GOOGLE_CLOUD or model.startswith(("google-tts", "google/cloud-tts"))
    gemini_requested = provider in _TTS_PROVIDER_GEMINI or model.startswith(("gemini-", "models/gemini-"))
    gemini_auto = google_key and not explicit_openai_endpoint and not (use_custom_endpoint and custom_base_url)
    if not google_cloud_requested and (gemini_requested or gemini_auto):
        return "wav"
    return audio_format or "mp3"


# ---------------------------------------------------------------------------------------------
# Splitting and joining
# ---------------------------------------------------------------------------------------------

def utf16_len(text) -> int:
    """Length in UTF-16 code units (what Inworld's limit counts): characters above U+FFFF count twice."""
    return sum(2 if ord(ch) > 0xFFFF else 1 for ch in str(text or ''))


_SENTENCE_RE = re.compile(r'(?<=[.!?。！？…])["\')\]”」』]*\s+|(?<=[。！？])')


def _hard_split(text, limit):
    out, cur, size = [], [], 0
    for ch in text:
        w = 2 if ord(ch) > 0xFFFF else 1
        if size + w > limit and cur:
            out.append(''.join(cur))
            cur, size = [], 0
        cur.append(ch)
        size += w
    if cur:
        out.append(''.join(cur))
    return out


def split_tts_text(text, limit=INWORLD_CHUNK_UNITS, whole_sentences=False):
    """Split ``text`` into pieces of at most ``limit`` UTF-16 units: on paragraph breaks first, then sentence
    ends, then (last resort) anywhere. Pieces are packed greedily so a short text stays one piece.
    ``whole_sentences``: a sentence longer than ``limit`` stays one piece instead of being cut anywhere."""
    text = str(text or '').strip()
    limit = max(int(limit or 0), 2)
    if not text:
        return []
    if utf16_len(text) <= limit:
        return [text]
    units = []
    for para in re.split(r'\n+', text):
        para = para.strip()
        if not para:
            continue
        if utf16_len(para) <= limit:
            units.append(para)
            continue
        for sent in _SENTENCE_RE.split(para):
            sent = (sent or '').strip()
            if not sent:
                continue
            if utf16_len(sent) <= limit or whole_sentences:
                units.append(sent)
            else:
                units.extend(piece.strip() for piece in _hard_split(sent, limit) if piece.strip())
    chunks, cur = [], ''
    for unit in units:
        joined = f"{cur}\n{unit}" if cur else unit
        if cur and utf16_len(joined) > limit:
            chunks.append(cur)
            cur = unit
        else:
            cur = joined
    if cur:
        chunks.append(cur)
    return chunks


def _strip_id3v2(data: bytes) -> bytes:
    if len(data) >= 10 and data[:3] == b'ID3':
        size = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
        return data[10 + size:]
    return data


def join_mp3(parts):
    """One MP3 from several: MP3 frames concatenate cleanly; the ID3v2 header of the later parts is dropped."""
    parts = [bytes(p) for p in parts if p]
    if not parts:
        return b''
    return parts[0] + b''.join(_strip_id3v2(p) for p in parts[1:])


def sniff_audio(data) -> str:
    """``'mp3'`` / ``'wav'`` / ``''`` (anything else) from the first bytes of an audio file."""
    head = bytes(data[:12]) if data else b''
    if head[:4] == b'RIFF' and head[8:12] == b'WAVE':
        return 'wav'
    if head[:3] == b'ID3' or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return 'mp3'
    return ''


def join_wav(parts):
    """One WAV from several with the same sample format (each part carries its own header, so they are re-wrapped)."""
    import io
    import wave

    parts = [bytes(p) for p in parts if p]
    if not parts:
        return b''
    params, frames = None, []
    for part in parts:
        with wave.open(io.BytesIO(part), 'rb') as reader:
            shape = (reader.getnchannels(), reader.getsampwidth(), reader.getframerate())
            if params is None:
                params = shape
            elif shape != params:
                raise ValueError(f"the WAV parts differ in format ({params} vs {shape}) and cannot be joined")
            frames.append(reader.readframes(reader.getnframes()))
    out = io.BytesIO()
    with wave.open(out, 'wb') as writer:
        writer.setnchannels(params[0])
        writer.setsampwidth(params[1])
        writer.setframerate(params[2])
        writer.writeframes(b''.join(frames))
    return out.getvalue()


#: formats whose parts can be joined into one file (a longer chapter is sent in pieces only in these)
JOINABLE_EXTENSIONS = ('mp3', 'wav', 'pcm')


def join_audio_parts(blobs, expected=''):
    """``(data, ext)``: one file from the parts of a chapter, by what the parts really are (a provider may write
    another format than asked: Gemini always writes WAV; a part with no recognisable header counts as ``expected``).
    Raises ``ValueError`` for parts that cannot be joined."""
    blobs = [bytes(b) for b in blobs if b]
    if not blobs:
        return b'', ''
    kinds = {sniff_audio(b) or expected for b in blobs}
    if len(blobs) == 1:
        return blobs[0], kinds.pop()
    if kinds == {'mp3'}:
        return join_mp3(blobs), 'mp3'
    if kinds == {'wav'}:
        return join_wav(blobs), 'wav'
    if kinds == {'pcm'}:
        return b''.join(blobs), 'pcm'   # raw samples: no header to drop
    raise ValueError("the audio parts of this chapter are not all MP3 or all WAV and cannot be joined; "
                     "set the TTS audio format to mp3")


def _returned_path(result, requested):
    """The file a ``text_to_speech`` call really wrote: the path it returned (Gemini renames anything that is not
    .wav / .pcm to .wav), else the requested one."""
    if isinstance(result, str) and result and os.path.isfile(result):
        return result
    return requested


# ---------------------------------------------------------------------------------------------
# Chapter narration (Interactive Images, anything that wants one file per chapter)
# ---------------------------------------------------------------------------------------------

def _safe_ext(ext):
    ext = str(ext or 'mp3').strip().lower().lstrip('.')
    return ext if ext in AUDIO_EXTENSIONS else 'mp3'


def existing_audio(out_dir, stem, subdir='audio', exts=None):
    """The path of an already generated, non-empty audio file ``<out_dir>/<subdir>/<stem>.<ext>`` (resume), or ''."""
    folder = os.path.join(out_dir, subdir) if subdir else out_dir
    for ext in (exts or sorted(AUDIO_EXTENSIONS)):
        path = os.path.join(folder, f"{stem}.{ext}")
        try:
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return path
        except OSError:
            continue
    return ''


def chapter_audio(client, html_or_text, out_dir, stem, subdir='audio', ext='mp3', log=print, *, voice=None,
                  is_html=True, chunk_chars=CHAPTER_CHUNK_CHARS, should_stop=None):
    """Narrate one chapter through ``client.text_to_speech``.

    Returns ``(status, rel_path, error)`` with the Audio output mode's status vocabulary
    (``tts_completed`` / ``no_tts`` for a chapter without text / ``failed``); ``rel_path`` is
    ``<subdir>/<file>`` relative to ``out_dir``. An existing non-empty file is reused (no request)."""
    ext = _safe_ext(ext)
    found = existing_audio(out_dir, stem, subdir)
    if found:
        return STATUS_COMPLETED, _rel(found, out_dir), ''
    text = html_to_tts_text(html_or_text) if is_html else str(html_or_text or '').strip()
    if not text.strip():
        return STATUS_NO_TTS, '', ''
    folder = os.path.join(out_dir, subdir) if subdir else out_dir
    pieces = split_tts_text(text, chunk_chars) if chunk_chars else [text]
    if len(pieces) > 1 and ext not in JOINABLE_EXTENSIONS:
        # FLAC / Opus / AAC ... parts cannot be joined, and the whole chapter in one request is over the providers'
        # limits (OpenAI 4,096 characters): say so before anything is paid for
        return STATUS_FAILED, '', (f"this chapter needs {len(pieces)} TTS requests and only MP3 or WAV parts can be "
                                   f"joined; set the TTS audio format to mp3")
    final = os.path.join(folder, f"{stem}.{ext}")
    tmp_paths = []
    try:
        os.makedirs(folder, exist_ok=True)
        blobs = []
        written_ext = ''
        for i, piece in enumerate(pieces):
            if should_stop and should_stop():
                return STATUS_FAILED, '', 'cancelled'
            part = os.path.join(folder, f"{stem}.part{i}.{ext}")
            tmp_paths.append(part)
            got = _returned_path(client.text_to_speech(piece, part, voice=voice, audio_format=ext), part)
            if got != part:
                tmp_paths.append(got)
            written_ext = written_ext or os.path.splitext(got)[1].lower().lstrip('.')
            with open(got, 'rb') as fh:
                blobs.append(fh.read())
        data, kind = join_audio_parts(blobs, written_ext if written_ext in AUDIO_EXTENSIONS else ext)
        if not data:
            return STATUS_FAILED, '', 'empty audio'
        # the file is named by what it is (a Gemini key writes WAV whatever was asked)
        real_ext = kind or (written_ext if written_ext in AUDIO_EXTENSIONS else ext)
        final = os.path.join(folder, f"{stem}.{real_ext}")
        tmp = final + '.tmp'
        tmp_paths.append(tmp)
        with open(tmp, 'wb') as fh:
            fh.write(data)
        os.replace(tmp, final)
        return STATUS_COMPLETED, _rel(final, out_dir), ''
    except Exception as exc:  # the caller records it; one chapter never stops the rest
        try:
            log(f"TTS failed for {stem}: {exc}")
        except Exception:
            pass
        return STATUS_FAILED, '', str(exc) or exc.__class__.__name__
    finally:
        for part in tmp_paths:
            try:
                os.remove(part)
            except OSError:
                pass


def _rel(path, base):
    return os.path.relpath(path, base).replace('\\', '/')


def tts_record(status, rel_path='', error=''):
    """The progress sub-record (same keys the Audio output mode writes)."""
    record = {'tts_status': status, 'tts_at': time.time()}
    if rel_path:
        record['tts_file'] = rel_path
    if error:
        record['tts_error'] = error
    return record


# ---------------------------------------------------------------------------------------------
# Reader helpers
# ---------------------------------------------------------------------------------------------

def paragraphs_from_html(html):
    """``[{'n': 1, 'text': ...}, ...]`` numbered exactly like Interactive Images' blocks, so a highlight
    id from the reader and a paragraph number from the planner name the same paragraph."""
    try:
        import interactive_images_core as core
        return [{'n': b.n, 'text': b.text} for b in core.number_blocks(html or '') if b.text.strip()]
    except Exception:
        return []


_AUDIO_SRC_RE = re.compile(r'<audio\b[^>]*?\bsrc\s*=\s*["\']([^"\']+)["\']|<source\b[^>]*?\bsrc\s*=\s*["\']([^"\']+)["\']',
                           re.I | re.S)


def embedded_audio_for(chapter_html, resolver=None):
    """The chapter's embedded audio (the first ``<audio src>`` / ``<source src>``), or ''.
    ``resolver(src) -> path or url`` maps the book-relative name to something playable; '' from it = unusable."""
    for match in _AUDIO_SRC_RE.finditer(str(chapter_html or '')):
        src = (match.group(1) or match.group(2) or '').strip()
        if not src or src.startswith('data:'):
            continue
        if resolver is None:
            return src
        resolved = resolver(src)
        if resolved:
            return resolved
    return ''


def resolve_embedded_audio(src, extra_dirs=(), epub_path='', cache_dir=''):
    """The playable local file of an EPUB ``<audio src>``: an Interactive Images file next to the output, else the
    member extracted from the EPUB into the cache. '' when it cannot be found."""
    src = str(src or '').split('#')[0].split('?')[0].replace('\\', '/').strip()
    if not src or '://' in src:
        return ''
    tail = src
    while tail.startswith('../') or tail.startswith('./'):
        tail = tail.split('/', 1)[1]
    base = os.path.basename(tail)
    rel_after = tail.split('Interactive_Images/', 1)[1] if 'Interactive_Images/' in tail else ''
    for folder in extra_dirs or ():
        for candidate in (os.path.join(folder, rel_after) if rel_after else '',
                          os.path.join(folder, 'audio', base), os.path.join(folder, base),
                          os.path.join(os.path.dirname(str(folder)), tail)):
            if candidate and os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
                return candidate
    if epub_path and os.path.isfile(epub_path) and cache_dir:
        try:
            with zipfile.ZipFile(epub_path) as zf:
                names = {n.replace('\\', '/').casefold(): n for n in zf.namelist()}
                member = next((n for key, n in names.items() if key.endswith('/' + tail.casefold()) or key == tail.casefold()),
                              '')
                if not member:
                    member = next((n for key, n in names.items() if key.endswith('/' + base.casefold())), '')
                if member:
                    os.makedirs(cache_dir, exist_ok=True)
                    digest = hashlib.sha1((epub_path + '|' + member).encode('utf-8')).hexdigest()[:16]
                    out = os.path.join(cache_dir, f"{digest}{os.path.splitext(base)[1] or '.mp3'}")
                    if not (os.path.isfile(out) and os.path.getsize(out) > 0):
                        with open(out, 'wb') as fh:
                            fh.write(zf.read(member))
                    return out
        except Exception:
            return ''
    return ''


def sentence_clips(paragraphs, limit=LOCAL_CLIP_CHARS):
    """``paragraphs`` with each long one in whole-sentence pieces of about ``limit`` characters; every piece keeps its
    paragraph's ``n`` (the highlight stays on the paragraph while its pieces play)."""
    out = []
    for item in paragraphs or ():
        pieces = split_tts_text(item['text'], limit, whole_sentences=True) or [item['text']]
        out.extend(dict(item, text=piece) for piece in pieces)
    return out


_LETTER = re.compile(r"[^\W\d_]")


def has_letters(text) -> bool:
    """``text`` has at least one letter of any script (digits, punctuation and symbols are not letters)."""
    return bool(_LETTER.search(str(text or '')))


def join_letterless(items):
    """Clips with no letters (a chapter header "001", a "* * *" break) spoken together with the clip after them (the
    one before them at the end): a voice that picks its language from the text then keeps the surrounding text's
    language instead of guessing one from digits. The joined clip keeps the first clip's ``n``."""
    out, carry = [], None
    for item in items or ():
        if not has_letters(item['text']):
            carry = dict(item) if carry is None else dict(carry, text=f"{carry['text']}\n{item['text']}")
            continue
        if carry is not None:
            item = dict(item, n=carry['n'], text=f"{carry['text']}\n{item['text']}")
            carry = None
        out.append(item)
    if carry is not None:
        if out:
            out[-1] = dict(out[-1], text=f"{out[-1]['text']}\n{carry['text']}")
        else:
            out.append(carry)
    return out


def speaks_locally(setup) -> bool:
    """The voice computes on this computer (the local Halgakos voice, a ``koboldpull/`` KoboldCpp voice): read-aloud
    gives it whole sentences (:func:`sentence_clips`) so the first words play after one sentence."""
    setup = setup or {}
    return (str(setup.get('provider') or '').strip().lower() in TTS_PROVIDER_HALGAKOS_LOCAL
            or str(setup.get('model') or '').strip().lower().startswith('koboldpull/'))


def clip_cache_key(text, voice='', model='', provider='', endpoint='', reasoning=''):
    """The clip's cache name. ``reasoning``: Text to Speech Reasoning's signature ('' when it is off, which keeps the
    keys clips had before it), so clips spoken with and without directions never mix."""
    parts = (text, voice, model, provider, endpoint) + ((reasoning,) if reasoning else ())
    raw = '\x1f'.join(str(v or '') for v in parts)
    return hashlib.sha1(raw.encode('utf-8')).hexdigest()


def voice_takes_directions(config, client=None) -> bool:
    """The voice read-aloud speaks with takes a speaking direction (Text to Speech Reasoning): a ``koboldpull/``
    KoboldCpp voice (its ``instructions`` field) or an OpenAI-compatible ``/audio/speech`` route (``instructions``).
    The local Halgakos voice (Qwen3-TTS Base cloning a clip), Inworld, Gemini and Google Cloud take none.
    Decided like ``UnifiedClient._dispatch_tts_request_inner`` routes (see :func:`preferred_tts_audio_extension`)."""
    entry = _first_pool_entry(config)
    explicit_openai_endpoint = bool(str(os.getenv("OPENAI_TTS_ENDPOINT", "") or "").strip())
    custom = (os.getenv("USE_CUSTOM_OPENAI_ENDPOINT", "0") == "1"
              and bool(str(os.getenv("OPENAI_CUSTOM_BASE_URL", "") or "").strip()))
    if entry is not None:
        provider = str(entry.get('tts_provider') or os.getenv("TTS_PROVIDER", "") or '').lower().strip()
        model = str(entry.get('model') or getattr(client, "model", "") or '').lower().strip()
        key = str(entry.get('api_key') or '')
    else:
        provider = str(os.getenv("TTS_PROVIDER", "") or "").lower().strip()
        model = str(os.getenv("TTS_MODEL", "") or (config or {}).get('tts_model') or getattr(client, "model", "")
                    or "").lower().strip()
        key = str(getattr(client, "api_key", "") or (config or {}).get('api_key') or '')
    if model.startswith("koboldpull/"):
        return True
    if provider in TTS_PROVIDER_HALGAKOS_LOCAL:
        return False
    if provider in TTS_PROVIDER_INWORLD or model.startswith("inworld-"):
        return False
    if provider in _TTS_PROVIDER_GOOGLE_CLOUD or model.startswith(("google-tts", "google/cloud-tts")):
        return False
    if provider in TTS_PROVIDER_OPENAI:
        return True
    if provider in _TTS_PROVIDER_GEMINI or model.startswith(("gemini-", "models/gemini-")):
        return False
    google_key = key.startswith("AIza") or (entry is None and bool(
        os.getenv("GOOGLE_TTS_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")))
    if google_key and not explicit_openai_endpoint and not custom:
        return False
    return True


def resolve_tts_setup(config):
    """What read-aloud would use, for the "no provider / key set" message.

    ``{'ok': bool, 'source': 'pool'|'endpoint'|'key'|'', 'provider', 'voice', 'model', 'endpoint', 'error'}``."""
    config = config or {}
    keys = config.get('tts_keys') or []
    enabled = [k for k in keys if isinstance(k, dict) and k.get('enabled', True)]
    info = {'ok': False, 'source': '', 'provider': '', 'voice': str(config.get('tts_voice') or ''), 'model': '',
            'endpoint': str(config.get('openai_tts_endpoint') or ''), 'error': ''}
    if config.get('use_tts_keys') and enabled:
        first = enabled[0]
        info.update(ok=True, source='pool', provider=str(first.get('tts_provider') or ''),
                    model=str(first.get('model') or ''),
                    voice=str(first.get('tts_voice') or info['voice']),
                    endpoint=str(first.get('azure_endpoint') or info['endpoint']) if first.get('use_individual_endpoint') else info['endpoint'])
        return info
    if info['endpoint']:
        info.update(ok=True, source='endpoint')
        return info
    if str(config.get('api_key') or config.get('openai_api_key') or '').strip():
        info.update(ok=True, source='key')
        return info
    info['error'] = ("No text-to-speech provider is set. Add a key to the Audio / TTS key pool "
                     "(Inworld, an OpenAI-compatible or local server, Gemini or Google Cloud).")
    return info


class TtsQueue:
    """Paragraph playback order with prefetch and a clip cache.

    ``synth(text, out_path)`` writes one audio clip (e.g. ``client.text_to_speech``). ``clip(i)`` returns the
    clip path of paragraph ``i`` (0-based position in ``paragraphs``), generating it if needed; ``prefetch``
    starts the next ones in the background. Pure logic: the UI calls ``clip`` off its own thread."""

    def __init__(self, paragraphs, synth, cache_dir, *, voice='', model='', provider='', endpoint='',
                 ext='mp3', prefetch=1, workers=2):
        self.paragraphs = list(paragraphs or [])
        self.synth = synth
        self.cache_dir = cache_dir
        # Text to Speech Reasoning (tts_reasoning.Reasoner, set by make_live_synth when it is on and the voice takes
        # a direction): each clip's direction is asked for before it is spoken; its signature is in the clip key
        self.director = getattr(synth, 'director', None)
        if self.director is not None and not getattr(self.director, 'cache_dir', '') and cache_dir:
            try:
                self.director.cache_dir = cache_dir   # chapter directions kept beside the clips
            except Exception:
                pass
        self.key_parts = (voice, model, provider, endpoint, str(getattr(self.director, 'signature', '') or ''))
        self.ext = _safe_ext(ext)
        self.prefetch_count = max(0, int(prefetch))
        self.index = 0
        self.speed = 1.0
        self.cancelled = False
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix='tts-clip')
        self._futures = {}
        self._lock = threading.Lock()
        self.requests = 0

    # --- position
    def __len__(self):
        return len(self.paragraphs)

    @property
    def current(self):
        return self.paragraphs[self.index] if 0 <= self.index < len(self.paragraphs) else None

    def seek(self, index):
        self.index = max(0, min(int(index), max(len(self.paragraphs) - 1, 0)))
        return self.current

    def next(self):
        if self.index + 1 >= len(self.paragraphs):
            return None
        self.index += 1
        return self.current

    def prev(self):
        if self.index <= 0:
            return None
        self.index -= 1
        return self.current

    def set_speed(self, speed):
        try:
            self.speed = max(0.5, min(3.0, float(speed)))
        except (TypeError, ValueError):
            pass
        return self.speed

    # --- clips
    def clip_path(self, index):
        text = self.paragraphs[index]['text']
        key = clip_cache_key(text, *self.key_parts)
        return os.path.join(self.cache_dir, f"{key}.{self.ext}")

    def _cached(self, path):
        """The cached clip of ``path``'s key in any audio format (a provider may write another format than asked)."""
        base = os.path.splitext(path)[0]
        for ext in [self.ext] + sorted(AUDIO_EXTENSIONS - {self.ext}):
            candidate = f"{base}.{ext}"
            try:
                if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
                    return candidate
            except OSError:
                continue
        return ''

    def _generate(self, index):
        path = self.clip_path(index)
        found = self._cached(path)
        if found:
            return found
        if self.cancelled:
            raise RuntimeError('cancelled')
        os.makedirs(self.cache_dir, exist_ok=True)
        # the temp name keeps the audio extension: Gemini renames anything that is not .wav / .pcm
        tmp = f"{os.path.splitext(path)[0]}.{threading.get_ident()}.tmp.{self.ext}"
        got = tmp
        direction = self.direction(index)
        if self.cancelled:
            raise RuntimeError('cancelled')
        with self._lock:
            self.requests += 1
        try:
            text = self.paragraphs[index]['text']
            spoken = self.synth(text, tmp, instructions=direction) if direction else self.synth(text, tmp)
            got = _returned_path(spoken, tmp)
            real_ext = os.path.splitext(got)[1].lower().lstrip('.')
            if real_ext in AUDIO_EXTENSIONS and real_ext != self.ext:
                path = f"{os.path.splitext(path)[0]}.{real_ext}"
            os.replace(got, path)
            if self.director is not None:   # the direction is kept with the clip (a cached clip is not re-reasoned)
                try:
                    with open(f"{os.path.splitext(path)[0]}.direction.txt", 'w', encoding='utf-8') as handle:
                        handle.write(direction or '')
                except OSError:
                    pass
            return path
        finally:
            for leftover in {tmp, got}:
                try:
                    os.remove(leftover)
                except OSError:
                    pass

    def direction(self, index):
        """Clip ``index``'s speaking direction from Text to Speech Reasoning ('' without it or on a failure)."""
        if self.director is None:
            return ''
        try:
            return str(self.director.direction(self.paragraphs, index) or '')
        except Exception as exc:   # reading never stops for it
            print(f"⚠️ TTS reasoning failed, speaking without a direction: {exc}")
            return ''

    def _future(self, index):
        with self._lock:
            fut = self._futures.get(index)
            if fut is None or fut.cancelled() or (fut.done() and fut.exception() is not None):
                fut = self._pool.submit(self._generate, index)
                self._futures[index] = fut
            return fut

    def prefetch(self, from_index=None):
        base = self.index if from_index is None else from_index
        for i in range(base + 1, min(base + 1 + self.prefetch_count, len(self.paragraphs))):
            self._future(i)

    def clip(self, index=None, timeout=None):
        i = self.index if index is None else index
        path = self._future(i).result(timeout)
        self.prefetch(i)
        return path

    def cancel(self):
        self.cancelled = True
        with self._lock:
            for fut in self._futures.values():
                fut.cancel()
            self._futures = {i: f for i, f in self._futures.items() if not f.cancelled()}

    def close(self):
        self.cancel()
        self._pool.shutdown(wait=False)


# ---------------------------------------------------------------------------------------------
# Read-aloud controller (one playback core for the PySide6 reader and the Flet reader)
# ---------------------------------------------------------------------------------------------

READER_SPEEDS = (0.75, 1.0, 1.25, 1.5, 2.0)

READ_IDLE = 'idle'
READ_LOADING = 'loading'
READ_PLAYING = 'playing'
READ_PAUSED = 'paused'

_HELD_LOADING = object()

MODE_EMBEDDED = 'embedded'
MODE_LIVE = 'live'
MODE_EMPTY = 'empty'


def make_live_synth(config, output_dir='', formats=None):
    """``(synth, info)`` for live reading: ``synth(text, out_path)`` writes one clip through the Audio / TTS key pool.

    The pool is set up from ``config`` like the Audio output mode and Interactive Images narration do
    (``interactive_images_runner.configure_tts_key_pool`` / ``_default_client_factory``); ``info`` is
    :func:`resolve_tts_setup` (``info['ok']`` False: nothing to read with, ``info['error']`` says why).

    ``formats``: the clip formats the player can play (a lite build's OS player may play WAV only); a route whose
    format is not among them is asked for WAV instead (one paragraph is one request, so WAV needs no joining)."""
    config = dict(config or {})
    info = resolve_tts_setup(config)
    if not info['ok']:
        return None, info
    signature = _live_signature(config, output_dir, formats)
    with _LIVE_LOCK:
        cached = _LIVE_SYNTH.get(signature)
    if cached is not None:
        _log_reasoning_skipped(cached[1])   # the readers call this on every chapter load: one line per chapter
        return cached
    import interactive_images_runner as runner

    # only the Audio / TTS pool, and only when its keys changed: a running Interactive Images / Audio-mode job keeps
    # its pools' rotation and cooldown state (the readers call this on every chapter load)
    runner.configure_tts_key_pool(config, lambda *a, **k: None, only_if_changed=True)
    client = runner._default_client_factory('tts', runner.tts_model_for(config), config, output_dir)
    with runner._tts_environment(config):   # the config's TTS model / format count for the extension too
        ext = preferred_tts_audio_extension(config, client)
    if formats and ext not in formats and 'wav' in formats:
        ext = 'wav'
    info = dict(info, ext=ext)

    def synth(text, out_path, instructions=None):
        with runner._tts_environment(config):
            if instructions:   # Text to Speech Reasoning's speaking direction
                return client.text_to_speech(text, out_path, voice=None, audio_format=ext, instructions=instructions)
            return client.text_to_speech(text, out_path, voice=None, audio_format=ext)

    # Text to Speech Reasoning: only when it is on and this voice takes a direction (no request for the others)
    import tts_reasoning
    if tts_reasoning.enabled(config):
        with runner._tts_environment(config):
            takes = voice_takes_directions(config, client)
        synth.director = tts_reasoning.reasoner_for(config, takes_directions=takes, cache_dir=output_dir or '')
        info = dict(info, reasoning=bool(synth.director),
                    reasoning_skipped='' if takes else tts_reasoning.skipped_note(_voice_label(info)))
        _log_reasoning_skipped(info)

    if str(info.get('provider') or '').strip().lower() in TTS_PROVIDER_HALGAKOS_LOCAL:
        def cancel():   # the local voice computes in this process: Stop ends the clip it is generating
            import tts_voice_setup
            tts_voice_setup.local_voice_module().cancel()

        synth.cancel = cancel

    with _LIVE_LOCK:
        _LIVE_SYNTH.clear()   # one reader setup at a time: an older one is dropped
        _LIVE_SYNTH[signature] = (synth, info)
    return synth, info


def _voice_label(info):
    """The read-aloud voice as a short name for the Text to Speech Reasoning notes (its model, else provider)."""
    return str((info or {}).get('model') or (info or {}).get('provider') or '').strip()


def _log_reasoning_skipped(info):
    note = str((info or {}).get('reasoning_skipped') or '')
    if note:
        print(f"🧠 {note}")


def reasoning_voice_note(config):
    """'' when Text to Speech Reasoning would run with the read-aloud voice ``config`` sets up, else the note that
    this voice takes no speaking direction (the reader's toggle and Other Settings show it). Decided without a
    request, like :func:`make_live_synth`."""
    config = dict(config or {})
    info = resolve_tts_setup(config)
    if not info.get('ok'):
        return ''
    try:
        import interactive_images_runner as runner
        with runner._tts_environment(config):
            takes = voice_takes_directions(config)
    except Exception:
        takes = voice_takes_directions(config)
    if takes:
        return ''
    import tts_reasoning
    return tts_reasoning.skipped_note(_voice_label(info))


def _close_quietly(queue):
    try:
        queue.close()
    except Exception:
        pass


_LIVE_LOCK = threading.Lock()
_LIVE_SYNTH = {}
_LIVE_CONFIG_KEYS = ('use_tts_keys', 'tts_keys', 'tts_voice', 'tts_model', 'tts_audio_format', 'openai_tts_endpoint',
                     'api_key', 'openai_api_key', 'force_key_rotation', 'rotation_frequency')


def _live_signature(config, output_dir, formats=None):
    import json

    import tts_reasoning

    try:
        return json.dumps([str(output_dir or ''), sorted(formats or ()), tts_reasoning.signature(config)]
                          + [config.get(k) for k in _LIVE_CONFIG_KEYS],
                          sort_keys=True,
                          default=str)
    except Exception:
        return None


class ReadAloud:
    """Read-aloud state machine, UI-free. The UI supplies the player and shows what it is told.

    ``player`` is any object with ``play(path, rate)``, ``pause()``, ``resume()``, ``stop()``; the UI calls
    :meth:`clip_finished` when a clip ended. ``on_highlight(n)`` names the paragraph (its
    :func:`paragraphs_from_html` number) now read, ``on_state(state)`` the new state, ``on_error(message)`` a
    failure, ``on_end()`` the end of the chapter (auto-continue: load the next chapter and :meth:`start`).
    Callbacks may come from a worker thread: the UI marshals them to its own thread.

    A chapter with an embedded ``<audio>`` file plays that file; otherwise it is read live, paragraph by paragraph,
    with the next paragraphs generated ahead (:class:`TtsQueue`)."""

    def __init__(self, player, *, synth=None, setup=None, cache_dir='', on_highlight=None, on_state=None,
                 on_error=None, on_end=None, speed=1.0, prefetch=2, queue_factory=None):
        self.player = player
        self.synth = synth
        self.setup = setup or {}
        self.cache_dir = cache_dir
        self.on_highlight = on_highlight
        self.on_state = on_state
        self.on_error = on_error
        self.on_end = on_end
        self.speed = float(speed or 1.0)
        self.prefetch = prefetch
        self.queue_factory = queue_factory or TtsQueue
        self.state = READ_IDLE
        self.mode = MODE_EMPTY
        self.embedded = ''
        self.queue = None
        self.paragraphs = []
        self.html = ''
        self._ahead = None   # (html, queue): the next chapter's first clips, generated while this one ends
        self.generation = 0
        self._held = None   # paused before its clip was ready: _HELD_LOADING, then that clip's path
        self._thread_lock = threading.Lock()

    # --- loading
    def load(self, html, resolver=None):
        """Prepare a chapter; returns ``'embedded'`` / ``'live'`` / ``'empty'`` (nothing to read)."""
        self.stop()
        self._close_queue()
        self.html = html or ''
        self.embedded = embedded_audio_for(html, resolver) or ''
        self.paragraphs = paragraphs_from_html(html)
        if self.embedded:
            self.mode = MODE_EMBEDDED
        elif self.paragraphs:
            self.mode = MODE_LIVE
        else:
            self.mode = MODE_EMPTY
        return self.mode

    def configure(self, synth, setup, cache_dir=None):
        if synth is not self.synth:
            self.drop_ahead()
        self.synth, self.setup = synth, setup or {}
        if cache_dir is not None:
            self.cache_dir = cache_dir

    def _set_state(self, state):
        self.state = state
        if self.on_state:
            self.on_state(state)

    def _fail(self, message):
        self.generation += 1
        self._set_state(READ_IDLE)
        if self.on_error:
            self.on_error(str(message))

    def _close_queue(self):
        if self.queue is not None:
            try:
                self.queue.close()
            except Exception:
                pass
            self.queue = None

    def clip_items(self, paragraphs):
        """The clips read for ``paragraphs``: sentences for a voice computed here, letterless clips joined on."""
        items = list(paragraphs or ())
        if speaks_locally(self.setup):
            items = sentence_clips(items)
        return join_letterless(items)

    def _new_queue(self, items):
        setup = self.setup or {}
        queue = self.queue_factory(
            items, self.synth, self.cache_dir, voice=setup.get('voice', ''),
            model=setup.get('model', ''), provider=setup.get('provider', ''),
            endpoint=setup.get('endpoint', ''), ext=setup.get('ext', 'mp3'), prefetch=self.prefetch)
        queue.set_speed(self.speed)
        return queue

    def _ensure_queue(self):
        if self.queue is None:
            items = self.clip_items(self.paragraphs)
            ahead, self._ahead = self._ahead, None
            if (ahead is not None and ahead[0] == self.html and getattr(ahead[1], 'synth', None) is self.synth
                    and [i['text'] for i in getattr(ahead[1], 'paragraphs', ())] == [i['text'] for i in items]):
                self.queue = ahead[1]   # its first clips were generated while the chapter before ended
                self.queue.set_speed(self.speed)
            else:
                if ahead is not None:
                    _close_quietly(ahead[1])
                self.queue = self._new_queue(items)
        return self.queue

    def prefetch_chapter(self, html, resolver=None):
        """Generate the first clips of the chapter after this one (``html``) while this one's last clips play, so
        auto-continue goes on into it without a pause: that chapter's :meth:`start` takes them over. False when
        nothing is generated (no voice, embedded audio, no text, or already under way for that chapter)."""
        if self.synth is None or not html or self.mode != MODE_LIVE:
            return False
        ahead = self._ahead
        if ahead is not None and ahead[0] == html:
            return False
        if embedded_audio_for(html, resolver):
            return False
        items = self.clip_items(paragraphs_from_html(html))
        if not items:
            return False
        self.drop_ahead()
        queue = self._new_queue(items)
        queue.prefetch(-1)   # clips 0 .. prefetch-1
        self._ahead = (html, queue)
        return True

    def drop_ahead(self):
        """Forget (and stop) the next chapter's clips generated ahead."""
        ahead, self._ahead = self._ahead, None
        if ahead is not None:
            _close_quietly(ahead[1])

    # --- transport
    def start(self, paragraph=None):
        """Play from the start, or from paragraph number ``paragraph`` (live reading)."""
        if self.mode == MODE_EMPTY:
            return self._fail('There is no text to read in this chapter.')
        self.generation += 1
        if self.mode == MODE_EMBEDDED:
            self._set_state(READ_PLAYING)
            self.player.play(self.embedded, self.speed)
            return None
        if self.synth is None:
            return self._fail((self.setup or {}).get('error') or
                              'No text-to-speech provider is set. Add a key to the Audio / TTS key pool.')
        queue = self._ensure_queue()
        queue.cancelled = False
        if paragraph is not None:
            self._seek_number(paragraph)
        else:
            queue.seek(0)
        self._play_current()
        return None

    def current_number(self):
        """The paragraph number (:func:`paragraphs_from_html`) of the clip being read, or None."""
        item = getattr(self.queue, 'current', None) if self.queue is not None else None
        return item.get('n') if isinstance(item, dict) else None

    def _seek_number(self, number):
        items = getattr(self.queue, 'paragraphs', None) or self.paragraphs   # the queue's clips (pieces, local voice)
        for i, item in enumerate(items):
            if item['n'] >= number:
                self.queue.seek(i)
                return
        self.queue.seek(len(items) - 1)

    def _play_current(self):
        queue = self.queue
        index = queue.index
        gen = self.generation = self.generation + 1
        self._held = None
        self._set_state(READ_LOADING)
        item = queue.current
        if item is not None and self.on_highlight:
            self.on_highlight(item['n'])

        def work():
            try:
                path = queue.clip(index)
            except Exception as exc:
                if gen == self.generation:
                    stopped = next((e for e in (exc, exc.__cause__, exc.__context__)
                                    if e is not None and type(e).__name__ == 'Cancelled'), None)
                    self._fail(str(stopped) if stopped is not None else f"Text-to-speech failed: {exc}")
                return
            with self._thread_lock:
                if gen != self.generation or queue is not self.queue:
                    return
                if self.state == READ_PAUSED:   # paused while it was generated: it plays on resume
                    self._held = path
                    return
                self.state = READ_PLAYING
            self._set_state(READ_PLAYING)
            self.player.play(path, self.speed)

        threading.Thread(target=work, name='tts-read', daemon=True).start()

    def pause(self):
        """Pause the clip, or (while the next clip is generated) hold it: it plays when reading resumes."""
        with self._thread_lock:
            holding = self.state == READ_LOADING
            if holding:
                self._held = _HELD_LOADING
                self.state = READ_PAUSED
        if holding:
            self._set_state(READ_PAUSED)
            return
        if self.state == READ_PLAYING:
            self._held = None
            self.player.pause()
            self._set_state(READ_PAUSED)

    def resume(self):
        with self._thread_lock:
            if self.state != READ_PAUSED:
                return
            held, self._held = self._held, None
            if held is _HELD_LOADING:   # still being generated: it plays when it is ready
                self.state = READ_LOADING
        if held is _HELD_LOADING:
            self._set_state(READ_LOADING)
            return
        if held:
            self._set_state(READ_PLAYING)
            self.player.play(held, self.speed)
            return
        self.player.resume()
        self._set_state(READ_PLAYING)

    def toggle(self):
        if self.state in (READ_PLAYING, READ_LOADING):
            self.pause()
        elif self.state == READ_PAUSED:
            self.resume()
        elif self.state == READ_IDLE:
            self.start()

    def stop(self):
        self.generation += 1
        self._held = None
        if self.queue is not None:
            self.queue.cancelled = True
            cancel = getattr(self.synth, 'cancel', None)   # a synth that computes here stops the clip it is on
            if cancel is not None:
                try:
                    cancel()
                except Exception:
                    pass
            self._close_queue()   # start() builds a fresh queue: no cancelled prefetch carries over
        if self.state != READ_IDLE:
            try:
                self.player.stop()
            except Exception:
                pass
            self._set_state(READ_IDLE)

    def close(self):
        self.stop()
        self._close_queue()
        self.drop_ahead()

    def next_paragraph(self):
        if self.mode != MODE_LIVE or self.queue is None or self.state == READ_IDLE:
            return False
        if self.queue.next() is None:
            return False
        self.player.stop()
        self._play_current()
        return True

    def prev_paragraph(self):
        if self.mode != MODE_LIVE or self.queue is None or self.state == READ_IDLE:
            return False
        if self.queue.prev() is None:
            return False
        self.player.stop()
        self._play_current()
        return True

    def set_speed(self, speed):
        try:
            self.speed = max(0.5, min(3.0, float(speed)))
        except (TypeError, ValueError):
            return self.speed
        if self.queue is not None:
            self.queue.set_speed(self.speed)
        return self.speed

    def clip_finished(self):
        """The player reached the end of its clip: the next paragraph, or the end of the chapter."""
        if self.state not in (READ_PLAYING, READ_LOADING):
            return
        if self.mode == MODE_LIVE and self.queue is not None and self.queue.next() is not None:
            self._play_current()
            return
        self.generation += 1
        self._close_queue()
        self._set_state(READ_IDLE)
        if self.on_end:
            self.on_end()
