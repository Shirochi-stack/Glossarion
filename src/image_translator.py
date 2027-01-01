"""
Image Translation Module for EPUB Translator
Handles detection, extraction, and translation of images containing text
Includes support for web novel images and watermark handling
"""

from safe_image import open_image

import os
import html
import json
import base64
import zipfile
import hashlib
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import io
from typing import List, Dict, Optional, Tuple
import re
from bs4 import BeautifulSoup
import logging
import time
import request_schedule
import queue
import threading
import uuid
import sys
import unicodedata
from contextlib import contextmanager
from difflib import SequenceMatcher

#: Vision OCR request budget of the current scheduler worker thread (ImageTranslator.vision_ocr_worker).
_VISION_OCR_WORKER_BUDGET = threading.local()

# OpenCV availability check
try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
import numpy as np
from unified_api_client import UnifiedClient, UnifiedClientError

logger = logging.getLogger(__name__)

_FORCE_CANCEL_LOCK = threading.Lock()
_FORCE_CANCEL_LAST_TS = 0.0


def _force_cancel_active_requests(client=None):
    """Best-effort immediate cancellation without letting many workers stampede."""
    global _FORCE_CANCEL_LAST_TS
    try:
        if client is not None and hasattr(client, 'cancel_current_operation'):
            client.cancel_current_operation()
    except Exception:
        pass

    now = time.time()
    try:
        with _FORCE_CANCEL_LOCK:
            if now - _FORCE_CANCEL_LAST_TS < 0.75:
                return
            _FORCE_CANCEL_LAST_TS = now
    except Exception:
        pass

    try:
        UnifiedClient.hard_cancel_all()
    except Exception:
        pass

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

STALE_VISION_OCR_PROMPT_MARKERS = (
    "Preserve the original line breaks as faithfully as possible",
    "do not collapse separate visual lines into one paragraph",
    "Return only the base source text. Preserve paragraph breaks and intentional textual layout",
    "otherwise not a page of readable story text",
    "headings with #",
    "Do not convert titles, centered text, chapter names, large text, or standalone numbers into Markdown headings",
    "Do not add # unless a # character is visibly present in the image",
    "If any readable text is present, output it",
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

DEFAULT_VISION_OCR_OVERLAP_INSTRUCTION = (
    "Remove OCR-only duplicated text caused by the overlapping pixels between adjacent image chunks."
)

DEFAULT_VISION_OCR_TRANSLATION_USER_PROMPT = (
    "{context}\n\n"
    "Translate the following Markdown OCR text according to the system prompt. "
    "Return only the translated text. Preserve the Markdown paragraph, heading, list, table, blockquote, emphasis, and line-break structure.\n\n"
    "<OCR_TEXT>\n{ocr_text}\n</OCR_TEXT>"
)


def _apply_direct_text_message_overrides(messages):
    """Attach Direct Text's scoped profile/instruction to image API requests."""
    try:
        from TransateKRtoEN import _apply_direct_text_prompt_overrides_to_messages
        return _apply_direct_text_prompt_overrides_to_messages(messages)
    except Exception:
        return messages

def requires_cv2(func):
    """Decorator to skip methods that require OpenCV"""
    def wrapper(self, *args, **kwargs):
        if not CV2_AVAILABLE:
            # Return sensible defaults based on the function
            if func.__name__ == '_detect_watermark_pattern':
                return False, None
            elif func.__name__ in ['_remove_periodic_watermark', 
                                  '_adaptive_histogram_equalization',
                                  '_bilateral_filter',
                                  '_enhance_text_regions']:
                # Return the image array unchanged
                return args[0] if args else None
            else:
                return None
        return func(self, *args, **kwargs)
    return wrapper
    
def send_image_with_interrupt(client, messages, image_data, temperature, max_tokens, stop_check_fn, chunk_timeout=None, context='image_translation', chapter_context=None, before_send_callback=None):
    """Send image API request with interrupt capability and timeout retry"""
    import queue
    import threading
    from unified_api_client import UnifiedClientError
    
    result_queue = queue.Queue()
    
    def api_call():
        try:
            if chapter_context and hasattr(client, 'set_chapter_context'):
                try:
                    client.set_chapter_context(
                        chapter=chapter_context.get('chapter'),
                        chunk=chapter_context.get('chunk'),
                        total_chunks=chapter_context.get('total_chunks'),
                        merged_chapters=chapter_context.get('merged_chapters'),
                    )
                except Exception:
                    pass
            if callable(before_send_callback) and hasattr(client, "_get_thread_local_client"):
                try:
                    tls = client._get_thread_local_client()
                    tls.pre_api_call_callback = before_send_callback
                except Exception:
                    before_send_callback()
            start_time = time.time()
            queue_wait_start = request_schedule.thread_wait_seconds()
            result = client.send_image(messages, image_data, temperature=temperature, 
                                     max_tokens=max_tokens, context=context)
            # ⏳ Request Queue waits inside the client do not count as API time
            elapsed = time.time() - start_time - (request_schedule.thread_wait_seconds() - queue_wait_start)
            result_queue.put((result, elapsed))
        except Exception as e:
            result_queue.put(e)
    
    api_thread = threading.Thread(target=api_call)
    api_thread.daemon = True
    api_thread.start()
    
    # Respect caller-provided timeout; if None, wait indefinitely
    timeout = chunk_timeout
    check_interval = 0.5
    elapsed = 0

    def _force_cancel():
        _force_cancel_active_requests(client)

    def _should_interrupt_wait():
        # Graceful stop lets in-flight API calls finish; immediate stop sets
        # TRANSLATION_CANCELLED and should abort the wait promptly.
        if _force_stop_requested(stop_check_fn):
            _force_cancel()
            return True
        return False
    
    while True:
        try:
            result = result_queue.get(timeout=check_interval)
            if _stop_new_vision_work_requested(stop_check_fn):
                if _force_stop_requested(stop_check_fn):
                    _force_cancel()
                raise UnifiedClientError("Image translation stopped by user", error_type="cancelled")
            if isinstance(result, Exception):
                raise result
            if isinstance(result, tuple):
                api_result, api_time = result
                # Check if it took too long
                if chunk_timeout is not None and api_time > chunk_timeout:
                    raise UnifiedClientError(f"Image API call took {api_time:.1f}s (timeout: {chunk_timeout}s)")
                return api_result
            return result
        except queue.Empty:
            if _should_interrupt_wait():
                raise UnifiedClientError("Image translation stopped by user", error_type="cancelled")
            if not request_schedule.is_thread_waiting(api_thread):  # never count a Request Queue wait
                elapsed += check_interval
            if chunk_timeout is not None and elapsed >= chunk_timeout:
                raise UnifiedClientError(f"Image API call timed out after {chunk_timeout} seconds")

def _clear_vision_key_context_for_text_request(client, context):
    """Prevent Vision-key pool state from leaking into normal text/glossary calls."""
    if context in ('vision_ocr', 'image_ocr', 'image_scan'):
        return
    try:
        from unified_api_client import UnifiedClient
        vision_pool = getattr(UnifiedClient, '_qa_scan_key_pool', None)
        if vision_pool is not None and getattr(client, '_api_key_pool', None) is vision_pool:
            if '_api_key_pool' in getattr(client, '__dict__', {}):
                del client.__dict__['_api_key_pool']
            try:
                client._multi_key_mode = bool(getattr(client, 'use_multi_keys', client._multi_key_mode))
            except Exception:
                pass
        try:
            if vision_pool and hasattr(vision_pool, 'release_thread_assignment'):
                vision_pool.release_thread_assignment()
        except Exception:
            pass
    except Exception:
        pass


def _force_stop_requested(stop_check_fn=None) -> bool:
    """Return True only for immediate/force stop requests."""
    if os.environ.get("TRANSLATION_CANCELLED") == "1":
        return True
    if os.environ.get("GRACEFUL_STOP") == "1":
        return False
    return bool(stop_check_fn and stop_check_fn())


def _graceful_stop_requested() -> bool:
    return os.environ.get("GRACEFUL_STOP") == "1" and os.environ.get("TRANSLATION_CANCELLED") != "1"


def _wait_for_chunks_enabled() -> bool:
    return os.environ.get("WAIT_FOR_CHUNKS") == "1"


def _stop_new_vision_work_requested(stop_check_fn=None) -> bool:
    """Return True when Vision OCR should avoid starting another API request."""
    if _force_stop_requested(stop_check_fn):
        return True
    return _graceful_stop_requested() and not _wait_for_chunks_enabled()


def send_text_with_interrupt(client, messages, temperature, max_tokens, stop_check_fn, chunk_timeout=None, context='translation', chapter_context=None, before_send_callback=None):
    """Send text API request with graceful/force stop behavior matching image calls."""
    import queue
    import threading
    from unified_api_client import UnifiedClient, UnifiedClientError

    result_queue = queue.Queue()

    def api_call():
        try:
            if chapter_context and hasattr(client, 'set_chapter_context'):
                try:
                    client.set_chapter_context(
                        chapter=chapter_context.get('chapter'),
                        chunk=chapter_context.get('chunk'),
                        total_chunks=chapter_context.get('total_chunks'),
                        merged_chapters=chapter_context.get('merged_chapters'),
                    )
                except Exception:
                    pass
            _clear_vision_key_context_for_text_request(client, context)
            if callable(before_send_callback) and hasattr(client, "_get_thread_local_client"):
                try:
                    tls = client._get_thread_local_client()
                    tls.pre_api_call_callback = before_send_callback
                except Exception:
                    before_send_callback()
            start_time = time.time()
            queue_wait_start = request_schedule.thread_wait_seconds()
            result = client.send(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                context=context,
            )
            # ⏳ Request Queue waits inside the client do not count as API time
            elapsed = time.time() - start_time - (request_schedule.thread_wait_seconds() - queue_wait_start)
            result_queue.put((result, elapsed))
        except Exception as e:
            result_queue.put(e)

    api_thread = threading.Thread(target=api_call)
    api_thread.daemon = True
    api_thread.start()

    check_interval = 0.5
    elapsed = 0

    def _force_cancel():
        _force_cancel_active_requests(client)

    def _should_interrupt_wait():
        if _force_stop_requested(stop_check_fn):
            _force_cancel()
            return True
        return False

    while True:
        try:
            result = result_queue.get(timeout=check_interval)
            if isinstance(result, Exception):
                raise result
            if isinstance(result, tuple):
                api_result, api_time = result
                if chunk_timeout is not None and api_time > chunk_timeout:
                    raise UnifiedClientError(f"Text API call took {api_time:.1f}s (timeout: {chunk_timeout}s)")
                return api_result
            return result
        except queue.Empty:
            if _should_interrupt_wait():
                raise UnifiedClientError("Text translation stopped by user", error_type="cancelled")
            if not request_schedule.is_thread_waiting(api_thread):  # never count a Request Queue wait
                elapsed += check_interval
            if chunk_timeout is not None and elapsed >= chunk_timeout:
                raise UnifiedClientError(f"Text API call timed out after {chunk_timeout} seconds")


def _extract_text_response_and_finish_reason(response):
    """Return (text, finish_reason) for the response shapes used by UnifiedClient."""
    finish_reason = None
    raw_response = response
    if isinstance(response, tuple):
        raw_response = response[0] if len(response) > 0 else None
        finish_reason = response[1] if len(response) > 1 else None

    if finish_reason is None and hasattr(raw_response, 'finish_reason'):
        finish_reason = getattr(raw_response, 'finish_reason', None)

    if hasattr(raw_response, 'content'):
        raw = raw_response.content
    elif hasattr(raw_response, 'text'):
        raw = raw_response.text
    elif raw_response is None:
        raw = ""
    else:
        raw = str(raw_response)

    return raw or "", finish_reason


def _bad_vision_glossary_finish_reason(finish_reason):
    """Normalize API finish reasons that should fail Vision glossary progress rows."""
    reason = str(finish_reason or "").strip().lower()
    if not reason:
        return None
    reason = reason.rsplit(".", 1)[-1]
    bad_reasons = {
        "length",
        "max_tokens",
        "max_length",
        "stop_sequence_limit",
        "truncated",
        "incomplete",
        "content_filter",
        "prohibited_content",
        "blocked",
        "safety",
        "recitation",
        "error",
        "other_error",
        "malformed_function_call",
        "timeout",
        "cancelled",
        "canceled",
        "graceful_stop",
    }
    return reason if reason in bad_reasons else None


def _image_glossary_response_text(response):
    """The text of a glossary API response (tuple, object with ``content`` or a string)."""
    text, _finish_reason = _extract_text_response_and_finish_reason(response)
    return text


def split_tall_image_for_glossary(image_path, log=print):
    """Cut a tall image into PNG chunks the way image translation cuts it (ImageChunkPlanner).

    Returns ``((width, height), chunk_ranges, chunks_base64)``. An image no taller than
    IMAGE_CHUNK_HEIGHT gives no chunks (it is sent whole), and so does one that cannot be read or
    split (logged): only the split is guarded, an API error is never answered by sending again.
    """
    planner = ImageChunkPlanner()
    size = (0, 0)
    chunk_ranges = []
    chunks_base64 = []
    try:
        with open_image(image_path) as img:
            width, height = size = img.size
            if height > planner.chunk_height:
                if img.mode not in ('RGB', 'RGBA'):
                    img = img.convert('RGB')
                planner._suppress_image_detail_logs = True
                chunk_ranges = planner._image_chunk_ranges(height, img)
                chunks_base64 = [
                    base64.b64encode(planner._image_to_bytes(img.crop((0, start_y, width, end_y)), format='PNG')).decode('utf-8')
                    for start_y, end_y in chunk_ranges
                ]
    except Exception as e:
        log(f"      ⚠️ Could not split the image into chunks ({e}); sending it whole")
        chunks_base64 = []
    return size, chunk_ranges, chunks_base64


def image_glossary_content(prompt, image_urls):
    """The user content of an image glossary request: the prompt text, then one image_url part per data URL."""
    content = [{"type": "text", "text": prompt}] if prompt else []
    content.extend({"type": "image_url", "image_url": {"url": url}} for url in image_urls)
    return content


def image_glossary_page_parts(image_path, log=print):
    """The images of one page for a multi-page glossary request: ``[(label, data URL)]``.

    Encoded the way the image glossary path sends them: a page no taller than IMAGE_CHUNK_HEIGHT is
    the file's own bytes (a PNG / JPEG / WebP / GIF file; another format is converted to PNG), a
    taller page its PNG chunks (split_tall_image_for_glossary). A page that cannot be read gives no
    images (logged).
    """
    _size, chunk_ranges, chunks_base64 = split_tall_image_for_glossary(image_path, log=log)
    if len(chunks_base64) > 1:
        return [
            (f"chunk {index}/{len(chunks_base64)} (y: {start_y}-{end_y})", "data:image/png;base64," + chunk_base64)
            for index, ((start_y, end_y), chunk_base64) in enumerate(zip(chunk_ranges, chunks_base64), start=1)
        ]
    try:
        with open_image(image_path) as img:
            width, height = img.size
            mime = 'image/' + str(img.format or '').lower()
            if mime in ('image/png', 'image/jpeg', 'image/webp', 'image/gif'):
                with open(image_path, 'rb') as f:
                    data = f.read()
            else:
                mime = 'image/png'
                planner = ImageChunkPlanner()
                planner._suppress_image_detail_logs = True
                data = planner._image_to_bytes(img if img.mode in ('RGB', 'RGBA') else img.convert('RGB'), format='PNG')
    except Exception as e:
        log(f"      ⚠️ Could not read the page image {os.path.basename(str(image_path))} ({e}); sending its text only")
        return []
    return [(f"whole page ({width}x{height})", f"data:{mime};base64," + base64.b64encode(data).decode('utf-8'))]


#: Provider answers that mean the model / route takes no image input (lower case).
_IMAGE_INPUT_UNSUPPORTED_PATTERNS = (
    re.compile(r"(not|n't|un)\s*support\w*\W+(\w+\W+){0,3}?(image|vision|multi-?modal)"),
    re.compile(r"(image|vision|multi-?modal)\w*\W+(\w+\W+){0,4}?(is |are )?(not|un)\s*support"),
    re.compile(r"image_url\W+(\w+\W+){0,3}?only supported"),
    re.compile(r"no endpoints found that support image"),
    re.compile(r"not a (vision|multi-?modal) model"),
    re.compile(r"missing data required for image input"),
)


def is_image_input_unsupported_error(error):
    """True when an API error says the model or route cannot take images (vs. any other failure)."""
    text = str(error or '').lower()
    return any(pattern.search(text) for pattern in _IMAGE_INPUT_UNSUPPORTED_PATTERNS)


def send_image_glossary_request(send_fn, messages, image_path, image_base64, log=print, stop_check=None,
                                history_path=None):
    """Send the glossary request for one image, chunking a tall image the way translation does.

    ``send_fn(messages, image_base64)`` makes one API call (the glossary pipeline passes its
    interruptible ``_call_api_with_interrupt``). An image no taller than IMAGE_CHUNK_HEIGHT is
    one request with the whole file, unchanged. A taller one is cut with the image translator's
    chunk ranges (ImageChunkPlanner): with SINGLE_API_IMAGE_CHUNKS=1 every chunk goes in one
    request, as the translator's single-API mode sends them, and that response is returned as is;
    otherwise each chunk is its own request, the entries of all chunks are merged and
    de-duplicated (skip_duplicate_entries) and returned as a JSON array. A chunk without
    entities (empty answer, header-only CSV, empty list) adds nothing; it is not a failure.
    An immediate stop (``stop_check()``) ends the image before its next chunk request; a graceful
    stop lets the image finish, since glossary progress is kept per image.
    ``history_path``: the glossary whose diff history records that chunk merge's dedup pass.
    """
    (width, height), chunk_ranges, chunks_base64 = split_tall_image_for_glossary(image_path, log=log)
    if len(chunks_base64) <= 1:
        return send_fn(messages, image_base64)

    num_chunks = len(chunks_base64)
    prompt = messages[-1].get("content", "") if messages else ""
    if os.getenv("SINGLE_API_IMAGE_CHUNKS", "1") == "1":
        log(f"      \U0001f4d0 Tall image ({width}x{height}): sending {num_chunks} chunks in one request")
        content = image_glossary_content(prompt, ["data:image/png;base64," + chunk_base64 for chunk_base64 in chunks_base64])
        multi_messages = list(messages[:-1]) + [{"role": "user", "content": content}]
        return send_fn(multi_messages, None)

    log(f"      \U0001f4d0 Tall image ({width}x{height}): extracting from {num_chunks} chunks")
    from extract_glossary_from_epub import parse_api_response, skip_duplicate_entries

    entries = []
    import glossary_history  # each chunk is its own diff history version (when tracking is on)
    chunk_history = glossary_history.glossary_file_for(history_path) if history_path else None
    if chunk_history and not glossary_history.dedup_tracking(chunk_history):
        chunk_history = None
    for index, chunk_base64 in enumerate(chunks_base64, start=1):
        if index > 1 and _force_stop_requested(stop_check):
            raise UnifiedClientError("Glossary extraction stopped by user")
        start_y, end_y = chunk_ranges[index - 1]
        log(f"      \U0001f9e9 Chunk {index}/{num_chunks} (y: {start_y}-{end_y})")
        chunk_text = _image_glossary_response_text(send_fn(messages, chunk_base64)).strip()
        chunk_entries = [
            entry for entry in (parse_api_response(chunk_text) if chunk_text else [])
            if isinstance(entry, dict) and str(entry.get('raw_name') or '').strip()
        ]
        if not chunk_entries:
            log(f"      \u2139\ufe0f Chunk {index}/{num_chunks}: no entries")
        if chunk_history:
            glossary_history.record_dedup(
                chunk_history, list(entries), entries + chunk_entries, operation="dedup_image_glossary",
                context=(f"Image glossary – {os.path.basename(image_path)} chunk {index}/{num_chunks} "
                         f"({len(chunk_entries)} entries)"),
                chunk=f"{index}/{num_chunks}")
        entries.extend(chunk_entries)
    merged = skip_duplicate_entries(
        entries, history_operation="dedup_image_glossary", history_path=history_path,
        history_context=(f"Image glossary – {os.path.basename(image_path)} chunk merge dedup "
                         f"({num_chunks} chunks)")) if len(entries) > 1 else entries
    log(f"      \U0001f517 Merged {len(entries)} chunk entries into {len(merged)} unique entries")
    return json.dumps(merged, ensure_ascii=False)


class ImageChunkPlanner:
    """Tall-image chunk planning shared by image translation and image glossary extraction.

    Reads the image-translation chunk settings: IMAGE_CHUNK_HEIGHT, IMAGE_CHUNK_OVERLAP_PERCENT,
    IMAGE_CHUNK_MIN_OVERLAP_PIXELS, IMAGE_SMART_CHUNKING (and PNG_COMPRESSION for the chunk bytes).
    ImageTranslator sets ``chunk_height`` in its own ``__init__``.
    """

    def __init__(self, chunk_height=None):
        if chunk_height is None:
            chunk_height = os.getenv("IMAGE_CHUNK_HEIGHT", "2000")
        self.chunk_height = int(chunk_height)

    def _image_to_bytes(self, img, format='PNG', quality=None):
            """Convert PIL Image to bytes with various format options"""
            img_bytes = io.BytesIO()
            
            if format == 'WEBP':
                # WebP is much better for manga/text images
                # Ensure RGB mode for WebP (no RGBA in some cases)
                if img.mode == 'RGBA' and not os.getenv("PRESERVE_TRANSPARENCY", "0") == "1":
                    # Create white background
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    background.paste(img, mask=img.split()[3])
                    img = background
                elif img.mode not in ['RGB', 'L', 'RGBA']:
                    img = img.convert('RGB')
                    
                if quality:
                    img.save(img_bytes, format='WEBP', quality=quality, method=6)
                else:
                    img.save(img_bytes, format='WEBP', lossless=True)
            elif format == 'JPEG':
                # JPEG doesn't support transparency, so convert RGBA to RGB
                if img.mode == 'RGBA':
                    # Create white background
                    background = Image.new('RGB', img.size, (255, 255, 255))
                    background.paste(img, mask=img.split()[3])
                    img = background
                elif img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Save as JPEG with specified quality
                if quality:
                    img.save(img_bytes, format='JPEG', quality=quality, optimize=True, 
                            progressive=os.getenv("PROGRESSIVE_ENCODING", "1") == "1")
                else:
                    img.save(img_bytes, format='JPEG', quality=85, optimize=True)
            elif format == 'GIF':
                # GIF format handling
                if img.mode not in ('P', 'L'):
                    # Convert to palette mode for GIF
                    img = img.quantize(colors=256, method=2)  # MEDIANCUT method
                
                # Save as GIF
                img.save(img_bytes, format='GIF', optimize=True)
            else:
                # Default PNG format
                compress_level = int(os.getenv("PNG_COMPRESSION", "6"))
                img.save(img_bytes, format='PNG', compress_level=compress_level, optimize=True)
            
            img_bytes.seek(0)
            data = img_bytes.read()
            
            # Log the size for debugging
            size_kb = len(data) / 1024
            if size_kb > 0 and not getattr(self, "_suppress_image_detail_logs", False):  # Log if file is over 0kb
                print(f"   💾 Image Chunk Size: {size_kb:.1f}KB ")
            
            return data

    def _image_chunk_overlap_pixels(self) -> int:
        try:
            overlap_percentage = float(os.getenv('IMAGE_CHUNK_OVERLAP_PERCENT', '3'))
            chunk_height = max(1, int(self.chunk_height))
            overlap = max(0, int(chunk_height * (overlap_percentage / 100)))
            min_overlap = max(0, int(os.getenv('IMAGE_CHUNK_MIN_OVERLAP_PIXELS', '80')))
            if min_overlap:
                overlap = max(overlap, min_overlap)
            return min(overlap, chunk_height - 1)
        except Exception:
            return 100

    def _smart_image_chunking_enabled(self) -> bool:
        return os.getenv("IMAGE_SMART_CHUNKING", "1").strip().lower() in ("1", "true", "yes", "on")

    def _smart_row_foreground_counts(self, img) -> List[int]:
        """Count likely foreground/text pixels per row, alpha-aware when possible."""
        try:
            import numpy as _np
            rgba = img.convert("RGBA")
            arr = _np.asarray(rgba)
            rgb = arr[:, :, :3].astype(_np.int16)
            alpha = arr[:, :, 3]

            if alpha.max() > alpha.min():
                visible = alpha > 16
                if visible.any():
                    return visible.sum(axis=1).astype(int).tolist()

            gray = _np.asarray(img.convert("L")).astype(_np.int16)
            sample = gray.reshape(-1)
            low = float(_np.percentile(sample, 5))
            high = float(_np.percentile(sample, 95))
            median_value = float(_np.median(sample))
            contrast = high - low

            if contrast < 18:
                # Very low contrast page; no reliable whitespace map.
                return [img.width] * img.height

            if median_value >= 128:
                # Light page: foreground is dark ink.
                threshold = min(245.0, low + max(25.0, contrast * 0.35))
                foreground = gray <= threshold
            else:
                # Dark page: foreground is light ink.
                threshold = max(10.0, high - max(25.0, contrast * 0.35))
                foreground = gray >= threshold

            return foreground.sum(axis=1).astype(int).tolist()
        except Exception:
            gray = img.convert("L")
            width, height = gray.size
            data = gray.tobytes()
            counts = []
            for y in range(height):
                row = data[y * width:(y + 1) * width]
                counts.append(sum(1 for value in row if value < 220))
            return counts

    def _smart_image_chunk_ranges(self, img, height: int) -> List[Tuple[int, int]]:
        """Return chunk ranges whose cuts land near low-foreground whitespace gaps."""
        try:
            target_height = max(1, int(self.chunk_height))
        except Exception:
            target_height = 1200
        try:
            min_chunk_height = max(1, int(os.getenv("IMAGE_SMART_CHUNK_MIN_HEIGHT", "600")))
        except Exception:
            min_chunk_height = 600
        min_chunk_height = min(min_chunk_height, target_height)
        try:
            max_foreground_ratio = float(os.getenv("IMAGE_SMART_CHUNK_MAX_FOREGROUND_RATIO", "0.01"))
        except Exception:
            max_foreground_ratio = 0.01
        try:
            min_gap_rows = max(1, int(os.getenv("IMAGE_SMART_CHUNK_MIN_GAP_ROWS", "12")))
        except Exception:
            min_gap_rows = 12
        try:
            cut_padding_rows = max(0, int(os.getenv("IMAGE_SMART_CHUNK_CUT_PADDING_ROWS", "4")))
        except Exception:
            cut_padding_rows = 4

        width, actual_height = img.size
        height = min(height, actual_height)
        if height <= target_height:
            return [(0, height)]

        foreground_counts = self._smart_row_foreground_counts(img)[:height]
        max_foreground_pixels = max(0, int(width * max_foreground_ratio))
        candidates = []
        in_gap = False
        gap_start = 0

        for y, foreground_count in enumerate(foreground_counts):
            if foreground_count <= max_foreground_pixels:
                if not in_gap:
                    in_gap = True
                    gap_start = y
            elif in_gap:
                if y - gap_start >= min_gap_rows:
                    candidates.append((gap_start + y) // 2)
                in_gap = False

        if in_gap and height - gap_start >= min_gap_rows:
            candidates.append((gap_start + height) // 2)

        cuts = []
        last = 0
        while last + target_height < height:
            target = last + target_height
            min_next = last + min_chunk_height
            reachable = [c for c in candidates if c > min_next]
            if not reachable:
                break
            best = min(
                reachable,
                key=lambda c: (
                    abs(c - target),
                    max(foreground_counts[max(0, c - cut_padding_rows):min(height, c + cut_padding_rows + 1)] or [width]),
                ),
            )
            if best >= height:
                break
            cuts.append(best)
            last = best

        if not cuts:
            return []

        ranges = list(zip([0] + cuts, cuts + [height]))
        for cut in cuts:
            start = max(0, cut - cut_padding_rows)
            end = min(height, cut + cut_padding_rows + 1)
            if any(count > max_foreground_pixels for count in foreground_counts[start:end]):
                return []

        # A single huge whitespace-picked chunk is usually a bad cut; keep the
        # older overlap splitter as the fallback for dense or dark pages.
        max_reasonable_height = max(target_height * 2, target_height + min_chunk_height)
        if any((end_y - start_y) > max_reasonable_height for start_y, end_y in ranges):
            return []
        return ranges

    def _image_chunk_ranges(self, height: int, img=None) -> List[Tuple[int, int]]:
        """Return tall-image chunk ranges with overlap and a hard max chunk height."""
        try:
            chunk_height = max(1, int(self.chunk_height))
        except Exception:
            chunk_height = 2000
        try:
            height = max(0, int(height))
        except Exception:
            height = 0
        if height <= 0:
            return []

        if img is not None and self._smart_image_chunking_enabled():
            try:
                smart_ranges = self._smart_image_chunk_ranges(img, height)
                if smart_ranges:
                    return smart_ranges
            except Exception as e:
                print(f"   Smart chunking fallback: {e}")

        overlap = min(self._image_chunk_overlap_pixels(), max(0, chunk_height - 1))
        ranges = []
        start_y = 0
        while start_y < height:
            end_y = min(height, start_y + chunk_height)
            ranges.append((start_y, end_y))
            if end_y >= height:
                break

            next_start_y = end_y - overlap if overlap else end_y
            if next_start_y <= start_y:
                next_start_y = end_y
            start_y = next_start_y

        return ranges


class ImageTranslator(ImageChunkPlanner):
    _vision_ocr_glossary_file_lock = threading.RLock()

    def __init__(self, client, output_dir: str, profile_name: str = "", system_prompt: str = "", 
                 temperature: float = 0.3, log_callback=None, progress_manager=None,
                 history_manager=None, chunk_context_manager=None):
        """
        Initialize the image translator
        
        Args:
            client: UnifiedClient instance for API calls
            output_dir: Directory to save translated images
            profile_name: Source language for translation
            system_prompt: System prompt from GUI to use for translation
            temperature: Temperature for translation
            log_callback: Optional callback function for logging
            progress_manager: Shared ProgressManager instance for synchronization
        """
        self.client = client
        self.output_dir = output_dir
        self.profile_name = profile_name
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.log_callback = log_callback
        self.progress_manager = progress_manager  # Use shared progress manager
        self.images_dir = os.path.join(output_dir, "images")
        self.ocr_dir = os.path.join(output_dir, "OCR")
        # Backward-compatible alias for callers that still reference translated_images_dir.
        self.translated_images_dir = self.ocr_dir
        os.makedirs(self.ocr_dir, exist_ok=True)
        self.api_delay = float(os.getenv("SEND_INTERVAL_SECONDS", "2"))
        
        # Track processed images to avoid duplicates
        self.processed_images = {}
        self.image_translations = {}
        self._image_api_context_tls = threading.local()
        self._image_call_status_tls = threading.local()
        self._image_reuse_tls = threading.local()
        self._image_stop_log_lock = threading.Lock()
        self._image_stop_log_emitted = False
        
        # Configuration from environment
        self.process_webnovel = os.getenv("PROCESS_WEBNOVEL_IMAGES", "1") == "1"
        self.webnovel_min_height = int(os.getenv("WEBNOVEL_MIN_HEIGHT", "1000"))
        self.image_max_tokens = int(os.getenv("MAX_OUTPUT_TOKENS", "8192"))
        self.chunk_height = int(os.getenv("IMAGE_CHUNK_HEIGHT", "2000"))
        self.vision_ocr_prompt = os.getenv("VISION_OCR_PROMPT", DEFAULT_VISION_OCR_PROMPT).strip() or DEFAULT_VISION_OCR_PROMPT
        if any(marker in self.vision_ocr_prompt for marker in STALE_VISION_OCR_PROMPT_MARKERS):
            self.vision_ocr_prompt = DEFAULT_VISION_OCR_PROMPT
        self.vision_ocr_user_prompt = os.getenv("VISION_OCR_USER_PROMPT", DEFAULT_VISION_OCR_USER_PROMPT).strip() or DEFAULT_VISION_OCR_USER_PROMPT
        if (
            "OCR this image/chunk. Return only the main/base source text." in self.vision_ocr_user_prompt
            or "has no readable story text" in self.vision_ocr_user_prompt
            or "If any readable text is present, output it" in self.vision_ocr_user_prompt
        ):
            self.vision_ocr_user_prompt = DEFAULT_VISION_OCR_USER_PROMPT
        self.vision_ocr_combined_context_prompt = os.getenv("VISION_OCR_COMBINED_CONTEXT_PROMPT", DEFAULT_VISION_OCR_COMBINED_CONTEXT_PROMPT).strip() or DEFAULT_VISION_OCR_COMBINED_CONTEXT_PROMPT
        if (
            "The OCR text below was assembled from" in self.vision_ocr_combined_context_prompt
            or (
                "removing OCR-only duplication from chunk overlap" in self.vision_ocr_combined_context_prompt
                and "{ocr_overlap_instruction}" not in self.vision_ocr_combined_context_prompt
            )
        ):
            self.vision_ocr_combined_context_prompt = DEFAULT_VISION_OCR_COMBINED_CONTEXT_PROMPT
        self.vision_ocr_translation_user_prompt = os.getenv("VISION_OCR_TRANSLATION_USER_PROMPT", DEFAULT_VISION_OCR_TRANSLATION_USER_PROMPT).strip() or DEFAULT_VISION_OCR_TRANSLATION_USER_PROMPT
        if "Translate the following OCR text according to the system prompt." in self.vision_ocr_translation_user_prompt:
            self.vision_ocr_translation_user_prompt = DEFAULT_VISION_OCR_TRANSLATION_USER_PROMPT
        self.last_vision_translation_finish_reason = None
        self.last_vision_translation_error = None
        self._vision_glossary_processed_hashes = set()
        self._vision_ocr_progress_lock = threading.Lock()
        self._vision_ocr_progress_write_lock = threading.Lock()
        self._vision_ocr_progress_scope = None
        self._vision_ocr_summary_lock = threading.Lock()
        self._vision_ocr_summary = None
        self._vision_ocr_worker_clients = threading.local()
        self._ocr_cache_invalidated = False
        self._ensure_ocr_cache_valid()
        
        # DEBUG: Log the actual max tokens being used for image translation
        print(f"🔍 ImageTranslator initialized with max_output_tokens: {self.image_max_tokens}")
        print(f"🔍 Environment MAX_OUTPUT_TOKENS: {os.getenv('MAX_OUTPUT_TOKENS', 'NOT SET')}")
        
        # Add context tracking for image chunks
        self.contextual_enabled = os.getenv("CONTEXTUAL", "1") == "1"
        self.history_manager = history_manager
        self.chunk_context_manager = chunk_context_manager
        _raw = os.getenv("REMOVE_AI_ARTIFACTS", "off")
        if _raw == "0": _raw = "off"
        elif _raw == "1": _raw = "medium"
        self.remove_ai_artifacts = _raw if _raw in ("off", "low", "medium", "high") else "off"

        
    def extract_images_from_chapter(self, chapter_html: str) -> List[Dict]:
        """
        Extract image references from chapter HTML
        
        Returns:
            List of dicts with image info: {src, alt, width, height}
        """
        soup = BeautifulSoup(chapter_html, 'html.parser')
        images = []
        
        for img in soup.find_all('img'):
            img_info = {
                'src': img.get('src', ''),
                'alt': img.get('alt', ''),
                'width': img.get('width'),
                'height': img.get('height'),
                'style': img.get('style', '')
            }
            
            if img_info['src']:
                images.append(img_info)
                
        return images

    def compress_image(self, image_path):
        """
        Compress an image based on settings from environment variables
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Path to compressed image (temporary or saved)
        """
        try:
            # Check if compression is enabled
            if os.getenv("ENABLE_IMAGE_COMPRESSION", "0") != "1":
                return image_path  # Return original if compression disabled
            
            print(f"   🗜️ Compressing image: {os.path.basename(image_path)}")
            
            # Load compression settings from environment
            target_format = os.getenv("IMAGE_COMPRESSION_FORMAT", "auto")
            max_dimension = int(os.getenv("MAX_IMAGE_DIMENSION", "2048"))
            max_size_mb = float(os.getenv("MAX_IMAGE_SIZE_MB", "10"))
            
            quality_settings = {
                'webp': int(os.getenv("WEBP_QUALITY", "85")),
                'jpeg': int(os.getenv("JPEG_QUALITY", "85")),
                'png': int(os.getenv("PNG_COMPRESSION", "6"))
            }
            
            auto_compress = os.getenv("AUTO_COMPRESS_ENABLED", "1") == "1"
            preserve_transparency = os.getenv("PRESERVE_TRANSPARENCY", "0") == "1"  # Default is now False
            preserve_original_format = os.getenv("PRESERVE_ORIGINAL_FORMAT", "0") == "1"  # New option
            optimize_for_ocr = os.getenv("OPTIMIZE_FOR_OCR", "1") == "1"
            progressive = os.getenv("PROGRESSIVE_ENCODING", "1") == "1"
            save_compressed = os.getenv("SAVE_COMPRESSED_IMAGES", "0") == "1"
            
            # Open image
            with open_image(image_path) as img:
                original_format = img.format.lower() if img.format else 'png'
                has_transparency = img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info)
                
                # Special handling for GIF files
                is_gif = original_format == 'gif'
                if is_gif and not preserve_original_format:
                    print(f"   🎞️ GIF detected - converting to static image for better compression")
                    # For animated GIFs, we'll take the first frame
                    # Convert to RGBA to preserve any transparency
                    if img.mode == 'P' and 'transparency' in img.info:
                        img = img.convert('RGBA')
                    elif img.mode not in ('RGB', 'RGBA'):
                        img = img.convert('RGB')
                elif is_gif and preserve_original_format:
                    print(f"   🎞️ GIF detected - preserving original format as requested")
                
                # Calculate original size
                original_size_mb = os.path.getsize(image_path) / (1024 * 1024)
                print(f"   📊 Original: {img.width}x{img.height}, {original_size_mb:.2f}MB, format: {original_format}")
                
                # Get chunk height from environment - this comes from the GUI setting
                chunk_height = int(os.getenv("IMAGE_CHUNK_HEIGHT", "1500"))
                print(f"   📏 Using chunk height from settings: {chunk_height}px")
                
                # Check if resizing is needed - BUT NOT FOR TALL IMAGES THAT WILL BE CHUNKED!
                needs_resize = img.width > max_dimension or img.height > max_dimension
                
                # CRITICAL: Check if this is a tall image that will be chunked
                # If so, DO NOT resize the height!
                is_tall_text_image = img.height > chunk_height
                
                if needs_resize:
                    if is_tall_text_image:
                        # Only resize width if needed, NEVER touch the height for tall images
                        if img.width > max_dimension:
                            # Keep aspect ratio but don't exceed max width
                            ratio = max_dimension / img.width
                            new_width = max_dimension
                            new_height = int(img.height * ratio)
                            print(f"   ⚠️ Tall image ({img.height}px > chunk height {chunk_height}px)")
                            print(f"   📐 Resizing width only: {img.width} → {new_width} (height: {img.height} → {new_height})")
                            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                        else:
                            print(f"   ✅ Tall image ({img.height}px) - keeping dimensions (will be chunked into {(img.height + chunk_height - 1) // chunk_height} chunks)")
                    else:
                        # Normal resize for regular images (not tall enough to chunk)
                        ratio = min(max_dimension / img.width, max_dimension / img.height)
                        new_size = (int(img.width * ratio), int(img.height * ratio))
                        img = img.resize(new_size, Image.Resampling.LANCZOS)
                        print(f"   📐 Regular image resized to: {new_size[0]}x{new_size[1]}")
                
                # Auto-select format if needed
                if preserve_original_format and target_format == 'auto':
                    # Keep the original format
                    target_format = original_format
                    # Special handling for formats that might not be ideal
                    if original_format == 'bmp':
                        target_format = 'png'  # Convert BMP to PNG as BMP is uncompressed
                    print(f"   📸 Preserving original format: {target_format}")
                elif target_format == 'auto':
                    # For GIFs with text (web novel chapters), prefer PNG or WebP
                    if is_gif:
                        if has_transparency and preserve_transparency:
                            target_format = 'png'  # Better for text with transparency
                        else:
                            target_format = 'webp'  # Good compression for text
                    elif has_transparency and preserve_transparency:
                        target_format = 'webp'
                    elif optimize_for_ocr and img.width * img.height > 1000000:
                        target_format = 'webp'
                    elif original_size_mb > 5:
                        target_format = 'webp'
                    else:
                        target_format = 'jpeg'
                    print(f"   🎯 Auto-selected format: {target_format}")
                
                # Handle transparency conversion if needed
                if target_format == 'jpeg' and (has_transparency or img.mode == 'RGBA'):
                    # Convert to RGB with white background
                    rgb_img = Image.new('RGB', img.size, (255, 255, 255))
                    if img.mode == 'RGBA':
                        rgb_img.paste(img, mask=img.split()[3])
                    else:
                        rgb_img.paste(img)
                    img = rgb_img
                
                # Apply OCR optimization if enabled
                if optimize_for_ocr:
                    # Skip OCR optimization for GIF files in palette mode when preserving format
                    if target_format == 'gif' and img.mode in ('P', 'L'):
                        print(f"   ⚠️ Applying OCR optimization to GIF (converting modes temporarily)")
                        # Convert to RGB temporarily for enhancement, then convert back
                        original_mode = img.mode
                        transparency_info = None
                        
                        if img.mode == 'P':
                            # Preserve transparency info if present
                            transparency_info = img.info.get('transparency', None)
                            # Convert to RGBA if has transparency, otherwise RGB
                            if transparency_info is not None:
                                img = img.convert('RGBA')
                            else:
                                img = img.convert('RGB')
                        elif img.mode == 'L':
                            img = img.convert('RGB')
                        
                        # Apply enhancements
                        from PIL import ImageEnhance
                        enhancer = ImageEnhance.Contrast(img)
                        img = enhancer.enhance(1.2)
                        enhancer = ImageEnhance.Sharpness(img)
                        img = enhancer.enhance(1.1)
                        
                        # Extra sharpening for GIF text
                        img = enhancer.enhance(1.2)
                        
                        # Convert back to original mode for GIF saving
                        if original_mode == 'P':
                            # Quantize back to palette mode
                            img = img.quantize(colors=256, method=2)  # MEDIANCUT
                            if transparency_info is not None:
                                img.info['transparency'] = transparency_info
                        elif original_mode == 'L':
                            img = img.convert('L')
                    else:
                        # Normal OCR optimization for non-GIF formats or RGB-mode images
                        from PIL import ImageEnhance
                        enhancer = ImageEnhance.Contrast(img)
                        img = enhancer.enhance(1.2)
                        enhancer = ImageEnhance.Sharpness(img)
                        img = enhancer.enhance(1.1)
                        
                        # Extra sharpening for GIF text which might be lower quality
                        if is_gif:
                            img = enhancer.enhance(1.2)
                
                # Prepare save parameters based on format
                save_params = {}
                
                if target_format == 'webp':
                    # For WebP, decide whether to keep transparency
                    if has_transparency and preserve_transparency:
                        save_params = {
                            'format': 'WEBP',
                            'quality': quality_settings['webp'],
                            'method': 6,
                            'lossless': False,
                            'exact': True  # Preserve transparency
                        }
                    else:
                        # Convert to RGB with white background for WebP without transparency
                        if img.mode in ('RGBA', 'LA', 'P'):
                            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
                            if img.mode == 'RGBA':
                                rgb_img.paste(img, mask=img.split()[3])
                            elif img.mode == 'LA':
                                rgb_img.paste(img, mask=img.split()[1])
                            else:  # P mode
                                if 'transparency' in img.info:
                                    img = img.convert('RGBA')
                                    rgb_img.paste(img, mask=img.split()[3])
                                else:
                                    rgb_img.paste(img)
                            img = rgb_img
                        
                        save_params = {
                            'format': 'WEBP',
                            'quality': quality_settings['webp'],
                            'method': 6,
                            'lossless': False
                        }
                        
                elif target_format == 'jpeg':
                    save_params = {
                        'format': 'JPEG',
                        'quality': quality_settings['jpeg'],
                        'optimize': True,
                        'progressive': progressive
                    }
                    
                elif target_format == 'png':
                    # For PNG, handle transparency properly
                    if not (has_transparency and preserve_transparency):
                        # Convert to RGB with white background if not preserving transparency
                        if img.mode in ('RGBA', 'LA', 'P'):
                            rgb_img = Image.new('RGB', img.size, (255, 255, 255))
                            if img.mode == 'RGBA':
                                rgb_img.paste(img, mask=img.split()[3])
                            elif img.mode == 'LA':
                                rgb_img.paste(img, mask=img.split()[1])
                            else:  # P mode
                                if 'transparency' in img.info:
                                    img = img.convert('RGBA')
                                    rgb_img.paste(img, mask=img.split()[3])
                                else:
                                    rgb_img.paste(img)
                            img = rgb_img
                    elif img.mode == 'P' and 'transparency' in img.info:
                        # Convert palette mode with transparency to RGBA
                        img = img.convert('RGBA')
                    
                    save_params = {
                        'format': 'PNG',
                        'compress_level': quality_settings['png'],
                        'optimize': True
                    }
                
                elif target_format == 'gif':
                    # GIF format - limited but preserving original when requested
                    print(f"   ⚠️ Warning: GIF format has limited colors (256) and may reduce text quality")
                    if img.mode not in ('P', 'L'):
                        # Convert to palette mode for GIF
                        img = img.quantize(colors=256, method=2)  # MEDIANCUT method
                    
                    save_params = {
                        'format': 'GIF',
                        'optimize': True
                    }
                
                # Auto-compress to meet token target if specified
                if auto_compress:
                    target_tokens = int(os.getenv("TARGET_IMAGE_TOKENS", "1000"))
                    # For text-heavy images (like web novel GIFs), be less aggressive
                    if is_gif or 'chapter' in os.path.basename(image_path).lower():
                        target_mb = min(max_size_mb, 3.0)  # Allow up to 3MB for text clarity
                    else:
                        target_mb = min(max_size_mb, 2.0)  # Regular images
                    print(f"   🎯 Auto-compress target: {target_mb:.1f}MB for token efficiency")
                    max_size_mb = target_mb
                
                # Save compressed image
                output_path = None
                quality = save_params.get('quality', 85)
                
                # Try different quality levels to meet size target
                while quality > 10:
                    from io import BytesIO
                    buffer = BytesIO()
                    
                    if 'quality' in save_params:
                        save_params['quality'] = quality
                    
                    img.save(buffer, **save_params)
                    compressed_size_mb = len(buffer.getvalue()) / (1024 * 1024)
                    
                    if compressed_size_mb <= max_size_mb or quality <= 10:
                        # Size is acceptable or we've reached minimum quality
                        if save_compressed:
                            # FIXED: Handle PyInstaller paths properly
                            try:
                                # Try to determine the proper output directory
                                # First check if self.output_dir is absolute and exists
                                if hasattr(self, 'output_dir') and self.output_dir and os.path.isabs(self.output_dir):
                                    base_output_dir = self.output_dir
                                else:
                                    # Fall back to using the directory of the source image
                                    base_output_dir = os.path.dirname(image_path)
                                    # Look for a typical output structure
                                    if 'OCR' not in base_output_dir:
                                        # Try to find or create the OCR directory
                                        parent_dir = base_output_dir
                                        while parent_dir and not os.path.exists(os.path.join(parent_dir, 'OCR')):
                                            new_parent = os.path.dirname(parent_dir)
                                            if new_parent == parent_dir:  # Reached root
                                                break
                                            parent_dir = new_parent
                                        
                                        if parent_dir and os.path.exists(os.path.join(parent_dir, 'OCR')):
                                            base_output_dir = parent_dir
                                        else:
                                            # Create OCR in the same directory as the source
                                            base_output_dir = os.path.dirname(image_path)
                                
                                compressed_dir = os.path.join(base_output_dir, "OCR", "compressed")
                                
                                # Ensure the directory exists with proper error handling
                                try:
                                    os.makedirs(compressed_dir, exist_ok=True)
                                except OSError as e:
                                    print(f"   ⚠️ Failed to create compressed directory: {e}")
                                    # Fall back to source image directory
                                    compressed_dir = os.path.join(os.path.dirname(image_path), "compressed")
                                    os.makedirs(compressed_dir, exist_ok=True)
                                
                                base_name = os.path.basename(image_path)
                                name, original_ext = os.path.splitext(base_name)
                                
                                # Add source format info to filename if converting from GIF
                                if is_gif and target_format != 'gif':
                                    name = f"{name}_from_gif"
                                
                                ext = '.webp' if target_format == 'webp' else f'.{target_format}'
                                output_path = os.path.join(compressed_dir, f"{name}_compressed{ext}")
                                
                                # Write the file with proper error handling
                                try:
                                    with open(output_path, 'wb') as f:
                                        f.write(buffer.getvalue())
                                    print(f"   💾 Saved compressed image: {output_path}")
                                except OSError as e:
                                    print(f"   ❌ Failed to save compressed image: {e}")
                                    # Fall back to temporary file
                                    raise  # This will trigger the temporary file fallback below
                                    
                            except Exception as e:
                                print(f"   ⚠️ Failed to save to permanent location: {e}")
                                # Fall back to temporary file
                                import tempfile
                                ext = '.webp' if target_format == 'webp' else f'.{target_format}'
                                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                                    tmp.write(buffer.getvalue())
                                    output_path = tmp.name
                                print(f"   📝 Created temp compressed image instead")
                        else:
                            # Save to temporary file
                            import tempfile
                            ext = '.webp' if target_format == 'webp' else f'.{target_format}'
                            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                                tmp.write(buffer.getvalue())
                                output_path = tmp.name
                            
                            print(f"   📝 Created temp compressed image")
                        
                        compression_ratio = (1 - compressed_size_mb / original_size_mb) * 100
                        if compression_ratio > 0:
                            print(f"   ✅ Compressed: {original_size_mb:.2f}MB → {compressed_size_mb:.2f}MB "
                                  f"({compression_ratio:.1f}% reduction, quality: {quality})")
                        else:
                            print(f"   ⚠️ Compression increased size: {original_size_mb:.2f}MB → {compressed_size_mb:.2f}MB "
                                  f"({abs(compression_ratio):.1f}% larger, quality: {quality})")
                        
                        # Special note for GIF conversions
                        if is_gif:
                            print(f"   🎞️ GIF converted to {target_format.upper()} for better compression")
                        
                        return output_path
                    
                    # Reduce quality and try again
                    quality -= 5
                    print(f"   🔄 Size {compressed_size_mb:.2f}MB > target {max_size_mb:.2f}MB, "
                          f"reducing quality to {quality}")
                
                # If we couldn't meet the target, return the best we got
                print(f"   ⚠️ Could not meet size target, using minimum quality")
                return output_path if output_path else image_path
                
        except Exception as e:
            print(f"   ❌ Compression failed: {e}")
            import traceback
            traceback.print_exc()
            return image_path  # Return original on error

    def _process_image_with_compression(self, image_path, context, check_stop_fn):
        """Process image with optional compression before translation"""
        try:
            # Apply compression if enabled
            if os.getenv("ENABLE_IMAGE_COMPRESSION", "0") == "1":
                compressed_path = self.compress_image(image_path)
                if compressed_path != image_path:
                    # Use compressed image for translation
                    result = self._process_single_image_original(compressed_path, context, check_stop_fn)
                    
                    # Clean up temp file if needed
                    if not os.getenv("SAVE_COMPRESSED_IMAGES", "0") == "1":
                        try:
                            os.unlink(compressed_path)
                        except:
                            pass
                    
                    return result
            
            # No compression, use original method
            return self._process_single_image_original(image_path, context, check_stop_fn)
            
        except Exception as e:
            print(f"   ❌ Error in image processing: {e}")
            return None

    def _process_image_chunks_single_api(self, img, width, height, context, check_stop_fn):
            """Process all image chunks in a single API call with compression support"""
            
            chunk_ranges = self._image_chunk_ranges(height, img)
            num_chunks = len(chunk_ranges)
            overlap_percentage = float(os.getenv('IMAGE_CHUNK_OVERLAP_PERCENT', '3'))
            overlap = self._image_chunk_overlap_pixels()
            
            print("   🚀 Using SINGLE API CALL mode for " + str(num_chunks) + " chunks")
            print(f"   📐 Chunk overlap: {overlap_percentage}% ({overlap} pixels)")
            #print("   📊 This is more efficient and produces better translations")
            #print("   ⏳ Estimated time: 30-90 seconds total")
            
            # Check for stop at the very beginning
            if _stop_new_vision_work_requested(check_stop_fn):
                self._mark_image_call_cancelled()
                self._log_image_stop_once("   ❌ Image translation stopped by user", check_stop_fn)
                return None
            
            # Load progress for resumability
            prog = self.load_progress()
            image_basename = os.path.basename(self.current_image_path) if hasattr(self, 'current_image_path') else str(hash(str(img)))
            
            # Detect original image format from filename or image
            original_format = 'png'  # default
            if hasattr(self, 'current_image_path'):
                ext = os.path.splitext(self.current_image_path)[1].lower()
                if ext in ['.gif', '.jpg', '.jpeg', '.png', '.webp']:
                    original_format = ext[1:]  # Remove the dot
                    if original_format == 'jpg':
                        original_format = 'jpeg'
            
            # Check if we should preserve original format
            preserve_original_format = os.getenv("PRESERVE_ORIGINAL_FORMAT", "0") == "1"
            
            # Try to extract chapter number
            chapter_num = None
            if hasattr(self, 'current_chapter_num'):
                chapter_num = self.current_chapter_num
            else:
                import re
                match = re.search(r'ch(?:apter)?[\s_-]*(\d+)', image_basename, re.IGNORECASE)
                if match:
                    chapter_num = match.group(1)
            
            # Create unique key
            if chapter_num:
                image_key = "ch" + str(chapter_num) + "_" + image_basename
            else:
                image_key = image_basename
            
            # Check if already processed
            if "single_api_chunks" not in prog:
                prog["single_api_chunks"] = {}
            
            if image_key in prog["single_api_chunks"] and prog["single_api_chunks"][image_key].get("completed"):
                print("   ⏭️ Image already translated, using cached result")
                return prog["single_api_chunks"][image_key]["translation"]
            
            # Prepare chunks
            try:
                content_parts = []
                
                print("   📦 Preparing " + str(num_chunks) + " image chunks...")
                
                # Check if we should save debug images
                save_cleaned = os.getenv('SAVE_CLEANED_IMAGES', '0') == '1'
                if save_cleaned:
                    debug_dir = os.path.join(self.ocr_dir, "debug_chunks")
                    os.makedirs(debug_dir, exist_ok=True)
                    print("   🔍 Debug mode: Saving chunks to " + debug_dir)
                    
                    # Create subdirectory for compressed chunks
                    compressed_debug_dir = os.path.join(debug_dir, "compressed")
                    os.makedirs(compressed_debug_dir, exist_ok=True)
                
                # Check if compression is enabled
                compression_enabled = os.getenv("ENABLE_IMAGE_COMPRESSION", "0") == "1"
                total_uncompressed_size = 0
                total_compressed_size = 0
                
                # Temporarily set the original format in environment for _image_to_bytes_with_compression
                old_env_format = os.environ.get("ORIGINAL_IMAGE_FORMAT", "")
                if preserve_original_format and original_format:
                    os.environ["ORIGINAL_IMAGE_FORMAT"] = original_format
                
                for i, (start_y, end_y) in enumerate(chunk_ranges):
                    # Check for stop during preparation
                    if _stop_new_vision_work_requested(check_stop_fn):
                        print("   ❌ Stopped while preparing chunk " + str(i+1) + "/" + str(num_chunks))
                        # Restore environment
                        if old_env_format:
                            os.environ["ORIGINAL_IMAGE_FORMAT"] = old_env_format
                        elif "ORIGINAL_IMAGE_FORMAT" in os.environ:
                            del os.environ["ORIGINAL_IMAGE_FORMAT"]
                        return None
                        
                    # Crop the chunk
                    chunk = img.crop((0, start_y, width, end_y))

                    if _stop_new_vision_work_requested(check_stop_fn):
                        print("   ❌ Stopped while preparing chunk " + str(i+1) + "/" + str(num_chunks))
                        if old_env_format:
                            os.environ["ORIGINAL_IMAGE_FORMAT"] = old_env_format
                        elif "ORIGINAL_IMAGE_FORMAT" in os.environ:
                            del os.environ["ORIGINAL_IMAGE_FORMAT"]
                        return None
                    
                    # Save uncompressed debug chunk if enabled
                    if save_cleaned:
                        # Use original format for debug chunks if preserving format
                        if preserve_original_format and original_format == 'gif':
                            chunk_ext = 'gif'
                            # Need to convert to palette mode for GIF
                            if chunk.mode not in ('P', 'L'):
                                chunk_to_save = chunk.quantize(colors=256, method=2)  # MEDIANCUT
                            else:
                                chunk_to_save = chunk
                        else:
                            chunk_ext = 'png'
                            chunk_to_save = chunk
                        
                        chunk_filename = image_key + "_chunk_" + str(i+1) + "_of_" + str(num_chunks) + "_y" + str(start_y) + "-" + str(end_y) + "." + chunk_ext
                        chunk_path = os.path.join(debug_dir, chunk_filename)
                        
                        if chunk_ext == 'gif':
                            chunk_to_save.save(chunk_path, "GIF", optimize=True)
                        else:
                            chunk_to_save.save(chunk_path, "PNG")
                        
                        print("   💾 Saved debug chunk: " + chunk_filename)
                        
                        # Get uncompressed size
                        uncompressed_size = os.path.getsize(chunk_path)
                        total_uncompressed_size += uncompressed_size
                    
                    # Convert chunk to bytes with compression if enabled
                    if compression_enabled:
                        print(f"   🗜️ Compressing chunk {i+1}/{num_chunks}...")
                        
                        # Use the compression method
                        chunk_bytes = self._image_to_bytes_with_compression(chunk)
                        
                        # Determine format based on compression settings
                        format_setting = os.getenv("IMAGE_COMPRESSION_FORMAT", "auto")
                        if format_setting == "auto":
                            if preserve_original_format and original_format == 'gif':
                                # If original was GIF and we're preserving format, use GIF
                                format_used = 'gif'
                            else:
                                # Check if chunk has transparency
                                has_transparency = chunk.mode in ('RGBA', 'LA') or (chunk.mode == 'P' and 'transparency' in chunk.info)
                                preserve_transparency = os.getenv("PRESERVE_TRANSPARENCY", "0") == "1"
                                if has_transparency and preserve_transparency:
                                    format_used = 'png'
                                else:
                                    format_used = 'webp'  # Default to WebP for best compression
                        else:
                            format_used = format_setting
                        
                        # Calculate compression stats
                        compressed_size = len(chunk_bytes)
                        if save_cleaned:
                            # Get the actual original size of the chunk before compression
                            original_chunk_buffer = io.BytesIO()
                            chunk.save(original_chunk_buffer, format='PNG')
                            actual_original_size = len(original_chunk_buffer.getvalue())
                            compression_ratio = (1 - compressed_size / actual_original_size) * 100
                            print(f"   📊 Chunk {i+1}: {uncompressed_size:,} → {compressed_size:,} bytes ({compression_ratio:.1f}% reduction, format: {format_used.upper()})")
                            total_compressed_size += compressed_size
                            
                            # Save compressed chunk for debugging
                            compressed_chunk_filename = image_key + "_chunk_" + str(i+1) + "_compressed." + format_used.lower()
                            compressed_chunk_path = os.path.join(compressed_debug_dir, compressed_chunk_filename)
                            with open(compressed_chunk_path, 'wb') as f:
                                f.write(chunk_bytes)
                            print(f"   💾 Saved compressed chunk: {compressed_chunk_filename}")
                    else:
                        # No compression - use original format if preserving, otherwise PNG
                        if preserve_original_format and original_format == 'gif':
                            chunk_bytes = self._image_to_bytes(chunk, format='GIF')
                            format_used = 'gif'
                        else:
                            chunk_bytes = self._image_to_bytes(chunk, format='PNG')
                            format_used = 'png'
                        
                        if save_cleaned:
                            total_compressed_size += len(chunk_bytes)
                    
                    # Convert to base64
                    chunk_base64 = base64.b64encode(chunk_bytes).decode('utf-8')

                    if _stop_new_vision_work_requested(check_stop_fn):
                        print("   ❌ Stopped while preparing chunk " + str(i+1) + "/" + str(num_chunks))
                        if old_env_format:
                            os.environ["ORIGINAL_IMAGE_FORMAT"] = old_env_format
                        elif "ORIGINAL_IMAGE_FORMAT" in os.environ:
                            del os.environ["ORIGINAL_IMAGE_FORMAT"]
                        return None
                    
                    # Add image to content with appropriate format
                    content_parts.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/{format_used.lower()};base64," + chunk_base64
                        }
                    })
                
                # Restore original environment variable
                if old_env_format:
                    os.environ["ORIGINAL_IMAGE_FORMAT"] = old_env_format
                elif "ORIGINAL_IMAGE_FORMAT" in os.environ:
                    del os.environ["ORIGINAL_IMAGE_FORMAT"]
                
                # Count the number of images in content_parts
                num_images = sum(1 for part in content_parts if part.get("type") == "image_url")
                
                # Show overall compression stats if enabled
                if compression_enabled and save_cleaned and total_uncompressed_size > 0:
                    overall_compression = (1 - total_compressed_size / total_uncompressed_size) * 100
                    print(f"\n   📊 Overall compression stats:")
                    print(f"      Total uncompressed: {total_uncompressed_size:,} bytes ({total_uncompressed_size / 1024 / 1024:.2f} MB)")
                    print(f"      Total compressed: {total_compressed_size:,} bytes ({total_compressed_size / 1024 / 1024:.2f} MB)")
                    print(f"      Reduction: {overall_compression:.1f}%")
                    print(f"      Savings: {(total_uncompressed_size - total_compressed_size):,} bytes\n")
                
            except Exception as e:
                # Make sure to restore environment
                if 'old_env_format' in locals():
                    if old_env_format:
                        os.environ["ORIGINAL_IMAGE_FORMAT"] = old_env_format
                    elif "ORIGINAL_IMAGE_FORMAT" in os.environ:
                        del os.environ["ORIGINAL_IMAGE_FORMAT"]
                        
                print("   ❌ Error preparing chunks: " + str(e))
                import traceback
                traceback.print_exc()
                print("   🔄 Falling back to sequential chunk processing...")
                return self._process_image_chunks(img, width, height, context, check_stop_fn)
            
            # Calculate token estimate based on provider
            if 'gemini' in self.client.model.lower():
                # Gemini charges flat 258 tokens per image
                estimated_image_tokens = num_images * 258
            elif 'gpt-4' in self.client.model.lower() or 'gpt-4o' in self.client.model.lower():
                # GPT-4V uses ~85 tokens per 512x512 tile
                # Adjust estimate based on compression
                if compression_enabled:
                    # Compressed images use fewer tokens
                    tiles_per_chunk = max(1, (self.chunk_height * width * 0.7) // (512 * 512))
                else:
                    tiles_per_chunk = max(1, (self.chunk_height * width) // (512 * 512))
                estimated_image_tokens = num_images * tiles_per_chunk * 85
            elif 'claude' in self.client.model.lower():
                # Claude varies by resolution, estimate based on compression
                if compression_enabled:
                    estimated_image_tokens = num_images * 1500  # Compressed images
                else:
                    estimated_image_tokens = num_images * 2000  # Uncompressed
            else:
                # Default conservative estimate
                estimated_image_tokens = num_images * 1000
            
            # Calculate text tokens
            text_tokens = sum(len(part.get("text", "")) for part in content_parts if part.get("type") == "text") // 4
            estimated_text_tokens = len(self.system_prompt) // 4 + text_tokens + 200
            total_estimated_tokens = estimated_image_tokens + estimated_text_tokens
            
            print("   📊 Token estimate:")
            print("      Number of images: " + str(num_images))
            print("      Image tokens: ~" + "{:,}".format(estimated_image_tokens) + " (model: " + self.client.model + ")")
            if compression_enabled:
                print("      Compression: ENABLED ✅")
            print("      Text tokens: ~" + "{:,}".format(estimated_text_tokens))
            print("      Total: ~" + "{:,}".format(total_estimated_tokens) + " tokens")
            
            # Make the API call
            try:
                # Build messages
                messages = [{"role": "system", "content": self.system_prompt}]
                messages.append({
                    "role": "user",
                    "content": content_parts
                })
                messages = _apply_direct_text_message_overrides(messages)
                
                print("\n   🔄 Sending " + str(num_chunks) + " chunks to API in single call...")
                if compression_enabled:
                    print("   🗜️ Using compressed chunks for efficient API usage")
                
                # Final stop check before API call
                if _stop_new_vision_work_requested(check_stop_fn):
                    print("   ❌ Stopped before API call")
                    return None
                
                # Use send_image_with_interrupt for interruptible API call
                start_time = time.time()
                
                # Get timeout settings
                chunk_timeout = int(os.getenv('CHUNK_TIMEOUT', '0'))
                retry_timeout = os.getenv('RETRY_TIMEOUT', '0') == '1'
                
                # Make interruptible API call
                # Since we already have images in content_parts, we need to use regular send, not send_image
                try:
                    # Create a wrapper to make regular send interruptible
                    result_queue = queue.Queue()
                    
                    def api_call():
                        try:
                            start = time.time()
                            result = self.client.send(
                                messages=messages,
                                temperature=self.temperature,
                                max_tokens=self.image_max_tokens,
                                context=self._current_image_api_context(),
                            )
                            elapsed_time = time.time() - start
                            result_queue.put((result, elapsed_time))
                        except Exception as e:
                            result_queue.put(e)
                    
                    api_thread = threading.Thread(target=api_call)
                    api_thread.daemon = True
                    api_thread.start()
                    
                    # Check for completion or stop
                    timeout = chunk_timeout
                    check_interval = 0.5
                    elapsed_check = 0
                    
                    while True:
                        try:
                            result = result_queue.get(timeout=check_interval)
                            if _stop_new_vision_work_requested(check_stop_fn):
                                if _force_stop_requested(check_stop_fn):
                                    _force_cancel_active_requests(self.client)
                                raise UnifiedClientError("Translation stopped by user", error_type="cancelled")
                            if isinstance(result, Exception):
                                raise result
                            if isinstance(result, tuple):
                                response, elapsed_time = result
                                elapsed = elapsed_time
                                break
                        except queue.Empty:
                            if _stop_new_vision_work_requested(check_stop_fn):
                                _force_cancel_active_requests(self.client)
                                raise UnifiedClientError("Translation stopped by user", error_type="cancelled")
                            elapsed_check += check_interval
                            if timeout is not None and elapsed_check >= timeout:
                                raise UnifiedClientError("API call timed out after " + str(timeout) + " seconds")
                        
                except UnifiedClientError as e:
                    if "stopped by user" in str(e).lower() or getattr(e, "error_type", None) == "cancelled":
                        self._log_image_stop_once("   ❌ Translation stopped by user during API call", check_stop_fn)
                        return None
                    elif "timed out" in str(e).lower():
                        print("   ⏱️ API call timed out: " + str(e))
                        print("   🔄 Falling back to sequential chunk processing...")
                        return self._process_image_chunks(img, width, height, context, check_stop_fn)
                    else:
                        raise
                
                # Handle the result based on what's returned
                if isinstance(response, tuple):
                    response, elapsed_time = response
                    # Handle case where elapsed_time might be 'stop' or other non-numeric
                    try:
                        elapsed = float(elapsed_time)
                    except (ValueError, TypeError):
                        elapsed = time.time() - start_time
                
                if _stop_new_vision_work_requested(check_stop_fn):
                    self._mark_image_call_cancelled()
                    return None

                # Success!
                print("   📡 API response received in " + "{:.1f}".format(elapsed) + "s")
                
                # Check if response is valid
                if not response:
                    print("   ❌ No response from API")
                    print("   🔄 Falling back to sequential chunk processing...")
                    return self._process_image_chunks(img, width, height, context, check_stop_fn)

                # Extract content from UnifiedResponse
                if hasattr(response, 'content'):
                    translation_response = response.content
                elif hasattr(response, 'text'):
                    translation_response = response.text
                else:
                    translation_response = str(response)

                # Unescape the response text if it has escaped characters
                if '\\n' in translation_response or translation_response.startswith('('):
                    print("   🔧 Detected escaped text, unescaping...")
                    translation_response = self._unescape_response_text(translation_response)

                # Check if we got actual content
                if not translation_response or not translation_response.strip():
                    print("   ❌ Empty response content from API")
                    print("   🔄 Falling back to sequential chunk processing...")
                    return self._process_image_chunks(img, width, height, context, check_stop_fn)

                # Process response
                trans_finish = getattr(response, 'finish_reason', 'unknown')

                print("   📡 Finish reason: " + trans_finish)
                print("   📄 Response length: " + str(len(translation_response)) + " characters")

                if trans_finish in ["length", "max_tokens"]:
                    print("   ⚠️ Translation was TRUNCATED! Consider increasing Max tokens.")
                    translation_response += "\n\n[TRANSLATION TRUNCATED DUE TO TOKEN LIMIT]"

                # Clean translation based on REMOVE_AI_ARTIFACTS setting
                if self.remove_ai_artifacts != "off":
                    cleaned_translation = self._clean_translation_response(translation_response)
                    print(f"   🧹 Cleaned translation (artifact removal: {self.remove_ai_artifacts})")
                else:
                    cleaned_translation = translation_response
                    print("   📝 Using raw translation (artifact removal off)")

                # Sanitize invalid glyphs without changing valid punctuation width/forms.
                cleaned_translation = self._sanitize_unicode_characters(cleaned_translation)

                if not cleaned_translation:
                    print("   ❌ No text extracted from response after cleaning")
                    print("   🔄 Falling back to sequential chunk processing...")
                    return self._process_image_chunks(img, width, height, context, check_stop_fn)
                
                # Save to progress
                if "single_api_chunks" not in prog:
                    prog["single_api_chunks"] = {}
                    
                prog["single_api_chunks"][image_key] = {
                    "completed": True,
                    "translation": cleaned_translation,
                    "chunks": num_chunks,
                    "overlap": overlap,
                    "compression_enabled": compression_enabled,
                    "original_format": original_format,
                    "timestamp": time.time()
                }
                self.save_progress(prog)
                
                print("   ✅ Translation complete (" + str(len(cleaned_translation)) + " chars)")
                return cleaned_translation
                
            except Exception as e:
                error_str = str(e)
                error_msg = error_str.lower()
                
                # Log the full error
                print("   ❌ API Error: " + error_str)
                import traceback
                traceback.print_exc()
                
                # Check for stop
                if "stopped by user" in error_msg or _stop_new_vision_work_requested(check_stop_fn):
                    self._mark_image_call_cancelled()
                    self._log_image_stop_once("   ❌ Translation stopped by user", check_stop_fn)
                    return None
                
                # For any API error at this point, fall back to sequential
                print("   🔄 Single API call failed, falling back to sequential chunk processing...")
                return self._process_image_chunks(img, width, height, context, check_stop_fn)
        
    def should_translate_image(self, image_path: str, check_illustration: bool = True) -> bool:
        """
        Determine if an image should be translated based on various heuristics
        
        Args:
            image_path: Path to the image file
            check_illustration: Whether to check if it's likely an illustration
            
        Returns:
            True if image likely contains translatable text
        """
        # Skip if already processed
        if image_path in self.processed_images:
            return False
            
        # Check file extension - ADD GIF SUPPORT
        ext = os.path.splitext(image_path)[1].lower()
        if ext not in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']:
            return False
            
        # Check file size (skip very small images)
        if os.path.exists(image_path):
            size = os.path.getsize(image_path)
            if size < 5000:  # Less than 5KB (lowered threshold for GIFs)
                return False
                
        # For GIF files from web novels, always process them
        if ext == '.gif' and 'chapter' in os.path.basename(image_path).lower():
            print(f"   📜 Web novel GIF detected: {os.path.basename(image_path)}")
            return True
            
        # Check file size (skip very small images)
        if os.path.exists(image_path):
            size = os.path.getsize(image_path)
            if size < 10000:  # Less than 10KB
                return False
                
        # Check image dimensions
        try:
            with open_image(image_path) as img:
                width, height = img.size
                # Skip very small images (likely icons)
                if width < 100 or height < 100:
                    return False
                    
                # Calculate aspect ratio
                aspect_ratio = width / height
                
                # Check for web novel/long text images (very tall, narrow images)
                if self.process_webnovel and height > self.webnovel_min_height and aspect_ratio < 0.5:
                    # This is likely a web novel chapter or long text screenshot
                    print(f"   📜 Web novel/long text image detected: {os.path.basename(image_path)}")
                    return True
                    
                # Skip OTHER extreme aspect ratios (but not tall text images)
                if aspect_ratio > 5:  # Very wide images
                    return False
                    
                # Additional check for illustrations (typically larger, square-ish images)
                if check_illustration:
                    # Large images with normal aspect ratios are often illustrations
                    if width > 800 and height > 600 and 0.5 < aspect_ratio < 2:
                        # Check filename for illustration indicators
                        filename = os.path.basename(image_path).lower()
                        illustration_indicators = [
                            'illust', 'illustration', 'art', 'artwork', 'drawing',
                            'painting', 'sketch', 'design', 'visual', 'graphic',
                            'image', 'picture', 'fig', 'figure', 'plate'
                        ]
                        
                        # If filename suggests it's an illustration, skip
                        for indicator in illustration_indicators:
                            if indicator in filename:
                                print(f"   📎 Skipping likely illustration: {filename}")
                                return False
                                
        except Exception:
            return False
            
        # Check filename patterns that suggest text content
        filename = os.path.basename(image_path).lower()
        
        # Strong indicators of text content (including web novel patterns)
        text_indicators = [
            'text', 'title', 'chapter', 'page', 'dialog', 'dialogue',
            'bubble', 'sign', 'note', 'letter', 'message', 'notice',
            'banner', 'caption', 'subtitle', 'heading', 'label',
            'menu', 'interface', 'ui', 'screen', 'display',
            'novel', 'webnovel', 'lightnovel', 'wn', 'ln',  # Web novel indicators
            'chap', 'ch', 'episode', 'ep'  # Chapter indicators
        ]
        
        # Strong indicators to skip
        skip_indicators = [
            'cover', 'logo', 'decoration', 'ornament', 'border',
            'background', 'wallpaper', 'texture', 'pattern',
            'icon', 'button', 'avatar', 'profile', 'portrait',
            'landscape', 'scenery', 'character', 'hero', 'heroine'
        ]
        
        # Check for text indicators
        for indicator in text_indicators:
            if indicator in filename:
                print(f"   📝 Text-likely image detected: {filename}")
                return True
                
        # Check for skip indicators
        for indicator in skip_indicators:
            if indicator in filename:
                print(f"   🎨 Skipping decorative/character image: {filename}")
                return False
        
        # For ambiguous cases, if it's a tall image, assume it might be text
        try:
            with open_image(image_path) as img:
                width, height = img.size
                if height > width * 2:  # Height is more than twice the width
                    print(f"   📜 Tall image detected, assuming possible text content")
                    return True
        except:
            pass
        
        # Default to False to avoid processing regular illustrations
        return False
    
    def load_progress(self):
        """Load progress tracking for image chunks"""
        if self.progress_manager:
            # Use the shared progress manager's data
            prog = self.progress_manager.prog.copy()
            # Ensure image_chunks key exists
            if "image_chunks" not in prog:
                prog["image_chunks"] = {}
            prog.pop("image_ocr_chunks", None)
            return prog
        else:
            # Fallback to original behavior if no progress manager provided
            progress_file = os.path.join(self.output_dir, "translation_progress.json")
            if os.path.exists(progress_file):
                try:
                    with open(progress_file, 'r', encoding='utf-8') as f:
                        prog = json.load(f)
                    # Ensure image_chunks key exists
                    if "image_chunks" not in prog:
                        prog["image_chunks"] = {}
                    prog.pop("image_ocr_chunks", None)
                    return prog
                except Exception as e:
                    print(f"⚠️ Warning: Could not load progress file: {e}")
                    # Return minimal structure to avoid breaking
                    return {
                        "chapters": {},
                        "content_hashes": {},
                        "chapter_chunks": {},
                        "image_chunks": {},
                        "version": "2.1"
                    }
            # Return the same structure as TranslateKRtoEN expects
            return {
                "chapters": {},
                "content_hashes": {},
                "chapter_chunks": {},
                "image_chunks": {},
                "version": "2.1"
            }

    def save_progress(self, prog):
        """Save progress tracking - with safe writing"""
        prog.pop("image_ocr_chunks", None)
        if self.progress_manager:
            # Update the shared progress manager's data
            self.progress_manager.prog["image_chunks"] = prog.get("image_chunks", {})
            self.progress_manager.prog.pop("image_ocr_chunks", None)
            # Save through the progress manager
            self.progress_manager.save()
        else:
            # Fallback to original behavior if no progress manager provided
            progress_file = os.path.join(self.output_dir, "translation_progress.json")
            try:
                # Write to a temporary file first, with retry for file locks
                temp_file = (
                    f"{progress_file}."
                    f"{os.getpid()}."
                    f"{threading.get_ident()}."
                    f"{uuid.uuid4().hex}.tmp"
                )
                max_retries = 5
                for attempt in range(max_retries):
                    try:
                        with open(temp_file, 'w', encoding='utf-8') as f:
                            json.dump(prog, f, ensure_ascii=False, indent=2)
                        break
                    except PermissionError:
                        if attempt < max_retries - 1:
                            time.sleep(0.1 * (2 ** attempt))
                        else:
                            raise
                
                # Atomically replace the original file (with retry)
                for attempt in range(max_retries):
                    try:
                        os.replace(temp_file, progress_file)
                        break
                    except PermissionError:
                        if attempt < max_retries - 1:
                            time.sleep(0.1 * (2 ** attempt))
                        else:
                            raise
            except Exception as e:
                print(f"⚠️ Warning: Failed to save progress: {e}")
                # Clean up temp file if it exists
                if os.path.exists(temp_file):
                    try:
                        os.remove(temp_file)
                    except:
                        pass
    
    def preprocess_image_for_watermarks(self, image_path: str) -> str:
        """
        Enhanced preprocessing for watermark removal and text clarity
        Now returns path to processed image instead of bytes
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Path to processed image (either cleaned permanent file or original)
        """
        try:
            # Check if watermark removal is enabled
            if not os.getenv("ENABLE_WATERMARK_REMOVAL", "1") == "1":
                return image_path  # Return original path
            
            if not getattr(self, "_suppress_image_detail_logs", False):
                print(f"   🧹 Preprocessing image for watermark removal...")
            
            # Open image
            img = open_image(image_path)
            
            # Convert to RGB if necessary
            if img.mode not in ('RGB', 'RGBA'):
                img = img.convert('RGB')
            
            # Check if advanced watermark removal is enabled AND cv2 is available
            if os.getenv("ADVANCED_WATERMARK_REMOVAL", "0") == "1":
                if CV2_AVAILABLE:
                    print(f"   🔬 Using advanced watermark removal...")
                    
                    # Convert to numpy array for advanced processing
                    img_array = np.array(img)
                    
                    # These will safely return defaults if cv2 is not available
                    has_pattern, pattern_mask = self._detect_watermark_pattern(img_array)
                    if has_pattern:
                        print(f"   🔍 Detected watermark pattern in image")
                        img_array = self._remove_periodic_watermark(img_array, pattern_mask)
                    
                    img_array = self._adaptive_histogram_equalization(img_array)
                    img_array = self._bilateral_filter(img_array)
                    img_array = self._enhance_text_regions(img_array)
                    
                    # Convert back to PIL Image
                    img = Image.fromarray(img_array)
                else:
                    print(f"   ⚠️ Advanced watermark removal requested but OpenCV not available")
            
            # Apply basic PIL enhancements (always works)
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.5)
            
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(1.1)
            
            img = img.filter(ImageFilter.SHARPEN)
            
            # Check if we should save cleaned images
            save_cleaned = os.getenv("SAVE_CLEANED_IMAGES", "1") == "1"
            
            if save_cleaned:
                # Save to permanent location
                cleaned_dir = os.path.join(self.translated_images_dir, "cleaned")
                os.makedirs(cleaned_dir, exist_ok=True)
                
                base_name = os.path.basename(image_path)
                name, ext = os.path.splitext(base_name)
                cleaned_path = os.path.join(cleaned_dir, f"{name}_cleaned{ext}")
                
                img.save(cleaned_path, optimize=True)
                print(f"   💾 Saved cleaned image: {cleaned_path}")
                
                return cleaned_path  # Return path to cleaned image
            else:
                # Save to temporary file
                import tempfile
                _, ext = os.path.splitext(image_path)
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                    img.save(tmp.name, optimize=False)
                    if not getattr(self, "_suppress_image_detail_logs", False):
                        print(f"   📝 Created temp cleaned image")
                    return tmp.name  # Return temp path
            
        except Exception as e:
            logger.warning(f"Could not preprocess image: {e}")
            return image_path  # Return original on error
            
    @requires_cv2
    def _detect_watermark_pattern(self, img_array: np.ndarray) -> Tuple[bool, Optional[np.ndarray]]:
        """Detect repeating watermark patterns using FFT"""
        try:
            # Convert to grayscale for pattern detection
            if len(img_array.shape) == 3:
                gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = img_array
            
            # Apply FFT to detect periodicity
            f_transform = np.fft.fft2(gray)
            f_shift = np.fft.fftshift(f_transform)
            magnitude = np.log(np.abs(f_shift) + 1)  # Log scale for better visualization
            
            # Look for peaks that indicate repeating patterns
            mean_mag = np.mean(magnitude)
            std_mag = np.std(magnitude)
            threshold = mean_mag + 2 * std_mag
            
            # Create binary mask of high-frequency components
            pattern_mask = magnitude > threshold
            
            # Exclude center (DC component) - represents average brightness
            center_y, center_x = pattern_mask.shape[0] // 2, pattern_mask.shape[1] // 2
            pattern_mask[center_y-10:center_y+10, center_x-10:center_x+10] = False
            
            # Count significant peaks
            pattern_threshold = int(os.getenv("WATERMARK_PATTERN_THRESHOLD", "10"))
            peak_count = np.sum(pattern_mask)
            
            # If we have significant peaks, there's likely a repeating pattern
            has_pattern = peak_count > pattern_threshold
            
            return has_pattern, pattern_mask if has_pattern else None
            
        except Exception as e:
            logger.warning(f"Pattern detection failed: {e}")
            return False, None
            
    @requires_cv2
    def _remove_periodic_watermark(self, img_array: np.ndarray, pattern_mask: np.ndarray) -> np.ndarray:
        """Remove periodic watermark using frequency domain filtering"""
        try:
            result = img_array.copy()
            
            # Process each color channel
            for channel in range(img_array.shape[2] if len(img_array.shape) == 3 else 1):
                if len(img_array.shape) == 3:
                    gray = img_array[:, :, channel]
                else:
                    gray = img_array
                
                # Apply FFT
                f_transform = np.fft.fft2(gray)
                f_shift = np.fft.fftshift(f_transform)
                
                # Apply notch filter to remove periodic components
                f_shift[pattern_mask] = 0
                
                # Inverse FFT
                f_ishift = np.fft.ifftshift(f_shift)
                img_filtered = np.fft.ifft2(f_ishift)
                img_filtered = np.real(img_filtered)
                
                # Ensure values are in valid range
                img_filtered = np.clip(img_filtered, 0, 255)
                
                if len(img_array.shape) == 3:
                    result[:, :, channel] = img_filtered
                else:
                    result = img_filtered
            
            return result.astype(np.uint8)
            
        except Exception as e:
            logger.warning(f"Watermark removal failed: {e}")
            return img_array
            
    @requires_cv2
    def _adaptive_histogram_equalization(self, img_array: np.ndarray) -> np.ndarray:
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        try:
            # Convert to LAB color space for better results
            lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            
            # Split channels
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel only
            clahe_limit = float(os.getenv("WATERMARK_CLAHE_LIMIT", "3.0"))
            clahe = cv2.createCLAHE(clipLimit=clahe_limit, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Merge channels back
            lab = cv2.merge([l, a, b])
            
            # Convert back to RGB
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            
            return enhanced
            
        except Exception as e:
            logger.warning(f"Adaptive histogram equalization failed: {e}")
            return img_array
    
    @requires_cv2
    def _bilateral_filter(self, img_array: np.ndarray) -> np.ndarray:
        """Apply bilateral filter for edge-preserving denoising"""
        try:
            # Bilateral filter removes noise while keeping edges sharp
            filtered = cv2.bilateralFilter(
                img_array, 
                d=9,
                sigmaColor=75,
                sigmaSpace=75
            )
            return filtered
            
        except Exception as e:
            logger.warning(f"Bilateral filtering failed: {e}")
            return img_array
    
    @requires_cv2
    def _enhance_text_regions(self, img_array: np.ndarray) -> np.ndarray:
        """Specifically enhance regions likely to contain text"""
        try:
            # Convert to grayscale for text detection
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            
            # Step 1: Detect text regions using gradient analysis
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
            
            # Normalize gradient
            gradient_magnitude = (gradient_magnitude / gradient_magnitude.max() * 255).astype(np.uint8)
            
            # Step 2: Create text probability mask
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            gradient_density = cv2.morphologyEx(gradient_magnitude, cv2.MORPH_CLOSE, kernel)
            
            # Threshold to get text regions
            _, text_mask = cv2.threshold(gradient_density, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Dilate to connect text regions
            text_mask = cv2.dilate(text_mask, kernel, iterations=2)
            
            # Step 3: Enhance contrast in text regions
            enhanced = img_array.copy()
            
            # Create 3-channel mask
            text_mask_3ch = cv2.cvtColor(text_mask, cv2.COLOR_GRAY2RGB) / 255.0
            
            # Apply enhancement only to text regions
            enhanced = enhanced.astype(np.float32)
            enhanced = enhanced * (1 + (0.2 * text_mask_3ch))  # 20% enhancement in text regions
            enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
            
            return enhanced
            
        except Exception as e:
            logger.warning(f"Text region enhancement failed: {e}")
            return img_array
    
    def translate_image(self, image_path: str, context: str = "", check_stop_fn=None, api_context: Optional[str] = None,
                        combined_ocr_prefix: str = "") -> Optional[str]:
        """
        Translate text in an image using vision API - with chunking for tall images and stop support
        """
        processed_path = None
        compressed_path = None
        previous_api_context = None
        had_previous_api_context = False
        
        try:
            try:
                self._image_call_status_tls.status = None
            except Exception:
                pass

            if api_context:
                try:
                    previous_api_context = getattr(self._image_api_context_tls, "context")
                    had_previous_api_context = True
                except AttributeError:
                    had_previous_api_context = False
                self._image_api_context_tls.context = str(api_context).strip()

            self.current_image_path = image_path
            # Check for stop at the beginning
            if _stop_new_vision_work_requested(check_stop_fn):
                self._mark_image_call_cancelled()
                return None

            print(f"   🔍 translate_image called for: {image_path}")

            self._preserve_current_image = False
            
            if not os.path.exists(image_path):
                logger.warning(f"Image not found: {image_path}")
                print(f"   ❌ Image file does not exist!")
                return None
            
            # Get configuration
            hide_label = os.getenv("HIDE_IMAGE_TRANSLATION_LABEL", "0") == "1"
            
            # Apply compression FIRST if enabled
            compressed_path = image_path
            if os.getenv("ENABLE_IMAGE_COMPRESSION", "0") == "1":
                compressed_path = self.compress_image(image_path)
                # If compression produced a different file, use it
                if compressed_path != image_path:
                    print(f"   🗜️ Using compressed image for translation")

            if _stop_new_vision_work_requested(check_stop_fn):
                self._mark_image_call_cancelled()
                return None
            
            # Apply watermark preprocessing (on compressed image if applicable)
            processed_path = self.preprocess_image_for_watermarks(compressed_path)

            if _stop_new_vision_work_requested(check_stop_fn):
                self._mark_image_call_cancelled()
                return None
            
            # Open and process the image (now using processed_path)
            with open_image(processed_path) as img:
                width, height = img.size
                aspect_ratio = width / height if height > 0 else 1
                print(f"   📐 Image dimensions: {width}x{height}, aspect ratio: {aspect_ratio:.2f}")
                
                # Convert to RGB if necessary
                if img.mode not in ('RGB', 'RGBA'):
                    img = img.convert('RGB')
                
                # Determine if it's a long text image
                is_long_text = height > self.webnovel_min_height and aspect_ratio < 0.5
                
                # Process chunks or single image
                if height > self.chunk_height:
                    # Check if single API mode is enabled
                    if self._use_ocr_first_pipeline():
                        print("   🔎 Vision OCR-first mode enabled; OCRing tall-image chunks, then translating combined OCR once")
                        translated_text = self._process_image_chunks(
                            img,
                            width,
                            height,
                            context,
                            check_stop_fn,
                            combined_ocr_prefix=combined_ocr_prefix,
                        )
                    elif os.getenv("SINGLE_API_IMAGE_CHUNKS", "1") == "1":
                        translated_text = self._process_image_chunks_single_api(img, width, height, context, check_stop_fn)
                    else:
                        translated_text = self._process_image_chunks(img, width, height, context, check_stop_fn)
                else:
                    translated_text = self._process_single_image(img, context, check_stop_fn)
                
                if not translated_text:
                    return None

                if _stop_new_vision_work_requested(check_stop_fn):
                    self._mark_image_call_cancelled()
                    return None
            
            # Store the result for caching (use original path as key)
            self.processed_images[image_path] = translated_text
            
            # Save translation for debugging
            self._save_translation_debug(image_path, translated_text)

            if _stop_new_vision_work_requested(check_stop_fn):
                self._mark_image_call_cancelled()
                return None
            
            # Create HTML output - use processed_path for the image reference
            # Handle cross-drive paths on Windows
            try:
                img_rel_path = os.path.relpath(processed_path, self.output_dir)
            except ValueError as e:
                # This happens when paths are on different drives in Windows
                print(f"   ⚠️ Cross-drive path detected, copying image to output directory")
                
                # Copy the processed image to the output directory's images folder
                import shutil
                images_output_dir = os.path.join(self.output_dir, "images")
                os.makedirs(images_output_dir, exist_ok=True)
                
                # Generate a unique filename to avoid conflicts
                base_name = os.path.basename(processed_path)
                dest_path = os.path.join(images_output_dir, base_name)
                
                # Handle potential naming conflicts
                if os.path.exists(dest_path):
                    name, ext = os.path.splitext(base_name)
                    counter = 1
                    while os.path.exists(dest_path):
                        dest_path = os.path.join(images_output_dir, f"{name}_{counter}{ext}")
                        counter += 1
                
                # Copy the file
                shutil.copy2(processed_path, dest_path)
                print(f"   📋 Copied image to: {dest_path}")
                
                # Calculate relative path from the copied location
                img_rel_path = os.path.relpath(dest_path, self.output_dir)
                
                # Update processed_path for cleanup logic
                processed_path = dest_path

            if _stop_new_vision_work_requested(check_stop_fn):
                self._mark_image_call_cancelled()
                return None
            
            html_output = self._create_html_output(img_rel_path, translated_text, is_long_text, 
                                                 hide_label, _stop_new_vision_work_requested(check_stop_fn))
            
            return html_output
            
        except Exception as e:
            is_cancelled = False
            try:
                is_cancelled = isinstance(e, UnifiedClientError) and getattr(e, "error_type", None) == "cancelled"
            except Exception:
                is_cancelled = False
            if is_cancelled or "stopped by user" in str(e).lower() or "cancelled" in str(e).lower():
                self._mark_image_call_cancelled()
                self._log_image_stop_once(f"   ⏹️ Image translation cancelled: {e}", check_stop_fn)
                return None

            logger.error(f"Error translating image {image_path}: {e}")
            print(f"   ❌ Exception in translate_image: {e}")
            import traceback
            traceback.print_exc()
            return None
            
        finally:
            # Clean up temp files if they were created
            # Clean up compressed file if it's temporary
            if compressed_path and compressed_path != image_path:
                if not os.getenv("SAVE_COMPRESSED_IMAGES", "0") == "1":
                    try:
                        if os.path.exists(compressed_path):
                            os.unlink(compressed_path)
                            print(f"   🧹 Cleaned up temp compressed file")
                    except Exception as e:
                        logger.warning(f"Could not delete temp compressed file: {e}")
            
            # Clean up processed file if it's temporary
            if processed_path and processed_path != image_path and processed_path != compressed_path:
                if not os.getenv("SAVE_CLEANED_IMAGES", "0") == "1":
                    try:
                        if os.path.exists(processed_path):
                            os.unlink(processed_path)
                            print(f"   🧹 Cleaned up temp processed file")
                    except Exception as e:
                        logger.warning(f"Could not delete temp processed file: {e}")
            if api_context:
                try:
                    if had_previous_api_context:
                        self._image_api_context_tls.context = previous_api_context
                    else:
                        delattr(self._image_api_context_tls, "context")
                except Exception:
                    pass

    def ocr_image(self, image_path: str, context: str = "", check_stop_fn=None, image_idx=None, chapter_num=None, image_basename=None) -> Optional[str]:
        """OCR an image and save/reuse OCR text without running the translation phase."""
        processed_path = None
        compressed_path = None
        try:
            effective_image_idx = image_idx if image_idx is not None else getattr(self, 'current_image_index', None)
            effective_chapter_num = chapter_num if chapter_num is not None else getattr(self, 'current_chapter_num', None)
            effective_image_basename = image_basename or os.path.basename(image_path)
            self.current_image_path = image_path
            self._preserve_current_image = False
            self.record_vision_ocr_summary(seen=1)
            if check_stop_fn and check_stop_fn():
                self.finish_vision_ocr_progress_cancelled()
                return None
            if not os.path.exists(image_path):
                print(f"   ❌ Image file does not exist: {image_path}")
                return None

            disk_ocr = self._load_saved_ocr_text(
                kind="single",
                image_basename=effective_image_basename,
                image_idx=effective_image_idx,
                chapter_num=effective_chapter_num,
            )
            if disk_ocr:
                self.mark_vision_ocr_progress_cached_done()
                if self._is_ocr_no_response(disk_ocr):
                    self._preserve_current_image = True
                    self.record_vision_ocr_summary(cache_no_text=1)
                    return None
                self.record_vision_ocr_summary(cache_hits=1)
                return disk_ocr.strip()

            compressed_path = image_path
            if os.getenv("ENABLE_IMAGE_COMPRESSION", "0") == "1":
                compressed_path = self.compress_image(image_path)

            processed_path = self.preprocess_image_for_watermarks(compressed_path)
            with open_image(processed_path) as img:
                width, height = img.size
                if not getattr(self, "_suppress_image_detail_logs", False):
                    print(f"   📐 OCR image dimensions: {width}x{height}")
                if img.mode not in ('RGB', 'RGBA'):
                    img = img.convert('RGB')
                if height > self.chunk_height:
                    return self._process_image_chunks_ocr_first_combined(
                        img,
                        width,
                        height,
                        context,
                        check_stop_fn,
                        translate_after=False,
                        image_basename=effective_image_basename,
                        image_idx=effective_image_idx,
                        chapter_num=effective_chapter_num,
                        image_path=image_path,
                    )
                image_bytes = self._image_to_bytes_with_compression(img)
                ocr_text = self._call_vision_ocr_api(
                    image_bytes,
                    context,
                    check_stop_fn,
                    image_basename=effective_image_basename,
                    image_idx=effective_image_idx,
                    chapter_num=effective_chapter_num,
                )
                if self._is_ocr_no_response(ocr_text):
                    self._preserve_current_image = True
                    self.record_vision_ocr_summary(no_text=1)
                    return None
                return ocr_text
        except Exception as e:
            is_cancelled = False
            try:
                is_cancelled = isinstance(e, UnifiedClientError) and getattr(e, "error_type", None) == "cancelled"
            except Exception:
                is_cancelled = False
            if is_cancelled or "stopped by user" in str(e).lower() or "cancelled" in str(e).lower():
                self.finish_vision_ocr_progress_cancelled()
                return None
            print(f"   ❌ Exception in ocr_image: {e}")
            logger.error(f"Error OCRing image {image_path}: {e}")
            return None
        finally:
            if compressed_path and compressed_path != image_path and os.getenv("SAVE_COMPRESSED_IMAGES", "0") != "1":
                try:
                    if os.path.exists(compressed_path):
                        os.unlink(compressed_path)
                except Exception:
                    pass
            if processed_path and processed_path != image_path and processed_path != compressed_path and os.getenv("SAVE_CLEANED_IMAGES", "0") != "1":
                try:
                    if os.path.exists(processed_path):
                        os.unlink(processed_path)
                except Exception:
                    pass


    def _process_single_image(self, img, context, check_stop_fn):
        """Process a single image that doesn't need chunking"""
        
        # Clear any previous context
        self.image_chunk_context = []
        
        # Check for stop before processing
        if _stop_new_vision_work_requested(check_stop_fn):
            self._mark_image_call_cancelled()
            return None

        print(f"   👍 Image height OK ({img.height}px), processing as single image...")

        # Convert image to bytes using compression settings
        image_bytes = self._image_to_bytes_with_compression(img)

        if _stop_new_vision_work_requested(check_stop_fn):
            self._mark_image_call_cancelled()
            return None
        
        # Call API
        translation = self._call_vision_api(image_bytes, context, check_stop_fn)

        if _stop_new_vision_work_requested(check_stop_fn):
            self._mark_image_call_cancelled()
            return None
        
        if translation:
            if self.remove_ai_artifacts != "off":
                translation = self._clean_translation_response(translation)
            # Sanitize invalid glyphs without changing valid punctuation width/forms.
            translation = self._sanitize_unicode_characters(translation)
            return translation
        else:
            if not _stop_new_vision_work_requested(check_stop_fn) and not self.last_image_call_was_cancelled():
                print(f"   ❌ Translation returned empty result")
            return None

    def _use_ocr_first_pipeline(self) -> bool:
        """Return True when Vision mode should OCR images before text translation."""
        output_mode = os.getenv("OUTPUT_MODE", "").strip().lower()
        force = os.getenv("VISION_OCR_FIRST", "auto").strip().lower()
        if force in ("0", "false", "no", "off"):
            return False
        if force in ("1", "true", "yes", "on"):
            return True
        return output_mode == "vision"

    @staticmethod
    def _is_ocr_no_response(text) -> bool:
        """Return True when the OCR model used the cover/illustration sentinel."""
        if text is None:
            return False
        normalized = str(text).strip()
        normalized = re.sub(r'^[\s"`\'*_~]+|[\s"`\'*_~.。!！]+$', '', normalized).strip()
        return normalized.lower() == "no"

    def _vision_ocr_client_for_worker(self):
        """Use one UnifiedClient per OCR worker when the dedicated Vision pool is active."""
        use_vision_pool = (
            os.getenv("USE_VISION_KEYS", "0") == "1"
            or os.getenv("USE_QA_SCAN_KEYS", "0") == "1"
        )
        if not use_vision_pool or os.getenv("BATCH_TRANSLATION", "0") != "1":
            return self.client

        worker_client = getattr(self._vision_ocr_worker_clients, "client", None)
        if worker_client is not None:
            return worker_client

        base_api_key = getattr(self.client, "original_api_key", None) or getattr(self.client, "api_key", "")
        base_model = getattr(self.client, "original_model", None) or getattr(self.client, "model", "")
        output_dir = getattr(self.client, "output_dir", None) or self.output_dir
        worker_client = UnifiedClient(base_api_key, base_model, output_dir=output_dir)
        worker_client.context = "vision_ocr"
        try:
            worker_client._stop_callback = getattr(self.client, "_stop_callback", None)
        except Exception:
            pass
        try:
            worker_client.use_fallback_keys = getattr(self.client, "use_fallback_keys", False)
            worker_client.use_main_key_fallback = getattr(self.client, "use_main_key_fallback", True)
            worker_client._use_main_key_fallback = getattr(self.client, "_use_main_key_fallback", True)
        except Exception:
            pass
        self._vision_ocr_worker_clients.client = worker_client
        return worker_client

    def _call_vision_ocr_api(
        self,
        image_data,
        assistant_prompt,
        check_stop_fn,
        chunk_idx=None,
        total_chunks=None,
        image_basename=None,
        image_idx=None,
        chapter_num=None,
    ):
        """OCR an image/chunk using the dedicated Vision OCR prompt."""
        api_client = self._vision_ocr_client_for_worker()
        messages = [{"role": "system", "content": self.vision_ocr_prompt}]
        user_prompt_template = (self.vision_ocr_user_prompt or DEFAULT_VISION_OCR_USER_PROMPT).strip()
        context_text = (assistant_prompt or "").strip()
        if "{context}" in user_prompt_template:
            user_prompt = user_prompt_template.replace("{context}", context_text).strip()
        elif context_text:
            user_prompt = f"{user_prompt_template}\n\nContext:\n{context_text}".strip()
        else:
            user_prompt = user_prompt_template
        messages.append({"role": "user", "content": user_prompt})
        messages = _apply_direct_text_message_overrides(messages)

        if _stop_new_vision_work_requested(check_stop_fn):
            raise UnifiedClientError("Vision OCR stopped by user", error_type="cancelled")

        effective_chapter_num = chapter_num if chapter_num is not None else getattr(self, 'current_chapter_num', None)
        effective_image_idx = image_idx if image_idx is not None else getattr(self, 'current_image_index', 0)
        if effective_chapter_num is not None:
            chunk_suffix = f"_chunk_{chunk_idx:03d}" if chunk_idx is not None else ""
            try:
                chapter_part = f"{int(effective_chapter_num):03d}"
            except Exception:
                chapter_part = str(effective_chapter_num)
            api_client.set_output_filename(
                f"ocr_{chapter_part}_Chapter_{effective_chapter_num}_image_{effective_image_idx}{chunk_suffix}.txt"
            )

        retry_timeout_enabled = os.getenv("RETRY_TIMEOUT", "1") == "1"
        chunk_timeout = int(os.getenv("CHUNK_TIMEOUT", "1800")) if retry_timeout_enabled else None
        chapter_context = None
        if effective_chapter_num is not None:
            chapter_context = {"chapter": effective_chapter_num}
            if chunk_idx is not None and total_chunks is not None:
                chapter_context.update({"chunk": chunk_idx, "total_chunks": total_chunks})

        self.record_vision_ocr_summary(api_requests=1)
        ocr_request_started = {"value": False}

        def _mark_ocr_progress_on_send():
            ocr_request_started["value"] = True
            self.mark_vision_ocr_progress_started()

        try:
            ocr_response, finish_reason = send_image_with_interrupt(
                api_client,
                messages,
                image_data,
                self.temperature,
                self.image_max_tokens,
                check_stop_fn,
                chunk_timeout,
                'vision_ocr',
                chapter_context=chapter_context,
                before_send_callback=_mark_ocr_progress_on_send,
            )
        finally:
            if ocr_request_started["value"]:
                self.mark_vision_ocr_progress_done()

        if finish_reason in ["length", "max_tokens"]:
            print("   ⚠️ OCR response was truncated. Consider increasing Max tokens.")

        ocr_text = (ocr_response or "").strip()
        if self.remove_ai_artifacts != "off":
            ocr_text = self._clean_translation_response(ocr_text)
        ocr_text = self._sanitize_unicode_characters(ocr_text)
        self._save_ocr_text(
            ocr_text,
            kind="chunks" if chunk_idx is not None else "single",
            image_basename=image_basename,
            chunk_idx=chunk_idx,
            image_idx=effective_image_idx,
            chapter_num=effective_chapter_num,
        )
        return ocr_text.strip()

    # ------------------------------------------------------------------
    # Finished image translations, kept so that translating a chapter's prose again
    # does not translate its images again (<output>/OCR/translations/reuse)
    # ------------------------------------------------------------------

    @contextmanager
    def reusing_saved_translations(self, enabled=True):
        """Within the block, an image request identical to a finished one takes its saved answer."""
        tls = self.__dict__.setdefault('_image_reuse_tls', threading.local())
        previous = getattr(tls, 'enabled', False)
        tls.enabled = bool(enabled)
        try:
            yield self
        finally:
            tls.enabled = previous

    def _saved_translation_path(self, messages, image_data=None):
        """The file of this exact request: another model, prompt, glossary entry or picture is another file."""
        digest = hashlib.sha256()
        model = os.getenv("MODEL", "").strip() or str(getattr(self.client, "model", "") or "")
        digest.update(json.dumps([model, messages], ensure_ascii=False, sort_keys=True, default=str).encode("utf-8"))
        if image_data is not None:
            digest.update(image_data if isinstance(image_data, (bytes, bytearray)) else str(image_data).encode("utf-8"))
        return os.path.join(self.ocr_dir, "translations", "reuse", digest.hexdigest()[:40] + ".json")

    def _load_saved_translation(self, path):
        if not getattr(self.__dict__.get('_image_reuse_tls'), 'enabled', False):
            return None
        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = json.load(f).get("text")
        except (OSError, ValueError, AttributeError):
            return None
        if not isinstance(text, str) or not text.strip():
            return None
        print("   ♻️ Image text unchanged since its last translation; using the saved translation")
        return text

    def _store_saved_translation(self, path, text, finish_reason=None):
        """Keep a complete answer. Truncated, refused and error answers are never reused."""
        if not text or not str(text).strip():
            return
        if str(finish_reason or "stop").strip().lower() not in ("stop", "end_turn", "stop_sequence", "completed", "none"):
            return
        try:
            from TransateKRtoEN import is_qa_failed_response
            if is_qa_failed_response(text):
                return
        except ImportError:
            pass
        temp_path = f"{path}.{uuid.uuid4().hex}.tmp"
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump({"text": str(text)}, f, ensure_ascii=False)
            os.replace(temp_path, path)
        except OSError as e:
            print(f"   ⚠️ Could not save the image translation for reuse: {e}")

    def _translate_ocr_text(self, ocr_text, assistant_prompt, check_stop_fn):
        """Translate OCR text as a normal text request."""
        self.last_vision_translation_finish_reason = None
        self.last_vision_translation_error = None
        if not ocr_text or not ocr_text.strip():
            print("   ℹ️ OCR returned no readable text")
            return None

        if self._is_ocr_no_response(ocr_text):
            print("   OCR marked image as cover/illustration; skipping OCR translation")
            return None

        if _stop_new_vision_work_requested(check_stop_fn):
            print("   ❌ Stopped before OCR text translation")
            self.last_vision_translation_finish_reason = "cancelled"
            return None

        system_prompt = self._prepare_vision_ocr_translation_prompt(ocr_text, check_stop_fn)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": self._format_vision_ocr_translation_user_prompt(assistant_prompt, ocr_text)}
        ]

        single_pass_enabled = False
        try:
            from TransateKRtoEN import _build_single_pass_glossary_messages, _single_pass_glossary_mode
            single_pass_enabled = bool(_single_pass_glossary_mode())
            if single_pass_enabled:
                messages = _build_single_pass_glossary_messages(messages, ocr_text)
        except Exception as e:
            print(f"   ⚠️ Vision Single Pass Glossary setup skipped: {e}")

        messages = _apply_direct_text_message_overrides(messages)

        saved_path = self._saved_translation_path(messages)
        saved_translation = self._load_saved_translation(saved_path)
        if saved_translation:
            return saved_translation

        if hasattr(self, 'current_chapter_num'):
            chapter_num = self.current_chapter_num
            image_idx = getattr(self, 'current_image_index', 0)
            self.client.set_output_filename(f"response_{chapter_num:03d}_Chapter_{chapter_num}_image_{image_idx}.html")

        retry_timeout_enabled = os.getenv("RETRY_TIMEOUT", "1") == "1"
        chunk_timeout = int(os.getenv("CHUNK_TIMEOUT", "1800")) if retry_timeout_enabled else None

        try:
            chapter_context = None
            chapter_num_for_context = getattr(self, 'current_chapter_num', None)
            if chapter_num_for_context is not None:
                chapter_context = {"chapter": chapter_num_for_context}
            response = send_text_with_interrupt(
                self.client,
                messages,
                self.temperature,
                self.image_max_tokens,
                stop_check_fn=check_stop_fn,
                chunk_timeout=chunk_timeout,
                context='translation',
                chapter_context=chapter_context,
            )
        except UnifiedClientError as e:
            err_text = str(e).lower()
            self.last_vision_translation_error = str(e)
            if getattr(e, "error_type", None) == "prohibited_content" or "content blocked" in err_text or "recitation" in err_text:
                self.last_vision_translation_finish_reason = "prohibited_content"
                print("   🚫 Vision OCR translation hit content filter/prohibited content")
                return None
            if getattr(e, "error_type", None) == "cancelled" or "stopped by user" in err_text or "cancelled" in err_text:
                self.last_vision_translation_finish_reason = "cancelled"
                return None
            raise

        finish_reason = None
        if isinstance(response, tuple):
            finish_reason = response[1] if len(response) > 1 else None
            response = response[0]
        else:
            finish_reason = getattr(response, 'finish_reason', None)

        truncation_exhausted = False
        try:
            tls_client = self.client._get_thread_local_client() if hasattr(self.client, '_get_thread_local_client') else None
            if tls_client is not None and getattr(tls_client, "_truncation_retries_exhausted", False):
                truncation_exhausted = True
                tls_client._truncation_retries_exhausted = False
        except Exception:
            pass
        try:
            if getattr(self.client, "_truncation_retries_exhausted", False):
                truncation_exhausted = True
                self.client._truncation_retries_exhausted = False
        except Exception:
            pass

        if truncation_exhausted and finish_reason not in ("content_filter", "prohibited_content", "error"):
            finish_reason = "length"

        if finish_reason in ("content_filter", "prohibited_content", "error"):
            self.last_vision_translation_finish_reason = finish_reason
            return None

        if hasattr(response, 'content'):
            translated = response.content
        elif hasattr(response, 'text'):
            translated = response.text
        else:
            translated = str(response)

        translated = (translated or "").strip()
        if finish_reason:
            self.last_vision_translation_finish_reason = finish_reason

        retry_truncated_enabled = os.getenv("RETRY_TRUNCATED", "0") == "1"
        try:
            truncation_retry_limit = max(1, int(os.getenv("TRUNCATION_RETRY_ATTEMPTS", "1")))
        except Exception:
            truncation_retry_limit = 1
        retry_tokens_env = os.getenv("MAX_RETRY_TOKENS", "").strip()
        try:
            retry_max_tokens = int(retry_tokens_env) if retry_tokens_env else self.image_max_tokens
        except Exception:
            retry_max_tokens = self.image_max_tokens
        if retry_max_tokens <= 0:
            retry_max_tokens = self.image_max_tokens
        retry_max_tokens = max(int(self.image_max_tokens or 0), int(retry_max_tokens or 0))

        def _is_truncated_finish(reason):
            return str(reason or "").strip().lower() in (
                "length",
                "max_tokens",
                "max_length",
                "truncated",
                "incomplete",
                "stop_sequence_limit",
            )

        retry_attempt = 0
        while retry_truncated_enabled and _is_truncated_finish(finish_reason) and retry_attempt < truncation_retry_limit:
            if _stop_new_vision_work_requested(check_stop_fn):
                self.last_vision_translation_finish_reason = "cancelled"
                return None
            retry_attempt += 1
            print(
                f"   🔄 Vision OCR truncation retry {retry_attempt}/{truncation_retry_limit} "
                f"(finish_reason={finish_reason}, max_tokens={self.image_max_tokens} -> {retry_max_tokens})"
            )
            try:
                response = send_text_with_interrupt(
                    self.client,
                    messages,
                    self.temperature,
                    retry_max_tokens,
                    stop_check_fn=check_stop_fn,
                    chunk_timeout=chunk_timeout,
                    context='translation',
                    chapter_context=chapter_context,
                )
            except UnifiedClientError as e:
                err_text = str(e).lower()
                self.last_vision_translation_error = str(e)
                if getattr(e, "error_type", None) == "prohibited_content" or "content blocked" in err_text or "recitation" in err_text:
                    self.last_vision_translation_finish_reason = "prohibited_content"
                    print("   🚫 Vision OCR translation hit content filter/prohibited content")
                    return None
                if getattr(e, "error_type", None) == "cancelled" or "stopped by user" in err_text or "cancelled" in err_text:
                    self.last_vision_translation_finish_reason = "cancelled"
                    return None
                raise

            if isinstance(response, tuple):
                finish_reason = response[1] if len(response) > 1 else None
                response = response[0]
            else:
                finish_reason = getattr(response, 'finish_reason', None)

            if hasattr(response, 'content'):
                translated = response.content
            elif hasattr(response, 'text'):
                translated = response.text
            else:
                translated = str(response)
            translated = (translated or "").strip()
            if finish_reason:
                self.last_vision_translation_finish_reason = finish_reason
            if not _is_truncated_finish(finish_reason):
                if translated:
                    print(f"   ✅ Vision OCR truncation retry succeeded: {len(translated)} chars")
                break

        if retry_truncated_enabled and _is_truncated_finish(finish_reason) and retry_attempt >= truncation_retry_limit:
            print(f"   ⚠️ Vision OCR truncation retries exhausted ({truncation_retry_limit}); marking chapter TRUNCATED")

        if single_pass_enabled:
            try:
                from TransateKRtoEN import _split_single_pass_glossary_response, _persist_single_pass_glossary
                translated, glossary_block = _split_single_pass_glossary_response(translated)
                if glossary_block:
                    _persist_single_pass_glossary(
                        self.output_dir,
                        glossary_block,
                        chapter_num=getattr(self, 'current_chapter_num', None),
                        source_text=ocr_text,
                        chapter_file=os.path.basename(getattr(self, 'current_image_path', '')),
                    )
            except Exception as e:
                print(f"   ⚠️ Vision Single Pass Glossary persistence skipped: {e}")
        if self.remove_ai_artifacts != "off":
            translated = self._clean_translation_response(translated)
        translated = self._apply_extraction_output_format(translated)
        translated = self._sanitize_unicode_characters(translated)
        self._store_saved_translation(saved_path, translated.strip(), finish_reason)
        return translated.strip() or None

    def _apply_extraction_output_format(self, translated_text):
        """Apply the same markdown-to-HTML post-processing used by text translation."""
        extraction_method = os.getenv("TEXT_EXTRACTION_METHOD", os.getenv("EXTRACTION_MODE", "standard")).strip().lower()
        if extraction_method not in ("enhanced", "html2text", "markdown"):
            return translated_text
        if not translated_text or not str(translated_text).strip():
            return translated_text
        try:
            from TransateKRtoEN import convert_enhanced_text_to_html
            print("   🔄 Converting Vision OCR translated markdown back to HTML...")
            return convert_enhanced_text_to_html(
                translated_text,
                {
                    "enhanced_extraction": True,
                    "preserve_structure": True,
                    "markdown_provenance": {},
                },
            )
        except Exception as e:
            print(f"   ⚠️ Vision OCR markdown-to-HTML conversion skipped: {e}")
            return translated_text

    def _format_vision_ocr_translation_user_prompt(self, context, ocr_text):
        template = (self.vision_ocr_translation_user_prompt or DEFAULT_VISION_OCR_TRANSLATION_USER_PROMPT).strip()
        context_text = (context or "").strip()
        ocr_text = (ocr_text or "").strip()
        if "{context}" in template:
            template = template.replace("{context}", context_text)
        elif context_text:
            template = f"{context_text}\n\n{template}"
        if "{ocr_text}" in template:
            template = template.replace("{ocr_text}", ocr_text)
        else:
            template = f"{template}\n\n<OCR_TEXT>\n{ocr_text}\n</OCR_TEXT>"
        return template.strip()

    def _format_vision_ocr_combined_context_prompt(self, chunk_count, total_chunks, context, include_ocr_overlap_instruction=False):
        template = (self.vision_ocr_combined_context_prompt or DEFAULT_VISION_OCR_COMBINED_CONTEXT_PROMPT).strip()
        overlap_instruction = DEFAULT_VISION_OCR_OVERLAP_INSTRUCTION if include_ocr_overlap_instruction else ""
        replacements = {
            "{chunk_count}": str(chunk_count),
            "{total_chunks}": str(total_chunks),
            "{context}": (context or "").strip(),
            "{ocr_overlap_instruction}": overlap_instruction,
        }
        for placeholder, value in replacements.items():
            template = template.replace(placeholder, value)
        return template.strip()

    def _prepare_vision_ocr_translation_prompt(self, ocr_text, check_stop_fn):
        """Apply automatic glossary modes to OCR text before the final translation call."""
        chapter_ref = {
            "chapter_num": getattr(self, "current_chapter_num", None),
            "chapter_file": (
                getattr(self, "current_chapter_file", None)
                or os.getenv("CURRENT_CHAPTER_FILE", "").strip()
            ),
        }
        compression_source_text = ocr_text
        ocr_epub = (
            os.getenv("GLOSSARY_COMPRESSION_SOURCE_EPUB", "").strip()
            or os.getenv("VISION_OCR_SOURCE_EPUB", "").strip()
        )
        if ocr_epub and os.path.exists(ocr_epub):
            try:
                from vision_ocr_source_epub import load_ocr_epub_text
                epub_text = load_ocr_epub_text(ocr_epub, chapter_ref)
                if epub_text:
                    compression_source_text = epub_text
            except Exception as e:
                print(f"   ⚠️ OCR EPUB glossary compression source unavailable: {e}")

        system_prompt = self.system_prompt
        manual_glossary_path = getattr(self, "manual_glossary_path", None) or os.getenv("MANUAL_GLOSSARY", "").strip()
        base_system_prompt = getattr(self, "base_system_prompt", None)
        if manual_glossary_path and base_system_prompt and os.path.exists(manual_glossary_path):
            try:
                from TransateKRtoEN import build_system_prompt
                system_prompt = build_system_prompt(
                    base_system_prompt,
                    manual_glossary_path,
                    source_text=compression_source_text,
                    chapter_ref=chapter_ref,
                )
            except Exception as e:
                print(f"   ⚠️ Vision OCR manual glossary prompt rebuild failed: {e}")

        mode = (os.getenv("AUTO_GLOSSARY_MODE") or "").strip().lower()
        if mode in ("single_pass", "single-pass", "off", "no_glossary", "off_fuzzy_automap", "off_no_automap", ""):
            return system_prompt
        if mode not in ("minimal", "balanced", "full"):
            return system_prompt

        glossary_path = None
        if os.getenv("VISION_GLOSSARY_PREPASS_DONE", "0") != "1":
            progress_refs = self._current_vision_glossary_progress_refs()
            glossary_path = self._ensure_vision_ocr_glossary(
                ocr_text,
                mode,
                check_stop_fn,
                progress_refs=progress_refs,
            )
        if not glossary_path:
            glossary_path = self._find_vision_glossary_file()
        if not glossary_path:
            return system_prompt

        try:
            with open(glossary_path, 'r', encoding='utf-8') as f:
                glossary_text = f.read()
            if not glossary_text.strip():
                return system_prompt
            if os.getenv("COMPRESS_GLOSSARY_PROMPT", "0") == "1":
                try:
                    from glossary_compressor import compress_glossary
                    compression_source_text = ocr_text
                    ocr_epub = (
                        os.getenv("GLOSSARY_COMPRESSION_SOURCE_EPUB", "").strip()
                        or os.getenv("VISION_OCR_SOURCE_EPUB", "").strip()
                    )
                    chapter_ref = {
                        "chapter_num": getattr(self, "current_chapter_num", None),
                        "chapter_file": (
                            getattr(self, "current_chapter_file", None)
                            or os.getenv("CURRENT_CHAPTER_FILE", "").strip()
                        ),
                    }
                    if ocr_epub and os.path.exists(ocr_epub):
                        try:
                            from vision_ocr_source_epub import load_ocr_epub_text
                            epub_text = load_ocr_epub_text(ocr_epub, chapter_ref)
                            if epub_text:
                                compression_source_text = epub_text
                        except Exception as e:
                            print(f"   ⚠️ OCR EPUB glossary compression source unavailable: {e}")
                    original_length = len(glossary_text)
                    glossary_text = compress_glossary(
                        glossary_text,
                        compression_source_text,
                        glossary_format='auto',
                        glossary_path=glossary_path,
                        chapter_ref=chapter_ref,
                    )
                    compressed_length = len(glossary_text)
                    if original_length:
                        reduction_pct = (original_length - compressed_length) / original_length * 100
                        print(f"   🗜️ Vision OCR glossary compressed: {original_length:,} → {compressed_length:,} chars ({reduction_pct:.1f}%)")
                except Exception as e:
                    print(f"   ⚠️ Vision OCR glossary compression failed: {e}")
            append_prompt = os.getenv(
                "GLOSSARY_APPEND_PROMPT",
                "- Follow this reference glossary for consistent translation (Do not output any raw entries):\n"
            )
            print(f"   📑 Vision OCR glossary applied: {os.path.basename(glossary_path)}")
            return f"{system_prompt}\n\n{append_prompt}\n{glossary_text}"
        except Exception as e:
            print(f"   ⚠️ Failed to append Vision OCR glossary: {e}")
            return system_prompt

    def _find_vision_glossary_file(self):
        try:
            glossary_dir, json_path, csv_path, _progress_path = self._vision_ocr_glossary_paths()
            candidates = [
                csv_path,
                json_path,
                os.path.join(self.output_dir, "glossary.csv"),
                os.path.join(self.output_dir, "glossary.json"),
                os.path.join(glossary_dir, "vision_ocr_glossary.csv"),
                os.path.join(glossary_dir, "vision_ocr_glossary.json"),
            ]
            if os.path.isdir(glossary_dir):
                for name in os.listdir(glossary_dir):
                    lower_name = name.lower()
                    if lower_name.endswith(("_progress.json", "_glossary_progress.json")):
                        continue
                    if lower_name.endswith((".csv", ".json")):
                        candidates.append(os.path.join(glossary_dir, name))
            for path in candidates:
                if os.path.exists(path) and os.path.getsize(path) > 0:
                    return path
        except Exception:
            pass
        return None

    def _vision_ocr_glossary_paths(self):
        epub_path = os.getenv("EPUB_PATH", "").strip()
        if epub_path:
            base = os.path.splitext(os.path.basename(epub_path))[0]
        else:
            base = os.path.basename(os.path.abspath(self.output_dir or "")) or "book"
        if base.lower().endswith("_ocr"):
            base = base[:-4]
        override_root = (os.getenv("OUTPUT_DIRECTORY") or os.getenv("OUTPUT_DIR") or "").strip()
        if override_root:
            glossary_dir = os.path.join(os.path.abspath(override_root), "Glossary")
        else:
            glossary_dir = os.getenv("GLOSSARY_SHARED_DIR", "").strip()
            if not glossary_dir:
                glossary_dir = os.path.join(os.getcwd(), "Glossary")
        return (
            glossary_dir,
            os.path.join(glossary_dir, f"{base}_glossary.json"),
            os.path.join(glossary_dir, f"{base}_glossary.csv"),
            os.path.join(glossary_dir, f"{base}_glossary_progress.json"),
        )

    def _normalize_vision_glossary_progress_refs(self, progress_refs):
        refs = []
        for ref in progress_refs or []:
            if not isinstance(ref, dict):
                continue
            try:
                idx = int(ref.get("chapter_idx"))
            except (TypeError, ValueError):
                try:
                    num = int(ref.get("chapter_num"))
                    idx = max(0, num - 1)
                except (TypeError, ValueError):
                    continue
            try:
                actual = int(ref.get("chapter_num"))
            except (TypeError, ValueError):
                actual = idx + 1
            refs.append({
                "chapter_idx": idx,
                "chapter_num": actual,
                "chapter_file": os.path.basename(str(ref.get("chapter_file") or "")),
            })
        deduped = {}
        for ref in refs:
            deduped[ref["chapter_idx"]] = ref
        return [deduped[idx] for idx in sorted(deduped)]

    def _current_vision_glossary_progress_refs(self):
        """Return the current OPF/spine progress ref for inline Vision OCR glossary calls."""
        ref = getattr(self, "current_chapter_progress_ref", None)
        refs = self._normalize_vision_glossary_progress_refs([ref] if ref else [])
        if refs:
            return refs

        chapter_num = getattr(self, "current_chapter_num", None) or os.getenv("CURRENT_CHAPTER_NUM", "").strip()
        chapter_file = (
            getattr(self, "current_chapter_file", None)
            or os.getenv("CURRENT_CHAPTER_FILE", "").strip()
        )
        if chapter_num in (None, ""):
            return []

        try:
            num_value = int(float(chapter_num))
        except (TypeError, ValueError):
            return []

        fallback_ref = {
            "chapter_idx": max(0, num_value - 1),
            "chapter_num": num_value,
            "chapter_file": os.path.basename(str(chapter_file or "")),
        }

        try:
            _glossary_dir, _json_path, _csv_path, progress_path = self._vision_ocr_glossary_paths()
            if os.path.exists(progress_path):
                with open(progress_path, "r", encoding="utf-8") as f:
                    progress = json.load(f)
                chapters = progress.get("chapters", {}) if isinstance(progress, dict) else {}
                target_file = os.path.splitext(os.path.basename(str(chapter_file or "").lower()))[0]
                for key, info in chapters.items():
                    if not isinstance(info, dict):
                        continue
                    entry_file = ""
                    for file_key in ("output_file", "chapter_file", "original_basename", "filename", "source_filename"):
                        if info.get(file_key):
                            entry_file = os.path.splitext(os.path.basename(str(info.get(file_key)).lower()))[0]
                            break
                    try:
                        entry_num = int(info.get("actual_num") or info.get("chapter_num"))
                    except (TypeError, ValueError):
                        entry_num = None
                    file_matches = bool(target_file and entry_file and target_file == entry_file)
                    num_matches = entry_num == num_value
                    if file_matches or (num_matches and not target_file):
                        try:
                            entry_idx = int(info.get("chapter_index", key))
                        except (TypeError, ValueError):
                            entry_idx = fallback_ref["chapter_idx"]
                        return [{
                            "chapter_idx": entry_idx,
                            "chapter_num": entry_num or num_value,
                            "chapter_file": os.path.basename(str(chapter_file or info.get("output_file") or "")),
                        }]
        except Exception:
            pass

        return [fallback_ref]

    def _vision_glossary_progress_context(self, glossary_extractor, json_path, progress_path):
        return glossary_extractor.make_glossary_progress_context(
            progress_file=progress_path,
            output_file=json_path,
        )

    def _update_vision_ocr_glossary_progress(self, glossary_extractor, json_path, progress_refs, status, merged_refs=None, context=None):
        refs = self._normalize_vision_glossary_progress_refs(progress_refs)
        if not refs:
            return
        if context is None:
            _glossary_dir, _json_path, _csv_path, progress_path = self._vision_ocr_glossary_paths()
            context = self._vision_glossary_progress_context(glossary_extractor, json_path, progress_path)
        merged_ref_indices = {
            int(ref["chapter_idx"])
            for ref in self._normalize_vision_glossary_progress_refs(merged_refs)
        }
        progress = glossary_extractor.load_progress(context=context)
        chapters = progress.get("chapters", {}) if isinstance(progress.get("chapters"), dict) else {}
        for key, info in chapters.items():
            if not isinstance(info, dict):
                continue
            try:
                idx = int(info.get("chapter_index"))
            except (TypeError, ValueError):
                try:
                    idx = int(key)
                except (TypeError, ValueError):
                    continue
            raw_num = info.get("actual_num")
            if raw_num in (None, ""):
                raw_num = info.get("chapter_num")
            try:
                context.chapter_positions[idx] = int(raw_num)
                context.chapter_numbers[idx] = int(raw_num)
            except (TypeError, ValueError):
                pass
            for file_key in ("output_file", "chapter_file", "original_basename", "filename", "source_filename"):
                if info.get(file_key):
                    context.chapter_filenames[idx] = os.path.basename(str(info.get(file_key)))
                    break
        completed = list(progress.get("completed", []))
        failed = list(progress.get("failed", []))
        merged = list(progress.get("merged_indices", []))
        in_progress = list(progress.get("in_progress", []))
        indices = []
        for ref in refs:
            idx = int(ref["chapter_idx"])
            indices.append(idx)
            context.chapter_positions[idx] = int(ref["chapter_num"])
            context.chapter_numbers[idx] = int(ref["chapter_num"])
            context.total_chapters = max(int(context.total_chapters or 0), idx + 1)
            if ref.get("chapter_file"):
                context.chapter_filenames[idx] = ref["chapter_file"]

        index_set = set(indices)
        completed = [idx for idx in completed if idx not in index_set]
        failed = [idx for idx in failed if idx not in index_set]
        merged = [idx for idx in merged if idx not in index_set]
        in_progress = [idx for idx in in_progress if idx not in index_set]
        if status == "in_progress":
            in_progress.extend(indices)
        elif status == "completed":
            completed.extend(idx for idx in indices if idx not in merged_ref_indices)
            merged.extend(idx for idx in indices if idx in merged_ref_indices)
        elif status == "failed":
            failed.extend(indices)

        glossary_extractor.save_progress(
            completed,
            glossary_extractor._load_glossary_file(json_path),
            merged,
            failed=failed,
            in_progress=in_progress,
            context=context,
        )

    def update_vision_ocr_glossary_progress(self, progress_refs, status, merged_refs=None):
        """Write Vision OCR glossary progress even while OCR is still running."""
        with self.__class__._vision_ocr_glossary_file_lock:
            try:
                import extract_glossary_from_epub as glossary_extractor
                glossary_dir, json_path, _csv_path, progress_path = self._vision_ocr_glossary_paths()
                os.makedirs(glossary_dir, exist_ok=True)
                context = self._vision_glossary_progress_context(
                    glossary_extractor,
                    json_path,
                    progress_path,
                )
                self._update_vision_ocr_glossary_progress(
                    glossary_extractor,
                    json_path,
                    progress_refs,
                    status,
                    merged_refs=merged_refs,
                    context=context,
                )
            except Exception as e:
                print(f"   ⚠️ Vision OCR glossary progress update failed: {e}")

    def _update_vision_ocr_glossary_progress_locked(self, glossary_extractor, json_path, progress_refs, status, merged_refs=None, progress_path=None):
        """Write Vision OCR glossary status under the same lock as OCR progress patches."""
        with self.__class__._vision_ocr_glossary_file_lock:
            if not progress_path:
                _glossary_dir, _json_path, _csv_path, progress_path = self._vision_ocr_glossary_paths()
            context = self._vision_glossary_progress_context(
                glossary_extractor,
                json_path,
                progress_path,
            )
            self._update_vision_ocr_glossary_progress(
                glossary_extractor,
                json_path,
                progress_refs,
                status,
                merged_refs=merged_refs,
                context=context,
            )

    def update_vision_ocr_glossary_ocr_progress(self, progress_refs, done, total):
        """Patch OCR request progress into the Vision/Single Pass glossary progress file."""
        refs = self._normalize_vision_glossary_progress_refs(progress_refs)
        if not refs:
            return
        try:
            done = max(0, int(done))
            total = max(0, int(total))
        except (TypeError, ValueError):
            return
        if done <= 0 and total <= 0:
            return

        with self.__class__._vision_ocr_glossary_file_lock:
            _glossary_dir, _json_path, _csv_path, progress_path = self._vision_ocr_glossary_paths()
            if not os.path.exists(progress_path):
                self.update_vision_ocr_glossary_progress(refs, "in_progress")

            try:
                with open(progress_path, "r", encoding="utf-8") as f:
                    progress = json.load(f)
            except Exception as e:
                try:
                    self.update_vision_ocr_glossary_progress(refs, "in_progress")
                    with open(progress_path, "r", encoding="utf-8") as f:
                        progress = json.load(f)
                except Exception as e:
                    print(f"   ⚠️ Vision OCR glossary OCR progress read failed: {e}")
                    return

            chapters = progress.setdefault("chapters", {})
            completed = {
                int(value)
                for value in progress.get("completed", [])
                if str(value).lstrip("-").isdigit()
            }
            merged = {
                int(value)
                for value in progress.get("merged_indices", [])
                if str(value).lstrip("-").isdigit()
            }
            failed = [
                int(value)
                for value in progress.get("failed", [])
                if str(value).lstrip("-").isdigit()
            ]
            in_progress = [
                int(value)
                for value in progress.get("in_progress", [])
                if str(value).lstrip("-").isdigit()
            ]
            ocr_progress = {
                "done": min(done, total) if total else done,
                "total": total,
                "label": f"{min(done, total) if total else done}/{total}",
                "last_updated": time.time(),
            }
            for ref in refs:
                ref_idx = int(ref["chapter_idx"])
                ref_num = int(ref["chapter_num"])
                target_file = os.path.splitext(
                    os.path.basename(str(ref.get("chapter_file") or "").lower())
                )[0]
                target_key = None
                for key, info in chapters.items():
                    if not isinstance(info, dict):
                        continue
                    try:
                        entry_idx = int(info.get("chapter_index", key))
                    except (TypeError, ValueError):
                        entry_idx = None
                    try:
                        entry_num = int(info.get("actual_num") or info.get("chapter_num"))
                    except (TypeError, ValueError):
                        entry_num = None
                    entry_file = ""
                    for file_key in ("output_file", "chapter_file", "original_basename", "filename", "source_filename"):
                        if info.get(file_key):
                            entry_file = os.path.splitext(os.path.basename(str(info.get(file_key)).lower()))[0]
                            break
                    if entry_idx == ref_idx:
                        target_key = key
                        break
                    if entry_idx is None and target_file and entry_file and target_file == entry_file:
                        target_key = key
                        break
                    if entry_idx is None and not target_file and entry_num == ref_num:
                        target_key = key
                        break
                if target_key is None:
                    target_key = str(ref_idx)
                    chapters[target_key] = {
                        "chapter_index": ref_idx,
                        "actual_num": ref_num,
                        "chapter_num": ref_num,
                        "status": "in_progress",
                        "last_updated": time.time(),
                    }
                    if ref.get("chapter_file"):
                        chapters[target_key]["output_file"] = os.path.basename(str(ref.get("chapter_file") or ""))
                current_status = str(chapters[target_key].get("status") or "").lower().strip()
                if ref_idx in completed or ref_idx in merged or current_status in ("completed", "merged"):
                    failed = [idx for idx in failed if idx != ref_idx]
                    in_progress = [idx for idx in in_progress if idx != ref_idx]
                else:
                    chapters[target_key]["status"] = "in_progress"
                    failed = [idx for idx in failed if idx != ref_idx]
                    if ref_idx not in in_progress:
                        in_progress.append(ref_idx)
                chapters[target_key]["ocr_progress"] = dict(ocr_progress)
                chapters[target_key]["last_updated"] = time.time()
            done_indices = completed | merged
            if done_indices:
                failed = [idx for idx in failed if idx not in done_indices]
                in_progress = [idx for idx in in_progress if idx not in done_indices]
            progress["failed"] = failed
            progress["in_progress"] = in_progress

            tmp_path = None
            try:
                tmp_path = f"{progress_path}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(progress, f, ensure_ascii=False, indent=2)
                for attempt in range(8):
                    try:
                        os.replace(tmp_path, progress_path)
                        break
                    except OSError as e:
                        if getattr(e, "winerror", None) not in (5, 32) or attempt >= 7:
                            raise
                        time.sleep(0.05 * (2 ** attempt))
            except Exception as e:
                print(f"   ⚠️ Vision OCR glossary OCR progress write failed: {e}")
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

    def _ensure_vision_ocr_glossary(self, ocr_text, mode, check_stop_fn, progress_refs=None, merged_refs=None):
        """Generate/update glossary entries from OCR text for Vision mode."""
        if not ocr_text or not ocr_text.strip():
            return None
        if progress_refs is None:
            progress_refs = self._current_vision_glossary_progress_refs()
        progress_refs = self._normalize_vision_glossary_progress_refs(progress_refs)
        merged_refs = self._normalize_vision_glossary_progress_refs(merged_refs)
        try:
            import hashlib
            text_hash = hashlib.sha256(ocr_text.encode('utf-8', errors='ignore')).hexdigest()
            if text_hash in self._vision_glossary_processed_hashes:
                self.update_vision_ocr_glossary_progress(
                    progress_refs,
                    "completed",
                    merged_refs=merged_refs,
                )
                return self._find_vision_glossary_file()

            if check_stop_fn and check_stop_fn():
                self.update_vision_ocr_glossary_progress(progress_refs, "failed")
                return None

            import extract_glossary_from_epub as glossary_extractor
            glossary_dir, json_path, csv_path, progress_path = self._vision_ocr_glossary_paths()
            os.makedirs(glossary_dir, exist_ok=True)

            system_prompt, user_prompt = glossary_extractor.build_prompt(ocr_text)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            retry_timeout_enabled = os.getenv("RETRY_TIMEOUT", "1") == "1"
            chunk_timeout = int(os.getenv("CHUNK_TIMEOUT", "1800")) if retry_timeout_enabled else None
            glossary_tokens = os.getenv("GLOSSARY_MAX_OUTPUT_TOKENS", "").strip()
            max_tokens = int(glossary_tokens) if glossary_tokens and glossary_tokens != "-1" else self.image_max_tokens
            temperature = float(os.getenv("GLOSSARY_TEMPERATURE", str(self.temperature)) or self.temperature)

            print(f"   📑 Vision OCR auto glossary ({mode}): generating entries from OCR text...")
            def _mark_glossary_progress_on_send():
                self._update_vision_ocr_glossary_progress_locked(
                    glossary_extractor,
                    json_path,
                    progress_refs,
                    "in_progress",
                    progress_path=progress_path,
                )
            run_stop = self._vision_glossary_run_stop_for(json_path)  # the diff history's stop version
            response = send_text_with_interrupt(
                self.client,
                messages,
                temperature,
                max_tokens,
                stop_check_fn=check_stop_fn,
                chunk_timeout=chunk_timeout,
                context='glossary',
                before_send_callback=_mark_glossary_progress_on_send,
            )
            raw, finish_reason = _extract_text_response_and_finish_reason(response)
            bad_finish_reason = _bad_vision_glossary_finish_reason(finish_reason)
            if bad_finish_reason:
                self._update_vision_ocr_glossary_progress_locked(
                    glossary_extractor,
                    json_path,
                    progress_refs,
                    "failed",
                    progress_path=progress_path,
                )
                print(f"   ⚠️ Vision OCR auto glossary failed: finish_reason={finish_reason}")
                return self._find_vision_glossary_file()
            if check_stop_fn and check_stop_fn():
                self._update_vision_ocr_glossary_progress_locked(
                    glossary_extractor,
                    json_path,
                    progress_refs,
                    "failed",
                    progress_path=progress_path,
                )
                run_stop.record("during a page's glossary request")
                return self._find_vision_glossary_file()

            parsed = glossary_extractor.parse_api_response(raw or "")
            valid = []
            for entry in parsed:
                if glossary_extractor.validate_extracted_entry(entry):
                    if isinstance(entry.get("raw_name"), str):
                        entry["raw_name"] = entry["raw_name"].strip()
                    valid.append(entry)
            if not valid:
                self._update_vision_ocr_glossary_progress_locked(
                    glossary_extractor,
                    json_path,
                    progress_refs,
                    "completed",
                    merged_refs=merged_refs,
                    progress_path=progress_path,
                )
                print("   📑 Vision OCR auto glossary: no valid entries found")
                return self._find_vision_glossary_file()

            with self.__class__._vision_ocr_glossary_file_lock:
                existing = []
                for path in (csv_path, json_path):
                    if os.path.exists(path):
                        try:
                            existing.extend(glossary_extractor._load_glossary_file(path))
                        except Exception:
                            pass
                deduped = glossary_extractor.skip_duplicate_entries(
                    existing + valid,
                    output_dir=glossary_dir,
                    glossary_path=json_path,
                    history_operation="dedup_vision_ocr",
                    history_context=f"Vision OCR auto glossary – page dedup ({len(valid)} new entries)",
                )
                glossary_extractor.save_glossary_json(deduped, json_path)
                glossary_extractor.save_glossary_csv(deduped, json_path)
                self._vision_glossary_processed_hashes.add(text_hash)
            self._update_vision_ocr_glossary_progress_locked(
                glossary_extractor,
                json_path,
                progress_refs,
                "completed",
                merged_refs=merged_refs,
                progress_path=progress_path,
            )
            print(f"   📑 Vision OCR auto glossary: saved {len(valid)} new entries ({len(deduped)} total)")
            return csv_path if os.path.exists(csv_path) else json_path
        except Exception as e:
            try:
                if "glossary_extractor" in locals():
                    self._update_vision_ocr_glossary_progress_locked(glossary_extractor, json_path, progress_refs, "failed", progress_path=progress_path)
            except Exception:
                pass
            try:
                if check_stop_fn and check_stop_fn() and getattr(self, "_vision_glossary_run_stop", None):
                    self._vision_glossary_run_stop.record("during a page's glossary request")
            except Exception:
                pass
            print(f"   ⚠️ Vision OCR auto glossary failed: {e}")
            return self._find_vision_glossary_file()

    def _vision_glossary_run_stop_for(self, json_path):
        """This translator's Vision OCR auto glossary stop tracker (glossary_history.RunStop), made at its first
        page request: a stop records the glossary then -> what the run left behind. Tracking off: inert."""
        import glossary_history
        target = glossary_history.glossary_file_for(json_path)
        with self.__class__._vision_ocr_glossary_file_lock:
            run_stop = getattr(self, "_vision_glossary_run_stop", None)
            if run_stop is None or run_stop.path != target:
                run_stop = glossary_history.RunStop(target, "stop_vision_ocr", "Vision OCR auto glossary")
                self._vision_glossary_run_stop = run_stop
        return run_stop

    def _image_to_bytes_with_compression(self, img):
        """Convert PIL Image to bytes with compression settings applied"""
        # Check if compression is enabled
        if os.getenv("ENABLE_IMAGE_COMPRESSION", "0") == "1":
            # Get compression settings
            format_setting = os.getenv("IMAGE_COMPRESSION_FORMAT", "auto")
            webp_quality = int(os.getenv("WEBP_QUALITY", "85"))
            jpeg_quality = int(os.getenv("JPEG_QUALITY", "85"))
            png_compression = int(os.getenv("PNG_COMPRESSION", "6"))
            preserve_transparency = os.getenv("PRESERVE_TRANSPARENCY", "0") == "1"
            optimize_for_ocr = os.getenv("OPTIMIZE_FOR_OCR", "1") == "1"
            
            # Store original mode for GIF handling
            original_mode = img.mode
            transparency_info = None
            
            # Check if this is a chunk from a GIF (palette mode)
            is_gif_chunk = img.mode in ('P', 'L')
            
            # Apply OCR optimization if enabled
            if optimize_for_ocr:
                # Handle GIF chunks in palette mode
                if is_gif_chunk:
                    print(f"   🎨 Chunk is in {img.mode} mode - converting for optimization")
                    
                    if img.mode == 'P':
                        # Preserve transparency info if present
                        transparency_info = img.info.get('transparency', None)
                        # Convert to RGBA if has transparency, otherwise RGB
                        if transparency_info is not None:
                            img = img.convert('RGBA')
                        else:
                            img = img.convert('RGB')
                    elif img.mode == 'L':
                        img = img.convert('RGB')
                
                # Apply enhancements (now safe for all modes)
                from PIL import ImageEnhance
                enhancer = ImageEnhance.Contrast(img)
                img = enhancer.enhance(1.2)
                enhancer = ImageEnhance.Sharpness(img)
                img = enhancer.enhance(1.1)
                
                # Extra sharpening for GIF-sourced chunks
                if is_gif_chunk:
                    img = enhancer.enhance(1.2)
                    print(f"   ✨ Applied extra sharpening for GIF-sourced chunk")
            
            # Auto-select format if needed
            if format_setting == "auto":
                # Check if we should preserve original format
                preserve_original_format = os.getenv("PRESERVE_ORIGINAL_FORMAT", "0") == "1"
                original_format = os.getenv("ORIGINAL_IMAGE_FORMAT", "").lower()
                
                # If preserving format and we know the original format
                if preserve_original_format and original_format:
                    if original_format == 'gif':
                        format_setting = 'gif'
                        print(f"   🎞️ Preserving GIF format for chunk")
                    elif original_format in ['png', 'jpeg', 'jpg', 'webp']:
                        format_setting = original_format.replace('jpg', 'jpeg')
                        print(f"   📸 Preserving {format_setting.upper()} format for chunk")
                    else:
                        # Fallback to PNG for unknown formats
                        format_setting = "png"
                        print(f"   📸 Using PNG for chunk (unknown original format: {original_format})")
                # Legacy fallback: If chunk is in palette mode and preserve format is on, assume GIF
                elif preserve_original_format and is_gif_chunk:
                    format_setting = 'gif'
                    print(f"   🎞️ Preserving GIF format for chunk (palette mode detected)")
                else:
                    # Check image characteristics for auto-selection
                    has_transparency = img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info)
                    
                    # For chunks, prefer WebP for best compression unless transparency is needed
                    if has_transparency and preserve_transparency:
                        format_setting = "png"  # PNG for transparency
                    else:
                        format_setting = "webp"  # WebP for best compression
                    
                    print(f"   🎯 Auto-selected format for chunk: {format_setting}")
            
            # Use the selected format with compression
            if format_setting == "webp":
                print(f"   🗜️ Compressing chunk as WebP (quality: {webp_quality})")
                return self._image_to_bytes(img, format='WEBP', quality=webp_quality)
            elif format_setting == "jpeg":
                print(f"   🗜️ Compressing chunk as JPEG (quality: {jpeg_quality})")
                return self._image_to_bytes(img, format='JPEG', quality=jpeg_quality)
            elif format_setting == "png":
                # PNG uses compression level, not quality
                print(f"   🗜️ Compressing chunk as PNG (compression: {png_compression})")
                img_bytes = io.BytesIO()
                img.save(img_bytes, format='PNG', compress_level=png_compression, optimize=True)
                img_bytes.seek(0)
                data = img_bytes.read()
                
                # Log compression info
                print(f"   📊 Chunk size: {len(data) / 1024:.1f}KB")
                return data
            elif format_setting == "gif":
                # GIF format for chunks
                print(f"   🎞️ Saving chunk as GIF")
                img_bytes = io.BytesIO()
                # Convert to palette mode if needed
                if img.mode not in ('P', 'L'):
                    img = img.quantize(colors=256, method=2)  # MEDIANCUT
                img.save(img_bytes, format='GIF', optimize=True)
                img_bytes.seek(0)
                data = img_bytes.read()
                
                # Log compression info
                print(f"   📊 Chunk size: {len(data) / 1024:.1f}KB")
                return data
        
        # Default: use existing method without compression
        return self._image_to_bytes(img)

    @staticmethod
    def vision_ocr_worker(fn, budget):
        """Wrap a scheduler's worker so Vision OCR it starts uses at most *budget* requests.

        A page worker that meets a tall image OCRs its chunks in parallel, and a
        chapter worker may run a page scheduler; without this every level would get
        the whole batch budget (5 pages x 5 chunks = 25 requests with BATCH_SIZE 5).
        Schedulers pass their own budget divided by their worker count.
        """
        budget = max(1, int(budget or 1))

        def run(*args, **kwargs):
            previous = getattr(_VISION_OCR_WORKER_BUDGET, "value", None)
            _VISION_OCR_WORKER_BUDGET.value = budget
            try:
                return fn(*args, **kwargs)
            finally:
                _VISION_OCR_WORKER_BUDGET.value = previous

        return run

    def _vision_ocr_batch_size(self) -> int:
        size = self._vision_ocr_batch_size_for_run()
        share = getattr(_VISION_OCR_WORKER_BUDGET, "value", None)
        if share:
            return max(1, min(size, int(share)))
        return size

    def _vision_ocr_batch_enabled(self) -> bool:
        return os.getenv("VISION_OCR_BATCH_TRANSLATION", "1").strip().lower() in ("1", "true", "yes", "on")

    @staticmethod
    def _vision_ocr_chapter_workers(batch_size: int) -> int:
        """Chapter workers that share the batch's request budget right now.

        The chapter schedulers set VISION_OCR_CHAPTER_WORKERS to the number of
        chapter workers they actually run (min(BATCH_SIZE, chapters)). Without it
        every one of BATCH_SIZE workers is assumed busy, as before.
        """
        try:
            workers = int(os.getenv("VISION_OCR_CHAPTER_WORKERS", "") or batch_size)
        except (TypeError, ValueError):
            workers = batch_size
        return max(1, min(batch_size, workers))

    def _vision_ocr_batch_size_for_run(self) -> int:
        def _batch_translation_size() -> int:
            batch_enabled = os.getenv("BATCH_TRANSLATION", "0").strip().lower() in ("1", "true", "yes", "on")
            if not batch_enabled:
                return 1
            try:
                batch_size = max(1, int(os.getenv("BATCH_SIZE", "1") or "1"))
                # Chapter-level parallelism already runs up to BATCH_SIZE chapter
                # workers; split the BATCH_SIZE request budget between the chapter
                # workers that are actually running so the total stays BATCH_SIZE
                # (3 chapters × 3 OCR would be 9 requests). One chapter (an
                # image-only ZIP becomes one EPUB chapter) gets all BATCH_SIZE.
                return max(1, batch_size // self._vision_ocr_chapter_workers(batch_size))
            except Exception:
                return 1

        try:
            requested = int(str(os.getenv("VISION_OCR_BATCH_SIZE", "-1")).strip() or "-1")
        except Exception:
            return _batch_translation_size()
        if requested <= 0:
            return _batch_translation_size()
        # Explicit VISION_OCR_BATCH_SIZE: divide by BATCH_SIZE so total
        # concurrency = requested (not requested × BATCH_SIZE).
        # e.g. VISION_OCR_BATCH_SIZE=3, BATCH_SIZE=3 → 3//3=1 per chapter → 3×1=3 total.
        batch_enabled = os.getenv("BATCH_TRANSLATION", "0").strip().lower() in ("1", "true", "yes", "on")
        if batch_enabled:
            try:
                batch_size = max(1, int(os.getenv("BATCH_SIZE", "1") or "1"))
                chapter_workers = self._vision_ocr_chapter_workers(batch_size)
                if chapter_workers > 1:
                    return max(1, requested // chapter_workers)
            except Exception:
                pass
        return max(1, requested)

    @staticmethod
    def _canonical_ocr_cache_value(value, kind="str"):
        if value is None:
            value = ""
        raw = str(value).strip()
        try:
            if kind == "int":
                return str(int(float(raw)))
            if kind == "float":
                number = float(raw)
                if number.is_integer():
                    return str(int(number))
                return f"{number:.12g}"
            if kind == "flag":
                lowered = raw.lower()
                if lowered in ("1", "true", "yes", "on"):
                    return "1"
                if lowered in ("0", "false", "no", "off", ""):
                    return "0"
        except Exception:
            pass
        return raw

    @classmethod
    def _normalize_ocr_cache_signature(cls, signature):
        if not isinstance(signature, dict):
            return None
        kinds = {
            "cache_version": "int",
            "webnovel_min_height": "int",
            "max_images_per_chapter": "int",
            "image_chunk_height": "int",
            "image_chunk_overlap_percent": "float",
            "image_chunk_min_overlap_pixels": "int",
            "image_smart_chunking": "flag",
            "image_smart_chunk_min_height": "int",
            "image_smart_chunk_max_foreground_ratio": "float",
            "image_smart_chunk_min_gap_rows": "int",
            "image_smart_chunk_cut_padding_rows": "int",
            "vision_ocr_fuzzy_chunk_dedupe": "flag",
            "vision_ocr_fuzzy_chunk_dedupe_threshold": "float",
            "vision_ocr_fuzzy_chunk_dedupe_min_length": "int",
        }
        return {
            key: cls._canonical_ocr_cache_value(signature.get(key, ""), kind)
            for key, kind in kinds.items()
        }

    def _ocr_cache_signature(self):
        """Settings that change which images/chunks the saved OCR text represents."""
        return self._normalize_ocr_cache_signature({
            "cache_version": 1,
            "webnovel_min_height": os.getenv("WEBNOVEL_MIN_HEIGHT", str(self.webnovel_min_height)),
            "max_images_per_chapter": os.getenv("MAX_IMAGES_PER_CHAPTER", "-1"),
            "image_chunk_height": os.getenv("IMAGE_CHUNK_HEIGHT", str(self.chunk_height)),
            "image_chunk_overlap_percent": os.getenv("IMAGE_CHUNK_OVERLAP_PERCENT", "3"),
            "image_chunk_min_overlap_pixels": os.getenv("IMAGE_CHUNK_MIN_OVERLAP_PIXELS", "80"),
            "image_smart_chunking": os.getenv("IMAGE_SMART_CHUNKING", "1"),
            "image_smart_chunk_min_height": os.getenv("IMAGE_SMART_CHUNK_MIN_HEIGHT", "600"),
            "image_smart_chunk_max_foreground_ratio": os.getenv("IMAGE_SMART_CHUNK_MAX_FOREGROUND_RATIO", "0.01"),
            "image_smart_chunk_min_gap_rows": os.getenv("IMAGE_SMART_CHUNK_MIN_GAP_ROWS", "12"),
            "image_smart_chunk_cut_padding_rows": os.getenv("IMAGE_SMART_CHUNK_CUT_PADDING_ROWS", "4"),
            "vision_ocr_fuzzy_chunk_dedupe": os.getenv("VISION_OCR_FUZZY_CHUNK_DEDUPE", "0"),
            "vision_ocr_fuzzy_chunk_dedupe_threshold": os.getenv("VISION_OCR_FUZZY_CHUNK_DEDUPE_THRESHOLD", "0.85"),
            "vision_ocr_fuzzy_chunk_dedupe_min_length": os.getenv("VISION_OCR_FUZZY_CHUNK_DEDUPE_MIN_LENGTH", "30"),
        })

    def _ocr_cache_path(self):
        return os.path.join(getattr(self, 'ocr_dir', os.path.join(self.output_dir, "OCR")), ".cache")

    def _write_ocr_cache(self, signature=None):
        try:
            os.makedirs(self.ocr_dir, exist_ok=True)
            payload = {
                "settings": signature or self._ocr_cache_signature(),
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(self._ocr_cache_path(), 'w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"   ⚠️ Could not write OCR cache metadata: {e}")

    def _clear_ocr_cache_outputs(self):
        """Remove cached OCR artifacts while staying inside output/OCR."""
        ocr_dir = os.path.abspath(getattr(self, 'ocr_dir', os.path.join(self.output_dir, "OCR")))
        for name in ("chunks", "combined", "chapters", "full", "single"):
            target = os.path.abspath(os.path.join(ocr_dir, name))
            if not (target == ocr_dir or target.startswith(ocr_dir + os.sep)):
                continue
            if not os.path.isdir(target):
                continue
            for root, dirs, files in os.walk(target, topdown=False):
                for filename in files:
                    try:
                        os.remove(os.path.join(root, filename))
                    except Exception:
                        pass
                for dirname in dirs:
                    try:
                        os.rmdir(os.path.join(root, dirname))
                    except Exception:
                        pass
            try:
                os.rmdir(target)
            except Exception:
                pass

    def _ensure_ocr_cache_valid(self):
        signature = self._ocr_cache_signature()
        cache_path = self._ocr_cache_path()
        previous = None
        cache_file_exists = os.path.exists(cache_path)
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    previous = self._normalize_ocr_cache_signature(json.load(f).get("settings"))
            except Exception:
                previous = None

        if previous is None:
            has_saved_ocr = any(os.path.isdir(os.path.join(self.ocr_dir, name)) for name in ("chunks", "combined", "chapters", "full", "single"))
            if has_saved_ocr:
                if cache_file_exists:
                    print("   🔁 OCR cache metadata unreadable; preserving saved OCR text and rewriting metadata")
                else:
                    print("   🔁 OCR cache metadata missing; recreating metadata and preserving saved OCR text")
            self._write_ocr_cache(signature)
            return

        if previous != signature:
            print("   🔁 OCR cache settings changed; invalidating saved OCR text")
            print(f"      Previous: {previous}")
            print(f"      Current:  {signature}")
            self._ocr_cache_invalidated = True
            self._clear_ocr_cache_outputs()
            self._write_ocr_cache(signature)

    def _safe_ocr_stem(self, image_basename=None, image_idx=None, chapter_num=None):
        image_basename = image_basename or os.path.basename(getattr(self, 'current_image_path', 'image'))
        # Shared with the Progress Manager's per-image OCR state (image_archive_epub)
        from image_archive_epub import safe_ocr_stem
        stem = safe_ocr_stem(image_basename)
        chapter_num = chapter_num if chapter_num is not None else getattr(self, 'current_chapter_num', None)
        image_idx = image_idx if image_idx is not None else getattr(self, 'current_image_index', None)
        parts = []
        if chapter_num is not None:
            try:
                parts.append(f"ch{int(chapter_num):03d}")
            except Exception:
                parts.append(f"ch{chapter_num}")
        if image_idx is not None:
            try:
                parts.append(f"img{int(image_idx):02d}")
            except Exception:
                parts.append(f"img{image_idx}")
        parts.append(stem)
        return "_".join(str(part) for part in parts if str(part))

    def _save_ocr_text(self, text, kind="chunks", image_basename=None, chunk_idx=None, image_idx=None, chapter_num=None):
        """Save OCR text under output/OCR for inspection and reuse."""
        if not text:
            return None
        try:
            ocr_dir = getattr(self, 'ocr_dir', os.path.join(self.output_dir, "OCR"))
            target_dir = os.path.join(ocr_dir, kind)
            os.makedirs(target_dir, exist_ok=True)
            suffix = f"_chunk_{chunk_idx:03d}" if chunk_idx is not None else ""
            filename = f"{self._safe_ocr_stem(image_basename, image_idx=image_idx, chapter_num=chapter_num)}{suffix}.txt"
            path = os.path.join(target_dir, filename)
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
            self._last_saved_ocr_text_path = path
            if not getattr(self, "_suppress_ocr_save_logs", False):
                print(f"   Saved OCR text: {path}")
            return path
        except Exception as e:
            print(f"   Could not save OCR text: {e}")
            return None

    def _ocr_text_path(self, kind="chunks", image_basename=None, chunk_idx=None, image_idx=None, chapter_num=None):
        ocr_dir = getattr(self, 'ocr_dir', os.path.join(self.output_dir, "OCR"))
        suffix = f"_chunk_{chunk_idx:03d}" if chunk_idx is not None else ""
        filename = f"{self._safe_ocr_stem(image_basename, image_idx=image_idx, chapter_num=chapter_num)}{suffix}.txt"
        return os.path.join(ocr_dir, kind, filename)

    def _load_saved_ocr_text(self, kind="chunks", image_basename=None, chunk_idx=None, image_idx=None, chapter_num=None):
        try:
            path = self._ocr_text_path(
                kind=kind,
                image_basename=image_basename,
                chunk_idx=chunk_idx,
                image_idx=image_idx,
                chapter_num=chapter_num,
            )
            if not os.path.exists(path):
                path = self._find_legacy_ocr_text_path(
                    kind=kind,
                    image_basename=image_basename,
                    chunk_idx=chunk_idx,
                    image_idx=image_idx,
                    chapter_num=chapter_num,
                )
                if not path:
                    return None
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
            return text if text.strip() else None
        except Exception:
            return None

    def _find_legacy_ocr_text_path(self, kind="chunks", image_basename=None, chunk_idx=None, image_idx=None, chapter_num=None):
        """Find OCR files saved by older cache key shapes."""
        try:
            candidates = []
            for legacy_chapter, legacy_image_idx in (
                (chapter_num, None),
                (None, image_idx),
                (None, None),
            ):
                candidate = self._ocr_text_path(
                    kind=kind,
                    image_basename=image_basename,
                    chunk_idx=chunk_idx,
                    image_idx=legacy_image_idx,
                    chapter_num=legacy_chapter,
                )
                if candidate not in candidates:
                    candidates.append(candidate)
            for candidate in candidates:
                if os.path.exists(candidate):
                    return candidate

            target_dir = os.path.join(getattr(self, 'ocr_dir', os.path.join(self.output_dir, "OCR")), kind)
            if not os.path.isdir(target_dir):
                return None
            stem = self._safe_ocr_stem(image_basename, image_idx=None, chapter_num=None)
            suffix = f"_chunk_{chunk_idx:03d}.txt" if chunk_idx is not None else ".txt"
            # the whole name, not a part of it: "img_1" must not take the text of "img_10"
            same_image = re.compile(r"(?:ch[^_]*_)?(?:img[^_]*_)?" + re.escape(stem + suffix))
            matches = []
            for filename in os.listdir(target_dir):
                if same_image.fullmatch(filename):
                    matches.append(os.path.join(target_dir, filename))
            if not matches:
                return None
            matches.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            return matches[0]
        except Exception:
            return None

    def _combine_vision_ocr_chunks(self, ocr_chunks):
        """Combine OCR chunks while trimming obvious overlap duplicates."""
        def _trim_chunk_edge_blanks(lines):
            start = 0
            end = len(lines)
            while start < end and not lines[start].strip():
                start += 1
            while end > start and not lines[end - 1].strip():
                end -= 1
            return lines[start:end]

        def _is_structural_markdown_line(line):
            stripped = (line or "").strip()
            if not stripped:
                return True
            if stripped.startswith((">", "|", "```")):
                return True
            if re.match(r"^(#{1,6}\s+|[-*+]\s+|\d+[\.)]\s+)", stripped):
                return True
            if re.match(r"^\|?[\s:=-]{3,}\|", stripped):
                return True
            return False

        def _is_compact_list_line(line):
            stripped = (line or "").strip()
            if not stripped:
                return False
            if re.match(r"^[\u2460-\u2473\u3251-\u325f\u2776-\u277f]\s*", stripped):
                return True
            if re.match(r"^[-*+]\s+\S", stripped):
                return True
            if re.match(r"^(?:\d+|[A-Za-z])[.)]\s+\S", stripped):
                return True
            if re.match(r"^[\[\(（【<《].+[\]\)）】>》]\s*$", stripped):
                return True
            return False

        def _next_nonblank(lines, start):
            for candidate in lines[start:]:
                if candidate.strip():
                    return candidate
            return ""

        def _should_keep_blank_line(previous, next_line):
            if not (previous or "").strip():
                return False
            if not (next_line or "").strip():
                return True
            if (_is_compact_list_line(previous)
                    and _is_compact_list_line(next_line)):
                return False
            return True

        def _should_merge_chunk_boundary(previous, current):
            prev = (previous or "").rstrip()
            cur = (current or "").lstrip()
            if not prev or not cur:
                return False
            if _is_structural_markdown_line(prev) or _is_structural_markdown_line(cur):
                return False
            # Terminal punctuation usually means the chunk ended at a real
            # sentence/paragraph boundary. Otherwise the boundary was probably
            # introduced by image slicing, so join the prose back together.
            terminal = ".!?。！？…;；:：)]}”’\"'"
            return not prev.endswith(tuple(terminal))

        def _join_boundary(previous, current):
            prev = (previous or "").rstrip()
            cur = (current or "").lstrip()
            if not prev:
                return cur
            if prev.endswith("-"):
                return prev[:-1] + cur
            return f"{prev} {cur}"

        fuzzy_enabled = os.getenv("VISION_OCR_FUZZY_CHUNK_DEDUPE", "0").strip().lower() in ("1", "true", "yes", "on")
        try:
            fuzzy_threshold = float(os.getenv("VISION_OCR_FUZZY_CHUNK_DEDUPE_THRESHOLD", "0.85"))
        except Exception:
            fuzzy_threshold = 0.85
        fuzzy_threshold = min(1.0, max(0.0, fuzzy_threshold))
        try:
            min_dedupe_length = max(0, int(os.getenv("VISION_OCR_FUZZY_CHUNK_DEDUPE_MIN_LENGTH", "30")))
        except Exception:
            min_dedupe_length = 30

        combined_lines = []
        for chunk_text in ocr_chunks:
            lines = _trim_chunk_edge_blanks(
                [line.rstrip() for line in (chunk_text or "").splitlines()]
            )
            if not lines:
                continue
            max_overlap = min(20, len(combined_lines), len(lines))
            overlap = 0
            for n in range(max_overlap, 0, -1):
                if combined_lines[-n:] == lines[:n]:
                    overlap = n
                    break
            if overlap:
                lines = lines[overlap:]
            merged_boundary = False
            for idx, line in enumerate(lines):
                if not line.strip():
                    next_line = _next_nonblank(lines, idx + 1)
                    previous = combined_lines[-1] if combined_lines else ""
                    if (combined_lines and combined_lines[-1].strip()
                            and _should_keep_blank_line(previous, next_line)):
                        combined_lines.append("")
                    continue
                if (not merged_boundary and combined_lines
                        and combined_lines[-1].strip()
                        and _should_merge_chunk_boundary(combined_lines[-1], line)):
                    combined_lines[-1] = _join_boundary(combined_lines[-1], line)
                    merged_boundary = True
                    continue
                merged_boundary = True
                if combined_lines and combined_lines[-1].strip() == line.strip():
                    continue
                if fuzzy_enabled and len(line.strip()) >= min_dedupe_length:
                    normalized_line = line.strip()
                    is_duplicate = False
                    for previous in combined_lines[-5:]:
                        previous_normalized = previous.strip()
                        if len(previous_normalized) < min_dedupe_length:
                            continue
                        if abs(len(normalized_line) - len(previous_normalized)) / max(len(normalized_line), len(previous_normalized), 1) > 0.5:
                            continue
                        if SequenceMatcher(None, normalized_line, previous_normalized).ratio() >= fuzzy_threshold:
                            is_duplicate = True
                            break
                    if is_duplicate:
                        continue
                combined_lines.append(line)
        return "\n".join(combined_lines).strip()

    @staticmethod
    def _prepend_combined_ocr_prefix(ocr_text, prefix):
        """Prepend document text that sits outside a tall OCR image."""
        ocr_text = str(ocr_text or '').strip()
        prefix = str(prefix or '').strip()
        if not prefix:
            return ocr_text
        if not ocr_text:
            return prefix

        def _plain_heading(value):
            value = html.unescape(str(value or '')).strip()
            value = re.sub(r'^#{1,6}\s*', '', value)
            return re.sub(r'\s+', ' ', value).strip().casefold()

        prefix_lines = [line for line in prefix.splitlines() if line.strip()]
        ocr_lines = [line for line in ocr_text.splitlines() if line.strip()]
        if prefix_lines and ocr_lines:
            prefix_heading = _plain_heading(prefix_lines[-1])
            first_ocr_line = _plain_heading(ocr_lines[0])
            if prefix_heading and prefix_heading == first_ocr_line:
                return ocr_text
        return f"{prefix}\n\n{ocr_text}"

    def _process_image_chunks_ocr_first_combined(self, img, width, height, context, check_stop_fn, translate_after=True, image_basename=None, image_idx=None, chapter_num=None, image_path=None, combined_ocr_prefix=""):
        """OCR all chunks first, then translate the combined OCR text once."""
        chunk_ranges = self._image_chunk_ranges(height, img)
        num_chunks = len(chunk_ranges)
        overlap = self._image_chunk_overlap_pixels()
        batch_enabled = self._vision_ocr_batch_enabled()
        batch_size = min(num_chunks, self._vision_ocr_batch_size()) if batch_enabled else 1

        print(f"   Vision OCR-first: splitting tall image into {num_chunks} OCR chunks, then translating combined OCR once")
        if batch_enabled and batch_size > 1:
            print(f"   Vision OCR batch mode enabled: {batch_size} parallel OCR workers")
            print("   Stop will take effect after the current OCR batch completes")
        else:
            print("   Stop will take effect after the current OCR chunk completes")

        save_debug_chunks = os.getenv('SAVE_CLEANED_IMAGES', '0') == '1'
        save_compressed_chunks = os.getenv('SAVE_COMPRESSED_IMAGES', '0') == '1'
        debug_dir = None
        if save_debug_chunks or save_compressed_chunks:
            debug_dir = os.path.join(self.ocr_dir, "debug_chunks")
            os.makedirs(debug_dir, exist_ok=True)
            for debug_name in os.listdir(debug_dir):
                if re.match(r"^ocr_chunk_\d+_original\.png$", debug_name):
                    try:
                        os.remove(os.path.join(debug_dir, debug_name))
                    except Exception:
                        pass
            print(f"   Debug mode: Saving OCR chunks to {debug_dir}")

        effective_image_path = image_path or getattr(self, 'current_image_path', None)
        effective_image_basename = image_basename or (os.path.basename(effective_image_path) if effective_image_path else str(hash(str(img))))
        effective_image_idx = image_idx if image_idx is not None else getattr(self, 'current_image_index', None)
        effective_chapter_num = chapter_num if chapter_num is not None else getattr(self, 'current_chapter_num', None)

        image_chunk_prompt_template = os.getenv(
            "IMAGE_CHUNK_PROMPT",
            "This is part {chunk_idx} of {total_chunks} of a longer image. You must maintain the narrative flow with the previous chunks while following all system prompt guidelines previously mentioned. {context}"
        )

        chunk_jobs = []
        ocr_by_index = {}
        was_stopped = False
        self.reserve_vision_ocr_progress_units(num_chunks)

        for i, (start_y, end_y) in enumerate(chunk_ranges):
            disk_ocr = self._load_saved_ocr_text(
                kind="chunks",
                image_basename=effective_image_basename,
                chunk_idx=i + 1,
                image_idx=effective_image_idx,
                chapter_num=effective_chapter_num,
            )
            if disk_ocr:
                self.mark_vision_ocr_progress_cached_done()
                if self._is_ocr_no_response(disk_ocr):
                    print(f"   Skipping OCR chunk {i+1}/{num_chunks}; cached OCR says cover/illustration")
                else:
                    ocr_by_index[i] = disk_ocr
                    print(f"   Skipping OCR chunk {i+1}/{num_chunks}; found existing OCR/chunks file")
                continue

            if _stop_new_vision_work_requested(check_stop_fn):
                self.finish_vision_ocr_progress_cancelled()
                was_stopped = True
                break

            current_filename = os.path.basename(effective_image_path) if effective_image_path else 'unknown'
            print(f"   OCR chunk {i+1}/{num_chunks} (y: {start_y}-{end_y}) for {current_filename}")
            if self.log_callback and hasattr(self.log_callback, '__self__') and hasattr(self.log_callback.__self__, 'append_chunk_progress'):
                self.log_callback.__self__.append_chunk_progress(
                    i + 1,
                    num_chunks,
                    "image",
                    f"Image OCR: {current_filename}"
                )

            chunk = img.crop((0, start_y, width, end_y))
            chunk_bytes = self._image_to_bytes_with_compression(chunk)

            if save_debug_chunks and debug_dir:
                chunk_path = os.path.join(debug_dir, f"ocr_chunk_{i+1}_original.png")
                chunk.save(chunk_path)
                print(f"   Saved OCR chunk: {chunk_path}")

            if save_compressed_chunks and debug_dir and os.getenv("ENABLE_IMAGE_COMPRESSION", "0") == "1":
                compressed_dir = os.path.join(self.ocr_dir, "compressed", "chunks")
                os.makedirs(compressed_dir, exist_ok=True)
                compressed_chunk_path = os.path.join(compressed_dir, f"ocr_chunk_{i+1}_compressed.bin")
                with open(compressed_chunk_path, 'wb') as f:
                    f.write(chunk_bytes)
                print(f"   Saved compressed OCR chunk: {compressed_chunk_path}")

            chunk_prompt = image_chunk_prompt_template.format(
                chunk_idx=i + 1,
                total_chunks=num_chunks,
                context="OCR this chunk only. Preserve visible source text order. Output main/base characters only; ignore attached pinyin/romaji/furigana/Jyutping readings. Do not translate."
            )
            chunk_jobs.append((i, chunk_bytes, chunk_prompt))

        def _ocr_job(job):
            i, chunk_bytes, chunk_prompt = job
            if _stop_new_vision_work_requested(check_stop_fn):
                return i, None
            print(f"   Step 1/2: OCR chunk {i+1}/{num_chunks} with dedicated Vision OCR prompt...")
            ocr_text = self._call_vision_ocr_api(
                chunk_bytes,
                chunk_prompt,
                check_stop_fn,
                i + 1,
                num_chunks,
                image_basename=effective_image_basename,
                image_idx=effective_image_idx,
                chapter_num=effective_chapter_num,
            )
            if self._is_ocr_no_response(ocr_text):
                print(f"   OCR chunk {i+1}/{num_chunks} marked as cover/illustration; excluding from combined OCR")
                return i, None
            if ocr_text:
                print(f"   OCR chunk {i+1}/{num_chunks} complete ({len(ocr_text)} chars)")
            else:
                print(f"   OCR chunk {i+1}/{num_chunks} returned no text")
            return i, ocr_text

        previous_batch_env = os.environ.get("BATCH_TRANSLATION")
        try:
            if batch_enabled and batch_size > 1 and len(chunk_jobs) > 1:
                os.environ["BATCH_TRANSLATION"] = "1"
                from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
                from unified_api_client import UnifiedClient, UnifiedClientError
                batching_mode = os.getenv("BATCHING_MODE", "aggressive").strip().lower()
                if batching_mode not in ("aggressive", "direct", "conservative"):
                    batching_mode = "aggressive"

                if batching_mode == "aggressive":
                    print(f"   Vision OCR no-batching mode: keeping {batch_size} OCR chunk worker slot(s) filled")
                    executor = ThreadPoolExecutor(max_workers=batch_size)
                    force_cancelled = False
                    try:
                        pending = {}
                        next_job_idx = 0

                        def _submit_next_ocr_chunk():
                            nonlocal next_job_idx
                            if _stop_new_vision_work_requested(check_stop_fn):
                                return False
                            if next_job_idx >= len(chunk_jobs):
                                return False
                            job = chunk_jobs[next_job_idx]
                            pending[executor.submit(_ocr_job, job)] = job
                            next_job_idx += 1
                            return True

                        while len(pending) < batch_size and _submit_next_ocr_chunk():
                            pass

                        while pending:
                            done, _ = wait(pending.keys(), timeout=0.5, return_when=FIRST_COMPLETED)
                            if not done:
                                if os.environ.get("TRANSLATION_CANCELLED") == "1":
                                    done = set()
                                else:
                                    continue
                            for future in done:
                                pending.pop(future, None)
                                i, ocr_text = future.result()
                                if ocr_text:
                                    ocr_by_index[i] = ocr_text

                            if _force_stop_requested(check_stop_fn):
                                force_cancelled = True
                                was_stopped = True
                                try:
                                    UnifiedClient.hard_cancel_all()
                                except Exception:
                                    pass
                                for future in pending:
                                    future.cancel()
                                raise UnifiedClientError("Vision OCR batch stopped by user", error_type="cancelled")

                            if _stop_new_vision_work_requested(check_stop_fn):
                                was_stopped = True
                                for future in pending:
                                    future.cancel()
                                break

                            while len(pending) < batch_size and _submit_next_ocr_chunk():
                                pass
                    finally:
                        executor.shutdown(wait=not force_cancelled, cancel_futures=True)
                else:
                    if batching_mode == "conservative":
                        group_multiplier = max(1, int(os.getenv("BATCH_GROUP_SIZE", "3") or "3"))
                        fixed_group_size = min(len(chunk_jobs), batch_size * group_multiplier)
                        print(f"   Vision OCR conservative batching: group size {fixed_group_size}, parallel {batch_size}")
                    else:
                        fixed_group_size = batch_size
                        print(f"   Vision OCR direct batching: group size {fixed_group_size}, parallel {batch_size}")

                    for batch_start in range(0, len(chunk_jobs), fixed_group_size):
                        if _stop_new_vision_work_requested(check_stop_fn):
                            was_stopped = True
                            break
                        current_batch = chunk_jobs[batch_start:batch_start + fixed_group_size]
                        print(f"   OCR group {batch_start // fixed_group_size + 1}: {len(current_batch)} chunk request(s)")
                        executor = ThreadPoolExecutor(max_workers=min(batch_size, len(current_batch)))
                        force_cancelled = False
                        try:
                            pending = {executor.submit(_ocr_job, job) for job in current_batch}
                            while pending:
                                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                                for future in done:
                                    i, ocr_text = future.result()
                                    if ocr_text:
                                        ocr_by_index[i] = ocr_text

                                if _force_stop_requested(check_stop_fn):
                                    force_cancelled = True
                                    was_stopped = True
                                    try:
                                        UnifiedClient.hard_cancel_all()
                                    except Exception:
                                        pass
                                    for future in pending:
                                        future.cancel()
                                    raise UnifiedClientError("Vision OCR batch stopped by user", error_type="cancelled")
                                if _stop_new_vision_work_requested(check_stop_fn):
                                    was_stopped = True
                                    for future in pending:
                                        future.cancel()
                                    break
                        finally:
                            executor.shutdown(wait=not force_cancelled, cancel_futures=True)

                        if _stop_new_vision_work_requested(check_stop_fn):
                            was_stopped = True
                            break
            else:
                for job in chunk_jobs:
                    i, ocr_text = _ocr_job(job)
                    if ocr_text:
                        ocr_by_index[i] = ocr_text
                    if i < num_chunks - 1 and not was_stopped:
                        self._api_delay_with_stop_check(check_stop_fn)
                    if _stop_new_vision_work_requested(check_stop_fn):
                        was_stopped = True
                        break
        finally:
            if previous_batch_env is None:
                os.environ.pop("BATCH_TRANSLATION", None)
            else:
                os.environ["BATCH_TRANSLATION"] = previous_batch_env

        ordered_ocr = [ocr_by_index[i] for i in range(num_chunks) if ocr_by_index.get(i)]
        if not ordered_ocr:
            self._preserve_current_image = True
            if was_stopped and _stop_new_vision_work_requested(check_stop_fn):
                self.finish_vision_ocr_progress_cancelled()
                return None
            print("   No translatable OCR chunks from tall image; preserving original image")
            return None

        combined_ocr = self._combine_vision_ocr_chunks(ordered_ocr)
        combined_ocr = self._prepend_combined_ocr_prefix(combined_ocr, combined_ocr_prefix)
        if not combined_ocr:
            print("   Combined OCR was empty")
            return None
        self._save_ocr_text(
            combined_ocr,
            kind="combined",
            image_basename=effective_image_basename,
            image_idx=effective_image_idx,
            chapter_num=effective_chapter_num,
        )
        if was_stopped and _stop_new_vision_work_requested(check_stop_fn):
            self.finish_vision_ocr_progress_cancelled()
            return None
        if not translate_after:
            return combined_ocr

        if was_stopped and _stop_new_vision_work_requested(check_stop_fn):
            self.last_vision_translation_finish_reason = "cancelled"
            self.finish_vision_ocr_progress_cancelled()
            return None

        self.finish_vision_ocr_progress_success()
        print(f"   Step 2/2: Translating combined OCR from {len(ordered_ocr)}/{num_chunks} chunks ({len(combined_ocr)} chars)...")
        combined_prompt = self._format_vision_ocr_combined_context_prompt(
            len(ordered_ocr),
            num_chunks,
            context,
            include_ocr_overlap_instruction=overlap > 0 and num_chunks > 1,
        )
        translated = self._translate_ocr_text(combined_ocr, combined_prompt, check_stop_fn)
        if translated:
            print(f"   Combined OCR text translated ({len(translated)} chars)")
            if was_stopped:
                translated += "\n\n[TRANSLATION STOPPED BY USER]"
        return translated

    def _current_image_api_context(self) -> str:
        try:
            context = str(getattr(self._image_api_context_tls, "context", "") or "").strip()
            if context:
                return context
        except Exception:
            pass
        return "image_translation"

    def _mark_image_call_cancelled(self):
        try:
            self._image_call_status_tls.status = "cancelled"
        except Exception:
            pass
        self.last_vision_translation_finish_reason = "cancelled"

    def last_image_call_was_cancelled(self) -> bool:
        try:
            return getattr(self._image_call_status_tls, "status", None) == "cancelled"
        except Exception:
            return False

    def _stop_flag_active_for_log(self, check_stop_fn=None) -> bool:
        return (
            os.environ.get("TRANSLATION_CANCELLED") == "1"
            or os.environ.get("GRACEFUL_STOP") == "1"
            or os.environ.get("GRACEFUL_STOP_COMPLETED") == "1"
            or _force_stop_requested(check_stop_fn)
        )

    def _log_image_stop_once(self, message: str, check_stop_fn=None) -> None:
        if self._stop_flag_active_for_log(check_stop_fn):
            return
        try:
            with self._image_stop_log_lock:
                if self._image_stop_log_emitted:
                    return
                self._image_stop_log_emitted = True
        except Exception:
            return
        print(message)

    def _process_image_chunks(self, img, width, height, context, check_stop_fn, combined_ocr_prefix=""):
        """Process a tall image by splitting it into chunks with contextual support"""
        if self._use_ocr_first_pipeline():
            return self._process_image_chunks_ocr_first_combined(
                img,
                width,
                height,
                context,
                check_stop_fn,
                combined_ocr_prefix=combined_ocr_prefix,
            )

        chunk_ranges = self._image_chunk_ranges(height, img)
        num_chunks = len(chunk_ranges)
        
        print(f"   ✂️ Image too tall ({height}px), splitting into {num_chunks} chunks of {self.chunk_height}px...")
        
        # Clear context for new image
        self.image_chunk_context = []
        
        # Add retry info if enabled
        if os.getenv("RETRY_TIMEOUT", "1") == "1":
            timeout_seconds = int(os.getenv("CHUNK_TIMEOUT", "1800"))
            print(f"   ⏱️ Auto-retry enabled: Will retry if chunks take > {timeout_seconds}s")
        
        print(f"   ⏳ This may take {num_chunks * 30}-{num_chunks * 60} seconds to complete")
        print(f"   ℹ️ Stop will take effect after current chunk completes")
        
        # Check if we should save debug chunks
        save_debug_chunks = os.getenv('SAVE_CLEANED_IMAGES', '0') == '1'
        save_compressed_chunks = os.getenv('SAVE_COMPRESSED_IMAGES', '0') == '1'
        
        if save_debug_chunks or save_compressed_chunks:
            debug_dir = os.path.join(self.ocr_dir, "debug_chunks")
            os.makedirs(debug_dir, exist_ok=True)
            print(f"   🔍 Debug mode: Saving chunks to {debug_dir}")
        
        # Load progress - maintaining full structure
        prog = self.load_progress()
        
        # Create unique key for this image - include chapter info if available
        image_basename = os.path.basename(self.current_image_path) if hasattr(self, 'current_image_path') else str(hash(str(img)))
        
        # Try to extract chapter number from context or path
        chapter_num = None
        if hasattr(self, 'current_chapter_num'):
            chapter_num = self.current_chapter_num
        else:
            # Try to extract from filename
            import re
            match = re.search(r'ch(?:apter)?[\s_-]*(\d+)', image_basename, re.IGNORECASE)
            if match:
                chapter_num = match.group(1)
        
        # Create a more unique key that includes chapter info
        if chapter_num:
            image_key = f"ch{chapter_num}_{image_basename}"
        else:
            image_key = image_basename
        
        # Initialize image chunk tracking
        if "image_chunks" not in prog:
            prog["image_chunks"] = {}
            
        if image_key not in prog["image_chunks"]:
            prog["image_chunks"][image_key] = {
                "total": num_chunks,
                "completed": [],
                "chunks": {},
                "height": height,
                "width": width,
                "chapter": chapter_num,  # Store chapter association
                "filename": image_basename
            }
        
        all_translations = []
        was_stopped = False
        
        # Process chunks
        for i, (start_y, end_y) in enumerate(chunk_ranges):
            # Check if this chunk was already translated
            if i in prog["image_chunks"][image_key]["completed"]:
                saved_chunk = prog["image_chunks"][image_key]["chunks"].get(str(i))
                if saved_chunk:
                    all_translations.append(saved_chunk)
                    print(f"   ⏭️ Chunk {i+1}/{num_chunks} already translated, skipping")
                    continue
            
            # Check for stop before processing each chunk
            if _stop_new_vision_work_requested(check_stop_fn):
                print(f"   ❌ Stopped at chunk {i+1}/{num_chunks}")
                was_stopped = True
                break
            
            current_filename = os.path.basename(self.current_image_path) if hasattr(self, 'current_image_path') else 'unknown'
            print(f"   📄 Processing chunk {i+1}/{num_chunks} (y: {start_y}-{end_y}) for {current_filename}")
            if self.log_callback and hasattr(self.log_callback, '__self__') and hasattr(self.log_callback.__self__, 'append_chunk_progress'):
                self.log_callback.__self__.append_chunk_progress(
                    i + 1, 
                    num_chunks, 
                    "image", 
                    f"Image: {os.path.basename(self.current_image_path) if hasattr(self, 'current_image_path') else 'unknown'}"
                )
            
            print(f"   ⏳ Estimated time: 30-60 seconds for this chunk")
                
            # Crop and process the chunk
            chunk = img.crop((0, start_y, width, end_y))
            
            # Convert chunk to bytes with compression
            chunk_bytes = self._image_to_bytes_with_compression(chunk)

            if _stop_new_vision_work_requested(check_stop_fn):
                print(f"   ❌ Stopped before API call")
                was_stopped = True
                break
            
            # Save debug chunks if enabled
            if save_debug_chunks or save_compressed_chunks:
                # Save original chunk
                if save_debug_chunks:
                    chunk_path = os.path.join(debug_dir, f"chunk_{i+1}_original.png")
                    chunk.save(chunk_path)
                    print(f"   💾 Saved original chunk: {chunk_path}")
                
                # Save compressed chunk if enabled
                if save_compressed_chunks and os.getenv("ENABLE_IMAGE_COMPRESSION", "0") == "1":
                    compressed_dir = os.path.join(self.ocr_dir, "compressed", "chunks")
                    os.makedirs(compressed_dir, exist_ok=True)
                    
                    # Use compression settings to save chunk
                    format_setting = os.getenv("IMAGE_COMPRESSION_FORMAT", "auto")
                    if format_setting == "auto":
                        format_setting = "webp"  # Default to WebP for chunks
                    
                    # Create a temporary in-memory file for the compressed chunk
                    from io import BytesIO
                    compressed_buffer = BytesIO()
                    
                    if format_setting == "webp":
                        quality = int(os.getenv("WEBP_QUALITY", "85"))
                        chunk.save(compressed_buffer, format='WEBP', quality=quality, method=6)
                        compressed_chunk_path = os.path.join(compressed_dir, f"chunk_{i+1}_compressed.webp")
                    elif format_setting == "jpeg":
                        quality = int(os.getenv("JPEG_QUALITY", "85"))
                        # Convert RGBA to RGB for JPEG
                        if chunk.mode == 'RGBA':
                            rgb_chunk = Image.new('RGB', chunk.size, (255, 255, 255))
                            rgb_chunk.paste(chunk, mask=chunk.split()[3])
                            chunk_to_save = rgb_chunk
                        else:
                            chunk_to_save = chunk
                        chunk_to_save.save(compressed_buffer, format='JPEG', quality=quality, optimize=True)
                        compressed_chunk_path = os.path.join(compressed_dir, f"chunk_{i+1}_compressed.jpg")
                    else:  # PNG
                        compress_level = int(os.getenv("PNG_COMPRESSION", "6"))
                        chunk.save(compressed_buffer, format='PNG', compress_level=compress_level, optimize=True)
                        compressed_chunk_path = os.path.join(compressed_dir, f"chunk_{i+1}_compressed.png")
                    
                    # Write the compressed chunk to disk
                    with open(compressed_chunk_path, 'wb') as f:
                        f.write(compressed_buffer.getvalue())
                    
                    # Get actual original chunk size before compression
                    chunk_buffer = BytesIO()
                    chunk.save(chunk_buffer, format='PNG')
                    actual_original_size = len(chunk_buffer.getvalue()) / 1024  # KB

                    # Log compression info
                    compressed_size = len(compressed_buffer.getvalue()) / 1024  # KB
                    compression_ratio = (1 - compressed_size / actual_original_size) * 100 if actual_original_size > 0 else 0
                    
                    print(f"   💾 Saved compressed chunk: {compressed_chunk_path}")
                    print(f"   📊 Chunk compression: {actual_original_size:.1f}KB → {compressed_size:.1f}KB ({compression_ratio:.1f}% reduction)")
            
            # Get custom image chunk prompt template from environment
            image_chunk_prompt_template = os.getenv(
                "IMAGE_CHUNK_PROMPT",
                "This is part {chunk_idx} of {total_chunks} of a longer image. You must maintain the narrative flow with the previous chunks while following all system prompt guidelines previously mentioned. {context}"
            )
            
            # Build assistant prompt for this chunk (text only)
            chunk_prompt = image_chunk_prompt_template.format(
                chunk_idx=i+1,
                total_chunks=num_chunks,
                context=""
            )
            
            # Translate chunk WITH CONTEXT; send chunk prompt as assistant message
            translation = self._call_vision_api(chunk_bytes, chunk_prompt, check_stop_fn)
            
            if translation:
                # Clean AI artifacts from chunk
                if self.remove_ai_artifacts != "off":
                    chunk_text = self._clean_translation_response(translation)
                else:
                    chunk_text = translation
                # Sanitize invalid glyphs without changing valid punctuation width/forms.
                chunk_text = self._sanitize_unicode_characters(chunk_text)
                all_translations.append(chunk_text)
                print(f"   🔍 DEBUG: Chunk {i+1} length: {len(chunk_text)} chars")
                if len(chunk_text) > 10000:  # Flag suspiciously large chunks
                    print(f"   ⚠️ WARNING: Chunk unusually large!")
                    print(f"   First 500 chars: {chunk_text[:500]}")
                    print(f"   Last 500 chars: {chunk_text[-500:]}")
                
                # Store context for next chunks
                if self.contextual_enabled:
                    self.image_chunk_context.append({
                        "assistant_prompt": chunk_prompt,
                        "assistant": chunk_text
                    })
                
                # Save chunk progress
                prog["image_chunks"][image_key]["completed"].append(i)
                prog["image_chunks"][image_key]["chunks"][str(i)] = chunk_text
                self.save_progress(prog)
                
                print(f"   ✅ Chunk {i+1} translated and saved ({len(chunk_text)} chars)")
            else:
                if not _stop_new_vision_work_requested(check_stop_fn) and not self.last_image_call_was_cancelled():
                    print(f"   ⚠️ Chunk {i+1} returned no text")
            
            # Delay between chunks if not the last one
            if i < num_chunks - 1 and not was_stopped:
                self._api_delay_with_stop_check(check_stop_fn)
                if _stop_new_vision_work_requested(check_stop_fn):
                    was_stopped = True
                    break
        
        # Combine all chunk translations
        if all_translations:
            translated_text = "\n\n".join(all_translations)
            if was_stopped:
                translated_text += "\n\n[TRANSLATION STOPPED BY USER]"
            print(f"   ✅ Combined {len(all_translations)} chunks into final translation")
            return translated_text
        else:
            if not _stop_new_vision_work_requested(check_stop_fn) and not self.last_image_call_was_cancelled():
                print(f"   ❌ No successful translations from any chunks")
            return None

    def set_current_chapter(self, chapter_num):
        """Set the current chapter number for progress tracking"""
        self.current_chapter_num = chapter_num

    def begin_vision_ocr_progress(self, chapter_num, total, glossary_ref=None, write_translation=True, write_glossary=False):
        """Start tracking chapter-level Vision OCR request progress."""
        try:
            total = max(0, int(total))
        except (TypeError, ValueError):
            total = 0
        with self._vision_ocr_progress_lock:
            self._vision_ocr_progress_scope = {
                "chapter_num": chapter_num,
                "done": 0,
                "total": total,
                "reserved_pending": total,
                "api_started": False,
                "glossary_ref": glossary_ref,
                "chapter_file": os.path.basename(str((glossary_ref or {}).get("chapter_file") or getattr(self, "current_chapter_file", "") or "")),
                "chapter_obj": getattr(self, "current_chapter_obj", None),
                "write_translation": bool(write_translation),
                "write_glossary": bool(write_glossary),
            }
        self.begin_vision_ocr_summary(chapter_num)
        self._write_vision_ocr_progress()

    def begin_vision_ocr_summary(self, chapter_num=None):
        with self._vision_ocr_summary_lock:
            self._vision_ocr_summary = {
                "chapter_num": chapter_num,
                "seen": 0,
                "cache_hits": 0,
                "cache_no_text": 0,
                "no_text": 0,
                "api_requests": 0,
            }

    def record_vision_ocr_summary(self, **increments):
        with self._vision_ocr_summary_lock:
            if self._vision_ocr_summary is None:
                return
            for key, value in increments.items():
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    value = 0
                if value:
                    self._vision_ocr_summary[key] = int(self._vision_ocr_summary.get(key, 0) or 0) + value

    def _print_vision_ocr_summary(self, status="complete"):
        with self._vision_ocr_summary_lock:
            summary = dict(self._vision_ocr_summary or {})
        if not summary:
            return
        seen = int(summary.get("seen", 0) or 0)
        cache_hits = int(summary.get("cache_hits", 0) or 0)
        cache_no_text = int(summary.get("cache_no_text", 0) or 0)
        no_text = int(summary.get("no_text", 0) or 0)
        api_requests = int(summary.get("api_requests", 0) or 0)
        if not any((seen, cache_hits, cache_no_text, no_text, api_requests)):
            return
        chapter_num = summary.get("chapter_num")
        summary["status"] = "cancelled" if status == "cancelled" else "complete"
        self._last_vision_ocr_summary = summary
        label = f"Chapter {chapter_num}" if chapter_num is not None else "chapter"
        status_label = "cancelled" if status == "cancelled" else "complete"
        parts = [f"{seen} image(s) checked"]
        if cache_hits:
            parts.append(f"{cache_hits} cached OCR hit(s)")
        if cache_no_text:
            parts.append(f"{cache_no_text} cached cover/illustration skip(s)")
        if no_text:
            parts.append(f"{no_text} cover/illustration skip(s)")
        if api_requests:
            parts.append(f"{api_requests} new OCR request(s)")
        if getattr(self, "_suppress_vision_ocr_summary_log", False):
            return
        print(f"   OCR Combined for {label} ({status_label}): {', '.join(parts)}")

    def reserve_vision_ocr_progress_units(self, units=1):
        """Reserve known OCR work before cached/fresh requests are split."""
        try:
            units = int(units)
        except (TypeError, ValueError):
            units = 1
        if units <= 0:
            return
        with self._vision_ocr_progress_lock:
            if not self._vision_ocr_progress_scope:
                return
            scope = self._vision_ocr_progress_scope
            if scope.get("cancelled"):
                return
            scope["total"] = max(0, int(scope.get("total", 0) or 0) + units)
            scope["reserved_pending"] = max(0, int(scope.get("reserved_pending", 0) or 0) + units)
        self._write_vision_ocr_progress()

    def mark_vision_ocr_progress_started(self, units=1):
        """Count OCR requests only when they are actually sent."""
        try:
            units = int(units)
        except (TypeError, ValueError):
            units = 1
        if units <= 0:
            return
        with self._vision_ocr_progress_lock:
            if not self._vision_ocr_progress_scope:
                return
            scope = self._vision_ocr_progress_scope
            if scope.get("cancelled"):
                return
            scope["api_started"] = True
            reserved_pending = max(0, int(scope.get("reserved_pending", 0) or 0))
            consume_reserved = min(reserved_pending, units)
            scope["reserved_pending"] = reserved_pending - consume_reserved
            unreserved_units = units - consume_reserved
            if unreserved_units:
                scope["total"] = max(0, int(scope.get("total", 0) or 0) + unreserved_units)
        self._write_vision_ocr_progress()

    def mark_vision_ocr_progress_cached_done(self, units=1):
        """Count OCR work satisfied by an existing OCR cache file."""
        try:
            units = int(units)
        except (TypeError, ValueError):
            units = 1
        if units <= 0:
            return
        with self._vision_ocr_progress_lock:
            if not self._vision_ocr_progress_scope:
                return
            scope = self._vision_ocr_progress_scope
            if scope.get("cancelled"):
                return
            reserved_pending = max(0, int(scope.get("reserved_pending", 0) or 0))
            consume_reserved = min(reserved_pending, units)
            scope["reserved_pending"] = reserved_pending - consume_reserved
            unreserved_units = units - consume_reserved
            if unreserved_units:
                scope["total"] = max(0, int(scope.get("total", 0) or 0) + unreserved_units)
            current_done = int(scope.get("done", 0) or 0)
            total = int(scope.get("total", 0) or 0)
            scope["done"] = min(total, current_done + units) if total else current_done + units
        self._write_vision_ocr_progress()

    def mark_vision_ocr_progress_done(self, units=1):
        """Mark one or more OCR requests/images as finished."""
        try:
            units = int(units)
        except (TypeError, ValueError):
            units = 1
        if units <= 0:
            return
        with self._vision_ocr_progress_lock:
            if not self._vision_ocr_progress_scope:
                return
            scope = self._vision_ocr_progress_scope
            if scope.get("cancelled"):
                return
            scope["done"] = min(
                int(scope.get("total", 0)) if int(scope.get("total", 0)) > 0 else int(scope.get("done", 0)) + units,
                int(scope.get("done", 0)) + units,
            )
        self._write_vision_ocr_progress()

    def finish_vision_ocr_progress_cancelled(self):
        """Mark the current OCR progress row as failed/cancelled and stop later updates."""
        with self._vision_ocr_progress_lock:
            scope = dict(self._vision_ocr_progress_scope or {})
            if not scope or scope.get("cancelled"):
                return
            self._vision_ocr_progress_scope["cancelled"] = True
        chapter_num = scope.get("chapter_num")
        done = int(scope.get("done", 0) or 0)
        total = int(scope.get("total", 0) or 0)
        with self._vision_ocr_progress_write_lock:
            if scope.get("write_translation") and self.progress_manager and hasattr(self.progress_manager, "fail_ocr_progress"):
                try:
                    self.progress_manager.fail_ocr_progress(
                        chapter_num,
                        done=done,
                        total=total,
                        output_file=scope.get("chapter_file") or None,
                        chapter_obj=scope.get("chapter_obj") if isinstance(scope.get("chapter_obj"), dict) else None,
                    )
                except Exception as e:
                    print(f"   ⚠️ Vision OCR cancellation progress update failed: {e}")
            if scope.get("write_glossary"):
                ref = scope.get("glossary_ref")
                if ref:
                    self.update_vision_ocr_glossary_progress([ref], "failed")
                    self.update_vision_ocr_glossary_ocr_progress([ref], done, total)
        self._print_vision_ocr_summary(status="cancelled")
        self.clear_vision_ocr_progress()

    def finish_vision_ocr_progress_success(self):
        """Close the current OCR progress scope after OCR completes successfully."""
        with self._vision_ocr_progress_lock:
            if not self._vision_ocr_progress_scope:
                return
            scope = self._vision_ocr_progress_scope
            if scope.get("cancelled"):
                return
            total = int(scope.get("total", 0) or 0)
            done = int(scope.get("done", 0) or 0)
            if total > 0 and done < total:
                scope["done"] = total
                scope["reserved_pending"] = 0
                should_write = True
            else:
                should_write = False
        if should_write:
            self._write_vision_ocr_progress()
        self._print_vision_ocr_summary(status="complete")
        self.clear_vision_ocr_progress()

    def clear_vision_ocr_progress(self):
        with self._vision_ocr_progress_lock:
            self._vision_ocr_progress_scope = None
        with self._vision_ocr_summary_lock:
            self._vision_ocr_summary = None

    def _write_vision_ocr_progress(self):
        with self._vision_ocr_progress_lock:
            scope = dict(self._vision_ocr_progress_scope or {})
        if not scope:
            return
        if scope.get("cancelled"):
            return
        chapter_num = scope.get("chapter_num")
        done = int(scope.get("done", 0) or 0)
        total = int(scope.get("total", 0) or 0)
        with self._vision_ocr_progress_write_lock:
            if scope.get("write_translation") and self.progress_manager and hasattr(self.progress_manager, "update_ocr_progress"):
                try:
                    self.progress_manager.update_ocr_progress(
                        chapter_num,
                        done,
                        total,
                        output_file=scope.get("chapter_file") or None,
                        chapter_obj=scope.get("chapter_obj") if isinstance(scope.get("chapter_obj"), dict) else None,
                    )
                except Exception as e:
                    print(f"   ⚠️ Vision OCR translation progress update failed: {e}")
            if scope.get("write_glossary"):
                ref = scope.get("glossary_ref")
                if ref and scope.get("api_started"):
                    self.update_vision_ocr_glossary_ocr_progress([ref], done, total)

    def _call_vision_api(self, image_data, assistant_prompt, check_stop_fn):
        """Make the actual API call for vision translation with retry support"""
        if self._use_ocr_first_pipeline():
            try:
                ocr_text = self._load_saved_ocr_text(kind="single")
                if ocr_text:
                    print("   ♻️ Step 1/2: using this image's saved OCR text")
                    self.mark_vision_ocr_progress_cached_done()
                else:
                    print("   🔎 Step 1/2: OCR image with dedicated Vision OCR prompt...")
                    ocr_text = self._call_vision_ocr_api(image_data, assistant_prompt, check_stop_fn)
                if not ocr_text:
                    return None
                if self._is_ocr_no_response(ocr_text):
                    self._preserve_current_image = True
                    print("   OCR marked image as cover/illustration; preserving original image and skipping translation")
                    return None
                self._save_ocr_text(ocr_text, kind="single")
                print(f"   ✅ OCR complete ({len(ocr_text)} chars)")
                print("   🌐 Step 2/2: Translating OCR text...")
                translated = self._translate_ocr_text(ocr_text, assistant_prompt, check_stop_fn)
                if translated:
                    print(f"   ✅ OCR text translated ({len(translated)} chars)")
                return translated
            except Exception as e:
                err = str(e)
                if "DeepSeek OpenAI-compatible chat endpoints only accept text" in err:
                    print(
                        "   ❌ DeepSeek cannot perform the OCR image step. "
                        "Use a vision-capable model/endpoint for Vision OCR, then DeepSeek can translate the OCR text."
                    )
                raise

        # Build messages - NO HARDCODED PROMPT
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        # Add context from previous chunks if contextual is enabled
        if hasattr(self, 'contextual_enabled') and self.contextual_enabled:
            if hasattr(self, 'image_chunk_context') and self.image_chunk_context:
                # Include ALL previous chunks from this image, not just last 2
                print(f"   📚 Including ALL {len(self.image_chunk_context)} previous chunks as context")
                
                for ctx in self.image_chunk_context:
                    if ctx.get("assistant_prompt"):
                        messages.append({"role": "assistant", "content": ctx["assistant_prompt"]})
                    messages.append({"role": "assistant", "content": ctx["assistant"]})
        
        # Add current chunk prompt as assistant; user message only carries the image payload (no extra text)
        if assistant_prompt and assistant_prompt.strip():
            messages.append({"role": "assistant", "content": assistant_prompt})
        # User message carries only the image payload; no empty text part
        messages.append({"role": "user"})
        messages = _apply_direct_text_message_overrides(messages)
        saved_path = None
        if self._current_image_api_context() == "image_translation":
            saved_path = self._saved_translation_path(messages, image_data)
            saved_translation = self._load_saved_translation(saved_path)
            if saved_translation:
                return saved_translation
        if hasattr(self, 'current_chapter_num'):
            chapter_num = self.current_chapter_num
            image_idx = getattr(self, 'current_image_index', 0)
            output_filename = f"response_{chapter_num:03d}_Chapter_{chapter_num}_image_{image_idx}.html"
            self.client.set_output_filename(output_filename)        

        retry_timeout_enabled = os.getenv("RETRY_TIMEOUT", "1") == "1"
        chunk_timeout = int(os.getenv("CHUNK_TIMEOUT", "1800")) if retry_timeout_enabled else None
        max_timeout_retries = 2
        
        # Store original values
        original_max_tokens = self.image_max_tokens
        original_temp = self.temperature
        
        # Initialize retry counters
        timeout_retry_count = 0
        
        while True:
            try:
                if _stop_new_vision_work_requested(check_stop_fn):
                    self._mark_image_call_cancelled()
                    return None

                api_context = self._current_image_api_context()
                current_max_tokens = self.image_max_tokens
                current_temp = self.temperature
                
                print(f"   🔄 Calling vision API...")
                if api_context != "image_translation":
                    print(f"   📡 Image API context: {api_context}")
                print(f"   📊 Using temperature: {current_temp}")
                print(f"   📊 Output Token Limit: {current_max_tokens}")
                
                if chunk_timeout:
                    print(f"   ⏱️ Timeout enabled: {chunk_timeout} seconds")
                
                chapter_context = None
                chapter_num_for_context = getattr(self, 'current_chapter_num', None)
                if chapter_num_for_context is not None:
                    chapter_context = {"chapter": chapter_num_for_context}

                # Use the new interrupt function
                translation_response, trans_finish = send_image_with_interrupt(
                    self.client,
                    messages,
                    image_data,
                    current_temp,
                    current_max_tokens,
                    check_stop_fn,
                    chunk_timeout,
                    api_context,
                    chapter_context=chapter_context,
                )

                if _stop_new_vision_work_requested(check_stop_fn):
                    self._mark_image_call_cancelled()
                    return None
                
                print(f"   📡 API response received, finish_reason: {trans_finish}")
                
                # Check if translation was truncated
                if trans_finish in ["length", "max_tokens"]:
                    print(f"   ⚠️ Translation was TRUNCATED! Consider increasing Max tokens.")
                    translation_response += "\n\n[TRANSLATION TRUNCATED DUE TO TOKEN LIMIT]"
                
                # Success - restore original values if they were changed
                if timeout_retry_count > 0:
                    self.image_max_tokens = original_max_tokens
                    self.temperature = original_temp
                    print(f"   ✅ Restored original settings after successful retry")
                
                if saved_path:
                    self._store_saved_translation(saved_path, translation_response.strip(), trans_finish)
                return translation_response.strip()
                
            except Exception as e:
                from unified_api_client import UnifiedClientError
                error_msg = str(e)
                
                # Handle user stop / graceful stop / cancellation
                error_lower = error_msg.lower()
                is_cancel = (
                    "stopped by user" in error_lower
                    or "graceful stop active" in error_lower
                    or "operation cancelled" in error_lower
                    or "cancelled by user" in error_lower
                    or (isinstance(e, UnifiedClientError) and getattr(e, 'error_type', None) == 'cancelled')
                )
                if is_cancel:
                    self._mark_image_call_cancelled()
                    self._log_image_stop_once(f"   ⏹️ Image translation stopped: {error_msg}", check_stop_fn)
                    return None
                print(f"\n🔍 DEBUG: Image Translation Failed")
                print(f"   Error: {error_msg}")
                print(f"   Error Type: {type(e).__name__}")
                # Handle timeout specifically
                if "took" in error_msg and "timeout:" in error_msg:
                    if timeout_retry_count < max_timeout_retries:
                        timeout_retry_count += 1
                        print(f"    ⏱️ Chunk took too long, retry {timeout_retry_count}/{max_timeout_retries}")
                        
                        print(f"    🔄 Retrying")
                       
                        time.sleep(2)
                        continue
                    else:
                        print(f"   ❌ Max timeout retries reached for image")
                        # Restore original values
                        self.image_max_tokens = original_max_tokens
                        self.temperature = original_temp
                        return f"[Image Translation Error: Timeout after {max_timeout_retries} retries]"
                
                # Handle other timeouts
                elif "timed out" in error_msg and "timeout:" not in error_msg:
                    print(f"   ⚠️ {error_msg}, retrying...")
                    time.sleep(5)
                    continue
                
                # For other errors, restore values and return error
                if timeout_retry_count > 0:
                    self.image_max_tokens = original_max_tokens
                    self.temperature = original_temp
                
                print(f"   ❌ Translation failed: {e}")
                print(f"   ❌ Error type: {type(e).__name__}")
                return f"[Image Translation Error: {str(e)}]"


    def _clean_translation_response(self, response):
        """Clean AI artifacts from translation response while preserving content"""
        if not response or not response.strip():
            return response
        
        # First, preserve the original response length for debugging
        original_length = len(response)
        
        # Remove common AI prefixes - but be more careful
        lines = response.split('\n')
        
        # Check if first line is just a prefix without content
        if len(lines) > 1 and lines[0].strip() and lines[0].strip().lower() in [
            'sure', 'here', "i'll translate", 'certainly', 'okay', 
            'here is the translation:', 'translation:', "here's the translation:",
            "i'll translate the text from the image:", "let me translate that for you:"
        ]:
            # Remove only the first line if it's just a prefix
            response = '\n'.join(lines[1:]).strip()
        elif len(lines) > 1 and lines[0].strip() and any(
            lines[0].strip().lower().startswith(prefix) 
            for prefix in ['sure,', 'here,', "i'll translate", 'certainly,', 'okay,']
        ):
            # Check if the first line contains actual translation content after the prefix
            first_line = lines[0].strip()
            # Look for a colon or period that might separate prefix from content
            for sep in [':', '.', ',']:
                if sep in first_line:
                    parts = first_line.split(sep, 1)
                    if len(parts) > 1 and parts[1].strip():
                        # There's content after the separator, keep it
                        lines[0] = parts[1].strip()
                        response = '\n'.join(lines).strip()
                        break
            else:
                # No separator found with content, remove the whole first line
                response = '\n'.join(lines[1:]).strip()
        
        # Log if we removed significant content
        cleaned_length = len(response)
        if cleaned_length == 0 and original_length > 0:
            print(f"   ⚠️ WARNING: Cleaning removed all content! Original: {original_length} chars")
            print(f"   ⚠️ First 200 chars were: {response[:200]}")
        elif cleaned_length < original_length * 0.5:
            print(f"   ⚠️ WARNING: Cleaning removed >50% of content! {original_length} → {cleaned_length}")
        
        return response

    def _save_translation_debug(self, image_path, translated_text):
        """Save translation to file for debugging"""
        trans_filename = f"translated_{os.path.basename(image_path)}.txt"
        trans_dir = os.path.join(self.ocr_dir, "translations")
        os.makedirs(trans_dir, exist_ok=True)
        trans_filepath = os.path.join(trans_dir, trans_filename)
        
        try:
            with open(trans_filepath, 'w', encoding='utf-8') as f:
                f.write(translated_text)
            print(f"   💾 Saved translation to: {trans_filename}")
        except Exception as e:
            print(f"   ⚠️ Could not save translation file: {e}")

    def _remove_http_links(self, text: str) -> str:
        """Remove HTTP/HTTPS URLs from text while preserving other content"""
        # Pattern to match URLs
        url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+(?:\.[^\s<>"{}|\\^`\[\]]+)*'
        
        # Replace URLs with empty string
        cleaned_text = re.sub(url_pattern, '', text)
        
        # Clean up extra whitespace that may result from URL removal
        cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
        
        return cleaned_text

    def _sanitize_unicode_characters(self, text: str) -> str:
        """Remove invalid Unicode characters and common fallback boxes"""
        if not text:
            return text
        import re
        original = text
        # Replacement character and common geometric fallbacks
        text = text.replace('\ufffd', '')
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        text = text.replace('\u2028', '\n').replace('\u2029', '\n')
        for ch in ['□','◇','◆','■','▢','▣','▤','▥','▦','▧','▨','▩']:
            text = text.replace(ch, '')
        text = re.sub(r'[\u200b-\u200f\u202a-\u202f\u205f-\u206f\ufeff]', '', text)
        text = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F-\x9F]', '', text)
        try:
            text = text.encode('utf-8', errors='ignore').decode('utf-8')
        except UnicodeError:
            pass
        # Normalize only horizontal whitespace. OCR/vision mode relies on
        # line breaks for reading order, so never collapse \n into spaces.
        text = re.sub(r'[ \t\f\v]+', ' ', text)
        text = re.sub(r' *\n *', '\n', text)
        text = re.sub(r'\n{4,}', '\n\n\n', text)
        text = text.strip()
        return text
    
    def _create_html_output(self, img_rel_path, translated_text, is_long_text, hide_label, was_stopped):
        print(f"   🔍 DEBUG: Creating HTML output")
        print(f"   Total translation length: {len(translated_text)} chars")
        if len(translated_text) > 50000:
            print(f"   ⚠️ WARNING: Translation suspiciously large!")
        """Create the final HTML output"""
        # Check if the translation is primarily a URL (only a URL and nothing else)
        url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+(?:\.[^\s<>"{}|\\^`\[\]]+)*'
        
        # Check if the entire content is just a URL
        url_match = re.match(r'^\s*' + url_pattern + r'\s*$', translated_text.strip())
        is_only_url = bool(url_match)
        
        # Build the label HTML if needed
        if hide_label:
            label_html = ""
            # Remove URLs from the text, but keep other content
            cleaned_text = self._remove_http_links(translated_text)
            
            # If after removing URLs there's no content left, and original was only URL
            if not cleaned_text and is_only_url:
                translated_text = "[Image contains only URL]"
            else:
                # Use the cleaned text (URLs removed, other content preserved)
                translated_text = cleaned_text
        else:
            if was_stopped:
                label_html = f'<p><em>(partial)</em></p>\n'
            else:
                label_html = ""
        
        # Build the image HTML based on type - or skip it entirely if hide_label is enabled
        if hide_label:
            # Don't include the image at all when hide_label is enabled
            image_html = ""
            css_class = "translated-text-only"
        elif is_long_text:
            image_html = f"""<details>
                <summary>📖 View Original Image</summary>
                <img src="{img_rel_path}" alt="Original image" />
            </details>"""
            css_class = "image-with-translation webnovel-image"
        else:
            image_html = f'<img src="{img_rel_path}" alt="Original image" />'
            css_class = "image-with-translation"
        
        # Combine everything
        return f"""<div class="{css_class}">
            {image_html}
            <div class="image-translation">
                {label_html}{self._format_translation_as_html(translated_text)}
            </div>
        </div>"""
            
    def _api_delay_with_stop_check(self, check_stop_fn):
        """API delay with stop checking"""
        # Check for stop during delay (split into 0.1s intervals)
        for i in range(int(self.api_delay * 10)):
            if _stop_new_vision_work_requested(check_stop_fn):
                return True
            time.sleep(0.1)
        return False
    
    def _format_translation_as_html(self, text: str) -> str:
        """Format translated text as HTML paragraphs"""
        # Convert to string and strip whitespace
        text = str(text).strip()
        
        # Remove various tuple wrapping patterns
        # Handle complete tuple wrapping
        if text.startswith('("') and text.endswith('")'):
            text = text[2:-2]
        elif text.startswith("('") and text.endswith("')"):
            text = text[2:-2]
        # Handle incomplete tuple wrapping (like just (" at the start)
        elif text.startswith('("'):
            text = text[2:]
        elif text.startswith("('"):
            text = text[2:]
        elif text.startswith('('):
            # Check if it looks like a tuple representation
            if len(text) > 1 and text[1] in ['"', "'"]:
                text = text[2:]  # Remove (" or ('
            else:
                text = text[1:]  # Just remove the (
        
        # Remove trailing tuple markers if present
        if text.endswith('")'):
            text = text[:-2]
        elif text.endswith("')"):
            text = text[:-2]
        elif text.endswith(')') and len(text) > 1 and text[-2] in ['"', "'"]:
            text = text[:-2]
        
        # Ensure we have actual newlines, not escaped ones
        if '\\n' in text:
            print(f"   🔧 Found literal \\n in text, converting to actual newlines")
            text = text.replace('\\n', '\n')
        
        # Some providers return already-rendered HTML even when their streaming
        # chunks showed Markdown. Preserve valid block markup directly; wrapping
        # it creates invalid <p><h2>...</h2><p>...</p></p> trees that parsers can
        # restructure or discard during chapter insertion.
        if re.search(r'<(?:h[1-6]|p|div|ul|ol|li|blockquote|pre|table)\b', text, re.IGNORECASE):
            fragment = BeautifulSoup(text, 'html.parser')
            return ''.join(str(node) for node in fragment.contents).strip()

        # Split by double newlines for paragraphs
        paragraphs = text.split('\n\n')
        html_parts = []
        
        for para in paragraphs:
            para = para.strip()
            if para:
                para_lines = para.splitlines()
                heading_match = re.match(r'^(#{1,6})\s+(.+?)\s*$', para_lines[0]) if para_lines else None
                if heading_match:
                    level = len(heading_match.group(1))
                    html_parts.append(f'<h{level}>{html.escape(heading_match.group(2).strip())}</h{level}>')
                    remainder = '\n'.join(para_lines[1:]).strip()
                    if remainder:
                        html_parts.append(f'<p>{remainder}</p>')
                    continue
                # Check if it's dialogue (starts with quotes)
                if para.startswith(('"', '"', '「', '『', '"')):
                    html_parts.append(f'<p class="dialogue">{para}</p>')
                else:
                    html_parts.append(f'<p>{para}</p>')
        
        # If no paragraphs were created (single line), wrap it
        if not html_parts and text.strip():
            html_parts.append(f'<p>{text.strip()}</p>')
        
        result = '\n'.join(html_parts)
        
        # Debug output
        print(f"   📝 Created {len(html_parts)} paragraphs from text")
        
        return result

    def _unescape_response_text(self, text):
        """Unescape text that comes back with literal \n characters"""
        if not text:
            return text
        
        # Convert to string if needed
        text = str(text)
        
        # Remove tuple wrapping if present (e.g., ('text') or ("text"))
        if text.startswith('("') and text.endswith('")'):
            text = text[2:-2]
        elif text.startswith("('") and text.endswith("')"):
            text = text[2:-2]
        elif text.startswith('(') and text.endswith(')') and len(text) > 2:
            # Check if it's a single-item tuple representation
            inner = text[1:-1].strip()
            if (inner.startswith('"') and inner.endswith('"')) or (inner.startswith("'") and inner.endswith("'")):
                text = inner[1:-1]
        
        # Handle escaped characters - convert literal \n to actual newlines
        text = text.replace('\\n', '\n')
        text = text.replace('\\t', '\t')
        text = text.replace('\\"', '"')
        text = text.replace("\\'", "'")
        text = text.replace('\\\\', '\\')
        
        return text
    
    def update_chapter_with_translated_images(self, chapter_html: str, image_translations: Dict[str, str]) -> str:
        """
        Update chapter HTML to include image translations
        
        Args:
            chapter_html: Original chapter HTML
            image_translations: Dict mapping original image paths to translation HTML
            
        Returns:
            Updated HTML
        """
        soup = BeautifulSoup(chapter_html, 'html.parser')
        
        for img in soup.find_all('img'):
            src = img.get('src', '')
            if src in image_translations:
                # Replace the img tag with the translation HTML
                translation_html = image_translations[src]
                new_element = BeautifulSoup(translation_html, 'html.parser')
                img.replace_with(new_element)
                
        return str(soup)
    
    def save_translation_log(self, chapter_num: int, translations: Dict[str, str]):
        """
        Save a log of all translations for a chapter
        
        Args:
            chapter_num: Chapter number
            translations: Dict of image path to translated text
        """
        if not translations:
            return
            
        log_dir = os.path.join(self.translated_images_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        
        log_file = os.path.join(log_dir, f'chapter_{chapter_num}_translations.json')
        
        log_data = {
            'chapter': chapter_num,
            'timestamp': os.environ.get('TZ', 'UTC'),
            'translations': {}
        }
        
        for img_path, translation in translations.items():
            # Extract just the text from HTML if needed
            if '<div class="image-translation">' in translation:
                soup = BeautifulSoup(translation, 'html.parser')
                text_div = soup.find('div', class_='image-translation')
                if text_div:
                    # Remove the header paragraph
                    header = text_div.find('p')
                    if header and ('(partial)' in header.text or '[Image text translation' in header.text):
                        header.decompose()
                    text = text_div.get_text(separator='\n').strip()
                else:
                    text = translation
            else:
                text = translation
                
            log_data['translations'][os.path.basename(img_path)] = text
        
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)
            
        print(f"   📝 Saved translation log: {os.path.basename(log_file)}")
