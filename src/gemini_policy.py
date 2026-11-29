"""Exact, provider-specific Gemini policy refusal artifacts."""

GOOGLE_PROHIBITED_USE_POLICY_MESSAGE = (
    "The prompt could not be submitted. The prompt contains sensitive words that "
    "violate Google's [Generative AI Prohibited Use policy]"
    "(https://policies.google.com/terms/generative-ai/use-policy). Try rephrasing "
    "the prompt. If you think this was an error, [send feedback]"
    "(https://ai.google.dev/gemini-api/docs/troubleshooting)."
)


def is_google_prohibited_use_policy_refusal(content) -> bool:
    """Return True only for Google's complete canonical policy refusal text."""
    return (
        isinstance(content, str)
        and content.strip() == GOOGLE_PROHIBITED_USE_POLICY_MESSAGE
    )


#: Adjustable Gemini harm categories (API names) with their Other Settings labels, in send order.
GEMINI_SAFETY_CATEGORIES = (
    ("HARM_CATEGORY_HATE_SPEECH", "Hate speech"),
    ("HARM_CATEGORY_DANGEROUS_CONTENT", "Dangerous content"),
    ("HARM_CATEGORY_SEXUALLY_EXPLICIT", "Sexually explicit"),
    ("HARM_CATEGORY_HARASSMENT", "Harassment"),
    ("HARM_CATEGORY_CIVIC_INTEGRITY", "Civic integrity"),
    ("HARM_CATEGORY_JAILBREAK", "Jailbreak"),
)
GEMINI_SAFETY_THRESHOLDS = ("OFF", "BLOCK_NONE", "BLOCK_ONLY_HIGH", "BLOCK_MEDIUM_AND_ABOVE", "BLOCK_LOW_AND_ABOVE")


def gemini_safety_thresholds(default="OFF"):
    """``[(category, threshold), ...]`` for every adjustable category: its own threshold from
    ``GEMINI_SAFETY_CATEGORY_THRESHOLDS`` (JSON ``{category: threshold}``, set in Other Settings),
    else ``GEMINI_SAFETY_THRESHOLD``, else ``default``. Unknown values fall back the same way."""
    import json
    import os
    base = str(os.getenv("GEMINI_SAFETY_THRESHOLD", default) or default).strip().upper()
    if base not in GEMINI_SAFETY_THRESHOLDS:
        base = default
    try:
        overrides = json.loads(os.getenv("GEMINI_SAFETY_CATEGORY_THRESHOLDS", "") or "{}")
    except (TypeError, ValueError):
        overrides = {}
    if not isinstance(overrides, dict):
        overrides = {}
    result = []
    for category, _label in GEMINI_SAFETY_CATEGORIES:
        value = str(overrides.get(category) or "").strip().upper()
        result.append((category, value if value in GEMINI_SAFETY_THRESHOLDS else base))
    return result


def describe_gemini_safety(pairs):
    """``(status, readable)`` for the safety log and payload record of ``gemini_safety_thresholds()``:
    "DISABLED - All categories set to X" when they agree, else the per-category values."""
    readable = {category.replace("HARM_CATEGORY_", ""): threshold for category, threshold in pairs}
    values = set(readable.values())
    if len(values) == 1:
        return f"DISABLED - All categories set to {values.pop()}", readable
    return "DISABLED - Per category: " + ", ".join(f"{k}={v}" for k, v in readable.items()), readable


# [thinking_md_poll v2]
def _gemini_version(model):
    """``(major, minor)`` of a numbered Gemini model (``gemini-3-flash`` -> (3, 0)), else None."""
    import re
    match = re.search(r"(?:^|/)gemini-(\d+)(?:\.(\d+))?(?=[-.:@]|$)", str(model or "").lower())
    return (int(match.group(1)), int(match.group(2) or 0)) if match else None


def uses_gemini_thinking_level(model) -> bool:
    """Gemini 3+, and gemini-robotics-er-* models, use levels, not budgets."""
    version = _gemini_version(model)
    if version and version[0] >= 3:
        return True
    norm = _normalize_gemini_model_id(model)
    return norm.startswith("gemini-robotics-er-")


GEMINI_THINKING_LEVELS = ('minimal', 'low', 'medium', 'high', 'xhigh')

# Built-in snapshot of "## Controlling thinking" from https://aistudio.google.com/docs/thinking.md
_BUILTIN_GEMINI_THINKING_LEVELS = {
    "gemini-4-carbon": ("low", "medium", "high"),
    "gemini-4-argon": ("low", "medium", "high"),
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
    "gemini-3.8-flash": ("low", "medium", "high"),
    "gemini-3.6-flash": ("minimal", "low", "medium", "high"),
    "gemini-3.5-flash-lite": ("minimal", "low", "medium", "high"),
    "gemini-3.1-pro-preview": ("low", "medium", "high"),
    "gemini-3.1-flash-lite": ("minimal", "low", "medium", "high"),
    "gemini-3.1-flash-lite-image": ("minimal", "high"),
    "gemini-3-flash-preview": ("minimal", "low", "medium", "high"),
    "gemini-3-pro-preview": ("low", "high"),
    "gemini-2.5-pro": ("low", "medium", "high"),
    "gemini-2.5-flash": ("low", "medium", "high"),
    "gemini-2.5-flash-lite": ("low", "medium", "high"),
    "gemini-robotics-er-2-preview": ("minimal", "low", "medium", "high"),
}

_THINKING_DOC_URLS = (
    "https://aistudio.google.com/docs/thinking.md",
    "https://ai.google.dev/gemini-api/docs/thinking.md.txt",
)
_THINKING_DOC_TTL_SECONDS = 86400          # 24 hours
_THINKING_DOC_FAILURE_RETRY_SECONDS = 300  # 5-minute cooldown after failed fetch
import threading as _gp_threading
_THINKING_DOC_LOCK = _gp_threading.Lock()
_THINKING_DOC_CACHE = None
_THINKING_DOC_CACHE_TS = 0.0
_THINKING_DOC_LAST_FAILURE_TS = 0.0
_THINKING_DOC_FETCH_ATTEMPTED = False
_THINKING_DOC_REFRESHING = False
_THINKING_DOC_SYNC_EVENT = None
_UNSEEN_GEMINI_MODELS_POLLED = set()


def _thinking_cache_path():
    """Sister file to model_catalog_cache.json in the exact same directory."""
    import os
    import platform
    import sys
    import tempfile
    for mod_name in ("model_options", "src.model_options"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "_model_catalog_cache_path"):
            try:
                catalog_path = mod._model_catalog_cache_path()
                if catalog_path:
                    return os.path.join(os.path.dirname(catalog_path), "gemini_thinking_levels_cache.json")
            except Exception:
                pass
    for mod_name in ("model_options", "src.model_options"):
        try:
            mod = __import__(mod_name, fromlist=["_model_catalog_cache_path"])
            catalog_path = mod._model_catalog_cache_path()
            if catalog_path:
                return os.path.join(os.path.dirname(catalog_path), "gemini_thinking_levels_cache.json")
        except Exception:
            pass
    override = str(os.getenv("GLOSSARION_MODEL_CATALOG_CACHE", "") or "").strip()
    if override:
        return os.path.join(os.path.dirname(os.path.abspath(override)), "gemini_thinking_levels_cache.json")
    if platform.system() == "Windows":
        root = os.getenv("LOCALAPPDATA") or os.getenv("APPDATA") or tempfile.gettempdir()
    elif platform.system() == "Darwin":
        root = os.path.join(os.path.expanduser("~"), "Library", "Caches")
    else:
        root = os.getenv("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(root, "Glossarion", "gemini_thinking_levels_cache.json")


def _normalize_gemini_model_id(model) -> str:
    text = str(model or "").strip().lower()
    if not text:
        return ""
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    for sep in ("@", ":"):
        if sep in text:
            text = text.split(sep, 1)[0]
    return text.strip()


def _extract_model_key_from_cell(cell_text: str) -> str:
    import re
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", str(cell_text or "").lower())
    cleaned = re.sub(r"[`*]", "", cleaned).strip()
    m = re.search(r"(?:gemini|gemma)-[a-z0-9.-]+", cleaned)
    return m.group(0).rstrip(".-") if m else ""


def _parse_thinking_md_levels(md_text: str):
    """Parse the '## Controlling thinking' Levels Supported table from thinking.md."""
    import re
    if not md_text or not isinstance(md_text, str):
        return {}

    valid_set = set(GEMINI_THINKING_LEVELS)
    parsed = {}

    section = md_text
    sec_match = re.search(r"^##\s+Controlling\s+thinking\b([\s\S]*?)(?:\n^##\s+|\Z)", md_text, re.IGNORECASE | re.MULTILINE)
    if sec_match:
        section = sec_match.group(1)

    in_levels_table = False
    model_col = 0
    levels_col = -1
    for raw_line in section.splitlines():
        line = raw_line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            if in_levels_table and line:
                in_levels_table = False
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 2:
            continue
        lower_cells = [re.sub(r"[`*]", "", c).strip().lower() for c in cells]
        if any("model" in c for c in lower_cells) and any(("levels supported" in c or "thinking_level" in c) for c in lower_cells):
            model_col = next((i for i, c in enumerate(lower_cells) if "model" in c), 0)
            levels_col = next((i for i, c in enumerate(lower_cells) if ("levels supported" in c or "thinking_level" in c)), len(cells) - 1)
            in_levels_table = True
            continue
        if all(set(c.replace("-", "").replace(":", "").strip()) == set() for c in cells):
            continue
        if not in_levels_table or max(model_col, levels_col) >= len(cells):
            continue

        model_key = _extract_model_key_from_cell(cells[model_col])
        if not model_key:
            continue
        levels_cell = re.sub(r"[`*]", "", cells[levels_col].lower())
        levels = tuple(
            lvl for lvl in GEMINI_THINKING_LEVELS
            if re.search(rf"\b{lvl}\b", levels_cell) and lvl in valid_set
        )
        if levels:
            parsed[model_key] = levels

    if not parsed and "{% table %}" in section:
        t_match = re.search(r"\{%\s*table[^%]*%\}([\s\S]*?)\{%\s*/table\s*%\}", section, re.IGNORECASE)
        table_body = t_match.group(1) if t_match else section
        raw_rows = re.split(r"(?m)^\s*---\s*$", table_body)
        parsed_rows = []
        for raw_row in raw_rows:
            row_cells = []
            for ln in raw_row.splitlines():
                s = ln.strip()
                if s.startswith("* "):
                    row_cells.append(s[2:].strip())
                elif row_cells and s:
                    row_cells[-1] = row_cells[-1] + " " + s
            if row_cells:
                parsed_rows.append(row_cells)
        if parsed_rows:
            hdr = [re.sub(r"[`*]", "", h).strip().lower() for h in parsed_rows[0]]
            m_idx = next((i for i, h in enumerate(hdr) if "model" in h), 0)
            l_idx = next((i for i, h in enumerate(hdr) if ("levels supported" in h or "thinking_level" in h)), -1)
            if l_idx >= 0:
                for row_cells in parsed_rows[1:]:
                    if max(m_idx, l_idx) >= len(row_cells):
                        continue
                    model_key = _extract_model_key_from_cell(row_cells[m_idx])
                    if not model_key:
                        continue
                    lvl_cell = re.sub(r"[`*]", "", row_cells[l_idx].lower())
                    levels = tuple(
                        lvl for lvl in GEMINI_THINKING_LEVELS
                        if re.search(rf"\b{lvl}\b", lvl_cell) and lvl in valid_set
                    )
                    if levels:
                        parsed[model_key] = levels

    return parsed


def _load_thinking_disk_cache():
    import json
    import math
    import os
    cache_file = _thinking_cache_path()
    if not os.path.exists(cache_file):
        return None, 0.0
    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        ts = float(data.get("fetched_at", 0.0) or 0.0)
        if isinstance(data.get("fetched_at"), bool) or not math.isfinite(ts) or ts < 0:
            ts = 0.0
        models = data.get("models") or {}
        if not isinstance(models, dict) or not models:
            return None, 0.0
        valid_set = set(GEMINI_THINKING_LEVELS)
        cleaned = {}
        for k, v in models.items():
            if isinstance(v, (list, tuple)):
                lvls = tuple(x for x in GEMINI_THINKING_LEVELS if x in set(str(i).lower() for i in v) and x in valid_set)
                if lvls:
                    cleaned[str(k).lower()] = lvls
        return cleaned or None, ts
    except Exception:
        return None, 0.0


def _save_thinking_disk_cache(models_map):
    import json
    import os
    import tempfile
    import time
    cache_file = _thinking_cache_path()
    cache_dir = os.path.dirname(cache_file)
    tmp_path = None
    try:
        os.makedirs(cache_dir, exist_ok=True)
        payload = {
            "fetched_at": time.time(),
            "source": _THINKING_DOC_URLS[0],
            "models": {k: list(v) for k, v in sorted(models_map.items())},
        }
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_dir, prefix=".tmp_gl_think_", suffix=".json", delete=False) as tf:
            tmp_path = tf.name
            json.dump(payload, tf, ensure_ascii=False, indent=2)
        os.replace(tmp_path, cache_file)
    except Exception:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def _fetch_thinking_md_table(timeout: float = 4.0):
    import os
    if os.getenv("GLOSSARION_DISABLE_THINKING_DOC_FETCH", "0") == "1":
        return None
    headers = {"User-Agent": "Glossarion/1.0", "Accept": "text/markdown, text/plain, */*"}
    try:
        import requests
    except ImportError:
        requests = None

    for url in _THINKING_DOC_URLS:
        try:
            if requests is not None:
                resp = requests.get(url, headers=headers, timeout=timeout)
                if getattr(resp, "status_code", 0) != 200:
                    continue
                raw = resp.text
            else:
                import urllib.request
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if getattr(resp, "status", 200) != 200:
                        continue
                    raw = resp.read().decode("utf-8", errors="replace")
            parsed = _parse_thinking_md_levels(raw)
            if parsed:
                return parsed
        except Exception:
            continue
    return None


def _refresh_thinking_table_sync(*, quiet: bool = False):
    global _THINKING_DOC_CACHE, _THINKING_DOC_CACHE_TS
    global _THINKING_DOC_LAST_FAILURE_TS, _THINKING_DOC_FETCH_ATTEMPTED, _THINKING_DOC_SYNC_EVENT
    import os
    import threading
    import time
    with _THINKING_DOC_LOCK:
        existing_evt = _THINKING_DOC_SYNC_EVENT
        if existing_evt is not None:
            is_leader = False
        else:
            existing_evt = threading.Event()
            _THINKING_DOC_SYNC_EVENT = existing_evt
            _THINKING_DOC_FETCH_ATTEMPTED = True
            is_leader = True

    if not is_leader:
        existing_evt.wait(timeout=6.0)
        return False

    ok = False
    try:
        parsed = _fetch_thinking_md_table(timeout=4.0)
        now = time.time()
        with _THINKING_DOC_LOCK:
            if parsed:
                merged = dict(_BUILTIN_GEMINI_THINKING_LEVELS)
                merged.update(parsed)
                _THINKING_DOC_CACHE = merged
                _THINKING_DOC_CACHE_TS = now
                _THINKING_DOC_LAST_FAILURE_TS = 0.0
                _UNSEEN_GEMINI_MODELS_POLLED.clear()
                _save_thinking_disk_cache(merged)
                ok = True
            else:
                if _THINKING_DOC_CACHE is None:
                    _THINKING_DOC_CACHE = dict(_BUILTIN_GEMINI_THINKING_LEVELS)
                _THINKING_DOC_LAST_FAILURE_TS = now
        if ok and not quiet:
            print(f"🧠 Polled Gemini thinking levels for {len(parsed)} models -> {os.path.basename(_thinking_cache_path())}")
    finally:
        with _THINKING_DOC_LOCK:
            _THINKING_DOC_SYNC_EVENT = None
        existing_evt.set()
    return ok


def _schedule_thinking_table_refresh():
    global _THINKING_DOC_REFRESHING
    import os
    import threading
    import time
    if os.getenv("GLOSSARION_DISABLE_THINKING_DOC_FETCH", "0") == "1":
        return
    with _THINKING_DOC_LOCK:
        if _THINKING_DOC_REFRESHING or _THINKING_DOC_SYNC_EVENT is not None:
            return
        if _THINKING_DOC_LAST_FAILURE_TS and (time.time() - _THINKING_DOC_LAST_FAILURE_TS) < _THINKING_DOC_FAILURE_RETRY_SECONDS:
            return
        _THINKING_DOC_REFRESHING = True

    def _worker():
        global _THINKING_DOC_REFRESHING
        try:
            _refresh_thinking_table_sync()
        finally:
            with _THINKING_DOC_LOCK:
                _THINKING_DOC_REFRESHING = False

    t = threading.Thread(target=_worker, name="thinking-md-refresh", daemon=True)
    t.start()


def _get_thinking_levels_table(allow_async_refresh: bool = True):
    global _THINKING_DOC_CACHE, _THINKING_DOC_CACHE_TS
    import time
    with _THINKING_DOC_LOCK:
        if _THINKING_DOC_CACHE is None:
            disk_map, disk_ts = _load_thinking_disk_cache()
            merged = dict(_BUILTIN_GEMINI_THINKING_LEVELS)
            if disk_map:
                merged.update(disk_map)
            _THINKING_DOC_CACHE = merged
            _THINKING_DOC_CACHE_TS = disk_ts
        now = time.time()
        stale = (now - _THINKING_DOC_CACHE_TS) > _THINKING_DOC_TTL_SECONDS
        in_cooldown = bool(_THINKING_DOC_LAST_FAILURE_TS and (now - _THINKING_DOC_LAST_FAILURE_TS) < _THINKING_DOC_FAILURE_RETRY_SECONDS)
        snapshot = dict(_THINKING_DOC_CACHE)
    if allow_async_refresh and stale and not in_cooldown:
        _schedule_thinking_table_refresh()
    return snapshot, stale, in_cooldown


def refresh_gemini_thinking_levels(*, force: bool = False, quiet: bool = False) -> bool:
    """Poll thinking.md and write gemini_thinking_levels_cache.json alongside model_catalog_cache.json.

    When ``force`` is False, respects the 24-hour TTL and failure cooldown.
    """
    import os
    if os.getenv("GLOSSARION_DISABLE_THINKING_DOC_FETCH", "0") == "1":
        return False
    _table, stale, in_cooldown = _get_thinking_levels_table(allow_async_refresh=False)
    if not force:
        if not stale:
            return True
        if in_cooldown:
            return False
    return _refresh_thinking_table_sync(quiet=quiet)


def _lookup_table_levels(model_id: str, table: dict):
    if not model_id:
        return None
    if model_id in table:
        return table[model_id]

    stripped = model_id
    for suffix in ("-latest", "-cyber-permissive", "-for-cyber"):
        if stripped.endswith(suffix):
            stripped = stripped[: -len(suffix)]
    if stripped in table:
        return table[stripped]
    if f"{stripped}-preview" in table:
        return table[f"{stripped}-preview"]

    best_key = None
    best_score = None
    for key in table:
        base_key = key[:-8] if key.endswith("-preview") else key
        for prefix in (key, base_key):
            is_exact = (model_id == prefix or stripped == prefix)
            is_pref = (model_id.startswith(prefix + "-") or stripped.startswith(prefix + "-"))
            if is_exact or is_pref:
                score = (len(prefix), 1 if is_exact else 0, 1 if prefix == key else 0)
                if best_score is None or score > best_score:
                    best_score = score
                    best_key = key
    return table.get(best_key) if best_key else None


def _fallback_gemini_thinking_levels(model) -> tuple:
    norm = _normalize_gemini_model_id(model)
    if norm.startswith("gemini-robotics-er-"):
        return ("minimal", "low", "medium", "high")
    version = _gemini_version(norm)
    if not version or version[0] < 3:
        return ()
    if version[0] >= 4:
        if "neon" in norm or "hydrogen" in norm:
            return ("low", "medium", "high", "xhigh")
        return ("low", "medium", "high")
    if "image" in norm and "flash-lite" in norm:
        return ("minimal", "high")
    if "pro" in norm and "flash" not in norm:
        return ("low", "high") if version == (3, 0) else ("low", "medium", "high")
    if version >= (3, 8):
        return ("low", "medium", "high")
    return ("minimal", "low", "medium", "high")


def get_supported_gemini_thinking_levels(model) -> tuple:
    """Return supported thinking_level values for ``model`` from Google's thinking.md table
    (cached and auto-refreshed), falling back to version-aware family rules."""
    norm = _normalize_gemini_model_id(model)
    table, stale, in_cooldown = _get_thinking_levels_table(allow_async_refresh=False)
    levels = _lookup_table_levels(norm, table)
    if levels is None and uses_gemini_thinking_level(norm) and "image" not in norm:
        with _THINKING_DOC_LOCK:
            already_tried = norm in _UNSEEN_GEMINI_MODELS_POLLED
            if (not already_tried) and (not in_cooldown):
                _UNSEEN_GEMINI_MODELS_POLLED.add(norm)
                should_poll_now = True
            else:
                should_poll_now = False
        if should_poll_now:
            _refresh_thinking_table_sync()
            table, stale, in_cooldown = _get_thinking_levels_table(allow_async_refresh=False)
            levels = _lookup_table_levels(norm, table)
    elif stale and not in_cooldown:
        _schedule_thinking_table_refresh()
    if levels is not None:
        return levels
    return _fallback_gemini_thinking_levels(norm)


def gemini_thinking_level(model, level) -> str:
    """The level to send for *model*: queries cached/polled thinking.md capabilities for
    Gemini 3+ & robotics-er (coercing unsupported ``xhigh`` -> ``high``, ``minimal`` -> ``low``),
    while leaving Gemini 1/2 untouched."""
    req = str(level or '').strip().lower()
    if req not in GEMINI_THINKING_LEVELS:
        req = 'high'

    # Do not change Gemini 1/2 models
    if not uses_gemini_thinking_level(model):
        return req

    supported = get_supported_gemini_thinking_levels(model)
    if not supported or req in supported:
        return req

    if req == 'xhigh':
        return 'high' if 'high' in supported else supported[-1]
    if req == 'minimal':
        return 'low' if 'low' in supported else supported[0]
    if req == 'medium':
        return 'high' if 'high' in supported else supported[-1]
    if req == 'low':
        return 'minimal' if 'minimal' in supported else supported[0]
    return supported[-1]


def gemini_ignores_sampling(model) -> bool:
    """Gemini 3.5 and later ignore temperature, top_p and top_k (deprecated 2026-07-21; Gemini 4
    Argon: "If provided, they are ignored"). Gemini 3 and 3.1 still use them."""
    version = _gemini_version(model)
    return bool(version and version >= (3, 5))


#: google-genai 3.0 moved the Gemini Developer API default from v1beta to v1. The -latest
#: aliases, most -preview models, the Live API (Lyria RealTime), caches and batch jobs on
#: preview models exist only on v1beta, so every Developer-API client stays on v1beta (the
#: google-genai 1.x behaviour). Vertex clients (vertexai=True) keep the SDK default (v1beta1).
GEMINI_DEVELOPER_API_VERSION = 'v1beta'


def new_gemini_api_client(api_key, genai_module=None):
    """``genai.Client`` for the Gemini Developer API, pinned to GEMINI_DEVELOPER_API_VERSION.
    Not for Vertex clients. ``genai_module`` defaults to ``google.genai``."""
    if genai_module is None:
        from google import genai as genai_module
    types = getattr(genai_module, 'types', None)
    http_options_cls = getattr(types, 'HttpOptions', None) if types is not None else None
    if http_options_cls is None:
        return genai_module.Client(api_key=api_key)
    return genai_module.Client(api_key=api_key,
                               http_options=http_options_cls(api_version=GEMINI_DEVELOPER_API_VERSION))


#: Other Settings "Long Decode" values (config ``gemini_long_decode``, env GEMINI_LONG_DECODE).
GEMINI_LONG_DECODE_MODES = ('auto', 'off', 'on')
#: One Gemini 4 decode hop ends at this many output tokens; more needs continuation.
GEMINI_LONG_DECODE_HOP_TOKENS = 65536


def uses_gemini_long_decode(model) -> bool:
    """Gemini 4 models (carbon/argon/neon/hydrogen) continue past one hop with a continuation token."""
    version = _gemini_version(model)
    return bool(version and version[0] >= 4)


def gemini_long_decode(model, max_output_tokens, mode=None):
    """``(enabled, reason)``: whether to let google-genai continue a Gemini 4 answer past
    GEMINI_LONG_DECODE_HOP_TOKENS (automatic continuation). ``mode`` defaults to
    GEMINI_LONG_DECODE ('off' when unset or unknown). Auto turns on when the output token
    limit is above one hop. ``reason`` is None when off."""
    import os
    if mode is None:
        mode = os.getenv('GEMINI_LONG_DECODE', 'off')
    mode = str(mode or 'off').strip().lower()
    if mode not in GEMINI_LONG_DECODE_MODES:
        mode = 'off'
    if mode == 'off' or not uses_gemini_long_decode(model):
        return False, None
    if mode == 'on':
        return True, "Long Decode is On"
    try:
        limit = int(max_output_tokens or 0)
    except (TypeError, ValueError):
        limit = 0
    if limit > GEMINI_LONG_DECODE_HOP_TOKENS:
        return True, f"Long Decode is Auto and the output token limit {limit:,} is above {GEMINI_LONG_DECODE_HOP_TOKENS:,}"
    return False, None


_SAMPLING_KEYS = ('temperature', 'top_p', 'top_k', 'topP', 'topK')


def omit_gemini_legacy_parameters(payload, model=None):
    """Remove the thinking budget from a Gemini 3+ payload (they use levels), and for Gemini 3.5+
    (``gemini_ignores_sampling``) the sampling parameters too. Without ``model`` both go."""
    if not isinstance(payload, dict):
        return
    keys = ('thinking_budget', 'thinkingBudget')
    if model is None or gemini_ignores_sampling(model):
        keys += _SAMPLING_KEYS
    for key in keys:
        payload.pop(key, None)
    for key in ('extra_body', 'google', 'generation_config', 'generationConfig', 'parameters', 'thinkingConfig', 'thinking_config'):
        omit_gemini_legacy_parameters(payload.get(key), model)
