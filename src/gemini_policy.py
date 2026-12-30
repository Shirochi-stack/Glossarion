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


def _gemini_version(model):
    """``(major, minor)`` of a numbered Gemini model (``gemini-3-flash`` -> (3, 0)), else None."""
    import re
    match = re.search(r"(?:^|/)gemini-(\d+)(?:\.(\d+))?(?=[-.:@]|$)", str(model or "").lower())
    return (int(match.group(1)), int(match.group(2) or 0)) if match else None


def _gemini_model_id(model) -> str:
    """The bare model id: no provider prefix (``…/``), version tag (``@…``) or ``:suffix``."""
    text = str(model or "").strip().lower().rsplit("/", 1)[-1]
    for sep in ("@", ":"):
        text = text.split(sep, 1)[0]
    return text.strip()


#: First words of Gemini ids that carry no version number but are not a new generation: the 1.0 names, the
#: ``-latest`` aliases (gemini-flash-latest, …), experimental, embedding, Live, Nano and robotics ids.
_GEMINI_UNNUMBERED_OLD_WORDS = frozenset((
    "pro", "flash", "ultra", "nano", "exp", "experimental", "embedding", "live", "robotics", "diffusion"))


def is_unnumbered_gemini(model) -> bool:
    """A Gemini id named by a word instead of a version number (``gemini-helium``), not one of the older
    unnumbered families (:data:`_GEMINI_UNNUMBERED_OLD_WORDS`). These are handled like Gemini 3 and later:
    thinking levels, and no temperature / top_p / top_k."""
    import re
    match = re.fullmatch(r"gemini-([a-z]+)(?:-[a-z0-9.-]*)?", _gemini_model_id(model))
    return bool(match) and match.group(1) not in _GEMINI_UNNUMBERED_OLD_WORDS


def uses_gemini_thinking_level(model) -> bool:
    """Whether a Gemini model takes a thinking level. Only Gemini 2 and 2.5 use a budget: Gemini 3 and all later
    numbered generations and every id without a version number (``gemini-helium``, ``gemini-flash-latest``) use
    levels, and so do the gemini-robotics-er models. Embedding models do not think."""
    import re
    version = _gemini_version(model)
    if version:
        return version[0] >= 3
    name = _gemini_model_id(model)
    if name.startswith("gemini-robotics-er-"):
        return True
    # gemini-live-2.5-flash has its number further on
    return bool(re.match(r"gemini-(?!embedding)[a-z]", name)) and not re.search(r"-[12]\.\d", name)


GEMINI_THINKING_LEVELS = ('minimal', 'low', 'medium', 'high', 'xhigh')

#: The thinking levels each model accepts ("Controlling thinking" table of Google's thinking docs,
#: https://aistudio.google.com/docs/thinking, checked 2026-12-22; the other rows name their page). A model that is
#: neither here nor in the polled copy of that table is sent the user's level unchanged: a new model's levels are
#: never guessed from its name or number.
GEMINI_THINKING_LEVEL_SUPPORT = {
    "gemini-helium": ("minimal", "low", "medium", "high", "xhigh"),
    "gemini-4-carbon": ("low", "medium", "high"),
    "gemini-4-argon": ("low", "medium", "high"),        # docs/whats-new-gemini-4-argon (requests go to carbon)
    "gemini-4-neon": ("low", "medium", "high", "xhigh"),
    "gemini-4-hydrogen": ("low", "medium", "high", "xhigh"),
    "gemini-3.8-flash": ("low", "medium", "high"),
    "gemini-3.7-flash": ("low", "medium", "high"),      # docs/models/gemini-3.7-flash: minimal returns an error
    "gemini-3.6-flash": ("minimal", "low", "medium", "high"),
    "gemini-3.5-flash": ("minimal", "low", "medium", "high"),   # docs/whats-new-gemini-3.5
    "gemini-3.5-flash-lite": ("minimal", "low", "medium", "high"),
    "gemini-3.1-pro-preview": ("low", "medium", "high"),
    "gemini-3.1-flash-lite": ("minimal", "low", "medium", "high"),
    "gemini-3.1-flash-lite-image": ("minimal", "high"),
    "gemini-3.1-flash-image": ("minimal", "high"),      # docs/image-generation
    # no row of its own anywhere: high is the deepest level of every Gemini 3 model (docs/thinking), else as 3 Pro
    "gemini-3-pro-image": ("low", "high"),
    "gemini-3-flash-preview": ("minimal", "low", "medium", "high"),
    "gemini-3-pro-preview": ("low", "high"),
    "gemini-robotics-er-2-preview": ("minimal", "low", "medium", "high"),
}


#: Where the model catalog poll reads the same table (the page is served as Markdown); the first that parses wins.
GEMINI_THINKING_DOC_URLS = (
    "https://aistudio.google.com/docs/thinking.md",
    "https://ai.google.dev/gemini-api/docs/thinking.md.txt",
)
GEMINI_THINKING_CACHE_FILENAME = "gemini_thinking_levels_cache.json"
#: A provider-scoped catalog poll fetches the page again only when the polled table is older than this; a full
#: refresh always fetches it.
GEMINI_THINKING_POLL_TTL_SECONDS = 24 * 3600

_POLLED_THINKING_LEVELS = None      # {model id: levels} from the cache file / the last poll (None = not loaded yet)
_POLLED_THINKING_AT = 0.0
_POLLED_THINKING_PATH = None

#: what a level name looks like in Google's table (a new one is kept as long as it looks like a level)
_LEVEL_NAME_PATTERN = r"[a-z][a-z0-9_]{1,23}"


def _ordered_levels(names) -> tuple:
    """``names`` without duplicates: the known levels in their usual order, then new ones in the order given."""
    seen = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return tuple(level for level in GEMINI_THINKING_LEVELS if level in seen) + tuple(
        name for name in seen if name not in GEMINI_THINKING_LEVELS)


def _level_names(cell) -> tuple:
    """The level names of a "Levels Supported" cell (``low, medium, high``): every listed word that looks like a
    level, known or new. A note in brackets (``high (default)``) and an "and" before the last one do not hide a
    level: a level read as missing would be lowered."""
    import re
    text = re.sub(r"\([^)]*\)", " ", str(cell or "").lower())
    return _ordered_levels(word for word in (part.strip() for part in re.split(r"[,;/]|\band\b|\bor\b", text))
                           if re.fullmatch(_LEVEL_NAME_PATTERN, word))


def all_thinking_levels() -> tuple:
    """Every thinking level Glossarion knows: the built-in five, then any new level the catalog poll found in Google's
    table (the Effort dropdown lists these; a stored level outside them falls back to ``high``)."""
    extra = []
    for _model, levels in sorted(polled_thinking_levels().items()):
        extra.extend(level for level in levels if level not in GEMINI_THINKING_LEVELS and level not in extra)
    return GEMINI_THINKING_LEVELS + tuple(extra)


class ThinkingLevelsPoll:
    """What a thinking-levels poll found: ``models`` read (0 = skipped / nothing parsed) and ``new_levels``
    ({level: [models]}) for level names first seen in this poll."""

    def __init__(self, models=0, new_levels=None):
        self.models = models
        self.new_levels = dict(new_levels or {})

    def __repr__(self):
        return f"ThinkingLevelsPoll(models={self.models}, new_levels={self.new_levels})"


def parse_thinking_levels_doc(text) -> dict:
    """``{model id: levels}`` from the "Controlling thinking" table of Google's thinking docs (Markdown): the table
    whose header has ``Model`` and ``Levels Supported``. ``{}`` when the page has no such table (a changed layout then
    leaves the built-in table in use)."""
    import re
    section = str(text or "")
    match = re.search(r"(?ims)^##\s+Controlling thinking\b(.*?)(?=^##\s|\Z)", section)
    if match:
        section = match.group(1)
    parsed, model_col, levels_col = {}, None, None
    for raw in section.splitlines():
        line = raw.strip()
        if not (line.startswith("|") and line.endswith("|")):
            if model_col is not None and parsed:
                break                            # the table ended
            continue
        cells = [re.sub(r"[`*]", "", cell).strip() for cell in line.strip("|").split("|")]
        lowered = [cell.lower() for cell in cells]
        if model_col is None:
            if "model" in lowered and any("levels supported" in cell for cell in lowered):
                model_col = lowered.index("model")
                levels_col = next(i for i, cell in enumerate(lowered) if "levels supported" in cell)
            continue
        if all(set(cell) <= set("-: ") for cell in cells) or max(model_col, levels_col) >= len(cells):
            continue
        model = re.search(r"(?:gemini|gemma)-[a-z0-9.-]+", lowered[model_col])
        levels = _level_names(lowered[levels_col])
        if model and levels:
            parsed[model.group(0).rstrip(".-")] = levels
    return parsed


def _load_polled_thinking_levels(path):
    """The polled table saved at ``path`` (``({}, 0.0)`` when missing or unreadable)."""
    import json
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        models = {str(name).lower(): _level_names(",".join(str(level) for level in levels))
                  for name, levels in (data.get("models") or {}).items() if isinstance(levels, list)}
        return {name: levels for name, levels in models.items() if levels}, float(data.get("fetched_at") or 0.0)
    except Exception:
        return {}, 0.0


def use_polled_thinking_levels(path):
    """Read the polled table from ``path`` (the model catalog poll's cache folder) once per path."""
    global _POLLED_THINKING_LEVELS, _POLLED_THINKING_AT, _POLLED_THINKING_PATH
    if _POLLED_THINKING_LEVELS is None or path != _POLLED_THINKING_PATH:
        _POLLED_THINKING_LEVELS, _POLLED_THINKING_AT = _load_polled_thinking_levels(path)
        _POLLED_THINKING_PATH = path
    return dict(_POLLED_THINKING_LEVELS)


def polled_thinking_levels() -> dict:
    """The table the last catalog poll found (``{}`` before any poll or when it found none)."""
    if _POLLED_THINKING_LEVELS is None:
        try:
            from model_options import gemini_thinking_cache_path
            use_polled_thinking_levels(gemini_thinking_cache_path())
        except Exception:
            return {}
    return dict(_POLLED_THINKING_LEVELS or {})


def poll_gemini_thinking_levels(path, *, timeout=6.0, force=False, fetch=None) -> ThinkingLevelsPoll:
    """Fetch Google's thinking docs, parse the levels table and save it at ``path``; the model catalog poll calls this
    (never a request). Skipped while the saved table is younger than ``GEMINI_THINKING_POLL_TTL_SECONDS`` unless
    ``force``. Returns a :class:`ThinkingLevelsPoll`: how many models it read (0 when skipped or nothing parsed; the
    saved / built-in table stays) and the level names this poll saw for the first time.
    ``fetch(url, timeout)`` returns the page text (tests)."""
    import json
    import os
    import tempfile
    import time
    global _POLLED_THINKING_LEVELS, _POLLED_THINKING_AT, _POLLED_THINKING_PATH
    use_polled_thinking_levels(path)
    if not force and _POLLED_THINKING_LEVELS and time.time() - _POLLED_THINKING_AT < GEMINI_THINKING_POLL_TTL_SECONDS:
        return ThinkingLevelsPoll()
    known_before = set(all_thinking_levels())
    if fetch is None:
        def fetch(url, seconds):
            import requests
            response = requests.get(url, timeout=seconds, headers={"Accept": "text/markdown, text/plain, */*"})
            response.raise_for_status()
            return response.text
    for url in GEMINI_THINKING_DOC_URLS:
        try:
            parsed = parse_thinking_levels_doc(fetch(url, timeout))
        except Exception:
            continue
        if not parsed:
            continue
        now = time.time()
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".thinking-", suffix=".tmp", dir=os.path.dirname(path) or ".")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"fetched_at": now, "source": url,
                           "models": {name: list(levels) for name, levels in sorted(parsed.items())}}, handle, indent=2)
            os.replace(tmp, path)
        except Exception:
            pass                                 # this session still uses what it read
        _POLLED_THINKING_LEVELS, _POLLED_THINKING_AT, _POLLED_THINKING_PATH = parsed, now, path
        new_levels = {}
        for name, levels in sorted(parsed.items()):
            for level in levels:
                if level not in known_before:
                    new_levels.setdefault(level, []).append(name)
        return ThinkingLevelsPoll(len(parsed), new_levels)
    return ThinkingLevelsPoll()


def new_thinking_levels_message(new_levels) -> str:
    """The log line for level names a poll found for the first time ('' when there are none), e.g.
    ``🧠 New Gemini thinking level found and added: ultra (gemini-5-krypton)``."""
    if not new_levels:
        return ""
    parts = []
    for level, models in new_levels.items():
        shown = ", ".join(models[:3]) + (f", +{len(models) - 3} more" if len(models) > 3 else "")
        parts.append(f"{level} ({shown})")
    noun = "level" if len(new_levels) == 1 else "levels"
    return f"🧠 New Gemini thinking {noun} found and added: " + "; ".join(parts)


#: What an id may add to a listed one and still be that model: a release tag or date, or the thinking / effort suffix
#: some routes put on the name. Any other word (``-lite``, ``-image``, ``-ultra`` ...) is another model.
_SAME_MODEL_SUFFIX = (r"(?:-(?:latest|preview|exp|experimental|customtools|agent|thinking|disabled|minimal|extra|low|"
                      r"medium|high|\d{2}-\d{2,4}|\d{3,8}))+")


def gemini_supported_thinking_levels(model) -> tuple:
    """The thinking levels *model* accepts: the table the model catalog poll read from Google's docs, over the
    built-in copy of it (exact id, then without ``-latest`` / with ``-preview``, then the longest listed id it is a
    release of, e.g. ``gemini-3-pro-preview-11-2025``). For a model in neither nothing is known, so every level
    (:func:`all_thinking_levels`): the user's choice is offered and sent as it is. ``()`` for models that do not use
    levels."""
    import re
    name = _gemini_model_id(model)
    if not uses_gemini_thinking_level(name):
        return ()
    table = {**GEMINI_THINKING_LEVEL_SUPPORT, **polled_thinking_levels()}
    stripped = name[:-len("-latest")] if name.endswith("-latest") else name
    for key in (name, stripped, stripped + "-preview"):
        if key in table:
            return table[key]
    releases = [key for key in table for base in {key, key[:-len("-preview")] if key.endswith("-preview") else key}
                if stripped.startswith(base) and re.fullmatch(_SAME_MODEL_SUFFIX, stripped[len(base):])]
    if releases:
        return table[max(releases, key=len)]
    return all_thinking_levels()


def gemini_thinking_level(model, level) -> str:
    """The level to send for *model*: unknown values become ``high``; a level Google's table says the model does not
    accept (:func:`gemini_supported_thinking_levels`) becomes the nearest one it does: ``xhigh`` and ``medium`` become
    ``high``, ``minimal`` ``low`` and ``low`` ``minimal`` where those exist, else the closest end. A model the table
    does not have, and one that does not use levels, gets the value unchanged. A level the catalog poll found in
    Google's table (beyond the built-in five) is valid too; a model that does not list it gets its highest level."""
    level = str(level or '').strip().lower()
    if level not in all_thinking_levels():
        level = 'high'
    supported = gemini_supported_thinking_levels(model)
    if not supported or level in supported:
        return level
    if level in ('xhigh', 'medium'):
        return 'high' if 'high' in supported else supported[-1]
    if level == 'minimal':
        return 'low' if 'low' in supported else supported[0]
    if level == 'low':
        return 'minimal' if 'minimal' in supported else supported[0]
    return supported[-1]


def gemini_thinking_is_off(model) -> bool:
    """Whether the Gemini thinking settings turn thinking off for *model*: the toggle, or a thinking budget of 0. A
    model that uses levels (Gemini 3 and later) does not read the budget, so a 0 there changes nothing for it."""
    import os
    if os.getenv("ENABLE_GEMINI_THINKING", "1") == "0":
        return True
    return not uses_gemini_thinking_level(model) and os.getenv("THINKING_BUDGET", "-1").strip() == "0"


def configured_gemini_thinking_level() -> str:
    """The Gemini thinking level as set (GEMINI_THINKING_LEVEL), before a model's own levels are applied; ``off`` when
    the toggle turns thinking off (a caller that turns it off by asking for ``minimal`` set ``minimal``)."""
    import os
    level = (os.getenv("GEMINI_THINKING_LEVEL", "") or "high").strip().lower()
    return "off" if os.getenv("ENABLE_GEMINI_THINKING", "1") == "0" and level != "minimal" else level


def gemini_request_thinking(model) -> tuple:
    """``(level, budget)`` a request to *model* sends for the Gemini thinking settings, on every route with native
    requests (Gemini API, Vertex AI, AuthGem). A model that uses levels gets the level, the others the budget (-1 =
    dynamic). A model that cannot turn thinking off gets the least instead: ``minimal`` for Flash and ``low`` for the
    others, as far as the model takes them (:func:`gemini_thinking_level`), and a budget of 128 for Gemini 2.5 Pro."""
    import os
    name = str(model or "").lower()
    level = configured_gemini_thinking_level()
    try:
        budget = 0 if gemini_thinking_is_off(name) else int(os.getenv("THINKING_BUDGET", "-1"))
    except ValueError:
        budget = -1
    if uses_gemini_thinking_level(name):
        if level == "off":
            level = "minimal" if "flash" in name else "low"
        return gemini_thinking_level(name, level), -1
    if budget == 0 and "gemini-2.5-pro" in name:
        budget = 128
    return level, budget


def supports_native_system_instruction(model, *, image_output=False) -> bool:
    """True when a request to *model* can carry the system prompt as a native ``system_instruction``. Gemma before 4
    rejects it, and so do image-generation models and image-output requests (developer instructions are not enabled
    there); those keep the system prompt as text in the first user turn, as before."""
    import re
    name = _gemini_model_id(model)
    if image_output or "image" in name:
        return False
    gemma = re.match(r"gemma-(\d+)", name)
    return not (gemma and int(gemma.group(1)) < 4)


def _message_text(content) -> str:
    if isinstance(content, list):
        return "\n".join(str(part.get("text") or "") if isinstance(part, dict) else str(part)
                         for part in content if (part.get("text") if isinstance(part, dict) else part))
    return "" if content is None else str(content)


def split_system_messages(messages):
    """``(system_text, other_messages)``: the text of every ``system`` / ``developer`` message, joined by a blank
    line, and the messages without them. ``('', messages)`` when there is no system text or nothing else would be
    left to send."""
    system_texts, rest = [], []
    for msg in messages or []:
        if msg.get('role') in ('system', 'developer'):
            text = _message_text(msg.get('content'))
            if text.strip():
                system_texts.append(text)
        else:
            rest.append(msg)
    if not system_texts or not rest:
        return '', list(messages or [])
    return "\n\n".join(system_texts), rest


def gemini_ignores_sampling(model) -> bool:
    """Gemini 3.5 and later ignore temperature, top_p and top_k (deprecated 2026-07-21; Gemini 4
    Argon: "If provided, they are ignored"), and so do Gemini ids named by a word (``gemini-helium``).
    Gemini 3 and 3.1 still use them."""
    version = _gemini_version(model)
    return bool(version and version >= (3, 5)) or is_unnumbered_gemini(model)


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
        client = genai_module.Client(api_key=api_key)
    else:
        client = genai_module.Client(api_key=api_key,
                                     http_options=http_options_cls(api_version=GEMINI_DEVELOPER_API_VERSION))
    try:
        client._glossarion_api_key = api_key      # gemini_client_has_key
    except Exception:
        pass
    return client


def gemini_client_has_key(client, api_key) -> bool:
    """Whether ``client`` sends with ``api_key``. A client :func:`new_gemini_api_client` did not make has no key
    noted on it and counts as the right one."""
    return getattr(client, '_glossarion_api_key', api_key) == api_key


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
    GEMINI_LONG_DECODE ('auto' when unset or unknown). Auto turns on when the output token
    limit is above one hop. ``reason`` is None when off."""
    import os
    if mode is None:
        mode = os.getenv('GEMINI_LONG_DECODE', 'auto')
    mode = str(mode or 'auto').strip().lower()
    if mode not in GEMINI_LONG_DECODE_MODES:
        mode = 'auto'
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
