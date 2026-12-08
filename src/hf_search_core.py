"""Hugging Face GGUF models, GUI-free and shared by the desktop and the mobile app (the mobile
``services/local_llm/hf`` module *is* this module): search the public model list, parse what the user typed,
list a repo's GGUF files, pick one, and build the pinned download URL. No sign-in, no tokens.

Search (``search_models``): ``GET {HF_ENDPOINT}/api/models`` with ``filter=gguf``, a sort (``SORTS``:
downloads, likes, trending, recently updated) and a page size; the next page is the ``Link: rel="next"``
URL Hugging Face sends (followed only on ``HF_ENDPOINT``). Results are ``HfModel`` rows. ``cancel`` (a
``threading.Event``) stops between requests. ``quant_label`` reads a file's quant (``Q4_K_M``, ``IQ4_XS``,
``UD-Q4_K_XL``, ``BF16`` ...), ``size_range`` / ``size_text`` describe a listing's sizes, ``fit_hint``
says whether a file fits a machine's memory (RAM / GPU memory measured by the caller) and ``ollama_ref``
is the ``hf.co/<user>/<repo>:<quant>`` name Ollama pulls.

Accepted (``parse_ref``):

* ``user/repo``, ``user/repo:Q4_K_M``, ``hf.co/user/repo[:quant]`` (the Ollama-style form);
* ``user/repo/path/file.gguf``;
* ``https://huggingface.co/user/repo``, ``…/tree/<rev>``, ``…/blob/<rev>/<file>.gguf``,
  ``…/resolve/<rev>/<file>.gguf``.

``list_repo`` lists a repository's runnable GGUF files (not the ``mtp-*`` assistant heads Gemma 4 repos carry
beside the models, nor block drafters, ``imatrix`` files or the retired ``Q4_0_4_4`` / ``_4_8`` / ``_8_8``
layouts) and, apart, its vision projectors (every ``*mmproj*.gguf``:
``is_projector_name``; a projector is never offered or picked as the model); ``pick_projector`` chooses the
one downloaded with a model (F16 first).

The API base is ``HF_ENDPOINT`` (env ``HF_ENDPOINT``, default ``https://huggingface.co``) so tests and
mirrors can point it elsewhere. Downloads always use the resolved commit, so a resumed transfer fetches
the same bytes.
"""

from __future__ import annotations

import dataclasses
import os
import re
from typing import Any, Callable, Iterable, Optional, Sequence
from urllib.parse import quote, unquote, urlencode, urlsplit

__all__ = [
    "HF_ENDPOINT", "HfCancelled", "HfError", "HfFile", "HfModel", "HfRef", "PROJECTOR_ORDER", "QUANT_ORDER", "RepoFiles", "SORTS",
    "SearchPage", "fit_hint", "is_projector_name", "list_files", "list_repo", "ollama_ref", "parse_ref", "pick_file",
    "pick_projector", "quant_label", "repo_url", "resolve_url", "search_models", "search_url",
    "MODEL_TYPES", "DEFAULT_TYPES", "POOL_TYPES", "model_type_tag", "ollama_cannot_run", "search_more",
    "search_types", "types_for_pool",
    "size_range", "size_text",
]

HF_ENDPOINT = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
TIMEOUT = 30.0
#: Auto-pick order when the reference names no quant (Q4_K_M: the usual phone trade-off).
QUANT_ORDER = ("Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_XS", "Q5_K_M", "Q8_0")

_PART = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}"
_REPO_RE = re.compile(rf"^{_PART}/{_PART}$")
_QUANT_RE = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")
_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co")
USAGE = "Enter a Hugging Face GGUF repo (user/repo, user/repo:Q4_K_M) or a huggingface.co link"


class HfError(ValueError):
    """A reference that cannot be used, or a Hugging Face answer that says why not (the message is
    what the screen shows)."""


class HfCancelled(HfError):
    """The caller's ``cancel`` event was set (a newer search, a closed window)."""


@dataclasses.dataclass(frozen=True)
class HfRef:
    repo: str
    file: Optional[str] = None
    revision: str = "main"
    quant: Optional[str] = None

    @property
    def owner(self) -> str:
        return self.repo.split("/", 1)[0]

    def text(self) -> str:
        """The canonical short form (what a preset stores in ``repo``)."""
        if self.file:
            return f"{self.repo}/{self.file}"
        return f"{self.repo}:{self.quant}" if self.quant else self.repo


@dataclasses.dataclass(frozen=True)
class HfFile:
    path: str
    size: int
    sha256: Optional[str] = None
    split: bool = False
    #: a split GGUF's first shard: all its shards together (``size`` is the first shard's own, which can be a
    #: few MB of header); 0 otherwise
    split_size: int = 0
    #: a split GGUF's first shard: every shard (this one first) as an ``HfFile``, in order; () otherwise
    shards: tuple = ()

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @property
    def model_size(self) -> int:
        """The model's whole size: every shard of a split GGUF, else the file's own size."""
        return self.split_size or self.size


def _check_repo(repo: str) -> str:
    if not _REPO_RE.match(repo) or ".." in repo:
        raise HfError(f"“{repo}” is not a Hugging Face repo id (user/repo). {USAGE}.")
    return repo


def _check_file(path: str) -> str:
    path = path.strip().strip("/")
    if not path or path.startswith(("/", "\\")) or "\\" in path or any(p in ("", ".", "..") for p in path.split("/")):
        raise HfError("That file path is not allowed")
    if not path.lower().endswith(".gguf"):
        raise HfError("Only .gguf files can run on this device")
    return path


def _split_quant(text: str) -> tuple:
    repo, sep, quant = text.partition(":")
    if not sep:
        return text, None
    quant = quant.strip()
    if not quant or not _QUANT_RE.match(quant):
        raise HfError(f"“{quant}” is not a quant name (for example Q4_K_M)")
    return repo, quant


def parse_ref(text: Any) -> HfRef:
    """``HfRef`` for what the user typed; ``HfError`` (with a precise message) for anything else."""
    raw = str(text or "").strip()
    if not raw:
        raise HfError(USAGE)
    if re.match(r"^[a-z][a-z0-9+.-]*://", raw, re.IGNORECASE):
        parts = urlsplit(raw)
        if parts.scheme.lower() not in ("http", "https") or (parts.hostname or "").lower() not in _HOSTS:
            raise HfError("Only huggingface.co links are supported")
        segments = [unquote(s) for s in parts.path.split("/") if s]
        if segments and segments[0] in ("models", "api"):
            raise HfError(USAGE)
        if len(segments) < 2:
            raise HfError(USAGE)
        repo = _check_repo(f"{segments[0]}/{segments[1]}")
        rest = segments[2:]
        if not rest:
            return HfRef(repo)
        kind = rest[0]
        if kind == "tree" and len(rest) >= 2:
            return HfRef(repo, revision=_check_revision(rest[1]))
        if kind in ("blob", "resolve") and len(rest) >= 3:
            return HfRef(repo, file=_check_file("/".join(rest[2:])), revision=_check_revision(rest[1]))
        raise HfError(USAGE)
    lowered = raw.lower()
    for prefix in ("hf.co/", "huggingface.co/"):
        if lowered.startswith(prefix):
            raw = raw[len(prefix):]
            break
    if raw.count("/") >= 2:  # user/repo/path/file.gguf
        owner, name, path = raw.split("/", 2)
        return HfRef(_check_repo(f"{owner}/{name}"), file=_check_file(path))
    repo, quant = _split_quant(raw)
    return HfRef(_check_repo(repo), quant=quant)


def _check_revision(rev: str) -> str:
    if not re.match(r"^[A-Za-z0-9._-]{1,96}$", rev) or ".." in rev:
        raise HfError(f"“{rev}” is not a branch or commit")
    return rev


# ---- the API ---------------------------------------------------------------------------------------


def repo_url(repo: str) -> str:
    return f"{HF_ENDPOINT}/{repo}"


def resolve_url(repo: str, revision: str, file: str) -> str:
    return f"{HF_ENDPOINT}/{repo}/resolve/{quote(revision, safe='')}/{quote(file, safe='/')}"


def _http_error(status: int, repo: str) -> HfError:
    if not repo and status in (400, 401, 403, 404):  # the model search, not one repository
        return HfError(f"Hugging Face refused the model search (HTTP {status})")
    if status in (401, 403):
        return HfError(f"Hugging Face did not give access to {repo}: it does not exist, or it is gated or "
                       "private (Glossarion cannot sign in to Hugging Face)")
    if status == 404:
        return HfError(f"{repo} was not found on Hugging Face")
    if status == 429:
        return HfError("Hugging Face is rate limiting this device; try again in a minute")
    return HfError(f"Hugging Face answered HTTP {status}")


def _get_json(session: Any, url: str, repo: str, cancel: Any = None) -> tuple:
    import requests

    if cancel is not None and cancel.is_set():
        raise HfCancelled("Cancelled")
    try:
        response = (session or requests).get(url, timeout=TIMEOUT, headers={"Accept": "application/json"})
    except requests.RequestException as exc:
        raise HfError(f"Could not reach Hugging Face ({type(exc).__name__})") from exc
    if response.status_code != 200:
        raise _http_error(response.status_code, repo)
    try:
        return response.json(), response
    except ValueError as exc:
        raise HfError("Hugging Face sent an unreadable answer") from exc


def is_projector_name(path: Any) -> bool:
    """A vision projector's GGUF file name: "mmproj" anywhere in it, any case (``mmproj-F16.gguf``, and
    ``Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf``, which named its model first). Never a model to load: llama.cpp
    refuses it ("Failed to load model from file")."""
    name = str(path or "").rsplit("/", 1)[-1].lower()
    return name.endswith(".gguf") and "mmproj" in name


def _is_projector(path: str) -> bool:
    """A vision projector (``is_projector_name``, unsplit): the image encoder of a multimodal model."""
    return is_projector_name(path) and not _SPLIT_RE.search(path.rsplit("/", 1)[-1])


#: speculative-decoding drafters that cannot answer on their own: Gemma 4's ``mtp-*`` heads and block
#: drafters (``…-DFlash2-Q8_0.gguf``, ``…-drafter.gguf``)
_DRAFTER_RE = re.compile(r"(?:^mtp-|(?:^|[-_.])(?:dflash\d*|drafter)(?=[-_.]))", re.IGNORECASE)
#: a model file with a draft head built in (``…-PQ2_0-MTP-Q8_0.gguf``): runnable, but its trailing quant is
#: the head's, so the automatic pick never takes it for that quant
_HEAD_RE = re.compile(r"(?:^|[-_.])mtp(?=[-_.])", re.IGNORECASE)


#: the ARM repacked Q4_0 layouts (``…-Q4_0_4_4.gguf``, ``_4_8``, ``_8_8``) older repositories still carry: llama.cpp
#: dropped those tensor types (it repacks Q4_0 itself at load), so such a file no longer loads
_REPACKED_Q4_0_RE = re.compile(r"(?:^|[-_.])q4_0_[48]_[48](?=\.gguf$)", re.IGNORECASE)


def _is_candidate(path: str) -> bool:
    """A runnable model file: not a projector, a drafter, an importance matrix (``imatrix.gguf``,
    ``….imatrix.gguf``: quantization data, not a model) or a repacked Q4_0 layout llama.cpp no longer loads."""
    name = path.rsplit("/", 1)[-1].lower()
    if not name.endswith(".gguf"):
        return False
    return not (is_projector_name(name) or _DRAFTER_RE.search(name) or "imatrix" in name
                or _REPACKED_Q4_0_RE.search(name))


@dataclasses.dataclass(frozen=True)
class RepoFiles:
    """One listing of a repository at a commit: runnable GGUF files and vision projectors."""
    commit: str
    files: tuple
    projectors: tuple


def list_repo(ref: HfRef, *, session: Any = None, cancel: Any = None) -> RepoFiles:
    """The repo's runnable GGUF files at ``ref.revision`` (imatrix files and split shards after the first
    are left out; a first shard has ``split=True``) and, apart, its vision projectors (``mmproj-*``).
    ``cancel`` (a ``threading.Event``) raises ``HfCancelled`` before the next request."""
    info, _response = _get_json(session, f"{HF_ENDPOINT}/api/models/{ref.repo}/revision/{quote(ref.revision, safe='')}",
                                ref.repo, cancel)
    commit = str((info or {}).get("sha") or ref.revision)
    url: Optional[str] = f"{HF_ENDPOINT}/api/models/{ref.repo}/tree/{quote(commit, safe='')}?recursive=1"
    files: list = []
    projectors: list = []
    shard_sizes: dict = {}  # a split GGUF's name without its shard number -> its shards' sizes together
    shard_files: dict = {}  # the same name -> {shard number: HfFile}
    pages = 0
    while url and pages < 20:
        pages += 1
        entries, response = _get_json(session, url, ref.repo, cancel)
        for entry in entries if isinstance(entries, list) else ():
            if not isinstance(entry, dict) or entry.get("type", "file") != "file":
                continue
            path = str(entry.get("path") or "")
            projector = _is_projector(path)
            if not projector and not _is_candidate(path):
                continue
            split = _SPLIT_RE.search(path)
            lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else {}
            size = int(lfs.get("size") or entry.get("size") or 0)
            sha = str(lfs.get("oid") or "").lower() or None
            item = HfFile(path, size, sha if sha and re.fullmatch(r"[0-9a-f]{64}", sha) else None, bool(split))
            if split:
                group = (path[:split.start()] + split.group(2)).lower()
                shard_sizes[group] = shard_sizes.get(group, 0) + size
                shard_files.setdefault(group, {})[int(split.group(1))] = item
                if split.group(1) != "00001":
                    continue
            (projectors if projector else files).append(item)
        url = _next_link(getattr(response, "headers", {}) or {})
    files = [_with_split_size(f, shard_sizes, shard_files) for f in files]
    files.sort(key=lambda f: f.path.lower())
    projectors.sort(key=lambda f: f.path.lower())
    return RepoFiles(commit, tuple(files), tuple(projectors))


def _with_split_size(file: HfFile, shard_sizes: dict, shard_files: Optional[dict] = None) -> HfFile:
    split = _SPLIT_RE.search(file.path) if file.split else None
    if split is None:
        return file
    group = (file.path[:split.start()] + split.group(2)).lower()
    found = (shard_files or {}).get(group, {})
    count = int(split.group(2))
    # every shard listed: (first, second, ...); a listing with a gap leaves ``shards`` empty
    shards = tuple(found[n] for n in range(1, count + 1)) if all(n in found for n in range(1, count + 1)) else ()
    return dataclasses.replace(file, split_size=shard_sizes.get(group, 0), shards=shards)


def list_files(ref: HfRef, *, session: Any = None) -> tuple:
    """``(commit, [HfFile])``: the repo's runnable GGUF files (``list_repo`` without the projectors)."""
    listing = list_repo(ref, session=session)
    return listing.commit, list(listing.files)


#: Projector precision order: F16 (what llama.cpp's own conversions ship; the CPU build runs it),
#: then BF16, Q8_0 (smaller, slightly worse), F32 (twice the size).
PROJECTOR_ORDER = ("F16", "BF16", "Q8_0", "F32")


def pick_projector(projectors: Iterable[HfFile], file: Optional[str] = None) -> Optional[HfFile]:
    """The vision projector to download with a model: ``file`` when the preset names one (None when the
    repository does not have it), else the first of ``PROJECTOR_ORDER``, else the smallest; None when
    the repository has none (a text-only model)."""
    projectors = [p for p in projectors if not p.split]
    if file:
        wanted = file.strip("/").lower()
        return next((p for p in projectors if p.path.lower() == wanted or p.name.lower() == wanted), None)
    for name in PROJECTOR_ORDER:
        found = _matches(projectors, name)
        if found:
            return found[0]
    return min(projectors, key=lambda p: (p.size or 0, p.path)) if projectors else None


def _next_link(headers: Any, path: str = "/api/models/") -> Optional[str]:
    """The ``Link: rel="next"`` page of an answer when it is on ``HF_ENDPOINT`` under ``path`` (a repo's
    file tree by default, ``/api/models?`` for the model search), else None."""
    link = str(headers.get("Link") or headers.get("link") or "")
    match = re.search(r'<([^>]+)>;\s*rel="next"', link)
    if not match:
        return None
    url = match.group(1)
    # follow only Hugging Face's own API pages (never a host a header names)
    return url if url.startswith(f"{HF_ENDPOINT}{path}") else None


def _quant_re(quant: str) -> re.Pattern:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(quant)}(?![A-Za-z0-9])", re.IGNORECASE)


def _matches(files: Sequence[HfFile], quant: str) -> list:
    pattern = _quant_re(quant)
    return sorted((f for f in files if pattern.search(f.name)), key=lambda f: (len(f.name), f.name))


def pick_file(files: Iterable[HfFile], quant: Optional[str] = None, file: Optional[str] = None) -> Optional[HfFile]:
    """The file to download: ``file`` exactly, else the named ``quant``, else ``QUANT_ORDER``; None when
    the user should choose (several files, none of the usual quants). ``HfError`` when the named file /
    quant is not there or the choice is a split GGUF."""
    files = [f for f in files if not is_projector_name(f.path)]  # never a projector, whoever listed it
    chosen: Optional[HfFile] = None
    if file and is_projector_name(file):
        raise HfError(f"{file.rsplit('/', 1)[-1]} is a vision projector (image support), not a model: "
                      "choose one of the repository's model files")
    if file:
        wanted = file.strip("/").lower()
        chosen = next((f for f in files if f.path.lower() == wanted), None)
        if chosen is None:
            raise HfError(f"{file} is not in this repository (or is not a runnable GGUF file)")
    elif quant:
        found = _matches(files, quant)
        if not found:
            raise HfError(f"No {quant} file in this repository")
        chosen = found[0]
    else:
        if not files:
            raise HfError("This repository has no GGUF model files")
        if len(files) == 1:
            chosen = files[0]
        else:
            # unusual quants (ternary TQ1_0, PQ2_0, no tag) match none of these: the user chooses
            plain = [f for f in files if not _HEAD_RE.search(f.name)]
            for name in QUANT_ORDER:
                found = _matches(plain, name)
                if found:
                    chosen = found[0]
                    break
    if chosen is not None and chosen.split:
        raise HfError("Split GGUF files are not supported yet")
    return chosen


# ---- search ----------------------------------------------------------------------------------------

#: (key, label, API sort field): the orders the search screens offer, most useful first.
SORTS = (
    ("downloads", "Most downloads", "downloads"),
    ("trending", "Trending", "trendingScore"),
    ("likes", "Most likes", "likes"),
    ("updated", "Recently updated", "lastModified"),
)
#: (key, label, Hugging Face ``pipeline_tag``): the model types the search screens filter by (several may be
#: checked; none checked searches every type)
MODEL_TYPES = (
    ("text", "Text", "text-generation"),
    ("vision", "Vision", "image-text-to-text"),
    ("voice", "Voice", "text-to-speech"),
    ("image", "Image", "text-to-image"),
)
#: pipeline tags whose Hugging Face GGUFs Ollama cannot pull and run (as of Ollama 0.40, December 2026): its
#: text-to-speech is its own Phonon voice on Apple Silicon only, and its experimental image generation was removed
_OLLAMA_VOICE = ("Ollama cannot run Hugging Face voice models: its text-to-speech is only its own Phonon voice, "
                 "on Apple Silicon Macs")
_OLLAMA_IMAGE = "Ollama cannot run image generation models now: its experimental image support was removed"
_NOT_FOR_OLLAMA = {
    "text-to-speech": _OLLAMA_VOICE, "text-to-audio": _OLLAMA_VOICE,
    "automatic-speech-recognition": _OLLAMA_VOICE, "audio-to-audio": _OLLAMA_VOICE,
    "text-to-image": _OLLAMA_IMAGE, "image-to-image": _OLLAMA_IMAGE,
}


#: the types a search opened from the main window (and most key pools) starts with: what Ollama can run
DEFAULT_TYPES = ("text", "vision")
#: key pools whose models are of another type (``key_pool_service`` pool ids)
POOL_TYPES = {"qa_scan": ("vision",), "inpainter": ("image",), "tts": ("voice",)}


def types_for_pool(pool: Any = None) -> tuple:
    """The types the search starts with when opened from key pool ``pool`` (None: the main window)."""
    return POOL_TYPES.get(str(pool or ""), DEFAULT_TYPES)


def model_type_tag(kind: str) -> str:
    """The ``pipeline_tag`` of a ``MODEL_TYPES`` key ("" for "all" or an unknown key)."""
    return next((tag for key, _label, tag in MODEL_TYPES if key == kind), "")


def ollama_cannot_run(pipeline_tag: str) -> str:
    """Why Ollama cannot run a model of this ``pipeline_tag`` ("" when it can: text and vision models)."""
    return _NOT_FOR_OLLAMA.get(str(pipeline_tag or "").strip().lower(), "")


#: pipeline tags whose GGUFs run on KoboldCpp instead (the ``koboldpull/`` route): voice and image generation
KOBOLDCPP_TAGS = ("text-to-speech", "text-to-audio", "text-to-image", "image-to-image")


def koboldcpp_runs(pipeline_tag: str) -> bool:
    """True for the voice / image models "Use with KoboldCpp" sets up (``koboldpull/hf.co/<repo>/<file>``)."""
    return str(pipeline_tag or "").strip().lower() in KOBOLDCPP_TAGS


#: what one result row asks Hugging Face for (``expand[]``; anything else is left out of the answer)
_EXPAND = ("author", "downloads", "likes", "lastModified", "createdAt", "gated", "private", "pipeline_tag",
           "tags", "trendingScore")
SEARCH_LIMIT = 20
_MAX_LIMIT = 100


@dataclasses.dataclass(frozen=True)
class HfModel:
    """One search result (a model repository)."""
    repo: str
    author: str = ""
    downloads: int = 0
    likes: int = 0
    last_modified: str = ""
    created_at: str = ""
    tags: tuple = ()
    gated: bool = False
    private: bool = False
    pipeline_tag: str = ""
    trending: float = 0.0

    @property
    def name(self) -> str:
        return self.repo.split("/", 1)[-1]

    @property
    def updated(self) -> str:
        """The last change as a date (``2026-11-30``), or "" when Hugging Face did not say."""
        return (self.last_modified or self.created_at or "")[:10]


@dataclasses.dataclass(frozen=True)
class SearchPage:
    """One page of results; ``next_url`` fetches the page after it (None on the last page). A search over
    several types has one next page per type: ``next_urls`` (``search_more``)."""
    results: tuple
    next_url: Optional[str] = None
    next_urls: tuple = ()


def count_int(value: Any) -> int:
    """A count or byte size from an API answer or a caller as an int (0 when missing, negative or unreadable)."""
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


_int = count_int


def _model_from_json(entry: Any) -> Optional[HfModel]:
    if not isinstance(entry, dict):
        return None
    repo = str(entry.get("id") or entry.get("modelId") or "").strip()
    if not _REPO_RE.match(repo) or ".." in repo:
        return None
    try:
        trending = float(entry.get("trendingScore") or 0)
    except (TypeError, ValueError):
        trending = 0.0
    tags = entry.get("tags")
    return HfModel(
        repo=repo,
        author=str(entry.get("author") or repo.split("/", 1)[0]),
        downloads=_int(entry.get("downloads")),
        likes=_int(entry.get("likes")),
        last_modified=str(entry.get("lastModified") or ""),
        created_at=str(entry.get("createdAt") or ""),
        tags=tuple(str(t) for t in tags) if isinstance(tags, list) else (),
        # "auto" / "manual" when gated, False otherwise
        gated=bool(entry.get("gated")) and str(entry.get("gated")).lower() != "false",
        private=bool(entry.get("private")),
        pipeline_tag=str(entry.get("pipeline_tag") or ""),
        trending=trending,
    )


def search_url(query: str = "", sort: str = "downloads", limit: int = SEARCH_LIMIT, kind: str = "all") -> str:
    """The first-page URL of a GGUF model search (``sort``: a ``SORTS`` key or API field; ``kind``: a
    ``MODEL_TYPES`` key)."""
    field = next((api for key, _label, api in SORTS if sort in (key, api)), "downloads")
    params = [("filter", "gguf"), ("sort", field), ("direction", "-1"),
              ("limit", str(max(1, min(int(limit or SEARCH_LIMIT), _MAX_LIMIT))))]
    tag = model_type_tag(kind)
    if tag:
        params.append(("pipeline_tag", tag))
    text = " ".join(str(query or "").split())[:200]
    if text:
        params.insert(0, ("search", text))
    params.extend(("expand[]", name) for name in _EXPAND)
    return f"{HF_ENDPOINT}/api/models?{urlencode(params)}"


def search_models(query: str = "", *, sort: str = "downloads", limit: int = SEARCH_LIMIT,
                  next_url: Optional[str] = None, session: Any = None, cancel: Any = None,
                  kind: str = "all") -> SearchPage:
    """One page of public GGUF repositories matching ``query`` (all of them when empty), in ``sort`` order;
    ``next_url`` (a previous page's) fetches the page after it. ``HfError`` says why not (offline, rate
    limited, refused); ``HfCancelled`` when ``cancel`` is set first."""
    if next_url is not None and not str(next_url).startswith(f"{HF_ENDPOINT}/api/models?"):
        raise HfError("That is not a Hugging Face search page")
    url = next_url or search_url(query, sort, limit, kind)
    entries, response = _get_json(session, url, "", cancel)
    if not isinstance(entries, list):
        raise HfError("Hugging Face sent an unreadable answer")
    results = tuple(m for m in (_model_from_json(e) for e in entries) if m is not None)
    return SearchPage(results, _next_link(getattr(response, "headers", {}) or {}, "/api/models?"))


#: how merged results of several types are ordered (``SORTS`` key -> ``HfModel`` attribute, largest first)
_MERGE_ORDER = {"downloads": "downloads", "likes": "likes", "updated": "last_modified", "trending": "trending"}


def _merge(pages, sort: str) -> SearchPage:
    seen, results = set(), []
    for page in pages:
        for model in page.results:
            if model.repo not in seen:
                seen.add(model.repo)
                results.append(model)
    attribute = _MERGE_ORDER.get(sort, "downloads")
    results.sort(key=lambda m: getattr(m, attribute) or 0 if attribute != "last_modified"
                 else (m.last_modified or m.created_at or ""), reverse=True)
    urls = tuple(page.next_url for page in pages if page.next_url)
    return SearchPage(tuple(results), urls[0] if urls else None, urls)


def search_types(query: str = "", *, kinds: Any = (), sort: str = "downloads", limit: int = SEARCH_LIMIT,
                 session: Any = None, cancel: Any = None) -> SearchPage:
    """``search_models`` over several ``MODEL_TYPES`` at once. Hugging Face filters by one task per request,
    so each checked type is one request, and the answers are merged (no duplicates) in ``sort`` order. None
    checked: every type, one request in Hugging Face's own order."""
    kinds = [k for k in dict.fromkeys(kinds or ()) if model_type_tag(k)]
    if len(kinds) <= 1:
        page = search_models(query, sort=sort, limit=limit, session=session, cancel=cancel,
                             kind=kinds[0] if kinds else "all")
        return SearchPage(page.results, page.next_url, (page.next_url,) if page.next_url else ())
    return _merge([search_models(query, sort=sort, limit=limit, session=session, cancel=cancel, kind=kind)
                   for kind in kinds], sort)


def search_more(next_urls: Any, *, sort: str = "downloads", session: Any = None, cancel: Any = None) -> SearchPage:
    """The next page of every type a ``search_types`` page has more of, merged the same way."""
    urls = [u for u in (next_urls or ()) if u]
    if len(urls) == 1:
        page = search_models(next_url=urls[0], session=session, cancel=cancel)
        return SearchPage(page.results, page.next_url, (page.next_url,) if page.next_url else ())
    return _merge([search_models(next_url=u, session=session, cancel=cancel) for u in urls], sort)


# ---- describing a listing --------------------------------------------------------------------------

_QUANT_LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:UD-)?(?:I?Q[1-8](?:_[A-Za-z0-9]{1,4}){0,3}|TQ[12]_0|PQ\d_\d|BF16|F16|FP16|F32|"
    r"MXFP4(?:_MOE)?))(?![A-Za-z0-9])", re.IGNORECASE)


def quant_label(path: Any) -> str:
    """The quant a GGUF file name carries (``Qwen3.5-2B-Q4_K_M.gguf`` -> ``Q4_K_M``; the last one when a
    name has several), upper-cased; "" when it names none."""
    name = str(path or "").rsplit("/", 1)[-1]
    name = _SPLIT_RE.sub(".gguf", name)
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    found = _QUANT_LABEL_RE.findall(name)
    return found[-1].upper() if found else ""


def ollama_ref(repo: str, quant: str = "") -> str:
    """The name Ollama pulls for a Hugging Face GGUF repo: ``hf.co/<user>/<repo>[:<quant>]``."""
    _check_repo(repo)
    quant = str(quant or "").strip()
    if quant and not _QUANT_RE.match(quant):
        raise HfError(f"“{quant}” is not a quant name (for example Q4_K_M)")
    return f"hf.co/{repo}:{quant}" if quant else f"hf.co/{repo}"


_GIB = 1024 ** 3


def count_text(value: Any) -> str:
    """A download or like count as the search screens show it (``950``, ``1.2k``, ``35k``, ``4.1M``)."""
    value = _int(value)
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 10_000:
        return f"{value / 1000:.0f}k"
    if value >= 1000:
        return f"{value / 1000:.1f}k"
    return str(value)


def size_text(size: Any) -> str:
    """A file size as the search screens show it (``532 MB``, ``4.9 GB``); "—" when unknown."""
    value = _int(size)
    if not value:
        return "—"
    if value < _GIB:
        return f"{value / 1024 ** 2:.0f} MB"
    return f"{value / _GIB:.1f} GB"


def size_range(files: Iterable[HfFile], fmt: Optional[Callable[[Any], str]] = None) -> str:
    """The smallest and largest model of a listing (``0.5–1.5 GB``; a split GGUF counts all its shards);
    "—" without sized files. ``fmt`` formats one size (default ``size_text``; the phone passes its own, so a
    screen never mixes units)."""
    fmt = fmt or size_text
    sizes = sorted(s for s in (getattr(f, "model_size", getattr(f, "size", 0)) for f in files) if s)
    if not sizes:
        return "—"
    low, high = fmt(sizes[0]), fmt(sizes[-1])
    return low if low == high else f"{low} – {high}"


#: memory a loaded model needs beyond its file: the context cache and runtime buffers (a rough rule)
_FIT_FACTOR = 1.2
_FIT_EXTRA = 512 * 1024 ** 2


def fit_hint(size: Any, ram: Any = None, vram: Any = None) -> tuple:
    """``(level, text)``: whether a model file of ``size`` bytes fits this machine, from its total system
    memory ``ram`` and GPU memory ``vram`` in bytes (either None when unknown). ``level`` is ``"gpu"``
    (fits the GPU), ``"ram"`` (fits system memory; slower when it is not on the GPU), ``"tight"`` (about
    the machine's whole memory), ``"too_big"`` or ``"unknown"``."""
    need = _int(size) * _FIT_FACTOR + _FIT_EXTRA if _int(size) else 0
    ram, vram = _int(ram), _int(vram)
    if not need or not (ram or vram):
        return "unknown", ""
    if vram and need <= vram:
        return "gpu", "Fits in GPU memory"
    if ram and need <= ram * 0.75:
        return "ram", "Fits in RAM (partly on the GPU)" if vram else "Fits in RAM (CPU, slower)"
    if ram and need <= ram:
        return "tight", "Uses most of this device's memory"
    return "too_big", "Too large for this device's memory"
