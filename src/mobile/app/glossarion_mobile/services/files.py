"""FileBridge: bring files into app storage and hand outputs back to the user (plan §4, design §5.2).

Import
  ``FilePicker.pick_files`` returns a cache copy on Android/iOS (the app has no
  storage permissions; the picker goes through SAF / UIDocumentPicker). Each
  file is copied (in a worker thread) into ``<data>/Inbox`` or, for "Add to
  Library", into ``Library/Raw`` (``Library/Translated`` for "Add translation").
  Library files go through ``library_import`` (set by the Library feature to
  ``LibraryService.import_paths_blocking``: the shared
  ``library_core.import_paths(copy_into_library=True)``, which copies with the
  Library's Keep Both rule, registers the file and scaffolds its workspace -
  ``source_epub.txt`` + an empty v2.1 progress file). A file that stays in app
  storage (an Inbox copy shared with "Add to Library") is copied by
  ``import_paths`` itself with ``record_origins`` (Undo moves it back to the
  Inbox); a picker cache copy is first copied here under its display name and
  then registered in place. Without the feature, the copy is registered with
  ``library_core.record_library_raw_input``. Names are kept, so the translation
  output folder keeps the book's name; a different file with the same name gets
  a `` (2)`` suffix through the shared collision rule
  (``library_core.unique_destination``, the desktop Import/Organize
  ``_unique_dest``), while the same content imported again reuses the existing
  copy, so re-importing a book resumes its translation. Cache copies under the
  app's cache/temp folders are removed after the copy; a path outside them
  (desktop dev) is never touched.

Folders
  ``FilePicker.get_directory_path`` + a recursive copy into ``Inbox/<folder>``.
  Android usually cannot read a picked tree path (SAF); then
  ``FolderPickUnavailable`` tells the UI to offer "Select files" or "Pick a
  .zip" (ZIP/CBZ inputs are supported by the backend).

Export
  ``Share.share_files`` · ``FilePicker.save_file(src_bytes=...)`` (confirm
  above 200 MB; the bytes are read in a worker thread) · Android "Save to
  Downloads/Glossarion" (``GlossarionNative.save_to_downloads``, MediaStore)
  · iOS "Show in Files" (``shareddocuments://``, Documents is Files-visible).

Phone folder (Android 10+)
  ``Downloads/Glossarion`` through MediaStore. Since U10 books (EPUB, PDF, TXT,
  HTML) go there only as the cloud sync's phone-folder destination
  (``services/cloud_sync``: one entry per output, overwritten in place). The
  Storage switch ``MIRROR_PREF`` copies the other finished outputs there once
  (``ui/screens/storage.mirror_output``) through ``save_to_downloads``, which is
  also the manual "Save to Downloads". ``phone_folder_reason`` says why the
  folder cannot be written on this device (ReasonChip text).

Blocking work never runs on the UI loop: the sync methods are called through
``run_io`` (``UiDispatcher.run_in_thread`` in the app). Flet objects are
created lazily by factories, so this module imports without Flet.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import mimetypes
import os
import re
import shutil
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Optional, Sequence

from glossarion_mobile.services.media_types import MEDIA_EXTENSIONS

__all__ = [
    "BOOK_EXTENSIONS",
    "DOWNLOADS_SUBDIR",
    "ExportOption",
    "FileBridge",
    "FolderPickUnavailable",
    "IMPORT_EXTENSIONS",
    "ImportedFile",
    "ImportedFolder",
    "LIBRARY_EXTENSIONS",
    "MIRROR_PREF",
    "PHONE_FOLDER_LABEL",
    "PHONE_FOLDER_NEEDS_ANDROID_10",
    "PHONE_FOLDER_NOT_IN_BUILD",
    "PHONE_FOLDER_ONLY_ANDROID",
    "SAVE_CONFIRM_BYTES",
    "SaveResult",
    "mime_type_for",
    "safe_name",
    "same_content",
    "unique_destination",
]

log = logging.getLogger("glossarion.files")

#: Desktop input filter (translator_gui Browse + the Direct Text attachment extras).
IMPORT_EXTENSIONS = (
    "epub", "zip", "cbz", "pdf", "txt", "json", "csv", "md", "sdlxliff", "xliff", "srt", "ass", "ssa", "lrc", "vtt", "sbv",
    "html", "htm", "xhtml", "png", "jpg", "jpeg", "gif", "bmp", "webp",
    *(extension.lstrip(".") for extension in MEDIA_EXTENSIONS),
)
#: What the Library accepts as raw books (epub_library ``_import_paths`` raw target).
LIBRARY_EXTENSIONS = (".epub", ".txt", ".pdf", ".html", ".htm")
#: Inputs the chat opens as a book (Plan card).
BOOK_EXTENSIONS = (".epub", ".pdf", ".txt", ".md", ".html", ".htm", ".xhtml", ".zip", ".cbz")
SAVE_CONFIRM_BYTES = 200 * 1024 * 1024
_COPY_CHUNK = 1024 * 1024
_MAX_NAME = 180
_RESERVED = re.compile(r'[\x00-\x1f<>:"/\\|?*]')

#: Android's public ``Download/<DOWNLOADS_SUBDIR>`` folder (MediaStore Downloads, Android 10+): "Save to
#: Downloads", the copy-once mirror of the other outputs and the cloud sync's phone-folder destination.
DOWNLOADS_SUBDIR = "Glossarion"
PHONE_FOLDER_LABEL = "Downloads/Glossarion"
#: ``Prefs`` switch (Settings › Storage): copy the finished outputs that are not books into
#: ``Downloads/Glossarion`` once. Books follow the U10 destination.
MIRROR_PREF = "mirror_outputs"
#: ``FileBridge.phone_folder_reason`` results (ReasonChip text).
PHONE_FOLDER_ONLY_ANDROID = "Android only"
PHONE_FOLDER_NEEDS_ANDROID_10 = "Needs Android 10 or later"
PHONE_FOLDER_NOT_IN_BUILD = "Not available in this build"


class FolderPickUnavailable(Exception):
    """The platform picker cannot hand over a readable folder; offer files or a ZIP instead."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.fallbacks = ("files", "zip")


@dataclass(frozen=True)
class ImportedFile:
    path: str  # the copy in app storage
    name: str
    size: int
    source: str  # the picker / share path it came from
    target: str  # "inbox" | "library" (Library/Raw) | "translated" (Library/Translated)
    reused: bool = False  # identical content was already there

    @property
    def extension(self) -> str:
        return os.path.splitext(self.name)[1].lower()


@dataclass(frozen=True)
class ImportedFolder:
    path: str
    name: str
    files: int
    size: int


@dataclass(frozen=True)
class ExportOption:
    id: str  # "share" | "save" | "downloads" | "files"
    label: str
    icon: str
    disabled_reason: Optional[str] = None


@dataclass(frozen=True)
class SaveResult:
    ok: bool
    needs_confirm: bool = False
    location: Optional[str] = None
    error: Optional[str] = None
    size: int = 0


def safe_name(name: Any, fallback: str = "file") -> str:
    """A file name safe in app storage (no folders, control or reserved characters)."""
    text = os.path.basename(str(name or "").replace("\\", "/"))
    text = _RESERVED.sub("_", text).strip().strip(".")
    if not text:
        text = fallback
    stem, ext = os.path.splitext(text)
    if len(text) > _MAX_NAME:
        text = stem[: _MAX_NAME - len(ext)] + ext
    return text


def _shared_unique_destination() -> Optional[Callable[..., str]]:
    """``library_core.unique_destination`` (the desktop Organize/Import ``_unique_dest`` rule)."""
    try:
        import library_core  # shared (Library)
    except Exception:
        return None
    fn = getattr(library_core, "unique_destination", None)
    return fn if callable(fn) else None


def unique_destination(directory: str, name: str, *, folder: bool = False) -> str:
    """``directory/name``, or ``name (2)``, ``name (3)``... when taken.

    The shared Library rule (``library_core.unique_destination``): for files the
    counter goes before the extension and only files count as taken; ``folder=True``
    (a picked folder copied into the Inbox) also counts folders and numbers the
    whole name.
    """
    shared = _shared_unique_destination()
    if shared is not None:
        return os.fspath(shared(directory, name, include_dirs=folder))
    # Without library_core (host tools): files and folders both count as taken
    candidate = os.path.join(directory, name)
    if not os.path.exists(candidate):
        return candidate
    stem, ext = os.path.splitext(name)
    if folder or os.path.isdir(candidate):
        stem, ext = name, ""
    counter = 2
    while True:
        candidate = os.path.join(directory, f"{stem} ({counter}){ext}")
        if not os.path.exists(candidate):
            return candidate
        counter += 1


def _is_epub_zip(path: str) -> bool:
    """``image_archive_epub.is_epub_zip`` (shared): a ZIP with EPUB structure, whatever its name."""
    try:
        from image_archive_epub import is_epub_zip  # shared (archive inputs)
    except Exception:
        return False
    try:
        return bool(is_epub_zip(path))
    except Exception:
        return False


def _sha1(path: str) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_COPY_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def same_content(a: str, b: str) -> bool:
    try:
        if os.path.getsize(a) != os.path.getsize(b):
            return False
        return _sha1(a) == _sha1(b)
    except OSError:
        return False


def mime_type_for(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    known = {
        ".epub": "application/epub+zip",
        ".pdf": "application/pdf",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".csv": "text/csv",
        ".json": "application/json",
        ".html": "text/html",
        ".htm": "text/html",
        ".xhtml": "application/xhtml+xml",
        ".zip": "application/zip",
        ".cbz": "application/vnd.comicbook+zip",
        ".srt": "application/x-subrip",
        ".sdlxliff": "application/xliff+xml",
    }
    return known.get(ext) or mimetypes.guess_type(path)[0] or "application/octet-stream"


def _under(path: str, roots: Iterable[str]) -> bool:
    try:
        real = os.path.realpath(path)
    except OSError:
        return False
    for root in roots:
        if not root:
            continue
        try:
            base = os.path.realpath(root)
        except OSError:
            continue
        try:
            if os.path.commonpath([real, base]) == base:
                return True
        except ValueError:  # different drives
            continue
    return False


RunIo = Callable[..., Awaitable[Any]]


async def _default_run_io(fn: Callable[..., Any], *args: Any) -> Any:
    return await asyncio.to_thread(fn, *args)


class FileBridge:
    def __init__(
        self,
        *,
        inbox_dir: str,
        library_raw_dir: Any = None,
        record_library_input: Optional[Callable[[str], Any]] = None,
        cache_dirs: Sequence[str] = (),
        platform: str = "desktop",
        picker_factory: Optional[Callable[[], Any]] = None,
        share_factory: Optional[Callable[[], Any]] = None,
        url_launcher: Any = None,
        native: Any = None,
        run_io: Optional[RunIo] = None,
        files_visible_root: Optional[str] = None,
        library_translated_dir: Any = None,
        library_import: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.inbox_dir = os.fspath(inbox_dir)
        self._library_raw_dir = library_raw_dir
        self._library_translated_dir = library_translated_dir
        self._record_library_input = record_library_input
        #: ``(paths, target, record_origins)`` -> ``ImportReport`` (``LibraryService.import_paths_blocking``:
        #: ``library_core.import_paths(copy_into_library=True)``); the Library feature sets it.
        self.library_import = library_import
        self.cache_dirs = [os.fspath(d) for d in cache_dirs if d]
        self.platform = platform
        self._picker_factory = picker_factory
        self._share_factory = share_factory
        self._picker: Any = None
        self._share: Any = None
        self.url_launcher = url_launcher
        self.native = native
        self.run_io: RunIo = run_io or _default_run_io
        self.files_visible_root = files_visible_root
        self._platform_info: Optional[dict] = None  # native platform facts, once known (phone folder)

    # ---- locations ------------------------------------------------------------------------

    def library_raw_dir(self) -> str:
        target = self._library_raw_dir
        if callable(target):
            target = target()
        if target is None:
            import library_core  # shared (Library registry)

            target = library_core.get_library_raw_dir()
        os.makedirs(target, exist_ok=True)
        return os.fspath(target)

    def library_translated_dir(self) -> str:
        target = self._library_translated_dir
        if callable(target):
            target = target()
        if target is None:
            import library_core  # shared (Library registry)

            target = library_core.get_library_translated_dir()
        os.makedirs(target, exist_ok=True)
        return os.fspath(target)

    def _record(self, path: str, target: str = "library") -> None:
        """Register a copy already inside the Library folder (see the module docstring).

        A translation copied into ``Library/Translated`` is not registered: the shelf scan
        lists that folder (``library_core.import_paths`` does the same for its own copies).
        """
        record = self._record_library_input
        if record is None and target == "translated" and self.library_import is not None:
            return
        if record is None and self.library_import is not None:
            try:
                self.library_import([path], "translated" if target == "translated" else "raw", False)
            except Exception:
                log.exception("registering %s in the Library failed", path)
            return
        if record is None:
            try:
                import library_core

                record = (library_core.record_library_translated_input if target == "translated"
                          else library_core.record_library_raw_input)
            except (ImportError, AttributeError):
                log.warning("library_core unavailable; %s is not registered in the Library", path)
                return
        try:
            record(path)
        except Exception:
            log.exception("registering %s in the Library failed", path)

    def _import_kept_source(self, source: str, target: str) -> Optional[tuple]:
        """``library_import`` copies a file that stays in app storage (Inbox) and records its origin.

        Returns ``(dest, reused)`` or None when the shared import did not take the file.
        """
        report = self.library_import([source], "translated" if target == "translated" else "raw", True)
        copied = list(getattr(report, "copied", ()) or ())
        if copied:
            entry = copied[0]
            return os.fspath(entry.get("path")), bool(entry.get("reused"))
        imported = list(getattr(report, "imported", ()) or ())
        if imported and os.path.isfile(os.fspath(imported[0])):
            return os.fspath(imported[0]), False
        errors = list(getattr(report, "errors", ()) or ()) + list(getattr(report, "skipped", ()) or ())
        if errors:
            log.warning("Library import of %s: %s", source, errors[0])
        return None

    def is_cache_copy(self, path: str) -> bool:
        """Only picker/share copies inside the app's cache or temp folders may be removed."""
        return self.platform in ("android", "ios") and _under(path, self.cache_dirs)

    # ---- import (blocking; call through run_io) ------------------------------------------------

    def _copy_into(self, source: str, directory: str, name: Optional[str] = None) -> tuple[str, bool]:
        os.makedirs(directory, exist_ok=True)
        name = safe_name(name or os.path.basename(source))
        existing = os.path.join(directory, name)
        if os.path.isfile(existing):
            if os.path.realpath(existing) == os.path.realpath(source) or same_content(existing, source):
                return existing, True
        dest = unique_destination(directory, name)
        tmp = dest + ".part"
        try:
            with open(source, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, _COPY_CHUNK)
            os.replace(tmp, dest)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        try:
            shutil.copystat(source, dest)
        except OSError:
            pass
        return dest, False

    def import_paths(self, paths: Iterable[Any], *, target: str = "inbox",
                     names: Optional[Sequence[Optional[str]]] = None) -> list[ImportedFile]:
        """Copy files into the Inbox, Library/Raw (``library``) or Library/Translated (``translated``)."""
        names = list(names or [])
        out: list[ImportedFile] = []
        if target == "library":
            directory = self.library_raw_dir()
        elif target == "translated":
            directory = self.library_translated_dir()
        else:
            directory = self.inbox_dir
        for index, raw in enumerate(paths):
            if not raw:
                continue
            source = os.fspath(raw)
            if not os.path.isfile(source):
                log.warning("import skipped, not a file: %s", source)
                continue
            display = names[index] if index < len(names) and names[index] else os.path.basename(source)
            display_stem, display_ext = os.path.splitext(display)
            if display_ext.lower().lstrip(".") not in IMPORT_EXTENSIONS and _is_epub_zip(source):
                # An EPUB under another extension (or none): its app-storage copy is named .epub,
                # like the desktop input rename (translation_pipeline._windows_supported_input_path).
                log.info("%s is an EPUB; importing it as %s.epub", display, display_stem)
                display = f"{display_stem or 'book'}.epub"
            kept = None
            if (target in ("library", "translated") and self.library_import is not None
                    and self._record_library_input is None and not self.is_cache_copy(source)
                    and safe_name(display) == os.path.basename(source) and _under(source, [self.inbox_dir])):
                kept = self._import_kept_source(source, target)
            if kept is not None:
                dest, reused = kept
            else:
                dest, reused = self._copy_into(source, directory, display)
                if target in ("library", "translated"):
                    self._record(dest, target)
            if self.is_cache_copy(source) and os.path.realpath(source) != os.path.realpath(dest):
                try:
                    os.remove(source)
                except OSError:
                    pass
            out.append(ImportedFile(path=dest, name=os.path.basename(dest), size=os.path.getsize(dest),
                                    source=source, target=target, reused=reused))
        return out

    def add_to_library(self, path: str, *, translated: bool = False) -> ImportedFile:
        """Copy an imported file into Library/Raw (or Translated) and register it (Add to Library)."""
        ext = os.path.splitext(path)[1].lower()
        if translated and ext != ".epub":
            raise ValueError("Only EPUB files go to the Completed shelf")
        if ext not in LIBRARY_EXTENSIONS:
            raise ValueError("Only EPUB, TXT, PDF and HTML files go to the Library")
        imported = self.import_paths([path], target="translated" if translated else "library")
        if not imported:
            raise FileNotFoundError(path)
        return imported[0]

    def import_folder(self, folder: str, *, target_dir: Optional[str] = None) -> ImportedFolder:
        """Recursive copy of a picked folder into ``Inbox/<name>`` (suffixed when taken)."""
        if not folder or not os.path.isdir(folder):
            raise FolderPickUnavailable("The folder could not be read")
        try:
            os.listdir(folder)
        except OSError as exc:
            raise FolderPickUnavailable(f"The folder could not be read ({exc.__class__.__name__})") from exc
        base = target_dir or self.inbox_dir
        os.makedirs(base, exist_ok=True)
        dest = unique_destination(base, safe_name(os.path.basename(os.path.normpath(folder)), "Folder"), folder=True)
        files = size = 0
        for root, dirs, names in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            rel = os.path.relpath(root, folder)
            out_dir = dest if rel == "." else os.path.join(dest, rel)
            os.makedirs(out_dir, exist_ok=True)
            for name in names:
                src = os.path.join(root, name)
                if not os.path.isfile(src):
                    continue
                shutil.copy2(src, os.path.join(out_dir, safe_name(name)))
                files += 1
                size += os.path.getsize(src)
        return ImportedFolder(path=dest, name=os.path.basename(dest), files=files, size=size)

    # ---- pickers (UI loop) ----------------------------------------------------------------------

    def _get_picker(self) -> Any:
        if self._picker is None:
            if self._picker_factory is not None:
                self._picker = self._picker_factory()
            else:
                import flet as ft

                self._picker = ft.FilePicker()  # page service: keep the reference
        return self._picker

    def _get_share(self) -> Any:
        if self._share is None:
            if self._share_factory is not None:
                self._share = self._share_factory()
            else:
                import flet as ft

                self._share = ft.Share()
        return self._share

    async def pick_files(self, *, target: str = "inbox", allowed_extensions: Optional[Sequence[str]] = None,
                         allow_multiple: bool = True, dialog_title: Optional[str] = None,
                         initial_directory: Optional[str] = None) -> list[ImportedFile]:
        """FilePicker -> copies in the Inbox / Library (empty list when cancelled). ``initial_directory``: the
        folder a desktop picker opens in (phones ignore it)."""
        picker = self._get_picker()
        kwargs: dict = {"allow_multiple": allow_multiple, "dialog_title": dialog_title}
        if initial_directory and self.platform not in ("android", "ios") and os.path.isdir(initial_directory):
            kwargs["initial_directory"] = initial_directory
        # The desktop filter list on desktop; the mobile pickers map extensions to MIME types / UTIs
        # and reject unknown ones (sdlxliff, lrc, ass...), so they show every file unless a caller
        # asks for specific extensions.
        extensions = list(allowed_extensions) if allowed_extensions is not None else (
            None if self.platform in ("android", "ios") else list(IMPORT_EXTENSIONS))
        if extensions:
            try:
                import flet as ft

                kwargs["file_type"] = ft.FilePickerFileType.CUSTOM
            except ImportError:
                pass
            kwargs["allowed_extensions"] = extensions
        picked = await picker.pick_files(**kwargs) or []
        paths = [getattr(f, "path", None) for f in picked]
        names = [getattr(f, "name", None) for f in picked]
        if any(p is None for p in paths):
            log.warning("%d picked file(s) came without a path", sum(1 for p in paths if p is None))
        pairs = [(p, n) for p, n in zip(paths, names) if p]
        if not pairs:
            return []
        return await self.run_io(lambda: self.import_paths([p for p, _ in pairs], target=target,
                                                           names=[n for _, n in pairs]))

    async def pick_folder(self, *, dialog_title: Optional[str] = None) -> ImportedFolder:
        """Folder picker -> ``Inbox/<folder>``; ``FolderPickUnavailable`` on Android SAF trees."""
        picker = self._get_picker()
        try:
            folder = await picker.get_directory_path(dialog_title=dialog_title)
        except Exception as exc:
            raise FolderPickUnavailable(f"Folder picking is not available here ({exc.__class__.__name__})") from exc
        if not folder:
            raise FolderPickUnavailable("No folder was chosen")
        if folder.startswith("content:") or not os.path.isdir(folder):
            raise FolderPickUnavailable("Android does not let apps read a picked folder directly")
        return await self.run_io(self.import_folder, folder)

    # ---- export ---------------------------------------------------------------------------------------

    def export_options(self, path: str) -> list[ExportOption]:
        options = [ExportOption("share", "Share…", "IOS_SHARE"), ExportOption("save", "Save to…", "SAVE_ALT")]
        if self.platform == "android":
            options.append(ExportOption("downloads", "Save to Downloads", "DOWNLOAD"))
        elif self.platform not in ("windows", "macos", "linux", "desktop"):
            options.append(ExportOption("downloads", "Save to Downloads", "DOWNLOAD",
                                        disabled_reason="Android only"))
        if self.platform == "ios":
            visible = self.files_visible_root and _under(path, [self.files_visible_root])
            options.append(ExportOption("files", "Show in Files", "FOLDER_OPEN",
                                        None if visible else "Only for files in Glossarion's Documents"))
        return options

    async def share(self, paths: Sequence[str], *, text: Optional[str] = None, title: Optional[str] = None) -> bool:
        files = [p for p in paths if p and os.path.isfile(p)]
        if not files:
            return False
        share = self._get_share()
        try:
            import flet as ft

            items = [ft.ShareFile.from_path(p, name=os.path.basename(p)) for p in files]
        except ImportError:
            items = list(files)
        try:
            await share.share_files(items, text=text, title=title)
        except Exception as exc:
            log.warning("share failed: %s", exc)
            return False
        return True

    async def share_text(self, text: str, *, title: Optional[str] = None) -> bool:
        """The system share sheet for a short text (U10: a share link's URL; never logged)."""
        if not text:
            return False
        share = self._get_share()
        try:
            await share.share_text(str(text), title=title)
        except Exception as exc:
            log.warning("share text failed: %s", type(exc).__name__)
            return False
        return True

    async def save_as(self, path: str, *, confirmed: bool = False, name: Optional[str] = None) -> SaveResult:
        """FilePicker.save_file with the file's bytes (mobile needs ``src_bytes``). ``name``: the suggested file name
        (default: the file's own)."""
        try:
            size = os.path.getsize(path)
        except OSError as exc:
            return SaveResult(False, error=f"File not found ({exc.__class__.__name__})")
        if size > SAVE_CONFIRM_BYTES and not confirmed:
            return SaveResult(False, needs_confirm=True, size=size)

        def read() -> bytes:
            with open(path, "rb") as handle:
                return handle.read()

        data = await self.run_io(read)
        picker = self._get_picker()
        try:
            location = await picker.save_file(file_name=name or os.path.basename(path), src_bytes=data)
        except Exception as exc:
            return SaveResult(False, error=str(exc), size=size)
        if not location and self.platform in ("android", "ios"):
            # The mobile pickers write src_bytes themselves; None means cancelled.
            return SaveResult(False, size=size)
        if location and self.platform not in ("android", "ios") and not os.path.exists(location):
            def write() -> None:
                with open(location, "wb") as handle:
                    handle.write(data)

            await self.run_io(write)
        return SaveResult(bool(location), location=location, size=size)

    async def save_to_downloads(self, path: str, *, replace_uri: Optional[str] = None, entry: bool = False) -> Any:
        """Android: a copy of ``path`` in ``Downloads/Glossarion`` (a taken name becomes ``name (1).ext``); the
        MediaStore URI, or None. ``replace_uri``: an entry an earlier call returned is overwritten in place when it
        is still Glossarion's (same URI, same name), else a new one is added. ``entry``: ``{"uri", "name"}``
        with the name the entry really has (``name`` None when the platform cannot say)."""
        if self.platform != "android" or self.native is None:
            return None
        args = (path, os.path.basename(path), mime_type_for(path), DOWNLOADS_SUBDIR)
        if entry:
            extension = getattr(self.native, "native", None)
            if callable(getattr(extension, "save_to_downloads_entry", None)):
                found = await self.native.call("save_to_downloads_entry", *args, replace_uri=replace_uri, default=None)
                return found if isinstance(found, dict) and found.get("uri") else None
            uri = await self.native.call("save_to_downloads", *args, replace_uri=replace_uri, default=None)
            return {"uri": str(uri), "name": None} if uri else None
        if replace_uri:
            return await self.native.call("save_to_downloads", *args, replace_uri=replace_uri, default=None)
        return await self.native.call("save_to_downloads", *args, default=None)

    async def phone_folder_reason(self) -> Optional[str]:
        """None when ``Downloads/Glossarion`` can be written here, else why not (ReasonChip text): Android
        only (iOS keeps outputs in the Files-visible Documents/Glossarion already), Android 10 or later
        (MediaStore Downloads; the app does not ask for the legacy storage permission) or not in this
        build (no native service). The platform facts are read once."""
        if self.platform != "android":
            return PHONE_FOLDER_ONLY_ANDROID
        if self.native is None:
            return PHONE_FOLDER_NOT_IN_BUILD
        info = self._platform_info
        if info is None:
            getter = getattr(self.native, "platform_info", None)
            try:
                info = await getter() if callable(getter) else await self.native.call("get_platform_info", default={})
            except Exception as exc:
                log.info("platform info unavailable: %s", exc)
                info = {}
            info = info if isinstance(info, dict) else {}
            if info.get("native"):
                self._platform_info = info  # the facts do not change while the app runs
        if not info.get("native"):
            return PHONE_FOLDER_NOT_IN_BUILD
        if not info.get("save_to_downloads"):
            return PHONE_FOLDER_NEEDS_ANDROID_10
        return None

    async def show_in_files(self, path: str) -> bool:
        if self.platform != "ios" or self.url_launcher is None:
            return False
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        try:
            await self.url_launcher.launch_url("shareddocuments://" + folder)
        except Exception as exc:
            log.info("show in files failed: %s", exc)
            return False
        return True

    async def export(self, option_id: str, path: str, *, confirmed: bool = False, name: Optional[str] = None) -> Any:
        if option_id == "share":
            return await self.share([path])
        if option_id == "save":
            return await self.save_as(path, confirmed=confirmed, name=name)
        if option_id == "downloads":
            return await self.save_to_downloads(path)
        if option_id == "files":
            return await self.show_in_files(path)
        raise ValueError(option_id)

