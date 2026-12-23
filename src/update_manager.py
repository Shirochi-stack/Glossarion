# update_manager.py - Auto-update functionality for Glossarion
import os
import sys

import json
import requests
import threading
import concurrent.futures
import time
import re
from html.parser import HTMLParser
from typing import Optional, Dict, Tuple, List
from packaging import version
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QRadioButton, QButtonGroup, QGroupBox, QTabWidget, QWidget,
    QTextBrowser, QGridLayout, QProgressBar, QMessageBox, QApplication, QLayout
)
from PySide6.QtCore import Qt, QTimer, QObject, QThread, Signal, Slot, QUrl, QRunnable, QThreadPool
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkRequest, QNetworkReply
from PySide6.QtGui import QFont, QIcon, QPixmap, QTextCursor, QTextDocument, QImage, QDesktopServices
from datetime import datetime
from update_core import (UpdateCoreMixin, HeadlessUpdateChecker, UpdateCancelled, UpdateVerificationError,
                         frozen_child_env, handoff_command, pretend_current_version)


def _expand_release_emoji_aliases(line):
    """Render the two release-heading aliases without rewriting code or URLs."""
    aliases = {':tools:': '🛠️', ':package:': '📦'}
    tokens = (r'(?P<code>(?P<ticks>`+).*?(?P=ticks))|(?P<escaped>\\.)|'
              r'(?P<destination>\]\([^)]*\)|<[^>]*>|https?://\S+)|'
              r'(?P<alias>:(?:tools|package):)')
    return re.sub(tokens, lambda match: aliases[match.group()] if match.lastgroup == 'alias'
                  else match.group(), line)


def _windows_update_script(current_exe, update_file):
    """Restore same-name staging after shutdown; keep both files if still locked."""
    staged = os.path.normcase(os.path.abspath(update_file)) == os.path.normcase(os.path.abspath(current_exe + '.new'))
    launch_path = current_exe if staged else update_file
    # Batch expands percent signs even inside quotes. Delayed expansion stays off.
    current, downloaded, launch = (path.replace('%', '%%') for path in (current_exe, update_file, launch_path))
    lines = ['@echo off', 'setlocal DisableDelayedExpansion',
             'echo Waiting for current version to close...', 'ping -n 4 127.0.0.1 > nul']
    if staged:
        lines += ['set "update_attempt=0"', ':replace_current',
                  f'move /y "{downloaded}" "{current}" > nul 2>&1',
                  'if not errorlevel 1 goto start_new', 'set /a update_attempt+=1',
                  'if %update_attempt% GEQ 15 goto update_failed',
                  'ping -n 3 127.0.0.1 > nul', 'goto replace_current', ':start_new']
    else:
        lines += [f'if exist "{current}" (', f'    del /f /q "{current}"',
                  f'    if exist "{current}" (', '        ping -n 3 127.0.0.1 > nul',
                  f'        del /f /q "{current}"', '    )', ')']
    lines += [f'start "" "{launch}"', 'goto cleanup', ':update_failed',
              'echo Update could not replace the running file; both files were kept.',
              ':cleanup', '(goto) 2>nul & del "%~f0"', '']
    return '\n'.join(lines), launch_path


# Release notes are text: with HTML on, Qt's Markdown importer counts a mention like
# config.corrupt-<time>.json as an open tag and drops everything after it.
_RELEASE_MARKDOWN = (QTextDocument.MarkdownFeature.MarkdownDialectGitHub
                     | QTextDocument.MarkdownFeature.MarkdownNoHTML)
_RELEASE_INLINE_IMAGE = re.compile(r'(?P<ticks>`+).*?(?P=ticks)|<img\b[^>]*>', re.IGNORECASE)


class _ReleaseImageSignals(QObject):
    finished = Signal(str, QImage)


class _ReleaseImageTag(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag.lower() == 'img':
            self.attrs = dict(attrs)


class _ReleaseImageDownload(QRunnable):
    def __init__(self, url):
        super().__init__()
        self.url = url
        self.signals = _ReleaseImageSignals()

    def run(self):
        image = QImage()
        try:
            # requests also works in packaged builds without a Qt SSL backend.
            with requests.get(self.url, stream=True, timeout=(5, 15)) as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_content(65536):
                    data.extend(chunk)
                    if len(data) > 10 * 1024 * 1024:
                        raise ValueError("Release image exceeds 10 MB")
                image = QImage.fromData(bytes(data))
        except Exception:
            pass  # Keep the document's missing-image/alt-text fallback.
        self.signals.finished.emit(self.url, image)


class ReleaseNotesBrowser(QTextBrowser):
    """Rich GitHub release notes with asynchronous, viewport-sized images."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setOpenExternalLinks(True)
        self._images = {}
        self._pending_images = set()
        self._image_sizes = {}
        self._declared_image_sizes = {}
        self._rendered_image_sizes = {}
        # Outlive individual tabs: closing a dialog must not wait for downloads.
        app = QApplication.instance()
        if not hasattr(app, '_release_image_pool'):
            app._release_image_pool = QThreadPool(app)
            app._release_image_pool.setMaxThreadCount(3)
        self._image_pool = app._release_image_pool

    def _release_image(self, tag):
        """Markdown for a GitHub image tag, its declared size kept; None without a source."""
        parser = _ReleaseImageTag()
        parser.feed(tag)
        attrs = getattr(parser, 'attrs', {})
        source = attrs.get('src')
        if not source:
            return None
        url = self.document().baseUrl().resolved(QUrl(source)).toString()
        try:
            width = max(0, float(attrs.get('width') or 0))
            height = max(0, float(attrs.get('height') or 0))
            self._declared_image_sizes[url] = (width, height)
        except ValueError:
            pass
        alt = (attrs.get('alt') or '').replace('[', '\\[').replace(']', '\\]')
        return f'![{alt}](<{source}>)'

    def set_release_notes(self, markdown):
        # Qt treats standalone raw HTML images as inline content, even after a
        # blank line. Convert GitHub's image tags to proper Markdown paragraphs.
        self._image_sizes.clear()
        self._declared_image_sizes.clear()
        self._rendered_image_sizes.clear()
        lines = []
        fence = None
        for line in (markdown or '').splitlines():
            stripped = line.strip()
            marker = re.match(r'^(`{3,}|~{3,})', stripped)
            if marker:
                token = marker.group(1)
                if fence is None:
                    fence = token
                elif token[0] == fence[0] and len(token) >= len(fence):
                    fence = None
                lines.append(line)
                continue
            if fence is None and re.fullmatch(r'<img\b[^>]*>', stripped, re.IGNORECASE):
                image = self._release_image(stripped)
                if image:
                    lines.extend(['', image, ''])
                    continue
            elif fence is None:  # an image after text on the same line
                line = _RELEASE_INLINE_IMAGE.sub(
                    lambda match: match.group() if match.group('ticks')
                    else self._release_image(match.group()) or match.group(), line)
            lines.append(line if fence is not None or line.startswith(('    ', '\t'))
                         else _expand_release_emoji_aliases(line))
        self.document().setMarkdown('\n'.join(lines), _RELEASE_MARKDOWN)
        self._fit_images()

    def loadResource(self, resource_type, url):
        if resource_type != QTextDocument.ImageResource:
            return super().loadResource(resource_type, url)
        if url.scheme() not in ('https', 'http'):
            return QImage()
        key = url.toString()
        if key in self._images:
            return self._images[key]
        if key not in self._pending_images:
            self._pending_images.add(key)
            task = _ReleaseImageDownload(key)
            task.signals.finished.connect(self._image_loaded)
            self._image_pool.start(task)
        return QImage()

    @Slot(str, QImage)
    def _image_loaded(self, url, image):
        self._pending_images.discard(url)
        self._images[url] = image
        if image.isNull():
            return
        self.document().addResource(QTextDocument.ImageResource, QUrl(url), image)
        self._fit_images()
        self.document().markContentsDirty(0, self.document().characterCount())
        self.viewport().update()

    def _fit_images(self):
        document = self.document()
        available = max(1, self.viewport().width() - 2 * document.documentMargin() - 12)
        pixel_ratio = max(1.0, self.devicePixelRatioF())
        block = document.begin()
        while block.isValid():
            iterator = block.begin()
            while not iterator.atEnd():
                fragment = iterator.fragment()
                if fragment.isValid() and fragment.charFormat().isImageFormat():
                    fmt = fragment.charFormat().toImageFormat()
                    url = document.baseUrl().resolved(QUrl(fmt.name())).toString()
                    image = self._images.get(url)
                    if image is not None and not image.isNull():
                        position = fragment.position()
                        if position not in self._image_sizes:
                            declared_width, declared_height = self._declared_image_sizes.get(url, (0, 0))
                            width = declared_width or fmt.width() or image.width()
                            height = declared_height or fmt.height() or image.height() * width / image.width()
                            self._image_sizes[position] = (width, height)
                        width, height = self._image_sizes[position]
                        aspect = image.width() / image.height()
                        # Compact previews, with no enlargement beyond the
                        # source's physical pixels on high-DPI displays.
                        width = min(width, height * aspect, available, 560,
                                    320 * aspect, image.width() / pixel_ratio)
                        height = width / aspect
                        pixels = (max(1, round(width * pixel_ratio)),
                                  max(1, round(height * pixel_ratio)), pixel_ratio)
                        if self._rendered_image_sizes.get(url) != pixels:
                            # Always resample the original, never an already
                            # reduced preview, so repeated resizing stays sharp.
                            preview = image.scaled(pixels[0], pixels[1],
                                                   Qt.KeepAspectRatio, Qt.SmoothTransformation)
                            preview.setDevicePixelRatio(pixel_ratio)
                            document.addResource(QTextDocument.ImageResource, QUrl(url), preview)
                            self._rendered_image_sizes[url] = pixels
                        if fmt.width() != width or fmt.height() != height or not fmt.isAnchor():
                            fmt.setWidth(width)
                            fmt.setHeight(height)
                            fmt.setAnchor(True)
                            fmt.setAnchorHref(url)
                            fmt.setToolTip("Click to open the full-size image")
                            cursor = QTextCursor(document)
                            cursor.setPosition(position)
                            cursor.setPosition(position + fragment.length(), QTextCursor.KeepAnchor)
                            cursor.setCharFormat(fmt)
                iterator += 1
            block = block.next()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_images()

class _UpdateConfigSnapshot:
    """A worker owns only plain data; saving the real GUI config belongs to the GUI thread."""
    def __init__(self, config):
        self.config = {'last_update_check_time': config.get('last_update_check_time', 0),
                       'skipped_versions': list(config.get('skipped_versions') or [])}

    def save_config(self, show_message=False):
        pass


class UpdateCheckWorker(QThread):
    """GUI-free checks on an isolated snapshot; never construct widgets or save GUI state."""
    update_checked = Signal(bool, object)
    error_occurred = Signal(str)
    check_cancelled = Signal()

    def __init__(self, update_manager, silent=True, force_show=False):
        super().__init__()
        self.silent = silent
        self.force_show = force_show
        self._cancel_event = threading.Event()
        self.result_state = {}
        self.checker = HeadlessUpdateChecker(_UpdateConfigSnapshot(update_manager.main_gui.config),
                                             update_manager.CURRENT_VERSION,
                                             build_variant=update_manager._build_variant)
        self.checker._last_check_time = update_manager._last_check_time
        self.checker._check_cache_duration = update_manager._check_cache_duration
        self.checker._update_check_timeout = getattr(update_manager, '_update_check_timeout', 20)
        self.checker._cancel_update_check = self._cancel_event.is_set
        platform, arch = update_manager._detect_platform(), update_manager._detect_arch()
        self.checker._detect_platform = lambda: platform
        self.checker._detect_arch = lambda: arch

    def cancel(self):
        self._cancel_event.set()
        self.requestInterruption()

    def _snapshot(self):
        self.result_state = {'latest_release': self.checker.latest_release,
                             'all_releases': list(self.checker.all_releases),
                             'performed': getattr(self.checker, '_update_check_performed', True),
                             'last_check_time': self.checker._last_check_time}

    def run(self):
        try:
            available, release = self.checker._check_for_updates_core(self.force_show)
            self._snapshot()
            if self._cancel_event.is_set():
                self.check_cancelled.emit()
            else:
                self.update_checked.emit(available, release)
        except UpdateCancelled:
            self.check_cancelled.emit()
        except Exception as exc:
            self._snapshot()
            if self._cancel_event.is_set():
                self.check_cancelled.emit()
            else:
                self.error_occurred.emit(str(exc))


class DownloadWorker(QObject):
    """Worker that downloads a file and emits progress via Qt signals"""
    progress = Signal(int, float, float)  # percent (-1 if unknown), downloaded_MB, total_MB
    finished = Signal(str)  # file path
    error = Signal(str)
    cancelled = Signal()

    def __init__(self, url: str, path: str):
        super().__init__()
        self.url = url
        self.path = path
        self._cancel = False

    @Slot()
    def run(self):
        print(f"[DEBUG] DownloadWorker.run() started for {self.url}")
        try:
            # Get certifi CA bundle path for SSL verification in frozen builds
            try:
                import certifi
                ca_bundle = certifi.where()
                print(f"[DEBUG] Using CA bundle: {ca_bundle}")
            except Exception as e:
                print(f"[DEBUG] Certifi error: {e}, using default SSL")
                ca_bundle = True  # Use default
            
            with requests.Session() as s:
                self._session = s
                headers = {
                    'User-Agent': 'Glossarion-Updater',
                    'Accept': 'application/octet-stream'
                }
                print(f"[DEBUG] Making GET request...")
                with s.get(self.url, headers=headers, stream=True, timeout=(60, 300), allow_redirects=True, verify=ca_bundle) as r:
                    print(f"[DEBUG] Got response: {r.status_code}")
                    r.raise_for_status()
                    total_size = int(r.headers.get('content-length', 0))
                    print(f"[DEBUG] Content length: {total_size} bytes")
                    downloaded = 0
                    last_emit_percent = -1
                    last_emit_time = time.time()
                    print(f"[DEBUG] Opening file for writing: {self.path}")
                    with open(self.path, 'wb') as f:
                        print("[DEBUG] Starting chunk iteration...")
                        chunk_count = 0
                        for chunk in r.iter_content(chunk_size=65536):
                            chunk_count += 1
                            if chunk_count == 1:
                                print(f"[DEBUG] First chunk received, size: {len(chunk) if chunk else 0}")
                            if self._cancel:
                                try:
                                    f.flush()
                                except Exception:
                                    pass
                                try:
                                    f.close()
                                except Exception:
                                    pass
                                try:
                                    if os.path.exists(self.path):
                                        os.remove(self.path)
                                except Exception:
                                    pass
                                self.cancelled.emit()
                                return
                            if not chunk:
                                continue
                            f.write(chunk)
                            downloaded += len(chunk)
                            now = time.time()
                            if total_size > 0:
                                p = int(downloaded * 100 / total_size)
                                # Throttle: emit only when percent changes or 0.2s passed
                                if p != last_emit_percent or (now - last_emit_time) >= 0.2:
                                    last_emit_percent = p
                                    last_emit_time = now
                                    self.progress.emit(p, downloaded / (1024 * 1024), total_size / (1024 * 1024))
                            else:
                                # Unknown total size (no content-length)
                                if (now - last_emit_time) >= 0.5:
                                    last_emit_time = now
                                    self.progress.emit(-1, downloaded / (1024 * 1024), 0.0)
            # Emit final progress and finished signal
            try:
                if total_size > 0:
                    self.progress.emit(100, downloaded / (1024 * 1024), total_size / (1024 * 1024))
            except Exception:
                pass
            self.finished.emit(self.path)
        except Exception as e:
            print(f"[DEBUG] DownloadWorker error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            # On error, ensure partial file is removed
            try:
                if os.path.exists(self.path):
                    os.remove(self.path)
            except Exception:
                pass
            self.error.emit(str(e))

    @Slot()
    def cancel(self):
        self._cancel = True
        try:
            # Attempt to close the session to unblock reads
            getattr(self, "_session", None) and self._session.close()
        except Exception:
            pass

class QtDownloadJob(QObject):
    progress = Signal(int, float, float)
    finished = Signal(str)
    error = Signal(int, str)  # (QNetworkReply.NetworkError, message)
    cancelled = Signal()

    def __init__(self):
        super().__init__()
        self.nam = QNetworkAccessManager(self)
        self.reply: QNetworkReply | None = None
        self._file = None
        self._path = None
        self._was_cancelled = False

    def start(self, url: str, path: str):
        self._path = path
        try:
            self._file = open(path, 'wb')
        except Exception as e:
            self.error.emit(int(QNetworkReply.UnknownNetworkError), f"Cannot open file for writing: {e}")
            return
        req = QNetworkRequest(QUrl(url))
        req.setRawHeader(b'User-Agent', b'Glossarion-Updater')
        req.setRawHeader(b'Accept', b'application/octet-stream')
        # Follow safe redirects
        try:
            req.setAttribute(QNetworkRequest.FollowRedirectsAttribute, True)
        except Exception:
            pass
        self.reply = self.nam.get(req)
        self.reply.downloadProgress.connect(self._on_progress)
        self.reply.readyRead.connect(self._on_ready_read)
        self.reply.finished.connect(self._on_finished)
        self.reply.errorOccurred.connect(self._on_error)

    def cancel(self):
        self._was_cancelled = True
        # Close and delete partial file ASAP
        try:
            if self._file:
                try:
                    self._file.flush()
                except Exception:
                    pass
                try:
                    self._file.close()
                except Exception:
                    pass
            if self._path and os.path.exists(self._path):
                os.remove(self._path)
        except Exception:
            pass
        try:
            if self.reply:
                self.reply.abort()
        except Exception:
            pass
        # Emit cancelled immediately so UI can update without waiting for Qt signals
        try:
            self.cancelled.emit()
        except Exception:
            pass

    @Slot()
    def _on_ready_read(self):
        try:
            # Bail early if cancelled or no reply/file
            if self._was_cancelled or not self.reply or not self._file:
                return
            # Avoid reading from closed device
            try:
                if hasattr(self.reply, 'isOpen') and not self.reply.isOpen():
                    return
            except Exception:
                pass
            data = self.reply.readAll()
            if data:
                self._file.write(bytes(data))
        except Exception as e:
            self.error.emit(str(e))

    @Slot(int, int)
    def _on_progress(self, bytes_received: int, bytes_total: int):
        try:
            if self._was_cancelled:
                return
            if bytes_total > 0:
                p = int(bytes_received * 100 / bytes_total)
                self.progress.emit(p, bytes_received / (1024 * 1024), bytes_total / (1024 * 1024))
            else:
                self.progress.emit(-1, bytes_received / (1024 * 1024), 0.0)
        except Exception:
            pass

    @Slot()
    def _on_finished(self):
        try:
            # Safely close file; only drain buffer when not cancelled and on success
            if self._file:
                try:
                    if not self._was_cancelled and self.reply and self.reply.error() == QNetworkReply.NoError:
                        # Drain any remaining data
                        self._on_ready_read()
                except Exception:
                    pass
                # Flush/close defensively (file may already be closed)
                try:
                    if hasattr(self._file, 'closed') and not self._file.closed:
                        self._file.flush()
                except Exception:
                    pass
                try:
                    if hasattr(self._file, 'closed') and not self._file.closed:
                        self._file.close()
                except Exception:
                    pass
            if self.reply:
                if self._was_cancelled or self.reply.error() == QNetworkReply.OperationCanceledError:
                    # Ensure partial file is deleted on cancel
                    try:
                        if self._path and os.path.exists(self._path):
                            os.remove(self._path)
                    except Exception:
                        pass
                    try:
                        self.cancelled.emit()
                    except Exception:
                        pass
                    return
                if self.reply.error() == QNetworkReply.NoError:
                    self.finished.emit(self._path)
                    return
        finally:
            try:
                if self.reply:
                    self.reply.deleteLater()
            except Exception:
                pass
            self.reply = None
            self._file = None

    @Slot(QNetworkReply.NetworkError)
    def _on_error(self, code):
        try:
            err = self.reply.errorString() if self.reply else str(code)
        except Exception:
            err = str(code)
        # Treat user-initiated abort as cancellation, not an error dialog
        try:
            if code == QNetworkReply.OperationCanceledError:
                self.cancelled.emit()
                return
        except Exception:
            pass
        # Convert code to int (it's a QNetworkReply.NetworkError enum)
        try:
            error_code = int(code)
        except (TypeError, ValueError):
            error_code = -1
        self.error.emit(error_code, err)

class UpdateManager(UpdateCoreMixin, QObject):
    """Handles automatic update checking and installation for Glossarion"""
    
    # Signals for thread-safe communication
    _download_progress_signal = Signal(int, float, float)
    _download_complete_signal = Signal(str)
    _download_error_signal = Signal(str)
    _download_cancelled_signal = Signal()
    
    def __init__(self, main_gui, base_dir):
        super().__init__()
        self.main_gui = main_gui
        self.dialog = main_gui  # Set dialog as the main GUI window for message box parent
        self.base_dir = base_dir
        self.update_available = False
        self._check_in_progress = False  # Prevent concurrent checks
        self.worker = None
        self._current_dialog = None  # Store current dialog for signal handlers
        # Use shared executor from main GUI if available
        try:
            if hasattr(self.main_gui, '_ensure_executor'):
                self.main_gui._ensure_executor()
            self.executor = getattr(self.main_gui, 'executor', None)
        except Exception:
            self.executor = None
        self.latest_release = None
        self.all_releases = []  # Store all fetched releases
        self.download_progress = 0
        self.is_downloading = False
        # Load persistent check time from config
        self._last_check_time = self.main_gui.config.get('last_update_check_time', 0)
        self._check_cache_duration = 1800  # Cache for 30 minutes
        self.selected_asset = None  # Store selected asset for download
        self._open_packages_tab = False  # show_packages(): the dialog opens on its Packages tab
        self.packages_panel = None
        self._build_variant = self._detect_build_variant()
        print(f"[DEBUG] Detected build variant: {self._build_variant}")
        
        # Get version from the main GUI's __version__ variable
        if hasattr(main_gui, '__version__'):
            self.CURRENT_VERSION = main_gui.__version__
        else:
            # Extract from window title as fallback
            title = self.main_gui.windowTitle()
            if 'v' in title:
                self.CURRENT_VERSION = title.split('v')[-1].strip()
            else:
                self.CURRENT_VERSION = "0.0.0"
        # The CI update test's pretend version (only with its loopback/local feed; update_core)
        self.CURRENT_VERSION = pretend_current_version(self.CURRENT_VERSION)

    def _load_halgakos_pixmap(self, logical_size: int = 72):
        """Load Halgakos icon with HiDPI scaling."""
        try:
            ico_path = os.path.join(self.base_dir, 'Halgakos.ico')
            if not os.path.isfile(ico_path):
                return None
            pm = QPixmap(ico_path)
            if pm.isNull():
                return None
            screen = QApplication.primaryScreen()
            dpr = screen.devicePixelRatio() if screen else 1.0
            target = int(logical_size * dpr)
            scaled = pm.scaled(target, target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            scaled.setDevicePixelRatio(dpr)
            return scaled
        except Exception:
            return None
    
    def check_for_updates_async(self, silent=True, force_show=False):
        """Return immediately; all network I/O runs on one cancellable worker."""
        if self._check_in_progress:
            return None
        self._check_in_progress = True
        self.worker = UpdateCheckWorker(self, silent, force_show)
        self.worker.update_checked.connect(self._on_update_checked, Qt.QueuedConnection)
        self.worker.error_occurred.connect(self._on_update_error, Qt.QueuedConnection)
        self.worker.check_cancelled.connect(self._on_update_cancelled, Qt.QueuedConnection)
        self.worker.finished.connect(self._on_update_finished, Qt.QueuedConnection)
        if not silent:
            self._show_loading_dialog()
        self.worker.start()
        return None

    def _apply_check_state(self, include_release=False):
        state = self.worker.result_state if self.worker is not None else {}
        if not state.get('performed', False):
            return
        if include_release:
            self.latest_release = state.get('latest_release')
            self.all_releases = state.get('all_releases', [])
        checked_at = state.get('last_check_time')
        if checked_at:
            self._last_check_time = checked_at
            self.main_gui.config['last_update_check_time'] = checked_at
            self.main_gui.save_config(show_message=False)

    @Slot(bool, object)
    def _on_update_checked(self, update_available, release_data):
        worker = self.worker
        if worker is None or worker._cancel_event.is_set():
            return
        self._close_loading_dialog()
        if not worker.result_state.get('performed', False):
            return
        self._apply_check_state(include_release=True)
        self.update_available = update_available
        if self.latest_release and (update_available or worker.force_show):
            self.show_update_dialog()

    @Slot(str)
    def _on_update_error(self, error_msg):
        worker = self.worker
        self._close_loading_dialog()
        if worker is None or worker._cancel_event.is_set():
            return
        self._apply_check_state()
        self.update_available = False
        if not worker.silent:
            msg = QMessageBox(self.dialog if hasattr(self.dialog, 'show') else None)
            msg.setIcon(QMessageBox.Critical)
            msg.setWindowTitle("Update Check Failed")
            msg.setText(f"Failed to check for updates: {error_msg}")
            msg.addButton(QMessageBox.Ok)
            # Installed packages are listed without the release check (it can fail offline)
            packages = msg.addButton(PACKAGES_TAB_TITLE, QMessageBox.ActionRole)
            msg.exec()
            if msg.clickedButton() is packages:
                self.show_packages()

    @Slot()
    def _on_update_cancelled(self):
        self._close_loading_dialog()

    @Slot()
    def cancel_update_check(self):
        if self.worker is not None:
            self.worker.cancel()
        self._close_loading_dialog()

    @Slot()
    def _on_update_finished(self):
        self._check_in_progress = False
        self._close_loading_dialog()
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()

    def _check_for_updates_internal(self, silent=True, force_show=False):
        """GUI-free compatibility seam; interactive callers use the async entry point."""
        return self._check_for_updates_core(force_show)

    def check_for_updates_manual(self):
        """Manual update check from menu - always shows dialog (async)"""
        return self.check_for_updates_async(silent=False, force_show=True)
    
    def check_for_updates(self, silent=True, force_show=False):
        """Public method for checking updates - delegates to async method"""
        return self.check_for_updates_async(silent=silent, force_show=force_show)
    
    def format_markdown_to_qt(self, text_widget, markdown_text):
        """Render Markdown and embedded GitHub HTML images as rich text."""
        default_font = QFont()
        default_font.setPointSize(10)
        text_widget.setFont(default_font)
        text_widget.set_release_notes(markdown_text or '')
        cursor = text_widget.textCursor()
        cursor.movePosition(QTextCursor.Start)
        text_widget.setTextCursor(cursor)

    def _clean_markdown_text(self, text):
        """Remove markdown formatting from text
        
        Args:
            text: Text with markdown formatting
            
        Returns:
            Clean text without markdown symbols
        """
        # Remove inline code backticks
        text = re.sub(r'`([^`]+)`', r'\1', text)
        
        # Remove bold markers
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'__([^_]+)__', r'\1', text)
        
        # Remove italic markers
        text = re.sub(r'\*([^*]+)\*', r'\1', text)
        text = re.sub(r'_([^_]+)_', r'\1', text)
        
        # Remove links but keep link text
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
        
        # Remove any remaining special characters that might cause issues
        text = text.replace('\u200b', '')  # Remove zero-width spaces
        text = text.replace('\ufeff', '')  # Remove BOM
        
        return text.strip()
    
    def _show_loading_dialog(self):
        """Show loading dialog during update check"""
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QLabel, QProgressBar
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtGui import QIcon, QPixmap
        import os
        
        # Get the main GUI window for parenting - ensure it's a proper QWidget
        from PySide6.QtWidgets import QWidget
        parent = None
        if hasattr(self.dialog, 'show') and isinstance(self.dialog, QWidget):
            parent = self.dialog
        elif isinstance(self.main_gui, QWidget):
            parent = self.main_gui
        
        # Create loading dialog
        self.loading_dialog = QDialog(parent)
        if parent:
            self.loading_dialog.setFont(parent.font())
        self.loading_dialog.setWindowTitle("Checking for Updates")
        # Size by screen ratio for HiDPI friendliness
        screen_rect = QApplication.primaryScreen().geometry()
        dlg_w = max(300, int(screen_rect.width() * 0.17))
        dlg_h = max(170, int(screen_rect.height() * 0.17))
        self.loading_dialog.setMinimumSize(dlg_w, dlg_h)
        self.loading_dialog.resize(dlg_w, dlg_h)
        self.loading_dialog.setModal(False)
        self.loading_dialog.setWindowModality(Qt.NonModal)
        self.loading_dialog.rejected.connect(self.cancel_update_check)
        
        # Set the proper application icon for the dialog
        try:
            ico_path = os.path.join(self.base_dir, 'Halgakos.ico')
            if os.path.isfile(ico_path):
                self.loading_dialog.setWindowIcon(QIcon(ico_path))
        except Exception as e:
            print(f"Could not load icon for loading dialog: {e}")
        
        # Position dialog at center of parent
        if parent:
            self.loading_dialog.move(parent.geometry().center() - self.loading_dialog.rect().center())
        
        # Create main layout
        main_layout = QVBoxLayout(self.loading_dialog)
        main_layout.setContentsMargins(20, 24, 20, 24)
        main_layout.setSpacing(16)
        main_layout.setSizeConstraint(QLayout.SetMinimumSize)
        
        # Try to load and resize the icon (HiDPI-aware 96x96 logical)
        try:
            icon_pixmap = self._load_halgakos_pixmap(96)
            if icon_pixmap:
                icon_label = QLabel()
                icon_label.setObjectName("update_loading_icon")
                icon_label.setStyleSheet("padding: 0px; margin: 0px; border: none;")
                icon_label.setPixmap(icon_pixmap)
                icon_label.setAlignment(Qt.AlignCenter)
                icon_label.setFixedSize(96, 96)
                main_layout.addWidget(icon_label, 0, Qt.AlignHCenter)
        except Exception as e:
            print(f"Could not load loading icon: {e}")
        
        # Add loading text
        self.loading_text = QLabel("Checking for updates...")
        self.loading_text.setObjectName("update_loading_text")
        self.loading_text.setWordWrap(True)
        self.loading_text.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.loading_text)
        
        # Add progress bar (centered)
        progress_bar = QProgressBar()
        progress_bar.setRange(0, 0)  # Indeterminate mode
        progress_bar.setTextVisible(False)
        progress_bar.setFixedWidth(240)
        main_layout.addWidget(progress_bar, 0, Qt.AlignHCenter)
        
        cancel = QPushButton("Cancel", self.loading_dialog)
        cancel.setObjectName("cancel_update_check")
        cancel.clicked.connect(self.cancel_update_check)
        main_layout.addWidget(cancel)

        # Animation state
        self.loading_animation_active = True
        self.loading_rotation = 0
        
        def animate_text():
            """Animate the loading text"""
            if not self.loading_animation_active or not hasattr(self, 'loading_text'):
                return
                
            try:
                # Simple text-based animation
                dots = "." * ((self.loading_rotation // 10) % 4)
                self.loading_text.setText(f"Checking for updates{dots}")
                self.loading_rotation += 1
                
                # Schedule next animation frame
                QTimer.singleShot(100, animate_text)
            except:
                pass  # Dialog might have been destroyed
        
        # Start text animation
        animate_text()
        
        # Resolve the inherited font/style before calculating room for all rows.
        self.loading_dialog.ensurePolished()
        main_layout.activate()
        minimum = main_layout.minimumSize().expandedTo(self.loading_dialog.minimumSize())
        self.loading_dialog.setMinimumSize(minimum)
        self.loading_dialog.resize(self.loading_dialog.sizeHint().expandedTo(minimum))
        if parent:
            self.loading_dialog.move(parent.geometry().center() - self.loading_dialog.rect().center())
        self.loading_dialog.show()
    
    def _close_loading_dialog(self):
        """Close the loading dialog if it exists"""
        try:
            if hasattr(self, 'loading_animation_active'):
                self.loading_animation_active = False
            if hasattr(self, 'loading_dialog') and self.loading_dialog:
                dialog, self.loading_dialog = self.loading_dialog, None
                try:
                    dialog.rejected.disconnect(self.cancel_update_check)
                except RuntimeError:
                    pass
                dialog.close()
                dialog.deleteLater()
        except:
            pass  # Dialog might already be destroyed
    
    def show_packages(self):
        """The Update Manager on its Packages tab; it opens without release data too (offline)."""
        self._open_packages_tab = True
        self.show_update_dialog(packages=True)

    @Slot(object)
    def _on_packages_changed(self, result):
        """An install or removal finished: the main window re-runs its feature probes (manga, QA truncation)."""
        handler = getattr(self.main_gui, '_on_runtime_packages_changed', None)
        if callable(handler):
            try:
                handler(result)
            except Exception as exc:
                print(f"[DEBUG] Package change handler failed: {exc}")

    def show_update_dialog(self, packages=False):
        """Show update dialog (for updates or version history)"""
        print("[DEBUG] show_update_dialog called")

        if not packages and not self.latest_release and not self.all_releases:
            # Empty history must never start requests on the Qt GUI thread.
            self.check_for_updates_async(silent=False, force_show=True)
            return

        # Set appropriate title
        if self.update_available:
            title = "Update Available"
        else:
            title = "Version History"
        
        print(f"[DEBUG] Creating update dialog with title: {title}")
        
        # Use existing QApplication instance - never create a new one
        app = QApplication.instance()
        if not app:
            print("[ERROR] No QApplication instance found - update dialog cannot be shown")
            return
        
        # Determine parent window - prefer Other Settings dialog
        from PySide6.QtWidgets import QWidget
        reference_widget = None
        try:
            # Prefer use other_settings_dialog if it exists and is visible
            if hasattr(self, 'main_gui') and hasattr(self.main_gui, '_other_settings_dialog'):
                osd = self.main_gui._other_settings_dialog
                if osd and isinstance(osd, QWidget) and osd.isVisible():
                    reference_widget = osd
            if not reference_widget:
                # Check if there's an active modal widget (e.g., Other Settings dialog)
                reference_widget = app.activeModalWidget()
            if not reference_widget:
                # Fall back to active window
                reference_widget = app.activeWindow()
            if not reference_widget:
                # Fall back to main GUI if it's a proper QWidget
                if hasattr(self.dialog, 'show') and isinstance(self.dialog, QWidget):
                    reference_widget = self.dialog
        except Exception:
            if hasattr(self.dialog, 'show') and isinstance(self.dialog, QWidget):
                reference_widget = self.dialog
        
        # Create dialog with parent to prevent it from minimizing the parent
        dialog = QDialog(reference_widget)
        dialog.setWindowTitle(title)
        dialog.setModal(False)  # Non-modal so it doesn't block other windows
        
        # Apply dark theme styling to fix white background
        dialog.setStyleSheet("""
            QDialog {
                background-color: #1e1e1e;
                color: white;
            }
            QWidget {
                background-color: #1e1e1e;
                color: white;
            }
            QLabel {
                color: white;
                background-color: transparent;
            }
        """)
        
        print(f"[DEBUG] Dialog created successfully with dark theme")
        
        # Get screen dimensions and calculate size
        screen = (reference_widget.screen() if reference_widget else app.primaryScreen()).availableGeometry()
        dialog_width = min(screen.width() - 40, max(1000, int(screen.width() * 0.55)))
        dialog_height = min(screen.height() - 40, max(720, int(screen.height() * 0.82)))
        dialog.resize(dialog_width, dialog_height)
        
        # Set icon if available
        icon_path = os.path.join(self.base_dir, 'halgakos.ico')
        if os.path.exists(icon_path):
            dialog.setWindowIcon(QIcon(icon_path))
        
        # Apply additional widget styling (radio buttons, group boxes, tabs)
        dialog.setStyleSheet(dialog.styleSheet() + """
            QRadioButton {
                color: white;
                spacing: 6px;
            }
            QRadioButton::indicator {
                width: 14px;
                height: 14px;
                border: 1px solid #5a9fd4;
                border-radius: 7px;
                background-color: #2d2d2d;
            }
            QRadioButton::indicator:hover {
                border: 1px solid #7ab8e8;
                background-color: #3d3d3d;
            }
            QRadioButton::indicator:checked {
                background-color: #5a9fd4;
                border: 1px solid #5a9fd4;
            }
            QRadioButton::indicator:checked:hover {
                background-color: #7ab8e8;
                border: 1px solid #7ab8e8;
            }
            QRadioButton::indicator:disabled {
                border: 1px solid #555555;
                background-color: #1e1e1e;
            }
            QRadioButton::indicator:checked:disabled {
                background-color: #5a9fd4;
                border: 1px solid #5a9fd4;
            }
            QGroupBox {
                color: white;
                border: 1px solid #555555;
                border-radius: 4px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 10px;
                padding: 0 5px;
                color: #5a9fd4;
                font-weight: bold;
            }
            QTabWidget {
                background-color: #1b1b1b;
            }
            QTabWidget::pane {
                border: 1px solid #5a9fd4;
                border-radius: 6px;
                top: 12px;
                background-color: #111111;
            }
            QTabWidget::tab-bar {
                alignment: center;
            }
            QTabBar::tab {
                background: #2b2b2b;
                color: #cfcfcf;
                padding: 6px 14px;
                border: 1px solid #3d3d3d;
                border-bottom: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 4px;
                min-width: 70px;
                font-weight: 600;
            }
            QTabBar::tab:!selected {
                margin-top: 4px;
                color: #9fa6b2;
                background: #1f1f1f;
            }
            QTabBar::tab:hover {
                background: #3a3a3a;
                color: white;
                border-color: #5a9fd4;
            }
            QTabBar::tab:selected {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                             stop:0 #65b0ff, stop:1 #3c7dd9);
                color: white;
                border-color: #5a9fd4;
            }
            QTabBar::tab:disabled {
                color: #555555;
            }
        """)
        
        # Populate content
        self._populate_update_dialog(dialog, reference_widget)

    def _populate_update_dialog(self, dialog, reference_widget=None):
        """Populate the update dialog content"""
        # Main layout
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(10)
        
        # Title row with Halgakos icons (72x72 logical)
        title_container = QWidget()
        title_layout = QHBoxLayout(title_container)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(14)
        title_layout.setAlignment(Qt.AlignCenter)

        left_pm = self._load_halgakos_pixmap(72)
        left_icon = QLabel()
        if left_pm:
            left_icon.setPixmap(left_pm)
            left_icon.setFixedSize(72, 72)
        left_icon.setAlignment(Qt.AlignCenter)
        title_layout.addWidget(left_icon, 0, Qt.AlignVCenter)

        title_label = QLabel(dialog.windowTitle())
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        title_layout.addWidget(title_label, 0, Qt.AlignVCenter)

        right_pm = self._load_halgakos_pixmap(72)
        right_icon = QLabel()
        if right_pm:
            right_icon.setPixmap(right_pm)
            right_icon.setFixedSize(72, 72)
        right_icon.setAlignment(Qt.AlignCenter)
        title_layout.addWidget(right_icon, 0, Qt.AlignVCenter)

        main_layout.addWidget(title_container)
        # Initialize selected_asset to None
        self.selected_asset = None
        
        # Version info
        version_group = QGroupBox("Version Information")
        version_layout = QVBoxLayout()
        version_layout.setContentsMargins(10, 10, 10, 10)
        
        current_label = QLabel(f"Current Version: {self.CURRENT_VERSION}")
        version_layout.addWidget(current_label)
        
        if self.latest_release:
            latest_version = self.latest_release['tag_name']
            if self.update_available:
                latest_label = QLabel(f"Latest Version: {latest_version}")
                latest_font = QFont()
                latest_font.setBold(True)
                latest_font.setPointSize(10)
                latest_label.setFont(latest_font)
                version_layout.addWidget(latest_label)
            else:
                latest_label = QLabel(f"Latest Version: {latest_version} ✓ You are up to date!")
                latest_font = QFont()
                latest_font.setBold(True)
                latest_font.setPointSize(10)
                latest_label.setFont(latest_font)
                latest_label.setStyleSheet("color: green;")
                version_layout.addWidget(latest_label)
        
        version_group.setLayout(version_layout)
        main_layout.addWidget(version_group)
        
        # ALWAYS show asset selection when we have the first release data (current or latest)
        release_to_check = self.latest_release or (self.all_releases[0] if self.all_releases else None)
        
        if release_to_check:
            # Get downloadable files from the first/latest release (.exe for Windows, .dmg for macOS)
            all_installable = [a for a in release_to_check.get('assets', [])
                               if self._offered_asset_name(a['name'])
                               and self._eligible_update_asset(a)]

            # Partition into same-platform and cross-platform assets
            current_platform = self._detect_platform()
            current_arch = self._detect_arch()
            native_assets = [a for a in all_installable
                             if self._asset_platform(a['name']) == current_platform]
            cross_assets  = [a for a in all_installable
                             if self._asset_platform(a['name']) != current_platform]
            # Show native first, then cross-platform (disabled)
            exe_assets = native_assets  # only native are selectable
            
            print(f"[DEBUG] Found {len(all_installable)} downloadable files "
                  f"({len(native_assets)} native {current_platform}, "
                  f"{len(cross_assets)} cross-platform) "
                  f"in release {release_to_check.get('tag_name')}")
            
            # Show selection UI if there are downloadable files
            if all_installable:
                # Determine the title based on whether there are multiple variants
                if len(exe_assets) > 1:
                    frame_title = "Select Version to Download"
                else:
                    frame_title = "Available Download"
                
                asset_group = QGroupBox(frame_title)
                asset_group.setObjectName("asset_group")
                asset_layout = QGridLayout()
                asset_layout.setContentsMargins(10, 10, 10, 10)
                asset_layout.setHorizontalSpacing(24)
                asset_layout.setColumnStretch(0, 1)
                asset_layout.setColumnStretch(1, 1)
                
                # The default choice (update_core): this build's variant on this platform/CPU, else the first
                default_asset = self._pick_update_asset(release_to_check)
                if len(all_installable) > 1:
                    # Multiple files - show radio buttons to choose
                    self.asset_button_group = QButtonGroup()

                    for i, asset in enumerate(all_installable):
                        filename = asset['name']
                        size_mb = asset['size'] / (1024 * 1024)
                        asset_plat = self._asset_platform(filename)
                        asset_arch = self._asset_arch(filename)
                        is_native = (asset_plat == current_platform)
                        is_native_arch = (
                            is_native and
                            (current_arch == 'unknown' or asset_arch == 'unknown' or asset_arch == current_arch)
                        )
                        
                        # Identify variant type from filename keywords (update_core: Linux Z_ zips too)
                        variant_type = self._asset_variant(filename)

                        # Mark if this matches current running build (variant + platform)
                        is_current = (
                            is_native_arch and
                            variant_type.replace(' (Manga)', '').replace(' ', '') ==
                            self._build_variant.replace(' ', '')
                        )
                        current_tag = " ✓ (current)" if is_current else ""

                        # Add platform indicator
                        if asset_plat == 'macos':
                            if asset_arch == 'x64':
                                platform_tag = " [macOS Intel]"
                            elif asset_arch == 'arm64':
                                platform_tag = " [macOS ARM]"
                            else:
                                platform_tag = " [macOS]"
                        elif asset_plat == 'linux':
                            platform_tag = " [Linux]"
                        elif asset_plat == 'windows' and current_platform != 'windows':
                            platform_tag = " [Windows]"
                        else:
                            platform_tag = ""

                        variant_label = f"{variant_type}{current_tag}{platform_tag} — {size_mb:.1f} MB"
                        
                        rb = QRadioButton(variant_label)
                        rb.setToolTip(filename)
                        rb.setProperty("asset_index", i)
                        self.asset_button_group.addButton(rb, i)
                        asset_layout.addWidget(rb, i // 2, i % 2)

                        # Disable cross-platform assets so user can't accidentally select them
                        if not is_native:
                            rb.setEnabled(False)
                            rb.setToolTip(f"{filename}\nThis build is for {asset_plat.replace('macos','macOS').replace('windows','Windows').replace('linux','Linux')} — not your current platform")
                        elif not is_native_arch:
                            rb.setEnabled(False)
                            rb.setToolTip(f"{filename}\nThis build is for {asset_arch}; your current architecture is {current_arch}.")
                        
                        # Auto-select: exact variant match on current platform wins;
                        # otherwise first native asset is the default
                        if asset is default_asset:
                            rb.setChecked(True)
                            self.selected_asset = asset
                    
                    # Add listener for selection changes
                    def on_asset_change(button_id):
                        self.selected_asset = all_installable[button_id]
                    
                    self.asset_button_group.idClicked.connect(on_asset_change)
                else:
                    # Only one installable file - just show it and set it as selected
                    asset = all_installable[0]
                    self.selected_asset = default_asset
                    filename = asset['name']
                    size_mb = asset['size'] / (1024 * 1024)
                    asset_label = QLabel(f"{filename} ({size_mb:.1f} MB)")
                    asset_label.setWordWrap(True)
                    asset_layout.addWidget(asset_label, 0, 0, 1, 2)
                
                asset_group.setLayout(asset_layout)
                main_layout.addWidget(asset_group)
        
        rejected = [a for a in (release_to_check or {}).get('assets', []) if a.get('_verification_error')]
        if rejected:
            verification_label = QLabel("Some downloads are blocked because their SHA-256 metadata is missing or invalid. "
                                        "See the release page for details.")
            verification_label.setWordWrap(True)
            main_layout.addWidget(verification_label)

        # Create tab widget for version history
        tab_widget = QTabWidget()
        tab_widget.setMinimumHeight(300)

        date_label = QLabel()
        date_label.setObjectName("release_date_label")
        date_font = QFont()
        date_font.setItalic(True)
        date_font.setPointSize(9)
        date_label.setFont(date_font)
        date_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        date_label.setContentsMargins(12, 0, 8, 0)
        tab_widget.setCornerWidget(date_label, Qt.TopRightCorner)
        
        # Add tabs for different versions
        if self.all_releases:
            for i, release in enumerate(self.all_releases[:5]):  # Show up to 5 versions
                version_tag = release['tag_name']
                version_num = version_tag.lstrip('v')
                is_current = version_num == self.CURRENT_VERSION
                is_latest = i == 0
                
                # Create tab label
                tab_label = version_tag
                if is_current and is_latest:
                    tab_label += " (Current)"
                elif is_current:
                    tab_label += " (Current)"
                elif is_latest:
                    tab_label += " (Latest)"
                
                # Create widget for this version
                tab_widget_container = QWidget()
                tab_layout = QVBoxLayout(tab_widget_container)
                tab_layout.setContentsMargins(10, 10, 10, 10)
                
                tab_widget_container.setProperty("release_date", (release.get('published_at') or '')[:10])
                
                # Create text widget for release notes
                notes_text = ReleaseNotesBrowser()
                notes_text.setReadOnly(True)
                notes_text.setMinimumHeight(200)
                
                # Format and insert release notes with markdown support
                release_notes = release.get('body', 'No release notes available')
                notes_text.document().setBaseUrl(QUrl(release.get('html_url', '')))
                self.format_markdown_to_qt(notes_text, release_notes)
                
                tab_layout.addWidget(notes_text)
                tab_widget.addTab(tab_widget_container, tab_label)
        else:
            # Fallback to simple display if no releases fetched
            tab_widget_container = QWidget()
            tab_layout = QVBoxLayout(tab_widget_container)
            tab_layout.setContentsMargins(10, 10, 10, 10)
            
            notes_text = ReleaseNotesBrowser()
            notes_text.setReadOnly(True)
            notes_text.setMinimumHeight(200)
            
            if self.latest_release:
                tab_widget_container.setProperty("release_date", (self.latest_release.get('published_at') or '')[:10])
                release_notes = self.latest_release.get('body', 'No release notes available')
                notes_text.document().setBaseUrl(QUrl(self.latest_release.get('html_url', '')))
                self.format_markdown_to_qt(notes_text, release_notes)
            else:
                notes_text.setPlainText('Unable to fetch release notes.')
            
            tab_layout.addWidget(notes_text)
            tab_widget.addTab(tab_widget_container, "Release Notes")
        
        def update_release_date(index):
            page = tab_widget.widget(index)
            date = page.property("release_date") if page is not None else ''
            date_label.setText(f"Released: {date}" if date else '')
            date_label.setVisible(bool(date))

        # Packages (runtime_packages): install or remove the optional parts of the app (manga, PyTorch, GPU...)
        packages_index = -1
        try:
            self.packages_panel = PackagesPanel(parent=tab_widget)
            self.packages_panel.changed.connect(self._on_packages_changed)
            packages_index = tab_widget.addTab(self.packages_panel, PACKAGES_TAB_TITLE)
        except Exception as exc:
            print(f"[DEBUG] Packages tab unavailable: {exc}")
        if self._open_packages_tab and packages_index >= 0:
            tab_widget.setCurrentIndex(packages_index)
        self._open_packages_tab = False

        tab_widget.currentChanged.connect(update_release_date)
        update_release_date(tab_widget.currentIndex())
        main_layout.addWidget(tab_widget, 1)
        
        # Download progress (initially hidden)
        self.progress_widget = QWidget()
        progress_layout = QVBoxLayout(self.progress_widget)
        progress_layout.setContentsMargins(0, 10, 0, 10)
        
        self.progress_label = QLabel("")
        progress_layout.addWidget(self.progress_label)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setTextVisible(True)
        progress_layout.addWidget(self.progress_bar)
        
        # Add status label for download details
        self.status_label = QLabel("")
        status_font = QFont()
        status_font.setPointSize(8)
        self.status_label.setFont(status_font)
        progress_layout.addWidget(self.status_label)
        
        # Add cancel button (hidden until download starts)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setVisible(False)
        progress_layout.addWidget(self.cancel_btn)
        
        # Hide progress initially
        self.progress_widget.setVisible(False)
        
        # Add progress widget to layout (hidden initially)
        main_layout.addWidget(self.progress_widget)
        
        # Buttons
        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)
        
        def start_download():
            if not self.selected_asset:
                msg = QMessageBox(dialog)
                msg.setIcon(QMessageBox.Warning)
                msg.setWindowTitle("No File Selected")
                msg.setText("Please select a version to download.")
                msg.exec()
                return
            
            # Show progress and enable Cancel
            self.progress_widget.setVisible(True)
            self.cancel_btn.setVisible(True)
            self.cancel_btn.setEnabled(True)
            
            # Disable only the download button and asset selector
            try:
                btn = dialog.findChild(QPushButton, "update_download_btn")
                if btn:
                    btn.setEnabled(False)
                asset_box = dialog.findChild(QGroupBox, "asset_group")
                if asset_box:
                    asset_box.setEnabled(False)
            except Exception:
                pass
            
            # Reset progress
            self.progress_bar.setRange(0, 0)  # indeterminate until we know size
            self.progress_bar.setValue(0)
            self.progress_label.setText("Connecting to the update service...")
            self.status_label.setText("")
            self.download_progress = 0

            # Wire up cancel behavior (connected after worker is created inside download_update)
            try:
                self.cancel_btn.clicked.disconnect()
            except Exception:
                pass

            # Start download using Qt thread worker (signals/slots)
            try:
                self.download_update(dialog)
            except Exception as e:
                msg = QMessageBox(dialog)
                msg.setIcon(QMessageBox.Critical)
                msg.setWindowTitle("Download Error")
                msg.setText(str(e))
                msg.exec()
                self.cancel_btn.setVisible(False)
        
        # Always show download button if we have exe files
        has_exe_files = self.selected_asset is not None
        
        if self.update_available and has_exe_files:
            # Show update-specific buttons
            download_btn = QPushButton("Download Update")
            download_btn.setObjectName("update_download_btn")
            download_btn.setMinimumHeight(35)
            download_btn.clicked.connect(start_download)
            download_btn.setStyleSheet("""
                QPushButton {
                    background-color: #28a745;
                    color: white;
                    padding: 8px 20px;
                    font-size: 11pt;
                    font-weight: bold;
                    border-radius: 4px;
                }
                QPushButton:hover { background-color: #218838; }
            """)
            button_layout.addWidget(download_btn)
            
            remind_btn = QPushButton("Remind Me Later")
            remind_btn.setMinimumHeight(35)
            remind_btn.clicked.connect(dialog.close)
            remind_btn.setStyleSheet("""
                QPushButton {
                    background-color: #6c757d;
                    color: white;
                    padding: 8px 20px;
                    font-size: 11pt;
                    font-weight: bold;
                    border-radius: 4px;
                }
                QPushButton:hover { background-color: #5a6268; }
            """)
            button_layout.addWidget(remind_btn)
            
            skip_btn = QPushButton("Skip This Version")
            skip_btn.setMinimumHeight(35)
            skip_btn.clicked.connect(lambda: self.skip_version(dialog))
            skip_btn.setStyleSheet("""
                QPushButton {
                    background-color: transparent;
                    color: #007bff;
                    padding: 8px 20px;
                    font-size: 11pt;
                    border: none;
                    text-decoration: underline;
                }
                QPushButton:hover { color: #0056b3; }
            """)
            button_layout.addWidget(skip_btn)
        elif has_exe_files:
            # We're up to date but have downloadable files
            # Check if there are multiple downloadable files
            release_to_check = self.latest_release or (self.all_releases[0] if self.all_releases else None)
            exe_count = self._download_choice_count(release_to_check)
            
            if exe_count > 1:
                # Multiple versions available
                download_btn = QPushButton("Download Different Path")
                download_btn.setObjectName("update_download_btn")
                download_btn.setStyleSheet("""
                    QPushButton {
                        background-color: #17a2b8;
                        color: white;
                        padding: 8px 20px;
                        font-size: 11pt;
                        font-weight: bold;
                        border-radius: 4px;
                    }
                    QPushButton:hover { background-color: #117a8b; }
                """)
            else:
                # Single version available
                download_btn = QPushButton("Re-download")
                download_btn.setObjectName("update_download_btn")
                download_btn.setStyleSheet("""
                    QPushButton {
                        background-color: #6c757d;
                        color: white;
                        padding: 8px 20px;
                        font-size: 11pt;
                        font-weight: bold;
                        border-radius: 4px;
                    }
                    QPushButton:hover { background-color: #5a6268; }
                """)
            download_btn.setMinimumHeight(35)
            download_btn.clicked.connect(start_download)
            button_layout.addWidget(download_btn)
            
            close_btn = QPushButton("Close")
            close_btn.setMinimumHeight(35)
            close_btn.clicked.connect(dialog.close)
            close_btn.setStyleSheet("""
                QPushButton {
                    background-color: #6c757d;
                    color: white;
                    padding: 8px 20px;
                    font-size: 11pt;
                    font-weight: bold;
                    border-radius: 4px;
                }
                QPushButton:hover { background-color: #5a6268; }
            """)
            button_layout.addWidget(close_btn)
        else:
            # No downloadable files
            close_btn = QPushButton("Close")
            close_btn.setMinimumHeight(35)
            close_btn.clicked.connect(dialog.close)
            close_btn.setStyleSheet("""
                QPushButton {
                    background-color: #007bff;
                    color: white;
                    padding: 8px 20px;
                    font-size: 11pt;
                    font-weight: bold;
                    border-radius: 4px;
                }
                QPushButton:hover { background-color: #0056b3; }
            """)
            button_layout.addWidget(close_btn)
        
        # Add "View All Releases" link button
        def open_releases_page():
            import webbrowser
            webbrowser.open((self.latest_release or {}).get('html_url') or "https://github.com/Shirochi-stack/Glossarion/releases")
        
        view_releases_btn = QPushButton("View All Releases")
        view_releases_btn.setMinimumHeight(35)
        view_releases_btn.clicked.connect(open_releases_page)
        view_releases_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #007bff;
                padding: 8px 20px;
                font-size: 11pt;
                border: none;
                text-decoration: underline;
            }
            QPushButton:hover { color: #0056b3; }
        """)
        button_layout.addStretch()
        button_layout.addWidget(view_releases_btn)
        
        # Add button layout to main layout
        main_layout.addLayout(button_layout)
        
        # Set dialog layout
        dialog.setLayout(main_layout)
        
        # Show dialog first so frame geometry is accurate
        dialog.show()
        
        # Position dialog after showing for accurate centering (includes window decorations)
        def center_dialog():
            if reference_widget:
                # Center the dialog on the reference widget
                reference_geometry = reference_widget.geometry()
                dialog_frame = dialog.frameGeometry()
                center_point = reference_geometry.center()
                dialog_frame.moveCenter(center_point)
                dialog.move(dialog_frame.topLeft())
            else:
                # Center on screen
                screen_geometry = app.primaryScreen().geometry()
                dialog_frame = dialog.frameGeometry()
                screen_center = screen_geometry.center()
                dialog_frame.moveCenter(screen_center)
                dialog.move(dialog_frame.topLeft())
        
        # Use QTimer to ensure window is fully shown before centering
        QTimer.singleShot(0, center_dialog)
        
        # Keep reference to prevent garbage collection
        self._update_dialog = dialog
    
    def skip_version(self, dialog):
        """Mark this version as skipped and close dialog"""
        if not self.latest_release:
            dialog.close()
            return
        
        version_tag = self._skip_latest_version()
        
        # Close dialog
        dialog.close()
        
        # Show confirmation
        msg = QMessageBox(self.dialog if hasattr(self.dialog, 'show') else None)
        msg.setIcon(QMessageBox.Information)
        msg.setWindowTitle("Version Skipped")
        msg.setText(f"Version {version_tag} will be skipped in future update checks.\n"
                   "You can manually check for updates from the Help menu.")
        msg.exec()
    
    @Slot(int, float, float)
    def _on_download_progress(self, p: int, downloaded_mb: float, total_mb: float):
        # Reset watchdog on progress
        try:
            if hasattr(self, '_download_watchdog') and self._download_watchdog:
                self._download_watchdog.start()
        except Exception:
            pass
        """Update progress UI from worker signals"""
        try:
            if p >= 0:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(p)
                self.progress_label.setText(f"Downloading update... {p}%")
                self.status_label.setText(f"{downloaded_mb:.1f} MB / {total_mb:.1f} MB")
            else:
                # Unknown total size; show indeterminate bar with byte counter
                self.progress_bar.setRange(0, 0)
                self.progress_label.setText("Downloading update...")
                self.status_label.setText(f"{downloaded_mb:.1f} MB downloaded")
        except Exception:
            pass

    def _show_download_error(self, dialog, error_msg: str):
        # Stop watchdog
        try:
            if hasattr(self, '_download_watchdog') and self._download_watchdog:
                self._download_watchdog.stop()
        except Exception:
            pass
        # Re-enable buttons on error and reset UI
        try:
            for btn in dialog.findChildren(QPushButton):
                btn.setEnabled(True)
            if hasattr(self, 'cancel_btn'):
                self.cancel_btn.setVisible(False)
                self.cancel_btn.setEnabled(True)
            # Reset progress UI
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_label.setText("")
            self.status_label.setText("")
        except Exception:
            pass
        msg = QMessageBox(dialog)
        msg.setIcon(QMessageBox.Critical)
        msg.setWindowTitle("Download Failed")
        msg.setText(error_msg)
        msg.exec()

    def _update_download_path(self, asset):
        """Where a release file is downloaded: beside the running executable (frozen; ``.new`` when the name is
        the running file's own), else in the app folder."""
        current_exe = sys.executable if getattr(sys, 'frozen', False) else None
        directory = os.path.dirname(current_exe) if current_exe else self.base_dir
        path = os.path.join(directory, asset['name'])
        if current_exe and os.path.normcase(os.path.abspath(path)) == os.path.normcase(os.path.abspath(current_exe)):
            path += '.new'
        return path

    def download_update(self, dialog):
        """Download and verify in a background thread; only verified bytes reach install."""
        if getattr(self, 'download_thread', None) and self.download_thread.is_alive():
            return
        asset = self.selected_asset
        release = self.latest_release
        if not asset or not release or not self._compatible_update_asset(asset):
            self._show_download_error(dialog, "Select a file for this platform and architecture.")
            return
        if not self._eligible_update_asset(asset):
            self._show_download_error(dialog, "Update must be a Glossarion installer listed in the release. "
                                             + asset.get('_verification_error', ''))
            return
        path = self._update_download_path(asset)
        self._current_download_path = path
        self._verified_download_asset = None
        self._download_cancelled = False
        self._cancel_handled = False
        self._current_dialog = dialog
        # Repeated attempts must not accumulate completion/install callbacks.
        for signal in (self._download_progress_signal, self._download_complete_signal,
                       self._download_error_signal, self._download_cancelled_signal):
            try:
                signal.disconnect()
            except RuntimeError:
                pass
        self._download_progress_signal.connect(self._on_download_progress)
        self._download_complete_signal.connect(lambda fp: self.download_complete(dialog, fp))
        self._download_error_signal.connect(lambda message: self._show_download_error(dialog, message))
        self._download_cancelled_signal.connect(lambda: self._on_download_cancelled(dialog))
        self.progress_bar.setRange(0, 0)
        self.progress_label.setText("Checking SHA-256 metadata and connecting...")
        self.status_label.setText("")
        # Immutable copies keep UI selection/history changes out of the active attempt.
        asset = dict(asset)
        release = {**release, 'assets': [dict(a) for a in release.get('assets', [])]}
        def run():
            try:
                self._verified_download_asset = self._download_verified_update(
                    asset, release, path, self._download_progress_signal.emit,
                    lambda: self._download_cancelled)
                if self._download_cancelled:
                    self._download_cancelled_signal.emit()
                else:
                    self._download_complete_signal.emit(path)
            except UpdateCancelled:
                self._download_cancelled_signal.emit()
            except Exception as exc:
                self._download_error_signal.emit(str(exc))
        self.download_thread = threading.Thread(target=run, daemon=True)
        if hasattr(self, 'cancel_btn') and self.cancel_btn:
            try:
                self.cancel_btn.clicked.disconnect()
            except RuntimeError:
                pass
            self.cancel_btn.clicked.connect(lambda: (self.cancel_btn.setEnabled(False),
                                                     setattr(self, '_download_cancelled', True)))
        self.download_thread.start()

    def _on_download_timeout(self, dialog):
        try:
            # Try cancel on either backend
            if hasattr(self, 'qt_downloader') and self.qt_downloader:
                self.qt_downloader.cancel()
            if hasattr(self, 'download_worker') and self.download_worker:
                self.download_worker.cancel()
        except Exception:
            pass
        self._show_download_error(dialog, "Connection timed out. No data received.")

    def _on_qtnetwork_error(self, dialog, code, message: str):
        # Handle Qt network errors; treat cancellation gracefully
        try:
            if int(code) == int(QNetworkReply.OperationCanceledError):
                if getattr(self, '_cancel_handled', False):
                    return
                self._on_download_cancelled(dialog)
                return
        except Exception:
            pass
        self._show_download_error(dialog, message)

    def _on_download_cancelled(self, dialog):
        # Gracefully handle user-cancelled download
        self._cancel_handled = True
        try:
            if hasattr(self, '_download_watchdog') and self._download_watchdog:
                self._download_watchdog.stop()
        except Exception:
            pass
        # Attempt to delete any partial file leftover
        try:
            if hasattr(self, '_current_download_path') and self._current_download_path and os.path.exists(self._current_download_path):
                os.remove(self._current_download_path)
        except Exception:
            pass
        try:
            # Reset progress UI and controls
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_label.setText("Cancelled")
            self.status_label.setText("")
            if hasattr(self, 'cancel_btn'):
                self.cancel_btn.setVisible(False)
                self.cancel_btn.setEnabled(True)
            # Re-enable controls
            btn = dialog.findChild(QPushButton, "update_download_btn")
            if btn:
                btn.setEnabled(True)
            asset_box = dialog.findChild(QGroupBox, "asset_group")
            if asset_box:
                asset_box.setEnabled(True)
        except Exception:
            pass

    def download_complete(self, dialog, file_path):
        """Handle completed download"""
        try:
            if hasattr(self, '_download_watchdog') and self._download_watchdog:
                self._download_watchdog.stop()
        except Exception:
            pass
        try:
            if hasattr(self, 'cancel_btn'):
                self.cancel_btn.setVisible(False)
                self.cancel_btn.setEnabled(True)
        except Exception:
            pass
        
        if self._download_cancelled:
            self._on_download_cancelled(dialog)
            return
        if not getattr(self, '_verified_download_asset', None):
            self._show_download_error(dialog, "SHA-256 verification is required before installation.")
            return
        dialog.close()
        
        # Proceed directly to install (no confirmation prompt — clicking
        # "Download Update" already expressed intent, and declining leaves
        # orphan .exe / .exe.new files in the directory).
        self.install_update(file_path)
    
    def _download_choice_count(self, release):
        """How many files the up-to-date dialog's download button chooses from ("Download Different Path"
        when more than one): .exe/.dmg files as before on Windows and macOS; on Linux this platform's
        installable files (the Z_ zips, .deb, .AppImage, .tar.gz), never a Flet Mini file."""
        assets = (release or {}).get('assets', [])
        if self._detect_platform() == 'linux':
            return len([a for a in assets if self._installable_asset_name(a['name'])
                        and self._asset_platform(a['name']) == 'linux'])
        if self._running_variant() == 'Base':   # a folder (Base) app is offered its own zip only
            return len([a for a in assets if self._offered_asset_name(a['name'])])
        # the setup installer (B_Glossarion_Setup_*.exe, earlier S_Glossarion_Setup_*.exe) is no update file, so it is not a choice either
        return len([a for a in assets if a['name'].lower().endswith(('.exe', '.dmg'))
                    and self._installable_asset_name(a['name'])])

    def _install_linux_update(self, update_file):
        """Frozen Linux build: the verified Z_Glossarion*_Linux.zip holds the new onefile binary of the same
        variant. update_core stages it next to the running one and writes the hand-off script; it runs
        detached once this process exits (replace, chmod +x kept, remove the old binary, start the new one)."""
        import subprocess
        plan = self._linux_update_plan(update_file, sys.executable, os.getpid())
        self.main_gui.save_config(show_message=False)
        # Without the onefile's LD_LIBRARY_PATH (its _MEI folder is about to go) and with a fresh extraction
        restart_env = frozen_child_env()
        proc = subprocess.Popen(
            handoff_command('linux', plan['script_path']),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, close_fds=True, env=restart_env,
        )
        print(f"[DEBUG] Linux update hand-off {plan['script_path']} (PID {proc.pid}) will start {plan['launch']}")
        os._exit(0)

    def _install_base_update(self, update_file):
        """Frozen Windows folder (Base) build: the verified Glossarion_v<ver>.zip replaces the program files of this app folder
        (packages and config.json stay). update_core stages it and writes the hand-off script; it runs detached
        once this process exits (swap each entry, remove the old exe and the zip, start the new exe). The
        installed packages the new release's manifest changed show as "Update" in the Packages tab on the next start."""
        import subprocess
        plan = self._base_update_plan(update_file, sys.executable, os.getpid())
        # the new exe has another name (it carries the version): keep the setup installer's record and shortcuts working
        self._repoint_setup_install(os.path.dirname(os.path.abspath(sys.executable)), plan['target'],
                                    os.path.basename(update_file))
        self.main_gui.save_config(show_message=False)
        subprocess.Popen(
            handoff_command('windows', plan['script_path']),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=0x00000008 | 0x00000200 | 0x08000000,   # DETACHED_PROCESS | NEW_PROCESS_GROUP | NO_WINDOW
            env=frozen_child_env(),
        )
        print(f"[DEBUG] Base update hand-off {plan['script_path']} will start {plan['launch']}")
        os._exit(0)

    def install_update(self, update_file):
        """Launch the update installer and exit current app"""
        try:
            self._start_install(update_file)
        except Exception as e:
            msg = QMessageBox(self.dialog if hasattr(self.dialog, 'show') else None)
            msg.setIcon(QMessageBox.Critical)
            msg.setWindowTitle("Installation Error")
            msg.setText(f"Could not start update process:\n{str(e)}")
            msg.exec()

    def _start_install(self, update_file):
        """Re-verify the download, start the hand-off and exit (frozen Windows / Linux); macOS and other
        packages are opened for manual installation and this returns. Raises on any failure."""
        self._verify_downloaded_update(update_file, getattr(self, '_verified_download_asset', None))
        if (self._detect_platform() == 'linux' and getattr(sys, 'frozen', False)
                and update_file.lower().endswith('.zip')):
            self._install_linux_update(update_file)
            return
        if (self._detect_platform() == 'windows' and getattr(sys, 'frozen', False)
                and self._is_base_zip(update_file) and self._running_variant() == 'Base'):
            self._install_base_update(update_file)
            return
        if self._detect_platform() != 'windows':
            # Existing packages are opened for manual installation; never run a Windows
            # replacement batch or delete the running app on macOS/Linux.
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(update_file)):
                raise ValueError("Cannot open the verified package. Install it manually from: " + update_file)
            return
        # Save current state/config if needed
        self.main_gui.save_config(show_message=False)
        
        # The updated program outlives this process. Force a new onefile
        # extraction instead of borrowing our soon-to-be-deleted _MEIPASS.
        # Set the public flag on a child-only copy; leave PATH and the
        # parent/build environment untouched, and let PyInstaller reset
        # its own private _PYI_* variables.
        restart_env = os.environ.copy()
        restart_env['PYINSTALLER_RESET_ENVIRONMENT'] = '1'

        # Get current executable path
        if getattr(sys, 'frozen', False):
            current_exe = sys.executable
            current_dir = os.path.dirname(current_exe)
            
            # Create a batch file to handle the update
            # Note: uses ping instead of timeout for compatibility
            # with CREATE_NO_WINDOW (timeout requires console input)
            batch_content, launch_path = _windows_update_script(current_exe, update_file)
            batch_path = os.path.join(current_dir, "update_glossarion.bat")
            with open(batch_path, 'w') as f:
                f.write(batch_content)
            
            # Run the batch file detached from this process so it
            # survives our exit.  Redirect all handles to DEVNULL
            # (close_fds=True conflicts with creationflags on Windows
            # and silently fails to spawn).
            import subprocess
            DETACHED_PROCESS = 0x00000008
            CREATE_NEW_PROCESS_GROUP = 0x00000200
            CREATE_NO_WINDOW = 0x08000000
            proc = subprocess.Popen(
                ['cmd.exe', '/c', batch_path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
                env=restart_env,
            )
            
            print(f"[DEBUG] Update batch file created: {batch_path}")
            print(f"[DEBUG] Batch process PID: {proc.pid}")
            print(f"[DEBUG] Current executable: {current_exe}")
            print(f"[DEBUG] Will start: {launch_path}")
        else:
            # Running as script, just start the new exe
            import subprocess
            subprocess.Popen([update_file], env=restart_env)
        
        # Hard-exit so QApplication cleanup doesn't kill children.
        # os._exit skips atexit handlers and Python cleanup, which
        # is exactly what we want – the batch must outlive us.
        print("[DEBUG] Closing application for update...")
        try:
            self.main_gui.save_config(show_message=False)
        except Exception:
            pass
        os._exit(0)


# ---- runtime packages: the Update Manager's Packages tab and the manga panel's download screen ------------------
# Both are built on runtime_packages (GUI-free; shared with the Flet app and, by its words and ids, with the Rust
# app and the setup installer). Status, the package list and every download run on a worker thread. The words
# (questions, notes, the manga screen's texts) and the manga screen's list (runtime_packages.manga_needs) come from
# runtime_packages itself, so the Flet screens say the same.

PACKAGES_TAB_TITLE = "Packages"
PACKAGES_LOADING = "Checking packages…"
PACKAGES_REMOVING = "Removing…"
MANGA_GATE_LOAD_FAILED = "The manga packages are here, but manga translation could not load: {error}"
MANGA_OPTIONS_BUTTON = "Manga Options"
MANGA_NEEDS_DOWNLOADS_TIP = "Manga needs a few downloads first."

_PACKAGE_STATE_COLORS = {"built_in": "#4caf50", "installed": "#4caf50", "missing": "#b0b0b0",
                         "unavailable": "#777777"}
_PACKAGE_RESTART_COLOR = "#e0a040"
_PACKAGE_ERROR_COLOR = "#ff6b6b"
_PACKAGE_OK_COLOR = "#4caf50"
_PACKAGES_STYLE = """
    QLabel#package_purpose { color: #a8a8a8; }
    QLabel#packages_folder { color: #8a8a8a; }
    QScrollArea { border: none; background: transparent; }
"""
_PACKAGE_BUTTON_STYLES = {
    "install": ("QPushButton { background-color: #28a745; color: white; padding: 5px 14px; font-weight: bold;"
                " border-radius: 4px; } QPushButton:hover { background-color: #218838; }"
                " QPushButton:disabled { background-color: #2f4a35; color: #8a8a8a; }"),
    "update": ("QPushButton { background-color: #3c7dd9; color: white; padding: 5px 14px; font-weight: bold;"
               " border-radius: 4px; } QPushButton:hover { background-color: #4b8ee6; }"
               " QPushButton:disabled { background-color: #2c3e55; color: #8a8a8a; }"),
    "remove": ("QPushButton { background-color: #6c757d; color: white; padding: 5px 14px; font-weight: bold;"
               " border-radius: 4px; } QPushButton:hover { background-color: #5a6268; }"
               " QPushButton:disabled { background-color: #3a3d40; color: #8a8a8a; }"),
}


def _packages_backend(backend=None):
    """``runtime_packages`` (tests pass a fake with the same names)."""
    if backend is not None:
        return backend
    import runtime_packages
    return runtime_packages


def _package_words():
    """The real ``runtime_packages`` (with a test backend too): the shared words and ``manga_needs``."""
    import runtime_packages
    return runtime_packages


def _package_error_text(error):
    """``str(error)`` is the text to show (runtime_packages' PackageError texts are written for the user)."""
    return str(error).strip() or type(error).__name__


def _was_cancelled(error):
    """A package (PackageCancelled) or model (verified_download.DownloadCancelled) download stopped by Cancel."""
    return type(error).__name__ in ("PackageCancelled", "DownloadCancelled")


def _widget_alive(widget):
    """False once Qt has deleted the widget (a package job can finish after its screen closed)."""
    try:
        import shiboken6
        return widget is not None and shiboken6.isValid(widget)
    except Exception:
        return widget is not None


class PackageJob(QObject):
    """One ``runtime_packages`` call on a worker thread. ``work(report, cancel)`` returns the result;
    ``report(value)`` sends progress (at most every 0.1 s, phase changes always). Results arrive on the GUI
    thread through the signals; a window closed meanwhile is ignored."""

    progress = Signal(object)
    succeeded = Signal(object)
    failed = Signal(object)

    def __init__(self, work, name="package-job"):
        super().__init__()
        self._work = work
        self._name = name
        self.cancel_event = threading.Event()
        self._last_report = (0.0, None)

    def start(self):
        threading.Thread(target=self._run, name=self._name, daemon=True).start()
        return self

    def cancel(self):
        self.cancel_event.set()

    def _report(self, value):
        # a new phase, package or item always goes through
        now = time.monotonic()
        step = (getattr(value, 'phase', None), getattr(value, 'package_id', None), getattr(value, 'item', None))
        last_time, last_step = self._last_report
        if step == last_step and step[0] not in ('done', 'unpack') and now - last_time < 0.1:
            return
        self._last_report = (now, step)
        self._emit(self.progress, value)

    def _run(self):
        try:
            result = self._work(self._report, self.cancel_event)
        except BaseException as exc:  # shown to the user; never kills the worker thread silently
            self._emit(self.failed, exc)
        else:
            self._emit(self.succeeded, result)

    @staticmethod
    def _emit(signal, value):
        try:
            signal.emit(value)
        except RuntimeError:
            pass  # the window that started the job was closed


class _PackageProgress(QWidget):
    """Progress of a download: what runs, the amount, the bar, and Cancel."""

    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        row = QHBoxLayout()
        self.label = QLabel("")
        self.label.setObjectName("package_progress_label")
        self.numbers = QLabel("")
        self.numbers.setObjectName("package_progress_numbers")
        self.numbers.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.label, 1)
        row.addWidget(self.numbers)
        layout.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(10)
        self.bar.setStyleSheet("QProgressBar { background-color: #3a3a3a; border: none; border-radius: 5px; }"
                               " QProgressBar::chunk { background-color: #3c7dd9; border-radius: 5px; }")
        layout.addWidget(self.bar)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("package_cancel")
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        buttons = QHBoxLayout()
        buttons.addWidget(self.cancel_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.setVisible(False)

    def busy(self, text, cancellable=True):
        self.label.setText(text)
        self.numbers.setText("")
        self.bar.setRange(0, 0)
        self.cancel_button.setEnabled(cancellable)
        self.cancel_button.setVisible(cancellable)
        self.setVisible(True)

    def set_progress(self, line, done=0, total=0, amount=""):
        """``line`` with the bar at ``done`` of ``total`` (moving when the total is unknown) and ``amount``."""
        self.label.setText(line)
        self.numbers.setText(amount)
        if total > 0:
            self.bar.setRange(0, 100)
            self.bar.setValue(int(min(1.0, done / total) * 100))
        else:
            self.bar.setRange(0, 0)
        self.setVisible(True)

    def cancelling(self):
        self.label.setText("Cancelling…")
        self.cancel_button.setEnabled(False)

    def done(self):
        self.setVisible(False)
        self.bar.setRange(0, 100)
        self.bar.setValue(0)


class _PackageRow(QWidget):
    """One package of the Packages tab, like the Flet and Rust rows: its title, "what it is for" line, state
    (``runtime_packages.STATE_LABELS``) and download size, the reason or "Restart Glossarion to finish.", and the
    Install / Update / Remove button its state allows (none for the app itself and what is built in). The row
    being installed shows the progress bar with Cancel."""

    def __init__(self, status, panel, show_title=True, only_remove=False, key=""):
        super().__init__()
        self.status = status
        self._key = key or status.id  # object names; the None choice's Remove row is "none_<base>"
        self.setObjectName(f"package_row_{self._key}")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 6)
        layout.setSpacing(12)
        lines = QVBoxLayout()
        lines.setSpacing(2)
        title = QLabel(status.title)
        title.setObjectName(f"package_title_{self._key}")
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        lines.addWidget(title)
        title.setVisible(show_title)  # inside a choice entry the entry carries the title ("PyTorch")
        purpose = QLabel(status.purpose)
        purpose.setObjectName("package_purpose")
        purpose.setWordWrap(True)
        lines.addWidget(purpose)
        meta = QHBoxLayout()
        meta.setSpacing(10)
        color = _PACKAGE_STATE_COLORS.get(status.state, "#b0b0b0")
        self.state_label = QLabel(status.label)
        self.state_label.setObjectName(f"package_state_{self._key}")
        self.state_label.setStyleSheet(f"color: {color}; border: 1px solid {color}; border-radius: 9px;"
                                       " padding: 1px 8px;")
        meta.addWidget(self.state_label)
        self.size_label = QLabel(status.size_text if status.state == 'missing' else "")
        self.size_label.setObjectName(f"package_size_{self._key}")
        self.size_label.setStyleSheet("color: #a8a8a8;")
        self.size_label.setVisible(bool(self.size_label.text()))
        meta.addWidget(self.size_label)
        meta.addStretch(1)
        lines.addLayout(meta)
        self.reason_label = QLabel(status.reason or "")
        self.reason_label.setObjectName(f"package_reason_{self._key}")
        self.reason_label.setWordWrap(True)
        self.reason_label.setStyleSheet(f"color: {_PACKAGE_RESTART_COLOR}; font-weight: bold;"
                                        if status.restart_required else "color: #a8a8a8;")
        self.reason_label.setVisible(bool(status.reason))
        lines.addWidget(self.reason_label)
        self.progress = _PackageProgress()
        self.progress.cancel_requested.connect(panel.cancel)
        lines.addWidget(self.progress)
        layout.addLayout(lines, 1)

        actions = QVBoxLayout()
        actions.setSpacing(4)
        self.buttons = {}
        if not status.locked:
            if status.state == 'missing' and status.installable and not only_remove:
                self._button(actions, 'install', "Install", lambda: panel.install(status.id))
            if status.state == 'installed' and status.outdated and not only_remove:
                self._button(actions, 'update', "Update", lambda: panel.install(status.id))
            if status.state == 'installed' and status.removable and not status.included_in:
                self._button(actions, 'remove', "Remove", lambda: panel.remove(status.id))
        actions.addStretch(1)
        layout.addLayout(actions)

    def _button(self, layout, kind, text, handler):
        button = QPushButton(text)
        button.setObjectName(f"package_{kind}_{self._key}")
        button.setStyleSheet(_PACKAGE_BUTTON_STYLES[kind])
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(handler)
        layout.addWidget(button)
        self.buttons[kind] = button

    def set_enabled(self, enabled):
        for button in self.buttons.values():
            button.setEnabled(enabled)


class _PackageChoiceRow(QWidget):
    """One entry that holds a package and its other builds (``runtime_packages.choice_entries``): PyTorch with the
    radio choice None / PyTorch (CPU) / PyTorch (GPU), and "NVIDIA GeForce RTX 4090 found" on its own line below
    when the driver names a card. Below that, the chosen build's own row (purpose, state, size, Install / Remove,
    progress); the rows of the other builds stay hidden until they are chosen. None shows the Remove of the build
    that is here (behind the same question), or nothing when no build is here. Like the Flet and Rust entries."""

    def __init__(self, base, options, panel, gpu=""):
        super().__init__()
        self.base = base
        self.setObjectName(f"package_choice_{base.id}")
        words = panel.words
        none = words.NONE_CHOICE
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(2)
        title = QLabel(words.CHOICE_TITLES.get(base.id, base.title))
        title.setObjectName(f"package_choice_title_{base.id}")
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        layout.addWidget(title)
        radios = QHBoxLayout()
        radios.setSpacing(18)
        self.group = QButtonGroup(self)
        self.radios = {}
        self.rows = {}
        for choice_id, text in [(none, words.NONE_LABEL)] + [(st.id, st.title) for st in options]:
            radio = QRadioButton(text)
            radio.setObjectName(f"package_radio_{choice_id}")  # styled by the Update Manager dialog's radio rules
            radio.setCursor(Qt.PointingHandCursor)
            self.group.addButton(radio)
            self.radios[choice_id] = radio
            radios.addWidget(radio)
            radio.toggled.connect(lambda on, i=choice_id: on and self.choose(i, remember=True))
        radios.addStretch(1)
        layout.addLayout(radios)
        if gpu and len(options) > 1:
            found = QLabel(words.GPU_FOUND_NOTE.format(gpu=gpu))
            found.setObjectName(f"package_gpu_found_{base.id}")
            found.setStyleSheet("color: #a8a8a8; font-size: 8.5pt;")
            layout.addWidget(found)
        for st in options:
            row = _PackageRow(st, panel, show_title=False)
            layout.addWidget(row)
            self.rows[st.id] = row
        here = words.present_variant(options)
        self.none_row = None
        if here:
            # None where a build is here: that build's Remove (the panel asks first, as for any Remove)
            self.none_row = _PackageRow(next(st for st in options if st.id == here), panel, show_title=False,
                                        only_remove=True, key=f"{none}_{base.id}")
            layout.addWidget(self.none_row)
        self._panel = panel
        chosen = panel._choices.get(base.id)
        if chosen not in self.radios or (here and chosen != none):
            chosen = words.chosen_variant(options)
        self.choose(chosen)

    def choose(self, package_id, remember=False):
        """Show ``package_id``'s row (the radio follows); ``remember`` keeps the choice over the next reload."""
        if package_id not in self.radios:
            return
        if remember:
            self._panel._choices[self.base.id] = package_id
        radio = self.radios[package_id]
        if not radio.isChecked():
            radio.setChecked(True)
        for i, row in self.rows.items():
            row.setVisible(i == package_id)
        if self.none_row is not None:
            self.none_row.setVisible(package_id == self._panel.words.NONE_CHOICE)

    def visible_row(self, package_id):
        """The row of ``package_id`` that is on screen (the None choice's Remove row, or the build's own row)."""
        if self.none_row is not None and self.none_row.isVisibleTo(self) and self.none_row.status.id == package_id:
            return self.none_row
        return self.rows.get(package_id)

    def set_enabled(self, enabled):
        for radio in self.radios.values():
            radio.setEnabled(enabled)
        if self.none_row is not None:
            self.none_row.set_enabled(enabled)


class PackagesPanel(QWidget):
    """The Update Manager's "Packages" tab: every package of :data:`runtime_packages.CATALOG` grouped Mandatory /
    Recommended / Optional, one row each with its own Install / Update / Remove (the Flet and Rust Packages lists).
    Install first asks with what will be downloaded (``runtime_packages.install_question``: what is added with it
    and the total), then the row shows a progress bar with Cancel; everything runs on a worker thread.
    ``changed`` carries the ``InstallResult`` of each install or removal."""

    changed = Signal(object)

    def __init__(self, backend=None, parent=None):
        super().__init__(parent)
        self.setObjectName("packages_panel")
        self.backend = _packages_backend(backend)
        self.words = _package_words()
        self.setStyleSheet(_PACKAGES_STYLE)
        self._statuses = []
        self._rows = {}
        self._job = None
        self._active = None  # the row being installed or removed
        self._choices = {}  # the CPU / GPU choice made in this panel (base id -> chosen id)
        self._choice_rows = []
        self._loaded_once = False
        self._notice_text = ""
        self._notice_color = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        from qt_widget_helpers import HalgakosLoadingWidget
        self.loading = HalgakosLoadingWidget(PACKAGES_LOADING)
        self.loading.setObjectName("packages_loading")
        layout.addWidget(self.loading, 1)

        self.content = QWidget()
        content = QVBoxLayout(self.content)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(8)
        intro = QLabel(self.words.PACKAGES_INTRO)
        intro.setObjectName("packages_intro")
        intro.setWordWrap(True)
        content.addWidget(intro)
        self.notice = QLabel("")
        self.notice.setObjectName("packages_notice")
        self.notice.setWordWrap(True)
        self.notice.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.notice.setVisible(False)
        content.addWidget(self.notice)
        from PySide6.QtWidgets import QScrollArea
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.groups_widget = QWidget()
        self.groups_layout = QVBoxLayout(self.groups_widget)
        self.groups_layout.setContentsMargins(0, 0, 4, 0)
        self.groups_layout.setSpacing(10)
        self.scroll.setWidget(self.groups_widget)
        content.addWidget(self.scroll, 1)
        self.folder_label = QLabel("")
        self.folder_label.setObjectName("packages_folder")
        self.folder_label.setWordWrap(True)
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        content.addWidget(self.folder_label)
        layout.addWidget(self.content, 1)
        self.content.setVisible(False)

    # -- loading ---------------------------------------------------------------------------------------------
    def showEvent(self, event):
        super().showEvent(event)
        if not self._loaded_once and self._job is None:
            self.reload()

    def reload(self):
        """Read every package's state again (off the UI thread; the Halgakos spinner shows meanwhile)."""
        self._loaded_once = True
        backend = self.backend
        if not self._statuses:
            self.loading.setVisible(True)
            self.content.setVisible(False)

        def work(_report, _cancel):
            return backend.statuses(), backend.packages_dir(), backend.nvidia_gpu()

        self._start(PackageJob(work, "packages-status"), self._loaded, self._load_failed)

    def _start(self, job, on_success, on_failure, on_progress=None):
        self._job = job
        job.succeeded.connect(lambda result, j=job: self._finish(j, on_success, result))
        job.failed.connect(lambda error, j=job: self._finish(j, on_failure, error))
        if on_progress is not None:
            job.progress.connect(on_progress)
        self._sync_rows()
        job.start()

    def _finish(self, job, handler, value):
        if self._job is job:
            self._job = None
        if not _widget_alive(self):
            return  # the tab was closed while the job ran
        handler(value)
        self._sync_rows()

    def _loaded(self, result):
        statuses, folder, gpu = result
        self._statuses = list(statuses)
        self.folder_label.setText(f"Folder: {folder}")
        self._build_rows(gpu)
        self.loading.setVisible(False)
        self.content.setVisible(True)
        restart = [s for s in self._statuses if s.restart_required]
        if restart and not self._notice_text:
            self._set_notice(self.backend.RESTART_NOTE, _PACKAGE_RESTART_COLOR)

    def _load_failed(self, error):
        self.loading.setVisible(False)
        self.content.setVisible(True)
        self._set_notice(_package_error_text(error), _PACKAGE_ERROR_COLOR)

    # -- the rows --------------------------------------------------------------------------------------------
    def _build_rows(self, gpu=""):
        from PySide6.QtWidgets import QGroupBox as _Box
        while self.groups_layout.count():
            item = self.groups_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._rows = {}
        self._choice_rows = []
        self._active = None
        backend = self.backend
        entries = self.words.choice_entries(self._statuses)
        for group in backend.GROUPS:
            members = [(base, options) for base, options in entries if base.group == group]
            if not members:
                continue
            box = _Box(backend.GROUP_TITLES.get(group, group.title()))
            box.setObjectName(f"packages_group_{group}")
            rows = QVBoxLayout(box)
            rows.setContentsMargins(12, 14, 12, 8)
            rows.setSpacing(4)
            for base, options in members:
                if len(options) > 1:
                    entry = _PackageChoiceRow(base, options, self, gpu)
                    rows.addWidget(entry)
                    self._rows.update(entry.rows)
                    self._choice_rows.append(entry)
                    continue
                row = _PackageRow(base, self)
                rows.addWidget(row)
                self._rows[base.id] = row
            self.groups_layout.addWidget(box)
        self.groups_layout.addStretch(1)
        self._sync_rows()

    def _sync_rows(self):
        idle = self._job is None
        for row in self._rows.values():
            row.set_enabled(idle)
        for entry in self._choice_rows:
            entry.set_enabled(idle)

    def _set_notice(self, text, color=""):
        self._notice_text, self._notice_color = text, color
        self.notice.setText(text)
        self.notice.setStyleSheet(f"color: {color};" if color else "")
        self.notice.setVisible(bool(text))

    def _title(self, package_id):
        try:
            return self.backend.get_package(package_id).title
        except Exception:
            return package_id

    def _row_progress(self):
        row = self._rows.get(self._active)
        for entry in self._choice_rows:
            if self._active in entry.rows:
                row = entry.visible_row(self._active)
        return row.progress if row is not None else None

    # -- install / remove --------------------------------------------------------------------------------------
    def _confirm(self, title, text, action):
        """Ask ``title`` / ``text`` with the buttons ``action`` and Cancel (the Flet question's)."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(title)
        box.setText(title)
        box.setInformativeText(text)
        yes = box.addButton(action, QMessageBox.AcceptRole)
        box.addButton("Cancel", QMessageBox.RejectRole)
        box.exec()
        return box.clickedButton() is yes

    def install(self, package_id):
        """Install (or update) one package and what it needs: the plan first (it may fetch this release's package
        list), the question, then the download with the row's progress bar."""
        if self._job is not None:
            return
        self._set_notice("")
        self._active = package_id
        progress = self._row_progress()
        if progress is not None:
            progress.busy(f"{self._title(package_id)}: starting", cancellable=False)
        backend = self.backend
        self._start(PackageJob(lambda _r, _c: backend.plan_install([package_id]), "packages-plan"),
                    lambda plan: self._planned(package_id, plan), self._install_failed)

    def _planned(self, package_id, plan):
        progress = self._row_progress()
        if progress is not None:
            progress.done()
        if not plan.ids:
            self.reload()
            return
        title, text = self.words.install_question(plan, self._title)
        if not self._confirm(title, text, "Install"):
            return
        backend = self.backend
        names = ", ".join(self._title(i) for i in plan.ids)
        if progress is not None:
            progress.busy(f"{names}: starting")
        self._start(PackageJob(lambda report, cancel: backend.install([package_id], progress=report, cancel=cancel),
                               "packages-install"),
                    self._installed, self._install_failed, self._show_progress)
        self._sync_rows()

    def _show_progress(self, report):
        progress = self._row_progress()
        if progress is not None and progress.cancel_button.isEnabled():
            progress.set_progress(report.text, report.done_bytes, report.total_bytes)

    def cancel(self):
        if self._job is not None:
            self._job.cancel()
            progress = self._row_progress()
            if progress is not None:
                progress.cancelling()

    def _installed(self, result):
        progress = self._row_progress()
        if progress is not None:
            progress.done()
        if result.restart_required:
            self._set_notice(self.backend.RESTART_NOTE, _PACKAGE_RESTART_COLOR)
        else:
            names = ", ".join(self._title(i) for i in result.installed)
            self._set_notice(self.words.INSTALLED_NOTE.format(names=names) if names else "", _PACKAGE_OK_COLOR)
        self.changed.emit(result)
        self.reload()

    def _install_failed(self, error):
        progress = self._row_progress()
        if progress is not None:
            progress.done()
        self._set_notice(_package_error_text(error), _PACKAGE_ERROR_COLOR)
        self.reload()

    def remove(self, package_id):
        if self._job is not None:
            return
        title, text = self.words.remove_question(package_id, self._title)
        if not self._confirm(title, text, "Remove"):
            return
        self._set_notice("")
        self._active = package_id
        progress = self._row_progress()
        if progress is not None:
            progress.busy(PACKAGES_REMOVING, cancellable=False)
        backend = self.backend
        self._start(PackageJob(lambda _r, _c: backend.remove([package_id]), "packages-remove"),
                    lambda result: self._removed(package_id, result), self._install_failed)

    def _removed(self, package_id, result):
        progress = self._row_progress()
        if progress is not None:
            progress.done()
        if result.restart_required:
            self._set_notice(self.backend.RESTART_NOTE, _PACKAGE_RESTART_COLOR)
        else:
            self._set_notice(self.words.REMOVED_NOTE.format(title=self._title(package_id)), _PACKAGE_OK_COLOR)
        self.changed.emit(result)
        self.reload()


class _GateProgress:
    """A manga download step reported to the screen (``item`` downloading, ``done`` bytes of the whole download)."""

    def __init__(self, phase, item, done):
        self.phase, self.item, self.done = phase, item, done


class MangaPackagesGate(QDialog):
    """The manga panel while the manga packages are missing (the Flet and Rust MangaDepsGate): what the current
    manga settings need, from ``runtime_packages.manga_needs`` (the "Manga translation" package and the local models
    ``manga_models.required_models`` lists), each with its size or "Installed", the total, "Download dependencies",
    one progress bar with Cancel (the next download resumes where it stopped), Manga Options and Close.
    ``installed`` carries the ``InstallResult``; when the packages work in this run the gate closes (accepted),
    else it says to restart. ``config``: the app config the manga settings are read from; ``models``: the
    ``manga_models`` registry (None: import it; False: no models)."""

    installed = Signal(object)

    def __init__(self, parent=None, backend=None, package_ids=None, load_error="", open_options=None, config=None,
                 models=None):
        super().__init__(parent)
        self.setObjectName("manga_packages_gate")
        self.setWindowTitle("🎌 Manga Panel Translator")
        self.backend = _packages_backend(backend)
        self.words = _package_words()
        self.package_ids = list(package_ids or self.words.MANGA_PACKAGES)
        self.load_error = str(load_error or "")
        self.config = config if isinstance(config, dict) else {}
        self.models = models
        self.needs = None
        self._open_options = open_options
        self._job = None
        self._present = False
        self._package_result = None  # the packages this screen installed (live or after a restart)
        self._total = 0
        self.setStyleSheet("""
            QDialog, QWidget { background-color: #1e1e1e; color: white; }
            QLabel { background: transparent; }
            QLabel#manga_gate_muted, QLabel#packages_folder, QLabel#manga_gate_item_size { color: #a8a8a8; }
            QFrame#manga_gate_card { background-color: #252526; border: 1px solid #3d3d3d; border-radius: 10px; }
            QFrame#manga_gate_card QWidget { background-color: #252526; }
        """ + _PACKAGES_STYLE)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 18)
        header = QHBoxLayout()
        heading = QLabel("Manga Studio")
        heading_font = heading.font()
        heading_font.setPointSize(heading_font.pointSize() + 3)
        heading_font.setBold(True)
        heading.setFont(heading_font)
        header.addWidget(heading, 1)
        self.options_button = QPushButton(MANGA_OPTIONS_BUTTON)
        self.options_button.setObjectName("manga_gate_options")
        self.options_button.clicked.connect(self._options)
        self.options_button.setVisible(open_options is not None)
        header.addWidget(self.options_button)
        outer.addLayout(header)

        from PySide6.QtWidgets import QFrame
        card = QFrame()
        card.setObjectName("manga_gate_card")
        body = QVBoxLayout(card)
        body.setContentsMargins(20, 18, 20, 18)
        body.setSpacing(10)
        title = QLabel("💾 " + self.words.MANGA_GATE_TITLE)
        title_font = title.font()
        title_font.setBold(True)
        title_font.setPointSize(title_font.pointSize() + 1)
        title.setFont(title_font)
        body.addWidget(title)
        from qt_widget_helpers import HalgakosLoadingWidget
        self.loading = HalgakosLoadingWidget(self.words.MANGA_GATE_CHECKING)
        self.loading.setObjectName("manga_gate_loading")
        body.addWidget(self.loading)
        self.intro = QLabel("")
        self.intro.setObjectName("manga_gate_intro")
        self.intro.setWordWrap(True)
        body.addWidget(self.intro)
        self.items_widget = QWidget()
        self.items_layout = QGridLayout(self.items_widget)
        self.items_layout.setContentsMargins(0, 2, 0, 2)
        self.items_layout.setHorizontalSpacing(16)
        self.items_layout.setVerticalSpacing(2)
        self.items_layout.setColumnStretch(0, 1)
        body.addWidget(self.items_widget)
        self.hint = QLabel(self.words.MANGA_GATE_HINT)
        self.hint.setObjectName("manga_gate_muted")
        self.hint.setWordWrap(True)
        self.hint.setVisible(False)
        body.addWidget(self.hint)
        self.folder_label = QLabel("")
        self.folder_label.setObjectName("packages_folder")
        self.folder_label.setWordWrap(True)
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        body.addWidget(self.folder_label)
        self.notice = QLabel("")
        self.notice.setObjectName("manga_gate_notice")
        self.notice.setWordWrap(True)
        self.notice.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.notice.setVisible(False)
        body.addWidget(self.notice)
        self.progress = _PackageProgress()
        self.progress.cancel_requested.connect(self.cancel)
        body.addWidget(self.progress)
        buttons = QHBoxLayout()
        self.download_button = QPushButton("⬇ " + self.words.MANGA_GATE_BUTTON)
        self.download_button.setObjectName("manga_gate_download")
        self.download_button.setStyleSheet(
            "QPushButton { background-color: #3c7dd9; color: white; padding: 7px 16px; font-weight: bold;"
            " border-radius: 6px; } QPushButton:hover { background-color: #4b8ee6; }"
            " QPushButton:disabled { background-color: #2c3e55; color: #8a8a8a; }")
        self.download_button.clicked.connect(self.download)
        self.download_button.setVisible(False)
        buttons.addWidget(self.download_button)
        buttons.addStretch(1)
        close = QPushButton("Close")
        close.setObjectName("manga_gate_close")
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        body.addLayout(buttons)
        outer.addWidget(card)
        outer.addStretch(1)
        self.resize(640, 480)

    def showEvent(self, event):
        super().showEvent(event)
        if self._job is None and self.needs is None and not self._present:
            self.reload()

    def reload(self):
        """What the current manga settings need (off the UI thread): ``runtime_packages.manga_needs``."""
        backend, words, config, models = self.backend, self.words, dict(self.config), self.models
        self.loading.setVisible(self.needs is None)

        def work(_report, _cancel):
            return words.manga_needs(config, package_statuses=backend.statuses(),
                                     packages_folder=backend.packages_dir(), models_module=models)

        self._start(PackageJob(work, "manga-packages-status"), self._loaded, self._failed_to_load)

    def _start(self, job, on_success, on_failure, on_progress=None):
        self._job = job
        job.succeeded.connect(lambda value, j=job: self._finish(j, on_success, value))
        job.failed.connect(lambda error, j=job: self._finish(j, on_failure, error))
        if on_progress is not None:
            job.progress.connect(on_progress)
        self._sync_buttons()
        job.start()

    def _finish(self, job, handler, value):
        if self._job is job:
            self._job = None
        if not _widget_alive(self) or not _widget_alive(self.loading):
            return  # the screen was closed while the job ran
        handler(value)
        self._sync_buttons()

    def _sync_buttons(self):
        idle = self._job is None
        self.download_button.setEnabled(idle)
        self.options_button.setEnabled(idle)

    def _clear_items(self):
        while self.items_layout.count():
            item = self.items_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

    def _add_item(self, row, item):
        label = QLabel(item.name)
        font = label.font()
        font.setBold(True)
        label.setFont(font)
        size = "Installed" if item.installed else f"~{self.backend.format_size(item.size)}"
        size_label = QLabel(size)
        size_label.setObjectName("manga_gate_item_size")
        size_label.setAlignment(Qt.AlignRight | Qt.AlignTop)
        self.items_layout.addWidget(label, row, 0)
        self.items_layout.addWidget(size_label, row, 1)
        if item.description:
            muted = QLabel(item.description)
            muted.setObjectName("manga_gate_muted")
            muted.setWordWrap(True)
            self.items_layout.addWidget(muted, row + 1, 0, 1, 2)
            return row + 2
        return row + 1

    def _loaded(self, needs):
        self.needs = needs
        self.loading.setVisible(False)
        self._clear_items()
        row = 0
        for item in needs.items:
            row = self._add_item(row, item)
        self.intro.setText(self.words.manga_gate_intro(needs.download_bytes))
        self.hint.setVisible(True)
        folders = [f"Packages: {needs.packages_dir}" if needs.packages_dir else "",
                   f"Models: {needs.models_dir}" if needs.models_dir else ""]
        self.folder_label.setText(" · ".join(f for f in folders if f))
        packages = [i for i in needs.items if i.kind == "package"]
        if needs.restart:
            self._set_notice(self.backend.RESTART_NOTE, _PACKAGE_RESTART_COLOR)
            self.download_button.setVisible(False)
            return
        if packages and all(i.installed for i in packages) and self._package_result is None:
            # the packages are here, yet the manga modules did not load (this screen opens only then)
            self._present = True
            self.download_button.setVisible(False)
            self._set_notice(MANGA_GATE_LOAD_FAILED.format(
                error=self.load_error or "Manga translation modules not found."), _PACKAGE_ERROR_COLOR)
            return
        self.download_button.setVisible(bool(needs.missing))

    def _failed_to_load(self, error):
        self.loading.setVisible(False)
        self._set_notice(_package_error_text(error), _PACKAGE_ERROR_COLOR)

    def _set_notice(self, text, color=""):
        self.notice.setText(text)
        self.notice.setStyleSheet(f"color: {color};" if color else "")
        self.notice.setVisible(bool(text))

    def _models_module(self):
        if self.models is None:
            import manga_models
            self.models = manga_models
        return self.models

    def download(self):
        """Install the missing packages, then download the missing models: one bar for all, Cancel stops both."""
        needs = self.needs
        if self._job is not None or needs is None or not needs.missing:
            return
        self._set_notice("")
        backend, words = self.backend, self.words
        packages = [i for i in needs.missing if i.kind == "package"]
        models = [i for i in needs.missing if i.kind == "model"]
        registry = self._models_module() if models else None
        self._total = needs.download_bytes
        self.download_button.setVisible(False)  # the progress and Cancel take its place
        self.options_button.setVisible(False)
        first = (packages or models)[0].name
        self.progress.set_progress(f"Downloading {first}", 0, self._total, self._amount(0))

        def work(report, cancel):
            result, finished = None, 0
            if packages:
                def on_package(p, base=finished):
                    report(_GateProgress(p.phase, self._title(p.package_id), base + int(p.done_bytes or 0)))

                result = backend.install([i.id for i in packages], progress=on_package, cancel=cancel)
                self._package_result = result  # kept when a model download fails after it
                finished += sum(int(i.size or 0) for i in packages)
            for item in models:
                if cancel.is_set():
                    raise words.PackageCancelled(words.ERR_CANCELLED)
                report(_GateProgress("download", item.name, finished))

                def on_model(d, base=finished, name=item.name):
                    report(_GateProgress("download", name, base + int(getattr(d, "downloaded", 0) or 0)))

                registry.download(item.id, progress=on_model, cancel=cancel)
                finished += int(item.size or 0)
            return result or self._package_result or words.InstallResult()

        self._start(PackageJob(work, "manga-packages-install"), self._installed, self._install_failed,
                    self._show_progress)

    def _title(self, package_id):
        try:
            return self.backend.get_package(package_id).title
        except Exception:
            return package_id

    def _amount(self, done):
        total = max(0, int(getattr(self, "_total", 0) or 0))
        percent = int(min(1.0, done / total) * 100) if total else 0
        return f"{self.backend.format_size(done)} / {self.backend.format_size(total)} ({percent}%)"

    def _show_progress(self, report):
        if not self.progress.cancel_button.isEnabled():
            return  # cancelling
        verb = "Unpacking" if report.phase == "unpack" else "Downloading"
        self.progress.set_progress(f"{verb} {report.item}", report.done, self._total, self._amount(report.done))

    def cancel(self):
        if self._job is not None:
            self._job.cancel()
            self.progress.cancelling()

    def _installed(self, result):
        self.progress.done()
        self.options_button.setVisible(self._open_options is not None)
        self.installed.emit(result)
        if result.restart_required:
            self.download_button.setVisible(False)
            self._set_notice(self.backend.RESTART_NOTE, _PACKAGE_RESTART_COLOR)
            return
        self.accept()

    def _install_failed(self, error):
        self.progress.done()
        self.options_button.setVisible(self._open_options is not None)
        if _was_cancelled(error):
            self._set_notice(self.words.MANGA_GATE_STOPPED)
        else:
            self._set_notice(f"{_package_error_text(error)} {self.words.MANGA_GATE_KEPT}", _PACKAGE_ERROR_COLOR)
        self.download_button.setVisible(True)
        self.reload()  # what finished before the stop is listed as Installed now

    def _options(self):
        if self._open_options is not None:
            self._open_options(self)

    def done(self, code):
        if self._job is not None:
            self._job.cancel()  # closing stops the download; the next one resumes
        super().done(code)


class _SelfTestConfig:
    """The update self-test's ``main_gui``: settings in memory only (never the user's config.json)."""

    def __init__(self, app_version):
        self.config = {}
        self.__version__ = app_version

    def save_config(self, show_message=False):
        pass


def run_update_selftest(app_version, base_dir=None):
    """The CI update end-to-end test inside the PySide app (``--update-selftest`` / GLOSSARION_UPDATE_SELFTEST=1,
    started from translator_gui before the GUI imports; src/mobile/ci/updater_e2e.py drives it).

    Needs update_core's test feed (loopback or local only) and an absolute GLOSSARION_UPDATE_SELFTEST_MARKER;
    otherwise it does nothing and returns 2. The first run takes the real update path without a dialog: the check
    (``_check_for_updates_core``), the dialog's default file (``_pick_update_asset``: this variant on this
    platform), the verified download beside the executable, then ``_start_install`` (the hand-off script that
    swaps the binary and starts the new one; the process exits there). It records each step in
    ``<marker>.first.json`` and leaves a relaunch record beside the executable; the restarted build finds that
    record and writes the marker (its version, pid, executable, launched_by_updater) and returns 0.
    Returns 1 when a step fails (the reason is in ``<marker>.first.json``)."""
    import update_core as core

    marker = core.selftest_marker_path()
    if marker is None:
        print("[update self-test] needs GLOSSARION_UPDATE_TEST_FEED (a loopback URL or a local folder) and an "
              "absolute GLOSSARION_UPDATE_SELFTEST_MARKER", file=sys.stderr)
        return 2
    frozen = bool(getattr(sys, 'frozen', False))
    here = (os.path.dirname(os.path.abspath(sys.executable)) if frozen
            else os.path.abspath(base_dir or os.path.dirname(os.path.abspath(__file__))))
    manager = UpdateManager(_SelfTestConfig(app_version), here)
    record = core.take_relaunch_record(here)
    if record is not None or os.environ.get(core.SELFTEST_PHASE_ENV) == 'relaunched':
        core.write_selftest_marker(marker, record, app_version, variant=manager._build_variant, frozen=frozen)
        return 0
    record_path = None
    try:
        core.selftest_progress(marker, 'start', version=manager.CURRENT_VERSION, real_version=str(app_version),
                               variant=manager._build_variant, platform=manager._detect_platform(),
                               executable=os.path.abspath(sys.executable), frozen=frozen)
        available, release = manager._check_for_updates_core(force_show=True)
        if not available or not release:
            raise RuntimeError(f"the test feed has no release newer than {manager.CURRENT_VERSION}")
        asset = manager._pick_update_asset(release)
        if asset is None:
            raise RuntimeError(f"{release.get('tag_name')} has no installable file for this platform and variant")
        manager.latest_release, manager.selected_asset = release, asset
        core.selftest_progress(marker, 'picked', asset=asset['name'], tag=release['tag_name'])
        path = manager._update_download_path(asset)
        manager._verified_download_asset = manager._download_verified_update(
            asset, release, path, lambda *progress: None, lambda: False)
        core.selftest_progress(marker, 'downloaded', path=path, size=manager._verified_download_asset['size'],
                               sha256=manager._verified_download_asset['_sha256'])
        # A restarted build that inherits this environment never installs again
        os.environ[core.SELFTEST_PHASE_ENV] = 'relaunched'
        record_path = core.write_relaunch_record(here, marker, manager.CURRENT_VERSION, asset['name'],
                                                 release['tag_name'])
        core.selftest_progress(marker, 'install')
        manager._start_install(path)  # exits once the hand-off runs
        raise RuntimeError("this platform opens the package for a manual install; nothing was replaced")
    except Exception as exc:
        if record_path:
            try:
                os.remove(record_path)
            except OSError:
                pass
        core.selftest_progress(marker, 'failed', error=f"{type(exc).__name__}: {exc}")
        print(f"[update self-test] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
