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
            msg.exec()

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
    
    def show_update_dialog(self):
        """Show update dialog (for updates or version history)"""
        print("[DEBUG] show_update_dialog called")
        
        if not self.latest_release and not self.all_releases:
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
                               if self._installable_asset_name(a['name'])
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
            self._show_download_error(dialog, "Update must contain Glossarion in its filename and be at least 60 MB. "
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
        return len([a for a in assets if a['name'].lower().endswith(('.exe', '.dmg'))])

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
