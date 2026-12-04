"""Read-aloud for the PySide6 EPUB reader (``EpubReaderDialog``): a bar with play / pause, stop, previous / next
paragraph, speed and auto-continue, a "TTS Keys" redirect to the Multi API Key Manager's Audio / TTS pool, and the
paragraph being read highlighted and scrolled into view.

The playback logic is ``tts_core.ReadAloud`` (shared with the Flet reader): a chapter with an embedded ``<audio>``
file plays that file, any other chapter is read live through the Audio / TTS key pool, paragraph by paragraph, with
the next paragraphs generated ahead. The sound comes from an HTML5 ``Audio`` object in the reader's WebEngine page
(no QtMultimedia: the lite builds exclude it), driven with ``runJavaScript`` and polled for the end of a clip.
"""
from __future__ import annotations

import json
import os

from PySide6.QtCore import QObject, QTimer, QUrl, Signal, Slot
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget)

import tts_core

SPEED_KEY = 'epub_reader_tts_speed'
AUTO_CONTINUE_KEY = 'epub_reader_tts_auto_continue'
DEFAULT_SPEED = 1.0
POOL = 'tts'

_HIGHLIGHT_CSS = ("<style id=\"glx-tts-style\">.glx-tts-now{background:rgba(255,200,60,.35)!important;"
                  "border-radius:3px;outline:2px solid rgba(255,200,60,.55);}</style>")

#: finds the paragraph (the smallest block element whose text starts like ``t``), marks it, and answers the page
#: (column layouts) it is on, or -1 (scroll layouts scroll it into view here)
_HIGHLIGHT_JS = r"""
(function (t) {
  function norm(s) { return (s || '').replace(/\s+/g, ' ').trim(); }
  if (!document.getElementById('glx-tts-style')) {
    document.head.insertAdjacentHTML('beforeend', %(css)s);
  }
  var old = document.querySelectorAll('.glx-tts-now');
  for (var i = 0; i < old.length; i++) { old[i].classList.remove('glx-tts-now'); }
  var key = norm(t).slice(0, 60);
  if (!key) { return -1; }
  var els = document.querySelectorAll('p,li,blockquote,h1,h2,h3,h4,h5,h6,div,span');
  var hit = null;
  for (var j = 0; j < els.length; j++) {
    var el = els[j];
    if (el.querySelector && el.querySelector('p,li,blockquote,h1,h2,h3,h4,h5,h6,div')) { continue; }
    if (norm(el.textContent).indexOf(key) === 0) { hit = el; break; }
  }
  if (!hit) { return -1; }
  hit.classList.add('glx-tts-now');
  var c = document.getElementById('columns');
  if (c) {
    var gap = (typeof _PAGE_GAP !== 'undefined') ? _PAGE_GAP : 0;
    var w = (typeof _pageWidthFor === 'function') ? _pageWidthFor(c)
      : Math.max(1, Math.floor(c.clientWidth || window.innerWidth || 1));
    var span = Math.max(1, w + gap);
    var r = hit.getBoundingClientRect(), cr = c.getBoundingClientRect();
    return Math.max(0, Math.floor((r.left - cr.left + c.scrollLeft) / span));
  }
  hit.scrollIntoView({block: 'center', inline: 'nearest'});
  return -1;
})(%(text)s)
"""

_PLAY_JS = r"""
(function (url, rate, start, paused) {
  try { if (window.__glxTts) { window.__glxTts.pause(); } } catch (e) {}
  var a = new Audio(url);
  a.playbackRate = rate;
  if (start > 0) { try { a.currentTime = start; } catch (e) {} }
  window.__glxTtsEnded = window.__glxTtsEnded || 0;
  window.__glxTtsError = '';
  a.onended = function () { if (window.__glxTts === a) { window.__glxTtsEnded += 1; } };
  a.onerror = function () { if (window.__glxTts === a) { window.__glxTtsError = 'The audio could not be played.'; } };
  window.__glxTts = a;
  if (paused) { return; }
  var p = a.play();
  // a play() cut short by Pause / Next (AbortError), or one of an earlier clip, is not this clip's error
  if (p && p.catch) { p.catch(function (e) {
    if (window.__glxTts === a && !(e && e.name === 'AbortError')) { window.__glxTtsError = String(e); }
  }); }
})(%(url)s, %(rate)s, %(start)s, %(paused)s)
"""

_POLL_JS = ("[window.__glxTtsEnded || 0, window.__glxTtsError || '', "
            "(window.__glxTts ? window.__glxTts.currentTime : 0) || 0]")


def js_literal(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def highlight_script(text: str) -> str:
    return _HIGHLIGHT_JS % {'css': js_literal(_HIGHLIGHT_CSS), 'text': js_literal(text)}


def play_script(url: str, rate: float, start: float = 0.0, paused: bool = False) -> str:
    return _PLAY_JS % {'url': js_literal(url), 'rate': js_literal(float(rate)),
                       'start': js_literal(max(0.0, float(start or 0))), 'paused': js_literal(bool(paused))}


resolve_embedded_audio = tts_core.resolve_embedded_audio


class _Signals(QObject):
    """Callbacks from ``ReadAloud`` come from worker threads; these signals queue them onto the GUI thread."""

    play = Signal(str, float)
    pause = Signal()
    resume = Signal()
    stop = Signal()
    highlight = Signal(int)
    state = Signal(str)
    error = Signal(str)
    end = Signal()


class _WebPlayer:
    """The ``player`` ``ReadAloud`` drives: every call is queued onto the GUI thread."""

    def __init__(self, signals):
        self.signals = signals

    def play(self, path, rate):
        self.signals.play.emit(str(path), float(rate))

    def pause(self):
        self.signals.pause.emit()

    def resume(self):
        self.signals.resume.emit()

    def stop(self):
        self.signals.stop.emit()


class ReaderTtsMixin:
    """Mixed into ``EpubReaderDialog``. State lives in ``_tts_*`` attributes, created lazily by ``_tts_ensure``."""

    # ---- setup ------------------------------------------------------------------------------------------

    def _tts_add_toolbar_button(self, toolbar):
        """The 🔊 Read button at the end of the reader toolbar (shows / hides the read-aloud bar)."""
        self._tts_btn = self._make_toolbar_btn("🔊", "Read aloud (text-to-speech)", width=36)
        self._tts_btn.clicked.connect(self._tts_toggle_bar)
        toolbar.addWidget(self._tts_btn)

    def _tts_install(self, layout):
        """Reserve the bar's place in the reader column (built on first use)."""
        self._tts_layout = layout
        self._tts_bar = None
        self._tts_continue_pending = False

    def _tts_cfg_get(self, key, default):
        try:
            return (getattr(self, '_config', None) or {}).get(key, default)
        except Exception:
            return default

    def _tts_cfg_set(self, key, value):
        try:
            self._config[key] = value
        except Exception:
            pass

    def _tts_ensure(self):
        """Build the bar, the signals and the ``ReadAloud`` core once."""
        if getattr(self, '_tts_bar', None) is not None:
            return self._tts_bar
        signals = _Signals(self)
        self._tts_signals = signals
        signals.play.connect(self._tts_do_play)
        signals.pause.connect(lambda: self._tts_js("if(window.__glxTts){window.__glxTts.pause();}"))
        signals.resume.connect(lambda: self._tts_js("if(window.__glxTts){window.__glxTts.play();}"))
        signals.stop.connect(self._tts_do_stop)
        signals.highlight.connect(self._tts_do_highlight)
        signals.state.connect(self._tts_on_state)
        signals.error.connect(self._tts_show_error)
        signals.end.connect(self._tts_on_end)
        speed = float(self._tts_cfg_get(SPEED_KEY, DEFAULT_SPEED) or DEFAULT_SPEED)
        self._tts_read = tts_core.ReadAloud(
            _WebPlayer(signals), cache_dir=self._tts_cache_dir(), speed=speed,
            on_highlight=lambda n: signals.highlight.emit(int(n)),
            on_state=lambda s: signals.state.emit(str(s)),
            on_error=lambda m: signals.error.emit(str(m)),
            on_end=lambda: signals.end.emit())
        self._tts_poll = QTimer(self)
        self._tts_poll.setInterval(250)
        self._tts_poll.timeout.connect(self._tts_poll_page)
        self._tts_ended_seen = 0

        bar = QWidget()
        bar.setObjectName("readerTtsBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 4, 10, 4)
        row.setSpacing(6)
        self._tts_prev = self._make_toolbar_btn("⏮", "Previous paragraph", width=34)
        self._tts_play = self._make_toolbar_btn("▶", "Play / pause", width=34)
        self._tts_stop = self._make_toolbar_btn("⏹", "Stop", width=34)
        self._tts_next = self._make_toolbar_btn("⏭", "Next paragraph", width=34)
        self._tts_prev.clicked.connect(lambda: self._tts_read.prev_paragraph())
        self._tts_play.clicked.connect(self._tts_play_pause)
        self._tts_stop.clicked.connect(lambda: self._tts_read.stop())
        self._tts_next.clicked.connect(lambda: self._tts_read.next_paragraph())
        for widget in (self._tts_prev, self._tts_play, self._tts_stop, self._tts_next):
            row.addWidget(widget)
        self._tts_speed = QComboBox()
        for value in tts_core.READER_SPEEDS:
            self._tts_speed.addItem(f"{value:g}x", value)
        index = max(0, self._tts_speed.findData(speed))
        self._tts_speed.setCurrentIndex(index)
        self._tts_speed.setToolTip("Reading speed")
        self._tts_speed.currentIndexChanged.connect(self._tts_speed_changed)
        row.addWidget(self._tts_speed)
        self._tts_auto = QCheckBox("Auto-continue")
        self._tts_auto.setToolTip("Read on into the next chapter when this one ends")
        self._tts_auto.setChecked(bool(self._tts_cfg_get(AUTO_CONTINUE_KEY, False)))
        self._tts_auto.toggled.connect(lambda on: self._tts_cfg_set(AUTO_CONTINUE_KEY, bool(on)))
        row.addWidget(self._tts_auto)
        self._tts_status = QLabel("")
        self._tts_status.setWordWrap(False)
        row.addWidget(self._tts_status, 1)
        try:
            from multi_api_key_manager import create_preview_pool_button
            self._tts_keys_btn = create_preview_pool_button(
                self, self._tts_gui(), POOL, "🔑 TTS Keys",
                "Open the Multi API Key Manager focused on the Audio/TTS key pool.")
        except Exception:
            self._tts_keys_btn = QPushButton("🔑 TTS Keys")
            self._tts_keys_btn.clicked.connect(self._tts_open_pool)
        row.addWidget(self._tts_keys_btn)
        bar.hide()
        self._tts_bar = bar
        try:
            index = self._tts_layout.count() - 1  # above the bottom nav bar
            self._tts_layout.insertWidget(max(0, index), bar)
        except Exception:
            self._tts_layout.addWidget(bar)
        return bar

    def _tts_gui(self):
        try:
            from epub_library import _find_translator_gui
            return _find_translator_gui(self)
        except Exception:
            return None

    def _tts_open_pool(self):
        from multi_api_key_manager import open_multi_api_key_pool_preview
        open_multi_api_key_pool_preview(self, self._tts_gui(), POOL)

    def _tts_cache_dir(self):
        try:
            from reader_doc import _epub_cache_dir
            base = _epub_cache_dir()
        except Exception:
            import tempfile
            base = tempfile.gettempdir()
        path = os.path.join(base, 'tts_clips')
        os.makedirs(path, exist_ok=True)
        return path

    # ---- bar ---------------------------------------------------------------------------------------------

    @Slot()
    def _tts_toggle_bar(self):
        bar = self._tts_ensure()
        show = not bar.isVisible()
        bar.setVisible(show)
        if show:
            self._tts_prepare_chapter()
        else:
            self._tts_read.stop()

    def _tts_play_pause(self):
        read = self._tts_read
        if read.state == tts_core.READ_IDLE:
            self._tts_prepare_chapter()
            self._tts_start()
        else:
            read.toggle()

    def _tts_speed_changed(self, _index):
        value = self._tts_speed.currentData()
        if value is None:
            return
        self._tts_read.set_speed(value)
        self._tts_cfg_set(SPEED_KEY, float(value))
        self._tts_js(f"if(window.__glxTts){{window.__glxTts.playbackRate={float(value)};}}")

    # ---- the chapter -------------------------------------------------------------------------------------

    def _tts_chapter_html(self):
        try:
            return str(self._chapters[self._current_row][1] or '')
        except Exception:
            return ''

    def _tts_resolver(self, src):
        return resolve_embedded_audio(src, getattr(self, '_extra_image_dirs', []) or [],
                                      getattr(self, '_epub_path', '') or '', self._tts_cache_dir())

    def _tts_prepare_chapter(self):
        """Load the current chapter into the core and (re)configure the provider."""
        read = self._tts_read
        self._tts_row = getattr(self, '_current_row', None)   # the chapter read (a re-render of it keeps reading)
        mode = read.load(self._tts_chapter_html(), self._tts_resolver)
        config = getattr(self, '_config', None) or {}
        synth, info = (None, tts_core.resolve_tts_setup(config))
        if mode == tts_core.MODE_LIVE:
            try:
                synth, info = tts_core.make_live_synth(config, getattr(self, '_output_dir', '') or '')
            except Exception as exc:
                info = dict(info, ok=False, error=f"Text-to-speech is not available: {exc}")
        read.configure(synth, info)
        if mode == tts_core.MODE_EMBEDDED:
            self._tts_set_status("Playing the chapter's embedded audio")
            self._tts_fix_page_audio(read.embedded)
        elif mode == tts_core.MODE_EMPTY:
            self._tts_set_status("No text to read in this chapter.")
        elif synth is None:
            self._tts_show_error(info.get('error') or "No text-to-speech provider is set.")
        else:
            self._tts_set_status("")
        return mode

    def _tts_start(self):
        mode = self._tts_read.mode
        if mode == tts_core.MODE_LIVE and self._tts_read.synth is None:
            self._tts_show_error((self._tts_read.setup or {}).get('error') or "No text-to-speech provider is set.")
            return
        self._tts_read.start()

    def _tts_fix_page_audio(self, path):
        """Point the chapter's own ``<audio>`` controls at the resolved file."""
        if path:
            url = QUrl.fromLocalFile(path).toString()
            self._tts_js("var as=document.querySelectorAll('audio');for(var i=0;i<as.length;i++){as[i].src=%s;}"
                         % js_literal(url))

    def _tts_on_page_loaded(self):
        """A chapter finished loading (the reader's ``loadFinished``): a new page has no clip playing."""
        if getattr(self, '_tts_bar', None) is None:
            return
        pending = self._tts_continue_pending
        state = self._tts_read.state
        if (not pending and state != tts_core.READ_IDLE
                and getattr(self, '_current_row', None) == getattr(self, '_tts_row', object())):
            # a re-render of the same chapter (font, theme, layout): the page's player went with the old page, so
            # the clip goes on where it was instead of reading stopping
            self._tts_restore_after_reload(state)
            return
        self._tts_poll.stop()
        self._tts_ended_seen = 0
        self._tts_continue_pending = False
        if state != tts_core.READ_IDLE:
            self._tts_read.stop()
        if pending or self._tts_bar.isVisible():
            mode = self._tts_prepare_chapter()
            if pending and mode != tts_core.MODE_EMPTY:
                self._tts_start()

    # ---- page I/O (GUI thread) ----------------------------------------------------------------------------

    def _tts_page(self):
        reader = getattr(self, '_reader', None)
        try:
            return reader.page() if reader is not None else None
        except Exception:
            return None

    def _tts_js(self, script, callback=None):
        page = self._tts_page()
        if page is None:
            return
        try:
            if callback is None:
                page.runJavaScript(script)
            else:
                page.runJavaScript(script, callback)
        except Exception:
            pass

    def _tts_allow_autoplay(self):
        try:
            from PySide6.QtWebEngineCore import QWebEngineSettings
            page = self._tts_page()
            if page is not None:
                page.settings().setAttribute(QWebEngineSettings.WebAttribute.PlaybackRequiresUserGesture, False)
        except Exception:
            pass

    @Slot(str, float)
    def _tts_do_play(self, path, rate):
        self._tts_allow_autoplay()
        self._tts_ended_seen = 0
        self._tts_now = (str(path), float(rate))   # what plays, and (from the poll) where: a re-render resumes it
        self._tts_now_time = 0.0
        self._tts_js("window.__glxTtsEnded = 0;")
        self._tts_js(play_script(QUrl.fromLocalFile(path).toString(), rate))
        self._tts_poll.start()

    def _tts_restore_after_reload(self, state):
        """The same chapter was rendered again while reading: put the clip back into the new page at its position
        (paused when reading was paused) and the paragraph highlight with it. A clip still being generated plays
        into the new page by itself."""
        now = getattr(self, '_tts_now', None)
        if state == tts_core.READ_LOADING or not now:
            return
        path, _rate = now
        rate = float(getattr(self._tts_read, 'speed', _rate) or _rate)
        self._tts_allow_autoplay()
        self._tts_js("window.__glxTtsEnded = 0;")
        self._tts_ended_seen = 0
        self._tts_js(play_script(QUrl.fromLocalFile(path).toString(), rate,
                                 getattr(self, '_tts_now_time', 0.0), state == tts_core.READ_PAUSED))
        self._tts_poll.start()
        queue = getattr(self._tts_read, 'queue', None)
        item = queue.current if (queue is not None and self._tts_read.mode == tts_core.MODE_LIVE) else None
        if item is not None:
            self._tts_do_highlight(item['n'])

    @Slot()
    def _tts_do_stop(self):
        self._tts_poll.stop()
        self._tts_js("try{if(window.__glxTts){window.__glxTts.pause();window.__glxTts=null;}}catch(e){}"
                     "var o=document.querySelectorAll('.glx-tts-now');"
                     "for(var i=0;i<o.length;i++){o[i].classList.remove('glx-tts-now');}")

    @Slot(int)
    def _tts_do_highlight(self, number):
        text = next((p['text'] for p in self._tts_read.paragraphs if p['n'] == number), '')
        if not text:
            return
        row = self._current_row

        def _after(page):
            try:
                page = int(page)
            except (TypeError, ValueError):
                return
            if page < 0 or row != self._current_row:
                return
            if page != getattr(self, '_current_page', page):
                self._current_page = page
                from epub_library import LAYOUT_DOUBLE
                if self._layout_mode == LAYOUT_DOUBLE:
                    self._scroll_to_page_double()
                else:
                    self._scroll_to_page_single()

        self._tts_js(highlight_script(text), _after)

    @Slot()
    def _tts_poll_page(self):
        def _cb(result):
            try:
                ended, error = int(result[0]), str(result[1] or '')
            except Exception:
                return
            try:
                self._tts_now_time = float(result[2] or 0)
            except Exception:
                pass
            if error:
                self._tts_poll.stop()
                self._tts_read.stop()
                self._tts_show_error(error)
                return
            if ended > self._tts_ended_seen:
                self._tts_ended_seen = ended
                self._tts_poll.stop()
                self._tts_read.clip_finished()

        self._tts_js(_POLL_JS, _cb)

    # ---- state / errors ----------------------------------------------------------------------------------

    @Slot(str)
    def _tts_on_state(self, state):
        self._tts_play.setText("⏸" if state == tts_core.READ_PLAYING else "▶")
        if state == tts_core.READ_LOADING:
            self._tts_set_status("Generating speech…")
        elif state == tts_core.READ_PLAYING and self._tts_read.mode == tts_core.MODE_LIVE:
            self._tts_set_status("")
        if state == tts_core.READ_IDLE:
            self._tts_poll.stop()

    def _tts_set_status(self, text, error=False):
        self._tts_status.setStyleSheet("color: %s; font-size: 9pt;" % ("#e07070" if error else "#999"))
        self._tts_status.setText(text)
        self._tts_status.setToolTip(text)

    @Slot(str)
    def _tts_show_error(self, message):
        self._tts_set_status(message, error=True)

    @Slot()
    def _tts_on_end(self):
        if not self._tts_auto.isChecked():
            self._tts_set_status("Finished the chapter.")
            return
        row = self._current_row
        if row + 1 >= len(self._chapters):
            self._tts_set_status("Finished the book.")
            return
        self._tts_continue_pending = True
        self._set_toc_selection_for_chapter(row + 1)
        self._activate_chapter_index(row + 1)

    def _tts_shutdown(self):
        read = getattr(self, '_tts_read', None)
        if read is not None:
            try:
                read.close()
            except Exception:
                pass
            try:
                self._tts_poll.stop()
            except Exception:
                pass

