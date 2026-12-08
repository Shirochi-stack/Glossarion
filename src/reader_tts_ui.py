"""Read-aloud for the PySide6 EPUB reader (``EpubReaderDialog``): a bar with play / pause, stop, previous / next
paragraph, speed and auto-continue, a "TTS Keys" redirect to the Multi API Key Manager's Audio / TTS pool, and the
paragraph being read highlighted and scrolled into view.

The playback logic is ``tts_core.ReadAloud`` (shared with the Flet reader): a chapter with an embedded ``<audio>``
file plays that file, any other chapter is read live through the Audio / TTS key pool, paragraph by paragraph, with
the next paragraphs generated ahead. The sound comes from an HTML5 ``Audio`` object in the reader's WebEngine page,
driven with ``runJavaScript`` and polled for the end of a clip. Without WebEngine (the lite builds: the reader is a
``QTextBrowser``) the clips go to ``tts_playback.make_backend()`` (QMediaPlayer, else the OS player) and the paragraph
being read is marked with an extra selection in the text view.

Read-aloud on a chapter with no audio of its own while no TTS model is set opens ``TtsSetupDialog``: the Halgakos
voice on Inworld (the reader's own key), the local Halgakos voice (PyTorch builds only) or the TTS key pool
(``tts_voice_setup``).
"""
from __future__ import annotations

import json
import os

import threading

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtWidgets import (QComboBox, QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QProgressBar, QPushButton, QVBoxLayout, QWidget)

import tts_core
import tts_reasoning
import tts_voice_setup

SPEED_KEY = 'epub_reader_tts_speed'


def reasoning_icon_path() -> str:
    """``ui_icons/tts_reasoning.png`` beside the app (source run or a PyInstaller build), '' when it is missing."""
    import sys
    bases = [os.path.dirname(os.path.abspath(__file__)), getattr(sys, '_MEIPASS', '') or '',
             os.path.dirname(os.path.abspath(sys.argv[0] or '.'))]
    for base in bases:
        path = os.path.join(base, 'ui_icons', 'tts_reasoning.png') if base else ''
        if path and os.path.isfile(path):
            return path
    return ''
AUTO_CONTINUE_KEY = 'epub_reader_tts_auto_continue'
DEFAULT_SPEED = 1.0
POOL = 'tts'


def _style_combo(combo):
    """The app's dropdown look (Halgakos icon arrow, no wheel changes): ``qt_widget_helpers.style_combo``."""
    try:
        from qt_widget_helpers import style_combo
        style_combo(combo)
    except Exception:
        pass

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
  // a line the chapter has more than once ("...", a repeated cry): the one nearest the paragraph read before,
  // a later one on a tie, so the page never jumps back to the first of them
  var hit = null, at = -1, last = (typeof window.__glxTtsAt === 'number') ? window.__glxTtsAt : -1;
  for (var j = 0; j < els.length; j++) {
    var el = els[j];
    if (el.querySelector && el.querySelector('p,li,blockquote,h1,h2,h3,h4,h5,h6,div')) { continue; }
    if (norm(el.textContent).indexOf(key) !== 0) { continue; }
    if (!hit || (j >= last && at < last) || (at < last && j < last && j > at)) {
      hit = el; at = j;
    }
    if (last < 0 || j >= last) { break; }
  }
  if (!hit) { return -1; }
  window.__glxTtsAt = at;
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

# a JSON string: WebEngine hands a JavaScript array back to Python as '' (the end of a clip was never seen)
_POLL_JS = ("JSON.stringify([window.__glxTtsEnded || 0, window.__glxTtsError || '', "
            "(window.__glxTts ? window.__glxTts.currentTime : 0) || 0])")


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
    gpu_progress = Signal(float, float)
    gpu_done = Signal(str)


#: the GPU speech engine offer is made once per app run (a "Use the processor" answer is not asked again until then)
_GPU_ASKED = []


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


class TtsSetupDialog(QDialog):
    """"Choose a voice": shown when read-aloud starts on a chapter with no audio of its own and no TTS model set.

    ``inworld_chosen(key)``, ``local_installed(model_id)`` and ``other_chosen()`` tell the reader what to do;
    ``installer(model_id, progress)`` installs the speech engine when it is missing and downloads the local model
    (``tts_voice_setup.install_local_voice``; tests pass a fake)."""

    inworld_chosen = Signal(str)
    local_installed = Signal(str)
    other_chosen = Signal()
    _progress = Signal(float, float)
    _install_done = Signal(str, str)

    def __init__(self, parent=None, *, local_status=None, installer=None):
        super().__init__(parent)
        self.setWindowTitle("Read aloud: choose a voice")
        self.setModal(True)
        self.local_status = dict(local_status if local_status is not None else tts_voice_setup.local_voice_status())
        self.installer = installer
        self._installing = False
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        intro = QLabel("This chapter has no audio of its own and no text-to-speech voice is set up yet. "
                       "Pick a voice to read it aloud:")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        # 1. the Halgakos voice on Inworld
        box = self._section(layout, "Halgakos voice on Inworld")
        steps = "".join(f"<li>{text}</li>" for text in tts_voice_setup.INWORLD_STEPS)
        guide = QLabel(f"<ol style='margin-left:-20px'>{steps}</ol>".replace(
            tts_voice_setup.INWORLD_SIGNUP_URL,
            f"<a href='{tts_voice_setup.INWORLD_SIGNUP_URL}'>{tts_voice_setup.INWORLD_SIGNUP_URL}</a>"))
        guide.setOpenExternalLinks(True)
        guide.setWordWrap(True)
        guide.setTextInteractionFlags(Qt.TextBrowserInteraction)
        box.addWidget(guide)
        note = QLabel(tts_voice_setup.INWORLD_NOTE)
        note.setWordWrap(True)
        note.setStyleSheet("color: #999; font-size: 9pt;")
        box.addWidget(note)
        row = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("Inworld API key")
        self.key_edit.returnPressed.connect(self._use_inworld)
        row.addWidget(self.key_edit, 1)
        self.inworld_btn = QPushButton("Use this voice")
        self.inworld_btn.clicked.connect(self._use_inworld)
        row.addWidget(self.inworld_btn)
        box.addLayout(row)
        self.inworld_error = QLabel("")
        self.inworld_error.setWordWrap(True)
        self.inworld_error.setStyleSheet("color: #e07070; font-size: 9pt;")
        self.inworld_error.hide()
        box.addWidget(self.inworld_error)

        # 2. the local Halgakos voice (PyTorch builds only)
        self.local_combo = self.local_btn = self.local_progress = self.local_label = None
        if self.local_status.get('offered'):
            box = self._section(layout, "Install the local Halgakos voice")
            text = QLabel(tts_voice_setup.LOCAL_NOTE)
            text.setWordWrap(True)
            box.addWidget(text)
            row = QHBoxLayout()
            self.local_combo = QComboBox()
            for model_id, label, size in tts_voice_setup.LOCAL_MODELS:
                self.local_combo.addItem(f"{label}: about {size:g} GB", model_id)
            _style_combo(self.local_combo)
            row.addWidget(self.local_combo, 1)
            self.local_btn = QPushButton("Install and read")
            self.local_btn.clicked.connect(self._install_local)
            row.addWidget(self.local_btn)
            box.addLayout(row)
            self.local_progress = QProgressBar()
            self.local_progress.setRange(0, 1000)
            self.local_progress.hide()
            box.addWidget(self.local_progress)
            self.local_label = QLabel(self.local_status.get('reason') or "")
            self.local_label.setWordWrap(True)
            self.local_label.setStyleSheet("color: #999; font-size: 9pt;")
            self.local_label.setVisible(bool(self.local_status.get('reason')))
            box.addWidget(self.local_label)
            if not (self.local_status.get('ready') or self.local_status.get('installable')):
                self.local_btn.setEnabled(False)

        # 3. another model
        box = self._section(layout, "Another TTS model")
        row = QHBoxLayout()
        other = QLabel("OpenAI-compatible or local servers, Gemini, Google Cloud, other Inworld voices.")
        other.setWordWrap(True)
        row.addWidget(other, 1)
        self.other_btn = QPushButton("🔑 TTS Keys…")
        self.other_btn.clicked.connect(self._use_other)
        row.addWidget(self.other_btn)
        box.addLayout(row)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_btn = QPushButton("Not now")
        self.cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_btn)
        layout.addLayout(buttons)
        self._progress.connect(self._on_progress)
        self._install_done.connect(self._on_install_done)
        self.setMinimumWidth(520)

    @staticmethod
    def _section(layout, title):
        frame = QFrame()
        frame.setFrameShape(QFrame.StyledPanel)
        inner = QVBoxLayout(frame)
        inner.setContentsMargins(10, 8, 10, 8)
        heading = QLabel(f"<b>{title}</b>")
        inner.addWidget(heading)
        layout.addWidget(frame)
        return inner

    def _use_inworld(self):
        key = self.key_edit.text().strip()
        error = tts_voice_setup.inworld_key_error(key)
        if error:
            self.inworld_error.setText(error)
            self.inworld_error.show()
            return
        self.inworld_error.hide()
        self.inworld_chosen.emit(key)
        self.accept()

    def _use_other(self):
        self.other_chosen.emit()
        self.accept()

    def _install_local(self):
        if self._installing or self.local_combo is None:
            return
        model_id = self.local_combo.currentData()
        plan = []
        if self.installer is None:   # a real install: say what it downloads, how big and where, and ask first
            try:
                plan = tts_voice_setup.download_plan(model_id)
            except Exception:
                plan = []
        if not plan:
            self._begin_install(model_id)
            return
        box = QMessageBox(QMessageBox.Question, "Install the local Halgakos voice",
                          tts_voice_setup.download_question(plan), QMessageBox.Yes | QMessageBox.No, self)
        box.setDefaultButton(QMessageBox.Yes)
        box.finished.connect(lambda _r: self._begin_install(model_id)
                             if box.clickedButton() is box.button(QMessageBox.Yes) else None)
        self._download_box = box
        box.open()

    def _begin_install(self, model_id):
        if self._installing:
            return
        self._installing = True
        self.local_btn.setEnabled(False)
        self.local_combo.setEnabled(False)
        self.local_progress.setValue(0)
        self.local_progress.show()
        self.local_label.setText(f"Downloading {model_id}…")
        self.local_label.show()
        installer = self.installer or (lambda mid, progress: tts_voice_setup.install_local_voice(
            mid, progress=progress))

        def work():
            try:
                installer(model_id, lambda done, total: self._progress.emit(float(done), float(total)))
            except Exception as exc:
                self._install_done.emit(model_id, f"The install failed: {exc}")
                return
            self._install_done.emit(model_id, "")

        threading.Thread(target=work, name="local-voice-install", daemon=True).start()

    @Slot(float, float)
    def _on_progress(self, done, total):
        if self.local_progress is None or total == 0:
            return
        self.local_progress.setValue(int(min(1.0, done / abs(total)) * 1000))
        if total < 0:   # the speech engine (a negative total), before the model
            self.local_label.setText(f"Downloading the speech engine… {done / 1024 ** 2:.0f} of "
                                     f"{-total / 1024 ** 2:.0f} MB")
            return
        self.local_label.setText(f"Downloading… {done / 1024 ** 3:.2f} of about {total / 1024 ** 3:.1f} GB")

    @Slot(str, str)
    def _on_install_done(self, model_id, error):
        self._installing = False
        if error:
            self.local_label.setText(error)
            self.local_btn.setEnabled(True)
            self.local_combo.setEnabled(True)
            self.local_progress.hide()
            return
        self.local_installed.emit(model_id)
        self.accept()

    def reject(self):
        if self._installing:   # a download cannot be cut short safely; the dialog waits for it
            return
        super().reject()


class ReaderTtsMixin:
    """Mixed into ``EpubReaderDialog``. State lives in ``_tts_*`` attributes, created lazily by ``_tts_ensure``."""

    # ---- setup ------------------------------------------------------------------------------------------

    def _tts_add_toolbar_button(self, toolbar):
        """The 🔊 Read button at the end of the reader toolbar (shows / hides the read-aloud bar)."""
        self._tts_btn = self._make_toolbar_btn("🔊", "Read aloud (text-to-speech)", width=36)
        self._tts_btn.clicked.connect(self._tts_toggle_bar)
        toolbar.addWidget(self._tts_btn)
        toolbar.addSpacing(4)
        self._tts_add_reasoning_button(toolbar)

    # ---- Text to Speech Reasoning toggle (the Other Settings switch, synced) -------------------------------

    def _tts_add_reasoning_button(self, toolbar):
        """The Text to Speech Reasoning toggle right after the speaker button: checked = on. The same setting as
        Other Settings › Text to Speech Reasoning (``tts_reasoning_enabled``), kept in step both ways."""
        btn = self._make_toolbar_btn("", tts_reasoning.TOGGLE_TOOLTIP, width=36)
        btn.setCheckable(True)
        btn.setObjectName("readerTtsReasoningBtn")
        # the toolbar button look, with the Raw pill's checked colour (an interactive style recolours it)
        btn.setStyleSheet(btn.styleSheet() + "QPushButton:checked { background: #6c63ff; color: #fff; }")
        icon_path = reasoning_icon_path()
        if icon_path:
            from PySide6.QtCore import QSize
            from PySide6.QtGui import QIcon
            btn.setIcon(QIcon(icon_path))
            btn.setIconSize(QSize(24, 24))
        else:
            btn.setText("🧠")   # the icon file is missing: a text glyph
        btn.setChecked(tts_reasoning.enabled(getattr(self, '_config', None) or {}))
        btn.toggled.connect(self._tts_reasoning_toggled)
        self._tts_reason_btn = btn
        tts_reasoning.add_listener(self._tts_reasoning_changed_elsewhere)
        try:
            self.destroyed.connect(lambda *_a, cb=self._tts_reasoning_changed_elsewhere:
                                   tts_reasoning.remove_listener(cb))
        except Exception:
            pass
        toolbar.addWidget(btn)
        self._tts_reasoning_refresh_look()

    def _tts_reasoning_refresh_look(self):
        """With a read-aloud voice that takes no speaking direction (the local Halgakos voice, Inworld, Gemini,
        Google Cloud) the toggle looks inactive and its tooltip says so; it stays clickable and in step."""
        btn = getattr(self, '_tts_reason_btn', None)
        if btn is None:
            return
        try:
            note = tts_core.reasoning_voice_note(getattr(self, '_config', None) or {})
        except Exception:
            note = ''
        tip = tts_reasoning.TOGGLE_TOOLTIP + (f"\n\n{note}." if note else '')
        try:
            from epub_library import wrapped_tooltip
            tip = wrapped_tooltip(tip)
        except Exception:
            pass
        btn.setToolTip(tip)
        btn.setProperty('voiceTakesNoDirection', bool(note))
        from PySide6.QtWidgets import QGraphicsOpacityEffect
        if note:
            effect = btn.graphicsEffect()
            if not isinstance(effect, QGraphicsOpacityEffect):
                effect = QGraphicsOpacityEffect(btn)
                btn.setGraphicsEffect(effect)
            effect.setOpacity(0.4)
        elif btn.graphicsEffect() is not None:
            btn.setGraphicsEffect(None)

    def _tts_reasoning_toggled(self, on):
        """The reader's toggle: store it (the reader's config and the main window's), tell Other Settings, save,
        and read on with the new setting from the paragraph being read."""
        config = getattr(self, '_config', None)
        if config is None:
            config = self._config = {}
        tts_reasoning.set_enabled(config, on, source=self._tts_reasoning_changed_elsewhere)
        gui = self._tts_gui()
        gui_config = getattr(gui, 'config', None) if gui is not None else None
        if isinstance(gui_config, dict) and gui_config is not config:
            gui_config[tts_reasoning.ENABLED_KEY] = bool(on)
        try:
            from epub_library import _persist_config_via_parent
            _persist_config_via_parent(self)
        except Exception:
            pass
        self._tts_reasoning_apply()

    def _tts_reasoning_changed_elsewhere(self, on):
        """Other Settings (or another reader) switched it: show it here."""
        try:
            config = getattr(self, '_config', None)
            if isinstance(config, dict):
                config[tts_reasoning.ENABLED_KEY] = bool(on)
            btn = getattr(self, '_tts_reason_btn', None)
            if btn is not None and btn.isChecked() != bool(on):
                btn.blockSignals(True)
                btn.setChecked(bool(on))
                btn.blockSignals(False)
                self._tts_reasoning_apply()
        except RuntimeError:   # this reader is gone
            tts_reasoning.remove_listener(self._tts_reasoning_changed_elsewhere)

    def _tts_reasoning_apply(self):
        """While reading live, go on from the paragraph being read with the new setting (clips are made again,
        with or without directions); idle, the next Play picks it up."""
        read = getattr(self, '_tts_read', None)
        if read is None or read.state == tts_core.READ_IDLE or read.mode != tts_core.MODE_LIVE:
            return
        number = read.current_number()
        read.stop()
        if self._tts_prepare_chapter() == tts_core.MODE_LIVE and read.synth is not None:
            read.start(number)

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
        signals.pause.connect(self._tts_do_pause)
        signals.resume.connect(self._tts_do_resume)
        signals.stop.connect(self._tts_do_stop)
        signals.highlight.connect(self._tts_do_highlight)
        signals.state.connect(self._tts_on_state)
        signals.error.connect(self._tts_show_error)
        signals.end.connect(self._tts_on_end)
        signals.gpu_progress.connect(self._tts_on_gpu_progress)
        signals.gpu_done.connect(self._tts_on_gpu_done)
        speed =float(self._tts_cfg_get(SPEED_KEY, DEFAULT_SPEED) or DEFAULT_SPEED)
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
        bar.setAttribute(Qt.WA_StyledBackground, True)  # an interactive style's bar colour (epub_library chrome)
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
        self._tts_speed.wheelEvent = lambda event: event.ignore()
        try:
            from epub_library import reader_combo_style
            self._tts_speed.setStyleSheet(reader_combo_style())   # the line-spacing dropdown's Halgakos arrow
        except Exception:
            pass
        self._tts_speed.currentIndexChanged.connect(self._tts_speed_changed)
        row.addWidget(self._tts_speed)
        from epub_library import _create_styled_checkbox   # the app's checkbox, with its tick
        self._tts_auto = _create_styled_checkbox("Auto-continue")
        self._tts_auto.setToolTip("Read on through the pages and into the next chapter, turning the pages as it reads")
        self._tts_auto.setChecked(bool(self._tts_cfg_get(AUTO_CONTINUE_KEY, True)))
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
        refresh = getattr(self, '_refresh_chrome', None)  # the interactive style's colours, like the other bars
        if refresh is not None:
            try:
                refresh()
            except Exception:
                pass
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
            # the speaker button starts reading at once, as if Play was pressed (the voice setup / GPU question
            # come first when they are needed; reading starts once they are answered)
            if self._tts_read.state == tts_core.READ_IDLE:
                self._tts_play_pause()
            else:
                self._tts_prepare_chapter()
        else:
            self._tts_read.stop()

    def _tts_play_pause(self):
        read = self._tts_read
        if read.state != tts_core.READ_IDLE and not self._tts_same_text():
            read.stop()   # the page shows other text than the one loaded: read what is shown
        if read.state == tts_core.READ_IDLE:
            mode = self._tts_prepare_chapter()
            if mode == tts_core.MODE_LIVE and self._tts_offer_setup_if_needed():
                return
            if mode == tts_core.MODE_LIVE and self._tts_offer_gpu_if_wanted():
                return
            self._tts_start()
        else:
            read.toggle()

    def _tts_speed_changed(self, _index):
        value = self._tts_speed.currentData()
        if value is None:
            return
        self._tts_read.set_speed(value)
        self._tts_cfg_set(SPEED_KEY, float(value))
        if self._tts_page() is None:
            backend = getattr(self, '_tts_backend', None)
            if backend is not None:
                backend.set_rate(float(value))
            return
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
        self._tts_html = self._tts_chapter_html()              # its text as read (raw and translated differ)
        mode = read.load(self._tts_html, self._tts_resolver)
        config = getattr(self, '_config', None) or {}
        synth, info = (None, tts_core.resolve_tts_setup(config))
        if mode == tts_core.MODE_LIVE:
            try:
                if self._tts_page() is None:   # the OS player may play some formats only (paplay / aplay: WAV)
                    synth, info = tts_core.make_live_synth(config, getattr(self, '_output_dir', '') or '',
                                                           formats=self._tts_playback().formats or None)
                else:
                    synth, info = tts_core.make_live_synth(config, getattr(self, '_output_dir', '') or '')
            except Exception as exc:
                info = dict(info, ok=False, error=f"Text-to-speech is not available: {exc}")
        read.configure(synth, info)
        self._tts_reasoning_refresh_look()   # the voice may have changed since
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
        if not pending and state != tts_core.READ_IDLE and self._tts_same_text():
            # a re-render of the same chapter (font, theme, layout): the page's player went with the old page, so
            # the clip goes on where it was instead of reading stopping
            self._tts_restore_after_reload(state)
            return
        # another chapter, or the same one in the other language (raw / translated): read what the page shows,
        # from its start, and keep reading if it was
        pending = pending or state in (tts_core.READ_PLAYING, tts_core.READ_LOADING)
        self._tts_poll.stop()
        self._tts_ended_seen = 0
        self._tts_continue_pending = False
        if state != tts_core.READ_IDLE:
            self._tts_read.stop()
        if pending or not self._tts_bar.isHidden():   # the bar is open (the reader may be off-screen)
            mode = self._tts_prepare_chapter()
            if pending and mode != tts_core.MODE_EMPTY:
                self._tts_start()

    def _tts_same_text(self):
        """The chapter on the page is the one loaded into the core, in the same language."""
        return (getattr(self, '_current_row', None) == getattr(self, '_tts_row', object())
                and self._tts_chapter_html() == getattr(self, '_tts_html', None))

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

    def _tts_playback(self):
        """The player for a reader without a WebEngine page (``tts_playback``), made on first use."""
        backend = getattr(self, '_tts_backend', None)
        if backend is None:
            import tts_playback
            backend = self._tts_backend = tts_playback.make_backend()
        return backend

    @Slot()
    def _tts_do_pause(self):
        if self._tts_page() is None:
            self._tts_playback().pause()
        else:
            self._tts_js("if(window.__glxTts){window.__glxTts.pause();}")

    @Slot()
    def _tts_do_resume(self):
        if self._tts_page() is None:
            self._tts_playback().resume()
        else:
            self._tts_js("if(window.__glxTts){window.__glxTts.play();}")

    @Slot(str, float)
    def _tts_do_play(self, path, rate):
        if self._tts_page() is None:
            self._tts_now = (str(path), float(rate))
            self._tts_playback().play(path, rate)
            self._tts_poll.start()
            return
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
        if self._tts_page() is None:
            # the OS / QMediaPlayer clip is not part of the page: it plays on; only the mark is redrawn
            queue = getattr(self._tts_read, 'queue', None)
            item = queue.current if (queue is not None and self._tts_read.mode == tts_core.MODE_LIVE) else None
            if item is not None:
                self._tts_do_highlight(item['n'])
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
        if self._tts_page() is None:
            backend = getattr(self, '_tts_backend', None)
            if backend is not None:
                backend.stop()
            self._tts_clear_text_mark()
            return
        self._tts_js("try{if(window.__glxTts){window.__glxTts.pause();window.__glxTts=null;}}catch(e){}"
                     "var o=document.querySelectorAll('.glx-tts-now');"
                     "for(var i=0;i<o.length;i++){o[i].classList.remove('glx-tts-now');}")

    @Slot(int)
    def _tts_do_highlight(self, number):
        text = next((p['text'] for p in self._tts_read.paragraphs if p['n'] == number), '')
        if not text:
            return
        if self._tts_page() is None:
            self._tts_mark_text_view(text)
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

    # ---- the QTextBrowser view (no WebEngine) ------------------------------------------------------------

    def _tts_text_view(self):
        reader = getattr(self, '_reader', None)
        if reader is not None and hasattr(reader, 'setExtraSelections') and hasattr(reader, 'document'):
            return reader
        return None

    def _tts_mark_text_view(self, text):
        """Mark the paragraph that starts like ``text`` in the text view and scroll it to the middle."""
        view = self._tts_text_view()
        if view is None:
            return False
        from PySide6.QtGui import QColor, QTextCharFormat, QTextCursor, QTextFormat
        from PySide6.QtWidgets import QTextEdit

        words = ' '.join(str(text).split())
        doc = view.document()
        cursor = None
        for size in (60, 30, 12):
            key = words[:size].strip()
            if not key:
                break
            found = doc.find(key)
            if not found.isNull():
                cursor = found
                break
        if cursor is None:
            view.setExtraSelections([])
            return False
        block = QTextCursor(cursor)
        block.movePosition(QTextCursor.StartOfBlock)
        block.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
        selection = QTextEdit.ExtraSelection()
        selection.cursor = block
        fmt = QTextCharFormat()
        fmt.setBackground(QColor(255, 200, 60, 90))
        fmt.setProperty(QTextFormat.FullWidthSelection, True)
        selection.format = fmt
        view.setExtraSelections([selection])
        try:
            start = QTextCursor(block)
            start.clearSelection()
            rect = view.cursorRect(start)
            bar = view.verticalScrollBar()
            target = bar.value() + rect.top() - max(0, view.viewport().height() // 3)
            bar.setValue(max(bar.minimum(), min(bar.maximum(), target)))
        except Exception:
            pass
        return True

    def _tts_clear_text_mark(self):
        view = self._tts_text_view()
        if view is not None:
            try:
                view.setExtraSelections([])
            except Exception:
                pass

    # ---- the "choose a voice" popup ----------------------------------------------------------------------

    def _tts_offer_setup_if_needed(self):
        """Open the voice setup popup whenever Play starts reading and no TTS model is set.
        True: the popup is open, reading starts from its choice."""
        config = getattr(self, '_config', None) or {}
        if not tts_voice_setup.tts_setup_needed(config):
            return False
        self._tts_offer_setup()
        return True

    def _tts_offer_setup(self):
        dialog = TtsSetupDialog(self)
        dialog.inworld_chosen.connect(self._tts_use_inworld)
        dialog.local_installed.connect(self._tts_use_local)
        dialog.other_chosen.connect(self._tts_open_pool)
        dialog.rejected.connect(self._tts_setup_rejected)
        self._tts_setup_dialog = dialog
        dialog.open()
        return dialog

    @Slot()
    def _tts_setup_rejected(self):
        """"Not now": reading goes on as before (the main key, or the "no provider" message)."""
        if self._tts_read.synth is not None:
            self._tts_start()
        else:
            self._tts_show_error((self._tts_read.setup or {}).get('error') or "No text-to-speech provider is set.")

    # ---- the GPU speech engine offer (local voice, NVIDIA card) --------------------------------------------------

    def _tts_offer_gpu_if_wanted(self):
        """Ask once per run, before reading with the local voice, whether to download the GPU speech engine
        (``tts_voice_setup.gpu_offer``). True: the question is open, reading starts from its answer."""
        setup = getattr(self._tts_read, 'setup', None) or {}
        if _GPU_ASKED or str(setup.get('provider') or '').strip().lower() not in tts_core.TTS_PROVIDER_HALGAKOS_LOCAL:
            return False
        try:
            text = tts_voice_setup.gpu_offer()
        except Exception:
            text = ""
        if not text:
            return False
        _GPU_ASKED.append(True)
        box = QMessageBox(QMessageBox.Question, "Read aloud: GPU speech engine", text, QMessageBox.NoButton, self)
        download = box.addButton("Download", QMessageBox.AcceptRole)
        box.addButton("Use the processor", QMessageBox.RejectRole)
        box.setDefaultButton(download)

        def answered(_result=None):
            if box.clickedButton() is download:
                self._tts_start_gpu_download()
            self._tts_start()

        box.finished.connect(answered)
        self._tts_gpu_box = box
        box.open()
        return True

    def _tts_start_gpu_download(self):
        signals = self._tts_signals
        self._tts_gpu_note = "the GPU speech engine is downloading"
        started = tts_voice_setup.install_gpu_engine_in_background(
            on_progress=lambda done, total: signals.gpu_progress.emit(float(done), float(total)),
            on_done=lambda error: signals.gpu_done.emit(str(error or "")))
        if started:
            self._tts_set_status("Downloading the GPU speech engine…")
        else:
            self._tts_gpu_note = ""

    @Slot(float, float)
    def _tts_on_gpu_progress(self, done, total):
        if total <= 0:
            return
        percent = int(done * 100 / total)
        if percent == getattr(self, '_tts_gpu_percent', None):
            return
        self._tts_gpu_percent = percent
        self._tts_gpu_note = f"GPU speech engine {done / 1048576:,.0f} of {total / 1048576:,.0f} MB"
        self._tts_set_status(f"Downloading the {self._tts_gpu_note}; the processor reads meanwhile.")

    @Slot(str)
    def _tts_on_gpu_done(self, error):
        self._tts_gpu_note = ""
        if error:
            self._tts_show_error(f"The GPU speech engine could not be downloaded ({error}); the processor reads.")
        else:
            self._tts_set_status("GPU speech engine ready: the next paragraphs are spoken on the graphics card.")

    def _tts_add_pool_entry(self, entry):
        """Add (and enable) a voice in the Audio / TTS key pool and save the config like the key manager does."""
        config = getattr(self, '_config', None)
        if config is None:
            config = self._config = {}
        keys, _index = tts_voice_setup.add_tts_pool_entry(config, entry)
        gui = self._tts_gui()
        gui_config = getattr(gui, 'config', None) if gui is not None else None
        if isinstance(gui_config, dict):
            if gui_config is not config:
                gui_config['tts_keys'] = [dict(k) for k in keys]
                gui_config['use_tts_keys'] = True
            try:
                gui.use_tts_keys_var = True
            except Exception:
                pass
        try:
            from epub_library import _persist_config_via_parent
            _persist_config_via_parent(self)
        except Exception:
            pass

    def _tts_read_with_new_voice(self, label):
        self._tts_set_status(f"{label} added to the TTS key pool.")
        mode = self._tts_prepare_chapter()
        if mode == tts_core.MODE_LIVE and self._tts_read.synth is not None:
            self._tts_start()

    @Slot(str)
    def _tts_use_inworld(self, api_key):
        self._tts_add_pool_entry(tts_voice_setup.inworld_entry(api_key))
        self._tts_read_with_new_voice("The Halgakos voice on Inworld")

    @Slot(str)
    def _tts_use_local(self, model_id):
        self._tts_add_pool_entry(tts_voice_setup.local_voice_entry(model_id))
        self._tts_read_with_new_voice("The local Halgakos voice")

    @Slot()
    def _tts_poll_page(self):
        if self._tts_page() is None:
            backend = getattr(self, '_tts_backend', None)
            if backend is None:
                return
            state, error = backend.poll()
            self._tts_now_time = backend.position()
            if state == 'error':
                self._tts_poll.stop()
                self._tts_read.stop()
                self._tts_show_error(error or "The audio could not be played.")
            elif state == 'ended':
                self._tts_poll.stop()
                self._tts_read.clip_finished()
            return

        def _cb(result):
            try:
                if isinstance(result, str):
                    result = json.loads(result)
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
        self._tts_play.setText("⏸" if state in (tts_core.READ_PLAYING, tts_core.READ_LOADING) else "▶")
        if state == tts_core.READ_LOADING:
            note = getattr(self, '_tts_gpu_note', "")
            self._tts_set_status(f"Generating speech on the processor… ({note})" if note else "Generating speech…")
        elif state == tts_core.READ_PLAYING and self._tts_read.mode == tts_core.MODE_LIVE:
            self._tts_set_status("")
        if state == tts_core.READ_IDLE:
            self._tts_poll.stop()

    def _tts_set_status(self, text, error=False):
        normal = getattr(self, '_tts_status_colour', None) or "#999"  # the interactive style's muted text
        self._tts_status.setStyleSheet("color: %s; font-size: 9pt; background: transparent;"
                                       % ("#e07070" if error else normal))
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
        backend = getattr(self, '_tts_backend', None)
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass

