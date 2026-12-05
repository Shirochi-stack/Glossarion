"""Clip playback for the PySide6 reader's read-aloud when its page cannot play sound itself.

The reader normally plays clips through an HTML5 ``Audio`` object in its WebEngine page. The lite builds
(translator_lite / TurboLite) strip QtWebEngine (the reader falls back to a ``QTextBrowser``) and QtMultimedia, so
read-aloud there needs another player. :func:`make_backend` picks the first that works:

1. ``QtMediaBackend``: ``QMediaPlayer`` + ``QAudioOutput``, when PySide6.QtMultimedia imports;
2. ``MciBackend`` (Windows): the system's MCI through ``ctypes`` (``mciSendStringW``), which plays MP3 and WAV with
   pause / resume / position and no extra files;
3. ``ProcessBackend``: ``afplay`` (macOS), ``ffplay`` / ``paplay`` / ``aplay`` (Linux); paplay and aplay play WAV
   only (the reader then asks the provider for WAV: ``tts_core.make_live_synth(formats=...)``).

Every backend has the same small interface, driven from the GUI thread: ``play(path, rate)``, ``pause()``,
``resume()``, ``stop()``, ``set_rate(rate)``, ``position()`` (seconds) and ``poll()`` -> ``('playing'|'ended'|
'error'|'idle', message)``; the reader polls it with a timer (as it polls the page's ``Audio``).
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time

ALL_FORMATS = frozenset({'mp3', 'wav', 'ogg', 'opus', 'flac', 'm4a', 'aac', 'pcm'})


class _Base:
    name = 'none'
    formats = frozenset()

    def set_rate(self, rate):
        pass

    def position(self):
        return 0.0

    def close(self):
        try:
            self.stop()
        except Exception:
            pass


class NullBackend(_Base):
    """No player could be found: every play is an error the reader shows."""

    name = 'none'

    def __init__(self, reason='No audio player is available on this system.'):
        self.reason = reason
        self._error = ''

    def play(self, path, rate=1.0):
        self._error = self.reason

    def pause(self):
        pass

    def resume(self):
        pass

    def stop(self):
        self._error = ''

    def poll(self):
        return ('error', self._error) if self._error else ('idle', '')


# ---- QtMultimedia -------------------------------------------------------------------------------------------------

class QtMediaBackend(_Base):
    name = 'qtmultimedia'
    formats = ALL_FORMATS

    def __init__(self, multimedia=None):
        if multimedia is None:
            from PySide6 import QtMultimedia as multimedia  # raises ImportError in the lite builds
        from PySide6.QtCore import QUrl
        self._QUrl = QUrl
        self._mm = multimedia
        self.player = multimedia.QMediaPlayer()
        self.output = multimedia.QAudioOutput()
        self.player.setAudioOutput(self.output)
        self._state = 'idle'
        self._error = ''
        self.player.mediaStatusChanged.connect(self._on_status)
        self.player.errorOccurred.connect(self._on_error)

    def _on_status(self, status):
        if status == self._mm.QMediaPlayer.MediaStatus.EndOfMedia and self._state in ('playing', 'paused'):
            self._state = 'ended'

    def _on_error(self, *args):
        if self._state in ('playing', 'paused'):
            self._error = self.player.errorString() or 'The audio could not be played.'
            self._state = 'error'

    def play(self, path, rate=1.0):
        self._error = ''
        self.player.stop()
        self.player.setSource(self._QUrl.fromLocalFile(str(path)))
        self.player.setPlaybackRate(float(rate))
        self._state = 'playing'
        self.player.play()

    def pause(self):
        if self._state == 'playing':
            self.player.pause()
            self._state = 'paused'

    def resume(self):
        if self._state == 'paused':
            self.player.play()
            self._state = 'playing'

    def stop(self):
        self._state = 'idle'
        self.player.stop()

    def set_rate(self, rate):
        self.player.setPlaybackRate(float(rate))

    def position(self):
        return max(0, int(self.player.position())) / 1000.0

    def poll(self):
        return self._state, self._error


# ---- Windows MCI ----------------------------------------------------------------------------------------------

class MciError(RuntimeError):
    pass


def _windows_mci():
    import ctypes

    winmm = ctypes.windll.winmm
    send, error_text = winmm.mciSendStringW, winmm.mciGetErrorStringW

    def mci(command):
        buf = ctypes.create_unicode_buffer(256)
        code = send(str(command), buf, 255, 0)
        if code:
            err = ctypes.create_unicode_buffer(256)
            error_text(code, err, 255)
            raise MciError(err.value or f"MCI error {code}")
        return buf.value

    return mci


class MciBackend(_Base):
    """``mciSendStringW``: ``open "<file>" type mpegvideo alias glxtts`` / play / pause / resume / status."""

    name = 'mci'
    formats = frozenset({'mp3', 'wav'})
    ALIAS = 'glxtts'

    def __init__(self, mci=None):
        self.mci = mci or _windows_mci()
        self._state = 'idle'
        self._error = ''
        self._open = False

    def _close(self):
        if self._open:
            self._open = False
            try:
                self.mci(f"close {self.ALIAS}")
            except MciError:
                pass

    def play(self, path, rate=1.0):
        self._close()
        self._error = ''
        try:
            self.mci(f'open "{os.path.abspath(str(path))}" type mpegvideo alias {self.ALIAS}')
            self._open = True
            self.mci(f"set {self.ALIAS} time format milliseconds")
            self.set_rate(rate)
            self.mci(f"play {self.ALIAS}")
            self._state = 'playing'
        except MciError as exc:
            self._close()
            self._state, self._error = 'error', f"The audio could not be played ({exc})."

    def pause(self):
        if self._state == 'playing':
            try:
                self.mci(f"pause {self.ALIAS}")
                self._state = 'paused'
            except MciError:
                pass

    def resume(self):
        if self._state == 'paused':
            try:
                self.mci(f"resume {self.ALIAS}")
                self._state = 'playing'
            except MciError:
                pass

    def stop(self):
        self._state = 'idle'
        if self._open:
            try:
                self.mci(f"stop {self.ALIAS}")
            except MciError:
                pass
        self._close()

    def set_rate(self, rate):
        if self._open:
            try:   # 1000 = normal speed; not every MCI device can change it
                self.mci(f"set {self.ALIAS} speed {int(round(float(rate) * 1000))}")
            except (MciError, TypeError, ValueError):
                pass

    def position(self):
        if not self._open:
            return 0.0
        try:
            return int(self.mci(f"status {self.ALIAS} position") or 0) / 1000.0
        except (MciError, ValueError):
            return 0.0

    def poll(self):
        if self._state == 'playing' and self._open:
            try:
                mode = (self.mci(f"status {self.ALIAS} mode") or '').strip().lower()
            except MciError as exc:
                self._state, self._error = 'error', f"The audio could not be played ({exc})."
                return self._state, self._error
            if mode == 'stopped':
                self._close()
                self._state = 'ended'
        return self._state, self._error


# ---- a player process (macOS / Linux) ------------------------------------------------------------------------

#: (program, arguments before the file, formats, takes a rate)
PLAYERS_MAC = (('afplay', ['-q', '1'], ALL_FORMATS, True),)
PLAYERS_LINUX = (
    ('ffplay', ['-nodisp', '-autoexit', '-loglevel', 'quiet'], ALL_FORMATS, True),
    ('paplay', [], frozenset({'wav'}), False),
    ('aplay', ['-q'], frozenset({'wav'}), False),
)


class ProcessBackend(_Base):
    name = 'process'

    def __init__(self, program, args, formats, takes_rate, popen=None):
        self.program, self.args, self.formats, self.takes_rate = program, list(args), frozenset(formats), takes_rate
        self.name = os.path.basename(program)
        self.popen = popen or subprocess.Popen
        self.proc = None
        self._state = 'idle'
        self._error = ''
        self._started = 0.0
        self._played = 0.0
        self._rate = 1.0

    def _command(self, path, rate):
        cmd = [self.program] + self.args
        if self.takes_rate and abs(float(rate) - 1.0) > 1e-3:
            if self.name == 'afplay':
                cmd += ['-r', f"{float(rate):g}"]
            elif self.name == 'ffplay':
                cmd += ['-af', f"atempo={max(0.5, min(2.0, float(rate))):g}"]
        return cmd + [str(path)]

    def play(self, path, rate=1.0):
        self.stop()
        self._error = ''
        ext = os.path.splitext(str(path))[1].lower().lstrip('.')
        if ext and ext not in self.formats:
            self._state, self._error = 'error', f"{self.name} cannot play .{ext} files."
            return
        try:
            self.proc = self.popen(self._command(path, rate), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        except OSError as exc:
            self._state, self._error = 'error', f"The audio could not be played ({exc})."
            return
        self._rate = float(rate)
        self._played, self._started = 0.0, time.monotonic()
        self._state = 'playing'

    def _signal(self, sig):
        if self.proc is not None and sig is not None:
            try:
                self.proc.send_signal(sig)
                return True
            except Exception:
                return False
        return False

    def pause(self):
        if self._state == 'playing' and self._signal(getattr(signal, 'SIGSTOP', None)):
            self._played += (time.monotonic() - self._started) * self._rate
            self._state = 'paused'

    def resume(self):
        if self._state == 'paused' and self._signal(getattr(signal, 'SIGCONT', None)):
            self._started = time.monotonic()
            self._state = 'playing'

    def stop(self):
        proc, self.proc = self.proc, None
        self._state = 'idle'
        if proc is not None and proc.poll() is None:
            self._signal_proc(proc)

    @staticmethod
    def _signal_proc(proc):
        try:
            cont = getattr(signal, 'SIGCONT', None)
            if cont is not None:
                proc.send_signal(cont)   # a stopped process cannot exit on terminate
            proc.terminate()
        except Exception:
            pass

    def position(self):
        if self._state == 'playing':
            return self._played + (time.monotonic() - self._started) * self._rate
        return self._played

    def poll(self):
        if self._state == 'playing' and self.proc is not None:
            code = self.proc.poll()
            if code is not None:
                self.proc = None
                if code == 0:
                    self._state = 'ended'
                else:
                    self._state, self._error = 'error', f"{self.name} could not play the audio (exit code {code})."
        return self._state, self._error


def _process_players(platform):
    if platform == 'darwin':
        return PLAYERS_MAC
    if platform.startswith('linux') or 'bsd' in platform:
        return PLAYERS_LINUX
    return ()


def make_backend(*, platform=None, which=None, qt=True, mci=None, popen=None):
    """The first player that works here (see the module docstring); never raises: a ``NullBackend`` says why."""
    platform = platform or sys.platform
    which = which or shutil.which
    if qt:
        try:
            return QtMediaBackend()
        except Exception:
            pass
    if platform == 'win32':
        try:
            return MciBackend(mci)
        except Exception as exc:
            return NullBackend(f"No audio player could be opened ({exc}).")
    try:
        import mobile_runtime
        if not mobile_runtime.subprocesses_available():
            return NullBackend()
    except Exception:
        pass
    for program, args, formats, takes_rate in _process_players(platform):
        found = which(program)
        if found:
            return ProcessBackend(found, args, formats, takes_rate, popen=popen)
    names = ', '.join(p[0] for p in _process_players(platform)) or 'a system audio player'
    return NullBackend(f"No audio player was found: install {names} to hear read-aloud.")
