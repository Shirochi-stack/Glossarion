"""A multiprocessing child of the compiled GUI must survive logging on a cp932 console (the manga
translator's local inpainting worker died at import on a Japanese Windows)."""

import io
import logging
import subprocess
import sys
import textwrap


CHILD = textwrap.dedent(r'''
    import io, logging, sys
    sys.path.insert(0, sys.argv[1])
    sys.frozen = True
    sys.argv = ["Glossarion.exe", "--multiprocessing-fork", "parent_pid=1"]
    # what the worker saw: a handler created while stderr was missing, then a cp932 console stream
    sys.stderr = None
    logging.basicConfig(level=logging.INFO, force=True)
    sys.stderr = io.TextIOWrapper(io.BytesIO(), encoding="cp932")
    sys.stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp932")
    if HARDEN:
        import console_window
        assert console_window.harden_worker_streams()
    logging.getLogger("local_inpainter").info("✓ PyTorch loaded in frozen environment")
    print("❌ printed")
    sys.__stdout__.write("alive\n")
''')


def _run(harden):
    src = __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "src")
    code = CHILD.replace("HARDEN", "True" if harden else "False")
    return subprocess.run([sys.executable, "-c", code, src], capture_output=True, text=True, timeout=60)


def test_worker_dies_without_the_guard():
    result = _run(False)
    assert result.returncode != 0 and "alive" not in result.stdout


def test_worker_survives_with_the_guard():
    result = _run(True)
    assert result.returncode == 0, result.stderr
    assert "alive" in result.stdout


def test_guard_does_nothing_outside_a_frozen_worker():
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import console_window
    assert console_window.harden_worker_streams(["python", "app.py"]) is False
    assert logging.raiseExceptions is True
