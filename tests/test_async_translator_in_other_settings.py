"""The Async Translator moved from the main window's bottom toolbar into Other Settings.

Owner request: "remove the async translator bottom tool bar in pyside6, move the button to other
settings". The toolbar builder (``TranslatorGUI._make_bottom_toolbar``) no longer lists it, and
Other Settings › Response Handling & Retry Logic has a "📦 Async Translator" button (next to
"⚙️ Configure API Keys") that calls the same ``TranslatorGUI.open_async_processing``.
"""

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
BUTTON = "\U0001f4e6 Async Translator"


def _translator_gui_tree():
    return ast.parse((SRC / "translator_gui.py").read_text(encoding="utf-8-sig"))


def test_bottom_toolbar_no_longer_has_the_async_translator():
    tree = _translator_gui_tree()
    gui = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TranslatorGUI")
    builder = next(node for node in gui.body
                   if isinstance(node, ast.FunctionDef) and node.name == "_make_bottom_toolbar")
    strings = [node.value for node in ast.walk(builder)
               if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    assert "Progress Manager" in strings and "\U0001f4be Save Config" in strings  # the right function
    assert not [s for s in strings if "Async Translator" in s]
    assert not [node for node in ast.walk(builder)
                if isinstance(node, ast.Attribute) and node.attr in ("open_async_processing", "async_button")]
    # the method the toolbar used is still there: Other Settings calls it
    assert any(isinstance(node, ast.FunctionDef) and node.name == "open_async_processing" for node in gui.body)


_RENDER = textwrap.dedent(r"""
    import json, sys, types
    sys.path.insert(0, sys.argv[1])
    from PySide6.QtWidgets import QApplication, QGridLayout, QGroupBox, QPushButton, QWidget
    app = QApplication.instance() or QApplication([])
    import other_settings
    import translator_gui
    import async_api_processor

    opened = []
    async_api_processor.show_async_processing_dialog = (
        lambda parent, gui, show=True: opened.append((parent is gui, show)))

    class Owner(QWidget):
        def __init__(self):
            super().__init__()
            self.config = {}
            self.file_path = "book.epub"
            self.model_var = "gpt-4o"
            self.logs = []

        def append_log(self, text):
            self.logs.append(text)

        def _model_is_image_gen(self, model):
            return False

        def _model_is_video_gen(self, model):
            return False

        def _is_generative_output_mode(self):
            return False

    owner = Owner()
    owner.open_async_processing = types.MethodType(translator_gui.TranslatorGUI.open_async_processing, owner)
    other_settings.setup_other_settings_methods(owner)
    parent = QWidget()
    QGridLayout(parent)
    other_settings._create_response_handling_section(owner, parent)
    buttons = [b for b in parent.findChildren(QPushButton) if b.text() == sys.argv[2]]
    box = buttons[0].parent()
    while box is not None and not isinstance(box, QGroupBox):
        box = box.parent()
    texts = [b.text() for b in parent.findChildren(QPushButton)]
    buttons[0].click()
    print("RESULT=" + json.dumps({
        "count": len(buttons),
        "attr_is_button": getattr(owner, "async_translator_btn", None) is buttons[0],
        "section": box.title() if box is not None else None,
        "after_api_keys": texts.index(sys.argv[2]) == texts.index("⚙️ Configure API Keys") + 1,
        "opened": opened,
    }))
    for widget in (parent, owner):
        widget.close()
        widget.deleteLater()
    app.processEvents()
""")


def test_other_settings_button_opens_the_async_translator(tmp_path):
    pytest.importorskip("PySide6")
    env = dict(os.environ)
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "GLOSSARION_LIBRARY_DIR", "OUTPUT_DIRECTORY",
                 "GLOSSARION_DATA_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        env[name] = str(folder)
    env.update(QT_QPA_PLATFORM="offscreen", GLOSSARION_HTTP_LOG="0", PYTHONIOENCODING="utf-8")
    script = tmp_path / "render_async_button.py"
    script.write_text(_RENDER, encoding="utf-8")
    result = subprocess.run([sys.executable, str(script), str(SRC), BUTTON], cwd=str(tmp_path), env=env,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    line = next((ln for ln in result.stdout.splitlines() if ln.startswith("RESULT=")), None)
    assert line is not None, (result.returncode, result.stdout[-2000:], result.stderr[-2000:])
    data = json.loads(line[len("RESULT="):])
    assert data["count"] == 1
    assert data["attr_is_button"] is True
    assert data["section"] == "Response Handling & Retry Logic"
    assert data["after_api_keys"] is True
    # the click went through TranslatorGUI.open_async_processing to the dialog opener
    assert data["opened"] == [[True, True]]
